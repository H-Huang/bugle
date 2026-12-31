use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

use dictation_core::voiceprint::{
    cosine_similarity, merge_voiceprint_centroid, AcousticVoiceprintEmbedder, SavedVoiceprint,
    SpeakerEmbedder, ACOUSTIC_EMBEDDING_DIM, OWNER_VOICEPRINT_ID, OWNER_VOICEPRINT_NAME,
};
#[cfg(target_os = "macos")]
use dictation_core::voiceprint::{l2_normalize, KALDI_FBANK_BINS};
#[cfg(target_os = "macos")]
use parking_lot::RwLock;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use tracing::{info, warn};

use crate::whisper::{finalize_sha256_hex, verify_sha256_digest};

#[cfg(target_os = "macos")]
const COREML_BACKEND_ID: &str = "coreml-campplus-v1";
/// Tuned for real-world YouTube / meeting audio on CAM++ (VoxCeleb EER ~0.38-0.45):
/// keeps a single expressive speaker unified across intonation/music shifts while cleanly
/// separating distinct voices (including same-gender pairs).
#[cfg(target_os = "macos")]
const COREML_DEFAULT_THRESHOLD: f32 = 0.44;
#[cfg(target_os = "macos")]
const COREML_DEFAULT_DIM: usize = 192;

const CAMPLUSPLUS_DIR_NAME: &str = "CamPlusPlus.mlmodelc";
#[cfg(target_os = "macos")]
const CAMPLUSPLUS_ANE_OPT_DIR_NAME: &str = "CamPlusPlus-ane-t300-v1.mlmodelc";
/// Pinned to immutable HF commit + per-file SHA-256 digests so upstream repo mutations
/// cannot alter downloaded CoreML weights or MIL graphs.
const CAMPLUSPLUS_HF_BASE: &str =
    "https://huggingface.co/aufklarer/CamPlusPlus-Speaker-CoreML/resolve/c3cbd83f0c1028cf753b3e3e67639854218206a1/CamPlusPlus.mlmodelc";
const CAMPLUSPLUS_FILES: &[(&str, &str)] = &[
    (
        "coremldata.bin",
        "8a92c38810ab12796c1c9c6ff49a47fc3c539dc73fd55f79ae6084c995695b1b",
    ),
    (
        "metadata.json",
        "fab69ba7f236533e3cbb1163f071d8655ef994a6c52ea0e15a17d622e79543a3",
    ),
    (
        "model.mil",
        "bae40fe39195bf878cc28e65eca8924d1a558aa892914fa14a3530b194ed228d",
    ),
    (
        "analytics/coremldata.bin",
        "078a62ad867e7b005f4a8a4b4326291b3b6cc88956550a219914d48209998592",
    ),
    (
        "weights/weight.bin",
        "c877516a45280e1f2d8834a905a65a9a45c4007ee3a7b2983b4ebe4586fa2ab2",
    ),
];

fn default_models_cache_dir() -> PathBuf {
    dirs::home_dir()
        .map(|h| h.join(".cache").join(shared_types::brand::APP_SLUG).join("models"))
        .unwrap_or_else(|| std::env::temp_dir().join(shared_types::brand::APP_SLUG).join("models"))
}

/// Searches for a locally cached CoreML speaker-embedding model (`.mlmodelc` or `.mlpackage`)
/// that runs directly on Apple's Neural Engine via `CoreML.framework` (no ONNX runtime required).
///
/// Lookup order:
/// 1. `BUGLE_SPEAKER_MODEL` or `COMPUTER_HUD_SPEAKER_MODEL` environment variable (explicit override)
/// 2. `~/.cache/bugle/models/{CamPlusPlus,speaker-embedding,wespeaker,ecapa-tdnn}.{mlmodelc,mlpackage}`
/// 3. `<data_local_dir>/bugle/models/...`
pub fn find_cached_coreml_speaker_model() -> Option<PathBuf> {
    for env_key in ["BUGLE_SPEAKER_MODEL", "COMPUTER_HUD_SPEAKER_MODEL"] {
        if let Ok(env_path) = std::env::var(env_key) {
            let trimmed = env_path.trim();
            if !trimmed.is_empty() {
                let p = PathBuf::from(trimmed);
                if p.exists() {
                    return Some(p);
                }
            }
        }
    }

    let mut dirs_to_check: Vec<PathBuf> = Vec::new();
    if let Some(home) = dirs::home_dir() {
        dirs_to_check.push(home.join(".cache").join(shared_types::brand::APP_SLUG).join("models"));
    }
    if let Some(data_dir) = dirs::data_local_dir() {
        dirs_to_check.push(data_dir.join(shared_types::brand::APP_SLUG).join("models"));
    }

    const CANDIDATE_NAMES: &[&str] = &[
        CAMPLUSPLUS_DIR_NAME,
        "speaker-embedding.mlmodelc",
        "speaker-embedding.mlpackage",
        "wespeaker.mlmodelc",
        "wespeaker.mlpackage",
        "ecapa-tdnn.mlmodelc",
        "ecapa-tdnn.mlpackage",
    ];

    for dir in dirs_to_check {
        for name in CANDIDATE_NAMES {
            let candidate = dir.join(name);
            if candidate.exists() {
                // For directory-based `.mlmodelc`, verify `model.mil` or `coremldata.bin` exists so
                // an empty/partial directory never fools discovery.
                if candidate.is_dir() {
                    if candidate.join("coremldata.bin").exists()
                        || candidate.join("model.mil").exists()
                        || candidate.join("Manifest.json").exists()
                    {
                        return Some(candidate);
                    }
                } else {
                    return Some(candidate);
                }
            }
        }
    }
    None
}

static COREML_DOWNLOAD_LOCK: OnceLock<tokio::sync::Mutex<()>> = OnceLock::new();

#[cfg(target_os = "macos")]
static COREML_ANE_OPT_LOCK: OnceLock<Mutex<()>> = OnceLock::new();

/// Ensures the Apache-2.0 CAM++ CoreML neural speaker model (~14 MB, runs on Apple Neural Engine)
/// is downloaded and cached locally at `~/.cache/bugle/models/CamPlusPlus.mlmodelc`.
/// Returns immediately if a cached CoreML speaker model already exists.
pub async fn ensure_coreml_speaker_model() -> anyhow::Result<PathBuf> {
    if let Some(existing) = find_cached_coreml_speaker_model() {
        return Ok(existing);
    }

    let _guard = COREML_DOWNLOAD_LOCK
        .get_or_init(|| tokio::sync::Mutex::new(()))
        .lock()
        .await;
    if let Some(existing) = find_cached_coreml_speaker_model() {
        return Ok(existing);
    }

    let models_dir = default_models_cache_dir();
    let final_dir = models_dir.join(CAMPLUSPLUS_DIR_NAME);
    let nonce = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let staging_dir = models_dir.join(format!(
        ".{CAMPLUSPLUS_DIR_NAME}.downloading-{}-{nonce}",
        std::process::id()
    ));

    tokio::fs::create_dir_all(&models_dir).await?;
    let _ = tokio::fs::remove_dir_all(&staging_dir).await;
    tokio::fs::create_dir_all(&staging_dir).await?;

    let download_res: anyhow::Result<()> = async {
        let client = reqwest::Client::builder()
            .timeout(std::time::Duration::from_secs(90))
            .user_agent(shared_types::brand::USER_AGENT)
            .build()?;

        info!(
            dest = %final_dir.display(),
            "Downloading CAM++ CoreML speaker-embedding model (~14 MB, Apache-2.0) for Apple Neural Engine diarization..."
        );

        for &(rel, expected_sha256) in CAMPLUSPLUS_FILES {
            let url = format!("{CAMPLUSPLUS_HF_BASE}/{rel}");
            let dst = staging_dir.join(rel);
            if let Some(parent) = dst.parent() {
                tokio::fs::create_dir_all(parent).await?;
            }
            let resp = client.get(&url).send().await?.error_for_status()?;
            let bytes = resp.bytes().await?;
            if bytes.is_empty() {
                anyhow::bail!("downloaded empty CoreML artifact for {rel}");
            }
            let mut hasher = Sha256::new();
            hasher.update(&bytes);
            let actual_sha256 = finalize_sha256_hex(hasher);
            verify_sha256_digest(&actual_sha256, expected_sha256, rel)?;
            tokio::fs::write(&dst, &bytes).await?;
        }
        Ok(())
    }
    .await;

    if let Err(err) = download_res {
        let _ = tokio::fs::remove_dir_all(&staging_dir).await;
        return Err(err);
    }

    let _ = tokio::fs::remove_dir_all(&final_dir).await;
    if let Err(err) = tokio::fs::rename(&staging_dir, &final_dir).await {
        let _ = tokio::fs::remove_dir_all(&staging_dir).await;
        return Err(err.into());
    }
    info!(
        path = %final_dir.display(),
        "Cached CAM++ CoreML speaker-embedding model successfully"
    );
    Ok(final_dir)
}

/// Pure-Rust MIL graph optimizer for the standard HuggingFace `CamPlusPlus.mlmodelc` (`[1, 500, 80]`).
///
/// The upstream export has two major Apple Silicon bottlenecks:
/// 1. 52 `avg_pool(kernel=100, stride=100, ceil_mode=true)` + `fill_0_to_fp16` blocks that cause
///    `ANECompilerService` to stall for minutes (forcing a ~5ms Metal GPU fallback) and waste 250x
///    FLOPs running 1x1 CAM attention MLPs over 250 repeated frames.
/// 2. Hardcoded 5.0s (`T=500`) window instead of CAM++'s 3.0s (`T=300`) training crop length.
///
/// Rewrites all 52 blocks into ANE-native `[1, 128, 1]` global-context CAM MLPs at `T=300`
/// (150 TDNN frames), unlocking ~0.6ms Apple Neural Engine inference and stronger short-turn
/// real-human speaker separation with zero external tools (`coremltools`/`python`).
#[cfg(any(target_os = "macos", test))]
fn rewrite_campplus_mil_for_ane_t300(mil: &str) -> Option<(String, usize)> {
    if !mil.contains("tensor<fp16, [1, 500, 80]> mel_features")
        || !mil.contains("avg_pool(")
        || !mil.contains("0x1.f4p+7")
        || !mil.contains("0x1.074p-8")
    {
        return None;
    }

    let lines: Vec<&str> = mil.lines().collect();
    let mut out: Vec<String> = Vec::with_capacity(lines.len());
    let mut i = 0usize;
    let mut rewritten = 0usize;

    while i < lines.len() {
        let line = lines[i];
        if line.contains("tensor<fp16, [1, 128, 3]> ") && line.contains(" = avg_pool(") {
            let ind_len = line.len() - line.trim_start().len();
            let ind = &line[..ind_len];
            let mut j = i + 1;

            // Advance through expand_dims -> (optional fill const) -> mul -> reshape -> slice_by_index -> add.
            let mut add_line = None;
            while j < lines.len() && j < i + 30 {
                let l = lines[j];
                if l.contains("tensor<fp16, [1, 128, 250]> ") && l.contains(" = add(x = ") {
                    add_line = Some((j, l));
                    break;
                }
                j += 1;
            }
            let (add_idx, add_l) = add_line?;

            // Parse `add(x = <fglob>, y = <sec>)` and `<addout>`.
            let add_lhs = add_l.split(" = add(x = ").next()?;
            let add_out = add_lhs.split_whitespace().last()?;
            let fglob = add_l
                .split(" = add(x = ")
                .nth(1)?
                .split(", y = ")
                .next()?;

            // Collect c1 consts up to conv1 (`[1, 64, 250]`).
            let mut k = add_idx + 1;
            let mut c1_consts: Vec<&str> = Vec::new();
            while k < lines.len() && lines[k].contains(" = const()") {
                c1_consts.push(lines[k]);
                k += 1;
            }
            if k + 1 >= lines.len() {
                return None;
            }
            let c1_line = lines[k];
            let r1_line = lines[k + 1];
            if !c1_line.contains("tensor<fp16, [1, 64, 250]> ")
                || !c1_line.contains(&format!("x = {add_out})"))
                || !r1_line.contains("tensor<fp16, [1, 64, 250]> ")
                || !r1_line.contains(" = relu(")
            {
                return None;
            }
            k += 2;

            // Collect c2 consts up to conv2 (`[1, 32, 250]`), sigmoid, and final mul.
            let mut c2_consts: Vec<&str> = Vec::new();
            while k < lines.len() && lines[k].contains(" = const()") {
                c2_consts.push(lines[k]);
                k += 1;
            }
            if k + 2 >= lines.len() {
                return None;
            }
            let c2_line = lines[k];
            let sig_line = lines[k + 1];
            let mul_line = lines[k + 2];
            if !c2_line.contains("tensor<fp16, [1, 32, 250]> ")
                || !c2_line.contains(" = conv(")
                || !sig_line.contains("tensor<fp16, [1, 32, 250]> ")
                || !sig_line.contains(" = sigmoid(")
                || !mul_line.contains("tensor<fp16, [1, 32, 250]> ")
                || !mul_line.contains(" = mul(")
            {
                return None;
            }

            let ctx_var = format!("opt_cam_{rewritten}_ctx");
            out.push(format!(
                "{ind}tensor<fp16, [1, 128, 1]> {ctx_var} = add(x = {fglob}, y = {fglob})[name = tensor<string, []>(\"{ctx_var}\")];"
            ));
            for c in c1_consts {
                out.push(c.to_string());
            }
            out.push(
                c1_line
                    .replace("tensor<fp16, [1, 64, 250]>", "tensor<fp16, [1, 64, 1]>")
                    .replace(&format!("x = {add_out})"), &format!("x = {ctx_var})")),
            );
            out.push(r1_line.replace("tensor<fp16, [1, 64, 250]>", "tensor<fp16, [1, 64, 1]>"));
            for c in c2_consts {
                out.push(c.to_string());
            }
            out.push(c2_line.replace("tensor<fp16, [1, 32, 250]>", "tensor<fp16, [1, 32, 1]>"));
            out.push(sig_line.replace("tensor<fp16, [1, 32, 250]>", "tensor<fp16, [1, 32, 1]>"));
            out.push(mul_line.replace("tensor<fp16, [1, 32, 250]>", "tensor<fp16, [1, 32, 150]>"));

            rewritten += 1;
            i = k + 3;
            continue;
        }
        out.push(line.to_string());
        i += 1;
    }

    if rewritten != 52 {
        return None;
    }

    let mut result = out.join("\n");
    if mil.ends_with('\n') {
        result.push('\n');
    }
    if result.contains("avg_pool(") {
        return None;
    }

    // Update fixed input & intermediate shapes from T=500 (TDNN=250) to T=300 (TDNN=150),
    // and unbiased variance scaling 250/249 -> 150/149 (0x1.2cp+7, 0x1.b78p-8).
    result = result
        .replace("[1, 500, 80]", "[1, 300, 80]")
        .replace(", 500]", ", 300]")
        .replace(", 250]", ", 150]")
        .replace("0x1.f4p+7", "0x1.2cp+7")
        .replace("0x1.074p-8", "0x1.b78p-8");

    Some((result, rewritten))
}

#[cfg(any(target_os = "macos", test))]
fn patch_campplus_coremldata_t500_to_t300(bytes: &[u8]) -> Option<Vec<u8>> {
    // Protobuf packed shape `[1, 500, 80]` is `[len=4, 1, varint(500)=0xf4 0x03, 80=0x50]`.
    // `varint(300)` is `0xac 0x02` (identical 2-byte length, so no enclosing length prefixes change).
    const NEEDLE: [u8; 5] = [0x04, 0x01, 0xf4, 0x03, 0x50];
    const REPL: [u8; 5] = [0x04, 0x01, 0xac, 0x02, 0x50];
    if bytes.len() < NEEDLE.len() {
        return None;
    }
    let mut match_pos = None;
    for pos in 0..=bytes.len() - NEEDLE.len() {
        if bytes[pos..pos + NEEDLE.len()] == NEEDLE {
            if match_pos.is_some() {
                return None; // ambiguous
            }
            match_pos = Some(pos);
        }
    }
    let pos = match_pos?;
    let mut patched = bytes.to_vec();
    patched[pos..pos + REPL.len()].copy_from_slice(&REPL);
    Some(patched)
}

/// Builds (or reuses) a sibling ANE-optimized `CamPlusPlus-ane-t300-v1.mlmodelc` bundle next to
/// `CamPlusPlus.mlmodelc`. Returns `src_path` unchanged if the model is already optimized or is a
/// different architecture.
#[cfg(target_os = "macos")]
fn optimize_campplus_mlmodelc_for_ane(src_path: &Path) -> PathBuf {
    let mil_path = src_path.join("model.mil");
    let cd_path = src_path.join("coremldata.bin");
    let weights_path = src_path.join("weights").join("weight.bin");
    if !src_path.is_dir() || !mil_path.exists() || !cd_path.exists() || !weights_path.exists() {
        return src_path.to_path_buf();
    }

    let Ok(mil_text) = std::fs::read_to_string(&mil_path) else {
        return src_path.to_path_buf();
    };
    if !mil_text.contains("avg_pool(")
        || !mil_text.contains("tensor<fp16, [1, 500, 80]> mel_features")
    {
        return src_path.to_path_buf();
    }

    let Some(parent) = src_path.parent() else {
        return src_path.to_path_buf();
    };
    let _opt_guard = COREML_ANE_OPT_LOCK
        .get_or_init(|| Mutex::new(()))
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let opt_dir = parent.join(CAMPLUSPLUS_ANE_OPT_DIR_NAME);
    if opt_dir.join("model.mil").exists()
        && opt_dir.join("coremldata.bin").exists()
        && opt_dir.join("weights").join("weight.bin").exists()
    {
        if let Ok(existing_mil) = std::fs::read_to_string(opt_dir.join("model.mil")) {
            if !existing_mil.contains("avg_pool(")
                && existing_mil.contains("tensor<fp16, [1, 300, 80]> mel_features")
            {
                return opt_dir;
            }
        }
    }

    let Some((new_mil, blocks)) = rewrite_campplus_mil_for_ane_t300(&mil_text) else {
        return src_path.to_path_buf();
    };
    let Ok(cd_bytes) = std::fs::read(&cd_path) else {
        return src_path.to_path_buf();
    };
    let Some(new_cd) = patch_campplus_coremldata_t500_to_t300(&cd_bytes) else {
        return src_path.to_path_buf();
    };

    let nonce = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let staging = parent.join(format!(
        ".{CAMPLUSPLUS_ANE_OPT_DIR_NAME}.tmp-{}-{nonce}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&staging);
    let build_res = (|| -> std::io::Result<()> {
        std::fs::create_dir_all(staging.join("weights"))?;
        std::fs::write(staging.join("model.mil"), &new_mil)?;
        std::fs::write(staging.join("coremldata.bin"), &new_cd)?;

        let meta_src = src_path.join("metadata.json");
        if meta_src.exists() {
            let meta = std::fs::read_to_string(&meta_src)?.replace("500", "300");
            std::fs::write(staging.join("metadata.json"), meta)?;
        }
        let analytics_src = src_path.join("analytics").join("coremldata.bin");
        if analytics_src.exists() {
            std::fs::create_dir_all(staging.join("analytics"))?;
            std::fs::copy(&analytics_src, staging.join("analytics").join("coremldata.bin"))?;
        }
        // Hardlink the 13.9 MB weight blob (instant, zero extra disk space); copy if cross-device.
        let dst_weights = staging.join("weights").join("weight.bin");
        if std::fs::hard_link(&weights_path, &dst_weights).is_err() {
            std::fs::copy(&weights_path, &dst_weights)?;
        }
        Ok(())
    })();

    if let Err(err) = build_res {
        let _ = std::fs::remove_dir_all(&staging);
        warn!(error = %err, "Failed to build ANE-optimized CAM++ bundle; falling back to original");
        return src_path.to_path_buf();
    }

    let _ = std::fs::remove_dir_all(&opt_dir);
    match std::fs::rename(&staging, &opt_dir) {
        Ok(()) => {
            info!(
                blocks,
                path = %opt_dir.display(),
                "Built ANE-optimized CAM++ CoreML bundle (T=300, 0 avg_pool ops)"
            );
            opt_dir
        }
        Err(_) => {
            let _ = std::fs::remove_dir_all(&staging);
            if opt_dir.join("model.mil").exists() {
                opt_dir
            } else {
                src_path.to_path_buf()
            }
        }
    }
}

/// Native macOS Apple Neural Engine (`CoreML.framework`) speaker embedder.
/// Automatically handles both 3D Kaldi 80-dim log-Mel fbank models (`[1, T, 80]`, e.g. CAM++ /
/// WeSpeaker) and raw-waveform models (`[1, N]`).
#[cfg(target_os = "macos")]
#[derive(Debug)]
pub struct CoreMlSpeakerEmbedder {
    model_path: PathBuf,
    input_rank: i32,
    fixed_frames: i32,
    feature_bins: i32,
    dimension: std::sync::atomic::AtomicUsize,
}

#[cfg(target_os = "macos")]
impl CoreMlSpeakerEmbedder {
    /// Loads a `.mlmodelc` or `.mlpackage` speaker model onto CoreML (Apple Neural Engine for
    /// ANE-clean models; automatically optimizes unoptimized CAM++ bundles on first load).
    pub fn load(model_path: PathBuf) -> anyhow::Result<Self> {
        let effective_path = optimize_campplus_mlmodelc_for_ane(&model_path);
        let path_str = effective_path
            .to_str()
            .ok_or_else(|| anyhow::anyhow!("CoreML speaker model path is not valid UTF-8"))?;
        crate::macos_ffi::macos_coreml_speaker_load(path_str)?;
        let (input_rank, fixed_frames, feature_bins) =
            crate::macos_ffi::macos_coreml_speaker_input_spec();
        info!(
            path = %effective_path.display(),
            input_rank,
            fixed_frames,
            feature_bins,
            "Loaded CoreML speaker-embedding model (Apple Neural Engine)"
        );
        Ok(Self {
            model_path: effective_path,
            input_rank,
            fixed_frames,
            feature_bins,
            dimension: std::sync::atomic::AtomicUsize::new(COREML_DEFAULT_DIM),
        })
    }

    pub fn model_path(&self) -> &Path {
        &self.model_path
    }
}

#[cfg(target_os = "macos")]
impl SpeakerEmbedder for CoreMlSpeakerEmbedder {
    fn backend_id(&self) -> &'static str {
        COREML_BACKEND_ID
    }

    fn dimension(&self) -> usize {
        self.dimension.load(std::sync::atomic::Ordering::Relaxed)
    }

    fn default_threshold(&self) -> f32 {
        COREML_DEFAULT_THRESHOLD
    }

    fn embed(&self, pcm_16k: &[f32]) -> Option<Vec<f32>> {
        // Require at least 0.35s of speech for reliable neural speaker embeddings.
        if pcm_16k.len() < 5_600 {
            return None;
        }
        let mut emb = if self.input_rank == 3 && self.feature_bins == KALDI_FBANK_BINS as i32 {
            let target_frames = if self.fixed_frames > 0 {
                self.fixed_frames as usize
            } else {
                0
            };
            // Fused Apple Accelerate vDSP Kaldi Fbank + zero-alloc persistent ANE CoreML path.
            crate::macos_ffi::macos_coreml_speaker_embed_pcm_fbank(pcm_16k, target_frames)?
        } else {
            crate::macos_ffi::macos_coreml_speaker_embed(pcm_16k)?
        };
        if emb.is_empty() || !l2_normalize(&mut emb) {
            return None;
        }
        self.dimension
            .store(emb.len(), std::sync::atomic::Ordering::Relaxed);
        Some(emb)
    }
}

/// Hybrid speaker embedder that automatically prefers native macOS CoreML ANE neural embeddings
/// when a cached `.mlmodelc`/`.mlpackage` model is present (and can hot-upgrade once downloaded),
/// seamlessly falling back to the pure-Rust `AcousticVoiceprintEmbedder` otherwise.
#[derive(Debug)]
pub struct HybridSpeakerEmbedder {
    #[cfg(target_os = "macos")]
    coreml: RwLock<Option<CoreMlSpeakerEmbedder>>,
    acoustic: AcousticVoiceprintEmbedder,
}

impl HybridSpeakerEmbedder {
    /// Initializes the best available local speaker embedder without blocking network I/O.
    pub fn init() -> Self {
        #[cfg(target_os = "macos")]
        {
            let coreml = find_cached_coreml_speaker_model().and_then(|path| {
                match CoreMlSpeakerEmbedder::load(path.clone()) {
                    Ok(embedder) => Some(embedder),
                    Err(err) => {
                        warn!(
                            path = %path.display(),
                            error = %err,
                            "CoreML speaker model failed to load; falling back to pure-Rust acoustic embedder"
                        );
                        None
                    }
                }
            });
            if coreml.is_none() {
                info!(
                    "Speaker diarization starting with pure-Rust acoustic embedder until CoreML CAM++ model is cached"
                );
            }
            Self {
                coreml: RwLock::new(coreml),
                acoustic: AcousticVoiceprintEmbedder,
            }
        }
        #[cfg(not(target_os = "macos"))]
        {
            Self {
                acoustic: AcousticVoiceprintEmbedder,
            }
        }
    }

    /// Creates an acoustic-only embedder (deterministic for tests & non-CoreML environments).
    pub fn acoustic_only() -> Self {
        #[cfg(target_os = "macos")]
        {
            Self {
                coreml: RwLock::new(None),
                acoustic: AcousticVoiceprintEmbedder,
            }
        }
        #[cfg(not(target_os = "macos"))]
        {
            Self {
                acoustic: AcousticVoiceprintEmbedder,
            }
        }
    }

    /// Attempts to hot-load a newly cached CoreML speaker model into this embedder.
    /// Returns `true` if the CoreML ANE backend is now active.
    pub fn try_reload_coreml(&self) -> bool {
        #[cfg(target_os = "macos")]
        {
            if self.coreml.read().is_some() {
                return true;
            }
            let Some(path) = find_cached_coreml_speaker_model() else {
                return false;
            };
            match CoreMlSpeakerEmbedder::load(path.clone()) {
                Ok(embedder) => {
                    *self.coreml.write() = Some(embedder);
                    true
                }
                Err(err) => {
                    warn!(
                        path = %path.display(),
                        error = %err,
                        "Failed to hot-load CoreML speaker model"
                    );
                    false
                }
            }
        }
        #[cfg(not(target_os = "macos"))]
        {
            false
        }
    }

    pub fn is_neural_active(&self) -> bool {
        #[cfg(target_os = "macos")]
        {
            self.coreml.read().is_some()
        }
        #[cfg(not(target_os = "macos"))]
        {
            false
        }
    }

    /// Runs a lightweight dummy inference when CoreML is active so Metal/GPU shader pipelines
    /// compile in the background before the user starts Record Mode (~50ms warm latency).
    pub fn warmup(&self) {
        #[cfg(target_os = "macos")]
        {
            if !self.is_neural_active() {
                return;
            }
            let dummy: Vec<f32> = (0..16_000)
                .map(|i| 0.1 * (2.0 * std::f32::consts::PI * 220.0 * i as f32 / 16_000.0).sin())
                .collect();
            let _ = self.embed(&dummy);
        }
    }
}

impl Default for HybridSpeakerEmbedder {
    fn default() -> Self {
        Self::acoustic_only()
    }
}

impl SpeakerEmbedder for HybridSpeakerEmbedder {
    fn backend_id(&self) -> &'static str {
        #[cfg(target_os = "macos")]
        if let Some(ref c) = *self.coreml.read() {
            return c.backend_id();
        }
        self.acoustic.backend_id()
    }

    fn dimension(&self) -> usize {
        #[cfg(target_os = "macos")]
        if let Some(ref c) = *self.coreml.read() {
            return c.dimension();
        }
        ACOUSTIC_EMBEDDING_DIM
    }

    fn default_threshold(&self) -> f32 {
        #[cfg(target_os = "macos")]
        if let Some(ref c) = *self.coreml.read() {
            return c.default_threshold();
        }
        self.acoustic.default_threshold()
    }

    fn embed(&self, pcm_16k: &[f32]) -> Option<Vec<f32>> {
        #[cfg(target_os = "macos")]
        if let Some(ref c) = *self.coreml.read() {
            return c.embed(pcm_16k);
        }
        self.acoustic.embed(pcm_16k)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct PersistedVoiceprint {
    id: String,
    name: String,
    backend_id: String,
    embedding: Vec<f32>,
    sample_count: u32,
}

#[derive(Debug, Default, Serialize, Deserialize)]
struct VoiceprintFile {
    version: u32,
    voiceprints: Vec<PersistedVoiceprint>,
}

/// On-disk store for named cross-call speaker voiceprints (`voiceprints.json`, `0600` perms on Unix).
/// Only compact float vectors (~80–768 bytes each) and user-assigned names are stored — never raw audio.
#[derive(Debug)]
pub struct VoiceprintStore {
    path: PathBuf,
    lock: Mutex<()>,
}

impl VoiceprintStore {
    pub fn new(app_data_dir: &Path) -> Self {
        Self {
            path: app_data_dir.join("voiceprints.json"),
            lock: Mutex::new(()),
        }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn load_all(&self) -> Vec<SavedVoiceprint> {
        let _guard = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        self.read_file_unlocked()
            .voiceprints
            .into_iter()
            .map(|p| SavedVoiceprint {
                id: p.id,
                name: p.name,
                backend_id: p.backend_id,
                embedding: p.embedding,
                sample_count: p.sample_count,
            })
            .collect()
    }

    /// Loads only remote-speaker voiceprints (excluding the reserved owner voiceprint).
    pub fn load_remote_only(&self) -> Vec<SavedVoiceprint> {
        self.load_all()
            .into_iter()
            .filter(|v| v.id != OWNER_VOICEPRINT_ID)
            .collect()
    }

    /// Loads the enrolled device-owner voiceprint for `backend_id`, if present and valid.
    pub fn load_owner(&self, backend_id: &str) -> Option<SavedVoiceprint> {
        self.load_all().into_iter().find(|v| {
            v.id == OWNER_VOICEPRINT_ID
                && v.backend_id == backend_id
                && !v.embedding.is_empty()
                && v.embedding.iter().all(|x| x.is_finite())
        })
    }

    /// Loads any enrolled device-owner voiceprint across backends (used to surface re-enrollment
    /// guidance if the speaker model upgraded from acoustic fallback to CoreML ANE).
    pub fn load_any_owner(&self) -> Option<SavedVoiceprint> {
        self.load_all().into_iter().find(|v| {
            v.id == OWNER_VOICEPRINT_ID
                && !v.embedding.is_empty()
                && v.embedding.iter().all(|x| x.is_finite())
        })
    }

    /// Merges a newly captured enrollment embedding into the device-owner voiceprint for
    /// `backend_id` and persists atomically (`0600` perms). Returns `(updated_vp, sim_to_existing)`.
    pub fn upsert_owner_sample(
        &self,
        backend_id: &str,
        embedding: &[f32],
    ) -> anyhow::Result<(SavedVoiceprint, Option<f32>)> {
        let _guard = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        let mut file = self.read_file_unlocked();
        file.version = 1;

        let existing = file
            .voiceprints
            .iter()
            .find(|v| v.id == OWNER_VOICEPRINT_ID && v.backend_id == backend_id)
            .cloned();

        let sim_to_existing = existing
            .as_ref()
            .filter(|e| e.embedding.len() == embedding.len())
            .map(|e| cosine_similarity(&e.embedding, embedding));

        let (merged_emb, sample_count) = merge_voiceprint_centroid(
            existing
                .as_ref()
                .map(|e| (e.embedding.as_slice(), e.sample_count)),
            embedding,
        )
        .ok_or_else(|| anyhow::anyhow!("invalid or near-zero owner speaker embedding"))?;

        file.voiceprints
            .retain(|v| !(v.id == OWNER_VOICEPRINT_ID && v.backend_id == backend_id));
        let entry = PersistedVoiceprint {
            id: OWNER_VOICEPRINT_ID.to_string(),
            name: OWNER_VOICEPRINT_NAME.to_string(),
            backend_id: backend_id.to_string(),
            embedding: merged_emb.clone(),
            sample_count,
        };
        file.voiceprints.push(entry);
        self.write_file_unlocked(&file)?;

        Ok((
            SavedVoiceprint {
                id: OWNER_VOICEPRINT_ID.to_string(),
                name: OWNER_VOICEPRINT_NAME.to_string(),
                backend_id: backend_id.to_string(),
                embedding: merged_emb,
                sample_count,
            },
            sim_to_existing,
        ))
    }

    /// Rebuilds the device-owner voiceprint for `backend_id` from an exact list of sample
    /// embeddings (used after removing or replacing an individual enrollment sample so the
    /// removed clip's embedding is completely eliminated from the centroid). When `embeddings`
    /// has no valid entries, removes the owner voiceprint for `backend_id` while keeping remote
    /// speakers intact.
    pub fn replace_owner_embeddings(
        &self,
        backend_id: &str,
        embeddings: &[Vec<f32>],
    ) -> anyhow::Result<Option<SavedVoiceprint>> {
        let _guard = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        let mut file = self.read_file_unlocked();
        file.version = 1;

        let mut acc: Option<(Vec<f32>, u32)> = None;
        for emb in embeddings {
            if let Some(merged) = merge_voiceprint_centroid(
                acc.as_ref().map(|(e, c)| (e.as_slice(), *c)),
                emb,
            ) {
                acc = Some(merged);
            }
        }

        file.voiceprints
            .retain(|v| !(v.id == OWNER_VOICEPRINT_ID && v.backend_id == backend_id));

        let Some((centroid, sample_count)) = acc else {
            self.write_file_unlocked(&file)?;
            return Ok(None);
        };

        let entry = PersistedVoiceprint {
            id: OWNER_VOICEPRINT_ID.to_string(),
            name: OWNER_VOICEPRINT_NAME.to_string(),
            backend_id: backend_id.to_string(),
            embedding: centroid.clone(),
            sample_count,
        };
        file.voiceprints.push(entry);
        self.write_file_unlocked(&file)?;

        Ok(Some(SavedVoiceprint {
            id: OWNER_VOICEPRINT_ID.to_string(),
            name: OWNER_VOICEPRINT_NAME.to_string(),
            backend_id: backend_id.to_string(),
            embedding: centroid,
            sample_count,
        }))
    }

    /// Deletes all enrolled device-owner voiceprints across backends while keeping remote speakers intact.
    pub fn clear_owner(&self) -> anyhow::Result<bool> {
        self.delete(OWNER_VOICEPRINT_ID)
    }

    /// Saves or updates a named voiceprint (scoped to `backend_id`, matching by `id` or
    /// case-insensitive `name`, and rejecting non-finite embeddings).
    pub fn upsert(&self, vp: SavedVoiceprint) -> anyhow::Result<()> {
        let trimmed_name = vp.name.trim();
        let norm_sq: f64 = vp
            .embedding
            .iter()
            .map(|&v| (v as f64) * (v as f64))
            .sum();
        if trimmed_name.is_empty()
            || vp.embedding.is_empty()
            || !vp.embedding.iter().all(|v| v.is_finite())
            || !norm_sq.is_finite()
            || norm_sq <= 1e-24
        {
            return Ok(());
        }
        let _guard = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        let mut file = self.read_file_unlocked();
        file.version = 1;

        let entry = PersistedVoiceprint {
            id: vp.id.clone(),
            name: trimmed_name.to_string(),
            backend_id: vp.backend_id.clone(),
            embedding: vp.embedding,
            sample_count: vp.sample_count.max(1),
        };
        let entry_name_lower = entry.name.to_lowercase();
        let entry_is_owner = entry.id == OWNER_VOICEPRINT_ID;

        // Scope matching strictly to the same backend and remove any duplicates matching id or name
        // (never allow a remote speaker named "Me" to overwrite the reserved owner voiceprint).
        file.voiceprints.retain(|v| {
            if !entry_is_owner && v.id == OWNER_VOICEPRINT_ID {
                return true;
            }
            !(v.backend_id == entry.backend_id
                && (v.id == entry.id || v.name.to_lowercase() == entry_name_lower))
        });
        file.voiceprints.push(entry);

        // Cap stored remote voiceprints to keep matching O(1) fast while never evicting the owner.
        const MAX_SAVED_VOICEPRINTS: usize = 128;
        while file.voiceprints.len() > MAX_SAVED_VOICEPRINTS {
            if let Some(evict_idx) = file
                .voiceprints
                .iter()
                .position(|v| v.id != OWNER_VOICEPRINT_ID)
            {
                file.voiceprints.remove(evict_idx);
            } else {
                break;
            }
        }

        self.write_file_unlocked(&file)
    }

    pub fn delete(&self, id: &str) -> anyhow::Result<bool> {
        let _guard = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        let mut file = self.read_file_unlocked();
        let before = file.voiceprints.len();
        file.voiceprints.retain(|v| v.id != id);
        if file.voiceprints.len() != before {
            self.write_file_unlocked(&file)?;
            Ok(true)
        } else {
            Ok(false)
        }
    }

    fn read_file_unlocked(&self) -> VoiceprintFile {
        let Ok(raw) = std::fs::read_to_string(&self.path) else {
            return VoiceprintFile {
                version: 1,
                voiceprints: Vec::new(),
            };
        };
        serde_json::from_str(&raw).unwrap_or_else(|err| {
            warn!(
                path = %self.path.display(),
                error = %err,
                "Failed to parse voiceprints.json; starting with empty store"
            );
            VoiceprintFile {
                version: 1,
                voiceprints: Vec::new(),
            }
        })
    }

    fn write_file_unlocked(&self, file: &VoiceprintFile) -> anyhow::Result<()> {
        use std::io::Write;
        if let Some(parent) = self.path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let json = serde_json::to_string_pretty(file)?;
        let tmp_name = format!(
            ".voiceprints.{}.tmp",
            uuid::Uuid::new_v4().simple()
        );
        let tmp_path = self
            .path
            .parent()
            .unwrap_or_else(|| Path::new("."))
            .join(tmp_name);
        let write_res = (|| -> anyhow::Result<()> {
            let mut opts = std::fs::OpenOptions::new();
            opts.write(true).create_new(true);
            #[cfg(unix)]
            {
                use std::os::unix::fs::OpenOptionsExt;
                opts.mode(0o600);
            }
            let mut f = opts.open(&tmp_path)?;
            f.write_all(json.as_bytes())?;
            f.sync_all()?;
            drop(f);
            std::fs::rename(&tmp_path, &self.path)?;
            Ok(())
        })();
        if write_res.is_err() {
            let _ = std::fs::remove_file(&tmp_path);
        }
        write_res
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn voiceprint_store_roundtrips_upserts_and_deletes() {
        let dir = std::env::temp_dir().join(format!(
            "computer-hud-vp-test-{}",
            uuid::Uuid::new_v4()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let store = VoiceprintStore::new(&dir);

        assert!(store.load_all().is_empty());

        store
            .upsert(SavedVoiceprint {
                id: "spk_1".into(),
                name: "Sarah".into(),
                backend_id: "acoustic-v2".into(),
                embedding: vec![0.5; 20],
                sample_count: 3,
            })
            .unwrap();

        let loaded = store.load_all();
        assert_eq!(loaded.len(), 1);
        assert_eq!(loaded[0].name, "Sarah");
        assert_eq!(loaded[0].sample_count, 3);

        // Updating by same name replaces instead of duplicating
        store
            .upsert(SavedVoiceprint {
                id: "spk_2".into(),
                name: "sarah".into(),
                backend_id: "acoustic-v2".into(),
                embedding: vec![0.25; 20],
                sample_count: 6,
            })
            .unwrap();
        let loaded = store.load_all();
        assert_eq!(loaded.len(), 1);
        assert_eq!(loaded[0].sample_count, 6);

        // Different backend with identical ID/name must NOT clobber existing backend's voiceprint.
        store
            .upsert(SavedVoiceprint {
                id: "spk_2".into(),
                name: "Sarah".into(),
                backend_id: "coreml-campplus-v1".into(),
                embedding: vec![0.1; 192],
                sample_count: 2,
            })
            .unwrap();
        let loaded = store.load_all();
        assert_eq!(loaded.len(), 2);

        // Non-finite embeddings must be rejected instead of corrupting voiceprints.json.
        store
            .upsert(SavedVoiceprint {
                id: "spk_nan".into(),
                name: "Corrupt".into(),
                backend_id: "coreml-campplus-v1".into(),
                embedding: vec![f32::NAN; 192],
                sample_count: 1,
            })
            .unwrap();
        assert_eq!(store.load_all().len(), 2);

        assert!(store.delete("spk_2").unwrap());
        assert!(store.load_all().is_empty());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn voiceprint_store_owner_lifecycle_is_isolated_from_remote_speakers() {
        let dir = std::env::temp_dir().join(format!(
            "computer-hud-owner-vp-test-{}",
            uuid::Uuid::new_v4()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let store = VoiceprintStore::new(&dir);

        assert!(store.load_owner("coreml-campplus-v1").is_none());

        let (vp1, sim1) = store
            .upsert_owner_sample("coreml-campplus-v1", &[1.0, 0.0, 0.0])
            .unwrap();
        assert_eq!(vp1.id, OWNER_VOICEPRINT_ID);
        assert_eq!(vp1.sample_count, 1);
        assert!(sim1.is_none());

        let (vp2, sim2) = store
            .upsert_owner_sample("coreml-campplus-v1", &[0.8, 0.6, 0.0])
            .unwrap();
        assert_eq!(vp2.sample_count, 2);
        assert!(sim2.unwrap() > 0.79);

        // Remote speaker named "Me" must NOT clobber the owner voiceprint.
        store
            .upsert(SavedVoiceprint {
                id: "spk-remote".into(),
                name: "Me".into(),
                backend_id: "coreml-campplus-v1".into(),
                embedding: vec![0.0, 0.0, 1.0],
                sample_count: 1,
            })
            .unwrap();

        let owner = store.load_owner("coreml-campplus-v1").unwrap();
        assert_eq!(owner.sample_count, 2);
        assert_eq!(store.load_remote_only().len(), 1);
        assert_eq!(store.load_remote_only()[0].id, "spk-remote");

        // Clearing owner removes only owner and preserves remote speakers.
        assert!(store.clear_owner().unwrap());
        assert!(store.load_owner("coreml-campplus-v1").is_none());
        assert_eq!(store.load_remote_only().len(), 1);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn hybrid_embedder_acoustic_fallback_works() {
        let embedder = HybridSpeakerEmbedder::acoustic_only();
        assert!(!embedder.is_neural_active());
        assert_eq!(embedder.backend_id(), "acoustic-v2");
        assert_eq!(embedder.dimension(), ACOUSTIC_EMBEDDING_DIM);
    }

    /// Real Apple Neural Engine integration test:
    /// Downloads `CamPlusPlus.mlmodelc` (~14 MB, Apache-2.0) into `~/.cache/bugle/models/`,
    /// synthesizes real speech from distinct macOS voices via `say`, runs CoreML ANE inference,
    /// and verifies same-speaker clustering vs cross-speaker separation.
    #[cfg(target_os = "macos")]
    #[tokio::test]
    #[ignore = "downloads 14 MB CamPlusPlus CoreML model and invokes macOS say + Apple Neural Engine"]
    async fn coreml_campplus_ane_separates_real_voices() {
        use call_core::{cosine_similarity, SpeakerClusterer};
        use std::process::Command;
        use std::time::Instant;

        let model_path = ensure_coreml_speaker_model()
            .await
            .expect("ensure_coreml_speaker_model should succeed");
        assert!(model_path.exists(), "model path should exist on disk");

        let embedder = CoreMlSpeakerEmbedder::load(model_path)
            .expect("CoreMlSpeakerEmbedder should load CamPlusPlus.mlmodelc");

        let synth_cache_dir = dirs::cache_dir()
            .unwrap_or_else(std::env::temp_dir)
            .join(shared_types::brand::APP_SLUG)
            .join("test-fixtures")
            .join("synth");
        let _ = std::fs::create_dir_all(&synth_cache_dir);

        let synth = |_name: &str, voice: &str, text: &str| -> Vec<f32> {
            let mut h = 0xcbf2_9ce4_8422_2325u64;
            for b in voice.as_bytes().iter().chain(b"|").chain(text.as_bytes()) {
                h ^= *b as u64;
                h = h.wrapping_mul(0x0100_0000_01b3);
            }
            let wav_path = synth_cache_dir.join(format!("campplus-{h:016x}.wav"));
            if !wav_path.exists() {
                let tmp_wav =
                    synth_cache_dir.join(format!("campplus-{h:016x}.{}.tmp.wav", uuid::Uuid::new_v4()));
                let status = Command::new("say")
                    .args([
                        "-v",
                        voice,
                        "-o",
                        tmp_wav.to_str().unwrap(),
                        "--data-format=LEI16@16000",
                        text,
                    ])
                    .status()
                    .expect("failed to execute macOS say");
                assert!(status.success(), "say failed for voice {voice}");
                let _ = std::fs::rename(&tmp_wav, &wav_path);
            }
            let mut reader = hound::WavReader::open(&wav_path).unwrap();
            let channels = reader.spec().channels.max(1) as usize;
            let raw: Vec<f32> = reader
                .samples::<i16>()
                .map(|s| s.unwrap() as f32 / 32768.0)
                .collect();
            if channels == 1 {
                raw
            } else {
                raw.chunks(channels)
                    .map(|c| c.iter().sum::<f32>() / c.len() as f32)
                    .collect()
            }
        };

        // Pick 3 distinct built-in macOS voices (female neural + male formant + male vintage)
        // so cross-speaker similarity is not confounded by identical Siri neural vocoder artifacts.
        let sam_1 = synth(
            "sam_1",
            "Samantha",
            "Welcome back to the channel everyone, today we are comparing local neural models on Apple Silicon.",
        );
        let sam_2 = synth(
            "sam_2",
            "Samantha",
            "That makes total sense, let us check the latency benchmarks across both pipelines right now.",
        );
        let dan_1 = synth(
            "dan_1",
            "Fred",
            "Honestly I think the biggest bottleneck was averaging two voices together inside a ten second window.",
        );
        let dan_2 = synth(
            "dan_2",
            "Fred",
            "Right, once you split by segment timestamps and run embeddings on the neural engine it clears right up.",
        );
        let ralph_1 = synth(
            "ralph_1",
            "Eddy (English (US))",
            "Can we also make sure short one second interjections still cluster cleanly without drifting?",
        );

        let t0 = Instant::now();
        let e_sam_1 = embedder.embed(&sam_1).expect("sam_1 embed");
        let first_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let t1 = Instant::now();
        let e_sam_2 = embedder.embed(&sam_2).expect("sam_2 embed");
        let warm_ms = t1.elapsed().as_secs_f64() * 1000.0;
        let e_dan_1 = embedder.embed(&dan_1).expect("dan_1 embed");
        let e_dan_2 = embedder.embed(&dan_2).expect("dan_2 embed");
        let e_ralph_1 = embedder.embed(&ralph_1).expect("ralph_1 embed");

        // Short 1.2s clip (cyclic tiling test)
        let short_sam = &sam_2[..sam_2.len().min(19_200)];
        let e_sam_short = embedder.embed(short_sam).expect("short_sam embed");

        let sim_sam = cosine_similarity(&e_sam_1, &e_sam_2);
        let sim_sam_short = cosine_similarity(&e_sam_1, &e_sam_short);
        let sim_dan = cosine_similarity(&e_dan_1, &e_dan_2);
        let sim_sam_dan = cosine_similarity(&e_sam_1, &e_dan_1);
        let sim_dan_ralph = cosine_similarity(&e_dan_1, &e_ralph_1);
        let sim_sam_ralph = cosine_similarity(&e_sam_1, &e_ralph_1);

        // Measure steady-state warm end-to-end latency (Accelerate vDSP Fbank + CoreML ANE).
        let mut steady_min_ms = f64::INFINITY;
        let mut steady_sum_ms = 0.0f64;
        const STEADY_ITERS: usize = 20;
        for _ in 0..STEADY_ITERS {
            let s = Instant::now();
            let _ = embedder.embed(&sam_2).expect("steady sam_2 embed");
            let dt = s.elapsed().as_secs_f64() * 1000.0;
            if dt < steady_min_ms {
                steady_min_ms = dt;
            }
            steady_sum_ms += dt;
        }
        let steady_avg_ms = steady_sum_ms / (STEADY_ITERS as f64);

        eprintln!(
            "CAM++ CoreML ANE dim={} first={:.2}ms warm={:.2}ms steady_avg={:.2}ms steady_min={:.2}ms | same(Sam)={:.3} same(Sam-1.2s)={:.3} same(Dan)={:.3} | diff(Sam/Dan)={:.3} diff(Dan/Ralph)={:.3} diff(Sam/Ralph)={:.3}",
            e_sam_1.len(),
            first_ms,
            warm_ms,
            steady_avg_ms,
            steady_min_ms,
            sim_sam,
            sim_sam_short,
            sim_dan,
            sim_sam_dan,
            sim_dan_ralph,
            sim_sam_ralph
        );

        // Optional: if HUD_REAL_VOICE_DIR is set (e.g. dev-recorder/clips), verify real human
        // single-speaker dictation clips stay unified in 1 cluster and separate cleanly from TTS voices.
        if let Ok(real_dir) = std::env::var("HUD_REAL_VOICE_DIR") {
            let mut real_embs = Vec::new();
            if let Ok(entries) = std::fs::read_dir(&real_dir) {
                for entry in entries.flatten() {
                    let meta = std::fs::read_to_string(entry.path().join("meta.json"))
                        .unwrap_or_default();
                    if !meta.contains("\"live_dictation") {
                        continue;
                    }
                    let wav = entry.path().join("raw.wav");
                    if !wav.exists() {
                        continue;
                    }
                    if let Ok(mut reader) = hound::WavReader::open(&wav) {
                        let raw: Vec<f32> = reader
                            .samples::<i16>()
                            .flatten()
                            .map(|s| s as f32 / 32768.0)
                            .collect();
                        if raw.len() >= 12_000 {
                            if let Some(emb) = embedder.embed(&raw) {
                                real_embs.push((
                                    entry.file_name().to_string_lossy().to_string(),
                                    raw.len() as f32 / 16_000.0,
                                    emb,
                                ));
                            }
                        }
                    }
                }
            }
            if real_embs.len() >= 2 {
                let mut min_same = 1.0f32;
                for i in 0..real_embs.len() {
                    for j in (i + 1)..real_embs.len() {
                        let s = cosine_similarity(&real_embs[i].2, &real_embs[j].2);
                        if s < min_same {
                            min_same = s;
                        }
                        eprintln!(
                            "REAL same-human {} ({:.1}s) vs {} ({:.1}s) => sim={:.3}",
                            real_embs[i].0, real_embs[i].1, real_embs[j].0, real_embs[j].1, s
                        );
                    }
                }
                let real_vs_dan = cosine_similarity(&real_embs[0].2, &e_dan_1);
                let real_vs_sam = cosine_similarity(&real_embs[0].2, &e_sam_1);
                let real_vs_ralph = cosine_similarity(&real_embs[0].2, &e_ralph_1);
                eprintln!(
                    "REAL human min_same={:.3} | real_vs_dan={:.3} real_vs_sam={:.3} real_vs_ralph={:.3}",
                    min_same, real_vs_dan, real_vs_sam, real_vs_ralph
                );
                let mut rc =
                    SpeakerClusterer::new(embedder.backend_id(), embedder.default_threshold(), 8);
                for (_, dur, emb) in &real_embs {
                    rc.assign(emb, *dur);
                }
                assert_eq!(
                    rc.clusters().len(),
                    1,
                    "all real single-human clips must stay in 1 speaker cluster (min_same={min_same:.3})"
                );
            }
        }

        assert_eq!(e_sam_1.len(), 192, "CAM++ outputs 192-D embeddings");
        assert!(
            sim_sam > sim_sam_dan + 0.20,
            "same speaker Sam ({sim_sam:.3}) must strongly exceed Sam/Dan ({sim_sam_dan:.3})"
        );
        assert!(
            sim_dan > sim_dan_ralph + 0.15,
            "same speaker Dan ({sim_dan:.3}) must strongly exceed Dan/Ralph ({sim_dan_ralph:.3})"
        );

        let mut clusterer =
            SpeakerClusterer::new(embedder.backend_id(), embedder.default_threshold(), 8);
        let a1 = clusterer.assign(&e_sam_1, 4.0);
        let a2 = clusterer.assign(&e_dan_1, 4.0);
        let a3 = clusterer.assign(&e_sam_2, 4.0);
        let a4 = clusterer.assign(&e_dan_2, 4.0);
        let a5 = clusterer.assign(&e_ralph_1, 3.5);
        let a6 = clusterer.assign(&e_sam_short, 1.2);

        assert_ne!(a1.speaker_id, a2.speaker_id, "Sam and Dan must be distinct");
        assert_eq!(a1.speaker_id, a3.speaker_id, "Sam sentence 2 must match Sam");
        assert_eq!(a2.speaker_id, a4.speaker_id, "Dan sentence 2 must match Dan");
        assert_ne!(a2.speaker_id, a5.speaker_id, "Dan and Ralph must be distinct");
        assert_ne!(a1.speaker_id, a5.speaker_id, "Sam and Ralph must be distinct");
        assert_eq!(a1.speaker_id, a6.speaker_id, "Short 1.2s Sam clip must match Sam");
        assert_eq!(clusterer.clusters().len(), 3, "should find exactly 3 distinct speakers");
    }

    #[test]
    fn campplus_mil_optimizer_rewrites_52_blocks_and_patches_coremldata() {
        // Synthetic 52-block MIL matching the exact CamPlusPlus.mlmodelc structure.
        let mut mil = String::from(
            "program(1.0)\n{\nfunc main<ios17>(tensor<fp16, [1, 500, 80]> mel_features) {\n",
        );
        mil.push_str(
            "            tensor<fp16, [1, 128, 250]> x_in = relu(x = prev)[name = tensor<string, []>(\"x_in\")];\n",
        );
        for k in 0..52 {
            mil.push_str(&format!(
                "            tensor<fp16, [1, 128, 3]> p_{k} = avg_pool(x = x_in)[name = tensor<string, []>(\"p_{k}\")];\n\
                 \x20           tensor<int32, [1]> ax_{k} = const()[name = tensor<string, []>(\"ax_{k}\"), val = tensor<int32, [1]>([-1])];\n\
                 \x20           tensor<fp16, [1, 128, 3, 1]> ex_{k} = expand_dims(axes = ax_{k}, x = p_{k})[name = tensor<string, []>(\"ex_{k}\")];\n"
            ));
            if k == 0 {
                mil.push_str(
                    "            tensor<fp16, [1, 128, 3, 100]> fill_0_to_fp16 = const()[name = tensor<string, []>(\"fill_0_to_fp16\"), val = tensor<fp16, [1, 128, 3, 100]>(0)];\n",
                );
            }
            mil.push_str(&format!(
                "            tensor<fp16, [1, 128, 3, 100]> m_{k} = mul(x = ex_{k}, y = fill_0_to_fp16)[name = tensor<string, []>(\"m_{k}\")];\n\
                 \x20           tensor<int32, [3]> rs_{k} = const()[name = tensor<string, []>(\"rs_{k}\"), val = tensor<int32, [3]>([1, 128, -1])];\n\
                 \x20           tensor<fp16, [1, 128, 300]> r_{k} = reshape(shape = rs_{k}, x = m_{k})[name = tensor<string, []>(\"r_{k}\")];\n\
                 \x20           tensor<int32, [3]> sb_{k} = const()[name = tensor<string, []>(\"sb_{k}\"), val = tensor<int32, [3]>([0, 0, 0])];\n\
                 \x20           tensor<fp16, [1, 128, 250]> sec_{k} = slice_by_index(begin = sb_{k}, x = r_{k})[name = tensor<string, []>(\"sec_{k}\")];\n\
                 \x20           tensor<fp16, [1, 128, 250]> add_{k} = add(x = fglob_{k}, y = sec_{k})[name = tensor<string, []>(\"add_{k}\")];\n\
                 \x20           tensor<fp16, [64, 128, 1]> w1_{k} = const()[name = tensor<string, []>(\"w1_{k}\"), val = tensor<fp16, [64, 128, 1]>(0)];\n\
                 \x20           tensor<fp16, [1, 64, 250]> c1_{k} = conv(weight = w1_{k}, x = add_{k})[name = tensor<string, []>(\"c1_{k}\")];\n\
                 \x20           tensor<fp16, [1, 64, 250]> r1_{k} = relu(x = c1_{k})[name = tensor<string, []>(\"r1_{k}\")];\n\
                 \x20           tensor<fp16, [32, 64, 1]> w2_{k} = const()[name = tensor<string, []>(\"w2_{k}\"), val = tensor<fp16, [32, 64, 1]>(0)];\n\
                 \x20           tensor<fp16, [1, 32, 250]> c2_{k} = conv(weight = w2_{k}, x = r1_{k})[name = tensor<string, []>(\"c2_{k}\")];\n\
                 \x20           tensor<fp16, [1, 32, 250]> sig_{k} = sigmoid(x = c2_{k})[name = tensor<string, []>(\"sig_{k}\")];\n\
                 \x20           tensor<fp16, [1, 32, 250]> out_{k} = mul(x = floc_{k}, y = sig_{k})[name = tensor<string, []>(\"out_{k}\")];\n"
            ));
        }
        mil.push_str(
            "            tensor<fp16, []> c_num = const()[val = tensor<fp16, []>(0x1.f4p+7)];\n\
             \x20           tensor<fp16, []> c_den = const()[val = tensor<fp16, []>(0x1.074p-8)];\n\
             } -> (embedding);\n}\n",
        );

        let (rewritten, count) =
            rewrite_campplus_mil_for_ane_t300(&mil).expect("MIL rewrite should succeed");
        assert_eq!(count, 52);
        assert!(!rewritten.contains("avg_pool("));
        assert!(!rewritten.contains("fill_0_to_fp16"));
        assert!(rewritten.contains("tensor<fp16, [1, 300, 80]> mel_features"));
        assert!(rewritten.contains("tensor<fp16, [1, 128, 1]> opt_cam_0_ctx = add(x = fglob_0, y = fglob_0)"));
        assert!(rewritten.contains("tensor<fp16, [1, 32, 150]> out_51 = mul(x = floc_51, y = sig_51)"));
        assert!(rewritten.contains("0x1.2cp+7"));
        assert!(rewritten.contains("0x1.b78p-8"));

        // Re-running on already-optimized MIL returns None (idempotent guard).
        assert!(rewrite_campplus_mil_for_ane_t300(&rewritten).is_none());

        // coremldata.bin varint patch: 500 (f4 03) -> 300 (ac 02).
        let fake_cd = vec![0x0a, 0x0c, 0x04, 0x01, 0xf4, 0x03, 0x50, 0x10];
        let patched = patch_campplus_coremldata_t500_to_t300(&fake_cd).expect("varint patch");
        assert_eq!(patched, vec![0x0a, 0x0c, 0x04, 0x01, 0xac, 0x02, 0x50, 0x10]);
        assert!(patch_campplus_coremldata_t500_to_t300(&patched).is_none());

        // Short (< 5 bytes) coremldata buffers must return None cleanly without panicking.
        for len in 0..5 {
            assert!(patch_campplus_coremldata_t500_to_t300(&vec![0u8; len]).is_none());
        }
    }

    #[test]
    fn voiceprint_store_rejects_zero_norm_embedding() {
        let dir = std::env::temp_dir().join(format!(
            "hud-vp-zero-norm-{}",
            uuid::Uuid::new_v4()
        ));
        let store = VoiceprintStore::new(&dir);
        store
            .upsert(SavedVoiceprint {
                id: OWNER_VOICEPRINT_ID.to_string(),
                name: "Me".to_string(),
                backend_id: "coreml-campplus-v1".to_string(),
                embedding: vec![0.0; 192],
                sample_count: 1,
            })
            .unwrap();
        assert!(
            store.load_all().is_empty(),
            "zero-norm voiceprint must be rejected so Voice Lock cannot break"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn voiceprint_store_replaces_owner_embeddings_and_preserves_remote_speakers() {
        let dir = std::env::temp_dir().join(format!(
            "hud-vp-replace-owner-{}",
            uuid::Uuid::new_v4()
        ));
        let store = VoiceprintStore::new(&dir);
        let backend = "acoustic-v1";

        // Seed a remote speaker voiceprint that must never be affected.
        store
            .upsert(SavedVoiceprint {
                id: "remote-alex".to_string(),
                name: "Alex Rivera".to_string(),
                backend_id: backend.to_string(),
                embedding: vec![0.0, 0.0, 1.0],
                sample_count: 2,
            })
            .unwrap();

        let e1 = vec![1.0, 0.0, 0.0];
        let e2_bad = vec![0.0, 1.0, 0.0];
        let e3 = vec![0.98, 0.2, 0.0];

        // Build centroid with all 3 (contaminated by e2_bad), then rebuild without e2_bad.
        let vp_all = store
            .replace_owner_embeddings(backend, &[e1.clone(), e2_bad.clone(), e3.clone()])
            .unwrap()
            .expect("owner saved");
        assert_eq!(vp_all.sample_count, 3);
        let sim_bad_before = cosine_similarity(&vp_all.embedding, &e2_bad);

        let vp_clean = store
            .replace_owner_embeddings(backend, &[e1.clone(), e3.clone()])
            .unwrap()
            .expect("rebuilt owner saved");
        assert_eq!(vp_clean.sample_count, 2);
        let sim_bad_after = cosine_similarity(&vp_clean.embedding, &e2_bad);
        assert!(
            sim_bad_after < sim_bad_before - 0.3,
            "removing outlier sample should dramatically reduce similarity to removed sample: before={sim_bad_before:.3}, after={sim_bad_after:.3}"
        );
        assert!(
            cosine_similarity(&vp_clean.embedding, &e1) > 0.98,
            "remaining samples must dominate rebuilt centroid"
        );

        // Removing the last sample clears owner while preserving remote speakers.
        assert!(store.replace_owner_embeddings(backend, &[]).unwrap().is_none());
        assert!(store.load_owner(backend).is_none());
        assert_eq!(store.load_remote_only().len(), 1);
        assert_eq!(store.load_remote_only()[0].name, "Alex Rivera");

        let _ = std::fs::remove_dir_all(&dir);
    }
}
