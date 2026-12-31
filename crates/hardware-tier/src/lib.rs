//! Automatic hardware detection and STT-first feature tiering for Bugle.
//!
//! Speech-to-Text is **always** supported across every hardware tier (scaling model footprint down
//! on constrained machines so live dictation stays responsive). Heavy optional features — especially
//! the built-in local LLM (`bugle-llm`) — are **off by default on Tiers 0–2** in favor of frontier
//! cloud API keys (BYOK) or Ollama, and enabled by default only on Tier 3 (`≥24 GB` Apple Silicon
//! or `≥32 GB` RAM with GPU acceleration).

pub mod probe;

use std::sync::OnceLock;

use shared_types::{
    AppSettings, GpuAccelerationClass, HardwareFeatureRecommendation, HardwareProfile,
    HardwareTierId, HardwareTierReport, ProviderKind,
};

pub const STT_MODEL_PARAKEET: &str = "parakeet-tdt-0.6b-v2";
pub const STT_MODEL_SMALL_EN_COMPACT: &str = "small.en-q5_1";
pub const STT_MODEL_BASE_EN_COMPACT: &str = "base.en-q5_1";

pub const LLM_MODEL_0_8B: &str = "qwen3.5-0.8b-q4";
pub const LLM_MODEL_2B: &str = "qwen3.5-2b-q4";
pub const LLM_MODEL_4B: &str = "qwen3.5-4b-q4";

/// Minimum free disk space (GB) before forcing Tier 0 (Voice Lite) to avoid filling the drive
/// with larger STT / Dashcam caches.
pub const MIN_DISK_GB_FOR_STANDARD_STT: u32 = 2;

static CACHED_HOST_REPORT: OnceLock<HardwareTierReport> = OnceLock::new();

/// Returns the cached hardware tier report for this machine (computed once in <5 ms).
pub fn cached_hardware_tier() -> HardwareTierReport {
    CACHED_HOST_REPORT.get_or_init(detect_hardware_tier).clone()
}

/// Probes the current host fresh and classifies its hardware tier.
pub fn detect_hardware_tier() -> HardwareTierReport {
    let profile = probe::probe_host_hardware();
    classify_hardware(profile)
}

/// Pure, deterministic classifier mapping any [`HardwareProfile`] to a [`HardwareTierReport`].
pub fn classify_hardware(profile: HardwareProfile) -> HardwareTierReport {
    let ram = profile.total_ram_gb;
    let cores = profile.physical_cores.max(profile.logical_cores).max(1);
    let has_gpu = profile.gpu_class != GpuAccelerationClass::CpuOnly;
    let low_disk = profile.free_disk_gb < MIN_DISK_GB_FOR_STANDARD_STT;

    let tier = if low_disk
        || ram < 8
        || cores < 4
        || (ram < 12 && !has_gpu)
    {
        HardwareTierId::VoiceLite
    } else if (profile.apple_silicon && ram >= 24) || (has_gpu && ram >= 32) {
        HardwareTierId::Pro
    } else if ram >= 16 {
        HardwareTierId::Balanced
    } else {
        HardwareTierId::VoiceCore
    };

    let mut warnings = Vec::new();
    if low_disk {
        warnings.push(format!(
            "Low free disk space ({} GB available) — using compact speech models and smaller Dashcam cache.",
            profile.free_disk_gb
        ));
    }
    if ram < 8 {
        warnings.push(format!(
            "Detected {} GB RAM — using ultra-light speech-to-text with built-in local AI turned off to keep dictation snappy.",
            ram
        ));
    }

    let recommendation = match tier {
        HardwareTierId::VoiceLite => {
            let ultra_light = ram < 6 || cores < 4 || profile.free_disk_gb < 1;
            let (stt_model_id, stt_label) = if ultra_light {
                (
                    STT_MODEL_BASE_EN_COMPACT.to_string(),
                    "Whisper Base Compact (~57 MB)".to_string(),
                )
            } else {
                (
                    STT_MODEL_SMALL_EN_COMPACT.to_string(),
                    "Whisper Small Compact (~181 MB)".to_string(),
                )
            };
            HardwareFeatureRecommendation {
                stt_model_id,
                stt_label,
                stt_streaming_model_id: "same".to_string(),
                local_llm_default_enabled: false,
                local_llm_opt_in_supported: false,
                recommended_local_llm_id: LLM_MODEL_0_8B.to_string(),
                local_llm_guidance: "Built-in local AI is off to protect dictation speed. Add an OpenAI, Anthropic, or Gemini API key for Ask HUD & Anchor Pill.".to_string(),
                watching_default_enabled: false,
                ocr_default_enabled: false,
                watch_interval_ms: 10_000,
                dashcam_max_storage_mb: 512,
                stt_idle_evict_secs: 180,
                voice_lora_supported: false,
            }
        }
        HardwareTierId::VoiceCore => HardwareFeatureRecommendation {
            stt_model_id: STT_MODEL_PARAKEET.to_string(),
            stt_label: "Parakeet TDT 0.6B v2 (~616 MB)".to_string(),
            stt_streaming_model_id: "auto".to_string(),
            local_llm_default_enabled: false,
            local_llm_opt_in_supported: true,
            recommended_local_llm_id: LLM_MODEL_0_8B.to_string(),
            local_llm_guidance: "Built-in local AI is off by default so 8–12 GB machines stay snappy. Recommended: add a frontier API key (OpenAI, Anthropic, or Gemini), or opt into Qwen3.5 0.8B if you need offline AI.".to_string(),
            watching_default_enabled: true,
            ocr_default_enabled: true,
            watch_interval_ms: 5_000,
            dashcam_max_storage_mb: 1_024,
            stt_idle_evict_secs: 300,
            voice_lora_supported: false,
        },
        HardwareTierId::Balanced => {
            let recommended_local_llm_id = if has_gpu {
                LLM_MODEL_2B.to_string()
            } else {
                LLM_MODEL_0_8B.to_string()
            };
            let opt_in_label = if has_gpu { "Qwen3.5 2B" } else { "Qwen3.5 0.8B" };
            HardwareFeatureRecommendation {
                stt_model_id: STT_MODEL_PARAKEET.to_string(),
                stt_label: "Parakeet TDT 0.6B v2 (~616 MB)".to_string(),
                stt_streaming_model_id: "auto".to_string(),
                local_llm_default_enabled: false,
                local_llm_opt_in_supported: true,
                recommended_local_llm_id,
                local_llm_guidance: format!(
                    "Built-in local AI is off by default — frontier cloud models via API key give much stronger answers with 0 MB local RAM. You can still opt into {opt_in_label} anytime for offline use."
                ),
                watching_default_enabled: true,
                ocr_default_enabled: true,
                watch_interval_ms: 3_000,
                dashcam_max_storage_mb: 2_048,
                stt_idle_evict_secs: 600,
                voice_lora_supported: has_gpu,
            }
        }
        HardwareTierId::Pro => HardwareFeatureRecommendation {
            stt_model_id: STT_MODEL_PARAKEET.to_string(),
            stt_label: "Parakeet TDT 0.6B v2 (~616 MB)".to_string(),
            stt_streaming_model_id: "auto".to_string(),
            local_llm_default_enabled: true,
            local_llm_opt_in_supported: true,
            recommended_local_llm_id: LLM_MODEL_4B.to_string(),
            local_llm_guidance: "Enough unified/GPU memory to run Qwen3.5 4B locally alongside flagship dictation (or pair with a frontier API key for heaviest reasoning).".to_string(),
            watching_default_enabled: true,
            ocr_default_enabled: true,
            watch_interval_ms: 2_500,
            dashcam_max_storage_mb: 4_096,
            stt_idle_evict_secs: 1_200,
            voice_lora_supported: true,
        },
    };

    let gpu_label = match profile.gpu_class {
        GpuAccelerationClass::AppleSiliconUnified => "Apple Silicon",
        GpuAccelerationClass::DiscreteGpu => "Discrete GPU",
        GpuAccelerationClass::CpuOnly => "CPU-only",
    };
    let summary = format!(
        "Tier {} ({}) · {} GB RAM · {} cores · {} · {} GB free",
        tier.number(),
        tier.label(),
        profile.total_ram_gb,
        cores,
        gpu_label,
        profile.free_disk_gb
    );

    HardwareTierReport {
        tier,
        tier_number: tier.number(),
        tier_label: tier.label().to_string(),
        summary,
        profile,
        recommendation,
        warnings,
    }
}

/// Applies the recommended hardware-tier defaults to `settings`.
///
/// Intended strictly for:
/// 1. Brand-new first-run initialization (when `settings.json` does not exist yet), or
/// 2. Explicit user action ("Apply Recommended Defaults" in Settings).
///
/// Returns `true` if any field changed.
pub fn apply_recommended_defaults(
    settings: &mut AppSettings,
    report: &HardwareTierReport,
) -> bool {
    let rec = &report.recommendation;
    let mut changed = false;

    if settings.stt.model != rec.stt_model_id {
        settings.stt.model = rec.stt_model_id.clone();
        changed = true;
    }
    let desired_streaming = Some(rec.stt_streaming_model_id.clone());
    if settings.stt.streaming_model != desired_streaming {
        settings.stt.streaming_model = desired_streaming;
        changed = true;
    }
    if settings.local_chatbot_enabled != rec.local_llm_default_enabled {
        settings.local_chatbot_enabled = rec.local_llm_default_enabled;
        changed = true;
    }
    if settings.primary_model.provider == ProviderKind::Embedded
        && settings.primary_model.model != rec.recommended_local_llm_id
    {
        settings.primary_model.model = rec.recommended_local_llm_id.clone();
        changed = true;
    }
    if settings.watcher_model.provider == ProviderKind::Embedded
        && settings.watcher_model.model != rec.recommended_local_llm_id
    {
        settings.watcher_model.model = rec.recommended_local_llm_id.clone();
        changed = true;
    }
    if settings.anchor_pill.local_model.provider == ProviderKind::Embedded
        && settings.anchor_pill.local_model.model != rec.recommended_local_llm_id
    {
        settings.anchor_pill.local_model.model = rec.recommended_local_llm_id.clone();
        changed = true;
    }
    if settings.watching_enabled != rec.watching_default_enabled {
        settings.watching_enabled = rec.watching_default_enabled;
        changed = true;
    }
    if settings.enable_ocr != rec.ocr_default_enabled {
        settings.enable_ocr = rec.ocr_default_enabled;
        changed = true;
    }
    if settings.watch_interval_ms != rec.watch_interval_ms {
        settings.watch_interval_ms = rec.watch_interval_ms;
        changed = true;
    }
    if settings.dashcam.max_disk_mb != rec.dashcam_max_storage_mb {
        settings.dashcam.max_disk_mb = rec.dashcam_max_storage_mb;
        changed = true;
    }

    changed
}

/// Evaluates non-blocking resource warnings when the user manually enables heavier settings
/// than their detected hardware tier comfortably supports.
pub fn evaluate_settings_warnings(
    settings: &AppSettings,
    report: &HardwareTierReport,
) -> Vec<String> {
    let mut out = Vec::new();
    let ram = report.profile.total_ram_gb;

    if settings.local_chatbot_enabled {
        let model_id = if settings.primary_model.provider == ProviderKind::Embedded {
            settings.primary_model.model.to_ascii_lowercase()
        } else if settings.anchor_pill.local_model.provider == ProviderKind::Embedded {
            settings.anchor_pill.local_model.model.to_ascii_lowercase()
        } else {
            String::new()
        };
        if report.tier == HardwareTierId::VoiceLite {
            out.push(format!(
                "Built-in local AI is enabled on a Tier 0 ({ram} GB RAM) machine — this may cause swap pressure and slow down dictation. Consider pausing local AI and using a cloud API key."
            ));
        } else if model_id.contains("4b") && ram < 24 {
            out.push(format!(
                "Qwen3.5 4B uses ~4 GB active RAM; on {ram} GB RAM this may compete with dictation and other apps. Consider Qwen3.5 2B/0.8B or a cloud API key."
            ));
        } else if model_id.contains("2b") && ram < 16 {
            out.push(format!(
                "Qwen3.5 2B uses ~2.2 GB active RAM; on {ram} GB RAM consider Qwen3.5 0.8B or a cloud API key."
            ));
        }
    }

    if report.tier == HardwareTierId::VoiceLite
        && (settings.stt.model.to_ascii_lowercase().contains("large-v3")
            || settings.stt.model.to_ascii_lowercase().contains("parakeet"))
    {
        out.push(format!(
            "Speech model `{}` may feel slow or heavy on Tier 0 ({ram} GB RAM). Recommended: `{}`.",
            settings.stt.model, report.recommendation.stt_model_id
        ));
    }

    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn profile(
        ram_gb: u32,
        cores: u32,
        gpu_class: GpuAccelerationClass,
        free_disk_gb: u32,
    ) -> HardwareProfile {
        let gib = 1024u64 * 1024 * 1024;
        HardwareProfile {
            os: if gpu_class == GpuAccelerationClass::AppleSiliconUnified {
                "macos".into()
            } else {
                "linux".into()
            },
            arch: if gpu_class == GpuAccelerationClass::AppleSiliconUnified {
                "aarch64".into()
            } else {
                "x86_64".into()
            },
            total_ram_bytes: u64::from(ram_gb) * gib,
            total_ram_gb: ram_gb,
            logical_cores: cores,
            physical_cores: cores,
            gpu_class,
            apple_silicon: gpu_class == GpuAccelerationClass::AppleSiliconUnified,
            free_disk_bytes: u64::from(free_disk_gb) * gib,
            free_disk_gb,
            chip_name: None,
        }
    }

    #[test]
    fn tier_0_voice_lite_supports_stt_on_4gb_and_low_disk_machines() {
        let r_4gb = classify_hardware(profile(4, 2, GpuAccelerationClass::CpuOnly, 40));
        assert_eq!(r_4gb.tier, HardwareTierId::VoiceLite);
        assert_eq!(r_4gb.tier_number, 0);
        assert_eq!(r_4gb.recommendation.stt_model_id, STT_MODEL_BASE_EN_COMPACT);
        assert!(!r_4gb.recommendation.local_llm_default_enabled);
        assert!(!r_4gb.recommendation.watching_default_enabled);

        let r_8gb_cpu = classify_hardware(profile(8, 4, GpuAccelerationClass::CpuOnly, 50));
        assert_eq!(r_8gb_cpu.tier, HardwareTierId::VoiceLite);
        assert_eq!(
            r_8gb_cpu.recommendation.stt_model_id,
            STT_MODEL_SMALL_EN_COMPACT
        );
        assert!(!r_8gb_cpu.recommendation.local_llm_default_enabled);

        let r_low_disk = classify_hardware(profile(
            32,
            12,
            GpuAccelerationClass::AppleSiliconUnified,
            1,
        ));
        assert_eq!(r_low_disk.tier, HardwareTierId::VoiceLite);
        assert!(!r_low_disk.warnings.is_empty());
    }

    #[test]
    fn tier_1_voice_core_8gb_apple_silicon_uses_parakeet_and_disables_local_llm() {
        let r = classify_hardware(profile(8, 8, GpuAccelerationClass::AppleSiliconUnified, 80));
        assert_eq!(r.tier, HardwareTierId::VoiceCore);
        assert_eq!(r.tier_number, 1);
        assert_eq!(r.recommendation.stt_model_id, STT_MODEL_PARAKEET);
        assert!(!r.recommendation.local_llm_default_enabled);
        assert!(r.recommendation.local_llm_opt_in_supported);
        assert_eq!(r.recommendation.recommended_local_llm_id, LLM_MODEL_0_8B);
        assert!(r.recommendation.watching_default_enabled);
    }

    #[test]
    fn tier_2_balanced_16gb_keeps_local_llm_off_by_default_and_recommends_api_key() {
        let r_mac = classify_hardware(profile(
            16,
            10,
            GpuAccelerationClass::AppleSiliconUnified,
            120,
        ));
        assert_eq!(r_mac.tier, HardwareTierId::Balanced);
        assert_eq!(r_mac.tier_number, 2);
        assert_eq!(r_mac.recommendation.stt_model_id, STT_MODEL_PARAKEET);
        assert!(!r_mac.recommendation.local_llm_default_enabled);
        assert!(r_mac.recommendation.local_llm_opt_in_supported);
        assert_eq!(r_mac.recommendation.recommended_local_llm_id, LLM_MODEL_2B);
        assert!(r_mac.recommendation.voice_lora_supported);
        assert!(r_mac
            .recommendation
            .local_llm_guidance
            .to_ascii_lowercase()
            .contains("api key"));

        // 16 GB CPU-only stays Balanced, recommends 0.8B if user opts in, no GPU LoRA
        let r_cpu = classify_hardware(profile(16, 8, GpuAccelerationClass::CpuOnly, 120));
        assert_eq!(r_cpu.tier, HardwareTierId::Balanced);
        assert!(!r_cpu.recommendation.local_llm_default_enabled);
        assert_eq!(
            r_cpu.recommendation.recommended_local_llm_id,
            LLM_MODEL_0_8B
        );
        assert!(!r_cpu.recommendation.voice_lora_supported);
    }

    #[test]
    fn tier_3_pro_24gb_apple_silicon_or_32gb_gpu_enables_4b_local_llm() {
        let r_mac = classify_hardware(profile(
            24,
            10,
            GpuAccelerationClass::AppleSiliconUnified,
            200,
        ));
        assert_eq!(r_mac.tier, HardwareTierId::Pro);
        assert_eq!(r_mac.tier_number, 3);
        assert_eq!(r_mac.recommendation.stt_model_id, STT_MODEL_PARAKEET);
        assert!(r_mac.recommendation.local_llm_default_enabled);
        assert_eq!(r_mac.recommendation.recommended_local_llm_id, LLM_MODEL_4B);
        assert!(r_mac.recommendation.voice_lora_supported);

        let r_gpu = classify_hardware(profile(32, 16, GpuAccelerationClass::DiscreteGpu, 200));
        assert_eq!(r_gpu.tier, HardwareTierId::Pro);
        assert!(r_gpu.recommendation.local_llm_default_enabled);

        // 32 GB CPU-only stays Balanced (no GPU acceleration for 4B local LLM)
        let r_cpu32 = classify_hardware(profile(32, 16, GpuAccelerationClass::CpuOnly, 200));
        assert_eq!(r_cpu32.tier, HardwareTierId::Balanced);
        assert!(!r_cpu32.recommendation.local_llm_default_enabled);
    }

    #[test]
    fn apply_recommended_defaults_and_override_warnings_behave_cleanly() {
        let r16 = classify_hardware(profile(
            16,
            10,
            GpuAccelerationClass::AppleSiliconUnified,
            100,
        ));
        let mut settings = AppSettings::default();
        assert!(apply_recommended_defaults(&mut settings, &r16));
        assert!(!settings.local_chatbot_enabled);
        assert_eq!(settings.stt.model, STT_MODEL_PARAKEET);
        assert_eq!(settings.anchor_pill.local_model.model, LLM_MODEL_2B);
        assert!(evaluate_settings_warnings(&settings, &r16).is_empty());

        // Second call is idempotent
        assert!(!apply_recommended_defaults(&mut settings, &r16));

        // Manually enabling 4B on 16 GB produces a helpful warning
        settings.local_chatbot_enabled = true;
        settings.primary_model.provider = ProviderKind::Embedded;
        settings.primary_model.model = LLM_MODEL_4B.to_string();
        let warnings = evaluate_settings_warnings(&settings, &r16);
        assert_eq!(warnings.len(), 1);
        assert!(warnings[0].contains("4B"));
    }

    #[test]
    fn linux_meminfo_parser_and_host_probe_work() {
        let sample = "MemTotal:       16384000 kB\nMemFree:         2048000 kB\n";
        assert_eq!(
            probe::parse_linux_memtotal_bytes(sample),
            Some(16_384_000 * 1024)
        );
        let host = detect_hardware_tier();
        assert!(host.profile.total_ram_gb >= 1);
        assert!(host.profile.logical_cores >= 1);
        assert!(!host.recommendation.stt_model_id.is_empty());
    }
}
