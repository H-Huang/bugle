//! Lightweight, lock-free-friendly runtime profiling for the Dashcam / Context snapshot pipeline.
//!
//! Tracks per-stage timings (`inspect`, `exclude_windows`, `capture`, `ocr`, `redact`, `store`,
//! `total`) over a bounded 60-tick ring buffer plus cumulative counters and a recent-slow-ticks
//! log (`>= 500 ms`) so background slowness is immediately visible in Settings, `/api/perf`, and
//! backend tracing logs.

use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::sync::OnceLock;

const MAX_TICK_WINDOW: usize = 60;
const MAX_SLOW_TICKS: usize = 10;
pub const SLOW_TICK_THRESHOLD_MS: f64 = 500.0;

#[inline]
fn round_tenth(ms: f64) -> f64 {
    (ms * 10.0).round() / 10.0
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct StageLatencySummary {
    pub avg_ms: f64,
    pub p95_ms: f64,
    pub max_ms: f64,
    pub last_ms: f64,
    pub samples: usize,
}

impl StageLatencySummary {
    pub fn from_samples(values: &[f64]) -> Self {
        if values.is_empty() {
            return Self::default();
        }
        let samples = values.len();
        let last_ms = round_tenth(*values.last().unwrap_or(&0.0));
        let sum: f64 = values.iter().copied().sum();
        let avg_ms = round_tenth(sum / samples as f64);

        let mut sorted: Vec<f64> = values.to_vec();
        sorted.sort_by(|a, b| a.total_cmp(b));
        let max_ms = round_tenth(*sorted.last().unwrap_or(&0.0));
        let p95_idx = ((samples.saturating_sub(1)) as f64 * 0.95).ceil() as usize;
        let p95_ms = round_tenth(sorted[p95_idx.min(samples - 1)]);

        Self {
            avg_ms,
            p95_ms,
            max_ms,
            last_ms,
            samples,
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PipelineTickSample {
    pub ts_ms: i64,
    pub force_capture: bool,
    pub outcome: String,
    pub app_name: String,
    pub total_ms: f64,
    pub inspect_ms: f64,
    pub exclude_windows_ms: f64,
    pub capture_ms: f64,
    pub ocr_ms: f64,
    pub redact_ms: f64,
    pub store_ms: f64,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PipelineStageStats {
    pub total: StageLatencySummary,
    pub inspect: StageLatencySummary,
    pub exclude_windows: StageLatencySummary,
    pub capture: StageLatencySummary,
    pub ocr: StageLatencySummary,
    pub redact: StageLatencySummary,
    pub store: StageLatencySummary,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PipelinePerfSnapshot {
    pub total_ticks: u64,
    pub unchanged_skips: u64,
    pub changed_snapshots: u64,
    pub redacted_ticks: u64,
    pub ocr_runs: u64,
    pub ocr_reused: u64,
    pub slow_ticks: u64,
    pub dictation_yields: u64,
    pub window_size: usize,
    pub stages: PipelineStageStats,
    pub last_tick: Option<PipelineTickSample>,
    pub recent_slow_ticks: Vec<PipelineTickSample>,
}

#[derive(Default)]
struct PerfInner {
    total_ticks: u64,
    unchanged_skips: u64,
    changed_snapshots: u64,
    redacted_ticks: u64,
    ocr_runs: u64,
    ocr_reused: u64,
    slow_ticks: u64,
    dictation_yields: u64,
    recent: VecDeque<PipelineTickSample>,
    recent_slow: VecDeque<PipelineTickSample>,
}

#[derive(Default)]
pub struct PipelinePerfTracker {
    inner: Mutex<PerfInner>,
}

impl PipelinePerfTracker {
    pub fn record_tick(&self, mut sample: PipelineTickSample, ocr_ran: bool, ocr_reused: bool) {
        sample.total_ms = round_tenth(sample.total_ms);
        sample.inspect_ms = round_tenth(sample.inspect_ms);
        sample.exclude_windows_ms = round_tenth(sample.exclude_windows_ms);
        sample.capture_ms = round_tenth(sample.capture_ms);
        sample.ocr_ms = round_tenth(sample.ocr_ms);
        sample.redact_ms = round_tenth(sample.redact_ms);
        sample.store_ms = round_tenth(sample.store_ms);

        let mut g = self.inner.lock();
        g.total_ticks = g.total_ticks.saturating_add(1);
        match sample.outcome.as_str() {
            "unchanged_probe" | "unchanged_post_capture" => {
                g.unchanged_skips = g.unchanged_skips.saturating_add(1);
            }
            "changed" => {
                g.changed_snapshots = g.changed_snapshots.saturating_add(1);
            }
            "redacted" => {
                g.redacted_ticks = g.redacted_ticks.saturating_add(1);
            }
            _ => {}
        }
        if ocr_ran {
            g.ocr_runs = g.ocr_runs.saturating_add(1);
        }
        if ocr_reused {
            g.ocr_reused = g.ocr_reused.saturating_add(1);
        }
        if sample.total_ms >= SLOW_TICK_THRESHOLD_MS {
            g.slow_ticks = g.slow_ticks.saturating_add(1);
            if g.recent_slow.len() >= MAX_SLOW_TICKS {
                g.recent_slow.pop_front();
            }
            g.recent_slow.push_back(sample.clone());
        }
        if g.recent.len() >= MAX_TICK_WINDOW {
            g.recent.pop_front();
        }
        g.recent.push_back(sample);
    }

    pub fn record_dictation_yield(&self) {
        let mut g = self.inner.lock();
        g.dictation_yields = g.dictation_yields.saturating_add(1);
    }

    pub fn snapshot(&self) -> PipelinePerfSnapshot {
        let g = self.inner.lock();
        let total_vals: Vec<f64> = g.recent.iter().map(|s| s.total_ms).collect();
        let inspect_vals: Vec<f64> = g.recent.iter().map(|s| s.inspect_ms).collect();
        let exclude_vals: Vec<f64> = g.recent.iter().map(|s| s.exclude_windows_ms).collect();
        let capture_vals: Vec<f64> = g.recent.iter().map(|s| s.capture_ms).collect();
        // Report OCR timings across ticks where Vision OCR actually executed so real OCR
        // latency isn't diluted to near-zero by unchanged / AX-rich / cooldown-reused ticks.
        let ocr_vals: Vec<f64> = g
            .recent
            .iter()
            .filter(|s| s.ocr_ms > 0.0)
            .map(|s| s.ocr_ms)
            .collect();
        let redact_vals: Vec<f64> = g
            .recent
            .iter()
            .filter(|s| s.redact_ms > 0.0)
            .map(|s| s.redact_ms)
            .collect();
        let store_vals: Vec<f64> = g
            .recent
            .iter()
            .filter(|s| s.store_ms > 0.0)
            .map(|s| s.store_ms)
            .collect();

        PipelinePerfSnapshot {
            total_ticks: g.total_ticks,
            unchanged_skips: g.unchanged_skips,
            changed_snapshots: g.changed_snapshots,
            redacted_ticks: g.redacted_ticks,
            ocr_runs: g.ocr_runs,
            ocr_reused: g.ocr_reused,
            slow_ticks: g.slow_ticks,
            dictation_yields: g.dictation_yields,
            window_size: g.recent.len(),
            stages: PipelineStageStats {
                total: StageLatencySummary::from_samples(&total_vals),
                inspect: StageLatencySummary::from_samples(&inspect_vals),
                exclude_windows: StageLatencySummary::from_samples(&exclude_vals),
                capture: StageLatencySummary::from_samples(&capture_vals),
                ocr: StageLatencySummary::from_samples(&ocr_vals),
                redact: StageLatencySummary::from_samples(&redact_vals),
                store: StageLatencySummary::from_samples(&store_vals),
            },
            last_tick: g.recent.back().cloned(),
            recent_slow_ticks: g.recent_slow.iter().cloned().collect(),
        }
    }

    pub fn reset(&self) {
        let mut g = self.inner.lock();
        *g = PerfInner::default();
    }
}

pub fn global_pipeline_perf() -> &'static PipelinePerfTracker {
    static TRACKER: OnceLock<PipelinePerfTracker> = OnceLock::new();
    TRACKER.get_or_init(PipelinePerfTracker::default)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stage_latency_summary_computes_avg_p95_max_last() {
        let samples = vec![10.0, 20.0, 30.0, 40.0, 50.0, 100.0];
        let summary = StageLatencySummary::from_samples(&samples);
        assert_eq!(summary.samples, 6);
        assert_eq!(summary.avg_ms, 41.7);
        assert_eq!(summary.p95_ms, 100.0);
        assert_eq!(summary.max_ms, 100.0);
        assert_eq!(summary.last_ms, 100.0);
    }

    #[test]
    fn tracker_aggregates_counters_and_slow_ticks() {
        let tracker = PipelinePerfTracker::default();
        tracker.record_tick(
            PipelineTickSample {
                ts_ms: 1,
                force_capture: false,
                outcome: "unchanged_probe".to_string(),
                app_name: "Orca".to_string(),
                total_ms: 18.4,
                inspect_ms: 4.1,
                exclude_windows_ms: 2.0,
                capture_ms: 12.1,
                ocr_ms: 0.0,
                redact_ms: 0.0,
                store_ms: 0.0,
            },
            false,
            false,
        );
        tracker.record_tick(
            PipelineTickSample {
                ts_ms: 2,
                force_capture: true,
                outcome: "changed".to_string(),
                app_name: "Chrome".to_string(),
                total_ms: 612.8,
                inspect_ms: 15.0,
                exclude_windows_ms: 3.0,
                capture_ms: 85.0,
                ocr_ms: 480.0,
                redact_ms: 5.0,
                store_ms: 24.8,
            },
            true,
            false,
        );
        tracker.record_dictation_yield();

        let snap = tracker.snapshot();
        assert_eq!(snap.total_ticks, 2);
        assert_eq!(snap.unchanged_skips, 1);
        assert_eq!(snap.changed_snapshots, 1);
        assert_eq!(snap.ocr_runs, 1);
        assert_eq!(snap.slow_ticks, 1);
        assert_eq!(snap.dictation_yields, 1);
        assert_eq!(snap.stages.ocr.samples, 1);
        assert_eq!(snap.stages.ocr.avg_ms, 480.0);
        assert_eq!(snap.recent_slow_ticks.len(), 1);
        assert_eq!(snap.recent_slow_ticks[0].app_name, "Chrome");
    }
}
