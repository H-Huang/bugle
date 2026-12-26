use chrono::{DateTime, Duration, Utc};
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use uuid::Uuid;

const DEFAULT_LEASE_TTL_SECS: u64 = 300;
const MAX_LEASE_TTL_SECS: u64 = 3600;

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub enum AudioStreamKind {
    Microphone,
    SystemAudio,
    Both,
}

impl AudioStreamKind {
    pub fn needs_mic(self) -> bool {
        matches!(self, Self::Microphone | Self::Both)
    }

    pub fn needs_system_audio(self) -> bool {
        matches!(self, Self::SystemAudio | Self::Both)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TranscriptionLeaseRequest {
    pub sources: AudioStreamKind,
    #[serde(default)]
    pub diarize: bool,
    #[serde(default)]
    pub vocab_hints: Vec<String>,
    /// Auto-expiry TTL in seconds (clamped to 10..=3600, defaults to 300s).
    #[serde(default)]
    pub ttl_secs: Option<u64>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct TranscriptionLeaseInfo {
    pub lease_id: String,
    pub owner_tool_id: String,
    pub sources: AudioStreamKind,
    pub diarize: bool,
    pub vocab_hints: Vec<String>,
    pub created_at: DateTime<Utc>,
    pub expires_at: DateTime<Utc>,
}

/// Summary of ref-counted live audio pipeline demand before/after a lease change.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct LeaseTransition {
    pub mic_needed: bool,
    pub system_audio_needed: bool,
    pub mic_changed: bool,
    pub system_audio_changed: bool,
    pub active_lease_count: usize,
}

#[derive(Debug, Default)]
struct LeaseManagerInner {
    leases: HashMap<String, TranscriptionLeaseInfo>,
    /// Last aggregate demand reported to the host via a `LeaseTransition`.
    /// Tracking this separately ensures read-only queries (`list_active`, `active_vocab_hints`)
    /// or pre-operation expiry pruning can never silently drop a `true -> false` transition.
    applied_mic: bool,
    applied_sys: bool,
}

/// Thread-safe ref-counted manager for shared live transcription pipelines.
///
/// Multiple tools can hold concurrent leases on Mic and/or SystemAudio transcription;
/// the host only starts or stops the underlying audio/Whisper streams when the aggregate
/// demand transitions across 0 <-> 1+.
#[derive(Debug, Default)]
pub struct TranscriptionLeaseManager {
    inner: Mutex<LeaseManagerInner>,
}

impl TranscriptionLeaseManager {
    pub fn new() -> Self {
        Self::default()
    }

    fn aggregate_demand(leases: &HashMap<String, TranscriptionLeaseInfo>) -> (bool, bool) {
        let mut mic = false;
        let mut sys = false;
        for lease in leases.values() {
            mic |= lease.sources.needs_mic();
            sys |= lease.sources.needs_system_audio();
        }
        (mic, sys)
    }

    fn prune_expired_locked(leases: &mut HashMap<String, TranscriptionLeaseInfo>, now: DateTime<Utc>) {
        leases.retain(|_, info| info.expires_at > now);
    }

    fn compute_transition_locked(inner: &mut LeaseManagerInner) -> LeaseTransition {
        let (mic_needed, system_audio_needed) = Self::aggregate_demand(&inner.leases);
        let transition = LeaseTransition {
            mic_needed,
            system_audio_needed,
            mic_changed: inner.applied_mic != mic_needed,
            system_audio_changed: inner.applied_sys != system_audio_needed,
            active_lease_count: inner.leases.len(),
        };
        inner.applied_mic = mic_needed;
        inner.applied_sys = system_audio_needed;
        transition
    }

    pub fn acquire(
        &self,
        owner_tool_id: impl Into<String>,
        req: TranscriptionLeaseRequest,
    ) -> (TranscriptionLeaseInfo, LeaseTransition) {
        self.acquire_at(owner_tool_id, req, Utc::now())
    }

    pub fn acquire_at(
        &self,
        owner_tool_id: impl Into<String>,
        req: TranscriptionLeaseRequest,
        now: DateTime<Utc>,
    ) -> (TranscriptionLeaseInfo, LeaseTransition) {
        let ttl = req
            .ttl_secs
            .unwrap_or(DEFAULT_LEASE_TTL_SECS)
            .clamp(10, MAX_LEASE_TTL_SECS) as i64;
        let info = TranscriptionLeaseInfo {
            lease_id: format!("lease_{}", Uuid::new_v4().simple()),
            owner_tool_id: owner_tool_id.into(),
            sources: req.sources,
            diarize: req.diarize,
            vocab_hints: req.vocab_hints,
            created_at: now,
            expires_at: now + Duration::seconds(ttl),
        };

        let mut guard = self.inner.lock();
        Self::prune_expired_locked(&mut guard.leases, now);
        guard.leases.insert(info.lease_id.clone(), info.clone());
        let transition = Self::compute_transition_locked(&mut guard);
        (info, transition)
    }

    /// Renews an existing lease owned by `owner_tool_id` (or any owner if `owner_tool_id` is `None`).
    pub fn renew(
        &self,
        lease_id: &str,
        owner_tool_id: Option<&str>,
        ttl_secs: Option<u64>,
    ) -> Option<TranscriptionLeaseInfo> {
        let now = Utc::now();
        let ttl = ttl_secs
            .unwrap_or(DEFAULT_LEASE_TTL_SECS)
            .clamp(10, MAX_LEASE_TTL_SECS) as i64;
        let mut guard = self.inner.lock();
        Self::prune_expired_locked(&mut guard.leases, now);
        let entry = guard.leases.get_mut(lease_id)?;
        if let Some(expected_owner) = owner_tool_id {
            if entry.owner_tool_id != expected_owner {
                return None;
            }
        }
        entry.expires_at = now + Duration::seconds(ttl);
        Some(entry.clone())
    }

    pub fn release(
        &self,
        lease_id: &str,
        owner_tool_id: Option<&str>,
    ) -> (bool, LeaseTransition) {
        let now = Utc::now();
        let mut guard = self.inner.lock();
        Self::prune_expired_locked(&mut guard.leases, now);
        let can_remove = match guard.leases.get(lease_id) {
            Some(existing) => owner_tool_id.is_none_or(|o| existing.owner_tool_id == o),
            None => false,
        };
        let removed = if can_remove {
            guard.leases.remove(lease_id).is_some()
        } else {
            false
        };
        let transition = Self::compute_transition_locked(&mut guard);
        (removed, transition)
    }

    /// Releases all leases held by a tool (e.g., when a process tool exits or WS disconnects).
    pub fn release_all_for_owner(&self, owner_tool_id: &str) -> (usize, LeaseTransition) {
        let now = Utc::now();
        let mut guard = self.inner.lock();
        Self::prune_expired_locked(&mut guard.leases, now);
        let before = guard.leases.len();
        guard
            .leases
            .retain(|_, info| info.owner_tool_id != owner_tool_id);
        let removed = before.saturating_sub(guard.leases.len());
        let transition = Self::compute_transition_locked(&mut guard);
        (removed, transition)
    }

    pub fn sweep_expired_at(&self, now: DateTime<Utc>) -> LeaseTransition {
        let mut guard = self.inner.lock();
        Self::prune_expired_locked(&mut guard.leases, now);
        Self::compute_transition_locked(&mut guard)
    }

    pub fn list_active(&self) -> Vec<TranscriptionLeaseInfo> {
        let now = Utc::now();
        let mut guard = self.inner.lock();
        Self::prune_expired_locked(&mut guard.leases, now);
        guard.leases.values().cloned().collect()
    }

    pub fn active_vocab_hints(&self) -> Vec<String> {
        let now = Utc::now();
        let mut guard = self.inner.lock();
        Self::prune_expired_locked(&mut guard.leases, now);
        let mut ordered: Vec<&TranscriptionLeaseInfo> = guard.leases.values().collect();
        ordered.sort_by(|a, b| {
            a.created_at
                .cmp(&b.created_at)
                .then_with(|| a.owner_tool_id.cmp(&b.owner_tool_id))
                .then_with(|| a.lease_id.cmp(&b.lease_id))
        });
        let mut out = Vec::new();
        for lease in ordered {
            for hint in &lease.vocab_hints {
                let h = hint.trim();
                if !h.is_empty() && !out.iter().any(|x: &String| x.eq_ignore_ascii_case(h)) {
                    out.push(h.to_string());
                }
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn refcounts_overlapping_leases_and_releases_on_owner_disconnect() {
        let mgr = TranscriptionLeaseManager::new();
        let t0 = Utc::now();

        let (l1, tr1) = mgr.acquire_at(
            "tool.a",
            TranscriptionLeaseRequest {
                sources: AudioStreamKind::SystemAudio,
                diarize: true,
                vocab_hints: vec!["Kubernetes".into()],
                ttl_secs: Some(60),
            },
            t0,
        );
        assert!(tr1.system_audio_needed && tr1.system_audio_changed);
        assert!(!tr1.mic_needed && !tr1.mic_changed);

        let (_l2, tr2) = mgr.acquire_at(
            "tool.b",
            TranscriptionLeaseRequest {
                sources: AudioStreamKind::Both,
                diarize: true,
                vocab_hints: vec!["Tauri".into(), "kubernetes".into()],
                ttl_secs: Some(60),
            },
            t0,
        );
        assert!(tr2.mic_needed && tr2.mic_changed);
        assert!(tr2.system_audio_needed && !tr2.system_audio_changed);
        assert_eq!(mgr.active_vocab_hints(), vec!["Kubernetes", "Tauri"]);

        // Wrong owner cannot release tool.a's lease
        let (removed_wrong, _) = mgr.release(&l1.lease_id, Some("tool.b"));
        assert!(!removed_wrong);

        // Releasing tool.a keeps system audio alive because tool.b still holds Both
        let (removed_a, tr_a) = mgr.release(&l1.lease_id, Some("tool.a"));
        assert!(removed_a);
        assert!(tr_a.system_audio_needed && !tr_a.system_audio_changed);

        // Disconnecting tool.b drops both streams cleanly
        let (removed_b, tr_b) = mgr.release_all_for_owner("tool.b");
        assert_eq!(removed_b, 1);
        assert!(!tr_b.mic_needed && tr_b.mic_changed);
        assert!(!tr_b.system_audio_needed && tr_b.system_audio_changed);
        assert_eq!(tr_b.active_lease_count, 0);
    }

    #[test]
    fn expires_stale_leases_on_sweep() {
        let mgr = TranscriptionLeaseManager::new();
        let t0 = Utc::now();
        let _ = mgr.acquire_at(
            "tool.crashed",
            TranscriptionLeaseRequest {
                sources: AudioStreamKind::SystemAudio,
                diarize: false,
                vocab_hints: vec![],
                ttl_secs: Some(30),
            },
            t0,
        );

        let tr = mgr.sweep_expired_at(t0 + Duration::seconds(31));
        assert!(!tr.system_audio_needed && tr.system_audio_changed);
        assert_eq!(tr.active_lease_count, 0);
    }

    #[test]
    fn expired_lease_pruned_by_list_or_release_still_reports_stop_transition() {
        let mgr = TranscriptionLeaseManager::new();
        let past = Utc::now() - Duration::seconds(60);
        let (lease, tr_acq) = mgr.acquire_at(
            "tool.short",
            TranscriptionLeaseRequest {
                sources: AudioStreamKind::SystemAudio,
                diarize: false,
                vocab_hints: vec![],
                ttl_secs: Some(10),
            },
            past,
        );
        assert!(tr_acq.system_audio_needed && tr_acq.system_audio_changed);

        // Read-only list_active prunes the expired entry, yet must NOT drop the stop transition.
        assert!(mgr.list_active().is_empty());

        let (removed, tr_rel) = mgr.release(&lease.lease_id, Some("tool.short"));
        assert!(!removed);
        assert!(!tr_rel.system_audio_needed);
        assert!(
            tr_rel.system_audio_changed,
            "host must still be told system_audio transitioned true -> false"
        );
    }
}
