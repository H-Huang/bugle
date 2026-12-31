use dictation_core::dsp::dedup_overlap_prefix;
use dictation_core::voiceprint::{
    cosine_similarity, estimate_active_speech_secs, l2_normalize, SavedVoiceprint,
    SpeakerEmbedder, OWNER_VOICEPRINT_ID,
};

use crate::record::is_record_stt_noise;

/// Live speaker cluster tracked during a Record Mode session.
#[derive(Debug, Clone)]
pub struct SpeakerCluster {
    pub id: String,
    pub label: String,
    pub color_idx: u8,
    pub backend_id: String,
    pub centroid: Vec<f32>,
    pub sample_count: u32,
    pub speech_secs: f32,
    pub saved_profile_id: Option<String>,
    /// Optional media/video/meeting scope (e.g. `"youtube:abc123"`) so switching Chrome tabs to a
    /// different video automatically isolates speakers instead of merging into the previous video.
    pub source_scope: Option<String>,
    last_assigned_seq: u64,
}

/// Result of assigning a remote utterance to a speaker cluster.
#[derive(Debug, Clone, PartialEq)]
pub struct SpeakerAssignment {
    pub speaker_id: String,
    pub label: String,
    pub color_idx: u8,
    pub similarity: f32,
    pub is_new: bool,
}

/// Per-speaker talk-time summary for live analytics.
#[derive(Debug, Clone, PartialEq)]
pub struct SpeakerTalkStat {
    pub speaker_id: String,
    pub label: String,
    pub color_idx: u8,
    pub speech_secs: f32,
    pub ratio: f32,
}

/// Deterministic, collision-free voiceprint ID scoped to `(backend_id, normalized_name)`.
/// Works for both ASCII and non-ASCII names (e.g. CJK, Cyrillic, accented Latin).
fn stable_voiceprint_id(backend_id: &str, normalized_name_lower: &str) -> String {
    let mut hash: u64 = 0xcbf29ce484222325;
    for &b in backend_id.as_bytes() {
        hash ^= b as u64;
        hash = hash.wrapping_mul(0x100000001b3);
    }
    hash ^= 0xff;
    hash = hash.wrapping_mul(0x100000001b3);
    for &b in normalized_name_lower.as_bytes() {
        hash ^= b as u64;
        hash = hash.wrapping_mul(0x100000001b3);
    }
    let slug: String = normalized_name_lower
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '-' })
        .collect();
    let trimmed = slug.trim_matches('-');
    if trimmed.is_empty() {
        format!("vp-{hash:016x}")
    } else {
        let short_slug: String = trimmed.chars().take(24).collect();
        format!("vp-{short_slug}-{:08x}", (hash & 0xffff_ffff) as u32)
    }
}

/// Online cosine-similarity speaker diarizer with cross-call voiceprint recall,
/// click-to-rename, and live cluster merging.
#[derive(Debug, Clone)]
pub struct SpeakerClusterer {
    backend_id: String,
    threshold: f32,
    max_speakers: usize,
    next_speaker_num: u32,
    clusters: Vec<SpeakerCluster>,
    saved_profiles: Vec<SavedVoiceprint>,
    user_speech_secs: f32,
    active_source_scope: Option<String>,
    assign_seq: u64,
}

impl SpeakerClusterer {
    pub fn new(backend_id: impl Into<String>, threshold: f32, max_speakers: usize) -> Self {
        let safe_threshold = if threshold.is_finite() {
            threshold
        } else {
            0.72
        };
        Self {
            backend_id: backend_id.into(),
            threshold: safe_threshold.clamp(0.30, 0.99),
            max_speakers: max_speakers.clamp(2, 16),
            next_speaker_num: 1,
            clusters: Vec::new(),
            saved_profiles: Vec::new(),
            user_speech_secs: 0.0,
            active_source_scope: None,
            assign_seq: 1,
        }
    }

    pub fn backend_id(&self) -> &str {
        &self.backend_id
    }

    pub fn active_source_scope(&self) -> Option<&str> {
        self.active_source_scope.as_deref()
    }

    /// Updates the active media/video/meeting source scope. Returns `true` if the scope changed.
    /// When the scope changes (e.g., switching Chrome tabs from Video A to Video B), subsequent
    /// [`Self::assign`] calls only match clusters created within the new scope, automatically
    /// starting a fresh speaker for the new video while still recognizing Video A's speakers if
    /// the user switches back to Tab A.
    pub fn set_source_scope(&mut self, scope: Option<String>) -> bool {
        let normalized = scope.and_then(|s| {
            let trimmed = s.trim();
            if trimmed.is_empty() {
                None
            } else {
                Some(trimmed.to_string())
            }
        });
        if self.active_source_scope == normalized {
            return false;
        }
        self.active_source_scope = normalized;
        true
    }

    /// Returns the most recently assigned speaker belonging to the active source scope (if any).
    /// Returns `None` immediately after switching to a new video/tab so short unembeddable chunks
    /// never inherit the previous video's speaker.
    pub fn last_speaker_in_active_scope(&self) -> Option<(String, String, Option<u8>)> {
        self.clusters
            .iter()
            .filter(|c| c.source_scope == self.active_source_scope)
            .max_by_key(|c| c.last_assigned_seq)
            .map(|c| (c.id.clone(), c.label.clone(), Some(c.color_idx)))
    }

    pub fn clusters(&self) -> &[SpeakerCluster] {
        &self.clusters
    }

    pub fn saved_voiceprint_by_id(&self, id: &str) -> Option<SavedVoiceprint> {
        self.saved_profiles.iter().find(|p| p.id == id).cloned()
    }

    /// Loads saved cross-call voiceprints (filtered to the active embedding backend, finite vectors,
    /// and excluding the reserved device-owner voiceprint so remote speakers are never mislabeled "Me").
    pub fn load_saved_voiceprints(&mut self, profiles: Vec<SavedVoiceprint>) {
        self.saved_profiles = profiles
            .into_iter()
            .filter(|p| {
                p.id != OWNER_VOICEPRINT_ID
                    && p.backend_id == self.backend_id
                    && !p.embedding.is_empty()
                    && p.embedding.iter().all(|v| v.is_finite())
            })
            .collect();
    }

    /// Clears active session clusters while keeping saved cross-call voiceprints loaded.
    pub fn reset_session(&mut self) {
        self.clusters.clear();
        self.next_speaker_num = 1;
        self.user_speech_secs = 0.0;
        self.assign_seq = 1;
        self.active_source_scope = None;
    }

    pub fn record_user_speech_secs(&mut self, secs: f32) {
        if secs.is_finite() && secs > 0.0 {
            self.user_speech_secs += secs;
        }
    }

    /// Credits additional speech duration (e.g. from short forward/backward-filled turns)
    /// to an existing speaker cluster so `talk_stats()` stays consistent with `DiarizedTurn`.
    pub fn add_speaker_speech_secs(&mut self, speaker_id: &str, secs: f32) {
        if !secs.is_finite() || secs <= 0.0 {
            return;
        }
        if let Some(cluster) = self.clusters.iter_mut().find(|c| c.id == speaker_id) {
            cluster.speech_secs += secs;
        }
    }

    /// Assigns an L2-normalized embedding from a remote (`System`) utterance to an existing
    /// speaker cluster, a recognized saved voiceprint, or a newly created `Speaker N` cluster.
    pub fn assign(&mut self, embedding: &[f32], duration_secs: f32) -> SpeakerAssignment {
        let mut norm_emb = embedding.to_vec();
        let dur = if duration_secs.is_finite() && duration_secs > 0.0 {
            duration_secs
        } else {
            0.0
        };
        if !l2_normalize(&mut norm_emb) {
            // Never spawn a degenerate all-zero centroid from an invalid/silent embedding.
            if let Some((id, label, color)) = self.last_speaker_in_active_scope() {
                self.add_speaker_speech_secs(&id, dur);
                return SpeakerAssignment {
                    speaker_id: id,
                    label,
                    color_idx: color.unwrap_or(0),
                    similarity: 0.0,
                    is_new: false,
                };
            }
            return SpeakerAssignment {
                speaker_id: "spk-unknown".to_string(),
                label: "Speaker".to_string(),
                color_idx: 0,
                similarity: 0.0,
                is_new: false,
            };
        }

        // 1. Check active session clusters within the active source scope first.
        let mut best_cluster: Option<(usize, f32)> = None;
        let mut same_scope_count = 0usize;
        for (idx, cluster) in self.clusters.iter().enumerate() {
            if cluster.source_scope != self.active_source_scope {
                continue;
            }
            same_scope_count += 1;
            let sim = cosine_similarity(&norm_emb, &cluster.centroid);
            if best_cluster.map(|(_, b)| sim > b).unwrap_or(true) {
                best_cluster = Some((idx, sim));
            }
        }

        // Minimum active speech duration before an anonymous utterance may spawn a brand-new
        // speaker cluster once at least one speaker already exists in this scope. Short VoIP
        // fragments, backchannels, laughter, and crosstalk (<1.8s) routinely dip well below
        // neural speaker-encoder thresholds and otherwise mint phantom `Speaker 4..10` clusters.
        const MIN_NEW_SPEAKER_SECS: f32 = 1.8;
        const SUSTAINED_NEW_SPEAKER_SECS: f32 = 2.5;

        let mut defer_short_or_borderline_to_existing: Option<(usize, f32, bool)> = None;
        if let Some((idx, sim)) = best_cluster {
            // Protect cold-start clusters seeded by a single short phrase (<2.0s) so an intro
            // like "Hey guys!" does not immediately spawn a duplicate speaker on the next sentence.
            let is_weak_seed = self.clusters[idx].sample_count == 1
                && self.clusters[idx].speech_secs < 2.0
                && dur >= 2.0;
            let effective_threshold = if is_weak_seed {
                (self.threshold - 0.08).max(0.28)
            } else {
                self.threshold
            };
            let matches_existing = sim >= effective_threshold || same_scope_count >= self.max_speakers;
            let spawn_margin_threshold = (self.threshold - 0.08).max(0.24);
            let can_spawn_anonymous = dur >= SUSTAINED_NEW_SPEAKER_SECS
                || (dur >= MIN_NEW_SPEAKER_SECS && sim < spawn_margin_threshold);

            if matches_existing {
                let allow_centroid_update =
                    sim >= self.threshold || (is_weak_seed && sim >= effective_threshold);
                return self.assign_to_existing_cluster(
                    idx,
                    sim,
                    &norm_emb,
                    dur,
                    allow_centroid_update,
                    is_weak_seed,
                );
            } else if !can_spawn_anonymous {
                // Remember best existing cluster as fallback if no saved cross-call voiceprint
                // matches strongly below.
                defer_short_or_borderline_to_existing = Some((idx, sim, is_weak_seed));
            }
        }

        // 2. Check saved cross-call voiceprints (skip profiles already instantiated in this scope).
        //    Known saved voiceprints matching >= full threshold are recognized immediately even on
        //    shorter turns.
        let mut best_saved: Option<(usize, f32)> = None;
        for (idx, prof) in self.saved_profiles.iter().enumerate() {
            if self.clusters.iter().any(|c| {
                c.source_scope == self.active_source_scope
                    && c.saved_profile_id.as_deref() == Some(prof.id.as_str())
            }) {
                continue;
            }
            let sim = cosine_similarity(&norm_emb, &prof.embedding);
            if best_saved.map(|(_, b)| sim > b).unwrap_or(true) {
                best_saved = Some((idx, sim));
            }
        }

        if let Some((p_idx, sim)) = best_saved {
            if sim >= self.threshold {
                let num = self.next_speaker_num;
                self.next_speaker_num = self.next_speaker_num.saturating_add(1);
                let color_idx = ((num.saturating_sub(1)) % 6) as u8;
                let id = format!("spk-{num}");
                let seq = self.assign_seq;
                self.assign_seq = self.assign_seq.saturating_add(1);

                let prof = &self.saved_profiles[p_idx];
                let mut centroid = prof.embedding.clone();
                // Blend saved centroid gently with today's mic/call conditions (0.8 / 0.2).
                for (c, &e) in centroid.iter_mut().zip(norm_emb.iter()) {
                    *c = *c * 0.8 + e * 0.2;
                }
                l2_normalize(&mut centroid);
                let label = prof.name.clone();
                let saved_id = prof.id.clone();
                self.clusters.push(SpeakerCluster {
                    id: id.clone(),
                    label: label.clone(),
                    color_idx,
                    backend_id: self.backend_id.clone(),
                    centroid,
                    sample_count: 1,
                    speech_secs: dur,
                    saved_profile_id: Some(saved_id),
                    source_scope: self.active_source_scope.clone(),
                    last_assigned_seq: seq,
                });
                return SpeakerAssignment {
                    speaker_id: id,
                    label,
                    color_idx,
                    similarity: sim,
                    is_new: true,
                };
            }
        }

        // If this utterance was too short (<1.8s) or borderline-moderate (1.8-2.5s within the
        // spawn margin) and didn't match a saved voiceprint, route it to the closest existing
        // speaker in scope WITHOUT updating that cluster's centroid.
        if let Some((idx, sim, is_weak_seed)) = defer_short_or_borderline_to_existing {
            return self.assign_to_existing_cluster(idx, sim, &norm_emb, dur, false, is_weak_seed);
        }

        // 3. Spawn a fresh anonymous speaker cluster ("Speaker 1", "Speaker 2", ...).
        let num = self.next_speaker_num;
        self.next_speaker_num = self.next_speaker_num.saturating_add(1);
        let color_idx = ((num.saturating_sub(1)) % 6) as u8;
        let id = format!("spk-{num}");
        let seq = self.assign_seq;
        self.assign_seq = self.assign_seq.saturating_add(1);
        let label = format!("Speaker {num}");
        self.clusters.push(SpeakerCluster {
            id: id.clone(),
            label: label.clone(),
            color_idx,
            backend_id: self.backend_id.clone(),
            centroid: norm_emb,
            sample_count: 1,
            speech_secs: dur,
            saved_profile_id: None,
            source_scope: self.active_source_scope.clone(),
            last_assigned_seq: seq,
        });
        SpeakerAssignment {
            speaker_id: id,
            label,
            color_idx,
            similarity: best_cluster.map(|(_, s)| s).unwrap_or(0.0),
            is_new: true,
        }
    }

    fn assign_to_existing_cluster(
        &mut self,
        idx: usize,
        sim: f32,
        norm_emb: &[f32],
        dur: f32,
        allow_centroid_update: bool,
        is_weak_seed: bool,
    ) -> SpeakerAssignment {
        let seq = self.assign_seq;
        self.assign_seq = self.assign_seq.saturating_add(1);
        let cluster = &mut self.clusters[idx];
        if allow_centroid_update {
            // Weighted running average capped at weight 12 so the centroid stays adaptable.
            let weight = if is_weak_seed {
                0.4
            } else {
                (cluster.sample_count.min(12)) as f32
            };
            for (c, &e) in cluster.centroid.iter_mut().zip(norm_emb.iter()) {
                *c = (*c * weight + e) / (weight + 1.0);
            }
            l2_normalize(&mut cluster.centroid);
            cluster.sample_count = cluster.sample_count.saturating_add(1);
        }
        cluster.speech_secs += dur;
        cluster.last_assigned_seq = seq;
        SpeakerAssignment {
            speaker_id: cluster.id.clone(),
            label: cluster.label.clone(),
            color_idx: cluster.color_idx,
            similarity: sim,
            is_new: false,
        }
    }

    /// Renames a speaker cluster in place strictly for the active session, without creating or
    /// updating any cross-session saved voiceprint profile.
    pub fn rename_speaker_session_only(&mut self, speaker_id: &str, new_label: &str) -> bool {
        let clean = new_label.trim();
        if clean.is_empty() {
            return false;
        }
        let Some(cluster) = self.clusters.iter_mut().find(|c| c.id == speaker_id) else {
            return false;
        };
        cluster.label = clean.to_string();
        cluster.saved_profile_id = None;
        true
    }

    /// Renames a speaker cluster in place and returns a [`SavedVoiceprint`] so the host can
    /// persist it for automatic recognition in future calls.
    pub fn rename_speaker(&mut self, speaker_id: &str, new_label: &str) -> Option<SavedVoiceprint> {
        let clean = new_label.trim();
        if clean.is_empty() {
            return None;
        }
        let cluster_idx = self.clusters.iter().position(|c| c.id == speaker_id)?;
        let backend_id = self.clusters[cluster_idx].backend_id.clone();
        let clean_lower = clean.to_lowercase();

        // Only reuse an existing profile ID when it belongs to the same person (same backend + name).
        // Never reuse a previous speaker's `saved_profile_id` when correcting a false auto-match
        // (e.g., renaming a misidentified "Sarah" cluster to "Emily" must NOT overwrite Sarah's profile).
        let profile_id = self
            .saved_profiles
            .iter()
            .find(|p| p.backend_id == backend_id && p.name.to_lowercase() == clean_lower)
            .map(|p| p.id.clone())
            .unwrap_or_else(|| stable_voiceprint_id(&backend_id, &clean_lower));

        let cluster = &mut self.clusters[cluster_idx];
        cluster.label = clean.to_string();
        cluster.saved_profile_id = Some(profile_id.clone());
        let vp = SavedVoiceprint {
            id: profile_id,
            name: clean.to_string(),
            backend_id,
            embedding: cluster.centroid.clone(),
            sample_count: cluster.sample_count,
        };
        // Update in-memory saved_profiles cache (dedup by id or same-backend name).
        self.saved_profiles.retain(|p| {
            !(p.backend_id == vp.backend_id
                && (p.id == vp.id || p.name.to_lowercase() == clean_lower))
        });
        self.saved_profiles.push(vp.clone());
        Some(vp)
    }

    /// Merges `source_id` into `target_id` (weighted centroid merge + talk-time sum), returning the
    /// surviving target label & updated voiceprint if persisted.
    pub fn merge_speakers(
        &mut self,
        source_id: &str,
        target_id: &str,
    ) -> Option<(String, Option<SavedVoiceprint>)> {
        if source_id == target_id {
            return None;
        }
        let src_pos = self.clusters.iter().position(|c| c.id == source_id)?;
        let tgt_exists = self.clusters.iter().any(|c| c.id == target_id);
        if !tgt_exists {
            return None;
        }
        let src = self.clusters.remove(src_pos);
        let tgt = self.clusters.iter_mut().find(|c| c.id == target_id)?;

        let w_tgt = tgt.sample_count.max(1) as f32;
        let w_src = src.sample_count.max(1) as f32;
        let denom = w_tgt + w_src;
        if tgt.centroid.len() == src.centroid.len() {
            for (t, &s) in tgt.centroid.iter_mut().zip(src.centroid.iter()) {
                *t = (*t * w_tgt + s * w_src) / denom;
            }
            l2_normalize(&mut tgt.centroid);
        }
        tgt.sample_count = tgt.sample_count.saturating_add(src.sample_count);
        tgt.speech_secs += src.speech_secs;
        tgt.last_assigned_seq = tgt.last_assigned_seq.max(src.last_assigned_seq);

        let updated_vp = tgt.saved_profile_id.as_ref().map(|pid| SavedVoiceprint {
            id: pid.clone(),
            name: tgt.label.clone(),
            backend_id: tgt.backend_id.clone(),
            embedding: tgt.centroid.clone(),
            sample_count: tgt.sample_count,
        });
        let label = tgt.label.clone();
        if let Some(ref vp) = updated_vp {
            if let Some(existing) = self.saved_profiles.iter_mut().find(|p| p.id == vp.id) {
                *existing = vp.clone();
            }
        }
        Some((label, updated_vp))
    }

    /// Returns per-speaker talk-time breakdown (including `You` when mic speech has been recorded).
    pub fn talk_stats(&self) -> Vec<SpeakerTalkStat> {
        let total: f32 = self.user_speech_secs
            + self.clusters.iter().map(|c| c.speech_secs).sum::<f32>();
        let mut out = Vec::new();
        if self.user_speech_secs > 0.0 {
            out.push(SpeakerTalkStat {
                speaker_id: "you".to_string(),
                label: "You".to_string(),
                color_idx: 255,
                speech_secs: self.user_speech_secs,
                ratio: if total > 0.0 {
                    self.user_speech_secs / total
                } else {
                    0.0
                },
            });
        }
        for c in &self.clusters {
            out.push(SpeakerTalkStat {
                speaker_id: c.id.clone(),
                label: c.label.clone(),
                color_idx: c.color_idx,
                speech_secs: c.speech_secs,
                ratio: if total > 0.0 {
                    c.speech_secs / total
                } else {
                    0.0
                },
            });
        }
        out
    }
}

/// Timestamped STT text segment within a finalized 16 kHz PCM chunk (milliseconds from chunk start).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TimedTextSegment {
    pub start_ms: u32,
    pub end_ms: u32,
    pub text: String,
}

/// Final speaker-attributed turn produced by [`diarize_timed_turns`].
#[derive(Debug, Clone, PartialEq)]
pub struct DiarizedTurn {
    pub text: String,
    pub speaker_id: Option<String>,
    pub speaker_label: Option<String>,
    pub speaker_color: Option<u8>,
    pub similarity: f32,
    pub is_new: bool,
    pub dur_secs: f32,
    /// Turn start offset in milliseconds from the beginning of the PCM chunk.
    pub start_ms: u32,
    /// Turn end offset in milliseconds from the beginning of the PCM chunk.
    pub end_ms: u32,
}

/// Splits a multi-segment STT chunk by speaker identity and coalesces consecutive
/// segments belonging to the same speaker into clean transcript bubbles.
#[allow(clippy::too_many_arguments)]
pub fn diarize_timed_turns(
    embedder: &dyn SpeakerEmbedder,
    diarizer: &mut SpeakerClusterer,
    pcm_16k: &[f32],
    timed_segments: &[TimedTextSegment],
    fallback_text: &str,
    prev_line: &str,
    full_chunk_emb: Option<&[f32]>,
    fallback_last_speaker: Option<(String, String, Option<u8>)>,
) -> Vec<DiarizedTurn> {
    let chunk_total_ms = ((pcm_16k.len() as u64) * 1000 / 16_000) as u32;
    let single_turn = |text: String,
                       emb_opt: Option<Vec<f32>>,
                       dur_secs: f32,
                       start_ms: u32,
                       end_ms: u32,
                       diarizer: &mut SpeakerClusterer,
                       fallback_last: &Option<(String, String, Option<u8>)>|
     -> DiarizedTurn {
        if let Some(emb) = emb_opt {
            let a = diarizer.assign(&emb, dur_secs);
            DiarizedTurn {
                text,
                speaker_id: Some(a.speaker_id),
                speaker_label: Some(a.label),
                speaker_color: Some(a.color_idx),
                similarity: a.similarity,
                is_new: a.is_new,
                dur_secs,
                start_ms,
                end_ms,
            }
        } else if let Some((id, label, color)) = fallback_last.clone() {
            diarizer.add_speaker_speech_secs(&id, dur_secs);
            DiarizedTurn {
                text,
                speaker_id: Some(id),
                speaker_label: Some(label),
                speaker_color: color,
                similarity: 0.0,
                is_new: false,
                dur_secs,
                start_ms,
                end_ms,
            }
        } else {
            DiarizedTurn {
                text,
                speaker_id: None,
                speaker_label: None,
                speaker_color: None,
                similarity: 0.0,
                is_new: false,
                dur_secs,
                start_ms,
                end_ms,
            }
        }
    };

    if timed_segments.len() >= 2 {
        let mut cleaned_segs: Vec<(u32, u32, String)> = Vec::with_capacity(timed_segments.len());
        let mut deduped_first = false;
        for seg in timed_segments {
            let raw = seg.text.trim();
            if is_record_stt_noise(raw) {
                continue;
            }
            let text = if !deduped_first {
                dedup_overlap_prefix(prev_line, raw)
            } else {
                raw.to_string()
            };
            if is_record_stt_noise(&text) {
                continue;
            }
            deduped_first = true;
            cleaned_segs.push((seg.start_ms, seg.end_ms, text));
        }

        if cleaned_segs.is_empty() {
            return Vec::new();
        }
        if cleaned_segs.len() == 1 {
            let (start_ms, end_ms, text) = cleaned_segs.into_iter().next().unwrap();
            let start_idx = ((start_ms as usize).saturating_mul(16)).min(pcm_16k.len());
            let end_idx = ((end_ms as usize).saturating_mul(16)).min(pcm_16k.len());
            let slice = if end_idx > start_idx {
                &pcm_16k[start_idx..end_idx]
            } else {
                pcm_16k
            };
            let dur_secs = estimate_active_speech_secs(slice).max(0.1);
            let emb = if slice.len() >= 12_000 {
                embedder.embed(slice)
            } else {
                full_chunk_emb
                    .map(|e| e.to_vec())
                    .or_else(|| embedder.embed(pcm_16k))
            };
            return vec![single_turn(
                text,
                emb,
                dur_secs,
                start_ms,
                end_ms.max(start_ms),
                diarizer,
                &fallback_last_speaker,
            )];
        }

        if cleaned_segs.len() >= 2 {
            type AssignedTurnSpeaker = (String, String, u8, f32, bool);
            let mut raw_turns: Vec<(u32, u32, String, f32, Option<AssignedTurnSpeaker>)> =
                Vec::with_capacity(cleaned_segs.len());
            for (start_ms, end_ms, text) in cleaned_segs {
                let start_idx = ((start_ms as usize).saturating_mul(16)).min(pcm_16k.len());
                let end_idx = ((end_ms as usize).saturating_mul(16)).min(pcm_16k.len());
                let slice = if end_idx > start_idx {
                    &pcm_16k[start_idx..end_idx]
                } else {
                    &[]
                };
                let dur_secs = estimate_active_speech_secs(slice).max(0.1);
                // Only run independent per-turn embedding when the segment has >=0.75s of audio;
                // shorter micro-clauses inherit the adjacent speaker so brief interjections never
                // create spurious speaker clusters.
                let assigned = if slice.len() >= 12_000 {
                    embedder.embed(slice).map(|emb| {
                        let a = diarizer.assign(&emb, dur_secs);
                        (a.speaker_id, a.label, a.color_idx, a.similarity, a.is_new)
                    })
                } else {
                    None
                };
                raw_turns.push((start_ms, end_ms.max(start_ms), text, dur_secs, assigned));
            }

            // Fill any short segment whose slice lacked enough voiced frames to embed:
            // inherit from the nearest preceding assigned turn, else nearest following turn,
            // else fall back to full-chunk embedding / last remote speaker.
            let any_assigned = raw_turns.iter().any(|(_, _, _, _, a)| a.is_some());
            if !any_assigned {
                let full_dur = estimate_active_speech_secs(pcm_16k).max(0.1);
                let emb = full_chunk_emb
                    .map(|e| e.to_vec())
                    .or_else(|| embedder.embed(pcm_16k));
                let first_start = raw_turns.first().map(|(s, ..)| *s).unwrap_or(0);
                let last_end = raw_turns
                    .last()
                    .map(|(_, e, ..)| *e)
                    .unwrap_or(chunk_total_ms);
                let joined = raw_turns
                    .into_iter()
                    .map(|(_, _, t, _, _)| t)
                    .collect::<Vec<_>>()
                    .join(" ");
                return vec![single_turn(
                    joined,
                    emb,
                    full_dur,
                    first_start,
                    last_end.max(first_start),
                    diarizer,
                    &fallback_last_speaker,
                )];
            }

            // Forward-fill missing assignments and credit inherited talk time to the cluster.
            let mut last_seen: Option<(String, String, u8)> = None;
            for (_, _, _, dur_secs, assigned) in &mut raw_turns {
                if let Some((id, label, color, _, _)) = assigned.as_ref() {
                    last_seen = Some((id.clone(), label.clone(), *color));
                } else if let Some((id, label, color)) = last_seen.clone() {
                    diarizer.add_speaker_speech_secs(&id, *dur_secs);
                    *assigned = Some((id, label, color, 0.0, false));
                }
            }
            // Backward-fill any leading unassigned segments.
            let mut next_seen: Option<(String, String, u8)> = None;
            for (_, _, _, dur_secs, assigned) in raw_turns.iter_mut().rev() {
                if let Some((id, label, color, _, _)) = assigned.as_ref() {
                    next_seen = Some((id.clone(), label.clone(), *color));
                } else if let Some((id, label, color)) = next_seen.clone() {
                    diarizer.add_speaker_speech_secs(&id, *dur_secs);
                    *assigned = Some((id, label, color, 0.0, false));
                }
            }

            // Coalesce consecutive turns belonging to the same speaker into one bubble.
            let mut merged: Vec<DiarizedTurn> = Vec::with_capacity(raw_turns.len());
            for (start_ms, end_ms, text, dur_secs, assigned) in raw_turns {
                let (sid, slabel, scolor, sim, is_new) = match assigned {
                    Some((id, label, color, sim, is_new)) => {
                        (Some(id), Some(label), Some(color), sim, is_new)
                    }
                    None => (None, None, None, 0.0, false),
                };
                if let Some(prev) = merged.last_mut() {
                    if prev.speaker_id == sid && sid.is_some() {
                        prev.text.push(' ');
                        prev.text.push_str(&text);
                        prev.dur_secs += dur_secs;
                        prev.end_ms = prev.end_ms.max(end_ms);
                        if sim > prev.similarity {
                            prev.similarity = sim;
                        }
                        prev.is_new = prev.is_new || is_new;
                        continue;
                    }
                }
                merged.push(DiarizedTurn {
                    text,
                    speaker_id: sid,
                    speaker_label: slabel,
                    speaker_color: scolor,
                    similarity: sim,
                    is_new,
                    dur_secs,
                    start_ms,
                    end_ms,
                });
            }
            return merged;
        }
    }

    let raw_cleaned = fallback_text.trim();
    if is_record_stt_noise(raw_cleaned) {
        return Vec::new();
    }
    let cleaned = dedup_overlap_prefix(prev_line, raw_cleaned);
    if is_record_stt_noise(&cleaned) {
        return Vec::new();
    }
    let dur_secs = estimate_active_speech_secs(pcm_16k).max(0.1);
    let emb = full_chunk_emb
        .map(|e| e.to_vec())
        .or_else(|| embedder.embed(pcm_16k));
    vec![single_turn(
        cleaned,
        emb,
        dur_secs,
        0,
        chunk_total_ms,
        diarizer,
        &fallback_last_speaker,
    )]
}

#[cfg(test)]
mod tests {
    use std::f32::consts::PI;

    use dictation_core::voiceprint::{
        AcousticVoiceprintEmbedder, OWNER_VOICEPRINT_ID, OWNER_VOICEPRINT_NAME,
    };

    use super::*;

    /// Synthesizes a voiced harmonic speaker signal with distinct fundamental frequency (`f0_hz`)
    /// and vocal-tract formant emphasis (`formant_hz`) at 16 kHz.
    fn synth_voice(f0_hz: f32, formant_hz: f32, secs: f32, amp: f32) -> Vec<f32> {
        let n = (secs * 16_000.0) as usize;
        (0..n)
            .map(|i| {
                let t = i as f32 / 16_000.0;
                // Modulate slightly so frames look like natural syllables
                let env = 0.65 + 0.35 * (2.0 * PI * 3.5 * t).sin();
                let mut s = 0.0f32;
                for h in 1..=14 {
                    let freq = f0_hz * h as f32;
                    if freq >= 7_200.0 {
                        break;
                    }
                    // Resonant formant peak around `formant_hz`
                    let dist = (freq - formant_hz) / 450.0;
                    let gain = (1.0 / (1.0 + dist * dist)) + 0.15 / (h as f32);
                    s += gain * (2.0 * PI * freq * t).sin();
                }
                (amp * env * s * 0.25).clamp(-1.0, 1.0)
            })
            .collect()
    }

    #[test]
    fn acoustic_embedder_separates_two_distinct_voices_invariant_to_volume() {
        let embedder = AcousticVoiceprintEmbedder;

        let spk_a_loud = synth_voice(115.0, 700.0, 2.0, 0.70);
        let spk_a_quiet = synth_voice(118.0, 720.0, 2.0, 0.18);
        let spk_b_norm = synth_voice(235.0, 1850.0, 2.0, 0.45);
        let spk_b_quiet = synth_voice(240.0, 1800.0, 2.0, 0.15);

        let ea1 = embedder.embed(&spk_a_loud).expect("emb a1");
        let ea2 = embedder.embed(&spk_a_quiet).expect("emb a2");
        let eb1 = embedder.embed(&spk_b_norm).expect("emb b1");
        let eb2 = embedder.embed(&spk_b_quiet).expect("emb b2");

        let sim_aa = cosine_similarity(&ea1, &ea2);
        let sim_bb = cosine_similarity(&eb1, &eb2);
        let sim_ab = cosine_similarity(&ea1, &eb1);

        assert!(
            sim_aa > 0.90,
            "same speaker A at different volumes should match closely, got {sim_aa:.3}"
        );
        assert!(
            sim_bb > 0.90,
            "same speaker B at different volumes should match closely, got {sim_bb:.3}"
        );
        assert!(
            sim_ab < 0.80,
            "distinct speakers A vs B should have lower similarity, got {sim_ab:.3}"
        );

        let mut clusterer = SpeakerClusterer::new(
            embedder.backend_id(),
            embedder.default_threshold(),
            8,
        );
        let r1 = clusterer.assign(&ea1, 2.0);
        let r2 = clusterer.assign(&eb1, 2.0);
        let r3 = clusterer.assign(&ea2, 2.0);
        let r4 = clusterer.assign(&eb2, 2.0);

        assert_eq!(r1.label, "Speaker 1");
        assert_eq!(r2.label, "Speaker 2");
        assert_eq!(r3.speaker_id, r1.speaker_id);
        assert_eq!(r4.speaker_id, r2.speaker_id);
        assert_eq!(clusterer.clusters().len(), 2);
    }

    #[test]
    fn neural_192d_clusterer_supports_cross_call_recall_rename_and_merge() {
        let make_basis = |axis: usize| -> Vec<f32> {
            let mut v = vec![0.0f32; 192];
            v[axis] = 1.0;
            v[(axis + 1) % 192] = 0.2;
            l2_normalize(&mut v);
            v
        };

        let sarah_emb = make_basis(10);
        let alex_emb = make_basis(60);
        let alex_variant = {
            let mut v = make_basis(60);
            v[62] = 0.35; // slight acoustic shift -> initially separate cluster if strict
            l2_normalize(&mut v);
            v
        };

        // Call #1: assign, rename Speaker 1 -> Sarah, save voiceprint
        let mut call1 = SpeakerClusterer::new("coreml-wespeaker-v1", 0.65, 6);
        let a1 = call1.assign(&sarah_emb, 4.0);
        let a2 = call1.assign(&alex_emb, 3.0);
        assert_eq!(a1.label, "Speaker 1");
        assert_eq!(a2.label, "Speaker 2");

        let saved_sarah = call1
            .rename_speaker(&a1.speaker_id, "Sarah")
            .expect("rename returns saved voiceprint");
        assert_eq!(saved_sarah.name, "Sarah");

        // Call #2: brand-new session pre-loaded with Sarah's saved voiceprint auto-recognizes her!
        let mut call2 = SpeakerClusterer::new("coreml-wespeaker-v1", 0.65, 6);
        call2.load_saved_voiceprints(vec![saved_sarah]);
        let mut sarah_call2_emb = sarah_emb.clone();
        sarah_call2_emb[12] = 0.15;
        l2_normalize(&mut sarah_call2_emb);

        let rec = call2.assign(&sarah_call2_emb, 5.0);
        assert_eq!(rec.label, "Sarah");
        assert!(rec.is_new);

        // Merge test: suppose a noisy speaker spawns a second cluster and user merges it
        let mut merge_clusterer = SpeakerClusterer::new("coreml-wespeaker-v1", 0.96, 6);
        let s1 = merge_clusterer.assign(&alex_emb, 3.0);
        let s2 = merge_clusterer.assign(&alex_variant, 2.5);
        assert_ne!(s1.speaker_id, s2.speaker_id);
        merge_clusterer.rename_speaker(&s1.speaker_id, "Alex");
        let (merged_label, _) = merge_clusterer
            .merge_speakers(&s2.speaker_id, &s1.speaker_id)
            .expect("merge succeeds");
        assert_eq!(merged_label, "Alex");
        assert_eq!(merge_clusterer.clusters().len(), 1);
        assert!((merge_clusterer.clusters()[0].speech_secs - 5.5).abs() < 1e-4);
    }

    #[test]
    fn clusterer_caps_max_speakers_and_computes_talk_stats() {
        let mut clusterer = SpeakerClusterer::new("coreml-v1", 0.80, 2);
        let mut v0 = vec![0.0f32; 32];
        v0[0] = 1.0;
        let mut v1 = vec![0.0f32; 32];
        v1[10] = 1.0;
        let mut v_overflow = vec![0.0f32; 32];
        v_overflow[20] = 1.0;

        clusterer.assign(&v0, 2.0);
        clusterer.assign(&v1, 2.0);
        let before_c0 = clusterer.clusters()[0].centroid.clone();
        let before_c1 = clusterer.clusters()[1].centroid.clone();
        clusterer.assign(&v_overflow, 2.0);

        assert_eq!(clusterer.clusters().len(), 2, "must not exceed max_speakers=2");
        // Overflow assignment below threshold must NOT poison existing centroids or inflate sample_count.
        assert_eq!(clusterer.clusters()[0].centroid, before_c0);
        assert_eq!(clusterer.clusters()[1].centroid, before_c1);
        assert_eq!(clusterer.clusters()[0].sample_count, 1);
        assert_eq!(clusterer.clusters()[1].sample_count, 1);

        clusterer.record_user_speech_secs(4.0);
        let stats = clusterer.talk_stats();
        assert_eq!(stats.len(), 3);
        let ratio_sum: f32 = stats.iter().map(|s| s.ratio).sum();
        assert!((ratio_sum - 1.0).abs() < 1e-4);
        assert_eq!(stats[0].label, "You");
        assert!((stats[0].ratio - 0.4).abs() < 1e-4);
    }

    #[test]
    fn rename_speaker_handles_non_ascii_and_does_not_clobber_false_match_profile() {
        let mut e1 = vec![0.0f32; 16];
        e1[0] = 1.0;
        let mut e2 = vec![0.0f32; 16];
        e2[4] = 1.0;

        let mut clusterer = SpeakerClusterer::new("coreml-v1", 0.70, 6);
        let a1 = clusterer.assign(&e1, 2.0);
        let a2 = clusterer.assign(&e2, 2.0);

        let vp_zh1 = clusterer.rename_speaker(&a1.speaker_id, "张伟").unwrap();
        let vp_zh2 = clusterer.rename_speaker(&a2.speaker_id, "李娜").unwrap();
        assert_ne!(
            vp_zh1.id, vp_zh2.id,
            "distinct non-ASCII speaker names must not collide on voiceprint id"
        );

        // False auto-match correction: renaming an auto-matched "Sarah" cluster to "Emily"
        // must keep Sarah's saved voiceprint intact under Sarah's ID.
        let mut call2 = SpeakerClusterer::new("coreml-v1", 0.70, 6);
        let sarah_vp = SavedVoiceprint {
            id: "vp-sarah-12345678".into(),
            name: "Sarah".into(),
            backend_id: "coreml-v1".into(),
            embedding: e1.clone(),
            sample_count: 5,
        };
        call2.load_saved_voiceprints(vec![sarah_vp.clone()]);
        let matched = call2.assign(&e1, 2.0);
        assert_eq!(matched.label, "Sarah");
        let emily_vp = call2.rename_speaker(&matched.speaker_id, "Emily").unwrap();
        assert_ne!(emily_vp.id, sarah_vp.id);
        assert_eq!(
            call2
                .saved_voiceprint_by_id(&sarah_vp.id)
                .map(|p| p.name),
            Some("Sarah".to_string())
        );
        assert_eq!(
            call2
                .saved_voiceprint_by_id(&emily_vp.id)
                .map(|p| p.name),
            Some("Emily".to_string())
        );
    }

    #[test]
    fn cosine_similarity_and_saved_profiles_reject_nan_and_inf() {
        assert_eq!(cosine_similarity(&[f32::NAN, 1.0], &[1.0, 1.0]), 0.0);
        assert_eq!(cosine_similarity(&[f32::INFINITY, 1.0], &[1.0, 1.0]), 0.0);

        let mut clusterer = SpeakerClusterer::new("coreml-v1", 0.70, 6);
        let mut valid_emb = vec![0.0f32; 8];
        valid_emb[2] = 1.0;
        clusterer.load_saved_voiceprints(vec![
            SavedVoiceprint {
                id: "bad-nan".into(),
                name: "Poison".into(),
                backend_id: "coreml-v1".into(),
                embedding: vec![f32::NAN; 8],
                sample_count: 1,
            },
            SavedVoiceprint {
                id: "good-alex".into(),
                name: "Alex".into(),
                backend_id: "coreml-v1".into(),
                embedding: valid_emb.clone(),
                sample_count: 3,
            },
        ]);
        let assigned = clusterer.assign(&valid_emb, 2.0);
        assert_eq!(assigned.label, "Alex");
    }


    #[test]
    fn short_noisy_turn_does_not_spawn_spurious_speaker_or_drift_centroid() {
        let mut clusterer = SpeakerClusterer::new("coreml-campplus-v1", 0.45, 8);
        let spk1 = vec![1.0, 0.0, 0.0];
        let a1 = clusterer.assign(&spk1, 3.0);
        assert_eq!(a1.speaker_id, "spk-1");

        // Short 0.8s interjection with noisy similarity ~0.39: stays on spk-1 without drifting centroid.
        let mut noisy_same = vec![0.39, 0.92, 0.0];
        l2_normalize(&mut noisy_same);
        let a_short = clusterer.assign(&noisy_same, 0.8);
        assert_eq!(a_short.speaker_id, "spk-1");
        assert!(!a_short.is_new);
        assert_eq!(clusterer.clusters().len(), 1);
        assert_eq!(
            clusterer.clusters()[0].sample_count,
            1,
            "sub-threshold short turn should not pollute centroid"
        );

        // Even an orthogonal (<1.8s) VoIP crosstalk/laughter burst MUST NOT mint a phantom speaker
        // cluster or drift spk-1's centroid.
        let short_crosstalk = vec![0.0, 0.0, 1.0];
        let a_crosstalk = clusterer.assign(&short_crosstalk, 1.1);
        assert_eq!(a_crosstalk.speaker_id, "spk-1");
        assert!(!a_crosstalk.is_new);
        assert_eq!(clusterer.clusters().len(), 1);
        assert_eq!(clusterer.clusters()[0].sample_count, 1);

        // Borderline moderate (2.0s) turn just below threshold (sim ~0.40 >= 0.45 - 0.08) also
        // stays on spk-1 without spawning a phantom cluster or drifting centroid.
        let mut mod_borderline = vec![0.40, 0.916, 0.0];
        l2_normalize(&mut mod_borderline);
        let a_mod = clusterer.assign(&mod_borderline, 2.0);
        assert_eq!(a_mod.speaker_id, "spk-1");
        assert!(!a_mod.is_new);
        assert_eq!(clusterer.clusters().len(), 1);
        assert_eq!(clusterer.clusters()[0].sample_count, 1);

        // Positive guard: a genuine distinct speaker with >=1.8s clean speech clearly below the
        // spawn margin MUST split into spk-2 immediately.
        let clearly_diff = vec![0.0, 0.0, 1.0];
        let a_diff = clusterer.assign(&clearly_diff, 1.9);
        assert_eq!(a_diff.speaker_id, "spk-2");
        assert!(a_diff.is_new);

        // Positive guard: a known saved cross-call voiceprint MUST still be recognized even on a
        // short (<1.8s) turn.
        clusterer.load_saved_voiceprints(vec![SavedVoiceprint {
            id: "vp-bob-12345678".into(),
            name: "Bob Smith".into(),
            backend_id: "coreml-campplus-v1".into(),
            embedding: vec![0.0, 1.0, 0.0],
            sample_count: 4,
        }]);
        let a_saved_short = clusterer.assign(&[0.0, 1.0, 0.0], 1.1);
        assert_eq!(a_saved_short.label, "Bob Smith");
        assert!(a_saved_short.is_new);
    }

    #[test]
    fn max_speakers_overflow_does_not_poison_weak_cold_start_centroid() {
        let mut clusterer = SpeakerClusterer::new("coreml-campplus-v1", 0.50, 2);
        // Seed spk-1 and spk-2 with short (<2.0s) phrases so is_weak_seed is true for >=2.0s turns.
        let a1 = clusterer.assign(&[1.0, 0.0, 0.0], 1.0);
        let a2 = clusterer.assign(&[0.0, 1.0, 0.0], 1.85);
        assert_eq!(a1.speaker_id, "spk-1");
        assert_eq!(a2.speaker_id, "spk-2");
        assert_eq!(clusterer.clusters()[0].sample_count, 1);
        assert_eq!(clusterer.clusters()[1].sample_count, 1);

        // Unrelated 3rd speaker (sim = 0.0) forced into an existing cluster due to max_speakers=2.
        let a3 = clusterer.assign(&[0.0, 0.0, 1.0], 3.0);
        assert!(!a3.is_new);
        assert_eq!(clusterer.clusters().len(), 2);
        assert_eq!(
            clusterer.clusters()[0].sample_count,
            1,
            "overflow assignment with sim < effective_threshold must not poison weak seed centroid"
        );
        assert_eq!(clusterer.clusters()[1].sample_count, 1);
        assert!((clusterer.clusters()[0].centroid[0] - 1.0).abs() < 1e-6);
        assert!((clusterer.clusters()[1].centroid[1] - 1.0).abs() < 1e-6);
    }


    #[test]
    fn speaker_clusterer_excludes_owner_voiceprint_from_remote_recall() {
        let mut clusterer = SpeakerClusterer::new("coreml-campplus-v1", 0.44, 8);
        clusterer.load_saved_voiceprints(vec![
            SavedVoiceprint {
                id: OWNER_VOICEPRINT_ID.into(),
                name: OWNER_VOICEPRINT_NAME.into(),
                backend_id: "coreml-campplus-v1".into(),
                embedding: vec![1.0, 0.0, 0.0],
                sample_count: 3,
            },
            SavedVoiceprint {
                id: "spk-sarah".into(),
                name: "Sarah".into(),
                backend_id: "coreml-campplus-v1".into(),
                embedding: vec![0.0, 1.0, 0.0],
                sample_count: 3,
            },
        ]);

        // Remote audio matching owner's embedding should NOT be recalled as "Me".
        let a_remote = clusterer.assign(&[1.0, 0.0, 0.0], 2.5);
        assert_ne!(a_remote.label, OWNER_VOICEPRINT_NAME);
        assert_eq!(a_remote.label, "Speaker 1");

        // Remote audio matching Sarah still recalls "Sarah".
        let a_sarah = clusterer.assign(&[0.0, 1.0, 0.0], 2.5);
        assert_eq!(a_sarah.label, "Sarah");
    }

    #[test]
    fn switching_media_source_scope_spawns_new_speaker_and_recalls_previous_tab_on_return() {
        let mut clusterer = SpeakerClusterer::new("coreml-campplus-v1", 0.44, 2);

        // Video A starts -> Speaker 1
        assert!(clusterer.set_source_scope(Some("youtube:vid-a".into())));
        let a1 = clusterer.assign(&[1.0, 0.0, 0.0], 3.0);
        assert_eq!(a1.speaker_id, "spk-1");
        assert_eq!(a1.label, "Speaker 1");
        assert_eq!(
            clusterer.last_speaker_in_active_scope().map(|(id, _, _)| id),
            Some("spk-1".to_string())
        );

        // Second speaker in Video A fills max_speakers (2) for Video A
        let a2 = clusterer.assign(&[0.0, 1.0, 0.0], 3.0);
        assert_eq!(a2.speaker_id, "spk-2");

        // Switch Chrome tab to Video B -> even an acoustically identical voice spawns a new speaker,
        // max_speakers from Video A does NOT force-merge Video B into Video A, and fallback is None.
        assert!(clusterer.set_source_scope(Some("youtube:vid-b".into())));
        assert!(clusterer.last_speaker_in_active_scope().is_none());
        let b1 = clusterer.assign(&[1.0, 0.0, 0.0], 3.0);
        assert_eq!(b1.speaker_id, "spk-3");
        assert_eq!(b1.label, "Speaker 3");
        assert!(b1.is_new);

        // Second turn in Video B stays on spk-3
        let b2 = clusterer.assign(&[0.98, 0.1, 0.0], 2.5);
        assert_eq!(b2.speaker_id, "spk-3");
        assert!(!b2.is_new);

        // Switching back to Video A recalls spk-1 without creating a duplicate speaker
        assert!(clusterer.set_source_scope(Some("youtube:vid-a".into())));
        let a_back = clusterer.assign(&[1.0, 0.0, 0.0], 2.5);
        assert_eq!(a_back.speaker_id, "spk-1");
        assert!(!a_back.is_new);
    }

    #[test]
    fn speaker_clusterer_guards_nan_threshold() {
        let mut clusterer = SpeakerClusterer::new("coreml-campplus-v1", f32::NAN, 4);
        let first = clusterer.assign(&[1.0, 0.0, 0.0], 3.0);
        let second = clusterer.assign(&[0.99, 0.05, 0.0], 3.0);
        assert_eq!(
            first.speaker_id, second.speaker_id,
            "NaN threshold must fall back to finite default so same speaker clusters together"
        );
    }

    #[test]
    fn diarize_timed_turns_credits_fallback_speaker_talk_stats() {
        struct NullEmbedder;
        impl dictation_core::SpeakerEmbedder for NullEmbedder {
            fn backend_id(&self) -> &'static str {
                "null-test"
            }
            fn dimension(&self) -> usize {
                3
            }
            fn default_threshold(&self) -> f32 {
                0.52
            }
            fn embed(&self, _pcm_16k: &[f32]) -> Option<Vec<f32>> {
                None
            }
        }
        let embedder = NullEmbedder;
        let mut clusterer = SpeakerClusterer::new("null-test", 0.52, 4);
        let first = clusterer.assign(&[1.0, 0.0, 0.0], 2.0);
        let pcm = synth_voice(140.0, 700.0, 0.45, 0.15);
        let turns = diarize_timed_turns(
            &embedder,
            &mut clusterer,
            &pcm,
            &[],
            "sounds good",
            "",
            None,
            Some((
                first.speaker_id.clone(),
                first.label.clone(),
                Some(first.color_idx),
            )),
        );
        assert_eq!(turns.len(), 1);
        assert_eq!(
            turns[0].speaker_id.as_deref(),
            Some(first.speaker_id.as_str())
        );
        assert!(turns[0].dur_secs >= 0.3);
        let stats = clusterer.talk_stats();
        let spk = stats
            .iter()
            .find(|s| s.speaker_id == first.speaker_id)
            .expect("speaker should exist in talk_stats");
        let expected = 2.0 + turns[0].dur_secs;
        assert!(
            (spk.speech_secs - expected).abs() < 0.01,
            "fallback turn duration should be credited to talk_stats (expected {expected}, got {})",
            spk.speech_secs
        );
    }

    #[test]
    fn rename_speaker_session_only_updates_current_call_without_leaking_to_next_session() {
        let mut clusterer = SpeakerClusterer::new("test-backend", 0.55, 6);
        let emb_a = [1.0, 0.0, 0.0, 0.0];
        let first = clusterer.assign(&emb_a, 2.5);
        assert_eq!(first.label, "Speaker 1");

        assert!(clusterer.rename_speaker_session_only(&first.speaker_id, "Alice Chen"));
        assert!(!clusterer.rename_speaker_session_only(&first.speaker_id, "   "));
        assert!(!clusterer.rename_speaker_session_only("spk-999", "Ghost"));

        // Same session keeps the renamed label.
        let second = clusterer.assign(&emb_a, 2.0);
        assert_eq!(second.speaker_id, first.speaker_id);
        assert_eq!(second.label, "Alice Chen");
        assert!(clusterer.clusters()[0].saved_profile_id.is_none());

        // Starting a new session must NOT auto-match "Alice Chen" via cross-session voiceprints.
        clusterer.reset_session();
        let next_call = clusterer.assign(&emb_a, 2.5);
        assert_eq!(next_call.label, "Speaker 1");
    }
}
