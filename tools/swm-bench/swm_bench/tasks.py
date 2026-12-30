"""Strictly causal checkpoint construction and automatic evaluators for T1..T4."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import re
import time
from typing import Any

from .schema import (
    ReplayAttentionEvent,
    ReplayDataset,
    ReplayEpisode,
    ReplayEvent,
    ReplayTranscriptSession,
    WorldModelAgent,
    canonical_workstream_key,
)


_ANAPHORA_RE = re.compile(
    r"\b(this|that|it|these|those|them|same|above|earlier|again|go ahead|follow up|also|next)\b",
    re.IGNORECASE,
)


def event_workstream(episode: ReplayEpisode, event: ReplayEvent) -> tuple[str, str]:
    return canonical_workstream_key(
        workspace_project=episode.workspace_project,
        app_name=event.app_name,
        context_label=event.context_label,
        window_title=event.window_title,
        url_path=event.url_path,
        url_domain=event.url_domain,
    )


def ndcg_at_k(predicted_ids: list[str], relevance: dict[str, float], k: int = 5) -> float:
    """Computes normalized Discounted Cumulative Gain @ k with graded relevance."""
    if not relevance or k <= 0:
        return 0.0
    dcg = 0.0
    seen: set[str] = set()
    for rank, ws_id in enumerate(predicted_ids[:k], start=1):
        if ws_id in seen:
            continue
        seen.add(ws_id)
        rel = relevance.get(ws_id, 0.0)
        if rel > 0.0:
            dcg += rel / math.log2(rank + 1)

    ideal_rels = sorted((r for r in relevance.values() if r > 0.0), reverse=True)[:k]
    idcg = sum(rel / math.log2(rank + 1) for rank, rel in enumerate(ideal_rels, start=1))
    return (dcg / idcg) if idcg > 0.0 else 0.0


def recall_at_k(predicted_ids: list[str], truth_ids: set[str], k: int = 5) -> float:
    if not truth_ids or k <= 0:
        return 0.0
    hits = len(set(predicted_ids[:k]) & truth_ids)
    return hits / min(len(truth_ids), k)


def reciprocal_rank(predicted_ids: list[str], target_id: str) -> float:
    for rank, cid in enumerate(predicted_ids, start=1):
        if cid == target_id:
            return 1.0 / rank
    return 0.0


@dataclass(frozen=True)
class CheckpointEvalConfig:
    """Configuration for strictly causal replay checkpoints."""

    min_prefix_episodes: int = 8
    checkpoint_stride_episodes: int = 12
    future_horizon_ms: int = 4 * 3600 * 1000  # 4-hour unseen future horizon
    min_transition_gap_ms: int = 2_000  # ignore <2s accidental bounce switches
    stats_stride_episodes: int = 15


@dataclass
class TaskScorecard:
    agent_name: str
    # T1: Active workstream & priority ranking
    t1_checkpoints: int = 0
    t1_ndcg_at_5: float = 0.0
    t1_recall_at_5: float = 0.0
    t1_top1_hit: float = 0.0
    # T2: Next-context transition prediction (online forward world model)
    t2_transitions: int = 0
    t2_top1_acc: float = 0.0
    t2_top3_acc: float = 0.0
    # T3: Ambiguous continuation / thread contextualization
    t3_queries: int = 0
    t3_top1_acc: float = 0.0
    t3_top3_acc: float = 0.0
    t3_mrr: float = 0.0
    t3_avg_context_tokens: float = 0.0
    # T4: Compressive scaling & schema verification
    t4_final_memory_tokens: int = 0
    t4_early_tokens_per_ep: float = 0.0
    t4_late_tokens_per_ep: float = 0.0
    t4_compression_ratio: float = 1.0  # < 1.0 means growth is flattening (compressive!)
    t4_schema_pass_rate: float = 1.0
    t4_total_observe_ms: float = 0.0
    t4_curve: list[dict[str, Any]] = field(default_factory=list)
    # T5: Hierarchical synthesis quality (Projects, Themes, Dedup, Substantive Coverage)
    t5_projects: int = 0
    t5_themes: int = 0
    t5_theme_dedup: float = 0.0
    t5_coverage: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "agentName": self.agent_name,
            "t1": {
                "checkpoints": self.t1_checkpoints,
                "ndcgAt5": round(self.t1_ndcg_at_5, 4),
                "recallAt5": round(self.t1_recall_at_5, 4),
                "top1Hit": round(self.t1_top1_hit, 4),
            },
            "t2": {
                "transitions": self.t2_transitions,
                "top1Acc": round(self.t2_top1_acc, 4),
                "top3Acc": round(self.t2_top3_acc, 4),
            },
            "t3": {
                "queries": self.t3_queries,
                "top1Acc": round(self.t3_top1_acc, 4),
                "top3Acc": round(self.t3_top3_acc, 4),
                "mrr": round(self.t3_mrr, 4),
                "avgContextTokens": round(self.t3_avg_context_tokens, 1),
            },
            "t4": {
                "finalMemoryTokens": self.t4_final_memory_tokens,
                "earlyTokensPerEp": round(self.t4_early_tokens_per_ep, 2),
                "lateTokensPerEp": round(self.t4_late_tokens_per_ep, 2),
                "compressionRatio": round(self.t4_compression_ratio, 3),
                "schemaPassRate": round(self.t4_schema_pass_rate, 4),
                "totalObserveMs": round(self.t4_total_observe_ms, 2),
                "curve": self.t4_curve,
            },
            "t5": {
                "projects": self.t5_projects,
                "themes": self.t5_themes,
                "themeDedup": round(self.t5_theme_dedup, 4),
                "coverage": round(self.t5_coverage, 4),
            },
        }


def _future_workstream_relevance(
    episodes: list[ReplayEpisode],
    attention_events: list[ReplayAttentionEvent],
    start_ms: int,
    end_ms: int,
) -> dict[str, float]:
    """Computes graded ground-truth priority relevance from unseen future window `(start_ms, end_ms]`."""
    scores: dict[str, float] = {}
    for ep in episodes:
        if ep.ended_at_ms <= start_ms or ep.started_at_ms > end_ms:
            continue
        for ev in ep.events:
            if not (start_ms < ev.ts_ms <= end_ms):
                continue
            ws_id, _ = event_workstream(ep, ev)
            if ev.kind in {"dictation", "ask", "anchor_qa"}:
                weight = 3.0
            elif ev.kind in {"call", "flag"}:
                weight = 2.0
            elif ev.kind == "app_switch":
                weight = 0.5
            else:
                weight = 0.25
            scores[ws_id] = scores.get(ws_id, 0.0) + weight

    # Also reward workstreams where the user actively jumped to / resolved an Attention item.
    for att in attention_events:
        if not (start_ms < att.ts_ms <= end_ms):
            continue
        if att.action in {"jumped_auto_next", "jumped", "auto_resolved"}:
            ws_id, _ = canonical_workstream_key(None, att.source_label or "App", att.title)
            scores[ws_id] = scores.get(ws_id, 0.0) + 2.0

    # Log-dampen raw counts so one burst of 40 rapid switches doesn't dwarf 3 deliberate dictations.
    return {ws: math.log1p(raw) for ws, raw in scores.items() if raw > 0.0}


def evaluate_agent_on_dataset(
    agent: WorldModelAgent,
    dataset: ReplayDataset,
    config: CheckpointEvalConfig | None = None,
) -> TaskScorecard:
    """Runs a strictly causal online replay of `dataset` against `agent`.

    Guarantee: at every evaluation point `t`, `agent` has ONLY observed episodes, transcripts,
    and attention events whose timestamps are `<= t`.
    """
    cfg = config or CheckpointEvalConfig()
    agent.reset()

    episodes = sorted(dataset.episodes, key=lambda e: (e.ended_at_ms, e.started_at_ms, e.id))
    transcripts = sorted(dataset.transcripts, key=lambda t: (t.ended_at_ms, t.id))
    attention_events = sorted(dataset.attention_events, key=lambda a: (a.ts_ms, a.id))

    tr_idx = 0
    att_idx = 0
    seen_workstreams: set[str] = set()
    prev_ws: str | None = None
    prev_ws_ts: int = 0
    prev_app: str = "Unknown"
    prev_text: str = ""

    t1_ndcg_sum = 0.0
    t1_recall_sum = 0.0
    t1_top1_sum = 0.0
    t1_count = 0

    t2_top1_hits = 0
    t2_top3_hits = 0
    t2_count = 0

    t3_top1_hits = 0
    t3_top3_hits = 0
    t3_mrr_sum = 0.0
    t3_tokens_sum = 0
    t3_count = 0

    curve: list[dict[str, Any]] = []
    schema_checks = 0
    schema_passes = 0
    total_observe_ms = 0.0

    def advance_side_streams(up_to_ms: int) -> None:
        nonlocal tr_idx, att_idx, total_observe_ms
        while tr_idx < len(transcripts) and transcripts[tr_idx].ended_at_ms <= up_to_ms:
            t0 = time.perf_counter()
            agent.observe_transcript(transcripts[tr_idx])
            total_observe_ms += (time.perf_counter() - t0) * 1000.0
            tr_idx += 1
        while att_idx < len(attention_events) and attention_events[att_idx].ts_ms <= up_to_ms:
            t0 = time.perf_counter()
            agent.observe_attention(attention_events[att_idx])
            total_observe_ms += (time.perf_counter() - t0) * 1000.0
            att_idx += 1

    for ep_idx, ep in enumerate(episodes, start=1):
        # Strictly causal: evaluate T2 (transitions) and T3 (ambiguous continuations) on `ep`
        # BEFORE calling `agent.observe_episode(ep)` so there is ZERO leakage!
        if ep_idx > cfg.min_prefix_episodes:
            advance_side_streams(ep.started_at_ms)
            for ev in ep.events:
                ws_id, _ = event_workstream(ep, ev)

                # T2: Next-context transition prediction
                if (
                    prev_ws is not None
                    and ws_id != prev_ws
                    and ws_id in seen_workstreams
                    and (ev.ts_ms - prev_ws_ts) >= cfg.min_transition_gap_ms
                ):
                    preds = agent.predict_next(
                        current_workstream_id=prev_ws,
                        current_app=prev_app,
                        recent_text=prev_text,
                        now_ms=ev.ts_ms,
                        top_k=5,
                    )
                    t2_count += 1
                    if preds and preds[0] == ws_id:
                        t2_top1_hits += 1
                    if ws_id in preds[:3]:
                        t2_top3_hits += 1

                # T3: Continuation / reference contextualization (hide context_label & project!)
                if (
                    ev.kind in {"dictation", "ask", "anchor_qa"}
                    and ws_id in seen_workstreams
                    and len(ev.summary.strip()) >= 8
                ):
                    is_ambiguous_or_short = (
                        bool(_ANAPHORA_RE.search(ev.summary)) or len(ev.summary.strip()) <= 160
                    )
                    if is_ambiguous_or_short:
                        ctx = agent.contextualize(
                            prompt=ev.summary.strip(),
                            app_name=ev.app_name,
                            now_ms=ev.ts_ms,
                            top_k=5,
                        )
                        t3_count += 1
                        cands = ctx.candidate_workstream_ids
                        if cands and cands[0] == ws_id:
                            t3_top1_hits += 1
                        if ws_id in cands[:3]:
                            t3_top3_hits += 1
                        t3_mrr_sum += reciprocal_rank(cands, ws_id)
                        t3_tokens_sum += ctx.context_tokens

                prev_ws = ws_id
                prev_ws_ts = ev.ts_ms
                prev_app = ev.app_name
                if ev.kind in {"dictation", "ask", "anchor_qa"} and ev.summary.strip():
                    prev_text = ev.summary.strip()
        else:
            for ev in ep.events:
                ws_id, _ = event_workstream(ep, ev)
                prev_ws = ws_id
                prev_ws_ts = ev.ts_ms
                prev_app = ev.app_name
                if ev.kind in {"dictation", "ask", "anchor_qa"} and ev.summary.strip():
                    prev_text = ev.summary.strip()

        # Now let the agent observe the episode (and side streams up to its end).
        advance_side_streams(ep.ended_at_ms)
        t0 = time.perf_counter()
        agent.observe_episode(ep)
        total_observe_ms += (time.perf_counter() - t0) * 1000.0
        for ev in ep.events:
            ws_id, _ = event_workstream(ep, ev)
            seen_workstreams.add(ws_id)

        # T1: At causal checkpoints, predict active workstream priorities for unseen (t, t + horizon]
        if (
            ep_idx >= cfg.min_prefix_episodes
            and ep_idx < len(episodes)
            and (ep_idx - cfg.min_prefix_episodes) % cfg.checkpoint_stride_episodes == 0
        ):
            now_ms = ep.ended_at_ms
            future_rel = _future_workstream_relevance(
                episodes=episodes[ep_idx:],
                attention_events=attention_events,
                start_ms=now_ms,
                end_ms=now_ms + cfg.future_horizon_ms,
            )
            # Only evaluate on previously-seen or active-universe checkpoints with non-empty future.
            if future_rel:
                ranked = agent.rank_workstreams(now_ms=now_ms, top_k=10)
                pred_ids = [r.workstream_id for r in ranked]
                top_truth_id = max(future_rel.items(), key=lambda kv: kv[1])[0]
                t1_ndcg_sum += ndcg_at_k(pred_ids, future_rel, k=5)
                t1_recall_sum += recall_at_k(pred_ids, set(future_rel.keys()), k=5)
                if pred_ids and pred_ids[0] == top_truth_id:
                    t1_top1_sum += 1.0
                t1_count += 1

        # T4: Sample compressive scaling & schema health periodically + at the end
        if ep_idx % cfg.stats_stride_episodes == 0 or ep_idx == len(episodes):
            st = agent.memory_stats()
            schema_checks += 1
            if st.schema_valid:
                schema_passes += 1
            curve.append(
                {
                    "episodeIdx": ep_idx,
                    "memoryTokens": st.memory_tokens,
                    "workstreams": st.workstream_count,
                    "entities": st.entity_count,
                    "rules": st.rule_count,
                    "schemaValid": st.schema_valid,
                }
            )

    # Compute early vs. late token growth slope (NeoCognition compressive vs expansive metric)
    final_tokens = curve[-1]["memoryTokens"] if curve else 0
    early_slope = 0.0
    late_slope = 0.0
    compression_ratio = 1.0
    if len(curve) >= 2:
        mid = len(curve) // 2
        p0 = curve[0]
        pm = curve[mid]
        p1 = curve[-1]
        early_eps = max(1, pm["episodeIdx"])
        late_eps = max(1, p1["episodeIdx"] - pm["episodeIdx"])
        early_slope = pm["memoryTokens"] / early_eps
        late_slope = max(0.0, (p1["memoryTokens"] - pm["memoryTokens"]) / late_eps)
        if early_slope > 1e-6:
            compression_ratio = late_slope / early_slope

    # T5: Evaluate 3-tier hierarchy quality (projects, themes, deduplication, substantive coverage)
    t5_projects = 0
    t5_themes = 0
    t5_theme_dedup = 0.0
    t5_coverage = 0.0
    swm_state = getattr(agent, "state", None)
    if swm_state is not None and hasattr(swm_state, "projects") and hasattr(swm_state, "themes"):
        t5_projects = len(swm_state.projects)
        t5_themes = len(swm_state.themes)
        if t5_themes > 0:
            by_proj: dict[str, list[set[str]]] = {}
            for th in swm_state.themes.values():
                toks = {
                    t
                    for t in re.findall(r"[a-z0-9]+", th.name.lower())
                    if len(t) >= 3 and t not in {"and", "the", "for", "with"}
                }
                by_proj.setdefault(th.project_id, []).append(toks)
            total_pairs = 0
            dup_pairs = 0
            for t_list in by_proj.values():
                for i in range(len(t_list)):
                    for j in range(i + 1, len(t_list)):
                        total_pairs += 1
                        union = t_list[i] | t_list[j]
                        jacc = (len(t_list[i] & t_list[j]) / len(union)) if union else 0.0
                        if jacc >= 0.45:
                            dup_pairs += 1
            t5_theme_dedup = 1.0 - (dup_pairs / total_pairs) if total_pairs > 0 else 1.0
        substantive_ws = [ws for ws in swm_state.workstreams.values() if ws.dictation_count > 0]
        if substantive_ws:
            covered = sum(
                1 for ws in substantive_ws if ws.project_id is not None and ws.theme_id is not None
            )
            t5_coverage = covered / len(substantive_ws)

    return TaskScorecard(
        agent_name=agent.name,
        t1_checkpoints=t1_count,
        t1_ndcg_at_5=(t1_ndcg_sum / t1_count) if t1_count else 0.0,
        t1_recall_at_5=(t1_recall_sum / t1_count) if t1_count else 0.0,
        t1_top1_hit=(t1_top1_sum / t1_count) if t1_count else 0.0,
        t2_transitions=t2_count,
        t2_top1_acc=(t2_top1_hits / t2_count) if t2_count else 0.0,
        t2_top3_acc=(t2_top3_hits / t2_count) if t2_count else 0.0,
        t3_queries=t3_count,
        t3_top1_acc=(t3_top1_hits / t3_count) if t3_count else 0.0,
        t3_top3_acc=(t3_top3_hits / t3_count) if t3_count else 0.0,
        t3_mrr=(t3_mrr_sum / t3_count) if t3_count else 0.0,
        t3_avg_context_tokens=(t3_tokens_sum / t3_count) if t3_count else 0.0,
        t4_final_memory_tokens=final_tokens,
        t4_early_tokens_per_ep=early_slope,
        t4_late_tokens_per_ep=late_slope,
        t4_compression_ratio=compression_ratio,
        t4_schema_pass_rate=(schema_passes / schema_checks) if schema_checks else 1.0,
        t4_total_observe_ms=total_observe_ms,
        t4_curve=curve,
        t5_projects=t5_projects,
        t5_themes=t5_themes,
        t5_theme_dedup=t5_theme_dedup,
        t5_coverage=t5_coverage,
    )
