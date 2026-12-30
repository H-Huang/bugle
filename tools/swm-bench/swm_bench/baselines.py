"""Baseline world-model agents B0..B3 implementing the uniform `WorldModelAgent` protocol.

- B0 (`RecencyFrequencyBaseline`): Exponentially decayed recency/frequency + 1st-order counts.
- B1 (`CurrentBugleRetrieverBaseline`): Faithful simulation of current Bugle `ActivityRecap`
  (sliding 6-episode horizon + keyword search over recent raw summaries).
- B2 (`ExpansiveNotesBaseline`): Append-only Markdown memory notes (unbounded linear growth).
- B3 (`TypedSwmBaseline`): Compressive strongly-typed SWM updated exclusively through
  verifiable `SwmPatch` diffs with an optional pluggable `PatchConsolidator` for Stage 1 LLMs.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import json
import math
import re
from typing import Protocol

from .schema import (
    ContextRetrievalResult,
    MemoryStats,
    RankedWorkstream,
    ReplayAttentionEvent,
    ReplayEpisode,
    ReplayTranscriptSession,
    canonical_workstream_key,
    estimate_tokens,
    normalize_slug,
)
from .swm_types import (
    CompactStateOp,
    RecordTransitionOp,
    ResolveOpenLoopOp,
    SwmOp,
    SwmPatch,
    SwmState,
    TransitionWorkstreamOp,
    UpsertEntityOp,
    UpsertOpenLoopOp,
    UpsertRuleOp,
    UpsertSoftwareMapOp,
    UpsertWorkstreamOp,
    apply_patch,
    serialize_swm_state_compact,
    validate_swm_state,
    verify_and_apply_patch,
)
from .tasks import event_workstream

_TOKEN_RE = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_./#-]{1,36}")
_ISSUE_PR_RE = re.compile(r"\b(?:PR|pr|issue|ticket|bug)?\s*#(\d{2,6})\b")
_FILE_RE = re.compile(r"\b([a-zA-Z0-9_-]+\.(?:rs|ts|tsx|py|md|json|toml|sql|sh|go|js))\b")
_STOPWORDS = frozenset(
    {
        "the",
        "and",
        "for",
        "that",
        "this",
        "with",
        "from",
        "have",
        "just",
        "into",
        "your",
        "you",
        "are",
        "was",
        "were",
        "can",
        "will",
        "would",
        "should",
        "could",
        "what",
        "when",
        "where",
        "how",
        "why",
        "about",
        "they",
        "them",
        "their",
        "there",
        "here",
        "then",
        "than",
        "also",
        "like",
        "yeah",
        "okay",
        "sure",
        "some",
        "more",
        "very",
        "much",
        "been",
        "make",
        "want",
        "need",
        "think",
        "going",
        "really",
        "actually",
        "switched",
        "app",
    }
)


def tokenize(text: str) -> list[str]:
    if not text:
        return []
    out: list[str] = []
    for raw in _TOKEN_RE.findall(text.lower()):
        tok = raw.strip(".,:/#-_")
        if len(tok) >= 3 and tok not in _STOPWORDS and not tok.isdigit():
            out.append(tok)
    return out


def _recency_decay(now_ms: int, last_seen_ms: int, half_life_hours: float) -> float:
    age_hours = max(0.0, (now_ms - last_seen_ms) / 3_600_000.0)
    return math.pow(0.5, age_hours / max(0.1, half_life_hours))


# ============================================================================
# B0: Recency / Frequency Heuristic Baseline
# ============================================================================


@dataclass
class _B0WorkstreamRecord:
    workstream_id: str
    label: str
    last_seen_ms: int
    weighted_score: float
    apps: set[str]
    tokens: Counter[str]


class RecencyFrequencyBaseline:
    """B0: Domain-agnostic decayed frequency + 1st-order transition counter."""

    name = "B0:RecencyFreq"

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._ws: dict[str, _B0WorkstreamRecord] = {}
        self._transitions: dict[str, Counter[str]] = {}
        self._last_ws: str | None = None

    def observe_episode(self, episode: ReplayEpisode) -> None:
        for ev in episode.events:
            ws_id, label = event_workstream(episode, ev)
            weight = 3.0 if ev.kind in {"dictation", "ask", "anchor_qa"} else 0.5
            rec = self._ws.get(ws_id)
            if rec is None:
                rec = _B0WorkstreamRecord(
                    workstream_id=ws_id,
                    label=label,
                    last_seen_ms=ev.ts_ms,
                    weighted_score=weight,
                    apps={ev.app_name},
                    tokens=Counter(),
                )
                self._ws[ws_id] = rec
            else:
                rec.last_seen_ms = max(rec.last_seen_ms, ev.ts_ms)
                rec.weighted_score += weight
                rec.apps.add(ev.app_name)
            for tok in tokenize(f"{label} {ev.summary}"):
                rec.tokens[tok] += 1

            if self._last_ws is not None and self._last_ws != ws_id:
                self._transitions.setdefault(self._last_ws, Counter())[ws_id] += 1
            self._last_ws = ws_id

    def observe_transcript(self, session: ReplayTranscriptSession) -> None:
        pass

    def observe_attention(self, event: ReplayAttentionEvent) -> None:
        pass

    def rank_workstreams(self, now_ms: int, top_k: int = 10) -> list[RankedWorkstream]:
        scored: list[RankedWorkstream] = []
        for rec in self._ws.values():
            score = _recency_decay(now_ms, rec.last_seen_ms, 4.0) * math.log1p(rec.weighted_score)
            scored.append(
                RankedWorkstream(
                    workstream_id=rec.workstream_id,
                    label=rec.label,
                    score=score,
                    state="active",
                )
            )
        scored.sort(key=lambda r: (-r.score, r.workstream_id))
        return scored[:top_k]

    def predict_next(
        self,
        current_workstream_id: str,
        current_app: str,
        recent_text: str,
        now_ms: int,
        top_k: int = 5,
    ) -> list[str]:
        counts = self._transitions.get(current_workstream_id, Counter())
        candidates: dict[str, float] = {}
        for dst, cnt in counts.items():
            if dst != current_workstream_id:
                candidates[dst] = float(cnt) * 2.0
        for r in self.rank_workstreams(now_ms, top_k=top_k + 3):
            if r.workstream_id != current_workstream_id:
                candidates[r.workstream_id] = candidates.get(r.workstream_id, 0.0) + r.score
        ordered = sorted(candidates.items(), key=lambda kv: (-kv[1], kv[0]))
        return [wid for wid, _ in ordered[:top_k]]

    def contextualize(
        self,
        prompt: str,
        app_name: str | None,
        now_ms: int,
        top_k: int = 5,
    ) -> ContextRetrievalResult:
        q_tokens = set(tokenize(prompt))
        scored: list[tuple[float, _B0WorkstreamRecord]] = []
        for rec in self._ws.values():
            overlap = sum(math.log1p(rec.tokens[t]) for t in q_tokens if t in rec.tokens)
            app_bonus = 1.0 if (app_name and app_name in rec.apps) else 0.0
            recency = _recency_decay(now_ms, rec.last_seen_ms, 3.0)
            scored.append((overlap * 1.5 + app_bonus + recency * 2.0, rec))
        scored.sort(key=lambda pair: (-pair[0], pair[1].workstream_id))
        top = scored[:top_k]
        context = "\n".join(f"- {r.label} ({', '.join(sorted(r.apps))})" for _, r in top)
        return ContextRetrievalResult(
            candidate_workstream_ids=[r.workstream_id for _, r in top],
            context_text=context,
            context_tokens=estimate_tokens(context),
        )

    def memory_stats(self) -> MemoryStats:
        serialized = json.dumps(
            {
                "ws": {
                    wid: {
                        "l": r.label,
                        "ts": r.last_seen_ms,
                        "w": round(r.weighted_score, 2),
                        "tk": dict(r.tokens.most_common(12)),
                    }
                    for wid, r in self._ws.items()
                },
                "tr": {k: dict(v) for k, v in self._transitions.items()},
            },
            separators=(",", ":"),
        )
        return MemoryStats(
            memory_tokens=estimate_tokens(serialized),
            workstream_count=len(self._ws),
            entity_count=0,
            rule_count=0,
            schema_valid=True,
        )


# ============================================================================
# B1: Current Bugle Retriever Baseline (ActivityRecap take(6) + keyword search)
# ============================================================================


class CurrentBugleRetrieverBaseline:
    """B1: Faithful model of Bugle's current `ActivityRecap` (last 6 episodes + keyword search)."""

    name = "B1:BugleCurrent"

    def __init__(self, recap_limit: int = 6) -> None:
        self._recap_limit = recap_limit
        self.reset()

    def reset(self) -> None:
        self._episodes: list[ReplayEpisode] = []
        self._transcripts: list[ReplayTranscriptSession] = []

    def observe_episode(self, episode: ReplayEpisode) -> None:
        self._episodes.append(episode)

    def observe_transcript(self, session: ReplayTranscriptSession) -> None:
        self._transcripts.append(session)

    def observe_attention(self, event: ReplayAttentionEvent) -> None:
        # Current Bugle does not feed attention history into ActivityRecap.
        pass

    def rank_workstreams(self, now_ms: int, top_k: int = 10) -> list[RankedWorkstream]:
        # Mirrors `ActivityRecap`: inspects only the newest `recap_limit` (6) episodes!
        recent = self._episodes[-self._recap_limit :]
        seen: dict[str, RankedWorkstream] = {}
        for idx, ep in enumerate(reversed(recent)):
            ep_weight = 1.0 / (1.0 + idx * 0.35)
            for ev in reversed(ep.events):
                ws_id, label = event_workstream(ep, ev)
                bonus = 1.5 if ev.kind in {"dictation", "ask"} else 0.5
                prev = seen.get(ws_id)
                new_score = (prev.score if prev else 0.0) + ep_weight * bonus
                seen[ws_id] = RankedWorkstream(
                    workstream_id=ws_id, label=label, score=new_score, state="active"
                )
        ranked = sorted(seen.values(), key=lambda r: (-r.score, r.workstream_id))
        return ranked[:top_k]

    def predict_next(
        self,
        current_workstream_id: str,
        current_app: str,
        recent_text: str,
        now_ms: int,
        top_k: int = 5,
    ) -> list[str]:
        ranked = [
            r.workstream_id
            for r in self.rank_workstreams(now_ms, top_k=top_k + 2)
            if r.workstream_id != current_workstream_id
        ]
        return ranked[:top_k]

    def contextualize(
        self,
        prompt: str,
        app_name: str | None,
        now_ms: int,
        top_k: int = 5,
    ) -> ContextRetrievalResult:
        q_tokens = set(tokenize(prompt))
        # Current Bugle FTS / LIKE search over recent raw episodes + recap window.
        ws_scores: dict[str, float] = {}
        ws_snippets: dict[str, list[str]] = {}
        for idx, ep in enumerate(reversed(self._episodes[-60:])):
            recency_bonus = 1.2 / (1.0 + idx * 0.15)
            for ev in ep.events:
                ws_id, label = event_workstream(ep, ev)
                ev_tokens = set(tokenize(f"{ep.title} {label} {ev.summary}"))
                overlap = len(q_tokens & ev_tokens)
                app_bonus = 0.6 if (app_name and ev.app_name == app_name) else 0.0
                score = overlap * 1.4 + app_bonus + recency_bonus
                if score > ws_scores.get(ws_id, 0.0):
                    ws_scores[ws_id] = score
                if ev.summary and len(ws_snippets.setdefault(ws_id, [])) < 3:
                    ws_snippets[ws_id].append(f"[{ev.app_name}] {ev.summary[:160]}")

        ordered = sorted(ws_scores.items(), key=lambda kv: (-kv[1], kv[0]))[:top_k]
        blocks = []
        for wid, _ in ordered:
            snips = " | ".join(ws_snippets.get(wid, [])[:2])
            blocks.append(f"{wid}: {snips}")
        ctx_text = "\n".join(blocks)
        return ContextRetrievalResult(
            candidate_workstream_ids=[wid for wid, _ in ordered],
            context_text=ctx_text,
            context_tokens=estimate_tokens(ctx_text),
        )

    def memory_stats(self) -> MemoryStats:
        # Raw uncompacted episode log held in SQLite / FTS index
        raw_lines = []
        ws_set: set[str] = set()
        for ep in self._episodes:
            summaries = " ; ".join(ev.summary[:120] for ev in ep.events if ev.summary)[:320]
            raw_lines.append(f"{ep.id}|{ep.workspace_project}|{ep.primary_app}|{ep.title}|{summaries}")
            for ev in ep.events:
                wid, _ = event_workstream(ep, ev)
                ws_set.add(wid)
        return MemoryStats(
            memory_tokens=estimate_tokens("\n".join(raw_lines)),
            workstream_count=len(ws_set),
            entity_count=0,
            rule_count=0,
            schema_valid=True,
        )


# ============================================================================
# B2: Expansive Markdown Memory Notes Baseline (NeoCognition "Notes" Baseline)
# ============================================================================


@dataclass
class _MarkdownNoteBlock:
    ts_ms: int
    workstream_ids: list[str]
    apps: set[str]
    markdown: str
    tokens: set[str]


class ExpansiveNotesBaseline:
    """B2: Append-only prose/Markdown memory notes (grows linearly; expansive not compressive)."""

    name = "B2:MarkdownNotes"

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._notes: list[_MarkdownNoteBlock] = []
        self._ws_labels: dict[str, str] = {}

    def observe_episode(self, episode: ReplayEpisode) -> None:
        ws_ids: list[str] = []
        apps: set[str] = set(episode.apps)
        bullets: list[str] = []
        for ev in episode.events:
            ws_id, label = event_workstream(episode, ev)
            self._ws_labels[ws_id] = label
            if ws_id not in ws_ids:
                ws_ids.append(ws_id)
            apps.add(ev.app_name)
            if ev.summary.strip():
                bullets.append(f"- ({ev.kind} @ {ev.app_name} / {label}): {ev.summary.strip()[:220]}")
            elif ev.url_path:
                bullets.append(f"- (visit @ {ev.app_name}): {ev.url_path}")

        header = (
            f"## Episode {episode.id} [{episode.workspace_project or episode.primary_app}] "
            f"{episode.title}"
        )
        body = "\n".join(bullets[:10]) if bullets else f"- Apps: {', '.join(sorted(apps))}"
        md = f"{header}\n{body}"
        self._notes.append(
            _MarkdownNoteBlock(
                ts_ms=episode.ended_at_ms,
                workstream_ids=ws_ids,
                apps=apps,
                markdown=md,
                tokens=set(tokenize(md)),
            )
        )

    def observe_transcript(self, session: ReplayTranscriptSession) -> None:
        ws_id, label = canonical_workstream_key(None, session.source_kind, session.context_label or session.title)
        self._ws_labels[ws_id] = label
        excerpts = "\n".join(f"- Flagged: {ex}" for ex in session.flagged_excerpts[:4])
        md = (
            f"## Transcript {session.id} ({session.title})\n"
            f"- Speakers: {', '.join(session.speakers)}\n"
            f"- Preview: {session.preview_text[:280]}\n{excerpts}"
        )
        self._notes.append(
            _MarkdownNoteBlock(
                ts_ms=session.ended_at_ms,
                workstream_ids=[ws_id],
                apps={session.source_kind},
                markdown=md,
                tokens=set(tokenize(md)),
            )
        )

    def observe_attention(self, event: ReplayAttentionEvent) -> None:
        ws_id, label = canonical_workstream_key(None, event.source_label or "App", event.title)
        self._ws_labels[ws_id] = label
        md = (
            f"## Attention [{event.action}/{event.priority}] {event.source_label}: {event.title}\n"
            f"- Reason: {event.reason} — {event.preview[:180]}"
        )
        self._notes.append(
            _MarkdownNoteBlock(
                ts_ms=event.ts_ms,
                workstream_ids=[ws_id],
                apps={event.source_label},
                markdown=md,
                tokens=set(tokenize(md)),
            )
        )

    def rank_workstreams(self, now_ms: int, top_k: int = 10) -> list[RankedWorkstream]:
        scores: dict[str, float] = {}
        for note in self._notes:
            decay = _recency_decay(now_ms, note.ts_ms, 8.0)
            for wid in note.workstream_ids:
                scores[wid] = scores.get(wid, 0.0) + decay
        ranked = [
            RankedWorkstream(
                workstream_id=wid,
                label=self._ws_labels.get(wid, wid),
                score=sc,
                state="active",
            )
            for wid, sc in scores.items()
        ]
        ranked.sort(key=lambda r: (-r.score, r.workstream_id))
        return ranked[:top_k]

    def predict_next(
        self,
        current_workstream_id: str,
        current_app: str,
        recent_text: str,
        now_ms: int,
        top_k: int = 5,
    ) -> list[str]:
        # Notes have no explicit transition graph; infer co-occurrence in adjacent notes + recency.
        cooccur: Counter[str] = Counter()
        for prev_note, next_note in zip(self._notes, self._notes[1:]):
            if current_workstream_id in prev_note.workstream_ids:
                for wid in next_note.workstream_ids:
                    if wid != current_workstream_id:
                        cooccur[wid] += 1
        scores: dict[str, float] = {wid: float(c) * 1.5 for wid, c in cooccur.items()}
        for r in self.rank_workstreams(now_ms, top_k=top_k + 3):
            if r.workstream_id != current_workstream_id:
                scores[r.workstream_id] = scores.get(r.workstream_id, 0.0) + r.score
        return [wid for wid, _ in sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:top_k]]

    def contextualize(
        self,
        prompt: str,
        app_name: str | None,
        now_ms: int,
        top_k: int = 5,
    ) -> ContextRetrievalResult:
        q_tokens = set(tokenize(prompt))
        scored_notes: list[tuple[float, _MarkdownNoteBlock]] = []
        for note in self._notes:
            overlap = len(q_tokens & note.tokens)
            app_bonus = 0.8 if (app_name and app_name in note.apps) else 0.0
            recency = _recency_decay(now_ms, note.ts_ms, 6.0)
            scored_notes.append((overlap * 1.6 + app_bonus + recency * 1.4, note))
        scored_notes.sort(key=lambda pair: (-pair[0], -pair[1].ts_ms))

        # Expansive prose retrieval: pull top-8 matching notes into context window.
        selected_notes = [n for _, n in scored_notes[:8]]
        cands: list[str] = []
        for note in selected_notes:
            for wid in note.workstream_ids:
                if wid not in cands:
                    cands.append(wid)
        ctx_text = "\n\n".join(n.markdown for n in selected_notes)
        return ContextRetrievalResult(
            candidate_workstream_ids=cands[:top_k],
            context_text=ctx_text,
            context_tokens=estimate_tokens(ctx_text),
        )

    def memory_stats(self) -> MemoryStats:
        full_md = "\n\n".join(n.markdown for n in self._notes)
        return MemoryStats(
            memory_tokens=estimate_tokens(full_md),
            workstream_count=len(self._ws_labels),
            entity_count=0,
            rule_count=0,
            schema_valid=True,
        )


# ============================================================================
# B3: Compressive Strongly-Typed Symbolic World Model (SWM)
# ============================================================================


class PatchConsolidator(Protocol):
    """Pluggable operator interface so Stage 1 local/cloud LLMs can drive B3 via `SwmPatch`."""

    def consolidate_episode(
        self,
        state: SwmState,
        episode: ReplayEpisode,
        last_workstream_id: str | None,
    ) -> tuple[SwmPatch, str | None]: ...

    def consolidate_transcript(
        self,
        state: SwmState,
        session: ReplayTranscriptSession,
    ) -> SwmPatch: ...

    def consolidate_attention(
        self,
        state: SwmState,
        event: ReplayAttentionEvent,
    ) -> SwmPatch: ...


class DeterministicSwmConsolidator:
    """Zero-cost, domain-agnostic reference consolidator emitting verifiable `SwmPatch` diffs."""

    def __init__(self, compact_every: int = 12, *, extract_question_loops: bool = True) -> None:
        self._compact_every = compact_every
        self._extract_question_loops = extract_question_loops
        self._episodes_seen = 0

    def _extract_entities(
        self,
        text: str,
        project: str | None,
        url_path: str | None,
        ts_ms: int,
    ) -> tuple[list[UpsertEntityOp], list[str]]:
        ops: list[UpsertEntityOp] = []
        refs: list[str] = []

        if project and project.strip() and project.strip().lower() not in {"(none)", "none"}:
            pid = f"proj:{normalize_slug(project)}"
            ops.append(UpsertEntityOp(id=pid, kind="project", label=project.strip(), ts_ms=ts_ms))
            refs.append(pid)

        if url_path and url_path.strip():
            uid = f"url:{normalize_slug(url_path[:80])}"
            ops.append(
                UpsertEntityOp(id=uid, kind="document_url", label=url_path.strip()[:96], ts_ms=ts_ms)
            )
            refs.append(uid)

        for m in _ISSUE_PR_RE.finditer(text):
            num = m.group(1)
            iid = f"ref:issue-{num}"
            ops.append(UpsertEntityOp(id=iid, kind="issue_or_pr", label=f"#{num}", ts_ms=ts_ms))
            refs.append(iid)

        for m in _FILE_RE.finditer(text):
            fname = m.group(1)
            fid = f"file:{normalize_slug(fname)}"
            ops.append(UpsertEntityOp(id=fid, kind="file_artifact", label=fname, ts_ms=ts_ms))
            refs.append(fid)

        return ops, list(dict.fromkeys(refs))

    def consolidate_episode(
        self,
        state: SwmState,
        episode: ReplayEpisode,
        last_workstream_id: str | None,
    ) -> tuple[SwmPatch, str | None]:
        ops: list[SwmOp] = []
        cur_ws = last_workstream_id
        seen_in_ep: set[str] = set()
        transition_pairs: list[tuple[str, str, str, int]] = []

        for ev in episode.events:
            ws_id, label = event_workstream(episode, ev)
            seen_in_ep.add(ws_id)
            combined_text = f"{label} {ev.summary} {ev.url_path or ''}"
            ent_ops, ent_refs = self._extract_entities(
                combined_text, episode.workspace_project, ev.url_path, ev.ts_ms
            )
            ops.extend(ent_ops)

            tok_counter = Counter(tokenize(combined_text))
            is_dictation = ev.kind in {"dictation", "ask", "anchor_qa"}
            weight_mult = 2.5 if is_dictation else 0.7
            weighted_tokens = tuple(
                (tok, cnt * weight_mult) for tok, cnt in tok_counter.most_common(12)
            )

            # Infer workstream state from signal type (generalizable across any domain)
            inferred_state = "active"
            priority_signal = 4.0
            if ev.kind in {"flag", "friction"}:
                inferred_state = "blocked_on_me"
                priority_signal = 7.5
            elif is_dictation:
                priority_signal = 6.5
                if ev.summary.strip().endswith("?"):
                    inferred_state = "waiting_external"

            snippet = ev.summary.strip()[:140] if (is_dictation and ev.summary.strip()) else None
            ops.append(
                UpsertWorkstreamOp(
                    id=ws_id,
                    label=label,
                    project=episode.workspace_project,
                    state=inferred_state,
                    priority=priority_signal,
                    ts_ms=ev.ts_ms,
                    evidence_id=episode.id,
                    apps=(ev.app_name,),
                    entity_refs=tuple(ent_refs),
                    snippet=snippet,
                    tokens=weighted_tokens,
                    dictation_delta=1 if is_dictation else 0,
                    event_delta=1,
                )
            )

            # SoftwareMap binding: app + domain/path_prefix or context surface -> workstream
            surface = ev.url_path or ev.url_domain or ev.context_label or ev.app_name
            if surface:
                s_pattern = normalize_slug(surface[:64])
                map_key = f"{normalize_slug(ev.app_name)}::{s_pattern}"
                ops.append(
                    UpsertSoftwareMapOp(
                        key=map_key,
                        app_name=ev.app_name,
                        surface_pattern=s_pattern,
                        workstream_id=ws_id,
                        ts_ms=ev.ts_ms,
                    )
                )

            # OpenLoop extraction from unresolved questions, flags, or explicit follow-up cues
            low = ev.summary.lower()
            should_extract_loop = ev.kind == "flag" or (
                self._extract_question_loops
                and is_dictation
                and ("?" in ev.summary or "follow up" in low or "todo" in low or "fix " in low)
            )
            if should_extract_loop:
                loop_id = f"loop:{ws_id}:{normalize_slug(ev.summary[:36])}"
                ops.append(
                    UpsertOpenLoopOp(
                        id=loop_id,
                        workstream_id=ws_id,
                        summary=ev.summary.strip()[:160] or f"Flagged in {label}",
                        source=ev.kind,
                        ts_ms=ev.ts_ms,
                        evidence_id=episode.id,
                    )
                )

            if cur_ws is not None and cur_ws != ws_id:
                transition_pairs.append((cur_ws, ws_id, ev.app_name, ev.ts_ms))
            cur_ws = ws_id

        # Record transitions & promote repeated habits into typed `SwmRule`s
        for src, dst, app_name, ts_ms in transition_pairs:
            ops.append(
                RecordTransitionOp(
                    src_workstream_id=src,
                    dst_workstream_id=dst,
                    app_name=app_name,
                    ts_ms=ts_ms,
                    weight_delta=1.0,
                )
            )
            existing_edge = state.transitions.get((src, dst))
            next_count = (existing_edge.count if existing_edge else 0) + 1
            if next_count >= 2:
                # Total outgoing from src gives empirical transition probability.
                total_out = (
                    sum(
                        e.count
                        for (s, _), e in state.transitions.items()
                        if s == src
                    )
                    + 1
                )
                conf = min(0.95, next_count / max(1, total_out))
                ops.append(
                    UpsertRuleOp(
                        id=f"tr:{src}->{dst}",
                        kind="transition_habit",
                        condition=f"from:{src}",
                        target_workstream_id=dst,
                        confidence=conf,
                        support=next_count,
                        ts_ms=ts_ms,
                    )
                )

        self._episodes_seen += 1
        if self._episodes_seen % self._compact_every == 0:
            ops.append(CompactStateOp(now_ms=episode.ended_at_ms))

        return SwmPatch(ops=ops, source_id=episode.id, ts_ms=episode.ended_at_ms), cur_ws

    def consolidate_transcript(
        self,
        state: SwmState,
        session: ReplayTranscriptSession,
    ) -> SwmPatch:
        ops: list[SwmOp] = []
        ws_id, label = canonical_workstream_key(
            None, session.source_kind, session.context_label or session.title
        )
        speaker_refs: list[str] = []
        for sp in session.speakers[:6]:
            if sp.strip():
                sid = f"person:{normalize_slug(sp)}"
                ops.append(
                    UpsertEntityOp(
                        id=sid, kind="person", label=sp.strip(), ts_ms=session.ended_at_ms
                    )
                )
                speaker_refs.append(sid)

        tok_counts = Counter(tokenize(f"{session.title} {session.preview_text}"))
        ops.append(
            UpsertWorkstreamOp(
                id=ws_id,
                label=label,
                project=None,
                state="active",
                priority=5.5,
                ts_ms=session.ended_at_ms,
                evidence_id=session.id,
                apps=(session.source_kind,),
                entity_refs=tuple(speaker_refs),
                snippet=session.preview_text[:140] if session.preview_text else None,
                tokens=tuple((t, c * 1.5) for t, c in tok_counts.most_common(12)),
                dictation_delta=0,
                event_delta=1,
            )
        )
        for idx, excerpt in enumerate(session.flagged_excerpts[:3]):
            ops.append(
                UpsertOpenLoopOp(
                    id=f"loop:{ws_id}:tr-{session.id}-{idx}",
                    workstream_id=ws_id,
                    summary=excerpt[:160],
                    source="transcript_flag",
                    ts_ms=session.ended_at_ms,
                    evidence_id=session.id,
                )
            )
        return SwmPatch(ops=ops, source_id=session.id, ts_ms=session.ended_at_ms)

    def consolidate_attention(
        self,
        state: SwmState,
        event: ReplayAttentionEvent,
    ) -> SwmPatch:
        ops: list[SwmOp] = []
        ws_id, label = canonical_workstream_key(None, event.source_label or "App", event.title)
        loop_id = f"loop:att:{normalize_slug(event.dedupe_key or event.item_id)}"

        if event.action == "enqueued":
            is_blocked = event.priority == "blocked"
            ops.append(
                UpsertWorkstreamOp(
                    id=ws_id,
                    label=label,
                    project=None,
                    state="blocked_on_me" if is_blocked else "active",
                    priority=8.0 if is_blocked else 6.0,
                    ts_ms=event.ts_ms,
                    evidence_id=event.id,
                    apps=(event.source_label or "App",),
                    snippet=f"{event.reason}: {event.preview[:100]}",
                    tokens=tuple((t, 1.8) for t in tokenize(f"{event.title} {event.preview}")[:10]),
                    event_delta=1,
                    attention_blocked_delta=1 if is_blocked else 0,
                )
            )
            ops.append(
                UpsertOpenLoopOp(
                    id=loop_id,
                    workstream_id=ws_id,
                    summary=f"[{event.priority}] {event.reason}: {event.preview[:110]}",
                    source="attention_queue",
                    ts_ms=event.ts_ms,
                    evidence_id=event.id,
                )
            )
        elif event.action in {"auto_resolved", "dismissed", "expired", "pruned_working"}:
            ops.append(ResolveOpenLoopOp(id=loop_id, ts_ms=event.ts_ms))
            ops.append(
                TransitionWorkstreamOp(
                    workstream_id=ws_id,
                    new_state="active" if event.action == "pruned_working" else "waiting_external",
                    ts_ms=event.ts_ms,
                    priority_delta=-1.0,
                    evidence_id=event.id,
                )
            )
        elif event.action in {"jumped_auto_next", "jumped"}:
            ops.append(
                TransitionWorkstreamOp(
                    workstream_id=ws_id,
                    new_state="active",
                    ts_ms=event.ts_ms,
                    priority_delta=1.0,
                    evidence_id=event.id,
                )
            )
        return SwmPatch(ops=ops, source_id=event.id, ts_ms=event.ts_ms)


class TypedSwmBaseline:
    """B3/B4/B5: Compressive strongly-typed SWM agent driven by verifiable `SwmPatch` diffs."""

    name = "B3:TypedSWM"

    def __init__(
        self,
        consolidator: PatchConsolidator | None = None,
        *,
        name: str = "B3:TypedSWM",
        verify_patches: bool = False,
        llm_rerank_client: object | None = None,
        user_pins: list[str] | None = None,
    ) -> None:
        self.name = name
        self._consolidator = consolidator or DeterministicSwmConsolidator()
        self._verify_patches = verify_patches
        self._llm_rerank_client = llm_rerank_client
        self._user_pins = list(user_pins or [])
        self.patch_rejections = 0
        self.reset()

    def reset(self) -> None:
        self.state = SwmState()
        self._last_ws: str | None = None
        self.patch_rejections = 0
        # Bounded short-term working memory ring (last 12 episodes): [(ws_id, app_name, tokens)]
        self._working_ring: list[list[tuple[str, str, set[str]]]] = []
        self._max_working_ring = 12
        reset_buf = getattr(self._consolidator, "reset_buffer", None)
        if callable(reset_buf):
            reset_buf()
        if self._user_pins:
            from .llm_consolidator import build_user_pin_patch

            self._commit_patch(build_user_pin_patch(self._user_pins, ts_ms=1))

    def _commit_patch(self, patch: SwmPatch) -> None:
        if not patch.ops:
            return
        if self._verify_patches:
            new_state, errs = verify_and_apply_patch(self.state, patch)
            self.state = new_state
            if errs:
                self.patch_rejections += len(errs)
        else:
            apply_patch(self.state, patch)

    def run_macro_rollup(self, ts_ms: int) -> None:
        rollup_fn = getattr(self._consolidator, "macro_rollup", None)
        if callable(rollup_fn):
            patch = rollup_fn(self.state, ts_ms)
            if patch.ops:
                self._commit_patch(patch)
                self.state.rollup_count += 1

    def observe_episode(self, episode: ReplayEpisode) -> None:
        patch, next_ws = self._consolidator.consolidate_episode(
            self.state, episode, self._last_ws
        )
        self._commit_patch(patch)
        self._last_ws = self.state.resolve_workstream_id(next_ws) if next_ws else None

        # Record compact short-term working-memory slice (bounded to last 12 episodes)
        ep_slice: list[tuple[str, str, set[str]]] = []
        for ev in episode.events:
            wid, label = event_workstream(episode, ev)
            resolved = self.state.resolve_workstream_id(wid)
            toks = set(tokenize(f"{episode.title} {label} {ev.summary}"))
            ep_slice.append((resolved, ev.app_name, toks))
        self._working_ring.append(ep_slice)
        if len(self._working_ring) > self._max_working_ring:
            self._working_ring = self._working_ring[-self._max_working_ring :]

        trigger_fn = getattr(self._consolidator, "should_trigger_rollup", None)
        if callable(trigger_fn) and trigger_fn():
            self.run_macro_rollup(episode.ended_at_ms)

    def observe_transcript(self, session: ReplayTranscriptSession) -> None:
        patch = self._consolidator.consolidate_transcript(self.state, session)
        self._commit_patch(patch)

    def observe_attention(self, event: ReplayAttentionEvent) -> None:
        patch = self._consolidator.consolidate_attention(self.state, event)
        self._commit_patch(patch)

    def _open_loop_counts(self) -> Counter[str]:
        counts: Counter[str] = Counter()
        for lp in self.state.open_loops.values():
            if lp.state == "open":
                counts[lp.workstream_id] += 1
        return counts

    def _idf_table(self) -> dict[str, float]:
        doc_freq: Counter[str] = Counter()
        n_docs = max(1, len(self.state.workstreams))
        for ws in self.state.workstreams.values():
            ws_vocab = set(ws.token_counts.keys())
            if ws.goal or ws.concepts:
                ws_vocab.update(tokenize(f"{ws.goal} {' '.join(ws.concepts)}"))
            for tok in ws_vocab:
                doc_freq[tok] += 1
        return {tok: math.log((n_docs + 1.0) / (df + 1.0)) + 1.0 for tok, df in doc_freq.items()}

    def rank_workstreams(self, now_ms: int, top_k: int = 10) -> list[RankedWorkstream]:
        open_loops = self._open_loop_counts()
        state_mult = {
            "blocked_on_me": 1.35,
            "active": 1.15,
            "waiting_external": 1.0,
            "blocked_on_other": 0.85,
            "done": 0.45,
        }
        ranked: list[RankedWorkstream] = []
        for ws in self.state.workstreams.values():
            # Multi-scale temporal prior: immediate session momentum + multi-hour + multi-day habit.
            immediate = _recency_decay(now_ms, ws.last_seen_ms, 0.35)
            short_recency = _recency_decay(now_ms, ws.last_seen_ms, 2.5)
            medium_recency = _recency_decay(now_ms, ws.last_seen_ms, 18.0)
            temporal = 0.25 * immediate + 0.45 * short_recency + 0.30 * medium_recency

            interaction = math.log1p(ws.dictation_count * 2.5 + ws.event_count * 0.35)
            loop_boost = 1.0 + min(0.5, 0.15 * open_loops.get(ws.id, 0))
            st_boost = state_mult.get(ws.state, 1.0)
            prio_boost = 0.85 + 0.03 * ws.priority
            score = temporal * (0.6 + interaction) * loop_boost * st_boost * prio_boost

            rationale = (
                f"state={ws.state}, loops={open_loops.get(ws.id, 0)}, "
                f"dict={ws.dictation_count}"
            )
            ranked.append(
                RankedWorkstream(
                    workstream_id=ws.id,
                    label=ws.label,
                    score=score,
                    state=ws.state,
                    rationale=rationale,
                )
            )
        ranked.sort(key=lambda r: (-r.score, r.workstream_id))
        return ranked[:top_k]

    def predict_next(
        self,
        current_workstream_id: str,
        current_app: str,
        recent_text: str,
        now_ms: int,
        top_k: int = 5,
    ) -> list[str]:
        cur_id = self.state.resolve_workstream_id(current_workstream_id)
        scores: dict[str, float] = {}
        cur_ws = self.state.workstreams.get(cur_id)
        cur_project = cur_ws.project if cur_ws else None
        cur_proj_id = cur_ws.project_id if cur_ws else None
        cur_theme_id = cur_ws.theme_id if cur_ws else None
        recent_tokens = set(tokenize(recent_text))

        # 1. Decayed + app-conditioned transition graph
        for (src, dst), edge in self.state.transitions.items():
            if src != cur_id or dst == cur_id:
                continue
            edge_recency = 0.5 + 0.5 * _recency_decay(now_ms, edge.last_seen_ms, 12.0)
            app_match = 1.0 + 0.35 * math.log1p(edge.app_counts.get(current_app, 0))
            scores[dst] = scores.get(dst, 0.0) + math.log1p(edge.weight) * 3.0 * edge_recency * app_match

        # 2. Learned transition_habit rules
        cond_key = f"from:{cur_id}"
        for rule in self.state.rules.values():
            if (
                rule.kind == "transition_habit"
                and rule.condition == cond_key
                and rule.target_workstream_id != cur_id
            ):
                scores[rule.target_workstream_id] = (
                    scores.get(rule.target_workstream_id, 0.0)
                    + rule.confidence * math.log1p(rule.support) * 2.2
                )

        # 3. Structural prior: active ranking + same-project sibling affinity + recent text cue
        for r in self.rank_workstreams(now_ms, top_k=max(12, top_k * 2)):
            if r.workstream_id == cur_id:
                continue
            ws = self.state.workstreams.get(r.workstream_id)
            bonus = r.score * 0.9
            if ws is not None:
                if cur_theme_id and ws.theme_id == cur_theme_id:
                    bonus += 0.85
                elif (cur_proj_id and ws.project_id == cur_proj_id) or (
                    cur_project and ws.project == cur_project
                ):
                    bonus += 0.65
                if ws.state == "blocked_on_me":
                    bonus += 0.55
                if recent_tokens:
                    ws_sem = set(ws.token_counts.keys()) | set(tokenize(" ".join(ws.concepts)))
                    tok_hit = len(recent_tokens & ws_sem)
                    bonus += min(1.5, tok_hit * 0.35)
            scores[r.workstream_id] = scores.get(r.workstream_id, 0.0) + bonus

        ordered = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
        return [wid for wid, _ in ordered[:top_k]]

    def contextualize(
        self,
        prompt: str,
        app_name: str | None,
        now_ms: int,
        top_k: int = 5,
    ) -> ContextRetrievalResult:
        q_tokens = tokenize(prompt)
        q_set = set(q_tokens)
        q_low = prompt.lower()
        idf = self._idf_table()
        open_loops = self._open_loop_counts()

        # Check explicit entity hits (PR/issue numbers, filenames)
        mentioned_ent_ids: set[str] = set()
        for m in _ISSUE_PR_RE.finditer(prompt):
            mentioned_ent_ids.add(f"ref:issue-{m.group(1)}")
        for m in _FILE_RE.finditer(prompt):
            mentioned_ent_ids.add(f"file:{normalize_slug(m.group(1))}")

        # Normalized SoftwareMap app affinity (share of app hits rather than raw volume!)
        app_hits: Counter[str] = Counter()
        if app_name:
            for entry in self.state.software_map.values():
                if entry.app_name == app_name:
                    app_hits[entry.workstream_id] += entry.hits
        total_app_hits = sum(app_hits.values()) or 1

        # Short-term working-memory signal (last 12 episodes: verbatim lexical overlap + episode-order recency)
        wm_scores: dict[str, float] = {}
        for ep_age, ep_slice in enumerate(reversed(self._working_ring)):
            ep_recency = 1.6 / (1.0 + ep_age * 0.22)
            for wid, ev_app, ev_toks in ep_slice:
                overlap = len(q_set & ev_toks)
                app_m = 0.65 if (app_name and ev_app == app_name) else 0.0
                sc = overlap * 1.35 + app_m + ep_recency
                if sc > wm_scores.get(wid, 0.0):
                    wm_scores[wid] = sc

        scored: list[tuple[float, str]] = []
        candidate_wids = set(self.state.workstreams.keys()) | set(wm_scores.keys())
        for wid in candidate_wids:
            ws = self.state.workstreams.get(wid)
            wm_s = wm_scores.get(wid, 0.0)
            if ws is None:
                scored.append((wm_s, wid))
                continue

            # 1. Discriminative lexical relevance (token_counts + LLM goal/concepts!)
            lex_score = 0.0
            for tok in q_set:
                tf = ws.token_counts.get(tok, 0.0)
                if tf > 0.0:
                    lex_score += math.log1p(tf) * idf.get(tok, 1.0)

            # 2. Semantic concept, goal, and hierarchical Project/Theme relevance
            sem_score = 0.0
            if ws.concepts:
                concept_hits = sum(1 for c in ws.concepts if c in q_low)
                concept_toks = set(tokenize(" ".join(ws.concepts)))
                concept_tok_hits = sum(idf.get(t, 1.0) for t in (q_set & concept_toks))
                sem_score += concept_hits * 2.2 + concept_tok_hits * 1.1
            if ws.goal:
                goal_toks = set(tokenize(ws.goal))
                sem_score += sum(idf.get(t, 1.0) for t in (q_set & goal_toks)) * 0.9
            if ws.theme_id and ws.theme_id in self.state.themes:
                th = self.state.themes[ws.theme_id]
                th_toks = set(tokenize(f"{th.name} {th.summary} {' '.join(th.concepts)}"))
                sem_score += len(q_set & th_toks) * 0.65
            if ws.project_id and ws.project_id in self.state.projects:
                pr = self.state.projects[ws.project_id]
                pr_name_low = pr.canonical_name.lower()
                if len(pr_name_low) >= 3 and pr_name_low in q_low:
                    sem_score += 1.6
                else:
                    pr_toks = set(tokenize(f"{pr.canonical_name} {pr.mission}"))
                    sem_score += len(q_set & pr_toks) * 0.35

            # 3. Entity grounding bonus
            ent_hits = len(mentioned_ent_ids & set(ws.entity_refs))
            ent_score = ent_hits * 3.5

            # 4. Bounded app filter + normalized share (never overwhelms recency on multi-thread apps)
            app_score = 0.0
            if app_name and app_name in ws.apps:
                app_score += 0.85
            if app_hits.get(wid, 0) > 0:
                app_score += 0.55 * (app_hits[wid] / total_app_hits)

            # 5. Dictated-surface prior (workstreams you actually dictate into vs passive tabs)
            dict_prior = 0.65 if ws.dictation_count > 0 else 0.0

            # 6. Multi-scale recency (30 min + 3h + 18h)
            recency = (
                0.40 * _recency_decay(now_ms, ws.last_seen_ms, 0.5)
                + 0.40 * _recency_decay(now_ms, ws.last_seen_ms, 3.0)
                + 0.20 * _recency_decay(now_ms, ws.last_seen_ms, 18.0)
            )

            state_bonus = 0.35 if ws.state == "blocked_on_me" else (0.15 if ws.state == "active" else 0.0)
            loop_bonus = min(0.35, 0.10 * open_loops.get(wid, 0))

            total = (
                wm_s * 1.15
                + lex_score * 1.10
                + sem_score * 1.25
                + ent_score
                + app_score
                + dict_prior
                + recency * 2.0
                + state_bonus
                + loop_bonus
            )
            scored.append((total, wid))

        scored.sort(key=lambda pair: (-pair[0], pair[1]))
        top_ids = [wid for _, wid in scored[: max(top_k, 6)]]

        # Optional Stage 1 small-LLM semantic rerank over compact typed SWM cards (~220 tokens!)
        if self._llm_rerank_client is not None and len(top_ids) >= 2:
            from .llm_consolidator import rerank_with_llm_cards

            cards = []
            for wid in top_ids[:6]:
                ws = self.state.workstreams[wid]
                age_min = max(0, int((now_ms - ws.last_seen_ms) / 60_000))
                loops = [
                    lp.summary[:80]
                    for lp in self.state.open_loops.values()
                    if lp.workstream_id == wid and lp.state == "open"
                ][:2]
                cards.append(
                    {
                        "id": wid,
                        "label": ws.label[:70],
                        "state": ws.state,
                        "ageMins": age_min,
                        "goal": ws.goal[:140],
                        "concepts": ws.concepts[:10],
                        "openLoops": loops,
                        "last": ws.summary_snippets[-1][:90] if ws.summary_snippets else "",
                    }
                )
            reranked = rerank_with_llm_cards(self._llm_rerank_client, prompt, app_name, cards)
            top_ids = reranked + [wid for wid in top_ids if wid not in reranked]

        top_ids = top_ids[:top_k]

        # Render compact typed SWM state card (not raw prose!) for downstream LLM injection.
        card_lines: list[str] = []
        for wid in top_ids[:3]:
            ws = self.state.workstreams.get(wid)
            if ws is None:
                card_lines.append(f"[recent] {wid}")
                continue
            loops = [
                lp.summary[:80]
                for lp in self.state.open_loops.values()
                if lp.workstream_id == wid and lp.state == "open"
            ][:2]
            ent_labels = [
                self.state.entities[eid].label
                for eid in ws.entity_refs[:3]
                if eid in self.state.entities
            ]
            line = f"[{ws.state}] {ws.label}"
            if ws.goal:
                line += f" | goal={ws.goal[:110]}"
            if ws.concepts:
                line += f" | concepts={','.join(ws.concepts[:6])}"
            if ent_labels:
                line += f" | entities={','.join(ent_labels)}"
            if loops:
                line += f" | open_loops={'; '.join(loops)}"
            elif ws.summary_snippets and not ws.goal:
                line += f" | last={ws.summary_snippets[-1][:90]}"
            card_lines.append(line)

        ctx_text = "\n".join(card_lines)
        return ContextRetrievalResult(
            candidate_workstream_ids=top_ids,
            context_text=ctx_text,
            context_tokens=estimate_tokens(ctx_text),
        )

    def memory_stats(self) -> MemoryStats:
        errors = validate_swm_state(self.state)
        compact_json = serialize_swm_state_compact(self.state)
        # Honestly count the bounded 12-episode short-term working memory ring too!
        wm_tokens = sum(
            estimate_tokens(" ".join(sorted(toks)[:12]))
            for ep_slice in self._working_ring
            for _, _, toks in ep_slice[:4]
        )
        return MemoryStats(
            memory_tokens=estimate_tokens(compact_json) + wm_tokens,
            workstream_count=len(self.state.workstreams),
            entity_count=len(self.state.entities),
            rule_count=len(self.state.rules),
            schema_valid=len(errors) == 0,
            schema_errors=errors,
        )


def build_agent(
    agent_key: str,
    *,
    llm_provider: str = "openai",
    llm_model: str = "gpt-4.1-mini",
    llm_base_url: str | None = None,
    user_pins: list[str] | None = None,
):
    key = agent_key.strip().lower()
    if key in {"b0", "recency", "recencyfreq"}:
        return RecencyFrequencyBaseline()
    if key in {"b1", "bugle", "current"}:
        return CurrentBugleRetrieverBaseline()
    if key in {"b2", "notes", "markdown"}:
        return ExpansiveNotesBaseline()
    if key in {"b3", "swm", "typed"}:
        return TypedSwmBaseline(user_pins=user_pins)
    if key in {"b4", "llm-swm", "llmswm"}:
        from .llm_consolidator import CachedLlmClient, LlmPatchConsolidator

        client = CachedLlmClient(
            provider=llm_provider, model=llm_model, base_url=llm_base_url
        )
        return TypedSwmBaseline(
            consolidator=LlmPatchConsolidator(client),
            name=f"B4:LlmSWM({llm_model})",
            verify_patches=True,
            user_pins=user_pins,
        )
    if key in {"b5", "llm-swm-judge", "llmswm-full"}:
        from .llm_consolidator import CachedLlmClient, LlmPatchConsolidator

        client = CachedLlmClient(
            provider=llm_provider, model=llm_model, base_url=llm_base_url
        )
        return TypedSwmBaseline(
            consolidator=LlmPatchConsolidator(client),
            name=f"B5:LlmSWM+Rerank({llm_model})",
            verify_patches=True,
            llm_rerank_client=client,
            user_pins=user_pins,
        )
    raise ValueError(
        f"Unknown agent key {agent_key!r}; expected one of: b0, b1, b2, b3, b4, b5"
    )
