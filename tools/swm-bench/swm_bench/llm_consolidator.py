"""Cached, verifiable LLM `PatchConsolidator` for Stage 1 Symbolic World Models.

Uses pure Python stdlib (`urllib.request`) with content-addressed disk caching so
re-running benchmarks is deterministic and zero-cost once cached. Supports OpenAI,
Anthropic, and OpenAI-compatible local servers (Ollama, llama.cpp, vLLM).
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import time
from typing import Any, Callable
import urllib.error
import urllib.request

from .baselines import DeterministicSwmConsolidator, tokenize
from .export_replay import default_replay_dir
from .schema import (
    ReplayAttentionEvent,
    ReplayEpisode,
    ReplayTranscriptSession,
    normalize_slug,
)
from .swm_types import (
    ENTITY_KINDS,
    PROJECT_STATUSES,
    WORKSTREAM_STATES,
    MergeWorkstreamOp,
    RecordUserAssertionOp,
    ReplaceUnpinnedThemesOp,
    ResolveOpenLoopOp,
    SwmOp,
    SwmPatch,
    SwmState,
    UpsertEntityOp,
    UpsertOpenLoopOp,
    UpsertProjectOp,
    UpsertThemeOp,
    UpsertWorkstreamOp,
)
from .tasks import event_workstream

PROMPT_VERSION = "swm-patch-v1"

_SYSTEM_PROMPT = """You are a domain-agnostic Symbolic World Model (SWM) consolidator.
Your job is to compress newly observed user desktop activity (dictations, flags, app switches,
URL paths, transcripts) into a compact, strongly-typed JSON state diff.

Principles:
1. COMPRESSIVE, NOT EXPANSIVE: Update `goal` (1 crisp sentence <=160 chars) and `concepts`
   (up to 14 concise lowercase keywords/bigrams capturing the actual technical/domain topics,
   tools, metrics, bugs, or themes discussed) IN PLACE rather than appending prose.
2. DOMAIN-AGNOSTIC: Never assume any specific job or domain; ground every field strictly in
   the observed evidence.
3. CONSERVATIVE MERGING: Only emit `merges` when `source_id` is clearly a transient duplicate
   tab/sub-window (e.g. unread badge `(1) X`, error tab, or helper preview) of `target_id`.
   NEVER merge two distinct active conversation/coding workstreams.
4. VALID IDS ONLY: Only reference workstream IDs present in `existing_workstreams` or
   `episode_workstream_ids`.

Return ONLY valid compact JSON matching this schema (at most 3 workstreams and 2 open_loops):
{
  "workstreams": [
    {
      "id": "existing_or_episode_workstream_id",
      "goal": "1-sentence active objective",
      "state": "active|blocked_on_me|blocked_on_other|waiting_external|done",
      "priority": 1.0,
      "concepts": ["concept-1", "concept-2"]
    }
  ],
  "entities": [
    {"id": "ent-slug", "kind": "project|repo_branch|document_url|person|issue_or_pr|file_artifact|tool_surface", "label": "Display Name"}
  ],
  "open_loops": [
    {"action": "open|resolve", "workstream_id": "ws_id", "id": "short-slug", "summary": "concise unresolved follow-up"}
  ],
  "merges": [
    {"source_id": "transient_ws_id", "target_id": "canonical_ws_id"}
  ]
}"""

_RERANK_SYSTEM_PROMPT = """You disambiguate which active workstream a short/anaphoric user utterance belongs to.
Given the user's utterance, active app, and a numbered list of compact Symbolic World Model
workstream cards (with state, goal, concepts, and open loops), rank the top workstream IDs
from most likely to least likely.
Return ONLY valid JSON: {"ranked_ids": ["ws_id_1", "ws_id_2", "ws_id_3"]}."""

_ROLLUP_SYSTEM_PROMPT = """You are a domain-agnostic Macro-Synthesis ("Sleep Rollup") compiler for a Symbolic World Model.
Given a set of low-level active workstreams (branches, threads, PRs, chats, docs), compress them
into a clean 2-level executive hierarchy:

  Level 1: Projects / Initiatives (typically 2 to 5 active projects)
    - Infer the real product/app/initiative `canonical_name` and 1-sentence `mission` STRICTLY from
      the observed evidence (goals, concepts, snippets, titles).
    - NEVER invent a project mission from outside world knowledge! If a workstream is just a
      generic host tool/app (like a browser, terminal, IDE wrapper, or chat client) with no
      substantive project goal of its own, do NOT promote it to a standalone Project.
    - IMPORTANT: A repo folder slug on disk (e.g. an older workspace name) may differ from the
      product's real current name mentioned in dictations/goals/titles. Use the real current name
      as `canonical_name` and list the raw workspace folder slug(s) in `workspace_aliases`!
    - STRICT RULE: Any existing project marked `pinnedByUser: true` MUST keep its exact
      `canonical_name` and `mission` (you may add aliases or evidence workstreams to it).

  Level 2: Themes / Pillars (typically 2 to 4 DISTINCT, non-overlapping themes per Project)
    - Reuse/refine existing theme IDs from `existingThemes` whenever a pillar still applies,
      rather than inventing near-duplicate names for the same pillar!
    - Cluster related Level 3 workstreams into mutually distinct thematic pillars (e.g. grouping
      multiple bug fixes, PRs, or feature threads that serve the same subsystem or goal).
    - Give each theme a concise human-readable `name`, 1-sentence `summary`, `status`, `priority`
      (1..10), `concepts` (up to 6), and `ws_indices` referencing the integer `idx` values from `workstreams`.
    - Be concise! At most 5 projects total and at most 4 themes per project.

Return ONLY valid compact JSON matching this schema:
{
  "projects": [
    {
      "id": "proj:short-slug",
      "canonical_name": "Human Product or Initiative Name",
      "mission": "1-sentence high-level description of what this project builds or accomplishes",
      "status": "active|paused|done",
      "priority": 8.0,
      "workspace_aliases": ["raw-folder-slug"],
      "ws_indices": [0, 1, 2]
    }
  ],
  "themes": [
    {
      "id": "theme:short-slug",
      "project_id": "proj:short-slug",
      "name": "Coherent Pillar Name",
      "summary": "1-sentence synthesis of what is happening across these threads",
      "status": "active|blocked_on_me|blocked_on_other|waiting_external|done",
      "priority": 7.5,
      "ws_indices": [0, 2],
      "concepts": ["concept-1", "concept-2"]
    }
  ]
}"""


@dataclass
class LlmTelemetry:
    calls: int = 0
    cache_hits: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_latency_ms: float = 0.0
    parse_errors: int = 0
    schema_rejections: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "calls": self.calls,
            "cacheHits": self.cache_hits,
            "promptTokens": self.prompt_tokens,
            "completionTokens": self.completion_tokens,
            "totalLatencyMs": round(self.total_latency_ms, 1),
            "parseErrors": self.parse_errors,
            "schemaRejections": self.schema_rejections,
        }


def _extract_json_object(raw: str) -> dict[str, Any]:
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        parsed = json.loads(text[start : end + 1])
        if isinstance(parsed, dict):
            return parsed
    raise ValueError(f"Could not parse JSON object from LLM output: {text[:160]!r}")


class CachedLlmClient:
    """Pure-stdlib HTTP LLM client with deterministic SHA-256 disk caching."""

    def __init__(
        self,
        provider: str = "openai",
        model: str = "gpt-4.1-mini",
        base_url: str | None = None,
        cache_dir: Path | None = None,
        timeout_secs: float = 30.0,
        transport: Callable[[str, str, int], tuple[str, int, int]] | None = None,
    ) -> None:
        self.provider = provider.strip().lower()
        self.model = model
        self.base_url = base_url
        self.timeout_secs = timeout_secs
        self._transport = transport
        self.cache_dir = (
            cache_dir
            if cache_dir is not None
            else default_replay_dir() / "llm-cache" / normalize_slug(f"{self.provider}-{self.model}")
        )
        self.telemetry = LlmTelemetry()

    def _cache_key(self, system_prompt: str, user_prompt: str, max_tokens: int) -> str:
        blob = json.dumps(
            {
                "v": PROMPT_VERSION,
                "provider": self.provider,
                "model": self.model,
                "system": system_prompt,
                "user": user_prompt,
                "maxTokens": max_tokens,
            },
            sort_keys=True,
            ensure_ascii=False,
        )
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def _call_http(self, system_prompt: str, user_prompt: str, max_tokens: int) -> tuple[str, int, int]:
        if self._transport is not None:
            return self._transport(system_prompt, user_prompt, max_tokens)

        if self.provider in {"openai", "openai-compat"}:
            url = (
                self.base_url.rstrip("/") + "/chat/completions"
                if self.base_url
                else "https://api.openai.com/v1/chat/completions"
            )
            api_key = os.environ.get("OPENAI_API_KEY", "")
            headers = {"Content-Type": "application/json"}
            if api_key:
                headers["Authorization"] = f"Bearer {api_key}"
            body: dict[str, Any] = {
                "model": self.model,
                "temperature": 0.0,
                "max_tokens": max_tokens,
                "response_format": {"type": "json_object"},
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            }
            req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), headers=headers)
            with urllib.request.urlopen(req, timeout=self.timeout_secs) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            content = str(data["choices"][0]["message"]["content"])
            usage = data.get("usage") or {}
            return (
                content,
                int(usage.get("prompt_tokens", 0)),
                int(usage.get("completion_tokens", 0)),
            )

        if self.provider == "anthropic":
            url = (
                self.base_url.rstrip("/") + "/v1/messages"
                if self.base_url
                else "https://api.anthropic.com/v1/messages"
            )
            api_key = os.environ.get("ANTHROPIC_API_KEY", "")
            headers = {
                "Content-Type": "application/json",
                "x-api-key": api_key,
                "anthropic-version": "2023-06-01",
            }
            body = {
                "model": self.model,
                "temperature": 0.0,
                "max_tokens": max_tokens,
                "system": system_prompt,
                "messages": [{"role": "user", "content": user_prompt}],
            }
            req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), headers=headers)
            with urllib.request.urlopen(req, timeout=self.timeout_secs) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            blocks = data.get("content") or []
            content = "".join(str(b.get("text", "")) for b in blocks if isinstance(b, dict))
            usage = data.get("usage") or {}
            return (
                content,
                int(usage.get("input_tokens", 0)),
                int(usage.get("output_tokens", 0)),
            )

        raise ValueError(f"Unsupported LLM provider {self.provider!r}")

    def complete_json(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int = 420,
    ) -> dict[str, Any] | None:
        key = self._cache_key(system_prompt, user_prompt, max_tokens)
        cache_path = self.cache_dir / f"{key}.json"
        if cache_path.exists():
            try:
                cached = json.loads(cache_path.read_text(encoding="utf-8"))
                self.telemetry.cache_hits += 1
                self.telemetry.prompt_tokens += int(cached.get("promptTokens", 0))
                self.telemetry.completion_tokens += int(cached.get("completionTokens", 0))
                parsed = cached.get("parsed")
                return parsed if isinstance(parsed, dict) else None
            except (json.JSONDecodeError, OSError):
                pass

        t0 = time.perf_counter()
        try:
            raw_text, p_toks, c_toks = self._call_http(system_prompt, user_prompt, max_tokens)
        except (urllib.error.URLError, TimeoutError, OSError, KeyError, ValueError):
            self.telemetry.parse_errors += 1
            return None
        latency_ms = (time.perf_counter() - t0) * 1000.0
        self.telemetry.calls += 1
        self.telemetry.prompt_tokens += p_toks
        self.telemetry.completion_tokens += c_toks
        self.telemetry.total_latency_ms += latency_ms

        try:
            parsed = _extract_json_object(raw_text)
        except (json.JSONDecodeError, ValueError):
            self.telemetry.parse_errors += 1
            return None

        try:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(
                json.dumps(
                    {
                        "promptTokens": p_toks,
                        "completionTokens": c_toks,
                        "parsed": parsed,
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
        except OSError:
            pass
        return parsed


def _compact_state_for_prompt(state: SwmState, focus_ids: set[str], limit: int = 8) -> list[dict[str, Any]]:
    """Selects a compact slice of active + episode-relevant workstreams for LLM consolidation."""
    ranked = sorted(
        state.workstreams.values(),
        key=lambda w: (1 if w.id in focus_ids else 0, w.last_seen_ms, w.dictation_count),
        reverse=True,
    )[:limit]
    out: list[dict[str, Any]] = []
    for ws in ranked:
        loops = [
            {"id": lp.id, "summary": lp.summary[:80]}
            for lp in state.open_loops.values()
            if lp.workstream_id == ws.id and lp.state == "open"
        ][:2]
        out.append(
            {
                "id": ws.id,
                "label": ws.label[:70],
                "state": ws.state,
                "priority": round(ws.priority, 1),
                "goal": ws.goal[:140],
                "concepts": ws.concepts[:10],
                "openLoops": loops,
            }
        )
    return out


def parse_llm_patch_ops(
    payload: dict[str, Any],
    allowed_ws_ids: set[str],
    ws_labels: dict[str, str],
    ws_projects: dict[str, str | None],
    evidence_id: str,
    ts_ms: int,
    state: SwmState,
) -> tuple[list[SwmOp], int]:
    """Translates raw LLM JSON output into strictly-typed `SwmOp`s, counting rejected items."""
    ops: list[SwmOp] = []
    rejected = 0

    raw_entities = payload.get("entities")
    if isinstance(raw_entities, list):
        for item in raw_entities[:8]:
            if not isinstance(item, dict):
                rejected += 1
                continue
            eid = str(item.get("id") or "").strip()
            kind = str(item.get("kind") or "").strip()
            label = str(item.get("label") or "").strip()
            if not eid or not label or kind not in ENTITY_KINDS:
                rejected += 1
                continue
            ops.append(
                UpsertEntityOp(
                    id=f"llm:{normalize_slug(eid)[:48]}",
                    kind=kind,
                    label=label[:80],
                    ts_ms=ts_ms,
                )
            )

    raw_ws = payload.get("workstreams")
    if isinstance(raw_ws, list):
        for item in raw_ws[:6]:
            if not isinstance(item, dict):
                rejected += 1
                continue
            wid = state.resolve_workstream_id(str(item.get("id") or "").strip())
            if wid not in allowed_ws_ids and wid not in state.workstreams:
                rejected += 1
                continue
            st_val = str(item.get("state") or "active").strip()
            if st_val not in WORKSTREAM_STATES:
                rejected += 1
                st_val = "active"
            try:
                prio = float(item.get("priority", 5.0))
            except (TypeError, ValueError):
                prio = 5.0
            goal = str(item.get("goal") or "").strip()[: state.max_goal_chars]
            raw_concepts = item.get("concepts")
            concepts: list[str] = []
            if isinstance(raw_concepts, list):
                for c in raw_concepts[: state.max_concepts_per_ws]:
                    cs = str(c).strip().lower()[:40]
                    if cs and len(cs) >= 2:
                        concepts.append(cs)
            # Feed LLM-extracted concepts & goal terms into weighted tokens too!
            sem_tokens = [(t, 3.0) for t in tokenize(f"{goal} {' '.join(concepts)}")]
            existing_ws = state.workstreams.get(wid)
            ops.append(
                UpsertWorkstreamOp(
                    id=wid,
                    label=ws_labels.get(wid) or (existing_ws.label if existing_ws else wid),
                    project=ws_projects.get(wid) or (existing_ws.project if existing_ws else None),
                    state=st_val,
                    priority=max(0.0, min(10.0, prio)),
                    ts_ms=ts_ms,
                    evidence_id=evidence_id,
                    goal=goal or None,
                    concepts=tuple(dict.fromkeys(concepts)),
                    replace_concepts=len(concepts) >= 3,
                    tokens=tuple(sem_tokens[:16]),
                    dictation_delta=0,
                    event_delta=0,
                )
            )

    raw_loops = payload.get("open_loops")
    if isinstance(raw_loops, list):
        for item in raw_loops[:6]:
            if not isinstance(item, dict):
                rejected += 1
                continue
            action = str(item.get("action") or "open").strip().lower()
            lid = str(item.get("id") or "").strip()
            wid = state.resolve_workstream_id(str(item.get("workstream_id") or "").strip())
            if action == "resolve":
                if lid and lid in state.open_loops:
                    ops.append(ResolveOpenLoopOp(id=lid, ts_ms=ts_ms))
                elif lid and f"llm-loop:{normalize_slug(lid)}" in state.open_loops:
                    ops.append(
                        ResolveOpenLoopOp(id=f"llm-loop:{normalize_slug(lid)}", ts_ms=ts_ms)
                    )
                else:
                    rejected += 1
            elif action == "open":
                summary = str(item.get("summary") or "").strip()[:160]
                if not summary or (wid not in allowed_ws_ids and wid not in state.workstreams):
                    rejected += 1
                    continue
                norm_id = f"llm-loop:{normalize_slug(lid or summary[:36])}"
                ops.append(
                    UpsertOpenLoopOp(
                        id=norm_id,
                        workstream_id=wid,
                        summary=summary,
                        source="llm_swm",
                        ts_ms=ts_ms,
                        evidence_id=evidence_id,
                    )
                )
            else:
                rejected += 1

    raw_merges = payload.get("merges")
    if isinstance(raw_merges, list):
        for item in raw_merges[:3]:
            if not isinstance(item, dict):
                rejected += 1
                continue
            src = state.resolve_workstream_id(str(item.get("source_id") or "").strip())
            dst = state.resolve_workstream_id(str(item.get("target_id") or "").strip())
            # Guard: only merge transient/low-dictation helper surfaces; never erase a dictated workstream!
            src_ws = state.workstreams.get(src)
            if (
                src != dst
                and src in state.workstreams
                and dst in state.workstreams
                and src_ws is not None
                and src_ws.dictation_count == 0
            ):
                ops.append(MergeWorkstreamOp(source_workstream_id=src, target_workstream_id=dst, ts_ms=ts_ms))
            else:
                rejected += 1

    return ops, rejected


def parse_macro_rollup_ops(
    payload: dict[str, Any],
    state: SwmState,
    ts_ms: int,
    ws_index_map: dict[int, str] | None = None,
) -> tuple[list[SwmOp], int]:
    """Translates Macro-Rollup JSON into strictly-typed Level 1 Project & Level 2 Theme ops."""
    ops: list[SwmOp] = []
    rejected = 0
    valid_ws = set(state.workstreams.keys())
    known_proj_ids = set(state.projects.keys())
    idx_map = ws_index_map or {}

    def _resolve_ws_refs(raw_ids: Any, raw_indices: Any) -> tuple[str, ...]:
        resolved: list[str] = []
        if isinstance(raw_indices, list):
            for idx_val in raw_indices:
                if isinstance(idx_val, int) and idx_val in idx_map:
                    wid = state.resolve_workstream_id(idx_map[idx_val])
                    if wid in valid_ws:
                        resolved.append(wid)
        if isinstance(raw_ids, list):
            for w in raw_ids:
                wid = state.resolve_workstream_id(str(w))
                if wid in valid_ws:
                    resolved.append(wid)
        return tuple(dict.fromkeys(resolved))[:16]

    raw_projects = payload.get("projects")
    if isinstance(raw_projects, list):
        for item in raw_projects[: state.max_projects]:
            if not isinstance(item, dict):
                rejected += 1
                continue
            raw_id = str(item.get("id") or "").strip()
            name = str(item.get("canonical_name") or "").strip()[:80]
            if not name:
                rejected += 1
                continue
            pid = f"proj:{normalize_slug(raw_id.removeprefix('proj:') or name)}"
            mission = str(item.get("mission") or "").strip()[: state.max_goal_chars]
            st_val = str(item.get("status") or "active").strip()
            if st_val not in PROJECT_STATUSES:
                rejected += 1
                st_val = "active"
            try:
                prio = float(item.get("priority", 5.0))
            except (TypeError, ValueError):
                prio = 5.0
            aliases = tuple(
                str(a).strip()
                for a in (item.get("workspace_aliases") or [])
                if isinstance(a, str) and a.strip()
            )[:8]
            ev_wids = _resolve_ws_refs(
                item.get("evidence_workstream_ids"), item.get("ws_indices")
            )
            alias_low = {a.lower() for a in aliases}
            if alias_low:
                auto_wids = [
                    ws.id
                    for ws in state.workstreams.values()
                    if ws.project and ws.project.strip().lower() in alias_low
                ]
                ev_wids = tuple(dict.fromkeys((*ev_wids, *auto_wids)))[:16]
            if not ev_wids and pid not in state.projects:
                rejected += 1
                continue
            known_proj_ids.add(pid)
            ops.append(
                UpsertProjectOp(
                    id=pid,
                    canonical_name=name,
                    mission=mission,
                    ts_ms=ts_ms,
                    status=st_val,
                    priority=max(0.0, min(10.0, prio)),
                    workspace_aliases=aliases,
                    evidence_workstream_ids=ev_wids,
                    pinned_by_user=False,
                )
            )

    raw_themes = payload.get("themes")
    theme_ops: list[SwmOp] = []
    rolled_proj_ids: set[str] = set()
    if isinstance(raw_themes, list):
        for item in raw_themes[: state.max_themes]:
            if not isinstance(item, dict):
                rejected += 1
                continue
            raw_tid = str(item.get("id") or "").strip()
            raw_pid = str(item.get("project_id") or "").strip()
            name = str(item.get("name") or "").strip()[:80]
            if not name or not raw_pid:
                rejected += 1
                continue
            pid = (
                raw_pid
                if raw_pid in known_proj_ids
                else f"proj:{normalize_slug(raw_pid.removeprefix('proj:'))}"
            )
            if pid not in known_proj_ids:
                matched = state.find_project_by_alias(raw_pid)
                if matched is not None:
                    pid = matched.id
                else:
                    rejected += 1
                    continue
            tid = f"theme:{normalize_slug(raw_tid.removeprefix('theme:') or name)}"
            summary = str(item.get("summary") or "").strip()[: state.max_goal_chars]
            st_val = str(item.get("status") or "active").strip()
            if st_val not in WORKSTREAM_STATES:
                rejected += 1
                st_val = "active"
            try:
                prio = float(item.get("priority", 5.0))
            except (TypeError, ValueError):
                prio = 5.0
            wids = _resolve_ws_refs(item.get("workstream_ids"), item.get("ws_indices"))
            if not wids:
                rejected += 1
                continue
            concepts = tuple(
                str(c).strip().lower()[:40]
                for c in (item.get("concepts") or [])
                if isinstance(c, str) and c.strip()
            )[:12]
            rolled_proj_ids.add(pid)
            theme_ops.append(
                UpsertThemeOp(
                    id=tid,
                    project_id=pid,
                    name=name,
                    summary=summary,
                    ts_ms=ts_ms,
                    status=st_val,
                    priority=max(0.0, min(10.0, prio)),
                    workstream_ids=wids,
                    concepts=concepts,
                    pinned_by_user=False,
                )
            )

    if theme_ops:
        # Atomically replace unpinned themes for rolled-up projects so periodic rollups never accumulate dupes!
        ops.append(ReplaceUnpinnedThemesOp(project_ids=tuple(sorted(rolled_proj_ids)), ts_ms=ts_ms))
        ops.extend(theme_ops)

    return ops, rejected


def build_user_pin_patch(pin_specs: list[str], ts_ms: int = 1) -> SwmPatch:
    """Builds a high-authority `SwmPatch` from user pin specs: `alias|Canonical Name|Mission`."""
    ops: list[SwmOp] = []
    for idx, raw in enumerate(pin_specs):
        parts = [p.strip() for p in raw.split("|")]
        if len(parts) < 2 or not parts[0] or not parts[1]:
            continue
        alias_slug = parts[0]
        canonical_name = parts[1]
        mission = parts[2] if len(parts) >= 3 else ""
        pid = f"proj:{normalize_slug(canonical_name)}"
        ops.append(
            UpsertProjectOp(
                id=pid,
                canonical_name=canonical_name,
                mission=mission,
                ts_ms=ts_ms,
                status="active",
                priority=8.0,
                workspace_aliases=(alias_slug,),
                evidence_workstream_ids=(),
                pinned_by_user=True,
            )
        )
        ops.append(
            RecordUserAssertionOp(
                id=f"assert:pin-{idx}-{normalize_slug(canonical_name)}",
                kind="project_identity",
                target_id=pid,
                statement=f"{alias_slug} is canonically named '{canonical_name}': {mission}".strip(": "),
                ts_ms=ts_ms,
            )
        )
    return SwmPatch(ops=ops, source_id="user_pins", ts_ms=ts_ms)


class LlmPatchConsolidator:
    """Hybrid structural + LLM semantic SWM consolidator emitting verifiable `SwmPatch` diffs.

    Uses two-timescale consolidation:
      1. Fast online pass: structural updates immediately (0 ms) + batched LLM leaf diffs.
      2. Slow macro-rollup ("Sleep Rollup"): periodic synthesis of Level 1 Projects & Level 2 Themes.
    """

    def __init__(
        self,
        client: CachedLlmClient,
        base_consolidator: DeterministicSwmConsolidator | None = None,
        *,
        batch_episodes: int = 3,
        min_batch_chars: int = 260,
        rollup_every_episodes: int = 75,
    ) -> None:
        self.client = client
        self._base = base_consolidator or DeterministicSwmConsolidator(extract_question_loops=False)
        self._batch_episodes = max(1, batch_episodes)
        self._min_batch_chars = max(1, min_batch_chars)
        self._rollup_every_episodes = max(0, rollup_every_episodes)
        self._pending_episodes: list[ReplayEpisode] = []
        self._pending_chars: int = 0
        self._last_flush_ts_ms: int = 0
        self._episodes_since_rollup: int = 0

    def reset_buffer(self) -> None:
        self._pending_episodes.clear()
        self._pending_chars = 0
        self._last_flush_ts_ms = 0
        self._episodes_since_rollup = 0

    def macro_rollup(self, state: SwmState, ts_ms: int) -> SwmPatch:
        """Runs a single Macro-Synthesis pass compiling Level 1 Projects & Level 2 Themes."""
        # Only feed grounded substantive workstreams (with dictations or synthesized goals),
        # preventing passive host-app windows (e.g. untagged terminal/browser frames) from becoming Projects!
        substantive = [
            ws
            for ws in state.workstreams.values()
            if ws.dictation_count > 0 or bool(ws.goal.strip())
        ]
        pool = substantive if substantive else list(state.workstreams.values())
        ranked_ws = sorted(
            pool,
            key=lambda w: (w.dictation_count, 1 if w.goal else 0, w.event_count, w.last_seen_ms),
            reverse=True,
        )[:30]
        if not ranked_ws:
            return SwmPatch(ops=[], source_id="macro_rollup_empty", ts_ms=ts_ms)

        ws_index_map = {idx: ws.id for idx, ws in enumerate(ranked_ws)}
        ws_payload = [
            {
                "idx": idx,
                "id": ws.id,
                "label": ws.label[:70],
                "workspaceSlug": ws.project,
                "state": ws.state,
                "dictations": ws.dictation_count,
                "goal": ws.goal[:140],
                "concepts": ws.concepts[:6],
            }
            for idx, ws in enumerate(ranked_ws)
        ]
        existing_projects = [
            {
                "id": p.id,
                "canonical_name": p.canonical_name,
                "mission": p.mission,
                "workspace_aliases": p.workspace_aliases,
                "pinnedByUser": p.pinned_by_user,
            }
            for p in sorted(state.projects.values(), key=lambda x: x.id)
        ]
        existing_themes = [
            {
                "id": t.id,
                "project_id": t.project_id,
                "name": t.name,
                "summary": t.summary[:120],
                "pinnedByUser": t.pinned_by_user,
            }
            for t in sorted(state.themes.values(), key=lambda x: x.id)
        ]
        assertions = [
            {"kind": a.kind, "targetId": a.target_id, "statement": a.statement}
            for a in sorted(state.user_assertions.values(), key=lambda x: x.id)
        ]

        user_prompt = json.dumps(
            {
                "pinnedUserAssertions": assertions,
                "existingProjects": existing_projects,
                "existingThemes": existing_themes,
                "workstreams": ws_payload,
            },
            ensure_ascii=False,
        )
        llm_json = self.client.complete_json(_ROLLUP_SYSTEM_PROMPT, user_prompt, max_tokens=2000)
        if llm_json is None:
            return SwmPatch(ops=[], source_id="macro_rollup_failed", ts_ms=ts_ms)

        ops, rejected = parse_macro_rollup_ops(llm_json, state, ts_ms, ws_index_map=ws_index_map)
        self.client.telemetry.schema_rejections += rejected
        return SwmPatch(ops=ops, source_id="macro_rollup", ts_ms=ts_ms)

    def should_trigger_rollup(self) -> bool:
        self._episodes_since_rollup += 1
        if self._rollup_every_episodes > 0 and self._episodes_since_rollup >= self._rollup_every_episodes:
            self._episodes_since_rollup = 0
            return True
        return False

    def consolidate_episode(
        self,
        state: SwmState,
        episode: ReplayEpisode,
        last_workstream_id: str | None,
    ) -> tuple[SwmPatch, str | None]:
        base_patch, next_ws = self._base.consolidate_episode(state, episode, last_workstream_id)

        signal_events = [
            ev
            for ev in episode.events
            if ev.kind in {"dictation", "ask", "anchor_qa", "flag", "call"} and ev.summary.strip()
        ]
        if not signal_events:
            return base_patch, next_ws

        self._pending_episodes.append(episode)
        self._pending_chars += sum(len(ev.summary.strip()) for ev in signal_events)
        gap_ms = episode.ended_at_ms - self._last_flush_ts_ms if self._last_flush_ts_ms else 0
        should_flush = (
            len(self._pending_episodes) >= self._batch_episodes
            or self._pending_chars >= self._min_batch_chars
            or gap_ms >= 30 * 60 * 1000
        )
        if not should_flush:
            return base_patch, next_ws

        batch = list(self._pending_episodes)
        self._pending_episodes.clear()
        self._pending_chars = 0
        self._last_flush_ts_ms = episode.ended_at_ms

        ep_ws_ids: set[str] = set()
        ws_labels: dict[str, str] = {}
        ws_projects: dict[str, str | None] = {}
        event_payload: list[dict[str, Any]] = []
        for ep in batch:
            for ev in ep.events:
                wid, label = event_workstream(ep, ev)
                resolved = state.resolve_workstream_id(wid)
                ep_ws_ids.add(resolved)
                ws_labels[resolved] = label
                ws_projects[resolved] = ep.workspace_project
                if ev.kind in {"dictation", "ask", "anchor_qa", "flag", "call"} or ev.url_path:
                    event_payload.append(
                        {
                            "wsId": resolved,
                            "kind": ev.kind,
                            "app": ev.app_name,
                            "label": label[:70],
                            "urlPath": ev.url_path,
                            "text": ev.summary.strip()[:220],
                        }
                    )

        user_prompt = json.dumps(
            {
                "episodeIds": [ep.id for ep in batch],
                "episodeWorkstreamIds": sorted(ep_ws_ids),
                "existingWorkstreams": _compact_state_for_prompt(state, ep_ws_ids, limit=8),
                "events": event_payload[:14],
            },
            ensure_ascii=False,
        )
        llm_json = self.client.complete_json(_SYSTEM_PROMPT, user_prompt, max_tokens=900)
        if llm_json is None:
            return base_patch, next_ws

        llm_ops, rejected = parse_llm_patch_ops(
            payload=llm_json,
            allowed_ws_ids=ep_ws_ids,
            ws_labels=ws_labels,
            ws_projects=ws_projects,
            evidence_id=episode.id,
            ts_ms=episode.ended_at_ms,
            state=state,
        )
        self.client.telemetry.schema_rejections += rejected
        combined_ops: list[SwmOp] = [*base_patch.ops, *llm_ops]
        return SwmPatch(ops=combined_ops, source_id=episode.id, ts_ms=episode.ended_at_ms), next_ws

    def consolidate_transcript(
        self,
        state: SwmState,
        session: ReplayTranscriptSession,
    ) -> SwmPatch:
        base_patch = self._base.consolidate_transcript(state, session)
        if not session.preview_text.strip() and not session.flagged_excerpts:
            return base_patch

        focus_ids = set(state.workstreams.keys())
        user_prompt = json.dumps(
            {
                "transcriptId": session.id,
                "title": session.title[:100],
                "speakers": session.speakers[:6],
                "preview": session.preview_text[:400],
                "flaggedExcerpts": session.flagged_excerpts[:4],
                "existingWorkstreams": _compact_state_for_prompt(state, focus_ids, limit=12),
            },
            ensure_ascii=False,
        )
        llm_json = self.client.complete_json(_SYSTEM_PROMPT, user_prompt, max_tokens=900)
        if llm_json is None:
            return base_patch

        llm_ops, rejected = parse_llm_patch_ops(
            payload=llm_json,
            allowed_ws_ids=set(state.workstreams.keys()),
            ws_labels={},
            ws_projects={},
            evidence_id=session.id,
            ts_ms=session.ended_at_ms,
            state=state,
        )
        self.client.telemetry.schema_rejections += rejected
        return SwmPatch(
            ops=[*base_patch.ops, *llm_ops],
            source_id=session.id,
            ts_ms=session.ended_at_ms,
        )

    def consolidate_attention(
        self,
        state: SwmState,
        event: ReplayAttentionEvent,
    ) -> SwmPatch:
        return self._base.consolidate_attention(state, event)


def rerank_with_llm_cards(
    client: CachedLlmClient,
    prompt: str,
    app_name: str | None,
    candidate_cards: list[dict[str, Any]],
) -> list[str]:
    """Uses the small LLM + compact typed SWM cards to disambiguate a T3 continuation."""
    if not candidate_cards:
        return []
    valid_ids = {c["id"] for c in candidate_cards}
    user_payload = json.dumps(
        {
            "utterance": prompt[:280],
            "activeApp": app_name,
            "candidates": candidate_cards,
        },
        ensure_ascii=False,
    )
    resp = client.complete_json(_RERANK_SYSTEM_PROMPT, user_payload, max_tokens=160)
    if not resp:
        return [c["id"] for c in candidate_cards]
    raw_ids = resp.get("ranked_ids")
    if not isinstance(raw_ids, list):
        client.telemetry.parse_errors += 1
        return [c["id"] for c in candidate_cards]
    ordered = [str(cid) for cid in raw_ids if str(cid) in valid_ids]
    for c in candidate_cards:
        if c["id"] not in ordered:
            ordered.append(c["id"])
    return ordered
