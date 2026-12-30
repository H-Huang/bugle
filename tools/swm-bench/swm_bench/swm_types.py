"""Strongly-typed, verifiable 3-tier Symbolic World Model (SWM) kernel and typed patch calculus.

Hierarchy (domain-agnostic):
  Level 1: Project / Initiative (canonical_name, mission, workspace_aliases, pinned_by_user)
  Level 2: Theme / Pillar       (project_id, name, summary, status, workstream_ids)
  Level 3: Workstream / Thread  (concrete branches, chats, PRs, docs + entities/open loops)

Every mutation to `SwmState` passes through an explicit `SwmPatch` and is verifiable by
`validate_swm_state()` — guaranteeing referential integrity, valid state-machine enums,
pinned-assertion protection, evidence grounding, timestamp monotonicity, and bounded size.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
import json
from typing import Union

WORKSTREAM_STATES = frozenset(
    {"active", "blocked_on_me", "blocked_on_other", "waiting_external", "done"}
)
PROJECT_STATUSES = frozenset({"active", "paused", "done"})
ENTITY_KINDS = frozenset(
    {
        "project",
        "repo_branch",
        "document_url",
        "person",
        "issue_or_pr",
        "file_artifact",
        "tool_surface",
    }
)
OPEN_LOOP_STATES = frozenset({"open", "resolved"})
RULE_KINDS = frozenset({"transition_habit", "app_workstream_binding", "priority_signal"})
ASSERTION_KINDS = frozenset({"project_identity", "project_mission", "theme_pin", "priority_override"})


@dataclass
class UserAssertion:
    """High-authority user correction/steering fact preserved across automated rollups."""

    id: str
    kind: str
    target_id: str
    statement: str
    created_ms: int


@dataclass
class Project:
    """Level 1: High-level product, app, or initiative (decoupled from raw folder slugs)."""

    id: str
    canonical_name: str
    mission: str = ""
    status: str = "active"
    priority: float = 5.0
    workspace_aliases: list[str] = field(default_factory=list)
    evidence_workstream_ids: list[str] = field(default_factory=list)
    pinned_by_user: bool = False
    first_seen_ms: int = 0
    last_seen_ms: int = 0


@dataclass
class Theme:
    """Level 2: Coherent thematic pillar grouping related Level 3 workstreams under a Project."""

    id: str
    project_id: str
    name: str
    summary: str = ""
    status: str = "active"
    priority: float = 5.0
    workstream_ids: list[str] = field(default_factory=list)
    concepts: list[str] = field(default_factory=list)
    pinned_by_user: bool = False
    updated_ms: int = 0


@dataclass
class Entity:
    id: str
    kind: str
    label: str
    aliases: list[str] = field(default_factory=list)
    first_seen_ms: int = 0
    last_seen_ms: int = 0
    mention_count: int = 1


@dataclass
class Workstream:
    """Level 3: Concrete thread, branch, PR, doc, or conversation surface."""

    id: str
    label: str
    project: str | None
    state: str
    priority: float
    project_id: str | None = None
    theme_id: str | None = None
    goal: str = ""
    concepts: list[str] = field(default_factory=list)
    aliases: list[str] = field(default_factory=list)
    apps: list[str] = field(default_factory=list)
    entity_refs: list[str] = field(default_factory=list)
    evidence_episode_ids: list[str] = field(default_factory=list)
    summary_snippets: list[str] = field(default_factory=list)
    token_counts: dict[str, float] = field(default_factory=dict)
    first_seen_ms: int = 0
    last_seen_ms: int = 0
    dictation_count: int = 0
    event_count: int = 0
    attention_blocked_count: int = 0


@dataclass
class OpenLoop:
    id: str
    workstream_id: str
    summary: str
    state: str
    source: str
    created_ms: int
    updated_ms: int
    evidence_episode_ids: list[str] = field(default_factory=list)


@dataclass
class SoftwareMapEntry:
    key: str
    app_name: str
    surface_pattern: str
    workstream_id: str
    hits: int = 1
    last_seen_ms: int = 0


@dataclass
class SwmRule:
    id: str
    kind: str
    condition: str
    target_workstream_id: str
    confidence: float
    support: int
    updated_ms: int


@dataclass
class TransitionEdge:
    src_workstream_id: str
    dst_workstream_id: str
    weight: float
    count: int
    last_seen_ms: int
    app_counts: dict[str, int] = field(default_factory=dict)


@dataclass
class SwmState:
    projects: dict[str, Project] = field(default_factory=dict)
    themes: dict[str, Theme] = field(default_factory=dict)
    user_assertions: dict[str, UserAssertion] = field(default_factory=dict)
    entities: dict[str, Entity] = field(default_factory=dict)
    workstreams: dict[str, Workstream] = field(default_factory=dict)
    open_loops: dict[str, OpenLoop] = field(default_factory=dict)
    software_map: dict[str, SoftwareMapEntry] = field(default_factory=dict)
    rules: dict[str, SwmRule] = field(default_factory=dict)
    transitions: dict[tuple[str, str], TransitionEdge] = field(default_factory=dict)
    alias_index: dict[str, str] = field(default_factory=dict)
    last_active_workstream_id: str | None = None
    version: int = 0
    compaction_count: int = 0
    rollup_count: int = 0
    # Compressive bounds (enforced by compaction + schema validator)
    max_projects: int = 12
    max_themes: int = 32
    max_workstreams: int = 48
    max_entities: int = 72
    max_open_loops: int = 36
    max_software_map: int = 64
    max_rules: int = 48
    max_snippets_per_ws: int = 3
    max_evidence_per_ws: int = 5
    max_vocab_per_ws: int = 24
    max_concepts_per_ws: int = 16
    max_aliases_per_ws: int = 12
    max_goal_chars: int = 220

    def resolve_workstream_id(self, ws_id: str) -> str:
        """Follows alias_index (cycle-safe) to the canonical workstream ID."""
        cur = ws_id
        visited: set[str] = set()
        while cur in self.alias_index and cur not in visited:
            visited.add(cur)
            nxt = self.alias_index[cur]
            if nxt == cur:
                break
            cur = nxt
        return cur

    def find_project_by_alias(self, slug_or_name: str) -> Project | None:
        needle = slug_or_name.strip().lower()
        if not needle:
            return None
        for proj in self.projects.values():
            if proj.id.lower() == needle or proj.canonical_name.strip().lower() == needle:
                return proj
            if any(a.strip().lower() == needle for a in proj.workspace_aliases):
                return proj
        return None


# --- Typed Patch Operations ---


@dataclass(frozen=True)
class UpsertProjectOp:
    id: str
    canonical_name: str
    mission: str
    ts_ms: int
    status: str = "active"
    priority: float = 5.0
    workspace_aliases: tuple[str, ...] = ()
    evidence_workstream_ids: tuple[str, ...] = ()
    pinned_by_user: bool = False


@dataclass(frozen=True)
class ReplaceUnpinnedThemesOp:
    """Atomically replaces all unpinned themes for the given projects so rollups never duplicate."""

    project_ids: tuple[str, ...]
    ts_ms: int


@dataclass(frozen=True)
class UpsertThemeOp:
    id: str
    project_id: str
    name: str
    summary: str
    ts_ms: int
    status: str = "active"
    priority: float = 5.0
    workstream_ids: tuple[str, ...] = ()
    concepts: tuple[str, ...] = ()
    pinned_by_user: bool = False


@dataclass(frozen=True)
class AssignWorkstreamThemeOp:
    workstream_id: str
    project_id: str
    theme_id: str | None
    ts_ms: int


@dataclass(frozen=True)
class RecordUserAssertionOp:
    id: str
    kind: str
    target_id: str
    statement: str
    ts_ms: int


@dataclass(frozen=True)
class UpsertEntityOp:
    id: str
    kind: str
    label: str
    ts_ms: int
    alias: str | None = None


@dataclass(frozen=True)
class UpsertWorkstreamOp:
    id: str
    label: str
    project: str | None
    state: str
    priority: float
    ts_ms: int
    evidence_id: str
    goal: str | None = None
    concepts: tuple[str, ...] = ()
    replace_concepts: bool = False
    aliases: tuple[str, ...] = ()
    apps: tuple[str, ...] = ()
    entity_refs: tuple[str, ...] = ()
    snippet: str | None = None
    tokens: tuple[tuple[str, float], ...] = ()
    dictation_delta: int = 0
    event_delta: int = 1
    attention_blocked_delta: int = 0


@dataclass(frozen=True)
class TransitionWorkstreamOp:
    workstream_id: str
    new_state: str
    ts_ms: int
    priority_delta: float = 0.0
    evidence_id: str | None = None


@dataclass(frozen=True)
class MergeWorkstreamOp:
    """Compressive merge: folds a fragmented surface workstream into a canonical parent."""

    source_workstream_id: str
    target_workstream_id: str
    ts_ms: int


@dataclass(frozen=True)
class UpsertOpenLoopOp:
    id: str
    workstream_id: str
    summary: str
    source: str
    ts_ms: int
    evidence_id: str


@dataclass(frozen=True)
class ResolveOpenLoopOp:
    id: str
    ts_ms: int


@dataclass(frozen=True)
class UpsertSoftwareMapOp:
    key: str
    app_name: str
    surface_pattern: str
    workstream_id: str
    ts_ms: int


@dataclass(frozen=True)
class UpsertRuleOp:
    id: str
    kind: str
    condition: str
    target_workstream_id: str
    confidence: float
    support: int
    ts_ms: int


@dataclass(frozen=True)
class RecordTransitionOp:
    src_workstream_id: str
    dst_workstream_id: str
    app_name: str
    ts_ms: int
    weight_delta: float = 1.0


@dataclass(frozen=True)
class CompactStateOp:
    now_ms: int


SwmOp = Union[
    UpsertProjectOp,
    ReplaceUnpinnedThemesOp,
    UpsertThemeOp,
    AssignWorkstreamThemeOp,
    RecordUserAssertionOp,
    UpsertEntityOp,
    UpsertWorkstreamOp,
    TransitionWorkstreamOp,
    MergeWorkstreamOp,
    UpsertOpenLoopOp,
    ResolveOpenLoopOp,
    UpsertSoftwareMapOp,
    UpsertRuleOp,
    RecordTransitionOp,
    CompactStateOp,
]


@dataclass(frozen=True)
class SwmPatch:
    ops: list[SwmOp]
    source_id: str
    ts_ms: int


def _append_bounded(items: list[str], value: str, max_len: int) -> list[str]:
    clean = value.strip()
    if not clean:
        return items
    updated = [x for x in items if x != clean]
    updated.append(clean)
    if len(updated) > max_len:
        updated = updated[-max_len:]
    return updated


def _trim_vocab(counts: dict[str, float], max_vocab: int) -> dict[str, float]:
    if len(counts) <= max_vocab:
        return counts
    top_items = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:max_vocab]
    return dict(top_items)


def _merge_workstreams(state: SwmState, src_id: str, dst_id: str, ts_ms: int) -> None:
    src_id = state.resolve_workstream_id(src_id)
    dst_id = state.resolve_workstream_id(dst_id)
    if src_id == dst_id:
        return
    src = state.workstreams.get(src_id)
    dst = state.workstreams.get(dst_id)
    if src is None or dst is None:
        return

    dst.first_seen_ms = min(dst.first_seen_ms, src.first_seen_ms)
    dst.last_seen_ms = max(dst.last_seen_ms, src.last_seen_ms, ts_ms)
    dst.dictation_count += src.dictation_count
    dst.event_count += src.event_count
    dst.attention_blocked_count += src.attention_blocked_count
    dst.priority = max(dst.priority, src.priority)
    if not dst.goal and src.goal:
        dst.goal = src.goal[: state.max_goal_chars]
    if dst.project_id is None and src.project_id is not None:
        dst.project_id = src.project_id
    if dst.theme_id is None and src.theme_id is not None:
        dst.theme_id = src.theme_id
    for app in src.apps:
        dst.apps = _append_bounded(dst.apps, app, 6)
    for ref in src.entity_refs:
        if ref in state.entities:
            dst.entity_refs = _append_bounded(dst.entity_refs, ref, 8)
    for c in src.concepts:
        dst.concepts = _append_bounded(dst.concepts, c, state.max_concepts_per_ws)
    for al in (*src.aliases, src.id):
        if al != dst.id:
            dst.aliases = _append_bounded(dst.aliases, al, state.max_aliases_per_ws)
    for ev_id in src.evidence_episode_ids:
        dst.evidence_episode_ids = _append_bounded(
            dst.evidence_episode_ids, ev_id, state.max_evidence_per_ws
        )
    for sn in src.summary_snippets:
        dst.summary_snippets = _append_bounded(
            dst.summary_snippets, sn, state.max_snippets_per_ws
        )
    for tok, w in src.token_counts.items():
        dst.token_counts[tok] = dst.token_counts.get(tok, 0.0) + w
    dst.token_counts = _trim_vocab(dst.token_counts, state.max_vocab_per_ws)

    # Redirect foreign keys across Level 1/2/3 structures
    for proj in state.projects.values():
        if src_id in proj.evidence_workstream_ids:
            proj.evidence_workstream_ids = [
                x for x in proj.evidence_workstream_ids if x != src_id
            ]
            proj.evidence_workstream_ids = _append_bounded(proj.evidence_workstream_ids, dst_id, 16)
    for theme in state.themes.values():
        if src_id in theme.workstream_ids:
            theme.workstream_ids = [x for x in theme.workstream_ids if x != src_id]
            theme.workstream_ids = _append_bounded(theme.workstream_ids, dst_id, 16)
    for lp in state.open_loops.values():
        if lp.workstream_id == src_id:
            lp.workstream_id = dst_id
    for sm in state.software_map.values():
        if sm.workstream_id == src_id:
            sm.workstream_id = dst_id
    for rule in state.rules.values():
        if rule.target_workstream_id == src_id:
            rule.target_workstream_id = dst_id

    new_transitions: dict[tuple[str, str], TransitionEdge] = {}
    for (s, d), edge in state.transitions.items():
        ns = dst_id if s == src_id else s
        nd = dst_id if d == src_id else d
        if ns == nd:
            continue
        existing = new_transitions.get((ns, nd))
        if existing is None:
            new_transitions[(ns, nd)] = TransitionEdge(
                src_workstream_id=ns,
                dst_workstream_id=nd,
                weight=edge.weight,
                count=edge.count,
                last_seen_ms=edge.last_seen_ms,
                app_counts=dict(edge.app_counts),
            )
        else:
            existing.weight += edge.weight
            existing.count += edge.count
            existing.last_seen_ms = max(existing.last_seen_ms, edge.last_seen_ms)
            for app, cnt in edge.app_counts.items():
                existing.app_counts[app] = existing.app_counts.get(app, 0) + cnt
    state.transitions = new_transitions

    for k, v in list(state.alias_index.items()):
        if v == src_id:
            state.alias_index[k] = dst_id
    state.alias_index[src_id] = dst_id
    if state.last_active_workstream_id == src_id:
        state.last_active_workstream_id = dst_id
    del state.workstreams[src_id]


def _compact_state(state: SwmState, now_ms: int) -> None:
    """In-place compressive compaction preserving active/high-value hierarchy & invariants."""
    stale_cutoff_ms = now_ms - 36 * 3600 * 1000
    for ws in state.workstreams.values():
        if ws.last_seen_ms < stale_cutoff_ms and ws.state in {"active", "waiting_external"}:
            ws.state = "done"

    if len(state.workstreams) > state.max_workstreams:
        def ws_keep_score(ws: Workstream) -> tuple[float, int]:
            state_bonus = {
                "blocked_on_me": 4.0,
                "active": 2.5,
                "waiting_external": 1.5,
                "blocked_on_other": 1.0,
                "done": 0.0,
            }.get(ws.state, 0.0)
            age_hours = max(0.0, (now_ms - ws.last_seen_ms) / 3_600_000.0)
            recency = 1.0 / (1.0 + age_hours / 8.0)
            dict_bonus = 3.5 if ws.dictation_count > 0 else 0.0
            goal_bonus = 1.0 if ws.goal else 0.0
            density = min(4.0, ws.dictation_count * 0.4 + ws.event_count * 0.05)
            return (
                state_bonus + dict_bonus + goal_bonus + recency * 3.0 + density + ws.priority * 0.2,
                ws.last_seen_ms,
            )

        ranked_ws = sorted(state.workstreams.values(), key=ws_keep_score, reverse=True)
        keep_ws_ids = {ws.id for ws in ranked_ws[: state.max_workstreams]}
        state.workstreams = {wid: state.workstreams[wid] for wid in keep_ws_ids}

    valid_ws = set(state.workstreams.keys())
    state.alias_index = {
        k: v for k, v in state.alias_index.items() if v in valid_ws and k not in valid_ws
    }
    if state.last_active_workstream_id not in valid_ws:
        state.last_active_workstream_id = None

    # Clean Level 1 Projects (preserve pinned projects even if temporarily quiet)
    for proj in state.projects.values():
        proj.evidence_workstream_ids = [
            wid for wid in proj.evidence_workstream_ids if wid in valid_ws
        ][-16:]
    if len(state.projects) > state.max_projects:
        ranked_proj = sorted(
            state.projects.values(),
            key=lambda p: (
                1 if p.pinned_by_user else 0,
                len(p.evidence_workstream_ids),
                p.priority,
                p.last_seen_ms,
            ),
            reverse=True,
        )
        state.projects = {p.id: p for p in ranked_proj[: state.max_projects]}
    valid_projects = set(state.projects.keys())

    # Clean Level 2 Themes
    cleaned_themes: dict[str, Theme] = {}
    for tid, theme in state.themes.items():
        if theme.project_id not in valid_projects:
            continue
        theme.workstream_ids = [wid for wid in theme.workstream_ids if wid in valid_ws][-16:]
        if theme.workstream_ids or theme.pinned_by_user:
            cleaned_themes[tid] = theme
    if len(cleaned_themes) > state.max_themes:
        ranked_themes = sorted(
            cleaned_themes.values(),
            key=lambda t: (
                1 if t.pinned_by_user else 0,
                len(t.workstream_ids),
                t.priority,
                t.updated_ms,
            ),
            reverse=True,
        )
        cleaned_themes = {t.id: t for t in ranked_themes[: state.max_themes]}
    state.themes = cleaned_themes
    valid_themes = set(state.themes.keys())

    # Reconcile workstream -> project/theme links
    for ws in state.workstreams.values():
        if ws.project_id not in valid_projects:
            ws.project_id = None
        if ws.theme_id not in valid_themes:
            ws.theme_id = None
        elif ws.theme_id is not None:
            ws.project_id = state.themes[ws.theme_id].project_id

    state.open_loops = {
        lid: lp for lid, lp in state.open_loops.items() if lp.workstream_id in valid_ws
    }
    if len(state.open_loops) > state.max_open_loops:
        ranked_loops = sorted(
            state.open_loops.values(),
            key=lambda lp: (1 if lp.state == "open" else 0, lp.updated_ms),
            reverse=True,
        )
        state.open_loops = {lp.id: lp for lp in ranked_loops[: state.max_open_loops]}

    state.transitions = {
        key: edge
        for key, edge in state.transitions.items()
        if edge.src_workstream_id in valid_ws
        and edge.dst_workstream_id in valid_ws
        and edge.src_workstream_id != edge.dst_workstream_id
    }

    state.software_map = {
        k: entry for k, entry in state.software_map.items() if entry.workstream_id in valid_ws
    }
    if len(state.software_map) > state.max_software_map:
        ranked_map = sorted(
            state.software_map.values(),
            key=lambda e: (e.hits, e.last_seen_ms),
            reverse=True,
        )
        state.software_map = {e.key: e for e in ranked_map[: state.max_software_map]}

    state.rules = {
        rid: rule for rid, rule in state.rules.items() if rule.target_workstream_id in valid_ws
    }
    if len(state.rules) > state.max_rules:
        ranked_rules = sorted(
            state.rules.values(),
            key=lambda r: (r.confidence * r.support, r.updated_ms),
            reverse=True,
        )
        state.rules = {r.id: r for r in ranked_rules[: state.max_rules]}

    referenced_entities: set[str] = set()
    for ws in state.workstreams.values():
        referenced_entities.update(ws.entity_refs)

    if len(state.entities) > state.max_entities:
        ranked_entities = sorted(
            state.entities.values(),
            key=lambda e: (1 if e.id in referenced_entities else 0, e.mention_count, e.last_seen_ms),
            reverse=True,
        )
        state.entities = {e.id: e for e in ranked_entities[: state.max_entities]}

    valid_entities = set(state.entities.keys())
    for ws in state.workstreams.values():
        ws.entity_refs = [eid for eid in ws.entity_refs if eid in valid_entities][:8]
        ws.summary_snippets = ws.summary_snippets[-state.max_snippets_per_ws :]
        ws.evidence_episode_ids = ws.evidence_episode_ids[-state.max_evidence_per_ws :]
        ws.concepts = ws.concepts[-state.max_concepts_per_ws :]
        ws.aliases = ws.aliases[-state.max_aliases_per_ws :]
        ws.goal = ws.goal[: state.max_goal_chars]
        ws.token_counts = _trim_vocab(ws.token_counts, state.max_vocab_per_ws)

    state.compaction_count += 1


def _apply_single_op(state: SwmState, op: SwmOp) -> None:
    if isinstance(op, RecordUserAssertionOp):
        if op.id and op.kind in ASSERTION_KINDS and op.statement.strip():
            state.user_assertions[op.id] = UserAssertion(
                id=op.id,
                kind=op.kind,
                target_id=op.target_id,
                statement=op.statement.strip()[:240],
                created_ms=op.ts_ms,
            )

    elif isinstance(op, UpsertProjectOp):
        # Also match existing project by workspace alias so raw slugs fold into pinned projects!
        existing = state.projects.get(op.id)
        if existing is None:
            for al in (*op.workspace_aliases, op.canonical_name, op.id):
                found = state.find_project_by_alias(al)
                if found is not None:
                    existing = found
                    break

        valid_ev = [
            state.resolve_workstream_id(w)
            for w in op.evidence_workstream_ids
            if state.resolve_workstream_id(w) in state.workstreams
        ]
        clamped_prio = max(0.0, min(10.0, op.priority))
        st_val = op.status if op.status in PROJECT_STATUSES else "active"

        if existing is None:
            if not op.pinned_by_user and not valid_ev:
                return
            state.projects[op.id] = Project(
                id=op.id,
                canonical_name=op.canonical_name.strip()[:80],
                mission=op.mission.strip()[: state.max_goal_chars],
                status=st_val,
                priority=clamped_prio,
                workspace_aliases=list(dict.fromkeys(a.strip() for a in op.workspace_aliases if a.strip()))[:8],
                evidence_workstream_ids=list(dict.fromkeys(valid_ev))[:16],
                pinned_by_user=op.pinned_by_user,
                first_seen_ms=op.ts_ms,
                last_seen_ms=op.ts_ms,
            )
            target_proj_id = op.id
        else:
            # Pinned user facts are authoritative and cannot be clobbered by automated rollups!
            if op.pinned_by_user or not existing.pinned_by_user:
                if op.canonical_name.strip():
                    existing.canonical_name = op.canonical_name.strip()[:80]
                if op.mission.strip():
                    existing.mission = op.mission.strip()[: state.max_goal_chars]
                if op.pinned_by_user:
                    existing.pinned_by_user = True
            existing.status = st_val
            existing.priority = max(0.0, min(10.0, 0.5 * existing.priority + 0.5 * clamped_prio))
            for al in op.workspace_aliases:
                existing.workspace_aliases = _append_bounded(existing.workspace_aliases, al, 8)
            for wid in valid_ev:
                existing.evidence_workstream_ids = _append_bounded(
                    existing.evidence_workstream_ids, wid, 16
                )
            existing.first_seen_ms = min(existing.first_seen_ms or op.ts_ms, op.ts_ms)
            existing.last_seen_ms = max(existing.last_seen_ms, op.ts_ms)
            target_proj_id = existing.id

        for wid in valid_ev:
            if wid in state.workstreams:
                state.workstreams[wid].project_id = target_proj_id

    elif isinstance(op, ReplaceUnpinnedThemesOp):
        target_pids = set(op.project_ids)
        removed_tids = {
            tid
            for tid, th in state.themes.items()
            if not th.pinned_by_user and (not target_pids or th.project_id in target_pids)
        }
        if removed_tids:
            for tid in removed_tids:
                del state.themes[tid]
            for ws in state.workstreams.values():
                if ws.theme_id in removed_tids:
                    ws.theme_id = None

    elif isinstance(op, UpsertThemeOp):
        proj = state.projects.get(op.project_id) or state.find_project_by_alias(op.project_id)
        if proj is None:
            return
        valid_wids = [
            state.resolve_workstream_id(w)
            for w in op.workstream_ids
            if state.resolve_workstream_id(w) in state.workstreams
        ]
        if not valid_wids and not op.pinned_by_user:
            return
        st_val = op.status if op.status in WORKSTREAM_STATES else "active"
        clamped_prio = max(0.0, min(10.0, op.priority))
        clean_concepts = [c.strip().lower()[:40] for c in op.concepts if c and c.strip()][:12]

        existing = state.themes.get(op.id)
        if existing is None:
            state.themes[op.id] = Theme(
                id=op.id,
                project_id=proj.id,
                name=op.name.strip()[:80],
                summary=op.summary.strip()[: state.max_goal_chars],
                status=st_val,
                priority=clamped_prio,
                workstream_ids=list(dict.fromkeys(valid_wids))[:16],
                concepts=list(dict.fromkeys(clean_concepts))[:12],
                pinned_by_user=op.pinned_by_user,
                updated_ms=op.ts_ms,
            )
        else:
            existing.project_id = proj.id
            if op.pinned_by_user or not existing.pinned_by_user:
                if op.name.strip():
                    existing.name = op.name.strip()[:80]
                if op.summary.strip():
                    existing.summary = op.summary.strip()[: state.max_goal_chars]
                if op.pinned_by_user:
                    existing.pinned_by_user = True
            existing.status = st_val
            existing.priority = max(0.0, min(10.0, 0.5 * existing.priority + 0.5 * clamped_prio))
            for wid in valid_wids:
                existing.workstream_ids = _append_bounded(existing.workstream_ids, wid, 16)
            for c in clean_concepts:
                existing.concepts = _append_bounded(existing.concepts, c, 12)
            existing.updated_ms = max(existing.updated_ms, op.ts_ms)

        for wid in valid_wids:
            ws = state.workstreams[wid]
            ws.project_id = proj.id
            ws.theme_id = op.id
            proj.evidence_workstream_ids = _append_bounded(proj.evidence_workstream_ids, wid, 16)

    elif isinstance(op, AssignWorkstreamThemeOp):
        wid = state.resolve_workstream_id(op.workstream_id)
        ws = state.workstreams.get(wid)
        proj = state.projects.get(op.project_id) or state.find_project_by_alias(op.project_id)
        if ws is None or proj is None:
            return
        ws.project_id = proj.id
        proj.evidence_workstream_ids = _append_bounded(proj.evidence_workstream_ids, wid, 16)
        if op.theme_id is not None and op.theme_id in state.themes:
            theme = state.themes[op.theme_id]
            if theme.project_id == proj.id:
                ws.theme_id = theme.id
                theme.workstream_ids = _append_bounded(theme.workstream_ids, wid, 16)
                theme.updated_ms = max(theme.updated_ms, op.ts_ms)

    elif isinstance(op, UpsertEntityOp):
        existing = state.entities.get(op.id)
        if existing is None:
            aliases = [op.alias] if op.alias and op.alias != op.label else []
            state.entities[op.id] = Entity(
                id=op.id,
                kind=op.kind if op.kind in ENTITY_KINDS else "tool_surface",
                label=op.label,
                aliases=aliases,
                first_seen_ms=op.ts_ms,
                last_seen_ms=op.ts_ms,
                mention_count=1,
            )
        else:
            existing.last_seen_ms = max(existing.last_seen_ms, op.ts_ms)
            existing.first_seen_ms = min(existing.first_seen_ms, op.ts_ms)
            existing.mention_count += 1
            if op.alias and op.alias != existing.label:
                existing.aliases = _append_bounded(existing.aliases, op.alias, 4)

    elif isinstance(op, UpsertWorkstreamOp):
        resolved_id = state.resolve_workstream_id(op.id)
        existing = state.workstreams.get(resolved_id)
        clamped_priority = max(0.0, min(10.0, op.priority))
        valid_refs = [eid for eid in op.entity_refs if eid in state.entities]
        clean_concepts = [c.strip().lower()[:48] for c in op.concepts if c and c.strip()]
        clean_aliases = [a.strip() for a in op.aliases if a and a.strip() and a.strip() != resolved_id]
        clean_goal = op.goal.strip()[: state.max_goal_chars] if op.goal else None

        # Auto-link to any known Project whose workspace_aliases matches `op.project`!
        matched_proj = state.find_project_by_alias(op.project) if op.project else None

        if existing is None:
            tok_map: dict[str, float] = {}
            for tok, weight in op.tokens:
                if tok:
                    tok_map[tok] = tok_map.get(tok, 0.0) + weight
            state.workstreams[resolved_id] = Workstream(
                id=resolved_id,
                label=op.label,
                project=op.project,
                project_id=matched_proj.id if matched_proj else None,
                state=op.state if op.state in WORKSTREAM_STATES else "active",
                priority=clamped_priority,
                goal=clean_goal or "",
                concepts=list(dict.fromkeys(clean_concepts))[: state.max_concepts_per_ws],
                aliases=list(dict.fromkeys(clean_aliases))[: state.max_aliases_per_ws],
                apps=list(dict.fromkeys(a for a in op.apps if a))[:6],
                entity_refs=list(dict.fromkeys(valid_refs))[:8],
                evidence_episode_ids=[op.evidence_id] if op.evidence_id else [],
                summary_snippets=[op.snippet[:140]] if op.snippet else [],
                token_counts=_trim_vocab(tok_map, state.max_vocab_per_ws),
                first_seen_ms=op.ts_ms,
                last_seen_ms=op.ts_ms,
                dictation_count=max(0, op.dictation_delta),
                event_count=max(0, op.event_delta),
                attention_blocked_count=max(0, op.attention_blocked_delta),
            )
        else:
            if resolved_id == op.id and op.label:
                existing.label = op.label
            if op.project:
                existing.project = op.project
            if existing.project_id is None and matched_proj is not None:
                existing.project_id = matched_proj.id
            if op.state in WORKSTREAM_STATES:
                existing.state = op.state
            if clean_goal:
                existing.goal = clean_goal
            if clean_concepts:
                if op.replace_concepts:
                    existing.concepts = list(dict.fromkeys(clean_concepts))[: state.max_concepts_per_ws]
                else:
                    for c in clean_concepts:
                        existing.concepts = _append_bounded(
                            existing.concepts, c, state.max_concepts_per_ws
                        )
            for al in clean_aliases:
                existing.aliases = _append_bounded(existing.aliases, al, state.max_aliases_per_ws)
            existing.priority = max(0.0, min(10.0, 0.65 * existing.priority + 0.35 * clamped_priority))
            for app in op.apps:
                if app:
                    existing.apps = _append_bounded(existing.apps, app, 6)
            for ref in valid_refs:
                existing.entity_refs = _append_bounded(existing.entity_refs, ref, 8)
            if op.evidence_id:
                existing.evidence_episode_ids = _append_bounded(
                    existing.evidence_episode_ids, op.evidence_id, state.max_evidence_per_ws
                )
            if op.snippet:
                existing.summary_snippets = _append_bounded(
                    existing.summary_snippets, op.snippet[:140], state.max_snippets_per_ws
                )
            for tok, weight in op.tokens:
                if tok:
                    existing.token_counts[tok] = existing.token_counts.get(tok, 0.0) + weight
            existing.token_counts = _trim_vocab(existing.token_counts, state.max_vocab_per_ws)
            existing.first_seen_ms = min(existing.first_seen_ms, op.ts_ms)
            existing.last_seen_ms = max(existing.last_seen_ms, op.ts_ms)
            existing.dictation_count += max(0, op.dictation_delta)
            existing.event_count += max(0, op.event_delta)
            existing.attention_blocked_count += max(0, op.attention_blocked_delta)

        if matched_proj is not None:
            matched_proj.evidence_workstream_ids = _append_bounded(
                matched_proj.evidence_workstream_ids, resolved_id, 16
            )
            matched_proj.last_seen_ms = max(matched_proj.last_seen_ms, op.ts_ms)
        state.last_active_workstream_id = resolved_id

    elif isinstance(op, TransitionWorkstreamOp):
        wid = state.resolve_workstream_id(op.workstream_id)
        ws = state.workstreams.get(wid)
        if ws is not None and op.new_state in WORKSTREAM_STATES:
            ws.state = op.new_state
            ws.last_seen_ms = max(ws.last_seen_ms, op.ts_ms)
            ws.priority = max(0.0, min(10.0, ws.priority + op.priority_delta))
            if op.evidence_id:
                ws.evidence_episode_ids = _append_bounded(
                    ws.evidence_episode_ids, op.evidence_id, state.max_evidence_per_ws
                )

    elif isinstance(op, MergeWorkstreamOp):
        _merge_workstreams(state, op.source_workstream_id, op.target_workstream_id, op.ts_ms)

    elif isinstance(op, UpsertOpenLoopOp):
        wid = state.resolve_workstream_id(op.workstream_id)
        if wid in state.workstreams:
            existing = state.open_loops.get(op.id)
            if existing is None:
                state.open_loops[op.id] = OpenLoop(
                    id=op.id,
                    workstream_id=wid,
                    summary=op.summary[:160],
                    state="open",
                    source=op.source,
                    created_ms=op.ts_ms,
                    updated_ms=op.ts_ms,
                    evidence_episode_ids=[op.evidence_id] if op.evidence_id else [],
                )
            else:
                existing.workstream_id = wid
                existing.summary = op.summary[:160] or existing.summary
                existing.state = "open"
                existing.updated_ms = max(existing.updated_ms, op.ts_ms)
                if op.evidence_id:
                    existing.evidence_episode_ids = _append_bounded(
                        existing.evidence_episode_ids, op.evidence_id, 4
                    )

    elif isinstance(op, ResolveOpenLoopOp):
        lp = state.open_loops.get(op.id)
        if lp is not None:
            lp.state = "resolved"
            lp.updated_ms = max(lp.updated_ms, op.ts_ms)

    elif isinstance(op, UpsertSoftwareMapOp):
        wid = state.resolve_workstream_id(op.workstream_id)
        if wid in state.workstreams:
            existing = state.software_map.get(op.key)
            if existing is None:
                state.software_map[op.key] = SoftwareMapEntry(
                    key=op.key,
                    app_name=op.app_name,
                    surface_pattern=op.surface_pattern,
                    workstream_id=wid,
                    hits=1,
                    last_seen_ms=op.ts_ms,
                )
            else:
                existing.workstream_id = wid
                existing.hits += 1
                existing.last_seen_ms = max(existing.last_seen_ms, op.ts_ms)

    elif isinstance(op, UpsertRuleOp):
        wid = state.resolve_workstream_id(op.target_workstream_id)
        if wid in state.workstreams and op.kind in RULE_KINDS:
            state.rules[op.id] = SwmRule(
                id=op.id,
                kind=op.kind,
                condition=op.condition,
                target_workstream_id=wid,
                confidence=max(0.0, min(1.0, op.confidence)),
                support=max(1, op.support),
                updated_ms=op.ts_ms,
            )

    elif isinstance(op, RecordTransitionOp):
        src = state.resolve_workstream_id(op.src_workstream_id)
        dst = state.resolve_workstream_id(op.dst_workstream_id)
        if (
            src != dst
            and src in state.workstreams
            and dst in state.workstreams
            and op.weight_delta > 0.0
        ):
            key = (src, dst)
            edge = state.transitions.get(key)
            if edge is None:
                state.transitions[key] = TransitionEdge(
                    src_workstream_id=src,
                    dst_workstream_id=dst,
                    weight=op.weight_delta,
                    count=1,
                    last_seen_ms=op.ts_ms,
                    app_counts={op.app_name: 1} if op.app_name else {},
                )
            else:
                edge.weight += op.weight_delta
                edge.count += 1
                edge.last_seen_ms = max(edge.last_seen_ms, op.ts_ms)
                if op.app_name:
                    edge.app_counts[op.app_name] = edge.app_counts.get(op.app_name, 0) + 1

    elif isinstance(op, CompactStateOp):
        _compact_state(state, op.now_ms)


def apply_patch(state: SwmState, patch: SwmPatch) -> SwmState:
    """Applies a typed `SwmPatch` deterministically to `state`."""
    for op in patch.ops:
        _apply_single_op(state, op)

    if (
        len(state.projects) > state.max_projects
        or len(state.themes) > state.max_themes
        or len(state.workstreams) > state.max_workstreams
        or len(state.entities) > state.max_entities
        or len(state.open_loops) > state.max_open_loops
        or len(state.software_map) > state.max_software_map
        or len(state.rules) > state.max_rules
    ):
        _compact_state(state, patch.ts_ms)

    state.version += 1
    return state


def verify_and_apply_patch(state: SwmState, patch: SwmPatch) -> tuple[SwmState, list[str]]:
    """Transactional verifier gate: guarantees invalid/hallucinated LLM ops cannot corrupt state."""
    candidate = copy.deepcopy(state)
    apply_patch(candidate, patch)
    errs = validate_swm_state(candidate)
    if not errs:
        return candidate, []

    safe_state = copy.deepcopy(state)
    rejected_errors: list[str] = []
    for op in patch.ops:
        trial = copy.deepcopy(safe_state)
        _apply_single_op(trial, op)
        if (
            len(trial.projects) > trial.max_projects
            or len(trial.themes) > trial.max_themes
            or len(trial.workstreams) > trial.max_workstreams
            or len(trial.entities) > trial.max_entities
            or len(trial.open_loops) > trial.max_open_loops
            or len(trial.software_map) > trial.max_software_map
            or len(trial.rules) > trial.max_rules
        ):
            _compact_state(trial, patch.ts_ms)
        trial_errs = validate_swm_state(trial)
        if not trial_errs:
            safe_state = trial
        else:
            rejected_errors.extend(trial_errs)
    safe_state.version += 1
    return safe_state, rejected_errors or errs


def validate_swm_state(state: SwmState) -> list[str]:
    """Verifies strict structural, hierarchical, referential, temporal, and compressive invariants."""
    errors: list[str] = []

    if len(state.projects) > state.max_projects:
        errors.append(f"projects exceed cap: {len(state.projects)} > {state.max_projects}")
    if len(state.themes) > state.max_themes:
        errors.append(f"themes exceed cap: {len(state.themes)} > {state.max_themes}")
    if len(state.workstreams) > state.max_workstreams:
        errors.append(f"workstreams exceed cap: {len(state.workstreams)} > {state.max_workstreams}")
    if len(state.entities) > state.max_entities:
        errors.append(f"entities exceed cap: {len(state.entities)} > {state.max_entities}")
    if len(state.open_loops) > state.max_open_loops:
        errors.append(f"open_loops exceed cap: {len(state.open_loops)} > {state.max_open_loops}")
    if len(state.software_map) > state.max_software_map:
        errors.append(
            f"software_map exceeds cap: {len(state.software_map)} > {state.max_software_map}"
        )
    if len(state.rules) > state.max_rules:
        errors.append(f"rules exceed cap: {len(state.rules)} > {state.max_rules}")

    for pid, proj in state.projects.items():
        if not proj.id or proj.id != pid:
            errors.append(f"project key mismatch: {pid!r} vs {proj.id!r}")
        if not proj.canonical_name.strip():
            errors.append(f"project {pid} has empty canonical_name")
        if proj.status not in PROJECT_STATUSES:
            errors.append(f"project {pid} has invalid status {proj.status!r}")
        if not (0.0 <= proj.priority <= 10.0):
            errors.append(f"project {pid} priority out of range: {proj.priority}")
        if len(proj.mission) > state.max_goal_chars:
            errors.append(f"project {pid} mission exceeds max_goal_chars")
        if proj.first_seen_ms > proj.last_seen_ms:
            errors.append(f"project {pid} has reversed timestamps")
        if not proj.pinned_by_user and not proj.evidence_workstream_ids:
            errors.append(f"unpinned project {pid} missing evidence workstreams")
        for wid in proj.evidence_workstream_ids:
            if wid not in state.workstreams:
                errors.append(f"project {pid} references missing workstream {wid!r}")

    for tid, theme in state.themes.items():
        if not theme.id or theme.id != tid:
            errors.append(f"theme key mismatch: {tid!r} vs {theme.id!r}")
        if not theme.name.strip():
            errors.append(f"theme {tid} has empty name")
        if theme.project_id not in state.projects:
            errors.append(f"theme {tid} references missing project {theme.project_id!r}")
        if theme.status not in WORKSTREAM_STATES:
            errors.append(f"theme {tid} has invalid status {theme.status!r}")
        if not (0.0 <= theme.priority <= 10.0):
            errors.append(f"theme {tid} priority out of range: {theme.priority}")
        if not theme.pinned_by_user and not theme.workstream_ids:
            errors.append(f"unpinned theme {tid} has no workstream_ids")
        for wid in theme.workstream_ids:
            if wid not in state.workstreams:
                errors.append(f"theme {tid} references missing workstream {wid!r}")

    for alias_id, target_id in state.alias_index.items():
        if target_id not in state.workstreams:
            errors.append(f"alias_index {alias_id!r} points to missing workstream {target_id!r}")
        if alias_id in state.workstreams:
            errors.append(f"alias_index key {alias_id!r} collides with live workstream")

    if (
        state.last_active_workstream_id is not None
        and state.last_active_workstream_id not in state.workstreams
    ):
        errors.append(
            f"last_active_workstream_id {state.last_active_workstream_id!r} missing from workstreams"
        )

    for eid, ent in state.entities.items():
        if not ent.id or ent.id != eid:
            errors.append(f"entity key mismatch: {eid!r} vs {ent.id!r}")
        if not ent.label.strip():
            errors.append(f"entity {eid} has empty label")
        if ent.kind not in ENTITY_KINDS:
            errors.append(f"entity {eid} has invalid kind {ent.kind!r}")
        if ent.first_seen_ms > ent.last_seen_ms:
            errors.append(f"entity {eid} has reversed timestamps")
        if ent.mention_count < 1:
            errors.append(f"entity {eid} has mention_count < 1")

    for wid, ws in state.workstreams.items():
        if not ws.id or ws.id != wid:
            errors.append(f"workstream key mismatch: {wid!r} vs {ws.id!r}")
        if not ws.label.strip():
            errors.append(f"workstream {wid} has empty label")
        if ws.state not in WORKSTREAM_STATES:
            errors.append(f"workstream {wid} has invalid state {ws.state!r}")
        if not (0.0 <= ws.priority <= 10.0):
            errors.append(f"workstream {wid} priority out of range: {ws.priority}")
        if ws.project_id is not None and ws.project_id not in state.projects:
            errors.append(f"workstream {wid} references missing project {ws.project_id!r}")
        if ws.theme_id is not None:
            if ws.theme_id not in state.themes:
                errors.append(f"workstream {wid} references missing theme {ws.theme_id!r}")
            elif ws.project_id is not None and state.themes[ws.theme_id].project_id != ws.project_id:
                errors.append(
                    f"workstream {wid} theme {ws.theme_id!r} belongs to a different project"
                )
        if len(ws.goal) > state.max_goal_chars:
            errors.append(f"workstream {wid} goal exceeds max_goal_chars")
        if len(ws.concepts) > state.max_concepts_per_ws:
            errors.append(f"workstream {wid} concepts exceed max_concepts_per_ws")
        if len(ws.aliases) > state.max_aliases_per_ws:
            errors.append(f"workstream {wid} aliases exceed max_aliases_per_ws")
        if ws.first_seen_ms > ws.last_seen_ms:
            errors.append(f"workstream {wid} has reversed timestamps")
        if not ws.evidence_episode_ids:
            errors.append(f"workstream {wid} missing evidence grounding")
        if len(ws.evidence_episode_ids) > state.max_evidence_per_ws:
            errors.append(f"workstream {wid} exceeds max_evidence_per_ws")
        if len(ws.summary_snippets) > state.max_snippets_per_ws:
            errors.append(f"workstream {wid} exceeds max_snippets_per_ws")
        if len(ws.token_counts) > state.max_vocab_per_ws:
            errors.append(f"workstream {wid} exceeds max_vocab_per_ws")
        for ref in ws.entity_refs:
            if ref not in state.entities:
                errors.append(f"workstream {wid} references missing entity {ref!r}")

    for lid, lp in state.open_loops.items():
        if not lp.id or lp.id != lid:
            errors.append(f"open_loop key mismatch: {lid!r}")
        if lp.state not in OPEN_LOOP_STATES:
            errors.append(f"open_loop {lid} has invalid state {lp.state!r}")
        if lp.workstream_id not in state.workstreams:
            errors.append(f"open_loop {lid} references missing workstream {lp.workstream_id!r}")
        if lp.created_ms > lp.updated_ms:
            errors.append(f"open_loop {lid} has reversed timestamps")
        if not lp.evidence_episode_ids:
            errors.append(f"open_loop {lid} missing evidence")

    for mk, entry in state.software_map.items():
        if entry.key != mk:
            errors.append(f"software_map key mismatch: {mk!r}")
        if entry.workstream_id not in state.workstreams:
            errors.append(
                f"software_map {mk} references missing workstream {entry.workstream_id!r}"
            )
        if entry.hits < 1:
            errors.append(f"software_map {mk} has hits < 1")

    for rid, rule in state.rules.items():
        if rule.id != rid:
            errors.append(f"rule key mismatch: {rid!r}")
        if rule.kind not in RULE_KINDS:
            errors.append(f"rule {rid} has invalid kind {rule.kind!r}")
        if rule.target_workstream_id not in state.workstreams:
            errors.append(
                f"rule {rid} references missing target workstream {rule.target_workstream_id!r}"
            )
        if not (0.0 <= rule.confidence <= 1.0):
            errors.append(f"rule {rid} confidence out of range: {rule.confidence}")
        if rule.support < 1:
            errors.append(f"rule {rid} support < 1")

    for (src, dst), edge in state.transitions.items():
        if src == dst:
            errors.append(f"self-loop transition edge on {src!r}")
        if src not in state.workstreams or dst not in state.workstreams:
            errors.append(f"dangling transition edge {src!r} -> {dst!r}")
        if edge.weight <= 0.0 or edge.count < 1:
            errors.append(f"invalid transition edge weights on {src!r} -> {dst!r}")

    return errors


def serialize_swm_state_compact(state: SwmState) -> str:
    """Canonical compact JSON serialization of the full 3-tier SWM state for honest token counts."""
    payload = {
        "v": state.version,
        "rc": state.rollup_count,
        "cur": state.last_active_workstream_id,
        "proj": [
            {
                "id": p.id,
                "n": p.canonical_name,
                "m": p.mission,
                "s": p.status,
                "pr": round(p.priority, 2),
                "al": p.workspace_aliases,
                "pin": p.pinned_by_user,
                "ws": p.evidence_workstream_ids,
            }
            for p in sorted(state.projects.values(), key=lambda x: x.id)
        ],
        "th": [
            {
                "id": t.id,
                "p": t.project_id,
                "n": t.name,
                "sm": t.summary,
                "s": t.status,
                "pr": round(t.priority, 2),
                "ws": t.workstream_ids,
                "c": t.concepts,
            }
            for t in sorted(state.themes.values(), key=lambda x: x.id)
        ],
        "ws": [
            {
                "id": ws.id,
                "l": ws.label,
                "p": ws.project,
                "pid": ws.project_id,
                "tid": ws.theme_id,
                "s": ws.state,
                "pr": round(ws.priority, 2),
                "g": ws.goal,
                "c": ws.concepts,
                "a": ws.apps,
                "e": ws.entity_refs,
                "sn": ws.summary_snippets,
                "tk": sorted(ws.token_counts.keys()),
                "ls": ws.last_seen_ms,
            }
            for ws in sorted(state.workstreams.values(), key=lambda w: w.id)
        ],
        "ent": [
            {"id": e.id, "k": e.kind, "l": e.label, "n": e.mention_count}
            for e in sorted(state.entities.values(), key=lambda x: x.id)
        ],
        "ol": [
            {"id": lp.id, "ws": lp.workstream_id, "s": lp.state, "txt": lp.summary}
            for lp in sorted(state.open_loops.values(), key=lambda x: x.id)
            if lp.state == "open"
        ],
        "sm": [
            {"k": m.key, "ws": m.workstream_id, "n": m.hits}
            for m in sorted(state.software_map.values(), key=lambda x: x.key)
        ],
        "r": [
            {
                "id": r.id,
                "k": r.kind,
                "c": r.condition,
                "t": r.target_workstream_id,
                "cf": round(r.confidence, 2),
            }
            for r in sorted(state.rules.values(), key=lambda x: x.id)
        ],
    }
    return json.dumps(payload, separators=(",", ":"), ensure_ascii=False)


def render_executive_brief(state: SwmState, max_projects: int = 5, max_themes_per_proj: int = 5) -> str:
    """Renders a crisp, human-readable 3-tier executive brief directly from `SwmState`."""
    if not state.projects:
        return "(No high-level projects rolled up yet.)"

    lines: list[str] = []
    ordered_projects = sorted(
        state.projects.values(),
        key=lambda p: (
            1 if p.status == "active" else 0,
            sum(
                state.workstreams[w].dictation_count
                for w in p.evidence_workstream_ids
                if w in state.workstreams
            ),
            p.priority,
            p.last_seen_ms,
        ),
        reverse=True,
    )[:max_projects]

    for proj in ordered_projects:
        pin_tag = " [pinned]" if proj.pinned_by_user else ""
        alias_tag = f" (aliases: {', '.join(proj.workspace_aliases)})" if proj.workspace_aliases else ""
        lines.append(f"## {proj.canonical_name}{pin_tag}{alias_tag}")
        if proj.mission:
            lines.append(f"   {proj.mission}")

        proj_themes = sorted(
            (t for t in state.themes.values() if t.project_id == proj.id),
            key=lambda t: (
                sum(
                    state.workstreams[w].dictation_count
                    for w in t.workstream_ids
                    if w in state.workstreams
                ),
                t.priority,
                t.updated_ms,
            ),
            reverse=True,
        )[:max_themes_per_proj]

        for theme in proj_themes:
            child_count = len(theme.workstream_ids)
            lines.append(f"   - [{theme.status}] {theme.name} ({child_count} threads)")
            if theme.summary:
                lines.append(f"     {theme.summary}")
            # Show top 1–2 highest-signal deduplicated open loops inside this theme
            seen_loop_texts: set[str] = set()
            theme_loops: list[str] = []
            for lp in state.open_loops.values():
                if (
                    lp.state == "open"
                    and lp.workstream_id in theme.workstream_ids
                    and lp.source in {"llm_swm", "attention_queue", "transcript_flag"}
                ):
                    norm_txt = lp.summary.strip().lower()
                    if norm_txt and norm_txt not in seen_loop_texts:
                        seen_loop_texts.add(norm_txt)
                        theme_loops.append(lp.summary.strip())
                        if len(theme_loops) >= 2:
                            break
            for loop_txt in theme_loops:
                lines.append(f"     * Open loop: {loop_txt}")
        lines.append("")

    return "\n".join(lines).strip()
