"""Strongly-typed replay dataset contract and universal WorldModelAgent protocol."""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any, Protocol


_WS_RE = re.compile(r"\s+")
_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")


def estimate_tokens(text: str) -> int:
    """Fast, deterministic token estimate (~4 chars/token, matching BPE averages)."""
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


def normalize_slug(raw: str) -> str:
    cleaned = _NON_ALNUM_RE.sub("-", raw.strip().lower()).strip("-")
    return cleaned or "unknown"


def extract_thread_label(
    app_name: str,
    context_label: str | None,
    window_title: str | None,
    url_path: str | None,
    url_domain: str | None,
) -> str:
    """Domain-agnostic extraction of a thread/surface label from a raw Bugle event."""
    if context_label and context_label.strip():
        label = _WS_RE.sub(" ", context_label.strip())
        # Structured multi-part labels like "repo / branch · Thread Title" -> keep the thread leaf
        if " · " in label:
            parts = [p.strip() for p in label.split(" · ") if p.strip()]
            if len(parts) >= 2:
                return parts[-1]
        if " | " in label:
            parts = [p.strip() for p in label.split(" | ") if p.strip()]
            if parts:
                return parts[0]
        return label
    if url_path and url_path.strip():
        return url_path.strip()
    if window_title and window_title.strip():
        title = _WS_RE.sub(" ", window_title.strip())
        # Drop leading status glyphs such as "● Orca"
        title = title.lstrip("●•* ").strip()
        if title and title.lower() != app_name.strip().lower():
            return title
    if url_domain and url_domain.strip():
        return url_domain.strip().lower()
    return app_name.strip() or "Unknown"


def canonical_workstream_key(
    workspace_project: str | None,
    app_name: str,
    context_label: str | None = None,
    window_title: str | None = None,
    url_path: str | None = None,
    url_domain: str | None = None,
) -> tuple[str, str]:
    """Returns `(workstream_id, display_label)` for any user's multi-app work event.

    Completely domain-agnostic: groups by `(project_or_app, thread_surface)` without
    hardcoding any repository, company, or app-specific nouns.
    """
    proj = (workspace_project or "").strip()
    app = (app_name or "Unknown").strip()
    thread = extract_thread_label(app, context_label, window_title, url_path, url_domain)

    # Avoid degenerate project == app duplicates like "Orca :: Orca"
    scope = proj if (proj and proj.lower() not in {"(none)", "none", "unknown"}) else app
    if thread.lower() == scope.lower():
        ws_id = normalize_slug(scope)
        return ws_id, scope

    # If scope is an IDE/workspace project and thread carries the branch prefix, keep both clean.
    ws_id = f"{normalize_slug(scope)}::{normalize_slug(thread)}"
    return ws_id, f"{scope} · {thread}"


@dataclass(frozen=True)
class ReplayEvent:
    id: str
    episode_id: str
    seq: int
    ts_ms: int
    kind: str
    source: str
    app_name: str
    window_title: str | None = None
    context_label: str | None = None
    url_domain: str | None = None
    url_path: str | None = None
    trigger_action: str | None = None
    summary: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "episodeId": self.episode_id,
            "seq": self.seq,
            "tsMs": self.ts_ms,
            "kind": self.kind,
            "source": self.source,
            "appName": self.app_name,
            "windowTitle": self.window_title,
            "contextLabel": self.context_label,
            "urlDomain": self.url_domain,
            "urlPath": self.url_path,
            "triggerAction": self.trigger_action,
            "summary": self.summary,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ReplayEvent:
        return cls(
            id=str(d["id"]),
            episode_id=str(d["episodeId"]),
            seq=int(d.get("seq", 0)),
            ts_ms=int(d["tsMs"]),
            kind=str(d["kind"]),
            source=str(d.get("source", "")),
            app_name=str(d.get("appName", "Unknown")),
            window_title=d.get("windowTitle"),
            context_label=d.get("contextLabel"),
            url_domain=d.get("urlDomain"),
            url_path=d.get("urlPath"),
            trigger_action=d.get("triggerAction"),
            summary=str(d.get("summary", "")),
            metadata=dict(d.get("metadata") or {}),
        )


@dataclass(frozen=True)
class ReplayEpisode:
    id: str
    started_at_ms: int
    ended_at_ms: int
    workspace_project: str | None
    primary_app: str
    apps: list[str]
    title: str
    event_count: int
    dictation_count: int
    ask_count: int
    friction_count: int
    flag_count: int
    events: list[ReplayEvent] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "recordType": "episode",
            "id": self.id,
            "startedAtMs": self.started_at_ms,
            "endedAtMs": self.ended_at_ms,
            "workspaceProject": self.workspace_project,
            "primaryApp": self.primary_app,
            "apps": list(self.apps),
            "title": self.title,
            "eventCount": self.event_count,
            "dictationCount": self.dictation_count,
            "askCount": self.ask_count,
            "frictionCount": self.friction_count,
            "flagCount": self.flag_count,
            "events": [e.to_dict() for e in self.events],
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ReplayEpisode:
        return cls(
            id=str(d["id"]),
            started_at_ms=int(d["startedAtMs"]),
            ended_at_ms=int(d["endedAtMs"]),
            workspace_project=d.get("workspaceProject"),
            primary_app=str(d.get("primaryApp", "Unknown")),
            apps=list(d.get("apps") or []),
            title=str(d.get("title", "")),
            event_count=int(d.get("eventCount", 0)),
            dictation_count=int(d.get("dictationCount", 0)),
            ask_count=int(d.get("askCount", 0)),
            friction_count=int(d.get("frictionCount", 0)),
            flag_count=int(d.get("flagCount", 0)),
            events=[ReplayEvent.from_dict(ev) for ev in (d.get("events") or [])],
        )


@dataclass(frozen=True)
class ReplayTranscriptSession:
    id: str
    title: str
    source_kind: str
    context_label: str | None
    started_at_ms: int
    ended_at_ms: int
    duration_secs: int
    word_count: int
    speakers: list[str]
    preview_text: str
    flagged_excerpts: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "recordType": "transcript_session",
            "id": self.id,
            "title": self.title,
            "sourceKind": self.source_kind,
            "contextLabel": self.context_label,
            "startedAtMs": self.started_at_ms,
            "endedAtMs": self.ended_at_ms,
            "durationSecs": self.duration_secs,
            "wordCount": self.word_count,
            "speakers": list(self.speakers),
            "previewText": self.preview_text,
            "flaggedExcerpts": list(self.flagged_excerpts),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ReplayTranscriptSession:
        return cls(
            id=str(d["id"]),
            title=str(d.get("title", "")),
            source_kind=str(d.get("sourceKind", "meeting")),
            context_label=d.get("contextLabel"),
            started_at_ms=int(d["startedAtMs"]),
            ended_at_ms=int(d["endedAtMs"]),
            duration_secs=int(d.get("durationSecs", 0)),
            word_count=int(d.get("wordCount", 0)),
            speakers=list(d.get("speakers") or []),
            preview_text=str(d.get("previewText", "")),
            flagged_excerpts=list(d.get("flaggedExcerpts") or []),
        )


@dataclass(frozen=True)
class ReplayAttentionEvent:
    id: str
    ts_ms: int
    action: str
    item_id: str
    dedupe_key: str
    source_label: str
    priority: str
    reason: str
    title: str
    preview: str
    detail: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "recordType": "attention_event",
            "id": self.id,
            "tsMs": self.ts_ms,
            "action": self.action,
            "itemId": self.item_id,
            "dedupeKey": self.dedupe_key,
            "sourceLabel": self.source_label,
            "priority": self.priority,
            "reason": self.reason,
            "title": self.title,
            "preview": self.preview,
            "detail": self.detail,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ReplayAttentionEvent:
        return cls(
            id=str(d["id"]),
            ts_ms=int(d["tsMs"]),
            action=str(d["action"]),
            item_id=str(d["itemId"]),
            dedupe_key=str(d.get("dedupeKey", "")),
            source_label=str(d.get("sourceLabel", "")),
            priority=str(d.get("priority", "ready")),
            reason=str(d.get("reason", "")),
            title=str(d.get("title", "")),
            preview=str(d.get("preview", "")),
            detail=d.get("detail"),
        )


@dataclass
class ReplayDataset:
    episodes: list[ReplayEpisode]
    transcripts: list[ReplayTranscriptSession] = field(default_factory=list)
    attention_events: list[ReplayAttentionEvent] = field(default_factory=list)


@dataclass(frozen=True)
class RankedWorkstream:
    workstream_id: str
    label: str
    score: float
    state: str = "active"
    rationale: str = ""


@dataclass(frozen=True)
class ContextRetrievalResult:
    candidate_workstream_ids: list[str]
    context_text: str
    context_tokens: int


@dataclass(frozen=True)
class MemoryStats:
    memory_tokens: int
    workstream_count: int
    entity_count: int
    rule_count: int
    schema_valid: bool
    schema_errors: list[str] = field(default_factory=list)


class WorldModelAgent(Protocol):
    """Uniform interface implemented by B0..B3 so every memory architecture races fairly."""

    name: str

    def reset(self) -> None: ...

    def observe_episode(self, episode: ReplayEpisode) -> None: ...

    def observe_transcript(self, session: ReplayTranscriptSession) -> None: ...

    def observe_attention(self, event: ReplayAttentionEvent) -> None: ...

    def rank_workstreams(self, now_ms: int, top_k: int = 10) -> list[RankedWorkstream]: ...

    def predict_next(
        self,
        current_workstream_id: str,
        current_app: str,
        recent_text: str,
        now_ms: int,
        top_k: int = 5,
    ) -> list[str]: ...

    def contextualize(
        self,
        prompt: str,
        app_name: str | None,
        now_ms: int,
        top_k: int = 5,
    ) -> ContextRetrievalResult: ...

    def memory_stats(self) -> MemoryStats: ...
