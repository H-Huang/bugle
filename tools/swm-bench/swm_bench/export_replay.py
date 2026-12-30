"""Read-only exporter from Bugle's SQLite `memory.db` to a frozen causal replay JSONL."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import sqlite3
from typing import Any

from .schema import (
    ReplayAttentionEvent,
    ReplayDataset,
    ReplayEpisode,
    ReplayEvent,
    ReplayTranscriptSession,
)


def default_memory_db_path() -> Path:
    system = platform.system()
    if system == "Darwin":
        return Path.home() / "Library" / "Application Support" / "bugle" / "dashcam" / "memory.db"
    if system == "Windows":
        appdata = os.environ.get("APPDATA") or str(Path.home() / "AppData" / "Roaming")
        return Path(appdata) / "bugle" / "dashcam" / "memory.db"
    xdg = os.environ.get("XDG_CONFIG_HOME") or str(Path.home() / ".config")
    return Path(xdg) / "bugle" / "dashcam" / "memory.db"


def default_replay_dir() -> Path:
    system = platform.system()
    if system == "Darwin":
        return Path.home() / "Library" / "Caches" / "bugle" / "swm-bench"
    if system == "Windows":
        local_app = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
        return Path(local_app) / "bugle" / "swm-bench"
    xdg = os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
    return Path(xdg) / "bugle" / "swm-bench"


def _table_exists(conn: sqlite3.Connection, table: str) -> bool:
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name = ?",
        (table,),
    ).fetchone()
    return row is not None


def _table_columns(conn: sqlite3.Connection, table: str) -> set[str]:
    return {r[1] for r in conn.execute(f"PRAGMA table_info({table})").fetchall()}


def _safe_json_list(raw: str | None) -> list[Any]:
    if not raw:
        return []
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, list) else []
    except json.JSONDecodeError:
        return []


def _safe_json_dict(raw: str | None) -> dict[str, Any]:
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else {}
    except json.JSONDecodeError:
        return {}


def load_dataset_from_sqlite(
    db_path: Path,
    since_ms: int | None = None,
    until_ms: int | None = None,
) -> ReplayDataset:
    """Opens Bugle's `memory.db` strictly read-only and loads chronologically ordered traces."""
    if not db_path.exists():
        raise FileNotFoundError(f"Bugle memory.db not found at {db_path}")

    uri = f"file:{db_path.resolve()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    conn.row_factory = sqlite3.Row
    try:
        episodes: list[ReplayEpisode] = []
        if _table_exists(conn, "work_episodes") and _table_exists(conn, "work_events"):
            ep_clauses: list[str] = []
            ep_params: list[Any] = []
            if since_ms is not None:
                ep_clauses.append("ended_at_ms >= ?")
                ep_params.append(since_ms)
            if until_ms is not None:
                ep_clauses.append("started_at_ms <= ?")
                ep_params.append(until_ms)
            where_sql = f"WHERE {' AND '.join(ep_clauses)}" if ep_clauses else ""

            ep_rows = conn.execute(
                f"""
                SELECT id, started_at_ms, ended_at_ms, workspace_project, primary_app,
                       apps_json, title, event_count, dictation_count, ask_count,
                       friction_count, flag_count
                FROM work_episodes
                {where_sql}
                ORDER BY started_at_ms ASC, id ASC
                """,
                ep_params,
            ).fetchall()

            ev_cols = _table_columns(conn, "work_events")
            url_path_expr = "url_path" if "url_path" in ev_cols else "NULL AS url_path"

            events_by_ep: dict[str, list[ReplayEvent]] = {}
            ev_rows = conn.execute(
                f"""
                SELECT id, episode_id, seq, ts_ms, kind, source, app_name, window_title,
                       context_label, url_domain, {url_path_expr}, trigger_action, summary,
                       metadata_json
                FROM work_events
                ORDER BY ts_ms ASC, seq ASC
                """
            ).fetchall()
            for r in ev_rows:
                ev = ReplayEvent(
                    id=r["id"],
                    episode_id=r["episode_id"],
                    seq=int(r["seq"]),
                    ts_ms=int(r["ts_ms"]),
                    kind=r["kind"],
                    source=r["source"] or "",
                    app_name=r["app_name"] or "Unknown",
                    window_title=r["window_title"],
                    context_label=r["context_label"],
                    url_domain=r["url_domain"],
                    url_path=r["url_path"],
                    trigger_action=r["trigger_action"],
                    summary=r["summary"] or "",
                    metadata=_safe_json_dict(r["metadata_json"]),
                )
                events_by_ep.setdefault(ev.episode_id, []).append(ev)

            for r in ep_rows:
                ep_events = events_by_ep.get(r["id"], [])
                episodes.append(
                    ReplayEpisode(
                        id=r["id"],
                        started_at_ms=int(r["started_at_ms"]),
                        ended_at_ms=int(r["ended_at_ms"]),
                        workspace_project=r["workspace_project"],
                        primary_app=r["primary_app"] or "Unknown",
                        apps=[str(a) for a in _safe_json_list(r["apps_json"])],
                        title=r["title"] or "",
                        event_count=int(r["event_count"]),
                        dictation_count=int(r["dictation_count"]),
                        ask_count=int(r["ask_count"]),
                        friction_count=int(r["friction_count"]),
                        flag_count=int(r["flag_count"]),
                        events=ep_events,
                    )
                )

        transcripts: list[ReplayTranscriptSession] = []
        if _table_exists(conn, "transcript_sessions"):
            tr_rows = conn.execute(
                """
                SELECT id, title, source_kind, context_label, started_at_ms, ended_at_ms,
                       duration_secs, word_count, speakers_json, preview_text, flagged_json
                FROM transcript_sessions
                ORDER BY started_at_ms ASC, id ASC
                """
            ).fetchall()
            for r in tr_rows:
                s_ms = int(r["started_at_ms"])
                e_ms = int(r["ended_at_ms"])
                if since_ms is not None and e_ms < since_ms:
                    continue
                if until_ms is not None and s_ms > until_ms:
                    continue
                flagged_raw = _safe_json_list(r["flagged_json"])
                flagged_excerpts = []
                for item in flagged_raw:
                    if isinstance(item, dict):
                        txt = str(item.get("text") or item.get("excerpt") or "").strip()
                        if txt:
                            flagged_excerpts.append(txt[:240])
                    elif isinstance(item, str) and item.strip():
                        flagged_excerpts.append(item.strip()[:240])
                transcripts.append(
                    ReplayTranscriptSession(
                        id=r["id"],
                        title=r["title"] or "",
                        source_kind=r["source_kind"] or "meeting",
                        context_label=r["context_label"],
                        started_at_ms=s_ms,
                        ended_at_ms=e_ms,
                        duration_secs=int(r["duration_secs"] or 0),
                        word_count=int(r["word_count"] or 0),
                        speakers=[str(s) for s in _safe_json_list(r["speakers_json"])],
                        preview_text=r["preview_text"] or "",
                        flagged_excerpts=flagged_excerpts,
                    )
                )

        attention_events: list[ReplayAttentionEvent] = []
        if _table_exists(conn, "attention_events"):
            att_rows = conn.execute(
                """
                SELECT id, ts_ms, action, item_id, dedupe_key, source_label, priority,
                       reason, title, preview, detail
                FROM attention_events
                ORDER BY ts_ms ASC, id ASC
                """
            ).fetchall()
            for r in att_rows:
                ts_ms = int(r["ts_ms"])
                if since_ms is not None and ts_ms < since_ms:
                    continue
                if until_ms is not None and ts_ms > until_ms:
                    continue
                attention_events.append(
                    ReplayAttentionEvent(
                        id=r["id"],
                        ts_ms=ts_ms,
                        action=r["action"],
                        item_id=r["item_id"],
                        dedupe_key=r["dedupe_key"] or "",
                        source_label=r["source_label"] or "",
                        priority=r["priority"] or "ready",
                        reason=r["reason"] or "",
                        title=r["title"] or "",
                        preview=r["preview"] or "",
                        detail=r["detail"],
                    )
                )

        return ReplayDataset(
            episodes=episodes,
            transcripts=transcripts,
            attention_events=attention_events,
        )
    finally:
        conn.close()


def write_replay_jsonl(dataset: ReplayDataset, out_path: Path) -> dict[str, Any]:
    """Writes a frozen, chronologically ordered JSONL replay + sidecar manifest."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    records: list[tuple[int, dict[str, Any]]] = []
    for ep in dataset.episodes:
        records.append((ep.ended_at_ms, ep.to_dict()))
    for tr in dataset.transcripts:
        records.append((tr.ended_at_ms, tr.to_dict()))
    for att in dataset.attention_events:
        records.append((att.ts_ms, att.to_dict()))
    records.sort(key=lambda pair: pair[0])

    hasher = hashlib.sha256()
    with out_path.open("w", encoding="utf-8") as f:
        for _, payload in records:
            line = json.dumps(payload, ensure_ascii=False, sort_keys=True) + "\n"
            hasher.update(line.encode("utf-8"))
            f.write(line)

    all_ts = [ts for ts, _ in records]
    manifest = {
        "schemaVersion": 1,
        "exportedAtUtc": datetime.now(timezone.utc).isoformat(),
        "replayPath": str(out_path),
        "sha256": hasher.hexdigest(),
        "episodeCount": len(dataset.episodes),
        "eventCount": sum(len(ep.events) for ep in dataset.episodes),
        "transcriptSessionCount": len(dataset.transcripts),
        "attentionEventCount": len(dataset.attention_events),
        "firstTsMs": min(all_ts) if all_ts else None,
        "lastTsMs": max(all_ts) if all_ts else None,
    }
    manifest_path = out_path.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def load_replay_jsonl(path: Path) -> ReplayDataset:
    episodes: list[ReplayEpisode] = []
    transcripts: list[ReplayTranscriptSession] = []
    attention_events: list[ReplayAttentionEvent] = []
    with path.open("r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line:
                continue
            row = json.loads(line)
            rtype = row.get("recordType", "episode")
            if rtype == "episode":
                episodes.append(ReplayEpisode.from_dict(row))
            elif rtype == "transcript_session":
                transcripts.append(ReplayTranscriptSession.from_dict(row))
            elif rtype == "attention_event":
                attention_events.append(ReplayAttentionEvent.from_dict(row))
    episodes.sort(key=lambda e: (e.started_at_ms, e.id))
    transcripts.sort(key=lambda t: (t.started_at_ms, t.id))
    attention_events.sort(key=lambda a: (a.ts_ms, a.id))
    return ReplayDataset(
        episodes=episodes,
        transcripts=transcripts,
        attention_events=attention_events,
    )
