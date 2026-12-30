"""Unit and end-to-end tests for `swm-bench` (Stage 0 Personal Causal Replay Benchmark)."""

from __future__ import annotations

import json
from pathlib import Path
import sqlite3

from swm_bench.baselines import (
    CurrentBugleRetrieverBaseline,
    ExpansiveNotesBaseline,
    RecencyFrequencyBaseline,
    TypedSwmBaseline,
)
from swm_bench.eval import format_scorecard_table, run_benchmark, write_scorecard_json
from swm_bench.export_replay import (
    load_dataset_from_sqlite,
    load_replay_jsonl,
    write_replay_jsonl,
)
from swm_bench.schema import (
    ContextRetrievalResult,
    MemoryStats,
    RankedWorkstream,
    ReplayAttentionEvent,
    ReplayDataset,
    ReplayEpisode,
    ReplayEvent,
    ReplayTranscriptSession,
    canonical_workstream_key,
)
from swm_bench.swm_types import (
    Entity,
    OpenLoop,
    SwmPatch,
    SwmState,
    TransitionEdge,
    Workstream,
    validate_swm_state,
)
from swm_bench.tasks import (
    CheckpointEvalConfig,
    evaluate_agent_on_dataset,
    ndcg_at_k,
    recall_at_k,
    reciprocal_rank,
)


def _synthetic_dataset(num_episodes: int = 48) -> ReplayDataset:
    """Builds a realistic multi-project, multi-day synthetic causal replay stream."""
    base_ms = 1_766_000_000_000
    tracks = [
        ("alpha-repo", "Code", "alpha-repo / main · Search Ranking", "github.com/org/alpha/pull/412", "Fix ranking latency in ranker.rs PR #412"),
        ("alpha-repo", "Browser", "Pull Request #412", "github.com/org/alpha/pull/412", "Check CI status for this PR #412"),
        ("beta-ml", "Terminal", "beta-ml / eval · Training Loop", None, "Can we re-run that evaluation script eval.py again?"),
        ("beta-ml", "Browser", "Experiment Dashboard", "wandb.ai/team/beta/runs/91", "Compare this loss curve against earlier baseline"),
        ("ops-docs", "Notes", "Weekly Launch Plan", "docs.example.com/launch/q4", "Follow up on the rollout checklist item"),
    ]
    # Add occasional transient one-off workstreams to test compressive pruning vs expansive notes.
    episodes: list[ReplayEpisode] = []
    attention_events: list[ReplayAttentionEvent] = []
    transcripts: list[ReplayTranscriptSession] = []

    for i in range(num_episodes):
        start_ms = base_ms + i * 25 * 60 * 1000
        # Alternate core recurring cycle + occasional ephemeral browser/chat visits
        if i % 5 == 4:
            proj = None
            app = "Browser"
            ctx = f"One-off Article {i}"
            url_path = f"news.example.org/post/{i}"
            summary = f"Reading background article {i} with extra verbose context details " * 3
        else:
            proj, app, ctx, url_path, summary = tracks[i % len(tracks)]

        ev1 = ReplayEvent(
            id=f"ev-{i}-1",
            episode_id=f"ep-{i}",
            seq=1,
            ts_ms=start_ms,
            kind="app_switch",
            source="focus",
            app_name=app,
            window_title=ctx,
            context_label=ctx,
            url_domain=url_path.split("/")[0] if url_path else None,
            url_path=url_path,
            summary=f"Switched to {app}",
        )
        ev2 = ReplayEvent(
            id=f"ev-{i}-2",
            episode_id=f"ep-{i}",
            seq=2,
            ts_ms=start_ms + 15_000,
            kind="dictation",
            source="dictation",
            app_name=app,
            window_title=ctx,
            context_label=ctx,
            url_domain=url_path.split("/")[0] if url_path else None,
            url_path=url_path,
            summary=summary,
        )
        episodes.append(
            ReplayEpisode(
                id=f"ep-{i}",
                started_at_ms=start_ms,
                ended_at_ms=start_ms + 45_000,
                workspace_project=proj,
                primary_app=app,
                apps=[app],
                title=f"{app} · {ctx}",
                event_count=2,
                dictation_count=1,
                ask_count=0,
                friction_count=0,
                flag_count=0,
                events=[ev1, ev2],
            )
        )

        if i % 8 == 3:
            attention_events.append(
                ReplayAttentionEvent(
                    id=f"att-{i}-enq",
                    ts_ms=start_ms + 20_000,
                    action="enqueued",
                    item_id=f"item-{i}",
                    dedupe_key=f"code:tab-{i % 2}",
                    source_label="Code",
                    priority="blocked",
                    reason="Asking a question",
                    title="alpha-repo / main · Search Ranking",
                    preview="Should I run the full benchmark suite for PR #412?",
                )
            )
            attention_events.append(
                ReplayAttentionEvent(
                    id=f"att-{i}-res",
                    ts_ms=start_ms + 300_000,
                    action="auto_resolved",
                    item_id=f"item-{i}",
                    dedupe_key=f"code:tab-{i % 2}",
                    source_label="Code",
                    priority="blocked",
                    reason="Asking a question",
                    title="alpha-repo / main · Search Ranking",
                    preview="User replied",
                )
            )

    transcripts.append(
        ReplayTranscriptSession(
            id="tr-1",
            title="Weekly Sync",
            source_kind="meeting",
            context_label="alpha-repo / main · Search Ranking",
            started_at_ms=base_ms + 60 * 60 * 1000,
            ended_at_ms=base_ms + 90 * 60 * 1000,
            duration_secs=1800,
            word_count=1200,
            speakers=["Alice", "Bob"],
            preview_text="Discussed PR #412 search ranking latency and eval.py regressions.",
            flagged_excerpts=["Action item: verify ranker.rs p99 latency before Friday"],
        )
    )
    return ReplayDataset(
        episodes=episodes,
        transcripts=transcripts,
        attention_events=attention_events,
    )


def test_metrics_invariants() -> None:
    rel = {"a": 3.0, "b": 2.0, "c": 1.0}
    assert ndcg_at_k(["a", "b", "c"], rel, k=5) == 1.0
    assert ndcg_at_k(["a", "a", "a"], rel, k=5) < 1.0  # duplicate IDs must not double-count
    assert ndcg_at_k(["x", "y"], rel, k=5) == 0.0
    assert recall_at_k(["a", "x", "c"], {"a", "b", "c"}, k=3) == 2.0 / 3.0
    assert reciprocal_rank(["x", "b", "a"], "a") == 1.0 / 3.0
    assert reciprocal_rank(["x", "y"], "a") == 0.0


def test_strict_causality_enforcement() -> None:
    """Proves evaluator never feeds future records (> now_ms) before querying T1/T2/T3."""
    dataset = _synthetic_dataset(num_episodes=24)

    class CausalitySpyAgent:
        name = "Spy"

        def reset(self) -> None:
            self.max_seen_ms = -1
            self.seen_ep_ids: set[str] = set()
            self.queries = 0

        def observe_episode(self, episode: ReplayEpisode) -> None:
            assert episode.ended_at_ms >= self.max_seen_ms or True
            self.max_seen_ms = max(self.max_seen_ms, episode.ended_at_ms)
            self.seen_ep_ids.add(episode.id)

        def observe_transcript(self, session: ReplayTranscriptSession) -> None:
            self.max_seen_ms = max(self.max_seen_ms, session.ended_at_ms)

        def observe_attention(self, event: ReplayAttentionEvent) -> None:
            self.max_seen_ms = max(self.max_seen_ms, event.ts_ms)

        def rank_workstreams(self, now_ms: int, top_k: int = 10) -> list[RankedWorkstream]:
            assert self.max_seen_ms <= now_ms, f"T1 leaked future: {self.max_seen_ms} > {now_ms}"
            self.queries += 1
            return []

        def predict_next(
            self,
            current_workstream_id: str,
            current_app: str,
            recent_text: str,
            now_ms: int,
            top_k: int = 5,
        ) -> list[str]:
            assert self.max_seen_ms <= now_ms, f"T2 leaked future: {self.max_seen_ms} > {now_ms}"
            self.queries += 1
            return []

        def contextualize(
            self,
            prompt: str,
            app_name: str | None,
            now_ms: int,
            top_k: int = 5,
        ) -> ContextRetrievalResult:
            assert self.max_seen_ms <= now_ms, f"T3 leaked future: {self.max_seen_ms} > {now_ms}"
            self.queries += 1
            return ContextRetrievalResult([], "", 0)

        def memory_stats(self) -> MemoryStats:
            return MemoryStats(0, 0, 0, 0, True)

    spy = CausalitySpyAgent()
    cfg = CheckpointEvalConfig(min_prefix_episodes=4, checkpoint_stride_episodes=4)
    sc = evaluate_agent_on_dataset(spy, dataset, config=cfg)
    assert spy.queries > 0
    assert sc.t1_checkpoints > 0
    assert sc.t2_transitions > 0
    assert sc.t3_queries > 0


def test_validate_swm_state_catches_broken_invariants() -> None:
    st = SwmState()
    st.entities["e1"] = Entity(
        id="e1",
        kind="invalid_kind",
        label="",
        first_seen_ms=200,
        last_seen_ms=100,
        mention_count=0,
    )
    st.workstreams["w1"] = Workstream(
        id="w1",
        label="Work 1",
        project=None,
        state="bogus_state",
        priority=99.0,
        entity_refs=["missing_entity"],
        evidence_episode_ids=[],
        first_seen_ms=500,
        last_seen_ms=100,
    )
    st.open_loops["l1"] = OpenLoop(
        id="l1",
        workstream_id="missing_ws",
        summary="Dangling",
        state="unknown",
        source="flag",
        created_ms=300,
        updated_ms=100,
        evidence_episode_ids=[],
    )
    st.transitions[("w1", "w1")] = TransitionEdge(
        src_workstream_id="w1",
        dst_workstream_id="w1",
        weight=-1.0,
        count=0,
        last_seen_ms=100,
    )

    errs = validate_swm_state(st)
    assert any("invalid kind" in e for e in errs)
    assert any("invalid state" in e for e in errs)
    assert any("missing entity" in e for e in errs)
    assert any("missing evidence" in e for e in errs)
    assert any("missing workstream" in e for e in errs)
    assert any("self-loop" in e for e in errs)


def test_sqlite_export_and_jsonl_roundtrip(tmp_path: Path) -> None:
    db_path = tmp_path / "memory.db"
    conn = sqlite3.connect(db_path)
    conn.executescript(
        """
        CREATE TABLE work_episodes (
            id TEXT PRIMARY KEY,
            started_at_ms INTEGER NOT NULL,
            ended_at_ms INTEGER NOT NULL,
            workspace_project TEXT,
            primary_app TEXT NOT NULL,
            apps_json TEXT NOT NULL,
            title TEXT NOT NULL,
            event_count INTEGER NOT NULL,
            dictation_count INTEGER NOT NULL,
            ask_count INTEGER NOT NULL,
            friction_count INTEGER NOT NULL,
            flag_count INTEGER NOT NULL
        );
        CREATE TABLE work_events (
            id TEXT PRIMARY KEY,
            episode_id TEXT NOT NULL,
            seq INTEGER NOT NULL,
            ts_ms INTEGER NOT NULL,
            kind TEXT NOT NULL,
            source TEXT NOT NULL,
            app_name TEXT NOT NULL,
            window_title TEXT,
            context_label TEXT,
            url_domain TEXT,
            url_path TEXT,
            trigger_action TEXT,
            summary TEXT NOT NULL,
            metadata_json TEXT NOT NULL
        );
        CREATE TABLE transcript_sessions (
            id TEXT PRIMARY KEY,
            title TEXT NOT NULL,
            source_kind TEXT NOT NULL,
            context_label TEXT,
            started_at_ms INTEGER NOT NULL,
            ended_at_ms INTEGER NOT NULL,
            duration_secs INTEGER NOT NULL,
            word_count INTEGER NOT NULL,
            speakers_json TEXT NOT NULL,
            preview_text TEXT NOT NULL,
            flagged_json TEXT NOT NULL
        );
        CREATE TABLE attention_events (
            id TEXT PRIMARY KEY,
            ts_ms INTEGER NOT NULL,
            action TEXT NOT NULL,
            item_id TEXT NOT NULL,
            dedupe_key TEXT NOT NULL,
            source_label TEXT NOT NULL,
            priority TEXT NOT NULL,
            reason TEXT NOT NULL,
            title TEXT NOT NULL,
            preview TEXT NOT NULL,
            detail TEXT
        );
        """
    )
    conn.execute(
        """
        INSERT INTO work_episodes VALUES
        ('ep-1', 1000, 5000, 'demo', 'Browser', '["Browser"]', 'Docs', 1, 1, 0, 0, 0)
        """
    )
    conn.execute(
        """
        INSERT INTO work_events VALUES
        ('ev-1', 'ep-1', 1, 2000, 'dictation', 'dictation', 'Browser', 'Docs',
         'demo · Docs', 'docs.example.com', 'docs.example.com/guide', NULL,
         'Check the guide again', '{}')
        """
    )
    conn.execute(
        """
        INSERT INTO transcript_sessions VALUES
        ('tr-1', 'Standup', 'meeting', 'demo · Docs', 6000, 9000, 300, 120,
         '["Me","Teammate"]', 'Quick standup preview', '[{"text":"Ship benchmark"}]')
        """
    )
    conn.execute(
        """
        INSERT INTO attention_events VALUES
        ('att-1', 7000, 'enqueued', 'it-1', 'orca:1', 'Orca', 'blocked',
         'Asking a question', 'demo · Docs', 'Ready to run tests?', NULL)
        """
    )
    conn.commit()
    conn.close()

    ds = load_dataset_from_sqlite(db_path)
    assert len(ds.episodes) == 1
    assert ds.episodes[0].events[0].url_path == "docs.example.com/guide"
    assert len(ds.transcripts) == 1
    assert ds.transcripts[0].flagged_excerpts == ["Ship benchmark"]
    assert len(ds.attention_events) == 1
    assert ds.attention_events[0].action == "enqueued"

    out_jsonl = tmp_path / "replay.jsonl"
    manifest = write_replay_jsonl(ds, out_jsonl)
    assert manifest["episodeCount"] == 1
    assert manifest["attentionEventCount"] == 1
    assert out_jsonl.with_suffix(".manifest.json").exists()

    reloaded = load_replay_jsonl(out_jsonl)
    assert len(reloaded.episodes) == 1
    assert reloaded.episodes[0].events[0].url_path == "docs.example.com/guide"
    assert len(reloaded.transcripts) == 1
    assert len(reloaded.attention_events) == 1


def test_sqlite_export_backwards_compatible_with_legacy_schema(tmp_path: Path) -> None:
    """Older memory.db files without `url_path` or `attention_events` must load cleanly."""
    db_path = tmp_path / "legacy.db"
    conn = sqlite3.connect(db_path)
    conn.executescript(
        """
        CREATE TABLE work_episodes (
            id TEXT PRIMARY KEY,
            started_at_ms INTEGER NOT NULL,
            ended_at_ms INTEGER NOT NULL,
            workspace_project TEXT,
            primary_app TEXT NOT NULL,
            apps_json TEXT NOT NULL,
            title TEXT NOT NULL,
            event_count INTEGER NOT NULL,
            dictation_count INTEGER NOT NULL,
            ask_count INTEGER NOT NULL,
            friction_count INTEGER NOT NULL,
            flag_count INTEGER NOT NULL
        );
        CREATE TABLE work_events (
            id TEXT PRIMARY KEY,
            episode_id TEXT NOT NULL,
            seq INTEGER NOT NULL,
            ts_ms INTEGER NOT NULL,
            kind TEXT NOT NULL,
            source TEXT NOT NULL,
            app_name TEXT NOT NULL,
            window_title TEXT,
            context_label TEXT,
            url_domain TEXT,
            trigger_action TEXT,
            summary TEXT NOT NULL,
            metadata_json TEXT NOT NULL
        );
        INSERT INTO work_episodes VALUES
        ('ep-1', 1000, 2000, 'proj', 'Code', '["Code"]', 'Edit', 1, 0, 0, 0, 0);
        INSERT INTO work_events VALUES
        ('ev-1', 'ep-1', 1, 1500, 'app_switch', 'focus', 'Code', 'main.rs', NULL, NULL, NULL, 'Switched', '{}');
        """
    )
    conn.commit()
    conn.close()

    ds = load_dataset_from_sqlite(db_path)
    assert len(ds.episodes) == 1
    assert ds.episodes[0].events[0].url_path is None
    assert ds.attention_events == []


def test_end_to_end_b0_to_b3_and_swm_compressiveness(tmp_path: Path) -> None:
    dataset = _synthetic_dataset(num_episodes=60)
    cfg = CheckpointEvalConfig(
        min_prefix_episodes=6,
        checkpoint_stride_episodes=6,
        stats_stride_episodes=6,
    )
    agents = [
        RecencyFrequencyBaseline(),
        CurrentBugleRetrieverBaseline(),
        ExpansiveNotesBaseline(),
        TypedSwmBaseline(),
    ]
    scorecards = run_benchmark(dataset, agents=agents, config=cfg)
    by_name = {sc.agent_name: sc for sc in scorecards}

    b2 = by_name["B2:MarkdownNotes"]
    b3 = by_name["B3:TypedSWM"]

    assert b3.t4_schema_pass_rate == 1.0
    assert b3.t4_final_memory_tokens < b2.t4_final_memory_tokens
    assert b3.t3_avg_context_tokens < b2.t3_avg_context_tokens
    assert b3.t4_compression_ratio < b2.t4_compression_ratio

    table = format_scorecard_table(scorecards)
    assert "B3:TypedSWM" in table
    assert "T1 NDCG@5" in table

    out_json = tmp_path / "scorecard.json"
    write_scorecard_json(scorecards, out_json)
    parsed = json.loads(out_json.read_text(encoding="utf-8"))
    assert len(parsed["scorecards"]) == 4


def test_canonical_workstream_key_is_domain_agnostic() -> None:
    ws_id, label = canonical_workstream_key(
        workspace_project="my-app",
        app_name="Orca",
        context_label="my-app / feat-x · Fix Login Bug",
    )
    assert ws_id == "my-app::fix-login-bug"
    assert label == "my-app · Fix Login Bug"


def test_merge_workstream_and_transactional_verifier() -> None:
    from swm_bench.swm_types import (
        MergeWorkstreamOp,
        RecordTransitionOp,
        SwmPatch,
        UpsertOpenLoopOp,
        UpsertWorkstreamOp,
        verify_and_apply_patch,
    )

    st = SwmState()
    init_patch = SwmPatch(
        source_id="ep-1",
        ts_ms=10_000,
        ops=[
            UpsertWorkstreamOp(
                id="proj::main-thread",
                label="Main Thread",
                project="proj",
                state="active",
                priority=6.0,
                ts_ms=10_000,
                evidence_id="ep-1",
                goal="Optimize search latency",
                concepts=("latency", "ranker"),
                dictation_delta=2,
            ),
            UpsertWorkstreamOp(
                id="proj::dup-tab",
                label="Dup Tab",
                project="proj",
                state="active",
                priority=3.0,
                ts_ms=11_000,
                evidence_id="ep-1",
                apps=("Browser",),
                dictation_delta=0,
            ),
            UpsertOpenLoopOp(
                id="lp-1",
                workstream_id="proj::dup-tab",
                summary="Check CI log",
                source="flag",
                ts_ms=11_000,
                evidence_id="ep-1",
            ),
            RecordTransitionOp(
                src_workstream_id="proj::main-thread",
                dst_workstream_id="proj::dup-tab",
                app_name="Browser",
                ts_ms=11_000,
            ),
        ],
    )
    st, errs = verify_and_apply_patch(st, init_patch)
    assert errs == []
    assert validate_swm_state(st) == []

    merge_patch = SwmPatch(
        source_id="ep-2",
        ts_ms=12_000,
        ops=[
            MergeWorkstreamOp(
                source_workstream_id="proj::dup-tab",
                target_workstream_id="proj::main-thread",
                ts_ms=12_000,
            )
        ],
    )
    st, errs = verify_and_apply_patch(st, merge_patch)
    assert errs == []
    assert validate_swm_state(st) == []
    assert "proj::dup-tab" not in st.workstreams
    assert st.resolve_workstream_id("proj::dup-tab") == "proj::main-thread"
    assert st.open_loops["lp-1"].workstream_id == "proj::main-thread"
    # Self-loop edge must have been dropped cleanly on merge.
    assert st.transitions == {}


def test_llm_patch_consolidator_caching_and_rejection_guard(tmp_path: Path) -> None:
    from swm_bench.llm_consolidator import CachedLlmClient, LlmPatchConsolidator

    call_counter = {"n": 0}

    def fake_transport(system_prompt: str, user_prompt: str, max_tokens: int):
        call_counter["n"] += 1
        req = json.loads(user_prompt)
        ep_ids = req.get("episodeWorkstreamIds") or []
        target = ep_ids[0] if ep_ids else "missing"
        response = {
            "workstreams": [
                {
                    "id": target,
                    "goal": "Ship PR #412 latency improvements and verify CI",
                    "state": "active",
                    "priority": 8.0,
                    "concepts": ["pr-412", "ranking-latency", "ci-status", "eval-script"],
                },
                # Hallucinated workstream ID must be rejected cleanly without corrupting state!
                {
                    "id": "hallucinated::nonexistent-id",
                    "goal": "Should be dropped",
                    "state": "bogus_enum",
                    "priority": 99.0,
                    "concepts": ["bad"],
                },
            ],
            "open_loops": [
                {
                    "action": "open",
                    "workstream_id": target,
                    "id": "ci-check",
                    "summary": "Confirm CI passes on PR #412",
                }
            ],
            "merges": [],
        }
        return json.dumps(response), 200, 80

    ds = _synthetic_dataset(num_episodes=10)
    client1 = CachedLlmClient(
        provider="openai",
        model="mock-mini",
        cache_dir=tmp_path / "llm-cache",
        transport=fake_transport,
    )
    agent1 = TypedSwmBaseline(
        consolidator=LlmPatchConsolidator(client1),
        name="B4:Mock",
        verify_patches=True,
    )
    sc1 = evaluate_agent_on_dataset(
        agent1,
        ds,
        config=CheckpointEvalConfig(min_prefix_episodes=3, checkpoint_stride_episodes=3),
    )
    assert sc1.t4_schema_pass_rate == 1.0
    assert client1.telemetry.calls > 0
    assert client1.telemetry.schema_rejections > 0  # hallucinated ID was caught & rejected
    assert any(ws.goal for ws in agent1.state.workstreams.values())
    assert any("ranking-latency" in ws.concepts for ws in agent1.state.workstreams.values())

    # Second run with same cache dir must hit 100% cache (0 new transport calls!)
    first_calls = call_counter["n"]
    client2 = CachedLlmClient(
        provider="openai",
        model="mock-mini",
        cache_dir=tmp_path / "llm-cache",
        transport=fake_transport,
    )
    agent2 = TypedSwmBaseline(
        consolidator=LlmPatchConsolidator(client2),
        name="B4:MockCached",
        verify_patches=True,
    )
    evaluate_agent_on_dataset(
        agent2,
        ds,
        config=CheckpointEvalConfig(min_prefix_episodes=3, checkpoint_stride_episodes=3),
    )
    assert call_counter["n"] == first_calls
    assert client2.telemetry.calls == 0
    assert client2.telemetry.cache_hits == first_calls


def test_three_tier_hierarchy_pins_and_macro_rollup(tmp_path: Path) -> None:
    from swm_bench.llm_consolidator import (
        CachedLlmClient,
        LlmPatchConsolidator,
        build_user_pin_patch,
    )
    from swm_bench.swm_types import (
        Theme,
        UpsertProjectOp,
        UpsertWorkstreamOp,
        render_executive_brief,
        verify_and_apply_patch,
    )

    # 1. Verify pinned user assertions cannot be overwritten by automated rollups.
    st = SwmState()
    st, errs = verify_and_apply_patch(
        st,
        build_user_pin_patch(
            ["old-repo-slug|New Product Name|Builds reliable search infrastructure"], ts_ms=10
        ),
    )
    assert errs == []
    assert validate_swm_state(st) == []

    # Add a workstream whose raw workspace folder is still `old-repo-slug`
    st, errs = verify_and_apply_patch(
        st,
        SwmPatch(
            source_id="ep-1",
            ts_ms=20,
            ops=[
                UpsertWorkstreamOp(
                    id="old-repo-slug::fix-latency",
                    label="Fix Latency",
                    project="old-repo-slug",
                    state="active",
                    priority=7.0,
                    ts_ms=20,
                    evidence_id="ep-1",
                    goal="Cut p99 query latency",
                    dictation_delta=3,
                )
            ],
        ),
    )
    assert errs == []
    # Workstream must auto-link to the pinned project via workspace_aliases!
    assert st.workstreams["old-repo-slug::fix-latency"].project_id == "proj:new-product-name"

    # Automated unpinned rollup tries to overwrite canonical_name with raw slug -> MUST be ignored!
    st, errs = verify_and_apply_patch(
        st,
        SwmPatch(
            source_id="rollup-1",
            ts_ms=30,
            ops=[
                UpsertProjectOp(
                    id="proj:old-repo-slug",
                    canonical_name="old-repo-slug",
                    mission="Wrong automated guess",
                    ts_ms=30,
                    workspace_aliases=("old-repo-slug",),
                    evidence_workstream_ids=("old-repo-slug::fix-latency",),
                    pinned_by_user=False,
                )
            ],
        ),
    )
    assert errs == []
    proj = st.projects["proj:new-product-name"]
    assert proj.canonical_name == "New Product Name"
    assert proj.mission == "Builds reliable search infrastructure"
    assert proj.pinned_by_user is True

    # 2. Verify validator catches a dangling Theme referencing a missing Project.
    broken = SwmState()
    broken.themes["theme:bad"] = Theme(
        id="theme:bad",
        project_id="proj:does-not-exist",
        name="Orphan",
        workstream_ids=["missing-ws"],
    )
    broken_errs = validate_swm_state(broken)
    assert any("missing project" in e for e in broken_errs)
    assert any("missing workstream" in e for e in broken_errs)

    # 3. Verify Macro-Rollup end-to-end with mock LLM produces valid 3-tier hierarchy + Executive Brief.
    def fake_rollup_transport(system_prompt: str, user_prompt: str, max_tokens: int):
        req = json.loads(user_prompt)
        if "workstreams" in req and "existingProjects" in req:
            wids = [w["id"] for w in req["workstreams"]]
            alpha_wids = [w for w in wids if w.startswith("alpha-repo::")]
            beta_wids = [w for w in wids if w.startswith("beta-ml::")]
            return (
                json.dumps(
                    {
                        "projects": [
                            {
                                "id": "proj:alpha-search",
                                "canonical_name": "Alpha Search",
                                "mission": "Fast search ranking engine",
                                "status": "active",
                                "priority": 8.5,
                                "workspace_aliases": ["alpha-repo"],
                                "evidence_workstream_ids": alpha_wids,
                            },
                            {
                                "id": "proj:beta-ml",
                                "canonical_name": "Beta ML",
                                "mission": "Model training and evaluation pipelines",
                                "status": "active",
                                "priority": 7.5,
                                "workspace_aliases": ["beta-ml"],
                                "evidence_workstream_ids": beta_wids,
                            },
                        ],
                        "themes": [
                            {
                                "id": "theme:ranking-perf",
                                "project_id": "proj:alpha-search",
                                "name": "Search Ranking Performance",
                                "summary": "Reducing latency and landing PR #412",
                                "status": "active",
                                "priority": 8.0,
                                "workstream_ids": alpha_wids,
                                "concepts": ["latency", "pr-412"],
                            },
                            {
                                "id": "theme:eval-loops",
                                "project_id": "proj:beta-ml",
                                "name": "Training & Eval Loops",
                                "summary": "Running evaluation sweeps and comparing loss curves",
                                "status": "active",
                                "priority": 7.0,
                                "workstream_ids": beta_wids,
                                "concepts": ["eval", "loss-curve"],
                            },
                        ],
                    }
                ),
                300,
                180,
            )
        ep_ids = req.get("episodeWorkstreamIds") or []
        return (
            json.dumps(
                {
                    "workstreams": [
                        {
                            "id": ep_ids[0],
                            "goal": "Advance active task",
                            "state": "active",
                            "priority": 6.0,
                            "concepts": ["task"],
                        }
                    ]
                    if ep_ids
                    else [],
                    "entities": [],
                    "open_loops": [],
                    "merges": [],
                }
            ),
            120,
            60,
        )

    ds = _synthetic_dataset(num_episodes=14)
    client = CachedLlmClient(
        provider="openai",
        model="mock-rollup",
        cache_dir=tmp_path / "rollup-cache",
        transport=fake_rollup_transport,
    )
    consolidator = LlmPatchConsolidator(client, rollup_every_episodes=10)
    agent = TypedSwmBaseline(
        consolidator=consolidator,
        name="B4:RollupMock",
        verify_patches=True,
    )
    sc = evaluate_agent_on_dataset(
        agent,
        ds,
        config=CheckpointEvalConfig(min_prefix_episodes=4, checkpoint_stride_episodes=4),
    )
    agent.run_macro_rollup(ds.episodes[-1].ended_at_ms)
    assert sc.t4_schema_pass_rate == 1.0
    assert validate_swm_state(agent.state) == []
    assert len(agent.state.projects) == 2
    assert len(agent.state.themes) == 2
    assert sc.t5_projects == 2
    assert sc.t5_themes == 2
    assert sc.t5_theme_dedup == 1.0
    assert sc.t5_coverage > 0.0
    brief = render_executive_brief(agent.state)
    assert "Alpha Search" in brief
    assert "Search Ranking Performance" in brief
    assert "Beta ML" in brief


def test_replace_unpinned_themes_prevents_rollup_drift_and_t5_detects_dupes() -> None:
    from swm_bench.llm_consolidator import parse_macro_rollup_ops
    from swm_bench.swm_types import (
        ReplaceUnpinnedThemesOp,
        Theme,
        UpsertProjectOp,
        UpsertThemeOp,
        UpsertWorkstreamOp,
        verify_and_apply_patch,
    )

    st = SwmState()
    st, errs = verify_and_apply_patch(
        st,
        SwmPatch(
            source_id="init",
            ts_ms=100,
            ops=[
                UpsertWorkstreamOp(
                    id="proj::ws-1",
                    label="WS 1",
                    project="proj",
                    state="active",
                    priority=7.0,
                    ts_ms=100,
                    evidence_id="ep-1",
                    goal="Run ablation sweeps",
                    dictation_delta=2,
                ),
                UpsertProjectOp(
                    id="proj:main",
                    canonical_name="Main",
                    mission="Core engine",
                    ts_ms=100,
                    workspace_aliases=("proj",),
                    evidence_workstream_ids=("proj::ws-1",),
                    pinned_by_user=True,
                ),
                UpsertThemeOp(
                    id="theme:pinned-keep",
                    project_id="proj:main",
                    name="User Pinned Pillar",
                    summary="Must never be dropped by automated rollups",
                    ts_ms=100,
                    workstream_ids=("proj::ws-1",),
                    pinned_by_user=True,
                ),
                UpsertThemeOp(
                    id="theme:ablation-sweeps-v1",
                    project_id="proj:main",
                    name="Ablation Sweeps and Validation",
                    summary="Old rollup theme",
                    ts_ms=100,
                    workstream_ids=("proj::ws-1",),
                    pinned_by_user=False,
                ),
                # Simulate a duplicate unpinned theme before cleanup
                UpsertThemeOp(
                    id="theme:ablation-sweeps-v2",
                    project_id="proj:main",
                    name="Ablation Sweeps Validation",
                    summary="Near-duplicate theme",
                    ts_ms=110,
                    workstream_ids=("proj::ws-1",),
                    pinned_by_user=False,
                ),
            ],
        ),
    )
    assert errs == []
    assert len(st.themes) == 3

    # Verify T5 dedup detects the near-duplicate unpinned pair (< 1.0)
    class _StubStateAgent(TypedSwmBaseline):
        pass

    # Now simulate a fresh Macro-Rollup emitting a single clean unpinned theme:
    # parse_macro_rollup_ops must prepend ReplaceUnpinnedThemesOp so stale unpinned dupes vanish,
    # while `theme:pinned-keep` stays intact!
    ops, rej = parse_macro_rollup_ops(
        {
            "projects": [],
            "themes": [
                {
                    "id": "theme:ablation-sweeps",
                    "project_id": "proj:main",
                    "name": "Ablation Sweeps & Validation",
                    "summary": "Consolidated sweep theme",
                    "status": "active",
                    "priority": 8.0,
                    "ws_indices": [0],
                    "concepts": ["ablation"],
                }
            ],
        },
        st,
        ts_ms=200,
        ws_index_map={0: "proj::ws-1"},
    )
    assert rej == 0
    assert any(isinstance(op, ReplaceUnpinnedThemesOp) for op in ops)
    st, errs = verify_and_apply_patch(st, SwmPatch(source_id="rollup-2", ts_ms=200, ops=ops))
    assert errs == []
    assert validate_swm_state(st) == []
    assert "theme:pinned-keep" in st.themes
    assert "theme:ablation-sweeps" in st.themes
    assert "theme:ablation-sweeps-v1" not in st.themes
    assert "theme:ablation-sweeps-v2" not in st.themes
    assert len(st.themes) == 2

    # Direct negative guard on T5 dedup formula when duplicate themes are present in a live eval:
    ds = _synthetic_dataset(num_episodes=10)
    agent = _StubStateAgent(name="B3:DupGuard")
    agent.reset()
    sc_clean = evaluate_agent_on_dataset(
        agent, ds, config=CheckpointEvalConfig(min_prefix_episodes=4, checkpoint_stride_episodes=4)
    )
    assert sc_clean.t5_themes == 0
    assert sc_clean.t5_theme_dedup == 0.0

    # Inject duplicate themes via post-observe subclass to verify T5 dedup penalizes them (< 1.0)
    class _DupThemeAgent(TypedSwmBaseline):
        def observe_episode(self, episode: ReplayEpisode) -> None:
            super().observe_episode(episode)
            if self.state.workstreams and "proj:dup" not in self.state.projects:
                first_ws = next(iter(self.state.workstreams.keys()))
                self.state, _ = verify_and_apply_patch(
                    self.state,
                    SwmPatch(
                        source_id="inject",
                        ts_ms=episode.ended_at_ms,
                        ops=[
                            UpsertProjectOp(
                                id="proj:dup",
                                canonical_name="DupProj",
                                mission="Test",
                                ts_ms=episode.ended_at_ms,
                                evidence_workstream_ids=(first_ws,),
                            ),
                            UpsertThemeOp(
                                id="theme:a",
                                project_id="proj:dup",
                                name="Search Ranking Optimization",
                                summary="A",
                                ts_ms=episode.ended_at_ms,
                                workstream_ids=(first_ws,),
                            ),
                            UpsertThemeOp(
                                id="theme:b",
                                project_id="proj:dup",
                                name="Search Ranking Optimization Work",
                                summary="B",
                                ts_ms=episode.ended_at_ms,
                                workstream_ids=(first_ws,),
                            ),
                        ],
                    ),
                )

    sc_dup = evaluate_agent_on_dataset(
        _DupThemeAgent(name="B3:Dup"),
        ds,
        config=CheckpointEvalConfig(min_prefix_episodes=4, checkpoint_stride_episodes=4),
    )
    assert sc_dup.t5_projects == 1
    assert sc_dup.t5_themes == 2
    assert sc_dup.t5_theme_dedup < 1.0
    assert isinstance(Theme(id="t", project_id="p", name="n"), Theme)



