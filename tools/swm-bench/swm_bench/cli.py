"""CLI entrypoint for `swm-bench` (`export`, `inspect`, `run`)."""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Sequence

from .baselines import build_agent
from .eval import format_scorecard_table, run_benchmark, write_scorecard_json
from .export_replay import (
    default_memory_db_path,
    default_replay_dir,
    load_dataset_from_sqlite,
    load_replay_jsonl,
    write_replay_jsonl,
)
from .schema import ReplayDataset
from .tasks import CheckpointEvalConfig, event_workstream


def _fmt_ts(ts_ms: int | None) -> str:
    if ts_ms is None:
        return "n/a"
    return datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def _load_source(args: argparse.Namespace) -> tuple[ReplayDataset, str]:
    if getattr(args, "replay", None):
        p = Path(args.replay).expanduser()
        return load_replay_jsonl(p), str(p)
    db_path = Path(args.db).expanduser() if getattr(args, "db", None) else default_memory_db_path()
    return load_dataset_from_sqlite(db_path), str(db_path)


def _cmd_export(args: argparse.Namespace) -> int:
    db_path = Path(args.db).expanduser() if args.db else default_memory_db_path()
    out_path = (
        Path(args.out).expanduser()
        if args.out
        else default_replay_dir() / "replay.jsonl"
    )
    dataset = load_dataset_from_sqlite(db_path)
    manifest = write_replay_jsonl(dataset, out_path)
    print(json.dumps(manifest, indent=2))
    return 0


def _cmd_inspect(args: argparse.Namespace) -> int:
    dataset, source = _load_source(args)
    total_events = sum(len(ep.events) for ep in dataset.episodes)
    kind_counts: Counter[str] = Counter()
    ws_counts: Counter[str] = Counter()
    ws_labels: dict[str, str] = {}
    url_path_count = 0

    for ep in dataset.episodes:
        for ev in ep.events:
            kind_counts[ev.kind] += 1
            if ev.url_path:
                url_path_count += 1
            wid, label = event_workstream(ep, ev)
            ws_counts[wid] += 3 if ev.kind in {"dictation", "ask", "anchor_qa"} else 1
            ws_labels[wid] = label

    first_ts = min((ep.started_at_ms for ep in dataset.episodes), default=None)
    last_ts = max((ep.ended_at_ms for ep in dataset.episodes), default=None)

    print(f"Source: {source}")
    print(
        f"Span: {_fmt_ts(first_ts)} -> {_fmt_ts(last_ts)} | "
        f"Episodes={len(dataset.episodes)}, Events={total_events} "
        f"(with url_path={url_path_count}), Transcripts={len(dataset.transcripts)}, "
        f"AttentionEvents={len(dataset.attention_events)}"
    )
    print("Event kinds:", ", ".join(f"{k}={v}" for k, v in kind_counts.most_common()))
    print(f"Distinct workstreams: {len(ws_counts)}")
    print("Top workstreams (weighted):")
    for wid, score in ws_counts.most_common(10):
        print(f"  - {ws_labels[wid]} ({wid}): {score}")
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    dataset, source = _load_source(args)
    agent_keys = [k.strip() for k in args.agents.split(",") if k.strip()]
    agents = [
        build_agent(
            k,
            llm_provider=args.llm_provider,
            llm_model=args.llm_model,
            llm_base_url=args.llm_base_url,
            user_pins=args.pin,
        )
        for k in agent_keys
    ]
    cfg = CheckpointEvalConfig(
        min_prefix_episodes=args.min_prefix,
        checkpoint_stride_episodes=args.stride,
        future_horizon_ms=int(args.horizon_hours * 3600 * 1000),
    )
    scorecards = run_benchmark(dataset, agents=agents, config=cfg)
    print(format_scorecard_table(scorecards))

    last_ts_ms = max((ep.ended_at_ms for ep in dataset.episodes), default=1)
    if args.print_brief or args.dump_swm:
        for agent in reversed(agents):
            if hasattr(agent, "run_macro_rollup") and hasattr(agent, "state"):
                agent.run_macro_rollup(last_ts_ms)
                break

    llm_telemetry: dict[str, dict] = {}
    for agent in agents:
        consolidator = getattr(agent, "_consolidator", None)
        client = getattr(consolidator, "client", None)
        if client is not None and hasattr(client, "telemetry"):
            t = client.telemetry.to_dict()
            t["patchRejections"] = getattr(agent, "patch_rejections", 0)
            llm_telemetry[agent.name] = t
            print(
                f"\nLLM Telemetry [{agent.name}]: calls={t['calls']}, cacheHits={t['cacheHits']}, "
                f"promptTok={t['promptTokens']:,}, completionTok={t['completionTokens']:,}, "
                f"parseErr={t['parseErrors']}, schemaReject={t['schemaRejections']}, "
                f"patchReject={t['patchRejections']}"
            )

    if args.print_brief:
        from .swm_types import render_executive_brief

        for agent in reversed(agents):
            if hasattr(agent, "state") and getattr(agent.state, "projects", None):
                print(f"\n=== Executive Brief ({agent.name}) ===")
                print(render_executive_brief(agent.state))
                break

    if args.dump_swm:
        for agent in reversed(agents):
            if hasattr(agent, "state"):
                dump_path = Path(args.dump_swm).expanduser()
                dump_path.parent.mkdir(parents=True, exist_ok=True)
                from .swm_types import serialize_swm_state_compact

                parsed = json.loads(serialize_swm_state_compact(agent.state))
                dump_path.write_text(json.dumps(parsed, indent=2) + "\n", encoding="utf-8")
                print(f"Wrote final SWM state ({agent.name}) to {dump_path}")
                break

    if args.out_json:
        out_json = Path(args.out_json).expanduser()
        write_scorecard_json(
            scorecards,
            out_json,
            metadata={
                "source": source,
                "episodeCount": len(dataset.episodes),
                "eventCount": sum(len(ep.events) for ep in dataset.episodes),
                "transcriptCount": len(dataset.transcripts),
                "attentionEventCount": len(dataset.attention_events),
                "horizonHours": args.horizon_hours,
                "llmTelemetry": llm_telemetry,
            },
        )
        print(f"\nWrote JSON scorecard to {out_json}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="swm-bench",
        description="Personal Causal Replay Benchmark for Bugle Symbolic World Models (Stage 0).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_exp = sub.add_parser("export", help="Export read-only Bugle memory.db snapshot to frozen JSONL.")
    p_exp.add_argument("--db", help="Path to Bugle memory.db (defaults to OS Bugle dashcam path).")
    p_exp.add_argument(
        "--out",
        help="Destination JSONL path (defaults to ~/Library/Caches/bugle/swm-bench/replay.jsonl).",
    )
    p_exp.set_defaults(func=_cmd_export)

    p_ins = sub.add_parser("inspect", help="Inspect replay dataset coverage and top workstreams.")
    p_ins.add_argument("--replay", help="Path to frozen replay.jsonl.")
    p_ins.add_argument("--db", help="Path to Bugle memory.db (read-only).")
    p_ins.set_defaults(func=_cmd_inspect)

    p_run = sub.add_parser("run", help="Run B0..B3 causal replay evaluation and print scorecard.")
    p_run.add_argument("--replay", help="Path to frozen replay.jsonl.")
    p_run.add_argument("--db", help="Path to Bugle memory.db (read-only).")
    p_run.add_argument(
        "--agents",
        default="b0,b1,b2,b3",
        help="Comma-separated agents to race (b0,b1,b2,b3,b4,b5; default: b0,b1,b2,b3).",
    )
    p_run.add_argument(
        "--llm-provider",
        default="openai",
        help="LLM provider for b4/b5 (openai, anthropic, openai-compat; default: openai).",
    )
    p_run.add_argument(
        "--llm-model",
        default="gpt-4.1-mini",
        help="Model ID for b4/b5 (default: gpt-4.1-mini).",
    )
    p_run.add_argument(
        "--llm-base-url",
        default=None,
        help="Optional base URL for local OpenAI-compatible servers (e.g. http://localhost:11434/v1).",
    )
    p_run.add_argument(
        "--dump-swm",
        help="Optional path to inspect the final compiled SwmState JSON of the last SWM agent.",
    )
    p_run.add_argument(
        "--pin",
        action="append",
        default=[],
        help="Repeatable pinned user fact: 'alias|Canonical Name|One-line mission'.",
    )
    p_run.add_argument(
        "--print-brief",
        action="store_true",
        help="Run final Macro-Rollup and print the 3-tier Executive Brief (Project -> Themes -> Loops).",
    )
    p_run.add_argument(
        "--horizon-hours",
        type=float,
        default=4.0,
        help="Unseen future horizon in hours for T1 priority ranking (default: 4.0).",
    )
    p_run.add_argument(
        "--min-prefix",
        type=int,
        default=8,
        help="Warmup episodes before evaluating checkpoints (default: 8).",
    )
    p_run.add_argument(
        "--stride",
        type=int,
        default=10,
        help="Episodes between T1 checkpoints (default: 10).",
    )
    p_run.add_argument("--out-json", help="Optional path to save full JSON scorecard.")
    p_run.set_defaults(func=_cmd_run)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
