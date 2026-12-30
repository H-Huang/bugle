"""Multi-agent benchmark runner, terminal scorecard formatter, and JSON report writer."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

from .baselines import build_agent
from .schema import ReplayDataset, WorldModelAgent
from .tasks import CheckpointEvalConfig, TaskScorecard, evaluate_agent_on_dataset


def run_benchmark(
    dataset: ReplayDataset,
    agents: Sequence[WorldModelAgent] | None = None,
    config: CheckpointEvalConfig | None = None,
) -> list[TaskScorecard]:
    agent_list = list(agents) if agents is not None else [build_agent(k) for k in ("b0", "b1", "b2", "b3")]
    return [evaluate_agent_on_dataset(agent, dataset, config=config) for agent in agent_list]


def format_scorecard_table(scorecards: Sequence[TaskScorecard]) -> str:
    """Formats a compact, high-signal Markdown/ASCII comparison table across T1..T4."""
    headers = [
        "Agent",
        "T1 NDCG@5",
        "T1 Top1",
        "T2 Top1",
        "T2 Top3",
        "T3 Top1",
        "T3 MRR",
        "T3 Tok",
        "T4 MemTok",
        "T4 Comp",
        "T5 P/T",
        "T5 Dedup",
        "T5 Cov",
        "Schema%",
    ]
    rows: list[list[str]] = []
    for sc in scorecards:
        t5_pt = f"{sc.t5_projects}/{sc.t5_themes}" if (sc.t5_projects or sc.t5_themes) else "-"
        t5_dd = f"{sc.t5_theme_dedup:.2f}" if sc.t5_themes else "-"
        t5_cv = f"{sc.t5_coverage:.2f}" if sc.t5_themes else "-"
        rows.append(
            [
                sc.agent_name,
                f"{sc.t1_ndcg_at_5:.3f}",
                f"{sc.t1_top1_hit:.3f}",
                f"{sc.t2_top1_acc:.3f}",
                f"{sc.t2_top3_acc:.3f}",
                f"{sc.t3_top1_acc:.3f}",
                f"{sc.t3_mrr:.3f}",
                f"{sc.t3_avg_context_tokens:.0f}",
                f"{sc.t4_final_memory_tokens:,}",
                f"{sc.t4_compression_ratio:.2f}x",
                t5_pt,
                t5_dd,
                t5_cv,
                f"{sc.t4_schema_pass_rate * 100:.0f}%",
            ]
        )

    widths = [max(len(h), *(len(r[i]) for r in rows)) for i, h in enumerate(headers)] if rows else [len(h) for h in headers]

    def fmt_row(cols: list[str]) -> str:
        parts = []
        for idx, (col, w) in enumerate(zip(cols, widths)):
            parts.append(col.ljust(w) if idx == 0 else col.rjust(w))
        return "| " + " | ".join(parts) + " |"

    sep = "| " + " | ".join("-" * w for w in widths) + " |"
    lines = [fmt_row(headers), sep, *(fmt_row(r) for r in rows)]
    if scorecards:
        s0 = scorecards[0]
        lines.append("")
        lines.append(
            f"Samples evaluated: T1={s0.t1_checkpoints} checkpoints | "
            f"T2={s0.t2_transitions} transitions | T3={s0.t3_queries} continuations"
        )
        lines.append(
            "Notes: Higher is better on T1/T2/T3/Schema%. Lower is better on T3 CtxTok, "
            "T4 MemTok, and T4 CompRat (<1.0x = compressive sub-linear growth)."
        )
    return "\n".join(lines)


def write_scorecard_json(
    scorecards: Sequence[TaskScorecard],
    out_path: Path,
    metadata: dict[str, Any] | None = None,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schemaVersion": 1,
        "metadata": metadata or {},
        "scorecards": [sc.to_dict() for sc in scorecards],
    }
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
