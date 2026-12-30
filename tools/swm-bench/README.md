# `swm-bench` — Bugle Personal Causal Replay Benchmark (Stage 0)

Standalone, zero-dependency (Python 3.10+ stdlib) causal replay harness for evaluating
**Symbolic World Models (SWMs)** against heuristic, current-Bugle, and expansive-Markdown-notes
baselines on your own local Bugle `memory.db` traces — completely isolated from the production
`Bugle.app` bundle.

> **Privacy rule:** Exported replay files (`replay.jsonl`, `scorecard.json`) default to your local
> OS cache (`~/Library/Caches/bugle/swm-bench/` on macOS) and must **never** be committed to git.

## Evaluation Tasks (Strictly Causal Online Replay)

At every checkpoint $t$, every evaluated agent has **only** seen episodes, transcript sessions, and
attention queue transitions with timestamp $\le t$:

| Task | What It Measures | Ground Truth (from unseen future $> t$) | Metrics |
| --- | --- | --- | --- |
| **T1** | Active Workstream & Priority Ranking | Graded interaction relevance in unseen $(t, t + H]$ | NDCG@5, Recall@5, Top-1 |
| **T2** | Next-Context Transition Prediction | Actual next workstream switched to (ignoring $<2\text{s}$ bounces) | Top-1, Top-3 |
| **T3** | Ambiguous Continuation Contextualization | Target workstream of short/anaphoric dictation with `context_label` & project hidden | Top-1, Top-3, MRR, Avg Context Tokens |
| **T4** | Compressive Scaling & Verifiability | Growth slope of serialized memory (`late/early < 1.0x` = compressive) + strict schema checks | Final Memory Tokens, CompRat, Schema Pass % |

## Agents

- **`B0:RecencyFreq`** — Decayed recency/frequency + 1st-order transition counts.
- **`B1:BugleCurrent`** — Faithful simulation of Bugle's current `ActivityRecap` (`take(6)` newest episodes + keyword search).
- **`B2:MarkdownNotes`** — Append-only Markdown memory notes (unbounded linear/expansive growth).
- **`B3:TypedSWM`** — Deterministic strongly-typed Symbolic World Model (`Entity`, `Workstream`, `OpenLoop`, `SoftwareMapEntry`, `SwmRule`, `TransitionEdge`) updated via typed `SwmPatch` diffs + `validate_swm_state()` + periodic compressive compaction.
- **`B4:LlmSWM`** — Stage 1 LLM-consolidated Typed SWM (`LlmPatchConsolidator` + transactional verifier gate + disk cache). Populates compressed semantic `goal`, `concepts`, `open_loops`, and safe transient-tab merges; **0 ms query-time retrieval**.
- **`B5:LlmSWM+Rerank`** — Same LLM-consolidated SWM plus small-LLM disambiguation over the compact top-6 typed SWM state cards on T3.

## Quickstart

```bash
# 1. Export a frozen read-only snapshot from your local Bugle memory.db
PYTHONPATH=tools/swm-bench python3 -m swm_bench export

# 2. Inspect dataset coverage & top workstreams
PYTHONPATH=tools/swm-bench python3 -m swm_bench inspect \
  --replay ~/Library/Caches/bugle/swm-bench/replay.jsonl

# 3. Race deterministic baselines B0..B3
PYTHONPATH=tools/swm-bench python3 -m swm_bench run \
  --replay ~/Library/Caches/bugle/swm-bench/replay.jsonl \
  --out-json ~/Library/Caches/bugle/swm-bench/scorecard.json

# 4. Race Stage 1 LLM-consolidated 3-tier SWM (B4) with Macro-Rollup & Executive Brief
PYTHONPATH=tools/swm-bench python3 -m swm_bench run \
  --replay ~/Library/Caches/bugle/swm-bench/replay.jsonl \
  --agents b0,b1,b2,b3,b4 \
  --llm-provider openai --llm-model gpt-4.1-mini \
  --pin "old-folder|My Product|One-line mission statement" \
  --print-brief \
  --dump-swm ~/Library/Caches/bugle/swm-bench/swm_state_b4.json \
  --out-json ~/Library/Caches/bugle/swm-bench/scorecard_stage1.json
```

## Running Unit Tests

```bash
PYTHONPATH=tools/swm-bench python3 -m pytest tools/swm-bench/tests/test_swm_bench.py -v
```
