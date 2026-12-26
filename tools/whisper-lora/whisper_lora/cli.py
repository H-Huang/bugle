"""CLI entrypoint for `whisper-lora` (`inspect`, `train`, `eval`, `export`, `background`)."""

from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path

from .background import (
    BackgroundPolicy,
    default_work_dir,
    install_launchd_agent,
    launchd_status,
    run_background_cycle,
    uninstall_launchd_agent,
)
from .dataset import collect_samples, summarize_samples
from .evaluate import run_evaluation
from .export_ggml import export_merged_ggml
from .resources import probe_system_resources, select_memory_profile
from .tiering import select_training_plan
from .train import train_personal_lora


def _add_dataset_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--hud-dir",
        type=Path,
        default=None,
        help="Path to Computer HUD app data directory (defaults to OS standard location).",
    )
    parser.add_argument(
        "--include-dev-recorder",
        action="store_true",
        help="Also ingest clips from `dev-recorder/clips/` and corrected `dev-recorder/flags/`.",
    )
    parser.add_argument(
        "--include-system-audio",
        action="store_true",
        help="Also include corrected system-audio / YouTube clips (`speakerId=system_audio`).",
    )
    parser.add_argument(
        "--extra-manifest",
        type=Path,
        action="append",
        default=[],
        help="Additional JSONL manifest(s) (`audio_path`, `text`, optional `quality`).",
    )
    parser.add_argument(
        "--min-pseudo-prob",
        type=float,
        default=0.70,
        help="Minimum avg_token_prob for `pseudo_large_model` clips (default: 0.70).",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="whisper-lora",
        description="Data-gated personal Whisper LoRA training, regression eval, GGML export, and non-disruptive background worker.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_inspect = sub.add_parser(
        "inspect",
        help="Inspect local voice dataset volume, host RAM, memory profile, and recommended LoRA tier.",
    )
    _add_dataset_args(p_inspect)
    p_inspect.add_argument("--model", type=str, default=None, help="Target HF Whisper model ID.")
    p_inspect.add_argument(
        "--memory-mode",
        choices=["auto", "low", "standard"],
        default="low",
        help="Memory profile to preview (default: low).",
    )
    p_inspect.add_argument("--json", action="store_true", help="Output raw JSON.")

    p_train = sub.add_parser("train", help="Train a personal Whisper LoRA adapter.")
    _add_dataset_args(p_train)
    p_train.add_argument(
        "--output-dir", type=Path, required=True, help="Directory for adapter, manifests, summary."
    )
    p_train.add_argument("--model", type=str, default=None, help="Override HF Whisper base model.")
    p_train.add_argument(
        "--memory-mode",
        choices=["auto", "low", "standard"],
        default="low",
        help="Memory profile: `low` (default: bf16 base + activation checkpointing + batch 1), `auto`, or `standard`.",
    )
    p_train.add_argument(
        "--device",
        choices=["auto", "mps", "cuda", "cpu"],
        default="auto",
        help="Compute device (default: auto).",
    )
    p_train.add_argument(
        "--background",
        action="store_true",
        help="Throttle CPU/GPU priority and add inter-step yields so the desktop app stays responsive.",
    )
    p_train.add_argument(
        "--ignore-ram-gate",
        action="store_true",
        help="Bypass the available-RAM pre-flight guard (not recommended on low-RAM machines).",
    )
    p_train.add_argument("--batch-size", type=int, default=None)
    p_train.add_argument("--grad-accum", type=int, default=None)
    p_train.add_argument("--val-ratio", type=float, default=0.15)
    p_train.add_argument("--epochs", type=int, default=None, help="Override epoch count.")
    p_train.add_argument("--rank", type=int, default=None, help="Override LoRA rank.")
    p_train.add_argument(
        "--force",
        action="store_true",
        help="Allow dev training even below Tier 1 threshold (>=2 clips).",
    )

    p_eval = sub.add_parser(
        "eval", help="Compare base vs LoRA WER on held-out clips and run the promotion gate."
    )
    p_eval.add_argument("--adapter-dir", type=Path, required=True)
    p_eval.add_argument("--val-manifest", type=Path, required=True)
    p_eval.add_argument("--base-model", type=str, default=None)
    p_eval.add_argument("--canary-manifest", type=Path, default=None)
    p_eval.add_argument("--report", type=Path, default=None)

    p_export = sub.add_parser(
        "export", help="Merge LoRA into base Whisper weights and export whisper.cpp GGML `.bin`."
    )
    p_export.add_argument("--adapter-dir", type=Path, required=True)
    p_export.add_argument("--output", type=Path, required=True)
    p_export.add_argument("--base-model", type=str, default=None)
    p_export.add_argument("--reference-ggml", type=Path, default=None)
    p_export.add_argument("--f32", action="store_true", help="Write full float32 instead of f16.")
    p_export.add_argument(
        "--quantize",
        type=str,
        default=None,
        help="Optional whisper-quantize type (e.g. q5_1, q5_0, q8_0).",
    )

    p_bg = sub.add_parser(
        "background",
        help="Non-disruptive low-memory background training worker and macOS LaunchAgent scheduler.",
    )
    bg_sub = p_bg.add_subparsers(dest="bg_command", required=True)

    for cmd_name, cmd_help in (
        ("check", "Dry-run all background safety gates (RAM, AC power, user idle, quiet HUD, clip delta)."),
        ("run", "Run one low-memory background train -> eval -> atomic GGML export cycle if all gates pass."),
    ):
        p_b = bg_sub.add_parser(cmd_name, help=cmd_help)
        p_b.add_argument("--hud-dir", type=Path, default=None)
        p_b.add_argument("--work-dir", type=Path, default=None)
        p_b.add_argument("--model", type=str, default=None)
        p_b.add_argument("--device", choices=["auto", "mps", "cuda", "cpu"], default="auto")
        p_b.add_argument("--include-dev-recorder", action="store_true")
        p_b.add_argument("--min-idle-secs", type=float, default=120.0)
        p_b.add_argument("--min-quiet-hud-secs", type=float, default=120.0)
        p_b.add_argument("--min-new-clips", type=int, default=25)
        p_b.add_argument("--min-new-gold", type=int, default=5)
        p_b.add_argument("--allow-battery", action="store_true")
        p_b.add_argument("--reference-ggml", type=Path, default=None)
        p_b.add_argument("--canary-manifest", type=Path, default=None)
        p_b.add_argument("--quantize", type=str, default=None)
        p_b.add_argument("--force", action="store_true")

    p_inst = bg_sub.add_parser(
        "install-schedule",
        help="Install a low-priority macOS LaunchAgent (nice 19, background QoS, zero resident daemon).",
    )
    p_inst.add_argument("--work-dir", type=Path, default=None)
    p_inst.add_argument("--interval-secs", type=int, default=7200, help="Check interval in seconds (default: 7200).")
    p_inst.add_argument("--min-idle-secs", type=float, default=180.0)
    p_inst.add_argument("--include-dev-recorder", action="store_true")
    p_inst.add_argument("--allow-battery", action="store_true")

    bg_sub.add_parser("uninstall-schedule", help="Remove the macOS LaunchAgent schedule.")

    p_stat = bg_sub.add_parser("status", help="Show background schedule, last run state, and promoted model.")
    p_stat.add_argument("--work-dir", type=Path, default=None)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "inspect":
        samples = collect_samples(
            hud_dir=args.hud_dir,
            include_dev_recorder=args.include_dev_recorder,
            include_system_audio=args.include_system_audio,
            extra_manifests=args.extra_manifest,
            min_pseudo_prob=args.min_pseudo_prob,
        )
        summary = summarize_samples(samples)
        plan = select_training_plan(summary, requested_model=args.model)
        resources = probe_system_resources()
        guess_dev = "mps" if (platform.system() == "Darwin" and platform.machine() == "arm64") else "cpu"
        mem = select_memory_profile(
            resources=resources,
            requested_model=plan.base_model,
            device=guess_dev,
            memory_mode=args.memory_mode,
            background=True,
        )
        payload = {
            "dataset": summary.to_dict(),
            "plan": plan.to_dict(),
            "resources": resources.to_dict(),
            "memory_profile": mem.to_dict(),
        }
        if args.json:
            print(json.dumps(payload, indent=2))
        else:
            print("Voice Dataset Summary:")
            print(
                f"  Clips: {summary.total_clips} total "
                f"({summary.gold_clips} gold, {summary.silver_clips} silver, "
                f"{summary.pseudo_clips} pseudo) · {summary.total_speech_mins:.1f} min"
            )
            print(f"Recommended Tier: {plan.tier.value} (trainable={plan.trainable})")
            print(f"  Reason: {plan.reason}")
            if plan.trainable:
                print(
                    f"  Profile: model={plan.base_model}, r={plan.lora_rank}, "
                    f"alpha={plan.lora_alpha}, epochs={plan.epochs}, lr={plan.learning_rate}, "
                    f"gold_weight={plan.gold_weight}x"
                )
            print("Host Resources & Background Memory Profile:")
            print(
                f"  RAM: {resources.available_ram_gb:.1f} GB available / "
                f"{resources.total_ram_gb:.1f} GB total · AC power={resources.on_ac_power}"
            )
            print(f"  Memory mode: {mem.reason} (est. peak ~{mem.estimated_peak_gb:.1f} GB)")
        return 0

    if args.command == "train":
        samples = collect_samples(
            hud_dir=args.hud_dir,
            include_dev_recorder=args.include_dev_recorder,
            include_system_audio=args.include_system_audio,
            extra_manifests=args.extra_manifest,
            min_pseudo_prob=args.min_pseudo_prob,
        )
        meta = train_personal_lora(
            samples=samples,
            output_dir=args.output_dir,
            requested_model=args.model,
            force=args.force,
            batch_size=args.batch_size,
            grad_accum_steps=args.grad_accum,
            val_ratio=args.val_ratio,
            epochs_override=args.epochs,
            rank_override=args.rank,
            memory_mode=args.memory_mode,
            background=args.background,
            device_override=args.device,
            ignore_ram_gate=args.ignore_ram_gate,
        )
        print(json.dumps(meta, indent=2))
        return 0

    if args.command == "eval":
        report = run_evaluation(
            adapter_dir=args.adapter_dir,
            val_manifest=args.val_manifest,
            base_model=args.base_model,
            canary_manifest=args.canary_manifest,
            report_path=args.report,
        )
        print(json.dumps(report, indent=2))
        return 0 if report["gate"]["promote"] else 2

    if args.command == "export":
        info = export_merged_ggml(
            adapter_dir=args.adapter_dir,
            output_path=args.output,
            base_model=args.base_model,
            reference_ggml=args.reference_ggml,
            use_f16=not args.f32,
            quantize=args.quantize,
        )
        print(json.dumps(info, indent=2))
        return 0

    if args.command == "background":
        if args.bg_command in ("check", "run"):
            policy = BackgroundPolicy(
                min_idle_secs=args.min_idle_secs,
                min_quiet_hud_secs=args.min_quiet_hud_secs,
                min_new_clips=args.min_new_clips,
                min_new_gold=args.min_new_gold,
                allow_battery=args.allow_battery,
                include_dev_recorder=args.include_dev_recorder,
                requested_model=args.model,
                reference_ggml=args.reference_ggml,
                canary_manifest=args.canary_manifest,
                quantize=args.quantize,
            )
            res = run_background_cycle(
                work_dir=args.work_dir,
                hud_dir=args.hud_dir,
                policy=policy,
                force=args.force,
                dry_run=(args.bg_command == "check"),
                device_override=args.device,
            )
            print(json.dumps(res, indent=2))
            return 0

        if args.bg_command == "install-schedule":
            project_dir = Path(__file__).resolve().parent.parent
            info = install_launchd_agent(
                project_dir=project_dir,
                work_dir=args.work_dir or default_work_dir(),
                interval_secs=args.interval_secs,
                min_idle_secs=args.min_idle_secs,
                include_dev_recorder=args.include_dev_recorder,
                allow_battery=args.allow_battery,
            )
            print(json.dumps(info, indent=2))
            return 0

        if args.bg_command == "uninstall-schedule":
            print(json.dumps(uninstall_launchd_agent(), indent=2))
            return 0

        if args.bg_command == "status":
            print(json.dumps(launchd_status(args.work_dir), indent=2))
            return 0

    parser.error(f"Unknown command: {args.command}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
