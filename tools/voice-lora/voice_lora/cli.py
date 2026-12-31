"""CLI entrypoint for `voice-lora` (`parakeet`, `inspect`, `train`, `eval`, `export`, `background`)."""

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
        help="Path to Bugle app data directory (defaults to OS standard location).",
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
        prog="voice-lora",
        description="Data-gated personal Voice LoRA training (Parakeet TDT & Whisper), regression eval, export, and non-disruptive background worker.",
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

    # Stage 2 Parakeet TDT frozen-encoder decoder_joint LoRA (cross-platform: macOS/Windows/Linux)
    p_pk = sub.add_parser(
        "parakeet",
        help="Stage 2 Parakeet TDT decoder_joint LoRA + KL-anchor trainer (CPU/CUDA/MPS).",
    )
    pk_sub = p_pk.add_subparsers(dest="pk_command", required=True)

    pk_inspect = pk_sub.add_parser(
        "inspect",
        help="Check Parakeet ONNX assets, personal overlay status, and dataset readiness.",
    )
    _add_dataset_args(pk_inspect)
    pk_inspect.add_argument("--model-dir", type=Path, default=None)

    pk_train = pk_sub.add_parser(
        "train",
        help="Train Parakeet decoder_joint LoRA with KL anti-forgetting anchor and export INT8 ONNX.",
    )
    _add_dataset_args(pk_train)
    pk_train.add_argument("--output-dir", type=Path, required=True)
    pk_train.add_argument("--model-dir", type=Path, default=None)
    pk_train.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
    pk_train.add_argument("--rank", type=int, default=8)
    pk_train.add_argument("--alpha", type=float, default=16.0)
    pk_train.add_argument("--epochs", type=int, default=6)
    pk_train.add_argument("--lr", type=float, default=1.5e-3)
    pk_train.add_argument("--grad-accum", type=int, default=4)
    pk_train.add_argument(
        "--kl-beta",
        type=float,
        default=0.35,
        help="KL-divergence anchor weight against frozen base decoder logits (default: 0.35).",
    )
    pk_train.add_argument("--val-ratio", type=float, default=0.15)
    pk_train.add_argument("--canary-manifest", type=Path, default=None)
    pk_train.add_argument("--background", action="store_true")
    pk_train.add_argument("--force", action="store_true")
    pk_train.add_argument(
        "--promote",
        action="store_true",
        help="Install decoder_joint-personal.int8.onnx into Bugle's cache if WER gate passes.",
    )
    pk_train.add_argument(
        "--progress-jsonl",
        action="store_true",
        help="Emit live JSON progress lines to stderr for desktop progress bars.",
    )
    pk_train.add_argument(
        "--work-dir",
        type=Path,
        default=None,
        help="Optional work dir for persisting parakeet-latest.json status metadata.",
    )
    pk_train.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="Optional shared FastConformer encoder feature cache directory.",
    )
    pk_train.add_argument(
        "--no-audit-filter",
        action="store_true",
        help="Disable automatic ASR alignment quarantine filtering before train/val split.",
    )
    pk_train.add_argument(
        "--raw-wer-gate",
        action="store_true",
        help="Use raw (filler-sensitive) WER instead of filler-invariant WER for the promotion gate.",
    )

    pk_eval = pk_sub.add_parser(
        "eval",
        help="Run 3-bucket benchmark (personal fixes, clean speech, OSS canary) on Parakeet.",
    )
    _add_dataset_args(pk_eval)
    pk_eval.add_argument("--model-dir", type=Path, default=None)
    pk_eval.add_argument("--cache-dir", type=Path, default=None)
    pk_eval.add_argument("--canary-manifest", type=Path, default=None)
    pk_eval.add_argument("--output-json", type=Path, default=None)
    pk_eval.add_argument("--progress-jsonl", action="store_true")
    pk_eval.add_argument(
        "--no-audit-filter",
        action="store_true",
        help="Include alignment-quarantined clips in personal/clean eval buckets.",
    )
    pk_eval.add_argument(
        "--raw-wer",
        action="store_true",
        help="Score primary bucket WER with raw (filler-sensitive) text instead of filler-invariant.",
    )

    pk_revert = pk_sub.add_parser(
        "revert",
        help="Remove personalized decoder_joint-personal.int8.onnx and restore stock Parakeet.",
    )
    pk_revert.add_argument("--model-dir", type=Path, default=None)

    pk_audit = pk_sub.add_parser(
        "audit",
        help="Audit local training clips sample-by-sample for duplicates, truncation, silence, and label drift.",
    )
    _add_dataset_args(pk_audit)
    pk_audit.add_argument("--model-dir", type=Path, default=None)
    pk_audit.add_argument(
        "--no-asr",
        action="store_true",
        help="Run fast audio/text hygiene + dedup checks only without running base Parakeet ASR.",
    )
    pk_audit.add_argument("--output-json", type=Path, default=None)
    pk_audit.add_argument("--json", action="store_true", help="Emit full JSON audit report to stdout.")
    pk_audit.add_argument("--all", action="store_true", help="Include clean/duplicate clips in text output.")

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

    if args.command == "parakeet":
        from .dataset import load_custom_manifest
        from .parakeet_train import (
            ParakeetTrainConfig,
            evaluate_parakeet_benchmark,
            inspect_parakeet_readiness,
            revert_personal_decoder_onnx,
            train_parakeet_decoder_lora,
        )

        if args.pk_command == "inspect":
            samples = collect_samples(
                hud_dir=args.hud_dir,
                include_dev_recorder=args.include_dev_recorder,
                include_system_audio=args.include_system_audio,
                extra_manifests=args.extra_manifest,
                min_pseudo_prob=args.min_pseudo_prob,
            )
            print(json.dumps(inspect_parakeet_readiness(samples, model_dir=args.model_dir), indent=2))
            return 0

        if args.pk_command == "train":
            samples = collect_samples(
                hud_dir=args.hud_dir,
                include_dev_recorder=args.include_dev_recorder,
                include_system_audio=args.include_system_audio,
                extra_manifests=args.extra_manifest,
                min_pseudo_prob=args.min_pseudo_prob,
            )
            canary = load_custom_manifest(args.canary_manifest) if args.canary_manifest else []
            cfg = ParakeetTrainConfig(
                output_dir=args.output_dir,
                model_dir=args.model_dir,
                device=args.device,
                rank=args.rank,
                alpha=args.alpha,
                epochs=args.epochs,
                learning_rate=args.lr,
                grad_accum=args.grad_accum,
                kl_beta=args.kl_beta,
                val_ratio=args.val_ratio,
                background=args.background,
                force=args.force,
                promote=args.promote,
                progress_jsonl=args.progress_jsonl,
                work_dir=args.work_dir,
                cache_dir=args.cache_dir,
                filter_quarantined=not args.no_audit_filter,
                filler_invariant_gate=not args.raw_wer_gate,
            )
            summary = train_parakeet_decoder_lora(samples=samples, cfg=cfg, canary_samples=canary)
            print(json.dumps(summary, indent=2))
            return 0

        if args.pk_command == "eval":
            samples = collect_samples(
                hud_dir=args.hud_dir,
                include_dev_recorder=args.include_dev_recorder,
                include_system_audio=args.include_system_audio,
                extra_manifests=args.extra_manifest,
                min_pseudo_prob=args.min_pseudo_prob,
            )
            canary = load_custom_manifest(args.canary_manifest) if args.canary_manifest else []
            report = evaluate_parakeet_benchmark(
                samples=samples,
                model_dir=args.model_dir,
                cache_dir=args.cache_dir,
                canary_samples=canary,
                output_json=args.output_json,
                progress_jsonl=args.progress_jsonl,
                filter_quarantined=not args.no_audit_filter,
                filler_invariant=not args.raw_wer,
            )
            print(json.dumps(report, indent=2))
            return 0

        if args.pk_command == "revert":
            removed = revert_personal_decoder_onnx(model_dir=args.model_dir)
            print(json.dumps({"reverted": removed}, indent=2))
            return 0

        if args.pk_command == "audit":
            from .audit import audit_dataset

            report = audit_dataset(
                hud_dir=args.hud_dir,
                include_dev_recorder=args.include_dev_recorder,
                include_system_audio=args.include_system_audio,
                extra_manifests=args.extra_manifest,
                min_pseudo_prob=args.min_pseudo_prob,
                model_dir=args.model_dir,
                run_asr=not args.no_asr,
                output_json=args.output_json,
            )
            if args.json:
                print(json.dumps(report, indent=2, ensure_ascii=False))
            else:
                c = report["counts"]
                print(
                    f"Voice Dataset Audit ({report['model'] or 'hygiene-only'}): "
                    f"{c['totalRaw']} raw -> {c['unique']} unique ({c['duplicates']} duplicates) | "
                    f"{c['clean']} clean · {c['needsReview']} needs_review · {c['quarantined']} quarantined"
                )
                for item in report["samples"]:
                    st = item["status"]
                    if not args.all and st in ("clean", "duplicate"):
                        continue
                    wer_str = f"WER={item['wer']:.2f}" if item["wer"] is not None else "WER=n/a"
                    h = item["hygiene"]
                    tags = item["reasons"] + item["warnings"]
                    print(
                        f"  [{st.upper():12s}] {item['clipId']} ({item['quality']}, {item['source']}, "
                        f"raw={h['raw_duration_secs']:.1f}s trim={h['trimmed_duration_secs']:.1f}s, {wer_str}) "
                        f"tags={tags}"
                    )
                    print(f"      REF: {item['referenceText']!r}")
                    if item["baseHypothesis"] is not None:
                        print(f"      HYP: {item['baseHypothesis']!r}")
            return 0

    parser.error(f"Unknown command: {args.command}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
