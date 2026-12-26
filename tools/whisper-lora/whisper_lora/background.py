"""Non-disruptive background training coordinator & optional macOS LaunchAgent scheduler.

Design goals:
- Zero resident daemon: runs as a short-lived, low-priority (`nice 19`, `ProcessType=Background`)
  worker that exits immediately (~30 ms, before importing PyTorch) whenever conditions aren't met.
- Never disrupts Computer HUD: requires AC power (by default), user idle time, quiet HUD
  dictation files, sufficient reclaimable RAM, and aborts mid-run if new dictation starts.
- Atomic promotion: trains in a staging run directory, runs WER regression gating, and atomically
  swaps the merged GGML model only when it improves over base without canary regression.
"""

from __future__ import annotations

import json
import os
import plistlib
import platform
import shutil
import subprocess
import sys
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

from .dataset import collect_samples, default_computer_hud_dir, summarize_samples
from .evaluate import run_evaluation
from .export_ggml import export_merged_ggml
from .resources import (
    MemoryProfile,
    SystemResources,
    probe_system_resources,
    select_memory_profile,
)
from .tiering import DatasetSummary, LoraTrainingPlan, select_training_plan
from .train import TrainingInterruptedError, select_device, train_personal_lora

LAUNCHD_LABEL = "com.computer-hud.whisper-lora"


def default_work_dir() -> Path:
    if platform.system() == "Darwin":
        return Path.home() / "Library" / "Caches" / "computer-hud" / "whisper-lora"
    return Path.home() / ".cache" / "computer-hud" / "whisper-lora"


def launchd_plist_path() -> Path:
    return Path.home() / "Library" / "LaunchAgents" / f"{LAUNCHD_LABEL}.plist"


@dataclass(frozen=True)
class BackgroundPolicy:
    min_idle_secs: float = 120.0
    min_quiet_hud_secs: float = 120.0
    min_new_clips: int = 25
    min_new_gold: int = 5
    allow_battery: bool = False
    include_dev_recorder: bool = False
    min_pseudo_prob: float = 0.70
    requested_model: str | None = None
    reference_ggml: Path | None = None
    canary_manifest: Path | None = None
    quantize: str | None = None
    abort_on_new_dictation: bool = True


@dataclass(frozen=True)
class ReadinessDecision:
    should_run: bool
    reason: str
    dataset: dict
    plan: dict
    resources: dict
    memory_profile: dict
    hud_quiet_secs: float | None

    def to_dict(self) -> dict:
        return asdict(self)


def latest_hud_voice_activity_mtime(hud_dir: Path) -> float | None:
    """Returns the latest mtime of Computer HUD voice dataset / dev-recorder activity files."""
    candidates: list[Path] = [
        hud_dir / "voice-dataset" / "manifest.jsonl",
        hud_dir / "dev-recorder",
    ]
    dev_dir = hud_dir / "dev-recorder"
    if dev_dir.exists():
        for entry in dev_dir.glob("*.jsonl"):
            candidates.append(entry)
        clips_dir = dev_dir / "clips"
        if clips_dir.exists():
            candidates.append(clips_dir)

    latest: float | None = None
    for p in candidates:
        try:
            if p.exists():
                mt = p.stat().st_mtime
                if latest is None or mt > latest:
                    latest = mt
        except OSError:
            continue
    return latest


def load_state(work_dir: Path) -> dict:
    state_path = work_dir / "state.json"
    if not state_path.exists():
        return {}
    try:
        return json.loads(state_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def save_state(work_dir: Path, payload: dict) -> None:
    work_dir.mkdir(parents=True, exist_ok=True)
    tmp = work_dir / "state.json.tmp"
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, work_dir / "state.json")


@contextmanager
def _exclusive_lock(lock_path: Path) -> Iterator[bool]:
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fh = lock_path.open("a+", encoding="utf-8")
    acquired = False
    try:
        try:
            import fcntl

            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            acquired = True
        except ImportError:
            acquired = True
        except BlockingIOError:
            acquired = False
        yield acquired
    finally:
        if acquired:
            try:
                import fcntl

                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
            except Exception:
                pass
        fh.close()


def evaluate_background_readiness(
    summary: DatasetSummary,
    resources: SystemResources,
    state: dict,
    policy: BackgroundPolicy,
    hud_quiet_secs: float | None,
    device: str = "mps",
    force: bool = False,
) -> ReadinessDecision:
    """Pure pre-flight check deciding whether a background LoRA run is safe right now."""
    plan: LoraTrainingPlan = select_training_plan(
        summary, requested_model=policy.requested_model, force=force
    )
    mem_profile: MemoryProfile = select_memory_profile(
        resources=resources,
        requested_model=plan.base_model,
        device=device,
        memory_mode="low",
        background=True,
    )

    def _decision(ok: bool, reason: str) -> ReadinessDecision:
        return ReadinessDecision(
            should_run=ok,
            reason=reason,
            dataset=summary.to_dict(),
            plan=plan.to_dict(),
            resources=resources.to_dict(),
            memory_profile=mem_profile.to_dict(),
            hud_quiet_secs=round(hud_quiet_secs, 1) if hud_quiet_secs is not None else None,
        )

    if not plan.trainable:
        return _decision(False, f"Dataset below training threshold: {plan.reason}")

    if not policy.allow_battery and resources.on_ac_power is False:
        return _decision(False, "Skipped: running on battery power (plug in AC or pass --allow-battery).")

    if (
        policy.min_idle_secs > 0
        and resources.user_idle_secs is not None
        and resources.user_idle_secs < policy.min_idle_secs
    ):
        return _decision(
            False,
            f"Skipped: user active (idle {resources.user_idle_secs:.0f}s < {policy.min_idle_secs:.0f}s).",
        )

    if (
        policy.min_quiet_hud_secs > 0
        and hud_quiet_secs is not None
        and hud_quiet_secs < policy.min_quiet_hud_secs
    ):
        return _decision(
            False,
            f"Skipped: recent Computer HUD dictation ({hud_quiet_secs:.0f}s ago < {policy.min_quiet_hud_secs:.0f}s quiet window).",
        )

    if not mem_profile.fits_in_memory:
        return _decision(False, f"Skipped: {mem_profile.reason}")

    if not force:
        last_total = int(state.get("last_trained_total_clips", 0))
        last_gold = int(state.get("last_trained_gold_clips", 0))
        if last_total > 0:
            delta_total = summary.total_clips - last_total
            delta_gold = summary.gold_clips - last_gold
            if delta_total < policy.min_new_clips and delta_gold < policy.min_new_gold:
                return _decision(
                    False,
                    f"Skipped: waiting for more new clips (+{delta_total}/{policy.min_new_clips} total, "
                    f"+{delta_gold}/{policy.min_new_gold} gold since last run).",
                )

    return _decision(True, f"Ready for low-memory background training: {mem_profile.reason}")


def _guess_device_without_importing_torch() -> str:
    if platform.system() == "Darwin" and platform.machine() == "arm64":
        return "mps"
    return "cpu"


def run_background_cycle(
    work_dir: Path | None = None,
    hud_dir: Path | None = None,
    policy: BackgroundPolicy | None = None,
    force: bool = False,
    dry_run: bool = False,
    device_override: str | None = None,
) -> dict:
    """Runs one safe, non-disruptive background training + eval + atomic GGML export cycle."""
    work = work_dir or default_work_dir()
    hud = hud_dir or default_computer_hud_dir()
    pol = policy or BackgroundPolicy()
    now_iso = datetime.now(timezone.utc).isoformat()

    with _exclusive_lock(work / "train.lock") as got_lock:
        if not got_lock:
            return {
                "status": "skipped",
                "reason": "Another whisper-lora background job is already running.",
                "timestamp": now_iso,
            }

        samples = collect_samples(
            hud_dir=hud,
            include_dev_recorder=pol.include_dev_recorder,
            min_pseudo_prob=pol.min_pseudo_prob,
        )
        summary = summarize_samples(samples)
        resources = probe_system_resources()
        state = load_state(work)
        start_mtime = latest_hud_voice_activity_mtime(hud)
        hud_quiet = (time.time() - start_mtime) if start_mtime is not None else None
        probe_device = (
            device_override
            if device_override and device_override != "auto"
            else _guess_device_without_importing_torch()
        )

        decision = evaluate_background_readiness(
            summary=summary,
            resources=resources,
            state=state,
            policy=pol,
            hud_quiet_secs=hud_quiet,
            device=probe_device,
            force=force,
        )

        if dry_run or not decision.should_run:
            return {
                "status": "ready" if (dry_run and decision.should_run) else "skipped",
                "timestamp": now_iso,
                "readiness": decision.to_dict(),
            }

        # Re-check actual torch device only once we've committed to training.
        actual_device = select_device(device_override)
        run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        run_dir = work / "runs" / run_id
        run_dir.mkdir(parents=True, exist_ok=True)

        def _should_abort() -> str | None:
            if pol.abort_on_new_dictation:
                cur_mtime = latest_hud_voice_activity_mtime(hud)
                if cur_mtime is not None and (start_mtime is None or cur_mtime > start_mtime + 0.5):
                    return "Yielded cleanly: new Computer HUD dictation detected."
            if not pol.allow_battery:
                res_now = probe_system_resources()
                if res_now.on_ac_power is False:
                    return "Yielded cleanly: switched to battery power."
            return None

        try:
            train_meta = train_personal_lora(
                samples=samples,
                output_dir=run_dir,
                requested_model=pol.requested_model,
                force=force,
                memory_mode="low",
                background=True,
                device_override=actual_device,
                should_abort=_should_abort,
            )
        except TrainingInterruptedError as exc:
            result = {
                "status": "yielded",
                "reason": str(exc),
                "run_id": run_id,
                "timestamp": now_iso,
            }
            state["last_attempt"] = result
            save_state(work, state)
            return result
        except MemoryError as exc:
            result = {
                "status": "skipped_oom",
                "reason": str(exc),
                "run_id": run_id,
                "timestamp": now_iso,
            }
            state["last_attempt"] = result
            save_state(work, state)
            return result

        adapter_dir = Path(train_meta["adapter_dir"])
        val_manifest = run_dir / "val_manifest.jsonl"
        eval_report = run_evaluation(
            adapter_dir=adapter_dir,
            val_manifest=val_manifest,
            base_model=train_meta["base_model_used"],
            canary_manifest=pol.canary_manifest,
            report_path=run_dir / "eval_report.json",
        )

        exported_info = None
        promoted = bool(eval_report["gate"]["promote"])
        if promoted:
            models_dir = work / "models"
            models_dir.mkdir(parents=True, exist_ok=True)
            final_bin = models_dir / "ggml-personal-whisper.bin"
            staging_bin = models_dir / f".ggml-personal-{run_id}.bin.tmp"
            exported_info = export_merged_ggml(
                adapter_dir=adapter_dir,
                output_path=staging_bin,
                base_model=train_meta["base_model_used"],
                reference_ggml=pol.reference_ggml,
                use_f16=True,
                quantize=pol.quantize,
            )
            os.replace(staging_bin, final_bin)
            exported_info["promoted_path"] = str(final_bin)

            latest_payload = {
                "run_id": run_id,
                "promoted_at": now_iso,
                "base_model": train_meta["base_model_used"],
                "model_path": str(final_bin),
                "adapter_dir": str(adapter_dir),
                "eval_gate": eval_report["gate"],
                "dataset": summary.to_dict(),
            }
            latest_tmp = work / "latest.json.tmp"
            latest_tmp.write_text(json.dumps(latest_payload, indent=2), encoding="utf-8")
            os.replace(latest_tmp, work / "latest.json")

        state.update(
            {
                "last_trained_at": now_iso,
                "last_trained_run_id": run_id,
                "last_trained_total_clips": summary.total_clips,
                "last_trained_gold_clips": summary.gold_clips,
                "last_promoted": promoted,
                "last_promoted_model": (
                    exported_info["promoted_path"] if exported_info else state.get("last_promoted_model")
                ),
            }
        )
        save_state(work, state)

        return {
            "status": "promoted" if promoted else "trained_not_promoted",
            "run_id": run_id,
            "timestamp": now_iso,
            "train": train_meta,
            "eval": eval_report,
            "export": exported_info,
        }


def render_launchd_plist(
    project_dir: Path,
    work_dir: Path,
    interval_secs: int = 7200,
    min_idle_secs: float = 180.0,
    include_dev_recorder: bool = False,
    allow_battery: bool = False,
    python_executable: str | None = None,
) -> bytes:
    """Renders a macOS LaunchAgent plist with background QoS + nice 19 + low-priority IO."""
    uv_bin = shutil.which("uv")
    if uv_bin:
        program_args = [
            uv_bin,
            "run",
            "--project",
            str(project_dir),
            "whisper-lora",
            "background",
            "run",
        ]
    else:
        py = python_executable or sys.executable
        program_args = [py, "-m", "whisper_lora.cli", "background", "run"]

    program_args.extend(
        [
            "--work-dir",
            str(work_dir),
            "--min-idle-secs",
            str(int(min_idle_secs)),
        ]
    )
    if include_dev_recorder:
        program_args.append("--include-dev-recorder")
    if allow_battery:
        program_args.append("--allow-battery")

    log_dir = work_dir / "logs"
    plist_obj = {
        "Label": LAUNCHD_LABEL,
        "ProgramArguments": program_args,
        "WorkingDirectory": str(project_dir),
        "StartInterval": max(300, int(interval_secs)),
        "Nice": 19,
        "LowPriorityBackgroundIO": True,
        "ProcessType": "Background",
        "RunAtLoad": False,
        "StandardOutPath": str(log_dir / "background.stdout.log"),
        "StandardErrorPath": str(log_dir / "background.stderr.log"),
    }
    return plistlib.dumps(plist_obj, fmt=plistlib.FMT_XML)


def install_launchd_agent(
    project_dir: Path,
    work_dir: Path | None = None,
    interval_secs: int = 7200,
    min_idle_secs: float = 180.0,
    include_dev_recorder: bool = False,
    allow_battery: bool = False,
) -> dict:
    if platform.system() != "Darwin":
        raise RuntimeError("LaunchAgent installation is only supported on macOS.")
    work = work_dir or default_work_dir()
    (work / "logs").mkdir(parents=True, exist_ok=True)
    plist_file = launchd_plist_path()
    plist_file.parent.mkdir(parents=True, exist_ok=True)
    plist_bytes = render_launchd_plist(
        project_dir=project_dir,
        work_dir=work,
        interval_secs=interval_secs,
        min_idle_secs=min_idle_secs,
        include_dev_recorder=include_dev_recorder,
        allow_battery=allow_battery,
    )
    plist_file.write_bytes(plist_bytes)

    uid = str(os.getuid())
    subprocess.run(
        ["launchctl", "bootout", f"gui/{uid}", str(plist_file)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    proc = subprocess.run(
        ["launchctl", "bootstrap", f"gui/{uid}", str(plist_file)],
        capture_output=True,
        text=True,
        check=False,
    )
    return {
        "installed": True,
        "label": LAUNCHD_LABEL,
        "plist_path": str(plist_file),
        "interval_secs": max(300, int(interval_secs)),
        "bootstrap_returncode": proc.returncode,
        "bootstrap_stderr": proc.stderr.strip() or None,
    }


def uninstall_launchd_agent() -> dict:
    plist_file = launchd_plist_path()
    if platform.system() == "Darwin" and plist_file.exists():
        uid = str(os.getuid())
        subprocess.run(
            ["launchctl", "bootout", f"gui/{uid}", str(plist_file)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
        plist_file.unlink(missing_ok=True)
        return {"uninstalled": True, "plist_path": str(plist_file)}
    return {"uninstalled": False, "plist_path": str(plist_file), "reason": "Not installed."}


def launchd_status(work_dir: Path | None = None) -> dict:
    work = work_dir or default_work_dir()
    plist_file = launchd_plist_path()
    state = load_state(work)
    latest_path = work / "latest.json"
    latest = None
    if latest_path.exists():
        try:
            latest = json.loads(latest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            latest = None
    return {
        "label": LAUNCHD_LABEL,
        "schedule_installed": plist_file.exists(),
        "plist_path": str(plist_file),
        "work_dir": str(work),
        "state": state,
        "latest_promoted": latest,
    }
