"""System RAM, power, idle-time probing and low-memory profile selection.

All probes use standard library + lightweight OS utilities (no extra dependencies)
so pre-flight checks complete in <50 ms before PyTorch is even imported.
"""

from __future__ import annotations

import os
import platform
import re
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path

DEFAULT_LOW_MEM_MODEL = "openai/whisper-small.en"


@dataclass(frozen=True)
class SystemResources:
    platform_name: str
    total_ram_gb: float
    available_ram_gb: float
    cpu_count: int
    on_ac_power: bool | None
    user_idle_secs: float | None

    def to_dict(self) -> dict:
        d = asdict(self)
        d["total_ram_gb"] = round(self.total_ram_gb, 2)
        d["available_ram_gb"] = round(self.available_ram_gb, 2)
        if self.user_idle_secs is not None:
            d["user_idle_secs"] = round(self.user_idle_secs, 1)
        return d


@dataclass(frozen=True)
class MemoryProfile:
    mode: str  # "low_memory" | "standard"
    device: str
    effective_model: str
    downgraded_from_model: str | None
    base_dtype: str  # "bfloat16" | "float16" | "float32"
    batch_size: int
    grad_accum_steps: int
    gradient_checkpointing: bool
    max_cpu_threads: int
    step_sleep_ms: int
    mps_memory_fraction: float | None
    estimated_peak_gb: float
    min_available_gb: float
    fits_in_memory: bool
    reason: str

    def to_dict(self) -> dict:
        d = asdict(self)
        d["estimated_peak_gb"] = round(self.estimated_peak_gb, 2)
        d["min_available_gb"] = round(self.min_available_gb, 2)
        return d


def _run_text(cmd: list[str], timeout: float = 2.0) -> str | None:
    try:
        out = subprocess.check_output(cmd, stderr=subprocess.DEVNULL, timeout=timeout)
        return out.decode("utf-8", errors="ignore")
    except Exception:
        return None


def parse_macos_vm_stat(vm_stat_text: str, total_ram_bytes: int) -> float:
    """Computes reclaimable + free RAM in GB from macOS `vm_stat` output."""
    m_page = re.search(r"page size of (\d+) bytes", vm_stat_text)
    page_size = int(m_page.group(1)) if m_page else 16384

    def _pages(label: str) -> int:
        m = re.search(rf"^{re.escape(label)}:\s+(\d+)\.", vm_stat_text, flags=re.MULTILINE)
        return int(m.group(1)) if m else 0

    reclaimable_pages = (
        _pages("Pages free")
        + _pages("Pages inactive")
        + _pages("Pages speculative")
        + _pages("Pages purgeable")
    )
    avail_bytes = min(total_ram_bytes, reclaimable_pages * page_size)
    return avail_bytes / (1024.0**3)


def parse_linux_meminfo(meminfo_text: str) -> tuple[float, float]:
    """Parses `(total_gb, available_gb)` from `/proc/meminfo`."""
    total_kb = 0
    avail_kb = 0
    free_kb = 0
    cached_kb = 0
    for line in meminfo_text.splitlines():
        if line.startswith("MemTotal:"):
            total_kb = int(line.split()[1])
        elif line.startswith("MemAvailable:"):
            avail_kb = int(line.split()[1])
        elif line.startswith("MemFree:"):
            free_kb = int(line.split()[1])
        elif line.startswith("Cached:"):
            cached_kb = int(line.split()[1])
    if avail_kb == 0:
        avail_kb = free_kb + cached_kb
    return total_kb / (1024.0**2), avail_kb / (1024.0**2)


def probe_system_resources() -> SystemResources:
    """Probes host RAM, CPU count, AC power state, and user idle seconds."""
    sys_name = platform.system()
    cpu_count = os.cpu_count() or 4
    total_gb = 16.0
    avail_gb = 8.0
    on_ac: bool | None = None
    idle_secs: float | None = None

    if sys_name == "Darwin":
        mem_txt = _run_text(["sysctl", "-n", "hw.memsize"])
        total_bytes = int(mem_txt.strip()) if mem_txt and mem_txt.strip().isdigit() else 16 * 1024**3
        total_gb = total_bytes / (1024.0**3)
        vm_txt = _run_text(["vm_stat"])
        if vm_txt:
            avail_gb = parse_macos_vm_stat(vm_txt, total_bytes)
        else:
            avail_gb = total_gb * 0.4

        batt_txt = _run_text(["pmset", "-g", "batt"])
        if batt_txt:
            if "AC Power" in batt_txt:
                on_ac = True
            elif "Battery Power" in batt_txt:
                on_ac = False

        hid_txt = _run_text(["ioreg", "-c", "IOHIDSystem"])
        if hid_txt:
            m_idle = re.search(r'"HIDIdleTime"\s*=\s*(\d+)', hid_txt)
            if m_idle:
                idle_secs = int(m_idle.group(1)) / 1e9

    elif sys_name == "Linux":
        meminfo = Path("/proc/meminfo")
        if meminfo.exists():
            total_gb, avail_gb = parse_linux_meminfo(meminfo.read_text(encoding="utf-8", errors="ignore"))
        power_dir = Path("/sys/class/power_supply")
        if power_dir.exists():
            for entry in power_dir.iterdir():
                online = entry / "online"
                supply_type = entry / "type"
                if supply_type.exists() and online.exists():
                    if supply_type.read_text(errors="ignore").strip() == "Mains":
                        on_ac = online.read_text(errors="ignore").strip() == "1"
                        break

    return SystemResources(
        platform_name=sys_name,
        total_ram_gb=total_gb,
        available_ram_gb=avail_gb,
        cpu_count=cpu_count,
        on_ac_power=on_ac,
        user_idle_secs=idle_secs,
    )


def _is_large_model(model_name: str) -> bool:
    lower = model_name.lower()
    return "large" in lower or "turbo" in lower or "medium" in lower


def select_memory_profile(
    resources: SystemResources,
    requested_model: str,
    device: str,
    memory_mode: str = "auto",
    background: bool = False,
    batch_size_override: int | None = None,
    grad_accum_override: int | None = None,
    allow_model_downgrade: bool = True,
    step_sleep_ms_override: int | None = None,
) -> MemoryProfile:
    """Chooses safe precision, batch size, gradient checkpointing, and RAM gates.

    In `background=True` or `memory_mode="low"` (or `auto` on constrained RAM),
    enables low-memory mode: half-precision frozen Whisper backbone (`bfloat16`
    on MPS/CUDA), `fp32` LoRA weights, activation checkpointing, `batch_size=1`
    with `grad_accum_steps=8` (preserving effective batch size 8), capped MPS
    memory fraction, and throttled CPU threads + inter-step yield sleep so the
    host desktop app remains completely responsive.
    """
    use_low_mem = (
        background
        or memory_mode == "low"
        or (
            memory_mode == "auto"
            and (resources.total_ram_gb <= 18.0 or resources.available_ram_gb < 7.0)
        )
    )

    effective_model = requested_model
    downgraded_from: str | None = None

    if _is_large_model(effective_model) and allow_model_downgrade:
        min_large_ram = 5.5 if use_low_mem else 11.0
        if resources.available_ram_gb < min_large_ram or resources.total_ram_gb < 16.0:
            downgraded_from = effective_model
            effective_model = DEFAULT_LOW_MEM_MODEL

    is_large = _is_large_model(effective_model)

    if use_low_mem:
        base_dtype = "bfloat16" if device in ("mps", "cuda") else "float32"
        batch_size = batch_size_override if batch_size_override is not None else 1
        grad_accum = grad_accum_override if grad_accum_override is not None else max(1, 8 // max(1, batch_size))
        grad_ckpt = True
        estimated_peak = 4.2 if is_large else 1.6
        # Leave extra headroom when running alongside Computer HUD in background mode.
        safety_margin = 0.8 if background else 0.4
        min_avail = estimated_peak + safety_margin
        mps_fraction = 0.45 if background else 0.65
        max_threads = max(1, min(2, resources.cpu_count // 4)) if background else max(2, resources.cpu_count // 2)
        step_sleep_ms = (
            step_sleep_ms_override
            if step_sleep_ms_override is not None
            else (60 if background else 0)
        )
        mode_name = "low_memory"
    else:
        base_dtype = "float32"
        batch_size = batch_size_override if batch_size_override is not None else 4
        grad_accum = grad_accum_override if grad_accum_override is not None else 2
        grad_ckpt = False
        estimated_peak = 11.0 if is_large else 4.2
        min_avail = estimated_peak + 0.8
        mps_fraction = 0.75 if device == "mps" else None
        max_threads = max(2, resources.cpu_count // 2)
        step_sleep_ms = step_sleep_ms_override if step_sleep_ms_override is not None else 0
        mode_name = "standard"

    if device != "mps":
        mps_fraction = None

    fits = resources.available_ram_gb >= min_avail
    parts = [
        f"{mode_name} ({base_dtype} base + fp32 LoRA, batch={batch_size}, grad_accum={grad_accum}, "
        f"ckpt={'on' if grad_ckpt else 'off'})"
    ]
    if downgraded_from:
        parts.append(f"auto-downgraded {downgraded_from} -> {effective_model} for RAM safety")
    if not fits:
        parts.append(
            f"INSUFFICIENT RAM: {resources.available_ram_gb:.1f} GB available < {min_avail:.1f} GB required"
        )
    else:
        parts.append(
            f"RAM ok ({resources.available_ram_gb:.1f} GB available >= {min_avail:.1f} GB required)"
        )

    return MemoryProfile(
        mode=mode_name,
        device=device,
        effective_model=effective_model,
        downgraded_from_model=downgraded_from,
        base_dtype=base_dtype,
        batch_size=batch_size,
        grad_accum_steps=grad_accum,
        gradient_checkpointing=grad_ckpt,
        max_cpu_threads=max_threads,
        step_sleep_ms=step_sleep_ms,
        mps_memory_fraction=mps_fraction,
        estimated_peak_gb=estimated_peak,
        min_available_gb=min_avail,
        fits_in_memory=fits,
        reason="; ".join(parts),
    )


def apply_runtime_resource_limits(profile: MemoryProfile, background: bool = False) -> None:
    """Applies low CPU priority, thread caps, and MPS memory fraction limits."""
    if background and hasattr(os, "nice"):
        try:
            os.nice(19)
        except OSError:
            pass

    if profile.mps_memory_fraction is not None:
        # Must be set before or right as MPS initializes.
        os.environ.setdefault(
            "PYTORCH_MPS_HIGH_WATERMARK_RATIO",
            f"{profile.mps_memory_fraction:.2f}",
        )

    try:
        import torch

        torch.set_num_threads(max(1, profile.max_cpu_threads))
        if (
            profile.device == "mps"
            and profile.mps_memory_fraction is not None
            and torch.backends.mps.is_available()
            and hasattr(torch.mps, "set_per_process_memory_fraction")
        ):
            torch.mps.set_per_process_memory_fraction(profile.mps_memory_fraction)
    except Exception:
        pass
