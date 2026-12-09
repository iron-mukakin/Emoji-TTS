"""Resource diagnostics logged alongside v5 training runs.

The lines written from these helpers exist to make a slow run diagnosable from its log
alone: how much of the GPU the whole machine occupies versus this process, how much
system RAM is left, and where one step spends its time (loader wait vs forward vs
backward vs optimizer). Everything here is best-effort: a probe that fails returns
``None`` and the formatted line simply omits that field. Nothing here may raise into
the training loop.
"""

from __future__ import annotations

import ctypes
import os
from typing import Any

import torch

_GIB = 1024**3


def gib(value: float | None) -> str:
    if value is None:
        return "?"
    return f"{value / _GIB:.2f}GiB"


def fmt_millions(count: int) -> str:
    return f"{int(count) / 1e6:.0f}M"


def param_counts(model: torch.nn.Module) -> tuple[int, int]:
    """(total, trainable) parameter elements of a model."""
    total = 0
    trainable = 0
    for parameter in model.parameters():
        total += parameter.numel()
        if parameter.requires_grad:
            trainable += parameter.numel()
    return total, trainable


def gpu_snapshot(device: torch.device) -> dict[str, Any] | None:
    """Device-wide and process-local CUDA memory. ``total``/``free`` are the whole
    device (other processes included), which is what reveals budget pressure on
    Windows; ``alloc``/``reserved``/``peak`` are this process only."""
    if device.type != "cuda":
        return None
    try:
        free, total = torch.cuda.mem_get_info(device)
        name = torch.cuda.get_device_properties(device).name
        return {
            "name": str(name),
            "total": int(total),
            "free": int(free),
            "alloc": int(torch.cuda.memory_allocated(device)),
            "reserved": int(torch.cuda.memory_reserved(device)),
            "peak": int(torch.cuda.max_memory_allocated(device)),
        }
    except Exception:
        return None


def _system_snapshot_psutil() -> dict[str, Any] | None:
    try:
        import psutil

        process = psutil.Process(os.getpid())
        memory = psutil.virtual_memory()
        return {
            "rss": int(process.memory_info().rss),
            "sys_total": int(memory.total),
            "sys_available": int(memory.available),
        }
    except Exception:
        return None


def _system_snapshot_windows() -> dict[str, Any] | None:
    class MemoryStatusEx(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_ulong),
            ("dwMemoryLoad", ctypes.c_ulong),
            ("ullTotalPhys", ctypes.c_ulonglong),
            ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong),
            ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong),
            ("ullAvailVirtual", ctypes.c_ulonglong),
            ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]

    class ProcessMemoryCounters(ctypes.Structure):
        _fields_ = [
            ("cb", ctypes.c_ulong),
            ("PageFaultCount", ctypes.c_ulong),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
        ]

    try:
        status = MemoryStatusEx()
        status.dwLength = ctypes.sizeof(MemoryStatusEx)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return None
        counters = ProcessMemoryCounters()
        counters.cb = ctypes.sizeof(ProcessMemoryCounters)
        handle = ctypes.windll.kernel32.GetCurrentProcess()
        rss: int | None = None
        if ctypes.windll.psapi.GetProcessMemoryInfo(
            handle, ctypes.byref(counters), counters.cb
        ):
            rss = int(counters.WorkingSetSize)
        return {"rss": rss, "sys_total": int(status.ullTotalPhys),
                "sys_available": int(status.ullAvailPhys)}
    except Exception:
        return None


def _system_snapshot_procfs() -> dict[str, Any] | None:
    try:
        rss: int | None = None
        with open("/proc/self/status", encoding="ascii") as handle:
            for line in handle:
                if line.startswith("VmRSS:"):
                    rss = int(line.split()[1]) * 1024
                    break
        values: dict[str, int] = {}
        with open("/proc/meminfo", encoding="ascii") as handle:
            for line in handle:
                key = line.split(":", 1)[0]
                if key in ("MemTotal", "MemAvailable"):
                    values[key] = int(line.split()[1]) * 1024
        if "MemTotal" not in values:
            return None
        return {"rss": rss, "sys_total": values["MemTotal"],
                "sys_available": values.get("MemAvailable")}
    except Exception:
        return None


def system_snapshot() -> dict[str, Any] | None:
    """Process RSS and system-wide physical RAM. psutil first, then a WinAPI or
    /proc fallback so the diagnostics never add a required dependency."""
    snapshot = _system_snapshot_psutil()
    if snapshot is None and os.name == "nt":
        snapshot = _system_snapshot_windows()
    if snapshot is None:
        snapshot = _system_snapshot_procfs()
    return snapshot


def format_resources(
    gpu: dict[str, Any] | None, system: dict[str, Any] | None
) -> str:
    """One compact line: whole-device occupancy first (what tells whether the VRAM
    budget is exhausted), then this process's own footprint and host RAM."""
    parts: list[str] = []
    if gpu is not None:
        parts.append(
            f"gpu[{gpu['name']}]: device_used={gib(gpu['total'] - gpu['free'])}"
            f"/{gib(gpu['total'])} device_free={gib(gpu['free'])}"
            f" | proc_cuda alloc={gib(gpu['alloc'])} reserved={gib(gpu['reserved'])}"
            f" peak={gib(gpu['peak'])}"
        )
    if system is not None:
        sys_used = None
        if system.get("sys_total") is not None and system.get("sys_available") is not None:
            sys_used = system["sys_total"] - system["sys_available"]
        parts.append(
            f"ram: proc_rss={gib(system.get('rss'))}"
            f" sys_used={gib(sys_used)}/{gib(system.get('sys_total'))}"
        )
    return " ".join(parts)


def resources_line(device: torch.device, label: str) -> str:
    """``resources <label>: ...`` snapshot for the log. Always safe to call."""
    body = format_resources(gpu_snapshot(device), system_snapshot())
    if not body:
        return f"resources {label}: (no probe available)"
    return f"resources {label}: {body}"
