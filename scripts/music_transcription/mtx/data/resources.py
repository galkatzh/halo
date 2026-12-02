"""How much of the machine a job may use: worker counts from free memory and the CPU quota, never `cpu_count()`.

Both the host (`/proc/meminfo`) and every cgroup level above this process (`memory.max`, `cpu.max`) are read, so a
job started under a memory cap or a CPU quota (systemd-run, docker, Modal) sizes itself to that cap.
"""

from __future__ import annotations

import math
import os
from pathlib import Path

_CGROUP_ROOT = Path("/sys/fs/cgroup")
# Memory kept free for the parent process and the page cache when sizing a pool.
_HEADROOM_GB = 1.0


def _cgroup_dirs() -> list[Path]:
    """This process's cgroup v2 directory and its ancestors, innermost first; empty off cgroup v2."""
    try:
        line = next(ln for ln in Path("/proc/self/cgroup").read_text().splitlines() if ln.startswith("0::"))
    except (OSError, StopIteration):
        return []
    path = _CGROUP_ROOT / line[3:].lstrip("/")
    dirs = []
    while path.is_relative_to(_CGROUP_ROOT):
        dirs.append(path)
        if path == _CGROUP_ROOT:
            break
        path = path.parent
    return dirs


def read_available_memory_gb() -> float:
    """Memory this process can still take: the host's MemAvailable, capped by every cgroup's unused limit."""
    meminfo = Path("/proc/meminfo").read_text()
    kb = next(int(ln.split()[1]) for ln in meminfo.splitlines() if ln.startswith("MemAvailable:"))
    available = kb / 2**20
    for d in _cgroup_dirs():
        try:
            limit = (d / "memory.max").read_text().strip()
            current = int((d / "memory.current").read_text())
        except OSError:
            continue
        if limit != "max":
            available = min(available, (int(limit) - current) / 2**30)
    return available


def read_cpu_limit() -> int:
    """CPUs this process may use: its affinity, capped by every cgroup's `cpu.max` quota."""
    cpus = float(len(os.sched_getaffinity(0)))
    for d in _cgroup_dirs():
        try:
            quota, period = (d / "cpu.max").read_text().split()
        except (OSError, ValueError):
            continue
        if quota != "max":
            cpus = min(cpus, int(quota) / int(period))
    return max(1, math.floor(cpus))


def resolve_workers(requested: int | None, per_worker_gb: float, max_memory_gb: float | None = None) -> int:
    """Pool size: `requested` if given, else what memory (`max_memory_gb` or what is free) and CPUs allow.

    Raises when even one worker does not fit, rather than letting the kernel kill something else.
    """
    budget = read_available_memory_gb() if max_memory_gb is None else max_memory_gb
    fit = math.floor((budget - _HEADROOM_GB) / per_worker_gb)
    if fit < 1:
        raise MemoryError(
            f"{budget:.1f} GB available fits no worker of {per_worker_gb} GB; free memory or raise --max-memory-gb"
        )
    if requested is not None:
        if requested > fit:
            raise MemoryError(f"--workers {requested} needs ~{requested * per_worker_gb:.1f} GB; {budget:.1f} GB free")
        return requested
    return max(1, min(fit, read_cpu_limit()))
