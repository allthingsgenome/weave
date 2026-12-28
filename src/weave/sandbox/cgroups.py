"""Unprivileged cgroup v2 resource limiting via `systemd-run --user --scope`."""

from __future__ import annotations

import logging
import shutil
import subprocess
from collections.abc import Sequence

from weave.sandbox.base import ResourceLimits, SandboxUnavailableError

logger = logging.getLogger(__name__)


def is_systemd_run_available(binary: str | None = None) -> bool:
    """Return True when `systemd-run --user --scope` is installed and usable."""
    resolved = binary or shutil.which("systemd-run")
    if not resolved:
        return False
    try:
        probe = subprocess.run(
            [resolved, "--user", "--scope", "--quiet", "--", "/bin/true"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=3.0,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return probe.returncode == 0


def build_systemd_run_prefix(limits: ResourceLimits, *, systemd_run_bin: str) -> list[str]:
    """Construct `systemd-run --user --scope` prefix flags for non-empty `ResourceLimits`."""
    prefix: list[str] = [systemd_run_bin, "--user", "--scope", "--quiet"]
    if limits.memory_max is not None:
        prefix.extend(["-p", f"MemoryMax={limits.memory_max}"])
    if limits.tasks_max is not None:
        prefix.extend(["-p", f"TasksMax={limits.tasks_max}"])
    if limits.cpu_quota is not None:
        prefix.extend(["-p", f"CPUQuota={limits.cpu_quota}"])
    prefix.append("--")
    return prefix


def wrap_argv_with_cgroups(
    argv: Sequence[str],
    limits: ResourceLimits | None,
    *,
    binary: str | None = None,
    strict: bool = False,
) -> list[str]:
    """Wrap `argv` in `systemd-run --user --scope` when limits are set and systemd is usable."""
    base = list(argv)
    if limits is None or limits.is_empty():
        return base

    if not is_systemd_run_available(binary=binary):
        if strict:
            raise SandboxUnavailableError(
                "systemd-run --user --scope is unavailable for requested cgroup resource limits"
            )
        logger.warning(
            "systemd-run --user --scope is unavailable; proceeding without cgroup limits (%r)",
            limits,
        )
        return base

    resolved = binary or shutil.which("systemd-run")
    if not resolved:
        if strict:
            raise SandboxUnavailableError("systemd-run binary could not be resolved")
        logger.warning(
            "systemd-run binary could not be resolved; proceeding without cgroup limits (%r)",
            limits,
        )
        return base

    return build_systemd_run_prefix(limits, systemd_run_bin=resolved) + base


__all__ = [
    "build_systemd_run_prefix",
    "is_systemd_run_available",
    "wrap_argv_with_cgroups",
]
