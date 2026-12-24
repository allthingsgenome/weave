"""Pluggable fail-closed OS sandbox backends (`bwrap`, `apptainer`), cgroups, and net relay."""

from __future__ import annotations

from pathlib import Path

from weave.sandbox.apptainer import ApptainerSandbox
from weave.sandbox.base import (
    MountSpec,
    ResourceLimits,
    SandboxBackend,
    SandboxError,
    SandboxMountError,
    SandboxResult,
    SandboxSpec,
    SandboxUnavailableError,
    validate_mounts_forbid_host_tmp,
)
from weave.sandbox.bwrap import BwrapSandbox
from weave.sandbox.cgroups import is_systemd_run_available, wrap_argv_with_cgroups


def select_sandbox_backend(
    preferred: str = "auto",
    *,
    sif_path: Path | None = None,
) -> SandboxBackend:
    """Select an available fail-closed OS sandbox backend (`bwrap` preferred over `apptainer`)."""
    choice = preferred.strip().lower()
    if choice == "auto":
        bwrap = BwrapSandbox()
        if bwrap.is_available():
            return bwrap
        if sif_path is not None:
            apptainer = ApptainerSandbox(sif_path=sif_path)
            if apptainer.is_available():
                return apptainer
        raise SandboxUnavailableError(
            "No fail-closed OS sandbox backend available: bwrap not found and "
            "Apptainer backend/SIF image is unavailable"
        )

    if choice == "bwrap":
        bwrap = BwrapSandbox()
        if bwrap.is_available():
            return bwrap
        raise SandboxUnavailableError("Requested sandbox backend 'bwrap' is unavailable on PATH")

    if choice == "apptainer":
        if sif_path is None:
            raise SandboxUnavailableError(
                "Requested sandbox backend 'apptainer' requires an existing sif_path"
            )
        apptainer = ApptainerSandbox(sif_path=sif_path)
        if apptainer.is_available():
            return apptainer
        raise SandboxUnavailableError(
            f"Requested sandbox backend 'apptainer' is unavailable (sif_path={sif_path})"
        )

    raise SandboxUnavailableError(
        f"Unsupported sandbox backend {preferred!r}; unsandboxed host execution is forbidden"
    )


__all__ = [
    "ApptainerSandbox",
    "BwrapSandbox",
    "MountSpec",
    "ResourceLimits",
    "SandboxBackend",
    "SandboxError",
    "SandboxMountError",
    "SandboxResult",
    "SandboxSpec",
    "SandboxUnavailableError",
    "is_systemd_run_available",
    "select_sandbox_backend",
    "validate_mounts_forbid_host_tmp",
    "wrap_argv_with_cgroups",
]
