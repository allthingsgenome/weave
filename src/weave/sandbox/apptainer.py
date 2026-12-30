"""Apptainer 1.5+ fail-closed OS sandbox backend with private `-W` workdir isolation."""

from __future__ import annotations

import shutil
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

from weave.paths import assert_no_symlinks
from weave.sandbox.base import (
    SandboxMountError,
    SandboxResult,
    SandboxSpec,
    SandboxUnavailableError,
    collect_python_runtime_paths,
    normalize_container_path,
    popen_sandbox_process,
    run_sandbox_process,
    sanitize_sandbox_host_env,
    validate_egress_sock_forbid_host_tmp,
    validate_env_entry,
    validate_mounts_forbid_host_tmp,
    validate_scratch_dir_forbid_host_tmp,
)
from weave.sandbox.cgroups import wrap_argv_with_cgroups

_STRIPPED_HOST_ENV_PREFIXES: tuple[str, ...] = (
    "APPTAINER_",
    "APPTAINERENV_",
    "SINGULARITY_",
    "SINGULARITYENV_",
)


def _assert_safe_apptainer_bind_token(token: str, *, label: str) -> None:
    """Reject delimiter characters that could inject extra Apptainer `-B` specs."""
    if ":" in token or "," in token:
        raise SandboxMountError(
            f"Apptainer {label} cannot contain ':' or ',' delimiter characters: {token!r}"
        )


def _sanitized_host_env() -> dict[str, str]:
    """Strip linker/Python hijack vars and APPTAINER_*/SINGULARITY_* host overrides."""
    return sanitize_sandbox_host_env(extra_prefixes=_STRIPPED_HOST_ENV_PREFIXES)


class ApptainerSandbox:
    """Apptainer container sandbox enforcing `--containall`, `--no-mount tmp`, and private `-W`."""

    def __init__(
        self,
        sif_path: Path,
        *,
        binary: str | None = None,
        bind_python_runtime: bool = True,
        use_cgroups: bool = True,
    ) -> None:
        self._sif_path = Path(sif_path).expanduser().resolve()
        self._binary = binary
        self._bind_python_runtime = bind_python_runtime
        self._use_cgroups = use_cgroups

    @property
    def name(self) -> str:
        return "apptainer"

    @property
    def sif_path(self) -> Path:
        return self._sif_path

    def _resolve_binary(self) -> str | None:
        if self._binary is not None:
            return self._binary
        return shutil.which("apptainer")

    def is_available(self) -> bool:
        return self._resolve_binary() is not None and self._sif_path.is_file()

    def _collect_runtime_paths(self, spec: SandboxSpec) -> list[Path]:
        if not self._bind_python_runtime:
            return []
        explicit_targets = {normalize_container_path(m.container_path) for m in spec.mounts}
        return collect_python_runtime_paths(explicit_targets)

    def _resolve_container_env(
        self,
        spec: SandboxSpec,
        runtime_paths: Sequence[Path],
    ) -> dict[str, str]:
        merged_env: dict[str, str] = {
            "HOME": "/tmp",
            "TMPDIR": "/tmp",
        }
        merged_env.update(spec.env)
        if self._bind_python_runtime and "PATH" not in merged_env:
            path_entries: list[str] = []
            py_bin = Path(sys.prefix).resolve() / "bin"
            if py_bin.is_dir():
                path_entries.append(str(py_bin))
            for rt_path in runtime_paths:
                if rt_path.is_file():
                    parent_str = str(rt_path.parent)
                    if parent_str not in path_entries:
                        path_entries.append(parent_str)
            path_entries.extend(["/usr/local/bin", "/usr/bin", "/bin"])
            merged_env["PATH"] = ":".join(path_entries)

        for key in sorted(merged_env):
            validate_env_entry(key, merged_env[key])

        norm_home = normalize_container_path(merged_env["HOME"])
        _assert_safe_apptainer_bind_token(norm_home, label="HOME path")
        merged_env["HOME"] = norm_home
        return merged_env

    def build_container_env(self, spec: SandboxSpec) -> dict[str, str]:
        """Resolve validated container env vars (defaulting `HOME`/`TMPDIR` to `/tmp`)."""
        runtime_paths = self._collect_runtime_paths(spec)
        return self._resolve_container_env(spec, runtime_paths)

    def build_launcher_env(self, spec: SandboxSpec) -> dict[str, str]:
        """Build sanitized host launcher env forwarding container vars via `APPTAINERENV_<key>`."""
        launcher_env = _sanitized_host_env()
        container_env = self.build_container_env(spec)
        for key in sorted(container_env):
            if key == "HOME":
                # Apptainer ignores APPTAINERENV_HOME (emitting a warning); HOME is set via --home.
                continue
            launcher_env[f"APPTAINERENV_{key}"] = container_env[key]
        return launcher_env

    def build_argv(self, spec: SandboxSpec) -> list[str]:
        apptainer_bin = self._resolve_binary()
        if apptainer_bin is None:
            raise SandboxUnavailableError("apptainer binary is unavailable on PATH")

        if spec.scratch_dir is None:
            raise SandboxMountError(
                "ApptainerSandbox requires a dedicated per-sandbox scratch_dir for -W"
            )
        scratch_dir = validate_scratch_dir_forbid_host_tmp(spec.scratch_dir)
        validate_mounts_forbid_host_tmp(spec.mounts)
        norm_cwd = normalize_container_path(spec.cwd)

        runtime_paths = self._collect_runtime_paths(spec)
        container_env = self._resolve_container_env(spec, runtime_paths)
        norm_home = container_env["HOME"]

        argv: list[str] = [
            apptainer_bin,
            "exec",
            "--containall",
            "--cleanenv",
            "--no-eval",
            "--no-home",
            "--home",
            f":{norm_home}",
            "--no-mount",
            "bind-paths",
            "--no-mount",
            "cwd",
            "--no-mount",
            "tmp",
            "--no-mount",
            "hostfs",
            "-W",
            str(scratch_dir),
        ]

        if spec.network_none:
            argv.extend(["--net", "--network=none"])

        if spec.enable_nv:
            argv.append("--nv")

        argv.append("--writable-tmpfs")
        argv.extend(["--pwd", norm_cwd])

        for rt_path in runtime_paths:
            rt_str = str(rt_path)
            _assert_safe_apptainer_bind_token(rt_str, label="python runtime path")
            argv.extend(["-B", f"{rt_str}:{rt_str}:ro"])

        for mount in spec.mounts:
            host_str = str(mount.host_path.expanduser().resolve(strict=False))
            target = normalize_container_path(mount.container_path)
            if mount.dev_bind and spec.enable_nv and target.startswith("/dev/nvidia"):
                # Apptainer `--nv` mounts host CUDA driver libs and NVIDIA device nodes;
                # GPU visibility is pinned via APPTAINERENV_CUDA_VISIBLE_DEVICES /
                # APPTAINERENV_NVIDIA_VISIBLE_DEVICES.
                continue
            _assert_safe_apptainer_bind_token(host_str, label="mount source")
            _assert_safe_apptainer_bind_token(target, label="mount target")
            mode = "ro" if mount.read_only else "rw"
            argv.extend(["-B", f"{host_str}:{target}:{mode}"])

        if spec.egress_sock is not None:
            sock_str = str(validate_egress_sock_forbid_host_tmp(spec.egress_sock))
            _assert_safe_apptainer_bind_token(sock_str, label="egress socket")
            argv.extend(["-B", f"{sock_str}:/run/weave/egress.sock:rw"])

        argv.append(str(self._sif_path))
        argv.extend(spec.cmd)

        if self._use_cgroups and spec.limits is not None:
            argv = wrap_argv_with_cgroups(argv, spec.limits)
        return argv

    def _prepare_runtime(self, spec: SandboxSpec) -> tuple[list[str], dict[str, str]]:
        if not self.is_available():
            raise SandboxUnavailableError(
                f"Apptainer sandbox unavailable (binary={self._resolve_binary()!r}, "
                f"sif_exists={self._sif_path.is_file()})"
            )
        argv = self.build_argv(spec)
        launcher_env = self.build_launcher_env(spec)
        assert spec.scratch_dir is not None
        scratch_dir = validate_scratch_dir_forbid_host_tmp(spec.scratch_dir)
        scratch_dir.mkdir(parents=True, exist_ok=True)
        assert_no_symlinks(scratch_dir)
        return argv, launcher_env

    def popen(
        self,
        spec: SandboxSpec,
        *,
        stdin: int | None = subprocess.PIPE,
        stdout: int | None = subprocess.PIPE,
        stderr: int | None = subprocess.PIPE,
    ) -> subprocess.Popen[bytes]:
        argv, launcher_env = self._prepare_runtime(spec)
        return popen_sandbox_process(
            argv,
            env=launcher_env,
            stdin=stdin,
            stdout=stdout,
            stderr=stderr,
        )

    def run(
        self,
        spec: SandboxSpec,
        *,
        timeout_s: float | None = None,
        stdin: bytes | None = None,
    ) -> SandboxResult:
        argv, launcher_env = self._prepare_runtime(spec)
        return run_sandbox_process(
            argv,
            env=launcher_env,
            timeout_s=timeout_s,
            stdin=stdin,
        )


__all__ = ["ApptainerSandbox"]
