"""Core sandbox protocol, specs, mount guards, and process-group execution helpers."""

from __future__ import annotations

import contextlib
import os
import posixpath
import re
import shutil
import signal
import subprocess
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol, runtime_checkable

import weave
from weave.paths import assert_no_symlinks

_FORBIDDEN_TMP_ROOTS: tuple[Path, ...] = (Path("/tmp"), Path("/var/tmp"))
_STRIPPED_LAUNCHER_ENV_KEYS: frozenset[str] = frozenset(
    {
        "LD_PRELOAD",
        "LD_AUDIT",
        "LD_LIBRARY_PATH",
        "LD_DYNAMIC_WEAK",
        "LD_ORIGIN_PATH",
        "LD_PROFILE",
        "LD_USE_LOAD_BIAS",
        "PYTHONPATH",
        "PYTHONSTARTUP",
        "PYTHONINSPECT",
        "PYTHONHOME",
        "PYTHONUSERBASE",
        "PYTHONEXECUTABLE",
        "PYTHONBREAKPOINT",
    }
)
_MEMORY_MAX_RE = re.compile(
    r"^(?:[0-9]+(?:\.[0-9]+)?(?:%|K|M|G|T|P|E|KiB|MiB|GiB|TiB|PiB|EiB|KB|MB|GB|TB|PB|EB)?|infinity)$"
)
_CPU_QUOTA_RE = re.compile(r"^[0-9]+(?:\.[0-9]+)?%$")


class SandboxError(Exception):
    """Base error for sandbox configuration, isolation, or execution failures."""


class SandboxMountError(SandboxError):
    """Raised when a mount or scratch directory violates host /tmp or path safety invariants."""


class SandboxUnavailableError(SandboxError):
    """Raised fail-closed when no requested OS sandbox backend is available."""


def normalize_container_path(container_path: str) -> str:
    """Validate and normalize an absolute POSIX path inside the sandbox."""
    if not container_path or not isinstance(container_path, str):
        raise SandboxMountError("Container path must be a non-empty string")
    if any(ch in container_path for ch in ("\x00", "\n", "\r")):
        raise SandboxMountError(
            f"Container path contains forbidden control chars: {container_path!r}"
        )
    if not container_path.startswith("/"):
        raise SandboxMountError(f"Container path must be absolute: {container_path!r}")
    norm = posixpath.normpath(container_path)
    # posixpath.normpath preserves a double leading slash ("//tmp"); collapse to a single "/".
    return "/" + norm.lstrip("/")


def validate_env_entry(key: str, value: str) -> None:
    """Validate an environment variable key/value pair for safe CLI forwarding."""
    if not key or any(ch in key for ch in ("=", "\x00", "\n", "\r")):
        raise ValueError(f"Invalid environment variable name: {key!r}")
    if "\x00" in value:
        raise ValueError(f"Environment variable {key!r} value contains NUL byte")


@dataclass(frozen=True)
class MountSpec:
    """Bind mount mapping a host file or directory into a sandbox mount namespace."""

    host_path: Path
    container_path: str
    read_only: bool = True
    forbid_symlinks: bool = False
    exclude_symlink_dirs: frozenset[str] = frozenset()
    dev_bind: bool = False


@dataclass(frozen=True)
class ResourceLimits:
    """Optional unprivileged cgroup v2 limits applied via `systemd-run --user --scope`."""

    memory_max: str | None = None
    tasks_max: int | None = None
    cpu_quota: str | None = None

    def __post_init__(self) -> None:
        if self.memory_max is not None and not _MEMORY_MAX_RE.fullmatch(self.memory_max):
            raise ValueError(f"Invalid systemd MemoryMax value: {self.memory_max!r}")
        if self.tasks_max is not None and (
            isinstance(self.tasks_max, bool) or self.tasks_max < 1
        ):
            raise ValueError(f"Invalid systemd TasksMax value: {self.tasks_max!r}")
        if self.cpu_quota is not None:
            if not _CPU_QUOTA_RE.fullmatch(self.cpu_quota):
                raise ValueError(f"Invalid systemd CPUQuota value: {self.cpu_quota!r}")
            if float(self.cpu_quota[:-1]) <= 0.0:
                raise ValueError(f"systemd CPUQuota must be > 0%: {self.cpu_quota!r}")

    def is_empty(self) -> bool:
        """Return True when no cgroup resource limits are configured."""
        return self.memory_max is None and self.tasks_max is None and self.cpu_quota is None


@dataclass(frozen=True)
class SandboxSpec:
    """Complete isolated execution request for a `SandboxBackend`."""

    cmd: list[str]
    cwd: str
    mounts: list[MountSpec] = field(default_factory=list)
    env: dict[str, str] = field(default_factory=dict)
    network_none: bool = True
    egress_sock: Path | None = None
    scratch_dir: Path | None = None
    limits: ResourceLimits | None = None
    enable_nv: bool = False

    def __post_init__(self) -> None:
        if not self.cmd:
            raise ValueError("SandboxSpec.cmd must be non-empty")
        for token in self.cmd:
            if "\x00" in token:
                raise ValueError("SandboxSpec.cmd entries cannot contain NUL bytes")
        if not self.cwd or not self.cwd.startswith("/"):
            raise ValueError(f"SandboxSpec.cwd must be an absolute path: {self.cwd!r}")
        if any(ch in self.cwd for ch in ("\x00", "\n", "\r")):
            raise ValueError(f"SandboxSpec.cwd contains forbidden control chars: {self.cwd!r}")
        for key, value in self.env.items():
            validate_env_entry(key, value)


@dataclass(frozen=True)
class SandboxResult:
    """Completed result of a sandboxed command execution."""

    returncode: int
    stdout: bytes
    stderr: bytes
    argv: list[str]
    timed_out: bool = False


@runtime_checkable
class SandboxBackend(Protocol):
    """Pluggable OS isolation backend (`bwrap`, `apptainer`, etc.)."""

    @property
    def name(self) -> str: ...

    def is_available(self) -> bool: ...

    def build_argv(self, spec: SandboxSpec) -> list[str]: ...

    def run(
        self,
        spec: SandboxSpec,
        *,
        timeout_s: float | None = None,
        stdin: bytes | None = None,
    ) -> SandboxResult: ...

    def popen(
        self,
        spec: SandboxSpec,
        *,
        stdin: int | None = subprocess.PIPE,
        stdout: int | None = subprocess.PIPE,
        stderr: int | None = subprocess.PIPE,
    ) -> subprocess.Popen[bytes]: ...


def _assert_host_path_not_tmp(candidate: Path, *, original: Path) -> None:
    """Reject host `/tmp`, `/var/tmp`, any child under them, and ancestors exposing them."""
    for tmp_root in _FORBIDDEN_TMP_ROOTS:
        # Rejecting ancestors catches `/`, `/var`, `/tmp`, and `/var/tmp`.
        # Rejecting descendants catches all children under `/tmp/*` and `/var/tmp/*`.
        if tmp_root.is_relative_to(candidate) or candidate.is_relative_to(tmp_root):
            raise SandboxMountError(
                f"Host path {original} (resolved {candidate}) touches forbidden host tmp root "
                f"{tmp_root}"
            )


def _validate_host_path_common(host_path: Path) -> Path:
    """Validate a host path string, check lexical/resolved tmp rules, and forbid direct symlinks."""
    raw = str(host_path)
    if not raw or any(ch in raw for ch in ("\x00", "\n", "\r")):
        raise SandboxMountError(f"Invalid host mount path: {host_path!r}")

    expanded = Path(os.path.expanduser(raw))
    lexical = Path("/" + posixpath.normpath(os.path.abspath(str(expanded))).lstrip("/"))
    try:
        resolved = expanded.resolve(strict=False)
    except (OSError, RuntimeError) as exc:
        raise SandboxMountError(f"Unable to resolve host mount path {host_path!r}: {exc}") from exc

    _assert_host_path_not_tmp(lexical, original=host_path)
    _assert_host_path_not_tmp(resolved, original=host_path)

    if os.path.islink(expanded):
        raise SandboxMountError(f"Symlinked mount source is disallowed: {host_path}")
    return resolved


def validate_mounts_forbid_host_tmp(mounts: Sequence[MountSpec]) -> None:
    """Fail closed if any mount touches host /tmp, /var/tmp, tmux sockets, or forbidden targets."""
    for mount in mounts:
        norm_container = normalize_container_path(mount.container_path)
        if norm_container == "/":
            raise SandboxMountError("Mounting directly over container root '/' is forbidden")
        if (
            norm_container in {"/tmp", "/var/tmp"}
            or norm_container.startswith("/tmp/")
            or norm_container.startswith("/var/tmp/")
        ):
            raise SandboxMountError(
                f"Container mount target {mount.container_path!r} targets forbidden tmp path "
                f"{norm_container!r}"
            )

        _validate_host_path_common(mount.host_path)
        expanded = Path(os.path.expanduser(str(mount.host_path)))
        if mount.forbid_symlinks and os.path.lexists(expanded):
            assert_no_symlinks(expanded, exclude_dirs=mount.exclude_symlink_dirs)


def validate_egress_sock_forbid_host_tmp(sock_path: Path) -> Path:
    """Validate an egress UDS path before bind-mounting it at `/run/weave/egress.sock`."""
    return _validate_host_path_common(sock_path)


def validate_scratch_dir_forbid_host_tmp(scratch_dir: Path) -> Path:
    """Validate a per-sandbox scratch directory passed to Apptainer `-W`."""
    resolved = _validate_host_path_common(scratch_dir)
    if resolved == Path.home().resolve():
        raise SandboxMountError(
            f"Sandbox scratch_dir cannot be user HOME directory: {resolved}"
        )
    expanded = Path(os.path.expanduser(str(scratch_dir)))
    if os.path.lexists(expanded):
        assert_no_symlinks(expanded)
    return resolved


def sanitize_sandbox_host_env(*, extra_prefixes: tuple[str, ...] = ()) -> dict[str, str]:
    """Strip linker/Python hijack vars (and optional prefixes) from sandbox launcher host env."""
    return {
        key: value
        for key, value in os.environ.items()
        if key not in _STRIPPED_LAUNCHER_ENV_KEYS
        and not (extra_prefixes and key.startswith(extra_prefixes))
    }


def collect_python_runtime_paths(explicit_targets: set[str]) -> list[Path]:
    """Collect active Python/weave/pixi runtime paths to bind `:ro` without exposing `$HOME`."""
    candidates: list[Path] = []
    for raw in (sys.base_prefix, sys.prefix):
        path = Path(raw).resolve()
        if path.exists():
            candidates.append(path)

    weave_file = getattr(weave, "__file__", None)
    if weave_file:
        weave_pkg_dir = Path(weave_file).resolve().parent
        if weave_pkg_dir.exists():
            candidates.append(weave_pkg_dir)

    pixi_bin = shutil.which("pixi")
    if pixi_bin:
        pixi_path = Path(pixi_bin)
        if pixi_path.is_file():
            candidates.append(pixi_path.resolve())

    usr_root = Path("/usr")
    tmp_root = Path("/tmp")
    var_tmp_root = Path("/var/tmp")
    selected: list[Path] = []
    for candidate in sorted(candidates, key=lambda p: (len(p.parts), str(p))):
        if candidate.is_relative_to(usr_root):
            continue
        if candidate.is_relative_to(tmp_root) or candidate.is_relative_to(var_tmp_root):
            continue
        cand_str = str(candidate)
        if cand_str in explicit_targets:
            continue
        if any(
            candidate == existing or candidate.is_relative_to(existing)
            for existing in selected
        ):
            continue
        selected.append(candidate)
    return selected


def popen_sandbox_process(
    argv: Sequence[str],
    *,
    env: Mapping[str, str] | None = None,
    stdin: int | None = subprocess.PIPE,
    stdout: int | None = subprocess.PIPE,
    stderr: int | None = subprocess.PIPE,
    pass_fds: Sequence[int] = (),
) -> subprocess.Popen[bytes]:
    """Launch a sandbox subprocess in its own process group for reliable teardown."""
    return subprocess.Popen(
        list(argv),
        env=dict(env) if env is not None else None,
        stdin=stdin,
        stdout=stdout,
        stderr=stderr,
        pass_fds=tuple(pass_fds),
        start_new_session=True,
    )


def _terminate_process_group(proc: subprocess.Popen[bytes], grace_s: float = 2.0) -> None:
    """Terminate an entire subprocess group (`SIGTERM` -> grace -> `SIGKILL`)."""
    try:
        pgid = os.getpgid(proc.pid)
    except ProcessLookupError:
        return

    try:
        os.killpg(pgid, signal.SIGTERM)
    except ProcessLookupError:
        return

    try:
        proc.wait(timeout=grace_s)
        return
    except subprocess.TimeoutExpired:
        pass

    with contextlib.suppress(ProcessLookupError):
        os.killpg(pgid, signal.SIGKILL)
    with contextlib.suppress(subprocess.TimeoutExpired):
        proc.wait(timeout=grace_s)


def run_sandbox_process(
    argv: Sequence[str],
    *,
    env: Mapping[str, str] | None = None,
    timeout_s: float | None = None,
    stdin: bytes | None = None,
    pass_fds: Sequence[int] = (),
) -> SandboxResult:
    """Execute a sandbox argv with timeout handling and process-group cleanup."""
    argv_list = list(argv)
    proc = popen_sandbox_process(
        argv_list,
        env=env,
        stdin=subprocess.PIPE if stdin is not None else subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        pass_fds=pass_fds,
    )
    try:
        stdout_bytes, stderr_bytes = proc.communicate(input=stdin, timeout=timeout_s)
        return SandboxResult(
            returncode=proc.returncode,
            stdout=stdout_bytes,
            stderr=stderr_bytes,
            argv=argv_list,
            timed_out=False,
        )
    except subprocess.TimeoutExpired:
        _terminate_process_group(proc)
        try:
            stdout_bytes, stderr_bytes = proc.communicate(timeout=2.0)
        except subprocess.TimeoutExpired:
            stdout_bytes, stderr_bytes = b"", b""
        rc = proc.returncode if proc.returncode is not None else -signal.SIGKILL
        return SandboxResult(
            returncode=rc,
            stdout=stdout_bytes,
            stderr=stderr_bytes,
            argv=argv_list,
            timed_out=True,
        )
    except BaseException:
        _terminate_process_group(proc)
        raise


__all__ = [
    "MountSpec",
    "ResourceLimits",
    "SandboxBackend",
    "SandboxError",
    "SandboxMountError",
    "SandboxResult",
    "SandboxSpec",
    "SandboxUnavailableError",
    "collect_python_runtime_paths",
    "normalize_container_path",
    "popen_sandbox_process",
    "run_sandbox_process",
    "sanitize_sandbox_host_env",
    "validate_egress_sock_forbid_host_tmp",
    "validate_env_entry",
    "validate_mounts_forbid_host_tmp",
    "validate_scratch_dir_forbid_host_tmp",
]
