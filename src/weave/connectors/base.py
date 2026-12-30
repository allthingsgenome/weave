"""Core compute connector protocol, typed contracts, and process-group registry."""

from __future__ import annotations

import contextlib
import errno
import math
import os
import re
import signal
import stat
import subprocess
import threading
import time
import uuid
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field

from weave.paths import (
    PathContainmentError,
    SymlinkViolationError,
    open_dir_nofollow,
)
from weave.sandbox.base import MountSpec, ResourceLimits
from weave.types import GpuSkuInfo, ResourceSpec, normalize_gpu_shape


class ConnectorError(RuntimeError):
    """Base error for compute connector provisioning, staging, and execution."""

    retryable: bool = True

    def __init__(self, *args: object, retryable: bool | None = None) -> None:
        super().__init__(*args)
        if retryable is not None:
            self.retryable = bool(retryable)


class ConnectorCancelledError(ConnectorError):
    """Raised when a connector operation is aborted due to an active stop request."""

    retryable: bool = False


class CapacityUnavailableError(ConnectorError):
    """Raised when requested backend or accelerator capacity is unavailable."""

    retryable: bool = True


class ConnectorAuthError(CapacityUnavailableError):
    """Raised on authentication/authorization failure (non-retryable fail-fast)."""

    retryable: bool = False


class InvalidSkuError(CapacityUnavailableError):
    """Raised when a requested GPU/TPU SKU is unrecognized or invalid (non-retryable)."""

    retryable: bool = False


class ConnectorPolicyError(CapacityUnavailableError):
    """Raised when requested or probed resources violate campaign policy (non-retryable)."""

    retryable: bool = False


class WorkerPreemptedError(ConnectorError):
    """Raised when an allocated remote worker is reclaimed/preempted."""


class SyncIntegrityError(ConnectorError):
    """Raised when chunked transfer or checkpoint verification fails integrity checks."""


_AUTH_FAIL_FAST_PATTERNS: tuple[str, ...] = (
    "invalid oauth",
    "unauthorized",
    "invalid_grant",
    "token expired",
    "re-authenticate",
    "authentication failed",
    "http 401",
    "http 403",
    "permission denied",
    "invalid credentials",
    "not logged in",
)

_BUDGET_FAIL_FAST_PATTERNS: tuple[str, ...] = (
    "reserve_budget",
    "reserve_ccu",
    "<= reserve",
    "below reserve",
    "budget exhausted",
    "insufficient compute units",
)

_BUDGET_BALANCE_RESERVE_RE = re.compile(r"\bbalance\b.*<=")

_POLICY_FAIL_FAST_PATTERNS: tuple[str, ...] = (
    "disallowed by policy",
    "allow_high_burn",
    "allowed_gpus",
    "allowed_backends",
)

_INVALID_SKU_FAIL_FAST_PATTERNS: tuple[str, ...] = (
    "invalid gpu",
    "unknown gpu",
    "unknown tpu",
    "invalid sku",
    "unsupported gpu",
    "unsupported accelerator",
    "no such gpu",
    "invalid choice",
    "unrecognized gpu",
)

_TRANSIENT_CAPACITY_PATTERNS: tuple[str, ...] = (
    "412",
    "allocation refused",
    "precondition failed",
    "too many active sessions",
    "capacity limit",
    "timed out",
    "timeout",
    "429",
    "502",
    "503",
    "504",
    "temporarily unavailable",
    "try again",
    "connection was lost",
    "websocket",
    "broken pipe",
    "connection reset",
    "rate limit",
    "too many requests",
)


def is_fail_fast_connector_error(exc: BaseException, reason: str = "") -> bool:
    """Return True when `exc` / `reason` is non-retryable and must abort capacity polling."""
    if isinstance(exc, (ConnectorCancelledError, KeyboardInterrupt, SystemExit)):
        return True
    if isinstance(exc, (PermissionError, ValueError, KeyError, TypeError)):
        return True
    if isinstance(exc, (ConnectorAuthError, InvalidSkuError, ConnectorPolicyError)):
        return True
    if getattr(exc, "retryable", True) is False:
        return True
    if isinstance(exc, RuntimeError) and not isinstance(exc, (ConnectorError, TimeoutError)):
        return True

    text = f"{exc} {reason}".strip().lower()
    if any(pat in text for pat in _AUTH_FAIL_FAST_PATTERNS):
        return True
    if any(pat in text for pat in _BUDGET_FAIL_FAST_PATTERNS) or _BUDGET_BALANCE_RESERVE_RE.search(
        text
    ):
        return True
    if any(pat in text for pat in _POLICY_FAIL_FAST_PATTERNS):
        return True
    if any(pat in text for pat in _INVALID_SKU_FAIL_FAST_PATTERNS):
        return True
    return bool(
        ("unavailable" in text or "no colab apptainer sif" in text)
        and (
            "sif" in text
            or "binary" in text
            or "binaries" in text
            or "sandbox backend" in text
        )
    )


def is_transient_capacity_error(exc: BaseException, reason: str = "") -> bool:
    """Return True when `exc` / `reason` represents transient capacity/network unavailability."""
    if is_fail_fast_connector_error(exc, reason=reason):
        return False
    if isinstance(exc, (CapacityUnavailableError, TimeoutError)):
        return True
    if isinstance(exc, ConnectorError):
        text = f"{exc} {reason}".strip().lower()
        return any(pat in text for pat in _TRANSIENT_CAPACITY_PATTERNS)
    return False


class JobState(StrEnum):
    """Execution lifecycle state for jobs run through a `ComputeConnector`."""

    PENDING = "PENDING"
    RUNNING = "RUNNING"
    SUCCEEDED = "SUCCEEDED"
    FAILED = "FAILED"
    PREEMPTED = "PREEMPTED"
    CANCELLED = "CANCELLED"


class CapacityQuote(BaseModel):
    """Pre-flight capacity and cost probe returned by `ComputeConnector.probe`."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    backend: str = Field(min_length=1)
    available: bool = True
    gpu_shape: str | None = None
    estimated_burn_rate_per_hr: float = Field(default=0.0, ge=0.0)
    available_budget: float | None = Field(default=None, ge=0.0)
    budget_unit: str = Field(default="ccu", min_length=1)
    reason: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)


class WorkerHandle(BaseModel):
    """Handle identifying a provisioned warm or ephemeral compute worker."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    lease_id: str = Field(min_length=1)
    backend: str = Field(min_length=1)
    worker_ref: str = Field(min_length=1)
    gpu_shape: str | None = None
    work_dir: str = Field(default="/workspace", min_length=1)
    dataset_sha256: str | None = None
    burn_rate_per_hr: float = Field(default=0.0, ge=0.0)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    metadata: dict[str, Any] = Field(default_factory=dict)


class StageManifest(BaseModel):
    """Verification manifest returned by `ComputeConnector.stage_in`."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    remote_path: str = Field(min_length=1)
    local_path: Path
    sha256: str = Field(min_length=1)
    total_bytes: int = Field(default=0, ge=0)
    file_count: int = Field(default=0, ge=0)
    chunk_count: int = Field(default=0, ge=0)
    cached_hit: bool = False
    metadata: dict[str, Any] = Field(default_factory=dict)


class VerifiedManifest(BaseModel):
    """Cryptographically verified download manifest returned by `ComputeConnector.stage_out`."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    remote_path: str = Field(min_length=1)
    local_path: Path
    sha256: str = Field(min_length=1)
    total_bytes: int = Field(default=0, ge=0)
    file_count: int = Field(default=0, ge=0)
    chunk_count: int = Field(default=0, ge=0)
    verified: bool = True
    synced_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    metadata: dict[str, Any] = Field(default_factory=dict)


class JobSpec(BaseModel):
    """Job launch specification passed to `ComputeConnector.submit`."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    job_id: str = Field(default_factory=lambda: f"job-{uuid.uuid4().hex[:12]}", min_length=1)
    cmd: list[str] = Field(min_length=1)
    cwd: str = Field(default="/workspace", min_length=1)
    env: dict[str, str] = Field(default_factory=dict)
    detach: bool = False
    heartbeat_s: int = Field(default=45, ge=1)
    idle_self_destruct_s: int = Field(default=900, ge=1)
    hard_ttl_s: int = Field(default=43200, ge=1)
    checkpoint_dir: str | None = None
    mounts: list[MountSpec] = Field(default_factory=list)
    network_none: bool = True
    egress_sock: Path | None = None
    scratch_dir: Path | None = None
    limits: ResourceLimits | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class JobRef(BaseModel):
    """Opaque handle for a submitted job used by `poll` and `tail_logs`."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    job_id: str = Field(min_length=1)
    lease_id: str = Field(min_length=1)
    backend: str = Field(min_length=1)
    worker_ref: str = Field(min_length=1)
    work_dir: str = Field(min_length=1)
    log_path: str | None = None
    state_path: str | None = None
    submitted_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    metadata: dict[str, Any] = Field(default_factory=dict)


class JobStatus(BaseModel):
    """Live or terminal execution status returned by `ComputeConnector.poll`."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    job_id: str = Field(min_length=1)
    state: JobState
    exit_code: int | None = None
    pid: int | None = None
    pgid: int | None = None
    started_at: datetime | None = None
    finished_at: datetime | None = None
    heartbeat_at: datetime | None = None
    error: str | None = None
    preempted: bool = False
    gpu_stats: dict[str, Any] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)


class HeartbeatStatus(BaseModel):
    """Worker health and accelerator telemetry returned by `ComputeConnector.heartbeat`."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    lease_id: str = Field(min_length=1)
    alive: bool
    preempted: bool = False
    gpu_shape: str | None = None
    vram_used_mb: float | None = Field(default=None, ge=0.0)
    vram_total_mb: float | None = Field(default=None, ge=0.0)
    gpu_util_pct: float | None = Field(default=None, ge=0.0)
    burn_rate_per_hr: float | None = Field(default=None, ge=0.0)
    remaining_budget: float | None = Field(default=None, ge=0.0)
    checked_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    message: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)


@runtime_checkable
class ComputeConnector(Protocol):
    """Pluggable 7-verb compute execution protocol (`local`, `colab`, `ssh`, ...).

    In addition to the required methods below, connectors may optionally expose
    hooks resolved dynamically via ``getattr`` so minimal connectors remain valid
    ``isinstance(obj, ComputeConnector)`` instances:

    - ``from_policy(cls, policy: CampaignPolicy) -> ComputeConnector``
    - ``docs_path: Path | str | None`` (or ``docs_path() -> Path | None``): Markdown
      guide (or directory of ``*.md`` guides) staged read-only into Zone 2 ``/lab/compute/``.
    - ``gpu_catalog: Mapping[str, GpuSkuInfo]`` (or ``gpu_catalog() -> Mapping[str, GpuSkuInfo]``):
      Backend-specific GPU/accelerator VRAM & burn-rate catalog for ``--min-vram-gb``
      and ``allow_high_burn`` enforcement.
    - ``configure_callbacks(*, on_budget_trip=..., prior_spend_fn=...)``
    - ``configure_acquisition(*, acquire_retries=..., acquire_interval_s=...)``
    - ``request_stop(*, grace_s=3.0) -> int`` and ``is_stop_requested: bool``
    - ``create_checkpoint_mirror_worker(...) -> CheckpointMirrorWorker``
    - ``clean_remote_pgids(handle, *, allow_during_stop=False) -> int``
    - ``prepare_isolated_eval_dir(handle, eval_id) -> str`` and ``remove_remote_dir(handle, path)``
    - ``can_batch_pool_probe() -> bool`` and ``provision_pool_round(...) -> WorkerHandle | None``
    """

    @property
    def name(self) -> str: ...

    def probe(self, spec: ResourceSpec) -> CapacityQuote: ...

    def provision(
        self,
        spec: ResourceSpec,
        *,
        lease_id: str,
        hard_ttl_s: int = 43200,
        idle_reap_s: int = 900,
    ) -> WorkerHandle: ...

    def stage_in(
        self,
        handle: WorkerHandle,
        local_src: Path,
        remote_dst: str,
        *,
        cache_sha256: str | None = None,
        exclude_dirs: frozenset[str] = frozenset(),
    ) -> StageManifest: ...

    def submit(self, handle: WorkerHandle, job: JobSpec) -> JobRef: ...

    def poll(self, ref: JobRef) -> JobStatus: ...

    def tail_logs(
        self,
        ref: JobRef,
        *,
        offset: int = 0,
        max_bytes: int = 65536,
    ) -> tuple[bytes, int]: ...

    def stage_out(
        self,
        handle: WorkerHandle,
        remote_src: str,
        local_dst: Path,
    ) -> VerifiedManifest: ...

    def heartbeat(self, handle: WorkerHandle) -> HeartbeatStatus: ...

    def terminate(self, handle: WorkerHandle) -> None: ...

    def list_leases(self) -> list[WorkerHandle]: ...


def _validate_docs_tree_fd(cur_fd: int, root_label: str) -> None:
    """Recursively verify no symlinks exist beneath an already-anchored directory fd."""
    for entry in sorted(os.scandir(cur_fd), key=lambda e: e.name):
        child_label = f"{root_label}/{entry.name}"
        if entry.is_symlink():
            raise SymlinkViolationError(f"Symlink disallowed in connector docs: {child_label}")
        if entry.is_dir(follow_symlinks=False):
            try:
                sub_fd = os.open(
                    entry.name,
                    os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                    dir_fd=cur_fd,
                )
            except OSError as exc:
                if exc.errno == errno.ELOOP:
                    raise SymlinkViolationError(
                        f"Symlink disallowed in connector docs: {child_label}"
                    ) from exc
                raise
            try:
                _validate_docs_tree_fd(sub_fd, child_label)
            finally:
                os.close(sub_fd)


def resolve_connector_gpu_catalog(connector: Any) -> dict[str, GpuSkuInfo] | None:
    """Resolve optional plugin-supplied `gpu_catalog` mapping from `connector`."""
    raw_attr = getattr(connector, "gpu_catalog", None)
    if raw_attr is None:
        return None
    raw_catalog = raw_attr() if callable(raw_attr) else raw_attr
    if raw_catalog is None:
        return None
    if not isinstance(raw_catalog, Mapping):
        raise TypeError(
            f"Connector {getattr(connector, 'name', connector)!r} gpu_catalog must be a Mapping, "
            f"got {type(raw_catalog).__name__}"
        )
    catalog: dict[str, GpuSkuInfo] = {}
    for key, info in raw_catalog.items():
        if not isinstance(key, str):
            raise ValueError(
                f"Connector gpu_catalog key must be a non-empty string, got {key!r}"
            )
        norm_key = normalize_gpu_shape(key)
        if not norm_key:
            raise ValueError(
                f"Connector gpu_catalog key must be non-empty, got {key!r}"
            )
        if not isinstance(info, GpuSkuInfo):
            raise TypeError(
                f"Connector gpu_catalog[{key!r}] must be a GpuSkuInfo, got {type(info).__name__}"
            )
        if not isinstance(info.shape, str):
            raise ValueError(
                f"Connector gpu_catalog[{key!r}].shape must be a non-empty string, "
                f"got {info.shape!r}"
            )
        norm_shape = normalize_gpu_shape(info.shape)
        if not norm_shape:
            raise ValueError(
                f"Connector gpu_catalog[{key!r}].shape must be non-empty, got {info.shape!r}"
            )
        if norm_shape != norm_key:
            raise ValueError(
                f"Connector gpu_catalog key {key!r} (normalized {norm_key!r}) does not match "
                f"info.shape {info.shape!r} (normalized {norm_shape!r})"
            )
        for field_name, val in (
            ("vram_gb", info.vram_gb),
            ("default_burn_rate_per_hr", info.default_burn_rate_per_hr),
        ):
            if (
                isinstance(val, bool)
                or not isinstance(val, (int, float))
                or not math.isfinite(float(val))
                or float(val) < 0.0
            ):
                raise ValueError(
                    f"Connector gpu_catalog[{key!r}].{field_name} must be a finite number >= 0, "
                    f"got {val!r}"
                )
        if not isinstance(info.high_burn, bool):
            raise ValueError(
                f"Connector gpu_catalog[{key!r}].high_burn must be a bool, "
                f"got {info.high_burn!r}"
            )
        if norm_key in catalog:
            raise ValueError(
                f"Duplicate normalized key {norm_key!r} in connector gpu_catalog"
            )
        catalog[norm_key] = GpuSkuInfo(
            shape=norm_shape,
            vram_gb=float(info.vram_gb),
            default_burn_rate_per_hr=float(info.default_burn_rate_per_hr),
            high_burn=info.high_burn,
            kind=info.kind,
        )
    return catalog or None


def resolve_connector_docs_path(connector: Any) -> Path | None:
    """Resolve and validate optional plugin-supplied `docs_path` (`*.md` file or directory)."""
    raw_attr = getattr(connector, "docs_path", None)
    if raw_attr is None:
        return None
    raw_path = raw_attr() if callable(raw_attr) else raw_attr
    if raw_path is None:
        return None
    if not isinstance(raw_path, (str, os.PathLike)):
        raise TypeError(
            f"Connector docs_path must be a path or string, got {type(raw_path).__name__}"
        )
    raw_str = os.fspath(raw_path)
    if "\x00" in raw_str:
        raise PathContainmentError(f"NUL byte disallowed in connector docs_path: {raw_path!r}")
    path = Path(raw_str).expanduser()
    if os.path.islink(path):
        raise SymlinkViolationError(f"Symlink disallowed in connector docs_path: {path}")

    if path.name in ("", ".", ".."):
        resolved_path = path.resolve()
    else:
        resolved_path = path.parent.resolve() / path.name
        if os.path.islink(resolved_path):
            raise SymlinkViolationError(
                f"Symlink disallowed in connector docs_path: {resolved_path}"
            )

    if not os.path.lexists(resolved_path):
        return None

    if resolved_path.is_file():
        if resolved_path.suffix != ".md":
            raise PathContainmentError(
                f"Connector docs_path file must have .md suffix: {resolved_path}"
            )
        try:
            fd = os.open(
                str(resolved_path),
                os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK,
            )
        except OSError as exc:
            if exc.errno == errno.ELOOP:
                raise SymlinkViolationError(
                    f"Symlink disallowed in connector docs_path: {resolved_path}"
                ) from exc
            if exc.errno == errno.ENXIO:
                raise PathContainmentError(
                    f"Connector docs_path must be a regular .md file: {resolved_path}"
                ) from exc
            raise
        try:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode):
                raise PathContainmentError(
                    f"Connector docs_path must be a regular .md file: {resolved_path}"
                )
        finally:
            os.close(fd)
        return resolved_path

    if resolved_path.is_dir():
        root_fd = open_dir_nofollow(
            resolved_path, create=False, anchor_root=resolved_path
        )
        try:
            _validate_docs_tree_fd(root_fd, str(resolved_path))
        finally:
            os.close(root_fd)
        return resolved_path

    raise PathContainmentError(
        f"Connector docs_path must be a regular .md file or directory: {resolved_path}"
    )


def _signal_proc_group(proc: subprocess.Popen[bytes], sig: int) -> None:
    """Send `sig` to `proc`'s process group if alive, falling back to `proc.send_signal`."""
    try:
        pgid = os.getpgid(proc.pid)
    except ProcessLookupError:
        return
    except OSError:
        with contextlib.suppress(ProcessLookupError, OSError):
            proc.send_signal(sig)
        return
    if pgid <= 0 or pgid == os.getpgrp():
        with contextlib.suppress(ProcessLookupError, OSError):
            proc.send_signal(sig)
        return
    try:
        os.killpg(pgid, sig)
    except ProcessLookupError:
        return
    except PermissionError:
        with contextlib.suppress(ProcessLookupError, OSError):
            proc.send_signal(sig)


class ProcessRegistry:
    """Thread-safe `Popen(start_new_session=True)` tracker supporting PGID `SIGTERM -> SIGKILL`."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._active: dict[int, subprocess.Popen[bytes]] = {}
        self._stop_requested = False

    @property
    def is_stop_requested(self) -> bool:
        """Return True if `request_stop()` or `kill_all()` has been triggered."""
        with self._lock:
            return self._stop_requested

    def reset_stop(self) -> None:
        """Clear the stop flag so new processes may be spawned again."""
        with self._lock:
            self._stop_requested = False

    def request_stop(self, *, grace_s: float = 3.0) -> int:
        """Mark stop requested and terminate all tracked process groups (`SIGTERM -> SIGKILL`)."""
        return self.kill_all(grace_s=grace_s)

    def spawn(
        self,
        argv: Sequence[str],
        *,
        env: Mapping[str, str] | None = None,
        cwd: str | Path | None = None,
        stdin: int | None = subprocess.DEVNULL,
        stdout: int | None = subprocess.PIPE,
        stderr: int | None = subprocess.PIPE,
    ) -> subprocess.Popen[bytes]:
        """Spawn a subprocess in a new session and atomically register it."""
        with self._lock:
            if self._stop_requested:
                raise ConnectorCancelledError(
                    "Cannot spawn subprocess after connector stop was requested"
                )
            proc = subprocess.Popen(
                list(argv),
                env=dict(env) if env is not None else None,
                cwd=str(cwd) if cwd is not None else None,
                stdin=stdin,
                stdout=stdout,
                stderr=stderr,
                start_new_session=True,
            )
            self._active[proc.pid] = proc
            return proc

    def register(self, proc: subprocess.Popen[bytes]) -> subprocess.Popen[bytes]:
        """Register an existing `Popen(start_new_session=True)`, killing immediately if stopped."""
        with self._lock:
            if self._stop_requested:
                self.kill_proc(proc, grace_s=1.0)
                raise ConnectorCancelledError(
                    "Connector stop requested while registering subprocess"
                )
            self._active[proc.pid] = proc
            return proc

    def unregister(self, proc: subprocess.Popen[bytes]) -> None:
        """Remove `proc` from active tracking."""
        with self._lock:
            self._active.pop(proc.pid, None)

    def active_pids(self) -> list[int]:
        """Return PIDs of currently running registered processes (pruning exited ones)."""
        with self._lock:
            exited = [pid for pid, proc in self._active.items() if proc.poll() is not None]
            for pid in exited:
                self._active.pop(pid, None)
            return sorted(self._active)

    def kill_proc(self, proc: subprocess.Popen[bytes], *, grace_s: float = 3.0) -> bool:
        """Terminate one process group cleanly (`SIGTERM -> grace_s -> SIGKILL`)."""
        self.unregister(proc)
        if proc.poll() is not None:
            return False
        _signal_proc_group(proc, signal.SIGTERM)
        try:
            proc.wait(timeout=max(0.0, grace_s))
            return True
        except subprocess.TimeoutExpired:
            pass
        _signal_proc_group(proc, signal.SIGKILL)
        with contextlib.suppress(subprocess.TimeoutExpired):
            proc.wait(timeout=2.0)
        return True

    def kill_all(self, *, grace_s: float = 3.0) -> int:
        """Set stop flag and terminate all active process groups (`SIGTERM -> grace -> SIGKILL`)."""
        with self._lock:
            self._stop_requested = True
            procs = list(self._active.values())
            self._active.clear()

        live_procs = [proc for proc in procs if proc.poll() is None]
        if not live_procs:
            return 0

        for proc in live_procs:
            _signal_proc_group(proc, signal.SIGTERM)

        deadline = time.monotonic() + max(0.0, grace_s)
        remaining = list(live_procs)
        while remaining:
            remaining = [proc for proc in remaining if proc.poll() is None]
            if not remaining:
                break
            left = deadline - time.monotonic()
            if left <= 0:
                break
            time.sleep(min(0.05, left))

        for proc in remaining:
            _signal_proc_group(proc, signal.SIGKILL)
        for proc in remaining:
            with contextlib.suppress(subprocess.TimeoutExpired):
                proc.wait(timeout=2.0)
        return len(live_procs)


__all__ = [
    "CapacityQuote",
    "CapacityUnavailableError",
    "ComputeConnector",
    "ConnectorAuthError",
    "ConnectorCancelledError",
    "ConnectorError",
    "ConnectorPolicyError",
    "HeartbeatStatus",
    "InvalidSkuError",
    "JobRef",
    "JobSpec",
    "JobState",
    "JobStatus",
    "ProcessRegistry",
    "StageManifest",
    "SyncIntegrityError",
    "VerifiedManifest",
    "WorkerHandle",
    "WorkerPreemptedError",
    "is_fail_fast_connector_error",
    "is_transient_capacity_error",
    "resolve_connector_docs_path",
    "resolve_connector_gpu_catalog",
]
