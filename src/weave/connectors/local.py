"""Sandboxed local compute connector (`bwrap` / `apptainer`) implementing `ComputeConnector`."""

from __future__ import annotations

import contextlib
import hashlib
import os
import shutil
import stat
import subprocess
import threading
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from weave.connectors.base import (
    CapacityQuote,
    CapacityUnavailableError,
    ConnectorError,
    HeartbeatStatus,
    JobRef,
    JobSpec,
    JobState,
    JobStatus,
    ProcessRegistry,
    StageManifest,
    VerifiedManifest,
    WorkerHandle,
)
from weave.connectors.sync import (
    _atomic_replace_dir,
    _copy_tree_safe,
    _open_regular_file_nofollow,
    _sha256_regular_file,
)
from weave.paths import (
    PathContainmentError,
    SymlinkViolationError,
    assert_contained_within,
    assert_no_symlinks,
    default_weave_home,
    hash_directory_tree,
)
from weave.sandbox import (
    MountSpec,
    ResourceLimits,
    SandboxBackend,
    SandboxSpec,
    SandboxUnavailableError,
    select_sandbox_backend,
)
from weave.sandbox.base import normalize_container_path
from weave.types import ResourceSpec


@dataclass
class _LocalJobRecord:
    ref: JobRef
    proc: subprocess.Popen[bytes]
    log_path: Path
    started_at: datetime
    finished_at: datetime | None = None
    exit_code: int | None = None
    cancelled: bool = False


def _copy_single_file_atomic(src_file: Path, dst_file: Path) -> tuple[int, str]:
    """Copy one regular file safely (`O_NOFOLLOW`) atomically to `dst_file`."""
    if os.path.islink(dst_file):
        raise SymlinkViolationError(f"Destination file cannot be a symlink: {dst_file}")
    fd, st = _open_regular_file_nofollow(src_file)
    dst_file.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dst_file.parent / f".{dst_file.name}.{uuid.uuid4().hex[:10]}.tmp"
    hasher = hashlib.sha256()
    total = 0
    try:
        with tmp_path.open("wb") as out:
            while chunk := os.read(fd, 65536):
                total += len(chunk)
                hasher.update(chunk)
                out.write(chunk)
            out.flush()
            os.fsync(out.fileno())
        os.chmod(tmp_path, stat.S_IMODE(st.st_mode))
        os.replace(tmp_path, dst_file)
        return total, hasher.hexdigest()
    finally:
        os.close(fd)
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


class LocalConnector:
    """Fail-closed local CPU compute connector running jobs inside a `SandboxBackend`."""

    def __init__(
        self,
        sandbox: SandboxBackend | None = None,
        *,
        state_root: Path | None = None,
        default_work_dir: Path | None = None,
        egress_sock: Path | None = None,
        scratch_dir: Path | None = None,
        limits: ResourceLimits | None = None,
        process_registry: ProcessRegistry | None = None,
    ) -> None:
        self._sandbox = sandbox if sandbox is not None else select_sandbox_backend("auto")
        self._state_root = (
            state_root.expanduser().resolve()
            if state_root is not None
            else (default_weave_home() / "local_runs").resolve()
        )
        self._default_work_dir = (
            default_work_dir.expanduser().resolve() if default_work_dir is not None else None
        )
        self._egress_sock = egress_sock
        self._scratch_dir = scratch_dir
        self._limits = limits
        self._registry = process_registry or ProcessRegistry()

        self._lock = threading.RLock()
        self._leases: dict[str, WorkerHandle] = {}
        self._jobs: dict[str, _LocalJobRecord] = {}
        self._lease_jobs: dict[str, list[str]] = {}
        self._staged_cache: dict[tuple[str, str], StageManifest] = {}

    @property
    def name(self) -> str:
        return "local"

    @property
    def sandbox(self) -> SandboxBackend:
        return self._sandbox

    @property
    def process_registry(self) -> ProcessRegistry:
        return self._registry

    def request_stop(self, *, grace_s: float = 3.0) -> int:
        """Abort all running local sandbox processes (`SIGTERM -> SIGKILL`)."""
        with self._lock:
            for rec in self._jobs.values():
                if rec.proc.poll() is None:
                    rec.cancelled = True
        return self._registry.request_stop(grace_s=grace_s)

    def probe(self, spec: ResourceSpec) -> CapacityQuote:
        if spec.backend not in {"local", ""}:
            return CapacityQuote(
                backend="local",
                available=False,
                gpu_shape=spec.gpu,
                reason=f"LocalConnector handles backend 'local', got {spec.backend!r}",
            )
        if spec.gpu is not None:
            return CapacityQuote(
                backend="local",
                available=False,
                gpu_shape=spec.gpu,
                reason=f"LocalConnector is CPU-only and cannot provide GPU {spec.gpu!r}",
            )
        if not self._sandbox.is_available():
            return CapacityQuote(
                backend="local",
                available=False,
                reason=f"Sandbox backend {self._sandbox.name!r} is unavailable",
            )
        return CapacityQuote(
            backend="local",
            available=True,
            gpu_shape=None,
            estimated_burn_rate_per_hr=0.0,
            available_budget=None,
            budget_unit="ccu",
        )

    def provision(
        self,
        spec: ResourceSpec,
        *,
        lease_id: str,
        hard_ttl_s: int = 43200,
        idle_reap_s: int = 900,
    ) -> WorkerHandle:
        if not self._sandbox.is_available():
            raise SandboxUnavailableError(
                f"Sandbox backend {self._sandbox.name!r} is unavailable for local execution"
            )
        if spec.gpu is not None:
            raise CapacityUnavailableError(
                f"LocalConnector is CPU-only and cannot provision GPU {spec.gpu!r}"
            )

        work_dir = (
            self._default_work_dir
            if self._default_work_dir is not None
            else (self._state_root / "workers" / lease_id / "workspace")
        )
        work_dir.mkdir(parents=True, exist_ok=True)
        handle = WorkerHandle(
            lease_id=lease_id,
            backend="local",
            worker_ref=f"local:{lease_id}",
            gpu_shape=None,
            work_dir=str(work_dir),
            burn_rate_per_hr=0.0,
            metadata={
                "sandbox": self._sandbox.name,
                "hard_ttl_s": hard_ttl_s,
                "idle_reap_s": idle_reap_s,
            },
        )
        with self._lock:
            self._leases[lease_id] = handle
            self._lease_jobs.setdefault(lease_id, [])
        return handle

    @staticmethod
    def _resolve_worker_subpath(handle: WorkerHandle, remote_path: str) -> Path:
        if not remote_path or "\x00" in remote_path:
            raise PathContainmentError(f"Invalid worker path: {remote_path!r}")
        work_root = Path(handle.work_dir).expanduser().resolve()
        if remote_path == "/workspace":
            return work_root
        if remote_path.startswith("/workspace/"):
            rel = Path(remote_path.removeprefix("/workspace/"))
            return assert_contained_within(rel, work_root)
        candidate = Path(remote_path)
        if candidate.is_absolute():
            return assert_contained_within(candidate, work_root)
        return assert_contained_within(candidate, work_root)

    def _require_lease(self, lease_id: str) -> WorkerHandle:
        with self._lock:
            handle = self._leases.get(lease_id)
        if handle is None:
            raise ConnectorError(f"Unknown or terminated local lease: {lease_id}")
        return handle

    def stage_in(
        self,
        handle: WorkerHandle,
        local_src: Path,
        remote_dst: str,
        *,
        cache_sha256: str | None = None,
        exclude_dirs: frozenset[str] = frozenset(),
    ) -> StageManifest:
        self._require_lease(handle.lease_id)
        if not os.path.lexists(local_src):
            raise FileNotFoundError(local_src)
        assert_no_symlinks(local_src, exclude_dirs=exclude_dirs)

        target_path = self._resolve_worker_subpath(handle, remote_dst)
        if os.path.islink(target_path):
            raise SymlinkViolationError(f"Destination path cannot be a symlink: {target_path}")

        cache_key = (handle.lease_id, str(target_path))
        if cache_sha256 is not None:
            expected_src_sha = (
                hash_directory_tree(local_src, exclude_dirs=exclude_dirs)
                if local_src.is_dir()
                else (_sha256_regular_file(local_src)[1] if local_src.is_file() else None)
            )
            with self._lock:
                cached = self._staged_cache.get(cache_key)
            if (
                cached is not None
                and expected_src_sha is not None
                and cached.sha256 == expected_src_sha
                and os.path.lexists(target_path)
            ):
                assert_no_symlinks(target_path)
                actual_sha = (
                    hash_directory_tree(target_path)
                    if target_path.is_dir()
                    else _sha256_regular_file(target_path)[1]
                )
                if actual_sha == expected_src_sha:
                    return cached.model_copy(update={"cached_hit": True})

        if local_src.is_dir():
            src_sha = hash_directory_tree(local_src, exclude_dirs=exclude_dirs)
            target_path.parent.mkdir(parents=True, exist_ok=True)
            staging = target_path.parent / f".stage_in_{uuid.uuid4().hex[:12]}"
            try:
                total_bytes, file_count = _copy_tree_safe(
                    local_src, staging, exclude_dirs=exclude_dirs
                )
                _atomic_replace_dir(staging, target_path)
            finally:
                if staging.exists():
                    shutil.rmtree(staging, ignore_errors=True)
        elif local_src.is_file():
            if target_path.is_dir() or remote_dst.endswith("/"):
                dest_file = target_path / local_src.name
            else:
                dest_file = target_path
            total_bytes, src_sha = _copy_single_file_atomic(local_src, dest_file)
            file_count = 1
        else:
            raise PathContainmentError(f"Unsupported non-regular source path: {local_src}")

        manifest = StageManifest(
            remote_path=str(target_path),
            local_path=local_src,
            sha256=src_sha,
            total_bytes=total_bytes,
            file_count=file_count,
            chunk_count=1,
            cached_hit=False,
        )
        with self._lock:
            self._staged_cache[cache_key] = manifest
        return manifest

    def submit(self, handle: WorkerHandle, job: JobSpec) -> JobRef:
        self._require_lease(handle.lease_id)

        mounts = list(job.mounts)
        mount_targets = {normalize_container_path(m.container_path) for m in mounts}
        if "/workspace" not in mount_targets:
            mounts.append(
                MountSpec(
                    host_path=Path(handle.work_dir),
                    container_path="/workspace",
                    read_only=False,
                )
            )

        effective_egress = (
            job.egress_sock
            if job.egress_sock is not None
            else (None if job.network_none else self._egress_sock)
        )
        spec = SandboxSpec(
            cmd=list(job.cmd),
            cwd=job.cwd,
            mounts=mounts,
            env=dict(job.env),
            network_none=job.network_none,
            egress_sock=effective_egress,
            scratch_dir=job.scratch_dir if job.scratch_dir is not None else self._scratch_dir,
            limits=job.limits if job.limits is not None else self._limits,
        )

        job_dir = self._state_root / "jobs" / job.job_id
        job_dir.mkdir(parents=True, exist_ok=True)
        log_path = job_dir / "job.log"

        started_at = datetime.now(UTC)
        with log_path.open("ab") as log_fh:
            proc = self._sandbox.popen(
                spec,
                stdin=subprocess.DEVNULL,
                stdout=log_fh.fileno(),
                stderr=subprocess.STDOUT,
            )
            try:
                self._registry.register(proc)
            except BaseException:
                self._registry.kill_proc(proc, grace_s=0.5)
                raise

        ref = JobRef(
            job_id=job.job_id,
            lease_id=handle.lease_id,
            backend="local",
            worker_ref=handle.worker_ref,
            work_dir=handle.work_dir,
            log_path=str(log_path),
        )
        record = _LocalJobRecord(
            ref=ref,
            proc=proc,
            log_path=log_path,
            started_at=started_at,
        )
        with self._lock:
            self._jobs[job.job_id] = record
            self._lease_jobs.setdefault(handle.lease_id, []).append(job.job_id)
        return ref

    def poll(self, ref: JobRef) -> JobStatus:
        with self._lock:
            record = self._jobs.get(ref.job_id)
        if record is None:
            raise KeyError(f"Unknown local job_id: {ref.job_id}")

        rc = record.proc.poll()
        if rc is None:
            pgid: int | None = None
            with contextlib.suppress(ProcessLookupError, OSError):
                pgid = os.getpgid(record.proc.pid)
            return JobStatus(
                job_id=ref.job_id,
                state=JobState.RUNNING,
                pid=record.proc.pid,
                pgid=pgid,
                started_at=record.started_at,
                heartbeat_at=datetime.now(UTC),
            )

        self._registry.unregister(record.proc)
        with self._lock:
            if record.finished_at is None:
                record.finished_at = datetime.now(UTC)
                record.exit_code = int(rc)
            finished_at = record.finished_at
            cancelled = record.cancelled
        state = (
            JobState.CANCELLED
            if cancelled
            else (JobState.SUCCEEDED if rc == 0 else JobState.FAILED)
        )
        return JobStatus(
            job_id=ref.job_id,
            state=state,
            exit_code=int(rc),
            pid=record.proc.pid,
            started_at=record.started_at,
            finished_at=finished_at,
            heartbeat_at=finished_at,
        )

    def tail_logs(
        self,
        ref: JobRef,
        *,
        offset: int = 0,
        max_bytes: int = 65536,
    ) -> tuple[bytes, int]:
        if offset < 0:
            raise ValueError(f"offset must be >= 0, got {offset}")
        if max_bytes < 0:
            raise ValueError(f"max_bytes must be >= 0, got {max_bytes}")
        with self._lock:
            record = self._jobs.get(ref.job_id)
        if record is None:
            raise KeyError(f"Unknown local job_id: {ref.job_id}")
        if not record.log_path.exists():
            return b"", offset
        with record.log_path.open("rb") as fh:
            fh.seek(offset)
            data = fh.read(max_bytes)
        return data, offset + len(data)

    def stage_out(
        self,
        handle: WorkerHandle,
        remote_src: str,
        local_dst: Path,
    ) -> VerifiedManifest:
        self._require_lease(handle.lease_id)
        src_path = self._resolve_worker_subpath(handle, remote_src)
        if not os.path.lexists(src_path):
            raise FileNotFoundError(src_path)
        assert_no_symlinks(src_path)
        if os.path.islink(local_dst):
            raise SymlinkViolationError(f"Destination path cannot be a symlink: {local_dst}")

        if src_path.is_dir():
            expected_sha = hash_directory_tree(src_path)
            local_dst.parent.mkdir(parents=True, exist_ok=True)
            staging = local_dst.parent / f".stage_out_{uuid.uuid4().hex[:12]}"
            try:
                total_bytes, file_count = _copy_tree_safe(
                    src_path, staging, exclude_dirs=frozenset()
                )
                actual_sha = hash_directory_tree(staging)
                if actual_sha != expected_sha:
                    raise ConnectorError("Local stage_out directory SHA-256 verification failed")
                _atomic_replace_dir(staging, local_dst)
            finally:
                if staging.exists():
                    shutil.rmtree(staging, ignore_errors=True)
            out_sha = expected_sha
        elif src_path.is_file():
            _, expected_sha, _ = _sha256_regular_file(src_path)
            total_bytes, actual_sha = _copy_single_file_atomic(src_path, local_dst)
            if actual_sha != expected_sha:
                raise ConnectorError("Local stage_out file SHA-256 verification failed")
            file_count = 1
            out_sha = actual_sha
        else:
            raise PathContainmentError(f"Unsupported non-regular source path: {src_path}")

        return VerifiedManifest(
            remote_path=str(src_path),
            local_path=local_dst,
            sha256=out_sha,
            total_bytes=total_bytes,
            file_count=file_count,
            chunk_count=1,
            verified=True,
        )

    def heartbeat(self, handle: WorkerHandle) -> HeartbeatStatus:
        with self._lock:
            alive = handle.lease_id in self._leases
        return HeartbeatStatus(
            lease_id=handle.lease_id,
            alive=alive,
            preempted=False,
            gpu_shape=None,
            burn_rate_per_hr=0.0,
            message="local sandbox worker ready" if alive else "lease not active",
        )

    def terminate(self, handle: WorkerHandle) -> None:
        with self._lock:
            self._leases.pop(handle.lease_id, None)
            job_ids = self._lease_jobs.pop(handle.lease_id, [])
            procs: list[subprocess.Popen[bytes]] = []
            for jid in job_ids:
                rec = self._jobs.get(jid)
                if rec is not None and rec.proc.poll() is None:
                    rec.cancelled = True
                    procs.append(rec.proc)
            for key in [k for k in self._staged_cache if k[0] == handle.lease_id]:
                self._staged_cache.pop(key, None)

        for proc in procs:
            self._registry.kill_proc(proc, grace_s=2.0)

    def list_leases(self) -> list[WorkerHandle]:
        with self._lock:
            return list(self._leases.values())


__all__ = ["LocalConnector"]
