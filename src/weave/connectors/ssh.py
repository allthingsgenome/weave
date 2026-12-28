"""Hardened SSH compute connector with ControlMaster, rsync resume, and detached supervisor."""

from __future__ import annotations

import base64
import contextlib
import os
import posixpath
import re
import shlex
import shutil
import subprocess
import threading
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from weave.connectors._remote import (
    build_checkpoint_probe,
    build_job_status,
    parse_marked_json,
    render_remote_cache_check_and_copy_code,
    render_remote_clean_pgids_code,
    render_remote_eval_dir_code,
    render_remote_launch_code,
    render_remote_poll_code,
    render_remote_probe_ckpt_code,
    render_remote_rmdir_code,
    render_remote_sha_probe_code,
    render_remote_tail_code,
    resolve_job_cwd,
    validate_cache_sha256,
    validate_remote_path,
)
from weave.connectors.base import (
    CapacityQuote,
    CapacityUnavailableError,
    ConnectorCancelledError,
    ConnectorError,
    HeartbeatStatus,
    JobRef,
    JobSpec,
    JobState,
    JobStatus,
    ProcessRegistry,
    StageManifest,
    SyncIntegrityError,
    VerifiedManifest,
    WorkerHandle,
)
from weave.connectors.supervisor import render_remote_supervisor_script
from weave.connectors.sync import (
    DEFAULT_IGNORE_SUFFIXES,
    CheckpointMirrorWorker,
    RemoteCheckpointProbe,
    _sha256_regular_file,
)
from weave.paths import (
    SymlinkViolationError,
    assert_no_symlinks,
    atomic_replace_dir_nofollow,
    atomic_replace_file_nofollow,
    default_weave_home,
    hash_directory_tree,
    open_dir_nofollow,
)
from weave.types import CampaignPolicy, CheckpointMirrorRecord, ResourceSpec

_SSH_HOST_RE = re.compile(r"^[A-Za-z0-9._:\[\]][A-Za-z0-9._:\[\]-]*$")
_SSH_USER_RE = re.compile(r"^[A-Za-z0-9._][A-Za-z0-9._-]*$")
DEFAULT_SSH_REMOTE_ROOT = "~/.weave_remote"


@dataclass(frozen=True)
class SshTarget:
    """SSH connection target and remote workspace layout."""

    host: str
    user: str | None = None
    port: int = 22
    identity_file: Path | None = None
    remote_root: str = DEFAULT_SSH_REMOTE_ROOT
    control_dir: Path | None = None
    control_persist_s: int = 120
    server_alive_interval_s: int = 30
    connect_timeout_s: int = 15
    checkpoint_sync_interval_s: float = 600.0
    checkpoint_mirror_keep_last: int = 2
    staging_root: Path | None = None
    command_timeout_s: float = 180.0

    def __post_init__(self) -> None:
        if (
            not isinstance(self.host, str)
            or not self.host
            or self.host.startswith("-")
            or any(ch.isspace() for ch in self.host)
            or _SSH_HOST_RE.fullmatch(self.host) is None
        ):
            raise ValueError(f"Invalid SSH host {self.host!r}")
        if self.user is not None and (
            not isinstance(self.user, str)
            or not self.user
            or self.user.startswith("-")
            or any(ch.isspace() for ch in self.user)
            or _SSH_USER_RE.fullmatch(self.user) is None
        ):
            raise ValueError(f"Invalid SSH user {self.user!r}")
        if not 1 <= self.port <= 65535:
            raise ValueError(f"SSH port must be 1..65535, got {self.port}")
        if self.connect_timeout_s < 1:
            raise ValueError(f"connect_timeout_s must be >= 1, got {self.connect_timeout_s}")
        validate_remote_path(self.remote_root)
        if self.checkpoint_sync_interval_s <= 0:
            raise ValueError("checkpoint_sync_interval_s must be > 0")
        if self.checkpoint_mirror_keep_last < 1:
            raise ValueError("checkpoint_mirror_keep_last must be >= 1")

    @classmethod
    def from_env(cls) -> SshTarget:
        """Build an `SshTarget` from `WEAVE_SSH_*` environment variables."""
        host = os.environ.get("WEAVE_SSH_HOST", "").strip()
        if not host:
            raise ValueError("WEAVE_SSH_HOST environment variable is required")
        user_raw = os.environ.get("WEAVE_SSH_USER", "").strip()
        user = user_raw or None

        port_raw = os.environ.get("WEAVE_SSH_PORT", "").strip()
        if port_raw:
            try:
                port = int(port_raw)
            except ValueError as exc:
                raise ValueError(f"Invalid WEAVE_SSH_PORT {port_raw!r}") from exc
        else:
            port = 22

        identity_raw = os.environ.get("WEAVE_SSH_IDENTITY_FILE", "").strip()
        identity_file = Path(identity_raw).expanduser() if identity_raw else None

        remote_root = (
            os.environ.get("WEAVE_SSH_REMOTE_ROOT", "").strip() or DEFAULT_SSH_REMOTE_ROOT
        )

        control_raw = os.environ.get("WEAVE_SSH_CONTROL_DIR", "").strip()
        control_dir = Path(control_raw).expanduser() if control_raw else None

        timeout_raw = os.environ.get("WEAVE_SSH_CONNECT_TIMEOUT_S", "").strip()
        if timeout_raw:
            try:
                connect_timeout_s = int(timeout_raw)
            except ValueError as exc:
                raise ValueError(
                    f"Invalid WEAVE_SSH_CONNECT_TIMEOUT_S {timeout_raw!r}"
                ) from exc
        else:
            connect_timeout_s = 15

        return cls(
            host=host,
            user=user,
            port=port,
            identity_file=identity_file,
            remote_root=remote_root,
            control_dir=control_dir,
            connect_timeout_s=connect_timeout_s,
        )


class SshConnector:
    """Generic remote SSH + rsync `ComputeConnector` using `ControlMaster` + supervisor."""

    def __init__(
        self,
        target: SshTarget | None = None,
        *,
        process_registry: ProcessRegistry | None = None,
    ) -> None:
        if target is None and os.environ.get("WEAVE_SSH_HOST", "").strip():
            target = SshTarget.from_env()
        self._target = target
        self._registry = process_registry or ProcessRegistry()
        self._teardown_registry = ProcessRegistry()
        self._lock = threading.RLock()
        self._leases: dict[str, WorkerHandle] = {}
        self._terminated_leases: set[str] = set()
        self._jobs: dict[str, JobRef] = {}
        self._job_pgids: dict[str, int] = {}
        self._lease_jobs: dict[str, list[str]] = {}
        self._mirror_workers: dict[str, list[CheckpointMirrorWorker]] = {}
        self._cache_locks: dict[str, threading.Lock] = {}
        self._provisioning_count = 0
        self._resolved_remote_root: str | None = None

    @classmethod
    def from_policy(cls, policy: CampaignPolicy) -> SshConnector:
        """Construct an `SshConnector` from `WEAVE_SSH_*` env vars and `CampaignPolicy`."""
        if not os.environ.get("WEAVE_SSH_HOST", "").strip():
            return cls(target=None)
        base_target = SshTarget.from_env()
        target = replace(
            base_target,
            checkpoint_sync_interval_s=float(policy.checkpoint_sync_interval_s),
            checkpoint_mirror_keep_last=int(policy.checkpoint_mirror_keep_last),
        )
        return cls(target=target)

    def _cache_lock_for(self, cache_dir: str) -> threading.Lock:
        with self._lock:
            lock = self._cache_locks.get(cache_dir)
            if lock is None:
                lock = threading.Lock()
                self._cache_locks[cache_dir] = lock
            return lock

    @property
    def name(self) -> str:
        return "ssh"

    @property
    def target(self) -> SshTarget | None:
        return self._target

    @property
    def process_registry(self) -> ProcessRegistry:
        return self._registry

    @property
    def teardown_registry(self) -> ProcessRegistry:
        return self._teardown_registry

    @property
    def is_stop_requested(self) -> bool:
        return self._registry.is_stop_requested

    def _require_target(self) -> SshTarget:
        if self._target is None:
            raise CapacityUnavailableError("SshConnector requires a configured SshTarget")
        return self._target

    def _staging_root(self) -> Path:
        target = self._require_target()
        if target.staging_root is not None:
            root = target.staging_root.expanduser().resolve()
        else:
            root = (default_weave_home() / "ssh_staging").resolve()
        root.mkdir(parents=True, exist_ok=True)
        with contextlib.suppress(OSError):
            os.chmod(root, 0o700)
        return root

    def _resolve_remote_root(self) -> str:
        """Resolve `target.remote_root` (expanding remote `~` safely with `0o700` ownership)."""
        target = self._require_target()
        raw = target.remote_root
        if not (raw == "~" or raw.startswith("~/")):
            return raw
        with self._lock:
            if self._resolved_remote_root is not None:
                return self._resolved_remote_root
        resolve_code = "\n".join(
            [
                "import json, os, stat",
                f"p = os.path.normpath(os.path.expanduser({raw!r}))",
                "if os.path.islink(p):",
                "    raise PermissionError(f'Remote root cannot be a symlink: {p}')",
                "os.makedirs(p, mode=0o700, exist_ok=True)",
                "st = os.lstat(p)",
                "if not stat.S_ISDIR(st.st_mode):",
                "    raise NotADirectoryError(f'Remote root is not a directory: {p}')",
                "if hasattr(os, 'getuid') and st.st_uid != os.getuid():",
                "    raise PermissionError(f'Remote root not owned by current user: {p}')",
                "os.chmod(p, 0o700)",
                "print('WEAVE_JSON:' + json.dumps({'remote_root': p}), flush=True)",
            ]
        )
        info = self._run_remote_python(resolve_code)
        resolved = validate_remote_path(str(info["remote_root"]), forbid_roots=True)
        with self._lock:
            self._resolved_remote_root = resolved
        return resolved

    @property
    def recommended_poll_interval_s(self) -> float:
        return 2.0

    def _control_path(self) -> str:
        target = self._require_target()
        ctrl_dir = (
            target.control_dir.expanduser().resolve()
            if target.control_dir is not None
            else (default_weave_home() / "ssh_ctrl").resolve()
        )
        ctrl_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        return str(ctrl_dir / "cm-%C")

    def _destination(self) -> str:
        target = self._require_target()
        return f"{target.user}@{target.host}" if target.user else target.host

    def _ssh_base_args(self) -> list[str]:
        target = self._require_target()
        args = [
            "ssh",
            "-o",
            "ControlMaster=auto",
            "-o",
            f"ControlPersist={target.control_persist_s}",
            "-o",
            f"ControlPath={self._control_path()}",
            "-o",
            f"ServerAliveInterval={target.server_alive_interval_s}",
            "-o",
            "ServerAliveCountMax=3",
            "-o",
            "BatchMode=yes",
            "-o",
            f"ConnectTimeout={target.connect_timeout_s}",
            "-p",
            str(target.port),
        ]
        if target.identity_file is not None:
            args.extend(["-i", str(target.identity_file.expanduser())])
        return args

    def _run_process(
        self,
        argv: Sequence[str],
        *,
        stdin_bytes: bytes | None = None,
        allow_during_stop: bool = False,
        timeout_s: float | None = None,
    ) -> tuple[int, str, str]:
        if not allow_during_stop and self.is_stop_requested:
            raise ConnectorCancelledError("SSH connector stop requested")
        registry = self._teardown_registry if allow_during_stop else self._registry
        proc = registry.spawn(
            argv,
            stdin=subprocess.PIPE if stdin_bytes is not None else subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        eff_timeout = (
            timeout_s
            if timeout_s is not None
            else (self._target.command_timeout_s if self._target is not None else 180.0)
        )
        try:
            raw_out, raw_err = proc.communicate(input=stdin_bytes, timeout=eff_timeout)
        except subprocess.TimeoutExpired as exc:
            registry.kill_proc(proc, grace_s=1.0)
            if not allow_during_stop and self.is_stop_requested:
                raise ConnectorCancelledError("SSH process aborted due to stop request") from exc
            raise ConnectorError(
                f"SSH command timed out after {eff_timeout}s: {list(argv)}"
            ) from exc
        except BaseException:
            registry.kill_proc(proc, grace_s=1.0)
            raise
        finally:
            registry.unregister(proc)

        if not allow_during_stop and self.is_stop_requested:
            raise ConnectorCancelledError("SSH process aborted due to stop request")
        rc = proc.returncode if proc.returncode is not None else -1
        return (
            int(rc),
            raw_out.decode("utf-8", errors="replace"),
            raw_err.decode("utf-8", errors="replace"),
        )

    def _run_remote_python(
        self,
        python_code: str,
        *,
        allow_during_stop: bool = False,
        timeout_s: float | None = None,
    ) -> dict[str, Any]:
        argv = [*self._ssh_base_args(), "--", self._destination(), "python3 -"]
        rc, out, err = self._run_process(
            argv,
            stdin_bytes=python_code.encode("utf-8"),
            allow_during_stop=allow_during_stop,
            timeout_s=timeout_s,
        )
        if rc != 0:
            detail = (err or out).strip()
            if "symlink" in detail.lower():
                raise SymlinkViolationError(detail)
            if "missing remote path" in detail.lower():
                raise FileNotFoundError(detail)
            raise ConnectorError(f"Remote SSH python3 failed (rc={rc}): {detail}")
        return parse_marked_json(out)

    def _run_rsync(
        self,
        src: str,
        dst: str,
        *,
        exclude_dirs: frozenset[str] = frozenset(),
        exclude_patterns: Sequence[str] = (),
        delete: bool = False,
        pull: bool = False,
    ) -> None:
        ssh_transport = shlex.join(self._ssh_base_args())
        argv = ["rsync", "-az", "-s", "--partial"]
        if pull:
            argv.extend(
                [
                    "--no-links",
                    "--no-devices",
                    "--no-specials",
                    "--no-perms",
                    "--no-owner",
                    "--no-group",
                ]
            )
        if delete:
            argv.extend(["--delete", "--delete-excluded"])
        for ex in sorted(exclude_dirs):
            pat = ex.strip().strip("/")
            if not pat:
                continue
            rsync_pat = f"/{pat}" if "/" in pat else pat
            argv.extend(["--exclude", rsync_pat])
        for pat in exclude_patterns:
            argv.extend(["--exclude", pat])
        argv.extend(["-e", ssh_transport, "--", src, dst])
        rc, out, err = self._run_process(argv)
        if rc != 0:
            raise ConnectorError(f"rsync failed (rc={rc}) {src} -> {dst}: {(err or out).strip()}")

    def request_stop(self, *, grace_s: float = 3.0) -> int:
        """Stop all active SSH/rsync process groups and periodic mirror workers."""
        with self._lock:
            mirror_lists = list(self._mirror_workers.values())
        for workers in mirror_lists:
            for worker in workers:
                worker.stop(timeout_s=1.0)
        return self._registry.request_stop(grace_s=grace_s)

    def probe(self, spec: ResourceSpec) -> CapacityQuote:
        """Probe SSH host connectivity and optional GPU availability."""
        if spec.backend not in {"ssh", ""}:
            return CapacityQuote(
                backend="ssh",
                available=False,
                gpu_shape=spec.gpu,
                reason=f"SshConnector handles backend 'ssh', got {spec.backend!r}",
            )
        if self._target is None:
            return CapacityQuote(
                backend="ssh",
                available=False,
                gpu_shape=spec.gpu,
                reason="No SshTarget configured",
            )
        try:
            probe_code = "\n".join(
                [
                    "import json, shutil",
                    "out = {'ok': True, 'has_nvidia_smi': bool(shutil.which('nvidia-smi'))}",
                    "print('WEAVE_JSON:' + json.dumps(out), flush=True)",
                ]
            )
            info = self._run_remote_python(
                probe_code,
                timeout_s=float(self._target.connect_timeout_s) + 5.0,
            )
        except Exception as exc:
            return CapacityQuote(
                backend="ssh",
                available=False,
                gpu_shape=spec.gpu,
                reason=str(exc),
            )
        return CapacityQuote(
            backend="ssh",
            available=bool(info.get("ok", True)),
            gpu_shape=spec.gpu,
            estimated_burn_rate_per_hr=0.0,
            available_budget=None,
            budget_unit="ccu",
            metadata={"host": self._target.host, "has_nvidia_smi": info.get("has_nvidia_smi")},
        )

    def provision(
        self,
        spec: ResourceSpec,
        *,
        lease_id: str,
        hard_ttl_s: int = 43200,
        idle_reap_s: int = 900,
    ) -> WorkerHandle:
        """Establish ControlMaster connection and create isolated lease workspace on SSH host."""
        target = self._require_target()
        if spec.backend not in {"ssh", ""}:
            raise CapacityUnavailableError(
                f"SshConnector handles backend 'ssh', got {spec.backend!r}"
            )
        raw_root = target.remote_root
        with self._lock:
            self._provisioning_count += 1
        try:
            setup_code = "\n".join(
                [
                    "import json, os, posixpath, stat",
                    f"raw_root = {raw_root!r}",
                    (
                        "root = os.path.normpath(os.path.expanduser(raw_root)) "
                        "if (raw_root == '~' or raw_root.startswith('~/')) else raw_root"
                    ),
                    "if os.path.islink(root):",
                    "    raise PermissionError(f'Remote root cannot be a symlink: {root}')",
                    "os.makedirs(root, mode=0o700, exist_ok=True)",
                    "st = os.lstat(root)",
                    "if not stat.S_ISDIR(st.st_mode):",
                    "    raise NotADirectoryError(f'Remote root is not a directory: {root}')",
                    "if hasattr(os, 'getuid') and st.st_uid != os.getuid():",
                    "    raise PermissionError(f'Remote root not owned by current user: {root}')",
                    "os.chmod(root, 0o700)",
                    f"work_dir = posixpath.join(root, 'leases', {lease_id!r}, 'workspace')",
                    "os.makedirs(work_dir, mode=0o700, exist_ok=True)",
                    (
                        "print('WEAVE_JSON:' + json.dumps("
                        "{'remote_root': root, 'work_dir': work_dir}), flush=True)"
                    ),
                ]
            )
            setup_info = self._run_remote_python(setup_code)
            resolved_root = validate_remote_path(
                str(setup_info.get("remote_root") or raw_root),
                forbid_roots=True,
            )
            work_dir = validate_remote_path(
                str(
                    setup_info.get("work_dir")
                    or posixpath.join(resolved_root, "leases", lease_id, "workspace")
                )
            )
            with self._lock:
                self._resolved_remote_root = resolved_root
            handle = WorkerHandle(
                lease_id=lease_id,
                backend="ssh",
                worker_ref=f"ssh:{target.host}:{lease_id}",
                gpu_shape=spec.gpu,
                work_dir=work_dir,
                burn_rate_per_hr=0.0,
                metadata={
                    "host": target.host,
                    "port": target.port,
                    "hard_ttl_s": hard_ttl_s,
                    "idle_reap_s": idle_reap_s,
                },
            )
            with self._lock:
                self._terminated_leases.discard(lease_id)
                self._leases[lease_id] = handle
                self._lease_jobs.setdefault(lease_id, [])
            return handle
        finally:
            with self._lock:
                self._provisioning_count = max(0, self._provisioning_count - 1)

    def _require_lease(self, lease_id: str) -> WorkerHandle:
        if self.is_stop_requested:
            raise ConnectorCancelledError("SSH connector stop requested")
        with self._lock:
            handle = self._leases.get(lease_id)
        if handle is None:
            raise ConnectorError(f"Unknown or terminated SSH lease: {lease_id}")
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
        """Sync `local_src` to SSH remote via `rsync -az -s --partial` + SHA-256."""
        self._require_lease(handle.lease_id)
        self._require_target()
        if not os.path.lexists(local_src):
            raise FileNotFoundError(local_src)
        assert_no_symlinks(local_src, exclude_dirs=exclude_dirs)

        clean_dst = validate_remote_path(remote_dst)
        is_single_file = local_src.is_file()
        if not is_single_file and not local_src.is_dir():
            raise ConnectorError(f"Unsupported source path for stage_in: {local_src}")
        remote_target = (
            posixpath.join(clean_dst, local_src.name)
            if is_single_file and remote_dst.endswith("/")
            else clean_dst
        )
        if is_single_file:
            total_bytes, src_sha, _ = _sha256_regular_file(local_src)
            file_count = 1
        else:
            src_sha = hash_directory_tree(local_src, exclude_dirs=exclude_dirs)
            total_bytes = 0
            file_count = 0

        cache_dir: str | None = None
        if cache_sha256 is not None:
            clean_cache_sha = validate_cache_sha256(cache_sha256)
            remote_root = self._resolve_remote_root()
            cache_dir = posixpath.join(
                remote_root, ".weave_cache", "datasets", clean_cache_sha
            )

        cache_guard: contextlib.AbstractContextManager[Any] = (
            self._cache_lock_for(cache_dir)
            if cache_dir is not None
            else contextlib.nullcontext()
        )
        with cache_guard:
            if cache_dir is not None:
                cache_res = self._run_remote_python(
                    render_remote_cache_check_and_copy_code(
                        cache_dir, src_sha, remote_target, is_single_file=is_single_file
                    )
                )
                if cache_res.get("cache_hit"):
                    return StageManifest(
                        remote_path=remote_target,
                        local_path=local_src,
                        sha256=src_sha,
                        total_bytes=int(cache_res.get("total_bytes", total_bytes)),
                        file_count=int(cache_res.get("file_count", file_count)),
                        chunk_count=1,
                        cached_hit=True,
                    )

            parent_to_mk = posixpath.dirname(remote_target) if is_single_file else remote_target
            self._run_remote_python(
                f"import json, os; os.makedirs({parent_to_mk!r}, exist_ok=True); "
                f"print('WEAVE_JSON:' + json.dumps({{'ok': True}}), flush=True)"
            )

            src_spec = str(local_src) if is_single_file else f"{str(local_src).rstrip('/')}/"
            dst_spec = (
                f"{self._destination()}:{remote_target}"
                if is_single_file
                else f"{self._destination()}:{remote_target.rstrip('/')}/"
            )
            self._run_rsync(
                src_spec,
                dst_spec,
                exclude_dirs=exclude_dirs,
                delete=not is_single_file,
            )

            verified = self._run_remote_python(
                render_remote_sha_probe_code(remote_target, is_dir=not is_single_file)
            )
            if str(verified["sha256"]) != src_sha:
                raise SyncIntegrityError(
                    f"SSH stage_in SHA-256 mismatch: remote={verified['sha256']} != local={src_sha}"
                )

            if cache_dir is not None:
                cache_parent = posixpath.dirname(cache_dir)
                cache_name = posixpath.basename(cache_dir)
                tmp_cache = posixpath.join(
                    cache_parent, f".{cache_name}.tmp.{uuid.uuid4().hex[:8]}"
                )
                lock_path = posixpath.join(cache_parent, f".{cache_name}.lock")
                cache_code = "\n".join(
                    [
                        "import contextlib, fcntl, json, os, shutil, uuid",
                        f"_CACHE_PARENT = {cache_parent!r}",
                        f"_CACHE_DIR = {cache_dir!r}",
                        f"_CACHE_NAME = {cache_name!r}",
                        f"_TMP_CACHE = {tmp_cache!r}",
                        f"_LOCK_PATH = {lock_path!r}",
                        f"_REMOTE_TARGET = {remote_target!r}",
                        "os.makedirs(_CACHE_PARENT, exist_ok=True)",
                        "_lock_fh = open(_LOCK_PATH, 'a+', encoding='utf-8')",
                        "def _swap_into_cache():",
                        "    _bak = os.path.join(",
                        "        _CACHE_PARENT,",
                        "        f'.{_CACHE_NAME}.bak.{uuid.uuid4().hex[:8]}',",
                        "    )",
                        "    os.replace(_CACHE_DIR, _bak)",
                        "    try:",
                        "        os.replace(_TMP_CACHE, _CACHE_DIR)",
                        "    except BaseException:",
                        "        if not os.path.lexists(_CACHE_DIR) and os.path.exists(_bak):",
                        "            os.replace(_bak, _CACHE_DIR)",
                        "        raise",
                        "    shutil.rmtree(_bak, ignore_errors=True)",
                        "try:",
                        "    with contextlib.suppress(OSError):",
                        "        fcntl.flock(_lock_fh.fileno(), fcntl.LOCK_EX)",
                        "    try:",
                        "        if os.path.isdir(_REMOTE_TARGET):",
                        "            shutil.copytree(_REMOTE_TARGET, _TMP_CACHE)",
                        "            if not os.path.lexists(_CACHE_DIR):",
                        "                os.replace(_TMP_CACHE, _CACHE_DIR)",
                        "            elif os.path.islink(_CACHE_DIR):",
                        "                os.unlink(_CACHE_DIR)",
                        "                os.replace(_TMP_CACHE, _CACHE_DIR)",
                        "            elif not os.path.isdir(_CACHE_DIR):",
                        "                os.unlink(_CACHE_DIR)",
                        "                os.replace(_TMP_CACHE, _CACHE_DIR)",
                        "            else:",
                        "                _swap_into_cache()",
                        "        else:",
                        "            shutil.copy2(_REMOTE_TARGET, _TMP_CACHE)",
                        "            if (",
                        "                os.path.isdir(_CACHE_DIR)",
                        "                and not os.path.islink(_CACHE_DIR)",
                        "            ):",
                        "                _swap_into_cache()",
                        "            else:",
                        "                os.replace(_TMP_CACHE, _CACHE_DIR)",
                        "    finally:",
                        "        if os.path.lexists(_TMP_CACHE):",
                        "            if (",
                        "                os.path.isdir(_TMP_CACHE)",
                        "                and not os.path.islink(_TMP_CACHE)",
                        "            ):",
                        "                shutil.rmtree(_TMP_CACHE, ignore_errors=True)",
                        "            else:",
                        "                with contextlib.suppress(OSError):",
                        "                    os.unlink(_TMP_CACHE)",
                        "finally:",
                        "    with contextlib.suppress(OSError):",
                        "        fcntl.flock(_lock_fh.fileno(), fcntl.LOCK_UN)",
                        "    _lock_fh.close()",
                        "print('WEAVE_JSON:' + json.dumps({'cached': True}), flush=True)",
                    ]
                )
                self._run_remote_python(cache_code)

            return StageManifest(
                remote_path=remote_target,
                local_path=local_src,
                sha256=src_sha,
                total_bytes=int(verified.get("total_bytes", total_bytes)),
                file_count=int(verified.get("file_count", file_count)),
                chunk_count=1,
                cached_hit=False,
            )

    def submit(self, handle: WorkerHandle, job: JobSpec) -> JobRef:
        """Launch a detached remote supervisor job over SSH (`setsid` + `state.json`)."""
        self._require_lease(handle.lease_id)
        job_cwd = resolve_job_cwd(handle.work_dir, job.cwd)
        worker_root = validate_remote_path(handle.work_dir)
        state_dir = posixpath.join(worker_root, ".weave_jobs", job.job_id)
        state_path = posixpath.join(state_dir, "state.json")
        log_path = posixpath.join(state_dir, "job.log")

        sup_script = render_remote_supervisor_script(
            job_id=job.job_id,
            cmd=list(job.cmd),
            work_dir=job_cwd,
            heartbeat_s=job.heartbeat_s,
            idle_self_destruct_s=job.idle_self_destruct_s,
            hard_ttl_s=job.hard_ttl_s,
            state_dir=state_dir,
        )
        self._run_remote_python(render_remote_launch_code(sup_script, job.env, state_dir))

        ref = JobRef(
            job_id=job.job_id,
            lease_id=handle.lease_id,
            backend="ssh",
            worker_ref=handle.worker_ref,
            work_dir=job_cwd,
            log_path=log_path,
            state_path=state_path,
            metadata={"checkpoint_dir": job.checkpoint_dir} if job.checkpoint_dir else {},
        )
        with self._lock:
            self._jobs[job.job_id] = ref
            self._lease_jobs.setdefault(handle.lease_id, []).append(job.job_id)
        return ref

    def poll(self, ref: JobRef) -> JobStatus:
        """Poll detached remote supervisor `state.json` over SSH."""
        if self.is_stop_requested:
            return JobStatus(
                job_id=ref.job_id,
                state=JobState.CANCELLED,
                error="SSH connector stop requested",
            )
        state_path = ref.state_path or posixpath.join(
            ref.work_dir, ".weave_jobs", ref.job_id, "state.json"
        )
        payload = self._run_remote_python(render_remote_poll_code(state_path))
        if not payload.get("exists", True):
            return JobStatus(job_id=ref.job_id, state=JobState.PENDING)
        status = build_job_status(ref.job_id, payload)
        if status.pgid is not None:
            with self._lock:
                self._job_pgids[ref.job_id] = status.pgid
        return status

    def tail_logs(
        self,
        ref: JobRef,
        *,
        offset: int = 0,
        max_bytes: int = 65536,
    ) -> tuple[bytes, int]:
        """Read remote `job.log` incrementally by byte offset over SSH."""
        if offset < 0:
            raise ValueError(f"offset must be >= 0, got {offset}")
        if max_bytes < 0:
            raise ValueError(f"max_bytes must be >= 0, got {max_bytes}")
        if self.is_stop_requested:
            raise ConnectorCancelledError("SSH connector stop requested")
        log_path = ref.log_path or posixpath.join(
            ref.work_dir, ".weave_jobs", ref.job_id, "job.log"
        )
        payload = self._run_remote_python(render_remote_tail_code(log_path, offset, max_bytes))
        raw = base64.b64decode(str(payload.get("b64", "")).encode("ascii"))
        next_offset = int(payload.get("next_offset", offset + len(raw)))
        return raw, next_offset

    def stage_out(
        self,
        handle: WorkerHandle,
        remote_src: str,
        local_dst: Path,
        *,
        anchor_root: Path | None = None,
    ) -> VerifiedManifest:
        """Download remote artifact via `rsync -az -s --partial` and verify SHA-256."""
        return self._stage_out_impl(handle, remote_src, local_dst, anchor_root=anchor_root)

    def _stage_out_impl(
        self,
        handle: WorkerHandle,
        remote_src: str,
        local_dst: Path,
        *,
        ignore_suffixes: Sequence[str] = (),
        anchor_root: Path | None = None,
    ) -> VerifiedManifest:
        if self.is_stop_requested:
            raise ConnectorCancelledError("Skipping post-cancel SSH download: stop requested")
        self._require_lease(handle.lease_id)
        clean_src = validate_remote_path(remote_src)
        expanded_dst = local_dst.expanduser()
        if anchor_root is not None and not expanded_dst.is_absolute():
            abs_dst = Path(
                os.path.abspath(str(anchor_root.expanduser().resolve() / expanded_dst))
            )
        else:
            abs_dst = Path(os.path.abspath(str(expanded_dst)))
        if os.path.islink(local_dst) or os.path.islink(abs_dst):
            raise SymlinkViolationError(f"Destination path cannot be a symlink: {local_dst}")

        remote_meta = self._run_remote_python(
            render_remote_sha_probe_code(clean_src, is_dir=False, ignore_suffixes=ignore_suffixes)
        )
        kind = str(remote_meta["kind"])
        expected_sha = str(remote_meta["sha256"])
        exclude_pats = [f"*{sfx}" for sfx in ignore_suffixes]

        staging_base = self._staging_root()
        tmp_stage = staging_base / f"dl_{uuid.uuid4().hex[:12]}"
        tmp_stage.mkdir(parents=True, exist_ok=True)
        try:
            if kind == "file":
                local_tmp_file = tmp_stage / posixpath.basename(clean_src)
                self._run_rsync(
                    f"{self._destination()}:{clean_src}",
                    str(local_tmp_file),
                    exclude_patterns=exclude_pats,
                    pull=True,
                )
                assert_no_symlinks(local_tmp_file)
                total_bytes, actual_sha, _ = _sha256_regular_file(local_tmp_file)
                if actual_sha != expected_sha:
                    raise SyncIntegrityError(
                        f"SSH stage_out file SHA-256 mismatch: {actual_sha} != {expected_sha}"
                    )
                is_existing_dir = False
                if os.path.lexists(abs_dst) and abs_dst.is_dir():
                    dir_fd = open_dir_nofollow(abs_dst, create=False, anchor_root=anchor_root)
                    os.close(dir_fd)
                    is_existing_dir = True
                target_file = (
                    abs_dst / local_tmp_file.name
                    if is_existing_dir
                    else abs_dst
                )
                atomic_replace_file_nofollow(
                    local_tmp_file, target_file, anchor_root=anchor_root
                )
                return VerifiedManifest(
                    remote_path=clean_src,
                    local_path=target_file,
                    sha256=actual_sha,
                    total_bytes=total_bytes,
                    file_count=1,
                    chunk_count=1,
                    verified=True,
                )

            # Directory stage_out -> pull into staging, verify tree SHA-256, swap atomically.
            stage_dir = tmp_stage / "tree"
            stage_dir.mkdir(parents=True, exist_ok=True)
            self._run_rsync(
                f"{self._destination()}:{clean_src.rstrip('/')}/",
                f"{stage_dir}/",
                exclude_patterns=exclude_pats,
                pull=True,
            )
            assert_no_symlinks(stage_dir)
            actual_tree_sha = hash_directory_tree(stage_dir)
            if actual_tree_sha != expected_sha:
                raise SyncIntegrityError(
                    f"SSH stage_out directory SHA-256 mismatch: {actual_tree_sha} != {expected_sha}"
                )
            atomic_replace_dir_nofollow(stage_dir, abs_dst, anchor_root=anchor_root)
            return VerifiedManifest(
                remote_path=clean_src,
                local_path=local_dst,
                sha256=actual_tree_sha,
                total_bytes=int(remote_meta.get("total_bytes", 0)),
                file_count=int(remote_meta.get("file_count", 0)),
                chunk_count=1,
                verified=True,
            )
        finally:
            shutil.rmtree(tmp_stage, ignore_errors=True)

    def heartbeat(self, handle: WorkerHandle) -> HeartbeatStatus:
        """Probe SSH host health, verify lease workspace, and rehydrate across restarts."""
        with self._lock:
            if handle.lease_id in self._terminated_leases:
                return HeartbeatStatus(
                    lease_id=handle.lease_id,
                    alive=False,
                    preempted=False,
                    gpu_shape=handle.gpu_shape,
                    burn_rate_per_hr=handle.burn_rate_per_hr,
                    message="SSH lease terminated",
                )
        try:
            clean_work_dir = validate_remote_path(handle.work_dir)
            hb_code = "\n".join(
                [
                    "import json, os, subprocess",
                    f"_WORK_DIR = {clean_work_dir!r}",
                    "work_dir_exists = os.path.isdir(_WORK_DIR) and not os.path.islink(_WORK_DIR)",
                    "stats = {}",
                    "try:",
                    "    p = subprocess.run(",
                    "        [",
                    "            'nvidia-smi',",
                    "            '--query-gpu=name,memory.used,memory.total,utilization.gpu',",
                    "            '--format=csv,noheader,nounits',",
                    "        ],",
                    "        capture_output=True, text=True, timeout=2.0,",
                    "    )",
                    "    if p.returncode == 0 and p.stdout.strip():",
                    "        line0 = p.stdout.strip().splitlines()[0]",
                    "        parts = [x.strip() for x in line0.split(',')]",
                    "        if len(parts) >= 4:",
                    "            stats = {",
                    "                'gpu_name': parts[0],",
                    "                'vram_used_mb': float(parts[1]),",
                    "                'vram_total_mb': float(parts[2]),",
                    "                'gpu_util_pct': float(parts[3]),",
                    "            }",
                    "except Exception:",
                    "    pass",
                    "out = {'alive': True, 'work_dir_exists': work_dir_exists, 'gpu_stats': stats}",
                    "print('WEAVE_JSON:' + json.dumps(out), flush=True)",
                ]
            )
            info = self._run_remote_python(
                hb_code,
                allow_during_stop=True,
                timeout_s=float(self._require_target().connect_timeout_s) + 5.0,
            )
        except Exception as exc:
            return HeartbeatStatus(
                lease_id=handle.lease_id,
                alive=False,
                preempted=False,
                gpu_shape=handle.gpu_shape,
                burn_rate_per_hr=handle.burn_rate_per_hr,
                message=str(exc),
            )
        work_dir_ok = bool(info.get("work_dir_exists", True))
        is_alive = bool(info.get("alive", True)) and work_dir_ok
        if not is_alive:
            msg = (
                f"SSH lease work_dir missing: {handle.work_dir}"
                if not work_dir_ok
                else "ssh worker unavailable"
            )
            return HeartbeatStatus(
                lease_id=handle.lease_id,
                alive=False,
                preempted=False,
                gpu_shape=handle.gpu_shape,
                burn_rate_per_hr=handle.burn_rate_per_hr,
                message=msg,
            )
        with self._lock:
            if (
                handle.lease_id not in self._terminated_leases
                and handle.lease_id not in self._leases
            ):
                self._leases[handle.lease_id] = handle
                self._lease_jobs.setdefault(handle.lease_id, [])
        raw_gpu = info.get("gpu_stats")
        gpu_stats: dict[str, Any] = raw_gpu if isinstance(raw_gpu, dict) else {}
        vram_used = gpu_stats.get("vram_used_mb")
        vram_total = gpu_stats.get("vram_total_mb")
        gpu_util = gpu_stats.get("gpu_util_pct")
        return HeartbeatStatus(
            lease_id=handle.lease_id,
            alive=True,
            preempted=False,
            gpu_shape=str(gpu_stats.get("gpu_name") or handle.gpu_shape or "") or None,
            vram_used_mb=float(vram_used) if vram_used is not None else None,
            vram_total_mb=float(vram_total) if vram_total is not None else None,
            gpu_util_pct=float(gpu_util) if gpu_util is not None else None,
            burn_rate_per_hr=handle.burn_rate_per_hr,
            message="ssh worker ready",
        )

    def terminate(self, handle: WorkerHandle) -> None:
        """Stop mirrors, clean remote PGIDs, and close ControlMaster only when last lease ends."""
        with self._lock:
            workers = self._mirror_workers.pop(handle.lease_id, [])
        for worker in workers:
            worker.stop(timeout_s=2.0)

        with contextlib.suppress(Exception):
            self.clean_remote_pgids(handle, allow_during_stop=True)

        with self._lock:
            self._leases.pop(handle.lease_id, None)
            self._terminated_leases.add(handle.lease_id)
            lease_job_ids = self._lease_jobs.pop(handle.lease_id, [])
            for jid in lease_job_ids:
                self._job_pgids.pop(jid, None)
            should_close_master = (
                len(self._leases) == 0 and self._provisioning_count == 0
            )

        if self._target is not None and should_close_master:
            with contextlib.suppress(Exception):
                self._run_process(
                    [*self._ssh_base_args(), "-O", "exit", "--", self._destination()],
                    allow_during_stop=True,
                    timeout_s=10.0,
                )

    def list_leases(self) -> list[WorkerHandle]:
        with self._lock:
            return list(self._leases.values())

    def probe_remote_checkpoints(
        self, handle: WorkerHandle, remote_checkpoint_dir: str
    ) -> RemoteCheckpointProbe | None:
        """Probe remote checkpoint directory SHA-256 fingerprint while ignoring `.tmp`/`.part`."""
        self._require_lease(handle.lease_id)
        payload = self._run_remote_python(
            render_remote_probe_ckpt_code(
                remote_checkpoint_dir, ignore_suffixes=DEFAULT_IGNORE_SUFFIXES
            )
        )
        return build_checkpoint_probe(payload)

    def create_checkpoint_mirror_worker(
        self,
        handle: WorkerHandle,
        remote_checkpoint_dir: str,
        local_target_dir: Path,
        mirror_archive_dir: Path,
        *,
        interval_s: float | None = None,
        keep_last: int | None = None,
        job_id: str = "job",
        lab_id: str = "default",
        on_mirror: Callable[[CheckpointMirrorRecord], None] | None = None,
        on_error: Callable[[Exception], None] | None = None,
        lease_expires_at_mono: float | None = None,
        pre_expiry_sync_s: float = 600.0,
        anchor_root: Path | None = None,
    ) -> CheckpointMirrorWorker:
        """Create a lock-safe periodic `CheckpointMirrorWorker` syncing over SSH/rsync."""
        target = self._require_target()
        eff_interval = float(interval_s or target.checkpoint_sync_interval_s)
        eff_keep = int(keep_last or target.checkpoint_mirror_keep_last)

        def _probe() -> RemoteCheckpointProbe | None:
            return self.probe_remote_checkpoints(handle, remote_checkpoint_dir)

        def _pull(staging_dir: Path) -> VerifiedManifest:
            return self._stage_out_impl(
                handle,
                remote_checkpoint_dir,
                staging_dir,
                ignore_suffixes=DEFAULT_IGNORE_SUFFIXES,
            )

        worker = CheckpointMirrorWorker(
            interval_s=eff_interval,
            remote_probe_fn=_probe,
            pull_fn=_pull,
            local_target_dir=local_target_dir,
            mirror_archive_dir=mirror_archive_dir,
            keep_last=eff_keep,
            on_mirror=on_mirror,
            lab_id=lab_id,
            job_id=job_id,
            lease_id=handle.lease_id,
            remote_path=remote_checkpoint_dir,
            on_error=on_error,
            lease_expires_at_mono=lease_expires_at_mono,
            pre_expiry_sync_s=pre_expiry_sync_s,
            anchor_root=anchor_root,
        )
        with self._lock:
            self._mirror_workers.setdefault(handle.lease_id, []).append(worker)
        return worker

    def clean_remote_pgids(self, handle: WorkerHandle, *, allow_during_stop: bool = False) -> int:
        """Terminate any lingering remote training PGIDs before isolated eval or teardown."""
        with self._lock:
            job_ids = list(self._lease_jobs.get(handle.lease_id, ()))
            pgids = [self._job_pgids[jid] for jid in job_ids if jid in self._job_pgids]
        payload = self._run_remote_python(
            render_remote_clean_pgids_code(handle.work_dir, pgids),
            allow_during_stop=allow_during_stop,
        )
        killed = payload.get("killed_pgids", [])
        killed_sups = payload.get("killed_supervisor_pids", [])
        unique_killed: set[int] = set()
        if isinstance(killed, list):
            unique_killed.update(int(x) for x in killed if isinstance(x, int))
        if isinstance(killed_sups, list):
            unique_killed.update(int(x) for x in killed_sups if isinstance(x, int))
        return len(unique_killed)

    def prepare_isolated_eval_dir(self, handle: WorkerHandle, eval_id: int | str) -> str:
        """Create an isolated `0o700` evaluation directory outside agent work_dir."""
        self._require_target()
        self._require_lease(handle.lease_id)
        eval_root = posixpath.join(self._resolve_remote_root(), "evals")
        payload = self._run_remote_python(render_remote_eval_dir_code(eval_root, eval_id))
        return str(payload["eval_dir"])

    def remove_remote_dir(self, handle: WorkerHandle, remote_dir: str) -> None:
        """Safely remove an isolated remote directory on the SSH host."""
        clean_target = validate_remote_path(remote_dir, forbid_roots=True)
        if clean_target == validate_remote_path(handle.work_dir):
            raise ValueError(f"Refusing to remove worker root directory: {clean_target}")
        self._run_remote_python(render_remote_rmdir_code(clean_target))


__all__ = ["SshConnector", "SshTarget"]
