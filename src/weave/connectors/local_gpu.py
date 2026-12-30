"""Native multi-GPU local compute connector (`local_gpu`) with exclusive cross-process locking."""

from __future__ import annotations

import contextlib
import errno
import fcntl
import json
import os
import re
import stat
import subprocess
import threading
import uuid
import weakref
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from weave.connectors.base import (
    CapacityQuote,
    CapacityUnavailableError,
    ConnectorCancelledError,
    ConnectorError,
    ConnectorPolicyError,
    HeartbeatStatus,
    InvalidSkuError,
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
    DEFAULT_IGNORE_SUFFIXES,
    CheckpointMirrorWorker,
    RemoteCheckpointProbe,
    _open_regular_file_nofollow,
    _sha256_regular_file,
    probe_checkpoint_directory,
)
from weave.paths import (
    PathContainmentError,
    SymlinkViolationError,
    assert_contained_within,
    assert_no_symlinks,
    atomic_replace_dir_nofollow,
    atomic_replace_file_nofollow,
    copy_tree_nofollow,
    default_weave_home,
    hash_directory_tree,
    open_dir_nofollow,
)
from weave.sandbox import (
    MountSpec,
    ResourceLimits,
    SandboxBackend,
    SandboxMountError,
    SandboxSpec,
    SandboxUnavailableError,
    select_sandbox_backend,
)
from weave.sandbox.base import (
    normalize_container_path,
    validate_scratch_dir_forbid_host_tmp,
)
from weave.types import (
    COLAB_GPU_CATALOG,
    NON_COLAB_GPU_CATALOG,
    CampaignPolicy,
    CheckpointMirrorRecord,
    GpuSkuInfo,
    ResourceSpec,
    normalize_gpu_shape,
)

WEAVE_LOCAL_GPUS_ENV = "WEAVE_LOCAL_GPUS"
WEAVE_LOCAL_GPU_STATE_ROOT_ENV = "WEAVE_LOCAL_GPU_STATE_ROOT"

_NVIDIA_SMI_TIMEOUT_S = 10.0
_NVIDIA_SMI_HEARTBEAT_TIMEOUT_S = 3.0
_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_PREFIX_COUNT_RE = re.compile(r"^(\d+)[xX](.*)$")
_SUFFIX_COUNT_RE = re.compile(r"^(.*):(\d+)$")

_SHARED_NVIDIA_DEV_NODES: tuple[str, ...] = (
    "/dev/nvidiactl",
    "/dev/nvidia-uvm",
    "/dev/nvidia-uvm-tools",
    "/dev/nvidia-modeset",
)

# Non-secret job metadata variables allowed through `job.env`; all other `WEAVE_*` vars
# (API keys, broker/control tokens, sockets, host config) are scrubbed fail-closed.
_ALLOWED_WEAVE_JOB_ENV_KEYS: frozenset[str] = frozenset(
    {
        "WEAVE_LAB_ID",
        "WEAVE_JOB_ID",
        "WEAVE_BRANCH_ID",
        "WEAVE_TRAIN_DATA_DIR",
        "WEAVE_EVAL_ZONE",
        "WEAVE_RESUME_DIR",
    }
)
_PINNED_GPU_ENV_KEYS: frozenset[str] = frozenset(
    {
        "CUDA_VISIBLE_DEVICES",
        "NVIDIA_VISIBLE_DEVICES",
        "CUDA_DEVICE_ORDER",
    }
)
_STRIPPED_JOB_ENV_PREFIXES: tuple[str, ...] = (
    "APPTAINER_",
    "APPTAINERENV_",
    "SINGULARITY_",
    "SINGULARITYENV_",
)
_STRIPPED_JOB_ENV_KEYS: frozenset[str] = frozenset(
    {
        "LD_PRELOAD",
        "LD_AUDIT",
    }
)

_KNOWN_CATALOG_SHAPES: dict[str, GpuSkuInfo] = {
    **NON_COLAB_GPU_CATALOG,
    **{k: v for k, v in COLAB_GPU_CATALOG.items() if v.kind == "gpu"},
}

# Ordered from most specific to least specific so e.g. L40S matches before L40/L4 and
# H200 matches before H100.
_NVIDIA_SHAPE_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bGB200\b"), "GB200"),
    (re.compile(r"\bB200\b"), "B200"),
    (re.compile(r"\bB100\b"), "B100"),
    (re.compile(r"\bH200\b"), "H200"),
    (re.compile(r"\bH100\b"), "H100"),
    (re.compile(r"\bA100\b"), "A100"),
    (re.compile(r"\bL40S\b"), "L40S"),
    (re.compile(r"\bL40\b"), "L40"),
    (re.compile(r"\bL4\b"), "L4"),
    (re.compile(r"\bT4\b"), "T4"),
    (re.compile(r"\bV100\b"), "V100"),
    (re.compile(r"\bA10G\b"), "A10G"),
    (re.compile(r"\bA10\b"), "A10"),
    (re.compile(r"\bA30\b"), "A30"),
    (re.compile(r"\bA40\b"), "A40"),
    (re.compile(r"\bG4\b"), "G4"),
    (re.compile(r"\bRTX[\s_-]*6000[\s_-]*ADA\b"), "RTX6000ADA"),
    (re.compile(r"\bRTX[\s_-]*A6000\b"), "RTXA6000"),
    (re.compile(r"\bRTX[\s_-]*A5000\b"), "RTXA5000"),
    (re.compile(r"\bRTX[\s_-]*A4500\b"), "RTXA4500"),
    (re.compile(r"\bRTX[\s_-]*A4000\b"), "RTXA4000"),
    (re.compile(r"\bRTX[\s_-]*5090\b"), "RTX5090"),
    (re.compile(r"\bRTX[\s_-]*5080\b"), "RTX5080"),
    (re.compile(r"\bRTX[\s_-]*4090\b"), "RTX4090"),
    (re.compile(r"\bRTX[\s_-]*4080[\s_-]*SUPER\b"), "RTX4080SUPER"),
    (re.compile(r"\bRTX[\s_-]*4080\b"), "RTX4080"),
    (re.compile(r"\bRTX[\s_-]*3090[\s_-]*TI\b"), "RTX3090TI"),
    (re.compile(r"\bRTX[\s_-]*3090\b"), "RTX3090"),
    (re.compile(r"\bRTX[\s_-]*3080[\s_-]*TI\b"), "RTX3080TI"),
    (re.compile(r"\bRTX[\s_-]*3080\b"), "RTX3080"),
    (re.compile(r"\bA6000\b"), "A6000"),
)
_GENERIC_RTX_RE = re.compile(r"\bRTX[\s_-]*([A-Z]?\d{3,4}(?:[\s_-]*(?:TI|SUPER|ADA))?)\b")

# Process-wide GPU slot tracker guarded by `_PROCESS_SLOT_LOCK` so multiple connector
# instances inside the same Python process also enforce strict mutual exclusion without
# ever re-opening or closing a held lock FD (critical on POSIX-emulated flock mounts).
_PROCESS_SLOT_LOCK = threading.RLock()
_PROCESS_HELD_SLOTS: set[tuple[str, int]] = set()


@dataclass(frozen=True)
class GpuDeviceInfo:
    """Discovered local GPU device descriptor."""

    index: int
    name: str
    gpu_shape: str
    vram_mib: int
    uuid: str | None = None

    def __post_init__(self) -> None:
        if isinstance(self.index, bool) or self.index < 0:
            raise ValueError(f"GpuDeviceInfo.index must be >= 0, got {self.index!r}")
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError(f"GpuDeviceInfo.name must be non-empty, got {self.name!r}")
        norm_shape = normalize_gpu_shape(self.gpu_shape)
        if norm_shape is None:
            raise ValueError(f"GpuDeviceInfo.gpu_shape must be non-empty, got {self.gpu_shape!r}")
        object.__setattr__(self, "gpu_shape", norm_shape)
        if isinstance(self.vram_mib, bool) or self.vram_mib < 0:
            raise ValueError(f"GpuDeviceInfo.vram_mib must be >= 0, got {self.vram_mib!r}")
        if self.uuid is not None:
            cleaned_uuid = self.uuid.strip()
            object.__setattr__(self, "uuid", cleaned_uuid or None)

    @property
    def vram_gb(self) -> float:
        """Return total device VRAM in GiB rounded to 2 decimal places."""
        return round(self.vram_mib / 1024.0, 2)


@dataclass
class _HeldGpuSlot:
    device: GpuDeviceInfo
    fd: int
    lock_path: Path
    process_key: tuple[str, int]
    lease_id: str


@dataclass
class _HeldSlotsState:
    """Detached state container for leak-free `weakref.finalize` FD cleanup."""

    lock: threading.RLock = field(default_factory=threading.RLock)
    slots: dict[int, _HeldGpuSlot] = field(default_factory=dict)
    held_indices: set[int] = field(default_factory=set)


@dataclass
class _LocalGpuJobRecord:
    ref: JobRef
    proc: subprocess.Popen[bytes]
    log_path: Path
    started_at: datetime
    gpu_indices: tuple[int, ...]
    cuda_visible_devices: str
    finished_at: datetime | None = None
    exit_code: int | None = None
    cancelled: bool = False


def _release_slot_fd(slot: _HeldGpuSlot) -> None:
    """Unlock and close a single GPU lock file descriptor and unregister it in-process."""
    try:
        with contextlib.suppress(OSError):
            fcntl.flock(slot.fd, fcntl.LOCK_UN)
    finally:
        with contextlib.suppress(OSError):
            os.close(slot.fd)
        with _PROCESS_SLOT_LOCK:
            _PROCESS_HELD_SLOTS.discard(slot.process_key)


def _finalize_held_slots(state: _HeldSlotsState) -> None:
    with state.lock:
        slots = list(state.slots.values())
        state.slots.clear()
        state.held_indices.clear()
    for slot in slots:
        _release_slot_fd(slot)


def normalize_nvidia_gpu_name(raw_name: str) -> str:
    """Map an NVIDIA GPU name or SKU string to a canonical uppercase shape (e.g. `H100`, `L4`)."""
    norm = normalize_gpu_shape(raw_name)
    if norm is None:
        raise ValueError(f"GPU name must be non-empty, got {raw_name!r}")

    if norm in _KNOWN_CATALOG_SHAPES:
        return norm

    for pattern, canonical in _NVIDIA_SHAPE_PATTERNS:
        if pattern.search(norm) is not None:
            return canonical

    rtx_match = _GENERIC_RTX_RE.search(norm)
    if rtx_match is not None:
        suffix = re.sub(r"[\s_-]+", "", rtx_match.group(1))
        return f"RTX{suffix}"

    # Fallback: strip common vendor prefixes and collapse separators.
    stripped = re.sub(r"\b(?:NVIDIA|TESLA|GEFORCE|QUADRO|GRAPHICS|GPU)\b", "", norm).strip()
    collapsed = re.sub(r"[^A-Z0-9._+-]+", "-", stripped).strip("-")
    return collapsed or re.sub(r"[^A-Z0-9._+-]+", "-", norm).strip("-")


def parse_gpu_request(gpu: str | None) -> tuple[str | None, int]:
    """Parse `spec.gpu` into `(normalized_shape_or_none, count)`.

    Supports:
    - `None` -> `(None, 1)` (any 1 free GPU)
    - Single shape: `"L4"`, `"H100"`, `"NVIDIA L40S"` -> `("L4", 1)`, `("H100", 1)`, `("L40S", 1)`
    - Multi-GPU count: `"2xL4"`, `"L4:2"`, `"2xH100"`, `"H100:2"` -> `("L4", 2)`, `("H100", 2)`
    """
    norm = normalize_gpu_shape(gpu)
    if norm is None:
        return None, 1

    has_prefix = _PREFIX_COUNT_RE.fullmatch(norm)
    has_suffix = _SUFFIX_COUNT_RE.fullmatch(norm)
    if has_prefix is not None and has_suffix is not None:
        raise InvalidSkuError(f"Invalid GPU request {gpu!r}: ambiguous multi-GPU count syntax")

    if has_prefix is not None:
        count = int(has_prefix.group(1))
        raw_shape = has_prefix.group(2).strip()
        if count < 1 or not raw_shape or ":" in raw_shape:
            raise InvalidSkuError(f"Invalid GPU request {gpu!r}: count must be >= 1 with a shape")
        shape = None if raw_shape == "ANY" else normalize_nvidia_gpu_name(raw_shape)
        return shape, count

    if has_suffix is not None:
        raw_shape = has_suffix.group(1).strip()
        count = int(has_suffix.group(2))
        if count < 1 or not raw_shape or ":" in raw_shape:
            raise InvalidSkuError(f"Invalid GPU request {gpu!r}: count must be >= 1 with a shape")
        shape = None if raw_shape == "ANY" else normalize_nvidia_gpu_name(raw_shape)
        return shape, count

    if ":" in norm:
        raise InvalidSkuError(f"Invalid GPU request {gpu!r}: malformed count suffix")

    if norm == "ANY":
        return None, 1
    return normalize_nvidia_gpu_name(norm), 1


def _default_vram_mib_for_shape(shape: str) -> int:
    info = _KNOWN_CATALOG_SHAPES.get(shape)
    if info is not None and info.vram_gb > 0:
        return round(info.vram_gb * 1024.0)
    return 0


def parse_local_gpus_env(raw: str) -> list[GpuDeviceInfo]:
    """Parse `WEAVE_LOCAL_GPUS` (`index:name[:vram_mib[:uuid]],...` or `none`)."""
    cleaned = raw.strip()
    if not cleaned or cleaned.lower() == "none":
        return []

    devices: list[GpuDeviceInfo] = []
    seen_indices: set[int] = set()
    for raw_entry in cleaned.split(","):
        entry = raw_entry.strip()
        if not entry:
            raise ValueError(f"Malformed {WEAVE_LOCAL_GPUS_ENV} entry (empty segment): {raw!r}")
        parts = [p.strip() for p in entry.split(":")]
        if len(parts) < 2 or len(parts) > 4:
            raise ValueError(
                f"Malformed {WEAVE_LOCAL_GPUS_ENV} entry {entry!r}: "
                "expected 'index:name[:vram_mib[:uuid]]'"
            )
        try:
            idx = int(parts[0])
        except ValueError as exc:
            raise ValueError(
                f"Invalid GPU index in {WEAVE_LOCAL_GPUS_ENV} entry {entry!r}"
            ) from exc
        if idx < 0:
            raise ValueError(
                f"GPU index must be >= 0 in {WEAVE_LOCAL_GPUS_ENV} entry {entry!r}"
            )
        if idx in seen_indices:
            raise ValueError(f"Duplicate GPU index {idx} in {WEAVE_LOCAL_GPUS_ENV}: {raw!r}")
        seen_indices.add(idx)

        raw_name = parts[1]
        if not raw_name:
            raise ValueError(
                f"Missing GPU name in {WEAVE_LOCAL_GPUS_ENV} entry {entry!r}"
            )
        shape = normalize_nvidia_gpu_name(raw_name)

        if len(parts) >= 3 and parts[2]:
            try:
                vram_mib = round(float(parts[2]))
            except ValueError as exc:
                raise ValueError(
                    f"Invalid VRAM MiB in {WEAVE_LOCAL_GPUS_ENV} entry {entry!r}"
                ) from exc
            if vram_mib < 0:
                raise ValueError(
                    f"VRAM MiB must be >= 0 in {WEAVE_LOCAL_GPUS_ENV} entry {entry!r}"
                )
        else:
            vram_mib = _default_vram_mib_for_shape(shape)

        gpu_uuid = parts[3] if len(parts) == 4 and parts[3] else None
        devices.append(
            GpuDeviceInfo(
                index=idx,
                name=raw_name,
                gpu_shape=shape,
                vram_mib=vram_mib,
                uuid=gpu_uuid,
            )
        )

    devices.sort(key=lambda d: d.index)
    return devices


def discover_local_gpus(*, env: Mapping[str, str] | None = None) -> list[GpuDeviceInfo]:
    """Discover local GPUs via `WEAVE_LOCAL_GPUS` override or `nvidia-smi` (`shell=False`)."""
    env_map = os.environ if env is None else env
    override = env_map.get(WEAVE_LOCAL_GPUS_ENV)
    if override is not None and override.strip():
        return parse_local_gpus_env(override)

    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,name,memory.total,uuid",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            shell=False,
            timeout=_NVIDIA_SMI_TIMEOUT_S,
            check=False,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
        return []

    if proc.returncode != 0 or not proc.stdout.strip():
        return []

    devices: list[GpuDeviceInfo] = []
    seen_indices: set[int] = set()
    for raw_line in proc.stdout.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 3:
            continue
        try:
            idx = int(parts[0])
        except ValueError:
            continue
        if idx < 0 or idx in seen_indices:
            continue
        raw_name = parts[1]
        if not raw_name:
            continue
        try:
            vram_mib = round(float(parts[2]))
        except ValueError:
            vram_mib = 0
        if vram_mib < 0:
            vram_mib = 0
        raw_uuid = parts[3] if len(parts) >= 4 else ""
        gpu_uuid = raw_uuid if raw_uuid and raw_uuid != "[N/A]" else None
        shape = normalize_nvidia_gpu_name(raw_name)
        seen_indices.add(idx)
        devices.append(
            GpuDeviceInfo(
                index=idx,
                name=raw_name,
                gpu_shape=shape,
                vram_mib=vram_mib,
                uuid=gpu_uuid,
            )
        )

    devices.sort(key=lambda d: d.index)
    return devices


def _validate_safe_id(value: str, *, label: str) -> str:
    if (
        not isinstance(value, str)
        or value in {".", ".."}
        or not _SAFE_ID_RE.fullmatch(value)
    ):
        raise PathContainmentError(
            f"Invalid {label} {value!r}: must match {_SAFE_ID_RE.pattern}"
        )
    return value


def _validate_no_symlink_components(path: Path, *, anchor_root: Path) -> None:
    """Ensure every existing path component between `anchor_root` and `path` is symlink-free."""
    resolved_anchor = anchor_root.expanduser().resolve()
    if os.path.islink(anchor_root) or os.path.islink(resolved_anchor):
        raise SymlinkViolationError(f"Symlink disallowed at anchor root: {anchor_root}")
    abs_path = Path(os.path.abspath(str(path)))
    if not abs_path.is_relative_to(resolved_anchor):
        raise PathContainmentError(f"Path {path} escapes root {resolved_anchor}")
    rel_parts = abs_path.relative_to(resolved_anchor).parts
    if not rel_parts:
        return

    cur_fd = os.open(resolved_anchor, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        prefix = str(resolved_anchor)
        for i, part in enumerate(rel_parts):
            label = f"{prefix}/{part}"
            try:
                st = os.lstat(part, dir_fd=cur_fd)
            except FileNotFoundError:
                return
            if stat.S_ISLNK(st.st_mode):
                raise SymlinkViolationError(f"Symlink disallowed in path: {label}")
            is_last = i == len(rel_parts) - 1
            if is_last:
                return
            if not stat.S_ISDIR(st.st_mode):
                raise NotADirectoryError(f"Expected directory component: {label}")
            try:
                nxt_fd = os.open(
                    part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=cur_fd
                )
            except OSError as exc:
                if exc.errno == errno.ELOOP:
                    raise SymlinkViolationError(f"Symlink disallowed in path: {label}") from exc
                raise
            os.close(cur_fd)
            cur_fd = nxt_fd
            prefix = label
    finally:
        os.close(cur_fd)


def _rmtree_dir_fd_nofollow(parent_fd: int, name: str, *, label: str) -> None:
    try:
        st = os.lstat(name, dir_fd=parent_fd)
    except FileNotFoundError:
        return
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
        os.unlink(name, dir_fd=parent_fd)
        return
    try:
        dir_fd = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent_fd)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            os.unlink(name, dir_fd=parent_fd)
            return
        raise
    try:
        for entry in list(os.scandir(dir_fd)):
            if entry.is_symlink() or not entry.is_dir(follow_symlinks=False):
                os.unlink(entry.name, dir_fd=dir_fd)
            else:
                _rmtree_dir_fd_nofollow(dir_fd, entry.name, label=f"{label}/{entry.name}")
    finally:
        os.close(dir_fd)
    os.rmdir(name, dir_fd=parent_fd)


def _rmtree_nofollow(target: Path, *, anchor_root: Path) -> None:
    """Recursively remove `target` beneath `anchor_root` without following any symlinks."""
    resolved_anchor = anchor_root.expanduser().resolve()
    abs_target = Path(os.path.abspath(str(target)))
    if abs_target == resolved_anchor or not abs_target.is_relative_to(resolved_anchor):
        raise PathContainmentError(
            f"Refusing to remove path outside or equal to anchor root: {target}"
        )
    if not os.path.lexists(abs_target):
        return
    parent_fd = open_dir_nofollow(abs_target.parent, create=False, anchor_root=resolved_anchor)
    try:
        _rmtree_dir_fd_nofollow(parent_fd, abs_target.name, label=str(abs_target))
    finally:
        os.close(parent_fd)


def _copy_single_file_atomic_nofollow(
    src_file: Path,
    dst_file: Path,
    *,
    anchor_root: Path | None = None,
) -> tuple[int, str]:
    """Copy a single regular file safely (`O_NOFOLLOW`) and return `(bytes, sha256)`."""
    if os.path.islink(src_file):
        raise SymlinkViolationError(f"Symlink disallowed at source file: {src_file}")
    if os.path.islink(dst_file):
        raise SymlinkViolationError(f"Symlink disallowed at destination file: {dst_file}")
    total_bytes, expected_sha, st = _sha256_regular_file(src_file)
    atomic_replace_file_nofollow(
        src_file,
        dst_file,
        anchor_root=anchor_root,
        mode=stat.S_IMODE(st.st_mode),
    )
    return total_bytes, expected_sha


def _sanitize_job_env(
    job_env: Mapping[str, str],
    *,
    cuda_visible_devices: str,
) -> dict[str, str]:
    """Scrub `WEAVE_*` secrets / hijack vars and pin `CUDA_VISIBLE_DEVICES` strictly."""
    sanitized: dict[str, str] = {}
    for key, value in job_env.items():
        upper_key = key.upper()
        if upper_key in _PINNED_GPU_ENV_KEYS or upper_key in _STRIPPED_JOB_ENV_KEYS:
            continue
        if upper_key.startswith(_STRIPPED_JOB_ENV_PREFIXES):
            continue
        if upper_key.startswith("WEAVE_") and upper_key not in _ALLOWED_WEAVE_JOB_ENV_KEYS:
            continue
        sanitized[key] = value

    sanitized["CUDA_VISIBLE_DEVICES"] = cuda_visible_devices
    sanitized["NVIDIA_VISIBLE_DEVICES"] = cuda_visible_devices
    sanitized["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    return sanitized


def _collect_nvidia_device_mounts(
    gpu_indices: Sequence[int],
    *,
    existing_targets: set[str],
) -> list[MountSpec]:
    """Bind-mount only the lease's reserved `/dev/nvidia<idx>` and shared control nodes."""
    mounts: list[MountSpec] = []
    candidates = [
        *_SHARED_NVIDIA_DEV_NODES,
        *(f"/dev/nvidia{idx}" for idx in gpu_indices),
    ]
    for dev_str in candidates:
        if dev_str in existing_targets:
            continue
        if os.path.lexists(dev_str) and not os.path.islink(dev_str):
            mounts.append(
                MountSpec(
                    host_path=Path(dev_str),
                    container_path=dev_str,
                    read_only=False,
                    forbid_symlinks=False,
                    dev_bind=True,
                )
            )
            existing_targets.add(dev_str)
    return mounts


def _query_nvidia_smi_telemetry(gpu_indices: Sequence[int]) -> dict[str, float] | None:
    """Query aggregate live VRAM/utilization for specific GPU indices via `nvidia-smi`."""
    if not gpu_indices:
        return None
    id_arg = ",".join(str(idx) for idx in gpu_indices)
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                f"--id={id_arg}",
                "--query-gpu=memory.used,memory.total,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            shell=False,
            timeout=_NVIDIA_SMI_HEARTBEAT_TIMEOUT_S,
            check=False,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
        return None

    if proc.returncode != 0 or not proc.stdout.strip():
        return None

    used_vals: list[float] = []
    total_vals: list[float] = []
    util_vals: list[float] = []
    for raw_line in proc.stdout.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 3:
            continue
        try:
            used_vals.append(float(parts[0]))
            total_vals.append(float(parts[1]))
            util_vals.append(float(parts[2]))
        except ValueError:
            continue
    if not total_vals:
        return None
    return {
        "vram_used_mb": sum(used_vals),
        "vram_total_mb": sum(total_vals),
        "gpu_util_pct": sum(util_vals) / float(len(util_vals)),
    }


class LocalMultiGpuConnector:
    """Fail-closed local multi-GPU connector with cross-process exclusive `flock` slot locking."""

    supports_parallel_replay: bool = True

    def __init__(
        self,
        sandbox: SandboxBackend | None = None,
        *,
        state_root: Path | None = None,
        devices: Sequence[GpuDeviceInfo] | None = None,
        egress_sock: Path | None = None,
        scratch_dir: Path | None = None,
        limits: ResourceLimits | None = None,
        process_registry: ProcessRegistry | None = None,
        checkpoint_sync_interval_s: float = 600.0,
        checkpoint_mirror_keep_last: int = 2,
    ) -> None:
        if sandbox is not None:
            self._sandbox = sandbox
        else:
            env_sif = os.environ.get("WEAVE_SANDBOX_SIF", "").strip()
            sif_path = Path(env_sif) if env_sif else None
            self._sandbox = select_sandbox_backend("auto", sif_path=sif_path)
        if state_root is not None:
            raw_root = state_root.expanduser()
        else:
            env_root = os.environ.get(WEAVE_LOCAL_GPU_STATE_ROOT_ENV, "").strip()
            raw_root = (
                Path(env_root).expanduser()
                if env_root
                else (default_weave_home() / "local_gpu")
            )
        if os.path.islink(raw_root):
            raise SymlinkViolationError(f"Symlink disallowed at state_root: {raw_root}")
        self._raw_state_root = raw_root
        self._state_root = raw_root.resolve()
        self._explicit_devices: tuple[GpuDeviceInfo, ...] | None = (
            tuple(sorted(devices, key=lambda d: d.index)) if devices is not None else None
        )
        self._egress_sock = egress_sock
        self._scratch_dir = scratch_dir
        self._limits = limits
        self._registry = process_registry or ProcessRegistry()
        self._checkpoint_sync_interval_s = float(checkpoint_sync_interval_s)
        self._checkpoint_mirror_keep_last = int(checkpoint_mirror_keep_last)

        self._slots_state = _HeldSlotsState()
        self._lock = self._slots_state.lock
        self._held_gpu_indices: set[int] = self._slots_state.held_indices
        self._held_slots: dict[int, _HeldGpuSlot] = self._slots_state.slots
        self._finalizer = weakref.finalize(self, _finalize_held_slots, self._slots_state)

        self._leases: dict[str, WorkerHandle] = {}
        self._lease_slots: dict[str, list[_HeldGpuSlot]] = {}
        self._lease_eval_dirs: dict[str, set[Path]] = {}
        self._jobs: dict[str, _LocalGpuJobRecord] = {}
        self._lease_jobs: dict[str, list[str]] = {}
        self._staged_cache: dict[tuple[str, str], StageManifest] = {}
        self._mirror_workers: dict[str, list[CheckpointMirrorWorker]] = {}

    @classmethod
    def from_policy(cls, policy: CampaignPolicy) -> LocalMultiGpuConnector:
        """Instantiate `LocalMultiGpuConnector` from `CampaignPolicy` and host env."""
        env_sif = os.environ.get("WEAVE_SANDBOX_SIF", "").strip()
        sif_path = Path(env_sif) if env_sif else None
        sandbox = select_sandbox_backend(policy.sandbox_backend, sif_path=sif_path)
        env_root = os.environ.get(WEAVE_LOCAL_GPU_STATE_ROOT_ENV, "").strip()
        state_root = Path(env_root) if env_root else (default_weave_home() / "local_gpu")
        return cls(
            sandbox=sandbox,
            state_root=state_root,
            checkpoint_sync_interval_s=float(policy.checkpoint_sync_interval_s),
            checkpoint_mirror_keep_last=int(policy.checkpoint_mirror_keep_last),
        )

    @property
    def name(self) -> str:
        return "local_gpu"

    @property
    def sandbox(self) -> SandboxBackend:
        return self._sandbox

    @property
    def state_root(self) -> Path:
        return self._state_root

    @property
    def lock_dir(self) -> Path:
        return self._state_root / "gpu_locks"

    @property
    def process_registry(self) -> ProcessRegistry:
        return self._registry

    @property
    def is_stop_requested(self) -> bool:
        return self._registry.is_stop_requested

    def docs_path(self) -> Path:
        """Return path to the bundled `local_gpu.md` compute manual."""
        return Path(__file__).resolve().parent / "docs" / "local_gpu.md"

    def discover_gpus(self) -> list[GpuDeviceInfo]:
        """Return discovered host GPUs (explicit list, `WEAVE_LOCAL_GPUS`, or `nvidia-smi`)."""
        if self._explicit_devices is not None:
            return list(self._explicit_devices)
        return discover_local_gpus()

    def gpu_catalog(self) -> dict[str, GpuSkuInfo]:
        """Return zero-burn `GpuSkuInfo` catalog derived from discovered local GPUs."""
        devices = self.discover_gpus()
        max_vram_by_shape: dict[str, int] = {}
        for dev in devices:
            cur = max_vram_by_shape.get(dev.gpu_shape, 0)
            if dev.vram_mib > cur:
                max_vram_by_shape[dev.gpu_shape] = dev.vram_mib

        catalog: dict[str, GpuSkuInfo] = {}
        for shape in sorted(max_vram_by_shape):
            vram_mib = max_vram_by_shape[shape]
            if vram_mib > 0:
                vram_gb = round(vram_mib / 1024.0, 2)
            else:
                known = _KNOWN_CATALOG_SHAPES.get(shape)
                vram_gb = float(known.vram_gb) if known is not None else 0.0
            catalog[shape] = GpuSkuInfo(
                shape=shape,
                vram_gb=vram_gb,
                default_burn_rate_per_hr=0.0,
                high_burn=False,
                kind="gpu",
            )
        return catalog

    # ------------------------------------------------------------------
    # Secure state directory & exclusive cross-process GPU slot locking
    # ------------------------------------------------------------------

    def _ensure_state_root(self) -> Path:
        if os.path.islink(self._raw_state_root) or os.path.islink(self._state_root):
            raise SymlinkViolationError(f"Symlink disallowed at state_root: {self._state_root}")
        self._state_root.mkdir(parents=True, exist_ok=True, mode=0o700)
        os.chmod(self._state_root, 0o700)
        return self._state_root

    def _open_private_subdir_nofollow(self, rel_path: Path, *, mode: int = 0o700) -> int:
        root = self._ensure_state_root()
        target = root / rel_path
        fd = open_dir_nofollow(target, create=True, mode=mode, anchor_root=root)
        try:
            os.fchmod(fd, mode)
            return fd
        except BaseException:
            os.close(fd)
            raise

    def _allocate_apptainer_scratch_dir(
        self,
        lease_id: str,
        safe_job_id: str,
    ) -> Path:
        """Allocate a dedicated, symlink-free `0o700` per-job Apptainer `-W` scratch dir."""
        if self._scratch_dir is None:
            scratch_rel = Path("scratch") / lease_id / safe_job_id
            scratch_fd = self._open_private_subdir_nofollow(scratch_rel, mode=0o700)
            os.close(scratch_fd)
            return self._state_root / scratch_rel

        raw_str = str(self._scratch_dir)
        if not raw_str or any(ch in raw_str for ch in ("\x00", "\n", "\r")):
            raise SandboxMountError(
                f"Invalid local_gpu scratch_dir: {self._scratch_dir!r}"
            )
        expanded_base = Path(os.path.expanduser(raw_str))
        if ".." in expanded_base.parts:
            raise PathContainmentError(
                f"Parent traversal '..' disallowed in scratch_dir: {self._scratch_dir}"
            )
        if os.path.islink(expanded_base):
            raise SymlinkViolationError(
                f"Symlink disallowed at scratch_dir: {self._scratch_dir}"
            )

        lexical_base = Path(os.path.abspath(str(expanded_base)))
        try:
            resolved_base = expanded_base.resolve(strict=False)
        except (OSError, RuntimeError) as exc:
            raise SandboxMountError(
                f"Unable to resolve scratch_dir {self._scratch_dir!r}: {exc}"
            ) from exc
        for tmp_root in (Path("/tmp"), Path("/var/tmp")):
            for cand in (lexical_base, resolved_base):
                if tmp_root.is_relative_to(cand) or cand.is_relative_to(tmp_root):
                    raise SandboxMountError(
                        f"Sandbox scratch_dir {self._scratch_dir} (resolved {cand}) "
                        f"touches forbidden host tmp root {tmp_root}"
                    )
        if resolved_base == Path.home().resolve():
            raise SandboxMountError(
                f"Sandbox scratch_dir cannot be user HOME directory: {resolved_base}"
            )

        lease_dir = lexical_base / lease_id
        lease_fd = open_dir_nofollow(lease_dir, create=True, mode=0o700)
        try:
            os.fchmod(lease_fd, 0o700)
        finally:
            os.close(lease_fd)

        target_scratch = lease_dir / safe_job_id
        scratch_fd = open_dir_nofollow(
            target_scratch,
            create=True,
            mode=0o700,
            anchor_root=lease_dir,
        )
        try:
            os.fchmod(scratch_fd, 0o700)
        finally:
            os.close(scratch_fd)

        return validate_scratch_dir_forbid_host_tmp(target_scratch)

    def _open_lock_dir_fd(self) -> int:
        return self._open_private_subdir_nofollow(Path("gpu_locks"), mode=0o700)

    def _process_slot_key(self, gpu_index: int) -> tuple[str, int]:
        return (str(self.lock_dir), gpu_index)

    def _open_gpu_lock_file(self, lock_dir_fd: int, gpu_index: int) -> tuple[int, Path]:
        lock_name = f"gpu_{gpu_index}.lock"
        lock_path = self.lock_dir / lock_name
        try:
            fd = os.open(
                lock_name,
                os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK,
                0o600,
                dir_fd=lock_dir_fd,
            )
        except OSError as exc:
            if exc.errno == errno.ELOOP:
                raise SymlinkViolationError(
                    f"Symlink disallowed at GPU lock file: {lock_path}"
                ) from exc
            if exc.errno == errno.ENXIO:
                raise PathContainmentError(
                    f"Non-regular file disallowed at GPU lock file: {lock_path}"
                ) from exc
            raise
        try:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode):
                raise PathContainmentError(
                    f"Non-regular file disallowed at GPU lock file: {lock_path}"
                )
            os.fchmod(fd, 0o600)
            return fd, lock_path
        except BaseException:
            os.close(fd)
            raise

    def _is_gpu_slot_free(self, dev: GpuDeviceInfo, lock_dir_fd: int) -> bool:
        """Non-destructively probe whether `dev` is currently unlocked without holding a lock."""
        proc_key = self._process_slot_key(dev.index)
        with self._lock:
            if dev.index in self._held_gpu_indices:
                return False
            with _PROCESS_SLOT_LOCK:
                if proc_key in _PROCESS_HELD_SLOTS:
                    return False

        fd, _ = self._open_gpu_lock_file(lock_dir_fd, dev.index)
        acquired = False
        try:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                acquired = True
            except OSError as exc:
                if exc.errno in {errno.EACCES, errno.EAGAIN, errno.EWOULDBLOCK}:
                    return False
                raise
            return True
        finally:
            if acquired:
                with contextlib.suppress(OSError):
                    fcntl.flock(fd, fcntl.LOCK_UN)
            os.close(fd)

    def _try_acquire_gpu_slot(
        self,
        dev: GpuDeviceInfo,
        lock_dir_fd: int,
        *,
        lease_id: str,
    ) -> _HeldGpuSlot | None:
        """Attempt non-blocking exclusive reservation of one GPU slot (in-process + `flock`)."""
        proc_key = self._process_slot_key(dev.index)
        with self._lock:
            if dev.index in self._held_gpu_indices:
                return None
            with _PROCESS_SLOT_LOCK:
                if proc_key in _PROCESS_HELD_SLOTS:
                    return None
                _PROCESS_HELD_SLOTS.add(proc_key)
            self._held_gpu_indices.add(dev.index)

        fd: int | None = None
        locked = False
        try:
            fd, lock_path = self._open_gpu_lock_file(lock_dir_fd, dev.index)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                locked = True
            except OSError as exc:
                if exc.errno in {errno.EACCES, errno.EAGAIN, errno.EWOULDBLOCK}:
                    return None
                raise

            # Record diagnostic lock owner metadata without ever unlinking the lock inode.
            meta_bytes = (
                json.dumps(
                    {
                        "pid": os.getpid(),
                        "lease_id": lease_id,
                        "gpu_index": dev.index,
                        "gpu_shape": dev.gpu_shape,
                        "acquired_at": datetime.now(UTC).isoformat(),
                    },
                    sort_keys=True,
                )
                + "\n"
            ).encode("utf-8")
            with contextlib.suppress(OSError):
                os.ftruncate(fd, 0)
                os.lseek(fd, 0, os.SEEK_SET)
                os.write(fd, meta_bytes)

            slot = _HeldGpuSlot(
                device=dev,
                fd=fd,
                lock_path=lock_path,
                process_key=proc_key,
                lease_id=lease_id,
            )
            with self._lock:
                self._held_slots[dev.index] = slot
            fd = None
            return slot
        finally:
            if fd is not None:
                if locked:
                    with contextlib.suppress(OSError):
                        fcntl.flock(fd, fcntl.LOCK_UN)
                os.close(fd)
            if fd is not None or not locked:
                with self._lock:
                    self._held_slots.pop(dev.index, None)
                    self._held_gpu_indices.discard(dev.index)
                    with _PROCESS_SLOT_LOCK:
                        _PROCESS_HELD_SLOTS.discard(proc_key)

    def _release_gpu_slots(self, slots: Sequence[_HeldGpuSlot]) -> None:
        """Unlock, close, and unregister all GPU slots in `slots` immediately."""
        for slot in slots:
            with self._lock:
                if self._held_slots.get(slot.device.index) is slot:
                    self._held_slots.pop(slot.device.index, None)
                self._held_gpu_indices.discard(slot.device.index)
            _release_slot_fd(slot)

    @staticmethod
    def _format_resolved_gpu_shape(
        spec_gpu: str | None,
        req_shape: str | None,
        req_count: int,
        acquired_devices: Sequence[GpuDeviceInfo],
    ) -> str:
        if req_count == 1:
            return acquired_devices[0].gpu_shape
        norm_spec = normalize_gpu_shape(spec_gpu)
        if (
            norm_spec is not None
            and req_shape is not None
            and norm_spec in {f"{req_count}X{req_shape}", f"{req_shape}:{req_count}"}
        ):
            return norm_spec
        base_shape = req_shape or acquired_devices[0].gpu_shape
        return f"{req_count}X{base_shape}"

    # ------------------------------------------------------------------
    # ComputeConnector protocol verbs
    # ------------------------------------------------------------------

    def probe(self, spec: ResourceSpec) -> CapacityQuote:
        """Check sandbox and free local GPU slot availability without holding any locks."""
        if spec.backend not in {"local_gpu", ""}:
            return CapacityQuote(
                backend="local_gpu",
                available=False,
                gpu_shape=spec.gpu,
                reason=f"LocalMultiGpuConnector handles backend 'local_gpu', got {spec.backend!r}",
                metadata={"retryable": False},
            )
        if not self._sandbox.is_available():
            return CapacityQuote(
                backend="local_gpu",
                available=False,
                gpu_shape=spec.gpu,
                reason=f"Sandbox backend {self._sandbox.name!r} is unavailable",
                metadata={"retryable": False},
            )
        try:
            req_shape, req_count = parse_gpu_request(spec.gpu)
        except InvalidSkuError as exc:
            return CapacityQuote(
                backend="local_gpu",
                available=False,
                gpu_shape=spec.gpu,
                reason=str(exc),
                metadata={"retryable": False},
            )

        devices = self.discover_gpus()
        if not devices:
            return CapacityQuote(
                backend="local_gpu",
                available=False,
                gpu_shape=spec.gpu,
                reason="No local GPUs discovered on this host",
                metadata={"retryable": False, "discovered_gpu_count": 0},
            )

        matching = (
            list(devices)
            if req_shape is None
            else [dev for dev in devices if dev.gpu_shape == req_shape]
        )
        if not matching:
            discovered = ", ".join(sorted({d.gpu_shape for d in devices}))
            return CapacityQuote(
                backend="local_gpu",
                available=False,
                gpu_shape=spec.gpu,
                reason=(
                    f"Unsupported GPU shape {req_shape!r} on local host "
                    f"(discovered: {discovered})"
                ),
                metadata={
                    "retryable": False,
                    "discovered_shapes": sorted({d.gpu_shape for d in devices}),
                    "requested_count": req_count,
                },
            )
        if len(matching) < req_count:
            return CapacityQuote(
                backend="local_gpu",
                available=False,
                gpu_shape=spec.gpu,
                reason=(
                    f"Requested {req_count}x {req_shape or 'GPU'} exceeds total host count "
                    f"({len(matching)})"
                ),
                metadata={
                    "retryable": False,
                    "total_matching": len(matching),
                    "requested_count": req_count,
                },
            )

        lock_dir_fd = self._open_lock_dir_fd()
        try:
            free_devices = [
                dev
                for dev in sorted(matching, key=lambda d: d.index)
                if self._is_gpu_slot_free(dev, lock_dir_fd)
            ]
        finally:
            os.close(lock_dir_fd)

        if len(free_devices) < req_count:
            return CapacityQuote(
                backend="local_gpu",
                available=False,
                gpu_shape=spec.gpu,
                estimated_burn_rate_per_hr=0.0,
                available_budget=None,
                budget_unit="ccu",
                reason=(
                    f"Only {len(free_devices)}/{req_count} matching local "
                    f"{req_shape or 'GPU'} slot(s) currently free (busy)"
                ),
                metadata={
                    "retryable": True,
                    "free_gpu_indices": [d.index for d in free_devices],
                    "total_matching": len(matching),
                    "requested_count": req_count,
                },
            )

        selected = free_devices[:req_count]
        quote_shape = self._format_resolved_gpu_shape(spec.gpu, req_shape, req_count, selected)
        return CapacityQuote(
            backend="local_gpu",
            available=True,
            gpu_shape=quote_shape,
            estimated_burn_rate_per_hr=0.0,
            available_budget=None,
            budget_unit="ccu",
            metadata={
                "free_gpu_indices": [d.index for d in free_devices],
                "total_matching": len(matching),
                "requested_count": req_count,
                "sandbox": self._sandbox.name,
            },
        )

    def provision(
        self,
        spec: ResourceSpec,
        *,
        lease_id: str,
        hard_ttl_s: int = 43200,
        idle_reap_s: int = 900,
    ) -> WorkerHandle:
        """Atomically reserve GPU slot(s) (`flock` + in-process) and create `0o700` work_dir."""
        if self.is_stop_requested:
            raise ConnectorCancelledError(
                "Cannot provision local_gpu worker after connector stop was requested"
            )
        if spec.backend not in {"local_gpu", ""}:
            raise ConnectorPolicyError(
                f"LocalMultiGpuConnector handles backend 'local_gpu', got {spec.backend!r}"
            )
        if not self._sandbox.is_available():
            raise SandboxUnavailableError(
                f"Sandbox backend {self._sandbox.name!r} is unavailable for local_gpu execution"
            )

        safe_lease_id = _validate_safe_id(lease_id, label="lease_id")
        with self._lock:
            if safe_lease_id in self._leases:
                raise ConnectorError(
                    f"Duplicate active local_gpu lease_id: {safe_lease_id!r}",
                    retryable=False,
                )

        req_shape, req_count = parse_gpu_request(spec.gpu)
        devices = self.discover_gpus()
        if not devices:
            raise CapacityUnavailableError(
                "No local GPUs discovered on this host",
                retryable=False,
            )

        matching = (
            list(devices)
            if req_shape is None
            else [dev for dev in devices if dev.gpu_shape == req_shape]
        )
        if not matching:
            discovered = ", ".join(sorted({d.gpu_shape for d in devices}))
            raise InvalidSkuError(
                f"Unsupported GPU shape {req_shape!r} on local host (discovered: {discovered})"
            )
        if len(matching) < req_count:
            raise CapacityUnavailableError(
                f"Requested {req_count}x {req_shape or 'GPU'} exceeds host total "
                f"({len(matching)})",
                retryable=False,
            )

        acquired: list[_HeldGpuSlot] = []
        lock_dir_fd = self._open_lock_dir_fd()
        try:
            for dev in sorted(matching, key=lambda d: d.index):
                if len(acquired) >= req_count:
                    break
                slot = self._try_acquire_gpu_slot(dev, lock_dir_fd, lease_id=safe_lease_id)
                if slot is not None:
                    acquired.append(slot)

            if len(acquired) < req_count:
                self._release_gpu_slots(acquired)
                acquired.clear()
                raise CapacityUnavailableError(
                    f"Local GPU capacity busy: need {req_count}x {req_shape or 'GPU'}, "
                    f"fewer free (host total: {len(matching)})",
                    retryable=True,
                )

            # Create isolated 0o700 lease workspace via O_NOFOLLOW.
            worker_rel = Path("workers") / safe_lease_id / "workspace"
            work_dir = self._state_root / worker_rel
            work_fd = self._open_private_subdir_nofollow(worker_rel, mode=0o700)
            os.close(work_fd)

            acquired_devices = [slot.device for slot in acquired]
            gpu_indices = [dev.index for dev in acquired_devices]
            cuda_visible = ",".join(str(idx) for idx in gpu_indices)
            resolved_shape = self._format_resolved_gpu_shape(
                spec.gpu, req_shape, req_count, acquired_devices
            )

            handle = WorkerHandle(
                lease_id=safe_lease_id,
                backend="local_gpu",
                worker_ref=f"local_gpu:{safe_lease_id}:gpus={cuda_visible}",
                gpu_shape=resolved_shape,
                work_dir=str(work_dir),
                burn_rate_per_hr=0.0,
                metadata={
                    "gpu_indices": gpu_indices,
                    "cuda_visible_devices": cuda_visible,
                    "gpu_count": len(acquired_devices),
                    "gpu_shapes": [dev.gpu_shape for dev in acquired_devices],
                    "gpu_names": [dev.name for dev in acquired_devices],
                    "gpu_vram_mib": [dev.vram_mib for dev in acquired_devices],
                    "gpu_uuids": [dev.uuid for dev in acquired_devices if dev.uuid is not None],
                    "sandbox": self._sandbox.name,
                    "hard_ttl_s": hard_ttl_s,
                    "idle_reap_s": idle_reap_s,
                },
            )
            with self._lock:
                if self.is_stop_requested:
                    raise ConnectorCancelledError(
                        "Connector stop requested during local_gpu provision"
                    )
                if safe_lease_id in self._leases:
                    raise ConnectorError(
                        f"Duplicate active local_gpu lease_id: {safe_lease_id!r}",
                        retryable=False,
                    )
                self._leases[safe_lease_id] = handle
                self._lease_slots[safe_lease_id] = list(acquired)
                self._lease_jobs.setdefault(safe_lease_id, [])
                self._lease_eval_dirs.setdefault(safe_lease_id, set())
            return handle
        except BaseException:
            if acquired:
                self._release_gpu_slots(acquired)
            raise
        finally:
            os.close(lock_dir_fd)

    def _require_lease(self, lease_id: str) -> WorkerHandle:
        with self._lock:
            handle = self._leases.get(lease_id)
        if handle is None:
            raise ConnectorError(
                f"Unknown or terminated local_gpu lease: {lease_id}",
                retryable=False,
            )
        return handle

    def _resolve_lease_subpath(
        self,
        handle: WorkerHandle,
        remote_path: str,
    ) -> tuple[Path, Path]:
        """Resolve `remote_path` within `handle.work_dir` or one of its registered eval dirs.

        Returns `(resolved_target_path, containment_anchor_root)`.
        """
        if not remote_path or "\x00" in remote_path:
            raise PathContainmentError(f"Invalid worker path: {remote_path!r}")
        raw_parts = Path(remote_path).parts
        if ".." in raw_parts:
            raise PathContainmentError(f"Path traversal '..' disallowed: {remote_path!r}")

        work_root = Path(handle.work_dir).expanduser().resolve()
        if os.path.islink(handle.work_dir) or os.path.islink(work_root):
            raise SymlinkViolationError(f"Symlink disallowed at work_dir: {handle.work_dir}")

        if remote_path == "/workspace":
            return work_root, work_root
        if remote_path.startswith("/workspace/"):
            rel = Path(remote_path.removeprefix("/workspace/"))
            candidate = work_root / rel
            _validate_no_symlink_components(candidate, anchor_root=work_root)
            return assert_contained_within(candidate, work_root), work_root

        cand_path = Path(remote_path)
        if not cand_path.is_absolute():
            candidate = work_root / cand_path
            _validate_no_symlink_components(candidate, anchor_root=work_root)
            return assert_contained_within(candidate, work_root), work_root

        abs_cand = Path(os.path.abspath(str(cand_path)))
        if abs_cand.is_relative_to(work_root):
            _validate_no_symlink_components(abs_cand, anchor_root=work_root)
            return assert_contained_within(abs_cand, work_root), work_root

        with self._lock:
            eval_dirs = list(self._lease_eval_dirs.get(handle.lease_id, ()))
        for eval_root in eval_dirs:
            resolved_eval = eval_root.resolve()
            if abs_cand.is_relative_to(resolved_eval):
                _validate_no_symlink_components(abs_cand, anchor_root=resolved_eval)
                return assert_contained_within(abs_cand, resolved_eval), resolved_eval

        raise PathContainmentError(
            f"Path {remote_path!r} escapes lease workspace {work_root}"
        )

    def stage_in(
        self,
        handle: WorkerHandle,
        local_src: Path,
        remote_dst: str,
        *,
        cache_sha256: str | None = None,
        exclude_dirs: frozenset[str] = frozenset(),
    ) -> StageManifest:
        """Stage a local file or directory into the lease workspace (`O_NOFOLLOW`, symlink-free)."""
        if self.is_stop_requested:
            raise ConnectorCancelledError("Skipping local_gpu stage_in: stop requested")
        self._require_lease(handle.lease_id)
        if not os.path.lexists(local_src):
            raise FileNotFoundError(local_src)
        assert_no_symlinks(local_src, exclude_dirs=exclude_dirs)

        target_path, containment_root = self._resolve_lease_subpath(handle, remote_dst)
        if os.path.islink(target_path):
            raise SymlinkViolationError(f"Destination path cannot be a symlink: {target_path}")

        # When replacing the workspace root itself (`target_path == containment_root`), anchor the
        # parent directory swap at `self._state_root` (still strictly inside `state_root`).
        swap_anchor = (
            self._state_root if target_path == containment_root else containment_root
        )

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
            staging_root_fd = self._open_private_subdir_nofollow(Path("staging"), mode=0o700)
            os.close(staging_root_fd)
            staging = self._state_root / "staging" / f"in_{uuid.uuid4().hex[:12]}"
            try:
                total_bytes, file_count = copy_tree_nofollow(
                    local_src,
                    staging,
                    exclude_dirs=exclude_dirs,
                    anchor_root=self._state_root,
                )
                atomic_replace_dir_nofollow(staging, target_path, anchor_root=swap_anchor)
            finally:
                if os.path.lexists(staging):
                    _rmtree_nofollow(staging, anchor_root=self._state_root)
        elif local_src.is_file():
            if os.path.lexists(target_path) and target_path.is_dir():
                dest_file = target_path / local_src.name
                file_anchor = containment_root
            elif remote_dst.endswith("/"):
                dir_fd = open_dir_nofollow(
                    target_path, create=True, mode=0o700, anchor_root=swap_anchor
                )
                os.close(dir_fd)
                dest_file = target_path / local_src.name
                file_anchor = containment_root
            else:
                dest_file = target_path
                file_anchor = swap_anchor
            total_bytes, src_sha = _copy_single_file_atomic_nofollow(
                local_src, dest_file, anchor_root=file_anchor
            )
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
        """Launch `job` inside `SandboxBackend` pinned strictly to the lease's GPU indices."""
        if self.is_stop_requested:
            raise ConnectorCancelledError("Cannot submit local_gpu job after stop was requested")
        active_handle = self._require_lease(handle.lease_id)
        safe_job_id = _validate_safe_id(job.job_id, label="job_id")

        with self._lock:
            slots = list(self._lease_slots.get(active_handle.lease_id, ()))
            eval_dirs = list(self._lease_eval_dirs.get(active_handle.lease_id, ()))
        if not slots:
            raise ConnectorError(
                f"Lease {active_handle.lease_id!r} holds no active GPU slots",
                retryable=False,
            )

        gpu_indices = tuple(slot.device.index for slot in slots)
        cuda_visible = ",".join(str(idx) for idx in gpu_indices)

        work_root = Path(active_handle.work_dir).expanduser().resolve()
        if os.path.islink(active_handle.work_dir) or os.path.islink(work_root):
            raise SymlinkViolationError(
                f"Symlink disallowed at work_dir: {active_handle.work_dir}"
            )

        norm_cwd = normalize_container_path(job.cwd)
        active_eval_dir: Path | None = None
        for eval_dir in eval_dirs:
            resolved_eval = eval_dir.resolve()
            eval_str = str(resolved_eval)
            if norm_cwd == eval_str or norm_cwd.startswith(eval_str + "/"):
                active_eval_dir = resolved_eval
                break

        mounts = list(job.mounts)
        mount_targets = {normalize_container_path(m.container_path) for m in mounts}

        # Validate cwd stays inside /workspace, work_root, an active lease eval dir, or an
        # explicit caller mount.
        work_str = str(work_root)
        cwd_in_workspace = norm_cwd == "/workspace" or norm_cwd.startswith("/workspace/")
        cwd_in_work_root = norm_cwd == work_str or norm_cwd.startswith(work_str + "/")
        cwd_in_explicit_mount = any(
            norm_cwd == mt or norm_cwd.startswith(mt + "/") for mt in mount_targets
        )
        if not (
            cwd_in_workspace
            or cwd_in_work_root
            or active_eval_dir is not None
            or cwd_in_explicit_mount
        ):
            raise PathContainmentError(
                f"Job cwd {job.cwd!r} escapes lease workspace {work_root}"
            )

        # Mount lease workspace at both `/workspace` and its own path so direct specs and
        # LabDaemon/BlindedGrader remote-style paths both resolve cleanly inside the sandbox.
        work_ro = active_eval_dir is not None
        if "/workspace" not in mount_targets:
            mounts.append(
                MountSpec(
                    host_path=work_root,
                    container_path="/workspace",
                    read_only=work_ro,
                )
            )
            mount_targets.add("/workspace")
        if work_str != "/workspace" and work_str not in mount_targets:
            mounts.append(
                MountSpec(
                    host_path=work_root,
                    container_path=work_str,
                    read_only=work_ro,
                )
            )
            mount_targets.add(work_str)

        if active_eval_dir is not None:
            eval_mount_str = str(active_eval_dir)
            if eval_mount_str not in mount_targets:
                mounts.append(
                    MountSpec(
                        host_path=active_eval_dir,
                        container_path=eval_mount_str,
                        read_only=False,
                    )
                )
                mount_targets.add(eval_mount_str)

        # Bind ONLY the lease's reserved `/dev/nvidia<idx>` + shared control nodes if present.
        mounts.extend(_collect_nvidia_device_mounts(gpu_indices, existing_targets=mount_targets))

        sanitized_env = _sanitize_job_env(job.env, cuda_visible_devices=cuda_visible)
        effective_network_none = True if active_eval_dir is not None else job.network_none
        effective_egress = (
            None
            if active_eval_dir is not None
            else (
                job.egress_sock
                if job.egress_sock is not None
                else (None if effective_network_none else self._egress_sock)
            )
        )
        effective_scratch: Path | None
        if job.scratch_dir is not None:
            effective_scratch = job.scratch_dir
        elif self._sandbox.name == "apptainer":
            effective_scratch = self._allocate_apptainer_scratch_dir(
                active_handle.lease_id, safe_job_id
            )
        else:
            effective_scratch = self._scratch_dir

        spec = SandboxSpec(
            cmd=list(job.cmd),
            cwd=norm_cwd,
            mounts=mounts,
            env=sanitized_env,
            network_none=effective_network_none,
            egress_sock=effective_egress,
            scratch_dir=effective_scratch,
            limits=job.limits if job.limits is not None else self._limits,
            enable_nv=True,
        )

        job_rel = Path("jobs") / safe_job_id
        job_dir_fd = self._open_private_subdir_nofollow(job_rel, mode=0o700)
        log_path = self._state_root / job_rel / "job.log"
        started_at = datetime.now(UTC)
        try:
            try:
                log_fd = os.open(
                    "job.log",
                    os.O_WRONLY | os.O_CREAT | os.O_APPEND | os.O_NOFOLLOW,
                    0o600,
                    dir_fd=job_dir_fd,
                )
            except OSError as exc:
                if exc.errno == errno.ELOOP:
                    raise SymlinkViolationError(
                        f"Symlink disallowed at job log: {log_path}"
                    ) from exc
                raise
            try:
                os.fchmod(log_fd, 0o600)
                proc = self._sandbox.popen(
                    spec,
                    stdin=subprocess.DEVNULL,
                    stdout=log_fd,
                    stderr=subprocess.STDOUT,
                )
            finally:
                os.close(log_fd)
        finally:
            os.close(job_dir_fd)

        try:
            self._registry.register(proc)
        except BaseException:
            self._registry.kill_proc(proc, grace_s=0.5)
            raise

        ref = JobRef(
            job_id=safe_job_id,
            lease_id=active_handle.lease_id,
            backend="local_gpu",
            worker_ref=active_handle.worker_ref,
            work_dir=active_handle.work_dir,
            log_path=str(log_path),
            metadata={
                "gpu_indices": list(gpu_indices),
                "cuda_visible_devices": cuda_visible,
            },
        )
        record = _LocalGpuJobRecord(
            ref=ref,
            proc=proc,
            log_path=log_path,
            started_at=started_at,
            gpu_indices=gpu_indices,
            cuda_visible_devices=cuda_visible,
        )
        with self._lock:
            self._jobs[safe_job_id] = record
            self._lease_jobs.setdefault(active_handle.lease_id, []).append(safe_job_id)
        return ref

    def poll(self, ref: JobRef) -> JobStatus:
        """Return live or terminal execution status for a submitted `local_gpu` job."""
        with self._lock:
            record = self._jobs.get(ref.job_id)
        if record is None:
            raise KeyError(f"Unknown local_gpu job_id: {ref.job_id}")

        rc = record.proc.poll()
        meta = {
            "gpu_indices": list(record.gpu_indices),
            "cuda_visible_devices": record.cuda_visible_devices,
        }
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
                metadata=meta,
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
            metadata=meta,
        )

    def tail_logs(
        self,
        ref: JobRef,
        *,
        offset: int = 0,
        max_bytes: int = 65536,
    ) -> tuple[bytes, int]:
        """Read incremental bytes from the job log starting at `offset` (`O_NOFOLLOW`)."""
        if offset < 0:
            raise ValueError(f"offset must be >= 0, got {offset}")
        if max_bytes < 0:
            raise ValueError(f"max_bytes must be >= 0, got {max_bytes}")
        with self._lock:
            record = self._jobs.get(ref.job_id)
        if record is None:
            raise KeyError(f"Unknown local_gpu job_id: {ref.job_id}")
        if not os.path.lexists(record.log_path):
            return b"", offset
        fd, _ = _open_regular_file_nofollow(record.log_path)
        try:
            os.lseek(fd, offset, os.SEEK_SET)
            data = os.read(fd, max_bytes)
            return data, offset + len(data)
        finally:
            os.close(fd)

    def stage_out(
        self,
        handle: WorkerHandle,
        remote_src: str,
        local_dst: Path,
        *,
        anchor_root: Path | None = None,
    ) -> VerifiedManifest:
        """Copy and SHA-256 verify artifacts out of the lease workspace (`O_NOFOLLOW`)."""
        return self._stage_out_impl(handle, remote_src, local_dst, anchor_root=anchor_root)

    def _stage_out_impl(
        self,
        handle: WorkerHandle,
        remote_src: str,
        local_dst: Path,
        *,
        anchor_root: Path | None = None,
        exclude_dirs: frozenset[str] = frozenset(),
    ) -> VerifiedManifest:
        if self.is_stop_requested:
            raise ConnectorCancelledError("Skipping local_gpu stage_out: stop requested")
        self._require_lease(handle.lease_id)

        src_path, _ = self._resolve_lease_subpath(handle, remote_src)
        if not os.path.lexists(src_path):
            raise FileNotFoundError(src_path)
        assert_no_symlinks(src_path, exclude_dirs=exclude_dirs)

        expanded_dst = local_dst.expanduser()
        if ".." in expanded_dst.parts:
            raise PathContainmentError(f"Path traversal '..' disallowed: {local_dst}")
        if anchor_root is not None and not expanded_dst.is_absolute():
            abs_dst = Path(
                os.path.abspath(str(anchor_root.expanduser().resolve() / expanded_dst))
            )
        else:
            abs_dst = Path(os.path.abspath(str(expanded_dst)))
        if os.path.islink(local_dst) or os.path.islink(abs_dst):
            raise SymlinkViolationError(f"Destination path cannot be a symlink: {local_dst}")
        if anchor_root is not None:
            resolved_anchor = anchor_root.expanduser().resolve()
            if not abs_dst.is_relative_to(resolved_anchor):
                raise PathContainmentError(
                    f"Destination {local_dst} escapes anchor_root {resolved_anchor}"
                )
            _validate_no_symlink_components(abs_dst, anchor_root=resolved_anchor)

        if src_path.is_dir():
            expected_sha = hash_directory_tree(src_path, exclude_dirs=exclude_dirs)
            staging_root_fd = self._open_private_subdir_nofollow(Path("staging"), mode=0o700)
            os.close(staging_root_fd)
            staging = self._state_root / "staging" / f"out_{uuid.uuid4().hex[:12]}"
            try:
                total_bytes, file_count = copy_tree_nofollow(
                    src_path,
                    staging,
                    exclude_dirs=exclude_dirs,
                    anchor_root=self._state_root,
                )
                actual_sha = hash_directory_tree(staging)
                if actual_sha != expected_sha:
                    raise ConnectorError(
                        "local_gpu stage_out directory SHA-256 verification failed"
                    )
                atomic_replace_dir_nofollow(staging, abs_dst, anchor_root=anchor_root)
            finally:
                if os.path.lexists(staging):
                    _rmtree_nofollow(staging, anchor_root=self._state_root)
            return VerifiedManifest(
                remote_path=str(src_path),
                local_path=abs_dst,
                sha256=expected_sha,
                total_bytes=total_bytes,
                file_count=file_count,
                chunk_count=1,
                verified=True,
            )

        if src_path.is_file():
            is_existing_dir = False
            if os.path.lexists(abs_dst) and abs_dst.is_dir():
                dir_fd = open_dir_nofollow(abs_dst, create=False, anchor_root=anchor_root)
                os.close(dir_fd)
                is_existing_dir = True
            target_file = abs_dst / src_path.name if is_existing_dir else abs_dst
            _, expected_sha, _ = _sha256_regular_file(src_path)
            total_bytes, actual_sha = _copy_single_file_atomic_nofollow(
                src_path, target_file, anchor_root=anchor_root
            )
            if actual_sha != expected_sha:
                raise ConnectorError("local_gpu stage_out file SHA-256 verification failed")
            return VerifiedManifest(
                remote_path=str(src_path),
                local_path=target_file,
                sha256=actual_sha,
                total_bytes=total_bytes,
                file_count=1,
                chunk_count=1,
                verified=True,
            )

        raise PathContainmentError(f"Unsupported non-regular source path: {src_path}")

    def heartbeat(self, handle: WorkerHandle) -> HeartbeatStatus:
        """Report lease liveness, workspace presence, and reserved GPU telemetry."""
        with self._lock:
            active_handle = self._leases.get(handle.lease_id)
            slots = list(self._lease_slots.get(handle.lease_id, ()))
        work_ok = (
            active_handle is not None
            and os.path.isdir(active_handle.work_dir)
            and not os.path.islink(active_handle.work_dir)
        )
        alive = active_handle is not None and bool(slots) and work_ok
        if not alive:
            return HeartbeatStatus(
                lease_id=handle.lease_id,
                alive=False,
                preempted=False,
                gpu_shape=handle.gpu_shape,
                burn_rate_per_hr=0.0,
                message="local_gpu lease not active",
            )

        assert active_handle is not None
        gpu_indices = [slot.device.index for slot in slots]
        cuda_visible = ",".join(str(idx) for idx in gpu_indices)
        vram_total_mb = float(sum(slot.device.vram_mib for slot in slots))
        vram_used_mb: float | None = None
        gpu_util_pct: float | None = None

        # Only query live nvidia-smi when using real hardware discovery (no override/mock).
        if (
            self._explicit_devices is None
            and not os.environ.get(WEAVE_LOCAL_GPUS_ENV, "").strip()
        ):
            telemetry = _query_nvidia_smi_telemetry(gpu_indices)
            if telemetry is not None:
                vram_used_mb = telemetry["vram_used_mb"]
                vram_total_mb = telemetry["vram_total_mb"]
                gpu_util_pct = telemetry["gpu_util_pct"]

        return HeartbeatStatus(
            lease_id=handle.lease_id,
            alive=True,
            preempted=False,
            gpu_shape=active_handle.gpu_shape,
            vram_used_mb=vram_used_mb,
            vram_total_mb=vram_total_mb if vram_total_mb > 0.0 else None,
            gpu_util_pct=gpu_util_pct,
            burn_rate_per_hr=0.0,
            message=f"local_gpu worker ready (CUDA_VISIBLE_DEVICES={cuda_visible})",
            metadata={
                "gpu_indices": gpu_indices,
                "cuda_visible_devices": cuda_visible,
            },
        )

    def terminate(self, handle: WorkerHandle) -> None:
        """Kill running jobs on `handle`, clean eval dirs, and immediately release GPU locks."""
        with self._lock:
            workers = self._mirror_workers.pop(handle.lease_id, [])
        for worker in workers:
            worker.stop(timeout_s=2.0)

        with self._lock:
            self._leases.pop(handle.lease_id, None)
            slots = self._lease_slots.pop(handle.lease_id, [])
            eval_dirs = list(self._lease_eval_dirs.pop(handle.lease_id, set()))
            job_ids = self._lease_jobs.pop(handle.lease_id, [])
            procs: list[subprocess.Popen[bytes]] = []
            for jid in job_ids:
                rec = self._jobs.get(jid)
                if rec is not None and rec.proc.poll() is None:
                    rec.cancelled = True
                    procs.append(rec.proc)
            for key in [k for k in self._staged_cache if k[0] == handle.lease_id]:
                self._staged_cache.pop(key, None)

        # Always terminate running GPU processes BEFORE unlocking the GPU slots so
        # waiting branches/islands never collide with exiting VRAM allocations.
        try:
            for proc in procs:
                self._registry.kill_proc(proc, grace_s=2.0)
            for eval_dir in eval_dirs:
                with contextlib.suppress(Exception):
                    _rmtree_nofollow(eval_dir, anchor_root=self._state_root)
        finally:
            if slots:
                self._release_gpu_slots(slots)

    def list_leases(self) -> list[WorkerHandle]:
        """Return all active local multi-GPU worker handles."""
        with self._lock:
            return list(self._leases.values())

    # ------------------------------------------------------------------
    # Optional ComputeConnector hooks (stop, remote eval, mirroring)
    # ------------------------------------------------------------------

    def request_stop(self, *, grace_s: float = 3.0) -> int:
        """Abort all running sandbox process groups and release all held GPU locks."""
        with self._lock:
            mirror_lists = list(self._mirror_workers.values())
            self._mirror_workers.clear()
            for rec in self._jobs.values():
                if rec.proc.poll() is None:
                    rec.cancelled = True

        for workers in mirror_lists:
            for worker in workers:
                worker.stop(timeout_s=1.0)

        killed = self._registry.request_stop(grace_s=grace_s)

        with self._lock:
            self._leases.clear()
            self._lease_jobs.clear()
            self._staged_cache.clear()
            all_slots: list[_HeldGpuSlot] = []
            for lease_slots in self._lease_slots.values():
                all_slots.extend(lease_slots)
            self._lease_slots.clear()
            all_eval_dirs: list[Path] = []
            for eval_set in self._lease_eval_dirs.values():
                all_eval_dirs.extend(eval_set)
            self._lease_eval_dirs.clear()

        for eval_dir in all_eval_dirs:
            with contextlib.suppress(Exception):
                _rmtree_nofollow(eval_dir, anchor_root=self._state_root)
        if all_slots:
            self._release_gpu_slots(all_slots)
        return killed

    def clean_remote_pgids(
        self,
        handle: WorkerHandle,
        *,
        allow_during_stop: bool = False,
    ) -> int:
        """Terminate any lingering sandbox process groups belonging to `handle`."""
        if not allow_during_stop and self.is_stop_requested:
            raise ConnectorCancelledError("local_gpu connector stop requested")
        with self._lock:
            job_ids = list(self._lease_jobs.get(handle.lease_id, ()))
            procs: list[subprocess.Popen[bytes]] = []
            for jid in job_ids:
                rec = self._jobs.get(jid)
                if rec is not None and rec.proc.poll() is None:
                    rec.cancelled = True
                    procs.append(rec.proc)

        killed = 0
        for proc in procs:
            if self._registry.kill_proc(proc, grace_s=2.0):
                killed += 1
        return killed

    def prepare_isolated_eval_dir(self, handle: WorkerHandle, eval_id: int | str) -> str:
        """Create an isolated `0o700` eval directory strictly outside `handle.work_dir`."""
        if self.is_stop_requested:
            raise ConnectorCancelledError("local_gpu connector stop requested")
        active_handle = self._require_lease(handle.lease_id)
        safe_eval_tag = _validate_safe_id(str(eval_id), label="eval_id")
        rel_eval = (
            Path("evals")
            / active_handle.lease_id
            / f"eval_{safe_eval_tag}_{uuid.uuid4().hex[:8]}"
        )
        eval_fd = self._open_private_subdir_nofollow(rel_eval, mode=0o700)
        os.close(eval_fd)
        eval_dir = (self._state_root / rel_eval).resolve()

        work_root = Path(active_handle.work_dir).expanduser().resolve()
        if eval_dir.is_relative_to(work_root) or work_root.is_relative_to(eval_dir):
            _rmtree_nofollow(eval_dir, anchor_root=self._state_root)
            raise PathContainmentError(
                f"Isolated eval directory {eval_dir} overlaps work_dir {work_root}"
            )

        with self._lock:
            self._lease_eval_dirs.setdefault(active_handle.lease_id, set()).add(eval_dir)
        return str(eval_dir)

    def remove_remote_dir(self, handle: WorkerHandle, remote_dir: str) -> None:
        """Safely remove an isolated eval dir or strict workspace subdir without symlink follow."""
        if not remote_dir or "\x00" in remote_dir:
            raise PathContainmentError(f"Invalid remote_dir: {remote_dir!r}")
        if ".." in Path(remote_dir).parts:
            raise PathContainmentError(f"Path traversal '..' disallowed: {remote_dir!r}")

        work_root = Path(handle.work_dir).expanduser().resolve()
        evals_lease_root = (self._state_root / "evals" / handle.lease_id).resolve()

        cand = Path(remote_dir)
        if not cand.is_absolute():
            raise PathContainmentError(f"remote_dir must be absolute: {remote_dir!r}")
        abs_target = Path(os.path.abspath(str(cand)))
        if os.path.islink(abs_target):
            raise SymlinkViolationError(f"Symlink disallowed at remote_dir: {remote_dir}")

        if abs_target == work_root:
            raise ValueError(f"Refusing to remove worker root directory: {remote_dir}")
        if abs_target == self._state_root or abs_target == self.lock_dir:
            raise PathContainmentError(
                f"Refusing to remove protected state directory: {remote_dir}"
            )

        anchor: Path | None = None
        if abs_target.is_relative_to(evals_lease_root) and abs_target != evals_lease_root:
            anchor = evals_lease_root
        elif abs_target.is_relative_to(work_root) and abs_target != work_root:
            anchor = work_root
        else:
            raise PathContainmentError(
                f"Refusing to remove directory outside lease scope: {remote_dir}"
            )

        if os.path.lexists(abs_target):
            _rmtree_nofollow(abs_target, anchor_root=anchor)

        with self._lock:
            eval_set = self._lease_eval_dirs.get(handle.lease_id)
            if eval_set is not None:
                eval_set.discard(abs_target)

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
        """Create a periodic `CheckpointMirrorWorker` for a `local_gpu` worker checkpoint dir."""
        self._require_lease(handle.lease_id)
        eff_interval = float(interval_s or self._checkpoint_sync_interval_s)
        eff_keep = int(keep_last or self._checkpoint_mirror_keep_last)

        def _probe() -> RemoteCheckpointProbe | None:
            ckpt_path, _ = self._resolve_lease_subpath(handle, remote_checkpoint_dir)
            if not os.path.lexists(ckpt_path):
                return None
            return probe_checkpoint_directory(
                ckpt_path,
                ignore_suffixes=DEFAULT_IGNORE_SUFFIXES,
            )

        mirror_excludes = frozenset(f"*{sfx}" for sfx in DEFAULT_IGNORE_SUFFIXES)

        def _pull(staging_dir: Path) -> VerifiedManifest:
            return self._stage_out_impl(
                handle,
                remote_checkpoint_dir,
                staging_dir,
                exclude_dirs=mirror_excludes,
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


__all__ = [
    "WEAVE_LOCAL_GPUS_ENV",
    "WEAVE_LOCAL_GPU_STATE_ROOT_ENV",
    "GpuDeviceInfo",
    "LocalMultiGpuConnector",
    "discover_local_gpus",
    "normalize_nvidia_gpu_name",
    "parse_gpu_request",
    "parse_local_gpus_env",
]
