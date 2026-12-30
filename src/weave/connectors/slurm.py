"""Native Slurm HPC compute connector with Apptainer isolation and partition/QoS fallback."""

from __future__ import annotations

import contextlib
import errno
import json
import math
import os
import re
import shlex
import shutil
import stat
import subprocess
import threading
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path

from weave.connectors.base import (
    CapacityQuote,
    CapacityUnavailableError,
    ConnectorAuthError,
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
    SyncIntegrityError,
    VerifiedManifest,
    WorkerHandle,
)
from weave.connectors.sync import (
    DEFAULT_IGNORE_SUFFIXES,
    CheckpointMirrorWorker,
    RemoteCheckpointProbe,
    _atomic_replace_dir,
    _copy_tree_safe,
    _sha256_regular_file,
    probe_checkpoint_directory,
)
from weave.paths import (
    PathContainmentError,
    SymlinkViolationError,
    assert_contained_within,
    assert_no_symlinks,
    atomic_replace_file_nofollow,
    atomic_write_text,
    default_weave_home,
    hash_directory_tree,
    open_dir_nofollow,
)
from weave.sandbox.base import (
    normalize_container_path,
    validate_env_entry,
    validate_mounts_forbid_host_tmp,
)
from weave.types import (
    CampaignPolicy,
    CheckpointMirrorRecord,
    GpuSkuInfo,
    ResourceSpec,
    normalize_gpu_shape,
)

DEFAULT_SLURM_TIME_LIMIT = "04:00:00"
DEFAULT_SLURM_CPUS_PER_TASK = 8
DEFAULT_SLURM_MEM = "32G"

_SLURM_TOKEN_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_SLURM_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_SLURM_EVAL_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_SLURM_JOB_NUM_RE = re.compile(r"^[0-9]+$")
_SLURM_TIME_RE = re.compile(
    r"^(?:(?P<days>\d+)-(?P<dh>\d{1,2})(?::(?P<dm>\d{2})(?::(?P<ds>\d{2}))?)?|"
    r"(?P<hms_a>\d+):(?P<hms_b>\d{2})(?::(?P<hms_c>\d{2}))?|"
    r"(?P<mins>\d+))$"
)
_SLURM_MEM_RE = re.compile(r"^[1-9][0-9]*[KMGTPkmgtp]?$")
_SLURM_GRES_RE = re.compile(
    r"^[A-Za-z][A-Za-z0-9_-]{0,31}(?::[A-Za-z0-9][A-Za-z0-9._-]{0,63}){1,2}$"
)
_SLURM_EXTRA_ARG_TOKEN_RE = re.compile(r"^[A-Za-z0-9_./:=,@+-]+$")
_SLURM_SHELL_META_CHARS = frozenset(";|&$`()<>\\\"'*?[]{}!~#\x00\n\r")
_ENV_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_GPU_PREFIX_COUNT_RE = re.compile(r"^([1-9][0-9]*)X([A-Z0-9][A-Z0-9._-]*)$")
_GPU_SUFFIX_COUNT_RE = re.compile(r"^([A-Z0-9][A-Z0-9._-]*):([1-9][0-9]*)$")
_GPU_SINGLE_RE = re.compile(r"^[A-Z0-9][A-Z0-9._-]*$")
_SOCKET_SUFFIX_RE = re.compile(r"\([^)]*\)$")

_FORBIDDEN_SBATCH_LONG_FLAGS: frozenset[str] = frozenset(
    {
        "--wrap",
        "--output",
        "--error",
        "--export",
        "--export-file",
        "--get-user-env",
    }
)
_SBATCH_VALUE_SHORT_FLAGS: frozenset[str] = frozenset(
    "ABbcCDdeFGgIiJLMmNnopqtwx"
)
_STRIPPED_SLURM_JOB_ENV_KEYS: frozenset[str] = frozenset(
    {
        "LD_PRELOAD",
        "LD_AUDIT",
        "LD_DYNAMIC_WEAK",
        "LD_ORIGIN_PATH",
        "LD_PROFILE",
        "LD_USE_LOAD_BIAS",
    }
)
_STRIPPED_SLURM_JOB_ENV_PREFIXES: tuple[str, ...] = (
    "APPTAINER_",
    "APPTAINERENV_",
    "SINGULARITY_",
    "SINGULARITYENV_",
)
_ALLOWED_JOB_WEAVE_ENV_KEYS: frozenset[str] = frozenset(
    {
        "WEAVE_LAB_ID",
        "WEAVE_JOB_ID",
        "WEAVE_BRANCH_ID",
        "WEAVE_TRAIN_DATA_DIR",
        "WEAVE_EVAL_ZONE",
        "WEAVE_RESUME_DIR",
    }
)

_SLURM_AUTH_ERROR_PATTERNS: tuple[str, ...] = (
    "permission denied",
    "authentication failed",
    "munge",
    "invalid credentials",
    "access denied",
    "unauthorized",
)

_SLURM_FALLBACK_ERROR_PATTERNS: tuple[str, ...] = (
    "qosmaxjobsperuserlimit",
    "qosmaxsubmitjobperuserlimit",
    "qosgrptreslimit",
    "qosmaxcpusperuserlimit",
    "qosmaxgresperuser",
    "qosmaxwalldurationperjoblimit",
    "invalid qos",
    "invalid partition",
    "partition is down",
    "partition's node",
    "requested node configuration",
    "requested partition configuration",
    "batch job submission failed",
    "unable to allocate resources",
    "job violates accounting/qos policy",
    "invalid account or account/partition",
    "invalid generic resource",
    "more processors requested than permitted",
    "socket timed out",
    "slurm temporarily unable to accept job",
    "try again",
    "assocmaxjobs",
    "assocgrptres",
    "maxjobs",
    "maxsubmit",
)

_SLURM_PENDING_STATES: frozenset[str] = frozenset(
    {
        "PENDING",
        "CONFIGURING",
        "REQUEUED",
        "REQUEUE_HOLD",
        "REQUEUE_FED",
        "RESV_DEL_HOLD",
        "RESIZING",
        "SUSPENDED",
        "SPECIAL_EXIT",
    }
)
_SLURM_RUNNING_STATES: frozenset[str] = frozenset(
    {"RUNNING", "COMPLETING", "STAGE_OUT", "SIGNALING"}
)
_SLURM_PREEMPTED_STATES: frozenset[str] = frozenset({"PREEMPTED", "NODE_FAIL"})
_SLURM_CANCELLED_STATES: frozenset[str] = frozenset({"CANCELLED", "REVOKED"})
_SLURM_FAILED_STATES: frozenset[str] = frozenset(
    {"FAILED", "TIMEOUT", "OUT_OF_MEMORY", "BOOT_FAIL", "DEADLINE"}
)
_TERMINAL_JOB_STATES: frozenset[JobState] = frozenset(
    {JobState.SUCCEEDED, JobState.FAILED, JobState.PREEMPTED, JobState.CANCELLED}
)
_UNUSABLE_NODE_STATES: frozenset[str] = frozenset(
    {"down", "drain", "drng", "drained", "fail", "failing", "maint", "offline", "unk", "unknown"}
)

_BASE_GPU_VRAM_GB: dict[str, float] = {
    "T4": 16.0,
    "V100": 16.0,
    "V100-32GB": 32.0,
    "A10G": 24.0,
    "L4": 24.0,
    "RTX3090": 24.0,
    "RTX4090": 24.0,
    "A40": 48.0,
    "A6000": 48.0,
    "L40": 48.0,
    "L40S": 48.0,
    "A100": 40.0,
    "A100-40GB": 40.0,
    "A100-80GB": 80.0,
    "H100": 80.0,
    "H200": 141.0,
    "B200": 192.0,
}


def _build_default_slurm_gpu_catalog() -> dict[str, GpuSkuInfo]:
    catalog: dict[str, GpuSkuInfo] = {}
    for shape, vram in _BASE_GPU_VRAM_GB.items():
        catalog[shape] = GpuSkuInfo(
            shape=shape,
            vram_gb=vram,
            default_burn_rate_per_hr=0.0,
            high_burn=False,
            kind="gpu",
        )
    for base_shape in ("A100", "A100-80GB", "L40S", "H100", "H200"):
        base_vram = _BASE_GPU_VRAM_GB[base_shape]
        for mult in (2, 4, 8):
            multi_shape = f"{mult}X{base_shape}"
            catalog[multi_shape] = GpuSkuInfo(
                shape=multi_shape,
                vram_gb=base_vram * mult,
                default_burn_rate_per_hr=0.0,
                high_burn=False,
                kind="gpu",
            )
    return catalog


SLURM_GPU_CATALOG: dict[str, GpuSkuInfo] = _build_default_slurm_gpu_catalog()


def _validate_slurm_token(value: str, *, label: str) -> str:
    if not isinstance(value, str) or not value or _SLURM_TOKEN_RE.fullmatch(value) is None:
        raise ValueError(
            f"Invalid Slurm {label} {value!r}: must match {_SLURM_TOKEN_RE.pattern}"
        )
    return value


def _validate_time_limit(value: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"Invalid Slurm time_limit {value!r}")
    match = _SLURM_TIME_RE.fullmatch(value)
    if match is None:
        raise ValueError(
            f"Invalid Slurm time_limit {value!r}: expected minutes, MM:SS, HH:MM:SS, "
            "or D-HH[:MM[:SS]]"
        )
    if match.group("days") is not None:
        days = int(match.group("days"))
        hours = int(match.group("dh"))
        mins = int(match.group("dm")) if match.group("dm") is not None else 0
        secs = int(match.group("ds")) if match.group("ds") is not None else 0
        if hours > 23 or mins > 59 or secs > 59:
            raise ValueError(f"Invalid Slurm time_limit {value!r}: out-of-range time component")
        total = days * 86400 + hours * 3600 + mins * 60 + secs
    elif match.group("hms_a") is not None:
        part_a = int(match.group("hms_a"))
        part_b = int(match.group("hms_b"))
        part_c_str = match.group("hms_c")
        if part_c_str is not None:
            part_c = int(part_c_str)
            if part_b > 59 or part_c > 59:
                raise ValueError(
                    f"Invalid Slurm time_limit {value!r}: minutes/seconds must be < 60"
                )
            total = part_a * 3600 + part_b * 60 + part_c
        else:
            if part_b > 59:
                raise ValueError(f"Invalid Slurm time_limit {value!r}: seconds must be < 60")
            total = part_a * 60 + part_b
    else:
        total = int(match.group("mins")) * 60
    if total <= 0:
        raise ValueError(f"Slurm time_limit must be > 0, got {value!r}")
    return value


def _validate_mem(value: str) -> str:
    if not isinstance(value, str) or not value or _SLURM_MEM_RE.fullmatch(value) is None:
        raise ValueError(
            f"Invalid Slurm mem {value!r}: expected positive integer with optional K/M/G/T/P"
        )
    return value.upper()


def _validate_gres(value: str) -> str:
    if not isinstance(value, str) or not value or _SLURM_GRES_RE.fullmatch(value) is None:
        raise ValueError(
            f"Invalid Slurm GRES {value!r}: must match {_SLURM_GRES_RE.pattern}"
        )
    return value


def _validate_extra_sbatch_args(args: Sequence[str]) -> tuple[str, ...]:
    if isinstance(args, (str, bytes, bytearray)):
        raise ValueError("extra_sbatch_args must be a sequence of string arguments, not a string")
    validated: list[str] = []
    expect_optional_val = False
    for raw_arg in args:
        if not isinstance(raw_arg, str) or not raw_arg:
            raise ValueError(f"Invalid empty extra sbatch argument: {raw_arg!r}")
        if any(ch.isspace() for ch in raw_arg):
            raise ValueError(
                f"Whitespace injection disallowed in extra sbatch argument: {raw_arg!r}"
            )
        if any(ch in _SLURM_SHELL_META_CHARS for ch in raw_arg):
            raise ValueError(
                f"Shell metacharacter disallowed in extra sbatch argument: {raw_arg!r}"
            )
        if _SLURM_EXTRA_ARG_TOKEN_RE.fullmatch(raw_arg) is None:
            raise ValueError(
                f"Disallowed characters in extra sbatch argument: {raw_arg!r}"
            )
        if raw_arg == "--":
            raise ValueError("Standalone '--' is disallowed in extra_sbatch_args")

        lower = raw_arg.lower()
        for bad_flag in _FORBIDDEN_SBATCH_LONG_FLAGS:
            if lower == bad_flag or lower.startswith(bad_flag + "="):
                raise ValueError(f"Forbidden sbatch flag in extra_sbatch_args: {raw_arg!r}")
        if raw_arg.startswith("-") and not raw_arg.startswith("--"):
            for ch in raw_arg[1:]:
                if ch in {"o", "e"}:
                    raise ValueError(
                        f"Forbidden sbatch flag in extra_sbatch_args: {raw_arg!r}"
                    )
                if ch in _SBATCH_VALUE_SHORT_FLAGS:
                    break

        if raw_arg.startswith("-"):
            expect_optional_val = "=" not in raw_arg
        else:
            if not expect_optional_val:
                raise ValueError(
                    f"Unexpected positional argument in extra_sbatch_args: {raw_arg!r}"
                )
            expect_optional_val = False

        validated.append(raw_arg)
    return tuple(validated)


def _validate_host_path_no_symlinks(path: Path, *, label: str) -> Path:
    if not isinstance(path, (Path, str)):
        raise ValueError(f"Invalid {label} path: {path!r}")
    raw = str(path)
    if not raw or any(ch in raw for ch in ("\x00", "\n", "\r")):
        raise PathContainmentError(f"Invalid {label} path containing control/NUL chars: {path!r}")
    expanded = Path(os.path.expanduser(raw))
    if ".." in expanded.parts:
        raise PathContainmentError(f"Parent traversal '..' disallowed in {label}: {path}")
    abs_path = Path(os.path.abspath(str(expanded)))
    # Walk from filesystem root downward and fail closed on any existing symlink component.
    cur = Path(abs_path.anchor or "/")
    for part in abs_path.parts[1:] if abs_path.anchor else abs_path.parts:
        cur = cur / part
        if os.path.islink(cur):
            raise SymlinkViolationError(f"Symlink disallowed in {label}: {cur}")
        if not os.path.lexists(cur):
            break
    return abs_path


def _parse_csv_tokens(raw: str, *, label: str) -> tuple[str, ...]:
    stripped = raw.strip()
    if not stripped:
        return ()
    tokens: list[str] = []
    for part in stripped.split(","):
        tok = part.strip()
        if not tok:
            raise ValueError(f"Empty entry in {label}: {raw!r}")
        tokens.append(_validate_slurm_token(tok, label=label))
    return tuple(tokens)


def _parse_gres_map_env(raw: str) -> dict[str, str]:
    stripped = raw.strip()
    if not stripped:
        return {}
    if stripped.startswith("{"):
        try:
            loaded = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON in WEAVE_SLURM_GRES_MAP: {exc}") from exc
        if not isinstance(loaded, dict):
            raise ValueError("WEAVE_SLURM_GRES_MAP JSON must be an object mapping GPU -> GRES")
        out: dict[str, str] = {}
        for k, v in loaded.items():
            if not isinstance(k, str) or not isinstance(v, str):
                raise ValueError(
                    f"WEAVE_SLURM_GRES_MAP entries must be string -> string, got {k!r}: {v!r}"
                )
            out[k] = v
        return out

    out = {}
    for item in stripped.split(","):
        entry = item.strip()
        if not entry:
            raise ValueError(f"Empty entry in WEAVE_SLURM_GRES_MAP: {raw!r}")
        if "=" not in entry:
            raise ValueError(
                f"Invalid WEAVE_SLURM_GRES_MAP entry {entry!r}: expected KEY=GRES"
            )
        k, v = entry.split("=", 1)
        k = k.strip()
        v = v.strip()
        if not k or not v:
            raise ValueError(f"Invalid WEAVE_SLURM_GRES_MAP entry {entry!r}: empty key or value")
        out[k] = v
    return out


def _parse_bool_env(raw: str, *, var_name: str, default: bool) -> bool:
    stripped = raw.strip().lower()
    if not stripped:
        return default
    if stripped in {"1", "true", "yes", "on"}:
        return True
    if stripped in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"Invalid boolean for {var_name}: {raw!r}")


def _parse_extra_args_env(raw: str) -> tuple[str, ...]:
    if not raw or not raw.strip():
        return ()
    if any(ch in _SLURM_SHELL_META_CHARS for ch in raw):
        raise ValueError(
            f"Shell metacharacter or control character disallowed in WEAVE_SLURM_EXTRA_ARGS: "
            f"{raw!r}"
        )
    return _validate_extra_sbatch_args(raw.split())


def parse_slurm_gpu_shape(gpu: str | None) -> tuple[str | None, int]:
    """Parse GPU shape (`H100`, `2xH100`, `H100:2`, `None`, `CPU`) into `(model, count)`."""
    if gpu is None:
        return None, 0
    norm = normalize_gpu_shape(gpu)
    if norm is None or norm == "CPU":
        return None, 0

    m_prefix = _GPU_PREFIX_COUNT_RE.fullmatch(norm)
    if m_prefix is not None:
        count = int(m_prefix.group(1))
        model = m_prefix.group(2)
        if not 1 <= count <= 64:
            raise InvalidSkuError(f"Unsupported Slurm GPU count {count} in {gpu!r}")
        return model, count

    m_suffix = _GPU_SUFFIX_COUNT_RE.fullmatch(norm)
    if m_suffix is not None:
        model = m_suffix.group(1)
        count = int(m_suffix.group(2))
        if not 1 <= count <= 64:
            raise InvalidSkuError(f"Unsupported Slurm GPU count {count} in {gpu!r}")
        return model, count

    if _GPU_SINGLE_RE.fullmatch(norm) is not None:
        return norm, 1

    raise InvalidSkuError(f"Invalid Slurm GPU shape: {gpu!r}")


def resolve_slurm_gres(gpu: str | None, gres_map: Mapping[str, str]) -> str | None:
    """Resolve a requested GPU shape into a validated Slurm `--gres` value (or `None` for CPU)."""
    if gpu is None:
        return None
    norm = normalize_gpu_shape(gpu)
    if norm is None or norm == "CPU":
        return None

    model, count = parse_slurm_gpu_shape(norm)
    if model is None or count <= 0:
        return None

    candidates: list[str] = [norm]
    if count > 1:
        candidates.extend([f"{count}X{model}", f"{model}:{count}"])
    else:
        candidates.extend([model, f"1X{model}", f"{model}:1"])

    for cand in candidates:
        if cand in gres_map:
            return _validate_gres(gres_map[cand])

    # If a single-GPU mapping exists for `model`, scale its count for multi-GPU shapes.
    if count > 1 and model in gres_map:
        base_gres = _validate_gres(gres_map[model])
        parts = base_gres.split(":")
        if len(parts) == 3 and parts[2].isdigit():
            return _validate_gres(f"{parts[0]}:{parts[1]}:{count}")
        if len(parts) == 2 and parts[1].isdigit():
            return _validate_gres(f"{parts[0]}:{count}")
        if len(parts) == 2:
            return _validate_gres(f"{parts[0]}:{parts[1]}:{count}")

    if model in {"GPU", "ANY"}:
        return _validate_gres(f"gpu:{count}")
    return _validate_gres(f"gpu:{model.lower()}:{count}")


def _parse_gres_spec_tuple(gres: str) -> tuple[str, str | None, int]:
    cleaned = _SOCKET_SUFFIX_RE.sub("", gres.strip())
    parts = [p.strip() for p in cleaned.split(":") if p.strip()]
    if len(parts) >= 3 and parts[-1].isdigit():
        return parts[0].lower(), parts[1].lower(), int(parts[-1])
    if len(parts) == 2 and parts[1].isdigit():
        return parts[0].lower(), None, int(parts[1])
    if len(parts) == 2:
        return parts[0].lower(), parts[1].lower(), 1
    return cleaned.lower(), None, 0


def _sinfo_gres_satisfies(sinfo_gres_field: str, requested_gres: str) -> bool:
    raw = sinfo_gres_field.strip()
    if not raw or raw.lower() in {"(null)", "n/a", "none"}:
        return False
    req_res, req_type, req_count = _parse_gres_spec_tuple(requested_gres)
    if req_count <= 0:
        return True

    for item in raw.split(","):
        entry = item.strip()
        if not entry:
            continue
        node_res, node_type, node_count = _parse_gres_spec_tuple(entry)
        if node_res != req_res or node_count < req_count:
            continue
        if req_type is None:
            return True
        if node_type is None:
            continue
        if node_type == req_type:
            return True
        node_tokens = set(re.split(r"[_-]+", node_type))
        if req_type in node_tokens:
            return True
    return False


def _validate_id(value: str, *, label: str, pattern: re.Pattern[str] = _SLURM_ID_RE) -> str:
    if (
        not isinstance(value, str)
        or not value
        or value in {".", ".."}
        or pattern.fullmatch(value) is None
    ):
        raise ValueError(f"Invalid {label} {value!r}: must match {pattern.pattern}")
    return value


def _assert_safe_apptainer_bind_token(token: str, *, label: str) -> None:
    if not token or any(ch in token for ch in (":", ",", "\x00", "\n", "\r")):
        raise PathContainmentError(
            f"Apptainer {label} contains disallowed delimiter/control characters: {token!r}"
        )


def _ensure_dir_0700(path: Path, *, anchor_root: Path | None = None) -> None:
    fd = open_dir_nofollow(path, create=True, mode=0o700, anchor_root=anchor_root)
    try:
        os.fchmod(fd, 0o700)
    finally:
        os.close(fd)


def _rmtree_dir_fd_nofollow(parent_fd: int, name: str, *, label: str) -> None:
    if not name or name in {".", ".."} or "/" in name or "\\" in name or "\x00" in name:
        raise PathContainmentError(f"Invalid path component for removal: {name!r}")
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
            raise SymlinkViolationError(f"Symlink disallowed during removal: {label}") from exc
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


def _map_slurm_state(raw_state: str, exit_code: int | None = None) -> tuple[JobState, bool]:
    """Map raw Slurm `squeue`/`sacct` state token to `(JobState, preempted)`."""
    cleaned = raw_state.strip().upper()
    if not cleaned:
        return JobState.FAILED, False
    token = cleaned.split()[0].rstrip("+")
    if token in _SLURM_PENDING_STATES:
        return JobState.PENDING, False
    if token in _SLURM_RUNNING_STATES:
        return JobState.RUNNING, False
    if token == "COMPLETED":
        if exit_code is None or exit_code == 0:
            return JobState.SUCCEEDED, False
        return JobState.FAILED, False
    if token in _SLURM_PREEMPTED_STATES:
        return JobState.PREEMPTED, True
    if token in _SLURM_CANCELLED_STATES:
        return JobState.CANCELLED, False
    if token in _SLURM_FAILED_STATES:
        return JobState.FAILED, False
    return JobState.FAILED, False


def _parse_sacct_exit_code(raw_exit: str) -> int | None:
    cleaned = raw_exit.strip()
    if not cleaned:
        return None
    if ":" in cleaned:
        code_str, sig_str = cleaned.split(":", 1)
        code = int(code_str) if code_str.strip().isdigit() else None
        sig = int(sig_str) if sig_str.strip().isdigit() else 0
        if code is None:
            return None
        if code == 0 and sig > 0:
            return -sig
        return code
    if cleaned.isdigit() or (cleaned.startswith("-") and cleaned[1:].isdigit()):
        return int(cleaned)
    return None


@dataclass(frozen=True)
class SlurmConfig:
    """Validated configuration for `SlurmConnector` loaded from env vars or `CampaignPolicy`."""

    partitions: tuple[str, ...] = ()
    qos_list: tuple[str, ...] = ()
    account: str | None = None
    time_limit: str = DEFAULT_SLURM_TIME_LIMIT
    cpus_per_task: int = DEFAULT_SLURM_CPUS_PER_TASK
    mem: str = DEFAULT_SLURM_MEM
    work_root: Path = field(default_factory=lambda: default_weave_home() / "slurm_runs")
    sif_path: Path | None = None
    allow_unsafe_bare_eval: bool = False
    gres_map: dict[str, str] = field(default_factory=dict)
    requeue_on_preempt: bool = True
    extra_sbatch_args: tuple[str, ...] = ()
    bin_dir: Path | None = None
    command_timeout_s: float = 60.0
    checkpoint_sync_interval_s: float = 600.0
    checkpoint_mirror_keep_last: int = 2

    def __post_init__(self) -> None:
        if isinstance(self.partitions, (str, bytes, bytearray)):
            raise ValueError("partitions must be a sequence of partition names, not a string")
        norm_parts = tuple(
            _validate_slurm_token(p, label="partition") for p in self.partitions
        )
        object.__setattr__(self, "partitions", norm_parts)

        if isinstance(self.qos_list, (str, bytes, bytearray)):
            raise ValueError("qos_list must be a sequence of QoS names, not a string")
        norm_qos = tuple(_validate_slurm_token(q, label="qos") for q in self.qos_list)
        object.__setattr__(self, "qos_list", norm_qos)

        if self.account is not None:
            if self.account == "":
                object.__setattr__(self, "account", None)
            else:
                object.__setattr__(
                    self, "account", _validate_slurm_token(self.account, label="account")
                )

        object.__setattr__(self, "time_limit", _validate_time_limit(self.time_limit))

        if isinstance(self.cpus_per_task, bool) or not isinstance(self.cpus_per_task, int):
            raise ValueError(f"cpus_per_task must be an int >= 1, got {self.cpus_per_task!r}")
        if self.cpus_per_task < 1:
            raise ValueError(f"cpus_per_task must be >= 1, got {self.cpus_per_task}")

        object.__setattr__(self, "mem", _validate_mem(self.mem))

        validated_work_root = _validate_host_path_no_symlinks(
            Path(self.work_root), label="work_root"
        )
        object.__setattr__(self, "work_root", validated_work_root)

        if self.sif_path is not None:
            validated_sif = _validate_host_path_no_symlinks(
                Path(self.sif_path), label="sif_path"
            )
            object.__setattr__(self, "sif_path", validated_sif)

        if self.bin_dir is not None:
            validated_bin = _validate_host_path_no_symlinks(
                Path(self.bin_dir), label="bin_dir"
            )
            object.__setattr__(self, "bin_dir", validated_bin)

        if not isinstance(self.gres_map, Mapping):
            raise ValueError(f"gres_map must be a mapping, got {type(self.gres_map).__name__}")
        norm_gres: dict[str, str] = {}
        for raw_key, raw_val in self.gres_map.items():
            if not isinstance(raw_key, str) or not isinstance(raw_val, str):
                raise ValueError(
                    f"gres_map entries must map str -> str, got {raw_key!r}: {raw_val!r}"
                )
            norm_key = normalize_gpu_shape(raw_key)
            if norm_key is None:
                raise ValueError(f"gres_map key cannot be empty: {raw_key!r}")
            parse_slurm_gpu_shape(norm_key)
            norm_gres[norm_key] = _validate_gres(raw_val.strip())
        object.__setattr__(self, "gres_map", norm_gres)

        if not isinstance(self.allow_unsafe_bare_eval, bool):
            raise ValueError(
                "allow_unsafe_bare_eval must be a bool, "
                f"got {self.allow_unsafe_bare_eval!r}"
            )

        if not isinstance(self.requeue_on_preempt, bool):
            raise ValueError(
                f"requeue_on_preempt must be a bool, got {self.requeue_on_preempt!r}"
            )

        object.__setattr__(
            self, "extra_sbatch_args", _validate_extra_sbatch_args(self.extra_sbatch_args)
        )

        if (
            isinstance(self.command_timeout_s, bool)
            or not isinstance(self.command_timeout_s, (int, float))
            or not math.isfinite(float(self.command_timeout_s))
            or float(self.command_timeout_s) <= 0.0
        ):
            raise ValueError(
                f"command_timeout_s must be finite > 0, got {self.command_timeout_s!r}"
            )
        if (
            isinstance(self.checkpoint_sync_interval_s, bool)
            or not isinstance(self.checkpoint_sync_interval_s, (int, float))
            or not math.isfinite(float(self.checkpoint_sync_interval_s))
            or float(self.checkpoint_sync_interval_s) <= 0.0
        ):
            raise ValueError(
                "checkpoint_sync_interval_s must be finite > 0, "
                f"got {self.checkpoint_sync_interval_s!r}"
            )
        if (
            isinstance(self.checkpoint_mirror_keep_last, bool)
            or not isinstance(self.checkpoint_mirror_keep_last, int)
            or self.checkpoint_mirror_keep_last < 1
        ):
            raise ValueError(
                "checkpoint_mirror_keep_last must be an int >= 1, "
                f"got {self.checkpoint_mirror_keep_last!r}"
            )

    @classmethod
    def from_env(cls) -> SlurmConfig:
        """Build a validated `SlurmConfig` from `WEAVE_SLURM_*` environment variables."""
        partitions = _parse_csv_tokens(
            os.environ.get("WEAVE_SLURM_PARTITIONS", ""), label="partition"
        )
        qos_list = _parse_csv_tokens(os.environ.get("WEAVE_SLURM_QOS", ""), label="qos")
        account_raw = os.environ.get("WEAVE_SLURM_ACCOUNT", "").strip()
        account = account_raw or None

        time_limit = (
            os.environ.get("WEAVE_SLURM_TIME_LIMIT", "").strip() or DEFAULT_SLURM_TIME_LIMIT
        )

        cpus_raw = os.environ.get("WEAVE_SLURM_CPUS_PER_TASK", "").strip()
        if cpus_raw:
            try:
                cpus_per_task = int(cpus_raw)
            except ValueError as exc:
                raise ValueError(f"Invalid WEAVE_SLURM_CPUS_PER_TASK {cpus_raw!r}") from exc
        else:
            cpus_per_task = DEFAULT_SLURM_CPUS_PER_TASK

        mem = os.environ.get("WEAVE_SLURM_MEM", "").strip() or DEFAULT_SLURM_MEM

        work_root_raw = os.environ.get("WEAVE_SLURM_WORK_ROOT", "").strip()
        work_root = (
            Path(work_root_raw) if work_root_raw else (default_weave_home() / "slurm_runs")
        )

        sif_raw = (
            os.environ.get("WEAVE_SLURM_SIF", "").strip()
            or os.environ.get("WEAVE_SANDBOX_SIF", "").strip()
        )
        sif_path = Path(sif_raw) if sif_raw else None

        bin_dir_raw = os.environ.get("WEAVE_SLURM_BIN_DIR", "").strip()
        bin_dir = Path(bin_dir_raw) if bin_dir_raw else None

        gres_map = _parse_gres_map_env(os.environ.get("WEAVE_SLURM_GRES_MAP", ""))
        allow_unsafe_bare_eval = _parse_bool_env(
            os.environ.get("WEAVE_SLURM_ALLOW_UNSAFE_BARE_EVAL", ""),
            var_name="WEAVE_SLURM_ALLOW_UNSAFE_BARE_EVAL",
            default=False,
        )
        requeue_on_preempt = _parse_bool_env(
            os.environ.get("WEAVE_SLURM_REQUEUE", ""),
            var_name="WEAVE_SLURM_REQUEUE",
            default=True,
        )
        extra_sbatch_args = _parse_extra_args_env(
            os.environ.get("WEAVE_SLURM_EXTRA_ARGS", "")
        )

        return cls(
            partitions=partitions,
            qos_list=qos_list,
            account=account,
            time_limit=time_limit,
            cpus_per_task=cpus_per_task,
            mem=mem,
            work_root=work_root,
            sif_path=sif_path,
            allow_unsafe_bare_eval=allow_unsafe_bare_eval,
            gres_map=gres_map,
            requeue_on_preempt=requeue_on_preempt,
            extra_sbatch_args=extra_sbatch_args,
            bin_dir=bin_dir,
        )

    @classmethod
    def from_policy(cls, policy: CampaignPolicy) -> SlurmConfig:
        """Build a `SlurmConfig` from `WEAVE_SLURM_*` env vars plus `CampaignPolicy` settings."""
        base = cls.from_env()
        return replace(
            base,
            checkpoint_sync_interval_s=float(policy.checkpoint_sync_interval_s),
            checkpoint_mirror_keep_last=int(policy.checkpoint_mirror_keep_last),
        )


class SlurmConnector:
    """Native Slurm HPC `ComputeConnector` supporting Apptainer isolation and partition fallback."""

    supports_parallel_replay: bool = True

    def __init__(
        self,
        config: SlurmConfig | None = None,
        *,
        bin_dir: Path | None = None,
        process_registry: ProcessRegistry | None = None,
    ) -> None:
        cfg = config if config is not None else SlurmConfig.from_env()
        if bin_dir is not None:
            cfg = replace(cfg, bin_dir=bin_dir)
        self._config = cfg
        self.supports_parallel_replay: bool = True
        self._registry = process_registry or ProcessRegistry()
        self._teardown_registry = ProcessRegistry()

        self._lock = threading.RLock()
        self._leases: dict[str, WorkerHandle] = {}
        self._lease_dirs: dict[str, Path] = {}
        self._terminated_leases: set[str] = set()
        self._jobs: dict[str, JobRef] = {}
        self._lease_jobs: dict[str, list[str]] = {}
        self._lease_active_slurm_ids: dict[str, set[str]] = {}
        self._cancelled_jobs: set[str] = set()
        self._seen_running_jobs: set[str] = set()
        self._staged_cache: dict[tuple[str, str], StageManifest] = {}
        self._mirror_workers: dict[str, list[CheckpointMirrorWorker]] = {}

    @classmethod
    def from_policy(cls, policy: CampaignPolicy) -> SlurmConnector:
        """Construct a `SlurmConnector` from `WEAVE_SLURM_*` env vars and `CampaignPolicy`."""
        return cls(config=SlurmConfig.from_policy(policy))

    @property
    def name(self) -> str:
        return "slurm"

    @property
    def config(self) -> SlurmConfig:
        return self._config

    @property
    def process_registry(self) -> ProcessRegistry:
        return self._registry

    @property
    def is_stop_requested(self) -> bool:
        return self._registry.is_stop_requested

    @property
    def recommended_poll_interval_s(self) -> float:
        return 5.0

    def docs_path(self) -> Path:
        """Return the built-in Slurm compute connector Markdown guide path."""
        return Path(__file__).resolve().parent / "docs" / "slurm.md"

    def gpu_catalog(self) -> dict[str, GpuSkuInfo]:
        """Return Slurm GPU SKU catalog including any configured `gres_map` shapes."""
        catalog = dict(SLURM_GPU_CATALOG)
        for key in self._config.gres_map:
            norm = normalize_gpu_shape(key)
            if norm is None or norm in catalog:
                continue
            model, count = parse_slurm_gpu_shape(norm)
            if model is None or count <= 0:
                continue
            base_vram = _BASE_GPU_VRAM_GB.get(model, 0.0)
            catalog[norm] = GpuSkuInfo(
                shape=norm,
                vram_gb=base_vram * count,
                default_burn_rate_per_hr=0.0,
                high_burn=False,
                kind="gpu",
            )
        return catalog

    def _resolve_bin(self, name: str) -> str | None:
        if self._config.bin_dir is not None:
            candidate = self._config.bin_dir / name
            if candidate.is_file() and os.access(candidate, os.X_OK):
                return str(candidate)
            return None
        return shutil.which(name)

    def _resolve_apptainer_bin(self) -> str:
        if self._config.bin_dir is not None:
            cand = self._config.bin_dir / "apptainer"
            if cand.is_file() and os.access(cand, os.X_OK):
                return str(cand)
        return shutil.which("apptainer") or "apptainer"

    def _run_slurm_cmd(
        self,
        argv: Sequence[str],
        *,
        allow_during_stop: bool = False,
        timeout_s: float | None = None,
    ) -> tuple[int, str, str]:
        if not allow_during_stop and self.is_stop_requested:
            raise ConnectorCancelledError("Slurm connector stop requested")
        registry = self._teardown_registry if allow_during_stop else self._registry
        proc = registry.spawn(
            list(argv),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        eff_timeout = (
            float(timeout_s) if timeout_s is not None else float(self._config.command_timeout_s)
        )
        try:
            raw_out, raw_err = proc.communicate(timeout=eff_timeout)
        except subprocess.TimeoutExpired as exc:
            registry.kill_proc(proc, grace_s=1.0)
            if not allow_during_stop and self.is_stop_requested:
                raise ConnectorCancelledError(
                    "Slurm command aborted due to stop request"
                ) from exc
            raise ConnectorError(
                f"Slurm command timed out after {eff_timeout}s: {list(argv)}"
            ) from exc
        except BaseException:
            registry.kill_proc(proc, grace_s=1.0)
            raise
        finally:
            registry.unregister(proc)

        if not allow_during_stop and self.is_stop_requested:
            raise ConnectorCancelledError("Slurm command aborted due to stop request")
        rc = proc.returncode if proc.returncode is not None else -1
        return (
            int(rc),
            raw_out.decode("utf-8", errors="replace"),
            raw_err.decode("utf-8", errors="replace"),
        )

    def _require_lease(self, lease_id: str) -> tuple[WorkerHandle, Path]:
        if self.is_stop_requested:
            raise ConnectorCancelledError("Slurm connector stop requested")
        with self._lock:
            handle = self._leases.get(lease_id)
            lease_dir = self._lease_dirs.get(lease_id)
        if handle is None or lease_dir is None:
            raise ConnectorError(f"Unknown or terminated Slurm lease: {lease_id}")
        return handle, lease_dir

    def _lease_dir_for_handle(self, handle: WorkerHandle) -> Path:
        with self._lock:
            lease_dir = self._lease_dirs.get(handle.lease_id)
        if lease_dir is not None:
            return lease_dir
        raw_lease_dir = handle.metadata.get("lease_dir")
        if isinstance(raw_lease_dir, str) and raw_lease_dir:
            cand = _validate_host_path_no_symlinks(Path(raw_lease_dir), label="lease_dir")
            return assert_contained_within(cand, self._config.work_root)
        safe_lease_id = _validate_id(handle.lease_id, label="lease_id")
        return assert_contained_within(
            self._config.work_root / safe_lease_id, self._config.work_root
        )

    def _resolve_lease_subpath(
        self, handle: WorkerHandle, remote_path: str
    ) -> tuple[Path, Path]:
        """Resolve `remote_path` into `(target_path, containment_anchor)` within the lease."""
        if not remote_path or any(ch in remote_path for ch in ("\x00", "\n", "\r")):
            raise PathContainmentError(f"Invalid Slurm worker path: {remote_path!r}")
        lease_dir = self._lease_dir_for_handle(handle)
        workspace_dir = assert_contained_within(lease_dir / "workspace", lease_dir)
        eval_runs_dir = assert_contained_within(lease_dir / "eval_runs", lease_dir)

        if remote_path == "/workspace":
            return workspace_dir, workspace_dir
        if remote_path.startswith("/workspace/"):
            rel_str = remote_path.removeprefix("/workspace/")
            rel_path = Path(rel_str)
            if ".." in rel_path.parts or rel_path.is_absolute():
                raise PathContainmentError(f"Path traversal disallowed: {remote_path!r}")
            lexical = Path(os.path.abspath(str(workspace_dir / rel_path)))
            anchor = workspace_dir
        else:
            cand = Path(remote_path)
            if ".." in cand.parts:
                raise PathContainmentError(f"Path traversal '..' disallowed: {remote_path!r}")
            if cand.is_absolute():
                lexical = Path(os.path.abspath(str(cand)))
                if lexical.is_relative_to(workspace_dir):
                    anchor = workspace_dir
                elif lexical.is_relative_to(eval_runs_dir):
                    anchor = eval_runs_dir
                else:
                    raise PathContainmentError(
                        f"Path {remote_path!r} must reside inside lease workspace or eval_runs"
                    )
            else:
                lexical = Path(os.path.abspath(str(workspace_dir / cand)))
                anchor = workspace_dir

        if not lexical.is_relative_to(anchor):
            raise PathContainmentError(f"Path {remote_path!r} escapes {anchor}")

        # Detect any existing symlink component under anchor before calling .resolve().
        cur = anchor
        for part in lexical.relative_to(anchor).parts:
            cur = cur / part
            if os.path.islink(cur):
                raise SymlinkViolationError(f"Symlink disallowed in lease path: {cur}")
            if not os.path.lexists(cur):
                break

        return assert_contained_within(lexical, anchor), anchor

    def probe(self, spec: ResourceSpec) -> CapacityQuote:
        """Verify Slurm binaries and probe `sinfo` for matching partitions and GRES capacity."""
        if spec.backend not in {"slurm", ""}:
            return CapacityQuote(
                backend="slurm",
                available=False,
                gpu_shape=spec.gpu,
                reason=f"SlurmConnector handles backend 'slurm', got {spec.backend!r}",
                metadata={"retryable": False},
            )

        missing_bins = [
            name for name in ("sbatch", "squeue", "scancel") if self._resolve_bin(name) is None
        ]
        if missing_bins:
            return CapacityQuote(
                backend="slurm",
                available=False,
                gpu_shape=spec.gpu,
                reason=f"Slurm binaries unavailable: missing {', '.join(missing_bins)}",
                metadata={"retryable": False, "missing_binaries": missing_bins},
            )

        gres = resolve_slurm_gres(spec.gpu, self._config.gres_map)
        norm_gpu = normalize_gpu_shape(spec.gpu)
        sinfo_bin = self._resolve_bin("sinfo")
        matched_partitions: list[str] = []

        if sinfo_bin is not None:
            argv = [sinfo_bin, "-h", "-o", "%P|%a|%D|%t|%G"]
            if self._config.partitions:
                argv.extend(["-p", ",".join(self._config.partitions)])
            try:
                rc, out, err = self._run_slurm_cmd(argv)
            except ConnectorCancelledError:
                raise
            except Exception as exc:
                return CapacityQuote(
                    backend="slurm",
                    available=False,
                    gpu_shape=norm_gpu,
                    reason=f"Slurm sinfo probe failed: {exc}",
                )
            if rc != 0:
                detail = (err or out).strip() or f"rc={rc}"
                return CapacityQuote(
                    backend="slurm",
                    available=False,
                    gpu_shape=norm_gpu,
                    reason=f"Slurm sinfo probe failed (rc={rc}): {detail}",
                )

            allowed_parts = set(self._config.partitions)
            up_partitions: list[str] = []
            for raw_line in out.splitlines():
                line = raw_line.strip()
                if not line:
                    continue
                cols = line.split("|")
                if len(cols) < 5:
                    continue
                part_name = cols[0].strip().rstrip("*")
                avail = cols[1].strip().lower()
                node_state = cols[3].strip().lower().rstrip("*~#+!@")
                gres_field = cols[4].strip()

                if allowed_parts and part_name not in allowed_parts:
                    continue
                if avail != "up":
                    continue
                if node_state in _UNUSABLE_NODE_STATES:
                    continue
                if part_name not in up_partitions:
                    up_partitions.append(part_name)
                if (
                    gres is None or _sinfo_gres_satisfies(gres_field, gres)
                ) and part_name not in matched_partitions:
                    matched_partitions.append(part_name)

            if not up_partitions:
                return CapacityQuote(
                    backend="slurm",
                    available=False,
                    gpu_shape=norm_gpu,
                    reason="No active 'up' Slurm partitions matched configuration",
                    metadata={"gres": gres, "configured_partitions": list(self._config.partitions)},
                )
            if gres is not None and not matched_partitions:
                return CapacityQuote(
                    backend="slurm",
                    available=False,
                    gpu_shape=norm_gpu,
                    reason=(
                        f"No Slurm partition offers requested GRES {gres!r} "
                        f"(checked partitions: {', '.join(up_partitions)})"
                    ),
                    metadata={"gres": gres, "up_partitions": up_partitions},
                )

        # Preserve configured fallback order when partitions were explicitly listed.
        if self._config.partitions and matched_partitions:
            matched_set = set(matched_partitions)
            ordered_partitions = [p for p in self._config.partitions if p in matched_set]
        else:
            ordered_partitions = matched_partitions or list(self._config.partitions)

        return CapacityQuote(
            backend="slurm",
            available=True,
            gpu_shape=norm_gpu,
            estimated_burn_rate_per_hr=0.0,
            available_budget=None,
            budget_unit="ccu",
            metadata={
                "gres": gres,
                "partitions": ordered_partitions,
                "qos_list": list(self._config.qos_list),
                "account": self._config.account,
                "sinfo_available": sinfo_bin is not None,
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
        """Create an isolated `0o700` Slurm lease directory and return its `WorkerHandle`."""
        if self.is_stop_requested:
            raise ConnectorCancelledError("Slurm connector stop requested")
        if spec.backend not in {"slurm", ""}:
            raise CapacityUnavailableError(
                f"SlurmConnector handles backend 'slurm', got {spec.backend!r}"
            )
        safe_lease_id = _validate_id(lease_id, label="lease_id")

        missing_bins = [
            name for name in ("sbatch", "squeue", "scancel") if self._resolve_bin(name) is None
        ]
        if missing_bins:
            raise ConnectorError(
                f"Slurm binaries unavailable: missing {', '.join(missing_bins)}",
                retryable=False,
            )

        gres = resolve_slurm_gres(spec.gpu, self._config.gres_map)
        work_root = _validate_host_path_no_symlinks(self._config.work_root, label="work_root")
        _ensure_dir_0700(work_root)

        raw_lease_dir = work_root / safe_lease_id
        if os.path.islink(raw_lease_dir):
            raise SymlinkViolationError(f"Symlink disallowed at lease directory: {raw_lease_dir}")
        lease_dir = assert_contained_within(raw_lease_dir, work_root)
        _ensure_dir_0700(lease_dir, anchor_root=work_root)

        workspace_dir = lease_dir / "workspace"
        logs_dir = lease_dir / "logs"
        jobs_dir = lease_dir / "jobs"
        eval_runs_dir = lease_dir / "eval_runs"
        for sub in (workspace_dir, logs_dir, jobs_dir, eval_runs_dir):
            _ensure_dir_0700(sub, anchor_root=lease_dir)

        assert_no_symlinks(lease_dir)

        handle = WorkerHandle(
            lease_id=safe_lease_id,
            backend="slurm",
            worker_ref=f"slurm:{safe_lease_id}",
            gpu_shape=normalize_gpu_shape(spec.gpu),
            work_dir=str(workspace_dir),
            burn_rate_per_hr=0.0,
            metadata={
                "lease_dir": str(lease_dir),
                "logs_dir": str(logs_dir),
                "jobs_dir": str(jobs_dir),
                "eval_runs_dir": str(eval_runs_dir),
                "gres": gres,
                "cpus": spec.cpus if spec.cpus is not None else self._config.cpus_per_task,
                "memory_gb": spec.memory_gb,
                "hard_ttl_s": hard_ttl_s,
                "idle_reap_s": idle_reap_s,
                "partitions": list(self._config.partitions),
                "qos_list": list(self._config.qos_list),
                "account": self._config.account,
            },
        )
        with self._lock:
            self._terminated_leases.discard(safe_lease_id)
            self._leases[safe_lease_id] = handle
            self._lease_dirs[safe_lease_id] = lease_dir
            self._lease_jobs.setdefault(safe_lease_id, [])
            self._lease_active_slurm_ids.setdefault(safe_lease_id, set())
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
        """Safely copy (`O_NOFOLLOW`) and SHA-256 verify `local_src` into the lease workspace."""
        self._require_lease(handle.lease_id)
        if not os.path.lexists(local_src):
            raise FileNotFoundError(local_src)
        assert_no_symlinks(local_src, exclude_dirs=exclude_dirs)

        target_path, anchor = self._resolve_lease_subpath(handle, remote_dst)
        if os.path.islink(target_path):
            raise SymlinkViolationError(f"Destination path cannot be a symlink: {target_path}")

        is_dir = local_src.is_dir()
        is_file = local_src.is_file()
        if not is_dir and not is_file:
            raise PathContainmentError(f"Unsupported non-regular source path: {local_src}")

        if is_file:
            dest_is_dir = remote_dst.endswith("/") or (
                os.path.lexists(target_path) and target_path.is_dir()
            )
            dest_path = target_path / local_src.name if dest_is_dir else target_path
            dest_path = assert_contained_within(dest_path, anchor)
            if os.path.islink(dest_path):
                raise SymlinkViolationError(f"Destination file cannot be a symlink: {dest_path}")
        else:
            dest_path = target_path

        cache_key = (handle.lease_id, str(dest_path))
        if cache_sha256 is not None:
            expected_src_sha = (
                hash_directory_tree(local_src, exclude_dirs=exclude_dirs)
                if is_dir
                else _sha256_regular_file(local_src)[1]
            )
            with self._lock:
                cached = self._staged_cache.get(cache_key)
            if (
                cached is not None
                and cached.sha256 == expected_src_sha
                and os.path.lexists(dest_path)
            ):
                assert_no_symlinks(dest_path)
                actual_sha = (
                    hash_directory_tree(dest_path)
                    if is_dir
                    else _sha256_regular_file(dest_path)[1]
                )
                if actual_sha == expected_src_sha:
                    return cached.model_copy(update={"cached_hit": True})

        if is_dir:
            src_sha = hash_directory_tree(local_src, exclude_dirs=exclude_dirs)
            parent_fd = open_dir_nofollow(dest_path.parent, create=True, anchor_root=anchor)
            os.close(parent_fd)
            staging = dest_path.parent / f".stage_in_{uuid.uuid4().hex[:12]}"
            try:
                total_bytes, file_count = _copy_tree_safe(
                    local_src, staging, exclude_dirs=exclude_dirs, anchor_root=anchor
                )
                staged_sha = hash_directory_tree(staging)
                if staged_sha != src_sha:
                    raise SyncIntegrityError(
                        f"Slurm stage_in directory SHA-256 mismatch: {staged_sha} != {src_sha}"
                    )
                _atomic_replace_dir(staging, dest_path, anchor_root=anchor)
            finally:
                if os.path.lexists(staging):
                    shutil.rmtree(staging, ignore_errors=True)
        else:
            total_bytes, src_sha, _ = _sha256_regular_file(local_src)
            atomic_replace_file_nofollow(local_src, dest_path, anchor_root=anchor)
            _, actual_sha, _ = _sha256_regular_file(dest_path)
            if actual_sha != src_sha:
                raise SyncIntegrityError(
                    f"Slurm stage_in file SHA-256 mismatch: {actual_sha} != {src_sha}"
                )
            file_count = 1

        manifest = StageManifest(
            remote_path=str(dest_path),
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

    def _render_job_script(
        self,
        *,
        job: JobSpec,
        handle: WorkerHandle,
        lease_dir: Path,
        workspace_dir: Path,
        eval_runs_dir: Path,
        host_cwd: Path,
        job_dir: Path,
        exitcode_path: Path,
        is_gpu_job: bool,
    ) -> str:
        lines: list[str] = [
            "#!/usr/bin/env bash",
            "set -uo pipefail",
            "",
            "# Scrub inherited host secret, linker-injection, and container-override env vars.",
            "for _weave_var in $(compgen -e); do",
            '  case "$_weave_var" in',
            "    WEAVE_*|APPTAINER_*|APPTAINERENV_*|SINGULARITY_*|SINGULARITYENV_*|\\",
            "    LD_PRELOAD|LD_AUDIT|LD_DYNAMIC_WEAK|LD_ORIGIN_PATH|LD_PROFILE|LD_USE_LOAD_BIAS|\\",
            "    ANTHROPIC_*|OPENAI_*|GEMINI_*|GOOGLE_*|HF_TOKEN|HUGGING_FACE_*|\\",
            "    AWS_*|GCP_*|AZURE_*|GH_TOKEN|GITHUB_TOKEN)",
            '      unset "$_weave_var" 2>/dev/null || true ;;',
            "  esac",
            "done",
            "unset _weave_var",
            'export PATH="${PATH:-/usr/local/bin:/usr/bin:/bin}"',
            "",
        ]

        # Validate & filter job.env (blocking host secrets, linker injections, & Apptainer hooks).
        safe_env: dict[str, str] = {}
        for key in sorted(job.env):
            val = job.env[key]
            validate_env_entry(key, val)
            if _ENV_KEY_RE.fullmatch(key) is None:
                raise ValueError(f"Invalid environment variable identifier: {key!r}")
            if key in _STRIPPED_SLURM_JOB_ENV_KEYS or key.startswith(
                _STRIPPED_SLURM_JOB_ENV_PREFIXES
            ):
                continue
            if key.startswith("WEAVE_") and key not in _ALLOWED_JOB_WEAVE_ENV_KEYS:
                continue
            safe_env[key] = val

        validate_mounts_forbid_host_tmp(job.mounts)

        is_eval_job = host_cwd.is_relative_to(eval_runs_dir) and host_cwd != eval_runs_dir
        eval_run_dir: Path | None = None
        if is_eval_job:
            eval_rel_parts = host_cwd.relative_to(eval_runs_dir).parts
            eval_run_dir = assert_contained_within(
                eval_runs_dir / eval_rel_parts[0], eval_runs_dir
            )

        if (
            is_eval_job
            and self._config.sif_path is None
            and not self._config.allow_unsafe_bare_eval
        ):
            raise ConnectorPolicyError(
                "Blinded evaluation on Slurm requires an Apptainer SIF image "
                "(set WEAVE_SLURM_SIF or WEAVE_SANDBOX_SIF) to isolate Zone 1 sealed labels "
                "on shared cluster filesystems. Set WEAVE_SLURM_ALLOW_UNSAFE_BARE_EVAL=1 "
                "strictly for local mock testing."
            )

        job_tmp_dir = job_dir / "tmp"
        _ensure_dir_0700(job_tmp_dir, anchor_root=job_dir)

        sif_path = self._config.sif_path
        if sif_path is not None:
            validated_sif = _validate_host_path_no_symlinks(sif_path, label="sif_path")
            if not validated_sif.is_file():
                raise ConnectorError(
                    f"Configured Slurm Apptainer SIF does not exist: {validated_sif}",
                    retryable=False,
                )

            bind_specs: list[str] = []
            seen_binds: set[str] = set()

            def _add_bind(host_p: Path, container_p: str, mode: str) -> None:
                host_str = str(host_p)
                norm_c = normalize_container_path(container_p)
                _assert_safe_apptainer_bind_token(host_str, label="bind host path")
                _assert_safe_apptainer_bind_token(norm_c, label="bind container path")
                spec_str = f"{host_str}:{norm_c}:{mode}"
                if spec_str not in seen_binds:
                    seen_binds.add(spec_str)
                    bind_specs.append(spec_str)

            explicit_targets = {normalize_container_path(m.container_path) for m in job.mounts}
            ws_mode = "ro" if is_eval_job else "rw"
            if "/workspace" not in explicit_targets:
                _add_bind(workspace_dir, "/workspace", ws_mode)
            if str(workspace_dir) != "/workspace" and str(workspace_dir) not in explicit_targets:
                _add_bind(workspace_dir, str(workspace_dir), ws_mode)
            if eval_run_dir is not None and str(eval_run_dir) not in explicit_targets:
                _add_bind(eval_run_dir, str(eval_run_dir), "rw")

            for mount in job.mounts:
                m_host = _validate_host_path_no_symlinks(
                    Path(mount.host_path), label="job mount host_path"
                )
                if mount.forbid_symlinks and os.path.lexists(m_host):
                    assert_no_symlinks(m_host, exclude_dirs=mount.exclude_symlink_dirs)
                _add_bind(m_host, mount.container_path, "ro" if mount.read_only else "rw")

            if job.cwd == "/workspace" or job.cwd.startswith("/workspace/"):
                container_cwd = normalize_container_path(job.cwd)
            else:
                container_cwd = str(host_cwd)

            exported_any = False
            home_override: str | None = None
            for key, val in safe_env.items():
                if key == "HOME":
                    norm_home_val = normalize_container_path(val)
                    _assert_safe_apptainer_bind_token(norm_home_val, label="HOME")
                    home_override = norm_home_val
                    continue
                lines.append(f"export APPTAINERENV_{key}={shlex.quote(val)}")
                exported_any = True
            if exported_any:
                lines.append("")

            norm_home = home_override if home_override is not None else "/tmp"
            _assert_safe_apptainer_bind_token(str(job_tmp_dir), label="job tmp dir")

            apptainer_argv: list[str] = [self._resolve_apptainer_bin(), "exec"]
            if is_gpu_job:
                apptainer_argv.append("--nv")
            apptainer_argv.extend(
                [
                    "--cleanenv",
                    "--containall",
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
                    str(job_tmp_dir),
                ]
            )
            if is_eval_job or job.network_none:
                apptainer_argv.extend(["--net", "--network=none"])
            apptainer_argv.append("--writable-tmpfs")
            for bspec in bind_specs:
                apptainer_argv.extend(["--bind", bspec])
            apptainer_argv.extend(["--pwd", container_cwd, str(validated_sif), *job.cmd])
            exec_line = shlex.join(apptainer_argv)
        else:
            effective_env = {
                "HOME": str(job_tmp_dir),
                "TMPDIR": str(job_tmp_dir),
                **safe_env,
            }
            for key in sorted(effective_env):
                lines.append(f"export {key}={shlex.quote(effective_env[key])}")
            lines.append("")
            lines.append(f"cd {shlex.quote(str(host_cwd))}")
            exec_line = shlex.join(list(job.cmd))

        final_sentinel = str(exitcode_path)
        lines.extend(
            [
                "_weave_rc=0",
                f"{exec_line} || _weave_rc=$?",
                f"_weave_tmp={shlex.quote(str(job_dir))}/.exitcode.$$.tmp",
                'printf \'%s\\n\' "$_weave_rc" > "$_weave_tmp"',
                f'mv -f "$_weave_tmp" {shlex.quote(final_sentinel)}',
                'exit "$_weave_rc"',
                "",
            ]
        )
        _ = (handle, lease_dir)
        return "\n".join(lines)

    def _build_sbatch_argv(
        self,
        *,
        sbatch_bin: str,
        job_name: str,
        partition: str | None,
        qos: str | None,
        gres: str | None,
        cpus: int,
        mem: str,
        out_log_path: Path,
        err_log_path: Path,
        script_path: Path,
    ) -> list[str]:
        argv: list[str] = [
            sbatch_bin,
            "--parsable",
            "--export=NONE",
            f"--job-name={job_name}",
        ]
        if self._config.requeue_on_preempt:
            argv.append("--requeue")
        if gres is not None:
            argv.append(f"--gres={gres}")
        if partition is not None:
            argv.append(f"--partition={partition}")
        if qos is not None:
            argv.append(f"--qos={qos}")
        if self._config.account is not None:
            argv.append(f"--account={self._config.account}")
        argv.extend(
            [
                f"--time={self._config.time_limit}",
                f"--cpus-per-task={cpus}",
                f"--mem={mem}",
                f"--output={out_log_path}",
                f"--error={err_log_path}",
            ]
        )
        if self._config.extra_sbatch_args:
            argv.extend(self._config.extra_sbatch_args)
        argv.append(str(script_path))
        return argv

    def submit(self, handle: WorkerHandle, job: JobSpec) -> JobRef:
        """Write isolated `0o700` wrapper script and submit via `sbatch --parsable`."""
        _, lease_dir = self._require_lease(handle.lease_id)
        safe_job_id = _validate_id(job.job_id, label="job_id")
        for token in job.cmd:
            if "\x00" in token:
                raise ValueError("JobSpec.cmd cannot contain NUL bytes")

        sbatch_bin = self._resolve_bin("sbatch")
        if sbatch_bin is None:
            raise ConnectorError("Slurm sbatch binary is unavailable", retryable=False)

        workspace_dir = assert_contained_within(lease_dir / "workspace", lease_dir)
        logs_dir = assert_contained_within(lease_dir / "logs", lease_dir)
        jobs_dir = assert_contained_within(lease_dir / "jobs", lease_dir)
        eval_runs_dir = assert_contained_within(lease_dir / "eval_runs", lease_dir)

        host_cwd, _ = self._resolve_lease_subpath(handle, job.cwd)
        if not os.path.lexists(host_cwd):
            _ensure_dir_0700(host_cwd, anchor_root=lease_dir)
        elif os.path.islink(host_cwd):
            raise SymlinkViolationError(f"Job cwd cannot be a symlink: {host_cwd}")

        job_dir = assert_contained_within(jobs_dir / safe_job_id, jobs_dir)
        _ensure_dir_0700(job_dir, anchor_root=jobs_dir)

        script_path = job_dir / "run.sh"
        exitcode_path = job_dir / ".exitcode"
        out_log_path = logs_dir / f"{safe_job_id}.out"
        err_log_path = logs_dir / f"{safe_job_id}.err"

        # Remove stale sentinel if re-using a job_id cleanly.
        if os.path.lexists(exitcode_path):
            if os.path.islink(exitcode_path):
                raise SymlinkViolationError(f"Symlink disallowed at sentinel: {exitcode_path}")
            exitcode_path.unlink(missing_ok=True)

        raw_gres = handle.metadata.get("gres")
        if isinstance(raw_gres, str) and raw_gres:
            gres: str | None = _validate_gres(raw_gres)
        else:
            gres = resolve_slurm_gres(handle.gpu_shape, self._config.gres_map)
        is_gpu_job = gres is not None

        script_content = self._render_job_script(
            job=job,
            handle=handle,
            lease_dir=lease_dir,
            workspace_dir=workspace_dir,
            eval_runs_dir=eval_runs_dir,
            host_cwd=host_cwd,
            job_dir=job_dir,
            exitcode_path=exitcode_path,
            is_gpu_job=is_gpu_job,
        )
        atomic_write_text(script_path, script_content, mode=0o700, anchor_root=jobs_dir)

        raw_cpus = handle.metadata.get("cpus")
        cpus = (
            int(raw_cpus)
            if isinstance(raw_cpus, int) and not isinstance(raw_cpus, bool) and raw_cpus >= 1
            else self._config.cpus_per_task
        )
        raw_mem_gb = handle.metadata.get("memory_gb")
        if (
            isinstance(raw_mem_gb, (int, float))
            and not isinstance(raw_mem_gb, bool)
            and math.isfinite(float(raw_mem_gb))
            and float(raw_mem_gb) > 0.0
        ):
            mem = _validate_mem(f"{max(1, math.ceil(float(raw_mem_gb)))}G")
        else:
            mem = self._config.mem

        job_name = _validate_slurm_token(f"weave-{safe_job_id[:50]}", label="job-name")

        partitions: list[str | None] = (
            list(self._config.partitions) if self._config.partitions else [None]
        )
        qos_values: list[str | None] = (
            list(self._config.qos_list) if self._config.qos_list else [None]
        )
        candidate_pairs = [(part, qos) for part in partitions for qos in qos_values]

        failures: list[str] = []
        slurm_job_id: str | None = None
        used_partition: str | None = None
        used_qos: str | None = None

        for part, qos in candidate_pairs:
            argv = self._build_sbatch_argv(
                sbatch_bin=sbatch_bin,
                job_name=job_name,
                partition=part,
                qos=qos,
                gres=gres,
                cpus=cpus,
                mem=mem,
                out_log_path=out_log_path,
                err_log_path=err_log_path,
                script_path=script_path,
            )
            rc, out, err = self._run_slurm_cmd(argv)
            if rc == 0:
                first_line = next((ln.strip() for ln in out.splitlines() if ln.strip()), "")
                parsed_id = first_line.split(";", 1)[0].strip()
                if not parsed_id or _SLURM_JOB_NUM_RE.fullmatch(parsed_id) is None:
                    raise ConnectorError(
                        f"Unexpected sbatch --parsable output: {out!r}", retryable=False
                    )
                slurm_job_id = parsed_id
                used_partition = part
                used_qos = qos
                break

            detail = (err or out).strip() or f"rc={rc}"
            lower_detail = detail.lower()
            if any(pat in lower_detail for pat in _SLURM_AUTH_ERROR_PATTERNS):
                raise ConnectorAuthError(f"Slurm sbatch authorization failed: {detail}")

            if any(pat in lower_detail for pat in _SLURM_FALLBACK_ERROR_PATTERNS):
                failures.append(f"(partition={part or '-'}, qos={qos or '-'}): {detail}")
                continue

            raise ConnectorError(
                f"Slurm sbatch failed (rc={rc}, partition={part}, qos={qos}): {detail}",
                retryable=False,
            )

        if slurm_job_id is None:
            raise CapacityUnavailableError(
                f"Slurm sbatch exhausted all {len(failures)} (partition, qos) pairs: "
                + "; ".join(failures),
                retryable=True,
            )

        slurm_id_path = job_dir / "slurm_job_id"
        atomic_write_text(slurm_id_path, f"{slurm_job_id}\n", mode=0o600, anchor_root=jobs_dir)

        ref = JobRef(
            job_id=safe_job_id,
            lease_id=handle.lease_id,
            backend="slurm",
            worker_ref=handle.worker_ref,
            work_dir=str(host_cwd),
            log_path=str(out_log_path),
            state_path=str(exitcode_path),
            metadata={
                "slurm_job_id": slurm_job_id,
                "slurm_id_path": str(slurm_id_path),
                "partition": used_partition,
                "qos": used_qos,
                "gres": gres,
                "script_path": str(script_path),
                "stderr_path": str(err_log_path),
                "exitcode_path": str(exitcode_path),
                **({"checkpoint_dir": job.checkpoint_dir} if job.checkpoint_dir else {}),
            },
        )
        with self._lock:
            self._jobs[safe_job_id] = ref
            self._lease_jobs.setdefault(handle.lease_id, []).append(safe_job_id)
            self._lease_active_slurm_ids.setdefault(handle.lease_id, set()).add(slurm_job_id)
            self._cancelled_jobs.discard(safe_job_id)
        return ref

    def _open_contained_regular_dirfd_nofollow(
        self, raw_path: Path
    ) -> tuple[int, os.stat_result] | None:
        """Open a regular file under `work_root` via `dir_fd` + `O_NOFOLLOW` without TOCTOU."""
        raw_str = str(raw_path)
        if not raw_str or any(ch in raw_str for ch in ("\x00", "\n", "\r")):
            raise PathContainmentError(f"Invalid Slurm artifact path: {raw_path!r}")
        expanded = Path(os.path.expanduser(raw_str))
        if ".." in expanded.parts:
            raise PathContainmentError(
                f"Parent traversal '..' disallowed in Slurm artifact path: {raw_path!r}"
            )
        abs_root = Path(os.path.abspath(str(self._config.work_root.expanduser())))
        abs_path = Path(os.path.abspath(str(expanded)))
        if not abs_path.is_relative_to(abs_root) or abs_path == abs_root:
            raise PathContainmentError(
                f"Slurm artifact path escapes work_root: {raw_path!r}"
            )
        leaf_name = abs_path.name
        if not leaf_name or leaf_name in {".", ".."} or "/" in leaf_name or "\\" in leaf_name:
            raise PathContainmentError(
                f"Invalid leaf name in Slurm artifact path: {raw_path!r}"
            )
        try:
            parent_fd = open_dir_nofollow(abs_path.parent, create=False, anchor_root=abs_root)
        except FileNotFoundError:
            return None
        try:
            try:
                fd = os.open(
                    leaf_name,
                    os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK,
                    dir_fd=parent_fd,
                )
            except FileNotFoundError:
                return None
            except OSError as exc:
                if exc.errno == errno.ELOOP:
                    raise SymlinkViolationError(
                        f"Symlink disallowed at Slurm artifact path: {abs_path}"
                    ) from exc
                if exc.errno == errno.ENXIO:
                    raise PathContainmentError(
                        f"Non-regular file disallowed at Slurm artifact path: {abs_path}"
                    ) from exc
                raise
        finally:
            os.close(parent_fd)
        try:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode):
                raise PathContainmentError(
                    f"Non-regular file disallowed at Slurm artifact path: {abs_path}"
                )
            return fd, st
        except BaseException:
            os.close(fd)
            raise

    def _unlink_contained_regular_dirfd_nofollow(self, raw_path: Path) -> None:
        """Unlink a regular file under `work_root` via `dir_fd` + `lstat` without TOCTOU."""
        raw_str = str(raw_path)
        if not raw_str or any(ch in raw_str for ch in ("\x00", "\n", "\r")):
            raise PathContainmentError(f"Invalid Slurm artifact path: {raw_path!r}")
        expanded = Path(os.path.expanduser(raw_str))
        if ".." in expanded.parts:
            raise PathContainmentError(
                f"Parent traversal '..' disallowed in Slurm artifact path: {raw_path!r}"
            )
        abs_root = Path(os.path.abspath(str(self._config.work_root.expanduser())))
        abs_path = Path(os.path.abspath(str(expanded)))
        if not abs_path.is_relative_to(abs_root) or abs_path == abs_root:
            raise PathContainmentError(
                f"Slurm artifact path escapes work_root: {raw_path!r}"
            )
        leaf_name = abs_path.name
        if not leaf_name or leaf_name in {".", ".."} or "/" in leaf_name or "\\" in leaf_name:
            raise PathContainmentError(
                f"Invalid leaf name in Slurm artifact path: {raw_path!r}"
            )
        try:
            parent_fd = open_dir_nofollow(abs_path.parent, create=False, anchor_root=abs_root)
        except FileNotFoundError:
            return
        try:
            try:
                st = os.lstat(leaf_name, dir_fd=parent_fd)
            except FileNotFoundError:
                return
            if stat.S_ISLNK(st.st_mode):
                raise SymlinkViolationError(
                    f"Symlink disallowed at Slurm artifact path: {abs_path}"
                )
            if stat.S_ISREG(st.st_mode):
                os.unlink(leaf_name, dir_fd=parent_fd)
        finally:
            os.close(parent_fd)

    def _read_exitcode_sentinel(self, ref: JobRef) -> int | None:
        raw_path = ref.state_path or ref.metadata.get("exitcode_path")
        if not isinstance(raw_path, str) or not raw_path:
            return None
        try:
            opened = self._open_contained_regular_dirfd_nofollow(Path(raw_path))
        except (OSError, PathContainmentError, SymlinkViolationError):
            return None
        if opened is None:
            return None
        fd, _ = opened
        try:
            raw = os.read(fd, 64).decode("utf-8", errors="replace").strip()
        finally:
            os.close(fd)
        if raw and (raw.isdigit() or (raw.startswith("-") and raw[1:].isdigit())):
            return int(raw)
        return None

    def _read_stderr_tail(self, ref: JobRef, max_bytes: int = 1024) -> str:
        raw_err = ref.metadata.get("stderr_path")
        if not isinstance(raw_err, str) or not raw_err:
            return ""
        try:
            opened = self._open_contained_regular_dirfd_nofollow(Path(raw_err))
        except (OSError, PathContainmentError, SymlinkViolationError):
            return ""
        if opened is None:
            return ""
        fd, st = opened
        try:
            if st.st_size > max_bytes:
                os.lseek(fd, st.st_size - max_bytes, os.SEEK_SET)
            return os.read(fd, max_bytes).decode("utf-8", errors="replace").strip()
        finally:
            os.close(fd)

    def _mark_job_terminal(self, ref: JobRef, slurm_job_id: str) -> None:
        with self._lock:
            active = self._lease_active_slurm_ids.get(ref.lease_id)
            if active is not None:
                active.discard(slurm_job_id)
        raw_id_path = ref.metadata.get("slurm_id_path")
        if isinstance(raw_id_path, str) and raw_id_path:
            with contextlib.suppress(OSError, PathContainmentError, SymlinkViolationError):
                self._unlink_contained_regular_dirfd_nofollow(Path(raw_id_path))

    def poll(self, ref: JobRef) -> JobStatus:
        """Poll Slurm job status via `squeue`, falling back to `sacct` and `.exitcode` sentinel."""
        slurm_job_id = str(ref.metadata.get("slurm_job_id") or "").strip()
        if not slurm_job_id or _SLURM_JOB_NUM_RE.fullmatch(slurm_job_id) is None:
            raise ConnectorError(
                f"JobRef {ref.job_id!r} missing valid numeric slurm_job_id", retryable=False
            )
        if self.is_stop_requested:
            return JobStatus(
                job_id=ref.job_id,
                state=JobState.CANCELLED,
                error="Slurm connector stop requested",
                metadata={"slurm_job_id": slurm_job_id},
            )

        now = datetime.now(UTC)

        # 1. Primary query: squeue -h -j <id> -o "%T|%R"
        squeue_ok = False
        squeue_bin = self._resolve_bin("squeue")
        if squeue_bin is not None:
            rc, out, _ = self._run_slurm_cmd(
                [squeue_bin, "-h", "-j", slurm_job_id, "-o", "%T|%R"]
            )
            if rc == 0:
                squeue_ok = True
                lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
                if lines:
                    raw_state, _, raw_reason = lines[0].partition("|")
                    reason = raw_reason.strip()
                    sentinel_rc = self._read_exitcode_sentinel(ref)
                    mapped, preempted = _map_slurm_state(raw_state, sentinel_rc)
                    if mapped == JobState.RUNNING:
                        with self._lock:
                            self._seen_running_jobs.add(ref.job_id)
                    if mapped in _TERMINAL_JOB_STATES:
                        self._mark_job_terminal(ref, slurm_job_id)
                        exit_code = sentinel_rc
                        if exit_code is None and mapped == JobState.SUCCEEDED:
                            exit_code = 0
                        err_msg: str | None = None
                        if mapped != JobState.SUCCEEDED:
                            err_tail = self._read_stderr_tail(ref)
                            err_msg = (
                                f"Slurm job {slurm_job_id} {raw_state.strip()}"
                                + (f" ({reason})" if reason else "")
                                + (f": {err_tail}" if err_tail else "")
                            )
                        return JobStatus(
                            job_id=ref.job_id,
                            state=mapped,
                            exit_code=exit_code,
                            finished_at=now,
                            heartbeat_at=now,
                            error=err_msg,
                            preempted=preempted,
                            metadata={
                                "slurm_job_id": slurm_job_id,
                                "slurm_state": raw_state.strip(),
                                "reason": reason,
                                "source": "squeue",
                            },
                        )
                    return JobStatus(
                        job_id=ref.job_id,
                        state=mapped,
                        heartbeat_at=now,
                        preempted=False,
                        metadata={
                            "slurm_job_id": slurm_job_id,
                            "slurm_state": raw_state.strip(),
                            "reason": reason,
                            "source": "squeue",
                        },
                    )

        # 2. Secondary fallback: sacct -n -P -j <id> --format=State,ExitCode
        sacct_bin = self._resolve_bin("sacct")
        if sacct_bin is not None:
            rc, out, _ = self._run_slurm_cmd(
                [sacct_bin, "-n", "-P", "-j", slurm_job_id, "--format=State,ExitCode"]
            )
            if rc == 0:
                lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
                if lines:
                    parts = lines[0].split("|")
                    raw_state = parts[0].strip()
                    raw_exit = parts[1].strip() if len(parts) > 1 else ""
                    exit_code = _parse_sacct_exit_code(raw_exit)
                    if exit_code is None:
                        exit_code = self._read_exitcode_sentinel(ref)
                    mapped, preempted = _map_slurm_state(raw_state, exit_code)
                    if mapped in _TERMINAL_JOB_STATES:
                        self._mark_job_terminal(ref, slurm_job_id)
                    err_msg = None
                    if mapped in _TERMINAL_JOB_STATES and mapped != JobState.SUCCEEDED:
                        err_tail = self._read_stderr_tail(ref)
                        err_msg = (
                            f"Slurm job {slurm_job_id} ended in state {raw_state} "
                            f"(exit_code={exit_code})"
                            + (f": {err_tail}" if err_tail else "")
                        )
                    return JobStatus(
                        job_id=ref.job_id,
                        state=mapped,
                        exit_code=exit_code,
                        finished_at=now if mapped in _TERMINAL_JOB_STATES else None,
                        heartbeat_at=now,
                        error=err_msg,
                        preempted=preempted,
                        metadata={
                            "slurm_job_id": slurm_job_id,
                            "slurm_state": raw_state,
                            "sacct_exit_code": raw_exit,
                            "source": "sacct",
                        },
                    )

        # 3. Final fallback: .exitcode sentinel file written atomically by run.sh
        sentinel_rc = self._read_exitcode_sentinel(ref)
        if sentinel_rc is not None:
            self._mark_job_terminal(ref, slurm_job_id)
            mapped = JobState.SUCCEEDED if sentinel_rc == 0 else JobState.FAILED
            err_msg = None
            if mapped != JobState.SUCCEEDED:
                err_tail = self._read_stderr_tail(ref)
                err_msg = f"Slurm job {slurm_job_id} exited with code {sentinel_rc}" + (
                    f": {err_tail}" if err_tail else ""
                )
            return JobStatus(
                job_id=ref.job_id,
                state=mapped,
                exit_code=sentinel_rc,
                finished_at=now,
                heartbeat_at=now,
                error=err_msg,
                metadata={"slurm_job_id": slurm_job_id, "source": "exitcode_sentinel"},
            )

        with self._lock:
            was_cancelled = ref.job_id in self._cancelled_jobs
            was_running = ref.job_id in self._seen_running_jobs
        if was_cancelled:
            self._mark_job_terminal(ref, slurm_job_id)
            return JobStatus(
                job_id=ref.job_id,
                state=JobState.CANCELLED,
                finished_at=now,
                heartbeat_at=now,
                error=f"Slurm job {slurm_job_id} was cancelled",
                metadata={"slurm_job_id": slurm_job_id, "source": "cancelled_tracker"},
            )
        if was_running:
            if not squeue_ok:
                # Transient slurmctld/squeue failure: keep job tracked & non-terminal so
                # teardown can still `scancel` it and subsequent polls can observe completion.
                return JobStatus(
                    job_id=ref.job_id,
                    state=JobState.RUNNING,
                    heartbeat_at=now,
                    metadata={
                        "slurm_job_id": slurm_job_id,
                        "source": "squeue_transient_error",
                    },
                )
            self._mark_job_terminal(ref, slurm_job_id)
            return JobStatus(
                job_id=ref.job_id,
                state=JobState.FAILED,
                finished_at=now,
                heartbeat_at=now,
                error=f"Slurm job {slurm_job_id} disappeared from queue without exitcode sentinel",
                metadata={"slurm_job_id": slurm_job_id, "source": "missing"},
            )
        return JobStatus(
            job_id=ref.job_id,
            state=JobState.PENDING,
            heartbeat_at=now,
            metadata={"slurm_job_id": slurm_job_id, "source": "pending_fallback"},
        )

    def tail_logs(
        self,
        ref: JobRef,
        *,
        offset: int = 0,
        max_bytes: int = 65536,
    ) -> tuple[bytes, int]:
        """Incrementally read Slurm stdout log at byte `offset` (`dir_fd` + `O_NOFOLLOW`)."""
        if offset < 0:
            raise ValueError(f"offset must be >= 0, got {offset}")
        if max_bytes < 0:
            raise ValueError(f"max_bytes must be >= 0, got {max_bytes}")
        if not ref.log_path:
            return b"", offset
        opened = self._open_contained_regular_dirfd_nofollow(Path(ref.log_path))
        if opened is None:
            return b"", offset
        fd, _ = opened
        try:
            os.lseek(fd, offset, os.SEEK_SET)
            data = os.read(fd, max_bytes) if max_bytes > 0 else b""
        finally:
            os.close(fd)
        return data, offset + len(data)

    def stage_out(
        self,
        handle: WorkerHandle,
        remote_src: str,
        local_dst: Path,
        *,
        anchor_root: Path | None = None,
    ) -> VerifiedManifest:
        """Safely copy (`O_NOFOLLOW`) and SHA-256 verify artifacts from lease dir to `local_dst`."""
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
            raise ConnectorCancelledError("Skipping post-cancel Slurm stage_out: stop requested")
        self._require_lease(handle.lease_id)

        src_path, _ = self._resolve_lease_subpath(handle, remote_src)
        if not os.path.lexists(src_path):
            raise FileNotFoundError(src_path)

        exclude_patterns = frozenset(f"*{sfx}" for sfx in ignore_suffixes if sfx)
        assert_no_symlinks(src_path, exclude_dirs=exclude_patterns)

        raw_dst = str(local_dst)
        if not raw_dst or any(ch in raw_dst for ch in ("\x00", "\n", "\r")):
            raise PathContainmentError(f"Invalid local destination path: {local_dst!r}")
        expanded_dst = Path(os.path.expanduser(raw_dst))
        if ".." in expanded_dst.parts:
            raise PathContainmentError(
                f"Parent traversal '..' disallowed in local_dst: {local_dst}"
            )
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

        if src_path.is_dir():
            expected_sha = hash_directory_tree(src_path, exclude_dirs=exclude_patterns)
            parent_fd = open_dir_nofollow(abs_dst.parent, create=True, anchor_root=anchor_root)
            os.close(parent_fd)
            staging = abs_dst.parent / f".stage_out_{uuid.uuid4().hex[:12]}"
            try:
                total_bytes, file_count = _copy_tree_safe(
                    src_path,
                    staging,
                    exclude_dirs=exclude_patterns,
                    anchor_root=anchor_root,
                )
                actual_sha = hash_directory_tree(staging)
                if actual_sha != expected_sha:
                    raise SyncIntegrityError(
                        f"Slurm stage_out directory SHA-256 mismatch: "
                        f"{actual_sha} != {expected_sha}"
                    )
                _atomic_replace_dir(staging, abs_dst, anchor_root=anchor_root)
            finally:
                if os.path.lexists(staging):
                    shutil.rmtree(staging, ignore_errors=True)
            out_local = local_dst
            out_sha = actual_sha
        elif src_path.is_file():
            total_bytes, expected_sha, _ = _sha256_regular_file(src_path)
            is_existing_dir = False
            if os.path.lexists(abs_dst) and abs_dst.is_dir():
                dir_fd = open_dir_nofollow(abs_dst, create=False, anchor_root=anchor_root)
                os.close(dir_fd)
                is_existing_dir = True
            target_file = abs_dst / src_path.name if is_existing_dir else abs_dst
            if os.path.islink(target_file):
                raise SymlinkViolationError(f"Destination file cannot be a symlink: {target_file}")
            atomic_replace_file_nofollow(src_path, target_file, anchor_root=anchor_root)
            _, actual_sha, _ = _sha256_regular_file(target_file)
            if actual_sha != expected_sha:
                raise SyncIntegrityError(
                    f"Slurm stage_out file SHA-256 mismatch: {actual_sha} != {expected_sha}"
                )
            file_count = 1
            out_local = target_file
            out_sha = actual_sha
        else:
            raise PathContainmentError(f"Unsupported non-regular source path: {src_path}")

        return VerifiedManifest(
            remote_path=str(src_path),
            local_path=out_local,
            sha256=out_sha,
            total_bytes=total_bytes,
            file_count=file_count,
            chunk_count=1,
            verified=True,
        )

    def heartbeat(self, handle: WorkerHandle) -> HeartbeatStatus:
        """Verify lease workspace exists without symlinks and Slurm scheduler tools are usable."""
        with self._lock:
            if handle.lease_id in self._terminated_leases:
                return HeartbeatStatus(
                    lease_id=handle.lease_id,
                    alive=False,
                    preempted=False,
                    gpu_shape=handle.gpu_shape,
                    burn_rate_per_hr=0.0,
                    message="Slurm lease terminated",
                )
        try:
            lease_dir = self._lease_dir_for_handle(handle)
            workspace_dir = assert_contained_within(lease_dir / "workspace", lease_dir)
            if not workspace_dir.is_dir() or os.path.islink(workspace_dir):
                return HeartbeatStatus(
                    lease_id=handle.lease_id,
                    alive=False,
                    preempted=False,
                    gpu_shape=handle.gpu_shape,
                    burn_rate_per_hr=0.0,
                    message=f"Slurm lease workspace missing: {workspace_dir}",
                )
            if self._resolve_bin("squeue") is None:
                return HeartbeatStatus(
                    lease_id=handle.lease_id,
                    alive=False,
                    preempted=False,
                    gpu_shape=handle.gpu_shape,
                    burn_rate_per_hr=0.0,
                    message="Slurm squeue binary unavailable",
                )
        except Exception as exc:
            return HeartbeatStatus(
                lease_id=handle.lease_id,
                alive=False,
                preempted=False,
                gpu_shape=handle.gpu_shape,
                burn_rate_per_hr=0.0,
                message=str(exc),
            )

        with self._lock:
            if (
                handle.lease_id not in self._terminated_leases
                and handle.lease_id not in self._leases
            ):
                self._leases[handle.lease_id] = handle
                self._lease_dirs[handle.lease_id] = lease_dir
                self._lease_jobs.setdefault(handle.lease_id, [])
                self._lease_active_slurm_ids.setdefault(handle.lease_id, set())

        return HeartbeatStatus(
            lease_id=handle.lease_id,
            alive=True,
            preempted=False,
            gpu_shape=handle.gpu_shape,
            burn_rate_per_hr=0.0,
            message="slurm worker ready",
        )

    def _scancel_ids(
        self, slurm_job_ids: Sequence[str], *, allow_during_stop: bool = True
    ) -> tuple[int, bool]:
        valid_ids = [
            jid for jid in sorted(set(slurm_job_ids)) if _SLURM_JOB_NUM_RE.fullmatch(jid)
        ]
        if not valid_ids:
            return 0, True
        scancel_bin = self._resolve_bin("scancel")
        if scancel_bin is None:
            return 0, False
        rc, _, _ = self._run_slurm_cmd(
            [scancel_bin, *valid_ids],
            allow_during_stop=allow_during_stop,
            timeout_s=min(30.0, float(self._config.command_timeout_s)),
        )
        if rc != 0:
            return 0, False
        return len(valid_ids), True

    def cancel_job(self, ref: JobRef) -> None:
        """Cancel a single submitted Slurm job via `scancel`, preserving state if it fails."""
        slurm_job_id = str(ref.metadata.get("slurm_job_id") or "").strip()
        if slurm_job_id:
            _, ok = self._scancel_ids([slurm_job_id], allow_during_stop=True)
            if ok:
                with self._lock:
                    self._cancelled_jobs.add(ref.job_id)
                self._mark_job_terminal(ref, slurm_job_id)
        else:
            with self._lock:
                self._cancelled_jobs.add(ref.job_id)

    def _scan_persisted_slurm_ids(
        self,
        handle: WorkerHandle,
        *,
        clear: bool = False,
        only_ids: frozenset[str] | None = None,
    ) -> list[str]:
        """Scan `<lease_dir>/jobs/*/slurm_job_id` (`dir_fd` + `O_NOFOLLOW`) for crash recovery."""
        try:
            lease_dir = self._lease_dir_for_handle(handle)
        except Exception:
            return []
        jobs_dir = lease_dir / "jobs"
        found: list[str] = []
        with contextlib.suppress(OSError, PathContainmentError, SymlinkViolationError):
            jfd = open_dir_nofollow(jobs_dir, create=False, anchor_root=lease_dir)
            try:
                entries = sorted(os.scandir(jfd), key=lambda e: e.name)
                for entry in entries:
                    if entry.is_symlink() or not entry.is_dir(follow_symlinks=False):
                        continue
                    id_file = jobs_dir / entry.name / "slurm_job_id"
                    try:
                        opened = self._open_contained_regular_dirfd_nofollow(id_file)
                    except (OSError, SymlinkViolationError, PathContainmentError):
                        continue
                    if opened is None:
                        continue
                    fd, _ = opened
                    try:
                        raw = os.read(fd, 64).decode("utf-8", errors="replace").strip()
                    finally:
                        os.close(fd)
                    valid = _SLURM_JOB_NUM_RE.fullmatch(raw) is not None
                    if valid:
                        found.append(raw)
                    if clear and (only_ids is None or (valid and raw in only_ids)):
                        with contextlib.suppress(OSError):
                            entry_fd = os.open(
                                entry.name,
                                os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                                dir_fd=jfd,
                            )
                            try:
                                st = os.lstat("slurm_job_id", dir_fd=entry_fd)
                                if stat.S_ISREG(st.st_mode):
                                    os.unlink("slurm_job_id", dir_fd=entry_fd)
                            finally:
                                os.close(entry_fd)
            finally:
                os.close(jfd)
        return found

    def clean_remote_pgids(
        self, handle: WorkerHandle, *, allow_during_stop: bool = False
    ) -> int:
        """Cancel all active (and crash-persisted) Slurm job IDs for `handle.lease_id`."""
        with self._lock:
            in_mem_ids = set(self._lease_active_slurm_ids.get(handle.lease_id, set()))
            job_ids_snapshot = list(self._lease_jobs.get(handle.lease_id, ()))
        persisted_ids = self._scan_persisted_slurm_ids(handle, clear=False)
        all_ids = sorted(in_mem_ids | set(persisted_ids))
        cancelled, ok = self._scancel_ids(all_ids, allow_during_stop=allow_during_stop)
        if ok:
            with self._lock:
                active = self._lease_active_slurm_ids.get(handle.lease_id)
                if active is not None:
                    active.difference_update(all_ids)
                for jid in job_ids_snapshot:
                    self._cancelled_jobs.add(jid)
            if persisted_ids:
                self._scan_persisted_slurm_ids(
                    handle, clear=True, only_ids=frozenset(all_ids)
                )
        return cancelled

    def request_stop(self, *, grace_s: float = 3.0) -> int:
        """Stop mirror workers, `scancel` all active & persisted Slurm jobs, and kill procs."""
        with self._lock:
            mirror_lists = list(self._mirror_workers.values())
            leases_snapshot = list(self._leases.values())
            in_mem_ids_by_lease: dict[str, set[str]] = {
                lease_id: set(id_set)
                for lease_id, id_set in self._lease_active_slurm_ids.items()
            }
            jobs_by_lease: dict[str, list[str]] = {
                lease_id: list(jids)
                for lease_id, jids in self._lease_jobs.items()
            }

        for workers in mirror_lists:
            for worker in workers:
                worker.stop(timeout_s=1.0)

        all_ids_set: set[str] = set()
        for id_set in in_mem_ids_by_lease.values():
            all_ids_set.update(id_set)
        persisted_by_lease: dict[str, list[str]] = {}
        for handle in leases_snapshot:
            pids = self._scan_persisted_slurm_ids(handle, clear=False)
            if pids:
                persisted_by_lease[handle.lease_id] = pids
                all_ids_set.update(pids)
        all_ids = sorted(all_ids_set)

        cancelled = 0
        scancel_ok = False
        with contextlib.suppress(Exception):
            cancelled, scancel_ok = self._scancel_ids(all_ids, allow_during_stop=True)

        if scancel_ok:
            with self._lock:
                for lease_id, id_set in in_mem_ids_by_lease.items():
                    active = self._lease_active_slurm_ids.get(lease_id)
                    if active is not None:
                        active.difference_update(id_set)
                for jids in jobs_by_lease.values():
                    for jid in jids:
                        self._cancelled_jobs.add(jid)
            cancel_set = frozenset(all_ids)
            for handle in leases_snapshot:
                if handle.lease_id in persisted_by_lease:
                    self._scan_persisted_slurm_ids(
                        handle, clear=True, only_ids=cancel_set
                    )

        killed = self._registry.request_stop(grace_s=grace_s)
        return cancelled + killed

    def terminate(self, handle: WorkerHandle) -> None:
        """Stop mirror workers, cancel active Slurm jobs on the lease, and untrack the lease."""
        with self._lock:
            workers = self._mirror_workers.pop(handle.lease_id, [])
        for worker in workers:
            worker.stop(timeout_s=2.0)

        with contextlib.suppress(Exception):
            self.clean_remote_pgids(handle, allow_during_stop=True)

        with self._lock:
            self._leases.pop(handle.lease_id, None)
            self._lease_dirs.pop(handle.lease_id, None)
            self._terminated_leases.add(handle.lease_id)
            self._lease_jobs.pop(handle.lease_id, None)
            self._lease_active_slurm_ids.pop(handle.lease_id, None)
            for key in [k for k in self._staged_cache if k[0] == handle.lease_id]:
                self._staged_cache.pop(key, None)

    def list_leases(self) -> list[WorkerHandle]:
        with self._lock:
            return list(self._leases.values())

    def prepare_isolated_eval_dir(self, handle: WorkerHandle, eval_id: int | str) -> str:
        """Create an isolated `0o700` evaluation directory under `<lease_dir>/eval_runs/`."""
        _, lease_dir = self._require_lease(handle.lease_id)
        safe_eval_id = _validate_id(str(eval_id), label="eval_id", pattern=_SLURM_EVAL_ID_RE)
        eval_runs_dir = assert_contained_within(lease_dir / "eval_runs", lease_dir)
        _ensure_dir_0700(eval_runs_dir, anchor_root=lease_dir)

        eval_dir = assert_contained_within(
            eval_runs_dir / f"eval_{safe_eval_id}_{uuid.uuid4().hex[:8]}",
            eval_runs_dir,
        )
        _ensure_dir_0700(eval_dir, anchor_root=eval_runs_dir)
        return str(eval_dir)

    def remove_remote_dir(self, handle: WorkerHandle, remote_dir: str) -> None:
        """Containment-checked `O_NOFOLLOW` recursive removal within the lease directory."""
        if not remote_dir or any(ch in remote_dir for ch in ("\x00", "\n", "\r")):
            raise PathContainmentError(f"Invalid directory path for removal: {remote_dir!r}")
        cand = Path(remote_dir)
        if ".." in cand.parts:
            raise PathContainmentError(f"Parent traversal '..' disallowed: {remote_dir!r}")

        lease_dir = self._lease_dir_for_handle(handle)
        if os.path.islink(cand):
            raise SymlinkViolationError(f"Symlink disallowed for removal: {remote_dir}")
        lexical_cand = (
            Path(os.path.abspath(str(lease_dir / cand)))
            if not cand.is_absolute()
            else Path(os.path.abspath(str(cand)))
        )
        resolved_lease = lease_dir.resolve()
        protected_roots = {
            self._config.work_root.resolve(),
            resolved_lease,
            (resolved_lease / "workspace"),
            (resolved_lease / "eval_runs"),
            (resolved_lease / "jobs"),
            (resolved_lease / "logs"),
        }
        if lexical_cand in protected_roots:
            raise ValueError(f"Refusing to remove protected Slurm lease root: {lexical_cand}")
        if not lexical_cand.is_relative_to(resolved_lease):
            raise PathContainmentError(
                f"Directory {remote_dir!r} escapes Slurm lease root {lease_dir}"
            )
        parent_fd = open_dir_nofollow(lexical_cand.parent, create=False, anchor_root=lease_dir)
        try:
            resolved = assert_contained_within(lexical_cand, lease_dir)
            if resolved in protected_roots:
                raise ValueError(f"Refusing to remove protected Slurm lease root: {resolved}")
            try:
                st = os.lstat(resolved.name, dir_fd=parent_fd)
            except FileNotFoundError:
                return
            if stat.S_ISLNK(st.st_mode):
                raise SymlinkViolationError(f"Symlink disallowed for removal: {remote_dir}")
            _rmtree_dir_fd_nofollow(parent_fd, resolved.name, label=str(resolved))
        finally:
            os.close(parent_fd)

    def probe_remote_checkpoints(
        self, handle: WorkerHandle, remote_checkpoint_dir: str
    ) -> RemoteCheckpointProbe | None:
        """Probe checkpoint directory fingerprint inside the lease while ignoring `.tmp`/`.part`."""
        self._require_lease(handle.lease_id)
        ckpt_path, _ = self._resolve_lease_subpath(handle, remote_checkpoint_dir)
        return probe_checkpoint_directory(ckpt_path, ignore_suffixes=DEFAULT_IGNORE_SUFFIXES)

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
        """Create a periodic `CheckpointMirrorWorker` mirroring checkpoints off the Slurm lease."""
        eff_interval = float(interval_s or self._config.checkpoint_sync_interval_s)
        eff_keep = int(keep_last or self._config.checkpoint_mirror_keep_last)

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


__all__ = [
    "DEFAULT_SLURM_CPUS_PER_TASK",
    "DEFAULT_SLURM_MEM",
    "DEFAULT_SLURM_TIME_LIMIT",
    "SLURM_GPU_CATALOG",
    "SlurmConfig",
    "SlurmConnector",
    "parse_slurm_gpu_shape",
    "resolve_slurm_gres",
]
