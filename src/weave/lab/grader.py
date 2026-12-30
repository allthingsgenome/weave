"""Blinded Zone 3 & tiered remote GPU evaluator with isolated `python -I` host scoring."""

from __future__ import annotations

import concurrent.futures
import contextlib
import json
import logging
import math
import os
import posixpath
import queue
import re
import shutil
import stat
import subprocess
import sys
import threading
import time
import uuid
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Literal, Protocol, cast, runtime_checkable

import numpy as np
import pandas as pd

from weave.connectors.base import (
    ComputeConnector,
    ConnectorCancelledError,
    JobSpec,
    JobState,
    JobStatus,
    WorkerHandle,
    resolve_connector_gpu_catalog,
)
from weave.lab.db import BudgetExceededError, GlobalLeaseDB
from weave.lab.ensemble import EnsembleSpec
from weave.lab.leases import LeaseManager
from weave.lab.ledger import LedgerStore, redact_eval_receipt
from weave.lab.workspace import ENV_LOCKFILE_NAMES, EvalArchiveManifest, WorkspaceManager
from weave.paths import (
    LabPaths,
    PathContainmentError,
    SymlinkViolationError,
    assert_contained_within,
    assert_no_symlinks,
    atomic_replace_file_nofollow,
    atomic_write_text,
    copy_tree_nofollow,
    hash_directory_tree,
    validate_branch_id,
)
from weave.sandbox import MountSpec, SandboxBackend, SandboxSpec
from weave.tasks.base import (
    EvalReport,
    PreparedSplitFiles,
    TaskSpec,
    resolve_metric_direction,
    sanitize_json_numbers,
)
from weave.tasks.stats import (
    ThresholdoutState,
    apply_ladder_feedback,
    apply_thresholdout_feedback,
    safe_finite_float,
)
from weave.types import (
    HIGH_BURN_GPU_SHAPES,
    HIGH_BURN_RATE_THRESHOLD,
    CampaignPolicy,
    EvalIsolationMode,
    EvalReceipt,
    FeedbackMode,
    LeaseState,
    ResourceSpec,
    canonical_json,
    check_eval_limits,
    has_limit_violation,
    has_resource_limit_violation,
    normalize_gpu_shape,
    parse_gpu_pool,
    strip_metric_limit_flags,
)

logger = logging.getLogger(__name__)

_TERMINAL_JOB_STATES = frozenset(
    {
        JobState.SUCCEEDED,
        JobState.FAILED,
        JobState.PREEMPTED,
        JobState.CANCELLED,
    }
)
_SUITE_NAME_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_CROSS_LAB_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


def _validate_suite_name(suite_name: str) -> str:
    """Validate an OOD suite name against safe filename characters, rejecting `.`/`..`."""
    if (
        not isinstance(suite_name, str)
        or suite_name in {".", ".."}
        or not _SUITE_NAME_RE.fullmatch(suite_name)
    ):
        raise ValueError(
            f"Invalid OOD suite_name {suite_name!r}: must match {_SUITE_NAME_RE.pattern} "
            "and not be '.' or '..'"
        )
    return suite_name


def _validate_safe_lab_id(raw_lab_id: Any, *, label: str = "source_lab_id") -> str:
    """Strictly validate a cross-lab ID, rejecting path separators, `..`, NUL, and bad chars."""
    if not isinstance(raw_lab_id, str) or not raw_lab_id:
        raise ValueError(f"Invalid {label} {raw_lab_id!r}: must be a non-empty string")
    if (
        "\x00" in raw_lab_id
        or "/" in raw_lab_id
        or "\\" in raw_lab_id
        or ".." in raw_lab_id
        or raw_lab_id in {".", ".."}
        or not _CROSS_LAB_ID_RE.fullmatch(raw_lab_id)
    ):
        raise ValueError(
            f"Invalid {label} {raw_lab_id!r}: must match {_CROSS_LAB_ID_RE.pattern} "
            "and must not contain path separators, '..', or NUL bytes"
        )
    return raw_lab_id


def _resolve_validated_lab_paths(
    base_paths: LabPaths,
    target_lab_id: str,
    *,
    label: str = "source_lab_id",
) -> LabPaths:
    """Resolve `LabPaths` for a validated cross-island `target_lab_id` without following links."""
    safe_id = _validate_safe_lab_id(target_lab_id, label=label)
    weave_home = base_paths.catalog_dir.parent
    labs_root = weave_home / "labs"
    if os.path.islink(weave_home) or os.path.islink(labs_root):
        raise SymlinkViolationError(f"Symlink disallowed in labs root: {labs_root}")
    raw_lab_home = labs_root / safe_id
    if os.path.islink(raw_lab_home):
        raise SymlinkViolationError(f"Symlink disallowed at lab_home: {raw_lab_home}")
    resolved_paths = LabPaths.for_lab(safe_id, weave_home=weave_home)
    assert_contained_within(resolved_paths.lab_home, labs_root)
    if os.path.islink(resolved_paths.archive_dir):
        raise SymlinkViolationError(
            f"Symlink disallowed at archive_dir: {resolved_paths.archive_dir}"
        )
    return resolved_paths


def _make_replay_eval_tag(key: str, eval_id: int, run_idx: int) -> str:
    """Build a POSIX/Slurm-safe eval tag preserving `ood{eval_id}` for single-lab replays."""
    if key == str(eval_id):
        return f"ood{eval_id}"
    safe = re.sub(r"[^A-Za-z0-9_-]+", "_", key).strip("_")[:48]
    return f"ood_{safe or f'{run_idx:03d}'}"


def _make_replay_scratch_dirname(key: str, eval_id: int, run_idx: int) -> str:
    """Build a collision-free member scratch directory name for `key`."""
    if key == str(eval_id):
        return f"member_{eval_id:04d}"
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", key).strip("_")[:48] or f"eval_{eval_id:04d}"
    return f"member_{run_idx:03d}_{safe}"

_REMOTE_ENV_BOOTSTRAP_SCRIPT = """from __future__ import annotations

import argparse
import importlib.metadata
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

_BARE_PKG_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


def _requirements_need_install(req_file: Path) -> bool:
    lines = [
        ln.strip()
        for ln in req_file.read_text(encoding="utf-8").splitlines()
        if ln.strip() and not ln.strip().startswith("#")
    ]
    if not lines:
        return False
    for line in lines:
        if not _BARE_PKG_RE.fullmatch(line):
            return True
        try:
            importlib.metadata.distribution(line)
        except importlib.metadata.PackageNotFoundError:
            return True
    return False


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--env-dir", type=Path, required=True)
    parser.add_argument("--env-sha", type=str, required=True)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("cmd", nargs=argparse.REMAINDER)
    args = parser.parse_args()

    cmd = list(args.cmd)
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        sys.stderr.write("Missing predict command after '--'\\n")
        return 2

    cache_dir = args.cache_root / args.env_sha
    ready_marker = cache_dir / ".ready"
    site_dir = cache_dir / "site"
    pixi_dir = cache_dir / "pixi_proj"
    pixi_python = pixi_dir / ".pixi" / "envs" / "default" / "bin" / "python"

    if not ready_marker.is_file():
        cache_dir.mkdir(parents=True, exist_ok=True)
        pixi_lock = args.env_dir / "pixi.lock"
        pixi_toml = args.env_dir / "pixi.toml"
        colab_req = args.env_dir / "colab_requirements.txt"
        std_req = args.env_dir / "requirements.txt"

        if pixi_lock.is_file() and pixi_toml.is_file() and shutil.which("pixi"):
            pixi_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(pixi_toml, pixi_dir / "pixi.toml")
            shutil.copy2(pixi_lock, pixi_dir / "pixi.lock")
            res = subprocess.run(
                ["pixi", "install", "--frozen", "--manifest-path", str(pixi_dir / "pixi.toml")],
                check=False,
            )
            if res.returncode != 0:
                return int(res.returncode)
        elif colab_req.is_file() or std_req.is_file():
            req_file = colab_req if colab_req.is_file() else std_req
            if _requirements_need_install(req_file):
                site_dir.mkdir(parents=True, exist_ok=True)
                res = subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "pip",
                        "install",
                        "-q",
                        "--target",
                        str(site_dir),
                        "-r",
                        str(req_file),
                    ],
                    check=False,
                )
                if res.returncode != 0:
                    return int(res.returncode)
        ready_marker.write_text(args.env_sha + "\\n", encoding="utf-8")

    child_env = os.environ.copy()
    if site_dir.is_dir():
        existing_py = child_env.get("PYTHONPATH", "")
        child_env["PYTHONPATH"] = (
            f"{site_dir}{os.pathsep}{existing_py}" if existing_py else str(site_dir)
        )

    python_bin = str(pixi_python) if pixi_python.is_file() else sys.executable
    proc = subprocess.run([python_bin, *cmd], env=child_env, check=False)
    return int(proc.returncode)


if __name__ == "__main__":
    raise SystemExit(main())
"""


class GraderError(RuntimeError):
    """Base error for blinded evaluation, policy integrity, and host scoring failures."""


class EvalLimitExceededError(GraderError):
    """Raised fail-closed when an evaluation request exceeds campaign or baseline caps."""


class PolicyIntegrityError(GraderError):
    """Raised fail-closed when host `policy.json` / `policy.sha256` verification fails."""


class PredictionExecutionError(GraderError):
    """Raised when `predict.py` fails, times out, or produces missing outputs."""


class PredictionValidationError(GraderError, ValueError):
    """Raised when prediction inputs/outputs fail strict schema or mode requirements."""


@runtime_checkable
class RemoteEvalConnector(Protocol):
    """Optional structural protocol for remote connectors supporting isolated eval hygiene."""

    def clean_remote_pgids(self, handle: WorkerHandle) -> int: ...

    def prepare_isolated_eval_dir(self, handle: WorkerHandle, eval_id: int | str) -> str: ...

    def remove_remote_dir(self, handle: WorkerHandle, remote_dir: str) -> None: ...


@dataclass(frozen=True)
class EvalRequest:
    """Typed validation evaluation request routed through the host broker to `BlindedGrader`."""

    phase: str = "research"
    checkpoint: str | None = None
    preds: str | None = None
    backend: str = "local"
    gpu: str | None = None
    gpu_pool: list[str] | None = None
    acquire_timeout_s: float | None = None
    oof_score: float | None = None
    separate_eval_vm: bool = False
    branch_id: str | None = None
    round_id: int | None = None
    worktree_dir: Path | None = None
    workspace: WorkspaceManager | None = None
    branch_round_eval_cap: int | None = None
    max_lease_budget: float | None = None

    def __post_init__(self) -> None:
        if self.phase not in {"baseline", "research"}:
            raise ValueError(
                f"EvalRequest.phase must be 'baseline' or 'research', got {self.phase!r}"
            )
        if not self.backend or not isinstance(self.backend, str):
            raise ValueError(f"EvalRequest.backend must be a non-empty string: {self.backend!r}")
        if self.oof_score is not None and not math.isfinite(self.oof_score):
            raise ValueError(f"EvalRequest.oof_score must be finite, got {self.oof_score!r}")
        if self.branch_id is not None:
            object.__setattr__(self, "branch_id", validate_branch_id(self.branch_id))
        if self.round_id is not None and (
            isinstance(self.round_id, bool)
            or not isinstance(self.round_id, int)
            or self.round_id < 0
        ):
            raise ValueError(
                f"EvalRequest.round_id must be a non-negative int or None, got {self.round_id!r}"
            )
        if self.branch_round_eval_cap is not None and (
            isinstance(self.branch_round_eval_cap, bool)
            or not isinstance(self.branch_round_eval_cap, int)
            or self.branch_round_eval_cap < 0
        ):
            raise ValueError(
                "EvalRequest.branch_round_eval_cap must be a non-negative int or None, "
                f"got {self.branch_round_eval_cap!r}"
            )
        if self.max_lease_budget is not None:
            if (
                isinstance(self.max_lease_budget, bool)
                or not isinstance(self.max_lease_budget, (int, float))
                or not math.isfinite(float(self.max_lease_budget))
                or float(self.max_lease_budget) < 0.0
            ):
                raise ValueError(
                    "EvalRequest.max_lease_budget must be a non-negative finite number or None, "
                    f"got {self.max_lease_budget!r}"
                )
            object.__setattr__(self, "max_lease_budget", float(self.max_lease_budget))
        if (
            self.branch_id is not None
            and self.workspace is not None
            and self.workspace.branch_id is not None
            and self.workspace.branch_id != self.branch_id
        ):
            raise ValueError(
                f"EvalRequest.branch_id {self.branch_id!r} conflicts with "
                f"workspace.branch_id {self.workspace.branch_id!r}"
            )
        object.__setattr__(self, "gpu", normalize_gpu_shape(self.gpu))
        if self.gpu_pool is not None:
            norm_pool = parse_gpu_pool(self.gpu_pool)
            if not norm_pool:
                raise ValueError("EvalRequest.gpu_pool must not be empty")
            object.__setattr__(self, "gpu_pool", norm_pool)
        if self.acquire_timeout_s is not None:
            if (
                isinstance(self.acquire_timeout_s, bool)
                or not isinstance(self.acquire_timeout_s, (int, float))
                or not math.isfinite(float(self.acquire_timeout_s))
                or float(self.acquire_timeout_s) < 0.0
            ):
                raise ValueError(
                    "EvalRequest.acquire_timeout_s must be finite and >= 0, "
                    f"got {self.acquire_timeout_s!r}"
                )
            object.__setattr__(self, "acquire_timeout_s", float(self.acquire_timeout_s))


def _validate_remote_posix_path(remote_path: str) -> str:
    """Validate a remote POSIX path, rejecting NUL/control chars, backslashes, and `..`."""
    if not isinstance(remote_path, str) or not remote_path.strip():
        raise PathContainmentError(f"Remote path must be non-empty: {remote_path!r}")
    if any(ch in remote_path for ch in ("\x00", "\n", "\r", "\\")):
        raise PathContainmentError(f"Illegal control character in remote path: {remote_path!r}")
    parts = PurePosixPath(remote_path).parts
    if ".." in parts:
        raise PathContainmentError(f"Path traversal disallowed in remote path: {remote_path!r}")
    normalized = posixpath.normpath(remote_path)
    if normalized.startswith("//"):
        normalized = "/" + normalized.lstrip("/")
    if normalized in {".", ".."} or normalized.startswith("../"):
        raise PathContainmentError(f"Illegal normalized remote path: {remote_path!r}")
    return normalized


def _allowed_branch_remote_prefixes(handle: WorkerHandle, branch_id: str) -> tuple[str, ...]:
    """Return canonical allowed remote POSIX prefixes for `(handle, branch_id)`."""
    safe_branch = validate_branch_id(branch_id)
    prefixes: list[str] = []
    raw_meta_wd = handle.metadata.get("remote_workdir")
    if isinstance(raw_meta_wd, str) and raw_meta_wd.strip():
        meta_wd = _validate_remote_posix_path(raw_meta_wd.strip()).rstrip("/")
        if meta_wd and meta_wd != "/":
            prefixes.append(meta_wd)
    base_wd = _validate_remote_posix_path(handle.work_dir).rstrip("/")
    if base_wd and base_wd != "/":
        if PurePosixPath(base_wd).name == safe_branch:
            prefixes.append(base_wd)
        prefixes.append(_validate_remote_posix_path(posixpath.join(base_wd, safe_branch)))
        prefixes.append(
            _validate_remote_posix_path(posixpath.join(base_wd, "branches", safe_branch))
        )
    deduped: list[str] = []
    for pref in prefixes:
        clean = pref.rstrip("/")
        if clean and clean != "/" and clean not in deduped:
            deduped.append(clean)
    return tuple(deduped)


def _resolve_branch_remote_checkpoint_path(
    remote_path: str,
    *,
    handle: WorkerHandle,
    branch_id: str,
) -> str:
    """Resolve and strictly contain a branch `remote:` checkpoint inside branch remote workdir."""
    norm = _validate_remote_posix_path(remote_path)
    allowed = _allowed_branch_remote_prefixes(handle, branch_id)
    if not allowed:
        raise PathContainmentError(
            f"Unable to determine allowed remote prefix for branch {branch_id!r}"
        )
    default_base = allowed[0]
    if norm == "/workspace":
        resolved = default_base
    elif norm.startswith("/workspace/"):
        rel = norm.removeprefix("/workspace/")
        resolved = _validate_remote_posix_path(posixpath.join(default_base, rel))
    elif not norm.startswith("/"):
        resolved = _validate_remote_posix_path(posixpath.join(default_base, norm))
    else:
        resolved = norm

    for prefix in allowed:
        if resolved == prefix or resolved.startswith(prefix + "/"):
            return resolved
    raise PathContainmentError(
        f"Remote checkpoint path {remote_path!r} escapes allowed branch {branch_id!r} "
        f"remote prefix(es): {list(allowed)}"
    )


def _preflight_branch_remote_checkpoint_path(
    remote_path: str,
    *,
    branch_id: str,
    existing_warm: WorkerHandle | None,
) -> None:
    """Reject cross-branch `remote:` checkpoints upfront before snapshotting or provisioning."""
    safe_branch = validate_branch_id(branch_id)
    if existing_warm is not None:
        _resolve_branch_remote_checkpoint_path(
            remote_path,
            handle=existing_warm,
            branch_id=safe_branch,
        )
        return
    norm = _validate_remote_posix_path(remote_path)
    if norm == "/content/weave" or norm.startswith("/content/weave/"):
        allowed = (
            f"/content/weave/{safe_branch}",
            f"/content/weave/branches/{safe_branch}",
        )
        if not any(norm == p or norm.startswith(p + "/") for p in allowed):
            raise PathContainmentError(
                f"Remote checkpoint path {remote_path!r} escapes allowed branch {safe_branch!r} "
                f"remote prefix(es): {list(allowed)}"
            )


def _resolve_single_branch_remote_checkpoint_path(
    remote_path: str,
    *,
    handle: WorkerHandle,
) -> str:
    """Resolve relative or `/workspace`-prefixed `remote:` paths against `handle.work_dir`."""
    norm = _validate_remote_posix_path(remote_path)
    base_wd = _validate_remote_posix_path(handle.work_dir).rstrip("/")
    if not base_wd:
        base_wd = "/"
    if norm == "/workspace":
        return base_wd
    if norm.startswith("/workspace/"):
        rel = norm.removeprefix("/workspace/")
        return _validate_remote_posix_path(posixpath.join(base_wd, rel))
    if not norm.startswith("/"):
        return _validate_remote_posix_path(posixpath.join(base_wd, norm))
    return norm


def _resolve_worktree_artifact_no_symlinks(raw_path: str | Path, worktree_root: Path) -> Path:
    """Validate containment inside `worktree_root` and reject any symlink component or leaf."""
    root = worktree_root.expanduser().resolve()
    raw_str = str(raw_path).strip()
    if not raw_str or any(ch in raw_str for ch in ("\x00", "\n", "\r")):
        raise PathContainmentError(f"Invalid artifact path: {raw_path!r}")

    candidate = Path(raw_str).expanduser()
    lexical = (
        Path(os.path.abspath(str(candidate)))
        if candidate.is_absolute()
        else Path(os.path.abspath(str(root / candidate)))
    )
    if not lexical.is_relative_to(root):
        raise PathContainmentError(f"Artifact path {raw_path!r} escapes worktree root {root}")

    # Check every lexical component from root -> target for symlinks BEFORE calling resolve().
    rel_parts = lexical.relative_to(root).parts
    cur = root
    for part in rel_parts:
        cur = cur / part
        if os.path.islink(cur):
            raise SymlinkViolationError(f"Symlink disallowed in artifact path: {cur}")

    resolved = assert_contained_within(lexical, root)
    if not os.path.lexists(resolved):
        raise FileNotFoundError(f"Artifact path not found: {resolved}")
    assert_no_symlinks(resolved)
    return resolved


def _copy_regular_file_nofollow(
    src: Path,
    dst: Path,
    *,
    mode: int | None = None,
) -> None:
    """Atomically copy a regular file with `dir_fd`-anchored `O_NOFOLLOW` operations."""
    atomic_replace_file_nofollow(src, dst, mode=mode)


def _copy_tree_or_file_nofollow(src: Path, dst: Path) -> Path:
    """Copy a file or directory tree via `dir_fd`-anchored `O_NOFOLLOW` operations."""
    if os.path.islink(src):
        raise SymlinkViolationError(f"Symlink disallowed on copy: {src}")
    st = os.lstat(src)
    if stat.S_ISLNK(st.st_mode):
        raise SymlinkViolationError(f"Symlink disallowed on copy: {src}")
    if stat.S_ISREG(st.st_mode):
        atomic_replace_file_nofollow(src, dst)
        return dst
    if stat.S_ISDIR(st.st_mode):
        copy_tree_nofollow(src, dst)
        return dst
    raise PathContainmentError(f"Unsupported artifact file type: {src}")


def _compute_size_mb(
    path: Path | None,
    *,
    exclude_dirs: frozenset[str] = frozenset({".git"}),
) -> float:
    """Return total byte size in MiB for a regular file or directory tree."""
    if path is None or not path.exists():
        return 0.0
    if os.path.islink(path):
        raise SymlinkViolationError(f"Symlink disallowed in checkpoint: {path}")
    if path.is_file():
        return float(path.lstat().st_size) / (1024.0 * 1024.0)
    total_bytes = 0
    for dirpath, dirnames, filenames in os.walk(path, followlinks=False):
        cur = Path(dirpath)
        kept_dirs: list[str] = []
        for dname in dirnames:
            dpath = cur / dname
            if os.path.islink(dpath):
                raise SymlinkViolationError(f"Symlink disallowed in checkpoint: {dpath}")
            if dname in exclude_dirs:
                continue
            kept_dirs.append(dname)
        dirnames[:] = kept_dirs
        for fname in filenames:
            fpath = cur / fname
            if os.path.islink(fpath):
                raise SymlinkViolationError(f"Symlink disallowed in checkpoint: {fpath}")
            total_bytes += fpath.lstat().st_size
    return float(total_bytes) / (1024.0 * 1024.0)


def _compute_bundle_size_mb(
    code_snapshot_dir: Path | None,
    ckpt_src: Path | None,
) -> float:
    """Return combined MiB size of `code_snapshot_dir` + `ckpt_src` without double-counting."""
    has_code = code_snapshot_dir is not None and code_snapshot_dir.exists()
    has_ckpt = ckpt_src is not None and ckpt_src.exists()
    if has_code and has_ckpt:
        assert code_snapshot_dir is not None and ckpt_src is not None
        code_res = code_snapshot_dir.expanduser().resolve()
        ckpt_res = ckpt_src.expanduser().resolve()
        if ckpt_res == code_res or ckpt_res.is_relative_to(code_res):
            return _compute_size_mb(code_snapshot_dir)
        if code_res.is_relative_to(ckpt_res):
            return _compute_size_mb(ckpt_src)
        return _compute_size_mb(code_snapshot_dir) + _compute_size_mb(ckpt_src)
    if has_code:
        return _compute_size_mb(code_snapshot_dir)
    return _compute_size_mb(ckpt_src)


def _load_tabular(path: Path) -> pd.DataFrame:
    """Load Parquet, CSV, or TSV tabular file while rejecting symlinks."""
    if os.path.islink(path):
        raise SymlinkViolationError(f"Symlink disallowed on tabular load: {path}")
    if not path.exists():
        raise FileNotFoundError(f"Tabular file not found: {path}")
    st = os.lstat(path)
    if not stat.S_ISREG(st.st_mode):
        raise PredictionValidationError(f"Expected regular file for tabular data: {path}")

    suffixes = [s.lower() for s in path.suffixes]
    if not suffixes:
        raise PredictionValidationError(f"Cannot infer tabular format without extension: {path}")
    last = suffixes[-1]
    prev = suffixes[-2] if len(suffixes) >= 2 else ""

    try:
        if last in {".parquet", ".pq"}:
            return pd.read_parquet(path)
        if last in {".tsv", ".txt"} or (last == ".gz" and prev in {".tsv", ".txt"}):
            return pd.read_csv(path, sep="\t")
        if last == ".csv" or (last == ".gz" and prev == ".csv"):
            return pd.read_csv(path, sep=",")
    except Exception as exc:
        raise PredictionValidationError(f"Failed to read tabular file {path}: {exc}") from exc
    raise PredictionValidationError(f"Unsupported tabular extension {''.join(suffixes)!r}: {path}")


def _classify_oof_val_gap_band(oof_score: float | None, val_score: float | None) -> str | None:
    """Map `|oof_score - val_score|` into a coarse non-leaky overfitting band."""
    oof = safe_finite_float(oof_score)
    val = safe_finite_float(val_score)
    if oof is None or val is None:
        return None
    gap = abs(oof - val)
    if gap <= 0.01:
        return "aligned"
    if gap <= 0.03:
        return "small"
    if gap <= 0.08:
        return "moderate"
    return "large"


def _extract_anchor_score(anchors: Mapping[str, Any], key: str) -> float | None:
    entry = anchors.get(key)
    if isinstance(entry, Mapping):
        return safe_finite_float(entry.get("primary_score"))
    return safe_finite_float(entry)


def _validate_and_unpermute_predictions(
    prepared: PreparedSplitFiles,
    raw_preds_path: Path,
    unpermuted_out_path: Path,
) -> Path:
    """Strictly validate predictions against `example_submission` and un-permute via Zone 1 perm."""
    pred_df = _load_tabular(raw_preds_path)
    example_df = _load_tabular(prepared.example_submission_path)

    id_col = prepared.id_column
    target_cols = list(prepared.target_columns)
    expected_cols = [id_col, *target_cols]
    example_cols = [str(c) for c in example_df.columns]
    pred_cols = [str(c) for c in pred_df.columns]

    if len(pred_cols) != len(set(pred_cols)):
        raise PredictionValidationError(
            f"Predictions contain duplicate column names: {pred_cols}"
        )
    missing_cols = [c for c in expected_cols if c not in pred_cols]
    if missing_cols:
        raise PredictionValidationError(
            f"Predictions missing required column(s) {missing_cols}; expected {example_cols}"
        )
    extra_cols = [c for c in pred_cols if c not in example_cols]
    if extra_cols:
        raise PredictionValidationError(
            f"Predictions contain unexpected extra column(s) {extra_cols}; expected {example_cols}"
        )
    if set(pred_cols) != set(example_cols):
        raise PredictionValidationError(
            f"Prediction columns {pred_cols} do not match example_submission columns {example_cols}"
        )

    for col in target_cols:
        series = pred_df[col]
        if pd.api.types.is_bool_dtype(series) or not pd.api.types.is_numeric_dtype(series):
            raise PredictionValidationError(
                f"Prediction target column {col!r} must be numeric, got dtype {series.dtype}"
            )

    if pred_df[id_col].isna().any():
        raise PredictionValidationError(f"Null/NaN values found in prediction column {id_col!r}")
    pred_ids = [str(v).strip() for v in pred_df[id_col].tolist()]
    if any(not v for v in pred_ids):
        raise PredictionValidationError(f"Empty strings found in prediction column {id_col!r}")
    if len(set(pred_ids)) != len(pred_ids):
        raise PredictionValidationError(f"Duplicate {id_col!r} entries found in predictions")

    example_ids = [str(v).strip() for v in example_df[id_col].tolist()]
    if len(pred_ids) != len(example_ids):
        raise PredictionValidationError(
            f"Prediction row count ({len(pred_ids)}) != expected ({len(example_ids)})"
        )
    if set(pred_ids) != set(example_ids):
        missing_ids = sorted(set(example_ids) - set(pred_ids))[:5]
        extra_ids = sorted(set(pred_ids) - set(example_ids))[:5]
        raise PredictionValidationError(
            f"Prediction {id_col!r} mismatch (missing={missing_ids}, extra={extra_ids})"
        )

    val_inputs_df = _load_tabular(prepared.val_inputs_path)
    val_labels_df = _load_tabular(prepared.val_labels_path)
    val_input_ids = [str(v).strip() for v in val_inputs_df[id_col].tolist()]
    val_label_ids = [str(v).strip() for v in val_labels_df[id_col].tolist()]

    if prepared.val_permutation_path is None:
        raise GraderError("val_permutation_path is required for tabular prediction validation")
    if os.path.islink(prepared.val_permutation_path):
        raise SymlinkViolationError(
            f"Symlink disallowed on val_permutation_path: {prepared.val_permutation_path}"
        )
    perm = np.load(prepared.val_permutation_path, allow_pickle=False)
    if perm.ndim != 1 or len(perm) != len(val_label_ids) or len(perm) != len(val_input_ids):
        raise GraderError(
            f"Invalid val_row_permutation shape {perm.shape} for n_val={len(val_label_ids)}"
        )
    perm_int = perm.astype(np.int64, copy=False)
    if not np.array_equal(np.sort(perm_int), np.arange(len(val_label_ids), dtype=np.int64)):
        raise GraderError("val_row_permutation.npy is not a valid bijection over 0..n_val-1")

    expected_permuted_ids = [val_label_ids[int(idx)] for idx in perm_int.tolist()]
    if val_input_ids != expected_permuted_ids:
        raise GraderError(
            "Host val_inputs_unlabeled.parquet row order does not match val_row_permutation.npy"
        )

    # Align predictions onto permuted val_inputs order, then invert permutation to canonical order.
    indexed = pred_df.assign(_weave_norm_id=pred_ids).set_index("_weave_norm_id")
    permuted_aligned = indexed.loc[val_input_ids, target_cols].copy()
    permuted_aligned.insert(0, id_col, val_input_ids)
    permuted_aligned = permuted_aligned.reset_index(drop=True)

    inv_perm = np.argsort(perm_int)
    unpermuted = permuted_aligned.iloc[inv_perm].reset_index(drop=True)
    if unpermuted[id_col].tolist() != val_label_ids:
        raise GraderError("Un-permuted prediction row_ids failed canonical alignment check")

    for col in target_cols:
        unpermuted[col] = unpermuted[col].astype(np.float64)

    unpermuted_out_path.parent.mkdir(parents=True, exist_ok=True)
    unpermuted.to_parquet(unpermuted_out_path, index=False)
    return unpermuted_out_path


def _validate_optional_timeout(timeout_s: float | None, *, name: str) -> float | None:
    """Validate an optional positive finite timeout in seconds (`None` disables the timeout)."""
    if timeout_s is None:
        return None
    if isinstance(timeout_s, bool):
        raise ValueError(f"{name} must be a finite positive number or None, got {timeout_s!r}")
    val = float(timeout_s)
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"{name} must be a finite positive number or None, got {timeout_s!r}")
    return val


def load_verified_archive_manifest(paths: LabPaths, eval_id: int) -> EvalArchiveManifest:
    """Load and SHA-256 verify archived code, checkpoint, and env lockfiles for `eval_id`."""
    if eval_id < 1:
        raise ValueError(f"eval_id must be >= 1, got {eval_id}")
    eval_dir = paths.archive_dir / f"eval_{eval_id:04d}"
    manifest_path = eval_dir / "manifest.json"
    if os.path.islink(eval_dir) or os.path.islink(manifest_path):
        raise SymlinkViolationError(f"Symlink disallowed in archive for eval_id={eval_id}")
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Archived evaluation manifest not found for eval_id={eval_id}: {manifest_path}"
        )
    manifest = EvalArchiveManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))
    if manifest.eval_id != eval_id:
        raise GraderError(
            f"Archive manifest eval_id mismatch: expected {eval_id}, got {manifest.eval_id}"
        )

    assert_contained_within(manifest.code_snapshot_dir, eval_dir)
    assert_no_symlinks(manifest.code_snapshot_dir)
    actual_code_sha = hash_directory_tree(manifest.code_snapshot_dir)
    if actual_code_sha != manifest.code_tree_sha256:
        raise GraderError(
            f"Archived code_snapshot SHA-256 mismatch for eval_id={eval_id}: "
            f"{actual_code_sha} != {manifest.code_tree_sha256}"
        )

    if (manifest.checkpoint_sha256 is not None) != (manifest.checkpoint_dir is not None):
        raise GraderError(
            f"Archived checkpoint metadata mismatch for eval_id={eval_id}: "
            "checkpoint_dir and checkpoint_sha256 must either both be set or both be null"
        )
    if manifest.checkpoint_dir is not None:
        assert_contained_within(manifest.checkpoint_dir, eval_dir)
        assert_no_symlinks(manifest.checkpoint_dir)
        actual_ckpt_sha = hash_directory_tree(manifest.checkpoint_dir)
        if actual_ckpt_sha != manifest.checkpoint_sha256:
            raise GraderError(
                f"Archived checkpoint SHA-256 mismatch for eval_id={eval_id}: "
                f"{actual_ckpt_sha} != {manifest.checkpoint_sha256}"
            )

    assert_contained_within(manifest.env_dir, eval_dir)
    if manifest.env_sha256 is not None and manifest.env_dir.exists():
        assert_no_symlinks(manifest.env_dir)
        actual_env_sha = hash_directory_tree(manifest.env_dir)
        if actual_env_sha != manifest.env_sha256:
            raise GraderError(
                f"Archived env lockfiles SHA-256 mismatch for eval_id={eval_id}: "
                f"{actual_env_sha} != {manifest.env_sha256}"
            )
    return manifest


def _extract_suite_headline_score(
    suite_result: Any,
    *,
    default_higher_is_better: bool,
) -> tuple[str | None, float | None, bool]:
    """Extract the headline metric key, finite score, and direction from an OOD suite dict."""
    if not isinstance(suite_result, Mapping):
        return None, None, default_higher_is_better
    if "primary_score" in suite_result:
        hib = bool(suite_result.get("higher_is_better", default_higher_is_better))
        metric_name = str(suite_result.get("primary_metric") or "primary_score")
        return metric_name, safe_finite_float(suite_result.get("primary_score")), hib
    if "overall_pearson_r" in suite_result:
        val = safe_finite_float(suite_result.get("overall_pearson_r"))
        if val is not None:
            return "overall_pearson_r", val, True
    total_map = suite_result.get("total")
    if isinstance(total_map, Mapping) and "geom_mean" in total_map:
        val = safe_finite_float(total_map.get("geom_mean"))
        if val is not None:
            return "total.geom_mean", val, True
    return None, None, default_higher_is_better


class BlindedGrader:
    """Zone 1 host grader executing `predict.py` in Zone 3 / isolated GPU & scoring via `-I`."""

    def __init__(
        self,
        paths: LabPaths,
        policy: CampaignPolicy,
        task: TaskSpec,
        sandbox: SandboxBackend,
        workspace: WorkspaceManager,
        ledger: LedgerStore,
        lease_manager: LeaseManager,
        *,
        prepared_splits: PreparedSplitFiles | None = None,
        predict_timeout_s: float = 1800.0,
        scorer_timeout_s: float | None = None,
        n_bootstrap_resamples: int = 5000,
        seed: int = 42,
        remote_poll_interval_s: float = 0.2,
        thresholdout_rng: np.random.Generator | None = None,
        policy_lock: threading.RLock | None = None,
        has_active_local_worktree_writer: Callable[[Path], bool] | None = None,
    ) -> None:
        self.paths = paths
        self.policy = policy
        self.task = task
        self.sandbox = sandbox
        self.workspace = workspace
        self.ledger = ledger
        self.lease_manager = lease_manager
        self._prepared_splits = prepared_splits
        self._predict_timeout_s = float(predict_timeout_s)
        self._scorer_timeout_s = _validate_optional_timeout(
            scorer_timeout_s, name="scorer_timeout_s"
        )
        self._n_bootstrap_resamples = int(n_bootstrap_resamples)
        self._seed = int(seed)
        self._remote_poll_interval_s = float(remote_poll_interval_s)
        self._thresholdout_rng = (
            thresholdout_rng if thresholdout_rng is not None else np.random.default_rng()
        )
        self._thresholdout_state = self._load_thresholdout_state()
        self._eval_lock = threading.Lock()
        self._inflight_baseline_evals = 0
        self._inflight_research_evals = 0
        self._inflight_branch_round_evals: dict[tuple[str, int], int] = {}
        self._policy_lock = policy_lock if policy_lock is not None else threading.RLock()
        self._has_active_local_worktree_writer = has_active_local_worktree_writer
        self.paths.ensure_dirs()

    def _load_thresholdout_state(self) -> ThresholdoutState:
        """Reload persisted Sparse Vector Technique state from Zone 1 `campaign_meta`."""
        max_queries = max(
            1, int(self.policy.max_val_evals) + int(self.policy.baseline_max_evals)
        )
        raw = self.ledger.db.get_meta("thresholdout_state")
        if isinstance(raw, Mapping):
            raw_gamma = raw.get("gamma")
            gamma = safe_finite_float(raw_gamma) if raw_gamma is not None else None
            raw_cnt = raw.get("above_threshold_count", 0)
            above_cnt = (
                int(raw_cnt)
                if isinstance(raw_cnt, int) and not isinstance(raw_cnt, bool) and raw_cnt >= 0
                else 0
            )
            return ThresholdoutState(
                gamma=gamma,
                above_threshold_count=above_cnt,
                max_above_threshold_queries=max_queries,
            )
        return ThresholdoutState(max_above_threshold_queries=max_queries)

    def _persist_thresholdout_state(self) -> None:
        """Persist Sparse Vector Technique `gamma` and `above_threshold_count` in Zone 1 DB."""
        state = self._thresholdout_state
        self.ledger.db.set_meta(
            "thresholdout_state",
            {
                "gamma": safe_finite_float(state.gamma),
                "above_threshold_count": int(state.above_threshold_count),
            },
        )

    def update_policy(self, policy: CampaignPolicy) -> None:
        """Atomically refresh the in-memory `CampaignPolicy` under `_policy_lock`."""
        with self._policy_lock:
            self.policy = policy
            self.ledger.feedback_mode = policy.feedback_mode
            self._thresholdout_state.max_above_threshold_queries = max(
                1, int(policy.max_val_evals) + int(policy.baseline_max_evals)
            )

    # ------------------------------------------------------------------
    # Pre-flight validation & metadata resolution
    # ------------------------------------------------------------------

    def _verify_policy_integrity(self) -> None:
        """Fail closed if host `policy.json` or `policy.sha256` was tampered with or missing."""
        with self._policy_lock:
            pol_path = self.paths.policy_path
            sha_path = self.paths.policy_sha256_path
            if os.path.islink(pol_path) or os.path.islink(sha_path):
                raise PolicyIntegrityError(
                    "Host policy.json or policy.sha256 cannot be a symlink"
                )
            pol_exists = pol_path.is_file()
            sha_exists = sha_path.is_file()
            if not pol_exists or not sha_exists:
                raise PolicyIntegrityError(
                    f"Missing host policy anchor on disk: policy.json={pol_exists}, "
                    f"policy.sha256={sha_exists}"
                )
            parts = sha_path.read_text(encoding="utf-8").strip().split()
            if not parts:
                raise PolicyIntegrityError("Empty host policy.sha256")
            expected_sha = parts[0]
            try:
                disk_policy = CampaignPolicy.model_validate_json(
                    pol_path.read_text(encoding="utf-8")
                )
            except Exception as exc:
                raise PolicyIntegrityError(f"Malformed host policy.json: {exc}") from exc
            disk_sha = disk_policy.canonical_sha256()
            if disk_sha != expected_sha:
                raise PolicyIntegrityError(
                    f"Host policy.json SHA-256 mismatch: disk={disk_sha} != anchor={expected_sha}"
                )
            if disk_sha != self.policy.canonical_sha256():
                raise PolicyIntegrityError(
                    "In-memory CampaignPolicy diverges from host-anchored policy.json"
                )

    def _resolve_prepared_splits(self) -> PreparedSplitFiles:
        if self._prepared_splits is not None:
            return self._prepared_splits
        meta_raw = self.ledger.db.get_meta("prepared_splits")
        if isinstance(meta_raw, dict):
            return PreparedSplitFiles.model_validate(meta_raw)
        sealed_json = self.paths.sealed_dir / "prepared_splits.json"
        if sealed_json.exists() and not os.path.islink(sealed_json):
            return PreparedSplitFiles.model_validate_json(sealed_json.read_text(encoding="utf-8"))
        raise GraderError(
            "PreparedSplitFiles metadata not found in LabDB campaign_meta ('prepared_splits') "
            f"or {sealed_json}"
        )

    def _resolve_connector(self, backend: str) -> ComputeConnector:
        getter = getattr(self.lease_manager, "get_connector", None)
        if callable(getter):
            return cast(ComputeConnector, getter(backend))
        req = getattr(self.lease_manager, "_require_connector", None)
        if callable(req):
            return cast(ComputeConnector, req(backend))
        connectors = getattr(self.lease_manager, "_connectors", None)
        if isinstance(connectors, Mapping) and backend in connectors:
            return cast(ComputeConnector, connectors[backend])
        raise KeyError(f"Unknown compute connector {backend!r}")

    def _policy_rate_overrides(self) -> dict[str, float]:
        colab_cfg = getattr(self.policy, "colab", None)
        raw_overrides = (
            getattr(colab_cfg, "rate_overrides", None) if colab_cfg is not None else None
        )
        out: dict[str, float] = {}
        if isinstance(raw_overrides, Mapping):
            for key, val in raw_overrides.items():
                norm = normalize_gpu_shape(str(key))
                if norm is not None:
                    out[norm] = float(val)
        return out

    def _validate_gpu_candidates(self, candidates: Sequence[str], *, backend: str) -> None:
        if backend == "local" and candidates:
            raise GraderError("Local CPU backend cannot provision a GPU")
        allowed_upper = {g.upper() for g in self.policy.allowed_gpus}
        rate_overrides = self._policy_rate_overrides()
        extra_catalog: dict[str, Any] = {}
        with contextlib.suppress(KeyError):
            extra_catalog = resolve_connector_gpu_catalog(self._resolve_connector(backend)) or {}
        for cand in candidates:
            norm = normalize_gpu_shape(cand)
            if norm is None:
                continue
            if allowed_upper and norm not in allowed_upper:
                raise GraderError(
                    f"GPU shape {norm!r} is disallowed by policy "
                    f"(allowed: {self.policy.allowed_gpus})"
                )
            if not self.policy.allow_high_burn:
                if norm in rate_overrides:
                    if rate_overrides[norm] > HIGH_BURN_RATE_THRESHOLD:
                        raise GraderError(
                            f"High-burn GPU shape {norm!r} is disallowed by policy "
                            "(allow_high_burn=False)"
                        )
                elif norm in extra_catalog:
                    sku_info = extra_catalog[norm]
                    if (
                        sku_info.high_burn
                        or sku_info.default_burn_rate_per_hr > HIGH_BURN_RATE_THRESHOLD
                    ):
                        raise GraderError(
                            f"High-burn GPU shape {norm!r} is disallowed by policy "
                            "(allow_high_burn=False)"
                        )
                elif norm in HIGH_BURN_GPU_SHAPES:
                    raise GraderError(
                        f"High-burn GPU shape {norm!r} is disallowed by policy "
                        "(allow_high_burn=False)"
                    )

    def _validate_eval_preflight(
        self,
        req: EvalRequest,
        *,
        inflight_baseline: int = 0,
        inflight_research: int = 0,
    ) -> None:
        """Fail closed on policy tampering, eval caps, backend rules, and feedback preconditions."""
        self._verify_policy_integrity()

        try:
            self.ledger._verify_writable_chains()
        except (ValueError, SymlinkViolationError) as exc:
            raise GraderError(str(exc)) from exc

        if req.phase == "baseline":
            used_base = self.ledger.db.count_evals(phases=("baseline",)) + inflight_baseline
            if used_base >= self.policy.baseline_max_evals:
                raise EvalLimitExceededError(
                    f"Baseline eval cap reached ({used_base}/{self.policy.baseline_max_evals})"
                )
            if req.backend != "local":
                raise GraderError(
                    f"Baseline phase evaluations must run on backend='local', got {req.backend!r}"
                )
        else:
            used_research = self.ledger.db.count_evals(phases=("research",)) + inflight_research
            if used_research >= self.policy.max_val_evals:
                raise EvalLimitExceededError(
                    f"Validation eval budget exhausted "
                    f"({used_research}/{self.policy.max_val_evals})"
                )

        if req.backend not in self.policy.allowed_backends:
            raise GraderError(
                f"Backend {req.backend!r} is disallowed by policy "
                f"(allowed: {self.policy.allowed_backends})"
            )

        target_candidates = list(req.gpu_pool or ([req.gpu] if req.gpu else []))
        self._validate_gpu_candidates(target_candidates, backend=req.backend)

        if self.task.metric_directions:
            try:
                resolve_metric_direction(self.policy.primary_metric, self.task.metric_directions)
            except KeyError as exc:
                raise GraderError(str(exc)) from exc

        if self.policy.feedback_mode == FeedbackMode.THRESHOLDOUT and (
            req.oof_score is None or not math.isfinite(req.oof_score)
        ):
            raise PredictionValidationError(
                "oof_score is mandatory and must be finite when feedback_mode='thresholdout'"
            )

        if self.policy.eval_isolation_mode == EvalIsolationMode.STRICT_BLIND:
            if req.preds is not None:
                raise PredictionValidationError(
                    "Pre-computed predictions (--preds) are disallowed in strict-blind mode; "
                    "submit a checkpoint for blinded Zone 3 / remote GPU execution instead"
                )
        elif req.preds is not None:
            if req.backend != "local":
                raise PredictionValidationError(
                    "Pre-computed predictions (--preds) in public-val-inputs mode are graded on "
                    "host without remote GPU execution (use backend='local')"
                )
            if (
                self.policy.eval_limits.max_infer_s is not None
                or self.policy.eval_limits.max_ckpt_mb is not None
            ):
                raise PredictionValidationError(
                    "Pre-computed predictions (--preds) are disallowed when eval_limits "
                    "max_infer_s or max_ckpt_mb is configured; submit a checkpoint for "
                    "measured predict.py execution instead"
                )

    def _resolve_effective_workspace(
        self, req: EvalRequest
    ) -> tuple[WorkspaceManager, Path, str | None]:
        """Resolve `(effective_ws, effective_wt, effective_branch_id)` for an eval request."""
        branch_id = validate_branch_id(req.branch_id) if req.branch_id is not None else None
        if req.workspace is not None:
            if (
                branch_id is not None
                and req.workspace.branch_id is not None
                and req.workspace.branch_id != branch_id
            ):
                raise ValueError(
                    f"EvalRequest.branch_id {branch_id!r} conflicts with "
                    f"workspace.branch_id {req.workspace.branch_id!r}"
                )
            effective_ws = req.workspace
        elif branch_id is not None:
            effective_ws = self.workspace.for_branch(branch_id)
        else:
            effective_ws = self.workspace

        effective_branch_id = (
            branch_id
            if branch_id is not None
            else (
                validate_branch_id(effective_ws.branch_id)
                if effective_ws.branch_id is not None
                else None
            )
        )

        if req.worktree_dir is not None:
            if os.path.islink(req.worktree_dir):
                raise SymlinkViolationError(
                    f"Symlink disallowed in worktree_dir: {req.worktree_dir}"
                )
            effective_wt = req.worktree_dir.expanduser().resolve()
            if req.workspace is not None:
                if effective_wt != effective_ws.worktree_dir:
                    raise ValueError(
                        f"EvalRequest.worktree_dir ({effective_wt}) conflicts with "
                        f"workspace.worktree_dir ({effective_ws.worktree_dir})"
                    )
            elif effective_wt != effective_ws.worktree_dir:
                effective_ws = WorkspaceManager(
                    self.paths,
                    effective_ws.lab_id,
                    db=getattr(effective_ws, "_db", None),
                    worktree_dir=effective_wt,
                    branch_id=effective_branch_id,
                    git_lock=getattr(effective_ws, "_git_lock", None),
                )
        else:
            effective_wt = effective_ws.worktree_dir
            if os.path.islink(effective_wt):
                raise SymlinkViolationError(f"Symlink disallowed in worktree_dir: {effective_wt}")

        if os.path.islink(effective_wt / ".git"):
            raise SymlinkViolationError(f"Symlink disallowed in worktree .git: {effective_wt}")

        return effective_ws, effective_wt, effective_branch_id

    # ------------------------------------------------------------------
    # Local Zone 3 execution (network_none=True, zero UDS sockets)
    # ------------------------------------------------------------------

    def _select_zone3_python(
        self,
        mount_pixi: bool,
        mount_venv: bool,
        *,
        worktree_dir: Path | None = None,
    ) -> str:
        wt = worktree_dir if worktree_dir is not None else self.paths.worktree_dir
        if mount_pixi and (wt / ".pixi" / "envs" / "default" / "bin" / "python").is_file():
            return "/workspace/.pixi/envs/default/bin/python"
        if mount_venv and (wt / ".venv" / "bin" / "python").is_file():
            return "/workspace/.venv/bin/python"
        if getattr(self.sandbox, "name", None) == "apptainer":
            return "python3"
        return sys.executable

    def _run_local_zone3_predict(
        self,
        *,
        code_dir: Path,
        checkpoint_src: Path | None,
        input_path: Path,
        output_file: Path,
        scratch_root: Path,
        input_mount_dir: Path | None = None,
        mount_workspace_envs: bool = True,
        worktree_dir: Path | None = None,
    ) -> float:
        """Run `predict.py` strictly inside networkless Zone 3 with zero sockets."""
        if not (code_dir / "predict.py").is_file():
            raise PredictionExecutionError(f"predict.py not found in code snapshot: {code_dir}")

        out_dir = output_file.parent
        out_dir.mkdir(parents=True, exist_ok=True)
        os.chmod(out_dir, 0o700)
        sb_scratch = scratch_root / f"sb_{uuid.uuid4().hex[:8]}"
        sb_scratch.mkdir(parents=True, exist_ok=True)
        os.chmod(sb_scratch, 0o700)

        # Optional workspace .pixi / .venv mounted :ro at matching /workspace paths.
        # Because /workspace is mounted :ro, bwrap requires empty mountpoint dirs in code_dir.
        env_wt = worktree_dir if worktree_dir is not None else self.paths.worktree_dir
        created_mountpoints: list[Path] = []
        env_mounts: list[MountSpec] = []
        mount_pixi = False
        mount_venv = False
        if mount_workspace_envs:
            if (
                self._has_active_local_worktree_writer is not None
                and self._has_active_local_worktree_writer(env_wt)
            ):
                raise GraderError(
                    f"Cannot run local Zone 3 evaluation while a live local job has "
                    f"read-write access to worktree {env_wt}: wait for or cancel the "
                    "detached local job (weave exec --status / --cancel) before running "
                    "weave eval"
                )
            for env_name in (".pixi", ".venv"):
                host_env = env_wt / env_name
                if os.path.islink(host_env):
                    raise SymlinkViolationError(
                        f"Symlink disallowed at workspace environment directory: {host_env}"
                    )
                if host_env.is_dir():
                    mp = code_dir / env_name
                    if not mp.exists():
                        mp.mkdir(parents=True, exist_ok=True)
                        created_mountpoints.append(mp)
                    env_mounts.append(
                        MountSpec(
                            host_path=host_env,
                            container_path=f"/workspace/{env_name}",
                            read_only=True,
                            forbid_symlinks=False,
                        )
                    )
                    if env_name == ".pixi":
                        mount_pixi = True
                    elif env_name == ".venv":
                        mount_venv = True

        mounts: list[MountSpec] = [
            MountSpec(
                host_path=code_dir,
                container_path="/workspace",
                read_only=True,
                forbid_symlinks=True,
            ),
            *env_mounts,
        ]

        if checkpoint_src is not None:
            if checkpoint_src.is_file():
                single_ckpt_dir = scratch_root / f"ckpt_{uuid.uuid4().hex[:8]}"
                single_ckpt_dir.mkdir(parents=True, exist_ok=True)
                _copy_regular_file_nofollow(checkpoint_src, single_ckpt_dir / checkpoint_src.name)
                ckpt_arg = f"/ckpt/{checkpoint_src.name}"
                mounts.append(
                    MountSpec(
                        host_path=single_ckpt_dir,
                        container_path="/ckpt",
                        read_only=True,
                        forbid_symlinks=True,
                    )
                )
            else:
                ckpt_arg = "/ckpt"
                mounts.append(
                    MountSpec(
                        host_path=checkpoint_src,
                        container_path="/ckpt",
                        read_only=True,
                        forbid_symlinks=True,
                    )
                )
        else:
            empty_ckpt = scratch_root / f"empty_ckpt_{uuid.uuid4().hex[:8]}"
            empty_ckpt.mkdir(parents=True, exist_ok=True)
            ckpt_arg = "/ckpt"
            mounts.append(
                MountSpec(
                    host_path=empty_ckpt,
                    container_path="/ckpt",
                    read_only=True,
                    forbid_symlinks=True,
                )
            )

        if input_mount_dir is not None:
            assert_no_symlinks(input_mount_dir)
            if not input_mount_dir.is_dir():
                raise PathContainmentError(
                    f"Expected directory for input_mount_dir: {input_mount_dir}"
                )
            resolved_mount_dir = input_mount_dir.expanduser().resolve()
            resolved_input = assert_contained_within(input_path, resolved_mount_dir)
            if not resolved_input.is_file():
                raise FileNotFoundError(
                    f"Input entrypoint missing inside input_mount_dir: {resolved_input}"
                )
            rel_input = resolved_input.relative_to(resolved_mount_dir).as_posix()
            container_in = f"/in/{rel_input}"
            in_host_dir = resolved_mount_dir
        else:
            in_dir = scratch_root / f"in_{uuid.uuid4().hex[:8]}"
            in_dir.mkdir(parents=True, exist_ok=True)
            ext = "".join(input_path.suffixes)
            _copy_regular_file_nofollow(input_path, in_dir / f"inputs{ext}")
            container_in = f"/in/inputs{ext}"
            in_host_dir = in_dir
        container_out = f"/out/{output_file.name}"
        mounts.extend(
            [
                MountSpec(
                    host_path=in_host_dir,
                    container_path="/in",
                    read_only=True,
                    forbid_symlinks=True,
                ),
                MountSpec(
                    host_path=out_dir,
                    container_path="/out",
                    read_only=False,
                ),
            ]
        )

        python_bin = self._select_zone3_python(mount_pixi, mount_venv, worktree_dir=env_wt)
        spec = SandboxSpec(
            cmd=[
                python_bin,
                "/workspace/predict.py",
                "--input",
                container_in,
                "--checkpoint",
                ckpt_arg,
                "--output",
                container_out,
            ],
            cwd="/workspace",
            mounts=mounts,
            env={
                "PYTHONDONTWRITEBYTECODE": "1",
                "WEAVE_EVAL_ZONE": "3",
            },
            network_none=True,
            egress_sock=None,
            scratch_dir=sb_scratch,
        )

        try:
            t0 = time.monotonic()
            result = self.sandbox.run(spec, timeout_s=self._predict_timeout_s)
            infer_s = max(0.0, time.monotonic() - t0)
        finally:
            for mp in created_mountpoints:
                with contextlib.suppress(OSError):
                    mp.rmdir()

        if result.timed_out:
            raise PredictionExecutionError(
                f"Zone 3 predict.py timed out after {self._predict_timeout_s:.1f}s"
            )
        if result.returncode != 0:
            err_tail = (result.stderr or result.stdout).decode("utf-8", errors="replace")[-2000:]
            raise PredictionExecutionError(
                f"Zone 3 predict.py exited with status {result.returncode}: {err_tail.strip()}"
            )

        assert_no_symlinks(out_dir)
        if not output_file.is_file():
            raise PredictionExecutionError(
                "Zone 3 predict.py succeeded but did not produce expected output "
                f"{output_file.name}"
            )
        return infer_s

    # ------------------------------------------------------------------
    # Remote GPU execution (warm worker vs --separate-eval-vm)
    # ------------------------------------------------------------------

    def _resolve_global_db(self) -> GlobalLeaseDB | None:
        gdb = getattr(self.lease_manager, "global_db", None)
        if isinstance(gdb, GlobalLeaseDB):
            return gdb
        raw = getattr(self.lease_manager, "_global_db", None)
        if isinstance(raw, GlobalLeaseDB):
            return raw
        return None

    def _resolve_active_warm_worker(
        self,
        backend: str,
        fallback_spec: ResourceSpec,
        *,
        branch_id: str | None = None,
        max_lease_budget: float | None = None,
        acquire_timeout_s: float | None = None,
        stop_event: threading.Event | None = None,
        on_wait_event: Callable[[dict[str, Any]], None] | None = None,
        max_burn_rate_per_hr: float | None = None,
    ) -> WorkerHandle:
        """Return any existing live warm worker for `(backend, branch_id)` without altering GPU."""
        return self.lease_manager.acquire_warm_worker(
            backend,
            fallback_spec,
            max_lease_budget=max_lease_budget,
            acquire_timeout_s=acquire_timeout_s,
            stop_event=stop_event,
            on_wait_event=on_wait_event,
            max_burn_rate_per_hr=max_burn_rate_per_hr,
            reuse_any_gpu=True,
            branch_id=branch_id,
        )

    @contextlib.contextmanager
    def _eval_grace_context(self, connector: ComputeConnector, lease_id: str) -> Iterator[None]:
        """Bracket an active remote eval/pull with `eval_budget_grace` when supported."""
        grace_cm = getattr(connector, "eval_budget_grace", None)
        if callable(grace_cm):
            with grace_cm(lease_id):
                yield
            return
        begin_grace = getattr(connector, "begin_eval_grace", None)
        end_grace = getattr(connector, "end_eval_grace", None)
        if callable(begin_grace):
            begin_grace(lease_id)
            try:
                yield
            finally:
                if callable(end_grace):
                    with contextlib.suppress(Exception):
                        end_grace(lease_id)
        else:
            yield

    def _pull_remote_checkpoint_from_warm(
        self,
        connector: ComputeConnector,
        warm_handle: WorkerHandle,
        remote_ckpt_path: str,
        eval_id: int | str,
        dest_dir: Path,
    ) -> Path:
        """Pull `remote_ckpt_path` from an active warm worker into Zone 1 with lease billing."""
        tag_str = f"{eval_id:04d}" if isinstance(eval_id, int) else str(eval_id)
        pull_job_id = f"pullckpt-{tag_str}-{uuid.uuid4().hex[:6]}"
        self.lease_manager.begin_job(warm_handle.lease_id, pull_job_id)
        t_pull_start = time.monotonic()
        try:
            with self._eval_grace_context(connector, warm_handle.lease_id):
                return self._download_remote_checkpoint(
                    connector,
                    warm_handle,
                    remote_ckpt_path,
                    dest_dir,
                )
        finally:
            pull_elapsed_hr = max(0.0, (time.monotonic() - t_pull_start) / 3600.0)
            pull_cost = pull_elapsed_hr * warm_handle.burn_rate_per_hr
            self.lease_manager.end_job(
                warm_handle.lease_id,
                pull_job_id,
                estimated_cost=pull_cost,
            )

    def _snapshot_worktree_env_dir(
        self,
        dest_dir: Path,
        *,
        worktree_dir: Path | None = None,
    ) -> tuple[Path | None, str | None]:
        """Copy declarative lockfiles from `worktree_dir` into `dest_dir` with symlink checks."""
        wt = worktree_dir if worktree_dir is not None else self.paths.worktree_dir
        copied = False
        for filename in ENV_LOCKFILE_NAMES:
            candidate = wt / filename
            if os.path.islink(candidate):
                raise SymlinkViolationError(f"Symlink disallowed in lockfile: {candidate}")
            if candidate.exists():
                dest_dir.mkdir(parents=True, exist_ok=True)
                _copy_regular_file_nofollow(candidate, dest_dir / filename)
                copied = True
        if not copied:
            return None, None
        return dest_dir, hash_directory_tree(dest_dir, exclude_dirs=frozenset())

    def _download_remote_checkpoint(
        self,
        connector: ComputeConnector,
        handle: WorkerHandle,
        remote_ckpt_path: str,
        dest_dir: Path,
    ) -> Path:
        """Download remote file or directory checkpoint into `dest_dir`, preserving filenames."""
        dest_dir.mkdir(parents=True, exist_ok=True)
        manifest = connector.stage_out(handle, remote_ckpt_path, dest_dir)
        assert_no_symlinks(dest_dir)
        if manifest.local_path.is_file():
            return manifest.local_path
        return dest_dir

    def _poll_remote_job(
        self,
        connector: ComputeConnector,
        handle: WorkerHandle,
        job: JobSpec,
        *,
        stop_event: threading.Event | None = None,
    ) -> tuple[JobStatus, float]:
        if stop_event is not None and stop_event.is_set():
            raise ConnectorCancelledError(
                f"Remote predict.py cancelled before submit (job_id={job.job_id})"
            )
        t0 = time.monotonic()
        ref = connector.submit(handle, job)
        deadline = t0 + self._predict_timeout_s
        while True:
            if stop_event is not None and stop_event.is_set():
                clean_fn = getattr(connector, "clean_remote_pgids", None)
                if callable(clean_fn):
                    with contextlib.suppress(Exception):
                        clean_fn(handle)
                raise ConnectorCancelledError(
                    f"Remote predict.py cancelled (job_id={ref.job_id})"
                )
            status = connector.poll(ref)
            if status.state in _TERMINAL_JOB_STATES:
                elapsed = max(0.0, time.monotonic() - t0)
                if status.state != JobState.SUCCEEDED:
                    log_chunk = b""
                    with contextlib.suppress(Exception):
                        log_chunk, _ = connector.tail_logs(ref, offset=0, max_bytes=4096)
                    log_txt = log_chunk.decode("utf-8", errors="replace").strip()
                    detail = status.error or log_txt or f"state={status.state.value}"
                    raise PredictionExecutionError(
                        f"Remote predict.py failed on {handle.backend} "
                        f"(state={status.state.value}, rc={status.exit_code}): {detail}"
                    )
                return status, elapsed
            if time.monotonic() > deadline:
                clean_fn = getattr(connector, "clean_remote_pgids", None)
                if callable(clean_fn):
                    with contextlib.suppress(Exception):
                        clean_fn(handle)
                raise PredictionExecutionError(
                    f"Remote predict.py timed out after {self._predict_timeout_s:.1f}s "
                    f"(job_id={ref.job_id})"
                )
            poll_sleep_s = max(
                self._remote_poll_interval_s,
                float(getattr(connector, "recommended_poll_interval_s", 0.0) or 0.0),
            )
            if stop_event is not None:
                stop_event.wait(timeout=poll_sleep_s)
            else:
                time.sleep(poll_sleep_s)

    def _prepare_remote_eval_dir(
        self,
        connector: ComputeConnector,
        handle: WorkerHandle,
        eval_tag: int | str,
    ) -> str:
        prep_fn = getattr(connector, "prepare_isolated_eval_dir", None)
        if callable(prep_fn):
            return _validate_remote_posix_path(str(prep_fn(handle, eval_tag)))
        return _validate_remote_posix_path(
            posixpath.join(
                handle.work_dir, ".weave_evals", f"eval_{eval_tag}_{uuid.uuid4().hex[:8]}"
            )
        )

    def _cleanup_remote_eval_dir(
        self,
        connector: ComputeConnector,
        handle: WorkerHandle,
        remote_eval_dir: str,
    ) -> None:
        rm_fn = getattr(connector, "remove_remote_dir", None)
        if callable(rm_fn):
            rm_fn(handle, remote_eval_dir)

    def _remote_env_cache_root(self, handle: WorkerHandle) -> str:
        work_parent = posixpath.dirname(handle.work_dir.rstrip("/"))
        if work_parent and work_parent != "/":
            return _validate_remote_posix_path(posixpath.join(work_parent, ".weave_cache", "envs"))
        return _validate_remote_posix_path(posixpath.join(handle.work_dir, ".weave_cache", "envs"))

    def _run_remote_eval_passes(
        self,
        connector: ComputeConnector,
        handle: WorkerHandle,
        *,
        eval_tag: int | str,
        code_snapshot_dir: Path,
        local_ckpt: Path | None,
        remote_ckpt_path: str | None,
        input_specs: Sequence[tuple[str, Path, Path | None, Path]],
        env_dir: Path | None = None,
        env_sha256: str | None = None,
        clean_pgids: bool = True,
        stop_event: threading.Event | None = None,
    ) -> dict[str, float]:
        """Stage code & unlabeled inputs to isolated remote dir, run predict.py, pull outputs."""
        if not (code_snapshot_dir / "predict.py").is_file():
            raise PredictionExecutionError(
                f"predict.py not found in code snapshot: {code_snapshot_dir}"
            )
        if stop_event is not None and stop_event.is_set():
            raise ConnectorCancelledError("Remote evaluation cancelled before staging")

        infer_times: dict[str, float] = {}
        with self._eval_grace_context(connector, handle.lease_id):
            if clean_pgids:
                clean_fn = getattr(connector, "clean_remote_pgids", None)
                if callable(clean_fn):
                    clean_fn(handle)

            remote_eval_dir = self._prepare_remote_eval_dir(connector, handle, eval_tag)
            try:
                remote_code_dir = posixpath.join(remote_eval_dir, "code")
                connector.stage_in(handle, code_snapshot_dir, remote_code_dir)

                eval_network_none = getattr(connector, "name", handle.backend) in {
                    "local",
                    "local_gpu",
                    "slurm",
                }
                remote_env_dir: str | None = None
                remote_env_runner: str | None = None
                effective_env_sha: str | None = None
                if (
                    not eval_network_none
                    and env_dir is not None
                    and env_dir.is_dir()
                    and any(env_dir.iterdir())
                ):
                    effective_env_sha = env_sha256 or hash_directory_tree(
                        env_dir, exclude_dirs=frozenset()
                    )
                    remote_env_dir = posixpath.join(remote_eval_dir, "env")
                    connector.stage_in(
                        handle, env_dir, remote_env_dir, cache_sha256=effective_env_sha
                    )
                    local_runner = (
                        code_snapshot_dir.parent / f"_weave_env_run_{uuid.uuid4().hex[:6]}.py"
                    )
                    atomic_write_text(local_runner, _REMOTE_ENV_BOOTSTRAP_SCRIPT, mode=0o700)
                    remote_env_runner = posixpath.join(remote_eval_dir, "_weave_env_run.py")
                    connector.stage_in(handle, local_runner, remote_env_runner)

                if remote_ckpt_path is not None:
                    ckpt_arg = _validate_remote_posix_path(remote_ckpt_path)
                elif local_ckpt is not None:
                    if local_ckpt.is_file():
                        ckpt_arg = posixpath.join(remote_eval_dir, "ckpt", local_ckpt.name)
                    else:
                        ckpt_arg = posixpath.join(remote_eval_dir, "ckpt")
                    connector.stage_in(handle, local_ckpt, ckpt_arg)
                else:
                    empty_local_ckpt = (
                        code_snapshot_dir.parent / f"empty_ckpt_{uuid.uuid4().hex[:8]}"
                    )
                    empty_local_ckpt.mkdir(parents=True, exist_ok=True)
                    ckpt_arg = posixpath.join(remote_eval_dir, "ckpt")
                    connector.stage_in(handle, empty_local_ckpt, ckpt_arg)

                env_cache_root = self._remote_env_cache_root(handle)
                for pass_name, local_input, local_mount_dir, local_output in input_specs:
                    if stop_event is not None and stop_event.is_set():
                        raise ConnectorCancelledError(
                            f"Remote evaluation cancelled before pass {pass_name!r}"
                        )
                    if local_mount_dir is not None:
                        assert_no_symlinks(local_mount_dir)
                        if not local_mount_dir.is_dir():
                            raise PathContainmentError(
                                f"Expected directory for local_mount_dir: {local_mount_dir}"
                            )
                        resolved_mount = local_mount_dir.expanduser().resolve()
                        resolved_input = assert_contained_within(local_input, resolved_mount)
                        if not resolved_input.is_file():
                            raise FileNotFoundError(
                                "Remote input entrypoint missing inside mount dir: "
                                f"{resolved_input}"
                            )
                        rel_input = resolved_input.relative_to(resolved_mount).as_posix()
                        remote_bundle_dir = posixpath.join(remote_eval_dir, "in", pass_name)
                        connector.stage_in(handle, resolved_mount, remote_bundle_dir)
                        remote_in = _validate_remote_posix_path(
                            posixpath.join(remote_bundle_dir, rel_input)
                        )
                    else:
                        assert_no_symlinks(local_input)
                        in_ext = "".join(local_input.suffixes)
                        remote_in = posixpath.join(
                            remote_eval_dir, "in", pass_name, f"inputs{in_ext}"
                        )
                        connector.stage_in(handle, local_input, remote_in)

                    pred_ext = "".join(local_output.suffixes) or ".parquet"
                    remote_out = posixpath.join(
                        remote_eval_dir, "out", f"{pass_name}_preds{pred_ext}"
                    )

                    predict_args = [
                        posixpath.join(remote_code_dir, "predict.py"),
                        "--input",
                        remote_in,
                        "--checkpoint",
                        ckpt_arg,
                        "--output",
                        remote_out,
                    ]
                    if (
                        remote_env_dir is not None
                        and remote_env_runner is not None
                        and effective_env_sha is not None
                    ):
                        cmd = [
                            "python3",
                            remote_env_runner,
                            "--env-dir",
                            remote_env_dir,
                            "--env-sha",
                            effective_env_sha,
                            "--cache-root",
                            env_cache_root,
                            "--",
                            *predict_args,
                        ]
                    else:
                        cmd = ["python3", *predict_args]

                    job = JobSpec(
                        job_id=f"eval-{eval_tag}-{pass_name}-{uuid.uuid4().hex[:6]}",
                        cmd=cmd,
                        cwd=remote_code_dir,
                        env={"PYTHONDONTWRITEBYTECODE": "1"},
                        detach=False,
                        network_none=eval_network_none,
                    )
                    _, elapsed = self._poll_remote_job(
                        connector, handle, job, stop_event=stop_event
                    )
                    infer_times[pass_name] = elapsed

                    if stop_event is not None and stop_event.is_set():
                        raise ConnectorCancelledError(
                            f"Remote evaluation cancelled before stage_out for {pass_name!r}"
                        )
                    local_output.parent.mkdir(parents=True, exist_ok=True)
                    connector.stage_out(handle, remote_out, local_output)
                    assert_no_symlinks(local_output)
                    if not local_output.is_file():
                        raise PredictionExecutionError(
                            f"Remote predict.py did not produce expected file {local_output.name}"
                        )
            finally:
                try:
                    self._cleanup_remote_eval_dir(connector, handle, remote_eval_dir)
                except Exception as cleanup_exc:
                    logger.warning(
                        "Failed to remove isolated remote eval dir %s on lease %s: %s",
                        remote_eval_dir,
                        handle.lease_id,
                        cleanup_exc,
                    )

        return infer_times

    def _provision_ephemeral_eval_worker(
        self,
        connector: ComputeConnector,
        resource_spec: ResourceSpec,
        *,
        eval_tag: int | str,
        allow_over_budget: bool = False,
        branch_id: str | None = None,
        max_lease_budget: float | None = None,
        gpu_pool: Sequence[str | None] | None = None,
        acquire_timeout_s: float | None = None,
        stop_event: threading.Event | None = None,
        on_wait_event: Callable[[dict[str, Any]], None] | None = None,
        max_burn_rate_per_hr: float | None = None,
    ) -> WorkerHandle:
        """Delegate ephemeral eval VM pool acquisition, backoff, and write-ahead lease tracking."""
        _ = connector
        norm_branch = validate_branch_id(branch_id) if branch_id is not None else None
        spent_evals = self.ledger.db.total_unleased_compute_cost()
        global_db = self._resolve_global_db()
        committed = (
            global_db.cross_lab_committed_budget(lab_id=self.policy.lab_id)
            if global_db is not None
            else 0.0
        )
        zero_burn_backend = resource_spec.backend in {"local", "local_gpu", "slurm"}
        if (
            not allow_over_budget
            and not zero_burn_backend
            and max_lease_budget is not None
            and float(max_lease_budget) <= 1e-12
        ):
            raise BudgetExceededError(
                "Insufficient branch compute budget for ephemeral eval VM: "
                f"remaining={float(max_lease_budget):.4f}"
            )
        if (
            not allow_over_budget
            and not zero_burn_backend
            and spent_evals + committed >= self.policy.max_compute_budget - 1e-12
        ):
            raise BudgetExceededError(
                f"Compute budget exhausted before ephemeral eval VM: "
                f"spent_evals={spent_evals:.4f} + committed={committed:.4f} >= "
                f"max_compute_budget={self.policy.max_compute_budget:.4f}"
            )
        ephemeral_lease_id = f"evalvm-{self.policy.lab_id}-{eval_tag}-{uuid.uuid4().hex[:8]}"
        hard_ttl = min(self.policy.hard_ttl_s, int(self._predict_timeout_s) + 600)
        idle_reap = min(hard_ttl, max(self.policy.idle_reap_s, int(self._predict_timeout_s) + 300))
        lease_metadata: dict[str, Any] = {
            "ephemeral_eval_vm": True,
            "eval_tag": str(eval_tag),
        }
        if norm_branch is not None:
            lease_metadata["branch_id"] = norm_branch
        if allow_over_budget:
            lease_metadata["allow_over_budget"] = True
        eff_max_burn = (
            max_burn_rate_per_hr
            if max_burn_rate_per_hr is not None
            else (None if self.policy.allow_high_burn else float(HIGH_BURN_RATE_THRESHOLD))
        )
        ephemeral_handle = self.lease_manager.acquire_ephemeral_worker(
            resource_spec.backend,
            resource_spec,
            lease_id=ephemeral_lease_id,
            hard_ttl_s=hard_ttl,
            idle_reap_s=idle_reap,
            lease_budget=None if allow_over_budget else max_lease_budget,
            lease_metadata=lease_metadata,
            gpu_pool=gpu_pool,
            acquire_timeout_s=acquire_timeout_s,
            stop_event=stop_event,
            on_wait_event=on_wait_event,
            max_burn_rate_per_hr=eff_max_burn,
            allow_over_budget=allow_over_budget,
            prior_unleased_cost=spent_evals,
            prior_unleased_cost_fn=self.ledger.db.total_unleased_compute_cost,
            branch_id=norm_branch,
        )
        try:
            self.lease_manager.begin_job(ephemeral_handle.lease_id, f"ephemeral-{eval_tag}")
        except BaseException:
            with contextlib.suppress(Exception):
                self.lease_manager.clear_jobs(ephemeral_handle.lease_id)
            with contextlib.suppress(Exception):
                self.lease_manager.terminate_lease(
                    ephemeral_handle.lease_id,
                    final_state=LeaseState.FAILED,
                )
            raise
        return ephemeral_handle

    def _terminate_ephemeral_eval_worker(
        self,
        connector: ComputeConnector,
        handle: WorkerHandle,
        *,
        estimated_cost: float,
    ) -> None:
        """Terminate an ephemeral eval VM and record `TERMINATED` in `GlobalLeaseDB`."""
        if self.lease_manager is not None:
            with contextlib.suppress(Exception):
                self.lease_manager.clear_jobs(handle.lease_id)
        global_db = self._resolve_global_db()
        if global_db is not None:
            with contextlib.suppress(Exception):
                global_db.transition_lease(handle.lease_id, LeaseState.TERMINATING)

        term_err: Exception | None = None
        try:
            connector.terminate(handle)
        except Exception as exc:
            term_err = exc
            logger.warning(
                "Failed to terminate ephemeral eval VM lease %s: %s", handle.lease_id, exc
            )

        if global_db is not None:
            meta_update = {"terminate_error": str(term_err)} if term_err is not None else None
            with contextlib.suppress(Exception):
                global_db.transition_lease(
                    handle.lease_id,
                    LeaseState.TERMINATED,
                    estimated_cost=estimated_cost,
                    metadata_update=meta_update,
                )

    # ------------------------------------------------------------------
    # Clean host-side `python -I` grading worker invocation
    # ------------------------------------------------------------------

    def _invoke_grade_worker(
        self,
        payload: dict[str, Any],
        scratch_root: Path,
    ) -> dict[str, Any]:
        """Run `weave.lab._grade_worker` strictly via `python -I` with scrubbed host env."""
        req_path = scratch_root / f"grade_req_{uuid.uuid4().hex[:8]}.json"
        out_path = scratch_root / f"grade_out_{uuid.uuid4().hex[:8]}.json"
        atomic_write_text(req_path, canonical_json(payload) + "\n", mode=0o600)

        cmd = [
            sys.executable,
            "-I",
            "-m",
            "weave.lab._grade_worker",
            "--request",
            str(req_path),
            "--output",
            str(out_path),
        ]
        scrubbed_env = {"PATH": os.environ.get("PATH", "")}

        try:
            proc = subprocess.run(
                cmd,
                cwd=str(self.paths.lab_home),
                env=scrubbed_env,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=self._scorer_timeout_s,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            timeout_desc = (
                f"{self._scorer_timeout_s:.1f}s"
                if self._scorer_timeout_s is not None
                else f"{exc.timeout}s"
            )
            raise GraderError(
                f"Isolated host scorer timed out after {timeout_desc}"
            ) from exc

        result_data: dict[str, Any] | None = None
        if out_path.is_file() and not os.path.islink(out_path):
            with contextlib.suppress(Exception):
                raw_obj = out_path.read_text(encoding="utf-8")
                parsed = json.loads(raw_obj)
                if isinstance(parsed, dict):
                    result_data = parsed

        if proc.returncode != 0 or result_data is None or not result_data.get("ok"):
            err_type = str(result_data.get("error_type", "")) if result_data else ""
            err_msg = (
                str(result_data.get("error", ""))
                if result_data and result_data.get("error")
                else (proc.stderr.strip() or proc.stdout.strip() or f"rc={proc.returncode}")
            )
            if err_type == "ValueError":
                raise PredictionValidationError(f"Host scorer validation failed: {err_msg}")
            if err_type == "SymlinkViolationError":
                raise SymlinkViolationError(err_msg)
            raise GraderError(
                f"Isolated host scorer failed ({err_type or proc.returncode}): {err_msg}"
            )

        if result_data.get("isolated") is not True:
            raise GraderError("Host scorer did not confirm Python isolated mode (-I)")
        return result_data

    # ------------------------------------------------------------------
    # Feedback gating & receipt construction
    # ------------------------------------------------------------------

    def _find_best_revealed_ladder_score(self, higher_is_better: bool) -> float | None:
        prior = self.ledger.db.list_sanitized_evals()
        best: float | None = None
        for rec in prior:
            if rec.primary_metric != self.policy.primary_metric:
                continue
            if rec.redacted or rec.primary_score is None:
                continue
            if has_limit_violation(rec.audit_flags):
                continue
            score = safe_finite_float(rec.primary_score)
            if score is None:
                continue
            if (
                best is None
                or (higher_is_better and score > best)
                or (not higher_is_better and score < best)
            ):
                best = score
        return best

    def _build_agent_receipt(self, raw_receipt: EvalReceipt) -> EvalReceipt:
        mode = self.policy.feedback_mode
        if mode == FeedbackMode.FULL:
            return raw_receipt

        if mode == FeedbackMode.LADDER:
            if has_limit_violation(raw_receipt.audit_flags):
                fb_msg = (
                    "limit_exceeded"
                    if has_resource_limit_violation(raw_receipt.audit_flags)
                    else "no_significant_improvement"
                )
                return redact_eval_receipt(
                    raw_receipt.model_copy(update={"feedback_message": fb_msg}),
                    FeedbackMode.LADDER,
                )
            best_revealed = self._find_best_revealed_ladder_score(raw_receipt.higher_is_better)
            revealed, reported = apply_ladder_feedback(
                raw_receipt.primary_score,
                best_revealed,
                step=self.policy.ladder_step,
                higher_is_better=raw_receipt.higher_is_better,
            )
            if revealed:
                return raw_receipt.model_copy(
                    update={
                        "feedback_mode": FeedbackMode.LADDER,
                        "redacted": False,
                        "primary_score": reported,
                        "feedback_message": "improved",
                    }
                )
            return redact_eval_receipt(
                raw_receipt.model_copy(update={"feedback_message": "no_significant_improvement"}),
                FeedbackMode.LADDER,
            )

        # FeedbackMode.THRESHOLDOUT
        assert raw_receipt.oof_score is not None
        if raw_receipt.primary_score is None:
            return redact_eval_receipt(
                raw_receipt.model_copy(update={"feedback_message": "non_finite_or_missing_score"}),
                FeedbackMode.THRESHOLDOUT,
            )
        state = getattr(self, "_thresholdout_state", None)
        if state is None:
            state = ThresholdoutState(
                max_above_threshold_queries=max(
                    1, int(self.policy.max_val_evals) + int(self.policy.baseline_max_evals)
                )
            )
            self._thresholdout_state = state
        reported_score, diverged = apply_thresholdout_feedback(
            raw_receipt.oof_score,
            raw_receipt.primary_score,
            threshold=self.policy.thresholdout_threshold,
            sigma=self.policy.thresholdout_sigma,
            rng=self._thresholdout_rng,
            state=state,
        )
        self._persist_thresholdout_state()
        return raw_receipt.model_copy(
            update={
                "primary_score": reported_score,
                "feedback_mode": FeedbackMode.THRESHOLDOUT,
                "redacted": True,
                "feedback_message": (
                    "thresholdout_diverged_noised" if diverged else "thresholdout_within_threshold"
                ),
                "oof_val_gap": None,
                "oof_val_gap_band": None,
                "secondary_metrics": {},
                "bootstrap_ci": None,
                "sbs_score": None,
                "max_error_corr_to_prior": None,
                "most_complementary_eval_id": None,
                "most_complementary_error_corr": None,
                "audit_flags": strip_metric_limit_flags(raw_receipt.audit_flags),
            }
        )

    def _collect_prior_evals_for_diversity(
        self,
        *,
        current_eval_id: int,
        prepared: PreparedSplitFiles,
    ) -> list[dict[str, Any]]:
        """Collect archived Zone 1 prior predictions and error signatures for diversity scoring."""
        ext = prepared.prediction_file_ext
        priors_out: list[dict[str, Any]] = []
        for rec in self.ledger.db.list_evals():
            if rec.eval_id == current_eval_id or rec.primary_score is None:
                continue
            if rec.primary_metric != self.policy.primary_metric:
                continue
            ev_dir = self.paths.archive_dir / f"eval_{rec.eval_id:04d}"
            sig_path = ev_dir / "error_signature.npz"
            sig_str = (
                str(sig_path)
                if (not os.path.islink(sig_path) and sig_path.is_file())
                else None
            )
            preds_str: str | None = None
            pred_cands = [ev_dir / f"val_preds_unpermuted{ext}"]
            if ext != ".parquet":
                pred_cands.append(ev_dir / "val_preds_unpermuted.parquet")
            for cand in pred_cands:
                if not os.path.islink(cand) and cand.is_file():
                    preds_str = str(cand)
                    break
            if sig_str is None and preds_str is None:
                continue
            priors_out.append(
                {
                    "eval_id": rec.eval_id,
                    "branch_id": rec.branch_id,
                    "primary_score": rec.primary_score,
                    "signature_path": sig_str,
                    "preds_path": preds_str,
                }
            )
        return priors_out

    def _resolve_baseline_preds_path(
        self, prepared: PreparedSplitFiles | None = None
    ) -> Path | None:
        cand_id = self.ledger.db.get_best_eval_id()
        if cand_id is None:
            prior = self.ledger.db.list_evals()
            if prior:
                cand_id = prior[0].eval_id
        if cand_id is None:
            return None
        eval_dir = self.paths.archive_dir / f"eval_{cand_id:04d}"
        ext = prepared.prediction_file_ext if prepared is not None else ".parquet"
        candidates = [eval_dir / f"val_preds_unpermuted{ext}"]
        if ext != ".parquet":
            candidates.append(eval_dir / "val_preds_unpermuted.parquet")
        for cand_path in candidates:
            if cand_path.is_file() and not os.path.islink(cand_path):
                return cand_path
        return None

    # ------------------------------------------------------------------
    # Public API: run_val_eval
    # ------------------------------------------------------------------

    def run_val_eval(
        self,
        req: EvalRequest,
        *,
        stop_event: threading.Event | None = None,
        on_wait_event: Callable[[dict[str, Any]], None] | None = None,
    ) -> tuple[EvalReceipt, EvalReceipt]:
        """Execute blinded validation eval, score in `python -I`, commit ledger, return receipts."""
        slot_reserved = False
        slot_phase = req.phase
        slot_branch_key: tuple[str, int] | None = None

        def _release_reserved_slot_locked() -> None:
            nonlocal slot_reserved
            if not slot_reserved:
                return
            if slot_phase == "baseline":
                self._inflight_baseline_evals = max(0, self._inflight_baseline_evals - 1)
            else:
                self._inflight_research_evals = max(0, self._inflight_research_evals - 1)
            if slot_branch_key is not None:
                rem = self._inflight_branch_round_evals.get(slot_branch_key, 0) - 1
                if rem <= 0:
                    self._inflight_branch_round_evals.pop(slot_branch_key, None)
                else:
                    self._inflight_branch_round_evals[slot_branch_key] = rem
            slot_reserved = False

        # Phase 1 (short lock): preflight integrity/caps, stop check, and in-flight slot reservation
        with self._eval_lock:
            if stop_event is not None and stop_event.is_set():
                raise ConnectorCancelledError("Evaluation cancelled before start")
            self._validate_eval_preflight(
                req,
                inflight_baseline=self._inflight_baseline_evals,
                inflight_research=self._inflight_research_evals,
            )
            effective_ws, effective_wt, effective_branch_id = self._resolve_effective_workspace(req)
            if (
                effective_branch_id is not None
                and req.round_id is not None
                and req.branch_round_eval_cap is not None
            ):
                slot_branch_key = (effective_branch_id, req.round_id)
                used_branch_round = self.ledger.db.count_evals(
                    phases=("research",),
                    branch_id=effective_branch_id,
                    round_id=req.round_id,
                ) + self._inflight_branch_round_evals.get(slot_branch_key, 0)
                if used_branch_round >= req.branch_round_eval_cap:
                    raise EvalLimitExceededError(
                        f"Branch {effective_branch_id!r} round {req.round_id} eval cap reached "
                        f"({used_branch_round}/{req.branch_round_eval_cap})"
                    )
            prepared = self._resolve_prepared_splits()
            if slot_phase == "baseline":
                self._inflight_baseline_evals += 1
            else:
                self._inflight_research_evals += 1
            if slot_branch_key is not None:
                self._inflight_branch_round_evals[slot_branch_key] = (
                    self._inflight_branch_round_evals.get(slot_branch_key, 0) + 1
                )
            slot_reserved = True

        run_tag = uuid.uuid4().hex[:8]
        eval_scratch = self.paths.scratch_dir / f"eval_run_{run_tag}"
        eval_scratch.mkdir(parents=True, exist_ok=True)
        os.chmod(eval_scratch, 0o700)

        try:
            # Phase 2 (unlocked): snapshot code/ckpt, GPU capacity waits, VM provisioning,
            # predict.py execution, and isolated `python -I` prediction validation.
            if stop_event is not None and stop_event.is_set():
                raise ConnectorCancelledError("Evaluation cancelled before execution")

            # 1. Validate inputs/checkpoint upfront BEFORE snapshotting or provisioning VMs
            remote_ckpt_path: str | None = None
            local_ckpt_src: Path | None = None
            if req.checkpoint is not None:
                if req.checkpoint.startswith("remote:"):
                    if req.backend == "local":
                        raise PredictionValidationError(
                            "remote: checkpoint paths require a remote backend (not 'local')"
                        )
                    remote_ckpt_path = _validate_remote_posix_path(
                        req.checkpoint.removeprefix("remote:")
                    )
                    if effective_branch_id is not None:
                        existing_warm: WorkerHandle | None = None
                        with contextlib.suppress(KeyError):
                            existing_warm = self.lease_manager.get_active_warm_worker(
                                req.backend,
                                branch_id=effective_branch_id,
                            )
                        _preflight_branch_remote_checkpoint_path(
                            remote_ckpt_path,
                            branch_id=effective_branch_id,
                            existing_warm=existing_warm,
                        )
                else:
                    local_ckpt_src = _resolve_worktree_artifact_no_symlinks(
                        req.checkpoint, effective_wt
                    )

            public_preds_src: Path | None = None
            if req.preds is not None:
                public_preds_src = _resolve_worktree_artifact_no_symlinks(
                    req.preds, effective_wt
                )
                if not public_preds_src.is_file():
                    raise PredictionValidationError(
                        f"Predictions path must be a regular file: {public_preds_src}"
                    )

            # 2. Snapshot code (symlink-banned, excluding runtime/memory dirs) & optional local ckpt
            code_snapshot_dir = eval_scratch / "code_snapshot"
            code_tree_sha256 = effective_ws.snapshot_code(
                code_snapshot_dir,
                extra_excludes=(local_ckpt_src,) if local_ckpt_src is not None else (),
            )
            git_commit = (
                effective_ws.head_commit()
                if effective_ws.has_git_repo()
                else None
            )

            ckpt_snapshot_dir: Path | None = None
            if local_ckpt_src is not None:
                ckpt_dst = (
                    eval_scratch / "ckpt_snapshot" / local_ckpt_src.name
                    if local_ckpt_src.is_file()
                    else eval_scratch / "ckpt_snapshot"
                )
                ckpt_snapshot_dir = _copy_tree_or_file_nofollow(local_ckpt_src, ckpt_dst)

            # 3. Produce predictions via one of the 3 paths (public-preds / local Zone 3 / remote)
            pred_ext = prepared.prediction_file_ext
            raw_val_preds = eval_scratch / "out" / f"val_preds{pred_ext}"
            raw_rc_preds: Path | None = None
            run_rc = bool(
                self.policy.rc_consistency_enabled
                and prepared.rc_val_inputs_path is not None
                and prepared.rc_val_inputs_path.exists()
            )
            infer_s = 0.0
            compute_cost = 0.0
            eval_lease_id: str | None = None
            resolved_gpu = req.gpu
            archive_ckpt_src: Path | None = ckpt_snapshot_dir

            if public_preds_src is not None:
                # public-val-inputs direct submission: copy with O_NOFOLLOW & validate strictly!
                ext = "".join(public_preds_src.suffixes)
                raw_val_preds = eval_scratch / "out" / f"val_preds{ext}"
                _copy_regular_file_nofollow(public_preds_src, raw_val_preds)
                run_rc = False
            elif req.backend == "local":
                infer_s = self._run_local_zone3_predict(
                    code_dir=code_snapshot_dir,
                    checkpoint_src=ckpt_snapshot_dir,
                    input_path=prepared.val_inputs_path,
                    output_file=raw_val_preds,
                    scratch_root=eval_scratch,
                    input_mount_dir=prepared.val_inputs_mount_dir,
                    mount_workspace_envs=True,
                    worktree_dir=effective_wt,
                )
                if run_rc and prepared.rc_val_inputs_path is not None:
                    raw_rc_preds = eval_scratch / "out_rc" / f"rc_preds{pred_ext}"
                    self._run_local_zone3_predict(
                        code_dir=code_snapshot_dir,
                        checkpoint_src=ckpt_snapshot_dir,
                        input_path=prepared.rc_val_inputs_path,
                        output_file=raw_rc_preds,
                        scratch_root=eval_scratch,
                        input_mount_dir=prepared.rc_val_inputs_mount_dir,
                        mount_workspace_envs=True,
                        worktree_dir=effective_wt,
                    )
            else:
                connector = self._resolve_connector(req.backend)
                target_pool = req.gpu_pool or ([req.gpu] if req.gpu else None)
                primary_gpu = target_pool[0] if target_pool else None
                resource_spec = ResourceSpec(
                    backend=req.backend,
                    gpu=primary_gpu,
                    allow_high_burn=self.policy.allow_high_burn,
                )
                max_burn_rate_per_hr = (
                    None if self.policy.allow_high_burn else float(HIGH_BURN_RATE_THRESHOLD)
                )
                use_separate_vm = bool(req.separate_eval_vm or self.policy.separate_eval_vm)

                input_passes: list[tuple[str, Path, Path | None, Path]] = [
                    ("val", prepared.val_inputs_path, prepared.val_inputs_mount_dir, raw_val_preds)
                ]
                if run_rc and prepared.rc_val_inputs_path is not None:
                    raw_rc_preds = eval_scratch / "out_rc" / f"rc_preds{pred_ext}"
                    input_passes.append(
                        (
                            "rc",
                            prepared.rc_val_inputs_path,
                            prepared.rc_val_inputs_mount_dir,
                            raw_rc_preds,
                        )
                    )

                if use_separate_vm:
                    # Snapshot declarative lockfiles so the fresh ephemeral VM materializes env.
                    worktree_env_dir, worktree_env_sha = self._snapshot_worktree_env_dir(
                        eval_scratch / "worktree_env",
                        worktree_dir=effective_wt,
                    )

                    # If checkpoint lives on the warm worker, pull it to Zone 1 first WITHOUT
                    # recycling a warm worker of a different GPU shape.
                    if remote_ckpt_path is not None:
                        warm_handle = self._resolve_active_warm_worker(
                            req.backend,
                            resource_spec,
                            branch_id=effective_branch_id,
                            max_lease_budget=req.max_lease_budget,
                            acquire_timeout_s=req.acquire_timeout_s,
                            stop_event=stop_event,
                            on_wait_event=on_wait_event,
                            max_burn_rate_per_hr=max_burn_rate_per_hr,
                        )
                        if effective_branch_id is not None:
                            remote_ckpt_path = _resolve_branch_remote_checkpoint_path(
                                remote_ckpt_path,
                                handle=warm_handle,
                                branch_id=effective_branch_id,
                            )
                        else:
                            remote_ckpt_path = _resolve_single_branch_remote_checkpoint_path(
                                remote_ckpt_path,
                                handle=warm_handle,
                            )
                        pulled_ckpt = self._pull_remote_checkpoint_from_warm(
                            connector,
                            warm_handle,
                            remote_ckpt_path,
                            run_tag,
                            eval_scratch / "pulled_remote_ckpt",
                        )
                        ckpt_snapshot_dir = pulled_ckpt
                        archive_ckpt_src = pulled_ckpt
                        remote_ckpt_path = None

                    ephemeral_handle = self._provision_ephemeral_eval_worker(
                        connector,
                        resource_spec,
                        eval_tag=run_tag,
                        branch_id=effective_branch_id,
                        max_lease_budget=req.max_lease_budget,
                        gpu_pool=target_pool,
                        acquire_timeout_s=req.acquire_timeout_s,
                        stop_event=stop_event,
                        on_wait_event=on_wait_event,
                        max_burn_rate_per_hr=max_burn_rate_per_hr,
                    )
                    if self._resolve_global_db() is not None:
                        eval_lease_id = ephemeral_handle.lease_id
                    resolved_gpu = normalize_gpu_shape(ephemeral_handle.gpu_shape) or primary_gpu
                    t_vm_start = time.monotonic()
                    try:
                        times = self._run_remote_eval_passes(
                            connector,
                            ephemeral_handle,
                            eval_tag=run_tag,
                            code_snapshot_dir=code_snapshot_dir,
                            local_ckpt=ckpt_snapshot_dir,
                            remote_ckpt_path=None,
                            input_specs=input_passes,
                            env_dir=worktree_env_dir,
                            env_sha256=worktree_env_sha,
                            clean_pgids=False,
                        )
                        infer_s = times.get("val", 0.0)
                    finally:
                        vm_elapsed_hr = max(0.0, (time.monotonic() - t_vm_start) / 3600.0)
                        compute_cost = vm_elapsed_hr * ephemeral_handle.burn_rate_per_hr
                        self._terminate_ephemeral_eval_worker(
                            connector,
                            ephemeral_handle,
                            estimated_cost=compute_cost,
                        )
                else:
                    # If target_pool is None, reuse the active warm worker of any GPU shape
                    # so `weave eval --backend colab --checkpoint remote:<path>` never wipes
                    # the active training VM. If an explicit GPU/pool is requested
                    # with a remote checkpoint, pull the checkpoint into Zone 1 before switching.
                    if target_pool is None:
                        warm_handle = self._resolve_active_warm_worker(
                            req.backend,
                            resource_spec,
                            branch_id=effective_branch_id,
                            max_lease_budget=req.max_lease_budget,
                            acquire_timeout_s=req.acquire_timeout_s,
                            stop_event=stop_event,
                            on_wait_event=on_wait_event,
                            max_burn_rate_per_hr=max_burn_rate_per_hr,
                        )
                    else:
                        if remote_ckpt_path is not None:
                            active_warm = self.lease_manager.get_active_warm_worker(
                                req.backend,
                                branch_id=effective_branch_id,
                            )
                            if (
                                active_warm is not None
                                and normalize_gpu_shape(active_warm.gpu_shape) not in target_pool
                            ):
                                if effective_branch_id is not None:
                                    remote_ckpt_path = _resolve_branch_remote_checkpoint_path(
                                        remote_ckpt_path,
                                        handle=active_warm,
                                        branch_id=effective_branch_id,
                                    )
                                else:
                                    remote_ckpt_path = (
                                        _resolve_single_branch_remote_checkpoint_path(
                                            remote_ckpt_path,
                                            handle=active_warm,
                                        )
                                    )
                                pulled_ckpt = self._pull_remote_checkpoint_from_warm(
                                    connector,
                                    active_warm,
                                    remote_ckpt_path,
                                    run_tag,
                                    eval_scratch / "pulled_remote_ckpt",
                                )
                                ckpt_snapshot_dir = pulled_ckpt
                                archive_ckpt_src = pulled_ckpt
                                remote_ckpt_path = None
                        warm_handle = self.lease_manager.acquire_warm_worker(
                            req.backend,
                            resource_spec,
                            max_lease_budget=req.max_lease_budget,
                            branch_id=effective_branch_id,
                            gpu_pool=target_pool,
                            acquire_timeout_s=req.acquire_timeout_s,
                            stop_event=stop_event,
                            on_wait_event=on_wait_event,
                            max_burn_rate_per_hr=max_burn_rate_per_hr,
                            reuse_any_gpu=False,
                        )
                    if remote_ckpt_path is not None:
                        if effective_branch_id is not None:
                            remote_ckpt_path = _resolve_branch_remote_checkpoint_path(
                                remote_ckpt_path,
                                handle=warm_handle,
                                branch_id=effective_branch_id,
                            )
                        else:
                            remote_ckpt_path = _resolve_single_branch_remote_checkpoint_path(
                                remote_ckpt_path,
                                handle=warm_handle,
                            )
                    if self._resolve_global_db() is not None:
                        eval_lease_id = warm_handle.lease_id
                    resolved_gpu = normalize_gpu_shape(warm_handle.gpu_shape) or primary_gpu
                    if remote_ckpt_path is not None:
                        pulled_ckpt = self._pull_remote_checkpoint_from_warm(
                            connector,
                            warm_handle,
                            remote_ckpt_path,
                            run_tag,
                            eval_scratch / "pulled_remote_ckpt",
                        )
                        ckpt_snapshot_dir = pulled_ckpt
                        archive_ckpt_src = pulled_ckpt
                        remote_ckpt_path = None
                    job_id = f"eval-{run_tag}-{uuid.uuid4().hex[:6]}"
                    self.lease_manager.begin_job(warm_handle.lease_id, job_id)
                    t_remote_start = time.monotonic()
                    try:
                        with self._eval_grace_context(connector, warm_handle.lease_id):
                            times = self._run_remote_eval_passes(
                                connector,
                                warm_handle,
                                eval_tag=run_tag,
                                code_snapshot_dir=code_snapshot_dir,
                                local_ckpt=ckpt_snapshot_dir,
                                remote_ckpt_path=None,
                                input_specs=input_passes,
                                clean_pgids=True,
                            )
                            infer_s = times.get("val", 0.0)
                    finally:
                        elapsed_hr = max(0.0, (time.monotonic() - t_remote_start) / 3600.0)
                        compute_cost = elapsed_hr * warm_handle.burn_rate_per_hr
                        self.lease_manager.end_job(
                            warm_handle.lease_id,
                            job_id,
                            estimated_cost=compute_cost,
                        )

            # 4. Strictly validate prediction schema & un-permute strictly inside `python -I`
            unpermuted_val_target = eval_scratch / f"val_preds_unpermuted{pred_ext}"
            val_resp = self._invoke_grade_worker(
                {
                    "mode": "validate",
                    "task_name": self.task.name,
                    "prepared_splits": prepared.model_dump(mode="json"),
                    "raw_preds_path": str(raw_val_preds),
                    "unpermuted_out_path": str(unpermuted_val_target),
                    "is_rc": False,
                    "task_config": dict(self.policy.task_config),
                },
                eval_scratch,
            )
            unpermuted_val_preds = Path(str(val_resp["unpermuted_path"]))
            unpermuted_rc_preds: Path | None = None
            if raw_rc_preds is not None:
                unpermuted_rc_target = eval_scratch / f"rc_preds_unpermuted{pred_ext}"
                rc_resp = self._invoke_grade_worker(
                    {
                        "mode": "validate",
                        "task_name": self.task.name,
                        "prepared_splits": prepared.model_dump(mode="json"),
                        "raw_preds_path": str(raw_rc_preds),
                        "unpermuted_out_path": str(unpermuted_rc_target),
                        "is_rc": True,
                        "task_config": dict(self.policy.task_config),
                    },
                    eval_scratch,
                )
                unpermuted_rc_preds = Path(str(rc_resp["unpermuted_path"]))

            # Measure total shipped bundle (code_snapshot + checkpoint) without double-counting.
            ckpt_mb = _compute_bundle_size_mb(code_snapshot_dir, archive_ckpt_src)

            if stop_event is not None and stop_event.is_set():
                raise ConnectorCancelledError("Evaluation cancelled before commit")

            # Phase 3 (serialized commit lock): allocate sequential eval_id, archive, score, commit
            with self._eval_lock:
                if stop_event is not None and stop_event.is_set():
                    raise ConnectorCancelledError("Evaluation cancelled before commit")
                self._verify_policy_integrity()
                try:
                    self.ledger._verify_writable_chains()
                except (ValueError, SymlinkViolationError) as exc:
                    raise GraderError(str(exc)) from exc

                eval_id = self.ledger.db.next_eval_id()
                archived_eval_dir: Path | None = None
                eval_committed = False
                try:
                    # 5. Archive code snapshot, checkpoint, lockfiles, and Zone 1 unpermuted preds
                    eval_archive_dir = self.paths.archive_dir / f"eval_{eval_id:04d}"
                    if os.path.islink(eval_archive_dir):
                        raise SymlinkViolationError(
                            f"Symlink disallowed in archive dir: {eval_archive_dir}"
                        )
                    archived_eval_dir = eval_archive_dir
                    archive_manifest = effective_ws.archive_eval_artifacts(
                        eval_id,
                        code_snapshot_dir,
                        archive_ckpt_src,
                        effective_wt,
                    )
                    archived_preds_dst = (
                        archive_manifest.archive_dir / f"val_preds_unpermuted{pred_ext}"
                    )
                    _copy_regular_file_nofollow(
                        unpermuted_val_preds, archived_preds_dst, mode=0o444
                    )
                    for stale_preds in archive_manifest.archive_dir.glob(
                        "val_preds_unpermuted.*"
                    ):
                        if stale_preds != archived_preds_dst and not os.path.islink(stale_preds):
                            stale_preds.unlink(missing_ok=True)

                    # 6. Score strictly on Zone 1 inside isolated `python -I` subprocess
                    anchors = self.ledger.db.get_anchors()
                    trivial_score = _extract_anchor_score(anchors, "trivial")
                    if self.policy.reference_score is not None:
                        reference_score: float | None = self.policy.reference_score
                    else:
                        ref_anchor = _extract_anchor_score(anchors, "reference")
                        reference_score = (
                            ref_anchor
                            if ref_anchor is not None
                            else _extract_anchor_score(anchors, "auto_baseline")
                        )
                    baseline_preds_path = self._resolve_baseline_preds_path(prepared)
                    signature_scratch_path = eval_scratch / "error_signature.npz"
                    prior_evals_for_div = self._collect_prior_evals_for_diversity(
                        current_eval_id=eval_id,
                        prepared=prepared,
                    )

                    worker_resp = self._invoke_grade_worker(
                        {
                            "mode": "val",
                            "task_name": self.task.name,
                            "prepared_splits": prepared.model_dump(mode="json"),
                            "predictions_path": str(unpermuted_val_preds),
                            "primary_metric": self.policy.primary_metric,
                            "baseline_predictions_path": (
                                str(baseline_preds_path)
                                if baseline_preds_path is not None
                                else None
                            ),
                            "rc_predictions_path": (
                                str(unpermuted_rc_preds)
                                if unpermuted_rc_preds is not None
                                else None
                            ),
                            "trivial_score": trivial_score,
                            "reference_score": reference_score,
                            "n_resamples": self._n_bootstrap_resamples,
                            "seed": self._seed,
                            "task_config": dict(self.policy.task_config),
                            "signature_out_path": str(signature_scratch_path),
                            "prior_evals": prior_evals_for_div,
                            "branch_id": effective_branch_id,
                        },
                        eval_scratch,
                    )
                    report = EvalReport.model_validate(worker_resp["report"])

                    # 7. Archive signature & construct Zone 1 raw + sanitized receipts
                    secondary: dict[str, Any] = dict(report.secondary_metrics)
                    if report.calibration and "calibration" not in secondary:
                        secondary["calibration"] = report.calibration

                    max_err_corr: float | None = None
                    most_comp_id: int | None = None
                    most_comp_corr: float | None = None
                    diversity_pairs: list[dict[str, Any]] = []
                    div_raw = worker_resp.get("diversity")
                    if isinstance(div_raw, Mapping) and report.primary_score is not None:
                        if (
                            signature_scratch_path.is_file()
                            and not os.path.islink(signature_scratch_path)
                        ):
                            _copy_regular_file_nofollow(
                                signature_scratch_path,
                                archive_manifest.archive_dir / "error_signature.npz",
                                mode=0o444,
                            )
                        max_err_corr = safe_finite_float(
                            div_raw.get("max_error_corr_to_prior")
                        )
                        raw_comp_id = div_raw.get("most_complementary_eval_id")
                        if (
                            isinstance(raw_comp_id, int)
                            and not isinstance(raw_comp_id, bool)
                            and raw_comp_id >= 1
                        ):
                            most_comp_id = raw_comp_id
                        most_comp_corr = safe_finite_float(
                            div_raw.get("most_complementary_error_corr")
                        )
                        secondary["diversity"] = {
                            "max_error_corr_to_prior": max_err_corr,
                            "most_complementary_eval_id": most_comp_id,
                            "most_complementary_error_corr": most_comp_corr,
                            "binned_error_corr_to_complementary": safe_finite_float(
                                div_raw.get("binned_error_corr_to_complementary")
                            ),
                            "n_prior_compared": int(div_raw.get("n_prior_compared") or 0),
                            "signature_kind": div_raw.get("signature_kind"),
                        }
                        raw_pairs = div_raw.get("pairs")
                        if isinstance(raw_pairs, list):
                            diversity_pairs = [
                                dict(p) for p in raw_pairs if isinstance(p, Mapping)
                            ]

                    secondary_clean = cast(dict[str, Any], sanitize_json_numbers(secondary))

                    oof_val_gap: float | None = None
                    if req.oof_score is not None and report.primary_score is not None:
                        oof_val_gap = float(req.oof_score - report.primary_score)
                    oof_val_gap_band = _classify_oof_val_gap_band(
                        req.oof_score, report.primary_score
                    )

                    combined_audit_flags = list(report.audit_flags)
                    for flag in check_eval_limits(
                        self.policy.eval_limits,
                        infer_s=infer_s,
                        ckpt_mb=ckpt_mb,
                        secondary_metrics=secondary_clean,
                    ):
                        if flag not in combined_audit_flags:
                            combined_audit_flags.append(flag)

                    phase_lit: Literal["baseline", "research"] = (
                        "baseline" if req.phase == "baseline" else "research"
                    )
                    raw_receipt = EvalReceipt(
                        eval_id=eval_id,
                        lab_id=self.policy.lab_id,
                        branch_id=effective_branch_id,
                        round_id=req.round_id,
                        phase=phase_lit,
                        primary_metric=report.primary_metric,
                        higher_is_better=report.higher_is_better,
                        primary_score=report.primary_score,
                        feedback_mode=self.policy.feedback_mode,
                        redacted=False,
                        feedback_message=None,
                        oof_score=req.oof_score,
                        oof_val_gap=oof_val_gap,
                        oof_val_gap_band=oof_val_gap_band,
                        secondary_metrics=secondary_clean,
                        bootstrap_ci=report.bootstrap_ci,
                        sbs_score=report.sbs_score,
                        max_error_corr_to_prior=max_err_corr,
                        most_complementary_eval_id=most_comp_id,
                        most_complementary_error_corr=most_comp_corr,
                        infer_s=infer_s,
                        ckpt_mb=ckpt_mb,
                        compute_cost=compute_cost,
                        lease_id=eval_lease_id,
                        backend=req.backend,
                        gpu_shape=resolved_gpu,
                        isolation_tier=self.policy.isolation_tier,
                        eval_isolation_mode=self.policy.eval_isolation_mode,
                        git_commit=archive_manifest.git_commit or git_commit,
                        code_tree_sha256=archive_manifest.code_tree_sha256 or code_tree_sha256,
                        checkpoint_sha256=archive_manifest.checkpoint_sha256,
                        audit_flags=combined_audit_flags,
                    )
                    agent_receipt = self._build_agent_receipt(raw_receipt)

                    # 8. Commit atomically to SQLite WAL + hash-chained ledger(s) + :ro mirror
                    self.ledger.append_eval(raw_receipt, sanitized_receipt=agent_receipt)
                    eval_committed = True
                    _release_reserved_slot_locked()
                    for pair in diversity_pairs:
                        prior_eid = pair.get("eval_id")
                        if (
                            isinstance(prior_eid, int)
                            and not isinstance(prior_eid, bool)
                            and prior_eid >= 1
                        ):
                            self.ledger.db.upsert_eval_diversity_pair(
                                eval_id,
                                prior_eid,
                                report.primary_metric,
                                error_corr=safe_finite_float(pair.get("error_corr")),
                                blend_score=safe_finite_float(pair.get("blend_score")),
                                best_single_score=safe_finite_float(
                                    pair.get("best_single_score")
                                ),
                                blend_gain=safe_finite_float(pair.get("blend_gain")),
                            )
                    return raw_receipt, agent_receipt
                finally:
                    if (
                        archived_eval_dir is not None
                        and not eval_committed
                        and not os.path.islink(archived_eval_dir)
                        and self.ledger.db.get_eval(eval_id) is None
                    ):
                        shutil.rmtree(archived_eval_dir, ignore_errors=True)
        finally:
            if slot_reserved:
                with self._eval_lock:
                    _release_reserved_slot_locked()
            shutil.rmtree(eval_scratch, ignore_errors=True)

    # ------------------------------------------------------------------
    # Public API: run_sealed_test (host-only OOD evaluation of archived eval_id)
    # ------------------------------------------------------------------

    def _load_verified_archive_manifest(self, eval_id: int) -> EvalArchiveManifest:
        return load_verified_archive_manifest(self.paths, eval_id)

    def _validate_sealed_test_backend_and_gpu(
        self,
        *,
        backend: str,
        gpu: str | None,
        gpu_pool: Sequence[str] | None,
    ) -> tuple[list[str] | None, str | None]:
        if backend not in self.policy.allowed_backends:
            raise GraderError(
                f"Backend {backend!r} is disallowed by policy "
                f"(allowed: {self.policy.allowed_backends})"
            )
        target_pool: list[str] | None = None
        if gpu_pool is not None:
            target_pool = parse_gpu_pool(gpu_pool)
            if not target_pool:
                raise ValueError("gpu_pool must not be empty")
        elif gpu is not None:
            parsed_gpu = parse_gpu_pool(gpu)
            target_pool = parsed_gpu or None
        self._validate_gpu_candidates(target_pool or [], backend=backend)
        primary_gpu = target_pool[0] if target_pool else None
        return target_pool, primary_gpu

    def _resolve_sealed_test_task_config(
        self,
        task_config_overrides: Mapping[str, Any] | None,
    ) -> dict[str, Any]:
        effective_task_cfg: dict[str, Any] = dict(self.policy.task_config)
        if task_config_overrides:
            for key, val in task_config_overrides.items():
                if isinstance(val, Mapping) and isinstance(
                    effective_task_cfg.get(key), Mapping
                ):
                    effective_task_cfg[key] = {
                        **dict(effective_task_cfg[key]),
                        **dict(val),
                    }
                else:
                    effective_task_cfg[key] = val
        effective_task_cfg.setdefault("primary_metric", self.policy.primary_metric)
        return effective_task_cfg

    def _prepare_sealed_test_suites(
        self,
        suites: Mapping[str, Path],
        prepared: PreparedSplitFiles,
        scratch_root: Path,
        effective_task_cfg: Mapping[str, Any],
    ) -> tuple[PreparedSplitFiles, list[tuple[str, Path, Path | None]]]:
        ood_inputs_map = dict(prepared.ood_inputs_paths)
        ood_labels_map = dict(prepared.ood_labels_paths)
        ood_mounts_map = dict(prepared.ood_inputs_mount_dirs)
        suite_inputs: list[tuple[str, Path, Path | None]] = []

        for suite_name, raw_path in sorted(suites.items()):
            in_path, lbl_path, mount_dir = self._prepare_ood_suite_pair(
                suite_name,
                Path(raw_path),
                prepared,
                scratch_root,
                task_config=effective_task_cfg,
            )
            ood_inputs_map[suite_name] = in_path
            ood_labels_map[suite_name] = lbl_path
            if mount_dir is not None:
                ood_mounts_map[suite_name] = mount_dir
            else:
                ood_mounts_map.pop(suite_name, None)
            suite_inputs.append((suite_name, in_path, mount_dir))

        effective_prepared = prepared.model_copy(
            update={
                "ood_inputs_paths": ood_inputs_map,
                "ood_labels_paths": ood_labels_map,
                "ood_inputs_mount_dirs": ood_mounts_map,
            }
        )
        return effective_prepared, suite_inputs

    def _replay_archive_manifests_on_suites(
        self,
        keyed_manifests: Sequence[tuple[str, EvalArchiveManifest]],
        suite_inputs: Sequence[tuple[str, Path, Path | None]],
        *,
        pred_ext: str,
        replay_scratch: Path,
        backend: str,
        primary_gpu: str | None,
        target_pool: list[str] | None,
        acquire_timeout_s: float | None,
        separate_eval_vm: bool,
        allow_over_budget: bool,
        stop_event: threading.Event | None = None,
        on_wait_event: Callable[[dict[str, Any]], None] | None = None,
        parallel_replay_workers: int = 1,
    ) -> tuple[dict[str, dict[str, Path]], dict[str, dict[str, float]], str | None]:
        """Replay keyed verified archive manifests with optional K-GPU parallel cluster fan-out."""
        if isinstance(parallel_replay_workers, bool) or not isinstance(
            parallel_replay_workers, int
        ):
            raise ValueError(
                f"parallel_replay_workers must be an int, got {parallel_replay_workers!r}"
            )
        if os.path.islink(replay_scratch):
            raise SymlinkViolationError(
                f"Symlink disallowed for replay_scratch: {replay_scratch}"
            )
        replay_scratch.mkdir(parents=True, exist_ok=True)
        os.chmod(replay_scratch, 0o700)

        dedup_runs: list[tuple[str, EvalArchiveManifest]] = []
        seen_pair_keys: set[tuple[str, Path]] = set()
        seen_by_key: dict[str, tuple[Path, EvalArchiveManifest]] = {}
        for raw_key, manifest in keyed_manifests:
            if not isinstance(raw_key, str) or not raw_key or "\x00" in raw_key:
                raise ValueError(f"Invalid keyed manifest key: {raw_key!r}")
            resolved_archive = manifest.archive_dir.expanduser().resolve()
            prev_entry = seen_by_key.get(raw_key)
            if prev_entry is not None:
                prev_archive, prev_manifest = prev_entry
                if (
                    prev_archive != resolved_archive
                    or prev_manifest.code_tree_sha256 != manifest.code_tree_sha256
                    or prev_manifest.checkpoint_sha256 != manifest.checkpoint_sha256
                ):
                    raise GraderError(
                        f"Conflicting archive manifests provided for key={raw_key!r}"
                    )
                continue
            pair_key = (raw_key, resolved_archive)
            if pair_key in seen_pair_keys:
                continue
            seen_pair_keys.add(pair_key)
            seen_by_key[raw_key] = (resolved_archive, manifest)
            dedup_runs.append((raw_key, manifest))

        if not dedup_runs:
            return {}, {}, primary_gpu

        prepared_runs: list[
            tuple[
                str,
                EvalArchiveManifest,
                Path,
                Path,
                Path | None,
                list[tuple[str, Path, Path | None, Path]],
                str,
            ]
        ] = []
        pred_paths_by_key: dict[str, dict[str, Path]] = {}
        infer_s_by_key: dict[str, dict[str, float]] = {}

        # Stage each manifest's archived code & checkpoint into its own member scratch upfront
        # so archive directories remain pristine :ro and invalid manifests fail before VM boot.
        for run_idx, (run_key, manifest) in enumerate(dedup_runs):
            if stop_event is not None and stop_event.is_set():
                raise ConnectorCancelledError("Sealed test replay cancelled")
            member_dirname = _make_replay_scratch_dirname(run_key, manifest.eval_id, run_idx)
            member_scratch = replay_scratch / member_dirname
            if os.path.islink(member_scratch):
                raise SymlinkViolationError(
                    f"Symlink disallowed for member_scratch: {member_scratch}"
                )
            member_scratch.mkdir(parents=True, exist_ok=True)
            os.chmod(member_scratch, 0o700)

            replay_code = _copy_tree_or_file_nofollow(
                manifest.code_snapshot_dir, member_scratch / "code_snapshot"
            )
            replay_ckpt: Path | None = None
            if manifest.checkpoint_dir is not None:
                replay_ckpt_dir = _copy_tree_or_file_nofollow(
                    manifest.checkpoint_dir, member_scratch / "checkpoint"
                )
                if manifest.checkpoint_file_name is not None:
                    fname = manifest.checkpoint_file_name
                    if "/" in fname or "\\" in fname or fname in {".", ".."}:
                        raise GraderError(
                            f"Invalid archived checkpoint_file_name: {fname!r}"
                        )
                    single_file = replay_ckpt_dir / fname
                    if os.path.islink(single_file) or not single_file.is_file():
                        raise GraderError(
                            f"Archived single-file checkpoint missing: {single_file}"
                        )
                    replay_ckpt = single_file
                else:
                    replay_ckpt = replay_ckpt_dir

            run_specs: list[tuple[str, Path, Path | None, Path]] = []
            pred_paths_by_suite: dict[str, Path] = {}
            for suite_name, in_path, mount_dir in suite_inputs:
                pred_out = (
                    member_scratch / "out" / suite_name / f"{suite_name}_preds{pred_ext}"
                )
                run_specs.append((suite_name, in_path, mount_dir, pred_out))
                pred_paths_by_suite[suite_name] = pred_out

            pred_paths_by_key[run_key] = pred_paths_by_suite
            eval_tag = _make_replay_eval_tag(run_key, manifest.eval_id, run_idx)
            prepared_runs.append(
                (
                    run_key,
                    manifest,
                    member_scratch,
                    replay_code,
                    replay_ckpt,
                    run_specs,
                    eval_tag,
                )
            )

        resolved_gpu = primary_gpu

        if backend == "local":
            for (
                run_key,
                _,
                member_scratch,
                replay_code,
                replay_ckpt,
                run_specs,
                _,
            ) in prepared_runs:
                member_infer: dict[str, float] = {}
                for suite_name, in_path, mount_dir, pred_out in run_specs:
                    if stop_event is not None and stop_event.is_set():
                        raise ConnectorCancelledError("Sealed test replay cancelled")
                    member_infer[suite_name] = self._run_local_zone3_predict(
                        code_dir=replay_code,
                        checkpoint_src=replay_ckpt,
                        input_path=in_path,
                        output_file=pred_out,
                        scratch_root=member_scratch,
                        input_mount_dir=mount_dir,
                        mount_workspace_envs=False,
                    )
                infer_s_by_key[run_key] = member_infer
            return pred_paths_by_key, infer_s_by_key, resolved_gpu

        if stop_event is not None and stop_event.is_set():
            raise ConnectorCancelledError("Sealed test replay cancelled")

        connector = self._resolve_connector(backend)
        resource_spec = ResourceSpec(
            backend=backend,
            gpu=primary_gpu,
            allow_high_burn=self.policy.allow_high_burn,
        )
        max_burn_rate_per_hr = (
            None if self.policy.allow_high_burn else float(HIGH_BURN_RATE_THRESHOLD)
        )
        use_separate = bool(
            separate_eval_vm or self.policy.separate_eval_vm or allow_over_budget
        )
        supports_parallel = bool(getattr(connector, "supports_parallel_replay", False))
        can_fan_out = (
            supports_parallel
            and len(prepared_runs) > 1
            and parallel_replay_workers > 1
        )

        if can_fan_out:
            n_workers = min(len(prepared_runs), parallel_replay_workers)
            cancel_event = threading.Event()
            bridge_done = threading.Event()
            bridge_thread: threading.Thread | None = None
            if stop_event is not None:
                if stop_event.is_set():
                    raise ConnectorCancelledError("Sealed test replay cancelled")

                def _bridge_stop() -> None:
                    while not bridge_done.is_set():
                        if stop_event.is_set():
                            cancel_event.set()
                            return
                        if stop_event.wait(timeout=0.02):
                            cancel_event.set()
                            return

                bridge_thread = threading.Thread(
                    target=_bridge_stop,
                    name="weave-replay-stop-bridge",
                    daemon=True,
                )
                bridge_thread.start()

            extra_runs: queue.Queue[
                tuple[
                    str,
                    EvalArchiveManifest,
                    Path,
                    Path,
                    Path | None,
                    list[tuple[str, Path, Path | None, Path]],
                    str,
                ]
            ] = queue.Queue()
            for overflow_run in prepared_runs[n_workers:]:
                extra_runs.put(overflow_run)

            results_lock = threading.Lock()
            error_lock = threading.Lock()
            first_error: BaseException | None = None
            worker_gpus: dict[int, str | None] = {}

            def _record_error(exc: BaseException) -> None:
                nonlocal first_error
                with error_lock:
                    if first_error is None or (
                        isinstance(first_error, ConnectorCancelledError)
                        and not isinstance(exc, ConnectorCancelledError)
                    ):
                        first_error = exc
                cancel_event.set()

            def _run_parallel_worker(
                worker_idx: int,
                initial_run: tuple[
                    str,
                    EvalArchiveManifest,
                    Path,
                    Path,
                    Path | None,
                    list[tuple[str, Path, Path | None, Path]],
                    str,
                ],
            ) -> None:
                ephemeral: WorkerHandle | None = None
                t_worker_start = 0.0
                try:
                    if cancel_event.is_set() or (stop_event is not None and stop_event.is_set()):
                        raise ConnectorCancelledError("Sealed test replay cancelled")
                    first_tag = initial_run[6]
                    worker_tag = (
                        first_tag
                        if n_workers == len(prepared_runs)
                        else f"oodw{worker_idx}_{first_tag}"
                    )
                    ephemeral = self._provision_ephemeral_eval_worker(
                        connector,
                        resource_spec,
                        eval_tag=worker_tag,
                        allow_over_budget=allow_over_budget,
                        gpu_pool=target_pool,
                        acquire_timeout_s=acquire_timeout_s,
                        stop_event=cancel_event,
                        on_wait_event=on_wait_event,
                        max_burn_rate_per_hr=max_burn_rate_per_hr,
                    )
                    t_worker_start = time.monotonic()
                    w_gpu = normalize_gpu_shape(ephemeral.gpu_shape) or primary_gpu
                    with results_lock:
                        worker_gpus[worker_idx] = w_gpu

                    if cancel_event.is_set() or (stop_event is not None and stop_event.is_set()):
                        raise ConnectorCancelledError("Sealed test replay cancelled")

                    current_run: (
                        tuple[
                            str,
                            EvalArchiveManifest,
                            Path,
                            Path,
                            Path | None,
                            list[tuple[str, Path, Path | None, Path]],
                            str,
                        ]
                        | None
                    ) = initial_run
                    while current_run is not None:
                        if cancel_event.is_set() or (
                            stop_event is not None and stop_event.is_set()
                        ):
                            raise ConnectorCancelledError("Sealed test replay cancelled")
                        (
                            run_key,
                            manifest,
                            _,
                            replay_code,
                            replay_ckpt,
                            run_specs,
                            run_tag,
                        ) = current_run
                        times = self._run_remote_eval_passes(
                            connector,
                            ephemeral,
                            eval_tag=run_tag,
                            code_snapshot_dir=replay_code,
                            local_ckpt=replay_ckpt,
                            remote_ckpt_path=None,
                            input_specs=run_specs,
                            env_dir=manifest.env_dir,
                            env_sha256=manifest.env_sha256,
                            clean_pgids=True,
                            stop_event=cancel_event,
                        )
                        with results_lock:
                            infer_s_by_key[run_key] = times
                        try:
                            current_run = extra_runs.get_nowait()
                        except queue.Empty:
                            current_run = None
                except BaseException as exc:
                    _record_error(exc)
                    raise
                finally:
                    if ephemeral is not None:
                        worker_hr = (
                            max(0.0, (time.monotonic() - t_worker_start) / 3600.0)
                            if t_worker_start > 0.0
                            else 0.0
                        )
                        self._terminate_ephemeral_eval_worker(
                            connector,
                            ephemeral,
                            estimated_cost=worker_hr * ephemeral.burn_rate_per_hr,
                        )

            headroom_fn = getattr(self.lease_manager, "ephemeral_headroom", None)
            headroom_ctx: contextlib.AbstractContextManager[Any] = (
                headroom_fn(n_workers) if callable(headroom_fn) else contextlib.nullcontext()
            )
            try:
                with (
                    headroom_ctx,
                    concurrent.futures.ThreadPoolExecutor(
                        max_workers=n_workers,
                        thread_name_prefix="weave-replay",
                    ) as executor,
                ):
                    futures = [
                        executor.submit(_run_parallel_worker, w_idx, prepared_runs[w_idx])
                        for w_idx in range(n_workers)
                    ]
                    try:
                        for fut in concurrent.futures.as_completed(futures):
                            try:
                                fut.result()
                            except BaseException as exc:
                                _record_error(exc)
                    except BaseException:
                        cancel_event.set()
                        raise
            finally:
                bridge_done.set()
                if bridge_thread is not None:
                    bridge_thread.join(timeout=1.0)

            if first_error is not None:
                raise first_error

            for w_idx in range(n_workers):
                cand_gpu = worker_gpus.get(w_idx)
                if cand_gpu is not None:
                    resolved_gpu = cand_gpu
                    break
            return pred_paths_by_key, infer_s_by_key, resolved_gpu

        # Sequential single-VM replay (Colab/SSH or parallel_replay_workers <= 1 or 1 manifest)
        first_manifest = prepared_runs[0][1]
        first_eval_tag = prepared_runs[0][6]
        batch_tag = (
            first_eval_tag
            if len(prepared_runs) == 1
            else f"oodbatch{len(prepared_runs)}_{first_manifest.eval_id}"
        )

        if use_separate:
            ephemeral = self._provision_ephemeral_eval_worker(
                connector,
                resource_spec,
                eval_tag=batch_tag,
                allow_over_budget=allow_over_budget,
                gpu_pool=target_pool,
                acquire_timeout_s=acquire_timeout_s,
                stop_event=stop_event,
                on_wait_event=on_wait_event,
                max_burn_rate_per_hr=max_burn_rate_per_hr,
            )
            resolved_gpu = normalize_gpu_shape(ephemeral.gpu_shape) or primary_gpu
            t_ood_vm = time.monotonic()
            try:
                for (
                    run_key,
                    manifest,
                    _,
                    replay_code,
                    replay_ckpt,
                    run_specs,
                    run_tag,
                ) in prepared_runs:
                    if stop_event is not None and stop_event.is_set():
                        raise ConnectorCancelledError("Sealed test replay cancelled")
                    infer_s_by_key[run_key] = self._run_remote_eval_passes(
                        connector,
                        ephemeral,
                        eval_tag=run_tag,
                        code_snapshot_dir=replay_code,
                        local_ckpt=replay_ckpt,
                        remote_ckpt_path=None,
                        input_specs=run_specs,
                        env_dir=manifest.env_dir,
                        env_sha256=manifest.env_sha256,
                        clean_pgids=True,
                        stop_event=stop_event,
                    )
            finally:
                ood_vm_hr = max(0.0, (time.monotonic() - t_ood_vm) / 3600.0)
                self._terminate_ephemeral_eval_worker(
                    connector,
                    ephemeral,
                    estimated_cost=ood_vm_hr * ephemeral.burn_rate_per_hr,
                )
        else:
            warm = self.lease_manager.acquire_warm_worker(
                backend,
                resource_spec,
                gpu_pool=target_pool,
                acquire_timeout_s=acquire_timeout_s,
                stop_event=stop_event,
                on_wait_event=on_wait_event,
                max_burn_rate_per_hr=max_burn_rate_per_hr,
                reuse_any_gpu=(target_pool is None),
            )
            resolved_gpu = normalize_gpu_shape(warm.gpu_shape) or primary_gpu
            job_id = (
                f"ood-{first_manifest.eval_id:04d}-{uuid.uuid4().hex[:6]}"
                if len(prepared_runs) == 1
                else f"ood-batch-{len(prepared_runs)}-{uuid.uuid4().hex[:6]}"
            )
            self.lease_manager.begin_job(warm.lease_id, job_id)
            t_ood_warm = time.monotonic()
            try:
                for (
                    run_key,
                    manifest,
                    _,
                    replay_code,
                    replay_ckpt,
                    run_specs,
                    run_tag,
                ) in prepared_runs:
                    if stop_event is not None and stop_event.is_set():
                        raise ConnectorCancelledError("Sealed test replay cancelled")
                    infer_s_by_key[run_key] = self._run_remote_eval_passes(
                        connector,
                        warm,
                        eval_tag=run_tag,
                        code_snapshot_dir=replay_code,
                        local_ckpt=replay_ckpt,
                        remote_ckpt_path=None,
                        input_specs=run_specs,
                        env_dir=manifest.env_dir,
                        env_sha256=manifest.env_sha256,
                        clean_pgids=True,
                        stop_event=stop_event,
                    )
            finally:
                ood_warm_hr = max(0.0, (time.monotonic() - t_ood_warm) / 3600.0)
                self.lease_manager.end_job(
                    warm.lease_id,
                    job_id,
                    estimated_cost=ood_warm_hr * warm.burn_rate_per_hr,
                )

        return pred_paths_by_key, infer_s_by_key, resolved_gpu

    def _replay_manifests_on_suites(
        self,
        manifests: Sequence[EvalArchiveManifest],
        suite_inputs: Sequence[tuple[str, Path, Path | None]],
        *,
        pred_ext: str,
        replay_scratch: Path,
        backend: str,
        primary_gpu: str | None,
        target_pool: list[str] | None,
        acquire_timeout_s: float | None,
        separate_eval_vm: bool,
        allow_over_budget: bool,
        stop_event: threading.Event | None = None,
        on_wait_event: Callable[[dict[str, Any]], None] | None = None,
        parallel_replay_workers: int = 1,
    ) -> tuple[dict[int, dict[str, Path]], dict[int, dict[str, float]], str | None]:
        """Replay verified archive manifests on sealed suites (delegates to keyed helper)."""
        unique_manifests: list[EvalArchiveManifest] = []
        seen_manifests: dict[int, EvalArchiveManifest] = {}
        for manifest in manifests:
            prev = seen_manifests.get(manifest.eval_id)
            if prev is not None:
                if (
                    prev.code_tree_sha256 != manifest.code_tree_sha256
                    or prev.checkpoint_sha256 != manifest.checkpoint_sha256
                ):
                    raise GraderError(
                        f"Conflicting archive manifests provided for eval_id={manifest.eval_id}"
                    )
                continue
            seen_manifests[manifest.eval_id] = manifest
            unique_manifests.append(manifest)

        if not unique_manifests:
            if os.path.islink(replay_scratch):
                raise SymlinkViolationError(
                    f"Symlink disallowed for replay_scratch: {replay_scratch}"
                )
            replay_scratch.mkdir(parents=True, exist_ok=True)
            os.chmod(replay_scratch, 0o700)
            return {}, {}, primary_gpu

        preds_by_key, infer_by_key, resolved_gpu = self._replay_archive_manifests_on_suites(
            [(str(m.eval_id), m) for m in unique_manifests],
            suite_inputs,
            pred_ext=pred_ext,
            replay_scratch=replay_scratch,
            backend=backend,
            primary_gpu=primary_gpu,
            target_pool=target_pool,
            acquire_timeout_s=acquire_timeout_s,
            separate_eval_vm=separate_eval_vm,
            allow_over_budget=allow_over_budget,
            stop_event=stop_event,
            on_wait_event=on_wait_event,
            parallel_replay_workers=parallel_replay_workers,
        )
        return (
            {m.eval_id: preds_by_key[str(m.eval_id)] for m in unique_manifests},
            {m.eval_id: infer_by_key[str(m.eval_id)] for m in unique_manifests},
            resolved_gpu,
        )

    def _replay_manifest_on_suites(
        self,
        manifest: EvalArchiveManifest,
        suite_inputs: Sequence[tuple[str, Path, Path | None]],
        *,
        pred_ext: str,
        replay_scratch: Path,
        backend: str,
        primary_gpu: str | None,
        target_pool: list[str] | None,
        acquire_timeout_s: float | None,
        separate_eval_vm: bool,
        allow_over_budget: bool,
        stop_event: threading.Event | None = None,
        on_wait_event: Callable[[dict[str, Any]], None] | None = None,
    ) -> tuple[dict[str, Path], dict[str, float], str | None]:
        """Replay a verified archive manifest in Zone 3 / remote GPU on prepared sealed suites."""
        preds_by_eval, infer_by_eval, resolved_gpu = self._replay_manifests_on_suites(
            [manifest],
            suite_inputs,
            pred_ext=pred_ext,
            replay_scratch=replay_scratch,
            backend=backend,
            primary_gpu=primary_gpu,
            target_pool=target_pool,
            acquire_timeout_s=acquire_timeout_s,
            separate_eval_vm=separate_eval_vm,
            allow_over_budget=allow_over_budget,
            stop_event=stop_event,
            on_wait_event=on_wait_event,
        )
        return (
            preds_by_eval[manifest.eval_id],
            infer_by_eval[manifest.eval_id],
            resolved_gpu,
        )

    def _prepare_ood_suite_pair(
        self,
        suite_name: str,
        suite_path: Path,
        prepared: PreparedSplitFiles,
        scratch_root: Path,
        *,
        task_config: Mapping[str, Any] | None = None,
    ) -> tuple[Path, Path, Path | None]:
        """Resolve `(unlabeled_inputs, sealed_labels, optional_mount_dir)`, stripping if raw."""
        _validate_suite_name(suite_name)
        assert_no_symlinks(suite_path)

        registered_in = prepared.ood_inputs_paths.get(suite_name)
        if registered_in is not None and (
            suite_path == registered_in or suite_path.resolve() == registered_in.resolve()
        ):
            if suite_name not in prepared.ood_labels_paths:
                raise KeyError(
                    f"Unlabeled OOD suite {suite_name!r} has no sealed labels registered in "
                    f"prepared splits (available: {sorted(prepared.ood_labels_paths)})"
                )
            labels_path = prepared.ood_labels_paths[suite_name]
            assert_no_symlinks(labels_path)
            if not labels_path.is_file():
                raise FileNotFoundError(
                    f"Sealed OOD labels file missing for {suite_name!r}: {labels_path}"
                )
            mount_dir = prepared.ood_inputs_mount_dirs.get(suite_name)
            if mount_dir is not None:
                assert_no_symlinks(mount_dir)
                if not mount_dir.is_dir():
                    raise PathContainmentError(
                        f"Expected directory for OOD mount dir {suite_name!r}: {mount_dir}"
                    )
                assert_contained_within(suite_path, mount_dir)
            return suite_path, labels_path, mount_dir

        prepare_ood_hook = getattr(self.task, "prepare_ood_suite", None)
        if callable(prepare_ood_hook):
            cfg = dict(task_config) if task_config is not None else dict(self.policy.task_config)
            raw_in, raw_lbl, raw_mount = prepare_ood_hook(
                suite_name,
                suite_path,
                prepared,
                scratch_root,
                seed=self._seed,
                task_config=cfg,
            )
            in_path = Path(raw_in)
            lbl_path = Path(raw_lbl)
            mount_dir = Path(raw_mount) if raw_mount is not None else None
            assert_no_symlinks(in_path)
            if not in_path.is_file():
                raise FileNotFoundError(
                    f"Prepared OOD input entrypoint missing for {suite_name!r}: {in_path}"
                )
            assert_no_symlinks(lbl_path)
            if not lbl_path.is_file():
                raise FileNotFoundError(
                    f"Prepared OOD labels file missing for {suite_name!r}: {lbl_path}"
                )
            if mount_dir is not None:
                assert_no_symlinks(mount_dir)
                if not mount_dir.is_dir():
                    raise PathContainmentError(
                        f"Expected directory for prepared OOD mount dir {suite_name!r}: {mount_dir}"
                    )
                assert_contained_within(in_path, mount_dir)
            return in_path, lbl_path, mount_dir

        df = _load_tabular(suite_path)
        id_col = prepared.id_column
        target_candidates = set(prepared.target_columns) | {"target"}
        present_targets = [c for c in df.columns if str(c) in target_candidates]

        if not present_targets:
            # Already unlabeled inputs (e.g., prepared.ood_inputs_paths[suite_name]).
            if suite_name not in prepared.ood_labels_paths:
                raise KeyError(
                    f"Unlabeled OOD suite {suite_name!r} has no sealed labels registered in "
                    f"prepared splits (available: {sorted(prepared.ood_labels_paths)})"
                )
            labels_path = prepared.ood_labels_paths[suite_name]
            assert_no_symlinks(labels_path)
            if not labels_path.is_file():
                raise FileNotFoundError(
                    f"Sealed OOD labels file missing for {suite_name!r}: {labels_path}"
                )
            return suite_path, labels_path, None

        # Raw labeled OOD file provided directly -> strip target columns strictly in Zone 1!
        norm_df = df.copy()
        if id_col not in norm_df.columns:
            norm_df[id_col] = [f"{suite_name}_{i}" for i in range(len(norm_df))]
        else:
            norm_df[id_col] = [str(v).strip() for v in norm_df[id_col].tolist()]

        labels_out = scratch_root / "ood_labels" / f"{suite_name}_labels.parquet"
        labels_out.parent.mkdir(parents=True, exist_ok=True)
        norm_df.to_parquet(labels_out, index=False)

        rng = np.random.default_rng(self._seed)
        perm = rng.permutation(len(norm_df)) if len(norm_df) > 1 else np.arange(len(norm_df))
        unlabeled_df = norm_df.iloc[perm].drop(columns=present_targets).reset_index(drop=True)
        assert set(unlabeled_df.columns).isdisjoint(set(present_targets)), (
            f"Target leakage detected preparing OOD inputs for {suite_name!r}"
        )

        inputs_out = scratch_root / "ood_inputs" / f"{suite_name}_inputs_unlabeled.parquet"
        inputs_out.parent.mkdir(parents=True, exist_ok=True)
        unlabeled_df.to_parquet(inputs_out, index=False)
        return inputs_out, labels_out, None

    def run_sealed_test(
        self,
        eval_id: int,
        suites: Mapping[str, Path],
        *,
        backend: str = "local",
        gpu: str | None = None,
        gpu_pool: Sequence[str] | None = None,
        acquire_timeout_s: float | None = None,
        separate_eval_vm: bool = False,
        allow_over_budget: bool = False,
        task_config_overrides: Mapping[str, Any] | None = None,
        stop_event: threading.Event | None = None,
        on_wait_event: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        """Replay archived `eval_id` against sealed OOD suites without touching `/lab/records/`."""
        if not suites:
            raise ValueError("suites mapping must be non-empty")
        for suite_name in suites:
            _validate_suite_name(suite_name)
        target_pool, primary_gpu = self._validate_sealed_test_backend_and_gpu(
            backend=backend, gpu=gpu, gpu_pool=gpu_pool
        )

        self._verify_policy_integrity()
        manifest = self._load_verified_archive_manifest(eval_id)
        prepared = self._resolve_prepared_splits()

        test_scratch = self.paths.scratch_dir / f"sealed_test_{eval_id:04d}_{uuid.uuid4().hex[:8]}"
        test_scratch.mkdir(parents=True, exist_ok=True)
        os.chmod(test_scratch, 0o700)

        try:
            effective_task_cfg = self._resolve_sealed_test_task_config(task_config_overrides)
            effective_prepared, suite_inputs = self._prepare_sealed_test_suites(
                suites, prepared, test_scratch, effective_task_cfg
            )
            pred_paths_by_suite, infer_s_by_suite, resolved_gpu = self._replay_manifest_on_suites(
                manifest,
                suite_inputs,
                pred_ext=prepared.prediction_file_ext,
                replay_scratch=test_scratch,
                backend=backend,
                primary_gpu=primary_gpu,
                target_pool=target_pool,
                acquire_timeout_s=acquire_timeout_s,
                separate_eval_vm=separate_eval_vm,
                allow_over_budget=allow_over_budget,
                stop_event=stop_event,
                on_wait_event=on_wait_event,
            )
            worker_resp = self._invoke_grade_worker(
                {
                    "mode": "ood",
                    "task_name": self.task.name,
                    "prepared_splits": effective_prepared.model_dump(mode="json"),
                    "ood_predictions": {s: str(p) for s, p in pred_paths_by_suite.items()},
                    "task_config": effective_task_cfg,
                },
                test_scratch,
            )
            ood_results = worker_resp.get("ood_results", {})
            return cast(
                dict[str, Any],
                sanitize_json_numbers(
                    {
                        "eval_id": eval_id,
                        "lab_id": self.policy.lab_id,
                        "backend": backend,
                        "gpu_shape": resolved_gpu,
                        "code_tree_sha256": manifest.code_tree_sha256,
                        "checkpoint_sha256": manifest.checkpoint_sha256,
                        "env_sha256": manifest.env_sha256,
                        "git_commit": manifest.git_commit,
                        "suites": ood_results,
                        "infer_s": infer_s_by_suite,
                    }
                ),
            )
        finally:
            shutil.rmtree(test_scratch, ignore_errors=True)

    def run_sealed_ensemble_test(
        self,
        ensemble: EnsembleSpec,
        suites: Mapping[str, Path],
        *,
        backend: str = "local",
        gpu: str | None = None,
        gpu_pool: Sequence[str] | None = None,
        acquire_timeout_s: float | None = None,
        separate_eval_vm: bool = False,
        allow_over_budget: bool = False,
        task_config_overrides: Mapping[str, Any] | None = None,
        stop_event: threading.Event | None = None,
        on_wait_event: Callable[[dict[str, Any]], None] | None = None,
        parallel_replay_workers: int | None = None,
    ) -> dict[str, Any]:
        """Replay all archived members of `ensemble` in Zone 3 and score blended sealed suites."""
        if not suites:
            raise ValueError("suites mapping must be non-empty")
        for suite_name in suites:
            _validate_suite_name(suite_name)
        if not ensemble.members:
            raise ValueError("ensemble.members must be non-empty")
        if parallel_replay_workers is not None and (
            isinstance(parallel_replay_workers, bool)
            or not isinstance(parallel_replay_workers, int)
            or parallel_replay_workers < 1
        ):
            raise ValueError(
                "parallel_replay_workers must be a positive int or None, "
                f"got {parallel_replay_workers!r}"
            )

        actual_spec_sha = ensemble.compute_spec_sha256()
        if actual_spec_sha != ensemble.spec_sha256:
            raise GraderError(
                f"EnsembleSpec SHA-256 mismatch for {ensemble.ensemble_id!r}: "
                f"{actual_spec_sha} != {ensemble.spec_sha256}"
            )
        if ensemble.lab_id != self.policy.lab_id:
            raise GraderError(
                f"Ensemble lab_id {ensemble.lab_id!r} does not match grader policy lab_id "
                f"{self.policy.lab_id!r}"
            )
        if ensemble.task_name != self.task.name:
            raise GraderError(
                f"Ensemble task_name {ensemble.task_name!r} does not match grader task "
                f"{self.task.name!r}"
            )

        target_pool, primary_gpu = self._validate_sealed_test_backend_and_gpu(
            backend=backend, gpu=gpu, gpu_pool=gpu_pool
        )
        self._verify_policy_integrity()
        prepared = self._resolve_prepared_splits()

        # Resolve and validate optional cross-island source_lab_id / best_single_source_lab_id.
        member_lab_ids: list[str] = []
        for member in ensemble.members:
            raw_m_lab = getattr(member, "source_lab_id", None)
            if raw_m_lab is not None:
                m_lab_id = _validate_safe_lab_id(raw_m_lab, label="source_lab_id")
            else:
                m_lab_id = self.policy.lab_id
            member_lab_ids.append(m_lab_id)

        raw_bs_lab = getattr(ensemble, "best_single_source_lab_id", None)
        best_single_lab_id = (
            _validate_safe_lab_id(raw_bs_lab, label="best_single_source_lab_id")
            if raw_bs_lab is not None
            else self.policy.lab_id
        )
        raw_source_labs = getattr(ensemble, "source_lab_ids", None)
        declared_multi_lab = (
            isinstance(raw_source_labs, Sequence)
            and not isinstance(raw_source_labs, (str, bytes))
            and len({str(x) for x in raw_source_labs if x}) > 1
        )
        all_lab_ids = set(member_lab_ids) | {best_single_lab_id}
        is_multi_lab = (
            declared_multi_lab
            or len(all_lab_ids) > 1
            or any(lid != self.policy.lab_id for lid in all_lab_ids)
        )

        def _member_key(lab_id: str, eval_id: int) -> str:
            return f"{lab_id}:{eval_id}" if is_multi_lab else str(eval_id)

        def _load_member_manifest(lab_id: str, eval_id: int) -> EvalArchiveManifest:
            if lab_id == self.policy.lab_id:
                return self._load_verified_archive_manifest(eval_id)
            source_lab_paths = _resolve_validated_lab_paths(
                self.paths, lab_id, label="source_lab_id"
            )
            return load_verified_archive_manifest(source_lab_paths, eval_id)

        # Verify every member's archive manifest upfront before booting any VM/job.
        manifests_by_key: dict[str, EvalArchiveManifest] = {}
        member_keys: list[str] = []
        for member, m_lab_id in zip(ensemble.members, member_lab_ids, strict=True):
            m_key = _member_key(m_lab_id, member.eval_id)
            member_keys.append(m_key)
            manifest = _load_member_manifest(m_lab_id, member.eval_id)
            if (
                member.code_tree_sha256 is not None
                and manifest.code_tree_sha256 != member.code_tree_sha256
            ):
                raise GraderError(
                    f"Ensemble member {m_key} code_tree_sha256 mismatch: "
                    f"archive={manifest.code_tree_sha256} != spec={member.code_tree_sha256}"
                )
            if (
                member.checkpoint_sha256 is not None
                and manifest.checkpoint_sha256 != member.checkpoint_sha256
            ):
                raise GraderError(
                    f"Ensemble member {m_key} checkpoint_sha256 mismatch: "
                    f"archive={manifest.checkpoint_sha256} != spec={member.checkpoint_sha256}"
                )
            manifests_by_key[m_key] = manifest

        best_single_eval_id = ensemble.best_single_eval_id
        best_single_key = _member_key(best_single_lab_id, best_single_eval_id)
        best_single_in_members = best_single_key in manifests_by_key
        if not best_single_in_members:
            manifests_by_key[best_single_key] = _load_member_manifest(
                best_single_lab_id, best_single_eval_id
            )

        keyed_replay_manifests: list[tuple[str, EvalArchiveManifest]] = [
            (m_key, manifests_by_key[m_key]) for m_key in member_keys
        ]
        if not best_single_in_members:
            keyed_replay_manifests.append((best_single_key, manifests_by_key[best_single_key]))

        if parallel_replay_workers is not None:
            eff_parallel = parallel_replay_workers
        elif backend != "local":
            eff_parallel = 1
            with contextlib.suppress(KeyError):
                conn = self._resolve_connector(backend)
                if bool(getattr(conn, "supports_parallel_replay", False)):
                    eff_parallel = max(1, len(keyed_replay_manifests))
        else:
            eff_parallel = 1

        ens_tag = ensemble.ensemble_id[:32]
        test_scratch = self.paths.scratch_dir / f"sealed_ens_{ens_tag}_{uuid.uuid4().hex[:8]}"
        test_scratch.mkdir(parents=True, exist_ok=True)
        os.chmod(test_scratch, 0o700)

        try:
            effective_task_cfg = self._resolve_sealed_test_task_config(task_config_overrides)
            effective_prepared, suite_inputs = self._prepare_sealed_test_suites(
                suites, prepared, test_scratch, effective_task_cfg
            )
            pred_ext = prepared.prediction_file_ext

            if stop_event is not None and stop_event.is_set():
                raise ConnectorCancelledError("Sealed ensemble test cancelled")

            member_pred_paths, member_infer_s, resolved_gpu = (
                self._replay_archive_manifests_on_suites(
                    keyed_replay_manifests,
                    suite_inputs,
                    pred_ext=pred_ext,
                    replay_scratch=test_scratch,
                    backend=backend,
                    primary_gpu=primary_gpu,
                    target_pool=target_pool,
                    acquire_timeout_s=acquire_timeout_s,
                    separate_eval_vm=separate_eval_vm,
                    allow_over_budget=allow_over_budget,
                    stop_event=stop_event,
                    on_wait_event=on_wait_event,
                    parallel_replay_workers=eff_parallel,
                )
            )

            clip_unit = bool(
                effective_task_cfg.get("preset") == "epic"
                or effective_task_cfg.get("require_unit_interval")
                or self.policy.primary_metric.startswith("epic.")
            )

            # Blend member predictions strictly inside isolated `python -I` worker
            ensemble_pred_paths: dict[str, str] = {}
            for suite_name in sorted(suites):
                ens_out = (
                    test_scratch / "ensemble_out" / suite_name / f"{suite_name}_preds{pred_ext}"
                )
                blend_resp = self._invoke_grade_worker(
                    {
                        "mode": "blend",
                        "pred_paths": [
                            str(member_pred_paths[m_key][suite_name]) for m_key in member_keys
                        ],
                        "weights": [float(m.weight) for m in ensemble.members],
                        "target_kind": prepared.target_kind.value,
                        "output_path": str(ens_out),
                        "clip_unit_interval": clip_unit,
                    },
                    test_scratch,
                )
                blended_out = blend_resp.get("output_path")
                if not isinstance(blended_out, str) or not blended_out.strip():
                    raise GraderError(
                        "Isolated blend worker did not return output_path "
                        f"for suite {suite_name!r}"
                    )
                ensemble_pred_paths[suite_name] = blended_out

            # Score combined ensemble predictions inside isolated `python -I` worker
            ens_resp = self._invoke_grade_worker(
                {
                    "mode": "ood",
                    "task_name": self.task.name,
                    "prepared_splits": effective_prepared.model_dump(mode="json"),
                    "ood_predictions": ensemble_pred_paths,
                    "task_config": effective_task_cfg,
                },
                test_scratch,
            )
            ensemble_suites = ens_resp.get("ood_results", {})

            # Score each member individually inside isolated `python -I` worker
            member_suites: dict[str, Any] = {}
            for m_key in member_keys:
                if m_key in member_suites:
                    continue
                m_resp = self._invoke_grade_worker(
                    {
                        "mode": "ood",
                        "task_name": self.task.name,
                        "prepared_splits": effective_prepared.model_dump(mode="json"),
                        "ood_predictions": {
                            s: str(p) for s, p in member_pred_paths[m_key].items()
                        },
                        "task_config": effective_task_cfg,
                    },
                    test_scratch,
                )
                member_suites[m_key] = m_resp.get("ood_results", {})

            # Score pruned best_single explicitly so delta_vs_best_single is exact
            if best_single_in_members:
                best_single_suites = member_suites.get(best_single_key, {})
            else:
                bs_resp = self._invoke_grade_worker(
                    {
                        "mode": "ood",
                        "task_name": self.task.name,
                        "prepared_splits": effective_prepared.model_dump(mode="json"),
                        "ood_predictions": {
                            s: str(p) for s, p in member_pred_paths[best_single_key].items()
                        },
                        "task_config": effective_task_cfg,
                    },
                    test_scratch,
                )
                best_single_suites = bs_resp.get("ood_results", {})

            delta_vs_best_single: dict[str, Any] = {}
            for suite_name in sorted(suites):
                ens_metric, ens_score, hib = _extract_suite_headline_score(
                    ensemble_suites.get(suite_name),
                    default_higher_is_better=ensemble.higher_is_better,
                )
                _, base_score, _ = _extract_suite_headline_score(
                    best_single_suites.get(suite_name)
                    if isinstance(best_single_suites, Mapping)
                    else None,
                    default_higher_is_better=hib,
                )
                delta: float | None = None
                if ens_score is not None and base_score is not None:
                    delta = (
                        float(ens_score - base_score) if hib else float(base_score - ens_score)
                    )
                delta_entry: dict[str, Any] = {
                    "metric": ens_metric,
                    "higher_is_better": hib,
                    "ensemble_score": ens_score,
                    "best_single_eval_id": best_single_eval_id,
                    "best_single_score": base_score,
                    "delta": delta,
                }
                if is_multi_lab or raw_bs_lab is not None:
                    delta_entry["best_single_source_lab_id"] = best_single_lab_id
                delta_vs_best_single[suite_name] = delta_entry

            total_infer_by_suite = {
                suite_name: float(
                    sum(member_infer_s[m_key].get(suite_name, 0.0) for m_key in member_keys)
                )
                for suite_name in sorted(suites)
            }
            members_payload: list[dict[str, Any]] = []
            for m, m_lab_id, m_key in zip(
                ensemble.members, member_lab_ids, member_keys, strict=True
            ):
                m_entry: dict[str, Any] = {
                    "eval_id": m.eval_id,
                    "branch_id": m.branch_id,
                    "weight": m.weight,
                    "code_tree_sha256": manifests_by_key[m_key].code_tree_sha256,
                    "checkpoint_sha256": manifests_by_key[m_key].checkpoint_sha256,
                    "env_sha256": manifests_by_key[m_key].env_sha256,
                    "git_commit": manifests_by_key[m_key].git_commit,
                    "infer_s": member_infer_s[m_key],
                }
                if is_multi_lab or getattr(m, "source_lab_id", None) is not None:
                    m_entry["source_lab_id"] = m_lab_id
                members_payload.append(m_entry)

            result_payload: dict[str, Any] = {
                "ensemble_id": ensemble.ensemble_id,
                "spec_sha256": ensemble.spec_sha256,
                "lab_id": self.policy.lab_id,
                "task_name": self.task.name,
                "method": ensemble.method,
                "backend": backend,
                "gpu_shape": resolved_gpu,
                "best_single_eval_id": best_single_eval_id,
                "best_single_suites": best_single_suites,
                "members": members_payload,
                "suites": ensemble_suites,
                "member_suites": member_suites,
                "delta_vs_best_single": delta_vs_best_single,
                "infer_s": total_infer_by_suite,
            }
            if is_multi_lab or raw_bs_lab is not None:
                result_payload["best_single_source_lab_id"] = best_single_lab_id

            return cast(
                dict[str, Any],
                sanitize_json_numbers(result_payload),
            )
        finally:
            shutil.rmtree(test_scratch, ignore_errors=True)


__all__ = [
    "BlindedGrader",
    "EvalLimitExceededError",
    "EvalRequest",
    "GraderError",
    "PolicyIntegrityError",
    "PredictionExecutionError",
    "PredictionValidationError",
    "RemoteEvalConnector",
    "load_verified_archive_manifest",
]
