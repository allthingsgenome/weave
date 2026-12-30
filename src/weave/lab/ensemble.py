"""Zone 1 host-only diversity ensembling with out-of-fold K-fold CV blending."""

from __future__ import annotations

import contextlib
import hashlib
import math
import os
import re
import tempfile
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, field_validator
from scipy.optimize import minimize

from weave.lab.db import LabDB
from weave.lab.diversity import compute_signature_error_corr, load_error_signature
from weave.lab.ledger import verify_lab_integrity
from weave.lab.workspace import EvalArchiveManifest
from weave.paths import (
    LabPaths,
    PathContainmentError,
    SymlinkViolationError,
    assert_contained_within,
    assert_no_symlinks,
    atomic_write_text,
    hash_directory_tree,
)
from weave.tasks.base import (
    PreparedSplitFiles,
    TaskSpec,
    open_regular_nofollow,
    resolve_metric_direction,
)
from weave.tasks.registry import get_task
from weave.tasks.stats import (
    is_valid_group_value,
    mae,
    pearson_r,
    r2_score,
    rmse,
    safe_finite_float,
    spearman_inf_safe,
    spearman_r,
)
from weave.types import (
    CampaignPolicy,
    EvalReceipt,
    TargetKind,
    canonical_json,
    has_limit_violation,
)

_ENSEMBLE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_NPY_MAGIC = b"\x93NUMPY"
_CARUANA_MAX_ROUNDS = 20
_DEFAULT_CANDIDATE_POOL = 24
_WEIGHT_PRUNE_EPS = 1e-3

_FAST_SCALAR_STATS: dict[str, Callable[[np.ndarray, np.ndarray], float | None]] = {
    "fragment_all.pearson_r": pearson_r,
    "fragment_all.spearman_r": spearman_r,
    "fragment_all.spearman_inf_safe": spearman_inf_safe,
    "fragment_all.r2": r2_score,
    "fragment_all.rmse": rmse,
    "fragment_all.mae": mae,
}


class EnsembleError(RuntimeError):
    """Raised when ensemble construction, verification, or prediction blending fails."""


def _validate_ensemble_id(ensemble_id: str) -> str:
    if (
        not isinstance(ensemble_id, str)
        or ensemble_id in {".", ".."}
        or not _ENSEMBLE_ID_RE.fullmatch(ensemble_id)
    ):
        raise ValueError(
            f"Invalid ensemble_id {ensemble_id!r}: must match {_ENSEMBLE_ID_RE.pattern} "
            "and not be '.' or '..'"
        )
    return ensemble_id


class EnsembleMemberSpec(BaseModel):
    """Verified archived model member and blend weight within a Zone 1 `EnsembleSpec`."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    eval_id: int = Field(ge=1)
    source_lab_id: str | None = None
    branch_id: str | None = None
    weight: float = Field(gt=0.0)
    val_primary_score: float | None = None
    git_commit: str | None = None
    code_tree_sha256: str | None = None
    checkpoint_sha256: str | None = None
    archive_dir: str = Field(min_length=1)
    infer_s: float = Field(default=0.0, ge=0.0)
    ckpt_mb: float = Field(default=0.0, ge=0.0)


def _canonical_ensemble_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize an `EnsembleSpec` dict for SHA-256 while preserving pre-v0.3.0 digests."""
    dumped = dict(payload)
    dumped.pop("spec_sha256", None)
    if dumped.get("best_single_source_lab_id") is None:
        dumped.pop("best_single_source_lab_id", None)
    if not dumped.get("source_lab_ids"):
        dumped.pop("source_lab_ids", None)
    raw_members = dumped.get("members")
    if isinstance(raw_members, list):
        cleaned_members: list[Any] = []
        for member in raw_members:
            if isinstance(member, Mapping):
                member_copy = dict(member)
                if member_copy.get("source_lab_id") is None:
                    member_copy.pop("source_lab_id", None)
                cleaned_members.append(member_copy)
            else:
                cleaned_members.append(member)
        dumped["members"] = cleaned_members
    return dumped


class EnsembleSpec(BaseModel):
    """Integrity-checked Zone 1 diversity ensemble specification and OOF-CV metrics."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    schema_version: int = Field(default=1, ge=1)
    ensemble_id: str = Field(min_length=1)
    lab_id: str = Field(min_length=1)
    task_name: str = Field(min_length=1)
    primary_metric: str = Field(min_length=1)
    higher_is_better: bool
    method: Literal["caruana", "simplex", "equal"]
    max_members: int = Field(ge=1)
    members: list[EnsembleMemberSpec] = Field(min_length=1)
    val_cv_score: float | None = None
    val_in_sample_score: float | None = None
    best_single_eval_id: int = Field(ge=1)
    best_single_source_lab_id: str | None = None
    source_lab_ids: list[str] = Field(default_factory=list)
    best_single_val_score: float | None = None
    val_gain_over_best_single: float | None = None
    mean_pairwise_error_corr: float | None = None
    total_infer_s: float = Field(default=0.0, ge=0.0)
    total_ckpt_mb: float = Field(default=0.0, ge=0.0)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    spec_sha256: str = Field(min_length=64, max_length=64)

    @field_validator("ensemble_id")
    @classmethod
    def _check_ensemble_id(cls, value: str) -> str:
        return _validate_ensemble_id(value)

    def compute_spec_sha256(self) -> str:
        """Compute canonical SHA-256 digest over all spec fields excluding `spec_sha256`."""
        dumped = _canonical_ensemble_payload(self.model_dump(mode="json"))
        return hashlib.sha256(canonical_json(dumped).encode("utf-8")).hexdigest()


def compute_ensemble_spec_sha256(payload: Mapping[str, Any] | EnsembleSpec) -> str:
    """Compute canonical SHA-256 digest for an `EnsembleSpec` or serialized mapping."""
    if isinstance(payload, EnsembleSpec):
        return payload.compute_spec_sha256()
    dumped = _canonical_ensemble_payload(payload)
    return hashlib.sha256(canonical_json(dumped).encode("utf-8")).hexdigest()


def save_ensemble_spec(
    spec: EnsembleSpec,
    paths: LabPaths,
    *,
    update_latest: bool = True,
) -> Path:
    """Atomically save a verified `EnsembleSpec` (`0o600`) to `paths.ensembles_dir`."""
    _validate_ensemble_id(spec.ensemble_id)
    expected_sha = spec.compute_spec_sha256()
    if spec.spec_sha256 != expected_sha:
        raise EnsembleError(
            f"Refusing to save EnsembleSpec {spec.ensemble_id!r} with mismatched spec_sha256: "
            f"{spec.spec_sha256} != {expected_sha}"
        )

    ens_dir = paths.ensembles_dir
    if os.path.islink(ens_dir):
        raise SymlinkViolationError(f"Symlink disallowed at ensembles_dir: {ens_dir}")
    ens_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(ens_dir, 0o700)

    serialized = spec.model_dump_json(indent=2) + "\n"
    spec_path = ens_dir / f"{spec.ensemble_id}.json"
    atomic_write_text(spec_path, serialized, mode=0o600, anchor_root=ens_dir)
    if update_latest:
        latest_path = ens_dir / "latest.json"
        atomic_write_text(latest_path, serialized, mode=0o600, anchor_root=ens_dir)
    return spec_path


def load_ensemble_spec(
    path_or_id: Path | str,
    paths: LabPaths | None = None,
) -> EnsembleSpec:
    """Load an `EnsembleSpec` with symlink protection (`O_NOFOLLOW`) and SHA-256 verification."""
    target: Path
    if isinstance(path_or_id, Path):
        target = path_or_id
    else:
        raw = path_or_id.strip()
        if not raw:
            raise ValueError("Ensemble path_or_id must be non-empty")
        cand = Path(raw).expanduser()
        if (
            paths is not None
            and "/" not in raw
            and "\\" not in raw
            and not cand.exists()
            and not os.path.islink(cand)
        ):
            if raw in {"latest", "latest.json"}:
                target = paths.ensembles_dir / "latest.json"
            elif raw.endswith(".json"):
                _validate_ensemble_id(raw[:-5])
                target = paths.ensembles_dir / raw
            else:
                _validate_ensemble_id(raw)
                target = paths.ensembles_dir / f"{raw}.json"
        else:
            target = cand

    with open_regular_nofollow(target) as handle:
        raw_text = handle.read().decode("utf-8")

    try:
        spec = EnsembleSpec.model_validate_json(raw_text)
    except Exception as exc:
        raise EnsembleError(f"Malformed EnsembleSpec in {target}: {exc}") from exc

    actual_sha = spec.compute_spec_sha256()
    if actual_sha != spec.spec_sha256:
        raise EnsembleError(
            f"EnsembleSpec SHA-256 verification failed for {target}: "
            f"expected {spec.spec_sha256}, got {actual_sha}"
        )
    return spec


# ------------------------------------------------------------------
# Safe I/O helpers (O_NOFOLLOW + allow_pickle=False)
# ------------------------------------------------------------------


def _read_tabular_nofollow(path: Path) -> pd.DataFrame:
    """Read Parquet/CSV/TSV strictly via `open_regular_nofollow`."""
    suffixes = [s.lower() for s in path.suffixes]
    if not suffixes:
        raise ValueError(f"Cannot infer tabular format without extension: {path}")
    last = suffixes[-1]
    prev = suffixes[-2] if len(suffixes) >= 2 else ""

    with open_regular_nofollow(path) as handle:
        if last in {".parquet", ".pq"}:
            return pd.read_parquet(handle)
        if last in {".tsv", ".txt"}:
            return pd.read_csv(handle, sep="\t")
        if last == ".csv":
            return pd.read_csv(handle, sep=",")
        if last == ".gz" and prev in {".tsv", ".txt"}:
            return pd.read_csv(handle, sep="\t", compression="gzip")
        if last == ".gz" and prev == ".csv":
            return pd.read_csv(handle, sep=",", compression="gzip")
    raise ValueError(f"Unsupported tabular extension {''.join(suffixes)!r}: {path}")


def _atomic_write_parquet(df: pd.DataFrame, output_path: Path, *, mode: int | None = None) -> Path:
    if os.path.islink(output_path) or os.path.islink(output_path.parent):
        raise SymlinkViolationError(f"Symlink disallowed at output path: {output_path}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=output_path.parent,
            prefix=f".{output_path.name[:40]}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            df.to_parquet(handle, index=False)
            handle.flush()
            os.fsync(handle.fileno())
        if mode is not None:
            os.chmod(tmp_path, mode)
        os.replace(tmp_path, output_path)
        tmp_path = None
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
    return output_path


def _atomic_write_array_file(
    output_path: Path,
    preds: np.ndarray,
    *,
    row_id: np.ndarray | None = None,
    mode: int | None = None,
) -> Path:
    if os.path.islink(output_path) or os.path.islink(output_path.parent):
        raise SymlinkViolationError(f"Symlink disallowed at output path: {output_path}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    is_npy_out = output_path.suffix.lower() == ".npy" and row_id is None
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=output_path.parent,
            prefix=f".{output_path.name[:40]}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            if is_npy_out:
                np.save(handle, np.ascontiguousarray(preds))
            else:
                payload: dict[str, Any] = {"preds": np.ascontiguousarray(preds)}
                if row_id is not None:
                    payload["row_id"] = row_id
                np.savez(handle, **payload)
            handle.flush()
            os.fsync(handle.fileno())
        if mode is not None:
            os.chmod(tmp_path, mode)
        os.replace(tmp_path, output_path)
        tmp_path = None
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
    return output_path


def _decode_str_list(raw: np.ndarray) -> list[str]:
    out: list[str] = []
    for item in np.asarray(raw).tolist():
        if isinstance(item, (bytes, np.bytes_)):
            out.append(bytes(item).decode("utf-8").strip())
        elif item is None:
            out.append("")
        else:
            out.append(str(item).strip())
    return out


def _load_profile_pred_array(path: Path) -> tuple[np.ndarray, np.ndarray | None, np.dtype[Any]]:
    """Load `.npz` or `.npy` predictions strictly with `O_NOFOLLOW` and `allow_pickle=False`."""
    with open_regular_nofollow(path) as handle:
        magic = handle.read(len(_NPY_MAGIC))
        handle.seek(0)
        if magic == _NPY_MAGIC:
            arr = np.asarray(np.load(handle, allow_pickle=False))
            row_id_arr: np.ndarray | None = None
        else:
            with np.load(handle, allow_pickle=False) as zf:
                if "preds" in zf.files:
                    arr = np.asarray(zf["preds"])
                elif len(zf.files) == 1:
                    arr = np.asarray(zf[zf.files[0]])
                else:
                    raise ValueError(
                        f"Prediction archive {path} missing 'preds' key (found: {zf.files})"
                    )
                row_id_arr = np.asarray(zf["row_id"]) if "row_id" in zf.files else None

    if arr.dtype.hasobject or arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.number):
        raise ValueError(f"Profile predictions must be numeric, got dtype {arr.dtype} in {path}")
    if not bool(np.all(np.isfinite(arr))):
        raise ValueError(f"Profile predictions contain non-finite values: {path}")
    return arr, row_id_arr, arr.dtype


def _normalize_weights(weights: Sequence[float]) -> np.ndarray:
    if not weights:
        raise ValueError("Weights sequence must be non-empty")
    arr = np.asarray([float(w) for w in weights], dtype=np.float64)
    if not bool(np.all(np.isfinite(arr))) or bool(np.any(arr <= 0.0)):
        raise ValueError(f"All ensemble weights must be finite and > 0, got {list(weights)}")
    total = float(np.sum(arr))
    if total <= 0.0 or not math.isfinite(total):
        raise ValueError("Sum of ensemble weights must be finite and > 0")
    return arr / total


def compute_weighted_predictions(
    member_pred_paths: Sequence[tuple[Path, float]],
    output_path: Path,
    *,
    target_kind: TargetKind | str,
    clip_unit_interval: bool = False,
) -> Path:
    """Compute a normalized weighted blend of scalar Parquet or 1D profile `.npz`/`.npy` preds."""
    if not member_pred_paths:
        raise ValueError("member_pred_paths must be non-empty")
    kind = TargetKind(target_kind)
    paths_list = [Path(p) for p, _ in member_pred_paths]
    norm_w = _normalize_weights([w for _, w in member_pred_paths])

    if kind == TargetKind.SCALAR:
        first_df = _read_tabular_nofollow(paths_list[0])
        cols = [str(c) for c in first_df.columns]
        id_col = "row_id" if "row_id" in cols else cols[0]
        target_cols = [c for c in cols if c != id_col]
        if not target_cols:
            raise ValueError(f"Prediction table {paths_list[0]} has no target columns")

        if first_df[id_col].isna().any():
            raise ValueError(f"Null {id_col!r} values in {paths_list[0]}")
        canon_ids = [str(v).strip() for v in first_df[id_col].tolist()]
        if any(not rid for rid in canon_ids) or len(set(canon_ids)) != len(canon_ids):
            raise ValueError(f"Invalid or duplicate {id_col!r} entries in {paths_list[0]}")
        canon_set = set(canon_ids)

        accum = np.zeros((len(canon_ids), len(target_cols)), dtype=np.float64)
        for idx, (pred_path, w) in enumerate(zip(paths_list, norm_w.tolist(), strict=True)):
            df = first_df if idx == 0 else _read_tabular_nofollow(pred_path)
            if id_col not in df.columns:
                raise ValueError(f"Prediction file {pred_path} missing ID column {id_col!r}")
            missing_t = [c for c in target_cols if c not in df.columns]
            extra_t = [c for c in df.columns if str(c) != id_col and str(c) not in target_cols]
            if missing_t or extra_t:
                raise ValueError(
                    f"Prediction columns in {pred_path} mismatch expected {target_cols} "
                    f"(missing={missing_t}, extra={extra_t})"
                )
            if df[id_col].isna().any():
                raise ValueError(f"Null {id_col!r} values in {pred_path}")
            ids = [str(v).strip() for v in df[id_col].tolist()]
            if len(ids) != len(canon_ids) or len(set(ids)) != len(ids) or set(ids) != canon_set:
                raise ValueError(
                    f"Prediction {id_col!r} mismatch in {pred_path} vs {paths_list[0]}"
                )
            for col in target_cols:
                if pd.api.types.is_bool_dtype(df[col]):
                    raise ValueError(
                        f"Boolean target column {col!r} disallowed in prediction file {pred_path}"
                    )
            if ids == canon_ids:
                arr = df[target_cols].to_numpy(dtype=np.float64)
            else:
                indexed = df.assign(_weave_id=ids).set_index("_weave_id")
                arr = indexed.loc[canon_ids, target_cols].to_numpy(dtype=np.float64)
            if not bool(np.all(np.isfinite(arr))):
                raise ValueError(f"Non-finite prediction values in {pred_path}")
            accum += float(w) * arr

        if clip_unit_interval:
            accum = np.clip(accum, 0.0, 1.0)

        out_data: dict[str, Any] = {id_col: canon_ids}
        for j, col in enumerate(target_cols):
            out_data[col] = accum[:, j]
        return _atomic_write_parquet(pd.DataFrame(out_data), output_path)

    # TargetKind.PROFILE_1D (.npz / .npy)
    first_arr, first_row_id, first_dtype = _load_profile_pred_array(paths_list[0])
    expected_shape = first_arr.shape
    all_float32 = first_dtype == np.float32
    canon_row_ids: list[str] | None = None
    canon_row_id_set: set[str] | None = None
    if first_row_id is not None:
        canon_row_ids = _decode_str_list(first_row_id)
        if len(canon_row_ids) != expected_shape[0] or len(set(canon_row_ids)) != len(
            canon_row_ids
        ):
            raise ValueError(f"Invalid or duplicate 'row_id' in {paths_list[0]}")
        canon_row_id_set = set(canon_row_ids)

    accum_1d = float(norm_w[0]) * first_arr.astype(np.float64, copy=False)
    for pred_path, w in zip(paths_list[1:], norm_w[1:].tolist(), strict=True):
        arr, row_id_arr, dt = _load_profile_pred_array(pred_path)
        all_float32 = all_float32 and (dt == np.float32)
        if arr.shape != expected_shape:
            raise ValueError(
                f"Prediction shape mismatch in {pred_path}: {arr.shape} != {expected_shape}"
            )
        if canon_row_ids is not None:
            if row_id_arr is None:
                raise ValueError(
                    f"Prediction file {pred_path} missing 'row_id' required for windowed alignment"
                )
            m_ids = _decode_str_list(row_id_arr)
            assert canon_row_id_set is not None
            if (
                len(m_ids) != len(canon_row_ids)
                or len(set(m_ids)) != len(m_ids)
                or set(m_ids) != canon_row_id_set
            ):
                raise ValueError(f"Windowed 'row_id' mismatch in {pred_path} vs {paths_list[0]}")
            if m_ids != canon_row_ids:
                idx_by_id = {rid: i for i, rid in enumerate(m_ids)}
                order = np.asarray([idx_by_id[rid] for rid in canon_row_ids], dtype=np.int64)
                arr = arr[order]
        accum_1d += float(w) * arr.astype(np.float64, copy=False)

    if clip_unit_interval:
        accum_1d = np.clip(accum_1d, 0.0, 1.0)
    out_arr = accum_1d.astype(np.float32, copy=False) if all_float32 else accum_1d
    return _atomic_write_array_file(output_path, out_arr, row_id=first_row_id)


# ------------------------------------------------------------------
# Candidate selection, OOF CV folds, and blending algorithms
# ------------------------------------------------------------------


@dataclass(frozen=True)
class _CandidateEval:
    receipt: EvalReceipt
    archive_dir: Path
    preds_path: Path
    signature_path: Path | None
    source_lab_id: str | None = None


_CandidateKey = tuple[str | None, int]


def _candidate_key(cand: _CandidateEval) -> _CandidateKey:
    return (cand.source_lab_id, cand.receipt.eval_id)


def _candidate_label(cand: _CandidateEval) -> str:
    if cand.source_lab_id:
        return f"{cand.source_lab_id}#{cand.receipt.eval_id}"
    return f"eval_id={cand.receipt.eval_id}"


def _sha256_regular_file_nofollow(path: Path) -> str:
    """Compute SHA-256 hex digest of a regular file without following any symlinks."""
    assert_no_symlinks(path)
    digest = hashlib.sha256()
    with open_regular_nofollow(path) as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _verify_optional_eval_archive_manifest(
    eval_dir: Path,
    receipt: EvalReceipt,
    preds_path: Path,
    *,
    source_lab_id: str | None = None,
) -> None:
    """Verify archive `manifest.json` (and optional preds `.sha256`) whenever present."""
    label = f"{source_lab_id}#{receipt.eval_id}" if source_lab_id else f"eval_id={receipt.eval_id}"
    preds_sha_sidecar = eval_dir / f"{preds_path.name}.sha256"
    if os.path.islink(preds_sha_sidecar):
        raise SymlinkViolationError(f"Symlink disallowed at preds sha256: {preds_sha_sidecar}")
    if preds_sha_sidecar.exists():
        with open_regular_nofollow(preds_sha_sidecar) as sh:
            expected_preds_sha = sh.read().decode("utf-8").strip().split()[0]
        actual_preds_sha = _sha256_regular_file_nofollow(preds_path)
        if actual_preds_sha != expected_preds_sha:
            raise EnsembleError(
                f"Archived val predictions SHA-256 mismatch for {label}: "
                f"{actual_preds_sha} != {expected_preds_sha}"
            )

    manifest_path = eval_dir / "manifest.json"
    if os.path.islink(manifest_path):
        raise SymlinkViolationError(f"Symlink disallowed at archive manifest: {manifest_path}")
    if not manifest_path.exists():
        return
    with open_regular_nofollow(manifest_path) as handle:
        raw_manifest = handle.read().decode("utf-8")
    try:
        manifest = EvalArchiveManifest.model_validate_json(raw_manifest)
    except Exception as exc:
        raise EnsembleError(f"Malformed archive manifest for {label}: {exc}") from exc
    if manifest.eval_id != receipt.eval_id:
        raise EnsembleError(
            f"Archive manifest eval_id mismatch for {label}: "
            f"expected {receipt.eval_id}, got {manifest.eval_id}"
        )

    assert_contained_within(manifest.code_snapshot_dir, eval_dir)
    assert_no_symlinks(manifest.code_snapshot_dir)
    actual_code_sha = hash_directory_tree(manifest.code_snapshot_dir)
    if actual_code_sha != manifest.code_tree_sha256:
        raise EnsembleError(
            f"Archived code_snapshot SHA-256 mismatch for {label}: "
            f"{actual_code_sha} != {manifest.code_tree_sha256}"
        )
    if receipt.code_tree_sha256 and receipt.code_tree_sha256 != manifest.code_tree_sha256:
        raise EnsembleError(f"Ledger vs manifest code_tree_sha256 mismatch for {label}")

    if (manifest.checkpoint_sha256 is not None) != (manifest.checkpoint_dir is not None):
        raise EnsembleError(
            f"Archived checkpoint metadata mismatch for {label}: "
            "checkpoint_dir and checkpoint_sha256 must either both be set or both be null"
        )
    if receipt.checkpoint_sha256 is not None and manifest.checkpoint_dir is None:
        raise EnsembleError(
            f"Archived checkpoint missing for {label}: "
            "ledger records checkpoint_sha256 but manifest checkpoint_dir is null"
        )
    if manifest.checkpoint_dir is not None:
        assert_contained_within(manifest.checkpoint_dir, eval_dir)
        assert_no_symlinks(manifest.checkpoint_dir)
        actual_ckpt_sha = hash_directory_tree(manifest.checkpoint_dir)
        if actual_ckpt_sha != manifest.checkpoint_sha256:
            raise EnsembleError(
                f"Archived checkpoint SHA-256 mismatch for {label}: "
                f"{actual_ckpt_sha} != {manifest.checkpoint_sha256}"
            )
    if (
        receipt.checkpoint_sha256 is not None
        and manifest.checkpoint_sha256 != receipt.checkpoint_sha256
    ):
        raise EnsembleError(f"Ledger vs manifest checkpoint_sha256 mismatch for {label}")

    assert_contained_within(manifest.env_dir, eval_dir)
    if manifest.env_sha256 is not None and manifest.env_dir.exists():
        assert_no_symlinks(manifest.env_dir)
        actual_env_sha = hash_directory_tree(manifest.env_dir)
        if actual_env_sha != manifest.env_sha256:
            raise EnsembleError(
                f"Archived env lockfiles SHA-256 mismatch for {label}: "
                f"{actual_env_sha} != {manifest.env_sha256}"
            )


def _is_better_score(
    score: float | None,
    best: float | None,
    *,
    higher_is_better: bool,
    tol: float = 0.0,
) -> bool:
    if score is None or not math.isfinite(score):
        return False
    if best is None or not math.isfinite(best):
        return True
    if higher_is_better:
        return score > best + tol
    return score < best - tol


def _score_gain(
    new_score: float | None,
    base_score: float | None,
    *,
    higher_is_better: bool,
) -> float | None:
    ns = safe_finite_float(new_score)
    bs = safe_finite_float(base_score)
    if ns is None or bs is None:
        return None
    return float(ns - bs) if higher_is_better else float(bs - ns)


def _find_archived_val_preds(eval_dir: Path, preferred_ext: str) -> Path | None:
    if os.path.islink(eval_dir):
        raise SymlinkViolationError(f"Symlink disallowed in archive dir: {eval_dir}")
    if not eval_dir.is_dir():
        return None
    candidates = [eval_dir / f"val_preds_unpermuted{preferred_ext}"]
    for fallback_ext in (".parquet", ".npz", ".npy"):
        if fallback_ext != preferred_ext:
            candidates.append(eval_dir / f"val_preds_unpermuted{fallback_ext}")
    for cand in candidates:
        if os.path.islink(cand):
            raise SymlinkViolationError(f"Symlink disallowed at archived predictions: {cand}")
        if cand.is_file():
            return cand
    return None


def _select_diverse_candidate_pool(
    eligible: Sequence[_CandidateEval],
    *,
    higher_is_better: bool,
    max_members: int,
) -> tuple[list[_CandidateEval], dict[_CandidateKey, dict[str, Any]]]:
    """Select up to `pool_cap` diverse candidates keyed by `(source_lab_id, eval_id)`."""

    def _sort_key(c: _CandidateEval) -> tuple[float, str, int]:
        sc = float(c.receipt.primary_score) if c.receipt.primary_score is not None else 0.0
        return (-sc if higher_is_better else sc, c.source_lab_id or "", c.receipt.eval_id)

    sigs_cache: dict[_CandidateKey, dict[str, Any]] = {}

    def _get_sig(cand: _CandidateEval) -> dict[str, Any] | None:
        ckey = _candidate_key(cand)
        if ckey in sigs_cache:
            return sigs_cache[ckey]
        if cand.signature_path is None:
            return None
        with contextlib.suppress(ValueError):
            loaded = load_error_signature(cand.signature_path)
            sigs_cache[ckey] = loaded
            return loaded
        return None

    ordered = sorted(eligible, key=_sort_key)
    pool_cap = max(_DEFAULT_CANDIDATE_POOL, max_members * 4)
    if len(ordered) <= pool_cap:
        for cand in ordered:
            _get_sig(cand)
        return ordered, sigs_cache

    selected: list[_CandidateEval] = []
    selected_keys: set[_CandidateKey] = set()

    def _add(cand: _CandidateEval) -> None:
        ckey = _candidate_key(cand)
        if ckey not in selected_keys and len(selected) < pool_cap:
            selected_keys.add(ckey)
            selected.append(cand)
            _get_sig(cand)

    # 1. Best valid eval per distinct island lab (sorted by score)
    best_by_lab: dict[str | None, _CandidateEval] = {}
    for cand in ordered:
        if cand.source_lab_id not in best_by_lab:
            best_by_lab[cand.source_lab_id] = cand
    for cand in sorted(best_by_lab.values(), key=_sort_key):
        _add(cand)

    # 2. Best valid eval per `(source_lab_id, branch_id)` (sorted by score)
    best_by_branch: dict[tuple[str | None, str | None], _CandidateEval] = {}
    for cand in ordered:
        b_key = (cand.source_lab_id, cand.receipt.branch_id)
        if b_key not in best_by_branch:
            best_by_branch[b_key] = cand
    for cand in sorted(best_by_branch.values(), key=_sort_key):
        _add(cand)

    # 3. Top-scoring evals overall up to half the pool
    for cand in ordered:
        if len(selected) >= max(max_members * 2, pool_cap // 2):
            break
        _add(cand)

    # 4. Greedily add diverse low-error-correlation evals using archived signatures
    remaining = [c for c in ordered if _candidate_key(c) not in selected_keys]
    for cand in remaining:
        _get_sig(cand)

    while remaining and len(selected) < pool_cap:
        best_div_idx: int | None = None
        best_div_key: tuple[float, float, str, int] | None = None
        for idx, cand in enumerate(remaining):
            sig_c = sigs_cache.get(_candidate_key(cand))
            corrs: list[float] = []
            if sig_c is not None:
                for sel in selected:
                    sig_s = sigs_cache.get(_candidate_key(sel))
                    if sig_s is not None:
                        r = compute_signature_error_corr(sig_c, sig_s)
                        if r is not None:
                            corrs.append(r)
            max_corr = max(corrs) if corrs else 2.0
            sc = float(cand.receipt.primary_score or 0.0)
            score_rank = -sc if higher_is_better else sc
            key = (max_corr, score_rank, cand.source_lab_id or "", cand.receipt.eval_id)
            if best_div_key is None or key < best_div_key:
                best_div_key = key
                best_div_idx = idx
        assert best_div_idx is not None
        picked = remaining.pop(best_div_idx)
        _add(picked)

    return selected, sigs_cache


def _resolve_eligible_candidates(
    paths: LabPaths,
    evals: Sequence[EvalReceipt],
    *,
    primary_metric: str,
    higher_is_better: bool,
    preferred_ext: str,
    eval_ids: Sequence[int] | None,
    include_baseline: bool,
    include_limit_violators: bool,
    max_members: int,
    source_lab_id: str | None = None,
    verify_manifests: bool = False,
) -> tuple[list[_CandidateEval], dict[_CandidateKey, dict[str, Any]]]:
    by_id: dict[int, EvalReceipt] = {ev.eval_id: ev for ev in evals}

    def _to_candidate(ev: EvalReceipt, *, strict: bool) -> _CandidateEval | None:
        if ev.primary_metric != primary_metric:
            if strict:
                raise EnsembleError(
                    f"eval_id={ev.eval_id} primary_metric={ev.primary_metric!r} != "
                    f"policy primary_metric={primary_metric!r}"
                )
            return None
        if ev.primary_score is None or not math.isfinite(ev.primary_score):
            if strict:
                raise EnsembleError(f"eval_id={ev.eval_id} has non-finite or missing primary_score")
            return None
        if ev.phase != "research" and not include_baseline:
            if strict:
                raise EnsembleError(
                    f"eval_id={ev.eval_id} has phase={ev.phase!r} (pass include_baseline=True "
                    "to allow non-research evaluations)"
                )
            return None
        if has_limit_violation(ev.audit_flags) and not include_limit_violators:
            if strict:
                raise EnsembleError(
                    f"eval_id={ev.eval_id} has eval limit violation ({ev.audit_flags}); "
                    "pass include_limit_violators=True to include it"
                )
            return None

        ev_dir = paths.archive_dir / f"eval_{ev.eval_id:04d}"
        if os.path.islink(ev_dir):
            raise SymlinkViolationError(f"Symlink disallowed in archive dir: {ev_dir}")
        if not ev_dir.is_dir():
            if strict:
                raise EnsembleError(
                    f"Archive directory missing for eval_id={ev.eval_id}: {ev_dir}"
                )
            return None
        preds_path = _find_archived_val_preds(ev_dir, preferred_ext)
        if preds_path is None:
            if strict:
                raise EnsembleError(
                    f"Archived val_preds_unpermuted file missing for eval_id={ev.eval_id} "
                    f"in {ev_dir}"
                )
            return None
        if verify_manifests:
            _verify_optional_eval_archive_manifest(
                ev_dir,
                ev,
                preds_path,
                source_lab_id=source_lab_id,
            )
        sig_cand = ev_dir / "error_signature.npz"
        if os.path.islink(sig_cand):
            raise SymlinkViolationError(f"Symlink disallowed at error signature: {sig_cand}")
        sig_path = sig_cand if sig_cand.is_file() else None
        return _CandidateEval(
            receipt=ev,
            archive_dir=ev_dir,
            preds_path=preds_path,
            signature_path=sig_path,
            source_lab_id=source_lab_id,
        )

    if eval_ids is not None:
        dedup_ids: list[int] = []
        seen_ids: set[int] = set()
        for raw_id in eval_ids:
            if isinstance(raw_id, bool) or not isinstance(raw_id, int) or raw_id < 1:
                raise ValueError(f"Invalid eval_id in eval_ids: {raw_id!r}")
            if raw_id not in seen_ids:
                seen_ids.add(raw_id)
                dedup_ids.append(raw_id)
        if not dedup_ids:
            raise ValueError("eval_ids cannot be empty when explicitly provided")
        sigs_cache: dict[_CandidateKey, dict[str, Any]] = {}
        explicit_cands: list[_CandidateEval] = []
        for eid in dedup_ids:
            rec = by_id.get(eid)
            if rec is None:
                raise EnsembleError(f"Requested eval_id={eid} not found in LabDB")
            cand = _to_candidate(rec, strict=True)
            assert cand is not None
            if cand.signature_path is not None:
                with contextlib.suppress(ValueError):
                    sigs_cache[_candidate_key(cand)] = load_error_signature(cand.signature_path)
            explicit_cands.append(cand)
        return explicit_cands, sigs_cache

    eligible: list[_CandidateEval] = []
    for ev in evals:
        cand = _to_candidate(ev, strict=False)
        if cand is not None:
            eligible.append(cand)
    if not eligible:
        raise EnsembleError(
            f"No eligible archived evaluations found for primary_metric={primary_metric!r}"
        )

    return _select_diverse_candidate_pool(
        eligible,
        higher_is_better=higher_is_better,
        max_members=max_members,
    )


def _build_grouped_or_block_folds(
    n_items: int,
    *,
    n_cv_folds: int,
    seed: int,
    group_values: Sequence[Any] | None = None,
) -> list[np.ndarray]:
    if n_items <= 0:
        return []
    if group_values is not None and len(group_values) == n_items:
        grouped: dict[str, list[int]] = {}
        valid_groups_found = 0
        for idx, raw_val in enumerate(group_values):
            g = is_valid_group_value(raw_val)
            if g is not None:
                valid_groups_found += 1
                grouped.setdefault(g, []).append(idx)
            else:
                grouped.setdefault(f"__row_{idx}", []).append(idx)

        if valid_groups_found > 0 and len(grouped) >= 2:
            k = min(n_cv_folds, len(grouped))
            unique_groups = sorted(grouped.keys())
            rng = np.random.default_rng(seed)
            perm = rng.permutation(len(unique_groups))
            shuffled_groups = [unique_groups[int(i)] for i in perm]
            # Assign larger groups first (stable tie-break by shuffled order) to smallest fold.
            ordered_groups = sorted(shuffled_groups, key=lambda g: -len(grouped[g]))
            fold_lists: list[list[int]] = [[] for _ in range(k)]
            for g in ordered_groups:
                smallest = min(range(k), key=lambda f_idx: len(fold_lists[f_idx]))
                fold_lists[smallest].extend(grouped[g])
            return [np.asarray(sorted(fl), dtype=np.int64) for fl in fold_lists if fl]

    k = min(n_cv_folds, n_items)
    if k < 2:
        return [np.arange(n_items, dtype=np.int64)]
    raw_splits = np.array_split(np.arange(n_items, dtype=np.int64), k)
    return [arr for arr in raw_splits if arr.size > 0]


def _resolve_scalar_group_values(
    val_labels_df: pd.DataFrame,
    *,
    primary_metric: str,
    policy: CampaignPolicy,
    prepared: PreparedSplitFiles,
) -> list[Any] | None:
    col_cfg: dict[str, Any] = {}
    if isinstance(prepared.metadata.get("column_mapping"), Mapping):
        col_cfg.update(dict(prepared.metadata["column_mapping"]))
    if policy.task_config:
        col_cfg.update(dict(policy.task_config))

    candidates: list[str] = []
    if primary_metric.startswith("allelic_delta."):
        raw_allele = col_cfg.get("allele_group_col", "variant_id")
        if isinstance(raw_allele, str) and raw_allele.strip():
            candidates.append(raw_allele.strip())
    raw_group = col_cfg.get("group_col", "feat_id")
    if isinstance(raw_group, str) and raw_group.strip():
        candidates.append(raw_group.strip())

    for col in candidates:
        if col in val_labels_df.columns:
            vals = val_labels_df[col].tolist()
            if any(is_valid_group_value(v) is not None for v in vals):
                return vals
    return None


def _fit_caruana_weights(
    preds_stack: np.ndarray,
    score_fn: Callable[[np.ndarray], float | None],
    *,
    max_members: int,
    higher_is_better: bool,
    clip_unit_interval: bool,
    max_rounds: int = _CARUANA_MAX_ROUNDS,
) -> np.ndarray:
    """Caruana greedy forward selection with replacement capped at `max_members` distinct models."""
    n_models = int(preds_stack.shape[0])
    if n_models == 1:
        return np.ones(1, dtype=np.float64)

    counts = np.zeros(n_models, dtype=np.int64)
    best_counts = np.zeros(n_models, dtype=np.int64)
    best_overall_score: float | None = None
    running_sum = np.zeros_like(preds_stack[0], dtype=np.float64)

    for round_idx in range(1, max_rounds + 1):
        selected_set = {i for i in range(n_models) if counts[i] > 0}
        if len(selected_set) >= max_members:
            allowed = sorted(selected_set)
        else:
            allowed = list(range(n_models))

        best_m: int | None = None
        best_round_score: float | None = None
        for m in allowed:
            cand_pred = (running_sum + preds_stack[m]) / float(round_idx)
            if clip_unit_interval:
                cand_pred = np.clip(cand_pred, 0.0, 1.0)
            sc = score_fn(cand_pred)
            if _is_better_score(sc, best_round_score, higher_is_better=higher_is_better):
                best_round_score = sc
                best_m = m

        if best_m is None:
            break
        counts[best_m] += 1
        running_sum += preds_stack[best_m]
        if _is_better_score(
            best_round_score,
            best_overall_score,
            higher_is_better=higher_is_better,
            tol=1e-12,
        ):
            best_overall_score = best_round_score
            best_counts = counts.copy()

    total_picks = int(np.sum(best_counts))
    if total_picks <= 0:
        out = np.zeros(n_models, dtype=np.float64)
        out[0] = 1.0
        return out
    return best_counts.astype(np.float64) / float(total_picks)


def _fit_simplex_weights(
    preds_stack: np.ndarray,
    score_fn: Callable[[np.ndarray], float | None],
    *,
    max_members: int,
    higher_is_better: bool,
    clip_unit_interval: bool,
) -> np.ndarray:
    """Fit non-negative simplex weights via SLSQP with mild L2 shrinkage toward uniform `1/K`."""
    n_models = int(preds_stack.shape[0])
    if n_models == 1:
        return np.ones(1, dtype=np.float64)

    single_scores: list[float | None] = []
    for m in range(n_models):
        p_m = np.clip(preds_stack[m], 0.0, 1.0) if clip_unit_interval else preds_stack[m]
        single_scores.append(score_fn(p_m))
    valid_singles = [s for s in single_scores if s is not None]
    best_single_idx = 0
    best_single_sc: float | None = None
    for idx, sc in enumerate(single_scores):
        if _is_better_score(sc, best_single_sc, higher_is_better=higher_is_better):
            best_single_sc = sc
            best_single_idx = idx

    if valid_singles:
        spread = float(max(valid_singles) - min(valid_singles))
        mag = max(abs(max(valid_singles)), abs(min(valid_singles)), 1e-3)
        reg_lambda = float(np.clip(0.005 * max(spread, 0.1 * mag), 1e-5, 0.02))
    else:
        reg_lambda = 1e-3

    def _solve_subset(subset_idx: list[int]) -> np.ndarray:
        k = len(subset_idx)
        if k == 1:
            return np.ones(1, dtype=np.float64)
        sub_stack = preds_stack[subset_idx]
        uniform = np.full(k, 1.0 / float(k), dtype=np.float64)

        def _objective(w_raw: np.ndarray) -> float:
            w = np.maximum(np.asarray(w_raw, dtype=np.float64), 0.0)
            w_sum = float(np.sum(w))
            w_norm = (w / w_sum) if w_sum > 1e-12 else uniform
            blended = np.tensordot(w_norm, sub_stack, axes=(0, 0))
            if clip_unit_interval:
                blended = np.clip(blended, 0.0, 1.0)
            sc = score_fn(blended)
            if sc is None or not math.isfinite(sc):
                return 1e6
            loss = (-sc if higher_is_better else sc)
            shrink = reg_lambda * float(np.sum((w_norm - uniform) ** 2))
            return float(loss + shrink)

        best_sub_idx = 0
        best_sub_sc: float | None = None
        for loc_i, orig_i in enumerate(subset_idx):
            if _is_better_score(
                single_scores[orig_i], best_sub_sc, higher_is_better=higher_is_better
            ):
                best_sub_sc = single_scores[orig_i]
                best_sub_idx = loc_i
        one_hot = np.zeros(k, dtype=np.float64)
        one_hot[best_sub_idx] = 1.0

        candidates_w: list[np.ndarray] = [uniform, one_hot]
        with contextlib.suppress(Exception):
            res = minimize(
                _objective,
                uniform,
                method="SLSQP",
                bounds=[(0.0, 1.0)] * k,
                constraints=[{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}],
                options={"maxiter": 60, "ftol": 1e-6, "eps": 1e-3},
            )
            w_opt = np.maximum(np.asarray(res.x, dtype=np.float64), 0.0)
            if float(np.sum(w_opt)) > 1e-12 and bool(np.all(np.isfinite(w_opt))):
                candidates_w.append(w_opt / float(np.sum(w_opt)))

        chosen_w = min(candidates_w, key=_objective)
        return chosen_w / float(np.sum(chosen_w))

    full_idx = list(range(n_models))
    w_full = _solve_subset(full_idx)
    active = [i for i in range(n_models) if w_full[i] >= _WEIGHT_PRUNE_EPS]
    if not active:
        out = np.zeros(n_models, dtype=np.float64)
        out[best_single_idx] = 1.0
        return out
    if len(active) > max_members:
        active.sort(key=lambda i: (-w_full[i], i))
        kept = sorted(active[:max_members])
        w_kept = _solve_subset(kept)
        out = np.zeros(n_models, dtype=np.float64)
        for loc_i, orig_i in enumerate(kept):
            out[orig_i] = w_kept[loc_i]
    else:
        out = np.where(w_full >= _WEIGHT_PRUNE_EPS, w_full, 0.0)
    total = float(np.sum(out))
    if total <= 0.0:
        out = np.zeros(n_models, dtype=np.float64)
        out[best_single_idx] = 1.0
        return out
    return out / total


def _fit_equal_weights(
    preds_stack: np.ndarray,
    score_fn: Callable[[np.ndarray], float | None],
    *,
    max_members: int,
    higher_is_better: bool,
    clip_unit_interval: bool,
    pairwise_corr: np.ndarray | None = None,
) -> np.ndarray:
    """Start with top-1 and greedily add members maximizing ensemble gain / diversity (1/K)."""
    n_models = int(preds_stack.shape[0])
    if n_models == 1:
        return np.ones(1, dtype=np.float64)

    best_first = 0
    best_score: float | None = None
    for m in range(n_models):
        p_m = np.clip(preds_stack[m], 0.0, 1.0) if clip_unit_interval else preds_stack[m]
        sc = score_fn(p_m)
        if _is_better_score(sc, best_score, higher_is_better=higher_is_better):
            best_score = sc
            best_first = m

    selected = [best_first]
    running_sum = preds_stack[best_first].astype(np.float64, copy=True)
    current_score = best_score

    while len(selected) < min(max_members, n_models):
        best_next: int | None = None
        best_next_score: float | None = None
        best_next_div: float = 2.0
        next_k = float(len(selected) + 1)

        for m in range(n_models):
            if m in selected:
                continue
            cand_pred = (running_sum + preds_stack[m]) / next_k
            if clip_unit_interval:
                cand_pred = np.clip(cand_pred, 0.0, 1.0)
            sc = score_fn(cand_pred)
            if sc is None or not math.isfinite(sc):
                continue
            if not _is_better_score(sc, current_score, higher_is_better=higher_is_better, tol=1e-9):
                continue
            mean_corr = 0.0
            if pairwise_corr is not None:
                c_vals = [
                    float(pairwise_corr[m, s])
                    for s in selected
                    if math.isfinite(float(pairwise_corr[m, s]))
                ]
                mean_corr = float(np.mean(c_vals)) if c_vals else 0.0

            is_new_best = (
                best_next is None
                or _is_better_score(
                    sc, best_next_score, higher_is_better=higher_is_better, tol=1e-9
                )
                or (
                    best_next_score is not None
                    and abs(sc - best_next_score) <= 1e-9
                    and mean_corr < best_next_div
                )
            )
            if is_new_best:
                best_next = m
                best_next_score = sc
                best_next_div = mean_corr

        if best_next is None:
            break
        selected.append(best_next)
        running_sum += preds_stack[best_next]
        current_score = best_next_score

    weights = np.zeros(n_models, dtype=np.float64)
    w_val = 1.0 / float(len(selected))
    for m in selected:
        weights[m] = w_val
    return weights


def _aggregate_fold_weights(
    fold_weights: Sequence[np.ndarray],
    *,
    max_members: int,
    equal_weights: bool = False,
) -> np.ndarray:
    mean_w = np.mean(np.stack(fold_weights, axis=0), axis=0)
    active = [i for i, w in enumerate(mean_w.tolist()) if w >= _WEIGHT_PRUNE_EPS]
    if not active:
        top_i = int(np.argmax(mean_w))
        active = [top_i]
    if len(active) > max_members:
        active.sort(key=lambda i: (-float(mean_w[i]), i))
        active = sorted(active[:max_members])
    out = np.zeros_like(mean_w, dtype=np.float64)
    if equal_weights:
        w_eq = 1.0 / float(len(active))
        for i in active:
            out[i] = w_eq
        return out
    for i in active:
        out[i] = float(mean_w[i])
    return out / float(np.sum(out))


def _compute_pairwise_corr_matrix(
    candidates: Sequence[_CandidateEval],
    sigs_cache: Mapping[_CandidateKey, Mapping[str, Any]],
    preds_stack: np.ndarray,
    y_true: np.ndarray,
) -> np.ndarray:
    n = len(candidates)
    mat = np.full((n, n), np.nan, dtype=np.float64)
    residuals_flat: list[np.ndarray] | None = None

    for i in range(n):
        mat[i, i] = 1.0
        sig_i = sigs_cache.get(_candidate_key(candidates[i]))
        for j in range(i + 1, n):
            sig_j = sigs_cache.get(_candidate_key(candidates[j]))
            corr: float | None = None
            if sig_i is not None and sig_j is not None:
                corr = compute_signature_error_corr(sig_i, sig_j)
            if corr is None:
                if residuals_flat is None:
                    yt_f = y_true.astype(np.float64, copy=False).ravel()
                    residuals_flat = [
                        preds_stack[k].astype(np.float64, copy=False).ravel() - yt_f
                        for k in range(n)
                    ]
                corr = pearson_r(residuals_flat[i], residuals_flat[j])
            if corr is not None and math.isfinite(corr):
                mat[i, j] = float(corr)
                mat[j, i] = float(corr)
    return mat


def _mean_pairwise_corr_for_subset(
    corr_matrix: np.ndarray,
    selected_indices: Sequence[int],
) -> float | None:
    if len(selected_indices) < 2:
        return None
    vals: list[float] = []
    for a_pos in range(len(selected_indices)):
        i = selected_indices[a_pos]
        for b_pos in range(a_pos + 1, len(selected_indices)):
            j = selected_indices[b_pos]
            v = safe_finite_float(corr_matrix[i, j])
            if v is not None:
                vals.append(v)
    return float(np.mean(vals)) if vals else None


# ------------------------------------------------------------------
# Task-aware evaluation adapters for CV inner loops
# ------------------------------------------------------------------


def _build_scalar_scorer(
    *,
    task: TaskSpec,
    prepared: PreparedSplitFiles,
    val_labels_df: pd.DataFrame,
    y_true_2d: np.ndarray,
    target_cols: list[str],
    primary_metric: str,
    task_config: Mapping[str, Any],
    scratch_dir: Path,
) -> tuple[
    Callable[[np.ndarray, np.ndarray], float | None],
    Callable[[np.ndarray], float | None],
]:
    fast_stat = _FAST_SCALAR_STATS.get(primary_metric)
    id_col = prepared.id_column
    canon_ids = [str(v).strip() for v in val_labels_df[id_col].tolist()]

    def _eval_full_exact(y_pred_2d: np.ndarray) -> float | None:
        pred_path = scratch_dir / f"full_preds_{uuid.uuid4().hex[:8]}.parquet"
        data: dict[str, Any] = {id_col: canon_ids}
        for j, col in enumerate(target_cols):
            data[col] = y_pred_2d[:, j]
        pd.DataFrame(data).to_parquet(pred_path, index=False)
        try:
            rep = task.evaluate(
                prepared,
                pred_path,
                primary_metric=primary_metric,
                n_resamples=0,
                task_config=task_config,
            )
            return safe_finite_float(rep.primary_score)
        finally:
            pred_path.unlink(missing_ok=True)

    if fast_stat is not None:
        def _score_subset_fast(idx: np.ndarray, y_pred_sub: np.ndarray) -> float | None:
            yt_sub = y_true_2d[idx]
            vals: list[float] = []
            for j in range(yt_sub.shape[1]):
                v = safe_finite_float(fast_stat(yt_sub[:, j], y_pred_sub[:, j]))
                if v is not None:
                    vals.append(v)
            return float(np.mean(vals)) if vals else None

        return _score_subset_fast, _eval_full_exact

    # General scalar metric path (e.g., fragment_sense.*, feature_all.*, allelic_delta.*)
    subset_cache: dict[str, tuple[PreparedSplitFiles, list[str]]] = {}

    def _get_subset_prepared(idx: np.ndarray) -> tuple[PreparedSplitFiles, list[str]]:
        key = hashlib.blake2b(
            np.ascontiguousarray(idx, dtype=np.int64).tobytes(), digest_size=16
        ).hexdigest()
        cached = subset_cache.get(key)
        if cached is not None:
            return cached
        sub_df = val_labels_df.iloc[idx].reset_index(drop=True)
        sub_lbl_path = scratch_dir / f"sub_labels_{len(subset_cache)}.parquet"
        sub_df.to_parquet(sub_lbl_path, index=False)
        sub_ids = [str(v).strip() for v in sub_df[id_col].tolist()]
        sub_prep = prepared.model_copy(
            update={
                "val_labels_path": sub_lbl_path,
                "n_val": len(sub_df),
            }
        )
        subset_cache[key] = (sub_prep, sub_ids)
        return sub_prep, sub_ids

    def _score_subset_general(idx: np.ndarray, y_pred_sub: np.ndarray) -> float | None:
        sub_prep, sub_ids = _get_subset_prepared(idx)
        pred_path = scratch_dir / f"sub_preds_{uuid.uuid4().hex[:8]}.parquet"
        data: dict[str, Any] = {id_col: sub_ids}
        for j, col in enumerate(target_cols):
            data[col] = y_pred_sub[:, j]
        pd.DataFrame(data).to_parquet(pred_path, index=False)
        try:
            rep = task.evaluate(
                sub_prep,
                pred_path,
                primary_metric=primary_metric,
                n_resamples=0,
                task_config=task_config,
            )
            return safe_finite_float(rep.primary_score)
        finally:
            pred_path.unlink(missing_ok=True)

    return _score_subset_general, _eval_full_exact


def _build_profile_scorer(
    *,
    task: TaskSpec,
    prepared: PreparedSplitFiles,
    val_labels: Mapping[str, np.ndarray],
    is_windowed: bool,
    primary_metric: str,
    task_config: Mapping[str, Any],
    scratch_dir: Path,
) -> tuple[
    Callable[[np.ndarray, np.ndarray], float | None],
    Callable[[np.ndarray], float | None],
]:
    y_true = np.asarray(val_labels["targets"])
    n_win = int(y_true.shape[0]) if is_windowed else 0
    n_pos = int(y_true.shape[-1]) if not is_windowed else 0
    base_mask1 = (
        np.asarray(val_labels["mask1"], dtype=bool) if "mask1" in val_labels else None
    )
    row_id_full = np.asarray(val_labels["row_id"]) if "row_id" in val_labels else None

    def _eval_full_exact(y_pred_full: np.ndarray) -> float | None:
        pred_path = scratch_dir / f"full_preds_{uuid.uuid4().hex[:8]}.npz"
        payload: dict[str, Any] = {"preds": np.ascontiguousarray(y_pred_full, dtype=np.float32)}
        if is_windowed and row_id_full is not None:
            payload["row_id"] = row_id_full
        np.savez(pred_path, **payload)
        try:
            rep = task.evaluate(
                prepared,
                pred_path,
                primary_metric=primary_metric,
                n_resamples=0,
                task_config=task_config,
            )
            return safe_finite_float(rep.primary_score)
        finally:
            pred_path.unlink(missing_ok=True)

    subset_cache: dict[
        str,
        tuple[PreparedSplitFiles, np.ndarray | None, dict[str, Any]],
    ] = {}

    def _get_subset_context(
        idx: np.ndarray,
    ) -> tuple[PreparedSplitFiles, np.ndarray | None, dict[str, Any]]:
        key = hashlib.blake2b(
            np.ascontiguousarray(idx, dtype=np.int64).tobytes(), digest_size=16
        ).hexdigest()
        cached = subset_cache.get(key)
        if cached is not None:
            return cached

        sub_lbl_path = scratch_dir / f"sub_labels_{len(subset_cache)}.npz"
        if is_windowed:
            sub_payload: dict[str, Any] = {}
            for k, arr in val_labels.items():
                if arr.ndim >= 1 and arr.shape[0] == n_win:
                    sub_payload[k] = arr[idx]
                else:
                    sub_payload[k] = arr
            np.savez(sub_lbl_path, **sub_payload)
            sub_targets = sub_payload["targets"]
            sub_meta = {
                **prepared.metadata,
                "expected_val_shape": list(sub_targets.shape),
                "total_positions": int(sub_targets.shape[0] * 2 * sub_targets.shape[-1]),
                "rc_probe_map_path": None,
            }
            sub_prep = prepared.model_copy(
                update={
                    "val_labels_path": sub_lbl_path,
                    "n_val": int(idx.size),
                    "metadata": sub_meta,
                }
            )
            sub_rid = sub_payload.get("row_id")
            sub_cfg = dict(task_config)
            subset_cache[key] = (sub_prep, sub_rid, sub_cfg)
            return sub_prep, sub_rid, sub_cfg

        # Native profile geometry: mask out non-fold positions via mask1 without altering intervals.
        pos_mask = np.zeros(n_pos, dtype=bool)
        pos_mask[idx] = True
        if base_mask1 is not None:
            if base_mask1.shape == (n_pos,):
                eff_mask = base_mask1 & pos_mask
            elif base_mask1.ndim == 2 and base_mask1.shape[1] == n_pos:
                eff_mask = base_mask1 & pos_mask[None, :]
            else:
                eff_mask = np.broadcast_to(pos_mask, base_mask1.shape) & base_mask1
        else:
            eff_mask = pos_mask

        sub_payload = {k: v for k, v in val_labels.items() if k != "mask1"}
        sub_payload["mask1"] = eff_mask
        np.savez(sub_lbl_path, **sub_payload)
        sub_prep = prepared.model_copy(
            update={
                "val_labels_path": sub_lbl_path,
                "metadata": {**prepared.metadata, "rc_probe_map_path": None},
            }
        )
        sub_cfg = {**dict(task_config), "val_mask": "mask1"}
        subset_cache[key] = (sub_prep, None, sub_cfg)
        return sub_prep, None, sub_cfg

    def _score_subset(idx: np.ndarray, y_pred_sub: np.ndarray) -> float | None:
        sub_prep, sub_rid, sub_cfg = _get_subset_context(idx)
        pred_path = scratch_dir / f"sub_preds_{uuid.uuid4().hex[:8]}.npz"
        payload: dict[str, Any] = {"preds": np.ascontiguousarray(y_pred_sub, dtype=np.float32)}
        if is_windowed and sub_rid is not None:
            payload["row_id"] = sub_rid
        np.savez(pred_path, **payload)
        try:
            rep = task.evaluate(
                sub_prep,
                pred_path,
                primary_metric=primary_metric,
                n_resamples=0,
                task_config=sub_cfg,
            )
            return safe_finite_float(rep.primary_score)
        finally:
            pred_path.unlink(missing_ok=True)

    return _score_subset, _eval_full_exact


def _fit_method_on_stack(
    method: Literal["caruana", "simplex", "equal"],
    preds_stack: np.ndarray,
    score_fn: Callable[[np.ndarray], float | None],
    *,
    max_members: int,
    higher_is_better: bool,
    clip_unit_interval: bool,
    pairwise_corr: np.ndarray | None,
) -> np.ndarray:
    if method == "caruana":
        return _fit_caruana_weights(
            preds_stack,
            score_fn,
            max_members=max_members,
            higher_is_better=higher_is_better,
            clip_unit_interval=clip_unit_interval,
        )
    if method == "simplex":
        return _fit_simplex_weights(
            preds_stack,
            score_fn,
            max_members=max_members,
            higher_is_better=higher_is_better,
            clip_unit_interval=clip_unit_interval,
        )
    if method == "equal":
        return _fit_equal_weights(
            preds_stack,
            score_fn,
            max_members=max_members,
            higher_is_better=higher_is_better,
            clip_unit_interval=clip_unit_interval,
            pairwise_corr=pairwise_corr,
        )
    raise ValueError(f"Unsupported ensemble method: {method!r}")


def _load_prepared_splits_for_lab(paths: LabPaths, db: LabDB) -> PreparedSplitFiles:
    meta_prepared = db.get_meta("prepared_splits")
    if isinstance(meta_prepared, dict):
        return PreparedSplitFiles.model_validate(meta_prepared)
    sealed_json = paths.sealed_dir / "prepared_splits.json"
    with open_regular_nofollow(sealed_json) as handle:
        return PreparedSplitFiles.model_validate_json(handle.read().decode("utf-8"))


def _fit_and_build_ensemble(
    *,
    output_paths: LabPaths,
    output_lab_id: str,
    policy: CampaignPolicy,
    prepared: PreparedSplitFiles,
    task: TaskSpec,
    primary_metric: str,
    higher_is_better: bool,
    candidates: Sequence[_CandidateEval],
    sigs_cache: Mapping[_CandidateKey, Mapping[str, Any]],
    method: Literal["caruana", "simplex", "equal"],
    max_members: int,
    n_cv_folds: int,
    ensemble_id: str,
    seed: int,
    min_gain: float | None,
    source_lab_ids: Sequence[str],
    record_source_labs: bool,
    persist: bool,
    update_latest: bool,
) -> EnsembleSpec:
    merged_task_cfg: dict[str, Any] = {}
    if isinstance(prepared.metadata.get("config"), Mapping):
        merged_task_cfg.update(dict(prepared.metadata["config"]))
    if policy.task_config:
        merged_task_cfg.update(dict(policy.task_config))
    clip_unit_interval = bool(
        merged_task_cfg.get("preset") == "epic"
        or merged_task_cfg.get("require_unit_interval")
        or primary_metric.startswith("epic.")
    )

    assert_no_symlinks(prepared.val_labels_path)
    target_kind = prepared.target_kind
    if os.path.islink(output_paths.lab_home) or os.path.islink(output_paths.scratch_dir):
        raise SymlinkViolationError(
            f"Symlink disallowed at output scratch path: {output_paths.scratch_dir}"
        )
    output_paths.scratch_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix="weave_ensemble_", dir=str(output_paths.scratch_dir)
    ) as tmp_str:
        scratch_dir = Path(tmp_str)

        if target_kind == TargetKind.SCALAR:
            val_labels_df = _read_tabular_nofollow(prepared.val_labels_path)
            id_col = prepared.id_column
            target_cols = list(prepared.target_columns)
            canon_ids = [str(v).strip() for v in val_labels_df[id_col].tolist()]
            canon_set = set(canon_ids)
            y_true = val_labels_df[target_cols].to_numpy(dtype=np.float64)

            pred_arrays: list[np.ndarray] = []
            for cand in candidates:
                pdf = _read_tabular_nofollow(cand.preds_path)
                p_ids = [str(v).strip() for v in pdf[id_col].tolist()]
                if (
                    len(p_ids) != len(canon_ids)
                    or len(set(p_ids)) != len(p_ids)
                    or set(p_ids) != canon_set
                ):
                    raise EnsembleError(
                        f"Archived predictions for {_candidate_label(cand)} do not align "
                        "with val_labels row_id"
                    )
                if p_ids == canon_ids:
                    arr = pdf[target_cols].to_numpy(dtype=np.float64)
                else:
                    indexed = pdf.assign(_weave_id=p_ids).set_index("_weave_id")
                    arr = indexed.loc[canon_ids, target_cols].to_numpy(dtype=np.float64)
                if not bool(np.all(np.isfinite(arr))):
                    raise EnsembleError(
                        f"Archived predictions for {_candidate_label(cand)} contain NaN/Inf"
                    )
                pred_arrays.append(arr)

            preds_stack = np.stack(pred_arrays, axis=0)
            group_vals = _resolve_scalar_group_values(
                val_labels_df,
                primary_metric=primary_metric,
                policy=policy,
                prepared=prepared,
            )
            folds = _build_grouped_or_block_folds(
                len(canon_ids),
                n_cv_folds=n_cv_folds,
                seed=seed,
                group_values=group_vals,
            )
            score_subset_fn, eval_full_fn = _build_scalar_scorer(
                task=task,
                prepared=prepared,
                val_labels_df=val_labels_df,
                y_true_2d=y_true,
                target_cols=target_cols,
                primary_metric=primary_metric,
                task_config=policy.task_config,
                scratch_dir=scratch_dir,
            )
            is_windowed_profile = False
            native_profile = False
        else:
            with open_regular_nofollow(prepared.val_labels_path) as handle, np.load(
                handle, allow_pickle=False
            ) as zf:
                val_labels_npz: dict[str, np.ndarray] = {k: np.asarray(zf[k]) for k in zf.files}
            y_true = np.asarray(val_labels_npz["targets"], dtype=np.float64)
            y_shape = y_true.shape
            geometry = str(prepared.metadata.get("geometry", "windowed"))
            is_windowed_profile = prepared.val_inputs_mount_dir is None and geometry == "windowed"
            native_profile = not is_windowed_profile
            label_row_ids = (
                _decode_str_list(val_labels_npz["row_id"])
                if (is_windowed_profile and "row_id" in val_labels_npz)
                else None
            )
            label_row_set = set(label_row_ids) if label_row_ids is not None else None

            pred_arrays = []
            for cand in candidates:
                arr, rid_arr, _ = _load_profile_pred_array(cand.preds_path)
                if arr.shape != y_shape:
                    raise EnsembleError(
                        f"Archived predictions for {_candidate_label(cand)} shape "
                        f"{arr.shape} != expected {y_shape}"
                    )
                if label_row_ids is not None and rid_arr is not None:
                    assert label_row_set is not None
                    p_rids = _decode_str_list(rid_arr)
                    if (
                        len(p_rids) != len(label_row_ids)
                        or len(set(p_rids)) != len(p_rids)
                        or set(p_rids) != label_row_set
                    ):
                        raise EnsembleError(
                            f"Archived windowed row_id mismatch for {_candidate_label(cand)}"
                        )
                    if p_rids != label_row_ids:
                        idx_by_id = {rid: i for i, rid in enumerate(p_rids)}
                        order = np.asarray(
                            [idx_by_id[rid] for rid in label_row_ids], dtype=np.int64
                        )
                        arr = arr[order]
                pred_arrays.append(arr.astype(np.float64, copy=False))

            preds_stack = np.stack(pred_arrays, axis=0)
            n_fold_items = int(y_shape[0]) if is_windowed_profile else int(y_shape[-1])
            folds = _build_grouped_or_block_folds(
                n_fold_items,
                n_cv_folds=n_cv_folds,
                seed=seed,
                group_values=None,
            )
            score_subset_fn, eval_full_fn = _build_profile_scorer(
                task=task,
                prepared=prepared,
                val_labels=val_labels_npz,
                is_windowed=is_windowed_profile,
                primary_metric=primary_metric,
                task_config=policy.task_config,
                scratch_dir=scratch_dir,
            )

        corr_matrix = _compute_pairwise_corr_matrix(candidates, sigs_cache, preds_stack, y_true)

        best_single_idx = 0
        best_single_score: float | None = None
        for idx, cand in enumerate(candidates):
            sc = safe_finite_float(cand.receipt.primary_score)
            if sc is None:
                sc = eval_full_fn(preds_stack[idx])
            if _is_better_score(sc, best_single_score, higher_is_better=higher_is_better):
                best_single_score = sc
                best_single_idx = idx
        best_single_cand = candidates[best_single_idx]
        best_single_eval_id = best_single_cand.receipt.eval_id

        n_candidates = len(candidates)
        if n_candidates == 1 or len(folds) < 2:
            final_weights = _fit_method_on_stack(
                method,
                preds_stack,
                eval_full_fn,
                max_members=max_members,
                higher_is_better=higher_is_better,
                clip_unit_interval=clip_unit_interval,
                pairwise_corr=corr_matrix,
            )
            full_blend = np.tensordot(final_weights, preds_stack, axes=(0, 0))
            if clip_unit_interval:
                full_blend = np.clip(full_blend, 0.0, 1.0)
            val_in_sample_score = eval_full_fn(full_blend)
            val_cv_score = val_in_sample_score
        else:
            oof_preds = np.zeros_like(preds_stack[0], dtype=np.float64)
            fold_weights_list: list[np.ndarray] = []

            for f_idx in range(len(folds)):
                val_idx = folds[f_idx]
                train_idx = np.concatenate(
                    [folds[j] for j in range(len(folds)) if j != f_idx]
                )
                train_idx.sort()

                if native_profile:
                    def _fold_score_native(
                        pred_full: np.ndarray,
                        t_idx: np.ndarray = train_idx,
                    ) -> float | None:
                        return score_subset_fn(t_idx, pred_full)

                    w_fold = _fit_method_on_stack(
                        method,
                        preds_stack,
                        _fold_score_native,
                        max_members=max_members,
                        higher_is_better=higher_is_better,
                        clip_unit_interval=clip_unit_interval,
                        pairwise_corr=corr_matrix,
                    )
                    fold_full_blend = np.tensordot(w_fold, preds_stack, axes=(0, 0))
                    if clip_unit_interval:
                        fold_full_blend = np.clip(fold_full_blend, 0.0, 1.0)
                    oof_preds[..., val_idx] = fold_full_blend[..., val_idx]
                else:
                    train_stack = preds_stack[:, train_idx]

                    def _fold_score_sub(
                        pred_sub: np.ndarray,
                        t_idx: np.ndarray = train_idx,
                    ) -> float | None:
                        return score_subset_fn(t_idx, pred_sub)

                    w_fold = _fit_method_on_stack(
                        method,
                        train_stack,
                        _fold_score_sub,
                        max_members=max_members,
                        higher_is_better=higher_is_better,
                        clip_unit_interval=clip_unit_interval,
                        pairwise_corr=corr_matrix,
                    )
                    val_blend = np.tensordot(w_fold, preds_stack[:, val_idx], axes=(0, 0))
                    if clip_unit_interval:
                        val_blend = np.clip(val_blend, 0.0, 1.0)
                    oof_preds[val_idx] = val_blend

                fold_weights_list.append(w_fold)

            val_cv_score = eval_full_fn(oof_preds)

            if method == "equal":
                def _mean_fold_score(pred_full: np.ndarray) -> float | None:
                    f_scores: list[float] = []
                    for v_idx in folds:
                        p_slice = pred_full if native_profile else pred_full[v_idx]
                        sc = score_subset_fn(v_idx, p_slice)
                        if sc is not None and math.isfinite(sc):
                            f_scores.append(sc)
                    if not f_scores:
                        return eval_full_fn(pred_full)
                    return float(np.mean(f_scores))

                final_weights = _fit_equal_weights(
                    preds_stack,
                    _mean_fold_score,
                    max_members=max_members,
                    higher_is_better=higher_is_better,
                    clip_unit_interval=clip_unit_interval,
                    pairwise_corr=corr_matrix,
                )
            else:
                final_weights = _aggregate_fold_weights(
                    fold_weights_list,
                    max_members=max_members,
                    equal_weights=False,
                )

            full_blend = np.tensordot(final_weights, preds_stack, axes=(0, 0))
            if clip_unit_interval:
                full_blend = np.clip(full_blend, 0.0, 1.0)
            val_in_sample_score = eval_full_fn(full_blend)

    selected_indices = [i for i, w in enumerate(final_weights.tolist()) if w > 0.0]
    ref_ens_score = val_cv_score if val_cv_score is not None else val_in_sample_score
    val_gain = _score_gain(ref_ens_score, best_single_score, higher_is_better=higher_is_better)

    if (
        min_gain is not None
        and len(selected_indices) > 1
        and (val_gain is None or val_gain < float(min_gain) - 1e-12)
    ):
        final_weights = np.zeros(len(candidates), dtype=np.float64)
        final_weights[best_single_idx] = 1.0
        selected_indices = [best_single_idx]
        val_cv_score = best_single_score
        val_in_sample_score = best_single_score
        val_gain = 0.0

    selected_indices.sort(
        key=lambda i: (
            -float(final_weights[i]),
            candidates[i].source_lab_id or "",
            candidates[i].receipt.eval_id,
        )
    )

    members: list[EnsembleMemberSpec] = []
    for idx in selected_indices:
        cand = candidates[idx]
        ev = cand.receipt
        members.append(
            EnsembleMemberSpec(
                eval_id=ev.eval_id,
                source_lab_id=cand.source_lab_id if record_source_labs else None,
                branch_id=ev.branch_id,
                weight=float(final_weights[idx]),
                val_primary_score=safe_finite_float(ev.primary_score),
                git_commit=ev.git_commit,
                code_tree_sha256=ev.code_tree_sha256,
                checkpoint_sha256=ev.checkpoint_sha256,
                archive_dir=str(cand.archive_dir),
                infer_s=float(ev.infer_s),
                ckpt_mb=float(ev.ckpt_mb),
            )
        )

    mean_pair_corr = _mean_pairwise_corr_for_subset(corr_matrix, selected_indices)

    draft = EnsembleSpec(
        schema_version=1,
        ensemble_id=ensemble_id,
        lab_id=output_lab_id,
        task_name=policy.task_name,
        primary_metric=primary_metric,
        higher_is_better=higher_is_better,
        method=method,
        max_members=max_members,
        members=members,
        val_cv_score=safe_finite_float(val_cv_score),
        val_in_sample_score=safe_finite_float(val_in_sample_score),
        best_single_eval_id=best_single_eval_id,
        best_single_source_lab_id=(
            best_single_cand.source_lab_id if record_source_labs else None
        ),
        source_lab_ids=list(source_lab_ids) if record_source_labs else [],
        best_single_val_score=safe_finite_float(best_single_score),
        val_gain_over_best_single=safe_finite_float(val_gain),
        mean_pairwise_error_corr=safe_finite_float(mean_pair_corr),
        total_infer_s=float(sum(m.infer_s for m in members)),
        total_ckpt_mb=float(sum(m.ckpt_mb for m in members)),
        created_at=datetime.now(UTC),
        spec_sha256="0" * 64,
    )
    spec = draft.model_copy(update={"spec_sha256": draft.compute_spec_sha256()})

    if persist:
        save_ensemble_spec(spec, output_paths, update_latest=update_latest)
    return spec


# ------------------------------------------------------------------
# Public API: build_diversity_ensemble & build_multi_lab_diversity_ensemble
# ------------------------------------------------------------------


def build_diversity_ensemble(
    paths: LabPaths,
    *,
    method: Literal["caruana", "simplex", "equal"] = "caruana",
    max_members: int = 5,
    eval_ids: Sequence[int] | None = None,
    include_baseline: bool = False,
    include_limit_violators: bool = False,
    n_cv_folds: int = 5,
    ensemble_id: str | None = None,
    seed: int = 42,
    persist: bool = True,
    update_latest: bool = True,
) -> EnsembleSpec:
    """Build a Zone 1 host-only diversity ensemble via out-of-fold K-fold CV blending."""
    if method not in {"caruana", "simplex", "equal"}:
        raise ValueError(f"Unsupported ensemble method {method!r}; expected caruana|simplex|equal")
    if isinstance(max_members, bool) or max_members < 1:
        raise ValueError(f"max_members must be >= 1, got {max_members!r}")
    if isinstance(n_cv_folds, bool) or n_cv_folds < 2:
        raise ValueError(f"n_cv_folds must be >= 2, got {n_cv_folds!r}")

    eff_ensemble_id = (
        _validate_ensemble_id(ensemble_id)
        if ensemble_id is not None
        else f"ens-{method}-{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:6]}"
    )

    with open_regular_nofollow(paths.policy_path) as handle:
        policy = CampaignPolicy.model_validate_json(handle.read().decode("utf-8"))
    if os.path.islink(paths.policy_sha256_path):
        raise SymlinkViolationError(f"Symlink disallowed at {paths.policy_sha256_path}")
    if not paths.policy_sha256_path.is_file():
        raise EnsembleError(f"Missing Zone 1 policy.sha256 at {paths.policy_sha256_path}")
    with open_regular_nofollow(paths.policy_sha256_path) as sha_handle:
        expected_policy_sha = sha_handle.read().decode("utf-8").strip().split()[0]
    actual_policy_sha = policy.canonical_sha256()
    if actual_policy_sha != expected_policy_sha:
        raise EnsembleError(
            f"Policy SHA-256 verification failed for {paths.policy_path}: "
            f"{actual_policy_sha} != {expected_policy_sha}"
        )

    db = LabDB(paths.db_path)
    try:
        all_evals = db.list_evals()
        prepared = _load_prepared_splits_for_lab(paths, db)
    finally:
        db.close()

    task = get_task(policy.task_name)
    primary_metric = policy.primary_metric
    if task.metric_directions:
        higher_is_better = resolve_metric_direction(primary_metric, task.metric_directions)
    else:
        matching = [ev for ev in all_evals if ev.primary_metric == primary_metric]
        higher_is_better = matching[0].higher_is_better if matching else True

    candidates, sigs_cache = _resolve_eligible_candidates(
        paths,
        all_evals,
        primary_metric=primary_metric,
        higher_is_better=higher_is_better,
        preferred_ext=prepared.prediction_file_ext,
        eval_ids=eval_ids,
        include_baseline=include_baseline,
        include_limit_violators=include_limit_violators,
        max_members=max_members,
        verify_manifests=True,
    )

    return _fit_and_build_ensemble(
        output_paths=paths,
        output_lab_id=policy.lab_id,
        policy=policy,
        prepared=prepared,
        task=task,
        primary_metric=primary_metric,
        higher_is_better=higher_is_better,
        candidates=candidates,
        sigs_cache=sigs_cache,
        method=method,
        max_members=max_members,
        n_cv_folds=n_cv_folds,
        ensemble_id=eff_ensemble_id,
        seed=seed,
        min_gain=None,
        source_lab_ids=(),
        record_source_labs=False,
        persist=persist,
        update_latest=update_latest,
    )


@dataclass(frozen=True)
class _VerifiedIsland:
    paths: LabPaths
    policy: CampaignPolicy
    prepared: PreparedSplitFiles
    evals: list[EvalReceipt]
    higher_is_better: bool
    val_labels_sha256: str


def build_multi_lab_diversity_ensemble(
    lab_paths_list: Sequence[LabPaths],
    output_lab_paths: LabPaths | None = None,
    *,
    method: Literal["caruana", "simplex", "equal"] = "caruana",
    max_members: int = 5,
    include_baseline: bool = False,
    include_limit_violators: bool = False,
    n_cv_folds: int = 5,
    ensemble_id: str | None = None,
    seed: int = 42,
    min_gain: float = 0.0,
    persist: bool = True,
    update_latest: bool = True,
) -> EnsembleSpec:
    """Build a signed Zone 1 multi-island diversity ensemble spanning multiple verified labs."""
    if not lab_paths_list:
        raise ValueError("lab_paths_list must contain at least one LabPaths")
    if method not in {"caruana", "simplex", "equal"}:
        raise ValueError(f"Unsupported ensemble method {method!r}; expected caruana|simplex|equal")
    if isinstance(max_members, bool) or max_members < 1:
        raise ValueError(f"max_members must be >= 1, got {max_members!r}")
    if isinstance(n_cv_folds, bool) or n_cv_folds < 2:
        raise ValueError(f"n_cv_folds must be >= 2, got {n_cv_folds!r}")
    if (
        isinstance(min_gain, bool)
        or not isinstance(min_gain, (int, float))
        or not math.isfinite(float(min_gain))
        or float(min_gain) < 0.0
    ):
        raise ValueError(f"min_gain must be a finite number >= 0.0, got {min_gain!r}")

    eff_ensemble_id = (
        _validate_ensemble_id(ensemble_id)
        if ensemble_id is not None
        else f"multi-ens-{method}-{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}-"
        f"{uuid.uuid4().hex[:6]}"
    )

    islands: list[_VerifiedIsland] = []
    seen_lab_ids: set[str] = set()

    for island_paths in lab_paths_list:
        try:
            for check_p in (
                island_paths.lab_home,
                island_paths.policy_path,
                island_paths.policy_sha256_path,
                island_paths.db_path,
                island_paths.sealed_dir,
                island_paths.archive_dir,
            ):
                if os.path.islink(check_p):
                    raise SymlinkViolationError(
                        f"Symlink disallowed in island lab path: {check_p}"
                    )

            policy, integrity = verify_lab_integrity(island_paths)
            if policy is None or not integrity.get("policy_ok"):
                raise EnsembleError(
                    f"Island lab integrity check failed (policy) for {island_paths.lab_home}: "
                    f"{integrity.get('policy_error')}"
                )
            if not integrity.get("ledger_ok"):
                raise EnsembleError(
                    f"Island lab integrity check failed (ledger) for {policy.lab_id!r}: "
                    f"{integrity.get('ledger_error')}"
                )
            if integrity.get("sanitized_ledger_ok") is False:
                raise EnsembleError(
                    f"Island lab integrity check failed (sanitized ledger) for {policy.lab_id!r}: "
                    f"{integrity.get('sanitized_ledger_error')}"
                )
            if policy.lab_id in seen_lab_ids:
                raise EnsembleError(
                    f"Duplicate island lab_id {policy.lab_id!r} in lab_paths_list"
                )
            seen_lab_ids.add(policy.lab_id)

            if islands:
                ref_pol = islands[0].policy
                if policy.task_name != ref_pol.task_name:
                    raise EnsembleError(
                        f"Island task_name mismatch: {ref_pol.lab_id!r} has "
                        f"{ref_pol.task_name!r}, {policy.lab_id!r} has {policy.task_name!r}"
                    )
                if policy.primary_metric != ref_pol.primary_metric:
                    raise EnsembleError(
                        f"Island primary_metric mismatch: {ref_pol.lab_id!r} has "
                        f"{ref_pol.primary_metric!r}, {policy.lab_id!r} has "
                        f"{policy.primary_metric!r}"
                    )
                if policy.higher_is_better != ref_pol.higher_is_better:
                    raise EnsembleError(
                        f"Island higher_is_better mismatch between {ref_pol.lab_id!r} and "
                        f"{policy.lab_id!r}"
                    )

            db = LabDB(island_paths.db_path)
            try:
                all_evals = db.list_evals()
                prepared = _load_prepared_splits_for_lab(island_paths, db)
            finally:
                db.close()

            task = get_task(policy.task_name)
            if task.metric_directions:
                eff_hib = resolve_metric_direction(
                    policy.primary_metric, task.metric_directions
                )
            else:
                matching = [ev for ev in all_evals if ev.primary_metric == policy.primary_metric]
                eff_hib = (
                    matching[0].higher_is_better if matching else bool(policy.higher_is_better)
                )

            val_labels_sha = _sha256_regular_file_nofollow(prepared.val_labels_path)
            islands.append(
                _VerifiedIsland(
                    paths=island_paths,
                    policy=policy,
                    prepared=prepared,
                    evals=all_evals,
                    higher_is_better=eff_hib,
                    val_labels_sha256=val_labels_sha,
                )
            )
        except EnsembleError:
            raise
        except (
            SymlinkViolationError,
            PathContainmentError,
            FileNotFoundError,
            OSError,
            KeyError,
            ValueError,
        ) as exc:
            raise EnsembleError(
                f"Island lab verification failed for {island_paths.lab_home}: {exc}"
            ) from exc

    ref = islands[0]
    ref_task = get_task(ref.policy.task_name)
    for other in islands[1:]:
        if other.policy.task_name != ref.policy.task_name:
            raise EnsembleError(
                f"Island task_name mismatch: {ref.policy.lab_id!r} has "
                f"{ref.policy.task_name!r}, {other.policy.lab_id!r} has "
                f"{other.policy.task_name!r}"
            )
        if other.policy.primary_metric != ref.policy.primary_metric:
            raise EnsembleError(
                f"Island primary_metric mismatch: {ref.policy.lab_id!r} has "
                f"{ref.policy.primary_metric!r}, {other.policy.lab_id!r} has "
                f"{other.policy.primary_metric!r}"
            )
        if (
            other.higher_is_better != ref.higher_is_better
            or other.policy.higher_is_better != ref.policy.higher_is_better
        ):
            raise EnsembleError(
                f"Island higher_is_better mismatch between {ref.policy.lab_id!r} and "
                f"{other.policy.lab_id!r}"
            )
        if (
            other.prepared.target_kind != ref.prepared.target_kind
            or other.prepared.id_column != ref.prepared.id_column
            or list(other.prepared.target_columns) != list(ref.prepared.target_columns)
        ):
            raise EnsembleError(
                f"Island target schema mismatch between {ref.policy.lab_id!r} and "
                f"{other.policy.lab_id!r}"
            )
        if other.val_labels_sha256 != ref.val_labels_sha256:
            raise EnsembleError(
                f"Island val_labels SHA-256 mismatch: {ref.policy.lab_id!r} "
                f"({ref.val_labels_sha256}) != {other.policy.lab_id!r} "
                f"({other.val_labels_sha256})"
            )

    all_eligible: list[_CandidateEval] = []
    for island in islands:
        try:
            island_cands, _ = _resolve_eligible_candidates(
                island.paths,
                island.evals,
                primary_metric=ref.policy.primary_metric,
                higher_is_better=ref.higher_is_better,
                preferred_ext=island.prepared.prediction_file_ext,
                eval_ids=None,
                include_baseline=include_baseline,
                include_limit_violators=include_limit_violators,
                max_members=max_members,
                source_lab_id=island.policy.lab_id,
                verify_manifests=True,
            )
        except EnsembleError as exc:
            if "No eligible archived evaluations found" in str(exc):
                continue
            raise
        except (SymlinkViolationError, PathContainmentError, FileNotFoundError, OSError) as exc:
            raise EnsembleError(
                f"Archived candidate verification failed for island {island.policy.lab_id!r}: "
                f"{exc}"
            ) from exc
        all_eligible.extend(island_cands)

    if not all_eligible:
        raise EnsembleError(
            f"No eligible archived evaluations found across islands "
            f"{[isl.policy.lab_id for isl in islands]!r} for "
            f"primary_metric={ref.policy.primary_metric!r}"
        )

    candidates, sigs_cache = _select_diverse_candidate_pool(
        all_eligible,
        higher_is_better=ref.higher_is_better,
        max_members=max_members,
    )

    if output_lab_paths is None:
        out_paths = ref.paths
        out_lab_id = ref.policy.lab_id
    else:
        out_paths = output_lab_paths
        try:
            if os.path.islink(out_paths.lab_home) or os.path.islink(out_paths.ensembles_dir):
                raise SymlinkViolationError(
                    f"Symlink disallowed on output_lab_paths: {out_paths.lab_home}"
                )
            resolved_out = out_paths.lab_home.expanduser().resolve()
            matched_id = next(
                (
                    isl.policy.lab_id
                    for isl in islands
                    if isl.paths.lab_home.expanduser().resolve() == resolved_out
                ),
                None,
            )
            if matched_id is not None:
                out_lab_id = matched_id
            elif os.path.islink(out_paths.policy_path):
                raise SymlinkViolationError(
                    f"Symlink disallowed at output policy: {out_paths.policy_path}"
                )
            elif out_paths.policy_path.is_file():
                with open_regular_nofollow(out_paths.policy_path) as ph:
                    out_lab_id = CampaignPolicy.model_validate_json(
                        ph.read().decode("utf-8")
                    ).lab_id
            else:
                out_lab_id = out_paths.lab_home.name or ref.policy.lab_id
        except EnsembleError:
            raise
        except (SymlinkViolationError, PathContainmentError, OSError) as exc:
            raise EnsembleError(
                f"Invalid output_lab_paths {out_paths.lab_home}: {exc}"
            ) from exc

    source_lab_ids = [isl.policy.lab_id for isl in islands]
    try:
        return _fit_and_build_ensemble(
            output_paths=out_paths,
            output_lab_id=out_lab_id,
            policy=ref.policy,
            prepared=ref.prepared,
            task=ref_task,
            primary_metric=ref.policy.primary_metric,
            higher_is_better=ref.higher_is_better,
            candidates=candidates,
            sigs_cache=sigs_cache,
            method=method,
            max_members=max_members,
            n_cv_folds=n_cv_folds,
            ensemble_id=eff_ensemble_id,
            seed=seed,
            min_gain=float(min_gain),
            source_lab_ids=source_lab_ids,
            record_source_labs=True,
            persist=persist,
            update_latest=update_latest,
        )
    except EnsembleError:
        raise
    except (SymlinkViolationError, PathContainmentError, FileNotFoundError, OSError) as exc:
        raise EnsembleError(f"Multi-lab ensemble failed: {exc}") from exc


__all__ = [
    "EnsembleError",
    "EnsembleMemberSpec",
    "EnsembleSpec",
    "build_diversity_ensemble",
    "build_multi_lab_diversity_ensemble",
    "compute_ensemble_spec_sha256",
    "compute_weighted_predictions",
    "load_ensemble_spec",
    "save_ensemble_spec",
]
