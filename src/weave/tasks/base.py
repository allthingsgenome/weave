"""Pluggable task specification protocol, typed split/eval schemas, and direction helpers."""

from __future__ import annotations

import ast
import errno
import math
import os
import stat
import tempfile
import zipfile
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from typing import Any, BinaryIO, Literal, Protocol, runtime_checkable

import numpy as np
import numpy.lib.format as np_format
from pydantic import BaseModel, ConfigDict, Field

from weave.paths import PathContainmentError, SymlinkViolationError, assert_no_symlinks
from weave.types import TargetKind


def sanitize_json_numbers(value: Any) -> Any:
    """Recursively normalize numpy scalars and convert non-finite floats to `None`."""
    if value is None or isinstance(value, (str, bool)):
        return value
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        fval = float(value)
        return fval if math.isfinite(fval) else None
    if isinstance(value, Mapping):
        return {str(k): sanitize_json_numbers(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [sanitize_json_numbers(item) for item in value]
    if isinstance(value, np.ndarray):
        return [sanitize_json_numbers(item) for item in value.tolist()]
    return value


def resolve_metric_direction(
    metric_name: str,
    metric_directions: Mapping[str, bool],
) -> bool:
    """Resolve explicit `higher_is_better` boolean for a metric name, failing closed if unknown."""
    key = metric_name.strip()
    if not key:
        raise KeyError("Metric name cannot be empty")
    if key in metric_directions:
        return bool(metric_directions[key])

    # Support qualified prefixes (e.g. `targets.t1.fragment_all.rmse` or `ood.heldout_test...`)
    matched_suffix: str | None = None
    for registered in metric_directions:
        if key.endswith(f".{registered}") and (
            matched_suffix is None or len(registered) > len(matched_suffix)
        ):
            matched_suffix = registered
    if matched_suffix is not None:
        return bool(metric_directions[matched_suffix])

    known = ", ".join(sorted(metric_directions)) or "<none>"
    raise KeyError(f"Unknown metric {metric_name!r}; registered metrics: {known}")


class DatasetBundle(BaseModel):
    """Input dataset paths and task-specific configuration passed to `prepare_dataset`."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    train_path: Path
    val_path: Path
    test_path: Path | None = None
    ood_paths: dict[str, Path] = Field(default_factory=dict)
    rc_subset_path: Path | None = None
    task_config: dict[str, Any] = Field(default_factory=dict)


class PreparedSplitFiles(BaseModel):
    """Zone 1/Zone 2 prepared dataset files, schema metadata, and SHA-256 manifest."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    task_name: str = Field(min_length=1)
    target_kind: TargetKind
    id_column: str = Field(default="row_id", min_length=1)
    target_columns: list[str] = Field(min_length=1)
    feature_columns: list[str] = Field(default_factory=list)
    train_path: Path
    val_inputs_path: Path
    val_labels_path: Path
    val_permutation_path: Path | None = None
    val_inputs_mount_dir: Path | None = None
    rc_val_inputs_mount_dir: Path | None = None
    example_submission_path: Path
    rc_val_inputs_path: Path | None = None
    ood_inputs_paths: dict[str, Path] = Field(default_factory=dict)
    ood_labels_paths: dict[str, Path] = Field(default_factory=dict)
    ood_inputs_mount_dirs: dict[str, Path] = Field(default_factory=dict)
    prediction_file_ext: str = Field(default=".parquet", min_length=1)
    n_train: int = Field(ge=0)
    n_val: int = Field(ge=0)
    sha256_manifest: dict[str, str] = Field(default_factory=dict)
    dataset_sha256: str = Field(min_length=64, max_length=64)
    metadata: dict[str, Any] = Field(default_factory=dict)


class SplitAuditReport(BaseModel):
    """Fail-closed split-leakage and homology audit summary."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    ok: bool
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    checks: dict[str, Any] = Field(default_factory=dict)
    homology_threshold: float = Field(gt=0.0, le=1.0)
    kmer_size: int | None = None


class SplitCleanReport(BaseModel):
    """Audited summary produced by host-side split cleaning (`weave clean-splits`)."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    n_train_before: int = Field(ge=0)
    n_train_after: int = Field(ge=0)
    n_val: int = Field(ge=0)
    dropped_total: int = Field(ge=0)
    dropped_exact: int = Field(default=0, ge=0)
    dropped_rc: int = Field(default=0, ge=0)
    dropped_group: int = Field(default=0, ge=0)
    dropped_chrom: int = Field(default=0, ge=0)
    dropped_homology: int = Field(default=0, ge=0)
    kmer_size: int | None = None
    homology_threshold: float = Field(gt=0.0, le=1.0)
    strand_aware: bool = False
    elapsed_s: float = Field(default=0.0, ge=0.0)
    output_path: str = Field(min_length=1)
    output_sha256: str = Field(min_length=64, max_length=64)


class EvalReport(BaseModel):
    """Structured task evaluation report produced by `TaskSpec.evaluate`."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    primary_metric: str = Field(min_length=1)
    higher_is_better: bool
    primary_score: float | None = None
    secondary_metrics: dict[str, Any] = Field(default_factory=dict)
    bootstrap_ci: dict[str, Any] | None = None
    sbs_score: float | None = None
    calibration: dict[str, Any] = Field(default_factory=dict)
    audit_flags: list[str] = Field(default_factory=list)
    n_eval: int = Field(default=0, ge=0)
    metadata: dict[str, Any] = Field(default_factory=dict)


@runtime_checkable
class TaskSpec(Protocol):
    """Two-half pluggable domain specification for Weave host grading and agent guidance.

    In addition to the required protocol attributes and methods below, tasks may
    implement optional hooks resolved dynamically via ``getattr`` so existing
    ``TaskSpec`` implementations remain valid ``isinstance(obj, TaskSpec)`` instances:

    - ``resolve_default_primary_metric(self, task_config: Mapping[str, Any] | None = None) -> str``
    - ``validate_and_unpermute_predictions(self, prepared: PreparedSplitFiles,
      raw_preds_path: Path, unpermuted_out_path: Path, *, is_rc: bool = False,
      task_config: Mapping[str, Any] | None = None) -> Path``
    - ``prepare_ood_suite(self, suite_name: str, suite_path: Path,
      prepared: PreparedSplitFiles, scratch_root: Path, *, seed: int = 42,
      task_config: Mapping[str, Any] | None = None) -> tuple[Path, Path, Path | None]``
    - ``build_error_signature(self, prepared: PreparedSplitFiles,
      predictions_path: Path, signature_out_path: Path, *,
      primary_metric: str | None = None,
      task_config: Mapping[str, Any] | None = None) -> dict[str, Any]``
    - ``compute_pair_blend_gain(self, prepared: PreparedSplitFiles,
      preds_a_path: Path, preds_b_path: Path, *,
      primary_metric: str | None = None, sig_a_path: Path | None = None,
      sig_b_path: Path | None = None,
      task_config: Mapping[str, Any] | None = None) -> dict[str, Any] | None``
    """

    name: str
    target_kind: TargetKind
    brief_path: Path
    default_primary_metric: str
    metric_directions: Mapping[str, bool]

    def prepare_dataset(
        self,
        bundle: DatasetBundle,
        *,
        public_dir: Path,
        sealed_dir: Path,
        seed: int = 42,
    ) -> PreparedSplitFiles:
        """Ingest, validate, label-strip, permute, and checksum dataset splits."""

    def audit_splits(
        self,
        prepared: PreparedSplitFiles,
        *,
        task_config: Mapping[str, Any] | None = None,
        homology_threshold: float = 0.5,
    ) -> SplitAuditReport:
        """Run fail-closed leakage, duplicate, and sequence homology checks."""

    def compute_trivial_floor(
        self,
        prepared: PreparedSplitFiles,
        *,
        primary_metric: str | None = None,
        task_config: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Evaluate a no-parameter constant predictor as the SBS trivial anchor."""

    def evaluate(
        self,
        prepared: PreparedSplitFiles,
        predictions_path: Path,
        *,
        primary_metric: str | None = None,
        baseline_predictions_path: Path | None = None,
        rc_predictions_path: Path | None = None,
        trivial_score: float | None = None,
        reference_score: float | None = None,
        n_resamples: int = 5000,
        seed: int = 42,
        task_config: Mapping[str, Any] | None = None,
    ) -> EvalReport:
        """Grade predictions on Zone 1 sealed labels with clustered paired bootstrap."""

    def evaluate_ood(
        self,
        prepared: PreparedSplitFiles,
        ood_predictions: Mapping[str, Path],
        *,
        task_config: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Evaluate sealed out-of-distribution test suites."""

    def scaffold_templates(
        self,
        dest_dir: Path,
        *,
        overwrite: bool = False,
    ) -> list[Path]:
        """Write starter `train.py` and `predict.py` templates into a workspace."""


def resolve_task_default_primary_metric(
    task: TaskSpec,
    task_config: Mapping[str, Any] | None = None,
) -> str:
    """Resolve a task's default primary metric, delegating to optional hook if callable."""
    hook = getattr(task, "resolve_default_primary_metric", None)
    if callable(hook):
        return str(hook(task_config))
    return str(task.default_primary_metric)


STREAMING_CHUNK_SIZE: int = 200_000
SIGNATURE_MAX_SAMPLE: int = 65_536
SIGNATURE_NUM_BINS: int = 4096
_NPY_MAGIC = b"\x93NUMPY"
_MAX_NPY_HEADER_SIZE: int = 10_000
_SIGNATURE_REQUIRED_KEYS: tuple[str, ...] = (
    "residual_sample",
    "binned_residuals",
    "binned_counts",
    "residual_mean",
    "residual_std",
    "n_active",
    "signature_kind",
)


def open_regular_nofollow(path: Path) -> BinaryIO:
    """Open `path` read-only with `O_NOFOLLOW`, rejecting symlinks and non-regular files."""
    assert_no_symlinks(path)
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise SymlinkViolationError(f"Symlink disallowed on open: {path}") from exc
        raise
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise PathContainmentError(f"Non-regular file disallowed: {path}")
        return os.fdopen(fd, "rb")
    except Exception:
        os.close(fd)
        raise


def _read_exact(stream: BinaryIO, n_bytes: int) -> bytes:
    if n_bytes <= 0:
        return b""
    chunks: list[bytes] = []
    remaining = n_bytes
    while remaining > 0:
        part = stream.read(remaining)
        if not part:
            break
        chunks.append(part)
        remaining -= len(part)
    data = b"".join(chunks) if len(chunks) > 1 else (chunks[0] if chunks else b"")
    if len(data) != n_bytes:
        raise ValueError(f"Unexpected EOF reading array stream: got {len(data)}/{n_bytes} bytes")
    return data


def read_npy_header(stream: BinaryIO) -> tuple[tuple[int, ...], bool, np.dtype[Any]]:
    """Read NPY header without loading array data, failing closed on object dtypes."""
    version = np_format.read_magic(stream)
    if version == (1, 0):
        shape, fortran_order, dtype = np_format.read_array_header_1_0(stream)
    elif version == (2, 0):
        shape, fortran_order, dtype = np_format.read_array_header_2_0(stream)
    elif version == (3, 0):
        raw_len = _read_exact(stream, 4)
        header_len = int.from_bytes(raw_len, byteorder="little", signed=False)
        if header_len > _MAX_NPY_HEADER_SIZE:
            raise ValueError(
                f"NPY 3.0 header size ({header_len} bytes) exceeds maximum allowed "
                f"({_MAX_NPY_HEADER_SIZE} bytes)"
            )
        header_bytes = _read_exact(stream, header_len)
        header_dict = ast.literal_eval(header_bytes.decode("utf-8"))
        if not isinstance(header_dict, dict):
            raise ValueError("Invalid NPY 3.0 header payload")
        raw_shape = header_dict.get("shape")
        if not isinstance(raw_shape, tuple):
            raise ValueError("Invalid NPY 3.0 header shape")
        shape = tuple(int(x) for x in raw_shape)
        fortran_order = bool(header_dict["fortran_order"])
        dtype = np.dtype(header_dict["descr"])
    else:
        raise ValueError(f"Unsupported NPY format version: {version}")

    if dtype.hasobject:
        raise ValueError("Object arrays cannot be loaded when allow_pickle=False")
    return tuple(int(x) for x in shape), bool(fortran_order), np.dtype(dtype)


def _resolve_npz_member(zf: zipfile.ZipFile, key: str | None) -> str:
    names = zf.namelist()
    if key is None:
        if len(names) == 1:
            return names[0]
        if "preds.npy" in names:
            return "preds.npy"
        raise ValueError(f"Cannot infer array key in multi-member .npz: {names}")
    cand = key if key.endswith(".npy") else f"{key}.npy"
    if cand in names:
        return cand
    if key in names:
        return key
    raise KeyError(f"Missing array key {key!r} in archive (found: {names})")


def inspect_array_metadata(
    path: Path,
    *,
    key: str | None = None,
) -> tuple[tuple[int, ...], bool, np.dtype[Any], bool]:
    """Return `(shape, fortran_order, dtype, is_npy)` without reading array data."""
    with open_regular_nofollow(path) as handle:
        magic = handle.read(len(_NPY_MAGIC))
        handle.seek(0)
        if magic == _NPY_MAGIC:
            shape, fortran_order, dtype = read_npy_header(handle)
            return shape, fortran_order, dtype, True
        with zipfile.ZipFile(handle, "r") as zf:
            member = _resolve_npz_member(zf, key)
            with zf.open(member, "r") as mstream:
                shape, fortran_order, dtype = read_npy_header(mstream)  # type: ignore[arg-type]
                return shape, fortran_order, dtype, False


def iter_array_file_chunks(
    path: Path,
    *,
    key: str | None = None,
    chunk_size: int = STREAMING_CHUNK_SIZE,
) -> Iterator[np.ndarray]:
    """Stream 1D C-order chunks from `.npy` (`mmap_mode='r'`) or `.npz` (`allow_pickle=False`)."""
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")
    shape, fortran_order, _dtype, is_npy = inspect_array_metadata(path, key=key)
    total = int(math.prod(shape)) if shape else 1
    if total == 0:
        return

    if is_npy:
        arr = np.load(path, mmap_mode="r", allow_pickle=False)
        flat = arr.ravel()
        for start in range(0, total, chunk_size):
            end = min(start + chunk_size, total)
            yield np.asarray(flat[start:end])
        return

    if fortran_order:
        with open_regular_nofollow(path) as handle, np.load(handle, allow_pickle=False) as zf:
            mem_name = key if (key is not None and key in zf.files) else (
                key[:-4] if (key is not None and key.endswith(".npy")) else zf.files[0]
            )
            arr = np.asarray(zf[mem_name])
        flat = arr.ravel(order="C")
        for start in range(0, total, chunk_size):
            end = min(start + chunk_size, total)
            yield flat[start:end]
        return

    with open_regular_nofollow(path) as handle, zipfile.ZipFile(handle, "r") as zf:
        member = _resolve_npz_member(zf, key)
        with zf.open(member, "r") as mstream:
            _shape, _f_order, m_dtype = read_npy_header(mstream)  # type: ignore[arg-type]
            itemsize = int(m_dtype.itemsize)
            for start in range(0, total, chunk_size):
                n_elems = min(chunk_size, total - start)
                raw = _read_exact(mstream, n_elems * itemsize)  # type: ignore[arg-type]
                yield np.frombuffer(raw, dtype=m_dtype, count=n_elems)


def _accumulate_residual_chunks(
    chunk_iter: Iterator[tuple[np.ndarray, np.ndarray, np.ndarray | None]],
    *,
    n_active_expected: int,
    max_sample: int,
    num_bins: int,
    abort_on_mask_or_nonfinite: bool,
    mode: Literal["residual", "prediction"] = "residual",
) -> dict[str, Any] | None:
    if n_active_expected == 0:
        empty_res: dict[str, Any] = {
            "residual_sample": np.empty(0, dtype=np.float32),
            "binned_residuals": np.empty(0, dtype=np.float64),
            "binned_counts": np.empty(0, dtype=np.int64),
            "residual_mean": 0.0,
            "residual_std": 0.0,
            "n_active": 0,
            "signature_kind": "exact",
            "signature_mode": mode,
        }
        if mode == "prediction":
            empty_res["prediction_sample"] = np.empty(0, dtype=np.float32)
        return empty_res

    m_sample = min(n_active_expected, max_sample)
    b_bins = min(n_active_expected, num_bins)
    sample_indices = (
        np.linspace(0, n_active_expected - 1, m_sample, dtype=np.int64)
        if m_sample > 0
        else np.empty(0, dtype=np.int64)
    )
    residual_sample = np.empty(m_sample, dtype=np.float32)
    prediction_sample = np.empty(m_sample, dtype=np.float32) if mode == "prediction" else None
    bin_sums = np.zeros(b_bins, dtype=np.float64)
    binned_counts = np.zeros(b_bins, dtype=np.int64)

    count_total = 0
    mean_total = 0.0
    m2_total = 0.0
    sample_cursor = 0

    for yt_c, yp_c, mask_c in chunk_iter:
        yt_1d = np.asarray(yt_c).ravel()
        yp_1d = np.asarray(yp_c).ravel()
        if yt_1d.shape != yp_1d.shape:
            raise ValueError(f"Chunk shape mismatch: y_true {yt_1d.shape} vs y_pred {yp_1d.shape}")
        if yt_1d.size == 0:
            continue

        if abort_on_mask_or_nonfinite:
            if mask_c is not None:
                return None
            if not (bool(np.all(np.isfinite(yt_1d))) and bool(np.all(np.isfinite(yp_1d)))):
                return None
            p_c = np.asarray(yp_1d, dtype=np.float64)
            t_c = np.asarray(yt_1d, dtype=np.float64)
        else:
            valid = np.isfinite(yt_1d) & np.isfinite(yp_1d)
            if mask_c is not None:
                m_1d = np.asarray(mask_c, dtype=bool).ravel()
                if m_1d.shape != yt_1d.shape:
                    raise ValueError(
                        f"Chunk mask shape mismatch: mask {m_1d.shape} vs y_true {yt_1d.shape}"
                    )
                valid &= m_1d
            if not bool(np.any(valid)):
                continue
            if bool(np.all(valid)):
                p_c = np.asarray(yp_1d, dtype=np.float64)
                t_c = np.asarray(yt_1d, dtype=np.float64)
            else:
                p_c = np.asarray(yp_1d[valid], dtype=np.float64)
                t_c = np.asarray(yt_1d[valid], dtype=np.float64)

        e_c = p_c - np.clip(t_c, 0.0, 1.0) if mode == "prediction" else p_c - t_c

        n_c = int(e_c.size)
        # Parallel Chan variance update
        mean_c = float(np.mean(e_c))
        diff_c = e_c - mean_c
        m2_c = float(np.dot(diff_c, diff_c))
        del diff_c
        if count_total == 0:
            mean_total = mean_c
            m2_total = m2_c
        else:
            new_count = count_total + n_c
            delta = mean_c - mean_total
            mean_total = mean_total + delta * (n_c / new_count)
            m2_total = m2_total + m2_c + delta * delta * (count_total * n_c / new_count)

        # Deterministic sample extraction
        if sample_cursor < m_sample:
            end_cursor = sample_cursor + int(
                np.searchsorted(sample_indices[sample_cursor:], count_total + n_c, side="left")
            )
            if end_cursor > sample_cursor:
                local_idx = sample_indices[sample_cursor:end_cursor] - count_total
                residual_sample[sample_cursor:end_cursor] = e_c[local_idx].astype(np.float32)
                if prediction_sample is not None:
                    prediction_sample[sample_cursor:end_cursor] = p_c[local_idx].astype(np.float32)
                sample_cursor = end_cursor

        # Contiguous equal-count bins (in-place int64 arithmetic to avoid chunk temporaries)
        b_idx = np.arange(count_total, count_total + n_c, dtype=np.int64)
        b_idx *= b_bins
        b_idx //= n_active_expected
        bin_sums += np.bincount(b_idx, weights=e_c, minlength=b_bins)
        binned_counts += np.bincount(b_idx, minlength=b_bins)
        del b_idx, p_c, t_c, e_c, yt_1d, yp_1d, yt_c, yp_c, mask_c

        count_total += n_c

    if count_total != n_active_expected:
        raise ValueError(
            f"Streamed active count ({count_total}) != expected ({n_active_expected})"
        )

    binned_residuals = np.divide(
        bin_sums,
        binned_counts,
        out=np.zeros(b_bins, dtype=np.float64),
        where=binned_counts > 0,
    )
    residual_std = math.sqrt(max(0.0, m2_total / float(n_active_expected)))
    sig_kind = "exact" if n_active_expected <= max_sample else "streaming_binned_sample"

    sig_out: dict[str, Any] = {
        "residual_sample": residual_sample,
        "binned_residuals": binned_residuals,
        "binned_counts": binned_counts,
        "residual_mean": float(mean_total),
        "residual_std": float(residual_std),
        "n_active": int(n_active_expected),
        "signature_kind": sig_kind,
        "signature_mode": mode,
    }
    if prediction_sample is not None:
        sig_out["prediction_sample"] = prediction_sample
    return sig_out


def compute_streaming_error_signature(
    chunk_iter_factory: Callable[[], Iterator[tuple[np.ndarray, np.ndarray, np.ndarray | None]]],
    *,
    known_total_elems: int | None = None,
    has_mask: bool = False,
    max_sample: int = SIGNATURE_MAX_SAMPLE,
    num_bins: int = SIGNATURE_NUM_BINS,
    mode: Literal["residual", "prediction"] = "residual",
) -> dict[str, Any]:
    """Compute bounded-memory streaming error-residual or prediction signature."""
    if max_sample < 1:
        raise ValueError(f"max_sample must be >= 1, got {max_sample}")
    if num_bins < 1:
        raise ValueError(f"num_bins must be >= 1, got {num_bins}")
    if mode not in {"residual", "prediction"}:
        raise ValueError(f"Unsupported error signature mode: {mode!r}")

    if known_total_elems is not None and not has_mask:
        single_pass = _accumulate_residual_chunks(
            chunk_iter_factory(),
            n_active_expected=int(known_total_elems),
            max_sample=max_sample,
            num_bins=num_bins,
            abort_on_mask_or_nonfinite=True,
            mode=mode,
        )
        if single_pass is not None:
            return single_pass

    n_active = 0
    for yt_c, yp_c, mask_c in chunk_iter_factory():
        yt_1d = np.asarray(yt_c).ravel()
        yp_1d = np.asarray(yp_c).ravel()
        if yt_1d.shape != yp_1d.shape:
            raise ValueError(f"Chunk shape mismatch: y_true {yt_1d.shape} vs y_pred {yp_1d.shape}")
        if yt_1d.size == 0:
            continue
        valid = np.isfinite(yt_1d) & np.isfinite(yp_1d)
        if mask_c is not None:
            m_1d = np.asarray(mask_c, dtype=bool).ravel()
            if m_1d.shape != yt_1d.shape:
                raise ValueError(
                    f"Chunk mask shape mismatch: mask {m_1d.shape} vs y_true {yt_1d.shape}"
                )
            valid &= m_1d
        n_active += int(np.count_nonzero(valid))
        del valid, yt_1d, yp_1d, yt_c, yp_c, mask_c

    res = _accumulate_residual_chunks(
        chunk_iter_factory(),
        n_active_expected=n_active,
        max_sample=max_sample,
        num_bins=num_bins,
        abort_on_mask_or_nonfinite=False,
        mode=mode,
    )
    assert res is not None
    return res


def validate_error_signature_dict(raw: Mapping[str, Any]) -> dict[str, Any]:
    """Validate and normalize an error-signature mapping."""
    missing = [k for k in _SIGNATURE_REQUIRED_KEYS if k not in raw]
    if missing:
        raise ValueError(f"Error signature missing required field(s): {missing}")

    sample = np.asarray(raw["residual_sample"], dtype=np.float32).ravel()
    binned = np.asarray(raw["binned_residuals"], dtype=np.float64).ravel()
    counts = np.asarray(raw["binned_counts"], dtype=np.int64).ravel()
    if binned.shape != counts.shape:
        raise ValueError(
            f"binned_residuals shape {binned.shape} != binned_counts shape {counts.shape}"
        )
    if bool(np.any(counts < 0)):
        raise ValueError("binned_counts cannot contain negative entries")
    if sample.size > 0 and not bool(np.all(np.isfinite(sample))):
        raise ValueError("residual_sample contains non-finite values")
    if binned.size > 0 and not bool(np.all(np.isfinite(binned))):
        raise ValueError("binned_residuals contains non-finite values")

    r_mean = float(np.asarray(raw["residual_mean"], dtype=np.float64).item())
    r_std = float(np.asarray(raw["residual_std"], dtype=np.float64).item())
    if not (math.isfinite(r_mean) and math.isfinite(r_std)) or r_std < 0.0:
        raise ValueError(
            f"Invalid residual_mean={r_mean!r} or residual_std={r_std!r} in error signature"
        )
    n_active = int(np.asarray(raw["n_active"], dtype=np.int64).item())
    if n_active < 0:
        raise ValueError(f"n_active must be >= 0, got {n_active}")

    kind_raw = np.asarray(raw["signature_kind"]).item()
    kind_str = (
        kind_raw.decode("utf-8") if isinstance(kind_raw, (bytes, np.bytes_)) else str(kind_raw)
    )
    if kind_str not in {"exact", "streaming_binned_sample"}:
        raise ValueError(f"Unsupported signature_kind: {kind_str!r}")

    out: dict[str, Any] = {
        "residual_sample": np.ascontiguousarray(sample, dtype=np.float32),
        "binned_residuals": np.ascontiguousarray(binned, dtype=np.float64),
        "binned_counts": np.ascontiguousarray(counts, dtype=np.int64),
        "residual_mean": r_mean,
        "residual_std": r_std,
        "n_active": n_active,
        "signature_kind": kind_str,
    }
    if "signature_mode" in raw:
        mode_raw = np.asarray(raw["signature_mode"]).item()
        mode_str = (
            mode_raw.decode("utf-8") if isinstance(mode_raw, (bytes, np.bytes_)) else str(mode_raw)
        )
        if mode_str not in {"residual", "prediction"}:
            raise ValueError(f"Unsupported signature_mode: {mode_str!r}")
        out["signature_mode"] = mode_str
    if "prediction_sample" in raw:
        pred_sample = np.asarray(raw["prediction_sample"], dtype=np.float32).ravel()
        if pred_sample.shape != sample.shape:
            raise ValueError(
                f"prediction_sample shape {pred_sample.shape} != residual_sample {sample.shape}"
            )
        if pred_sample.size > 0 and not bool(np.all(np.isfinite(pred_sample))):
            raise ValueError("prediction_sample contains non-finite values")
        out["prediction_sample"] = np.ascontiguousarray(pred_sample, dtype=np.float32)
    return out


def save_error_signature_npz(path: Path, signature: Mapping[str, Any]) -> Path:
    """Atomically write validated `error_signature.npz` (`mode=0o444`, symlink-checked)."""
    if os.path.islink(path) or os.path.islink(path.parent):
        raise SymlinkViolationError(f"Symlink disallowed at error signature path: {path}")
    clean = validate_error_signature_dict(signature)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            payload: dict[str, Any] = {
                "residual_sample": clean["residual_sample"],
                "binned_residuals": clean["binned_residuals"],
                "binned_counts": clean["binned_counts"],
                "residual_mean": np.asarray(clean["residual_mean"], dtype=np.float64),
                "residual_std": np.asarray(clean["residual_std"], dtype=np.float64),
                "n_active": np.asarray(clean["n_active"], dtype=np.int64),
                "signature_kind": np.asarray(clean["signature_kind"], dtype=str),
            }
            if "signature_mode" in clean:
                payload["signature_mode"] = np.asarray(clean["signature_mode"], dtype=str)
            if "prediction_sample" in clean:
                payload["prediction_sample"] = clean["prediction_sample"]
            np.savez(handle, **payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(tmp_path, 0o444)
        os.replace(tmp_path, path)
        tmp_path = None
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
    return path


def load_error_signature_npz(path: Path) -> dict[str, Any]:
    """Load and validate `error_signature.npz` (`O_NOFOLLOW`, `allow_pickle=False`)."""
    with open_regular_nofollow(path) as handle, np.load(handle, allow_pickle=False) as zf:
        raw: dict[str, Any] = {k: np.asarray(zf[k]) for k in zf.files}
    return validate_error_signature_dict(raw)


__all__ = [
    "SIGNATURE_MAX_SAMPLE",
    "SIGNATURE_NUM_BINS",
    "STREAMING_CHUNK_SIZE",
    "DatasetBundle",
    "EvalReport",
    "PreparedSplitFiles",
    "SplitAuditReport",
    "SplitCleanReport",
    "TaskSpec",
    "compute_streaming_error_signature",
    "inspect_array_metadata",
    "iter_array_file_chunks",
    "load_error_signature_npz",
    "open_regular_nofollow",
    "read_npy_header",
    "resolve_metric_direction",
    "resolve_task_default_primary_metric",
    "sanitize_json_numbers",
    "save_error_signature_npz",
    "validate_error_signature_dict",
]
