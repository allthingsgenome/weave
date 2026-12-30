"""Isolated Zone 1 host scoring worker invoked exclusively via `python -I`."""

from __future__ import annotations

import argparse
import contextlib
import gzip
import io
import json
import math
import os
import stat
import sys
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from weave.lab.diversity import (
    compute_signature_binned_corr,
    compute_signature_error_corr,
    load_error_signature,
    select_representative_priors,
)
from weave.lab.ensemble import compute_weighted_predictions
from weave.paths import (
    PathContainmentError,
    SymlinkViolationError,
    atomic_write_text,
    open_dir_nofollow,
)
from weave.tasks.base import PreparedSplitFiles, sanitize_json_numbers
from weave.tasks.registry import get_task
from weave.tasks.stats import safe_finite_float
from weave.types import TargetKind, canonical_json

_MAX_UNTRUSTED_TABULAR_BYTES = 512 * 1024 * 1024
_MAX_UNTRUSTED_TABULAR_DECOMPRESSED_BYTES = 1024 * 1024 * 1024


def _assert_regular_no_symlink(path: Path, *, label: str) -> Path:
    if os.path.islink(path):
        raise SymlinkViolationError(f"Symlink disallowed for {label}: {path}")
    if not path.exists():
        raise FileNotFoundError(f"Missing {label}: {path}")
    st = os.lstat(path)
    if not stat.S_ISREG(st.st_mode):
        raise ValueError(f"Expected regular file for {label}: {path}")
    return path


def _load_tabular_bounded(
    path: Path,
    *,
    max_bytes: int | None = None,
    max_decompressed_bytes: int | None = None,
    label: str = "tabular file",
) -> pd.DataFrame:
    """Load Parquet, CSV, or TSV tabular file inside `python -I` with strict size caps."""
    _assert_regular_no_symlink(path, label=label)
    st = os.lstat(path)
    if max_bytes is not None and st.st_size > max_bytes:
        raise ValueError(
            f"{label} size ({st.st_size} bytes) exceeds maximum allowed ({max_bytes} bytes): {path}"
        )

    suffixes = [s.lower() for s in path.suffixes]
    if not suffixes:
        raise ValueError(f"Cannot infer tabular format without extension: {path}")
    last = suffixes[-1]
    prev = suffixes[-2] if len(suffixes) >= 2 else ""

    try:
        if last in {".parquet", ".pq"}:
            if max_decompressed_bytes is not None:
                try:
                    import pyarrow.parquet as pq
                except ImportError:
                    pq = None
                if pq is not None:
                    pf = pq.ParquetFile(path)
                    meta = pf.metadata
                    if meta is not None:
                        uncompressed = sum(
                            int(meta.row_group(i).total_byte_size)
                            for i in range(meta.num_row_groups)
                        )
                        if uncompressed > max_decompressed_bytes:
                            raise ValueError(
                                f"{label} unpacked Parquet size ({uncompressed} bytes) "
                                f"exceeds maximum allowed ({max_decompressed_bytes} bytes): {path}"
                            )
            return pd.read_parquet(path)
        if last == ".gz" and prev in {".csv", ".tsv", ".txt"}:
            sep = "\t" if prev in {".tsv", ".txt"} else ","
            if max_decompressed_bytes is not None:
                buf = io.BytesIO()
                total = 0
                with gzip.open(path, "rb") as gz:
                    while True:
                        chunk = gz.read(65536)
                        if not chunk:
                            break
                        total += len(chunk)
                        if total > max_decompressed_bytes:
                            raise ValueError(
                                f"{label} decompressed size exceeds maximum allowed "
                                f"({max_decompressed_bytes} bytes): {path}"
                            )
                        buf.write(chunk)
                buf.seek(0)
                return pd.read_csv(buf, sep=sep)
            return pd.read_csv(path, sep=sep)
        if last in {".tsv", ".txt"}:
            return pd.read_csv(path, sep="\t")
        if last == ".csv":
            return pd.read_csv(path, sep=",")
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"Failed to read tabular file {path}: {exc}") from exc
    raise ValueError(f"Unsupported tabular extension {''.join(suffixes)!r}: {path}")


def _validate_and_unpermute_tabular_predictions(
    prepared: PreparedSplitFiles,
    raw_preds_path: Path,
    unpermuted_out_path: Path,
    *,
    max_bytes: int = _MAX_UNTRUSTED_TABULAR_BYTES,
    max_decompressed_bytes: int = _MAX_UNTRUSTED_TABULAR_DECOMPRESSED_BYTES,
) -> Path:
    """Validate untrusted tabular predictions against `example_submission` and un-permute."""
    pred_df = _load_tabular_bounded(
        raw_preds_path,
        max_bytes=max_bytes,
        max_decompressed_bytes=max_decompressed_bytes,
        label="predictions",
    )
    example_df = _load_tabular_bounded(
        prepared.example_submission_path,
        label="example_submission",
    )

    id_col = prepared.id_column
    target_cols = list(prepared.target_columns)
    expected_cols = [id_col, *target_cols]
    example_cols = [str(c) for c in example_df.columns]
    pred_cols = [str(c) for c in pred_df.columns]

    if len(pred_cols) != len(set(pred_cols)):
        raise ValueError(f"Predictions contain duplicate column names: {pred_cols}")
    missing_cols = [c for c in expected_cols if c not in pred_cols]
    if missing_cols:
        raise ValueError(
            f"Predictions missing required column(s) {missing_cols}; expected {example_cols}"
        )
    extra_cols = [c for c in pred_cols if c not in example_cols]
    if extra_cols:
        raise ValueError(
            f"Predictions contain unexpected extra column(s) {extra_cols}; expected {example_cols}"
        )
    if set(pred_cols) != set(example_cols):
        raise ValueError(
            f"Prediction columns {pred_cols} do not match example_submission columns {example_cols}"
        )

    for col in target_cols:
        series = pred_df[col]
        if pd.api.types.is_bool_dtype(series) or not pd.api.types.is_numeric_dtype(series):
            raise ValueError(
                f"Prediction target column {col!r} must be numeric, got dtype {series.dtype}"
            )

    if pred_df[id_col].isna().any():
        raise ValueError(f"Null/NaN values found in prediction column {id_col!r}")
    pred_ids = [str(v).strip() for v in pred_df[id_col].tolist()]
    if any(not v for v in pred_ids):
        raise ValueError(f"Empty strings found in prediction column {id_col!r}")
    if len(set(pred_ids)) != len(pred_ids):
        raise ValueError(f"Duplicate {id_col!r} entries found in predictions")

    example_ids = [str(v).strip() for v in example_df[id_col].tolist()]
    if len(pred_ids) != len(example_ids):
        raise ValueError(
            f"Prediction row count ({len(pred_ids)}) != expected ({len(example_ids)})"
        )
    if set(pred_ids) != set(example_ids):
        missing_ids = sorted(set(example_ids) - set(pred_ids))[:5]
        extra_ids = sorted(set(pred_ids) - set(example_ids))[:5]
        raise ValueError(
            f"Prediction {id_col!r} mismatch (missing={missing_ids}, extra={extra_ids})"
        )

    val_inputs_df = _load_tabular_bounded(prepared.val_inputs_path, label="val_inputs")
    val_labels_df = _load_tabular_bounded(prepared.val_labels_path, label="val_labels")
    val_input_ids = [str(v).strip() for v in val_inputs_df[id_col].tolist()]
    val_label_ids = [str(v).strip() for v in val_labels_df[id_col].tolist()]

    if prepared.val_permutation_path is None:
        raise RuntimeError("val_permutation_path is required for tabular prediction validation")
    _assert_regular_no_symlink(prepared.val_permutation_path, label="val_permutation_path")
    perm = np.load(prepared.val_permutation_path, allow_pickle=False)
    if perm.ndim != 1 or len(perm) != len(val_label_ids) or len(perm) != len(val_input_ids):
        raise RuntimeError(
            f"Invalid val_row_permutation shape {perm.shape} for n_val={len(val_label_ids)}"
        )
    perm_int = perm.astype(np.int64, copy=False)
    if not np.array_equal(np.sort(perm_int), np.arange(len(val_label_ids), dtype=np.int64)):
        raise RuntimeError("val_row_permutation.npy is not a valid bijection over 0..n_val-1")

    expected_permuted_ids = [val_label_ids[int(idx)] for idx in perm_int.tolist()]
    if val_input_ids != expected_permuted_ids:
        raise RuntimeError(
            "Host val_inputs_unlabeled.parquet row order does not match val_row_permutation.npy"
        )

    indexed = pred_df.assign(_weave_norm_id=pred_ids).set_index("_weave_norm_id")
    permuted_aligned = indexed.loc[val_input_ids, target_cols].copy()
    permuted_aligned.insert(0, id_col, val_input_ids)
    permuted_aligned = permuted_aligned.reset_index(drop=True)

    inv_perm = np.argsort(perm_int)
    unpermuted = permuted_aligned.iloc[inv_perm].reset_index(drop=True)
    if unpermuted[id_col].tolist() != val_label_ids:
        raise RuntimeError("Un-permuted prediction row_ids failed canonical alignment check")

    for col in target_cols:
        unpermuted[col] = unpermuted[col].astype(np.float64)

    if os.path.islink(unpermuted_out_path) or os.path.islink(unpermuted_out_path.parent):
        raise SymlinkViolationError(
            f"Symlink disallowed for unpermuted_out_path: {unpermuted_out_path}"
        )
    unpermuted_out_path.parent.mkdir(parents=True, exist_ok=True)
    unpermuted.to_parquet(unpermuted_out_path, index=False)
    return unpermuted_out_path


def _execute_request(req: dict[str, Any]) -> dict[str, Any]:
    if not sys.flags.isolated:
        raise RuntimeError("_grade_worker must be executed with Python isolated mode (-I)")

    mode = str(req.get("mode", "")).strip()

    if mode == "blend":
        raw_pred_paths = req.get("pred_paths")
        raw_weights = req.get("weights")
        raw_target_kind = req.get("target_kind")
        raw_output_path = req.get("output_path")
        raw_clip = req.get("clip_unit_interval", False)

        if not isinstance(raw_pred_paths, list) or not raw_pred_paths:
            raise ValueError("Missing or empty 'pred_paths' list in blend request")
        if not isinstance(raw_weights, list) or len(raw_weights) != len(raw_pred_paths):
            raise ValueError(
                "Blend 'weights' must be a list with the same length as 'pred_paths'"
            )
        if not isinstance(raw_target_kind, str) or not raw_target_kind.strip():
            raise ValueError("Missing required 'target_kind' in blend request")
        try:
            target_kind = TargetKind(raw_target_kind.strip())
        except ValueError as exc:
            raise ValueError(
                f"Unsupported 'target_kind' in blend request: {raw_target_kind!r}"
            ) from exc
        if not isinstance(raw_output_path, str) or not raw_output_path.strip():
            raise ValueError("Missing required 'output_path' in blend request")
        if not isinstance(raw_clip, bool):
            raise ValueError(
                "'clip_unit_interval' must be a bool in blend request, "
                f"got {type(raw_clip).__name__}"
            )

        weighted_inputs: list[tuple[Path, float]] = []
        for idx, (raw_p, raw_w) in enumerate(zip(raw_pred_paths, raw_weights, strict=True)):
            if not isinstance(raw_p, str) or not raw_p.strip():
                raise ValueError(f"pred_paths[{idx}] must be a non-empty path string")
            pred_path = _assert_regular_no_symlink(Path(raw_p), label=f"pred_paths[{idx}]")
            if isinstance(raw_w, bool) or not isinstance(raw_w, (int, float)):
                raise ValueError(
                    f"weights[{idx}] must be a finite positive number, got {raw_w!r}"
                )
            w_val = float(raw_w)
            if not math.isfinite(w_val) or w_val <= 0.0:
                raise ValueError(f"weights[{idx}] must be finite and > 0, got {raw_w!r}")
            weighted_inputs.append((pred_path, w_val))

        if "\x00" in raw_output_path:
            raise ValueError(f"Invalid output_path containing NUL byte: {raw_output_path!r}")
        output_target = Path(raw_output_path)
        if ".." in output_target.parts:
            raise PathContainmentError(
                f"Parent traversal '..' disallowed in output_path: {output_target}"
            )
        clean_output = (
            output_target if output_target.is_absolute() else (Path.cwd() / output_target)
        )
        cur_path = clean_output
        while True:
            if os.path.islink(cur_path):
                raise SymlinkViolationError(
                    f"Symlink disallowed in output_path: {cur_path}"
                )
            parent = cur_path.parent
            if parent == cur_path:
                break
            cur_path = parent
        parent_fd = open_dir_nofollow(clean_output.parent, create=True)
        os.close(parent_fd)
        if os.path.islink(clean_output):
            raise SymlinkViolationError(
                f"Symlink disallowed for output_path: {clean_output}"
            )

        out_path = compute_weighted_predictions(
            weighted_inputs,
            clean_output,
            target_kind=target_kind,
            clip_unit_interval=raw_clip,
        )
        _assert_regular_no_symlink(out_path, label="output_path")
        return {
            "ok": True,
            "isolated": True,
            "output_path": str(out_path),
        }

    task_name = str(req.get("task_name", "")).strip()
    if not task_name:
        raise ValueError("Missing required 'task_name' in grade worker request")

    prepared = PreparedSplitFiles.model_validate(req["prepared_splits"])
    task = get_task(task_name)
    raw_task_config = req.get("task_config")
    task_config = dict(raw_task_config) if isinstance(raw_task_config, dict) else None

    if mode == "val":
        preds_path = _assert_regular_no_symlink(
            Path(str(req["predictions_path"])), label="predictions_path"
        )
        base_raw = req.get("baseline_predictions_path")
        base_path = (
            _assert_regular_no_symlink(Path(str(base_raw)), label="baseline_predictions_path")
            if base_raw is not None
            else None
        )
        rc_raw = req.get("rc_predictions_path")
        rc_path = (
            _assert_regular_no_symlink(Path(str(rc_raw)), label="rc_predictions_path")
            if rc_raw is not None
            else None
        )

        report = task.evaluate(
            prepared,
            preds_path,
            primary_metric=req.get("primary_metric"),
            baseline_predictions_path=base_path,
            rc_predictions_path=rc_path,
            trivial_score=req.get("trivial_score"),
            reference_score=req.get("reference_score"),
            n_resamples=int(req.get("n_resamples", 5000)),
            seed=int(req.get("seed", 42)),
            task_config=task_config,
        )
        diversity_payload: dict[str, Any] | None = None
        sig_out_raw = req.get("signature_out_path")
        build_sig_fn = getattr(task, "build_error_signature", None)
        if (
            report.primary_score is not None
            and sig_out_raw is not None
            and callable(build_sig_fn)
        ):
            sig_out_path = Path(str(sig_out_raw))
            if os.path.islink(sig_out_path) or os.path.islink(sig_out_path.parent):
                raise SymlinkViolationError(
                    f"Symlink disallowed for signature_out_path: {sig_out_path}"
                )
            sig_meta = build_sig_fn(
                prepared,
                preds_path,
                sig_out_path,
                primary_metric=report.primary_metric,
                task_config=task_config,
            )
            curr_sig = load_error_signature(sig_out_path)
            raw_priors = req.get("prior_evals")
            prior_items = raw_priors if isinstance(raw_priors, list) else []
            sorted_priors = sorted(
                [p for p in prior_items if isinstance(p, Mapping)],
                key=lambda p: int(p.get("eval_id", 0)),
            )

            max_corr: float | None = None
            min_corr: float | None = None
            most_comp_id: int | None = None
            binned_corr_comp: float | None = None
            n_prior_compared = 0
            compared_records: list[dict[str, Any]] = []

            with tempfile.TemporaryDirectory(
                prefix="weave_lazy_sigs_",
                dir=str(sig_out_path.parent),
            ) as lazy_dir_str:
                lazy_dir = Path(lazy_dir_str)
                for p_item in sorted_priors:
                    raw_eid = p_item.get("eval_id")
                    if isinstance(raw_eid, bool) or not isinstance(raw_eid, int) or raw_eid < 1:
                        continue

                    raw_sig_p = p_item.get("signature_path")
                    raw_preds_p = p_item.get("preds_path")

                    resolved_preds_p: Path | None = None
                    if isinstance(raw_preds_p, str) and raw_preds_p.strip():
                        cand_preds = Path(raw_preds_p)
                        if os.path.islink(cand_preds):
                            raise SymlinkViolationError(
                                f"Symlink disallowed for prior preds_path: {cand_preds}"
                            )
                        if cand_preds.exists():
                            resolved_preds_p = _assert_regular_no_symlink(
                                cand_preds, label=f"prior_eval[{raw_eid}].preds_path"
                            )

                    resolved_sig_p: Path | None = None
                    if isinstance(raw_sig_p, str) and raw_sig_p.strip():
                        cand_sig = Path(raw_sig_p)
                        if os.path.islink(cand_sig):
                            raise SymlinkViolationError(
                                f"Symlink disallowed for prior signature_path: {cand_sig}"
                            )
                        if cand_sig.exists():
                            resolved_sig_p = _assert_regular_no_symlink(
                                cand_sig, label=f"prior_eval[{raw_eid}].signature_path"
                            )

                    if resolved_sig_p is None and resolved_preds_p is not None:
                        lazy_sig_p = lazy_dir / f"eval_{raw_eid:04d}.npz"
                        try:
                            build_sig_fn(
                                prepared,
                                resolved_preds_p,
                                lazy_sig_p,
                                primary_metric=report.primary_metric,
                                task_config=task_config,
                            )
                            resolved_sig_p = lazy_sig_p
                        except Exception:
                            resolved_sig_p = None

                    if resolved_sig_p is None:
                        continue

                    try:
                        prior_sig = load_error_signature(resolved_sig_p)
                    except SymlinkViolationError:
                        raise
                    except Exception:
                        continue

                    corr = safe_finite_float(compute_signature_error_corr(curr_sig, prior_sig))
                    b_corr = safe_finite_float(compute_signature_binned_corr(curr_sig, prior_sig))
                    if corr is not None:
                        n_prior_compared += 1
                        if max_corr is None or corr > max_corr:
                            max_corr = corr
                        # Strict `<` preserves lowest `eval_id` on tie since sorted ascending.
                        if min_corr is None or corr < min_corr:
                            min_corr = corr
                            most_comp_id = raw_eid
                            binned_corr_comp = b_corr

                    compared_records.append(
                        {
                            "eval_id": raw_eid,
                            "branch_id": p_item.get("branch_id"),
                            "primary_score": safe_finite_float(p_item.get("primary_score")),
                            "error_corr": corr,
                            "binned_error_corr": b_corr,
                            "signature_path": str(resolved_sig_p),
                            "preds_path": (
                                str(resolved_preds_p) if resolved_preds_p is not None else None
                            ),
                        }
                    )

                rep_priors = select_representative_priors(
                    compared_records,
                    most_complementary_eval_id=most_comp_id,
                    current_branch_id=(
                        str(req["branch_id"])
                        if isinstance(req.get("branch_id"), str) and req["branch_id"].strip()
                        else None
                    ),
                    higher_is_better=report.higher_is_better,
                    max_pairs=32,
                )
                blend_fn = getattr(task, "compute_pair_blend_gain", None)
                pairs_out: list[dict[str, Any]] = []
                for rep in rep_priors:
                    rep_eid = int(rep["eval_id"])
                    blend_score: float | None = None
                    best_single_score: float | None = None
                    blend_gain: float | None = None
                    rep_preds_str = rep.get("preds_path")
                    rep_sig_str = rep.get("signature_path")
                    if (
                        callable(blend_fn)
                        and isinstance(rep_preds_str, str)
                        and rep_preds_str
                    ):
                        try:
                            blend_res = blend_fn(
                                prepared,
                                Path(rep_preds_str),
                                preds_path,
                                primary_metric=report.primary_metric,
                                sig_a_path=Path(rep_sig_str) if rep_sig_str else None,
                                sig_b_path=sig_out_path,
                                task_config=task_config,
                            )
                        except SymlinkViolationError:
                            raise
                        except Exception:
                            blend_res = None
                        if isinstance(blend_res, Mapping):
                            blend_score = safe_finite_float(blend_res.get("blend_score"))
                            best_single_score = safe_finite_float(
                                blend_res.get("best_single_score")
                            )
                            blend_gain = safe_finite_float(blend_res.get("blend_gain"))
                    pairs_out.append(
                        {
                            "eval_id": rep_eid,
                            "error_corr": rep.get("error_corr"),
                            "blend_score": blend_score,
                            "best_single_score": best_single_score,
                            "blend_gain": blend_gain,
                        }
                    )

            sig_kind = (
                str(sig_meta.get("signature_kind"))
                if isinstance(sig_meta, Mapping) and sig_meta.get("signature_kind") is not None
                else str(curr_sig["signature_kind"])
            )
            diversity_payload = {
                "max_error_corr_to_prior": max_corr,
                "most_complementary_eval_id": most_comp_id,
                "most_complementary_error_corr": min_corr,
                "binned_error_corr_to_complementary": binned_corr_comp,
                "n_prior_compared": n_prior_compared,
                "signature_kind": sig_kind,
                "pairs": pairs_out,
            }

        return {
            "ok": True,
            "isolated": True,
            "report": sanitize_json_numbers(report.model_dump(mode="json")),
            "diversity": sanitize_json_numbers(diversity_payload),
        }

    if mode == "ood":
        raw_preds = req.get("ood_predictions")
        if not isinstance(raw_preds, dict) or not raw_preds:
            raise ValueError("Missing or empty 'ood_predictions' mapping in OOD grade request")
        ood_preds: dict[str, Path] = {}
        for suite_name, raw_path in raw_preds.items():
            ood_preds[str(suite_name)] = _assert_regular_no_symlink(
                Path(str(raw_path)), label=f"ood_predictions[{suite_name!r}]"
            )
        ood_results = task.evaluate_ood(prepared, ood_preds, task_config=task_config)
        return {
            "ok": True,
            "isolated": True,
            "ood_results": sanitize_json_numbers(ood_results),
        }

    if mode == "validate":
        raw_preds_val = req.get("raw_preds_path")
        unpermuted_val = req.get("unpermuted_out_path")
        if not raw_preds_val:
            raise ValueError("Missing required 'raw_preds_path' in validate grade request")
        if not unpermuted_val:
            raise ValueError("Missing required 'unpermuted_out_path' in validate grade request")

        raw_preds_path = _assert_regular_no_symlink(
            Path(str(raw_preds_val)), label="raw_preds_path"
        )
        unpermuted_out_path = Path(str(unpermuted_val))
        if os.path.islink(unpermuted_out_path) or os.path.islink(unpermuted_out_path.parent):
            raise SymlinkViolationError(
                f"Symlink disallowed for unpermuted_out_path: {unpermuted_out_path}"
            )

        validator = getattr(task, "validate_and_unpermute_predictions", None)
        if callable(validator):
            out_path = Path(
                validator(
                    prepared,
                    raw_preds_path,
                    unpermuted_out_path,
                    is_rc=bool(req.get("is_rc", False)),
                    task_config=task_config,
                )
            )
        else:
            raw_max_bytes = req.get("max_pred_bytes")
            max_bytes = (
                int(raw_max_bytes)
                if (
                    isinstance(raw_max_bytes, int)
                    and not isinstance(raw_max_bytes, bool)
                    and raw_max_bytes > 0
                )
                else _MAX_UNTRUSTED_TABULAR_BYTES
            )
            raw_max_decomp = req.get("max_pred_decompressed_bytes")
            max_decomp = (
                int(raw_max_decomp)
                if (
                    isinstance(raw_max_decomp, int)
                    and not isinstance(raw_max_decomp, bool)
                    and raw_max_decomp > 0
                )
                else _MAX_UNTRUSTED_TABULAR_DECOMPRESSED_BYTES
            )
            out_path = _validate_and_unpermute_tabular_predictions(
                prepared,
                raw_preds_path,
                unpermuted_out_path,
                max_bytes=max_bytes,
                max_decompressed_bytes=max_decomp,
            )
        _assert_regular_no_symlink(out_path, label="unpermuted_path")
        return {
            "ok": True,
            "isolated": True,
            "unpermuted_path": str(out_path),
        }

    raise ValueError(f"Unsupported grade worker mode: {mode!r}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Weave isolated host grading worker")
    parser.add_argument("--request", type=Path, required=True, help="Input request JSON path")
    parser.add_argument("--output", type=Path, required=True, help="Output result JSON path")
    args = parser.parse_args(argv)

    try:
        req_path = _assert_regular_no_symlink(args.request, label="request")
        req_data = json.loads(req_path.read_text(encoding="utf-8"))
        if not isinstance(req_data, dict):
            raise ValueError("Grade worker request payload must be a JSON object")
        result = _execute_request(req_data)
        atomic_write_text(args.output, canonical_json(result) + "\n", mode=0o600)
        return 0
    except Exception as exc:
        err_type = "ValueError" if isinstance(exc, ValueError) else type(exc).__name__
        err_payload = {
            "ok": False,
            "isolated": bool(sys.flags.isolated),
            "error_type": err_type,
            "error": str(exc),
        }
        with contextlib.suppress(Exception):
            atomic_write_text(args.output, canonical_json(err_payload) + "\n", mode=0o600)
        sys.stderr.write(f"{type(exc).__name__}: {exc}\n")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
