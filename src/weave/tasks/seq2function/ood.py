"""Sealed out-of-distribution (OOD) evaluators for `seq2function`."""

from __future__ import annotations

import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from weave.tasks.base import PreparedSplitFiles, sanitize_json_numbers
from weave.tasks.seq2function.data import (
    Seq2FunctionConfig,
    load_table,
    resolve_ood_group_spec,
    resolve_ood_role_col,
)
from weave.tasks.seq2function.metrics import (
    _ALT_STRINGS,
    _REF_STRINGS,
    compute_axis_metrics,
    evaluate_seq2function,
    load_and_align_predictions,
)
from weave.tasks.stats import is_valid_group_value, safe_finite_float


def _resolve_mapped_target_col(
    prepared: PreparedSplitFiles,
    *,
    suite: str,
    config: Seq2FunctionConfig,
) -> str | None:
    raw_map = prepared.metadata.get("ood_target_mapping")
    manifest_col = raw_map.get(suite) if isinstance(raw_map, Mapping) else None
    configured = config.ood_target_cols.get(suite) or config.ood_target_col
    candidate = configured or (str(manifest_col) if manifest_col is not None else None)
    if candidate is not None:
        if candidate not in prepared.target_columns:
            raise ValueError(
                f"Configured ood_target_col {candidate!r} for suite {suite!r} "
                f"is not in prepared target_columns {prepared.target_columns}"
            )
        return candidate
    if len(prepared.target_columns) == 1:
        return prepared.target_columns[0]
    return None


def _resolve_ood_targets(
    labels_df: pd.DataFrame,
    pred_df: pd.DataFrame,
    prepared: PreparedSplitFiles,
    *,
    suite: str,
    config: Seq2FunctionConfig,
) -> tuple[list[str], pd.DataFrame]:
    mapped_col = _resolve_mapped_target_col(prepared, suite=suite, config=config)

    if all(c in labels_df.columns for c in prepared.target_columns):
        label_targets = list(prepared.target_columns)
    elif "target" in labels_df.columns:
        label_targets = ["target"]
    elif mapped_col is not None and mapped_col in labels_df.columns:
        label_targets = [mapped_col]
    else:
        raise ValueError(
            f"OOD labels missing expected targets {prepared.target_columns} or 'target'"
        )

    if all(c in pred_df.columns for c in label_targets):
        return label_targets, pred_df

    if len(label_targets) == 1 and mapped_col is not None and mapped_col in pred_df.columns:
        mapped = pred_df.copy()
        mapped[label_targets[0]] = mapped[mapped_col]
        return label_targets, mapped

    raise ValueError(
        f"OOD predictions for {suite!r} missing target columns {label_targets} "
        f"(or mapped target {mapped_col!r}; found: {list(pred_df.columns)})"
    )


def _extract_group_keys(
    labels_df: pd.DataFrame,
    group_cols: tuple[str, ...],
) -> list[str | None]:
    """Extract `'::'`-joined normalized group keys, returning `None` for invalid/missing rows."""
    col_lists = [labels_df[col].tolist() for col in group_cols]
    keys: list[str | None] = []
    for row_vals in zip(*col_lists, strict=True):
        parts: list[str] = []
        valid = True
        for raw_val in row_vals:
            norm = is_valid_group_value(raw_val)
            if norm is None:
                valid = False
                break
            parts.append(norm)
        keys.append("::".join(parts) if valid else None)
    return keys


def _classify_roles(labels_df: pd.DataFrame, role_col: str) -> list[str | None]:
    """Classify each row's role string into `'ref'`, `'alt'`, or `None`."""
    roles: list[str | None] = []
    for raw_val in labels_df[role_col].tolist():
        norm = is_valid_group_value(raw_val)
        if norm is None:
            roles.append(None)
            continue
        low = norm.lower()
        if low in _REF_STRINGS:
            roles.append("ref")
        elif low in _ALT_STRINGS:
            roles.append("alt")
        else:
            roles.append(None)
    return roles


def _finite_masked_col_means(
    true_2d: np.ndarray,
    pred_2d: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute column-wise means of `true_2d` and `pred_2d` over rows where `true_2d` is finite."""
    n_cols = true_2d.shape[1]
    true_mean = np.full(n_cols, np.nan, dtype=np.float64)
    pred_mean = np.full(n_cols, np.nan, dtype=np.float64)
    for col_idx in range(n_cols):
        t_col = true_2d[:, col_idx]
        fin_mask = np.isfinite(t_col)
        if np.any(fin_mask):
            true_mean[col_idx] = float(np.mean(t_col[fin_mask]))
            pred_mean[col_idx] = float(np.mean(pred_2d[fin_mask, col_idx]))
        elif pred_2d.shape[0] > 0:
            pred_mean[col_idx] = float(np.mean(pred_2d[:, col_idx]))
    return true_mean, pred_mean


def _evaluate_grouped_ood_suite(
    suite_name: str,
    labels_df: pd.DataFrame,
    preds_df: pd.DataFrame,
    prepared: PreparedSplitFiles,
    *,
    group_cols: tuple[str, ...],
    group_prefix: str,
    count_key: str,
    role_col: str | None = None,
    config: Seq2FunctionConfig,
) -> dict[str, Any]:
    seq_col = config.seq_col
    missing_cols = [c for c in group_cols if c not in labels_df.columns]
    if missing_cols:
        raise ValueError(f"{suite_name} OOD suite missing group column(s) {missing_cols}")
    if role_col is not None and role_col not in labels_df.columns:
        raise ValueError(f"{suite_name} OOD suite missing role column {role_col!r}")
    if seq_col not in labels_df.columns and "sequence" not in labels_df.columns:
        raise ValueError(f"{suite_name} OOD suite requires sequence column")

    target_cols, aligned_pred_df = _resolve_ood_targets(
        labels_df, preds_df, prepared, suite=suite_name, config=config
    )
    y_true_2d = labels_df[target_cols].to_numpy(dtype=np.float64)
    y_pred_2d, has_non_finite = load_and_align_predictions(
        labels_df, aligned_pred_df, target_cols
    )
    if has_non_finite:
        out_nf: dict[str, Any] = {
            "suite": suite_name,
            "n_rows": len(labels_df),
            count_key: 0,
            "audit_flags": ["non_finite_predictions"],
            "overall_pearson_r": None,
            "overall_spearman_r": None,
            "overall_spearman_inf_safe": None,
            "overall_rmse": None,
            "overall_mae": None,
            "overall_r2": None,
            f"{group_prefix}_mean_pearson_r": None,
            f"{group_prefix}_median_pearson_r": None,
            f"{group_prefix}_mean_spearman_r": None,
            f"{group_prefix}_median_spearman_r": None,
            group_prefix: {},
        }
        if role_col is not None:
            out_nf["role_mode"] = "wt_delta"
        return out_nf

    overall, _ = compute_axis_metrics(y_true_2d, y_pred_2d, target_cols)

    grouped: dict[str, list[int]] = {}
    for idx, gid in enumerate(_extract_group_keys(labels_df, group_cols)):
        if gid is None:
            continue
        grouped.setdefault(gid, []).append(idx)

    roles = _classify_roles(labels_df, role_col) if role_col is not None else None
    used_wt_delta = False

    per_group: dict[str, dict[str, Any]] = {}
    pearsons: list[float] = []
    spearmans: list[float] = []
    for gid, rows in grouped.items():
        if roles is not None:
            ref_rows = [r for r in rows if roles[r] == "ref"]
            alt_rows = [r for r in rows if roles[r] == "alt"]
            if not alt_rows:
                continue
            alt_arr = np.asarray(alt_rows, dtype=np.int64)
            if ref_rows:
                ref_arr = np.asarray(ref_rows, dtype=np.int64)
                ref_true_mean, ref_pred_mean = _finite_masked_col_means(
                    y_true_2d[ref_arr], y_pred_2d[ref_arr]
                )
                g_true = y_true_2d[alt_arr] - ref_true_mean[None, :]
                g_pred = y_pred_2d[alt_arr] - ref_pred_mean[None, :]
                used_wt_delta = True
            else:
                g_true = y_true_2d[alt_arr]
                g_pred = y_pred_2d[alt_arr]
        else:
            row_arr = np.asarray(rows, dtype=np.int64)
            g_true = y_true_2d[row_arr]
            g_pred = y_pred_2d[row_arr]

        g_metrics, _ = compute_axis_metrics(g_true, g_pred, target_cols)
        per_group[gid] = {
            "n_rows": g_metrics["n_rows"],
            "pearson_r": g_metrics["pearson_r"],
            "spearman_r": g_metrics["spearman_r"],
            "spearman_inf_safe": g_metrics["spearman_inf_safe"],
            "rmse": g_metrics["rmse"],
        }
        pr = safe_finite_float(g_metrics["pearson_r"])
        sr = safe_finite_float(g_metrics["spearman_r"])
        if pr is not None:
            pearsons.append(pr)
        if sr is not None:
            spearmans.append(sr)

    result: dict[str, Any] = {
        "suite": suite_name,
        "n_rows": len(labels_df),
        count_key: len(per_group),
        "audit_flags": [],
        "overall_pearson_r": overall["pearson_r"],
        "overall_spearman_r": overall["spearman_r"],
        "overall_spearman_inf_safe": overall["spearman_inf_safe"],
        "overall_rmse": overall["rmse"],
        "overall_mae": overall["mae"],
        "overall_r2": overall["r2"],
        f"{group_prefix}_mean_pearson_r": float(np.mean(pearsons)) if pearsons else None,
        f"{group_prefix}_median_pearson_r": float(np.median(pearsons)) if pearsons else None,
        f"{group_prefix}_mean_spearman_r": float(np.mean(spearmans)) if spearmans else None,
        f"{group_prefix}_median_spearman_r": float(np.median(spearmans)) if spearmans else None,
        group_prefix: per_group,
    }
    if role_col is not None:
        result["role_mode"] = "wt_delta" if used_wt_delta else "alt_only"
    return result


def _evaluate_flat_ood_suite(
    suite_name: str,
    labels_df: pd.DataFrame,
    preds_df: pd.DataFrame,
    prepared: PreparedSplitFiles,
    *,
    config: Seq2FunctionConfig,
) -> dict[str, Any]:
    seq_col = config.seq_col
    if seq_col not in labels_df.columns and "sequence" not in labels_df.columns:
        raise ValueError(f"{suite_name} OOD suite requires sequence column")

    target_cols, aligned_pred_df = _resolve_ood_targets(
        labels_df, preds_df, prepared, suite=suite_name, config=config
    )
    y_true_2d = labels_df[target_cols].to_numpy(dtype=np.float64)
    y_pred_2d, has_non_finite = load_and_align_predictions(
        labels_df, aligned_pred_df, target_cols
    )
    if has_non_finite:
        return {
            "suite": suite_name,
            "n_rows": len(labels_df),
            "audit_flags": ["non_finite_predictions"],
            "overall_pearson_r": None,
            "overall_spearman_r": None,
            "overall_spearman_inf_safe": None,
            "overall_rmse": None,
            "overall_mae": None,
            "overall_r2": None,
        }

    overall, _ = compute_axis_metrics(y_true_2d, y_pred_2d, target_cols)
    return {
        "suite": suite_name,
        "n_rows": len(labels_df),
        "audit_flags": [],
        "overall_pearson_r": overall["pearson_r"],
        "overall_spearman_r": overall["spearman_r"],
        "overall_spearman_inf_safe": overall["spearman_inf_safe"],
        "overall_rmse": overall["rmse"],
        "overall_mae": overall["mae"],
        "overall_r2": overall["r2"],
    }


def _evaluate_synthetic_suite(
    labels_df: pd.DataFrame,
    preds_df: pd.DataFrame,
    prepared: PreparedSplitFiles,
    *,
    group_cols: tuple[str, ...],
    config: Seq2FunctionConfig,
) -> dict[str, Any]:
    active_seq_col = config.seq_col if config.seq_col in labels_df.columns else "sequence"
    if active_seq_col not in labels_df.columns:
        raise ValueError("synthetic OOD suite requires sequence column")

    target_cols, aligned_pred_df = _resolve_ood_targets(
        labels_df, preds_df, prepared, suite="synthetic", config=config
    )
    y_true_2d = labels_df[target_cols].to_numpy(dtype=np.float64)
    y_pred_2d, has_non_finite = load_and_align_predictions(
        labels_df, aligned_pred_df, target_cols
    )
    if has_non_finite:
        return {
            "suite": "synthetic",
            "n_rows": len(labels_df),
            "audit_flags": ["non_finite_predictions"],
            "overall_pearson_r": None,
            "overall_spearman_r": None,
            "overall_spearman_inf_safe": None,
            "overall_rmse": None,
            "overall_mae": None,
            "overall_r2": None,
            "per_bucket_mean_pearson_r": None,
            "per_bucket_mean_spearman_r": None,
            "n_buckets": 0,
            "per_bucket": {},
        }

    overall, _ = compute_axis_metrics(y_true_2d, y_pred_2d, target_cols)

    seqs = labels_df[active_seq_col].tolist()
    if group_cols:
        extracted_buckets = _extract_group_keys(labels_df, group_cols)
    else:
        extracted_buckets = [None] * len(labels_df)

    buckets: dict[str, list[int]] = {}
    for idx, (b_name, seq) in enumerate(zip(extracted_buckets, seqs, strict=True)):
        resolved_bucket = b_name if b_name is not None else f"len_{len(str(seq).strip())}"
        buckets.setdefault(resolved_bucket, []).append(idx)

    per_bucket: dict[str, dict[str, Any]] = {}
    pearsons: list[float] = []
    spearmans: list[float] = []
    for b_name, rows in sorted(buckets.items()):
        row_arr = np.asarray(rows, dtype=np.int64)
        b_metrics, _ = compute_axis_metrics(
            y_true_2d[row_arr], y_pred_2d[row_arr], target_cols
        )
        per_bucket[b_name] = {
            "n_rows": b_metrics["n_rows"],
            "pearson_r": b_metrics["pearson_r"],
            "spearman_r": b_metrics["spearman_r"],
            "spearman_inf_safe": b_metrics["spearman_inf_safe"],
            "rmse": b_metrics["rmse"],
        }
        pr = safe_finite_float(b_metrics["pearson_r"])
        sr = safe_finite_float(b_metrics["spearman_r"])
        if pr is not None:
            pearsons.append(pr)
        if sr is not None:
            spearmans.append(sr)

    return {
        "suite": "synthetic",
        "n_rows": len(labels_df),
        "n_buckets": len(per_bucket),
        "audit_flags": [],
        "overall_pearson_r": overall["pearson_r"],
        "overall_spearman_r": overall["spearman_r"],
        "overall_spearman_inf_safe": overall["spearman_inf_safe"],
        "overall_rmse": overall["rmse"],
        "overall_mae": overall["mae"],
        "overall_r2": overall["r2"],
        "per_bucket_mean_pearson_r": float(np.mean(pearsons)) if pearsons else None,
        "per_bucket_mean_spearman_r": float(np.mean(spearmans)) if spearmans else None,
        "per_bucket": per_bucket,
    }


def evaluate_seq2function_ood(
    prepared: PreparedSplitFiles,
    ood_predictions: Mapping[str, Path],
    *,
    task_config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate sealed OOD suites (`heldout_test`, `ism`, `motif_grammar`, `synthetic`, custom)."""
    merged_cfg: dict[str, Any] = {}
    if isinstance(prepared.metadata.get("column_mapping"), Mapping):
        merged_cfg.update(prepared.metadata["column_mapping"])
    if task_config:
        for key, val in task_config.items():
            if (
                key in {"ood_group_cols", "ood_role_cols", "ood_target_cols"}
                and isinstance(val, Mapping)
                and isinstance(merged_cfg.get(key), Mapping)
            ):
                merged_cfg[key] = {**dict(merged_cfg[key]), **dict(val)}
            else:
                merged_cfg[key] = val
    config = Seq2FunctionConfig.from_mapping(merged_cfg)

    results: dict[str, Any] = {}
    for suite, pred_path in sorted(ood_predictions.items()):
        if suite not in prepared.ood_labels_paths:
            avail = sorted(prepared.ood_labels_paths)
            raise KeyError(
                f"OOD suite {suite!r} not prepared in dataset (available: {avail})"
            )
        labels_path = prepared.ood_labels_paths[suite]

        labels_df = pd.read_parquet(labels_path)
        preds_df = load_table(pred_path)

        if suite == "heldout_test":
            target_cols, aligned_pred_df = _resolve_ood_targets(
                labels_df, preds_df, prepared, suite=suite, config=config
            )
            heldout_prep = prepared.model_copy(
                update={
                    "target_columns": target_cols,
                    "val_labels_path": labels_path,
                    "val_inputs_path": prepared.ood_inputs_paths[suite],
                    "n_val": len(labels_df),
                }
            )
            if aligned_pred_df is preds_df:
                report = evaluate_seq2function(
                    heldout_prep,
                    pred_path,
                    n_resamples=0,
                    task_config=merged_cfg,
                )
            else:
                with tempfile.TemporaryDirectory(prefix="weave_ood_heldout_") as tmp_dir:
                    aligned_path = Path(tmp_dir) / "heldout_preds.parquet"
                    aligned_pred_df.to_parquet(aligned_path, index=False)
                    report = evaluate_seq2function(
                        heldout_prep,
                        aligned_path,
                        n_resamples=0,
                        task_config=merged_cfg,
                    )
            results[suite] = report.model_dump(mode="json")
            continue

        _, group_cols = resolve_ood_group_spec(suite, config, labels_df.columns)
        role_col = resolve_ood_role_col(suite, config, labels_df.columns)

        if suite == "ism":
            res = _evaluate_grouped_ood_suite(
                "ism",
                labels_df,
                preds_df,
                prepared,
                group_cols=group_cols,
                group_prefix="per_promoter",
                count_key="n_promoters",
                role_col=role_col,
                config=config,
            )
        elif suite == "motif_grammar":
            res = _evaluate_grouped_ood_suite(
                "motif_grammar",
                labels_df,
                preds_df,
                prepared,
                group_cols=group_cols,
                group_prefix="per_profile",
                count_key="n_profiles",
                role_col=role_col,
                config=config,
            )
        elif suite == "synthetic":
            res = _evaluate_synthetic_suite(
                labels_df,
                preds_df,
                prepared,
                group_cols=group_cols,
                config=config,
            )
        elif group_cols:
            res = _evaluate_grouped_ood_suite(
                suite,
                labels_df,
                preds_df,
                prepared,
                group_cols=group_cols,
                group_prefix="per_group",
                count_key="n_groups",
                role_col=role_col,
                config=config,
            )
        else:
            res = _evaluate_flat_ood_suite(
                suite,
                labels_df,
                preds_df,
                prepared,
                config=config,
            )
        results[suite] = sanitize_json_numbers(res)

    return sanitize_json_numbers(results)


__all__ = ["evaluate_seq2function_ood"]
