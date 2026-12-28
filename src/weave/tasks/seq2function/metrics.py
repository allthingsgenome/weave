"""Multi-axis, `±inf`-safe, multi-target grading and calibration for `seq2function`."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from weave.tasks.base import (
    EvalReport,
    PreparedSplitFiles,
    resolve_metric_direction,
    sanitize_json_numbers,
)
from weave.tasks.seq2function.data import Seq2FunctionConfig, load_table
from weave.tasks.stats import (
    _is_constant_array,
    calibration_summary,
    clustered_paired_bootstrap,
    compute_sbs,
    is_valid_group_value,
    mae,
    pearson_r,
    r2_score,
    rmse,
    safe_finite_float,
    spearman_inf_safe,
    spearman_r,
)

_SENSE_TRUE_STRINGS = frozenset(
    {"+", "plus", "sense", "s", "1", "1.0", "true", "forward", "fwd", "f"}
)
_SENSE_FALSE_STRINGS = frozenset(
    {"-", "minus", "antisense", "as", "0", "0.0", "-1", "-1.0", "false", "reverse", "rev", "r"}
)
_REF_STRINGS = frozenset({"ref", "reference", "wt", "wildtype", "0"})
_ALT_STRINGS = frozenset({"alt", "alternative", "alternate", "mut", "variant", "1"})

_STAT_FUNCTIONS: dict[str, Callable[[np.ndarray, np.ndarray], float | None]] = {
    "pearson_r": pearson_r,
    "spearman_r": spearman_r,
    "spearman_inf_safe": spearman_inf_safe,
    "r2": r2_score,
    "rmse": rmse,
    "mae": mae,
}

_AXIS_STAT_DIRECTIONS: dict[str, bool] = {
    "pearson_r": True,
    "spearman_r": True,
    "spearman_inf_safe": True,
    "r2": True,
    "rmse": False,
    "mae": False,
}

METRIC_DIRECTIONS: dict[str, bool] = {
    **{
        f"{axis}.{stat}": higher
        for axis in (
            "fragment_all",
            "fragment_sense",
            "fragment_antisense",
            "feature_all",
            "allelic_delta",
        )
        for stat, higher in _AXIS_STAT_DIRECTIONS.items()
    },
    "allelic_delta.sign_accuracy": True,
    "rc_consistency.pearson_r": True,
    "rc_consistency.spearman_r": True,
    "rc_consistency.rmse": False,
    "rc_consistency.mae": False,
    "calibration.mean_abs_bin_bias": False,
    "calibration.max_abs_bin_bias": False,
    "ism.overall_pearson_r": True,
    "ism.overall_spearman_r": True,
    "ism.overall_spearman_inf_safe": True,
    "ism.overall_rmse": False,
    "ism.per_promoter_mean_pearson_r": True,
    "ism.per_promoter_median_pearson_r": True,
    "ism.per_promoter_mean_spearman_r": True,
    "ism.per_promoter_median_spearman_r": True,
    "motif_grammar.overall_pearson_r": True,
    "motif_grammar.overall_spearman_r": True,
    "motif_grammar.overall_spearman_inf_safe": True,
    "motif_grammar.overall_rmse": False,
    "motif_grammar.per_profile_mean_pearson_r": True,
    "motif_grammar.per_profile_median_pearson_r": True,
    "motif_grammar.per_profile_mean_spearman_r": True,
    "motif_grammar.per_profile_median_spearman_r": True,
    "synthetic.overall_pearson_r": True,
    "synthetic.overall_spearman_r": True,
    "synthetic.overall_spearman_inf_safe": True,
    "synthetic.overall_rmse": False,
    "synthetic.per_bucket_mean_pearson_r": True,
    "synthetic.per_bucket_mean_spearman_r": True,
}


def resolve_seq2function_metric_direction(metric_name: str) -> bool:
    """Resolve `higher_is_better` for any registered `seq2function` metric."""
    return resolve_metric_direction(metric_name, METRIC_DIRECTIONS)


def sign_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float | None:
    """Compute directional sign accuracy over finite non-zero ground-truth deltas."""
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    yp = np.asarray(y_pred, dtype=np.float64).ravel()
    mask = np.isfinite(yt) & np.isfinite(yp)
    yt_f = yt[mask]
    yp_f = yp[mask]
    if yt_f.size == 0:
        return None
    nz_mask = yt_f != 0.0
    if np.any(nz_mask):
        yt_eval = yt_f[nz_mask]
        yp_eval = yp_f[nz_mask]
    else:
        yt_eval = yt_f
        yp_eval = yp_f
    return float(np.mean(np.sign(yp_eval) == np.sign(yt_eval)))


def _macro_stat(
    y_true_2d: np.ndarray,
    y_pred_2d: np.ndarray,
    fn: Callable[[np.ndarray, np.ndarray], float | None],
) -> tuple[float | None, list[float | None]]:
    n_targets = y_true_2d.shape[1]
    per_target: list[float | None] = []
    valid_vals: list[float] = []
    for j in range(n_targets):
        val = safe_finite_float(fn(y_true_2d[:, j], y_pred_2d[:, j]))
        per_target.append(val)
        if val is not None:
            valid_vals.append(val)
    macro = float(np.mean(valid_vals)) if valid_vals else None
    return macro, per_target


def compute_axis_metrics(
    y_true_2d: np.ndarray,
    y_pred_2d: np.ndarray,
    target_cols: list[str],
    *,
    include_sign_accuracy: bool = False,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Compute unweighted macro and per-target metrics for one evaluation axis."""
    if y_true_2d.shape[0] == 0:
        empty_axis: dict[str, Any] = {stat: None for stat in _STAT_FUNCTIONS}
        if include_sign_accuracy:
            empty_axis["sign_accuracy"] = None
        empty_axis["n_rows"] = 0
        empty_axis["n_finite"] = 0
        return empty_axis, {col: dict(empty_axis) for col in target_cols}

    stat_fns: dict[str, Callable[[np.ndarray, np.ndarray], float | None]] = dict(_STAT_FUNCTIONS)
    if include_sign_accuracy:
        stat_fns["sign_accuracy"] = sign_accuracy

    axis_summary: dict[str, Any] = {
        "n_rows": int(y_true_2d.shape[0]),
        "n_finite": int(np.sum(np.isfinite(y_true_2d))),
    }
    per_target_out: dict[str, dict[str, Any]] = {
        col: {
            "n_rows": int(y_true_2d.shape[0]),
            "n_finite": int(np.sum(np.isfinite(y_true_2d[:, j]))),
        }
        for j, col in enumerate(target_cols)
    }

    for stat_name, fn in stat_fns.items():
        macro_val, per_t = _macro_stat(y_true_2d, y_pred_2d, fn)
        axis_summary[stat_name] = macro_val
        for col, t_val in zip(target_cols, per_t, strict=True):
            per_target_out[col][stat_name] = t_val

    return axis_summary, per_target_out


def load_and_align_predictions(
    labels_df: pd.DataFrame,
    predictions: Path | pd.DataFrame,
    target_cols: list[str],
) -> tuple[np.ndarray, bool]:
    """Load predictions, strictly verify schema/`row_id` alignment, and check finiteness."""
    pred_df = load_table(predictions) if isinstance(predictions, Path) else predictions.copy()
    required = ["row_id", *target_cols]
    missing = [c for c in required if c not in pred_df.columns]
    if missing:
        raise ValueError(f"Predictions missing required columns: {missing}")

    pred_ids = [str(v).strip() for v in pred_df["row_id"].tolist()]
    if len(set(pred_ids)) != len(pred_ids):
        raise ValueError("Duplicate row_id entries found in predictions")

    label_ids = [str(v).strip() for v in labels_df["row_id"].tolist()]
    if len(pred_ids) != len(label_ids) or set(pred_ids) != set(label_ids):
        raise ValueError(
            "Prediction row_ids do not match evaluation labels "
            f"(pred={len(pred_ids)}, labels={len(label_ids)})"
        )

    pred_indexed = pred_df.assign(_row_id_str=pred_ids).set_index("_row_id_str")
    aligned = pred_indexed.loc[label_ids, target_cols]
    y_pred = aligned.to_numpy(dtype=np.float64)
    has_non_finite = bool(not np.all(np.isfinite(y_pred)))
    return y_pred, has_non_finite


def _classify_strand(values: list[Any]) -> np.ndarray:
    """Classify strand column entries into `'sense'`, `'antisense'`, or `''`."""
    out = np.empty(len(values), dtype=object)
    for idx, val in enumerate(values):
        if val is None:
            out[idx] = ""
        elif isinstance(val, bool):
            out[idx] = "sense" if val else "antisense"
        elif isinstance(val, (int, np.integer)):
            if int(val) == 1:
                out[idx] = "sense"
            elif int(val) in {0, -1}:
                out[idx] = "antisense"
            else:
                out[idx] = ""
        elif isinstance(val, (float, np.floating)):
            fval = float(val)
            if not math.isfinite(fval):
                out[idx] = ""
            elif fval == 1.0:
                out[idx] = "sense"
            elif fval in {0.0, -1.0}:
                out[idx] = "antisense"
            else:
                out[idx] = ""
        else:
            norm = str(val).strip().lower()
            if norm in _SENSE_TRUE_STRINGS:
                out[idx] = "sense"
            elif norm in _SENSE_FALSE_STRINGS:
                out[idx] = "antisense"
            else:
                out[idx] = ""
    return out


def _stable_group_mean(vals: np.ndarray) -> float:
    """Return exact scalar when all values are equal, avoiding floating-point sum/N drift."""
    if vals.size > 0 and bool(np.all(vals == vals[0])):
        return float(vals[0])
    return float(np.mean(vals))


def _aggregate_feature_groups(
    y_true_2d: np.ndarray,
    y_pred_2d: np.ndarray,
    y_base_2d: np.ndarray | None,
    group_series: list[Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, list[str]]:
    """Aggregate finite target values and predictions per valid `group_col` ID."""
    grouped_indices: dict[str, list[int]] = {}
    for idx, raw in enumerate(group_series):
        gid = is_valid_group_value(raw)
        if gid is not None:
            grouped_indices.setdefault(gid, []).append(idx)

    if not grouped_indices:
        empty = np.empty((0, y_true_2d.shape[1]), dtype=np.float64)
        return empty, empty, (empty if y_base_2d is not None else None), []

    n_groups = len(grouped_indices)
    n_targets = y_true_2d.shape[1]
    feat_true = np.full((n_groups, n_targets), np.nan, dtype=np.float64)
    feat_pred = np.full((n_groups, n_targets), np.nan, dtype=np.float64)
    feat_base = (
        np.full((n_groups, n_targets), np.nan, dtype=np.float64)
        if y_base_2d is not None
        else None
    )
    feat_ids: list[str] = []

    for g_idx, (gid, rows) in enumerate(grouped_indices.items()):
        feat_ids.append(gid)
        row_arr = np.asarray(rows, dtype=np.int64)
        for j in range(n_targets):
            yt_g = y_true_2d[row_arr, j]
            finite_mask = np.isfinite(yt_g)
            if np.any(finite_mask):
                sub_rows = row_arr[finite_mask]
                feat_true[g_idx, j] = _stable_group_mean(y_true_2d[sub_rows, j])
                feat_pred[g_idx, j] = _stable_group_mean(y_pred_2d[sub_rows, j])
                if feat_base is not None and y_base_2d is not None:
                    feat_base[g_idx, j] = _stable_group_mean(y_base_2d[sub_rows, j])
            else:
                feat_pred[g_idx, j] = _stable_group_mean(y_pred_2d[row_arr, j])
                if feat_base is not None and y_base_2d is not None:
                    feat_base[g_idx, j] = _stable_group_mean(y_base_2d[row_arr, j])

    return feat_true, feat_pred, feat_base, feat_ids


def _aggregate_allelic_deltas(
    y_true_2d: np.ndarray,
    y_pred_2d: np.ndarray,
    y_base_2d: np.ndarray | None,
    variant_series: list[Any],
    role_series: list[Any],
    group_series: list[Any] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, list[str], list[str]]:
    """Compute paired `alt - ref` ground-truth and predicted deltas per variant ID."""
    by_var: dict[str, dict[str, list[int]]] = {}
    var_cluster: dict[str, str] = {}
    for idx, (raw_var, raw_role) in enumerate(zip(variant_series, role_series, strict=True)):
        vid = is_valid_group_value(raw_var)
        role_raw = is_valid_group_value(raw_role)
        if vid is None or role_raw is None:
            continue
        role_low = role_raw.lower()
        if role_low in _REF_STRINGS:
            role = "ref"
        elif role_low in _ALT_STRINGS:
            role = "alt"
        else:
            continue
        bucket = by_var.setdefault(vid, {"ref": [], "alt": []})
        bucket[role].append(idx)
        if group_series is not None and vid not in var_cluster:
            gid = is_valid_group_value(group_series[idx])
            if gid is not None:
                var_cluster[vid] = gid

    paired_vars = [
        (vid, roles["ref"], roles["alt"])
        for vid, roles in by_var.items()
        if roles["ref"] and roles["alt"]
    ]
    n_targets = y_true_2d.shape[1]
    if not paired_vars:
        empty = np.empty((0, n_targets), dtype=np.float64)
        return empty, empty, (empty if y_base_2d is not None else None), [], []

    n_pairs = len(paired_vars)
    d_true = np.full((n_pairs, n_targets), np.nan, dtype=np.float64)
    d_pred = np.full((n_pairs, n_targets), np.nan, dtype=np.float64)
    d_base = (
        np.full((n_pairs, n_targets), np.nan, dtype=np.float64)
        if y_base_2d is not None
        else None
    )
    v_ids: list[str] = []
    clusters_out: list[str] = []

    for p_idx, (vid, ref_rows, alt_rows) in enumerate(paired_vars):
        v_ids.append(vid)
        clusters_out.append(var_cluster.get(vid, vid))
        ref_arr = np.asarray(ref_rows, dtype=np.int64)
        alt_arr = np.asarray(alt_rows, dtype=np.int64)
        for j in range(n_targets):
            yt_ref = y_true_2d[ref_arr, j]
            yt_alt = y_true_2d[alt_arr, j]
            ref_fin = np.isfinite(yt_ref)
            alt_fin = np.isfinite(yt_alt)
            if np.any(ref_fin) and np.any(alt_fin):
                sub_ref = ref_arr[ref_fin]
                sub_alt = alt_arr[alt_fin]
                d_true[p_idx, j] = float(
                    _stable_group_mean(y_true_2d[sub_alt, j])
                    - _stable_group_mean(y_true_2d[sub_ref, j])
                )
                d_pred[p_idx, j] = float(
                    _stable_group_mean(y_pred_2d[sub_alt, j])
                    - _stable_group_mean(y_pred_2d[sub_ref, j])
                )
                if d_base is not None and y_base_2d is not None:
                    d_base[p_idx, j] = float(
                        _stable_group_mean(y_base_2d[sub_alt, j])
                        - _stable_group_mean(y_base_2d[sub_ref, j])
                    )
            else:
                d_pred[p_idx, j] = float(
                    _stable_group_mean(y_pred_2d[alt_arr, j])
                    - _stable_group_mean(y_pred_2d[ref_arr, j])
                )
                if d_base is not None and y_base_2d is not None:
                    d_base[p_idx, j] = float(
                        _stable_group_mean(y_base_2d[alt_arr, j])
                        - _stable_group_mean(y_base_2d[ref_arr, j])
                    )

    return d_true, d_pred, d_base, v_ids, clusters_out


def compute_rc_consistency(
    preds_fwd: Path | pd.DataFrame,
    preds_rc: Path | pd.DataFrame,
    *,
    target_cols: list[str],
) -> dict[str, Any]:
    """Evaluate reverse-complement consistency between `f(x)` and `f(rc(x))`."""
    fwd_df = load_table(preds_fwd) if isinstance(preds_fwd, Path) else preds_fwd.copy()
    rc_df = load_table(preds_rc) if isinstance(preds_rc, Path) else preds_rc.copy()

    y_rc, rc_non_finite = load_and_align_predictions(fwd_df, rc_df, target_cols)
    y_fwd = fwd_df[target_cols].to_numpy(dtype=np.float64)
    fwd_non_finite = bool(not np.all(np.isfinite(y_fwd)))
    if rc_non_finite or fwd_non_finite:
        return {
            "pearson_r": None,
            "spearman_r": None,
            "rmse": None,
            "mae": None,
            "n_rows": len(fwd_df),
            "non_finite": True,
        }

    summary, per_target = compute_axis_metrics(y_fwd, y_rc, target_cols)
    return {
        "pearson_r": summary["pearson_r"],
        "spearman_r": summary["spearman_r"],
        "rmse": summary["rmse"],
        "mae": summary["mae"],
        "n_rows": summary["n_rows"],
        "per_target": {
            col: {
                "pearson_r": vals["pearson_r"],
                "spearman_r": vals["spearman_r"],
                "rmse": vals["rmse"],
                "mae": vals["mae"],
            }
            for col, vals in per_target.items()
        },
        "non_finite": False,
    }


def _compute_multitarget_calibration(
    y_true_2d: np.ndarray,
    y_pred_2d: np.ndarray,
    target_cols: list[str],
    *,
    n_bins: int = 10,
) -> dict[str, Any]:
    per_target = {
        col: calibration_summary(y_true_2d[:, j], y_pred_2d[:, j], n_bins=n_bins)
        for j, col in enumerate(target_cols)
    }
    if len(target_cols) == 1:
        single = dict(per_target[target_cols[0]])
        single["per_target"] = per_target
        return single

    valid_cals = [c for c in per_target.values() if c["n_samples"] > 0]
    if not valid_cals:
        empty = calibration_summary(np.empty(0), np.empty(0), n_bins=n_bins)
        empty["per_target"] = per_target
        return empty

    def _macro_field(field: str) -> float | None:
        vals = [safe_finite_float(c[field]) for c in valid_cals]
        finite_vals = [v for v in vals if v is not None]
        return float(np.mean(finite_vals)) if finite_vals else None

    min_bin_count = min(len(c["bins"]) for c in valid_cals)
    macro_bins: list[dict[str, Any]] = []
    for b_idx in range(min_bin_count):
        b_list = [c["bins"][b_idx] for c in valid_cals]
        macro_bins.append(
            {
                "bin": b_idx,
                "count": int(sum(b["count"] for b in b_list)),
                "pred_min": float(np.mean([b["pred_min"] for b in b_list])),
                "pred_max": float(np.mean([b["pred_max"] for b in b_list])),
                "pred_mean": float(np.mean([b["pred_mean"] for b in b_list])),
                "true_mean": float(np.mean([b["true_mean"] for b in b_list])),
                "bias": float(np.mean([b["bias"] for b in b_list])),
            }
        )

    return {
        "n_samples": int(sum(c["n_samples"] for c in valid_cals)),
        "n_bins": len(macro_bins),
        "slope": _macro_field("slope"),
        "intercept": _macro_field("intercept"),
        "mean_bias": _macro_field("mean_bias"),
        "mean_abs_bin_bias": _macro_field("mean_abs_bin_bias"),
        "max_abs_bin_bias": _macro_field("max_abs_bin_bias"),
        "bins": macro_bins,
        "per_target": per_target,
    }


def _extract_metric_from_axes(
    primary_metric: str,
    axes: Mapping[str, Mapping[str, Any]],
) -> float | None:
    if "." not in primary_metric:
        return None
    axis, stat = primary_metric.split(".", 1)
    axis_map = axes.get(axis)
    if not isinstance(axis_map, Mapping):
        return None
    return safe_finite_float(axis_map.get(stat))


def _resolve_clusters(
    val_labels: pd.DataFrame,
    config: Seq2FunctionConfig,
) -> list[Any] | None:
    for col in (config.group_col, config.chrom_col):
        if col is not None and col in val_labels.columns:
            raw = val_labels[col].tolist()
            if any(is_valid_group_value(v) is not None for v in raw):
                return raw
    return None


@dataclass
class _AxesBundle:
    axes: dict[str, Any]
    per_target: dict[str, dict[str, Any]]
    strand_labels: np.ndarray | None
    feat_true: np.ndarray
    feat_pred: np.ndarray
    feat_base: np.ndarray | None
    feat_ids: list[str]
    d_true: np.ndarray
    d_pred: np.ndarray
    d_base: np.ndarray | None
    var_clusters: list[str]


def _compute_axes_bundle(
    val_labels: pd.DataFrame,
    y_true_2d: np.ndarray,
    y_pred_2d: np.ndarray,
    target_cols: list[str],
    config: Seq2FunctionConfig,
    *,
    y_base_2d: np.ndarray | None = None,
) -> _AxesBundle:
    frag_all, frag_all_pt = compute_axis_metrics(y_true_2d, y_pred_2d, target_cols)

    frag_sense: dict[str, Any] | None = None
    frag_antisense: dict[str, Any] | None = None
    strand_labels: np.ndarray | None = None
    if config.strand_col and config.strand_col in val_labels.columns:
        strand_labels = _classify_strand(val_labels[config.strand_col].tolist())
        sense_mask = strand_labels == "sense"
        anti_mask = strand_labels == "antisense"
        if np.any(sense_mask):
            frag_sense, _ = compute_axis_metrics(
                y_true_2d[sense_mask], y_pred_2d[sense_mask], target_cols
            )
        if np.any(anti_mask):
            frag_antisense, _ = compute_axis_metrics(
                y_true_2d[anti_mask], y_pred_2d[anti_mask], target_cols
            )

    feat_all: dict[str, Any] | None = None
    feat_true = np.empty((0, len(target_cols)), dtype=np.float64)
    feat_pred = np.empty((0, len(target_cols)), dtype=np.float64)
    feat_base: np.ndarray | None = None
    feat_ids: list[str] = []
    if config.group_col and config.group_col in val_labels.columns:
        feat_true, feat_pred, feat_base, feat_ids = _aggregate_feature_groups(
            y_true_2d, y_pred_2d, y_base_2d, val_labels[config.group_col].tolist()
        )
        if feat_ids:
            feat_all, _ = compute_axis_metrics(feat_true, feat_pred, target_cols)

    allelic_delta: dict[str, Any] | None = None
    d_true = np.empty((0, len(target_cols)), dtype=np.float64)
    d_pred = np.empty((0, len(target_cols)), dtype=np.float64)
    d_base: np.ndarray | None = None
    var_clusters: list[str] = []
    if (
        config.allele_group_col
        and config.allele_role_col
        and config.allele_group_col in val_labels.columns
        and config.allele_role_col in val_labels.columns
    ):
        grp_col_vals = (
            val_labels[config.group_col].tolist()
            if config.group_col and config.group_col in val_labels.columns
            else None
        )
        d_true, d_pred, d_base, var_ids, var_clusters = _aggregate_allelic_deltas(
            y_true_2d,
            y_pred_2d,
            y_base_2d,
            val_labels[config.allele_group_col].tolist(),
            val_labels[config.allele_role_col].tolist(),
            grp_col_vals,
        )
        if var_ids:
            allelic_delta, _ = compute_axis_metrics(
                d_true, d_pred, target_cols, include_sign_accuracy=True
            )

    axes: dict[str, Any] = {
        "fragment_all": frag_all,
        "fragment_sense": frag_sense,
        "fragment_antisense": frag_antisense,
        "feature_all": feat_all,
        "allelic_delta": allelic_delta,
    }
    return _AxesBundle(
        axes=axes,
        per_target=frag_all_pt,
        strand_labels=strand_labels,
        feat_true=feat_true,
        feat_pred=feat_pred,
        feat_base=feat_base,
        feat_ids=feat_ids,
        d_true=d_true,
        d_pred=d_pred,
        d_base=d_base,
        var_clusters=var_clusters,
    )


def compute_seq2function_trivial_floor(
    prepared: PreparedSplitFiles,
    *,
    primary_metric: str | None = None,
    task_config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute the no-parameter constant-mean trivial baseline floor across all axes."""
    metric = primary_metric or "fragment_all.pearson_r"
    higher_is_better = resolve_seq2function_metric_direction(metric)

    merged_cfg: dict[str, Any] = {}
    if isinstance(prepared.metadata.get("column_mapping"), Mapping):
        merged_cfg.update(prepared.metadata["column_mapping"])
    if task_config:
        merged_cfg.update(dict(task_config))
    config = Seq2FunctionConfig.from_mapping(merged_cfg)

    train_df = pd.read_parquet(prepared.train_path)
    val_labels = pd.read_parquet(prepared.val_labels_path)
    target_cols = prepared.target_columns

    constants: list[float] = []
    for col in target_cols:
        vals = train_df[col].to_numpy(dtype=np.float64)
        fin = vals[np.isfinite(vals)]
        constants.append(float(np.mean(fin)) if fin.size > 0 else 0.0)

    y_true_2d = val_labels[target_cols].to_numpy(dtype=np.float64)
    y_const_2d = np.column_stack(
        [np.full(len(val_labels), constants[j], dtype=np.float64) for j in range(len(target_cols))]
    )
    bundle = _compute_axes_bundle(
        val_labels, y_true_2d, y_const_2d, target_cols, config, y_base_2d=None
    )
    cal = _compute_multitarget_calibration(y_true_2d, y_const_2d, target_cols, n_bins=10)
    lookup_axes: dict[str, Any] = {
        **bundle.axes,
        "calibration": cal,
    }

    axis_name, stat_name = metric.split(".", 1) if "." in metric else ("fragment_all", metric)
    raw_score = _extract_metric_from_axes(metric, lookup_axes)
    if axis_name == "calibration" or stat_name in {"rmse", "mae", "r2", "sign_accuracy"}:
        score = raw_score if raw_score is not None else 0.0
    else:
        score = 0.0

    return sanitize_json_numbers(
        {
            "primary_metric": metric,
            "higher_is_better": higher_is_better,
            "primary_score": score,
            "constant_values": dict(zip(target_cols, constants, strict=True)),
            "metrics": bundle.axes["fragment_all"],
            "axes": bundle.axes,
        }
    )


def evaluate_seq2function(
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
    """Evaluate predictions against sealed validation labels on all seq2function axes."""
    metric = primary_metric or "fragment_all.pearson_r"
    higher_is_better = resolve_seq2function_metric_direction(metric)

    merged_cfg: dict[str, Any] = {}
    if isinstance(prepared.metadata.get("column_mapping"), Mapping):
        merged_cfg.update(prepared.metadata["column_mapping"])
    if task_config:
        merged_cfg.update(dict(task_config))
    config = Seq2FunctionConfig.from_mapping(merged_cfg)

    val_labels = pd.read_parquet(prepared.val_labels_path)
    target_cols = prepared.target_columns
    y_true_2d = val_labels[target_cols].to_numpy(dtype=np.float64)
    y_pred_2d, has_non_finite = load_and_align_predictions(
        val_labels, predictions_path, target_cols
    )

    audit_flags: list[str] = []
    if has_non_finite:
        audit_flags.append("non_finite_predictions")
        return EvalReport(
            primary_metric=metric,
            higher_is_better=higher_is_better,
            primary_score=None,
            secondary_metrics={},
            bootstrap_ci=None,
            sbs_score=None,
            calibration={},
            audit_flags=audit_flags,
            n_eval=len(val_labels),
            metadata={"target_columns": target_cols},
        )

    if y_pred_2d.shape[0] > 0 and any(
        _is_constant_array(y_pred_2d[:, j]) for j in range(len(target_cols))
    ):
        audit_flags.append("constant_predictions")

    y_base_2d: np.ndarray | None = None
    if baseline_predictions_path is not None:
        y_base_2d, base_non_finite = load_and_align_predictions(
            val_labels, baseline_predictions_path, target_cols
        )
        if base_non_finite:
            audit_flags.append("non_finite_baseline_predictions")
            y_base_2d = None

    bundle = _compute_axes_bundle(
        val_labels, y_true_2d, y_pred_2d, target_cols, config, y_base_2d=y_base_2d
    )

    # rc_consistency
    rc_summary: dict[str, Any] | None = None
    if rc_predictions_path is not None:
        rc_summary = compute_rc_consistency(
            predictions_path, rc_predictions_path, target_cols=target_cols
        )
        if rc_summary.get("non_finite"):
            audit_flags.append("non_finite_rc_predictions")

    # calibration
    cal = _compute_multitarget_calibration(y_true_2d, y_pred_2d, target_cols, n_bins=10)

    axes: dict[str, Any] = {
        **bundle.axes,
        "rc_consistency": rc_summary,
        "per_target": bundle.per_target,
    }
    lookup_axes: dict[str, Any] = {
        **axes,
        "calibration": cal,
    }

    primary_score = _extract_metric_from_axes(metric, lookup_axes)

    # Clustered paired bootstrap on the exact configured primary_metric
    bootstrap_ci: dict[str, Any] | None = None
    if y_base_2d is not None and "." in metric:
        axis_name, stat_name = metric.split(".", 1)
        stat_fn = sign_accuracy if stat_name == "sign_accuracy" else _STAT_FUNCTIONS.get(stat_name)
        if stat_fn is not None:
            def _boot_fn(
                yt_b: np.ndarray,
                yp_b: np.ndarray,
                fn: Callable[[np.ndarray, np.ndarray], float | None] = stat_fn,
            ) -> float | None:
                val, _ = _macro_stat(yt_b, yp_b, fn)
                return val

            raw_clusters = _resolve_clusters(val_labels, config)
            if axis_name == "fragment_all":
                b_res = clustered_paired_bootstrap(
                    y_true_2d,
                    y_pred_2d,
                    y_base_2d,
                    raw_clusters,
                    _boot_fn,
                    n_resamples=n_resamples,
                    seed=seed,
                )
                bootstrap_ci = b_res.model_dump(mode="json")
            elif (
                axis_name in {"fragment_sense", "fragment_antisense"}
                and bundle.strand_labels is not None
            ):
                target_label = "sense" if axis_name == "fragment_sense" else "antisense"
                mask = bundle.strand_labels == target_label
                sub_clusters = (
                    [c for c, keep in zip(raw_clusters, mask.tolist(), strict=True) if keep]
                    if raw_clusters is not None
                    else None
                )
                b_res = clustered_paired_bootstrap(
                    y_true_2d[mask],
                    y_pred_2d[mask],
                    y_base_2d[mask],
                    sub_clusters,
                    _boot_fn,
                    n_resamples=n_resamples,
                    seed=seed,
                )
                bootstrap_ci = b_res.model_dump(mode="json")
            elif axis_name == "feature_all" and bundle.feat_base is not None and bundle.feat_ids:
                b_res = clustered_paired_bootstrap(
                    bundle.feat_true,
                    bundle.feat_pred,
                    bundle.feat_base,
                    bundle.feat_ids,
                    _boot_fn,
                    n_resamples=n_resamples,
                    seed=seed,
                )
                bootstrap_ci = b_res.model_dump(mode="json")
            elif (
                axis_name == "allelic_delta"
                and bundle.d_base is not None
                and bundle.var_clusters
            ):
                b_res = clustered_paired_bootstrap(
                    bundle.d_true,
                    bundle.d_pred,
                    bundle.d_base,
                    bundle.var_clusters,
                    _boot_fn,
                    n_resamples=n_resamples,
                    seed=seed,
                )
                bootstrap_ci = b_res.model_dump(mode="json")

    # 8. Direction-safe SBS
    sbs_score: float | None = None
    if primary_score is not None and trivial_score is not None and reference_score is not None:
        sbs_score = compute_sbs(
            primary_score,
            trivial=trivial_score,
            reference=reference_score,
            higher_is_better=higher_is_better,
        )
        if sbs_score is None:
            audit_flags.append("degenerate_sbs_reference")

    return EvalReport(
        primary_metric=metric,
        higher_is_better=higher_is_better,
        primary_score=primary_score,
        secondary_metrics=sanitize_json_numbers(axes),
        bootstrap_ci=sanitize_json_numbers(bootstrap_ci) if bootstrap_ci is not None else None,
        sbs_score=safe_finite_float(sbs_score),
        calibration=sanitize_json_numbers(cal),
        audit_flags=audit_flags,
        n_eval=len(val_labels),
        metadata={"target_columns": target_cols},
    )


__all__ = [
    "METRIC_DIRECTIONS",
    "compute_axis_metrics",
    "compute_rc_consistency",
    "compute_seq2function_trivial_floor",
    "evaluate_seq2function",
    "load_and_align_predictions",
    "resolve_seq2function_metric_direction",
    "sign_accuracy",
    "spearman_inf_safe",
]
