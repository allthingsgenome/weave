"""Numerically stable statistical primitives, bootstrap, SBS, calibration, and gating."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from pydantic import BaseModel, ConfigDict, Field
from scipy.stats import rankdata

_MISSING_CLUSTER_STRINGS = frozenset({"", "nan", "none", "null", "na", "<na>", "nat"})


class BootstrapResult(BaseModel):
    """Summary of a clustered paired bootstrap comparison (`pred_new - pred_base`)."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    point_new: float | None = None
    point_base: float | None = None
    delta: float | None = None
    boot_mean: float | None = None
    boot_std: float | None = None
    ci_low: float | None = None
    ci_high: float | None = None
    ci_level: float = Field(default=0.95, gt=0.0, lt=1.0)
    p_two_sided: float | None = None
    n_clusters: int = Field(ge=0)
    n_rows: int = Field(ge=0)
    n_resamples: int = Field(ge=0)
    n_valid_resamples: int = Field(ge=0)


def safe_finite_float(value: Any) -> float | None:
    """Convert numeric scalar to finite `float`, returning `None` for `None`/`NaN`/`±inf`."""
    if value is None:
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(out):
        return None
    return out


def is_valid_group_value(value: Any) -> str | None:
    """Return canonical non-empty group ID string, or `None` for missing/`NaN`/empty values."""
    if value is None or value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        fval = float(value)
        if not math.isfinite(fval):
            return None
        if fval.is_integer():
            return str(int(fval))
        return str(fval)
    if isinstance(value, bytes):
        text = value.decode("utf-8", errors="replace").strip()
    else:
        try:
            na_flag = pd.isna(value)
        except (TypeError, ValueError):
            na_flag = False
        if isinstance(na_flag, (bool, np.bool_)) and bool(na_flag):
            return None
        text = str(value).strip()
    if text.lower() in _MISSING_CLUSTER_STRINGS:
        return None
    return text


def normalize_cluster_ids(
    clusters: Iterable[Any] | None,
    n_rows: int | None = None,
) -> list[str]:
    """Normalize cluster IDs, mapping any missing/`NaN`/empty entry to a unique per-row ID."""
    if clusters is None:
        if n_rows is None:
            raise ValueError("n_rows must be provided when clusters is None")
        return [f"__row_{i}" for i in range(n_rows)]

    raw_list = list(clusters)
    if n_rows is not None and len(raw_list) != n_rows:
        raise ValueError(
            f"clusters length ({len(raw_list)}) does not match n_rows ({n_rows})"
        )

    parsed: list[str | None] = [is_valid_group_value(val) for val in raw_list]
    valid_set = {val for val in parsed if val is not None}

    out: list[str] = []
    for idx, val in enumerate(parsed):
        if val is not None:
            out.append(val)
            continue
        candidate = f"__row_{idx}"
        while candidate in valid_set:
            candidate = f"{candidate}_missing"
        valid_set.add(candidate)
        out.append(candidate)
    return out


def _as_finite_pair(y_true: ArrayLike, y_pred: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    yp = np.asarray(y_pred, dtype=np.float64).ravel()
    if yt.shape != yp.shape:
        raise ValueError(f"Shape mismatch: y_true {yt.shape} vs y_pred {yp.shape}")
    mask = np.isfinite(yt) & np.isfinite(yp)
    return yt[mask], yp[mask]


def _is_constant_array(arr: np.ndarray) -> bool:
    """Return True if 1D array is empty or constant within floating-point rounding tolerance."""
    if arr.size == 0:
        return True
    if bool(np.all(arr == arr[0])):
        return True
    if np.all(np.isfinite(arr)):
        scale = float(np.max(np.abs(arr)))
        if scale == 0.0:
            return True
        return float(np.ptp(arr)) <= 1e-12 * scale
    return False


def pearson_r(y_true: ArrayLike, y_pred: ArrayLike) -> float | None:
    """Centered and scaled Pearson correlation over finite pairs (no uncentered moments)."""
    yt, yp = _as_finite_pair(y_true, y_pred)
    if yt.size < 2 or _is_constant_array(yt) or _is_constant_array(yp):
        return None
    yt_c = yt - np.mean(yt)
    yp_c = yp - np.mean(yp)
    yt_scale = float(np.max(np.abs(yt_c)))
    yp_scale = float(np.max(np.abs(yp_c)))
    if yt_scale == 0.0 or yp_scale == 0.0:
        return None
    yt_s = yt_c / yt_scale
    yp_s = yp_c / yp_scale
    denom = float(np.linalg.norm(yt_s) * np.linalg.norm(yp_s))
    if denom == 0.0:
        return None
    corr = float(np.clip(np.dot(yt_s, yp_s) / denom, -1.0, 1.0))
    return corr if math.isfinite(corr) else None


def spearman_r(y_true: ArrayLike, y_pred: ArrayLike) -> float | None:
    """Spearman rank correlation over strictly finite pairs."""
    yt, yp = _as_finite_pair(y_true, y_pred)
    if yt.size < 2 or _is_constant_array(yt) or _is_constant_array(yp):
        return None
    ry = rankdata(yt, method="average")
    rp = rankdata(yp, method="average")
    return pearson_r(ry, rp)


def _rank_inf_safe(values: np.ndarray) -> np.ndarray:
    """Compute average-tie ranks with exact ordering `-inf < finite < +inf` (no NaN)."""
    n = int(values.size)
    ranks = np.empty(n, dtype=np.float64)
    neg_mask = values == -np.inf
    pos_mask = values == np.inf
    fin_mask = ~(neg_mask | pos_mask)

    n_neg = int(np.count_nonzero(neg_mask))
    n_fin = int(np.count_nonzero(fin_mask))
    n_pos = int(np.count_nonzero(pos_mask))

    if n_neg > 0:
        ranks[neg_mask] = 0.5 * (1.0 + n_neg)
    if n_fin > 0:
        ranks[fin_mask] = rankdata(values[fin_mask], method="average") + float(n_neg)
    if n_pos > 0:
        ranks[pos_mask] = float(n_neg + n_fin) + 0.5 * (1.0 + n_pos)
    return ranks


def spearman_inf_safe(y_true: ArrayLike, y_pred: ArrayLike) -> float | None:
    """Spearman rank correlation ranking `-inf < finite < +inf` while masking `NaN`."""
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    yp = np.asarray(y_pred, dtype=np.float64).ravel()
    if yt.shape != yp.shape:
        raise ValueError(f"Shape mismatch: y_true {yt.shape} vs y_pred {yp.shape}")
    mask = (~np.isnan(yt)) & (~np.isnan(yp))
    yt_valid = yt[mask]
    yp_valid = yp[mask]
    if yt_valid.size < 2 or _is_constant_array(yt_valid) or _is_constant_array(yp_valid):
        return None
    ry = _rank_inf_safe(yt_valid)
    rp = _rank_inf_safe(yp_valid)
    return pearson_r(ry, rp)


def r2_score(y_true: ArrayLike, y_pred: ArrayLike) -> float | None:
    """Centered coefficient of determination $R^2$ over finite pairs."""
    yt, yp = _as_finite_pair(y_true, y_pred)
    if yt.size < 2 or _is_constant_array(yt):
        return None
    yt_c = yt - np.mean(yt)
    sst = float(np.dot(yt_c, yt_c))
    if sst == 0.0:
        return None
    err = yt - yp
    sse = float(np.dot(err, err))
    score = float(1.0 - sse / sst)
    return score if math.isfinite(score) else None


def rmse(y_true: ArrayLike, y_pred: ArrayLike) -> float | None:
    """Root mean squared error over finite pairs (diff-first for offset stability)."""
    yt, yp = _as_finite_pair(y_true, y_pred)
    if yt.size < 1:
        return None
    err = yt - yp
    val = float(np.sqrt(np.mean(err * err)))
    return val if math.isfinite(val) else None


def mae(y_true: ArrayLike, y_pred: ArrayLike) -> float | None:
    """Mean absolute error over finite pairs."""
    yt, yp = _as_finite_pair(y_true, y_pred)
    if yt.size < 1:
        return None
    val = float(np.mean(np.abs(yt - yp)))
    return val if math.isfinite(val) else None


def clustered_paired_bootstrap(
    y_true: ArrayLike,
    pred_new: ArrayLike,
    pred_base: ArrayLike,
    clusters: Sequence[Any] | Iterable[Any] | None,
    metric_fn: Callable[[np.ndarray, np.ndarray], float | None],
    *,
    n_resamples: int = 5000,
    seed: int = 42,
    ci_level: float = 0.95,
) -> BootstrapResult:
    """Run a clustered paired bootstrap over `metric_fn(y_true, pred)` for `new - base`."""
    if not (0.0 < ci_level < 1.0):
        raise ValueError(f"ci_level must be in (0, 1), got {ci_level}")
    if n_resamples < 0:
        raise ValueError(f"n_resamples must be >= 0, got {n_resamples}")

    yt = np.asarray(y_true, dtype=np.float64)
    pn = np.asarray(pred_new, dtype=np.float64)
    pb = np.asarray(pred_base, dtype=np.float64)
    if yt.shape[0] != pn.shape[0] or yt.shape[0] != pb.shape[0]:
        raise ValueError(
            f"Row count mismatch: y_true={yt.shape[0]}, "
            f"pred_new={pn.shape[0]}, pred_base={pb.shape[0]}"
        )
    if yt.shape != pn.shape or yt.shape != pb.shape:
        raise ValueError(
            f"Shape mismatch: y_true={yt.shape}, pred_new={pn.shape}, pred_base={pb.shape}"
        )

    n_rows = int(yt.shape[0])
    norm_clusters = normalize_cluster_ids(clusters, n_rows=n_rows)

    if n_rows == 0:
        return BootstrapResult(
            ci_level=ci_level,
            n_clusters=0,
            n_rows=0,
            n_resamples=n_resamples,
            n_valid_resamples=0,
        )

    point_new = safe_finite_float(metric_fn(yt, pn))
    point_base = safe_finite_float(metric_fn(yt, pb))
    delta = (
        float(point_new - point_base)
        if (point_new is not None and point_base is not None)
        else None
    )

    _, cluster_codes = np.unique(np.asarray(norm_clusters, dtype=object), return_inverse=True)
    n_clusters = int(cluster_codes.max()) + 1

    if n_clusters < 2 or n_resamples == 0 or delta is None:
        return BootstrapResult(
            point_new=point_new,
            point_base=point_base,
            delta=delta,
            ci_level=ci_level,
            n_clusters=n_clusters,
            n_rows=n_rows,
            n_resamples=n_resamples,
            n_valid_resamples=0,
        )

    order = np.argsort(cluster_codes, kind="mergesort")
    counts = np.bincount(cluster_codes, minlength=n_clusters)
    starts = np.empty(n_clusters, dtype=np.int64)
    starts[0] = 0
    starts[1:] = np.cumsum(counts[:-1])
    all_singletons = bool(np.all(counts == 1))

    rng = np.random.default_rng(seed)
    deltas: list[float] = []
    for _ in range(n_resamples):
        if all_singletons:
            row_idx = rng.integers(0, n_rows, size=n_rows)
        else:
            sampled = rng.integers(0, n_clusters, size=n_clusters)
            lens = counts[sampled]
            total = int(lens.sum())
            group_offsets = np.cumsum(lens) - lens
            pos_in_group = np.arange(total, dtype=np.int64) - np.repeat(group_offsets, lens)
            gather_pos = np.repeat(starts[sampled], lens) + pos_in_group
            row_idx = order[gather_pos]

        s_new = safe_finite_float(metric_fn(yt[row_idx], pn[row_idx]))
        s_base = safe_finite_float(metric_fn(yt[row_idx], pb[row_idx]))
        if s_new is not None and s_base is not None:
            diff = float(s_new - s_base)
            if math.isfinite(diff):
                deltas.append(diff)

    n_valid = len(deltas)
    if n_valid == 0:
        return BootstrapResult(
            point_new=point_new,
            point_base=point_base,
            delta=delta,
            ci_level=ci_level,
            n_clusters=n_clusters,
            n_rows=n_rows,
            n_resamples=n_resamples,
            n_valid_resamples=0,
        )

    delta_arr = np.asarray(deltas, dtype=np.float64)
    alpha = (1.0 - ci_level) / 2.0
    ci_low = float(np.quantile(delta_arr, alpha))
    ci_high = float(np.quantile(delta_arr, 1.0 - alpha))
    p_le = (float(np.sum(delta_arr <= 0.0)) + 1.0) / (n_valid + 1.0)
    p_ge = (float(np.sum(delta_arr >= 0.0)) + 1.0) / (n_valid + 1.0)
    p_two_sided = float(min(1.0, 2.0 * min(p_le, p_ge)))

    return BootstrapResult(
        point_new=point_new,
        point_base=point_base,
        delta=delta,
        boot_mean=float(np.mean(delta_arr)),
        boot_std=(
            0.0
            if (n_valid <= 1 or _is_constant_array(delta_arr))
            else float(np.std(delta_arr, ddof=1))
        ),
        ci_low=ci_low,
        ci_high=ci_high,
        ci_level=ci_level,
        p_two_sided=p_two_sided,
        n_clusters=n_clusters,
        n_rows=n_rows,
        n_resamples=n_resamples,
        n_valid_resamples=n_valid,
    )


def compute_sbs(
    score: float,
    trivial: float,
    reference: float,
    *,
    higher_is_better: bool,
) -> float | None:
    """Compute direction-safe Scaled Benchmark Score (SBS), returning `None` if degenerate."""
    s = safe_finite_float(score)
    t = safe_finite_float(trivial)
    r = safe_finite_float(reference)
    if s is None or t is None or r is None:
        return None
    denom = (r - t) if higher_is_better else (t - r)
    if denom <= 1e-12:
        return None
    numer = (s - t) if higher_is_better else (t - s)
    return float(numer / denom)


def calibration_summary(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    n_bins: int = 10,
) -> dict[str, Any]:
    """Compute centered OLS calibration slope/intercept and equal-count prediction bins."""
    if n_bins < 1:
        raise ValueError(f"n_bins must be >= 1, got {n_bins}")

    yt, yp = _as_finite_pair(y_true, y_pred)
    n_samples = int(yt.size)
    if n_samples == 0:
        return {
            "n_samples": 0,
            "n_bins": 0,
            "slope": None,
            "intercept": None,
            "mean_bias": None,
            "mean_abs_bin_bias": None,
            "max_abs_bin_bias": None,
            "bins": [],
        }

    x_mean = float(np.mean(yp))
    y_mean = float(np.mean(yt))
    if n_samples >= 2 and not _is_constant_array(yp):
        dx = yp - x_mean
        dy = yt - y_mean
        var_x = float(np.dot(dx, dx))
        if var_x > 0.0:
            slope_val = float(np.dot(dx, dy) / var_x)
            slope: float | None = slope_val
            intercept: float | None = float(y_mean - slope_val * x_mean)
        else:
            slope = None
            intercept = None
    else:
        slope = None
        intercept = None

    order = np.argsort(yp, kind="mergesort")
    actual_bins = min(n_bins, n_samples)
    bin_indices = np.array_split(order, actual_bins)

    bins: list[dict[str, Any]] = []
    abs_biases: list[float] = []
    for idx, b_idx in enumerate(bin_indices):
        pred_b = yp[b_idx]
        true_b = yt[b_idx]
        p_mean = float(np.mean(pred_b))
        t_mean = float(np.mean(true_b))
        bias = float(p_mean - t_mean)
        abs_biases.append(abs(bias))
        bins.append(
            {
                "bin": idx,
                "count": int(b_idx.size),
                "pred_min": float(np.min(pred_b)),
                "pred_max": float(np.max(pred_b)),
                "pred_mean": p_mean,
                "true_mean": t_mean,
                "bias": bias,
            }
        )

    return {
        "n_samples": n_samples,
        "n_bins": len(bins),
        "slope": slope,
        "intercept": intercept,
        "mean_bias": float(x_mean - y_mean),
        "mean_abs_bin_bias": float(np.mean(abs_biases)),
        "max_abs_bin_bias": float(np.max(abs_biases)),
        "bins": bins,
    }


def apply_ladder_feedback(
    score: float | None,
    best_score: float | None,
    *,
    step: float,
    higher_is_better: bool,
) -> tuple[bool, float | None]:
    """Gate validation feedback using Blum-Hardt Ladder improvement step."""
    step_val = safe_finite_float(step)
    if step_val is None or step_val < 0.0:
        raise ValueError(f"step must be finite and >= 0, got {step!r}")
    s = safe_finite_float(score)
    if s is None:
        return (False, None)
    b = safe_finite_float(best_score)
    if b is None:
        return (True, s)
    improvement = (s - b) if higher_is_better else (b - s)
    tol = 1e-12 * max(1.0, abs(s), abs(b), abs(step_val))
    if improvement + tol >= step_val:
        return (True, s)
    return (False, None)


@dataclass
class ThresholdoutState:
    """Mutable Sparse Vector Technique state for Thresholdout feedback queries."""

    gamma: float | None = None
    above_threshold_count: int = 0
    max_above_threshold_queries: int | None = None


def apply_thresholdout_feedback(
    oof_score: float,
    val_score: float,
    *,
    threshold: float = 0.02,
    sigma: float = 0.01,
    rng: np.random.Generator,
    state: ThresholdoutState | None = None,
) -> tuple[float, bool]:
    """Apply Thresholdout gating with calibrated Laplace noise (`gamma`, `eta`, `xi`)."""
    oof = safe_finite_float(oof_score)
    val = safe_finite_float(val_score)
    thresh = safe_finite_float(threshold)
    sig = safe_finite_float(sigma)
    if oof is None or val is None:
        raise ValueError("oof_score and val_score must be finite floats")
    if thresh is None or thresh < 0.0:
        raise ValueError(f"threshold must be finite and >= 0, got {threshold!r}")
    if sig is None or sig < 0.0:
        raise ValueError(f"sigma must be finite and >= 0, got {sigma!r}")

    if (
        state is not None
        and state.max_above_threshold_queries is not None
        and state.above_threshold_count >= state.max_above_threshold_queries
    ):
        raise ValueError(
            "Thresholdout above-threshold query budget exhausted "
            f"({state.above_threshold_count}/{state.max_above_threshold_queries})"
        )

    if sig == 0.0:
        gamma = 0.0
        eta = 0.0
        xi = 0.0
    else:
        if state is not None:
            if state.gamma is None:
                state.gamma = float(rng.laplace(0.0, 2.0 * sig))
            gamma = float(state.gamma)
        else:
            gamma = float(rng.laplace(0.0, 2.0 * sig))
        eta = float(rng.laplace(0.0, 4.0 * sig))
        xi = float(rng.laplace(0.0, 4.0 * sig))

    if abs(oof - val) <= thresh + gamma + xi:
        return (oof, False)

    if state is not None:
        state.above_threshold_count += 1
        state.gamma = None
    return (float(val + eta), True)


__all__ = [
    "BootstrapResult",
    "ThresholdoutState",
    "apply_ladder_feedback",
    "apply_thresholdout_feedback",
    "calibration_summary",
    "clustered_paired_bootstrap",
    "compute_sbs",
    "is_valid_group_value",
    "mae",
    "normalize_cluster_ids",
    "pearson_r",
    "r2_score",
    "rmse",
    "safe_finite_float",
    "spearman_inf_safe",
    "spearman_r",
]
