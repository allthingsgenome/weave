"""Zone 1 bounded-memory error-residual signatures and behavioral diversity metrics."""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from weave.tasks.base import (
    SIGNATURE_MAX_SAMPLE,
    SIGNATURE_NUM_BINS,
    STREAMING_CHUNK_SIZE,
    compute_streaming_error_signature,
    load_error_signature_npz,
    save_error_signature_npz,
)
from weave.tasks.stats import pearson_r, safe_finite_float

CHUNK_SIZE: int = STREAMING_CHUNK_SIZE
MAX_SAMPLE: int = SIGNATURE_MAX_SAMPLE
NUM_BINS: int = SIGNATURE_NUM_BINS


def _iter_array_chunks(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    active_mask: np.ndarray | None,
    chunk_size: int,
) -> Iterator[tuple[np.ndarray, np.ndarray, np.ndarray | None]]:
    yt_flat = y_true.ravel()
    yp_flat = y_pred.ravel()
    if yt_flat.shape != yp_flat.shape:
        raise ValueError(f"Shape mismatch: y_true {y_true.shape} vs y_pred {y_pred.shape}")
    total = int(yt_flat.size)
    if total == 0:
        return

    if active_mask is not None:
        if active_mask.shape == y_true.shape:
            m_flat = active_mask.ravel()
            for start in range(0, total, chunk_size):
                end = min(start + chunk_size, total)
                yield yt_flat[start:end], yp_flat[start:end], m_flat[start:end]
            return
        if y_true.ndim == 2 and active_mask.shape == (y_true.shape[1],):
            n_tracks, track_len = y_true.shape
            m_1d = active_mask.ravel()
            for t in range(n_tracks):
                t_off = t * track_len
                for start in range(0, track_len, chunk_size):
                    end = min(start + chunk_size, track_len)
                    yield (
                        yt_flat[t_off + start : t_off + end],
                        yp_flat[t_off + start : t_off + end],
                        m_1d[start:end],
                    )
            return
        bcast = np.broadcast_to(np.asarray(active_mask, dtype=bool), y_true.shape)
        m_flat = bcast.ravel()
        for start in range(0, total, chunk_size):
            end = min(start + chunk_size, total)
            yield yt_flat[start:end], yp_flat[start:end], m_flat[start:end]
        return

    for start in range(0, total, chunk_size):
        end = min(start + chunk_size, total)
        yield yt_flat[start:end], yp_flat[start:end], None


def build_streaming_error_signature(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    active_mask: np.ndarray | None = None,
    chunk_size: int = CHUNK_SIZE,
    max_sample: int = MAX_SAMPLE,
    num_bins: int = NUM_BINS,
) -> dict[str, Any]:
    """Build an error-residual signature (`e = y_pred - y_true`) in bounded chunked RAM."""
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")
    yt_arr = np.asarray(y_true)
    yp_arr = np.asarray(y_pred)
    if yt_arr.shape != yp_arr.shape:
        raise ValueError(f"Shape mismatch: y_true {yt_arr.shape} vs y_pred {yp_arr.shape}")
    mask_arr = np.asarray(active_mask, dtype=bool) if active_mask is not None else None
    total = int(yt_arr.size)

    def _factory() -> Iterator[tuple[np.ndarray, np.ndarray, np.ndarray | None]]:
        return _iter_array_chunks(
            yt_arr,
            yp_arr,
            active_mask=mask_arr,
            chunk_size=chunk_size,
        )

    return compute_streaming_error_signature(
        _factory,
        known_total_elems=total,
        has_mask=mask_arr is not None,
        max_sample=max_sample,
        num_bins=num_bins,
    )


def save_error_signature(path: Path, signature: Mapping[str, Any]) -> Path:
    """Atomically save `error_signature.npz` (`mode=0o444`, symlink-checked)."""
    return save_error_signature_npz(path, signature)


def load_error_signature(path: Path) -> dict[str, Any]:
    """Load and validate an `error_signature.npz` (`O_NOFOLLOW`, `allow_pickle=False`)."""
    return load_error_signature_npz(path)


def _signatures_compatible_n_active(
    sig_a: Mapping[str, Any],
    sig_b: Mapping[str, Any],
) -> bool:
    if "n_active" in sig_a and "n_active" in sig_b:
        na = int(np.asarray(sig_a["n_active"], dtype=np.int64).item())
        nb = int(np.asarray(sig_b["n_active"], dtype=np.int64).item())
        if na != nb:
            return False
    return True


def _weighted_pearson(x: np.ndarray, y: np.ndarray, w: np.ndarray) -> float | None:
    finite = np.isfinite(x) & np.isfinite(y) & np.isfinite(w) & (w > 0.0)
    if int(np.count_nonzero(finite)) < 2:
        return None
    xv = x[finite]
    yv = y[finite]
    wv = w[finite]
    w_sum = float(np.sum(wv))
    if w_sum <= 0.0:
        return None

    mx = float(np.sum(wv * xv) / w_sum)
    my = float(np.sum(wv * yv) / w_sum)
    dx = xv - mx
    dy = yv - my
    sx = float(np.max(np.abs(dx)))
    sy = float(np.max(np.abs(dy)))
    if sx == 0.0 or sy == 0.0:
        return None
    dxs = dx / sx
    dys = dy / sy
    vx = float(np.sum(wv * dxs * dxs))
    vy = float(np.sum(wv * dys * dys))
    denom = math.sqrt(vx * vy)
    if denom <= 0.0:
        return None
    corr = float(np.clip(float(np.sum(wv * dxs * dys)) / denom, -1.0, 1.0))
    return corr if math.isfinite(corr) else None


def compute_signature_binned_corr(
    sig_a: Mapping[str, Any],
    sig_b: Mapping[str, Any],
) -> float | None:
    """Compute weighted Pearson correlation over aligned `binned_residuals` and `binned_counts`."""
    if not _signatures_compatible_n_active(sig_a, sig_b):
        return None
    if "binned_residuals" not in sig_a or "binned_residuals" not in sig_b:
        return None
    ba = np.asarray(sig_a["binned_residuals"], dtype=np.float64).ravel()
    bb = np.asarray(sig_b["binned_residuals"], dtype=np.float64).ravel()
    if ba.shape != bb.shape or ba.size < 2:
        return None

    if "binned_counts" in sig_a and "binned_counts" in sig_b:
        ca = np.asarray(sig_a["binned_counts"], dtype=np.float64).ravel()
        cb = np.asarray(sig_b["binned_counts"], dtype=np.float64).ravel()
        if ca.shape != ba.shape or cb.shape != bb.shape:
            return None
        weights = np.minimum(ca, cb)
    else:
        weights = np.ones(ba.size, dtype=np.float64)

    return _weighted_pearson(ba, bb, weights)


def compute_signature_error_corr(
    sig_a: Mapping[str, Any],
    sig_b: Mapping[str, Any],
) -> float | None:
    """Compute Pearson correlation on `residual_sample` with binned fallback on zero sample var."""
    if not _signatures_compatible_n_active(sig_a, sig_b):
        return None
    if "residual_sample" not in sig_a or "residual_sample" not in sig_b:
        return None

    sa = np.asarray(sig_a["residual_sample"], dtype=np.float64).ravel()
    sb = np.asarray(sig_b["residual_sample"], dtype=np.float64).ravel()
    if sa.shape != sb.shape or sa.size < 2:
        return None

    finite = np.isfinite(sa) & np.isfinite(sb)
    if int(np.count_nonzero(finite)) < 2:
        return None

    r = pearson_r(sa[finite], sb[finite])
    if r is not None:
        return float(np.clip(r, -1.0, 1.0))

    # Fallback ONLY when residual_sample has zero variance while binned_residuals is non-constant.
    return compute_signature_binned_corr(sig_a, sig_b)


def select_representative_priors(
    prior_evals: Sequence[Mapping[str, Any]],
    *,
    most_complementary_eval_id: int | None = None,
    current_branch_id: str | None = None,
    higher_is_better: bool = True,
    max_pairs: int = 32,
) -> list[dict[str, Any]]:
    """Select representative prior evals (each other branch best+latest + most complementary)."""
    if max_pairs <= 0 or not prior_evals:
        return []

    by_id: dict[int, dict[str, Any]] = {}
    for item in prior_evals:
        raw_id = item.get("eval_id")
        if isinstance(raw_id, bool) or not isinstance(raw_id, int) or raw_id < 1:
            continue
        by_id[raw_id] = dict(item)

    if not by_id:
        return []

    selected_ids: list[int] = []
    seen: set[int] = set()

    def _add(eid: int | None) -> None:
        if eid is not None and eid in by_id and eid not in seen and len(selected_ids) < max_pairs:
            seen.add(eid)
            selected_ids.append(eid)

    # 1. Most complementary prior eval
    _add(most_complementary_eval_id)

    # 2. Group priors by branch_id and pick each branch's best and latest eval
    by_branch: dict[str | None, list[dict[str, Any]]] = {}
    for eid in sorted(by_id):
        rec = by_id[eid]
        b_raw = rec.get("branch_id")
        branch_key = str(b_raw) if isinstance(b_raw, str) and b_raw.strip() else None
        by_branch.setdefault(branch_key, []).append(rec)

    def _branch_sort_key(b_key: str | None) -> tuple[int, str]:
        # Prioritize other branches ahead of current branch
        is_same = 1 if (b_key == current_branch_id) else 0
        return (is_same, b_key or "")

    for b_key in sorted(by_branch, key=_branch_sort_key):
        items = by_branch[b_key]
        latest = max(items, key=lambda r: int(r["eval_id"]))
        best: dict[str, Any] | None = None
        best_score: float | None = None
        for rec in items:
            sc = safe_finite_float(rec.get("primary_score"))
            if sc is None:
                continue
            if (
                best_score is None
                or (higher_is_better and sc > best_score)
                or (not higher_is_better and sc < best_score)
            ):
                best_score = sc
                best = rec
        if best is not None:
            _add(int(best["eval_id"]))
        _add(int(latest["eval_id"]))

    # 3. Fill remaining slots with most recent prior evals
    for eid in sorted(by_id, reverse=True):
        if len(selected_ids) >= max_pairs:
            break
        _add(eid)

    return [by_id[eid] for eid in selected_ids]


__all__ = [
    "CHUNK_SIZE",
    "MAX_SAMPLE",
    "NUM_BINS",
    "build_streaming_error_signature",
    "compute_signature_binned_corr",
    "compute_signature_error_corr",
    "load_error_signature",
    "save_error_signature",
    "select_representative_priors",
]
