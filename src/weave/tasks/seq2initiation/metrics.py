"""Dual-mode metrics, diagnostics, RC equivariance, and trivial floor for `seq2initiation`."""

from __future__ import annotations

import errno
import math
import os
import stat
import struct
import tempfile
import zipfile
import zlib
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np
import yaml

from weave.paths import PathContainmentError, SymlinkViolationError, assert_no_symlinks
from weave.tasks.base import (
    EvalReport,
    PreparedSplitFiles,
    resolve_metric_direction,
    sanitize_json_numbers,
)
from weave.tasks.profile_stats import (
    _encode_blocks_and_strata,
    active_window_metrics,
    compute_epic_scores,
    continuous_prauc_rocauc,
    denoise_valid_mask,
    multiscale_log1p_pearson,
    paired_block_bootstrap,
    paired_block_bootstrap_multitrack,
    positives_rank_metrics,
)
from weave.tasks.seq2initiation.config import Seq2InitiationConfig
from weave.tasks.stats import (
    _is_constant_array,
    calibration_summary,
    compute_sbs,
    mae,
    pearson_r,
    safe_finite_float,
    spearman_r,
)

_NPY_MAGIC = b"\x93NUMPY"
_MAX_CAL_SAMPLES = 2_000_000
_MAX_RC_SPEARMAN_SAMPLES = 2_000_000

METRIC_DIRECTIONS: dict[str, bool] = {
    # EPIC quantized [0, 1] mode
    "epic.geom_mean": True,
    "epic.prauc": True,
    "epic.spearman": True,
    "epic.rocauc": True,
    "epic.pearson": True,
    "epic.mean_score": True,
    "epic.macro_geom_mean": True,
    "epic.macro_prauc": True,
    "epic.macro_spearman": True,
    "epic.macro_rocauc": True,
    "epic.macro_pearson": True,
    # General continuous unquantized profile mode
    "profile.geom_mean": True,
    "profile.prauc": True,
    "profile.rocauc": True,
    "profile.spearman_dense": True,
    "profile.spearman_avg": True,
    "profile.pearson": True,
    # Active-window profile shape & counts
    "active.jsd": False,
    "active.cosine": True,
    "active.profile_pearson": True,
    "active.log_count_pearson": True,
    "active.log_count_spearman": True,
    "active.poisson_nll": False,
    # Multiscale pooled log1p Pearson
    "multiscale.10bp_pearson": True,
    "multiscale.100bp_pearson": True,
    "multiscale.1000bp_pearson": True,
    # Strand directionality
    "strand.dir_r": True,
    "strand.dominant_acc": True,
    # Reverse-complement equivariance
    "rc_equivariance.pearson_r": True,
    "rc_equivariance.spearman_r": True,
    "rc_equivariance.mae": False,
}


def resolve_seq2initiation_metric_direction(metric_name: str) -> bool:
    """Resolve explicit `higher_is_better` boolean for any `seq2initiation` metric."""
    return resolve_metric_direction(metric_name, METRIC_DIRECTIONS)


def _open_regular_nofollow(path: Path) -> BinaryIO:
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


def _decode_str_array(raw: Any) -> list[str]:
    out: list[str] = []
    for item in np.asarray(raw).tolist():
        if isinstance(item, (bytes, np.bytes_)):
            out.append(bytes(item).decode("utf-8"))
        elif item is None:
            out.append("")
        else:
            out.append(str(item))
    return out


def _load_npz_dict(path: Path) -> dict[str, np.ndarray]:
    with _open_regular_nofollow(path) as handle, np.load(handle, allow_pickle=False) as zf:
        return {k: np.asarray(zf[k]) for k in zf.files}


def _load_prediction_payload(
    path: Path,
    *,
    require_row_id: bool = False,
) -> tuple[np.ndarray, list[str] | None]:
    """Load `.npz` or raw `\x93NUMPY` `.npy` predictions strictly with `allow_pickle=False`."""
    with _open_regular_nofollow(path) as handle:
        magic = handle.read(len(_NPY_MAGIC))
        handle.seek(0)
        try:
            if magic == _NPY_MAGIC:
                if require_row_id:
                    raise ValueError(
                        f"Windowed prediction file {path} must be an .npz "
                        "containing 'row_id' and 'preds'"
                    )
                arr = np.asarray(np.load(handle, allow_pickle=False))
                return arr, None

            with np.load(handle, allow_pickle=False) as zf:
                if "preds" not in zf.files:
                    raise ValueError(
                        f"Prediction archive {path} missing required 'preds' key "
                        f"(found: {zf.files})"
                    )
                preds = np.asarray(zf["preds"])
                row_ids: list[str] | None = None
                if "row_id" in zf.files:
                    row_ids = [s.strip() for s in _decode_str_array(zf["row_id"])]
                elif require_row_id:
                    raise ValueError(
                        f"Windowed prediction archive {path} missing required 'row_id' key"
                    )
                return preds, row_ids
        except (zipfile.BadZipFile, EOFError, zlib.error, struct.error, OSError) as exc:
            raise ValueError(f"Corrupt or truncated prediction file {path}: {exc}") from exc


def _align_windowed_predictions(
    preds: np.ndarray,
    pred_row_ids: list[str] | None,
    label_row_ids: list[str],
    *,
    expected_shape: tuple[int, ...],
) -> np.ndarray:
    if pred_row_ids is not None:
        n_val = len(label_row_ids)
        if len(pred_row_ids) != n_val or any(not rid for rid in pred_row_ids):
            raise ValueError(
                f"Prediction row_id count ({len(pred_row_ids)}) != expected ({n_val})"
            )
        if len(set(pred_row_ids)) != n_val:
            raise ValueError("Duplicate row_id entries found in predictions")
        if set(pred_row_ids) != set(label_row_ids):
            missing = sorted(set(label_row_ids) - set(pred_row_ids))[:5]
            extra = sorted(set(pred_row_ids) - set(label_row_ids))[:5]
            raise ValueError(
                f"Prediction row_id mismatch (missing={missing}, extra={extra})"
            )
        if pred_row_ids != label_row_ids:
            idx_by_id = {rid: i for i, rid in enumerate(pred_row_ids)}
            order = np.asarray([idx_by_id[rid] for rid in label_row_ids], dtype=np.int64)
            preds = preds[order]

    if preds.shape != expected_shape:
        raise ValueError(
            f"Prediction shape {preds.shape} does not match expected {expected_shape}"
        )
    return preds


def _merge_config(
    prepared: PreparedSplitFiles,
    task_config: Mapping[str, Any] | None,
) -> Seq2InitiationConfig:
    merged: dict[str, Any] = {}
    if isinstance(prepared.metadata.get("config"), Mapping):
        merged.update(dict(prepared.metadata["config"]))
    if task_config:
        merged.update(dict(task_config))
    return Seq2InitiationConfig.from_mapping(merged)


def _resolve_active_mask(
    labels: Mapping[str, np.ndarray],
    config: Seq2InitiationConfig,
) -> np.ndarray | None:
    if config.val_mask == "all":
        return None
    if config.val_mask == "mask1":
        if "mask1" not in labels:
            raise ValueError("val_mask='mask1' requested, but val_labels lacks 'mask1'")
        return np.asarray(labels["mask1"], dtype=bool)
    # "auto": apply mask1 strictly when present
    if "mask1" in labels:
        return np.asarray(labels["mask1"], dtype=bool)
    return None


def _slice_mask_for_track(
    mask: np.ndarray | None,
    track_idx: int,
    *,
    is_windowed: bool,
    is_multitrack: bool,
    n_tracks: int,
) -> np.ndarray | None:
    """Slice track-axis out of `(N, T, 2, L)` / `(T, P)` masks when evaluating a single track."""
    if mask is None or not is_multitrack:
        return mask
    m = np.asarray(mask, dtype=bool)
    if is_windowed:
        if m.ndim == 4 and m.shape[1] == n_tracks:
            return m[:, track_idx, :, :]
        return m
    if m.ndim == 2 and m.shape[0] == n_tracks:
        return m[track_idx]
    return m


def _broadcast_mask_to_track(mask: np.ndarray, track_shape: tuple[int, ...]) -> np.ndarray:
    m = np.asarray(mask, dtype=bool)
    if m.shape == track_shape:
        return m
    if len(track_shape) == 3:
        n_win, _n_strands, seq_len = track_shape
        if m.ndim == 2 and m.shape == (n_win, seq_len):
            return np.broadcast_to(m[:, None, :], track_shape)
        if m.ndim == 1 and m.shape == (n_win,):
            return np.broadcast_to(m[:, None, None], track_shape)
    elif len(track_shape) == 4:
        n_win, n_tr, n_strands, seq_len = track_shape
        if m.ndim == 3 and m.shape == (n_win, n_strands, seq_len):
            return np.broadcast_to(m[:, None, :, :], track_shape)
        if m.ndim == 2 and m.shape == (n_win, seq_len):
            return np.broadcast_to(m[:, None, None, :], track_shape)
        if m.ndim == 2 and m.shape == (n_win, n_tr):
            return np.broadcast_to(m[:, :, None, None], track_shape)
        if m.ndim == 1 and m.shape == (n_win,):
            return np.broadcast_to(m[:, None, None, None], track_shape)
    return np.broadcast_to(m, track_shape)


def _macro_average_dicts(dicts: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    if not dicts:
        return {}
    if len(dicts) == 1:
        return dict(dicts[0])

    out: dict[str, Any] = {}
    keys = list(dicts[0].keys())
    for key in keys:
        vals = [d.get(key) for d in dicts]
        if all(isinstance(v, Mapping) for v in vals if v is not None) and any(
            v is not None for v in vals
        ):
            sub_maps = [v for v in vals if isinstance(v, Mapping)]
            out[key] = _macro_average_dicts(sub_maps)
            continue
        if key in ("n_valid", "n_positive", "n_negative"):
            int_vals = [int(v) for v in vals if v is not None]
            out[key] = sum(int_vals) if int_vals else 0
            continue
        num_vals = [safe_finite_float(v) for v in vals]
        finite = [v for v in num_vals if v is not None]
        out[key] = float(np.mean(finite)) if finite else None
    return out


def _empty_active_metrics() -> dict[str, Any]:
    return {
        "active.jsd": None,
        "active.cosine": None,
        "active.profile_pearson": None,
        "active.log_count_pearson": None,
        "active.log_count_spearman": None,
        "active.poisson_nll": None,
        "strand.dir_r": None,
        "strand.dominant_acc": None,
    }


def _pair_native_windows(
    yt_1d: np.ndarray,
    yp_1d: np.ndarray,
    *,
    species: Sequence[str],
    chroms: Sequence[str],
    starts: np.ndarray,
    ends: np.ndarray,
    strands: Sequence[str],
    lengths: np.ndarray,
    profile_window_bp: int,
    block_ids_1d: np.ndarray | None = None,
    yb_1d: np.ndarray | None = None,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray | None,
    np.ndarray | None,
    list[str] | None,
]:
    """Assemble paired `(N_win, 2, W)` windows from native template intervals."""
    grouped: dict[tuple[str, str, int, int], dict[str, tuple[int, int]]] = defaultdict(dict)
    ordered_keys: list[tuple[str, str, int, int]] = []
    offset = 0
    for idx in range(len(lengths)):
        iv_len = int(lengths[idx])
        sp = str(species[idx])
        ch = str(chroms[idx])
        st = int(starts[idx])
        en = int(ends[idx])
        strand = str(strands[idx])
        key = (sp, ch, st, en)
        if key not in grouped:
            ordered_keys.append(key)
        grouped[key][strand] = (offset, iv_len)
        offset += iv_len

    paired: list[tuple[str, int, int, int]] = []
    for key in ordered_keys:
        entry = grouped[key]
        if "+" in entry and "-" in entry:
            p_off, p_len = entry["+"]
            m_off, m_len = entry["-"]
            if p_len == m_len and p_len > 0:
                paired.append((key[0], p_off, m_off, p_len))

    if not paired:
        empty = np.empty((0, 2, 1), dtype=np.float64)
        return empty, empty, None, None, None

    max_len = max(item[3] for item in paired)
    win_bp = profile_window_bp if max_len >= profile_window_bp else min(item[3] for item in paired)
    if win_bp < 1:
        empty = np.empty((0, 2, 1), dtype=np.float64)
        return empty, empty, None, None, None

    yt_wins: list[np.ndarray] = []
    yp_wins: list[np.ndarray] = []
    yb_wins: list[np.ndarray] = []
    blk_wins: list[int] = []
    sp_wins: list[str] = []

    for sp_name, p_off, m_off, iv_len in paired:
        n_full = iv_len // win_bp
        for k in range(n_full):
            s = k * win_bp
            e = s + win_bp
            yt_wins.append(
                np.stack([yt_1d[p_off + s : p_off + e], yt_1d[m_off + s : m_off + e]], axis=0)
            )
            yp_wins.append(
                np.stack([yp_1d[p_off + s : p_off + e], yp_1d[m_off + s : m_off + e]], axis=0)
            )
            if yb_1d is not None:
                yb_wins.append(
                    np.stack([yb_1d[p_off + s : p_off + e], yb_1d[m_off + s : m_off + e]], axis=0)
                )
            if block_ids_1d is not None:
                blk_wins.append(int(block_ids_1d[p_off + s]))
            sp_wins.append(sp_name)

    if not yt_wins:
        empty = np.empty((0, 2, win_bp), dtype=np.float64)
        return empty, empty, None, None, None

    return (
        np.stack(yt_wins, axis=0),
        np.stack(yp_wins, axis=0),
        np.stack(yb_wins, axis=0) if yb_1d is not None else None,
        np.asarray(blk_wins, dtype=np.int64) if block_ids_1d is not None else None,
        sp_wins,
    )


def _evaluate_single_track_slice(
    yt_raw: np.ndarray,
    yp_raw: np.ndarray,
    *,
    mask_raw: np.ndarray | None,
    n_mask_raw: np.ndarray | None,
    soft_mask_raw: np.ndarray | None,
    is_windowed: bool,
    interval_lengths: list[int] | None,
    native_coords: (
        tuple[
            Sequence[str], Sequence[str], np.ndarray, np.ndarray, Sequence[str], np.ndarray
        ]
        | None
    ),
    config: Seq2InitiationConfig,
    compute_epic: bool,
) -> tuple[dict[str, Any], bool]:
    """Evaluate one track (and optionally one species slice) across all initiation metric axes."""
    yt = np.asarray(yt_raw, dtype=np.float64)
    yp = np.asarray(yp_raw, dtype=np.float64)
    has_neg = bool(yp.size > 0 and np.any(yp < 0.0))
    yp_nonneg = np.maximum(yp, 0.0) if has_neg else yp

    if mask_raw is not None:
        m = _broadcast_mask_to_track(mask_raw, yt.shape)
        yt_flat = yt[m]
        yp_flat = yp[m]
        n_m_flat = (
            _broadcast_mask_to_track(n_mask_raw, yt.shape)[m] if n_mask_raw is not None else None
        )
        s_m_flat = (
            _broadcast_mask_to_track(soft_mask_raw, yt.shape)[m]
            if soft_mask_raw is not None
            else None
        )
        # Mask out ~mask1 in interval/window representations so ~mask1 labels never leak
        yt_win_in = np.where(m, yt, 0.0)
        yp_win_in = np.where(m, yp_nonneg, 0.0)
    else:
        yt_flat = yt.ravel()
        yp_flat = yp.ravel()
        n_m_flat = (
            _broadcast_mask_to_track(n_mask_raw, yt.shape).ravel()
            if n_mask_raw is not None
            else None
        )
        s_m_flat = (
            _broadcast_mask_to_track(soft_mask_raw, yt.shape).ravel()
            if soft_mask_raw is not None
            else None
        )
        yt_win_in = yt
        yp_win_in = yp_nonneg

    # 1. Pointwise EPIC metrics (when valid in [0, 1])
    epic_res: dict[str, Any] | None = None
    q_gap_diag: dict[str, Any] | None = None
    quant_collapse = False
    can_epic = compute_epic or (
        yp_flat.size > 0 and bool(np.all((yp_flat >= 0.0) & (yp_flat <= 1.0)))
    )
    if can_epic and yp_flat.size > 0 and bool(np.all((yp_flat >= 0.0) & (yp_flat <= 1.0))):
        epic_full = compute_epic_scores(
            yt_flat,
            yp_flat,
            score_scale=config.score_scale,
            noise_threshold=config.noise_threshold,
        )
        q_gap_diag = dict(epic_full["q_gap"])
        epic_res = {
            "geom_mean": epic_full["geom_mean"],
            "prauc": epic_full["prauc"],
            "spearman": epic_full["spearman"],
            "rocauc": epic_full["rocauc"],
            "pearson": epic_full["pearson"],
            "mean_score": epic_full["mean_score"],
            "n_valid": epic_full["n_valid"],
            "n_positive": epic_full["n_positive"],
            "n_negative": epic_full["n_negative"],
        }
        if (
            compute_epic
            and int(epic_full["n_positive"]) >= 100
            and int(q_gap_diag["positive_unique_levels"]) < 10
        ):
            quant_collapse = True

    # 2. Continuous unquantized profile.* metrics
    valid = denoise_valid_mask(yt_flat, noise_threshold=config.noise_threshold)
    yt_v = yt_flat[valid]
    yp_v = yp_flat[valid]
    pos_mask = yt_v > 0.0
    cont = continuous_prauc_rocauc(pos_mask, yp_v)
    ranks = positives_rank_metrics(yt_v[pos_mask], yp_v[pos_mask], epic_zero_fallback=False)
    sp_dense = ranks["spearman_dense"]
    sp_avg = ranks["spearman_avg"]
    geom_prof = (
        float(math.sqrt(max(cont["prauc"], 0.0) * max(sp_dense, 0.0)))
        if sp_dense is not None
        else None
    )
    profile_res: dict[str, Any] = {
        "geom_mean": geom_prof,
        "prauc": float(cont["prauc"]),
        "rocauc": float(cont["rocauc"]),
        "spearman_dense": sp_dense,
        "spearman_avg": sp_avg,
        "pearson": ranks["pearson"],
    }

    # 3. Multiscale pooled log1p Pearson
    if is_windowed:
        n_win, n_strands, win_len = yt_win_in.shape
        iv_lens = [win_len] * (n_win * n_strands)
        multiscale_res = multiscale_log1p_pearson(
            yt_win_in.ravel(), yp_win_in.ravel(), iv_lens, bin_sizes=(10, 100, 1000)
        )
        act_raw = active_window_metrics(
            yt_win_in, yp_win_in, min_total=config.active_min_total
        )
    else:
        assert interval_lengths is not None
        multiscale_res = multiscale_log1p_pearson(
            yt_win_in.ravel(), yp_win_in.ravel(), interval_lengths, bin_sizes=(10, 100, 1000)
        )
        if native_coords is not None:
            sp_c, ch_c, st_c, en_c, str_c, len_c = native_coords
            yt_w, yp_w, _, _, _ = _pair_native_windows(
                yt_win_in.ravel(),
                yp_win_in.ravel(),
                species=sp_c,
                chroms=ch_c,
                starts=st_c,
                ends=en_c,
                strands=str_c,
                lengths=len_c,
                profile_window_bp=config.profile_window_bp,
            )
            if yt_w.shape[0] > 0:
                act_raw = active_window_metrics(
                    yt_w, yp_w, min_total=config.active_min_total
                )
            else:
                act_raw = _empty_active_metrics()
        else:
            act_raw = _empty_active_metrics()

    active_res = {k: v for k, v in act_raw.items() if k.startswith("active.")}
    strand_res = {k: v for k, v in act_raw.items() if k.startswith("strand.")}

    # 4. Diagnostics (N-base leakage, softmask ratio, singleton t=1 sensitivity, q_gap)
    n_base_fraction = 0.0
    n_base_mean_pred: float | None = None
    n_base_nonzero_pred_rate: float | None = None
    if n_m_flat is not None and n_m_flat.size > 0:
        n_base_fraction = float(np.mean(n_m_flat))
        if bool(np.any(n_m_flat)):
            n_preds = yp_flat[n_m_flat]
            n_base_mean_pred = float(np.mean(n_preds))
            n_base_nonzero_pred_rate = float(np.mean(n_preds != 0.0))

    softmask_fraction = 0.0
    softmask_pred_ratio: float | None = None
    if s_m_flat is not None and s_m_flat.size > 0:
        softmask_fraction = float(np.mean(s_m_flat))
        if bool(np.any(s_m_flat)):
            unmasked = ~s_m_flat & ~n_m_flat if n_m_flat is not None else ~s_m_flat
            if not bool(np.any(unmasked)):
                unmasked = ~s_m_flat
            if bool(np.any(unmasked)):
                sm_mean = float(np.mean(yp_flat[s_m_flat]))
                um_mean = float(np.mean(yp_flat[unmasked]))
                if um_mean > 0.0:
                    softmask_pred_ratio = float(sm_mean / um_mean)

    # Singleton sensitivity check (noise_threshold = 1.0)
    if epic_res is not None:
        t1_epic = compute_epic_scores(
            yt_flat, yp_flat, score_scale=config.score_scale, noise_threshold=1.0
        )
        singleton_prauc_t1: float | None = float(t1_epic["prauc"])
        singleton_spearman_t1: float | None = float(t1_epic["spearman"])
    else:
        v_t1 = denoise_valid_mask(yt_flat, noise_threshold=1.0)
        yt_t1 = yt_flat[v_t1]
        yp_t1 = yp_flat[v_t1]
        pm_t1 = yt_t1 > 0.0
        singleton_prauc_t1 = float(continuous_prauc_rocauc(pm_t1, yp_t1)["prauc"])
        singleton_spearman_t1 = positives_rank_metrics(
            yt_t1[pm_t1], yp_t1[pm_t1], epic_zero_fallback=False
        )["spearman_dense"]

    diagnostics: dict[str, Any] = {
        "n_base_fraction": n_base_fraction,
        "n_base_mean_pred": n_base_mean_pred,
        "n_base_nonzero_pred_rate": n_base_nonzero_pred_rate,
        "softmask_fraction": softmask_fraction,
        "softmask_pred_ratio": softmask_pred_ratio,
        "singleton_prauc_t1": singleton_prauc_t1,
        "singleton_spearman_t1": singleton_spearman_t1,
    }
    if q_gap_diag is not None:
        diagnostics["q_gap"] = q_gap_diag

    result: dict[str, Any] = {
        "epic": epic_res,
        "profile": profile_res,
        "active": active_res,
        "multiscale": multiscale_res,
        "strand": strand_res,
        "diagnostics": diagnostics,
    }
    return result, quant_collapse


def _merge_species_track_evals(
    per_evals: Sequence[Mapping[str, Any]],
    *,
    is_multi_species: bool,
) -> dict[str, Any]:
    epic_list = [e["epic"] for e in per_evals if isinstance(e.get("epic"), Mapping)]
    epic_merged: dict[str, Any] | None = None
    if len(epic_list) == len(per_evals) and epic_list:
        epic_merged = _macro_average_dicts(epic_list)
        if is_multi_species:
            epic_merged["macro_geom_mean"] = epic_merged.get("geom_mean")
            epic_merged["macro_prauc"] = epic_merged.get("prauc")
            epic_merged["macro_spearman"] = epic_merged.get("spearman")
            epic_merged["macro_rocauc"] = epic_merged.get("rocauc")
            epic_merged["macro_pearson"] = epic_merged.get("pearson")

    return {
        "epic": epic_merged,
        "profile": _macro_average_dicts([e["profile"] for e in per_evals]),
        "active": _macro_average_dicts([e["active"] for e in per_evals]),
        "multiscale": _macro_average_dicts([e["multiscale"] for e in per_evals]),
        "strand": _macro_average_dicts([e["strand"] for e in per_evals]),
        "diagnostics": _macro_average_dicts([e["diagnostics"] for e in per_evals]),
    }


def _extract_primary_score(
    metric: str,
    axes: Mapping[str, Any],
) -> float | None:
    if "." not in metric:
        return None
    axis, stat_key = metric.split(".", 1)
    if axis == "epic" and stat_key.startswith("macro_"):
        epic_map = axes.get("epic")
        if isinstance(epic_map, Mapping):
            val = safe_finite_float(epic_map.get(stat_key))
            if val is not None:
                return val
            return safe_finite_float(epic_map.get(stat_key[len("macro_") :]))
        return None
    if axis in ("active", "strand", "multiscale"):
        axis_map = axes.get(axis)
        if isinstance(axis_map, Mapping):
            # Keys inside active/strand/multiscale dicts are full dotted names
            val = safe_finite_float(axis_map.get(metric))
            if val is not None:
                return val
            return safe_finite_float(axis_map.get(stat_key))
        return None
    axis_map = axes.get(axis)
    if isinstance(axis_map, Mapping):
        return safe_finite_float(axis_map.get(stat_key))
    return None


def _compute_rc_equivariance(
    prepared: PreparedSplitFiles,
    y_fwd: np.ndarray,
    rc_predictions_path: Path,
    *,
    is_windowed: bool,
    label_row_ids: list[str] | None,
    n_tracks: int,
    is_multitrack: bool,
) -> tuple[dict[str, Any], bool]:
    """Compare `f(RC(S))` vs strand-swapped, coordinate-reversed `f(S)`."""
    rc_preds_raw, rc_row_ids = _load_prediction_payload(rc_predictions_path, require_row_id=False)
    if rc_preds_raw.dtype == object or not np.issubdtype(rc_preds_raw.dtype, np.number):
        raise ValueError(f"RC predictions must be numeric, got {rc_preds_raw.dtype}")

    if is_windowed and rc_row_ids is not None and label_row_ids is not None:
        rc_preds = _align_windowed_predictions(
            rc_preds_raw, rc_row_ids, label_row_ids, expected_shape=y_fwd.shape
        )
    else:
        rc_preds = rc_preds_raw

    if not np.isfinite(rc_preds).all():
        return {
            "pearson_r": None,
            "spearman_r": None,
            "mae": None,
            "max_abs_diff": None,
            "non_finite": True,
        }, True

    if is_windowed:
        if rc_preds.shape != y_fwd.shape:
            raise ValueError(
                f"RC prediction shape {rc_preds.shape} != forward shape {y_fwd.shape}"
            )
        expected_rc = y_fwd[..., ::-1, ::-1].astype(np.float64, copy=False).ravel()
        actual_rc = rc_preds.astype(np.float64, copy=False).ravel()
    else:
        rc_map_raw = prepared.metadata.get("rc_probe_map_path")
        rc_map_path = (
            Path(str(rc_map_raw))
            if rc_map_raw is not None
            else (prepared.val_labels_path.parent / "rc_probe_map.npz")
        )
        if not rc_map_path.is_file():
            raise FileNotFoundError(f"Missing rc_probe_map.npz for native RC eval: {rc_map_path}")
        rc_map = _load_npz_dict(rc_map_path)
        rc_starts = np.asarray(rc_map["rc_starts"], dtype=np.int64)
        rc_ends = np.asarray(rc_map["rc_ends"], dtype=np.int64)
        orig_starts = np.asarray(rc_map["orig_starts"], dtype=np.int64)
        orig_ends = np.asarray(rc_map["orig_ends"], dtype=np.int64)
        rc_total = int(np.asarray(rc_map["rc_total_positions"]).item())
        expected_rc_shape = (n_tracks, rc_total) if is_multitrack else (rc_total,)
        if rc_preds.shape != expected_rc_shape:
            raise ValueError(
                f"Native RC prediction shape {rc_preds.shape} != expected {expected_rc_shape}"
            )

        y_fwd_2d = y_fwd if is_multitrack else y_fwd[None, :]
        y_rc_2d = rc_preds if is_multitrack else rc_preds[None, :]
        exp_parts: list[np.ndarray] = []
        act_parts: list[np.ndarray] = []
        for rs, re, os_, oe in zip(rc_starts, rc_ends, orig_starts, orig_ends, strict=True):
            exp_parts.append(y_fwd_2d[:, int(os_) : int(oe)][:, ::-1].ravel())
            act_parts.append(y_rc_2d[:, int(rs) : int(re)].ravel())
        expected_rc = (
            np.concatenate(exp_parts).astype(np.float64, copy=False)
            if exp_parts
            else np.empty(0, dtype=np.float64)
        )
        actual_rc = (
            np.concatenate(act_parts).astype(np.float64, copy=False)
            if act_parts
            else np.empty(0, dtype=np.float64)
        )

    pr = pearson_r(expected_rc, actual_rc)
    if expected_rc.size > _MAX_RC_SPEARMAN_SAMPLES:
        idx = np.linspace(0, expected_rc.size - 1, _MAX_RC_SPEARMAN_SAMPLES, dtype=np.int64)
        sr = spearman_r(expected_rc[idx], actual_rc[idx])
    else:
        sr = spearman_r(expected_rc, actual_rc)
    mae_val = mae(expected_rc, actual_rc)
    max_diff = (
        float(np.max(np.abs(expected_rc - actual_rc))) if expected_rc.size > 0 else None
    )
    return {
        "pearson_r": pr,
        "spearman_r": sr,
        "mae": mae_val,
        "max_abs_diff": max_diff,
        "n_positions": int(expected_rc.size),
        "non_finite": False,
    }, False


def _build_native_block_ids(
    species: Sequence[str],
    chroms: Sequence[str],
    starts: np.ndarray,
    lengths: np.ndarray,
    *,
    block_bp: int,
    total_positions: int,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Build compact int32 genomic-block IDs and optional species IDs per position."""
    block_ids = np.empty(total_positions, dtype=np.int32)
    unique_species = list(dict.fromkeys(str(s) for s in species))
    sp_to_code = {sp: idx for idx, sp in enumerate(unique_species)}
    sp_codes = np.empty(total_positions, dtype=np.int32) if len(unique_species) > 1 else None

    block_map: dict[tuple[str, str, int], int] = {}
    offset = 0
    for idx in range(len(lengths)):
        iv_len = int(lengths[idx])
        if iv_len <= 0:
            continue
        sp = str(species[idx])
        ch = str(chroms[idx])
        st = int(starts[idx])
        b0 = st // block_bp
        b1 = (st + iv_len - 1) // block_bp
        n_local = b1 - b0 + 1
        local_codes = np.empty(n_local, dtype=np.int32)
        for bi in range(n_local):
            key = (sp, ch, b0 + bi)
            code = block_map.get(key)
            if code is None:
                code = len(block_map)
                block_map[key] = code
            local_codes[bi] = code
        pos_blocks = (np.arange(st, st + iv_len, dtype=np.int64) // block_bp) - b0
        block_ids[offset : offset + iv_len] = local_codes[pos_blocks]
        if sp_codes is not None:
            sp_codes[offset : offset + iv_len] = sp_to_code[sp]
        offset += iv_len

    return block_ids, sp_codes


def _run_bootstrap(
    *,
    metric: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_base: np.ndarray,
    mask: np.ndarray | None,
    is_windowed: bool,
    is_multitrack: bool,
    is_multi_species: bool,
    n_tracks: int,
    labels: Mapping[str, np.ndarray],
    config: Seq2InitiationConfig,
    n_resamples: int,
    seed: int,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    if not (
        metric.startswith("epic.")
        or metric.startswith("profile.")
        or metric.startswith("multiscale.")
        or metric.startswith("active.")
        or metric.startswith("strand.")
    ):
        return None, None

    # Normalize leading track axis: (T, ...)
    if is_windowed:
        yt_tracks = y_true.transpose(1, 0, 2, 3) if is_multitrack else y_true[None, ...]
        yp_tracks = y_pred.transpose(1, 0, 2, 3) if is_multitrack else y_pred[None, ...]
        yb_tracks = y_base.transpose(1, 0, 2, 3) if is_multitrack else y_base[None, ...]
        n_win, _, win_len = yt_tracks.shape[1:]
        if "contigs" in labels and "starts" in labels:
            contigs = _decode_str_array(labels["contigs"])
            starts = np.asarray(labels["starts"], dtype=np.int64)
            sp_vals = (
                _decode_str_array(labels["species"])
                if "species" in labels
                else ["default"] * n_win
            )
            win_blk = np.asarray(
                [
                    f"{sp_vals[i]}::{contigs[i]}::{int(starts[i]) // config.bootstrap_block_bp}"
                    for i in range(n_win)
                ],
                dtype=object,
            )
        elif "group_id" in labels:
            win_blk = np.asarray(_decode_str_array(labels["group_id"]), dtype=object)
        elif "contigs" in labels:
            win_blk = np.asarray(_decode_str_array(labels["contigs"]), dtype=object)
        else:
            win_blk = np.asarray([f"win_{i}" for i in range(n_win)], dtype=object)

        win_sp: np.ndarray | None = None
        if "species" in labels:
            sp_list = _decode_str_array(labels["species"])
            if len(set(sp_list)) > 1:
                win_sp = np.asarray(sp_list, dtype=object)
        iv_lengths: list[int] | None = [win_len] * (2 * n_win)
        native_coords = None
        total_pos = 0
    else:
        yt_tracks = y_true if is_multitrack else y_true[None, :]
        yp_tracks = y_pred if is_multitrack else y_pred[None, :]
        yb_tracks = y_base if is_multitrack else y_base[None, :]
        total_pos = int(yt_tracks.shape[1])
        sp_c = _decode_str_array(labels["interval_species"])
        ch_c = _decode_str_array(labels["interval_chroms"])
        st_c = np.asarray(labels["interval_starts"], dtype=np.int64)
        en_c = np.asarray(labels["interval_ends"], dtype=np.int64)
        str_c = _decode_str_array(labels["interval_strands"])
        len_c = np.asarray(labels["interval_lengths"], dtype=np.int64)
        iv_lengths = [int(x) for x in len_c.tolist()]
        win_blk, win_sp = _build_native_block_ids(
            sp_c,
            ch_c,
            st_c,
            len_c,
            block_bp=config.bootstrap_block_bp,
            total_positions=total_pos,
        )
        native_coords = (sp_c, ch_c, st_c, en_c, str_c, len_c)

    if n_tracks == 1:
        yt_t = (
            np.asarray(yt_tracks[0])
            if metric.startswith("epic.")
            else np.asarray(yt_tracks[0], dtype=np.float64)
        )
        yp_t = (
            np.asarray(yp_tracks[0])
            if metric.startswith("epic.")
            else np.asarray(yp_tracks[0], dtype=np.float64)
        )
        yb_t = (
            np.asarray(yb_tracks[0])
            if metric.startswith("epic.")
            else np.asarray(yb_tracks[0], dtype=np.float64)
        )
        if not config.requires_unit_interval(metric):
            yp_t_nn = np.maximum(yp_t, 0.0)
            yb_t_nn = np.maximum(yb_t, 0.0)
        else:
            yp_t_nn = yp_t
            yb_t_nn = yb_t

        mask_for_t = _slice_mask_for_track(
            mask,
            0,
            is_windowed=is_windowed,
            is_multitrack=is_multitrack,
            n_tracks=n_tracks,
        )
        m_t = _broadcast_mask_to_track(mask_for_t, yt_t.shape) if mask_for_t is not None else None

        if metric.startswith("epic.") or metric.startswith("profile."):
            if is_windowed:
                blk_full = np.broadcast_to(win_blk[:, None, None], yt_t.shape).ravel()
                sp_full = (
                    np.broadcast_to(win_sp[:, None, None], yt_t.shape).ravel()
                    if win_sp is not None
                    else None
                )
            else:
                blk_full = win_blk
                sp_full = win_sp
            if m_t is not None:
                m_flat = m_t.ravel()
                yt_b = yt_t.ravel()[m_flat]
                yp_b = yp_t.ravel()[m_flat]
                yb_b = yb_t.ravel()[m_flat]
                blk_b = blk_full[m_flat]
                sp_b = sp_full[m_flat] if sp_full is not None else None
            else:
                yt_b = yt_t.ravel()
                yp_b = yp_t.ravel()
                yb_b = yb_t.ravel()
                blk_b = blk_full
                sp_b = sp_full
            b_res, b_extra = paired_block_bootstrap(
                yt_b,
                yp_b,
                yb_b,
                blk_b,
                metric_name=metric,
                score_scale=config.score_scale,
                noise_threshold=config.noise_threshold,
                species_ids=sp_b,
                n_resamples=n_resamples,
                seed=seed,
                macro_by_species=is_multi_species,
            )
        elif metric.startswith("multiscale."):
            yt_m = np.where(m_t, yt_t, 0.0).ravel() if m_t is not None else yt_t.ravel()
            yp_m = np.where(m_t, yp_t_nn, 0.0).ravel() if m_t is not None else yp_t_nn.ravel()
            yb_m = np.where(m_t, yb_t_nn, 0.0).ravel() if m_t is not None else yb_t_nn.ravel()
            if is_windowed:
                blk_m = np.broadcast_to(win_blk[:, None, None], yt_t.shape).ravel()
                sp_m = (
                    np.broadcast_to(win_sp[:, None, None], yt_t.shape).ravel()
                    if win_sp is not None
                    else None
                )
            else:
                blk_m = win_blk
                sp_m = win_sp
            b_res, b_extra = paired_block_bootstrap(
                yt_m,
                yp_m,
                yb_m,
                blk_m,
                metric_name=metric,
                species_ids=sp_m,
                interval_lengths=iv_lengths,
                n_resamples=n_resamples,
                seed=seed,
                macro_by_species=is_multi_species,
            )
        else:
            if is_windowed:
                yt_w = np.where(m_t, yt_t, 0.0) if m_t is not None else yt_t
                yp_w = np.where(m_t, yp_t_nn, 0.0) if m_t is not None else yp_t_nn
                yb_w = np.where(m_t, yb_t_nn, 0.0) if m_t is not None else yb_t_nn
                blk_w = win_blk
                sp_w = win_sp
            else:
                assert native_coords is not None
                sp_c, ch_c, st_c, en_c, str_c, len_c = native_coords
                yt_in = np.where(m_t, yt_t, 0.0) if m_t is not None else yt_t
                yp_in = np.where(m_t, yp_t_nn, 0.0) if m_t is not None else yp_t_nn
                yb_in = np.where(m_t, yb_t_nn, 0.0) if m_t is not None else yb_t_nn
                yt_w, yp_w, yb_w_opt, blk_w_opt, sp_w_list = _pair_native_windows(
                    yt_in.ravel(),
                    yp_in.ravel(),
                    species=sp_c,
                    chroms=ch_c,
                    starts=st_c,
                    ends=en_c,
                    strands=str_c,
                    lengths=len_c,
                    profile_window_bp=config.profile_window_bp,
                    block_ids_1d=win_blk,
                    yb_1d=yb_in.ravel(),
                )
                if yt_w.shape[0] == 0 or yb_w_opt is None or blk_w_opt is None:
                    return None, None
                yb_w = yb_w_opt
                blk_w = blk_w_opt
                sp_w = (
                    np.asarray(sp_w_list, dtype=object)
                    if sp_w_list is not None and len(set(sp_w_list)) > 1
                    else None
                )

            b_res, b_extra = paired_block_bootstrap(
                yt_w,
                yp_w,
                yb_w,
                blk_w,
                metric_name=metric,
                species_ids=sp_w,
                active_min_total=config.active_min_total,
                n_resamples=n_resamples,
                seed=seed,
                macro_by_species=is_multi_species,
            )

        return b_res.model_dump(mode="json"), b_extra

    shared_codes, n_blocks, strata_groups = _encode_blocks_and_strata(win_blk, win_sp)
    track_tuples: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []

    for t in range(n_tracks):
        if metric.startswith("epic."):
            yt_t = np.asarray(yt_tracks[t])
            yp_t = np.asarray(yp_tracks[t])
            yb_t = np.asarray(yb_tracks[t])
        else:
            yt_t = np.asarray(yt_tracks[t], dtype=np.float64)
            yp_t = np.asarray(yp_tracks[t], dtype=np.float64)
            yb_t = np.asarray(yb_tracks[t], dtype=np.float64)
        if not config.requires_unit_interval(metric):
            yp_t_nn = np.maximum(yp_t, 0.0)
            yb_t_nn = np.maximum(yb_t, 0.0)
        else:
            yp_t_nn = yp_t
            yb_t_nn = yb_t

        mask_for_t = _slice_mask_for_track(
            mask,
            t,
            is_windowed=is_windowed,
            is_multitrack=is_multitrack,
            n_tracks=n_tracks,
        )
        m_t = _broadcast_mask_to_track(mask_for_t, yt_t.shape) if mask_for_t is not None else None

        if metric.startswith("epic.") or metric.startswith("profile."):
            blk_full = (
                np.broadcast_to(shared_codes[:, None, None], yt_t.shape).ravel()
                if is_windowed
                else shared_codes
            )
            if m_t is not None:
                m_flat = m_t.ravel()
                track_tuples.append(
                    (
                        yt_t.ravel()[m_flat],
                        yp_t.ravel()[m_flat],
                        yb_t.ravel()[m_flat],
                        blk_full[m_flat],
                    )
                )
            else:
                track_tuples.append((yt_t.ravel(), yp_t.ravel(), yb_t.ravel(), blk_full))
        elif metric.startswith("multiscale."):
            yt_m = np.where(m_t, yt_t, 0.0).ravel() if m_t is not None else yt_t.ravel()
            yp_m = np.where(m_t, yp_t_nn, 0.0).ravel() if m_t is not None else yp_t_nn.ravel()
            yb_m = np.where(m_t, yb_t_nn, 0.0).ravel() if m_t is not None else yb_t_nn.ravel()
            blk_m = (
                np.broadcast_to(shared_codes[:, None, None], yt_t.shape).ravel()
                if is_windowed
                else shared_codes
            )
            track_tuples.append((yt_m, yp_m, yb_m, blk_m))
        else:
            if is_windowed:
                yt_w = np.where(m_t, yt_t, 0.0) if m_t is not None else yt_t
                yp_w = np.where(m_t, yp_t_nn, 0.0) if m_t is not None else yp_t_nn
                yb_w = np.where(m_t, yb_t_nn, 0.0) if m_t is not None else yb_t_nn
                blk_w = shared_codes
            else:
                assert native_coords is not None
                sp_c, ch_c, st_c, en_c, str_c, len_c = native_coords
                yt_in = np.where(m_t, yt_t, 0.0) if m_t is not None else yt_t
                yp_in = np.where(m_t, yp_t_nn, 0.0) if m_t is not None else yp_t_nn
                yb_in = np.where(m_t, yb_t_nn, 0.0) if m_t is not None else yb_t_nn
                yt_w, yp_w, yb_w_opt, blk_w_opt, _ = _pair_native_windows(
                    yt_in.ravel(),
                    yp_in.ravel(),
                    species=sp_c,
                    chroms=ch_c,
                    starts=st_c,
                    ends=en_c,
                    strands=str_c,
                    lengths=len_c,
                    profile_window_bp=config.profile_window_bp,
                    block_ids_1d=shared_codes,
                    yb_1d=yb_in.ravel(),
                )
                if yt_w.shape[0] == 0 or yb_w_opt is None or blk_w_opt is None:
                    return None, None
                yb_w = yb_w_opt
                blk_w = blk_w_opt
            track_tuples.append((yt_w, yp_w, yb_w, blk_w))

    b_res_agg, per_track_extra = paired_block_bootstrap_multitrack(
        track_tuples,
        n_blocks=n_blocks,
        strata_groups=strata_groups,
        metric_name=metric,
        score_scale=config.score_scale,
        noise_threshold=config.noise_threshold,
        interval_lengths=iv_lengths,
        active_min_total=config.active_min_total,
        n_resamples=n_resamples,
        seed=seed,
        macro_by_species=is_multi_species,
    )
    agg_extra = _macro_average_dicts(per_track_extra)
    agg_extra["metric_name"] = metric
    return b_res_agg.model_dump(mode="json"), agg_extra


def evaluate_seq2initiation(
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
    """Evaluate 1D initiation predictions on sealed labels with dual-mode metrics & bootstrap."""
    config = _merge_config(prepared, task_config)
    default_metric = "epic.geom_mean" if config.preset == "epic" else "profile.geom_mean"
    metric = primary_metric or default_metric
    higher_is_better = resolve_seq2initiation_metric_direction(metric)
    require_unit = config.requires_unit_interval(metric) or metric.startswith("epic.")

    labels = _load_npz_dict(prepared.val_labels_path)
    y_true = np.asarray(labels["targets"], dtype=np.float32)
    geometry = str(prepared.metadata.get("geometry", "windowed"))
    is_windowed = prepared.val_inputs_mount_dir is None and geometry == "windowed"
    track_names = (
        _decode_str_array(labels["track_names"])
        if "track_names" in labels
        else list(prepared.target_columns)
    )
    n_tracks = len(track_names)
    is_multitrack = bool(
        prepared.metadata.get(
            "is_multitrack",
            (y_true.ndim == 4) if is_windowed else (y_true.ndim == 2),
        )
    )
    label_row_ids = _decode_str_array(labels["row_id"]) if "row_id" in labels else None

    preds_raw, pred_row_ids = _load_prediction_payload(predictions_path, require_row_id=False)
    if preds_raw.dtype == object or not np.issubdtype(preds_raw.dtype, np.number):
        raise ValueError(f"Predictions must have numeric dtype, got {preds_raw.dtype}")

    if is_windowed and label_row_ids is not None:
        y_pred = _align_windowed_predictions(
            preds_raw, pred_row_ids, label_row_ids, expected_shape=y_true.shape
        )
    else:
        if preds_raw.shape != y_true.shape:
            raise ValueError(
                f"Prediction shape {preds_raw.shape} does not match expected {y_true.shape}"
            )
        y_pred = preds_raw

    audit_flags: list[str] = []
    n_eval = int(y_true.shape[0]) if is_windowed else int(y_true.shape[-1])

    if not np.isfinite(y_pred).all():
        audit_flags.append("non_finite_predictions")
        return EvalReport(
            primary_metric=metric,
            higher_is_better=higher_is_better,
            primary_score=None,
            secondary_metrics={"diagnostics": {}},
            bootstrap_ci=None,
            sbs_score=None,
            calibration={},
            audit_flags=audit_flags,
            n_eval=n_eval,
            metadata={"target_columns": track_names, "geometry": geometry},
        )

    if (
        require_unit
        and y_pred.size > 0
        and (bool(np.any(y_pred < 0.0)) or bool(np.any(y_pred > 1.0)))
    ):
        audit_flags.append("out_of_unit_interval")
        return EvalReport(
            primary_metric=metric,
            higher_is_better=higher_is_better,
            primary_score=None,
            secondary_metrics={"diagnostics": {}},
            bootstrap_ci=None,
            sbs_score=None,
            calibration={},
            audit_flags=audit_flags,
            n_eval=n_eval,
            metadata={"target_columns": track_names, "geometry": geometry},
        )

    if not require_unit and y_pred.size > 0 and bool(np.any(y_pred < 0.0)):
        audit_flags.append("negative_predictions")

    # Constant prediction check per track
    yt_tr_view = (
        (y_true.transpose(1, 0, 2, 3) if is_multitrack else y_true[None, ...])
        if is_windowed
        else (y_true if is_multitrack else y_true[None, :])
    )
    yp_tr_view = (
        (y_pred.transpose(1, 0, 2, 3) if is_multitrack else y_pred[None, ...])
        if is_windowed
        else (y_pred if is_multitrack else y_pred[None, :])
    )
    def _track_is_constant(arr: np.ndarray) -> bool:
        flat = arr.ravel()
        if flat.size < 2:
            return True
        lo = float(np.min(flat))
        hi = float(np.max(flat))
        if not (math.isfinite(lo) and math.isfinite(hi)):
            return _is_constant_array(flat.astype(np.float64, copy=False))
        scale = max(abs(lo), abs(hi))
        return hi - lo <= 1e-12 * max(1.0, scale)

    if y_pred.size > 0 and any(_track_is_constant(yp_tr_view[t]) for t in range(n_tracks)):
        audit_flags.append("constant_predictions")

    active_mask = _resolve_active_mask(labels, config)
    n_mask = np.asarray(labels["n_mask"], dtype=bool) if "n_mask" in labels else None
    soft_mask = np.asarray(labels["soft_mask"], dtype=bool) if "soft_mask" in labels else None

    # Determine species slices (multi-species support)
    species_slices: list[tuple[str, int, int]] = []
    if not is_windowed and "species_slice_names" in labels:
        sp_names = _decode_str_array(labels["species_slice_names"])
        sp_starts = np.asarray(labels["species_slice_starts"], dtype=np.int64).tolist()
        sp_ends = np.asarray(labels["species_slice_ends"], dtype=np.int64).tolist()
        species_slices = [
            (str(sp), int(s), int(e))
            for sp, s, e in zip(sp_names, sp_starts, sp_ends, strict=True)
        ]

    # Native interval metadata
    native_iv_lengths: list[int] | None = None
    native_coords: (
        tuple[
            Sequence[str], Sequence[str], np.ndarray, np.ndarray, Sequence[str], np.ndarray
        ]
        | None
    ) = None
    if not is_windowed:
        iv_sp = _decode_str_array(labels["interval_species"])
        iv_ch = _decode_str_array(labels["interval_chroms"])
        iv_st = np.asarray(labels["interval_starts"], dtype=np.int64)
        iv_en = np.asarray(labels["interval_ends"], dtype=np.int64)
        iv_str = _decode_str_array(labels["interval_strands"])
        iv_len = np.asarray(labels["interval_lengths"], dtype=np.int64)
        native_iv_lengths = [int(x) for x in iv_len.tolist()]
        native_coords = (iv_sp, iv_ch, iv_st, iv_en, iv_str, iv_len)

    # Windowed multi-species detection
    win_species_groups: dict[str, np.ndarray] = {}
    if is_windowed and "species" in labels:
        w_sp = _decode_str_array(labels["species"])
        unique_w_sp = list(dict.fromkeys(w_sp))
        if len(unique_w_sp) > 1:
            for sp in unique_w_sp:
                win_species_groups[sp] = np.asarray(
                    [i for i, s in enumerate(w_sp) if s == sp], dtype=np.int64
                )

    is_multi_species = len(species_slices) > 1 or len(win_species_groups) > 1
    quant_collapse_any = False

    def _eval_track_on_species_or_full(t: int) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
        yt_t = yt_tr_view[t]
        yp_t = yp_tr_view[t]
        mask_t = _slice_mask_for_track(
            active_mask,
            t,
            is_windowed=is_windowed,
            is_multitrack=is_multitrack,
            n_tracks=n_tracks,
        )
        if not is_multi_species:
            res, q_col = _evaluate_single_track_slice(
                yt_t,
                yp_t,
                mask_raw=mask_t,
                n_mask_raw=n_mask,
                soft_mask_raw=soft_mask,
                is_windowed=is_windowed,
                interval_lengths=native_iv_lengths,
                native_coords=native_coords,
                config=config,
                compute_epic=require_unit,
            )
            nonlocal quant_collapse_any
            quant_collapse_any = quant_collapse_any or q_col
            return res, {}

        sp_results: dict[str, dict[str, Any]] = {}
        if species_slices:
            assert native_coords is not None
            iv_sp, iv_ch, iv_st, iv_en, iv_str, iv_len = native_coords
            for sp, s, e in species_slices:
                sp_iv_idx = [i for i, iv_s in enumerate(iv_sp) if iv_s == sp]
                sp_iv_lens = [int(iv_len[i]) for i in sp_iv_idx]
                sp_coords = (
                    [iv_sp[i] for i in sp_iv_idx],
                    [iv_ch[i] for i in sp_iv_idx],
                    iv_st[sp_iv_idx],
                    iv_en[sp_iv_idx],
                    [iv_str[i] for i in sp_iv_idx],
                    iv_len[sp_iv_idx],
                )
                res_sp, q_col = _evaluate_single_track_slice(
                    yt_t[s:e],
                    yp_t[s:e],
                    mask_raw=mask_t[s:e] if mask_t is not None else None,
                    n_mask_raw=n_mask[s:e] if n_mask is not None else None,
                    soft_mask_raw=soft_mask[s:e] if soft_mask is not None else None,
                    is_windowed=False,
                    interval_lengths=sp_iv_lens,
                    native_coords=sp_coords,
                    config=config,
                    compute_epic=require_unit,
                )
                quant_collapse_any = quant_collapse_any or q_col
                sp_results[sp] = res_sp
        else:
            for sp, row_idx in win_species_groups.items():
                res_sp, q_col = _evaluate_single_track_slice(
                    yt_t[row_idx],
                    yp_t[row_idx],
                    mask_raw=mask_t[row_idx] if mask_t is not None else None,
                    n_mask_raw=n_mask[row_idx] if n_mask is not None else None,
                    soft_mask_raw=soft_mask[row_idx] if soft_mask is not None else None,
                    is_windowed=True,
                    interval_lengths=None,
                    native_coords=None,
                    config=config,
                    compute_epic=require_unit,
                )
                quant_collapse_any = quant_collapse_any or q_col
                sp_results[sp] = res_sp

        merged = _merge_species_track_evals(list(sp_results.values()), is_multi_species=True)
        return merged, sp_results

    per_track_evals: dict[str, dict[str, Any]] = {}
    per_species_by_track: dict[str, dict[str, dict[str, Any]]] = {}
    for t, tname in enumerate(track_names):
        t_res, sp_map = _eval_track_on_species_or_full(t)
        per_track_evals[tname] = t_res
        if sp_map:
            per_species_by_track[tname] = sp_map

    if quant_collapse_any:
        audit_flags.append("quantization_collapse")

    if n_tracks == 1:
        top_axes = dict(per_track_evals[track_names[0]])
    else:
        top_axes = _merge_species_track_evals(
            list(per_track_evals.values()), is_multi_species=is_multi_species
        )

    secondary: dict[str, Any] = {
        "epic": top_axes["epic"],
        "profile": top_axes["profile"],
        "active": top_axes["active"],
        "multiscale": top_axes["multiscale"],
        "strand": top_axes["strand"],
        "diagnostics": top_axes["diagnostics"],
    }
    if is_multitrack or n_tracks > 1:
        secondary["per_track"] = per_track_evals
    if is_multi_species:
        sp_keys = (
            [sp for sp, _, _ in species_slices]
            if species_slices
            else list(win_species_groups.keys())
        )
        per_species_out: dict[str, Any] = {}
        for sp in sp_keys:
            sp_track_list = [per_species_by_track[tname][sp] for tname in track_names]
            per_species_out[sp] = (
                sp_track_list[0]
                if len(sp_track_list) == 1
                else _merge_species_track_evals(sp_track_list, is_multi_species=False)
            )
        secondary["per_species"] = per_species_out

    # RC equivariance
    if rc_predictions_path is not None:
        rc_summary, rc_nf = _compute_rc_equivariance(
            prepared,
            y_pred,
            rc_predictions_path,
            is_windowed=is_windowed,
            label_row_ids=label_row_ids,
            n_tracks=n_tracks,
            is_multitrack=is_multitrack,
        )
        if rc_nf:
            audit_flags.append("non_finite_rc_predictions")
        secondary["rc_equivariance"] = rc_summary

    # Calibration summary (on masked positions, subsampled deterministically BEFORE float64 cast)
    if active_mask is not None:
        m_cal = _broadcast_mask_to_track(active_mask, y_true.shape)
        cal_yt_raw = y_true[m_cal]
        cal_yp_raw = y_pred[m_cal]
    else:
        cal_yt_raw = y_true.ravel()
        cal_yp_raw = y_pred.ravel()
    if cal_yt_raw.size > _MAX_CAL_SAMPLES:
        cal_idx = np.linspace(0, cal_yt_raw.size - 1, _MAX_CAL_SAMPLES, dtype=np.int64)
        cal_yt = np.asarray(cal_yt_raw[cal_idx], dtype=np.float64)
        cal_yp = np.asarray(cal_yp_raw[cal_idx], dtype=np.float64)
    else:
        cal_yt = np.asarray(cal_yt_raw, dtype=np.float64)
        cal_yp = np.asarray(cal_yp_raw, dtype=np.float64)
    cal = calibration_summary(cal_yt, cal_yp, n_bins=10)

    primary_score = _extract_primary_score(metric, secondary)

    # Paired block bootstrap
    bootstrap_ci: dict[str, Any] | None = None
    bootstrap_details: dict[str, Any] | None = None
    if baseline_predictions_path is not None and primary_score is not None:
        base_raw, base_row_ids = _load_prediction_payload(
            baseline_predictions_path, require_row_id=False
        )
        if base_raw.dtype == object or not np.issubdtype(base_raw.dtype, np.number):
            raise ValueError(f"Baseline predictions must be numeric, got {base_raw.dtype}")
        if is_windowed and label_row_ids is not None:
            y_base = _align_windowed_predictions(
                base_raw, base_row_ids, label_row_ids, expected_shape=y_true.shape
            )
        else:
            if base_raw.shape != y_true.shape:
                raise ValueError(
                    f"Baseline prediction shape {base_raw.shape} != expected {y_true.shape}"
                )
            y_base = base_raw

        if not np.isfinite(y_base).all():
            audit_flags.append("non_finite_baseline_predictions")
        elif require_unit and y_base.size > 0 and (
            bool(np.any(y_base < 0.0)) or bool(np.any(y_base > 1.0))
        ):
            audit_flags.append("out_of_unit_interval_baseline")
        else:
            bootstrap_ci, bootstrap_details = _run_bootstrap(
                metric=metric,
                y_true=y_true,
                y_pred=y_pred,
                y_base=y_base,
                mask=active_mask,
                is_windowed=is_windowed,
                is_multitrack=is_multitrack,
                is_multi_species=is_multi_species,
                n_tracks=n_tracks,
                labels=labels,
                config=config,
                n_resamples=n_resamples,
                seed=seed,
            )

    # Direction-safe Scaled Benchmark Score (SBS)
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

    meta_out: dict[str, Any] = {
        "target_columns": track_names,
        "geometry": geometry,
        "val_mask_applied": active_mask is not None,
    }
    if bootstrap_details is not None:
        meta_out["bootstrap_details"] = bootstrap_details

    return EvalReport(
        primary_metric=metric,
        higher_is_better=higher_is_better,
        primary_score=safe_finite_float(primary_score),
        secondary_metrics=sanitize_json_numbers(secondary),
        bootstrap_ci=sanitize_json_numbers(bootstrap_ci) if bootstrap_ci is not None else None,
        sbs_score=safe_finite_float(sbs_score),
        calibration=sanitize_json_numbers(cal),
        audit_flags=audit_flags,
        n_eval=n_eval,
        metadata=sanitize_json_numbers(meta_out),
    )


def compute_seq2initiation_trivial_floor(
    prepared: PreparedSplitFiles,
    *,
    primary_metric: str | None = None,
    task_config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate a no-parameter constant-mean training-signal predictor as SBS trivial floor."""
    config = _merge_config(prepared, task_config)
    default_metric = "epic.geom_mean" if config.preset == "epic" else "profile.geom_mean"
    metric = primary_metric or default_metric
    higher_is_better = resolve_seq2initiation_metric_direction(metric)
    require_unit = config.requires_unit_interval(metric) or metric.startswith("epic.")

    geometry = str(prepared.metadata.get("geometry", "windowed"))
    is_windowed = prepared.val_inputs_mount_dir is None and geometry == "windowed"
    track_names = list(prepared.target_columns)
    n_tracks = len(track_names)

    if is_windowed:
        train_arrs = _load_npz_dict(prepared.train_path)
        tr_targets = np.asarray(train_arrs["targets"], dtype=np.float32)
        is_multitrack = tr_targets.ndim == 4
        tr_view = tr_targets.transpose(1, 0, 2, 3) if is_multitrack else tr_targets[None, ...]
    else:
        with _open_regular_nofollow(prepared.train_path) as handle:
            tr_manifest = yaml.safe_load(handle)
        if not isinstance(tr_manifest, Mapping) or "targets" not in tr_manifest:
            raise ValueError(f"Native train manifest {prepared.train_path} missing 'targets'")
        targets_npy = prepared.train_path.parent / str(tr_manifest["targets"])
        with _open_regular_nofollow(targets_npy) as handle:
            tr_targets = np.asarray(np.load(handle, allow_pickle=False), dtype=np.float32)
        is_multitrack = tr_targets.ndim == 2
        tr_view = tr_targets if is_multitrack else tr_targets[None, :]

    constants: list[float] = []
    for t in range(n_tracks):
        vals = tr_view[t].astype(np.float64, copy=False).ravel()
        fin = vals[np.isfinite(vals)]
        c_val = float(np.mean(fin)) if fin.size > 0 else 0.0
        if require_unit:
            c_val = float(np.clip(c_val, 0.0, 1.0))
        constants.append(c_val)

    val_labels = _load_npz_dict(prepared.val_labels_path)
    val_shape = tuple(int(x) for x in val_labels["targets"].shape)
    const_preds = np.empty(val_shape, dtype=np.float32)
    if is_windowed:
        if is_multitrack:
            for t in range(n_tracks):
                const_preds[:, t, :, :] = np.float32(constants[t])
        else:
            const_preds[...] = np.float32(constants[0])
    else:
        if is_multitrack:
            for t in range(n_tracks):
                const_preds[t, :] = np.float32(constants[t])
        else:
            const_preds[...] = np.float32(constants[0])

    with tempfile.TemporaryDirectory(prefix="weave_init_floor_") as tmp_dir:
        tmp_path = Path(tmp_dir) / "const_preds.npz"
        payload: dict[str, Any] = {"preds": const_preds}
        if is_windowed and "row_id" in val_labels:
            payload["row_id"] = val_labels["row_id"]
        np.savez(tmp_path, **payload)
        report = evaluate_seq2initiation(
            prepared,
            tmp_path,
            primary_metric=metric,
            n_resamples=0,
            task_config=task_config,
        )

    score = report.primary_score if report.primary_score is not None else 0.0
    return sanitize_json_numbers(
        {
            "primary_metric": metric,
            "higher_is_better": higher_is_better,
            "primary_score": float(score),
            "constant_values": dict(zip(track_names, constants, strict=True)),
            "axes": report.secondary_metrics,
        }
    )


__all__ = [
    "METRIC_DIRECTIONS",
    "compute_seq2initiation_trivial_floor",
    "evaluate_seq2initiation",
    "resolve_seq2initiation_metric_direction",
]
