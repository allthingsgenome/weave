"""Sealed out-of-distribution (OOD) evaluators for `seq2initiation`."""

from __future__ import annotations

import math
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from weave.tasks.base import PreparedSplitFiles, sanitize_json_numbers
from weave.tasks.profile_stats import compute_epic_scores
from weave.tasks.seq2initiation.config import Seq2InitiationConfig
from weave.tasks.seq2initiation.data import _load_untrusted_prediction_payload
from weave.tasks.seq2initiation.metrics import (
    _align_windowed_predictions,
    _broadcast_mask_to_track,
    _decode_str_array,
    _load_npz_dict,
    _macro_average_dicts,
    _slice_mask_for_track,
    evaluate_seq2initiation,
)
from weave.tasks.stats import is_valid_group_value, pearson_r, spearman_r

_REF_STRINGS = frozenset({"ref", "reference", "wt", "wildtype", "0"})
_ALT_STRINGS = frozenset({"alt", "alternative", "alternate", "mut", "variant", "1"})


def _profile_jsd(p_vec: np.ndarray, q_vec: np.ndarray) -> float:
    """Compute sqrt(JSDiv_log2) in [0, 1] over joint (+, -) flattened vectors."""
    n = int(p_vec.size)
    if n == 0:
        return 0.0
    p = np.maximum(np.asarray(p_vec, dtype=np.float64).ravel(), 0.0)
    q = np.maximum(np.asarray(q_vec, dtype=np.float64).ravel(), 0.0)
    p_sum = float(np.sum(p))
    q_sum = float(np.sum(q))
    p_prob = p / p_sum if p_sum > 0.0 else np.full(n, 1.0 / float(n), dtype=np.float64)
    q_prob = q / q_sum if q_sum > 0.0 else np.full(n, 1.0 / float(n), dtype=np.float64)

    m_prob = 0.5 * (p_prob + q_prob)
    kl_pm = 0.0
    p_nz = p_prob > 0.0
    if bool(np.any(p_nz)):
        kl_pm = float(np.sum(p_prob[p_nz] * np.log2(p_prob[p_nz] / m_prob[p_nz])))
    kl_qm = 0.0
    q_nz = q_prob > 0.0
    if bool(np.any(q_nz)):
        kl_qm = float(np.sum(q_prob[q_nz] * np.log2(q_prob[q_nz] / m_prob[q_nz])))
    return float(math.sqrt(max(0.0, 0.5 * (kl_pm + kl_qm))))


def _sign_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float | None:
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    yp = np.asarray(y_pred, dtype=np.float64).ravel()
    mask = np.isfinite(yt) & np.isfinite(yp)
    yt_f = yt[mask]
    yp_f = yp[mask]
    if yt_f.size == 0:
        return None
    nz = yt_f != 0.0
    if bool(np.any(nz)):
        return float(np.mean(np.sign(yp_f[nz]) == np.sign(yt_f[nz])))
    return float(np.mean(np.sign(yp_f) == np.sign(yt_f)))


def _load_and_validate_ood_predictions(
    pred_path: Path,
    labels: Mapping[str, np.ndarray],
) -> tuple[np.ndarray, bool]:
    """Load and strictly validate OOD `.npz`/`.npy` predictions inside `python -I`.

    Returns `(aligned_preds, is_windowed_geometry)`.
    """
    y_true = np.asarray(labels["targets"])
    target_shape = tuple(int(x) for x in y_true.shape)
    bridged = (
        bool(np.asarray(labels["bridged_native"]).item())
        if "bridged_native" in labels
        else False
    )

    if bridged:
        n_windows = int(np.asarray(labels["n_windows"]).item())
        win_len = int(np.asarray(labels["window_len"]).item())
        is_multitrack = len(target_shape) == 4
        n_tracks = target_shape[1] if is_multitrack else 1
        expected_native_pos = 2 * n_windows * win_len
        native_shape = (
            (n_tracks, expected_native_pos) if is_multitrack else (expected_native_pos,)
        )
        max_elems = max(
            int(math.prod(native_shape)) if native_shape else 1,
            int(math.prod(target_shape)) if target_shape else 1,
        )
        budget_bytes = max(64, max_elems * 8)

        preds_raw, pred_row_ids = _load_untrusted_prediction_payload(
            pred_path,
            require_row_id=False,
            allowed_shapes=(native_shape, target_shape),
            expected_row_id_len=n_windows,
            load_optional_row_id="row_id" in labels,
            max_bytes=budget_bytes,
        )
        if preds_raw.dtype == object or not np.issubdtype(preds_raw.dtype, np.floating):
            raise ValueError(
                f"OOD predictions must have floating-point dtype, got {preds_raw.dtype}"
            )
        if not np.isfinite(preds_raw).all():
            raise ValueError("OOD predictions contain non-finite (NaN or Inf) values")

        if not is_multitrack and preds_raw.shape == (expected_native_pos,):
            half = n_windows * win_len
            plus_arr = preds_raw[:half].reshape(n_windows, win_len)
            minus_arr = preds_raw[half:].reshape(n_windows, win_len)
            return np.stack([plus_arr, minus_arr], axis=1), True
        if is_multitrack and preds_raw.shape == (n_tracks, expected_native_pos):
            half = n_windows * win_len
            plus_mt = preds_raw[:, :half].reshape(n_tracks, n_windows, win_len)
            minus_mt = preds_raw[:, half:].reshape(n_tracks, n_windows, win_len)
            return np.stack([plus_mt, minus_mt], axis=2).transpose(1, 0, 2, 3), True
        if preds_raw.shape == target_shape:
            if pred_row_ids is not None and "row_id" in labels:
                label_ids = _decode_str_array(labels["row_id"])
                return (
                    _align_windowed_predictions(
                        preds_raw, pred_row_ids, label_ids, expected_shape=target_shape
                    ),
                    True,
                )
            return preds_raw, True
        raise ValueError(
            f"Bridged OOD prediction shape {preds_raw.shape} does not match native "
            f"{native_shape} or windowed {target_shape}"
        )

    expected_elems = int(math.prod(target_shape)) if target_shape else 1
    budget_bytes = max(64, expected_elems * 8)

    is_windowed = "row_id" in labels and "total_positions" not in labels
    if is_windowed:
        label_ids = _decode_str_array(labels["row_id"])
        preds_raw, pred_row_ids = _load_untrusted_prediction_payload(
            pred_path,
            require_row_id=True,
            expected_shape=target_shape,
            expected_row_id_len=len(label_ids),
            max_bytes=budget_bytes,
        )
        if preds_raw.dtype == object or not np.issubdtype(preds_raw.dtype, np.floating):
            raise ValueError(
                f"OOD predictions must have floating-point dtype, got {preds_raw.dtype}"
            )
        if not np.isfinite(preds_raw).all():
            raise ValueError("OOD predictions contain non-finite (NaN or Inf) values")
        aligned = _align_windowed_predictions(
            preds_raw, pred_row_ids, label_ids, expected_shape=target_shape
        )
        return aligned, True

    preds_raw, _ = _load_untrusted_prediction_payload(
        pred_path,
        require_row_id=False,
        expected_shape=target_shape,
        max_bytes=budget_bytes,
    )
    if preds_raw.dtype == object or not np.issubdtype(preds_raw.dtype, np.floating):
        raise ValueError(
            f"OOD predictions must have floating-point dtype, got {preds_raw.dtype}"
        )
    if not np.isfinite(preds_raw).all():
        raise ValueError("OOD predictions contain non-finite (NaN or Inf) values")
    if preds_raw.shape != target_shape:
        raise ValueError(
            f"Native OOD prediction shape {preds_raw.shape} does not match expected {target_shape}"
        )
    return preds_raw, False


def _score_epic_masked_split_for_slice(
    yt: np.ndarray,
    yp: np.ndarray,
    mask: np.ndarray,
    *,
    score_scale: int,
    noise_threshold: float,
) -> dict[str, Any]:
    m = _broadcast_mask_to_track(mask, yt.shape)
    res = compute_epic_scores(
        yt[m],
        yp[m],
        score_scale=score_scale,
        noise_threshold=noise_threshold,
    )
    return {
        "geom_mean": res["geom_mean"],
        "prauc": res["prauc"],
        "spearman": res["spearman"],
        "rocauc": res["rocauc"],
        "pearson": res["pearson"],
        "mean_score": res["mean_score"],
        "n_valid": res["n_valid"],
        "n_positive": res["n_positive"],
        "n_negative": res["n_negative"],
        "q_gap": res["q_gap"],
    }


def _evaluate_epic_masked_split(
    labels: Mapping[str, np.ndarray],
    y_pred: np.ndarray,
    *,
    is_windowed: bool,
    config: Seq2InitiationConfig,
) -> dict[str, Any]:
    if "mask1" not in labels:
        raise ValueError("epic_masked_split suite requires 'mask1' in OOD labels")

    y_true = np.asarray(labels["targets"], dtype=np.float32)
    mask1 = np.asarray(labels["mask1"], dtype=bool)
    mask2 = np.asarray(labels["mask2"], dtype=bool) if "mask2" in labels else ~mask1
    total_mask = np.ones_like(mask1, dtype=bool)

    n_rows = int(y_true.shape[0]) if is_windowed else int(y_true.shape[-1])
    if y_pred.size > 0 and (bool(np.any(y_pred < 0.0)) or bool(np.any(y_pred > 1.0))):
        return {
            "suite": "epic_masked_split",
            "n_rows": n_rows,
            "audit_flags": ["out_of_unit_interval"],
            "mask": None,
            "inverted_mask": None,
            "total": None,
        }

    is_multitrack = (y_true.ndim == 4) if is_windowed else (y_true.ndim == 2)
    yt_tr = (
        (y_true.transpose(1, 0, 2, 3) if is_multitrack else y_true[None, ...])
        if is_windowed
        else (y_true if is_multitrack else y_true[None, :])
    )
    yp_tr = (
        (y_pred.transpose(1, 0, 2, 3) if is_multitrack else y_pred[None, ...])
        if is_windowed
        else (y_pred if is_multitrack else y_pred[None, :])
    )
    n_tracks = int(yt_tr.shape[0])

    species_slices: list[tuple[str, int, int]] = []
    if not is_windowed and "species_slice_names" in labels:
        sp_names = _decode_str_array(labels["species_slice_names"])
        sp_starts = np.asarray(labels["species_slice_starts"], dtype=np.int64).tolist()
        sp_ends = np.asarray(labels["species_slice_ends"], dtype=np.int64).tolist()
        species_slices = [
            (str(sp), int(s), int(e))
            for sp, s, e in zip(sp_names, sp_starts, sp_ends, strict=True)
        ]

    def _eval_mask_split(split_mask: np.ndarray) -> dict[str, Any]:
        track_dicts: list[dict[str, Any]] = []
        for t in range(n_tracks):
            mask_t = _slice_mask_for_track(
                split_mask,
                t,
                is_windowed=is_windowed,
                is_multitrack=is_multitrack,
                n_tracks=n_tracks,
            )
            assert mask_t is not None
            if len(species_slices) > 1:
                sp_dicts = [
                    _score_epic_masked_split_for_slice(
                        yt_tr[t, s:e],
                        yp_tr[t, s:e],
                        mask_t[s:e],
                        score_scale=config.score_scale,
                        noise_threshold=config.noise_threshold,
                    )
                    for _, s, e in species_slices
                ]
                sp_macro = _macro_average_dicts(sp_dicts)
                sp_macro["macro_geom_mean"] = sp_macro.get("geom_mean")
                sp_macro["macro_prauc"] = sp_macro.get("prauc")
                sp_macro["macro_spearman"] = sp_macro.get("spearman")
                track_dicts.append(sp_macro)
            else:
                track_dicts.append(
                    _score_epic_masked_split_for_slice(
                        yt_tr[t],
                        yp_tr[t],
                        mask_t,
                        score_scale=config.score_scale,
                        noise_threshold=config.noise_threshold,
                    )
                )
        return track_dicts[0] if len(track_dicts) == 1 else _macro_average_dicts(track_dicts)

    return {
        "suite": "epic_masked_split",
        "n_rows": n_rows,
        "audit_flags": [],
        "mask": _eval_mask_split(mask1),
        "inverted_mask": _eval_mask_split(mask2),
        "total": _eval_mask_split(total_mask),
    }


def _classify_roles(raw_roles: Sequence[Any]) -> list[str | None]:
    out: list[str | None] = []
    for raw in raw_roles:
        norm = is_valid_group_value(raw)
        if norm is None:
            out.append(None)
            continue
        low = norm.lower()
        if low in _REF_STRINGS:
            out.append("ref")
        elif low in _ALT_STRINGS:
            out.append("alt")
        else:
            out.append(None)
    return out


def _group_rows_for_variant_effect(
    labels: Mapping[str, np.ndarray],
    roles: Sequence[str | None],
) -> tuple[dict[str, list[int]], list[str | None] | None]:
    has_var = "variant_id" in labels
    has_grp = "group_id" in labels
    if not has_var and not has_grp:
        raise ValueError("variant_effect suite requires 'variant_id' or 'group_id' in OOD labels")

    def _collect(key: str) -> dict[str, list[int]]:
        vals = _decode_str_array(labels[key])
        buckets: dict[str, list[int]] = {}
        for idx, raw in enumerate(vals):
            gid = is_valid_group_value(raw)
            if gid is not None:
                buckets.setdefault(gid, []).append(idx)
        return buckets

    def _has_valid_pairs(buckets: Mapping[str, list[int]]) -> bool:
        for rows in buckets.values():
            has_r = any(roles[r] == "ref" for r in rows)
            has_a = any(roles[r] == "alt" for r in rows)
            if has_r and has_a:
                return True
        return False

    outer_groups: list[str | None] | None = None
    if has_var and has_grp:
        var_buckets = _collect("variant_id")
        if _has_valid_pairs(var_buckets):
            outer_groups = [is_valid_group_value(v) for v in _decode_str_array(labels["group_id"])]
            return var_buckets, outer_groups
        return _collect("group_id"), None
    if has_var:
        return _collect("variant_id"), None
    return _collect("group_id"), None


def _evaluate_variant_effect_single_track(
    yt: np.ndarray,  # (N, 2, L)
    yp: np.ndarray,  # (N, 2, L)
    pair_groups: Mapping[str, list[int]],
    roles: Sequence[str | None],
    outer_groups: Sequence[str | None] | None,
) -> dict[str, Any]:
    d_true_tot: list[float] = []
    d_pred_tot: list[float] = []
    d_true_plus: list[float] = []
    d_pred_plus: list[float] = []
    d_true_minus: list[float] = []
    d_pred_minus: list[float] = []
    obs_shift_jsds: list[float] = []
    pred_shift_jsds: list[float] = []
    alt_jsds: list[float] = []
    group_pair_indices: dict[str, list[int]] = {}

    for gid, rows in pair_groups.items():
        ref_rows = [r for r in rows if roles[r] == "ref"]
        alt_rows = [r for r in rows if roles[r] == "alt"]
        if not ref_rows or not alt_rows:
            continue

        ref_t = np.mean(yt[ref_rows], axis=0)
        ref_p = np.maximum(np.mean(yp[ref_rows], axis=0), 0.0)

        ref_t_plus = max(0.0, float(np.sum(ref_t[0])))
        ref_t_minus = max(0.0, float(np.sum(ref_t[1])))
        ref_t_tot = ref_t_plus + ref_t_minus

        ref_p_plus = max(0.0, float(np.sum(ref_p[0])))
        ref_p_minus = max(0.0, float(np.sum(ref_p[1])))
        ref_p_tot = ref_p_plus + ref_p_minus

        for a_idx in alt_rows:
            alt_t = yt[a_idx]
            alt_p = np.maximum(yp[a_idx], 0.0)

            alt_t_plus = max(0.0, float(np.sum(alt_t[0])))
            alt_t_minus = max(0.0, float(np.sum(alt_t[1])))
            alt_t_tot = alt_t_plus + alt_t_minus

            alt_p_plus = max(0.0, float(np.sum(alt_p[0])))
            alt_p_minus = max(0.0, float(np.sum(alt_p[1])))
            alt_p_tot = alt_p_plus + alt_p_minus

            pair_pos = len(d_true_tot)
            d_true_tot.append(math.log1p(alt_t_tot) - math.log1p(ref_t_tot))
            d_pred_tot.append(math.log1p(alt_p_tot) - math.log1p(ref_p_tot))
            d_true_plus.append(math.log1p(alt_t_plus) - math.log1p(ref_t_plus))
            d_pred_plus.append(math.log1p(alt_p_plus) - math.log1p(ref_p_plus))
            d_true_minus.append(math.log1p(alt_t_minus) - math.log1p(ref_t_minus))
            d_pred_minus.append(math.log1p(alt_p_minus) - math.log1p(ref_p_minus))

            obs_shift_jsds.append(_profile_jsd(alt_t, ref_t))
            pred_shift_jsds.append(_profile_jsd(alt_p, ref_p))
            alt_jsds.append(_profile_jsd(alt_p, alt_t))

            outer_gid = (
                outer_groups[a_idx]
                if outer_groups is not None and outer_groups[a_idx] is not None
                else gid
            )
            assert outer_gid is not None
            group_pair_indices.setdefault(outer_gid, []).append(pair_pos)

    dt_arr = np.asarray(d_true_tot, dtype=np.float64)
    dp_arr = np.asarray(d_pred_tot, dtype=np.float64)
    dtp_arr = np.asarray(d_true_plus, dtype=np.float64)
    dpp_arr = np.asarray(d_pred_plus, dtype=np.float64)
    dtm_arr = np.asarray(d_true_minus, dtype=np.float64)
    dpm_arr = np.asarray(d_pred_minus, dtype=np.float64)

    per_group: dict[str, dict[str, Any]] = {}
    grp_pearsons: list[float] = []
    grp_spearmans: list[float] = []
    for grp_id, idxs in group_pair_indices.items():
        idx_arr = np.asarray(idxs, dtype=np.int64)
        gt = dt_arr[idx_arr]
        gp = dp_arr[idx_arr]
        g_pr = pearson_r(gt, gp)
        g_sr = spearman_r(gt, gp)
        g_sa = _sign_accuracy(gt, gp)
        per_group[grp_id] = {
            "n_pairs": int(idx_arr.size),
            "pearson_r": g_pr,
            "spearman_r": g_sr,
            "sign_accuracy": g_sa,
        }
        if g_pr is not None:
            grp_pearsons.append(g_pr)
        if g_sr is not None:
            grp_spearmans.append(g_sr)

    overall_pr = pearson_r(dt_arr, dp_arr)
    overall_sr = spearman_r(dt_arr, dp_arr)
    overall_sa = _sign_accuracy(dt_arr, dp_arr)

    return {
        "n_pairs": int(dt_arr.size),
        "n_groups": len(per_group),
        "delta_log_count": {
            "pearson_r": overall_pr,
            "spearman_r": overall_sr,
            "sign_accuracy": overall_sa,
            "per_group_mean_pearson_r": float(np.mean(grp_pearsons)) if grp_pearsons else None,
            "per_group_median_pearson_r": float(np.median(grp_pearsons)) if grp_pearsons else None,
            "per_group_mean_spearman_r": float(np.mean(grp_spearmans)) if grp_spearmans else None,
            "per_group_median_spearman_r": (
                float(np.median(grp_spearmans)) if grp_spearmans else None
            ),
        },
        "delta_log_count_plus": {
            "pearson_r": pearson_r(dtp_arr, dpp_arr),
            "spearman_r": spearman_r(dtp_arr, dpp_arr),
            "sign_accuracy": _sign_accuracy(dtp_arr, dpp_arr),
        },
        "delta_log_count_minus": {
            "pearson_r": pearson_r(dtm_arr, dpm_arr),
            "spearman_r": spearman_r(dtm_arr, dpm_arr),
            "sign_accuracy": _sign_accuracy(dtm_arr, dpm_arr),
        },
        "profile_shift": {
            "jsd_pearson_r": pearson_r(
                np.asarray(obs_shift_jsds, dtype=np.float64),
                np.asarray(pred_shift_jsds, dtype=np.float64),
            ),
            "mean_alt_jsd": float(np.mean(alt_jsds)) if alt_jsds else None,
        },
        "per_group": per_group,
    }


def _evaluate_variant_effect(
    suite_name: str,
    labels: Mapping[str, np.ndarray],
    y_pred: np.ndarray,
) -> dict[str, Any]:
    if "allele_role" not in labels:
        raise ValueError(f"{suite_name} OOD suite requires 'allele_role' in OOD labels")
    y_true = np.asarray(labels["targets"], dtype=np.float32)
    if y_true.ndim not in (3, 4) or y_pred.shape != y_true.shape:
        raise ValueError(
            f"variant_effect requires windowed (N,2,L) or (N,T,2,L) arrays, "
            f"got true={y_true.shape}, pred={y_pred.shape}"
        )

    roles = _classify_roles(_decode_str_array(labels["allele_role"]))
    pair_groups, outer_groups = _group_rows_for_variant_effect(labels, roles)

    is_multitrack = y_true.ndim == 4
    n_rows = int(y_true.shape[0])
    track_names = (
        _decode_str_array(labels["track_names"])
        if "track_names" in labels
        else (
            [f"track_{t}" for t in range(y_true.shape[1])]
            if is_multitrack
            else ["initiation"]
        )
    )

    yt_tr = y_true.transpose(1, 0, 2, 3) if is_multitrack else y_true[None, ...]
    yp_tr = y_pred.transpose(1, 0, 2, 3) if is_multitrack else y_pred[None, ...]

    per_track: dict[str, dict[str, Any]] = {}
    for t, tname in enumerate(track_names):
        per_track[tname] = _evaluate_variant_effect_single_track(
            yt_tr[t],
            yp_tr[t],
            pair_groups=pair_groups,
            roles=roles,
            outer_groups=outer_groups,
        )

    if len(track_names) == 1:
        summary = dict(per_track[track_names[0]])
    else:
        t_list = list(per_track.values())
        summary = {
            "n_pairs": t_list[0]["n_pairs"],
            "n_groups": t_list[0]["n_groups"],
            "delta_log_count": _macro_average_dicts([x["delta_log_count"] for x in t_list]),
            "delta_log_count_plus": _macro_average_dicts(
                [x["delta_log_count_plus"] for x in t_list]
            ),
            "delta_log_count_minus": _macro_average_dicts(
                [x["delta_log_count_minus"] for x in t_list]
            ),
            "profile_shift": _macro_average_dicts([x["profile_shift"] for x in t_list]),
            "per_group": t_list[0]["per_group"],
            "per_track": per_track,
        }

    return {
        "suite": suite_name,
        "n_rows": n_rows,
        "audit_flags": [],
        **summary,
        "overall_pearson_r": summary["delta_log_count"]["pearson_r"],
        "overall_spearman_r": summary["delta_log_count"]["spearman_r"],
    }


def _evaluate_profile_suite(
    suite_name: str,
    prepared: PreparedSplitFiles,
    labels_path: Path,
    labels: Mapping[str, np.ndarray],
    y_pred: np.ndarray,
    *,
    is_windowed: bool,
    primary_metric: str | None,
    merged_cfg: Mapping[str, Any],
) -> dict[str, Any]:
    y_true = np.asarray(labels["targets"])
    is_multitrack = (y_true.ndim == 4) if is_windowed else (y_true.ndim == 2)
    track_names = (
        _decode_str_array(labels["track_names"])
        if "track_names" in labels
        else list(prepared.target_columns)
    )
    has_multi_sp = (
        not is_windowed
        and "species_slice_names" in labels
        and len(labels["species_slice_names"]) > 1
    ) or (
        is_windowed
        and "species" in labels
        and len(set(_decode_str_array(labels["species"]))) > 1
    )
    geometry = "windowed" if is_windowed else ("multi_species" if has_multi_sp else "native")
    n_val = int(y_true.shape[0]) if is_windowed else int(y_true.shape[-1])

    with tempfile.TemporaryDirectory(prefix=f"weave_ood_{suite_name}_") as tmp_dir:
        tmp_root = Path(tmp_dir)
        pred_file = tmp_root / "aligned_preds.npz"
        pred_payload: dict[str, Any] = {"preds": np.ascontiguousarray(y_pred)}
        if is_windowed and "row_id" in labels:
            pred_payload["row_id"] = labels["row_id"]
        np.savez(pred_file, **pred_payload)

        effective_labels_path = labels_path
        if is_windowed and bool(
            np.asarray(labels["bridged_native"]).item() if "bridged_native" in labels else False
        ):
            # Rewrite clean windowed labels copy without bridged_native metadata
            effective_labels_path = tmp_root / "clean_labels.npz"
            clean_lbl: dict[str, Any] = {
                k: v for k, v in labels.items() if k != "bridged_native"
            }
            np.savez(effective_labels_path, **clean_lbl)

        suite_meta: dict[str, Any] = {
            **prepared.metadata,
            "geometry": geometry,
            "track_names": track_names,
            "n_tracks": len(track_names),
            "is_multitrack": is_multitrack,
            "total_positions": int(y_true.size if not is_multitrack else y_true.shape[-1])
            if not is_windowed
            else int(y_true.shape[0] * 2 * y_true.shape[-1]),
            "expected_val_shape": list(y_true.shape),
            "rc_probe_map_path": None,
        }
        mount_dir = (
            None
            if is_windowed
            else (prepared.ood_inputs_mount_dirs.get(suite_name) or labels_path.parent)
        )
        suite_prep = prepared.model_copy(
            update={
                "target_columns": track_names,
                "val_inputs_path": prepared.ood_inputs_paths.get(
                    suite_name, prepared.val_inputs_path
                ),
                "val_labels_path": effective_labels_path,
                "val_inputs_mount_dir": mount_dir,
                "val_permutation_path": None,
                "rc_val_inputs_path": None,
                "rc_val_inputs_mount_dir": None,
                "n_val": n_val,
                "metadata": suite_meta,
            }
        )
        report = evaluate_seq2initiation(
            suite_prep,
            pred_file,
            primary_metric=primary_metric,
            n_resamples=0,
            task_config={**dict(merged_cfg), "val_mask": "all"},
        )
    return report.model_dump(mode="json")


def evaluate_seq2initiation_ood(
    prepared: PreparedSplitFiles,
    ood_predictions: Mapping[str, Path],
    *,
    task_config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate sealed OOD suites inside `python -I` with strict payload validation."""
    merged_cfg: dict[str, Any] = {}
    if isinstance(prepared.metadata.get("config"), Mapping):
        merged_cfg.update(dict(prepared.metadata["config"]))
    if task_config:
        merged_cfg.update(dict(task_config))
    config = Seq2InitiationConfig.from_mapping(merged_cfg)

    raw_pm = merged_cfg.get("primary_metric")
    primary_metric = str(raw_pm) if isinstance(raw_pm, str) and raw_pm else None

    results: dict[str, Any] = {}
    for suite, pred_path in sorted(ood_predictions.items()):
        if suite not in prepared.ood_labels_paths:
            avail = sorted(prepared.ood_labels_paths)
            raise KeyError(
                f"OOD suite {suite!r} not prepared in dataset (available: {avail})"
            )

        labels_path = prepared.ood_labels_paths[suite]
        labels = _load_npz_dict(labels_path)
        y_pred, is_windowed = _load_and_validate_ood_predictions(pred_path, labels)

        if suite == "epic_masked_split":
            res = _evaluate_epic_masked_split(
                labels, y_pred, is_windowed=is_windowed, config=config
            )
            results[suite] = sanitize_json_numbers(res)
            continue

        if suite == "variant_effect" or (
            suite not in ("heldout_test", "cross_species")
            and "allele_role" in labels
            and ("variant_id" in labels or "group_id" in labels)
        ):
            res = _evaluate_variant_effect(suite, labels, y_pred)
            results[suite] = sanitize_json_numbers(res)
            continue

        res = _evaluate_profile_suite(
            suite,
            prepared,
            labels_path,
            labels,
            y_pred,
            is_windowed=is_windowed,
            primary_metric=primary_metric,
            merged_cfg=merged_cfg,
        )
        results[suite] = sanitize_json_numbers(res)

    return sanitize_json_numbers(results)


__all__ = ["evaluate_seq2initiation_ood"]
