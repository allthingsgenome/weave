"""Reusable O(N)-memory 1D-profile statistical primitives and block bootstrap.

Provides verbatim `autosome-ru/EPIC_scoring/scorer.py` parity (< 1e-12) for
quantized `[0, 1]` EPIC metrics alongside continuous unquantized profile
metrics, multiscale `log1p` Pearson, active-window profile shape & strand
directionality metrics, IBIS 4-step log-rank aggregation, and 50 kb
genomic-block paired bootstrap.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.sparse import csr_matrix
from scipy.special import gammaln
from scipy.stats import rankdata

from weave.tasks.stats import BootstrapResult, pearson_r, safe_finite_float

_ACTIVE_METRIC_KEYS: tuple[str, ...] = (
    "active.jsd",
    "active.cosine",
    "active.profile_pearson",
    "active.log_count_pearson",
    "active.log_count_spearman",
    "active.poisson_nll",
    "strand.dir_r",
    "strand.dominant_acc",
)


def denoise_valid_mask(y_true: np.ndarray, *, noise_threshold: float = 0.0) -> np.ndarray:
    """Return boolean mask of valid positions excluding `0 < y_true <= noise_threshold`."""
    if not math.isfinite(noise_threshold) or noise_threshold < 0.0:
        raise ValueError(f"noise_threshold must be finite and >= 0, got {noise_threshold!r}")
    yt = np.asarray(y_true, dtype=np.float64)
    return np.isfinite(yt) & ((yt == 0.0) | (yt > float(noise_threshold)))


def quantize_unit_interval(
    y_pred: np.ndarray,
    *,
    score_scale: int = 100_000,
) -> tuple[np.ndarray, np.ndarray]:
    """Validate `[0, 1]` finite predictions and quantize to `score_scale` bins."""
    if score_scale < 1:
        raise ValueError(f"score_scale must be >= 1, got {score_scale!r}")
    yp = np.asarray(y_pred, dtype=np.float64)
    if yp.size > 0:
        if not bool(np.all(np.isfinite(yp))):
            raise ValueError("y_pred contains non-finite values")
        if bool(np.any(yp < 0.0)) or bool(np.any(yp > 1.0)):
            raise ValueError("y_pred contains values outside [0.0, 1.0]")
    scale_f = float(score_scale)
    bins = np.rint(yp * scale_f).astype(np.int64)
    if bins.size > 0:
        bins = np.clip(bins, 0, score_scale)
    y_quant = bins.astype(np.float64) / scale_f
    return bins, y_quant


def histogram_prauc_rocauc(pos_counts: np.ndarray, neg_counts: np.ndarray) -> dict[str, float]:
    """Compute exact tie-aware PR-AUC and ROC-AUC from aligned ascending score-bin histograms."""
    pos_arr = np.asarray(pos_counts, dtype=np.float64).ravel()
    neg_arr = np.asarray(neg_counts, dtype=np.float64).ravel()
    if pos_arr.shape != neg_arr.shape:
        raise ValueError(
            f"Histogram shape mismatch: pos_counts {pos_arr.shape} vs neg_counts {neg_arr.shape}"
        )
    if pos_arr.size == 0:
        return {"prauc": 0.0, "rocauc": 0.0}
    if bool(np.any(pos_arr < 0.0)) or bool(np.any(neg_arr < 0.0)):
        raise ValueError("Histogram counts must be non-negative")

    total_pos = float(np.sum(pos_arr))
    total_neg = float(np.sum(neg_arr))
    if total_pos <= 0.0 or total_neg <= 0.0:
        return {"prauc": 0.0, "rocauc": 0.0}

    active = (pos_arr > 0.0) | (neg_arr > 0.0)
    pos_act = pos_arr[active]
    neg_act = neg_arr[active]

    # ROC-AUC: low-to-high sweep with half-credit on ties
    neg_below = np.cumsum(neg_act) - neg_act
    auc_num = float(np.sum(pos_act * (neg_below + 0.5 * neg_act)))
    rocauc = float(auc_num / (total_pos * total_neg))

    # PR-AUC: high-to-low sweep matching `average_precision_score` / `scorer.py`
    pos_rev = pos_act[::-1]
    neg_rev = neg_act[::-1]
    tp_cum = np.cumsum(pos_rev)
    seen_cum = np.cumsum(pos_rev + neg_rev)
    nz = pos_rev > 0.0
    prauc = float(np.sum((tp_cum[nz] / seen_cum[nz]) * (pos_rev[nz] / total_pos)))
    return {"prauc": prauc, "rocauc": rocauc}


def _build_monotone_cut_points(yp: np.ndarray, *, fine_bins: int) -> np.ndarray:
    """Build strictly increasing interior cut points preserving tail resolution."""
    n = int(yp.size)
    ymin = float(np.min(yp))
    ymax = float(np.max(yp))
    sample_size = min(n, 2_000_000)
    sample = yp[np.linspace(0, n - 1, sample_size, dtype=np.int64)]
    n_part = max(2, fine_bins // 3)
    parts: list[np.ndarray] = [
        np.array([ymin], dtype=np.float64),
        np.quantile(sample, np.linspace(0.0, 1.0, n_part)),
        np.linspace(ymin, ymax, n_part),
    ]
    above_min = sample[sample > ymin]
    if above_min.size > 0:
        parts.append(np.quantile(above_min, np.linspace(0.0, 1.0, n_part)))
        min_pos = float(np.min(above_min))
        if ymin >= 0.0 and min_pos > 0.0 and ymax > min_pos:
            parts.append(np.geomspace(min_pos, ymax, n_part))

    edges = np.unique(np.concatenate(parts))
    edges = edges[edges < ymax]
    if edges.size == 0 or edges[0] > ymin:
        edges = np.unique(np.concatenate([np.array([ymin], dtype=np.float64), edges]))
    max_edges = max(1, fine_bins - 1)
    if edges.size > max_edges:
        keep = np.unique(np.linspace(0, edges.size - 1, max_edges, dtype=np.int64))
        edges = edges[keep]
        if edges[0] > ymin:
            edges[0] = ymin
    return edges


def continuous_prauc_rocauc(
    y_true_pos_mask: np.ndarray,
    y_pred: np.ndarray,
    *,
    exact_limit: int = 5_000_000,
    fine_bins: int = 1_000_000,
) -> dict[str, float]:
    """Compute exact tie-aware PR-AUC/ROC-AUC up to `exact_limit`, else fine-binned."""
    if exact_limit < 1:
        raise ValueError(f"exact_limit must be >= 1, got {exact_limit!r}")
    if fine_bins < 2:
        raise ValueError(f"fine_bins must be >= 2, got {fine_bins!r}")

    pos_mask = np.asarray(y_true_pos_mask, dtype=bool).ravel()
    yp = np.asarray(y_pred, dtype=np.float64).ravel()
    if pos_mask.shape != yp.shape:
        raise ValueError(f"Shape mismatch: y_true_pos_mask {pos_mask.shape} vs y_pred {yp.shape}")
    if yp.size > 0 and not bool(np.all(np.isfinite(yp))):
        raise ValueError("y_pred contains non-finite values")

    n = int(yp.size)
    total_pos = int(np.count_nonzero(pos_mask))
    total_neg = n - total_pos
    if total_pos == 0 or total_neg == 0:
        return {"prauc": 0.0, "rocauc": 0.0}

    if n <= exact_limit:
        order = np.argsort(yp, kind="mergesort")
        yp_sorted = yp[order]
        pos_sorted = pos_mask[order].astype(np.int64)
        diff_idx = np.flatnonzero(yp_sorted[1:] != yp_sorted[:-1]) + 1
        starts = np.concatenate((np.array([0], dtype=np.int64), diff_idx))
        ends = np.concatenate((diff_idx, np.array([n], dtype=np.int64)))
        pos_counts = np.add.reduceat(pos_sorted, starts)
        neg_counts = (ends - starts) - pos_counts
        return histogram_prauc_rocauc(pos_counts, neg_counts)

    ymin = float(np.min(yp))
    ymax = float(np.max(yp))
    if ymin == ymax:
        return histogram_prauc_rocauc(
            np.array([total_pos], dtype=np.int64),
            np.array([total_neg], dtype=np.int64),
        )

    edges = _build_monotone_cut_points(yp, fine_bins=fine_bins)
    n_bins = int(edges.size) + 1
    pos_hist = np.zeros(n_bins, dtype=np.int64)
    neg_hist = np.zeros(n_bins, dtype=np.int64)
    chunk_size = 2_000_000
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        b_idx = np.searchsorted(edges, yp[start:end], side="left")
        pm = pos_mask[start:end]
        pos_hist += np.bincount(b_idx[pm], minlength=n_bins)
        neg_hist += np.bincount(b_idx[~pm], minlength=n_bins)
    return histogram_prauc_rocauc(pos_hist, neg_hist)


def positives_rank_metrics(
    y_true_pos: np.ndarray,
    y_pred_pos: np.ndarray,
    *,
    epic_zero_fallback: bool = True,
) -> dict[str, float | None]:
    """Compute dense-rank Spearman, average-rank Spearman, and Pearson on positive positions."""
    yt_raw = np.asarray(y_true_pos, dtype=np.float64).ravel()
    yp_raw = np.asarray(y_pred_pos, dtype=np.float64).ravel()
    if yt_raw.shape != yp_raw.shape:
        raise ValueError(
            f"Shape mismatch: y_true_pos {yt_raw.shape} vs y_pred_pos {yp_raw.shape}"
        )

    finite = np.isfinite(yt_raw) & np.isfinite(yp_raw)
    yt = yt_raw[finite]
    yp = yp_raw[finite]

    fallback: float | None = 0.0 if epic_zero_fallback else None
    if yt.size < 2:
        return {
            "spearman_dense": fallback,
            "spearman_avg": fallback,
            "pearson": fallback,
        }

    ry_dense = np.asarray(rankdata(yt, method="dense"), dtype=np.float64)
    rp_dense = np.asarray(rankdata(yp, method="dense"), dtype=np.float64)
    ry_avg = np.asarray(rankdata(yt, method="average"), dtype=np.float64)
    rp_avg = np.asarray(rankdata(yp, method="average"), dtype=np.float64)

    sp_dense = pearson_r(ry_dense, rp_dense)
    sp_avg = pearson_r(ry_avg, rp_avg)
    pr = pearson_r(yt, yp)

    return {
        "spearman_dense": fallback if sp_dense is None else sp_dense,
        "spearman_avg": fallback if sp_avg is None else sp_avg,
        "pearson": fallback if pr is None else pr,
    }


def compute_epic_scores(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    score_scale: int = 100_000,
    noise_threshold: float = 0.0,
) -> dict[str, Any]:
    """Compute quantized `[0, 1]` EPIC scores with `scorer.py` parity and `q_gap` diagnostics."""
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    yp = np.asarray(y_pred, dtype=np.float64).ravel()
    if yt.shape != yp.shape:
        raise ValueError(f"Shape mismatch: y_true {yt.shape} vs y_pred {yp.shape}")

    bins, y_quant = quantize_unit_interval(yp, score_scale=score_scale)
    valid = denoise_valid_mask(yt, noise_threshold=noise_threshold)

    yt_valid = yt[valid]
    yp_valid = yp[valid]
    bins_valid = bins[valid]
    yq_valid = y_quant[valid]

    pos_mask = yt_valid > 0.0
    n_bins = score_scale + 1
    pos_counts = np.bincount(bins_valid[pos_mask], minlength=n_bins)
    neg_counts = np.bincount(bins_valid[~pos_mask], minlength=n_bins)

    hist = histogram_prauc_rocauc(pos_counts, neg_counts)
    prauc = float(hist["prauc"])
    rocauc = float(hist["rocauc"])

    q_ranks = positives_rank_metrics(
        yt_valid[pos_mask], yq_valid[pos_mask], epic_zero_fallback=True
    )
    spearman = 0.0 if q_ranks["spearman_dense"] is None else float(q_ranks["spearman_dense"])
    spearman_avg = 0.0 if q_ranks["spearman_avg"] is None else float(q_ranks["spearman_avg"])
    pearson = 0.0 if q_ranks["pearson"] is None else float(q_ranks["pearson"])

    geom_mean = float(math.sqrt(max(prauc, 0.0) * max(spearman, 0.0)))
    mean_score = float(0.5 * (prauc + max(spearman, 0.0)))

    unq_cont = continuous_prauc_rocauc(pos_mask, yp_valid)
    unq_ranks = positives_rank_metrics(
        yt_valid[pos_mask], yp_valid[pos_mask], epic_zero_fallback=True
    )
    unq_prauc = float(unq_cont["prauc"])
    unq_spearman = (
        0.0 if unq_ranks["spearman_dense"] is None else float(unq_ranks["spearman_dense"])
    )

    unique_quantized_levels = int(np.count_nonzero(pos_counts + neg_counts))
    positive_unique_levels = int(np.count_nonzero(pos_counts))

    q_gap: dict[str, Any] = {
        "unquantized_prauc": unq_prauc,
        "unquantized_spearman_dense": unq_spearman,
        "quantization_prauc_loss": float(unq_prauc - prauc),
        "quantization_spearman_loss": float(unq_spearman - spearman),
        "unique_quantized_levels": unique_quantized_levels,
        "positive_unique_levels": positive_unique_levels,
    }

    return {
        "prauc": prauc,
        "rocauc": rocauc,
        "spearman": spearman,
        "spearman_avg": spearman_avg,
        "pearson": pearson,
        "geom_mean": geom_mean,
        "mean_score": mean_score,
        "n_valid": int(yt_valid.size),
        "n_positive": int(np.count_nonzero(pos_mask)),
        "n_negative": int(yt_valid.size - np.count_nonzero(pos_mask)),
        "q_gap": q_gap,
        **q_gap,
    }


def compute_ibis_log_rank_scores(
    team_species_submissions: Mapping[str, Mapping[str, Sequence[Mapping[str, float]]]],
) -> dict[str, Any]:
    """Aggregate multi-team, multi-species EPIC submissions via the 4-step IBIS log-rank."""
    teams = sorted(team_species_submissions.keys())
    species_list = sorted(
        {
            sp
            for species_map in team_species_submissions.values()
            for sp in species_map
        }
    )
    if not teams or not species_list:
        return {
            "rank3": {},
            "log_rank_sum": {},
            "rank2": {},
            "species_details": {},
        }

    rank2_by_species: dict[str, dict[str, int]] = {}
    species_details: dict[str, dict[str, Any]] = {}

    for species in species_list:
        flat_subs: list[tuple[str, int, float, float]] = []
        for team in teams:
            subs = team_species_submissions.get(team, {}).get(species, ())
            for idx, sub in enumerate(subs):
                prauc = safe_finite_float(sub.get("prauc"))
                spearman = safe_finite_float(sub.get("spearman"))
                if prauc is None or spearman is None:
                    raise ValueError(
                        f"Submission for team={team!r}, species={species!r}, idx={idx} "
                        "must have finite 'prauc' and 'spearman'"
                    )
                flat_subs.append((team, idx, prauc, spearman))

        if not flat_subs:
            rank2_by_species[species] = {team: 1 for team in teams}
            species_details[species] = {
                "n_scored_teams": 0,
                "submissions": [],
                "team_rank2": dict(rank2_by_species[species]),
            }
            continue

        prauc_arr = np.array([item[2] for item in flat_subs], dtype=np.float64)
        spear_arr = np.array([item[3] for item in flat_subs], dtype=np.float64)

        # Step 1: per-species dense descending ranks (1 = best)
        r0_prauc = np.asarray(rankdata(-prauc_arr, method="dense"), dtype=np.int64)
        r0_spear = np.asarray(rankdata(-spear_arr, method="dense"), dtype=np.int64)

        # Step 2: natural-log rank sum, dense-ranked ascending -> rank1
        log_sums = np.log(r0_prauc.astype(np.float64)) + np.log(r0_spear.astype(np.float64))
        rank1_arr = np.asarray(rankdata(log_sums, method="dense"), dtype=np.int64)

        best_rank1_by_team: dict[str, int] = {}
        sub_records: list[dict[str, Any]] = []
        for pos, (team, idx, prauc, spearman) in enumerate(flat_subs):
            r1 = int(rank1_arr[pos])
            sub_records.append(
                {
                    "team": team,
                    "submission_index": idx,
                    "prauc": prauc,
                    "spearman": spearman,
                    "r0_prauc": int(r0_prauc[pos]),
                    "r0_spearman": int(r0_spear[pos]),
                    "log_rank_sum": float(log_sums[pos]),
                    "rank1": r1,
                }
            )
            prev = best_rank1_by_team.get(team)
            if prev is None or r1 < prev:
                best_rank1_by_team[team] = r1

        # Step 3: lowest rank1 per team dense-ranked ascending -> rank2; missing = N_scored + 1
        scored_teams = sorted(best_rank1_by_team.keys())
        n_scored = len(scored_teams)
        best_r1_vec = np.array([best_rank1_by_team[t] for t in scored_teams], dtype=np.int64)
        rank2_scored = np.asarray(rankdata(best_r1_vec, method="dense"), dtype=np.int64)

        sp_rank2: dict[str, int] = {}
        for pos, team in enumerate(scored_teams):
            sp_rank2[team] = int(rank2_scored[pos])
        penalty_rank = n_scored + 1
        for team in teams:
            if team not in sp_rank2:
                sp_rank2[team] = penalty_rank

        rank2_by_species[species] = sp_rank2
        species_details[species] = {
            "n_scored_teams": n_scored,
            "submissions": sub_records,
            "team_rank2": sp_rank2,
        }

    # Step 4: across species sum ln(rank2_s) dense-ranked ascending -> rank3
    total_log_rank: dict[str, float] = {}
    for team in teams:
        total_log_rank[team] = float(
            sum(math.log(float(rank2_by_species[sp][team])) for sp in species_list)
        )
    team_totals = np.array([total_log_rank[t] for t in teams], dtype=np.float64)
    rank3_arr = np.asarray(rankdata(team_totals, method="dense"), dtype=np.int64)
    rank3 = {team: int(rank3_arr[pos]) for pos, team in enumerate(teams)}

    return {
        "rank3": rank3,
        "log_rank_sum": total_log_rank,
        "rank2": rank2_by_species,
        "species_details": species_details,
    }


def _pool_intervals_for_bin(
    yt: np.ndarray,
    yp: np.ndarray,
    interval_lengths: Sequence[int],
    bin_size: int,
    block_ids: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Pool non-overlapping `bin_size` bins strictly within each interval."""
    true_chunks: list[np.ndarray] = []
    pred_chunks: list[np.ndarray] = []
    blk_chunks: list[np.ndarray] = []
    offset = 0
    for length in interval_lengths:
        n_bins = length // bin_size
        if n_bins > 0:
            usable = n_bins * bin_size
            t_slice = yt[offset : offset + usable].reshape(n_bins, bin_size)
            p_slice = yp[offset : offset + usable].reshape(n_bins, bin_size)
            true_chunks.append(np.sum(t_slice, axis=1))
            pred_chunks.append(np.sum(p_slice, axis=1))
            if block_ids is not None:
                blk_chunks.append(block_ids[offset : offset + usable : bin_size])
        offset += length

    if not true_chunks:
        empty = np.empty(0, dtype=np.float64)
        empty_blk = np.empty(0, dtype=np.int64) if block_ids is not None else None
        return empty, empty, empty_blk

    t_pooled = np.concatenate(true_chunks)
    p_pooled = np.concatenate(pred_chunks)
    b_pooled = np.concatenate(blk_chunks) if block_ids is not None else None
    return t_pooled, p_pooled, b_pooled


def multiscale_log1p_pearson(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    interval_lengths: Sequence[int],
    *,
    bin_sizes: Sequence[int] = (10, 100, 1000),
) -> dict[str, float | None]:
    """Compute pooled `log1p` Pearson within intervals without crossing boundaries."""
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    yp = np.asarray(y_pred, dtype=np.float64).ravel()
    if yt.shape != yp.shape:
        raise ValueError(f"Shape mismatch: y_true {yt.shape} vs y_pred {yp.shape}")

    lengths = [int(x) for x in interval_lengths]
    if any(x < 0 for x in lengths):
        raise ValueError("interval_lengths must be non-negative")
    if sum(lengths) != yt.size:
        raise ValueError(
            f"sum(interval_lengths) ({sum(lengths)}) != y_true.size ({yt.size})"
        )
    bins = [int(b) for b in bin_sizes]
    if any(b < 1 for b in bins):
        raise ValueError("All bin_sizes must be >= 1")

    out: dict[str, float | None] = {}
    for b in bins:
        t_pooled, p_pooled, _ = _pool_intervals_for_bin(yt, yp, lengths, b)
        key = f"multiscale.{b}bp_pearson"
        if t_pooled.size < 2:
            out[key] = None
            continue
        with np.errstate(invalid="ignore"):
            lt = np.log1p(t_pooled)
            lp = np.log1p(p_pooled)
        out[key] = pearson_r(lt, lp)
    return out


def _per_window_active_stats(
    yt_win: np.ndarray,
    yp_win: np.ndarray,
) -> tuple[float, float, float | None, float, float, float, float, float]:
    """Compute `(jsd, cosine, profile_pearson, poisson_nll, t_plus, t_minus, p_plus, p_minus)`."""
    l_bp = int(yt_win.shape[1])
    p_vec = yt_win.reshape(2 * l_bp)
    q_vec_raw = yp_win.reshape(2 * l_bp)
    q_vec = np.maximum(q_vec_raw, 0.0)

    t_plus = float(np.sum(yt_win[0]))
    t_minus = float(np.sum(yt_win[1]))
    p_plus = float(np.sum(np.maximum(yp_win[0], 0.0)))
    p_minus = float(np.sum(np.maximum(yp_win[1], 0.0)))

    p_sum = float(np.sum(p_vec))
    q_sum = float(np.sum(q_vec))
    p_prob = p_vec / p_sum
    if q_sum > 0.0:
        q_prob = q_vec / q_sum
    else:
        q_prob = np.full(2 * l_bp, 1.0 / float(2 * l_bp), dtype=np.float64)

    m_prob = 0.5 * (p_prob + q_prob)
    kl_pm = 0.0
    p_nz = p_prob > 0.0
    if bool(np.any(p_nz)):
        kl_pm = float(np.sum(p_prob[p_nz] * np.log2(p_prob[p_nz] / m_prob[p_nz])))
    kl_qm = 0.0
    q_nz = q_prob > 0.0
    if bool(np.any(q_nz)):
        kl_qm = float(np.sum(q_prob[q_nz] * np.log2(q_prob[q_nz] / m_prob[q_nz])))
    jsd = float(math.sqrt(max(0.0, 0.5 * (kl_pm + kl_qm))))

    p_norm = float(np.linalg.norm(p_vec))
    q_norm = float(np.linalg.norm(q_vec))
    if p_norm > 0.0 and q_norm > 0.0:
        cosine = float(np.clip(float(np.dot(p_vec, q_vec)) / (p_norm * q_norm), -1.0, 1.0))
    else:
        cosine = 0.0

    prof_r = pearson_r(p_vec, q_vec_raw)

    eps = 1e-8
    gammaln_val = np.asarray(gammaln(p_vec + 1.0), dtype=np.float64)
    nll_arr = q_vec - p_vec * np.log(q_vec + eps) + gammaln_val
    poisson_nll = float(np.mean(nll_arr))

    return jsd, cosine, prof_r, poisson_nll, t_plus, t_minus, p_plus, p_minus


def active_window_metrics(
    y_true_windows: np.ndarray,
    y_pred_windows: np.ndarray,
    *,
    min_total: float = 10.0,
) -> dict[str, Any]:
    """Compute profile shape, log-count, Poisson NLL, and strand metrics on active windows."""
    if not math.isfinite(min_total) or min_total < 0.0:
        raise ValueError(f"min_total must be finite and >= 0, got {min_total!r}")

    yt = np.asarray(y_true_windows, dtype=np.float64)
    yp = np.asarray(y_pred_windows, dtype=np.float64)
    if yt.ndim != 3 or yt.shape[1] != 2 or yt.shape[2] < 1:
        raise ValueError(f"y_true_windows must have shape (N, 2, L) with L >= 1, got {yt.shape}")
    if yp.shape != yt.shape:
        raise ValueError(f"Shape mismatch: y_true_windows {yt.shape} vs y_pred_windows {yp.shape}")

    if yt.shape[0] == 0:
        return {k: None for k in _ACTIVE_METRIC_KEYS}

    finite_win = np.all(np.isfinite(yt), axis=(1, 2)) & np.all(np.isfinite(yp), axis=(1, 2))
    totals = np.sum(yt, axis=(1, 2))
    active_idx = np.flatnonzero(finite_win & (totals >= float(min_total)))
    if active_idx.size == 0:
        return {k: None for k in _ACTIVE_METRIC_KEYS}

    jsds: list[float] = []
    cosines: list[float] = []
    prof_rs: list[float] = []
    nlls: list[float] = []
    t_pluses: list[float] = []
    t_minuses: list[float] = []
    p_pluses: list[float] = []
    p_minuses: list[float] = []

    for w in active_idx:
        jsd, cosine, prof_r, nll, tp, tm, pp, pm = _per_window_active_stats(yt[w], yp[w])
        jsds.append(jsd)
        cosines.append(cosine)
        if prof_r is not None:
            prof_rs.append(prof_r)
        nlls.append(nll)
        t_pluses.append(tp)
        t_minuses.append(tm)
        p_pluses.append(pp)
        p_minuses.append(pm)

    tp_arr = np.asarray(t_pluses, dtype=np.float64)
    tm_arr = np.asarray(t_minuses, dtype=np.float64)
    pp_arr = np.asarray(p_pluses, dtype=np.float64)
    pm_arr = np.asarray(p_minuses, dtype=np.float64)

    t_tot = tp_arr + tm_arr
    p_tot = pp_arr + pm_arr
    log_t = np.log1p(np.maximum(t_tot, 0.0))
    log_p = np.log1p(np.maximum(p_tot, 0.0))

    log_count_pearson = pearson_r(log_t, log_p)
    if log_t.size >= 2:
        rt = np.asarray(rankdata(log_t, method="average"), dtype=np.float64)
        rp = np.asarray(rankdata(log_p, method="average"), dtype=np.float64)
        log_count_spearman = pearson_r(rt, rp)
    else:
        log_count_spearman = None

    true_dir = np.where(t_tot > 0.0, (tp_arr - tm_arr) / np.where(t_tot > 0.0, t_tot, 1.0), 0.0)
    pred_dir = np.where(p_tot > 0.0, (pp_arr - pm_arr) / np.where(p_tot > 0.0, p_tot, 1.0), 0.0)
    strand_dir_r = pearson_r(true_dir, pred_dir)

    strict_dom = tp_arr != tm_arr
    if bool(np.any(strict_dom)):
        true_sign = np.sign(tp_arr[strict_dom] - tm_arr[strict_dom])
        pred_sign = np.sign(pp_arr[strict_dom] - pm_arr[strict_dom])
        dominant_acc: float | None = float(np.mean(true_sign == pred_sign))
    else:
        dominant_acc = None

    return {
        "active.jsd": float(np.mean(jsds)),
        "active.cosine": float(np.mean(cosines)),
        "active.profile_pearson": float(np.mean(prof_rs)) if prof_rs else None,
        "active.log_count_pearson": log_count_pearson,
        "active.log_count_spearman": log_count_spearman,
        "active.poisson_nll": float(np.mean(nlls)),
        "strand.dir_r": strand_dir_r,
        "strand.dominant_acc": dominant_acc,
    }


def _weighted_pearson_r(x: np.ndarray, y: np.ndarray, w: np.ndarray) -> float | None:
    """Compute weighted centered Pearson correlation over positive-weight entries."""
    nz = w > 0.0
    if not bool(np.any(nz)):
        return None
    xv = x[nz]
    yv = y[nz]
    wv = w[nz]
    if xv.size < 2 or float(np.sum(wv)) <= 0.0:
        return None
    if bool(np.all(xv == xv[0])) or bool(np.all(yv == yv[0])):
        return None

    w_sum = float(np.sum(wv))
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
    if denom == 0.0:
        return None
    corr = float(np.clip(float(np.sum(wv * dxs * dys)) / denom, -1.0, 1.0))
    return corr if math.isfinite(corr) else None


class _WeightedRankHelper:
    """Pre-encoded positive values enabling O(n_pos) weighted Spearman/Pearson per resample."""

    def __init__(
        self,
        yt_pos: np.ndarray,
        yp_pos: np.ndarray,
        block_idx_pos: np.ndarray,
    ) -> None:
        self.yt = yt_pos
        self.yp = yp_pos
        self.block_idx = block_idx_pos
        if yt_pos.size == 0:
            self.n_yt = 0
            self.n_yp = 0
            self.yt_codes = np.empty(0, dtype=np.int64)
            self.yp_codes = np.empty(0, dtype=np.int64)
            return
        u_yt, yt_codes = np.unique(yt_pos, return_inverse=True)
        u_yp, yp_codes = np.unique(yp_pos, return_inverse=True)
        self.n_yt = int(u_yt.size)
        self.n_yp = int(u_yp.size)
        self.yt_codes = yt_codes.astype(np.int64)
        self.yp_codes = yp_codes.astype(np.int64)

    def eval_weights(
        self,
        block_weights: np.ndarray,
        *,
        kind: str,
        zero_fallback: bool,
    ) -> float | None:
        fallback: float | None = 0.0 if zero_fallback else None
        if self.yt.size < 2:
            return fallback
        w = block_weights[self.block_idx].astype(np.float64)
        if float(np.sum(w)) <= 0.0:
            return fallback

        if kind == "pearson":
            val = _weighted_pearson_r(self.yt, self.yp, w)
            return fallback if val is None else val

        y_counts = np.bincount(self.yt_codes, weights=w, minlength=self.n_yt)
        p_counts = np.bincount(self.yp_codes, weights=w, minlength=self.n_yp)
        if int(np.count_nonzero(y_counts > 0.0)) < 2 or int(np.count_nonzero(p_counts > 0.0)) < 2:
            return fallback

        if kind == "spearman_dense":
            y_map = np.cumsum(y_counts > 0.0).astype(np.float64)
            p_map = np.cumsum(p_counts > 0.0).astype(np.float64)
        elif kind == "spearman_avg":
            y_cum = np.cumsum(y_counts)
            p_cum = np.cumsum(p_counts)
            y_map = y_cum - 0.5 * (y_counts - 1.0)
            p_map = p_cum - 0.5 * (p_counts - 1.0)
        else:
            raise ValueError(f"Unsupported rank kind {kind!r}")

        ry = y_map[self.yt_codes]
        rp = p_map[self.yp_codes]
        val = _weighted_pearson_r(ry, rp, w)
        return fallback if val is None else val


def _encode_blocks_and_strata(
    block_ids: np.ndarray,
    species_ids: np.ndarray | None,
) -> tuple[np.ndarray, int, list[np.ndarray] | None]:
    """Map arbitrary `block_ids` to `0..n_blocks-1` and optional per-species block groups."""
    if block_ids.size == 0:
        return np.empty(0, dtype=np.int32), 0, None

    chunk_sz = 4_000_000
    if np.issubdtype(block_ids.dtype, np.integer):
        b_min = int(block_ids.min())
        b_max = int(block_ids.max())
        if b_min >= 0 and b_max < 2_000_000:
            present = np.zeros(b_max + 1, dtype=bool)
            for start in range(0, block_ids.size, chunk_sz):
                present[block_ids[start : start + chunk_sz]] = True
            n_blocks = int(np.count_nonzero(present))
            if n_blocks == b_max + 1:
                block_codes = block_ids.astype(np.int32, copy=False)
            else:
                remap = np.full(b_max + 1, -1, dtype=np.int32)
                remap[present] = np.arange(n_blocks, dtype=np.int32)
                block_codes = np.empty(block_ids.size, dtype=np.int32)
                for start in range(0, block_ids.size, chunk_sz):
                    end = min(start + chunk_sz, block_ids.size)
                    block_codes[start:end] = remap[block_ids[start:end]]
        else:
            _, inv = np.unique(block_ids, return_inverse=True)
            block_codes = inv.astype(np.int32)
            n_blocks = int(block_codes.max()) + 1
    else:
        _, inv = np.unique(block_ids.astype(object), return_inverse=True)
        block_codes = inv.astype(np.int32)
        n_blocks = int(block_codes.max()) + 1

    if species_ids is None or n_blocks == 0:
        return block_codes, n_blocks, None

    if species_ids.shape != block_ids.shape:
        raise ValueError(
            f"species_ids shape {species_ids.shape} does not match "
            f"block_ids shape {block_ids.shape}"
        )
    # Deterministic first-occurrence species per block without O(N log N) argsort or object boxing
    first_pos = np.full(n_blocks, -1, dtype=np.int64)
    for start in range(0, block_codes.size, chunk_sz):
        c_blk = block_codes[start : start + chunk_sz]
        unset = first_pos[c_blk] < 0
        if bool(np.any(unset)):
            idx = np.flatnonzero(unset)
            # Reverse order ensures the earliest index in the chunk wins for each block.
            first_pos[c_blk[idx[::-1]]] = start + idx[::-1]
            if int(np.count_nonzero(first_pos >= 0)) == n_blocks:
                break
    block_species = species_ids[first_pos].astype(object)
    _, sp_codes = np.unique(block_species, return_inverse=True)
    n_species = int(sp_codes.max()) + 1
    strata_groups = [np.flatnonzero(sp_codes == s) for s in range(n_species)]
    return block_codes, n_blocks, strata_groups


def _sample_block_weights(
    rng: np.random.Generator,
    n_blocks: int,
    strata_groups: list[np.ndarray] | None,
) -> np.ndarray:
    """Draw multinomial block counts (stratified by species when provided)."""
    if strata_groups is None:
        sampled = rng.integers(0, n_blocks, size=n_blocks)
        return np.bincount(sampled, minlength=n_blocks).astype(np.float64)

    weights = np.zeros(n_blocks, dtype=np.float64)
    for grp in strata_groups:
        m = int(grp.size)
        if m == 1:
            weights[grp[0]] += 1.0
        else:
            picks = grp[rng.integers(0, m, size=m)]
            weights += np.bincount(picks, minlength=n_blocks).astype(np.float64)
    return weights


def _build_bootstrap_result(
    *,
    point_new: float | None,
    point_base: float | None,
    deltas: list[float],
    n_clusters: int,
    n_rows: int,
    n_resamples: int,
    ci_level: float = 0.95,
) -> BootstrapResult:
    delta = (
        float(point_new - point_base)
        if (point_new is not None and point_base is not None)
        else None
    )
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
    is_const = bool(np.all(delta_arr == delta_arr[0]))
    if not is_const:
        scale = float(np.max(np.abs(delta_arr)))
        if scale == 0.0 or float(np.ptp(delta_arr)) <= 1e-12 * scale:
            is_const = True

    return BootstrapResult(
        point_new=point_new,
        point_base=point_base,
        delta=delta,
        boot_mean=float(np.mean(delta_arr)),
        boot_std=0.0 if (n_valid <= 1 or is_const) else float(np.std(delta_arr, ddof=1)),
        ci_low=ci_low,
        ci_high=ci_high,
        ci_level=ci_level,
        p_two_sided=p_two_sided,
        n_clusters=n_clusters,
        n_rows=n_rows,
        n_resamples=n_resamples,
        n_valid_resamples=n_valid,
    )


def _quantize_bins_only(
    y_pred: np.ndarray,
    *,
    score_scale: int = 100_000,
) -> np.ndarray:
    """Validate `[0, 1]` finite predictions and return quantized integer bin indices."""
    if score_scale < 1:
        raise ValueError(f"score_scale must be >= 1, got {score_scale!r}")
    yp = np.asarray(y_pred, dtype=np.float64)
    if yp.size > 0:
        if not bool(np.all(np.isfinite(yp))):
            raise ValueError("y_pred contains non-finite values")
        if bool(np.any(yp < 0.0)) or bool(np.any(yp > 1.0)):
            raise ValueError("y_pred contains values outside [0.0, 1.0]")
    scale_f = float(score_scale)
    out_dtype = np.int32 if score_scale <= 2_000_000_000 else np.int64
    bins = np.rint(yp * scale_f).astype(out_dtype)
    if bins.size > 0:
        np.clip(bins, 0, score_scale, out=bins)
    return bins


def _chunk_to_csr(
    local_blk: np.ndarray,
    bins: np.ndarray,
    n_blocks: int,
    n_bins: int,
    *,
    count_dtype: Any = np.float64,
) -> Any:
    """Compact one chunk of `(block, bin)` pairs into a deduplicated CSR histogram."""
    if local_blk.size == 0:
        return csr_matrix((n_blocks, n_bins), dtype=count_dtype)
    if n_blocks > 0 and n_bins > 0 and n_blocks * n_bins < (1 << 62):
        keys = local_blk.astype(np.int64) * np.int64(n_bins) + bins.astype(np.int64)
        uniq_k, counts = np.unique(keys, return_counts=True)
        rows = (uniq_k // np.int64(n_bins)).astype(np.int32)
        cols = (uniq_k % np.int64(n_bins)).astype(np.int32)
        return csr_matrix(
            (counts.astype(count_dtype), (rows, cols)),
            shape=(n_blocks, n_bins),
            dtype=count_dtype,
        )
    ones = np.ones(local_blk.size, dtype=count_dtype)
    return csr_matrix((ones, (local_blk, bins)), shape=(n_blocks, n_bins), dtype=count_dtype)


def _fold_csr_list(
    mats: list[Any],
    n_blocks: int,
    n_bins: int,
    *,
    count_dtype: Any = np.float64,
) -> Any:
    """Sum a list of CSR matrices in a balanced tree to minimize peak allocations."""
    if not mats:
        return csr_matrix((n_blocks, n_bins), dtype=count_dtype)
    cur = mats
    while len(cur) > 1:
        nxt: list[Any] = []
        for i in range(0, len(cur), 2):
            if i + 1 < len(cur):
                nxt.append(cur[i] + cur[i + 1])
            else:
                nxt.append(cur[i])
        cur = nxt
    return cur[0]


def _sparse_block_hist(
    block_codes: np.ndarray,
    bins: np.ndarray,
    mask: np.ndarray,
    n_blocks: int,
    n_bins: int,
) -> Any:
    """Build `(n_blocks, n_bins)` sparse CSR matrix of counts in bounded-memory chunks."""
    n = int(block_codes.size)
    if n == 0:
        return csr_matrix((n_blocks, n_bins), dtype=np.float64)
    chunk_sz = 1_000_000
    if n <= chunk_sz:
        return _chunk_to_csr(block_codes[mask], bins[mask], n_blocks, n_bins)
    parts: list[Any] = []
    for start in range(0, n, chunk_sz):
        end = min(start + chunk_sz, n)
        m_c = mask[start:end]
        if bool(np.any(m_c)):
            parts.append(
                _chunk_to_csr(block_codes[start:end][m_c], bins[start:end][m_c], n_blocks, n_bins)
            )
            if len(parts) >= 16:
                parts = [_fold_csr_list(parts, n_blocks, n_bins)]
    return _fold_csr_list(parts, n_blocks, n_bins)


def _discretize_for_profile_bootstrap(
    yp: np.ndarray,
    max_bins: int = 50_000,
) -> tuple[np.ndarray, int]:
    """Map continuous scores onto exact unique bins (if <= max_bins) or fine monotone bins."""
    if yp.size == 0:
        return np.empty(0, dtype=np.int64), 1
    if yp.size <= max_bins:
        uniq, inv = np.unique(yp, return_inverse=True)
        return inv.astype(np.int64), int(uniq.size)
    ymin = float(np.min(yp))
    ymax = float(np.max(yp))
    if ymin == ymax:
        return np.zeros(yp.size, dtype=np.int64), 1
    edges = _build_monotone_cut_points(yp, fine_bins=max_bins)
    b_idx = np.searchsorted(edges, yp, side="left").astype(np.int64)
    return b_idx, int(edges.size) + 1


def _centered_block_pearson_stats(
    x: np.ndarray,
    y: np.ndarray,
    block_idx: np.ndarray,
    n_blocks: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pre-aggregate shift-invariant centered per-block sufficient statistics."""
    finite = np.isfinite(x) & np.isfinite(y)
    xv = x[finite]
    yv = y[finite]
    bv = block_idx[finite]
    if xv.size == 0:
        z = np.zeros(n_blocks, dtype=np.float64)
        return z, z, z, z, z, z

    mx0 = float(np.mean(xv))
    my0 = float(np.mean(yv))
    dx = xv - mx0
    dy = yv - my0

    cnt = np.bincount(bv, minlength=n_blocks).astype(np.float64)
    sx = np.bincount(bv, weights=dx, minlength=n_blocks)
    sy = np.bincount(bv, weights=dy, minlength=n_blocks)
    sxx = np.bincount(bv, weights=dx * dx, minlength=n_blocks)
    syy = np.bincount(bv, weights=dy * dy, minlength=n_blocks)
    sxy = np.bincount(bv, weights=dx * dy, minlength=n_blocks)
    return cnt, sx, sy, sxx, syy, sxy


def _eval_centered_pearson_stats(
    weights: np.ndarray,
    stats: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
) -> float | None:
    cnt, sx, sy, sxx, syy, sxy = stats
    n = float(weights @ cnt)
    if n < 2.0:
        return None
    wx = float(weights @ sx)
    wy = float(weights @ sy)
    raw_vx = float(weights @ sxx)
    raw_vy = float(weights @ syy)
    vx = raw_vx - (wx * wx) / n
    vy = raw_vy - (wy * wy) / n
    if vx <= 1e-12 * max(0.0, raw_vx) or vy <= 1e-12 * max(0.0, raw_vy):
        return None
    cov = float(weights @ sxy) - (wx * wy) / n
    denom = math.sqrt(vx * vy)
    if denom == 0.0:
        return None
    r = float(np.clip(cov / denom, -1.0, 1.0))
    return r if math.isfinite(r) else None


def _parse_multiscale_bin_size(metric_name: str) -> int:
    suffix = metric_name.split(".", 1)[1]
    if not suffix.endswith("bp_pearson"):
        raise ValueError(f"Unsupported multiscale metric {metric_name!r}")
    bin_str = suffix[: -len("bp_pearson")]
    bin_size = int(bin_str)
    if bin_size < 1:
        raise ValueError(f"Invalid multiscale bin size in {metric_name!r}")
    return bin_size


def _contiguous_run_lengths(arr: np.ndarray) -> list[int]:
    if arr.size == 0:
        return []
    changes = np.flatnonzero(arr[1:] != arr[:-1]) + 1
    bounds = np.concatenate(([0], changes, [arr.size]))
    return [int(bounds[i + 1] - bounds[i]) for i in range(bounds.size - 1)]


def paired_block_bootstrap(
    y_true: np.ndarray,
    pred_new: np.ndarray,
    pred_base: np.ndarray,
    block_ids: np.ndarray,
    *,
    metric_name: str,
    score_scale: int = 100_000,
    noise_threshold: float = 0.0,
    species_ids: np.ndarray | None = None,
    interval_lengths: Sequence[int] | None = None,
    window_slices: Sequence[tuple[int, int]] | None = None,
    active_min_total: float = 10.0,
    n_resamples: int = 5000,
    seed: int = 42,
    macro_by_species: bool = False,
) -> tuple[BootstrapResult, dict[str, Any]]:
    """Run block-clustered (optionally species-stratified) paired bootstrap for 1D profiles."""
    if n_resamples < 0:
        raise ValueError(f"n_resamples must be >= 0, got {n_resamples}")

    is_epic_metric = metric_name.startswith("epic.")
    if is_epic_metric:
        yt_raw = np.asarray(y_true)
        pn_raw = np.asarray(pred_new)
        pb_raw = np.asarray(pred_base)
        if not (
            np.issubdtype(yt_raw.dtype, np.number)
            and np.issubdtype(pn_raw.dtype, np.number)
            and np.issubdtype(pb_raw.dtype, np.number)
        ):
            yt_raw = np.asarray(y_true, dtype=np.float64)
            pn_raw = np.asarray(pred_new, dtype=np.float64)
            pb_raw = np.asarray(pred_base, dtype=np.float64)
    else:
        yt_raw = np.asarray(y_true, dtype=np.float64)
        pn_raw = np.asarray(pred_new, dtype=np.float64)
        pb_raw = np.asarray(pred_base, dtype=np.float64)
    if yt_raw.shape != pn_raw.shape or yt_raw.shape != pb_raw.shape:
        raise ValueError(
            f"Shape mismatch: y_true={yt_raw.shape}, pred_new={pn_raw.shape}, "
            f"pred_base={pb_raw.shape}"
        )

    blk_raw = np.asarray(block_ids)
    # Normalize per-window block_ids / species_ids when y_true is (N, 2, L)
    if yt_raw.ndim == 3 and yt_raw.shape[1] == 2 and blk_raw.shape == (yt_raw.shape[0],):
        blk_per_pos = np.broadcast_to(blk_raw[:, None, None], yt_raw.shape).ravel()
        sp_per_pos: np.ndarray | None = None
        if species_ids is not None:
            sp_arr = np.asarray(species_ids)
            if sp_arr.shape != (yt_raw.shape[0],):
                raise ValueError(
                    f"species_ids shape {sp_arr.shape} incompatible with window block_ids "
                    f"{blk_raw.shape}"
                )
            sp_per_pos = np.broadcast_to(sp_arr[:, None, None], yt_raw.shape).ravel()
    else:
        if blk_raw.shape != yt_raw.shape:
            raise ValueError(f"block_ids shape {blk_raw.shape} != y_true shape {yt_raw.shape}")
        blk_per_pos = blk_raw.ravel()
        if species_ids is not None:
            sp_arr = np.asarray(species_ids)
            if sp_arr.shape != yt_raw.shape:
                raise ValueError(f"species_ids shape {sp_arr.shape} != y_true shape {yt_raw.shape}")
            sp_per_pos = sp_arr.ravel()
        else:
            sp_per_pos = None

    n_rows = int(yt_raw.size)
    extra: dict[str, Any] = {
        "metric_name": metric_name,
        "prauc_delta": None,
        "spearman_delta": None,
    }

    if n_rows == 0:
        return (
            BootstrapResult(
                n_clusters=0,
                n_rows=0,
                n_resamples=n_resamples,
                n_valid_resamples=0,
            ),
            extra,
        )

    block_codes, n_blocks, strata_groups = _encode_blocks_and_strata(blk_per_pos, sp_per_pos)
    use_macro = bool(
        (macro_by_species or metric_name.startswith("epic.macro_"))
        and strata_groups is not None
        and len(strata_groups) > 1
    )
    rng = np.random.default_rng(seed)

    if metric_name.startswith("epic.") or metric_name.startswith("profile."):
        return _bootstrap_pointwise(
            yt_raw.ravel(),
            pn_raw.ravel(),
            pb_raw.ravel(),
            block_codes,
            n_blocks=n_blocks,
            strata_groups=strata_groups,
            macro_by_species=use_macro,
            metric_name=metric_name,
            score_scale=score_scale,
            noise_threshold=noise_threshold,
            n_rows=n_rows,
            n_resamples=n_resamples,
            rng=rng,
            extra=extra,
        )

    if metric_name.startswith("multiscale."):
        return _bootstrap_multiscale(
            yt_raw,
            pn_raw,
            pb_raw,
            block_codes,
            n_blocks=n_blocks,
            strata_groups=strata_groups,
            macro_by_species=use_macro,
            metric_name=metric_name,
            interval_lengths=interval_lengths,
            window_slices=window_slices,
            n_rows=n_rows,
            n_resamples=n_resamples,
            rng=rng,
            extra=extra,
        )

    if metric_name.startswith("active.") or metric_name.startswith("strand."):
        return _bootstrap_active_windows(
            yt_raw,
            pn_raw,
            pb_raw,
            blk_raw,
            block_codes,
            n_blocks=n_blocks,
            strata_groups=strata_groups,
            macro_by_species=use_macro,
            metric_name=metric_name,
            window_slices=window_slices,
            active_min_total=active_min_total,
            n_rows=n_rows,
            n_resamples=n_resamples,
            rng=rng,
            extra=extra,
        )

    raise ValueError(f"Unsupported metric_name for paired_block_bootstrap: {metric_name!r}")


@dataclass(frozen=True)
class _PointwiseGroupState:
    grp: np.ndarray | None
    p_pos_new: Any
    p_neg_new: Any
    p_pos_base: Any
    p_neg_base: Any
    rank_helper_new: _WeightedRankHelper | None
    rank_helper_base: _WeightedRankHelper | None
    point_new: float | None
    point_base: float | None
    prauc_delta: float | None
    spearman_delta: float | None


def _build_species_block_maps(
    n_blocks: int,
    strata_groups: list[np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    block_to_sp = np.empty(n_blocks, dtype=np.int64)
    local_block_idx = np.empty(n_blocks, dtype=np.int64)
    for s_idx, grp in enumerate(strata_groups):
        block_to_sp[grp] = s_idx
        local_block_idx[grp] = np.arange(grp.size, dtype=np.int64)
    return block_to_sp, local_block_idx


def _build_epic_pointwise_groups_streaming(
    yt: np.ndarray,
    pn: np.ndarray,
    pb: np.ndarray,
    block_codes: np.ndarray,
    *,
    n_blocks: int,
    strata_groups: list[np.ndarray] | None,
    macro_by_species: bool,
    sub_metric: str,
    score_scale: int,
    noise_threshold: float,
    need_hist: bool,
    need_rank: bool,
    chunk_size: int = 500_000,
) -> list[_PointwiseGroupState]:
    """Stream EPIC quantization, sparse block histograms, and positive ranks in O(chunk) RAM."""
    if score_scale < 1:
        raise ValueError(f"score_scale must be >= 1, got {score_scale!r}")
    if not math.isfinite(noise_threshold) or noise_threshold < 0.0:
        raise ValueError(f"noise_threshold must be finite and >= 0, got {noise_threshold!r}")

    n_bins = score_scale + 1
    scale_f = float(score_scale)
    n_total = int(yt.size)
    csr_dtype: Any = np.int32 if n_total < 2_000_000_000 else np.float64
    use_strata = bool(macro_by_species and strata_groups is not None and len(strata_groups) > 1)
    if use_strata:
        assert strata_groups is not None
        block_to_sp, local_block_idx = _build_species_block_maps(n_blocks, strata_groups)
        group_grps: list[np.ndarray | None] = list(strata_groups)
        group_m_blocks = [int(g.size) for g in strata_groups]
    else:
        block_to_sp = None
        local_block_idx = None
        group_grps = [None]
        group_m_blocks = [n_blocks]

    n_groups = len(group_grps)
    pos_hist_n = [np.zeros(n_bins, dtype=np.int64) for _ in range(n_groups)]
    neg_hist_n = [np.zeros(n_bins, dtype=np.int64) for _ in range(n_groups)]
    pos_hist_b = [np.zeros(n_bins, dtype=np.int64) for _ in range(n_groups)]
    neg_hist_b = [np.zeros(n_bins, dtype=np.int64) for _ in range(n_groups)]

    csr_pos_n: list[list[Any]] = [[] for _ in range(n_groups)]
    csr_neg_n: list[list[Any]] = [[] for _ in range(n_groups)]
    csr_pos_b: list[list[Any]] = [[] for _ in range(n_groups)]
    csr_neg_b: list[list[Any]] = [[] for _ in range(n_groups)]

    yt_pos_parts: list[list[np.ndarray]] = [[] for _ in range(n_groups)]
    yq_n_pos_parts: list[list[np.ndarray]] = [[] for _ in range(n_groups)]
    yq_b_pos_parts: list[list[np.ndarray]] = [[] for _ in range(n_groups)]
    blk_pos_parts: list[list[np.ndarray]] = [[] for _ in range(n_groups)]

    for start in range(0, n_total, chunk_size):
        end = min(start + chunk_size, n_total)
        yt_c = np.asarray(yt[start:end], dtype=np.float64)
        bins_n_c = _quantize_bins_only(pn[start:end], score_scale=score_scale)
        bins_b_c = _quantize_bins_only(pb[start:end], score_scale=score_scale)
        blk_c = block_codes[start:end]

        valid_c = denoise_valid_mask(yt_c, noise_threshold=noise_threshold)
        if not bool(np.all(valid_c)):
            yt_c = yt_c[valid_c]
            bins_n_c = bins_n_c[valid_c]
            bins_b_c = bins_b_c[valid_c]
            blk_c = blk_c[valid_c]
        if yt_c.size == 0:
            continue

        sp_c = block_to_sp[blk_c] if block_to_sp is not None else None
        for g in range(n_groups):
            if sp_c is not None:
                g_mask = sp_c == g
                if not bool(np.any(g_mask)):
                    continue
                yt_g = yt_c[g_mask]
                bn_g = bins_n_c[g_mask]
                bb_g = bins_b_c[g_mask]
                assert local_block_idx is not None
                lblk_g = local_block_idx[blk_c[g_mask]]
            else:
                yt_g = yt_c
                bn_g = bins_n_c
                bb_g = bins_b_c
                lblk_g = blk_c

            pos_g = yt_g > 0.0
            neg_g = ~pos_g
            has_pos = bool(np.any(pos_g))
            has_neg = bool(np.any(neg_g))

            if has_pos:
                bn_pos = bn_g[pos_g]
                bb_pos = bb_g[pos_g]
                pos_hist_n[g] += np.bincount(bn_pos, minlength=n_bins)
                pos_hist_b[g] += np.bincount(bb_pos, minlength=n_bins)
                lblk_pos = lblk_g[pos_g]
                yt_pos_parts[g].append(yt_g[pos_g].copy())
                yq_n_pos_parts[g].append(bn_pos.astype(np.float64) / scale_f)
                yq_b_pos_parts[g].append(bb_pos.astype(np.float64) / scale_f)
                blk_pos_parts[g].append(lblk_pos.astype(np.int64, copy=True))
                if need_hist:
                    m_b = group_m_blocks[g]
                    csr_pos_n[g].append(
                        _chunk_to_csr(lblk_pos, bn_pos, m_b, n_bins, count_dtype=csr_dtype)
                    )
                    csr_pos_b[g].append(
                        _chunk_to_csr(lblk_pos, bb_pos, m_b, n_bins, count_dtype=csr_dtype)
                    )
                    if len(csr_pos_n[g]) >= 16:
                        csr_pos_n[g] = [
                            _fold_csr_list(csr_pos_n[g], m_b, n_bins, count_dtype=csr_dtype)
                        ]
                        csr_pos_b[g] = [
                            _fold_csr_list(csr_pos_b[g], m_b, n_bins, count_dtype=csr_dtype)
                        ]

            if has_neg:
                bn_neg = bn_g[neg_g]
                bb_neg = bb_g[neg_g]
                neg_hist_n[g] += np.bincount(bn_neg, minlength=n_bins)
                neg_hist_b[g] += np.bincount(bb_neg, minlength=n_bins)
                if need_hist:
                    m_b = group_m_blocks[g]
                    lblk_neg = lblk_g[neg_g]
                    csr_neg_n[g].append(
                        _chunk_to_csr(lblk_neg, bn_neg, m_b, n_bins, count_dtype=csr_dtype)
                    )
                    csr_neg_b[g].append(
                        _chunk_to_csr(lblk_neg, bb_neg, m_b, n_bins, count_dtype=csr_dtype)
                    )
                    if len(csr_neg_n[g]) >= 16:
                        csr_neg_n[g] = [
                            _fold_csr_list(csr_neg_n[g], m_b, n_bins, count_dtype=csr_dtype)
                        ]
                        csr_neg_b[g] = [
                            _fold_csr_list(csr_neg_b[g], m_b, n_bins, count_dtype=csr_dtype)
                        ]

    groups: list[_PointwiseGroupState] = []
    for g in range(n_groups):
        hist_n = histogram_prauc_rocauc(pos_hist_n[g], neg_hist_n[g])
        hist_b = histogram_prauc_rocauc(pos_hist_b[g], neg_hist_b[g])
        prauc_n = float(hist_n["prauc"])
        rocauc_n = float(hist_n["rocauc"])
        prauc_b = float(hist_b["prauc"])
        rocauc_b = float(hist_b["rocauc"])

        if yt_pos_parts[g]:
            yt_pos = np.concatenate(yt_pos_parts[g])
            yq_n_pos = np.concatenate(yq_n_pos_parts[g])
            yq_b_pos = np.concatenate(yq_b_pos_parts[g])
            blk_pos = np.concatenate(blk_pos_parts[g])
        else:
            yt_pos = np.empty(0, dtype=np.float64)
            yq_n_pos = np.empty(0, dtype=np.float64)
            yq_b_pos = np.empty(0, dtype=np.float64)
            blk_pos = np.empty(0, dtype=np.int64)

        ranks_n = positives_rank_metrics(yt_pos, yq_n_pos, epic_zero_fallback=True)
        ranks_b = positives_rank_metrics(yt_pos, yq_b_pos, epic_zero_fallback=True)
        sp_n = 0.0 if ranks_n["spearman_dense"] is None else float(ranks_n["spearman_dense"])
        sp_b = 0.0 if ranks_b["spearman_dense"] is None else float(ranks_b["spearman_dense"])
        pr_n = 0.0 if ranks_n["pearson"] is None else float(ranks_n["pearson"])
        pr_b = 0.0 if ranks_b["pearson"] is None else float(ranks_b["pearson"])

        epic_n = {
            "prauc": prauc_n,
            "rocauc": rocauc_n,
            "spearman": sp_n,
            "pearson": pr_n,
            "geom_mean": float(math.sqrt(max(prauc_n, 0.0) * max(sp_n, 0.0))),
            "mean_score": float(0.5 * (prauc_n + max(sp_n, 0.0))),
        }
        epic_b = {
            "prauc": prauc_b,
            "rocauc": rocauc_b,
            "spearman": sp_b,
            "pearson": pr_b,
            "geom_mean": float(math.sqrt(max(prauc_b, 0.0) * max(sp_b, 0.0))),
            "mean_score": float(0.5 * (prauc_b + max(sp_b, 0.0))),
        }

        m_b = group_m_blocks[g]
        p_pos_n = (
            _fold_csr_list(csr_pos_n[g], m_b, n_bins, count_dtype=csr_dtype) if need_hist else None
        )
        p_neg_n = (
            _fold_csr_list(csr_neg_n[g], m_b, n_bins, count_dtype=csr_dtype) if need_hist else None
        )
        p_pos_b = (
            _fold_csr_list(csr_pos_b[g], m_b, n_bins, count_dtype=csr_dtype) if need_hist else None
        )
        p_neg_b = (
            _fold_csr_list(csr_neg_b[g], m_b, n_bins, count_dtype=csr_dtype) if need_hist else None
        )

        rh_n = _WeightedRankHelper(yt_pos, yq_n_pos, blk_pos) if need_rank else None
        rh_b = _WeightedRankHelper(yt_pos, yq_b_pos, blk_pos) if need_rank else None

        groups.append(
            _PointwiseGroupState(
                grp=group_grps[g],
                p_pos_new=p_pos_n,
                p_neg_new=p_neg_n,
                p_pos_base=p_pos_b,
                p_neg_base=p_neg_b,
                rank_helper_new=rh_n,
                rank_helper_base=rh_b,
                point_new=float(epic_n[sub_metric]),
                point_base=float(epic_b[sub_metric]),
                prauc_delta=float(prauc_n - prauc_b),
                spearman_delta=float(sp_n - sp_b),
            )
        )
    return groups


def _build_profile_pointwise_groups(
    yt_v: np.ndarray,
    pn_v: np.ndarray,
    pb_v: np.ndarray,
    blk_v: np.ndarray,
    *,
    n_blocks: int,
    strata_groups: list[np.ndarray] | None,
    macro_by_species: bool,
    sub_metric: str,
    spear_kind: str,
    need_hist: bool,
    need_rank: bool,
) -> list[_PointwiseGroupState]:
    """Build per-species group state for continuous unquantized `profile.*` bootstrap."""

    def _build_one(
        grp: np.ndarray | None,
        mask_v: np.ndarray | None,
        local_blk_v: np.ndarray,
        m_blocks: int,
    ) -> _PointwiseGroupState:
        if mask_v is None:
            yt_g, pn_g, pb_g = yt_v, pn_v, pb_v
        else:
            yt_g, pn_g, pb_g = yt_v[mask_v], pn_v[mask_v], pb_v[mask_v]

        pos_mask_g = yt_g > 0.0
        neg_mask_g = ~pos_mask_g
        cont_new = continuous_prauc_rocauc(pos_mask_g, pn_g)
        cont_base = continuous_prauc_rocauc(pos_mask_g, pb_g)
        rank_new = positives_rank_metrics(
            yt_g[pos_mask_g], pn_g[pos_mask_g], epic_zero_fallback=False
        )
        rank_base = positives_rank_metrics(
            yt_g[pos_mask_g], pb_g[pos_mask_g], epic_zero_fallback=False
        )
        sp_new = rank_new[spear_kind]
        sp_base = rank_base[spear_kind]
        pr_delta_g: float | None = float(cont_new["prauc"] - cont_base["prauc"])
        sp_delta_g: float | None = (
            float(sp_new - sp_base) if (sp_new is not None and sp_base is not None) else None
        )
        if sub_metric == "geom_mean":
            pt_new_g: float | None = (
                float(math.sqrt(max(cont_new["prauc"], 0.0) * max(sp_new, 0.0)))
                if sp_new is not None
                else None
            )
            pt_base_g: float | None = (
                float(math.sqrt(max(cont_base["prauc"], 0.0) * max(sp_base, 0.0)))
                if sp_base is not None
                else None
            )
        elif sub_metric == "prauc":
            pt_new_g = float(cont_new["prauc"])
            pt_base_g = float(cont_base["prauc"])
        elif sub_metric == "rocauc":
            pt_new_g = float(cont_new["rocauc"])
            pt_base_g = float(cont_base["rocauc"])
        else:
            pt_new_g = rank_new[sub_metric]
            pt_base_g = rank_base[sub_metric]

        p_pos_n = p_neg_n = p_pos_b = p_neg_b = None
        if need_hist:
            b_new_g, n_bins_new_g = _discretize_for_profile_bootstrap(pn_g)
            b_base_g, n_bins_base_g = _discretize_for_profile_bootstrap(pb_g)
            p_pos_n = _sparse_block_hist(local_blk_v, b_new_g, pos_mask_g, m_blocks, n_bins_new_g)
            p_neg_n = _sparse_block_hist(local_blk_v, b_new_g, neg_mask_g, m_blocks, n_bins_new_g)
            p_pos_b = _sparse_block_hist(local_blk_v, b_base_g, pos_mask_g, m_blocks, n_bins_base_g)
            p_neg_b = _sparse_block_hist(local_blk_v, b_base_g, neg_mask_g, m_blocks, n_bins_base_g)

        rh_n = rh_b = None
        if need_rank:
            rh_n = _WeightedRankHelper(yt_g[pos_mask_g], pn_g[pos_mask_g], local_blk_v[pos_mask_g])
            rh_b = _WeightedRankHelper(yt_g[pos_mask_g], pb_g[pos_mask_g], local_blk_v[pos_mask_g])

        return _PointwiseGroupState(
            grp=grp,
            p_pos_new=p_pos_n,
            p_neg_new=p_neg_n,
            p_pos_base=p_pos_b,
            p_neg_base=p_neg_b,
            rank_helper_new=rh_n,
            rank_helper_base=rh_b,
            point_new=pt_new_g,
            point_base=pt_base_g,
            prauc_delta=pr_delta_g,
            spearman_delta=sp_delta_g,
        )

    groups: list[_PointwiseGroupState] = []
    if macro_by_species and strata_groups is not None and len(strata_groups) > 1:
        block_to_sp, local_block_idx = _build_species_block_maps(n_blocks, strata_groups)
        sp_of_v = block_to_sp[blk_v]
        for s_idx, grp in enumerate(strata_groups):
            sp_mask_v = sp_of_v == s_idx
            groups.append(
                _build_one(grp, sp_mask_v, local_block_idx[blk_v[sp_mask_v]], int(grp.size))
            )
    else:
        groups.append(_build_one(None, None, blk_v, n_blocks))
    return groups


def _run_shared_bootstrap_loop(
    *,
    point_new: float | None,
    point_base: float | None,
    track_evaluators: Sequence[Callable[[np.ndarray], tuple[float | None, float | None]]],
    n_blocks: int,
    strata_groups: list[np.ndarray] | None,
    n_rows: int,
    n_resamples: int,
    rng: np.random.Generator,
) -> BootstrapResult:
    if (
        n_blocks < 2
        or n_resamples == 0
        or point_new is None
        or point_base is None
        or not track_evaluators
    ):
        return _build_bootstrap_result(
            point_new=point_new,
            point_base=point_base,
            deltas=[],
            n_clusters=n_blocks,
            n_rows=n_rows,
            n_resamples=n_resamples,
        )

    deltas: list[float] = []
    for _ in range(n_resamples):
        weights = _sample_block_weights(rng, n_blocks, strata_groups)
        vals_new: list[float] = []
        vals_base: list[float] = []
        ok_all = True
        for fn in track_evaluators:
            raw_n, raw_b = fn(weights)
            sn = safe_finite_float(raw_n)
            sb = safe_finite_float(raw_b)
            if sn is None or sb is None:
                ok_all = False
                break
            vals_new.append(sn)
            vals_base.append(sb)
        if ok_all:
            diff = float(np.mean(vals_new) - np.mean(vals_base))
            if math.isfinite(diff):
                deltas.append(diff)

    return _build_bootstrap_result(
        point_new=point_new,
        point_base=point_base,
        deltas=deltas,
        n_clusters=n_blocks,
        n_rows=n_rows,
        n_resamples=n_resamples,
    )


def _bootstrap_pointwise(
    yt: np.ndarray,
    pn: np.ndarray,
    pb: np.ndarray,
    block_codes: np.ndarray,
    *,
    n_blocks: int,
    strata_groups: list[np.ndarray] | None,
    macro_by_species: bool,
    metric_name: str,
    score_scale: int,
    noise_threshold: float,
    n_rows: int,
    n_resamples: int,
    rng: np.random.Generator,
    extra: dict[str, Any],
) -> tuple[BootstrapResult, dict[str, Any]]:
    point_new, point_base, eval_track, out_extra = _prepare_pointwise_track(
        yt,
        pn,
        pb,
        block_codes,
        n_blocks=n_blocks,
        strata_groups=strata_groups,
        macro_by_species=macro_by_species,
        metric_name=metric_name,
        score_scale=score_scale,
        noise_threshold=noise_threshold,
        extra=extra,
    )
    return (
        _run_shared_bootstrap_loop(
            point_new=point_new,
            point_base=point_base,
            track_evaluators=[eval_track] if eval_track is not None else [],
            n_blocks=n_blocks,
            strata_groups=strata_groups,
            n_rows=n_rows,
            n_resamples=n_resamples,
            rng=rng,
        ),
        out_extra,
    )


def _prepare_pointwise_track(
    yt: np.ndarray,
    pn: np.ndarray,
    pb: np.ndarray,
    block_codes: np.ndarray,
    *,
    n_blocks: int,
    strata_groups: list[np.ndarray] | None,
    macro_by_species: bool,
    metric_name: str,
    score_scale: int,
    noise_threshold: float,
    extra: dict[str, Any],
) -> tuple[
    float | None,
    float | None,
    Callable[[np.ndarray], tuple[float | None, float | None]] | None,
    dict[str, Any],
]:
    is_epic = metric_name.startswith("epic.")
    sub_metric = metric_name.split(".", 1)[1]
    if sub_metric.startswith("macro_"):
        sub_metric = sub_metric[len("macro_") :]

    if is_epic:
        if sub_metric not in ("geom_mean", "prauc", "spearman", "rocauc", "pearson", "mean_score"):
            raise ValueError(f"Unsupported EPIC metric {metric_name!r}")
        zero_fallback = True
        spear_kind = "spearman_dense"
        yt_v = pn_v = pb_v = blk_v = np.empty(0, dtype=np.float64)
    else:
        if sub_metric not in (
            "geom_mean",
            "prauc",
            "rocauc",
            "spearman_dense",
            "spearman_avg",
            "pearson",
        ):
            raise ValueError(f"Unsupported profile metric {metric_name!r}")
        valid = denoise_valid_mask(yt, noise_threshold=noise_threshold)
        yt_v = yt[valid]
        pn_v = pn[valid]
        pb_v = pb[valid]
        blk_v = block_codes[valid]
        if yt_v.size > 0 and (
            not bool(np.all(np.isfinite(pn_v))) or not bool(np.all(np.isfinite(pb_v)))
        ):
            raise ValueError("pred_new and pred_base must be finite on valid positions")
        zero_fallback = False
        spear_kind = "spearman_avg" if sub_metric == "spearman_avg" else "spearman_dense"

    need_hist = sub_metric in ("geom_mean", "prauc", "rocauc", "mean_score")
    need_rank = sub_metric in (
        "geom_mean",
        "spearman",
        "spearman_dense",
        "spearman_avg",
        "pearson",
        "mean_score",
    )
    rank_kind = "pearson" if sub_metric == "pearson" else spear_kind

    if is_epic:
        groups = _build_epic_pointwise_groups_streaming(
            yt,
            pn,
            pb,
            block_codes,
            n_blocks=n_blocks,
            strata_groups=strata_groups,
            macro_by_species=macro_by_species,
            sub_metric=sub_metric,
            score_scale=score_scale,
            noise_threshold=noise_threshold,
            need_hist=need_hist,
            need_rank=need_rank,
        )
    else:
        groups = _build_profile_pointwise_groups(
            yt_v,
            pn_v,
            pb_v,
            blk_v,
            n_blocks=n_blocks,
            strata_groups=strata_groups,
            macro_by_species=macro_by_species,
            sub_metric=sub_metric,
            spear_kind=spear_kind,
            need_hist=need_hist,
            need_rank=need_rank,
        )

    active_groups = [g for g in groups if g.point_new is not None and g.point_base is not None]
    pr_deltas = [g.prauc_delta for g in active_groups if g.prauc_delta is not None]
    sp_deltas = [g.spearman_delta for g in active_groups if g.spearman_delta is not None]
    extra["prauc_delta"] = float(np.mean(pr_deltas)) if pr_deltas else None
    extra["spearman_delta"] = float(np.mean(sp_deltas)) if sp_deltas else None

    paired_new = [g.point_new for g in active_groups if g.point_new is not None]
    paired_base = [g.point_base for g in active_groups if g.point_base is not None]
    point_new = float(np.mean(paired_new)) if active_groups else None
    point_base = float(np.mean(paired_base)) if active_groups else None

    def _eval_side(
        w: np.ndarray,
        p_pos: Any,
        p_neg: Any,
        r_helper: _WeightedRankHelper | None,
    ) -> float | None:
        prauc_val = 0.0
        rocauc_val = 0.0
        if need_hist:
            pos_h = np.asarray(w @ p_pos, dtype=np.float64).ravel()
            neg_h = np.asarray(w @ p_neg, dtype=np.float64).ravel()
            h_res = histogram_prauc_rocauc(pos_h, neg_h)
            prauc_val = h_res["prauc"]
            rocauc_val = h_res["rocauc"]
        if sub_metric == "prauc":
            return prauc_val
        if sub_metric == "rocauc":
            return rocauc_val

        assert r_helper is not None
        r_val = r_helper.eval_weights(w, kind=rank_kind, zero_fallback=zero_fallback)
        if r_val is None:
            return None
        if sub_metric in ("spearman", "spearman_dense", "spearman_avg", "pearson"):
            return r_val
        if sub_metric == "geom_mean":
            return float(math.sqrt(max(prauc_val, 0.0) * max(r_val, 0.0)))
        if sub_metric == "mean_score":
            return float(0.5 * (prauc_val + max(r_val, 0.0)))
        return None

    def _eval_track(w: np.ndarray) -> tuple[float | None, float | None]:
        if not active_groups:
            return None, None
        vals_new: list[float] = []
        vals_base: list[float] = []
        for g in active_groups:
            w_g = w[g.grp] if g.grp is not None else w
            sn = safe_finite_float(
                _eval_side(w_g, g.p_pos_new, g.p_neg_new, g.rank_helper_new)
            )
            sb = safe_finite_float(
                _eval_side(w_g, g.p_pos_base, g.p_neg_base, g.rank_helper_base)
            )
            if sn is None or sb is None:
                return None, None
            vals_new.append(sn)
            vals_base.append(sb)
        return float(np.mean(vals_new)), float(np.mean(vals_base))

    return point_new, point_base, (_eval_track if active_groups else None), extra


def _prepare_multiscale_track(
    yt_raw: np.ndarray,
    pn_raw: np.ndarray,
    pb_raw: np.ndarray,
    block_codes: np.ndarray,
    *,
    n_blocks: int,
    strata_groups: list[np.ndarray] | None,
    macro_by_species: bool,
    metric_name: str,
    interval_lengths: Sequence[int] | None,
    window_slices: Sequence[tuple[int, int]] | None,
    extra: dict[str, Any],
) -> tuple[
    float | None,
    float | None,
    Callable[[np.ndarray], tuple[float | None, float | None]] | None,
    dict[str, Any],
]:
    bin_size = _parse_multiscale_bin_size(metric_name)
    yt = yt_raw.ravel()
    pn = pn_raw.ravel()
    pb = pb_raw.ravel()

    if interval_lengths is not None:
        lengths = [int(x) for x in interval_lengths]
    elif yt_raw.ndim == 3 and yt_raw.shape[1] == 2:
        lengths = [int(yt_raw.shape[2])] * (2 * int(yt_raw.shape[0]))
    elif window_slices is not None:
        lengths = [int(end - start) for start, end in window_slices]
    else:
        lengths = _contiguous_run_lengths(block_codes)

    if any(x < 0 for x in lengths) or sum(lengths) != yt.size:
        raise ValueError(
            f"sum(interval_lengths) ({sum(lengths)}) != y_true.size ({yt.size})"
        )

    t_pool, pn_pool, blk_pool = _pool_intervals_for_bin(yt, pn, lengths, bin_size, block_codes)
    _, pb_pool, _ = _pool_intervals_for_bin(yt, pb, lengths, bin_size, block_codes)
    assert blk_pool is not None

    with np.errstate(invalid="ignore"):
        lt = np.log1p(t_pool)
        lpn = np.log1p(pn_pool)
        lpb = np.log1p(pb_pool)

    ms_groups: list[
        tuple[
            np.ndarray | None,
            float | None,
            float | None,
            tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
            tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
        ]
    ] = []
    if macro_by_species and strata_groups is not None and len(strata_groups) > 1:
        block_to_sp, local_block_idx = _build_species_block_maps(n_blocks, strata_groups)
        bin_sp = block_to_sp[blk_pool]
        for s_idx, grp in enumerate(strata_groups):
            sp_m = bin_sp == s_idx
            lt_s, lpn_s, lpb_s = lt[sp_m], lpn[sp_m], lpb[sp_m]
            blk_s = local_block_idx[blk_pool[sp_m]]
            m_blk = int(grp.size)
            ms_groups.append(
                (
                    grp,
                    pearson_r(lt_s, lpn_s),
                    pearson_r(lt_s, lpb_s),
                    _centered_block_pearson_stats(lt_s, lpn_s, blk_s, m_blk),
                    _centered_block_pearson_stats(lt_s, lpb_s, blk_s, m_blk),
                )
            )
    else:
        ms_groups.append(
            (
                None,
                pearson_r(lt, lpn),
                pearson_r(lt, lpb),
                _centered_block_pearson_stats(lt, lpn, blk_pool, n_blocks),
                _centered_block_pearson_stats(lt, lpb, blk_pool, n_blocks),
            )
        )

    active_ms = [g for g in ms_groups if g[1] is not None and g[2] is not None]
    paired_new = [g[1] for g in active_ms if g[1] is not None]
    paired_base = [g[2] for g in active_ms if g[2] is not None]
    point_new = float(np.mean(paired_new)) if active_ms else None
    point_base = float(np.mean(paired_base)) if active_ms else None

    def _eval_track(w: np.ndarray) -> tuple[float | None, float | None]:
        if not active_ms:
            return None, None
        vals_new: list[float] = []
        vals_base: list[float] = []
        for g_idx_arr, _, _, st_n, st_b in active_ms:
            w_g = w[g_idx_arr] if g_idx_arr is not None else w
            sn = safe_finite_float(_eval_centered_pearson_stats(w_g, st_n))
            sb = safe_finite_float(_eval_centered_pearson_stats(w_g, st_b))
            if sn is None or sb is None:
                return None, None
            vals_new.append(sn)
            vals_base.append(sb)
        return float(np.mean(vals_new)), float(np.mean(vals_base))

    return point_new, point_base, (_eval_track if active_ms else None), extra


def _bootstrap_multiscale(
    yt_raw: np.ndarray,
    pn_raw: np.ndarray,
    pb_raw: np.ndarray,
    block_codes: np.ndarray,
    *,
    n_blocks: int,
    strata_groups: list[np.ndarray] | None,
    macro_by_species: bool,
    metric_name: str,
    interval_lengths: Sequence[int] | None,
    window_slices: Sequence[tuple[int, int]] | None,
    n_rows: int,
    n_resamples: int,
    rng: np.random.Generator,
    extra: dict[str, Any],
) -> tuple[BootstrapResult, dict[str, Any]]:
    point_new, point_base, eval_track, out_extra = _prepare_multiscale_track(
        yt_raw,
        pn_raw,
        pb_raw,
        block_codes,
        n_blocks=n_blocks,
        strata_groups=strata_groups,
        macro_by_species=macro_by_species,
        metric_name=metric_name,
        interval_lengths=interval_lengths,
        window_slices=window_slices,
        extra=extra,
    )
    return (
        _run_shared_bootstrap_loop(
            point_new=point_new,
            point_base=point_base,
            track_evaluators=[eval_track] if eval_track is not None else [],
            n_blocks=n_blocks,
            strata_groups=strata_groups,
            n_rows=n_rows,
            n_resamples=n_resamples,
            rng=rng,
        ),
        out_extra,
    )


def _build_active_group_evaluator(
    *,
    metric_name: str,
    act_blocks: np.ndarray,
    n_group_blocks: int,
    jsd_n: np.ndarray,
    jsd_b: np.ndarray,
    cos_n: np.ndarray,
    cos_b: np.ndarray,
    pr_n: Sequence[float | None],
    pr_b: Sequence[float | None],
    nll_n: np.ndarray,
    nll_b: np.ndarray,
    log_t: np.ndarray,
    log_pn: np.ndarray,
    log_pb: np.ndarray,
    dir_t: np.ndarray,
    dir_pn: np.ndarray,
    dir_pb: np.ndarray,
    dom_n: np.ndarray,
    dom_b: np.ndarray,
    dom_blocks: np.ndarray,
) -> tuple[
    float | None,
    float | None,
    Callable[[np.ndarray], tuple[float | None, float | None]] | None,
]:
    if act_blocks.size == 0:
        return None, None, None

    if metric_name in ("active.jsd", "active.cosine", "active.poisson_nll"):
        if metric_name == "active.jsd":
            arr_n, arr_b = jsd_n, jsd_b
        elif metric_name == "active.cosine":
            arr_n, arr_b = cos_n, cos_b
        else:
            arr_n, arr_b = nll_n, nll_b

        point_new: float | None = float(np.mean(arr_n))
        point_base: float | None = float(np.mean(arr_b))
        sum_n = np.bincount(act_blocks, weights=arr_n, minlength=n_group_blocks)
        sum_b = np.bincount(act_blocks, weights=arr_b, minlength=n_group_blocks)
        cnt_blk = np.bincount(act_blocks, minlength=n_group_blocks).astype(np.float64)

        def _eval_mean(w: np.ndarray) -> tuple[float | None, float | None]:
            den = float(w @ cnt_blk)
            if den <= 0.0:
                return None, None
            return float((w @ sum_n) / den), float((w @ sum_b) / den)

        return point_new, point_base, _eval_mean

    if metric_name == "active.profile_pearson":
        valid_n = [x for x in pr_n if x is not None]
        valid_b = [x for x in pr_b if x is not None]
        point_new = float(np.mean(valid_n)) if valid_n else None
        point_base = float(np.mean(valid_b)) if valid_b else None

        mask_n = np.array([x is not None for x in pr_n], dtype=bool)
        mask_b = np.array([x is not None for x in pr_b], dtype=bool)
        vals_n = np.array([0.0 if x is None else x for x in pr_n], dtype=np.float64)
        vals_b = np.array([0.0 if x is None else x for x in pr_b], dtype=np.float64)
        sum_n = np.bincount(act_blocks[mask_n], weights=vals_n[mask_n], minlength=n_group_blocks)
        cnt_n = np.bincount(act_blocks[mask_n], minlength=n_group_blocks).astype(np.float64)
        sum_b = np.bincount(act_blocks[mask_b], weights=vals_b[mask_b], minlength=n_group_blocks)
        cnt_b = np.bincount(act_blocks[mask_b], minlength=n_group_blocks).astype(np.float64)

        def _eval_prof_r(w: np.ndarray) -> tuple[float | None, float | None]:
            dn = float(w @ cnt_n)
            db = float(w @ cnt_b)
            sn = float((w @ sum_n) / dn) if dn > 0.0 else None
            sb = float((w @ sum_b) / db) if db > 0.0 else None
            return sn, sb

        return point_new, point_base, _eval_prof_r

    if metric_name == "strand.dominant_acc":
        if dom_blocks.size == 0:
            return None, None, None
        point_new = float(np.mean(dom_n))
        point_base = float(np.mean(dom_b))
        sum_n = np.bincount(dom_blocks, weights=dom_n, minlength=n_group_blocks)
        sum_b = np.bincount(dom_blocks, weights=dom_b, minlength=n_group_blocks)
        cnt_blk = np.bincount(dom_blocks, minlength=n_group_blocks).astype(np.float64)

        def _eval_dom(w: np.ndarray) -> tuple[float | None, float | None]:
            den = float(w @ cnt_blk)
            if den <= 0.0:
                return None, None
            return float((w @ sum_n) / den), float((w @ sum_b) / den)

        return point_new, point_base, _eval_dom

    if metric_name in ("active.log_count_pearson", "strand.dir_r"):
        if metric_name == "active.log_count_pearson":
            x_arr, yn_arr, yb_arr = log_t, log_pn, log_pb
        else:
            x_arr, yn_arr, yb_arr = dir_t, dir_pn, dir_pb

        point_new = pearson_r(x_arr, yn_arr)
        point_base = pearson_r(x_arr, yb_arr)
        stats_n = _centered_block_pearson_stats(x_arr, yn_arr, act_blocks, n_group_blocks)
        stats_b = _centered_block_pearson_stats(x_arr, yb_arr, act_blocks, n_group_blocks)

        def _eval_corr(w: np.ndarray) -> tuple[float | None, float | None]:
            return (
                _eval_centered_pearson_stats(w, stats_n),
                _eval_centered_pearson_stats(w, stats_b),
            )

        return point_new, point_base, _eval_corr

    # active.log_count_spearman
    if log_t.size >= 2:
        rx = np.asarray(rankdata(log_t, method="average"), dtype=np.float64)
        rn = np.asarray(rankdata(log_pn, method="average"), dtype=np.float64)
        rb = np.asarray(rankdata(log_pb, method="average"), dtype=np.float64)
        point_new = pearson_r(rx, rn)
        point_base = pearson_r(rx, rb)
    else:
        point_new = None
        point_base = None
    rh_n = _WeightedRankHelper(log_t, log_pn, act_blocks)
    rh_b = _WeightedRankHelper(log_t, log_pb, act_blocks)

    def _eval_sp(w: np.ndarray) -> tuple[float | None, float | None]:
        return (
            rh_n.eval_weights(w, kind="spearman_avg", zero_fallback=False),
            rh_b.eval_weights(w, kind="spearman_avg", zero_fallback=False),
        )

    return point_new, point_base, _eval_sp


def _prepare_active_windows_track(
    yt_raw: np.ndarray,
    pn_raw: np.ndarray,
    pb_raw: np.ndarray,
    block_codes: np.ndarray,
    *,
    n_blocks: int,
    strata_groups: list[np.ndarray] | None,
    macro_by_species: bool,
    metric_name: str,
    window_slices: Sequence[tuple[int, int]] | None,
    active_min_total: float,
    extra: dict[str, Any],
) -> tuple[
    float | None,
    float | None,
    Callable[[np.ndarray], tuple[float | None, float | None]] | None,
    dict[str, Any],
]:
    if not math.isfinite(active_min_total) or active_min_total < 0.0:
        raise ValueError(f"active_min_total must be finite and >= 0, got {active_min_total!r}")

    supported_active = {
        "active.jsd",
        "active.cosine",
        "active.profile_pearson",
        "active.log_count_pearson",
        "active.log_count_spearman",
        "active.poisson_nll",
        "strand.dir_r",
        "strand.dominant_acc",
    }
    if metric_name not in supported_active:
        raise ValueError(f"Unsupported active/strand metric {metric_name!r}")

    windows_yt: list[np.ndarray] = []
    windows_pn: list[np.ndarray] = []
    windows_pb: list[np.ndarray] = []
    win_blocks: list[int] = []

    if yt_raw.ndim == 3 and yt_raw.shape[1] == 2:
        n_win = int(yt_raw.shape[0])
        blk_win = (
            block_codes if block_codes.size == n_win else block_codes.reshape(n_win, -1)[:, 0]
        )
        for w_idx in range(n_win):
            windows_yt.append(yt_raw[w_idx])
            windows_pn.append(pn_raw[w_idx])
            windows_pb.append(pb_raw[w_idx])
            win_blocks.append(int(blk_win[w_idx]))
    elif yt_raw.ndim == 1 and window_slices is not None:
        for start, end in window_slices:
            length = int(end - start)
            if length < 2 or length % 2 != 0:
                raise ValueError(
                    f"Each window slice must have even positive length 2*L, got ({start}, {end})"
                )
            half = length // 2
            windows_yt.append(yt_raw[start:end].reshape(2, half))
            windows_pn.append(pn_raw[start:end].reshape(2, half))
            windows_pb.append(pb_raw[start:end].reshape(2, half))
            win_blocks.append(int(block_codes[start]))
    else:
        raise ValueError(
            "active.* and strand.* bootstrap require (N, 2, L) windows or window_slices"
        )

    # Filter to active finite windows
    act_blocks_list: list[int] = []
    jsd_n: list[float] = []
    jsd_b: list[float] = []
    cos_n: list[float] = []
    cos_b: list[float] = []
    pr_n: list[float | None] = []
    pr_b: list[float | None] = []
    nll_n: list[float] = []
    nll_b: list[float] = []
    log_t_list: list[float] = []
    log_pn_list: list[float] = []
    log_pb_list: list[float] = []
    dir_t_list: list[float] = []
    dir_pn_list: list[float] = []
    dir_pb_list: list[float] = []
    dom_n_list: list[float] = []
    dom_b_list: list[float] = []
    dom_blocks_list: list[int] = []

    for yt_w, pn_w, pb_w, b_id in zip(
        windows_yt, windows_pn, windows_pb, win_blocks, strict=True
    ):
        if not (
            bool(np.all(np.isfinite(yt_w)))
            and bool(np.all(np.isfinite(pn_w)))
            and bool(np.all(np.isfinite(pb_w)))
        ):
            continue
        t_tot = float(np.sum(yt_w))
        if t_tot < active_min_total:
            continue

        j_n, c_n, r_n, l_n, tp, tm, ppn, pmn = _per_window_active_stats(yt_w, pn_w)
        j_b, c_b, r_b, l_b, _, _, ppb, pmb = _per_window_active_stats(yt_w, pb_w)
        act_blocks_list.append(b_id)
        jsd_n.append(j_n)
        jsd_b.append(j_b)
        cos_n.append(c_n)
        cos_b.append(c_b)
        pr_n.append(r_n)
        pr_b.append(r_b)
        nll_n.append(l_n)
        nll_b.append(l_b)

        log_t_list.append(math.log1p(max(t_tot, 0.0)))
        log_pn_list.append(math.log1p(max(ppn + pmn, 0.0)))
        log_pb_list.append(math.log1p(max(ppb + pmb, 0.0)))

        dir_t_list.append((tp - tm) / t_tot if t_tot > 0.0 else 0.0)
        pt_n = ppn + pmn
        pt_b = ppb + pmb
        dir_pn_list.append((ppn - pmn) / pt_n if pt_n > 0.0 else 0.0)
        dir_pb_list.append((ppb - pmb) / pt_b if pt_b > 0.0 else 0.0)

        if tp != tm:
            t_sgn = 1.0 if tp > tm else -1.0
            n_sgn = 1.0 if ppn > pmn else (-1.0 if pmn > ppn else 0.0)
            b_sgn = 1.0 if ppb > pmb else (-1.0 if pmb > ppb else 0.0)
            dom_n_list.append(1.0 if t_sgn == n_sgn else 0.0)
            dom_b_list.append(1.0 if t_sgn == b_sgn else 0.0)
            dom_blocks_list.append(b_id)

    act_blocks = np.asarray(act_blocks_list, dtype=np.int64)
    n_act = int(act_blocks.size)

    if n_act == 0:
        return None, None, None, extra

    jsd_n_arr = np.asarray(jsd_n, dtype=np.float64)
    jsd_b_arr = np.asarray(jsd_b, dtype=np.float64)
    cos_n_arr = np.asarray(cos_n, dtype=np.float64)
    cos_b_arr = np.asarray(cos_b, dtype=np.float64)
    nll_n_arr = np.asarray(nll_n, dtype=np.float64)
    nll_b_arr = np.asarray(nll_b, dtype=np.float64)
    log_t_arr = np.asarray(log_t_list, dtype=np.float64)
    log_pn_arr = np.asarray(log_pn_list, dtype=np.float64)
    log_pb_arr = np.asarray(log_pb_list, dtype=np.float64)
    dir_t_arr = np.asarray(dir_t_list, dtype=np.float64)
    dir_pn_arr = np.asarray(dir_pn_list, dtype=np.float64)
    dir_pb_arr = np.asarray(dir_pb_list, dtype=np.float64)
    dom_n_arr = np.asarray(dom_n_list, dtype=np.float64)
    dom_b_arr = np.asarray(dom_b_list, dtype=np.float64)
    dom_blk_arr = np.asarray(dom_blocks_list, dtype=np.int64)

    group_evals: list[
        tuple[
            np.ndarray | None,
            float | None,
            float | None,
            Callable[[np.ndarray], tuple[float | None, float | None]] | None,
        ]
    ] = []

    if macro_by_species and strata_groups is not None and len(strata_groups) > 1:
        block_to_sp, local_block_idx = _build_species_block_maps(n_blocks, strata_groups)
        act_sp = block_to_sp[act_blocks]
        dom_sp = block_to_sp[dom_blk_arr] if dom_blk_arr.size > 0 else np.empty(0, dtype=np.int64)
        for s_idx, grp in enumerate(strata_groups):
            am = act_sp == s_idx
            dm = dom_sp == s_idx
            pn_g, pb_g, fn_g = _build_active_group_evaluator(
                metric_name=metric_name,
                act_blocks=local_block_idx[act_blocks[am]],
                n_group_blocks=int(grp.size),
                jsd_n=jsd_n_arr[am],
                jsd_b=jsd_b_arr[am],
                cos_n=cos_n_arr[am],
                cos_b=cos_b_arr[am],
                pr_n=[pr_n[i] for i in np.flatnonzero(am).tolist()],
                pr_b=[pr_b[i] for i in np.flatnonzero(am).tolist()],
                nll_n=nll_n_arr[am],
                nll_b=nll_b_arr[am],
                log_t=log_t_arr[am],
                log_pn=log_pn_arr[am],
                log_pb=log_pb_arr[am],
                dir_t=dir_t_arr[am],
                dir_pn=dir_pn_arr[am],
                dir_pb=dir_pb_arr[am],
                dom_n=dom_n_arr[dm],
                dom_b=dom_b_arr[dm],
                dom_blocks=local_block_idx[dom_blk_arr[dm]] if dm.size > 0 else dom_blk_arr,
            )
            group_evals.append((grp, pn_g, pb_g, fn_g))
    else:
        pn_g, pb_g, fn_g = _build_active_group_evaluator(
            metric_name=metric_name,
            act_blocks=act_blocks,
            n_group_blocks=n_blocks,
            jsd_n=jsd_n_arr,
            jsd_b=jsd_b_arr,
            cos_n=cos_n_arr,
            cos_b=cos_b_arr,
            pr_n=pr_n,
            pr_b=pr_b,
            nll_n=nll_n_arr,
            nll_b=nll_b_arr,
            log_t=log_t_arr,
            log_pn=log_pn_arr,
            log_pb=log_pb_arr,
            dir_t=dir_t_arr,
            dir_pn=dir_pn_arr,
            dir_pb=dir_pb_arr,
            dom_n=dom_n_arr,
            dom_b=dom_b_arr,
            dom_blocks=dom_blk_arr,
        )
        group_evals.append((None, pn_g, pb_g, fn_g))

    active_paired = [
        (grp, pn_g, pb_g, fn)
        for grp, pn_g, pb_g, fn in group_evals
        if pn_g is not None and pb_g is not None and fn is not None
    ]
    point_new = float(np.mean([x[1] for x in active_paired])) if active_paired else None
    point_base = float(np.mean([x[2] for x in active_paired])) if active_paired else None
    active_groups = [(grp, fn) for grp, _, _, fn in active_paired]

    def _eval_track(weights: np.ndarray) -> tuple[float | None, float | None]:
        if not active_groups:
            return None, None
        vals_new: list[float] = []
        vals_base: list[float] = []
        for g_idx_arr, fn in active_groups:
            w_g = weights[g_idx_arr] if g_idx_arr is not None else weights
            raw_n, raw_b = fn(w_g)
            sn = safe_finite_float(raw_n)
            sb = safe_finite_float(raw_b)
            if sn is None or sb is None:
                return None, None
            vals_new.append(sn)
            vals_base.append(sb)
        return float(np.mean(vals_new)), float(np.mean(vals_base))

    return point_new, point_base, (_eval_track if active_groups else None), extra


def _bootstrap_active_windows(
    yt_raw: np.ndarray,
    pn_raw: np.ndarray,
    pb_raw: np.ndarray,
    blk_raw: np.ndarray,
    block_codes: np.ndarray,
    *,
    n_blocks: int,
    strata_groups: list[np.ndarray] | None,
    macro_by_species: bool,
    metric_name: str,
    window_slices: Sequence[tuple[int, int]] | None,
    active_min_total: float,
    n_rows: int,
    n_resamples: int,
    rng: np.random.Generator,
    extra: dict[str, Any],
) -> tuple[BootstrapResult, dict[str, Any]]:
    _ = blk_raw
    point_new, point_base, eval_track, out_extra = _prepare_active_windows_track(
        yt_raw,
        pn_raw,
        pb_raw,
        block_codes,
        n_blocks=n_blocks,
        strata_groups=strata_groups,
        macro_by_species=macro_by_species,
        metric_name=metric_name,
        window_slices=window_slices,
        active_min_total=active_min_total,
        extra=extra,
    )
    return (
        _run_shared_bootstrap_loop(
            point_new=point_new,
            point_base=point_base,
            track_evaluators=[eval_track] if eval_track is not None else [],
            n_blocks=n_blocks,
            strata_groups=strata_groups,
            n_rows=n_rows,
            n_resamples=n_resamples,
            rng=rng,
        ),
        out_extra,
    )


def paired_block_bootstrap_multitrack(
    tracks: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    *,
    n_blocks: int,
    strata_groups: list[np.ndarray] | None,
    metric_name: str,
    score_scale: int = 100_000,
    noise_threshold: float = 0.0,
    interval_lengths: Sequence[int] | None = None,
    window_slices: Sequence[tuple[int, int]] | None = None,
    active_min_total: float = 10.0,
    n_resamples: int = 5000,
    seed: int = 42,
    macro_by_species: bool = False,
) -> tuple[BootstrapResult, list[dict[str, Any]]]:
    """Run shared-block paired bootstrap across tracks, computing macro-delta per replicate."""
    if n_resamples < 0:
        raise ValueError(f"n_resamples must be >= 0, got {n_resamples}")
    if not tracks:
        return (
            BootstrapResult(
                n_clusters=0,
                n_rows=0,
                n_resamples=n_resamples,
                n_valid_resamples=0,
            ),
            [],
        )

    use_macro = bool(
        (macro_by_species or metric_name.startswith("epic.macro_"))
        and strata_groups is not None
        and len(strata_groups) > 1
    )
    is_epic_metric = metric_name.startswith("epic.")
    track_pts_new: list[float] = []
    track_pts_base: list[float] = []
    track_evaluators: list[Callable[[np.ndarray], tuple[float | None, float | None]]] = []
    track_extras: list[dict[str, Any]] = []
    total_rows = 0

    for yt_t, pn_t, pb_t, blk_codes_t in tracks:
        if is_epic_metric:
            yt_raw = np.asarray(yt_t)
            pn_raw = np.asarray(pn_t)
            pb_raw = np.asarray(pb_t)
            if not (
                np.issubdtype(yt_raw.dtype, np.number)
                and np.issubdtype(pn_raw.dtype, np.number)
                and np.issubdtype(pb_raw.dtype, np.number)
            ):
                yt_raw = np.asarray(yt_t, dtype=np.float64)
                pn_raw = np.asarray(pn_t, dtype=np.float64)
                pb_raw = np.asarray(pb_t, dtype=np.float64)
        else:
            yt_raw = np.asarray(yt_t, dtype=np.float64)
            pn_raw = np.asarray(pn_t, dtype=np.float64)
            pb_raw = np.asarray(pb_t, dtype=np.float64)

        total_rows += int(yt_raw.size)
        blk_arr = np.asarray(blk_codes_t, dtype=np.int32)
        extra_t: dict[str, Any] = {
            "metric_name": metric_name,
            "prauc_delta": None,
            "spearman_delta": None,
        }

        if metric_name.startswith("epic.") or metric_name.startswith("profile."):
            pt_n, pt_b, fn_t, ex_t = _prepare_pointwise_track(
                yt_raw.ravel(),
                pn_raw.ravel(),
                pb_raw.ravel(),
                blk_arr.ravel(),
                n_blocks=n_blocks,
                strata_groups=strata_groups,
                macro_by_species=use_macro,
                metric_name=metric_name,
                score_scale=score_scale,
                noise_threshold=noise_threshold,
                extra=extra_t,
            )
        elif metric_name.startswith("multiscale."):
            pt_n, pt_b, fn_t, ex_t = _prepare_multiscale_track(
                yt_raw,
                pn_raw,
                pb_raw,
                blk_arr.ravel(),
                n_blocks=n_blocks,
                strata_groups=strata_groups,
                macro_by_species=use_macro,
                metric_name=metric_name,
                interval_lengths=interval_lengths,
                window_slices=window_slices,
                extra=extra_t,
            )
        elif metric_name.startswith("active.") or metric_name.startswith("strand."):
            pt_n, pt_b, fn_t, ex_t = _prepare_active_windows_track(
                yt_raw,
                pn_raw,
                pb_raw,
                blk_arr,
                n_blocks=n_blocks,
                strata_groups=strata_groups,
                macro_by_species=use_macro,
                metric_name=metric_name,
                window_slices=window_slices,
                active_min_total=active_min_total,
                extra=extra_t,
            )
        else:
            raise ValueError(
                f"Unsupported metric_name for paired_block_bootstrap_multitrack: {metric_name!r}"
            )

        track_extras.append(ex_t)
        if pt_n is not None and pt_b is not None and fn_t is not None:
            track_pts_new.append(pt_n)
            track_pts_base.append(pt_b)
            track_evaluators.append(fn_t)

    all_ok = len(track_evaluators) == len(tracks)
    point_new = float(np.mean(track_pts_new)) if all_ok else None
    point_base = float(np.mean(track_pts_base)) if all_ok else None
    rng = np.random.default_rng(seed)
    res = _run_shared_bootstrap_loop(
        point_new=point_new,
        point_base=point_base,
        track_evaluators=track_evaluators if all_ok else [],
        n_blocks=n_blocks,
        strata_groups=strata_groups,
        n_rows=total_rows,
        n_resamples=n_resamples,
        rng=rng,
    )
    return res, track_extras


__all__ = [
    "_encode_blocks_and_strata",
    "active_window_metrics",
    "compute_epic_scores",
    "compute_ibis_log_rank_scores",
    "continuous_prauc_rocauc",
    "denoise_valid_mask",
    "histogram_prauc_rocauc",
    "multiscale_log1p_pearson",
    "paired_block_bootstrap",
    "paired_block_bootstrap_multitrack",
    "positives_rank_metrics",
    "quantize_unit_interval",
]
