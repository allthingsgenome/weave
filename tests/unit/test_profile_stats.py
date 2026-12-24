from __future__ import annotations

import gc
import math
import tracemalloc

import numpy as np
import pytest
from scipy.spatial.distance import jensenshannon
from scipy.stats import rankdata

from weave.tasks.profile_stats import (
    active_window_metrics,
    compute_epic_scores,
    compute_ibis_log_rank_scores,
    continuous_prauc_rocauc,
    denoise_valid_mask,
    histogram_prauc_rocauc,
    multiscale_log1p_pearson,
    paired_block_bootstrap,
    positives_rank_metrics,
    quantize_unit_interval,
)
from weave.tasks.stats import BootstrapResult, pearson_r


def _reference_scorer_loop(pos_counts: np.ndarray, neg_counts: np.ndarray) -> tuple[float, float]:
    """Direct verbatim `autosome-ru/EPIC_scoring/scorer.py` loop reference."""
    total_pos = float(np.sum(pos_counts))
    total_neg = float(np.sum(neg_counts))
    if total_pos == 0.0 or total_neg == 0.0:
        return 0.0, 0.0

    neg_below = 0.0
    auc_num = 0.0
    for pos, neg in zip(pos_counts, neg_counts, strict=True):
        if pos > 0:
            auc_num += float(pos) * (neg_below + float(neg) / 2.0)
        neg_below += float(neg)
    rocauc = auc_num / (total_pos * total_neg)

    tp = 0.0
    seen = 0.0
    prauc = 0.0
    for pos, neg in zip(pos_counts[::-1], neg_counts[::-1], strict=True):
        p = float(pos)
        n = float(neg)
        if p > 0:
            tp += p
            seen += p + n
            prauc += (tp / seen) * (p / total_pos)
        else:
            seen += n
    return prauc, rocauc


def _naive_tie_aware_reference(
    y_true_pos: np.ndarray,
    y_pred: np.ndarray,
) -> tuple[float, float]:
    """O(N^2) pairwise/tie-aware reference independent of histogram implementation."""
    pos_scores = y_pred[y_true_pos]
    neg_scores = y_pred[~y_true_pos]
    total_pos = pos_scores.size
    total_neg = neg_scores.size
    if total_pos == 0 or total_neg == 0:
        return 0.0, 0.0

    # ROC-AUC via pairwise Mann-Whitney U with 0.5 tie credit
    diff = pos_scores[:, None] - neg_scores[None, :]
    rocauc = float(np.mean((diff > 0.0) + 0.5 * (diff == 0.0)))

    # PR-AUC via exact sklearn average_precision_score step-function over descending unique scores
    uniq_desc = np.sort(np.unique(y_pred))[::-1]
    tp = 0
    seen = 0
    prauc = 0.0
    for thr in uniq_desc:
        p_t = int(np.sum(pos_scores == thr))
        n_t = int(np.sum(neg_scores == thr))
        if p_t > 0:
            tp += p_t
            seen += p_t + n_t
            prauc += (tp / seen) * (p_t / total_pos)
        else:
            seen += n_t
    return prauc, rocauc


def test_histogram_prauc_rocauc_matches_exact_tie_reference_within_1e12() -> None:
    rng = np.random.default_rng(123)
    # Construct heavy-tie predictions quantized to 1001 bins (0.000 .. 1.000)
    n = 600
    y_true = np.zeros(n, dtype=np.float64)
    pos_idx = rng.choice(n, size=75, replace=False)
    y_true[pos_idx] = rng.integers(1, 25, size=75).astype(np.float64)

    raw_pred = np.zeros(n, dtype=np.float64)
    raw_pred[pos_idx] = rng.uniform(0.1, 1.0, size=75)
    neg_idx = np.setdiff1d(np.arange(n), pos_idx)
    raw_pred[neg_idx] = rng.choice([0.0, 0.05, 0.25, 0.5, 0.8], size=neg_idx.size)

    score_scale = 1_000
    bins, y_quant = quantize_unit_interval(raw_pred, score_scale=score_scale)
    pos_mask = y_true > 0
    pos_counts = np.bincount(bins[pos_mask], minlength=score_scale + 1)
    neg_counts = np.bincount(bins[~pos_mask], minlength=score_scale + 1)

    got = histogram_prauc_rocauc(pos_counts, neg_counts)
    loop_prauc, loop_rocauc = _reference_scorer_loop(pos_counts, neg_counts)
    naive_prauc, naive_rocauc = _naive_tie_aware_reference(pos_mask, y_quant)

    assert abs(got["prauc"] - loop_prauc) < 1e-12
    assert abs(got["rocauc"] - loop_rocauc) < 1e-12
    assert abs(got["prauc"] - naive_prauc) < 1e-12
    assert abs(got["rocauc"] - naive_rocauc) < 1e-12

    # Continuous exact mode matches naive reference identically
    cont_exact = continuous_prauc_rocauc(pos_mask, raw_pred, exact_limit=5_000_000)
    cont_prauc, cont_rocauc = _naive_tie_aware_reference(pos_mask, raw_pred)
    assert abs(cont_exact["prauc"] - cont_prauc) < 1e-12
    assert abs(cont_exact["rocauc"] - cont_rocauc) < 1e-12

    # Fine-bin approximation path (force exact_limit < n) tracks exact closely
    cont_approx = continuous_prauc_rocauc(
        pos_mask, raw_pred, exact_limit=100, fine_bins=50_000
    )
    assert abs(cont_approx["prauc"] - cont_prauc) < 1e-3
    assert abs(cont_approx["rocauc"] - cont_rocauc) < 1e-3

    # Degenerate single-class edge case returns 0.0
    assert histogram_prauc_rocauc(np.zeros(10), np.ones(10)) == {"prauc": 0.0, "rocauc": 0.0}
    assert histogram_prauc_rocauc(np.ones(10), np.zeros(10)) == {"prauc": 0.0, "rocauc": 0.0}

    # Unit-interval validation rejects out-of-range and non-finite inputs
    with pytest.raises(ValueError):
        quantize_unit_interval(np.array([-0.01, 0.5]))
    with pytest.raises(ValueError):
        quantize_unit_interval(np.array([0.1, 1.001]))
    with pytest.raises(ValueError):
        quantize_unit_interval(np.array([0.1, np.nan]))


def test_noise_threshold_excludes_singletons_from_valid() -> None:
    y_true = np.array([0.0, 0.5, 1.0, 1.0001, 2.0, 5.0, np.nan, np.inf])
    valid_t0 = denoise_valid_mask(y_true, noise_threshold=0.0)
    assert np.array_equal(valid_t0, np.array([True, True, True, True, True, True, False, False]))

    valid_t1 = denoise_valid_mask(y_true, noise_threshold=1.0)
    # 0.5 and 1.0 satisfy 0 < y <= 1.0, so excluded from both positives and negatives
    assert np.array_equal(valid_t1, np.array([True, False, False, True, True, True, False, False]))

    # Mutating predictions at singleton positions (0 < y <= 1.0) must not alter EPIC scores
    pred_a = np.array([0.01, 0.99, 0.99, 0.4, 0.7, 0.9, 0.2, 0.3])
    pred_b = np.array([0.01, 0.00, 0.00, 0.4, 0.7, 0.9, 0.2, 0.3])
    scores_a = compute_epic_scores(y_true, pred_a, score_scale=100_000, noise_threshold=1.0)
    scores_b = compute_epic_scores(y_true, pred_b, score_scale=100_000, noise_threshold=1.0)

    assert scores_a["n_valid"] == 4
    assert scores_a["n_positive"] == 3
    assert scores_a["n_negative"] == 1
    assert scores_a["prauc"] == pytest.approx(scores_b["prauc"], abs=1e-12)
    assert scores_a["spearman"] == pytest.approx(scores_b["spearman"], abs=1e-12)
    assert scores_a["geom_mean"] == pytest.approx(scores_b["geom_mean"], abs=1e-12)


def test_dense_rank_spearman_vs_average_rank_and_quantization_collapse() -> None:
    # Heavily tied integer ground truth vs continuous predictions quantized onto 3 bins
    y_true_pos = np.array([1.0, 1.0, 1.0, 2.0, 2.0, 5.0, 10.0, 20.0])
    y_pred_pos = np.array([0.11, 0.12, 0.13, 0.21, 0.22, 0.51, 0.81, 0.91])

    ranks_metrics = positives_rank_metrics(y_true_pos, y_pred_pos, epic_zero_fallback=False)
    expected_dense = pearson_r(
        rankdata(y_true_pos, method="dense"), rankdata(y_pred_pos, method="dense")
    )
    expected_avg = pearson_r(
        rankdata(y_true_pos, method="average"), rankdata(y_pred_pos, method="average")
    )
    assert expected_dense is not None and expected_avg is not None
    assert ranks_metrics["spearman_dense"] == pytest.approx(expected_dense, abs=1e-12)
    assert ranks_metrics["spearman_avg"] == pytest.approx(expected_avg, abs=1e-12)
    assert abs(expected_dense - expected_avg) > 0.01

    # Edge fallback behavior: constant predictions -> 0.0 if epic_zero_fallback else None
    const_epic = positives_rank_metrics(
        y_true_pos, np.ones_like(y_true_pos), epic_zero_fallback=True
    )
    const_prof = positives_rank_metrics(
        y_true_pos, np.ones_like(y_true_pos), epic_zero_fallback=False
    )
    assert const_epic == {"spearman_dense": 0.0, "spearman_avg": 0.0, "pearson": 0.0}
    assert const_prof == {"spearman_dense": None, "spearman_avg": None, "pearson": None}

    # Quantization collapse: continuous signal in [0, 3e-5] collapses into <= 3 bins at 1e5 scale
    rng = np.random.default_rng(17)
    n_neg = 200
    n_pos = 120
    y_true_full = np.concatenate([np.zeros(n_neg), np.arange(1, n_pos + 1, dtype=np.float64)])
    # Strictly monotone small predictions in [0.0, 2.4e-5] -> quantizes to {0, 1e-5, 2e-5}
    pos_preds = np.linspace(0.0, 2.4e-5, n_pos)
    neg_preds = rng.uniform(0.0, 0.4e-5, size=n_neg)
    y_pred_full = np.concatenate([neg_preds, pos_preds])

    epic_res = compute_epic_scores(y_true_full, y_pred_full, score_scale=100_000)
    q_gap = epic_res["q_gap"]
    assert q_gap["positive_unique_levels"] <= 3
    assert q_gap["unquantized_spearman_dense"] > 0.99
    assert q_gap["quantization_spearman_loss"] > 0.05
    expected_geom = math.sqrt(max(epic_res["prauc"], 0.0) * max(epic_res["spearman"], 0.0))
    expected_mean = 0.5 * (epic_res["prauc"] + max(epic_res["spearman"], 0.0))
    assert epic_res["geom_mean"] == pytest.approx(expected_geom, abs=1e-12)
    assert epic_res["mean_score"] == pytest.approx(expected_mean, abs=1e-12)


def test_multiscale_never_crosses_interval_boundaries_and_flags_minus_shift() -> None:
    rng = np.random.default_rng(99)
    # Build intervals of lengths 105 and 107 (trailing 5 bp & 7 bp dropped for b=10,100)
    # Put huge spikes in trailing partial bins to prove they are dropped and never bleed across
    iv1 = rng.poisson(2.0, size=105).astype(np.float64)
    iv2 = rng.poisson(2.0, size=107).astype(np.float64)
    iv1[100:] = 0.0
    iv2[100:] = 0.0

    y_true = np.concatenate([iv1, iv2])
    y_pred_exact = y_true.copy()
    # Corrupt trailing partial bins in pred only; must leave b=100 and b=10 completely unchanged!
    y_pred_corrupt_tail = y_pred_exact.copy()
    y_pred_corrupt_tail[100:105] = 1e6
    y_pred_corrupt_tail[205:212] = 1e6

    res_exact = multiscale_log1p_pearson(
        y_true, y_pred_exact, interval_lengths=[105, 107], bin_sizes=(1, 10, 100)
    )
    res_tail = multiscale_log1p_pearson(
        y_true, y_pred_corrupt_tail, interval_lengths=[105, 107], bin_sizes=(10, 100)
    )
    assert res_tail["multiscale.10bp_pearson"] == pytest.approx(1.0, abs=1e-12)
    assert res_tail["multiscale.100bp_pearson"] == pytest.approx(1.0, abs=1e-12)
    assert res_exact["multiscale.1bp_pearson"] == pytest.approx(1.0, abs=1e-12)

    # 1 bp shift: drops 1 bp correlation while keeping 100 bp pooled correlation high
    iv_long = np.zeros(1000, dtype=np.float64)
    # Place sharp peaks spaced by 50 bp
    for pos in range(20, 980, 50):
        iv_long[pos] = 50.0 + (pos / 100.0)
    iv_shifted = np.roll(iv_long, 1)
    ms_shift = multiscale_log1p_pearson(
        iv_long, iv_shifted, interval_lengths=[1000], bin_sizes=(1, 10, 100, 1000)
    )
    assert ms_shift["multiscale.1bp_pearson"] is not None
    assert ms_shift["multiscale.100bp_pearson"] is not None
    assert ms_shift["multiscale.1bp_pearson"] < 0.0
    assert ms_shift["multiscale.100bp_pearson"] > 0.90
    # Single 1000 bp bin has < 2 bins so correlation is None
    assert ms_shift["multiscale.1000bp_pearson"] is None


def test_active_window_metrics_returns_none_when_no_active_windows_and_exact_jsd_on_active(
) -> None:
    # No active windows (all T_w < 10.0) -> all keys strictly None (never 0.0)
    yt_low = np.ones((4, 2, 10), dtype=np.float64) * 0.2  # T_w = 4.0 < 10.0
    yp_low = yt_low.copy()
    res_none = active_window_metrics(yt_low, yp_low, min_total=10.0)
    assert len(res_none) == 8
    assert all(val is None for val in res_none.values())

    # Active windows: 3 windows of shape (2, 20), plus 1 inactive window filtered out
    yt = np.zeros((4, 2, 20), dtype=np.float64)
    # Window 0: + dominant
    yt[0, 0, 3] = 20.0
    yt[0, 1, 12] = 5.0
    # Window 1: - dominant
    yt[1, 0, 5] = 4.0
    yt[1, 1, 8] = 36.0
    # Window 2: + dominant
    yt[2, 0, 10] = 50.0
    yt[2, 1, 2] = 10.0
    # Window 3: inactive (sum = 2.0 < 10.0)
    yt[3, 0, 1] = 2.0

    res_perfect = active_window_metrics(yt, yt.copy(), min_total=10.0)
    assert res_perfect["active.jsd"] == pytest.approx(0.0, abs=1e-12)
    assert res_perfect["active.cosine"] == pytest.approx(1.0, abs=1e-12)
    assert res_perfect["active.profile_pearson"] == pytest.approx(1.0, abs=1e-12)
    assert res_perfect["active.log_count_pearson"] == pytest.approx(1.0, abs=1e-12)
    assert res_perfect["active.log_count_spearman"] == pytest.approx(1.0, abs=1e-12)
    assert res_perfect["strand.dir_r"] == pytest.approx(1.0, abs=1e-12)
    assert res_perfect["strand.dominant_acc"] == pytest.approx(1.0, abs=1e-12)
    assert res_perfect["active.poisson_nll"] is not None
    assert res_perfect["active.poisson_nll"] >= 0.0

    # Zero-prediction fallback: JSD uses uniform 1/(2L), dominant_acc is 0.0 (not 1.0 on minus!)
    yp_zero = np.zeros_like(yt)
    res_zero = active_window_metrics(yt, yp_zero, min_total=10.0)
    expected_jsds = []
    uniform = np.full(40, 1.0 / 40.0)
    for w in range(3):
        p = yt[w].ravel()
        p = p / np.sum(p)
        expected_jsds.append(float(jensenshannon(p, uniform, base=2.0)))
    assert res_zero["active.jsd"] == pytest.approx(float(np.mean(expected_jsds)), abs=1e-12)
    assert res_zero["active.cosine"] == pytest.approx(0.0, abs=1e-12)
    assert res_zero["active.profile_pearson"] is None
    assert res_zero["strand.dominant_acc"] == pytest.approx(0.0, abs=1e-12)


def test_paired_block_bootstrap_sparse_histograms_and_species_stratification() -> None:
    rng = np.random.default_rng(2026)
    n_blocks = 24
    block_len = 250
    n = n_blocks * block_len
    block_ids = np.repeat(np.arange(n_blocks), block_len)
    species_ids = np.where(block_ids < 12, "sp_a", "sp_b")

    y_true = np.zeros(n, dtype=np.float64)
    pos_mask = rng.random(n) < 0.08
    y_true[pos_mask] = rng.integers(1, 30, size=int(np.sum(pos_mask))).astype(np.float64)

    # Strictly better predictor than baseline
    pred_base = np.clip(rng.uniform(0.0, 0.25, size=n) + 0.002 * y_true, 0.0, 1.0)
    pred_new = np.clip(
        0.02 * (y_true == 0) + np.where(y_true > 0, 0.35 + 0.02 * y_true, 0.0)
        + rng.uniform(0.0, 0.1, size=n),
        0.0,
        1.0,
    )

    boot1, meta1 = paired_block_bootstrap(
        y_true,
        pred_new,
        pred_base,
        block_ids,
        metric_name="epic.geom_mean",
        species_ids=species_ids,
        n_resamples=300,
        seed=42,
    )
    boot2, meta2 = paired_block_bootstrap(
        y_true,
        pred_new,
        pred_base,
        block_ids,
        metric_name="epic.geom_mean",
        species_ids=species_ids,
        n_resamples=300,
        seed=42,
    )
    assert isinstance(boot1, BootstrapResult)
    assert boot1 == boot2
    assert meta1 == meta2
    assert boot1.n_clusters == n_blocks
    assert boot1.n_rows == n
    assert boot1.n_valid_resamples == 300
    assert boot1.delta is not None and boot1.delta > 0.1
    assert boot1.ci_low is not None and boot1.ci_high is not None
    assert 0.0 < boot1.ci_low < boot1.delta < boot1.ci_high
    assert boot1.p_two_sided is not None and boot1.p_two_sided < 0.05
    assert meta1["prauc_delta"] is not None and meta1["prauc_delta"] > 0.0
    assert meta1["spearman_delta"] is not None and meta1["spearman_delta"] > 0.0

    # Also verify unquantized profile.* bootstrap works deterministically
    prof_boot, prof_meta = paired_block_bootstrap(
        y_true,
        pred_new * 100.0,
        pred_base * 100.0,
        block_ids,
        metric_name="profile.geom_mean",
        n_resamples=200,
        seed=7,
    )
    assert prof_boot.delta is not None and prof_boot.delta > 0.0
    assert prof_boot.ci_low is not None and prof_boot.ci_low > 0.0
    assert prof_meta["prauc_delta"] is not None


def test_paired_block_bootstrap_active_multiscale_and_strand_with_boundary_args() -> None:
    rng = np.random.default_rng(77)
    n_blocks = 20
    wins_per_block = 2
    n_wins = n_blocks * wins_per_block
    win_len = 50
    yt = np.zeros((n_wins, 2, win_len), dtype=np.float64)
    for w in range(n_wins):
        strand = 0 if (w % 2 == 0) else 1
        yt[w, strand, 10:20] = rng.poisson(6.0, size=10) + 2.0
        yt[w, 1 - strand, 30:35] = rng.poisson(1.0, size=5)

    pred_new = np.maximum(yt + rng.normal(0.0, 0.4, size=yt.shape), 0.0)
    pred_base = rng.uniform(0.1, 2.0, size=yt.shape)

    # Test 1D flattened arrays with explicit window_slices, interval_lengths, and active_min_total
    yt_flat = yt.reshape(-1)
    pn_flat = pred_new.reshape(-1)
    pb_flat = pred_base.reshape(-1)
    win_stride = 2 * win_len
    window_slices = [(w * win_stride, (w + 1) * win_stride) for w in range(n_wins)]
    interval_lengths = [win_len] * (2 * n_wins)
    block_ids_flat = np.repeat(np.arange(n_blocks), wins_per_block * win_stride)

    boot_jsd1, _ = paired_block_bootstrap(
        yt_flat,
        pn_flat,
        pb_flat,
        block_ids_flat,
        metric_name="active.jsd",
        window_slices=window_slices,
        active_min_total=10.0,
        n_resamples=250,
        seed=11,
    )
    boot_jsd2, _ = paired_block_bootstrap(
        yt_flat,
        pn_flat,
        pb_flat,
        block_ids_flat,
        metric_name="active.jsd",
        window_slices=window_slices,
        active_min_total=10.0,
        n_resamples=250,
        seed=11,
    )
    assert boot_jsd1 == boot_jsd2
    assert boot_jsd1.delta is not None and boot_jsd1.delta < -0.1
    assert boot_jsd1.ci_high is not None and boot_jsd1.ci_high < 0.0

    # Strand metric on 3D (N, 2, L) windows with per-window block_ids
    block_ids_win = np.repeat(np.arange(n_blocks), wins_per_block)
    boot_strand, _ = paired_block_bootstrap(
        yt,
        pred_new,
        pred_base,
        block_ids_win,
        metric_name="strand.dir_r",
        active_min_total=10.0,
        n_resamples=250,
        seed=11,
    )
    assert boot_strand.delta is not None and boot_strand.delta > 0.3
    assert boot_strand.ci_low is not None and boot_strand.ci_low > 0.0

    # Multiscale metric with explicit interval_lengths
    boot_ms, _ = paired_block_bootstrap(
        yt_flat,
        pn_flat,
        pb_flat,
        block_ids_flat,
        metric_name="multiscale.10bp_pearson",
        interval_lengths=interval_lengths,
        n_resamples=250,
        seed=11,
    )
    assert boot_ms.delta is not None and boot_ms.delta > 0.3
    assert boot_ms.ci_low is not None and boot_ms.ci_low > 0.0


def test_compute_ibis_log_rank_scores_matches_4step_formula() -> None:
    submissions = {
        "team_a": {
            "sp1": [
                {"prauc": 0.60, "spearman": 0.50},
                {"prauc": 0.50, "spearman": 0.70},
            ],
            "sp2": [
                {"prauc": 0.80, "spearman": 0.80},
            ],
        },
        "team_b": {
            "sp1": [
                {"prauc": 0.60, "spearman": 0.60},
            ],
            "sp2": [
                {"prauc": 0.40, "spearman": 0.40},
            ],
        },
        "team_c": {
            "sp1": [
                {"prauc": 0.30, "spearman": 0.30},
            ],
            # Missing sp2 -> penalized as N_scored_teams + 1 = 2 + 1 = 3
        },
    }

    res = compute_ibis_log_rank_scores(submissions)
    # Manual 4-step verification:
    # sp1 submissions:
    #   a0: prauc=0.60 (r0_p=1), spearman=0.50 (r0_s=3) -> log_sum = ln(1) + ln(3) = ln(3)
    #   a1: prauc=0.50 (r0_p=2), spearman=0.70 (r0_s=1) -> log_sum = ln(2) + ln(1) = ln(2)
    #   b0: prauc=0.60 (r0_p=1), spearman=0.60 (r0_s=2) -> log_sum = ln(1) + ln(2) = ln(2)
    #   c0: prauc=0.30 (r0_p=3), spearman=0.30 (r0_s=4) -> log_sum = ln(12)
    # rank1 ascending: a1=1, b0=1, a0=2, c0=3
    # min rank1 per team in sp1: team_a=1, team_b=1, team_c=3 -> rank2: a=1, b=1, c=2
    assert res["rank2"]["sp1"] == {"team_a": 1, "team_b": 1, "team_c": 2}

    # sp2 submissions (N_scored_teams = 2):
    #   a0: prauc=0.80 (1), spearman=0.80 (1) -> rank1=1
    #   b0: prauc=0.40 (2), spearman=0.40 (2) -> rank1=2
    # rank2: a=1, b=2, missing team_c = 2 + 1 = 3
    assert res["rank2"]["sp2"] == {"team_a": 1, "team_b": 2, "team_c": 3}

    # Step 4: sum ln(rank2_s):
    #   team_a: ln(1) + ln(1) = 0.0
    #   team_b: ln(1) + ln(2) = ln(2)
    #   team_c: ln(2) + ln(3) = ln(6)
    assert res["log_rank_sum"]["team_a"] == pytest.approx(0.0, abs=1e-12)
    assert res["log_rank_sum"]["team_b"] == pytest.approx(math.log(2.0), abs=1e-12)
    assert res["log_rank_sum"]["team_c"] == pytest.approx(math.log(6.0), abs=1e-12)
    assert res["rank3"] == {"team_a": 1, "team_b": 2, "team_c": 3}


def test_paired_block_bootstrap_macro_by_species_unequal_lengths() -> None:
    rng = np.random.default_rng(303)
    # sp_a: 6 windows of 2x40 (480 pos); sp_b: 18 windows of 2x40 (1440 pos)
    n_a, n_b, win_len = 6, 18, 40
    n_win = n_a + n_b
    yt = np.zeros((n_win, 2, win_len), dtype=np.float64)
    for w in range(n_win):
        yt[w, 0, 5:15] = rng.poisson(5.0, size=10) + 1.0
        yt[w, 1, 20:28] = rng.poisson(3.0, size=8) + 1.0

    pred_new = np.clip(0.05 * yt + 0.02, 0.0, 1.0)
    pred_base = np.clip(0.01 * yt + 0.05, 0.0, 1.0)
    # Give sp_a an extra clean boost so macro average != pooled average
    pred_new[:n_a] = np.clip(0.08 * yt[:n_a] + 0.01, 0.0, 1.0)

    win_blk = np.array([f"b_{w}" for w in range(n_win)], dtype=object)
    win_sp = np.array(["sp_a"] * n_a + ["sp_b"] * n_b, dtype=object)

    e_a = compute_epic_scores(yt[:n_a].ravel(), pred_new[:n_a].ravel())
    e_b = compute_epic_scores(yt[n_a:].ravel(), pred_new[n_a:].ravel())
    expected_macro_geom = 0.5 * (e_a["geom_mean"] + e_b["geom_mean"])

    boot_macro, _ = paired_block_bootstrap(
        yt,
        pred_new,
        pred_base,
        win_blk,
        metric_name="epic.macro_geom_mean",
        species_ids=win_sp,
        n_resamples=60,
        seed=17,
    )
    assert boot_macro.point_new == pytest.approx(expected_macro_geom, abs=1e-12)
    assert boot_macro.n_valid_resamples == 60

    ms_a = multiscale_log1p_pearson(
        yt[:n_a].ravel(), pred_new[:n_a].ravel(), [win_len] * (2 * n_a), bin_sizes=(10,)
    )["multiscale.10bp_pearson"]
    ms_b = multiscale_log1p_pearson(
        yt[n_a:].ravel(), pred_new[n_a:].ravel(), [win_len] * (2 * n_b), bin_sizes=(10,)
    )["multiscale.10bp_pearson"]
    assert ms_a is not None and ms_b is not None
    boot_ms, _ = paired_block_bootstrap(
        yt,
        pred_new,
        pred_base,
        win_blk,
        metric_name="multiscale.10bp_pearson",
        species_ids=win_sp,
        n_resamples=40,
        seed=17,
        macro_by_species=True,
    )
    assert boot_ms.point_new == pytest.approx(0.5 * (ms_a + ms_b), abs=1e-12)

    act_a = active_window_metrics(yt[:n_a], pred_new[:n_a], min_total=5.0)["active.jsd"]
    act_b = active_window_metrics(yt[n_a:], pred_new[n_a:], min_total=5.0)["active.jsd"]
    assert act_a is not None and act_b is not None
    boot_act, _ = paired_block_bootstrap(
        yt,
        pred_new,
        pred_base,
        win_blk,
        metric_name="active.jsd",
        species_ids=win_sp,
        active_min_total=5.0,
        n_resamples=40,
        seed=17,
        macro_by_species=True,
    )
    assert boot_act.point_new == pytest.approx(0.5 * (act_a + act_b), abs=1e-12)


def test_paired_block_bootstrap_macro_by_species_asymmetric_none_species() -> None:
    """Regression: asymmetric None species (e.g. constant baseline in spA) uses paired species."""
    rng = np.random.default_rng(404)
    n_a, n_b, win_len = 8, 8, 40
    n_win = n_a + n_b
    yt = np.zeros((n_win, 2, win_len), dtype=np.float64)
    for w in range(n_win):
        yt[w, 0, 5:15] = rng.poisson(6.0, size=10) + 1.0
        yt[w, 1, 20:28] = rng.poisson(4.0, size=8) + 1.0

    pred_new = np.maximum(yt * 0.9 + rng.normal(0.0, 0.2, size=yt.shape), 0.0)
    pred_base = np.maximum(yt * 0.4 + rng.normal(0.0, 0.5, size=yt.shape), 0.0)
    # Make baseline strictly constant in spA -> Pearson/multiscale/active log_count are None in spA
    pred_base[:n_a] = 1.0

    win_blk = np.array([f"b_{w}" for w in range(n_win)], dtype=object)
    win_sp = np.array(["spA"] * n_a + ["spB"] * n_b, dtype=object)

    for metric_name, extra_kwargs in (
        ("profile.pearson", {}),
        ("multiscale.10bp_pearson", {"interval_lengths": [win_len] * (2 * n_win)}),
        ("active.log_count_pearson", {"active_min_total": 5.0}),
    ):
        boot, _ = paired_block_bootstrap(
            yt,
            pred_new,
            pred_base,
            win_blk,
            metric_name=metric_name,
            species_ids=win_sp,
            n_resamples=80,
            seed=29,
            macro_by_species=True,
            **extra_kwargs,
        )
        assert boot.point_new is not None
        assert boot.point_base is not None
        assert boot.delta is not None
        assert boot.delta == pytest.approx(boot.point_new - boot.point_base, abs=1e-12)
        assert boot.ci_low is not None and boot.ci_high is not None and boot.boot_mean is not None
        assert boot.ci_low <= boot.delta <= boot.ci_high
        assert abs(boot.boot_mean - boot.delta) < 0.25


def test_paired_block_bootstrap_epic_streaming_peak_memory_and_exact_parity() -> None:
    """EPIC 5-species paired bootstrap must stream in bounded memory with exact score parity."""
    rng = np.random.default_rng(2026)
    n_species = 5
    blocks_per_sp = 20
    pos_per_block = 20_000
    n_total = n_species * blocks_per_sp * pos_per_block  # 2,000,000 positions

    block_ids = np.repeat(
        np.arange(n_species * blocks_per_sp, dtype=np.int32),
        pos_per_block,
    )
    species_ids = np.repeat(
        np.arange(n_species, dtype=np.int32),
        blocks_per_sp * pos_per_block,
    )
    yt = np.zeros(n_total, dtype=np.float32)
    pos_idx = rng.choice(n_total, size=6_000, replace=False)
    yt[pos_idx] = rng.poisson(4.0, size=6_000).astype(np.float32) + 1.0

    # Realistic sparse [0, 1] calibrated predictions (mostly low background + higher signal on pos)
    pred_base = np.clip(rng.beta(1.0, 40.0, size=n_total), 0.0, 1.0).astype(np.float32)
    pred_new = np.clip(rng.beta(1.0, 45.0, size=n_total), 0.0, 1.0).astype(np.float32)
    pred_base[pos_idx] = np.clip(0.05 + 0.04 * yt[pos_idx], 0.0, 1.0).astype(np.float32)
    pred_new[pos_idx] = np.clip(0.10 + 0.08 * yt[pos_idx], 0.0, 1.0).astype(np.float32)

    # Independent per-species ground-truth EPIC scores via compute_epic_scores
    expected_new: list[float] = []
    expected_base: list[float] = []
    expected_pr_deltas: list[float] = []
    expected_sp_deltas: list[float] = []
    stride = blocks_per_sp * pos_per_block
    for s in range(n_species):
        sl = slice(s * stride, (s + 1) * stride)
        en = compute_epic_scores(yt[sl], pred_new[sl], score_scale=100_000, noise_threshold=0.0)
        eb = compute_epic_scores(yt[sl], pred_base[sl], score_scale=100_000, noise_threshold=0.0)
        expected_new.append(float(en["geom_mean"]))
        expected_base.append(float(eb["geom_mean"]))
        expected_pr_deltas.append(float(en["prauc"] - eb["prauc"]))
        expected_sp_deltas.append(float(en["spearman"] - eb["spearman"]))

    gc.collect()
    tracemalloc.start()
    try:
        boot, extra = paired_block_bootstrap(
            yt,
            pred_new,
            pred_base,
            block_ids,
            metric_name="epic.macro_geom_mean",
            score_scale=100_000,
            noise_threshold=0.0,
            species_ids=species_ids,
            n_resamples=30,
            seed=17,
            macro_by_species=True,
        )
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    # Exact parity with independent per-species EPIC evaluation
    assert boot.n_clusters == n_species * blocks_per_sp
    assert boot.n_rows == n_total
    assert boot.point_new == pytest.approx(float(np.mean(expected_new)), abs=1e-12)
    assert boot.point_base == pytest.approx(float(np.mean(expected_base)), abs=1e-12)
    assert boot.delta == pytest.approx(
        float(np.mean(expected_new) - np.mean(expected_base)), abs=1e-12
    )
    assert extra["prauc_delta"] == pytest.approx(float(np.mean(expected_pr_deltas)), abs=1e-12)
    assert extra["spearman_delta"] == pytest.approx(float(np.mean(expected_sp_deltas)), abs=1e-12)
    assert boot.delta is not None and boot.delta > 0.0
    assert boot.ci_low is not None and boot.ci_high is not None
    assert boot.ci_low <= boot.delta <= boot.ci_high

    # Bounded streaming memory: must NOT materialize full-N object arrays or float64/int64 copies.
    # For N=2,000,000 positions, old code peaked at >300 MiB; streaming must stay well under 90 MiB.
    assert peak_bytes < 90 * 1024 * 1024, (
        f"paired_block_bootstrap peak memory {peak_bytes / (1024 * 1024):.1f} MiB exceeds 90 MiB"
    )


def test_paired_block_bootstrap_epic_handles_non_dense_blocks_denoise_and_validation() -> None:
    """Streaming EPIC bootstrap preserves non-dense blocks, noise_threshold, and bounds checks."""
    rng = np.random.default_rng(99)
    n = 4_000
    # Non-contiguous / negative integer block IDs and arbitrary species ordering
    block_ids = np.repeat(np.array([500, -10, 42, 9999999, 7, 13, 100, 200], dtype=np.int64), 500)
    species_ids = np.repeat(np.array(["sp_b", "sp_a"], dtype=object), 2_000)
    yt = np.zeros(n, dtype=np.float32)
    yt[::40] = 1.0  # singletons excluded when noise_threshold=1.0
    yt[::50] = 5.0
    yt[::120] = 12.0
    pn = np.clip(0.02 + 0.05 * yt + rng.uniform(0.0, 0.05, size=n), 0.0, 1.0).astype(np.float32)
    pb = np.clip(0.02 + 0.02 * yt + rng.uniform(0.0, 0.05, size=n), 0.0, 1.0).astype(np.float32)

    boot, extra = paired_block_bootstrap(
        yt,
        pn,
        pb,
        block_ids,
        metric_name="epic.macro_geom_mean",
        score_scale=100_000,
        noise_threshold=1.0,
        species_ids=species_ids,
        n_resamples=40,
        seed=5,
        macro_by_species=True,
    )
    en_a = compute_epic_scores(yt[2000:], pn[2000:], score_scale=100_000, noise_threshold=1.0)
    en_b = compute_epic_scores(yt[:2000], pn[:2000], score_scale=100_000, noise_threshold=1.0)
    eb_a = compute_epic_scores(yt[2000:], pb[2000:], score_scale=100_000, noise_threshold=1.0)
    eb_b = compute_epic_scores(yt[:2000], pb[:2000], score_scale=100_000, noise_threshold=1.0)
    assert boot.n_clusters == 8
    assert boot.point_new == pytest.approx(0.5 * (en_a["geom_mean"] + en_b["geom_mean"]), abs=1e-12)
    assert boot.point_base == pytest.approx(
        0.5 * (eb_a["geom_mean"] + eb_b["geom_mean"]), abs=1e-12
    )
    assert extra["prauc_delta"] == pytest.approx(
        0.5 * ((en_a["prauc"] - eb_a["prauc"]) + (en_b["prauc"] - eb_b["prauc"])), abs=1e-12
    )

    bad_pred = pn.copy()
    bad_pred[10] = 1.5
    with pytest.raises(ValueError, match=r"outside \[0\.0, 1\.0\]"):
        paired_block_bootstrap(
            yt,
            bad_pred,
            pb,
            block_ids,
            metric_name="epic.macro_geom_mean",
            species_ids=species_ids,
            n_resamples=10,
            seed=5,
            macro_by_species=True,
        )
