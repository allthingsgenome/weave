"""Unit tests for `seq2initiation` dual-mode metrics, diagnostics, trivial floor, and OOD."""

from __future__ import annotations

import gzip
from pathlib import Path

import numpy as np
import pytest
import yaml

from weave.paths import SymlinkViolationError
from weave.tasks.base import DatasetBundle, EvalReport
from weave.tasks.seq2initiation.data import (
    prepare_seq2initiation_dataset,
    prepare_seq2initiation_ood_suite,
    validate_and_unpermute_seq2initiation_predictions,
)
from weave.tasks.seq2initiation.fasta import reverse_complement_preserve_case


def _write_gz_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        handle.write(text)


def test_epic_mode_enforces_unit_interval_and_val_mask1_isolation(tmp_path: Path) -> None:
    """Verify [0, 1] enforcement, mask1-only scoring invariance, collapse flag, and floor."""
    from weave.tasks.seq2initiation.metrics import (
        METRIC_DIRECTIONS,
        compute_seq2initiation_trivial_floor,
        evaluate_seq2initiation,
    )

    assert METRIC_DIRECTIONS["epic.geom_mean"] is True
    assert METRIC_DIRECTIONS["profile.geom_mean"] is True
    assert METRIC_DIRECTIONS["active.jsd"] is False
    assert METRIC_DIRECTIONS["active.poisson_nll"] is False
    assert METRIC_DIRECTIONS["rc_equivariance.mae"] is False
    assert METRIC_DIRECTIONS["rc_equivariance.pearson_r"] is True

    rng = np.random.default_rng(11)
    n_train, n_val, seq_len = 4, 6, 40
    train_seqs = np.asarray(["ACGT" * 10 for _ in range(n_train)])
    val_seqs = np.asarray(["TGCA" * 10 for _ in range(n_val)])
    train_targets = rng.uniform(0.0, 0.2, size=(n_train, 2, seq_len)).astype(np.float32)

    val_targets = np.zeros((n_val, 2, seq_len), dtype=np.float32)
    # 120 positive positions in mask1 so >= 100 positives check triggers quantization_collapse
    mask1 = np.zeros((n_val, 2, seq_len), dtype=bool)
    mask1[:, :, :20] = True
    for r in range(n_val):
        for s in range(2):
            val_targets[r, s, :15] = np.linspace(0.05, 0.95, 15, dtype=np.float32)
            # Non-mask1 region has adversarial noise
            val_targets[r, s, 20:] = 0.77

    train_npz = tmp_path / "train.npz"
    val_npz = tmp_path / "val.npz"
    val_mut_npz = tmp_path / "val_mut.npz"
    np.savez(train_npz, sequences=train_seqs, targets=train_targets)
    np.savez(val_npz, sequences=val_seqs, targets=val_targets, mask1=mask1)

    mut_targets = val_targets.copy()
    mut_targets[~mask1] = 0.01  # Mutate strictly where ~mask1
    np.savez(val_mut_npz, sequences=val_seqs, targets=mut_targets, mask1=mask1)

    prep1 = prepare_seq2initiation_dataset(
        DatasetBundle(train_path=train_npz, val_path=val_npz, task_config={"preset": "epic"}),
        public_dir=tmp_path / "pub1",
        sealed_dir=tmp_path / "seal1",
        seed=42,
    )
    prep2 = prepare_seq2initiation_dataset(
        DatasetBundle(train_path=train_npz, val_path=val_mut_npz, task_config={"preset": "epic"}),
        public_dir=tmp_path / "pub2",
        sealed_dir=tmp_path / "seal2",
        seed=42,
    )

    # (a) Out-of-[0, 1] predictions fail closed with primary_score=None
    oob_preds = np.clip(val_targets + 0.1, 0.0, 1.0)
    oob_preds[0, 0, 0] = 1.05
    oob_path = tmp_path / "oob.npz"
    np.savez(oob_path, row_id=np.asarray([f"val_{i}" for i in range(n_val)]), preds=oob_preds)
    oob_rep = evaluate_seq2initiation(
        prep1, oob_path, primary_metric="epic.geom_mean", task_config={"preset": "epic"}
    )
    assert isinstance(oob_rep, EvalReport)
    assert oob_rep.primary_score is None
    assert "out_of_unit_interval" in oob_rep.audit_flags

    # Negative predictions in EPIC mode also fail closed
    neg_preds = val_targets.copy()
    neg_preds[0, 0, 1] = -0.01
    neg_path = tmp_path / "neg.npz"
    np.savez(neg_path, row_id=np.asarray([f"val_{i}" for i in range(n_val)]), preds=neg_preds)
    neg_rep = evaluate_seq2initiation(
        prep1, neg_path, primary_metric="epic.geom_mean", task_config={"preset": "epic"}
    )
    assert neg_rep.primary_score is None
    assert "out_of_unit_interval" in neg_rep.audit_flags

    # (b) Mask1 isolation: mutating ~mask1 labels produces bit-identical primary & secondary
    good_preds = np.clip(val_targets * 0.9 + 0.02, 0.0, 1.0).astype(np.float32)
    good_path = tmp_path / "good.npz"
    np.savez(good_path, row_id=np.asarray([f"val_{i}" for i in range(n_val)]), preds=good_preds)

    rep1 = evaluate_seq2initiation(
        prep1, good_path, primary_metric="epic.geom_mean", task_config={"preset": "epic"}
    )
    rep2 = evaluate_seq2initiation(
        prep2, good_path, primary_metric="epic.geom_mean", task_config={"preset": "epic"}
    )
    assert rep1.primary_score is not None
    assert rep1.primary_score == rep2.primary_score
    assert rep1.secondary_metrics == rep2.secondary_metrics

    # Scoring with val_mask="all" must differ because ~mask1 labels differ
    rep_all_1 = evaluate_seq2initiation(
        prep1, good_path, primary_metric="epic.geom_mean", task_config={"val_mask": "all"}
    )
    rep_all_2 = evaluate_seq2initiation(
        prep2, good_path, primary_metric="epic.geom_mean", task_config={"val_mask": "all"}
    )
    assert rep_all_1.primary_score != rep_all_2.primary_score

    # (c) Quantization collapse: positives compressed into 3 distinct levels (< 10)
    collapsed = np.zeros_like(val_targets)
    collapsed[val_targets > 0.5] = 0.8
    collapsed[(val_targets > 0.2) & (val_targets <= 0.5)] = 0.4
    collapsed[(val_targets > 0.0) & (val_targets <= 0.2)] = 0.1
    col_path = tmp_path / "collapsed.npz"
    np.savez(col_path, row_id=np.asarray([f"val_{i}" for i in range(n_val)]), preds=collapsed)
    col_rep = evaluate_seq2initiation(
        prep1, col_path, primary_metric="epic.geom_mean", task_config={"preset": "epic"}
    )
    assert "quantization_collapse" in col_rep.audit_flags
    q_gap = col_rep.secondary_metrics["diagnostics"]["q_gap"]
    assert q_gap["positive_unique_levels"] <= 3

    # Trivial floor respects mask1 and preset="epic"
    floor = compute_seq2initiation_trivial_floor(
        prep1, primary_metric="epic.prauc", task_config={"preset": "epic"}
    )
    assert floor["primary_metric"] == "epic.prauc"
    assert 0.0 < float(floor["primary_score"]) < 1.0


def test_general_mode_allows_unbounded_counts_and_computes_multiscale_active_strand(
    tmp_path: Path,
) -> None:
    """Verify multi-track (N,T,2,L) continuous counts >100, diagnostics, bootstrap, and SBS."""
    from weave.tasks.seq2initiation.metrics import (
        compute_seq2initiation_trivial_floor,
        evaluate_seq2initiation,
    )

    rng = np.random.default_rng(21)
    n_train, n_val, n_tracks, seq_len = 5, 8, 2, 120
    # Include lowercase soft-masked bases and N bases in val sequences
    train_seqs = np.asarray(["ACGT" * 30 for _ in range(n_train)])
    val_seqs = np.asarray(
        [("acgt" * 10) + ("NNNN" * 5) + ("ACGT" * 15) for _ in range(n_val)]
    )
    train_targets = rng.uniform(0.0, 50.0, size=(n_train, n_tracks, 2, seq_len)).astype(np.float32)

    val_targets = np.zeros((n_val, n_tracks, 2, seq_len), dtype=np.float32)
    for r in range(n_val):
        for t in range(n_tracks):
            val_targets[r, t, 0, 60:90] = np.linspace(5.0, 220.0, 30, dtype=np.float32) * (t + 1)
            val_targets[r, t, 1, 80:110] = np.linspace(2.0, 80.0, 30, dtype=np.float32)

    train_npz = tmp_path / "train_mt.npz"
    val_npz = tmp_path / "val_mt.npz"
    np.savez(
        train_npz,
        sequences=train_seqs,
        targets=train_targets,
        track_names=np.asarray(["procap", "cage"]),
    )
    np.savez(
        val_npz,
        sequences=val_seqs,
        targets=val_targets,
        track_names=np.asarray(["procap", "cage"]),
        contigs=np.asarray([f"chr{i}" for i in range(n_val)]),
        starts=np.arange(n_val, dtype=np.int64) * 100_000,
    )

    prepared = prepare_seq2initiation_dataset(
        DatasetBundle(train_path=train_npz, val_path=val_npz),
        public_dir=tmp_path / "pub_mt",
        sealed_dir=tmp_path / "seal_mt",
        seed=42,
    )

    pred_good = np.clip(val_targets * 1.1 + 1.0, 0.0, None).astype(np.float32)
    # Put non-zero pred in softmask & N positions to test diagnostics
    pred_good[:, :, :, :20] = 0.5  # softmask
    pred_good[:, :, :, 40:44] = 0.25  # N-bases
    pred_base = (val_targets * 0.3 + 5.0).astype(np.float32)

    row_ids = np.asarray([f"val_{i}" for i in range(n_val)])
    good_path = tmp_path / "pred_good.npz"
    base_path = tmp_path / "pred_base.npz"
    np.savez(good_path, row_id=row_ids, preds=pred_good)
    np.savez(base_path, row_id=row_ids, preds=pred_base)

    floor = compute_seq2initiation_trivial_floor(prepared, primary_metric="profile.geom_mean")
    trivial_score = float(floor["primary_score"])

    rep = evaluate_seq2initiation(
        prepared,
        good_path,
        primary_metric="profile.geom_mean",
        baseline_predictions_path=base_path,
        trivial_score=trivial_score,
        reference_score=1.0,
        n_resamples=50,
        seed=42,
    )
    assert "out_of_unit_interval" not in rep.audit_flags
    assert rep.primary_score is not None and rep.primary_score > 0.8
    assert rep.sbs_score is not None and rep.sbs_score > 0.8
    assert rep.bootstrap_ci is not None
    assert rep.bootstrap_ci["n_clusters"] == n_val

    sec = rep.secondary_metrics
    assert "per_track" in sec
    assert set(sec["per_track"].keys()) == {"procap", "cage"}
    assert sec["active"]["active.jsd"] is not None
    assert sec["multiscale"]["multiscale.10bp_pearson"] is not None
    assert sec["multiscale"]["multiscale.100bp_pearson"] is not None
    assert sec["strand"]["strand.dominant_acc"] == pytest.approx(1.0)

    diag = sec["diagnostics"]
    assert diag["n_base_fraction"] == pytest.approx(20.0 / 120.0)
    assert diag["n_base_mean_pred"] is not None and diag["n_base_mean_pred"] > 0.0
    assert diag["n_base_nonzero_pred_rate"] is not None
    assert diag["softmask_fraction"] == pytest.approx(40.0 / 120.0)
    assert diag["softmask_pred_ratio"] is not None
    assert diag["singleton_prauc_t1"] is not None
    assert diag["singleton_spearman_t1"] is not None

    # Active JSD primary metric + negative prediction flag
    neg_pred = pred_good.copy()
    neg_pred[0, 0, 0, 0] = -2.0
    neg_path = tmp_path / "neg_general.npz"
    np.savez(neg_path, row_id=row_ids, preds=neg_pred)
    rep_jsd = evaluate_seq2initiation(
        prepared, neg_path, primary_metric="active.jsd", n_resamples=0
    )
    assert "negative_predictions" in rep_jsd.audit_flags
    assert rep_jsd.higher_is_better is False
    assert rep_jsd.primary_score is not None


def test_rc_equivariance_exact_on_equivariant_and_degraded_on_invariant_or_unreversed_minus(
    tmp_path: Path,
) -> None:
    """Verify exact RC equivariance (pearson_r=1.0) vs scalar-invariant / unreversed-minus."""
    from weave.tasks.seq2initiation.metrics import evaluate_seq2initiation

    n_train, n_val, seq_len = 2, 4, 24
    train_seqs = np.asarray(["ACGT" * 6 for _ in range(n_train)])
    val_seqs = np.asarray(["AACCGGTT" * 3, "TTGGCCAA" * 3, "ACGTACGT" * 3, "GGGGAAAA" * 3])
    train_t = np.zeros((n_train, 2, seq_len), dtype=np.float32)
    val_t = np.zeros((n_val, 2, seq_len), dtype=np.float32)
    for i in range(n_val):
        val_t[i, 0, :8] = np.linspace(0.1, 0.9, 8, dtype=np.float32)
        val_t[i, 1, :8] = np.linspace(0.2, 0.7, 8, dtype=np.float32)

    tr_npz = tmp_path / "tr.npz"
    va_npz = tmp_path / "va.npz"
    np.savez(tr_npz, sequences=train_seqs, targets=train_t)
    np.savez(va_npz, sequences=val_seqs, targets=val_t)

    prepared = prepare_seq2initiation_dataset(
        DatasetBundle(train_path=tr_npz, val_path=va_npz),
        public_dir=tmp_path / "pub",
        sealed_dir=tmp_path / "seal",
        seed=42,
    )

    row_ids = np.asarray([f"val_{i}" for i in range(n_val)])
    fwd_path = tmp_path / "fwd.npz"
    rc_exact_path = tmp_path / "rc_exact.npz"
    rc_inv_path = tmp_path / "rc_inv.npz"
    unrev_minus_path = tmp_path / "unrev_minus.npz"

    np.savez(fwd_path, row_id=row_ids, preds=val_t)
    # Exact RC equivariant: swap strands and reverse sequence axis
    np.savez(rc_exact_path, row_id=row_ids, preds=val_t[:, ::-1, ::-1])
    # Scalar-invariant (wrong!): identical output on RC without flipping strands/positions
    np.savez(rc_inv_path, row_id=row_ids, preds=val_t)
    # Unreversed minus-strand bug
    unrev = val_t.copy()
    unrev[:, 1, :] = val_t[:, 1, ::-1]
    np.savez(unrev_minus_path, row_id=row_ids, preds=unrev)

    rep_exact = evaluate_seq2initiation(prepared, fwd_path, rc_predictions_path=rc_exact_path)
    rc_eq = rep_exact.secondary_metrics["rc_equivariance"]
    assert rc_eq["pearson_r"] == pytest.approx(1.0)
    assert rc_eq["spearman_r"] == pytest.approx(1.0)
    assert rc_eq["mae"] == pytest.approx(0.0)
    assert rc_eq["max_abs_diff"] == pytest.approx(0.0)

    rep_inv = evaluate_seq2initiation(prepared, fwd_path, rc_predictions_path=rc_inv_path)
    assert rep_inv.secondary_metrics["rc_equivariance"]["pearson_r"] < 0.5

    rep_unrev = evaluate_seq2initiation(
        prepared, unrev_minus_path, rc_predictions_path=rc_exact_path
    )
    assert rep_unrev.secondary_metrics["rc_equivariance"]["pearson_r"] < 0.8
    assert rep_unrev.primary_score is not None and rep_unrev.primary_score < 0.8

    # Also test native RC probe mapping via rc_probe_map.npz
    nat_dir = tmp_path / "nat_rc"
    nat_dir.mkdir()
    (nat_dir / "fa.fa").write_text(
        ">c_tr\nACGTACGTAC\n>c_val\nAACCGGTTAACCGGTT\n", encoding="utf-8"
    )
    _write_gz_text(nat_dir / "tr.bed.gz", "c_tr\t0\t5\t.\t0\t+\nc_tr\t0\t5\t.\t0\t-\n")
    _write_gz_text(nat_dir / "val.bed.gz", "c_val\t0\t16\t.\t0\t+\nc_val\t0\t16\t.\t0\t-\n")
    _write_gz_text(nat_dir / "tr.txt.gz", "".join("0.1\n" for _ in range(10)))
    nat_val_vals = np.linspace(0.0, 0.9, 32, dtype=np.float32)
    _write_gz_text(nat_dir / "val.txt.gz", "".join(f"{float(v):.5f}\n" for v in nat_val_vals))
    tr_y = nat_dir / "tr.init.yaml"
    val_y = nat_dir / "val.init.yaml"
    for yp, bed, trk in ((tr_y, "tr.bed.gz", "tr.txt.gz"), (val_y, "val.bed.gz", "val.txt.gz")):
        yp.write_text(
            yaml.safe_dump(
                {
                    "species": "sp1",
                    "genome_fasta": "fa.fa",
                    "template_bed": bed,
                    "csrna_track": trk,
                }
            ),
            encoding="utf-8",
        )
    nat_prep = prepare_seq2initiation_dataset(
        DatasetBundle(train_path=tr_y, val_path=val_y),
        public_dir=tmp_path / "nat_pub",
        sealed_dir=tmp_path / "nat_seal",
        seed=42,
    )
    nat_fwd = tmp_path / "nat_fwd.npz"
    nat_rc = tmp_path / "nat_rc.npz"
    np.savez(nat_fwd, preds=nat_val_vals)
    # In full RC of c_val[0:16] (+ then -): RC(+) comes from orig(-)[::-1], RC(-) from orig(+)[::-1]
    rc_expected = np.concatenate([nat_val_vals[16:32][::-1], nat_val_vals[0:16][::-1]])
    np.savez(nat_rc, preds=rc_expected)
    nat_rep = evaluate_seq2initiation(nat_prep, nat_fwd, rc_predictions_path=nat_rc)
    assert nat_rep.secondary_metrics["rc_equivariance"]["pearson_r"] == pytest.approx(1.0)


def test_ood_epic_masked_split_cross_species_and_variant_effect(tmp_path: Path) -> None:
    """Test all 4 OOD suites plus raw .npy, pickle rejection, and windowed row_id alignment."""
    from weave.tasks.seq2initiation.ood import evaluate_seq2initiation_ood

    # Build a native multi-suite lab (EPIC archive for train/val/epic_masked_split)
    arch = tmp_path / "epic_arch"
    _write_gz_text(
        arch / "genome" / "genome.fa.gz",
        ">chr_tr\nACGTACGTACGTACGTACGT\n>chr_va\nTGCATGCATGCATGCATGCA\n",
    )
    _write_gz_text(
        arch / "for_participants" / "template.train.bed.gz",
        "chr_tr\t0\t10\t.\t0\t+\nchr_tr\t0\t10\t.\t0\t-\n",
    )
    _write_gz_text(
        arch / "for_participants" / "csRNA-train.txt.gz",
        "".join("0.1\n" for _ in range(20)),
    )
    _write_gz_text(
        arch / "for_participants" / "template.test.bed.gz",
        "chr_va\t0\t10\t.\t0\t+\nchr_va\t0\t10\t.\t0\t-\n",
    )
    val_vals = np.array(
        [0.0 if i % 4 == 0 else (0.1 + 0.04 * i) for i in range(20)], dtype=np.float32
    )
    _write_gz_text(
        arch / "ground_truth" / "csRNA-test.txt.gz",
        "".join(f"{float(v):.5f}\n" for v in val_vals),
    )
    mask1 = np.array([1 if i < 10 else 0 for i in range(20)], dtype=int)
    _write_gz_text(
        arch / "scoring" / "mask1-test.txt.gz",
        "".join(f"{m}\n" for m in mask1),
    )

    # 1. heldout_test (native manifest)
    held_dir = tmp_path / "held"
    held_dir.mkdir()
    (held_dir / "held.fa").write_text(">h1\nACGTACGTACGT\n", encoding="utf-8")
    _write_gz_text(held_dir / "held.bed.gz", "h1\t0\t6\t.\t0\t+\nh1\t0\t6\t.\t0\t-\n")
    held_vals = np.linspace(0.0, 0.8, 12, dtype=np.float32)
    _write_gz_text(held_dir / "held.txt.gz", "".join(f"{float(v):.5f}\n" for v in held_vals))
    held_yaml = held_dir / "held.init.yaml"
    held_yaml.write_text(
        yaml.safe_dump(
            {
                "species": "nematostella",
                "genome_fasta": "held.fa",
                "template_bed": "held.bed.gz",
                "csrna_track": "held.txt.gz",
            }
        ),
        encoding="utf-8",
    )

    # 2. cross_species (native manifest)
    cs_dir = tmp_path / "cross_sp"
    cs_dir.mkdir()
    (cs_dir / "cs.fa").write_text(">cs1\nGGGGCCCCAAAATTTT\n", encoding="utf-8")
    _write_gz_text(cs_dir / "cs.bed.gz", "cs1\t0\t8\t.\t0\t+\ncs1\t0\t8\t.\t0\t-\n")
    cs_vals = np.linspace(0.0, 0.75, 16, dtype=np.float32)
    _write_gz_text(cs_dir / "cs.txt.gz", "".join(f"{float(v):.5f}\n" for v in cs_vals))
    cs_yaml = cs_dir / "cs.init.yaml"
    cs_yaml.write_text(
        yaml.safe_dump(
            {
                "species": "plodia",
                "genome_fasta": "cs.fa",
                "template_bed": "cs.bed.gz",
                "csrna_track": "cs.txt.gz",
            }
        ),
        encoding="utf-8",
    )

    # 3. variant_effect (promoter ISM: 1 wt + 5 mut rows, bridged onto native lab)
    ve_npz = tmp_path / "variant_effect.npz"
    n_ve, ve_len = 6, 16
    ve_seqs = np.asarray(
        [
            "ACGTACGTACGTACGT",
            "TCGTACGTACGTACGT",
            "AGGTACGTACGTACGT",
            "ACCTACGTACGTACGT",
            "ACGAACGTACGTACGT",
            "ACGTTCGTACGTACGT",
        ]
    )
    ve_targets = np.zeros((n_ve, 2, ve_len), dtype=np.float32)
    # wt baseline
    ve_targets[0, 0, :8] = np.array([1.0, 2.0, 4.0, 3.0, 1.0, 0.5, 0.2, 0.1], dtype=np.float32)
    ve_targets[0, 1, 8:] = np.array([0.2, 0.5, 1.0, 2.0, 1.5, 1.0, 0.4, 0.2], dtype=np.float32)
    # 5 mut rows with varying positive/negative count & shape shifts
    multipliers = [2.5, 0.2, 1.8, 0.4, 3.2]
    for m_idx, mult in enumerate(multipliers, start=1):
        ve_targets[m_idx, 0, :8] = ve_targets[0, 0, :8] * mult
        ve_targets[m_idx, 1, 8:] = ve_targets[0, 1, 8:] * (1.0 / mult if m_idx % 2 == 0 else mult)
        if m_idx in (1, 5):
            # Shift peak position for higher JSD
            ve_targets[m_idx, 0, :8] = np.roll(ve_targets[m_idx, 0, :8], 3)

    np.savez(
        ve_npz,
        sequences=ve_seqs,
        targets=ve_targets,
        variant_id=np.asarray(["prom_1"] * n_ve),
        allele_role=np.asarray(["wt", "mut", "mut", "mut", "mut", "mut"]),
    )

    prepared = prepare_seq2initiation_dataset(
        DatasetBundle(
            train_path=arch,
            val_path=arch,
            test_path=held_yaml,
            ood_paths={"cross_species": cs_yaml, "variant_effect": ve_npz},
            task_config={"preset": "epic"},
        ),
        public_dir=tmp_path / "pub",
        sealed_dir=tmp_path / "seal",
        seed=42,
    )

    # Native predictions for heldout_test (raw .npy bytes!), epic_masked_split (.npz),
    # cross_species (.npz), and variant_effect (native 1D flattened + then - packed)
    held_pred_npy = tmp_path / "held_preds.npz"
    with held_pred_npy.open("wb") as handle:
        np.save(handle, np.clip(held_vals * 0.95 + 0.01, 0.0, 1.0).astype(np.float32))

    masked_pred_npz = tmp_path / "masked_preds.npz"
    np.savez(masked_pred_npz, preds=np.clip(val_vals * 0.9 + 0.02, 0.0, 1.0).astype(np.float32))

    cs_pred_npz = tmp_path / "cs_preds.npz"
    np.savez(cs_pred_npz, preds=np.clip(cs_vals * 0.9 + 0.03, 0.0, 1.0).astype(np.float32))

    # Bridged native 1D predictions for variant_effect: all + windows then all - windows
    ve_pred_win = ve_targets.copy()
    ve_pred_win[1:] = ve_targets[1:] * 0.85 + 0.05
    ve_native_1d = np.concatenate(
        [ve_pred_win[:, 0, :].reshape(-1), ve_pred_win[:, 1, :].reshape(-1)]
    ).astype(np.float32)
    ve_pred_npz = tmp_path / "ve_preds.npz"
    np.savez(ve_pred_npz, preds=ve_native_1d)

    ood_res = evaluate_seq2initiation_ood(
        prepared,
        {
            "heldout_test": held_pred_npy,
            "epic_masked_split": masked_pred_npz,
            "cross_species": cs_pred_npz,
            "variant_effect": ve_pred_npz,
        },
        task_config={"preset": "epic"},
    )

    assert ood_res["heldout_test"]["primary_score"] is not None
    assert ood_res["cross_species"]["primary_score"] is not None

    ems = ood_res["epic_masked_split"]
    assert set(["mask", "inverted_mask", "total"]).issubset(ems.keys())
    assert ems["mask"]["geom_mean"] > 0.5
    assert ems["inverted_mask"]["geom_mean"] > 0.5
    assert ems["total"]["geom_mean"] > 0.5

    ve = ood_res["variant_effect"]
    assert ve["n_pairs"] == 5
    assert ve["delta_log_count"]["pearson_r"] > 0.9
    assert ve["delta_log_count"]["spearman_r"] > 0.8
    assert ve["delta_log_count"]["sign_accuracy"] == pytest.approx(1.0)
    assert ve["delta_log_count_plus"]["pearson_r"] > 0.9
    assert ve["delta_log_count_minus"]["pearson_r"] > 0.8
    assert ve["delta_log_count"]["per_group_mean_pearson_r"] > 0.9
    assert ve["profile_shift"]["jsd_pearson_r"] > 0.9
    assert ve["profile_shift"]["mean_alt_jsd"] is not None

    # Security checks inside evaluate_seq2initiation_ood:
    # (1) Reject pickled object array
    evil_npz = tmp_path / "evil_ood.npz"
    np.savez(evil_npz, preds=np.array([{"pwn": 1}], dtype=object))
    with pytest.raises(ValueError, match="allow_pickle"):
        evaluate_seq2initiation_ood(prepared, {"heldout_test": evil_npz})

    # (2) Reject symlink prediction path
    sym_preds = tmp_path / "sym_preds.npz"
    sym_preds.symlink_to(masked_pred_npz)
    with pytest.raises(SymlinkViolationError):
        evaluate_seq2initiation_ood(prepared, {"epic_masked_split": sym_preds})

    # (3) Reject non-finite predictions
    nan_arr = held_vals.copy()
    nan_arr[0] = np.nan
    nan_npz = tmp_path / "nan_ood.npz"
    np.savez(nan_npz, preds=nan_arr)
    with pytest.raises(ValueError, match="non-finite"):
        evaluate_seq2initiation_ood(prepared, {"heldout_test": nan_npz})

    # (3b) Corrupt/truncated OOD .npz/.npy raises ValueError cleanly
    corrupt_ood = tmp_path / "corrupt_ood.npz"
    corrupt_ood.write_bytes(b"PK\x03\x04badzip")
    with pytest.raises(ValueError, match="Corrupt or truncated"):
        evaluate_seq2initiation_ood(prepared, {"heldout_test": corrupt_ood})

    # (4) Windowed OOD row_id alignment (shuffled row_ids align accurately; mismatch fails)
    win_tr = tmp_path / "win_tr.npz"
    win_va = tmp_path / "win_va.npz"
    win_te = tmp_path / "win_te.npz"
    np.savez(
        win_tr, sequences=np.asarray(["ACGT" * 4] * 3), targets=np.ones((3, 2, 16), np.float32)
    )
    np.savez(
        win_va, sequences=np.asarray(["TGCA" * 4] * 3), targets=np.ones((3, 2, 16), np.float32)
    )
    te_targets = np.zeros((4, 2, 16), dtype=np.float32)
    for idx in range(4):
        te_targets[idx, 0, :6] = np.linspace(0.1, 0.9, 6, dtype=np.float32) * (idx + 1) * 0.2
    np.savez(
        win_te,
        sequences=np.asarray(
            [
                "AAAAACCCCCGGGGGT",
                "TTTTGGGGCCCCAAAA",
                "ACACACACACACACAC",
                "TGTGTGTGTGTGTGTG",
            ]
        ),
        targets=te_targets,
        row_id=np.asarray(["t0", "t1", "t2", "t3"]),
    )
    win_prep = prepare_seq2initiation_dataset(
        DatasetBundle(train_path=win_tr, val_path=win_va, test_path=win_te),
        public_dir=tmp_path / "wpub",
        sealed_dir=tmp_path / "wseal",
        seed=42,
    )
    # Shuffle prediction row_id order relative to canonical labels
    shuf_idx = [3, 1, 0, 2]
    shuf_preds = tmp_path / "win_te_preds.npz"
    np.savez(
        shuf_preds,
        row_id=np.asarray(["t3", "t1", "t0", "t2"]),
        preds=te_targets[shuf_idx],
    )
    win_ood = evaluate_seq2initiation_ood(win_prep, {"heldout_test": shuf_preds})
    assert win_ood["heldout_test"]["primary_score"] == pytest.approx(1.0)

    # Missing/wrong row_id fails closed
    bad_id_preds = tmp_path / "bad_id_preds.npz"
    np.savez(
        bad_id_preds,
        row_id=np.asarray(["t0", "t1", "t2", "WRONG"]),
        preds=te_targets,
    )
    with pytest.raises(ValueError, match="row_id"):
        evaluate_seq2initiation_ood(win_prep, {"heldout_test": bad_id_preds})

    # Raw .npy without row_id fails on windowed OOD
    raw_win_npy = tmp_path / "raw_win.npz"
    with raw_win_npy.open("wb") as handle:
        np.save(handle, te_targets)
    with pytest.raises(ValueError, match="row_id"):
        evaluate_seq2initiation_ood(win_prep, {"heldout_test": raw_win_npy})

    # Keep unused imports referenced cleanly
    _ = (
        reverse_complement_preserve_case,
        prepare_seq2initiation_ood_suite,
        validate_and_unpermute_seq2initiation_predictions,
    )


def test_multi_species_macro_metrics_and_species_stratified_bootstrap(tmp_path: Path) -> None:
    """Verify multi-species macro averaging (`epic.macro_geom_mean` == `epic.geom_mean`)."""
    from weave.tasks.seq2initiation.metrics import evaluate_seq2initiation

    def _make_sp(
        root: Path, sp: str, tr_seq: str, va_seq: str, va_vals: np.ndarray
    ) -> tuple[Path, Path]:
        root.mkdir(parents=True, exist_ok=True)
        fa = root / f"{sp}.fa"
        fa.write_text(f">{sp}_tr\n{tr_seq}\n>{sp}_va\n{va_seq}\n", encoding="utf-8")
        tr_bed = root / "tr.bed.gz"
        va_bed = root / "va.bed.gz"
        _write_gz_text(tr_bed, f"{sp}_tr\t0\t10\t.\t0\t+\n{sp}_tr\t0\t10\t.\t0\t-\n")
        va_half = len(va_vals) // 2
        _write_gz_text(
            va_bed,
            f"{sp}_va\t0\t{va_half}\t.\t0\t+\n{sp}_va\t0\t{va_half}\t.\t0\t-\n",
        )
        tr_trk = root / "tr.txt.gz"
        va_trk = root / "va.txt.gz"
        _write_gz_text(tr_trk, "".join("0.1\n" for _ in range(20)))
        _write_gz_text(va_trk, "".join(f"{float(v):.5f}\n" for v in va_vals))
        tr_y = root / "tr.init.yaml"
        va_y = root / "va.init.yaml"
        for yp, bed, trk in ((tr_y, "tr.bed.gz", "tr.txt.gz"), (va_y, "va.bed.gz", "va.txt.gz")):
            yp.write_text(
                yaml.safe_dump(
                    {
                        "species": sp,
                        "genome_fasta": fa.name,
                        "template_bed": bed,
                        "csrna_track": trk,
                    }
                ),
                encoding="utf-8",
            )
        return tr_y, va_y

    sp1_vals = np.array(
        [0.0 if i % 3 == 0 else (0.1 + 0.02 * i) for i in range(40)], dtype=np.float32
    )
    sp2_vals = np.array(
        [0.0 if i % 2 == 0 else (0.15 + 0.005 * i) for i in range(160)], dtype=np.float32
    )
    tr1, va1 = _make_sp(tmp_path / "sp1", "plodia", "ACGT" * 5, "ACGT" * 10, sp1_vals)
    tr2, va2 = _make_sp(tmp_path / "sp2", "octopus", "TGCA" * 5, "TGCA" * 40, sp2_vals)

    tr_multi = tmp_path / "train.multi.yaml"
    va_multi = tmp_path / "val.multi.yaml"
    tr_multi.write_text(yaml.safe_dump({"species": [str(tr1), str(tr2)]}), encoding="utf-8")
    va_multi.write_text(yaml.safe_dump({"species": [str(va1), str(va2)]}), encoding="utf-8")

    prepared = prepare_seq2initiation_dataset(
        DatasetBundle(train_path=tr_multi, val_path=va_multi, task_config={"preset": "epic"}),
        public_dir=tmp_path / "pub",
        sealed_dir=tmp_path / "seal",
        seed=42,
    )

    all_true = np.concatenate([sp1_vals, sp2_vals])
    good_preds = np.clip(all_true * 0.9 + 0.01, 0.0, 1.0).astype(np.float32)
    base_preds = np.full_like(all_true, 0.05)

    good_p = tmp_path / "good_multi.npz"
    base_p = tmp_path / "base_multi.npz"
    np.savez(good_p, preds=good_preds)
    np.savez(base_p, preds=base_preds)

    rep = evaluate_seq2initiation(
        prepared,
        good_p,
        primary_metric="epic.geom_mean",
        baseline_predictions_path=base_p,
        n_resamples=25,
        seed=42,
        task_config={"preset": "epic", "bootstrap_block_bp": 10},
    )
    assert rep.primary_score is not None
    epic_sec = rep.secondary_metrics["epic"]
    assert epic_sec["macro_geom_mean"] == pytest.approx(epic_sec["geom_mean"])
    assert rep.primary_score == pytest.approx(epic_sec["macro_geom_mean"])
    per_sp = rep.secondary_metrics["per_species"]
    assert set(per_sp.keys()) == {"plodia", "octopus"}
    expected_macro = 0.5 * (
        per_sp["plodia"]["epic"]["geom_mean"] + per_sp["octopus"]["epic"]["geom_mean"]
    )
    assert rep.primary_score == pytest.approx(expected_macro)
    assert rep.bootstrap_ci is not None
    assert rep.bootstrap_ci["n_clusters"] >= 2
    assert rep.bootstrap_ci["point_new"] == pytest.approx(rep.primary_score, abs=1e-12)


def test_multitrack_windowed_masks_work_across_scoring_calibration_bootstrap_and_ood(
    tmp_path: Path,
) -> None:
    """Regression: `(N, T, 2, L)` with `(N, 2, L)`, `(N, L)`, `(N,)`, and `(N, T, 2, L)` masks."""
    from weave.tasks.seq2initiation.metrics import evaluate_seq2initiation
    from weave.tasks.seq2initiation.ood import evaluate_seq2initiation_ood

    rng = np.random.default_rng(88)
    n_train, n_val, n_tracks, seq_len = 4, 6, 2, 20
    tr_seqs = np.asarray(["ACGT" * 5 for _ in range(n_train)])
    va_seqs = np.asarray(["TGCA" * 5 for _ in range(n_val)])
    tr_y = rng.uniform(0.0, 0.3, size=(n_train, n_tracks, 2, seq_len)).astype(np.float32)
    va_y = np.zeros((n_val, n_tracks, 2, seq_len), dtype=np.float32)
    va_y[:, :, :, :10] = rng.uniform(0.1, 0.9, size=(n_val, n_tracks, 2, 10)).astype(np.float32)

    tr_npz = tmp_path / "tr_mt.npz"
    np.savez(
        tr_npz,
        sequences=tr_seqs,
        targets=tr_y,
        track_names=np.asarray(["t0", "t1"]),
    )

    row_ids = np.asarray([f"val_{i}" for i in range(n_val)])
    pred_good = np.clip(va_y * 0.9 + 0.02, 0.0, 1.0).astype(np.float32)
    pred_base = np.clip(va_y * 0.2 + 0.05, 0.0, 1.0).astype(np.float32)
    good_p = tmp_path / "good_mt.npz"
    base_p = tmp_path / "base_mt.npz"
    np.savez(good_p, row_id=row_ids, preds=pred_good)
    np.savez(base_p, row_id=row_ids, preds=pred_base)

    m_n2l = np.zeros((n_val, 2, seq_len), dtype=bool)
    m_n2l[:, :, :10] = True
    m_nl = np.zeros((n_val, seq_len), dtype=bool)
    m_nl[:, :10] = True
    m_n = np.array([True, True, True, False, True, False], dtype=bool)
    m_nt2l = np.zeros((n_val, n_tracks, 2, seq_len), dtype=bool)
    m_nt2l[:, 0, :, :10] = True
    m_nt2l[:, 1, :, :12] = True

    for tag, mask_arr in (
        ("n2l", m_n2l),
        ("nl", m_nl),
        ("n", m_n),
        ("nt2l", m_nt2l),
    ):
        va_npz = tmp_path / f"va_{tag}.npz"
        np.savez(
            va_npz,
            sequences=va_seqs,
            targets=va_y,
            track_names=np.asarray(["t0", "t1"]),
            mask1=mask_arr,
        )
        prep = prepare_seq2initiation_dataset(
            DatasetBundle(train_path=tr_npz, val_path=va_npz, task_config={"preset": "epic"}),
            public_dir=tmp_path / f"pub_{tag}",
            sealed_dir=tmp_path / f"seal_{tag}",
            seed=42,
        )
        rep = evaluate_seq2initiation(
            prep,
            good_p,
            primary_metric="epic.geom_mean",
            baseline_predictions_path=base_p,
            n_resamples=20,
            seed=42,
            task_config={"preset": "epic"},
        )
        assert rep.primary_score is not None
        assert rep.calibration
        assert rep.bootstrap_ci is not None
        assert rep.bootstrap_ci["point_new"] == pytest.approx(rep.primary_score, abs=1e-12)

        ood = evaluate_seq2initiation_ood(
            prep,
            {"epic_masked_split": good_p},
            task_config={"preset": "epic"},
        )
        assert ood["epic_masked_split"]["mask"]["geom_mean"] is not None
        assert ood["epic_masked_split"]["total"]["geom_mean"] is not None


def test_multitrack_bootstrap_computes_macro_delta_per_shared_replicate() -> None:
    """H13: multi-track paired bootstrap must combine per-track deltas inside each replicate."""
    from weave.tasks.profile_stats import paired_block_bootstrap_multitrack

    rng = np.random.default_rng(123)
    n_clusters = 8
    win_len = 16
    n_pos = n_clusters * win_len
    clusters_1d = np.repeat(np.arange(n_clusters), win_len).astype(np.int32)
    y_t0 = np.abs(rng.normal(2.0, 0.8, size=(n_clusters, 2, win_len)))
    y_t1 = np.abs(rng.normal(2.0, 0.8, size=(n_clusters, 2, win_len)))
    # In every cluster, model_new improves track 0 and degrades track 1 by equal amounts,
    # so macro-delta is near 0 with near-zero replicate variance when blocks are shared.
    noise = 0.25 * rng.normal(0.0, 1.0, size=(n_clusters, 2, win_len))
    base_t0 = np.clip(y_t0 + 0.8 * noise, 0.0, None)
    new_t0 = np.clip(y_t0 + 0.2 * noise, 0.0, None)
    base_t1 = np.clip(y_t1 + 0.2 * noise, 0.0, None)
    new_t1 = np.clip(y_t1 + 0.8 * noise, 0.0, None)
    _ = n_pos, clusters_1d
    cluster_codes = np.arange(n_clusters, dtype=np.int32)

    res, _extras = paired_block_bootstrap_multitrack(
        [
            (y_t0, new_t0, base_t0, cluster_codes),
            (y_t1, new_t1, base_t1, cluster_codes),
        ],
        n_blocks=n_clusters,
        strata_groups=None,
        metric_name="active.profile_pearson",
        active_min_total=0.1,
        n_resamples=60,
        seed=7,
    )
    assert res.n_valid_resamples >= 50
    assert res.boot_std is not None
    assert res.delta is not None
    assert abs(res.delta) < 0.05
    # With opposing per-track deltas across shared clusters, boot_std stays tightly bounded!
    assert res.boot_std < 0.08


def test_untrusted_prediction_rejects_oversized_npy_header_before_load(
    tmp_path: Path,
) -> None:
    """M3: crafted .npy / .npz header declaring an impossible byte budget fails fast."""
    import io
    import zipfile

    from weave.tasks.seq2initiation.data import validate_and_unpermute_seq2initiation_predictions

    # Prepare a tiny real prepared split
    n_val, seq_len = 4, 32
    rng = np.random.default_rng(5)
    bases = np.array(list("ACGT"))
    seqs = np.asarray(["".join(rng.choice(bases, size=seq_len)) for _ in range(n_val)])
    targets = rng.uniform(0.0, 1.0, size=(n_val, 2, seq_len)).astype(np.float32)
    tr_p = tmp_path / "tr.npz"
    va_p = tmp_path / "va.npz"
    np.savez(tr_p, sequences=seqs, targets=targets)
    np.savez(va_p, sequences=seqs, targets=targets)
    prep = prepare_seq2initiation_dataset(
        DatasetBundle(train_path=tr_p, val_path=va_p, task_config={"preset": "epic"}),
        public_dir=tmp_path / "pub",
        sealed_dir=tmp_path / "seal",
        seed=5,
    )

    # Craft a tiny file whose .npy header claims shape=(10_000_000_000,) float32
    buf = io.BytesIO()
    hdr_dict = "{'descr': '<f4', 'fortran_order': False, 'shape': (10000000000,), }\n".encode(
        "latin1"
    )
    while (10 + len(hdr_dict)) % 64 != 0:
        hdr_dict = hdr_dict[:-1] + b" \n"
    buf.write(b"\x93NUMPY\x01\x00" + len(hdr_dict).to_bytes(2, "little") + hdr_dict + b"\x00" * 16)
    crafted_npz = tmp_path / "crafted.npz"
    with zipfile.ZipFile(crafted_npz, "w") as zf:
        zf.writestr("preds.npy", buf.getvalue())
        row_buf = io.BytesIO()
        np.save(row_buf, np.asarray([f"val_{i}" for i in range(n_val)]))
        zf.writestr("row_id.npy", row_buf.getvalue())

    with pytest.raises(ValueError, match=r"unpacked byte size|byte budget|shape"):
        validate_and_unpermute_seq2initiation_predictions(
            prep,
            crafted_npz,
            tmp_path / "out.npz",
            task_config={"preset": "epic"},
        )

