from __future__ import annotations

import hashlib
import subprocess
import sys
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pandas as pd
import pytest

from weave.tasks.base import DatasetBundle, TaskSpec
from weave.tasks.registry import get_task, list_tasks
from weave.tasks.seq2function import TASK, resolve_metric_direction
from weave.tasks.seq2function.metrics import compute_rc_consistency, spearman_inf_safe
from weave.tasks.stats import (
    BootstrapResult,
    apply_ladder_feedback,
    apply_thresholdout_feedback,
    calibration_summary,
    clustered_paired_bootstrap,
    compute_sbs,
    is_valid_group_value,
    normalize_cluster_ids,
    pearson_r,
    r2_score,
    rmse,
    spearman_r,
)
from weave.types import TargetKind


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _random_dna(rng: np.random.Generator, length: int) -> str:
    bases = np.array(["A", "C", "G", "T"])
    return "".join(bases[rng.integers(0, 4, size=length)].tolist())


def _revcomp(seq: str) -> str:
    table = str.maketrans("ACGTacgtNn", "TGCAtgcaNn")
    return seq.translate(table)[::-1]


def test_clustered_bootstrap_is_numerically_stable_on_1e7_offset_targets_and_supports_rmse(
    sandbox_tmp_dir: Path,
) -> None:
    rng = np.random.default_rng(7)
    n_clusters = 80
    rows_per_cluster = 3
    n_rows = n_clusters * rows_per_cluster
    clusters = [f"gene_{i // rows_per_cluster}" for i in range(n_rows)]

    signal = rng.normal(0.0, 2.0, size=n_rows)
    y_true = 1.0e7 + signal
    pred_new = 1.0e7 + 0.9 * signal + rng.normal(0.0, 0.25, size=n_rows)
    pred_base = 1.0e7 + 0.35 * signal + rng.normal(0.0, 1.35, size=n_rows)

    res_r = clustered_paired_bootstrap(
        y_true.astype(np.float32),
        pred_new.astype(np.float32),
        pred_base.astype(np.float32),
        clusters,
        pearson_r,
        n_resamples=1000,
        seed=42,
    )
    assert isinstance(res_r, BootstrapResult)
    assert res_r.n_clusters == n_clusters
    assert res_r.n_rows == n_rows
    assert res_r.point_new is not None and np.isfinite(res_r.point_new)
    assert res_r.point_base is not None and np.isfinite(res_r.point_base)
    assert res_r.delta is not None and res_r.delta > 0.1
    assert res_r.ci_low is not None and res_r.ci_high is not None
    assert res_r.ci_low < res_r.delta < res_r.ci_high
    assert res_r.p_two_sided is not None
    assert 0.0 < res_r.p_two_sided < 0.01

    res_rmse = clustered_paired_bootstrap(
        y_true,
        pred_new,
        pred_base,
        clusters,
        rmse,
        n_resamples=1000,
        seed=42,
    )
    assert res_rmse.point_new is not None and res_rmse.point_base is not None
    assert res_rmse.delta is not None and res_rmse.delta < -0.5
    assert res_rmse.ci_low is not None and res_rmse.ci_high is not None
    assert res_rmse.ci_low < res_rmse.delta < res_rmse.ci_high < 0.0
    assert res_rmse.p_two_sided is not None
    assert 0.0 < res_rmse.p_two_sided < 0.01

    # End-to-end TaskSpec.evaluate with primary_metric="fragment_all.rmse"
    train_seqs = [_random_dna(rng, 40) for _ in range(40)]
    val_seqs = [_random_dna(rng, 40) for _ in range(n_rows)]
    train_df = pd.DataFrame(
        {
            "row_id": [f"tr_{i}" for i in range(40)],
            "sequence": train_seqs,
            "feat_id": [f"tr_gene_{i // 2}" for i in range(40)],
            "chrom": ["chr1"] * 40,
            "target": 1.0e7 + rng.normal(0.0, 2.0, size=40),
        }
    )
    val_df = pd.DataFrame(
        {
            "row_id": [f"va_{i}" for i in range(n_rows)],
            "sequence": val_seqs,
            "feat_id": clusters,
            "chrom": ["chr2"] * n_rows,
            "target": y_true,
        }
    )
    raw_dir = sandbox_tmp_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    train_path = raw_dir / "train.parquet"
    val_path = raw_dir / "val.parquet"
    train_df.to_parquet(train_path, index=False)
    val_df.to_parquet(val_path, index=False)

    prepared = TASK.prepare_dataset(
        DatasetBundle(train_path=train_path, val_path=val_path),
        public_dir=sandbox_tmp_dir / "public",
        sealed_dir=sandbox_tmp_dir / "sealed",
        seed=11,
    )
    pred_map_new = dict(zip(val_df["row_id"], pred_new, strict=True))
    pred_map_base = dict(zip(val_df["row_id"], pred_base, strict=True))
    val_inputs = pd.read_parquet(prepared.val_inputs_path)
    new_preds_path = sandbox_tmp_dir / "preds_new.parquet"
    base_preds_path = sandbox_tmp_dir / "preds_base.parquet"
    pd.DataFrame(
        {
            "row_id": val_inputs["row_id"],
            "target": [pred_map_new[rid] for rid in val_inputs["row_id"]],
        }
    ).to_parquet(new_preds_path, index=False)
    pd.DataFrame(
        {
            "row_id": val_inputs["row_id"],
            "target": [pred_map_base[rid] for rid in val_inputs["row_id"]],
        }
    ).to_parquet(base_preds_path, index=False)

    report = TASK.evaluate(
        prepared,
        new_preds_path,
        primary_metric="fragment_all.rmse",
        baseline_predictions_path=base_preds_path,
        n_resamples=1000,
        seed=42,
    )
    assert report.primary_metric == "fragment_all.rmse"
    assert report.higher_is_better is False
    assert report.primary_score is not None
    assert np.isclose(report.primary_score, res_rmse.point_new)
    assert report.bootstrap_ci is not None
    assert np.isclose(report.bootstrap_ci["delta"], res_rmse.delta)
    assert 0.0 < report.bootstrap_ci["p_two_sided"] < 0.01

    # Degenerate metric returning NaN must yield p_two_sided=None (never p=0.0)
    def always_nan(_y: np.ndarray, _p: np.ndarray) -> float:
        return float("nan")

    nan_res = clustered_paired_bootstrap(
        y_true, pred_new, pred_base, clusters, always_nan, n_resamples=50, seed=1
    )
    assert nan_res.p_two_sided is None
    assert nan_res.ci_low is None
    assert nan_res.ci_high is None


def test_empty_and_nan_group_ids_never_collapse_into_one_cluster() -> None:
    raw_clusters: list[Any] = [
        None,
        np.nan,
        float("nan"),
        "",
        "   ",
        "nan",
        "NaN",
        "none",
        "None",
        "null",
        "NA",
        "grp_a",
        "grp_a",
        0,
        0,
    ]
    normalized = normalize_cluster_ids(raw_clusters, len(raw_clusters))
    assert len(normalized) == 15
    # First 11 missing entries must each get distinct per-row IDs
    assert len(set(normalized[:11])) == 11
    assert normalized[11] == "grp_a" and normalized[12] == "grp_a"
    assert normalized[13] == "0" and normalized[14] == "0"
    assert len(set(normalized)) == 13

    rng = np.random.default_rng(12)
    y = rng.normal(0.0, 1.0, size=15)
    p1 = y + rng.normal(0.0, 0.2, size=15)
    p2 = y + rng.normal(0.0, 0.6, size=15)
    res = clustered_paired_bootstrap(y, p1, p2, raw_clusters, rmse, n_resamples=200, seed=9)
    assert res.n_clusters == 13
    assert res.n_rows == 15


def test_compute_sbs_handles_higher_and_lower_is_better_and_degenerate_reference() -> None:
    # Higher is better (e.g. Pearson r)
    assert compute_sbs(0.4, trivial=0.0, reference=0.8, higher_is_better=True) == pytest.approx(0.5)
    assert compute_sbs(1.0, trivial=0.0, reference=0.8, higher_is_better=True) == pytest.approx(
        1.25
    )
    assert compute_sbs(-0.2, trivial=0.0, reference=0.8, higher_is_better=True) == pytest.approx(
        -0.25
    )

    # Lower is better (e.g. RMSE)
    assert compute_sbs(1.5, trivial=2.0, reference=1.0, higher_is_better=False) == pytest.approx(
        0.5
    )
    assert compute_sbs(0.5, trivial=2.0, reference=1.0, higher_is_better=False) == pytest.approx(
        1.5
    )
    assert compute_sbs(2.5, trivial=2.0, reference=1.0, higher_is_better=False) == pytest.approx(
        -0.5
    )

    # Degenerate or inverted reference must return None (never invert sign!)
    assert compute_sbs(0.5, trivial=0.0, reference=0.0, higher_is_better=True) is None
    assert compute_sbs(0.5, trivial=0.5, reference=0.2, higher_is_better=True) is None
    assert compute_sbs(1.0, trivial=2.0, reference=2.0, higher_is_better=False) is None
    assert compute_sbs(1.0, trivial=2.0, reference=2.5, higher_is_better=False) is None
    assert compute_sbs(float("nan"), trivial=0.0, reference=0.8, higher_is_better=True) is None

    # Metric directions registry + resolver
    assert resolve_metric_direction("fragment_all.pearson_r") is True
    assert resolve_metric_direction("fragment_all.spearman_inf_safe") is True
    assert resolve_metric_direction("fragment_all.rmse") is False
    assert resolve_metric_direction("fragment_all.mae") is False
    assert resolve_metric_direction("allelic_delta.sign_accuracy") is True
    assert resolve_metric_direction("rc_consistency.rmse") is False
    with pytest.raises(KeyError):
        resolve_metric_direction("nonexistent.metric")


def test_ladder_and_thresholdout_mechanisms_gate_scores_accurately() -> None:
    # Ladder
    assert apply_ladder_feedback(0.5, None, step=0.005, higher_is_better=True) == (True, 0.5)
    # 0.805 - 0.800 has IEEE-754 rounding artifact < 0.005; must still promote
    assert apply_ladder_feedback(0.805, 0.800, step=0.005, higher_is_better=True) == (True, 0.805)
    assert apply_ladder_feedback(0.804, 0.800, step=0.005, higher_is_better=True) == (False, None)
    assert apply_ladder_feedback(0.95, 1.00, step=0.05, higher_is_better=False) == (True, 0.95)
    assert apply_ladder_feedback(0.96, 1.00, step=0.05, higher_is_better=False) == (False, None)

    # Thresholdout (zero-noise deterministic boundary)
    rng_det = np.random.default_rng(0)
    val_ret, exceeded = apply_thresholdout_feedback(
        0.70, 0.71, threshold=0.02, sigma=0.0, rng=rng_det
    )
    assert (val_ret, exceeded) == (0.70, False)

    val_ret2, exceeded2 = apply_thresholdout_feedback(
        0.70, 0.80, threshold=0.02, sigma=0.0, rng=rng_det
    )
    assert (val_ret2, exceeded2) == (0.80, True)

    # Thresholdout (stochastic Laplace)
    rng = np.random.default_rng(123)
    within_flags = [
        apply_thresholdout_feedback(0.70, 0.70, threshold=0.08, sigma=0.005, rng=rng)[1]
        for _ in range(50)
    ]
    assert sum(within_flags) <= 2

    diverged_scores = [
        apply_thresholdout_feedback(0.95, 0.40, threshold=0.02, sigma=0.01, rng=rng)
        for _ in range(30)
    ]
    assert all(flag is True for _, flag in diverged_scores)
    noised_vals = [score for score, _ in diverged_scores]
    assert np.mean(noised_vals) == pytest.approx(0.40, abs=0.05)
    assert len({round(v, 8) for v in noised_vals}) > 10


def test_seq2function_prepare_dataset_strips_labels_permutes_rows_and_writes_example_submission(
    sandbox_tmp_dir: Path,
) -> None:
    assert "seq2function" in list_tasks()
    task = get_task("seq2function")
    assert isinstance(task, TaskSpec)
    assert task.target_kind == TargetKind.SCALAR
    assert task.brief_path.exists()
    brief_bytes = task.brief_path.read_bytes()
    assert len(brief_bytes) < 4096
    assert "predict.py" in brief_bytes.decode("utf-8")

    rng = np.random.default_rng(42)
    n_train, n_val = 20, 12

    # Write TSV train + HDF5 val (including 2D target array + +/-inf + NaN)
    raw_dir = sandbox_tmp_dir / "raw_data"
    raw_dir.mkdir(parents=True, exist_ok=True)
    train_tsv = raw_dir / "train.tsv"
    val_h5 = raw_dir / "val.h5"

    train_df = pd.DataFrame(
        {
            "seq_id": [f"tr_{i}" for i in range(n_train)],
            "dna": [_random_dna(rng, 50) for _ in range(n_train)],
            "locus": [f"loc_{i // 2}" for i in range(n_train)],
            "chr": ["chr1"] * n_train,
            "strand_sense": [i % 2 for i in range(n_train)],
            "act_a": rng.normal(0.0, 1.0, size=n_train),
            "act_b": rng.normal(1.0, 1.0, size=n_train),
        }
    )
    train_df.to_csv(train_tsv, sep="\t", index=False)

    val_seqs = [_random_dna(rng, 50) for _ in range(n_val)]
    val_targets = rng.normal(0.0, 1.0, size=(n_val, 2)).astype(np.float64)
    val_targets[0, 0] = -np.inf
    val_targets[1, 0] = np.inf
    val_targets[2, 1] = np.nan
    with h5py.File(val_h5, "w") as handle:
        handle.create_dataset("seq_id", data=np.array([f"va_{i}".encode() for i in range(n_val)]))
        handle.create_dataset("dna", data=np.array([s.encode() for s in val_seqs]))
        handle.create_dataset(
            "locus", data=np.array([f"val_loc_{i // 2}".encode() for i in range(n_val)])
        )
        handle.create_dataset("chr", data=np.array([b"chr2"] * n_val))
        handle.create_dataset(
            "strand_sense", data=np.array([i % 2 for i in range(n_val)], dtype=np.int64)
        )
        ds = handle.create_dataset("targets", data=val_targets)
        ds.attrs["columns"] = ["act_a", "act_b"]

    bundle = DatasetBundle(
        train_path=train_tsv,
        val_path=val_h5,
        task_config={
            "seq_col": "dna",
            "id_col": "seq_id",
            "group_col": "locus",
            "chrom_col": "chr",
            "strand_col": "strand_sense",
        },
    )
    prepared = task.prepare_dataset(
        bundle,
        public_dir=sandbox_tmp_dir / "public",
        sealed_dir=sandbox_tmp_dir / "sealed",
        seed=99,
    )

    assert prepared.target_columns == ["act_a", "act_b"]
    assert prepared.n_train == n_train
    assert prepared.n_val == n_val

    val_inputs = pd.read_parquet(prepared.val_inputs_path)
    val_labels = pd.read_parquet(prepared.val_labels_path)
    example_sub = pd.read_parquet(prepared.example_submission_path)
    assert prepared.val_permutation_path is not None
    perm = np.load(prepared.val_permutation_path)

    # Zero target columns in unlabeled val_inputs
    assert set(val_inputs.columns).isdisjoint(set(prepared.target_columns))
    assert "row_id" in val_inputs.columns
    assert "dna" in val_inputs.columns

    # Exact permutation verified
    expected_ids = [f"va_{i}" for i in perm.tolist()]
    assert val_inputs["row_id"].tolist() == expected_ids
    assert not np.array_equal(perm, np.arange(n_val))

    # example_submission matches row_id order and zero-filled targets
    assert list(example_sub.columns) == ["row_id", "act_a", "act_b"]
    assert example_sub["row_id"].tolist() == expected_ids
    assert np.all(example_sub[["act_a", "act_b"]].to_numpy() == 0.0)

    # +/-inf and NaN preserved in val_labels
    val_labels_indexed = val_labels.set_index("row_id")
    assert val_labels_indexed.loc["va_0", "act_a"] == -np.inf
    assert val_labels_indexed.loc["va_1", "act_a"] == np.inf
    assert np.isnan(val_labels_indexed.loc["va_2", "act_b"])

    # SHA-256 manifest matches written files
    assert prepared.sha256_manifest["train"] == _sha256_file(prepared.train_path)
    assert prepared.sha256_manifest["val_inputs"] == _sha256_file(prepared.val_inputs_path)
    assert prepared.sha256_manifest["val_labels"] == _sha256_file(prepared.val_labels_path)
    assert prepared.sha256_manifest["example_submission"] == _sha256_file(
        prepared.example_submission_path
    )

    # Scaffold templates and run predict.py CLI contract end-to-end
    ws_dir = sandbox_tmp_dir / "workspace"
    written = task.scaffold_templates(ws_dir)
    assert {p.name for p in written} == {"train.py", "predict.py"}
    ckpt_dir = ws_dir / "ckpt"
    train_proc = subprocess.run(
        [
            sys.executable,
            str(ws_dir / "train.py"),
            "--data-dir",
            str(sandbox_tmp_dir / "public"),
            "--output-dir",
            str(ckpt_dir),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert train_proc.returncode == 0, train_proc.stderr
    pred_out = sandbox_tmp_dir / "template_preds.parquet"
    pred_proc = subprocess.run(
        [
            sys.executable,
            str(ws_dir / "predict.py"),
            "--input",
            str(prepared.val_inputs_path),
            "--checkpoint",
            str(ckpt_dir),
            "--output",
            str(pred_out),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert pred_proc.returncode == 0, pred_proc.stderr
    preds_df = pd.read_parquet(pred_out)
    assert list(preds_df.columns) == ["row_id", "act_a", "act_b"]
    assert preds_df["row_id"].tolist() == expected_ids
    assert np.all(np.isfinite(preds_df[["act_a", "act_b"]].to_numpy()))


def test_seq2function_audit_splits_fails_closed_on_rc_duplicate_group_overlap_and_minhash_homology_past_n_masked_prefix(  # noqa: E501
    sandbox_tmp_dir: Path,
) -> None:
    rng = np.random.default_rng(101)

    def _make_pair(
        name: str,
        train_rows: list[dict[str, Any]],
        val_rows: list[dict[str, Any]],
    ) -> Any:
        sub = sandbox_tmp_dir / name
        sub.mkdir(parents=True, exist_ok=True)
        tp = sub / "train.csv"
        vp = sub / "val.csv"
        pd.DataFrame(train_rows).to_csv(tp, index=False)
        pd.DataFrame(val_rows).to_csv(vp, index=False)
        return TASK.prepare_dataset(
            DatasetBundle(train_path=tp, val_path=vp),
            public_dir=sub / "public",
            sealed_dir=sub / "sealed",
            seed=1,
        )

    # 1. Clean disjoint splits with missing/empty/NaN group IDs and shared N-masked prefixes -> PASS
    clean_train = [
        {
            "row_id": f"t{i}",
            "sequence": ("N" * 80) + _random_dna(rng, 160),
            "feat_id": "" if i % 2 == 0 else None,
            "chrom": "chr1",
            "target": float(i),
        }
        for i in range(6)
    ]
    clean_val = [
        {
            "row_id": f"v{i}",
            "sequence": ("N" * 80) + _random_dna(rng, 160),
            "feat_id": "nan" if i % 2 == 0 else "none",
            "chrom": "chr2",
            "target": float(i),
        }
        for i in range(6)
    ]
    clean_prep = _make_pair("clean", clean_train, clean_val)
    clean_audit = TASK.audit_splits(clean_prep)
    assert clean_audit.ok is True, clean_audit.errors

    # 2. Exact reverse-complement duplicate -> FAIL
    rc_seq = _random_dna(rng, 120)
    rc_train = [
        {"row_id": "t0", "sequence": rc_seq, "feat_id": "g1", "chrom": "chr1", "target": 1.0}
    ]
    rc_val = [
        {
            "row_id": "v0",
            "sequence": _revcomp(rc_seq),
            "feat_id": "g2",
            "chrom": "chr2",
            "target": 1.0,
        }
    ]
    rc_audit = TASK.audit_splits(_make_pair("rc_dup", rc_train, rc_val))
    assert rc_audit.ok is False
    assert any("rc" in err.lower() or "reverse" in err.lower() for err in rc_audit.errors)

    # 3. Valid group_col overlap -> FAIL
    grp_audit = TASK.audit_splits(
        _make_pair(
            "grp_overlap",
            [
                {
                    "row_id": "t0",
                    "sequence": _random_dna(rng, 100),
                    "feat_id": "LOC_99",
                    "chrom": "chr1",
                    "target": 1.0,
                }
            ],
            [
                {
                    "row_id": "v0",
                    "sequence": _random_dna(rng, 100),
                    "feat_id": "LOC_99",
                    "chrom": "chr2",
                    "target": 1.0,
                }
            ],
        )
    )
    assert grp_audit.ok is False
    assert any("group" in err.lower() for err in grp_audit.errors)

    # 4. Valid chrom_col overlap -> FAIL
    chr_audit = TASK.audit_splits(
        _make_pair(
            "chr_overlap",
            [
                {
                    "row_id": "t0",
                    "sequence": _random_dna(rng, 100),
                    "feat_id": "g1",
                    "chrom": "chr7",
                    "target": 1.0,
                }
            ],
            [
                {
                    "row_id": "v0",
                    "sequence": _random_dna(rng, 100),
                    "feat_id": "g2",
                    "chrom": "chr7",
                    "target": 1.0,
                }
            ],
        )
    )
    assert chr_audit.ok is False
    assert any("chrom" in err.lower() for err in chr_audit.errors)

    # 5. MinHash homology past N-masked prefix (<= 500 bp -> k=11)
    core = _random_dna(rng, 200)
    # Mutate 2 bases near the end -> high k=11 Jaccard (>= 0.8) despite 150-bp N-masked prefix
    mutated = core[:-5] + ("A" if core[-5] != "A" else "C") + core[-4:]
    mh_short_audit = TASK.audit_splits(
        _make_pair(
            "mh_short",
            [
                {
                    "row_id": "t0",
                    "sequence": ("N" * 150) + core,
                    "feat_id": "g1",
                    "chrom": "chr1",
                    "target": 1.0,
                }
            ],
            [
                {
                    "row_id": "v0",
                    "sequence": ("N" * 40) + mutated,
                    "feat_id": "g2",
                    "chrom": "chr2",
                    "target": 1.0,
                }
            ],
        )
    )
    assert mh_short_audit.ok is False
    assert mh_short_audit.kmer_size == 11
    assert any(
        "minhash" in err.lower() or "homology" in err.lower() for err in mh_short_audit.errors
    )

    # 6. MinHash homology for > 500 bp -> k=15
    long_core = _random_dna(rng, 700)
    long_mut = long_core[:350] + ("G" if long_core[350] != "G" else "T") + long_core[351:]
    mh_long_audit = TASK.audit_splits(
        _make_pair(
            "mh_long",
            [
                {
                    "row_id": "t0",
                    "sequence": ("N" * 100) + long_core,
                    "feat_id": "g1",
                    "chrom": "chr1",
                    "target": 1.0,
                }
            ],
            [
                {
                    "row_id": "v0",
                    "sequence": long_mut,
                    "feat_id": "g2",
                    "chrom": "chr2",
                    "target": 1.0,
                }
            ],
        )
    )
    assert mh_long_audit.ok is False
    assert mh_long_audit.kmer_size == 15


def test_seq2function_metrics_handles_multitarget_plus_minus_inf_allelic_delta_and_ood_suites(
    sandbox_tmp_dir: Path,
) -> None:
    rng = np.random.default_rng(2025)
    n_train = 30
    # 60 val rows = 20 sense/antisense + 15 paired ref/alt variants (30 rows) + 10 extra
    n_val = 60

    train_df = pd.DataFrame(
        {
            "row_id": [f"tr_{i}" for i in range(n_train)],
            "sequence": [_random_dna(rng, 80) for _ in range(n_train)],
            "feat_id": [f"tr_g{i // 2}" for i in range(n_train)],
            "chrom": ["chr1"] * n_train,
            "sense": [i % 2 for i in range(n_train)],
            "t1": rng.normal(0.0, 1.0, size=n_train),
            "t2": rng.normal(2.0, 1.0, size=n_train),
        }
    )

    # Construct val with paired alleles for first 30 rows (15 variants)
    variant_ids: list[str | None] = []
    allele_roles: list[str | None] = []
    feat_ids: list[str | None] = []
    senses: list[str] = []
    for i in range(15):
        variant_ids.extend([f"var_{i}", f"var_{i}"])
        allele_roles.extend(["ref", "alt"])
        feat_ids.extend([f"loc_{i // 2}", f"loc_{i // 2}"])
        senses.extend(["+", "-"])
    for i in range(30, n_val):
        variant_ids.append(None)
        allele_roles.append(None)
        feat_ids.append(f"loc_{i // 2}" if i < 50 else None)
        senses.append("+" if i % 2 == 0 else "-")

    t1_true = rng.normal(0.0, 1.5, size=n_val)
    t2_true = rng.normal(2.0, 1.5, size=n_val)
    # Build accurate predictions before injecting +/-inf and NaN in ground truth
    t1_pred = 0.85 * t1_true + rng.normal(0.0, 0.35, size=n_val)
    t2_pred = 0.80 * t2_true + rng.normal(0.0, 0.4, size=n_val)

    # Inject -inf (low pred), +inf (high pred), and NaN on non-variant tail rows
    t1_true[50] = -np.inf
    t1_pred[50] = -4.0
    t1_true[51] = np.inf
    t1_pred[51] = 4.0
    t2_true[52] = np.nan

    val_df = pd.DataFrame(
        {
            "row_id": [f"va_{i}" for i in range(n_val)],
            "sequence": [_random_dna(rng, 80) for _ in range(n_val)],
            "feat_id": feat_ids,
            "chrom": ["chr2"] * n_val,
            "sense": senses,
            "variant_id": variant_ids,
            "allele_role": allele_roles,
            "t1": t1_true,
            "t2": t2_true,
        }
    )

    # OOD suites
    ood_dir = sandbox_tmp_dir / "ood_raw"
    ood_dir.mkdir(parents=True, exist_ok=True)
    heldout_df = pd.DataFrame(
        {
            "row_id": [f"ho_{i}" for i in range(16)],
            "sequence": [_random_dna(rng, 80) for _ in range(16)],
            "t1": rng.normal(0.0, 1.0, size=16),
            "t2": rng.normal(1.0, 1.0, size=16),
        }
    )
    ism_df = pd.DataFrame(
        {
            "row_id": [f"ism_{i}" for i in range(20)],
            "promoter_id": ["p1"] * 10 + ["p2"] * 10,
            "sequence": [_random_dna(rng, 80) for _ in range(20)],
            "target": rng.normal(0.0, 1.0, size=20),
        }
    )
    motif_df = pd.DataFrame(
        {
            "row_id": [f"mg_{i}" for i in range(20)],
            "profile_id": ["prof_a"] * 10 + ["prof_b"] * 10,
            "sequence": [_random_dna(rng, 80) for _ in range(20)],
            "target": rng.normal(0.0, 1.0, size=20),
        }
    )
    synth_df = pd.DataFrame(
        {
            "row_id": [f"sy_{i}" for i in range(20)],
            "length_bucket": ["short"] * 10 + ["long"] * 10,
            "sequence": [_random_dna(rng, 60 if i < 10 else 120) for i in range(20)],
            "target": rng.normal(0.0, 1.0, size=20),
        }
    )

    train_p = ood_dir / "train.parquet"
    val_p = ood_dir / "val.parquet"
    ho_p = ood_dir / "heldout.parquet"
    ism_p = ood_dir / "ism.tsv"
    mg_p = ood_dir / "motif.tsv"
    sy_p = ood_dir / "synth.tsv"
    train_df.to_parquet(train_p, index=False)
    val_df.to_parquet(val_p, index=False)
    heldout_df.to_parquet(ho_p, index=False)
    ism_df.to_csv(ism_p, sep="\t", index=False)
    motif_df.to_csv(mg_p, sep="\t", index=False)
    synth_df.to_csv(sy_p, sep="\t", index=False)

    # Unmapped single-'target' OOD suite on a multi-target dataset must fail closed
    with pytest.raises(ValueError, match="ood_target_col"):
        TASK.prepare_dataset(
            DatasetBundle(
                train_path=train_p,
                val_path=val_p,
                test_path=ho_p,
                ood_paths={"ism": ism_p},
            ),
            public_dir=sandbox_tmp_dir / "public_fail",
            sealed_dir=sandbox_tmp_dir / "sealed_fail",
            seed=5,
        )

    prepared = TASK.prepare_dataset(
        DatasetBundle(
            train_path=train_p,
            val_path=val_p,
            test_path=ho_p,
            ood_paths={"ism": ism_p, "motif_grammar": mg_p, "synthetic": sy_p},
            task_config={"ood_target_col": "t1"},
        ),
        public_dir=sandbox_tmp_dir / "public",
        sealed_dir=sandbox_tmp_dir / "sealed",
        seed=5,
    )

    # Check trivial floor
    trivial_r = TASK.compute_trivial_floor(prepared, primary_metric="fragment_all.pearson_r")
    assert trivial_r["primary_score"] == 0.0
    trivial_rmse = TASK.compute_trivial_floor(prepared, primary_metric="fragment_all.rmse")
    assert trivial_rmse["primary_score"] is not None and trivial_rmse["primary_score"] > 0.5

    # Align predictions to permuted val_inputs
    pred_map = {
        f"va_{i}": (float(t1_pred[i]), float(t2_pred[i])) for i in range(n_val)
    }
    val_inputs = pd.read_parquet(prepared.val_inputs_path)
    preds_df = pd.DataFrame(
        {
            "row_id": val_inputs["row_id"],
            "t1": [pred_map[rid][0] for rid in val_inputs["row_id"]],
            "t2": [pred_map[rid][1] for rid in val_inputs["row_id"]],
        }
    )
    preds_path = sandbox_tmp_dir / "val_preds.parquet"
    preds_df.to_parquet(preds_path, index=False)

    rc_preds_df = preds_df.copy()
    rc_preds_df["t1"] = rc_preds_df["t1"] + rng.normal(0.0, 0.05, size=n_val)
    rc_preds_df["t2"] = rc_preds_df["t2"] + rng.normal(0.0, 0.05, size=n_val)
    rc_preds_path = sandbox_tmp_dir / "rc_preds.parquet"
    rc_preds_df.to_parquet(rc_preds_path, index=False)

    report = TASK.evaluate(
        prepared,
        preds_path,
        primary_metric="fragment_all.pearson_r",
        rc_predictions_path=rc_preds_path,
        trivial_score=trivial_r["primary_score"],
        reference_score=0.98,
        n_resamples=300,
        seed=42,
    )
    assert report.primary_score is not None and report.primary_score > 0.7
    assert report.sbs_score is not None and 0.7 < report.sbs_score < 1.0
    sec = report.secondary_metrics
    assert sec["fragment_all"]["spearman_inf_safe"] is not None
    assert sec["fragment_sense"]["pearson_r"] is not None
    assert sec["fragment_antisense"]["pearson_r"] is not None
    assert sec["feature_all"]["pearson_r"] is not None
    assert sec["allelic_delta"]["pearson_r"] is not None
    assert sec["allelic_delta"]["sign_accuracy"] is not None
    assert sec["allelic_delta"]["sign_accuracy"] > 0.7
    assert sec["rc_consistency"]["pearson_r"] > 0.95
    assert set(sec["per_target"].keys()) == {"t1", "t2"}
    assert len(report.calibration["bins"]) == 10
    assert report.calibration["slope"] is not None

    # Verify rc_val_inputs_unlabeled.parquet contains exact RC sequences and zero target cols
    assert prepared.rc_val_inputs_path is not None
    rc_in_df = pd.read_parquet(prepared.rc_val_inputs_path)
    assert set(rc_in_df.columns).isdisjoint(set(prepared.target_columns))
    fwd_seq_by_id = dict(zip(val_inputs["row_id"], val_inputs["sequence"], strict=True))
    for rid, rc_seq in zip(rc_in_df["row_id"], rc_in_df["sequence"], strict=True):
        assert rc_seq == _revcomp(fwd_seq_by_id[rid])

    # Verify bootstrap supports feature_all.rmse and allelic_delta.sign_accuracy
    base_preds_df = preds_df.copy()
    base_preds_df["t1"] = base_preds_df["t1"] * 0.4 + rng.normal(0.0, 0.9, size=n_val)
    base_preds_df["t2"] = base_preds_df["t2"] * 0.4 + rng.normal(0.0, 0.9, size=n_val)
    base_preds_p = sandbox_tmp_dir / "base_preds_mt.parquet"
    base_preds_df.to_parquet(base_preds_p, index=False)

    feat_report = TASK.evaluate(
        prepared,
        preds_path,
        primary_metric="feature_all.rmse",
        baseline_predictions_path=base_preds_p,
        n_resamples=200,
        seed=42,
    )
    assert feat_report.higher_is_better is False
    assert feat_report.bootstrap_ci is not None
    assert feat_report.bootstrap_ci["delta"] < 0.0

    delta_report = TASK.evaluate(
        prepared,
        preds_path,
        primary_metric="allelic_delta.sign_accuracy",
        baseline_predictions_path=base_preds_p,
        n_resamples=200,
        seed=42,
    )
    assert delta_report.higher_is_better is True
    assert delta_report.bootstrap_ci is not None
    assert delta_report.bootstrap_ci["n_clusters"] > 1

    # Direct verification that spearman_inf_safe ranks -inf < finite < +inf
    yt_inf = np.array([-np.inf, -np.inf, 0.0, 1.0, np.inf])
    yp_inf = np.array([-10.0, -5.0, 0.1, 1.1, 10.0])
    sp_inf = spearman_inf_safe(yt_inf, yp_inf)
    assert sp_inf is not None and sp_inf > 0.9

    # RC helper directly
    rc_res = compute_rc_consistency(preds_df, rc_preds_df, target_cols=["t1", "t2"])
    assert rc_res["pearson_r"] > 0.95

    # Non-finite prediction must flag non_finite_predictions and fail closed
    bad_preds = preds_df.copy()
    bad_preds.loc[0, "t1"] = np.nan
    bad_path = sandbox_tmp_dir / "bad_preds.parquet"
    bad_preds.to_parquet(bad_path, index=False)
    bad_report = TASK.evaluate(prepared, bad_path, n_resamples=50)
    assert "non_finite_predictions" in bad_report.audit_flags
    assert bad_report.primary_score is None

    # Calibration summary sanity
    cal = calibration_summary(np.linspace(0, 10, 50), np.linspace(0, 10, 50) + 0.5, n_bins=10)
    assert len(cal["bins"]) == 10
    assert cal["slope"] == pytest.approx(1.0)
    assert cal["intercept"] == pytest.approx(-0.5)

    # OOD evaluations
    ood_pred_paths: dict[str, Path] = {}
    ho_in = pd.read_parquet(prepared.ood_inputs_paths["heldout_test"])
    ho_vals = zip(heldout_df["t1"], heldout_df["t2"], strict=True)
    ho_map = dict(zip(heldout_df["row_id"], ho_vals, strict=True))
    ho_pred_p = sandbox_tmp_dir / "ho_preds.parquet"
    pd.DataFrame(
        {
            "row_id": ho_in["row_id"],
            "t1": [ho_map[rid][0] * 0.9 + 0.1 for rid in ho_in["row_id"]],
            "t2": [ho_map[rid][1] * 0.9 + 0.1 for rid in ho_in["row_id"]],
        }
    ).to_parquet(ho_pred_p, index=False)
    ood_pred_paths["heldout_test"] = ho_pred_p

    # Multi-target predict.py contract emits all target columns (t1, t2) on OOD suites
    for suite, raw_df in [("ism", ism_df), ("motif_grammar", motif_df), ("synthetic", synth_df)]:
        s_in = pd.read_parquet(prepared.ood_inputs_paths[suite])
        s_map = dict(zip(raw_df["row_id"], raw_df["target"], strict=True))
        out_p = sandbox_tmp_dir / f"{suite}_preds.parquet"
        pd.DataFrame(
            {
                "row_id": s_in["row_id"],
                "t1": [s_map[rid] * 0.9 for rid in s_in["row_id"]],
                "t2": [0.0 for _ in s_in["row_id"]],
            }
        ).to_parquet(out_p, index=False)
        ood_pred_paths[suite] = out_p

    ood_results = TASK.evaluate_ood(prepared, ood_pred_paths)
    assert ood_results["heldout_test"]["primary_score"] > 0.95
    assert ood_results["ism"]["per_promoter_mean_pearson_r"] > 0.95
    assert ood_results["ism"]["per_promoter_median_spearman_r"] > 0.95
    assert ood_results["motif_grammar"]["per_profile_mean_pearson_r"] > 0.95
    assert ood_results["motif_grammar"]["per_profile_median_spearman_r"] > 0.95
    assert set(ood_results["synthetic"]["per_bucket"].keys()) == {"short", "long"}
    assert ood_results["synthetic"]["overall_pearson_r"] > 0.95

    # Synthetic suite with length_bucket omitted derives buckets from sequence length
    synth_nolb_p = ood_dir / "synth_nolb.parquet"
    synth_df.drop(columns=["length_bucket"]).to_parquet(synth_nolb_p, index=False)
    prep_nolb = TASK.prepare_dataset(
        DatasetBundle(
            train_path=train_p,
            val_path=val_p,
            ood_paths={"synthetic": synth_nolb_p},
            task_config={"ood_target_cols": {"synthetic": "t2"}},
        ),
        public_dir=sandbox_tmp_dir / "public_nolb",
        sealed_dir=sandbox_tmp_dir / "sealed_nolb",
        seed=5,
    )
    nolb_in = pd.read_parquet(prep_nolb.ood_inputs_paths["synthetic"])
    s_map = dict(zip(synth_df["row_id"], synth_df["target"], strict=True))
    nolb_pred_p = sandbox_tmp_dir / "nolb_preds.parquet"
    pd.DataFrame(
        {
            "row_id": nolb_in["row_id"],
            "t1": [0.0 for _ in nolb_in["row_id"]],
            "t2": [s_map[rid] * 0.9 for rid in nolb_in["row_id"]],
        }
    ).to_parquet(nolb_pred_p, index=False)
    nolb_res = TASK.evaluate_ood(prep_nolb, {"synthetic": nolb_pred_p})
    assert set(nolb_res["synthetic"]["per_bucket"].keys()) == {"len_60", "len_120"}
    assert nolb_res["synthetic"]["overall_pearson_r"] > 0.95


def test_constant_float_arrays_with_ulp_mean_drift_return_none_and_flag_constant_predictions(
    sandbox_tmp_dir: Path,
) -> None:
    arr_01 = np.full(3, 0.1)
    arr_07 = np.full(3, 0.7)
    assert pearson_r(arr_01, arr_07) is None
    assert spearman_r(arr_01, arr_07) is None
    assert spearman_inf_safe(arr_01, arr_07) is None
    assert r2_score(arr_01, arr_07) is None
    cal = calibration_summary(arr_01, arr_07, n_bins=3)
    assert cal["slope"] is None
    assert cal["intercept"] is None

    rng = np.random.default_rng(77)
    train_p = sandbox_tmp_dir / "train.parquet"
    val_p = sandbox_tmp_dir / "val.parquet"
    pd.DataFrame(
        {
            "row_id": [f"tr_{i}" for i in range(6)],
            "sequence": [_random_dna(rng, 30) for _ in range(6)],
            "target": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
        }
    ).to_parquet(train_p, index=False)
    pd.DataFrame(
        {
            "row_id": [f"va_{i}" for i in range(3)],
            "sequence": [_random_dna(rng, 30) for _ in range(3)],
            "target": [0.1, 0.5, 0.9],
        }
    ).to_parquet(val_p, index=False)

    prepared = TASK.prepare_dataset(
        DatasetBundle(train_path=train_p, val_path=val_p),
        public_dir=sandbox_tmp_dir / "pub",
        sealed_dir=sandbox_tmp_dir / "sealed",
        seed=3,
    )
    val_in = pd.read_parquet(prepared.val_inputs_path)
    const_preds_p = sandbox_tmp_dir / "const_preds.parquet"
    pd.DataFrame(
        {
            "row_id": val_in["row_id"],
            "target": np.full(len(val_in), 0.7),
        }
    ).to_parquet(const_preds_p, index=False)

    report = TASK.evaluate(prepared, const_preds_p, n_resamples=50)
    assert "constant_predictions" in report.audit_flags
    assert report.primary_score is None
    assert report.calibration["slope"] is None


def test_is_valid_group_value_and_normalize_cluster_ids_handle_pd_na() -> None:
    assert is_valid_group_value(pd.NA) is None
    assert is_valid_group_value(pd.NaT) is None

    series = pd.Series(["g1", pd.NA, "g1", pd.NA], dtype="string")
    normalized = normalize_cluster_ids(series.tolist(), n_rows=4)
    assert normalized == ["g1", "__row_1", "g1", "__row_3"]
    assert len(set(normalized)) == 3


def test_trivial_floor_computes_actual_axis_slices_and_allelic_deltas(
    sandbox_tmp_dir: Path,
) -> None:
    rng = np.random.default_rng(31)
    train_df = pd.DataFrame(
        {
            "row_id": [f"tr_{i}" for i in range(6)],
            "sequence": [_random_dna(rng, 40) for _ in range(6)],
            "target": [1.0, 2.0, 1.0, 2.0, 1.0, 2.0],  # mean = 1.5
        }
    )
    val_df = pd.DataFrame(
        {
            "row_id": [f"va_{i}" for i in range(6)],
            "sequence": [_random_dna(rng, 40) for _ in range(6)],
            "feat_id": ["f0", "f0", "f1", "f1", "f2", "f2"],
            "sense": ["+", "+", "+", "+", "-", "-"],
            "variant_id": ["v0", "v0", "v1", "v1", None, None],
            "allele_role": ["ref", "alt", "ref", "alt", None, None],
            # Sense rows near 1.5 -> small RMSE; antisense rows far from 1.5 -> large RMSE
            # Allelic deltas are +4.0 and -6.0 -> delta RMSE = sqrt((16 + 36) / 2) = sqrt(26)
            "target": [-0.5, 3.5, 4.5, -1.5, 11.5, -8.5],
        }
    )
    train_p = sandbox_tmp_dir / "tr.parquet"
    val_p = sandbox_tmp_dir / "va.parquet"
    train_df.to_parquet(train_p, index=False)
    val_df.to_parquet(val_p, index=False)
    prepared = TASK.prepare_dataset(
        DatasetBundle(train_path=train_p, val_path=val_p),
        public_dir=sandbox_tmp_dir / "pub",
        sealed_dir=sandbox_tmp_dir / "sealed",
        seed=2,
    )

    tr_all = TASK.compute_trivial_floor(prepared, primary_metric="fragment_all.rmse")
    tr_sense = TASK.compute_trivial_floor(prepared, primary_metric="fragment_sense.rmse")
    tr_anti = TASK.compute_trivial_floor(prepared, primary_metric="fragment_antisense.rmse")
    tr_delta = TASK.compute_trivial_floor(prepared, primary_metric="allelic_delta.rmse")
    tr_r2 = TASK.compute_trivial_floor(prepared, primary_metric="fragment_all.r2")

    assert tr_sense["primary_score"] == pytest.approx(np.sqrt(26.0 / 4.0))
    assert tr_anti["primary_score"] == pytest.approx(10.0)
    assert tr_sense["primary_score"] != pytest.approx(tr_all["primary_score"])
    assert tr_delta["primary_score"] == pytest.approx(np.sqrt(26.0))
    assert tr_r2["primary_score"] == pytest.approx(
        r2_score(val_df["target"].to_numpy(), np.full(6, 1.5))
    )


def test_calibration_primary_metrics_lookup_in_evaluate_and_trivial_floor(
    sandbox_tmp_dir: Path,
) -> None:
    rng = np.random.default_rng(77)
    n_train, n_val = 20, 40
    train_df = pd.DataFrame(
        {
            "row_id": [f"tr_{i}" for i in range(n_train)],
            "sequence": [_random_dna(rng, 40) for _ in range(n_train)],
            "target": rng.normal(0.0, 1.0, size=n_train),
        }
    )
    y_val = rng.normal(0.0, 1.0, size=n_val)
    val_df = pd.DataFrame(
        {
            "row_id": [f"va_{i}" for i in range(n_val)],
            "sequence": [_random_dna(rng, 40) for _ in range(n_val)],
            "target": y_val,
        }
    )
    train_p = sandbox_tmp_dir / "cal_tr.parquet"
    val_p = sandbox_tmp_dir / "cal_va.parquet"
    train_df.to_parquet(train_p, index=False)
    val_df.to_parquet(val_p, index=False)

    prepared = TASK.prepare_dataset(
        DatasetBundle(train_path=train_p, val_path=val_p),
        public_dir=sandbox_tmp_dir / "cal_pub",
        sealed_dir=sandbox_tmp_dir / "cal_sealed",
        seed=11,
    )
    val_labels = pd.read_parquet(prepared.val_labels_path)
    preds_df = pd.DataFrame(
        {
            "row_id": val_labels["row_id"],
            "target": val_labels["target"].to_numpy(dtype=np.float64) + 0.35,
        }
    )
    preds_p = sandbox_tmp_dir / "cal_preds.parquet"
    preds_df.to_parquet(preds_p, index=False)

    for metric_name, stat_key in (
        ("calibration.mean_abs_bin_bias", "mean_abs_bin_bias"),
        ("calibration.max_abs_bin_bias", "max_abs_bin_bias"),
    ):
        triv = TASK.compute_trivial_floor(prepared, primary_metric=metric_name)
        assert triv["higher_is_better"] is False
        assert triv["primary_score"] is not None and triv["primary_score"] > 0.0

        rep = TASK.evaluate(
            prepared,
            preds_p,
            primary_metric=metric_name,
            trivial_score=triv["primary_score"],
            reference_score=0.0,
            n_resamples=100,
            seed=7,
        )
        assert rep.higher_is_better is False
        assert rep.primary_score is not None
        assert rep.primary_score == pytest.approx(rep.calibration[stat_key])
        assert rep.primary_score == pytest.approx(0.35, abs=1e-6)
        assert rep.sbs_score is not None


def test_ood_configurable_group_cols_composite_keys_role_wt_delta_and_custom_suites(
    sandbox_tmp_dir: Path,
) -> None:
    rng = np.random.default_rng(123)
    raw_dir = sandbox_tmp_dir / "ood_general"
    raw_dir.mkdir(parents=True, exist_ok=True)

    train_df = pd.DataFrame(
        {
            "row_id": [f"tr_{i}" for i in range(16)],
            "sequence": [_random_dna(rng, 60) for _ in range(16)],
            "Log2RPM_K562": rng.normal(2.0, 1.0, size=16),
        }
    )
    val_df = pd.DataFrame(
        {
            "row_id": [f"va_{i}" for i in range(12)],
            "sequence": [_random_dna(rng, 60) for _ in range(12)],
            "Log2RPM_K562": rng.normal(2.0, 1.0, size=12),
        }
    )

    # 1. ISM with custom group column `promoter` + role column `seq_type` (WT/MUT/RND)
    ism_rows: list[dict[str, Any]] = []
    for pid, wt_y in (("CXCR4", 4.0), ("LDLR", 3.0)):
        ism_rows.append(
            {
                "row_id": f"{pid}_wt",
                "promoter": pid,
                "seq_type": "WT",
                "sequence": _random_dna(rng, 60),
                "Log2RPM_K562": wt_y,
            }
        )
        for j, delta in enumerate((-2.0, -1.0, -0.5, 0.25, 0.75)):
            ism_rows.append(
                {
                    "row_id": f"{pid}_m{j}",
                    "promoter": pid,
                    "seq_type": "MUT",
                    "sequence": _random_dna(rng, 60),
                    "Log2RPM_K562": wt_y + delta,
                }
            )
        # RND control rows should not distort per-promoter WT-subtracted mutagenesis metrics
        ism_rows.append(
            {
                "row_id": f"{pid}_rnd",
                "promoter": pid,
                "seq_type": "RND",
                "sequence": _random_dna(rng, 60),
                "Log2RPM_K562": -5.0,
            }
        )
    ism_df = pd.DataFrame(ism_rows)

    # 2. Motif grammar with composite group `promoter+inserted_motif` and empty control rows
    mg_df = pd.DataFrame(
        {
            "row_id": [f"mg_{i}" for i in range(12)],
            "promoter": ["promA"] * 5 + ["promB"] * 5 + ["promA", "promB"],
            "inserted_motif": ["SP1"] * 5 + ["NRF1"] * 5 + ["", None],
            "sequence": [_random_dna(rng, 60) for _ in range(12)],
            "Log2RPM_K562": [0.1, 0.4, 0.8, 1.2, 1.6, 2.0, 2.3, 2.7, 3.1, 3.5, 0.0, 0.2],
        }
    )

    # 3. Synthetic with custom bucket column `library`
    syn_df = pd.DataFrame(
        {
            "row_id": [f"sy_{i}" for i in range(10)],
            "library": ["short_70bp"] * 5 + ["long_232bp"] * 5,
            "sequence": [_random_dna(rng, 70 if i < 5 else 232) for i in range(10)],
            "Log2RPM_K562": [0.1, 0.5, 1.0, 1.5, 2.0, -np.inf, 0.2, 0.9, 1.8, 2.4],
        }
    )

    # 4. Custom grouped OOD suite + custom flat OOD suite
    custom_grouped_df = pd.DataFrame(
        {
            "row_id": [f"cg_{i}" for i in range(10)],
            "locus": ["enh1"] * 5 + ["enh2"] * 5,
            "sequence": [_random_dna(rng, 60) for _ in range(10)],
            "Log2RPM_K562": [0.2, 0.6, 1.0, 1.4, 1.8, 1.0, 1.5, 2.0, 2.5, 3.0],
        }
    )
    custom_flat_df = pd.DataFrame(
        {
            "row_id": [f"cf_{i}" for i in range(8)],
            "sequence": [_random_dna(rng, 60) for _ in range(8)],
            "Log2RPM_K562": [0.1, 0.3, 0.6, 1.0, 1.4, 1.9, 2.5, 3.2],
        }
    )

    train_p = raw_dir / "train.parquet"
    val_p = raw_dir / "val.parquet"
    ism_p = raw_dir / "ism.tsv"
    mg_p = raw_dir / "motif.tsv"
    syn_p = raw_dir / "synth.tsv"
    cg_p = raw_dir / "enhancers_grouped.tsv"
    cf_p = raw_dir / "enhancers_flat.tsv"
    train_df.to_parquet(train_p, index=False)
    val_df.to_parquet(val_p, index=False)
    ism_df.to_csv(ism_p, sep="\t", index=False)
    mg_df.to_csv(mg_p, sep="\t", index=False)
    syn_df.to_csv(syn_p, sep="\t", index=False)
    custom_grouped_df.to_csv(cg_p, sep="\t", index=False)
    custom_flat_df.to_csv(cf_p, sep="\t", index=False)

    # Missing configured group column must fail closed during prepare_dataset
    with pytest.raises(ValueError, match="nonexistent_col"):
        TASK.prepare_dataset(
            DatasetBundle(
                train_path=train_p,
                val_path=val_p,
                ood_paths={"synthetic": syn_p},
                task_config={"ood_group_cols": {"synthetic": "nonexistent_col"}},
            ),
            public_dir=sandbox_tmp_dir / "pub_bad_grp",
            sealed_dir=sandbox_tmp_dir / "sealed_bad_grp",
            seed=9,
        )

    # Missing configured role column must fail closed during prepare_dataset
    with pytest.raises(ValueError, match="missing_role"):
        TASK.prepare_dataset(
            DatasetBundle(
                train_path=train_p,
                val_path=val_p,
                ood_paths={"ism": ism_p},
                task_config={
                    "ood_group_cols": {"ism": "promoter"},
                    "ood_role_cols": {"ism": "missing_role"},
                },
            ),
            public_dir=sandbox_tmp_dir / "pub_bad_role",
            sealed_dir=sandbox_tmp_dir / "sealed_bad_role",
            seed=9,
        )

    prepared = TASK.prepare_dataset(
        DatasetBundle(
            train_path=train_p,
            val_path=val_p,
            ood_paths={
                "ism": ism_p,
                "motif_grammar": mg_p,
                "synthetic": syn_p,
                "enhancers_grouped": cg_p,
                "enhancers_flat": cf_p,
            },
            task_config={
                "ood_group_cols": {
                    "ism": "promoter",
                    "motif_grammar": "promoter+inserted_motif",
                    "synthetic": "library",
                    "enhancers_grouped": "locus",
                },
                "ood_role_cols": {"ism": "seq_type"},
            },
        ),
        public_dir=sandbox_tmp_dir / "pub_gen",
        sealed_dir=sandbox_tmp_dir / "sealed_gen",
        seed=9,
    )

    # Build predictions: for ISM add a promoter-specific constant offset (+5.0 for CXCR4,
    # -3.0 for LDLR) and wildly wrong RND preds to prove WT-delta subtraction & RND filtering!
    ism_pred_map: dict[str, float] = {}
    for row in ism_df.itertuples(index=False):
        offset = 5.0 if row.promoter == "CXCR4" else -3.0
        if row.seq_type == "RND":
            ism_pred_map[str(row.row_id)] = 99.0
        else:
            ism_pred_map[str(row.row_id)] = float(row.Log2RPM_K562) + offset

    ood_preds: dict[str, Path] = {}
    ism_in = pd.read_parquet(prepared.ood_inputs_paths["ism"])
    ism_pred_p = sandbox_tmp_dir / "gen_ism_preds.parquet"
    pd.DataFrame(
        {
            "row_id": ism_in["row_id"],
            "Log2RPM_K562": [ism_pred_map[rid] for rid in ism_in["row_id"]],
        }
    ).to_parquet(ism_pred_p, index=False)
    ood_preds["ism"] = ism_pred_p

    for suite, raw_df in (
        ("motif_grammar", mg_df),
        ("synthetic", syn_df),
        ("enhancers_grouped", custom_grouped_df),
        ("enhancers_flat", custom_flat_df),
    ):
        s_in = pd.read_parquet(prepared.ood_inputs_paths[suite])
        s_map = dict(zip(raw_df["row_id"], raw_df["Log2RPM_K562"], strict=True))
        out_p = sandbox_tmp_dir / f"gen_{suite}_preds.parquet"
        vals = [
            -10.0 if np.isneginf(s_map[rid]) else float(s_map[rid]) * 0.95 + 0.05
            for rid in s_in["row_id"]
        ]
        pd.DataFrame({"row_id": s_in["row_id"], "Log2RPM_K562": vals}).to_parquet(
            out_p, index=False
        )
        ood_preds[suite] = out_p

    res = TASK.evaluate_ood(prepared, ood_preds)

    # ISM: WT-subtracted MUT deltas cancel the per-promoter constant offset and exclude RND rows
    assert res["ism"]["n_promoters"] == 2
    assert res["ism"]["role_mode"] == "wt_delta"
    assert res["ism"]["per_promoter_mean_pearson_r"] == pytest.approx(1.0, abs=1e-6)
    assert res["ism"]["per_promoter"]["CXCR4"]["n_rows"] == 5
    assert res["ism"]["per_promoter"]["CXCR4"]["rmse"] == pytest.approx(0.0, abs=1e-6)
    assert res["ism"]["per_promoter"]["LDLR"]["rmse"] == pytest.approx(0.0, abs=1e-6)

    # Motif grammar: composite key promoter::inserted_motif, skipping empty/NaN control rows
    assert res["motif_grammar"]["n_profiles"] == 2
    assert set(res["motif_grammar"]["per_profile"].keys()) == {"promA::SP1", "promB::NRF1"}
    assert res["motif_grammar"]["per_profile_mean_pearson_r"] == pytest.approx(1.0, abs=1e-6)
    assert res["motif_grammar"]["n_rows"] == 12

    # Synthetic: custom `library` bucket column with -inf preserved via spearman_inf_safe
    assert res["synthetic"]["n_buckets"] == 2
    assert set(res["synthetic"]["per_bucket"].keys()) == {"short_70bp", "long_232bp"}
    assert res["synthetic"]["per_bucket"]["long_232bp"]["spearman_inf_safe"] == pytest.approx(
        1.0, abs=1e-6
    )

    # Custom grouped OOD suite
    assert res["enhancers_grouped"]["suite"] == "enhancers_grouped"
    assert res["enhancers_grouped"]["n_groups"] == 2
    assert set(res["enhancers_grouped"]["per_group"].keys()) == {"enh1", "enh2"}
    assert res["enhancers_grouped"]["per_group_mean_pearson_r"] == pytest.approx(1.0, abs=1e-6)
    assert res["enhancers_grouped"]["overall_pearson_r"] == pytest.approx(1.0, abs=1e-6)

    # Custom flat OOD suite (no group col)
    assert res["enhancers_flat"]["suite"] == "enhancers_flat"
    assert res["enhancers_flat"]["n_rows"] == 8
    assert res["enhancers_flat"]["overall_pearson_r"] == pytest.approx(1.0, abs=1e-6)
    assert res["enhancers_flat"]["overall_spearman_inf_safe"] == pytest.approx(1.0, abs=1e-6)
    assert res["enhancers_flat"]["overall_mae"] is not None
    assert res["enhancers_flat"]["overall_r2"] is not None


def test_streaming_minhash_matches_reference_signatures_and_flags_exact_homologs() -> None:
    from weave.tasks.seq2function.splits import (
        _batch_minhash_signatures,
        _find_minhash_homologs,
        _minhash_signature,
        canonical_kmers,
        forward_kmers,
        strip_n_bases,
    )

    rng = np.random.default_rng(2026)
    seqs = [
        "NNN" + _random_dna(rng, 180) + "nnUacgt",
        _random_dna(rng, 60),
        "ACG",  # shorter than k=11 -> empty signature
        "NNNNNNNNNNNN",  # zero ACGT bases -> empty signature
        _random_dna(rng, 250),
    ]
    assert strip_n_bases("nnAcgTu!@#") == "ACGTT"

    for k in (11, 15):
        for num_perm in (64, 128):
            for strand_aware in (False, True):
                cleaned = [strip_n_bases(s) for s in seqs]
                sigs, valid_mask = _batch_minhash_signatures(
                    cleaned, k=k, num_perm=num_perm, strand_aware=strand_aware
                )
                assert sigs.shape == (len(seqs), num_perm)
                for idx, s in enumerate(seqs):
                    kms = forward_kmers(s, k) if strand_aware else canonical_kmers(s, k)
                    ref = _minhash_signature(kms, num_perm)
                    if ref.size == 0:
                        assert not valid_mask[idx]
                    else:
                        assert valid_mask[idx]
                        assert np.array_equal(sigs[idx], ref)

    # Verify both index orientations (len(train) > len(val) and len(val) > len(train)),
    # multi-chunk streaming, and band_size=1 (threshold < 0.35) vs band_size=2 (threshold=0.5).
    base_core = _random_dna(rng, 180)
    homolog_core = base_core[:-4] + ("A" if base_core[-4] != "A" else "C") + base_core[-3:]
    train_seqs = [_random_dna(rng, 180) for _ in range(40)] + [base_core, base_core]
    val_seqs = [_random_dna(rng, 180) for _ in range(10)] + [homolog_core]
    train_ids = [f"tr_{i}" for i in range(len(train_seqs))]
    val_ids = [f"va_{i}" for i in range(len(val_seqs))]

    res_tv = _find_minhash_homologs(
        train_ids, train_seqs, val_ids, val_seqs, k=11, threshold=0.5, num_perm=128, chunk_size=12
    )
    assert res_tv["n_flagged_pairs"] == 2
    assert res_tv["max_jaccard"] > 0.85

    # Swap sizes so val > train (indexes train, streams val) and test threshold=0.25 (band_size=1)
    res_vt = _find_minhash_homologs(
        val_ids, val_seqs, train_ids, train_seqs, k=11, threshold=0.25, num_perm=128, chunk_size=12
    )
    assert res_vt["n_flagged_pairs"] == 2
    assert res_vt["max_jaccard"] > 0.85


def test_audit_splits_strand_aware_warns_on_rc_but_fails_on_forward_exact_and_homology(
    sandbox_tmp_dir: Path,
) -> None:
    rng = np.random.default_rng(707)

    def _prep_pair(name: str, tr_rows: list[dict[str, Any]], va_rows: list[dict[str, Any]]) -> Any:
        d = sandbox_tmp_dir / f"sa_{name}"
        d.mkdir(parents=True, exist_ok=True)
        tp = d / "train.parquet"
        vp = d / "val.parquet"
        pd.DataFrame(tr_rows).to_parquet(tp, index=False)
        pd.DataFrame(va_rows).to_parquet(vp, index=False)
        return TASK.prepare_dataset(
            DatasetBundle(train_path=tp, val_path=vp),
            public_dir=d / "pub",
            sealed_dir=d / "sealed",
            seed=7,
        )

    s_rc = _random_dna(rng, 160)
    rc_prep = _prep_pair(
        "rc_only",
        [{"row_id": "t0", "sequence": s_rc, "feat_id": "g1", "chrom": "chr1", "target": 1.0}],
        [
            {
                "row_id": "v0",
                "sequence": _revcomp(s_rc),
                "feat_id": "g2",
                "chrom": "chr2",
                "target": 2.0,
            }
        ],
    )
    # Default (strand_aware=False) fails closed on RC overlap + canonical MinHash
    strict_res = TASK.audit_splits(rc_prep)
    assert strict_res.ok is False
    assert any("rc_sequence_overlap" in err for err in strict_res.errors)

    # strand_aware=True allows RC-only overlap with an explicit warning and no forward homology err
    sa_res = TASK.audit_splits(rc_prep, task_config={"strand_aware": True})
    assert sa_res.ok is True, sa_res.errors
    assert sa_res.checks["rc_sequence_overlap"]["strand_aware"] is True
    assert sa_res.checks["minhash_homology"]["strand_aware"] is True
    assert sa_res.checks["minhash_homology"]["n_flagged_pairs"] == 0
    assert any("rc_sequence_overlap" in w for w in sa_res.warnings)

    # Forward exact overlap STILL fails closed under strand_aware=True
    exact_prep = _prep_pair(
        "fwd_exact",
        [{"row_id": "t0", "sequence": s_rc, "feat_id": "g1", "chrom": "chr1", "target": 1.0}],
        [{"row_id": "v0", "sequence": s_rc, "feat_id": "g2", "chrom": "chr2", "target": 2.0}],
    )
    exact_res = TASK.audit_splits(exact_prep, task_config={"strand_aware": True})
    assert exact_res.ok is False
    assert any("exact_sequence_overlap" in err for err in exact_res.errors)

    # Forward near-duplicate STILL fails closed under strand_aware=True
    mut_fwd = s_rc[:-3] + ("A" if s_rc[-3] != "A" else "G") + s_rc[-2:]
    hom_prep = _prep_pair(
        "fwd_hom",
        [{"row_id": "t0", "sequence": s_rc, "feat_id": "g1", "chrom": "chr1", "target": 1.0}],
        [{"row_id": "v0", "sequence": mut_fwd, "feat_id": "g2", "chrom": "chr2", "target": 2.0}],
    )
    hom_res = TASK.audit_splits(hom_prep, task_config={"strand_aware": True})
    assert hom_res.ok is False
    assert any("minhash_homology" in err for err in hom_res.errors)


def test_clean_seq2function_splits_removes_leaky_train_rows_and_passes_strict_audit(
    sandbox_tmp_dir: Path,
) -> None:
    from weave.tasks.seq2function.splits import clean_seq2function_splits

    rng = np.random.default_rng(909)
    d = sandbox_tmp_dir / "clean_splits"
    d.mkdir(parents=True, exist_ok=True)

    val_s0 = _random_dna(rng, 160)
    val_s1 = _random_dna(rng, 160)
    val_s2 = _random_dna(rng, 160)
    hom_s2 = val_s2[:-4] + ("A" if val_s2[-4] != "A" else "T") + val_s2[-3:]

    val_df = pd.DataFrame(
        {
            "row_id": ["v0", "v1", "v2"],
            "sequence": [val_s0, val_s1, val_s2],
            "feat_id": ["fv0", "fv1", "fv2"],
            "chrom": ["chr2", "chr2", "chr2"],
            "target": [1.0, 2.0, 3.0],
        }
    )
    train_df = pd.DataFrame(
        {
            "row_id": ["t_clean1", "t_clean2", "t_exact", "t_rc", "t_grp", "t_chr", "t_hom"],
            "sequence": [
                _random_dna(rng, 160),
                _random_dna(rng, 160),
                val_s0,  # exact match
                _revcomp(val_s1),  # RC match
                _random_dna(rng, 160),  # shared feat_id
                _random_dna(rng, 160),  # shared chrom
                hom_s2,  # MinHash homolog
            ],
            "feat_id": ["ft0", "ft1", "ft2", "ft3", "fv0", "ft5", "ft6"],
            "chrom": ["chr1", "chr1", "chr1", "chr1", "chr1", "chr2", "chr1"],
            "target": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7],
        }
    )
    val_p = d / "val.parquet"
    train_p = d / "train.parquet"
    val_df.to_parquet(val_p, index=False)
    train_df.to_parquet(train_p, index=False)

    # 1. Strict clean (strand_aware=False): drops exact, RC, group, chrom, and homology rows
    out_strict = d / "train_clean_strict.parquet"
    man_strict = d / "clean_strict.json"
    rep_strict = clean_seq2function_splits(
        train_p,
        val_p,
        out_strict,
        homology_threshold=0.5,
        manifest_path=man_strict,
    )
    assert rep_strict.n_train_before == 7
    assert rep_strict.n_train_after == 2
    assert rep_strict.dropped_total == 5
    assert rep_strict.dropped_exact == 1
    assert rep_strict.dropped_rc == 1
    assert rep_strict.dropped_group == 1
    assert rep_strict.dropped_chrom == 1
    assert rep_strict.dropped_homology == 1
    assert man_strict.is_file()
    cleaned_strict_df = pd.read_parquet(out_strict)
    assert set(cleaned_strict_df["row_id"].tolist()) == {"t_clean1", "t_clean2"}

    # Strict audit on cleaned train vs untouched val MUST pass
    prep_strict = TASK.prepare_dataset(
        DatasetBundle(train_path=out_strict, val_path=val_p),
        public_dir=d / "pub_strict",
        sealed_dir=d / "sealed_strict",
        seed=1,
    )
    audit_strict = TASK.audit_splits(prep_strict, homology_threshold=0.5)
    assert audit_strict.ok is True, audit_strict.errors

    # 2. Strand-aware clean: preserves t_rc while dropping exact, group, chrom, and forward homolog
    out_sa = d / "train_clean_sa.tsv.gz"
    rep_sa = clean_seq2function_splits(
        train_p,
        val_p,
        out_sa,
        task_config={"strand_aware": True},
        homology_threshold=0.5,
    )
    assert rep_sa.n_train_after == 3
    assert rep_sa.dropped_rc == 0
    cleaned_sa_df = pd.read_csv(out_sa, sep="\t")
    assert set(cleaned_sa_df["row_id"].tolist()) == {"t_clean1", "t_clean2", "t_rc"}

    prep_sa = TASK.prepare_dataset(
        DatasetBundle(
            train_path=out_sa, val_path=val_p, task_config={"strand_aware": True}
        ),
        public_dir=d / "pub_sa",
        sealed_dir=d / "sealed_sa",
        seed=1,
    )
    audit_sa = TASK.audit_splits(
        prep_sa, task_config={"strand_aware": True}, homology_threshold=0.5
    )
    assert audit_sa.ok is True, audit_sa.errors
