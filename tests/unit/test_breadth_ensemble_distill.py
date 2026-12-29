"""Unit and real Zone 3 `bwrap` tests for Additions 1 & 2 (Ensembling + Distillation)."""

from __future__ import annotations

import hashlib
import json
import math
import os
import stat
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from weave.lab.db import GlobalLeaseDB, LabDB
from weave.lab.distill import (
    DistillError,
    TeacherDistillManifest,
    load_teacher_manifest,
    materialize_teacher_targets,
)
from weave.lab.diversity import build_streaming_error_signature, save_error_signature
from weave.lab.ensemble import (
    EnsembleError,
    build_diversity_ensemble,
    compute_weighted_predictions,
    load_ensemble_spec,
)
from weave.lab.grader import BlindedGrader, EvalRequest, GraderError
from weave.lab.leases import LeaseManager
from weave.lab.ledger import LedgerStore
from weave.lab.workspace import WorkspaceManager
from weave.paths import LabPaths, SymlinkViolationError, atomic_write_text
from weave.sandbox import BwrapSandbox
from weave.tasks.base import DatasetBundle, PreparedSplitFiles
from weave.tasks.seq2function import TASK as SEQ2FUNC_TASK
from weave.tasks.seq2initiation import TASK as SEQ2INIT_TASK
from weave.tasks.stats import pearson_r, rmse
from weave.types import (
    CampaignPolicy,
    EvalReceipt,
    FeedbackMode,
    TargetKind,
)

_BWRAP_AVAILABLE = BwrapSandbox(use_cgroups=False).is_available()


def _write_policy(paths: LabPaths, policy: CampaignPolicy) -> None:
    paths.ensure_dirs()
    atomic_write_text(paths.policy_path, policy.model_dump_json(indent=2) + "\n", mode=0o600)
    atomic_write_text(
        paths.policy_sha256_path,
        f"{policy.canonical_sha256()}  policy.json\n",
        mode=0o600,
    )


def _make_synthetic_seq2func_lab(
    base_dir: Path,
    *,
    lab_id: str = "ens-s2f",
    primary_metric: str = "fragment_all.pearson_r",
    higher_is_better: bool = True,
    n_rows: int = 120,
    n_groups: int = 24,
    seed: int = 123,
) -> tuple[LabPaths, CampaignPolicy, PreparedSplitFiles, pd.DataFrame]:
    paths = LabPaths.for_lab(lab_id, weave_home=base_dir / ".weave")
    paths.ensure_dirs()
    policy = CampaignPolicy(
        lab_id=lab_id,
        task_name="seq2function",
        primary_metric=primary_metric,
        feedback_mode=FeedbackMode.FULL,
    )
    _write_policy(paths, policy)

    rng = np.random.default_rng(seed)
    alphabet = np.array(list("ACGT"))
    seqs = ["".join(rng.choice(alphabet, size=24).tolist()) for _ in range(n_rows)]
    row_ids = [f"v{i:04d}" for i in range(n_rows)]
    groups = [f"feat_{i % n_groups:02d}" for i in range(n_rows)]
    y_true = np.sin(np.linspace(0.0, 6.0 * math.pi, n_rows)) + 0.4 * rng.normal(size=n_rows)

    data_dir = paths.lab_home / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    train_path = data_dir / "train.parquet"
    val_labels_path = paths.sealed_dir / "val_labels.parquet"
    val_inputs_path = paths.sealed_dir / "val_inputs_unlabeled.parquet"
    example_sub_path = data_dir / "example_submission.parquet"
    perm_path = paths.sealed_dir / "val_row_permutation.npy"

    val_df = pd.DataFrame(
        {
            "row_id": row_ids,
            "sequence": seqs,
            "feat_id": groups,
            "y": y_true.astype(np.float64),
        }
    )
    val_df.to_parquet(val_labels_path, index=False)
    train_df = val_df.copy()
    train_df["row_id"] = [f"t{i:04d}" for i in range(n_rows)]
    train_df.to_parquet(train_path, index=False)

    perm = rng.permutation(n_rows).astype(np.int64)
    np.save(perm_path, perm)
    val_df.iloc[perm].drop(columns=["y"]).reset_index(drop=True).to_parquet(
        val_inputs_path, index=False
    )
    pd.DataFrame({"row_id": [row_ids[int(i)] for i in perm], "y": np.zeros(n_rows)}).to_parquet(
        example_sub_path, index=False
    )

    prepared = PreparedSplitFiles(
        task_name="seq2function",
        target_kind=TargetKind.SCALAR,
        id_column="row_id",
        target_columns=["y"],
        feature_columns=["sequence", "feat_id"],
        train_path=train_path,
        val_inputs_path=val_inputs_path,
        val_labels_path=val_labels_path,
        val_permutation_path=perm_path,
        example_submission_path=example_sub_path,
        n_train=n_rows,
        n_val=n_rows,
        dataset_sha256="a" * 64,
        metadata={"column_mapping": {"seq_col": "sequence", "group_col": "feat_id"}},
    )
    atomic_write_text(
        paths.sealed_dir / "prepared_splits.json",
        prepared.model_dump_json(indent=2) + "\n",
        mode=0o600,
    )
    with LabDB(paths.db_path) as db:
        db.set_meta("prepared_splits", prepared.model_dump(mode="json"))

    _ = higher_is_better
    return paths, policy, prepared, val_df


def _archive_synthetic_eval(
    paths: LabPaths,
    *,
    eval_id: int,
    lab_id: str,
    val_df: pd.DataFrame,
    y_pred: np.ndarray,
    primary_metric: str = "fragment_all.pearson_r",
    higher_is_better: bool = True,
    branch_id: str | None = None,
    phase: str = "research",
    infer_s: float = 1.0,
    ckpt_mb: float = 5.0,
    audit_flags: list[str] | None = None,
) -> EvalReceipt:
    ev_dir = paths.archive_dir / f"eval_{eval_id:04d}"
    ev_dir.mkdir(parents=True, exist_ok=True)
    preds_path = ev_dir / "val_preds_unpermuted.parquet"
    pd.DataFrame(
        {"row_id": val_df["row_id"].tolist(), "y": np.asarray(y_pred, dtype=np.float64)}
    ).to_parquet(preds_path, index=False)

    y_true = val_df["y"].to_numpy(dtype=np.float64)
    sig = build_streaming_error_signature(y_true, y_pred)
    save_error_signature(ev_dir / "error_signature.npz", sig)

    score = (
        rmse(y_true, y_pred) if primary_metric.endswith("rmse") else pearson_r(y_true, y_pred)
    )

    rec = EvalReceipt(
        eval_id=eval_id,
        lab_id=lab_id,
        branch_id=branch_id,
        round_id=1,
        phase="baseline" if phase == "baseline" else "research",
        primary_metric=primary_metric,
        higher_is_better=higher_is_better,
        primary_score=score,
        feedback_mode=FeedbackMode.FULL,
        redacted=False,
        infer_s=infer_s,
        ckpt_mb=ckpt_mb,
        git_commit=f"{eval_id:040x}",
        code_tree_sha256="c" * 64,
        checkpoint_sha256="d" * 64,
        audit_flags=list(audit_flags or []),
    )
    with LabDB(paths.db_path) as db:
        db.insert_eval(rec)
    return rec


# ---------------------------------------------------------------------------
# Addition 1: Diversity Ensembling unit tests
# ---------------------------------------------------------------------------


def test_build_diversity_ensemble_caruana_simplex_equal_seq2function(tmp_path: Path) -> None:
    paths, policy, _prepared, val_df = _make_synthetic_seq2func_lab(tmp_path, n_rows=120)
    y_true = val_df["y"].to_numpy(dtype=np.float64)
    rng = np.random.default_rng(7)

    # Construct genuinely complementary models with anti-correlated / orthogonal errors
    err_a = rng.normal(0.0, 0.75, size=len(y_true))
    err_b = rng.normal(0.0, 0.35, size=len(y_true))
    err_c = rng.normal(0.0, 0.70, size=len(y_true))

    pred_m1 = y_true + err_a
    pred_m2 = y_true - 0.9 * err_a + err_b
    pred_m3 = y_true + err_c
    pred_noise = rng.normal(0.0, 1.5, size=len(y_true))
    pred_illegal = y_true + 0.01 * rng.normal(size=len(y_true))  # near-perfect, violates limits

    r1 = _archive_synthetic_eval(
        paths, eval_id=1, lab_id=policy.lab_id, val_df=val_df, y_pred=pred_m1,
        branch_id="b_cnn", infer_s=1.2, ckpt_mb=8.0,
    )
    r2 = _archive_synthetic_eval(
        paths, eval_id=2, lab_id=policy.lab_id, val_df=val_df, y_pred=pred_m2,
        branch_id="b_trans", infer_s=2.5, ckpt_mb=15.0,
    )
    _archive_synthetic_eval(
        paths, eval_id=3, lab_id=policy.lab_id, val_df=val_df, y_pred=pred_m3,
        branch_id="b_hyena", infer_s=1.8, ckpt_mb=12.0,
    )
    _archive_synthetic_eval(
        paths, eval_id=4, lab_id=policy.lab_id, val_df=val_df, y_pred=pred_noise,
        branch_id="b_noise", infer_s=0.5, ckpt_mb=2.0,
    )
    _archive_synthetic_eval(
        paths, eval_id=5, lab_id=policy.lab_id, val_df=val_df, y_pred=pred_illegal,
        branch_id="b_viol", infer_s=99.0, ckpt_mb=500.0,
        audit_flags=["limit_exceeded:max_infer_s"],
    )
    _archive_synthetic_eval(
        paths, eval_id=6, lab_id=policy.lab_id, val_df=val_df, y_pred=y_true,
        branch_id="b_base", phase="baseline", infer_s=0.1, ckpt_mb=1.0,
    )

    assert r1.primary_score is not None and r2.primary_score is not None

    for method in ("caruana", "simplex", "equal"):
        spec = build_diversity_ensemble(
            paths,
            method=method,
            max_members=3,
            n_cv_folds=5,
            ensemble_id=f"test-{method}",
            seed=42,
        )
        assert spec.method == method
        assert spec.lab_id == policy.lab_id
        assert spec.task_name == "seq2function"
        assert spec.higher_is_better is True
        assert 2 <= len(spec.members) <= 3

        member_ids = [m.eval_id for m in spec.members]
        # Limit violator (#5) and baseline (#6) MUST be excluded by default; noise (#4) excluded!
        assert 5 not in member_ids
        assert 6 not in member_ids
        assert 4 not in member_ids
        assert 1 in member_ids and 2 in member_ids

        # Normalized positive weights summing to 1.0
        w_sum = sum(m.weight for m in spec.members)
        assert w_sum == pytest.approx(1.0, abs=1e-6)
        assert all(m.weight > 0.0 for m in spec.members)
        if method == "equal":
            expected_w = 1.0 / len(spec.members)
            for m in spec.members:
                assert m.weight == pytest.approx(expected_w, abs=1e-9)

        # Ensemble strictly beats every individual eligible model on BOTH OOF CV and full val
        assert spec.best_single_val_score is not None
        assert spec.val_cv_score is not None
        assert spec.val_in_sample_score is not None
        assert spec.val_gain_over_best_single is not None
        assert spec.val_cv_score > spec.best_single_val_score + 0.05
        assert spec.val_in_sample_score > spec.best_single_val_score + 0.05
        assert spec.val_gain_over_best_single > 0.05

        # Anti-correlated error pair drives negative/low pairwise error correlation
        assert spec.mean_pairwise_error_corr is not None
        assert spec.mean_pairwise_error_corr < 0.25

        assert spec.total_infer_s == pytest.approx(sum(m.infer_s for m in spec.members))
        assert spec.total_ckpt_mb == pytest.approx(sum(m.ckpt_mb for m in spec.members))

        # Verify atomic persistence (`0o600`), SHA-256 verification, and `latest.json`
        spec_path = paths.ensembles_dir / f"test-{method}.json"
        latest_path = paths.ensembles_dir / "latest.json"
        assert spec_path.is_file() and latest_path.is_file()
        assert stat.S_IMODE(spec_path.lstat().st_mode) == 0o600
        assert stat.S_IMODE(latest_path.lstat().st_mode) == 0o600

        reloaded_id = load_ensemble_spec(f"test-{method}", paths=paths)
        reloaded_latest = load_ensemble_spec("latest", paths=paths)
        assert reloaded_id == spec
        assert reloaded_latest == spec

    # Explicit opt-in includes limit violator (#5)
    spec_viol = build_diversity_ensemble(
        paths,
        method="caruana",
        max_members=2,
        include_limit_violators=True,
        ensemble_id="test-with-viol",
    )
    assert any(m.eval_id == 5 for m in spec_viol.members)


def test_oof_cv_exposes_overfitting_on_noisy_models(tmp_path: Path) -> None:
    paths, policy, _prepared, val_df = _make_synthetic_seq2func_lab(
        tmp_path, lab_id="overfit-lab", n_rows=32, n_groups=32, seed=99
    )
    y_true = val_df["y"].to_numpy(dtype=np.float64)
    rng = np.random.default_rng(2026)

    # 1 weak signal model + 14 pure random noise models on a tiny 32-row val set
    _archive_synthetic_eval(
        paths, eval_id=1, lab_id=policy.lab_id, val_df=val_df,
        y_pred=0.35 * y_true + rng.normal(0.0, 1.0, size=len(y_true)),
        branch_id="b_weak",
    )
    noise_preds: list[np.ndarray] = []
    for k in range(2, 16):
        p = rng.normal(0.0, 1.0, size=len(y_true))
        noise_preds.append(p)
        _archive_synthetic_eval(
            paths, eval_id=k, lab_id=policy.lab_id, val_df=val_df,
            y_pred=p, branch_id=f"b_n{k}",
        )

    # Compare naive unregularized in-sample OLS fit (heavily overfits 14 noise models on 32 rows)
    X_mat = np.column_stack(noise_preds)
    beta, *_ = np.linalg.lstsq(X_mat, y_true, rcond=None)
    naive_insample_r = pearson_r(y_true, X_mat @ beta)
    assert naive_insample_r is not None and naive_insample_r > 0.55

    # OOF K-fold CV refuses to report inflated overfit skill for pure noise candidates
    spec_noise_only = build_diversity_ensemble(
        paths,
        method="simplex",
        max_members=5,
        eval_ids=list(range(2, 16)),
        n_cv_folds=5,
        ensemble_id="oof-noise-check",
        seed=7,
    )
    assert spec_noise_only.val_cv_score is not None
    assert spec_noise_only.val_in_sample_score is not None
    # OOF CV score on pure noise must stay near zero and far below naive overfit in-sample r!
    assert spec_noise_only.val_cv_score < naive_insample_r - 0.30
    assert spec_noise_only.val_cv_score < 0.35


def test_build_diversity_ensemble_lower_is_better_rmse(tmp_path: Path) -> None:
    paths, policy, _prepared, val_df = _make_synthetic_seq2func_lab(
        tmp_path,
        lab_id="rmse-lab",
        primary_metric="fragment_all.rmse",
        higher_is_better=False,
        n_rows=100,
    )
    y_true = val_df["y"].to_numpy(dtype=np.float64)
    rng = np.random.default_rng(11)
    err = rng.normal(0.0, 0.6, size=len(y_true))

    _archive_synthetic_eval(
        paths, eval_id=1, lab_id=policy.lab_id, val_df=val_df, y_pred=y_true + err,
        primary_metric="fragment_all.rmse", higher_is_better=False, branch_id="b1",
    )
    _archive_synthetic_eval(
        paths, eval_id=2, lab_id=policy.lab_id, val_df=val_df, y_pred=y_true - err,
        primary_metric="fragment_all.rmse", higher_is_better=False, branch_id="b2",
    )

    spec = build_diversity_ensemble(
        paths, method="simplex", max_members=2, n_cv_folds=5, ensemble_id="rmse-ens"
    )
    assert spec.higher_is_better is False
    assert spec.val_cv_score is not None and spec.best_single_val_score is not None
    assert spec.val_cv_score < spec.best_single_val_score - 0.3
    assert spec.val_gain_over_best_single is not None and spec.val_gain_over_best_single > 0.3


def test_compute_weighted_predictions_scalar_and_profile1d(tmp_path: Path) -> None:
    # 1. Scalar Parquet with permuted row_id alignment + multi-target + unit clipping
    p1 = tmp_path / "m1.parquet"
    p2 = tmp_path / "m2.parquet"
    df1 = pd.DataFrame(
        {"row_id": ["r0", "r1", "r2"], "t1": [0.2, 0.8, 1.4], "t2": [-0.5, 0.5, 0.5]}
    )
    df1.to_parquet(p1, index=False)
    df2 = pd.DataFrame(
        {"row_id": ["r2", "r0", "r1"], "t1": [1.0, 0.6, 0.0], "t2": [0.5, 0.5, 0.1]}
    )
    df2.to_parquet(p2, index=False)
    out_pq = tmp_path / "blend.parquet"
    compute_weighted_predictions(
        [(p1, 0.75), (p2, 0.25)],
        out_pq,
        target_kind=TargetKind.SCALAR,
        clip_unit_interval=True,
    )
    df_out = pd.read_parquet(out_pq)
    assert df_out["row_id"].tolist() == ["r0", "r1", "r2"]
    np.testing.assert_allclose(df_out["t1"].to_numpy(), [0.3, 0.6, 1.0], atol=1e-12)
    np.testing.assert_allclose(df_out["t2"].to_numpy(), [0.0, 0.4, 0.5], atol=1e-12)

    # 2. Profile 1D windowed .npz preserving row_id alignment
    npz1 = tmp_path / "prof1.npz"
    npz2 = tmp_path / "prof2.npz"
    arr1 = np.arange(2 * 2 * 4, dtype=np.float32).reshape(2, 2, 4) / 20.0
    arr2_canon = np.full((2, 2, 4), 0.5, dtype=np.float32)
    arr2_canon[1] = 1.5
    np.savez(npz1, row_id=np.array(["w0", "w1"]), preds=arr1)
    # Deliberately reverse row order in npz2
    np.savez(npz2, row_id=np.array(["w1", "w0"]), preds=arr2_canon[::-1])

    out_npz = tmp_path / "blend_win.npz"
    compute_weighted_predictions(
        [(npz1, 0.4), (npz2, 0.6)],
        out_npz,
        target_kind=TargetKind.PROFILE_1D,
        clip_unit_interval=True,
    )
    with np.load(out_npz, allow_pickle=False) as zf:
        assert "preds" in zf.files and "row_id" in zf.files
        assert [str(x) for x in zf["row_id"].tolist()] == ["w0", "w1"]
        expected = np.clip(0.4 * arr1 + 0.6 * arr2_canon, 0.0, 1.0)
        np.testing.assert_allclose(zf["preds"], expected, atol=1e-6)

    # 3. Profile 1D native .npy without row_id
    npy1 = tmp_path / "nat1.npy"
    npy2 = tmp_path / "nat2.npy"
    np.save(npy1, np.array([0.0, 0.4, 0.8], dtype=np.float32))
    np.save(npy2, np.array([0.6, 0.2, 1.2], dtype=np.float32))
    out_npy = tmp_path / "blend_nat.npy"
    compute_weighted_predictions(
        [(npy1, 0.5), (npy2, 0.5)],
        out_npy,
        target_kind=TargetKind.PROFILE_1D,
        clip_unit_interval=True,
    )
    got_npy = np.load(out_npy, allow_pickle=False)
    np.testing.assert_allclose(got_npy, [0.3, 0.3, 1.0], atol=1e-6)


def test_build_diversity_ensemble_seq2initiation_windowed_npz(tmp_path: Path) -> None:
    paths = LabPaths.for_lab("ens-s2i", weave_home=tmp_path / ".weave")
    paths.ensure_dirs()
    policy = CampaignPolicy(
        lab_id="ens-s2i",
        task_name="seq2initiation",
        primary_metric="epic.geom_mean",
        feedback_mode=FeedbackMode.FULL,
        task_config={"preset": "epic"},
    )
    _write_policy(paths, policy)

    rng = np.random.default_rng(42)
    n_win, seq_len = 20, 32
    alphabet = np.array(list("ACGT"))
    tr_seqs = np.array(["".join(rng.choice(alphabet, size=seq_len)) for _ in range(n_win)])
    va_seqs = np.array(["".join(rng.choice(alphabet, size=seq_len)) for _ in range(n_win)])
    tr_targets = np.zeros((n_win, 2, seq_len), dtype=np.float32)
    va_targets = np.zeros((n_win, 2, seq_len), dtype=np.float32)
    # Sparse initiation peaks in [0, 1]
    pos_mask_tr = rng.random(tr_targets.shape) < 0.12
    pos_mask_va = rng.random(va_targets.shape) < 0.12
    tr_targets[pos_mask_tr] = rng.uniform(0.2, 1.0, size=int(pos_mask_tr.sum())).astype(np.float32)
    va_targets[pos_mask_va] = rng.uniform(0.2, 1.0, size=int(pos_mask_va.sum())).astype(np.float32)

    raw_dir = tmp_path / "raw_s2i"
    raw_dir.mkdir()
    np.savez(raw_dir / "train.npz", sequences=tr_seqs, targets=tr_targets)
    np.savez(raw_dir / "val.npz", sequences=va_seqs, targets=va_targets)

    prepared = SEQ2INIT_TASK.prepare_dataset(
        DatasetBundle(
            train_path=raw_dir / "train.npz",
            val_path=raw_dir / "val.npz",
            task_config={"preset": "epic"},
        ),
        public_dir=paths.lab_home / "data",
        sealed_dir=paths.sealed_dir,
        seed=42,
    )
    atomic_write_text(
        paths.sealed_dir / "prepared_splits.json",
        prepared.model_dump_json(indent=2) + "\n",
        mode=0o600,
    )
    with LabDB(paths.db_path) as db:
        db.set_meta("prepared_splits", prepared.model_dump(mode="json"))

    with np.load(prepared.val_labels_path, allow_pickle=False) as zf:
        val_y = np.asarray(zf["targets"], dtype=np.float32)
        val_rids = np.asarray(zf["row_id"])

    noise = rng.normal(0.0, 0.25, size=val_y.shape).astype(np.float32)
    p1 = np.clip(val_y + noise, 0.0, 1.0)
    p2 = np.clip(val_y - noise, 0.0, 1.0)

    for eid, pred_arr, branch in ((1, p1, "b1"), (2, p2, "b2")):
        ev_dir = paths.archive_dir / f"eval_{eid:04d}"
        ev_dir.mkdir(parents=True, exist_ok=True)
        p_path = ev_dir / "val_preds_unpermuted.npz"
        np.savez(p_path, row_id=val_rids, preds=pred_arr)
        rep = SEQ2INIT_TASK.evaluate(
            prepared, p_path, primary_metric="epic.geom_mean", n_resamples=0,
            task_config={"preset": "epic"},
        )
        rec = EvalReceipt(
            eval_id=eid,
            lab_id=policy.lab_id,
            branch_id=branch,
            round_id=1,
            phase="research",
            primary_metric="epic.geom_mean",
            higher_is_better=True,
            primary_score=rep.primary_score,
            infer_s=0.5,
            ckpt_mb=4.0,
        )
        with LabDB(paths.db_path) as db:
            db.insert_eval(rec)

    spec = build_diversity_ensemble(
        paths, method="caruana", max_members=2, n_cv_folds=4, ensemble_id="s2i-ens"
    )
    assert len(spec.members) == 2
    assert spec.val_cv_score is not None and spec.best_single_val_score is not None
    assert spec.val_cv_score > spec.best_single_val_score
    assert spec.val_gain_over_best_single is not None and spec.val_gain_over_best_single > 0.0


def test_ensemble_security_tamper_and_symlink_rejection(tmp_path: Path) -> None:
    paths, policy, _prepared, val_df = _make_synthetic_seq2func_lab(tmp_path, lab_id="sec-ens")
    y_true = val_df["y"].to_numpy(dtype=np.float64)
    _archive_synthetic_eval(paths, eval_id=1, lab_id=policy.lab_id, val_df=val_df, y_pred=y_true)

    spec = build_diversity_ensemble(paths, method="caruana", ensemble_id="valid-ens")
    spec_path = paths.ensembles_dir / "valid-ens.json"

    # 1. Tampering with spec JSON must fail SHA-256 verification
    tampered = json.loads(spec_path.read_text(encoding="utf-8"))
    tampered["val_cv_score"] = 0.999999
    spec_path.write_text(json.dumps(tampered, indent=2) + "\n", encoding="utf-8")
    with pytest.raises(EnsembleError, match="SHA-256"):
        load_ensemble_spec(spec_path)

    # 2. Symlink at latest.json must fail closed
    latest = paths.ensembles_dir / "latest.json"
    latest.unlink()
    os.symlink(spec_path, latest)
    with pytest.raises(SymlinkViolationError):
        load_ensemble_spec("latest", paths=paths)

    # 3. Symlink at val_preds_unpermuted.parquet must fail closed
    real_p = paths.archive_dir / "eval_0001" / "val_preds_unpermuted.parquet"
    moved_p = tmp_path / "external_preds.parquet"
    real_p.rename(moved_p)
    os.symlink(moved_p, real_p)
    with pytest.raises(SymlinkViolationError):
        build_diversity_ensemble(paths, method="caruana", ensemble_id="sym-fail")

    # 4. Path traversal ensemble_id rejected
    with pytest.raises(ValueError, match="Invalid ensemble_id"):
        build_diversity_ensemble(paths, method="caruana", ensemble_id="../escape")
    _ = spec


# ---------------------------------------------------------------------------
# End-to-End Real Zone 3 bwrap: Grader run_sealed_ensemble_test & Distillation
# ---------------------------------------------------------------------------


def _build_gc_at_dataframe(n_rows: int, *, seed: int, prefix: str) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    alphabet = np.array(list("ACGT"))
    seqs: list[str] = []
    ys: list[float] = []
    for _ in range(n_rows):
        seq = "".join(rng.choice(alphabet, size=30).tolist())
        gc = (seq.count("G") + seq.count("C")) / float(len(seq))
        aa_dinuc = seq.count("AA") / float(len(seq))
        cg_dinuc = seq.count("CG") / float(len(seq))
        y = 3.0 * gc + 4.0 * aa_dinuc - 2.0 * cg_dinuc
        seqs.append(seq)
        ys.append(float(y))
    return pd.DataFrame(
        {
            "row_id": [f"{prefix}_{i:04d}" for i in range(n_rows)],
            "sequence": seqs,
            "feat_id": [f"f_{i % 12:02d}" for i in range(n_rows)],
            "y": ys,
        }
    )


_TEACHER_PREDICT_PY = """from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    cfg = json.loads((args.checkpoint / "model.json").read_text(encoding="utf-8"))
    df = pd.read_parquet(args.input)

    # Anti-leakage assertion: input MUST NEVER contain target column 'y'!
    if cfg.get("assert_no_label_col") and "y" in df.columns:
        raise RuntimeError("LEAKAGE: target column 'y' present in unlabeled input!")
    if cfg.get("forbidden_host_path") and Path(cfg["forbidden_host_path"]).exists():
        raise RuntimeError("SANDBOX ESCAPE: host sealed path visible inside Zone 3!")

    w_gc = float(cfg["w_gc"])
    w_aa = float(cfg["w_aa"])
    w_cg = float(cfg["w_cg"])
    bias = float(cfg.get("bias", 0.0))

    preds: list[float] = []
    for seq in df["sequence"].tolist():
        s = str(seq)
        n = float(len(s))
        gc = (s.count("G") + s.count("C")) / n
        aa = s.count("AA") / n
        cg = s.count("CG") / n
        preds.append(w_gc * gc + w_aa * aa + w_cg * cg + bias)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    out_df = pd.DataFrame(
        {"row_id": df["row_id"].tolist(), "y": np.asarray(preds, dtype=np.float64)}
    )
    out_df.to_parquet(args.output, index=False)


if __name__ == "__main__":
    main()
"""


def _setup_real_bwrap_seq2func_lab(
    sandbox_tmp_dir: Path,
    *,
    lab_id: str,
    seed: int = 42,
    forbidden_host_path: str | None = None,
) -> tuple[LabPaths, CampaignPolicy, PreparedSplitFiles, BlindedGrader, LabDB, GlobalLeaseDB]:
    paths = LabPaths.for_lab(lab_id, weave_home=sandbox_tmp_dir / ".weave")
    paths.ensure_dirs(create_worktree=True)

    raw_dir = sandbox_tmp_dir / f"raw_{lab_id}"
    raw_dir.mkdir(parents=True, exist_ok=True)
    tr_df = _build_gc_at_dataframe(60, seed=seed, prefix="tr")
    va_df = _build_gc_at_dataframe(48, seed=seed + 1, prefix="va")
    te_df = _build_gc_at_dataframe(48, seed=seed + 2, prefix="te")
    syn_df = _build_gc_at_dataframe(36, seed=seed + 3, prefix="syn")

    tr_df.to_parquet(raw_dir / "train.parquet", index=False)
    va_df.to_parquet(raw_dir / "val.parquet", index=False)
    te_df.to_parquet(raw_dir / "test.parquet", index=False)
    syn_df.to_parquet(raw_dir / "synthetic.parquet", index=False)

    prepared = SEQ2FUNC_TASK.prepare_dataset(
        DatasetBundle(
            train_path=raw_dir / "train.parquet",
            val_path=raw_dir / "val.parquet",
            test_path=raw_dir / "test.parquet",
            ood_paths={"synthetic": raw_dir / "synthetic.parquet"},
        ),
        public_dir=paths.lab_home / "data",
        sealed_dir=paths.sealed_dir,
        seed=seed,
    )
    atomic_write_text(
        paths.sealed_dir / "prepared_splits.json",
        prepared.model_dump_json(indent=2) + "\n",
        mode=0o600,
    )

    policy = CampaignPolicy(
        lab_id=lab_id,
        task_name="seq2function",
        primary_metric="fragment_all.pearson_r",
        feedback_mode=FeedbackMode.FULL,
        allowed_backends=["local"],
        max_val_evals=10,
        rc_consistency_enabled=False,
    )
    _write_policy(paths, policy)

    db = LabDB(paths.db_path)
    db.set_meta("prepared_splits", prepared.model_dump(mode="json"))
    global_db = GlobalLeaseDB(paths.global_leases_db)
    ledger = LedgerStore(paths, db, FeedbackMode.FULL)
    ws = WorkspaceManager(paths, lab_id=lab_id, db=db)
    ws.init_greenfield({"predict.py": _TEACHER_PREDICT_PY})
    leases = LeaseManager(
        global_db,
        lab_id,
        {},
        max_budget=policy.max_compute_budget,
        reserve_budget=0.0,
        auto_start_reaper=False,
    )
    sandbox = BwrapSandbox(use_cgroups=False)
    grader = BlindedGrader(
        paths,
        policy,
        SEQ2FUNC_TASK,
        sandbox,
        ws,
        ledger,
        leases,
        prepared_splits=prepared,
        n_bootstrap_resamples=0,
    )

    # Archive 2 genuinely complementary models via real Zone 3 bwrap run_val_eval!
    # True formula: 3.0*gc + 4.0*aa - 2.0*cg
    # Model 1 captures gc strongly + misses aa/cg; Model 2 captures aa/cg + misses gc!
    ckpt1_dir = paths.worktree_dir / "ckpt_m1"
    ckpt1_dir.mkdir(parents=True, exist_ok=True)
    ckpt1_cfg: dict[str, Any] = {
        "w_gc": 6.0,
        "w_aa": 0.0,
        "w_cg": 0.0,
        "assert_no_label_col": True,
    }
    if forbidden_host_path is not None:
        ckpt1_cfg["forbidden_host_path"] = forbidden_host_path
    (ckpt1_dir / "model.json").write_text(json.dumps(ckpt1_cfg), encoding="utf-8")
    raw1, _ = grader.run_val_eval(EvalRequest(phase="research", checkpoint="ckpt_m1"))
    assert raw1.eval_id == 1 and raw1.primary_score is not None

    ckpt2_dir = paths.worktree_dir / "ckpt_m2"
    ckpt2_dir.mkdir(parents=True, exist_ok=True)
    ckpt2_cfg: dict[str, Any] = {
        "w_gc": 0.0,
        "w_aa": 8.0,
        "w_cg": -4.0,
        "assert_no_label_col": True,
    }
    if forbidden_host_path is not None:
        ckpt2_cfg["forbidden_host_path"] = forbidden_host_path
    (ckpt2_dir / "model.json").write_text(json.dumps(ckpt2_cfg), encoding="utf-8")
    raw2, _ = grader.run_val_eval(EvalRequest(phase="research", checkpoint="ckpt_m2"))
    assert raw2.eval_id == 2 and raw2.primary_score is not None

    return paths, policy, prepared, grader, db, global_db


@pytest.mark.skipif(not _BWRAP_AVAILABLE, reason="bwrap unavailable")
def test_grader_run_sealed_ensemble_test_real_bwrap_seq2function(sandbox_tmp_dir: Path) -> None:
    paths, _policy, prepared, grader, db, global_db = _setup_real_bwrap_seq2func_lab(
        sandbox_tmp_dir, lab_id="ens-bwrap-test", seed=42
    )
    try:
        spec = build_diversity_ensemble(
            paths,
            method="simplex",
            max_members=2,
            n_cv_folds=4,
            ensemble_id="bwrap-ens-1",
            seed=42,
        )
        assert len(spec.members) == 2
        assert spec.val_cv_score is not None and spec.val_cv_score > 0.99

        suites = {
            "heldout_test": prepared.ood_inputs_paths["heldout_test"],
            "synthetic": prepared.ood_inputs_paths["synthetic"],
        }
        result = grader.run_sealed_ensemble_test(spec, suites, backend="local")

        assert result["ensemble_id"] == "bwrap-ens-1"
        assert result["lab_id"] == "ens-bwrap-test"
        assert len(result["members"]) == 2
        assert set(result["suites"].keys()) == {"heldout_test", "synthetic"}
        assert set(result["member_suites"].keys()) == {"1", "2"}
        assert set(result["delta_vs_best_single"].keys()) == {"heldout_test", "synthetic"}
        assert result["infer_s"]["heldout_test"] >= 0.0
        assert result["infer_s"]["synthetic"] >= 0.0

        # Combined ensemble achieves near-perfect OOD correlation and strictly beats best single!
        ens_heldout = result["suites"]["heldout_test"]["primary_score"]
        m1_heldout = result["member_suites"]["1"]["heldout_test"]["primary_score"]
        m2_heldout = result["member_suites"]["2"]["heldout_test"]["primary_score"]
        assert ens_heldout > 0.99
        assert ens_heldout > max(m1_heldout, m2_heldout) + 0.15
        assert result["delta_vs_best_single"]["heldout_test"]["delta"] > 0.15

        ens_syn = result["suites"]["synthetic"]["overall_pearson_r"]
        m1_syn = result["member_suites"]["1"]["synthetic"]["overall_pearson_r"]
        m2_syn = result["member_suites"]["2"]["synthetic"]["overall_pearson_r"]
        assert ens_syn > 0.99
        assert ens_syn > max(m1_syn, m2_syn) + 0.15
        assert result["delta_vs_best_single"]["synthetic"]["delta"] > 0.15

        # Fail closed on lab_id mismatch
        wrong_lab_draft = spec.model_copy(update={"lab_id": "other-lab"})
        wrong_lab_spec = wrong_lab_draft.model_copy(
            update={"spec_sha256": wrong_lab_draft.compute_spec_sha256()}
        )
        with pytest.raises(GraderError, match="lab_id"):
            grader.run_sealed_ensemble_test(wrong_lab_spec, suites, backend="local")

        # Fail closed on tampered spec_sha256
        bad_sha_spec = spec.model_copy(update={"val_cv_score": 0.12345})
        with pytest.raises(GraderError, match="SHA-256"):
            grader.run_sealed_ensemble_test(bad_sha_spec, suites, backend="local")
    finally:
        db.close()
        global_db.close()


@pytest.mark.skipif(not _BWRAP_AVAILABLE, reason="bwrap unavailable")
def test_materialize_teacher_targets_real_bwrap_scalar_and_anti_leakage(
    sandbox_tmp_dir: Path,
) -> None:
    # Create target student lab first so we can inject its sealed sentinel path into teacher code
    target_paths = LabPaths.for_lab("student-lab", weave_home=sandbox_tmp_dir / ".weave")
    target_paths.ensure_dirs(create_worktree=True)
    sealed_sentinel = target_paths.sealed_dir / "TOP_SECRET_VAL.txt"
    sealed_sentinel.write_text("NEVER_VISIBLE_IN_ZONE3\n", encoding="utf-8")

    # Prepare target student lab dataset (different sequences from source teacher lab!)
    raw_student = sandbox_tmp_dir / "raw_student"
    raw_student.mkdir(parents=True, exist_ok=True)
    st_train_df = _build_gc_at_dataframe(40, seed=700, prefix="st_tr")
    st_val_df = _build_gc_at_dataframe(24, seed=701, prefix="st_va")
    st_train_df.to_parquet(raw_student / "train.parquet", index=False)
    st_val_df.to_parquet(raw_student / "val.parquet", index=False)

    target_prepared = SEQ2FUNC_TASK.prepare_dataset(
        DatasetBundle(
            train_path=raw_student / "train.parquet",
            val_path=raw_student / "val.parquet",
        ),
        public_dir=target_paths.lab_home / "data",
        sealed_dir=target_paths.sealed_dir,
        seed=700,
    )
    target_policy = CampaignPolicy(
        lab_id="student-lab",
        task_name="seq2function",
        primary_metric="fragment_all.pearson_r",
        feedback_mode=FeedbackMode.FULL,
    )
    _write_policy(target_paths, target_policy)

    # Record val/sealed mtimes + hashes to prove zero modification / zero leakage
    val_labels_sha_before = hashlib.sha256(
        target_prepared.val_labels_path.read_bytes()
    ).hexdigest()
    val_inputs_sha_before = hashlib.sha256(
        target_prepared.val_inputs_path.read_bytes()
    ).hexdigest()

    # Build source teacher lab with 2 archived models asserting no label col & no sealed access!
    src_paths, _src_policy, _src_prep, _grader, src_db, src_gdb = _setup_real_bwrap_seq2func_lab(
        sandbox_tmp_dir,
        lab_id="teacher-lab",
        seed=100,
        forbidden_host_path=str(sealed_sentinel),
    )
    try:
        src_spec = build_diversity_ensemble(
            src_paths,
            method="simplex",
            max_members=2,
            n_cv_folds=4,
            ensemble_id="teacher-ens",
            seed=100,
        )
        src_spec_path = src_paths.ensembles_dir / "teacher-ens.json"

        manifest = materialize_teacher_targets(
            source=src_spec_path,
            target_paths=target_paths,
            target_policy=target_policy,
            target_prepared=target_prepared,
            sandbox=BwrapSandbox(use_cgroups=False),
            weave_home=sandbox_tmp_dir / ".weave",
        )
        assert isinstance(manifest, TeacherDistillManifest)
        assert manifest.schema_version == 1
        assert manifest.source_lab_id == "teacher-lab"
        assert manifest.source_ensemble_id == "teacher-ens"
        assert manifest.source_spec_sha256 == src_spec.spec_sha256
        assert manifest.task_name == "seq2function"
        assert manifest.n_teachers == 2
        assert manifest.n_rows == len(st_train_df)
        assert manifest.target_columns == ["y"]
        assert manifest.targets_file == "teacher_targets.parquet"

        pub_dir = target_prepared.train_path.parent
        targets_path = pub_dir / "teacher_targets.parquet"
        manifest_path = pub_dir / "teacher_manifest.json"
        meta_path = pub_dir / "dataset_meta.json"

        assert targets_path.is_file() and manifest_path.is_file()
        assert stat.S_IMODE(targets_path.lstat().st_mode) == 0o444
        assert stat.S_IMODE(manifest_path.lstat().st_mode) == 0o444

        loaded_manifest = load_teacher_manifest(manifest_path)
        assert loaded_manifest == manifest
        assert (
            hashlib.sha256(targets_path.read_bytes()).hexdigest() == manifest.targets_sha256
        )

        meta_obj = json.loads(meta_path.read_text(encoding="utf-8"))
        assert meta_obj["teacher_targets_file"] == "teacher_targets.parquet"
        assert meta_obj["teacher_manifest_file"] == "teacher_manifest.json"

        # Verify exact weighted mean and reliability-weighted unbiased epistemic std!
        tt_df = pd.read_parquet(targets_path)
        assert list(tt_df.columns) == ["row_id", "y__teacher_mean", "y__teacher_std"]
        assert tt_df["row_id"].tolist() == st_train_df["row_id"].tolist()

        # Recompute analytical teacher predictions on student train sequences
        seqs = st_train_df["sequence"].tolist()
        p1_list = [6.0 * ((s.count("G") + s.count("C")) / len(s)) for s in seqs]
        p2_list = [8.0 * (s.count("AA") / len(s)) - 4.0 * (s.count("CG") / len(s)) for s in seqs]
        p_by_eid = {
            1: np.asarray(p1_list, dtype=np.float64),
            2: np.asarray(p2_list, dtype=np.float64),
        }

        w_arr = np.asarray(manifest.teacher_weights, dtype=np.float64)
        w_arr = w_arr / np.sum(w_arr)
        ordered_p = [p_by_eid[eid] for eid in manifest.teacher_eval_ids]
        exp_mean = w_arr[0] * ordered_p[0] + w_arr[1] * ordered_p[1]
        var_pop = (
            w_arr[0] * (ordered_p[0] - exp_mean) ** 2
            + w_arr[1] * (ordered_p[1] - exp_mean) ** 2
        )
        exp_std = np.sqrt(var_pop / (1.0 - float(np.sum(w_arr**2))))

        np.testing.assert_allclose(tt_df["y__teacher_mean"].to_numpy(), exp_mean, atol=1e-10)
        np.testing.assert_allclose(tt_df["y__teacher_std"].to_numpy(), exp_std, atol=1e-10)
        assert float(np.mean(tt_df["y__teacher_std"].to_numpy())) > 0.1

        # Verify val / sealed artifacts were untouched (zero leakage)
        assert (
            hashlib.sha256(target_prepared.val_labels_path.read_bytes()).hexdigest()
            == val_labels_sha_before
        )
        assert (
            hashlib.sha256(target_prepared.val_inputs_path.read_bytes()).hexdigest()
            == val_inputs_sha_before
        )

        # Also test resolving by source lab_id WITHOUT latest.json (must NOT modify source lab!)
        for f in list(src_paths.ensembles_dir.glob("*")):
            f.unlink()
        src_paths.ensembles_dir.rmdir()
        assert not src_paths.ensembles_dir.exists()

        target_paths2 = LabPaths.for_lab("student-lab-2", weave_home=sandbox_tmp_dir / ".weave")
        target_paths2.ensure_dirs(create_worktree=True)
        target_prep2 = SEQ2FUNC_TASK.prepare_dataset(
            DatasetBundle(
                train_path=raw_student / "train.parquet",
                val_path=raw_student / "val.parquet",
            ),
            public_dir=target_paths2.lab_home / "data",
            sealed_dir=target_paths2.sealed_dir,
            seed=702,
        )
        manifest2 = materialize_teacher_targets(
            source="teacher-lab",
            target_paths=target_paths2,
            target_policy=target_policy.model_copy(update={"lab_id": "student-lab-2"}),
            target_prepared=target_prep2,
            sandbox=BwrapSandbox(use_cgroups=False),
            weave_home=sandbox_tmp_dir / ".weave",
            max_members=2,
        )
        assert manifest2.n_teachers == 2
        # Source lab MUST remain unmodified (ensembles/ was NOT created!)
        assert not src_paths.ensembles_dir.exists()

        # Task mismatch must fail closed
        wrong_task_policy = target_policy.model_copy(update={"task_name": "seq2initiation"})
        with pytest.raises(DistillError, match="Task mismatch"):
            materialize_teacher_targets(
                source="teacher-lab",
                target_paths=target_paths2,
                target_policy=wrong_task_policy,
                target_prepared=target_prep2,
                sandbox=BwrapSandbox(use_cgroups=False),
                weave_home=sandbox_tmp_dir / ".weave",
            )
    finally:
        src_db.close()
        src_gdb.close()


_PROFILE_TEACHER_PREDICT_PY = """from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    cfg = json.loads((args.checkpoint / "model.json").read_text(encoding="utf-8"))
    with np.load(args.input, allow_pickle=False) as zf:
        if "targets" in zf.files:
            raise RuntimeError("LEAKAGE: targets found in unlabeled .npz input!")
        row_id = np.asarray(zf["row_id"])
        seqs = np.asarray(zf["sequences"])

    n_win = len(seqs)
    seq_len = len(str(seqs[0]))
    scale = float(cfg["scale"])
    offset = float(cfg["offset"])
    preds = np.zeros((n_win, 2, seq_len), dtype=np.float32)
    for i, raw_s in enumerate(seqs):
        s = str(raw_s)
        for pos, ch in enumerate(s):
            val = scale * (0.8 if ch in "GC" else 0.1) + offset
            preds[i, 0, pos] = np.float32(np.clip(val, 0.0, 1.0))
            preds[i, 1, pos] = np.float32(np.clip(val * 0.5, 0.0, 1.0))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "wb") as fh:
        np.savez(fh, row_id=row_id, preds=preds)


if __name__ == "__main__":
    main()
"""


@pytest.mark.skipif(not _BWRAP_AVAILABLE, reason="bwrap unavailable")
def test_materialize_teacher_targets_profile1d_windowed_real_bwrap(
    sandbox_tmp_dir: Path,
) -> None:
    src_paths = LabPaths.for_lab("s2i-teacher", weave_home=sandbox_tmp_dir / ".weave")
    src_paths.ensure_dirs(create_worktree=True)
    tgt_paths = LabPaths.for_lab("s2i-student", weave_home=sandbox_tmp_dir / ".weave")
    tgt_paths.ensure_dirs(create_worktree=True)

    rng = np.random.default_rng(55)
    alphabet = np.array(list("ACGT"))
    n_win, seq_len = 12, 16
    raw_dir = sandbox_tmp_dir / "raw_s2i_distill"
    raw_dir.mkdir(parents=True, exist_ok=True)

    for split_name in ("src_train", "src_val", "tgt_train", "tgt_val"):
        seqs = np.array(["".join(rng.choice(alphabet, size=seq_len)) for _ in range(n_win)])
        targets = np.zeros((n_win, 2, seq_len), dtype=np.float32)
        for i, s in enumerate(seqs):
            for pos, ch in enumerate(str(s)):
                v = 0.7 if ch in "GC" else 0.0
                targets[i, 0, pos] = v
                targets[i, 1, pos] = v * 0.5
        np.savez(raw_dir / f"{split_name}.npz", sequences=seqs, targets=targets)

    src_prep = SEQ2INIT_TASK.prepare_dataset(
        DatasetBundle(
            train_path=raw_dir / "src_train.npz",
            val_path=raw_dir / "src_val.npz",
            task_config={"preset": "epic"},
        ),
        public_dir=src_paths.lab_home / "data",
        sealed_dir=src_paths.sealed_dir,
        seed=55,
    )
    tgt_prep = SEQ2INIT_TASK.prepare_dataset(
        DatasetBundle(
            train_path=raw_dir / "tgt_train.npz",
            val_path=raw_dir / "tgt_val.npz",
            task_config={"preset": "epic"},
        ),
        public_dir=tgt_paths.lab_home / "data",
        sealed_dir=tgt_paths.sealed_dir,
        seed=56,
    )
    atomic_write_text(
        src_paths.sealed_dir / "prepared_splits.json",
        src_prep.model_dump_json(indent=2) + "\n",
        mode=0o600,
    )

    src_policy = CampaignPolicy(
        lab_id="s2i-teacher",
        task_name="seq2initiation",
        primary_metric="epic.geom_mean",
        feedback_mode=FeedbackMode.FULL,
        allowed_backends=["local"],
        rc_consistency_enabled=False,
        task_config={"preset": "epic"},
    )
    tgt_policy = src_policy.model_copy(update={"lab_id": "s2i-student"})
    _write_policy(src_paths, src_policy)
    _write_policy(tgt_paths, tgt_policy)

    src_db = LabDB(src_paths.db_path)
    src_db.set_meta("prepared_splits", src_prep.model_dump(mode="json"))
    src_gdb = GlobalLeaseDB(src_paths.global_leases_db)
    try:
        ledger = LedgerStore(src_paths, src_db, FeedbackMode.FULL)
        ws = WorkspaceManager(src_paths, lab_id="s2i-teacher", db=src_db)
        ws.init_greenfield({"predict.py": _PROFILE_TEACHER_PREDICT_PY})
        leases = LeaseManager(
            src_gdb,
            "s2i-teacher",
            {},
            max_budget=src_policy.max_compute_budget,
            reserve_budget=0.0,
            auto_start_reaper=False,
        )
        sandbox = BwrapSandbox(use_cgroups=False)
        grader = BlindedGrader(
            src_paths,
            src_policy,
            SEQ2INIT_TASK,
            sandbox,
            ws,
            ledger,
            leases,
            prepared_splits=src_prep,
            n_bootstrap_resamples=0,
        )

        for idx, (scale, offset) in enumerate(((0.9, 0.0), (0.6, 0.15)), start=1):
            cdir = src_paths.worktree_dir / f"ckpt_{idx}"
            cdir.mkdir(parents=True, exist_ok=True)
            (cdir / "model.json").write_text(
                json.dumps({"scale": scale, "offset": offset}), encoding="utf-8"
            )
            raw_r, _ = grader.run_val_eval(
                EvalRequest(phase="research", checkpoint=f"ckpt_{idx}")
            )
            assert raw_r.primary_score is not None

        manifest = materialize_teacher_targets(
            source=src_paths.lab_home,
            target_paths=tgt_paths,
            target_policy=tgt_policy,
            target_prepared=tgt_prep,
            sandbox=sandbox,
            weave_home=sandbox_tmp_dir / ".weave",
            eval_ids=[1, 2],
        )
        assert manifest.targets_file == "teacher_targets.npz"
        assert manifest.n_rows == n_win
        targets_npz = tgt_prep.train_path.parent / "teacher_targets.npz"
        assert stat.S_IMODE(targets_npz.lstat().st_mode) == 0o444

        with np.load(targets_npz, allow_pickle=False) as zf:
            assert set(zf.files) == {"teacher_mean", "teacher_std", "row_id"}
            t_mean = np.asarray(zf["teacher_mean"])
            t_std = np.asarray(zf["teacher_std"])
            assert t_mean.shape == (n_win, 2, seq_len)
            assert t_std.shape == (n_win, 2, seq_len)
            assert bool(np.all((t_mean >= 0.0) & (t_mean <= 1.0)))
            assert bool(np.all(np.isfinite(t_std)))
            assert bool(np.all(t_std >= 0.0))
    finally:
        src_db.close()
        src_gdb.close()


def test_distill_native_init_yaml_strips_targets_and_aux_files(tmp_path: Path) -> None:
    """Verify native `.init.yaml` input stripping copies ONLY sequence/template inputs."""
    import yaml

    from weave.lab.distill import _prepare_unlabeled_train_inputs

    paths = LabPaths.for_lab("nat-strip", weave_home=tmp_path / ".weave")
    paths.ensure_dirs()
    pub_dir = paths.lab_home / "data"
    pub_dir.mkdir(parents=True, exist_ok=True)

    (pub_dir / "genome.fa").write_text(">chr1\nACGTACGTACGT\n", encoding="utf-8")
    (pub_dir / "genome.fa.fai").write_text("chr1\t12\t6\t12\t13\n", encoding="utf-8")
    (pub_dir / "template.train.bed.gz").write_bytes(b"fakebed")
    np.save(pub_dir / "targets.npy", np.ones(12, dtype=np.float32))
    np.save(pub_dir / "mask1.npy", np.ones(12, dtype=np.bool_))

    train_yaml = pub_dir / "train.init.yaml"
    train_yaml.write_text(
        yaml.safe_dump(
            {
                "format": "seq2initiation_native_v1",
                "species": "human",
                "genome_fasta": "genome.fa",
                "template_bed": "template.train.bed.gz",
                "total_positions": 12,
                "track_names": ["init"],
                "targets": "targets.npy",
                "mask1": "mask1.npy",
            }
        ),
        encoding="utf-8",
    )

    prepared = PreparedSplitFiles(
        task_name="seq2initiation",
        target_kind=TargetKind.PROFILE_1D,
        id_column="row_id",
        target_columns=["init"],
        train_path=train_yaml,
        val_inputs_path=paths.sealed_dir / "val_unlabeled.init.yaml",
        val_labels_path=paths.sealed_dir / "val_labels.npz",
        example_submission_path=pub_dir / "example_submission.npz",
        prediction_file_ext=".npz",
        n_train=12,
        n_val=12,
        dataset_sha256="b" * 64,
    )

    in_dir = paths.scratch_dir / "nat_in"
    out_yaml, scalar_ids, prof_rids, is_win = _prepare_unlabeled_train_inputs(
        target_paths=paths,
        target_prepared=prepared,
        in_dir=in_dir,
    )
    assert scalar_ids is None and prof_rids is None and is_win is False
    assert out_yaml.is_file()
    doc = yaml.safe_load(out_yaml.read_text(encoding="utf-8"))
    assert "targets" not in doc
    assert "mask1" not in doc
    assert (in_dir / "genome.fa").is_file()
    assert (in_dir / "genome.fa.fai").is_file()
    assert (in_dir / "template.train.bed.gz").is_file()
    assert not (in_dir / "targets.npy").exists()
    assert not (in_dir / "mask1.npy").exists()


@pytest.mark.skipif(not _BWRAP_AVAILABLE, reason="bwrap unavailable")
def test_distill_single_teacher_zero_std_and_tampered_archive_rejected(
    sandbox_tmp_dir: Path,
) -> None:
    src_paths, src_policy, src_prep, grader, src_db, src_gdb = _setup_real_bwrap_seq2func_lab(
        sandbox_tmp_dir, lab_id="tamper-src", seed=303
    )
    tgt_paths = LabPaths.for_lab("tamper-tgt", weave_home=sandbox_tmp_dir / ".weave")
    tgt_paths.ensure_dirs(create_worktree=True)
    try:
        # 1. Single-teacher distillation produces exact zero epistemic std
        manifest = materialize_teacher_targets(
            source=src_paths.lab_home,
            target_paths=tgt_paths,
            target_policy=src_policy.model_copy(update={"lab_id": "tamper-tgt"}),
            target_prepared=src_prep,
            sandbox=BwrapSandbox(use_cgroups=False),
            weave_home=sandbox_tmp_dir / ".weave",
            eval_ids=[1],
        )
        assert manifest.n_teachers == 1
        assert manifest.teacher_eval_ids == [1]
        assert manifest.teacher_weights == [1.0]
        tt_df = pd.read_parquet(src_prep.train_path.parent / "teacher_targets.parquet")
        np.testing.assert_allclose(tt_df["y__teacher_std"].to_numpy(), 0.0, atol=1e-12)

        # 2. Tamper with archived code_snapshot -> BOTH grader & distill MUST fail closed!
        spec = build_diversity_ensemble(
            src_paths, method="equal", max_members=2, n_cv_folds=4, ensemble_id="tamper-ens"
        )
        archived_predict = src_paths.archive_dir / "eval_0001" / "code_snapshot" / "predict.py"
        archived_predict.chmod(0o600)
        archived_predict.write_text("# tampered\n", encoding="utf-8")

        with pytest.raises(GraderError, match="SHA-256 mismatch"):
            grader.run_sealed_ensemble_test(
                spec,
                {"heldout_test": src_prep.ood_inputs_paths["heldout_test"]},
                backend="local",
            )
        with pytest.raises(GraderError, match="SHA-256 mismatch"):
            materialize_teacher_targets(
                source=src_paths.ensembles_dir / "tamper-ens.json",
                target_paths=tgt_paths,
                target_policy=src_policy.model_copy(update={"lab_id": "tamper-tgt"}),
                target_prepared=src_prep,
                sandbox=BwrapSandbox(use_cgroups=False),
                weave_home=sandbox_tmp_dir / ".weave",
            )
    finally:
        src_db.close()
        src_gdb.close()


def test_oof_cv_subset_cache_no_interior_fold_collision_asymmetric_signals(
    tmp_path: Path,
) -> None:
    """Blocker #1 regression: interior CV folds sharing (size, 0, N-1) MUST NOT collide."""
    # Non-fast scalar metric `feature_all.pearson_r` hits `_get_subset_prepared`.
    paths, policy, _prep, val_df = _make_synthetic_seq2func_lab(
        tmp_path,
        lab_id="no-cache-collision",
        primary_metric="feature_all.pearson_r",
        n_rows=100,
        n_groups=25,
        seed=505,
    )
    # Give each group a distinct asymmetric pattern so mismatched fold labels collapse score!
    rng = np.random.default_rng(505)
    y_true = val_df["y"].to_numpy(dtype=np.float64)
    # Model 1 is near-exact everywhere; Model 2 is pure noise.
    # If interior folds collide, Model 1's predictions get scored against wrong fold's labels!
    p1 = y_true + 0.01 * rng.normal(size=len(y_true))
    p2 = rng.normal(size=len(y_true))
    _archive_synthetic_eval(
        paths,
        eval_id=1,
        lab_id=policy.lab_id,
        val_df=val_df,
        y_pred=p1,
        primary_metric="feature_all.pearson_r",
    )
    _archive_synthetic_eval(
        paths,
        eval_id=2,
        lab_id=policy.lab_id,
        val_df=val_df,
        y_pred=p2,
        primary_metric="feature_all.pearson_r",
    )

    spec = build_diversity_ensemble(
        paths, method="caruana", max_members=2, n_cv_folds=5, ensemble_id="no-collide"
    )
    assert spec.val_cv_score is not None and spec.val_cv_score > 0.99
    assert spec.members[0].eval_id == 1 and spec.members[0].weight > 0.95


def test_ensemble_verifies_policy_sha256_and_respects_update_latest_false(
    tmp_path: Path,
) -> None:
    """Medium #5 & #6 regression: policy.sha256 verified fail-closed + update_latest=False."""
    paths, policy, _prep, val_df = _make_synthetic_seq2func_lab(
        tmp_path, lab_id="pol-sha-ens", seed=606
    )
    y_true = val_df["y"].to_numpy(dtype=np.float64)
    rng = np.random.default_rng(606)
    _archive_synthetic_eval(
        paths,
        eval_id=1,
        lab_id=policy.lab_id,
        val_df=val_df,
        y_pred=y_true + 0.3 * rng.normal(size=len(y_true)),
    )
    _archive_synthetic_eval(
        paths,
        eval_id=2,
        lab_id=policy.lab_id,
        val_df=val_df,
        y_pred=y_true + 0.3 * rng.normal(size=len(y_true)),
    )

    spec1 = build_diversity_ensemble(
        paths, method="caruana", max_members=2, n_cv_folds=4, ensemble_id="ens-first"
    )
    assert load_ensemble_spec("latest", paths=paths).ensemble_id == spec1.ensemble_id

    spec2 = build_diversity_ensemble(
        paths,
        method="equal",
        max_members=2,
        n_cv_folds=4,
        ensemble_id="ens-second",
        update_latest=False,
    )
    assert spec2.ensemble_id == "ens-second"
    assert load_ensemble_spec("latest", paths=paths).ensemble_id == "ens-first"

    # Tamper with policy.sha256 -> build_diversity_ensemble MUST fail closed
    paths.policy_sha256_path.write_text("0" * 64 + "  policy.json\n", encoding="utf-8")
    with pytest.raises(EnsembleError, match="SHA-256"):
        build_diversity_ensemble(paths, method="equal", max_members=2, n_cv_folds=4)
