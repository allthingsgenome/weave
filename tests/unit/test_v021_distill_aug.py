"""Unit and live Zone 3 `bwrap` tests for v0.2.1 augmented teacher distillation & 1-VM hook."""

from __future__ import annotations

import hashlib
import json
import os
import stat
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
import yaml

from weave.lab.db import GlobalLeaseDB, LabDB
from weave.lab.distill import (
    DistillError,
    TeacherDistillManifest,
    _prepare_unlabeled_augmented_inputs,
    load_teacher_manifest,
    materialize_augmented_teacher_targets,
    materialize_teacher_targets,
)
from weave.lab.ensemble import build_diversity_ensemble
from weave.lab.grader import BlindedGrader, EvalRequest, GraderError
from weave.lab.leases import LeaseManager
from weave.lab.ledger import LedgerStore
from weave.lab.workspace import EvalArchiveManifest, WorkspaceManager
from weave.paths import LabPaths, SymlinkViolationError, atomic_write_text
from weave.sandbox import BwrapSandbox
from weave.tasks.base import DatasetBundle, PreparedSplitFiles
from weave.tasks.seq2function import TASK as SEQ2FUNC_TASK
from weave.tasks.seq2initiation import TASK as SEQ2INIT_TASK
from weave.types import CampaignPolicy, FeedbackMode, TargetKind

_BWRAP_AVAILABLE = BwrapSandbox(use_cgroups=False).is_available()


def _write_policy(paths: LabPaths, policy: CampaignPolicy) -> None:
    paths.ensure_dirs()
    atomic_write_text(paths.policy_path, policy.model_dump_json(indent=2) + "\n", mode=0o600)
    atomic_write_text(
        paths.policy_sha256_path,
        f"{policy.canonical_sha256()}  policy.json\n",
        mode=0o600,
    )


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
            "feat_id": [f"{prefix}_f_{i % 10:02d}" for i in range(n_rows)],
            "y": ys,
        }
    )


_STRICT_SCALAR_TEACHER_PY = """from __future__ import annotations

import argparse
import json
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

    for forbidden_col in ("y", "target", "label", "activity"):
        if forbidden_col in df.columns:
            raise RuntimeError(f"LEAKAGE: forbidden label column {forbidden_col!r} present!")
    if cfg.get("forbidden_host_path") and Path(cfg["forbidden_host_path"]).exists():
        raise RuntimeError("SANDBOX ESCAPE: host sealed path visible inside Zone 3!")

    w_gc = float(cfg["w_gc"])
    w_aa = float(cfg["w_aa"])
    w_cg = float(cfg["w_cg"])

    preds: list[float] = []
    for seq in df["sequence"].tolist():
        s = str(seq)
        n = float(len(s))
        gc = (s.count("G") + s.count("C")) / n
        aa = s.count("AA") / n
        cg = s.count("CG") / n
        preds.append(w_gc * gc + w_aa * aa + w_cg * cg)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    out_df = pd.DataFrame(
        {"row_id": df["row_id"].tolist(), "y": np.asarray(preds, dtype=np.float64)}
    )
    out_df.to_parquet(args.output, index=False)


if __name__ == "__main__":
    main()
"""


_STRICT_PROFILE_TEACHER_PY = """from __future__ import annotations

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
        for forbidden_key in ("targets", "mask1", "mask2", "srna_control", "rep1", "rep2"):
            if forbidden_key in zf.files:
                raise RuntimeError(f"LEAKAGE: forbidden key {forbidden_key!r} present in .npz!")
        row_id = np.asarray(zf["row_id"])
        seqs = np.asarray(zf["sequences"])

    n_win = len(seqs)
    seq_len = len(str(seqs[0]))
    scale = float(cfg["scale"])
    offset = float(cfg["offset"])
    active_bases = str(cfg.get("active_bases", "GC"))
    allow_overshoot = bool(cfg.get("allow_overshoot", False))
    preds = np.zeros((n_win, 2, seq_len), dtype=np.float32)
    for i, raw_s in enumerate(seqs):
        s = str(raw_s)
        for pos, ch in enumerate(s):
            val = scale * (0.9 if ch in active_bases else 0.05) + offset
            if not allow_overshoot:
                val = float(np.clip(val, 0.0, 1.0))
            preds[i, 0, pos] = np.float32(val)
            preds[i, 1, pos] = np.float32(val * 0.5)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "wb") as fh:
        np.savez(fh, row_id=row_id, preds=preds)


if __name__ == "__main__":
    main()
"""


def _setup_bwrap_scalar_source_lab(
    base_dir: Path,
    *,
    lab_id: str = "aug-src-s2f",
    seed: int = 101,
    forbidden_host_path: str | None = None,
) -> tuple[LabPaths, CampaignPolicy, PreparedSplitFiles, LabDB, GlobalLeaseDB]:
    paths = LabPaths.for_lab(lab_id, weave_home=base_dir / ".weave")
    paths.ensure_dirs(create_worktree=True)

    raw_dir = base_dir / f"raw_{lab_id}"
    raw_dir.mkdir(parents=True, exist_ok=True)
    _build_gc_at_dataframe(56, seed=seed, prefix="tr").to_parquet(
        raw_dir / "train.parquet", index=False
    )
    _build_gc_at_dataframe(44, seed=seed + 1, prefix="va").to_parquet(
        raw_dir / "val.parquet", index=False
    )
    _build_gc_at_dataframe(36, seed=seed + 2, prefix="te").to_parquet(
        raw_dir / "test.parquet", index=False
    )

    prepared = SEQ2FUNC_TASK.prepare_dataset(
        DatasetBundle(
            train_path=raw_dir / "train.parquet",
            val_path=raw_dir / "val.parquet",
            test_path=raw_dir / "test.parquet",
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
    ws.init_greenfield({"predict.py": _STRICT_SCALAR_TEACHER_PY})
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

    for idx, cfg in enumerate(
        (
            {"w_gc": 6.0, "w_aa": 0.0, "w_cg": 0.0},
            {"w_gc": 0.0, "w_aa": 8.0, "w_cg": -4.0},
        ),
        start=1,
    ):
        cdir = paths.worktree_dir / f"ckpt_{idx}"
        cdir.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = dict(cfg)
        if forbidden_host_path is not None:
            payload["forbidden_host_path"] = forbidden_host_path
        (cdir / "model.json").write_text(json.dumps(payload), encoding="utf-8")
        raw_r, _ = grader.run_val_eval(EvalRequest(phase="research", checkpoint=f"ckpt_{idx}"))
        assert raw_r.eval_id == idx and raw_r.primary_score is not None

    return paths, policy, prepared, db, global_db


def _setup_bwrap_profile_source_lab(
    base_dir: Path,
    *,
    lab_id: str = "aug-src-s2i",
    seed: int = 202,
    allow_overshoot: bool = False,
) -> tuple[LabPaths, CampaignPolicy, PreparedSplitFiles, LabDB, GlobalLeaseDB]:
    paths = LabPaths.for_lab(lab_id, weave_home=base_dir / ".weave")
    paths.ensure_dirs(create_worktree=True)

    rng = np.random.default_rng(seed)
    alphabet = np.array(list("ACGT"))
    n_win, seq_len = 12, 16
    raw_dir = base_dir / f"raw_{lab_id}"
    raw_dir.mkdir(parents=True, exist_ok=True)

    for split_name in ("train", "val"):
        seqs = np.array(["".join(rng.choice(alphabet, size=seq_len)) for _ in range(n_win)])
        targets = np.zeros((n_win, 2, seq_len), dtype=np.float32)
        for i, s in enumerate(seqs):
            for pos, ch in enumerate(str(s)):
                v = 0.7 if ch in "GC" else 0.0
                targets[i, 0, pos] = v
                targets[i, 1, pos] = v * 0.5
        np.savez(raw_dir / f"{split_name}.npz", sequences=seqs, targets=targets)

    prepared = SEQ2INIT_TASK.prepare_dataset(
        DatasetBundle(
            train_path=raw_dir / "train.npz",
            val_path=raw_dir / "val.npz",
            task_config={"preset": "epic"},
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
        task_name="seq2initiation",
        primary_metric="epic.geom_mean",
        feedback_mode=FeedbackMode.FULL,
        allowed_backends=["local"],
        rc_consistency_enabled=False,
        task_config={"preset": "epic"},
    )
    _write_policy(paths, policy)

    db = LabDB(paths.db_path)
    db.set_meta("prepared_splits", prepared.model_dump(mode="json"))
    global_db = GlobalLeaseDB(paths.global_leases_db)
    ledger = LedgerStore(paths, db, FeedbackMode.FULL)
    ws = WorkspaceManager(paths, lab_id=lab_id, db=db)
    ws.init_greenfield({"predict.py": _STRICT_PROFILE_TEACHER_PY})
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
        SEQ2INIT_TASK,
        sandbox,
        ws,
        ledger,
        leases,
        prepared_splits=prepared,
        n_bootstrap_resamples=0,
    )

    # Two genuinely complementary teachers: Model 1 detects G, Model 2 detects C!
    for idx, (active_bases, scale, offset) in enumerate(
        (("G", 1.0, 0.0), ("C", 0.9, 0.05)), start=1
    ):
        cdir = paths.worktree_dir / f"ckpt_{idx}"
        cdir.mkdir(parents=True, exist_ok=True)
        (cdir / "model.json").write_text(
            json.dumps(
                {
                    "active_bases": active_bases,
                    "scale": scale,
                    "offset": offset,
                    "allow_overshoot": allow_overshoot,
                }
            ),
            encoding="utf-8",
        )
        raw_r, _ = grader.run_val_eval(EvalRequest(phase="research", checkpoint=f"ckpt_{idx}"))
        assert raw_r.eval_id == idx and raw_r.primary_score is not None

    return paths, policy, prepared, db, global_db


@pytest.mark.skipif(not _BWRAP_AVAILABLE, reason="bwrap unavailable")
def test_materialize_augmented_scalar_real_bwrap_strips_labels_and_preserves_meta(
    sandbox_tmp_dir: Path,
) -> None:
    tgt_paths = LabPaths.for_lab("student-aug-s2f", weave_home=sandbox_tmp_dir / ".weave")
    tgt_paths.ensure_dirs(create_worktree=True)
    sealed_sentinel = tgt_paths.sealed_dir / "SEALED_SECRET.txt"
    sealed_sentinel.write_text("MUST_NEVER_BE_VISIBLE\n", encoding="utf-8")

    raw_student = sandbox_tmp_dir / "raw_student_s2f"
    raw_student.mkdir(parents=True, exist_ok=True)
    _build_gc_at_dataframe(30, seed=400, prefix="st_tr").to_parquet(
        raw_student / "train.parquet", index=False
    )
    _build_gc_at_dataframe(24, seed=401, prefix="st_va").to_parquet(
        raw_student / "val.parquet", index=False
    )
    _build_gc_at_dataframe(20, seed=402, prefix="st_ood").to_parquet(
        raw_student / "ood_syn.parquet", index=False
    )

    tgt_prepared = SEQ2FUNC_TASK.prepare_dataset(
        DatasetBundle(
            train_path=raw_student / "train.parquet",
            val_path=raw_student / "val.parquet",
            ood_paths={"synthetic": raw_student / "ood_syn.parquet"},
        ),
        public_dir=tgt_paths.lab_home / "data",
        sealed_dir=tgt_paths.sealed_dir,
        seed=400,
    )
    tgt_policy = CampaignPolicy(
        lab_id="student-aug-s2f",
        task_name="seq2function",
        primary_metric="fragment_all.pearson_r",
        feedback_mode=FeedbackMode.FULL,
    )
    _write_policy(tgt_paths, tgt_policy)

    src_paths, _src_policy, _src_prep, src_db, src_gdb = _setup_bwrap_scalar_source_lab(
        sandbox_tmp_dir,
        lab_id="teacher-aug-s2f",
        seed=101,
        forbidden_host_path=str(sealed_sentinel),
    )
    try:
        spec = build_diversity_ensemble(
            src_paths,
            method="simplex",
            max_members=2,
            n_cv_folds=4,
            ensemble_id="aug-teacher-ens",
            seed=101,
        )
        spec_path = src_paths.ensembles_dir / "aug-teacher-ens.json"
        sandbox = BwrapSandbox(use_cgroups=False)

        # First materialize regular train teacher targets so dataset_meta.json has them
        base_manifest = materialize_teacher_targets(
            source=spec_path,
            target_paths=tgt_paths,
            target_policy=tgt_policy,
            target_prepared=tgt_prepared,
            sandbox=sandbox,
            weave_home=sandbox_tmp_dir / ".weave",
        )
        pub_dir = tgt_prepared.train_path.parent
        meta_path = pub_dir / "dataset_meta.json"
        meta_before = json.loads(meta_path.read_text(encoding="utf-8"))
        assert meta_before["teacher_targets_file"] == base_manifest.targets_file
        assert meta_before["teacher_manifest_file"] == "teacher_manifest.json"

        # Prepare augmented CSV pool WITH accidental `y`, `target`, and `label` columns!
        aug_df = _build_gc_at_dataframe(32, seed=909, prefix="aug_seq")
        aug_df["target"] = 999.0
        aug_df["label"] = -999.0
        aug_csv = sandbox_tmp_dir / "extra_pool.csv"
        aug_df.to_csv(aug_csv, index=False)

        aug_manifest = materialize_augmented_teacher_targets(
            source=spec_path,
            extra_inputs=aug_csv,
            output_dir=pub_dir,
            target_paths=tgt_paths,
            target_policy=tgt_policy,
            target_prepared=tgt_prepared,
            sandbox=sandbox,
            weave_home=sandbox_tmp_dir / ".weave",
            output_prefix="custom_aug_v1.0",
        )

        assert isinstance(aug_manifest, TeacherDistillManifest)
        assert aug_manifest.source_lab_id == "teacher-aug-s2f"
        assert aug_manifest.source_ensemble_id == "aug-teacher-ens"
        assert aug_manifest.source_spec_sha256 == spec.spec_sha256
        assert aug_manifest.task_name == "seq2function"
        assert aug_manifest.n_teachers == 2
        assert aug_manifest.n_rows == len(aug_df)
        assert aug_manifest.target_columns == ["y"]
        assert aug_manifest.targets_file == "custom_aug_v1.0.parquet"

        aug_targets_path = pub_dir / "custom_aug_v1.0.parquet"
        aug_manifest_path = pub_dir / "custom_aug_v1.0_manifest.json"
        assert aug_targets_path.is_file() and aug_manifest_path.is_file()
        assert stat.S_IMODE(aug_targets_path.lstat().st_mode) == 0o444
        assert stat.S_IMODE(aug_manifest_path.lstat().st_mode) == 0o444
        assert load_teacher_manifest(aug_manifest_path) == aug_manifest
        assert (
            hashlib.sha256(aug_targets_path.read_bytes()).hexdigest()
            == aug_manifest.targets_sha256
        )

        # dataset_meta.json records aug keys WITHOUT clobbering teacher_targets_file!
        meta_after = json.loads(meta_path.read_text(encoding="utf-8"))
        assert meta_after["teacher_targets_file"] == "teacher_targets.parquet"
        assert meta_after["teacher_manifest_file"] == "teacher_manifest.json"
        assert meta_after["teacher_aug_targets_file"] == "custom_aug_v1.0.parquet"
        assert meta_after["teacher_aug_manifest_file"] == "custom_aug_v1.0_manifest.json"

        # Analytical verification of weighted mean & reliability-weighted unbiased epistemic std
        tt_df = pd.read_parquet(aug_targets_path)
        assert list(tt_df.columns) == ["row_id", "y__teacher_mean", "y__teacher_std"]
        assert tt_df["row_id"].tolist() == aug_df["row_id"].tolist()

        seqs = aug_df["sequence"].tolist()
        p1 = np.asarray(
            [6.0 * ((s.count("G") + s.count("C")) / len(s)) for s in seqs], dtype=np.float64
        )
        p2 = np.asarray(
            [8.0 * (s.count("AA") / len(s)) - 4.0 * (s.count("CG") / len(s)) for s in seqs],
            dtype=np.float64,
        )
        p_by_eid = {1: p1, 2: p2}
        w_arr = np.asarray(aug_manifest.teacher_weights, dtype=np.float64)
        w_arr = w_arr / np.sum(w_arr)
        ordered = [p_by_eid[eid] for eid in aug_manifest.teacher_eval_ids]
        exp_mean = w_arr[0] * ordered[0] + w_arr[1] * ordered[1]
        var_pop = (
            w_arr[0] * (ordered[0] - exp_mean) ** 2 + w_arr[1] * (ordered[1] - exp_mean) ** 2
        )
        exp_std = np.sqrt(var_pop / (1.0 - float(np.sum(w_arr**2))))

        np.testing.assert_allclose(tt_df["y__teacher_mean"].to_numpy(), exp_mean, atol=1e-10)
        np.testing.assert_allclose(tt_df["y__teacher_std"].to_numpy(), exp_std, atol=1e-10)
        assert float(np.mean(tt_df["y__teacher_std"].to_numpy())) > 0.1

        # Standalone mode: target_paths=None, target_policy=None, target_prepared=None,
        # raw TSV WITHOUT row_id and WITH accidental label/target/y columns, brand-new output_dir!
        standalone_out = sandbox_tmp_dir / "standalone_aug_out"
        raw_no_id_tsv = sandbox_tmp_dir / "raw_pool_no_id.tsv"
        aug_df.drop(columns=["row_id"]).to_csv(raw_no_id_tsv, sep="\t", index=False)

        standalone_manifest = materialize_augmented_teacher_targets(
            source=src_paths.lab_home,
            extra_inputs=raw_no_id_tsv,
            output_dir=standalone_out,
            sandbox=sandbox,
        )
        assert standalone_manifest.targets_file == "teacher_aug_targets.parquet"
        assert standalone_manifest.n_rows == len(aug_df)
        assert not (standalone_out / "dataset_meta.json").exists()
        st_df = pd.read_parquet(standalone_out / "teacher_aug_targets.parquet")
        assert st_df["row_id"].tolist() == [f"aug_{i:06d}" for i in range(len(aug_df))]
        np.testing.assert_allclose(st_df["y__teacher_mean"].to_numpy(), exp_mean, atol=1e-10)
    finally:
        src_db.close()
        src_gdb.close()


@pytest.mark.skipif(not _BWRAP_AVAILABLE, reason="bwrap unavailable")
def test_materialize_augmented_profile1d_windowed_real_bwrap_strips_keys_and_clips(
    sandbox_tmp_dir: Path,
) -> None:
    src_paths, _src_policy, _src_prep, src_db, src_gdb = _setup_bwrap_profile_source_lab(
        sandbox_tmp_dir, lab_id="teacher-aug-s2i", seed=202, allow_overshoot=True
    )
    try:
        rng = np.random.default_rng(777)
        alphabet = np.array(list("ACGT"))
        n_win, seq_len = 10, 16
        aug_seqs = np.array(["".join(rng.choice(alphabet, size=seq_len)) for _ in range(n_win)])
        aug_rids = np.array([f"aug_w_{i:03d}" for i in range(n_win)])

        # Deliberately include ALL forbidden profile target/mask keys to verify stripping!
        aug_npz = sandbox_tmp_dir / "aug_profile_with_labels.npz"
        np.savez(
            aug_npz,
            row_id=aug_rids,
            sequences=aug_seqs,
            targets=np.ones((n_win, 2, seq_len), dtype=np.float32),
            mask1=np.ones((n_win, seq_len), dtype=np.bool_),
            mask2=np.ones((n_win, seq_len), dtype=np.bool_),
            srna_control=np.zeros((n_win, seq_len), dtype=np.float32),
            rep1=np.ones((n_win, seq_len), dtype=np.float32),
            rep2=np.ones((n_win, seq_len), dtype=np.float32),
        )

        out_dir = sandbox_tmp_dir / "aug_profile_out"
        manifest = materialize_augmented_teacher_targets(
            source=src_paths.lab_home,
            extra_inputs=aug_npz,
            output_dir=out_dir,
            sandbox=BwrapSandbox(use_cgroups=False),
            weave_home=sandbox_tmp_dir / ".weave",
            eval_ids=[1, 2],
            output_prefix="epic_aug_pool",
        )

        assert manifest.task_name == "seq2initiation"
        assert manifest.n_teachers == 2
        assert manifest.n_rows == n_win
        assert manifest.targets_file == "epic_aug_pool.npz"

        targets_npz = out_dir / "epic_aug_pool.npz"
        manifest_json = out_dir / "epic_aug_pool_manifest.json"
        assert targets_npz.is_file() and manifest_json.is_file()
        assert stat.S_IMODE(targets_npz.lstat().st_mode) == 0o444
        assert stat.S_IMODE(manifest_json.lstat().st_mode) == 0o444
        assert load_teacher_manifest(manifest_json) == manifest

        with np.load(targets_npz, allow_pickle=False) as zf:
            assert set(zf.files) == {"teacher_mean", "teacher_std", "row_id"}
            t_mean = np.asarray(zf["teacher_mean"])
            t_std = np.asarray(zf["teacher_std"])
            rids = [str(x) for x in np.asarray(zf["row_id"]).tolist()]
            assert rids == aug_rids.tolist()
            assert t_mean.shape == (n_win, 2, seq_len)
            assert t_std.shape == (n_win, 2, seq_len)
            # Clipped to [0, 1] because source policy uses preset='epic' / epic.geom_mean
            assert bool(np.all((t_mean >= 0.0) & (t_mean <= 1.0)))
            assert bool(np.all(np.isfinite(t_std)))
            assert bool(np.all(t_std >= 0.0))
            assert float(np.mean(t_std)) > 0.01

        # Verify exact weighted Welford std vs analytical formula!
        raw_p_by_eid: dict[int, np.ndarray] = {}
        for eid, (active_bases, scale, offset) in (
            (1, ("G", 1.0, 0.0)),
            (2, ("C", 0.9, 0.05)),
        ):
            arr = np.zeros((n_win, 2, seq_len), dtype=np.float64)
            for i, s in enumerate(aug_seqs):
                for pos, ch in enumerate(str(s)):
                    val = scale * (0.9 if ch in active_bases else 0.05) + offset
                    arr[i, 0, pos] = np.float32(val)
                    arr[i, 1, pos] = np.float32(val * 0.5)
            raw_p_by_eid[eid] = arr
        w = np.asarray(manifest.teacher_weights, dtype=np.float64)
        w = w / np.sum(w)
        p_ord = [raw_p_by_eid[eid] for eid in manifest.teacher_eval_ids]
        exp_mean = np.clip(w[0] * p_ord[0] + w[1] * p_ord[1], 0.0, 1.0)
        raw_mean = w[0] * p_ord[0] + w[1] * p_ord[1]
        exp_var = (w[0] * (p_ord[0] - raw_mean) ** 2 + w[1] * (p_ord[1] - raw_mean) ** 2) / (
            1.0 - float(np.sum(w**2))
        )
        exp_std = np.sqrt(np.maximum(exp_var, 0.0))
        with np.load(targets_npz, allow_pickle=False) as zf:
            np.testing.assert_allclose(zf["teacher_mean"], exp_mean, atol=1e-5)
            np.testing.assert_allclose(zf["teacher_std"], exp_std, atol=1e-5)

        # Also test profile .npz WITHOUT row_id (auto-synthesizes aug_000000...) &
        # resolving by source lab_id string without modifying source lab!
        assert not src_paths.ensembles_dir.exists()
        aug_no_rid = sandbox_tmp_dir / "aug_profile_no_rid.npz"
        np.savez(
            aug_no_rid,
            sequences=aug_seqs,
            targets=np.ones((n_win, 2, seq_len), dtype=np.float32),
        )
        out_dir2 = sandbox_tmp_dir / "aug_profile_out_no_rid"
        manifest2 = materialize_augmented_teacher_targets(
            source="teacher-aug-s2i",
            extra_inputs=aug_no_rid,
            output_dir=out_dir2,
            sandbox=BwrapSandbox(use_cgroups=False),
            weave_home=sandbox_tmp_dir / ".weave",
            eval_ids=[1, 2],
        )
        assert not src_paths.ensembles_dir.exists()
        assert manifest2.targets_file == "teacher_aug_targets.npz"
        with np.load(out_dir2 / "teacher_aug_targets.npz", allow_pickle=False) as zf2:
            assert [str(x) for x in np.asarray(zf2["row_id"]).tolist()] == [
                f"aug_{i:06d}" for i in range(n_win)
            ]
    finally:
        src_db.close()
        src_gdb.close()


def test_augmented_native_init_yaml_strips_targets_and_masks(tmp_path: Path) -> None:
    pool_dir = tmp_path / "native_aug"
    pool_dir.mkdir()
    (pool_dir / "genome.fa").write_text(">chr1\nACGTACGTACGT\n", encoding="utf-8")
    (pool_dir / "genome.fa.fai").write_text("chr1\t12\t6\t12\t13\n", encoding="utf-8")
    (pool_dir / "template.aug.bed").write_text("chr1\t0\t12\n", encoding="utf-8")
    np.save(pool_dir / "targets.npy", np.ones(12, dtype=np.float32))
    np.save(pool_dir / "rep1.npy", np.ones(12, dtype=np.float32))

    aug_yaml = pool_dir / "pool.init.yaml"
    aug_yaml.write_text(
        yaml.safe_dump(
            {
                "format": "seq2initiation_native_v1",
                "genome_fasta": "genome.fa",
                "template_bed": "template.aug.bed",
                "total_positions": 12,
                "targets": "targets.npy",
                "mask1": "mask1.npy",
                "rep1": "rep1.npy",
            }
        ),
        encoding="utf-8",
    )

    in_dir = tmp_path / "isolated_in"
    out_yaml, s_ids, p_rids, is_win = _prepare_unlabeled_augmented_inputs(
        extra_inputs=aug_yaml,
        target_kind=TargetKind.PROFILE_1D,
        id_column="row_id",
        strip_target_columns=["init"],
        protected_feature_columns=[],
        sealed_dirs=[tmp_path / "sealed"],
        prepared_list=[],
        in_dir=in_dir,
    )
    assert s_ids is None and p_rids is None and is_win is False
    assert stat.S_IMODE(in_dir.lstat().st_mode) == 0o700
    doc = yaml.safe_load(out_yaml.read_text(encoding="utf-8"))
    for forbidden in ("targets", "mask1", "rep1"):
        assert forbidden not in doc
    assert (in_dir / "genome.fa").is_file()
    assert (in_dir / "genome.fa.fai").is_file()
    assert (in_dir / "template.aug.bed").is_file()
    assert not (in_dir / "targets.npy").exists()
    assert not (in_dir / "rep1.npy").exists()


@pytest.mark.skipif(not _BWRAP_AVAILABLE, reason="bwrap unavailable")
def test_augmented_anti_leakage_symlinks_prefix_and_tamper_rejected(
    sandbox_tmp_dir: Path,
) -> None:
    tgt_paths = LabPaths.for_lab("sec-tgt", weave_home=sandbox_tmp_dir / ".weave")
    tgt_paths.ensure_dirs(create_worktree=True)

    raw_dir = sandbox_tmp_dir / "raw_sec_tgt"
    raw_dir.mkdir(parents=True, exist_ok=True)
    _build_gc_at_dataframe(24, seed=500, prefix="tr").to_parquet(
        raw_dir / "train.parquet", index=False
    )
    _build_gc_at_dataframe(20, seed=501, prefix="va").to_parquet(
        raw_dir / "val.parquet", index=False
    )
    _build_gc_at_dataframe(18, seed=502, prefix="ood").to_parquet(
        raw_dir / "ood_a.parquet", index=False
    )

    tgt_prep = SEQ2FUNC_TASK.prepare_dataset(
        DatasetBundle(
            train_path=raw_dir / "train.parquet",
            val_path=raw_dir / "val.parquet",
            ood_paths={"suite_a": raw_dir / "ood_a.parquet"},
        ),
        public_dir=tgt_paths.lab_home / "data",
        sealed_dir=tgt_paths.sealed_dir,
        seed=500,
    )
    tgt_policy = CampaignPolicy(
        lab_id="sec-tgt",
        task_name="seq2function",
        primary_metric="fragment_all.pearson_r",
        feedback_mode=FeedbackMode.FULL,
    )
    _write_policy(tgt_paths, tgt_policy)

    src_paths, _sp, _sprep, src_db, src_gdb = _setup_bwrap_scalar_source_lab(
        sandbox_tmp_dir, lab_id="sec-src", seed=505
    )
    try:
        spec = build_diversity_ensemble(
            src_paths, method="equal", max_members=2, n_cv_folds=4, ensemble_id="sec-ens"
        )
        spec_path = src_paths.ensembles_dir / "sec-ens.json"
        sandbox = BwrapSandbox(use_cgroups=False)
        valid_aug = sandbox_tmp_dir / "valid_aug.parquet"
        _build_gc_at_dataframe(10, seed=509, prefix="ok").to_parquet(valid_aug, index=False)
        out_dir = sandbox_tmp_dir / "sec_out"

        # 1. Invalid output_prefix values (path traversal, leading dot, slash, too long, empty)
        for bad_prefix in ("", "../escape", ".hidden", "sub/name", "a\\b", "x" * 65, "bad prefix"):
            with pytest.raises(ValueError, match="output_prefix"):
                materialize_augmented_teacher_targets(
                    source=spec_path,
                    extra_inputs=valid_aug,
                    output_dir=out_dir,
                    target_paths=tgt_paths,
                    target_policy=tgt_policy,
                    target_prepared=tgt_prep,
                    sandbox=sandbox,
                    output_prefix=bad_prefix,
                )

        # 2. Symlink at extra_inputs rejected
        sym_extra = sandbox_tmp_dir / "sym_extra.parquet"
        os.symlink(valid_aug, sym_extra)
        with pytest.raises(SymlinkViolationError):
            materialize_augmented_teacher_targets(
                source=spec_path,
                extra_inputs=sym_extra,
                output_dir=out_dir,
                target_paths=tgt_paths,
                target_policy=tgt_policy,
                target_prepared=tgt_prep,
                sandbox=sandbox,
            )

        # 3. Symlink at output_dir (and symlinked ancestor of output_dir) rejected
        real_out = sandbox_tmp_dir / "real_out_dir"
        real_out.mkdir()
        sym_out = sandbox_tmp_dir / "sym_out_dir"
        os.symlink(real_out, sym_out)
        with pytest.raises(SymlinkViolationError):
            materialize_augmented_teacher_targets(
                source=spec_path,
                extra_inputs=valid_aug,
                output_dir=sym_out,
                target_paths=tgt_paths,
                target_policy=tgt_policy,
                target_prepared=tgt_prep,
                sandbox=sandbox,
            )
        with pytest.raises(SymlinkViolationError):
            materialize_augmented_teacher_targets(
                source=spec_path,
                extra_inputs=valid_aug,
                output_dir=sym_out / "nested_child",
                target_paths=tgt_paths,
                target_policy=tgt_policy,
                target_prepared=tgt_prep,
                sandbox=sandbox,
            )

        # 3b. Symlink inside existing output_dir rejected
        out_with_sym = sandbox_tmp_dir / "out_with_inner_sym"
        out_with_sym.mkdir()
        os.symlink(valid_aug, out_with_sym / "dangling_link.parquet")
        with pytest.raises(SymlinkViolationError):
            materialize_augmented_teacher_targets(
                source=spec_path,
                extra_inputs=valid_aug,
                output_dir=out_with_sym,
                target_paths=tgt_paths,
                target_policy=tgt_policy,
                target_prepared=tgt_prep,
                sandbox=sandbox,
            )

        # 4. extra_inputs residing inside target or source sealed_dir rejected
        sealed_extra = tgt_paths.sealed_dir / "sneaky.parquet"
        _build_gc_at_dataframe(6, seed=511, prefix="snk").to_parquet(sealed_extra, index=False)
        with pytest.raises(DistillError, match="Anti-leakage"):
            materialize_augmented_teacher_targets(
                source=spec_path,
                extra_inputs=sealed_extra,
                output_dir=out_dir,
                target_paths=tgt_paths,
                target_policy=tgt_policy,
                target_prepared=tgt_prep,
                sandbox=sandbox,
            )
        src_sealed_extra = src_paths.sealed_dir / "src_sneaky.parquet"
        _build_gc_at_dataframe(6, seed=513, prefix="ssnk").to_parquet(
            src_sealed_extra, index=False
        )
        with pytest.raises(DistillError, match="Anti-leakage"):
            materialize_augmented_teacher_targets(
                source=spec_path,
                extra_inputs=src_sealed_extra,
                output_dir=out_dir,
                sandbox=sandbox,
            )

        # 5. extra_inputs matching val_inputs_path, val_labels_path, ood_inputs_paths,
        #    ood_labels_paths (even if placed outside sealed_dir!) rejected!
        outside_val_in = sandbox_tmp_dir / "ext_val_in.parquet"
        outside_val_lbl = sandbox_tmp_dir / "ext_val_lbl.parquet"
        outside_ood_in = sandbox_tmp_dir / "ext_ood_in.parquet"
        outside_ood_lbl = sandbox_tmp_dir / "ext_ood_lbl.parquet"
        for p in (outside_val_in, outside_val_lbl, outside_ood_in, outside_ood_lbl):
            _build_gc_at_dataframe(6, seed=512, prefix="ext").to_parquet(p, index=False)

        ext_prep = tgt_prep.model_copy(
            update={
                "val_inputs_path": outside_val_in,
                "val_labels_path": outside_val_lbl,
                "ood_inputs_paths": {"suite_a": outside_ood_in},
                "ood_labels_paths": {"suite_a": outside_ood_lbl},
            }
        )
        for forbidden_p in (outside_val_in, outside_val_lbl, outside_ood_in, outside_ood_lbl):
            with pytest.raises(DistillError, match="Anti-leakage"):
                materialize_augmented_teacher_targets(
                    source=spec_path,
                    extra_inputs=forbidden_p,
                    output_dir=out_dir,
                    target_paths=tgt_paths,
                    target_policy=tgt_policy,
                    target_prepared=ext_prep,
                    sandbox=sandbox,
                )

        # Hardlink to val_labels_path also rejected!
        hardlink_val = sandbox_tmp_dir / "hardlink_val.parquet"
        os.link(outside_val_lbl, hardlink_val)
        with pytest.raises(DistillError, match="Anti-leakage"):
            materialize_augmented_teacher_targets(
                source=spec_path,
                extra_inputs=hardlink_val,
                output_dir=out_dir,
                target_paths=tgt_paths,
                target_policy=tgt_policy,
                target_prepared=ext_prep,
                sandbox=sandbox,
            )

        # 6. output_dir inside sealed_dir rejected
        with pytest.raises(DistillError, match="Anti-leakage"):
            materialize_augmented_teacher_targets(
                source=spec_path,
                extra_inputs=valid_aug,
                output_dir=tgt_paths.sealed_dir / "leak_out",
                target_paths=tgt_paths,
                target_policy=tgt_policy,
                target_prepared=tgt_prep,
                sandbox=sandbox,
            )

        # 7. Task mismatch rejected
        wrong_policy = tgt_policy.model_copy(update={"task_name": "seq2initiation"})
        with pytest.raises(DistillError, match="Task mismatch"):
            materialize_augmented_teacher_targets(
                source=spec_path,
                extra_inputs=valid_aug,
                output_dir=out_dir,
                target_paths=tgt_paths,
                target_policy=wrong_policy,
                target_prepared=tgt_prep,
                sandbox=sandbox,
            )

        # 8. Tampered archive code_snapshot rejected fail-closed
        archived_predict = src_paths.archive_dir / "eval_0001" / "code_snapshot" / "predict.py"
        archived_predict.chmod(0o600)
        archived_predict.write_text("# tampered\n", encoding="utf-8")
        with pytest.raises(GraderError, match="SHA-256 mismatch"):
            materialize_augmented_teacher_targets(
                source=spec_path,
                extra_inputs=valid_aug,
                output_dir=out_dir,
                target_paths=tgt_paths,
                target_policy=tgt_policy,
                target_prepared=tgt_prep,
                sandbox=sandbox,
            )
        _ = spec
    finally:
        src_db.close()
        src_gdb.close()


@pytest.mark.skipif(not _BWRAP_AVAILABLE, reason="bwrap unavailable")
def test_remote_single_vm_batch_replay_delegation_and_fallback(
    sandbox_tmp_dir: Path,
) -> None:
    """Verify BOTH `materialize_augmented_teacher_targets` and `materialize_teacher_targets`
    delegate to `_replay_manifests_on_suites` in one call when present, and fall back to
    looping `_replay_manifest_on_suites` when absent!
    """
    src_paths, src_policy, _src_prep, src_db, src_gdb = _setup_bwrap_scalar_source_lab(
        sandbox_tmp_dir, lab_id="rem-src", seed=808
    )
    tgt_paths = LabPaths.for_lab("rem-tgt", weave_home=sandbox_tmp_dir / ".weave")
    tgt_paths.ensure_dirs(create_worktree=True)

    raw_tgt = sandbox_tmp_dir / "raw_rem_tgt"
    raw_tgt.mkdir(parents=True, exist_ok=True)
    tr_df = _build_gc_at_dataframe(16, seed=810, prefix="rtr")
    va_df = _build_gc_at_dataframe(12, seed=811, prefix="rva")
    tr_df.to_parquet(raw_tgt / "train.parquet", index=False)
    va_df.to_parquet(raw_tgt / "val.parquet", index=False)
    tgt_prep = SEQ2FUNC_TASK.prepare_dataset(
        DatasetBundle(
            train_path=raw_tgt / "train.parquet",
            val_path=raw_tgt / "val.parquet",
        ),
        public_dir=tgt_paths.lab_home / "data",
        sealed_dir=tgt_paths.sealed_dir,
        seed=810,
    )
    tgt_policy = src_policy.model_copy(update={"lab_id": "rem-tgt"})
    _write_policy(tgt_paths, tgt_policy)

    aug_df = _build_gc_at_dataframe(14, seed=812, prefix="raug")
    aug_path = sandbox_tmp_dir / "remote_aug.parquet"
    aug_df.to_parquet(aug_path, index=False)

    try:
        spec = build_diversity_ensemble(
            src_paths,
            method="equal",
            max_members=2,
            n_cv_folds=4,
            ensemble_id="rem-ens",
            seed=808,
        )
        spec_path = src_paths.ensembles_dir / "rem-ens.json"
        sandbox = BwrapSandbox(use_cgroups=False)

        # --- Part A: Grader HAS `_replay_manifests_on_suites` -> called ONCE with all K manifests!
        batch_calls: list[dict[str, Any]] = []
        single_calls: list[dict[str, Any]] = []

        class _BatchGrader:
            def _validate_sealed_test_backend_and_gpu(
                self, *, backend: str, gpu: str | None, gpu_pool: Any
            ) -> tuple[list[str] | None, str | None]:
                return (["L4"], gpu or "L4")

            def _replay_manifests_on_suites(
                self,
                manifests: list[EvalArchiveManifest],
                suite_inputs: list[tuple[str, Path, Path | None]],
                *,
                pred_ext: str,
                replay_scratch: Path,
                backend: str,
                primary_gpu: str | None,
                target_pool: list[str] | None,
                acquire_timeout_s: float | None,
                separate_eval_vm: bool,
                allow_over_budget: bool,
                stop_event: Any = None,
                on_wait_event: Any = None,
            ) -> tuple[dict[int, dict[str, Path]], dict[int, dict[str, float]], str | None]:
                batch_calls.append(
                    {
                        "eval_ids": [m.eval_id for m in manifests],
                        "suite_names": [s[0] for s in suite_inputs],
                        "backend": backend,
                        "primary_gpu": primary_gpu,
                        "separate_eval_vm": separate_eval_vm,
                        "allow_over_budget": allow_over_budget,
                    }
                )
                replay_scratch.mkdir(parents=True, exist_ok=True)
                preds_by_eval: dict[int, dict[str, Path]] = {}
                infer_by_eval: dict[int, dict[str, float]] = {}
                for m in manifests:
                    preds_by_eval[m.eval_id] = {}
                    infer_by_eval[m.eval_id] = {}
                    for suite_name, in_entry, _mount_dir in suite_inputs:
                        in_df = pd.read_parquet(in_entry)
                        assert "y" not in in_df.columns
                        out_p = replay_scratch / f"m{m.eval_id}_{suite_name}{pred_ext}"
                        vals = np.full(len(in_df), float(m.eval_id) * 0.75, dtype=np.float64)
                        pd.DataFrame(
                            {"row_id": in_df["row_id"].tolist(), "y": vals}
                        ).to_parquet(out_p, index=False)
                        preds_by_eval[m.eval_id][suite_name] = out_p
                        infer_by_eval[m.eval_id][suite_name] = 0.5
                return preds_by_eval, infer_by_eval, primary_gpu

            def _replay_manifest_on_suites(self, *args: Any, **kwargs: Any) -> Any:
                single_calls.append({"args": args, "kwargs": kwargs})
                raise AssertionError("Should NOT call single-manifest replay when batch exists")

        class _FakeDaemon:
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                self.grader = _BatchGrader()
                self.verified = False

            def __enter__(self) -> _FakeDaemon:
                return self

            def __exit__(self, *exc: Any) -> None:
                return None

            def verify_integrity(self) -> None:
                self.verified = True

        with patch("weave.lab.engine.LabDaemon", _FakeDaemon):
            aug_out = sandbox_tmp_dir / "rem_aug_out"
            aug_manifest = materialize_augmented_teacher_targets(
                source=spec_path,
                extra_inputs=aug_path,
                output_dir=aug_out,
                target_paths=tgt_paths,
                target_policy=tgt_policy,
                target_prepared=tgt_prep,
                sandbox=sandbox,
                backend="colab",
                gpu="L4",
                separate_eval_vm=True,
                allow_over_budget=True,
            )
            train_manifest = materialize_teacher_targets(
                source=spec_path,
                target_paths=tgt_paths,
                target_policy=tgt_policy,
                target_prepared=tgt_prep,
                sandbox=sandbox,
                backend="colab",
                gpu="L4",
                separate_eval_vm=True,
                allow_over_budget=True,
            )

        assert len(single_calls) == 0
        assert len(batch_calls) == 2
        assert batch_calls[0]["eval_ids"] == [m.eval_id for m in spec.members]
        assert batch_calls[0]["suite_names"] == ["distill_aug"]
        assert batch_calls[0]["backend"] == "colab"
        assert batch_calls[0]["separate_eval_vm"] is True
        assert batch_calls[1]["eval_ids"] == [m.eval_id for m in spec.members]
        assert batch_calls[1]["suite_names"] == ["distill_train"]

        # Equal weights across eval_id 1 (0.75) and eval_id 2 (1.50) -> unclipped mean=1.125
        aug_res = pd.read_parquet(aug_out / aug_manifest.targets_file)
        np.testing.assert_allclose(aug_res["y__teacher_mean"].to_numpy(), 1.125, atol=1e-12)
        tr_res = pd.read_parquet(tgt_prep.train_path.parent / train_manifest.targets_file)
        np.testing.assert_allclose(tr_res["y__teacher_mean"].to_numpy(), 1.125, atol=1e-12)

        # Also verify clipping to [0, 1] when require_unit_interval=True!
        clip_policy = tgt_policy.model_copy(
            update={"task_config": {"require_unit_interval": True}}
        )
        with patch("weave.lab.engine.LabDaemon", _FakeDaemon):
            clip_out = sandbox_tmp_dir / "rem_aug_clip_out"
            clip_manifest = materialize_augmented_teacher_targets(
                source=spec_path,
                extra_inputs=aug_path,
                output_dir=clip_out,
                target_paths=tgt_paths,
                target_policy=clip_policy,
                target_prepared=tgt_prep,
                sandbox=sandbox,
                backend="colab",
                gpu="L4",
            )
        clip_res = pd.read_parquet(clip_out / clip_manifest.targets_file)
        np.testing.assert_allclose(clip_res["y__teacher_mean"].to_numpy(), 1.0, atol=1e-12)

        # --- Part B: Legacy Grader WITHOUT `_replay_manifests_on_suites` -> clean fallback loop!
        fallback_eids: list[tuple[str, int]] = []

        class _LegacySingleGrader:
            def _validate_sealed_test_backend_and_gpu(
                self, *, backend: str, gpu: str | None, gpu_pool: Any
            ) -> tuple[list[str] | None, str | None]:
                return (None, gpu or "T4")

            def _replay_manifest_on_suites(
                self,
                manifest: EvalArchiveManifest,
                suite_inputs: list[tuple[str, Path, Path | None]],
                *,
                pred_ext: str,
                replay_scratch: Path,
                backend: str,
                primary_gpu: str | None,
                target_pool: list[str] | None,
                acquire_timeout_s: float | None,
                separate_eval_vm: bool,
                allow_over_budget: bool,
                stop_event: Any = None,
                on_wait_event: Any = None,
            ) -> tuple[dict[str, Path], dict[str, float], str | None]:
                replay_scratch.mkdir(parents=True, exist_ok=True)
                preds_map: dict[str, Path] = {}
                infer_map: dict[str, float] = {}
                for suite_name, in_entry, _mount_dir in suite_inputs:
                    fallback_eids.append((suite_name, manifest.eval_id))
                    in_df = pd.read_parquet(in_entry)
                    out_p = replay_scratch / f"single_{manifest.eval_id}_{suite_name}{pred_ext}"
                    vals = np.full(len(in_df), float(manifest.eval_id) * 0.5, dtype=np.float64)
                    pd.DataFrame(
                        {"row_id": in_df["row_id"].tolist(), "y": vals}
                    ).to_parquet(out_p, index=False)
                    preds_map[suite_name] = out_p
                    infer_map[suite_name] = 0.2
                return preds_map, infer_map, primary_gpu

        class _LegacyFakeDaemon:
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                self.grader = _LegacySingleGrader()

            def __enter__(self) -> _LegacyFakeDaemon:
                return self

            def __exit__(self, *exc: Any) -> None:
                return None

            def verify_integrity(self) -> None:
                return None

        with patch("weave.lab.engine.LabDaemon", _LegacyFakeDaemon):
            aug_fb_out = sandbox_tmp_dir / "rem_aug_fallback_out"
            aug_fb = materialize_augmented_teacher_targets(
                source=spec_path,
                extra_inputs=aug_path,
                output_dir=aug_fb_out,
                target_paths=tgt_paths,
                target_policy=tgt_policy,
                target_prepared=tgt_prep,
                sandbox=sandbox,
                backend="ssh",
            )
            tr_fb = materialize_teacher_targets(
                source=spec_path,
                target_paths=tgt_paths,
                target_policy=tgt_policy,
                target_prepared=tgt_prep,
                sandbox=sandbox,
                backend="ssh",
            )

        assert fallback_eids == [
            ("distill_aug", spec.members[0].eval_id),
            ("distill_aug", spec.members[1].eval_id),
            ("distill_train", spec.members[0].eval_id),
            ("distill_train", spec.members[1].eval_id),
        ]
        fb_aug_df = pd.read_parquet(aug_fb_out / aug_fb.targets_file)
        np.testing.assert_allclose(fb_aug_df["y__teacher_mean"].to_numpy(), 0.75, atol=1e-12)
        fb_tr_df = pd.read_parquet(tgt_prep.train_path.parent / tr_fb.targets_file)
        np.testing.assert_allclose(fb_tr_df["y__teacher_mean"].to_numpy(), 0.75, atol=1e-12)
    finally:
        src_db.close()
        src_gdb.close()


@pytest.mark.skipif(not _BWRAP_AVAILABLE, reason="bwrap sandbox unavailable")
def test_augmented_distill_stages_readonly_inputs_blocks_content_leakage_and_audits_cli(
    sandbox_tmp_dir: Path,
) -> None:
    """Verify staged `*_inputs.*`, content-level val/test leak audit, prompt, & CLI guards."""
    import fcntl

    from typer.testing import CliRunner

    from weave.agents.base import AgentContext
    from weave.agents.prompt import build_coordinator_prompt, build_runtime_prompt
    from weave.cli.app import app
    from weave.tasks.seq2function.splits import reverse_complement

    sandbox = BwrapSandbox(use_cgroups=False)
    src_paths, _src_policy, src_prep, src_db, src_gdb = _setup_bwrap_scalar_source_lab(
        sandbox_tmp_dir, lab_id="leak-audit-src", seed=333
    )
    try:
        spec = build_diversity_ensemble(
            src_paths,
            method="simplex",
            max_members=2,
            n_cv_folds=4,
            ensemble_id="leak-audit-ens",
            seed=333,
        )
        spec_path = src_paths.ensembles_dir / f"{spec.ensemble_id}.json"

        tgt_paths = LabPaths.for_lab("leak-audit-tgt", weave_home=sandbox_tmp_dir / ".weave")
        tgt_paths.ensure_dirs(create_worktree=True)
        raw_tgt = sandbox_tmp_dir / "raw_leak_tgt"
        raw_tgt.mkdir(parents=True, exist_ok=True)
        _build_gc_at_dataframe(30, seed=444, prefix="lt_tr").to_parquet(
            raw_tgt / "train.parquet", index=False
        )
        _build_gc_at_dataframe(24, seed=445, prefix="lt_va").to_parquet(
            raw_tgt / "val.parquet", index=False
        )
        tgt_prep = SEQ2FUNC_TASK.prepare_dataset(
            DatasetBundle(
                train_path=raw_tgt / "train.parquet",
                val_path=raw_tgt / "val.parquet",
            ),
            public_dir=tgt_paths.lab_home / "data",
            sealed_dir=tgt_paths.sealed_dir,
            seed=444,
        )
        atomic_write_text(
            tgt_paths.sealed_dir / "prepared_splits.json",
            tgt_prep.model_dump_json(indent=2) + "\n",
            mode=0o600,
        )
        tgt_policy = CampaignPolicy(
            lab_id="leak-audit-tgt",
            task_name="seq2function",
            primary_metric="fragment_all.pearson_r",
            feedback_mode=FeedbackMode.FULL,
        )
        _write_policy(tgt_paths, tgt_policy)
        # Ensure target lab has an initialized DB + valid ledger chain for CLI audit tests
        tgt_db = LabDB(tgt_paths.db_path)
        try:
            tgt_db.set_meta("prepared_splits", tgt_prep.model_dump(mode="json"))
            LedgerStore(tgt_paths, tgt_db, tgt_policy.feedback_mode).append_event(
                "anchor", tgt_policy.lab_id, {"trivial": {"primary_score": 0.0}}
            )
        finally:
            tgt_db.close()

        # 1. Content-level val leakage via copied file (different inode!) MUST fail closed!
        val_copy = sandbox_tmp_dir / "copied_val_new_inode.parquet"
        pd.read_parquet(tgt_prep.val_labels_path)[["row_id", "sequence"]].to_parquet(
            val_copy, index=False
        )
        with pytest.raises(DistillError, match=r"Anti-leakage violation.*validation"):
            materialize_augmented_teacher_targets(
                source=spec_path,
                extra_inputs=val_copy,
                output_dir=tgt_prep.train_path.parent,
                target_paths=tgt_paths,
                target_policy=tgt_policy,
                target_prepared=tgt_prep,
                sandbox=sandbox,
            )

        # 2. Reverse-complement of a val sequence inside augmented pool MUST fail closed!
        val_first_seq = str(pd.read_parquet(tgt_prep.val_labels_path)["sequence"].iloc[0])
        rc_pool = _build_gc_at_dataframe(12, seed=777, prefix="rc_aug")[["row_id", "sequence"]]
        rc_pool.loc[0, "sequence"] = reverse_complement(val_first_seq)
        rc_pq = sandbox_tmp_dir / "rc_leaky_pool.parquet"
        rc_pool.to_parquet(rc_pq, index=False)
        with pytest.raises(DistillError, match=r"Anti-leakage violation.*validation"):
            materialize_augmented_teacher_targets(
                source=spec_path,
                extra_inputs=rc_pq,
                output_dir=tgt_prep.train_path.parent,
                target_paths=tgt_paths,
                target_policy=tgt_policy,
                target_prepared=tgt_prep,
                sandbox=sandbox,
            )

        # 3. Held-out test sequence inside augmented pool MUST fail closed even in standalone mode!
        test_seq = str(
            pd.read_parquet(src_prep.ood_labels_paths["heldout_test"])["sequence"].iloc[0]
        )
        test_leak_df = _build_gc_at_dataframe(10, seed=778, prefix="te_aug")[
            ["row_id", "sequence"]
        ]
        test_leak_df.loc[0, "sequence"] = test_seq
        test_leak_pq = sandbox_tmp_dir / "test_leaky_pool.parquet"
        test_leak_df.to_parquet(test_leak_pq, index=False)
        with pytest.raises(DistillError, match=r"Anti-leakage violation.*heldout_test"):
            materialize_augmented_teacher_targets(
                source=spec_path,
                extra_inputs=test_leak_pq,
                output_dir=sandbox_tmp_dir / "standalone_should_stay_empty",
                sandbox=sandbox,
            )

        # 4. Clean augmented pool stages 0o444 `*_inputs.parquet` + prompt surfaces <= 220 words!
        clean_aug = _build_gc_at_dataframe(16, seed=888, prefix="ok_aug")
        clean_aug["target"] = -9999.0
        clean_pq = sandbox_tmp_dir / "clean_aug.parquet"
        clean_aug.to_parquet(clean_pq, index=False)

        mf = materialize_augmented_teacher_targets(
            source=spec_path,
            extra_inputs=clean_pq,
            output_dir=tgt_prep.train_path.parent,
            target_paths=tgt_paths,
            target_policy=tgt_policy,
            target_prepared=tgt_prep,
            sandbox=sandbox,
            output_prefix="pool_a",
        )
        assert mf.inputs_file == "pool_a_inputs.parquet"
        assert mf.inputs_sha256 is not None and len(mf.inputs_sha256) == 64
        staged_in = tgt_prep.train_path.parent / "pool_a_inputs.parquet"
        assert stat.S_IMODE(os.lstat(staged_in).st_mode) == 0o444
        staged_df = pd.read_parquet(staged_in)
        assert "target" not in staged_df.columns and "y" not in staged_df.columns
        assert staged_df["row_id"].tolist() == clean_aug["row_id"].tolist()

        # Verify runtime + coordinator prompts advertise augmented pool cleanly under 220 words
        priors_dir = sandbox_tmp_dir / "priors_check"
        priors_dir.mkdir(parents=True, exist_ok=True)
        (priors_dir / "INDEX.md").write_text("# Priors\n", encoding="utf-8")
        (tgt_prep.train_path.parent / "teacher_manifest.json").write_text(
            mf.model_dump_json() + "\n", encoding="utf-8"
        )
        ctx = AgentContext(
            lab_id=tgt_policy.lab_id,
            session_mode="episodic",
            worktree_dir=tgt_paths.worktree_dir,
            host_state_dir=sandbox_tmp_dir / "state",
            train_data_dir=tgt_prep.train_path.parent,
            val_inputs_dir=tgt_prep.val_inputs_path.parent,
            records_dir=tgt_paths.records_dir,
            task_brief_path=tgt_paths.lab_home / "ro_docs" / "task" / "brief.md",
            compute_docs_dir=tgt_paths.lab_home / "ro_docs" / "compute",
            priors_dir=priors_dir,
        )
        rt_prompt = build_runtime_prompt(ctx, use_host_paths=False)
        n_words = len(rt_prompt.split())
        assert n_words <= 220, f"Prompt exceeded 220 words ({n_words})"
        assert "/lab/data/train/pool_a_manifest.json" in rt_prompt
        coord_prompt = build_coordinator_prompt(
            ctx,
            round_id=1,
            target_branches=4,
            max_parallel_branches=2,
            use_host_paths=False,
        )
        assert "/lab/data/train/pool_a_manifest.json" in coord_prompt

        # 5. CLI `weave distill-label --lab-id` blocks while daemon.lock is held and on bad policy
        runner = CliRunner()
        tgt_paths.run_dir.mkdir(parents=True, exist_ok=True)
        lock_file = tgt_paths.run_dir / "daemon.lock"
        lock_fd = os.open(lock_file, os.O_CREAT | os.O_RDWR, 0o600)
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            res_busy = runner.invoke(
                app,
                [
                    "distill-label",
                    "--teachers",
                    str(spec_path),
                    "--inputs",
                    str(clean_pq),
                    "--lab-id",
                    tgt_policy.lab_id,
                    "--labs-root",
                    str(sandbox_tmp_dir / ".weave"),
                ],
            )
            assert res_busy.exit_code != 0
            assert "daemon is actively running" in res_busy.output.lower()
        finally:
            fcntl.flock(lock_fd, fcntl.LOCK_UN)
            os.close(lock_fd)

        # Tampering with target policy.sha256 MUST make `weave distill-label --lab-id` fail closed!
        orig_sha = tgt_paths.policy_sha256_path.read_text(encoding="utf-8")
        try:
            tgt_paths.policy_sha256_path.write_text("0" * 64 + "\n", encoding="utf-8")
            res_bad_pol = runner.invoke(
                app,
                [
                    "distill-label",
                    "--teachers",
                    str(spec_path),
                    "--inputs",
                    str(clean_pq),
                    "--lab-id",
                    tgt_policy.lab_id,
                    "--labs-root",
                    str(sandbox_tmp_dir / ".weave"),
                ],
            )
            assert res_bad_pol.exit_code != 0
        finally:
            tgt_paths.policy_sha256_path.write_text(orig_sha, encoding="utf-8")
    finally:
        src_db.close()
        src_gdb.close()
