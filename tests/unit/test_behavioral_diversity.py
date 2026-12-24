"""Comprehensive unit & integration tests for Milestone 3 (Behavioral Diversity Core #2)."""

from __future__ import annotations

import gzip
import json
import os
import stat
import subprocess
import sys
import threading
import tracemalloc
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import yaml

from weave.lab.db import GlobalLeaseDB, LabDB
from weave.lab.diversity import (
    MAX_SAMPLE,
    NUM_BINS,
    build_streaming_error_signature,
    compute_signature_binned_corr,
    compute_signature_error_corr,
    load_error_signature,
    save_error_signature,
    select_representative_priors,
)
from weave.lab.grader import BlindedGrader, EvalRequest
from weave.lab.leases import LeaseManager
from weave.lab.ledger import LedgerStore
from weave.lab.workspace import WorkspaceManager
from weave.paths import LabPaths, SymlinkViolationError
from weave.sandbox import BwrapSandbox
from weave.tasks.base import DatasetBundle, PreparedSplitFiles
from weave.tasks.registry import get_task
from weave.tasks.seq2initiation.fasta import write_contigs_with_fai
from weave.types import (
    CampaignPolicy,
    EgressProfile,
    EvalIsolationMode,
    FeedbackMode,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_dna_sequences(rng: np.random.Generator, n: int, length: int = 48) -> list[str]:
    bases = np.array(["A", "C", "G", "T"])
    return ["".join(bases[rng.integers(0, 4, size=length)].tolist()) for _ in range(n)]


def _gc_signal(seq: str) -> float:
    s = seq.upper()
    return (s.count("G") + s.count("C")) / max(1, len(s))


def _write_bed_gz(path: Path, rows: list[tuple[str, int, int, str]]) -> None:
    lines = [f"{chrom}\t{start}\t{end}\t.\t0\t{strand}\n" for chrom, start, end, strand in rows]
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        handle.writelines(lines)


def _make_seq2func_prepared(root: Path, *, seed: int = 11, n_val: int = 40) -> PreparedSplitFiles:
    rng = np.random.default_rng(seed)
    raw_dir = root / "raw_s2f"
    raw_dir.mkdir(parents=True, exist_ok=True)
    tr_seqs = _make_dna_sequences(rng, 30, 48)
    va_seqs = _make_dna_sequences(rng, n_val, 48)

    tr_df = pd.DataFrame(
        {
            "row_id": [f"tr_{i}" for i in range(len(tr_seqs))],
            "sequence": tr_seqs,
            "feat_id": [f"tf_{i // 2}" for i in range(len(tr_seqs))],
            "chrom": ["chr1"] * len(tr_seqs),
            "target": [3.0 * _gc_signal(s) - 1.0 for s in tr_seqs],
        }
    )
    va_df = pd.DataFrame(
        {
            "row_id": [f"va_{i}" for i in range(len(va_seqs))],
            "sequence": va_seqs,
            "feat_id": [f"vf_{i // 4}" for i in range(len(va_seqs))],
            "chrom": ["chr2"] * len(va_seqs),
            "target": [
                3.0 * _gc_signal(s) - 1.0 + float(rng.normal(0.0, 0.03)) for s in va_seqs
            ],
        }
    )
    tr_path = raw_dir / "train.parquet"
    va_path = raw_dir / "val.parquet"
    tr_df.to_parquet(tr_path, index=False)
    va_df.to_parquet(va_path, index=False)
    task = get_task("seq2function")
    return task.prepare_dataset(
        DatasetBundle(train_path=tr_path, val_path=va_path),
        public_dir=root / "public",
        sealed_dir=root / "sealed",
        seed=seed,
    )


def _make_seq2init_windowed_prepared(
    root: Path,
    *,
    n_win: int = 16,
    win_len: int = 128,
    multitrack: bool = False,
    with_mask1: bool = True,
    preset: str = "epic",
    seed: int = 23,
) -> PreparedSplitFiles:
    rng = np.random.default_rng(seed)
    raw = root / "raw_s2i_win"
    raw.mkdir(parents=True, exist_ok=True)
    bases = np.array(list("ACGT"))
    tr_seqs = ["".join(rng.choice(bases, size=win_len)) for _ in range(10)]
    va_seqs = ["".join(rng.choice(bases, size=win_len)) for _ in range(n_win)]

    if multitrack:
        tr_shape: tuple[int, ...] = (10, 2, 2, win_len)
        va_shape: tuple[int, ...] = (n_win, 2, 2, win_len)
        track_names = np.asarray(["cap_a", "cap_b"])
    else:
        tr_shape = (10, 2, win_len)
        va_shape = (n_win, 2, win_len)
        track_names = np.asarray(["signal"])

    if preset == "epic":
        tr_y = (rng.uniform(0.0, 1.0, size=tr_shape) > 0.7).astype(np.float32) * rng.uniform(
            0.1, 1.0, size=tr_shape
        ).astype(np.float32)
        va_y = (rng.uniform(0.0, 1.0, size=va_shape) > 0.7).astype(np.float32) * rng.uniform(
            0.1, 1.0, size=va_shape
        ).astype(np.float32)
    else:
        tr_y = (rng.uniform(0.0, 1.0, size=tr_shape) > 0.7).astype(np.float32) * rng.uniform(
            1.0, 10.0, size=tr_shape
        ).astype(np.float32)
        va_y = (rng.uniform(0.0, 1.0, size=va_shape) > 0.7).astype(np.float32) * rng.uniform(
            1.0, 10.0, size=va_shape
        ).astype(np.float32)

    tr_npz = raw / "train.npz"
    va_npz = raw / "val.npz"
    np.savez(
        tr_npz,
        sequences=np.asarray(tr_seqs),
        targets=tr_y,
        contigs=np.asarray(["chr1"] * 10),
        track_names=track_names,
    )
    va_kw: dict[str, Any] = {
        "sequences": np.asarray(va_seqs),
        "targets": va_y,
        "contigs": np.asarray(["chr2"] * n_win),
        "track_names": track_names,
    }
    if with_mask1:
        # Leave some positions masked out (~mask1)
        m1 = np.ones(va_shape, dtype=np.bool_)
        m1[..., :8] = False
        va_kw["mask1"] = m1
    np.savez(va_npz, **va_kw)

    task = get_task("seq2initiation")
    return task.prepare_dataset(
        DatasetBundle(
            train_path=tr_npz,
            val_path=va_npz,
            task_config={"preset": preset, "require_unit_interval": (preset == "epic")},
        ),
        public_dir=root / "public",
        sealed_dir=root / "sealed",
        seed=seed,
    )


def _make_seq2init_native_prepared(
    root: Path,
    *,
    contig_len: int = 2000,
    multitrack: bool = False,
    with_mask1: bool = False,
    preset: str = "epic",
    seed: int = 31,
) -> PreparedSplitFiles:
    rng = np.random.default_rng(seed)
    raw = root / "raw_s2i_native"
    raw.mkdir(parents=True, exist_ok=True)
    bases = np.array(list("ACGT"))

    def _build_split(name: str, chrom: str) -> Path:
        sdir = raw / name
        sdir.mkdir(parents=True, exist_ok=True)
        fa_path = sdir / "genome.fa"
        write_contigs_with_fai({chrom: "".join(rng.choice(bases, size=contig_len))}, fa_path)
        half = contig_len
        ivs = [
            (chrom, 0, half, "+"),
            (chrom, 0, half, "-"),
        ]
        bed_path = sdir / f"template.{name}.bed.gz"
        _write_bed_gz(bed_path, ivs)
        total_pos = 2 * half
        shape = (2, total_pos) if multitrack else (total_pos,)
        t_names = ["cap_a", "cap_b"] if multitrack else ["signal"]
        if preset == "epic":
            y = (rng.uniform(0.0, 1.0, size=shape) > 0.75).astype(np.float32) * rng.uniform(
                0.1, 1.0, size=shape
            ).astype(np.float32)
        else:
            y = (rng.uniform(0.0, 1.0, size=shape) > 0.75).astype(np.float32) * rng.uniform(
                1.0, 8.0, size=shape
            ).astype(np.float32)
        np.save(sdir / "targets.npy", y, allow_pickle=False)
        manifest: dict[str, Any] = {
            "format": "seq2initiation_native_v1",
            "species": "synthetic",
            "assembly": "syn1",
            "genome_fasta": "genome.fa",
            "template_bed": bed_path.name,
            "csrna_track": "targets.npy",
            "track_name": t_names[0],
        }
        if with_mask1:
            m1 = np.ones(total_pos, dtype=np.bool_)
            m1[::10] = False
            np.save(sdir / "mask1.npy", m1, allow_pickle=False)
            manifest["mask1_track"] = "mask1.npy"
        yaml_path = sdir / f"{name}.init.yaml"
        yaml_path.write_text(yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8")
        return yaml_path

    tr_yaml = _build_split("train", "chr1")
    va_yaml = _build_split("val", "chr2")
    task = get_task("seq2initiation")
    return task.prepare_dataset(
        DatasetBundle(
            train_path=tr_yaml,
            val_path=va_yaml,
            task_config={
                "preset": preset,
                "require_unit_interval": (preset == "epic"),
                "profile_window_bp": 500,
            },
        ),
        public_dir=root / "public",
        sealed_dir=root / "sealed",
        seed=seed,
    )


# ---------------------------------------------------------------------------
# 1. Diversity core & streaming memory-bound unit tests
# ---------------------------------------------------------------------------


def test_streaming_signature_exact_and_large_memmap_memory_bound(tmp_path: Path) -> None:
    # Exact regime (<= 262,144)
    rng = np.random.default_rng(1)
    yt = rng.normal(0.0, 1.0, size=10_000).astype(np.float32)
    yp = yt + rng.normal(0.2, 0.5, size=10_000).astype(np.float32)
    sig = build_streaming_error_signature(yt, yp, chunk_size=3_000)
    expected_e = yp.astype(np.float64) - yt.astype(np.float64)

    assert sig["signature_kind"] == "exact"
    assert sig["n_active"] == 10_000
    assert sig["residual_sample"].dtype == np.float32
    assert sig["residual_sample"].shape == (10_000,)
    np.testing.assert_allclose(sig["residual_sample"], expected_e.astype(np.float32), rtol=1e-6)
    assert sig["binned_residuals"].shape == (NUM_BINS,)
    assert sig["binned_counts"].shape == (NUM_BINS,)
    assert int(np.sum(sig["binned_counts"])) == 10_000
    assert sig["residual_mean"] == pytest.approx(float(np.mean(expected_e)), abs=1e-6)
    assert sig["residual_std"] == pytest.approx(float(np.std(expected_e)), abs=1e-6)

    # Save & load with 0444 permissions and symlink guards
    sig_path = tmp_path / "error_signature.npz"
    save_error_signature(sig_path, sig)
    assert stat.S_IMODE(os.lstat(sig_path).st_mode) == 0o444
    loaded = load_error_signature(sig_path)
    assert loaded["signature_kind"] == "exact"
    assert loaded["n_active"] == 10_000
    np.testing.assert_allclose(loaded["residual_sample"], sig["residual_sample"])

    link_path = tmp_path / "link_sig.npz"
    link_path.symlink_to(sig_path)
    with pytest.raises(SymlinkViolationError):
        load_error_signature(link_path)
    with pytest.raises(SymlinkViolationError):
        save_error_signature(link_path, sig)

    # Streaming large memmap array (> 262,144 elements, e.g. 6,000,000 float32 = 24 MiB/arr,
    # full float64 would be 48 MiB+; verify peak Python heap allocations stay well below 32 MiB!)
    n_large = 6_000_000
    yt_mm = np.memmap(tmp_path / "yt.npy", dtype=np.float32, mode="w+", shape=(n_large,))
    yp_mm = np.memmap(tmp_path / "yp.npy", dtype=np.float32, mode="w+", shape=(n_large,))
    yt_mm[:] = 0.25
    yp_mm[:] = 0.25
    # Put varied signal across chunks
    yt_mm[::17] = 1.0
    yp_mm[::13] = 0.6
    yt_mm.flush()
    yp_mm.flush()

    tracemalloc.start()
    try:
        large_sig = build_streaming_error_signature(yt_mm, yp_mm, chunk_size=500_000)
        _cur, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert large_sig["signature_kind"] == "streaming_binned_sample"
    assert large_sig["n_active"] == n_large
    assert large_sig["residual_sample"].shape == (MAX_SAMPLE,)
    assert large_sig["binned_residuals"].shape == (NUM_BINS,)
    assert int(np.sum(large_sig["binned_counts"])) == n_large
    # Must NOT materialize full 6M float64 residual array (48+ MiB); peak stays < 24 MiB.
    assert peak_bytes < 24 * 1024 * 1024, f"Peak traced RAM too high: {peak_bytes / 1e6:.2f} MiB"


def test_signature_error_corr_binned_fallback_and_edge_cases() -> None:
    # 1. Exact/sample correlation: identical, anti-correlated, orthogonal
    sig_pos = build_streaming_error_signature(
        np.zeros(200, dtype=np.float32),
        np.linspace(-1.0, 1.0, 200, dtype=np.float32),
    )
    sig_neg = build_streaming_error_signature(
        np.zeros(200, dtype=np.float32),
        np.linspace(1.0, -1.0, 200, dtype=np.float32),
    )
    assert compute_signature_error_corr(sig_pos, sig_pos) == pytest.approx(1.0)
    assert compute_signature_error_corr(sig_pos, sig_neg) == pytest.approx(-1.0)

    # 2. Mismatched lengths or n_active -> None
    sig_other = build_streaming_error_signature(
        np.zeros(100, dtype=np.float32),
        np.linspace(-1.0, 1.0, 100, dtype=np.float32),
    )
    assert compute_signature_error_corr(sig_pos, sig_other) is None

    # Mismatched n_active even when residual_sample lengths both equal MAX_SAMPLE
    sig_big_a = {
        "residual_sample": np.linspace(0.0, 1.0, 50, dtype=np.float32),
        "binned_residuals": np.linspace(0.0, 1.0, 10, dtype=np.float64),
        "binned_counts": np.full(10, 100, dtype=np.int64),
        "n_active": 1000,
    }
    sig_big_b = {**sig_big_a, "n_active": 1001}
    assert compute_signature_error_corr(sig_big_a, sig_big_b) is None

    # 3. < 2 elements or zero variance everywhere -> None
    sig_tiny = build_streaming_error_signature(np.array([0.0]), np.array([0.1]))
    assert compute_signature_error_corr(sig_tiny, sig_tiny) is None

    sig_zero_all = {
        "residual_sample": np.zeros(50, dtype=np.float32),
        "binned_residuals": np.zeros(10, dtype=np.float64),
        "binned_counts": np.full(10, 5, dtype=np.int64),
        "n_active": 50,
    }
    assert compute_signature_error_corr(sig_zero_all, sig_zero_all) is None

    # 4. Zero-variance residual_sample falls back to binned_residuals / binned_counts!
    sig_sparse_a = {
        "residual_sample": np.zeros(100, dtype=np.float32),
        "binned_residuals": np.array([0.0, 0.2, 0.4, 0.8, 1.0], dtype=np.float64),
        "binned_counts": np.array([1000, 1000, 500, 1000, 1000], dtype=np.int64),
        "n_active": 4500,
    }
    sig_sparse_b = {
        "residual_sample": np.zeros(100, dtype=np.float32),
        "binned_residuals": np.array([1.0, 0.8, 0.6, 0.2, 0.0], dtype=np.float64),
        "binned_counts": np.array([1000, 1000, 500, 1000, 1000], dtype=np.int64),
        "n_active": 4500,
    }
    fallback_corr = compute_signature_error_corr(sig_sparse_a, sig_sparse_b)
    assert fallback_corr == pytest.approx(-1.0)
    assert compute_signature_binned_corr(sig_sparse_a, sig_sparse_b) == pytest.approx(-1.0)

    # 5. When residual_sample HAS variance, binned_residuals is NOT used as fallback
    sig_non_const_sample = {
        "residual_sample": np.linspace(0.0, 1.0, 10, dtype=np.float32),
        "binned_residuals": np.linspace(1.0, 0.0, 5, dtype=np.float64),
        "binned_counts": np.full(5, 2, dtype=np.int64),
        "n_active": 10,
    }
    sig_same_sample = {
        "residual_sample": np.linspace(0.0, 1.0, 10, dtype=np.float32),
        "binned_residuals": np.linspace(0.0, 1.0, 5, dtype=np.float64),
        "binned_counts": np.full(5, 2, dtype=np.int64),
        "n_active": 10,
    }
    assert compute_signature_error_corr(sig_non_const_sample, sig_same_sample) == pytest.approx(1.0)


def test_select_representative_priors_caps_at_32_and_includes_branch_leaders() -> None:
    priors: list[dict[str, Any]] = []
    # 20 branches x 3 evals each = 60 priors -> must select most_comp + other branches + cap 32
    eid = 1
    for b_idx in range(20):
        b_name = f"b{b_idx:02d}"
        for s_idx, score in enumerate((0.5, 0.9 - 0.01 * b_idx, 0.6)):
            priors.append(
                {
                    "eval_id": eid,
                    "branch_id": b_name,
                    "primary_score": score if s_idx != 1 else 0.95,
                }
            )
            eid += 1
    selected = select_representative_priors(
        priors,
        most_complementary_eval_id=5,
        current_branch_id="b00",
        higher_is_better=True,
        max_pairs=32,
    )
    assert len(selected) == 32
    sel_ids = [int(p["eval_id"]) for p in selected]
    assert 5 in sel_ids
    assert len(set(sel_ids)) == 32


# ---------------------------------------------------------------------------
# 2. TaskSpec hooks: seq2function & seq2initiation
# ---------------------------------------------------------------------------


def test_seq2function_hooks_alignment_and_blend_gain_both_directions(tmp_path: Path) -> None:
    prepared = _make_seq2func_prepared(tmp_path, n_val=50)
    task = get_task("seq2function")
    val_labels = pd.read_parquet(prepared.val_labels_path)
    y_true = val_labels["target"].to_numpy(dtype=np.float64)

    # Create complementary errors: pred_a = y_true + delta, pred_b = y_true - delta
    rng = np.random.default_rng(99)
    delta = rng.normal(0.0, 0.35, size=len(y_true))
    y_a = y_true + delta
    y_b = y_true - delta

    # Shuffle rows in pred_a to verify row_id alignment!
    perm_idx = rng.permutation(len(y_true))
    preds_a_path = tmp_path / "preds_a.parquet"
    preds_b_path = tmp_path / "preds_b.parquet"
    pd.DataFrame(
        {
            "row_id": val_labels["row_id"].iloc[perm_idx].tolist(),
            "target": y_a[perm_idx],
        }
    ).to_parquet(preds_a_path, index=False)
    pd.DataFrame(
        {
            "row_id": val_labels["row_id"].tolist(),
            "target": y_b,
        }
    ).to_parquet(preds_b_path, index=False)

    sig_a_path = tmp_path / "sig_a.npz"
    sig_b_path = tmp_path / "sig_b.npz"
    task.build_error_signature(prepared, preds_a_path, sig_a_path)  # type: ignore[attr-defined]
    task.build_error_signature(prepared, preds_b_path, sig_b_path)  # type: ignore[attr-defined]

    sig_a = load_error_signature(sig_a_path)
    sig_b = load_error_signature(sig_b_path)
    assert compute_signature_error_corr(sig_a, sig_b) == pytest.approx(-1.0, abs=1e-5)

    # higher_is_better=True (fragment_all.pearson_r): 50/50 blend recovers y_true -> r == 1.0
    gain_pearson = task.compute_pair_blend_gain(  # type: ignore[attr-defined]
        prepared,
        preds_a_path,
        preds_b_path,
        primary_metric="fragment_all.pearson_r",
    )
    assert gain_pearson is not None
    assert gain_pearson["higher_is_better"] is True
    assert gain_pearson["blend_score"] == pytest.approx(1.0, abs=1e-8)
    assert gain_pearson["blend_gain"] > 0.0

    # higher_is_better=False (fragment_all.rmse): 50/50 blend has rmse ~0.0 -> POSITIVE blend_gain!
    gain_rmse = task.compute_pair_blend_gain(  # type: ignore[attr-defined]
        prepared,
        preds_a_path,
        preds_b_path,
        primary_metric="fragment_all.rmse",
    )
    assert gain_rmse is not None
    assert gain_rmse["higher_is_better"] is False
    assert gain_rmse["blend_score"] == pytest.approx(0.0, abs=1e-8)
    assert gain_rmse["best_single_score"] > 0.1
    assert gain_rmse["blend_gain"] == pytest.approx(gain_rmse["best_single_score"], abs=1e-8)
    assert gain_rmse["blend_gain"] > 0.0


def test_seq2initiation_windowed_hooks_and_mask1_and_blend(tmp_path: Path) -> None:
    prepared = _make_seq2init_windowed_prepared(
        tmp_path, n_win=12, win_len=64, multitrack=True, with_mask1=True, preset="general"
    )
    task = get_task("seq2initiation")
    with np.load(prepared.val_labels_path, allow_pickle=False) as vl:
        y_true = np.asarray(vl["targets"], dtype=np.float64)
        row_id = np.asarray(vl["row_id"])
        mask1 = np.asarray(vl["mask1"], dtype=bool)

    rng = np.random.default_rng(77)
    noise = rng.uniform(-0.2, 0.2, size=y_true.shape)
    y_a = np.maximum(0.0, y_true + noise).astype(np.float32)
    y_b = np.maximum(0.0, y_true - noise).astype(np.float32)

    pa = tmp_path / "preds_a.npz"
    pb = tmp_path / "preds_b.npz"
    np.savez(pa, row_id=row_id, preds=y_a)
    np.savez(pb, row_id=row_id, preds=y_b)

    sig_a_path = tmp_path / "sig_a.npz"
    sig_b_path = tmp_path / "sig_b.npz"
    meta_a = task.build_error_signature(prepared, pa, sig_a_path)  # type: ignore[attr-defined]
    task.build_error_signature(prepared, pb, sig_b_path)  # type: ignore[attr-defined]
    assert meta_a["n_active"] == int(np.count_nonzero(mask1))

    sig_a = load_error_signature(sig_a_path)
    sig_b = load_error_signature(sig_b_path)
    corr = compute_signature_error_corr(sig_a, sig_b)
    assert corr is not None and corr < 0.0

    # Windowed active.* and multiscale.* fit in <= 262,144 elements and return real blend_gain
    for metric in ("profile.geom_mean", "active.cosine", "multiscale.10bp_pearson"):
        res = task.compute_pair_blend_gain(  # type: ignore[attr-defined]
            prepared,
            pa,
            pb,
            primary_metric=metric,
            sig_a_path=sig_a_path,
            sig_b_path=sig_b_path,
            task_config={"preset": "general"},
        )
        assert res is not None, f"Expected blend result for {metric}"
        assert np.isfinite(res["blend_score"])
        assert np.isfinite(res["blend_gain"])


def test_seq2initiation_native_large_streaming_and_active_returns_none(tmp_path: Path) -> None:
    # Build native dataset with > 262,144 elements (e.g. contig_len=200_000 -> 400_000 positions)
    prepared = _make_seq2init_native_prepared(
        tmp_path, contig_len=200_000, multitrack=False, with_mask1=True, preset="epic"
    )
    task = get_task("seq2initiation")
    with np.load(prepared.val_labels_path, allow_pickle=False) as vl:
        y_true = np.asarray(vl["targets"], dtype=np.float32)
        mask1 = np.asarray(vl["mask1"], dtype=bool)
    assert y_true.size == 400_000

    rng = np.random.default_rng(101)
    # Use shared anti-correlated noise offset centered around 0.2 on negative/background bases
    # so clipping to [0, 1] preserves complementary errors between y_a and y_b.
    noise = rng.normal(0.0, 0.06, size=y_true.shape)
    y_a = np.clip(np.where(y_true > 0.0, y_true, 0.12) + noise, 0.0, 1.0).astype(np.float32)
    y_b = np.clip(np.where(y_true > 0.0, y_true, 0.12) - noise, 0.0, 1.0).astype(np.float32)

    pa = tmp_path / "nat_a.npz"
    pb = tmp_path / "nat_b.npz"
    np.savez(pa, preds=y_a)
    np.savez(pb, preds=y_b)

    sig_a_path = tmp_path / "nat_sig_a.npz"
    sig_b_path = tmp_path / "nat_sig_b.npz"
    tracemalloc.start()
    try:
        meta_a = task.build_error_signature(prepared, pa, sig_a_path)  # type: ignore[attr-defined]
        _cur, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert meta_a["signature_kind"] == "streaming_binned_sample"
    assert meta_a["n_active"] == int(np.count_nonzero(mask1))
    assert peak_bytes < 32 * 1024 * 1024

    task.build_error_signature(prepared, pb, sig_b_path)  # type: ignore[attr-defined]
    sig_a = load_error_signature(sig_a_path)
    sig_b = load_error_signature(sig_b_path)
    corr = compute_signature_error_corr(sig_a, sig_b)
    assert corr is not None and corr < 0.0

    # epic.geom_mean evaluates on deterministic sample S -> returns real blend gain
    epic_blend = task.compute_pair_blend_gain(  # type: ignore[attr-defined]
        prepared,
        pa,
        pb,
        primary_metric="epic.geom_mean",
        sig_a_path=sig_a_path,
        sig_b_path=sig_b_path,
        task_config={"preset": "epic"},
    )
    assert epic_blend is not None
    assert epic_blend["blend_gain"] > 0.0

    # active.*, multiscale.*, strand.* on > 262,144 elements MUST return None (never substitute!)
    for contiguous_metric in ("active.jsd", "multiscale.10bp_pearson", "strand.dir_r"):
        res = task.compute_pair_blend_gain(  # type: ignore[attr-defined]
            prepared,
            pa,
            pb,
            primary_metric=contiguous_metric,
            sig_a_path=sig_a_path,
            sig_b_path=sig_b_path,
        )
        assert res is None, f"{contiguous_metric} must return None when total_elems > 262,144"


# ---------------------------------------------------------------------------
# 3. Zone 1 `_grade_worker` (`python -I`) non-finite guard, lazy sig, tie-break
# ---------------------------------------------------------------------------


def test_grade_worker_skips_diversity_on_non_finite_and_lazy_generates_priors(
    tmp_path: Path,
) -> None:
    prepared = _make_seq2func_prepared(tmp_path, n_val=32)
    val_labels = pd.read_parquet(prepared.val_labels_path)
    y_true = val_labels["target"].to_numpy(dtype=np.float64)

    delta = np.linspace(-0.25, 0.25, len(y_true), dtype=np.float64)
    p1 = tmp_path / "p1.parquet"
    p2 = tmp_path / "p2.parquet"
    p_nan = tmp_path / "p_nan.parquet"
    pd.DataFrame({"row_id": val_labels["row_id"], "target": y_true + delta}).to_parquet(
        p1, index=False
    )
    pd.DataFrame({"row_id": val_labels["row_id"], "target": y_true - delta}).to_parquet(
        p2, index=False
    )
    nan_vals = y_true.copy()
    nan_vals[0] = float("nan")
    pd.DataFrame({"row_id": val_labels["row_id"], "target": nan_vals}).to_parquet(
        p_nan, index=False
    )

    def _run_worker(req_payload: dict[str, Any], tag: str) -> dict[str, Any]:
        req_file = tmp_path / f"req_{tag}.json"
        out_file = tmp_path / f"out_{tag}.json"
        req_file.write_text(json.dumps(req_payload), encoding="utf-8")
        proc = subprocess.run(
            [
                sys.executable,
                "-I",
                "-m",
                "weave.lab._grade_worker",
                "--request",
                str(req_file),
                "--output",
                str(out_file),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr
        return dict(json.loads(out_file.read_text(encoding="utf-8")))

    # Non-finite prediction -> primary_score is None, diversity is None, no signature written
    nan_sig_out = tmp_path / "nan_sig.npz"
    res_nan = _run_worker(
        {
            "mode": "val",
            "task_name": "seq2function",
            "prepared_splits": prepared.model_dump(mode="json"),
            "predictions_path": str(p_nan),
            "primary_metric": "fragment_all.pearson_r",
            "n_resamples": 0,
            "signature_out_path": str(nan_sig_out),
            "prior_evals": [],
        },
        "nan",
    )
    assert res_nan["report"]["primary_score"] is None
    assert res_nan["diversity"] is None
    assert not nan_sig_out.exists()

    # Two identical priors (eval_id 2 and eval_id 1 passed unsorted) -> tie-break lowest eval_id (1)
    # and lazy-generates missing prior signatures from preds_path!
    curr_sig_out = tmp_path / "curr_sig.npz"
    res_tie = _run_worker(
        {
            "mode": "val",
            "task_name": "seq2function",
            "prepared_splits": prepared.model_dump(mode="json"),
            "predictions_path": str(p2),
            "primary_metric": "fragment_all.pearson_r",
            "n_resamples": 0,
            "signature_out_path": str(curr_sig_out),
            "prior_evals": [
                {
                    "eval_id": 2,
                    "branch_id": "b2",
                    "primary_score": 0.9,
                    "signature_path": str(tmp_path / "missing_2.npz"),
                    "preds_path": str(p1),
                },
                {
                    "eval_id": 1,
                    "branch_id": "b1",
                    "primary_score": 0.9,
                    "signature_path": None,
                    "preds_path": str(p1),
                },
            ],
        },
        "tie",
    )
    div = res_tie["diversity"]
    assert div is not None
    assert curr_sig_out.is_file()
    assert div["n_prior_compared"] == 2
    assert div["most_complementary_eval_id"] == 1
    assert div["most_complementary_error_corr"] == pytest.approx(-1.0, abs=1e-5)
    assert div["max_error_corr_to_prior"] == pytest.approx(-1.0, abs=1e-5)
    assert len(div["pairs"]) == 2


# ---------------------------------------------------------------------------
# 4. BlindedGrader end-to-end integration: seq2function, seq2initiation, redaction, policy_lock
# ---------------------------------------------------------------------------


_S2F_PREDICT = """from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd

def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    df = pd.read_parquet(args.input)
    if "target" in df.columns:
        raise RuntimeError("LEAKAGE: target in input")
    cfg = json.loads((args.checkpoint / "checkpoint.json").read_text(encoding="utf-8"))
    gc_w = float(cfg.get("gc_weight", 3.0))
    a_w = float(cfg.get("a_weight", 0.0))
    bias = float(cfg.get("bias", -1.0))
    preds = []
    for seq in df["sequence"].tolist():
        s = str(seq).upper()
        gc = (s.count("G") + s.count("C")) / max(1, len(s))
        a_frac = s.count("A") / max(1, len(s))
        preds.append(gc_w * gc + a_w * a_frac + bias)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    out_df = pd.DataFrame({"row_id": df["row_id"], "target": np.asarray(preds, dtype=np.float64)})
    out_df.to_parquet(args.output, index=False)

if __name__ == "__main__":
    main()
"""


def _setup_grader(
    paths: LabPaths,
    *,
    task_name: str,
    prepared: PreparedSplitFiles,
    policy: CampaignPolicy,
    predict_script: str,
) -> tuple[BlindedGrader, LabDB, GlobalLeaseDB, LeaseManager, WorkspaceManager]:
    paths.ensure_dirs(create_worktree=False)
    paths.policy_path.write_text(policy.canonical_json() + "\n", encoding="utf-8")
    paths.policy_sha256_path.write_text(policy.canonical_sha256() + "\n", encoding="utf-8")

    db = LabDB(paths.db_path)
    global_db = GlobalLeaseDB(paths.global_leases_db)
    db.set_meta("prepared_splits", prepared.model_dump(mode="json"))
    ledger = LedgerStore(paths, db, policy.feedback_mode)
    task = get_task(task_name)
    trivial = task.compute_trivial_floor(
        prepared, primary_metric=policy.primary_metric, task_config=policy.task_config
    )
    ledger.write_anchors({"trivial": trivial})

    ws = WorkspaceManager(paths, lab_id=policy.lab_id, db=db)
    ws.init_greenfield({"predict.py": predict_script, "requirements.txt": "numpy\npandas\n"})
    lease_mgr = LeaseManager(
        global_db,
        policy.lab_id,
        {},
        max_budget=max(100.0, policy.max_compute_budget),
        reserve_budget=policy.reserve_budget,
        auto_start_reaper=False,
    )
    sandbox = BwrapSandbox(use_cgroups=False)
    policy_lock = threading.RLock()
    grader = BlindedGrader(
        paths,
        policy,
        task,
        sandbox,
        ws,
        ledger,
        lease_mgr,
        prepared_splits=prepared,
        n_bootstrap_resamples=10,
        policy_lock=policy_lock,
    )
    return grader, db, global_db, lease_mgr, ws


def test_blinded_grader_diversity_seq2function_and_zero_label_leakage(
    tmp_lab_paths: LabPaths,
) -> None:
    prepared = _make_seq2func_prepared(tmp_lab_paths.lab_home / "prep", n_val=36)
    policy = CampaignPolicy(
        lab_id=tmp_lab_paths.lab_home.name,
        task_name="seq2function",
        primary_metric="fragment_all.pearson_r",
        higher_is_better=True,
        allowed_backends=["local"],
        max_val_evals=10,
        feedback_mode=FeedbackMode.FULL,
        eval_isolation_mode=EvalIsolationMode.STRICT_BLIND,
        egress_profile=EgressProfile.OFFLINE,
        rc_consistency_enabled=False,
    )
    grader, db, gdb, _lm, _ws = _setup_grader(
        tmp_lab_paths,
        task_name="seq2function",
        prepared=prepared,
        policy=policy,
        predict_script=_S2F_PREDICT,
    )
    try:
        wt = tmp_lab_paths.worktree_dir
        for name, cfg in (
            ("c1", {"gc_weight": 2.0, "a_weight": 0.9, "bias": -0.5}),
            ("c2", {"gc_weight": 2.0, "a_weight": -0.9, "bias": -0.5}),
            ("c3", {"gc_weight": 2.1, "a_weight": 0.88, "bias": -0.5}),
        ):
            cdir = wt / "checkpoints" / name
            cdir.mkdir(parents=True, exist_ok=True)
            (cdir / "checkpoint.json").write_text(json.dumps(cfg), encoding="utf-8")

        raw1, ag1 = grader.run_val_eval(EvalRequest(checkpoint="checkpoints/c1"))
        assert raw1.eval_id == 1
        assert ag1.max_error_corr_to_prior is None
        assert ag1.most_complementary_eval_id is None
        assert (tmp_lab_paths.archive_dir / "eval_0001" / "error_signature.npz").is_file()
        assert stat.S_IMODE(
            os.lstat(tmp_lab_paths.archive_dir / "eval_0001" / "error_signature.npz").st_mode
        ) == 0o444

        raw2, ag2 = grader.run_val_eval(EvalRequest(checkpoint="checkpoints/c2"))
        assert raw2.eval_id == 2
        assert ag2.most_complementary_eval_id == 1
        assert ag2.max_error_corr_to_prior is not None
        assert ag2.most_complementary_error_corr is not None
        assert "diversity" in ag2.secondary_metrics
        assert "pairs" not in ag2.secondary_metrics["diversity"]

        raw3, ag3 = grader.run_val_eval(EvalRequest(checkpoint="checkpoints/c3"))
        assert raw3.eval_id == 3
        # c3 is near-identical to c1 -> most complementary must be c2 (eval_id=2)
        assert ag3.most_complementary_eval_id == 2
        assert ag3.max_error_corr_to_prior is not None
        assert ag3.most_complementary_error_corr is not None
        assert ag3.max_error_corr_to_prior > ag3.most_complementary_error_corr

        pairs = db.list_eval_diversity_pairs(primary_metric="fragment_all.pearson_r")
        assert {(p["eval_a"], p["eval_b"]) for p in pairs} == {(1, 2), (1, 3), (2, 3)}
        p12 = next(p for p in pairs if p["eval_a"] == 1 and p["eval_b"] == 2)
        assert p12["blend_gain"] is not None and p12["blend_gain"] > 0.0

        # Zero validation labels or signature artifacts leak to Zone 2 records or worktree
        for rec_dir in (tmp_lab_paths.records_dir, tmp_lab_paths.sanitized_records_dir, wt):
            assert not list(rec_dir.rglob("error_signature.npz"))
            assert not list(rec_dir.rglob("val_labels*"))

        # Test update_policy under policy_lock works and updates in-memory policy
        amended = policy.model_copy(update={"max_val_evals": 20})
        tmp_lab_paths.policy_path.write_text(amended.canonical_json() + "\n", encoding="utf-8")
        tmp_lab_paths.policy_sha256_path.write_text(
            amended.canonical_sha256() + "\n", encoding="utf-8"
        )
        grader.update_policy(amended)
        assert grader.policy.max_val_evals == 20
        grader._verify_policy_integrity()
    finally:
        db.close()
        gdb.close()


@pytest.mark.parametrize(
    "mode", [FeedbackMode.LADDER, FeedbackMode.THRESHOLDOUT]
)
def test_blinded_grader_redacts_diversity_under_ladder_and_thresholdout(
    tmp_lab_paths: LabPaths,
    mode: FeedbackMode,
) -> None:
    prepared = _make_seq2func_prepared(tmp_lab_paths.lab_home / "prep", n_val=36)
    policy = CampaignPolicy(
        lab_id=tmp_lab_paths.lab_home.name,
        task_name="seq2function",
        primary_metric="fragment_all.pearson_r",
        higher_is_better=True,
        allowed_backends=["local"],
        max_val_evals=10,
        feedback_mode=mode,
        ladder_step=0.25,
        eval_isolation_mode=EvalIsolationMode.STRICT_BLIND,
        egress_profile=EgressProfile.OFFLINE,
        rc_consistency_enabled=False,
    )
    grader, db, gdb, _lm, _ws = _setup_grader(
        tmp_lab_paths,
        task_name="seq2function",
        prepared=prepared,
        policy=policy,
        predict_script=_S2F_PREDICT,
    )
    try:
        wt = tmp_lab_paths.worktree_dir
        for name, cfg in (
            ("c1", {"gc_weight": 2.0, "a_weight": 0.9, "bias": -0.5}),
            ("c2", {"gc_weight": 2.02, "a_weight": -0.9, "bias": -0.5}),
        ):
            cdir = wt / "checkpoints" / name
            cdir.mkdir(parents=True, exist_ok=True)
            (cdir / "checkpoint.json").write_text(json.dumps(cfg), encoding="utf-8")

        _raw1, _ag1 = grader.run_val_eval(EvalRequest(checkpoint="checkpoints/c1", oof_score=0.7))
        raw2, ag2 = grader.run_val_eval(EvalRequest(checkpoint="checkpoints/c2", oof_score=0.7))

        # Raw Zone 1 receipt retains diversity fields
        assert raw2.most_complementary_eval_id == 1
        assert raw2.max_error_corr_to_prior is not None
        assert "diversity" in raw2.secondary_metrics

        # Agent-facing receipt MUST redact diversity fields & secondary_metrics under
        # both LADDER (when non-improving -> redacted=True) and THRESHOLDOUT.
        assert ag2.redacted is True
        assert ag2.max_error_corr_to_prior is None
        assert ag2.most_complementary_eval_id is None
        assert ag2.most_complementary_error_corr is None
        assert ag2.secondary_metrics == {}

        stored_san = db.get_sanitized_eval(2)
        assert stored_san is not None
        assert stored_san.max_error_corr_to_prior is None
        assert stored_san.most_complementary_eval_id is None
        assert stored_san.most_complementary_error_corr is None
        assert stored_san.secondary_metrics == {}
    finally:
        db.close()
        gdb.close()


_S2I_WINDOWED_PREDICT = """from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np

def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    with np.load(args.input, allow_pickle=False) as zf:
        row_id = np.asarray(zf["row_id"])
        seqs = [str(s) for s in zf["sequences"].tolist()]
    cfg = json.loads((args.checkpoint / "checkpoint.json").read_text(encoding="utf-8"))
    bias = float(cfg.get("bias", 0.1))
    gc_scale = float(cfg.get("gc_scale", 0.2))
    n_win = len(seqs)
    win_len = len(seqs[0])
    preds = np.full((n_win, 2, win_len), bias, dtype=np.float32)
    for i, seq in enumerate(seqs):
        for j, ch in enumerate(seq.upper()):
            if ch in ("G", "C"):
                preds[i, :, j] += gc_scale
    preds = np.clip(preds, 0.0, 1.0)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.output, row_id=row_id, preds=preds)

if __name__ == "__main__":
    main()
"""


def test_blinded_grader_diversity_seq2initiation_windowed(tmp_lab_paths: LabPaths) -> None:
    prepared = _make_seq2init_windowed_prepared(
        tmp_lab_paths.lab_home / "prep",
        n_win=8,
        win_len=64,
        multitrack=False,
        with_mask1=True,
        preset="epic",
    )
    policy = CampaignPolicy(
        lab_id=tmp_lab_paths.lab_home.name,
        task_name="seq2initiation",
        primary_metric="epic.geom_mean",
        higher_is_better=True,
        allowed_backends=["local"],
        max_val_evals=10,
        feedback_mode=FeedbackMode.FULL,
        eval_isolation_mode=EvalIsolationMode.STRICT_BLIND,
        egress_profile=EgressProfile.OFFLINE,
        rc_consistency_enabled=False,
        task_config={"preset": "epic", "require_unit_interval": True},
    )
    grader, db, gdb, _lm, _ws = _setup_grader(
        tmp_lab_paths,
        task_name="seq2initiation",
        prepared=prepared,
        policy=policy,
        predict_script=_S2I_WINDOWED_PREDICT,
    )
    try:
        wt = tmp_lab_paths.worktree_dir
        for name, cfg in (
            ("s1", {"bias": 0.1, "gc_scale": 0.3}),
            ("s2", {"bias": 0.4, "gc_scale": -0.2}),
        ):
            cdir = wt / "checkpoints" / name
            cdir.mkdir(parents=True, exist_ok=True)
            (cdir / "checkpoint.json").write_text(json.dumps(cfg), encoding="utf-8")

        raw1, _ = grader.run_val_eval(EvalRequest(checkpoint="checkpoints/s1"))
        raw2, ag2 = grader.run_val_eval(EvalRequest(checkpoint="checkpoints/s2"))
        assert raw1.eval_id == 1
        assert raw2.eval_id == 2
        assert ag2.most_complementary_eval_id == 1
        assert ag2.max_error_corr_to_prior is not None
        assert ag2.most_complementary_error_corr is not None
        assert (tmp_lab_paths.archive_dir / "eval_0001" / "error_signature.npz").is_file()
        assert (tmp_lab_paths.archive_dir / "eval_0002" / "error_signature.npz").is_file()
        pairs = db.list_eval_diversity_pairs(primary_metric="epic.geom_mean")
        assert len(pairs) == 1
        assert pairs[0]["eval_a"] == 1 and pairs[0]["eval_b"] == 2
        assert pairs[0]["error_corr"] == pytest.approx(ag2.most_complementary_error_corr)
    finally:
        db.close()
        gdb.close()


_S2I_NATIVE_PREDICT = """from __future__ import annotations
import argparse, gzip, json
from pathlib import Path
import numpy as np
import yaml

def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    manifest = yaml.safe_load(args.input.read_text(encoding="utf-8"))
    if "targets" in manifest:
        raise RuntimeError("LEAKAGE: targets in native val input")
    total_pos = int(manifest["total_positions"])
    cfg = json.loads((args.checkpoint / "checkpoint.json").read_text(encoding="utf-8"))
    base = float(cfg.get("base", 0.1))
    slope = float(cfg.get("slope", 0.3))
    arr = np.clip(
        base + slope * np.linspace(0.0, 1.0, total_pos, dtype=np.float32), 0.0, 1.0
    ).astype(np.float32)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.output, preds=arr)

if __name__ == "__main__":
    main()
"""


def test_blinded_grader_diversity_seq2initiation_native_and_non_finite_skip(
    tmp_lab_paths: LabPaths,
) -> None:
    prepared = _make_seq2init_native_prepared(
        tmp_lab_paths.lab_home / "prep",
        contig_len=2000,
        multitrack=False,
        with_mask1=True,
        preset="epic",
    )
    policy = CampaignPolicy(
        lab_id=tmp_lab_paths.lab_home.name,
        task_name="seq2initiation",
        primary_metric="epic.geom_mean",
        higher_is_better=True,
        allowed_backends=["local"],
        max_val_evals=10,
        feedback_mode=FeedbackMode.FULL,
        eval_isolation_mode=EvalIsolationMode.STRICT_BLIND,
        egress_profile=EgressProfile.OFFLINE,
        rc_consistency_enabled=False,
        task_config={"preset": "epic", "require_unit_interval": True},
    )
    grader, db, gdb, _lm, _ws = _setup_grader(
        tmp_lab_paths,
        task_name="seq2initiation",
        prepared=prepared,
        policy=policy,
        predict_script=_S2I_NATIVE_PREDICT,
    )
    try:
        wt = tmp_lab_paths.worktree_dir
        for name, cfg in (
            ("n1", {"base": 0.05, "slope": 0.5}),
            ("n2", {"base": 0.55, "slope": -0.5}),
        ):
            cdir = wt / "checkpoints" / name
            cdir.mkdir(parents=True, exist_ok=True)
            (cdir / "checkpoint.json").write_text(json.dumps(cfg), encoding="utf-8")

        raw1, ag1 = grader.run_val_eval(EvalRequest(checkpoint="checkpoints/n1"))
        assert raw1.eval_id == 1
        assert ag1.primary_score is not None
        assert (tmp_lab_paths.archive_dir / "eval_0001" / "error_signature.npz").is_file()

        raw2, ag2 = grader.run_val_eval(EvalRequest(checkpoint="checkpoints/n2"))
        assert raw2.eval_id == 2
        assert ag2.most_complementary_eval_id == 1
        assert ag2.most_complementary_error_corr is not None
        assert (tmp_lab_paths.archive_dir / "eval_0002" / "error_signature.npz").is_file()
        pairs = db.list_eval_diversity_pairs(primary_metric="epic.geom_mean")
        assert len(pairs) == 1
        assert pairs[0]["eval_a"] == 1 and pairs[0]["eval_b"] == 2
        assert pairs[0]["blend_gain"] is not None

        # Out-of-unit-interval (>1.0) prediction -> primary_score is None -> skips signature
        nan_cfg = wt / "checkpoints" / "n_nan"
        nan_cfg.mkdir(parents=True, exist_ok=True)
        (nan_cfg / "checkpoint.json").write_text(
            json.dumps({"base": 2.0, "slope": 0.0}),
            encoding="utf-8",
        )
        bad_pol_wt = wt / "predict.py"
        bad_pol_wt.write_text(
            _S2I_NATIVE_PREDICT.replace(
                "np.clip(\n"
                "        base + slope * np.linspace(0.0, 1.0, total_pos, dtype=np.float32), "
                "0.0, 1.0\n    )",
                "np.full(total_pos, 2.0, dtype=np.float32)",
            ),
            encoding="utf-8",
        )
        raw3, ag3 = grader.run_val_eval(EvalRequest(checkpoint="checkpoints/n_nan"))
        assert raw3.primary_score is None
        assert ag3.max_error_corr_to_prior is None
        assert ag3.most_complementary_eval_id is None
        assert "diversity" not in ag3.secondary_metrics
        assert not (tmp_lab_paths.archive_dir / "eval_0003" / "error_signature.npz").exists()
    finally:
        db.close()
        gdb.close()

