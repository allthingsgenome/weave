"""Unit tests for `seq2initiation` submission exporter/validator, TaskSpec, brief, and templates."""

from __future__ import annotations

import gzip
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

from weave.tasks.base import DatasetBundle, TaskSpec, resolve_task_default_primary_metric
from weave.tasks.registry import get_task, list_tasks
from weave.tasks.seq2initiation.fasta import write_contigs_with_fai
from weave.types import TargetKind


def _write_bed_gz(path: Path, rows: list[tuple[str, int, int, str]]) -> None:
    lines = [f"{chrom}\t{start}\t{end}\t.\t0\t{strand}\n" for chrom, start, end, strand in rows]
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        handle.writelines(lines)


def test_epic_submission_roundtrip_validation_and_bed_rle(tmp_path: Path) -> None:
    from weave.tasks.seq2initiation.submission import (
        convert_submission_to_bed,
        validate_epic_submission,
        write_epic_submission,
    )

    # 11 positions across 3 template intervals:
    # chr1 [0, 4) + : [0.0, 0.000001 -> 0, 0.123004 -> 0.123, 0.123]
    # chr1 [10, 13) +: [0.123, 1.0, 1.0]
    # chr1 [0, 4) - : [0.0, 0.25, 0.25, 0.0]
    preds = np.array(
        [0.0, 1e-7, 0.123004, 0.123, 0.123, 1.0, 1.0, 0.0, 0.25, 0.25, 0.0],
        dtype=np.float64,
    )
    sub_gz = tmp_path / "submission.txt.gz"
    stats = write_epic_submission(preds, sub_gz)
    assert stats["n_positions"] == 11
    assert stats["n_nonzero"] == 7
    assert stats["uncompressed_bytes"] <= 11 * 9
    assert sub_gz.is_file()

    with gzip.open(sub_gz, "rt", encoding="utf-8") as handle:
        lines = [line.rstrip("\n") for line in handle]
    assert lines == [
        "0",
        "0",
        "0.123",
        "0.123",
        "0.123",
        "1",
        "1",
        "0",
        "0.25",
        "0.25",
        "0",
    ]

    val_info = validate_epic_submission(sub_gz, expected_length=11)
    assert val_info["valid"] is True
    assert val_info["n_positions"] == 11
    assert val_info["n_nonzero"] == 7

    # Reject wrong expected_length
    with pytest.raises(ValueError, match=r"length|lines|count"):
        validate_epic_submission(sub_gz, expected_length=10)

    # Reject invalid lines
    for bad_text in ("0\n1.2\n", "0\n0.123456\n", "0\n-0.1\n", "0\n.5\n", "0\n1.01\n", "0\nnan\n"):
        bad_gz = tmp_path / "bad.txt.gz"
        with gzip.open(bad_gz, "wt", encoding="utf-8") as handle:
            handle.write(bad_text)
        with pytest.raises(ValueError):
            validate_epic_submission(bad_gz, expected_length=2)

    # Reject uncompressed byte cap (> expected_length * 9)
    bloated_gz = tmp_path / "bloated.txt.gz"
    with gzip.open(bloated_gz, "wt", encoding="utf-8") as handle:
        handle.write("0.00000000\n")  # 11 bytes > 1 * 9
    with pytest.raises(ValueError):
        validate_epic_submission(bloated_gz, expected_length=1)

    # Reject non-unit-interval or non-finite inputs to writer
    with pytest.raises(ValueError):
        write_epic_submission(np.array([0.0, 1.05]), tmp_path / "over.txt.gz")
    with pytest.raises(ValueError):
        write_epic_submission(np.array([0.0, np.nan]), tmp_path / "nan.txt.gz")

    # Convert to RLE BED (all runs vs skip_zeros=True)
    tpl_bed = tmp_path / "template.test.bed.gz"
    _write_bed_gz(
        tpl_bed,
        [
            ("chr1", 0, 4, "+"),
            ("chr1", 10, 13, "+"),
            ("chr1", 0, 4, "-"),
        ],
    )
    bed_all = tmp_path / "track_all.bed.gz"
    n_rows_all = convert_submission_to_bed(sub_gz, tpl_bed, bed_all, skip_zeros=False)
    with gzip.open(bed_all, "rt", encoding="utf-8") as handle:
        bed_lines_all = [line.rstrip("\n").split("\t") for line in handle]
    assert n_rows_all == len(bed_lines_all) == 7
    assert bed_lines_all == [
        ["chr1", "0", "2", ".", "0", "+"],
        ["chr1", "2", "4", ".", "0.123", "+"],
        ["chr1", "10", "11", ".", "0.123", "+"],
        ["chr1", "11", "13", ".", "1", "+"],
        ["chr1", "0", "1", ".", "0", "-"],
        ["chr1", "1", "3", ".", "0.25", "-"],
        ["chr1", "3", "4", ".", "0", "-"],
    ]

    bed_nz = tmp_path / "track_nz.bed.gz"
    n_rows_nz = convert_submission_to_bed(sub_gz, tpl_bed, bed_nz, skip_zeros=True)
    with gzip.open(bed_nz, "rt", encoding="utf-8") as handle:
        bed_lines_nz = [line.rstrip("\n").split("\t") for line in handle]
    assert n_rows_nz == len(bed_lines_nz) == 4
    assert bed_lines_nz == [
        ["chr1", "2", "4", ".", "0.123", "+"],
        ["chr1", "10", "11", ".", "0.123", "+"],
        ["chr1", "11", "13", ".", "1", "+"],
        ["chr1", "1", "3", ".", "0.25", "-"],
    ]

    # Sibling symlink in parent directory must NOT break writing to a non-symlink output path,
    # whereas a symlink at the output path itself must still fail closed.
    sibling_link = tmp_path / "unrelated_sibling_symlink"
    sibling_link.symlink_to(tmp_path / "does_not_exist")
    sub_sib = tmp_path / "sub_with_sibling.txt.gz"
    write_epic_submission(preds, sub_sib)
    assert validate_epic_submission(sub_sib, expected_length=11)["valid"] is True

    out_link = tmp_path / "out_symlink.txt.gz"
    out_link.symlink_to(sub_sib)
    with pytest.raises(Exception, match="Symlink"):
        write_epic_submission(preds, out_link)


def test_task_protocol_discovery_brief_size_and_templates(sandbox_tmp_dir: Path) -> None:
    assert "seq2initiation" in list_tasks()
    task = get_task("seq2initiation")
    assert isinstance(task, TaskSpec)
    assert task.name == "seq2initiation"
    assert task.target_kind == TargetKind.PROFILE_1D
    assert task.default_primary_metric == "profile.geom_mean"
    assert resolve_task_default_primary_metric(task, None) == "profile.geom_mean"
    assert resolve_task_default_primary_metric(task, {"preset": "epic"}) == "epic.geom_mean"

    # Brief size and content hygiene
    assert task.brief_path.is_file()
    brief_bytes = task.brief_path.read_bytes()
    assert len(brief_bytes) < 4096
    brief_text = brief_bytes.decode("utf-8")
    for forbidden in ("/home/", "/Users/", "/tmp/", "C:\\"):
        assert forbidden not in brief_text
    assert "pred[::-1]" in brief_text
    assert "predict.py" in brief_text

    # Optional get_brief / get_templates helpers
    assert task.get_brief() == brief_text  # type: ignore[attr-defined]
    tpl_map = task.get_templates()  # type: ignore[attr-defined]
    assert set(tpl_map) == {"train.py", "predict.py"}

    # Companion skill exists
    skill_md = Path(__file__).resolve().parents[2] / "skills" / "weave-seq2initiation" / "SKILL.md"
    assert skill_md.is_file()
    assert "seq2initiation" in skill_md.read_text(encoding="utf-8")

    # 1. Smoke-test windowed multi-track workflow
    rng = np.random.default_rng(7)
    win_raw = sandbox_tmp_dir / "win_raw"
    win_raw.mkdir(parents=True, exist_ok=True)
    bases = np.array(list("ACGTacgt"))
    tr_seqs = ["".join(rng.choice(bases, size=64)) for _ in range(8)]
    va_seqs = ["".join(rng.choice(bases, size=64)) for _ in range(6)]
    tr_y = (rng.uniform(0.0, 1.0, size=(8, 2, 2, 64)) > 0.7).astype(np.float32) * rng.uniform(
        0.5, 5.0, size=(8, 2, 2, 64)
    ).astype(np.float32)
    va_y = (rng.uniform(0.0, 1.0, size=(6, 2, 2, 64)) > 0.7).astype(np.float32) * rng.uniform(
        0.5, 5.0, size=(6, 2, 2, 64)
    ).astype(np.float32)

    tr_npz = win_raw / "train.npz"
    va_npz = win_raw / "val.npz"
    np.savez(
        tr_npz,
        sequences=np.asarray(tr_seqs),
        targets=tr_y,
        contigs=np.asarray(["chr1"] * 8),
        track_names=np.asarray(["cap_a", "cap_b"]),
    )
    np.savez(
        va_npz,
        sequences=np.asarray(va_seqs),
        targets=va_y,
        contigs=np.asarray(["chr2"] * 6),
        track_names=np.asarray(["cap_a", "cap_b"]),
    )

    win_pub = sandbox_tmp_dir / "win_pub"
    win_seal = sandbox_tmp_dir / "win_seal"
    win_prep = task.prepare_dataset(
        DatasetBundle(train_path=tr_npz, val_path=va_npz),
        public_dir=win_pub,
        sealed_dir=win_seal,
        seed=11,
    )
    assert task.audit_splits(win_prep).ok is True
    floor_win = task.compute_trivial_floor(win_prep)
    assert np.isfinite(floor_win["primary_score"])

    ws_win = sandbox_tmp_dir / "ws_win"
    written = task.scaffold_templates(ws_win)
    assert {p.name for p in written} == {"train.py", "predict.py"}

    ckpt_win = ws_win / "ckpt"
    tr_proc = subprocess.run(
        [
            sys.executable,
            str(ws_win / "train.py"),
            "--data-dir",
            str(win_pub),
            "--out-dir",
            str(ckpt_win),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert tr_proc.returncode == 0, tr_proc.stderr

    raw_win_preds = sandbox_tmp_dir / "raw_win_preds.npz"
    pr_proc = subprocess.run(
        [
            sys.executable,
            str(ws_win / "predict.py"),
            "--input",
            str(win_prep.val_inputs_path),
            "--checkpoint",
            str(ckpt_win),
            "--output",
            str(raw_win_preds),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert pr_proc.returncode == 0, pr_proc.stderr

    raw_rc_win_preds = sandbox_tmp_dir / "raw_rc_win_preds.npz"
    rc_win_proc = subprocess.run(
        [
            sys.executable,
            str(ws_win / "predict.py"),
            "--input",
            str(win_prep.rc_val_inputs_path),
            "--checkpoint",
            str(ckpt_win),
            "--output",
            str(raw_rc_win_preds),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert rc_win_proc.returncode == 0, rc_win_proc.stderr

    unperm_win = sandbox_tmp_dir / "unperm_win.npz"
    unperm_rc_win = sandbox_tmp_dir / "unperm_rc_win.npz"
    task.validate_and_unpermute_predictions(win_prep, raw_win_preds, unperm_win)  # type: ignore[attr-defined]
    task.validate_and_unpermute_predictions(  # type: ignore[attr-defined]
        win_prep, raw_rc_win_preds, unperm_rc_win, is_rc=True
    )
    eval_win = task.evaluate(
        win_prep,
        unperm_win,
        rc_predictions_path=unperm_rc_win,
        n_resamples=20,
        seed=11,
    )
    assert eval_win.primary_metric == "profile.geom_mean"
    assert "constant_predictions" in eval_win.audit_flags
    assert eval_win.secondary_metrics["profile"]["prauc"] is not None
    assert eval_win.secondary_metrics["rc_equivariance"]["mae"] == pytest.approx(0.0)

    # 2. Smoke-test native EPIC preset workflow
    nat_raw = sandbox_tmp_dir / "nat_raw"
    nat_raw.mkdir(parents=True, exist_ok=True)
    fa_path = nat_raw / "genome.fa"
    write_contigs_with_fai(
        {
            "chr1": "".join(rng.choice(bases, size=500)),
            "chr2": "".join(rng.choice(bases, size=500)),
        },
        fa_path,
    )
    tr_bed = nat_raw / "train.bed.gz"
    va_bed = nat_raw / "val.bed.gz"
    _write_bed_gz(tr_bed, [("chr1", 0, 200, "+"), ("chr1", 0, 200, "-")])
    _write_bed_gz(va_bed, [("chr2", 0, 200, "+"), ("chr2", 0, 200, "-")])

    tr_txt = nat_raw / "train.txt.gz"
    va_txt = nat_raw / "val.txt.gz"
    tr_vals = rng.choice([0.0, 0.0, 0.25, 0.75], size=400)
    va_vals = rng.choice([0.0, 0.0, 0.1, 0.9], size=400)
    with gzip.open(tr_txt, "wt", encoding="utf-8") as handle:
        handle.writelines(f"{v:.5f}\n" for v in tr_vals)
    with gzip.open(va_txt, "wt", encoding="utf-8") as handle:
        handle.writelines(f"{v:.5f}\n" for v in va_vals)

    tr_yaml = nat_raw / "train.init.yaml"
    va_yaml = nat_raw / "val.init.yaml"
    for y_path, bed_name, txt_name in (
        (tr_yaml, "train.bed.gz", "train.txt.gz"),
        (va_yaml, "val.bed.gz", "val.txt.gz"),
    ):
        y_path.write_text(
            yaml.safe_dump(
                {
                    "species": "nvec",
                    "assembly": "nv1",
                    "genome_fasta": "genome.fa",
                    "template_bed": bed_name,
                    "csrna_track": txt_name,
                }
            ),
            encoding="utf-8",
        )

    nat_pub = sandbox_tmp_dir / "nat_pub"
    nat_seal = sandbox_tmp_dir / "nat_seal"
    nat_prep = task.prepare_dataset(
        DatasetBundle(train_path=tr_yaml, val_path=va_yaml, task_config={"preset": "epic"}),
        public_dir=nat_pub,
        sealed_dir=nat_seal,
        seed=13,
    )
    assert task.audit_splits(nat_prep, task_config={"preset": "epic"}).ok is True
    assert task.resolve_default_primary_metric({"preset": "epic"}) == "epic.geom_mean"  # type: ignore[attr-defined]
    floor_nat = task.compute_trivial_floor(
        nat_prep, primary_metric="epic.geom_mean", task_config={"preset": "epic"}
    )
    assert np.isfinite(floor_nat["primary_score"])

    ckpt_nat = sandbox_tmp_dir / "ckpt_nat"
    tr_nat_proc = subprocess.run(
        [
            sys.executable,
            str(ws_win / "train.py"),
            "--data-dir",
            str(nat_pub),
            "--output-dir",
            str(ckpt_nat),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert tr_nat_proc.returncode == 0, tr_nat_proc.stderr
    ckpt_json = json.loads((ckpt_nat / "checkpoint.json").read_text(encoding="utf-8"))
    assert ckpt_json["require_unit_interval"] is True

    raw_nat_preds = sandbox_tmp_dir / "raw_nat_preds.npz"
    pr_nat_proc = subprocess.run(
        [
            sys.executable,
            str(ws_win / "predict.py"),
            "--input",
            str(nat_prep.val_inputs_path),
            "--checkpoint",
            str(ckpt_nat),
            "--output",
            str(raw_nat_preds),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert pr_nat_proc.returncode == 0, pr_nat_proc.stderr

    raw_rc_nat_preds = sandbox_tmp_dir / "raw_rc_nat_preds.npz"
    rc_nat_proc = subprocess.run(
        [
            sys.executable,
            str(ws_win / "predict.py"),
            "--input",
            str(nat_prep.rc_val_inputs_path),
            "--checkpoint",
            str(ckpt_nat),
            "--output",
            str(raw_rc_nat_preds),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert rc_nat_proc.returncode == 0, rc_nat_proc.stderr

    unperm_nat = sandbox_tmp_dir / "unperm_nat.npz"
    unperm_rc_nat = sandbox_tmp_dir / "unperm_rc_nat.npz"
    task.validate_and_unpermute_predictions(nat_prep, raw_nat_preds, unperm_nat)  # type: ignore[attr-defined]
    task.validate_and_unpermute_predictions(  # type: ignore[attr-defined]
        nat_prep, raw_rc_nat_preds, unperm_rc_nat, is_rc=True
    )
    eval_nat = task.evaluate(
        nat_prep,
        unperm_nat,
        primary_metric="epic.geom_mean",
        rc_predictions_path=unperm_rc_nat,
        n_resamples=20,
        seed=13,
        task_config={"preset": "epic"},
    )
    assert eval_nat.primary_metric == "epic.geom_mean"
    assert eval_nat.primary_score is not None
    assert eval_nat.secondary_metrics["rc_equivariance"]["mae"] == pytest.approx(0.0)

    # Regression: empty task_config={} with primary_metric=None preserves prepared preset='epic'
    floor_empty_cfg = task.compute_trivial_floor(
        nat_prep,
        primary_metric=None,
        task_config={},
    )
    assert floor_empty_cfg["primary_metric"] == "epic.geom_mean"

    eval_empty_cfg = task.evaluate(
        nat_prep,
        unperm_nat,
        primary_metric=None,
        n_resamples=0,
        seed=13,
        task_config={},
    )
    assert eval_empty_cfg.primary_metric == "epic.geom_mean"
    assert eval_empty_cfg.primary_score == pytest.approx(eval_nat.primary_score)


def test_epic_streaming_signature_uses_prediction_mode_without_float32_cancellation(
    sandbox_tmp_dir: Path,
) -> None:
    """H13: EPIC streaming signatures store [0, 1] predictions without float32 cancellation."""
    from weave.lab.diversity import compute_signature_error_corr
    from weave.tasks.base import load_error_signature_npz
    from weave.tasks.seq2initiation import Seq2InitiationTask
    from weave.tasks.seq2initiation.data import prepare_seq2initiation_dataset

    s2i_task = Seq2InitiationTask()

    # Large raw targets (up to ~1e6) plus > SIGNATURE_MAX_SAMPLE (262,144) elements
    n_val = 2_200
    seq_len = 64  # total_elems = 2200 * 2 * 64 = 281,600 > 262,144
    rng = np.random.default_rng(77)
    bases = np.array(list("ACGT"))
    seqs = np.asarray(["".join(rng.choice(bases, size=seq_len)) for _ in range(n_val)])
    y_true = np.zeros((n_val, 2, seq_len), dtype=np.float32)
    y_true[:, :, ::10] = rng.uniform(10.0, 1e6, size=(n_val, 2, (seq_len + 9) // 10)).astype(
        np.float32
    )
    row_ids = np.asarray([f"val_{i}" for i in range(n_val)])

    tr_p = sandbox_tmp_dir / "epic_cancel_tr.npz"
    va_p = sandbox_tmp_dir / "epic_cancel_va.npz"
    np.savez(tr_p, sequences=seqs[:16], targets=y_true[:16])
    np.savez(va_p, sequences=seqs, targets=y_true)
    prep = prepare_seq2initiation_dataset(
        DatasetBundle(train_path=tr_p, val_path=va_p, task_config={"preset": "epic"}),
        public_dir=sandbox_tmp_dir / "pub_cancel",
        sealed_dir=sandbox_tmp_dir / "seal_cancel",
        seed=77,
    )

    y_norm = np.where(y_true > 0, 0.84 + 0.04 * (y_true / 1e6), 0.15).astype(np.float32)
    wave = np.sin(np.arange(seq_len, dtype=np.float32) * 0.4)[None, None, :]
    pred_a = np.clip(y_norm + 0.14 * wave, 0.0, 1.0).astype(np.float32)
    pred_b = np.clip(y_norm - 0.14 * wave, 0.0, 1.0).astype(np.float32)
    pa = sandbox_tmp_dir / "pred_a.npz"
    pb = sandbox_tmp_dir / "pred_b.npz"
    np.savez(pa, row_id=row_ids, preds=pred_a)
    np.savez(pb, row_id=row_ids, preds=pred_b)

    sa_path = sandbox_tmp_dir / "sig_a.npz"
    sb_path = sandbox_tmp_dir / "sig_b.npz"
    s2i_task.build_error_signature(
        prep, pa, sa_path, primary_metric="epic.geom_mean", task_config={"preset": "epic"}
    )
    s2i_task.build_error_signature(
        prep, pb, sb_path, primary_metric="epic.geom_mean", task_config={"preset": "epic"}
    )
    sa = load_error_signature_npz(sa_path)
    sb = load_error_signature_npz(sb_path)
    assert sa.get("signature_mode") == "prediction"
    assert sb.get("signature_mode") == "prediction"
    assert "prediction_sample" in sa and "prediction_sample" in sb
    assert float(np.min(sa["prediction_sample"])) >= 0.0
    assert float(np.max(sa["prediction_sample"])) <= 1.0
    assert float(np.min(sa["residual_sample"])) >= -1.0
    assert float(np.max(sa["residual_sample"])) <= 1.0
    corr = compute_signature_error_corr(sa, sb)
    assert corr is not None and corr < 0.0

    blend = s2i_task.compute_pair_blend_gain(
        prep,
        pa,
        pb,
        primary_metric="epic.geom_mean",
        sig_a_path=sa_path,
        sig_b_path=sb_path,
        task_config={"preset": "epic"},
    )
    assert blend is not None
    assert blend["blend_gain"] > 0.0

