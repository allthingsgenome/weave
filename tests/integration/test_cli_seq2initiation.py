"""CLI integration tests for `seq2initiation`, `--task-config`, `eval-test`, and export."""

from __future__ import annotations

import gzip
import io
import json
import os
import struct
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml
from rich.console import Console
from typer.testing import CliRunner

from weave.lab.engine import LabDaemon
from weave.paths import LabPaths
from weave.sandbox import BwrapSandbox
from weave.tasks.seq2initiation.submission import validate_epic_submission
from weave.types import CampaignPolicy

RUNNER = CliRunner()


def _write_gz_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        handle.write(text)


def _write_epic_bin(path: Path, arr: np.ndarray, *, compressed: bool = True) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    flat = np.ascontiguousarray(arr)
    payload = struct.pack("<Q", flat.size) + flat.tobytes()
    if compressed:
        with gzip.open(path, "wb") as handle:
            handle.write(payload)
    else:
        path.write_bytes(payload)


def _make_seq(rng: np.random.Generator, length: int) -> str:
    bases = np.array(list("ACGTacgt"))
    return "".join(rng.choice(bases, size=length).tolist())


def _build_epic_archive(
    archive: Path,
    *,
    seed: int = 42,
    train_len: int = 120,
    val_len: int = 80,
    with_mask1: bool = True,
    train_contig: str = "chr_tr1",
    val_contig: str = "chr_va1",
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    tr_seq = _make_seq(rng, train_len + 40)
    va_seq = _make_seq(rng, val_len + 40)

    _write_gz_text(
        archive / "genome" / "genome.fa.gz",
        f">{train_contig}\n{tr_seq}\n>{val_contig}\n{va_seq}\n",
    )

    _write_gz_text(
        archive / "for_participants" / "template.train.bed.gz",
        f"{train_contig}\t10\t{10 + train_len}\t.\t0\t+\n"
        f"{train_contig}\t10\t{10 + train_len}\t.\t0\t-\n",
    )
    n_train_pos = 2 * train_len
    train_vals = rng.choice([0.0, 0.0, 0.25, 0.75], size=n_train_pos).astype("<f8")
    _write_epic_bin(archive / "for_participants" / "csRNA-train.bin.gz", train_vals)

    _write_gz_text(
        archive / "for_participants" / "template.test.bed.gz",
        f"{val_contig}\t10\t{10 + val_len}\t.\t0\t+\n"
        f"{val_contig}\t10\t{10 + val_len}\t.\t0\t-\n",
    )
    n_val_pos = 2 * val_len
    val_vals = rng.choice([0.0, 0.0, 0.1, 0.4, 0.9], size=n_val_pos)
    _write_gz_text(
        archive / "ground_truth" / "csRNA-test.txt.gz",
        "".join(f"{v:.5f}\n" for v in val_vals),
    )

    if with_mask1:
        mask1 = [1 if (i % 2 == 0) else 0 for i in range(n_val_pos)]
        _write_gz_text(
            archive / "scoring" / "mask1-test.txt.gz",
            "".join(f"{m}\n" for m in mask1),
        )

    return {
        "n_train_pos": n_train_pos,
        "n_val_pos": n_val_pos,
        "template_test_bed": archive / "for_participants" / "template.test.bed.gz",
    }


def _build_windowed_npz_pair(
    root: Path, *, seed: int = 7, n_train: int = 8, n_val: int = 6, seq_len: int = 32
) -> tuple[Path, Path]:
    rng = np.random.default_rng(seed)
    root.mkdir(parents=True, exist_ok=True)
    tr_seqs = [_make_seq(rng, seq_len) for _ in range(n_train)]
    va_seqs = [_make_seq(rng, seq_len) for _ in range(n_val)]
    tr_y = rng.uniform(0.0, 1.0, size=(n_train, 2, seq_len)).astype(np.float32)
    va_y = rng.uniform(0.0, 1.0, size=(n_val, 2, seq_len)).astype(np.float32)

    tr_npz = root / "train.npz"
    va_npz = root / "val.npz"
    np.savez(
        tr_npz,
        sequences=np.asarray(tr_seqs),
        targets=tr_y,
        contigs=np.asarray(["chr1"] * n_train),
    )
    np.savez(
        va_npz,
        sequences=np.asarray(va_seqs),
        targets=va_y,
        contigs=np.asarray(["chr2"] * n_val),
    )
    return tr_npz, va_npz


def test_cli_init_epic_archive_preset_epic_resolves_epic_geom_mean(
    sandbox_tmp_dir: Path,
) -> None:
    from weave.cli.app import app

    archive = sandbox_tmp_dir / "epic_archive"
    _build_epic_archive(archive, seed=42)
    labs_root = sandbox_tmp_dir / ".weave"

    # Symlinked archive directory must be rejected fail-closed
    sym_archive = sandbox_tmp_dir / "epic_symlink"
    os.symlink(archive, sym_archive)
    bad_res = RUNNER.invoke(
        app,
        [
            "init",
            "--lab-id",
            "bad-sym",
            "--task",
            "seq2initiation",
            "--train",
            str(sym_archive),
            "--val",
            str(archive),
            "--labs-root",
            str(labs_root),
        ],
    )
    assert bad_res.exit_code != 0
    assert "symlink" in bad_res.output.lower()

    res = RUNNER.invoke(
        app,
        [
            "init",
            "--lab-id",
            "epic-init-01",
            "--task",
            "seq2initiation",
            "--train",
            str(archive),
            "--val",
            str(archive),
            "--task-config",
            "preset=epic",
            "--labs-root",
            str(labs_root),
            "--json",
        ],
    )
    assert res.exit_code == 0, res.output
    payload = json.loads(res.output)
    assert payload["policy"]["primary_metric"] == "epic.geom_mean"
    assert payload["policy"]["higher_is_better"] is True
    assert payload["policy"]["task_config"]["preset"] == "epic"
    assert payload["audit"]["ok"] is True
    assert "trivial" in payload["anchors"]
    assert np.isfinite(payload["anchors"]["trivial"]["primary_score"])

    lab_paths = LabPaths.for_lab("epic-init-01", weave_home=labs_root)
    assert (lab_paths.lab_home / "public" / "genome.fa").is_file()
    assert (lab_paths.sealed_dir / "val_inputs" / "val_unlabeled.init.yaml").is_file()
    req_txt = (lab_paths.worktree_dir / "requirements.txt").read_text(encoding="utf-8")
    assert "pyyaml" in req_txt


def test_cli_init_task_config_json_and_cli_merge_precedence(
    sandbox_tmp_dir: Path,
) -> None:
    from weave.cli.app import app

    tr_npz, va_npz = _build_windowed_npz_pair(sandbox_tmp_dir / "win_data", seed=17)
    labs_root = sandbox_tmp_dir / ".weave"

    cfg_json = sandbox_tmp_dir / "task_cfg.json"
    cfg_json.write_text(
        json.dumps(
            {
                "preset": "epic",
                "score_scale": 1000,
                "noise_threshold": 0.25,
                "allow_same_contig_windows": True,
                "target_cols": ["from_json"],
                "custom_list": [1, 2, 3],
            }
        ),
        encoding="utf-8",
    )

    # Symlinked --task-config-json must be rejected fail-closed
    sym_cfg = sandbox_tmp_dir / "sym_cfg.json"
    os.symlink(cfg_json, sym_cfg)
    bad_res = RUNNER.invoke(
        app,
        [
            "init",
            "--lab-id",
            "bad-cfg-sym",
            "--task",
            "seq2initiation",
            "--train",
            str(tr_npz),
            "--val",
            str(va_npz),
            "--task-config-json",
            str(sym_cfg),
            "--labs-root",
            str(labs_root),
        ],
    )
    assert bad_res.exit_code != 0
    assert "symlink" in bad_res.output.lower()

    # Precedence: CLI defaults -> --task-config-json -> --task-config -> explicit --target-cols
    res = RUNNER.invoke(
        app,
        [
            "init",
            "--lab-id",
            "merge-01",
            "--task",
            "seq2initiation",
            "--train",
            str(tr_npz),
            "--val",
            str(va_npz),
            "--task-config-json",
            str(cfg_json),
            "--task-config",
            "preset=general",
            "--task-config",
            "score_scale=50000",
            "--task-config",
            "haplotig_audit_mode=warn",
            "--task-config",
            "custom_flag=false",
            "--task-config",
            "custom_null=null",
            "--task-config",
            'custom_obj={"k": 42}',
            "--target-cols",
            "from_cli",
            "--labs-root",
            str(labs_root),
            "--json",
        ],
    )
    assert res.exit_code == 0, res.output
    payload = json.loads(res.output)

    # --task-config preset=general overrode JSON preset=epic BEFORE primary metric resolution
    assert payload["policy"]["primary_metric"] == "profile.geom_mean"
    tcfg = payload["policy"]["task_config"]
    assert tcfg["preset"] == "general"
    assert tcfg["score_scale"] == 50000
    assert tcfg["noise_threshold"] == pytest.approx(0.25)
    assert tcfg["allow_same_contig_windows"] is True
    assert tcfg["haplotig_audit_mode"] == "warn"
    assert tcfg["custom_flag"] is False
    assert tcfg["custom_null"] is None
    assert tcfg["custom_obj"] == {"k": 42}
    assert tcfg["custom_list"] == [1, 2, 3]
    assert tcfg["target_cols"] == ["from_cli"]

    # Also verify YAML file works via --task-config-json
    cfg_yaml = sandbox_tmp_dir / "task_cfg.yaml"
    cfg_yaml.write_text(yaml.safe_dump({"preset": "epic", "score_scale": 25000}), encoding="utf-8")
    res_yaml = RUNNER.invoke(
        app,
        [
            "init",
            "--lab-id",
            "merge-yaml",
            "--task",
            "seq2initiation",
            "--train",
            str(tr_npz),
            "--val",
            str(va_npz),
            "--task-config-json",
            str(cfg_yaml),
            "--labs-root",
            str(labs_root),
            "--json",
        ],
    )
    assert res_yaml.exit_code == 0, res_yaml.output
    yaml_payload = json.loads(res_yaml.output)
    assert yaml_payload["policy"]["primary_metric"] == "epic.geom_mean"
    assert yaml_payload["policy"]["task_config"]["score_scale"] == 25000


def test_cli_eval_test_and_export_submission_end_to_end(
    sandbox_tmp_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from weave.cli.app import app

    archive = sandbox_tmp_dir / "epic_e2e"
    info = _build_epic_archive(archive, seed=99, train_len=100, val_len=60, with_mask1=True)

    # Also build an external cross-species directory archive & a windowed variant_effect.npz
    cs_dir = sandbox_tmp_dir / "cross_sp_dir"
    _build_epic_archive(
        cs_dir,
        seed=202,
        train_len=80,
        val_len=40,
        with_mask1=False,
        train_contig="cs_tr1",
        val_contig="cs_va1",
    )

    rng = np.random.default_rng(55)
    ve_npz = sandbox_tmp_dir / "variant_effect.npz"
    n_ve, win_len = 4, 16
    np.savez(
        ve_npz,
        sequences=np.asarray([_make_seq(rng, win_len) for _ in range(n_ve)]),
        targets=rng.uniform(0.0, 1.0, size=(n_ve, 2, win_len)).astype(np.float32),
        variant_id=np.asarray(["v1", "v1", "v2", "v2"]),
        allele_role=np.asarray(["ref", "alt", "ref", "alt"]),
    )

    labs_root = sandbox_tmp_dir / ".weave"
    lab_id = "epic-e2e"

    init_res = RUNNER.invoke(
        app,
        [
            "init",
            "--lab-id",
            lab_id,
            "--task",
            "seq2initiation",
            "--train",
            str(archive),
            "--val",
            str(archive),
            "--task-config",
            "preset=epic",
            "--labs-root",
            str(labs_root),
        ],
    )
    assert init_res.exit_code == 0, init_res.output
    paths = LabPaths.for_lab(lab_id, weave_home=labs_root)

    daemon = LabDaemon(paths, sandbox=BwrapSandbox(), n_bootstrap_resamples=50)
    with daemon:
        monkeypatch.setenv("WEAVE_BROKER_SOCK", str(daemon.broker_sock))
        monkeypatch.setenv("WEAVE_BROKER_TOKEN", daemon.broker_token)

        exec_res = RUNNER.invoke(
            app,
            [
                "exec",
                "--backend",
                "local",
                "--json",
                "--",
                "python",
                "train.py",
                "--data-dir",
                "/lab/data/train",
                "--out-dir",
                "ckpt",
            ],
        )
        assert exec_res.exit_code == 0, exec_res.output
        exec_payload = json.loads(exec_res.output)
        assert exec_payload["returncode"] == 0

        eval_res = RUNNER.invoke(
            app,
            ["eval", "--checkpoint", "ckpt", "--phase", "research", "--json"],
        )
        assert eval_res.exit_code == 0, eval_res.output
        eval_payload = json.loads(eval_res.output)
        assert eval_payload["eval_id"] == 1
        assert eval_payload["primary_metric"] == "epic.geom_mean"
        assert eval_payload["primary_score"] is not None

    monkeypatch.delenv("WEAVE_BROKER_SOCK", raising=False)
    monkeypatch.delenv("WEAVE_BROKER_TOKEN", raising=False)

    # Host-only `weave eval-test` (Rich mode + JSON mode with directory --suite and variant_effect)
    ood_rich = RUNNER.invoke(
        app,
        [
            "eval-test",
            "--lab-id",
            lab_id,
            "--labs-root",
            str(labs_root),
            "--eval-id",
            "1",
            "--suite",
            f"epic_masked_split={paths.sealed_dir / 'val_inputs' / 'val_unlabeled.init.yaml'}",
            "--suite",
            f"cross_species={cs_dir}",
            "--suite",
            f"variant_effect={ve_npz}",
        ],
    )
    assert ood_rich.exit_code == 0, ood_rich.output
    assert "epic_masked_split" in ood_rich.output
    assert "inverted_mask" in ood_rich.output
    assert "variant_effect" in ood_rich.output
    assert "delta_log_count" in ood_rich.output
    assert "profile_shift" in ood_rich.output
    assert "cross_species" in ood_rich.output

    # Also test default auto-registered suite (`epic_masked_split`) without --suite flag + --json
    ood_out = sandbox_tmp_dir / "ood_epic.json"
    ood_json = RUNNER.invoke(
        app,
        [
            "eval-test",
            "--lab-id",
            lab_id,
            "--labs-root",
            str(labs_root),
            "--eval-id",
            "1",
            "--json",
            "--out",
            str(ood_out),
        ],
    )
    assert ood_json.exit_code == 0, ood_json.output
    ood_payload = json.loads(ood_out.read_text(encoding="utf-8"))
    masked = ood_payload["suites"]["epic_masked_split"]
    assert set(["mask", "inverted_mask", "total"]).issubset(masked.keys())

    # 1. `weave export-submission` from archived eval_id=1 + --bed-out + --skip-zeros
    sub_out = sandbox_tmp_dir / "export" / "submission.txt.gz"
    bed_out = sandbox_tmp_dir / "export" / "track.bed.gz"
    exp_res = RUNNER.invoke(
        app,
        [
            "export-submission",
            "--lab-id",
            lab_id,
            "--labs-root",
            str(labs_root),
            "--eval-id",
            "1",
            "--template-bed",
            str(info["template_test_bed"]),
            "--output",
            str(sub_out),
            "--bed-out",
            str(bed_out),
            "--skip-zeros",
            "--json",
        ],
    )
    assert exp_res.exit_code == 0, exp_res.output
    exp_payload = json.loads(exp_res.output)
    assert exp_payload["valid"] is True
    assert exp_payload["n_positions"] == info["n_val_pos"]
    assert exp_payload["bed_rows"] > 0
    val_check = validate_epic_submission(sub_out, info["n_val_pos"])
    assert val_check["valid"] is True
    assert bed_out.is_file()
    with gzip.open(bed_out, "rt", encoding="utf-8") as handle:
        bed_lines = [line.strip().split("\t") for line in handle if line.strip()]
    assert len(bed_lines) == exp_payload["bed_rows"]
    assert all(len(cols) == 6 for cols in bed_lines)

    # 2. `weave export-submission` with raw `\x93NUMPY` `.npy` --preds without --eval-id
    n_pos = info["n_val_pos"]
    raw_preds_arr = np.linspace(0.0, 1.0, n_pos, dtype=np.float32)
    raw_npy = sandbox_tmp_dir / "raw_preds.npy"
    np.save(raw_npy, raw_preds_arr, allow_pickle=False)
    sub_npy_out = sandbox_tmp_dir / "export" / "from_npy.txt.gz"
    exp_npy = RUNNER.invoke(
        app,
        [
            "export-submission",
            "--preds",
            str(raw_npy),
            "--template-bed",
            str(info["template_test_bed"]),
            "--output",
            str(sub_npy_out),
            "--json",
        ],
    )
    assert exp_npy.exit_code == 0, exp_npy.output
    assert validate_epic_submission(sub_npy_out, n_pos)["n_positions"] == n_pos

    # 3. Single-track (1, N) squeezes cleanly; T > 1 rejects cleanly; symlink/pickle fail closed
    sq_npz = sandbox_tmp_dir / "single_track.npz"
    np.savez(sq_npz, preds=raw_preds_arr[None, :])
    sub_sq_out = sandbox_tmp_dir / "export" / "from_sq.txt.gz"
    exp_sq = RUNNER.invoke(
        app,
        [
            "export-submission",
            "--preds",
            str(sq_npz),
            "--template-bed",
            str(info["template_test_bed"]),
            "--output",
            str(sub_sq_out),
        ],
    )
    assert exp_sq.exit_code == 0, exp_sq.output
    assert validate_epic_submission(sub_sq_out, n_pos)["valid"] is True

    mt_npz = sandbox_tmp_dir / "multi_track.npz"
    np.savez(mt_npz, preds=np.zeros((2, n_pos), dtype=np.float32))
    exp_mt = RUNNER.invoke(
        app,
        [
            "export-submission",
            "--preds",
            str(mt_npz),
            "--template-bed",
            str(info["template_test_bed"]),
            "--output",
            str(sandbox_tmp_dir / "export" / "bad_mt.txt.gz"),
        ],
    )
    assert exp_mt.exit_code != 0

    evil_npz = sandbox_tmp_dir / "evil_pickle.npz"
    np.savez(evil_npz, preds=np.array([{"evil": 1}], dtype=object))
    exp_evil = RUNNER.invoke(
        app,
        [
            "export-submission",
            "--preds",
            str(evil_npz),
            "--template-bed",
            str(info["template_test_bed"]),
            "--output",
            str(sandbox_tmp_dir / "export" / "bad_evil.txt.gz"),
        ],
    )
    assert exp_evil.exit_code != 0

    # Missing both --eval-id and --preds fails cleanly
    exp_missing = RUNNER.invoke(
        app,
        [
            "export-submission",
            "--template-bed",
            str(info["template_test_bed"]),
            "--output",
            str(sandbox_tmp_dir / "export" / "missing.txt.gz"),
        ],
    )
    assert exp_missing.exit_code != 0

    # Symlinked --output and --bed-out fail closed
    sym_out = sandbox_tmp_dir / "export" / "sym_out.txt.gz"
    sym_target = sandbox_tmp_dir / "export" / "sym_target.txt.gz"
    sym_target.write_text("do_not_overwrite", encoding="utf-8")
    os.symlink(sym_target, sym_out)
    exp_sym_out = RUNNER.invoke(
        app,
        [
            "export-submission",
            "--preds",
            str(raw_npy),
            "--template-bed",
            str(info["template_test_bed"]),
            "--output",
            str(sym_out),
        ],
    )
    assert exp_sym_out.exit_code != 0
    assert "symlink" in exp_sym_out.output.lower()
    assert sym_target.read_text(encoding="utf-8") == "do_not_overwrite"

    sym_bed = sandbox_tmp_dir / "export" / "sym_bed.bed.gz"
    sym_bed_target = sandbox_tmp_dir / "export" / "sym_bed_target.bed.gz"
    sym_bed_target.write_text("keep", encoding="utf-8")
    os.symlink(sym_bed_target, sym_bed)
    exp_sym_bed = RUNNER.invoke(
        app,
        [
            "export-submission",
            "--preds",
            str(raw_npy),
            "--template-bed",
            str(info["template_test_bed"]),
            "--output",
            str(sandbox_tmp_dir / "export" / "ok_for_sym_bed.txt.gz"),
            "--bed-out",
            str(sym_bed),
        ],
    )
    assert exp_sym_bed.exit_code != 0
    assert "symlink" in exp_sym_bed.output.lower()
    assert sym_bed_target.read_text(encoding="utf-8") == "keep"


def test_cli_export_submission_species_slicing(sandbox_tmp_dir: Path) -> None:
    from weave.cli.app import app

    rng = np.random.default_rng(77)
    data_root = sandbox_tmp_dir / "multi_sp"
    sp_specs: list[tuple[str, int, int, float]] = [
        ("plodia", 100, 120, 0.2),
        ("octopus", 100, 80, 0.6),
    ]
    tr_manifests: list[str] = []
    va_manifests: list[str] = []
    val_beds: dict[str, Path] = {}

    for sp, tr_bp, va_bp, va_val in sp_specs:
        sp_dir = data_root / sp
        sp_dir.mkdir(parents=True, exist_ok=True)
        (sp_dir / f"{sp}.fa").write_text(
            f">{sp}_tr\n{_make_seq(rng, tr_bp + 20)}\n>{sp}_va\n{_make_seq(rng, va_bp + 20)}\n",
            encoding="utf-8",
        )
        tr_bed = sp_dir / f"{sp}.train.bed.gz"
        va_bed = sp_dir / f"{sp}.val.bed.gz"
        _write_gz_text(tr_bed, f"{sp}_tr\t0\t{tr_bp}\t.\t0\t+\n{sp}_tr\t0\t{tr_bp}\t.\t0\t-\n")
        _write_gz_text(va_bed, f"{sp}_va\t0\t{va_bp}\t.\t0\t+\n{sp}_va\t0\t{va_bp}\t.\t0\t-\n")
        val_beds[sp] = va_bed

        _write_gz_text(sp_dir / f"{sp}.tr.txt.gz", "".join("0.1\n" for _ in range(2 * tr_bp)))
        _write_gz_text(
            sp_dir / f"{sp}.va.txt.gz", "".join(f"{va_val}\n" for _ in range(2 * va_bp))
        )

        tr_m = sp_dir / f"{sp}.train.init.yaml"
        va_m = sp_dir / f"{sp}.val.init.yaml"
        tr_m.write_text(
            yaml.safe_dump(
                {
                    "species": sp,
                    "assembly": f"{sp}_v1",
                    "genome_fasta": f"{sp}.fa",
                    "template_bed": tr_bed.name,
                    "csrna_track": f"{sp}.tr.txt.gz",
                }
            ),
            encoding="utf-8",
        )
        va_m.write_text(
            yaml.safe_dump(
                {
                    "species": sp,
                    "assembly": f"{sp}_v1",
                    "genome_fasta": f"{sp}.fa",
                    "template_bed": va_bed.name,
                    "csrna_track": f"{sp}.va.txt.gz",
                }
            ),
            encoding="utf-8",
        )
        tr_manifests.append(str(tr_m))
        va_manifests.append(str(va_m))

    tr_multi = data_root / "train.multi.yaml"
    va_multi = data_root / "val.multi.yaml"
    tr_multi.write_text(yaml.safe_dump({"species": tr_manifests}), encoding="utf-8")
    va_multi.write_text(yaml.safe_dump({"species": va_manifests}), encoding="utf-8")

    labs_root = sandbox_tmp_dir / ".weave"
    lab_id = "multi-sp-01"
    init_res = RUNNER.invoke(
        app,
        [
            "init",
            "--lab-id",
            lab_id,
            "--task",
            "seq2initiation",
            "--train",
            str(tr_multi),
            "--val",
            str(va_multi),
            "--task-config",
            "preset=epic",
            "--labs-root",
            str(labs_root),
        ],
    )
    assert init_res.exit_code == 0, init_res.output

    # Concatenated predictions: plodia (240 pos -> 0.25) + octopus (160 pos -> 0.75) = 400 pos
    concat_preds = np.concatenate(
        [
            np.full(240, 0.25, dtype=np.float32),
            np.full(160, 0.75, dtype=np.float32),
        ]
    )
    preds_npz = sandbox_tmp_dir / "concat_preds.npz"
    np.savez(preds_npz, preds=concat_preds)

    oct_sub = sandbox_tmp_dir / "octopus_sub.txt.gz"
    exp_oct = RUNNER.invoke(
        app,
        [
            "export-submission",
            "--lab-id",
            lab_id,
            "--labs-root",
            str(labs_root),
            "--preds",
            str(preds_npz),
            "--species",
            "octopus",
            "--template-bed",
            str(val_beds["octopus"]),
            "--output",
            str(oct_sub),
            "--json",
        ],
    )
    assert exp_oct.exit_code == 0, exp_oct.output
    oct_payload = json.loads(exp_oct.output)
    assert oct_payload["n_positions"] == 160
    assert oct_payload["species"] == "octopus"
    with gzip.open(oct_sub, "rt", encoding="utf-8") as handle:
        oct_lines = [line.strip() for line in handle]
    assert len(oct_lines) == 160
    assert all(line == "0.75" for line in oct_lines)

    # Unknown species fails cleanly
    bad_sp = RUNNER.invoke(
        app,
        [
            "export-submission",
            "--lab-id",
            lab_id,
            "--labs-root",
            str(labs_root),
            "--preds",
            str(preds_npz),
            "--species",
            "unknown_sp",
            "--template-bed",
            str(val_beds["octopus"]),
            "--output",
            str(sandbox_tmp_dir / "bad_sp.txt.gz"),
        ],
    )
    assert bad_sp.exit_code != 0


def test_render_sealed_test_report_formats_all_payload_types() -> None:
    from weave.cli.reporting import render_sealed_test_report

    buf = io.StringIO()
    console = Console(file=buf, width=200, force_terminal=False)
    result = {
        "eval_id": 3,
        "suites": {
            "epic_masked_split": {
                "n_rows": 1000,
                "mask": {"geom_mean": 0.412, "prauc": 0.35, "spearman": 0.485},
                "inverted_mask": {"geom_mean": 0.398, "prauc": 0.33, "spearman": 0.480},
                "total": {"geom_mean": 0.405, "prauc": 0.34, "spearman": 0.482},
            },
            "variant_effect": {
                "n_rows": 50,
                "delta_log_count": {
                    "pearson_r": 0.712,
                    "spearman_r": 0.689,
                    "sign_accuracy": 0.84,
                },
                "profile_shift": {
                    "jsd_pearson_r": 0.521,
                    "mean_alt_jsd": 0.193,
                },
                "overall_pearson_r": 0.712,
                "overall_spearman_r": 0.689,
            },
            "heldout_test": {
                "n_eval": 500,
                "primary_metric": "epic.geom_mean",
                "primary_score": 0.5123,
            },
            "ism_legacy": {
                "n_rows": 40,
                "overall_pearson_r": 0.801,
                "overall_spearman_r": 0.790,
            },
        },
        "infer_s": {
            "epic_masked_split": 1.2,
            "variant_effect": 0.4,
            "heldout_test": 0.8,
            "ism_legacy": 0.3,
        },
    }
    render_sealed_test_report(console, result)
    rendered = buf.getvalue()
    assert "epic_masked_split" in rendered
    assert "mask" in rendered
    assert "inverted_mask" in rendered
    assert "total" in rendered
    assert "variant_effect" in rendered
    assert "delta_log_count" in rendered
    assert "profile_shift" in rendered
    assert "heldout_test" in rendered
    assert "epic.geom_mean=0.5123" in rendered
    assert "ism_legacy" in rendered
    assert "pearson_r=0.801" in rendered
    # Ensure Policy / CampaignPolicy import works cleanly
    assert CampaignPolicy is not None
