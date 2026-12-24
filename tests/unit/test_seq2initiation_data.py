"""Unit tests for `seq2initiation` ingestion, contig splitting, RC probe, and validator."""

from __future__ import annotations

import gzip
import os
import struct
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import h5py
import numpy as np
import pytest
import yaml

from weave.paths import SymlinkViolationError
from weave.tasks.base import DatasetBundle
from weave.tasks.seq2initiation.fasta import IndexedFasta, reverse_complement_preserve_case
from weave.types import TargetKind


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


def test_read_template_bed_binary_track_and_mask_helpers(tmp_path: Path) -> None:
    """Verify BED6 ordering rules, `.bin[.gz]` auto-inference, and `0`/`1` mask parsing."""
    from weave.tasks.seq2initiation.data import (
        read_epic_binary_track,
        read_epic_mask,
        read_template_bed,
    )

    valid_bed = tmp_path / "valid.bed.gz"
    _write_gz_text(
        valid_bed,
        "# header\n"
        "chr1\t0\t10\t.\t0\t+\n"
        "chr1\t10\t20\t.\t0\t+\n"
        "chr2\t5\t15\t.\t0\t+\n"
        "chr1\t0\t10\t.\t0\t-\n"
        "chr2\t5\t15\t.\t0\t-\n",
    )
    intervals = read_template_bed(valid_bed)
    assert len(intervals) == 5
    assert [iv.strand for iv in intervals] == ["+", "+", "+", "-", "-"]
    assert intervals[0].length == 10

    bad_strand_order = tmp_path / "bad_strand.bed"
    bad_strand_order.write_text("chr1\t0\t5\t.\t0\t-\nchr1\t0\t5\t.\t0\t+\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"\+.*-"):
        read_template_bed(bad_strand_order)

    bad_overlap = tmp_path / "bad_overlap.bed"
    bad_overlap.write_text("chr1\t0\t10\t.\t0\t+\nchr1\t8\t15\t.\t0\t+\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"ascending|overlap"):
        read_template_bed(bad_overlap)

    bad_cols = tmp_path / "bad_cols.bed"
    bad_cols.write_text("chr1\t0\t10\t.\t0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="6-column"):
        read_template_bed(bad_cols)

    # Binary track auto-inference across <f8, <f4, <Q, B
    f8 = np.array([0.0, 0.25, 1.0, 0.125], dtype="<f8")
    f4 = np.array([0.0, 1.5, 2.5], dtype="<f4")
    q8 = np.array([0, 1, 42, 7], dtype="<Q")
    b1 = np.array([1, 0, 1, 1, 0], dtype="B")

    p_f8 = tmp_path / "f8.bin.gz"
    p_f4 = tmp_path / "f4.bin"
    p_q8 = tmp_path / "q8.bin.gz"
    p_b1 = tmp_path / "b1.bin.gz"
    _write_epic_bin(p_f8, f8, compressed=True)
    _write_epic_bin(p_f4, f4, compressed=False)
    _write_epic_bin(p_q8, q8, compressed=True)
    _write_epic_bin(p_b1, b1, compressed=True)

    got_f8 = read_epic_binary_track(p_f8)
    assert got_f8.dtype == np.dtype("<f8")
    np.testing.assert_allclose(got_f8, f8)

    got_f4 = read_epic_binary_track(p_f4)
    assert got_f4.dtype == np.dtype("<f4")
    np.testing.assert_allclose(got_f4, f4)

    got_q8 = read_epic_binary_track(p_q8)
    assert got_q8.dtype == np.dtype("<Q")
    np.testing.assert_array_equal(got_q8, q8)

    got_b1 = read_epic_binary_track(p_b1)
    assert got_b1.dtype == np.dtype("B")
    np.testing.assert_array_equal(got_b1, b1)

    # Truncated binary payload fails closed
    bad_bin = tmp_path / "bad.bin"
    bad_bin.write_bytes(struct.pack("<Q", 4) + b"\x00" * 10)
    with pytest.raises(ValueError):
        read_epic_binary_track(bad_bin)

    # Mask parsing
    mask_txt = tmp_path / "mask.txt.gz"
    _write_gz_text(mask_txt, "1\n0\n1\n1\n0\n")
    m1 = read_epic_mask(mask_txt)
    m2 = read_epic_mask(p_b1)
    assert m1.dtype == np.bool_
    np.testing.assert_array_equal(m1, np.array([True, False, True, True, False]))
    np.testing.assert_array_equal(m2, m1)

    bad_mask = tmp_path / "bad_mask.txt"
    bad_mask.write_text("1\n2\n0\n", encoding="utf-8")
    with pytest.raises(ValueError):
        read_epic_mask(bad_mask)

    link_bed = tmp_path / "link.bed"
    os.symlink(valid_bed, link_bed)
    with pytest.raises(SymlinkViolationError):
        read_template_bed(link_bed)

    # Sparse >16MB <Q track where first >16MB chunk is all zeros must still infer <Q
    sparse_q = np.zeros(2_100_000, dtype="<Q")
    sparse_q[-5:] = np.array([1, 2, 3, 4, 5], dtype="<Q")
    p_sparse_bin = tmp_path / "sparse_q.bin"
    p_sparse_gz = tmp_path / "sparse_q.bin.gz"
    _write_epic_bin(p_sparse_bin, sparse_q, compressed=False)
    _write_epic_bin(p_sparse_gz, sparse_q, compressed=True)
    got_sparse_bin = read_epic_binary_track(p_sparse_bin)
    got_sparse_gz = read_epic_binary_track(p_sparse_gz)
    assert got_sparse_bin.dtype == np.dtype("<Q")
    assert got_sparse_gz.dtype == np.dtype("<Q")
    assert int(got_sparse_bin[-1]) == 5
    assert int(got_sparse_gz[-1]) == 5


def test_prepare_windowed_npz_and_h5_strips_auxiliaries_and_permutes(tmp_path: Path) -> None:
    """Verify (N,2,L) NPZ & (N,T,2,L) H5 case preservation, auxiliary stripping, and unpermute."""
    from weave.tasks.seq2initiation.data import (
        prepare_seq2initiation_dataset,
        validate_and_unpermute_seq2initiation_predictions,
    )

    rng = np.random.default_rng(7)
    n_train, n_val, seq_len = 6, 5, 16
    train_seqs = np.asarray(
        [
            "ACgtNNacGTACgtNN",
            "ttggCCaaTTggCCaa",
            "GGGGccccAAAAtttt",
            "acgtACGTacgtACGT",
            "nnAAccGGttNNacgt",
            "CCggTTaaGGccTTaa",
        ]
    )
    val_seqs = np.asarray(
        [
            "ACgtACgtNNacgtGT",
            "ggggAAAAccccTTTT",
            "TtAaCcGgTtAaCcGg",
            "aaCCggTTaaCCggTT",
            "NNacgtACGTnnACgt",
        ]
    )

    # Case 1: Windowed .npz (N, 2, L)
    train_targets = rng.uniform(0.0, 1.0, size=(n_train, 2, seq_len)).astype(np.float32)
    val_targets = rng.uniform(0.0, 1.0, size=(n_val, 2, seq_len)).astype(np.float32)
    train_srna = rng.uniform(0.0, 10.0, size=(n_train, 2, seq_len)).astype(np.float32)
    train_rep1 = rng.uniform(0.0, 5.0, size=(n_train, 2, seq_len)).astype(np.float32)
    train_rep2 = rng.uniform(0.0, 5.0, size=(n_train, 2, seq_len)).astype(np.float32)
    val_srna = rng.uniform(0.0, 10.0, size=(n_val, 2, seq_len)).astype(np.float32)
    val_mask1 = np.ones((n_val, 2, seq_len), dtype=bool)
    val_mask1[0, 1, :4] = False

    train_npz = tmp_path / "train.npz"
    val_npz = tmp_path / "val.npz"
    np.savez(
        train_npz,
        sequences=train_seqs,
        targets=train_targets,
        contigs=np.asarray([f"chr{i}" for i in range(n_train)]),
        srna_control=train_srna,
        rep1=train_rep1,
        rep2=train_rep2,
    )
    np.savez(
        val_npz,
        sequences=val_seqs,
        targets=val_targets,
        contigs=np.asarray([f"vchr{i}" for i in range(n_val)]),
        srna_control=val_srna,
        mask1=val_mask1,
    )

    pub_dir = tmp_path / "pub_npz"
    seal_dir = tmp_path / "seal_npz"
    prepared = prepare_seq2initiation_dataset(
        DatasetBundle(train_path=train_npz, val_path=val_npz),
        public_dir=pub_dir,
        sealed_dir=seal_dir,
        seed=42,
    )
    assert prepared.target_kind == TargetKind.PROFILE_1D
    assert prepared.prediction_file_ext == ".npz"
    assert prepared.val_inputs_mount_dir is None
    assert prepared.val_permutation_path is not None
    assert prepared.metadata["geometry"] == "windowed"
    assert prepared.metadata["has_val_mask"] is True
    assert "epic_masked_split" in prepared.ood_inputs_paths

    with np.load(pub_dir / "train.npz", allow_pickle=False) as tr:
        assert tr["sequences"].tolist() == train_seqs.tolist()
        assert "srna_control" in tr.files
        assert "rep1" in tr.files
        assert "rep2" in tr.files
        np.testing.assert_allclose(tr["targets"], train_targets)

    with np.load(prepared.val_inputs_path, allow_pickle=False) as vi:
        for forbidden in ("targets", "srna_control", "rep1", "rep2", "mask1", "mask2"):
            assert forbidden not in vi.files
        assert vi["row_id"].tolist() != [f"val_{i}" for i in range(n_val)]
        assert set(vi["sequences"].tolist()) == set(val_seqs.tolist())
        val_input_ids = vi["row_id"].tolist()

    assert prepared.rc_val_inputs_path is not None
    with np.load(prepared.rc_val_inputs_path, allow_pickle=False) as rci:
        for forbidden in ("targets", "srna_control", "rep1", "rep2", "mask1", "mask2"):
            assert forbidden not in rci.files
        with np.load(prepared.val_inputs_path, allow_pickle=False) as vi:
            assert rci["sequences"].tolist() == [
                reverse_complement_preserve_case(s) for s in vi["sequences"].tolist()
            ]

    # Predictions written in shuffled order -> validated and unpermuted back to canonical val order
    perm = np.load(prepared.val_permutation_path, allow_pickle=False)
    shuffled_preds = val_targets[perm]
    # Reorder predictions arbitrarily relative to val_inputs row_id to test row_id alignment too
    shuffle_order = [2, 0, 4, 1, 3]
    raw_preds_path = tmp_path / "raw_preds.npz"
    np.savez(
        raw_preds_path,
        row_id=np.asarray([val_input_ids[i] for i in shuffle_order]),
        preds=shuffled_preds[shuffle_order],
    )
    unperm_path = tmp_path / "unpermuted.npz"
    out = validate_and_unpermute_seq2initiation_predictions(prepared, raw_preds_path, unperm_path)
    assert out == unperm_path
    with np.load(unperm_path, allow_pickle=False) as up:
        assert up["row_id"].tolist() == [f"val_{i}" for i in range(n_val)]
        np.testing.assert_allclose(up["preds"], val_targets)

    # Case 2: Windowed .h5 (N, T, 2, L)
    n_tracks = 3
    h5_train = tmp_path / "train.h5"
    h5_val = tmp_path / "val.h5"
    train_mt = rng.uniform(0.0, 20.0, size=(n_train, n_tracks, 2, seq_len)).astype(np.float32)
    val_mt = rng.uniform(0.0, 20.0, size=(n_val, n_tracks, 2, seq_len)).astype(np.float32)
    with h5py.File(h5_train, "w") as f:
        f.create_dataset("sequences", data=np.asarray([s.encode("ascii") for s in train_seqs]))
        f.create_dataset("targets", data=train_mt)
        f.create_dataset("track_names", data=np.asarray([b"procap", b"cage", b"grocap"]))
        f.create_dataset("rep1", data=train_rep1)
    with h5py.File(h5_val, "w") as f:
        f.create_dataset("sequences", data=np.asarray([s.encode("ascii") for s in val_seqs]))
        f.create_dataset("targets", data=val_mt)
        f.create_dataset("track_names", data=np.asarray([b"procap", b"cage", b"grocap"]))
        f.create_dataset("rep1", data=np.zeros_like(val_srna))

    prep_h5 = prepare_seq2initiation_dataset(
        DatasetBundle(train_path=h5_train, val_path=h5_val),
        public_dir=tmp_path / "pub_h5",
        sealed_dir=tmp_path / "seal_h5",
        seed=99,
    )
    assert prep_h5.target_columns == ["procap", "cage", "grocap"]
    assert prep_h5.metadata["is_multitrack"] is True
    with np.load(prep_h5.example_submission_path, allow_pickle=False) as ex:
        assert ex["preds"].shape == (n_val, n_tracks, 2, seq_len)
    with np.load(prep_h5.val_inputs_path, allow_pickle=False) as vi_h5:
        assert "rep1" not in vi_h5.files
        assert "targets" not in vi_h5.files


def test_prepare_epic_archive_splits_contigs_and_auto_registers_masked_split(
    tmp_path: Path,
) -> None:
    """Verify EPIC archive ingestion isolates train/val contigs and auto-registers mask1 OOD."""
    from weave.tasks.seq2initiation.data import prepare_seq2initiation_dataset

    archive = tmp_path / "epic_nematostella"
    train_c1 = "ACgtACgtACgtACgtACgt"  # 20 bp
    train_c2 = "ttggCCaaTTggCCaaTTgg"  # 20 bp
    val_c1 = "GGGGccccAAAAttttGGGG"  # 20 bp

    _write_gz_text(
        archive / "genome" / "genome.fa.gz",
        f">chr_train1\n{train_c1}\n>chr_train2\n{train_c2}\n>chr_val1\n{val_c1}\n",
    )

    # Train template: chr_train1 [2, 10) + (8 bp), chr_train2 [0, 6) + (6 bp),
    # chr_train1 [2, 10) - (8 bp) => total 22 positions
    _write_gz_text(
        archive / "for_participants" / "template.train.bed.gz",
        "chr_train1\t2\t10\t.\t0\t+\n"
        "chr_train2\t0\t6\t.\t0\t+\n"
        "chr_train1\t2\t10\t.\t0\t-\n",
    )
    train_targets = np.linspace(0.0, 1.0, 22, dtype="<f8")
    _write_epic_bin(archive / "for_participants" / "csRNA-train.bin.gz", train_targets)

    rnaseq_vals = [float(i) * 0.5 for i in range(22)]
    _write_gz_text(
        archive / "for_participants" / "rnaseq-train.txt.gz",
        "".join(f"{v}\n" for v in rnaseq_vals),
    )
    _write_gz_text(
        archive / "for_participants" / "csRNA-nv-r1-train.bed.gz",
        "chr_train1\t2\t5\t.\t3.5\t+\nchr_train1\t6\t10\t.\t1.25\t-\n",
    )

    # Val template: chr_val1 [0, 10) + and [0, 10) - => total 20 positions
    _write_gz_text(
        archive / "for_participants" / "template.test.bed.gz",
        "chr_val1\t0\t10\t.\t0\t+\nchr_val1\t0\t10\t.\t0\t-\n",
    )
    val_targets = [round(0.05 * i, 5) for i in range(20)]
    _write_gz_text(
        archive / "ground_truth" / "csRNA-test.txt.gz",
        "".join(f"{v}\n" for v in val_targets),
    )
    val_mask1 = [1 if i % 2 == 0 else 0 for i in range(20)]
    _write_gz_text(
        archive / "scoring" / "mask1-test.txt.gz",
        "".join(f"{m}\n" for m in val_mask1),
    )

    pub_dir = tmp_path / "pub"
    seal_dir = tmp_path / "sealed"
    prepared = prepare_seq2initiation_dataset(
        DatasetBundle(
            train_path=archive,
            val_path=archive,
            task_config={"preset": "epic"},
        ),
        public_dir=pub_dir,
        sealed_dir=seal_dir,
        seed=42,
    )

    assert prepared.val_inputs_mount_dir == (seal_dir / "val_inputs").resolve()
    assert prepared.val_permutation_path is None
    assert prepared.prediction_file_ext == ".npz"

    # Public FASTA must contain ONLY train contigs (zero val contigs/bases)
    with IndexedFasta(pub_dir / "genome.fa") as pub_fa:
        assert set(pub_fa.contig_lengths.keys()) == {"chr_train1", "chr_train2"}
        assert "chr_val1" not in pub_fa.contig_lengths
        assert pub_fa.fetch("chr_train1", 0, 20, "+") == train_c1

    # Public train auxiliaries preserved
    np.testing.assert_allclose(np.load(pub_dir / "targets.npy"), train_targets.astype(np.float32))
    np.testing.assert_allclose(
        np.load(pub_dir / "srna_control.npy"), np.asarray(rnaseq_vals, dtype=np.float32)
    )
    rep1_loaded = np.load(pub_dir / "rep1.npy")
    assert rep1_loaded.shape == (22,)
    np.testing.assert_allclose(rep1_loaded[:3], np.array([3.5, 3.5, 3.5], dtype=np.float32))
    np.testing.assert_allclose(
        rep1_loaded[18:22], np.array([1.25, 1.25, 1.25, 1.25], dtype=np.float32)
    )

    # Sealed val_inputs must contain ONLY val contigs and ZERO labels/masks/sRNA files
    val_in_dir = prepared.val_inputs_mount_dir
    assert val_in_dir is not None
    val_files = {p.name for p in val_in_dir.rglob("*") if p.is_file()}
    assert val_files == {
        "genome.fa",
        "genome.fa.fai",
        "template.val.bed.gz",
        "val_unlabeled.init.yaml",
    }
    with IndexedFasta(val_in_dir / "genome.fa") as val_fa:
        assert set(val_fa.contig_lengths.keys()) == {"chr_val1"}
    val_yaml = yaml.safe_load((val_in_dir / "val_unlabeled.init.yaml").read_text(encoding="utf-8"))
    for secret_key in ("targets", "srna_control", "rep1", "rep2", "mask1", "mask2"):
        assert secret_key not in val_yaml

    # Masked split auto-registered
    assert "epic_masked_split" in prepared.ood_inputs_paths
    assert "epic_masked_split" in prepared.ood_labels_paths
    assert prepared.ood_inputs_mount_dirs["epic_masked_split"] == val_in_dir
    with np.load(prepared.val_labels_path, allow_pickle=False) as vl:
        np.testing.assert_array_equal(vl["mask1"], np.asarray(val_mask1, dtype=bool))
        np.testing.assert_allclose(vl["targets"], np.asarray(val_targets, dtype=np.float32))


def test_prepare_multi_species_manifest_and_flanked_label_free_rc_probe(
    tmp_path: Path,
) -> None:
    """Verify `*.multi.yaml` species_slices and flanked label-free RC probe invariance."""
    from weave.tasks.seq2initiation.data import (
        prepare_seq2initiation_dataset,
        read_template_bed,
    )

    rng = np.random.default_rng(123)
    bases = np.array(list("ACGTacgt"))
    sp1_val_seq = "".join(rng.choice(bases, size=1000).tolist())
    sp2_val_seq = "".join(rng.choice(bases, size=1000).tolist())
    sp1_tr_seq = "".join(rng.choice(bases, size=300).tolist())
    sp2_tr_seq = "".join(rng.choice(bases, size=300).tolist())

    def _build_species_dir(
        root: Path,
        species: str,
        tr_seq: str,
        val_seq: str,
        val_track_scale: float,
    ) -> tuple[Path, Path]:
        root.mkdir(parents=True, exist_ok=True)
        fa_path = root / f"{species}.fa"
        fa_path.write_text(
            f">{species}_tr\n{tr_seq}\n>{species}_val\n{val_seq}\n",
            encoding="utf-8",
        )
        tr_bed = root / f"{species}.train.bed.gz"
        _write_gz_text(
            tr_bed,
            f"{species}_tr\t20\t120\t.\t0\t+\n{species}_tr\t20\t120\t.\t0\t-\n",
        )
        tr_track = root / f"{species}.train.txt.gz"
        _write_gz_text(tr_track, "".join("0.1\n" for _ in range(200)))

        # Val intervals: two 300 bp regions on + and - -> 1200 positions per species
        val_bed = root / f"{species}.val.bed.gz"
        _write_gz_text(
            val_bed,
            f"{species}_val\t150\t450\t.\t0\t+\n"
            f"{species}_val\t550\t850\t.\t0\t+\n"
            f"{species}_val\t150\t450\t.\t0\t-\n"
            f"{species}_val\t550\t850\t.\t0\t-\n",
        )
        val_track = root / f"{species}.val.txt.gz"
        _write_gz_text(
            val_track,
            "".join(f"{(i % 7) * 0.1 * val_track_scale:.4f}\n" for i in range(1200)),
        )

        tr_manifest = root / f"{species}.train.init.yaml"
        tr_manifest.write_text(
            yaml.safe_dump(
                {
                    "species": species,
                    "assembly": f"{species}_v1",
                    "genome_fasta": fa_path.name,
                    "template_bed": tr_bed.name,
                    "csrna_track": tr_track.name,
                }
            ),
            encoding="utf-8",
        )
        val_manifest = root / f"{species}.val.init.yaml"
        val_manifest.write_text(
            yaml.safe_dump(
                {
                    "species": species,
                    "assembly": f"{species}_v1",
                    "genome_fasta": fa_path.name,
                    "template_bed": val_bed.name,
                    "csrna_track": val_track.name,
                }
            ),
            encoding="utf-8",
        )
        return tr_manifest, val_manifest

    sp1_tr, sp1_val = _build_species_dir(tmp_path / "sp1", "plodia", sp1_tr_seq, sp1_val_seq, 1.0)
    sp2_tr, sp2_val = _build_species_dir(tmp_path / "sp2", "octopus", sp2_tr_seq, sp2_val_seq, 1.0)

    train_multi = tmp_path / "train.multi.yaml"
    val_multi = tmp_path / "val.multi.yaml"
    train_multi.write_text(
        yaml.safe_dump({"species": [str(sp1_tr), str(sp2_tr)]}),
        encoding="utf-8",
    )
    val_multi.write_text(
        yaml.safe_dump({"species": [str(sp1_val), str(sp2_val)]}),
        encoding="utf-8",
    )

    cfg = {
        "rc_probe_max_full_bp": 1000,
        "rc_probe_bp": 400,
        "rc_probe_flank_bp": 100,
    }
    prep1 = prepare_seq2initiation_dataset(
        DatasetBundle(train_path=train_multi, val_path=val_multi, task_config=cfg),
        public_dir=tmp_path / "pub1",
        sealed_dir=tmp_path / "seal1",
        seed=42,
    )

    assert prep1.metadata["geometry"] == "multi_species"
    assert prep1.metadata["species"] == ["plodia", "octopus"]
    assert prep1.metadata["species_slices"] == [
        {"species": "plodia", "start": 0, "end": 1200},
        {"species": "octopus", "start": 1200, "end": 2400},
    ]
    assert prep1.metadata["rc_probe_is_full"] is False
    assert prep1.rc_val_inputs_mount_dir is not None

    rc_map_path = Path(prep1.metadata["rc_probe_map_path"])
    assert rc_map_path.is_file()
    with np.load(rc_map_path, allow_pickle=False) as rcm, np.load(
        prep1.val_labels_path, allow_pickle=False
    ) as vl:
        assert int(rcm["rc_total_positions"]) >= 400
        assert int(rcm["rc_total_positions"]) < 2400
        # Verify exact flanking context in RC FASTA matches source val contig RC
        rc_dir = prep1.rc_val_inputs_mount_dir
        src_val_seqs = {"plodia": sp1_val_seq, "octopus": sp2_val_seq}
        for sp in ("plodia", "octopus"):
            sp_fa_path = rc_dir / "species" / sp / "genome.fa"
            sp_bed_path = rc_dir / "species" / sp / "template.rc.bed.gz"
            if not sp_fa_path.exists():
                continue
            rc_ivs = read_template_bed(sp_bed_path)
            with IndexedFasta(sp_fa_path) as rc_fa:
                for iv in rc_ivs:
                    rc_contig_len = rc_fa.contig_lengths[iv.chrom]
                    # Interior core span must have flanking DNA on both sides
                    assert iv.start > 0
                    assert rc_contig_len - iv.end > 0
                    # Match against rc_probe_map entry
                    full_rc_seq = rc_fa.fetch(iv.chrom, 0, rc_contig_len, "+")
                    assert full_rc_seq in reverse_complement_preserve_case(src_val_seqs[sp])
        assert vl["species_slice_names"].tolist() == ["plodia", "octopus"]

    # Mutate val labels and re-prepare -> rc_val_inputs & rc_probe_map MUST be bit-identical
    _write_gz_text(
        tmp_path / "sp1" / "plodia.val.txt.gz",
        "".join(f"{9.99 if i < 50 else 0.0:.4f}\n" for i in range(1200)),
    )
    _write_gz_text(
        tmp_path / "sp2" / "octopus.val.txt.gz",
        "".join("0.0001\n" for _ in range(1200)),
    )
    prep2 = prepare_seq2initiation_dataset(
        DatasetBundle(train_path=train_multi, val_path=val_multi, task_config=cfg),
        public_dir=tmp_path / "pub2",
        sealed_dir=tmp_path / "seal2",
        seed=42,
    )
    rc1_hashes = {k: v for k, v in prep1.sha256_manifest.items() if k.startswith("rc_val_inputs")}
    rc2_hashes = {k: v for k, v in prep2.sha256_manifest.items() if k.startswith("rc_val_inputs")}
    assert rc1_hashes == rc2_hashes
    assert prep1.sha256_manifest["rc_probe_map"] == prep2.sha256_manifest["rc_probe_map"]


def test_validate_predictions_rejects_pickle_and_accepts_raw_npy_bytes(tmp_path: Path) -> None:
    """Verify `allow_pickle=False` rejects object arrays and magic-byte `.npy` normalizes."""
    from weave.tasks.seq2initiation.data import (
        prepare_seq2initiation_dataset,
        validate_and_unpermute_seq2initiation_predictions,
    )

    manifest_dir = tmp_path / "nat"
    manifest_dir.mkdir()
    (manifest_dir / "tr.fa").write_text(">c_tr\nACGTACGTAC\n", encoding="utf-8")
    (manifest_dir / "val.fa").write_text(">c_val\nTGCATGCATGCA\n", encoding="utf-8")
    _write_gz_text(manifest_dir / "tr.bed.gz", "c_tr\t0\t5\t.\t0\t+\nc_tr\t0\t5\t.\t0\t-\n")
    _write_gz_text(manifest_dir / "val.bed.gz", "c_val\t0\t6\t.\t0\t+\nc_val\t0\t6\t.\t0\t-\n")
    _write_gz_text(manifest_dir / "tr.txt.gz", "".join("0.2\n" for _ in range(10)))
    _write_gz_text(manifest_dir / "val.txt.gz", "".join("0.3\n" for _ in range(12)))

    tr_yaml = manifest_dir / "tr.init.yaml"
    val_yaml = manifest_dir / "val.init.yaml"
    tr_yaml.write_text(
        yaml.safe_dump(
            {
                "species": "nematostella",
                "genome_fasta": "tr.fa",
                "template_bed": "tr.bed.gz",
                "csrna_track": "tr.txt.gz",
            }
        ),
        encoding="utf-8",
    )
    val_yaml.write_text(
        yaml.safe_dump(
            {
                "species": "nematostella",
                "genome_fasta": "val.fa",
                "template_bed": "val.bed.gz",
                "csrna_track": "val.txt.gz",
            }
        ),
        encoding="utf-8",
    )

    prepared = prepare_seq2initiation_dataset(
        DatasetBundle(train_path=tr_yaml, val_path=val_yaml),
        public_dir=tmp_path / "pub",
        sealed_dir=tmp_path / "seal",
        seed=42,
    )

    # 1. Pickled object array in .npz must fail closed
    evil_npz = tmp_path / "evil.npz"
    np.savez(evil_npz, preds=np.array([{"exploit": 1}], dtype=object))
    with pytest.raises(ValueError, match="allow_pickle"):
        validate_and_unpermute_seq2initiation_predictions(
            prepared, evil_npz, tmp_path / "out_evil.npz"
        )

    # 2. Raw .npy bytes written directly to val_preds.npz must normalize cleanly
    raw_npy_as_npz = tmp_path / "val_preds.npz"
    arr = np.linspace(0.0, 1.0, 12, dtype=np.float32)
    with raw_npy_as_npz.open("wb") as handle:
        np.save(handle, arr)
    canon_out = tmp_path / "canon_val_preds.npz"
    res = validate_and_unpermute_seq2initiation_predictions(prepared, raw_npy_as_npz, canon_out)
    assert res == canon_out
    with np.load(canon_out, allow_pickle=False) as loaded:
        assert "preds" in loaded.files
        np.testing.assert_allclose(loaded["preds"], arr)

    # 3. Non-finite and wrong length fail closed
    bad_nan = tmp_path / "nan.npz"
    nan_arr = arr.copy()
    nan_arr[3] = np.nan
    np.savez(bad_nan, preds=nan_arr)
    with pytest.raises(ValueError, match="non-finite"):
        validate_and_unpermute_seq2initiation_predictions(prepared, bad_nan, tmp_path / "o1.npz")

    bad_len = tmp_path / "len.npz"
    np.savez(bad_len, preds=np.zeros(11, dtype=np.float32))
    with pytest.raises(ValueError, match="shape"):
        validate_and_unpermute_seq2initiation_predictions(prepared, bad_len, tmp_path / "o2.npz")

    # 4. RC length validation (full RC mode here -> 12 positions)
    rc_out = tmp_path / "canon_rc_preds.npz"
    validate_and_unpermute_seq2initiation_predictions(
        prepared, raw_npy_as_npz, rc_out, is_rc=True
    )

    # 5. Corrupt/truncated .npz and .npy normalize to ValueError (PredictionValidationError)
    corrupt_npz = tmp_path / "corrupt.npz"
    corrupt_npz.write_bytes(b"PK\x03\x04truncated_zip_header")
    with pytest.raises(ValueError, match="Corrupt or truncated"):
        validate_and_unpermute_seq2initiation_predictions(
            prepared, corrupt_npz, tmp_path / "o3.npz"
        )

    trunc_npy = tmp_path / "trunc_npy.npz"
    trunc_npy.write_bytes(raw_npy_as_npz.read_bytes()[:-10])
    with pytest.raises(ValueError, match=r"Corrupt or truncated|Failed to read all data"):
        validate_and_unpermute_seq2initiation_predictions(
            prepared, trunc_npy, tmp_path / "o4.npz"
        )


def test_prepare_ood_variant_effect_bridges_native_lab(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify windowed `variant_effect.npz` bridges to native FASTA+BED (`+`-then-`-`)."""
    from weave.tasks.seq2initiation.data import (
        prepare_seq2initiation_dataset,
        prepare_seq2initiation_ood_suite,
        read_template_bed,
    )

    # Build a native lab via BigWig mock to also exercise minus_track_sign="auto"
    nat_dir = tmp_path / "nat_bw"
    nat_dir.mkdir()
    (nat_dir / "g.fa").write_text(">c1\nACGTACGTACGT\n>c2\nTGCATGCATGCA\n", encoding="utf-8")
    _write_gz_text(nat_dir / "tr.bed.gz", "c1\t0\t8\t.\t0\t+\nc1\t0\t8\t.\t0\t-\n")
    _write_gz_text(nat_dir / "val.bed.gz", "c2\t0\t8\t.\t0\t+\nc2\t0\t8\t.\t0\t-\n")
    (nat_dir / "plus.bw").write_bytes(b"bw")
    (nat_dir / "minus.bw").write_bytes(b"bw")

    class _FakeBw:
        def values(self, chrom: str, start: int, end: int, *, numpy: bool = True) -> np.ndarray:
            n = end - start
            if chrom == "c1":
                return np.ones(n, dtype=np.float32)
            return np.full(n, 2.0, dtype=np.float32)

    class _FakeFigWigReader:
        def __init__(self, path: str) -> None:
            self.is_minus = path.endswith("minus.bw")

        def read(self, chroms: Any, starts: Any, *, width: int) -> np.ndarray:
            sign = -1.0 if self.is_minus else 1.0
            rows = [
                sign * _FakeBw().values(str(c), int(s), int(s) + int(width))
                for c, s in zip(chroms, starts, strict=True)
            ]
            return np.stack(rows, axis=0)

    import sys

    monkeypatch.setitem(sys.modules, "figwig", SimpleNamespace(BigWigReader=_FakeFigWigReader))

    tr_yaml = nat_dir / "tr.init.yaml"
    val_yaml = nat_dir / "val.init.yaml"
    for ypath, bed in ((tr_yaml, "tr.bed.gz"), (val_yaml, "val.bed.gz")):
        ypath.write_text(
            yaml.safe_dump(
                {
                    "species": "human",
                    "genome_fasta": "g.fa",
                    "template_bed": bed,
                    "plus_track": "plus.bw",
                    "minus_track": "minus.bw",
                }
            ),
            encoding="utf-8",
        )

    prepared = prepare_seq2initiation_dataset(
        DatasetBundle(train_path=tr_yaml, val_path=val_yaml),
        public_dir=tmp_path / "pub",
        sealed_dir=tmp_path / "seal",
        seed=42,
    )
    assert prepared.metadata["minus_track_abs_applied"] is True
    assert prepared.val_inputs_mount_dir is not None

    # Now bridge a windowed variant_effect.npz onto this native lab
    ve_npz = tmp_path / "variant_effect.npz"
    n_var, win_len = 3, 12
    seqs = np.asarray(["ACgtACgtACgt", "ACgtTTgtACgt", "GGgtACgtACgt"])
    targets = np.ones((n_var, 2, win_len), dtype=np.float32)
    np.savez(
        ve_npz,
        sequences=seqs,
        targets=targets,
        variant_id=np.asarray(["rs1", "rs1", "rs2"]),
        allele_role=np.asarray(["ref", "alt", "ref"]),
        srna_control=np.zeros((n_var, 2, win_len), dtype=np.float32),
    )

    in_entry, lbl_path, ood_mount = prepare_seq2initiation_ood_suite(
        "variant_effect",
        ve_npz,
        prepared,
        tmp_path / "ood_scratch",
        seed=42,
    )
    assert ood_mount is not None
    assert in_entry.is_relative_to(ood_mount)
    ood_files = {p.name for p in ood_mount.rglob("*") if p.is_file()}
    assert ood_files == {
        "genome.fa",
        "genome.fa.fai",
        "template.ood.bed.gz",
        "ood_unlabeled.init.yaml",
    }

    ivs = read_template_bed(ood_mount / "template.ood.bed.gz")
    assert len(ivs) == 2 * n_var
    assert [iv.strand for iv in ivs] == ["+", "+", "+", "-", "-", "-"]
    with IndexedFasta(ood_mount / "genome.fa") as fa:
        for i, seq in enumerate(seqs.tolist()):
            assert fa.fetch(ivs[i].chrom, 0, win_len, "+") == seq

    with np.load(lbl_path, allow_pickle=False) as lbl:
        assert bool(lbl["bridged_native"]) is True
        assert int(lbl["n_windows"]) == n_var
        assert int(lbl["window_len"]) == win_len
        assert lbl["variant_id"].tolist() == ["rs1", "rs1", "rs2"]
        assert lbl["allele_role"].tolist() == ["ref", "alt", "ref"]
        np.testing.assert_allclose(lbl["targets"], targets)
