"""Unit tests for `seq2initiation` fail-closed split-leakage audit."""

from __future__ import annotations

import gzip
from pathlib import Path

import numpy as np
import pytest
import yaml

from weave.tasks.base import DatasetBundle
from weave.tasks.seq2initiation.data import prepare_seq2initiation_dataset
from weave.tasks.seq2initiation.fasta import reverse_complement_preserve_case


def _write_gz_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        handle.write(text)


def _random_dna(
    rng: np.random.Generator,
    length: int,
    *,
    lowercase: bool = False,
    gc_prob: float = 0.5,
) -> str:
    at_p = (1.0 - gc_prob) / 2.0
    gc_p = gc_prob / 2.0
    bases = np.array(["a", "c", "g", "t"] if lowercase else ["A", "C", "G", "T"])
    idx = rng.choice(4, size=length, p=[at_p, gc_p, gc_p, at_p])
    return "".join(bases[idx].tolist())


def _prepare_native_pair(
    tmp_path: Path,
    *,
    name: str,
    fasta_contigs: dict[str, str],
    train_bed_lines: list[str],
    val_bed_lines: list[str],
    species: str = "nematostella",
    task_config: dict[str, object] | None = None,
) -> DatasetBundle:
    root = tmp_path / name
    root.mkdir(parents=True, exist_ok=True)
    fa_path = root / "genome.fa"
    fa_lines = [f">{cname}\n{seq}\n" for cname, seq in fasta_contigs.items()]
    fa_path.write_text("".join(fa_lines), encoding="utf-8")

    tr_bed = root / "train.bed.gz"
    val_bed = root / "val.bed.gz"
    _write_gz_text(tr_bed, "".join(f"{line}\n" for line in train_bed_lines))
    _write_gz_text(val_bed, "".join(f"{line}\n" for line in val_bed_lines))

    def _bed_len(lines: list[str]) -> int:
        total = 0
        for line in lines:
            parts = line.split("\t")
            total += int(parts[2]) - int(parts[1])
        return total

    tr_track = root / "train.txt.gz"
    val_track = root / "val.txt.gz"
    _write_gz_text(tr_track, "".join("0.1\n" for _ in range(_bed_len(train_bed_lines))))
    _write_gz_text(val_track, "".join("0.2\n" for _ in range(_bed_len(val_bed_lines))))

    tr_yaml = root / "train.init.yaml"
    val_yaml = root / "val.init.yaml"
    tr_yaml.write_text(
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
    val_yaml.write_text(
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
    return DatasetBundle(
        train_path=tr_yaml,
        val_path=val_yaml,
        task_config=dict(task_config or {}),
    )


def test_native_audit_fails_on_shared_contig_or_strand_split_and_passes_clean_split(
    tmp_path: Path,
) -> None:
    """Verify contig disjointness, strand-split fail-closed errors, and clean split pass."""
    from weave.tasks.seq2initiation.splits import audit_seq2initiation_splits

    rng = np.random.default_rng(11)
    c1 = _random_dna(rng, 25_000)
    c2 = _random_dna(rng, 25_000)

    # 1. Clean contig split -> ok=True
    clean_bundle = _prepare_native_pair(
        tmp_path,
        name="clean",
        fasta_contigs={"chr1": c1, "chr2": c2},
        train_bed_lines=["chr1\t0\t1000\t.\t0\t+", "chr1\t0\t1000\t.\t0\t-"],
        val_bed_lines=["chr2\t0\t1000\t.\t0\t+", "chr2\t0\t1000\t.\t0\t-"],
    )
    clean_prep = prepare_seq2initiation_dataset(
        clean_bundle,
        public_dir=tmp_path / "clean_pub",
        sealed_dir=tmp_path / "clean_seal",
    )
    clean_report = audit_seq2initiation_splits(clean_prep)
    assert clean_report.ok is True
    assert clean_report.errors == []
    assert clean_report.kmer_size == 15

    # 2. Shared contig (same strand) -> ok=False
    shared_bundle = _prepare_native_pair(
        tmp_path,
        name="shared",
        fasta_contigs={"chr1": c1, "chr2": c2},
        train_bed_lines=["chr1\t0\t1000\t.\t0\t+", "chr1\t0\t1000\t.\t0\t-"],
        val_bed_lines=["chr1\t2000\t3000\t.\t0\t+", "chr1\t2000\t3000\t.\t0\t-"],
    )
    shared_prep = prepare_seq2initiation_dataset(
        shared_bundle,
        public_dir=tmp_path / "shared_pub",
        sealed_dir=tmp_path / "shared_seal",
    )
    shared_report = audit_seq2initiation_splits(shared_prep)
    assert shared_report.ok is False
    assert any("contig" in err.lower() for err in shared_report.errors)

    # 3. Strand-split on same contig (+ in train, - in val) -> ok=False
    strand_bundle = _prepare_native_pair(
        tmp_path,
        name="strand_split",
        fasta_contigs={"chr1": c1},
        train_bed_lines=["chr1\t0\t1000\t.\t0\t+"],
        val_bed_lines=["chr1\t0\t1000\t.\t0\t-"],
    )
    strand_prep = prepare_seq2initiation_dataset(
        strand_bundle,
        public_dir=tmp_path / "strand_pub",
        sealed_dir=tmp_path / "strand_seal",
    )
    strand_report = audit_seq2initiation_splits(strand_prep)
    assert strand_report.ok is False
    assert any("strand" in err.lower() for err in strand_report.errors)
    assert strand_report.checks["strand_split_contigs"]["count"] == 1


def test_native_audit_passes_shared_lowercase_repeats_and_fails_uppercase_haplotig(
    tmp_path: Path,
) -> None:
    """Verify lowercase repeats warn only, uppercase haplotigs fail, and warn/off modes work."""
    from weave.tasks.seq2initiation.splits import audit_seq2initiation_splits

    rng = np.random.default_rng(42)
    shared_repeat = _random_dna(rng, 12_000, lowercase=True)

    # Case A: Shared 12 kb lowercase transposon across distinct chromosomes -> ok=True + warning
    rep_train = _random_dna(rng, 9_000) + shared_repeat + _random_dna(rng, 9_000)
    rep_val = _random_dna(rng, 9_000) + shared_repeat + _random_dna(rng, 9_000)
    rep_bundle = _prepare_native_pair(
        tmp_path,
        name="repeat",
        fasta_contigs={"chr1": rep_train, "chr2": rep_val},
        train_bed_lines=["chr1\t0\t1000\t.\t0\t+", "chr1\t0\t1000\t.\t0\t-"],
        val_bed_lines=["chr2\t0\t1000\t.\t0\t+", "chr2\t0\t1000\t.\t0\t-"],
    )
    rep_prep = prepare_seq2initiation_dataset(
        rep_bundle,
        public_dir=tmp_path / "rep_pub",
        sealed_dir=tmp_path / "rep_seal",
    )
    rep_report = audit_seq2initiation_splits(rep_prep)
    assert rep_report.ok is True
    assert rep_report.errors == []
    assert any("repeat" in w.lower() for w in rep_report.warnings)
    assert rep_report.checks["repeat_masked_overlap"]["n_repeat_only_tile_pairs"] > 0

    # Case B: Identical 12 kb uppercase haplotig across train/val contigs -> ok=False
    haplotig = _random_dna(rng, 12_000, lowercase=False)
    hap_train = haplotig + _random_dna(rng, 18_000)
    hap_val = haplotig
    hap_bundle = _prepare_native_pair(
        tmp_path,
        name="haplotig",
        fasta_contigs={"chr1": hap_train, "chr2_hap": hap_val},
        train_bed_lines=["chr1\t0\t1000\t.\t0\t+", "chr1\t0\t1000\t.\t0\t-"],
        val_bed_lines=["chr2_hap\t0\t1000\t.\t0\t+", "chr2_hap\t0\t1000\t.\t0\t-"],
    )
    hap_prep = prepare_seq2initiation_dataset(
        hap_bundle,
        public_dir=tmp_path / "hap_pub",
        sealed_dir=tmp_path / "hap_seal",
    )
    hap_err_report = audit_seq2initiation_splits(hap_prep)
    assert hap_err_report.ok is False
    assert any("haplotig" in err.lower() for err in hap_err_report.errors)

    # `haplotig_audit_mode="warn"` downgrades haplotig overlap to a warning (`ok=True`)
    hap_warn_report = audit_seq2initiation_splits(
        hap_prep, task_config={"haplotig_audit_mode": "warn"}
    )
    assert hap_warn_report.ok is True
    assert hap_warn_report.errors == []
    assert any("haplotig" in w.lower() for w in hap_warn_report.warnings)

    # `haplotig_audit_mode="off"` skips haplotig scanning cleanly
    hap_off_report = audit_seq2initiation_splits(
        hap_prep, task_config={"haplotig_audit_mode": "off"}
    )
    assert hap_off_report.ok is True
    assert hap_off_report.checks["haplotig_homology"]["mode"] == "off"


def test_native_audit_warns_on_gc_mismatch(tmp_path: Path) -> None:
    """Verify |gc_train - gc_val| > 0.05 emits a non-fatal warning (ok=True)."""
    from weave.tasks.seq2initiation.splits import audit_seq2initiation_splits

    rng = np.random.default_rng(77)
    gc_rich = _random_dna(rng, 25_000, gc_prob=0.72)
    at_rich = _random_dna(rng, 25_000, gc_prob=0.28)

    gc_bundle = _prepare_native_pair(
        tmp_path,
        name="gc_skew",
        fasta_contigs={"chr1": gc_rich, "chr2": at_rich},
        train_bed_lines=["chr1\t0\t1000\t.\t0\t+", "chr1\t0\t1000\t.\t0\t-"],
        val_bed_lines=["chr2\t0\t1000\t.\t0\t+", "chr2\t0\t1000\t.\t0\t-"],
    )
    gc_prep = prepare_seq2initiation_dataset(
        gc_bundle,
        public_dir=tmp_path / "gc_pub",
        sealed_dir=tmp_path / "gc_seal",
    )
    report = audit_seq2initiation_splits(gc_prep)
    assert report.ok is True
    assert report.errors == []
    assert any("gc" in w.lower() for w in report.warnings)
    sp_gc = report.checks["gc_balance"]["per_species"]["nematostella"]
    assert sp_gc["abs_diff"] > 0.05


def test_windowed_audit_catches_exact_rc_interval_overlap_and_minhash(tmp_path: Path) -> None:
    """Verify windowed audit: contig/interval overlap, exact/RC overlap, and uppercase MinHash."""
    from weave.tasks.seq2initiation.splits import audit_seq2initiation_splits

    rng = np.random.default_rng(99)
    win_len = 600

    def _save_windowed(
        tag: str,
        *,
        tr_seqs: list[str],
        va_seqs: list[str],
        tr_contigs: list[str],
        va_contigs: list[str],
        tr_starts: list[int],
        tr_ends: list[int],
        va_starts: list[int],
        va_ends: list[int],
        task_config: dict[str, object] | None = None,
    ) -> object:
        tr_path = tmp_path / f"{tag}_train.npz"
        va_path = tmp_path / f"{tag}_val.npz"
        np.savez(
            tr_path,
            sequences=np.asarray(tr_seqs),
            targets=np.zeros((len(tr_seqs), 2, win_len), dtype=np.float32),
            contigs=np.asarray(tr_contigs),
            starts=np.asarray(tr_starts, dtype=np.int64),
            ends=np.asarray(tr_ends, dtype=np.int64),
        )
        np.savez(
            va_path,
            sequences=np.asarray(va_seqs),
            targets=np.zeros((len(va_seqs), 2, win_len), dtype=np.float32),
            contigs=np.asarray(va_contigs),
            starts=np.asarray(va_starts, dtype=np.int64),
            ends=np.asarray(va_ends, dtype=np.int64),
        )
        prep = prepare_seq2initiation_dataset(
            DatasetBundle(
                train_path=tr_path,
                val_path=va_path,
                task_config=dict(task_config or {}),
            ),
            public_dir=tmp_path / f"{tag}_pub",
            sealed_dir=tmp_path / f"{tag}_seal",
        )
        return audit_seq2initiation_splits(prep, task_config=task_config)

    tr_clean = [_random_dna(rng, win_len) for _ in range(4)]
    va_clean = [_random_dna(rng, win_len) for _ in range(4)]

    # 1. Shared contig with allow_same_contig_windows=False -> fail; True + disjoint -> pass
    rep_disallowed = _save_windowed(
        "same_contig_err",
        tr_seqs=tr_clean,
        va_seqs=va_clean,
        tr_contigs=["chr1"] * 4,
        va_contigs=["chr1"] * 4,
        tr_starts=[0, 1000, 2000, 3000],
        tr_ends=[600, 1600, 2600, 3600],
        va_starts=[5000, 6000, 7000, 8000],
        va_ends=[5600, 6600, 7600, 8600],
        task_config={"allow_same_contig_windows": False},
    )
    assert rep_disallowed.ok is False  # type: ignore[attr-defined]
    assert any("contig" in e.lower() for e in rep_disallowed.errors)  # type: ignore[attr-defined]

    rep_allowed_disjoint = _save_windowed(
        "same_contig_ok",
        tr_seqs=tr_clean,
        va_seqs=va_clean,
        tr_contigs=["chr1"] * 4,
        va_contigs=["chr1"] * 4,
        tr_starts=[0, 1000, 2000, 3000],
        tr_ends=[600, 1600, 2600, 3600],
        va_starts=[5000, 6000, 7000, 8000],
        va_ends=[5600, 6600, 7600, 8600],
        task_config={"allow_same_contig_windows": True},
    )
    assert rep_allowed_disjoint.ok is True  # type: ignore[attr-defined]
    assert rep_allowed_disjoint.kmer_size == 15  # type: ignore[attr-defined]

    # 2. Overlapping [start, end) intervals even with allow_same_contig_windows=True -> fail
    rep_overlap = _save_windowed(
        "same_contig_overlap",
        tr_seqs=tr_clean,
        va_seqs=va_clean,
        tr_contigs=["chr1"] * 4,
        va_contigs=["chr1"] * 4,
        tr_starts=[0, 1000, 2000, 3000],
        tr_ends=[600, 1600, 2600, 3600],
        va_starts=[2400, 6000, 7000, 8000],
        va_ends=[3000, 6600, 7600, 8600],
        task_config={"allow_same_contig_windows": True},
    )
    assert rep_overlap.ok is False  # type: ignore[attr-defined]
    assert any("overlap" in e.lower() for e in rep_overlap.errors)  # type: ignore[attr-defined]

    # 3. Exact & RC sequence overlap across distinct contigs -> fail
    rep_exact = _save_windowed(
        "exact_seq",
        tr_seqs=tr_clean,
        va_seqs=[tr_clean[0], *va_clean[1:]],
        tr_contigs=["chr1"] * 4,
        va_contigs=["chr2"] * 4,
        tr_starts=[0, 1000, 2000, 3000],
        tr_ends=[600, 1600, 2600, 3600],
        va_starts=[0, 1000, 2000, 3000],
        va_ends=[600, 1600, 2600, 3600],
    )
    assert rep_exact.ok is False  # type: ignore[attr-defined]
    assert any("exact" in e.lower() for e in rep_exact.errors)  # type: ignore[attr-defined]

    rep_rc = _save_windowed(
        "rc_seq",
        tr_seqs=tr_clean,
        va_seqs=[reverse_complement_preserve_case(tr_clean[1]), *va_clean[1:]],
        tr_contigs=["chr1"] * 4,
        va_contigs=["chr2"] * 4,
        tr_starts=[0, 1000, 2000, 3000],
        tr_ends=[600, 1600, 2600, 3600],
        va_starts=[0, 1000, 2000, 3000],
        va_ends=[600, 1600, 2600, 3600],
    )
    assert rep_rc.ok is False  # type: ignore[attr-defined]
    assert any("rc" in e.lower() for e in rep_rc.errors)  # type: ignore[attr-defined]

    # 4. Near-homolog (95% identical uppercase bases, non-exact) caught by k=15 MinHash
    orig = tr_clean[2]
    mutated = list(orig)
    # Flip 2 bases near edges so sequences are not identical but Jaccard > 0.85
    mutated[5] = "A" if mutated[5] != "A" else "C"
    mutated[-5] = "G" if mutated[-5] != "G" else "T"
    rep_mh = _save_windowed(
        "minhash",
        tr_seqs=tr_clean,
        va_seqs=["".join(mutated), *va_clean[1:]],
        tr_contigs=["chr1"] * 4,
        va_contigs=["chr2"] * 4,
        tr_starts=[0, 1000, 2000, 3000],
        tr_ends=[600, 1600, 2600, 3600],
        va_starts=[0, 1000, 2000, 3000],
        va_ends=[600, 1600, 2600, 3600],
    )
    assert rep_mh.ok is False  # type: ignore[attr-defined]
    assert any("minhash" in e.lower() for e in rep_mh.errors)  # type: ignore[attr-defined]

    # 5. Short sequences (<= 500 bp) select k=11 automatically
    short_len = 300
    tr_short = tmp_path / "short_tr.npz"
    va_short = tmp_path / "short_va.npz"
    np.savez(
        tr_short,
        sequences=np.asarray([_random_dna(rng, short_len) for _ in range(3)]),
        targets=np.zeros((3, 2, short_len), dtype=np.float32),
        contigs=np.asarray(["chr1"] * 3),
    )
    np.savez(
        va_short,
        sequences=np.asarray([_random_dna(rng, short_len) for _ in range(3)]),
        targets=np.zeros((3, 2, short_len), dtype=np.float32),
        contigs=np.asarray(["chr2"] * 3),
    )
    short_prep = prepare_seq2initiation_dataset(
        DatasetBundle(train_path=tr_short, val_path=va_short),
        public_dir=tmp_path / "short_pub",
        sealed_dir=tmp_path / "short_seal",
    )
    short_rep = audit_seq2initiation_splits(short_prep)
    assert short_rep.ok is True
    assert short_rep.kmer_size == 11


def test_audit_validates_threshold_and_multispecies_disjointness(tmp_path: Path) -> None:
    """Verify invalid threshold raises ValueError and multi-species uses (species, contig)."""
    from weave.tasks.seq2initiation.splits import audit_seq2initiation_splits

    rng = np.random.default_rng(55)
    b1 = _prepare_native_pair(
        tmp_path,
        name="sp1",
        species="plodia",
        fasta_contigs={"chr1": _random_dna(rng, 2000), "chr2": _random_dna(rng, 2000)},
        train_bed_lines=["chr1\t0\t500\t.\t0\t+", "chr1\t0\t500\t.\t0\t-"],
        val_bed_lines=["chr2\t0\t500\t.\t0\t+", "chr2\t0\t500\t.\t0\t-"],
    )
    b2 = _prepare_native_pair(
        tmp_path,
        name="sp2",
        species="octopus",
        fasta_contigs={"chr1": _random_dna(rng, 2000), "chr2": _random_dna(rng, 2000)},
        train_bed_lines=["chr2\t0\t500\t.\t0\t+", "chr2\t0\t500\t.\t0\t-"],
        val_bed_lines=["chr1\t0\t500\t.\t0\t+", "chr1\t0\t500\t.\t0\t-"],
    )
    tr_multi = tmp_path / "train.multi.yaml"
    va_multi = tmp_path / "val.multi.yaml"
    tr_multi.write_text(
        yaml.safe_dump({"species": [str(b1.train_path), str(b2.train_path)]}),
        encoding="utf-8",
    )
    va_multi.write_text(
        yaml.safe_dump({"species": [str(b1.val_path), str(b2.val_path)]}),
        encoding="utf-8",
    )
    prep = prepare_seq2initiation_dataset(
        DatasetBundle(train_path=tr_multi, val_path=va_multi),
        public_dir=tmp_path / "multi_pub",
        sealed_dir=tmp_path / "multi_seal",
    )
    report = audit_seq2initiation_splits(prep)
    assert report.ok is True
    assert set(report.checks["gc_balance"]["per_species"].keys()) == {"plodia", "octopus"}

    with pytest.raises(ValueError, match="homology_threshold"):
        audit_seq2initiation_splits(prep, homology_threshold=0.0)


def test_windowed_audit_catches_strand_split_contigs(tmp_path: Path) -> None:
    """Verify windowed datasets preserve `strands` metadata and fail closed on strand splits."""
    from weave.tasks.seq2initiation.splits import audit_seq2initiation_splits

    rng = np.random.default_rng(109)
    win_len = 64
    tr_path = tmp_path / "strand_tr.npz"
    va_path = tmp_path / "strand_va.npz"
    np.savez(
        tr_path,
        sequences=np.asarray([_random_dna(rng, win_len) for _ in range(3)]),
        targets=np.zeros((3, 2, win_len), dtype=np.float32),
        contigs=np.asarray(["chr1"] * 3),
        starts=np.asarray([0, 200, 400], dtype=np.int64),
        ends=np.asarray([64, 264, 464], dtype=np.int64),
        strands=np.asarray(["+"] * 3),
    )
    np.savez(
        va_path,
        sequences=np.asarray([_random_dna(rng, win_len) for _ in range(3)]),
        targets=np.zeros((3, 2, win_len), dtype=np.float32),
        contigs=np.asarray(["chr1"] * 3),
        starts=np.asarray([1000, 1200, 1400], dtype=np.int64),
        ends=np.asarray([1064, 1264, 1464], dtype=np.int64),
        strands=np.asarray(["-"] * 3),
    )
    prep = prepare_seq2initiation_dataset(
        DatasetBundle(
            train_path=tr_path,
            val_path=va_path,
            task_config={"allow_same_contig_windows": True},
        ),
        public_dir=tmp_path / "pub",
        sealed_dir=tmp_path / "seal",
    )
    report = audit_seq2initiation_splits(
        prep, task_config={"allow_same_contig_windows": True}
    )
    assert report.ok is False
    assert report.checks["strand_split_contigs"]["count"] == 1
    assert any("strand" in err.lower() for err in report.errors)
