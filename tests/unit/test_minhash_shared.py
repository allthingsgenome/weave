"""Tests for shared OPH MinHash engine and genome-scale tiled containment."""

from __future__ import annotations

import numpy as np

from weave.tasks._minhash import (
    _batch_minhash_signatures,
    _encode_kmer_codes,
    _exact_jaccard,
    _find_minhash_homologs,
    _minhash_signature,
    canonical_kmers,
    find_tiled_containment_homologs,
    forward_kmers,
    strip_n_bases,
    strip_non_acgt_uppercase_only,
)


def _random_dna(rng: np.random.Generator, length: int, *, lowercase: bool = False) -> str:
    bases = np.array(["a", "c", "g", "t"] if lowercase else ["A", "C", "G", "T"])
    return "".join(bases[rng.integers(0, 4, size=length)].tolist())


def test_strip_non_acgt_uppercase_only_drops_lowercase_and_n() -> None:
    assert strip_non_acgt_uppercase_only("ACgtNNTGac") == "ACTG"
    assert strip_non_acgt_uppercase_only("acgtuU!@#NNACGT") == "TACGT"
    assert strip_non_acgt_uppercase_only("acgtnn") == ""
    assert strip_n_bases("nnAcgTu!@#") == "ACGTT"


def test_tiled_containment_ignores_shared_lowercase_transposon() -> None:
    rng = np.random.default_rng(101)
    shared_repeat = _random_dna(rng, 12_000, lowercase=True)

    train_contigs = {
        "chr1_train": _random_dna(rng, 9_000) + shared_repeat + _random_dna(rng, 9_000),
    }
    val_contigs = {
        "chr2_val": _random_dna(rng, 9_000) + shared_repeat + _random_dna(rng, 9_000),
    }

    res_upper = find_tiled_containment_homologs(
        train_contigs,
        val_contigs,
        k=15,
        tile_bp=10_000,
        min_unmasked_bp=2_000,
        tile_jaccard_threshold=0.5,
        containment_threshold=0.5,
        uppercase_only=True,
    )
    assert res_upper["n_flagged_contigs"] == 0
    assert res_upper["flagged_contigs"] == []
    assert res_upper["max_containment"] == 0.0
    assert res_upper["uppercase_only"] is True

    # With uppercase_only=False, the shared 12 kb repeat triggers a containment flag.
    res_all = find_tiled_containment_homologs(
        train_contigs,
        val_contigs,
        k=15,
        tile_bp=10_000,
        min_unmasked_bp=2_000,
        tile_jaccard_threshold=0.5,
        containment_threshold=0.3,
        uppercase_only=False,
    )
    assert res_all["n_flagged_contigs"] == 1
    assert res_all["max_containment"] >= 0.3
    assert res_all["flagged_contigs"][0]["val_contig"] == "chr2_val"
    assert "chr1_train" in res_all["flagged_contigs"][0]["train_contigs"]
    assert res_all["uppercase_only"] is False


def test_tiled_containment_catches_uppercase_haplotig_duplication() -> None:
    rng = np.random.default_rng(202)
    haplotig = _random_dna(rng, 12_000)
    train_contigs = {
        "chr1_train": haplotig + _random_dna(rng, 18_000),
        "chr3_train": _random_dna(rng, 20_000),
    }
    val_contigs = {
        "chr2_haplotig": haplotig,
        "chr4_clean": _random_dna(rng, 20_000),
    }

    res = find_tiled_containment_homologs(
        train_contigs,
        val_contigs,
        k=15,
        tile_bp=10_000,
        min_unmasked_bp=2_000,
        tile_jaccard_threshold=0.5,
        containment_threshold=0.5,
        uppercase_only=True,
    )
    assert res["n_flagged_contigs"] == 1
    assert res["max_containment"] >= 0.5
    flagged = res["flagged_contigs"]
    assert len(flagged) == 1
    assert flagged[0]["val_contig"] == "chr2_haplotig"
    assert flagged[0]["train_contigs"] == ["chr1_train"]
    assert flagged[0]["n_matched_tiles"] >= 1
    assert flagged[0]["n_valid_tiles"] == 2
    assert flagged[0]["containment"] >= 0.5
    assert flagged[0]["max_tile_jaccard"] > 0.9


def test_seq2function_splits_reexports_minhash_symbols() -> None:
    import weave.tasks.seq2function.splits as s2f_splits

    assert s2f_splits.strip_n_bases is strip_n_bases
    assert s2f_splits.forward_kmers is forward_kmers
    assert s2f_splits.canonical_kmers is canonical_kmers
    assert s2f_splits._encode_kmer_codes is _encode_kmer_codes
    assert s2f_splits._minhash_signature is _minhash_signature
    assert s2f_splits._batch_minhash_signatures is _batch_minhash_signatures
    assert s2f_splits._exact_jaccard is _exact_jaccard
    assert s2f_splits._find_minhash_homologs is _find_minhash_homologs
