"""Unit tests for `seq2initiation` config, FASTA+.fai I/O, and lazy BigWig/FigWig adapter."""

from __future__ import annotations

import gzip
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from weave.paths import SymlinkViolationError


def test_config_unit_interval_resolution() -> None:
    """Verify `Seq2InitiationConfig` defaults, extra='ignore', and unit-interval resolution."""
    from weave.tasks.seq2initiation.config import Seq2InitiationConfig

    default_cfg = Seq2InitiationConfig.from_mapping(None)
    assert default_cfg.preset == "general"
    assert default_cfg.require_unit_interval is None
    assert default_cfg.val_mask == "auto"
    assert default_cfg.score_scale == 100_000
    assert default_cfg.noise_threshold == 0.0
    assert default_cfg.active_min_total == 10.0
    assert default_cfg.profile_window_bp == 1_000
    assert default_cfg.bootstrap_block_bp == 50_000
    assert default_cfg.rc_probe_max_full_bp == 10_000_000
    assert default_cfg.rc_probe_bp == 2_000_000
    assert default_cfg.rc_probe_flank_bp == 65_536
    assert default_cfg.haplotig_audit_mode == "error"
    assert default_cfg.haplotig_tile_bp == 10_000
    assert default_cfg.haplotig_containment_threshold == 0.5
    assert default_cfg.allow_same_contig_windows is False
    assert default_cfg.minus_track_sign == "auto"
    assert default_cfg.input_format == "auto"

    assert default_cfg.requires_unit_interval("profile.geom_mean") is False
    assert default_cfg.requires_unit_interval("epic.geom_mean") is True

    epic_cfg = Seq2InitiationConfig.from_mapping(
        {"preset": "epic", "unknown_future_field": "ignored"}
    )
    assert epic_cfg.preset == "epic"
    assert epic_cfg.requires_unit_interval("profile.geom_mean") is True

    explicit_false = Seq2InitiationConfig(preset="epic", require_unit_interval=False)
    assert explicit_false.requires_unit_interval("epic.geom_mean") is False

    explicit_true = Seq2InitiationConfig(preset="general", require_unit_interval=True)
    assert explicit_true.requires_unit_interval("profile.geom_mean") is True


def test_fasta_subset_preserves_case_and_rc_fetch_exact(tmp_path: Path) -> None:
    """Verify .fa.gz subsetting, 80-bp .fai wrapping, case-preserving RC, and symlink guard."""
    from weave.tasks.seq2initiation.fasta import (
        IndexedFasta,
        reverse_complement_preserve_case,
        write_contigs_with_fai,
        write_fasta_subset_with_fai,
    )

    assert reverse_complement_preserve_case("ACgtNNacGT") == "ACgtNNacGT"
    assert reverse_complement_preserve_case("AAccGGttUu") == "aAaaCCggTT"

    chr1_seq = ("AaCcGgTtNn" * 21) + "ACgt"  # 214 bp -> spans 3 lines (80 + 80 + 54)
    chr2_seq = "ACgtNNacGT"
    chr_drop_seq = "TTTTTTTTTT"

    src_gz = tmp_path / "genome.fa.gz"
    with gzip.open(src_gz, "wt", encoding="utf-8") as handle:
        handle.write(f">chr1 primary contig\n{chr1_seq[:50]}\n{chr1_seq[50:]}\n")
        handle.write(f">chr2\n{chr2_seq}\n")
        handle.write(f">chr_drop\n{chr_drop_seq}\n")

    dst_fa = tmp_path / "subset.fa"
    lengths = write_fasta_subset_with_fai(src_gz, {"chr1", "chr2"}, dst_fa)
    assert lengths == {"chr1": len(chr1_seq), "chr2": len(chr2_seq)}

    fai_path = Path(f"{dst_fa}.fai")
    assert fai_path.is_file()
    fa_lines = dst_fa.read_text(encoding="utf-8").splitlines()
    assert fa_lines[0] == ">chr1"
    assert len(fa_lines[1]) == 80
    assert len(fa_lines[2]) == 80
    assert len(fa_lines[3]) == 54

    with IndexedFasta(dst_fa) as fa:
        assert fa.contig_lengths == {"chr1": len(chr1_seq), "chr2": len(chr2_seq)}
        assert fa.fetch("chr2", 0, 10, "+") == "ACgtNNacGT"
        assert fa.fetch("chr2", 0, 10, "-") == "ACgtNNacGT"
        # Cross-line fetch spanning lines 0 -> 1 -> 2
        assert fa.fetch("chr1", 75, 165, "+") == chr1_seq[75:165]
        assert fa.fetch("chr1", 75, 165, "-") == reverse_complement_preserve_case(chr1_seq[75:165])
        assert fa.fetch("chr1", 10, 10, "+") == ""

    # write_contigs_with_fai roundtrip
    contigs_fa = write_contigs_with_fai({"c1": chr1_seq, "c2": "aCgT"}, tmp_path / "contigs.fa")
    assert contigs_fa == tmp_path / "contigs.fa"
    with IndexedFasta(contigs_fa) as fa2:
        assert fa2.fetch("c1", 0, len(chr1_seq), "+") == chr1_seq
        assert fa2.fetch("c2", 0, 4, "-") == "AcGt"

    # Unindexed .fa fallback + error cases
    raw_fa = tmp_path / "unindexed.fa"
    raw_fa.write_text(
        f">u1\n{chr1_seq[:80]}\n{chr1_seq[80:160]}\n{chr1_seq[160:]}\n",
        encoding="utf-8",
    )
    with IndexedFasta(raw_fa) as fa_raw:
        assert fa_raw.contig_lengths == {"u1": len(chr1_seq)}
        assert fa_raw.fetch("u1", 70, 90, "+") == chr1_seq[70:90]
        with pytest.raises(KeyError):
            fa_raw.fetch("missing", 0, 1, "+")
        with pytest.raises(ValueError, match="Invalid strand"):
            fa_raw.fetch("u1", 0, 1, "*")
        with pytest.raises(ValueError, match="out of bounds"):
            fa_raw.fetch("u1", 0, len(chr1_seq) + 1, "+")
    with pytest.raises(ValueError, match="closed"):
        fa_raw.fetch("u1", 0, 1, "+")

    bad_raw_fa = tmp_path / "nonuniform.fa"
    bad_raw_fa.write_text(f">u1\n{chr1_seq[:50]}\n{chr1_seq[50:]}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Non-uniform"):
        IndexedFasta(bad_raw_fa)

    # Uncompressed .fa subsetting with empty contig
    plain_src = tmp_path / "plain.fa"
    plain_src.write_text(">p1\nACgt\n>p_empty\n>p2\nTT\n", encoding="utf-8")
    plain_lengths = write_fasta_subset_with_fai(plain_src, {"p1", "p_empty"}, tmp_path / "p_sub.fa")
    assert plain_lengths == {"p1": 4, "p_empty": 0}

    # Symlink rejection
    link_fa = tmp_path / "link.fa"
    os.symlink(dst_fa, link_fa)
    with pytest.raises(SymlinkViolationError):
        write_fasta_subset_with_fai(link_fa, {"chr1"}, tmp_path / "out.fa")
    with pytest.raises(SymlinkViolationError):
        IndexedFasta(link_fa)


def test_bigwig_sign_handling_and_lazy_backend_selection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify figwig preference, pyBigWig fallback, clear ImportError, and sign_mode behavior."""
    from weave.tasks.seq2initiation.bigwig import read_bigwig_intervals

    bw_path = tmp_path / "track.bw"
    bw_path.write_bytes(b"mock-bw")
    fw_path = tmp_path / "track.fw"
    fw_path.write_bytes(b"mock-fw")
    intervals = [("chr1", 0, 4), ("chr2", 10, 13)]

    data_by_key: dict[tuple[str, int, int], np.ndarray] = {
        ("chr1", 0, 4): np.array([0.0, 1.5, 2.5, 0.0], dtype=np.float32),
        ("chr2", 10, 13): np.array([3.0, 0.0, 4.0], dtype=np.float32),
    }
    calls: list[str] = []

    class FakeFigWigReader:
        def __init__(self, path: str) -> None:
            calls.append(f"figwig:{Path(path).name}")

        def read(
            self, chroms: Any, starts: Any, *, width: int
        ) -> np.ndarray:
            rows = [
                data_by_key[(str(c), int(s), int(s) + int(width))]
                for c, s in zip(chroms, starts, strict=True)
            ]
            return np.stack(rows, axis=0)

    class FakePyBigWigHandle:
        def values(
            self, chrom: str, start: int, end: int, *, numpy: bool = True
        ) -> np.ndarray:
            assert numpy is True
            return data_by_key[(chrom, start, end)]

        def close(self) -> None:
            calls.append("pyBigWig:close")

    def fake_pybw_open(path: str) -> FakePyBigWigHandle:
        calls.append(f"pyBigWig:{Path(path).name}")
        return FakePyBigWigHandle()

    fake_figwig = SimpleNamespace(
        BigWigReader=FakeFigWigReader,
        FigWigReader=FakeFigWigReader,
    )
    fake_pybw = SimpleNamespace(open=fake_pybw_open)

    # (a) Both present -> figwig preferred
    monkeypatch.setitem(sys.modules, "figwig", fake_figwig)
    monkeypatch.setitem(sys.modules, "pyBigWig", fake_pybw)
    arr, abs_applied = read_bigwig_intervals(bw_path, intervals, sign_mode="nonnegative")
    assert arr.dtype == np.float32
    np.testing.assert_allclose(arr, np.array([0.0, 1.5, 2.5, 0.0, 3.0, 0.0, 4.0], dtype=np.float32))
    assert abs_applied is False
    assert all(c.startswith("figwig:") for c in calls)

    # .fw file uses FigWigReader (opened once)
    calls.clear()
    arr_fw, _ = read_bigwig_intervals(fw_path, intervals, sign_mode="nonnegative")
    np.testing.assert_allclose(arr_fw, arr)
    assert calls == ["figwig:track.fw"]

    # figwig.read_bigwig fallback when BigWigReader is absent
    def fake_read_bigwig(
        paths: list[str], chroms: list[str], starts: list[int], *, width: int
    ) -> np.ndarray:
        assert paths == [str(bw_path)]
        rows = [data_by_key[(c, s, s + width)] for c, s in zip(chroms, starts, strict=True)]
        return np.stack(rows, axis=0)[:, None, :]

    monkeypatch.setitem(sys.modules, "figwig", SimpleNamespace(read_bigwig=fake_read_bigwig))
    arr_fn, _ = read_bigwig_intervals(bw_path, intervals, sign_mode="nonnegative")
    np.testing.assert_allclose(arr_fn, arr)

    # .fw without figwig fails closed with ImportError even if pyBigWig exists
    monkeypatch.setitem(sys.modules, "figwig", None)
    with pytest.raises(ImportError, match="pixi add --pypi figwig"):
        read_bigwig_intervals(fw_path, intervals)

    # (b) figwig absent -> pyBigWig fallback (and NaN -> 0.0)
    calls.clear()
    data_by_key[("chr1", 0, 4)] = np.array([0.0, np.nan, 2.5, 0.0], dtype=np.float32)
    monkeypatch.setitem(sys.modules, "figwig", None)
    arr_fb, abs_fb = read_bigwig_intervals(bw_path, intervals, sign_mode="auto")
    expected_fb = np.array([0.0, 0.0, 2.5, 0.0, 3.0, 0.0, 4.0], dtype=np.float32)
    np.testing.assert_allclose(arr_fb, expected_fb)
    assert abs_fb is False
    assert calls == ["pyBigWig:track.bw", "pyBigWig:close"]

    # (c) Neither present -> clear ImportError recommending figwig
    monkeypatch.setitem(sys.modules, "figwig", None)
    monkeypatch.setitem(sys.modules, "pyBigWig", None)
    with pytest.raises(ImportError, match="pixi add --pypi figwig"):
        read_bigwig_intervals(bw_path, intervals)

    # (d) sign_mode handling: all-negative auto -> abs_applied=True; mixed-sign -> ValueError
    monkeypatch.setitem(sys.modules, "figwig", fake_figwig)
    data_by_key[("chr1", 0, 4)] = np.array([0.0, -1.5, -2.5, 0.0], dtype=np.float32)
    data_by_key[("chr2", 10, 13)] = np.array([-3.0, 0.0, -4.0], dtype=np.float32)

    neg_auto, abs_neg = read_bigwig_intervals(bw_path, intervals, sign_mode="auto")
    np.testing.assert_allclose(
        neg_auto, np.array([0.0, 1.5, 2.5, 0.0, 3.0, 0.0, 4.0], dtype=np.float32)
    )
    assert abs_neg is True

    neg_negate, abs_negate = read_bigwig_intervals(bw_path, intervals, sign_mode="negate")
    np.testing.assert_allclose(neg_negate, neg_auto)
    assert abs_negate is True

    with pytest.raises(ValueError, match="negative"):
        read_bigwig_intervals(bw_path, intervals, sign_mode="nonnegative")

    # Mixed sign fails closed under auto and negate
    data_by_key[("chr2", 10, 13)] = np.array([-3.0, 0.0, 4.0], dtype=np.float32)
    with pytest.raises(ValueError, match=r"[Mm]ixed"):
        read_bigwig_intervals(bw_path, intervals, sign_mode="auto")
    with pytest.raises(ValueError, match="positive"):
        read_bigwig_intervals(bw_path, intervals, sign_mode="negate")

    # Inf fails closed, empty intervals returns empty float32 array
    data_by_key[("chr2", 10, 13)] = np.array([1.0, np.inf, 2.0], dtype=np.float32)
    with pytest.raises(ValueError, match="Non-finite"):
        read_bigwig_intervals(bw_path, intervals, sign_mode="auto")
    empty_arr, empty_abs = read_bigwig_intervals(bw_path, [], sign_mode="nonnegative")
    assert empty_arr.shape == (0,)
    assert empty_arr.dtype == np.float32
    assert empty_abs is False
