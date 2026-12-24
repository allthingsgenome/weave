"""Fail-closed split-leakage, streaming MinHash homology audit, and host split cleaner."""

from __future__ import annotations

import gzip
import io
import os
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from weave.paths import SymlinkViolationError, atomic_write_text
from weave.tasks._minhash import (
    _batch_minhash_signatures as _batch_minhash_signatures,
)
from weave.tasks._minhash import (
    _encode_kmer_codes as _encode_kmer_codes,
)
from weave.tasks._minhash import (
    _exact_jaccard as _exact_jaccard,
)
from weave.tasks._minhash import (
    _find_minhash_homologs as _find_minhash_homologs,
)
from weave.tasks._minhash import (
    _minhash_signature as _minhash_signature,
)
from weave.tasks._minhash import (
    canonical_kmers as canonical_kmers,
)
from weave.tasks._minhash import (
    forward_kmers as forward_kmers,
)
from weave.tasks._minhash import (
    strip_n_bases as strip_n_bases,
)
from weave.tasks.base import PreparedSplitFiles, SplitAuditReport, SplitCleanReport
from weave.tasks.seq2function.data import (
    Seq2FunctionConfig,
    load_table,
    reverse_complement,
    sha256_file,
)
from weave.tasks.stats import is_valid_group_value


def _choose_kmer_size(
    train_clean: Sequence[str],
    val_clean: Sequence[str],
    raw_train_lens: Sequence[int],
    raw_val_lens: Sequence[int],
    explicit_k: int | None,
) -> int:
    if explicit_k is not None:
        return explicit_k
    total = len(train_clean) + len(val_clean)
    if total == 0:
        return 11
    lens = np.empty(total, dtype=np.int64)
    pos = 0
    for seq in train_clean:
        lens[pos] = len(seq)
        pos += 1
    for seq in val_clean:
        lens[pos] = len(seq)
        pos += 1
    non_zero = lens[lens > 0]
    if non_zero.size > 0:
        median_len = float(np.median(non_zero))
    else:
        raw_all = np.asarray([*raw_train_lens, *raw_val_lens], dtype=np.int64)
        median_len = float(np.median(raw_all)) if raw_all.size > 0 else 0.0
    return 11 if median_len <= 500.0 else 15


def _valid_column_values(df: pd.DataFrame, col: str | None) -> set[str]:
    if col is None or col not in df.columns:
        return set()
    valid: set[str] = set()
    for raw in df[col].tolist():
        norm = is_valid_group_value(raw)
        if norm is not None:
            valid.add(norm)
    return valid


def audit_seq2function_splits(
    prepared: PreparedSplitFiles,
    *,
    task_config: Mapping[str, Any] | None = None,
    homology_threshold: float = 0.5,
) -> SplitAuditReport:
    """Audit `train` vs `val` for exact, RC, group, chromosome, and MinHash homology leakage."""
    if not (0.0 < homology_threshold <= 1.0):
        raise ValueError(
            f"homology_threshold must be in (0, 1], got {homology_threshold}"
        )

    merged_cfg: dict[str, Any] = {}
    if isinstance(prepared.metadata.get("column_mapping"), Mapping):
        merged_cfg.update(prepared.metadata["column_mapping"])
    if task_config:
        merged_cfg.update(dict(task_config))
    config = Seq2FunctionConfig.from_mapping(merged_cfg)

    train_df = pd.read_parquet(prepared.train_path)
    val_df = pd.read_parquet(prepared.val_labels_path)

    seq_col = config.seq_col
    train_seqs = [str(s).strip().upper() for s in train_df[seq_col].tolist()]
    val_seqs = [str(s).strip().upper() for s in val_df[seq_col].tolist()]
    train_ids = [str(r) for r in train_df["row_id"].tolist()]
    val_ids = [str(r) for r in val_df["row_id"].tolist()]

    errors: list[str] = []
    warnings: list[str] = []
    checks: dict[str, Any] = {}

    # 1. Exact sequence overlap
    train_exact_set = set(train_seqs)
    exact_overlap_ids = [
        vid for vid, seq in zip(val_ids, val_seqs, strict=True) if seq in train_exact_set
    ]
    checks["exact_sequence_overlap"] = {
        "count": len(exact_overlap_ids),
        "sample_val_row_ids": exact_overlap_ids[:10],
    }
    if exact_overlap_ids:
        errors.append(
            f"exact_sequence_overlap: {len(exact_overlap_ids)} "
            "validation sequences match train exactly"
        )

    # 2. Canonical reverse-complement overlap
    train_canon_set = {min(s, reverse_complement(s)) for s in train_seqs}
    rc_only_overlap_ids: list[str] = []
    rc_total_overlap_ids: list[str] = []
    for vid, seq in zip(val_ids, val_seqs, strict=True):
        canon = min(seq, reverse_complement(seq))
        if canon in train_canon_set:
            rc_total_overlap_ids.append(vid)
            if seq not in train_exact_set:
                rc_only_overlap_ids.append(vid)
    checks["rc_sequence_overlap"] = {
        "count": len(rc_total_overlap_ids),
        "rc_only_count": len(rc_only_overlap_ids),
        "strand_aware": config.strand_aware,
        "sample_val_row_ids": rc_total_overlap_ids[:10],
    }
    if rc_only_overlap_ids:
        msg = (
            f"rc_sequence_overlap: {len(rc_only_overlap_ids)} "
            "validation sequences match train reverse-complement"
        )
        if config.strand_aware:
            warnings.append(f"{msg} (informational, strand_aware=True)")
        else:
            errors.append(msg)

    # 3. Group overlap (with missing/NaN/empty cluster ID hygiene!)
    train_groups = _valid_column_values(train_df, config.group_col)
    val_groups = _valid_column_values(val_df, config.group_col)
    group_overlap = sorted(train_groups & val_groups)
    checks["group_overlap"] = {
        "column": config.group_col,
        "n_train_groups": len(train_groups),
        "n_val_groups": len(val_groups),
        "count": len(group_overlap),
        "sample_groups": group_overlap[:10],
    }
    if group_overlap:
        errors.append(
            f"group_overlap: {len(group_overlap)} shared {config.group_col!r} "
            "IDs between train and val"
        )

    # 4. Chromosome overlap
    train_chroms = _valid_column_values(train_df, config.chrom_col)
    val_chroms = _valid_column_values(val_df, config.chrom_col)
    chrom_overlap = sorted(train_chroms & val_chroms)
    checks["chrom_overlap"] = {
        "column": config.chrom_col,
        "count": len(chrom_overlap),
        "overlapping_chroms": chrom_overlap,
    }
    if chrom_overlap:
        errors.append(
            f"chrom_overlap: shared {config.chrom_col!r} values {chrom_overlap} "
            "between train and val"
        )

    # 5. Streaming vectorized MinHash k-mer homology past N-masked regions
    train_clean = [strip_n_bases(s) for s in train_seqs]
    val_clean = [strip_n_bases(s) for s in val_seqs]
    k = _choose_kmer_size(
        train_clean,
        val_clean,
        [len(s) for s in train_seqs],
        [len(s) for s in val_seqs],
        config.homology_k,
    )
    minhash_res = _find_minhash_homologs(
        train_ids,
        train_seqs,
        val_ids,
        val_seqs,
        k=k,
        threshold=homology_threshold,
        num_perm=config.minhash_num_perm,
        strand_aware=config.strand_aware,
        train_clean_precomputed=train_clean,
        val_clean_precomputed=val_clean,
    )
    checks["minhash_homology"] = minhash_res
    if minhash_res["n_flagged_pairs"] > 0:
        errors.append(
            f"minhash_homology: {minhash_res['n_flagged_pairs']} train/val pairs exceed "
            f"k={k} Jaccard >= {homology_threshold} (max={minhash_res['max_jaccard']})"
        )

    if any(len(s) < k for s in train_clean) or any(len(s) < k for s in val_clean):
        warnings.append(
            f"Some sequences have fewer than k={k} non-N bases "
            "and were excluded from k-mer homology."
        )

    return SplitAuditReport(
        ok=len(errors) == 0,
        errors=errors,
        warnings=warnings,
        checks=checks,
        homology_threshold=homology_threshold,
        kmer_size=k,
    )


def _write_table_atomic(df: pd.DataFrame, dest: Path) -> Path:
    """Write a DataFrame atomically to Parquet, CSV/CSV.GZ, or TSV/TSV.GZ (forbidding symlinks)."""
    if os.path.islink(dest):
        raise SymlinkViolationError(f"Symlink disallowed at output path: {dest}")
    resolved = dest.expanduser().resolve()
    resolved.parent.mkdir(parents=True, exist_ok=True)
    suffixes = [s.lower() for s in resolved.suffixes]
    if not suffixes:
        raise ValueError(f"Cannot infer output table format without extension: {resolved}")

    last = suffixes[-1]
    prev = suffixes[-2] if len(suffixes) >= 2 else ""
    tmp = resolved.with_name(f".{resolved.name}.{os.getpid()}.tmp")
    try:
        if last in {".parquet", ".pq"}:
            df.to_parquet(tmp, index=False)
        elif last in {".tsv", ".txt"}:
            df.to_csv(tmp, sep="\t", index=False)
        elif last == ".csv":
            df.to_csv(tmp, sep=",", index=False)
        elif last == ".gz" and prev in {".tsv", ".txt", ".csv"}:
            sep = "," if prev == ".csv" else "\t"
            with (
                tmp.open("wb") as raw_fh,
                gzip.GzipFile(
                    filename="", mode="wb", compresslevel=1, fileobj=raw_fh, mtime=0
                ) as gz_fh,
                io.TextIOWrapper(gz_fh, encoding="utf-8", newline="") as txt_fh,
            ):
                df.to_csv(txt_fh, sep=sep, index=False)
        else:
            raise ValueError(f"Unsupported output table format {''.join(suffixes)!r}: {resolved}")
        os.replace(tmp, resolved)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    return resolved


def clean_seq2function_splits(
    train_path: Path,
    val_path: Path,
    output_path: Path,
    *,
    task_config: Mapping[str, Any] | None = None,
    homology_threshold: float = 0.5,
    manifest_path: Path | None = None,
) -> SplitCleanReport:
    """Drop train rows that leak against frozen `val` (exact, RC, group, chrom, MinHash)."""
    if not (0.0 < homology_threshold <= 1.0):
        raise ValueError(
            f"homology_threshold must be in (0, 1], got {homology_threshold}"
        )
    if os.path.islink(train_path) or os.path.islink(val_path) or os.path.islink(output_path):
        raise SymlinkViolationError("Symlinks disallowed in clean_seq2function_splits paths")
    if manifest_path is not None and os.path.islink(manifest_path):
        raise SymlinkViolationError(f"Symlink disallowed at manifest_path: {manifest_path}")

    t0 = time.perf_counter()
    config = Seq2FunctionConfig.from_mapping(task_config)
    train_df = load_table(train_path)
    val_df = load_table(val_path)

    seq_col = config.seq_col
    if seq_col not in train_df.columns:
        raise ValueError(f"Missing sequence column {seq_col!r} in train table {train_path}")
    if seq_col not in val_df.columns:
        raise ValueError(f"Missing sequence column {seq_col!r} in val table {val_path}")

    n_train = len(train_df)
    n_val = len(val_df)
    train_seqs = [str(s).strip().upper() for s in train_df[seq_col].tolist()]
    val_seqs = [str(s).strip().upper() for s in val_df[seq_col].tolist()]

    val_exact_set = set(val_seqs)
    val_canon_set = (
        set()
        if config.strand_aware
        else {min(s, reverse_complement(s)) for s in val_seqs}
    )
    val_groups = _valid_column_values(val_df, config.group_col)
    val_chroms = _valid_column_values(val_df, config.chrom_col)

    train_group_vals = (
        train_df[config.group_col].tolist()
        if (config.group_col is not None and config.group_col in train_df.columns)
        else None
    )
    train_chrom_vals = (
        train_df[config.chrom_col].tolist()
        if (config.chrom_col is not None and config.chrom_col in train_df.columns)
        else None
    )

    keep_mask = np.ones(n_train, dtype=bool)
    dropped_exact = 0
    dropped_rc = 0
    dropped_group = 0
    dropped_chrom = 0

    for idx, seq in enumerate(train_seqs):
        if seq in val_exact_set:
            keep_mask[idx] = False
            dropped_exact += 1
            continue
        if not config.strand_aware and min(seq, reverse_complement(seq)) in val_canon_set:
            keep_mask[idx] = False
            dropped_rc += 1
            continue
        if train_group_vals is not None and val_groups:
            gid = is_valid_group_value(train_group_vals[idx])
            if gid is not None and gid in val_groups:
                keep_mask[idx] = False
                dropped_group += 1
                continue
        if train_chrom_vals is not None and val_chroms:
            cid = is_valid_group_value(train_chrom_vals[idx])
            if cid is not None and cid in val_chroms:
                keep_mask[idx] = False
                dropped_chrom += 1
                continue

    surviving_indices = np.flatnonzero(keep_mask).tolist()
    surviving_seqs = [train_seqs[i] for i in surviving_indices]
    surviving_clean = [strip_n_bases(s) for s in surviving_seqs]
    val_clean = [strip_n_bases(s) for s in val_seqs]

    k = _choose_kmer_size(
        surviving_clean,
        val_clean,
        [len(s) for s in surviving_seqs],
        [len(s) for s in val_seqs],
        config.homology_k,
    )

    dropped_homology = 0
    if surviving_indices and n_val > 0:
        mh = _find_minhash_homologs(
            [str(i) for i in surviving_indices],
            surviving_seqs,
            [str(i) for i in range(n_val)],
            val_seqs,
            k=k,
            threshold=homology_threshold,
            num_perm=config.minhash_num_perm,
            strand_aware=config.strand_aware,
            train_clean_precomputed=surviving_clean,
            val_clean_precomputed=val_clean,
            collect_flagged_train_indices=True,
        )
        flagged_local: set[int] = mh["flagged_train_indices"]
        for local_pos in flagged_local:
            orig_idx = surviving_indices[local_pos]
            if keep_mask[orig_idx]:
                keep_mask[orig_idx] = False
                dropped_homology += 1

    cleaned_df = train_df.loc[keep_mask].reset_index(drop=True)
    written_path = _write_table_atomic(cleaned_df, output_path)
    out_sha = sha256_file(written_path)

    report = SplitCleanReport(
        n_train_before=n_train,
        n_train_after=len(cleaned_df),
        n_val=n_val,
        dropped_total=n_train - len(cleaned_df),
        dropped_exact=dropped_exact,
        dropped_rc=dropped_rc,
        dropped_group=dropped_group,
        dropped_chrom=dropped_chrom,
        dropped_homology=dropped_homology,
        kmer_size=k,
        homology_threshold=homology_threshold,
        strand_aware=config.strand_aware,
        elapsed_s=round(max(0.0, time.perf_counter() - t0), 3),
        output_path=str(written_path),
        output_sha256=out_sha,
    )
    if manifest_path is not None:
        atomic_write_text(
            manifest_path.expanduser().resolve(),
            report.model_dump_json(indent=2) + "\n",
        )
    return report


__all__ = [
    "audit_seq2function_splits",
    "canonical_kmers",
    "clean_seq2function_splits",
    "forward_kmers",
    "strip_n_bases",
]
