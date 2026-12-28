"""Fail-closed split-leakage, interval, strand, GC, and uppercase-MinHash haplotig audit."""

from __future__ import annotations

import errno
import hashlib
import os
import stat
from bisect import bisect_right
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np
import yaml

from weave.paths import PathContainmentError, SymlinkViolationError, assert_no_symlinks
from weave.tasks._minhash import (
    _encode_kmer_codes,
    _find_minhash_homologs,
    canonical_kmers,
    find_tiled_containment_homologs,
    strip_n_bases,
    strip_non_acgt_uppercase_only,
)
from weave.tasks.base import PreparedSplitFiles, SplitAuditReport, sanitize_json_numbers
from weave.tasks.seq2initiation.config import Seq2InitiationConfig
from weave.tasks.seq2initiation.data import read_template_bed
from weave.tasks.seq2initiation.fasta import IndexedFasta, reverse_complement_preserve_case
from weave.tasks.stats import is_valid_group_value

_GC_WARNING_THRESHOLD = 0.05
_MIN_UNMASKED_TILE_BP = 2_000
_MINHASH_NUM_PERM = 128
_LOWERCASE_RNA_BASES = ("a", "c", "g", "t", "u")


def _open_regular_nofollow(path: Path) -> BinaryIO:
    """Open `path` read-only with `O_NOFOLLOW`, rejecting symlinks and non-regular files."""
    assert_no_symlinks(path)
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise SymlinkViolationError(f"Symlink disallowed on open: {path}") from exc
        raise
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise PathContainmentError(f"Non-regular file disallowed: {path}")
        return os.fdopen(fd, "rb")
    except Exception:
        os.close(fd)
        raise


def _load_npz_nofollow(path: Path) -> dict[str, np.ndarray]:
    with _open_regular_nofollow(path) as handle, np.load(handle, allow_pickle=False) as zf:
        return {k: np.asarray(zf[k]) for k in zf.files}


def _decode_str_array(raw: np.ndarray) -> list[str]:
    out: list[str] = []
    for item in np.asarray(raw).tolist():
        if isinstance(item, (bytes, np.bytes_)):
            out.append(bytes(item).decode("utf-8"))
        elif item is None:
            out.append("")
        else:
            out.append(str(item))
    return out


def _gc_counts(seq: str) -> tuple[int, int]:
    """Return `(gc_count, atgc_count)` case-insensitively over ACGT(U) bases."""
    if not seq:
        return 0, 0
    if seq.isascii():
        arr = np.frombuffer(seq.encode("ascii"), dtype=np.uint8)
        gc = int(
            np.count_nonzero(
                (arr == ord("G")) | (arr == ord("g")) | (arr == ord("C")) | (arr == ord("c"))
            )
        )
        at = int(
            np.count_nonzero(
                (arr == ord("A"))
                | (arr == ord("a"))
                | (arr == ord("T"))
                | (arr == ord("t"))
                | (arr == ord("U"))
                | (arr == ord("u"))
            )
        )
        return gc, gc + at
    gc = 0
    atgc = 0
    for ch in seq.upper():
        if ch in ("G", "C"):
            gc += 1
            atgc += 1
        elif ch in ("A", "T", "U"):
            atgc += 1
    return gc, atgc


def _compute_gc_balance_checks(
    train_gc_by_species: Mapping[str, tuple[int, int]],
    val_gc_by_species: Mapping[str, tuple[int, int]],
    warnings: list[str],
) -> dict[str, Any]:
    per_species: dict[str, dict[str, Any]] = {}
    flagged_species: list[str] = []

    for sp in sorted(set(train_gc_by_species) & set(val_gc_by_species)):
        tr_gc, tr_atgc = train_gc_by_species[sp]
        va_gc, va_atgc = val_gc_by_species[sp]
        if tr_atgc <= 0 or va_atgc <= 0:
            per_species[sp] = {
                "gc_train": None,
                "gc_val": None,
                "abs_diff": None,
                "warn": False,
            }
            continue
        gc_tr = tr_gc / tr_atgc
        gc_va = va_gc / va_atgc
        diff = abs(gc_tr - gc_va)
        is_warn = diff > _GC_WARNING_THRESHOLD
        per_species[sp] = {
            "gc_train": round(gc_tr, 6),
            "gc_val": round(gc_va, 6),
            "abs_diff": round(diff, 6),
            "warn": is_warn,
        }
        if is_warn:
            flagged_species.append(sp)
            warnings.append(
                f"gc_balance ({sp}): |gc_train ({gc_tr:.4f}) - gc_val ({gc_va:.4f})| "
                f"= {diff:.4f} > {_GC_WARNING_THRESHOLD:.2f}"
            )

    return {
        "threshold": _GC_WARNING_THRESHOLD,
        "flagged_species": flagged_species,
        "per_species": per_species,
    }


def _find_overlapping_intervals(
    train_spans: Sequence[tuple[int, int]],
    val_spans: Sequence[tuple[int, int, str]],
) -> list[dict[str, Any]]:
    """Return sample of val intervals overlapping any half-open train `[start, end)` span."""
    valid_train = sorted((int(s), int(e)) for s, e in train_spans if int(e) > int(s))
    if not valid_train:
        return []

    merged_starts: list[int] = []
    merged_ends: list[int] = []
    for s, e in valid_train:
        if not merged_starts or s > merged_ends[-1]:
            merged_starts.append(s)
            merged_ends.append(e)
        elif e > merged_ends[-1]:
            merged_ends[-1] = e

    overlaps: list[dict[str, Any]] = []
    for vs, ve, vid in val_spans:
        if ve <= vs:
            continue
        idx = bisect_right(merged_ends, vs)
        if idx < len(merged_starts) and merged_starts[idx] < ve:
            overlaps.append({"val_row_id": vid, "start": int(vs), "end": int(ve)})
    return overlaps


def _has_lowercase_acgt(contigs: Mapping[str, str]) -> bool:
    for seq in contigs.values():
        for base in _LOWERCASE_RNA_BASES:
            if base in seq:
                return True
    return False


def _choose_windowed_kmer_size(train_seqs: Sequence[str], val_seqs: Sequence[str]) -> int:
    lens = [len(s) for s in train_seqs] + [len(s) for s in val_seqs]
    if not lens:
        return 11
    median_len = float(np.median(np.asarray(lens, dtype=np.int64)))
    return 11 if median_len <= 500.0 else 15


def _extract_windowed_species(raw: Mapping[str, np.ndarray], n_rows: int) -> list[str]:
    if "species" not in raw:
        return ["default"] * n_rows
    decoded = _decode_str_array(raw["species"])
    out: list[str] = []
    for item in decoded:
        norm = is_valid_group_value(item)
        out.append(norm if norm is not None else "default")
    return out


def _extract_windowed_contigs(
    raw: Mapping[str, np.ndarray],
    species_list: Sequence[str],
) -> list[tuple[str, str] | None]:
    contig_key = "contigs" if "contigs" in raw else ("chroms" if "chroms" in raw else None)
    if contig_key is None:
        return [None] * len(species_list)
    decoded = _decode_str_array(raw[contig_key])
    out: list[tuple[str, str] | None] = []
    for sp, item in zip(species_list, decoded, strict=True):
        norm = is_valid_group_value(item)
        out.append((sp, norm) if norm is not None else None)
    return out


def _audit_windowed(
    prepared: PreparedSplitFiles,
    *,
    config: Seq2InitiationConfig,
    homology_threshold: float,
) -> SplitAuditReport:
    train_raw = _load_npz_nofollow(prepared.train_path)
    val_raw = _load_npz_nofollow(prepared.val_labels_path)

    train_seqs = [s.strip() for s in _decode_str_array(train_raw["sequences"])]
    val_seqs = [s.strip() for s in _decode_str_array(val_raw["sequences"])]
    train_ids = (
        [s.strip() for s in _decode_str_array(train_raw["row_id"])]
        if "row_id" in train_raw
        else [f"train_{i}" for i in range(len(train_seqs))]
    )
    val_ids = (
        [s.strip() for s in _decode_str_array(val_raw["row_id"])]
        if "row_id" in val_raw
        else [f"val_{i}" for i in range(len(val_seqs))]
    )

    train_species = _extract_windowed_species(train_raw, len(train_seqs))
    val_species = _extract_windowed_species(val_raw, len(val_seqs))
    train_contig_keys = _extract_windowed_contigs(train_raw, train_species)
    val_contig_keys = _extract_windowed_contigs(val_raw, val_species)

    errors: list[str] = []
    warnings: list[str] = []
    checks: dict[str, Any] = {"geometry": "windowed"}

    # 1. Contig disjointness (+ interval overlap check when allow_same_contig_windows=True)
    train_contig_set = {ck for ck in train_contig_keys if ck is not None}
    val_contig_set = {ck for ck in val_contig_keys if ck is not None}
    shared_contigs = sorted(train_contig_set & val_contig_set)

    interval_overlaps: list[dict[str, Any]] = []
    interval_check_missing_coords = False
    if shared_contigs:
        if not config.allow_same_contig_windows:
            errors.append(
                f"contig_disjointness: {len(shared_contigs)} shared (species, contig) entries "
                f"between train and val: {shared_contigs[:10]}"
            )
        else:
            has_coords = (
                "starts" in train_raw
                and "ends" in train_raw
                and "starts" in val_raw
                and "ends" in val_raw
            )
            if not has_coords:
                interval_check_missing_coords = True
                errors.append(
                    "interval_overlap: allow_same_contig_windows=True requires 'starts' and "
                    "'ends' coordinates to verify zero overlapping intervals"
                )
            else:
                tr_starts = np.asarray(train_raw["starts"], dtype=np.int64).tolist()
                tr_ends = np.asarray(train_raw["ends"], dtype=np.int64).tolist()
                va_starts = np.asarray(val_raw["starts"], dtype=np.int64).tolist()
                va_ends = np.asarray(val_raw["ends"], dtype=np.int64).tolist()

                shared_set = set(shared_contigs)
                tr_by_ck: dict[tuple[str, str], list[tuple[int, int]]] = defaultdict(list)
                va_by_ck: dict[tuple[str, str], list[tuple[int, int, str]]] = defaultdict(list)
                for ck, s, e in zip(train_contig_keys, tr_starts, tr_ends, strict=True):
                    if ck is not None and ck in shared_set:
                        tr_by_ck[ck].append((int(s), int(e)))
                for ck, s, e, vid in zip(
                    val_contig_keys, va_starts, va_ends, val_ids, strict=True
                ):
                    if ck is not None and ck in shared_set:
                        va_by_ck[ck].append((int(s), int(e), vid))

                for ck in shared_contigs:
                    hits = _find_overlapping_intervals(tr_by_ck[ck], va_by_ck[ck])
                    for hit in hits:
                        interval_overlaps.append(
                            {"species": ck[0], "contig": ck[1], **hit}
                        )
                if interval_overlaps:
                    errors.append(
                        f"interval_overlap: {len(interval_overlaps)} validation windows overlap "
                        "training intervals on shared contigs"
                    )

    checks["contig_disjointness"] = {
        "allow_same_contig_windows": config.allow_same_contig_windows,
        "n_train_contigs": len(train_contig_set),
        "n_val_contigs": len(val_contig_set),
        "shared_count": len(shared_contigs),
        "sample_shared": [{"species": sp, "contig": c} for sp, c in shared_contigs[:10]],
        "interval_overlap_count": len(interval_overlaps),
        "missing_interval_coords": interval_check_missing_coords,
        "sample_interval_overlaps": interval_overlaps[:10],
    }

    # 2. Strand-split contig check (when strand metadata is present)
    strand_splits: list[dict[str, Any]] = []
    if "strands" in train_raw and "strands" in val_raw:
        tr_strands = _decode_str_array(train_raw["strands"])
        va_strands = _decode_str_array(val_raw["strands"])
        tr_st_by_ck: dict[tuple[str, str], set[str]] = defaultdict(set)
        va_st_by_ck: dict[tuple[str, str], set[str]] = defaultdict(set)
        for ck, st in zip(train_contig_keys, tr_strands, strict=True):
            if ck is not None and st in ("+", "-"):
                tr_st_by_ck[ck].add(st)
        for ck, st in zip(val_contig_keys, va_strands, strict=True):
            if ck is not None and st in ("+", "-"):
                va_st_by_ck[ck].add(st)
        for ck in sorted(set(tr_st_by_ck) & set(va_st_by_ck)):
            ts = tr_st_by_ck[ck]
            vs = va_st_by_ck[ck]
            if ("+" in ts and "-" in vs) or ("-" in ts and "+" in vs):
                strand_splits.append(
                    {
                        "species": ck[0],
                        "contig": ck[1],
                        "train_strands": sorted(ts),
                        "val_strands": sorted(vs),
                    }
                )
        if strand_splits:
            errors.append(
                f"strand_split_contigs: {len(strand_splits)} (species, contig) entries "
                "split '+' and '-' strands between train and val"
            )
    checks["strand_split_contigs"] = {
        "count": len(strand_splits),
        "samples": strand_splits[:10],
    }

    # 3. Exact & canonical-RC sequence overlap (case-insensitive DNA sequence identity)
    train_upper = [s.upper() for s in train_seqs]
    val_upper = [s.upper() for s in val_seqs]
    train_exact_set = set(train_upper)
    train_canon_set = {min(s, reverse_complement_preserve_case(s)) for s in train_upper}

    exact_overlap_ids = [
        vid for vid, seq in zip(val_ids, val_upper, strict=True) if seq in train_exact_set
    ]
    rc_only_overlap_ids: list[str] = []
    rc_total_overlap_ids: list[str] = []
    for vid, seq in zip(val_ids, val_upper, strict=True):
        canon = min(seq, reverse_complement_preserve_case(seq))
        if canon in train_canon_set:
            rc_total_overlap_ids.append(vid)
            if seq not in train_exact_set:
                rc_only_overlap_ids.append(vid)

    checks["exact_sequence_overlap"] = {
        "count": len(exact_overlap_ids),
        "sample_val_row_ids": exact_overlap_ids[:10],
    }
    if exact_overlap_ids:
        errors.append(
            f"exact_sequence_overlap: {len(exact_overlap_ids)} validation windows match train "
            "exactly"
        )

    checks["rc_sequence_overlap"] = {
        "count": len(rc_total_overlap_ids),
        "rc_only_count": len(rc_only_overlap_ids),
        "sample_val_row_ids": rc_total_overlap_ids[:10],
    }
    if rc_only_overlap_ids:
        errors.append(
            f"rc_sequence_overlap: {len(rc_only_overlap_ids)} validation windows match train "
            "reverse-complement"
        )

    # 4. Canonical OPH MinHash homology on uppercase non-repeat bases
    kmer_size: int | None
    if config.haplotig_audit_mode == "off":
        kmer_size = None
        checks["minhash_homology"] = {"mode": "off", "skipped": True}
        checks["repeat_masked_overlap"] = {"mode": "off", "skipped": True}
    else:
        kmer_size = _choose_windowed_kmer_size(train_seqs, val_seqs)
        train_upper_clean = [strip_non_acgt_uppercase_only(s) for s in train_seqs]
        val_upper_clean = [strip_non_acgt_uppercase_only(s) for s in val_seqs]
        minhash_res = _find_minhash_homologs(
            train_ids,
            train_seqs,
            val_ids,
            val_seqs,
            k=kmer_size,
            threshold=homology_threshold,
            num_perm=_MINHASH_NUM_PERM,
            strand_aware=False,
            train_clean_precomputed=train_upper_clean,
            val_clean_precomputed=val_upper_clean,
        )
        checks["minhash_homology"] = {
            "mode": config.haplotig_audit_mode,
            "uppercase_only": True,
            **minhash_res,
        }
        if minhash_res["n_flagged_pairs"] > 0:
            msg = (
                f"minhash_homology: {minhash_res['n_flagged_pairs']} train/val pairs exceed "
                f"uppercase k={kmer_size} Jaccard >= {homology_threshold} "
                f"(max={minhash_res['max_jaccard']})"
            )
            if config.haplotig_audit_mode == "warn":
                warnings.append(msg)
            else:
                errors.append(msg)

        if any(len(s) < kmer_size for s in train_upper_clean) or any(
            len(s) < kmer_size for s in val_upper_clean
        ):
            warnings.append(
                f"Some sequences have fewer than k={kmer_size} uppercase non-repeat bases "
                "and were excluded from k-mer homology."
            )

        # Informational-only check for shared lowercase repeat overlap
        has_tr_lower = any(any(b in s for b in _LOWERCASE_RNA_BASES) for s in train_seqs)
        has_va_lower = any(any(b in s for b in _LOWERCASE_RNA_BASES) for s in val_seqs)
        if has_tr_lower and has_va_lower:
            all_res = _find_minhash_homologs(
                train_ids,
                train_seqs,
                val_ids,
                val_seqs,
                k=kmer_size,
                threshold=homology_threshold,
                num_perm=_MINHASH_NUM_PERM,
                strand_aware=False,
                train_clean_precomputed=[strip_n_bases(s) for s in train_seqs],
                val_clean_precomputed=[strip_n_bases(s) for s in val_seqs],
            )
            extra_pairs = max(
                0, int(all_res["n_flagged_pairs"]) - int(minhash_res["n_flagged_pairs"])
            )
            checks["repeat_masked_overlap"] = {
                "n_repeat_only_pairs": extra_pairs,
                "max_jaccard_all_bases": all_res["max_jaccard"],
            }
            if extra_pairs > 0:
                warnings.append(
                    f"repeat_masked_overlap: {extra_pairs} train/val window pairs share "
                    "lowercase repeat-masked sequence (informational only; ignored by uppercase "
                    "homology check)"
                )
        else:
            checks["repeat_masked_overlap"] = {
                "n_repeat_only_pairs": 0,
                "max_jaccard_all_bases": minhash_res["max_jaccard"],
            }

    # 5. Per-species GC-balance check (non-fatal warning)
    train_gc: dict[str, tuple[int, int]] = {}
    val_gc: dict[str, tuple[int, int]] = {}
    for sp, seq in zip(train_species, train_seqs, strict=True):
        gc, atgc = _gc_counts(seq)
        prev_gc, prev_atgc = train_gc.get(sp, (0, 0))
        train_gc[sp] = (prev_gc + gc, prev_atgc + atgc)
    for sp, seq in zip(val_species, val_seqs, strict=True):
        gc, atgc = _gc_counts(seq)
        prev_gc, prev_atgc = val_gc.get(sp, (0, 0))
        val_gc[sp] = (prev_gc + gc, prev_atgc + atgc)
    checks["gc_balance"] = _compute_gc_balance_checks(train_gc, val_gc, warnings)

    return SplitAuditReport(
        ok=len(errors) == 0,
        errors=errors,
        warnings=warnings,
        checks=sanitize_json_numbers(checks),
        homology_threshold=homology_threshold,
        kmer_size=kmer_size,
    )


def _load_native_manifest_entries(manifest_path: Path) -> list[tuple[str, Path, Path, bool]]:
    """Load `(species, genome_fasta, template_bed, species_explicit)` entries from `.init.yaml`."""
    with _open_regular_nofollow(manifest_path) as handle:
        doc = yaml.safe_load(handle)
    if not isinstance(doc, Mapping):
        raise ValueError(f"Expected YAML mapping in {manifest_path}, got {type(doc).__name__}")

    root_dir = manifest_path.parent
    raw_entries: list[Mapping[str, Any]]
    if isinstance(doc.get("species"), list):
        raw_entries = [entry for entry in doc["species"] if isinstance(entry, Mapping)]
        if len(raw_entries) != len(doc["species"]) or not raw_entries:
            raise ValueError(f"Invalid 'species' list in multi-species manifest {manifest_path}")
    else:
        raw_entries = [doc]

    out: list[tuple[str, Path, Path, bool]] = []
    for entry in raw_entries:
        raw_sp = entry.get("species")
        if "species_explicit" in entry:
            sp_explicit = bool(entry["species_explicit"])
        else:
            sp_explicit = isinstance(raw_sp, str) and bool(raw_sp.strip())
        sp = str(raw_sp).strip() if isinstance(raw_sp, str) and raw_sp.strip() else "default"
        fa_raw = Path(str(entry["genome_fasta"]))
        bed_raw = Path(str(entry["template_bed"]))
        fa_path = fa_raw if fa_raw.is_absolute() else (root_dir / fa_raw)
        bed_path = bed_raw if bed_raw.is_absolute() else (root_dir / bed_raw)
        assert_no_symlinks(fa_path)
        assert_no_symlinks(bed_path)
        out.append((sp, fa_path, bed_path, sp_explicit))
    return out


def _read_split_contigs_for_species(
    fasta_path: Path,
    contig_names: Sequence[str],
) -> dict[str, str]:
    contigs: dict[str, str] = {}
    with IndexedFasta(fasta_path) as fa:
        clens = fa.contig_lengths
        for cname in contig_names:
            if cname not in clens:
                raise KeyError(
                    f"Contig {cname!r} referenced by template BED missing in {fasta_path}"
                )
            contigs[cname] = fa.fetch(cname, 0, clens[cname], "+")
    return contigs


def _seq_sha256_upper(seq: str) -> str:
    return hashlib.sha256(seq.upper().encode("ascii", errors="replace")).hexdigest()


def _check_exact_and_rc_contig_identity(
    species_label: str,
    train_contigs: Mapping[str, str],
    val_contigs: Mapping[str, str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Check case-insensitive exact and reverse-complement full-contig identity."""
    exact_by_sig: dict[tuple[int, str], list[str]] = defaultdict(list)
    for t_name, t_seq in train_contigs.items():
        if not t_seq:
            continue
        exact_by_sig[(len(t_seq), _seq_sha256_upper(t_seq))].append(t_name)

    exact_hits: list[dict[str, Any]] = []
    rc_hits: list[dict[str, Any]] = []
    for v_name, v_seq in val_contigs.items():
        if not v_seq:
            continue
        v_up = v_seq.upper()
        v_len = len(v_up)
        fwd_sig = (v_len, hashlib.sha256(v_up.encode("ascii", errors="replace")).hexdigest())
        matched_exact = exact_by_sig.get(fwd_sig)
        if matched_exact:
            exact_hits.append(
                {
                    "species": species_label,
                    "val_contig": v_name,
                    "train_contigs": sorted(matched_exact),
                    "length": v_len,
                }
            )
            continue
        rc_up = reverse_complement_preserve_case(v_up)
        rc_sig = (v_len, hashlib.sha256(rc_up.encode("ascii", errors="replace")).hexdigest())
        matched_rc = exact_by_sig.get(rc_sig)
        if matched_rc:
            rc_hits.append(
                {
                    "species": species_label,
                    "val_contig": v_name,
                    "train_contigs": sorted(matched_rc),
                    "length": v_len,
                }
            )
    return exact_hits, rc_hits


def _check_short_or_masked_contigs(
    species_label: str,
    train_contigs: Mapping[str, str],
    val_contigs: Mapping[str, str],
    zero_tile_val_contigs: Sequence[str],
    *,
    kmer_size: int,
    containment_threshold: float,
) -> dict[str, Any]:
    """Check short (< 2 kb) or heavily-masked val contigs skipped by tiled MinHash."""
    if not zero_tile_val_contigs:
        return {
            "n_checked": 0,
            "n_flagged": 0,
            "max_containment": 0.0,
            "flagged_contigs": [],
            "too_short_unmasked_contigs": [],
        }

    too_short: list[str] = []
    query_names: list[str] = []
    query_kmers: list[np.ndarray] = []
    max_q_len = 0

    for v_name in zero_tile_val_contigs:
        v_seq = val_contigs.get(v_name, "")
        v_clean = strip_non_acgt_uppercase_only(v_seq)
        if len(v_clean) < kmer_size:
            too_short.append(v_name)
            continue
        km = canonical_kmers(v_clean, kmer_size)
        if km.size == 0:
            too_short.append(v_name)
            continue
        query_names.append(v_name)
        query_kmers.append(km)
        if len(v_clean) > max_q_len:
            max_q_len = len(v_clean)

    if not query_names:
        return {
            "n_checked": 0,
            "n_flagged": 0,
            "max_containment": 0.0,
            "flagged_contigs": [],
            "too_short_unmasked_contigs": sorted(too_short),
        }

    all_q = np.unique(np.concatenate(query_kmers))
    q_positions = [np.searchsorted(all_q, km) for km in query_kmers]

    # Windowed train scan (50% overlapping chunks bounded <= 2 Mb) avoids false positives on large
    # genomes while guaranteeing any short/heavily-masked haplotig fits within at least one chunk.
    chunk_bp = min(2_000_000, max(200_000, 2 * max_q_len))
    chunk_step = max(1, chunk_bp // 2)

    best_frac = [0.0] * len(query_names)
    matched_trains: list[set[str]] = [set() for _ in query_names]

    for t_name, t_seq in train_contigs.items():
        t_clean = strip_non_acgt_uppercase_only(t_seq)
        n_clean = len(t_clean)
        if n_clean < kmer_size:
            continue
        if n_clean <= chunk_bp:
            spans = [(0, n_clean)]
        else:
            starts = list(range(0, n_clean, chunk_step))
            tail = n_clean - chunk_bp
            if tail > 0 and tail not in starts:
                starts.append(tail)
                starts.sort()
            spans = [(s, min(n_clean, s + chunk_bp)) for s in starts]

        for start, end in spans:
            codes = _encode_kmer_codes(t_clean[start:end], kmer_size, strand_aware=False)
            if codes.size == 0:
                continue
            idx = np.searchsorted(all_q, codes)
            in_bounds = idx < all_q.size
            if not bool(np.any(in_bounds)):
                continue
            idx_b = idx[in_bounds]
            hit_mask_codes = all_q[idx_b] == codes[in_bounds]
            if not bool(np.any(hit_mask_codes)):
                continue
            hit_q = np.zeros(all_q.size, dtype=bool)
            hit_q[idx_b[hit_mask_codes]] = True
            for qi, pos_arr in enumerate(q_positions):
                frac = float(np.mean(hit_q[pos_arr]))
                if frac > best_frac[qi]:
                    best_frac[qi] = frac
                if frac >= containment_threshold:
                    matched_trains[qi].add(t_name)

    flagged: list[dict[str, Any]] = []
    max_cont = 0.0
    for qi, v_name in enumerate(query_names):
        frac = best_frac[qi]
        if frac > max_cont:
            max_cont = frac
        if frac >= containment_threshold:
            flagged.append(
                {
                    "species": species_label,
                    "val_contig": v_name,
                    "train_contigs": sorted(matched_trains[qi]),
                    "n_unmasked_kmers": int(query_kmers[qi].size),
                    "containment": round(frac, 6),
                }
            )
    flagged.sort(key=lambda item: (-item["containment"], item["val_contig"]))
    return {
        "n_checked": len(query_names),
        "n_flagged": len(flagged),
        "max_containment": round(max_cont, 6),
        "flagged_contigs": flagged,
        "too_short_unmasked_contigs": sorted(too_short),
    }


def _audit_native(
    prepared: PreparedSplitFiles,
    *,
    config: Seq2InitiationConfig,
    homology_threshold: float,
) -> SplitAuditReport:
    train_entries = _load_native_manifest_entries(prepared.train_path)
    val_entries = _load_native_manifest_entries(prepared.val_inputs_path)

    errors: list[str] = []
    warnings: list[str] = []
    geometry = str(prepared.metadata.get("geometry", "native"))
    checks: dict[str, Any] = {"geometry": geometry}

    is_single_native = (
        geometry == "native" and len(train_entries) == 1 and len(val_entries) == 1
    )
    unified_species: str | None = None
    if is_single_native:
        tr_sp, _tr_fa, _tr_bed, tr_explicit = train_entries[0]
        va_sp, _va_fa, _va_bed, va_explicit = val_entries[0]
        if tr_sp == va_sp:
            unified_species = tr_sp
            checks["species_consistency"] = {
                "train_species": tr_sp,
                "val_species": va_sp,
                "train_explicit": tr_explicit,
                "val_explicit": va_explicit,
                "mismatch": False,
            }
        else:
            unified_species = (
                tr_sp
                if (tr_explicit and not va_explicit)
                else (va_sp if (va_explicit and not tr_explicit) else tr_sp)
            )
            checks["species_consistency"] = {
                "train_species": tr_sp,
                "val_species": va_sp,
                "train_explicit": tr_explicit,
                "val_explicit": va_explicit,
                "mismatch": True,
                "compared_under": unified_species,
            }
            if tr_explicit and va_explicit:
                warnings.append(
                    f"species_mismatch: explicit train species {tr_sp!r} != val species "
                    f"{va_sp!r} in single-species native mode; auditing contigs, strands, "
                    "haplotigs, and GC across splits"
                )

    train_contig_keys: set[tuple[str, str]] = set()
    val_contig_keys: set[tuple[str, str]] = set()
    train_strands_by_key: dict[tuple[str, str], set[str]] = defaultdict(set)
    val_strands_by_key: dict[tuple[str, str], set[str]] = defaultdict(set)

    train_contigs_by_species: dict[str, dict[str, str]] = {}
    val_contigs_by_species: dict[str, dict[str, str]] = {}
    train_gc_by_species: dict[str, tuple[int, int]] = {}
    val_gc_by_species: dict[str, tuple[int, int]] = {}

    for sp, fa_path, bed_path, _sp_exp in train_entries:
        cmp_sp = unified_species if unified_species is not None else sp
        intervals = read_template_bed(bed_path)
        sp_contig_names = sorted({iv.chrom for iv in intervals})
        for iv in intervals:
            key = (cmp_sp, iv.chrom)
            train_contig_keys.add(key)
            train_strands_by_key[key].add(iv.strand)
        contigs = _read_split_contigs_for_species(fa_path, sp_contig_names)
        train_contigs_by_species[cmp_sp] = contigs
        sp_gc = 0
        sp_atgc = 0
        for seq in contigs.values():
            gc, atgc = _gc_counts(seq)
            sp_gc += gc
            sp_atgc += atgc
        train_gc_by_species[cmp_sp] = (sp_gc, sp_atgc)

    for sp, fa_path, bed_path, _sp_exp in val_entries:
        cmp_sp = unified_species if unified_species is not None else sp
        intervals = read_template_bed(bed_path)
        sp_contig_names = sorted({iv.chrom for iv in intervals})
        for iv in intervals:
            key = (cmp_sp, iv.chrom)
            val_contig_keys.add(key)
            val_strands_by_key[key].add(iv.strand)
        contigs = _read_split_contigs_for_species(fa_path, sp_contig_names)
        val_contigs_by_species[cmp_sp] = contigs
        sp_gc = 0
        sp_atgc = 0
        for seq in contigs.values():
            gc, atgc = _gc_counts(seq)
            sp_gc += gc
            sp_atgc += atgc
        val_gc_by_species[cmp_sp] = (sp_gc, sp_atgc)

    # 1. Contig disjointness: shared (species, contig) -> ok=False
    shared_contigs = sorted(train_contig_keys & val_contig_keys)
    checks["contig_disjointness"] = {
        "n_train_contigs": len(train_contig_keys),
        "n_val_contigs": len(val_contig_keys),
        "shared_count": len(shared_contigs),
        "sample_shared": [{"species": sp, "contig": c} for sp, c in shared_contigs[:10]],
    }
    if shared_contigs:
        errors.append(
            f"contig_disjointness: {len(shared_contigs)} shared (species, contig) entries "
            f"between train and val: {shared_contigs[:10]}"
        )

    # 2. Strand-split contig check: same (species, contig) with + in train and - in val (or v.v.)
    strand_splits: list[dict[str, Any]] = []
    for key in sorted(set(train_strands_by_key) & set(val_strands_by_key)):
        ts = train_strands_by_key[key]
        vs = val_strands_by_key[key]
        if ("+" in ts and "-" in vs) or ("-" in ts and "+" in vs):
            strand_splits.append(
                {
                    "species": key[0],
                    "contig": key[1],
                    "train_strands": sorted(ts),
                    "val_strands": sorted(vs),
                }
            )
    checks["strand_split_contigs"] = {
        "count": len(strand_splits),
        "samples": strand_splits[:10],
    }
    if strand_splits:
        errors.append(
            f"strand_split_contigs: {len(strand_splits)} (species, contig) entries "
            "split '+' and '-' strands between train and val"
        )

    # 2b. Exact & canonical-RC contig sequence identity (catches renamed/RC/masked duplicates)
    shared_species = sorted(set(train_contigs_by_species) & set(val_contigs_by_species))
    exact_contig_hits: list[dict[str, Any]] = []
    rc_contig_hits: list[dict[str, Any]] = []
    for sp in shared_species:
        ex_hits, rc_hits = _check_exact_and_rc_contig_identity(
            sp, train_contigs_by_species[sp], val_contigs_by_species[sp]
        )
        exact_contig_hits.extend(ex_hits)
        rc_contig_hits.extend(rc_hits)

    checks["exact_contig_overlap"] = {
        "count": len(exact_contig_hits),
        "samples": exact_contig_hits[:10],
    }
    if exact_contig_hits:
        errors.append(
            f"exact_contig_overlap: {len(exact_contig_hits)} validation contigs have "
            "exact full-sequence matches in train"
        )

    checks["rc_contig_overlap"] = {
        "count": len(rc_contig_hits),
        "samples": rc_contig_hits[:10],
    }
    if rc_contig_hits:
        errors.append(
            f"rc_contig_overlap: {len(rc_contig_hits)} validation contigs are exact "
            "reverse-complements of training contigs"
        )

    # 3. Per-species tiled uppercase non-repeat k=15 haplotig check + short/masked & repeat checks
    kmer_size: int | None
    if config.haplotig_audit_mode == "off":
        kmer_size = None
        checks["haplotig_homology"] = {"mode": "off", "skipped": True}
        checks["short_or_masked_contigs"] = {"mode": "off", "skipped": True}
        checks["repeat_masked_overlap"] = {"mode": "off", "skipped": True}
    else:
        kmer_size = 15
        tile_bp = config.haplotig_tile_bp
        min_unmasked_bp = min(_MIN_UNMASKED_TILE_BP, tile_bp)
        containment_thresh = config.haplotig_containment_threshold

        per_species_hap: dict[str, Any] = {}
        per_species_short: dict[str, Any] = {}
        per_species_rep: dict[str, Any] = {}
        total_flagged_contigs = 0
        total_short_flagged = 0
        max_containment_overall = 0.0
        max_short_containment = 0.0
        total_repeat_only_pairs = 0
        all_too_short_contigs: list[dict[str, str]] = []

        for sp in shared_species:
            tr_contigs = train_contigs_by_species[sp]
            va_contigs = val_contigs_by_species[sp]
            upper_res = find_tiled_containment_homologs(
                tr_contigs,
                va_contigs,
                k=kmer_size,
                tile_bp=tile_bp,
                min_unmasked_bp=min_unmasked_bp,
                tile_jaccard_threshold=homology_threshold,
                containment_threshold=containment_thresh,
                num_perm=_MINHASH_NUM_PERM,
                uppercase_only=True,
            )
            per_species_hap[sp] = upper_res
            total_flagged_contigs += int(upper_res["n_flagged_contigs"])
            max_containment_overall = max(
                max_containment_overall, float(upper_res["max_containment"])
            )

            short_res = _check_short_or_masked_contigs(
                sp,
                tr_contigs,
                va_contigs,
                upper_res.get("zero_tile_val_contigs", ()),
                kmer_size=kmer_size,
                containment_threshold=containment_thresh,
            )
            per_species_short[sp] = short_res
            total_short_flagged += int(short_res["n_flagged"])
            max_short_containment = max(
                max_short_containment, float(short_res["max_containment"])
            )
            for cname in short_res["too_short_unmasked_contigs"]:
                all_too_short_contigs.append({"species": sp, "contig": cname})

            # Separate informational check on repeat-masked overlap (never fails valid splits)
            if _has_lowercase_acgt(tr_contigs) and _has_lowercase_acgt(va_contigs):
                all_res = find_tiled_containment_homologs(
                    tr_contigs,
                    va_contigs,
                    k=kmer_size,
                    tile_bp=tile_bp,
                    min_unmasked_bp=min_unmasked_bp,
                    tile_jaccard_threshold=homology_threshold,
                    containment_threshold=containment_thresh,
                    num_perm=_MINHASH_NUM_PERM,
                    uppercase_only=False,
                )
                extra_tile_pairs = max(
                    0,
                    int(all_res["n_flagged_tile_pairs"]) - int(upper_res["n_flagged_tile_pairs"]),
                )
                upper_flagged_names = {c["val_contig"] for c in upper_res["flagged_contigs"]}
                repeat_only_contigs = [
                    c
                    for c in all_res["flagged_contigs"]
                    if c["val_contig"] not in upper_flagged_names
                ]
                total_repeat_only_pairs += extra_tile_pairs
                per_species_rep[sp] = {
                    "n_repeat_only_tile_pairs": extra_tile_pairs,
                    "n_repeat_only_contigs": len(repeat_only_contigs),
                    "max_containment_all_bases": all_res["max_containment"],
                    "repeat_only_contigs": repeat_only_contigs[:10],
                }
                if extra_tile_pairs > 0 or repeat_only_contigs:
                    warnings.append(
                        f"repeat_masked_overlap ({sp}): {extra_tile_pairs} tile pairs across "
                        f"{len(repeat_only_contigs)} val contigs share repeat-masked sequence "
                        "(informational only; ignored by uppercase haplotig check)"
                    )
            else:
                per_species_rep[sp] = {
                    "n_repeat_only_tile_pairs": 0,
                    "n_repeat_only_contigs": 0,
                    "max_containment_all_bases": upper_res["max_containment"],
                    "repeat_only_contigs": [],
                }

        checks["haplotig_homology"] = {
            "mode": config.haplotig_audit_mode,
            "k": kmer_size,
            "tile_bp": tile_bp,
            "min_unmasked_bp": min_unmasked_bp,
            "tile_jaccard_threshold": homology_threshold,
            "containment_threshold": containment_thresh,
            "uppercase_only": True,
            "n_flagged_contigs": total_flagged_contigs,
            "max_containment": round(max_containment_overall, 6),
            "per_species": per_species_hap,
        }
        checks["short_or_masked_contigs"] = {
            "mode": config.haplotig_audit_mode,
            "k": kmer_size,
            "min_unmasked_tile_bp": min_unmasked_bp,
            "containment_threshold": containment_thresh,
            "n_flagged_contigs": total_short_flagged,
            "max_containment": round(max_short_containment, 6),
            "too_short_unmasked_count": len(all_too_short_contigs),
            "too_short_unmasked_sample": all_too_short_contigs[:10],
            "per_species": per_species_short,
        }
        checks["repeat_masked_overlap"] = {
            "n_repeat_only_tile_pairs": total_repeat_only_pairs,
            "per_species": per_species_rep,
        }

        if total_flagged_contigs > 0:
            msg = (
                f"haplotig_homology: {total_flagged_contigs} validation contigs overlap "
                f"training contigs on uppercase non-repeat k={kmer_size} tiles "
                f"(containment >= {containment_thresh}, max={max_containment_overall:.4f})"
            )
            if config.haplotig_audit_mode == "warn":
                warnings.append(msg)
            else:
                errors.append(msg)

        if total_short_flagged > 0:
            short_msg = (
                f"short_or_masked_haplotig: {total_short_flagged} short/heavily-masked "
                f"validation contigs (< {min_unmasked_bp} bp unmasked per tile) match "
                f"training contigs on uppercase k={kmer_size} containment "
                f"(>= {containment_thresh}, max={max_short_containment:.4f})"
            )
            if config.haplotig_audit_mode == "warn":
                warnings.append(short_msg)
            else:
                errors.append(short_msg)

        if all_too_short_contigs:
            warnings.append(
                f"short_or_masked_contigs: {len(all_too_short_contigs)} validation contigs "
                f"have fewer than k={kmer_size} uppercase non-repeat bases and could not be "
                "audited by k-mer homology (exact/RC full-sequence checks still applied)"
            )

    # 4. Per-species GC-balance check (non-fatal warning)
    checks["gc_balance"] = _compute_gc_balance_checks(
        train_gc_by_species, val_gc_by_species, warnings
    )

    return SplitAuditReport(
        ok=len(errors) == 0,
        errors=errors,
        warnings=warnings,
        checks=sanitize_json_numbers(checks),
        homology_threshold=homology_threshold,
        kmer_size=kmer_size,
    )


def audit_seq2initiation_splits(
    prepared: PreparedSplitFiles,
    *,
    task_config: Mapping[str, Any] | None = None,
    homology_threshold: float = 0.5,
) -> SplitAuditReport:
    """Run fail-closed split-leakage, interval, strand, GC, and MinHash homology checks."""
    if not (0.0 < homology_threshold <= 1.0):
        raise ValueError(
            f"homology_threshold must be in (0, 1], got {homology_threshold}"
        )

    merged_cfg: dict[str, Any] = {}
    if isinstance(prepared.metadata.get("config"), Mapping):
        merged_cfg.update(prepared.metadata["config"])
    if task_config:
        merged_cfg.update(dict(task_config))
    config = Seq2InitiationConfig.from_mapping(merged_cfg)

    geometry = str(prepared.metadata.get("geometry", "windowed"))
    is_windowed = prepared.val_inputs_mount_dir is None and geometry == "windowed"
    if is_windowed:
        return _audit_windowed(
            prepared,
            config=config,
            homology_threshold=homology_threshold,
        )
    return _audit_native(
        prepared,
        config=config,
        homology_threshold=homology_threshold,
    )


__all__ = ["audit_seq2initiation_splits"]
