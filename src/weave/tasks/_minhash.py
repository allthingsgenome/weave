"""Shared vectorized OPH MinHash engine and genome-scale tiled containment."""

from __future__ import annotations

import heapq
import math
import os
from collections import defaultdict
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np

# ASCII -> 2-bit DNA encoding (A=0, C=1, G=2, T/U=3, invalid=255)
_BASE_LUT = np.full(256, 255, dtype=np.uint8)
_BASE_LUT[ord("A")] = 0
_BASE_LUT[ord("C")] = 1
_BASE_LUT[ord("G")] = 2
_BASE_LUT[ord("T")] = 3
_BASE_LUT[ord("U")] = 3

# C-speed ASCII translation table keeping A/C/G/T (mapping a/c/g/t/u/U -> A/C/G/T)
_CLEAN_TRANS = str.maketrans(
    "acgtuU",
    "ACGTTT",
    "".join(chr(i) for i in range(256) if chr(i) not in "ACGTacgtuU"),
)

# C-speed ASCII translation table keeping ONLY uppercase A/C/G/T (U->T; drops lowercase repeats & N)
_UPPER_ACGT_TRANS = str.maketrans(
    "U",
    "T",
    "".join(chr(i) for i in range(256) if chr(i) not in "ACGTU"),
)

# Constants for 64-bit SplitMix64 hashing & One-Permutation MinHash (OPH) with densification
_DEFAULT_NUM_PERM = 128
_SPLITMIX_C1 = np.uint64(0xBF58476D1CE4E5B9)
_SPLITMIX_C2 = np.uint64(0x94D049BB133111EB)
_BAND_MIX_MULT = np.uint64(0x9E3779B97F4A7C15)
_DENSIFY_MULT = np.uint64(0xD1B54A32D192ED03)
_UINT64_MAX = np.uint64(np.iinfo(np.uint64).max)
_MAX_SAMPLE_PAIRS = 10


def strip_n_bases(seq: str) -> str:
    """Uppercase sequence, map `U->T`, and strip `N` / non-ACGT characters prior to k-mers."""
    if seq.isascii():
        return seq.translate(_CLEAN_TRANS)
    return "".join(
        "T" if ch == "U" else ch for ch in seq.upper() if ch in {"A", "C", "G", "T", "U"}
    )


def strip_non_acgt_uppercase_only(seq: str) -> str:
    """Keep ONLY uppercase `A/C/G/T` (mapping `U->T`), dropping lowercase repeats and `N`."""
    if seq.isascii():
        return seq.translate(_UPPER_ACGT_TRANS)
    return "".join(
        "T" if ch == "U" else ch for ch in seq if ch in {"A", "C", "G", "T", "U"}
    )


def _encode_kmer_codes(clean: str, k: int, *, strand_aware: bool) -> np.ndarray:
    """Encode all `(len(clean) - k + 1)` 2-bit k-mers (forward or canonical) without sorting."""
    if not (3 <= k <= 31):
        raise ValueError(f"k must be in [3, 31] for 2-bit uint64 encoding, got {k}")
    if len(clean) < k:
        return np.empty(0, dtype=np.uint64)

    ascii_bytes = np.frombuffer(clean.encode("ascii"), dtype=np.uint8)
    codes = _BASE_LUT[ascii_bytes]
    n_win = codes.size - k + 1

    fwd = codes[:n_win].astype(np.uint64)
    for j in range(1, k):
        fwd <<= np.uint64(2)
        fwd |= codes[j : j + n_win]
    if strand_aware:
        return fwd

    comp = np.uint8(3) - codes
    rc = comp[k - 1 : k - 1 + n_win].astype(np.uint64)
    for j in range(1, k):
        rc <<= np.uint64(2)
        rc |= comp[k - 1 - j : k - 1 - j + n_win]
    np.minimum(fwd, rc, out=fwd)
    return fwd


def forward_kmers(seq: str, k: int) -> np.ndarray:
    """Extract sorted unique 2-bit forward-strand k-mer codes after stripping `N`."""
    return np.unique(_encode_kmer_codes(strip_n_bases(seq), k, strand_aware=True))


def canonical_kmers(seq: str, k: int) -> np.ndarray:
    """Extract sorted unique 2-bit canonical (min of fwd/RC) k-mer codes after stripping `N`."""
    return np.unique(_encode_kmer_codes(strip_n_bases(seq), k, strand_aware=False))


def _unique_kmers_from_clean(clean: str, k: int, *, strand_aware: bool) -> np.ndarray:
    return np.unique(_encode_kmer_codes(clean, k, strand_aware=strand_aware))


def _mix64(values: np.ndarray) -> np.ndarray:
    """Deterministic 64-bit SplitMix64 mixing on uint64 k-mer codes."""
    with np.errstate(over="ignore"):
        x = values.astype(np.uint64, copy=True)
        x ^= x >> np.uint64(30)
        x *= _SPLITMIX_C1
        x ^= x >> np.uint64(27)
        x *= _SPLITMIX_C2
        x ^= x >> np.uint64(31)
    return x


def _hash_to_bins(hashed: np.ndarray, num_perm: int) -> np.ndarray:
    """Map uniform 64-bit hashes into `[0, num_perm)` via division-free high-bit scaling."""
    with np.errstate(over="ignore"):
        high32 = hashed >> np.uint64(32)
        return ((high32 * np.uint64(num_perm)) >> np.uint64(32)).astype(np.int64)


def _densify_oph_matrix(sigs: np.ndarray) -> np.ndarray:
    """Fill empty OPH bins via exact clockwise optimal densification (Shrivastava & Li 2014)."""
    empty = sigs == _UINT64_MAX
    if not np.any(empty):
        return sigs
    num_perm = int(sigs.shape[1])
    rem_rows = np.flatnonzero(np.any(empty, axis=1))
    sub = sigs[rem_rows]
    sub_empty = empty[rem_rows]

    # Duplicate horizontally so circular clockwise scan reduces to a single reverse cummin.
    valid_2 = np.concatenate([~sub_empty, ~sub_empty], axis=1)
    pos = np.arange(2 * num_perm, dtype=np.int32)[None, :]
    big = np.int32(2 * num_perm)
    idx_2 = np.where(valid_2, pos, big)
    nearest = np.minimum.accumulate(idx_2[:, ::-1], axis=1)[:, ::-1][:, :num_perm]

    dist = (nearest - np.arange(num_perm, dtype=np.int32)[None, :]).astype(np.uint64)
    src_bin = nearest % num_perm
    row_idx = np.arange(sub.shape[0], dtype=np.int64)[:, None]
    with np.errstate(over="ignore"):
        filled = sub[row_idx, src_bin] ^ (dist * _DENSIFY_MULT)
    sigs[rem_rows] = np.where(sub_empty, filled, sub)
    return sigs


def _minhash_signature(kmers: np.ndarray, num_perm: int) -> np.ndarray:
    """Compute a single-sequence densified One-Permutation MinHash (OPH) signature."""
    if kmers.size == 0:
        return np.empty(0, dtype=np.uint64)
    mixed = _mix64(kmers)
    bins = _hash_to_bins(mixed, num_perm)
    sig = np.full(num_perm, _UINT64_MAX, dtype=np.uint64)
    np.minimum.at(sig, bins, mixed)
    return _densify_oph_matrix(sig.reshape(1, num_perm))[0]


def _compute_subbatch_signatures(
    sub_seqs: Sequence[str],
    *,
    k: int,
    num_perm: int,
    strand_aware: bool,
) -> np.ndarray:
    """Compute exact `(len(sub_seqs), num_perm)` OPH signatures in O(total_bases) single-pass."""
    m = len(sub_seqs)
    lens = np.fromiter((len(s) for s in sub_seqs), dtype=np.int64, count=m)
    offsets = np.empty(m + 1, dtype=np.int64)
    offsets[0] = 0
    np.cumsum(lens, out=offsets[1:])
    total_bases = int(offsets[-1])

    raw = "".join(sub_seqs).encode("ascii")
    codes = _BASE_LUT[np.frombuffer(raw, dtype=np.uint8)]
    n_win = total_bases - k + 1

    fwd = codes[:n_win].astype(np.uint64)
    for j in range(1, k):
        fwd <<= np.uint64(2)
        fwd |= codes[j : j + n_win]
    if not strand_aware:
        comp = np.uint8(3) - codes
        rc = comp[k - 1 : k - 1 + n_win].astype(np.uint64)
        for j in range(1, k):
            rc <<= np.uint64(2)
            rc |= comp[k - 1 - j : k - 1 - j + n_win]
        np.minimum(fwd, rc, out=fwd)

    mixed = _mix64(fwd)
    del fwd

    seq_ids = np.repeat(np.arange(m, dtype=np.int64), lens)[:n_win]
    if m > 1 and k > 1:
        bad_pos = (offsets[1:-1, None] - np.arange(1, k, dtype=np.int64)[None, :]).ravel()
        seq_ids[bad_pos] = m
    valid_pos = seq_ids < m
    v_seq = seq_ids[valid_pos]
    v_hash = mixed[valid_pos]
    del mixed, seq_ids

    bins = _hash_to_bins(v_hash, num_perm)
    flat_idx = v_seq * num_perm + bins

    out_flat = np.full(m * num_perm, _UINT64_MAX, dtype=np.uint64)
    np.minimum.at(out_flat, flat_idx, v_hash)
    out = out_flat.reshape(m, num_perm)
    return _densify_oph_matrix(out)


def _batch_minhash_signatures(
    clean_seqs: Sequence[str],
    *,
    k: int,
    num_perm: int,
    strand_aware: bool = False,
    max_batch_bases: int = 4_000_000,
    max_workers: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact vectorized OPH MinHash signatures for cleaned sequences in bounded RAM."""
    if not (3 <= k <= 31):
        raise ValueError(f"k must be in [3, 31] for 2-bit uint64 encoding, got {k}")
    n = len(clean_seqs)
    sigs = np.empty((n, num_perm), dtype=np.uint64)
    valid_mask = np.zeros(n, dtype=bool)
    if n == 0:
        return sigs, valid_mask

    batches: list[tuple[list[int], list[str]]] = []
    cur_idxs: list[int] = []
    cur_seqs: list[str] = []
    cur_bases = 0

    for idx, clean in enumerate(clean_seqs):
        length = len(clean)
        if length < k:
            continue
        valid_mask[idx] = True
        if cur_seqs and cur_bases + length > max_batch_bases:
            batches.append((cur_idxs, cur_seqs))
            cur_idxs = []
            cur_seqs = []
            cur_bases = 0
        cur_idxs.append(idx)
        cur_seqs.append(clean)
        cur_bases += length

    if cur_seqs:
        batches.append((cur_idxs, cur_seqs))
    if not batches:
        return sigs, valid_mask

    n_workers = (
        max(1, int(max_workers))
        if max_workers is not None
        else min(8, max(1, (os.cpu_count() or 1) // 2))
    )
    if len(batches) <= 1 or n_workers <= 1:
        for idxs, sub_seqs in batches:
            sigs[idxs] = _compute_subbatch_signatures(
                sub_seqs, k=k, num_perm=num_perm, strand_aware=strand_aware
            )
    else:
        with ThreadPoolExecutor(max_workers=min(n_workers, len(batches))) as pool:
            futs = [
                (
                    idxs,
                    pool.submit(
                        _compute_subbatch_signatures,
                        sub_seqs,
                        k=k,
                        num_perm=num_perm,
                        strand_aware=strand_aware,
                    ),
                )
                for idxs, sub_seqs in batches
            ]
            for idxs, fut in futs:
                sigs[idxs] = fut.result()

    return sigs, valid_mask


def _band_keys(sigs: np.ndarray, band_idx: int, band_size: int) -> np.ndarray:
    """Compute flat 64-bit LSH band keys without Python tuples or dicts."""
    if band_size == 1:
        return np.ascontiguousarray(sigs[:, band_idx], dtype=np.uint64)
    start = band_idx * band_size
    with np.errstate(over="ignore"):
        key = _mix64(sigs[:, start])
        for offset in range(1, band_size):
            key ^= _mix64(sigs[:, start + offset]) * _BAND_MIX_MULT
    return key


def _exact_jaccard(kmers_a: np.ndarray, kmers_b: np.ndarray) -> float:
    if kmers_a.size == 0 or kmers_b.size == 0:
        return 0.0
    inter = int(np.intersect1d(kmers_a, kmers_b, assume_unique=True).size)
    if inter == 0:
        return 0.0
    union = int(kmers_a.size + kmers_b.size - inter)
    return float(inter / union) if union > 0 else 0.0


def _dedup_clean_sequences(
    clean_seqs: Sequence[str],
    *,
    k: int,
) -> tuple[list[str], list[list[int]]]:
    """Deduplicate cleaned sequences of length `>= k`, preserving original row indices."""
    unique_seqs: list[str] = []
    rows_by_unique: list[list[int]] = []
    seen: dict[str, int] = {}
    for idx, clean in enumerate(clean_seqs):
        if len(clean) < k:
            continue
        uid = seen.get(clean)
        if uid is None:
            uid = len(unique_seqs)
            seen[clean] = uid
            unique_seqs.append(clean)
            rows_by_unique.append([idx])
        else:
            rows_by_unique[uid].append(idx)
    return unique_seqs, rows_by_unique


def _push_top_sample(
    heap: list[tuple[float, str, str, dict[str, Any]]],
    *,
    exact_j: float,
    minhash_j: float,
    train_row_id: str,
    val_row_id: str,
) -> None:
    """Maintain a bounded top-K heap of highest-Jaccard flagged pairs."""
    entry = {
        "train_row_id": train_row_id,
        "val_row_id": val_row_id,
        "exact_jaccard": round(exact_j, 6),
        "minhash_jaccard": round(minhash_j, 6),
    }
    # Heap orders by smallest exact_j first so popping evicts lowest-Jaccard sample
    item = (exact_j, val_row_id, train_row_id, entry)
    if len(heap) < _MAX_SAMPLE_PAIRS:
        heapq.heappush(heap, item)
    elif exact_j > heap[0][0]:
        heapq.heapreplace(heap, item)


def _find_minhash_homologs(
    train_ids: list[str],
    train_seqs: list[str],
    val_ids: list[str],
    val_seqs: list[str],
    *,
    k: int,
    threshold: float,
    num_perm: int,
    strand_aware: bool = False,
    chunk_size: int = 32_768,
    train_clean_precomputed: Sequence[str] | None = None,
    val_clean_precomputed: Sequence[str] | None = None,
    collect_flagged_train_indices: bool = False,
    collect_val_matches: bool = False,
) -> dict[str, Any]:
    """Streaming vectorized MinHash LSH homology scan using flat sorted NumPy band arrays."""
    t_clean = (
        train_clean_precomputed
        if train_clean_precomputed is not None
        else [strip_n_bases(s) for s in train_seqs]
    )
    v_clean = (
        val_clean_precomputed
        if val_clean_precomputed is not None
        else [strip_n_bases(s) for s in val_seqs]
    )

    tr_unique, tr_rows = _dedup_clean_sequences(t_clean, k=k)
    va_unique, va_rows = _dedup_clean_sequences(v_clean, k=k)

    if not tr_unique or not va_unique:
        empty_res: dict[str, Any] = {
            "k": k,
            "num_perm": num_perm,
            "threshold": threshold,
            "strand_aware": strand_aware,
            "max_jaccard": 0.0,
            "n_flagged_pairs": 0,
            "flagged_pairs_sample": [],
        }
        if collect_flagged_train_indices:
            empty_res["flagged_train_indices"] = set()
        if collect_val_matches:
            empty_res["val_matches"] = {}
        return empty_res

    band_size = 1 if (threshold < 0.35 or num_perm < 64) else 2
    num_bands = num_perm // band_size

    # Always index the smaller split (or val when early-stopping per train sequence for cleaner).
    index_is_val = collect_flagged_train_indices or (len(va_unique) <= len(tr_unique))
    if index_is_val:
        idx_seqs, idx_rows = va_unique, va_rows
        qry_seqs, qry_rows = tr_unique, tr_rows
    else:
        idx_seqs, idx_rows = tr_unique, tr_rows
        qry_seqs, qry_rows = va_unique, va_rows

    idx_sigs, _ = _batch_minhash_signatures(
        idx_seqs, k=k, num_perm=num_perm, strand_aware=strand_aware
    )

    # Flat sorted uint64 band keys + uint32 indices (~580 MB for 761k seqs x 64 bands vs ~54 GB).
    sorted_band_keys: list[np.ndarray] = []
    sorted_band_idxs: list[np.ndarray] = []
    for b in range(num_bands):
        keys = _band_keys(idx_sigs, b, band_size)
        order = np.argsort(keys, kind="quicksort")
        sorted_band_keys.append(np.ascontiguousarray(keys[order], dtype=np.uint64))
        sorted_band_idxs.append(np.ascontiguousarray(order, dtype=np.uint32))

    max_jaccard = 0.0
    n_flagged_pairs = 0
    sample_heap: list[tuple[float, str, str, dict[str, Any]]] = []
    flagged_train_indices: set[int] = set()
    val_matches: dict[int, tuple[set[int], float]] = {}
    idx_kmer_cache: dict[int, np.ndarray] = {}
    max_kmer_cache = 65_536

    eff_chunk = max(1, int(chunk_size))
    # Conservative 3.5/sqrt(M) MinHash pre-filter (~5 sigma below threshold) eliminates ~99% of
    # low-Jaccard 2-bin LSH collisions on million-row genomic datasets without losing recall.
    prefilter_thresh = max(0.0, threshold - min(0.35, 3.5 / math.sqrt(num_perm)))
    apply_prefilter = (len(idx_seqs) * len(qry_seqs)) >= 1_000_000

    for q_start in range(0, len(qry_seqs), eff_chunk):
        q_end = min(len(qry_seqs), q_start + eff_chunk)
        chunk_seqs = qry_seqs[q_start:q_end]
        q_sigs, _ = _batch_minhash_signatures(
            chunk_seqs, k=k, num_perm=num_perm, strand_aware=strand_aware
        )

        cand_by_q: dict[int, set[int]] = defaultdict(set)
        for b in range(num_bands):
            q_keys = _band_keys(q_sigs, b, band_size)
            bk = sorted_band_keys[b]
            bi = sorted_band_idxs[b]
            left = np.searchsorted(bk, q_keys, side="left")
            right = np.searchsorted(bk, q_keys, side="right")
            hit_qs = np.flatnonzero(right > left)
            for qi_np in hit_qs:
                qi = int(qi_np)
                cand_by_q[qi].update(bi[int(left[qi]) : int(right[qi])].tolist())

        for qi, idx_hits in cand_by_q.items():
            sig_q = q_sigs[qi]
            hit_arr = np.fromiter(idx_hits, dtype=np.int64, count=len(idx_hits))
            est_vec = np.mean(idx_sigs[hit_arr] == sig_q[None, :], axis=1)
            if apply_prefilter and prefilter_thresh > 0.0:
                keep_pos = np.flatnonzero(est_vec >= prefilter_thresh)
                if keep_pos.size == 0:
                    continue
                hit_arr = hit_arr[keep_pos]
                est_vec = est_vec[keep_pos]

            q_global = q_start + qi
            km_q = _unique_kmers_from_clean(chunk_seqs[qi], k, strand_aware=strand_aware)

            for ii_np, est_j_np in zip(hit_arr.tolist(), est_vec.tolist(), strict=True):
                ii = int(ii_np)
                est_j = float(est_j_np)
                km_i = idx_kmer_cache.get(ii)
                if km_i is None:
                    if len(idx_kmer_cache) >= max_kmer_cache:
                        idx_kmer_cache.clear()
                    km_i = _unique_kmers_from_clean(idx_seqs[ii], k, strand_aware=strand_aware)
                    idx_kmer_cache[ii] = km_i

                exact_j = _exact_jaccard(km_q, km_i)
                if exact_j > max_jaccard:
                    max_jaccard = exact_j
                if exact_j >= threshold:
                    if index_is_val:
                        t_row_list = qry_rows[q_global]
                        v_row_list = idx_rows[ii]
                    else:
                        t_row_list = idx_rows[ii]
                        v_row_list = qry_rows[q_global]

                    n_flagged_pairs += len(t_row_list) * len(v_row_list)
                    if collect_flagged_train_indices:
                        flagged_train_indices.update(t_row_list)
                    if collect_val_matches:
                        for v_idx in v_row_list:
                            prev = val_matches.get(v_idx)
                            if prev is None:
                                val_matches[v_idx] = (set(t_row_list), exact_j)
                            else:
                                prev[0].update(t_row_list)
                                if exact_j > prev[1]:
                                    val_matches[v_idx] = (prev[0], exact_j)
                    for t_idx in t_row_list[:_MAX_SAMPLE_PAIRS]:
                        for v_idx in v_row_list[:_MAX_SAMPLE_PAIRS]:
                            _push_top_sample(
                                sample_heap,
                                exact_j=exact_j,
                                minhash_j=est_j,
                                train_row_id=train_ids[t_idx],
                                val_row_id=val_ids[v_idx],
                            )
                    if collect_flagged_train_indices:
                        break

    top_samples = [
        item[3]
        for item in sorted(sample_heap, key=lambda x: (-x[0], x[1], x[2]))
    ]
    res: dict[str, Any] = {
        "k": k,
        "num_perm": num_perm,
        "threshold": threshold,
        "strand_aware": strand_aware,
        "max_jaccard": round(max_jaccard, 6),
        "n_flagged_pairs": n_flagged_pairs,
        "flagged_pairs_sample": top_samples,
    }
    if collect_flagged_train_indices:
        res["flagged_train_indices"] = flagged_train_indices
    if collect_val_matches:
        res["val_matches"] = val_matches
    return res


def find_tiled_containment_homologs(
    train_contigs: Mapping[str, str],
    val_contigs: Mapping[str, str],
    *,
    k: int = 15,
    tile_bp: int = 10_000,
    min_unmasked_bp: int = 2_000,
    tile_jaccard_threshold: float = 0.5,
    containment_threshold: float = 0.5,
    num_perm: int = 128,
    uppercase_only: bool = True,
) -> dict[str, Any]:
    """Tile contigs (50%-overlapping train, non-overlapping val) for haplotig containment."""
    if not (3 <= k <= 31):
        raise ValueError(f"k must be in [3, 31] for 2-bit uint64 encoding, got {k}")
    if tile_bp <= 0:
        raise ValueError(f"tile_bp must be > 0, got {tile_bp}")
    if min_unmasked_bp < 0:
        raise ValueError(f"min_unmasked_bp must be >= 0, got {min_unmasked_bp}")
    if not (0.0 < tile_jaccard_threshold <= 1.0):
        raise ValueError(
            f"tile_jaccard_threshold must be in (0, 1], got {tile_jaccard_threshold}"
        )
    if not (0.0 < containment_threshold <= 1.0):
        raise ValueError(
            f"containment_threshold must be in (0, 1], got {containment_threshold}"
        )
    if num_perm <= 0:
        raise ValueError(f"num_perm must be > 0, got {num_perm}")

    cleaner = strip_non_acgt_uppercase_only if uppercase_only else strip_n_bases
    train_step = max(1, tile_bp // 2)

    train_ids: list[str] = []
    train_clean: list[str] = []
    train_tile_contigs: list[str] = []
    for contig_name, seq in train_contigs.items():
        n_bp = len(seq)
        if n_bp <= tile_bp:
            spans = [(0, n_bp)] if n_bp > 0 else []
        else:
            starts = list(range(0, n_bp, train_step))
            tail_start = n_bp - tile_bp
            if tail_start > 0 and tail_start not in starts:
                starts.append(tail_start)
                starts.sort()
            spans = [(s, min(n_bp, s + tile_bp)) for s in starts]
        for start, end in spans:
            cleaned = cleaner(seq[start:end])
            if len(cleaned) >= min_unmasked_bp:
                train_ids.append(f"{contig_name}:{start}-{end}")
                train_clean.append(cleaned)
                train_tile_contigs.append(contig_name)

    val_ids: list[str] = []
    val_clean: list[str] = []
    val_tile_contigs: list[str] = []
    val_valid_tiles_by_contig: dict[str, int] = {}
    for contig_name, seq in val_contigs.items():
        n_bp = len(seq)
        valid_count = 0
        for start in range(0, n_bp, tile_bp):
            end = min(n_bp, start + tile_bp)
            cleaned = cleaner(seq[start:end])
            if len(cleaned) >= min_unmasked_bp:
                val_ids.append(f"{contig_name}:{start}-{end}")
                val_clean.append(cleaned)
                val_tile_contigs.append(contig_name)
                valid_count += 1
        val_valid_tiles_by_contig[contig_name] = valid_count

    zero_tile_val_contigs = sorted(
        cname for cname, n_valid in val_valid_tiles_by_contig.items() if n_valid == 0
    )
    if not train_clean or not val_clean:
        return {
            "n_flagged_contigs": 0,
            "max_containment": 0.0,
            "flagged_contigs": [],
            "zero_tile_val_contigs": zero_tile_val_contigs,
            "n_train_tiles": len(train_clean),
            "n_val_tiles": len(val_clean),
            "n_flagged_tile_pairs": 0,
            "k": k,
            "tile_bp": tile_bp,
            "train_tile_step_bp": train_step,
            "min_unmasked_bp": min_unmasked_bp,
            "tile_jaccard_threshold": tile_jaccard_threshold,
            "containment_threshold": containment_threshold,
            "uppercase_only": uppercase_only,
        }

    mh = _find_minhash_homologs(
        train_ids,
        [],
        val_ids,
        [],
        k=k,
        threshold=tile_jaccard_threshold,
        num_perm=num_perm,
        strand_aware=False,
        train_clean_precomputed=train_clean,
        val_clean_precomputed=val_clean,
        collect_val_matches=True,
    )

    val_matches: dict[int, tuple[set[int], float]] = mh["val_matches"]
    matched_tiles_by_contig: dict[str, int] = defaultdict(int)
    matched_train_contigs_by_val: dict[str, set[str]] = defaultdict(set)
    max_tile_j_by_val: dict[str, float] = defaultdict(float)

    for v_idx, (t_indices, tile_max_j) in val_matches.items():
        v_contig = val_tile_contigs[v_idx]
        matched_tiles_by_contig[v_contig] += 1
        train_set = matched_train_contigs_by_val[v_contig]
        for t_idx in t_indices:
            train_set.add(train_tile_contigs[t_idx])
        if tile_max_j > max_tile_j_by_val[v_contig]:
            max_tile_j_by_val[v_contig] = tile_max_j

    max_containment = 0.0
    flagged_contigs: list[dict[str, Any]] = []
    for v_contig, n_valid in val_valid_tiles_by_contig.items():
        if n_valid <= 0:
            continue
        n_matched = matched_tiles_by_contig.get(v_contig, 0)
        raw_containment = n_matched / n_valid
        if raw_containment > max_containment:
            max_containment = raw_containment
        if raw_containment >= containment_threshold:
            flagged_contigs.append(
                {
                    "val_contig": v_contig,
                    "train_contigs": sorted(matched_train_contigs_by_val[v_contig]),
                    "n_matched_tiles": n_matched,
                    "n_valid_tiles": n_valid,
                    "containment": round(raw_containment, 6),
                    "max_tile_jaccard": round(max_tile_j_by_val[v_contig], 6),
                }
            )

    flagged_contigs.sort(
        key=lambda item: (-item["containment"], -item["max_tile_jaccard"], item["val_contig"])
    )
    return {
        "n_flagged_contigs": len(flagged_contigs),
        "max_containment": round(max_containment, 6),
        "flagged_contigs": flagged_contigs,
        "zero_tile_val_contigs": zero_tile_val_contigs,
        "n_train_tiles": len(train_clean),
        "n_val_tiles": len(val_clean),
        "n_flagged_tile_pairs": int(mh["n_flagged_pairs"]),
        "k": k,
        "tile_bp": tile_bp,
        "train_tile_step_bp": train_step,
        "min_unmasked_bp": min_unmasked_bp,
        "tile_jaccard_threshold": tile_jaccard_threshold,
        "containment_threshold": containment_threshold,
        "uppercase_only": uppercase_only,
    }


__all__ = [
    "_DEFAULT_NUM_PERM",
    "_batch_minhash_signatures",
    "_encode_kmer_codes",
    "_exact_jaccard",
    "_find_minhash_homologs",
    "_minhash_signature",
    "canonical_kmers",
    "find_tiled_containment_homologs",
    "forward_kmers",
    "strip_n_bases",
    "strip_non_acgt_uppercase_only",
]
