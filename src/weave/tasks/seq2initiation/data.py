"""Dataset ingestion, strict-blind contig splitting, flanked RC probe, and prediction validator."""

from __future__ import annotations

import errno
import gzip
import hashlib
import itertools
import json
import math
import os
import stat
import struct
import tempfile
import zipfile
import zlib
from bisect import bisect_right
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO, Literal

import h5py
import numpy as np
import yaml

from weave.paths import (
    PathContainmentError,
    SymlinkViolationError,
    assert_no_symlinks,
    atomic_write_text,
)
from weave.tasks.base import DatasetBundle, PreparedSplitFiles, read_npy_header
from weave.tasks.seq2initiation.bigwig import read_bigwig_intervals
from weave.tasks.seq2initiation.config import Seq2InitiationConfig
from weave.tasks.seq2initiation.fasta import (
    IndexedFasta,
    reverse_complement_preserve_case,
    write_contigs_with_fai,
    write_fasta_subset_with_fai,
)
from weave.types import TargetKind, canonical_json

_NPY_MAGIC = b"\x93NUMPY"
_AUXILIARY_KEYS: tuple[str, ...] = ("srna_control", "rep1", "rep2", "mask1", "mask2")
_WINDOWED_META_KEYS: tuple[str, ...] = (
    "contigs",
    "starts",
    "ends",
    "strands",
    "species",
    "variant_id",
    "allele_role",
    "group_id",
)
_TEXT_CHUNK_LINES = 262_144
_BIN_CHUNK_BYTES = 16 * 1024 * 1024
_EXAMPLE_SUB_MAX_NATIVE_POS = 2_000_000
_EXAMPLE_SUB_FALLBACK_POS = 4_096


@dataclass(frozen=True)
class TemplateInterval:
    """Single 6-column BED interval from a `template.*.bed[.gz]` file."""

    chrom: str
    start: int
    end: int
    name: str = "."
    score: float = 0.0
    strand: Literal["+", "-"] = "+"

    @property
    def length(self) -> int:
        """Return interval span in base pairs (`end - start`)."""
        return self.end - self.start


@dataclass
class _SpeciesSource:
    species: str
    assembly: str
    genome_fasta: Path
    intervals: list[TemplateInterval]
    targets: np.ndarray  # (N,) or (T, N) float32
    track_names: list[str]
    is_multitrack: bool
    species_explicit: bool = True
    minus_track_abs_applied: bool = False
    srna_control: np.ndarray | None = None
    rep1: np.ndarray | None = None
    rep2: np.ndarray | None = None
    mask1: np.ndarray | None = None
    mask2: np.ndarray | None = None


@dataclass
class _WindowedData:
    row_id: list[str]
    sequences: list[str]
    targets: np.ndarray  # (N, 2, L) or (N, T, 2, L) float32
    track_names: list[str]
    is_multitrack: bool
    metadata_arrays: dict[str, np.ndarray]
    auxiliaries: dict[str, np.ndarray]


def _check_dst_not_symlink(path: Path) -> None:
    if os.path.islink(path) or os.path.islink(path.parent):
        raise SymlinkViolationError(f"Symlink disallowed at destination path: {path}")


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


def _is_gzip_file(path: Path) -> bool:
    with _open_regular_nofollow(path) as handle:
        return handle.read(2) == b"\x1f\x8b"


def _sha256_file_nofollow(path: Path) -> str:
    hasher = hashlib.sha256()
    with _open_regular_nofollow(path) as handle:
        while chunk := handle.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


def _as_unicode_array(values: Sequence[str]) -> np.ndarray:
    if not values:
        return np.empty(0, dtype="<U1")
    return np.asarray([str(v) for v in values], dtype=str)


def _atomic_save_npy(path: Path, arr: np.ndarray) -> None:
    _check_dst_not_symlink(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            np.save(handle, arr, allow_pickle=False)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
        tmp_path = None
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def _atomic_save_npz(
    path: Path,
    payload: Mapping[str, np.ndarray],
    *,
    compressed: bool = False,
) -> None:
    _check_dst_not_symlink(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    for key, arr in payload.items():
        if arr.dtype == object:
            raise ValueError(f"Refusing to serialize object-dtype array for key {key!r}")
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            kwds: dict[str, Any] = dict(payload)
            if compressed:
                np.savez_compressed(handle, **kwds)
            else:
                np.savez(handle, **kwds)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
        tmp_path = None
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def _write_template_bed_gz(path: Path, intervals: Sequence[TemplateInterval]) -> None:
    _check_dst_not_symlink(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as raw_tmp:
            tmp_path = Path(raw_tmp.name)
            with gzip.GzipFile(fileobj=raw_tmp, mode="wb") as gz_handle:
                for iv in intervals:
                    line = f"{iv.chrom}\t{iv.start}\t{iv.end}\t{iv.name}\t0\t{iv.strand}\n"
                    gz_handle.write(line.encode("utf-8"))
            raw_tmp.flush()
            os.fsync(raw_tmp.fileno())
        os.replace(tmp_path, path)
        tmp_path = None
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def _write_yaml_atomic(path: Path, data: Mapping[str, Any]) -> None:
    _check_dst_not_symlink(path)
    text = yaml.safe_dump(dict(data), sort_keys=False)
    atomic_write_text(path, text)


def read_template_bed(path: Path) -> list[TemplateInterval]:
    """Read a 6-column BED[.gz] enforcing ascending `[start, end)` and `+` before `-`."""
    is_gz = _is_gzip_file(path)
    intervals: list[TemplateInterval] = []
    saw_minus = False
    last_end_by_chrom_strand: dict[tuple[str, str], int] = {}

    with _open_regular_nofollow(path) as raw_in:
        stream: BinaryIO | gzip.GzipFile = (
            gzip.GzipFile(fileobj=raw_in, mode="rb") if is_gz else raw_in
        )
        try:
            for line_no, raw_line in enumerate(stream, start=1):
                line = raw_line.decode("utf-8").rstrip("\r\n")
                stripped = line.strip()
                if (
                    not stripped
                    or stripped.startswith("#")
                    or stripped.startswith("track ")
                    or stripped.startswith("browser ")
                ):
                    continue
                parts = line.split("\t") if "\t" in line else stripped.split()
                if len(parts) != 6:
                    raise ValueError(
                        f"Expected 6-column BED in {path}:{line_no}, got {len(parts)} columns"
                    )
                chrom = parts[0].strip()
                if not chrom:
                    raise ValueError(f"Empty contig name in {path}:{line_no}")
                try:
                    start = int(parts[1])
                    end = int(parts[2])
                except ValueError as exc:
                    raise ValueError(
                        f"Invalid BED coordinates in {path}:{line_no}: {parts[1]!r}, {parts[2]!r}"
                    ) from exc
                if start < 0 or end <= start:
                    raise ValueError(
                        f"Invalid BED interval [{start}, {end}) in {path}:{line_no}"
                    )
                name = parts[3].strip() or "."
                raw_score = parts[4].strip()
                if raw_score in ("", "."):
                    score = 0.0
                else:
                    try:
                        score = float(raw_score)
                    except ValueError as exc:
                        raise ValueError(
                            f"Invalid BED score {raw_score!r} in {path}:{line_no}"
                        ) from exc
                strand = parts[5].strip()
                if strand not in ("+", "-"):
                    raise ValueError(
                        f"Invalid BED strand {strand!r} in {path}:{line_no}; expected '+' or '-'"
                    )

                if strand == "-":
                    saw_minus = True
                elif saw_minus:
                    raise ValueError(
                        f"All '+' intervals must precede '-' intervals in {path}:{line_no}"
                    )

                key = (strand, chrom)
                prev_end = last_end_by_chrom_strand.get(key)
                if prev_end is not None and start < prev_end:
                    raise ValueError(
                        f"Non-ascending or overlapping interval {chrom}:{start}-{end} ({strand}) "
                        f"after end={prev_end} in {path}:{line_no}"
                    )
                last_end_by_chrom_strand[key] = end
                intervals.append(
                    TemplateInterval(
                        chrom=chrom,
                        start=start,
                        end=end,
                        name=name,
                        score=score,
                        strand=strand,  # type: ignore[arg-type]
                    )
                )
        finally:
            if is_gz:
                stream.close()

    if not intervals:
        raise ValueError(f"Template BED contains no intervals: {path}")
    return intervals


def _infer_dtype_from_itemsize(itemsize: int, sample_bytes: bytes) -> np.dtype[Any]:
    if itemsize == 1:
        return np.dtype("B")
    if itemsize == 4:
        return np.dtype("<f4")
    if itemsize == 8:
        if sample_bytes:
            usable = len(sample_bytes) - (len(sample_bytes) % 8)
            if usable > 0:
                u = np.frombuffer(sample_bytes[:usable], dtype="<u8")
                # IEEE-754 positive/negative normal floats have |u| >= 2**52; small uint64
                # counts (1..2**52-1) appear as float64 subnormals when viewed as <f8.
                if bool(np.any((u > 0) & (u < (1 << 52)))):
                    return np.dtype("<Q")
        return np.dtype("<f8")
    raise ValueError(
        f"Cannot infer EPIC binary dtype from itemsize={itemsize}; expected 1, 4, or 8 bytes"
    )


def _finalize_inferred_8byte_dtype(out: np.ndarray) -> np.ndarray:
    """Reinterpret `<f8` buffer as `<Q` in-place if any entry is a non-zero `<Q` integer."""
    if out.dtype == np.dtype("<f8") and out.size > 0:
        u = out.view("<u8")
        if bool(np.any((u > 0) & (u < (1 << 52)))):
            return out.view("<Q")
    return out


def _normalize_binary_dtype(dtype: str) -> np.dtype[Any]:
    dt = np.dtype(dtype)
    if dt.itemsize not in (1, 4, 8):
        raise ValueError(f"Unsupported EPIC binary dtype {dtype!r}")
    if dt.itemsize > 1 and dt.byteorder not in ("<", "|"):
        dt = dt.newbyteorder("<")
    return dt


def read_epic_binary_track(path: Path, *, dtype: str | None = None) -> np.ndarray:
    """Read EPIC binary track (8-byte `<Q` count header + little-endian payload) in bounded RAM."""
    is_gz = _is_gzip_file(path)
    explicit_dt = _normalize_binary_dtype(dtype) if dtype is not None else None

    with _open_regular_nofollow(path) as raw_in:
        stream: BinaryIO | gzip.GzipFile = (
            gzip.GzipFile(fileobj=raw_in, mode="rb") if is_gz else raw_in
        )
        try:
            header = stream.read(8)
            if len(header) != 8:
                raise ValueError(f"Truncated EPIC binary header in {path}: got {len(header)} bytes")
            n = int(struct.unpack("<Q", header)[0])
            if n == 0:
                rem = stream.read(1)
                if rem:
                    raise ValueError(f"Unexpected trailing bytes after 0-count header in {path}")
                return np.empty(0, dtype=explicit_dt or np.dtype("<f4"))

            if explicit_dt is not None:
                out = np.empty(n, dtype=explicit_dt)
                expected_bytes = n * explicit_dt.itemsize
                mv = memoryview(out).cast("B")
                offset = 0
                while offset < expected_bytes:
                    to_read = min(_BIN_CHUNK_BYTES, expected_bytes - offset)
                    chunk = stream.read(to_read)
                    if not chunk:
                        raise ValueError(
                            f"Truncated EPIC binary payload in {path}: "
                            f"expected {expected_bytes} bytes, got {offset}"
                        )
                    mv[offset : offset + len(chunk)] = chunk
                    offset += len(chunk)
                if stream.read(1):
                    raise ValueError(
                        f"Trailing bytes beyond declared count {n} in {path}"
                    )
                return out

            # Auto-infer dtype
            if not is_gz:
                st = os.fstat(raw_in.fileno())
                payload_bytes = int(st.st_size) - 8
                if payload_bytes < 0 or payload_bytes % n != 0:
                    raise ValueError(
                        f"EPIC binary payload size {payload_bytes} incompatible with count={n} "
                        f"in {path}"
                    )
                itemsize = payload_bytes // n
                first_chunk = stream.read(min(_BIN_CHUNK_BYTES, payload_bytes))
                dt = (
                    np.dtype("<f8")
                    if itemsize == 8
                    else _infer_dtype_from_itemsize(itemsize, first_chunk)
                )
                out = np.empty(n, dtype=dt)
                mv = memoryview(out).cast("B")
                mv[: len(first_chunk)] = first_chunk
                offset = len(first_chunk)
                while offset < payload_bytes:
                    chunk = stream.read(min(_BIN_CHUNK_BYTES, payload_bytes - offset))
                    if not chunk:
                        raise ValueError(f"Unexpected EOF in {path}")
                    mv[offset : offset + len(chunk)] = chunk
                    offset += len(chunk)
                return _finalize_inferred_8byte_dtype(out) if itemsize == 8 else out

            # Gzipped with dtype=None: read up to 16 MB first; if EOF, single-pass!
            first = stream.read(_BIN_CHUNK_BYTES)
            more = stream.read(1)
            if not more:
                payload_bytes = len(first)
                if payload_bytes % n != 0:
                    raise ValueError(
                        f"EPIC binary payload size {payload_bytes} incompatible with count={n} "
                        f"in {path}"
                    )
                itemsize = payload_bytes // n
                dt = _infer_dtype_from_itemsize(itemsize, first)
                return np.frombuffer(first, dtype=dt).copy()

            # Larger .bin.gz: pass 1 counts bytes in bounded RAM; pass 2 fills output directly.
            payload_bytes = len(first) + len(more)
            while chunk := stream.read(_BIN_CHUNK_BYTES):
                payload_bytes += len(chunk)
            if payload_bytes % n != 0:
                raise ValueError(
                    f"EPIC binary payload size {payload_bytes} incompatible with count={n} "
                    f"in {path}"
                )
            itemsize = payload_bytes // n
            dt = np.dtype("<f8") if itemsize == 8 else _infer_dtype_from_itemsize(itemsize, first)
        finally:
            if is_gz:
                stream.close()

    # Pass 2 for large .bin.gz when dtype was inferred
    with _open_regular_nofollow(path) as raw_in2:
        gz2 = gzip.GzipFile(fileobj=raw_in2, mode="rb")
        try:
            _ = gz2.read(8)
            out = np.empty(n, dtype=dt)
            mv = memoryview(out).cast("B")
            offset = 0
            while offset < payload_bytes:
                chunk = gz2.read(min(_BIN_CHUNK_BYTES, payload_bytes - offset))
                if not chunk:
                    raise ValueError(f"Unexpected EOF on pass 2 of {path}")
                mv[offset : offset + len(chunk)] = chunk
                offset += len(chunk)
            if gz2.read(1):
                raise ValueError(f"Trailing bytes beyond declared count {n} in {path}")
            return _finalize_inferred_8byte_dtype(out) if itemsize == 8 else out
        finally:
            gz2.close()


def _stream_text_values(
    path: Path,
    *,
    expected_length: int | None = None,
    kept_spans: Sequence[tuple[int, int]] | None = None,
    total_full_positions: int | None = None,
) -> np.ndarray:
    is_gz = _is_gzip_file(path)

    def _parse_batch(lines: list[bytes]) -> np.ndarray:
        vals: list[float] = []
        for raw_line in lines:
            tok = raw_line.strip()
            if not tok:
                continue
            vals.append(float(tok))
        return np.asarray(vals, dtype=np.float32)

    with _open_regular_nofollow(path) as raw_in:
        stream: BinaryIO | gzip.GzipFile = (
            gzip.GzipFile(fileobj=raw_in, mode="rb") if is_gz else raw_in
        )
        try:
            if kept_spans is not None and total_full_positions is not None:
                kept_len = sum(e - s for s, e in kept_spans)
                out = np.empty(kept_len, dtype=np.float32)
                span_idx = 0
                out_pos = 0
                full_pos = 0
                while True:
                    batch = list(itertools.islice(stream, _TEXT_CHUNK_LINES))
                    if not batch:
                        break
                    arr = _parse_batch(batch)
                    chunk_start = full_pos
                    chunk_end = full_pos + len(arr)
                    full_pos = chunk_end
                    while span_idx < len(kept_spans):
                        s, e = kept_spans[span_idx]
                        if e <= chunk_start:
                            span_idx += 1
                            continue
                        if s >= chunk_end:
                            break
                        ov_s = max(s, chunk_start)
                        ov_e = min(e, chunk_end)
                        n_take = ov_e - ov_s
                        out[out_pos : out_pos + n_take] = arr[
                            ov_s - chunk_start : ov_e - chunk_start
                        ]
                        out_pos += n_take
                        if ov_e == e:
                            span_idx += 1
                        else:
                            break
                if full_pos != total_full_positions:
                    raise ValueError(
                        f"Track length mismatch in {path}: expected {total_full_positions}, "
                        f"got {full_pos}"
                    )
                return out

            if expected_length is not None:
                out = np.empty(expected_length, dtype=np.float32)
                pos = 0
                while True:
                    batch = list(itertools.islice(stream, _TEXT_CHUNK_LINES))
                    if not batch:
                        break
                    arr = _parse_batch(batch)
                    if pos + len(arr) > expected_length:
                        raise ValueError(
                            f"Track length in {path} exceeds expected {expected_length}"
                        )
                    out[pos : pos + len(arr)] = arr
                    pos += len(arr)
                if pos != expected_length:
                    raise ValueError(
                        f"Track length mismatch in {path}: expected {expected_length}, got {pos}"
                    )
                return out

            chunks: list[np.ndarray] = []
            while True:
                batch = list(itertools.islice(stream, _TEXT_CHUNK_LINES))
                if not batch:
                    break
                arr = _parse_batch(batch)
                if arr.size > 0:
                    chunks.append(arr)
            return np.concatenate(chunks) if chunks else np.empty(0, dtype=np.float32)
        finally:
            if is_gz:
                stream.close()


def read_epic_mask(path: Path) -> np.ndarray:
    """Read an EPIC mask file (`1`=include, `0`=exclude) into a boolean 1D array."""
    suffixes = [s.lower() for s in path.suffixes]
    if ".bin" in suffixes:
        raw = read_epic_binary_track(path)
        if raw.size > 0 and not np.all((raw == 0) | (raw == 1)):
            raise ValueError(f"Mask values in {path} must be 0 or 1")
        return raw != 0

    if suffixes and suffixes[-1] == ".npy":
        with _open_regular_nofollow(path) as handle:
            arr = np.load(handle, allow_pickle=False)
        if arr.ndim != 1:
            raise ValueError(f"Expected 1D mask array in {path}, got shape {arr.shape}")
        if arr.dtype == np.bool_:
            return arr
        if arr.size > 0 and not np.all((arr == 0) | (arr == 1)):
            raise ValueError(f"Mask values in {path} must be 0 or 1")
        return arr != 0

    is_gz = _is_gzip_file(path)
    chunks: list[np.ndarray] = []
    with _open_regular_nofollow(path) as raw_in:
        stream: BinaryIO | gzip.GzipFile = (
            gzip.GzipFile(fileobj=raw_in, mode="rb") if is_gz else raw_in
        )
        try:
            while True:
                batch = list(itertools.islice(stream, _TEXT_CHUNK_LINES))
                if not batch:
                    break
                parsed: list[bool] = []
                for raw_line in batch:
                    tok = raw_line.strip()
                    if not tok:
                        continue
                    if tok == b"1":
                        parsed.append(True)
                    elif tok == b"0":
                        parsed.append(False)
                    else:
                        raise ValueError(
                            f"Invalid EPIC mask token {tok.decode('utf-8', 'replace')!r} "
                            f"in {path}; expected '0' or '1'"
                        )
                if parsed:
                    chunks.append(np.asarray(parsed, dtype=np.bool_))
        finally:
            if is_gz:
                stream.close()
    return np.concatenate(chunks) if chunks else np.empty(0, dtype=np.bool_)


def _build_interval_lookup(
    intervals: Sequence[TemplateInterval],
) -> tuple[dict[tuple[str, str], tuple[list[int], list[int], list[int]]], int]:
    """Build per-`(strand, chrom)` `(starts, ends, out_offsets)` lookup for RLE/bedGraph."""
    by_key: dict[tuple[str, str], tuple[list[int], list[int], list[int]]] = defaultdict(
        lambda: ([], [], [])
    )
    offset = 0
    for iv in intervals:
        starts, ends, offsets = by_key[(iv.strand, iv.chrom)]
        starts.append(iv.start)
        ends.append(iv.end)
        offsets.append(offset)
        offset += iv.length
    return dict(by_key), offset


def _project_interval_value(
    out: np.ndarray,
    lookup: Mapping[tuple[str, str], tuple[list[int], list[int], list[int]]],
    *,
    chrom: str,
    strand: str,
    r_start: int,
    r_end: int,
    val: float,
) -> None:
    entry = lookup.get((strand, chrom))
    if entry is None:
        return
    t_starts, t_ends, t_offsets = entry
    idx = bisect_right(t_ends, r_start)
    while idx < len(t_starts) and t_starts[idx] < r_end:
        ov_s = max(r_start, t_starts[idx])
        ov_e = min(r_end, t_ends[idx])
        if ov_e > ov_s:
            base = t_offsets[idx]
            out[base + (ov_s - t_starts[idx]) : base + (ov_e - t_starts[idx])] = np.float32(val)
        idx += 1


def _read_rle_bed_onto_template(path: Path, intervals: Sequence[TemplateInterval]) -> np.ndarray:
    lookup, total_len = _build_interval_lookup(intervals)
    out = np.zeros(total_len, dtype=np.float32)
    is_gz = _is_gzip_file(path)

    with _open_regular_nofollow(path) as raw_in:
        stream: BinaryIO | gzip.GzipFile = (
            gzip.GzipFile(fileobj=raw_in, mode="rb") if is_gz else raw_in
        )
        try:
            for line_no, raw_line in enumerate(stream, start=1):
                line = raw_line.decode("utf-8").strip()
                if (
                    not line
                    or line.startswith("#")
                    or line.startswith("track ")
                    or line.startswith("browser ")
                ):
                    continue
                parts = line.split("\t") if "\t" in line else line.split()
                if len(parts) < 6:
                    raise ValueError(f"Expected 6-column RLE BED in {path}:{line_no}")
                chrom = parts[0]
                r_start = int(parts[1])
                r_end = int(parts[2])
                val = float(parts[4])
                strand = parts[5]
                if not math.isfinite(val):
                    raise ValueError(f"Non-finite score in RLE BED {path}:{line_no}")
                if strand not in ("+", "-"):
                    raise ValueError(f"Invalid strand {strand!r} in RLE BED {path}:{line_no}")
                _project_interval_value(
                    out, lookup, chrom=chrom, strand=strand, r_start=r_start, r_end=r_end, val=val
                )
        finally:
            if is_gz:
                stream.close()
    return out


def _apply_sign_mode(
    arr: np.ndarray,
    *,
    path: Path,
    sign_mode: Literal["auto", "nonnegative", "negate"],
) -> tuple[np.ndarray, bool]:
    if arr.size == 0:
        return arr.astype(np.float32, copy=False), sign_mode == "negate"
    min_val = float(np.min(arr))
    max_val = float(np.max(arr))
    if sign_mode == "nonnegative":
        if min_val < 0.0:
            raise ValueError(
                f"Track {path} contains negative values (min={min_val}) "
                "with sign_mode='nonnegative'"
            )
        return arr.astype(np.float32, copy=False), False
    if sign_mode == "negate":
        if max_val > 0.0:
            raise ValueError(
                f"Track {path} contains positive values (max={max_val}) with sign_mode='negate'"
            )
        return np.where(arr == 0.0, np.float32(0.0), -arr).astype(np.float32, copy=False), True
    if sign_mode == "auto":
        if min_val < 0.0 and max_val > 0.0:
            raise ValueError(
                f"Mixed-sign values in track {path} (min={min_val}, max={max_val}); "
                "cannot infer sign_mode='auto'"
            )
        if min_val < 0.0:
            return np.abs(arr).astype(np.float32, copy=False), True
        return arr.astype(np.float32, copy=False), False
    raise ValueError(f"Unsupported sign_mode {sign_mode!r}")


def _read_bedgraph_onto_strand(
    path: Path,
    intervals: Sequence[TemplateInterval],
    *,
    strand: Literal["+", "-"],
    sign_mode: Literal["auto", "nonnegative", "negate"],
) -> tuple[np.ndarray, bool]:
    lookup, total_len = _build_interval_lookup(intervals)
    out = np.zeros(total_len, dtype=np.float32)
    is_gz = _is_gzip_file(path)
    with _open_regular_nofollow(path) as raw_in:
        stream: BinaryIO | gzip.GzipFile = (
            gzip.GzipFile(fileobj=raw_in, mode="rb") if is_gz else raw_in
        )
        try:
            for line_no, raw_line in enumerate(stream, start=1):
                line = raw_line.decode("utf-8").strip()
                if (
                    not line
                    or line.startswith("#")
                    or line.startswith("track ")
                    or line.startswith("browser ")
                ):
                    continue
                parts = line.split("\t") if "\t" in line else line.split()
                if len(parts) < 4:
                    raise ValueError(f"Expected 4-column bedGraph in {path}:{line_no}")
                chrom = parts[0]
                r_start = int(parts[1])
                r_end = int(parts[2])
                val = float(parts[3])
                if not math.isfinite(val):
                    raise ValueError(f"Non-finite value in bedGraph {path}:{line_no}")
                _project_interval_value(
                    out, lookup, chrom=chrom, strand=strand, r_start=r_start, r_end=r_end, val=val
                )
        finally:
            if is_gz:
                stream.close()
    return _apply_sign_mode(out, path=path, sign_mode=sign_mode)


def _slice_kept_spans(arr: np.ndarray, kept_spans: Sequence[tuple[int, int]]) -> np.ndarray:
    if not kept_spans:
        return np.empty(0, dtype=arr.dtype)
    parts = [arr[s:e] for s, e in kept_spans]
    return np.concatenate(parts) if len(parts) > 1 else parts[0].copy()


def _read_flat_track(
    path: Path,
    *,
    total_full_positions: int,
    kept_spans: Sequence[tuple[int, int]] | None,
    bin_dtype: str | None = None,
) -> np.ndarray:
    suffixes = [s.lower() for s in path.suffixes]
    if ".bin" in suffixes:
        raw = read_epic_binary_track(path, dtype=bin_dtype)
        if len(raw) != total_full_positions:
            raise ValueError(
                f"Binary track length mismatch in {path}: expected {total_full_positions}, "
                f"got {len(raw)}"
            )
        arr = _slice_kept_spans(raw, kept_spans) if kept_spans is not None else raw
        out = arr.astype(np.float32, copy=False)
    elif suffixes and suffixes[-1] == ".npy":
        with _open_regular_nofollow(path) as handle:
            raw = np.load(handle, allow_pickle=False)
        if raw.ndim != 1:
            raise ValueError(f"Expected 1D array in {path}, got shape {raw.shape}")
        if len(raw) != total_full_positions:
            raise ValueError(
                f"Track length mismatch in {path}: expected {total_full_positions}, got {len(raw)}"
            )
        arr = _slice_kept_spans(raw, kept_spans) if kept_spans is not None else raw
        out = arr.astype(np.float32, copy=False)
    else:
        out = _stream_text_values(
            path,
            expected_length=total_full_positions if kept_spans is None else None,
            kept_spans=kept_spans,
            total_full_positions=total_full_positions,
        )

    if not np.isfinite(out).all():
        raise ValueError(f"Non-finite values in track {path}")
    return out


def _read_stranded_track(
    path: Path,
    strand_intervals: Sequence[TemplateInterval],
    *,
    strand: Literal["+", "-"],
    sign_mode: Literal["auto", "nonnegative", "negate"],
    bin_dtype: str | None = None,
) -> tuple[np.ndarray, bool]:
    suffixes = [s.lower() for s in path.suffixes]
    last = suffixes[-1] if suffixes else ""
    prev = suffixes[-2] if len(suffixes) >= 2 else ""

    if last in (".bw", ".bigwig", ".fw"):
        coords = [(iv.chrom, iv.start, iv.end) for iv in strand_intervals]
        return read_bigwig_intervals(path, coords, sign_mode=sign_mode)

    if last == ".bedgraph" or (last == ".gz" and prev == ".bedgraph"):
        return _read_bedgraph_onto_strand(
            path, strand_intervals, strand=strand, sign_mode=sign_mode
        )

    expected_len = sum(iv.length for iv in strand_intervals)
    arr = _read_flat_track(
        path,
        total_full_positions=expected_len,
        kept_spans=None,
        bin_dtype=bin_dtype,
    )
    return _apply_sign_mode(arr, path=path, sign_mode=sign_mode)


def _read_mask_with_spans(
    path: Path,
    *,
    total_full_positions: int,
    kept_spans: Sequence[tuple[int, int]] | None,
) -> np.ndarray:
    mask = read_epic_mask(path)
    if len(mask) != total_full_positions:
        raise ValueError(
            f"Mask length mismatch in {path}: expected {total_full_positions}, got {len(mask)}"
        )
    if kept_spans is not None:
        return _slice_kept_spans(mask, kept_spans)
    return mask


def _find_first_existing(candidates: Sequence[Path]) -> Path | None:
    for cand in candidates:
        if os.path.islink(cand):
            raise SymlinkViolationError(f"Symlink disallowed at {cand}")
        if cand.is_file():
            return cand
    return None


def _resolve_epic_archive_source(
    archive_dir: Path,
    *,
    role: Literal["train", "val", "ood"],
    config: Seq2InitiationConfig,
) -> list[_SpeciesSource]:
    assert_no_symlinks(archive_dir)
    genome_fasta = _find_first_existing(
        [
            archive_dir / "genome" / "genome.fa.gz",
            archive_dir / "genome" / "genome.fa",
            archive_dir / "genome.fa.gz",
            archive_dir / "genome.fa",
        ]
    )
    if genome_fasta is None:
        raise FileNotFoundError(f"Missing genome FASTA in EPIC archive {archive_dir}")

    split_tag = "train" if role == "train" else "test"
    template_bed = _find_first_existing(
        [
            archive_dir / "for_participants" / f"template.{split_tag}.bed.gz",
            archive_dir / "for_participants" / f"template.{split_tag}.bed",
        ]
    )
    if template_bed is None:
        raise FileNotFoundError(
            f"Missing template.{split_tag}.bed[.gz] in EPIC archive {archive_dir}"
        )

    intervals = read_template_bed(template_bed)
    total_pos = sum(iv.length for iv in intervals)

    if role == "train":
        target_file = _find_first_existing(
            [
                archive_dir / "for_participants" / "csRNA-train.bin.gz",
                archive_dir / "for_participants" / "csRNA-train.txt.gz",
                archive_dir / "for_participants" / "csRNA-train.bin",
                archive_dir / "for_participants" / "csRNA-train.txt",
            ]
        )
    else:
        target_file = _find_first_existing(
            [
                archive_dir / "ground_truth" / "csRNA-test.bin.gz",
                archive_dir / "ground_truth" / "csRNA-test.txt.gz",
                archive_dir / "ground_truth" / "csRNA-test.bin",
                archive_dir / "ground_truth" / "csRNA-test.txt",
            ]
        )
    if target_file is None:
        raise FileNotFoundError(f"Missing {role} csRNA track in EPIC archive {archive_dir}")

    targets = _read_flat_track(target_file, total_full_positions=total_pos, kept_spans=None)
    if (targets < 0.0).any() and config.requires_unit_interval():
        raise ValueError(f"Negative values in EPIC target track {target_file}")

    srna_control: np.ndarray | None = None
    rep1: np.ndarray | None = None
    rep2: np.ndarray | None = None
    mask1: np.ndarray | None = None
    mask2: np.ndarray | None = None

    if role == "train":
        srna_file = _find_first_existing(
            [
                archive_dir / "for_participants" / "rnaseq-train.txt.gz",
                archive_dir / "for_participants" / "rnaseq-train.bin.gz",
                archive_dir / "for_participants" / "srna-train.txt.gz",
                archive_dir / "for_participants" / "srna-train.bin.gz",
            ]
        )
        if srna_file is not None:
            srna_control = _read_flat_track(
                srna_file, total_full_positions=total_pos, kept_spans=None
            )
        r1_matches = sorted((archive_dir / "for_participants").glob("*-r1-train.bed*"))
        if r1_matches:
            assert_no_symlinks(r1_matches[0])
            rep1 = _read_rle_bed_onto_template(r1_matches[0], intervals)
        r2_matches = sorted((archive_dir / "for_participants").glob("*-r2-train.bed*"))
        if r2_matches:
            assert_no_symlinks(r2_matches[0])
            rep2 = _read_rle_bed_onto_template(r2_matches[0], intervals)
    else:
        mask1_file = _find_first_existing(
            [
                archive_dir / "scoring" / "mask1-test.txt.gz",
                archive_dir / "scoring" / "mask1-test.bin.gz",
                archive_dir / "scoring" / "mask1-test.txt",
                archive_dir / "scoring" / "mask1-test.bin",
            ]
        )
        if mask1_file is not None:
            mask1 = _read_mask_with_spans(
                mask1_file, total_full_positions=total_pos, kept_spans=None
            )
        mask2_file = _find_first_existing(
            [
                archive_dir / "scoring" / "mask2-test.txt.gz",
                archive_dir / "scoring" / "mask2-test.bin.gz",
                archive_dir / "scoring" / "mask2-test.txt",
                archive_dir / "scoring" / "mask2-test.bin",
            ]
        )
        if mask2_file is not None:
            mask2 = _read_mask_with_spans(
                mask2_file, total_full_positions=total_pos, kept_spans=None
            )

    return [
        _SpeciesSource(
            species=archive_dir.name,
            assembly=archive_dir.name,
            genome_fasta=genome_fasta,
            intervals=intervals,
            targets=targets,
            track_names=["initiation"],
            is_multitrack=False,
            species_explicit=False,
            srna_control=srna_control,
            rep1=rep1,
            rep2=rep2,
            mask1=mask1,
            mask2=mask2,
        )
    ]


def _resolve_rel_path(base_dir: Path, raw_path: str | Path) -> Path:
    p = Path(raw_path).expanduser()
    resolved = p if p.is_absolute() else (base_dir / p)
    assert_no_symlinks(resolved)
    return resolved


def _load_yaml_mapping(path: Path) -> dict[str, Any]:
    with _open_regular_nofollow(path) as handle:
        loaded = yaml.safe_load(handle)
    if not isinstance(loaded, dict):
        raise ValueError(f"Expected YAML mapping in {path}, got {type(loaded).__name__}")
    return dict(loaded)


def _resolve_manifest_source(
    manifest_path: Path | None,
    *,
    role: Literal["train", "val", "ood"],
    config: Seq2InitiationConfig,
    spec_override: Mapping[str, Any] | None = None,
    base_dir: Path | None = None,
) -> list[_SpeciesSource]:
    if spec_override is not None:
        spec = dict(spec_override)
        root_dir = base_dir if base_dir is not None else Path.cwd()
    elif manifest_path is not None:
        spec = _load_yaml_mapping(manifest_path)
        root_dir = manifest_path.parent
    else:
        raise ValueError("Either manifest_path or spec_override must be provided")

    genome_fasta = _resolve_rel_path(root_dir, str(spec["genome_fasta"]))
    template_bed = _resolve_rel_path(root_dir, str(spec["template_bed"]))
    raw_species = spec.get("species")
    if isinstance(raw_species, str) and raw_species.strip():
        species_explicit = True
        species = raw_species.strip()
    else:
        species_explicit = False
        species = manifest_path.stem if manifest_path else "unknown"
    assembly = str(spec.get("assembly") or species)
    bin_dtype = str(spec["bin_dtype"]) if spec.get("bin_dtype") is not None else None
    raw_sign = spec.get("minus_track_sign", config.minus_track_sign)
    if raw_sign not in ("auto", "nonnegative", "negate"):
        raise ValueError(f"Invalid minus_track_sign {raw_sign!r}")
    sign_mode: Literal["auto", "nonnegative", "negate"] = raw_sign

    full_intervals = read_template_bed(template_bed)
    total_full_pos = sum(iv.length for iv in full_intervals)

    contigs_filter = spec.get("contigs")
    kept_spans: list[tuple[int, int]] | None = None
    if contigs_filter is not None:
        keep_set = {str(c) for c in contigs_filter}
        intervals: list[TemplateInterval] = []
        spans: list[tuple[int, int]] = []
        cursor = 0
        for iv in full_intervals:
            iv_end = cursor + iv.length
            if iv.chrom in keep_set:
                intervals.append(iv)
                if spans and spans[-1][1] == cursor:
                    spans[-1] = (spans[-1][0], iv_end)
                else:
                    spans.append((cursor, iv_end))
            cursor = iv_end
        if not intervals:
            raise ValueError(f"Contig filter {sorted(keep_set)} matched 0 template intervals")
        kept_spans = spans
    else:
        intervals = full_intervals

    plus_intervals = [iv for iv in intervals if iv.strand == "+"]
    minus_intervals = [iv for iv in intervals if iv.strand == "-"]
    abs_applied_any = False

    def _load_one_track_spec(tr_spec: Mapping[str, Any]) -> tuple[np.ndarray, bool]:
        if "csrna_track" in tr_spec:
            t_path = _resolve_rel_path(root_dir, str(tr_spec["csrna_track"]))
            return (
                _read_flat_track(
                    t_path,
                    total_full_positions=total_full_pos,
                    kept_spans=kept_spans,
                    bin_dtype=bin_dtype,
                ),
                False,
            )
        if "plus_track" in tr_spec or "plus" in tr_spec:
            p_raw = tr_spec.get("plus_track", tr_spec.get("plus"))
            m_raw = tr_spec.get("minus_track", tr_spec.get("minus"))
            if p_raw is None or m_raw is None:
                raise ValueError("Stranded track spec requires both plus and minus tracks")
            p_path = _resolve_rel_path(root_dir, str(p_raw))
            m_path = _resolve_rel_path(root_dir, str(m_raw))
            tr_sign = tr_spec.get("minus_track_sign", sign_mode)
            if tr_sign not in ("auto", "nonnegative", "negate"):
                raise ValueError(f"Invalid minus_track_sign {tr_sign!r}")
            plus_arr, _ = _read_stranded_track(
                p_path,
                plus_intervals,
                strand="+",
                sign_mode="nonnegative",
                bin_dtype=bin_dtype,
            )
            minus_arr, m_abs = _read_stranded_track(
                m_path,
                minus_intervals,
                strand="-",
                sign_mode=tr_sign,
                bin_dtype=bin_dtype,
            )
            return np.concatenate([plus_arr, minus_arr]), m_abs
        raise ValueError(
            "Manifest must define 'csrna_track', 'plus_track'+'minus_track', or 'tracks'"
        )

    if "tracks" in spec and spec["tracks"] is not None:
        raw_tracks = spec["tracks"]
        if not isinstance(raw_tracks, list) or not raw_tracks:
            raise ValueError("'tracks' in manifest must be a non-empty list")
        track_arrays: list[np.ndarray] = []
        track_names: list[str] = []
        for i, entry in enumerate(raw_tracks):
            if not isinstance(entry, Mapping):
                raise ValueError(f"Track entry {i} must be a mapping")
            arr, m_abs = _load_one_track_spec(entry)
            abs_applied_any = abs_applied_any or m_abs
            track_arrays.append(arr)
            track_names.append(str(entry.get("name") or f"track_{i}"))
        targets = np.stack(track_arrays, axis=0).astype(np.float32, copy=False)
        is_multitrack = True
    else:
        targets, m_abs = _load_one_track_spec(spec)
        abs_applied_any = abs_applied_any or m_abs
        track_names = [str(spec.get("track_name") or "initiation")]
        is_multitrack = False

    srna_control: np.ndarray | None = None
    rep1: np.ndarray | None = None
    rep2: np.ndarray | None = None
    mask1: np.ndarray | None = None
    mask2: np.ndarray | None = None

    if role == "train":
        srna_raw = spec.get("srna_track") or spec.get("rnaseq_track")
        if srna_raw is not None:
            srna_control = _read_flat_track(
                _resolve_rel_path(root_dir, str(srna_raw)),
                total_full_positions=total_full_pos,
                kept_spans=kept_spans,
                bin_dtype=bin_dtype,
            )
        if spec.get("rep1_track") is not None:
            rep1_path = _resolve_rel_path(root_dir, str(spec["rep1_track"]))
            if ".bed" in [s.lower() for s in rep1_path.suffixes]:
                rep1 = _read_rle_bed_onto_template(rep1_path, intervals)
            else:
                rep1 = _read_flat_track(
                    rep1_path,
                    total_full_positions=total_full_pos,
                    kept_spans=kept_spans,
                    bin_dtype=bin_dtype,
                )
        if spec.get("rep2_track") is not None:
            rep2_path = _resolve_rel_path(root_dir, str(spec["rep2_track"]))
            if ".bed" in [s.lower() for s in rep2_path.suffixes]:
                rep2 = _read_rle_bed_onto_template(rep2_path, intervals)
            else:
                rep2 = _read_flat_track(
                    rep2_path,
                    total_full_positions=total_full_pos,
                    kept_spans=kept_spans,
                    bin_dtype=bin_dtype,
                )

    # Masks: loaded for train (kept in public_dir) or val/ood (kept ONLY in sealed labels)
    if spec.get("mask1_track") is not None:
        mask1 = _read_mask_with_spans(
            _resolve_rel_path(root_dir, str(spec["mask1_track"])),
            total_full_positions=total_full_pos,
            kept_spans=kept_spans,
        )
    if spec.get("mask2_track") is not None:
        mask2 = _read_mask_with_spans(
            _resolve_rel_path(root_dir, str(spec["mask2_track"])),
            total_full_positions=total_full_pos,
            kept_spans=kept_spans,
        )

    return [
        _SpeciesSource(
            species=species,
            assembly=assembly,
            genome_fasta=genome_fasta,
            intervals=intervals,
            targets=targets,
            track_names=track_names,
            is_multitrack=is_multitrack,
            species_explicit=species_explicit,
            minus_track_abs_applied=abs_applied_any,
            srna_control=srna_control,
            rep1=rep1,
            rep2=rep2,
            mask1=mask1,
            mask2=mask2,
        )
    ]


def _resolve_multi_species_source(
    multi_path: Path,
    *,
    role: Literal["train", "val", "ood"],
    config: Seq2InitiationConfig,
) -> list[_SpeciesSource]:
    doc = _load_yaml_mapping(multi_path)
    entries = doc.get("species")
    if not isinstance(entries, list) or not entries:
        raise ValueError(f"Multi-species manifest {multi_path} requires non-empty 'species' list")
    sources: list[_SpeciesSource] = []
    seen_species: set[str] = set()
    for idx, entry in enumerate(entries):
        if isinstance(entry, str):
            sub_path = _resolve_rel_path(multi_path.parent, entry)
            resolved = _resolve_manifest_source(sub_path, role=role, config=config)
        elif isinstance(entry, Mapping):
            resolved = _resolve_manifest_source(
                None, role=role, config=config, spec_override=entry, base_dir=multi_path.parent
            )
        else:
            raise ValueError(f"Invalid species entry at index {idx} in {multi_path}")
        for src in resolved:
            if src.species in seen_species:
                raise ValueError(f"Duplicate species {src.species!r} in {multi_path}")
            seen_species.add(src.species)
            sources.append(src)
    return sources


def _detect_input_format(path: Path, explicit: str) -> str:
    assert_no_symlinks(path)
    if explicit != "auto":
        return explicit
    if not path.exists():
        raise FileNotFoundError(f"Dataset path not found: {path}")
    if path.is_dir():
        return "epic_archive"
    suffixes = [s.lower() for s in path.suffixes]
    last = suffixes[-1] if suffixes else ""
    if last in (".npz", ".h5", ".hdf5"):
        return "windowed"
    if last in (".yaml", ".yml"):
        if ".multi." in path.name.lower():
            return "multi_species"
        doc = _load_yaml_mapping(path)
        if isinstance(doc.get("species"), list):
            return "multi_species"
        return "manifest"
    raise ValueError(f"Cannot infer seq2initiation input format for {path}")


def _decode_str_array(raw: Any) -> list[str]:
    out: list[str] = []
    for item in np.asarray(raw).tolist():
        if isinstance(item, (bytes, np.bytes_)):
            out.append(bytes(item).decode("utf-8"))
        elif item is None:
            out.append("")
        else:
            out.append(str(item))
    return out


def _load_raw_array_mapping(path: Path) -> dict[str, np.ndarray]:
    suffix = path.suffix.lower()
    if suffix == ".npz":
        with _open_regular_nofollow(path) as handle, np.load(handle, allow_pickle=False) as zf:
            return {k: np.asarray(zf[k]) for k in zf.files}
    if suffix in (".h5", ".hdf5"):
        assert_no_symlinks(path)
        with _open_regular_nofollow(path):
            pass
        arrays: dict[str, np.ndarray] = {}
        with h5py.File(path, "r") as handle:
            group: h5py.Group = handle
            top_ds = [k for k, v in handle.items() if isinstance(v, h5py.Dataset)]
            top_grp = [k for k, v in handle.items() if isinstance(v, h5py.Group)]
            if not top_ds and len(top_grp) == 1:
                sub = handle[top_grp[0]]
                if isinstance(sub, h5py.Group):
                    group = sub
            for key, item in group.items():
                if isinstance(item, h5py.Dataset):
                    arrays[key] = np.asarray(item[...])
        return arrays
    raise ValueError(f"Unsupported windowed file format {path}")


def _load_windowed_dataset(
    path: Path,
    *,
    prefix: str,
    include_auxiliaries: bool,
) -> _WindowedData:
    raw = _load_raw_array_mapping(path)
    if "sequences" not in raw:
        raise ValueError(f"Windowed dataset {path} missing required 'sequences' array")
    if "targets" not in raw:
        raise ValueError(f"Windowed dataset {path} missing required 'targets' array")

    seqs_raw = _decode_str_array(raw["sequences"])
    if not seqs_raw:
        raise ValueError(f"Windowed dataset {path} has 0 sequences")
    sequences = [s.strip() for s in seqs_raw]
    if any(not s for s in sequences):
        raise ValueError(f"Windowed dataset {path} contains empty sequences")

    targets = np.asarray(raw["targets"], dtype=np.float32)
    if targets.ndim == 3:
        is_multitrack = False
        n_rows, n_strands, seq_len = targets.shape
        n_tracks = 1
    elif targets.ndim == 4:
        is_multitrack = True
        n_rows, n_tracks, n_strands, seq_len = targets.shape
    else:
        raise ValueError(
            f"Expected targets shape (N, 2, L) or (N, T, 2, L) in {path}, got {targets.shape}"
        )
    if n_strands != 2:
        raise ValueError(f"Expected 2 strands in targets of {path}, got {n_strands}")
    if n_rows != len(sequences):
        raise ValueError(
            f"Mismatched row count in {path}: sequences={len(sequences)}, targets={n_rows}"
        )
    if any(len(s) != seq_len for s in sequences):
        raise ValueError(f"All sequences in {path} must have length {seq_len}")
    if not np.isfinite(targets).all():
        raise ValueError(f"Targets in {path} contain non-finite values")

    if "row_id" in raw:
        row_ids = [s.strip() for s in _decode_str_array(raw["row_id"])]
        if len(row_ids) != n_rows or any(not rid for rid in row_ids):
            raise ValueError(f"Invalid 'row_id' array in {path}")
        if len(set(row_ids)) != len(row_ids):
            raise ValueError(f"Duplicate 'row_id' entries in {path}")
    else:
        row_ids = [f"{prefix}_{i}" for i in range(n_rows)]

    if "track_names" in raw:
        track_names = [s.strip() for s in _decode_str_array(raw["track_names"])]
        if len(track_names) != n_tracks:
            raise ValueError(
                f"track_names length {len(track_names)} != n_tracks {n_tracks} in {path}"
            )
    elif is_multitrack:
        track_names = [f"track_{t}" for t in range(n_tracks)]
    else:
        track_names = ["initiation"]

    metadata_arrays: dict[str, np.ndarray] = {}
    for key in _WINDOWED_META_KEYS:
        src_key = (
            "chroms"
            if (key == "contigs" and "contigs" not in raw and "chroms" in raw)
            else key
        )
        if src_key not in raw:
            continue
        arr = raw[src_key]
        if arr.ndim == 0 and key == "species":
            sp_val = _decode_str_array(arr.reshape(1))[0]
            metadata_arrays[key] = _as_unicode_array([sp_val] * n_rows)
            continue
        if len(arr) != n_rows:
            raise ValueError(f"Metadata array {src_key!r} length {len(arr)} != {n_rows} in {path}")
        if arr.dtype.kind in ("S", "O", "U"):
            metadata_arrays[key] = _as_unicode_array(_decode_str_array(arr))
        else:
            metadata_arrays[key] = arr

    auxiliaries: dict[str, np.ndarray] = {}
    for aux_key in _AUXILIARY_KEYS:
        if aux_key not in raw:
            continue
        if not include_auxiliaries and aux_key not in ("mask1", "mask2"):
            continue
        aux_arr = np.asarray(raw[aux_key])
        if aux_arr.shape[0] != n_rows:
            raise ValueError(
                f"Auxiliary {aux_key!r} leading dimension {aux_arr.shape[0]} != {n_rows} in {path}"
            )
        if aux_key in ("mask1", "mask2"):
            aux_arr = aux_arr.astype(bool)
        else:
            aux_arr = aux_arr.astype(np.float32, copy=False)
        auxiliaries[aux_key] = aux_arr

    return _WindowedData(
        row_id=row_ids,
        sequences=sequences,
        targets=targets,
        track_names=track_names,
        is_multitrack=is_multitrack,
        metadata_arrays=metadata_arrays,
        auxiliaries=auxiliaries,
    )


def _compute_windowed_seq_masks(sequences: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
    n_rows = len(sequences)
    seq_len = len(sequences[0])
    n_mask = np.zeros((n_rows, 2, seq_len), dtype=np.bool_)
    soft_mask = np.zeros((n_rows, 2, seq_len), dtype=np.bool_)
    for i, seq in enumerate(sequences):
        arr = np.frombuffer(seq.encode("ascii"), dtype=np.uint8)
        row_n = (arr == ord("N")) | (arr == ord("n"))
        row_soft = (arr >= ord("a")) & (arr <= ord("z"))
        n_mask[i, 0, :] = row_n
        n_mask[i, 1, :] = row_n
        soft_mask[i, 0, :] = row_soft
        soft_mask[i, 1, :] = row_soft
    return n_mask, soft_mask


def _slice_windowed_dict(
    data: _WindowedData,
    perm: np.ndarray,
    *,
    include_targets: bool,
    include_auxiliaries: bool,
    rc_sequences: bool = False,
) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {
        "row_id": _as_unicode_array([data.row_id[int(i)] for i in perm]),
        "sequences": _as_unicode_array(
            [
                reverse_complement_preserve_case(data.sequences[int(i)])
                if rc_sequences
                else data.sequences[int(i)]
                for i in perm
            ]
        ),
        "track_names": _as_unicode_array(data.track_names),
    }
    if include_targets:
        out["targets"] = data.targets[perm]
    for key, arr in data.metadata_arrays.items():
        out[key] = arr[perm]
    if include_auxiliaries:
        for key, arr in data.auxiliaries.items():
            out[key] = arr[perm]
    return out


def _prepare_windowed_dataset(
    bundle: DatasetBundle,
    *,
    config: Seq2InitiationConfig,
    public_root: Path,
    sealed_root: Path,
    ood_root: Path,
    seed: int,
) -> PreparedSplitFiles:
    train_data = _load_windowed_dataset(bundle.train_path, prefix="train", include_auxiliaries=True)
    val_data = _load_windowed_dataset(bundle.val_path, prefix="val", include_auxiliaries=True)

    if train_data.track_names != val_data.track_names and (
        train_data.is_multitrack != val_data.is_multitrack
        or len(train_data.track_names) != len(val_data.track_names)
    ):
        raise ValueError(
            f"Train/val track mismatch: {train_data.track_names} vs {val_data.track_names}"
        )
    if train_data.targets.shape[-1] != val_data.targets.shape[-1]:
        raise ValueError(
            f"Train/val sequence length mismatch: "
            f"{train_data.targets.shape[-1]} vs {val_data.targets.shape[-1]}"
        )

    n_train = len(train_data.sequences)
    n_val = len(val_data.sequences)
    seq_len = int(val_data.targets.shape[-1])
    rng = np.random.default_rng(seed)
    if n_val > 1:
        perm = rng.permutation(n_val).astype(np.int64)
        if np.array_equal(perm, np.arange(n_val, dtype=np.int64)):
            perm = np.roll(perm, 1)
    else:
        perm = np.arange(n_val, dtype=np.int64)
    canon_idx = np.arange(n_val, dtype=np.int64)

    train_out = public_root / "train.npz"
    example_sub_out = public_root / "example_submission.npz"
    meta_out = public_root / "dataset_meta.json"
    val_inputs_out = sealed_root / "val_inputs_unlabeled.npz"
    rc_val_inputs_out = sealed_root / "rc_val_inputs_unlabeled.npz"
    val_perm_out = sealed_root / "val_row_permutation.npy"
    val_labels_out = sealed_root / "val_labels.npz"

    _atomic_save_npz(
        train_out,
        _slice_windowed_dict(
            train_data,
            np.arange(n_train, dtype=np.int64),
            include_targets=True,
            include_auxiliaries=True,
        ),
    )

    val_inputs_payload = _slice_windowed_dict(
        val_data, perm, include_targets=False, include_auxiliaries=False, rc_sequences=False
    )
    rc_inputs_payload = _slice_windowed_dict(
        val_data, perm, include_targets=False, include_auxiliaries=False, rc_sequences=True
    )
    _atomic_save_npz(val_inputs_out, val_inputs_payload)
    _atomic_save_npz(rc_val_inputs_out, rc_inputs_payload)
    _atomic_save_npy(val_perm_out, perm)

    _atomic_save_npz(
        example_sub_out,
        {
            "row_id": val_inputs_payload["row_id"],
            "preds": np.zeros(val_data.targets.shape, dtype=np.float32),
        },
    )

    val_n_mask, val_soft_mask = _compute_windowed_seq_masks(val_data.sequences)
    val_labels_payload = _slice_windowed_dict(
        val_data, canon_idx, include_targets=True, include_auxiliaries=False
    )
    val_labels_payload["n_mask"] = val_n_mask
    val_labels_payload["soft_mask"] = val_soft_mask
    for mk in ("mask1", "mask2"):
        if mk in val_data.auxiliaries:
            val_labels_payload[mk] = val_data.auxiliaries[mk]
    _atomic_save_npz(val_labels_out, val_labels_payload)

    has_val_mask = "mask1" in val_data.auxiliaries
    species_list = (
        sorted(set(val_data.metadata_arrays["species"].tolist()))
        if "species" in val_data.metadata_arrays
        else []
    )
    total_val_positions = int(val_data.targets.shape[0] * 2 * seq_len)

    public_meta: dict[str, Any] = {
        "task_name": "seq2initiation",
        "target_kind": TargetKind.PROFILE_1D.value,
        "geometry": "windowed",
        "species": species_list,
        "track_names": list(train_data.track_names),
        "n_tracks": len(train_data.track_names),
        "is_multitrack": train_data.is_multitrack,
        "seq_len": seq_len,
        "n_train": n_train,
        "n_val": n_val,
        "total_positions": total_val_positions,
        "expected_val_shape": list(val_data.targets.shape),
        "has_val_mask": has_val_mask,
        "config": config.model_dump(mode="json"),
    }
    atomic_write_text(meta_out, json.dumps(public_meta, indent=2, sort_keys=True) + "\n")

    ood_inputs_paths: dict[str, Path] = {}
    ood_labels_paths: dict[str, Path] = {}
    ood_inputs_mount_dirs: dict[str, Path] = {}
    if has_val_mask:
        ood_inputs_paths["epic_masked_split"] = val_inputs_out
        ood_labels_paths["epic_masked_split"] = val_labels_out

    base_prepared = PreparedSplitFiles(
        task_name="seq2initiation",
        target_kind=TargetKind.PROFILE_1D,
        id_column="row_id",
        target_columns=list(train_data.track_names),
        feature_columns=["sequences"],
        train_path=train_out,
        val_inputs_path=val_inputs_out,
        val_labels_path=val_labels_out,
        val_permutation_path=val_perm_out,
        val_inputs_mount_dir=None,
        rc_val_inputs_mount_dir=None,
        example_submission_path=example_sub_out,
        rc_val_inputs_path=rc_val_inputs_out,
        ood_inputs_paths=ood_inputs_paths,
        ood_labels_paths=ood_labels_paths,
        ood_inputs_mount_dirs=ood_inputs_mount_dirs,
        prediction_file_ext=".npz",
        n_train=n_train,
        n_val=n_val,
        dataset_sha256="0" * 64,
        metadata={
            **public_meta,
            "rc_probe_map_path": None,
        },
    )

    ood_sources = dict(bundle.ood_paths)
    if bundle.test_path is not None and "heldout_test" not in ood_sources:
        ood_sources["heldout_test"] = bundle.test_path

    for suite_name, ood_path in sorted(ood_sources.items()):
        in_p, lbl_p, mnt_dir = prepare_seq2initiation_ood_suite(
            suite_name,
            ood_path,
            base_prepared,
            ood_root,
            seed=seed,
            task_config=bundle.task_config,
        )
        ood_inputs_paths[suite_name] = in_p
        ood_labels_paths[suite_name] = lbl_p
        if mnt_dir is not None:
            ood_inputs_mount_dirs[suite_name] = mnt_dir

    manifest = _build_checksum_manifest(
        public_root=public_root,
        sealed_root=sealed_root,
        ood_inputs_paths=ood_inputs_paths,
        ood_labels_paths=ood_labels_paths,
        ood_inputs_mount_dirs=ood_inputs_mount_dirs,
    )
    checksums_out = sealed_root / "checksums.json"
    atomic_write_text(checksums_out, json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    dataset_sha256 = hashlib.sha256(canonical_json(manifest).encode("utf-8")).hexdigest()

    return base_prepared.model_copy(
        update={
            "ood_inputs_paths": ood_inputs_paths,
            "ood_labels_paths": ood_labels_paths,
            "ood_inputs_mount_dirs": ood_inputs_mount_dirs,
            "sha256_manifest": manifest,
            "dataset_sha256": dataset_sha256,
        }
    )


def _validate_intervals_against_fasta(
    intervals: Sequence[TemplateInterval],
    contig_lengths: Mapping[str, int],
    *,
    context: str,
) -> None:
    for iv in intervals:
        if iv.chrom not in contig_lengths:
            raise KeyError(f"Template contig {iv.chrom!r} missing from FASTA ({context})")
        clen = contig_lengths[iv.chrom]
        if iv.end > clen:
            raise ValueError(
                f"Template interval {iv.chrom}:{iv.start}-{iv.end} exceeds contig length "
                f"{clen} ({context})"
            )


def _compute_interval_seq_masks(
    fasta_path: Path,
    intervals: Sequence[TemplateInterval],
) -> tuple[np.ndarray, np.ndarray]:
    total = sum(iv.length for iv in intervals)
    n_mask = np.zeros(total, dtype=np.bool_)
    soft_mask = np.zeros(total, dtype=np.bool_)

    intervals_by_chrom: dict[str, list[tuple[int, int, int]]] = defaultdict(list)
    offset = 0
    for iv in intervals:
        intervals_by_chrom[iv.chrom].append((iv.start, iv.end, offset))
        offset += iv.length

    with IndexedFasta(fasta_path) as fa:
        for chrom, spans in intervals_by_chrom.items():
            full_seq = fa.fetch(chrom, 0, fa.contig_lengths[chrom], "+")
            raw_bytes = np.frombuffer(full_seq.encode("ascii"), dtype=np.uint8)
            chrom_n = (raw_bytes == ord("N")) | (raw_bytes == ord("n"))
            chrom_soft = (raw_bytes >= ord("a")) & (raw_bytes <= ord("z"))
            for start, end, out_off in spans:
                w = end - start
                n_mask[out_off : out_off + w] = chrom_n[start:end]
                soft_mask[out_off : out_off + w] = chrom_soft[start:end]

    return n_mask, soft_mask


def _concat_species_targets(sources: Sequence[_SpeciesSource]) -> np.ndarray:
    if len(sources) == 1:
        return sources[0].targets.astype(np.float32, copy=False)
    axis = 1 if sources[0].is_multitrack else 0
    return np.concatenate([s.targets for s in sources], axis=axis).astype(np.float32, copy=False)


def _concat_optional_1d(
    arrays: Sequence[np.ndarray | None],
    lengths: Sequence[int],
    *,
    dtype: Any,
) -> np.ndarray | None:
    if not any(a is not None for a in arrays):
        return None
    parts: list[np.ndarray] = []
    for arr, length in zip(arrays, lengths, strict=True):
        if arr is None:
            parts.append(np.zeros(length, dtype=dtype))
        else:
            parts.append(arr.astype(dtype, copy=False))
    return np.concatenate(parts) if len(parts) > 1 else parts[0]


def _write_native_bundle(
    sources: Sequence[_SpeciesSource],
    *,
    out_dir: Path,
    yaml_name: str,
    bed_name: str,
    is_multi: bool,
    include_targets_and_aux: bool,
) -> tuple[Path, dict[str, Path], list[dict[str, Any]]]:
    """Write single- or multi-species FASTA+.fai, BED, `.init.yaml`, and optional targets/aux."""
    out_dir.mkdir(parents=True, exist_ok=True)
    fasta_by_species: dict[str, Path] = {}
    species_slices: list[dict[str, Any]] = []
    species_entries: list[dict[str, Any]] = []
    cursor = 0

    for src in sources:
        keep_contigs = sorted({iv.chrom for iv in src.intervals})
        sp_pos = sum(iv.length for iv in src.intervals)
        if is_multi:
            sp_dir = out_dir / "species" / src.species
            fa_dst = sp_dir / "genome.fa"
            bed_dst = sp_dir / bed_name
            rel_fa = f"species/{src.species}/genome.fa"
            rel_bed = f"species/{src.species}/{bed_name}"
        else:
            fa_dst = out_dir / "genome.fa"
            bed_dst = out_dir / bed_name
            rel_fa = "genome.fa"
            rel_bed = bed_name

        contig_lengths = write_fasta_subset_with_fai(src.genome_fasta, keep_contigs, fa_dst)
        _validate_intervals_against_fasta(
            src.intervals, contig_lengths, context=f"{src.species}:{yaml_name}"
        )
        _write_template_bed_gz(bed_dst, src.intervals)
        fasta_by_species[src.species] = fa_dst

        sp_slice = {"species": src.species, "start": cursor, "end": cursor + sp_pos}
        species_slices.append(sp_slice)
        species_entries.append(
            {
                "species": src.species,
                "species_explicit": src.species_explicit,
                "assembly": src.assembly,
                "genome_fasta": rel_fa,
                "template_bed": rel_bed,
                "total_positions": sp_pos,
                "slice": [cursor, cursor + sp_pos],
            }
        )
        cursor += sp_pos

    track_names = list(sources[0].track_names)
    if is_multi:
        manifest: dict[str, Any] = {
            "format": "seq2initiation_multi_v1",
            "total_positions": cursor,
            "track_names": track_names,
            "species_slices": species_slices,
            "species": species_entries,
        }
    else:
        entry = species_entries[0]
        manifest = {
            "format": "seq2initiation_native_v1",
            "species": entry["species"],
            "species_explicit": entry["species_explicit"],
            "assembly": entry["assembly"],
            "genome_fasta": entry["genome_fasta"],
            "template_bed": entry["template_bed"],
            "total_positions": cursor,
            "track_names": track_names,
        }

    if include_targets_and_aux:
        targets_arr = _concat_species_targets(sources)
        _atomic_save_npy(out_dir / "targets.npy", targets_arr)
        manifest["targets"] = "targets.npy"

        lengths = [sum(iv.length for iv in s.intervals) for s in sources]
        for attr, fname, dt in (
            ("srna_control", "srna_control.npy", np.float32),
            ("rep1", "rep1.npy", np.float32),
            ("rep2", "rep2.npy", np.float32),
            ("mask1", "mask1.npy", np.bool_),
            ("mask2", "mask2.npy", np.bool_),
        ):
            combined = _concat_optional_1d(
                [getattr(s, attr) for s in sources], lengths, dtype=dt
            )
            if combined is not None:
                _atomic_save_npy(out_dir / fname, combined)
                manifest[attr] = fname

    yaml_path = out_dir / yaml_name
    _write_yaml_atomic(yaml_path, manifest)
    return yaml_path, fasta_by_species, species_slices


def _write_native_labels_npz(
    sources: Sequence[_SpeciesSource],
    fasta_by_species: Mapping[str, Path],
    species_slices: Sequence[Mapping[str, Any]],
    out_path: Path,
) -> bool:
    targets_arr = _concat_species_targets(sources)
    lengths = [sum(iv.length for iv in s.intervals) for s in sources]

    iv_species: list[str] = []
    iv_chroms: list[str] = []
    iv_starts: list[int] = []
    iv_ends: list[int] = []
    iv_strands: list[str] = []
    iv_lengths: list[int] = []
    n_masks: list[np.ndarray] = []
    soft_masks: list[np.ndarray] = []

    for src in sources:
        fa_path = fasta_by_species[src.species]
        n_m, s_m = _compute_interval_seq_masks(fa_path, src.intervals)
        n_masks.append(n_m)
        soft_masks.append(s_m)
        for iv in src.intervals:
            iv_species.append(src.species)
            iv_chroms.append(iv.chrom)
            iv_starts.append(iv.start)
            iv_ends.append(iv.end)
            iv_strands.append(iv.strand)
            iv_lengths.append(iv.length)

    payload: dict[str, np.ndarray] = {
        "targets": targets_arr,
        "interval_species": _as_unicode_array(iv_species),
        "interval_chroms": _as_unicode_array(iv_chroms),
        "interval_starts": np.asarray(iv_starts, dtype=np.int64),
        "interval_ends": np.asarray(iv_ends, dtype=np.int64),
        "interval_strands": _as_unicode_array(iv_strands),
        "interval_lengths": np.asarray(iv_lengths, dtype=np.int64),
        "n_mask": np.concatenate(n_masks) if len(n_masks) > 1 else n_masks[0],
        "soft_mask": np.concatenate(soft_masks) if len(soft_masks) > 1 else soft_masks[0],
        "species_slice_names": _as_unicode_array([str(s["species"]) for s in species_slices]),
        "species_slice_starts": np.asarray(
            [int(s["start"]) for s in species_slices], dtype=np.int64
        ),
        "species_slice_ends": np.asarray([int(s["end"]) for s in species_slices], dtype=np.int64),
        "species_slices_json": np.asarray(json.dumps(list(species_slices)), dtype=str),
        "track_names": _as_unicode_array(sources[0].track_names),
        "total_positions": np.asarray(sum(lengths), dtype=np.int64),
    }

    has_mask1 = False
    for attr in ("mask1", "mask2"):
        combined = _concat_optional_1d(
            [getattr(s, attr) for s in sources], lengths, dtype=np.bool_
        )
        if combined is not None:
            payload[attr] = combined
            if attr == "mask1":
                has_mask1 = True

    _atomic_save_npz(out_path, payload)
    return has_mask1


@dataclass(frozen=True)
class _RcMappedInterval:
    species_idx: int
    species: str
    chrom: str
    start: int
    end: int
    rc_strand: Literal["+", "-"]
    orig_strand: Literal["+", "-"]
    orig_offset: int
    orig_end: int


def _sort_rc_intervals(items: Sequence[_RcMappedInterval]) -> list[_RcMappedInterval]:
    """Sort RC intervals strictly `+` before `-`, then ascending `[start, end)` per chrom."""
    return sorted(
        items,
        key=lambda m: (0 if m.rc_strand == "+" else 1, m.chrom, m.start, m.end),
    )


def _build_native_rc_probe(
    sources: Sequence[_SpeciesSource],
    val_fasta_by_species: Mapping[str, Path],
    *,
    rc_dir: Path,
    rc_map_path: Path,
    is_multi: bool,
    config: Seq2InitiationConfig,
    seed: int,
) -> tuple[Path, int, bool]:
    """Build strictly label-free adaptive RC probe (full or flanked) + `rc_probe_map.npz`."""
    rc_dir.mkdir(parents=True, exist_ok=True)
    total_val_pos = sum(sum(iv.length for iv in s.intervals) for s in sources)
    is_full = total_val_pos <= config.rc_probe_max_full_bp

    # Compute canonical original template offsets for every interval (without reading labels!)
    orig_offsets_by_species: list[list[tuple[TemplateInterval, int, int]]] = []
    global_cursor = 0
    for src in sources:
        sp_list: list[tuple[TemplateInterval, int, int]] = []
        for iv in src.intervals:
            sp_list.append((iv, global_cursor, global_cursor + iv.length))
            global_cursor += iv.length
        orig_offsets_by_species.append(sp_list)

    species_rc_mapped: list[list[_RcMappedInterval]] = [[] for _ in sources]
    rc_species_entries: list[dict[str, Any]] = []
    rc_species_slices: list[dict[str, Any]] = []
    rc_cursor = 0

    if is_full:
        for sp_idx, src in enumerate(sources):
            fa_path = val_fasta_by_species[src.species]
            with IndexedFasta(fa_path) as fa:
                clens = fa.contig_lengths
                rc_contigs = {
                    cname: reverse_complement_preserve_case(fa.fetch(cname, 0, clen, "+"))
                    for cname, clen in clens.items()
                }
            mapped: list[_RcMappedInterval] = []
            for iv, orig_s, orig_e in orig_offsets_by_species[sp_idx]:
                clen = clens[iv.chrom]
                rc_s = clen - iv.end
                rc_e = clen - iv.start
                rc_strand: Literal["+", "-"] = "-" if iv.strand == "+" else "+"
                mapped.append(
                    _RcMappedInterval(
                        species_idx=sp_idx,
                        species=src.species,
                        chrom=iv.chrom,
                        start=rc_s,
                        end=rc_e,
                        rc_strand=rc_strand,
                        orig_strand=iv.strand,
                        orig_offset=orig_s,
                        orig_end=orig_e,
                    )
                )
            sorted_mapped = _sort_rc_intervals(mapped)
            species_rc_mapped[sp_idx] = sorted_mapped
            bed_ivs = [
                TemplateInterval(chrom=m.chrom, start=m.start, end=m.end, strand=m.rc_strand)
                for m in sorted_mapped
            ]
            if is_multi:
                sp_dir = rc_dir / "species" / src.species
                fa_dst = sp_dir / "genome.fa"
                bed_dst = sp_dir / "template.rc.bed.gz"
                rel_fa = f"species/{src.species}/genome.fa"
                rel_bed = f"species/{src.species}/template.rc.bed.gz"
            else:
                fa_dst = rc_dir / "genome.fa"
                bed_dst = rc_dir / "template.rc.bed.gz"
                rel_fa = "genome.fa"
                rel_bed = "template.rc.bed.gz"
            write_contigs_with_fai(rc_contigs, fa_dst)
            _write_template_bed_gz(bed_dst, bed_ivs)
            sp_pos = sum(iv.length for iv in bed_ivs)
            rc_species_slices.append(
                {"species": src.species, "start": rc_cursor, "end": rc_cursor + sp_pos}
            )
            rc_species_entries.append(
                {
                    "species": src.species,
                    "assembly": src.assembly,
                    "genome_fasta": rel_fa,
                    "template_bed": rel_bed,
                    "total_positions": sp_pos,
                    "slice": [rc_cursor, rc_cursor + sp_pos],
                }
            )
            rc_cursor += sp_pos
    else:
        # Label-free deterministic flanked sampling of `config.rc_probe_bp` scored positions.
        rng = np.random.default_rng(seed)
        flank_bp = config.rc_probe_flank_bp
        target_total_bp = min(config.rc_probe_bp, total_val_pos)

        # Group paired (+, -) intervals by (species_idx, chrom, start, end)
        per_species_candidates: list[
            list[tuple[str, int, int, list[tuple[TemplateInterval, int, int]]]]
        ] = []
        max_chunk = max(256, target_total_bp // max(1, 2 * len(sources)))
        for _sp_idx, sp_list in enumerate(orig_offsets_by_species):
            grouped: dict[tuple[str, int, int], list[tuple[TemplateInterval, int, int]]] = (
                defaultdict(list)
            )
            for iv, orig_s, orig_e in sp_list:
                grouped[(iv.chrom, iv.start, iv.end)].append((iv, orig_s, orig_e))

            candidates: list[tuple[str, int, int, list[tuple[TemplateInterval, int, int]]]] = []
            for (chrom, start, end), items in sorted(grouped.items()):
                span_len = end - start
                if span_len <= max_chunk:
                    candidates.append((chrom, start, end, items))
                else:
                    for sub_s in range(start, end, max_chunk):
                        sub_e = min(end, sub_s + max_chunk)
                        sub_items: list[tuple[TemplateInterval, int, int]] = []
                        delta_s = sub_s - start
                        delta_e = sub_e - start
                        for iv, orig_s, _orig_e in items:
                            sub_iv = TemplateInterval(
                                chrom=iv.chrom,
                                start=sub_s,
                                end=sub_e,
                                name=iv.name,
                                score=iv.score,
                                strand=iv.strand,
                            )
                            sub_items.append((sub_iv, orig_s + delta_s, orig_s + delta_e))
                        candidates.append((chrom, sub_s, sub_e, sub_items))

            order = (
                rng.permutation(len(candidates))
                if len(candidates) > 1
                else np.arange(len(candidates))
            )
            per_species_candidates.append([candidates[int(i)] for i in order])

        # Round-robin pick candidates across species until scored bp >= target_total_bp
        chosen_per_species: list[
            list[tuple[str, int, int, list[tuple[TemplateInterval, int, int]]]]
        ] = [[] for _ in sources]
        cand_cursors = [0] * len(sources)
        accumulated_bp = 0
        while accumulated_bp < target_total_bp:
            progressed = False
            for sp_idx in range(len(sources)):
                if accumulated_bp >= target_total_bp:
                    break
                c_idx = cand_cursors[sp_idx]
                cands = per_species_candidates[sp_idx]
                if c_idx >= len(cands):
                    continue
                progressed = True
                cand_cursors[sp_idx] += 1
                chrom, c_start, c_end, items = cands[c_idx]
                n_strands = len(items)
                cand_bp = (c_end - c_start) * n_strands
                remaining = target_total_bp - accumulated_bp
                if cand_bp > remaining and (c_end - c_start) > 1:
                    keep_w = max(1, math.ceil(remaining / n_strands))
                    keep_w = min(keep_w, c_end - c_start)
                    trimmed_items: list[tuple[TemplateInterval, int, int]] = []
                    for iv, orig_s, _orig_e in items:
                        trimmed_items.append(
                            (
                                TemplateInterval(
                                    chrom=iv.chrom,
                                    start=c_start,
                                    end=c_start + keep_w,
                                    name=iv.name,
                                    score=iv.score,
                                    strand=iv.strand,
                                ),
                                orig_s,
                                orig_s + keep_w,
                            )
                        )
                    chosen_per_species[sp_idx].append(
                        (chrom, c_start, c_start + keep_w, trimmed_items)
                    )
                    accumulated_bp += keep_w * n_strands
                else:
                    chosen_per_species[sp_idx].append((chrom, c_start, c_end, items))
                    accumulated_bp += cand_bp
            if not progressed:
                break

        for sp_idx, src in enumerate(sources):
            chosen = chosen_per_species[sp_idx]
            if not chosen:
                continue
            fa_path = val_fasta_by_species[src.species]
            probe_rc_contigs: dict[str, str] = {}
            mapped = []
            with IndexedFasta(fa_path) as fa:
                clens = fa.contig_lengths
                for seg_i, (chrom, core_s, core_e, items) in enumerate(chosen):
                    clen = clens[chrom]
                    ext_s = max(0, core_s - flank_bp)
                    ext_e = min(clen, core_e + flank_bp)
                    rc_cname = f"rc_{seg_i:05d}__{chrom}_{ext_s}_{ext_e}"
                    probe_rc_contigs[rc_cname] = fa.fetch(chrom, ext_s, ext_e, "-")
                    rc_s = ext_e - core_e
                    rc_e = ext_e - core_s
                    for iv, orig_s, orig_e in items:
                        probe_rc_strand: Literal["+", "-"] = "-" if iv.strand == "+" else "+"
                        mapped.append(
                            _RcMappedInterval(
                                species_idx=sp_idx,
                                species=src.species,
                                chrom=rc_cname,
                                start=rc_s,
                                end=rc_e,
                                rc_strand=probe_rc_strand,
                                orig_strand=iv.strand,
                                orig_offset=orig_s,
                                orig_end=orig_e,
                            )
                        )
            sorted_mapped = _sort_rc_intervals(mapped)
            species_rc_mapped[sp_idx] = sorted_mapped
            bed_ivs = [
                TemplateInterval(chrom=m.chrom, start=m.start, end=m.end, strand=m.rc_strand)
                for m in sorted_mapped
            ]
            if is_multi:
                sp_dir = rc_dir / "species" / src.species
                fa_dst = sp_dir / "genome.fa"
                bed_dst = sp_dir / "template.rc.bed.gz"
                rel_fa = f"species/{src.species}/genome.fa"
                rel_bed = f"species/{src.species}/template.rc.bed.gz"
            else:
                fa_dst = rc_dir / "genome.fa"
                bed_dst = rc_dir / "template.rc.bed.gz"
                rel_fa = "genome.fa"
                rel_bed = "template.rc.bed.gz"
            write_contigs_with_fai(probe_rc_contigs, fa_dst)
            _write_template_bed_gz(bed_dst, bed_ivs)
            sp_pos = sum(iv.length for iv in bed_ivs)
            rc_species_slices.append(
                {"species": src.species, "start": rc_cursor, "end": rc_cursor + sp_pos}
            )
            rc_species_entries.append(
                {
                    "species": src.species,
                    "assembly": src.assembly,
                    "genome_fasta": rel_fa,
                    "template_bed": rel_bed,
                    "total_positions": sp_pos,
                    "slice": [rc_cursor, rc_cursor + sp_pos],
                }
            )
            rc_cursor += sp_pos

    track_names = list(sources[0].track_names)
    if is_multi:
        rc_manifest: dict[str, Any] = {
            "format": "seq2initiation_multi_v1",
            "total_positions": rc_cursor,
            "track_names": track_names,
            "species_slices": rc_species_slices,
            "species": rc_species_entries,
        }
    else:
        entry = rc_species_entries[0]
        rc_manifest = {
            "format": "seq2initiation_native_v1",
            "species": entry["species"],
            "assembly": entry["assembly"],
            "genome_fasta": entry["genome_fasta"],
            "template_bed": entry["template_bed"],
            "total_positions": rc_cursor,
            "track_names": track_names,
        }
    rc_yaml_path = rc_dir / "rc_unlabeled.init.yaml"
    _write_yaml_atomic(rc_yaml_path, rc_manifest)

    # Persist Zone 1 RC-to-original position mapping
    rc_starts: list[int] = []
    rc_ends: list[int] = []
    orig_starts: list[int] = []
    orig_ends: list[int] = []
    rc_strands: list[str] = []
    orig_strands: list[str] = []
    rc_species_names: list[str] = []
    rc_pos = 0
    for rc_sp_list in species_rc_mapped:
        for m in rc_sp_list:
            w = m.end - m.start
            rc_starts.append(rc_pos)
            rc_ends.append(rc_pos + w)
            orig_starts.append(m.orig_offset)
            orig_ends.append(m.orig_end)
            rc_strands.append(m.rc_strand)
            orig_strands.append(m.orig_strand)
            rc_species_names.append(m.species)
            rc_pos += w

    _atomic_save_npz(
        rc_map_path,
        {
            "rc_starts": np.asarray(rc_starts, dtype=np.int64),
            "rc_ends": np.asarray(rc_ends, dtype=np.int64),
            "orig_starts": np.asarray(orig_starts, dtype=np.int64),
            "orig_ends": np.asarray(orig_ends, dtype=np.int64),
            "rc_strands": _as_unicode_array(rc_strands),
            "orig_strands": _as_unicode_array(orig_strands),
            "rc_species": _as_unicode_array(rc_species_names),
            "rc_total_positions": np.asarray(rc_pos, dtype=np.int64),
            "rc_probe_is_full": np.asarray(is_full, dtype=np.bool_),
        },
    )
    return rc_yaml_path, rc_pos, is_full


def _build_checksum_manifest(
    *,
    public_root: Path,
    sealed_root: Path,
    ood_inputs_paths: Mapping[str, Path],
    ood_labels_paths: Mapping[str, Path],
    ood_inputs_mount_dirs: Mapping[str, Path],
) -> dict[str, str]:
    manifest: dict[str, str] = {}
    for root_label, root_dir in (("public", public_root), ("sealed", sealed_root)):
        for p in sorted(root_dir.rglob("*")):
            if os.path.islink(p):
                raise SymlinkViolationError(f"Symlink disallowed in prepared tree: {p}")
            if not p.is_file() or p.name == "checksums.json":
                continue
            rel = p.relative_to(root_dir).as_posix()
            if rel == "rc_probe_map.npz":
                manifest["rc_probe_map"] = _sha256_file_nofollow(p)
            else:
                manifest[f"{root_label}/{rel}"] = _sha256_file_nofollow(p)

    for suite, in_p in sorted(ood_inputs_paths.items()):
        if in_p.is_file():
            manifest[f"ood.{suite}.inputs"] = _sha256_file_nofollow(in_p)
    for suite, lbl_p in sorted(ood_labels_paths.items()):
        if lbl_p.is_file():
            manifest[f"ood.{suite}.labels"] = _sha256_file_nofollow(lbl_p)
    for suite, mnt_dir in sorted(ood_inputs_mount_dirs.items()):
        for p in sorted(mnt_dir.rglob("*")):
            if os.path.islink(p):
                raise SymlinkViolationError(f"Symlink disallowed in OOD mount dir: {p}")
            if p.is_file():
                rel = p.relative_to(mnt_dir).as_posix()
                manifest[f"ood.{suite}.mount/{rel}"] = _sha256_file_nofollow(p)
    return manifest


def _resolve_native_sources(
    path: Path,
    fmt: str,
    *,
    role: Literal["train", "val", "ood"],
    config: Seq2InitiationConfig,
) -> list[_SpeciesSource]:
    if fmt == "epic_archive":
        return _resolve_epic_archive_source(path, role=role, config=config)
    if fmt == "manifest":
        return _resolve_manifest_source(path, role=role, config=config)
    if fmt == "multi_species":
        return _resolve_multi_species_source(path, role=role, config=config)
    raise ValueError(f"Unsupported native format {fmt!r} for {path}")


def _prepare_native_dataset(
    bundle: DatasetBundle,
    *,
    train_fmt: str,
    val_fmt: str,
    config: Seq2InitiationConfig,
    public_root: Path,
    sealed_root: Path,
    ood_root: Path,
    seed: int,
) -> PreparedSplitFiles:
    train_sources = _resolve_native_sources(
        bundle.train_path, train_fmt, role="train", config=config
    )
    val_sources = _resolve_native_sources(bundle.val_path, val_fmt, role="val", config=config)

    if train_sources[0].track_names != val_sources[0].track_names and (
        train_sources[0].is_multitrack != val_sources[0].is_multitrack
        or len(train_sources[0].track_names) != len(val_sources[0].track_names)
    ):
        raise ValueError(
            f"Train/val track mismatch: {train_sources[0].track_names} vs "
            f"{val_sources[0].track_names}"
        )

    is_multi = (
        train_fmt == "multi_species"
        or val_fmt == "multi_species"
        or len(train_sources) > 1
        or len(val_sources) > 1
    )
    geometry = "multi_species" if is_multi else "native"

    train_yaml, _, train_species_slices = _write_native_bundle(
        train_sources,
        out_dir=public_root,
        yaml_name="train.init.yaml",
        bed_name="template.train.bed.gz",
        is_multi=len(train_sources) > 1 or train_fmt == "multi_species",
        include_targets_and_aux=True,
    )

    val_inputs_dir = sealed_root / "val_inputs"
    val_yaml, val_fasta_by_species, val_species_slices = _write_native_bundle(
        val_sources,
        out_dir=val_inputs_dir,
        yaml_name="val_unlabeled.init.yaml",
        bed_name="template.val.bed.gz",
        is_multi=len(val_sources) > 1 or val_fmt == "multi_species",
        include_targets_and_aux=False,
    )

    val_labels_out = sealed_root / "val_labels.npz"
    has_val_mask = _write_native_labels_npz(
        val_sources, val_fasta_by_species, val_species_slices, val_labels_out
    )

    rc_dir = sealed_root / "rc_val_inputs"
    rc_map_path = sealed_root / "rc_probe_map.npz"
    rc_yaml, rc_total_pos, rc_is_full = _build_native_rc_probe(
        val_sources,
        val_fasta_by_species,
        rc_dir=rc_dir,
        rc_map_path=rc_map_path,
        is_multi=len(val_sources) > 1 or val_fmt == "multi_species",
        config=config,
        seed=seed,
    )

    total_train_pos = sum(sum(iv.length for iv in s.intervals) for s in train_sources)
    total_val_pos = sum(sum(iv.length for iv in s.intervals) for s in val_sources)
    n_tracks = len(train_sources[0].track_names)
    is_multitrack = train_sources[0].is_multitrack

    ex_len = (
        total_val_pos if total_val_pos <= _EXAMPLE_SUB_MAX_NATIVE_POS else _EXAMPLE_SUB_FALLBACK_POS
    )
    ex_shape = (n_tracks, ex_len) if is_multitrack else (ex_len,)
    example_sub_out = public_root / "example_submission.npz"
    _atomic_save_npz(
        example_sub_out, {"preds": np.zeros(ex_shape, dtype=np.float32)}, compressed=True
    )

    abs_applied = any(s.minus_track_abs_applied for s in (*train_sources, *val_sources))
    species_names = list(
        dict.fromkeys([*(s.species for s in train_sources), *(s.species for s in val_sources)])
    )

    public_meta: dict[str, Any] = {
        "task_name": "seq2initiation",
        "target_kind": TargetKind.PROFILE_1D.value,
        "geometry": geometry,
        "species": species_names,
        "track_names": list(train_sources[0].track_names),
        "n_tracks": n_tracks,
        "is_multitrack": is_multitrack,
        "n_train": total_train_pos,
        "n_val": total_val_pos,
        "total_positions": total_val_pos,
        "total_train_positions": total_train_pos,
        "train_species_slices": train_species_slices,
        "has_val_mask": has_val_mask,
        "minus_track_abs_applied": abs_applied,
        "config": config.model_dump(mode="json"),
    }
    meta_out = public_root / "dataset_meta.json"
    atomic_write_text(meta_out, json.dumps(public_meta, indent=2, sort_keys=True) + "\n")

    ood_inputs_paths: dict[str, Path] = {}
    ood_labels_paths: dict[str, Path] = {}
    ood_inputs_mount_dirs: dict[str, Path] = {}
    if has_val_mask:
        ood_inputs_paths["epic_masked_split"] = val_yaml
        ood_labels_paths["epic_masked_split"] = val_labels_out
        ood_inputs_mount_dirs["epic_masked_split"] = val_inputs_dir

    base_prepared = PreparedSplitFiles(
        task_name="seq2initiation",
        target_kind=TargetKind.PROFILE_1D,
        id_column="row_id",
        target_columns=list(train_sources[0].track_names),
        feature_columns=["genome_fasta", "template_bed"],
        train_path=train_yaml,
        val_inputs_path=val_yaml,
        val_labels_path=val_labels_out,
        val_permutation_path=None,
        val_inputs_mount_dir=val_inputs_dir,
        rc_val_inputs_mount_dir=rc_dir,
        example_submission_path=example_sub_out,
        rc_val_inputs_path=rc_yaml,
        ood_inputs_paths=ood_inputs_paths,
        ood_labels_paths=ood_labels_paths,
        ood_inputs_mount_dirs=ood_inputs_mount_dirs,
        prediction_file_ext=".npz",
        n_train=total_train_pos,
        n_val=total_val_pos,
        dataset_sha256="0" * 64,
        metadata={
            **public_meta,
            "species_slices": val_species_slices,
            "rc_total_positions": rc_total_pos,
            "rc_probe_is_full": rc_is_full,
            "rc_probe_map_path": str(rc_map_path),
        },
    )

    ood_sources = dict(bundle.ood_paths)
    if bundle.test_path is not None and "heldout_test" not in ood_sources:
        ood_sources["heldout_test"] = bundle.test_path

    for suite_name, ood_path in sorted(ood_sources.items()):
        in_p, lbl_p, mnt_dir = prepare_seq2initiation_ood_suite(
            suite_name,
            ood_path,
            base_prepared,
            ood_root,
            seed=seed,
            task_config=bundle.task_config,
        )
        ood_inputs_paths[suite_name] = in_p
        ood_labels_paths[suite_name] = lbl_p
        if mnt_dir is not None:
            ood_inputs_mount_dirs[suite_name] = mnt_dir
        if "epic_masked_split" not in ood_inputs_paths:
            with _open_regular_nofollow(lbl_p) as handle, np.load(handle, allow_pickle=False) as zf:
                if "mask1" in zf.files:
                    ood_inputs_paths["epic_masked_split"] = in_p
                    ood_labels_paths["epic_masked_split"] = lbl_p
                    if mnt_dir is not None:
                        ood_inputs_mount_dirs["epic_masked_split"] = mnt_dir

    manifest = _build_checksum_manifest(
        public_root=public_root,
        sealed_root=sealed_root,
        ood_inputs_paths=ood_inputs_paths,
        ood_labels_paths=ood_labels_paths,
        ood_inputs_mount_dirs=ood_inputs_mount_dirs,
    )
    checksums_out = sealed_root / "checksums.json"
    atomic_write_text(checksums_out, json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    dataset_sha256 = hashlib.sha256(canonical_json(manifest).encode("utf-8")).hexdigest()

    return base_prepared.model_copy(
        update={
            "ood_inputs_paths": ood_inputs_paths,
            "ood_labels_paths": ood_labels_paths,
            "ood_inputs_mount_dirs": ood_inputs_mount_dirs,
            "sha256_manifest": manifest,
            "dataset_sha256": dataset_sha256,
        }
    )


def prepare_seq2initiation_dataset(
    bundle: DatasetBundle,
    *,
    public_dir: Path,
    sealed_dir: Path,
    seed: int = 42,
) -> PreparedSplitFiles:
    """Ingest, contig-split, label-strip, RC-probe, and checksum `seq2initiation` splits."""
    config = Seq2InitiationConfig.from_mapping(bundle.task_config)
    public_root = public_dir.expanduser().resolve()
    sealed_root = sealed_dir.expanduser().resolve()
    assert_no_symlinks(bundle.train_path)
    assert_no_symlinks(bundle.val_path)

    train_fmt = _detect_input_format(bundle.train_path, config.input_format)
    val_fmt = _detect_input_format(bundle.val_path, config.input_format)
    if (train_fmt == "windowed") != (val_fmt == "windowed"):
        raise ValueError(
            f"Incompatible train/val formats: {train_fmt!r} vs {val_fmt!r} "
            "(cannot mix windowed and native formats)"
        )

    ood_root = sealed_root / "ood"
    public_root.mkdir(parents=True, exist_ok=True)
    sealed_root.mkdir(parents=True, exist_ok=True)
    ood_root.mkdir(parents=True, exist_ok=True)

    if train_fmt == "windowed":
        return _prepare_windowed_dataset(
            bundle,
            config=config,
            public_root=public_root,
            sealed_root=sealed_root,
            ood_root=ood_root,
            seed=seed,
        )
    return _prepare_native_dataset(
        bundle,
        train_fmt=train_fmt,
        val_fmt=val_fmt,
        config=config,
        public_root=public_root,
        sealed_root=sealed_root,
        ood_root=ood_root,
        seed=seed,
    )


_MAX_UNTRUSTED_PRED_BYTES = 2 * 1024 * 1024 * 1024
_MAX_UNTRUSTED_ROW_ID_BYTES = 128 * 1024 * 1024


def _validate_npy_stream_header(
    stream: BinaryIO,
    *,
    label: str,
    expected_shape: tuple[int, ...] | None = None,
    allowed_shapes: Sequence[tuple[int, ...]] | None = None,
    require_floating: bool = False,
    max_bytes: int = _MAX_UNTRUSTED_PRED_BYTES,
) -> tuple[tuple[int, ...], np.dtype[Any]]:
    shape, _fortran, dtype = read_npy_header(stream)
    if any(dim < 0 for dim in shape):
        raise ValueError(f"Negative dimension in {label} shape: {shape}")
    if dtype.hasobject:
        raise ValueError(f"Object dtype disallowed in {label}")
    if require_floating and not np.issubdtype(dtype, np.floating):
        raise ValueError(
            f"Predictions must have floating-point dtype (float32/float64), got {dtype}"
        )
    elem_count = int(math.prod(shape)) if shape else 1
    nbytes = elem_count * int(dtype.itemsize)
    if nbytes > max_bytes:
        raise ValueError(
            f"{label} unpacked byte size ({nbytes} bytes) exceeds cap ({max_bytes} bytes)"
        )
    if allowed_shapes is not None:
        if shape not in allowed_shapes:
            raise ValueError(
                f"Prediction shape {shape} does not match expected {list(allowed_shapes)}"
            )
    elif expected_shape is not None and shape != expected_shape:
        raise ValueError(
            f"Prediction shape {shape} does not match expected {expected_shape}"
        )
    return shape, dtype


def _load_untrusted_prediction_payload(
    raw_preds_path: Path,
    *,
    require_row_id: bool,
    expected_shape: tuple[int, ...] | None = None,
    allowed_shapes: Sequence[tuple[int, ...]] | None = None,
    expected_row_id_len: int | None = None,
    load_optional_row_id: bool = False,
    max_bytes: int = _MAX_UNTRUSTED_PRED_BYTES,
) -> tuple[np.ndarray, list[str] | None]:
    """Strictly load untrusted `.npz` or raw `\x93NUMPY` `.npy` bytes with `allow_pickle=False`."""
    with _open_regular_nofollow(raw_preds_path) as handle:
        magic = handle.read(len(_NPY_MAGIC))
        handle.seek(0)
        try:
            if magic == _NPY_MAGIC:
                if require_row_id:
                    raise ValueError(
                        f"Windowed prediction file {raw_preds_path} must be an .npz containing "
                        "'row_id' and 'preds'"
                    )
                _validate_npy_stream_header(
                    handle,
                    label=f"Prediction file {raw_preds_path}",
                    expected_shape=expected_shape,
                    allowed_shapes=allowed_shapes,
                    require_floating=True,
                    max_bytes=max_bytes,
                )
                handle.seek(0)
                arr = np.load(handle, allow_pickle=False)
                return np.asarray(arr), None

            should_read_row_id = False
            with zipfile.ZipFile(handle, "r") as zf:
                names = zf.namelist()
                if "preds.npy" not in names:
                    found_keys = [n.removesuffix(".npy") for n in names]
                    raise ValueError(
                        f"Prediction archive {raw_preds_path} missing required 'preds' key "
                        f"(found: {found_keys})"
                    )
                pred_info = zf.getinfo("preds.npy")
                if pred_info.file_size > max_bytes + 65536:
                    raise ValueError(
                        f"Prediction archive member 'preds.npy' size ({pred_info.file_size}) "
                        f"exceeds cap ({max_bytes})"
                    )
                with zf.open(pred_info, "r") as mstream:
                    pred_shape, _ = _validate_npy_stream_header(
                        mstream,  # type: ignore[arg-type]
                        label=f"Prediction archive {raw_preds_path}",
                        expected_shape=expected_shape,
                        allowed_shapes=allowed_shapes,
                        require_floating=True,
                        max_bytes=max_bytes,
                    )
                if require_row_id or (load_optional_row_id and "row_id.npy" in names):
                    if "row_id.npy" not in names:
                        raise ValueError(
                            f"Windowed prediction archive {raw_preds_path} missing required "
                            "'row_id' key"
                        )
                    rid_info = zf.getinfo("row_id.npy")
                    if rid_info.file_size > _MAX_UNTRUSTED_ROW_ID_BYTES + 65536:
                        raise ValueError(
                            f"Prediction archive member 'row_id.npy' size ({rid_info.file_size}) "
                            f"exceeds cap ({_MAX_UNTRUSTED_ROW_ID_BYTES})"
                        )
                    if expected_row_id_len is not None:
                        expected_rid_shape: tuple[int, ...] | None = (expected_row_id_len,)
                    elif expected_shape is not None:
                        expected_rid_shape = (expected_shape[0],)
                    else:
                        expected_rid_shape = (pred_shape[0],) if pred_shape else None
                    with zf.open(rid_info, "r") as rstream:
                        _validate_npy_stream_header(
                            rstream,  # type: ignore[arg-type]
                            label=f"Prediction 'row_id' in {raw_preds_path}",
                            expected_shape=expected_rid_shape,
                            require_floating=False,
                            max_bytes=_MAX_UNTRUSTED_ROW_ID_BYTES,
                        )
                    should_read_row_id = True

            handle.seek(0)
            with np.load(handle, allow_pickle=False) as zf:
                if "preds" not in zf.files:
                    raise ValueError(
                        f"Prediction archive {raw_preds_path} missing required 'preds' key "
                        f"(found: {zf.files})"
                    )
                preds = np.asarray(zf["preds"])
                row_ids: list[str] | None = None
                if should_read_row_id:
                    if "row_id" not in zf.files:
                        raise ValueError(
                            f"Windowed prediction archive {raw_preds_path} missing required "
                            "'row_id' key"
                        )
                    raw_ids = np.asarray(zf["row_id"])
                    row_ids = [s.strip() for s in _decode_str_array(raw_ids)]
                return preds, row_ids
        except (zipfile.BadZipFile, EOFError, zlib.error, struct.error, OSError) as exc:
            raise ValueError(
                f"Corrupt or truncated prediction file {raw_preds_path}: {exc}"
            ) from exc


def validate_and_unpermute_seq2initiation_predictions(
    prepared: PreparedSplitFiles,
    raw_preds_path: Path,
    unpermuted_out_path: Path,
    *,
    is_rc: bool = False,
    task_config: Mapping[str, Any] | None = None,
) -> Path:
    """Validate untrusted `.npz`/`.npy` predictions (`allow_pickle=False`) and unpermute."""
    _ = task_config
    _check_dst_not_symlink(unpermuted_out_path)
    geometry = str(prepared.metadata.get("geometry", "windowed"))
    is_windowed = prepared.val_inputs_mount_dir is None and geometry == "windowed"

    if is_windowed:
        expected_shape = tuple(int(x) for x in prepared.metadata["expected_val_shape"])
    else:
        n_tracks = int(prepared.metadata.get("n_tracks", len(prepared.target_columns)))
        is_multitrack = bool(prepared.metadata.get("is_multitrack", n_tracks > 1))
        expected_pos = int(
            prepared.metadata["rc_total_positions"]
            if is_rc
            else prepared.metadata["total_positions"]
        )
        expected_shape = (n_tracks, expected_pos) if is_multitrack else (expected_pos,)

    budget_bytes = max(
        _MAX_UNTRUSTED_PRED_BYTES,
        int(math.prod(expected_shape)) * 8 if expected_shape else 0,
    )
    preds, pred_row_ids = _load_untrusted_prediction_payload(
        raw_preds_path,
        require_row_id=is_windowed,
        expected_shape=expected_shape,
        max_bytes=budget_bytes,
    )

    if preds.dtype == object or not np.issubdtype(preds.dtype, np.floating):
        raise ValueError(
            f"Predictions must have floating-point dtype (float32/float64), got {preds.dtype}"
        )
    if not np.isfinite(preds).all():
        raise ValueError("Predictions contain non-finite (NaN or Inf) values")

    if is_windowed:
        assert pred_row_ids is not None
        expected_shape = tuple(int(x) for x in prepared.metadata["expected_val_shape"])
        if preds.shape != expected_shape:
            raise ValueError(
                f"Prediction shape {preds.shape} does not match expected {expected_shape}"
            )
        if prepared.val_permutation_path is None:
            raise ValueError("val_permutation_path is required for windowed prediction validation")

        val_in_path = (
            prepared.rc_val_inputs_path
            if is_rc and prepared.rc_val_inputs_path is not None
            else prepared.val_inputs_path
        )
        with _open_regular_nofollow(val_in_path) as handle, np.load(
            handle, allow_pickle=False
        ) as vi:
            val_input_ids = [s.strip() for s in _decode_str_array(vi["row_id"])]
        with _open_regular_nofollow(prepared.val_labels_path) as handle, np.load(
            handle, allow_pickle=False
        ) as vl:
            val_label_ids = [s.strip() for s in _decode_str_array(vl["row_id"])]

        n_val = len(val_label_ids)
        if len(pred_row_ids) != n_val or any(not rid for rid in pred_row_ids):
            raise ValueError(
                f"Prediction row_id count ({len(pred_row_ids)}) != expected ({n_val})"
            )
        if len(set(pred_row_ids)) != n_val:
            raise ValueError("Duplicate row_id entries found in predictions")
        if set(pred_row_ids) != set(val_input_ids):
            missing = sorted(set(val_input_ids) - set(pred_row_ids))[:5]
            extra = sorted(set(pred_row_ids) - set(val_input_ids))[:5]
            raise ValueError(
                f"Prediction row_id mismatch (missing={missing}, extra={extra})"
            )

        with _open_regular_nofollow(prepared.val_permutation_path) as handle:
            perm = np.load(handle, allow_pickle=False)
        if perm.ndim != 1 or len(perm) != n_val:
            raise ValueError(f"Invalid val_row_permutation shape {perm.shape} for n_val={n_val}")
        perm_int = perm.astype(np.int64, copy=False)
        if not np.array_equal(np.sort(perm_int), np.arange(n_val, dtype=np.int64)):
            raise ValueError("val_row_permutation.npy is not a valid bijection over 0..n_val-1")
        if [val_label_ids[int(idx)] for idx in perm_int.tolist()] != val_input_ids:
            raise ValueError("val_inputs row_id order does not match val_row_permutation.npy")

        idx_by_id = {rid: i for i, rid in enumerate(pred_row_ids)}
        aligned_idx = np.asarray([idx_by_id[rid] for rid in val_input_ids], dtype=np.int64)
        permuted_preds = preds[aligned_idx]
        inv_perm = np.argsort(perm_int)
        unpermuted_preds = permuted_preds[inv_perm]
        if [val_input_ids[int(idx)] for idx in inv_perm.tolist()] != val_label_ids:
            raise ValueError("Unpermuted row_ids failed canonical alignment check")

        _atomic_save_npz(
            unpermuted_out_path,
            {
                "row_id": _as_unicode_array(val_label_ids),
                "preds": np.ascontiguousarray(unpermuted_preds),
            },
        )
        return unpermuted_out_path

    # Native / multi-species validation
    n_tracks = int(prepared.metadata.get("n_tracks", len(prepared.target_columns)))
    is_multitrack = bool(prepared.metadata.get("is_multitrack", n_tracks > 1))
    if is_rc:
        expected_pos = int(prepared.metadata["rc_total_positions"])
    else:
        expected_pos = int(prepared.metadata["total_positions"])
    expected_native_shape = (n_tracks, expected_pos) if is_multitrack else (expected_pos,)
    if preds.shape != expected_native_shape:
        raise ValueError(
            f"Native prediction shape {preds.shape} does not match expected {expected_native_shape}"
        )

    _atomic_save_npz(
        unpermuted_out_path,
        {"preds": np.ascontiguousarray(preds)},
    )
    return unpermuted_out_path


def prepare_seq2initiation_ood_suite(
    suite_name: str,
    suite_path: Path,
    prepared: PreparedSplitFiles,
    scratch_root: Path,
    *,
    seed: int = 42,
    task_config: Mapping[str, Any] | None = None,
) -> tuple[Path, Path, Path | None]:
    """Prepare a sealed OOD suite (`inputs_entry, labels_path, optional_mount_dir`)."""
    assert_no_symlinks(suite_path)
    if scratch_root.exists():
        assert_no_symlinks(scratch_root)

    existing_in = prepared.ood_inputs_paths.get(suite_name)
    existing_lbl = prepared.ood_labels_paths.get(suite_name)
    if existing_in is not None and existing_lbl is not None and suite_path == existing_in:
        return existing_in, existing_lbl, prepared.ood_inputs_mount_dirs.get(suite_name)

    merged_cfg = dict(prepared.metadata.get("config") or {})
    if task_config:
        merged_cfg.update(dict(task_config))
    config = Seq2InitiationConfig.from_mapping(merged_cfg)

    fmt = _detect_input_format(suite_path, "auto")
    suite_dir = scratch_root.expanduser().resolve() / suite_name
    suite_dir.mkdir(parents=True, exist_ok=True)
    labels_out = suite_dir / f"{suite_name}_labels.npz"

    if fmt == "windowed":
        ood_data = _load_windowed_dataset(
            suite_path, prefix=suite_name, include_auxiliaries=True
        )
        n_ood = len(ood_data.sequences)
        win_len = int(ood_data.targets.shape[-1])
        ood_n_mask, ood_soft_mask = _compute_windowed_seq_masks(ood_data.sequences)

        canon_idx = np.arange(n_ood, dtype=np.int64)
        labels_payload = _slice_windowed_dict(
            ood_data, canon_idx, include_targets=True, include_auxiliaries=False
        )
        labels_payload["n_mask"] = ood_n_mask
        labels_payload["soft_mask"] = ood_soft_mask
        for mk in ("mask1", "mask2"):
            if mk in ood_data.auxiliaries:
                labels_payload[mk] = ood_data.auxiliaries[mk]

        # Native labs mount a synthetic FASTA+BED bundle so native predict.py runs unmodified.
        if prepared.val_inputs_mount_dir is not None:
            mount_dir = suite_dir / "inputs"
            mount_dir.mkdir(parents=True, exist_ok=True)
            contigs: dict[str, str] = {}
            plus_ivs: list[TemplateInterval] = []
            minus_ivs: list[TemplateInterval] = []
            for i, (rid, seq) in enumerate(zip(ood_data.row_id, ood_data.sequences, strict=True)):
                cname = f"ood_{i:06d}"
                contigs[cname] = seq
                plus_ivs.append(
                    TemplateInterval(chrom=cname, start=0, end=win_len, name=rid, strand="+")
                )
                minus_ivs.append(
                    TemplateInterval(chrom=cname, start=0, end=win_len, name=rid, strand="-")
                )
            write_contigs_with_fai(contigs, mount_dir / "genome.fa")
            _write_template_bed_gz(mount_dir / "template.ood.bed.gz", [*plus_ivs, *minus_ivs])
            init_yaml = mount_dir / "ood_unlabeled.init.yaml"
            _write_yaml_atomic(
                init_yaml,
                {
                    "format": "seq2initiation_native_v1",
                    "species": suite_name,
                    "assembly": suite_name,
                    "genome_fasta": "genome.fa",
                    "template_bed": "template.ood.bed.gz",
                    "total_positions": 2 * n_ood * win_len,
                    "track_names": list(ood_data.track_names),
                },
            )
            labels_payload["bridged_native"] = np.asarray(True, dtype=np.bool_)
            labels_payload["n_windows"] = np.asarray(n_ood, dtype=np.int64)
            labels_payload["window_len"] = np.asarray(win_len, dtype=np.int64)
            labels_payload["total_positions"] = np.asarray(2 * n_ood * win_len, dtype=np.int64)
            _atomic_save_npz(labels_out, labels_payload)
            return init_yaml, labels_out, mount_dir

        rng = np.random.default_rng(seed)
        perm = rng.permutation(n_ood).astype(np.int64) if n_ood > 1 else canon_idx
        inputs_out = suite_dir / f"{suite_name}_inputs_unlabeled.npz"
        inputs_payload = _slice_windowed_dict(
            ood_data, perm, include_targets=False, include_auxiliaries=False
        )
        _atomic_save_npz(inputs_out, inputs_payload)
        _atomic_save_npz(labels_out, labels_payload)
        return inputs_out, labels_out, None

    # Native / EPIC archive / multi-species OOD suite
    ood_sources = _resolve_native_sources(suite_path, fmt, role="ood", config=config)
    mount_dir = suite_dir / "inputs"
    ood_yaml, ood_fasta_by_species, ood_species_slices = _write_native_bundle(
        ood_sources,
        out_dir=mount_dir,
        yaml_name="ood_unlabeled.init.yaml",
        bed_name="template.ood.bed.gz",
        is_multi=len(ood_sources) > 1 or fmt == "multi_species",
        include_targets_and_aux=False,
    )
    _write_native_labels_npz(ood_sources, ood_fasta_by_species, ood_species_slices, labels_out)
    return ood_yaml, labels_out, mount_dir


__all__ = [
    "TemplateInterval",
    "prepare_seq2initiation_dataset",
    "prepare_seq2initiation_ood_suite",
    "read_epic_binary_track",
    "read_epic_mask",
    "read_template_bed",
    "validate_and_unpermute_seq2initiation_predictions",
]
