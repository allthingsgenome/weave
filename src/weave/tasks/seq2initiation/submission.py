"""EPIC `.txt.gz` submission writer, strict validator, and streaming RLE `.bed.gz` converter."""

from __future__ import annotations

import errno
import gzip
import os
import re
import stat
import tempfile
from pathlib import Path
from typing import IO, Any, BinaryIO

import numpy as np

from weave.paths import PathContainmentError, SymlinkViolationError, assert_no_symlinks
from weave.tasks.profile_stats import quantize_unit_interval
from weave.tasks.seq2initiation.data import read_template_bed

_EPIC_LINE_RE = re.compile(r"^(0(\.[0-9]{0,5})?|1(\.0{0,5})?)$")
_WRITE_CHUNK = 262_144
_MAX_BYTES_PER_LINE = 9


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


def _power_of_ten_decimals(score_scale: int) -> int | None:
    if score_scale < 10:
        return None
    val = score_scale
    decimals = 0
    while val % 10 == 0:
        val //= 10
        decimals += 1
    return decimals if val == 1 else None


def _format_quantized_chunk(chunk_bins: np.ndarray, *, score_scale: int) -> list[str]:
    decimals = _power_of_ten_decimals(score_scale)
    if decimals is not None:
        fmt_width = decimals
        out: list[str] = []
        for b in chunk_bins.tolist():
            if b == 0:
                out.append("0")
            elif b == score_scale:
                out.append("1")
            else:
                out.append(f"0.{b:0{fmt_width}d}".rstrip("0"))
        return out

    scale_f = float(score_scale)
    out = []
    for b in chunk_bins.tolist():
        if b == 0:
            out.append("0")
        elif b == score_scale:
            out.append("1")
        else:
            out.append(f"{b / scale_f:.5f}".rstrip("0").rstrip("."))
    return out


def _is_zero_token(token: str) -> bool:
    if token == "0":
        return True
    try:
        return float(token) == 0.0
    except ValueError:
        return False


def write_epic_submission(
    preds_1d: np.ndarray,
    out_path: Path,
    *,
    score_scale: int = 100_000,
) -> dict[str, Any]:
    """Quantize `[0, 1]` 1D predictions and write trimmed-decimal EPIC `.txt[.gz]` atomically."""
    arr = np.asarray(preds_1d, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"Expected 1D predictions array, got shape {arr.shape}")

    bins, _ = quantize_unit_interval(arr, score_scale=score_scale)
    _check_dst_not_symlink(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    use_gz = out_path.suffix.lower() == ".gz"
    n_positions = int(bins.size)
    n_nonzero = int(np.count_nonzero(bins))
    uncompressed_bytes = 0

    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=out_path.parent,
            prefix=f".{out_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as raw_tmp:
            tmp_path = Path(raw_tmp.name)
            writer: IO[bytes] | gzip.GzipFile = (
                gzip.GzipFile(fileobj=raw_tmp, mode="wb") if use_gz else raw_tmp.file
            )
            try:
                for start in range(0, n_positions, _WRITE_CHUNK):
                    end = min(start + _WRITE_CHUNK, n_positions)
                    lines = _format_quantized_chunk(bins[start:end], score_scale=score_scale)
                    payload = ("\n".join(lines) + "\n").encode("ascii")
                    writer.write(payload)
                    uncompressed_bytes += len(payload)
            finally:
                if use_gz:
                    writer.close()
            raw_tmp.flush()
            os.fsync(raw_tmp.fileno())
        os.replace(tmp_path, out_path)
        tmp_path = None
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)

    compressed_bytes = int(out_path.stat().st_size)
    return {
        "path": str(out_path),
        "n_positions": n_positions,
        "n_nonzero": n_nonzero,
        "uncompressed_bytes": uncompressed_bytes,
        "compressed_bytes": compressed_bytes,
        "score_scale": int(score_scale),
    }


def validate_epic_submission(path: Path, expected_length: int) -> dict[str, Any]:
    """Validate EPIC submission line count, uncompressed byte cap (`<= 9 * N`), and regex."""
    if expected_length < 0:
        raise ValueError(f"expected_length must be >= 0, got {expected_length}")

    assert_no_symlinks(path)
    is_gz = _is_gzip_file(path)
    compressed_bytes = int(path.stat().st_size)
    max_uncompressed = expected_length * _MAX_BYTES_PER_LINE

    line_count = 0
    uncompressed_bytes = 0
    n_nonzero = 0
    min_val: float | None = None
    max_val: float | None = None

    with _open_regular_nofollow(path) as raw_in:
        stream: BinaryIO | gzip.GzipFile = (
            gzip.GzipFile(fileobj=raw_in, mode="rb") if is_gz else raw_in
        )
        try:
            for raw_line in stream:
                uncompressed_bytes += len(raw_line)
                if uncompressed_bytes > max_uncompressed:
                    raise ValueError(
                        f"EPIC submission {path} exceeds uncompressed byte cap "
                        f"({uncompressed_bytes} > {max_uncompressed})"
                    )
                line_count += 1
                if line_count > expected_length:
                    raise ValueError(
                        f"EPIC submission {path} line count exceeds expected {expected_length}"
                    )
                try:
                    line = raw_line.decode("utf-8").rstrip("\r\n")
                except UnicodeDecodeError as exc:
                    raise ValueError(
                        f"Invalid UTF-8 on line {line_count} of EPIC submission {path}"
                    ) from exc

                if _EPIC_LINE_RE.fullmatch(line) is None:
                    raise ValueError(
                        f"Invalid EPIC submission score {line!r} at line {line_count} in {path}"
                    )
                val = float(line)
                if val > 0.0:
                    n_nonzero += 1
                min_val = val if min_val is None else min(min_val, val)
                max_val = val if max_val is None else max(max_val, val)
        finally:
            if is_gz:
                stream.close()

    if line_count != expected_length:
        raise ValueError(
            f"EPIC submission {path} line count ({line_count}) != expected ({expected_length})"
        )

    return {
        "path": str(path),
        "valid": True,
        "n_positions": line_count,
        "expected_length": expected_length,
        "uncompressed_bytes": uncompressed_bytes,
        "compressed_bytes": compressed_bytes,
        "n_nonzero": n_nonzero,
        "min_value": min_val,
        "max_value": max_val,
    }


def convert_submission_to_bed(
    sub_path: Path,
    template_bed: Path,
    out_bed_gz: Path,
    *,
    skip_zeros: bool = False,
) -> int:
    """Convert an EPIC 1-value-per-line submission + template BED into RLE 6-column BED[.gz]."""
    intervals = read_template_bed(template_bed)
    assert_no_symlinks(sub_path)
    _check_dst_not_symlink(out_bed_gz)
    out_bed_gz.parent.mkdir(parents=True, exist_ok=True)

    sub_is_gz = _is_gzip_file(sub_path)
    out_is_gz = out_bed_gz.suffix.lower() == ".gz"
    n_rows_written = 0

    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=out_bed_gz.parent,
            prefix=f".{out_bed_gz.name}.",
            suffix=".tmp",
            delete=False,
        ) as raw_tmp:
            tmp_path = Path(raw_tmp.name)
            bed_writer: IO[bytes] | gzip.GzipFile = (
                gzip.GzipFile(fileobj=raw_tmp, mode="wb") if out_is_gz else raw_tmp.file
            )
            try:
                cur_chrom: str | None = None
                cur_start = 0
                cur_end = 0
                cur_val = ""
                cur_strand = ""

                def _flush_run() -> None:
                    nonlocal cur_chrom, n_rows_written
                    if cur_chrom is None:
                        return
                    if not (skip_zeros and _is_zero_token(cur_val)):
                        bed_line = (
                            f"{cur_chrom}\t{cur_start}\t{cur_end}\t.\t{cur_val}\t{cur_strand}\n"
                        ).encode()
                        bed_writer.write(bed_line)
                        n_rows_written += 1
                    cur_chrom = None

                with _open_regular_nofollow(sub_path) as raw_sub:
                    sub_stream: BinaryIO | gzip.GzipFile = (
                        gzip.GzipFile(fileobj=raw_sub, mode="rb") if sub_is_gz else raw_sub
                    )
                    try:
                        pos_consumed = 0
                        for iv in intervals:
                            for pos in range(iv.start, iv.end):
                                raw_line = sub_stream.readline()
                                if not raw_line:
                                    expected_total = sum(x.length for x in intervals)
                                    raise ValueError(
                                        f"Submission {sub_path} ended early at {pos_consumed} "
                                        f"positions (template expects {expected_total})"
                                    )
                                pos_consumed += 1
                                val_str = raw_line.decode("utf-8").strip()
                                if not val_str:
                                    raise ValueError(
                                        f"Empty score line at position {pos_consumed} in {sub_path}"
                                    )
                                if (
                                    cur_chrom == iv.chrom
                                    and cur_strand == iv.strand
                                    and cur_end == pos
                                    and cur_val == val_str
                                ):
                                    cur_end = pos + 1
                                else:
                                    _flush_run()
                                    cur_chrom = iv.chrom
                                    cur_start = pos
                                    cur_end = pos + 1
                                    cur_val = val_str
                                    cur_strand = iv.strand
                        _flush_run()

                        for trailing in sub_stream:
                            if trailing.strip():
                                raise ValueError(
                                    f"Submission {sub_path} has extra lines beyond template "
                                    f"length ({pos_consumed})"
                                )
                    finally:
                        if sub_is_gz:
                            sub_stream.close()
            finally:
                if out_is_gz:
                    bed_writer.close()
            raw_tmp.flush()
            os.fsync(raw_tmp.fileno())
        os.replace(tmp_path, out_bed_gz)
        tmp_path = None
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)

    return n_rows_written


__all__ = [
    "convert_submission_to_bed",
    "validate_epic_submission",
    "write_epic_submission",
]
