"""Pure-Python case-preserving FASTA + `.fai` reader/writer and RC helpers."""

from __future__ import annotations

import errno
import gzip
import os
import stat
import tempfile
import weakref
from collections.abc import Collection, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import IO, BinaryIO

from weave.paths import (
    PathContainmentError,
    SymlinkViolationError,
    assert_no_symlinks,
    atomic_write_text,
)

_COMPLEMENT_TABLE = str.maketrans(
    "ACGTURYKMSWBDHVNacgturykmswbdhvn",
    "TGCAAYRMKSWVHDBNtgcaayrmkswvhdbn",
)
_DEFAULT_LINE_WIDTH = 80


@dataclass(frozen=True)
class _FaiEntry:
    length: int
    offset: int
    line_bases: int
    line_width: int


def reverse_complement_preserve_case(seq: str) -> str:
    """Return DNA/RNA IUPAC reverse complement of `seq`, preserving upper/lowercase."""
    return seq.translate(_COMPLEMENT_TABLE)[::-1]


def _check_dst_not_symlink(path: Path) -> None:
    if os.path.islink(path):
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
            raise PathContainmentError(f"Non-regular FASTA file disallowed: {path}")
        return os.fdopen(fd, "rb")
    except Exception:
        os.close(fd)
        raise


def _is_gzip_file(path: Path) -> bool:
    with _open_regular_nofollow(path) as handle:
        return handle.read(2) == b"\x1f\x8b"


def _format_fai_lines(records: list[tuple[str, _FaiEntry]]) -> str:
    return "".join(
        f"{name}\t{entry.length}\t{entry.offset}\t{entry.line_bases}\t{entry.line_width}\n"
        for name, entry in records
    )


def _flush_fasta_contig(
    out_handle: IO[bytes],
    byte_offset: int,
    contig_name: str,
    first_base_offset: int,
    contig_len: int,
    line_buf: bytearray,
    line_width: int,
    fai_records: list[tuple[str, _FaiEntry]],
    lengths: dict[str, int],
) -> int:
    if line_buf:
        out_handle.write(line_buf)
        out_handle.write(b"\n")
        byte_offset += len(line_buf) + 1
        line_buf.clear()
    if contig_len > 0:
        fai_line_bases = min(line_width, contig_len)
        fai_line_width = fai_line_bases + 1
    else:
        fai_line_bases = 0
        fai_line_width = 0
    fai_records.append(
        (
            contig_name,
            _FaiEntry(
                length=contig_len,
                offset=first_base_offset,
                line_bases=fai_line_bases,
                line_width=fai_line_width,
            ),
        )
    )
    lengths[contig_name] = contig_len
    return byte_offset


def write_fasta_subset_with_fai(
    src_fasta: Path,
    keep_contigs: Collection[str],
    dst_fasta: Path,
    *,
    line_width: int = _DEFAULT_LINE_WIDTH,
) -> dict[str, int]:
    """Stream `keep_contigs` from `.fa`/`.fa.gz` into `dst_fasta` (80-bp wrapped) + `.fai`."""
    if line_width < 1:
        raise ValueError(f"line_width must be >= 1, got {line_width}")
    assert_no_symlinks(src_fasta)
    fai_path = Path(f"{dst_fasta}.fai")
    _check_dst_not_symlink(dst_fasta)
    _check_dst_not_symlink(fai_path)
    dst_fasta.parent.mkdir(parents=True, exist_ok=True)

    keep_set = set(keep_contigs)
    is_gz = _is_gzip_file(src_fasta)
    lengths: dict[str, int] = {}
    fai_records: list[tuple[str, _FaiEntry]] = []

    tmp_fa: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=dst_fasta.parent,
            prefix=f".{dst_fasta.name}.",
            suffix=".tmp",
            delete=False,
        ) as out_handle:
            tmp_fa = Path(out_handle.name)
            byte_offset = 0
            active_name: str | None = None
            first_base_offset = 0
            contig_len = 0
            line_buf = bytearray()

            with _open_regular_nofollow(src_fasta) as raw_in:
                stream: BinaryIO | gzip.GzipFile = (
                    gzip.GzipFile(fileobj=raw_in, mode="rb") if is_gz else raw_in
                )
                try:
                    for raw_line in stream:
                        if raw_line.startswith(b">"):
                            if active_name is not None:
                                byte_offset = _flush_fasta_contig(
                                    out_handle,
                                    byte_offset,
                                    active_name,
                                    first_base_offset,
                                    contig_len,
                                    line_buf,
                                    line_width,
                                    fai_records,
                                    lengths,
                                )
                                active_name = None
                            header_bytes = raw_line[1:].strip()
                            if not header_bytes:
                                raise ValueError(f"Empty FASTA header in {src_fasta}")
                            contig_name = header_bytes.split(None, 1)[0].decode("utf-8")
                            if contig_name in keep_set:
                                if contig_name in lengths:
                                    raise ValueError(
                                        f"Duplicate kept contig {contig_name!r} in {src_fasta}"
                                    )
                                header_out = f">{contig_name}\n".encode()
                                out_handle.write(header_out)
                                byte_offset += len(header_out)
                                active_name = contig_name
                                first_base_offset = byte_offset
                                contig_len = 0
                                line_buf.clear()
                        elif active_name is not None:
                            cleaned = raw_line.strip()
                            if b" " in cleaned or b"\t" in cleaned:
                                cleaned = b"".join(cleaned.split())
                            if not cleaned:
                                continue
                            contig_len += len(cleaned)
                            line_buf.extend(cleaned)
                            while len(line_buf) >= line_width:
                                out_handle.write(line_buf[:line_width])
                                out_handle.write(b"\n")
                                byte_offset += line_width + 1
                                del line_buf[:line_width]
                finally:
                    if is_gz:
                        stream.close()

            if active_name is not None:
                byte_offset = _flush_fasta_contig(
                    out_handle,
                    byte_offset,
                    active_name,
                    first_base_offset,
                    contig_len,
                    line_buf,
                    line_width,
                    fai_records,
                    lengths,
                )

            out_handle.flush()
            os.fsync(out_handle.fileno())

        os.replace(tmp_fa, dst_fasta)
        tmp_fa = None
    finally:
        if tmp_fa is not None and tmp_fa.exists():
            tmp_fa.unlink(missing_ok=True)

    atomic_write_text(fai_path, _format_fai_lines(fai_records))
    return lengths


def write_contigs_with_fai(
    contigs: Mapping[str, str],
    dst_fasta: Path,
    *,
    line_width: int = _DEFAULT_LINE_WIDTH,
) -> Path:
    """Write `contigs` (case-preserved, 80-bp wrapped) and its `.fai` index atomically."""
    if line_width < 1:
        raise ValueError(f"line_width must be >= 1, got {line_width}")
    fai_path = Path(f"{dst_fasta}.fai")
    _check_dst_not_symlink(dst_fasta)
    _check_dst_not_symlink(fai_path)
    dst_fasta.parent.mkdir(parents=True, exist_ok=True)

    fai_records: list[tuple[str, _FaiEntry]] = []
    tmp_fa: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=dst_fasta.parent,
            prefix=f".{dst_fasta.name}.",
            suffix=".tmp",
            delete=False,
        ) as out_handle:
            tmp_fa = Path(out_handle.name)
            byte_offset = 0
            for raw_name, raw_seq in contigs.items():
                contig_name = raw_name.strip().split(None, 1)[0]
                if not contig_name:
                    raise ValueError("Contig name cannot be empty")
                header_out = f">{contig_name}\n".encode()
                out_handle.write(header_out)
                byte_offset += len(header_out)
                first_base_offset = byte_offset

                seq_str = (
                    "".join(raw_seq.split()) if any(ch.isspace() for ch in raw_seq) else raw_seq
                )
                seq_bytes = seq_str.encode("ascii")
                contig_len = len(seq_bytes)
                for start in range(0, contig_len, line_width):
                    chunk = seq_bytes[start : start + line_width]
                    out_handle.write(chunk)
                    out_handle.write(b"\n")
                    byte_offset += len(chunk) + 1

                if contig_len > 0:
                    fai_line_bases = min(line_width, contig_len)
                    fai_line_width = fai_line_bases + 1
                else:
                    fai_line_bases = 0
                    fai_line_width = 0
                fai_records.append(
                    (
                        contig_name,
                        _FaiEntry(
                            length=contig_len,
                            offset=first_base_offset,
                            line_bases=fai_line_bases,
                            line_width=fai_line_width,
                        ),
                    )
                )

            out_handle.flush()
            os.fsync(out_handle.fileno())

        os.replace(tmp_fa, dst_fasta)
        tmp_fa = None
    finally:
        if tmp_fa is not None and tmp_fa.exists():
            tmp_fa.unlink(missing_ok=True)

    atomic_write_text(fai_path, _format_fai_lines(fai_records))
    return dst_fasta


def _parse_fai_file(fai_path: Path) -> dict[str, _FaiEntry]:
    entries: dict[str, _FaiEntry] = {}
    with _open_regular_nofollow(fai_path) as handle:
        for raw_line in handle:
            line = raw_line.decode("utf-8").strip()
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) < 5:
                raise ValueError(f"Malformed .fai line in {fai_path}: {line!r}")
            name = parts[0]
            entries[name] = _FaiEntry(
                length=int(parts[1]),
                offset=int(parts[2]),
                line_bases=int(parts[3]),
                line_width=int(parts[4]),
            )
    return entries


def _scan_unindexed_fasta(fasta_path: Path) -> dict[str, _FaiEntry]:
    entries: dict[str, _FaiEntry] = {}
    with _open_regular_nofollow(fasta_path) as handle:
        byte_offset = 0
        active_name: str | None = None
        first_base_offset = 0
        contig_len = 0
        line_bases = 0
        line_width = 0
        saw_short_line = False

        for raw_line in handle:
            line_bytes_len = len(raw_line)
            if raw_line.startswith(b">"):
                if active_name is not None:
                    entries[active_name] = _FaiEntry(
                        length=contig_len,
                        offset=first_base_offset,
                        line_bases=line_bases,
                        line_width=line_width,
                    )
                header = raw_line[1:].strip()
                if not header:
                    raise ValueError(f"Empty FASTA header in {fasta_path}")
                active_name = header.split(None, 1)[0].decode("utf-8")
                if active_name in entries:
                    raise ValueError(f"Duplicate contig {active_name!r} in {fasta_path}")
                byte_offset += line_bytes_len
                first_base_offset = byte_offset
                contig_len = 0
                line_bases = 0
                line_width = 0
                saw_short_line = False
                continue

            if active_name is not None:
                stripped = raw_line.rstrip(b"\r\n")
                if not stripped:
                    if contig_len > 0:
                        saw_short_line = True
                    byte_offset += line_bytes_len
                    continue
                if saw_short_line:
                    raise ValueError(
                        f"Non-uniform FASTA line lengths in {fasta_path} for contig {active_name!r}"
                    )
                if line_bases == 0:
                    line_bases = len(stripped)
                    line_width = line_bytes_len
                elif len(stripped) < line_bases:
                    saw_short_line = True
                elif len(stripped) != line_bases or line_bytes_len != line_width:
                    raise ValueError(
                        f"Non-uniform FASTA line lengths in {fasta_path} for contig {active_name!r}"
                    )
                contig_len += len(stripped)
            byte_offset += line_bytes_len

        if active_name is not None:
            entries[active_name] = _FaiEntry(
                length=contig_len,
                offset=first_base_offset,
                line_bases=line_bases,
                line_width=line_width,
            )
    return entries


class IndexedFasta:
    """$O(1)$-seek case-preserving FASTA reader backed by `.fai` and `os.pread`."""

    def __init__(self, fasta_path: Path) -> None:
        self.fasta_path = fasta_path
        self.fai_path = Path(f"{fasta_path}.fai")
        assert_no_symlinks(fasta_path)
        if _is_gzip_file(fasta_path):
            raise ValueError(
                "IndexedFasta requires an uncompressed FASTA (.fa) with .fai, "
                f"got gzip: {fasta_path}"
            )
        if self.fai_path.exists() or os.path.islink(self.fai_path):
            assert_no_symlinks(self.fai_path)
            self._entries = _parse_fai_file(self.fai_path)
        else:
            self._entries = _scan_unindexed_fasta(fasta_path)

        try:
            fd = os.open(fasta_path, os.O_RDONLY | os.O_NOFOLLOW)
        except OSError as exc:
            if exc.errno == errno.ELOOP:
                raise SymlinkViolationError(f"Symlink disallowed on open: {fasta_path}") from exc
            raise
        try:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode):
                raise PathContainmentError(f"Non-regular FASTA file disallowed: {fasta_path}")
        except Exception:
            os.close(fd)
            raise

        self._fd: int | None = fd
        self._finalizer = weakref.finalize(self, os.close, fd)

    @property
    def contig_lengths(self) -> dict[str, int]:
        """Return `{contig_name: length}` for all indexed contigs."""
        return {name: entry.length for name, entry in self._entries.items()}

    def fetch(self, contig: str, start: int, end: int, strand: str = "+") -> str:
        """Fetch `5'->3'` sequence on `strand` (`'+'` or `'-'`) over `[start, end)`."""
        if self._fd is None:
            raise ValueError("IndexedFasta is closed")
        if contig not in self._entries:
            raise KeyError(f"Unknown contig {contig!r} in {self.fasta_path}")
        if strand not in ("+", "-"):
            raise ValueError(f"Invalid strand {strand!r}; expected '+' or '-'")
        entry = self._entries[contig]
        if start < 0 or end < start or end > entry.length:
            raise ValueError(
                f"Interval {contig}:{start}-{end} out of bounds for contig length {entry.length}"
            )
        if start == end:
            return ""
        if entry.line_bases <= 0 or entry.line_width <= 0:
            raise ValueError(f"Invalid .fai line geometry for contig {contig!r}: {entry}")

        start_line = start // entry.line_bases
        start_col = start % entry.line_bases
        start_byte = entry.offset + start_line * entry.line_width + start_col

        end_last = end - 1
        end_line = end_last // entry.line_bases
        end_col = end_last % entry.line_bases
        end_byte = entry.offset + end_line * entry.line_width + end_col + 1

        n_bytes = end_byte - start_byte
        chunks: list[bytes] = []
        remaining = n_bytes
        pos = start_byte
        while remaining > 0:
            chunk = os.pread(self._fd, remaining, pos)
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
            pos += len(chunk)
        raw = b"".join(chunks).translate(None, b"\r\n")
        seq = raw.decode("ascii")
        if len(seq) != end - start:
            raise ValueError(
                f"Short or corrupt FASTA read for {contig}:{start}-{end}: "
                f"expected {end - start} bases, got {len(seq)}"
            )
        if strand == "-":
            return reverse_complement_preserve_case(seq)
        return seq

    def close(self) -> None:
        """Close the underlying FASTA file descriptor."""
        if self._fd is not None:
            self._fd = None
            self._finalizer()

    def __enter__(self) -> IndexedFasta:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


__all__ = [
    "IndexedFasta",
    "reverse_complement_preserve_case",
    "write_contigs_with_fai",
    "write_fasta_subset_with_fai",
]
