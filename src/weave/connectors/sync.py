"""Chunked SHA-256 staging transfers and atomic K=2 periodic checkpoint mirroring."""

from __future__ import annotations

import contextlib
import errno
import gzip
import hashlib
import json
import os
import posixpath
import re
import shutil
import stat
import tarfile
import tempfile
import threading
import time
import uuid
import zlib
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from weave.connectors.base import SyncIntegrityError, VerifiedManifest
from weave.paths import (
    PathContainmentError,
    SymlinkViolationError,
    assert_no_symlinks,
    atomic_replace_dir_nofollow,
    atomic_write_text,
    copy_tree_nofollow,
    hash_directory_tree,
    is_excluded_relative_path,
    open_dir_nofollow,
)
from weave.types import CheckpointMirrorRecord, canonical_json

DEFAULT_MAX_CHUNK_BYTES = 10 * 1024 * 1024
MAX_TAR_MEMBERS = 100_000
MAX_TAR_UNCOMPRESSED_BYTES = 8 * 1024 * 1024 * 1024
DEFAULT_IGNORE_SUFFIXES: tuple[str, ...] = (".tmp", ".part", ".partial", ".swp")
_MANIFEST_FILENAME = "manifest.sha256"
_ARCHIVE_FILENAME = "archive.tar.gz"
_SNAP_DIR_RE = re.compile(r"^snap_(\d+)(?:_.*)?$")
_ARCHIVE_EXCEPTIONS: tuple[type[BaseException], ...] = (
    tarfile.TarError,
    EOFError,
    gzip.BadGzipFile,
    zlib.error,
    OSError,
)


class RemoteFileDigest(BaseModel):
    """Metadata and SHA-256 digest for a single checkpoint file."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    path: str = Field(min_length=1)
    size: int = Field(ge=0)
    sha256: str = Field(min_length=1)
    mtime_ns: int | None = None


class RemoteCheckpointProbe(BaseModel):
    """Normalized remote checkpoint fingerprint ignoring partial temp files."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    fingerprint: str = Field(min_length=1)
    tree_sha256: str | None = None
    total_bytes: int = Field(default=0, ge=0)
    file_count: int = Field(default=0, ge=0)
    files: dict[str, RemoteFileDigest] = Field(default_factory=dict)


def _open_regular_file_nofollow(path: Path) -> tuple[int, os.stat_result]:
    """Open `path` with `O_NOFOLLOW | O_NONBLOCK`, failing closed on symlinks or special files."""
    if os.path.islink(path):
        raise SymlinkViolationError(f"Symlink disallowed: {path}")
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise SymlinkViolationError(f"Symlink disallowed on open: {path}") from exc
        if exc.errno == errno.ENXIO:
            raise PathContainmentError(f"Non-regular file disallowed: {path}") from exc
        raise
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise PathContainmentError(f"Non-regular file disallowed: {path}")
        return fd, st
    except BaseException:
        os.close(fd)
        raise


def _sha256_regular_file(path: Path) -> tuple[int, str, os.stat_result]:
    fd, st = _open_regular_file_nofollow(path)
    hasher = hashlib.sha256()
    total = 0
    try:
        while chunk := os.read(fd, 65536):
            total += len(chunk)
            hasher.update(chunk)
        return total, hasher.hexdigest(), st
    finally:
        os.close(fd)


def _copy_tree_safe(
    src_root: Path,
    dst_root: Path,
    *,
    exclude_dirs: frozenset[str] = frozenset(),
    anchor_root: Path | None = None,
) -> tuple[int, int]:
    """Copy `src_root` to `dst_root` with `dir_fd`-anchored `O_NOFOLLOW` operations."""
    return copy_tree_nofollow(
        src_root,
        dst_root,
        exclude_dirs=exclude_dirs,
        anchor_root=anchor_root,
    )


def _atomic_replace_dir(
    staged_dir: Path,
    target_dir: Path,
    *,
    anchor_root: Path | None = None,
) -> None:
    """Replace `target_dir` with `staged_dir` atomically via `dir_fd`-anchored swap."""
    atomic_replace_dir_nofollow(staged_dir, target_dir, anchor_root=anchor_root)


def _add_regular_file_to_tar(tf: tarfile.TarFile, src_file: Path, arcname: str) -> int:
    fd, st = _open_regular_file_nofollow(src_file)
    try:
        info = tarfile.TarInfo(name=arcname)
        info.type = tarfile.REGTYPE
        info.size = st.st_size
        info.mode = stat.S_IMODE(st.st_mode)
        info.mtime = 0
        info.uid = 0
        info.gid = 0
        info.uname = ""
        info.gname = ""
        with os.fdopen(fd, "rb", closefd=False) as fileobj:
            tf.addfile(info, fileobj=fileobj)
        return int(st.st_size)
    finally:
        os.close(fd)


def pack_chunked_archive(
    src: Path,
    out_dir: Path,
    *,
    max_chunk_bytes: int = DEFAULT_MAX_CHUNK_BYTES,
    exclude_dirs: frozenset[str] = frozenset(),
) -> Path:
    """Pack `src` into deterministic `.tar.gz` chunks (`<= max_chunk_bytes`) + `manifest.sha256`."""
    if max_chunk_bytes < 1:
        raise ValueError(f"max_chunk_bytes must be >= 1, got {max_chunk_bytes}")
    if not os.path.lexists(src):
        raise FileNotFoundError(src)
    assert_no_symlinks(src, exclude_dirs=exclude_dirs)
    if os.path.islink(out_dir):
        raise SymlinkViolationError(f"Output directory cannot be a symlink: {out_dir}")

    out_dir.mkdir(parents=True, exist_ok=True)
    archive_tmp = out_dir / f".{_ARCHIVE_FILENAME}.{uuid.uuid4().hex[:12]}.tmp"
    payload_bytes = 0
    file_count = 0

    try:
        with (
            archive_tmp.open("wb") as raw_out,
            gzip.GzipFile(
                filename="", mode="wb", fileobj=raw_out, compresslevel=1, mtime=0
            ) as gz_out,
            tarfile.open(fileobj=gz_out, mode="w") as tf,
        ):
            if src.is_file():
                source_kind = "file"
                payload_bytes += _add_regular_file_to_tar(tf, src, src.name)
                file_count = 1
                _, tree_sha256, _ = _sha256_regular_file(src)
            elif src.is_dir():
                source_kind = "dir"
                tree_sha256 = hash_directory_tree(src, exclude_dirs=exclude_dirs)
                entries: list[tuple[str, bool, Path]] = []
                for dirpath, dirnames, filenames in os.walk(src, followlinks=False):
                    cur = Path(dirpath)
                    rel_dir = cur.relative_to(src)
                    kept: list[str] = []
                    for dname in sorted(dirnames):
                        cand = cur / dname
                        if os.path.islink(cand):
                            raise SymlinkViolationError(f"Symlinked directory disallowed: {cand}")
                        cand_rel = (rel_dir / dname).as_posix() if rel_dir != Path(".") else dname
                        if not is_excluded_relative_path(cand_rel, exclude_dirs):
                            kept.append(dname)
                    dirnames[:] = kept

                    if rel_dir != Path("."):
                        entries.append((rel_dir.as_posix(), True, cur))

                    for fname in sorted(filenames):
                        cand_file = cur / fname
                        if os.path.islink(cand_file):
                            raise SymlinkViolationError(f"Symlinked file disallowed: {cand_file}")
                        cand_rel = (rel_dir / fname).as_posix() if rel_dir != Path(".") else fname
                        if is_excluded_relative_path(cand_rel, exclude_dirs):
                            continue
                        entries.append((cand_rel, False, cand_file))

                entries.sort(key=lambda item: (item[0], 0 if item[1] else 1))
                for rel_posix, is_dir, full_path in entries:
                    if is_dir:
                        dinfo = tarfile.TarInfo(name=rel_posix)
                        dinfo.type = tarfile.DIRTYPE
                        dinfo.mode = 0o755
                        dinfo.mtime = 0
                        dinfo.uid = 0
                        dinfo.gid = 0
                        dinfo.uname = ""
                        dinfo.gname = ""
                        tf.addfile(dinfo)
                    else:
                        payload_bytes += _add_regular_file_to_tar(tf, full_path, rel_posix)
                        file_count += 1
            else:
                raise PathContainmentError(f"Unsupported non-regular source path: {src}")

        archive_size = archive_tmp.stat().st_size
        archive_hasher = hashlib.sha256()
        chunks_meta: list[dict[str, Any]] = []

        # Remove any stale chunk files from previous runs in out_dir.
        for old_chunk in out_dir.glob("chunk_*.bin"):
            if not os.path.islink(old_chunk):
                old_chunk.unlink(missing_ok=True)

        with archive_tmp.open("rb") as archive_in:
            idx = 0
            while True:
                data = archive_in.read(max_chunk_bytes)
                if not data and idx > 0:
                    break
                chunk_name = f"chunk_{idx:05d}.bin"
                chunk_path = out_dir / chunk_name
                chunk_tmp = out_dir / f".{chunk_name}.{uuid.uuid4().hex[:8]}.tmp"
                try:
                    with chunk_tmp.open("wb") as ch:
                        ch.write(data)
                        ch.flush()
                        os.fsync(ch.fileno())
                    os.replace(chunk_tmp, chunk_path)
                finally:
                    if chunk_tmp.exists():
                        chunk_tmp.unlink(missing_ok=True)
                archive_hasher.update(data)
                chunks_meta.append(
                    {
                        "index": idx,
                        "filename": chunk_name,
                        "size": len(data),
                        "sha256": hashlib.sha256(data).hexdigest(),
                    }
                )
                idx += 1
                if not data:
                    break

        manifest_payload = {
            "version": 1,
            "archive_name": _ARCHIVE_FILENAME,
            "archive_sha256": archive_hasher.hexdigest(),
            "tree_sha256": tree_sha256,
            "source_kind": source_kind,
            "total_bytes": archive_size,
            "payload_bytes": payload_bytes,
            "file_count": file_count,
            "max_chunk_bytes": max_chunk_bytes,
            "chunks": chunks_meta,
        }
        manifest_path = out_dir / _MANIFEST_FILENAME
        manifest_json = json.dumps(manifest_payload, indent=2, sort_keys=True) + "\n"
        atomic_write_text(manifest_path, manifest_json)
        return manifest_path
    finally:
        archive_tmp.unlink(missing_ok=True)


def _validate_chunk_filename(filename: Any, manifest_dir: Path) -> Path:
    if not isinstance(filename, str) or not filename:
        raise SyncIntegrityError(f"Invalid chunk filename in manifest: {filename!r}")
    if "/" in filename or "\\" in filename or "\x00" in filename or filename in {".", ".."}:
        raise PathContainmentError(f"Illegal chunk filename {filename!r}")
    chunk_path = manifest_dir / filename
    if chunk_path.parent.resolve() != manifest_dir.resolve():
        raise PathContainmentError(f"Chunk path escapes manifest directory: {chunk_path}")
    return chunk_path


def _validate_tar_member(member: tarfile.TarInfo, extract_dir: Path) -> None:
    if member.issym() or member.islnk():
        raise SymlinkViolationError(
            f"Disallowed symlink/hardlink in archive member: {member.name!r}"
        )
    if not (member.isreg() or member.isdir()):
        raise SyncIntegrityError(
            f"Unsupported non-regular archive member {member.name!r} (type={member.type!r})"
        )
    name = member.name
    if not name or "\x00" in name or "\\" in name or name.startswith("/"):
        raise PathContainmentError(f"Illegal archive member path: {name!r}")
    posix_parts = PurePosixPath(name).parts
    if any(part == ".." for part in posix_parts):
        raise PathContainmentError(f"Path traversal disallowed in archive member: {name!r}")
    normalized = posixpath.normpath(name)
    if normalized.startswith("../") or normalized == ".." or normalized.startswith("/"):
        raise PathContainmentError(f"Path traversal disallowed in archive member: {name!r}")
    # Lexical target check inside extract_dir.
    resolved_extract = extract_dir.resolve()
    candidate = (resolved_extract / normalized).resolve(strict=False)
    if not candidate.is_relative_to(resolved_extract):
        raise PathContainmentError(f"Archive member {name!r} escapes {resolved_extract}")


def unpack_and_verify_chunks(
    manifest_path: Path,
    dest_dir: Path,
    *,
    anchor_root: Path | None = None,
) -> Path:
    """Verify every chunk SHA-256, refuse symlinks/traversal/tar-bombs, and extract atomically."""
    if os.path.islink(manifest_path):
        raise SymlinkViolationError(f"Manifest path cannot be a symlink: {manifest_path}")
    if not manifest_path.is_file():
        raise FileNotFoundError(manifest_path)
    if os.path.islink(dest_dir):
        raise SymlinkViolationError(f"Destination path cannot be a symlink: {dest_dir}")

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise SyncIntegrityError(f"Malformed chunk manifest {manifest_path}: {exc}") from exc

    if not isinstance(manifest, dict):
        raise SyncIntegrityError("Chunk manifest must be a JSON object")
    chunks = manifest.get("chunks")
    if not isinstance(chunks, list) or not chunks:
        raise SyncIntegrityError("Chunk manifest contains no chunks")

    manifest_dir = manifest_path.parent
    expected_archive_sha = manifest.get("archive_sha256")
    expected_total_bytes = manifest.get("total_bytes")
    if not isinstance(expected_archive_sha, str) or len(expected_archive_sha) != 64:
        raise SyncIntegrityError("Chunk manifest missing valid archive_sha256")

    expanded_dest = dest_dir.expanduser()
    if anchor_root is not None and not expanded_dest.is_absolute():
        abs_dest = Path(os.path.abspath(str(anchor_root.expanduser().resolve() / expanded_dest)))
    else:
        abs_dest = Path(os.path.abspath(str(expanded_dest)))
    if os.path.islink(abs_dest):
        raise SymlinkViolationError(f"Destination path cannot be a symlink: {dest_dir}")
    if anchor_root is not None:
        resolved_anchor = anchor_root.expanduser().resolve()
        if not abs_dest.is_relative_to(resolved_anchor):
            raise PathContainmentError(
                f"Path {dest_dir} escapes anchor root {resolved_anchor}"
            )

    staging_root = Path(tempfile.mkdtemp(prefix=".weave_unpack_"))
    assembled_archive = staging_root / _ARCHIVE_FILENAME
    extract_dir = staging_root / "extracted"
    extract_dir.mkdir(parents=True, exist_ok=True)

    try:
        archive_hasher = hashlib.sha256()
        assembled_size = 0
        with assembled_archive.open("wb") as out_fh:
            for expected_idx, entry in enumerate(chunks):
                if not isinstance(entry, dict):
                    raise SyncIntegrityError(f"Invalid chunk entry at index {expected_idx}")
                if entry.get("index") != expected_idx:
                    raise SyncIntegrityError(
                        f"Non-contiguous chunk index {entry.get('index')!r} != {expected_idx}"
                    )
                chunk_path = _validate_chunk_filename(entry.get("filename"), manifest_dir)
                if not os.path.lexists(chunk_path):
                    raise SyncIntegrityError(f"Missing chunk file: {chunk_path}")

                fd, st = _open_regular_file_nofollow(chunk_path)
                chunk_hasher = hashlib.sha256()
                actual_size = 0
                try:
                    if st.st_size != entry.get("size"):
                        raise SyncIntegrityError(
                            f"Chunk {chunk_path.name} size mismatch: "
                            f"actual={st.st_size} != expected={entry.get('size')}"
                        )
                    while data := os.read(fd, 65536):
                        actual_size += len(data)
                        chunk_hasher.update(data)
                        archive_hasher.update(data)
                        out_fh.write(data)
                finally:
                    os.close(fd)

                if actual_size != entry.get("size"):
                    raise SyncIntegrityError(f"Chunk {chunk_path.name} truncated while reading")
                if chunk_hasher.hexdigest() != entry.get("sha256"):
                    raise SyncIntegrityError(
                        f"Chunk {chunk_path.name} SHA-256 mismatch: corrupted transfer"
                    )
                assembled_size += actual_size

        if expected_total_bytes is not None and assembled_size != expected_total_bytes:
            raise SyncIntegrityError(
                f"Assembled archive size mismatch: {assembled_size} != {expected_total_bytes}"
            )
        if archive_hasher.hexdigest() != expected_archive_sha:
            raise SyncIntegrityError("Assembled archive SHA-256 mismatch")

        try:
            with tarfile.open(assembled_archive, mode="r:gz") as tf:
                members: list[tarfile.TarInfo] = []
                total_uncompressed_bytes = 0
                for member in tf:
                    if len(members) >= MAX_TAR_MEMBERS:
                        raise SyncIntegrityError(
                            f"Archive member count exceeds limit ({MAX_TAR_MEMBERS})"
                        )
                    _validate_tar_member(member, extract_dir)
                    if member.isreg():
                        if member.size < 0:
                            raise SyncIntegrityError(
                                f"Archive member {member.name!r} has negative size"
                            )
                        total_uncompressed_bytes += int(member.size)
                        if total_uncompressed_bytes > MAX_TAR_UNCOMPRESSED_BYTES:
                            raise SyncIntegrityError(
                                "Archive uncompressed size exceeds limit "
                                f"({MAX_TAR_UNCOMPRESSED_BYTES} bytes)"
                            )
                    members.append(member)
                tf.extractall(extract_dir, members=members, filter="data")
        except _ARCHIVE_EXCEPTIONS as exc:
            raise SyncIntegrityError(f"Corrupted archive stream: {exc}") from exc

        assert_no_symlinks(extract_dir)
        expected_tree_sha = manifest.get("tree_sha256")
        source_kind = manifest.get("source_kind", "dir")
        if isinstance(expected_tree_sha, str) and expected_tree_sha:
            if source_kind == "file":
                extracted_files = list(extract_dir.iterdir())
                if len(extracted_files) != 1 or not extracted_files[0].is_file():
                    raise SyncIntegrityError("Expected single extracted file in archive")
                _, actual_file_sha, _ = _sha256_regular_file(extracted_files[0])
                if actual_file_sha != expected_tree_sha:
                    raise SyncIntegrityError("Extracted file SHA-256 mismatch")
            else:
                actual_tree_sha = hash_directory_tree(extract_dir)
                if actual_tree_sha != expected_tree_sha:
                    raise SyncIntegrityError("Extracted tree SHA-256 mismatch")

        atomic_replace_dir_nofollow(extract_dir, abs_dest, anchor_root=anchor_root)
        return dest_dir
    finally:
        shutil.rmtree(staging_root, ignore_errors=True)


def _is_ignored_name(name: str, ignore_suffixes: tuple[str, ...]) -> bool:
    return bool(ignore_suffixes) and name.endswith(ignore_suffixes)


def probe_checkpoint_directory(
    root: Path,
    *,
    ignore_suffixes: tuple[str, ...] = DEFAULT_IGNORE_SUFFIXES,
) -> RemoteCheckpointProbe | None:
    """Compute a deterministic checkpoint fingerprint while ignoring `.tmp`/`.part` files."""
    if not os.path.lexists(root):
        return None
    if os.path.islink(root):
        raise SymlinkViolationError(f"Symlink disallowed at checkpoint root: {root}")
    if not root.is_dir():
        raise NotADirectoryError(f"Expected checkpoint directory: {root}")

    entries: list[tuple[str, bool, Path]] = []
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        cur = Path(dirpath)
        kept_dirs: list[str] = []
        for dname in sorted(dirnames):
            cand = cur / dname
            if _is_ignored_name(dname, ignore_suffixes):
                continue
            if os.path.islink(cand):
                raise SymlinkViolationError(f"Symlinked directory disallowed: {cand}")
            kept_dirs.append(dname)
        dirnames[:] = kept_dirs

        rel_dir = cur.relative_to(root)
        if rel_dir != Path("."):
            entries.append((rel_dir.as_posix(), True, cur))

        for fname in sorted(filenames):
            if _is_ignored_name(fname, ignore_suffixes):
                continue
            cand_file = cur / fname
            if os.path.islink(cand_file):
                raise SymlinkViolationError(f"Symlinked file disallowed: {cand_file}")
            entries.append((cand_file.relative_to(root).as_posix(), False, cand_file))

    files: dict[str, RemoteFileDigest] = {}
    tree_hasher = hashlib.sha256()
    total_bytes = 0
    entries.sort(key=lambda item: (item[0], 0 if item[1] else 1))

    for rel_posix, is_dir, full_path in entries:
        rel_bytes = rel_posix.encode("utf-8")
        if is_dir:
            tree_hasher.update(b"D\x00" + rel_bytes + b"\x00")
            continue
        file_size, file_hex, st = _sha256_regular_file(full_path)
        file_digest = bytes.fromhex(file_hex)
        tree_hasher.update(
            b"F\x00"
            + rel_bytes
            + b"\x00"
            + str(file_size).encode("ascii")
            + b"\x00"
            + file_digest
            + b"\x00"
        )
        total_bytes += file_size
        files[rel_posix] = RemoteFileDigest(
            path=rel_posix,
            size=file_size,
            sha256=file_hex,
            mtime_ns=st.st_mtime_ns,
        )

    if not files:
        return None

    tree_sha256 = tree_hasher.hexdigest()
    fingerprint_payload = [
        {"path": item.path, "size": item.size, "sha256": item.sha256}
        for item in sorted(files.values(), key=lambda x: x.path)
    ]
    fingerprint = hashlib.sha256(canonical_json(fingerprint_payload).encode("utf-8")).hexdigest()
    return RemoteCheckpointProbe(
        fingerprint=fingerprint,
        tree_sha256=tree_sha256,
        total_bytes=total_bytes,
        file_count=len(files),
        files=files,
    )


def _normalize_probe_result(
    raw: Any,
    *,
    ignore_suffixes: tuple[str, ...],
) -> RemoteCheckpointProbe | None:
    """Normalize `remote_probe_fn()` return values while filtering `.tmp`/`.part` entries."""
    if raw is None:
        return None
    if isinstance(raw, RemoteCheckpointProbe):
        filtered = {
            k: v
            for k, v in raw.files.items()
            if not any(_is_ignored_name(part, ignore_suffixes) for part in PurePosixPath(k).parts)
        }
        if raw.files and not filtered:
            return None
        if filtered and len(filtered) != len(raw.files):
            fp_payload = [
                {"path": item.path, "size": item.size, "sha256": item.sha256}
                for item in sorted(filtered.values(), key=lambda x: x.path)
            ]
            fp = hashlib.sha256(canonical_json(fp_payload).encode("utf-8")).hexdigest()
            return RemoteCheckpointProbe(
                fingerprint=fp,
                tree_sha256=None,
                total_bytes=sum(item.size for item in filtered.values()),
                file_count=len(filtered),
                files=filtered,
            )
        return raw

    if isinstance(raw, str):
        if not raw or _is_ignored_name(raw, ignore_suffixes):
            return None
        return RemoteCheckpointProbe(fingerprint=raw)

    if isinstance(raw, Mapping):
        raw_files = raw.get("files")
        if raw_files is not None:
            parsed_files: dict[str, RemoteFileDigest] = {}
            if isinstance(raw_files, Mapping):
                items = list(raw_files.items())
            elif isinstance(raw_files, Sequence):
                items = [(str(entry["path"]), entry) for entry in raw_files if "path" in entry]
            else:
                raise TypeError(f"Unsupported probe files payload: {type(raw_files)}")

            for raw_path, meta in items:
                path_str = str(raw_path)
                if any(
                    _is_ignored_name(part, ignore_suffixes)
                    for part in PurePosixPath(path_str).parts
                ):
                    continue
                if isinstance(meta, RemoteFileDigest):
                    parsed_files[path_str] = meta
                elif isinstance(meta, Mapping):
                    parsed_files[path_str] = RemoteFileDigest(
                        path=path_str,
                        size=int(meta.get("size", 0)),
                        sha256=str(meta.get("sha256", "")),
                        mtime_ns=meta.get("mtime_ns"),
                    )
                elif isinstance(meta, str):
                    parsed_files[path_str] = RemoteFileDigest(path=path_str, size=0, sha256=meta)

            if not parsed_files:
                return None
            fp_payload = [
                {"path": item.path, "size": item.size, "sha256": item.sha256}
                for item in sorted(parsed_files.values(), key=lambda x: x.path)
            ]
            fp = hashlib.sha256(canonical_json(fp_payload).encode("utf-8")).hexdigest()
            return RemoteCheckpointProbe(
                fingerprint=fp,
                tree_sha256=raw.get("tree_sha256") if len(parsed_files) == len(items) else None,
                total_bytes=sum(item.size for item in parsed_files.values()),
                file_count=len(parsed_files),
                files=parsed_files,
            )

        fp_val = raw.get("fingerprint") or raw.get("sha256") or raw.get("manifest_sha256")
        if fp_val:
            return RemoteCheckpointProbe(
                fingerprint=str(fp_val),
                tree_sha256=raw.get("tree_sha256"),
                total_bytes=int(raw.get("total_bytes", 0)),
                file_count=int(raw.get("file_count", 0)),
            )
        return None

    raise TypeError(f"Unsupported remote_probe_fn() return type: {type(raw)}")


def _parse_snapshot_seq(name: str) -> int:
    match = _SNAP_DIR_RE.fullmatch(name)
    return int(match.group(1)) if match is not None else -1


def _scan_max_snapshot_seq(archive_dir: Path) -> int:
    if not archive_dir.is_dir():
        return 0
    max_seq = 0
    for entry in archive_dir.iterdir():
        if entry.is_dir():
            seq = _parse_snapshot_seq(entry.name)
            if seq > max_seq:
                max_seq = seq
    return max_seq


class CheckpointMirrorWorker:
    """Periodic daemon mirror syncing remote checkpoints atomically with K=2 snapshot retention."""

    def __init__(
        self,
        interval_s: float,
        remote_probe_fn: Callable[[], Any],
        pull_fn: Callable[[Path], Any],
        local_target_dir: Path,
        mirror_archive_dir: Path,
        *,
        keep_last: int = 2,
        on_mirror: Callable[[CheckpointMirrorRecord], None] | None = None,
        lab_id: str = "default",
        job_id: str = "job",
        lease_id: str | None = None,
        remote_path: str = "remote",
        ignore_suffixes: tuple[str, ...] = DEFAULT_IGNORE_SUFFIXES,
        stop_event: threading.Event | None = None,
        on_error: Callable[[Exception], None] | None = None,
        lease_expires_at_mono: float | None = None,
        pre_expiry_sync_s: float = 600.0,
        anchor_root: Path | None = None,
    ) -> None:
        if interval_s <= 0:
            raise ValueError(f"interval_s must be > 0, got {interval_s}")
        if keep_last < 1:
            raise ValueError(f"keep_last must be >= 1, got {keep_last}")
        if pre_expiry_sync_s < 0:
            raise ValueError(f"pre_expiry_sync_s must be >= 0, got {pre_expiry_sync_s}")
        self.interval_s = float(interval_s)
        self._remote_probe_fn = remote_probe_fn
        self._pull_fn = pull_fn
        self.local_target_dir = local_target_dir
        self.mirror_archive_dir = mirror_archive_dir
        self.keep_last = keep_last
        self._on_mirror = on_mirror
        self.lab_id = lab_id
        self.job_id = job_id
        self.lease_id = lease_id
        self.remote_path = remote_path
        self.ignore_suffixes = ignore_suffixes
        self._stop_event = stop_event or threading.Event()
        self._on_error = on_error
        self._lease_expires_at_mono = lease_expires_at_mono
        self._pre_expiry_sync_s = float(pre_expiry_sync_s)
        self._anchor_root = anchor_root

        self._sync_lock = threading.Lock()
        self._thread_lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._last_fingerprint: str | None = None
        self._snapshot_seq = _scan_max_snapshot_seq(self.mirror_archive_dir)
        self.last_error: Exception | None = None

    def start(self) -> None:
        """Start the periodic background daemon mirror thread."""
        with self._thread_lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop_event.clear()
            self._thread = threading.Thread(
                target=self._run_loop,
                name=f"weave-mirror-{self.job_id}",
                daemon=True,
            )
            self._thread.start()

    def stop(self, timeout_s: float = 5.0) -> None:
        """Signal the mirror thread to stop and wait up to `timeout_s` without holding locks."""
        self._stop_event.set()
        with self._thread_lock:
            thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=timeout_s)

    def _next_wait_s(self) -> float:
        wait_s = self.interval_s
        if self._lease_expires_at_mono is None or self._pre_expiry_sync_s <= 0.0:
            return wait_s
        rem_s = self._lease_expires_at_mono - time.monotonic()
        if rem_s <= self._pre_expiry_sync_s:
            # Inside the final pre-expiry window, tighten polling so the last epoch mirrors cleanly.
            return min(wait_s, max(1.0, min(120.0, self._pre_expiry_sync_s / 5.0)))
        until_pre_expiry = rem_s - self._pre_expiry_sync_s
        return min(wait_s, max(0.05, until_pre_expiry))

    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                self.sync_once()
            except Exception as exc:
                self.last_error = exc
                if self._on_error is not None:
                    with contextlib.suppress(Exception):
                        self._on_error(exc)
            wait_s = self._next_wait_s()
            if wait_s > 0.0 and self._stop_event.wait(timeout=wait_s):
                break

    def _verify_pulled_tree(
        self,
        staging_dir: Path,
        unpacked_dir: Path,
        probe: RemoteCheckpointProbe,
        pull_result: Any,
    ) -> tuple[Path, str, int, int]:
        manifest_candidate: Path | None = None
        if isinstance(pull_result, Path) and pull_result.name.endswith(".sha256"):
            manifest_candidate = pull_result
        elif (staging_dir / _MANIFEST_FILENAME).is_file():
            manifest_candidate = staging_dir / _MANIFEST_FILENAME

        if manifest_candidate is not None:
            unpack_and_verify_chunks(manifest_candidate, unpacked_dir)
            payload_dir = unpacked_dir
        else:
            payload_dir = staging_dir

        assert_no_symlinks(payload_dir)
        actual_probe = probe_checkpoint_directory(payload_dir, ignore_suffixes=())
        if actual_probe is None or actual_probe.file_count == 0:
            raise SyncIntegrityError("Pulled checkpoint directory is empty")

        if isinstance(pull_result, VerifiedManifest):
            if not pull_result.verified:
                raise SyncIntegrityError("pull_fn reported unverified manifest")
            if pull_result.sha256 != actual_probe.tree_sha256:
                raise SyncIntegrityError(
                    f"Pulled tree SHA-256 {actual_probe.tree_sha256} != "
                    f"VerifiedManifest.sha256 {pull_result.sha256}"
                )
        elif (
            isinstance(pull_result, str)
            and len(pull_result) == 64
            and pull_result != actual_probe.tree_sha256
        ):
            raise SyncIntegrityError(
                f"Pulled tree SHA-256 {actual_probe.tree_sha256} != expected {pull_result}"
            )

        if probe.files:
            if set(actual_probe.files) != set(probe.files):
                missing = sorted(set(probe.files) - set(actual_probe.files))
                extra = sorted(set(actual_probe.files) - set(probe.files))
                raise SyncIntegrityError(
                    f"Checkpoint file set mismatch (missing={missing}, extra={extra})"
                )
            for rel_path, expected in probe.files.items():
                actual_file = actual_probe.files[rel_path]
                if expected.size and actual_file.size != expected.size:
                    raise SyncIntegrityError(
                        f"Truncated/corrupted checkpoint file {rel_path}: "
                        f"size={actual_file.size} != expected={expected.size}"
                    )
                if expected.sha256 and actual_file.sha256 != expected.sha256:
                    raise SyncIntegrityError(
                        f"SHA-256 mismatch on pulled checkpoint file {rel_path}"
                    )

        if probe.tree_sha256 and actual_probe.tree_sha256 != probe.tree_sha256:
            raise SyncIntegrityError(
                f"Pulled checkpoint tree hash {actual_probe.tree_sha256} != "
                f"remote probe {probe.tree_sha256}"
            )

        assert actual_probe.tree_sha256 is not None
        return (
            payload_dir,
            actual_probe.tree_sha256,
            actual_probe.total_bytes,
            actual_probe.file_count,
        )

    def _prune_old_snapshots(self) -> None:
        snapshots = sorted(
            (
                p
                for p in self.mirror_archive_dir.iterdir()
                if p.is_dir() and _parse_snapshot_seq(p.name) >= 0
            ),
            key=lambda p: (_parse_snapshot_seq(p.name), p.name),
        )
        excess = len(snapshots) - self.keep_last
        for old_snap in snapshots[: max(0, excess)]:
            shutil.rmtree(old_snap, ignore_errors=True)

    def sync_once(self) -> CheckpointMirrorRecord | None:
        """Probe remote once; pull into staging, verify SHA-256, and rotate atomically."""
        with self._sync_lock:
            if self._stop_event.is_set():
                return None

            raw_probe = self._remote_probe_fn()
            if self._stop_event.is_set():
                return None

            probe = _normalize_probe_result(raw_probe, ignore_suffixes=self.ignore_suffixes)
            if probe is None or probe.fingerprint == self._last_fingerprint:
                return None

            mirror_fd = open_dir_nofollow(self.mirror_archive_dir, create=True)
            os.close(mirror_fd)
            staging_root = self.mirror_archive_dir / f".staging_{uuid.uuid4().hex[:12]}"
            pull_dir = staging_root / "pull"
            unpacked_dir = staging_root / "unpacked"
            pull_dir.mkdir(parents=True, exist_ok=True)

            try:
                if self._stop_event.is_set():
                    return None

                pull_result = self._pull_fn(pull_dir)
                if self._stop_event.is_set():
                    return None

                verified_dir, tree_sha, total_bytes, file_count = self._verify_pulled_tree(
                    pull_dir, unpacked_dir, probe, pull_result
                )
                if self._stop_event.is_set():
                    return None

                self._snapshot_seq += 1
                snapshot_dir = (
                    self.mirror_archive_dir / f"snap_{self._snapshot_seq:06d}_{tree_sha[:12]}"
                )
                os.replace(verified_dir, snapshot_dir)

                expanded_target = self.local_target_dir.expanduser()
                if self._anchor_root is not None and not expanded_target.is_absolute():
                    abs_target = Path(
                        os.path.abspath(
                            str(self._anchor_root.expanduser().resolve() / expanded_target)
                        )
                    )
                else:
                    abs_target = Path(os.path.abspath(str(expanded_target)))
                target_stage = staging_root / "target_stage"
                copy_tree_nofollow(snapshot_dir, target_stage)
                if hash_directory_tree(target_stage) != tree_sha:
                    raise SyncIntegrityError("Target staging tree hash mismatch after copy")
                atomic_replace_dir_nofollow(
                    target_stage,
                    abs_target,
                    anchor_root=self._anchor_root,
                )

                self._prune_old_snapshots()
                self._last_fingerprint = probe.fingerprint
                self.last_error = None

                record = CheckpointMirrorRecord(
                    mirror_id=f"mir-{self.job_id}-{self._snapshot_seq:06d}-{tree_sha[:8]}",
                    lab_id=self.lab_id,
                    job_id=self.job_id,
                    lease_id=self.lease_id,
                    remote_path=self.remote_path,
                    local_path=str(self.local_target_dir),
                    snapshot_path=str(snapshot_dir),
                    manifest_sha256=tree_sha,
                    total_bytes=total_bytes,
                    file_count=file_count,
                    verified=True,
                    synced_at=datetime.now(UTC),
                )
            finally:
                shutil.rmtree(staging_root, ignore_errors=True)

            if self._on_mirror is not None:
                self._on_mirror(record)
            return record


__all__ = [
    "DEFAULT_IGNORE_SUFFIXES",
    "DEFAULT_MAX_CHUNK_BYTES",
    "MAX_TAR_MEMBERS",
    "MAX_TAR_UNCOMPRESSED_BYTES",
    "CheckpointMirrorWorker",
    "RemoteCheckpointProbe",
    "RemoteFileDigest",
    "pack_chunked_archive",
    "probe_checkpoint_directory",
    "unpack_and_verify_chunks",
]
