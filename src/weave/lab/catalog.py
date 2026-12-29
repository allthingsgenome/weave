"""Opt-in local prior architecture catalog ("Local CAMEO") with Zone 1 security boundaries."""

from __future__ import annotations

import contextlib
import errno
import fcntl
import hashlib
import json
import math
import os
import re
import stat
import uuid
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from weave.lab.db import LabDB
from weave.lab.workspace import EvalArchiveManifest
from weave.paths import (
    LabPaths,
    PathContainmentError,
    SymlinkViolationError,
    assert_contained_within,
    assert_no_symlinks,
    atomic_replace_dir_nofollow,
    atomic_write_text,
    copy_tree_nofollow,
    default_catalog_dir,
    hash_directory_tree,
    open_dir_nofollow,
)
from weave.types import (
    CampaignPolicy,
    EvalReceipt,
    FeedbackMode,
    canonical_json,
    has_limit_violation,
    index_decisions_by_eval,
)

_ENTRY_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")

MAX_CATALOG_FILE_BYTES: int = 512 * 1024  # 512 KiB per file
MAX_CATALOG_TOTAL_BYTES: int = 4 * 1024 * 1024  # 4 MiB total sanitized code snapshot
MAX_PRIORS_INDEX_BYTES: int = 4 * 1024  # Strict < 4 KiB budget for staged INDEX.md
_MAX_METADATA_FILE_BYTES: int = 2 * 1024 * 1024  # Bounded reads for manifest/index/notes

CATALOG_EXCLUDED_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        ".venv",
        ".pixi",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        ".weave_agent",
        "checkpoints",
        "outputs",
        "data",
        "wandb",
        "lightning_logs",
        "sealed",
    }
)

CATALOG_EXCLUDED_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".pt",
        ".pth",
        ".ckpt",
        ".safetensors",
        ".onnx",
        ".bin",
        ".pkl",
        ".pickle",
        ".parquet",
        ".pq",
        ".npz",
        ".npy",
        ".h5",
        ".hdf5",
        ".bw",
        ".bigwig",
        ".fa",
        ".fasta",
        ".fastq",
        ".fq",
        ".bam",
        ".bed",
        ".gz",
        ".bz2",
        ".xz",
        ".zip",
        ".tar",
        ".db",
        ".sqlite",
        ".sqlite3",
        ".env",
        ".pem",
        ".key",
        ".token",
        ".pyc",
        ".pyo",
        ".so",
        ".dylib",
        ".dll",
        ".o",
        ".a",
    }
)

_ABS_UNIX_PATH_RE = re.compile(
    r"(?<![A-Za-z0-9_])/(?:home|Users|root|tmp|var|etc|mnt|media|opt|srv|proc|sys|private/var)/"
    r"[^\s\"'`<>|)\],;]+"
)
_WINDOWS_PATH_RE = re.compile(r"(?<![A-Za-z0-9_])[A-Za-z]:\\[^\s\"'`<>|)\],;]+")
_SENSITIVE_TOKEN_RE = re.compile(
    r"(?i)(?:val_preds_unpermuted[^\s\"'`<>|)\],;]*|\bsealed/[^\s\"'`<>|)\],;]*)"
)


class CatalogError(RuntimeError):
    """Raised when catalog publishing, integrity verification, or staging fails."""


def validate_entry_id(entry_id: str) -> str:
    """Validate a safe catalog entry slug (`^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$`)."""
    if (
        not isinstance(entry_id, str)
        or entry_id in {".", ".."}
        or not _ENTRY_ID_RE.fullmatch(entry_id)
    ):
        raise ValueError(
            f"Invalid catalog entry_id {entry_id!r}: must match {_ENTRY_ID_RE.pattern} "
            "and not be '.', '..', or contain path separators"
        )
    return entry_id


def _normalize_utc(dt: datetime) -> datetime:
    return dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)


def _finite_float(val: Any) -> float | None:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    fval = float(val)
    return fval if math.isfinite(fval) else None


def _sanitize_metadata_text(
    text: str,
    *,
    max_chars: int = 1000,
    redact_roots: Sequence[Path] = (),
) -> str:
    """Strip personal paths, sealed-label tokens, and control chars from catalog metadata."""
    cleaned = text.replace("\r\n", "\n").replace("\r", "\n")
    for root in redact_roots:
        root_str = str(root)
        if root_str:
            cleaned = cleaned.replace(root_str, "<redacted-path>")
    cleaned = _ABS_UNIX_PATH_RE.sub("<redacted-path>", cleaned)
    cleaned = _WINDOWS_PATH_RE.sub("<redacted-path>", cleaned)
    cleaned = _SENSITIVE_TOKEN_RE.sub("<redacted>", cleaned)
    cleaned = "".join(ch for ch in cleaned if ch == "\n" or ch == "\t" or ord(ch) >= 32)
    cleaned = re.sub(r"[ \t]+", " ", cleaned).strip()
    if len(cleaned) > max_chars:
        cleaned = cleaned[: max(0, max_chars - 3)].rstrip() + "..."
    return cleaned


def _sanitize_tags(tags: Sequence[str], *, redact_roots: Sequence[Path] = ()) -> list[str]:
    seen: set[str] = set()
    cleaned_tags: list[str] = []
    for raw in tags:
        if not isinstance(raw, str):
            raise ValueError(f"Catalog tag must be a string, got {type(raw).__name__}")
        sanitized = _sanitize_metadata_text(raw, max_chars=64, redact_roots=redact_roots)
        sanitized = re.sub(r"\s+", " ", sanitized).strip()
        if not sanitized:
            continue
        key = sanitized.lower()
        if key not in seen:
            seen.add(key)
            cleaned_tags.append(sanitized)
    return cleaned_tags


class CatalogEntry(BaseModel):
    """Immutable verified manifest for a single sanitized prior architecture entry."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    schema_version: int = Field(default=1, ge=1)
    entry_id: str = Field(min_length=1, max_length=128)
    source_lab_id: str = Field(min_length=1)
    source_eval_id: int = Field(ge=1)
    source_branch_id: str | None = None
    task_name: str = Field(min_length=1)
    primary_metric: str = Field(min_length=1)
    higher_is_better: bool = True
    architecture_family: str = ""
    summary: str = ""
    primary_score: float | None = None
    anchor_score: float | None = None
    gain_over_anchor: float | None = None
    sbs_score: float | None = None
    infer_s: float = Field(default=0.0, ge=0.0)
    ckpt_mb: float = Field(default=0.0, ge=0.0)
    tags: list[str] = Field(default_factory=list)
    published_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    code_sha256: str = Field(min_length=64, max_length=64)
    entry_sha256: str = Field(min_length=64, max_length=64)

    @field_validator("entry_id", mode="after")
    @classmethod
    def _check_entry_id(cls, value: str) -> str:
        return validate_entry_id(value)

    @field_validator("code_sha256", "entry_sha256", mode="after")
    @classmethod
    def _check_sha256(cls, value: str) -> str:
        if not _SHA256_HEX_RE.fullmatch(value):
            raise ValueError(f"Expected 64-char lowercase SHA-256 hex digest, got {value!r}")
        return value

    @field_validator("published_at", mode="after")
    @classmethod
    def _check_published_at(cls, value: datetime) -> datetime:
        return _normalize_utc(value)


class CatalogIndex(BaseModel):
    """Top-level local prior catalog index persisted atomically at `catalog/index.json`."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    schema_version: int = Field(default=1, ge=1)
    updated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    entries: dict[str, CatalogEntry] = Field(default_factory=dict)

    @field_validator("updated_at", mode="after")
    @classmethod
    def _check_updated_at(cls, value: datetime) -> datetime:
        return _normalize_utc(value)

    @model_validator(mode="after")
    def _validate_entry_keys(self) -> CatalogIndex:
        for key, entry in self.entries.items():
            validate_entry_id(key)
            if key != entry.entry_id:
                raise ValueError(
                    f"CatalogIndex key {key!r} does not match entry.entry_id {entry.entry_id!r}"
                )
        return self


def compute_entry_sha256(
    entry_or_fields: CatalogEntry | Mapping[str, Any],
    *,
    notes_sha256: str,
) -> str:
    """Compute deterministic SHA-256 over entry metadata (excl. `entry_sha256`) + `notes_sha256`."""
    if not _SHA256_HEX_RE.fullmatch(notes_sha256):
        raise ValueError(f"Invalid notes_sha256 digest: {notes_sha256!r}")
    if isinstance(entry_or_fields, CatalogEntry):
        payload = entry_or_fields.model_dump(mode="json")
    else:
        payload = dict(entry_or_fields)
    payload.pop("entry_sha256", None)
    canonical_payload = {"entry": payload, "notes_sha256": notes_sha256}
    return hashlib.sha256(canonical_json(canonical_payload).encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Symlink-safe fd helpers & catalog locking
# ---------------------------------------------------------------------------


def _resolve_catalog_dir(catalog_dir: Path | None, *, fallback: Path | None = None) -> Path:
    if catalog_dir is not None:
        raw_str = str(catalog_dir)
        if "\x00" in raw_str:
            raise PathContainmentError(f"Invalid catalog_dir with NUL byte: {catalog_dir!r}")
        expanded = Path(os.path.expanduser(raw_str))
        if os.path.islink(expanded):
            raise SymlinkViolationError(f"Symlink disallowed at catalog_dir: {catalog_dir}")
        if ".." in expanded.parts:
            raise PathContainmentError(f"Parent traversal '..' disallowed: {catalog_dir}")
        return Path(os.path.abspath(str(expanded)))
    if fallback is not None:
        if os.path.islink(fallback):
            raise SymlinkViolationError(f"Symlink disallowed at catalog_dir: {fallback}")
        return Path(os.path.abspath(os.path.expanduser(str(fallback))))
    resolved = default_catalog_dir()
    if os.path.islink(resolved):
        raise SymlinkViolationError(f"Symlink disallowed at catalog_dir: {resolved}")
    return resolved


def _open_dir_component_nofollow(dir_fd: int, name: str, *, label: str) -> int:
    try:
        fd = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=dir_fd)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise SymlinkViolationError(f"Symlink disallowed in directory path: {label}") from exc
        if exc.errno == errno.ENOTDIR:
            with contextlib.suppress(OSError):
                if stat.S_ISLNK(os.lstat(name, dir_fd=dir_fd).st_mode):
                    raise SymlinkViolationError(
                        f"Symlink disallowed in directory path: {label}"
                    ) from exc
            raise NotADirectoryError(f"Expected directory: {label}") from exc
        raise
    try:
        if not stat.S_ISDIR(os.fstat(fd).st_mode):
            raise NotADirectoryError(f"Expected directory: {label}")
        return fd
    except BaseException:
        os.close(fd)
        raise


def _open_regular_file_nofollow(parent_fd: int, name: str, *, label: str) -> int:
    try:
        fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent_fd)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise SymlinkViolationError(f"Symlink disallowed on file: {label}") from exc
        if exc.errno == errno.ENXIO:
            raise PathContainmentError(f"Non-regular file disallowed: {label}") from exc
        raise
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise PathContainmentError(f"Non-regular file disallowed: {label}")
        return fd
    except BaseException:
        os.close(fd)
        raise


def _read_regular_bytes_nofollow(
    path: Path,
    *,
    max_bytes: int = _MAX_METADATA_FILE_BYTES,
    anchor_root: Path | None = None,
) -> bytes:
    if os.path.islink(path):
        raise SymlinkViolationError(f"Symlink disallowed on file: {path}")
    parent_fd = open_dir_nofollow(path.parent, create=False, anchor_root=anchor_root)
    try:
        fd = _open_regular_file_nofollow(parent_fd, path.name, label=str(path))
        try:
            chunks: list[bytes] = []
            total = 0
            while True:
                chunk = os.read(fd, min(65536, max_bytes - total + 1))
                if not chunk:
                    break
                total += len(chunk)
                if total > max_bytes:
                    raise CatalogError(
                        f"File {path.name!r} exceeds maximum allowed size ({max_bytes} bytes)"
                    )
                chunks.append(chunk)
            return b"".join(chunks)
        finally:
            os.close(fd)
    finally:
        os.close(parent_fd)


def _make_tree_writable_fd(parent_fd: int, name: str, *, label: str) -> None:
    try:
        st = os.lstat(name, dir_fd=parent_fd)
    except FileNotFoundError:
        return
    if stat.S_ISLNK(st.st_mode):
        raise SymlinkViolationError(f"Symlink disallowed while updating permissions: {label}")
    if not stat.S_ISDIR(st.st_mode):
        fd = _open_regular_file_nofollow(parent_fd, name, label=label)
        try:
            os.fchmod(fd, 0o600)
        finally:
            os.close(fd)
        return
    sub_fd = _open_dir_component_nofollow(parent_fd, name, label=label)
    try:
        os.fchmod(sub_fd, 0o700)
        for entry in list(os.scandir(sub_fd)):
            child_label = f"{label}/{entry.name}"
            if entry.is_symlink():
                raise SymlinkViolationError(
                    f"Symlink disallowed while updating permissions: {child_label}"
                )
            if entry.is_dir(follow_symlinks=False):
                _make_tree_writable_fd(sub_fd, entry.name, label=child_label)
            else:
                cfd = _open_regular_file_nofollow(sub_fd, entry.name, label=child_label)
                try:
                    os.fchmod(cfd, 0o600)
                finally:
                    os.close(cfd)
    finally:
        os.close(sub_fd)


def _rmtree_nofollow_fd(parent_fd: int, name: str, *, label: str) -> None:
    try:
        st = os.lstat(name, dir_fd=parent_fd)
    except FileNotFoundError:
        return
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
        os.unlink(name, dir_fd=parent_fd)
        return
    _make_tree_writable_fd(parent_fd, name, label=label)
    dir_fd = _open_dir_component_nofollow(parent_fd, name, label=label)
    try:
        for entry in list(os.scandir(dir_fd)):
            if entry.is_symlink() or not entry.is_dir(follow_symlinks=False):
                os.unlink(entry.name, dir_fd=dir_fd)
            else:
                _rmtree_nofollow_fd(dir_fd, entry.name, label=f"{label}/{entry.name}")
    finally:
        os.close(dir_fd)
    os.rmdir(name, dir_fd=parent_fd)


def _chmod_tree_fd(
    dir_fd: int,
    *,
    file_mode: int,
    dir_mode: int,
    label: str,
) -> None:
    """Recursively set `file_mode` on files and `dir_mode` on subdirectories via `O_NOFOLLOW`."""
    for entry in sorted(os.scandir(dir_fd), key=lambda e: e.name):
        name = entry.name
        child_label = f"{label}/{name}"
        if entry.is_symlink():
            raise SymlinkViolationError(
                f"Symlink disallowed while setting permissions: {child_label}"
            )
        if entry.is_dir(follow_symlinks=False):
            sub_fd = _open_dir_component_nofollow(dir_fd, name, label=child_label)
            try:
                _chmod_tree_fd(
                    sub_fd,
                    file_mode=file_mode,
                    dir_mode=dir_mode,
                    label=child_label,
                )
                os.fchmod(sub_fd, dir_mode)
            finally:
                os.close(sub_fd)
        else:
            cfd = _open_regular_file_nofollow(dir_fd, name, label=child_label)
            try:
                os.fchmod(cfd, file_mode)
            finally:
                os.close(cfd)


@contextmanager
def _catalog_lock(catalog_dir: Path, *, exclusive: bool) -> Iterator[None]:
    """Acquire `fcntl.flock` on `<catalog_dir>/catalog.lock` (LOCK_EX writes, LOCK_SH reads)."""
    if os.path.islink(catalog_dir):
        raise SymlinkViolationError(f"Symlink disallowed at catalog_dir: {catalog_dir}")
    dir_fd = open_dir_nofollow(catalog_dir, create=exclusive, mode=0o700)
    lock_fd: int | None = None
    try:
        flags = os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW
        try:
            lock_fd = os.open("catalog.lock", flags, 0o600, dir_fd=dir_fd)
        except OSError as exc:
            if exc.errno == errno.ELOOP:
                raise SymlinkViolationError(
                    f"Symlink disallowed at catalog lock: {catalog_dir / 'catalog.lock'}"
                ) from exc
            if not exclusive and exc.errno in (errno.EACCES, errno.EROFS):
                try:
                    lock_fd = os.open("catalog.lock", os.O_RDONLY | os.O_NOFOLLOW, dir_fd=dir_fd)
                except FileNotFoundError:
                    lock_fd = None
                except OSError as inner_exc:
                    if inner_exc.errno == errno.ELOOP:
                        raise SymlinkViolationError(
                            f"Symlink disallowed at catalog lock: {catalog_dir / 'catalog.lock'}"
                        ) from inner_exc
                    raise
            else:
                raise
    finally:
        os.close(dir_fd)

    if lock_fd is None:
        yield
        return

    try:
        st = os.fstat(lock_fd)
        if not stat.S_ISREG(st.st_mode):
            raise PathContainmentError(
                f"Non-regular file disallowed at catalog lock: {catalog_dir / 'catalog.lock'}"
            )
        fcntl.flock(lock_fd, fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH)
        try:
            yield
        finally:
            with contextlib.suppress(OSError):
                fcntl.flock(lock_fd, fcntl.LOCK_UN)
    finally:
        os.close(lock_fd)


def _load_index_unlocked(catalog_dir: Path) -> CatalogIndex:
    index_path = catalog_dir / "index.json"
    if os.path.islink(index_path):
        raise SymlinkViolationError(f"Symlink disallowed at catalog index: {index_path}")
    if not index_path.exists():
        return CatalogIndex()
    raw_bytes = _read_regular_bytes_nofollow(index_path, anchor_root=catalog_dir)
    try:
        return CatalogIndex.model_validate_json(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, ValidationError, ValueError) as exc:
        raise CatalogError(f"Corrupt catalog index {index_path}: {exc}") from exc


def _save_index_unlocked(catalog_dir: Path, index: CatalogIndex) -> None:
    sorted_entries = {k: index.entries[k] for k in sorted(index.entries)}
    updated = CatalogIndex(
        schema_version=index.schema_version,
        updated_at=datetime.now(UTC),
        entries=sorted_entries,
    )
    atomic_write_text(
        catalog_dir / "index.json",
        updated.model_dump_json(indent=2) + "\n",
        mode=0o600,
        anchor_root=catalog_dir,
    )


# ---------------------------------------------------------------------------
# Code snapshot sanitization
# ---------------------------------------------------------------------------


def _is_excluded_filename(name: str) -> bool:
    lower = name.lower()
    if lower == ".env" or lower.startswith(".env."):
        return True
    if "val_preds_unpermuted" in lower or lower.startswith("sealed_labels"):
        return True
    if lower in CATALOG_EXCLUDED_EXTENSIONS:
        return True
    return any(suffix in CATALOG_EXCLUDED_EXTENSIONS for suffix in Path(lower).suffixes)


def _sanitize_code_tree_fd(
    src_fd: int,
    dst_fd: int,
    *,
    src_label: str,
    dst_label: str,
    rel_prefix: str,
    max_file_bytes: int,
    max_total_bytes: int,
    state: dict[str, Any],
) -> bool:
    """Copy only safe UTF-8 text/code files via `O_NOFOLLOW`; returns True if any file copied."""
    any_copied = False
    entries = sorted(os.scandir(src_fd), key=lambda entry: entry.name)
    for entry in entries:
        name = entry.name
        s_label = f"{src_label}/{name}"
        d_label = f"{dst_label}/{name}"
        if entry.is_symlink():
            raise SymlinkViolationError(f"Symlink disallowed in code_snapshot: {s_label}")
        cand_rel = f"{rel_prefix}/{name}" if rel_prefix else name

        if entry.is_dir(follow_symlinks=False):
            if name in CATALOG_EXCLUDED_DIRS:
                state["skipped_dirs"] += 1
                continue
            sub_src_fd = _open_dir_component_nofollow(src_fd, name, label=s_label)
            try:
                os.mkdir(name, 0o700, dir_fd=dst_fd)
                sub_dst_fd = _open_dir_component_nofollow(dst_fd, name, label=d_label)
                try:
                    sub_has_files = _sanitize_code_tree_fd(
                        sub_src_fd,
                        sub_dst_fd,
                        src_label=s_label,
                        dst_label=d_label,
                        rel_prefix=cand_rel,
                        max_file_bytes=max_file_bytes,
                        max_total_bytes=max_total_bytes,
                        state=state,
                    )
                finally:
                    os.close(sub_dst_fd)
                if sub_has_files:
                    any_copied = True
                else:
                    os.rmdir(name, dir_fd=dst_fd)
            finally:
                os.close(sub_src_fd)
            continue

        # Validate non-symlink regular file before skipping so FIFOs/devices fail closed!
        in_fd = _open_regular_file_nofollow(src_fd, name, label=s_label)
        try:
            if _is_excluded_filename(name):
                state["skipped_files"] += 1
                continue
            st = os.fstat(in_fd)
            if st.st_size > max_file_bytes:
                state["skipped_oversized"] += 1
                continue

            chunks: list[bytes] = []
            size = 0
            oversized = False
            while True:
                chunk = os.read(in_fd, min(65536, max_file_bytes - size + 1))
                if not chunk:
                    break
                size += len(chunk)
                if size > max_file_bytes:
                    oversized = True
                    break
                chunks.append(chunk)
            if oversized:
                state["skipped_oversized"] += 1
                continue

            payload = b"".join(chunks)
            if b"\x00" in payload:
                state["skipped_binary"] += 1
                continue
            try:
                payload.decode("utf-8")
            except UnicodeDecodeError:
                state["skipped_binary"] += 1
                continue

            if state["total_bytes"] + len(payload) > max_total_bytes:
                raise CatalogError(
                    f"Sanitized code snapshot exceeds total byte cap of "
                    f"{max_total_bytes} bytes at {cand_rel!r}"
                )

            out_fd = os.open(
                name,
                os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                0o600,
                dir_fd=dst_fd,
            )
            try:
                view = memoryview(payload)
                written = 0
                while written < len(payload):
                    written += os.write(out_fd, view[written:])
                os.fsync(out_fd)
                os.fchmod(out_fd, 0o600)
            finally:
                os.close(out_fd)

            state["total_bytes"] += len(payload)
            state["copied_files"].append(cand_rel)
            any_copied = True
        finally:
            os.close(in_fd)
    return any_copied


def _sanitize_code_snapshot(
    src_code_dir: Path,
    dst_code_dir: Path,
    *,
    anchor_root: Path,
    max_file_bytes: int = MAX_CATALOG_FILE_BYTES,
    max_total_bytes: int = MAX_CATALOG_TOTAL_BYTES,
) -> tuple[list[str], int, dict[str, int]]:
    src_fd = open_dir_nofollow(src_code_dir, create=False)
    try:
        dst_fd = open_dir_nofollow(dst_code_dir, create=True, mode=0o700, anchor_root=anchor_root)
        try:
            state: dict[str, Any] = {
                "copied_files": [],
                "total_bytes": 0,
                "skipped_dirs": 0,
                "skipped_files": 0,
                "skipped_oversized": 0,
                "skipped_binary": 0,
            }
            _sanitize_code_tree_fd(
                src_fd,
                dst_fd,
                src_label=str(src_code_dir),
                dst_label=str(dst_code_dir),
                rel_prefix="",
                max_file_bytes=max_file_bytes,
                max_total_bytes=max_total_bytes,
                state=state,
            )
        finally:
            os.close(dst_fd)
    finally:
        os.close(src_fd)

    copied_files: list[str] = sorted(state["copied_files"])
    if not copied_files:
        raise CatalogError(
            "Sanitized code_snapshot contains zero safe text/code files; refusing empty entry"
        )
    stats = {
        "skipped_dirs": int(state["skipped_dirs"]),
        "skipped_files": int(state["skipped_files"]),
        "skipped_oversized": int(state["skipped_oversized"]),
        "skipped_binary": int(state["skipped_binary"]),
    }
    return copied_files, int(state["total_bytes"]), stats


def _list_regular_files_nofollow(root: Path) -> list[str]:
    root_fd = open_dir_nofollow(root, create=False)
    rel_files: list[str] = []

    def _walk(cur_fd: int, prefix: str, label: str) -> None:
        for entry in sorted(os.scandir(cur_fd), key=lambda e: e.name):
            name = entry.name
            full_label = f"{label}/{name}"
            if entry.is_symlink():
                raise SymlinkViolationError(f"Symlink disallowed in catalog code: {full_label}")
            rel = f"{prefix}/{name}" if prefix else name
            if entry.is_dir(follow_symlinks=False):
                sub_fd = _open_dir_component_nofollow(cur_fd, name, label=full_label)
                try:
                    _walk(sub_fd, rel, full_label)
                finally:
                    os.close(sub_fd)
            else:
                fd = _open_regular_file_nofollow(cur_fd, name, label=full_label)
                os.close(fd)
                rel_files.append(rel)

    try:
        _walk(root_fd, "", str(root))
    finally:
        os.close(root_fd)
    return sorted(rel_files)


# ---------------------------------------------------------------------------
# Source lab reading, eval selection, and markdown rendering
# ---------------------------------------------------------------------------


def _load_verified_lab_policy(paths: LabPaths) -> CampaignPolicy:
    pol_path = paths.policy_path
    sha_path = paths.policy_sha256_path
    if os.path.islink(pol_path):
        raise SymlinkViolationError(f"Symlink disallowed at policy.json: {pol_path}")
    if os.path.islink(sha_path):
        raise SymlinkViolationError(f"Symlink disallowed at policy.sha256: {sha_path}")
    if not pol_path.is_file():
        raise CatalogError(f"Lab policy.json not found: {pol_path}")
    raw_pol = _read_regular_bytes_nofollow(pol_path, anchor_root=paths.lab_home)
    try:
        policy = CampaignPolicy.model_validate_json(raw_pol.decode("utf-8"))
    except (UnicodeDecodeError, ValidationError, ValueError) as exc:
        raise CatalogError(f"Invalid lab policy.json: {exc}") from exc

    if sha_path.exists():
        raw_sha = _read_regular_bytes_nofollow(sha_path, anchor_root=paths.lab_home)
        tokens = raw_sha.decode("utf-8", errors="replace").strip().split()
        expected_sha = tokens[0] if tokens else ""
        actual_sha = policy.canonical_sha256()
        if not expected_sha or actual_sha != expected_sha:
            raise CatalogError(
                f"Lab policy.sha256 integrity mismatch for lab {policy.lab_id!r}: "
                f"disk={actual_sha} != anchor={expected_sha}"
            )
    return policy


def _load_lab_anchors(paths: LabPaths, db: LabDB) -> dict[str, Any]:
    anchors = db.get_anchors()
    if anchors:
        return anchors
    anchors_path = paths.anchors_path
    if os.path.islink(anchors_path):
        raise SymlinkViolationError(f"Symlink disallowed at anchors.json: {anchors_path}")
    if anchors_path.is_file():
        raw = _read_regular_bytes_nofollow(anchors_path, anchor_root=paths.lab_home)
        try:
            parsed = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            return {}
        if isinstance(parsed, dict):
            return parsed
    return {}


def _extract_anchor_score(
    anchors: Mapping[str, Any],
    all_evals: Sequence[EvalReceipt],
    *,
    primary_metric: str,
    higher_is_better: bool,
) -> float | None:
    for key in ("auto_baseline", "trivial"):
        entry = anchors.get(key)
        if isinstance(entry, Mapping):
            score = _finite_float(entry.get("primary_score"))
            if score is not None:
                return score
        else:
            score = _finite_float(entry)
            if score is not None:
                return score
    baseline_best = _select_best_valid_eval(
        [ev for ev in all_evals if ev.phase == "baseline"],
        primary_metric=primary_metric,
        higher_is_better=higher_is_better,
    )
    if baseline_best is not None:
        return _finite_float(baseline_best.primary_score)
    return None


def _select_best_valid_eval(
    evals: Sequence[EvalReceipt],
    *,
    primary_metric: str,
    higher_is_better: bool,
) -> EvalReceipt | None:
    best: EvalReceipt | None = None
    best_key: tuple[float, int, float, int] | None = None
    for ev in evals:
        if ev.phase == "ood_test":
            continue
        if primary_metric and ev.primary_metric != primary_metric:
            continue
        if has_limit_violation(ev.audit_flags):
            continue
        score = _finite_float(ev.primary_score)
        if score is None:
            continue
        directed = score if higher_is_better else -score
        sbs = _finite_float(ev.sbs_score)
        key = (directed, 1 if sbs is not None else 0, sbs if sbs is not None else 0.0, ev.eval_id)
        if best is None or best_key is None or key > best_key:
            best = ev
            best_key = key
    return best


def _load_verified_archive_code_dir(
    paths: LabPaths,
    receipt: EvalReceipt,
) -> Path:
    if os.path.islink(paths.archive_dir):
        raise SymlinkViolationError(f"Symlink disallowed at archive_dir: {paths.archive_dir}")
    eval_dir = paths.archive_dir / f"eval_{receipt.eval_id:04d}"
    if os.path.islink(eval_dir):
        raise SymlinkViolationError(f"Symlink disallowed at eval archive dir: {eval_dir}")
    assert_contained_within(eval_dir, paths.archive_dir)
    if not eval_dir.is_dir():
        raise CatalogError(
            f"Archived evaluation directory not found for eval #{receipt.eval_id}"
        )

    manifest_path = eval_dir / "manifest.json"
    if os.path.islink(manifest_path):
        raise SymlinkViolationError(f"Symlink disallowed at archive manifest: {manifest_path}")
    if not manifest_path.is_file():
        raise CatalogError(
            f"Archived manifest.json missing for eval #{receipt.eval_id}; refusing unverified code"
        )
    raw_manifest = _read_regular_bytes_nofollow(manifest_path, anchor_root=paths.archive_dir)
    try:
        manifest = EvalArchiveManifest.model_validate_json(raw_manifest.decode("utf-8"))
    except (UnicodeDecodeError, ValidationError, ValueError) as exc:
        raise CatalogError(f"Invalid archive manifest for eval #{receipt.eval_id}: {exc}") from exc
    if manifest.eval_id != receipt.eval_id:
        raise CatalogError(
            f"Archive manifest eval_id mismatch: expected {receipt.eval_id}, got {manifest.eval_id}"
        )

    code_snapshot = eval_dir / "code_snapshot"
    if os.path.islink(code_snapshot):
        raise SymlinkViolationError(f"Symlink disallowed at code_snapshot: {code_snapshot}")
    assert_contained_within(code_snapshot, eval_dir)
    if not code_snapshot.is_dir():
        raise CatalogError(f"Archived code_snapshot missing for eval #{receipt.eval_id}")

    assert_no_symlinks(code_snapshot)
    actual_sha = hash_directory_tree(code_snapshot)
    if actual_sha != manifest.code_tree_sha256:
        raise CatalogError(
            f"Archived code_snapshot SHA-256 mismatch for eval #{receipt.eval_id}: "
            f"{actual_sha} != {manifest.code_tree_sha256}"
        )
    if receipt.code_tree_sha256 is not None and receipt.code_tree_sha256 != actual_sha:
        raise CatalogError(
            f"Receipt code_tree_sha256 mismatch for eval #{receipt.eval_id}: "
            f"{actual_sha} != {receipt.code_tree_sha256}"
        )
    return code_snapshot


def _default_entry_id(lab_id: str, eval_id: int, branch_id: str | None) -> str:
    suffix = f"-eval-{eval_id:04d}"
    branch_part = f"-{branch_id}" if branch_id else ""
    max_lab_len = max(1, 128 - len(branch_part) - len(suffix))
    candidate = f"{lab_id[:max_lab_len]}{branch_part}{suffix}"
    return validate_entry_id(candidate)


def _fmt_opt_float(val: float | None, *, precision: int = 5) -> str:
    if val is None or not math.isfinite(val):
        return "-"
    return f"{val:.{precision}g}"


def _render_entry_notes(
    *,
    entry_fields: Mapping[str, Any],
    copied_files: Sequence[str],
    feedback_mode: FeedbackMode,
    scores_omitted: bool,
) -> str:
    direction = "higher is better" if entry_fields["higher_is_better"] else "lower is better"
    arch = str(entry_fields["architecture_family"] or "unspecified")
    branch_id = entry_fields.get("source_branch_id")
    source_desc = f"lab `{entry_fields['source_lab_id']}`, eval `#{entry_fields['source_eval_id']}`"
    if branch_id:
        source_desc += f", branch `{branch_id}`"

    lines: list[str] = [
        f"# Prior Architecture: `{entry_fields['entry_id']}`",
        "",
        f"- **Task:** `{entry_fields['task_name']}`",
        f"- **Primary Metric:** `{entry_fields['primary_metric']}` ({direction})",
        f"- **Architecture Family:** `{arch}`",
        f"- **Source:** {source_desc}",
    ]
    if scores_omitted:
        lines.append(
            f"- **Validation Score:** _omitted (source feedback_mode=`{feedback_mode.value}`)_"
        )
    else:
        score_parts = [f"primary=`{_fmt_opt_float(entry_fields['primary_score'], precision=6)}`"]
        if entry_fields.get("anchor_score") is not None:
            score_parts.append(
                f"anchor=`{_fmt_opt_float(entry_fields['anchor_score'], precision=6)}`"
            )
        if entry_fields.get("gain_over_anchor") is not None:
            gain = float(entry_fields["gain_over_anchor"])
            score_parts.append(f"gain_over_anchor=`{gain:+.5g}`")
        if entry_fields.get("sbs_score") is not None:
            score_parts.append(f"sbs=`{_fmt_opt_float(entry_fields['sbs_score'], precision=5)}`")
        lines.append(f"- **Validation Metrics:** {', '.join(score_parts)}")

    lines.append(
        f"- **Efficiency:** infer_s=`{_fmt_opt_float(entry_fields['infer_s'], precision=4)}`, "
        f"ckpt_mb=`{_fmt_opt_float(entry_fields['ckpt_mb'], precision=4)}`"
    )
    tags = entry_fields.get("tags") or []
    if tags:
        lines.append(f"- **Tags:** {', '.join(f'`{t}`' for t in tags)}")
    lines.append(f"- **Published (UTC):** `{entry_fields['published_at']}`")

    summary = str(entry_fields.get("summary") or "").strip()
    if summary:
        lines.extend(["", "## Summary", "", summary])

    lines.extend(["", "## Included Code Files", ""])
    display_limit = 50
    for rel in copied_files[:display_limit]:
        lines.append(f"- `code/{rel}`")
    if len(copied_files) > display_limit:
        lines.append(f"- _... and {len(copied_files) - display_limit} more file(s)_")

    return "\n".join(lines).rstrip() + "\n"


def _entry_rank_key(entry: CatalogEntry) -> tuple[int, float, int, float, float, str]:
    has_gain = 1 if entry.gain_over_anchor is not None else 0
    gain = float(entry.gain_over_anchor) if entry.gain_over_anchor is not None else 0.0
    has_sbs = 1 if entry.sbs_score is not None else 0
    sbs = float(entry.sbs_score) if entry.sbs_score is not None else 0.0
    pub_ts = _normalize_utc(entry.published_at).timestamp()
    return (has_gain, gain, has_sbs, sbs, pub_ts, entry.entry_id)


def _inspect_entry_unlocked(
    catalog_dir: Path,
    safe_entry_id: str,
    *,
    index: CatalogIndex | None = None,
) -> tuple[CatalogEntry, list[str]]:
    entries_dir = catalog_dir / "entries"
    if os.path.islink(entries_dir):
        raise SymlinkViolationError(f"Symlink disallowed at catalog entries dir: {entries_dir}")
    entry_dir = entries_dir / safe_entry_id
    if os.path.islink(entry_dir):
        raise SymlinkViolationError(f"Symlink disallowed at catalog entry dir: {entry_dir}")
    assert_contained_within(entry_dir, catalog_dir)
    if not entry_dir.is_dir():
        raise CatalogError(f"Catalog entry {safe_entry_id!r} not found")

    manifest_path = entry_dir / "manifest.json"
    notes_path = entry_dir / "notes.md"
    code_dir = entry_dir / "code"
    for label, p in (
        ("manifest.json", manifest_path),
        ("notes.md", notes_path),
        ("code", code_dir),
    ):
        if os.path.islink(p):
            raise SymlinkViolationError(f"Symlink disallowed at catalog {label}: {p}")

    if not manifest_path.is_file():
        raise CatalogError(f"Catalog entry {safe_entry_id!r} missing manifest.json")
    if not notes_path.is_file():
        raise CatalogError(f"Catalog entry {safe_entry_id!r} missing notes.md")
    if not code_dir.is_dir():
        raise CatalogError(f"Catalog entry {safe_entry_id!r} missing code/ directory")

    raw_manifest = _read_regular_bytes_nofollow(manifest_path, anchor_root=entry_dir)
    try:
        entry = CatalogEntry.model_validate_json(raw_manifest.decode("utf-8"))
    except (UnicodeDecodeError, ValidationError, ValueError) as exc:
        raise CatalogError(
            f"Corrupt manifest.json for catalog entry {safe_entry_id!r}: {exc}"
        ) from exc

    if entry.entry_id != safe_entry_id:
        raise CatalogError(
            f"Catalog manifest entry_id mismatch: expected {safe_entry_id!r}, "
            f"got {entry.entry_id!r}"
        )

    assert_no_symlinks(code_dir)
    actual_code_sha = hash_directory_tree(code_dir)
    if actual_code_sha != entry.code_sha256:
        raise CatalogError(
            f"Catalog entry {safe_entry_id!r} failed code_sha256 integrity check: "
            f"expected {entry.code_sha256}, got {actual_code_sha}"
        )

    notes_bytes = _read_regular_bytes_nofollow(notes_path, anchor_root=entry_dir)
    notes_sha256 = hashlib.sha256(notes_bytes).hexdigest()
    expected_entry_sha = compute_entry_sha256(entry, notes_sha256=notes_sha256)
    if expected_entry_sha != entry.entry_sha256:
        raise CatalogError(
            f"Catalog entry {safe_entry_id!r} failed entry_sha256 integrity check: "
            f"expected {entry.entry_sha256}, got {expected_entry_sha}"
        )

    eff_index = index if index is not None else _load_index_unlocked(catalog_dir)
    idx_entry = eff_index.entries.get(safe_entry_id)
    if idx_entry is not None and (
        idx_entry.entry_sha256 != entry.entry_sha256
        or idx_entry.code_sha256 != entry.code_sha256
    ):
        raise CatalogError(
            f"Catalog index mismatch for entry {safe_entry_id!r}: "
            "index.json digest disagrees with manifest.json"
        )

    rel_files = _list_regular_files_nofollow(code_dir)
    return entry, rel_files


def _parse_selector(selector: str | Sequence[str]) -> tuple[bool, list[str]]:
    if isinstance(selector, str):
        cleaned = selector.strip()
        if not cleaned:
            raise ValueError("Catalog prior selector cannot be empty")
        if cleaned.lower() == "auto":
            return True, []
        raw_items = cleaned.split(",")
    elif isinstance(selector, (bytes, bytearray)):
        raise ValueError("Catalog prior selector cannot be bytes")
    else:
        raw_items = list(selector)
        if not raw_items:
            raise ValueError("Catalog prior selector cannot be empty")
        if (
            len(raw_items) == 1
            and isinstance(raw_items[0], str)
            and raw_items[0].strip().lower() == "auto"
        ):
            return True, []

    seen: set[str] = set()
    entry_ids: list[str] = []
    for raw in raw_items:
        if not isinstance(raw, str):
            raise ValueError(f"Catalog selector items must be strings, got {type(raw).__name__}")
        item = raw.strip()
        if not item:
            raise ValueError(f"Malformed catalog selector {selector!r}: empty entry_id")
        if item.lower() == "auto":
            raise ValueError("Cannot mix 'auto' with explicit catalog entry_ids")
        safe = validate_entry_id(item)
        if safe not in seen:
            seen.add(safe)
            entry_ids.append(safe)
    return False, entry_ids


def _render_priors_index_md(entries: Sequence[CatalogEntry]) -> str:
    """Render concise staged `INDEX.md` strictly under `MAX_PRIORS_INDEX_BYTES` (<4 KiB)."""
    header = (
        "# Opt-In Local Prior Catalog\n\n"
        "Read-only reference architectures from past labs. Use or ignore freely.\n\n"
    )

    def _build_full(summary_limit: int) -> str:
        parts = [header]
        for entry in entries:
            arch = entry.architecture_family or "unspecified"
            metric_bits: list[str] = [f"metric=`{entry.primary_metric}`"]
            if entry.primary_score is not None:
                metric_bits.append(f"score=`{_fmt_opt_float(entry.primary_score, precision=5)}`")
            if entry.gain_over_anchor is not None:
                metric_bits.append(f"delta=`{entry.gain_over_anchor:+.4g}`")
            if entry.sbs_score is not None:
                metric_bits.append(f"sbs=`{_fmt_opt_float(entry.sbs_score, precision=4)}`")
            metric_bits.append(f"infer=`{_fmt_opt_float(entry.infer_s, precision=3)}s`")
            line = (
                f"- **`{entry.entry_id}`** ({arch}, task=`{entry.task_name}`): "
                f"{', '.join(metric_bits)} | "
                f"code: `/lab/priors/{entry.entry_id}/code/`"
            )
            if summary_limit > 0 and entry.summary:
                one_line = re.sub(r"\s+", " ", entry.summary).strip()
                if len(one_line) > summary_limit:
                    one_line = one_line[: max(1, summary_limit - 3)].rstrip() + "..."
                line += f" — {one_line}"
            parts.append(line + "\n")
        return "".join(parts)

    for limit in (240, 140, 80, 40, 0):
        candidate = _build_full(limit)
        if len(candidate.encode("utf-8")) < MAX_PRIORS_INDEX_BYTES:
            return candidate

    # Extreme fallback when very many explicit IDs are staged: ultra-compact bullets.
    compact_lines = [header]
    for entry in entries:
        row = f"- `{entry.entry_id}` -> `/lab/priors/{entry.entry_id}/code/`\n"
        tentative = "".join(compact_lines) + row
        if len(tentative.encode("utf-8")) >= MAX_PRIORS_INDEX_BYTES - 48:
            compact_lines.append("- _... additional priors staged under `/lab/priors/`_\n")
            break
        compact_lines.append(row)
    result = "".join(compact_lines)
    if len(result.encode("utf-8")) >= MAX_PRIORS_INDEX_BYTES:
        raw = result.encode("utf-8")[: MAX_PRIORS_INDEX_BYTES - 1]
        result = raw.decode("utf-8", errors="ignore").rstrip() + "\n"
    return result


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def publish_lab_to_catalog(
    paths: LabPaths,
    *,
    eval_id: int | None = None,
    entry_id: str | None = None,
    summary: str = "",
    tags: Sequence[str] = (),
    catalog_dir: Path | None = None,
    overwrite: bool = False,
    allow_raw_scores: bool = True,
    architecture_family: str | None = None,
) -> CatalogEntry:
    """Sanitize and publish a verified archived evaluation from `paths` into the local catalog."""
    resolved_catalog_dir = _resolve_catalog_dir(catalog_dir, fallback=paths.catalog_dir)
    policy = _load_verified_lab_policy(paths)

    if os.path.islink(paths.db_path):
        raise SymlinkViolationError(f"Symlink disallowed at lab.db: {paths.db_path}")
    if not paths.db_path.is_file():
        raise CatalogError(f"Lab database not found: {paths.db_path}")

    db = LabDB(paths.db_path)
    try:
        all_evals = db.list_evals()
        if eval_id is not None:
            if isinstance(eval_id, bool) or eval_id < 1:
                raise ValueError(f"eval_id must be a positive integer, got {eval_id!r}")
            receipt = db.get_eval(eval_id)
            if receipt is None:
                raise CatalogError(f"Eval #{eval_id} not found in lab {policy.lab_id!r}")
            if receipt.phase == "ood_test":
                raise CatalogError(
                    f"Eval #{eval_id} is a sealed ood_test evaluation and cannot be published"
                )
        else:
            research_evals = [ev for ev in all_evals if ev.phase == "research"]
            receipt = _select_best_valid_eval(
                research_evals,
                primary_metric=policy.primary_metric,
                higher_is_better=policy.higher_is_better,
            )
            if receipt is None:
                receipt = _select_best_valid_eval(
                    [ev for ev in all_evals if ev.phase != "ood_test"],
                    primary_metric=policy.primary_metric,
                    higher_is_better=policy.higher_is_better,
                )
            if receipt is None:
                raise CatalogError(
                    f"No valid research or baseline evaluation found in lab {policy.lab_id!r}"
                )

        anchors = _load_lab_anchors(paths, db)
        decisions = db.list_decisions()
        branch = db.get_branch(receipt.branch_id) if receipt.branch_id is not None else None
    finally:
        db.close()

    safe_entry_id = (
        validate_entry_id(entry_id)
        if entry_id is not None
        else _default_entry_id(policy.lab_id, receipt.eval_id, receipt.branch_id)
    )

    # Verify archived code_snapshot before touching catalog state.
    code_snapshot_dir = _load_verified_archive_code_dir(paths, receipt)

    redact_roots: tuple[Path, ...] = (paths.lab_home, paths.worktree_dir, Path.home())
    dec_by_eval = index_decisions_by_eval(decisions)
    linked_dec = dec_by_eval.get(receipt.eval_id)

    raw_arch = (
        architecture_family.strip()
        if architecture_family is not None and architecture_family.strip()
        else (branch.architecture_family if branch is not None else "")
    )
    sanitized_arch = _sanitize_metadata_text(raw_arch, max_chars=200, redact_roots=redact_roots)

    raw_summary = summary.strip()
    if not raw_summary and linked_dec is not None and linked_dec.rationale.strip():
        raw_summary = linked_dec.rationale.strip()
    if not raw_summary and branch is not None and branch.hypothesis.strip():
        raw_summary = branch.hypothesis.strip()
    sanitized_summary = _sanitize_metadata_text(
        raw_summary, max_chars=2000, redact_roots=redact_roots
    )
    sanitized_tags = _sanitize_tags(tags, redact_roots=redact_roots)

    scores_omitted = policy.feedback_mode != FeedbackMode.FULL and not allow_raw_scores
    if scores_omitted:
        pub_primary_score: float | None = None
        pub_anchor_score: float | None = None
        pub_gain_over_anchor: float | None = None
        pub_sbs_score: float | None = None
    else:
        pub_primary_score = _finite_float(receipt.primary_score)
        pub_anchor_score = _extract_anchor_score(
            anchors,
            all_evals,
            primary_metric=policy.primary_metric,
            higher_is_better=policy.higher_is_better,
        )
        if pub_primary_score is not None and pub_anchor_score is not None:
            raw_gain = (
                (pub_primary_score - pub_anchor_score)
                if policy.higher_is_better
                else (pub_anchor_score - pub_primary_score)
            )
            pub_gain_over_anchor = raw_gain if math.isfinite(raw_gain) else None
        else:
            pub_gain_over_anchor = None
        pub_sbs_score = _finite_float(receipt.sbs_score)

    with _catalog_lock(resolved_catalog_dir, exclusive=True):
        entries_dir = resolved_catalog_dir / "entries"
        entries_fd = open_dir_nofollow(
            entries_dir, create=True, mode=0o700, anchor_root=resolved_catalog_dir
        )
        os.close(entries_fd)

        index = _load_index_unlocked(resolved_catalog_dir)
        entry_dir = entries_dir / safe_entry_id
        if os.path.islink(entry_dir):
            raise SymlinkViolationError(f"Symlink disallowed at catalog entry dir: {entry_dir}")
        if (safe_entry_id in index.entries or entry_dir.exists()) and not overwrite:
            raise CatalogError(
                f"Catalog entry {safe_entry_id!r} already exists; pass overwrite=True to replace"
            )

        stage_name = f".stage.{safe_entry_id[:40]}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
        stage_dir = entries_dir / stage_name
        stage_fd = open_dir_nofollow(
            stage_dir, create=True, mode=0o700, anchor_root=entries_dir
        )
        os.close(stage_fd)

        try:
            copied_files, _total_bytes, _stats = _sanitize_code_snapshot(
                code_snapshot_dir,
                stage_dir / "code",
                anchor_root=stage_dir,
            )
            code_sha256 = hash_directory_tree(stage_dir / "code")

            published_at = datetime.now(UTC)
            draft_fields: dict[str, Any] = {
                "schema_version": 1,
                "entry_id": safe_entry_id,
                "source_lab_id": policy.lab_id,
                "source_eval_id": receipt.eval_id,
                "source_branch_id": receipt.branch_id,
                "task_name": policy.task_name,
                "primary_metric": receipt.primary_metric,
                "higher_is_better": bool(policy.higher_is_better),
                "architecture_family": sanitized_arch,
                "summary": sanitized_summary,
                "primary_score": pub_primary_score,
                "anchor_score": pub_anchor_score,
                "gain_over_anchor": pub_gain_over_anchor,
                "sbs_score": pub_sbs_score,
                "infer_s": float(receipt.infer_s),
                "ckpt_mb": float(receipt.ckpt_mb),
                "tags": sanitized_tags,
                "published_at": published_at.isoformat().replace("+00:00", "Z"),
                "code_sha256": code_sha256,
            }
            notes_text = _render_entry_notes(
                entry_fields=draft_fields,
                copied_files=copied_files,
                feedback_mode=policy.feedback_mode,
                scores_omitted=scores_omitted,
            )
            atomic_write_text(
                stage_dir / "notes.md",
                notes_text,
                mode=0o600,
                anchor_root=stage_dir,
            )
            notes_sha256 = hashlib.sha256(notes_text.encode("utf-8")).hexdigest()

            # Build through CatalogEntry once with placeholder to guarantee canonical dump parity.
            placeholder_sha = "0" * 64
            pre_entry = CatalogEntry(
                **{
                    **draft_fields,
                    "published_at": published_at,
                    "entry_sha256": placeholder_sha,
                }
            )
            entry_sha256 = compute_entry_sha256(pre_entry, notes_sha256=notes_sha256)
            entry = pre_entry.model_copy(update={"entry_sha256": entry_sha256})

            atomic_write_text(
                stage_dir / "manifest.json",
                entry.model_dump_json(indent=2) + "\n",
                mode=0o600,
                anchor_root=stage_dir,
            )

            atomic_replace_dir_nofollow(stage_dir, entry_dir, anchor_root=entries_dir)
            index.entries[safe_entry_id] = entry
            _save_index_unlocked(resolved_catalog_dir, index)
            return entry
        finally:
            parent_fd = open_dir_nofollow(
                entries_dir, create=False, anchor_root=resolved_catalog_dir
            )
            try:
                _rmtree_nofollow_fd(parent_fd, stage_name, label=str(stage_dir))
            finally:
                os.close(parent_fd)


def list_catalog_entries(
    *,
    catalog_dir: Path | None = None,
    task_name: str | None = None,
    tag: str | None = None,
) -> list[CatalogEntry]:
    """List catalog entries sorted by `(gain_over_anchor, sbs_score, published_at)` descending."""
    resolved_catalog_dir = _resolve_catalog_dir(catalog_dir)
    if not resolved_catalog_dir.exists():
        return []
    if not resolved_catalog_dir.is_dir():
        raise CatalogError(f"Catalog path is not a directory: {resolved_catalog_dir}")

    with _catalog_lock(resolved_catalog_dir, exclusive=False):
        index = _load_index_unlocked(resolved_catalog_dir)

    entries = list(index.entries.values())
    if task_name is not None:
        target_task = task_name.strip()
        if target_task:
            entries = [e for e in entries if e.task_name == target_task]
    if tag is not None:
        target_tag = tag.strip().lower()
        if target_tag:
            entries = [e for e in entries if any(t.lower() == target_tag for t in e.tags)]

    entries.sort(key=_entry_rank_key, reverse=True)
    return entries


def inspect_catalog_entry(
    entry_id: str,
    *,
    catalog_dir: Path | None = None,
) -> tuple[CatalogEntry, list[str]]:
    """Verify `code_sha256` & `entry_sha256` integrity and return `(entry, relative_code_files)`."""
    safe_id = validate_entry_id(entry_id)
    resolved_catalog_dir = _resolve_catalog_dir(catalog_dir)
    if not resolved_catalog_dir.exists():
        raise CatalogError(f"Catalog entry {safe_id!r} not found")
    if not resolved_catalog_dir.is_dir():
        raise CatalogError(f"Catalog path is not a directory: {resolved_catalog_dir}")

    with _catalog_lock(resolved_catalog_dir, exclusive=False):
        return _inspect_entry_unlocked(resolved_catalog_dir, safe_id)


def remove_catalog_entry(
    entry_id: str,
    *,
    catalog_dir: Path | None = None,
) -> bool:
    """Remove `entry_id` from the catalog index and disk; returns True if an entry was removed."""
    safe_id = validate_entry_id(entry_id)
    resolved_catalog_dir = _resolve_catalog_dir(catalog_dir)
    if not resolved_catalog_dir.exists():
        return False
    if not resolved_catalog_dir.is_dir():
        raise CatalogError(f"Catalog path is not a directory: {resolved_catalog_dir}")

    with _catalog_lock(resolved_catalog_dir, exclusive=True):
        index = _load_index_unlocked(resolved_catalog_dir)
        entries_dir = resolved_catalog_dir / "entries"
        if os.path.islink(entries_dir):
            raise SymlinkViolationError(
                f"Symlink disallowed at catalog entries dir: {entries_dir}"
            )
        entry_dir = entries_dir / safe_id
        if os.path.islink(entry_dir):
            raise SymlinkViolationError(f"Symlink disallowed at catalog entry dir: {entry_dir}")

        in_index = safe_id in index.entries
        on_disk = entry_dir.exists()
        if not in_index and not on_disk:
            return False

        if in_index:
            index.entries.pop(safe_id, None)
            _save_index_unlocked(resolved_catalog_dir, index)

        if on_disk:
            entries_fd = open_dir_nofollow(
                entries_dir, create=False, anchor_root=resolved_catalog_dir
            )
            try:
                _rmtree_nofollow_fd(entries_fd, safe_id, label=str(entry_dir))
            finally:
                os.close(entries_fd)

        return True


def stage_catalog_priors_for_lab(
    *,
    target_priors_dir: Path,
    selector: str | Sequence[str],
    task_name: str,
    catalog_dir: Path | None = None,
    max_priors: int = 5,
) -> list[CatalogEntry]:
    """Stage verified read-only (`0o444`/`0o555`) catalog priors and `<4 KiB` `INDEX.md`."""
    if isinstance(max_priors, bool) or max_priors < 1:
        raise ValueError(f"max_priors must be >= 1, got {max_priors!r}")

    raw_target = str(target_priors_dir)
    if "\x00" in raw_target:
        raise PathContainmentError(
            f"Invalid target_priors_dir with NUL byte: {target_priors_dir!r}"
        )
    expanded_target = Path(os.path.expanduser(raw_target))
    if os.path.islink(expanded_target):
        raise SymlinkViolationError(f"Symlink disallowed at target_priors_dir: {target_priors_dir}")
    if ".." in expanded_target.parts:
        raise PathContainmentError(f"Parent traversal '..' disallowed: {target_priors_dir}")
    resolved_target = Path(os.path.abspath(str(expanded_target)))

    is_auto, explicit_ids = _parse_selector(selector)
    resolved_catalog_dir = _resolve_catalog_dir(catalog_dir)

    if not resolved_catalog_dir.exists():
        if is_auto:
            return []
        raise CatalogError(
            f"Catalog directory not found while resolving explicit priors {explicit_ids!r}: "
            f"{resolved_catalog_dir}"
        )
    if not resolved_catalog_dir.is_dir():
        raise CatalogError(f"Catalog path is not a directory: {resolved_catalog_dir}")

    with _catalog_lock(resolved_catalog_dir, exclusive=False):
        index = _load_index_unlocked(resolved_catalog_dir)

        if is_auto:
            target_task = task_name.strip()
            candidates = [
                e
                for e in index.entries.values()
                if (not target_task or e.task_name == target_task)
            ]
            candidates.sort(key=_entry_rank_key, reverse=True)
            chosen_ids = [e.entry_id for e in candidates[:max_priors]]
            if not chosen_ids:
                return []
        else:
            chosen_ids = explicit_ids

        verified_entries: list[CatalogEntry] = []
        for eid in chosen_ids:
            entry, _rel_files = _inspect_entry_unlocked(resolved_catalog_dir, eid, index=index)
            verified_entries.append(entry)

        parent_dir = resolved_target.parent
        parent_fd = open_dir_nofollow(parent_dir, create=True, mode=0o755)
        stage_name = f".{resolved_target.name[:40]}.{os.getpid()}.{uuid.uuid4().hex[:8]}.stage.tmp"
        stage_dir = parent_dir / stage_name
        stage_created = False
        try:
            os.mkdir(stage_name, 0o700, dir_fd=parent_fd)
            stage_created = True

            for entry in verified_entries:
                src_entry_dir = resolved_catalog_dir / "entries" / entry.entry_id
                dst_entry_dir = stage_dir / entry.entry_id
                copy_tree_nofollow(src_entry_dir, dst_entry_dir, anchor_root=stage_dir)
                staged_code_sha = hash_directory_tree(dst_entry_dir / "code")
                if staged_code_sha != entry.code_sha256:
                    raise CatalogError(
                        f"Staged prior {entry.entry_id!r} code_sha256 verification failed"
                    )

            index_md = _render_priors_index_md(verified_entries)
            if len(index_md.encode("utf-8")) >= MAX_PRIORS_INDEX_BYTES:
                raise CatalogError("Rendered priors INDEX.md exceeded 4 KiB budget")
            atomic_write_text(
                stage_dir / "INDEX.md",
                index_md,
                mode=0o444,
                anchor_root=stage_dir,
            )

            target_name = resolved_target.name
            target_exists = False
            try:
                st = os.lstat(target_name, dir_fd=parent_fd)
                if stat.S_ISLNK(st.st_mode):
                    raise SymlinkViolationError(
                        f"Symlink disallowed at target_priors_dir: {resolved_target}"
                    )
                if not stat.S_ISDIR(st.st_mode):
                    raise CatalogError(
                        f"target_priors_dir exists and is not a directory: {resolved_target}"
                    )
                target_exists = True
            except FileNotFoundError:
                target_exists = False

            if target_exists:
                backup_name = (
                    f".{target_name[:40]}.{os.getpid()}.{uuid.uuid4().hex[:8]}.bak.tmp"
                )
                os.replace(target_name, backup_name, src_dir_fd=parent_fd, dst_dir_fd=parent_fd)
                try:
                    os.replace(
                        stage_name, target_name, src_dir_fd=parent_fd, dst_dir_fd=parent_fd
                    )
                    stage_created = False
                except BaseException:
                    with contextlib.suppress(OSError):
                        os.replace(
                            backup_name, target_name, src_dir_fd=parent_fd, dst_dir_fd=parent_fd
                        )
                    raise
                _rmtree_nofollow_fd(
                    parent_fd, backup_name, label=str(parent_dir / backup_name)
                )
            else:
                os.replace(stage_name, target_name, src_dir_fd=parent_fd, dst_dir_fd=parent_fd)
                stage_created = False

            target_fd = _open_dir_component_nofollow(
                parent_fd, target_name, label=str(resolved_target)
            )
            try:
                _chmod_tree_fd(
                    target_fd,
                    file_mode=0o444,
                    dir_mode=0o555,
                    label=str(resolved_target),
                )
                os.fchmod(target_fd, 0o555)
            finally:
                os.close(target_fd)
        finally:
            if stage_created:
                with contextlib.suppress(OSError):
                    _rmtree_nofollow_fd(parent_fd, stage_name, label=str(stage_dir))
            os.close(parent_fd)

    return verified_entries


__all__ = [
    "CATALOG_EXCLUDED_DIRS",
    "CATALOG_EXCLUDED_EXTENSIONS",
    "MAX_CATALOG_FILE_BYTES",
    "MAX_CATALOG_TOTAL_BYTES",
    "MAX_PRIORS_INDEX_BYTES",
    "CatalogEntry",
    "CatalogError",
    "CatalogIndex",
    "compute_entry_sha256",
    "default_catalog_dir",
    "inspect_catalog_entry",
    "list_catalog_entries",
    "publish_lab_to_catalog",
    "remove_catalog_entry",
    "stage_catalog_priors_for_lab",
    "validate_entry_id",
]
