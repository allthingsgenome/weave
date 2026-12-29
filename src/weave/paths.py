"""Host lab path layout, containment validation, atomic writes, and symlink-safe hashing."""

from __future__ import annotations

import contextlib
import errno
import functools
import hashlib
import os
import re
import stat
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

_LAB_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_BRANCH_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,47}$")
_RESERVED_BRANCH_IDS = frozenset({"coordinator", "all", "shared", "default"})


class SymlinkViolationError(Exception):
    """Raised when a disallowed symlink is discovered in a validated path or tree."""


class PathContainmentError(Exception):
    """Raised when a path escapes its required containment root or overlaps trusted zones."""


def default_weave_home() -> Path:
    """Return the root Weave home directory (`WEAVE_HOME` or `~/.weave`)."""
    env_home = os.environ.get("WEAVE_HOME")
    if env_home:
        return Path(env_home).expanduser().resolve()
    return (Path.home() / ".weave").resolve()


def default_catalog_dir(weave_home: Path | None = None) -> Path:
    """Return the opt-in local prior catalog root (`<weave_home>/catalog`)."""
    base = weave_home.expanduser().resolve() if weave_home is not None else default_weave_home()
    return base / "catalog"


def _validate_lab_id(lab_id: str) -> str:
    if lab_id in {".", ".."} or not _LAB_ID_RE.fullmatch(lab_id):
        raise ValueError(
            f"Invalid lab_id {lab_id!r}: must match {_LAB_ID_RE.pattern} and not be '.' or '..'"
        )
    return lab_id


def validate_branch_id(branch_id: str) -> str:
    """Validate a safe branch ID (1-48 chars `[A-Za-z0-9][A-Za-z0-9_-]*`, non-reserved)."""
    if (
        not isinstance(branch_id, str)
        or branch_id in {".", ".."}
        or not _BRANCH_ID_RE.fullmatch(branch_id)
    ):
        raise ValueError(
            f"Invalid branch_id {branch_id!r}: must match {_BRANCH_ID_RE.pattern} "
            "and not be '.', '..', or contain path separators"
        )
    if branch_id.lower() in _RESERVED_BRANCH_IDS:
        reserved = ", ".join(sorted(_RESERVED_BRANCH_IDS))
        raise ValueError(
            f"Invalid branch_id {branch_id!r}: cannot use reserved name ({reserved})"
        )
    return branch_id


@dataclass(frozen=True, init=False)
class LabPaths:
    """Resolved Zone 1 host paths and isolated Zone 2 worktree path for one lab."""

    lab_home: Path
    db_path: Path
    policy_path: Path
    policy_sha256_path: Path
    ledger_path: Path
    sanitized_ledger_path: Path
    anchors_path: Path
    sealed_dir: Path
    records_dir: Path
    sanitized_records_dir: Path
    archive_dir: Path
    mirrors_dir: Path
    live_jobs_dir: Path
    run_dir: Path
    scratch_dir: Path
    branches_dir: Path
    shared_memory_dir: Path
    coordinator_state_dir: Path
    ensembles_dir: Path
    priors_dir: Path
    git_dir: Path
    git_meta_path: Path
    worktree_dir: Path
    global_leases_db: Path
    catalog_dir: Path

    def __init__(
        self,
        lab_home: Path,
        *,
        weave_home: Path | None = None,
        worktree_dir: Path | None = None,
        global_leases_db: Path | None = None,
    ) -> None:
        resolved_home = lab_home.expanduser().resolve()
        if weave_home is not None:
            resolved_weave_home = weave_home.expanduser().resolve()
        elif resolved_home.parent.name == "labs":
            resolved_weave_home = resolved_home.parent.parent
        else:
            resolved_weave_home = default_weave_home()

        resolved_sealed = resolved_home / "sealed"
        resolved_records = resolved_home / "records"
        resolved_sanitized = resolved_home / "sanitized_records"
        resolved_archive = resolved_home / "archive"
        resolved_mirrors = resolved_home / "mirrors"
        resolved_live_jobs = resolved_home / "live_jobs"
        resolved_run = resolved_home / "run"
        resolved_scratch = resolved_home / "scratch"
        resolved_branches = resolved_home / "branches"
        resolved_shared_memory = resolved_home / "shared_memory"
        resolved_agent_state = resolved_home / "agent_state"
        resolved_coordinator_state = resolved_agent_state / "coordinator"
        resolved_ensembles = resolved_home / "ensembles"
        resolved_priors = resolved_home / "ro_docs" / "priors"
        resolved_db = resolved_home / "lab.db"
        resolved_policy = resolved_home / "policy.json"
        resolved_policy_sha = resolved_home / "policy.sha256"
        resolved_ledger = resolved_home / "ledger.jsonl"
        resolved_sanitized_ledger = resolved_sanitized / "sanitized_ledger.jsonl"
        resolved_anchors = resolved_home / "anchors.json"
        resolved_git_dir = resolved_home / "git"
        resolved_git_meta = resolved_home / "git_meta.json"
        resolved_worktree = (
            worktree_dir.expanduser().resolve()
            if worktree_dir is not None
            else resolved_home / "worktree"
        )
        resolved_global_leases = (
            global_leases_db.expanduser().resolve()
            if global_leases_db is not None
            else resolved_weave_home / "global_leases.db"
        )
        resolved_catalog = resolved_weave_home / "catalog"

        # Ensure the agent-writable worktree never contains Zone 1 secrets or resides inside sealed.
        zone1_protected = (
            resolved_db,
            resolved_policy,
            resolved_policy_sha,
            resolved_ledger,
            resolved_anchors,
            resolved_sealed,
            resolved_records,
            resolved_sanitized,
            resolved_archive,
            resolved_mirrors,
            resolved_live_jobs,
            resolved_run,
            resolved_scratch,
            resolved_branches,
            resolved_shared_memory,
            resolved_agent_state,
            resolved_coordinator_state,
            resolved_ensembles,
            resolved_priors,
            resolved_git_dir,
            resolved_git_meta,
            resolved_global_leases,
        )
        for protected in zone1_protected:
            if resolved_worktree.is_relative_to(protected):
                raise PathContainmentError(
                    f"worktree_dir {resolved_worktree} cannot reside inside "
                    f"Zone 1 path {protected}"
                )
            if protected.is_relative_to(resolved_worktree):
                raise PathContainmentError(
                    f"Zone 1 path {protected} cannot reside inside worktree_dir {resolved_worktree}"
                )

        object.__setattr__(self, "lab_home", resolved_home)
        object.__setattr__(self, "db_path", resolved_db)
        object.__setattr__(self, "policy_path", resolved_policy)
        object.__setattr__(self, "policy_sha256_path", resolved_policy_sha)
        object.__setattr__(self, "ledger_path", resolved_ledger)
        object.__setattr__(self, "sanitized_ledger_path", resolved_sanitized_ledger)
        object.__setattr__(self, "anchors_path", resolved_anchors)
        object.__setattr__(self, "sealed_dir", resolved_sealed)
        object.__setattr__(self, "records_dir", resolved_records)
        object.__setattr__(self, "sanitized_records_dir", resolved_sanitized)
        object.__setattr__(self, "archive_dir", resolved_archive)
        object.__setattr__(self, "mirrors_dir", resolved_mirrors)
        object.__setattr__(self, "live_jobs_dir", resolved_live_jobs)
        object.__setattr__(self, "run_dir", resolved_run)
        object.__setattr__(self, "scratch_dir", resolved_scratch)
        object.__setattr__(self, "branches_dir", resolved_branches)
        object.__setattr__(self, "shared_memory_dir", resolved_shared_memory)
        object.__setattr__(self, "coordinator_state_dir", resolved_coordinator_state)
        object.__setattr__(self, "ensembles_dir", resolved_ensembles)
        object.__setattr__(self, "priors_dir", resolved_priors)
        object.__setattr__(self, "git_dir", resolved_git_dir)
        object.__setattr__(self, "git_meta_path", resolved_git_meta)
        object.__setattr__(self, "worktree_dir", resolved_worktree)
        object.__setattr__(self, "global_leases_db", resolved_global_leases)
        object.__setattr__(self, "catalog_dir", resolved_catalog)

    @classmethod
    def for_lab(
        cls,
        lab_id: str,
        *,
        weave_home: Path | None = None,
        worktree_dir: Path | None = None,
        global_leases_db: Path | None = None,
    ) -> LabPaths:
        """Construct LabPaths for a validated `lab_id` under `weave_home/labs/<lab_id>`."""
        safe_id = _validate_lab_id(lab_id)
        base_home = (weave_home or default_weave_home()).expanduser().resolve()
        return cls(
            base_home / "labs" / safe_id,
            weave_home=base_home,
            worktree_dir=worktree_dir,
            global_leases_db=global_leases_db,
        )

    def ensure_dirs(self, *, create_worktree: bool = False) -> None:
        """Create Zone 1 directories with restricted permissions on trusted roots."""
        self.global_leases_db.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.lab_home.mkdir(parents=True, exist_ok=True, mode=0o700)
        os.chmod(self.lab_home, 0o700)
        self.sealed_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        os.chmod(self.sealed_dir, 0o700)
        self.live_jobs_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        os.chmod(self.live_jobs_dir, 0o700)
        for directory in (
            self.records_dir,
            self.sanitized_records_dir,
            self.archive_dir,
            self.mirrors_dir,
            self.run_dir,
            self.scratch_dir,
            self.branches_dir,
            self.shared_memory_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)
        if create_worktree:
            self.worktree_dir.mkdir(parents=True, exist_ok=True)

    def branch_dir(self, branch_id: str) -> Path:
        """Return containment-checked host root directory for `branch_id`."""
        safe_id = validate_branch_id(branch_id)
        resolved_root = self.branches_dir.resolve()
        resolved = assert_contained_within(self.branches_dir / safe_id, resolved_root)
        if resolved == resolved_root:
            raise PathContainmentError(
                f"Branch directory for {safe_id!r} cannot resolve to branches_dir itself"
            )
        return resolved

    def branch_worktree_dir(self, branch_id: str) -> Path:
        """Return containment-checked git worktree directory for `branch_id`."""
        bdir = self.branch_dir(branch_id)
        resolved = assert_contained_within(bdir / "worktree", bdir)
        if resolved == bdir:
            raise PathContainmentError(
                f"Branch worktree for {branch_id!r} cannot resolve to branch_dir itself"
            )
        return resolved

    def branch_agent_state_dir(self, branch_id: str) -> Path:
        """Return containment-checked agent state directory for `branch_id`."""
        safe_id = validate_branch_id(branch_id)
        state_root = (self.lab_home / "agent_state" / "branches").resolve()
        resolved = assert_contained_within(state_root / safe_id, state_root)
        if resolved == state_root:
            raise PathContainmentError(
                f"Branch agent state for {safe_id!r} cannot resolve to branches state root"
            )
        return resolved

    def shared_findings_path(self) -> Path:
        """Return containment-checked read-only shared findings markdown path."""
        resolved_root = self.shared_memory_dir.resolve()
        resolved = assert_contained_within(self.shared_memory_dir / "findings.md", resolved_root)
        if resolved == resolved_root:
            raise PathContainmentError("shared_findings_path cannot resolve to shared_memory_dir")
        return resolved

    def shared_verified_evidence_path(self) -> Path:
        """Return containment-checked read-only host-generated verified evidence path."""
        resolved_root = self.shared_memory_dir.resolve()
        resolved = assert_contained_within(
            self.shared_memory_dir / "verified_evidence.md", resolved_root
        )
        if resolved == resolved_root:
            raise PathContainmentError(
                "shared_verified_evidence_path cannot resolve to shared_memory_dir"
            )
        return resolved


@dataclass(frozen=True)
class _CompiledExcludes:
    exact_names: frozenset[str]
    exact_prefixes: tuple[str, ...]
    name_globs: tuple[re.Pattern[str], ...]
    path_globs: tuple[re.Pattern[str], ...]


def _glob_to_rsync_regex(
    pat: str, *, anchored: bool, match_prefix: bool
) -> re.Pattern[str]:
    """Translate an rsync-style glob into a regex (`*`/`?`/`[...]` never cross `/`)."""
    i = 0
    n = len(pat)
    out: list[str] = ["^" if anchored else "(?:^|/)"]
    while i < n:
        ch = pat[i]
        if ch == "*" and i + 1 < n and pat[i + 1] == "*":
            if i + 2 < n and pat[i + 2] == "/":
                out.append("(?:.+/)?")
                i += 3
            else:
                out.append(".*")
                i += 2
        elif ch == "*":
            out.append("[^/]*")
            i += 1
        elif ch == "?":
            out.append("[^/]")
            i += 1
        elif ch == "[":
            j = i + 1
            if j < n and pat[j] in ("!", "^"):
                j += 1
            if j < n and pat[j] == "]":
                j += 1
            while j < n and pat[j] != "]":
                j += 1
            if j >= n:
                out.append(re.escape("["))
                i += 1
            else:
                stuff = pat[i + 1 : j]
                if stuff.startswith("!"):
                    stuff = "^" + stuff[1:]
                stuff = stuff.replace("\\", r"\\")
                stuff = re.sub(r"([&~|])", r"\\\1", stuff)
                if stuff.startswith("--"):
                    stuff = "\\" + stuff
                out.append(f"(?!/)[{stuff}]")
                i = j + 1
        else:
            out.append(re.escape(ch))
            i += 1
    out.append("(?:/.*)?$" if match_prefix else "$")
    expr = "".join(out)
    try:
        return re.compile(expr)
    except re.error:
        literal = re.escape(pat)
        prefix = "^" if anchored else "(?:^|/)"
        suffix = "(?:/.*)?$" if match_prefix else "$"
        return re.compile(f"{prefix}{literal}{suffix}")


@functools.lru_cache(maxsize=64)
def _compile_exclude_patterns(exclude_patterns: frozenset[str]) -> _CompiledExcludes:
    exact_names: set[str] = set()
    exact_prefixes: list[str] = []
    name_globs: list[re.Pattern[str]] = []
    path_globs: list[re.Pattern[str]] = []
    for raw_pat in sorted(exclude_patterns):
        pat = raw_pat.strip().strip("/")
        if not pat or pat == ".":
            continue
        has_glob = any(ch in pat for ch in ("*", "?", "["))
        if "/" in pat:
            if has_glob:
                path_globs.append(_glob_to_rsync_regex(pat, anchored=True, match_prefix=True))
            else:
                exact_prefixes.append(pat)
        elif "**" in pat:
            path_globs.append(_glob_to_rsync_regex(pat, anchored=False, match_prefix=True))
        elif has_glob:
            name_globs.append(_glob_to_rsync_regex(pat, anchored=True, match_prefix=False))
        else:
            exact_names.add(pat)
    return _CompiledExcludes(
        exact_names=frozenset(exact_names),
        exact_prefixes=tuple(exact_prefixes),
        name_globs=tuple(name_globs),
        path_globs=tuple(path_globs),
    )


def is_excluded_relative_path(rel_posix: str, exclude_patterns: frozenset[str]) -> bool:
    """Return True if `rel_posix` matches a basename, relative prefix, or rsync-style glob."""
    if not exclude_patterns:
        return False
    norm = rel_posix.strip("/")
    if not norm or norm == ".":
        return False
    compiled = _compile_exclude_patterns(exclude_patterns)
    parts = norm.split("/")
    if compiled.exact_names and any(part in compiled.exact_names for part in parts):
        return True
    for prefix in compiled.exact_prefixes:
        if norm == prefix or norm.startswith(prefix + "/"):
            return True
    if compiled.name_globs:
        for rx in compiled.name_globs:
            if any(rx.match(part) is not None for part in parts):
                return True
    if compiled.path_globs:
        for rx in compiled.path_globs:
            if rx.search(norm) is not None:
                return True
    return False


def _validate_rel_part(part: str) -> None:
    if not part or part in {".", ".."} or "/" in part or "\\" in part or "\x00" in part:
        raise PathContainmentError(f"Invalid path component: {part!r}")


def _open_dir_component_nofollow(dir_fd: int, name: str, *, label: str) -> int:
    try:
        fd = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=dir_fd)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise SymlinkViolationError(f"Symlink disallowed in directory path: {label}") from exc
        if exc.errno == errno.ENOTDIR:
            with contextlib.suppress(OSError):
                st = os.lstat(name, dir_fd=dir_fd)
                if stat.S_ISLNK(st.st_mode):
                    raise SymlinkViolationError(
                        f"Symlink disallowed in directory path: {label}"
                    ) from exc
            raise NotADirectoryError(f"Expected directory: {label}") from exc
        raise
    try:
        st = os.fstat(fd)
        if not stat.S_ISDIR(st.st_mode):
            raise NotADirectoryError(f"Expected directory: {label}")
        return fd
    except BaseException:
        os.close(fd)
        raise


def open_subpath_dir_nofollow(
    root_fd: int,
    rel_parts: Sequence[str],
    *,
    create: bool = False,
    mode: int = 0o755,
    root_label: str = "",
) -> int:
    """Walk or create `rel_parts` beneath `root_fd` using `O_DIRECTORY | O_NOFOLLOW`."""
    cur_fd = os.dup(root_fd)
    try:
        prefix = root_label.rstrip("/")
        for part in rel_parts:
            _validate_rel_part(part)
            label = f"{prefix}/{part}" if prefix else part
            try:
                nxt_fd = _open_dir_component_nofollow(cur_fd, part, label=label)
            except FileNotFoundError:
                if not create:
                    raise
                with contextlib.suppress(FileExistsError):
                    os.mkdir(part, mode, dir_fd=cur_fd)
                nxt_fd = _open_dir_component_nofollow(cur_fd, part, label=label)
            os.close(cur_fd)
            cur_fd = nxt_fd
            prefix = label
        return cur_fd
    except BaseException:
        os.close(cur_fd)
        raise


def open_dir_nofollow(
    path: Path,
    *,
    create: bool = False,
    mode: int = 0o755,
    anchor_root: Path | None = None,
) -> int:
    """Open directory `path` via `O_DIRECTORY | O_NOFOLLOW` traversal, optionally anchored."""
    raw_str = str(path)
    if "\x00" in raw_str:
        raise PathContainmentError(f"Invalid path with NUL byte: {path!r}")
    expanded = Path(os.path.expanduser(raw_str))
    if os.path.islink(expanded):
        raise SymlinkViolationError(f"Symlink disallowed at directory: {path}")
    if ".." in expanded.parts:
        raise PathContainmentError(f"Parent traversal '..' disallowed in path: {path}")

    if anchor_root is not None:
        anchor_str = str(anchor_root)
        if "\x00" in anchor_str:
            raise PathContainmentError(f"Invalid anchor root with NUL byte: {anchor_root!r}")
        expanded_anchor = Path(os.path.expanduser(anchor_str))
        if os.path.islink(expanded_anchor):
            raise SymlinkViolationError(f"Symlink disallowed at anchor root: {anchor_root}")
        resolved_anchor = expanded_anchor.resolve()
        cand_lexical = (
            Path(os.path.abspath(str(resolved_anchor / expanded)))
            if not expanded.is_absolute()
            else Path(os.path.abspath(str(expanded)))
        )
        if not cand_lexical.is_relative_to(resolved_anchor):
            raise PathContainmentError(
                f"Path {path} escapes anchor root {resolved_anchor}"
            )
        rel_parts = cand_lexical.relative_to(resolved_anchor).parts
        try:
            anchor_fd = os.open(
                resolved_anchor, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
            )
        except OSError as exc:
            if exc.errno == errno.ELOOP:
                raise SymlinkViolationError(
                    f"Symlink disallowed at anchor root: {resolved_anchor}"
                ) from exc
            if exc.errno == errno.ENOTDIR:
                with contextlib.suppress(OSError):
                    if stat.S_ISLNK(os.lstat(resolved_anchor).st_mode):
                        raise SymlinkViolationError(
                            f"Symlink disallowed at anchor root: {resolved_anchor}"
                        ) from exc
                raise NotADirectoryError(
                    f"Expected directory at anchor root: {resolved_anchor}"
                ) from exc
            raise
        try:
            return open_subpath_dir_nofollow(
                anchor_fd,
                rel_parts,
                create=create,
                mode=mode,
                root_label=str(resolved_anchor),
            )
        finally:
            os.close(anchor_fd)

    abs_str = os.path.abspath(str(expanded))
    parts = [part for part in Path(abs_str).parts if part != "/"]
    root_fd = os.open("/", os.O_RDONLY | os.O_DIRECTORY)
    try:
        return open_subpath_dir_nofollow(
            root_fd,
            parts,
            create=create,
            mode=mode,
            root_label="/",
        )
    finally:
        os.close(root_fd)


def _hash_regular_file_fd(parent_fd: int, name: str, *, full_label: str) -> tuple[int, bytes]:
    """Open `name` under `parent_fd` with O_NOFOLLOW|O_NONBLOCK, verify regular file, hash."""
    try:
        fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent_fd)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise SymlinkViolationError(f"Symlink disallowed on open: {full_label}") from exc
        if exc.errno == errno.ENXIO:
            raise PathContainmentError(
                f"Non-regular file disallowed in hashed tree: {full_label}"
            ) from exc
        raise

    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise PathContainmentError(
                f"Non-regular file disallowed in hashed tree: {full_label}"
            )
        file_hasher = hashlib.sha256()
        file_size = 0
        while chunk := os.read(fd, 65536):
            file_size += len(chunk)
            file_hasher.update(chunk)
        return file_size, file_hasher.digest()
    finally:
        os.close(fd)


def _walk_checked_tree_fd(
    cur_fd: int,
    *,
    root_label: str,
    rel_prefix: str,
    exclude_dirs: frozenset[str],
    collect_hashes: bool,
    out_entries: list[tuple[str, bool, int, bytes]],
) -> None:
    entries = sorted(os.scandir(cur_fd), key=lambda entry: entry.name)
    for entry in entries:
        name = entry.name
        full_label = f"{root_label}/{rel_prefix}/{name}" if rel_prefix else f"{root_label}/{name}"
        if entry.is_symlink():
            raise SymlinkViolationError(f"Symlink disallowed: {full_label}")
        cand_rel = f"{rel_prefix}/{name}" if rel_prefix else name
        if is_excluded_relative_path(cand_rel, exclude_dirs):
            continue
        if entry.is_dir(follow_symlinks=False):
            if collect_hashes:
                out_entries.append((cand_rel, True, 0, b""))
            sub_fd = _open_dir_component_nofollow(cur_fd, name, label=full_label)
            try:
                _walk_checked_tree_fd(
                    sub_fd,
                    root_label=root_label,
                    rel_prefix=cand_rel,
                    exclude_dirs=exclude_dirs,
                    collect_hashes=collect_hashes,
                    out_entries=out_entries,
                )
            finally:
                os.close(sub_fd)
        else:
            if collect_hashes:
                file_size, file_digest = _hash_regular_file_fd(
                    cur_fd, name, full_label=full_label
                )
                out_entries.append((cand_rel, False, file_size, file_digest))


def assert_no_symlinks(root: Path, *, exclude_dirs: frozenset[str] = frozenset()) -> None:
    """Fail closed if `root` or any non-excluded descendant is a symlink."""
    if os.path.islink(root):
        raise SymlinkViolationError(f"Symlink disallowed at root: {root}")
    if not os.path.lexists(root):
        raise FileNotFoundError(root)
    if not os.path.isdir(root):
        parent_fd = open_dir_nofollow(root.parent, create=False)
        try:
            try:
                fd = os.open(
                    root.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent_fd
                )
            except OSError as exc:
                if exc.errno == errno.ELOOP:
                    raise SymlinkViolationError(f"Symlink disallowed at root: {root}") from exc
                if exc.errno == errno.ENXIO:
                    return
                raise
            os.close(fd)
        finally:
            os.close(parent_fd)
        return

    root_fd = open_dir_nofollow(root, create=False)
    try:
        _walk_checked_tree_fd(
            root_fd,
            root_label=str(root),
            rel_prefix="",
            exclude_dirs=exclude_dirs,
            collect_hashes=False,
            out_entries=[],
        )
    finally:
        os.close(root_fd)


def assert_contained_within(path: Path, root: Path) -> Path:
    """Resolve `path` and verify it stays strictly within `root`."""
    try:
        resolved_root = root.expanduser().resolve()
        candidate = path.expanduser()
        if not candidate.is_absolute():
            candidate = resolved_root / candidate
        resolved_path = candidate.resolve()
    except (OSError, ValueError, RuntimeError) as exc:
        raise PathContainmentError(f"Invalid path {path!r} for root {root!r}: {exc}") from exc

    if not resolved_path.is_relative_to(resolved_root):
        raise PathContainmentError(
            f"Path {path} (resolved {resolved_path}) escapes root {resolved_root}"
        )
    return resolved_path


def hash_directory_tree(root: Path, *, exclude_dirs: frozenset[str] = frozenset()) -> str:
    """Compute a deterministic SHA-256 over paths and contents after banning symlinks."""
    if os.path.islink(root):
        raise SymlinkViolationError(f"Symlink disallowed at root: {root}")
    if not os.path.lexists(root):
        raise FileNotFoundError(root)
    if not os.path.isdir(root):
        raise NotADirectoryError(f"Expected directory for tree hash: {root}")

    root_fd = open_dir_nofollow(root, create=False)
    entries: list[tuple[str, bool, int, bytes]] = []
    try:
        _walk_checked_tree_fd(
            root_fd,
            root_label=str(root),
            rel_prefix="",
            exclude_dirs=exclude_dirs,
            collect_hashes=True,
            out_entries=entries,
        )
    finally:
        os.close(root_fd)

    entries.sort(key=lambda item: (item[0], 0 if item[1] else 1))

    tree_hasher = hashlib.sha256()
    for rel_posix, is_dir, file_size, file_digest in entries:
        rel_bytes = rel_posix.encode("utf-8")
        if is_dir:
            tree_hasher.update(b"D\x00" + rel_bytes + b"\x00")
            continue

        tree_hasher.update(
            b"F\x00"
            + rel_bytes
            + b"\x00"
            + str(file_size).encode("ascii")
            + b"\x00"
            + file_digest
            + b"\x00"
        )
    return tree_hasher.hexdigest()


def _copy_regular_file_fd(
    src_parent_fd: int,
    src_name: str,
    dst_parent_fd: int,
    dst_name: str,
    *,
    src_label: str,
    dst_label: str,
    mode: int | None = None,
    sync_file: bool = False,
) -> int:
    _validate_rel_part(src_name)
    _validate_rel_part(dst_name)
    try:
        in_fd = os.open(
            src_name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=src_parent_fd
        )
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise SymlinkViolationError(f"Symlink disallowed on open: {src_label}") from exc
        if exc.errno == errno.ENXIO:
            raise PathContainmentError(f"Non-regular file disallowed: {src_label}") from exc
        raise

    tmp_name: str | None = None
    try:
        st = os.fstat(in_fd)
        if not stat.S_ISREG(st.st_mode):
            raise PathContainmentError(f"Non-regular file disallowed: {src_label}")

        try:
            dst_st = os.lstat(dst_name, dir_fd=dst_parent_fd)
            if stat.S_ISLNK(dst_st.st_mode):
                raise SymlinkViolationError(
                    f"Symlink disallowed at destination: {dst_label}"
                )
        except FileNotFoundError:
            pass

        cand_tmp = f".{dst_name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
        out_fd = os.open(
            cand_tmp,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
            0o600,
            dir_fd=dst_parent_fd,
        )
        tmp_name = cand_tmp
        total_bytes = 0
        try:
            while chunk := os.read(in_fd, 65536):
                view = memoryview(chunk)
                written = 0
                while written < len(chunk):
                    written += os.write(out_fd, view[written:])
                total_bytes += len(chunk)
            if sync_file:
                os.fsync(out_fd)
            os.fchmod(out_fd, mode if mode is not None else stat.S_IMODE(st.st_mode))
        finally:
            os.close(out_fd)

        os.replace(cand_tmp, dst_name, src_dir_fd=dst_parent_fd, dst_dir_fd=dst_parent_fd)
        tmp_name = None
        return total_bytes
    finally:
        os.close(in_fd)
        if tmp_name is not None:
            with contextlib.suppress(OSError):
                os.unlink(tmp_name, dir_fd=dst_parent_fd)


def _copy_tree_fd(
    src_fd: int,
    dst_fd: int,
    *,
    src_label: str,
    dst_label: str,
    rel_prefix: str,
    exclude_dirs: frozenset[str],
) -> tuple[int, int]:
    total_bytes = 0
    file_count = 0
    entries = sorted(os.scandir(src_fd), key=lambda entry: entry.name)
    for entry in entries:
        name = entry.name
        s_label = f"{src_label}/{name}"
        d_label = f"{dst_label}/{name}"
        if entry.is_symlink():
            raise SymlinkViolationError(f"Symlink disallowed: {s_label}")
        cand_rel = f"{rel_prefix}/{name}" if rel_prefix else name
        if is_excluded_relative_path(cand_rel, exclude_dirs):
            continue
        if entry.is_dir(follow_symlinks=False):
            sub_src_fd = _open_dir_component_nofollow(src_fd, name, label=s_label)
            try:
                with contextlib.suppress(FileExistsError):
                    os.mkdir(name, 0o755, dir_fd=dst_fd)
                sub_dst_fd = _open_dir_component_nofollow(dst_fd, name, label=d_label)
                try:
                    sub_bytes, sub_files = _copy_tree_fd(
                        sub_src_fd,
                        sub_dst_fd,
                        src_label=s_label,
                        dst_label=d_label,
                        rel_prefix=cand_rel,
                        exclude_dirs=exclude_dirs,
                    )
                    total_bytes += sub_bytes
                    file_count += sub_files
                finally:
                    os.close(sub_dst_fd)
            finally:
                os.close(sub_src_fd)
        else:
            total_bytes += _copy_regular_file_fd(
                src_fd,
                name,
                dst_fd,
                name,
                src_label=s_label,
                dst_label=d_label,
            )
            file_count += 1
    return total_bytes, file_count


def copy_tree_nofollow(
    src_root: Path,
    dst_root: Path,
    *,
    exclude_dirs: frozenset[str] = frozenset(),
    anchor_root: Path | None = None,
) -> tuple[int, int]:
    """Copy directory tree using `dir_fd`-anchored `O_DIRECTORY | O_NOFOLLOW` operations."""
    if os.path.islink(src_root):
        raise SymlinkViolationError(f"Symlink disallowed at source: {src_root}")
    if os.path.islink(dst_root):
        raise SymlinkViolationError(f"Symlink disallowed at destination: {dst_root}")

    src_fd = open_dir_nofollow(src_root, create=False)
    try:
        dst_fd = open_dir_nofollow(dst_root, create=True, anchor_root=anchor_root)
        try:
            return _copy_tree_fd(
                src_fd,
                dst_fd,
                src_label=str(src_root),
                dst_label=str(dst_root),
                rel_prefix="",
                exclude_dirs=exclude_dirs,
            )
        finally:
            os.close(dst_fd)
    finally:
        os.close(src_fd)


def atomic_replace_file_nofollow(
    src_file: Path,
    dst_path: Path,
    *,
    anchor_root: Path | None = None,
    mode: int | None = None,
) -> Path:
    """Atomically replace `dst_path` with `src_file` via `dir_fd`-anchored `O_NOFOLLOW` ops."""
    if os.path.islink(src_file):
        raise SymlinkViolationError(f"Symlink disallowed at source file: {src_file}")
    if os.path.islink(dst_path):
        raise SymlinkViolationError(f"Symlink disallowed at destination file: {dst_path}")
    _validate_rel_part(src_file.name)
    _validate_rel_part(dst_path.name)

    src_parent_fd = open_dir_nofollow(src_file.parent, create=False)
    try:
        dst_parent_fd = open_dir_nofollow(dst_path.parent, create=True, anchor_root=anchor_root)
        try:
            _copy_regular_file_fd(
                src_parent_fd,
                src_file.name,
                dst_parent_fd,
                dst_path.name,
                src_label=str(src_file),
                dst_label=str(dst_path),
                mode=mode,
                sync_file=True,
            )
            return dst_path.expanduser().resolve()
        finally:
            os.close(dst_parent_fd)
    finally:
        os.close(src_parent_fd)


def _rmtree_dir_fd(parent_fd: int, name: str, *, label: str) -> None:
    _validate_rel_part(name)
    try:
        st = os.lstat(name, dir_fd=parent_fd)
    except FileNotFoundError:
        return
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
        os.unlink(name, dir_fd=parent_fd)
        return
    dir_fd = _open_dir_component_nofollow(parent_fd, name, label=label)
    try:
        for entry in list(os.scandir(dir_fd)):
            if entry.is_symlink() or not entry.is_dir(follow_symlinks=False):
                os.unlink(entry.name, dir_fd=dir_fd)
            else:
                _rmtree_dir_fd(dir_fd, entry.name, label=f"{label}/{entry.name}")
    finally:
        os.close(dir_fd)
    os.rmdir(name, dir_fd=parent_fd)


def atomic_replace_dir_nofollow(
    staged_dir: Path,
    target_dir: Path,
    *,
    anchor_root: Path | None = None,
) -> Path:
    """Atomically replace `target_dir` with `staged_dir` via `dir_fd`-anchored swap + rollback."""
    if os.path.islink(staged_dir):
        raise SymlinkViolationError(f"Symlink disallowed at staged_dir: {staged_dir}")
    if os.path.islink(target_dir):
        raise SymlinkViolationError(f"Symlink disallowed at target_dir: {target_dir}")
    target_name = target_dir.name
    _validate_rel_part(target_name)

    src_fd = open_dir_nofollow(staged_dir, create=False)
    try:
        parent_fd = open_dir_nofollow(target_dir.parent, create=True, anchor_root=anchor_root)
        try:
            target_exists = False
            try:
                st = os.lstat(target_name, dir_fd=parent_fd)
                if stat.S_ISLNK(st.st_mode):
                    raise SymlinkViolationError(
                        f"Symlink disallowed at target directory: {target_dir}"
                    )
                if not stat.S_ISDIR(st.st_mode):
                    raise NotADirectoryError(
                        f"Target exists and is not a directory: {target_dir}"
                    )
                target_exists = True
            except FileNotFoundError:
                target_exists = False

            tmp_stage_name = f".{target_name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.stage.tmp"
            backup_name = f".{target_name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.bak.tmp"
            os.mkdir(tmp_stage_name, 0o755, dir_fd=parent_fd)
            stage_created = True
            try:
                tmp_stage_fd = _open_dir_component_nofollow(
                    parent_fd, tmp_stage_name, label=str(target_dir.parent / tmp_stage_name)
                )
                try:
                    _copy_tree_fd(
                        src_fd,
                        tmp_stage_fd,
                        src_label=str(staged_dir),
                        dst_label=str(target_dir.parent / tmp_stage_name),
                        rel_prefix="",
                        exclude_dirs=frozenset(),
                    )
                finally:
                    os.close(tmp_stage_fd)

                if target_exists:
                    os.replace(
                        target_name, backup_name, src_dir_fd=parent_fd, dst_dir_fd=parent_fd
                    )
                    try:
                        os.replace(
                            tmp_stage_name,
                            target_name,
                            src_dir_fd=parent_fd,
                            dst_dir_fd=parent_fd,
                        )
                        stage_created = False
                    except BaseException:
                        with contextlib.suppress(OSError):
                            os.replace(
                                backup_name,
                                target_name,
                                src_dir_fd=parent_fd,
                                dst_dir_fd=parent_fd,
                            )
                        raise
                    _rmtree_dir_fd(
                        parent_fd, backup_name, label=str(target_dir.parent / backup_name)
                    )
                else:
                    os.replace(
                        tmp_stage_name, target_name, src_dir_fd=parent_fd, dst_dir_fd=parent_fd
                    )
                    stage_created = False
            finally:
                if stage_created:
                    with contextlib.suppress(OSError):
                        _rmtree_dir_fd(
                            parent_fd,
                            tmp_stage_name,
                            label=str(target_dir.parent / tmp_stage_name),
                        )
            return target_dir.expanduser().resolve()
        finally:
            os.close(parent_fd)
    finally:
        os.close(src_fd)


def atomic_write_text(
    path: Path,
    text: str,
    *,
    mode: int | None = None,
    anchor_root: Path | None = None,
) -> None:
    """Atomically write UTF-8 text via `dir_fd`-anchored `O_NOFOLLOW` temp file, fsync, replace."""
    raw_str = str(path)
    if "\x00" in raw_str:
        raise PathContainmentError(f"Invalid path with NUL byte: {path!r}")
    expanded = Path(os.path.expanduser(raw_str))
    if ".." in expanded.parts:
        raise PathContainmentError(f"Parent traversal '..' disallowed in path: {path}")
    dst_name = expanded.name
    _validate_rel_part(dst_name)

    parent_fd = open_dir_nofollow(expanded.parent, create=True, anchor_root=anchor_root)
    tmp_name: str | None = None
    try:
        try:
            dst_st = os.lstat(dst_name, dir_fd=parent_fd)
            if stat.S_ISLNK(dst_st.st_mode):
                raise SymlinkViolationError(f"Symlink disallowed at destination: {path}")
        except FileNotFoundError:
            pass

        cand_tmp = f".{dst_name[:48]}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
        out_fd = os.open(
            cand_tmp,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
            0o600,
            dir_fd=parent_fd,
        )
        tmp_name = cand_tmp
        try:
            payload = text.encode("utf-8")
            view = memoryview(payload)
            written = 0
            while written < len(payload):
                written += os.write(out_fd, view[written:])
            os.fsync(out_fd)
            if mode is not None:
                os.fchmod(out_fd, mode)
        finally:
            os.close(out_fd)

        os.replace(cand_tmp, dst_name, src_dir_fd=parent_fd, dst_dir_fd=parent_fd)
        tmp_name = None
    finally:
        if tmp_name is not None:
            with contextlib.suppress(OSError):
                os.unlink(tmp_name, dir_fd=parent_fd)
        os.close(parent_fd)


__all__ = [
    "LabPaths",
    "PathContainmentError",
    "SymlinkViolationError",
    "assert_contained_within",
    "assert_no_symlinks",
    "atomic_replace_dir_nofollow",
    "atomic_replace_file_nofollow",
    "atomic_write_text",
    "copy_tree_nofollow",
    "default_catalog_dir",
    "default_weave_home",
    "hash_directory_tree",
    "open_dir_nofollow",
    "open_subpath_dir_nofollow",
    "validate_branch_id",
]
