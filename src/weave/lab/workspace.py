"""Git worktree workspace management, symlink-safe snapshots, and eval artifact archival."""

from __future__ import annotations

import contextlib
import errno
import hashlib
import json
import math
import os
import shutil
import stat
import subprocess
import threading
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from weave.lab.db import LabDB
from weave.paths import (
    LabPaths,
    PathContainmentError,
    SymlinkViolationError,
    assert_contained_within,
    assert_no_symlinks,
    atomic_replace_file_nofollow,
    atomic_write_text,
    copy_tree_nofollow,
    hash_directory_tree,
    is_excluded_relative_path,
    open_dir_nofollow,
    open_subpath_dir_nofollow,
    validate_branch_id,
)
from weave.types import (
    CampaignPolicy,
    DecisionAction,
    DecisionRecord,
    EvalReceipt,
    FeedbackMode,
    IsolationTier,
    has_limit_violation,
)

EXCLUDED_WORKSPACE_DIRS = frozenset(
    {".git", ".pixi", ".venv", "__pycache__", "memory", ".weave_agent"}
)
PRESERVED_UNTRACKED_DIRS = frozenset({"memory", ".weave_agent", ".pixi", ".venv"})
ENV_LOCKFILE_NAMES = ("pixi.toml", "pixi.lock", "requirements.txt", "colab_requirements.txt")
WEAVEIGNORE_FILENAME = ".weaveignore"
_MAX_WEAVEIGNORE_BYTES = 64 * 1024
_MAX_WEAVEIGNORE_PATTERNS = 1000


def resolve_workspace_stage_excludes(
    worktree_dir: Path,
    *,
    extra_sync_dirs: Sequence[Path] = (),
) -> frozenset[str]:
    """Compute staging exclude patterns combining defaults, `.weaveignore`, and local sync dirs."""
    resolved_root = worktree_dir.expanduser().resolve()
    patterns: set[str] = set(EXCLUDED_WORKSPACE_DIRS)

    raw_lines: list[str] = []
    wt_fd: int | None = None
    try:
        wt_fd = os.open(
            resolved_root,
            os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
        )
    except OSError:
        wt_fd = None

    if wt_fd is not None:
        try:
            ignore_fd: int | None = None
            try:
                ignore_fd = os.open(
                    WEAVEIGNORE_FILENAME,
                    os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK,
                    dir_fd=wt_fd,
                )
            except OSError:
                ignore_fd = None
            if ignore_fd is not None:
                try:
                    st = os.fstat(ignore_fd)
                    if stat.S_ISREG(st.st_mode):
                        chunks: list[bytes] = []
                        remaining = _MAX_WEAVEIGNORE_BYTES
                        while remaining > 0:
                            chunk = os.read(ignore_fd, min(65536, remaining))
                            if not chunk:
                                break
                            chunks.append(chunk)
                            remaining -= len(chunk)
                        raw_bytes = b"".join(chunks)
                        raw_lines = raw_bytes.decode("utf-8", errors="replace").splitlines()
                except OSError:
                    raw_lines = []
                finally:
                    os.close(ignore_fd)
        finally:
            os.close(wt_fd)

    if raw_lines:
        added_from_ignore = 0
        for raw_line in raw_lines:
            if added_from_ignore >= _MAX_WEAVEIGNORE_PATTERNS:
                break
            cleaned = raw_line.strip()
            if not cleaned or cleaned.startswith("#"):
                continue
            while cleaned.startswith("./"):
                cleaned = cleaned[2:]
            cleaned = cleaned.strip("/")
            if not cleaned or cleaned == ".":
                continue
            parts = Path(cleaned).parts
            if ".." in parts or "." in parts:
                continue
            if cleaned not in patterns:
                patterns.add(cleaned)
                added_from_ignore += 1

    for sync_dir in extra_sync_dirs:
        try:
            expanded = sync_dir.expanduser()
            candidate = expanded if expanded.is_absolute() else (resolved_root / expanded)
            resolved_sync = candidate.resolve()
            if resolved_sync == resolved_root or not resolved_sync.is_relative_to(resolved_root):
                continue
            rel = resolved_sync.relative_to(resolved_root).as_posix().strip("/")
        except (OSError, ValueError):
            continue
        if rel and rel != ".":
            patterns.add(rel)

    return frozenset(patterns)


class WorkspaceError(RuntimeError):
    """Raised when git worktree initialization, decision commit, or archival fails."""


class EvalArchiveManifest(BaseModel):
    """Immutable Zone 1 archive manifest for one evaluation snapshot."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    eval_id: int = Field(ge=1)
    archive_dir: Path
    code_snapshot_dir: Path
    code_tree_sha256: str = Field(min_length=64, max_length=64)
    checkpoint_dir: Path | None = None
    checkpoint_sha256: str | None = None
    checkpoint_file_name: str | None = None
    env_dir: Path
    env_files: dict[str, str] = Field(default_factory=dict)
    env_sha256: str | None = None
    git_commit: str | None = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


_HARDENED_GIT_CONFIG_ARGS: tuple[str, ...] = (
    "-c",
    "user.name=Weave",
    "-c",
    "user.email=weave@local",
    "-c",
    "core.hooksPath=/dev/null",
    "-c",
    "core.fsmonitor=false",
    "-c",
    "core.autocrlf=false",
    "-c",
    "diff.external=",
    "-c",
    "core.pager=cat",
    "-c",
    "protocol.ext.allow=never",
)
_GIT_BASELINE_ENV_KEYS: tuple[str, ...] = ("PATH", "HOME", "LANG", "LC_ALL", "TMPDIR")


def _hardened_git_env(
    *, git_dir: Path | None = None, work_tree: Path | None = None
) -> dict[str, str]:
    env: dict[str, str] = {}
    for key in _GIT_BASELINE_ENV_KEYS:
        val = os.environ.get(key)
        if val is not None:
            env[key] = val
    env["GIT_CONFIG_NOSYSTEM"] = "1"
    env["GIT_CONFIG_GLOBAL"] = "/dev/null"
    env["GIT_ATTR_NOSYSTEM"] = "1"
    env["GIT_TERMINAL_PROMPT"] = "0"
    if git_dir is not None:
        env["GIT_DIR"] = str(git_dir)
    if work_tree is not None:
        env["GIT_WORK_TREE"] = str(work_tree)
    return env


def _inject_commit_no_verify(args: Sequence[str]) -> list[str]:
    arg_list = list(args)
    if arg_list and arg_list[0] == "commit" and "--no-verify" not in arg_list:
        return ["commit", "--no-verify", *arg_list[1:]]
    return arg_list


def _run_git_raw(
    repo: Path | None, *args: str, check: bool = True
) -> subprocess.CompletedProcess[str]:
    """Run hardened `git` against `repo` (for initial attach / separate-git-dir setup only)."""
    cmd: list[str] = ["git"]
    if repo is not None:
        cmd.extend(["-C", str(repo)])
    cmd.extend(_HARDENED_GIT_CONFIG_ARGS)
    cmd.extend(_inject_commit_no_verify(args))
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        check=False,
        env=_hardened_git_env(),
    )
    if check and proc.returncode != 0:
        location = str(repo) if repo is not None else "host"
        raise WorkspaceError(
            f"git {' '.join(args)} failed in {location} (rc={proc.returncode}): "
            f"{proc.stderr.strip() or proc.stdout.strip()}"
        )
    return proc


def run_git_hardened(
    git_dir: Path,
    work_tree: Path,
    *args: str,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    """Run hardened `git` anchored explicitly to Zone 1 `git_dir` and `work_tree`."""
    if os.path.islink(git_dir):
        raise SymlinkViolationError(f"git_dir cannot be a symlink: {git_dir}")
    if os.path.islink(work_tree):
        raise SymlinkViolationError(f"work_tree cannot be a symlink: {work_tree}")
    resolved_gd = git_dir.expanduser().resolve()
    resolved_wt = work_tree.expanduser().resolve()
    if resolved_gd == resolved_wt or resolved_gd.is_relative_to(resolved_wt):
        raise PathContainmentError(
            f"git_dir {resolved_gd} cannot reside inside work_tree {resolved_wt}"
        )
    cmd = [
        "git",
        f"--git-dir={resolved_gd}",
        f"--work-tree={resolved_wt}",
        *_HARDENED_GIT_CONFIG_ARGS,
        *_inject_commit_no_verify(args),
    ]
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        check=False,
        env=_hardened_git_env(git_dir=resolved_gd, work_tree=resolved_wt),
    )
    if check and proc.returncode != 0:
        raise WorkspaceError(
            f"git {' '.join(args)} failed for git_dir={resolved_gd} (rc={proc.returncode}): "
            f"{proc.stderr.strip() or proc.stdout.strip()}"
        )
    return proc


_run_git_with_dir = run_git_hardened


def _validate_resolved_zone1_git_dir(
    candidate: Path,
    *,
    forbidden_roots: Sequence[Path],
    label: str,
) -> Path:
    if os.path.islink(candidate):
        raise SymlinkViolationError(f"Symlink disallowed in {label}: {candidate}")
    # Also ensure no symlink component from candidate up if inside Zone 1 or external repo.
    resolved = candidate.expanduser().resolve()
    if not resolved.is_dir():
        raise WorkspaceError(f"{label} is not a valid directory: {resolved}")
    for root in forbidden_roots:
        resolved_root = root.expanduser().resolve()
        if resolved == resolved_root or resolved.is_relative_to(resolved_root):
            raise PathContainmentError(
                f"{label} {resolved} cannot reside inside worktree {resolved_root}"
            )
    return resolved


def resolve_zone1_git_dir(
    paths: LabPaths,
    *,
    branch_id: str | None = None,
    work_tree: Path | None = None,
) -> Path | None:
    """Resolve the Zone 1 `git_dir` for the base lab or `branch_id`, never reading `<wt>/.git`."""
    effective_wt = (
        work_tree.expanduser().resolve() if work_tree is not None else paths.worktree_dir
    )
    forbidden: tuple[Path, ...] = (effective_wt, paths.worktree_dir)

    if branch_id is not None:
        safe_branch = validate_branch_id(branch_id)
        branch_dir = paths.branch_dir(safe_branch)
        if os.path.islink(branch_dir):
            raise SymlinkViolationError(f"Symlink disallowed in branch_dir: {branch_dir}")
        gitdir_txt = branch_dir / "gitdir.txt"
        if os.path.islink(gitdir_txt):
            raise SymlinkViolationError(f"Symlink disallowed in {gitdir_txt}")
        if not gitdir_txt.exists():
            return None
        raw_gd = gitdir_txt.read_text(encoding="utf-8").strip()
        if not raw_gd:
            raise WorkspaceError(f"Empty branch gitdir metadata file: {gitdir_txt}")
        branch_wt = paths.branch_worktree_dir(safe_branch)
        return _validate_resolved_zone1_git_dir(
            Path(raw_gd),
            forbidden_roots=(*forbidden, branch_wt),
            label=f"branch {safe_branch!r} git_dir",
        )

    meta_path = paths.git_meta_path
    if os.path.islink(meta_path):
        raise SymlinkViolationError(f"Symlink disallowed in {meta_path}")
    if meta_path.exists():
        try:
            raw_data = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise WorkspaceError(f"Corrupt Zone 1 git metadata {meta_path}: {exc}") from exc
        if not isinstance(raw_data, dict) or not isinstance(raw_data.get("git_dir"), str):
            raise WorkspaceError(f"Invalid Zone 1 git metadata schema in {meta_path}")
        raw_gd = raw_data["git_dir"].strip()
        if not raw_gd:
            raise WorkspaceError(f"Empty git_dir in {meta_path}")
        return _validate_resolved_zone1_git_dir(
            Path(raw_gd),
            forbidden_roots=forbidden,
            label="base git_dir",
        )

    if os.path.islink(paths.git_dir):
        raise SymlinkViolationError(f"Symlink disallowed in {paths.git_dir}")
    if (paths.git_dir / "HEAD").is_file():
        return _validate_resolved_zone1_git_dir(
            paths.git_dir,
            forbidden_roots=forbidden,
            label="paths.git_dir",
        )
    return None


def _resolve_zone1_common_git_dir(paths: LabPaths) -> Path | None:
    meta_path = paths.git_meta_path
    if os.path.islink(meta_path):
        raise SymlinkViolationError(f"Symlink disallowed in {meta_path}")
    if meta_path.exists():
        try:
            raw_data = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise WorkspaceError(f"Corrupt Zone 1 git metadata {meta_path}: {exc}") from exc
        if isinstance(raw_data, dict):
            raw_common = raw_data.get("common_git_dir") or raw_data.get("git_dir")
            if isinstance(raw_common, str) and raw_common.strip():
                return _validate_resolved_zone1_git_dir(
                    Path(raw_common.strip()),
                    forbidden_roots=(paths.worktree_dir,),
                    label="base common_git_dir",
                )
    return resolve_zone1_git_dir(paths, branch_id=None)


def _hash_regular_file_sha256_nofollow(path: Path) -> str:
    if os.path.islink(path):
        raise SymlinkViolationError(f"Symlink disallowed: {path}")
    parent_fd = open_dir_nofollow(path.parent, create=False)
    try:
        try:
            fd = os.open(path.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent_fd)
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
            hasher = hashlib.sha256()
            while chunk := os.read(fd, 65536):
                hasher.update(chunk)
            return hasher.hexdigest()
        finally:
            os.close(fd)
    finally:
        os.close(parent_fd)


def _copy_regular_file_nofollow(src: Path, dst: Path) -> str:
    """Copy a regular file with `dir_fd` `O_NOFOLLOW`, returning SHA-256."""
    atomic_replace_file_nofollow(src, dst)
    return _hash_regular_file_sha256_nofollow(dst)


def _copy_tree_no_symlinks(
    src_root: Path,
    dst_root: Path,
    *,
    exclude_dirs: frozenset[str] = frozenset(),
) -> None:
    """Copy `src_root` to `dst_root` via `dir_fd`-anchored `O_DIRECTORY | O_NOFOLLOW`."""
    copy_tree_nofollow(src_root, dst_root, exclude_dirs=exclude_dirs)
    assert_no_symlinks(dst_root, exclude_dirs=frozenset())


def _safe_remove_tree(path: Path) -> None:
    """Remove a directory or symlink without following symlinked directories."""
    if os.path.islink(path) or path.is_file():
        path.unlink(missing_ok=True)
        return
    if path.exists():
        shutil.rmtree(path)


class WorkspaceManager:
    """Zone 1 controller for greenfield/worktree workspaces, snapshots, and git decisions."""

    def __init__(
        self,
        paths: LabPaths,
        lab_id: str | None = None,
        *,
        db: LabDB | None = None,
        best_eval_id: int | None = None,
        worktree_dir: Path | None = None,
        branch_id: str | None = None,
        git_lock: threading.RLock | None = None,
    ) -> None:
        self.paths = paths
        self.lab_id = lab_id or paths.lab_home.name
        self._db = db
        self._best_eval_id: int | None = best_eval_id
        self._worktree_dir: Path = (
            worktree_dir.expanduser().resolve()
            if worktree_dir is not None
            else self.paths.worktree_dir
        )
        self._branch_id: str | None = (
            validate_branch_id(branch_id) if branch_id is not None else None
        )
        self._git_lock: threading.RLock = git_lock if git_lock is not None else threading.RLock()

    @property
    def worktree_dir(self) -> Path:
        """Return the active git worktree directory bound to this workspace manager."""
        return self._worktree_dir

    @property
    def branch_id(self) -> str | None:
        """Return the branch ID for a branch-scoped view, or `None` for the base workspace."""
        return self._branch_id

    def _resolve_zone1_git_dir(self, *, work_tree: Path | None = None) -> Path | None:
        effective_wt = (
            work_tree.expanduser().resolve() if work_tree is not None else self._worktree_dir
        )
        return resolve_zone1_git_dir(
            self.paths,
            branch_id=self._branch_id,
            work_tree=effective_wt,
        )

    def _require_zone1_git_dir(self, *, work_tree: Path | None = None) -> Path:
        effective_wt = (
            work_tree.expanduser().resolve() if work_tree is not None else self._worktree_dir
        )
        gd = self._resolve_zone1_git_dir(work_tree=effective_wt)
        if gd is None:
            raise WorkspaceError(f"Git repository not initialized for worktree {effective_wt}")
        return gd

    def has_git_repo(self) -> bool:
        """Return True when a valid Zone 1 git directory is configured for this workspace."""
        return self._resolve_zone1_git_dir() is not None

    def init_greenfield(self, template_files: Mapping[str, str]) -> str:
        """Initialize a fresh git repository in `worktree_dir` with `template_files`."""
        if self._branch_id is not None:
            raise WorkspaceError("init_greenfield cannot be called on a branch-scoped workspace")
        wt = self._worktree_dir
        if os.path.islink(wt):
            raise SymlinkViolationError(f"worktree_dir cannot be a symlink: {wt}")
        if os.path.islink(self.paths.git_dir):
            raise SymlinkViolationError(f"git_dir cannot be a symlink: {self.paths.git_dir}")
        if os.path.islink(self.paths.git_meta_path):
            raise SymlinkViolationError(
                f"git_meta_path cannot be a symlink: {self.paths.git_meta_path}"
            )
        with self._git_lock:
            if (
                self.has_git_repo()
                or os.path.lexists(wt / ".git")
                or (self.paths.git_dir / "HEAD").exists()
            ):
                raise WorkspaceError(f"Git repository already initialized at {wt}")

            wt.mkdir(parents=True, exist_ok=True)
            for rel_str, content in template_files.items():
                dest = assert_contained_within(Path(rel_str), wt)
                if dest == wt:
                    raise WorkspaceError(f"Invalid template file path: {rel_str!r}")
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_text(content, encoding="utf-8")

            _run_git_raw(
                None,
                "init",
                f"--separate-git-dir={self.paths.git_dir}",
                "-b",
                "main",
                str(wt),
            )
            os.chmod(self.paths.git_dir, 0o700)
            resolved_gd = _validate_resolved_zone1_git_dir(
                self.paths.git_dir,
                forbidden_roots=(wt, self.paths.worktree_dir),
                label="greenfield git_dir",
            )
            atomic_write_text(
                self.paths.git_meta_path,
                json.dumps(
                    {
                        "mode": "greenfield",
                        "git_dir": str(resolved_gd),
                        "common_git_dir": str(resolved_gd),
                    },
                    indent=2,
                    sort_keys=True,
                )
                + "\n",
                mode=0o600,
            )
            self._write_git_exclude(wt, git_dir=resolved_gd)
            self._stage_allowed_paths(wt, git_dir=resolved_gd)
            run_git_hardened(
                resolved_gd,
                wt,
                "commit",
                "--allow-empty",
                "-m",
                "weave: initialize greenfield workspace",
            )
            return self.head_commit()

    def init_attach(self, source_repo: Path, branch_name: str, base_ref: str = "HEAD") -> str:
        """Create an isolated `git worktree` from `source_repo` without mutating it."""
        if self._branch_id is not None:
            raise WorkspaceError("init_attach cannot be called on a branch-scoped workspace")
        cleaned_branch = branch_name.strip()
        if not cleaned_branch or cleaned_branch.startswith("-") or "\x00" in cleaned_branch:
            raise WorkspaceError(f"Invalid branch_name: {branch_name!r}")
        cleaned_ref = base_ref.strip()
        if not cleaned_ref or cleaned_ref.startswith("-") or "\x00" in cleaned_ref:
            raise WorkspaceError(f"Invalid base_ref: {base_ref!r}")

        resolved_source = source_repo.expanduser().resolve()
        if not resolved_source.is_dir():
            raise WorkspaceError(f"source_repo directory not found: {resolved_source}")
        _run_git_raw(resolved_source, "rev-parse", "--verify", f"{cleaned_ref}^{{commit}}")

        wt = self._worktree_dir
        if os.path.islink(wt):
            raise SymlinkViolationError(f"worktree_dir cannot be a symlink: {wt}")
        if os.path.islink(self.paths.git_meta_path):
            raise SymlinkViolationError(
                f"git_meta_path cannot be a symlink: {self.paths.git_meta_path}"
            )
        with self._git_lock:
            if wt.exists():
                if any(wt.iterdir()):
                    raise WorkspaceError(f"worktree_dir already exists and is non-empty: {wt}")
                wt.rmdir()
            wt.parent.mkdir(parents=True, exist_ok=True)

            _run_git_raw(
                resolved_source,
                "worktree",
                "add",
                "-b",
                cleaned_branch,
                str(wt),
                cleaned_ref,
            )

            common_raw = _run_git_raw(
                resolved_source, "rev-parse", "--git-common-dir"
            ).stdout.strip()
            common_cand = Path(common_raw)
            if not common_cand.is_absolute():
                common_cand = resolved_source / common_cand
            resolved_common = _validate_resolved_zone1_git_dir(
                common_cand,
                forbidden_roots=(wt, self.paths.worktree_dir),
                label="attach common_git_dir",
            )

            resolved_gd = self._resolve_worktree_git_dir_on_create(
                work_tree=wt,
                base_git_dir=resolved_common,
                common_git_dir=resolved_common,
                forbidden_roots=(wt, self.paths.worktree_dir),
                label="attach git_dir",
            )
            atomic_write_text(
                self.paths.git_meta_path,
                json.dumps(
                    {
                        "mode": "attach",
                        "git_dir": str(resolved_gd),
                        "common_git_dir": str(resolved_common),
                    },
                    indent=2,
                    sort_keys=True,
                )
                + "\n",
                mode=0o600,
            )
            return self.head_commit()

    @staticmethod
    def _resolve_worktree_git_dir_on_create(
        *,
        work_tree: Path,
        base_git_dir: Path,
        common_git_dir: Path,
        forbidden_roots: Sequence[Path],
        label: str,
    ) -> Path:
        """Resolve newly created worktree's Zone 1 `git_dir` before any Zone 2 execution."""
        resolved_wt = work_tree.expanduser().resolve()
        expected_gitfile = resolved_wt / ".git"

        # 1. Preferred: match `<common_git_dir>/worktrees/<name>/gitdir` purely inside Zone 1.
        worktrees_admin = common_git_dir / "worktrees"
        if worktrees_admin.is_dir() and not os.path.islink(worktrees_admin):
            for cand_dir in sorted(worktrees_admin.iterdir()):
                if os.path.islink(cand_dir) or not cand_dir.is_dir():
                    continue
                gitdir_pointer = cand_dir / "gitdir"
                if os.path.islink(gitdir_pointer) or not gitdir_pointer.is_file():
                    continue
                target_raw = gitdir_pointer.read_text(encoding="utf-8").strip()
                if not target_raw:
                    continue
                target_path = Path(target_raw)
                if (
                    target_path == expected_gitfile
                    or target_path.parent.resolve(strict=False) == resolved_wt
                ):
                    return _validate_resolved_zone1_git_dir(
                        cand_dir,
                        forbidden_roots=forbidden_roots,
                        label=label,
                    )

        # 2. Check `worktree list --porcelain` if a `gitdir` attribute is present.
        list_proc = _run_git_raw(
            None, f"--git-dir={base_git_dir}", "worktree", "list", "--porcelain"
        )
        in_stanza = False
        for line in list_proc.stdout.splitlines():
            if not line.strip():
                in_stanza = False
                continue
            if line.startswith("worktree "):
                stanza_wt = Path(line[len("worktree ") :].strip()).resolve(strict=False)
                in_stanza = stanza_wt == resolved_wt
            elif in_stanza and line.startswith("gitdir "):
                gd_raw = line[len("gitdir ") :].strip()
                return _validate_resolved_zone1_git_dir(
                    Path(gd_raw),
                    forbidden_roots=forbidden_roots,
                    label=label,
                )

        # 3. Fallback: one-shot rev-parse before Zone 2 starts.
        raw_gd = _run_git_raw(resolved_wt, "rev-parse", "--git-dir").stdout.strip()
        gd_cand = Path(raw_gd)
        if not gd_cand.is_absolute():
            gd_cand = resolved_wt / gd_cand
        return _validate_resolved_zone1_git_dir(
            gd_cand,
            forbidden_roots=forbidden_roots,
            label=label,
        )

    def _validated_branch_worktree_path(self, safe_branch: str) -> Path:
        raw_branches_dir = self.paths.branches_dir
        raw_branch_dir = raw_branches_dir / safe_branch
        raw_branch_wt = raw_branch_dir / "worktree"
        for candidate in (raw_branches_dir, raw_branch_dir, raw_branch_wt):
            if os.path.islink(candidate):
                raise SymlinkViolationError(f"Symlink disallowed in branch path: {candidate}")
        branch_wt = self.paths.branch_worktree_dir(safe_branch)
        for candidate in (branch_wt.parent, branch_wt):
            if os.path.islink(candidate):
                raise SymlinkViolationError(f"Symlink disallowed in branch path: {candidate}")
        return branch_wt

    def create_branch_worktree(
        self,
        branch_id: str,
        *,
        base_ref: str = "HEAD",
        exist_ok: bool = False,
    ) -> tuple[Path, str]:
        """Create an isolated git worktree on branch `weave/<branch_id>` from `base_ref`."""
        safe_branch = validate_branch_id(branch_id)
        cleaned_ref = base_ref.strip()
        if not cleaned_ref or cleaned_ref.startswith("-") or "\x00" in cleaned_ref:
            raise WorkspaceError(f"Invalid base_ref: {base_ref!r}")

        branch_wt = self._validated_branch_worktree_path(safe_branch)
        base_wt = self.paths.worktree_dir
        if os.path.islink(base_wt):
            raise SymlinkViolationError(f"Base worktree_dir cannot be a symlink: {base_wt}")
        if os.path.islink(base_wt / ".git"):
            raise SymlinkViolationError(f"Base .git cannot be a symlink: {base_wt / '.git'}")
        base_ignore = base_wt / WEAVEIGNORE_FILENAME
        if os.path.islink(base_ignore):
            raise SymlinkViolationError(
                f"Symlink disallowed in {WEAVEIGNORE_FILENAME}: {base_ignore}"
            )

        expected_git_branch = f"weave/{safe_branch}"
        with self._git_lock:
            # Re-verify symlink safety under lock against concurrent path swaps.
            branch_wt = self._validated_branch_worktree_path(safe_branch)
            if os.path.islink(branch_wt / ".git"):
                raise SymlinkViolationError(
                    f"Symlink disallowed in branch .git: {branch_wt / '.git'}"
                )
            base_git_dir = resolve_zone1_git_dir(self.paths, branch_id=None, work_tree=base_wt)
            if base_git_dir is None:
                raise WorkspaceError(f"Base git repository not initialized at {base_wt}")
            base_common_dir = _resolve_zone1_common_git_dir(self.paths) or base_git_dir

            base_commit_sha = run_git_hardened(
                base_git_dir,
                base_wt,
                "rev-parse",
                "--verify",
                f"{cleaned_ref}^{{commit}}",
            ).stdout.strip()

            existing_branch_gd = resolve_zone1_git_dir(
                self.paths, branch_id=safe_branch, work_tree=branch_wt
            )
            if existing_branch_gd is not None:
                if not exist_ok:
                    raise WorkspaceError(
                        f"Branch worktree already exists for {safe_branch!r}: {branch_wt}"
                    )
                cur_branch_proc = run_git_hardened(
                    existing_branch_gd,
                    branch_wt,
                    "rev-parse",
                    "--abbrev-ref",
                    "HEAD",
                    check=False,
                )
                if (
                    cur_branch_proc.returncode != 0
                    or cur_branch_proc.stdout.strip() != expected_git_branch
                ):
                    raise WorkspaceError(
                        f"Existing worktree at {branch_wt} is not a valid git worktree on "
                        f"branch {expected_git_branch}"
                    )
                memory_dir = branch_wt / "memory"
                if os.path.islink(memory_dir):
                    raise SymlinkViolationError(f"Symlink disallowed in memory dir: {memory_dir}")
                memory_dir.mkdir(parents=True, exist_ok=True)
                head_sha = run_git_hardened(
                    existing_branch_gd, branch_wt, "rev-parse", "HEAD"
                ).stdout.strip()
                return branch_wt, head_sha

            if (branch_wt / ".git").exists():
                raise WorkspaceError(
                    f"Branch worktree path exists without Zone 1 gitdir metadata: {branch_wt}"
                )

            if branch_wt.exists():
                if branch_wt.is_dir() and not any(branch_wt.iterdir()):
                    branch_wt.rmdir()
                else:
                    raise WorkspaceError(
                        f"Branch worktree path exists and is not a valid git worktree: {branch_wt}"
                    )

            branch_wt.parent.mkdir(parents=True, exist_ok=True)
            run_git_hardened(
                base_git_dir,
                base_wt,
                "worktree",
                "add",
                "-b",
                expected_git_branch,
                str(branch_wt),
                base_commit_sha,
            )

            resolved_branch_gd = self._resolve_worktree_git_dir_on_create(
                work_tree=branch_wt,
                base_git_dir=base_git_dir,
                common_git_dir=base_common_dir,
                forbidden_roots=(branch_wt, base_wt),
                label=f"branch {safe_branch!r} git_dir",
            )
            atomic_write_text(
                self.paths.branch_dir(safe_branch) / "gitdir.txt",
                str(resolved_branch_gd) + "\n",
                mode=0o600,
            )

            branch_ignore = branch_wt / WEAVEIGNORE_FILENAME
            if base_ignore.is_file() and not os.path.lexists(branch_ignore):
                tracked = (
                    run_git_hardened(
                        base_git_dir,
                        base_wt,
                        "ls-files",
                        "--error-unmatch",
                        "--",
                        WEAVEIGNORE_FILENAME,
                        check=False,
                    ).returncode
                    == 0
                )
                if not tracked:
                    _copy_regular_file_nofollow(base_ignore, branch_ignore)

            self._write_git_exclude(
                branch_wt,
                git_dir=resolved_branch_gd,
                common_git_dir=base_common_dir,
            )
            memory_dir = branch_wt / "memory"
            if os.path.islink(memory_dir):
                raise SymlinkViolationError(f"Symlink disallowed in memory dir: {memory_dir}")
            memory_dir.mkdir(parents=True, exist_ok=True)
            return branch_wt, base_commit_sha

    def remove_branch_worktree(
        self,
        branch_id: str,
        *,
        delete_git_branch: bool = False,
    ) -> None:
        """Remove a branch git worktree and optionally delete its `weave/<branch_id>` ref."""
        safe_branch = validate_branch_id(branch_id)
        branch_wt = self._validated_branch_worktree_path(safe_branch)
        base_wt = self.paths.worktree_dir
        if os.path.islink(base_wt):
            raise SymlinkViolationError(f"Base worktree_dir cannot be a symlink: {base_wt}")
        if os.path.islink(base_wt / ".git"):
            raise SymlinkViolationError(f"Base .git cannot be a symlink: {base_wt / '.git'}")

        with self._git_lock:
            branch_wt = self._validated_branch_worktree_path(safe_branch)
            base_git_dir = resolve_zone1_git_dir(self.paths, branch_id=None, work_tree=base_wt)
            if base_git_dir is None:
                raise WorkspaceError(f"Base git repository not initialized at {base_wt}")

            gitdir_txt = self.paths.branch_dir(safe_branch) / "gitdir.txt"
            if os.path.islink(gitdir_txt):
                raise SymlinkViolationError(f"Symlink disallowed in {gitdir_txt}")

            if branch_wt.exists():
                removed = False
                if (branch_wt / ".git").exists() or gitdir_txt.exists():
                    rem_proc = run_git_hardened(
                        base_git_dir,
                        base_wt,
                        "worktree",
                        "remove",
                        "--force",
                        str(branch_wt),
                        check=False,
                    )
                    removed = rem_proc.returncode == 0 and not branch_wt.exists()
                if not removed:
                    run_git_hardened(base_git_dir, base_wt, "worktree", "prune", check=False)
                    _safe_remove_tree(branch_wt)
            else:
                run_git_hardened(base_git_dir, base_wt, "worktree", "prune", check=False)

            gitdir_txt.unlink(missing_ok=True)

            if delete_git_branch:
                git_branch = f"weave/{safe_branch}"
                ref_proc = run_git_hardened(
                    base_git_dir,
                    base_wt,
                    "show-ref",
                    "--verify",
                    "--quiet",
                    f"refs/heads/{git_branch}",
                    check=False,
                )
                if ref_proc.returncode == 0:
                    run_git_hardened(base_git_dir, base_wt, "branch", "-D", git_branch)

    def for_branch(self, branch_id: str) -> WorkspaceManager:
        """Return a branch-scoped `WorkspaceManager` bound to `branch_id`'s worktree."""
        safe_branch = validate_branch_id(branch_id)
        branch_wt = self._validated_branch_worktree_path(safe_branch)
        return WorkspaceManager(
            self.paths,
            self.lab_id,
            db=self._db,
            best_eval_id=self._resolve_current_best_eval_id(branch_id=safe_branch),
            worktree_dir=branch_wt,
            branch_id=safe_branch,
            git_lock=self._git_lock,
        )

    def head_commit(self) -> str:
        """Return the current 40-char `HEAD` commit SHA of the active worktree."""
        with self._git_lock:
            git_dir = self._require_zone1_git_dir()
            return run_git_hardened(git_dir, self._worktree_dir, "rev-parse", "HEAD").stdout.strip()

    def has_uncommitted_tracked_changes(self) -> bool:
        """Return True if the active worktree has uncommitted tracked modifications."""
        with self._git_lock:
            git_dir = self._resolve_zone1_git_dir()
            if git_dir is None:
                return False
            proc = run_git_hardened(
                git_dir,
                self._worktree_dir,
                "status",
                "--porcelain",
                "--untracked-files=no",
            )
            return bool(proc.stdout.strip())

    def status_porcelain(self, *, untracked: bool = True) -> str:
        """Return `git status --porcelain` output via Zone 1 `git_dir`."""
        with self._git_lock:
            git_dir = self._resolve_zone1_git_dir()
            if git_dir is None:
                return ""
            args = ["status", "--porcelain"]
            if not untracked:
                args.append("--untracked-files=no")
            return run_git_hardened(git_dir, self._worktree_dir, *args).stdout

    def current_branch(self) -> str | None:
        """Return current branch name via Zone 1 `git_dir`, or None if uninitialized."""
        with self._git_lock:
            git_dir = self._resolve_zone1_git_dir()
            if git_dir is None:
                return None
            return (
                run_git_hardened(
                    git_dir, self._worktree_dir, "rev-parse", "--abbrev-ref", "HEAD"
                ).stdout.strip()
                or None
            )

    def checkout_new_branch(self, branch_name: str, base_ref: str = "HEAD") -> None:
        """Create and checkout `branch_name` at `base_ref` using Zone 1 `git_dir`."""
        cleaned = branch_name.strip()
        if not cleaned or cleaned.startswith("-") or "\x00" in cleaned:
            raise WorkspaceError(f"Invalid branch_name: {branch_name!r}")
        cleaned_ref = base_ref.strip()
        if not cleaned_ref or cleaned_ref.startswith("-") or "\x00" in cleaned_ref:
            raise WorkspaceError(f"Invalid base_ref: {base_ref!r}")
        with self._git_lock:
            git_dir = self._require_zone1_git_dir()
            run_git_hardened(
                git_dir, self._worktree_dir, "checkout", "-b", cleaned, cleaned_ref
            )

    def restore_branch_and_delete(
        self,
        *,
        base_branch: str | None,
        base_head: str,
        temp_branch: str | None,
    ) -> None:
        """Reset worktree, restore `base_branch` at `base_head`, and delete `temp_branch`."""
        wt = self._worktree_dir
        with self._git_lock:
            git_dir = self._require_zone1_git_dir()
            run_git_hardened(git_dir, wt, "reset", "--hard", "HEAD")
            self._clean_non_preserved_untracked(wt, git_dir=git_dir)
            if base_branch and base_branch != "HEAD":
                run_git_hardened(git_dir, wt, "checkout", "-f", base_branch)
                run_git_hardened(git_dir, wt, "reset", "--hard", base_head)
            else:
                run_git_hardened(git_dir, wt, "checkout", "--detach", base_head)
            if temp_branch:
                run_git_hardened(
                    git_dir, wt, "branch", "-D", temp_branch, check=False
                )

    def resolve_stage_excludes(self, *, extra_sync_dirs: Sequence[Path] = ()) -> frozenset[str]:
        """Resolve worktree exclude patterns including defaults, `.weaveignore`, and mirrors."""
        sync_dirs: list[Path] = list(extra_sync_dirs)
        db = self._resolve_db()
        own_db = db is not None and db is not self._db
        try:
            if db is not None:
                for mirror in db.list_checkpoint_mirrors():
                    if (
                        self._branch_id is not None
                        and mirror.branch_id is not None
                        and mirror.branch_id != self._branch_id
                    ):
                        continue
                    if mirror.local_path:
                        sync_dirs.append(Path(mirror.local_path))
        finally:
            if own_db and db is not None:
                db.close()
        return resolve_workspace_stage_excludes(
            self._worktree_dir,
            extra_sync_dirs=sync_dirs,
        )

    def snapshot_code(
        self,
        dest_dir: Path,
        *,
        extra_excludes: Sequence[Path] = (),
    ) -> str:
        """Copy source files into `dest_dir` excluding runtime/memory/ignored paths."""
        wt = self._worktree_dir
        resolved_wt = wt.expanduser().resolve()
        if os.path.islink(dest_dir):
            raise SymlinkViolationError(f"Symlink disallowed at snapshot destination: {dest_dir}")
        resolved_dest = dest_dir.expanduser().resolve()
        if resolved_dest == resolved_wt or resolved_dest.is_relative_to(resolved_wt):
            raise PathContainmentError(
                f"snapshot destination {resolved_dest} cannot reside inside worktree {resolved_wt}"
            )

        if dest_dir.exists():
            if not dest_dir.is_dir():
                raise NotADirectoryError(f"snapshot destination is not a directory: {dest_dir}")
            if any(dest_dir.iterdir()):
                raise WorkspaceError(f"snapshot destination must be empty: {dest_dir}")

        excludes = self.resolve_stage_excludes(extra_sync_dirs=extra_excludes)
        _copy_tree_no_symlinks(wt, dest_dir, exclude_dirs=excludes)
        assert_no_symlinks(dest_dir, exclude_dirs=frozenset())
        return hash_directory_tree(dest_dir, exclude_dirs=frozenset())

    def archive_eval_artifacts(
        self,
        eval_id: int,
        code_snapshot: Path,
        checkpoint_src: Path | None,
        worktree: Path | None = None,
    ) -> EvalArchiveManifest:
        """Archive `code_snapshot`, optional `checkpoint_src`, and lockfiles for `eval_id`."""
        if eval_id < 1:
            raise ValueError(f"eval_id must be >= 1, got {eval_id}")

        effective_wt = worktree if worktree is not None else self._worktree_dir
        if os.path.islink(code_snapshot):
            raise SymlinkViolationError(f"code_snapshot path cannot be a symlink: {code_snapshot}")
        if os.path.islink(effective_wt):
            raise SymlinkViolationError(f"worktree path cannot be a symlink: {effective_wt}")
        if os.path.islink(effective_wt / ".git"):
            raise SymlinkViolationError(f"worktree .git cannot be a symlink: {effective_wt}")
        if os.path.islink(self.paths.archive_dir):
            raise SymlinkViolationError(
                f"archive_dir path cannot be a symlink: {self.paths.archive_dir}"
            )

        eval_dir = self.paths.archive_dir / f"eval_{eval_id:04d}"
        if os.path.islink(eval_dir):
            raise SymlinkViolationError(f"eval archive dir cannot be a symlink: {eval_dir}")
        eval_dir.mkdir(parents=True, exist_ok=True)

        archived_code = eval_dir / "code_snapshot"
        if code_snapshot.expanduser().resolve() != archived_code.expanduser().resolve():
            _safe_remove_tree(archived_code)
            _copy_tree_no_symlinks(code_snapshot, archived_code, exclude_dirs=frozenset())
        else:
            assert_no_symlinks(archived_code, exclude_dirs=frozenset())
        code_sha = hash_directory_tree(archived_code, exclude_dirs=frozenset())

        archived_ckpt: Path | None = None
        ckpt_sha: str | None = None
        ckpt_file_name: str | None = None
        if checkpoint_src is not None:
            if os.path.islink(checkpoint_src):
                raise SymlinkViolationError(
                    f"Checkpoint path cannot be a symlink: {checkpoint_src}"
                )
            if not checkpoint_src.exists():
                raise FileNotFoundError(f"Checkpoint source not found: {checkpoint_src}")

            archived_ckpt = eval_dir / "checkpoint"
            _safe_remove_tree(archived_ckpt)
            if checkpoint_src.is_dir():
                _copy_tree_no_symlinks(checkpoint_src, archived_ckpt, exclude_dirs=frozenset())
            else:
                ckpt_file_name = checkpoint_src.name
                archived_ckpt.mkdir(parents=True, exist_ok=True)
                _copy_regular_file_nofollow(checkpoint_src, archived_ckpt / checkpoint_src.name)
            assert_no_symlinks(archived_ckpt, exclude_dirs=frozenset())
            ckpt_sha = hash_directory_tree(archived_ckpt, exclude_dirs=frozenset())

        env_dir = eval_dir / "env"
        _safe_remove_tree(env_dir)
        env_dir.mkdir(parents=True, exist_ok=True)
        env_files: dict[str, str] = {}
        for filename in ENV_LOCKFILE_NAMES:
            candidate = effective_wt / filename
            if os.path.islink(candidate):
                raise SymlinkViolationError(f"Symlink disallowed in lockfile: {candidate}")
            if candidate.exists():
                env_files[filename] = _copy_regular_file_nofollow(candidate, env_dir / filename)
        env_sha = hash_directory_tree(env_dir, exclude_dirs=frozenset()) if env_files else None

        if os.path.islink(effective_wt / ".git"):
            raise SymlinkViolationError(f"worktree .git cannot be a symlink: {effective_wt}")
        git_dir = self._resolve_zone1_git_dir(work_tree=effective_wt)
        if git_dir is not None:
            with self._git_lock:
                git_commit: str | None = run_git_hardened(
                    git_dir, effective_wt, "rev-parse", "HEAD"
                ).stdout.strip()
        else:
            git_commit = None

        manifest = EvalArchiveManifest(
            eval_id=eval_id,
            archive_dir=eval_dir,
            code_snapshot_dir=archived_code,
            code_tree_sha256=code_sha,
            checkpoint_dir=archived_ckpt,
            checkpoint_sha256=ckpt_sha,
            checkpoint_file_name=ckpt_file_name,
            env_dir=env_dir,
            env_files=env_files,
            env_sha256=env_sha,
            git_commit=git_commit,
        )
        atomic_write_text(
            eval_dir / "manifest.json",
            manifest.model_dump_json(indent=2) + "\n",
            mode=0o444,
        )
        return manifest

    def apply_decision(
        self,
        action: DecisionAction,
        rationale: str,
        *,
        eval_id: int | None = None,
        promote: bool = False,
        primary_metric: str = "fragment_all.pearson_r",
        higher_is_better: bool = True,
        isolation_tier: IsolationTier = IsolationTier.TIER_A_STRICT,
        branch_id: str | None = None,
        round_id: int | None = None,
    ) -> DecisionRecord:
        """Apply `keep`, `pivot`, `discard`, or `stop` against the active worktree."""
        wt = self._worktree_dir
        eff_branch = validate_branch_id(branch_id) if branch_id is not None else self._branch_id

        if action == DecisionAction.KEEP:
            if promote:
                if eval_id is None:
                    raise ValueError("Explicit promote=True requires a linked eval_id")
                if not rationale.strip():
                    raise ValueError("Explicit promote=True requires a non-empty rationale")
                self._assert_eval_promotable(eval_id)

            excludes = self.resolve_stage_excludes()
            with self._git_lock:
                assert_no_symlinks(wt, exclude_dirs=excludes)
                self._commit_worktree_changes(
                    wt, f"weave(keep): {rationale or 'keep'}", exclude_patterns=excludes
                )
                head_sha = self.head_commit()

            if eff_branch is None:
                current_best_id = self._resolve_current_best_eval_id(branch_id=None)
                beats_best = self._eval_beats_best(
                    eval_id=eval_id,
                    current_best_id=current_best_id,
                    primary_metric=primary_metric,
                    higher_is_better=higher_is_better,
                )
                promoted = bool(beats_best or promote)
                new_best_id = eval_id if (promoted and eval_id is not None) else current_best_id
                if promoted and eval_id is not None:
                    self._best_eval_id = eval_id
            else:
                current_branch_best = self._resolve_current_best_eval_id(branch_id=eff_branch)
                current_global_best = self._resolve_current_best_eval_id(branch_id=None)
                beats_branch_best = self._eval_beats_best(
                    eval_id=eval_id,
                    current_best_id=current_branch_best,
                    primary_metric=primary_metric,
                    higher_is_better=higher_is_better,
                )
                beats_global_best = self._eval_beats_best(
                    eval_id=eval_id,
                    current_best_id=current_global_best,
                    primary_metric=primary_metric,
                    higher_is_better=higher_is_better,
                )
                promoted = bool(beats_branch_best or promote)
                if eval_id is not None and (
                    beats_global_best or (current_global_best is None and promoted)
                ):
                    new_best_id = eval_id
                else:
                    new_best_id = current_global_best
                if promoted and eval_id is not None and eff_branch == self._branch_id:
                    self._best_eval_id = eval_id
                self._update_branch_record(
                    eff_branch,
                    head_commit=head_sha,
                    best_eval_id=eval_id if (promoted and eval_id is not None) else None,
                )

            return DecisionRecord(
                lab_id=self.lab_id,
                branch_id=eff_branch,
                round_id=round_id,
                action=action,
                rationale=rationale,
                eval_id=eval_id,
                promoted=promoted,
                best_eval_id=new_best_id,
                git_commit=head_sha,
                rollback_commit=None,
                isolation_tier=isolation_tier,
            )

        if action == DecisionAction.PIVOT:
            excludes = self.resolve_stage_excludes()
            with self._git_lock:
                assert_no_symlinks(wt, exclude_dirs=excludes)
                self._commit_worktree_changes(
                    wt, f"weave(pivot): {rationale or 'pivot'}", exclude_patterns=excludes
                )
                head_sha = self.head_commit()
            current_global_best = self._resolve_current_best_eval_id(branch_id=None)
            if eff_branch is not None:
                self._update_branch_record(eff_branch, head_commit=head_sha)
            return DecisionRecord(
                lab_id=self.lab_id,
                branch_id=eff_branch,
                round_id=round_id,
                action=action,
                rationale=rationale,
                eval_id=eval_id,
                promoted=False,
                best_eval_id=current_global_best,
                git_commit=head_sha,
                rollback_commit=None,
                isolation_tier=isolation_tier,
            )

        if action == DecisionAction.DISCARD:
            with self._git_lock:
                git_dir = self._require_zone1_git_dir()
                rollback_sha = self.head_commit()
                run_git_hardened(git_dir, wt, "reset", "--hard", "HEAD")
                self._clean_non_preserved_untracked(wt, git_dir=git_dir)
            current_global_best = self._resolve_current_best_eval_id(branch_id=None)
            return DecisionRecord(
                lab_id=self.lab_id,
                branch_id=eff_branch,
                round_id=round_id,
                action=action,
                rationale=rationale,
                eval_id=eval_id,
                promoted=False,
                best_eval_id=current_global_best,
                git_commit=rollback_sha,
                rollback_commit=rollback_sha,
                isolation_tier=isolation_tier,
            )

        # DecisionAction.STOP
        head_sha = self.head_commit()
        current_global_best = self._resolve_current_best_eval_id(branch_id=None)
        return DecisionRecord(
            lab_id=self.lab_id,
            branch_id=eff_branch,
            round_id=round_id,
            action=action,
            rationale=rationale,
            eval_id=eval_id,
            promoted=False,
            best_eval_id=current_global_best,
            git_commit=head_sha,
            rollback_commit=None,
            isolation_tier=isolation_tier,
        )

    def rollback_dirty_exit(self) -> str:
        """Reset uncommitted tracked edits to `HEAD` while preserving memory & agent state."""
        wt = self._worktree_dir
        with self._git_lock:
            git_dir = self._require_zone1_git_dir()
            run_git_hardened(git_dir, wt, "reset", "--hard", "HEAD")
            return self.head_commit()

    def _resolve_db(self) -> LabDB | None:
        if self._db is not None:
            return self._db
        if self.paths.db_path.exists():
            return LabDB(self.paths.db_path)
        return None

    def _update_branch_record(
        self,
        branch_id: str,
        *,
        head_commit: str,
        best_eval_id: int | None = None,
    ) -> None:
        db = self._resolve_db()
        if db is None:
            return
        own_db = db is not self._db
        try:
            existing = db.get_branch(branch_id)
            if existing is None:
                return
            if best_eval_id is not None:
                db.update_branch_state(
                    branch_id,
                    existing.state,
                    head_commit=head_commit,
                    best_eval_id=best_eval_id,
                )
            else:
                db.update_branch_state(
                    branch_id,
                    existing.state,
                    head_commit=head_commit,
                )
        finally:
            if own_db:
                db.close()

    def _resolve_current_best_eval_id(self, *, branch_id: str | None = None) -> int | None:
        db = self._resolve_db()
        own_db = db is not None and db is not self._db
        try:
            if db is not None:
                db_best = db.get_best_eval_id(branch_id=branch_id)
                if db_best is not None:
                    if branch_id == self._branch_id:
                        self._best_eval_id = db_best
                    return db_best
            if branch_id == self._branch_id:
                return self._best_eval_id
            return None
        finally:
            if own_db and db is not None:
                db.close()

    def _has_metric_limits_configured(self) -> bool:
        policy_path = self.paths.policy_path
        if os.path.islink(policy_path):
            raise SymlinkViolationError(f"Symlink disallowed in policy_path: {policy_path}")
        if not policy_path.is_file():
            return False
        policy = CampaignPolicy.model_validate_json(policy_path.read_text(encoding="utf-8"))
        return bool(policy.eval_limits.metric_floors or policy.eval_limits.metric_ceilings)

    def _assert_eval_promotable(self, eval_id: int) -> None:
        """Fail closed if an explicitly promoted eval violated host-enforced `eval_limits`."""
        db = self._resolve_db()
        if db is None:
            return
        own_db = db is not self._db
        try:
            candidate = db.get_sanitized_eval(eval_id)
            if candidate is not None and has_limit_violation(candidate.audit_flags):
                violated = ", ".join(
                    f for f in candidate.audit_flags if f.startswith("limit_exceeded:")
                )
                raise ValueError(
                    f"Cannot promote eval #{eval_id}: policy eval_limits violated ({violated})"
                )
            if (
                candidate is not None
                and candidate.feedback_mode == FeedbackMode.LADDER
                and candidate.redacted
            ):
                raise ValueError(
                    f"Cannot explicitly promote redacted LADDER eval #{eval_id}"
                )
            if (
                candidate is not None
                and candidate.feedback_mode == FeedbackMode.THRESHOLDOUT
                and candidate.redacted
                and self._has_metric_limits_configured()
            ):
                raise ValueError(
                    f"Cannot explicitly promote redacted THRESHOLDOUT eval #{eval_id} "
                    "when metric limits are configured"
                )
        finally:
            if own_db:
                db.close()

    def _eval_beats_best(
        self,
        *,
        eval_id: int | None,
        current_best_id: int | None,
        primary_metric: str,
        higher_is_better: bool,
    ) -> bool:
        if eval_id is None:
            return False
        db = self._resolve_db()
        if db is None:
            return False
        own_db = db is not self._db
        try:
            # Always evaluate promotion strictly on the agent-visible sanitized receipt so
            # `decide keep` cannot act as a 1-bit comparison oracle under LADDER/THRESHOLDOUT.
            candidate: EvalReceipt | None = db.get_sanitized_eval(eval_id)
            if candidate is None or candidate.primary_score is None:
                return False
            if has_limit_violation(candidate.audit_flags):
                return False
            if candidate.feedback_mode == FeedbackMode.LADDER and candidate.redacted:
                return False
            if (
                candidate.feedback_mode == FeedbackMode.THRESHOLDOUT
                and candidate.redacted
                and self._has_metric_limits_configured()
            ):
                return False
            if not math.isfinite(candidate.primary_score):
                return False
            if candidate.primary_metric != primary_metric:
                return False
            if current_best_id is None:
                return True
            best = db.get_sanitized_eval(current_best_id)
            if (
                best is None
                or best.primary_score is None
                or not math.isfinite(best.primary_score)
                or has_limit_violation(best.audit_flags)
            ):
                return True
            if best.primary_metric != primary_metric:
                return True
            if higher_is_better:
                return candidate.primary_score > best.primary_score
            return candidate.primary_score < best.primary_score
        finally:
            if own_db:
                db.close()

    @staticmethod
    def _write_git_exclude(
        wt: Path,
        *,
        git_dir: Path,
        common_git_dir: Path | None = None,
    ) -> None:
        del wt
        patterns = [".pixi/", ".venv/", "__pycache__/", "memory/", ".weave_agent/", "*.pyc"]
        if os.path.islink(git_dir):
            raise SymlinkViolationError(f"Symlink disallowed in git_dir: {git_dir}")
        targets: list[Path] = [git_dir.resolve() / "info" / "exclude"]
        if common_git_dir is not None:
            if os.path.islink(common_git_dir):
                raise SymlinkViolationError(
                    f"Symlink disallowed in common_git_dir: {common_git_dir}"
                )
            common_exclude = common_git_dir.resolve() / "info" / "exclude"
            if common_exclude != targets[0]:
                targets.append(common_exclude)

        for exclude_file in targets:
            exclude_file.parent.mkdir(parents=True, exist_ok=True)
            existing = exclude_file.read_text(encoding="utf-8") if exclude_file.exists() else ""
            lines = existing.splitlines()
            for pat in patterns:
                if pat not in lines:
                    lines.append(pat)
            exclude_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

    def _stage_allowed_paths(
        self,
        wt: Path,
        *,
        git_dir: Path | None = None,
        exclude_patterns: frozenset[str] | None = None,
    ) -> bool:
        """Stage tracked modifications and non-excluded untracked files. Returns True if staged."""
        eff_git_dir = (
            git_dir if git_dir is not None else self._require_zone1_git_dir(work_tree=wt)
        )
        eff_excludes = (
            exclude_patterns
            if exclude_patterns is not None
            else resolve_workspace_stage_excludes(wt)
        )
        status_proc = run_git_hardened(eff_git_dir, wt, "status", "--porcelain", "-z", "-uall")
        raw_items = [item for item in status_proc.stdout.split("\0") if item]
        paths_to_stage: list[str] = []
        skip_next = False
        for item in raw_items:
            if skip_next:
                skip_next = False
                continue
            status_code = item[:2]
            rel_str = item[3:]
            if "R" in status_code or "C" in status_code:
                skip_next = True
            rel_path = Path(rel_str)
            if is_excluded_relative_path(rel_path.as_posix(), eff_excludes):
                continue
            paths_to_stage.append(rel_str)

        if not paths_to_stage:
            return False

        run_git_hardened(eff_git_dir, wt, "add", "-A", "--", *paths_to_stage)
        diff_proc = run_git_hardened(eff_git_dir, wt, "diff", "--cached", "--quiet", check=False)
        return diff_proc.returncode == 1

    def _commit_worktree_changes(
        self,
        wt: Path,
        message: str,
        *,
        exclude_patterns: frozenset[str] | None = None,
    ) -> None:
        git_dir = self._require_zone1_git_dir(work_tree=wt)
        if self._stage_allowed_paths(wt, git_dir=git_dir, exclude_patterns=exclude_patterns):
            run_git_hardened(git_dir, wt, "commit", "-m", message)

    def _clean_non_preserved_untracked(
        self,
        wt: Path,
        *,
        git_dir: Path | None = None,
    ) -> None:
        """Delete untracked files while keeping `memory/`, `.weave_agent/`, `.pixi/`, `.venv/`."""
        eff_git_dir = (
            git_dir if git_dir is not None else self._require_zone1_git_dir(work_tree=wt)
        )
        preserved = PRESERVED_UNTRACKED_DIRS | {".git"}
        proc = run_git_hardened(eff_git_dir, wt, "ls-files", "--others", "--exclude-standard", "-z")
        entries = [item for item in proc.stdout.split("\0") if item]
        if not entries:
            return

        wt_fd = open_dir_nofollow(wt, create=False)
        try:
            removed_parent_parts: set[tuple[str, ...]] = set()
            for rel_str in entries:
                if "\x00" in rel_str:
                    raise PathContainmentError(f"Invalid untracked path: {rel_str!r}")
                rel_path = Path(rel_str)
                if rel_path.is_absolute() or ".." in rel_path.parts:
                    raise PathContainmentError(
                        f"Untracked path escapes worktree {wt}: {rel_str!r}"
                    )
                parts = tuple(part for part in rel_path.parts if part != ".")
                if not parts:
                    continue
                rel_posix = "/".join(parts)
                if is_excluded_relative_path(rel_posix, preserved):
                    continue
                parent_parts = parts[:-1]
                leaf = parts[-1]
                if not leaf or leaf in {".", ".."} or "/" in leaf or "\\" in leaf:
                    raise PathContainmentError(f"Invalid untracked path component: {leaf!r}")

                try:
                    parent_fd = open_subpath_dir_nofollow(
                        wt_fd,
                        parent_parts,
                        create=False,
                        root_label=str(wt),
                    )
                except (FileNotFoundError, NotADirectoryError):
                    continue
                try:
                    try:
                        st = os.lstat(leaf, dir_fd=parent_fd)
                    except FileNotFoundError:
                        continue
                    if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
                        with contextlib.suppress(FileNotFoundError):
                            os.unlink(leaf, dir_fd=parent_fd)
                        if parent_parts:
                            removed_parent_parts.add(parent_parts)
                finally:
                    os.close(parent_fd)

            # Prune any newly emptied directories created by untracked files via dir_fd ops.
            for parent_parts in sorted(
                removed_parent_parts,
                key=lambda parts: (len(parts), parts),
                reverse=True,
            ):
                cur_parts = parent_parts
                while cur_parts:
                    rel_posix = "/".join(cur_parts)
                    if is_excluded_relative_path(rel_posix, preserved):
                        break
                    grandparent_parts = cur_parts[:-1]
                    dir_name = cur_parts[-1]
                    try:
                        gp_fd = open_subpath_dir_nofollow(
                            wt_fd,
                            grandparent_parts,
                            create=False,
                            root_label=str(wt),
                        )
                    except (FileNotFoundError, NotADirectoryError):
                        break
                    try:
                        try:
                            st = os.lstat(dir_name, dir_fd=gp_fd)
                        except FileNotFoundError:
                            break
                        if stat.S_ISLNK(st.st_mode):
                            raise SymlinkViolationError(
                                f"Symlink disallowed in directory path: {wt}/{rel_posix}"
                            )
                        if not stat.S_ISDIR(st.st_mode):
                            break
                        try:
                            os.rmdir(dir_name, dir_fd=gp_fd)
                        except OSError as exc:
                            if exc.errno in {errno.ENOTEMPTY, errno.EEXIST, errno.ENOENT}:
                                break
                            if exc.errno == errno.ENOTDIR:
                                try:
                                    raced = os.lstat(dir_name, dir_fd=gp_fd)
                                except FileNotFoundError:
                                    break
                                if stat.S_ISLNK(raced.st_mode):
                                    raise SymlinkViolationError(
                                        f"Symlink disallowed in directory path: {wt}/{rel_posix}"
                                    ) from exc
                                break
                            raise
                    finally:
                        os.close(gp_fd)
                    cur_parts = grandparent_parts
        finally:
            os.close(wt_fd)


__all__ = [
    "ENV_LOCKFILE_NAMES",
    "EXCLUDED_WORKSPACE_DIRS",
    "PRESERVED_UNTRACKED_DIRS",
    "EvalArchiveManifest",
    "WorkspaceError",
    "WorkspaceManager",
    "resolve_zone1_git_dir",
    "run_git_hardened",
]
