"""Stage 2 Teacher -> Student distillation target materialization inside Zone 3."""

from __future__ import annotations

import contextlib
import hashlib
import inspect
import json
import math
import os
import re
import shutil
import stat
import sys
import tempfile
import uuid
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
import yaml
from pydantic import BaseModel, ConfigDict, Field

from weave.lab.db import LabDB
from weave.lab.ensemble import (
    EnsembleSpec,
    _atomic_write_parquet,
    _decode_str_list,
    _load_profile_pred_array,
    _normalize_weights,
    _read_tabular_nofollow,
    build_diversity_ensemble,
    load_ensemble_spec,
)
from weave.lab.grader import (
    _resolve_validated_lab_paths,
    _validate_safe_lab_id,
    load_verified_archive_manifest,
)
from weave.lab.workspace import EvalArchiveManifest
from weave.paths import (
    LabPaths,
    PathContainmentError,
    SymlinkViolationError,
    assert_contained_within,
    assert_no_symlinks,
    atomic_replace_file_nofollow,
    atomic_write_text,
    copy_tree_nofollow,
    default_weave_home,
    hash_directory_tree,
    open_dir_nofollow,
)
from weave.sandbox import MountSpec, SandboxBackend, SandboxSpec
from weave.tasks.base import PreparedSplitFiles, open_regular_nofollow
from weave.tasks.registry import get_task
from weave.types import CampaignPolicy, TargetKind

_STRIPPED_PROFILE_NPZ_KEYS: frozenset[str] = frozenset(
    {"targets", "mask1", "mask2", "srna_control", "rep1", "rep2"}
)
_STRIPPED_PROFILE_YAML_KEYS: frozenset[str] = frozenset(
    {
        "targets",
        "mask1",
        "mask2",
        "srna_control",
        "rep1",
        "rep2",
        "csrna_track",
        "plus_track",
        "minus_track",
        "plus",
        "minus",
        "tracks",
        "srna_track",
        "rnaseq_track",
        "rep1_track",
        "rep2_track",
        "mask1_track",
        "mask2_track",
        "bigwig",
        "bigwigs",
    }
)
_DEFAULT_SCALAR_LABEL_COLUMNS: frozenset[str] = frozenset({"target", "label", "y"})
_OUTPUT_PREFIX_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_RESERVED_OUTPUT_PREFIXES: frozenset[str] = frozenset(
    {"train", "teacher", "teacher_targets", "example_submission", "dataset_meta"}
)


class DistillError(RuntimeError):
    """Raised when Stage 2 teacher target materialization or verification fails."""


class TeacherDistillManifest(BaseModel):
    """Read-only manifest describing teacher ensemble distillation targets on public train."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    schema_version: int = Field(default=1, ge=1)
    source_lab_id: str = Field(min_length=1)
    source_ensemble_id: str = Field(min_length=1)
    source_spec_sha256: str = Field(min_length=64, max_length=64)
    task_name: str = Field(min_length=1)
    n_teachers: int = Field(ge=1)
    teacher_eval_ids: list[int] = Field(min_length=1)
    teacher_weights: list[float] = Field(min_length=1)
    target_columns: list[str] = Field(min_length=1)
    targets_file: str = Field(min_length=1)
    targets_sha256: str = Field(min_length=64, max_length=64)
    inputs_file: str | None = None
    inputs_sha256: str | None = Field(default=None, min_length=64, max_length=64)
    train_label_mode: Literal["in_sample", "oof_mixed", "oof"] = "in_sample"
    n_rows: int = Field(ge=0)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


def load_teacher_manifest(path: Path) -> TeacherDistillManifest:
    """Load `teacher_manifest.json` strictly via `O_NOFOLLOW`."""
    with open_regular_nofollow(path) as handle:
        raw = handle.read().decode("utf-8")
    return TeacherDistillManifest.model_validate_json(raw)


def _sha256_file_nofollow(path: Path) -> str:
    hasher = hashlib.sha256()
    with open_regular_nofollow(path) as handle:
        while chunk := handle.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


def _atomic_write_npz_readonly(
    output_path: Path,
    payload: Mapping[str, np.ndarray],
    *,
    mode: int = 0o444,
) -> Path:
    if os.path.islink(output_path) or os.path.islink(output_path.parent):
        raise SymlinkViolationError(f"Symlink disallowed at output path: {output_path}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=output_path.parent,
            prefix=f".{output_path.name[:40]}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            savez_payload: dict[str, Any] = dict(payload)
            np.savez(handle, **savez_payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(tmp_path, mode)
        os.replace(tmp_path, output_path)
        tmp_path = None
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
    return output_path


def _validate_output_prefix(output_prefix: str) -> str:
    if not isinstance(output_prefix, str) or not _OUTPUT_PREFIX_RE.fullmatch(output_prefix):
        raise ValueError(
            f"Invalid output_prefix {output_prefix!r}: must match {_OUTPUT_PREFIX_RE.pattern}"
        )
    if output_prefix.lower() in _RESERVED_OUTPUT_PREFIXES:
        raise ValueError(
            f"Reserved output_prefix {output_prefix!r} is disallowed to prevent overwriting "
            "core dataset or Stage 2 train teacher files"
        )
    return output_prefix


def _assert_output_dir_no_symlinks(output_dir: Path) -> None:
    """Reject symlinks and `..` on `output_dir` (existing or not yet created)."""
    raw = str(output_dir)
    if "\x00" in raw:
        raise DistillError(f"Invalid output_dir with NUL byte: {output_dir!r}")
    expanded = Path(os.path.expanduser(raw))
    if ".." in expanded.parts:
        raise DistillError(f"Parent traversal '..' disallowed in output_dir: {output_dir}")
    if os.path.islink(expanded):
        raise SymlinkViolationError(f"Symlink disallowed at output_dir: {output_dir}")
    if os.path.lexists(expanded):
        if not expanded.is_dir():
            raise NotADirectoryError(f"Expected directory at output_dir: {output_dir}")
        assert_no_symlinks(expanded)
        return

    cur = Path(os.path.abspath(str(expanded)))
    chain: list[Path] = [cur]
    while cur != cur.parent:
        cur = cur.parent
        chain.append(cur)

    deepest_existing: Path | None = None
    for ancestor in reversed(chain):
        if os.path.islink(ancestor):
            raise SymlinkViolationError(f"Symlink disallowed in output_dir path: {ancestor}")
        if os.path.lexists(ancestor):
            if not ancestor.is_dir():
                raise NotADirectoryError(f"Expected directory at ancestor: {ancestor}")
            deepest_existing = ancestor
        else:
            break
    if deepest_existing is not None:
        fd = open_dir_nofollow(deepest_existing, create=False)
        os.close(fd)


def _resolve_source_lab_and_ensemble(
    source: Path | str,
    *,
    target_paths: LabPaths | None,
    weave_home: Path | None,
    max_members: int | None,
    eval_ids: Sequence[int] | None,
) -> tuple[LabPaths, EnsembleSpec]:
    """Resolve `source` (EnsembleSpec JSON, lab dir, or lab_id) without modifying source lab."""
    raw_str = str(source).strip()
    if not raw_str:
        raise ValueError("source must be a non-empty path or lab_id")

    cand = Path(raw_str).expanduser()
    if os.path.islink(cand):
        raise SymlinkViolationError(f"Symlink disallowed at distillation source: {cand}")

    explicit_weave_home: Path | None = weave_home
    if explicit_weave_home is None and target_paths is not None:
        candidate_home = target_paths.global_leases_db.parent
        if candidate_home.is_dir():
            explicit_weave_home = candidate_home

    eff_max_members = max_members if max_members is not None else 5

    # Case 1: Path to an EnsembleSpec JSON file
    if cand.is_file():
        spec = load_ensemble_spec(cand)
        resolved_cand = cand.resolve()
        source_paths: LabPaths | None = None
        if (
            resolved_cand.parent.name == "ensembles"
            and (resolved_cand.parent.parent / "policy.json").is_file()
        ):
            source_paths = LabPaths(resolved_cand.parent.parent, weave_home=explicit_weave_home)
        else:
            # Infer source lab root from member archive_dir (<lab_home>/archive/eval_NNNN)
            first_arch = Path(spec.members[0].archive_dir).expanduser()
            if (
                first_arch.parent.name == "archive"
                and (first_arch.parent.parent / "policy.json").is_file()
            ):
                source_paths = LabPaths(
                    first_arch.parent.parent, weave_home=explicit_weave_home
                )
        if source_paths is None:
            source_paths = LabPaths.for_lab(
                spec.lab_id,
                weave_home=explicit_weave_home or default_weave_home(),
            )
        if eval_ids is not None:
            spec = build_diversity_ensemble(
                source_paths,
                max_members=eff_max_members,
                eval_ids=eval_ids,
                persist=False,
            )
        elif max_members is not None and len(spec.members) > max_members:
            raise DistillError(
                f"Explicit ensemble spec {cand} has {len(spec.members)} members, "
                f"which conflicts with --teacher-max-members={max_members}"
            )
        return source_paths, spec

    # Case 2: Path to a source lab directory
    if cand.is_dir():
        source_paths = LabPaths(cand, weave_home=explicit_weave_home)
    else:
        # Case 3: Lab ID string under weave_home/labs/<lab_id>
        if "/" in raw_str or "\\" in raw_str:
            raise FileNotFoundError(f"Distillation source path not found: {cand}")
        source_paths = LabPaths.for_lab(
            raw_str,
            weave_home=explicit_weave_home or default_weave_home(),
        )
        if os.path.islink(source_paths.lab_home):
            raise SymlinkViolationError(
                f"Symlink disallowed at source lab_home: {source_paths.lab_home}"
            )
        if not source_paths.lab_home.is_dir():
            raise FileNotFoundError(
                f"Source lab {raw_str!r} not found at {source_paths.lab_home}"
            )

    latest_json = source_paths.ensembles_dir / "latest.json"
    if eval_ids is None and max_members is None and os.path.islink(latest_json):
        raise SymlinkViolationError(f"Symlink disallowed at source ensemble latest: {latest_json}")
    if eval_ids is None and max_members is None and latest_json.is_file():
        return source_paths, load_ensemble_spec(latest_json)

    # Build diversity ensemble strictly in-memory without writing to the source lab!
    spec = build_diversity_ensemble(
        source_paths,
        max_members=eff_max_members,
        eval_ids=eval_ids,
        persist=False,
    )
    return source_paths, spec


def _load_optional_lab_metadata(
    paths: LabPaths,
    *,
    verify_policy: bool = True,
) -> tuple[CampaignPolicy | None, PreparedSplitFiles | None]:
    """Best-effort read-only load of a lab's `policy.json` and `prepared_splits`."""
    policy: CampaignPolicy | None = None
    if os.path.islink(paths.policy_path):
        raise SymlinkViolationError(f"Symlink disallowed at policy.json: {paths.policy_path}")
    if paths.policy_path.is_file():
        with open_regular_nofollow(paths.policy_path) as handle:
            policy = CampaignPolicy.model_validate_json(handle.read().decode("utf-8"))
        if verify_policy:
            if os.path.islink(paths.policy_sha256_path):
                raise SymlinkViolationError(
                    f"Symlink disallowed at policy.sha256: {paths.policy_sha256_path}"
                )
            if paths.policy_sha256_path.is_file():
                with open_regular_nofollow(paths.policy_sha256_path) as sha_handle:
                    expected_sha = sha_handle.read().decode("utf-8").strip().split()[0]
                actual_sha = policy.canonical_sha256()
                if actual_sha != expected_sha:
                    raise DistillError(
                        f"Policy SHA-256 verification failed for {paths.policy_path}: "
                        f"{actual_sha} != {expected_sha}"
                    )

    prepared: PreparedSplitFiles | None = None
    sealed_json = paths.sealed_dir / "prepared_splits.json"
    if os.path.islink(sealed_json):
        raise SymlinkViolationError(f"Symlink disallowed at prepared_splits.json: {sealed_json}")
    if sealed_json.is_file():
        with open_regular_nofollow(sealed_json) as handle:
            prepared = PreparedSplitFiles.model_validate_json(handle.read().decode("utf-8"))
    elif os.path.islink(paths.db_path):
        raise SymlinkViolationError(f"Symlink disallowed at lab.db: {paths.db_path}")
    elif paths.db_path.is_file():
        db = LabDB(paths.db_path)
        try:
            meta_prepared = db.get_meta("prepared_splits")
        finally:
            db.close()
        if isinstance(meta_prepared, dict):
            prepared = PreparedSplitFiles.model_validate(meta_prepared)

    return policy, prepared


def _resolve_member_source_lab_paths(
    source_paths: LabPaths,
    ensemble: EnsembleSpec,
    member: Any,
) -> tuple[str, LabPaths]:
    """Return `(member_lab_id, member_lab_paths)` supporting cross-island ensembles."""
    raw_m_lab = getattr(member, "source_lab_id", None)
    if raw_m_lab is None:
        return ensemble.lab_id, source_paths
    m_lab_id = _validate_safe_lab_id(raw_m_lab, label="source_lab_id")
    if m_lab_id == ensemble.lab_id:
        return m_lab_id, source_paths
    return m_lab_id, _resolve_validated_lab_paths(
        source_paths, m_lab_id, label="source_lab_id"
    )


def _verify_ensemble_and_load_manifests(
    source_paths: LabPaths,
    ensemble: EnsembleSpec,
) -> list[EvalArchiveManifest]:
    """Verify ensemble `spec_sha256` and every teacher archive manifest upfront."""
    if ensemble.compute_spec_sha256() != ensemble.spec_sha256:
        raise DistillError(
            f"Source ensemble {ensemble.ensemble_id!r} failed spec_sha256 verification"
        )

    manifests: list[EvalArchiveManifest] = []
    for member in ensemble.members:
        m_lab_id, member_paths = _resolve_member_source_lab_paths(
            source_paths, ensemble, member
        )
        manifest = load_verified_archive_manifest(member_paths, member.eval_id)
        member_label = (
            f"{m_lab_id}:{member.eval_id}"
            if m_lab_id != ensemble.lab_id
            else f"eval_id={member.eval_id}"
        )
        if (
            member.code_tree_sha256 is not None
            and manifest.code_tree_sha256 != member.code_tree_sha256
        ):
            raise DistillError(
                f"Teacher {member_label} code_tree_sha256 mismatch: "
                f"archive={manifest.code_tree_sha256} != spec={member.code_tree_sha256}"
            )
        if (
            member.checkpoint_sha256 is not None
            and manifest.checkpoint_sha256 is not None
            and manifest.checkpoint_sha256 != member.checkpoint_sha256
        ):
            raise DistillError(
                f"Teacher {member_label} checkpoint_sha256 mismatch: "
                f"archive={manifest.checkpoint_sha256} != spec={member.checkpoint_sha256}"
            )
        manifests.append(manifest)
    return manifests


def _validate_parallel_workers(parallel_workers: int | None) -> int | None:
    if parallel_workers is None:
        return None
    if (
        isinstance(parallel_workers, bool)
        or not isinstance(parallel_workers, int)
        or parallel_workers < 1
    ):
        raise ValueError(
            f"parallel_workers must be a positive int or None, got {parallel_workers!r}"
        )
    return parallel_workers


def _accepts_keyword_arg(fn: Any, param_name: str) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_KEYWORD:
            return True
        if param.name == param_name and param.kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        ):
            return True
    return False


def _find_archived_oof_train_preds(
    manifest: EvalArchiveManifest,
    pred_ext: str,
) -> Path | None:
    """Locate immutable archived `oof_train_preds<ext>` strictly inside `manifest.archive_dir`."""
    if (
        not isinstance(pred_ext, str)
        or not pred_ext.startswith(".")
        or any(ch in pred_ext for ch in ("/", "\\", "\x00"))
        or ".." in pred_ext
    ):
        raise DistillError(f"Invalid prediction file extension for OOF lookup: {pred_ext!r}")

    archive_dir = manifest.archive_dir
    if os.path.islink(archive_dir):
        raise SymlinkViolationError(
            f"Symlink disallowed at teacher archive_dir: {archive_dir}"
        )
    archive_fd = open_dir_nofollow(archive_dir, create=False)
    os.close(archive_fd)
    archive_root = archive_dir.expanduser().resolve()

    oof_filename = f"oof_train_preds{pred_ext}"
    candidates: list[Path] = []
    if manifest.checkpoint_dir is not None:
        candidates.append(manifest.checkpoint_dir / oof_filename)
    candidates.append(archive_dir / oof_filename)

    # Reject symlinks or escapes on ALL candidate paths before picking the first existing one.
    existing_cand: Path | None = None
    for cand in candidates:
        if os.path.islink(cand):
            raise SymlinkViolationError(
                f"Symlink disallowed at archived OOF train predictions: {cand}"
            )
        cand_abs = Path(os.path.abspath(str(cand.expanduser())))
        if cand_abs.is_relative_to(archive_root):
            cur = archive_root
            for part in cand_abs.relative_to(archive_root).parts:
                cur = cur / part
                if os.path.islink(cur):
                    raise SymlinkViolationError(
                        f"Symlink disallowed in archived OOF train predictions path: {cur}"
                    )
        if not os.path.lexists(cand):
            continue
        if not cand_abs.is_relative_to(archive_root):
            raise DistillError(
                f"Archived OOF train predictions {cand} escapes archive_dir {archive_root}"
            )
        if existing_cand is None:
            existing_cand = cand

    if existing_cand is None:
        return None

    try:
        resolved_cand = assert_contained_within(existing_cand, archive_root)
    except PathContainmentError as exc:
        raise DistillError(
            f"Archived OOF train predictions {existing_cand} escapes archive_dir {archive_root}"
        ) from exc

    try:
        with open_regular_nofollow(resolved_cand):
            pass
    except SymlinkViolationError:
        raise
    except (PathContainmentError, OSError) as exc:
        raise DistillError(
            f"Invalid archived OOF train predictions file {resolved_cand}: {exc}"
        ) from exc
    return resolved_cand


def _validate_archived_oof_train_preds(
    *,
    oof_path: Path,
    eval_id: int,
    target_prepared: PreparedSplitFiles,
    scalar_row_ids: list[str] | None,
    profile_row_id_arr: np.ndarray | None,
    is_windowed: bool,
    expected_profile_shape: tuple[int, ...] | None,
) -> Path:
    """Fail closed if archived OOF train predictions are malformed, non-finite, or misaligned."""
    if target_prepared.target_kind == TargetKind.SCALAR:
        assert scalar_row_ids is not None
        id_col = target_prepared.id_column
        target_cols = list(target_prepared.target_columns)
        if not target_cols:
            raise DistillError("Target prepared split has no target_columns for OOF validation")
        try:
            pdf = _read_tabular_nofollow(oof_path)
        except SymlinkViolationError:
            raise
        except Exception as exc:
            raise DistillError(
                f"Malformed archived OOF train predictions for teacher eval_id={eval_id} "
                f"({oof_path}): {exc}"
            ) from exc

        cols = [str(c) for c in pdf.columns]
        if len(cols) != len(set(cols)):
            raise DistillError(
                f"Archived OOF train predictions for teacher eval_id={eval_id} contain "
                f"duplicate column names: {cols}"
            )
        if id_col not in pdf.columns:
            raise DistillError(
                f"Archived OOF train predictions for teacher eval_id={eval_id} missing "
                f"ID column {id_col!r}"
            )
        missing_cols = [c for c in target_cols if c not in pdf.columns]
        if missing_cols:
            raise DistillError(
                f"Archived OOF train predictions for teacher eval_id={eval_id} missing "
                f"target column(s) {missing_cols}"
            )
        for col in target_cols:
            series = pdf[col]
            if pd.api.types.is_bool_dtype(series) or not pd.api.types.is_numeric_dtype(series):
                raise DistillError(
                    f"Archived OOF train predictions for teacher eval_id={eval_id} column "
                    f"{col!r} must be numeric (got {series.dtype})"
                )
        if pdf[id_col].isna().any():
            raise DistillError(
                f"Archived OOF train predictions for teacher eval_id={eval_id} contain "
                f"null {id_col!r} values"
            )
        p_ids = [str(v).strip() for v in pdf[id_col].tolist()]
        if (
            any(not rid for rid in p_ids)
            or len(p_ids) != len(scalar_row_ids)
            or len(set(p_ids)) != len(p_ids)
            or set(p_ids) != set(scalar_row_ids)
        ):
            raise DistillError(
                f"Archived OOF train predictions for teacher eval_id={eval_id} {id_col!r} "
                "does not match public train split"
            )
        try:
            arr = pdf[target_cols].to_numpy(dtype=np.float64)
        except Exception as exc:
            raise DistillError(
                f"Archived OOF train predictions for teacher eval_id={eval_id} failed "
                f"numeric conversion: {exc}"
            ) from exc
        if arr.shape != (len(scalar_row_ids), len(target_cols)):
            raise DistillError(
                f"Archived OOF train predictions for teacher eval_id={eval_id} shape "
                f"{arr.shape} != expected {(len(scalar_row_ids), len(target_cols))}"
            )
        if not bool(np.all(np.isfinite(arr))):
            raise DistillError(
                f"Archived OOF train predictions for teacher eval_id={eval_id} contain "
                "non-finite values"
            )
        return oof_path

    # TargetKind.PROFILE_1D
    try:
        arr, rid_arr, _ = _load_profile_pred_array(oof_path)
    except SymlinkViolationError:
        raise
    except Exception as exc:
        raise DistillError(
            f"Malformed archived OOF train predictions for teacher eval_id={eval_id} "
            f"({oof_path}): {exc}"
        ) from exc

    if is_windowed:
        if arr.ndim < 2:
            raise DistillError(
                f"Windowed archived OOF train predictions for teacher eval_id={eval_id} "
                f"must have ndim >= 2, got shape {arr.shape}"
            )
        if profile_row_id_arr is not None:
            canon_ids = _decode_str_list(profile_row_id_arr)
            if rid_arr is None:
                raise DistillError(
                    f"Windowed archived OOF train predictions for teacher eval_id={eval_id} "
                    "missing 'row_id'"
                )
            p_ids = _decode_str_list(rid_arr)
            if (
                len(p_ids) != len(canon_ids)
                or len(set(p_ids)) != len(p_ids)
                or set(p_ids) != set(canon_ids)
                or arr.shape[0] != len(canon_ids)
            ):
                raise DistillError(
                    f"Windowed archived OOF train predictions for teacher eval_id={eval_id} "
                    "'row_id' or row count mismatch vs public train split"
                )
        elif target_prepared.n_train > 0 and arr.shape[0] != target_prepared.n_train:
            raise DistillError(
                f"Windowed archived OOF train predictions for teacher eval_id={eval_id} "
                f"row count {arr.shape[0]} != expected {target_prepared.n_train}"
            )
        if expected_profile_shape is not None and arr.shape != expected_profile_shape:
            raise DistillError(
                f"Windowed archived OOF train predictions for teacher eval_id={eval_id} "
                f"shape {arr.shape} != expected {expected_profile_shape}"
            )
    else:
        if arr.ndim < 1:
            raise DistillError(
                f"Native archived OOF train predictions for teacher eval_id={eval_id} "
                f"must have ndim >= 1, got shape {arr.shape}"
            )
        if target_prepared.n_train > 0 and arr.shape[-1] != target_prepared.n_train:
            raise DistillError(
                f"Native archived OOF train predictions for teacher eval_id={eval_id} "
                f"length {arr.shape[-1]} != expected {target_prepared.n_train}"
            )
    return oof_path


def _assert_not_forbidden_input_path(
    candidate: Path,
    *,
    sealed_dirs: Sequence[Path],
    prepared_list: Sequence[PreparedSplitFiles],
    context_label: str = "extra_inputs",
) -> None:
    """Fail closed if `candidate` resides in any sealed dir or matches any val/OOD path."""
    resolved_cand = candidate.expanduser().resolve()
    for sealed_dir in sealed_dirs:
        resolved_sealed = sealed_dir.expanduser().resolve()
        if resolved_cand == resolved_sealed or resolved_cand.is_relative_to(resolved_sealed):
            raise DistillError(
                f"Anti-leakage violation: {context_label} {resolved_cand} resides inside "
                f"sealed_dir {resolved_sealed}"
            )

    for prep in prepared_list:
        forbidden_files: list[tuple[str, Path]] = [
            ("val_inputs_path", prep.val_inputs_path),
            ("val_labels_path", prep.val_labels_path),
        ]
        if prep.val_permutation_path is not None:
            forbidden_files.append(("val_permutation_path", prep.val_permutation_path))
        if prep.rc_val_inputs_path is not None:
            forbidden_files.append(("rc_val_inputs_path", prep.rc_val_inputs_path))
        for suite_name, ood_in in prep.ood_inputs_paths.items():
            forbidden_files.append((f"ood_inputs_paths[{suite_name!r}]", ood_in))
        for suite_name, ood_lbl in prep.ood_labels_paths.items():
            forbidden_files.append((f"ood_labels_paths[{suite_name!r}]", ood_lbl))

        for label, fpath in forbidden_files:
            resolved_forb = fpath.expanduser().resolve()
            if resolved_cand == resolved_forb:
                raise DistillError(
                    f"Anti-leakage violation: {context_label} matches {label} ({resolved_forb})"
                )
            if resolved_cand.exists() and resolved_forb.exists():
                try:
                    if os.path.samefile(resolved_cand, resolved_forb):
                        raise DistillError(
                            f"Anti-leakage violation: {context_label} refers to the same file as "
                            f"{label} ({resolved_forb})"
                        )
                except OSError:
                    pass

        forbidden_dirs: list[tuple[str, Path]] = []
        if prep.val_inputs_mount_dir is not None:
            forbidden_dirs.append(("val_inputs_mount_dir", prep.val_inputs_mount_dir))
        if prep.rc_val_inputs_mount_dir is not None:
            forbidden_dirs.append(("rc_val_inputs_mount_dir", prep.rc_val_inputs_mount_dir))
        for suite_name, mdir in prep.ood_inputs_mount_dirs.items():
            forbidden_dirs.append((f"ood_inputs_mount_dirs[{suite_name!r}]", mdir))
        for label, fdir in forbidden_dirs:
            resolved_fdir = fdir.expanduser().resolve()
            if resolved_cand == resolved_fdir or resolved_cand.is_relative_to(resolved_fdir):
                raise DistillError(
                    f"Anti-leakage violation: {context_label} {resolved_cand} resides inside "
                    f"{label} ({resolved_fdir})"
                )


def _prepare_unlabeled_augmented_inputs(
    *,
    extra_inputs: Path,
    target_kind: TargetKind,
    id_column: str,
    strip_target_columns: Sequence[str],
    protected_feature_columns: Sequence[str],
    sealed_dirs: Sequence[Path],
    prepared_list: Sequence[PreparedSplitFiles],
    in_dir: Path,
) -> tuple[Path, list[str] | None, np.ndarray | None, bool]:
    """Validate and strip ALL target/label columns/keys from `extra_inputs` into `in_dir`."""
    if os.path.islink(extra_inputs):
        raise SymlinkViolationError(f"Symlink disallowed at extra_inputs: {extra_inputs}")
    assert_no_symlinks(extra_inputs)
    if not extra_inputs.is_file():
        raise DistillError(f"Augmented input path must be a regular file: {extra_inputs}")

    _assert_not_forbidden_input_path(
        extra_inputs,
        sealed_dirs=sealed_dirs,
        prepared_list=prepared_list,
        context_label="extra_inputs",
    )

    in_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(in_dir, 0o700)

    if target_kind == TargetKind.SCALAR:
        raw_df = _read_tabular_nofollow(extra_inputs)
        target_col_set = {str(c) for c in strip_target_columns if str(c)}
        protected_features = {str(c) for c in protected_feature_columns if str(c)} - target_col_set
        drop_set = (
            (_DEFAULT_SCALAR_LABEL_COLUMNS | target_col_set)
            - protected_features
            - {id_column}
        ) | target_col_set

        drop_cols = [c for c in raw_df.columns if str(c) in drop_set]
        unlabeled_df = raw_df.drop(columns=drop_cols)
        if not {str(c) for c in unlabeled_df.columns}.isdisjoint(drop_set):
            raise DistillError(
                "Target column leakage detected preparing unlabeled augmented inputs"
            )

        if id_column in unlabeled_df.columns:
            if unlabeled_df[id_column].isna().any():
                raise DistillError(
                    f"Null {id_column!r} values found in augmented input table {extra_inputs}"
                )
            canon_row_ids = [str(v).strip() for v in unlabeled_df[id_column].tolist()]
            if any(not rid for rid in canon_row_ids) or len(set(canon_row_ids)) != len(
                canon_row_ids
            ):
                raise DistillError(
                    f"Duplicate or empty {id_column!r} entries in augmented input {extra_inputs}"
                )
        else:
            if len(unlabeled_df.columns) == 0:
                raise DistillError(
                    f"No feature columns remain in {extra_inputs} after stripping target columns"
                )
            canon_row_ids = [f"aug_{i:06d}" for i in range(len(unlabeled_df))]
            unlabeled_df = unlabeled_df.copy()
            unlabeled_df.insert(0, id_column, canon_row_ids)

        if len(unlabeled_df.columns) == 0:
            raise DistillError(
                f"No columns remain in {extra_inputs} after stripping target columns"
            )

        out_input = in_dir / "aug_inputs_unlabeled.parquet"
        _atomic_write_parquet(unlabeled_df, out_input, mode=0o600)
        return out_input, canon_row_ids, None, False

    # TargetKind.PROFILE_1D: windowed .npz OR native .init.yaml
    suffix = extra_inputs.suffix.lower()
    if suffix == ".npz":
        with open_regular_nofollow(extra_inputs) as handle, np.load(
            handle, allow_pickle=False
        ) as zf:
            stripped: dict[str, np.ndarray] = {
                k: np.asarray(zf[k])
                for k in zf.files
                if k not in _STRIPPED_PROFILE_NPZ_KEYS
            }
        if not stripped:
            raise DistillError(
                f"No input arrays remain in {extra_inputs} after stripping profile target keys"
            )
        if not set(stripped.keys()).isdisjoint(_STRIPPED_PROFILE_NPZ_KEYS):
            raise DistillError("Target array leakage detected in stripped augmented profile .npz")

        row_id_arr = stripped.get("row_id")
        if row_id_arr is not None:
            decoded_ids = _decode_str_list(row_id_arr)
            if any(not rid for rid in decoded_ids) or len(set(decoded_ids)) != len(decoded_ids):
                raise DistillError(
                    f"Duplicate or empty 'row_id' entries in augmented profile {extra_inputs}"
                )
            if "sequences" in stripped and len(decoded_ids) != int(
                np.asarray(stripped["sequences"]).shape[0]
            ):
                raise DistillError(
                    f"Length mismatch between 'row_id' ({len(decoded_ids)}) and "
                    f"'sequences' ({np.asarray(stripped['sequences']).shape[0]}) in {extra_inputs}"
                )
        elif "sequences" in stripped:
            n_seq = int(np.asarray(stripped["sequences"]).shape[0])
            row_id_arr = np.asarray([f"aug_{i:06d}" for i in range(n_seq)])
            stripped["row_id"] = row_id_arr

        out_npz = in_dir / "aug_inputs_unlabeled.npz"
        _atomic_write_npz_readonly(out_npz, stripped, mode=0o600)
        return out_npz, None, row_id_arr, True

    if suffix in {".yaml", ".yml"}:
        with open_regular_nofollow(extra_inputs) as handle:
            doc = yaml.safe_load(handle)
        if not isinstance(doc, Mapping):
            raise DistillError(
                f"Expected YAML mapping in native augmented manifest {extra_inputs}"
            )

        extra_root = extra_inputs.parent.expanduser().resolve()
        stripped_doc = {
            str(k): v for k, v in doc.items() if str(k) not in _STRIPPED_PROFILE_YAML_KEYS
        }

        def _copy_referenced_rel(rel_val: Any) -> str | None:
            if not isinstance(rel_val, str) or not rel_val.strip():
                return None
            src_cand = assert_contained_within(extra_root / rel_val, extra_root)
            assert_no_symlinks(src_cand)
            if not src_cand.is_file():
                raise FileNotFoundError(
                    f"Referenced native augmented input file missing: {src_cand}"
                )
            _assert_not_forbidden_input_path(
                src_cand,
                sealed_dirs=sealed_dirs,
                prepared_list=prepared_list,
                context_label="extra_inputs referenced file",
            )
            rel_posix = src_cand.relative_to(extra_root)
            dst_file = in_dir / rel_posix
            dst_file.parent.mkdir(parents=True, exist_ok=True)
            atomic_replace_file_nofollow(src_cand, dst_file)
            fai_cand = Path(str(src_cand) + ".fai")
            if fai_cand.is_file() and not os.path.islink(fai_cand):
                assert_contained_within(fai_cand, extra_root)
                atomic_replace_file_nofollow(fai_cand, Path(str(dst_file) + ".fai"))
            return rel_posix.as_posix()

        rewritten_fa = _copy_referenced_rel(stripped_doc.get("genome_fasta"))
        if rewritten_fa is not None:
            stripped_doc["genome_fasta"] = rewritten_fa
        rewritten_bed = _copy_referenced_rel(stripped_doc.get("template_bed"))
        if rewritten_bed is not None:
            stripped_doc["template_bed"] = rewritten_bed
        species_list = stripped_doc.get("species")
        if isinstance(species_list, list):
            rewritten_species: list[Any] = []
            for entry in species_list:
                if isinstance(entry, Mapping):
                    entry_copy = {
                        str(k): v
                        for k, v in entry.items()
                        if str(k) not in _STRIPPED_PROFILE_YAML_KEYS
                    }
                    sp_fa = _copy_referenced_rel(entry_copy.get("genome_fasta"))
                    if sp_fa is not None:
                        entry_copy["genome_fasta"] = sp_fa
                    sp_bed = _copy_referenced_rel(entry_copy.get("template_bed"))
                    if sp_bed is not None:
                        entry_copy["template_bed"] = sp_bed
                    rewritten_species.append(entry_copy)
                else:
                    rewritten_species.append(entry)
            stripped_doc["species"] = rewritten_species

        out_yaml = in_dir / "aug_unlabeled.init.yaml"
        atomic_write_text(
            out_yaml,
            yaml.safe_dump(stripped_doc, sort_keys=False),
            mode=0o600,
            anchor_root=in_dir,
        )
        return out_yaml, None, None, False

    raise DistillError(f"Unsupported extra_inputs format for profile distillation: {extra_inputs}")


def _prepare_unlabeled_train_inputs(
    *,
    target_paths: LabPaths,
    target_prepared: PreparedSplitFiles,
    in_dir: Path,
) -> tuple[Path, list[str] | None, np.ndarray | None, bool]:
    """Strip ALL labels strictly from public `train_path` into `in_dir` (never val/test).

    Returns `(container_rel_entrypoint, scalar_canon_row_ids, profile_row_id_arr, is_windowed)`.
    """
    train_path = target_prepared.train_path
    assert_no_symlinks(train_path)
    if not train_path.is_file():
        raise FileNotFoundError(f"Target public train file not found: {train_path}")

    resolved_train = train_path.expanduser().resolve()
    resolved_sealed = target_paths.sealed_dir.expanduser().resolve()
    if resolved_train == resolved_sealed or resolved_train.is_relative_to(resolved_sealed):
        raise DistillError(
            f"Anti-leakage violation: train_path {resolved_train} resides inside sealed_dir"
        )
    for forbidden_label, forbidden_path in (
        ("val_inputs_path", target_prepared.val_inputs_path),
        ("val_labels_path", target_prepared.val_labels_path),
    ):
        if resolved_train == forbidden_path.expanduser().resolve():
            raise DistillError(
                f"Anti-leakage violation: train_path matches {forbidden_label}"
            )

    in_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(in_dir, 0o700)

    if target_prepared.target_kind == TargetKind.SCALAR:
        train_df = _read_tabular_nofollow(train_path)
        id_col = target_prepared.id_column
        if id_col not in train_df.columns:
            raise DistillError(
                f"Public train table {train_path} missing id column {id_col!r}"
            )
        if train_df[id_col].isna().any():
            raise DistillError(f"Null {id_col!r} values found in public train table {train_path}")
        canon_row_ids = [str(v).strip() for v in train_df[id_col].tolist()]
        if any(not rid for rid in canon_row_ids) or len(set(canon_row_ids)) != len(canon_row_ids):
            raise DistillError(f"Duplicate or empty {id_col!r} entries in {train_path}")

        label_candidates = set(target_prepared.target_columns) | {"target"}
        drop_cols = [c for c in train_df.columns if str(c) in label_candidates]
        unlabeled_df = train_df.drop(columns=drop_cols)
        if not set(unlabeled_df.columns).isdisjoint(label_candidates):
            raise DistillError("Target column leakage detected preparing unlabeled train inputs")

        out_input = in_dir / "train_inputs_unlabeled.parquet"
        _atomic_write_parquet(unlabeled_df, out_input)
        return out_input, canon_row_ids, None, False

    # TargetKind.PROFILE_1D: windowed .npz OR native .init.yaml
    suffix = train_path.suffix.lower()
    if suffix == ".npz":
        with open_regular_nofollow(train_path) as handle, np.load(
            handle, allow_pickle=False
        ) as zf:
            stripped: dict[str, np.ndarray] = {
                k: np.asarray(zf[k])
                for k in zf.files
                if k not in _STRIPPED_PROFILE_NPZ_KEYS
            }
        if "targets" in stripped:
            raise DistillError("Target array leakage detected in stripped profile train .npz")
        out_npz = in_dir / "train_inputs_unlabeled.npz"
        _atomic_write_npz_readonly(out_npz, stripped, mode=0o600)
        row_id_arr = stripped.get("row_id")
        return out_npz, None, row_id_arr, True

    if suffix in {".yaml", ".yml"}:
        with open_regular_nofollow(train_path) as handle:
            doc = yaml.safe_load(handle)
        if not isinstance(doc, Mapping):
            raise DistillError(f"Expected YAML mapping in native train manifest {train_path}")

        train_root = train_path.parent.expanduser().resolve()
        stripped_doc = {
            str(k): v for k, v in doc.items() if str(k) not in _STRIPPED_PROFILE_YAML_KEYS
        }

        def _copy_referenced_rel(rel_val: Any) -> None:
            if not isinstance(rel_val, str) or not rel_val.strip():
                return
            src_cand = assert_contained_within(train_root / rel_val, train_root)
            assert_no_symlinks(src_cand)
            if not src_cand.is_file():
                raise FileNotFoundError(
                    f"Referenced native train input file missing: {src_cand}"
                )
            rel_posix = src_cand.relative_to(train_root)
            dst_file = in_dir / rel_posix
            dst_file.parent.mkdir(parents=True, exist_ok=True)
            atomic_replace_file_nofollow(src_cand, dst_file)
            # Also copy .fai index alongside FASTA if present
            fai_cand = Path(str(src_cand) + ".fai")
            if fai_cand.is_file() and not os.path.islink(fai_cand):
                assert_contained_within(fai_cand, train_root)
                atomic_replace_file_nofollow(fai_cand, Path(str(dst_file) + ".fai"))

        _copy_referenced_rel(stripped_doc.get("genome_fasta"))
        _copy_referenced_rel(stripped_doc.get("template_bed"))
        species_list = stripped_doc.get("species")
        if isinstance(species_list, list):
            for entry in species_list:
                if isinstance(entry, Mapping):
                    _copy_referenced_rel(entry.get("genome_fasta"))
                    _copy_referenced_rel(entry.get("template_bed"))

        out_yaml = in_dir / "train_unlabeled.init.yaml"
        atomic_write_text(
            out_yaml,
            yaml.safe_dump(stripped_doc, sort_keys=False),
            mode=0o600,
            anchor_root=in_dir,
        )
        return out_yaml, None, None, False

    raise DistillError(f"Unsupported public train_path format for distillation: {train_path}")


def _run_teacher_in_zone3(
    *,
    sandbox: SandboxBackend,
    manifest: EvalArchiveManifest,
    in_dir: Path,
    in_entrypoint: Path,
    output_file: Path,
    scratch_dir: Path,
    predict_timeout_s: float,
    env_worktree_dir: Path | None = None,
) -> Path:
    """Execute one verified archived teacher strictly inside networkless Zone 3 `sandbox`."""
    scratch_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(scratch_dir, 0o700)

    # Copy archived code_snapshot into ephemeral scratch so source archive stays pristine :ro
    code_dir = scratch_dir / "code_snapshot"
    copy_tree_nofollow(manifest.code_snapshot_dir, code_dir)
    if not (code_dir / "predict.py").is_file():
        raise DistillError(
            f"Teacher eval_id={manifest.eval_id} archive missing predict.py: {code_dir}"
        )

    env_mounts: list[MountSpec] = []
    mount_pixi = False
    mount_venv = False
    if env_worktree_dir is not None and env_worktree_dir.is_dir():
        for env_name in (".pixi", ".venv"):
            host_env = env_worktree_dir / env_name
            if os.path.islink(host_env):
                raise SymlinkViolationError(
                    f"Symlink disallowed at teacher workspace env dir: {host_env}"
                )
            if host_env.is_dir():
                mp = code_dir / env_name
                mp.mkdir(parents=True, exist_ok=True)
                env_mounts.append(
                    MountSpec(
                        host_path=host_env,
                        container_path=f"/workspace/{env_name}",
                        read_only=True,
                        forbid_symlinks=False,
                    )
                )
                if env_name == ".pixi":
                    mount_pixi = True
                elif env_name == ".venv":
                    mount_venv = True

    mounts: list[MountSpec] = [
        MountSpec(
            host_path=code_dir,
            container_path="/workspace",
            read_only=True,
            forbid_symlinks=True,
        ),
        *env_mounts,
    ]

    if manifest.checkpoint_dir is not None:
        ckpt_copy_dir = scratch_dir / "checkpoint"
        copy_tree_nofollow(manifest.checkpoint_dir, ckpt_copy_dir)
        if manifest.checkpoint_file_name is not None:
            fname = manifest.checkpoint_file_name
            if "/" in fname or "\\" in fname or fname in {".", ".."}:
                raise DistillError(f"Invalid archived checkpoint_file_name: {fname!r}")
            single_file = ckpt_copy_dir / fname
            if os.path.islink(single_file) or not single_file.is_file():
                raise DistillError(f"Archived teacher checkpoint file missing: {single_file}")
            ckpt_arg = f"/ckpt/{fname}"
        else:
            ckpt_arg = "/ckpt"
        mounts.append(
            MountSpec(
                host_path=ckpt_copy_dir,
                container_path="/ckpt",
                read_only=True,
                forbid_symlinks=True,
            )
        )
    else:
        empty_ckpt = scratch_dir / "empty_ckpt"
        empty_ckpt.mkdir(parents=True, exist_ok=True)
        ckpt_arg = "/ckpt"
        mounts.append(
            MountSpec(
                host_path=empty_ckpt,
                container_path="/ckpt",
                read_only=True,
                forbid_symlinks=True,
            )
        )

    out_dir = output_file.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(out_dir, 0o700)

    sb_scratch = scratch_dir / f"sb_{uuid.uuid4().hex[:8]}"
    sb_scratch.mkdir(parents=True, exist_ok=True)
    os.chmod(sb_scratch, 0o700)

    rel_in = in_entrypoint.expanduser().resolve().relative_to(in_dir.expanduser().resolve())
    container_in = f"/in/{rel_in.as_posix()}"
    container_out = f"/out/{output_file.name}"

    mounts.extend(
        [
            MountSpec(
                host_path=in_dir,
                container_path="/in",
                read_only=True,
                forbid_symlinks=True,
            ),
            MountSpec(
                host_path=out_dir,
                container_path="/out",
                read_only=False,
            ),
        ]
    )

    if (
        mount_pixi
        and env_worktree_dir is not None
        and (env_worktree_dir / ".pixi" / "envs" / "default" / "bin" / "python").is_file()
    ):
        python_bin = "/workspace/.pixi/envs/default/bin/python"
    elif (
        mount_venv
        and env_worktree_dir is not None
        and (env_worktree_dir / ".venv" / "bin" / "python").is_file()
    ):
        python_bin = "/workspace/.venv/bin/python"
    else:
        python_bin = (
            "python3" if getattr(sandbox, "name", None) == "apptainer" else sys.executable
        )
    spec = SandboxSpec(
        cmd=[
            python_bin,
            "/workspace/predict.py",
            "--input",
            container_in,
            "--checkpoint",
            ckpt_arg,
            "--output",
            container_out,
        ],
        cwd="/workspace",
        mounts=mounts,
        env={
            "PYTHONDONTWRITEBYTECODE": "1",
            "WEAVE_EVAL_ZONE": "3",
        },
        network_none=True,
        egress_sock=None,
        scratch_dir=sb_scratch,
    )

    result = sandbox.run(spec, timeout_s=predict_timeout_s)
    if result.timed_out:
        raise DistillError(
            f"Teacher eval_id={manifest.eval_id} predict.py timed out after "
            f"{predict_timeout_s:.1f}s"
        )
    if result.returncode != 0:
        err_tail = (result.stderr or result.stdout).decode("utf-8", errors="replace")[-2000:]
        raise DistillError(
            f"Teacher eval_id={manifest.eval_id} predict.py exited with status "
            f"{result.returncode}: {err_tail.strip()}"
        )

    assert_no_symlinks(out_dir)
    if not output_file.is_file():
        raise DistillError(
            f"Teacher eval_id={manifest.eval_id} predict.py did not produce {output_file.name}"
        )
    return output_file


def _weighted_mean_and_epistemic_std(
    preds_list: Sequence[np.ndarray],
    norm_weights: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute weighted mean and reliability-weighted unbiased epistemic std across teachers."""
    mean_arr = np.zeros_like(preds_list[0], dtype=np.float64)
    for arr, w in zip(preds_list, norm_weights.tolist(), strict=True):
        mean_arr += float(w) * arr.astype(np.float64, copy=False)

    if len(preds_list) < 2:
        return mean_arr, np.zeros_like(mean_arr, dtype=np.float64)

    var_pop = np.zeros_like(mean_arr, dtype=np.float64)
    for arr, w in zip(preds_list, norm_weights.tolist(), strict=True):
        diff = arr.astype(np.float64, copy=False) - mean_arr
        var_pop += float(w) * (diff * diff)

    denom = 1.0 - float(np.sum(norm_weights * norm_weights))
    var_est = (var_pop / denom) if (math.isfinite(denom) and denom > 1e-12) else var_pop
    std_arr = np.sqrt(np.maximum(var_est, 0.0))
    return mean_arr, std_arr


def _atomic_copy_file_readonly(
    src: Path,
    dest: Path,
    *,
    mode: int = 0o444,
) -> Path:
    """Atomically copy regular file `src` to `dest` (`O_NOFOLLOW`) with read-only permissions."""
    if os.path.islink(dest) or os.path.islink(dest.parent):
        raise SymlinkViolationError(f"Symlink disallowed at output path: {dest}")
    assert_no_symlinks(src)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with open_regular_nofollow(src) as rfh, tempfile.NamedTemporaryFile(
            mode="wb",
            dir=dest.parent,
            prefix=f".{dest.name[:40]}.",
            suffix=".tmp",
            delete=False,
        ) as wfh:
            tmp_path = Path(wfh.name)
            shutil.copyfileobj(rfh, wfh, length=1024 * 1024)
            wfh.flush()
            os.fsync(wfh.fileno())
        os.chmod(tmp_path, mode)
        os.replace(tmp_path, dest)
        tmp_path = None
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
    return dest


def _stage_unlabeled_augmented_inputs_readonly(
    *,
    in_dir: Path,
    in_entrypoint: Path,
    target_kind: TargetKind,
    is_windowed: bool,
    output_dir: Path,
    output_prefix: str,
) -> tuple[str, str]:
    """Stage stripped unlabeled augmented inputs read-only (`0o444`) into `output_dir`."""
    if target_kind == TargetKind.SCALAR:
        dest = output_dir / f"{output_prefix}_inputs.parquet"
        _atomic_copy_file_readonly(in_entrypoint, dest, mode=0o444)
        return dest.name, _sha256_file_nofollow(dest)

    if is_windowed:
        dest = output_dir / f"{output_prefix}_inputs.npz"
        _atomic_copy_file_readonly(in_entrypoint, dest, mode=0o444)
        return dest.name, _sha256_file_nofollow(dest)

    # Native profile `.init.yaml` + relative FASTA/BED files
    dest_dir = output_dir / f"{output_prefix}_inputs"
    if os.path.islink(dest_dir):
        raise SymlinkViolationError(f"Symlink disallowed at output path: {dest_dir}")
    if os.path.lexists(dest_dir):
        if not dest_dir.is_dir():
            raise DistillError(
                f"Cannot stage native augmented inputs directory over non-directory: {dest_dir}"
            )
        assert_no_symlinks(dest_dir)

    tmp_dir = output_dir / f".{output_prefix}_inputs.{uuid.uuid4().hex[:8]}.tmp"
    try:
        copy_tree_nofollow(in_dir, tmp_dir)
        for root_str, dirnames, filenames in os.walk(tmp_dir):
            root_p = Path(root_str)
            for fname in filenames:
                fpath = root_p / fname
                if not os.path.islink(fpath):
                    os.chmod(fpath, 0o444)
            for dname in dirnames:
                dpath = root_p / dname
                if not os.path.islink(dpath):
                    os.chmod(dpath, 0o755)
        if os.path.lexists(dest_dir):
            assert_no_symlinks(dest_dir)
            for root_str, dirnames, _ in os.walk(dest_dir):
                root_p = Path(root_str)
                if not os.path.islink(root_p):
                    os.chmod(root_p, 0o700)
                for dname in dirnames:
                    dpath = root_p / dname
                    if os.path.islink(dpath):
                        raise SymlinkViolationError(
                            f"Symlink disallowed inside existing staging directory: {dpath}"
                        )
                    os.chmod(dpath, 0o700)
            shutil.rmtree(dest_dir)
        os.replace(tmp_dir, dest_dir)
    except BaseException:
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)
        raise

    return f"{dest_dir.name}/{in_entrypoint.name}", hash_directory_tree(dest_dir)


def _audit_native_pair_against_manifest(
    *,
    task_spec: Any,
    prep: PreparedSplitFiles,
    aug_yaml: Path,
    ref_yaml: Path,
    prep_cfg: Mapping[str, Any],
    homology_threshold: float,
    audit_scratch: Path,
    split_desc: str,
) -> None:
    """Audit every `(aug_entry, ref_entry)` native pair for cross-species DNA leakage."""
    manifest_loader = getattr(task_spec, "load_native_manifest_entries", None)
    if not callable(manifest_loader):
        raise DistillError(
            f"Task {getattr(task_spec, 'name', task_spec)!r} does not implement "
            "load_native_manifest_entries for native anti-leakage audit"
        )

    try:
        aug_entries = manifest_loader(aug_yaml)
        ref_entries = manifest_loader(ref_yaml)
    except Exception as exc:
        raise DistillError(
            f"Failed anti-leakage content audit of augmented inputs against {split_desc}: {exc}"
        ) from exc
    if not aug_entries or not ref_entries:
        raise DistillError(
            f"Failed anti-leakage content audit against {split_desc}: empty native manifest entries"
        )

    # Pairwise cross-species & same-species DNA audit: prevents renaming/omitting `species`
    # in `.init.yaml` from bypassing exact/RC/haplotig checks against any sealed species or
    # bridged OOD suite, while permitting coincidental contig names across explicitly distinct
    # species (e.g., human chr1 vs mouse chr1 with disjoint DNA).
    audit_scratch.mkdir(parents=True, exist_ok=True)
    os.chmod(audit_scratch, 0o700)
    for ai, (aug_sp, aug_fa, aug_bed, aug_exp) in enumerate(aug_entries):
        for ri, (ref_sp, ref_fa, ref_bed, ref_exp) in enumerate(ref_entries):
            pair_dir = audit_scratch / f"pair_{ai}_{ri}_{uuid.uuid4().hex[:6]}"
            pair_dir.mkdir(parents=True, exist_ok=True)
            pair_aug_yaml = pair_dir / "aug.init.yaml"
            pair_ref_yaml = pair_dir / "ref.init.yaml"
            atomic_write_text(
                pair_aug_yaml,
                yaml.safe_dump(
                    {
                        "species": "__audit__",
                        "genome_fasta": str(aug_fa),
                        "template_bed": str(aug_bed),
                    },
                    sort_keys=False,
                ),
                mode=0o600,
                anchor_root=pair_dir,
            )
            atomic_write_text(
                pair_ref_yaml,
                yaml.safe_dump(
                    {
                        "species": "__audit__",
                        "genome_fasta": str(ref_fa),
                        "template_bed": str(ref_bed),
                    },
                    sort_keys=False,
                ),
                mode=0o600,
                anchor_root=pair_dir,
            )
            pair_meta = dict(prep.metadata)
            pair_meta["geometry"] = "native"
            pair_prep = prep.model_copy(
                update={
                    "train_path": pair_aug_yaml,
                    "val_inputs_path": pair_ref_yaml,
                    "val_inputs_mount_dir": pair_dir,
                    "metadata": pair_meta,
                }
            )
            try:
                pair_report = task_spec.audit_splits(
                    pair_prep,
                    task_config=prep_cfg,
                    homology_threshold=homology_threshold,
                )
            except Exception as exc:
                raise DistillError(
                    "Failed anti-leakage cross-species audit of augmented inputs against "
                    f"{split_desc}: {exc}"
                ) from exc
            if pair_report.ok:
                continue

            # For two explicitly distinct species (e.g., human vs mouse), coincidental
            # contig-name collisions (e.g., both having `chr1`) are allowed, while ANY
            # DNA sequence/haplotig overlap still fails closed.
            distinct_explicit_species = aug_exp and ref_exp and aug_sp != ref_sp
            if distinct_explicit_species:
                dna_errors = [
                    err
                    for err in pair_report.errors
                    if not (
                        err.startswith("contig_disjointness:")
                        or err.startswith("strand_split_contigs:")
                    )
                ]
            else:
                dna_errors = list(pair_report.errors)
            if dna_errors:
                raise DistillError(
                    f"Anti-leakage violation: augmented inputs overlap {split_desc} "
                    f"({'; '.join(dna_errors)})"
                )


def _adapt_scalar_suite_for_seq_col(
    suite_path: Path,
    *,
    seq_col: str,
    audit_scratch: Path,
) -> Path:
    """Adapt a scalar OOD Parquet using default `'sequence'` column to custom `seq_col`."""
    if seq_col == "sequence":
        return suite_path
    with open_regular_nofollow(suite_path) as handle:
        df = pd.read_parquet(handle)
    if seq_col in df.columns or "sequence" not in df.columns:
        return suite_path
    renamed = df.rename(columns={"sequence": seq_col})
    audit_scratch.mkdir(parents=True, exist_ok=True)
    os.chmod(audit_scratch, 0o700)
    tmp_pq = audit_scratch / f"ood_seqcol_{uuid.uuid4().hex[:8]}.parquet"
    _atomic_write_parquet(renamed, tmp_pq, mode=0o600)
    return tmp_pq


def _audit_augmented_inputs_no_leakage(
    *,
    task_name: str,
    target_kind: TargetKind,
    is_windowed: bool,
    in_entrypoint: Path,
    prepared_list: Sequence[PreparedSplitFiles],
    task_config: Mapping[str, Any] | None,
    homology_threshold: float,
    audit_scratch: Path,
) -> None:
    """Fail closed if stripped augmented inputs overlap sealed val/test/OOD splits by content."""
    matching_preps = [p for p in prepared_list if p.task_name == task_name]
    if not matching_preps:
        return

    task_spec = get_task(task_name)
    checked_refs: set[tuple[str, Path]] = set()
    is_native_profile = target_kind == TargetKind.PROFILE_1D and not is_windowed

    for prep in matching_preps:
        prep_cfg: dict[str, Any] = {}
        if isinstance(prep.metadata.get("column_mapping"), Mapping):
            prep_cfg.update(dict(prep.metadata["column_mapping"]))
        if isinstance(prep.metadata.get("config"), Mapping):
            prep_cfg.update(dict(prep.metadata["config"]))
        if task_config:
            prep_cfg.update(dict(task_config))

        if target_kind == TargetKind.PROFILE_1D:
            prep_is_native = (
                prep.val_inputs_mount_dir is not None
                or str(prep.metadata.get("geometry", "windowed")) != "windowed"
                or prep.val_inputs_path.suffix.lower() in {".yaml", ".yml"}
            )
            if is_native_profile != prep_is_native:
                raise DistillError(
                    "Anti-leakage audit geometry mismatch: augmented input format "
                    f"({'native' if is_native_profile else 'windowed'}) does not match "
                    f"lab split geometry ({'native' if prep_is_native else 'windowed'})"
                )

        seq_col = str(prep_cfg.get("seq_col") or "sequence")

        # 1. Audit augmented inputs against sealed validation split
        val_ref = prep.val_inputs_path if is_native_profile else prep.val_labels_path
        if not val_ref.is_file() and not is_native_profile and prep.val_inputs_path.is_file():
            val_ref = prep.val_inputs_path
        if val_ref.is_file():
            assert_no_symlinks(val_ref)
            val_key = ("val", val_ref.expanduser().resolve())
            if val_key not in checked_refs:
                checked_refs.add(val_key)
                if is_native_profile:
                    if val_ref.suffix.lower() not in {".yaml", ".yml"}:
                        raise DistillError(
                            "Anti-leakage audit mismatch: expected native .init.yaml "
                            f"validation manifest, got {val_ref}"
                        )
                    _audit_native_pair_against_manifest(
                        task_spec=task_spec,
                        prep=prep,
                        aug_yaml=in_entrypoint,
                        ref_yaml=val_ref,
                        prep_cfg=prep_cfg,
                        homology_threshold=homology_threshold,
                        audit_scratch=audit_scratch,
                        split_desc="sealed validation split",
                    )
                else:
                    audit_val_ref = (
                        _adapt_scalar_suite_for_seq_col(
                            val_ref, seq_col=seq_col, audit_scratch=audit_scratch
                        )
                        if target_kind == TargetKind.SCALAR
                        else val_ref
                    )
                    audit_prep = prep.model_copy(
                        update={"train_path": in_entrypoint, "val_labels_path": audit_val_ref}
                    )
                    try:
                        report = task_spec.audit_splits(
                            audit_prep,
                            task_config=prep_cfg,
                            homology_threshold=homology_threshold,
                        )
                    except Exception as exc:
                        raise DistillError(
                            "Failed anti-leakage content audit of augmented inputs against "
                            f"sealed validation split: {exc}"
                        ) from exc
                    if not report.ok:
                        raise DistillError(
                            "Anti-leakage violation: augmented inputs overlap sealed "
                            f"validation split ({'; '.join(report.errors)})"
                        )

        # 2. Audit augmented inputs against every sealed test / OOD suite
        ood_candidates: list[tuple[str, Path]] = []
        if is_native_profile:
            ood_candidates.extend(prep.ood_inputs_paths.items())
        else:
            ood_candidates.extend(prep.ood_labels_paths.items())
            for sname, spath in prep.ood_inputs_paths.items():
                if sname not in prep.ood_labels_paths:
                    ood_candidates.append((sname, spath))
        for suite_name, suite_path in ood_candidates:
            if not suite_path.is_file():
                continue
            assert_no_symlinks(suite_path)
            suite_key = (f"ood:{suite_name}", suite_path.expanduser().resolve())
            if suite_key in checked_refs:
                continue
            checked_refs.add(suite_key)

            sfx = suite_path.suffix.lower()
            if is_native_profile:
                if sfx not in {".yaml", ".yml"}:
                    raise DistillError(
                        "Anti-leakage audit mismatch: expected native .init.yaml "
                        f"for sealed suite {suite_name!r}, got {suite_path}"
                    )
                _audit_native_pair_against_manifest(
                    task_spec=task_spec,
                    prep=prep,
                    aug_yaml=in_entrypoint,
                    ref_yaml=suite_path,
                    prep_cfg=prep_cfg,
                    homology_threshold=homology_threshold,
                    audit_scratch=audit_scratch,
                    split_desc=f"sealed suite {suite_name!r}",
                )
                continue

            if target_kind == TargetKind.PROFILE_1D:
                if sfx != ".npz":
                    continue
                ood_prep = prep.model_copy(
                    update={"train_path": in_entrypoint, "val_labels_path": suite_path}
                )
            else:
                if sfx != ".parquet":
                    continue
                adapted_suite = _adapt_scalar_suite_for_seq_col(
                    suite_path, seq_col=seq_col, audit_scratch=audit_scratch
                )
                ood_prep = prep.model_copy(
                    update={"train_path": in_entrypoint, "val_labels_path": adapted_suite}
                )

            try:
                ood_report = task_spec.audit_splits(
                    ood_prep,
                    task_config=prep_cfg,
                    homology_threshold=homology_threshold,
                )
            except Exception as exc:
                raise DistillError(
                    "Failed anti-leakage content audit of augmented inputs against sealed "
                    f"suite {suite_name!r}: {exc}"
                ) from exc
            if not ood_report.ok:
                raise DistillError(
                    "Anti-leakage violation: augmented inputs overlap sealed suite "
                    f"{suite_name!r} ({'; '.join(ood_report.errors)})"
                )


def _update_dataset_meta_if_present(
    public_train_dir: Path,
    *,
    targets_file: str,
    manifest_file: str,
    targets_key: str = "teacher_targets_file",
    manifest_key: str = "teacher_manifest_file",
    inputs_file: str | None = None,
    inputs_key: str | None = None,
    pool_list_key: str | None = None,
) -> None:
    meta_path = public_train_dir / "dataset_meta.json"
    if os.path.islink(meta_path):
        raise SymlinkViolationError(f"Symlink disallowed at dataset_meta.json: {meta_path}")
    if not meta_path.is_file():
        return

    existing_mode = stat.S_IMODE(os.lstat(meta_path).st_mode)
    with open_regular_nofollow(meta_path) as handle:
        meta_obj = json.loads(handle.read().decode("utf-8"))
    if not isinstance(meta_obj, dict):
        return
    meta_obj[targets_key] = targets_file
    meta_obj[manifest_key] = manifest_file
    if inputs_file is not None and inputs_key is not None:
        meta_obj[inputs_key] = inputs_file
    if pool_list_key is not None:
        raw_pools = meta_obj.get(pool_list_key)
        pools: list[dict[str, str]] = (
            [dict(p) for p in raw_pools if isinstance(p, dict)]
            if isinstance(raw_pools, list)
            else []
        )
        entry: dict[str, str] = {
            "manifest_file": manifest_file,
            "targets_file": targets_file,
        }
        if inputs_file is not None:
            entry["inputs_file"] = inputs_file
        pools = [p for p in pools if p.get("manifest_file") != manifest_file]
        pools.append(entry)
        meta_obj[pool_list_key] = pools
    atomic_write_text(
        meta_path,
        json.dumps(meta_obj, indent=2, sort_keys=True) + "\n",
        mode=existing_mode,
        anchor_root=public_train_dir,
    )


def _run_teachers_local(
    *,
    source_paths: LabPaths,
    ensemble: EnsembleSpec,
    manifests: Sequence[EvalArchiveManifest],
    in_dir: Path,
    in_entrypoint: Path,
    pred_filename: str,
    distill_scratch: Path,
    sandbox: SandboxBackend,
    predict_timeout_s: float,
    members: Sequence[Any] | None = None,
) -> list[Path]:
    run_members = list(members) if members is not None else list(ensemble.members)
    if len(run_members) != len(manifests):
        raise DistillError(
            f"Teacher member count ({len(run_members)}) != manifest count ({len(manifests)})"
        )
    teacher_pred_paths: list[Path] = []
    for idx, (member, manifest) in enumerate(zip(run_members, manifests, strict=True)):
        _, member_paths = _resolve_member_source_lab_paths(source_paths, ensemble, member)
        t_scratch = distill_scratch / f"teacher_{idx:02d}_eval_{member.eval_id:04d}"
        out_file = t_scratch / "out" / pred_filename
        cand_env_wt: Path | None = None
        if member.branch_id is not None:
            b_wt = member_paths.branch_worktree_dir(member.branch_id)
            if b_wt.is_dir() and not os.path.islink(b_wt):
                cand_env_wt = b_wt
        if (
            cand_env_wt is None
            and member_paths.worktree_dir.is_dir()
            and not os.path.islink(member_paths.worktree_dir)
        ):
            cand_env_wt = member_paths.worktree_dir
        _run_teacher_in_zone3(
            sandbox=sandbox,
            manifest=manifest,
            in_dir=in_dir,
            in_entrypoint=in_entrypoint,
            output_file=out_file,
            scratch_dir=t_scratch,
            predict_timeout_s=predict_timeout_s,
            env_worktree_dir=cand_env_wt,
        )
        teacher_pred_paths.append(out_file)
    return teacher_pred_paths


def _run_teachers_remote(
    *,
    source_paths: LabPaths,
    ensemble: EnsembleSpec,
    manifests: Sequence[EvalArchiveManifest],
    suite_name: str,
    in_entrypoint: Path,
    in_dir: Path,
    pred_ext: str,
    distill_scratch: Path,
    backend: str,
    gpu: str | None,
    separate_eval_vm: bool,
    allow_over_budget: bool,
    sandbox: SandboxBackend,
    sandbox_sif: Path | None,
    predict_timeout_s: float,
    preacquired_lock_path: Path | None = None,
    parallel_workers: int | None = None,
    members: Sequence[Any] | None = None,
) -> list[Path]:
    from weave.lab.engine import LabDaemon

    validated_parallel = _validate_parallel_workers(parallel_workers)
    run_members = list(members) if members is not None else list(ensemble.members)
    if len(run_members) != len(manifests):
        raise DistillError(
            f"Teacher member count ({len(run_members)}) != manifest count ({len(manifests)})"
        )
    if not run_members:
        return []

    member_keys: list[str] = []
    is_multi_lab = False
    for member in run_members:
        raw_m_lab = getattr(member, "source_lab_id", None)
        if raw_m_lab is not None:
            m_lab_id = _validate_safe_lab_id(raw_m_lab, label="source_lab_id")
            if m_lab_id != ensemble.lab_id:
                is_multi_lab = True
        else:
            m_lab_id = ensemble.lab_id
        member_keys.append(f"{m_lab_id}:{member.eval_id}")

    eval_ids_list = [int(m.eval_id) for m in run_members]
    has_colliding_eval_ids = len(set(eval_ids_list)) != len(eval_ids_list)

    daemon_kwargs: dict[str, Any] = {
        "sandbox": sandbox,
        "sandbox_sif": sandbox_sif,
    }
    if (
        preacquired_lock_path is not None
        and (source_paths.run_dir / "daemon.lock").expanduser().resolve()
        == preacquired_lock_path.expanduser().resolve()
    ):
        daemon_kwargs["_preacquired_lock_path"] = preacquired_lock_path

    source_daemon = LabDaemon(source_paths, **daemon_kwargs)
    with source_daemon:
        source_daemon.verify_integrity()
        target_pool, primary_gpu = source_daemon.grader._validate_sealed_test_backend_and_gpu(
            backend=backend,
            gpu=gpu,
            gpu_pool=None,
        )

        if validated_parallel is not None:
            eff_parallel = validated_parallel
        else:
            eff_parallel = 1
            resolve_conn = getattr(source_daemon.grader, "_resolve_connector", None)
            if callable(resolve_conn):
                with contextlib.suppress(Exception):
                    conn = resolve_conn(backend)
                    if bool(getattr(conn, "supports_parallel_replay", False)):
                        eff_parallel = max(1, len(manifests))

        keyed_replay = getattr(source_daemon.grader, "_replay_archive_manifests_on_suites", None)
        batch_replay = getattr(source_daemon.grader, "_replay_manifests_on_suites", None)

        def _call_keyed_replay() -> list[Path]:
            assert callable(keyed_replay)
            replay_kwargs: dict[str, Any] = {
                "keyed_manifests": list(zip(member_keys, manifests, strict=True)),
                "suite_inputs": [(suite_name, in_entrypoint, in_dir)],
                "pred_ext": pred_ext,
                "replay_scratch": distill_scratch / "remote_batch",
                "backend": backend,
                "primary_gpu": primary_gpu,
                "target_pool": target_pool,
                "acquire_timeout_s": predict_timeout_s,
                "separate_eval_vm": separate_eval_vm,
                "allow_over_budget": allow_over_budget,
                "stop_event": None,
                "on_wait_event": None,
            }
            if _accepts_keyword_arg(keyed_replay, "parallel_replay_workers"):
                replay_kwargs["parallel_replay_workers"] = eff_parallel
            preds_by_key, _, _ = keyed_replay(**replay_kwargs)
            out_paths: list[Path] = []
            for m_key in member_keys:
                member_preds = preds_by_key.get(m_key)
                if not isinstance(member_preds, Mapping) or suite_name not in member_preds:
                    raise DistillError(
                        f"Remote batch replay missing predictions for teacher "
                        f"{m_key!r} suite={suite_name!r}"
                    )
                out_paths.append(Path(member_preds[suite_name]))
            return out_paths

        if (is_multi_lab or has_colliding_eval_ids) and callable(keyed_replay):
            return _call_keyed_replay()

        if not has_colliding_eval_ids and callable(batch_replay):
            batch_kwargs: dict[str, Any] = {
                "manifests": list(manifests),
                "suite_inputs": [(suite_name, in_entrypoint, in_dir)],
                "pred_ext": pred_ext,
                "replay_scratch": distill_scratch / "remote_batch",
                "backend": backend,
                "primary_gpu": primary_gpu,
                "target_pool": target_pool,
                "acquire_timeout_s": predict_timeout_s,
                "separate_eval_vm": separate_eval_vm,
                "allow_over_budget": allow_over_budget,
                "stop_event": None,
                "on_wait_event": None,
            }
            if _accepts_keyword_arg(batch_replay, "parallel_replay_workers"):
                batch_kwargs["parallel_replay_workers"] = eff_parallel
            preds_by_eval, _, _ = batch_replay(**batch_kwargs)
            teacher_pred_paths: list[Path] = []
            for member in run_members:
                member_preds = preds_by_eval.get(member.eval_id)
                if not isinstance(member_preds, Mapping) or suite_name not in member_preds:
                    raise DistillError(
                        f"Remote batch replay missing predictions for teacher "
                        f"eval_id={member.eval_id} suite={suite_name!r}"
                    )
                teacher_pred_paths.append(Path(member_preds[suite_name]))
            return teacher_pred_paths

        if callable(keyed_replay):
            return _call_keyed_replay()

        teacher_pred_paths = []
        for idx, (member, manifest) in enumerate(zip(run_members, manifests, strict=True)):
            t_scratch = distill_scratch / f"teacher_{idx:02d}_eval_{member.eval_id:04d}"
            preds_map, _, _ = source_daemon.grader._replay_manifest_on_suites(
                manifest=manifest,
                suite_inputs=[(suite_name, in_entrypoint, in_dir)],
                pred_ext=pred_ext,
                replay_scratch=t_scratch,
                backend=backend,
                primary_gpu=primary_gpu,
                target_pool=target_pool,
                acquire_timeout_s=predict_timeout_s,
                separate_eval_vm=separate_eval_vm,
                allow_over_budget=allow_over_budget,
                stop_event=None,
                on_wait_event=None,
            )
            teacher_pred_paths.append(preds_map[suite_name])
        return teacher_pred_paths


def _aggregate_and_write_teacher_targets(
    *,
    ensemble: EnsembleSpec,
    teacher_pred_paths: Sequence[Path],
    norm_weights: np.ndarray,
    target_kind: TargetKind,
    id_col: str,
    target_cols: Sequence[str] | None,
    scalar_row_ids: list[str] | None,
    profile_row_id_arr: np.ndarray | None,
    is_windowed: bool,
    clip_unit: bool,
    output_dir: Path,
    output_prefix: str,
    split_label: str,
) -> tuple[Path, list[str], int]:
    """Aggregate teacher predictions into weighted mean + epistemic std and write `0o444`."""
    if target_kind == TargetKind.SCALAR:
        assert scalar_row_ids is not None
        canon_set = set(scalar_row_ids)
        resolved_target_cols: list[str] | None = (
            list(target_cols) if target_cols is not None and len(target_cols) > 0 else None
        )
        teacher_arrays: list[np.ndarray] = []

        for member, pred_path in zip(ensemble.members, teacher_pred_paths, strict=True):
            pdf = _read_tabular_nofollow(pred_path)
            if id_col not in pdf.columns:
                raise DistillError(
                    f"Teacher eval_id={member.eval_id} output missing ID column {id_col!r}"
                )
            if resolved_target_cols is None:
                inferred_cols = [str(c) for c in pdf.columns if str(c) != id_col]
                if not inferred_cols:
                    raise DistillError(
                        f"Teacher eval_id={member.eval_id} output has no target columns"
                    )
                resolved_target_cols = inferred_cols
            missing_cols = [c for c in resolved_target_cols if c not in pdf.columns]
            if missing_cols:
                raise DistillError(
                    f"Teacher eval_id={member.eval_id} output missing target column(s) "
                    f"{missing_cols}"
                )
            for col in resolved_target_cols:
                if pd.api.types.is_bool_dtype(pdf[col]):
                    raise DistillError(
                        f"Teacher eval_id={member.eval_id} output contains boolean column {col!r}"
                    )
            if pdf[id_col].isna().any():
                raise DistillError(
                    f"Teacher eval_id={member.eval_id} output contains null {id_col!r}"
                )
            p_ids = [str(v).strip() for v in pdf[id_col].tolist()]
            if (
                len(p_ids) != len(scalar_row_ids)
                or len(set(p_ids)) != len(p_ids)
                or set(p_ids) != canon_set
            ):
                raise DistillError(
                    f"Teacher eval_id={member.eval_id} output {id_col!r} does not match "
                    f"{split_label}"
                )
            if p_ids == scalar_row_ids:
                arr = pdf[resolved_target_cols].to_numpy(dtype=np.float64)
            else:
                indexed = pdf.assign(_weave_id=p_ids).set_index("_weave_id")
                arr = indexed.loc[scalar_row_ids, resolved_target_cols].to_numpy(dtype=np.float64)
            if not bool(np.all(np.isfinite(arr))):
                raise DistillError(
                    f"Teacher eval_id={member.eval_id} produced non-finite predictions"
                )
            teacher_arrays.append(arr)

        assert resolved_target_cols is not None
        mean_2d, std_2d = _weighted_mean_and_epistemic_std(teacher_arrays, norm_weights)
        if clip_unit:
            mean_2d = np.clip(mean_2d, 0.0, 1.0)

        out_data: dict[str, Any] = {id_col: scalar_row_ids}
        for j, col in enumerate(resolved_target_cols):
            out_data[f"{col}__teacher_mean"] = mean_2d[:, j]
            out_data[f"{col}__teacher_std"] = std_2d[:, j]

        targets_path = output_dir / f"{output_prefix}.parquet"
        _atomic_write_parquet(pd.DataFrame(out_data), targets_path, mode=0o444)
        return targets_path, resolved_target_cols, len(scalar_row_ids)

    canon_profile_ids = (
        _decode_str_list(profile_row_id_arr)
        if (is_windowed and profile_row_id_arr is not None)
        else None
    )
    canon_profile_set = set(canon_profile_ids) if canon_profile_ids is not None else None
    expected_shape: tuple[int, ...] | None = None
    # Stream teachers via weighted Welford's algorithm (O(1) memory in K)
    w_sum = 0.0
    mean_arr: np.ndarray | None = None
    m2_arr: np.ndarray | None = None

    for member, pred_path, w_raw in zip(
        ensemble.members, teacher_pred_paths, norm_weights.tolist(), strict=True
    ):
        w = float(w_raw)
        arr, rid_arr, _ = _load_profile_pred_array(pred_path)
        if canon_profile_ids is not None:
            assert canon_profile_set is not None
            if rid_arr is None:
                raise DistillError(
                    f"Windowed teacher eval_id={member.eval_id} output missing 'row_id'"
                )
            p_ids = _decode_str_list(rid_arr)
            if (
                len(p_ids) != len(canon_profile_ids)
                or len(set(p_ids)) != len(p_ids)
                or set(p_ids) != canon_profile_set
            ):
                raise DistillError(
                    f"Windowed teacher eval_id={member.eval_id} output 'row_id' mismatch"
                )
            if p_ids != canon_profile_ids:
                idx_by_id = {rid: i for i, rid in enumerate(p_ids)}
                order = np.asarray(
                    [idx_by_id[rid] for rid in canon_profile_ids], dtype=np.int64
                )
                arr = arr[order]
        if expected_shape is None:
            expected_shape = arr.shape
            mean_arr = np.zeros(expected_shape, dtype=np.float64)
            m2_arr = np.zeros(expected_shape, dtype=np.float64)
        elif arr.shape != expected_shape:
            raise DistillError(
                f"Teacher eval_id={member.eval_id} output shape {arr.shape} != "
                f"expected {expected_shape}"
            )
        assert mean_arr is not None and m2_arr is not None
        arr64 = arr.astype(np.float64, copy=False)
        w_sum_new = w_sum + w
        delta = arr64 - mean_arr
        mean_arr += (w / w_sum_new) * delta
        delta2 = arr64 - mean_arr
        m2_arr += w * delta * delta2
        w_sum = w_sum_new

    assert mean_arr is not None and m2_arr is not None
    if len(ensemble.members) < 2:
        std_arr = np.zeros_like(mean_arr, dtype=np.float64)
    else:
        denom = 1.0 - float(np.sum(norm_weights * norm_weights))
        var_est = (m2_arr / denom) if (math.isfinite(denom) and denom > 1e-12) else m2_arr
        std_arr = np.sqrt(np.maximum(var_est, 0.0))
    if clip_unit:
        mean_arr = np.clip(mean_arr, 0.0, 1.0)

    npz_payload: dict[str, np.ndarray] = {
        "teacher_mean": np.ascontiguousarray(mean_arr, dtype=np.float32),
        "teacher_std": np.ascontiguousarray(std_arr, dtype=np.float32),
    }
    if is_windowed and profile_row_id_arr is not None:
        npz_payload["row_id"] = profile_row_id_arr

    targets_path = output_dir / f"{output_prefix}.npz"
    _atomic_write_npz_readonly(targets_path, npz_payload, mode=0o444)
    n_rows = int(mean_arr.shape[0]) if is_windowed else int(mean_arr.shape[-1])
    profile_target_cols = (
        list(target_cols) if (target_cols is not None and len(target_cols) > 0) else ["profile"]
    )
    return targets_path, profile_target_cols, n_rows


def materialize_teacher_targets(
    *,
    source: Path | str,
    target_paths: LabPaths,
    target_policy: CampaignPolicy,
    target_prepared: PreparedSplitFiles,
    sandbox: SandboxBackend,
    weave_home: Path | None = None,
    max_members: int | None = None,
    eval_ids: Sequence[int] | None = None,
    backend: str = "local",
    gpu: str | None = None,
    separate_eval_vm: bool = False,
    allow_over_budget: bool = True,
    sandbox_sif: Path | None = None,
    predict_timeout_s: float = 1800.0,
    prefer_oof_train_preds: bool = False,
    parallel_workers: int | None = None,
    _preacquired_lock_path: Path | None = None,
) -> TeacherDistillManifest:
    """Run archived source teachers in Zone 3 / remote GPU on label-stripped public train."""
    validated_parallel = _validate_parallel_workers(parallel_workers)
    source_paths, ensemble = _resolve_source_lab_and_ensemble(
        source,
        target_paths=target_paths,
        weave_home=weave_home,
        max_members=max_members,
        eval_ids=eval_ids,
    )

    if ensemble.task_name != target_policy.task_name or (
        ensemble.task_name != target_prepared.task_name
    ):
        raise DistillError(
            f"Task mismatch for distillation: source ensemble task={ensemble.task_name!r}, "
            f"target policy task={target_policy.task_name!r}, "
            f"prepared task={target_prepared.task_name!r}"
        )

    manifests = _verify_ensemble_and_load_manifests(source_paths, ensemble)

    norm_weights = _normalize_weights([m.weight for m in ensemble.members])
    target_paths.scratch_dir.mkdir(parents=True, exist_ok=True)
    distill_scratch = target_paths.scratch_dir / f"distill_{uuid.uuid4().hex[:8]}"
    distill_scratch.mkdir(parents=True, exist_ok=True)
    os.chmod(distill_scratch, 0o700)

    public_train_dir = target_prepared.train_path.parent
    if os.path.islink(public_train_dir):
        raise SymlinkViolationError(f"Symlink disallowed at public_train_dir: {public_train_dir}")

    try:
        in_dir = distill_scratch / "in"
        in_entrypoint, scalar_row_ids, profile_row_id_arr, is_windowed = (
            _prepare_unlabeled_train_inputs(
                target_paths=target_paths,
                target_prepared=target_prepared,
                in_dir=in_dir,
            )
        )

        pred_ext = target_prepared.prediction_file_ext
        oof_paths_by_idx: dict[int, Path] = {}
        missing_indices: list[int] = list(range(len(ensemble.members)))
        if prefer_oof_train_preds:
            expected_profile_shape: tuple[int, ...] | None = None
            if (
                target_prepared.target_kind == TargetKind.PROFILE_1D
                and is_windowed
                and target_prepared.train_path.suffix.lower() == ".npz"
            ):
                with open_regular_nofollow(target_prepared.train_path) as handle, np.load(
                    handle, allow_pickle=False
                ) as zf:
                    if "targets" in zf.files:
                        expected_profile_shape = tuple(
                            int(dim) for dim in np.asarray(zf["targets"]).shape
                        )
            missing_indices = []
            for idx, (member, manifest) in enumerate(
                zip(ensemble.members, manifests, strict=True)
            ):
                oof_cand = _find_archived_oof_train_preds(manifest, pred_ext)
                if oof_cand is not None:
                    oof_paths_by_idx[idx] = _validate_archived_oof_train_preds(
                        oof_path=oof_cand,
                        eval_id=member.eval_id,
                        target_prepared=target_prepared,
                        scalar_row_ids=scalar_row_ids,
                        profile_row_id_arr=profile_row_id_arr,
                        is_windowed=is_windowed,
                        expected_profile_shape=expected_profile_shape,
                    )
                else:
                    missing_indices.append(idx)

        n_oof = len(oof_paths_by_idx)
        train_label_mode: Literal["in_sample", "oof_mixed", "oof"]
        if n_oof == len(ensemble.members):
            train_label_mode = "oof"
        elif n_oof > 0:
            train_label_mode = "oof_mixed"
        else:
            train_label_mode = "in_sample"

        inferred_by_idx: dict[int, Path] = {}
        if missing_indices:
            missing_members = [ensemble.members[i] for i in missing_indices]
            missing_manifests = [manifests[i] for i in missing_indices]
            norm_backend = backend.strip().lower() or "local"
            if norm_backend == "local":
                inferred_paths = _run_teachers_local(
                    source_paths=source_paths,
                    ensemble=ensemble,
                    manifests=missing_manifests,
                    in_dir=in_dir,
                    in_entrypoint=in_entrypoint,
                    pred_filename=f"train_preds{pred_ext}",
                    distill_scratch=distill_scratch,
                    sandbox=sandbox,
                    predict_timeout_s=predict_timeout_s,
                    members=missing_members,
                )
            else:
                inferred_paths = _run_teachers_remote(
                    source_paths=source_paths,
                    ensemble=ensemble,
                    manifests=missing_manifests,
                    suite_name="distill_train",
                    in_entrypoint=in_entrypoint,
                    in_dir=in_dir,
                    pred_ext=pred_ext,
                    distill_scratch=distill_scratch,
                    backend=norm_backend,
                    gpu=gpu,
                    separate_eval_vm=separate_eval_vm,
                    allow_over_budget=allow_over_budget,
                    sandbox=sandbox,
                    sandbox_sif=sandbox_sif,
                    predict_timeout_s=predict_timeout_s,
                    preacquired_lock_path=_preacquired_lock_path,
                    parallel_workers=validated_parallel,
                    members=missing_members,
                )
            for idx, pred_p in zip(missing_indices, inferred_paths, strict=True):
                inferred_by_idx[idx] = pred_p

        teacher_pred_paths = [
            oof_paths_by_idx[i] if i in oof_paths_by_idx else inferred_by_idx[i]
            for i in range(len(ensemble.members))
        ]

        # Clip unit interval for EPIC / unit-interval presets
        merged_cfg: dict[str, Any] = {}
        if isinstance(target_prepared.metadata.get("config"), Mapping):
            merged_cfg.update(dict(target_prepared.metadata["config"]))
        if target_policy.task_config:
            merged_cfg.update(dict(target_policy.task_config))
        clip_unit = bool(
            merged_cfg.get("preset") == "epic"
            or merged_cfg.get("require_unit_interval")
            or target_policy.primary_metric.startswith("epic.")
        )

        targets_path, resolved_target_cols, n_rows = _aggregate_and_write_teacher_targets(
            ensemble=ensemble,
            teacher_pred_paths=teacher_pred_paths,
            norm_weights=norm_weights,
            target_kind=target_prepared.target_kind,
            id_col=target_prepared.id_column,
            target_cols=target_prepared.target_columns,
            scalar_row_ids=scalar_row_ids,
            profile_row_id_arr=profile_row_id_arr,
            is_windowed=is_windowed,
            clip_unit=clip_unit,
            output_dir=public_train_dir,
            output_prefix="teacher_targets",
            split_label="public train split",
        )

        targets_sha256 = _sha256_file_nofollow(targets_path)
        distill_manifest = TeacherDistillManifest(
            schema_version=1,
            source_lab_id=ensemble.lab_id,
            source_ensemble_id=ensemble.ensemble_id,
            source_spec_sha256=ensemble.spec_sha256,
            task_name=target_prepared.task_name,
            n_teachers=len(ensemble.members),
            teacher_eval_ids=[m.eval_id for m in ensemble.members],
            teacher_weights=[float(w) for w in norm_weights.tolist()],
            target_columns=resolved_target_cols,
            targets_file=targets_path.name,
            targets_sha256=targets_sha256,
            train_label_mode=train_label_mode,
            n_rows=n_rows,
            created_at=datetime.now(UTC),
        )

        manifest_path = public_train_dir / "teacher_manifest.json"
        atomic_write_text(
            manifest_path,
            distill_manifest.model_dump_json(indent=2) + "\n",
            mode=0o444,
            anchor_root=public_train_dir,
        )
        _update_dataset_meta_if_present(
            public_train_dir,
            targets_file=targets_path.name,
            manifest_file=manifest_path.name,
        )
        return distill_manifest
    finally:
        shutil.rmtree(distill_scratch, ignore_errors=True)


def materialize_augmented_teacher_targets(
    *,
    source: Path | str,
    extra_inputs: Path | str,
    output_dir: Path,
    target_paths: LabPaths | None = None,
    target_policy: CampaignPolicy | None = None,
    target_prepared: PreparedSplitFiles | None = None,
    sandbox: SandboxBackend,
    weave_home: Path | None = None,
    max_members: int | None = None,
    eval_ids: Sequence[int] | None = None,
    backend: str = "local",
    gpu: str | None = None,
    separate_eval_vm: bool = False,
    allow_over_budget: bool = True,
    sandbox_sif: Path | None = None,
    predict_timeout_s: float = 1800.0,
    output_prefix: str = "teacher_aug_targets",
    parallel_workers: int | None = None,
    _preacquired_lock_path: Path | None = None,
) -> TeacherDistillManifest:
    """Run verified source teachers in Zone 3 / remote GPU on an augmented unlabeled sequence pool.

    Strict anti-leakage guarantees:
    - Rejects symlinks on `extra_inputs` and `output_dir`.
    - Rejects any `extra_inputs` inside `sealed_dir` or matching val/OOD paths.
    - Strips ALL target/label columns (scalar) or profile target keys (`.npz`/`.yaml`) into an
      isolated `0o700` scratch directory before mounting `:ro` into Zone 3.
    - Writes read-only `0o444` `<output_prefix>.parquet` (or `.npz`) and
      `<output_prefix>_manifest.json` inside `output_dir`, updating `dataset_meta.json` if present
      without clobbering `teacher_targets_file`.
    """
    validated_parallel = _validate_parallel_workers(parallel_workers)
    safe_prefix = _validate_output_prefix(output_prefix)
    if isinstance(extra_inputs, str) and not extra_inputs.strip():
        raise ValueError("extra_inputs must be a non-empty path")
    extra_path = Path(extra_inputs).expanduser()
    out_dir = Path(output_dir).expanduser()

    # Fail closed on symlinks in output_dir / extra_inputs before any heavy work
    _assert_output_dir_no_symlinks(out_dir)
    if os.path.islink(extra_path):
        raise SymlinkViolationError(f"Symlink disallowed at extra_inputs: {extra_path}")

    source_paths, ensemble = _resolve_source_lab_and_ensemble(
        source,
        target_paths=target_paths,
        weave_home=weave_home,
        max_members=max_members,
        eval_ids=eval_ids,
    )

    if target_policy is not None and ensemble.task_name != target_policy.task_name:
        raise DistillError(
            f"Task mismatch for augmented distillation: source ensemble task="
            f"{ensemble.task_name!r}, target policy task={target_policy.task_name!r}"
        )
    if target_prepared is not None and ensemble.task_name != target_prepared.task_name:
        raise DistillError(
            f"Task mismatch for augmented distillation: source ensemble task="
            f"{ensemble.task_name!r}, target prepared task={target_prepared.task_name!r}"
        )

    manifests = _verify_ensemble_and_load_manifests(source_paths, ensemble)

    source_policy, source_prepared = _load_optional_lab_metadata(source_paths, verify_policy=True)
    target_prepared_disk: PreparedSplitFiles | None = None
    if target_prepared is None and target_paths is not None:
        _, target_prepared_disk = _load_optional_lab_metadata(target_paths, verify_policy=True)

    # Reject writing outputs inside any sealed_dir (including cross-island source labs)
    sealed_dirs: list[Path] = [source_paths.sealed_dir]
    if target_paths is not None:
        sealed_dirs.append(target_paths.sealed_dir)
    extra_island_prepared: list[PreparedSplitFiles] = []
    seen_island_ids: set[str] = {ensemble.lab_id}
    for member in ensemble.members:
        m_lab_id, m_paths = _resolve_member_source_lab_paths(source_paths, ensemble, member)
        if m_lab_id not in seen_island_ids:
            seen_island_ids.add(m_lab_id)
            sealed_dirs.append(m_paths.sealed_dir)
            _, island_prep = _load_optional_lab_metadata(m_paths, verify_policy=True)
            if island_prep is not None:
                extra_island_prepared.append(island_prep)
    resolved_out_dir = out_dir.resolve()
    for sdir in sealed_dirs:
        resolved_sdir = sdir.expanduser().resolve()
        if resolved_out_dir == resolved_sdir or resolved_out_dir.is_relative_to(resolved_sdir):
            raise DistillError(
                f"Anti-leakage violation: output_dir {resolved_out_dir} resides inside "
                f"sealed_dir {resolved_sdir}"
            )

    anti_leakage_prepared: list[PreparedSplitFiles] = []
    for prep in (target_prepared, target_prepared_disk, source_prepared, *extra_island_prepared):
        if prep is not None:
            anti_leakage_prepared.append(prep)

    # Validate extra_inputs symlinks, regular-file type, and anti-leakage before allocating scratch
    assert_no_symlinks(extra_path)
    if not extra_path.is_file():
        raise DistillError(f"Augmented input path must be a regular file: {extra_path}")
    _assert_not_forbidden_input_path(
        extra_path,
        sealed_dirs=sealed_dirs,
        prepared_list=anti_leakage_prepared,
        context_label="extra_inputs",
    )

    schema_prepared: PreparedSplitFiles | None = target_prepared
    if (
        schema_prepared is None
        and target_prepared_disk is not None
        and target_prepared_disk.task_name == ensemble.task_name
    ):
        schema_prepared = target_prepared_disk
    if (
        schema_prepared is None
        and source_prepared is not None
        and source_prepared.task_name == ensemble.task_name
    ):
        schema_prepared = source_prepared

    if schema_prepared is not None:
        target_kind = schema_prepared.target_kind
        id_col = schema_prepared.id_column
        pred_ext = schema_prepared.prediction_file_ext
        known_target_cols: list[str] | None = list(schema_prepared.target_columns)
    else:
        task_spec = get_task(ensemble.task_name)
        target_kind = task_spec.target_kind
        id_col = "row_id"
        pred_ext = ".parquet" if target_kind == TargetKind.SCALAR else ".npz"
        known_target_cols = None

    strip_target_cols: list[str] = []
    for prep in anti_leakage_prepared:
        if prep.task_name == ensemble.task_name:
            strip_target_cols.extend(prep.target_columns)
    protected_feature_cols = (
        list(schema_prepared.feature_columns) if schema_prepared is not None else []
    )

    norm_weights = _normalize_weights([m.weight for m in ensemble.members])

    # Choose an isolated 0o700 scratch directory strictly outside /tmp when possible (bwrap safe)
    if target_paths is not None:
        scratch_parent = target_paths.scratch_dir
        scratch_prefix = "distill_aug_"
    else:
        cand_home = (
            weave_home.expanduser().resolve()
            if weave_home is not None
            else source_paths.global_leases_db.parent
        )
        home_in_tmp = cand_home.is_relative_to(Path("/tmp")) or cand_home.is_relative_to(
            Path("/var/tmp")
        )
        if not home_in_tmp:
            scratch_parent = cand_home / "scratch"
            scratch_prefix = "distill_aug_"
        else:
            scratch_parent = resolved_out_dir
            scratch_prefix = ".distill_aug_"

    if scratch_parent == resolved_out_dir:
        fd_out = open_dir_nofollow(out_dir, create=True)
        os.close(fd_out)
    else:
        scratch_parent.mkdir(parents=True, exist_ok=True)
    distill_scratch = scratch_parent / f"{scratch_prefix}{uuid.uuid4().hex[:8]}"
    distill_scratch.mkdir(parents=True, exist_ok=True)
    os.chmod(distill_scratch, 0o700)

    try:
        in_dir = distill_scratch / "in"
        in_entrypoint, scalar_row_ids, profile_row_id_arr, is_windowed = (
            _prepare_unlabeled_augmented_inputs(
                extra_inputs=extra_path,
                target_kind=target_kind,
                id_column=id_col,
                strip_target_columns=strip_target_cols,
                protected_feature_columns=protected_feature_cols,
                sealed_dirs=sealed_dirs,
                prepared_list=anti_leakage_prepared,
                in_dir=in_dir,
            )
        )

        merged_cfg: dict[str, Any] = {}
        if source_prepared is not None and isinstance(
            source_prepared.metadata.get("config"), Mapping
        ):
            merged_cfg.update(dict(source_prepared.metadata["config"]))
        if source_policy is not None and source_policy.task_config:
            merged_cfg.update(dict(source_policy.task_config))
        if target_prepared is not None and isinstance(
            target_prepared.metadata.get("config"), Mapping
        ):
            merged_cfg.update(dict(target_prepared.metadata["config"]))
        if target_policy is not None and target_policy.task_config:
            merged_cfg.update(dict(target_policy.task_config))

        # Resolve strictest configured homology_threshold across target/source policies
        hom_candidates: list[float] = []
        for pol in (target_policy, source_policy):
            if pol is not None:
                hom_candidates.append(float(pol.homology_threshold))
        raw_cfg_hom = merged_cfg.get("homology_threshold")
        if (
            isinstance(raw_cfg_hom, (int, float))
            and not isinstance(raw_cfg_hom, bool)
            and 0.0 < float(raw_cfg_hom) <= 1.0
        ):
            hom_candidates.append(float(raw_cfg_hom))
        eff_homology_threshold = min(hom_candidates) if hom_candidates else 0.5

        # Content-level fail-closed leakage check against sealed val/test/OOD BEFORE inference
        _audit_augmented_inputs_no_leakage(
            task_name=ensemble.task_name,
            target_kind=target_kind,
            is_windowed=is_windowed,
            in_entrypoint=in_entrypoint,
            prepared_list=anti_leakage_prepared,
            task_config=merged_cfg,
            homology_threshold=eff_homology_threshold,
            audit_scratch=distill_scratch / "audit",
        )

        norm_backend = backend.strip().lower() or "local"
        if norm_backend == "local":
            teacher_pred_paths = _run_teachers_local(
                source_paths=source_paths,
                ensemble=ensemble,
                manifests=manifests,
                in_dir=in_dir,
                in_entrypoint=in_entrypoint,
                pred_filename=f"aug_preds{pred_ext}",
                distill_scratch=distill_scratch,
                sandbox=sandbox,
                predict_timeout_s=predict_timeout_s,
            )
        else:
            teacher_pred_paths = _run_teachers_remote(
                source_paths=source_paths,
                ensemble=ensemble,
                manifests=manifests,
                suite_name="distill_aug",
                in_entrypoint=in_entrypoint,
                in_dir=in_dir,
                pred_ext=pred_ext,
                distill_scratch=distill_scratch,
                backend=norm_backend,
                gpu=gpu,
                separate_eval_vm=separate_eval_vm,
                allow_over_budget=allow_over_budget,
                sandbox=sandbox,
                sandbox_sif=sandbox_sif,
                predict_timeout_s=predict_timeout_s,
                preacquired_lock_path=_preacquired_lock_path,
                parallel_workers=validated_parallel,
            )

        eff_primary_metric = (
            target_policy.primary_metric
            if target_policy is not None
            else ensemble.primary_metric
        )
        clip_unit = bool(
            merged_cfg.get("preset") == "epic"
            or merged_cfg.get("require_unit_interval")
            or eff_primary_metric.startswith("epic.")
        )

        # Ensure output_dir exists safely via O_NOFOLLOW right before atomic writes
        fd_out = open_dir_nofollow(out_dir, create=True)
        os.close(fd_out)

        targets_path, resolved_target_cols, n_rows = _aggregate_and_write_teacher_targets(
            ensemble=ensemble,
            teacher_pred_paths=teacher_pred_paths,
            norm_weights=norm_weights,
            target_kind=target_kind,
            id_col=id_col,
            target_cols=known_target_cols,
            scalar_row_ids=scalar_row_ids,
            profile_row_id_arr=profile_row_id_arr,
            is_windowed=is_windowed,
            clip_unit=clip_unit,
            output_dir=out_dir,
            output_prefix=safe_prefix,
            split_label="augmented input pool",
        )
        staged_inputs_file, staged_inputs_sha256 = _stage_unlabeled_augmented_inputs_readonly(
            in_dir=in_dir,
            in_entrypoint=in_entrypoint,
            target_kind=target_kind,
            is_windowed=is_windowed,
            output_dir=out_dir,
            output_prefix=safe_prefix,
        )

        targets_sha256 = _sha256_file_nofollow(targets_path)
        distill_manifest = TeacherDistillManifest(
            schema_version=1,
            source_lab_id=ensemble.lab_id,
            source_ensemble_id=ensemble.ensemble_id,
            source_spec_sha256=ensemble.spec_sha256,
            task_name=ensemble.task_name,
            n_teachers=len(ensemble.members),
            teacher_eval_ids=[m.eval_id for m in ensemble.members],
            teacher_weights=[float(w) for w in norm_weights.tolist()],
            target_columns=resolved_target_cols,
            targets_file=targets_path.name,
            targets_sha256=targets_sha256,
            inputs_file=staged_inputs_file,
            inputs_sha256=staged_inputs_sha256,
            n_rows=n_rows,
            created_at=datetime.now(UTC),
        )

        manifest_path = out_dir / f"{safe_prefix}_manifest.json"
        atomic_write_text(
            manifest_path,
            distill_manifest.model_dump_json(indent=2) + "\n",
            mode=0o444,
            anchor_root=out_dir,
        )
        _update_dataset_meta_if_present(
            out_dir,
            targets_file=targets_path.name,
            manifest_file=manifest_path.name,
            targets_key="teacher_aug_targets_file",
            manifest_key="teacher_aug_manifest_file",
            inputs_file=staged_inputs_file,
            inputs_key="teacher_aug_inputs_file",
            pool_list_key="teacher_aug_pools",
        )
        return distill_manifest
    finally:
        shutil.rmtree(distill_scratch, ignore_errors=True)


__all__ = [
    "DistillError",
    "TeacherDistillManifest",
    "load_teacher_manifest",
    "materialize_augmented_teacher_targets",
    "materialize_teacher_targets",
]
