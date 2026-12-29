"""Stage 2 Teacher -> Student distillation target materialization inside Zone 3."""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import stat
import sys
import tempfile
import uuid
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from pydantic import BaseModel, ConfigDict, Field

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
from weave.lab.grader import load_verified_archive_manifest
from weave.lab.workspace import EvalArchiveManifest
from weave.paths import (
    LabPaths,
    SymlinkViolationError,
    assert_contained_within,
    assert_no_symlinks,
    atomic_replace_file_nofollow,
    atomic_write_text,
    copy_tree_nofollow,
    default_weave_home,
)
from weave.sandbox import MountSpec, SandboxBackend, SandboxSpec
from weave.tasks.base import PreparedSplitFiles, open_regular_nofollow
from weave.types import CampaignPolicy, TargetKind

_STRIPPED_PROFILE_NPZ_KEYS: frozenset[str] = frozenset(
    {"targets", "mask1", "mask2", "srna_control", "rep1", "rep2"}
)
_STRIPPED_PROFILE_YAML_KEYS: frozenset[str] = frozenset(
    {"targets", "mask1", "mask2", "srna_control", "rep1", "rep2"}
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


def _resolve_source_lab_and_ensemble(
    source: Path | str,
    *,
    target_paths: LabPaths,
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

    inferred_weave_home = weave_home
    if inferred_weave_home is None:
        candidate_home = target_paths.global_leases_db.parent
        inferred_weave_home = candidate_home if candidate_home.is_dir() else default_weave_home()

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
            source_paths = LabPaths(resolved_cand.parent.parent, weave_home=inferred_weave_home)
        else:
            # Infer source lab root from member archive_dir (<lab_home>/archive/eval_NNNN)
            first_arch = Path(spec.members[0].archive_dir).expanduser()
            if (
                first_arch.parent.name == "archive"
                and (first_arch.parent.parent / "policy.json").is_file()
            ):
                source_paths = LabPaths(
                    first_arch.parent.parent, weave_home=inferred_weave_home
                )
        if source_paths is None:
            source_paths = LabPaths.for_lab(spec.lab_id, weave_home=inferred_weave_home)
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
        source_paths = LabPaths(cand, weave_home=inferred_weave_home)
    else:
        # Case 3: Lab ID string under weave_home/labs/<lab_id>
        if "/" in raw_str or "\\" in raw_str:
            raise FileNotFoundError(f"Distillation source path not found: {cand}")
        source_paths = LabPaths.for_lab(raw_str, weave_home=inferred_weave_home)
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


def _update_dataset_meta_if_present(
    public_train_dir: Path,
    *,
    targets_file: str,
    manifest_file: str,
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
    meta_obj["teacher_targets_file"] = targets_file
    meta_obj["teacher_manifest_file"] = manifest_file
    atomic_write_text(
        meta_path,
        json.dumps(meta_obj, indent=2, sort_keys=True) + "\n",
        mode=existing_mode,
        anchor_root=public_train_dir,
    )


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
) -> TeacherDistillManifest:
    """Run archived source teachers in Zone 3 / remote GPU on label-stripped public train."""
    source_paths, ensemble = _resolve_source_lab_and_ensemble(
        source,
        target_paths=target_paths,
        weave_home=weave_home,
        max_members=max_members,
        eval_ids=eval_ids,
    )

    if ensemble.compute_spec_sha256() != ensemble.spec_sha256:
        raise DistillError(
            f"Source ensemble {ensemble.ensemble_id!r} failed spec_sha256 verification"
        )
    if ensemble.task_name != target_policy.task_name or (
        ensemble.task_name != target_prepared.task_name
    ):
        raise DistillError(
            f"Task mismatch for distillation: source ensemble task={ensemble.task_name!r}, "
            f"target policy task={target_policy.task_name!r}, "
            f"prepared task={target_prepared.task_name!r}"
        )

    # Verify every teacher archive manifest upfront before running Zone 3 inference
    manifests: list[EvalArchiveManifest] = []
    for member in ensemble.members:
        manifest = load_verified_archive_manifest(source_paths, member.eval_id)
        if (
            member.code_tree_sha256 is not None
            and manifest.code_tree_sha256 != member.code_tree_sha256
        ):
            raise DistillError(
                f"Teacher eval_id={member.eval_id} code_tree_sha256 mismatch: "
                f"archive={manifest.code_tree_sha256} != spec={member.code_tree_sha256}"
            )
        if (
            member.checkpoint_sha256 is not None
            and manifest.checkpoint_sha256 is not None
            and manifest.checkpoint_sha256 != member.checkpoint_sha256
        ):
            raise DistillError(
                f"Teacher eval_id={member.eval_id} checkpoint_sha256 mismatch: "
                f"archive={manifest.checkpoint_sha256} != spec={member.checkpoint_sha256}"
            )
        manifests.append(manifest)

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
        teacher_pred_paths: list[Path] = []
        norm_backend = backend.strip().lower() or "local"
        if norm_backend == "local":
            for idx, (member, manifest) in enumerate(
                zip(ensemble.members, manifests, strict=True)
            ):
                t_scratch = distill_scratch / f"teacher_{idx:02d}_eval_{member.eval_id:04d}"
                out_file = t_scratch / "out" / f"train_preds{pred_ext}"
                cand_env_wt: Path | None = None
                if member.branch_id is not None:
                    b_wt = source_paths.branch_worktree_dir(member.branch_id)
                    if b_wt.is_dir() and not os.path.islink(b_wt):
                        cand_env_wt = b_wt
                if (
                    cand_env_wt is None
                    and source_paths.worktree_dir.is_dir()
                    and not os.path.islink(source_paths.worktree_dir)
                ):
                    cand_env_wt = source_paths.worktree_dir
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
        else:
            from weave.lab.engine import LabDaemon

            source_daemon = LabDaemon(
                source_paths,
                sandbox=sandbox,
                sandbox_sif=sandbox_sif,
            )
            with source_daemon:
                source_daemon.verify_integrity()
                target_pool, primary_gpu = (
                    source_daemon.grader._validate_sealed_test_backend_and_gpu(
                        backend=norm_backend,
                        gpu=gpu,
                        gpu_pool=None,
                    )
                )
                for idx, (member, manifest) in enumerate(
                    zip(ensemble.members, manifests, strict=True)
                ):
                    t_scratch = distill_scratch / f"teacher_{idx:02d}_eval_{member.eval_id:04d}"
                    preds_map, _, _ = source_daemon.grader._replay_manifest_on_suites(
                        manifest=manifest,
                        suite_inputs=[("distill_train", in_entrypoint, in_dir)],
                        pred_ext=pred_ext,
                        replay_scratch=t_scratch,
                        backend=norm_backend,
                        primary_gpu=primary_gpu,
                        target_pool=target_pool,
                        acquire_timeout_s=predict_timeout_s,
                        separate_eval_vm=separate_eval_vm,
                        allow_over_budget=allow_over_budget,
                        stop_event=None,
                        on_wait_event=None,
                    )
                    teacher_pred_paths.append(preds_map["distill_train"])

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

        target_cols = list(target_prepared.target_columns)
        if target_prepared.target_kind == TargetKind.SCALAR:
            assert scalar_row_ids is not None
            id_col = target_prepared.id_column
            canon_set = set(scalar_row_ids)
            teacher_arrays: list[np.ndarray] = []

            for member, pred_path in zip(ensemble.members, teacher_pred_paths, strict=True):
                pdf = _read_tabular_nofollow(pred_path)
                if id_col not in pdf.columns:
                    raise DistillError(
                        f"Teacher eval_id={member.eval_id} output missing ID column {id_col!r}"
                    )
                missing_cols = [c for c in target_cols if c not in pdf.columns]
                if missing_cols:
                    raise DistillError(
                        f"Teacher eval_id={member.eval_id} output missing target column(s) "
                        f"{missing_cols}"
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
                        "public train split"
                    )
                if p_ids == scalar_row_ids:
                    arr = pdf[target_cols].to_numpy(dtype=np.float64)
                else:
                    indexed = pdf.assign(_weave_id=p_ids).set_index("_weave_id")
                    arr = indexed.loc[scalar_row_ids, target_cols].to_numpy(dtype=np.float64)
                if not bool(np.all(np.isfinite(arr))):
                    raise DistillError(
                        f"Teacher eval_id={member.eval_id} produced non-finite predictions"
                    )
                teacher_arrays.append(arr)

            mean_2d, std_2d = _weighted_mean_and_epistemic_std(teacher_arrays, norm_weights)
            if clip_unit:
                mean_2d = np.clip(mean_2d, 0.0, 1.0)

            out_data: dict[str, Any] = {id_col: scalar_row_ids}
            for j, col in enumerate(target_cols):
                out_data[f"{col}__teacher_mean"] = mean_2d[:, j]
                out_data[f"{col}__teacher_std"] = std_2d[:, j]

            targets_path = public_train_dir / "teacher_targets.parquet"
            _atomic_write_parquet(pd.DataFrame(out_data), targets_path, mode=0o444)
            n_rows = len(scalar_row_ids)
        else:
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
                var_est = (
                    (m2_arr / denom) if (math.isfinite(denom) and denom > 1e-12) else m2_arr
                )
                std_arr = np.sqrt(np.maximum(var_est, 0.0))
            if clip_unit:
                mean_arr = np.clip(mean_arr, 0.0, 1.0)

            npz_payload: dict[str, np.ndarray] = {
                "teacher_mean": np.ascontiguousarray(mean_arr, dtype=np.float32),
                "teacher_std": np.ascontiguousarray(std_arr, dtype=np.float32),
            }
            if is_windowed and profile_row_id_arr is not None:
                npz_payload["row_id"] = profile_row_id_arr

            targets_path = public_train_dir / "teacher_targets.npz"
            _atomic_write_npz_readonly(targets_path, npz_payload, mode=0o444)
            n_rows = int(mean_arr.shape[0]) if is_windowed else int(mean_arr.shape[-1])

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
            target_columns=target_cols,
            targets_file=targets_path.name,
            targets_sha256=targets_sha256,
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


__all__ = [
    "DistillError",
    "TeacherDistillManifest",
    "load_teacher_manifest",
    "materialize_teacher_targets",
]
