"""Tests for v0.3.0 parallel cluster replay fan-out, cross-island replay, and OOF distillation."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from pydantic import Field

import weave
import weave.lab._grade_worker as grade_worker
import weave.lab.ensemble as ensemble_mod
import weave.lab.grader as grader_mod
from weave.connectors.base import (
    CapacityQuote,
    ConnectorCancelledError,
    HeartbeatStatus,
    JobRef,
    JobSpec,
    JobState,
    JobStatus,
    StageManifest,
    VerifiedManifest,
    WorkerHandle,
)
from weave.lab.db import GlobalLeaseDB, LabDB
from weave.lab.distill import (
    DistillError,
    TeacherDistillManifest,
    load_teacher_manifest,
    materialize_augmented_teacher_targets,
    materialize_teacher_targets,
)
from weave.lab.ensemble import (
    EnsembleError,
    EnsembleMemberSpec,
    EnsembleSpec,
    build_diversity_ensemble,
    build_multi_lab_diversity_ensemble,
)
from weave.lab.grader import (
    BlindedGrader,
    GraderError,
    PredictionExecutionError,
    load_verified_archive_manifest,
)
from weave.lab.leases import LeaseManager
from weave.lab.ledger import LedgerStore
from weave.lab.workspace import EvalArchiveManifest, WorkspaceManager
from weave.paths import (
    LabPaths,
    PathContainmentError,
    SymlinkViolationError,
    atomic_write_text,
    hash_directory_tree,
)
from weave.sandbox import BwrapSandbox
from weave.tasks.base import DatasetBundle, PreparedSplitFiles
from weave.tasks.seq2function import TASK as SEQ2FUNC_TASK
from weave.types import (
    CampaignPolicy,
    EgressProfile,
    EvalReceipt,
    FeedbackMode,
    LeaseState,
    ResourceSpec,
    canonical_json,
)

_BWRAP_AVAILABLE = BwrapSandbox(use_cgroups=False).is_available()
_WORKTREE_GRADE_WORKER_SCRIPT = Path(grade_worker.__file__).resolve()


def _isolated_python_matches_worktree() -> bool:
    proc = subprocess.run(
        [sys.executable, "-I", "-c", "import weave; print(weave.__file__)"],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        return False
    return Path(proc.stdout.strip()).resolve() == Path(weave.__file__).resolve()


_ISOLATED_MATCHES_WORKTREE = _isolated_python_matches_worktree()


def _run_worktree_grade_worker_isolated(
    payload: dict[str, Any],
    scratch_root: Path,
    *,
    cwd: Path,
) -> dict[str, Any]:
    req_path = scratch_root / f"wt_grade_req_{uuid.uuid4().hex[:8]}.json"
    out_path = scratch_root / f"wt_grade_out_{uuid.uuid4().hex[:8]}.json"
    atomic_write_text(req_path, canonical_json(payload) + "\n", mode=0o600)
    proc = subprocess.run(
        [
            sys.executable,
            "-I",
            str(_WORKTREE_GRADE_WORKER_SCRIPT),
            "--request",
            str(req_path),
            "--output",
            str(out_path),
        ],
        cwd=str(cwd),
        env={"PATH": os.environ.get("PATH", "")},
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        check=False,
    )
    result_data: dict[str, Any] | None = None
    if out_path.is_file() and not os.path.islink(out_path):
        parsed = json.loads(out_path.read_text(encoding="utf-8"))
        if isinstance(parsed, dict):
            result_data = parsed
    if proc.returncode != 0 or result_data is None or not result_data.get("ok"):
        err_type = str(result_data.get("error_type", "")) if result_data else ""
        err_msg = (
            str(result_data.get("error", ""))
            if result_data and result_data.get("error")
            else (proc.stderr.strip() or proc.stdout.strip() or f"rc={proc.returncode}")
        )
        if err_type == "SymlinkViolationError":
            raise SymlinkViolationError(err_msg)
        raise GraderError(
            f"Isolated host scorer failed ({err_type or proc.returncode}): {err_msg}"
        )
    if result_data.get("isolated") is not True:
        raise GraderError("Host scorer did not confirm Python isolated mode (-I)")
    return result_data


def _spy_grade_worker(
    monkeypatch: pytest.MonkeyPatch,
    grader: BlindedGrader,
) -> list[dict[str, Any]]:
    recorded: list[dict[str, Any]] = []
    real_invoke = grader._invoke_grade_worker

    def _wrapped(payload: dict[str, Any], scratch_root: Path) -> dict[str, Any]:
        recorded.append(dict(payload))
        if _ISOLATED_MATCHES_WORKTREE:
            return real_invoke(payload, scratch_root)
        return _run_worktree_grade_worker_isolated(
            payload, scratch_root, cwd=grader.paths.lab_home
        )

    monkeypatch.setattr(grader, "_invoke_grade_worker", _wrapped)
    return recorded


class _CrossIslandMemberSpec(EnsembleMemberSpec):
    """Test subclass exposing v0.3.0 optional `source_lab_id` without editing `ensemble.py`."""

    source_lab_id: str | None = None


class _CrossIslandEnsembleSpec(EnsembleSpec):
    """Test subclass exposing v0.3.0 optional cross-island metadata fields."""

    members: list[_CrossIslandMemberSpec]  # type: ignore[assignment]
    best_single_source_lab_id: str | None = None
    source_lab_ids: list[str] = Field(default_factory=list)


_LINEAR_PREDICT_PY = """from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    cfg = json.loads((args.checkpoint / "model.json").read_text(encoding="utf-8"))
    df = pd.read_parquet(args.input)
    if "y" in df.columns or "target" in df.columns:
        raise RuntimeError("LEAKAGE: target column present in predict.py input!")

    w_gc = float(cfg["w_gc"])
    w_aa = float(cfg["w_aa"])
    w_cg = float(cfg["w_cg"])
    bias = float(cfg.get("bias", 0.0))

    preds: list[float] = []
    for seq in df["sequence"].tolist():
        s = str(seq)
        n = float(len(s))
        gc = (s.count("G") + s.count("C")) / n
        aa = s.count("AA") / n
        cg = s.count("CG") / n
        preds.append(w_gc * gc + w_aa * aa + w_cg * cg + bias)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    out_df = pd.DataFrame(
        {"row_id": df["row_id"].tolist(), "y": np.asarray(preds, dtype=np.float64)}
    )
    out_df.to_parquet(args.output, index=False)


if __name__ == "__main__":
    main()
"""


def _build_three_signal_df(n_rows: int, *, seed: int, prefix: str) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    alphabet = np.array(list("ACGT"))
    seqs: list[str] = []
    ys: list[float] = []
    for _ in range(n_rows):
        seq = "".join(rng.choice(alphabet, size=36).tolist())
        n = float(len(seq))
        gc = (seq.count("G") + seq.count("C")) / n
        aa = seq.count("AA") / n
        cg = seq.count("CG") / n
        ys.append(float(3.0 * gc + 4.0 * aa - 2.0 * cg))
        seqs.append(seq)
    return pd.DataFrame(
        {
            "row_id": [f"{prefix}_{i:04d}" for i in range(n_rows)],
            "sequence": seqs,
            "feat_id": [f"{prefix}_f_{i % 10:02d}" for i in range(n_rows)],
            "y": ys,
        }
    )


def _write_policy(paths: LabPaths, policy: CampaignPolicy) -> None:
    paths.ensure_dirs()
    atomic_write_text(paths.policy_path, policy.model_dump_json(indent=2) + "\n", mode=0o600)
    atomic_write_text(
        paths.policy_sha256_path,
        f"{policy.canonical_sha256()}  policy.json\n",
        mode=0o600,
    )


@dataclass
class _MockClusterReplayConnector:
    """Thread-safe mock cluster connector with configurable `supports_parallel_replay`."""

    remote_root: Path
    backend_name: str = "slurm"
    supports_parallel_replay: bool = True
    submit_barrier: threading.Barrier | None = None
    fail_on_eval_tag: str | None = None
    hold_eval_tags: set[str] = field(default_factory=set)
    available_budget: float = 500.0
    burn_rate_per_hr: float = 0.0
    _lock: threading.RLock = field(default_factory=threading.RLock)
    provisioned_leases: list[str] = field(default_factory=list)
    terminated_leases: list[str] = field(default_factory=list)
    cleaned_pgid_leases: list[str] = field(default_factory=list)
    prepared_eval_dirs: list[tuple[str, str]] = field(default_factory=list)
    removed_eval_dirs: list[tuple[str, str]] = field(default_factory=list)
    submitted_jobs: list[JobSpec] = field(default_factory=list)
    staged_remote_paths: list[str] = field(default_factory=list)
    max_concurrent_leases: int = 0
    max_concurrent_submits: int = 0
    _active_submits: int = 0
    _handles: dict[str, WorkerHandle] = field(default_factory=dict)
    _jobs: dict[str, JobStatus] = field(default_factory=dict)
    _job_logs: dict[str, bytes] = field(default_factory=dict)
    _jobs_by_lease: dict[str, list[str]] = field(default_factory=dict)

    @property
    def name(self) -> str:
        return self.backend_name

    def _map_remote(self, remote_path: str) -> Path:
        return self.remote_root / remote_path.lstrip("/")

    def probe(self, spec: ResourceSpec) -> CapacityQuote:
        return CapacityQuote(
            backend=self.backend_name,
            available=True,
            gpu_shape=spec.gpu,
            estimated_burn_rate_per_hr=self.burn_rate_per_hr,
            available_budget=self.available_budget,
            budget_unit="ccu",
        )

    def provision(
        self,
        spec: ResourceSpec,
        *,
        lease_id: str,
        hard_ttl_s: int = 43200,
        idle_reap_s: int = 900,
    ) -> WorkerHandle:
        _ = (hard_ttl_s, idle_reap_s)
        work_dir = f"/cluster/{lease_id}/workspace"
        handle = WorkerHandle(
            lease_id=lease_id,
            backend=self.backend_name,
            worker_ref=f"{self.backend_name}-slot-{lease_id}",
            gpu_shape=spec.gpu,
            work_dir=work_dir,
            burn_rate_per_hr=self.burn_rate_per_hr,
        )
        self._map_remote(work_dir).mkdir(parents=True, exist_ok=True)
        with self._lock:
            self.provisioned_leases.append(lease_id)
            self._handles[lease_id] = handle
            if len(self._handles) > self.max_concurrent_leases:
                self.max_concurrent_leases = len(self._handles)
        return handle

    def clean_remote_pgids(self, handle: WorkerHandle) -> int:
        with self._lock:
            self.cleaned_pgid_leases.append(handle.lease_id)
            for jid in self._jobs_by_lease.get(handle.lease_id, []):
                st = self._jobs.get(jid)
                if st is not None and st.state == JobState.RUNNING:
                    self._jobs[jid] = JobStatus(
                        job_id=jid,
                        state=JobState.CANCELLED,
                        exit_code=-15,
                        error="cancelled via clean_remote_pgids",
                    )
        return 1

    def prepare_isolated_eval_dir(self, handle: WorkerHandle, eval_id: int | str) -> str:
        remote_dir = f"/cluster/{handle.lease_id}/evals/eval_{eval_id}_{uuid.uuid4().hex[:6]}"
        self._map_remote(remote_dir).mkdir(parents=True, exist_ok=True)
        with self._lock:
            self.prepared_eval_dirs.append((handle.lease_id, remote_dir))
        return remote_dir

    def remove_remote_dir(self, handle: WorkerHandle, remote_dir: str) -> None:
        with self._lock:
            self.removed_eval_dirs.append((handle.lease_id, remote_dir))
        mapped = self._map_remote(remote_dir)
        if mapped.exists():
            shutil.rmtree(mapped, ignore_errors=True)

    def stage_in(
        self,
        handle: WorkerHandle,
        local_src: Path,
        remote_dst: str,
        *,
        cache_sha256: str | None = None,
        exclude_dirs: frozenset[str] = frozenset(),
    ) -> StageManifest:
        _ = (handle, cache_sha256, exclude_dirs)
        with self._lock:
            self.staged_remote_paths.append(remote_dst)
        dst = self._map_remote(remote_dst)
        if local_src.is_file():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(local_src, dst)
            sha = hashlib.sha256(local_src.read_bytes()).hexdigest()
            return StageManifest(
                remote_path=remote_dst,
                local_path=local_src,
                sha256=sha,
                total_bytes=local_src.stat().st_size,
                file_count=1,
            )
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(local_src, dst)
        return StageManifest(
            remote_path=remote_dst,
            local_path=local_src,
            sha256=hash_directory_tree(dst),
            total_bytes=1024,
            file_count=sum(1 for p in dst.rglob("*") if p.is_file()),
        )

    def submit(self, handle: WorkerHandle, job: JobSpec) -> JobRef:
        with self._lock:
            self.submitted_jobs.append(job)
            self._active_submits += 1
            if self._active_submits > self.max_concurrent_submits:
                self.max_concurrent_submits = self._active_submits
            self._jobs_by_lease.setdefault(handle.lease_id, []).append(job.job_id)

        try:
            if self.submit_barrier is not None:
                self.submit_barrier.wait()

            ref = JobRef(
                job_id=job.job_id,
                lease_id=handle.lease_id,
                backend=self.backend_name,
                worker_ref=handle.worker_ref,
                work_dir=handle.work_dir,
            )

            if self.fail_on_eval_tag and self.fail_on_eval_tag in job.job_id:
                with self._lock:
                    self._jobs[job.job_id] = JobStatus(
                        job_id=job.job_id,
                        state=JobState.FAILED,
                        exit_code=1,
                        error=f"simulated failure on {self.fail_on_eval_tag}",
                    )
                    self._job_logs[job.job_id] = b"simulated failure\n"
                return ref

            if any(tag in job.job_id for tag in self.hold_eval_tags):
                with self._lock:
                    self._jobs[job.job_id] = JobStatus(
                        job_id=job.job_id,
                        state=JobState.RUNNING,
                    )
                    self._job_logs[job.job_id] = b"running...\n"
                return ref

            mapped_cmd: list[str] = []
            for idx, tok in enumerate(job.cmd):
                if idx == 0 and tok in {"python", "python3"}:
                    mapped_cmd.append(sys.executable)
                elif tok.startswith("/cluster/"):
                    mapped_cmd.append(str(self._map_remote(tok)))
                else:
                    mapped_cmd.append(tok)
            mapped_cwd = (
                self._map_remote(job.cwd)
                if job.cwd.startswith("/cluster/")
                else Path(job.cwd)
            )
            proc = subprocess.run(
                mapped_cmd,
                cwd=str(mapped_cwd),
                capture_output=True,
                check=False,
            )
            with self._lock:
                self._job_logs[job.job_id] = proc.stdout + proc.stderr
                if proc.returncode == 0:
                    self._jobs[job.job_id] = JobStatus(
                        job_id=job.job_id, state=JobState.SUCCEEDED, exit_code=0
                    )
                else:
                    self._jobs[job.job_id] = JobStatus(
                        job_id=job.job_id,
                        state=JobState.FAILED,
                        exit_code=proc.returncode,
                        error=proc.stderr.decode("utf-8", errors="replace"),
                    )
            return ref
        finally:
            with self._lock:
                self._active_submits -= 1

    def poll(self, ref: JobRef) -> JobStatus:
        with self._lock:
            return self._jobs[ref.job_id]

    def tail_logs(
        self, ref: JobRef, *, offset: int = 0, max_bytes: int = 65536
    ) -> tuple[bytes, int]:
        with self._lock:
            raw = self._job_logs.get(ref.job_id, b"")
        chunk = raw[offset : offset + max_bytes]
        return chunk, offset + len(chunk)

    def stage_out(
        self, handle: WorkerHandle, remote_src: str, local_dst: Path
    ) -> VerifiedManifest:
        _ = handle
        src = self._map_remote(remote_src)
        local_dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, local_dst)
        return VerifiedManifest(
            remote_path=remote_src,
            local_path=local_dst,
            sha256=hashlib.sha256(local_dst.read_bytes()).hexdigest(),
            total_bytes=local_dst.stat().st_size,
            file_count=1,
            verified=True,
        )

    def heartbeat(self, handle: WorkerHandle) -> HeartbeatStatus:
        with self._lock:
            alive = handle.lease_id in self._handles
        return HeartbeatStatus(
            lease_id=handle.lease_id,
            alive=alive,
            gpu_shape=handle.gpu_shape,
            burn_rate_per_hr=handle.burn_rate_per_hr,
        )

    def terminate(self, handle: WorkerHandle) -> None:
        with self._lock:
            self.terminated_leases.append(handle.lease_id)
            self._handles.pop(handle.lease_id, None)

    def list_leases(self) -> list[WorkerHandle]:
        with self._lock:
            return list(self._handles.values())


@dataclass
class _ClusterLabFixture:
    paths: LabPaths
    policy: CampaignPolicy
    prepared: PreparedSplitFiles
    grader: BlindedGrader
    connectors: dict[str, _MockClusterReplayConnector]
    db: LabDB
    global_db: GlobalLeaseDB
    lease_manager: LeaseManager
    member_specs: dict[int, EnsembleMemberSpec]
    manifests: dict[int, EvalArchiveManifest]

    def close(self) -> None:
        self.lease_manager.release_lab_leases()
        self.db.close()
        self.global_db.close()


def _create_cluster_lab_fixture(
    base_dir: Path,
    *,
    lab_id: str,
    model_cfgs: list[dict[str, float]],
    weave_home: Path | None = None,
    connectors: dict[str, _MockClusterReplayConnector] | None = None,
    shared_raw_dir: Path | None = None,
    seed: int = 101,
) -> _ClusterLabFixture:
    eff_weave_home = weave_home or (base_dir / ".weave")
    paths = LabPaths.for_lab(lab_id, weave_home=eff_weave_home)
    paths.ensure_dirs(create_worktree=True)

    if shared_raw_dir is not None:
        raw_dir = shared_raw_dir
    else:
        raw_dir = base_dir / f"raw_{lab_id}"
        raw_dir.mkdir(parents=True, exist_ok=True)
        _build_three_signal_df(48, seed=seed, prefix="tr").to_parquet(
            raw_dir / "train.parquet", index=False
        )
        _build_three_signal_df(48, seed=seed + 1, prefix="va").to_parquet(
            raw_dir / "val.parquet", index=False
        )
        _build_three_signal_df(48, seed=seed + 2, prefix="te").to_parquet(
            raw_dir / "test.parquet", index=False
        )
        _build_three_signal_df(36, seed=seed + 3, prefix="syn").to_parquet(
            raw_dir / "synthetic.parquet", index=False
        )

    prepared = SEQ2FUNC_TASK.prepare_dataset(
        DatasetBundle(
            train_path=raw_dir / "train.parquet",
            val_path=raw_dir / "val.parquet",
            test_path=raw_dir / "test.parquet",
            ood_paths={"synthetic": raw_dir / "synthetic.parquet"},
        ),
        public_dir=paths.lab_home / "data",
        sealed_dir=paths.sealed_dir,
        seed=seed,
    )
    atomic_write_text(
        paths.sealed_dir / "prepared_splits.json",
        prepared.model_dump_json(indent=2) + "\n",
        mode=0o600,
    )

    eff_connectors = (
        dict(connectors)
        if connectors is not None
        else {
            "slurm": _MockClusterReplayConnector(
                remote_root=base_dir / f"remote_slurm_{lab_id}",
                backend_name="slurm",
                supports_parallel_replay=True,
            ),
            "colab": _MockClusterReplayConnector(
                remote_root=base_dir / f"remote_colab_{lab_id}",
                backend_name="colab",
                supports_parallel_replay=False,
                burn_rate_per_hr=1.5,
            ),
        }
    )

    policy = CampaignPolicy(
        lab_id=lab_id,
        task_name="seq2function",
        primary_metric="fragment_all.pearson_r",
        feedback_mode=FeedbackMode.FULL,
        allowed_backends=["local", *sorted(eff_connectors.keys())],
        allowed_gpus=["H100", "L4", "T4"],
        allow_high_burn=True,
        max_compute_budget=100.0,
        reserve_budget=10.0,
        max_val_evals=10,
        rc_consistency_enabled=False,
    )
    _write_policy(paths, policy)

    db = LabDB(paths.db_path)
    db.set_meta("prepared_splits", prepared.model_dump(mode="json"))
    global_db = GlobalLeaseDB(paths.global_leases_db)
    ledger = LedgerStore(paths, db, FeedbackMode.FULL)
    ws = WorkspaceManager(paths, lab_id=lab_id, db=db)
    ws.init_greenfield({"predict.py": _LINEAR_PREDICT_PY})

    lease_manager = LeaseManager(
        global_db,
        lab_id,
        eff_connectors,
        max_budget=policy.max_compute_budget,
        reserve_budget=policy.reserve_budget,
        auto_start_reaper=False,
    )
    sandbox = BwrapSandbox(use_cgroups=False)
    grader = BlindedGrader(
        paths,
        policy,
        SEQ2FUNC_TASK,
        sandbox,
        ws,
        ledger,
        lease_manager,
        prepared_splits=prepared,
        n_bootstrap_resamples=0,
        remote_poll_interval_s=0.005,
    )

    member_specs: dict[int, EnsembleMemberSpec] = {}
    manifests: dict[int, EvalArchiveManifest] = {}
    for eid, cfg in enumerate(model_cfgs, start=1):
        ckpt_dir = paths.worktree_dir / f"ckpt_{eid}"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        (ckpt_dir / "model.json").write_text(json.dumps(cfg), encoding="utf-8")

        snap_dir = paths.scratch_dir / f"setup_snap_{eid}"
        ws.snapshot_code(snap_dir, extra_excludes=(ckpt_dir,))
        manifest = ws.archive_eval_artifacts(eid, snap_dir, ckpt_dir, paths.worktree_dir)
        shutil.rmtree(snap_dir, ignore_errors=True)

        manifests[eid] = manifest
        member_specs[eid] = EnsembleMemberSpec(
            eval_id=eid,
            branch_id=f"b{eid}",
            weight=1.0,
            val_primary_score=float(cfg.get("_val_score", 0.5)),
            git_commit=manifest.git_commit,
            code_tree_sha256=manifest.code_tree_sha256,
            checkpoint_sha256=manifest.checkpoint_sha256,
            archive_dir=str(manifest.archive_dir),
            infer_s=0.1,
            ckpt_mb=0.01,
        )

    return _ClusterLabFixture(
        paths=paths,
        policy=policy,
        prepared=prepared,
        grader=grader,
        connectors=eff_connectors,
        db=db,
        global_db=global_db,
        lease_manager=lease_manager,
        member_specs=member_specs,
        manifests=manifests,
    )


def _make_signed_spec(
    *,
    ensemble_id: str,
    lab_id: str,
    members: list[EnsembleMemberSpec],
    best_single_eval_id: int,
    method: Literal["caruana", "simplex", "equal"] = "equal",
) -> EnsembleSpec:
    draft = EnsembleSpec(
        ensemble_id=ensemble_id,
        lab_id=lab_id,
        task_name="seq2function",
        primary_metric="fragment_all.pearson_r",
        higher_is_better=True,
        method=method,
        max_members=max(1, len(members)),
        members=members,
        val_cv_score=0.95,
        val_in_sample_score=0.96,
        best_single_eval_id=best_single_eval_id,
        best_single_val_score=0.75,
        val_gain_over_best_single=0.20,
        spec_sha256="0" * 64,
    )
    return draft.model_copy(update={"spec_sha256": draft.compute_spec_sha256()})


def _make_signed_cross_island_spec(
    *,
    ensemble_id: str,
    lab_id: str,
    members: list[_CrossIslandMemberSpec],
    best_single_eval_id: int,
    best_single_source_lab_id: str,
    source_lab_ids: list[str],
    method: Literal["caruana", "simplex", "equal"] = "equal",
) -> _CrossIslandEnsembleSpec:
    draft = _CrossIslandEnsembleSpec(
        ensemble_id=ensemble_id,
        lab_id=lab_id,
        task_name="seq2function",
        primary_metric="fragment_all.pearson_r",
        higher_is_better=True,
        method=method,
        max_members=max(1, len(members)),
        members=members,
        val_cv_score=0.95,
        val_in_sample_score=0.96,
        best_single_eval_id=best_single_eval_id,
        best_single_val_score=0.85,
        val_gain_over_best_single=0.10,
        best_single_source_lab_id=best_single_source_lab_id,
        source_lab_ids=source_lab_ids,
        spec_sha256="0" * 64,
    )
    return draft.model_copy(update={"spec_sha256": draft.compute_spec_sha256()})


# ---------------------------------------------------------------------------
# 1. Parallel K-GPU cluster fan-out vs 1-VM sequential reuse
# ---------------------------------------------------------------------------


def test_parallel_cluster_fanout_barrier_and_single_vm_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Prove 3-way concurrent overlap on `supports_parallel_replay=True` via Barrier(3),
    worker-cap enforcement, and 1-VM sequential reuse when `supports_parallel_replay=False`.
    """
    slurm_conn = _MockClusterReplayConnector(
        remote_root=tmp_path / "remote_slurm",
        backend_name="slurm",
        supports_parallel_replay=True,
        submit_barrier=threading.Barrier(3, timeout=10.0),
    )
    colab_conn = _MockClusterReplayConnector(
        remote_root=tmp_path / "remote_colab",
        backend_name="colab",
        supports_parallel_replay=False,
        burn_rate_per_hr=1.5,
    )

    fx = _create_cluster_lab_fixture(
        tmp_path,
        lab_id="fanout-3gpu",
        model_cfgs=[
            {"w_gc": 9.0, "w_aa": 0.0, "w_cg": 0.0, "_val_score": 0.60},
            {"w_gc": 0.0, "w_aa": 12.0, "w_cg": 0.0, "_val_score": 0.55},
            {"w_gc": 0.0, "w_aa": 0.0, "w_cg": -6.0, "_val_score": 0.40},
        ],
        connectors={"slurm": slurm_conn, "colab": colab_conn},
        seed=101,
    )
    try:
        _spy_grade_worker(monkeypatch, fx.grader)
        members = [
            fx.member_specs[1].model_copy(update={"weight": 1.0 / 3.0}),
            fx.member_specs[2].model_copy(update={"weight": 1.0 / 3.0}),
            fx.member_specs[3].model_copy(update={"weight": 1.0 / 3.0}),
        ]
        spec = _make_signed_spec(
            ensemble_id="ens-fanout-3gpu",
            lab_id=fx.policy.lab_id,
            members=members,
            best_single_eval_id=1,
            method="equal",
        )
        suites = {"heldout_test": fx.prepared.ood_inputs_paths["heldout_test"]}

        # Part A: auto-resolved parallel_replay_workers=None -> fans out across 3 GPUs concurrently
        res = fx.grader.run_sealed_ensemble_test(
            spec,
            suites,
            backend="slurm",
            gpu="H100",
            allow_over_budget=True,
        )
        assert res["suites"]["heldout_test"]["primary_score"] > 0.999
        assert res["delta_vs_best_single"]["heldout_test"]["delta"] > 0.15
        assert set(res["member_suites"].keys()) == {"1", "2", "3"}
        assert len(slurm_conn.provisioned_leases) == 3
        assert set(slurm_conn.terminated_leases) == set(slurm_conn.provisioned_leases)
        assert slurm_conn.max_concurrent_leases == 3
        assert slurm_conn.max_concurrent_submits == 3
        assert slurm_conn.list_leases() == []
        assert fx.global_db.list_live_leases() == []

        # Part B: explicit parallel_replay_workers=2 caps concurrency at 2 slots across 3 members
        slurm_conn.provisioned_leases.clear()
        slurm_conn.terminated_leases.clear()
        slurm_conn.max_concurrent_leases = 0
        slurm_conn.max_concurrent_submits = 0
        slurm_conn.submit_barrier = None

        res_cap2 = fx.grader.run_sealed_ensemble_test(
            spec,
            suites,
            backend="slurm",
            gpu="H100",
            allow_over_budget=True,
            parallel_replay_workers=2,
        )
        assert res_cap2["suites"]["heldout_test"]["primary_score"] > 0.999
        assert len(slurm_conn.provisioned_leases) == 2
        assert slurm_conn.max_concurrent_leases <= 2
        assert set(slurm_conn.terminated_leases) == set(slurm_conn.provisioned_leases)
        assert slurm_conn.list_leases() == []

        # Part C: parallel_replay_workers=1 forces single-VM sequential replay even on cluster
        slurm_conn.provisioned_leases.clear()
        slurm_conn.terminated_leases.clear()
        res_seq = fx.grader.run_sealed_ensemble_test(
            spec,
            suites,
            backend="slurm",
            gpu="H100",
            allow_over_budget=True,
            parallel_replay_workers=1,
        )
        assert res_seq["suites"]["heldout_test"]["primary_score"] > 0.999
        assert len(slurm_conn.provisioned_leases) == 1
        assert slurm_conn.terminated_leases == slurm_conn.provisioned_leases

        # Part D: supports_parallel_replay=False (colab) ALWAYS reuses 1 VM sequentially
        res_colab = fx.grader.run_sealed_ensemble_test(
            spec,
            suites,
            backend="colab",
            gpu="L4",
            separate_eval_vm=True,
            allow_over_budget=True,
            parallel_replay_workers=3,
        )
        assert res_colab["suites"]["heldout_test"]["primary_score"] > 0.999
        assert len(colab_conn.provisioned_leases) == 1
        assert colab_conn.terminated_leases == colab_conn.provisioned_leases
        assert len(colab_conn.prepared_eval_dirs) == 3
        assert colab_conn.removed_eval_dirs == colab_conn.prepared_eval_dirs
    finally:
        fx.close()


# ---------------------------------------------------------------------------
# 2. Failure in 1 of 3 parallel workers cleanly cancels/terminates ALL leases
# ---------------------------------------------------------------------------


def test_parallel_fanout_failure_cancels_siblings_with_zero_leaked_leases(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When 1 of 3 parallel workers fails, sibling polling aborts and all 3 leases terminate."""
    slurm_conn = _MockClusterReplayConnector(
        remote_root=tmp_path / "remote_fail",
        backend_name="slurm",
        supports_parallel_replay=True,
        submit_barrier=threading.Barrier(3, timeout=10.0),
        fail_on_eval_tag="ood2",
        hold_eval_tags={"ood1", "ood3"},
    )
    fx = _create_cluster_lab_fixture(
        tmp_path,
        lab_id="fanout-fail",
        model_cfgs=[
            {"w_gc": 9.0, "w_aa": 0.0, "w_cg": 0.0},
            {"w_gc": 0.0, "w_aa": 12.0, "w_cg": 0.0},
            {"w_gc": 0.0, "w_aa": 0.0, "w_cg": -6.0},
        ],
        connectors={"slurm": slurm_conn},
        seed=202,
    )
    try:
        _spy_grade_worker(monkeypatch, fx.grader)
        members = [
            fx.member_specs[1].model_copy(update={"weight": 1.0 / 3.0}),
            fx.member_specs[2].model_copy(update={"weight": 1.0 / 3.0}),
            fx.member_specs[3].model_copy(update={"weight": 1.0 / 3.0}),
        ]
        spec = _make_signed_spec(
            ensemble_id="ens-fanout-fail",
            lab_id=fx.policy.lab_id,
            members=members,
            best_single_eval_id=1,
        )
        suites = {"heldout_test": fx.prepared.ood_inputs_paths["heldout_test"]}

        with pytest.raises(PredictionExecutionError, match="simulated failure on ood2"):
            fx.grader.run_sealed_ensemble_test(
                spec,
                suites,
                backend="slurm",
                gpu="H100",
                allow_over_budget=True,
            )

        assert len(slurm_conn.provisioned_leases) == 3
        assert set(slurm_conn.terminated_leases) == set(slurm_conn.provisioned_leases)
        assert slurm_conn.list_leases() == []
        assert fx.global_db.list_live_leases() == []
        all_db_leases = fx.global_db.list_leases(lab_id=fx.policy.lab_id)
        assert len(all_db_leases) == 3
        assert all(rec.state == LeaseState.TERMINATED for rec in all_db_leases)
        assert len(slurm_conn.prepared_eval_dirs) == 3
        assert set(slurm_conn.removed_eval_dirs) == set(slurm_conn.prepared_eval_dirs)

        # External stop_event also cancels all 3 concurrent workers cleanly with 0 leaked leases
        slurm_conn.provisioned_leases.clear()
        slurm_conn.terminated_leases.clear()
        slurm_conn.prepared_eval_dirs.clear()
        slurm_conn.removed_eval_dirs.clear()
        slurm_conn.fail_on_eval_tag = None
        slurm_conn.hold_eval_tags = {"ood1", "ood2", "ood3"}
        stop_ev = threading.Event()

        def _trigger_stop_once_all_submitted() -> None:
            stop_ev.set()

        slurm_conn.submit_barrier = threading.Barrier(
            3, action=_trigger_stop_once_all_submitted, timeout=10.0
        )
        with pytest.raises(ConnectorCancelledError):
            fx.grader.run_sealed_ensemble_test(
                spec,
                suites,
                backend="slurm",
                gpu="H100",
                allow_over_budget=True,
                stop_event=stop_ev,
            )
        assert len(slurm_conn.provisioned_leases) == 3
        assert set(slurm_conn.terminated_leases) == set(slurm_conn.provisioned_leases)
        assert slurm_conn.list_leases() == []
        assert fx.global_db.list_live_leases() == []
    finally:
        fx.close()


# ---------------------------------------------------------------------------
# 3. Cross-island sealed ensemble replay (colliding eval_id=1 + tamper check)
# ---------------------------------------------------------------------------


def test_cross_island_sealed_ensemble_replay_tamper_and_isolated_blend(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Replay `island-a#1` + `island-b#1` (colliding eval_id=1) + pruned `island-b#2`,
    verify isolated `python -I` blending, and prove tamper/invalid-id rejection BEFORE VM boot.
    """
    weave_home = tmp_path / ".weave"
    shared_raw = tmp_path / "shared_raw"
    shared_raw.mkdir(parents=True, exist_ok=True)
    _build_three_signal_df(48, seed=303, prefix="tr").to_parquet(
        shared_raw / "train.parquet", index=False
    )
    _build_three_signal_df(48, seed=304, prefix="va").to_parquet(
        shared_raw / "val.parquet", index=False
    )
    _build_three_signal_df(48, seed=305, prefix="te").to_parquet(
        shared_raw / "test.parquet", index=False
    )
    _build_three_signal_df(36, seed=306, prefix="syn").to_parquet(
        shared_raw / "synthetic.parquet", index=False
    )

    slurm_conn = _MockClusterReplayConnector(
        remote_root=tmp_path / "remote_cross_island",
        backend_name="slurm",
        supports_parallel_replay=True,
        submit_barrier=threading.Barrier(3, timeout=10.0),
    )

    fx_a = _create_cluster_lab_fixture(
        tmp_path,
        lab_id="island-a",
        weave_home=weave_home,
        shared_raw_dir=shared_raw,
        connectors={"slurm": slurm_conn},
        model_cfgs=[
            {"w_gc": 6.0, "w_aa": 0.0, "w_cg": 0.0, "_val_score": 0.60},
        ],
        seed=303,
    )
    fx_b = _create_cluster_lab_fixture(
        tmp_path,
        lab_id="island-b",
        weave_home=weave_home,
        shared_raw_dir=shared_raw,
        connectors={"slurm": slurm_conn},
        model_cfgs=[
            {"w_gc": 0.0, "w_aa": 8.0, "w_cg": -4.0, "_val_score": 0.62},
            {"w_gc": 3.0, "w_aa": 3.5, "w_cg": 0.0, "_val_score": 0.92},
        ],
        seed=303,
    )
    try:
        assert not hasattr(grader_mod, "compute_weighted_predictions")

        def _forbid_in_process_blend(*_args: Any, **_kwargs: Any) -> Any:
            raise AssertionError("in-process blend must NEVER be called!")

        monkeypatch.setattr(ensemble_mod, "compute_weighted_predictions", _forbid_in_process_blend)
        recorded_calls = _spy_grade_worker(monkeypatch, fx_a.grader)

        m_a1 = _CrossIslandMemberSpec(
            **{**fx_a.member_specs[1].model_dump(), "source_lab_id": "island-a", "weight": 0.5}
        )
        m_b1 = _CrossIslandMemberSpec(
            **{**fx_b.member_specs[1].model_dump(), "source_lab_id": "island-b", "weight": 0.5}
        )

        spec = _make_signed_cross_island_spec(
            ensemble_id="cross-island-ens",
            lab_id="island-a",
            members=[m_a1, m_b1],
            best_single_eval_id=2,
            best_single_source_lab_id="island-b",
            source_lab_ids=["island-a", "island-b"],
            method="simplex",
        )
        suites = {
            "heldout_test": fx_a.prepared.ood_inputs_paths["heldout_test"],
            "synthetic": fx_a.prepared.ood_inputs_paths["synthetic"],
        }

        result = fx_a.grader.run_sealed_ensemble_test(
            spec,
            suites,
            backend="slurm",
            gpu="H100",
            allow_over_budget=True,
        )

        # All 3 distinct island manifests (island-a:1, island-b:1, island-b:2) ran concurrently!
        assert len(slurm_conn.provisioned_leases) == 3
        assert set(slurm_conn.terminated_leases) == set(slurm_conn.provisioned_leases)
        assert slurm_conn.max_concurrent_submits == 3
        assert slurm_conn.list_leases() == []

        # Colliding eval_id=1 across island-a and island-b remained completely distinct!
        assert set(result["member_suites"].keys()) == {"island-a:1", "island-b:1"}
        assert result["best_single_eval_id"] == 2
        assert result["best_single_source_lab_id"] == "island-b"
        assert [m["source_lab_id"] for m in result["members"]] == ["island-a", "island-b"]

        ens_ho = float(result["suites"]["heldout_test"]["primary_score"])
        m_a_ho = float(result["member_suites"]["island-a:1"]["heldout_test"]["primary_score"])
        m_b_ho = float(result["member_suites"]["island-b:1"]["heldout_test"]["primary_score"])
        bs_ho = float(result["best_single_suites"]["heldout_test"]["primary_score"])
        assert ens_ho > 0.999
        assert bs_ho > max(m_a_ho, m_b_ho) + 0.05
        assert result["delta_vs_best_single"]["heldout_test"]["delta"] == pytest.approx(
            ens_ho - bs_ho, abs=1e-12
        )
        assert result["delta_vs_best_single"]["heldout_test"]["best_single_source_lab_id"] == (
            "island-b"
        )

        # Blending happened strictly via isolated `python -I` worker "blend" mode
        blend_calls = [c for c in recorded_calls if c.get("mode") == "blend"]
        assert len(blend_calls) == 2
        for bc in blend_calls:
            assert len(bc["pred_paths"]) == 2
            assert bc["weights"] == [0.5, 0.5]

        # Security 1: invalid cross-lab source_lab_id rejected BEFORE any VM boot
        slurm_conn.provisioned_leases.clear()
        slurm_conn.submit_barrier = None
        for bad_lab in ("../escape", "island/b", "island\\b", "bad\x00id", ".."):
            bad_member = m_b1.model_copy(update={"source_lab_id": bad_lab})
            bad_spec = _make_signed_cross_island_spec(
                ensemble_id="bad-lab-ens",
                lab_id="island-a",
                members=[m_a1, bad_member],
                best_single_eval_id=1,
                best_single_source_lab_id="island-a",
                source_lab_ids=["island-a", bad_lab],
            )
            with pytest.raises(ValueError, match="source_lab_id"):
                fx_a.grader.run_sealed_ensemble_test(
                    bad_spec,
                    suites,
                    backend="slurm",
                    gpu="H100",
                    allow_over_budget=True,
                )
        assert slurm_conn.provisioned_leases == []

        # Security 2: symlinked island lab dir rejected BEFORE any VM boot
        sym_island = weave_home / "labs" / "sym-island"
        sym_island.symlink_to(fx_b.paths.lab_home, target_is_directory=True)
        sym_spec = _make_signed_cross_island_spec(
            ensemble_id="sym-lab-ens",
            lab_id="island-a",
            members=[m_a1, m_b1.model_copy(update={"source_lab_id": "sym-island"})],
            best_single_eval_id=1,
            best_single_source_lab_id="island-a",
            source_lab_ids=["island-a", "sym-island"],
        )
        with pytest.raises(SymlinkViolationError):
            fx_a.grader.run_sealed_ensemble_test(
                sym_spec,
                suites,
                backend="slurm",
                gpu="H100",
                allow_over_budget=True,
            )
        assert slurm_conn.provisioned_leases == []
        sym_island.unlink()

        # Security 3: SHA-256 tamper on island-b member archive rejected BEFORE any VM boot!
        b1_pred = fx_b.paths.archive_dir / "eval_0001" / "code_snapshot" / "predict.py"
        orig_code = b1_pred.read_text(encoding="utf-8")
        b1_pred.chmod(0o600)
        b1_pred.write_text("# tampered island-b member\n", encoding="utf-8")
        try:
            with pytest.raises(GraderError, match="SHA-256 mismatch"):
                fx_a.grader.run_sealed_ensemble_test(
                    spec,
                    suites,
                    backend="slurm",
                    gpu="H100",
                    allow_over_budget=True,
                )
            assert slurm_conn.provisioned_leases == []
        finally:
            b1_pred.write_text(orig_code, encoding="utf-8")

        # Security 4: SHA-256 tamper on pruned best_single in island-b rejected BEFORE VM boot!
        b2_pred = fx_b.paths.archive_dir / "eval_0002" / "code_snapshot" / "predict.py"
        b2_pred.chmod(0o600)
        b2_pred.write_text("# tampered island-b best_single\n", encoding="utf-8")
        with pytest.raises(GraderError, match="SHA-256 mismatch"):
            fx_a.grader.run_sealed_ensemble_test(
                spec,
                suites,
                backend="slurm",
                gpu="H100",
                allow_over_budget=True,
            )
        assert slurm_conn.provisioned_leases == []
    finally:
        fx_a.close()
        fx_b.close()


# ---------------------------------------------------------------------------
# 4. `materialize_teacher_targets(..., prefer_oof_train_preds=True)` modes + security
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _BWRAP_AVAILABLE, reason="bwrap unavailable")
def test_materialize_teacher_targets_prefer_oof_modes_and_security(
    sandbox_tmp_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `in_sample`, `oof_mixed`, and `oof` modes + symlink & misalignment rejection."""
    weave_home = sandbox_tmp_dir / ".weave"
    src_fx = _create_cluster_lab_fixture(
        sandbox_tmp_dir,
        lab_id="oof-src",
        weave_home=weave_home,
        model_cfgs=[
            {"w_gc": 6.0, "w_aa": 0.0, "w_cg": 0.0},
            {"w_gc": 0.0, "w_aa": 8.0, "w_cg": -4.0},
        ],
        seed=404,
    )
    tgt_paths = LabPaths.for_lab("oof-tgt", weave_home=weave_home)
    tgt_paths.ensure_dirs(create_worktree=True)

    raw_tgt = sandbox_tmp_dir / "raw_oof_tgt"
    raw_tgt.mkdir(parents=True, exist_ok=True)
    tr_df = _build_three_signal_df(32, seed=410, prefix="ooftr")
    va_df = _build_three_signal_df(24, seed=411, prefix="oofva")
    tr_df.to_parquet(raw_tgt / "train.parquet", index=False)
    va_df.to_parquet(raw_tgt / "val.parquet", index=False)

    tgt_prep = SEQ2FUNC_TASK.prepare_dataset(
        DatasetBundle(
            train_path=raw_tgt / "train.parquet",
            val_path=raw_tgt / "val.parquet",
        ),
        public_dir=tgt_paths.lab_home / "data",
        sealed_dir=tgt_paths.sealed_dir,
        seed=410,
    )
    tgt_policy = CampaignPolicy(
        lab_id="oof-tgt",
        task_name="seq2function",
        primary_metric="fragment_all.pearson_r",
        feedback_mode=FeedbackMode.FULL,
    )
    _write_policy(tgt_paths, tgt_policy)

    try:
        spec = _make_signed_spec(
            ensemble_id="oof-ens",
            lab_id="oof-src",
            members=[
                src_fx.member_specs[1].model_copy(update={"weight": 0.5}),
                src_fx.member_specs[2].model_copy(update={"weight": 0.5}),
            ],
            best_single_eval_id=1,
            method="equal",
        )
        src_fx.paths.ensembles_dir.mkdir(parents=True, exist_ok=True)
        spec_path = src_fx.paths.ensembles_dir / "oof-ens.json"
        atomic_write_text(spec_path, spec.model_dump_json(indent=2) + "\n", mode=0o600)

        import weave.lab.distill as distill_mod

        zone3_eval_ids: list[int] = []
        real_run_z3 = distill_mod._run_teacher_in_zone3

        def _spy_zone3(*args: Any, **kwargs: Any) -> Path:
            manifest_arg = kwargs["manifest"]
            zone3_eval_ids.append(int(manifest_arg.eval_id))
            return real_run_z3(*args, **kwargs)

        monkeypatch.setattr(distill_mod, "_run_teacher_in_zone3", _spy_zone3)
        sandbox = BwrapSandbox(use_cgroups=False)

        # --- Mode 1: `in_sample` (neither teacher has archived OOF preds) ---
        mf_in = materialize_teacher_targets(
            source=spec_path,
            target_paths=tgt_paths,
            target_policy=tgt_policy,
            target_prepared=tgt_prep,
            sandbox=sandbox,
            weave_home=weave_home,
            prefer_oof_train_preds=True,
        )
        assert mf_in.train_label_mode == "in_sample"
        assert zone3_eval_ids == [1, 2]

        # Backwards compatibility: legacy JSON without `train_label_mode` validates as "in_sample"
        legacy_dict = mf_in.model_dump(mode="json")
        legacy_dict.pop("train_label_mode", None)
        legacy_path = sandbox_tmp_dir / "legacy_teacher_manifest.json"
        legacy_path.write_text(json.dumps(legacy_dict), encoding="utf-8")
        assert load_teacher_manifest(legacy_path).train_label_mode == "in_sample"

        # --- Mode 2: `oof_mixed` (teacher #1 has checkpoint_dir/oof_train_preds.parquet) ---
        pub_train_df = pd.read_parquet(tgt_prep.train_path)
        canon_ids = pub_train_df["row_id"].tolist()
        # Reverse row order in OOF file to verify ID-based alignment!
        oof1_df = pd.DataFrame(
            {
                "row_id": list(reversed(canon_ids)),
                "y": np.full(len(canon_ids), 1.25, dtype=np.float64),
            }
        )
        eval1_manifest = src_fx.manifests[1]
        assert eval1_manifest.checkpoint_dir is not None
        oof1_path = eval1_manifest.checkpoint_dir / "oof_train_preds.parquet"
        oof1_df.to_parquet(oof1_path, index=False)
        # Re-seal eval_0001 manifest.json & spec with updated checkpoint_sha256
        new_ckpt1_sha = hash_directory_tree(eval1_manifest.checkpoint_dir)
        updated_m1 = eval1_manifest.model_copy(update={"checkpoint_sha256": new_ckpt1_sha})
        m1_json = eval1_manifest.archive_dir / "manifest.json"
        m1_json.chmod(0o600)
        atomic_write_text(m1_json, updated_m1.model_dump_json(indent=2) + "\n", mode=0o444)
        spec_mixed = _make_signed_spec(
            ensemble_id="oof-ens",
            lab_id="oof-src",
            members=[
                src_fx.member_specs[1].model_copy(
                    update={"weight": 0.5, "checkpoint_sha256": new_ckpt1_sha}
                ),
                src_fx.member_specs[2].model_copy(update={"weight": 0.5}),
            ],
            best_single_eval_id=1,
            method="equal",
        )
        atomic_write_text(spec_path, spec_mixed.model_dump_json(indent=2) + "\n", mode=0o600)

        zone3_eval_ids.clear()
        mf_mixed = materialize_teacher_targets(
            source=spec_path,
            target_paths=tgt_paths,
            target_policy=tgt_policy,
            target_prepared=tgt_prep,
            sandbox=sandbox,
            weave_home=weave_home,
            prefer_oof_train_preds=True,
        )
        assert mf_mixed.train_label_mode == "oof_mixed"
        assert zone3_eval_ids == [2]  # Teacher #1 skipped Zone 3 completely!

        seqs = pub_train_df["sequence"].tolist()
        t2_expected = np.asarray(
            [8.0 * (s.count("AA") / len(s)) - 4.0 * (s.count("CG") / len(s)) for s in seqs],
            dtype=np.float64,
        )
        mixed_df = pd.read_parquet(tgt_prep.train_path.parent / mf_mixed.targets_file)
        np.testing.assert_allclose(
            mixed_df["y__teacher_mean"].to_numpy(),
            0.5 * 1.25 + 0.5 * t2_expected,
            atol=1e-10,
        )

        # --- Mode 3: `oof` (teacher #2 also has archive_dir/oof_train_preds.parquet) ---
        eval2_manifest = src_fx.manifests[2]
        oof2_path = eval2_manifest.archive_dir / "oof_train_preds.parquet"
        pd.DataFrame(
            {
                "row_id": canon_ids,
                "y": np.full(len(canon_ids), 2.75, dtype=np.float64),
            }
        ).to_parquet(oof2_path, index=False)

        zone3_eval_ids.clear()
        mf_oof = materialize_teacher_targets(
            source=spec_path,
            target_paths=tgt_paths,
            target_policy=tgt_policy,
            target_prepared=tgt_prep,
            sandbox=sandbox,
            weave_home=weave_home,
            prefer_oof_train_preds=True,
        )
        assert mf_oof.train_label_mode == "oof"
        assert zone3_eval_ids == []  # ZERO Zone 3 invocations!
        loaded_mf = load_teacher_manifest(tgt_prep.train_path.parent / "teacher_manifest.json")
        assert loaded_mf.train_label_mode == "oof"
        oof_targets_df = pd.read_parquet(tgt_prep.train_path.parent / mf_oof.targets_file)
        np.testing.assert_allclose(oof_targets_df["y__teacher_mean"].to_numpy(), 2.0, atol=1e-12)

        # --- Security 1: symlinked oof_train_preds.parquet fails closed ---
        external_oof = sandbox_tmp_dir / "external_oof.parquet"
        shutil.copy2(oof2_path, external_oof)
        oof2_path.unlink()
        oof2_path.symlink_to(external_oof)
        zone3_eval_ids.clear()
        with pytest.raises(SymlinkViolationError):
            materialize_teacher_targets(
                source=spec_path,
                target_paths=tgt_paths,
                target_policy=tgt_policy,
                target_prepared=tgt_prep,
                sandbox=sandbox,
                weave_home=weave_home,
                prefer_oof_train_preds=True,
            )
        assert zone3_eval_ids == []
        oof2_path.unlink()

        # --- Security 2: misaligned row_ids in oof_train_preds.parquet fails closed ---
        bad_ids = [f"wrong_{i}" for i in range(len(canon_ids))]
        pd.DataFrame(
            {"row_id": bad_ids, "y": np.ones(len(canon_ids), dtype=np.float64)}
        ).to_parquet(oof2_path, index=False)
        with pytest.raises(DistillError, match="does not match public train split"):
            materialize_teacher_targets(
                source=spec_path,
                target_paths=tgt_paths,
                target_policy=tgt_policy,
                target_prepared=tgt_prep,
                sandbox=sandbox,
                weave_home=weave_home,
                prefer_oof_train_preds=True,
            )

        # --- Security 3: non-finite (NaN) values in oof_train_preds.parquet fails closed ---
        nan_vals = np.ones(len(canon_ids), dtype=np.float64)
        nan_vals[0] = float("nan")
        pd.DataFrame({"row_id": canon_ids, "y": nan_vals}).to_parquet(oof2_path, index=False)
        with pytest.raises(DistillError, match="non-finite"):
            materialize_teacher_targets(
                source=spec_path,
                target_paths=tgt_paths,
                target_policy=tgt_policy,
                target_prepared=tgt_prep,
                sandbox=sandbox,
                weave_home=weave_home,
                prefer_oof_train_preds=True,
            )
    finally:
        src_fx.close()


# ---------------------------------------------------------------------------
# 5. Parallel remote fan-out in `materialize_augmented_teacher_targets`
# ---------------------------------------------------------------------------


def test_distill_augmented_parallel_remote_fanout_and_cross_island(
    tmp_path: Path,
) -> None:
    """Verify `materialize_augmented_teacher_targets(..., parallel_workers=3)` fans out across
    3 concurrent GPU slots via Barrier(3), plus cross-island colliding `eval_id=1` remote fan-out.
    """
    weave_home = tmp_path / ".weave"
    slurm_conn = _MockClusterReplayConnector(
        remote_root=tmp_path / "remote_aug_fanout",
        backend_name="slurm",
        supports_parallel_replay=True,
        submit_barrier=threading.Barrier(3, timeout=10.0),
    )

    src_fx = _create_cluster_lab_fixture(
        tmp_path,
        lab_id="aug-fanout-src",
        weave_home=weave_home,
        connectors={"slurm": slurm_conn},
        model_cfgs=[
            {"w_gc": 9.0, "w_aa": 0.0, "w_cg": 0.0},
            {"w_gc": 0.0, "w_aa": 12.0, "w_cg": 0.0},
            {"w_gc": 0.0, "w_aa": 0.0, "w_cg": -6.0},
        ],
        seed=505,
    )
    try:
        spec = _make_signed_spec(
            ensemble_id="aug-3gpu-ens",
            lab_id="aug-fanout-src",
            members=[
                src_fx.member_specs[1].model_copy(update={"weight": 1.0 / 3.0}),
                src_fx.member_specs[2].model_copy(update={"weight": 1.0 / 3.0}),
                src_fx.member_specs[3].model_copy(update={"weight": 1.0 / 3.0}),
            ],
            best_single_eval_id=1,
            method="equal",
        )
        src_fx.paths.ensembles_dir.mkdir(parents=True, exist_ok=True)
        spec_path = src_fx.paths.ensembles_dir / "aug-3gpu-ens.json"
        atomic_write_text(spec_path, spec.model_dump_json(indent=2) + "\n", mode=0o600)

        aug_df = _build_three_signal_df(20, seed=999, prefix="aug_par")
        aug_pq = tmp_path / "aug_pool.parquet"
        aug_df.to_parquet(aug_pq, index=False)

        class _RealGraderDaemon:
            def __init__(self, *_args: Any, **_kwargs: Any) -> None:
                self.grader = src_fx.grader

            def __enter__(self) -> _RealGraderDaemon:
                return self

            def __exit__(self, *_exc: Any) -> None:
                return None

            def verify_integrity(self) -> None:
                return None

        out_dir = tmp_path / "aug_par_out"
        with patch("weave.lab.engine.LabDaemon", _RealGraderDaemon):
            mf = materialize_augmented_teacher_targets(
                source=spec_path,
                extra_inputs=aug_pq,
                output_dir=out_dir,
                sandbox=BwrapSandbox(use_cgroups=False),
                weave_home=weave_home,
                backend="slurm",
                gpu="H100",
                allow_over_budget=True,
                parallel_workers=3,
            )

        assert isinstance(mf, TeacherDistillManifest)
        assert mf.n_teachers == 3
        assert mf.n_rows == len(aug_df)
        assert len(slurm_conn.provisioned_leases) == 3
        assert set(slurm_conn.terminated_leases) == set(slurm_conn.provisioned_leases)
        assert slurm_conn.max_concurrent_leases == 3
        assert slurm_conn.max_concurrent_submits == 3
        assert slurm_conn.list_leases() == []
        assert src_fx.global_db.list_live_leases() == []

        # Verify analytical teacher mean reproduces exact 3*gc + 4*aa - 2*cg target!
        tt_df = pd.read_parquet(out_dir / mf.targets_file)
        np.testing.assert_allclose(
            tt_df["y__teacher_mean"].to_numpy(),
            aug_df["y"].to_numpy(dtype=np.float64),
            atol=1e-10,
        )
        assert float(np.mean(tt_df["y__teacher_std"].to_numpy())) > 0.1

        # Cross-island colliding eval_id=1 remote distillation via keyed replay helper
        fx_island_b = _create_cluster_lab_fixture(
            tmp_path,
            lab_id="aug-island-b",
            weave_home=weave_home,
            connectors={"slurm": slurm_conn},
            model_cfgs=[{"w_gc": 0.0, "w_aa": 8.0, "w_cg": -4.0}],
            seed=606,
        )
        try:
            slurm_conn.provisioned_leases.clear()
            slurm_conn.terminated_leases.clear()
            slurm_conn.max_concurrent_leases = 0
            slurm_conn.max_concurrent_submits = 0
            slurm_conn.submit_barrier = threading.Barrier(2, timeout=10.0)

            cross_spec = _make_signed_cross_island_spec(
                ensemble_id="cross-distill-ens",
                lab_id="aug-fanout-src",
                members=[
                    _CrossIslandMemberSpec(
                        **{
                            **src_fx.member_specs[1].model_dump(),
                            "source_lab_id": "aug-fanout-src",
                            "weight": 0.5,
                        }
                    ),
                    _CrossIslandMemberSpec(
                        **{
                            **fx_island_b.member_specs[1].model_dump(),
                            "source_lab_id": "aug-island-b",
                            "weight": 0.5,
                        }
                    ),
                ],
                best_single_eval_id=1,
                best_single_source_lab_id="aug-island-b",
                source_lab_ids=["aug-fanout-src", "aug-island-b"],
            )
            cross_spec_path = src_fx.paths.ensembles_dir / "cross-distill-ens.json"
            atomic_write_text(
                cross_spec_path, cross_spec.model_dump_json(indent=2) + "\n", mode=0o600
            )
            out_cross = tmp_path / "aug_cross_out"
            with (
                patch("weave.lab.engine.LabDaemon", _RealGraderDaemon),
                patch(
                    "weave.lab.distill.load_ensemble_spec",
                    return_value=cross_spec,
                ),
            ):
                mf_cross = materialize_augmented_teacher_targets(
                    source=cross_spec_path,
                    extra_inputs=aug_pq,
                    output_dir=out_cross,
                    sandbox=BwrapSandbox(use_cgroups=False),
                    weave_home=weave_home,
                    backend="slurm",
                    gpu="H100",
                    allow_over_budget=True,
                    parallel_workers=2,
                )

            assert mf_cross.n_teachers == 2
            assert len(slurm_conn.provisioned_leases) == 2
            assert slurm_conn.max_concurrent_submits == 2
            assert slurm_conn.list_leases() == []

            # Verify no collision between aug-fanout-src#1 (9*gc) and aug-island-b#1 (8*aa - 4*cg)
            seqs = aug_df["sequence"].tolist()
            p_a = np.asarray(
                [9.0 * ((s.count("G") + s.count("C")) / len(s)) for s in seqs],
                dtype=np.float64,
            )
            p_b = np.asarray(
                [8.0 * (s.count("AA") / len(s)) - 4.0 * (s.count("CG") / len(s)) for s in seqs],
                dtype=np.float64,
            )
            cross_df = pd.read_parquet(out_cross / mf_cross.targets_file)
            np.testing.assert_allclose(
                cross_df["y__teacher_mean"].to_numpy(),
                0.5 * p_a + 0.5 * p_b,
                atol=1e-10,
            )
        finally:
            fx_island_b.close()
    finally:
        src_fx.close()


# ---------------------------------------------------------------------------
# 6. N-H2: Offline cluster replay (`slurm`/`local_gpu`) skips `_weave_env_run.py`
# ---------------------------------------------------------------------------


def test_offline_cluster_eval_skips_env_bootstrap_while_online_vm_uses_it(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Offline `slurm`/`local_gpu` replay skips `_weave_env_run.py` even with lockfiles;
    online `colab` replay retains `_weave_env_run.py` env bootstrapping.
    """
    slurm_conn = _MockClusterReplayConnector(
        remote_root=tmp_path / "remote_nh2_slurm",
        backend_name="slurm",
        supports_parallel_replay=True,
    )
    local_gpu_conn = _MockClusterReplayConnector(
        remote_root=tmp_path / "remote_nh2_local_gpu",
        backend_name="local_gpu",
        supports_parallel_replay=True,
    )
    colab_conn = _MockClusterReplayConnector(
        remote_root=tmp_path / "remote_nh2_colab",
        backend_name="colab",
        supports_parallel_replay=False,
        burn_rate_per_hr=1.0,
    )

    fx = _create_cluster_lab_fixture(
        tmp_path,
        lab_id="nh2-offline-eval",
        model_cfgs=[
            {"w_gc": 3.0, "w_aa": 4.0, "w_cg": -2.0, "_val_score": 0.99},
            {"w_gc": 3.0, "w_aa": 4.0, "w_cg": -2.0, "_val_score": 0.99},
        ],
        connectors={
            "slurm": slurm_conn,
            "local_gpu": local_gpu_conn,
            "colab": colab_conn,
        },
        seed=707,
    )
    try:
        _spy_grade_worker(monkeypatch, fx.grader)

        # Eval 1 has unresolvable requirements.txt + pixi.toml + pixi.lock:
        # invoking `_weave_env_run.py` under `--network=none` would attempt online install and fail!
        m1 = fx.manifests[1]
        m1.env_dir.mkdir(parents=True, exist_ok=True)
        (m1.env_dir / "requirements.txt").write_text(
            "nonexistent-offline-only-pkg==9.9.9\n", encoding="utf-8"
        )
        (m1.env_dir / "pixi.toml").write_text(
            '[workspace]\nname = "offline-test"\n', encoding="utf-8"
        )
        (m1.env_dir / "pixi.lock").write_text("version: 6\n", encoding="utf-8")
        env1_sha = hash_directory_tree(m1.env_dir)
        m1_updated = m1.model_copy(
            update={
                "env_files": {
                    "requirements.txt": hashlib.sha256(
                        (m1.env_dir / "requirements.txt").read_bytes()
                    ).hexdigest(),
                    "pixi.toml": hashlib.sha256(
                        (m1.env_dir / "pixi.toml").read_bytes()
                    ).hexdigest(),
                    "pixi.lock": hashlib.sha256(
                        (m1.env_dir / "pixi.lock").read_bytes()
                    ).hexdigest(),
                },
                "env_sha256": env1_sha,
            }
        )
        m1_json = m1.archive_dir / "manifest.json"
        m1_json.chmod(0o600)
        atomic_write_text(m1_json, m1_updated.model_dump_json(indent=2) + "\n", mode=0o444)

        # Eval 2 has a satisfied requirements.txt so online `colab` bootstrap succeeds locally.
        m2 = fx.manifests[2]
        m2.env_dir.mkdir(parents=True, exist_ok=True)
        (m2.env_dir / "requirements.txt").write_text("# already satisfied\n", encoding="utf-8")
        env2_sha = hash_directory_tree(m2.env_dir)
        m2_updated = m2.model_copy(
            update={
                "env_files": {
                    "requirements.txt": hashlib.sha256(
                        (m2.env_dir / "requirements.txt").read_bytes()
                    ).hexdigest(),
                },
                "env_sha256": env2_sha,
            }
        )
        m2_json = m2.archive_dir / "manifest.json"
        m2_json.chmod(0o600)
        atomic_write_text(m2_json, m2_updated.model_dump_json(indent=2) + "\n", mode=0o444)

        suites = {"heldout_test": fx.prepared.ood_inputs_paths["heldout_test"]}

        spec1 = _make_signed_spec(
            ensemble_id="ens-nh2-offline",
            lab_id=fx.policy.lab_id,
            members=[fx.member_specs[1].model_copy(update={"weight": 1.0})],
            best_single_eval_id=1,
            method="equal",
        )
        for backend_name, conn in (("slurm", slurm_conn), ("local_gpu", local_gpu_conn)):
            res = fx.grader.run_sealed_ensemble_test(
                spec1,
                suites,
                backend=backend_name,
                gpu="H100" if backend_name == "slurm" else "L4",
                allow_over_budget=True,
            )
            assert res["suites"]["heldout_test"]["primary_score"] > 0.999
            assert len(conn.submitted_jobs) == 1
            job = conn.submitted_jobs[0]
            assert job.network_none is True
            assert job.cmd[0] == "python3"
            assert job.cmd[1].endswith("/predict.py")
            assert not any("_weave_env_run.py" in tok for tok in job.cmd)
            assert not any(p.endswith("/_weave_env_run.py") for p in conn.staged_remote_paths)
            assert not any(p.endswith("/env") for p in conn.staged_remote_paths)

        # Online `colab` VM MUST still stage and invoke `_weave_env_run.py` with network_none=False.
        spec2 = _make_signed_spec(
            ensemble_id="ens-nh2-online",
            lab_id=fx.policy.lab_id,
            members=[fx.member_specs[2].model_copy(update={"weight": 1.0})],
            best_single_eval_id=2,
            method="equal",
        )
        res_colab = fx.grader.run_sealed_ensemble_test(
            spec2,
            suites,
            backend="colab",
            gpu="L4",
            separate_eval_vm=True,
            allow_over_budget=True,
        )
        assert res_colab["suites"]["heldout_test"]["primary_score"] > 0.999
        assert len(colab_conn.submitted_jobs) == 1
        colab_job = colab_conn.submitted_jobs[0]
        assert colab_job.network_none is False
        assert colab_job.cmd[0] == "python3"
        assert colab_job.cmd[1].endswith("/_weave_env_run.py")
        assert any(p.endswith("/_weave_env_run.py") for p in colab_conn.staged_remote_paths)
        assert any(p.endswith("/env") for p in colab_conn.staged_remote_paths)
    finally:
        fx.close()


# ---------------------------------------------------------------------------
# 7. N-M3: `manifest.checkpoint_dir = None` tamper bypass & `eval_dir` containment
# ---------------------------------------------------------------------------


def test_archive_manifest_checkpoint_null_bypass_and_containment_rejected(
    tmp_path: Path,
) -> None:
    """Reject `checkpoint_dir=None` with valid `checkpoint_sha256` (and vice versa) and
    out-of-`eval_dir` paths in both `load_verified_archive_manifest` and
    `build_diversity_ensemble` / `build_multi_lab_diversity_ensemble`.
    """
    fx = _create_cluster_lab_fixture(
        tmp_path,
        lab_id="nm3-manifest-check",
        model_cfgs=[{"w_gc": 3.0, "w_aa": 4.0, "w_cg": -2.0}],
        seed=808,
    )
    try:
        m1 = fx.manifests[1]
        assert m1.checkpoint_dir is not None
        assert m1.checkpoint_sha256 is not None

        val_df = pd.read_parquet(fx.prepared.val_labels_path)
        ev_dir = fx.paths.archive_dir / "eval_0001"
        pd.DataFrame(
            {"row_id": val_df["row_id"].tolist(), "y": val_df["y"].to_numpy(dtype=np.float64)}
        ).to_parquet(ev_dir / "val_preds_unpermuted.parquet", index=False)

        fx.grader.ledger.append_eval(
            EvalReceipt(
                eval_id=1,
                lab_id=fx.policy.lab_id,
                branch_id="b1",
                round_id=1,
                phase="research",
                primary_metric=fx.policy.primary_metric,
                higher_is_better=True,
                primary_score=0.99,
                feedback_mode=FeedbackMode.FULL,
                redacted=False,
                git_commit=m1.git_commit,
                code_tree_sha256=m1.code_tree_sha256,
                checkpoint_sha256=m1.checkpoint_sha256,
            )
        )

        # Baseline passes in grader loader, single-lab ensemble, and multi-lab ensemble.
        assert load_verified_archive_manifest(fx.paths, 1).eval_id == 1
        assert build_diversity_ensemble(fx.paths, method="equal", persist=False).members
        assert build_multi_lab_diversity_ensemble([fx.paths], persist=False).members

        manifest_path = ev_dir / "manifest.json"
        orig_raw = json.loads(manifest_path.read_text(encoding="utf-8"))

        def _write_manifest(data: dict[str, Any]) -> None:
            manifest_path.chmod(0o600)
            atomic_write_text(manifest_path, json.dumps(data, indent=2) + "\n", mode=0o600)

        # Attack 1: checkpoint_dir=None while checkpoint_sha256 remains valid!
        _write_manifest({**orig_raw, "checkpoint_dir": None})
        with pytest.raises(GraderError, match="checkpoint_dir and checkpoint_sha256"):
            load_verified_archive_manifest(fx.paths, 1)
        with pytest.raises(EnsembleError, match="checkpoint_dir and checkpoint_sha256"):
            build_diversity_ensemble(fx.paths, method="equal", persist=False)
        with pytest.raises(EnsembleError, match="checkpoint_dir and checkpoint_sha256"):
            build_multi_lab_diversity_ensemble([fx.paths], persist=False)

        # Attack 2: checkpoint_dir set while checkpoint_sha256=None!
        _write_manifest({**orig_raw, "checkpoint_sha256": None})
        with pytest.raises(GraderError, match="checkpoint_dir and checkpoint_sha256"):
            load_verified_archive_manifest(fx.paths, 1)
        with pytest.raises(EnsembleError, match="checkpoint_dir and checkpoint_sha256"):
            build_diversity_ensemble(fx.paths, method="equal", persist=False)

        # Attack 3: both checkpoint_dir=None and checkpoint_sha256=None while ledger has digest!
        _write_manifest({**orig_raw, "checkpoint_dir": None, "checkpoint_sha256": None})
        with pytest.raises(EnsembleError, match="checkpoint_dir is null"):
            build_diversity_ensemble(fx.paths, method="equal", persist=False)

        # Attack 4: eval_dir containment escapes (even with identical SHA-256 trees!)
        ext_root = tmp_path / "outside_eval_dir"
        ext_code = ext_root / "code_snapshot"
        ext_ckpt = ext_root / "checkpoint"
        ext_env = ext_root / "env"
        shutil.copytree(m1.code_snapshot_dir, ext_code)
        shutil.copytree(m1.checkpoint_dir, ext_ckpt)
        shutil.copytree(m1.env_dir, ext_env)

        _write_manifest({**orig_raw, "code_snapshot_dir": str(ext_code)})
        with pytest.raises(PathContainmentError):
            load_verified_archive_manifest(fx.paths, 1)
        with pytest.raises(PathContainmentError):
            build_diversity_ensemble(fx.paths, method="equal", persist=False)

        _write_manifest({**orig_raw, "checkpoint_dir": str(ext_ckpt)})
        with pytest.raises(PathContainmentError):
            load_verified_archive_manifest(fx.paths, 1)
        with pytest.raises(PathContainmentError):
            build_diversity_ensemble(fx.paths, method="equal", persist=False)

        _write_manifest({**orig_raw, "env_dir": str(ext_env), "env_sha256": None})
        with pytest.raises(PathContainmentError):
            load_verified_archive_manifest(fx.paths, 1)
        with pytest.raises(PathContainmentError):
            build_diversity_ensemble(fx.paths, method="equal", persist=False)
    finally:
        fx.close()


# ---------------------------------------------------------------------------
# 8. N-M2: Slurm training job spec honors `EgressProfile.OFFLINE`
# ---------------------------------------------------------------------------


def test_slurm_training_job_spec_honors_offline_egress_profile(tmp_path: Path) -> None:
    """`LabDaemon._build_exec_job_spec` sets `network_none=True` for Slurm under OFFLINE."""
    from weave.lab.engine import LabDaemon

    for idx, (egress, expected_slurm_net_none) in enumerate(
        (
            (EgressProfile.OFFLINE, True),
            (EgressProfile.PACKAGES_ONLY, False),
        )
    ):
        lab_id = f"sl{idx}"
        paths = LabPaths.for_lab(lab_id, weave_home=tmp_path / "w")
        paths.ensure_dirs(create_worktree=True)
        policy = CampaignPolicy(
            lab_id=lab_id,
            task_name="seq2function",
            allowed_backends=["local", "slurm", "colab"],
            allowed_gpus=["H100", "L4"],
            allow_high_burn=True,
            egress_profile=egress,
        )
        _write_policy(paths, policy)
        with LabDB(paths.db_path) as db:
            ws = WorkspaceManager(paths, lab_id=lab_id, db=db)
            ws.init_greenfield({"train.py": "print('ok')\n"})

        slurm_conn = _MockClusterReplayConnector(
            remote_root=tmp_path / f"rem_slurm_{egress.value}",
            backend_name="slurm",
        )
        colab_conn = _MockClusterReplayConnector(
            remote_root=tmp_path / f"rem_colab_{egress.value}",
            backend_name="colab",
        )
        with LabDaemon(paths, sandbox=BwrapSandbox(use_cgroups=False)) as daemon:
            slurm_handle = slurm_conn.provision(
                ResourceSpec(backend="slurm", gpu="H100"), lease_id=f"sl-{egress.value}"
            )
            slurm_job = daemon._build_exec_job_spec(
                job_id=f"job-sl-{egress.value}",
                cmd=["python3", "train.py"],
                params={},
                backend="slurm",
                detach=False,
                connector=slurm_conn,
                handle=slurm_handle,
                prepared=None,
                resolved_uploads=[],
                remote_ckpt_dir=None,
            )
            assert slurm_job.network_none is expected_slurm_net_none

            colab_handle = colab_conn.provision(
                ResourceSpec(backend="colab", gpu="L4"), lease_id=f"co-{egress.value}"
            )
            colab_job = daemon._build_exec_job_spec(
                job_id=f"job-co-{egress.value}",
                cmd=["python3", "train.py"],
                params={},
                backend="colab",
                detach=False,
                connector=colab_conn,
                handle=colab_handle,
                prepared=None,
                resolved_uploads=[],
                remote_ckpt_dir=None,
            )
            assert colab_job.network_none is False
