"""Tests for v0.2.1 grader improvements (#2 single-VM replay, #4 best_single, #5 isolated blend)."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal

import numpy as np
import pandas as pd
import pytest

import weave
import weave.lab._grade_worker as grade_worker
import weave.lab.ensemble as ensemble_mod
import weave.lab.grader as grader_mod
from weave.connectors.base import (
    CapacityQuote,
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
from weave.lab.ensemble import EnsembleMemberSpec, EnsembleSpec
from weave.lab.grader import (
    BlindedGrader,
    GraderError,
    PredictionExecutionError,
    PredictionValidationError,
)
from weave.lab.leases import LeaseManager
from weave.lab.ledger import LedgerStore
from weave.lab.workspace import WorkspaceManager
from weave.paths import LabPaths, SymlinkViolationError, atomic_write_text, hash_directory_tree
from weave.sandbox import BwrapSandbox
from weave.tasks.base import DatasetBundle, PreparedSplitFiles
from weave.tasks.seq2function import TASK as SEQ2FUNC_TASK
from weave.types import (
    CampaignPolicy,
    EvalReceipt,
    FeedbackMode,
    LeaseState,
    ResourceSpec,
    TargetKind,
    canonical_json,
)

_BWRAP_AVAILABLE = BwrapSandbox(use_cgroups=False).is_available()
_WORKTREE_GRADE_WORKER_SCRIPT = Path(grade_worker.__file__).resolve()


def _isolated_python_matches_worktree() -> bool:
    """Return True iff `python -I` imports `weave` from the same source tree as this test."""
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
    """Run worktree `_grade_worker.py` under real `python -I` for pre-merge worktree tests."""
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
        if err_type == "ValueError":
            raise PredictionValidationError(f"Host scorer validation failed: {err_msg}")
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
    """Record every `_invoke_grade_worker` payload, shimming only pre-merge worktree `-I`."""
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


def _exec_inprocess_isolated(
    monkeypatch: pytest.MonkeyPatch,
    payload: dict[str, Any],
) -> dict[str, Any]:
    """Invoke worktree `_grade_worker._execute_request` directly with simulated `isolated=True`."""
    fake_sys = SimpleNamespace(flags=SimpleNamespace(isolated=True), stderr=sys.stderr)
    with monkeypatch.context() as mp:
        mp.setattr(grade_worker, "sys", fake_sys)
        return grade_worker._execute_request(payload)


# ---------------------------------------------------------------------------
# Synthetic seq2function dataset & mock remote connector helpers
# ---------------------------------------------------------------------------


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
            "feat_id": [f"f_{i % 10:02d}" for i in range(n_rows)],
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
class _MockRemoteEvalConnector:
    """Mock remote GPU connector recording provision/terminate/pgid/dir hygiene events."""

    remote_root: Path
    fail_on_eval_tag: str | None = None
    available_budget: float = 200.0
    events: list[tuple[Any, ...]] = field(default_factory=list)
    provisioned_leases: list[str] = field(default_factory=list)
    terminated_leases: list[str] = field(default_factory=list)
    cleaned_pgid_leases: list[str] = field(default_factory=list)
    prepared_eval_dirs: list[tuple[str, str]] = field(default_factory=list)
    removed_eval_dirs: list[tuple[str, str]] = field(default_factory=list)
    _handles: dict[str, WorkerHandle] = field(default_factory=dict)
    _jobs: dict[str, JobStatus] = field(default_factory=dict)
    _job_logs: dict[str, bytes] = field(default_factory=dict)

    @property
    def name(self) -> str:
        return "colab"

    def _map_remote(self, remote_path: str) -> Path:
        return self.remote_root / remote_path.lstrip("/")

    def probe(self, spec: ResourceSpec) -> CapacityQuote:
        self.events.append(("probe", spec.backend, spec.gpu))
        return CapacityQuote(
            backend="colab",
            available=True,
            gpu_shape=spec.gpu,
            estimated_burn_rate_per_hr=1.5,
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
        self.events.append(("provision", lease_id, spec.gpu))
        self.provisioned_leases.append(lease_id)
        handle = WorkerHandle(
            lease_id=lease_id,
            backend="colab",
            worker_ref=f"colab-sess-{lease_id}",
            gpu_shape=spec.gpu,
            work_dir="/content/weave",
            burn_rate_per_hr=1.5,
        )
        self._handles[lease_id] = handle
        self._map_remote(handle.work_dir).mkdir(parents=True, exist_ok=True)
        return handle

    def clean_remote_pgids(self, handle: WorkerHandle) -> int:
        self.events.append(("clean_remote_pgids", handle.lease_id))
        self.cleaned_pgid_leases.append(handle.lease_id)
        return 1

    def prepare_isolated_eval_dir(self, handle: WorkerHandle, eval_id: int | str) -> str:
        remote_dir = f"/content/.weave_evals/eval_{eval_id}_{uuid.uuid4().hex[:6]}"
        self._map_remote(remote_dir).mkdir(parents=True, exist_ok=True)
        self.events.append(("prepare_isolated_eval_dir", handle.lease_id, remote_dir))
        self.prepared_eval_dirs.append((handle.lease_id, remote_dir))
        return remote_dir

    def remove_remote_dir(self, handle: WorkerHandle, remote_dir: str) -> None:
        self.events.append(("remove_remote_dir", handle.lease_id, remote_dir))
        self.removed_eval_dirs.append((handle.lease_id, remote_dir))
        mapped = self._map_remote(remote_dir)
        if mapped.exists():
            shutil.rmtree(mapped)

    def stage_in(
        self,
        handle: WorkerHandle,
        local_src: Path,
        remote_dst: str,
        *,
        cache_sha256: str | None = None,
        exclude_dirs: frozenset[str] = frozenset(),
    ) -> StageManifest:
        _ = (cache_sha256, exclude_dirs)
        self.events.append(("stage_in", handle.lease_id, remote_dst))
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
        self.events.append(("submit", handle.lease_id, job.job_id))
        ref = JobRef(
            job_id=job.job_id,
            lease_id=handle.lease_id,
            backend="colab",
            worker_ref=handle.worker_ref,
            work_dir=handle.work_dir,
        )
        if self.fail_on_eval_tag and self.fail_on_eval_tag in job.job_id:
            self._jobs[job.job_id] = JobStatus(
                job_id=job.job_id,
                state=JobState.FAILED,
                exit_code=1,
                error=f"simulated failure on {self.fail_on_eval_tag}",
            )
            self._job_logs[job.job_id] = b"simulated failure\n"
            return ref

        mapped_cmd: list[str] = []
        for idx, tok in enumerate(job.cmd):
            if idx == 0 and tok in {"python", "python3"}:
                mapped_cmd.append(sys.executable)
            elif tok.startswith("/content/"):
                mapped_cmd.append(str(self._map_remote(tok)))
            else:
                mapped_cmd.append(tok)
        mapped_cwd = (
            self._map_remote(job.cwd) if job.cwd.startswith("/content/") else Path(job.cwd)
        )
        proc = subprocess.run(
            mapped_cmd,
            cwd=str(mapped_cwd),
            capture_output=True,
            check=False,
        )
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

    def poll(self, ref: JobRef) -> JobStatus:
        return self._jobs[ref.job_id]

    def tail_logs(
        self, ref: JobRef, *, offset: int = 0, max_bytes: int = 65536
    ) -> tuple[bytes, int]:
        raw = self._job_logs.get(ref.job_id, b"")
        chunk = raw[offset : offset + max_bytes]
        return chunk, offset + len(chunk)

    def stage_out(
        self, handle: WorkerHandle, remote_src: str, local_dst: Path
    ) -> VerifiedManifest:
        self.events.append(("stage_out", handle.lease_id, remote_src))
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
        return HeartbeatStatus(
            lease_id=handle.lease_id,
            alive=handle.lease_id in self._handles,
            gpu_shape=handle.gpu_shape,
            burn_rate_per_hr=handle.burn_rate_per_hr,
        )

    def terminate(self, handle: WorkerHandle) -> None:
        self.events.append(("terminate", handle.lease_id))
        self.terminated_leases.append(handle.lease_id)
        self._handles.pop(handle.lease_id, None)

    def list_leases(self) -> list[WorkerHandle]:
        return list(self._handles.values())


@dataclass
class _RemoteEnsembleFixture:
    paths: LabPaths
    policy: CampaignPolicy
    prepared: PreparedSplitFiles
    grader: BlindedGrader
    connector: _MockRemoteEvalConnector
    db: LabDB
    global_db: GlobalLeaseDB
    lease_manager: LeaseManager
    member_specs: dict[int, EnsembleMemberSpec]

    def close(self) -> None:
        self.lease_manager.release_lab_leases()
        self.db.close()
        self.global_db.close()


def _create_archived_models_fixture(
    base_dir: Path,
    *,
    lab_id: str,
    model_cfgs: list[dict[str, float]],
    max_compute_budget: float = 20.0,
    seed: int = 101,
) -> _RemoteEnsembleFixture:
    """Create a lab with archived models verified via `WorkspaceManager.archive_eval_artifacts`."""
    paths = LabPaths.for_lab(lab_id, weave_home=base_dir / ".weave")
    paths.ensure_dirs(create_worktree=True)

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

    policy = CampaignPolicy(
        lab_id=lab_id,
        task_name="seq2function",
        primary_metric="fragment_all.pearson_r",
        feedback_mode=FeedbackMode.FULL,
        allowed_backends=["local", "colab"],
        allowed_gpus=["L4", "T4"],
        max_compute_budget=max_compute_budget,
        reserve_budget=25.0,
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

    connector = _MockRemoteEvalConnector(remote_root=base_dir / f"remote_fs_{lab_id}")
    lease_manager = LeaseManager(
        global_db,
        lab_id,
        {"colab": connector},
        max_budget=max_compute_budget,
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

    # Archive each model with real SHA-256 manifests without needing bwrap during setup.
    member_specs: dict[int, EnsembleMemberSpec] = {}
    for eid, cfg in enumerate(model_cfgs, start=1):
        ckpt_dir = paths.worktree_dir / f"ckpt_{eid}"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        (ckpt_dir / "model.json").write_text(json.dumps(cfg), encoding="utf-8")

        snap_dir = paths.scratch_dir / f"setup_snap_{eid}"
        ws.snapshot_code(snap_dir, extra_excludes=(ckpt_dir,))
        manifest = ws.archive_eval_artifacts(eid, snap_dir, ckpt_dir, paths.worktree_dir)
        shutil.rmtree(snap_dir, ignore_errors=True)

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

    return _RemoteEnsembleFixture(
        paths=paths,
        policy=policy,
        prepared=prepared,
        grader=grader,
        connector=connector,
        db=db,
        global_db=global_db,
        lease_manager=lease_manager,
        member_specs=member_specs,
    )


def _make_signed_ensemble_spec(
    *,
    ensemble_id: str,
    lab_id: str,
    members: list[EnsembleMemberSpec],
    best_single_eval_id: int,
    method: Literal["caruana", "simplex", "equal"] = "simplex",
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


# ---------------------------------------------------------------------------
# Improvement #5: `_grade_worker` "blend" mode (direct + real `python -I` CLI)
# ---------------------------------------------------------------------------


def test_grade_worker_blend_mode_scalar_parquet_and_profile_npz_cli_roundtrip(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `_grade_worker` blend mode via `_execute_request` AND real `python -I` `main()`."""
    # 1. Scalar Parquet with permuted row_ids, unnormalized weights, and unit clipping
    s1 = tmp_path / "m1.parquet"
    s2 = tmp_path / "m2.parquet"
    pd.DataFrame(
        {"row_id": ["r0", "r1", "r2"], "y1": [0.2, 0.8, 1.6], "y2": [-0.4, 0.4, 0.6]}
    ).to_parquet(s1, index=False)
    pd.DataFrame(
        {"row_id": ["r2", "r0", "r1"], "y1": [0.8, 0.6, 0.0], "y2": [0.2, 0.8, 0.4]}
    ).to_parquet(s2, index=False)

    out_pq = tmp_path / "nested" / "blended_scalar.parquet"
    res = _exec_inprocess_isolated(
        monkeypatch,
        {
            "mode": "blend",
            "pred_paths": [str(s1), str(s2)],
            "weights": [3.0, 1.0],  # normalizes to [0.75, 0.25]
            "target_kind": TargetKind.SCALAR.value,
            "output_path": str(out_pq),
            "clip_unit_interval": True,
        },
    )
    assert res == {"ok": True, "isolated": True, "output_path": str(out_pq)}
    got_df = pd.read_parquet(out_pq)
    assert got_df["row_id"].tolist() == ["r0", "r1", "r2"]
    np.testing.assert_allclose(got_df["y1"].to_numpy(), [0.3, 0.6, 1.0], atol=1e-12)
    np.testing.assert_allclose(got_df["y2"].to_numpy(), [0.0, 0.4, 0.5], atol=1e-12)

    # 2. Profile 1D windowed .npz via REAL `python -I <worktree _grade_worker.py>` CLI roundtrip
    p1 = tmp_path / "p1.npz"
    p2 = tmp_path / "p2.npz"
    arr1 = np.array(
        [[[0.0, 0.5, 1.0, 1.5]], [[0.2, 0.4, 0.6, 0.8]]],
        dtype=np.float32,
    )
    arr2_canon = np.array(
        [[[1.0, 0.5, 0.0, 0.5]], [[0.8, 0.6, 0.4, 0.2]]],
        dtype=np.float32,
    )
    np.savez(p1, row_id=np.array(["w0", "w1"]), preds=arr1)
    # Reverse window order in p2 to verify row_id alignment inside isolated worker
    np.savez(p2, row_id=np.array(["w1", "w0"]), preds=arr2_canon[::-1])

    out_npz = tmp_path / "blended_prof.npz"
    req_json = tmp_path / "blend_req.json"
    out_json = tmp_path / "blend_out.json"
    req_json.write_text(
        json.dumps(
            {
                "mode": "blend",
                "pred_paths": [str(p1), str(p2)],
                "weights": [0.25, 0.75],
                "target_kind": TargetKind.PROFILE_1D.value,
                "output_path": str(out_npz),
                "clip_unit_interval": True,
            }
        ),
        encoding="utf-8",
    )
    proc = subprocess.run(
        [
            sys.executable,
            "-I",
            str(_WORKTREE_GRADE_WORKER_SCRIPT),
            "--request",
            str(req_json),
            "--output",
            str(out_json),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    cli_res = json.loads(out_json.read_text(encoding="utf-8"))
    assert cli_res == {"ok": True, "isolated": True, "output_path": str(out_npz)}

    with np.load(out_npz, allow_pickle=False) as zf:
        assert [str(x) for x in zf["row_id"].tolist()] == ["w0", "w1"]
        expected_arr = np.clip(0.25 * arr1 + 0.75 * arr2_canon, 0.0, 1.0)
        np.testing.assert_allclose(zf["preds"], expected_arr, atol=1e-6)
        assert zf["preds"].dtype == np.float32

    # 3. Direct non-isolated call MUST fail closed
    if not sys.flags.isolated:
        with pytest.raises(RuntimeError, match="isolated mode"):
            grade_worker._execute_request({"mode": "blend"})


def test_grade_worker_blend_mode_rejects_non_finite_bool_and_symlink_inputs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reject non-finite/bool weights & predictions, non-bool clip flag, and input/output links."""
    good_pq = tmp_path / "good.parquet"
    pd.DataFrame({"row_id": ["r0", "r1"], "y": [0.2, 0.8]}).to_parquet(good_pq, index=False)

    nan_pq = tmp_path / "nan.parquet"
    pd.DataFrame({"row_id": ["r0", "r1"], "y": [0.2, float("nan")]}).to_parquet(
        nan_pq, index=False
    )

    inf_pq = tmp_path / "inf.parquet"
    pd.DataFrame({"row_id": ["r0", "r1"], "y": [0.2, float("inf")]}).to_parquet(
        inf_pq, index=False
    )

    bool_pq = tmp_path / "bool.parquet"
    pd.DataFrame({"row_id": ["r0", "r1"], "y": [True, False]}).to_parquet(bool_pq, index=False)

    nan_npz = tmp_path / "nan.npz"
    np.savez(nan_npz, row_id=np.array(["w0"]), preds=np.array([[[np.nan, 0.1]]], dtype=np.float32))

    bool_npz = tmp_path / "bool.npz"
    np.savez(bool_npz, row_id=np.array(["w0"]), preds=np.array([[[True, False]]], dtype=np.bool_))

    out_pq = tmp_path / "out.parquet"

    # Non-finite, non-positive, and bool weights rejected
    for bad_w in (float("nan"), float("inf"), float("-inf"), 0.0, -0.5, True, False, "0.5"):
        with pytest.raises(ValueError):
            _exec_inprocess_isolated(
                monkeypatch,
                {
                    "mode": "blend",
                    "pred_paths": [str(good_pq)],
                    "weights": [bad_w],
                    "target_kind": "scalar",
                    "output_path": str(out_pq),
                    "clip_unit_interval": False,
                },
            )

    # Non-bool clip_unit_interval rejected
    with pytest.raises(ValueError, match="clip_unit_interval"):
        _exec_inprocess_isolated(
            monkeypatch,
            {
                "mode": "blend",
                "pred_paths": [str(good_pq)],
                "weights": [1.0],
                "target_kind": "scalar",
                "output_path": str(out_pq),
                "clip_unit_interval": 1,
            },
        )

    # Non-finite and bool predictions rejected for both scalar Parquet and profile .npz
    for bad_pred, kind in (
        (nan_pq, "scalar"),
        (inf_pq, "scalar"),
        (bool_pq, "scalar"),
        (nan_npz, "profile_1d"),
        (bool_npz, "profile_1d"),
    ):
        with pytest.raises(ValueError):
            _exec_inprocess_isolated(
                monkeypatch,
                {
                    "mode": "blend",
                    "pred_paths": [str(bad_pred)],
                    "weights": [1.0],
                    "target_kind": kind,
                    "output_path": str(tmp_path / f"bad_{bad_pred.name}"),
                    "clip_unit_interval": False,
                },
            )

    # Symlink in pred_paths rejected with SymlinkViolationError
    sym_in = tmp_path / "sym_in.parquet"
    os.symlink(good_pq, sym_in)
    with pytest.raises(SymlinkViolationError):
        _exec_inprocess_isolated(
            monkeypatch,
            {
                "mode": "blend",
                "pred_paths": [str(sym_in)],
                "weights": [1.0],
                "target_kind": "scalar",
                "output_path": str(out_pq),
                "clip_unit_interval": False,
            },
        )

    # Symlink at output_path and symlink ancestor dir rejected with SymlinkViolationError
    sym_out = tmp_path / "sym_out.parquet"
    os.symlink(tmp_path / "target_out.parquet", sym_out)
    with pytest.raises(SymlinkViolationError):
        _exec_inprocess_isolated(
            monkeypatch,
            {
                "mode": "blend",
                "pred_paths": [str(good_pq)],
                "weights": [1.0],
                "target_kind": "scalar",
                "output_path": str(sym_out),
                "clip_unit_interval": False,
            },
        )

    real_dir = tmp_path / "real_dir"
    real_dir.mkdir()
    sym_dir = tmp_path / "sym_dir"
    os.symlink(real_dir, sym_dir)
    with pytest.raises(SymlinkViolationError):
        _exec_inprocess_isolated(
            monkeypatch,
            {
                "mode": "blend",
                "pred_paths": [str(good_pq)],
                "weights": [1.0],
                "target_kind": "scalar",
                "output_path": str(sym_dir / "nested" / "out.parquet"),
                "clip_unit_interval": False,
            },
        )

    # Verify CLI `main()` under real `python -I` reports error_type cleanly on bad inputs
    bad_req = tmp_path / "bad_cli_req.json"
    bad_out = tmp_path / "bad_cli_out.json"
    bad_req.write_text(
        json.dumps(
            {
                "mode": "blend",
                "pred_paths": [str(sym_in)],
                "weights": [1.0],
                "target_kind": "scalar",
                "output_path": str(out_pq),
                "clip_unit_interval": False,
            }
        ),
        encoding="utf-8",
    )
    proc = subprocess.run(
        [
            sys.executable,
            "-I",
            str(_WORKTREE_GRADE_WORKER_SCRIPT),
            "--request",
            str(bad_req),
            "--output",
            str(bad_out),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 1
    err_obj = json.loads(bad_out.read_text(encoding="utf-8"))
    assert err_obj["ok"] is False
    assert err_obj["isolated"] is True
    assert err_obj["error_type"] == "SymlinkViolationError"


# ---------------------------------------------------------------------------
# Improvement #2 & #5: Single-VM remote replay (3 members) + isolated blending
# ---------------------------------------------------------------------------


def test_single_vm_remote_replay_3_members_ephemeral_and_isolated_blend(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """3-member ensemble with separate_eval_vm=True & allow_over_budget=True boots ONE VM."""
    # True target: 3.0*gc + 4.0*aa - 2.0*cg. Equal 1/3 blend of these 3 reproduces it exactly!
    fx = _create_archived_models_fixture(
        tmp_path,
        lab_id="ens-3m-ephem",
        model_cfgs=[
            {"w_gc": 9.0, "w_aa": 0.0, "w_cg": 0.0, "_val_score": 0.60},
            {"w_gc": 0.0, "w_aa": 12.0, "w_cg": 0.0, "_val_score": 0.55},
            {"w_gc": 0.0, "w_aa": 0.0, "w_cg": -6.0, "_val_score": 0.40},
        ],
        max_compute_budget=5.0,
        seed=111,
    )
    try:
        # Exhaust campaign max_compute_budget so allow_over_budget=True is truly exercised.
        fx.db.insert_eval(
            EvalReceipt(
                eval_id=99,
                lab_id=fx.policy.lab_id,
                phase="research",
                primary_metric=fx.policy.primary_metric,
                primary_score=0.5,
                compute_cost=5.0,
                backend="colab",
            )
        )

        # Ensure host process NEVER calls compute_weighted_predictions in-process!
        assert not hasattr(grader_mod, "compute_weighted_predictions")

        def _forbid_in_process_blend(*args: Any, **kwargs: Any) -> Any:
            raise AssertionError(
                "compute_weighted_predictions must NEVER run in Zone 1 host process!"
            )

        monkeypatch.setattr(ensemble_mod, "compute_weighted_predictions", _forbid_in_process_blend)
        recorded_calls = _spy_grade_worker(monkeypatch, fx.grader)

        members = [
            fx.member_specs[1].model_copy(update={"weight": 1.0 / 3.0}),
            fx.member_specs[2].model_copy(update={"weight": 1.0 / 3.0}),
            fx.member_specs[3].model_copy(update={"weight": 1.0 / 3.0}),
        ]
        spec = _make_signed_ensemble_spec(
            ensemble_id="ens-3m-single-vm",
            lab_id=fx.policy.lab_id,
            members=members,
            best_single_eval_id=1,
            method="equal",
        )
        suites = {
            "heldout_test": fx.prepared.ood_inputs_paths["heldout_test"],
            "synthetic": fx.prepared.ood_inputs_paths["synthetic"],
        }

        result = fx.grader.run_sealed_ensemble_test(
            spec,
            suites,
            backend="colab",
            gpu="L4",
            separate_eval_vm=True,
            allow_over_budget=True,
            task_config_overrides={"require_unit_interval": False},
        )

        # Single VM provisioned ONCE and terminated ONCE for all 3 members!
        assert len(fx.connector.provisioned_leases) == 1
        assert len(fx.connector.terminated_leases) == 1
        ephemeral_lease_id = fx.connector.provisioned_leases[0]
        assert fx.connector.terminated_leases[0] == ephemeral_lease_id

        lease = fx.global_db.get_lease(ephemeral_lease_id)
        assert lease is not None
        assert lease.state == LeaseState.TERMINATED
        assert lease.metadata.get("ephemeral_eval_vm") is True
        assert lease.metadata.get("allow_over_budget") is True

        # Remote pgid hygiene + isolated eval dirs run per manifest (3 manifests) on the 1 VM!
        assert fx.connector.cleaned_pgid_leases == [ephemeral_lease_id] * 3
        assert len(fx.connector.prepared_eval_dirs) == 3
        assert fx.connector.removed_eval_dirs == fx.connector.prepared_eval_dirs

        # Isolated `python -I` worker invoked with mode="blend" for every suite!
        blend_calls = [c for c in recorded_calls if c.get("mode") == "blend"]
        assert len(blend_calls) == 2
        for bc in blend_calls:
            assert len(bc["pred_paths"]) == 3
            assert len(bc["weights"]) == 3
            assert bc["target_kind"] == "scalar"
            assert bc["clip_unit_interval"] is False

        # Combined ensemble achieves near-perfect OOD correlation and beats best single (#1)!
        assert result["gpu_shape"] == "L4"
        assert result["best_single_eval_id"] == 1
        assert set(result["member_suites"].keys()) == {"1", "2", "3"}
        assert result["suites"]["heldout_test"]["primary_score"] > 0.999
        assert result["suites"]["synthetic"]["overall_pearson_r"] > 0.999
        assert result["delta_vs_best_single"]["heldout_test"]["delta"] > 0.15
        assert result["delta_vs_best_single"]["synthetic"]["delta"] > 0.15
    finally:
        fx.close()


def test_single_vm_remote_replay_warm_worker_reuse_and_ephemeral_failure_cleanup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Warm worker acquires/begins/ends job ONCE for 3 members; ephemeral terminates on error."""
    fx = _create_archived_models_fixture(
        tmp_path,
        lab_id="ens-3m-warm",
        model_cfgs=[
            {"w_gc": 9.0, "w_aa": 0.0, "w_cg": 0.0},
            {"w_gc": 0.0, "w_aa": 12.0, "w_cg": 0.0},
            {"w_gc": 0.0, "w_aa": 0.0, "w_cg": -6.0},
        ],
        max_compute_budget=50.0,
        seed=222,
    )
    try:
        _spy_grade_worker(monkeypatch, fx.grader)

        begin_jobs: list[tuple[str, str]] = []
        end_jobs: list[tuple[str, str]] = []
        orig_begin = fx.lease_manager.begin_job
        orig_end = fx.lease_manager.end_job

        def _track_begin(lease_id: str, job_id: str) -> None:
            begin_jobs.append((lease_id, job_id))
            orig_begin(lease_id, job_id)

        def _track_end(
            lease_id: str, job_id: str, *, estimated_cost: float | None = None
        ) -> None:
            end_jobs.append((lease_id, job_id))
            orig_end(lease_id, job_id, estimated_cost=estimated_cost)

        monkeypatch.setattr(fx.lease_manager, "begin_job", _track_begin)
        monkeypatch.setattr(fx.lease_manager, "end_job", _track_end)

        members = [
            fx.member_specs[1].model_copy(update={"weight": 1.0 / 3.0}),
            fx.member_specs[2].model_copy(update={"weight": 1.0 / 3.0}),
            fx.member_specs[3].model_copy(update={"weight": 1.0 / 3.0}),
        ]
        spec = _make_signed_ensemble_spec(
            ensemble_id="ens-3m-warm",
            lab_id=fx.policy.lab_id,
            members=members,
            best_single_eval_id=1,
            method="equal",
        )
        suites = {"heldout_test": fx.prepared.ood_inputs_paths["heldout_test"]}

        # 1. Warm worker path: 1 provision, 1 begin_job, 1 end_job, 0 terminates, 3 pgid cleans
        res = fx.grader.run_sealed_ensemble_test(
            spec,
            suites,
            backend="colab",
            gpu="T4",
            separate_eval_vm=False,
            allow_over_budget=False,
        )
        assert res["suites"]["heldout_test"]["primary_score"] > 0.999
        assert len(fx.connector.provisioned_leases) == 1
        assert len(fx.connector.terminated_leases) == 0
        assert len(begin_jobs) == 1
        assert len(end_jobs) == 1
        assert begin_jobs[0] == end_jobs[0]
        assert len(fx.connector.cleaned_pgid_leases) == 3

        # 2. Ephemeral VM failure mid-batch (member #2 fails): terminates ephemeral VM cleanly ONCE
        fx.connector.provisioned_leases.clear()
        fx.connector.terminated_leases.clear()
        fx.connector.fail_on_eval_tag = "ood2"
        with pytest.raises(PredictionExecutionError, match="simulated failure on ood2"):
            fx.grader.run_sealed_ensemble_test(
                spec,
                suites,
                backend="colab",
                gpu="L4",
                separate_eval_vm=True,
                allow_over_budget=True,
            )
        assert len(fx.connector.provisioned_leases) == 1
        assert fx.connector.terminated_leases == fx.connector.provisioned_leases
        failed_ephem_lease = fx.global_db.get_lease(fx.connector.provisioned_leases[0])
        assert failed_ephem_lease is not None
        assert failed_ephem_lease.state == LeaseState.TERMINATED
    finally:
        fx.close()


# ---------------------------------------------------------------------------
# Improvement #4: Exact replay of pruned `best_single_eval_id` not in members
# ---------------------------------------------------------------------------


def test_pruned_best_single_eval_id_replayed_on_same_vm_and_exact_delta(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pruned best_single_eval_id not in ensemble.members is replayed on the SAME single VM."""
    # True target: 3.0*gc + 4.0*aa - 2.0*cg.
    # - Eval #1 (gc only) + Eval #2 (aa + cg) combine 50/50 to exact r = 1.0!
    # - Eval #3 (strong single model combining gc + aa, r ~ 0.92, > #1 and #2 individually)
    #   is pruned to weight 0 in the ensemble spec, yet remains best_single_eval_id = 3!
    fx = _create_archived_models_fixture(
        tmp_path,
        lab_id="ens-pruned-bs",
        model_cfgs=[
            {"w_gc": 6.0, "w_aa": 0.0, "w_cg": 0.0, "_val_score": 0.60},
            {"w_gc": 0.0, "w_aa": 8.0, "w_cg": -4.0, "_val_score": 0.62},
            {"w_gc": 3.0, "w_aa": 3.5, "w_cg": 0.0, "_val_score": 0.92},
        ],
        max_compute_budget=30.0,
        seed=333,
    )
    try:
        recorded_calls = _spy_grade_worker(monkeypatch, fx.grader)

        def _forbid_in_process_blend(*args: Any, **kwargs: Any) -> Any:
            raise AssertionError("in-process blend must not be called")

        monkeypatch.setattr(ensemble_mod, "compute_weighted_predictions", _forbid_in_process_blend)

        # Ensemble has ONLY members #1 and #2; best_single_eval_id is pruned #3!
        members = [
            fx.member_specs[1].model_copy(update={"weight": 0.5}),
            fx.member_specs[2].model_copy(update={"weight": 0.5}),
        ]
        spec = _make_signed_ensemble_spec(
            ensemble_id="ens-pruned-best-single",
            lab_id=fx.policy.lab_id,
            members=members,
            best_single_eval_id=3,
            method="simplex",
        )
        suites = {
            "heldout_test": fx.prepared.ood_inputs_paths["heldout_test"],
            "synthetic": fx.prepared.ood_inputs_paths["synthetic"],
        }

        result = fx.grader.run_sealed_ensemble_test(
            spec,
            suites,
            backend="colab",
            gpu="L4",
            separate_eval_vm=True,
            allow_over_budget=True,
        )

        # ONE single VM provisioned & terminated for ALL 3 manifests (members 1, 2 + pruned 3)!
        assert len(fx.connector.provisioned_leases) == 1
        assert fx.connector.terminated_leases == fx.connector.provisioned_leases
        assert len(fx.connector.cleaned_pgid_leases) == 3

        # Pruned eval #3 is NEVER added to ensemble members or blend weights!
        assert [m["eval_id"] for m in result["members"]] == [1, 2]
        assert set(result["member_suites"].keys()) == {"1", "2"}
        blend_calls = [c for c in recorded_calls if c.get("mode") == "blend"]
        assert len(blend_calls) == 2
        for bc in blend_calls:
            assert len(bc["pred_paths"]) == 2
            assert bc["weights"] == [0.5, 0.5]

        # Exact baseline is eval #3 (NEVER silently substituted with member #1 or #2)!
        assert result["best_single_eval_id"] == 3
        bs_suites = result["best_single_suites"]
        assert set(bs_suites.keys()) == {"heldout_test", "synthetic"}

        bs_ho = float(bs_suites["heldout_test"]["primary_score"])
        m1_ho = float(result["member_suites"]["1"]["heldout_test"]["primary_score"])
        m2_ho = float(result["member_suites"]["2"]["heldout_test"]["primary_score"])
        ens_ho = float(result["suites"]["heldout_test"]["primary_score"])
        # Eval #3 strictly beats both #1 and #2 individually, so substitution would be obvious!
        assert bs_ho > max(m1_ho, m2_ho) + 0.05
        assert ens_ho > 0.999

        d_ho = result["delta_vs_best_single"]["heldout_test"]
        assert d_ho["best_single_eval_id"] == 3
        assert d_ho["best_single_score"] == pytest.approx(bs_ho, abs=1e-12)
        assert d_ho["ensemble_score"] == pytest.approx(ens_ho, abs=1e-12)
        assert d_ho["delta"] == pytest.approx(ens_ho - bs_ho, abs=1e-12)

        bs_syn = float(bs_suites["synthetic"]["overall_pearson_r"])
        ens_syn = float(result["suites"]["synthetic"]["overall_pearson_r"])
        d_syn = result["delta_vs_best_single"]["synthetic"]
        assert d_syn["best_single_eval_id"] == 3
        assert d_syn["best_single_score"] == pytest.approx(bs_syn, abs=1e-12)
        assert d_syn["delta"] == pytest.approx(ens_syn - bs_syn, abs=1e-12)

        # Verify tampering with pruned best_single_eval_id #3's archive fails closed BEFORE VM boot!
        fx.connector.provisioned_leases.clear()
        archived_pred_3 = fx.paths.archive_dir / "eval_0003" / "code_snapshot" / "predict.py"
        archived_pred_3.chmod(0o600)
        archived_pred_3.write_text("# tampered\n", encoding="utf-8")
        with pytest.raises(GraderError, match="SHA-256 mismatch"):
            fx.grader.run_sealed_ensemble_test(
                spec,
                suites,
                backend="colab",
                gpu="L4",
                separate_eval_vm=True,
                allow_over_budget=True,
            )
        assert fx.connector.provisioned_leases == []
    finally:
        fx.close()


@pytest.mark.skipif(not _BWRAP_AVAILABLE, reason="bwrap unavailable")
def test_local_zone3_replay_manifests_pruned_best_single_and_isolated_blend(
    sandbox_tmp_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify local Zone 3 `_replay_manifests_on_suites`, pruned best_single, & isolated blend."""
    fx = _create_archived_models_fixture(
        sandbox_tmp_dir,
        lab_id="ens-local-bs",
        model_cfgs=[
            {"w_gc": 6.0, "w_aa": 0.0, "w_cg": 0.0, "_val_score": 0.60},
            {"w_gc": 0.0, "w_aa": 8.0, "w_cg": -4.0, "_val_score": 0.62},
            {"w_gc": 3.0, "w_aa": 3.5, "w_cg": 0.0, "_val_score": 0.92},
        ],
        seed=444,
    )
    try:
        recorded_calls = _spy_grade_worker(monkeypatch, fx.grader)

        def _forbid_in_process_blend(*args: Any, **kwargs: Any) -> Any:
            raise AssertionError("in-process blend must not be called")

        monkeypatch.setattr(ensemble_mod, "compute_weighted_predictions", _forbid_in_process_blend)

        members = [
            fx.member_specs[1].model_copy(update={"weight": 0.5}),
            fx.member_specs[2].model_copy(update={"weight": 0.5}),
        ]
        spec = _make_signed_ensemble_spec(
            ensemble_id="ens-local-pruned",
            lab_id=fx.policy.lab_id,
            members=members,
            best_single_eval_id=3,
            method="simplex",
        )
        suites = {"heldout_test": fx.prepared.ood_inputs_paths["heldout_test"]}

        result = fx.grader.run_sealed_ensemble_test(
            spec,
            suites,
            backend="local",
            task_config_overrides={"require_unit_interval": True},
        )
        assert result["best_single_eval_id"] == 3
        assert set(result["member_suites"].keys()) == {"1", "2"}
        assert "heldout_test" in result["best_single_suites"]
        d_ho = result["delta_vs_best_single"]["heldout_test"]
        assert d_ho["best_single_eval_id"] == 3
        assert d_ho["best_single_score"] == pytest.approx(
            result["best_single_suites"]["heldout_test"]["primary_score"], abs=1e-12
        )

        # Verify `clip_unit_interval=True` forwarded to isolated `blend` mode!
        blend_calls = [c for c in recorded_calls if c.get("mode") == "blend"]
        assert len(blend_calls) == 1
        assert blend_calls[0]["clip_unit_interval"] is True

        # Verify single-manifest `_replay_manifest_on_suites` delegation compatibility
        single_res = fx.grader.run_sealed_test(3, suites, backend="local")
        assert single_res["eval_id"] == 3
        assert single_res["suites"]["heldout_test"]["primary_score"] == pytest.approx(
            result["best_single_suites"]["heldout_test"]["primary_score"], abs=1e-12
        )
    finally:
        fx.close()


def test_grade_worker_blend_rejects_symlinked_grandparent_with_existing_child(
    tmp_path: Path,
) -> None:
    """`blend` must reject `/sym_dir/existing_subdir/out.parquet` even if child exists."""
    p1 = tmp_path / "m1.parquet"
    pd.DataFrame({"row_id": ["r0", "r1"], "y": [1.0, 2.0]}).to_parquet(p1, index=False)

    real_target = tmp_path / "real_target"
    existing_sub = real_target / "existing_subdir"
    existing_sub.mkdir(parents=True, exist_ok=True)

    sym_dir = tmp_path / "sym_dir"
    sym_dir.symlink_to(real_target, target_is_directory=True)
    nested_out = sym_dir / "existing_subdir" / "blended.parquet"
    assert nested_out.parent.exists() and not os.path.islink(nested_out.parent)

    payload = {
        "mode": "blend",
        "pred_paths": [str(p1)],
        "weights": [1.0],
        "output_path": str(nested_out),
        "target_kind": "scalar",
        "clip_unit_interval": False,
    }
    req_json = tmp_path / "sym_gp_req.json"
    out_json = tmp_path / "sym_gp_out.json"
    req_json.write_text(json.dumps(payload), encoding="utf-8")
    proc = subprocess.run(
        [
            sys.executable,
            "-I",
            str(_WORKTREE_GRADE_WORKER_SCRIPT),
            "--request",
            str(req_json),
            "--output",
            str(out_json),
        ],
        text=True,
        capture_output=True,
        check=False,
        timeout=30,
    )
    assert proc.returncode != 0
    err = json.loads(out_json.read_text(encoding="utf-8"))
    assert err["ok"] is False
    assert err["error_type"] == "SymlinkViolationError"
    assert not (existing_sub / "blended.parquet").exists()


def test_grade_worker_blend_rejects_symlink_dotdot_escape_without_side_effects(
    tmp_path: Path,
) -> None:
    """`blend` must reject `work/link/../pwn.parquet` and create zero side-effect dirs."""
    p1 = tmp_path / "m1.parquet"
    pd.DataFrame({"row_id": ["r0", "r1"], "y": [1.0, 2.0]}).to_parquet(p1, index=False)

    victim = tmp_path / "victim"
    victim_sub = victim / "sub"
    victim_sub.mkdir(parents=True, exist_ok=True)
    work = tmp_path / "work"
    work.mkdir(parents=True, exist_ok=True)
    link = work / "link"
    link.symlink_to(victim_sub, target_is_directory=True)

    for rel_escape in ("../pwn.parquet", "../side_effect_dir/pwn.parquet"):
        escaped_out = f"{link}/{rel_escape}"
        req_json = tmp_path / f"esc_req_{abs(hash(rel_escape))}.json"
        out_json = tmp_path / f"esc_out_{abs(hash(rel_escape))}.json"
        req_json.write_text(
            json.dumps(
                {
                    "mode": "blend",
                    "pred_paths": [str(p1)],
                    "weights": [1.0],
                    "output_path": escaped_out,
                    "target_kind": "scalar",
                    "clip_unit_interval": False,
                }
            ),
            encoding="utf-8",
        )
        proc = subprocess.run(
            [
                sys.executable,
                "-I",
                str(_WORKTREE_GRADE_WORKER_SCRIPT),
                "--request",
                str(req_json),
                "--output",
                str(out_json),
            ],
            text=True,
            capture_output=True,
            check=False,
            timeout=30,
        )
        assert proc.returncode != 0
        err = json.loads(out_json.read_text(encoding="utf-8"))
        assert err["ok"] is False
        assert err["error_type"] in {"PathContainmentError", "SymlinkViolationError"}

    assert not (victim / "pwn.parquet").exists()
    assert not (victim / "side_effect_dir").exists()
