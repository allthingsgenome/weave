"""Integration tests for blinded Zone 3 & tiered remote GPU grader (`weave.lab.grader`)."""

from __future__ import annotations

import hashlib
import json
import os
import posixpath
import shutil
import stat
import subprocess
import sys
import uuid
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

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
from weave.lab.db import BudgetExceededError, GlobalLeaseDB, LabDB
from weave.lab.grader import (
    BlindedGrader,
    EvalLimitExceededError,
    EvalRequest,
    GraderError,
    PolicyIntegrityError,
    PredictionExecutionError,
    PredictionValidationError,
)
from weave.lab.leases import LeaseManager
from weave.lab.ledger import LedgerStore
from weave.lab.workspace import EvalArchiveManifest, WorkspaceManager
from weave.paths import (
    LabPaths,
    PathContainmentError,
    SymlinkViolationError,
    hash_directory_tree,
)
from weave.sandbox import BwrapSandbox
from weave.tasks.base import DatasetBundle, PreparedSplitFiles
from weave.tasks.seq2function import TASK
from weave.tasks.stats import pearson_r
from weave.types import (
    CampaignPolicy,
    EvalIsolationMode,
    EvalReceipt,
    FeedbackMode,
    IsolationTier,
    LeaseState,
    ResourceSpec,
)

# ---------------------------------------------------------------------------
# Deterministic synthetic seq2function dataset & predictor helpers
# ---------------------------------------------------------------------------


def _make_dna_sequences(rng: np.random.Generator, n: int, length: int = 48) -> list[str]:
    bases = np.array(["A", "C", "G", "T"])
    return ["".join(bases[rng.integers(0, 4, size=length)].tolist()) for _ in range(n)]


def _gc_signal(seq: str) -> float:
    s = seq.upper()
    return (s.count("G") + s.count("C")) / max(1, len(s))


def _build_prepared_dataset(
    paths: LabPaths,
    *,
    include_ood: bool = False,
    seed: int = 19,
) -> tuple[PreparedSplitFiles, pd.DataFrame]:
    """Create a clean, deterministic train/val (+ optional 4 OOD suites) dataset."""
    rng = np.random.default_rng(seed)
    raw_dir = paths.lab_home / "raw_inputs"
    raw_dir.mkdir(parents=True, exist_ok=True)

    n_train = 40
    n_val = 36
    train_seqs = _make_dna_sequences(rng, n_train, 48)
    val_seqs = _make_dna_sequences(rng, n_val, 48)

    train_y = np.array([3.0 * _gc_signal(s) - 1.0 for s in train_seqs], dtype=np.float64)
    val_y = np.array([3.0 * _gc_signal(s) - 1.0 for s in val_seqs], dtype=np.float64)
    val_y += rng.normal(0.0, 0.03, size=n_val)

    train_df = pd.DataFrame(
        {
            "row_id": [f"tr_{i}" for i in range(n_train)],
            "sequence": train_seqs,
            "feat_id": [f"tr_feat_{i // 2}" for i in range(n_train)],
            "chrom": ["chr1"] * n_train,
            "sense": ["+" if i % 2 == 0 else "-" for i in range(n_train)],
            "target": train_y,
        }
    )
    val_df = pd.DataFrame(
        {
            "row_id": [f"va_{i}" for i in range(n_val)],
            "sequence": val_seqs,
            "feat_id": [f"va_feat_{i // 3}" for i in range(n_val)],
            "chrom": ["chr2"] * n_val,
            "sense": ["+" if i % 2 == 0 else "-" for i in range(n_val)],
            "target": val_y,
        }
    )

    train_path = raw_dir / "train.parquet"
    val_path = raw_dir / "val.parquet"
    train_df.to_parquet(train_path, index=False)
    val_df.to_parquet(val_path, index=False)

    ood_paths: dict[str, Path] = {}
    if include_ood:
        # 1. heldout_test
        ho_seqs = _make_dna_sequences(rng, 24, 48)
        ho_df = pd.DataFrame(
            {
                "row_id": [f"ho_{i}" for i in range(24)],
                "sequence": ho_seqs,
                "feat_id": [f"ho_feat_{i // 2}" for i in range(24)],
                "chrom": ["chr3"] * 24,
                "sense": ["+" if i % 2 == 0 else "-" for i in range(24)],
                "target": [
                    3.0 * _gc_signal(s) - 1.0 + 0.01 * (i % 3) for i, s in enumerate(ho_seqs)
                ],
            }
        )
        ho_path = raw_dir / "heldout_test.parquet"
        ho_df.to_parquet(ho_path, index=False)
        ood_paths["heldout_test"] = ho_path

        # 2. ism
        ism_seqs = _make_dna_sequences(rng, 20, 48)
        ism_df = pd.DataFrame(
            {
                "row_id": [f"ism_{i}" for i in range(20)],
                "promoter_id": [f"prom_{i // 5}" for i in range(20)],
                "sequence": ism_seqs,
                "target": [3.0 * _gc_signal(s) - 1.0 for s in ism_seqs],
            }
        )
        ism_path = raw_dir / "ism.parquet"
        ism_df.to_parquet(ism_path, index=False)
        ood_paths["ism"] = ism_path

        # 3. motif_grammar
        mg_seqs = _make_dna_sequences(rng, 20, 48)
        mg_df = pd.DataFrame(
            {
                "row_id": [f"mg_{i}" for i in range(20)],
                "profile_id": [f"prof_{i // 5}" for i in range(20)],
                "sequence": mg_seqs,
                "target": [3.0 * _gc_signal(s) - 1.0 for s in mg_seqs],
            }
        )
        mg_path = raw_dir / "motif_grammar.parquet"
        mg_df.to_parquet(mg_path, index=False)
        ood_paths["motif_grammar"] = mg_path

        # 4. synthetic
        syn_seqs = [
            *_make_dna_sequences(rng, 10, 32),
            *_make_dna_sequences(rng, 10, 64),
        ]
        syn_df = pd.DataFrame(
            {
                "row_id": [f"syn_{i}" for i in range(20)],
                "length_bucket": ["short"] * 10 + ["long"] * 10,
                "sequence": syn_seqs,
                "target": [3.0 * _gc_signal(s) - 1.0 for s in syn_seqs],
            }
        )
        syn_path = raw_dir / "synthetic.parquet"
        syn_df.to_parquet(syn_path, index=False)
        ood_paths["synthetic"] = syn_path

    public_dir = paths.lab_home / "public"
    prepared = TASK.prepare_dataset(
        DatasetBundle(train_path=train_path, val_path=val_path, ood_paths=ood_paths),
        public_dir=public_dir,
        sealed_dir=paths.sealed_dir,
        seed=seed,
    )
    return prepared, val_df


_GC_PREDICT_SCRIPT = """from __future__ import annotations

import argparse
import json
import os
import socket
from pathlib import Path

import numpy as np
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    df = pd.read_parquet(args.input)

    # Guardrail verification: labels must NEVER exist in input!
    if "target" in df.columns:
        raise RuntimeError("LEAKAGE: target column present in predict.py input!")

    # Optional isolation checks when running in local Zone 3
    if os.environ.get("WEAVE_EVAL_ZONE") == "3":
        if Path("/run/weave/egress.sock").exists() or Path("/run/weave/broker.sock").exists():
            raise RuntimeError("ISOLATION_VIOLATION: UDS socket mounted in Zone 3!")
        try:
            sock = socket.create_connection(("1.1.1.1", 53), timeout=0.3)
            sock.close()
            raise RuntimeError("ISOLATION_VIOLATION: external network reachable in Zone 3!")
        except OSError:
            pass

    cfg = json.loads((args.checkpoint / "checkpoint.json").read_text(encoding="utf-8"))
    slope = float(cfg.get("slope", 3.0))
    bias = float(cfg.get("bias", -1.0))

    preds = []
    for seq in df["sequence"].tolist():
        s = str(seq).upper()
        gc = (s.count("G") + s.count("C")) / max(1, len(s))
        preds.append(slope * gc + bias)

    out_df = pd.DataFrame(
        {
            "row_id": df["row_id"].tolist(),
            "target": np.asarray(preds, dtype=np.float64),
        }
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_parquet(args.output, index=False)


if __name__ == "__main__":
    main()
"""


def _write_checkpoint(ckpt_dir: Path, *, slope: float = 3.0, bias: float = -1.0) -> Path:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    (ckpt_dir / "checkpoint.json").write_text(
        json.dumps({"slope": slope, "bias": bias, "target_columns": ["target"]}),
        encoding="utf-8",
    )
    return ckpt_dir


@dataclass
class _LabFixture:
    paths: LabPaths
    policy: CampaignPolicy
    db: LabDB
    global_db: GlobalLeaseDB
    ledger: LedgerStore
    workspace: WorkspaceManager
    lease_manager: LeaseManager
    sandbox: BwrapSandbox
    prepared: PreparedSplitFiles
    val_df: pd.DataFrame

    def close(self) -> None:
        self.lease_manager.release_lab_leases()
        self.db.close()
        self.global_db.close()


def _create_lab_fixture(
    tmp_lab_paths: LabPaths,
    *,
    policy_overrides: dict[str, Any] | None = None,
    connectors: dict[str, Any] | None = None,
    include_ood: bool = False,
    predict_script: str = _GC_PREDICT_SCRIPT,
    extra_files: dict[str, str] | None = None,
) -> _LabFixture:
    tmp_lab_paths.ensure_dirs(create_worktree=False)
    policy_kwargs: dict[str, Any] = {
        "lab_id": "test-lab",
        "task_name": "seq2function",
        "primary_metric": "fragment_all.pearson_r",
        "higher_is_better": True,
        "allowed_backends": ["local"],
        "max_val_evals": 10,
        "baseline_max_evals": 3,
        "feedback_mode": FeedbackMode.FULL,
        "eval_isolation_mode": EvalIsolationMode.STRICT_BLIND,
        "rc_consistency_enabled": True,
    }
    if policy_overrides:
        policy_kwargs.update(policy_overrides)
    policy = CampaignPolicy(**policy_kwargs)

    # Persist host-anchored policy + sha256
    tmp_lab_paths.policy_path.write_text(policy.canonical_json() + "\n", encoding="utf-8")
    tmp_lab_paths.policy_sha256_path.write_text(policy.canonical_sha256() + "\n", encoding="utf-8")

    db = LabDB(tmp_lab_paths.db_path)
    global_db = GlobalLeaseDB(tmp_lab_paths.global_leases_db)
    ledger = LedgerStore(tmp_lab_paths, db, policy.feedback_mode)
    workspace = WorkspaceManager(tmp_lab_paths, lab_id=policy.lab_id, db=db)

    templates: dict[str, str] = {
        "predict.py": predict_script,
        "requirements.txt": "numpy\npandas\npyarrow\n",
    }
    if extra_files:
        templates.update(extra_files)
    workspace.init_greenfield(templates)

    prepared, val_df = _build_prepared_dataset(tmp_lab_paths, include_ood=include_ood)
    db.set_meta("prepared_splits", prepared.model_dump(mode="json"))

    # Anchor trivial floor so SBS can be computed if reference_score is set
    trivial = TASK.compute_trivial_floor(prepared, primary_metric=policy.primary_metric)
    ledger.write_anchors({"trivial": trivial})

    lease_manager = LeaseManager(
        global_db,
        policy.lab_id,
        connectors or {},
        max_budget=max(100.0, policy.max_compute_budget),
        reserve_budget=policy.reserve_budget,
        auto_start_reaper=False,
    )
    sandbox = BwrapSandbox(use_cgroups=False)
    return _LabFixture(
        paths=tmp_lab_paths,
        policy=policy,
        db=db,
        global_db=global_db,
        ledger=ledger,
        workspace=workspace,
        lease_manager=lease_manager,
        sandbox=sandbox,
        prepared=prepared,
        val_df=val_df,
    )


# ---------------------------------------------------------------------------
# Mock remote ColabConnector implementing ComputeConnector + RemoteEvalConnector
# ---------------------------------------------------------------------------


@dataclass
class _MockColabConnector:
    """In-process mock remote GPU connector recording exact call sequence & fs isolation."""

    remote_root: Path
    fail_on_submit: bool = False
    fail_on_remove_dir: bool = False
    hang_on_poll: bool = False
    available_budget: float = 200.0
    on_provision: Callable[[str], None] | None = None
    events: list[tuple[Any, ...]] = field(default_factory=list)
    staged_in_paths: list[tuple[str, str, Path]] = field(default_factory=list)
    staged_in_cache_shas: list[tuple[str, str, str | None]] = field(default_factory=list)
    removed_dirs: list[str] = field(default_factory=list)
    terminated_leases: list[str] = field(default_factory=list)
    _handles: dict[str, WorkerHandle] = field(default_factory=dict)
    _jobs: dict[str, JobStatus] = field(default_factory=dict)
    _job_logs: dict[str, bytes] = field(default_factory=dict)

    @property
    def name(self) -> str:
        return "colab"

    def _map_remote(self, remote_path: str) -> Path:
        rel = remote_path.lstrip("/")
        return self.remote_root / rel

    def seed_remote_dir(self, remote_path: str, local_src: Path) -> None:
        dst = self._map_remote(remote_path)
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(local_src, dst)

    def seed_remote_file(self, remote_path: str, content: bytes) -> None:
        dst = self._map_remote(remote_path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(content)

    def probe(self, spec: ResourceSpec) -> CapacityQuote:
        self.events.append(("probe", spec.backend, spec.gpu))
        return CapacityQuote(
            backend="colab",
            available=True,
            gpu_shape=spec.gpu,
            estimated_burn_rate_per_hr=1.13,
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
        if self.on_provision is not None:
            self.on_provision(lease_id)
        self.events.append(("provision", lease_id, spec.gpu))
        handle = WorkerHandle(
            lease_id=lease_id,
            backend="colab",
            worker_ref=f"colab-sess-{lease_id}",
            gpu_shape=spec.gpu,
            work_dir="/content/weave",
            burn_rate_per_hr=1.13,
        )
        self._handles[lease_id] = handle
        self._map_remote(handle.work_dir).mkdir(parents=True, exist_ok=True)
        return handle

    def clean_remote_pgids(self, handle: WorkerHandle) -> int:
        self.events.append(("clean_remote_pgids", handle.lease_id))
        return 1

    def prepare_isolated_eval_dir(self, handle: WorkerHandle, eval_id: int | str) -> str:
        remote_dir = f"/content/.weave_evals/eval_{eval_id}_{uuid.uuid4().hex[:6]}"
        self._map_remote(remote_dir).mkdir(parents=True, exist_ok=True)
        self.events.append(("prepare_isolated_eval_dir", handle.lease_id, remote_dir))
        return remote_dir

    def remove_remote_dir(self, handle: WorkerHandle, remote_dir: str) -> None:
        self.events.append(("remove_remote_dir", handle.lease_id, remote_dir))
        if self.fail_on_remove_dir:
            raise RuntimeError(f"simulated remove_remote_dir failure on {remote_dir}")
        self.removed_dirs.append(remote_dir)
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
        self.events.append(("stage_in", handle.lease_id, remote_dst, local_src.name))
        self.staged_in_paths.append((handle.lease_id, remote_dst, local_src))
        self.staged_in_cache_shas.append((handle.lease_id, remote_dst, cache_sha256))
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
        sha = hash_directory_tree(dst)
        return StageManifest(
            remote_path=remote_dst,
            local_path=local_src,
            sha256=sha,
            total_bytes=1024,
            file_count=sum(1 for p in dst.rglob("*") if p.is_file()),
        )

    def submit(self, handle: WorkerHandle, job: JobSpec) -> JobRef:
        self.events.append(("submit", handle.lease_id, list(job.cmd)))
        ref = JobRef(
            job_id=job.job_id,
            lease_id=handle.lease_id,
            backend="colab",
            worker_ref=handle.worker_ref,
            work_dir=handle.work_dir,
        )
        if self.hang_on_poll:
            self._jobs[job.job_id] = JobStatus(job_id=job.job_id, state=JobState.RUNNING)
            self._job_logs[job.job_id] = b""
            return ref
        if self.fail_on_submit:
            self._jobs[job.job_id] = JobStatus(
                job_id=job.job_id,
                state=JobState.FAILED,
                exit_code=1,
                error="simulated remote predict failure",
            )
            self._job_logs[job.job_id] = b"simulated remote predict failure\n"
            return ref

        # Translate `/content/...` paths in cmd & cwd to local mock remote filesystem and run!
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
        self,
        ref: JobRef,
        *,
        offset: int = 0,
        max_bytes: int = 65536,
    ) -> tuple[bytes, int]:
        raw = self._job_logs.get(ref.job_id, b"")
        chunk = raw[offset : offset + max_bytes]
        return chunk, offset + len(chunk)

    def stage_out(
        self,
        handle: WorkerHandle,
        remote_src: str,
        local_dst: Path,
    ) -> VerifiedManifest:
        self.events.append(("stage_out", handle.lease_id, remote_src))
        src = self._map_remote(remote_src)
        if not src.exists():
            raise FileNotFoundError(f"Mock remote path missing: {remote_src}")
        if src.is_file():
            target = local_dst / posixpath.basename(remote_src) if local_dst.is_dir() else local_dst
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, target)
            sha = hashlib.sha256(target.read_bytes()).hexdigest()
            return VerifiedManifest(
                remote_path=remote_src,
                local_path=target,
                sha256=sha,
                total_bytes=target.stat().st_size,
                file_count=1,
                verified=True,
            )
        if local_dst.exists():
            shutil.rmtree(local_dst)
        shutil.copytree(src, local_dst)
        sha = hash_directory_tree(local_dst)
        total_bytes = sum(p.stat().st_size for p in local_dst.rglob("*") if p.is_file())
        file_count = sum(1 for p in local_dst.rglob("*") if p.is_file())
        return VerifiedManifest(
            remote_path=remote_src,
            local_path=local_dst,
            sha256=sha,
            total_bytes=total_bytes,
            file_count=file_count,
            verified=True,
        )

    def heartbeat(self, handle: WorkerHandle) -> HeartbeatStatus:
        alive = handle.lease_id in self._handles
        return HeartbeatStatus(
            lease_id=handle.lease_id,
            alive=alive,
            gpu_shape=handle.gpu_shape,
            burn_rate_per_hr=handle.burn_rate_per_hr,
        )

    def terminate(self, handle: WorkerHandle) -> None:
        self.events.append(("terminate", handle.lease_id))
        self.terminated_leases.append(handle.lease_id)
        self._handles.pop(handle.lease_id, None)

    def list_leases(self) -> list[WorkerHandle]:
        return list(self._handles.values())


# ---------------------------------------------------------------------------
# 1. Local Zone 3 live BwrapSandbox test
# ---------------------------------------------------------------------------


def test_local_zone3_eval_runs_predict_networkless_unpermutes_and_commits_ledger_before_returning(
    tmp_lab_paths: LabPaths,
) -> None:
    fx = _create_lab_fixture(
        tmp_lab_paths,
        policy_overrides={"reference_score": 0.99},
    )
    try:
        # Confirm permutation is genuinely non-identity
        val_inputs = pd.read_parquet(fx.prepared.val_inputs_path)
        val_labels = pd.read_parquet(fx.prepared.val_labels_path)
        assert "target" not in val_inputs.columns
        assert val_inputs["row_id"].tolist() != val_labels["row_id"].tolist()

        # Also drop a local .pixi marker dir in worktree to verify Zone 3 mounts it :ro cleanly
        (fx.paths.worktree_dir / ".pixi").mkdir(exist_ok=True)
        (fx.paths.worktree_dir / ".pixi" / "marker.txt").write_text("ok", encoding="utf-8")

        _write_checkpoint(fx.paths.worktree_dir / "checkpoints" / "m1", slope=3.0, bias=-1.0)

        # Spy on ledger.append_eval to assert atomic commit happens BEFORE run_val_eval returns
        ledger_committed_before_return = False
        orig_append = fx.ledger.append_eval

        def _spy_append(*args: Any, **kwargs: Any) -> Any:
            nonlocal ledger_committed_before_return
            res = orig_append(*args, **kwargs)
            ok, count, err = fx.ledger.verify_chain()
            assert ok and count == 1 and err is None
            ledger_committed_before_return = True
            return res

        fx.ledger.append_eval = _spy_append  # type: ignore[method-assign]

        grader = BlindedGrader(
            fx.paths,
            fx.policy,
            TASK,
            fx.sandbox,
            fx.workspace,
            fx.ledger,
            fx.lease_manager,
            n_bootstrap_resamples=200,
        )
        raw_receipt, agent_receipt = grader.run_val_eval(
            EvalRequest(
                phase="research",
                checkpoint="checkpoints/m1",
                preds=None,
                backend="local",
            )
        )

        assert ledger_committed_before_return is True
        assert raw_receipt.eval_id == 1
        assert agent_receipt == raw_receipt
        assert raw_receipt.primary_metric == "fragment_all.pearson_r"
        assert raw_receipt.higher_is_better is True
        assert raw_receipt.redacted is False
        assert raw_receipt.backend == "local"
        assert raw_receipt.isolation_tier == IsolationTier.TIER_A_STRICT
        assert raw_receipt.eval_isolation_mode == EvalIsolationMode.STRICT_BLIND
        assert raw_receipt.code_tree_sha256 is not None and len(raw_receipt.code_tree_sha256) == 64
        assert (
            raw_receipt.checkpoint_sha256 is not None and len(raw_receipt.checkpoint_sha256) == 64
        )
        assert raw_receipt.ckpt_mb > 0.0
        assert raw_receipt.infer_s >= 0.0

        # Verify exact un-permutation accuracy against ground truth
        expected_preds = np.array(
            [3.0 * _gc_signal(s) - 1.0 for s in val_labels["sequence"].tolist()],
            dtype=np.float64,
        )
        expected_r = pearson_r(val_labels["target"].to_numpy(dtype=np.float64), expected_preds)
        assert expected_r is not None and expected_r > 0.95
        assert raw_receipt.primary_score is not None
        assert raw_receipt.primary_score == pytest.approx(expected_r, abs=1e-9)

        # Verify rc_consistency was executed on rc_val_inputs and is ~1.0 (GC is RC-invariant!)
        rc_metrics = raw_receipt.secondary_metrics.get("rc_consistency")
        assert isinstance(rc_metrics, dict)
        assert rc_metrics["pearson_r"] == pytest.approx(1.0, abs=1e-9)

        # Verify SBS computed against trivial floor and reference_score
        assert raw_receipt.sbs_score is not None and raw_receipt.sbs_score > 0.9

        # Verify ledger & Zone 2 :ro mirror updated atomically
        ok, count, err = fx.ledger.verify_chain()
        assert (ok, count, err) == (True, 1, None)
        assert (fx.paths.records_dir / "ledger.jsonl").exists()
        assert (fx.paths.records_dir / "results.tsv").exists()
        assert (fx.paths.records_dir / "receipts" / "eval_0001.json").exists()

        # Verify archive manifest exists and does NOT contain .pixi directory
        archive_dir = fx.paths.archive_dir / "eval_0001"
        assert (archive_dir / "manifest.json").exists()
        assert not (archive_dir / "code_snapshot" / ".pixi").exists()
        assert (archive_dir / "val_preds_unpermuted.parquet").is_file()
    finally:
        fx.close()


# ---------------------------------------------------------------------------
# 2. Isolated host `python -I` scoring immune to workspace sitecustomize.py
# ---------------------------------------------------------------------------


def test_grader_runs_scoring_in_isolated_python_dash_I_immune_to_workspace_sitecustomize(
    tmp_lab_paths: LabPaths,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fx = _create_lab_fixture(tmp_lab_paths)
    try:
        marker_file = fx.paths.lab_home / "pwned_marker.txt"
        evil_sitecustomize = (
            "from pathlib import Path\n"
            f"Path({str(marker_file)!r}).write_text('PWNED', encoding='utf-8')\n"
            "raise RuntimeError('WORKSPACE_SITECUSTOMIZE_HIJACK')\n"
        )
        # Drop malicious sitecustomize.py & usercustomize.py & weave.py directly in worktree
        (fx.paths.worktree_dir / "sitecustomize.py").write_text(
            evil_sitecustomize, encoding="utf-8"
        )
        (fx.paths.worktree_dir / "usercustomize.py").write_text(
            evil_sitecustomize, encoding="utf-8"
        )
        (fx.paths.worktree_dir / "weave.py").write_text(evil_sitecustomize, encoding="utf-8")

        _write_checkpoint(fx.paths.worktree_dir / "checkpoints" / "m1", slope=3.0, bias=-1.0)

        # Poison parent environment & CWD with worktree PYTHONPATH, PYTHONSTARTUP, and LD_PRELOAD!
        monkeypatch.setenv("PYTHONPATH", str(fx.paths.worktree_dir))
        monkeypatch.setenv("PYTHONSTARTUP", str(fx.paths.worktree_dir / "sitecustomize.py"))
        monkeypatch.setenv("LD_PRELOAD", "/nonexistent/libevil_hijack.so")
        monkeypatch.chdir(fx.paths.worktree_dir)

        # Verify that without `-I`, Python with poisoned PYTHONPATH WOULD explode on sitecustomize!
        poison_probe = subprocess.run(
            [sys.executable, "-c", "print('ok')"],
            cwd=str(fx.paths.worktree_dir),
            capture_output=True,
            text=True,
            check=False,
        )
        assert poison_probe.returncode != 0 or "WORKSPACE_SITECUSTOMIZE_HIJACK" in (
            poison_probe.stderr + poison_probe.stdout
        )

        # Clean up marker if the negative probe triggered it
        marker_file.unlink(missing_ok=True)

        grader = BlindedGrader(
            fx.paths,
            fx.policy,
            TASK,
            fx.sandbox,
            fx.workspace,
            fx.ledger,
            fx.lease_manager,
            n_bootstrap_resamples=100,
        )
        raw_receipt, _ = grader.run_val_eval(
            EvalRequest(phase="research", checkpoint="checkpoints/m1", preds=None, backend="local")
        )

        # Host scorer ignored sitecustomize.py, usercustomize.py, weave.py, and LD_PRELOAD
        assert not marker_file.exists()
        assert raw_receipt.primary_score is not None and raw_receipt.primary_score > 0.95
    finally:
        fx.close()


# ---------------------------------------------------------------------------
# 3. Enforces max_val_evals, baseline_max_evals, Ladder, and Thresholdout OOF
# ---------------------------------------------------------------------------


def test_grader_enforces_max_val_evals_and_thresholdout_mandatory_oof_score(
    tmp_lab_paths: LabPaths,
) -> None:
    # Part A: Thresholdout mandatory oof_score + max_val_evals + baseline_max_evals
    fx = _create_lab_fixture(
        tmp_lab_paths,
        policy_overrides={
            "max_val_evals": 2,
            "baseline_max_evals": 1,
            "feedback_mode": FeedbackMode.THRESHOLDOUT,
            "thresholdout_threshold": 0.05,
            "thresholdout_sigma": 0.0,
            "rc_consistency_enabled": False,
        },
    )
    try:
        _write_checkpoint(fx.paths.worktree_dir / "checkpoints" / "m1", slope=3.0, bias=-1.0)
        grader = BlindedGrader(
            fx.paths,
            fx.policy,
            TASK,
            fx.sandbox,
            fx.workspace,
            fx.ledger,
            fx.lease_manager,
            n_bootstrap_resamples=50,
            thresholdout_rng=np.random.default_rng(7),
        )

        # Missing oof_score in thresholdout mode MUST fail closed BEFORE running predict.py
        with pytest.raises((ValueError, GraderError)):
            grader.run_val_eval(
                EvalRequest(
                    phase="research",
                    checkpoint="checkpoints/m1",
                    preds=None,
                    oof_score=None,
                )
            )
        assert fx.db.count_evals() == 0

        # Baseline eval 1 succeeds and does NOT count against research max_val_evals
        raw_b, agent_b = grader.run_val_eval(
            EvalRequest(
                phase="baseline",
                checkpoint="checkpoints/m1",
                preds=None,
                oof_score=0.98,
            )
        )
        assert raw_b.phase == "baseline"
        assert raw_b.primary_score is not None and raw_b.primary_score > 0.95
        assert agent_b.redacted is True
        assert agent_b.secondary_metrics == {}
        assert agent_b.oof_val_gap is None
        assert agent_b.primary_score == pytest.approx(0.98, abs=1e-12)

        # Baseline eval 2 exceeds baseline_max_evals=1 -> fail closed
        with pytest.raises(EvalLimitExceededError):
            grader.run_val_eval(
                EvalRequest(
                    phase="baseline",
                    checkpoint="checkpoints/m1",
                    preds=None,
                    oof_score=0.98,
                )
            )
        assert fx.db.count_evals(phases=("baseline",)) == 1

        # Research eval 1 (within threshold -> returns oof_score)
        raw_1, agent_1 = grader.run_val_eval(
            EvalRequest(
                phase="research",
                checkpoint="checkpoints/m1",
                preds=None,
                oof_score=0.98,
            )
        )
        assert raw_1.primary_score is not None
        assert agent_1.primary_score == pytest.approx(0.98, abs=1e-12)
        assert agent_1.feedback_message == "thresholdout_within_threshold"
        assert agent_1.oof_val_gap is None
        assert agent_1.oof_val_gap_band is None

        # Research eval 2 (diverging from val_score by > 0.05 -> returns thresholdout val_score)
        raw_2, agent_2 = grader.run_val_eval(
            EvalRequest(
                phase="research",
                checkpoint="checkpoints/m1",
                preds=None,
                oof_score=0.20,
            )
        )
        assert raw_2.primary_score is not None
        assert agent_2.primary_score == pytest.approx(raw_2.primary_score, abs=1e-12)
        assert agent_2.feedback_message == "thresholdout_diverged_noised"
        assert agent_2.secondary_metrics == {}
        assert agent_2.oof_val_gap is None
        assert agent_2.oof_val_gap_band is None

        # Verify sanitized ledger mirror exists and hides raw secondary metrics / oof_val_gap
        ok_raw, cnt_raw, _ = fx.ledger.verify_chain()
        ok_san, cnt_san, _ = fx.ledger.verify_chain(fx.paths.sanitized_ledger_path)
        assert ok_raw and cnt_raw == 3
        assert ok_san and cnt_san == 3

        # Research eval 3 exceeds max_val_evals=2 -> fail closed BEFORE running predict.py
        with pytest.raises(EvalLimitExceededError):
            grader.run_val_eval(
                EvalRequest(
                    phase="research",
                    checkpoint="checkpoints/m1",
                    preds=None,
                    oof_score=0.98,
                )
            )
        assert fx.db.count_evals(phases=("research",)) == 2
    finally:
        fx.close()

    # Part B: Ladder feedback gating (reveal only when improving by >= ladder_step)
    ladder_paths = LabPaths.for_lab("ladder-lab", weave_home=tmp_lab_paths.lab_home.parent.parent)
    fx_lad = _create_lab_fixture(
        ladder_paths,
        policy_overrides={
            "lab_id": "ladder-lab",
            "feedback_mode": FeedbackMode.LADDER,
            "ladder_step": 0.05,
            "rc_consistency_enabled": False,
        },
    )
    try:
        _write_checkpoint(fx_lad.paths.worktree_dir / "checkpoints" / "m1", slope=3.0, bias=-1.0)
        lad_grader = BlindedGrader(
            fx_lad.paths,
            fx_lad.policy,
            TASK,
            fx_lad.sandbox,
            fx_lad.workspace,
            fx_lad.ledger,
            fx_lad.lease_manager,
            n_bootstrap_resamples=50,
        )
        # First eval always reveals initial score
        raw_l1, agent_l1 = lad_grader.run_val_eval(
            EvalRequest(phase="research", checkpoint="checkpoints/m1", preds=None, oof_score=0.97)
        )
        assert agent_l1.redacted is False
        assert agent_l1.primary_score == raw_l1.primary_score

        # Second eval with identical score does not beat best + 0.05 -> redacted!
        raw_l2, agent_l2 = lad_grader.run_val_eval(
            EvalRequest(phase="research", checkpoint="checkpoints/m1", preds=None, oof_score=0.97)
        )
        assert raw_l2.primary_score is not None and raw_l2.redacted is False
        assert agent_l2.redacted is True
        assert agent_l2.primary_score is None
        assert agent_l2.feedback_message == "no_significant_improvement"
        assert agent_l2.secondary_metrics == {}
        assert agent_l2.oof_val_gap is None
        assert agent_l2.oof_val_gap_band is None
        assert agent_l2.ckpt_mb > 0.0
        tsv_path = fx_lad.paths.sanitized_records_dir / "sanitized_results.tsv"
        tsv_lines = tsv_path.read_text(encoding="utf-8").splitlines()
        assert len(tsv_lines) >= 3
        header_cols = tsv_lines[0].split("\t")
        gap_band_idx = header_cols.index("oof_val_gap_band")
        row2_cols = tsv_lines[2].split("\t")
        assert row2_cols[gap_band_idx] == "REDACTED"
    finally:
        fx_lad.close()


# ---------------------------------------------------------------------------
# 4. Remote GPU strict-blind: PGID cleanup, isolated dir, direct ckpt eval, separate VM
# ---------------------------------------------------------------------------


def test_grader_remote_strict_blind_cleans_pgids_stages_isolated_dir_and_archives_ckpt_after_eval(
    tmp_lab_paths: LabPaths,
) -> None:
    remote_fs = tmp_lab_paths.lab_home.parent / "mock_colab_fs"
    remote_fs.mkdir(parents=True, exist_ok=True)
    mock_colab = _MockColabConnector(remote_root=remote_fs)

    fx = _create_lab_fixture(
        tmp_lab_paths,
        policy_overrides={
            "allowed_backends": ["local", "colab"],
            "allowed_gpus": ["T4", "A100"],
            "max_compute_budget": 100.0,
            "reserve_budget": 10.0,
            "rc_consistency_enabled": True,
        },
        connectors={"colab": mock_colab},
    )
    try:
        # Seed a trained checkpoint directly on the warm remote Colab worker
        seed_local_ckpt = fx.paths.scratch_dir / "seed_ckpt"
        _write_checkpoint(seed_local_ckpt, slope=3.0, bias=-1.0)
        mock_colab.seed_remote_dir("/content/trained_ckpt", seed_local_ckpt)

        # Pre-acquire a warm worker (simulating prior `weave exec --backend colab --gpu T4`)
        warm_handle = fx.lease_manager.acquire_warm_worker(
            "colab", ResourceSpec(backend="colab", gpu="T4")
        )
        mock_colab.events.clear()

        grader = BlindedGrader(
            fx.paths,
            fx.policy,
            TASK,
            fx.sandbox,
            fx.workspace,
            fx.ledger,
            fx.lease_manager,
            n_bootstrap_resamples=100,
            remote_poll_interval_s=0.01,
        )

        raw_1, agent_1 = grader.run_val_eval(
            EvalRequest(
                phase="research",
                checkpoint="remote:/content/trained_ckpt",
                preds=None,
                backend="colab",
                gpu="T4",
                separate_eval_vm=False,
            )
        )

        assert raw_1 == agent_1
        assert raw_1.backend == "colab"
        assert raw_1.gpu_shape == "T4"
        assert raw_1.primary_score is not None and raw_1.primary_score > 0.95
        assert raw_1.ckpt_mb > 0.0
        assert raw_1.checkpoint_sha256 is not None and len(raw_1.checkpoint_sha256) == 64

        # Verify exact call ordering on warm worker (H9 pre-inference pull):
        # 1. stage_out(remote ckpt) to Zone 1 before inference -> 2. clean_remote_pgids
        # -> 3. prepare_isolated_eval_dir -> 4. stage_in (pulled ckpt + inputs, no labels!)
        # -> 5. submit (isolated ckpt!) -> 6. stage_out(val_preds) -> 7. remove_remote_dir
        ev_names = [ev[0] for ev in mock_colab.events]
        assert "provision" not in ev_names  # Reused warm worker!
        idx_clean = ev_names.index("clean_remote_pgids")
        idx_prep = ev_names.index("prepare_isolated_eval_dir")
        idx_first_submit = ev_names.index("submit")
        idx_preds_out = next(
            i
            for i, ev in enumerate(mock_colab.events)
            if ev[0] == "stage_out" and "val_preds.parquet" in str(ev[2])
        )
        idx_ckpt_out = next(
            i
            for i, ev in enumerate(mock_colab.events)
            if ev[0] == "stage_out" and ev[2] == "/content/trained_ckpt"
        )
        idx_rmdir = ev_names.index("remove_remote_dir")

        assert idx_ckpt_out < idx_clean < idx_prep < idx_first_submit < idx_preds_out
        assert idx_preds_out < idx_rmdir

        # Pulled Zone 1 checkpoint snapshot is staged into isolated eval dir
        # (never passing the raw /content path directly to predict.py).
        first_submit_cmd = mock_colab.events[idx_first_submit][2]
        assert "/content/trained_ckpt" not in first_submit_cmd

        # Labels NEVER staged to remote worker
        for _lid, _rdst, lsrc in mock_colab.staged_in_paths:
            assert "labels" not in lsrc.name.lower()
            assert lsrc.resolve() != fx.prepared.val_labels_path.resolve()
            if lsrc.is_file() and lsrc.suffix == ".parquet":
                staged_cols = set(pd.read_parquet(lsrc).columns)
                assert "target" not in staged_cols

        # Isolated remote eval dir was cleaned up on remote FS
        assert len(mock_colab.removed_dirs) == 1
        assert not mock_colab._map_remote(mock_colab.removed_dirs[0]).exists()

        # Checkpoint was archived into Zone 1 archive/eval_0001/checkpoint
        archived_ckpt = fx.paths.archive_dir / "eval_0001" / "checkpoint" / "checkpoint.json"
        assert archived_ckpt.is_file()

        # Warm worker was NOT terminated and remains reusable
        assert warm_handle.lease_id not in mock_colab.terminated_leases

        # Verify isolated remote eval dir is STILL cleaned up even if predict.py fails!
        mock_colab.fail_on_submit = True
        mock_colab.events.clear()
        mock_colab.removed_dirs.clear()
        with pytest.raises(PredictionExecutionError):
            grader.run_val_eval(
                EvalRequest(
                    phase="research",
                    checkpoint="remote:/content/trained_ckpt",
                    preds=None,
                    backend="colab",
                    gpu="T4",
                    separate_eval_vm=False,
                )
            )
        assert len(mock_colab.removed_dirs) == 1
        assert not mock_colab._map_remote(mock_colab.removed_dirs[0]).exists()
        mock_colab.fail_on_submit = False

        # --- Sub-scenario 2: `--separate-eval-vm` provisions & terminates ephemeral VM ---
        _write_checkpoint(fx.paths.worktree_dir / "checkpoints" / "local_m2", slope=3.0, bias=-1.0)
        mock_colab.events.clear()
        mock_colab.terminated_leases.clear()

        raw_2, _ = grader.run_val_eval(
            EvalRequest(
                phase="research",
                checkpoint="checkpoints/local_m2",
                preds=None,
                backend="colab",
                gpu="T4",
                separate_eval_vm=True,
            )
        )
        assert raw_2.eval_id == 2
        assert raw_2.primary_score is not None and raw_2.primary_score > 0.95

        prov_events = [ev for ev in mock_colab.events if ev[0] == "provision"]
        assert len(prov_events) == 1
        ephemeral_lease_id = prov_events[0][1]
        assert ephemeral_lease_id != warm_handle.lease_id
        assert ephemeral_lease_id in mock_colab.terminated_leases
        assert warm_handle.lease_id not in mock_colab.terminated_leases

        # Verify ephemeral VM is ALSO terminated in finally if predict.py fails!
        mock_colab.fail_on_submit = True
        mock_colab.events.clear()
        mock_colab.terminated_leases.clear()
        with pytest.raises(PredictionExecutionError):
            grader.run_val_eval(
                EvalRequest(
                    phase="research",
                    checkpoint="checkpoints/local_m2",
                    preds=None,
                    backend="colab",
                    gpu="T4",
                    separate_eval_vm=True,
                )
            )
        prov_fail = [ev for ev in mock_colab.events if ev[0] == "provision"]
        assert len(prov_fail) == 1
        assert prov_fail[0][1] in mock_colab.terminated_leases
    finally:
        fx.close()


# ---------------------------------------------------------------------------
# 5. public-val-inputs strict example_submission schema validation
# ---------------------------------------------------------------------------


def test_grader_public_val_inputs_validates_example_submission_schema_strictly(
    tmp_lab_paths: LabPaths,
) -> None:
    fx = _create_lab_fixture(
        tmp_lab_paths,
        policy_overrides={
            "eval_isolation_mode": EvalIsolationMode.PUBLIC_VAL_INPUTS,
            "rc_consistency_enabled": False,
        },
    )
    try:
        grader = BlindedGrader(
            fx.paths,
            fx.policy,
            TASK,
            fx.sandbox,
            fx.workspace,
            fx.ledger,
            fx.lease_manager,
            n_bootstrap_resamples=50,
        )

        val_inputs = pd.read_parquet(fx.prepared.val_inputs_path)
        val_labels = pd.read_parquet(fx.prepared.val_labels_path)
        valid_preds = pd.DataFrame(
            {
                "row_id": val_inputs["row_id"].tolist(),
                "target": [3.0 * _gc_signal(s) - 1.0 for s in val_inputs["sequence"].tolist()],
            }
        )

        # 1. Missing required column -> reject fail-closed
        bad_missing_col = fx.paths.worktree_dir / "bad_missing_col.parquet"
        valid_preds[["row_id"]].to_parquet(bad_missing_col, index=False)
        with pytest.raises(PredictionValidationError):
            grader.run_val_eval(
                EvalRequest(phase="research", checkpoint=None, preds="bad_missing_col.parquet")
            )

        # 2. Extra unexpected column -> reject fail-closed
        bad_extra_col = fx.paths.worktree_dir / "bad_extra_col.parquet"
        valid_preds.assign(extra_col=1.0).to_parquet(bad_extra_col, index=False)
        with pytest.raises(PredictionValidationError):
            grader.run_val_eval(
                EvalRequest(phase="research", checkpoint=None, preds="bad_extra_col.parquet")
            )

        # 3. Wrong row count -> reject fail-closed
        bad_row_count = fx.paths.worktree_dir / "bad_rows.parquet"
        valid_preds.iloc[:-2].to_parquet(bad_row_count, index=False)
        with pytest.raises(PredictionValidationError):
            grader.run_val_eval(
                EvalRequest(phase="research", checkpoint=None, preds="bad_rows.parquet")
            )

        # 4. Duplicate row_ids -> reject fail-closed
        bad_dup = fx.paths.worktree_dir / "bad_dup.parquet"
        dup_df = valid_preds.copy()
        dup_df.loc[1, "row_id"] = dup_df.loc[0, "row_id"]
        dup_df.to_parquet(bad_dup, index=False)
        with pytest.raises(PredictionValidationError):
            grader.run_val_eval(
                EvalRequest(phase="research", checkpoint=None, preds="bad_dup.parquet")
            )

        # 5. Non-numeric target dtype -> reject fail-closed
        bad_dtype = fx.paths.worktree_dir / "bad_dtype.parquet"
        valid_preds.assign(target=[f"str_{i}" for i in range(len(valid_preds))]).to_parquet(
            bad_dtype, index=False
        )
        with pytest.raises(PredictionValidationError):
            grader.run_val_eval(
                EvalRequest(phase="research", checkpoint=None, preds="bad_dtype.parquet")
            )

        # 6. Symlinked predictions file -> reject with SymlinkViolationError
        good_file = fx.paths.worktree_dir / "good_preds.parquet"
        valid_preds.to_parquet(good_file, index=False)
        symlink_preds = fx.paths.worktree_dir / "symlink_preds.parquet"
        os.symlink(good_file, symlink_preds)
        with pytest.raises(SymlinkViolationError):
            grader.run_val_eval(
                EvalRequest(phase="research", checkpoint=None, preds="symlink_preds.parquet")
            )
        symlink_preds.unlink()

        # 7. Path traversal outside worktree -> reject with PathContainmentError
        with pytest.raises(PathContainmentError):
            grader.run_val_eval(
                EvalRequest(
                    phase="research",
                    checkpoint=None,
                    preds="../sealed/val_labels.parquet",
                )
            )

        # Zero evals consumed by any of the invalid submissions!
        assert fx.db.count_evals() == 0

        # 8. Valid predictions (even row-shuffled) pass schema validation & score accurately!
        shuffled_file = fx.paths.worktree_dir / "good_shuffled.parquet"
        valid_preds.iloc[::-1].reset_index(drop=True).to_parquet(shuffled_file, index=False)
        raw_ok, _ = grader.run_val_eval(
            EvalRequest(phase="research", checkpoint=None, preds="good_shuffled.parquet")
        )
        expected_preds = np.array(
            [3.0 * _gc_signal(s) - 1.0 for s in val_labels["sequence"].tolist()],
            dtype=np.float64,
        )
        expected_r = pearson_r(val_labels["target"].to_numpy(dtype=np.float64), expected_preds)
        assert raw_ok.eval_isolation_mode == EvalIsolationMode.PUBLIC_VAL_INPUTS
        assert raw_ok.primary_score == pytest.approx(expected_r, abs=1e-9)
        assert fx.db.count_evals() == 1
    finally:
        fx.close()


# ---------------------------------------------------------------------------
# 6. Sealed OOD `eval-test` replays historical archived eval_id cleanly
# ---------------------------------------------------------------------------


def test_eval_test_grades_historical_archived_eval_id_against_sealed_ood_suites(
    tmp_lab_paths: LabPaths,
) -> None:
    fx = _create_lab_fixture(
        tmp_lab_paths,
        include_ood=True,
        policy_overrides={"rc_consistency_enabled": False},
    )
    try:
        _write_checkpoint(fx.paths.worktree_dir / "checkpoints" / "v1", slope=3.0, bias=-1.0)
        grader = BlindedGrader(
            fx.paths,
            fx.policy,
            TASK,
            fx.sandbox,
            fx.workspace,
            fx.ledger,
            fx.lease_manager,
            n_bootstrap_resamples=50,
        )

        raw_v1, _ = grader.run_val_eval(
            EvalRequest(phase="research", checkpoint="checkpoints/v1", preds=None, backend="local")
        )
        assert raw_v1.eval_id == 1

        # Sabotage current worktree code & checkpoint AFTER eval 1 was archived!
        (fx.paths.worktree_dir / "predict.py").write_text(
            "raise RuntimeError('SABOTAGED_CURRENT_WORKTREE_MUST_NOT_RUN')\n",
            encoding="utf-8",
        )
        _write_checkpoint(fx.paths.worktree_dir / "checkpoints" / "v1", slope=-999.0, bias=0.0)

        ledger_before = fx.paths.ledger_path.read_text(encoding="utf-8")
        records_ledger_before = (fx.paths.records_dir / "ledger.jsonl").read_text(encoding="utf-8")
        eval_count_before = fx.db.count_evals()

        # Run sealed OOD test on historical archived eval_id=1 across all 4 suites
        ood_report = grader.run_sealed_test(
            eval_id=1,
            suites=fx.prepared.ood_inputs_paths,
            backend="local",
        )

        assert ood_report["eval_id"] == 1
        assert ood_report["code_tree_sha256"] == raw_v1.code_tree_sha256
        assert ood_report["checkpoint_sha256"] == raw_v1.checkpoint_sha256

        suites_res = ood_report["suites"]
        assert set(suites_res.keys()) == {"heldout_test", "ism", "motif_grammar", "synthetic"}
        assert suites_res["heldout_test"]["primary_score"] > 0.95
        assert suites_res["ism"]["overall_pearson_r"] > 0.99
        assert suites_res["ism"]["per_promoter_mean_pearson_r"] > 0.99
        assert suites_res["motif_grammar"]["overall_pearson_r"] > 0.99
        assert suites_res["motif_grammar"]["per_profile_mean_pearson_r"] > 0.99
        assert suites_res["synthetic"]["overall_pearson_r"] > 0.99
        assert suites_res["synthetic"]["per_bucket_mean_pearson_r"] > 0.99

        # Sealed eval-test MUST NOT mutate ledger, DB eval count, or Zone 2 /lab/records/!
        assert fx.paths.ledger_path.read_text(encoding="utf-8") == ledger_before
        assert (fx.paths.records_dir / "ledger.jsonl").read_text(
            encoding="utf-8"
        ) == records_ledger_before
        assert fx.db.count_evals() == eval_count_before

        # Also verify raw labeled OOD suite passed directly has target stripped before Zone 3
        raw_ism_path = fx.paths.lab_home / "raw_inputs" / "ism.parquet"
        assert "target" in pd.read_parquet(raw_ism_path).columns
        raw_ood_report = grader.run_sealed_test(
            eval_id=1,
            suites={"ism": raw_ism_path},
            backend="local",
        )
        assert raw_ood_report["suites"]["ism"]["overall_pearson_r"] > 0.99
        assert fx.db.count_evals() == eval_count_before

        # Verify tampered host policy.json fails closed with PolicyIntegrityError
        fx.paths.policy_sha256_path.write_text("0" * 64 + "\n", encoding="utf-8")
        with pytest.raises(PolicyIntegrityError):
            grader.run_val_eval(
                EvalRequest(phase="research", checkpoint="checkpoints/v1", preds=None)
            )
    finally:
        fx.close()


# ---------------------------------------------------------------------------
# 7. Ephemeral --separate-eval-vm write-ahead GlobalLeaseDB + budget + env_dir
# ---------------------------------------------------------------------------


def test_separate_eval_vm_registers_write_ahead_lease_enforces_budget_and_stages_env_dir(
    tmp_lab_paths: LabPaths,
) -> None:
    remote_fs = tmp_lab_paths.lab_home.parent / "mock_colab_separate_fs"
    remote_fs.mkdir(parents=True, exist_ok=True)
    mock_colab = _MockColabConnector(remote_root=remote_fs)

    fx = _create_lab_fixture(
        tmp_lab_paths,
        policy_overrides={
            "allowed_backends": ["local", "colab"],
            "allowed_gpus": ["T4", "A100"],
            "max_compute_budget": 10.0,
            "reserve_budget": 50.0,
            "rc_consistency_enabled": False,
        },
        connectors={"colab": mock_colab},
    )
    try:
        _write_checkpoint(fx.paths.worktree_dir / "checkpoints" / "m1", slope=3.0, bias=-1.0)

        # Verify write-ahead PROVISIONING record exists in GlobalLeaseDB BEFORE provision()!
        observed_states_on_provision: list[tuple[str, LeaseState]] = []

        def _check_write_ahead(lease_id: str) -> None:
            rec = fx.global_db.get_lease(lease_id)
            assert rec is not None, f"Missing write-ahead GlobalLeaseDB row for {lease_id}"
            observed_states_on_provision.append((lease_id, rec.state))

        mock_colab.on_provision = _check_write_ahead

        grader = BlindedGrader(
            fx.paths,
            fx.policy,
            TASK,
            fx.sandbox,
            fx.workspace,
            fx.ledger,
            fx.lease_manager,
            n_bootstrap_resamples=50,
            remote_poll_interval_s=0.01,
        )

        raw_1, _ = grader.run_val_eval(
            EvalRequest(
                phase="research",
                checkpoint="checkpoints/m1",
                preds=None,
                backend="colab",
                gpu="T4",
                separate_eval_vm=True,
            )
        )
        assert raw_1.primary_score is not None and raw_1.primary_score > 0.95

        # (a) Write-ahead PROVISIONING observed before provision(), TERMINATED after eval!
        assert len(observed_states_on_provision) == 1
        ephemeral_id, state_before = observed_states_on_provision[0]
        assert state_before == LeaseState.PROVISIONING
        final_lease = fx.global_db.get_lease(ephemeral_id)
        assert final_lease is not None
        assert final_lease.state == LeaseState.TERMINATED
        assert final_lease.metadata.get("ephemeral_eval_vm") is True

        # (b) env_dir lockfiles staged with cache_sha256 & cached env marker materialized!
        env_stage_entries = [
            (lid, rdst, sha)
            for lid, rdst, sha in mock_colab.staged_in_cache_shas
            if lid == ephemeral_id and rdst.endswith("/env")
        ]
        assert len(env_stage_entries) == 1
        env_sha = env_stage_entries[0][2]
        assert env_sha is not None and len(env_sha) == 64

        submit_cmds = [ev[2] for ev in mock_colab.events if ev[0] == "submit"]
        assert len(submit_cmds) == 1
        assert "_weave_env_run.py" in submit_cmds[0][1]
        assert (remote_fs / "content" / ".weave_cache" / "envs" / env_sha / ".ready").is_file()

        # (c) Enforces policy.max_compute_budget (spent_evals + committed >= max_compute_budget)
        # Spend 10.0 CCU on a recorded eval so spent_evals + committed == 10.0 (reserve_budget=50.0
        # is strictly the external account balance floor, never deducted from max_compute_budget).
        fx.ledger.append_eval(
            EvalReceipt(
                eval_id=2,
                lab_id=fx.policy.lab_id,
                phase="research",
                primary_metric=fx.policy.primary_metric,
                primary_score=0.5,
                compute_cost=10.0,
                backend="colab",
            )
        )
        mock_colab.events.clear()
        with pytest.raises(BudgetExceededError):
            grader.run_val_eval(
                EvalRequest(
                    phase="research",
                    checkpoint="checkpoints/m1",
                    preds=None,
                    backend="colab",
                    gpu="T4",
                    separate_eval_vm=True,
                )
            )
        assert not any(ev[0] == "provision" for ev in mock_colab.events)
        assert fx.global_db.list_live_leases(lab_id=fx.policy.lab_id) == []
    finally:
        fx.close()


# ---------------------------------------------------------------------------
# 8. Single-file remote:<file>, warm GPU preservation, end_job cost & eval-test
# ---------------------------------------------------------------------------

_SINGLE_FILE_PREDICT_SCRIPT = """from __future__ import annotations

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

    # Enforce exact single-file checkpoint contract (must be file named weights.json, not dir!)
    if not args.checkpoint.is_file() or args.checkpoint.name != "weights.json":
        raise RuntimeError(
            f"Expected single file checkpoint named weights.json, got {args.checkpoint}"
        )

    cfg = json.loads(args.checkpoint.read_text(encoding="utf-8"))
    slope = float(cfg["slope"])
    bias = float(cfg["bias"])

    df = pd.read_parquet(args.input)
    preds = [
        slope * ((str(s).upper().count("G") + str(s).upper().count("C")) / max(1, len(str(s))))
        + bias
        for s in df["sequence"].tolist()
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {"row_id": df["row_id"].tolist(), "target": np.asarray(preds, dtype=np.float64)}
    ).to_parquet(args.output, index=False)


if __name__ == "__main__":
    main()
"""


def test_remote_single_file_ckpt_preserves_name_keeps_warm_gpu_and_replays_eval_test(
    tmp_lab_paths: LabPaths,
) -> None:
    remote_fs = tmp_lab_paths.lab_home.parent / "mock_colab_single_file_fs"
    remote_fs.mkdir(parents=True, exist_ok=True)
    mock_colab = _MockColabConnector(remote_root=remote_fs)

    fx = _create_lab_fixture(
        tmp_lab_paths,
        include_ood=True,
        predict_script=_SINGLE_FILE_PREDICT_SCRIPT,
        policy_overrides={
            "allowed_backends": ["local", "colab"],
            "allowed_gpus": ["T4", "A100"],
            "allow_high_burn": True,
            "max_compute_budget": 100.0,
            "reserve_budget": 10.0,
            "rc_consistency_enabled": False,
        },
        connectors={"colab": mock_colab},
    )
    try:
        # Warm worker is an A100 holding single-file checkpoint /content/weights.json
        warm_a100 = fx.lease_manager.acquire_warm_worker(
            "colab", ResourceSpec(backend="colab", gpu="A100")
        )
        mock_colab.seed_remote_file(
            "/content/weights.json",
            json.dumps({"slope": 3.0, "bias": -1.0}).encode("utf-8"),
        )
        mock_colab.events.clear()

        # Spy on end_job to verify explicit estimated_cost is forwarded
        end_job_calls: list[tuple[str, str, float | None]] = []
        orig_end_job = fx.lease_manager.end_job

        def _spy_end_job(
            lease_id: str, job_id: str, *, estimated_cost: float | None = None
        ) -> None:
            end_job_calls.append((lease_id, job_id, estimated_cost))
            orig_end_job(lease_id, job_id, estimated_cost=estimated_cost)

        fx.lease_manager.end_job = _spy_end_job  # type: ignore[method-assign]

        grader = BlindedGrader(
            fx.paths,
            fx.policy,
            TASK,
            fx.sandbox,
            fx.workspace,
            fx.ledger,
            fx.lease_manager,
            n_bootstrap_resamples=50,
            remote_poll_interval_s=0.01,
        )

        # Pull remote:/content/weights.json onto a separate T4 eval VM:
        # MUST NOT recycle/terminate the warm A100 worker!
        raw_1, _ = grader.run_val_eval(
            EvalRequest(
                phase="research",
                checkpoint="remote:/content/weights.json",
                preds=None,
                backend="colab",
                gpu="T4",
                separate_eval_vm=True,
            )
        )
        assert raw_1.primary_score is not None and raw_1.primary_score > 0.95
        assert warm_a100.lease_id not in mock_colab.terminated_leases
        assert fx.lease_manager.get_active_warm_worker("colab") == warm_a100

        # Verify end_job on warm pull received an explicit numeric estimated_cost
        assert any(
            lid == warm_a100.lease_id and cost is not None and cost >= 0.0
            for lid, _jid, cost in end_job_calls
        )

        # Verify archived manifest preserved single-file filename & exact file
        manifest_1 = EvalArchiveManifest.model_validate_json(
            (fx.paths.archive_dir / "eval_0001" / "manifest.json").read_text(encoding="utf-8")
        )
        assert manifest_1.checkpoint_file_name == "weights.json"
        assert (fx.paths.archive_dir / "eval_0001" / "checkpoint" / "weights.json").is_file()

        # Also test warm-worker direct single-file eval passes estimated_cost to end_job
        end_job_calls.clear()
        raw_2, _ = grader.run_val_eval(
            EvalRequest(
                phase="research",
                checkpoint="remote:/content/weights.json",
                preds=None,
                backend="colab",
                gpu="A100",
                separate_eval_vm=False,
            )
        )
        assert raw_2.primary_score is not None and raw_2.primary_score > 0.95
        assert len(end_job_calls) == 2
        assert all(
            lid == warm_a100.lease_id and cost is not None and cost >= 0.0
            for lid, _jid, cost in end_job_calls
        )
        assert end_job_calls[-1][2] == pytest.approx(raw_2.compute_cost, abs=1e-12)

        # Replay historical single-file eval_id=1 in run_sealed_test (both local Zone 3 & remote)!
        ood_local = grader.run_sealed_test(
            eval_id=1,
            suites={"ism": fx.prepared.ood_inputs_paths["ism"]},
            backend="local",
        )
        assert ood_local["suites"]["ism"]["overall_pearson_r"] > 0.99

        ood_remote = grader.run_sealed_test(
            eval_id=1,
            suites={"ism": fx.prepared.ood_inputs_paths["ism"]},
            backend="colab",
            gpu="T4",
            separate_eval_vm=True,
        )
        assert ood_remote["suites"]["ism"]["overall_pearson_r"] > 0.99
    finally:
        fx.close()


# ---------------------------------------------------------------------------
# 9. Remote timeout cleans PGIDs & cleanup errors never mask original exception
# ---------------------------------------------------------------------------


def test_remote_timeout_cleans_pgids_and_cleanup_error_does_not_mask_eval_exception(
    tmp_lab_paths: LabPaths,
) -> None:
    remote_fs = tmp_lab_paths.lab_home.parent / "mock_colab_timeout_fs"
    remote_fs.mkdir(parents=True, exist_ok=True)
    mock_colab = _MockColabConnector(remote_root=remote_fs)

    fx = _create_lab_fixture(
        tmp_lab_paths,
        policy_overrides={
            "allowed_backends": ["local", "colab"],
            "allowed_gpus": ["T4"],
            "max_compute_budget": 100.0,
            "reserve_budget": 10.0,
            "rc_consistency_enabled": False,
        },
        connectors={"colab": mock_colab},
    )
    try:
        _write_checkpoint(fx.paths.worktree_dir / "checkpoints" / "m1", slope=3.0, bias=-1.0)
        fx.lease_manager.acquire_warm_worker("colab", ResourceSpec(backend="colab", gpu="T4"))

        grader = BlindedGrader(
            fx.paths,
            fx.policy,
            TASK,
            fx.sandbox,
            fx.workspace,
            fx.ledger,
            fx.lease_manager,
            predict_timeout_s=0.05,
            remote_poll_interval_s=0.01,
        )

        # Subtest A: Remote job timeout triggers clean_remote_pgids AFTER submit
        mock_colab.hang_on_poll = True
        mock_colab.events.clear()
        with pytest.raises(PredictionExecutionError, match="timed out"):
            grader.run_val_eval(
                EvalRequest(
                    phase="research",
                    checkpoint="checkpoints/m1",
                    preds=None,
                    backend="colab",
                    gpu="T4",
                )
            )
        ev_names = [ev[0] for ev in mock_colab.events]
        submit_idx = ev_names.index("submit")
        post_submit_cleans = [
            i for i, name in enumerate(ev_names) if name == "clean_remote_pgids" and i > submit_idx
        ]
        assert len(post_submit_cleans) >= 1
        assert "remove_remote_dir" in ev_names

        # Subtest B: remove_remote_dir failure in finally MUST NOT mask PredictionExecutionError!
        mock_colab.hang_on_poll = False
        mock_colab.fail_on_submit = True
        mock_colab.fail_on_remove_dir = True
        mock_colab.events.clear()
        with pytest.raises(PredictionExecutionError, match="simulated remote predict failure"):
            grader.run_val_eval(
                EvalRequest(
                    phase="research",
                    checkpoint="checkpoints/m1",
                    preds=None,
                    backend="colab",
                    gpu="T4",
                )
            )
        assert any(ev[0] == "remove_remote_dir" for ev in mock_colab.events)
    finally:
        fx.close()


# ---------------------------------------------------------------------------
# 10. Concurrent run_val_eval calls are serialized without eval_id/ledger collisions
# ---------------------------------------------------------------------------


def test_concurrent_run_val_eval_calls_are_serialized_cleanly(
    tmp_lab_paths: LabPaths,
) -> None:
    fx = _create_lab_fixture(
        tmp_lab_paths,
        policy_overrides={
            "max_val_evals": 2,
            "rc_consistency_enabled": False,
        },
    )
    try:
        _write_checkpoint(fx.paths.worktree_dir / "checkpoints" / "m1", slope=3.0, bias=-1.0)
        grader = BlindedGrader(
            fx.paths,
            fx.policy,
            TASK,
            fx.sandbox,
            fx.workspace,
            fx.ledger,
            fx.lease_manager,
            n_bootstrap_resamples=50,
        )

        req = EvalRequest(phase="research", checkpoint="checkpoints/m1", preds=None)
        with ThreadPoolExecutor(max_workers=2) as pool:
            f1 = pool.submit(grader.run_val_eval, req)
            f2 = pool.submit(grader.run_val_eval, req)
            r1, _ = f1.result()
            r2, _ = f2.result()

        assert {r1.eval_id, r2.eval_id} == {1, 2}
        assert (fx.paths.archive_dir / "eval_0001" / "manifest.json").is_file()
        assert (fx.paths.archive_dir / "eval_0002" / "manifest.json").is_file()
        ok, count, err = fx.ledger.verify_chain()
        assert (ok, count, err) == (True, 2, None)
    finally:
        fx.close()


# ---------------------------------------------------------------------------
# 11. Final review regressions: 1x billing, DB migration, C2/C3, I4 edge cases
# ---------------------------------------------------------------------------


def test_final_review_grader_billing_1x_policy_tamper_provision_rollback_and_edge_cases(
    tmp_lab_paths: LabPaths,
    sandbox_tmp_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sqlite3

    from weave.agents.base import AgentContext, build_zone2_sandbox_spec, wrap_zone2_relay_command
    from weave.cli.reporting import build_lab_status_payload
    from weave.lab.grader import _validate_and_unpermute_predictions
    from weave.sandbox import ApptainerSandbox
    from weave.web.api import _build_lab_summary_sync

    # 1. Legacy LabDB without `lease_id` column migrates cleanly via ALTER TABLE.
    legacy_db_path = sandbox_tmp_dir / "legacy_lab.db"
    conn = sqlite3.connect(legacy_db_path)
    try:
        conn.execute(
            """
            CREATE TABLE evals (
                eval_id INTEGER PRIMARY KEY,
                lab_id TEXT NOT NULL,
                phase TEXT NOT NULL,
                primary_metric TEXT NOT NULL,
                higher_is_better INTEGER NOT NULL,
                primary_score REAL,
                feedback_mode TEXT NOT NULL,
                redacted INTEGER NOT NULL,
                sbs_score REAL,
                infer_s REAL NOT NULL,
                ckpt_mb REAL NOT NULL,
                compute_cost REAL NOT NULL,
                backend TEXT NOT NULL,
                gpu_shape TEXT,
                isolation_tier TEXT NOT NULL,
                eval_isolation_mode TEXT NOT NULL,
                git_commit TEXT,
                code_tree_sha256 TEXT,
                checkpoint_sha256 TEXT,
                created_at TEXT NOT NULL,
                receipt_json TEXT NOT NULL,
                sanitized_receipt_json TEXT
            )
            """
        )
        conn.commit()
    finally:
        conn.close()
    migrated_db = LabDB(legacy_db_path)
    try:
        migrated_db.insert_eval(
            EvalReceipt(
                eval_id=1,
                lab_id="legacy",
                primary_metric="fragment_all.pearson_r",
                primary_score=0.5,
                compute_cost=2.5,
                lease_id=None,
            )
        )
        migrated_db.insert_eval(
            EvalReceipt(
                eval_id=2,
                lab_id="legacy",
                primary_metric="fragment_all.pearson_r",
                primary_score=0.6,
                compute_cost=3.0,
                lease_id="lease-abc",
            )
        )
        assert migrated_db.total_compute_cost() == pytest.approx(5.5)
        assert migrated_db.total_unleased_compute_cost() == pytest.approx(2.5)
    finally:
        migrated_db.close()

    # 2. Remote eval (warm + separate VM) bills 1x across reporting & web API (not 2x).
    remote_fs = sandbox_tmp_dir / "mock_colab_1x_fs"
    remote_fs.mkdir(parents=True, exist_ok=True)
    mock_colab = _MockColabConnector(remote_root=remote_fs)

    fx = _create_lab_fixture(
        tmp_lab_paths,
        include_ood=True,
        policy_overrides={
            "primary_metric": "fragment_all.rmse",
            "higher_is_better": False,
            "allowed_backends": ["local", "colab"],
            "allowed_gpus": ["T4"],
            "max_compute_budget": 50.0,
            "reserve_budget": 5.0,
            "rc_consistency_enabled": False,
        },
        connectors={"colab": mock_colab},
    )
    try:
        _write_checkpoint(fx.paths.worktree_dir / "checkpoints" / "m1", slope=3.0, bias=-1.0)
        # Set reference=0.0 explicitly and auto_baseline=0.5 to verify 0.0 is NOT falsy-skipped!
        fx.ledger.write_anchors(
            {
                "trivial": {"primary_score": 1.0},
                "reference": {"primary_score": 0.0},
                "auto_baseline": {"primary_score": 0.5},
            }
        )
        grader = BlindedGrader(
            fx.paths,
            fx.policy,
            TASK,
            fx.sandbox,
            fx.workspace,
            fx.ledger,
            fx.lease_manager,
            n_bootstrap_resamples=50,
            remote_poll_interval_s=0.01,
        )

        raw_warm, _ = grader.run_val_eval(
            EvalRequest(
                phase="research",
                checkpoint="checkpoints/m1",
                preds=None,
                backend="colab",
                gpu="T4",
                separate_eval_vm=False,
            )
        )
        assert raw_warm.lease_id is not None
        assert raw_warm.compute_cost > 0.0
        # Verify reference=0.0 was used in SBS: (1.0 - rmse) / (1.0 - 0.0) == 1.0 - rmse
        assert raw_warm.primary_score is not None and raw_warm.sbs_score is not None
        assert raw_warm.sbs_score == pytest.approx(1.0 - raw_warm.primary_score, abs=1e-6)

        raw_sep, _ = grader.run_val_eval(
            EvalRequest(
                phase="research",
                checkpoint="checkpoints/m1",
                preds=None,
                backend="colab",
                gpu="T4",
                separate_eval_vm=True,
            )
        )
        assert raw_sep.lease_id is not None
        assert raw_sep.lease_id != raw_warm.lease_id
        assert fx.db.total_unleased_compute_cost() == pytest.approx(0.0)
        assert fx.db.total_compute_cost() == pytest.approx(
            raw_warm.compute_cost + raw_sep.compute_cost
        )

        lease_total = fx.global_db.cross_lab_estimated_cost(lab_id=fx.policy.lab_id)
        assert lease_total > 0.0
        status_payload = build_lab_status_payload(fx.paths)
        assert status_payload["compute_cost"] == pytest.approx(lease_total)
        web_summary = _build_lab_summary_sync(fx.paths)
        assert web_summary["compute_used"] == pytest.approx(lease_total)

        # 3. I4: Duplicate prediction columns rejected fail-closed (both reader-level and guard).
        import pyarrow as pa
        import pyarrow.parquet as pq

        import weave.lab.grader as grader_mod

        dup_preds_path = sandbox_tmp_dir / "dup_cols.parquet"
        val_in = pd.read_parquet(fx.prepared.val_inputs_path)
        row_ids = val_in["row_id"].tolist()
        dup_table = pa.Table.from_arrays(
            [
                pa.array(row_ids),
                pa.array([0.1] * len(row_ids), type=pa.float64()),
                pa.array([0.2] * len(row_ids), type=pa.float64()),
            ],
            names=["row_id", "target", "target"],
        )
        pq.write_table(dup_table, dup_preds_path)
        with pytest.raises(PredictionValidationError):
            _validate_and_unpermute_predictions(
                fx.prepared, dup_preds_path, sandbox_tmp_dir / "dup_out.parquet"
            )

        orig_load_tabular = grader_mod._load_tabular

        def _load_with_dup(path: Path) -> pd.DataFrame:
            if path == dup_preds_path:
                df_dup = pd.DataFrame(
                    [[rid, 0.1, 0.2] for rid in row_ids],
                    columns=["row_id", "target", "target"],
                )
                return df_dup
            return orig_load_tabular(path)

        monkeypatch.setattr(grader_mod, "_load_tabular", _load_with_dup)
        try:
            with pytest.raises(PredictionValidationError, match="duplicate column"):
                _validate_and_unpermute_predictions(
                    fx.prepared, dup_preds_path, sandbox_tmp_dir / "dup_out2.parquet"
                )
        finally:
            monkeypatch.setattr(grader_mod, "_load_tabular", orig_load_tabular)

        # 4. I4: suite_name path traversal rejected with ValueError.
        for bad_suite in ("../escape", ".", "..", "a/b"):
            with pytest.raises(ValueError, match="Invalid OOD suite_name"):
                grader.run_sealed_test(
                    eval_id=raw_warm.eval_id,
                    suites={bad_suite: fx.prepared.ood_inputs_paths["ism"]},
                    backend="local",
                )

        # 5. I4: Apptainer sandbox uses container-side `python3` in Zone 3 & Zone 2 relay wrapper.
        app_sb = ApptainerSandbox(Path("/nonexistent.sif"), binary="/usr/bin/true")
        app_grader = BlindedGrader(
            fx.paths,
            fx.policy,
            TASK,
            app_sb,
            fx.workspace,
            fx.ledger,
            fx.lease_manager,
            n_bootstrap_resamples=10,
        )
        assert app_grader._select_zone3_python(False, False) == "python3"
        assert wrap_zone2_relay_command(
            ["echo", "hi"], has_egress=True, has_llm_relay=False, python_exe="python3"
        )[0] == "python3"
        z2_ctx = AgentContext(
            lab_id=fx.policy.lab_id,
            session_mode="continuous",
            worktree_dir=fx.paths.worktree_dir,
            host_state_dir=fx.paths.lab_home / "agent_state",
            egress_sock=fx.paths.run_dir / "egress.sock",
            sandbox=app_sb,
            scratch_dir=fx.paths.scratch_dir,
        )
        z2_spec = build_zone2_sandbox_spec(z2_ctx, ["echo", "hi"])
        assert z2_spec.cmd[0] == "python3"

        # 6. C3: _provision_ephemeral_eval_worker terminates provisioned handle on DB failure.
        orig_transition = fx.global_db.transition_lease

        def _fail_on_active(lease_id: str, new_state: LeaseState, **kwargs: Any) -> Any:
            if new_state == LeaseState.ACTIVE:
                raise RuntimeError("simulated ACTIVE transition failure")
            return orig_transition(lease_id, new_state, **kwargs)

        fx.global_db.transition_lease = _fail_on_active  # type: ignore[method-assign]
        try:
            mock_colab.terminated_leases.clear()
            with pytest.raises(RuntimeError, match="simulated ACTIVE transition failure"):
                grader._provision_ephemeral_eval_worker(
                    mock_colab,
                    ResourceSpec(backend="colab", gpu="T4"),
                    eval_tag=77,
                )
            assert len(mock_colab.terminated_leases) == 1
            failed_lid = mock_colab.terminated_leases[0]
            failed_rec = fx.global_db.get_lease(failed_lid)
            assert failed_rec is not None and failed_rec.state == LeaseState.FAILED
        finally:
            fx.global_db.transition_lease = orig_transition  # type: ignore[method-assign]

        # 7. C2: Empty policy.sha256 and missing BOTH policy files fail closed.
        orig_pol = fx.paths.policy_path.read_text(encoding="utf-8")
        orig_sha = fx.paths.policy_sha256_path.read_text(encoding="utf-8")
        try:
            fx.paths.policy_sha256_path.write_text("   \n", encoding="utf-8")
            with pytest.raises(PolicyIntegrityError, match="Empty"):
                grader._verify_policy_integrity()

            fx.paths.policy_path.unlink()
            fx.paths.policy_sha256_path.unlink()
            with pytest.raises(PolicyIntegrityError, match="Missing"):
                grader._verify_policy_integrity()
        finally:
            fx.paths.policy_path.write_text(orig_pol, encoding="utf-8")
            fx.paths.policy_sha256_path.write_text(orig_sha, encoding="utf-8")
    finally:
        fx.close()


def test_remote_eval_reuses_warm_worker_without_gpu_and_preserves_remote_ckpt_on_shape_switch(
    tmp_lab_paths: LabPaths,
) -> None:
    """Omitting --gpu reuses the active warm GPU VM; switching GPU pulls remote ckpt first."""
    remote_fs = tmp_lab_paths.lab_home.parent / "mock_colab_warm_reuse_fs"
    remote_fs.mkdir(parents=True, exist_ok=True)
    mock_colab = _MockColabConnector(remote_root=remote_fs)

    fx = _create_lab_fixture(
        tmp_lab_paths,
        include_ood=True,
        policy_overrides={
            "allowed_backends": ["local", "colab"],
            "allowed_gpus": ["T4", "T4+hm", "A100+hm"],
            "allow_high_burn": True,
            "max_compute_budget": 100.0,
            "reserve_budget": 10.0,
            "rc_consistency_enabled": False,
        },
        connectors={"colab": mock_colab},
    )
    try:
        seed_local_ckpt = fx.paths.scratch_dir / "seed_ckpt_warm"
        _write_checkpoint(seed_local_ckpt, slope=3.0, bias=-1.0)
        mock_colab.seed_remote_dir("/content/trained_ckpt", seed_local_ckpt)

        # Simulate active training VM on A100+HM holding /content/trained_ckpt
        warm_a100 = fx.lease_manager.acquire_warm_worker(
            "colab", ResourceSpec(backend="colab", gpu="a100+hm")
        )
        assert warm_a100.gpu_shape == "A100+HM"
        mock_colab.events.clear()
        mock_colab.terminated_leases.clear()

        grader = BlindedGrader(
            fx.paths,
            fx.policy,
            TASK,
            fx.sandbox,
            fx.workspace,
            fx.ledger,
            fx.lease_manager,
            n_bootstrap_resamples=50,
            remote_poll_interval_s=0.01,
        )

        # 1. `weave eval --backend colab --checkpoint remote:/content/trained_ckpt` (gpu=None)
        # MUST reuse the active A100+HM warm worker without terminating it!
        raw_1, _ = grader.run_val_eval(
            EvalRequest(
                phase="research",
                checkpoint="remote:/content/trained_ckpt",
                preds=None,
                backend="colab",
                gpu=None,
                separate_eval_vm=False,
            )
        )
        assert raw_1.primary_score is not None and raw_1.primary_score > 0.95
        assert raw_1.gpu_shape == "A100+HM"
        assert warm_a100.lease_id not in mock_colab.terminated_leases
        assert "provision" not in [ev[0] for ev in mock_colab.events]

        # 2. `weave eval-test --backend colab` (gpu=None) MUST also reuse the warm A100+HM VM!
        mock_colab.events.clear()
        ood_res = grader.run_sealed_test(
            eval_id=raw_1.eval_id,
            suites={"ism": fx.prepared.ood_inputs_paths["ism"]},
            backend="colab",
            gpu=None,
            separate_eval_vm=False,
        )
        assert ood_res["suites"]["ism"]["overall_pearson_r"] > 0.99
        assert ood_res["gpu_shape"] == "A100+HM"
        assert warm_a100.lease_id not in mock_colab.terminated_leases
        assert "provision" not in [ev[0] for ev in mock_colab.events]

        # 3. Switching GPU shape (A100+HM -> T4+HM) with a remote checkpoint MUST pull
        # `/content/trained_ckpt` from the A100+HM VM BEFORE terminating it!
        orig_terminate = mock_colab.terminate

        def _wipe_on_terminate(handle: Any) -> None:
            orig_terminate(handle)
            # Simulate real Colab VM termination wiping /content/trained_ckpt
            wiped = remote_fs / "content" / "trained_ckpt"
            if wiped.exists():
                shutil.rmtree(wiped)

        mock_colab.terminate = _wipe_on_terminate  # type: ignore[method-assign]
        mock_colab.events.clear()
        raw_2, _ = grader.run_val_eval(
            EvalRequest(
                phase="research",
                checkpoint="remote:/content/trained_ckpt",
                preds=None,
                backend="colab",
                gpu="t4+hm",
                separate_eval_vm=False,
            )
        )
        assert raw_2.primary_score is not None and raw_2.primary_score > 0.95
        assert raw_2.gpu_shape == "T4+HM"
        assert warm_a100.lease_id in mock_colab.terminated_leases
        assert raw_2.checkpoint_sha256 == raw_1.checkpoint_sha256
    finally:
        fx.close()


def test_ephemeral_eval_vm_registers_active_job_and_is_not_idle_reaped(
    tmp_lab_paths: LabPaths,
) -> None:
    """Ephemeral eval VMs must register an active job so idle reaper cannot kill them mid-eval."""
    from datetime import UTC, datetime, timedelta

    remote_fs = tmp_lab_paths.lab_home.parent / "mock_colab_ephemeral_reap"
    remote_fs.mkdir(parents=True, exist_ok=True)
    mock_colab = _MockColabConnector(remote_root=remote_fs)

    fx = _create_lab_fixture(
        tmp_lab_paths,
        policy_overrides={
            "allowed_backends": ["local", "colab"],
            "allowed_gpus": ["L4"],
            "max_compute_budget": 20.0,
            "reserve_budget": 10.0,
            "idle_reap_s": 300,
            "hard_ttl_s": 3600,
            "rc_consistency_enabled": False,
        },
        connectors={"colab": mock_colab},
    )
    try:
        grader = BlindedGrader(
            fx.paths,
            fx.policy,
            TASK,
            fx.sandbox,
            fx.workspace,
            fx.ledger,
            fx.lease_manager,
            n_bootstrap_resamples=50,
            remote_poll_interval_s=0.01,
        )
        ephemeral = grader._provision_ephemeral_eval_worker(
            mock_colab,
            ResourceSpec(backend="colab", gpu="L4"),
            eval_tag="ood4",
        )
        try:
            lease = fx.global_db.get_lease(ephemeral.lease_id)
            assert lease is not None
            assert lease.state == LeaseState.ACTIVE
            # Simulate idle reaper running 600s after provisioning
            # (past idle_reap_s, before hard_ttl_s).
            future = datetime.now(UTC) + timedelta(seconds=600)
            reaped = fx.lease_manager.reap_idle_workers(now=future)
            assert ephemeral.lease_id not in reaped
            assert ephemeral.lease_id not in mock_colab.terminated_leases
        finally:
            grader._terminate_ephemeral_eval_worker(
                mock_colab, ephemeral, estimated_cost=0.15
            )
        final_lease = fx.global_db.get_lease(ephemeral.lease_id)
        assert final_lease is not None
        assert final_lease.state == LeaseState.TERMINATED
        assert ephemeral.lease_id in mock_colab.terminated_leases
    finally:
        fx.close()


def test_sealed_test_allow_over_budget_permits_replay_while_preserving_reserve_floor(
    tmp_lab_paths: LabPaths,
) -> None:
    """Host-only allow_over_budget permits post-campaign OOD replay but preserves reserve floor."""
    remote_fs = tmp_lab_paths.lab_home.parent / "mock_colab_over_budget"
    remote_fs.mkdir(parents=True, exist_ok=True)
    mock_colab = _MockColabConnector(remote_root=remote_fs)

    fx = _create_lab_fixture(
        tmp_lab_paths,
        include_ood=True,
        policy_overrides={
            "allowed_backends": ["local", "colab"],
            "allowed_gpus": ["L4"],
            "max_compute_budget": 10.0,
            "reserve_budget": 50.0,
            "rc_consistency_enabled": False,
        },
        connectors={"colab": mock_colab},
    )
    try:
        _write_checkpoint(fx.paths.worktree_dir / "checkpoints" / "m1", slope=2.0, bias=0.5)
        grader = BlindedGrader(
            fx.paths,
            fx.policy,
            TASK,
            fx.sandbox,
            fx.workspace,
            fx.ledger,
            fx.lease_manager,
            n_bootstrap_resamples=50,
            remote_poll_interval_s=0.01,
        )
        raw_1, _ = grader.run_val_eval(
            EvalRequest(
                phase="research",
                checkpoint="checkpoints/m1",
                preds=None,
                backend="local",
            )
        )
        # Exhaust campaign max_compute_budget (10.0 CCU)
        fx.db.insert_eval(
            EvalReceipt(
                eval_id=99,
                lab_id=fx.policy.lab_id,
                phase="research",
                primary_metric=fx.policy.primary_metric,
                primary_score=0.5,
                compute_cost=10.0,
                backend="colab",
            )
        )

        # Default (allow_over_budget=False) blocks remote replay
        with pytest.raises(BudgetExceededError):
            grader.run_sealed_test(
                eval_id=raw_1.eval_id,
                suites={"ism": fx.prepared.ood_inputs_paths["ism"]},
                backend="colab",
                gpu="L4",
                separate_eval_vm=True,
                allow_over_budget=False,
            )

        # Explicit host-only allow_over_budget=True succeeds via ephemeral VM & tears it down
        mock_colab.events.clear()
        res = grader.run_sealed_test(
            eval_id=raw_1.eval_id,
            suites={"ism": fx.prepared.ood_inputs_paths["ism"]},
            backend="colab",
            gpu="L4",
            separate_eval_vm=False,
            allow_over_budget=True,
        )
        assert res["suites"]["ism"]["overall_pearson_r"] > 0.99
        prov = [ev[1] for ev in mock_colab.events if ev[0] == "provision"]
        assert len(prov) == 1
        assert prov[0] in mock_colab.terminated_leases
        lease = fx.global_db.get_lease(prov[0])
        assert lease is not None
        assert lease.state == LeaseState.TERMINATED
        assert lease.metadata.get("allow_over_budget") is True

        # Reserve floor (50.0 CCU) is STILL strictly enforced even with allow_over_budget=True
        mock_colab.available_budget = 50.0
        with pytest.raises(BudgetExceededError, match="reserve_budget"):
            grader.run_sealed_test(
                eval_id=raw_1.eval_id,
                suites={"ism": fx.prepared.ood_inputs_paths["ism"]},
                backend="colab",
                gpu="L4",
                separate_eval_vm=True,
                allow_over_budget=True,
            )
    finally:
        fx.close()


def test_host_scorer_defaults_to_no_timeout(
    tmp_lab_paths: LabPaths,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Host scorer (`python -I -m weave.lab._grade_worker`) must default to no timeout."""
    import weave.lab.grader as grader_mod
    from weave.lab.engine import LabDaemon

    fx = _create_lab_fixture(
        tmp_lab_paths,
        policy_overrides={"rc_consistency_enabled": False},
    )
    try:
        _write_checkpoint(fx.paths.worktree_dir / "checkpoints" / "m1", slope=2.0, bias=0.5)
        grader = BlindedGrader(
            fx.paths,
            fx.policy,
            TASK,
            fx.sandbox,
            fx.workspace,
            fx.ledger,
            fx.lease_manager,
            n_bootstrap_resamples=50,
        )
        assert grader._scorer_timeout_s is None

        grade_timeouts: list[float | None] = []
        real_run = grader_mod.subprocess.run

        def _spy_run(*args: Any, **kwargs: Any) -> subprocess.CompletedProcess[Any]:
            cmd = args[0] if args else kwargs.get("args", ())
            if isinstance(cmd, (list, tuple)) and "weave.lab._grade_worker" in cmd:
                grade_timeouts.append(kwargs.get("timeout"))
            return real_run(*args, **kwargs)

        monkeypatch.setattr(grader_mod.subprocess, "run", _spy_run)
        raw_1, _ = grader.run_val_eval(
            EvalRequest(
                phase="research",
                checkpoint="checkpoints/m1",
                preds=None,
                backend="local",
            )
        )
        assert raw_1.primary_score is not None and raw_1.primary_score > 0.95
        # Both isolated validation (`mode="validate"`) and scoring (`mode="val"`) have no timeout.
        assert grade_timeouts == [None, None]
    finally:
        fx.close()

    daemon = LabDaemon(fx.paths, sandbox=fx.sandbox, task=TASK)
    assert daemon._scorer_timeout_s is None
    daemon.start()
    try:
        assert daemon._grader is not None
        assert daemon._grader._scorer_timeout_s is None
    finally:
        daemon.stop()


def test_host_scorer_explicit_timeout_is_enforced_and_validated(
    tmp_lab_paths: LabPaths,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An explicit positive `scorer_timeout_s` is validated, forwarded, and enforced."""
    import weave.lab.grader as grader_mod
    from weave.lab.engine import LabDaemon

    fx = _create_lab_fixture(
        tmp_lab_paths,
        policy_overrides={"rc_consistency_enabled": False},
    )
    try:
        for bad_timeout in (0.0, -1.0, float("nan"), float("inf"), True):
            with pytest.raises(ValueError, match="scorer_timeout_s"):
                BlindedGrader(
                    fx.paths,
                    fx.policy,
                    TASK,
                    fx.sandbox,
                    fx.workspace,
                    fx.ledger,
                    fx.lease_manager,
                    scorer_timeout_s=bad_timeout,
                )
            with pytest.raises(ValueError, match="scorer_timeout_s"):
                LabDaemon(
                    fx.paths,
                    sandbox=fx.sandbox,
                    task=TASK,
                    scorer_timeout_s=bad_timeout,
                )

        grader = BlindedGrader(
            fx.paths,
            fx.policy,
            TASK,
            fx.sandbox,
            fx.workspace,
            fx.ledger,
            fx.lease_manager,
            scorer_timeout_s=0.2,
            n_bootstrap_resamples=50,
        )
        assert grader._scorer_timeout_s == pytest.approx(0.2)

        observed_timeouts: list[float | None] = []
        real_run = grader_mod.subprocess.run

        def _slow_grade_run(*args: Any, **kwargs: Any) -> subprocess.CompletedProcess[Any]:
            observed_timeouts.append(kwargs.get("timeout"))
            return real_run(
                [sys.executable, "-c", "import time; time.sleep(5)"],
                timeout=kwargs.get("timeout"),
                check=False,
            )

        monkeypatch.setattr(grader_mod.subprocess, "run", _slow_grade_run)
        scratch = fx.paths.scratch_dir / "timeout_test"
        scratch.mkdir(parents=True, exist_ok=True)
        with pytest.raises(GraderError, match=r"Isolated host scorer timed out after 0\.2s"):
            grader._invoke_grade_worker({"mode": "val"}, scratch)
        assert observed_timeouts == [pytest.approx(0.2)]
    finally:
        fx.close()

    daemon = LabDaemon(fx.paths, sandbox=fx.sandbox, task=TASK, scorer_timeout_s=12.5)
    assert daemon._scorer_timeout_s == pytest.approx(12.5)
    daemon.start()
    try:
        assert daemon._grader is not None
        assert daemon._grader._scorer_timeout_s == pytest.approx(12.5)
    finally:
        daemon.stop()


def test_grader_cleans_up_uncommitted_archive_when_scorer_fails_and_retry_succeeds(
    tmp_lab_paths: LabPaths,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Scorer failure after archival must clean up uncommitted archive so retry succeeds."""
    fx = _create_lab_fixture(
        tmp_lab_paths,
        policy_overrides={"rc_consistency_enabled": False},
    )
    try:
        _write_checkpoint(fx.paths.worktree_dir / "checkpoints" / "m1", slope=3.0, bias=-1.0)
        grader = BlindedGrader(
            fx.paths,
            fx.policy,
            TASK,
            fx.sandbox,
            fx.workspace,
            fx.ledger,
            fx.lease_manager,
            n_bootstrap_resamples=50,
        )

        real_invoke = grader._invoke_grade_worker
        val_calls = 0

        def _flaky_invoke(payload: dict[str, Any], eval_scratch: Path) -> dict[str, Any]:
            nonlocal val_calls
            if payload.get("mode") == "val":
                val_calls += 1
                if val_calls == 1:
                    raise GraderError("Isolated host scorer timed out after 300.0s")
            return real_invoke(payload, eval_scratch)

        monkeypatch.setattr(grader, "_invoke_grade_worker", _flaky_invoke)

        with pytest.raises(GraderError, match="timed out"):
            grader.run_val_eval(
                EvalRequest(
                    phase="research",
                    checkpoint="checkpoints/m1",
                    preds=None,
                    backend="local",
                )
            )

        assert fx.db.count_evals() == 0
        assert not (fx.paths.archive_dir / "eval_0001").exists()

        raw_receipt, _ = grader.run_val_eval(
            EvalRequest(
                phase="research",
                checkpoint="checkpoints/m1",
                preds=None,
                backend="local",
            )
        )
        assert raw_receipt.eval_id == 1
        assert raw_receipt.primary_score is not None and raw_receipt.primary_score > 0.95
        archived_preds = fx.paths.archive_dir / "eval_0001" / "val_preds_unpermuted.parquet"
        assert archived_preds.is_file()
        assert stat.S_IMODE(archived_preds.stat().st_mode) == 0o444
    finally:
        fx.close()


def test_grader_overwrites_stale_readonly_archived_predictions_after_hard_crash(
    tmp_lab_paths: LabPaths,
) -> None:
    """Retry must cleanly replace stale 0o444 val_preds_unpermuted.* left by a hard crash."""
    fx = _create_lab_fixture(
        tmp_lab_paths,
        policy_overrides={"rc_consistency_enabled": False},
    )
    try:
        _write_checkpoint(fx.paths.worktree_dir / "checkpoints" / "m1", slope=3.0, bias=-1.0)
        stale_dir = fx.paths.archive_dir / "eval_0001"
        stale_dir.mkdir(parents=True, exist_ok=True)
        stale_parquet = stale_dir / "val_preds_unpermuted.parquet"
        stale_parquet.write_bytes(b"STALE_CRASH_BYTES")
        os.chmod(stale_parquet, 0o444)
        stale_manifest = stale_dir / "manifest.json"
        stale_manifest.write_text('{"stale": true}\n', encoding="utf-8")
        os.chmod(stale_manifest, 0o444)
        stale_other_ext = stale_dir / "val_preds_unpermuted.npz"
        stale_other_ext.write_bytes(b"STALE_NPZ")
        os.chmod(stale_other_ext, 0o444)

        grader = BlindedGrader(
            fx.paths,
            fx.policy,
            TASK,
            fx.sandbox,
            fx.workspace,
            fx.ledger,
            fx.lease_manager,
            n_bootstrap_resamples=50,
        )
        raw_receipt, _ = grader.run_val_eval(
            EvalRequest(
                phase="research",
                checkpoint="checkpoints/m1",
                preds=None,
                backend="local",
            )
        )
        assert raw_receipt.eval_id == 1
        assert raw_receipt.primary_score is not None and raw_receipt.primary_score > 0.95
        assert stale_parquet.is_file()
        assert stale_parquet.read_bytes() != b"STALE_CRASH_BYTES"
        assert stat.S_IMODE(stale_parquet.stat().st_mode) == 0o444
        assert not stale_other_ext.exists()
    finally:
        fx.close()


def test_copy_tree_or_file_nofollow_rejects_intermediate_symlink_dir(
    tmp_path: Path,
) -> None:
    """H6: intermediate symlink directories in src or dst raise SymlinkViolationError."""
    from weave.lab.grader import _copy_tree_or_file_nofollow

    real_src = tmp_path / "real_src"
    (real_src / "nested").mkdir(parents=True)
    (real_src / "nested" / "weights.bin").write_bytes(b"weights")

    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.txt").write_text("secret", encoding="utf-8")

    # Intermediate symlink inside src tree
    bad_src = tmp_path / "bad_src"
    bad_src.mkdir()
    os.symlink(outside, bad_src / "linkdir")
    with pytest.raises(SymlinkViolationError):
        _copy_tree_or_file_nofollow(bad_src, tmp_path / "dst1")

    # Intermediate symlink along dst path
    bad_dst_parent = tmp_path / "bad_dst_parent"
    os.symlink(outside, bad_dst_parent)
    with pytest.raises(SymlinkViolationError):
        _copy_tree_or_file_nofollow(real_src, bad_dst_parent / "copy_out")


def test_grader_preflight_fails_closed_when_sanitized_ledger_missing_under_ladder(
    tmp_lab_paths: LabPaths,
) -> None:
    """H12: preflight rejects missing sanitized_ledger.jsonl when DB has records under LADDER."""
    fx = _create_lab_fixture(
        tmp_lab_paths,
        policy_overrides={
            "feedback_mode": FeedbackMode.LADDER,
            "rc_consistency_enabled": False,
        },
    )
    try:
        _write_checkpoint(fx.paths.worktree_dir / "checkpoints" / "m1", slope=3.0, bias=-1.0)
        grader = BlindedGrader(
            fx.paths,
            fx.policy,
            TASK,
            fx.sandbox,
            fx.workspace,
            fx.ledger,
            fx.lease_manager,
            n_bootstrap_resamples=20,
        )
        raw_1, _ = grader.run_val_eval(
            EvalRequest(phase="research", checkpoint="checkpoints/m1", preds=None, oof_score=0.95)
        )
        assert raw_1.eval_id == 1
        assert fx.paths.sanitized_ledger_path.is_file()

        fx.paths.sanitized_ledger_path.chmod(0o644)
        fx.paths.sanitized_ledger_path.unlink()

        with pytest.raises(GraderError, match="corrupted ledger"):
            grader.run_val_eval(
                EvalRequest(
                    phase="research", checkpoint="checkpoints/m1", preds=None, oof_score=0.95
                )
            )
        assert fx.db.count_evals() == 1
    finally:
        fx.close()


def test_grader_seq2initiation_forwards_primary_metric_for_epic_prediction_signature(
    tmp_lab_paths: LabPaths,
) -> None:
    """H13: _grade_worker forwards primary_metric so epic.* uses prediction mode."""
    from weave.tasks.base import load_error_signature_npz
    from weave.tasks.registry import get_task
    from weave.types import (
        BranchRecord,
        BranchState,
        EgressProfile,
        ExplorationMode,
        RoundAllocation,
    )

    tmp_lab_paths.ensure_dirs(create_worktree=False)
    rng = np.random.default_rng(31)
    bases = np.array(list("ACGT"))
    n_tr, n_va, seq_len = 8, 6, 32
    tr_seqs = np.asarray(["".join(rng.choice(bases, size=seq_len)) for _ in range(n_tr)])
    va_seqs = np.asarray(["".join(rng.choice(bases, size=seq_len)) for _ in range(n_va)])
    tr_y = rng.uniform(0.0, 1.0, size=(n_tr, 2, seq_len)).astype(np.float32)
    va_y = rng.uniform(0.0, 1.0, size=(n_va, 2, seq_len)).astype(np.float32)

    raw_dir = tmp_lab_paths.lab_home / "raw_s2i"
    raw_dir.mkdir(parents=True, exist_ok=True)
    tr_p = raw_dir / "train.npz"
    va_p = raw_dir / "val.npz"
    np.savez(tr_p, sequences=tr_seqs, targets=tr_y)
    np.savez(va_p, sequences=va_seqs, targets=va_y)

    s2i_task = get_task("seq2initiation")
    prepared = s2i_task.prepare_dataset(
        DatasetBundle(train_path=tr_p, val_path=va_p, task_config={"preset": "epic"}),
        public_dir=tmp_lab_paths.lab_home / "public",
        sealed_dir=tmp_lab_paths.sealed_dir,
        seed=31,
    )
    # Intentionally leave task_config={} so primary_metric='epic.geom_mean' drives prediction mode!
    policy = CampaignPolicy(
        lab_id=tmp_lab_paths.lab_home.name,
        task_name="seq2initiation",
        primary_metric="epic.geom_mean",
        higher_is_better=True,
        allowed_backends=["local"],
        allowed_gpus=[],
        max_compute_budget=10.0,
        reserve_budget=0.0,
        max_val_evals=5,
        baseline_max_evals=1,
        feedback_mode=FeedbackMode.FULL,
        eval_isolation_mode=EvalIsolationMode.STRICT_BLIND,
        egress_profile=EgressProfile.OFFLINE,
        rc_consistency_enabled=False,
        exploration_mode=ExplorationMode.PORTFOLIO,
        portfolio_branches=2,
        max_parallel_branches=1,
        task_config={},
    )
    tmp_lab_paths.policy_path.write_text(policy.canonical_json() + "\n", encoding="utf-8")
    tmp_lab_paths.policy_sha256_path.write_text(policy.canonical_sha256() + "\n", encoding="utf-8")

    s2i_predict = """from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with np.load(args.input, allow_pickle=False) as zf:
        row_id = np.asarray(zf["row_id"])
        n_rows = int(row_id.shape[0])
        seq_len = int(len(str(zf["sequences"][0])))
    preds = np.full((n_rows, 2, seq_len), 0.25, dtype=np.float32)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.output, row_id=row_id, preds=preds)


if __name__ == "__main__":
    main()
"""

    db = LabDB(tmp_lab_paths.db_path)
    gdb = GlobalLeaseDB(tmp_lab_paths.global_leases_db)
    ws = WorkspaceManager(tmp_lab_paths, lab_id=policy.lab_id, db=db)
    ws.init_greenfield({"predict.py": s2i_predict, "requirements.txt": "numpy\n"})
    db.set_meta("prepared_splits", prepared.model_dump(mode="json"))
    ledger = LedgerStore(tmp_lab_paths, db, policy.feedback_mode)
    ledger.write_anchors({"trivial": {"primary_score": 0.1}})
    lm = LeaseManager(
        gdb, policy.lab_id, {}, max_budget=10.0, reserve_budget=0.0, auto_start_reaper=False
    )
    try:
        wt, sha = ws.create_branch_worktree("b1")
        ckpt = wt / "ckpt"
        ckpt.mkdir(parents=True, exist_ok=True)
        (ckpt / "weights.json").write_text("{}", encoding="utf-8")
        db.upsert_branch(
            BranchRecord(
                branch_id="b1",
                lab_id=policy.lab_id,
                display_name="b1",
                architecture_family="wave",
                color_slot=0,
                state=BranchState.ACTIVE,
                base_commit=sha,
                head_commit=sha,
            )
        )
        db.upsert_round_allocation(
            RoundAllocation(
                round_id=1, branch_id="b1", budget_cap=5.0, eval_cap=2, status="running"
            )
        )
        grader = BlindedGrader(
            tmp_lab_paths,
            policy,
            s2i_task,
            BwrapSandbox(use_cgroups=False),
            ws,
            ledger,
            lm,
            prepared_splits=prepared,
            n_bootstrap_resamples=0,
        )
        raw_1, _ = grader.run_val_eval(
            EvalRequest(
                phase="research",
                checkpoint="ckpt",
                branch_id="b1",
                round_id=1,
                worktree_dir=wt,
            )
        )
        assert raw_1.primary_score is not None
        sig_path = tmp_lab_paths.archive_dir / "eval_0001" / "error_signature.npz"
        assert sig_path.is_file()
        sig = load_error_signature_npz(sig_path)
        assert sig.get("signature_mode") == "prediction"
        assert "prediction_sample" in sig
    finally:
        db.close()
        gdb.close()


