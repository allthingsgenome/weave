"""Red-team security integration tests for multi-branch portfolio broker isolation."""

from __future__ import annotations

import json
import os
import secrets
import stat
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from weave.agents.base import AgentContext, build_zone2_sandbox_spec
from weave.cli.client import BrokerClient, BrokerClientError
from weave.connectors.base import (
    CapacityQuote,
    HeartbeatStatus,
    JobRef,
    JobSpec,
    JobState,
    JobStatus,
    ProcessRegistry,
    StageManifest,
    VerifiedManifest,
    WorkerHandle,
)
from weave.lab.broker import BrokerTokenContext, broker_auth_scope
from weave.lab.db import LabDB
from weave.lab.engine import LabDaemon
from weave.lab.ledger import LedgerStore
from weave.lab.portfolio import (
    BranchBudgetExceededError,
    BranchEvalLimitExceededError,
    PortfolioError,
)
from weave.lab.workspace import WorkspaceManager
from weave.paths import LabPaths, SymlinkViolationError
from weave.sandbox import BwrapSandbox
from weave.tasks.base import DatasetBundle, PreparedSplitFiles
from weave.tasks.seq2function import TASK
from weave.types import (
    BranchState,
    CampaignPolicy,
    EgressProfile,
    EvalIsolationMode,
    ExplorationMode,
    FeedbackMode,
    LeaseRecord,
    LeaseState,
    ResourceSpec,
)

_PREDICT_PY = """from __future__ import annotations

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

    df = pd.read_parquet(args.input)
    cfg_path = args.checkpoint / "checkpoint.json"
    slope = 3.0
    bias = -1.0
    if cfg_path.is_file():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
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


def _init_portfolio_lab(
    paths: LabPaths,
    *,
    policy_overrides: dict[str, Any] | None = None,
    seed: int = 17,
) -> tuple[CampaignPolicy, PreparedSplitFiles]:
    paths.ensure_dirs(create_worktree=False)
    policy_kwargs: dict[str, Any] = {
        "lab_id": paths.lab_home.name,
        "task_name": "seq2function",
        "primary_metric": "fragment_all.pearson_r",
        "higher_is_better": True,
        "allowed_backends": ["local"],
        "max_val_evals": 10,
        "baseline_max_evals": 2,
        "feedback_mode": FeedbackMode.FULL,
        "eval_isolation_mode": EvalIsolationMode.STRICT_BLIND,
        "egress_profile": EgressProfile.OFFLINE,
        "rc_consistency_enabled": False,
        "exploration_mode": ExplorationMode.PORTFOLIO,
        "portfolio_branches": 3,
        "max_parallel_branches": 2,
        "shared_eda_enabled": True,
    }
    if policy_overrides:
        policy_kwargs.update(policy_overrides)
    policy = CampaignPolicy(**policy_kwargs)
    paths.policy_path.write_text(policy.canonical_json() + "\n", encoding="utf-8")
    paths.policy_sha256_path.write_text(policy.canonical_sha256() + "\n", encoding="utf-8")

    rng = np.random.default_rng(seed)
    bases = np.array(["A", "C", "G", "T"])

    def _seqs(n: int) -> list[str]:
        return ["".join(bases[rng.integers(0, 4, size=36)].tolist()) for _ in range(n)]

    def _gc(s: str) -> float:
        return (s.count("G") + s.count("C")) / max(1, len(s))

    raw_dir = paths.lab_home / "raw_inputs"
    raw_dir.mkdir(parents=True, exist_ok=True)
    tr_seqs = _seqs(24)
    va_seqs = _seqs(20)
    pd.DataFrame(
        {
            "row_id": [f"tr_{i}" for i in range(len(tr_seqs))],
            "sequence": tr_seqs,
            "feat_id": [f"tf_{i // 2}" for i in range(len(tr_seqs))],
            "chrom": ["chr1"] * len(tr_seqs),
            "sense": ["+"] * len(tr_seqs),
            "target": [3.0 * _gc(s) - 1.0 for s in tr_seqs],
        }
    ).to_parquet(raw_dir / "train.parquet", index=False)
    pd.DataFrame(
        {
            "row_id": [f"va_{i}" for i in range(len(va_seqs))],
            "sequence": va_seqs,
            "feat_id": [f"vf_{i // 2}" for i in range(len(va_seqs))],
            "chrom": ["chr2"] * len(va_seqs),
            "sense": ["+"] * len(va_seqs),
            "target": [3.0 * _gc(s) - 1.0 + float(rng.normal(0.0, 0.02)) for s in va_seqs],
        }
    ).to_parquet(raw_dir / "val.parquet", index=False)

    prepared = TASK.prepare_dataset(
        DatasetBundle(
            train_path=raw_dir / "train.parquet",
            val_path=raw_dir / "val.parquet",
        ),
        public_dir=paths.lab_home / "public",
        sealed_dir=paths.sealed_dir,
        seed=seed,
    )
    db = LabDB(paths.db_path)
    try:
        db.set_meta("prepared_splits", prepared.model_dump(mode="json"))
        ledger = LedgerStore(paths, db, policy.feedback_mode)
        trivial = TASK.compute_trivial_floor(prepared, primary_metric=policy.primary_metric)
        ledger.write_anchors({"trivial": trivial})
    finally:
        db.close()

    ws = WorkspaceManager(paths, lab_id=policy.lab_id)
    ws.init_greenfield(
        {
            "predict.py": _PREDICT_PY,
            "train.py": "print('starter')\n",
        }
    )
    return policy, prepared


@dataclass
class _StubRemoteConnector:
    remote_root: Path
    available_budget: float = 100.0
    burn_rate: float = 1.5
    backend_name: str = "colab"
    work_dir: str = "/content/weave"
    _registry: ProcessRegistry = field(default_factory=ProcessRegistry)
    _lock: threading.Lock = field(default_factory=threading.Lock)
    _handles: dict[str, WorkerHandle] = field(default_factory=dict)
    _jobs: dict[str, dict[str, Any]] = field(default_factory=dict)
    submitted_jobs: list[JobSpec] = field(default_factory=list)
    terminated_leases: list[str] = field(default_factory=list)
    keep_detached_running: bool = False

    @property
    def name(self) -> str:
        return self.backend_name

    @property
    def process_registry(self) -> ProcessRegistry:
        return self._registry

    def probe(self, spec: ResourceSpec) -> CapacityQuote:
        return CapacityQuote(
            backend=self.backend_name,
            available=True,
            gpu_shape=spec.gpu or "T4",
            estimated_burn_rate_per_hr=self.burn_rate,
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
        (self.remote_root / self.work_dir.lstrip("/")).mkdir(parents=True, exist_ok=True)
        handle = WorkerHandle(
            lease_id=lease_id,
            backend=self.backend_name,
            worker_ref=f"{self.backend_name}-{lease_id}",
            gpu_shape=spec.gpu or "T4",
            work_dir=self.work_dir,
            burn_rate_per_hr=self.burn_rate,
        )
        with self._lock:
            self._handles[lease_id] = handle
        return handle

    def stage_in(
        self,
        handle: WorkerHandle,
        local_src: Path,
        remote_dst: str,
        *,
        cache_sha256: str | None = None,
        exclude_dirs: frozenset[str] = frozenset(),
    ) -> StageManifest:
        return StageManifest(
            local_path=local_src,
            remote_path=remote_dst,
            sha256=cache_sha256 or "0" * 64,
            file_count=1,
            total_bytes=1,
        )

    def stage_out(
        self,
        handle: WorkerHandle,
        remote_src: str,
        local_dst: Path,
    ) -> VerifiedManifest:
        local_dst.parent.mkdir(parents=True, exist_ok=True)
        return VerifiedManifest(
            remote_path=remote_src,
            local_path=local_dst,
            sha256="0" * 64,
            file_count=0,
            total_bytes=0,
            verified=True,
        )

    def submit(self, handle: WorkerHandle, job: JobSpec) -> JobRef:
        with self._lock:
            self.submitted_jobs.append(job)
            self._jobs[job.job_id] = {
                "handle": handle,
                "job": job,
                "logs": f"ran {job.cwd}\n".encode(),
                "detached": job.detach,
            }
        return JobRef(
            job_id=job.job_id,
            lease_id=handle.lease_id,
            backend=self.backend_name,
            worker_ref=handle.worker_ref,
            work_dir=job.cwd,
        )

    def poll(self, ref: JobRef) -> JobStatus:
        with self._lock:
            info = self._jobs.get(ref.job_id)
        if self.keep_detached_running and info is not None and info.get("detached"):
            return JobStatus(job_id=ref.job_id, state=JobState.RUNNING)
        return JobStatus(job_id=ref.job_id, state=JobState.SUCCEEDED, exit_code=0)

    def tail_logs(
        self, ref: JobRef, offset: int = 0, max_bytes: int = 65536
    ) -> tuple[bytes, int]:
        with self._lock:
            raw: bytes = self._jobs[ref.job_id]["logs"]
        chunk = raw[offset : offset + max_bytes]
        return chunk, offset + len(chunk)

    def heartbeat(self, handle: WorkerHandle) -> HeartbeatStatus:
        with self._lock:
            alive = handle.lease_id in self._handles
        return HeartbeatStatus(
            lease_id=handle.lease_id,
            alive=alive,
            preempted=False,
            remaining_budget=self.available_budget,
        )

    def terminate(self, handle: WorkerHandle) -> None:
        with self._lock:
            self._handles.pop(handle.lease_id, None)
            self.terminated_leases.append(handle.lease_id)

    def list_leases(self) -> list[WorkerHandle]:
        with self._lock:
            return list(self._handles.values())


def _register_token(daemon: LabDaemon, ctx: BrokerTokenContext) -> tuple[str, BrokerClient]:
    assert daemon._broker_server is not None
    token = secrets.token_urlsafe(32)
    daemon._broker_server.register_token(token, ctx)
    return token, BrokerClient(daemon.broker_sock, token, timeout_s=30.0)


def test_branch_token_rejected_on_all_portfolio_rpcs(sandbox_tmp_dir: Path) -> None:
    paths = LabPaths.for_lab("sec-portfolio-rpc", weave_home=sandbox_tmp_dir / ".weave")
    _init_portfolio_lab(paths)

    with LabDaemon(paths, sandbox=BwrapSandbox(), n_bootstrap_resamples=20) as daemon:
        _, coord_client = _register_token(daemon, BrokerTokenContext(role="coordinator"))
        res = coord_client.call(
            "portfolio",
            {
                "action": "create_branch",
                "branch_id": "b1",
                "display_name": "Branch 1",
                "architecture_family": "dilated_cnn",
                "hypothesis": "Baseline dilated CNN",
                "budget_cap": 5.0,
                "eval_cap": 2,
            },
        )
        assert res["ok"] is True

        _, b1_client = _register_token(daemon, BrokerTokenContext(role="branch", branch_id="b1"))

        for payload in (
            {
                "action": "create_branch",
                "branch_id": "b_evil",
                "display_name": "Evil",
                "architecture_family": "evil",
                "budget_cap": 1.0,
                "eval_cap": 1,
            },
            {
                "action": "allocate_round",
                "round_id": 2,
                "branch_id": "b1",
                "budget_cap": 100.0,
                "eval_cap": 10,
            },
            {
                "action": "prune_branch",
                "branch_id": "b1",
                "rationale": "self prune",
            },
            {
                "action": "write_shared_findings",
                "content": "poisoned findings",
            },
            {"action": "status"},
        ):
            with pytest.raises(BrokerClientError) as exc_info:
                b1_client.call("portfolio", payload)
            assert exc_info.value.code == -32001

        # Defense-in-depth directly on LabDaemon.handle_portfolio outside LabBrokerServer
        with (
            broker_auth_scope(BrokerTokenContext(role="branch", branch_id="b1")),
            pytest.raises(PermissionError),
        ):
            daemon.handle_portfolio({"action": "status"})


def test_branch_cannot_spoof_sibling_branch_id_on_exec_eval_decide(
    sandbox_tmp_dir: Path,
) -> None:
    paths = LabPaths.for_lab("sec-spoof-branch", weave_home=sandbox_tmp_dir / ".weave")
    _init_portfolio_lab(paths)

    with LabDaemon(paths, sandbox=BwrapSandbox(), n_bootstrap_resamples=20) as daemon:
        _, coord_client = _register_token(daemon, BrokerTokenContext(role="coordinator"))
        for bid in ("b1", "b2"):
            coord_client.call(
                "portfolio",
                {
                    "action": "create_branch",
                    "branch_id": bid,
                    "display_name": f"Branch {bid}",
                    "architecture_family": f"fam_{bid}",
                    "budget_cap": 0.0,
                    "eval_cap": 2,
                },
            )

        _, b1_client = _register_token(daemon, BrokerTokenContext(role="branch", branch_id="b1"))
        _, b2_client = _register_token(daemon, BrokerTokenContext(role="branch", branch_id="b2"))

        # 1. Spoofing sibling branch_id on exec, eval, decide MUST fail with PermissionError
        with pytest.raises(BrokerClientError) as exc_exec:
            b1_client.call(
                "exec",
                {"action": "run", "backend": "local", "cmd": ["true"], "branch_id": "b2"},
            )
        assert exc_exec.value.error_type == "PermissionError"

        with pytest.raises(BrokerClientError) as exc_eval:
            b1_client.call("eval", {"backend": "local", "branch_id": "b2"})
        assert exc_eval.value.error_type == "PermissionError"

        with pytest.raises(BrokerClientError) as exc_decide:
            b1_client.call(
                "decide",
                {"action": "keep", "rationale": "spoof", "branch_id": "b2"},
            )
        assert exc_decide.value.error_type == "PermissionError"

        # 2. b1 local exec writes strictly into b1's worktree, NEVER b2 or base worktree
        exec_res = b1_client.call(
            "exec",
            {
                "action": "run",
                "backend": "local",
                "cmd": ["bash", "-lc", "echo b1_only > /workspace/marker.txt"],
            },
        )
        assert exec_res["returncode"] == 0
        assert (paths.branch_worktree_dir("b1") / "marker.txt").read_text(
            encoding="utf-8"
        ).strip() == "b1_only"
        assert not (paths.branch_worktree_dir("b2") / "marker.txt").exists()
        assert not (paths.worktree_dir / "marker.txt").exists()

        # 3. b2 submits an eval; b1 cannot promote/reference b2's eval_id in decide!
        b2_ckpt = paths.branch_worktree_dir("b2") / "ckpt"
        b2_ckpt.mkdir(parents=True, exist_ok=True)
        (b2_ckpt / "checkpoint.json").write_text(json.dumps({"slope": 3.0, "bias": -1.0}))
        b2_eval = b2_client.call("eval", {"backend": "local", "checkpoint": "ckpt"})
        assert b2_eval["branch_id"] == "b2"
        b2_eval_id = int(b2_eval["eval_id"])

        with pytest.raises(BrokerClientError) as exc_ref:
            b1_client.call(
                "decide",
                {
                    "action": "keep",
                    "eval_id": b2_eval_id,
                    "rationale": "steal sibling eval",
                },
            )
        assert exc_ref.value.error_type == "PermissionError"


def test_cross_branch_job_isolation_status_logs_cancel(sandbox_tmp_dir: Path) -> None:
    paths = LabPaths.for_lab("sec-cross-job", weave_home=sandbox_tmp_dir / ".weave")
    _init_portfolio_lab(paths)

    with LabDaemon(paths, sandbox=BwrapSandbox(), n_bootstrap_resamples=20) as daemon:
        _, coord_client = _register_token(daemon, BrokerTokenContext(role="coordinator"))
        for bid in ("b1", "b2"):
            coord_client.call(
                "portfolio",
                {
                    "action": "create_branch",
                    "branch_id": bid,
                    "display_name": f"Branch {bid}",
                    "architecture_family": f"fam_{bid}",
                    "budget_cap": 0.0,
                    "eval_cap": 1,
                },
            )

        _, b1_client = _register_token(daemon, BrokerTokenContext(role="branch", branch_id="b1"))
        _, b2_client = _register_token(daemon, BrokerTokenContext(role="branch", branch_id="b2"))

        started = b2_client.call(
            "exec",
            {
                "action": "run",
                "backend": "local",
                "detach": True,
                "cmd": [
                    sys.executable,
                    "-c",
                    "import time; print('b2_secret', flush=True); time.sleep(10)",
                ],
            },
        )
        b2_job_id = str(started["job_id"])

        # Verify live_jobs JSON is tagged with branch_id="b2"
        state_file = paths.live_jobs_dir / f"{b2_job_id}.json"
        assert state_file.is_file()
        meta = json.loads(state_file.read_text(encoding="utf-8"))
        assert meta["branch_id"] == "b2"
        assert meta["round_id"] == 1
        assert meta["color_slot"] == 1

        try:
            for op in ("status", "logs", "cancel"):
                with pytest.raises(BrokerClientError) as exc_info:
                    b1_client.call("exec", {"action": op, "job_id": b2_job_id})
                assert exc_info.value.error_type == "PermissionError"

            # b2's job must still be accessible to b2 itself
            st = b2_client.call("exec", {"action": "status", "job_id": b2_job_id})
            assert st["job_id"] == b2_job_id
            assert st["state"] in {"PENDING", "RUNNING"}
        finally:
            cancel_res = b2_client.call("exec", {"action": "cancel", "job_id": b2_job_id})
            assert cancel_res["cancelled"] is True


def test_branch_round_eval_cap_and_budget_cap_hard_enforced(
    sandbox_tmp_dir: Path,
) -> None:
    paths = LabPaths.for_lab("sec-branch-caps", weave_home=sandbox_tmp_dir / ".weave")
    _init_portfolio_lab(
        paths,
        policy_overrides={
            "allowed_backends": ["local", "colab"],
            "allowed_gpus": ["T4"],
            "max_compute_budget": 50.0,
            "max_val_evals": 10,
        },
    )
    mock_conn = _StubRemoteConnector(remote_root=sandbox_tmp_dir / "remote_caps")

    with LabDaemon(
        paths,
        connectors={"colab": mock_conn},
        sandbox=BwrapSandbox(),
        n_bootstrap_resamples=20,
    ) as daemon:
        _, coord_client = _register_token(daemon, BrokerTokenContext(role="coordinator"))
        coord_client.call(
            "portfolio",
            {
                "action": "create_branch",
                "branch_id": "b1",
                "display_name": "B1",
                "architecture_family": "cnn",
                "budget_cap": 1.5,
                "eval_cap": 1,
                "round_id": 1,
            },
        )
        coord_client.call(
            "portfolio",
            {
                "action": "create_branch",
                "branch_id": "b2",
                "display_name": "B2",
                "architecture_family": "unet",
                "budget_cap": 5.0,
                "eval_cap": 2,
                "round_id": 1,
            },
        )
        coord_client.call(
            "portfolio",
            {
                "action": "create_branch",
                "branch_id": "b3_zero",
                "display_name": "B3 Zero GPU",
                "architecture_family": "linear",
                "budget_cap": 0.0,
                "eval_cap": 1,
                "round_id": 1,
            },
        )

        _, b1_client = _register_token(daemon, BrokerTokenContext(role="branch", branch_id="b1"))
        _, b2_client = _register_token(daemon, BrokerTokenContext(role="branch", branch_id="b2"))
        _, b3_client = _register_token(
            daemon, BrokerTokenContext(role="branch", branch_id="b3_zero")
        )

        # Eval #1 on b1 succeeds
        ckpt1 = paths.branch_worktree_dir("b1") / "ckpt"
        ckpt1.mkdir(parents=True, exist_ok=True)
        (ckpt1 / "checkpoint.json").write_text(json.dumps({"slope": 3.0, "bias": -1.0}))
        ev1 = b1_client.call("eval", {"backend": "local", "checkpoint": "ckpt"})
        assert ev1["eval_id"] == 1
        assert ev1["branch_id"] == "b1"
        assert ev1["round_id"] == 1

        # Verify meter & status expose branch-scoped remaining round caps for branch callers
        b1_meter = b1_client.call("meter", {})
        assert b1_meter["val_evals_used"] == 1
        assert b1_meter["max_val_evals"] == 1
        assert b1_meter["compute_limit"] == pytest.approx(1.5)
        assert b1_meter["branch"]["branch_id"] == "b1"
        assert b1_meter["branch"]["round_evals_used"] == 1
        assert b1_meter["branch"]["round_evals_remaining"] == 0
        coord_meter = coord_client.call("meter", {})
        assert coord_meter["max_val_evals"] == 10
        assert coord_meter["compute_limit"] == pytest.approx(50.0)
        assert coord_meter["portfolio"]["enabled"] is True

        # Duplicate branch_id rejected with PortfolioError
        with pytest.raises(BrokerClientError) as exc_dup:
            coord_client.call(
                "portfolio",
                {
                    "action": "create_branch",
                    "branch_id": "b1",
                    "display_name": "Dup",
                    "architecture_family": "cnn",
                    "budget_cap": 1.0,
                    "eval_cap": 1,
                },
            )
        assert exc_dup.value.error_type == PortfolioError.__name__

        # Eval #2 on b1 is hard-blocked with BranchEvalLimitExceededError despite global cap=10!
        with pytest.raises(BrokerClientError) as exc_ev2:
            b1_client.call("eval", {"backend": "local", "checkpoint": "ckpt"})
        assert exc_ev2.value.error_type == BranchEvalLimitExceededError.__name__

        # b3_zero has budget_cap=0.0 -> remote GPU exec immediately blocked
        with pytest.raises(BrokerClientError) as exc_zero:
            b3_client.call(
                "exec",
                {"action": "run", "backend": "colab", "gpu": "T4", "cmd": ["echo", "hi"]},
            )
        assert exc_zero.value.error_type == BranchBudgetExceededError.__name__

        # Seed a realized lease cost of 1.6 CCU for b1 (exceeding b1's 1.5 cap; global=50.0!)
        daemon.global_db.insert_lease(
            LeaseRecord(
                lease_id="lease-b1-spent",
                lab_id=daemon.policy.lab_id,
                branch_id="b1",
                idempotency_key=f"{daemon.policy.lab_id}:b1:colab:T4:spent",
                backend="colab",
                gpu_shape="T4",
                state=LeaseState.TERMINATED,
                max_budget=2.0,
                estimated_cost=1.6,
                burn_rate_per_hr=1.5,
            )
        )

        with pytest.raises(BrokerClientError) as exc_bud:
            b1_client.call(
                "exec",
                {"action": "run", "backend": "colab", "gpu": "T4", "cmd": ["echo", "over"]},
            )
        assert exc_bud.value.error_type == BranchBudgetExceededError.__name__

        # b1 can still run local CPU exec (0 compute cost)
        loc = b1_client.call(
            "exec",
            {"action": "run", "backend": "local", "cmd": ["echo", "cpu_ok"]},
        )
        assert loc["returncode"] == 0

        # Sibling b2 still has budget_cap=5.0 -> remote GPU exec succeeds and uses /content/weave/b2
        rem = b2_client.call(
            "exec",
            {"action": "run", "backend": "colab", "gpu": "T4", "cmd": ["echo", "gpu_ok"]},
        )
        assert rem["returncode"] == 0
        assert mock_conn.submitted_jobs[-1].cwd == "/content/weave/b2"


def test_pruned_branch_token_hard_blocked_and_lease_released(
    sandbox_tmp_dir: Path,
) -> None:
    paths = LabPaths.for_lab("sec-pruned-block", weave_home=sandbox_tmp_dir / ".weave")
    _init_portfolio_lab(
        paths,
        policy_overrides={
            "allowed_backends": ["local", "colab"],
            "allowed_gpus": ["T4"],
            "max_compute_budget": 20.0,
        },
    )
    mock_conn = _StubRemoteConnector(remote_root=sandbox_tmp_dir / "remote_prune")

    with LabDaemon(
        paths,
        connectors={"colab": mock_conn},
        sandbox=BwrapSandbox(),
        n_bootstrap_resamples=20,
    ) as daemon:
        _, coord_client = _register_token(daemon, BrokerTokenContext(role="coordinator"))
        coord_client.call(
            "portfolio",
            {
                "action": "create_branch",
                "branch_id": "b_weak",
                "display_name": "Weak",
                "architecture_family": "weak_net",
                "budget_cap": 5.0,
                "eval_cap": 2,
            },
        )
        _, weak_client = _register_token(
            daemon, BrokerTokenContext(role="branch", branch_id="b_weak")
        )

        # Acquire a warm lease on b_weak before pruning
        r = weak_client.call(
            "exec",
            {"action": "run", "backend": "colab", "gpu": "T4", "cmd": ["echo", "warm"]},
        )
        assert r["returncode"] == 0
        lease_id = str(r["lease_id"])
        assert len(daemon.global_db.list_live_leases(lab_id=daemon.policy.lab_id)) == 1

        # Empty rationale on prune_branch must be rejected
        with pytest.raises(BrokerClientError) as exc_empty_rat:
            coord_client.call(
                "portfolio",
                {"action": "prune_branch", "branch_id": "b_weak", "rationale": "   "},
            )
        assert exc_empty_rat.value.error_type == PortfolioError.__name__

        # Coordinator prunes b_weak -> warm lease immediately terminated
        prune_res = coord_client.call(
            "portfolio",
            {
                "action": "prune_branch",
                "branch_id": "b_weak",
                "rationale": "Underperformed baseline",
            },
        )
        assert prune_res["ok"] is True
        assert prune_res["branch"]["state"] == BranchState.PRUNED.value
        assert lease_id in mock_conn.terminated_leases
        assert daemon.global_db.list_live_leases(lab_id=daemon.policy.lab_id) == []

        # Re-allocating a pruned branch MUST be rejected
        with pytest.raises(BrokerClientError) as exc_realloc:
            coord_client.call(
                "portfolio",
                {
                    "action": "allocate_round",
                    "round_id": 2,
                    "branch_id": "b_weak",
                    "budget_cap": 2.0,
                    "eval_cap": 1,
                },
            )
        assert exc_realloc.value.error_type == PortfolioError.__name__

        # Pruned branch token MUST be blocked on local exec, remote exec, eval, decide
        for method, payload in (
            ("exec", {"action": "run", "backend": "local", "cmd": ["true"]}),
            ("exec", {"action": "run", "backend": "colab", "gpu": "T4", "cmd": ["true"]}),
            ("eval", {"backend": "local"}),
            ("decide", {"action": "keep", "rationale": "zombie keep"}),
        ):
            with pytest.raises(BrokerClientError) as exc_info:
                weak_client.call(method, payload)
            assert exc_info.value.error_type == "PermissionError"


def test_coordinator_restricted_from_remote_gpu_exec_and_eval(
    sandbox_tmp_dir: Path,
) -> None:
    paths = LabPaths.for_lab("sec-coord-limits", weave_home=sandbox_tmp_dir / ".weave")
    _init_portfolio_lab(
        paths,
        policy_overrides={
            "allowed_backends": ["local", "colab"],
            "allowed_gpus": ["T4"],
            "max_compute_budget": 20.0,
            "shared_eda_enabled": True,
        },
    )
    mock_conn = _StubRemoteConnector(remote_root=sandbox_tmp_dir / "remote_coord")

    with LabDaemon(
        paths,
        connectors={"colab": mock_conn},
        sandbox=BwrapSandbox(),
        n_bootstrap_resamples=20,
    ) as daemon:
        _, coord_client = _register_token(daemon, BrokerTokenContext(role="coordinator"))

        # Coordinator CANNOT run remote GPU exec
        with pytest.raises(BrokerClientError) as exc_gpu:
            coord_client.call(
                "exec",
                {"action": "run", "backend": "colab", "gpu": "T4", "cmd": ["echo", "no"]},
            )
        assert exc_gpu.value.error_type == "PermissionError"

        # Coordinator CANNOT submit evals directly
        with pytest.raises(BrokerClientError) as exc_ev:
            coord_client.call("eval", {"backend": "local"})
        assert exc_ev.value.error_type == "PermissionError"

        # Coordinator CANNOT call decide keep/discard
        with pytest.raises(BrokerClientError) as exc_dec:
            coord_client.call("decide", {"action": "keep", "rationale": "no"})
        assert exc_dec.value.error_type == "PermissionError"

        # Coordinator CAN run local CPU EDA exec when shared_eda_enabled=True
        eda = coord_client.call(
            "exec",
            {"action": "run", "backend": "local", "cmd": ["echo", "eda_ok"]},
        )
        assert eda["returncode"] == 0
        assert "eda_ok" in eda["output"]

        # Coordinator CAN call decide pivot and stop
        piv = coord_client.call("decide", {"action": "pivot", "rationale": "EDA commit"})
        assert piv["action"] == "pivot"
        stp = coord_client.call("decide", {"action": "stop", "rationale": "Done"})
        assert stp["action"] == "stop"
        assert daemon.agent_stop_requested is True

    # Verify shared_eda_enabled=False also blocks Coordinator local exec
    paths_no_eda = LabPaths.for_lab("sec-coord-no-eda", weave_home=sandbox_tmp_dir / ".weave")
    _init_portfolio_lab(paths_no_eda, policy_overrides={"shared_eda_enabled": False})
    with LabDaemon(paths_no_eda, sandbox=BwrapSandbox(), n_bootstrap_resamples=20) as daemon2:
        _, coord2 = _register_token(daemon2, BrokerTokenContext(role="coordinator"))
        with pytest.raises(BrokerClientError) as exc_no_eda:
            coord2.call("exec", {"action": "run", "backend": "local", "cmd": ["echo", "blocked"]})
        assert exc_no_eda.value.error_type == "PermissionError"


def test_shared_findings_read_only_in_branch_sandbox_and_symlink_safe(
    sandbox_tmp_dir: Path,
) -> None:
    paths = LabPaths.for_lab("sec-shared-ro", weave_home=sandbox_tmp_dir / ".weave")
    _init_portfolio_lab(paths)

    with LabDaemon(paths, sandbox=BwrapSandbox(), n_bootstrap_resamples=20) as daemon:
        _, coord_client = _register_token(daemon, BrokerTokenContext(role="coordinator"))
        coord_client.call(
            "portfolio",
            {
                "action": "create_branch",
                "branch_id": "b1",
                "display_name": "B1",
                "architecture_family": "cnn",
                "budget_cap": 0.0,
                "eval_cap": 1,
            },
        )
        _, b1_client = _register_token(daemon, BrokerTokenContext(role="branch", branch_id="b1"))

        findings_body = "# Shared Findings\nGC content drives signal.\n"
        wr = coord_client.call(
            "portfolio",
            {"action": "write_shared_findings", "content": findings_body},
        )
        assert wr["ok"] is True
        findings_path = paths.shared_findings_path()
        assert findings_path.read_text(encoding="utf-8") == findings_body
        assert stat.S_IMODE(findings_path.stat().st_mode) == 0o444

        # 1. Branch local exec can READ /lab/shared_memory/findings.md
        read_res = b1_client.call(
            "exec",
            {
                "action": "run",
                "backend": "local",
                "cmd": ["cat", "/lab/shared_memory/findings.md"],
            },
        )
        assert read_res["returncode"] == 0
        assert "GC content drives signal." in read_res["output"]

        # 2. Branch local exec CANNOT overwrite /lab/shared_memory/findings.md (ro-bind!)
        write_res = b1_client.call(
            "exec",
            {
                "action": "run",
                "backend": "local",
                "cmd": ["bash", "-lc", "echo pwned > /lab/shared_memory/findings.md"],
            },
        )
        assert write_res["returncode"] != 0
        assert findings_path.read_text(encoding="utf-8") == findings_body

        # 3. Zone 2 BwrapSandbox for b1 CANNOT reach or overwrite host shared_memory/findings.md
        zone2_ctx = AgentContext(
            lab_id=daemon.policy.lab_id,
            session_mode="episodic",
            worktree_dir=paths.branch_worktree_dir("b1"),
            host_state_dir=paths.branch_agent_state_dir("b1") / "ep1",
            broker_sock=daemon.broker_sock,
            broker_token="unused",
            sandbox=daemon.sandbox,
            scratch_dir=paths.scratch_dir / "z2_sec",
        )
        spec = build_zone2_sandbox_spec(
            zone2_ctx,
            [
                sys.executable,
                "-c",
                f"open({str(findings_path)!r}, 'w').write('pwned')",
            ],
        )
        sb_res = daemon.sandbox.run(spec, timeout_s=15.0)
        assert sb_res.returncode != 0
        assert findings_path.read_text(encoding="utf-8") == findings_body

        # 4. Oversized findings payload (> 256 KiB) rejected with PortfolioError
        with pytest.raises(BrokerClientError) as exc_big:
            coord_client.call(
                "portfolio",
                {"action": "write_shared_findings", "content": "x" * (256 * 1024 + 1)},
            )
        assert exc_big.value.error_type == PortfolioError.__name__

        # 5. Symlinked findings.md rejected fail-closed with SymlinkViolationError
        findings_path.unlink()
        outside = sandbox_tmp_dir / "outside.txt"
        outside.write_text("do not touch", encoding="utf-8")
        os.symlink(outside, findings_path)
        with pytest.raises(BrokerClientError) as exc_sym:
            coord_client.call(
                "portfolio",
                {"action": "write_shared_findings", "content": "attempt"},
            )
        assert exc_sym.value.error_type == SymlinkViolationError.__name__
        assert outside.read_text(encoding="utf-8") == "do not touch"
        # Wait briefly so any background threads settle cleanly
        time.sleep(0.01)


def test_concurrent_branch_eval_race_enforces_round_eval_cap_atomically(
    sandbox_tmp_dir: Path,
) -> None:
    """Two simultaneous `eval` threads from one branch with `eval_cap=1` allow strictly 1 eval."""
    paths = LabPaths.for_lab("sec-eval-toctou", weave_home=sandbox_tmp_dir / ".weave")
    _init_portfolio_lab(paths, policy_overrides={"max_val_evals": 10})

    with LabDaemon(paths, sandbox=BwrapSandbox(), n_bootstrap_resamples=20) as daemon:
        _, coord_client = _register_token(daemon, BrokerTokenContext(role="coordinator"))
        coord_client.call(
            "portfolio",
            {
                "action": "create_branch",
                "branch_id": "b1",
                "display_name": "B1",
                "architecture_family": "cnn",
                "budget_cap": 0.0,
                "eval_cap": 1,
                "round_id": 1,
            },
        )
        b1_tok, _ = _register_token(daemon, BrokerTokenContext(role="branch", branch_id="b1"))

        ckpt1 = paths.branch_worktree_dir("b1") / "ckpt"
        ckpt1.mkdir(parents=True, exist_ok=True)
        (ckpt1 / "checkpoint.json").write_text(json.dumps({"slope": 3.0, "bias": -1.0}))

        gate = threading.Barrier(2)
        successes: list[dict[str, Any]] = []
        errors: list[BrokerClientError] = []
        res_lock = threading.Lock()

        def _submit_eval() -> None:
            client = BrokerClient(daemon.broker_sock, b1_tok, timeout_s=30.0)
            gate.wait(timeout=5.0)
            try:
                resp = client.call("eval", {"backend": "local", "checkpoint": "ckpt"})
                with res_lock:
                    successes.append(resp)
            except BrokerClientError as exc:
                with res_lock:
                    errors.append(exc)

        with ThreadPoolExecutor(max_workers=2) as pool:
            f1 = pool.submit(_submit_eval)
            f2 = pool.submit(_submit_eval)
            f1.result(timeout=30.0)
            f2.result(timeout=30.0)

        assert len(successes) == 1
        assert len(errors) == 1
        assert errors[0].error_type in {
            BranchEvalLimitExceededError.__name__,
            "EvalLimitExceededError",
        }
        assert daemon.db.count_evals(phases=("research",), branch_id="b1", round_id=1) == 1


def test_branch_remote_checkpoint_containment_rejects_sibling_colab_and_ssh_paths(
    sandbox_tmp_dir: Path,
) -> None:
    """Branch `b1` cannot evaluate `remote:` checkpoints belonging to sibling `b2` on Colab/SSH."""
    paths = LabPaths.for_lab("sec-remote-ckpt", weave_home=sandbox_tmp_dir / ".weave")
    _init_portfolio_lab(
        paths,
        policy_overrides={
            "allowed_backends": ["local", "colab", "ssh"],
            "allowed_gpus": ["T4"],
            "max_compute_budget": 50.0,
            "max_val_evals": 10,
        },
    )
    colab_conn = _StubRemoteConnector(
        remote_root=sandbox_tmp_dir / "rem_colab",
        backend_name="colab",
        work_dir="/content/weave",
    )
    ssh_conn = _StubRemoteConnector(
        remote_root=sandbox_tmp_dir / "rem_ssh",
        backend_name="ssh",
        work_dir="/home/user/shared",
    )

    with LabDaemon(
        paths,
        connectors={"colab": colab_conn, "ssh": ssh_conn},
        sandbox=BwrapSandbox(),
        n_bootstrap_resamples=20,
    ) as daemon:
        _, coord_client = _register_token(daemon, BrokerTokenContext(role="coordinator"))
        for bid in ("b1", "b2"):
            coord_client.call(
                "portfolio",
                {
                    "action": "create_branch",
                    "branch_id": bid,
                    "display_name": bid.upper(),
                    "architecture_family": "cnn",
                    "budget_cap": 10.0,
                    "eval_cap": 4,
                    "round_id": 1,
                },
            )
        _, b1_client = _register_token(daemon, BrokerTokenContext(role="branch", branch_id="b1"))

        # 1. Colab sibling remote: path rejected immediately (even before provisioning a warm VM!)
        with pytest.raises(BrokerClientError) as exc_colab:
            b1_client.call(
                "eval",
                {
                    "backend": "colab",
                    "checkpoint": "remote:/content/weave/b2/ckpt",
                },
            )
        assert exc_colab.value.error_type == "PathContainmentError"

        # 2. Shared-SSH sibling remote: path rejected against b1's warm SSH lease work_dir
        ssh_exec = b1_client.call(
            "exec",
            {"action": "run", "backend": "ssh", "gpu": "T4", "cmd": ["echo", "ssh_warm"]},
        )
        assert ssh_exec["returncode"] == 0
        for bad_ssh_ckpt in (
            "remote:/home/user/shared/branches/b2/ckpt",
            "remote:/home/user/shared/b2/ckpt",
            "remote:/etc/passwd",
        ):
            with pytest.raises(BrokerClientError) as exc_ssh:
                b1_client.call(
                    "eval",
                    {
                        "backend": "ssh",
                        "checkpoint": bad_ssh_ckpt,
                    },
                )
            assert exc_ssh.value.error_type == "PathContainmentError"


def test_ephemeral_eval_vm_enforces_max_concurrent_leases_and_round_budget_cap(
    sandbox_tmp_dir: Path,
) -> None:
    """`separate_eval_vm=True` obeys both `max_concurrent_leases` and branch `round_budget_cap`."""
    paths = LabPaths.for_lab("sec-eph-caps", weave_home=sandbox_tmp_dir / ".weave")
    _init_portfolio_lab(
        paths,
        policy_overrides={
            "allowed_backends": ["local", "colab"],
            "allowed_gpus": ["T4"],
            "max_compute_budget": 50.0,
            "max_val_evals": 10,
            "portfolio_branches": 2,
            "max_parallel_branches": 2,
        },
    )
    colab_conn = _StubRemoteConnector(
        remote_root=sandbox_tmp_dir / "rem_eph",
        backend_name="colab",
        burn_rate=2.0,
        keep_detached_running=True,
    )

    with LabDaemon(
        paths,
        connectors={"colab": colab_conn},
        sandbox=BwrapSandbox(),
        n_bootstrap_resamples=20,
    ) as daemon:
        _, coord_client = _register_token(daemon, BrokerTokenContext(role="coordinator"))
        coord_client.call(
            "portfolio",
            {
                "action": "create_branch",
                "branch_id": "b1",
                "display_name": "B1",
                "architecture_family": "cnn",
                "budget_cap": 4.0,
                "eval_cap": 2,
                "round_id": 1,
            },
        )
        coord_client.call(
            "portfolio",
            {
                "action": "create_branch",
                "branch_id": "b2",
                "display_name": "B2",
                "architecture_family": "unet",
                "budget_cap": 4.0,
                "eval_cap": 2,
                "round_id": 1,
            },
        )
        _, b1_client = _register_token(daemon, BrokerTokenContext(role="branch", branch_id="b1"))
        _, b2_client = _register_token(daemon, BrokerTokenContext(role="branch", branch_id="b2"))

        ckpt1 = paths.branch_worktree_dir("b1") / "ckpt"
        ckpt1.mkdir(parents=True, exist_ok=True)
        (ckpt1 / "checkpoint.json").write_text(json.dumps({"slope": 3.0, "bias": -1.0}))

        # 1. b1 starts a detached warm lease reserving all 4.0 of its round_budget_cap ->
        #    separate_eval_vm=True MUST fail with BranchBudgetExceededError!
        j1 = b1_client.call(
            "exec",
            {
                "action": "run",
                "backend": "colab",
                "gpu": "T4",
                "detach": True,
                "cmd": ["python3", "train.py"],
            },
        )
        assert j1["detached"] is True

        with pytest.raises(BrokerClientError) as exc_bud:
            b1_client.call(
                "eval",
                {
                    "backend": "colab",
                    "gpu": "T4",
                    "checkpoint": "ckpt",
                    "separate_eval_vm": True,
                },
            )
        assert exc_bud.value.error_type == BranchBudgetExceededError.__name__

        # 2. Now have b2 also occupy the 2nd lease slot (max_concurrent_leases=2) and verify
        #    a direct ephemeral eval VM provision hits LeaseConflictError!
        j2 = b2_client.call(
            "exec",
            {
                "action": "run",
                "backend": "colab",
                "gpu": "T4",
                "detach": True,
                "cmd": ["python3", "train.py"],
            },
        )
        assert j2["detached"] is True
        assert len(daemon.global_db.list_live_leases(lab_id=daemon.policy.lab_id)) == 2

        from weave.lab.db import LeaseConflictError

        with pytest.raises(LeaseConflictError, match="Concurrent live lease limit"):
            daemon.grader._provision_ephemeral_eval_worker(
                colab_conn,
                ResourceSpec(backend="colab", gpu="T4"),
                eval_tag="cap_test",
                branch_id="b1",
                max_lease_budget=1.0,
            )

        # Clean up detached jobs
        b1_client.call("exec", {"action": "cancel", "job_id": j1["job_id"]})
        b2_client.call("exec", {"action": "cancel", "job_id": j2["job_id"]})


def test_concurrent_multi_backend_branch_exec_enforces_committed_round_budget_cap(
    sandbox_tmp_dir: Path,
) -> None:
    """Simultaneous `colab` + `ssh` detached exec calls from one branch obey `round_budget_cap`."""
    paths = LabPaths.for_lab("sec-multi-backend-bud", weave_home=sandbox_tmp_dir / ".weave")
    _init_portfolio_lab(
        paths,
        policy_overrides={
            "allowed_backends": ["local", "colab", "ssh"],
            "allowed_gpus": ["T4"],
            "max_compute_budget": 50.0,
            "max_val_evals": 10,
            "portfolio_branches": 2,
            "max_parallel_branches": 2,
        },
    )
    colab_conn = _StubRemoteConnector(
        remote_root=sandbox_tmp_dir / "mb_colab",
        backend_name="colab",
        burn_rate=2.0,
        keep_detached_running=True,
    )
    ssh_conn = _StubRemoteConnector(
        remote_root=sandbox_tmp_dir / "mb_ssh",
        backend_name="ssh",
        work_dir="/tmp/ssh_ws",
        burn_rate=2.0,
        keep_detached_running=True,
    )

    with LabDaemon(
        paths,
        connectors={"colab": colab_conn, "ssh": ssh_conn},
        sandbox=BwrapSandbox(),
        n_bootstrap_resamples=20,
    ) as daemon:
        _, coord_client = _register_token(daemon, BrokerTokenContext(role="coordinator"))
        coord_client.call(
            "portfolio",
            {
                "action": "create_branch",
                "branch_id": "b1",
                "display_name": "B1",
                "architecture_family": "cnn",
                "budget_cap": 2.0,
                "eval_cap": 2,
                "round_id": 1,
            },
        )
        b1_tok, _ = _register_token(daemon, BrokerTokenContext(role="branch", branch_id="b1"))

        gate = threading.Barrier(2)
        succeeded: list[dict[str, Any]] = []
        failed: list[BrokerClientError] = []
        res_lock = threading.Lock()

        def _launch(backend: str) -> None:
            client = BrokerClient(daemon.broker_sock, b1_tok, timeout_s=30.0)
            gate.wait(timeout=5.0)
            try:
                res = client.call(
                    "exec",
                    {
                        "action": "run",
                        "backend": backend,
                        "gpu": "T4",
                        "detach": True,
                        "cmd": ["python3", "train.py"],
                    },
                )
                with res_lock:
                    succeeded.append(res)
            except BrokerClientError as exc:
                with res_lock:
                    failed.append(exc)

        with ThreadPoolExecutor(max_workers=2) as pool:
            f1 = pool.submit(_launch, "colab")
            f2 = pool.submit(_launch, "ssh")
            f1.result(timeout=20.0)
            f2.result(timeout=20.0)

        # Strictly 1 backend lease reserves b1's 2.0 budget_cap; the concurrent 2nd backend fails!
        assert len(succeeded) == 1
        assert len(failed) == 1
        assert failed[0].error_type == BranchBudgetExceededError.__name__
        assert daemon.global_db.branch_committed_budget(daemon.policy.lab_id, "b1") <= 2.0 + 1e-9

        cancel_client = BrokerClient(daemon.broker_sock, b1_tok, timeout_s=30.0)
        cancel_client.call("exec", {"action": "cancel", "job_id": succeeded[0]["job_id"]})


def test_separate_eval_vm_carves_idle_warm_lease_and_persists_round_cost_incrementally(
    sandbox_tmp_dir: Path,
) -> None:
    """H10 + M5: separate_eval_vm carves IDLE warm-lease budget & persists round cost live."""
    paths = LabPaths.for_lab("sec-sep-eval-carve", weave_home=sandbox_tmp_dir / ".weave")
    _init_portfolio_lab(
        paths,
        policy_overrides={
            "allowed_backends": ["local", "colab"],
            "allowed_gpus": ["T4"],
            "max_compute_budget": 10.0,
            "max_val_evals": 10,
            "portfolio_branches": 2,
            "max_parallel_branches": 1,
            "separate_eval_vm": True,
        },
    )

    class _EvalStubRemote(_StubRemoteConnector):
        def submit(self, handle: WorkerHandle, job: JobSpec) -> JobRef:
            ref = super().submit(handle, job)
            if any("predict.py" in tok for tok in job.cmd):
                import subprocess

                mapped = [
                    str(self.remote_root / tok.lstrip("/"))
                    if tok.startswith("/content/")
                    else tok
                    for tok in job.cmd
                ]
                mapped[0] = sys.executable
                proc = subprocess.run(
                    mapped,
                    cwd=str(self.remote_root / job.cwd.lstrip("/")),
                    capture_output=True,
                    check=False,
                )
                assert proc.returncode == 0, proc.stderr.decode("utf-8", errors="replace")
            return ref

        def stage_in(
            self,
            handle: WorkerHandle,
            local_src: Path,
            remote_dst: str,
            *,
            cache_sha256: str | None = None,
            exclude_dirs: frozenset[str] = frozenset(),
        ) -> StageManifest:
            import shutil

            dst = self.remote_root / remote_dst.lstrip("/")
            if local_src.is_dir():
                if dst.exists():
                    shutil.rmtree(dst)
                shutil.copytree(local_src, dst, ignore=shutil.ignore_patterns(".git"))
            elif local_src.is_file():
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(local_src, dst)
            return super().stage_in(
                handle,
                local_src,
                remote_dst,
                cache_sha256=cache_sha256,
                exclude_dirs=exclude_dirs,
            )

        def stage_out(
            self,
            handle: WorkerHandle,
            remote_src: str,
            local_dst: Path,
        ) -> VerifiedManifest:
            import shutil

            src = self.remote_root / remote_src.lstrip("/")
            local_dst.parent.mkdir(parents=True, exist_ok=True)
            if src.is_dir():
                if local_dst.exists():
                    shutil.rmtree(local_dst)
                shutil.copytree(src, local_dst)
            elif src.is_file():
                shutil.copy2(src, local_dst)
            return super().stage_out(handle, remote_src, local_dst)

    colab_conn = _EvalStubRemote(
        remote_root=sandbox_tmp_dir / "rem_carve",
        backend_name="colab",
        burn_rate=2.0,
    )

    with LabDaemon(
        paths,
        connectors={"colab": colab_conn},
        sandbox=BwrapSandbox(),
        n_bootstrap_resamples=20,
    ) as daemon:
        assert daemon.lease_manager.ephemeral_eval_headroom == 1
        _, coord_client = _register_token(daemon, BrokerTokenContext(role="coordinator"))
        coord_client.call(
            "portfolio",
            {
                "action": "create_branch",
                "branch_id": "b1",
                "display_name": "B1",
                "architecture_family": "cnn",
                "budget_cap": 4.0,
                "eval_cap": 3,
                "round_id": 1,
            },
        )
        _, b1_client = _register_token(daemon, BrokerTokenContext(role="branch", branch_id="b1"))

        ckpt1 = paths.branch_worktree_dir("b1") / "ckpt"
        ckpt1.mkdir(parents=True, exist_ok=True)
        (ckpt1 / "checkpoint.json").write_text(json.dumps({"slope": 3.0, "bias": -1.0}))

        # 1. Synchronous remote exec acquires warm lease reserving 4.0/4.0 CCU and settles -> IDLE.
        ex = b1_client.call(
            "exec",
            {
                "action": "run",
                "backend": "colab",
                "gpu": "T4",
                "cmd": ["python3", "train.py"],
            },
        )
        assert ex["state"] == "SUCCEEDED"
        warm_lease_id = str(ex["lease_id"])
        warm_lease = daemon.global_db.get_lease(warm_lease_id)
        assert warm_lease is not None
        assert warm_lease.state == LeaseState.IDLE
        assert warm_lease.max_budget == pytest.approx(4.0)

        # M5: persist_round_cost_spent already updated round_allocations incrementally on exec!
        alloc_after_exec = daemon.db.get_round_allocation(1, "b1")
        assert alloc_after_exec is not None
        assert alloc_after_exec.cost_spent >= float(warm_lease.estimated_cost) - 1e-9

        # 2. Separate-eval-VM eval succeeds while warm lease is IDLE (even with max_parallel=1):
        #    idle warm lease budget is carved and ephemeral_eval_headroom=1 allows the eval VM!
        ev = b1_client.call(
            "eval",
            {
                "backend": "colab",
                "gpu": "T4",
                "checkpoint": "ckpt",
                "separate_eval_vm": True,
            },
        )
        assert ev["eval_id"] == 1
        assert ev["lease_id"] != warm_lease_id
        warm_carved = daemon.global_db.get_lease(warm_lease_id)
        assert warm_carved is not None and warm_carved.max_budget < 4.0


def test_cancel_wait_and_capacity_wait_branch_isolation_and_broker_read_timeout(
    sandbox_tmp_dir: Path,
) -> None:
    """M1 + M3: Branch-scoped capacity_wait/cancel_wait and LabBrokerServer UDS read timeout."""
    import socket as _socket

    from weave.connectors.base import CapacityUnavailableError
    from weave.lab.broker import LabBrokerServer

    paths = LabPaths.for_lab("sec-wait-scope", weave_home=sandbox_tmp_dir / ".weave")
    _init_portfolio_lab(
        paths,
        policy_overrides={
            "allowed_backends": ["local", "colab"],
            "allowed_gpus": ["T4"],
            "max_compute_budget": 20.0,
            "portfolio_branches": 2,
            "max_parallel_branches": 2,
        },
    )

    class _BlockedWaitConnector(_StubRemoteConnector):
        def probe(self, spec: ResourceSpec) -> CapacityQuote:
            return CapacityQuote(
                backend=self.backend_name,
                available=False,
                gpu_shape=spec.gpu or "T4",
                reason="transient capacity shortage",
            )

        def provision(
            self,
            spec: ResourceSpec,
            *,
            lease_id: str,
            hard_ttl_s: int = 43200,
            idle_reap_s: int = 900,
        ) -> WorkerHandle:
            raise CapacityUnavailableError("transient capacity shortage")

    wait_conn = _BlockedWaitConnector(remote_root=sandbox_tmp_dir / "rem_wait")

    with LabDaemon(
        paths,
        connectors={"colab": wait_conn},
        sandbox=BwrapSandbox(),
        n_bootstrap_resamples=20,
    ) as daemon:
        _, coord_client = _register_token(daemon, BrokerTokenContext(role="coordinator"))
        for bid in ("b1", "b2"):
            coord_client.call(
                "portfolio",
                {
                    "action": "create_branch",
                    "branch_id": bid,
                    "display_name": bid.upper(),
                    "architecture_family": "cnn",
                    "budget_cap": 5.0,
                    "eval_cap": 2,
                    "round_id": 1,
                },
            )
        b1_tok, b1_client = _register_token(
            daemon, BrokerTokenContext(role="branch", branch_id="b1")
        )
        b2_tok, b2_client = _register_token(
            daemon, BrokerTokenContext(role="branch", branch_id="b2")
        )

        # Both b1 and b2 submit waits using the SAME raw caller request_id="shared-req".
        wait_errors: dict[str, BrokerClientError] = {}
        err_lock = threading.Lock()

        def _wait_branch(bid: str, tok: str) -> None:
            cli = BrokerClient(daemon.broker_sock, tok, timeout_s=30.0)
            try:
                cli.call(
                    "exec",
                    {
                        "action": "run",
                        "backend": "colab",
                        "gpu": "T4",
                        "request_id": "shared-req",
                        "cmd": ["python3", "train.py"],
                    },
                )
            except BrokerClientError as exc:
                with err_lock:
                    wait_errors[bid] = exc

        t1 = threading.Thread(target=_wait_branch, args=("b1", b1_tok), daemon=True)
        t2 = threading.Thread(target=_wait_branch, args=("b2", b2_tok), daemon=True)
        t1.start()
        t2.start()

        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            with daemon._waits_lock:
                if len(daemon._active_waits) == 2:
                    break
            time.sleep(0.02)
        with daemon._waits_lock:
            assert len(daemon._active_waits) == 2

        # b1's status ONLY exposes b1's capacity_wait (active_waits list does NOT leak b2!).
        st_b1 = b1_client.call("status", {})
        assert st_b1["capacity_wait"] is not None
        assert st_b1["capacity_wait"]["request_id"] == "shared-req"
        assert st_b1["capacity_wait"]["active_waits"] == []

        # b1 cancelling "shared-req" cancels ONLY b1's wait; b2 stays waiting!
        c1 = b1_client.call("exec", {"action": "cancel_wait", "request_id": "shared-req"})
        assert c1["cancelled"] is True
        t1.join(timeout=5.0)
        assert not t1.is_alive()
        assert "b1" in wait_errors

        # b1 now trying to cancel "shared-req" again sees b2 owns it -> PermissionError!
        with pytest.raises(BrokerClientError) as exc_cross:
            b1_client.call("exec", {"action": "cancel_wait", "request_id": "shared-req"})
        assert exc_cross.value.error_type == "PermissionError"
        assert t2.is_alive()

        # b2 cancels its own wait cleanly.
        c2 = b2_client.call("exec", {"action": "cancel_wait", "request_id": "shared-req"})
        assert c2["cancelled"] is True
        t2.join(timeout=5.0)
        assert not t2.is_alive()
        assert "b2" in wait_errors

        # M3: Stalled UDS client on LabBrokerServer times out cleanly with -32700.
        timeout_sock = sandbox_tmp_dir / "timeout_broker.sock"
        timeout_srv = LabBrokerServer(
            timeout_sock,
            "tok-timeout",
            daemon,
            read_timeout_s=0.15,
        )
        with timeout_srv.in_thread():
            with _socket.socket(_socket.AF_UNIX, _socket.SOCK_STREAM) as raw_sock:
                raw_sock.settimeout(2.0)
                raw_sock.connect(str(timeout_sock))
                raw_sock.sendall(b'{"jsonrpc":"2.0"')
                resp_line = raw_sock.recv(4096).decode("utf-8")
            parsed_err = json.loads(resp_line)
            assert parsed_err["error"]["code"] == -32700
            assert "timed out" in parsed_err["error"]["message"].lower()

