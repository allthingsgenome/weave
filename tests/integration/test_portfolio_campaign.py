"""End-to-end integration tests for multi-round portfolio campaigns and mid-round resume."""

from __future__ import annotations

import asyncio
import json
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from weave.agents.base import (
    AgentCapabilities,
    AgentContext,
    EventCallback,
    SessionMode,
    SessionResult,
    emit_turn_event,
)
from weave.cli.client import BrokerClient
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
from weave.lab.db import GlobalLeaseDB, LabDB
from weave.lab.engine import CampaignEngine, LabDaemon
from weave.lab.ledger import LedgerStore, verify_lab_integrity
from weave.lab.workspace import WorkspaceManager
from weave.paths import LabPaths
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
    IsolationTier,
    ResourceSpec,
)

_PREDICT_SCRIPT = """from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    df = pd.read_parquet(args.input)
    cfg_path = args.checkpoint / "checkpoint.json"
    if cfg_path.is_file():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        slope = float(cfg.get("slope", 0.0))
        bias = float(cfg.get("bias", 0.0))
        a_weight = float(cfg.get("a_weight", 0.0))
    else:
        slope, bias, a_weight = 0.0, 0.0, 0.0

    preds = []
    for seq in df["sequence"].tolist():
        s = str(seq).upper()
        gc = (s.count("G") + s.count("C")) / max(1, len(s))
        a_frac = s.count("A") / max(1, len(s))
        preds.append(slope * gc + a_weight * a_frac + bias)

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


def _init_portfolio_campaign_lab(
    paths: LabPaths,
    *,
    policy_overrides: dict[str, Any] | None = None,
    seed: int = 31,
) -> tuple[CampaignPolicy, PreparedSplitFiles, Path]:
    paths.ensure_dirs(create_worktree=False)
    policy_kwargs: dict[str, Any] = {
        "lab_id": paths.lab_home.name,
        "task_name": "seq2function",
        "primary_metric": "fragment_all.pearson_r",
        "higher_is_better": True,
        "allowed_backends": ["local", "colab"],
        "allowed_gpus": ["T4", "L4"],
        "max_compute_budget": 40.0,
        "reserve_budget": 5.0,
        "max_val_evals": 10,
        "baseline_max_evals": 2,
        "feedback_mode": FeedbackMode.FULL,
        "eval_isolation_mode": EvalIsolationMode.STRICT_BLIND,
        "egress_profile": EgressProfile.OFFLINE,
        "rc_consistency_enabled": False,
        "exploration_mode": ExplorationMode.PORTFOLIO,
        "portfolio_branches": 3,
        "max_parallel_branches": 2,
        "portfolio_branch_specs": ["dilated_cnn: multi-scale dilated convolutions"],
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
        return ["".join(bases[rng.integers(0, 4, size=48)].tolist()) for _ in range(n)]

    def _gc(s: str) -> float:
        return (s.count("G") + s.count("C")) / max(1, len(s))

    raw_dir = paths.lab_home / "raw_inputs"
    raw_dir.mkdir(parents=True, exist_ok=True)
    tr_seqs = _seqs(32)
    va_seqs = _seqs(28)
    ood_seqs = _seqs(24)

    train_path = raw_dir / "train.parquet"
    val_path = raw_dir / "val.parquet"
    ood_path = raw_dir / "ood_test.parquet"

    pd.DataFrame(
        {
            "row_id": [f"tr_{i}" for i in range(len(tr_seqs))],
            "sequence": tr_seqs,
            "feat_id": [f"trf_{i // 2}" for i in range(len(tr_seqs))],
            "chrom": ["chr1"] * len(tr_seqs),
            "sense": ["+" if i % 2 == 0 else "-" for i in range(len(tr_seqs))],
            "target": [3.0 * _gc(s) - 1.0 for s in tr_seqs],
        }
    ).to_parquet(train_path, index=False)
    pd.DataFrame(
        {
            "row_id": [f"va_{i}" for i in range(len(va_seqs))],
            "sequence": va_seqs,
            "feat_id": [f"vaf_{i // 2}" for i in range(len(va_seqs))],
            "chrom": ["chr2"] * len(va_seqs),
            "sense": ["+" if i % 2 == 0 else "-" for i in range(len(va_seqs))],
            "target": [3.0 * _gc(s) - 1.0 + float(rng.normal(0.0, 0.02)) for s in va_seqs],
        }
    ).to_parquet(val_path, index=False)
    pd.DataFrame(
        {
            "row_id": [f"ood_{i}" for i in range(len(ood_seqs))],
            "sequence": ood_seqs,
            "feat_id": [f"oodf_{i // 2}" for i in range(len(ood_seqs))],
            "chrom": ["chr3"] * len(ood_seqs),
            "sense": ["+" if i % 2 == 0 else "-" for i in range(len(ood_seqs))],
            "target": [3.0 * _gc(s) - 1.0 + float(rng.normal(0.0, 0.02)) for s in ood_seqs],
        }
    ).to_parquet(ood_path, index=False)

    prepared = TASK.prepare_dataset(
        DatasetBundle(
            train_path=train_path,
            val_path=val_path,
            ood_paths={"heldout_test": ood_path},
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
            "predict.py": _PREDICT_SCRIPT,
            "train.py": "print('starter train')\n",
        }
    )
    return policy, prepared, ood_path


@dataclass
class _PortfolioMockConnector:
    remote_root: Path
    available_budget: float = 100.0
    burn_rate: float = 1.2
    _registry: ProcessRegistry = field(default_factory=ProcessRegistry)
    _lock: threading.Lock = field(default_factory=threading.Lock)
    _handles: dict[str, WorkerHandle] = field(default_factory=dict)
    _jobs: dict[str, dict[str, Any]] = field(default_factory=dict)
    provision_count: int = 0
    terminated_leases: list[str] = field(default_factory=list)
    submitted_jobs: list[JobSpec] = field(default_factory=list)

    @property
    def name(self) -> str:
        return "colab"

    @property
    def process_registry(self) -> ProcessRegistry:
        return self._registry

    def probe(self, spec: ResourceSpec) -> CapacityQuote:
        return CapacityQuote(
            backend="colab",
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
        with self._lock:
            self.provision_count += 1
            handle = WorkerHandle(
                lease_id=lease_id,
                backend="colab",
                worker_ref=f"colab-{lease_id}",
                gpu_shape=spec.gpu or "T4",
                work_dir="/content/weave",
                burn_rate_per_hr=self.burn_rate,
            )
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
                "logs": f"epoch=1 train_loss=0.12 val_metric=0.91 cwd={job.cwd}\n".encode(),
            }
        return JobRef(
            job_id=job.job_id,
            lease_id=handle.lease_id,
            backend="colab",
            worker_ref=handle.worker_ref,
            work_dir=job.cwd,
        )

    def poll(self, ref: JobRef) -> JobStatus:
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


@dataclass
class _StubAgent:
    name: str
    handler: Callable[[AgentContext, int, EventCallback | None], SessionResult]
    default_session_mode: SessionMode = "episodic"
    isolation_tier: IsolationTier = IsolationTier.TIER_B_EXTERNAL_OAUTH
    calls: int = 0
    interrupted: bool = False
    contexts: list[AgentContext] = field(default_factory=list)

    @property
    def capabilities(self) -> AgentCapabilities:
        return AgentCapabilities(
            editable_transcript=False,
            default_session_mode=self.default_session_mode,
            isolation_tier=self.isolation_tier,
        )

    def run_session(
        self,
        ctx: AgentContext,
        on_event: EventCallback | None = None,
    ) -> SessionResult:
        self.interrupted = False
        self.calls += 1
        self.contexts.append(ctx)
        return self.handler(ctx, self.calls, on_event)

    def interrupt(self) -> None:
        self.interrupted = True


async def _collect_control_events(
    sock_path: Path,
    collected: list[dict[str, Any]],
    ready_evt: threading.Event,
    stop_evt: threading.Event,
) -> None:
    from weave.lab.broker import read_control_token

    reader, writer = await asyncio.open_unix_connection(str(sock_path))
    try:
        payload: dict[str, Any] = {"action": "subscribe"}
        tok = read_control_token(sock_path)
        if tok:
            payload["token"] = tok
        writer.write((json.dumps(payload) + "\n").encode("utf-8"))
        await writer.drain()
        ack_line = await reader.readline()
        assert json.loads(ack_line.decode("utf-8"))["ok"] is True
        ready_evt.set()
        while not stop_evt.is_set():
            try:
                raw = await asyncio.wait_for(reader.readline(), timeout=0.05)
            except TimeoutError:
                continue
            if not raw:
                break
            collected.append(json.loads(raw.decode("utf-8")))
    finally:
        writer.close()
        await writer.wait_closed()


def _start_control_subscriber(
    sock_path: Path,
) -> tuple[list[dict[str, Any]], Callable[[], None]]:
    collected: list[dict[str, Any]] = []
    ready_evt = threading.Event()
    stop_evt = threading.Event()

    def _runner() -> None:
        asyncio.run(_collect_control_events(sock_path, collected, ready_evt, stop_evt))

    thread = threading.Thread(target=_runner, daemon=True)
    thread.start()
    assert ready_evt.wait(timeout=5.0)

    def _stop() -> None:
        stop_evt.set()
        thread.join(timeout=5.0)

    return collected, _stop


def test_portfolio_multi_round_successive_halving_e2e(sandbox_tmp_dir: Path) -> None:
    paths = LabPaths.for_lab("portfolio-e2e", weave_home=sandbox_tmp_dir / ".weave")
    _, _, _ = _init_portfolio_campaign_lab(paths)
    mock_conn = _PortfolioMockConnector(remote_root=sandbox_tmp_dir / "remote_e2e")

    # Concurrency tracking across Round 1 (3 branches with max_parallel_branches=2)
    conc_lock = threading.Lock()
    active_branches: set[str] = set()
    max_observed_concurrent = 0
    r1_overlap_barrier = threading.Barrier(2, timeout=10.0)
    r1_entered = 0
    executed_runs: list[tuple[int, str]] = []
    shared_findings_seen_in_r2: dict[str, str] = {}
    hybrid_saw_parent_marker = False
    branch_prompts: dict[tuple[int, str], str] = {}

    def _coord_handler(
        ctx: AgentContext, call_num: int, on_event: EventCallback | None
    ) -> SessionResult:
        assert ctx.broker_sock is not None and ctx.broker_token is not None
        assert ctx.system_prompt_override is not None and ctx.system_prompt_override.strip()
        assert ctx.extra_system_context is None
        assert ctx.lab_home == paths.lab_home
        assert ctx.branch_id is None
        assert ctx.shared_memory_dir == paths.shared_memory_dir
        prompt = ctx.system_prompt_override
        assert "Weave portfolio coordinator for lab" in prompt
        assert "Weave research environment for lab" not in prompt
        client = BrokerClient(ctx.broker_sock, ctx.broker_token, timeout_s=30.0)
        emit_turn_event(
            on_event,
            event_type="assistant",
            ctx=ctx,
            isolation_tier=IsolationTier.TIER_B_EXTERNAL_OAUTH,
            turn_index=0,
            message=f"Coordinator pass {call_num}",
        )

        if call_num == 1:
            # Round 0: Local CPU EDA + create 3 orthogonal branches
            assert ctx.branch_memory_dirs == {}
            assert "round 0" in prompt.lower()
            assert "weave exec --backend local" in prompt
            eda_res = client.call(
                "exec",
                {
                    "action": "run",
                    "backend": "local",
                    "cmd": [
                        "bash",
                        "-lc",
                        (
                            "mkdir -p /workspace/memory && "
                            "echo '# Round 0 EDA: GC correlates strongly' "
                            "> /workspace/memory/eda.md && "
                            "echo 'EDA_SIGNAL = \"GC\"' > /workspace/eda_constants.py"
                        ),
                    ],
                },
            )
            assert eda_res["returncode"] == 0
            client.call(
                "decide",
                {"action": "pivot", "rationale": "Commit Round 0 EDA constants"},
            )

            for bid, name, family, hyp in (
                ("b1_dilated", "Dilated CNN", "dilated_cnn", "Multi-scale dilated convs"),
                ("b2_unet", "Residual U-Net", "unet", "Encoder-decoder multi-scale U-Net"),
                ("b3_ssm", "Bidirectional SSM", "ssm", "State-space sequence backbone"),
            ):
                created = client.call(
                    "portfolio",
                    {
                        "action": "create_branch",
                        "branch_id": bid,
                        "display_name": name,
                        "architecture_family": family,
                        "hypothesis": hyp,
                        "budget_cap": 10.0,
                        "eval_cap": 1,
                        "directives": f"Round 1 exploration for {family}",
                    },
                )
                assert created["ok"] is True

        elif call_num == 2:
            # Round 1 Barrier: inspect status, prune b3_ssm, write findings, allocate R2 + fork
            assert set(ctx.branch_memory_dirs) == {"b1_dilated", "b2_unet", "b3_ssm"}
            for bid_key, mem_path in ctx.branch_memory_dirs.items():
                assert mem_path.is_dir()
                assert mem_path.resolve().is_relative_to(paths.scratch_dir.resolve())
                assert not mem_path.resolve().is_relative_to(
                    paths.branch_worktree_dir(bid_key).resolve()
                )
                assert (mem_path / "eda.md").is_file()
            assert "round 1 review barrier" in prompt.lower()
            status = client.call("portfolio", {"action": "status"})
            assert status["ok"] is True
            assert status["current_round"] == 1
            by_id = {b["branch_id"]: b for b in status["branches"]}
            assert set(by_id) == {"b1_dilated", "b2_unet", "b3_ssm"}
            assert by_id["b1_dilated"]["best_score"] > by_id["b2_unet"]["best_score"]
            assert by_id["b2_unet"]["best_score"] > by_id["b3_ssm"]["best_score"]

            # Prune the weakest branch
            pruned = client.call(
                "portfolio",
                {
                    "action": "prune_branch",
                    "branch_id": "b3_ssm",
                    "rationale": "Negative validation correlation in Round 1",
                },
            )
            assert pruned["ok"] is True
            assert pruned["branch"]["state"] == BranchState.PRUNED.value

            # Write architecture-agnostic shared findings
            wf = client.call(
                "portfolio",
                {
                    "action": "write_shared_findings",
                    "content": "# Shared Findings (Round 1)\nUse pure GC slope=3.0, bias=-1.0.\n",
                },
            )
            assert wf["ok"] is True

            # Allocate Round 2 for surviving leader b1_dilated
            alloc_r2 = client.call(
                "portfolio",
                {
                    "action": "allocate_round",
                    "round_id": 2,
                    "branch_id": "b1_dilated",
                    "budget_cap": 8.0,
                    "eval_cap": 1,
                    "directives": "Tune dilated CNN with shared findings",
                },
            )
            assert alloc_r2["ok"] is True

            # Fork a hybrid branch from b1_dilated for Round 2!
            forked = client.call(
                "portfolio",
                {
                    "action": "create_branch",
                    "branch_id": "b4_hybrid",
                    "display_name": "Dilated-UNet Hybrid",
                    "architecture_family": "hybrid",
                    "hypothesis": "Combine dilated stems from b1 with multi-scale skips",
                    "parent_branch_id": "b1_dilated",
                    "budget_cap": 8.0,
                    "eval_cap": 1,
                    "directives": "Build on b1_dilated commit and shared findings",
                },
            )
            assert forked["ok"] is True
            assert forked["allocation"]["round_id"] == 2
            assert forked["branch"]["parent_branch_id"] == "b1_dilated"

        else:
            # Round 2 Barrier: stop campaign
            assert "round 2 review barrier" in prompt.lower()
            status2 = client.call("portfolio", {"action": "status"})
            assert status2["current_round"] == 2
            client.call(
                "decide",
                {"action": "stop", "rationale": "Portfolio converged after Round 2"},
            )

        return SessionResult(
            adapter_name="mock_coordinator",
            isolation_tier=IsolationTier.TIER_B_EXTERNAL_OAUTH,
            session_mode=ctx.session_mode,
            status="completed",
            turns=1,
            final_text=f"coord_{call_num}",
        )

    def _make_branch_adapter(branch_id: str) -> _StubAgent:
        def _branch_handler(
            ctx: AgentContext, _call_num: int, on_event: EventCallback | None
        ) -> SessionResult:
            nonlocal max_observed_concurrent, r1_entered, hybrid_saw_parent_marker
            assert ctx.broker_sock is not None and ctx.broker_token is not None
            assert ctx.system_prompt_override is not None and ctx.system_prompt_override.strip()
            assert ctx.extra_system_context is None
            assert ctx.lab_home == paths.lab_home
            assert ctx.branch_id == branch_id
            assert ctx.shared_memory_dir == paths.shared_memory_dir
            assert ctx.branch_memory_dirs == {}
            assert ctx.system_prompt_override.count("Weave research environment for lab") == 1
            assert "Portfolio branch scope:" in ctx.system_prompt_override
            client = BrokerClient(ctx.broker_sock, ctx.broker_token, timeout_s=30.0)
            round_id = int(ctx.lab_env["WEAVE_ROUND_ID"])
            branch_prompts[(round_id, branch_id)] = ctx.system_prompt_override

            with conc_lock:
                active_branches.add(branch_id)
                max_observed_concurrent = max(max_observed_concurrent, len(active_branches))
                executed_runs.append((round_id, branch_id))
                should_sync_barrier = False
                if round_id == 1 and r1_entered < 2:
                    r1_entered += 1
                    should_sync_barrier = True

            try:
                if should_sync_barrier:
                    # Force the first two Round 1 branches to genuinely overlap in time!
                    r1_overlap_barrier.wait()
                    time.sleep(0.05)

                emit_turn_event(
                    on_event,
                    event_type="assistant",
                    ctx=ctx,
                    isolation_tier=IsolationTier.TIER_B_EXTERNAL_OAUTH,
                    turn_index=0,
                    message=f"Branch {branch_id} round {round_id}",
                    data={
                        "tokens_in": 100,
                        "tokens_out": 25,
                        "api_cost_usd": 0.01,
                    },
                )
                assert ctx.meter_provider is not None
                snap = ctx.meter_provider()
                assert snap.max_val_evals == 1
                assert snap.tokens_in >= 100

                # Verify Round 0 EDA artifacts exist in every branch worktree
                assert (ctx.worktree_dir / "eda_constants.py").is_file()
                assert (ctx.worktree_dir / "memory" / "eda.md").is_file()

                # Verify branch status endpoint exposes branch-scoped caps
                st = client.call("status", {})
                assert st["branch"]["branch_id"] == branch_id
                assert st["branch"]["round_id"] == round_id

                # Run a remote GPU training job via mock colab (branch-scoped lease!)
                gpu_res = client.call(
                    "exec",
                    {
                        "action": "run",
                        "backend": "colab",
                        "gpu": "T4",
                        "cmd": ["python3", "train.py"],
                    },
                )
                assert gpu_res["returncode"] == 0

                if round_id == 2:
                    # Verify shared_memory/findings.md is readable in Round 2
                    cat_res = client.call(
                        "exec",
                        {
                            "action": "run",
                            "backend": "local",
                            "cmd": ["cat", "/lab/shared_memory/findings.md"],
                        },
                    )
                    assert cat_res["returncode"] == 0
                    shared_findings_seen_in_r2[branch_id] = cat_res["output"]
                    if branch_id == "b4_hybrid":
                        hybrid_saw_parent_marker = (
                            ctx.worktree_dir / "b1_r1_marker.txt"
                        ).is_file()

                # Write distinct branch checkpoint & source marker
                ckpt_dir = ctx.worktree_dir / "ckpt"
                ckpt_dir.mkdir(parents=True, exist_ok=True)
                cfg_map: dict[tuple[int, str], dict[str, float]] = {
                    (1, "b1_dilated"): {"slope": 2.6, "bias": -0.8, "a_weight": 0.25},
                    (1, "b2_unet"): {"slope": 1.6, "bias": -0.4, "a_weight": 0.6},
                    (1, "b3_ssm"): {"slope": -2.0, "bias": 0.5, "a_weight": 0.1},
                    (2, "b1_dilated"): {"slope": 2.9, "bias": -0.95, "a_weight": 0.05},
                    (2, "b4_hybrid"): {"slope": 3.0, "bias": -1.0, "a_weight": 0.0},
                }
                (ckpt_dir / "checkpoint.json").write_text(
                    json.dumps(cfg_map[(round_id, branch_id)]),
                    encoding="utf-8",
                )
                if round_id == 1 and branch_id == "b1_dilated":
                    (ctx.worktree_dir / "b1_r1_marker.txt").write_text(
                        "from_b1_round_1\n", encoding="utf-8"
                    )

                # Submit sealed eval & keep decision
                ev = client.call("eval", {"backend": "local", "checkpoint": "ckpt"})
                assert ev["branch_id"] == branch_id
                assert ev["round_id"] == round_id
                eid = int(ev["eval_id"])
                dec = client.call(
                    "decide",
                    {
                        "action": "keep",
                        "eval_id": eid,
                        "rationale": f"{branch_id} round {round_id} keep",
                    },
                )
                assert dec["branch_id"] == branch_id
                assert dec["round_id"] == round_id

                # Have b2_unet call `decide stop` early to prove it does NOT abort siblings!
                if round_id == 1 and branch_id == "b2_unet":
                    client.call(
                        "decide",
                        {"action": "stop", "rationale": "b2 done for round 1"},
                    )

                return SessionResult(
                    adapter_name=f"mock_{branch_id}",
                    isolation_tier=IsolationTier.TIER_B_EXTERNAL_OAUTH,
                    session_mode=ctx.session_mode,
                    status="completed",
                    turns=1,
                    final_text=f"{branch_id}_r{round_id}_done",
                )
            finally:
                with conc_lock:
                    active_branches.discard(branch_id)

        return _StubAgent(name=f"mock_{branch_id}", handler=_branch_handler)

    coord_adapter = _StubAgent(name="mock_coordinator", handler=_coord_handler)

    with LabDaemon(
        paths,
        connectors={"colab": mock_conn},
        sandbox=BwrapSandbox(),
        n_bootstrap_resamples=20,
    ) as daemon:
        events, stop_sub = _start_control_subscriber(daemon.control_sock)
        try:
            engine = CampaignEngine(daemon)
            summary = engine.run_research(
                "mock",
                coordinator_adapter=coord_adapter,
                branch_adapter_factory=_make_branch_adapter,
                max_parallel_branches=2,
            )

            # Verify post-campaign OOD sealed test replay of winning branch's archived eval!
            assert summary.best_eval_id is not None
            ood_results = engine.run_sealed_test(summary.best_eval_id)
            assert ood_results["eval_id"] == summary.best_eval_id
            assert "heldout_test" in ood_results["suites"]
            assert ood_results["suites"]["heldout_test"]["primary_score"] > 0.90
        finally:
            time.sleep(0.1)
            stop_sub()

    # 1. Summary & concurrency assertions
    assert summary.stop_reason == "agent_stop"
    assert summary.val_evals_used == 5
    assert max_observed_concurrent == 2

    # 2. Round 2 ran ONLY surviving allocated branches (b1_dilated + forked b4_hybrid)
    r1_branches = {bid for rid, bid in executed_runs if rid == 1}
    r2_branches = {bid for rid, bid in executed_runs if rid == 2}
    assert r1_branches == {"b1_dilated", "b2_unet", "b3_ssm"}
    assert r2_branches == {"b1_dilated", "b4_hybrid"}

    # 3. Shared findings & fork inheritance verified
    assert "Use pure GC slope=3.0, bias=-1.0." in shared_findings_seen_in_r2["b1_dilated"]
    assert "Use pure GC slope=3.0, bias=-1.0." in shared_findings_seen_in_r2["b4_hybrid"]
    assert "findings.md" in branch_prompts[(2, "b1_dilated")]
    assert "findings.md" in branch_prompts[(2, "b4_hybrid")]
    assert hybrid_saw_parent_marker is True

    # 4. Persistence assertions in LabDB
    db = LabDB(paths.db_path)
    try:
        branches = {b.branch_id: b for b in db.list_branches()}
        assert set(branches) == {"b1_dilated", "b2_unet", "b3_ssm", "b4_hybrid"}
        assert branches["b3_ssm"].state == BranchState.PRUNED
        assert branches["b3_ssm"].pruned_round == 1
        assert branches["b4_hybrid"].parent_branch_id == "b1_dilated"
        assert branches["b4_hybrid"].best_eval_id == summary.best_eval_id

        r1_allocs = {a.branch_id: a for a in db.list_round_allocations(round_id=1)}
        r2_allocs = {a.branch_id: a for a in db.list_round_allocations(round_id=2)}
        assert all(a.status == "completed" and a.evals_used == 1 for a in r1_allocs.values())
        assert set(r2_allocs) == {"b1_dilated", "b4_hybrid"}
        assert all(a.status == "completed" and a.evals_used == 1 for a in r2_allocs.values())

        all_evals = db.list_evals(phase="research")
        assert len(all_evals) == 5
        assert all(ev.branch_id is not None and ev.round_id in (1, 2) for ev in all_evals)
    finally:
        db.close()

    # 5. Hash-chained ledger integrity + portfolio lifecycle events
    pol, integrity = verify_lab_integrity(paths)
    assert pol is not None
    assert integrity["policy_ok"] is True
    assert integrity["ledger_ok"] is True
    ledger_events = {
        json.loads(line)["payload"].get("event")
        for line in paths.ledger_path.read_text(encoding="utf-8").splitlines()
        if line.strip() and json.loads(line)["kind"] == "event"
    }
    assert {
        "portfolio_branch_created",
        "portfolio_round_started",
        "portfolio_round_completed",
        "portfolio_branch_pruned",
        "portfolio_shared_findings_updated",
        "portfolio_round_allocated",
    }.issubset(ledger_events)

    # 6. SSE events published on control.sock
    sse_types = {ev.get("event_type") for ev in events}
    assert {
        "portfolio_branch_created",
        "portfolio_round_started",
        "portfolio_round_completed",
        "portfolio_branch_pruned",
        "portfolio_shared_findings_updated",
    }.issubset(sse_types)

    # 7. Zero live leases remaining
    gdb = GlobalLeaseDB(paths.global_leases_db)
    try:
        assert gdb.list_live_leases(lab_id=paths.lab_home.name) == []
    finally:
        gdb.close()


def test_portfolio_mid_round_interruption_and_resume_recovery(
    sandbox_tmp_dir: Path,
) -> None:
    paths = LabPaths.for_lab("portfolio-resume", weave_home=sandbox_tmp_dir / ".weave")
    _init_portfolio_campaign_lab(
        paths,
        policy_overrides={
            "allowed_backends": ["local"],
            "allowed_gpus": [],
            "max_compute_budget": 0.0,
            "portfolio_branches": 2,
            "max_parallel_branches": 1,
            "shared_eda_enabled": False,
        },
    )

    branch_calls: dict[str, int] = {"b1_alpha": 0, "b2_beta": 0}
    coord_rounds_seen: list[int] = []
    interrupt_b2_first_time = True
    active_daemon_ref: list[LabDaemon] = []

    def _coord_handler(
        ctx: AgentContext, _call_num: int, _on_event: EventCallback | None
    ) -> SessionResult:
        assert ctx.broker_sock is not None and ctx.broker_token is not None
        client = BrokerClient(ctx.broker_sock, ctx.broker_token, timeout_s=30.0)
        rid = int(ctx.lab_env["WEAVE_ROUND_ID"])
        coord_rounds_seen.append(rid)

        if rid == 0:
            assert ctx.system_prompt_override is not None
            assert "planning-only" in ctx.system_prompt_override.lower()
            assert "weave exec --backend local" not in ctx.system_prompt_override
            for bid, fam in (("b1_alpha", "cnn"), ("b2_beta", "unet")):
                client.call(
                    "portfolio",
                    {
                        "action": "create_branch",
                        "branch_id": bid,
                        "display_name": bid,
                        "architecture_family": fam,
                        "budget_cap": 0.0,
                        "eval_cap": 1,
                    },
                )
        else:
            st = client.call("portfolio", {"action": "status"})
            by_id = {b["branch_id"]: b for b in st["branches"]}
            assert by_id["b1_alpha"]["evals_used"] == 1
            assert by_id["b2_beta"]["evals_used"] == 1
            client.call(
                "decide",
                {"action": "stop", "rationale": "Resumed round 1 complete"},
            )

        return SessionResult(
            adapter_name="mock_coord",
            isolation_tier=IsolationTier.TIER_B_EXTERNAL_OAUTH,
            session_mode=ctx.session_mode,
            status="completed",
            turns=1,
        )

    def _make_branch_adapter(branch_id: str) -> _StubAgent:
        def _handler(
            ctx: AgentContext, _call_num: int, _on_event: EventCallback | None
        ) -> SessionResult:
            nonlocal interrupt_b2_first_time
            branch_calls[branch_id] += 1
            assert ctx.broker_sock is not None and ctx.broker_token is not None
            client = BrokerClient(ctx.broker_sock, ctx.broker_token, timeout_s=30.0)

            if branch_id == "b2_beta" and interrupt_b2_first_time:
                interrupt_b2_first_time = False
                # Simulate operator SIGINT / control stop mid-round!
                active_daemon_ref[0].request_stop(reason="simulated_sigint")
                return SessionResult(
                    adapter_name="mock_b2_beta",
                    isolation_tier=IsolationTier.TIER_B_EXTERNAL_OAUTH,
                    session_mode=ctx.session_mode,
                    status="interrupted",
                    returncode=130,
                    turns=1,
                )

            ckpt_dir = ctx.worktree_dir / "ckpt"
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            slope = 3.0 if branch_id == "b1_alpha" else 2.2
            (ckpt_dir / "checkpoint.json").write_text(
                json.dumps({"slope": slope, "bias": -1.0, "a_weight": 0.0}),
                encoding="utf-8",
            )
            ev = client.call("eval", {"backend": "local", "checkpoint": "ckpt"})
            client.call(
                "decide",
                {
                    "action": "keep",
                    "eval_id": int(ev["eval_id"]),
                    "rationale": f"{branch_id} done",
                },
            )
            return SessionResult(
                adapter_name=f"mock_{branch_id}",
                isolation_tier=IsolationTier.TIER_B_EXTERNAL_OAUTH,
                session_mode=ctx.session_mode,
                status="completed",
                turns=1,
            )

        return _StubAgent(name=f"mock_{branch_id}", handler=_handler)

    # --- Run 1: interrupted mid-Round 1 after b1_alpha completes ---
    daemon1 = LabDaemon(paths, sandbox=BwrapSandbox(), n_bootstrap_resamples=20)
    active_daemon_ref = [daemon1]
    engine1 = CampaignEngine(daemon1)
    summary1 = engine1.run_research(
        "mock",
        coordinator_adapter=_StubAgent(name="mock_coord", handler=_coord_handler),
        branch_adapter_factory=_make_branch_adapter,
    )
    assert summary1.stop_reason == "interrupted"
    assert coord_rounds_seen == [0]
    assert branch_calls == {"b1_alpha": 1, "b2_beta": 1}

    db = LabDB(paths.db_path)
    try:
        r1_mid = {a.branch_id: a for a in db.list_round_allocations(round_id=1)}
        assert r1_mid["b1_alpha"].status == "completed"
        assert r1_mid["b1_alpha"].evals_used == 1
        assert r1_mid["b2_beta"].status == "running"
        assert r1_mid["b2_beta"].evals_used == 0
        mid_branches = {b.branch_id: b for b in db.list_branches()}
        assert mid_branches["b1_alpha"].state == BranchState.ROUND_COMPLETE
        assert mid_branches["b2_beta"].state == BranchState.PENDING
    finally:
        db.close()

    mid_ledger_events = [
        json.loads(line)["payload"].get("event")
        for line in paths.ledger_path.read_text(encoding="utf-8").splitlines()
        if line.strip() and json.loads(line)["kind"] == "event"
    ]
    assert "portfolio_campaign_completed" not in mid_ledger_events

    # --- Run 2: Resume picks up ONLY b2_beta (b1_alpha NOT re-run!), then runs Barrier ---
    daemon2 = LabDaemon(paths, sandbox=BwrapSandbox(), n_bootstrap_resamples=20)
    active_daemon_ref = [daemon2]
    engine2 = CampaignEngine(daemon2)
    summary2 = engine2.run_research(
        "mock",
        coordinator_adapter=_StubAgent(name="mock_coord", handler=_coord_handler),
        branch_adapter_factory=_make_branch_adapter,
    )
    assert summary2.stop_reason == "agent_stop"
    # Round 0 was NOT re-run; only Round 1 barrier ran after resume!
    assert coord_rounds_seen == [0, 1]
    # b1_alpha was NOT re-run; b2_beta resumed and completed!
    assert branch_calls == {"b1_alpha": 1, "b2_beta": 2}
    assert summary2.val_evals_used == 2

    db2 = LabDB(paths.db_path)
    try:
        r1_done = {a.branch_id: a for a in db2.list_round_allocations(round_id=1)}
        assert r1_done["b1_alpha"].status == "completed"
        assert r1_done["b2_beta"].status == "completed"
        done_branches = {b.branch_id: b for b in db2.list_branches()}
        assert done_branches["b1_alpha"].state == BranchState.COMPLETED
        assert done_branches["b2_beta"].state == BranchState.COMPLETED
        assert summary2.best_eval_id is not None
        best_ev2 = db2.get_eval(summary2.best_eval_id)
        assert best_ev2 is not None and best_ev2.branch_id in {"b1_alpha", "b2_beta"}
        winner_bid2 = best_ev2.branch_id
        assert summary2.head_commit == done_branches[winner_bid2].head_commit
    finally:
        db2.close()

    final_ledger_events = [
        json.loads(line)["payload"]
        for line in paths.ledger_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
        and json.loads(line)["kind"] == "event"
        and json.loads(line)["payload"].get("event") == "portfolio_campaign_completed"
    ]
    assert len(final_ledger_events) == 1
    assert final_ledger_events[0]["stop_reason"] == "agent_stop"
    assert final_ledger_events[0]["best_eval_id"] == summary2.best_eval_id
    assert final_ledger_events[0]["winner_branch_id"] == winner_bid2
    assert final_ledger_events[0]["winner_commit"] == summary2.head_commit

    _, integrity = verify_lab_integrity(paths)
    assert integrity["policy_ok"] is True
    assert integrity["ledger_ok"] is True


def test_portfolio_coordinator_no_branches_and_validation_edges(
    sandbox_tmp_dir: Path,
) -> None:
    """Coordinator exiting Round 0 without creating branches stops cleanly; caps validated."""
    paths = LabPaths.for_lab("portfolio-edge", weave_home=sandbox_tmp_dir / ".weave")
    _init_portfolio_campaign_lab(
        paths,
        policy_overrides={
            "allowed_backends": ["local", "colab"],
            "allowed_gpus": ["T4"],
            "max_compute_budget": 10.0,
            "max_val_evals": 3,
            "portfolio_branches": 2,
            "max_parallel_branches": 2,
        },
    )
    mock_conn = _PortfolioMockConnector(remote_root=sandbox_tmp_dir / "remote_edge")
    validation_errors: list[tuple[str, str | None]] = []

    def _edge_coord_handler(
        ctx: AgentContext, _call_num: int, _on_event: EventCallback | None
    ) -> SessionResult:
        from weave.cli.client import BrokerClientError

        assert ctx.broker_sock is not None and ctx.broker_token is not None
        client = BrokerClient(ctx.broker_sock, ctx.broker_token, timeout_s=30.0)

        # 1. eval_cap > remaining global max_val_evals (3) rejected
        try:
            client.call(
                "portfolio",
                {
                    "action": "create_branch",
                    "branch_id": "too_many_evals",
                    "display_name": "Too Many Evals",
                    "architecture_family": "cnn",
                    "budget_cap": 1.0,
                    "eval_cap": 4,
                },
            )
        except BrokerClientError as exc:
            validation_errors.append(("eval_cap", exc.error_type))

        # 2. budget_cap > remaining global max_compute_budget (10.0) rejected
        try:
            client.call(
                "portfolio",
                {
                    "action": "create_branch",
                    "branch_id": "too_much_budget",
                    "display_name": "Too Much Budget",
                    "architecture_family": "cnn",
                    "budget_cap": 12.0,
                    "eval_cap": 1,
                },
            )
        except BrokerClientError as exc:
            validation_errors.append(("budget_cap", exc.error_type))

        # Return without creating any branch
        return SessionResult(
            adapter_name="mock_coord_noop",
            isolation_tier=IsolationTier.TIER_B_EXTERNAL_OAUTH,
            session_mode=ctx.session_mode,
            status="completed",
            turns=1,
        )

    daemon = LabDaemon(
        paths,
        connectors={"colab": mock_conn},
        sandbox=BwrapSandbox(),
        n_bootstrap_resamples=20,
    )
    engine = CampaignEngine(daemon)
    summary = engine.run_research(
        "mock",
        coordinator_adapter=_StubAgent(name="mock_coord_noop", handler=_edge_coord_handler),
    )
    assert summary.stop_reason == "coordinator_no_branches"
    assert validation_errors == [
        ("eval_cap", "PortfolioError"),
        ("budget_cap", "PortfolioError"),
    ]


def test_portfolio_cumulative_round_cap_validation_and_shared_adapter_guard(
    sandbox_tmp_dir: Path,
) -> None:
    """Cumulative round caps reject over-allocation; shared adapter rejected when parallel > 1."""
    from weave.cli.client import BrokerClientError

    paths = LabPaths.for_lab("portfolio-cum-caps", weave_home=sandbox_tmp_dir / ".weave")
    _init_portfolio_campaign_lab(
        paths,
        policy_overrides={
            "allowed_backends": ["local", "colab"],
            "allowed_gpus": ["T4"],
            "max_compute_budget": 10.0,
            "max_val_evals": 3,
            "portfolio_branches": 3,
            "max_parallel_branches": 2,
            "shared_eda_enabled": False,
        },
    )
    mock_conn = _PortfolioMockConnector(remote_root=sandbox_tmp_dir / "remote_cum_caps")

    # 1. Passing a single shared adapter with max_parallel_branches > 1 without
    #    branch_adapter_factory MUST fail closed with ValueError.
    shared_adapter = _StubAgent(
        name="shared_mock",
        handler=lambda ctx, _n, _cb: SessionResult(
            adapter_name="shared_mock",
            isolation_tier=IsolationTier.TIER_B_EXTERNAL_OAUTH,
            session_mode=ctx.session_mode,
            status="completed",
            turns=0,
        ),
    )
    with LabDaemon(
        paths,
        connectors={"colab": mock_conn},
        sandbox=BwrapSandbox(),
        n_bootstrap_resamples=20,
    ) as daemon:
        engine = CampaignEngine(daemon)
        with pytest.raises(ValueError, match="branch_adapter_factory"):
            engine.run_research(
                "mock",
                adapter=shared_adapter,
                max_parallel_branches=2,
            )

        # 2. Cumulative round cap validation on create_branch and allocate_round
        import secrets

        from weave.lab.broker import BrokerTokenContext

        assert daemon._broker_server is not None
        coord_tok = secrets.token_urlsafe(32)
        daemon._broker_server.register_token(coord_tok, BrokerTokenContext(role="coordinator"))
        coord_client = BrokerClient(daemon.broker_sock, coord_tok, timeout_s=30.0)

        # Round 1: b1 takes 6.0 CCU and 2 evals out of global (10.0 CCU, 3 evals)
        c1 = coord_client.call(
            "portfolio",
            {
                "action": "create_branch",
                "branch_id": "b1",
                "display_name": "B1",
                "architecture_family": "cnn",
                "budget_cap": 6.0,
                "eval_cap": 2,
                "round_id": 1,
            },
        )
        assert c1["ok"] is True

        # Round 1: b2 requesting 5.0 CCU (6.0 + 5.0 = 11.0 > 10.0) MUST be rejected!
        with pytest.raises(BrokerClientError) as exc_cum_bud:
            coord_client.call(
                "portfolio",
                {
                    "action": "create_branch",
                    "branch_id": "b2",
                    "display_name": "B2",
                    "architecture_family": "unet",
                    "budget_cap": 5.0,
                    "eval_cap": 1,
                    "round_id": 1,
                },
            )
        assert exc_cum_bud.value.error_type == "PortfolioError"
        assert "cumulative" in str(exc_cum_bud.value).lower()

        # Round 1: b2 requesting 2 evals (2 + 2 = 4 > 3) MUST be rejected!
        with pytest.raises(BrokerClientError) as exc_cum_eval:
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
        assert exc_cum_eval.value.error_type == "PortfolioError"
        assert "cumulative" in str(exc_cum_eval.value).lower()

        # Round 1: b2 requesting exact remaining (4.0 CCU, 1 eval) SUCCEEDS!
        c2 = coord_client.call(
            "portfolio",
            {
                "action": "create_branch",
                "branch_id": "b2",
                "display_name": "B2",
                "architecture_family": "unet",
                "budget_cap": 4.0,
                "eval_cap": 1,
                "round_id": 1,
            },
        )
        assert c2["ok"] is True

        # Round 2 allocate_round: b1 takes 7.0 CCU + 2 evals
        a1 = coord_client.call(
            "portfolio",
            {
                "action": "allocate_round",
                "round_id": 2,
                "branch_id": "b1",
                "budget_cap": 7.0,
                "eval_cap": 2,
            },
        )
        assert a1["ok"] is True

        # Round 2 allocate_round: b2 requesting 4.0 CCU (7.0 + 4.0 = 11.0 > 10.0) REJECTED!
        with pytest.raises(BrokerClientError) as exc_alloc_bud:
            coord_client.call(
                "portfolio",
                {
                    "action": "allocate_round",
                    "round_id": 2,
                    "branch_id": "b2",
                    "budget_cap": 4.0,
                    "eval_cap": 1,
                },
            )
        assert exc_alloc_bud.value.error_type == "PortfolioError"

        # Round 2 allocate_round: updating b1's OWN allocation excludes b1's prior 7.0 -> 8.0 OK!
        a1_upd = coord_client.call(
            "portfolio",
            {
                "action": "allocate_round",
                "round_id": 2,
                "branch_id": "b1",
                "budget_cap": 8.0,
                "eval_cap": 2,
            },
        )
        assert a1_upd["ok"] is True
        assert a1_upd["allocation"]["budget_cap"] == pytest.approx(8.0)


def test_portfolio_max_val_evals_wrapup_completes_survivors_and_reports_winner_commit(
    sandbox_tmp_dir: Path,
) -> None:
    """Exact max_val_evals ceiling transitions survivors to COMPLETED, emits event, sets HEAD."""
    from weave.cli.reporting import build_lab_status_payload

    paths = LabPaths.for_lab("portfolio-max-evals", weave_home=sandbox_tmp_dir / ".weave")
    _init_portfolio_campaign_lab(
        paths,
        policy_overrides={
            "allowed_backends": ["local"],
            "allowed_gpus": [],
            "max_compute_budget": 0.0,
            "max_val_evals": 5,
            "portfolio_branches": 3,
            "max_parallel_branches": 2,
            "shared_eda_enabled": False,
        },
    )
    base_head = WorkspaceManager(paths, lab_id=paths.lab_home.name).head_commit()

    def _coord_handler(
        ctx: AgentContext, call_num: int, _on_event: EventCallback | None
    ) -> SessionResult:
        assert ctx.broker_sock is not None and ctx.broker_token is not None
        client = BrokerClient(ctx.broker_sock, ctx.broker_token, timeout_s=30.0)
        if call_num == 1:
            for bid, name, fam in (
                ("b1_dilated", "Dilated CNN", "dilated_cnn"),
                ("b2_unet", "Residual U-Net", "unet"),
                ("b3_ssm", "Bidirectional SSM", "ssm"),
            ):
                created = client.call(
                    "portfolio",
                    {
                        "action": "create_branch",
                        "branch_id": bid,
                        "display_name": name,
                        "architecture_family": fam,
                        "budget_cap": 0.0,
                        "eval_cap": 1,
                    },
                )
                assert created["ok"] is True
        elif call_num == 2:
            pruned = client.call(
                "portfolio",
                {
                    "action": "prune_branch",
                    "branch_id": "b3_ssm",
                    "rationale": "Lowest Round 1 score",
                },
            )
            assert pruned["ok"] is True
            # Leave b2_unet unallocated (surviving ROUND_COMPLETE), allocate R2 for b1 & fork b4
            alloc_r2 = client.call(
                "portfolio",
                {
                    "action": "allocate_round",
                    "round_id": 2,
                    "branch_id": "b1_dilated",
                    "budget_cap": 0.0,
                    "eval_cap": 1,
                    "directives": "Round 2 refinement",
                },
            )
            assert alloc_r2["ok"] is True
            forked = client.call(
                "portfolio",
                {
                    "action": "create_branch",
                    "branch_id": "b4_hybrid",
                    "display_name": "Hybrid Winner",
                    "architecture_family": "hybrid",
                    "parent_branch_id": "b1_dilated",
                    "budget_cap": 0.0,
                    "eval_cap": 1,
                    "directives": "Round 2 winning fork",
                },
            )
            assert forked["ok"] is True
        else:
            raise AssertionError("Round 2 barrier should not run after hitting 5/5 max_val_evals")

        return SessionResult(
            adapter_name="mock_coord",
            isolation_tier=IsolationTier.TIER_B_EXTERNAL_OAUTH,
            session_mode=ctx.session_mode,
            status="completed",
            turns=1,
        )

    def _make_branch_adapter(branch_id: str) -> _StubAgent:
        def _branch_handler(
            ctx: AgentContext, _call_num: int, _on_event: EventCallback | None
        ) -> SessionResult:
            assert ctx.broker_sock is not None and ctx.broker_token is not None
            client = BrokerClient(ctx.broker_sock, ctx.broker_token, timeout_s=30.0)
            round_id = int(ctx.lab_env["WEAVE_ROUND_ID"])

            ckpt_dir = ctx.worktree_dir / "ckpt"
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            cfg_map: dict[tuple[int, str], dict[str, float]] = {
                (1, "b1_dilated"): {"slope": 2.4, "bias": -0.7, "a_weight": 0.3},
                (1, "b2_unet"): {"slope": 1.7, "bias": -0.4, "a_weight": 0.5},
                (1, "b3_ssm"): {"slope": -2.0, "bias": 0.5, "a_weight": 0.1},
                (2, "b1_dilated"): {"slope": 2.8, "bias": -0.9, "a_weight": 0.1},
                (2, "b4_hybrid"): {"slope": 3.0, "bias": -1.0, "a_weight": 0.0},
            }
            (ckpt_dir / "checkpoint.json").write_text(
                json.dumps(cfg_map[(round_id, branch_id)]),
                encoding="utf-8",
            )
            # Mutate a tracked source file so `decide keep` creates a distinct git commit!
            (ctx.worktree_dir / "train.py").write_text(
                f"print('{branch_id}_r{round_id}')\n", encoding="utf-8"
            )

            ev = client.call("eval", {"backend": "local", "checkpoint": "ckpt"})
            client.call(
                "decide",
                {
                    "action": "keep",
                    "eval_id": int(ev["eval_id"]),
                    "rationale": f"{branch_id} round {round_id} keep",
                },
            )
            return SessionResult(
                adapter_name=f"mock_{branch_id}",
                isolation_tier=IsolationTier.TIER_B_EXTERNAL_OAUTH,
                session_mode=ctx.session_mode,
                status="completed",
                turns=1,
            )

        return _StubAgent(name=f"mock_{branch_id}", handler=_branch_handler)

    with LabDaemon(paths, sandbox=BwrapSandbox(), n_bootstrap_resamples=20) as daemon:
        events, stop_sub = _start_control_subscriber(daemon.control_sock)
        try:
            engine = CampaignEngine(daemon)
            summary = engine.run_research(
                "mock",
                coordinator_adapter=_StubAgent(name="mock_coord", handler=_coord_handler),
                branch_adapter_factory=_make_branch_adapter,
                max_parallel_branches=2,
            )
        finally:
            time.sleep(0.1)
            stop_sub()

    assert summary.stop_reason == "max_val_evals"
    assert summary.val_evals_used == 5
    assert summary.best_eval_id is not None

    db = LabDB(paths.db_path)
    try:
        branches = {b.branch_id: b for b in db.list_branches()}
        assert branches["b1_dilated"].state == BranchState.COMPLETED
        assert branches["b2_unet"].state == BranchState.COMPLETED
        assert branches["b4_hybrid"].state == BranchState.COMPLETED
        assert branches["b3_ssm"].state == BranchState.PRUNED

        best_eval = db.get_eval(summary.best_eval_id)
        assert best_eval is not None
        assert best_eval.branch_id == "b4_hybrid"
        winner_branch = branches["b4_hybrid"]
        assert winner_branch.head_commit is not None
        assert winner_branch.head_commit != base_head
        # Eval records commit BEFORE `decide keep` commits; summary must report kept R2 HEAD!
        assert winner_branch.head_commit != best_eval.git_commit
        assert summary.head_commit == winner_branch.head_commit
    finally:
        db.close()

    # Host `build_lab_status_payload` matches winning branch's kept R2 commit too!
    status_payload = build_lab_status_payload(paths)
    assert status_payload["head_commit"] == winner_branch.head_commit

    # Ledger & SSE both recorded `portfolio_campaign_completed` with winner metadata
    ledger_completed = [
        json.loads(line)["payload"]
        for line in paths.ledger_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
        and json.loads(line)["kind"] == "event"
        and json.loads(line)["payload"].get("event") == "portfolio_campaign_completed"
    ]
    assert len(ledger_completed) == 1
    assert ledger_completed[0]["stop_reason"] == "max_val_evals"
    assert ledger_completed[0]["best_eval_id"] == summary.best_eval_id
    assert ledger_completed[0]["winner_branch_id"] == "b4_hybrid"
    assert ledger_completed[0]["winner_commit"] == winner_branch.head_commit

    sse_completed = [ev for ev in events if ev.get("event_type") == "portfolio_campaign_completed"]
    assert len(sse_completed) == 1
    assert sse_completed[0]["data"]["stop_reason"] == "max_val_evals"
    assert sse_completed[0]["data"]["best_eval_id"] == summary.best_eval_id
    assert sse_completed[0]["data"]["winner_branch_id"] == "b4_hybrid"
    assert sse_completed[0]["data"]["winner_commit"] == winner_branch.head_commit

    _, integrity = verify_lab_integrity(paths)
    assert integrity["policy_ok"] is True
    assert integrity["ledger_ok"] is True



