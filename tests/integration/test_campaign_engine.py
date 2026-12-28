"""Integration tests for LabDaemon & CampaignEngine (Phase 0, Continuous, Episodic, Ceilings)."""

from __future__ import annotations

import asyncio
import json
import os
import stat
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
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
    build_zone2_sandbox_spec,
    emit_turn_event,
)
from weave.cli.client import BrokerClient, BrokerClientError
from weave.connectors.base import (
    CapacityQuote,
    ConnectorError,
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
from weave.connectors.sync import probe_checkpoint_directory
from weave.lab.db import GlobalLeaseDB, LabDB
from weave.lab.engine import BaselineSummary, CampaignEngine, CampaignSummary, LabDaemon
from weave.lab.grader import PolicyIntegrityError
from weave.lab.ledger import LedgerStore
from weave.lab.workspace import WorkspaceManager
from weave.paths import LabPaths, hash_directory_tree
from weave.sandbox import BwrapSandbox
from weave.tasks.base import DatasetBundle, PreparedSplitFiles
from weave.tasks.seq2function import TASK
from weave.types import (
    CampaignPolicy,
    EgressProfile,
    EvalIsolationMode,
    EvalReceipt,
    FeedbackMode,
    IsolationTier,
    LeaseRecord,
    LeaseState,
    ResourceSpec,
)

# ---------------------------------------------------------------------------
# Deterministic synthetic dataset, predictor templates & lab fixture builder
# ---------------------------------------------------------------------------

_GC_PREDICT_SCRIPT = """from __future__ import annotations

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
    if cfg_path.is_file():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        slope = float(cfg.get("slope", 3.0))
        bias = float(cfg.get("bias", -1.0))
        a_weight = float(cfg.get("a_weight", 0.0))
    else:
        slope = 0.0
        bias = 0.0
        a_weight = 0.0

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


def _make_dna_sequences(rng: np.random.Generator, n: int, length: int = 48) -> list[str]:
    bases = np.array(["A", "C", "G", "T"])
    return ["".join(bases[rng.integers(0, 4, size=length)].tolist()) for _ in range(n)]


def _gc_signal(seq: str) -> float:
    s = seq.upper()
    return (s.count("G") + s.count("C")) / max(1, len(s))


def _init_test_lab(
    paths: LabPaths,
    *,
    policy_overrides: dict[str, Any] | None = None,
    seed: int = 23,
) -> tuple[CampaignPolicy, PreparedSplitFiles]:
    paths.ensure_dirs(create_worktree=False)
    policy_kwargs: dict[str, Any] = {
        "lab_id": paths.lab_home.name,
        "task_name": "seq2function",
        "primary_metric": "fragment_all.pearson_r",
        "higher_is_better": True,
        "allowed_backends": ["local"],
        "max_val_evals": 10,
        "baseline_max_evals": 3,
        "feedback_mode": FeedbackMode.FULL,
        "eval_isolation_mode": EvalIsolationMode.STRICT_BLIND,
        "egress_profile": EgressProfile.PACKAGES_LITERATURE,
        "rc_consistency_enabled": True,
    }
    if policy_overrides:
        policy_kwargs.update(policy_overrides)
    policy = CampaignPolicy(**policy_kwargs)
    paths.policy_path.write_text(policy.canonical_json() + "\n", encoding="utf-8")
    paths.policy_sha256_path.write_text(policy.canonical_sha256() + "\n", encoding="utf-8")

    rng = np.random.default_rng(seed)
    raw_dir = paths.lab_home / "raw_inputs"
    raw_dir.mkdir(parents=True, exist_ok=True)

    n_train = 36
    n_val = 30
    train_seqs = _make_dna_sequences(rng, n_train, 48)
    val_seqs = _make_dna_sequences(rng, n_val, 48)

    train_df = pd.DataFrame(
        {
            "row_id": [f"tr_{i}" for i in range(n_train)],
            "sequence": train_seqs,
            "feat_id": [f"tr_feat_{i // 2}" for i in range(n_train)],
            "chrom": ["chr1"] * n_train,
            "sense": ["+" if i % 2 == 0 else "-" for i in range(n_train)],
            "target": [3.0 * _gc_signal(s) - 1.0 for s in train_seqs],
        }
    )
    val_df = pd.DataFrame(
        {
            "row_id": [f"va_{i}" for i in range(n_val)],
            "sequence": val_seqs,
            "feat_id": [f"va_feat_{i // 3}" for i in range(n_val)],
            "chrom": ["chr2"] * n_val,
            "sense": ["+" if i % 2 == 0 else "-" for i in range(n_val)],
            "target": [
                3.0 * _gc_signal(s) - 1.0 + float(rng.normal(0.0, 0.02)) for s in val_seqs
            ],
        }
    )
    train_path = raw_dir / "train.parquet"
    val_path = raw_dir / "val.parquet"
    train_df.to_parquet(train_path, index=False)
    val_df.to_parquet(val_path, index=False)

    public_dir = paths.lab_home / "public"
    prepared = TASK.prepare_dataset(
        DatasetBundle(train_path=train_path, val_path=val_path),
        public_dir=public_dir,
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
            "predict.py": _GC_PREDICT_SCRIPT,
            "train.py": "print('starter train')\n",
            "requirements.txt": "numpy\npandas\npyarrow\n",
        }
    )
    return policy, prepared


# ---------------------------------------------------------------------------
# Deterministic Stub AgentAdapter executing inside live Zone 2 BwrapSandbox
# ---------------------------------------------------------------------------


@dataclass
class _StubSandboxAgent:
    """Deterministic stub AgentAdapter executing a Python payload inside Zone 2 BwrapSandbox."""

    name: str
    default_session_mode: SessionMode
    isolation_tier: IsolationTier
    handler: Callable[[AgentContext, int, EventCallback | None], SessionResult]
    calls: int = 0
    contexts: list[AgentContext] = field(default_factory=list)
    interrupted: bool = False

    @property
    def capabilities(self) -> AgentCapabilities:
        return AgentCapabilities(
            editable_transcript=(self.isolation_tier == IsolationTier.TIER_A_STRICT),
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


def _run_in_zone2_bwrap(ctx: AgentContext, python_code: str) -> subprocess.CompletedProcess[bytes]:
    """Execute `python_code` strictly inside live Zone 2 BwrapSandbox with broker + egress."""
    assert ctx.sandbox is not None
    spec = build_zone2_sandbox_spec(
        ctx, [sys.executable, "-c", python_code], include_llm_relay=False
    )
    res = ctx.sandbox.run(spec, timeout_s=30.0)
    return subprocess.CompletedProcess(res.argv, res.returncode, res.stdout, res.stderr)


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
    assert ready_evt.wait(timeout=5.0), "Control subscriber did not connect in time"

    def _stop() -> None:
        stop_evt.set()
        thread.join(timeout=5.0)

    return collected, _stop


# ---------------------------------------------------------------------------
# Mock Remote Connector (for testing CheckpointMirrorWorker, detach & release)
# ---------------------------------------------------------------------------


@dataclass
class _MockRemoteConnector:
    remote_root: Path
    available_budget: float = 100.0
    burn_rate: float = 1.13
    preempt_after_polls: int | None = None
    preempt_when_set: threading.Event | None = None
    fail_tail_on_preempt: bool = False
    raise_on_clean_pgids: bool = False
    poll_sleep_s: float = 0.0
    extra_remote_files: dict[str, bytes] = field(default_factory=dict)
    _registry: ProcessRegistry = field(default_factory=ProcessRegistry)
    _handles: dict[str, WorkerHandle] = field(default_factory=dict)
    _jobs: dict[str, dict[str, Any]] = field(default_factory=dict)
    terminated_leases: list[str] = field(default_factory=list)
    provision_calls: int = 0
    submitted_jobs: list[JobSpec] = field(default_factory=list)
    stage_out_calls: list[tuple[str, Path]] = field(default_factory=list)
    stop_requested_calls: int = 0

    @property
    def name(self) -> str:
        return "colab"

    @property
    def process_registry(self) -> ProcessRegistry:
        return self._registry

    def request_stop(self, *, grace_s: float = 3.0) -> int:
        self.stop_requested_calls += 1
        return self._registry.request_stop(grace_s=grace_s)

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
        self.provision_calls += 1
        work_dir = "/content/weave"
        (self.remote_root / "content" / "weave").mkdir(parents=True, exist_ok=True)
        handle = WorkerHandle(
            lease_id=lease_id,
            backend="colab",
            worker_ref=f"colab-{lease_id}",
            gpu_shape=spec.gpu or "T4",
            work_dir=work_dir,
            burn_rate_per_hr=self.burn_rate,
        )
        self._handles[lease_id] = handle
        return handle

    def _local_for(self, remote_path: str) -> Path:
        rel = remote_path.lstrip("/")
        return self.remote_root / rel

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

        dst = self._local_for(remote_dst)
        dst.parent.mkdir(parents=True, exist_ok=True)
        if local_src.is_dir():
            if dst.exists():
                shutil.rmtree(dst)
            shutil.copytree(
                local_src,
                dst,
                ignore=shutil.ignore_patterns(*sorted(exclude_dirs)) if exclude_dirs else None,
            )
            sha = hash_directory_tree(dst)
        else:
            shutil.copy2(local_src, dst)
            sha = "a" * 64
        return StageManifest(
            remote_path=remote_dst,
            local_path=local_src,
            sha256=sha,
            total_bytes=1,
            file_count=1,
            chunk_count=1,
        )

    def submit(self, handle: WorkerHandle, job: JobSpec) -> JobRef:
        self.submitted_jobs.append(job)
        remote_ckpt = self._local_for(job.checkpoint_dir or "/content/weave/ckpts")
        remote_ckpt.mkdir(parents=True, exist_ok=True)
        (remote_ckpt / "weights.bin").write_bytes(b"remote-ckpt-v1")
        (remote_ckpt / "model.tmp").write_bytes(b"ignored-partial")
        for r_path, payload in self.extra_remote_files.items():
            dst = self._local_for(r_path)
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(payload)
        self._jobs[job.job_id] = {
            "state": JobState.RUNNING,
            "polls": 0,
            "log": b"remote-log-line-1\nremote-log-line-2\n",
            "cancelled": False,
        }
        return JobRef(
            job_id=job.job_id,
            lease_id=handle.lease_id,
            backend="colab",
            worker_ref=handle.worker_ref,
            work_dir=handle.work_dir,
        )

    def poll(self, ref: JobRef) -> JobStatus:
        if self.poll_sleep_s > 0.0:
            time.sleep(self.poll_sleep_s)
        info = self._jobs[ref.job_id]
        if info["cancelled"]:
            return JobStatus(job_id=ref.job_id, state=JobState.CANCELLED, exit_code=-15)
        info["polls"] += 1
        if (
            self.preempt_when_set is not None and self.preempt_when_set.is_set()
        ) or (
            self.preempt_after_polls is not None and info["polls"] >= self.preempt_after_polls
        ):
            info["state"] = JobState.PREEMPTED
            return JobStatus(
                job_id=ref.job_id,
                state=JobState.PREEMPTED,
                error="Spot VM preempted by provider",
            )
        if self.preempt_when_set is not None and not self.preempt_when_set.is_set():
            return JobStatus(job_id=ref.job_id, state=JobState.RUNNING)
        if info["polls"] >= 2:
            info["state"] = JobState.SUCCEEDED
            return JobStatus(job_id=ref.job_id, state=JobState.SUCCEEDED, exit_code=0)
        return JobStatus(job_id=ref.job_id, state=JobState.RUNNING)

    def tail_logs(
        self,
        ref: JobRef,
        *,
        offset: int = 0,
        max_bytes: int = 65536,
    ) -> tuple[bytes, int]:
        info = self._jobs[ref.job_id]
        if self.fail_tail_on_preempt and info["state"] == JobState.PREEMPTED:
            raise ConnectorError("Lost SSH/Colab connection after VM preemption")
        raw: bytes = info["log"]
        chunk = raw[offset : offset + max_bytes]
        return chunk, offset + len(chunk)

    def stage_out(
        self,
        handle: WorkerHandle,
        remote_src: str,
        local_dst: Path,
    ) -> VerifiedManifest:
        import shutil

        self.stage_out_calls.append((remote_src, local_dst))
        src = self._local_for(remote_src)
        if local_dst.exists():
            shutil.rmtree(local_dst) if local_dst.is_dir() else local_dst.unlink()
        if src.is_dir():
            shutil.copytree(src, local_dst)
            for p in list(local_dst.rglob("*.tmp")):
                p.unlink()
            sha = hash_directory_tree(local_dst)
        else:
            local_dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, local_dst)
            sha = "b" * 64
        return VerifiedManifest(
            remote_path=remote_src,
            local_path=local_dst,
            sha256=sha,
            total_bytes=14,
            file_count=1,
            verified=True,
        )

    def probe_remote_checkpoints(self, handle: WorkerHandle, remote_checkpoint_dir: str) -> Any:
        return probe_checkpoint_directory(self._local_for(remote_checkpoint_dir))

    def clean_remote_pgids(self, handle: WorkerHandle) -> int:
        if self.raise_on_clean_pgids:
            raise ConnectorError("Simulated remote cleanup failure")
        for info in self._jobs.values():
            if info["state"] == JobState.RUNNING:
                info["cancelled"] = True
                info["state"] = JobState.CANCELLED
        return 1

    def heartbeat(self, handle: WorkerHandle) -> HeartbeatStatus:
        return HeartbeatStatus(
            lease_id=handle.lease_id,
            alive=handle.lease_id in self._handles,
            gpu_shape=handle.gpu_shape,
            burn_rate_per_hr=self.burn_rate,
        )

    def terminate(self, handle: WorkerHandle) -> None:
        self._handles.pop(handle.lease_id, None)
        self.terminated_leases.append(handle.lease_id)

    def list_leases(self) -> list[WorkerHandle]:
        return list(self._handles.values())


# ---------------------------------------------------------------------------
# Tests (Task 10)
# ---------------------------------------------------------------------------


def test_phase0_auto_baseline_enforces_local_cpu_and_anchors_best_baseline_without_mutating_research_head(  # noqa: E501
    tmp_lab_paths: LabPaths,
) -> None:
    _policy, _prepared = _init_test_lab(
        tmp_lab_paths,
        policy_overrides={
            "allowed_backends": ["local", "colab"],
            "allowed_gpus": ["T4"],
            "egress_profile": EgressProfile.PACKAGES_LITERATURE,
            "baseline_max_evals": 2,
            "max_compute_budget": 25.0,
            "reserve_budget": 5.0,
        },
    )
    ws = WorkspaceManager(tmp_lab_paths)
    base_head = ws.head_commit()

    def baseline_handler(
        ctx: AgentContext, _call_idx: int, on_event: EventCallback | None
    ) -> SessionResult:
        assert ctx.phase == "baseline"
        script = """
import json, os
from pathlib import Path
from weave.cli.client import BrokerClient, BrokerClientError

assert os.environ["WEAVE_PHASE"] == "baseline"
client = BrokerClient.from_env()

# 1. Remote GPU backend MUST be rejected during Phase 0 baseline.
try:
    client.call("exec", {"cmd": ["echo", "nope"], "backend": "colab", "gpu": "T4"})
    raise AssertionError("expected Phase 0 to reject remote backend")
except BrokerClientError as exc:
    assert "local" in str(exc).lower() or "disallowed" in str(exc).lower()

# 2. Research eval phase MUST be rejected during Phase 0 baseline.
try:
    client.call("eval", {"phase": "research"})
    raise AssertionError("expected Phase 0 to reject research phase eval")
except BrokerClientError:
    pass

# 2b. Literature domains like arxiv.org MUST be blocked by HostEgressProxy in PACKAGES_ONLY.
import urllib.error, urllib.request
proxy_handler = urllib.request.ProxyHandler({"http": os.environ["HTTP_PROXY"]})
opener = urllib.request.build_opener(proxy_handler)
try:
    opener.open("http://arxiv.org/abs/2610.40700", timeout=5)
    raise AssertionError("expected arxiv.org to be blocked during Phase 0 PACKAGES_ONLY")
except urllib.error.HTTPError as http_err:
    assert http_err.code == 403

# 3. Local CPU exec runs training script & writes 2 checkpoints (weak vs strong).
ckpt_weak = Path("/workspace/checkpoints/base_weak")
ckpt_weak.mkdir(parents=True, exist_ok=True)
(ckpt_weak / "checkpoint.json").write_text(json.dumps({"slope": 0.2, "a_weight": 0.5, "bias": 0.0}))

ckpt_strong = Path("/workspace/checkpoints/base_strong")
ckpt_strong.mkdir(parents=True, exist_ok=True)
(ckpt_strong / "checkpoint.json").write_text(json.dumps({"slope": 3.0, "bias": -1.0}))

exec_res = client.call(
    "exec", {"cmd": ["python3", "-c", "print('cpu-baseline-ok')"], "backend": "local"}
)
assert exec_res["returncode"] == 0
assert "cpu-baseline-ok" in exec_res["output"]

r1 = client.call(
    "eval", {"phase": "baseline", "checkpoint": "checkpoints/base_weak", "backend": "local"}
)
r2 = client.call(
    "eval", {"phase": "baseline", "checkpoint": "checkpoints/base_strong", "backend": "local"}
)
assert r2["primary_score"] > r1["primary_score"]

# 4. Third baseline eval exceeds max_evals=2 -> must fail closed.
try:
    client.call(
        "eval", {"phase": "baseline", "checkpoint": "checkpoints/base_strong", "backend": "local"}
    )
    raise AssertionError("expected 3rd baseline eval to exceed baseline max_evals=2")
except BrokerClientError:
    pass

# 5. Mutate tracked file and commit via decide keep on baseline branch.
Path("/workspace/train.py").write_text("# phase 0 baseline change\\n", encoding="utf-8")
dec = client.call(
    "decide",
    {"action": "keep", "eval_id": r2["eval_id"], "rationale": "phase 0 baseline"},
)
assert dec["action"] == "keep"
"""
        proc = _run_in_zone2_bwrap(ctx, script)
        assert proc.returncode == 0, proc.stderr.decode("utf-8", errors="replace")
        emit_turn_event(
            on_event,
            event_type="assistant_turn",
            ctx=ctx,
            isolation_tier=IsolationTier.TIER_A_STRICT,
            turn_index=0,
            message="Baseline trained and evaluated",
        )
        return SessionResult(
            adapter_name="stub-baseline",
            isolation_tier=IsolationTier.TIER_A_STRICT,
            session_mode=ctx.session_mode,
            status="completed",
            turns=1,
            final_text="baseline complete",
        )

    def research_handler(
        ctx: AgentContext, _call_idx: int, _on_event: EventCallback | None
    ) -> SessionResult:
        script = """
import json
from pathlib import Path
from weave.cli.client import BrokerClient

anchors = json.loads(Path("/lab/records/anchors.json").read_text(encoding="utf-8"))
assert "trivial" in anchors
assert "auto_baseline" in anchors
assert anchors["auto_baseline"]["primary_score"] > 0.90

# Verify worktree is clean base HEAD (Phase 0 train.py edit did NOT mutate research HEAD).
assert Path("/workspace/train.py").read_text(encoding="utf-8") == "print('starter train')\\n"
status = BrokerClient.from_env().call("status", {})
assert "colab" in status["allowed_backends"]
assert status["egress_profile"] == "packages+literature"
"""
        proc = _run_in_zone2_bwrap(ctx, script)
        assert proc.returncode == 0, proc.stderr.decode("utf-8", errors="replace")
        return SessionResult(
            adapter_name="stub-research",
            isolation_tier=IsolationTier.TIER_A_STRICT,
            session_mode=ctx.session_mode,
            status="completed",
            turns=1,
        )

    baseline_stub = _StubSandboxAgent(
        name="stub-baseline",
        default_session_mode="continuous",
        isolation_tier=IsolationTier.TIER_A_STRICT,
        handler=baseline_handler,
    )
    research_stub = _StubSandboxAgent(
        name="stub-research",
        default_session_mode="continuous",
        isolation_tier=IsolationTier.TIER_A_STRICT,
        handler=research_handler,
    )

    daemon = LabDaemon(
        tmp_lab_paths,
        sandbox=BwrapSandbox(use_cgroups=False),
        n_bootstrap_resamples=50,
    )
    engine = CampaignEngine(
        daemon,
        adapters={"stub-baseline": baseline_stub, "stub-research": research_stub},
    )

    with daemon:
        # Reject HF / OPEN egress profiles in Phase 0 fail-closed.
        with pytest.raises(ValueError, match="egress_profile"):
            engine.run_baseline(
                "stub-baseline",
                egress_profile=EgressProfile.PACKAGES_LITERATURE_HF,
            )
        with pytest.raises(ValueError, match="egress_profile"):
            engine.run_baseline(
                "stub-baseline",
                egress_profile=EgressProfile.OPEN,
            )

        base_summary: BaselineSummary = engine.run_baseline(
            "stub-baseline",
            budget_min=10,
            max_evals=2,
            egress_profile=EgressProfile.PACKAGES_ONLY,
        )
        assert base_summary.evals_run == 2
        assert base_summary.anchor_written is True
        assert base_summary.best_score is not None and base_summary.best_score > 0.90
        assert base_summary.egress_profile == EgressProfile.PACKAGES_ONLY
        assert base_summary.base_head_commit == base_head

        # Confirm research HEAD was restored cleanly & anchors.json has auto_baseline!
        assert ws.head_commit() == base_head
        assert (tmp_lab_paths.worktree_dir / "train.py").read_text(encoding="utf-8") == (
            "print('starter train')\n"
        )
        anchors = json.loads(tmp_lab_paths.anchors_path.read_text(encoding="utf-8"))
        assert "auto_baseline" in anchors
        assert anchors["auto_baseline"]["primary_score"] == pytest.approx(base_summary.best_score)
        assert any(
            a.domain == "arxiv.org" and not a.allowed and a.profile == "packages-only"
            for a in daemon.db.list_egress_audit()
        )

        # Verify HostEgressProxy was restored to policy egress profile for research!
        assert daemon.effective_egress_profile == EgressProfile.PACKAGES_LITERATURE
        res_summary = engine.run_research("stub-research")
        assert res_summary.stop_reason == "agent_completed"
        assert res_summary.head_commit == base_head


def test_continuous_research_campaign_executes_eval_decide_and_stops_cleanly(
    tmp_lab_paths: LabPaths,
) -> None:
    _init_test_lab(tmp_lab_paths)

    def cont_handler(
        ctx: AgentContext, _call_idx: int, on_event: EventCallback | None
    ) -> SessionResult:
        emit_turn_event(
            on_event,
            event_type="assistant_turn",
            ctx=ctx,
            isolation_tier=IsolationTier.TIER_A_STRICT,
            turn_index=0,
            message="Training continuous model",
        )
        script = """
import json
from pathlib import Path
from weave.cli.client import BrokerClient

client = BrokerClient.from_env()
Path("/workspace/train.py").write_text("MODEL_VERSION = 2\\n", encoding="utf-8")
ckpt = Path("/workspace/checkpoints/cont_m1")
ckpt.mkdir(parents=True, exist_ok=True)
(ckpt / "checkpoint.json").write_text(json.dumps({"slope": 3.0, "bias": -1.0}))

exec_res = client.call("exec", {"cmd": ["python3", "train.py"], "backend": "local"})
assert exec_res["returncode"] == 0

receipt = client.call("eval", {"checkpoint": "checkpoints/cont_m1", "backend": "local"})
assert receipt["primary_score"] > 0.90

decision = client.call(
    "decide",
    {"action": "keep", "eval_id": receipt["eval_id"], "rationale": "continuous keep"},
)
assert decision["promoted"] is True

meter = client.call("meter", {})
assert meter["val_evals_used"] == 1
assert meter["best_score"] > 0.90
"""
        proc = _run_in_zone2_bwrap(ctx, script)
        assert proc.returncode == 0, proc.stderr.decode("utf-8", errors="replace")
        emit_turn_event(
            on_event,
            event_type="session_completed",
            ctx=ctx,
            isolation_tier=IsolationTier.TIER_A_STRICT,
            turn_index=1,
            message="Continuous run done",
        )
        return SessionResult(
            adapter_name="stub-continuous",
            isolation_tier=IsolationTier.TIER_A_STRICT,
            session_mode=ctx.session_mode,
            status="completed",
            turns=2,
            api_cost_usd=0.05,
            final_text="done",
        )

    stub = _StubSandboxAgent(
        name="stub-continuous",
        default_session_mode="continuous",
        isolation_tier=IsolationTier.TIER_A_STRICT,
        handler=cont_handler,
    )

    daemon = LabDaemon(
        tmp_lab_paths,
        sandbox=BwrapSandbox(use_cgroups=False),
        n_bootstrap_resamples=50,
    )
    engine = CampaignEngine(daemon, adapters={"stub-continuous": stub})

    with daemon:
        events, stop_sub = _start_control_subscriber(daemon.control_sock)
        try:
            summary: CampaignSummary = engine.run_research("stub-continuous", session_mode="auto")
            # Allow async control.sock queue delivery.
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline:
                types = {ev.get("event_type") for ev in events}
                if {"assistant_turn", "eval", "decision", "lease"}.issubset(types):
                    break
                time.sleep(0.02)
        finally:
            stop_sub()

        assert summary.session_mode == "continuous"
        assert summary.episodes_run == 1
        assert summary.total_turns == 2
        assert summary.val_evals_used == 1
        assert summary.best_eval_id == 1
        assert summary.best_score is not None and summary.best_score > 0.90
        assert summary.stop_reason == "agent_completed"
        assert summary.api_cost_usd == pytest.approx(0.05)

        assert daemon.db.count_evals(phases=("research",)) == 1
        assert len(daemon.db.list_turns()) >= 2
        ok, count, err = daemon.ledger.verify_chain()
        assert ok is True and count >= 2 and err is None

        ev_types = {ev.get("event_type") for ev in events}
        assert {"assistant_turn", "eval", "decision", "lease"}.issubset(ev_types)

    # Verify daemon exit unlinked sockets and closed leases cleanly.
    assert not (tmp_lab_paths.run_dir / "broker.sock").exists()
    assert not (tmp_lab_paths.run_dir / "egress.sock").exists()
    assert not (tmp_lab_paths.run_dir / "control.sock").exists()
    gdb = GlobalLeaseDB(tmp_lab_paths.global_leases_db)
    try:
        assert gdb.list_live_leases(lab_id=tmp_lab_paths.lab_home.name) == []
    finally:
        gdb.close()


def test_episodic_research_campaign_stops_on_decide_stop_and_rolls_back_dirty_exit_preserving_memory(  # noqa: E501
    tmp_lab_paths: LabPaths,
) -> None:
    _init_test_lab(tmp_lab_paths, policy_overrides={"max_val_evals": 6})
    ws = WorkspaceManager(tmp_lab_paths)
    initial_head = ws.head_commit()

    def episodic_handler(
        ctx: AgentContext, call_idx: int, on_event: EventCallback | None
    ) -> SessionResult:
        if call_idx == 1:
            # Episode 1: modify tracked predict.py + write memory/ -> exit WITHOUT decide!
            script_ep1 = """
from pathlib import Path

Path("/workspace/predict.py").write_text("# CORRUPTED UNCOMMITTED EDIT\\n", encoding="utf-8")
Path("/workspace/memory").mkdir(parents=True, exist_ok=True)
Path("/workspace/memory/lab_notebook.md").write_text("ep1 note: keep memory\\n", encoding="utf-8")
Path("/workspace/.weave_agent").mkdir(parents=True, exist_ok=True)
Path("/workspace/.weave_agent/state.json").write_text('{"ep": 1}', encoding="utf-8")
"""
            proc = _run_in_zone2_bwrap(ctx, script_ep1)
            assert proc.returncode == 0, proc.stderr.decode("utf-8", errors="replace")
            emit_turn_event(
                on_event,
                event_type="assistant_turn",
                ctx=ctx,
                isolation_tier=IsolationTier.TIER_B_EXTERNAL_OAUTH,
                turn_index=0,
                message="Episode 1 dirty exit",
            )
            return SessionResult(
                adapter_name="stub-episodic",
                isolation_tier=IsolationTier.TIER_B_EXTERNAL_OAUTH,
                session_mode=ctx.session_mode,
                status="completed",
                turns=1,
            )

        # Episode 2: confirm dirty tracked edit was rolled back, memory & .weave_agent preserved,
        # crash/no_decision logged in ledger, then evaluate, keep, and decide stop!
        script_ep2 = """
import json
from pathlib import Path
from weave.cli.client import BrokerClient

pred_txt = Path("/workspace/predict.py").read_text(encoding="utf-8")
assert "CORRUPTED UNCOMMITTED EDIT" not in pred_txt
note_txt = Path("/workspace/memory/lab_notebook.md").read_text(encoding="utf-8")
assert note_txt == "ep1 note: keep memory\\n"
assert Path("/workspace/.weave_agent/state.json").read_text(encoding="utf-8") == '{"ep": 1}'

ledger_lines = Path("/lab/records/ledger.jsonl").read_text(encoding="utf-8").splitlines()
assert any("crash/no_decision" in ln for ln in ledger_lines)

ckpt = Path("/workspace/checkpoints/ep2_m1")
ckpt.mkdir(parents=True, exist_ok=True)
(ckpt / "checkpoint.json").write_text(json.dumps({"slope": 3.0, "bias": -1.0}))

client = BrokerClient.from_env()
receipt = client.call("eval", {"checkpoint": "checkpoints/ep2_m1", "backend": "local"})
assert receipt["primary_score"] > 0.90

Path("/workspace/train.py").write_text("EP2_TRAIN = True\\n", encoding="utf-8")
keep_dec = client.call(
    "decide",
    {"action": "keep", "eval_id": receipt["eval_id"], "rationale": "ep2 improvement"},
)
assert keep_dec["promoted"] is True

stop_dec = client.call("decide", {"action": "stop", "rationale": "campaign goal reached"})
assert stop_dec["action"] == "stop"
"""
        proc = _run_in_zone2_bwrap(ctx, script_ep2)
        assert proc.returncode == 0, proc.stderr.decode("utf-8", errors="replace")
        return SessionResult(
            adapter_name="stub-episodic",
            isolation_tier=IsolationTier.TIER_B_EXTERNAL_OAUTH,
            session_mode=ctx.session_mode,
            status="completed",
            turns=1,
        )

    stub = _StubSandboxAgent(
        name="stub-episodic",
        default_session_mode="episodic",
        isolation_tier=IsolationTier.TIER_B_EXTERNAL_OAUTH,
        handler=episodic_handler,
    )

    daemon = LabDaemon(
        tmp_lab_paths,
        sandbox=BwrapSandbox(use_cgroups=False),
        n_bootstrap_resamples=50,
    )
    engine = CampaignEngine(daemon, adapters={"stub-episodic": stub})

    with daemon:
        summary = engine.run_research("stub-episodic", session_mode="auto", max_episodes=5)
        assert summary.session_mode == "episodic"
        assert summary.episodes_run == 2
        assert summary.stop_reason == "agent_stop"
        assert summary.val_evals_used == 1
        assert summary.best_eval_id == 1
        assert ws.head_commit() != initial_head
        assert (tmp_lab_paths.worktree_dir / "memory" / "lab_notebook.md").is_file()
        assert (tmp_lab_paths.worktree_dir / ".weave_agent" / "state.json").is_file()

        entries = daemon.ledger.read_entries()
        assert any(
            e.kind == "crash" and e.payload.get("reason") == "crash/no_decision"
            for e in entries
        )
        ok, _count, err = daemon.ledger.verify_chain()
        assert ok is True and err is None


def test_campaign_engine_refuses_new_episode_when_budget_or_val_evals_exhausted_or_policy_tampered(
    tmp_lab_paths: LabPaths,
) -> None:
    # Case A: val_evals exhausted after Ep 1 -> Ep 2 refused; re-run launches 0 episodes.
    _init_test_lab(tmp_lab_paths, policy_overrides={"max_val_evals": 1})

    def eval_once_handler(
        ctx: AgentContext, _call_idx: int, _on_event: EventCallback | None
    ) -> SessionResult:
        script = """
import json
from pathlib import Path
from weave.cli.client import BrokerClient

ckpt = Path("/workspace/checkpoints/cap_m1")
ckpt.mkdir(parents=True, exist_ok=True)
(ckpt / "checkpoint.json").write_text(json.dumps({"slope": 3.0, "bias": -1.0}))
client = BrokerClient.from_env()
receipt = client.call("eval", {"checkpoint": "checkpoints/cap_m1", "backend": "local"})
client.call("decide", {"action": "keep", "eval_id": receipt["eval_id"], "rationale": "use eval 1"})
"""
        proc = _run_in_zone2_bwrap(ctx, script)
        assert proc.returncode == 0, proc.stderr.decode("utf-8", errors="replace")
        return SessionResult(
            adapter_name="stub-cap",
            isolation_tier=IsolationTier.TIER_A_STRICT,
            session_mode=ctx.session_mode,
            status="completed",
            turns=1,
        )

    cap_stub = _StubSandboxAgent(
        name="stub-cap",
        default_session_mode="episodic",
        isolation_tier=IsolationTier.TIER_A_STRICT,
        handler=eval_once_handler,
    )

    with LabDaemon(
        tmp_lab_paths,
        sandbox=BwrapSandbox(use_cgroups=False),
        n_bootstrap_resamples=50,
    ) as daemon:
        engine = CampaignEngine(daemon, adapters={"stub-cap": cap_stub})
        s1 = engine.run_research("stub-cap", session_mode="episodic", max_episodes=4)
        assert s1.episodes_run == 1
        assert s1.stop_reason == "max_val_evals"
        assert cap_stub.calls == 1

        # Second call when val_evals already exhausted must refuse before starting Episode 1.
        s2 = engine.run_research("stub-cap", session_mode="episodic", max_episodes=4)
        assert s2.episodes_run == 0
        assert s2.stop_reason == "max_val_evals"
        assert cap_stub.calls == 1

    # Case B: compute budget exhausted when remote backend enabled -> refuses new episode.
    budget_paths = LabPaths.for_lab("budget-lab", weave_home=tmp_lab_paths.lab_home.parent.parent)
    _init_test_lab(
        budget_paths,
        policy_overrides={
            "allowed_backends": ["local", "colab"],
            "allowed_gpus": ["T4"],
            "max_compute_budget": 8.0,
            "reserve_budget": 50.0,
            "max_val_evals": 10,
        },
    )
    gdb_budget = GlobalLeaseDB(budget_paths.global_leases_db)
    try:
        gdb_budget.insert_lease(
            LeaseRecord(
                lease_id="lease-spent-8",
                lab_id=budget_paths.lab_home.name,
                idempotency_key="spent-8",
                backend="colab",
                gpu_shape="T4",
                state=LeaseState.TERMINATED,
                max_budget=8.0,
                estimated_cost=8.0,
                terminated_at=datetime.now(UTC),
            )
        )
    finally:
        gdb_budget.close()

    never_called_stub = _StubSandboxAgent(
        name="stub-never",
        default_session_mode="episodic",
        isolation_tier=IsolationTier.TIER_A_STRICT,
        handler=eval_once_handler,
    )
    with LabDaemon(
        budget_paths,
        sandbox=BwrapSandbox(use_cgroups=False),
        n_bootstrap_resamples=50,
    ) as daemon_b:
        engine_b = CampaignEngine(daemon_b, adapters={"stub-never": never_called_stub})
        sb = engine_b.run_research("stub-never")
        assert sb.episodes_run == 0
        assert sb.stop_reason == "max_compute_budget"
        assert never_called_stub.calls == 0

    # Case C: policy tampered -> fails closed with PolicyIntegrityError (both on start and mid-run).
    tamper_paths = LabPaths.for_lab("tamper-lab", weave_home=tmp_lab_paths.lab_home.parent.parent)
    _init_test_lab(tamper_paths, policy_overrides={"max_val_evals": 5})

    def tamper_mid_run_handler(
        ctx: AgentContext, _call_idx: int, on_event: EventCallback | None
    ) -> SessionResult:
        # Host tamper simulation between turns: alter policy.json without updating policy.sha256.
        pol = json.loads(tamper_paths.policy_path.read_text(encoding="utf-8"))
        pol["max_val_evals"] = 999
        tamper_paths.policy_path.write_text(json.dumps(pol), encoding="utf-8")
        emit_turn_event(
            on_event,
            event_type="assistant_turn",
            ctx=ctx,
            isolation_tier=IsolationTier.TIER_A_STRICT,
            turn_index=0,
            message="post-tamper turn",
        )
        return SessionResult(
            adapter_name="stub-tamper",
            isolation_tier=IsolationTier.TIER_A_STRICT,
            session_mode=ctx.session_mode,
            status="completed",
            turns=1,
        )

    tamper_stub = _StubSandboxAgent(
        name="stub-tamper",
        default_session_mode="continuous",
        isolation_tier=IsolationTier.TIER_A_STRICT,
        handler=tamper_mid_run_handler,
    )
    with LabDaemon(
        tamper_paths,
        sandbox=BwrapSandbox(use_cgroups=False),
        n_bootstrap_resamples=50,
    ) as daemon_t:
        engine_t = CampaignEngine(daemon_t, adapters={"stub-tamper": tamper_stub})
        with pytest.raises(PolicyIntegrityError):
            engine_t.run_research("stub-tamper")

    # Startup after tamper also fails closed with PolicyIntegrityError.
    with pytest.raises(PolicyIntegrityError), LabDaemon(tamper_paths):
        pass

    # Case D: corrupted ledger chain fails closed with ValueError.
    corrupt_paths = LabPaths.for_lab("corrupt-lab", weave_home=tmp_lab_paths.lab_home.parent.parent)
    _init_test_lab(corrupt_paths, policy_overrides={"max_val_evals": 5})
    cdb = LabDB(corrupt_paths.db_path)
    try:
        c_ledger = LedgerStore(corrupt_paths, cdb, FeedbackMode.FULL)
        c_ledger.append_eval(
            EvalReceipt(
                eval_id=1,
                lab_id=corrupt_paths.lab_home.name,
                primary_metric="fragment_all.pearson_r",
                primary_score=0.5,
            )
        )
    finally:
        cdb.close()
    corrupt_paths.ledger_path.write_text(
        corrupt_paths.ledger_path.read_text(encoding="utf-8").replace("0.5", "0.99"),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="ledger"), LabDaemon(corrupt_paths):
        pass


def test_daemon_exec_detach_checkpoint_mirror_egress_events_and_stop_teardown(
    tmp_lab_paths: LabPaths,
    sandbox_tmp_dir: Path,
) -> None:
    _init_test_lab(
        tmp_lab_paths,
        policy_overrides={
            "allowed_backends": ["local", "colab"],
            "allowed_gpus": ["T4"],
            "allow_high_burn": False,
            "max_compute_budget": 50.0,
            "reserve_budget": 5.0,
            "checkpoint_sync_interval_s": 1,
            "checkpoint_mirror_keep_last": 2,
            "egress_profile": EgressProfile.PACKAGES_ONLY,
        },
    )
    mock_colab = _MockRemoteConnector(remote_root=sandbox_tmp_dir / "mock_remote_fs")

    daemon = LabDaemon(
        tmp_lab_paths,
        connectors={"colab": mock_colab},
        sandbox=BwrapSandbox(use_cgroups=False),
        n_bootstrap_resamples=50,
    )
    with daemon:
        events, stop_sub = _start_control_subscriber(daemon.control_sock)
        try:
            client = BrokerClient(daemon.broker_sock, daemon.broker_token)

            # 1. High-burn GPU shape disallowed when policy.allow_high_burn=False.
            with pytest.raises(BrokerClientError):
                client.call(
                    "exec",
                    {"cmd": ["python3", "train.py"], "backend": "colab", "gpu": "H100"},
                )

            # 2. Detached remote exec attaches CheckpointMirrorWorker -> DB + control.sock event!
            det = client.call(
                "exec",
                {
                    "cmd": ["python3", "train.py"],
                    "backend": "colab",
                    "gpu": "T4",
                    "detach": True,
                    "checkpoint_dir": "/content/weave/ckpts",
                    "sync_dir": "synced_ckpts",
                },
            )
            assert det["detached"] is True
            job_id = det["job_id"]

            # Wait briefly for CheckpointMirrorWorker initial sync + job completion.
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                mirrors = daemon.db.list_checkpoint_mirrors(job_id=job_id)
                st = client.call("exec", {"action": "status", "job_id": job_id})
                if mirrors and st["state"] == "SUCCEEDED":
                    break
                time.sleep(0.05)

            mirrors = daemon.db.list_checkpoint_mirrors(job_id=job_id)
            assert len(mirrors) >= 1
            assert mirrors[-1].verified is True
            assert (tmp_lab_paths.worktree_dir / "synced_ckpts" / "weights.bin").read_bytes() == (
                b"remote-ckpt-v1"
            )

            logs = client.call("exec", {"action": "logs", "job_id": job_id, "offset": 0})
            assert "remote-log-line-1" in logs["output"]

            # 3. Egress proxy audit triggers "egress" event on control.sock.
            async def _probe_blocked_egress() -> None:
                reader, writer = await asyncio.open_unix_connection(str(daemon.egress_sock))
                try:
                    req_bytes = (
                        b"CONNECT evil.example:443 HTTP/1.1\r\n"
                        b"Host: evil.example:443\r\n\r\n"
                    )
                    writer.write(req_bytes)
                    await writer.drain()
                    await reader.read(4096)
                finally:
                    writer.close()
                    await writer.wait_closed()

            asyncio.run(_probe_blocked_egress())

            ev_deadline = time.monotonic() + 2.0
            while time.monotonic() < ev_deadline:
                ev_types = {ev.get("event_type") for ev in events}
                if {"lease", "checkpoint_mirror", "egress"}.issubset(ev_types):
                    break
                time.sleep(0.02)
            assert {"lease", "checkpoint_mirror", "egress"}.issubset(
                {ev.get("event_type") for ev in events}
            )
        finally:
            stop_sub()

        # Request stop kills connector process registries & releases leases cleanly on exit.
        daemon.request_stop(reason="test_stop")

    assert mock_colab.stop_requested_calls >= 1
    assert len(mock_colab.terminated_leases) >= 1
    gdb = GlobalLeaseDB(tmp_lab_paths.global_leases_db)
    try:
        assert gdb.list_live_leases(lab_id=tmp_lab_paths.lab_home.name) == []
    finally:
        gdb.close()


def test_public_val_inputs_dir_resolves_repeatedly_without_permission_error(
    tmp_lab_paths: LabPaths,
) -> None:
    _policy, prepared_init = _init_test_lab(
        tmp_lab_paths,
        policy_overrides={
            "eval_isolation_mode": EvalIsolationMode.PUBLIC_VAL_INPUTS,
            "max_val_evals": 4,
            "baseline_max_evals": 2,
        },
    )
    val_name = prepared_init.val_inputs_path.name
    ex_name = prepared_init.example_submission_path.name

    def repeated_public_val_handler(
        ctx: AgentContext, call_idx: int, _on_event: EventCallback | None
    ) -> SessionResult:
        script = f"""
from pathlib import Path
from weave.cli.client import BrokerClient

assert Path("/lab/data/val_inputs/{val_name}").is_file()
assert Path("/lab/data/val_inputs/{ex_name}").is_file()
res = BrokerClient.from_env().call(
    "exec", {{"cmd": ["ls", "/lab/data/val_inputs"], "backend": "local"}}
)
assert res["returncode"] == 0
assert {val_name!r} in res["output"]
"""
        proc = _run_in_zone2_bwrap(ctx, script)
        assert proc.returncode == 0, proc.stderr.decode("utf-8", errors="replace")
        return SessionResult(
            adapter_name="stub-pubval",
            isolation_tier=IsolationTier.TIER_A_STRICT,
            session_mode=ctx.session_mode,
            status="completed",
            turns=1,
        )

    stub = _StubSandboxAgent(
        name="stub-pubval",
        default_session_mode="episodic",
        isolation_tier=IsolationTier.TIER_A_STRICT,
        handler=repeated_public_val_handler,
    )
    daemon = LabDaemon(
        tmp_lab_paths,
        sandbox=BwrapSandbox(use_cgroups=False),
        n_bootstrap_resamples=50,
    )
    engine = CampaignEngine(daemon, adapters={"stub-pubval": stub})

    with daemon:
        prepared = daemon._resolve_prepared_splits()
        assert prepared is not None
        first_dir = daemon._resolve_public_val_inputs_dir(prepared)
        assert first_dir is not None
        dst_inputs = first_dir / prepared.val_inputs_path.name
        assert stat.S_IMODE(dst_inputs.stat().st_mode) == 0o444

        # Second call when destination is already 0o444 must succeed cleanly.
        second_dir = daemon._resolve_public_val_inputs_dir(prepared)
        assert second_dir == first_dir
        assert stat.S_IMODE(dst_inputs.stat().st_mode) == 0o444

        # Mutate source bytes and invoke a third time -> atomic replacement succeeds cleanly.
        orig_bytes = prepared.val_inputs_path.read_bytes()
        orig_mode = stat.S_IMODE(prepared.val_inputs_path.stat().st_mode)
        os.chmod(prepared.val_inputs_path, 0o644)
        try:
            prepared.val_inputs_path.write_bytes(orig_bytes + b"\x00")
            daemon._resolve_public_val_inputs_dir(prepared)
            assert dst_inputs.read_bytes() == orig_bytes + b"\x00"
            assert stat.S_IMODE(dst_inputs.stat().st_mode) == 0o444
        finally:
            prepared.val_inputs_path.write_bytes(orig_bytes)
            os.chmod(prepared.val_inputs_path, orig_mode)

        daemon._resolve_public_val_inputs_dir(prepared)
        assert dst_inputs.read_bytes() == orig_bytes

        # Also exercise repeated resolution across baseline, local exec, and 2 research episodes.
        engine.run_baseline("stub-pubval", budget_min=5, max_evals=1)
        summary = engine.run_research("stub-pubval", max_episodes=2)
        assert summary.episodes_run == 2


def test_remote_exec_download_and_relative_checkpoint_dir_map_to_work_dir(
    tmp_lab_paths: LabPaths,
    sandbox_tmp_dir: Path,
) -> None:
    _init_test_lab(
        tmp_lab_paths,
        policy_overrides={
            "allowed_backends": ["local", "colab"],
            "allowed_gpus": ["T4"],
            "max_compute_budget": 20.0,
            "reserve_budget": 2.0,
            "checkpoint_sync_interval_s": 1,
        },
    )
    mock_colab = _MockRemoteConnector(
        remote_root=sandbox_tmp_dir / "mock_remote_paths",
        extra_remote_files={
            "/content/weave/checkpoints/model.pt": b"pt-rel-payload",
            "/content/weave/checkpoints/ws_model.pt": b"pt-ws-payload",
            "/content/weave/external/extra.bin": b"extra-abs-payload",
            "/content/external/extra.bin": b"outside-abs-payload",
        },
    )

    with LabDaemon(
        tmp_lab_paths,
        connectors={"colab": mock_colab},
        sandbox=BwrapSandbox(use_cgroups=False),
        exec_poll_interval_s=0.01,
        n_bootstrap_resamples=50,
    ) as daemon:
        client = BrokerClient(daemon.broker_sock, daemon.broker_token)

        res = client.call(
            "exec",
            {
                "cmd": ["python3", "train.py"],
                "backend": "colab",
                "gpu": "T4",
                "checkpoint_dir": "rel_ckpts",
                "download": [
                    "checkpoints/model.pt",
                    "/workspace/checkpoints/ws_model.pt",
                    "/content/weave/external/extra.bin:outputs/extra.bin",
                ],
            },
        )
        assert res["state"] == "SUCCEEDED"
        assert mock_colab.submitted_jobs[-1].checkpoint_dir == "/content/weave/rel_ckpts"
        assert mock_colab.submitted_jobs[-1].cwd == "/content/weave"
        assert (tmp_lab_paths.worktree_dir / "checkpoints" / "model.pt").read_bytes() == (
            b"pt-rel-payload"
        )
        assert (tmp_lab_paths.worktree_dir / "checkpoints" / "ws_model.pt").read_bytes() == (
            b"pt-ws-payload"
        )
        assert (tmp_lab_paths.worktree_dir / "outputs" / "extra.bin").read_bytes() == (
            b"extra-abs-payload"
        )
        # CheckpointMirrorWorker resolved relative checkpoint_dir against work_dir and synced it.
        assert (tmp_lab_paths.worktree_dir / "rel_ckpts" / "weights.bin").read_bytes() == (
            b"remote-ckpt-v1"
        )

        # Reject remote paths outside remote work_dir (H5) cleanly with PathContainmentError.
        for bad_payload in (
            {
                "cmd": ["python3", "train.py"],
                "backend": "colab",
                "gpu": "T4",
                "download": ["/content/external/extra.bin:outputs/escaped.bin"],
            },
            {
                "cmd": ["python3", "train.py"],
                "backend": "colab",
                "gpu": "T4",
                "checkpoint_dir": "/content/external/ckpts",
            },
            {
                "cmd": ["python3", "train.py"],
                "backend": "colab",
                "gpu": "T4",
                "cwd": "/content/external",
            },
        ):
            with pytest.raises(BrokerClientError) as exc_h5:
                client.call("exec", bad_payload)
            assert exc_h5.value.error_type == "PathContainmentError"

        # Reject traversal and symlink destinations cleanly.
        with pytest.raises(BrokerClientError):
            client.call(
                "exec",
                {
                    "cmd": ["python3", "train.py"],
                    "backend": "colab",
                    "gpu": "T4",
                    "download": ["../outside.pt"],
                },
            )
        with pytest.raises(BrokerClientError):
            client.call(
                "exec",
                {
                    "cmd": ["python3", "train.py"],
                    "backend": "colab",
                    "gpu": "T4",
                    "download": ["/content/weave/external/extra.bin:../outside.bin"],
                },
            )
        sym_dir = tmp_lab_paths.worktree_dir / "sym_out"
        sym_dir.symlink_to(sandbox_tmp_dir)
        with pytest.raises(BrokerClientError):
            client.call(
                "exec",
                {
                    "cmd": ["python3", "train.py"],
                    "backend": "colab",
                    "gpu": "T4",
                    "download": ["/content/weave/external/extra.bin:sym_out/escaped.bin"],
                },
            )


def test_warm_worker_reuse_allowed_when_spendable_below_burn_rate_and_blocks_at_realized_cap(
    tmp_lab_paths: LabPaths,
    sandbox_tmp_dir: Path,
) -> None:
    _init_test_lab(
        tmp_lab_paths,
        policy_overrides={
            "allowed_backends": ["local", "colab"],
            "allowed_gpus": ["T4"],
            "max_compute_budget": 1.0,
            "reserve_budget": 50.0,
            "max_val_evals": 10,
        },
    )
    mock_colab = _MockRemoteConnector(
        remote_root=sandbox_tmp_dir / "mock_remote_budget",
        burn_rate=1.13,
        poll_sleep_s=0.02,
    )
    spend_trace: list[float] = []

    def warm_reuse_handler(
        ctx: AgentContext, call_idx: int, _on_event: EventCallback | None
    ) -> SessionResult:
        assert ctx.broker_sock is not None and ctx.broker_token is not None
        client = BrokerClient(ctx.broker_sock, ctx.broker_token)
        if call_idx == 1:
            r1 = client.call(
                "exec", {"cmd": ["python3", "train.py"], "backend": "colab", "gpu": "T4"}
            )
            assert r1["state"] == "SUCCEEDED"
            s1 = float(client.call("meter", {})["compute_used"])
            spend_trace.append(s1)

            # Second consecutive command on SAME warm worker must NOT hit BudgetExceededError.
            r2 = client.call(
                "exec", {"cmd": ["python3", "train.py"], "backend": "colab", "gpu": "T4"}
            )
            assert r2["state"] == "SUCCEEDED"
            s2 = float(client.call("meter", {})["compute_used"])
            spend_trace.append(s2)
        else:
            # Episode 2 starts & executes on the SAME reused warm worker.
            r3 = client.call(
                "exec", {"cmd": ["python3", "train.py"], "backend": "colab", "gpu": "T4"}
            )
            assert r3["state"] == "SUCCEEDED"
            s3 = float(client.call("meter", {})["compute_used"])
            spend_trace.append(s3)
        return SessionResult(
            adapter_name="stub-warm",
            isolation_tier=IsolationTier.TIER_A_STRICT,
            session_mode=ctx.session_mode,
            status="completed",
            turns=1,
        )

    stub = _StubSandboxAgent(
        name="stub-warm",
        default_session_mode="episodic",
        isolation_tier=IsolationTier.TIER_A_STRICT,
        handler=warm_reuse_handler,
    )
    daemon = LabDaemon(
        tmp_lab_paths,
        connectors={"colab": mock_colab},
        sandbox=BwrapSandbox(use_cgroups=False),
        exec_poll_interval_s=0.01,
        n_bootstrap_resamples=50,
    )
    engine = CampaignEngine(daemon, adapters={"stub-warm": stub})

    with daemon:
        summary = engine.run_research("stub-warm", max_episodes=2)
        assert summary.episodes_run == 2
        assert mock_colab.provision_calls == 1
        assert len(spend_trace) == 3
        assert 0.0 < spend_trace[0] < spend_trace[1] < spend_trace[2] < 1.0
        assert daemon.compute_spent() == pytest.approx(spend_trace[2])

        # Once realized spend hits max_compute_budget (1.0), exec and Episode 3 MUST block.
        live_leases = daemon.global_db.list_live_leases(lab_id=tmp_lab_paths.lab_home.name)
        assert len(live_leases) == 1
        daemon.lease_manager.touch_activity(live_leases[0].lease_id, estimated_cost=1.0)

        client = BrokerClient(daemon.broker_sock, daemon.broker_token)
        with pytest.raises(BrokerClientError, match=r"exhausted|Budget"):
            client.call(
                "exec", {"cmd": ["python3", "train.py"], "backend": "colab", "gpu": "T4"}
            )

        summary_after = engine.run_research("stub-warm", max_episodes=1)
        assert summary_after.episodes_run == 0
        assert summary_after.stop_reason == "max_compute_budget"
        assert stub.calls == 2


def test_preempted_remote_exec_terminates_lease_preserving_mirror_and_cancel_finalizes_on_error(
    tmp_lab_paths: LabPaths,
    sandbox_tmp_dir: Path,
) -> None:
    _init_test_lab(
        tmp_lab_paths,
        policy_overrides={
            "allowed_backends": ["local", "colab"],
            "allowed_gpus": ["T4"],
            "max_compute_budget": 20.0,
            "reserve_budget": 2.0,
            "checkpoint_sync_interval_s": 1,
        },
    )
    preempt_trigger = threading.Event()
    mock_preempt = _MockRemoteConnector(
        remote_root=sandbox_tmp_dir / "mock_remote_preempt",
        preempt_when_set=preempt_trigger,
        fail_tail_on_preempt=True,
    )

    with LabDaemon(
        tmp_lab_paths,
        connectors={"colab": mock_preempt},
        sandbox=BwrapSandbox(use_cgroups=False),
        exec_poll_interval_s=0.02,
        n_bootstrap_resamples=50,
    ) as daemon:
        client = BrokerClient(daemon.broker_sock, daemon.broker_token)
        result_box: dict[str, Any] = {}

        def _run_sync_exec() -> None:
            result_box["res"] = client.call(
                "exec",
                {
                    "cmd": ["python3", "train.py"],
                    "backend": "colab",
                    "gpu": "T4",
                    "checkpoint_dir": "preempt_ckpts",
                },
            )

        exec_thread = threading.Thread(target=_run_sync_exec, daemon=True)
        exec_thread.start()

        # Wait deterministically for CheckpointMirrorWorker to complete its initial verified mirror
        # before triggering VM preemption.
        deadline = time.monotonic() + 5.0
        mirrors = []
        while time.monotonic() < deadline:
            mirrors = daemon.db.list_checkpoint_mirrors()
            if mirrors:
                break
            time.sleep(0.02)
        assert len(mirrors) >= 1, "Expected CheckpointMirrorWorker initial mirror before preemption"

        preempt_trigger.set()
        exec_thread.join(timeout=5.0)
        assert not exec_thread.is_alive()
        res = result_box["res"]
        assert res["state"] == "PREEMPTED"
        lease_id = str(res["lease_id"])
        job_id = str(res["job_id"])

        lease_rec = daemon.global_db.get_lease(lease_id)
        assert lease_rec is not None
        assert lease_rec.state == LeaseState.PREEMPTED
        assert daemon.global_db.list_live_leases(lab_id=tmp_lab_paths.lab_home.name) == []

        # Mirror captured before preemption remains intact and verified on host.
        job_mirrors = daemon.db.list_checkpoint_mirrors(job_id=job_id)
        assert len(job_mirrors) >= 1
        assert job_mirrors[-1].verified is True
        assert (tmp_lab_paths.worktree_dir / "preempt_ckpts" / "weights.bin").read_bytes() == (
            b"remote-ckpt-v1"
        )

    # Part B: `_handle_exec_cancel` MUST finalize job even if `clean_remote_pgids()` raises.
    cancel_paths = LabPaths.for_lab("cancel-fin", weave_home=tmp_lab_paths.lab_home.parent.parent)
    _init_test_lab(
        cancel_paths,
        policy_overrides={
            "allowed_backends": ["local", "colab"],
            "allowed_gpus": ["T4"],
            "max_compute_budget": 20.0,
            "reserve_budget": 2.0,
        },
    )
    mock_cancel = _MockRemoteConnector(
        remote_root=sandbox_tmp_dir / "mock_remote_cancel_err",
        raise_on_clean_pgids=True,
    )
    with LabDaemon(
        cancel_paths,
        connectors={"colab": mock_cancel},
        sandbox=BwrapSandbox(use_cgroups=False),
        n_bootstrap_resamples=50,
    ) as daemon_c:
        client_c = BrokerClient(daemon_c.broker_sock, daemon_c.broker_token)
        det = client_c.call(
            "exec",
            {
                "cmd": ["python3", "train.py"],
                "backend": "colab",
                "gpu": "T4",
                "detach": True,
            },
        )
        job_id = str(det["job_id"])
        lease_id = str(det["lease_id"])
        assert daemon_c.lease_manager._has_running_jobs(lease_id) is True

        with pytest.raises(ConnectorError, match="Simulated remote cleanup failure"):
            daemon_c._handle_exec_cancel({"job_id": job_id})

        tracked = daemon_c._jobs[job_id]
        assert tracked.finalized is True
        assert tracked.cancelled is True
        assert daemon_c.lease_manager._has_running_jobs(lease_id) is False
        cancel_lease = daemon_c.global_db.get_lease(lease_id)
        assert cancel_lease is not None
        assert cancel_lease.state == LeaseState.IDLE


def test_final_review_engine_c1_c4_i1_i8_i9_i10_i11_i15(
    tmp_lab_paths: LabPaths,
    sandbox_tmp_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from concurrent.futures import ThreadPoolExecutor

    import httpx

    from weave.agents.cli_harnesses import AgyAdapter, ClaudeCodeAdapter
    from weave.agents.freehand_api import FreehandApiAdapter
    from weave.agents.providers import ProviderResponse, UsageTokens
    from weave.connectors.local import LocalConnector

    weave_home = tmp_lab_paths.lab_home.parent.parent

    # ---- Part A: C1 (1x compute spend + monotonic warm cost), I1 (concurrent status stage_out),
    #              I8 (local+--gpu rejected), I10 (sync_interval_min honored & validated) ----
    _init_test_lab(
        tmp_lab_paths,
        policy_overrides={
            "allowed_backends": ["local", "colab"],
            "allowed_gpus": ["T4"],
            "max_compute_budget": 50.0,
            "reserve_budget": 5.0,
            "checkpoint_sync_interval_s": 600,
        },
    )

    stage_out_calls: list[str] = []
    stage_out_gate = threading.Event()
    stage_out_entered = threading.Event()

    class _SlowStageOutRemote(_MockRemoteConnector):
        def submit(self, handle: WorkerHandle, job: JobSpec) -> JobRef:
            if any("predict.py" in tok for tok in job.cmd):
                mapped = [
                    str(self._local_for(tok)) if tok.startswith("/content/") else tok
                    for tok in job.cmd
                ]
                mapped[0] = sys.executable
                proc = subprocess.run(
                    mapped,
                    cwd=str(self._local_for(job.cwd)),
                    capture_output=True,
                    check=False,
                )
                assert proc.returncode == 0, proc.stderr.decode("utf-8", errors="replace")
            return super().submit(handle, job)

        def stage_out(self, handle: WorkerHandle, remote_src: str, local_dst: Path) -> Any:
            stage_out_calls.append(remote_src)
            if remote_src.endswith("race_out.txt"):
                stage_out_entered.set()
                stage_out_gate.wait(timeout=3.0)
            return super().stage_out(handle, remote_src, local_dst)

    mock_remote = _SlowStageOutRemote(
        remote_root=sandbox_tmp_dir / "mock_remote_final",
        burn_rate=2.0,
        poll_sleep_s=0.01,
        extra_remote_files={"/content/weave/race_out.txt": b"hello-race"},
    )
    ckpt_dir = tmp_lab_paths.worktree_dir / "checkpoints" / "m_warm"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    (ckpt_dir / "checkpoint.json").write_text(
        json.dumps({"slope": 3.0, "bias": -1.0}), encoding="utf-8"
    )

    with LabDaemon(
        tmp_lab_paths,
        connectors={"colab": mock_remote},
        sandbox=BwrapSandbox(use_cgroups=False),
        exec_poll_interval_s=0.01,
        n_bootstrap_resamples=20,
    ) as daemon:
        # I8: backend='local' with gpu is rejected with ValueError.
        with pytest.raises(ValueError, match="--gpu"):
            daemon.handle_eval({"backend": "local", "gpu": "T4"})

        # I10: invalid sync_interval_min rejected with ValueError.
        with pytest.raises(ValueError, match="sync_interval_min"):
            daemon.handle_exec(
                {
                    "cmd": ["python3", "train.py"],
                    "backend": "colab",
                    "gpu": "T4",
                    "sync_interval_min": 0,
                }
            )

        # I10: valid sync_interval_min overrides mirror interval_s.
        det_sync = daemon.handle_exec(
            {
                "cmd": ["python3", "train.py"],
                "backend": "colab",
                "gpu": "T4",
                "detach": True,
                "checkpoint_dir": "ckpts_sync",
                "sync_interval_min": 0.05,
            }
        )
        sync_job = daemon._jobs[str(det_sync["job_id"])]
        assert sync_job.mirror_worker is not None
        assert sync_job.mirror_worker.interval_s == pytest.approx(3.0)
        daemon.handle_exec({"action": "cancel", "job_id": str(det_sync["job_id"])})

        # I1: Concurrent `exec status` on completed detached job executes `stage_out` ONCE.
        det_race = daemon.handle_exec(
            {
                "cmd": [
                    "python3",
                    "-c",
                    "from pathlib import Path; Path('race_out.txt').write_text('hello-race')",
                ],
                "backend": "colab",
                "gpu": "T4",
                "detach": True,
                "download": ["race_out.txt"],
            }
        )
        race_job_id = str(det_race["job_id"])
        # Wait until mock job finishes before triggering concurrent status polls.
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            if mock_remote.poll(daemon._jobs[race_job_id].ref).state == JobState.SUCCEEDED:
                break
            time.sleep(0.01)

        stage_out_calls.clear()
        with ThreadPoolExecutor(max_workers=2) as pool:
            f1 = pool.submit(daemon.handle_exec, {"action": "status", "job_id": race_job_id})
            assert stage_out_entered.wait(timeout=3.0)
            f2 = pool.submit(daemon.handle_exec, {"action": "status", "job_id": race_job_id})
            time.sleep(0.05)
            stage_out_gate.set()
            r1 = f1.result(timeout=5.0)
            r2 = f2.result(timeout=5.0)
        assert r1["state"] == "SUCCEEDED" and r2["state"] == "SUCCEEDED"
        assert stage_out_calls.count(
            f"{daemon._jobs[race_job_id].handle.work_dir}/race_out.txt"
        ) == 1
        assert (tmp_lab_paths.worktree_dir / "race_out.txt").read_text(
            encoding="utf-8"
        ) == "hello-race"

        # C1: Set warm lease cost high (3.5), run warm remote eval -> lease cost stays >= 3.5
        #     and daemon.compute_spent() counts spend 1x (not 2x).
        warm_lease_id = str(det_race["lease_id"])
        daemon.lease_manager.touch_activity(warm_lease_id, estimated_cost=3.5)
        eval_res = daemon.handle_eval(
            {
                "phase": "research",
                "checkpoint": "checkpoints/m_warm",
                "backend": "colab",
                "gpu": "T4",
            }
        )
        assert eval_res["lease_id"] == warm_lease_id
        assert daemon.db.total_unleased_compute_cost() == pytest.approx(0.0)
        warm_after = daemon.global_db.get_lease(warm_lease_id)
        assert warm_after is not None and warm_after.estimated_cost >= 3.5
        assert daemon.compute_spent() == pytest.approx(
            daemon.global_db.cross_lab_estimated_cost(lab_id=daemon.policy.lab_id)
        )

    # ---- Part B: I9 (API cost telemetry) + I11 (episodic consecutive_noop_episodes) ----
    noop_paths = LabPaths.for_lab("noop-and-cost-lab", weave_home=weave_home)
    _init_test_lab(noop_paths)

    class _CostingLLM:
        def complete_with_trace(
            self, messages: Any, *, system_prompt: str, tools: Any
        ) -> Any:
            return (
                ProviderResponse(
                    assistant_blocks=[{"type": "text", "text": "Done turn."}],
                    tool_calls=[],
                    usage_tokens=UsageTokens(
                        input_tokens=100, cached_input_tokens=20, output_tokens=30
                    ),
                    cost_usd=0.042,
                ),
                {"messages": len(messages)},
                {"ok": True},
            )

    def _noop_completed_handler(
        ctx: AgentContext, _call_idx: int, _on_event: EventCallback | None
    ) -> SessionResult:
        return SessionResult(
            adapter_name="stub-noop",
            isolation_tier=IsolationTier.TIER_A_STRICT,
            session_mode=ctx.session_mode,
            status="completed",
            turns=1,
            final_text="did nothing",
        )

    noop_stub = _StubSandboxAgent(
        name="stub-noop",
        default_session_mode="episodic",
        isolation_tier=IsolationTier.TIER_A_STRICT,
        handler=_noop_completed_handler,
    )
    with LabDaemon(
        noop_paths,
        sandbox=BwrapSandbox(use_cgroups=False),
        n_bootstrap_resamples=20,
    ) as daemon_b:
        engine_b = CampaignEngine(
            daemon_b,
            adapters={"freehand_api": FreehandApiAdapter(), "stub-noop": noop_stub},
        )
        # I9: FreehandApiAdapter cost flows into LabDaemon meter snapshot and LabDB turns.
        sum_cost = engine_b.run_research(
            "freehand_api", session_mode="continuous", llm_client=_CostingLLM()
        )
        assert sum_cost.api_cost_usd == pytest.approx(0.042)
        meter = daemon_b.build_meter_snapshot()
        assert meter.api_cost_usd == pytest.approx(0.042)
        turns = daemon_b.db.list_turns(event_type="assistant_turn")
        assert len(turns) == 1
        assert turns[0].data["api_cost_usd"] == pytest.approx(0.042)

        # I11: 3 consecutive completed no-op episodes trigger circuit breaker before max_episodes.
        sum_noop = engine_b.run_research("stub-noop", session_mode="episodic", max_episodes=10)
        assert sum_noop.episodes_run == 3
        assert sum_noop.stop_reason == "consecutive_noop_episodes"
        assert noop_stub.calls == 3

    # ---- Part C: C4 (Anthropic & Gemini HostLlmRelay provider inference + auth headers) ----
    seen_headers: list[dict[str, str]] = []

    def _capture_handler(request: httpx.Request) -> httpx.Response:
        seen_headers.append(dict(request.headers))
        return httpx.Response(200, json={"ok": True})

    for adapter_obj, env_var, env_val, expected_hdr, test_path in (
        (
            ClaudeCodeAdapter(use_llm_relay=True),
            "ANTHROPIC_API_KEY",
            "sk-ant-host-secret",
            "x-api-key",
            "/v1/messages",
        ),
        (
            AgyAdapter(),
            "GEMINI_API_KEY",
            "gm-host-secret",
            "x-goog-api-key",
            "/v1beta/models/gemini-2.5-pro:generateContent",
        ),
    ):
        relay_paths = LabPaths.for_lab(f"relay-{adapter_obj.name}", weave_home=weave_home)
        _init_test_lab(relay_paths)
        monkeypatch.setenv(env_var, env_val)
        with LabDaemon(
            relay_paths,
            sandbox=BwrapSandbox(use_cgroups=False),
            n_bootstrap_resamples=20,
        ) as daemon_r:
            engine_r = CampaignEngine(daemon_r)
            engine_r._maybe_ensure_llm_relay(
                adapter_obj,
                {"use_llm_relay": True, "api_base": "https://mock.upstream.test"},
            )
            relay = daemon_r._llm_relay
            assert relay is not None and relay.is_running
            assert relay._auth_header_name == expected_hdr
            assert relay._auth_header_value == env_val
            assert "Bearer" not in relay._auth_header_value

            # Also verify live UDS HTTP forwarding injects exact header without Bearer!
            relay.stop_in_thread()
            relay._transport = httpx.MockTransport(_capture_handler)
            relay.start_in_thread()
            seen_headers.clear()
            transport = httpx.HTTPTransport(uds=str(daemon_r.llm_relay_sock))
            with httpx.Client(transport=transport, base_url="http://relay.local") as client:
                resp = client.post(
                    test_path,
                    json={"ping": True},
                    headers={"Authorization": "Bearer dummy-client-token"},
                )
            assert resp.status_code == 200
            assert len(seen_headers) == 1
            assert seen_headers[0].get(expected_hdr) == env_val
            assert "authorization" not in seen_headers[0]

    # ---- Part D: I15 (OFFLINE mode never passes egress_sock to LocalConnector / AgentContext) ----
    off_paths = LabPaths.for_lab("offline-lab", weave_home=weave_home)
    _init_test_lab(off_paths, policy_overrides={"egress_profile": EgressProfile.OFFLINE})
    with LabDaemon(
        off_paths,
        sandbox=BwrapSandbox(use_cgroups=False),
        n_bootstrap_resamples=20,
    ) as daemon_off:
        local_conn = daemon_off._connectors["local"]
        assert isinstance(local_conn, LocalConnector)
        assert local_conn._egress_sock is None

        engine_off = CampaignEngine(daemon_off)
        ctx_off = engine_off._build_agent_context(
            adapter=noop_stub,
            session_mode="episodic",
            phase="research",
            episode_id=1,
            host_state_dir=off_paths.lab_home / "agent_state" / "offline_check",
            context_overrides={},
        )
        assert ctx_off.egress_sock is None
        spec_off = build_zone2_sandbox_spec(
            ctx_off,
            [
                sys.executable,
                "-c",
                "from pathlib import Path; assert not Path('/run/weave/egress.sock').exists()",
            ],
        )
        assert spec_off.egress_sock is None
        run_off = daemon_off.sandbox.run(spec_off, timeout_s=15.0)
        assert run_off.returncode == 0, run_off.stderr.decode("utf-8", errors="replace")


def test_status_exposes_allow_high_burn_and_exec_eval_normalize_gpu_and_reuse_warm_worker(
    tmp_lab_paths: LabPaths,
    sandbox_tmp_dir: Path,
) -> None:
    """Verify discoverability in status/docs, case-insensitive GPU reuse, and warm eval budget."""
    from io import StringIO

    from rich.console import Console

    from weave.cli.reporting import build_lab_status_payload, render_status_panel

    _init_test_lab(
        tmp_lab_paths,
        policy_overrides={
            "allowed_backends": ["local", "colab"],
            "allowed_gpus": ["t4", "t4+hm"],
            "allow_high_burn": False,
            "max_compute_budget": 10.0,
            "reserve_budget": 2.0,
        },
    )
    mock_colab = _MockRemoteConnector(
        remote_root=sandbox_tmp_dir / "mock_remote_case_fs",
        burn_rate=1.27,
    )

    # Host-side status payload & rendered panel expose allow_high_burn + canonical allowed_gpus.
    host_status = build_lab_status_payload(tmp_lab_paths)
    assert host_status["allowed_gpus"] == ["T4", "T4+HM"]
    assert host_status["allow_high_burn"] is False

    buf = StringIO()
    render_status_panel(Console(file=buf, force_terminal=False, width=120), host_status)
    rendered = buf.getvalue()
    assert "Compute Policy" in rendered
    assert "T4, T4+HM" in rendered
    assert "allow_high_burn=no" in rendered

    daemon = LabDaemon(
        tmp_lab_paths,
        connectors={"colab": mock_colab},
        sandbox=BwrapSandbox(use_cgroups=False),
        n_bootstrap_resamples=30,
    )
    with daemon:
        client = BrokerClient(daemon.broker_sock, daemon.broker_token)

        # Sandboxed `weave status` exposes allow_high_burn alongside allowed_backends/allowed_gpus.
        st = client.call("status", {})
        assert st["allowed_backends"] == ["local", "colab"]
        assert st["allowed_gpus"] == ["T4", "T4+HM"]
        assert st["allow_high_burn"] is False

        # Mixed-case `--gpu t4+hm` then `--gpu T4+HM` reuses the exact same warm lease.
        r1 = client.call(
            "exec",
            {"cmd": ["python3", "-c", "print('ok1')"], "backend": "colab", "gpu": "t4+hm"},
        )
        r2 = client.call(
            "exec",
            {"cmd": ["python3", "-c", "print('ok2')"], "backend": "colab", "gpu": "T4+HM"},
        )
        assert r1["lease_id"] == r2["lease_id"]
        assert r1["gpu_shape"] == "T4+HM"
        assert r2["gpu_shape"] == "T4+HM"
        assert len(mock_colab.terminated_leases) == 0

        # When warm T4+HM lease is active, budget check for eval with gpu=None treats it as
        # warm reuse (match_any_gpu=True) rather than rejecting as budget-exhausted.
        assert not daemon.is_compute_budget_exhausted(
            backend="colab",
            gpu=None,
            allow_warm_reuse=True,
            match_any_gpu=True,
        )
        assert not daemon.is_compute_budget_exhausted(
            backend="colab",
            gpu="t4+hm",
            allow_warm_reuse=True,
        )

    # Verify /lab/compute docs document +hm shapes and remote eval reuse.
    docs_dir = daemon._resolve_compute_docs_dir()
    assert docs_dir is not None
    readme_txt = (docs_dir / "README.md").read_text(encoding="utf-8")
    colab_txt = (docs_dir / "colab.md").read_text(encoding="utf-8")
    assert "T4+hm" in readme_txt and "allow_high_burn" in readme_txt
    assert "A100+hm" in colab_txt and "T4+hm" in colab_txt and "CPU+hm" in colab_txt


def test_m4_freehand_api_keys_ro_docs_gemini_relay_sandbox_sif_metadata_anchor_and_dirty_noop(
    tmp_lab_paths: LabPaths,
    sandbox_tmp_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify M4 C6, H7, H16, H17, C3 anchor_root, M2 Gemini relay, and M7 dirty-exit rollback."""
    from concurrent.futures import ThreadPoolExecutor

    import httpx

    import weave as weave_pkg
    from weave.agents.cli_harnesses import AgyAdapter, _collect_readable_lab_dirs
    from weave.agents.freehand_api import FreehandApiAdapter

    weave_home = tmp_lab_paths.lab_home.parent.parent

    # 1. C6 (`freehand_api` env key resolution) & H7 (`ro_docs/` staging under lock)
    _init_test_lab(tmp_lab_paths)
    for var in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY"):
        monkeypatch.delenv(var, raising=False)

    with LabDaemon(
        tmp_lab_paths,
        sandbox=BwrapSandbox(use_cgroups=False),
        n_bootstrap_resamples=20,
    ) as daemon:
        engine = CampaignEngine(daemon)
        freehand = FreehandApiAdapter()
        state_dir = tmp_lab_paths.lab_home / "agent_state" / "m4_c6"

        # Missing keys on non-loopback / default api_base fail fast with actionable ValueError.
        for prov, expected_env in (
            ("openai", "OPENAI_API_KEY"),
            ("responses", "OPENAI_API_KEY"),
            ("chat_completions", "OPENAI_API_KEY"),
            ("anthropic", "ANTHROPIC_API_KEY"),
            ("gemini", "GEMINI_API_KEY"),
            ("vertex", "GEMINI_API_KEY"),
        ):
            with pytest.raises(ValueError, match=expected_env):
                engine._build_agent_context(
                    adapter=freehand,
                    session_mode="continuous",
                    phase="research",
                    episode_id=1,
                    host_state_dir=state_dir,
                    context_overrides={"provider": prov},
                )

        # Loopback api_base skips fail-fast; custom llm_client also skips fail-fast.
        for loopback_url in (
            "http://127.0.0.1:8080/v1",
            "http://localhost:8080/v1",
            "http://[::1]:8080/v1",
        ):
            ctx_lb = engine._build_agent_context(
                adapter=freehand,
                session_mode="continuous",
                phase="research",
                episode_id=1,
                host_state_dir=state_dir,
                context_overrides={"provider": "openai", "api_base": loopback_url},
            )
            assert ctx_lb.api_key is None

        ctx_mock = engine._build_agent_context(
            adapter=freehand,
            session_mode="continuous",
            phase="research",
            episode_id=1,
            host_state_dir=state_dir,
            context_overrides={"provider": "openai", "llm_client": object()},
        )
        assert ctx_mock.api_key is None

        # Resolves host env keys into AgentContext.api_key (Zone 1 only).
        monkeypatch.setenv("OPENAI_API_KEY", "sk-m4-openai")
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-m4-anth")
        monkeypatch.setenv("GOOGLE_API_KEY", "sk-m4-google-fallback")
        assert (
            engine._build_agent_context(
                adapter=freehand,
                session_mode="continuous",
                phase="research",
                episode_id=1,
                host_state_dir=state_dir,
                context_overrides={"provider": "chat_completions"},
            ).api_key
            == "sk-m4-openai"
        )
        assert (
            engine._build_agent_context(
                adapter=freehand,
                session_mode="continuous",
                phase="research",
                episode_id=1,
                host_state_dir=state_dir,
                context_overrides={"provider": "anthropic"},
            ).api_key
            == "sk-m4-anth"
        )
        assert (
            engine._build_agent_context(
                adapter=freehand,
                session_mode="continuous",
                phase="research",
                episode_id=1,
                host_state_dir=state_dir,
                context_overrides={"provider": "gemini"},
            ).api_key
            == "sk-m4-google-fallback"
        )
        monkeypatch.setenv("GEMINI_API_KEY", "sk-m4-gemini-primary")
        assert (
            engine._build_agent_context(
                adapter=freehand,
                session_mode="continuous",
                phase="research",
                episode_id=1,
                host_state_dir=state_dir,
                context_overrides={"provider": "vertex"},
            ).api_key
            == "sk-m4-gemini-primary"
        )

        # H7: Concurrent & repeated ro_docs staging creates 0o555/0o444 dirs without PermissionError
        #     and never exposes src/weave/* via AgyAdapter `--add-dir`.
        def _build_ro(_idx: int) -> AgentContext:
            return engine._build_agent_context(
                adapter=AgyAdapter(),
                session_mode="episodic",
                phase="research",
                episode_id=1,
                host_state_dir=state_dir,
                context_overrides={},
            )

        with ThreadPoolExecutor(max_workers=4) as pool:
            ctxs = list(pool.map(_build_ro, range(4)))

        ro_docs = tmp_lab_paths.lab_home / "ro_docs"
        ro_task = ro_docs / "task"
        ro_compute = ro_docs / "compute"
        assert stat.S_IMODE(ro_docs.stat().st_mode) == 0o555
        assert stat.S_IMODE(ro_task.stat().st_mode) == 0o555
        assert stat.S_IMODE(ro_compute.stat().st_mode) == 0o555
        assert stat.S_IMODE((ro_task / "brief.md").stat().st_mode) == 0o444
        assert stat.S_IMODE((ro_compute / "README.md").stat().st_mode) == 0o444

        weave_pkg_dir = Path(weave_pkg.__file__).resolve().parent
        readable_agy = _collect_readable_lab_dirs(ctxs[0])
        assert ro_task.resolve() in readable_agy
        assert ro_compute.resolve() in readable_agy
        assert not any(
            d == weave_pkg_dir or d.is_relative_to(weave_pkg_dir) for d in readable_agy
        )

        # M2: Gemini relay paths are tightened to /v1beta/models/ and /v1/models/.
        engine._maybe_ensure_llm_relay(
            AgyAdapter(),
            {"use_llm_relay": True, "api_base": "https://mock.gemini.test"},
        )
        relay = daemon._llm_relay
        assert relay is not None
        relay.stop_in_thread()
        relay._transport = httpx.MockTransport(lambda _req: httpx.Response(200, json={"ok": True}))
        relay.start_in_thread()
        transport = httpx.HTTPTransport(uds=str(daemon.llm_relay_sock))
        with httpx.Client(transport=transport, base_url="http://relay.local") as hclient:
            ok_r = hclient.post("/v1beta/models/gemini-2.5-pro:generateContent", json={})
            bad_r = hclient.post("/v1beta/files", json={})
        assert ok_r.status_code == 200
        assert bad_r.status_code == 403

    # 2. H16 (`sandbox_sif` / `WEAVE_SANDBOX_SIF` wiring) + H17 (`control_sock`/`lab_home` metadata)
    #    + C3 (`anchor_root` forwarded on stage_out & create_checkpoint_mirror_worker)
    sif_paths = LabPaths.for_lab("m4-sif-meta", weave_home=weave_home)
    _init_test_lab(
        sif_paths,
        policy_overrides={
            "allowed_backends": ["local", "colab"],
            "allowed_gpus": ["T4"],
            "max_compute_budget": 10.0,
        },
    )
    fake_sif = sandbox_tmp_dir / "custom.sif"
    fake_sif.write_bytes(b"sif")
    seen_sif_args: list[Path | None] = []
    stub_bwrap = BwrapSandbox(use_cgroups=False)

    def _spy_select(preferred: str = "auto", *, sif_path: Path | None = None) -> Any:
        seen_sif_args.append(sif_path)
        return stub_bwrap

    monkeypatch.setattr("weave.lab.engine.select_sandbox_backend", _spy_select)
    monkeypatch.setenv("WEAVE_SANDBOX_SIF", str(fake_sif))

    anchor_seen: dict[str, list[Path | None]] = {"stage_out": [], "mirror": []}

    class _AnchorSpyRemote(_MockRemoteConnector):
        def stage_out(
            self,
            handle: WorkerHandle,
            remote_src: str,
            local_dst: Path,
            *,
            anchor_root: Path | None = None,
        ) -> Any:
            anchor_seen["stage_out"].append(anchor_root)
            return super().stage_out(handle, remote_src, local_dst)

        def create_checkpoint_mirror_worker(
            self,
            handle: WorkerHandle,
            remote_checkpoint_dir: str,
            local_target_dir: Path,
            mirror_archive_dir: Path,
            *,
            anchor_root: Path | None = None,
            **kwargs: Any,
        ) -> Any:
            anchor_seen["mirror"].append(anchor_root)
            from weave.connectors.sync import CheckpointMirrorWorker

            return CheckpointMirrorWorker(
                interval_s=float(kwargs.get("interval_s") or 1.0),
                remote_probe_fn=lambda: self.probe_remote_checkpoints(
                    handle, remote_checkpoint_dir
                ),
                pull_fn=lambda sdir: super(_AnchorSpyRemote, self).stage_out(
                    handle, remote_checkpoint_dir, sdir
                ),
                local_target_dir=local_target_dir,
                mirror_archive_dir=mirror_archive_dir,
                keep_last=int(kwargs.get("keep_last") or 2),
                on_mirror=kwargs.get("on_mirror"),
                lab_id=str(kwargs.get("lab_id") or "default"),
                job_id=str(kwargs.get("job_id") or "job"),
                lease_id=handle.lease_id,
                remote_path=remote_checkpoint_dir,
                anchor_root=anchor_root,
            )

    anchor_conn = _AnchorSpyRemote(
        remote_root=sandbox_tmp_dir / "mock_anchor_spy",
        extra_remote_files={"/content/weave/out.txt": b"anchored-ok"},
    )
    with LabDaemon(
        sif_paths,
        connectors={"colab": anchor_conn},
        exec_poll_interval_s=0.01,
        n_bootstrap_resamples=20,
    ) as daemon_sif:
        assert seen_sif_args == [fake_sif]
        exec_r = daemon_sif.handle_exec(
            {
                "cmd": ["python3", "train.py"],
                "backend": "colab",
                "gpu": "T4",
                "checkpoint_dir": "ckpts",
                "download": ["out.txt"],
            }
        )
        assert exec_r["state"] == "SUCCEEDED"
        lease_rec = daemon_sif.global_db.get_lease(str(exec_r["lease_id"]))
        assert lease_rec is not None
        assert lease_rec.metadata.get("control_sock") == str(daemon_sif.control_sock)
        assert lease_rec.metadata.get("lab_home") == str(sif_paths.lab_home)
        assert anchor_seen["stage_out"] == [sif_paths.worktree_dir]
        assert anchor_seen["mirror"] == [sif_paths.worktree_dir]

    # 3. M7: Episodic dirty-exit rollback runs BEFORE workspace_changed check -> triggers noop stop.
    dirty_paths = LabPaths.for_lab("m4-dirty-noop", weave_home=weave_home)
    _init_test_lab(dirty_paths)

    def _dirty_crash_handler(
        ctx: AgentContext, _call_idx: int, _on_event: EventCallback | None
    ) -> SessionResult:
        (ctx.worktree_dir / "train.py").write_text("# dirty uncommitted edit\n", encoding="utf-8")
        return SessionResult(
            adapter_name="stub-dirty",
            isolation_tier=IsolationTier.TIER_A_STRICT,
            session_mode=ctx.session_mode,
            status="completed",
            turns=1,
        )

    dirty_stub = _StubSandboxAgent(
        name="stub-dirty",
        default_session_mode="episodic",
        isolation_tier=IsolationTier.TIER_A_STRICT,
        handler=_dirty_crash_handler,
    )
    with LabDaemon(
        dirty_paths,
        sandbox=BwrapSandbox(use_cgroups=False),
        n_bootstrap_resamples=20,
    ) as daemon_dirty:
        eng_dirty = CampaignEngine(daemon_dirty, adapters={"stub-dirty": dirty_stub})
        sum_dirty = eng_dirty.run_research("stub-dirty", session_mode="episodic", max_episodes=10)
        assert sum_dirty.episodes_run == 3
        assert sum_dirty.stop_reason == "consecutive_noop_episodes"
        assert "print('starter train')" in (dirty_paths.worktree_dir / "train.py").read_text(
            encoding="utf-8"
        )


def test_daemon_fails_closed_when_sanitized_ledger_deleted_or_dangling_symlink(
    sandbox_tmp_dir: Path,
) -> None:
    """H12: Deleted or dangling-symlink sanitized_ledger.jsonl fails closed in verify & start."""
    weave_home = sandbox_tmp_dir / ".weave_h12"
    for mode in (FeedbackMode.LADDER, FeedbackMode.THRESHOLDOUT):
        paths = LabPaths.for_lab(f"h12-{mode.value}", weave_home=weave_home)
        _init_test_lab(
            paths,
            policy_overrides={
                "feedback_mode": mode,
                "max_val_evals": 4,
            },
        )
        ckpt_dir = paths.worktree_dir / "checkpoints" / "m_h12"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        (ckpt_dir / "checkpoint.json").write_text(
            json.dumps({"slope": 3.0, "bias": -1.0}), encoding="utf-8"
        )

        # Record one eval so lab.db and sanitized_ledger.jsonl both have entries.
        with LabDaemon(
            paths,
            sandbox=BwrapSandbox(use_cgroups=False),
            n_bootstrap_resamples=20,
        ) as daemon:
            eval_params: dict[str, Any] = {
                "phase": "research",
                "checkpoint": "checkpoints/m_h12",
            }
            if mode == FeedbackMode.THRESHOLDOUT:
                eval_params["oof_score"] = 0.9
            daemon.handle_eval(eval_params)
            assert paths.sanitized_ledger_path.is_file()
            assert daemon.db.count_evals() == 1

            # 1. Deleting sanitized_ledger.jsonl while daemon is live fails verify_integrity().
            paths.sanitized_ledger_path.unlink()
            with pytest.raises(ValueError, match="Corrupted sanitized ledger"):
                daemon.verify_integrity()

        # 2. Restarting LabDaemon with missing sanitized_ledger.jsonl fails closed before
        #    refresh_ro_mirror() and does NOT recreate a 0-byte sanitized_ledger.jsonl!
        assert not paths.sanitized_ledger_path.exists()
        with pytest.raises(ValueError, match="Corrupted sanitized ledger"):
            LabDaemon(
                paths,
                sandbox=BwrapSandbox(use_cgroups=False),
                n_bootstrap_resamples=20,
            ).start()
        assert not paths.sanitized_ledger_path.exists()
        assert not os.path.islink(paths.sanitized_ledger_path)

        # 3. Dangling symlink at sanitized_ledger.jsonl also fails closed on start().
        paths.sanitized_ledger_path.symlink_to(sandbox_tmp_dir / "nonexistent_target.jsonl")
        with pytest.raises(ValueError, match="Corrupted sanitized ledger"):
            LabDaemon(
                paths,
                sandbox=BwrapSandbox(use_cgroups=False),
                n_bootstrap_resamples=20,
            ).start()
        assert os.path.islink(paths.sanitized_ledger_path)


