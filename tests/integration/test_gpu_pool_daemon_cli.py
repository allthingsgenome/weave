"""Integration tests for M2: GPU pool & min-vram CLI, LabDaemon, BlindedGrader, and status."""

from __future__ import annotations

import asyncio
import json
import stat
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from io import StringIO
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from rich.console import Console
from typer.testing import CliRunner

from weave.cli import app as cli_app_mod
from weave.cli.app import app
from weave.cli.client import BrokerClient, BrokerClientError
from weave.cli.reporting import build_lab_status_payload, render_status_panel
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
from weave.lab.broker import BrokerHandler, LabBrokerServer
from weave.lab.db import LabDB
from weave.lab.engine import LabDaemon
from weave.lab.grader import EvalRequest
from weave.lab.leases import LeaseManager
from weave.lab.ledger import LedgerStore
from weave.lab.workspace import WorkspaceManager
from weave.paths import LabPaths, hash_directory_tree
from weave.sandbox import BwrapSandbox
from weave.tasks.base import DatasetBundle, PreparedSplitFiles
from weave.tasks.seq2function import TASK
from weave.types import (
    COLAB_GPU_CATALOG,
    CampaignPolicy,
    CapacityWaitStatus,
    EgressProfile,
    EvalIsolationMode,
    FeedbackMode,
    ResourceSpec,
)

RUNNER = CliRunner()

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
    else:
        slope = 3.0
        bias = -1.0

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


def _init_pool_lab(
    paths: LabPaths,
    *,
    policy_overrides: dict[str, Any] | None = None,
    include_ood: bool = False,
) -> tuple[CampaignPolicy, PreparedSplitFiles]:
    paths.ensure_dirs(create_worktree=False)
    policy_kwargs: dict[str, Any] = {
        "lab_id": paths.lab_home.name,
        "task_name": "seq2function",
        "primary_metric": "fragment_all.pearson_r",
        "higher_is_better": True,
        "allowed_backends": ["local", "colab"],
        "allowed_gpus": ["T4", "T4+HM", "L4", "A100", "A100+HM", "G4", "H100"],
        "allow_high_burn": True,
        "max_compute_budget": 100.0,
        "reserve_budget": 5.0,
        "max_val_evals": 10,
        "baseline_max_evals": 3,
        "feedback_mode": FeedbackMode.FULL,
        "eval_isolation_mode": EvalIsolationMode.STRICT_BLIND,
        "egress_profile": EgressProfile.PACKAGES_LITERATURE,
        "rc_consistency_enabled": False,
    }
    if policy_overrides:
        policy_kwargs.update(policy_overrides)
    policy = CampaignPolicy(**policy_kwargs)
    paths.policy_path.write_text(policy.canonical_json() + "\n", encoding="utf-8")
    paths.policy_sha256_path.write_text(policy.canonical_sha256() + "\n", encoding="utf-8")

    rng = np.random.default_rng(17)
    raw_dir = paths.lab_home / "raw_inputs"
    raw_dir.mkdir(parents=True, exist_ok=True)
    bases = np.array(["A", "C", "G", "T"])

    def _seqs(n: int) -> list[str]:
        return ["".join(bases[rng.integers(0, 4, size=40)].tolist()) for _ in range(n)]

    def _gc(s: str) -> float:
        return (s.count("G") + s.count("C")) / max(1, len(s))

    tr_seqs = _seqs(30)
    va_seqs = _seqs(24)
    train_df = pd.DataFrame(
        {
            "row_id": [f"tr_{i}" for i in range(len(tr_seqs))],
            "sequence": tr_seqs,
            "feat_id": [f"tr_f_{i // 2}" for i in range(len(tr_seqs))],
            "chrom": ["chr1"] * len(tr_seqs),
            "sense": ["+"] * len(tr_seqs),
            "target": [3.0 * _gc(s) - 1.0 for s in tr_seqs],
        }
    )
    val_df = pd.DataFrame(
        {
            "row_id": [f"va_{i}" for i in range(len(va_seqs))],
            "sequence": va_seqs,
            "feat_id": [f"va_f_{i // 2}" for i in range(len(va_seqs))],
            "chrom": ["chr2"] * len(va_seqs),
            "sense": ["+"] * len(va_seqs),
            "target": [3.0 * _gc(s) - 1.0 + float(rng.normal(0, 0.01)) for s in va_seqs],
        }
    )
    train_p = raw_dir / "train.parquet"
    val_p = raw_dir / "val.parquet"
    train_df.to_parquet(train_p, index=False)
    val_df.to_parquet(val_p, index=False)

    ood_paths: dict[str, Path] = {}
    if include_ood:
        ood_seqs = _seqs(18)
        ood_df = pd.DataFrame(
            {
                "row_id": [f"ood_{i}" for i in range(len(ood_seqs))],
                "sequence": ood_seqs,
                "promoter_id": [f"prom_{i // 2}" for i in range(len(ood_seqs))],
                "feat_id": [f"ood_f_{i // 2}" for i in range(len(ood_seqs))],
                "chrom": ["chr3"] * len(ood_seqs),
                "sense": ["+"] * len(ood_seqs),
                "target": [3.0 * _gc(s) - 1.0 for s in ood_seqs],
            }
        )
        ood_p = raw_dir / "ism.parquet"
        ood_df.to_parquet(ood_p, index=False)
        ood_paths["ism"] = ood_p

    prepared = TASK.prepare_dataset(
        DatasetBundle(train_path=train_p, val_path=val_p, ood_paths=ood_paths),
        public_dir=paths.lab_home / "public",
        sealed_dir=paths.sealed_dir,
        seed=17,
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
            "train.py": "print('ok')\n",
            "requirements.txt": "numpy\npandas\npyarrow\n",
        }
    )
    ckpt_dir = paths.worktree_dir / "checkpoints" / "m1"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    (ckpt_dir / "checkpoint.json").write_text('{"slope": 3.0, "bias": -1.0}\n', encoding="utf-8")
    return policy, prepared


@dataclass
class _PoolMockConnector:
    remote_root: Path
    backend_name: str = "colab"
    probe_fn: Callable[[ResourceSpec], CapacityQuote] | None = None
    provision_fn: Callable[[ResourceSpec, str], WorkerHandle | None] | None = None
    available_budget: float = 100.0
    _registry: ProcessRegistry = field(default_factory=ProcessRegistry)
    _handles: dict[str, WorkerHandle] = field(default_factory=dict)
    _jobs: dict[str, dict[str, Any]] = field(default_factory=dict)
    events: list[tuple[Any, ...]] = field(default_factory=list)
    terminated_leases: list[str] = field(default_factory=list)
    stop_event: threading.Event = field(default_factory=threading.Event)

    @property
    def name(self) -> str:
        return self.backend_name

    @property
    def is_stop_requested(self) -> bool:
        return self.stop_event.is_set()

    @property
    def process_registry(self) -> ProcessRegistry:
        return self._registry

    def request_stop(self, *, grace_s: float = 3.0) -> int:
        self.stop_event.set()
        return self._registry.request_stop(grace_s=grace_s)

    def _map_remote(self, remote_path: str) -> Path:
        rel = remote_path.lstrip("/")
        return self.remote_root / rel

    def seed_remote_dir(self, remote_dir: str, local_dir: Path) -> None:
        dst = self._map_remote(remote_dir)
        dst.mkdir(parents=True, exist_ok=True)
        for src in local_dir.rglob("*"):
            if src.is_file():
                rel = src.relative_to(local_dir)
                target = dst / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(src.read_bytes())

    def probe(self, spec: ResourceSpec) -> CapacityQuote:
        self.events.append(("probe", spec.gpu))
        if self.probe_fn is not None:
            return self.probe_fn(spec)
        info = COLAB_GPU_CATALOG.get(spec.gpu or "CPU")
        rate = info.default_burn_rate_per_hr if info is not None else 1.5
        return CapacityQuote(
            backend=self.backend_name,
            available=True,
            gpu_shape=spec.gpu,
            estimated_burn_rate_per_hr=rate,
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
        self.events.append(("provision", spec.gpu, lease_id))
        if self.provision_fn is not None:
            custom = self.provision_fn(spec, lease_id)
            if custom is not None:
                self._handles[lease_id] = custom
                return custom
        work_dir = "/content/weave"
        self._map_remote(work_dir).mkdir(parents=True, exist_ok=True)
        info = COLAB_GPU_CATALOG.get(spec.gpu or "CPU")
        rate = info.default_burn_rate_per_hr if info is not None else 1.5
        handle = WorkerHandle(
            lease_id=lease_id,
            backend=self.backend_name,
            worker_ref=f"{self.backend_name}-{lease_id}",
            gpu_shape=spec.gpu,
            work_dir=work_dir,
            burn_rate_per_hr=rate,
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
        self.events.append(("stage_in", handle.lease_id, remote_dst))
        dst = self._map_remote(remote_dst)
        if local_src.is_file():
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(local_src.read_bytes())
            sha = cache_sha256 or "file-sha"
            return StageManifest(
                remote_path=remote_dst,
                local_path=local_src,
                sha256=sha,
                total_bytes=local_src.stat().st_size,
                file_count=1,
                chunk_count=1,
            )
        dst.mkdir(parents=True, exist_ok=True)
        total = 0
        files = 0
        for p in local_src.rglob("*"):
            if p.is_file():
                rel = p.relative_to(local_src)
                if any(part in exclude_dirs for part in rel.parts):
                    continue
                target = dst / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(p.read_bytes())
                total += p.stat().st_size
                files += 1
        sha = cache_sha256 or hash_directory_tree(local_src, exclude_dirs=exclude_dirs)
        return StageManifest(
            remote_path=remote_dst,
            local_path=local_src,
            sha256=sha,
            total_bytes=total,
            file_count=files,
            chunk_count=1,
        )

    def submit(self, handle: WorkerHandle, job: JobSpec) -> JobRef:
        self.events.append(("submit", handle.lease_id, job.job_id))
        if any(tok.endswith("predict.py") for tok in job.cmd):
            in_p = self._map_remote(job.cmd[job.cmd.index("--input") + 1])
            ckpt_p = self._map_remote(job.cmd[job.cmd.index("--checkpoint") + 1])
            out_p = self._map_remote(job.cmd[job.cmd.index("--output") + 1])
            df = pd.read_parquet(in_p)
            cfg = json.loads((ckpt_p / "checkpoint.json").read_text(encoding="utf-8"))
            slope = float(cfg.get("slope", 3.0))
            bias = float(cfg.get("bias", -1.0))
            preds = [
                slope * ((str(s).upper().count("G") + str(s).upper().count("C")) / max(1, len(s)))
                + bias
                for s in df["sequence"].tolist()
            ]
            out_p.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame({"row_id": df["row_id"].tolist(), "target": preds}).to_parquet(
                out_p, index=False
            )
        self._jobs[job.job_id] = {"state": JobState.SUCCEEDED, "exit_code": 0}
        return JobRef(
            job_id=job.job_id,
            lease_id=handle.lease_id,
            backend=self.backend_name,
            worker_ref=handle.worker_ref,
            work_dir=handle.work_dir,
        )

    def poll(self, ref: JobRef) -> JobStatus:
        info = self._jobs.get(ref.job_id, {"state": JobState.SUCCEEDED, "exit_code": 0})
        return JobStatus(
            job_id=ref.job_id,
            state=info["state"],
            exit_code=info["exit_code"],
            finished_at=datetime.now(UTC),
        )

    def tail_logs(
        self,
        ref: JobRef,
        *,
        offset: int = 0,
        max_bytes: int = 65536,
    ) -> tuple[bytes, int]:
        payload = f"remote-ok:{ref.job_id}\n".encode()
        chunk = payload[offset : offset + max_bytes]
        return chunk, offset + len(chunk)

    def stage_out(
        self,
        handle: WorkerHandle,
        remote_src: str,
        local_dst: Path,
    ) -> VerifiedManifest:
        self.events.append(("stage_out", handle.lease_id, remote_src))
        src = self._map_remote(remote_src)
        if src.is_file():
            local_dst.parent.mkdir(parents=True, exist_ok=True)
            local_dst.write_bytes(src.read_bytes())
            return VerifiedManifest(
                remote_path=remote_src,
                local_path=local_dst,
                sha256="verified-file",
                total_bytes=local_dst.stat().st_size,
                file_count=1,
                chunk_count=1,
                verified=True,
            )
        local_dst.mkdir(parents=True, exist_ok=True)
        total = 0
        files = 0
        for p in src.rglob("*"):
            if p.is_file():
                rel = p.relative_to(src)
                target = local_dst / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(p.read_bytes())
                total += p.stat().st_size
                files += 1
        return VerifiedManifest(
            remote_path=remote_src,
            local_path=local_dst,
            sha256=hash_directory_tree(local_dst),
            total_bytes=total,
            file_count=files,
            chunk_count=1,
            verified=True,
        )

    def heartbeat(self, handle: WorkerHandle) -> HeartbeatStatus:
        alive = handle.lease_id in self._handles
        return HeartbeatStatus(
            lease_id=handle.lease_id,
            alive=alive,
            preempted=not alive,
            gpu_shape=handle.gpu_shape,
            remaining_budget=self.available_budget,
        )

    def terminate(self, handle: WorkerHandle) -> None:
        self.terminated_leases.append(handle.lease_id)
        self._handles.pop(handle.lease_id, None)

    def list_leases(self) -> list[WorkerHandle]:
        return list(self._handles.values())


def _start_control_subscriber(
    sock_path: Path,
) -> tuple[list[dict[str, Any]], Callable[[], None]]:
    collected: list[dict[str, Any]] = []
    ready_evt = threading.Event()
    stop_evt = threading.Event()

    async def _collect() -> None:
        from weave.lab.broker import read_control_token

        reader, writer = await asyncio.open_unix_connection(str(sock_path))
        try:
            payload: dict[str, Any] = {"action": "subscribe"}
            tok = read_control_token(sock_path)
            if tok:
                payload["token"] = tok
            writer.write((json.dumps(payload) + "\n").encode("utf-8"))
            await writer.drain()
            ack = json.loads((await reader.readline()).decode("utf-8"))
            assert ack["ok"] is True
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

    thread = threading.Thread(target=lambda: asyncio.run(_collect()), daemon=True)
    thread.start()
    assert ready_evt.wait(timeout=5.0)

    def _stop() -> None:
        stop_evt.set()
        thread.join(timeout=5.0)

    return collected, _stop


def test_cli_pool_flags_validation_forwarding_and_ctrl_c_cancel(
    sandbox_tmp_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Validate CLI pool/--min-vram-gb/--acquire-timeout flags, forwarding, and Ctrl-C cancel."""
    sock_path = sandbox_tmp_dir / "broker.sock"
    token = "tok-cli-pool"
    monkeypatch.setenv("WEAVE_BROKER_SOCK", str(sock_path))
    monkeypatch.setenv("WEAVE_BROKER_TOKEN", token)

    # Validation checks before any RPC is attempted.
    both_exec = RUNNER.invoke(
        app,
        ["exec", "--backend", "colab", "--gpu", "T4", "--min-vram-gb", "16", "--", "echo", "hi"],
    )
    assert both_exec.exit_code != 0
    assert "both" in both_exec.output.lower()

    both_eval = RUNNER.invoke(
        app,
        ["eval", "--backend", "colab", "--gpu", "T4", "--min-vram-gb", "16", "--checkpoint", "c"],
    )
    assert both_eval.exit_code != 0

    bad_vram = RUNNER.invoke(
        app, ["exec", "--backend", "colab", "--min-vram-gb", "0", "--", "echo", "hi"]
    )
    assert bad_vram.exit_code != 0

    bad_timeout = RUNNER.invoke(
        app, ["eval", "--backend", "colab", "--acquire-timeout", "-1", "--checkpoint", "c"]
    )
    assert bad_timeout.exit_code != 0

    bad_pool = RUNNER.invoke(
        app, ["exec", "--backend", "colab", "--gpu", "A100,,H100", "--", "echo", "hi"]
    )
    assert bad_pool.exit_code != 0

    # Ensure weave eval-test preserves its existing host-only replay flags unchanged.
    eval_test_help = RUNNER.invoke(app, ["eval-test", "--help"], env={"COLUMNS": "160"})
    assert eval_test_help.exit_code == 0
    assert "--acquire-retries" in eval_test_help.output
    assert "--acquire-interval-s" in eval_test_help.output
    assert "--min-vram-gb" not in eval_test_help.output

    recorded_calls: list[tuple[str, dict[str, Any]]] = []

    class _StubHandler(BrokerHandler):
        def handle_exec(self, params: dict[str, Any]) -> dict[str, Any]:
            recorded_calls.append(("exec", dict(params)))
            return {"job_id": "j1", "detached": False, "state": "SUCCEEDED", "returncode": 0}

        def handle_eval(self, params: dict[str, Any]) -> dict[str, Any]:
            recorded_calls.append(("eval", dict(params)))
            return {
                "eval_id": 1,
                "phase": "research",
                "primary_metric": "fragment_all.pearson_r",
                "higher_is_better": True,
                "primary_score": 0.9,
                "feedback_mode": "full",
                "redacted": False,
                "infer_s": 0.1,
                "ckpt_mb": 1.0,
                "compute_cost": 0.0,
                "audit_flags": [],
            }

        def handle_decide(self, params: dict[str, Any]) -> dict[str, Any]:
            return {}

        def handle_status(self, params: dict[str, Any]) -> dict[str, Any]:
            return {}

        def handle_meter(self, params: dict[str, Any]) -> dict[str, Any]:
            return {}

    server = LabBrokerServer(sock_path, token, _StubHandler())
    with server.in_thread():
        res1 = RUNNER.invoke(
            app,
            [
                "exec",
                "--backend",
                "colab",
                "--gpu",
                "G4,A100+HM",
                "--acquire-timeout",
                "45",
                "--detach",
                "--json",
                "--",
                "python",
                "train.py",
            ],
        )
        assert res1.exit_code == 0, res1.output

        res2 = RUNNER.invoke(
            app,
            [
                "eval",
                "--backend",
                "colab",
                "--min-vram-gb",
                "40",
                "--acquire-timeout",
                "90",
                "--checkpoint",
                "ckpt",
                "--json",
            ],
        )
        assert res2.exit_code == 0, res2.output

    assert recorded_calls[0][0] == "exec"
    assert recorded_calls[0][1]["gpu"] == "G4,A100+HM"
    assert recorded_calls[0][1]["acquire_timeout_s"] == 45.0
    assert recorded_calls[0][1]["request_id"].startswith("req-")

    assert recorded_calls[1][0] == "eval"
    assert recorded_calls[1][1]["min_vram_gb"] == 40.0
    assert recorded_calls[1][1]["acquire_timeout_s"] == 90.0
    assert recorded_calls[1][1]["request_id"].startswith("req-")

    # Ctrl-C (KeyboardInterrupt) sends cancel_wait (timeout_s=2.0) and exits 130.
    cancel_calls: list[tuple[float | None, str, dict[str, Any]]] = []
    real_build = cli_app_mod._build_broker_client

    class _FakeInterruptClient:
        def __init__(self, timeout_s: float | None, *, raise_interrupt: bool) -> None:
            self.timeout_s = timeout_s
            self._raise_interrupt = raise_interrupt

        def call(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
            if self._raise_interrupt:
                raise KeyboardInterrupt()
            cancel_calls.append((self.timeout_s, method, dict(params or {})))
            return {"ok": True, "cancelled": True}

    def _interrupt_build(
        broker_sock: Path | None,
        broker_token: str | None,
        *,
        timeout_s: float | None = 300.0,
    ) -> Any:
        _ = (broker_sock, broker_token, real_build)
        return _FakeInterruptClient(timeout_s, raise_interrupt=(timeout_s != 2.0))

    monkeypatch.setattr(cli_app_mod, "_build_broker_client", _interrupt_build)

    res_int_exec = RUNNER.invoke(app, ["exec", "--backend", "colab", "--", "python", "t.py"])
    assert res_int_exec.exit_code == 130
    res_int_eval = RUNNER.invoke(app, ["eval", "--backend", "colab", "--checkpoint", "ckpt"])
    assert res_int_eval.exit_code == 130

    assert len(cancel_calls) == 2
    for t_s, method, p in cancel_calls:
        assert t_s == 2.0
        assert method == "exec"
        assert p["action"] == "cancel_wait"
        assert str(p["request_id"]).startswith("req-")


def test_daemon_exec_pool_min_vram_policy_and_zero_cost_created_at_reset(
    tmp_lab_paths: LabPaths, sandbox_tmp_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify pool fallback, --min-vram-gb sorting, policy rejection, and created_at reset."""
    _init_pool_lab(
        tmp_lab_paths,
        policy_overrides={
            "allowed_gpus": ["L4", "A100", "A100+HM", "G4", "H100"],
            "allow_high_burn": True,
        },
    )

    # Patch LeaseManager default wait schedule for fast multi-round testing.
    orig_poll = LeaseManager._poll_and_provision_pool

    def _fast_poll(self: LeaseManager, *args: Any, **kwargs: Any) -> Any:
        kwargs["wait_poll_schedule_s"] = (0.02, 0.02)
        return orig_poll(self, *args, **kwargs)

    monkeypatch.setattr(LeaseManager, "_poll_and_provision_pool", _fast_poll)

    attempts = {"G4": 0}

    def _probe(spec: ResourceSpec) -> CapacityQuote:
        info = COLAB_GPU_CATALOG[spec.gpu or "CPU"]
        if spec.gpu == "G4":
            attempts["G4"] += 1
            if attempts["G4"] == 1:
                return CapacityQuote(
                    backend="colab",
                    available=False,
                    gpu_shape="G4",
                    estimated_burn_rate_per_hr=info.default_burn_rate_per_hr,
                    available_budget=100.0,
                    reason="412 precondition failed: no G4",
                )
        if spec.gpu == "A100+HM" and attempts["G4"] == 1:
            # Simulate capacity appearing only on round 2.
            return CapacityQuote(
                backend="colab",
                available=False,
                gpu_shape="A100+HM",
                estimated_burn_rate_per_hr=info.default_burn_rate_per_hr,
                available_budget=100.0,
                reason="412 precondition failed: no A100+HM",
            )
        return CapacityQuote(
            backend="colab",
            available=True,
            gpu_shape=spec.gpu,
            estimated_burn_rate_per_hr=info.default_burn_rate_per_hr,
            available_budget=100.0,
        )

    def _slow_provision(spec: ResourceSpec, lease_id: str) -> WorkerHandle:
        time.sleep(0.08)
        work_dir = "/content/weave"
        (sandbox_tmp_dir / "mock_fs_pool" / "content" / "weave").mkdir(
            parents=True, exist_ok=True
        )
        return WorkerHandle(
            lease_id=lease_id,
            backend="colab",
            worker_ref=f"colab-{lease_id}",
            gpu_shape=spec.gpu,
            work_dir=work_dir,
            burn_rate_per_hr=COLAB_GPU_CATALOG[spec.gpu or "CPU"].default_burn_rate_per_hr,
        )

    mock_colab = _PoolMockConnector(
        remote_root=sandbox_tmp_dir / "mock_fs_pool",
        probe_fn=_probe,
        provision_fn=_slow_provision,
    )

    with LabDaemon(
        tmp_lab_paths,
        connectors={"colab": mock_colab},
        sandbox=BwrapSandbox(use_cgroups=False),
        n_bootstrap_resamples=20,
    ) as daemon:
        client = BrokerClient(daemon.broker_sock, daemon.broker_token)

        # Round 1: G4 & A100+HM both 412 -> waits -> Round 2: G4 succeeds first or A100+HM.
        # Reset attempts so G4 fails on round 1 and A100+HM succeeds on round 2; actually
        # since G4 attempts["G4"] becomes 2 on round 2, let's verify pool allocation & wait meta!
        res = client.call(
            "exec",
            {
                "cmd": ["python3", "train.py"],
                "backend": "colab",
                "gpu": "G4,A100+HM",
                "request_id": "req-pool-1",
            },
        )
        assert res["returncode"] == 0
        assert res["gpu_shape"] in {"G4", "A100+HM"}
        lease_rec = daemon.global_db.get_lease(res["lease_id"])
        assert lease_rec is not None
        assert lease_rec.metadata.get("wait_elapsed_s") is not None
        assert lease_rec.created_at >= datetime.fromisoformat(lease_rec.metadata["wait_started_at"])

        # --min-vram-gb 80 resolves cheapest-first: A100+HM (7.15) < G4 (8.80) < H100 (18.05)
        # Reuses existing warm worker if in pool, else let's test fresh-lease on min-vram-gb=80.
        mock_colab.events.clear()
        res_vram = client.call(
            "exec",
            {
                "cmd": ["python3", "train.py"],
                "backend": "colab",
                "min_vram_gb": 80,
                "fresh_lease": True,
                "request_id": "req-vram-80",
            },
        )
        assert res_vram["gpu_shape"] == "A100+HM"
        probed_shapes = [ev[1] for ev in mock_colab.events if ev[0] == "probe"]
        assert probed_shapes[0] == "A100+HM"


def test_daemon_exec_and_eval_policy_and_dynamic_burn_rate_guards(
    tmp_lab_paths: LabPaths, sandbox_tmp_dir: Path
) -> None:
    """Verify static pool policy checks, no pre-acquire probe, and dynamic burn-rate guard."""
    _init_pool_lab(
        tmp_lab_paths,
        policy_overrides={
            "allowed_gpus": ["T4", "L4", "A100"],
            "allow_high_burn": False,
        },
    )

    # Probe returns an unknown-to-catalog rate > 2.5 for L4 dynamically to test LeaseManager guard.
    def _high_burn_probe(spec: ResourceSpec) -> CapacityQuote:
        return CapacityQuote(
            backend="colab",
            available=True,
            gpu_shape=spec.gpu,
            estimated_burn_rate_per_hr=4.20 if spec.gpu == "L4" else 1.13,
            available_budget=100.0,
        )

    mock_colab = _PoolMockConnector(
        remote_root=sandbox_tmp_dir / "mock_fs_policy",
        probe_fn=_high_burn_probe,
    )

    with LabDaemon(
        tmp_lab_paths,
        connectors={"colab": mock_colab},
        sandbox=BwrapSandbox(use_cgroups=False),
        n_bootstrap_resamples=20,
    ) as daemon:
        client = BrokerClient(daemon.broker_sock, daemon.broker_token)

        # 1. Pool containing high-burn A100 rejected statically before probing.
        with pytest.raises(BrokerClientError, match="allow_high_burn=False"):
            client.call(
                "exec",
                {"cmd": ["python3", "train.py"], "backend": "colab", "gpu": "T4,A100"},
            )
        assert mock_colab.events == []

        # 2. Pool containing disallowed G4 rejected statically.
        with pytest.raises(BrokerClientError, match="disallowed by policy"):
            client.call(
                "eval",
                {"checkpoint": "checkpoints/m1", "backend": "colab", "gpu": "T4,G4"},
            )

        # 3. --min-vram-gb 40 with allow_high_burn=False -> GraderError via BrokerClientError.
        with pytest.raises(BrokerClientError, match="min_vram_gb"):
            client.call(
                "exec",
                {"cmd": ["python3", "train.py"], "backend": "colab", "min_vram_gb": 40},
            )

        # 4. Dynamic burn rate guard in LeaseManager rejects L4 at 4.20/hr.
        with pytest.raises(BrokerClientError, match="allow_high_burn=False"):
            client.call(
                "exec",
                {"cmd": ["python3", "train.py"], "backend": "colab", "gpu": "L4"},
            )

        # 5. Direct T4 succeeds with ONE probe (no duplicate pre-acquire probe in handle_exec).
        mock_colab.events.clear()
        ok_res = client.call(
            "exec",
            {"cmd": ["python3", "train.py"], "backend": "colab", "gpu": "T4"},
        )
        assert ok_res["returncode"] == 0
        probe_events = [ev for ev in mock_colab.events if ev[0] == "probe"]
        assert len(probe_events) == 1

        # 6. _has_live_warm_worker & is_compute_budget_exhausted handle gpu_pool and match_any_gpu.
        assert daemon._has_live_warm_worker("colab", gpu_pool=["L4", "T4"]) is True
        assert daemon._has_live_warm_worker("colab", gpu_pool=["L4"]) is False
        assert daemon._has_live_warm_worker("colab", match_any_gpu=True) is True
        assert (
            daemon.is_compute_budget_exhausted(
                backend="colab", gpu=None, gpu_pool=["L4", "T4"], match_any_gpu=False
            )
            is False
        )


def test_wait_status_reporting_campaign_log_and_concurrent_cancellation(
    tmp_lab_paths: LabPaths, sandbox_tmp_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify WAITING_FOR_CAPACITY in status/reporting/campaign.log, multi-wait, and cancel_wait."""
    _init_pool_lab(
        tmp_lab_paths,
        policy_overrides={
            "allowed_backends": ["local", "colab", "ssh"],
            "allowed_gpus": ["G4", "A100+HM", "L4"],
            "allow_high_burn": True,
        },
    )

    orig_poll = LeaseManager._poll_and_provision_pool

    def _fast_poll(self: LeaseManager, *args: Any, **kwargs: Any) -> Any:
        kwargs["wait_poll_schedule_s"] = (0.03, 0.03)
        return orig_poll(self, *args, **kwargs)

    monkeypatch.setattr(LeaseManager, "_poll_and_provision_pool", _fast_poll)

    colab_release = threading.Event()
    ssh_release = threading.Event()

    def _colab_probe(spec: ResourceSpec) -> CapacityQuote:
        if not colab_release.is_set():
            return CapacityQuote(
                backend="colab",
                available=False,
                gpu_shape=spec.gpu,
                estimated_burn_rate_per_hr=8.80,
                available_budget=100.0,
                reason="412 capacity limit",
            )
        return CapacityQuote(
            backend="colab",
            available=True,
            gpu_shape=spec.gpu,
            estimated_burn_rate_per_hr=8.80,
            available_budget=100.0,
        )

    def _ssh_probe(spec: ResourceSpec) -> CapacityQuote:
        if not ssh_release.is_set():
            return CapacityQuote(
                backend="ssh",
                available=False,
                gpu_shape=spec.gpu,
                estimated_burn_rate_per_hr=0.0,
                available_budget=100.0,
                reason="temporarily unavailable",
            )
        return CapacityQuote(
            backend="ssh",
            available=True,
            gpu_shape=spec.gpu,
            estimated_burn_rate_per_hr=0.0,
            available_budget=100.0,
        )

    mock_colab = _PoolMockConnector(
        remote_root=sandbox_tmp_dir / "mock_fs_wait_colab",
        backend_name="colab",
        probe_fn=_colab_probe,
    )
    mock_ssh = _PoolMockConnector(
        remote_root=sandbox_tmp_dir / "mock_fs_wait_ssh",
        backend_name="ssh",
        probe_fn=_ssh_probe,
    )

    with LabDaemon(
        tmp_lab_paths,
        connectors={"colab": mock_colab, "ssh": mock_ssh},
        sandbox=BwrapSandbox(use_cgroups=False),
        n_bootstrap_resamples=20,
    ) as daemon:
        events, stop_sub = _start_control_subscriber(daemon.control_sock)
        try:
            client = BrokerClient(daemon.broker_sock, daemon.broker_token)
            results: dict[str, Any] = {}
            errors: dict[str, BaseException] = {}

            def _run_wait_exec(name: str, backend: str, gpu: str, req_id: str) -> None:
                c = BrokerClient(daemon.broker_sock, daemon.broker_token, timeout_s=None)
                try:
                    results[name] = c.call(
                        "exec",
                        {
                            "cmd": ["python3", "train.py"],
                            "backend": backend,
                            "gpu": gpu,
                            "request_id": req_id,
                        },
                    )
                except BaseException as exc:
                    errors[name] = exc

            t1 = threading.Thread(
                target=_run_wait_exec,
                args=("colab", "colab", "G4,A100+HM", "req-wait-colab"),
                daemon=True,
            )
            t2 = threading.Thread(
                target=_run_wait_exec,
                args=("ssh", "ssh", "L4", "req-wait-ssh"),
                daemon=True,
            )
            t1.start()
            t2.start()

            # Wait until both concurrent waits appear in capacity_wait.json.
            wait_file = tmp_lab_paths.run_dir / "capacity_wait.json"
            deadline = time.monotonic() + 5.0
            parsed_wait: dict[str, Any] | None = None
            while time.monotonic() < deadline:
                if wait_file.is_file():
                    raw = json.loads(wait_file.read_text(encoding="utf-8"))
                    if len(raw.get("active_waits") or []) == 2:
                        parsed_wait = raw
                        break
                time.sleep(0.02)
            assert parsed_wait is not None
            assert stat.S_IMODE(wait_file.stat().st_mode) == 0o600
            CapacityWaitStatus.model_validate(parsed_wait)
            assert parsed_wait["state"] == "WAITING_FOR_CAPACITY"
            assert parsed_wait["ccu_cost"] == 0.0
            assert parsed_wait["burn_rate_per_hr"] == 0.0

            # Broker status and Zone 1 reporting both expose capacity_wait with live elapsed_wait_s.
            st1 = client.call("status", {})
            assert st1["capacity_wait"] is not None
            assert st1["capacity_wait"]["state"] == "WAITING_FOR_CAPACITY"

            host_st = build_lab_status_payload(tmp_lab_paths)
            assert host_st["capacity_wait"] is not None
            assert host_st["capacity_wait"]["ccu_cost"] == 0.0
            buf = StringIO()
            render_status_panel(Console(file=buf, force_terminal=False, width=140), host_st)
            panel_out = buf.getvalue()
            assert "Capacity Wait" in panel_out
            assert "WAITING_FOR_CAPACITY" in panel_out
            assert "0.00 CCU" in panel_out

            # Finish ONLY colab wait; ssh wait is still active so capacity_wait.json MUST remain!
            colab_release.set()
            t1.join(timeout=5.0)
            assert not t1.is_alive()
            assert "colab" in results
            assert wait_file.is_file()
            remaining_wait = json.loads(wait_file.read_text(encoding="utf-8"))
            assert remaining_wait["request_id"] == "req-wait-ssh"
            assert remaining_wait["backend"] == "ssh"

            # Now cancel ssh wait cleanly via broker cancel_wait.
            cancel_resp = client.call(
                "exec", {"action": "cancel_wait", "request_id": "req-wait-ssh"}
            )
            assert cancel_resp == {
                "ok": True,
                "action": "cancel_wait",
                "request_id": "req-wait-ssh",
                "cancelled": True,
            }
            t2.join(timeout=5.0)
            assert not t2.is_alive()
            assert isinstance(errors.get("ssh"), BrokerClientError)
            assert not wait_file.exists()

            # Verify control.sock TurnEvents and campaign.log entries.
            wait_events = [ev for ev in events if ev.get("event_type") == "capacity_wait"]
            assert len(wait_events) >= 3
            log_txt = (tmp_lab_paths.lab_home / "campaign.log").read_text(encoding="utf-8")
            assert "WAITING_FOR_CAPACITY:" in log_txt
            assert "capacity_acquired:" in log_txt
            assert "capacity_wait_cancelled:" in log_txt
            assert "0.00 CCU" in log_txt
        finally:
            stop_sub()

    # After daemon exits, control.sock is closed so stale capacity_wait.json is ignored.
    stale_wait = tmp_lab_paths.run_dir / "capacity_wait.json"
    assert not stale_wait.exists()
    stale_wait.write_text(
        CapacityWaitStatus(
            request_id="req-stale",
            operation="exec",
            backend="colab",
            pool=["G4"],
            started_at=datetime.now(UTC) - timedelta(seconds=10),
            updated_at=datetime.now(UTC),
            round=1,
        ).model_dump_json(),
        encoding="utf-8",
    )
    assert build_lab_status_payload(tmp_lab_paths)["capacity_wait"] is None
    stale_wait.unlink()


def test_grader_eval_pool_remote_ckpt_pull_and_ephemeral_eval_vm(
    tmp_lab_paths: LabPaths, sandbox_tmp_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify BlindedGrader pool reuse, remote ckpt pull on pool mismatch, and ephemeral eval VM."""
    _policy, prepared = _init_pool_lab(
        tmp_lab_paths,
        include_ood=True,
        policy_overrides={
            "allowed_gpus": ["T4", "T4+HM", "L4", "A100+HM"],
            "allow_high_burn": True,
        },
    )

    orig_poll = LeaseManager._poll_and_provision_pool

    def _fast_poll(self: LeaseManager, *args: Any, **kwargs: Any) -> Any:
        kwargs["wait_poll_schedule_s"] = (0.01, 0.01)
        return orig_poll(self, *args, **kwargs)

    monkeypatch.setattr(LeaseManager, "_poll_and_provision_pool", _fast_poll)

    l4_attempts = 0

    def _probe(spec: ResourceSpec) -> CapacityQuote:
        nonlocal l4_attempts
        if spec.gpu == "T4+HM":
            return CapacityQuote(
                backend="colab",
                available=False,
                gpu_shape="T4+HM",
                estimated_burn_rate_per_hr=1.27,
                available_budget=100.0,
                reason="412 precondition failed: no T4+HM",
            )
        if spec.gpu == "L4":
            l4_attempts += 1
            if l4_attempts == 1:
                return CapacityQuote(
                    backend="colab",
                    available=False,
                    gpu_shape="L4",
                    estimated_burn_rate_per_hr=1.62,
                    available_budget=100.0,
                    reason="412 precondition failed: transient L4",
                )
        info = COLAB_GPU_CATALOG[spec.gpu or "CPU"]
        return CapacityQuote(
            backend="colab",
            available=True,
            gpu_shape=spec.gpu,
            estimated_burn_rate_per_hr=info.default_burn_rate_per_hr,
            available_budget=100.0,
        )

    mock_colab = _PoolMockConnector(
        remote_root=sandbox_tmp_dir / "mock_fs_grader_pool",
        probe_fn=_probe,
    )
    seed_ckpt = tmp_lab_paths.worktree_dir / "checkpoints" / "m1"
    mock_colab.seed_remote_dir("/content/trained_ckpt", seed_ckpt)

    with LabDaemon(
        tmp_lab_paths,
        connectors={"colab": mock_colab},
        sandbox=BwrapSandbox(use_cgroups=False),
        n_bootstrap_resamples=20,
    ) as daemon:
        # 1. Start active warm A100+HM training lease.
        warm_a100 = daemon.lease_manager.acquire_warm_worker(
            "colab", ResourceSpec(backend="colab", gpu="A100+HM")
        )
        assert warm_a100.gpu_shape == "A100+HM"

        # 2. separate_eval_vm=True with gpu_pool=["T4+HM", "L4"] uses ephemeral worker polling
        #    and leaves warm A100+HM untouched!
        raw_eph, _ = daemon.grader.run_val_eval(
            EvalRequest(
                phase="research",
                checkpoint="checkpoints/m1",
                backend="colab",
                gpu_pool=["T4+HM", "L4"],
                separate_eval_vm=True,
            )
        )
        assert raw_eph.gpu_shape == "L4"
        assert raw_eph.primary_score is not None and raw_eph.primary_score > 0.95
        assert warm_a100.lease_id not in mock_colab.terminated_leases
        assert raw_eph.lease_id != warm_a100.lease_id

        # 3. Warm eval with gpu_pool=["A100+HM", "L4"] reuses warm A100+HM without terminating.
        mock_colab.events.clear()
        raw_reuse, _ = daemon.grader.run_val_eval(
            EvalRequest(
                phase="research",
                checkpoint="remote:/content/trained_ckpt",
                backend="colab",
                gpu_pool=["A100+HM", "L4"],
                separate_eval_vm=False,
            )
        )
        assert raw_reuse.gpu_shape == "A100+HM"
        assert "provision" not in [ev[0] for ev in mock_colab.events]

        # 4. Warm eval with mismatched gpu_pool=["T4+HM", "L4"] pulls remote ckpt BEFORE switching!
        orig_term = mock_colab.terminate

        def _wipe_remote(handle: WorkerHandle) -> None:
            orig_term(handle)
            wiped = mock_colab._map_remote("/content/trained_ckpt")
            if wiped.exists():
                for p in sorted(wiped.rglob("*"), reverse=True):
                    if p.is_file():
                        p.unlink()
                    else:
                        p.rmdir()
                wiped.rmdir()

        mock_colab.terminate = _wipe_remote  # type: ignore[method-assign]
        raw_switch, _ = daemon.grader.run_val_eval(
            EvalRequest(
                phase="research",
                checkpoint="remote:/content/trained_ckpt",
                backend="colab",
                gpu_pool=["T4+HM", "L4"],
                separate_eval_vm=False,
            )
        )
        assert raw_switch.gpu_shape == "L4"
        assert raw_switch.primary_score is not None and raw_switch.primary_score > 0.95
        assert warm_a100.lease_id in mock_colab.terminated_leases

        # 5. run_sealed_test with gpu_pool reuses the L4 warm worker cleanly.
        ood_res = daemon.grader.run_sealed_test(
            eval_id=raw_switch.eval_id,
            suites={"ism": prepared.ood_inputs_paths["ism"]},
            backend="colab",
            gpu_pool=["T4+HM", "L4"],
            separate_eval_vm=False,
        )
        assert ood_res["gpu_shape"] == "L4"
        assert ood_res["suites"]["ism"]["overall_pearson_r"] > 0.95


def test_daemon_request_stop_and_stop_abort_active_wait_and_unlink_file(
    tmp_lab_paths: LabPaths, sandbox_tmp_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify daemon.request_stop() and stop() unblock waiting acquire loops immediately."""
    _init_pool_lab(
        tmp_lab_paths,
        policy_overrides={"allowed_gpus": ["G4"], "allow_high_burn": True},
    )

    orig_poll = LeaseManager._poll_and_provision_pool

    def _fast_poll(self: LeaseManager, *args: Any, **kwargs: Any) -> Any:
        kwargs["wait_poll_schedule_s"] = (0.5, 0.5)
        return orig_poll(self, *args, **kwargs)

    monkeypatch.setattr(LeaseManager, "_poll_and_provision_pool", _fast_poll)

    def _always_unavailable(spec: ResourceSpec) -> CapacityQuote:
        return CapacityQuote(
            backend="colab",
            available=False,
            gpu_shape=spec.gpu,
            estimated_burn_rate_per_hr=8.80,
            available_budget=100.0,
            reason="412 capacity limit",
        )

    mock_colab = _PoolMockConnector(
        remote_root=sandbox_tmp_dir / "mock_fs_stop_wait",
        probe_fn=_always_unavailable,
    )

    daemon = LabDaemon(
        tmp_lab_paths,
        connectors={"colab": mock_colab},
        sandbox=BwrapSandbox(use_cgroups=False),
        n_bootstrap_resamples=20,
    )
    with daemon:
        wait_file = tmp_lab_paths.run_dir / "capacity_wait.json"
        err_holder: list[BaseException] = []

        def _call() -> None:
            c = BrokerClient(daemon.broker_sock, daemon.broker_token, timeout_s=None)
            try:
                c.call(
                    "eval",
                    {
                        "checkpoint": "checkpoints/m1",
                        "backend": "colab",
                        "gpu": "G4",
                        "request_id": "req-stop-eval",
                    },
                )
            except BaseException as exc:
                err_holder.append(exc)

        th = threading.Thread(target=_call, daemon=True)
        th.start()

        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and not wait_file.is_file():
            time.sleep(0.02)
        assert wait_file.is_file()

        t_stop = time.monotonic()
        daemon.request_stop(reason="operator_stop")
        th.join(timeout=2.0)
        assert not th.is_alive()
        assert (time.monotonic() - t_stop) < 1.5
        assert len(err_holder) == 1
        assert isinstance(err_holder[0], BrokerClientError)
        assert not wait_file.exists()


def test_grader_validate_gpu_candidates_enforces_high_burn_with_nonempty_allowed_gpus(
    tmp_lab_paths: LabPaths, sandbox_tmp_dir: Path
) -> None:
    """BlindedGrader must enforce allow_high_burn=False even when allowed_gpus is non-empty."""
    from weave.lab.grader import GraderError

    _, prepared = _init_pool_lab(
        tmp_lab_paths,
        include_ood=True,
        policy_overrides={
            "allowed_backends": ["local", "ssh"],
            "allowed_gpus": ["T4", "A100"],
            "allow_high_burn": False,
        },
    )
    mock_ssh = _PoolMockConnector(
        remote_root=sandbox_tmp_dir / "mock_fs_ssh_hb",
        backend_name="ssh",
        probe_fn=lambda spec: CapacityQuote(
            backend="ssh",
            available=True,
            gpu_shape=spec.gpu,
            estimated_burn_rate_per_hr=0.0,
            available_budget=100.0,
        ),
    )
    with LabDaemon(
        tmp_lab_paths,
        connectors={"ssh": mock_ssh},
        sandbox=BwrapSandbox(use_cgroups=False),
        n_bootstrap_resamples=20,
    ) as daemon:
        with pytest.raises(GraderError, match="allow_high_burn=False"):
            daemon.grader._validate_eval_preflight(
                EvalRequest(
                    phase="research",
                    checkpoint="checkpoints/m1",
                    backend="ssh",
                    gpu="A100",
                )
            )
        with pytest.raises(GraderError, match="allow_high_burn=False"):
            daemon.grader.run_sealed_test(
                eval_id=1,
                suites={"ism": prepared.ood_inputs_paths["ism"]},
                backend="ssh",
                gpu_pool=["T4", "A100"],
            )

