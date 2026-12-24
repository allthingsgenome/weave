"""Regression tests for Episode #3 hardening fixes (High #1-#3, Medium #4-#5, Low #6-#7)."""

from __future__ import annotations

import asyncio
import json
import os
import stat
import subprocess
import sys
import threading
import time
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from rich.console import Console
from typer.testing import CliRunner

from weave.agents.base import AgentContext, MeterSnapshot
from weave.agents.cli_harnesses import (
    AGY_TIER_B_CLEANROOM_CAVEAT,
    AgyAdapter,
    _build_agy_settings_json,
)
from weave.cli.app import app as cli_app
from weave.cli.reporting import render_status_panel
from weave.connectors.base import (
    CapacityQuote,
    ComputeConnector,
    HeartbeatStatus,
    JobRef,
    JobSpec,
    JobState,
    JobStatus,
    StageManifest,
    VerifiedManifest,
    WorkerHandle,
)
from weave.connectors.colab import ColabConfig, ColabConnector
from weave.connectors.supervisor import render_remote_supervisor_script
from weave.connectors.sync import CheckpointMirrorWorker, probe_checkpoint_directory
from weave.lab.db import GlobalLeaseDB, LabDB
from weave.lab.engine import LabDaemon
from weave.lab.grader import BlindedGrader, EvalRequest
from weave.lab.leases import LeaseManager
from weave.lab.ledger import LedgerStore
from weave.lab.workspace import WorkspaceManager
from weave.paths import LabPaths, atomic_write_text
from weave.sandbox import BwrapSandbox
from weave.tasks.base import DatasetBundle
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
    TurnEvent,
    compute_lease_ttl_fields,
)
from weave.web.api import (
    _extract_jobs_and_active_job,
    _init_poll_cursor_sync,
    _parse_training_telemetry,
    _poll_sqlite_changes_sync,
    _read_live_jobs_snapshot,
    _read_regular_tail_nofollow,
    get_lab_live,
)


def _wait_until(predicate: Any, *, timeout_s: float = 5.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.02)
    raise AssertionError(f"Condition not satisfied within {timeout_s:.1f}s")


class _StubRemoteConnector(ComputeConnector):
    """Minimal remote GPU connector stub for lease, TTL, cost, and live_jobs tests."""

    def __init__(
        self,
        *,
        burn_rate: float = 2.73,
        gpu_shape: str = "L4",
        job_state: JobState = JobState.RUNNING,
        gpu_stats: dict[str, Any] | None = None,
    ) -> None:
        self.burn_rate = burn_rate
        self.gpu_shape = gpu_shape
        self.job_state = job_state
        self.gpu_stats = gpu_stats or {
            "gpu_name": f"NVIDIA {gpu_shape}",
            "gpu_util_pct": 92.0,
            "vram_used_mb": 14200.0,
            "vram_total_mb": 23034.0,
        }
        self.provision_calls = 0
        self.terminate_calls = 0
        self._handles: dict[str, WorkerHandle] = {}
        self._logs: dict[str, bytearray] = {}
        self._lock = threading.Lock()

    def append_log(self, job_id: str, text: str) -> None:
        with self._lock:
            self._logs.setdefault(job_id, bytearray()).extend(text.encode("utf-8"))

    def set_job_state(self, state: JobState) -> None:
        with self._lock:
            self.job_state = state

    @property
    def name(self) -> str:
        return "colab"

    def probe(self, spec: ResourceSpec) -> CapacityQuote:
        return CapacityQuote(
            backend="colab",
            available=True,
            gpu_shape=spec.gpu or self.gpu_shape,
            estimated_burn_rate_per_hr=self.burn_rate,
            available_budget=200.0,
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
        handle = WorkerHandle(
            lease_id=lease_id,
            backend="colab",
            worker_ref=f"stub-colab-{self.provision_calls}",
            gpu_shape=spec.gpu or self.gpu_shape,
            work_dir="/content/weave",
            burn_rate_per_hr=self.burn_rate,
            metadata={"hard_ttl_s": hard_ttl_s, "idle_reap_s": idle_reap_s},
        )
        with self._lock:
            self._handles[lease_id] = handle
        return handle

    def heartbeat(self, handle: WorkerHandle) -> HeartbeatStatus:
        return HeartbeatStatus(
            lease_id=handle.lease_id,
            alive=handle.lease_id in self._handles,
            remaining_budget=200.0,
        )

    def stage_in(
        self,
        handle: WorkerHandle,
        local_src: Path,
        remote_dst: str,
        *,
        cache_sha256: str | None = None,
        exclude_dirs: frozenset[str] = frozenset(),
    ) -> StageManifest:
        return StageManifest(remote_path=remote_dst, local_path=local_src, sha256="0" * 64)

    def stage_out(
        self,
        handle: WorkerHandle,
        remote_src: str,
        local_dst: Path,
        *,
        anchor_root: Path | None = None,
    ) -> VerifiedManifest:
        _ = anchor_root
        return VerifiedManifest(remote_path=remote_src, local_path=local_dst, sha256="0" * 64)

    def submit(self, handle: WorkerHandle, job: JobSpec) -> JobRef:
        with self._lock:
            self._logs.setdefault(job.job_id, bytearray())
        return JobRef(
            job_id=job.job_id,
            lease_id=handle.lease_id,
            backend="colab",
            worker_ref=handle.worker_ref,
            work_dir=handle.work_dir,
        )

    def poll(self, ref: JobRef) -> JobStatus:
        with self._lock:
            st = self.job_state
            gs = dict(self.gpu_stats) if st == JobState.RUNNING else {}
        exit_code = (
            0
            if st == JobState.SUCCEEDED
            else (-1 if st == JobState.PREEMPTED else None)
        )
        return JobStatus(
            job_id=ref.job_id,
            state=st,
            exit_code=exit_code,
            preempted=(st == JobState.PREEMPTED),
            heartbeat_at=datetime.now(UTC),
            gpu_stats=gs,
        )

    def tail_logs(self, ref: JobRef, offset: int = 0, max_bytes: int = 65536) -> tuple[bytes, int]:
        with self._lock:
            buf = bytes(self._logs.get(ref.job_id, b""))
        chunk = buf[offset : offset + max_bytes]
        return chunk, offset + len(chunk)

    def terminate(self, handle: WorkerHandle) -> None:
        self.terminate_calls += 1
        with self._lock:
            self._handles.pop(handle.lease_id, None)

    def list_leases(self) -> list[WorkerHandle]:
        with self._lock:
            return list(self._handles.values())


def _init_minimal_lab(paths: LabPaths, *, max_budget: float = 100.0) -> CampaignPolicy:
    paths.ensure_dirs(create_worktree=True)
    policy = CampaignPolicy(
        lab_id=paths.lab_home.name,
        task_name="seq2function",
        primary_metric="pearson_r",
        higher_is_better=True,
        feedback_mode=FeedbackMode.FULL,
        eval_isolation_mode=EvalIsolationMode.STRICT_BLIND,
        isolation_tier=IsolationTier.TIER_A_STRICT,
        egress_profile=EgressProfile.OFFLINE,
        allowed_backends=["local", "colab"],
        allowed_gpus=["T4", "L4"],
        allow_high_burn=True,
        max_compute_budget=max_budget,
        reserve_budget=5.0,
        max_val_evals=10,
        hard_ttl_s=43200,
        idle_reap_s=900,
    )
    atomic_write_text(paths.policy_path, policy.model_dump_json(indent=2) + "\n", mode=0o600)
    atomic_write_text(
        paths.policy_sha256_path, f"{policy.canonical_sha256()}  policy.json\n", mode=0o600
    )
    db = LabDB(paths.db_path)
    try:
        ledger = LedgerStore(paths, db, policy.feedback_mode)
        ledger.append_event("event", policy.lab_id, {"lab_id": policy.lab_id})
        ledger.refresh_ro_mirror()
    finally:
        db.close()
    return policy


# ---------------------------------------------------------------------------
# High #1: Lease TTL warnings, --fresh-lease / low-TTL rollover, pre-expiry sync
# ---------------------------------------------------------------------------


def test_high1_lease_ttl_fields_rotation_and_pre_expiry_mirror_sync(tmp_path: Path) -> None:
    now = datetime.now(UTC)
    expiring_lease = LeaseRecord(
        lease_id="lease-expiring",
        lab_id="lab-ttl",
        idempotency_key="k1",
        backend="colab",
        gpu_shape="L4",
        state=LeaseState.ACTIVE,
        hard_ttl_s=43200,
        idle_reap_s=900,
        max_budget=30.0,
        estimated_cost=28.0,
        burn_rate_per_hr=2.73,
        created_at=now - timedelta(hours=11, minutes=15),
        last_activity_at=now,
    )
    ttl_warn = compute_lease_ttl_fields(expiring_lease, now_utc=now)
    assert ttl_warn["remaining_ttl_s"] == pytest.approx(2700.0, abs=1.0)
    assert ttl_warn["lease_age_s"] == pytest.approx(40500.0, abs=1.0)
    assert ttl_warn["ttl_warning"] is not None
    assert "--fresh-lease" in ttl_warn["ttl_warning"]
    assert "45m" in ttl_warn["ttl_warning"]

    fresh_lease = expiring_lease.model_copy(update={"created_at": now - timedelta(hours=2)})
    assert compute_lease_ttl_fields(fresh_lease, now_utc=now)["ttl_warning"] is None

    local_lease = expiring_lease.model_copy(update={"backend": "local", "gpu_shape": None})
    assert compute_lease_ttl_fields(local_lease, now_utc=now)["ttl_warning"] is None

    # Status panel surfaces TTL warnings cleanly.
    console = Console(record=True, width=140)
    render_status_panel(
        console,
        {
            "lab_id": "lab-ttl",
            "active": True,
            "phase": "research",
            "task_name": "demo",
            "primary_metric": "r",
            "feedback_mode": "full",
            "isolation_tier": "tier_a_strict",
            "egress_profile": "offline",
            "val_evals_used": 1,
            "max_val_evals": 10,
            "compute_cost": 28.0,
            "max_compute_budget": 100.0,
            "budget_unit": "ccu",
            "active_leases": [{**expiring_lease.model_dump(mode="json"), **ttl_warn}],
            "ttl_warnings": [ttl_warn["ttl_warning"]],
        },
    )
    rendered_text = console.export_text()
    assert "TTL Warning" in rendered_text
    assert "--fresh-lease" in rendered_text
    # LeaseManager: force_fresh refuses while running, rotates when idle,
    # and min_remaining_ttl_s rotates automatically.
    gdb = GlobalLeaseDB(tmp_path / "global_leases.db")
    conn = _StubRemoteConnector(burn_rate=2.73, gpu_shape="L4")
    mgr = LeaseManager(
        gdb,
        "lab-ttl",
        {"colab": conn},
        max_budget=200.0,
        reserve_budget=5.0,
        hard_ttl_s=43200,
        auto_start_reaper=False,
    )
    try:
        h1 = mgr.acquire_warm_worker("colab", ResourceSpec(backend="colab", gpu="L4"))
        mgr.begin_job(h1.lease_id, "job-busy")
        with pytest.raises(RuntimeError, match="still running"):
            mgr.acquire_warm_worker(
                "colab",
                ResourceSpec(backend="colab", gpu="L4"),
                force_fresh=True,
            )

        # Even if TTL is low, a running job prevents automatic rollover.
        old_created = datetime.now(UTC) - timedelta(seconds=42000)
        with gdb._write_tx() as tx:
            rec = gdb.get_lease(h1.lease_id)
            assert rec is not None
            updated = rec.model_copy(update={"created_at": old_created})
            gdb._persist_updated_lease(tx, updated)
        reused_busy = mgr.acquire_warm_worker(
            "colab",
            ResourceSpec(backend="colab", gpu="L4"),
            min_remaining_ttl_s=1800.0,
        )
        assert reused_busy.lease_id == h1.lease_id

        # Once idle, min_remaining_ttl_s triggers automatic rollover to a fresh lease.
        mgr.end_job(h1.lease_id, "job-busy")
        h2 = mgr.acquire_warm_worker(
            "colab",
            ResourceSpec(backend="colab", gpu="L4"),
            min_remaining_ttl_s=1800.0,
        )
        assert h2.lease_id != h1.lease_id
        old_rec = gdb.get_lease(h1.lease_id)
        assert old_rec is not None
        assert old_rec.state == LeaseState.TERMINATED
        assert old_rec.metadata.get("rotated_reason") == "low_remaining_ttl"

        # Explicit force_fresh on idle lease rotates cleanly.
        h3 = mgr.acquire_warm_worker(
            "colab",
            ResourceSpec(backend="colab", gpu="L4"),
            force_fresh=True,
        )
        assert h3.lease_id != h2.lease_id
        mid_rec = gdb.get_lease(h2.lease_id)
        assert mid_rec is not None
        assert mid_rec.state == LeaseState.TERMINATED
        assert mid_rec.metadata.get("rotated_reason") == "fresh_lease_requested"
    finally:
        mgr.release_lab_leases()
        gdb.close()

    # CheckpointMirrorWorker: start outside pre-expiry window, cross boundary,
    # verify sync #2 fires immediately upon window entry with zero back-to-back duplicate.
    remote_ckpt = tmp_path / "remote_ckpt"
    remote_ckpt.mkdir()
    (remote_ckpt / "model.pt").write_bytes(b"weights-v1")
    local_target = tmp_path / "local_ckpt"
    archive_dir = tmp_path / "archive"
    synced_records: list[Any] = []
    probe_calls = 0

    def _probe() -> Any:
        nonlocal probe_calls
        probe_calls += 1
        return probe_checkpoint_directory(remote_ckpt)

    def _pull(staging: Path) -> None:
        staging.mkdir(parents=True, exist_ok=True)
        (staging / "model.pt").write_bytes((remote_ckpt / "model.pt").read_bytes())

    worker = CheckpointMirrorWorker(
        interval_s=3600.0,
        remote_probe_fn=_probe,
        pull_fn=_pull,
        local_target_dir=local_target,
        mirror_archive_dir=archive_dir,
        on_mirror=synced_records.append,
        lab_id="lab-ttl",
        job_id="job-pre-expiry",
        lease_id="lease-pre-expiry",
        remote_path=str(remote_ckpt),
        lease_expires_at_mono=time.monotonic() + 10.6,
        pre_expiry_sync_s=10.0,
    )
    worker.start()
    try:
        _wait_until(lambda: len(synced_records) >= 1, timeout_s=3.0)
        assert (local_target / "model.pt").read_bytes() == b"weights-v1"
        assert len(synced_records) == 1

        (remote_ckpt / "model.pt").write_bytes(b"weights-v2")
        _wait_until(lambda: len(synced_records) >= 2, timeout_s=3.0)
        assert (local_target / "model.pt").read_bytes() == b"weights-v2"

        probes_at_sync2 = probe_calls
        syncs_at_sync2 = len(synced_records)
        # Tightened interval is max(1.0, min(120.0, 10.0 / 5.0)) = 2.0s;
        # verify no duplicate back-to-back sync_once() runs immediately after sync #2.
        time.sleep(0.4)
        assert probe_calls == probes_at_sync2
        assert len(synced_records) == syncs_at_sync2
    finally:
        worker.stop(timeout_s=2.0)


# ---------------------------------------------------------------------------
# High #2: Supervisor counts active CPU ticks alongside stdout for idle watchdog
# ---------------------------------------------------------------------------


def test_high2_supervisor_cpu_activity_prevents_silent_idle_self_destruct(tmp_path: Path) -> None:
    # Case A: Silent CPU-busy child (torch.compile warmup) survives > idle_self_destruct_s.
    busy_state_dir = tmp_path / "sup_busy"
    busy_code = (
        "import time\n"
        "end = time.monotonic() + 3.2\n"
        "acc = 0\n"
        "while time.monotonic() < end:\n"
        "    for i in range(50000):\n"
        "        acc += (i * i) & 255\n"
        "print(f'SILENT_COMPILE_DONE {acc}', flush=True)\n"
    )
    busy_script = render_remote_supervisor_script(
        "job-silent-cpu",
        [sys.executable, "-c", busy_code],
        str(tmp_path),
        heartbeat_s=1,
        idle_self_destruct_s=2,
        hard_ttl_s=30,
        state_dir=str(busy_state_dir),
        term_grace_s=1.0,
    )
    busy_path = tmp_path / "run_busy.py"
    busy_path.write_text(busy_script, encoding="utf-8")
    proc_busy = subprocess.run(
        [sys.executable, str(busy_path)],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert proc_busy.returncode == 0
    busy_state = json.loads((busy_state_dir / "state.json").read_text(encoding="utf-8"))
    assert busy_state["state"] == "SUCCEEDED"
    assert busy_state["exit_code"] == 0
    assert "SILENT_COMPILE_DONE" in (busy_state_dir / "job.log").read_text(encoding="utf-8")

    # Case B: Truly sleeping/hung child with zero output and zero CPU/GPU IS killed by watchdog.
    sleep_state_dir = tmp_path / "sup_sleep"
    sleep_script = render_remote_supervisor_script(
        "job-silent-hung",
        [sys.executable, "-c", "import time; time.sleep(20)"],
        str(tmp_path),
        heartbeat_s=1,
        idle_self_destruct_s=2,
        hard_ttl_s=30,
        state_dir=str(sleep_state_dir),
        term_grace_s=1.0,
    )
    sleep_path = tmp_path / "run_sleep.py"
    sleep_path.write_text(sleep_script, encoding="utf-8")
    proc_sleep = subprocess.run(
        [sys.executable, str(sleep_path)],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert proc_sleep.returncode != 0
    sleep_state = json.loads((sleep_state_dir / "state.json").read_text(encoding="utf-8"))
    assert sleep_state["state"] == "FAILED"
    assert "idle_self_destruct" in str(sleep_state.get("reason") or "")


# ---------------------------------------------------------------------------
# High #3: Lease CCU never double-counted & concurrent session ignores account delta
# ---------------------------------------------------------------------------


def test_high3_lease_cost_never_double_counted_and_concurrent_session_ignores_account_delta(
    sandbox_tmp_dir: Path,
) -> None:
    weave_home = sandbox_tmp_dir / "w"
    paths = LabPaths.for_lab("ccu", weave_home=weave_home)
    _init_minimal_lab(paths, max_budget=200.0)
    conn = _StubRemoteConnector(burn_rate=2.73, gpu_shape="L4", job_state=JobState.RUNNING)
    daemon = LabDaemon(
        paths,
        connectors={"colab": conn},
        sandbox=BwrapSandbox(use_cgroups=False),
        live_log_poll_interval_s=0.0,
    )
    with daemon:
        # Scenario 1: Lease hits 12h TTL & terminates cleanly at 32.76 CCU; later exec status
        # observes JobState.PREEMPTED after a 4h job -> MUST NOT add +10.92 CCU on top!
        res = daemon.handle_exec(
            {"cmd": ["python3", "train.py"], "backend": "colab", "gpu": "L4", "detach": True}
        )
        job_id = str(res["job_id"])
        lease_id = str(res["lease_id"])
        tracked = daemon._jobs[job_id]
        tracked.started_at = time.monotonic() - (4.0 * 3600.0)

        with daemon.global_db._write_tx() as tx:
            rec = daemon.global_db.get_lease(lease_id)
            assert rec is not None
            aged = rec.model_copy(
                update={"created_at": datetime.now(UTC) - timedelta(hours=12, minutes=1)}
            )
            daemon.global_db._persist_updated_lease(tx, aged)

        assert daemon.lease_manager.terminate_lease(lease_id, final_state=LeaseState.TERMINATED)
        settled_before = daemon.global_db.get_lease(lease_id)
        assert settled_before is not None
        assert settled_before.estimated_cost == pytest.approx(12.0 * 2.73, abs=0.02)

        conn.set_job_state(JobState.PREEMPTED)
        st = daemon.handle_exec({"action": "status", "job_id": job_id})
        assert st["state"] == "PREEMPTED"

        settled_after = daemon.global_db.get_lease(lease_id)
        assert settled_after is not None
        assert settled_after.estimated_cost == pytest.approx(
            settled_before.estimated_cost, abs=1e-6
        )

        # Scenario 2: Live reused lease (4h old, prev_cost=10.0) finishing a 3h job settles to
        # wall-clock 4h * 2.73 (~10.92), NEVER prev_cost + job_cost (10.0 + 8.19 = 18.19).
        conn.set_job_state(JobState.RUNNING)
        res2 = daemon.handle_exec(
            {"cmd": ["python3", "train2.py"], "backend": "colab", "gpu": "L4", "detach": True}
        )
        job2 = str(res2["job_id"])
        lease2 = str(res2["lease_id"])
        daemon._jobs[job2].started_at = time.monotonic() - (3.0 * 3600.0)
        with daemon.global_db._write_tx() as tx:
            rec2 = daemon.global_db.get_lease(lease2)
            assert rec2 is not None
            aged2 = rec2.model_copy(
                update={
                    "created_at": datetime.now(UTC) - timedelta(hours=4),
                    "estimated_cost": 10.0,
                }
            )
            daemon.global_db._persist_updated_lease(tx, aged2)

        conn.set_job_state(JobState.SUCCEEDED)
        st2 = daemon.handle_exec({"action": "status", "job_id": job2})
        assert st2["state"] == "SUCCEEDED"
        rec2_after = daemon.global_db.get_lease(lease2)
        assert rec2_after is not None
        assert rec2_after.estimated_cost == pytest.approx(4.0 * 2.73, abs=0.05)
        assert rec2_after.estimated_cost < 12.0

    # Part B: ColabConnector.watchdog_tick ignores account-wide realized_delta_cu when
    # concurrent sessions overlapped (sticky _lease_saw_concurrent).
    cfg = ColabConfig(max_ccu=10.0, reserve_ccu=20.0, eval_grace_ccu=1.5)
    colab_conn = ColabConnector(cfg)
    handle = WorkerHandle(
        lease_id="lease-concurrent",
        backend="colab",
        worker_ref="weave-conc",
        gpu_shape="L4",
        burn_rate_per_hr=2.73,
        metadata={"hard_ttl_s": 43200, "initial_balance_cu": 200.0},
    )
    colab_conn._lease_started_mono[handle.lease_id] = time.monotonic() - 360.0  # ~0.27 CCU
    probes = iter(
        [
            # Tick 1: 2 active assignments, account-wide realized_delta_cu=15.0 (> max_ccu=10.0)
            {
                "balance_cu": 185.0,
                "active_assignments": 2,
                "realized_delta_cu": 15.0,
                "session_listed": True,
            },
            # Tick 2: external session ended (active_assignments=1), realized_delta_cu still 15.0
            {
                "balance_cu": 185.0,
                "active_assignments": 1,
                "realized_delta_cu": 15.0,
                "session_listed": True,
            },
        ]
    )
    def _probe_next(handle: WorkerHandle) -> dict[str, Any]:
        return next(probes)

    colab_conn._probe_budget_single = _probe_next  # type: ignore[method-assign]
    terminated: list[str] = []

    def _record_terminate(handle: WorkerHandle) -> None:
        terminated.append(handle.lease_id)

    colab_conn.terminate = _record_terminate  # type: ignore[method-assign]

    assert colab_conn.watchdog_tick(handle) is False
    assert handle.lease_id in colab_conn._lease_saw_concurrent
    assert colab_conn.watchdog_tick(handle) is False
    assert terminated == []


# ---------------------------------------------------------------------------
# Medium #4: Bounded eval budget grace window preserves strict reserve_budget floor
# ---------------------------------------------------------------------------


def test_medium4_eval_budget_grace_preserves_reserve_floor() -> None:
    cfg = ColabConfig(max_ccu=10.0, reserve_ccu=20.0, eval_grace_ccu=1.5)
    colab_conn = ColabConnector(cfg)
    handle = WorkerHandle(
        lease_id="lease-eval-grace",
        backend="colab",
        worker_ref="weave-eval",
        gpu_shape="L4",
        burn_rate_per_hr=2.73,
        metadata={"hard_ttl_s": 43200, "initial_balance_cu": 120.0},
    )
    terminated: list[str] = []

    def _record_terminate(handle: WorkerHandle) -> None:
        terminated.append(handle.lease_id)

    colab_conn.terminate = _record_terminate  # type: ignore[method-assign]

    probe_payload: dict[str, Any] = {
        "balance_cu": 100.0,
        "spent_ccu": 10.8,  # +0.8 over max_ccu=10.0, within +1.5 eval grace
        "session_listed": True,
    }

    def _probe_payload(handle: WorkerHandle) -> dict[str, Any]:
        return dict(probe_payload)

    colab_conn._probe_budget_single = _probe_payload  # type: ignore[method-assign]

    # Inside eval grace: +0.8 overshoot allowed.
    with colab_conn.eval_budget_grace(handle.lease_id):
        assert colab_conn.watchdog_tick(handle) is False
        assert terminated == []

        # Bounded grace: +1.6 overshoot (>= 11.5) DOES trip even during eval.
        probe_payload["spent_ccu"] = 11.6
        assert colab_conn.watchdog_tick(handle) is True
        assert terminated == [handle.lease_id]

    # Reset and verify reserve_ccu STILL trips immediately inside eval grace.
    colab_conn.reset_stop()
    terminated.clear()
    probe_payload["spent_ccu"] = 5.0
    probe_payload["balance_cu"] = 19.5  # <= reserve_ccu=20.0
    with colab_conn.eval_budget_grace(handle.lease_id):
        assert colab_conn.watchdog_tick(handle) is True
        assert terminated == [handle.lease_id]
        assert "reserve_ccu" in (colab_conn.budget_tripped_reason or "")

    # Reset and verify strict max_ccu resumes immediately after exiting eval grace.
    colab_conn.reset_stop()
    terminated.clear()
    probe_payload["balance_cu"] = 100.0
    probe_payload["spent_ccu"] = 10.8
    assert colab_conn.watchdog_tick(handle) is True
    assert terminated == [handle.lease_id]


# ---------------------------------------------------------------------------
# Medium #5: Host-side detached job log tailing, full untruncated argv, weave web live ingestion
# ---------------------------------------------------------------------------


def test_medium5_live_jobs_host_poller_full_argv_and_web_live_ingestion(
    sandbox_tmp_dir: Path,
) -> None:
    weave_home = sandbox_tmp_dir / "w"
    labs_root = weave_home / "labs"
    paths = LabPaths.for_lab("live", weave_home=weave_home)
    _init_minimal_lab(paths, max_budget=100.0)

    conn = _StubRemoteConnector(burn_rate=2.73, gpu_shape="L4", job_state=JobState.RUNNING)
    daemon = LabDaemon(
        paths,
        connectors={"colab": conn},
        sandbox=BwrapSandbox(use_cgroups=False),
        live_log_poll_interval_s=0.08,
    )

    # Construct >600-char CLI command where `--epochs 10` sits well past 500 chars.
    long_flag = "--extra-config=" + ("x" * 540)
    cmd = ["python3", "train.py", long_flag, "--model", "v7_hybrid", "--epochs", "10"]
    assert len(" ".join(cmd)) > 560

    with daemon:
        cursor = _init_poll_cursor_sync(paths, paths.lab_home.name)
        res = daemon.handle_exec(
            {
                "cmd": cmd,
                "backend": "colab",
                "gpu": "L4",
                "detach": True,
                "checkpoint_dir": "work/ckpts_v7",
            }
        )
        job_id = str(res["job_id"])
        assert res["lease_age_s"] >= 0.0
        assert res["remaining_ttl_s"] > 40000.0
        assert res["ttl_warning"] is None

        conn.append_log(
            job_id,
            (
                "Model: v7_hybrid (14.2M params)\n"
                "[ep 01] step 50/200 | loss=0.4210 | lr=1.00e-03\n"
                "[ep 01] step 100/200 | loss=0.3120 | lr=8.00e-04\n"
                "Epoch 1 complete | loss=0.2900 | val_r=0.8123 | tr=12.4s\n"
            ),
        )

        json_path = paths.live_jobs_dir / f"{job_id}.json"
        log_path = paths.live_jobs_dir / f"{job_id}.log"
        _wait_until(
            lambda: (
                log_path.is_file()
                and json_path.is_file()
                and "val_r=0.8123" in log_path.read_text(encoding="utf-8")
                and json.loads(json_path.read_text(encoding="utf-8")).get("log_offset", 0) > 0
            ),
            timeout_s=4.0,
        )

        # Verify 0o600 permissions & untruncated command_line in Zone 1 live_jobs.
        assert stat.S_IMODE(json_path.stat().st_mode) == 0o600
        assert stat.S_IMODE(log_path.stat().st_mode) == 0o600
        state_doc = json.loads(json_path.read_text(encoding="utf-8"))
        assert "--epochs 10" in state_doc["command_line"]
        assert state_doc["gpu_stats"]["gpu_name"] == "NVIDIA L4"

        # Symlink inside live_jobs/ must be strictly ignored.
        outside = sandbox_tmp_dir / "secret.json"
        outside.write_text(json.dumps({"job_id": "evil-job", "state": "RUNNING"}), encoding="utf-8")
        os.symlink(outside, paths.live_jobs_dir / "evil-job.json")
        snap = _read_live_jobs_snapshot(paths)
        assert job_id in snap
        assert "evil-job" not in snap

        # Polling cursor emits `job_telemetry` event on live_jobs updates.
        polled_events = _poll_sqlite_changes_sync(paths, paths.lab_home.name, cursor)
        assert any(ev_type == "job_telemetry" for ev_type, _ in polled_events)

        # Zero turns recorded in LabDB, yet `get_lab_live` renders live job, steps,
        # epochs, and total_epochs=10 directly from live_jobs/.
        live = asyncio.run(get_lab_live(labs_root, paths.lab_home.name))
        assert live["active_job"] is not None
        assert live["active_job"]["job_id"] == job_id
        assert live["active_job"]["state"] == "RUNNING"
        assert live["active_job"]["gpu_name"] == "NVIDIA L4"
        assert live["active_job"]["gpu_util_pct"] == pytest.approx(92.0)

        training = live["training"]
        assert training["total_epochs"] == 10
        assert len(training["step_points"]) == 2
        assert training["step_points"][-1]["step"] == 100
        assert len(training["epoch_points"]) == 1
        assert training["epoch_points"][0]["val_score"] == pytest.approx(0.8123)


# ---------------------------------------------------------------------------
# Low #7: Tier B `agy` clean-room caveat notice & `live_jobs` deny rule
# ---------------------------------------------------------------------------


def test_low7_agy_isolation_notice_and_live_jobs_denied(tmp_path: Path) -> None:
    weave_home = tmp_path / "weave_home"
    paths = LabPaths.for_lab("agy-notice-lab", weave_home=weave_home)
    paths.ensure_dirs(create_worktree=True)

    fake_agy = tmp_path / "fake_agy.sh"
    fake_agy.write_text(
        '#!/usr/bin/env bash\necho \'{"type":"result","result":"ok"}\'\n',
        encoding="utf-8",
    )
    fake_agy.chmod(0o755)

    ctx = AgentContext(
        lab_id=paths.lab_home.name,
        phase="research",
        episode_id=1,
        worktree_dir=paths.worktree_dir,
        host_state_dir=paths.lab_home / "agent_state",
        broker_sock=paths.run_dir / "broker.sock",
        broker_token="tok",
        sandbox=BwrapSandbox(use_cgroups=False),
        session_mode="episodic",
        user_prompt="test",
        initial_meter=MeterSnapshot(primary_metric="pearson_r"),
        cli_binary=str(fake_agy),
    )

    settings_obj = json.loads(_build_agy_settings_json(ctx))
    deny_rules = settings_obj["permissions"]["deny"]
    assert any("live_jobs" in rule for rule in deny_rules)

    events: list[TurnEvent] = []
    adapter = AgyAdapter()
    result = adapter.run_session(ctx, on_event=events.append)
    assert result.status == "completed"
    event_types = [ev.event_type for ev in events]
    assert "session_started" in event_types
    notices = [ev for ev in events if ev.event_type == "isolation_notice"]
    assert len(notices) == 1
    assert event_types.index("session_started") < event_types.index("isolation_notice")
    assert notices[0].turn_index is None
    assert AGY_TIER_B_CLEANROOM_CAVEAT in notices[0].message
    assert notices[0].isolation_tier == IsolationTier.TIER_B_EXTERNAL_OAUTH

    # on_event=None fast path must succeed cleanly.
    res_quiet = adapter.run_session(ctx, on_event=None)
    assert res_quiet.status == "completed"


# ---------------------------------------------------------------------------
# R2 #6: Multi-GPU liveness & sub-threshold CPU tick accumulation in supervisor
# ---------------------------------------------------------------------------


def _write_fake_nvidia_smi(
    bin_dir: Path,
    *,
    gpu_csv: str,
    apps_csv: str,
    state_json_path: Path | None = None,
) -> None:
    bin_dir.mkdir(parents=True, exist_ok=True)
    script_path = bin_dir / "nvidia-smi"
    script_path.write_text(
        (
            "#!/usr/bin/env python3\n"
            "import json, sys\n"
            "from pathlib import Path\n"
            f"gpu_csv = {gpu_csv!r}\n"
            f"apps_csv = {apps_csv!r}\n"
            f"state_path = {str(state_json_path) if state_json_path else None!r}\n"
            "args = ' '.join(sys.argv[1:])\n"
            "if '--query-gpu=' in args:\n"
            "    sys.stdout.write(gpu_csv)\n"
            "elif '--query-compute-apps=' in args:\n"
            "    out = apps_csv\n"
            "    if '{CHILD_PID}' in out and state_path:\n"
            "        p = Path(state_path)\n"
            "        if p.is_file():\n"
            "            cpid = json.loads(p.read_text()).get('child_pid')\n"
            "            if cpid:\n"
            "                out = out.replace('{CHILD_PID}', str(cpid))\n"
            "    sys.stdout.write(out)\n"
        ),
        encoding="utf-8",
    )
    script_path.chmod(0o755)


def test_r2_6_supervisor_multi_gpu_liveness_and_subthreshold_cpu_ticks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Part A: Unit checks on rendered supervisor helpers (_probe_gpu_stats & _pgid_gpu_active).
    rendered = render_remote_supervisor_script(
        "job-gpu-unit",
        [sys.executable, "-c", "print('ok')"],
        str(tmp_path),
        state_dir=str(tmp_path / "sup_unit"),
    )
    sup_ns: dict[str, Any] = {"__name__": "weave_supervisor_unit_test"}
    exec(compile(rendered, "supervisor_unit.py", "exec"), sup_ns)

    fake_gpu_out = ""
    fake_apps_out = ""

    def _fake_subproc_run(argv: Sequence[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        joined = " ".join(argv)
        if "--query-gpu=" in joined:
            return subprocess.CompletedProcess(argv, 0, stdout=fake_gpu_out, stderr="")
        if "--query-compute-apps=" in joined:
            return subprocess.CompletedProcess(argv, 0, stdout=fake_apps_out, stderr="")
        return subprocess.CompletedProcess(argv, 1, stdout="", stderr="unexpected")

    with monkeypatch.context() as mp:
        mp.setattr(sup_ns["subprocess"], "run", _fake_subproc_run)

        # Multi-GPU: GPU 0 idle (0%), GPU 1 active (90%) -> summary selects GPU 1.
        fake_gpu_out = (
            "GPU-0000, Tesla T4, 100, 15360, 0\n"
            "GPU-1111, NVIDIA L4, 12000, 23034, 90\n"
        )
        stats = sup_ns["_probe_gpu_stats"]()
        assert stats["gpu_name"] == "NVIDIA L4"
        assert stats["gpu_util_pct"] == pytest.approx(90.0)
        assert len(stats["gpus"]) == 2

        # pgid bound to active GPU 1 -> True.
        fake_apps_out = "2001, GPU-1111\n"
        assert sup_ns["_pgid_gpu_active"]({2001}, stats) is True

        # Unrelated PID on active GPU 0 while pgid is on idle GPU 1 -> False.
        fake_gpu_out = (
            "GPU-0000, Tesla T4, 8000, 15360, 92\n"
            "GPU-1111, NVIDIA L4, 200, 23034, 0\n"
        )
        stats_flip = sup_ns["_probe_gpu_stats"]()
        fake_apps_out = "9999, GPU-0000\n2001, GPU-1111\n"
        assert sup_ns["_pgid_gpu_active"]({2001}, stats_flip) is False

        # [N/A] / [Not Supported] fields must not crash and must omit missing numeric keys.
        fake_gpu_out = "GPU-0000, Tesla T4, [N/A], [Not Supported], [N/A]\n"
        na_stats = sup_ns["_probe_gpu_stats"]()
        assert na_stats["gpu_name"] == "Tesla T4"
        assert "gpu_util_pct" not in na_stats
        assert "vram_total_mb" not in na_stats
        assert sup_ns["_pgid_gpu_active"]({2001}, na_stats) is False

    # Part B: End-to-end subprocess supervisor with fake nvidia-smi on PATH.
    # Case 1: Child PID on idle GPU 1 while unrelated PID keeps GPU 0 busy -> idles out.
    bin_idle = tmp_path / "bin_idle"
    state_idle_dir = tmp_path / "sup_gpu_idle"
    _write_fake_nvidia_smi(
        bin_idle,
        gpu_csv="GPU-0000, Tesla T4, 9000, 15360, 88\nGPU-1111, NVIDIA L4, 100, 23034, 0\n",
        apps_csv="999999, GPU-0000\n{CHILD_PID}, GPU-1111\n",
        state_json_path=state_idle_dir / "state.json",
    )
    idle_script = render_remote_supervisor_script(
        "job-gpu-idle",
        [sys.executable, "-c", "import time; time.sleep(20)"],
        str(tmp_path),
        heartbeat_s=1,
        idle_self_destruct_s=2,
        hard_ttl_s=20,
        state_dir=str(state_idle_dir),
        term_grace_s=0.5,
    )
    idle_py = tmp_path / "run_gpu_idle.py"
    idle_py.write_text(idle_script, encoding="utf-8")
    env_idle = {**os.environ, "PATH": f"{bin_idle}:{os.environ.get('PATH', '')}"}
    proc_idle = subprocess.run(
        [sys.executable, str(idle_py)],
        env=env_idle,
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert proc_idle.returncode != 0
    assert (state_idle_dir / "state.json").is_file(), (
        f"rc={proc_idle.returncode} stderr={proc_idle.stderr!r} stdout={proc_idle.stdout!r}"
    )
    st_idle = json.loads((state_idle_dir / "state.json").read_text(encoding="utf-8"))
    assert st_idle["state"] == "FAILED"
    assert "idle_self_destruct" in str(st_idle.get("reason") or "")

    # Case 2: Child PID on active GPU 1 while GPU 0 is 0% -> survives > idle_self_destruct_s.
    bin_act = tmp_path / "bin_act"
    state_act_dir = tmp_path / "sup_gpu_act"
    _write_fake_nvidia_smi(
        bin_act,
        gpu_csv="GPU-0000, Tesla T4, 100, 15360, 0\nGPU-1111, NVIDIA L4, 14000, 23034, 91\n",
        apps_csv="{CHILD_PID}, GPU-1111\n",
        state_json_path=state_act_dir / "state.json",
    )
    act_script = render_remote_supervisor_script(
        "job-gpu-act",
        [sys.executable, "-c", "import time; time.sleep(3.2); print('GPU1_OK', flush=True)"],
        str(tmp_path),
        heartbeat_s=1,
        idle_self_destruct_s=2,
        hard_ttl_s=20,
        state_dir=str(state_act_dir),
        term_grace_s=0.5,
    )
    act_py = tmp_path / "run_gpu_act.py"
    act_py.write_text(act_script, encoding="utf-8")
    env_act = {**os.environ, "PATH": f"{bin_act}:{os.environ.get('PATH', '')}"}
    proc_act = subprocess.run(
        [sys.executable, str(act_py)],
        env=env_act,
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert proc_act.returncode == 0
    st_act = json.loads((state_act_dir / "state.json").read_text(encoding="utf-8"))
    assert st_act["state"] == "SUCCEEDED"
    assert st_act["gpu_stats"]["gpu_name"] == "NVIDIA L4"
    assert "GPU1_OK" in (state_act_dir / "job.log").read_text(encoding="utf-8")

    # Part C: Sub-threshold CPU ticks (< 5 per probe, >= 5 cumulative) keep child alive.
    tick_state_dir = tmp_path / "sup_sub_ticks"
    tick_script = render_remote_supervisor_script(
        "job-sub-ticks",
        [sys.executable, "-c", "import time; time.sleep(3.2); print('TICKS_OK', flush=True)"],
        str(tmp_path),
        heartbeat_s=1,
        idle_self_destruct_s=2,
        hard_ttl_s=20,
        state_dir=str(tick_state_dir),
        term_grace_s=0.5,
    )
    tick_ns: dict[str, Any] = {"__name__": "weave_supervisor_ticks_test"}
    exec(compile(tick_script, "supervisor_ticks.py", "exec"), tick_ns)
    tick_counter = {"val": 0}

    def _slow_cpu_ticks(child_pid: int, _pgid: int) -> tuple[set[int], int]:
        cur = tick_counter["val"]
        tick_counter["val"] += 2  # Strictly < 5 per probe!
        return ({child_pid}, cur)

    with monkeypatch.context() as mp:
        mp.setattr(tick_ns["signal"], "signal", lambda *_a, **_kw: None)
        mp.setitem(tick_ns, "_pgid_pids_and_cpu_ticks", _slow_cpu_ticks)
        mp.setitem(tick_ns, "_probe_gpu_stats", dict)
        mp.setitem(tick_ns, "_pgid_gpu_active", lambda *_a: False)

        rc = tick_ns["_run"]()
    assert rc == 0
    st_ticks = json.loads((tick_state_dir / "state.json").read_text(encoding="utf-8"))
    assert st_ticks["state"] == "SUCCEEDED"
    assert "TICKS_OK" in (tick_state_dir / "job.log").read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# R1 #3 & R3 #1: BlindedGrader eval_budget_grace coverage & cleanup
# ---------------------------------------------------------------------------


class _GraceCheckingColabConnector(ColabConnector):
    """ColabConnector subclass with local-FS remote simulation recording grace refcounts."""

    def __init__(
        self,
        remote_root: Path,
        cfg: ColabConfig | None = None,
    ) -> None:
        super().__init__(cfg or ColabConfig(max_ccu=10.0, reserve_ccu=10.0, eval_grace_ccu=1.5))
        self.remote_root = remote_root
        self.remote_root.mkdir(parents=True, exist_ok=True)
        self.grace_observations: list[tuple[str, int]] = []
        self.fail_on_prepare = False
        self.fail_on_submit = False
        self.fail_on_ckpt_stage_out = False
        self.on_ckpt_stage_out: Any = None
        self._submitted_jobs: dict[str, JobSpec] = {}
        self._handles: dict[str, WorkerHandle] = {}

    def _map_remote(self, remote_path: str) -> Path:
        rel = remote_path.lstrip("/")
        return self.remote_root / rel

    def seed_remote_dir(self, remote_dir: str, local_dir: Path) -> None:
        dst = self._map_remote(remote_dir)
        dst.mkdir(parents=True, exist_ok=True)
        for p in local_dir.iterdir():
            if p.is_file():
                (dst / p.name).write_bytes(p.read_bytes())

    def _record_grace(self, step: str, lease_id: str) -> None:
        with self._lock:
            cnt = self._active_eval_leases.get(lease_id, 0)
        self.grace_observations.append((step, cnt))

    def probe(self, spec: ResourceSpec) -> CapacityQuote:
        return CapacityQuote(
            backend="colab",
            available=True,
            gpu_shape=spec.gpu or "L4",
            estimated_burn_rate_per_hr=2.73,
            available_budget=150.0,
        )

    def provision(
        self,
        spec: ResourceSpec,
        *,
        lease_id: str,
        hard_ttl_s: int = 43200,
        idle_reap_s: int = 900,
    ) -> WorkerHandle:
        handle = WorkerHandle(
            lease_id=lease_id,
            backend="colab",
            worker_ref=f"grace-colab-{lease_id}",
            gpu_shape=spec.gpu or "L4",
            work_dir="/content/weave",
            burn_rate_per_hr=2.73,
            metadata={"hard_ttl_s": hard_ttl_s, "idle_reap_s": idle_reap_s},
        )
        self._handles[lease_id] = handle
        return handle

    def heartbeat(self, handle: WorkerHandle) -> HeartbeatStatus:
        return HeartbeatStatus(
            lease_id=handle.lease_id,
            alive=handle.lease_id in self._handles,
            remaining_budget=150.0,
        )

    def clean_remote_pgids(self, handle: WorkerHandle) -> int:
        self._record_grace("clean_remote_pgids", handle.lease_id)
        return 0

    def prepare_isolated_eval_dir(self, handle: WorkerHandle, eval_tag: int | str) -> str:
        self._record_grace("prepare_isolated_eval_dir", handle.lease_id)
        if self.fail_on_prepare:
            raise RuntimeError("simulated prepare_isolated_eval_dir failure")
        rdir = f"/content/weave/.weave_evals/eval_{eval_tag}"
        self._map_remote(rdir).mkdir(parents=True, exist_ok=True)
        return rdir

    def remove_remote_dir(self, handle: WorkerHandle, remote_dir: str) -> None:
        self._record_grace("remove_remote_dir", handle.lease_id)

    def stage_in(
        self,
        handle: WorkerHandle,
        local_src: Path,
        remote_dst: str,
        *,
        cache_sha256: str | None = None,
        exclude_dirs: frozenset[str] = frozenset(),
    ) -> StageManifest:
        self._record_grace("stage_in", handle.lease_id)
        dst = self._map_remote(remote_dst)
        if local_src.is_file():
            dst.parent.mkdir(parents=True, exist_ok=True)
            data = local_src.read_bytes()
            dst.write_bytes(data)
            return StageManifest(
                remote_path=remote_dst,
                local_path=local_src,
                sha256="0" * 64,
                total_bytes=len(data),
                file_count=1,
            )
        dst.mkdir(parents=True, exist_ok=True)
        total_b = 0
        file_cnt = 0
        for item in local_src.rglob("*"):
            if item.is_file():
                rel = item.relative_to(local_src)
                out = dst / rel
                out.parent.mkdir(parents=True, exist_ok=True)
                data = item.read_bytes()
                out.write_bytes(data)
                total_b += len(data)
                file_cnt += 1
        return StageManifest(
            remote_path=remote_dst,
            local_path=local_src,
            sha256="0" * 64,
            total_bytes=total_b,
            file_count=file_cnt,
        )

    def submit(self, handle: WorkerHandle, job: JobSpec) -> JobRef:
        self._record_grace("submit", handle.lease_id)
        self._submitted_jobs[job.job_id] = job
        return JobRef(
            job_id=job.job_id,
            lease_id=handle.lease_id,
            backend="colab",
            worker_ref=handle.worker_ref,
            work_dir=handle.work_dir,
        )

    def poll(self, ref: JobRef) -> JobStatus:
        self._record_grace("poll", ref.lease_id)
        if self.fail_on_submit:
            return JobStatus(
                job_id=ref.job_id,
                state=JobState.FAILED,
                exit_code=1,
                error="simulated predict.py failure",
            )
        job = self._submitted_jobs[ref.job_id]
        cmd = job.cmd
        in_arg = cmd[cmd.index("--input") + 1]
        out_arg = cmd[cmd.index("--output") + 1]
        df = pd.read_parquet(self._map_remote(in_arg))
        out_path = self._map_remote(out_arg)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(
            {"row_id": df["row_id"].tolist(), "target": np.full(len(df), 0.5, dtype=np.float64)}
        ).to_parquet(out_path, index=False)
        return JobStatus(job_id=ref.job_id, state=JobState.SUCCEEDED, exit_code=0)

    def tail_logs(self, ref: JobRef, offset: int = 0, max_bytes: int = 65536) -> tuple[bytes, int]:
        return b"", offset

    def stage_out(
        self,
        handle: WorkerHandle,
        remote_src: str,
        local_dst: Path,
        *,
        anchor_root: Path | None = None,
    ) -> VerifiedManifest:
        _ = anchor_root
        is_ckpt = "trained_ckpt" in remote_src
        self._record_grace("stage_out_ckpt" if is_ckpt else "stage_out_preds", handle.lease_id)
        if is_ckpt and self.on_ckpt_stage_out is not None:
            self.on_ckpt_stage_out(handle)
        if is_ckpt and self.fail_on_ckpt_stage_out:
            raise RuntimeError("simulated checkpoint download failure")
        src = self._map_remote(remote_src)
        if src.is_file():
            local_dst.parent.mkdir(parents=True, exist_ok=True)
            local_dst.write_bytes(src.read_bytes())
            return VerifiedManifest(
                remote_path=remote_src,
                local_path=local_dst,
                sha256="0" * 64,
                total_bytes=src.stat().st_size,
            )
        local_dst.mkdir(parents=True, exist_ok=True)
        total_b = 0
        for item in src.iterdir():
            if item.is_file():
                (local_dst / item.name).write_bytes(item.read_bytes())
                total_b += item.stat().st_size
        return VerifiedManifest(
            remote_path=remote_src,
            local_path=local_dst,
            sha256="0" * 64,
            total_bytes=total_b,
        )

    def terminate(self, handle: WorkerHandle) -> None:
        self._handles.pop(handle.lease_id, None)

    def list_leases(self) -> list[WorkerHandle]:
        return list(self._handles.values())


def _build_grader_fixture(
    base_dir: Path,
    connector: ComputeConnector,
) -> tuple[LabPaths, BlindedGrader, LeaseManager, GlobalLeaseDB, LedgerStore, LabDB]:
    paths = LabPaths.for_lab("grader-grace-lab", weave_home=base_dir / "w")
    paths.ensure_dirs(create_worktree=True)

    rng = np.random.default_rng(7)
    bases = np.array(["A", "C", "G", "T"])
    seqs_tr = ["".join(bases[rng.integers(0, 4, size=24)].tolist()) for _ in range(10)]
    seqs_va = ["".join(bases[rng.integers(0, 4, size=24)].tolist()) for _ in range(10)]
    raw_dir = paths.lab_home / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    tr_path = raw_dir / "train.parquet"
    va_path = raw_dir / "val.parquet"
    pd.DataFrame(
        {
            "row_id": [f"tr_{i}" for i in range(10)],
            "sequence": seqs_tr,
            "feat_id": [f"f_{i // 2}" for i in range(10)],
            "chrom": ["chr1"] * 10,
            "sense": ["+"] * 10,
            "target": [0.1 * i for i in range(10)],
        }
    ).to_parquet(tr_path, index=False)
    pd.DataFrame(
        {
            "row_id": [f"va_{i}" for i in range(10)],
            "sequence": seqs_va,
            "feat_id": [f"vf_{i // 2}" for i in range(10)],
            "chrom": ["chr2"] * 10,
            "sense": ["+"] * 10,
            "target": [0.1 * i + 0.02 for i in range(10)],
        }
    ).to_parquet(va_path, index=False)
    prepared = TASK.prepare_dataset(
        DatasetBundle(train_path=tr_path, val_path=va_path),
        public_dir=paths.lab_home / "public",
        sealed_dir=paths.sealed_dir,
        seed=7,
    )
    (paths.worktree_dir / "predict.py").write_text("print('stub')\n", encoding="utf-8")

    policy = CampaignPolicy(
        lab_id=paths.lab_home.name,
        task_name="seq2function",
        primary_metric="fragment_all.pearson_r",
        higher_is_better=True,
        feedback_mode=FeedbackMode.FULL,
        eval_isolation_mode=EvalIsolationMode.STRICT_BLIND,
        isolation_tier=IsolationTier.TIER_A_STRICT,
        egress_profile=EgressProfile.OFFLINE,
        allowed_backends=["local", "colab"],
        allowed_gpus=["T4", "L4"],
        allow_high_burn=True,
        max_compute_budget=100.0,
        reserve_budget=10.0,
        max_val_evals=10,
        rc_consistency_enabled=False,
    )
    atomic_write_text(paths.policy_path, policy.model_dump_json(indent=2) + "\n", mode=0o600)
    atomic_write_text(
        paths.policy_sha256_path, f"{policy.canonical_sha256()}  policy.json\n", mode=0o600
    )

    db = LabDB(paths.db_path)
    db.set_meta("prepared_splits", prepared.model_dump(mode="json"))
    ledger = LedgerStore(paths, db, policy.feedback_mode)
    ledger.append_event("event", policy.lab_id, {"lab_id": policy.lab_id})
    ledger.refresh_ro_mirror()

    gdb = GlobalLeaseDB(paths.global_leases_db)
    lease_mgr = LeaseManager(
        gdb,
        policy.lab_id,
        {"colab": connector},
        max_budget=100.0,
        reserve_budget=10.0,
        auto_start_reaper=False,
    )
    ws = WorkspaceManager(paths)
    grader = BlindedGrader(
        paths,
        policy,
        TASK,
        BwrapSandbox(use_cgroups=False),
        ws,
        ledger,
        lease_mgr,
        prepared_splits=prepared,
        n_bootstrap_resamples=20,
        remote_poll_interval_s=0.01,
    )
    return paths, grader, lease_mgr, gdb, ledger, db


def test_r1_3_r3_1_grader_eval_budget_grace_spans_eval_and_ckpt_download_and_cleans_up_on_errors(
    sandbox_tmp_dir: Path,
) -> None:
    conn = _GraceCheckingColabConnector(sandbox_tmp_dir / "remote_fs")
    seed_dir = sandbox_tmp_dir / "seed_ckpt"
    seed_dir.mkdir()
    (seed_dir / "weights.pt").write_bytes(b"ckpt-bytes")
    conn.seed_remote_dir("/content/trained_ckpt", seed_dir)

    _paths, grader, lease_mgr, gdb, _ledger, db = _build_grader_fixture(sandbox_tmp_dir, conn)
    try:
        warm = lease_mgr.acquire_warm_worker("colab", ResourceSpec(backend="colab", gpu="L4"))
        # Verify watchdog_tick does NOT trip during checkpoint download under +0.8 overshoot.
        def _probe_overshoot(handle: WorkerHandle) -> dict[str, Any]:
            return {
                "balance_cu": 100.0,
                "spent_ccu": 10.8,
                "session_listed": True,
            }

        conn._probe_budget_single = _probe_overshoot  # type: ignore[method-assign]
        watchdog_results_during_ckpt: list[bool] = []
        conn.on_ckpt_stage_out = lambda h: watchdog_results_during_ckpt.append(
            conn.watchdog_tick(h)
        )

        raw, _ = grader.run_val_eval(
            EvalRequest(
                phase="research",
                checkpoint="remote:/content/trained_ckpt",
                backend="colab",
                gpu="L4",
            )
        )
        assert raw.eval_id == 1
        assert watchdog_results_during_ckpt == [False]
        # Refcount >= 1 at every remote step, including clean_remote_pgids and stage_out_ckpt.
        steps = dict(conn.grace_observations)
        for key in (
            "clean_remote_pgids",
            "prepare_isolated_eval_dir",
            "stage_in",
            "submit",
            "poll",
            "stage_out_preds",
            "remove_remote_dir",
            "stage_out_ckpt",
        ):
            assert steps[key] >= 1, f"Missing grace protection at {key}: {conn.grace_observations}"
        # Refcount must return to 0 after run_val_eval completes.
        assert warm.lease_id not in conn._active_eval_leases

        # Exception paths: prepare_isolated_eval_dir, submit/predict.py, and download ckpt.
        conn.on_ckpt_stage_out = None
        conn.fail_on_prepare = True
        with pytest.raises(RuntimeError, match="prepare_isolated_eval_dir"):
            grader.run_val_eval(
                EvalRequest(
                    phase="research",
                    checkpoint="remote:/content/trained_ckpt",
                    backend="colab",
                    gpu="L4",
                )
            )
        assert warm.lease_id not in conn._active_eval_leases
        conn.fail_on_prepare = False

        conn.fail_on_submit = True
        with pytest.raises(Exception, match=r"predict\.py failed"):
            grader.run_val_eval(
                EvalRequest(
                    phase="research",
                    checkpoint="remote:/content/trained_ckpt",
                    backend="colab",
                    gpu="L4",
                )
            )
        assert warm.lease_id not in conn._active_eval_leases
        conn.fail_on_submit = False

        conn.fail_on_ckpt_stage_out = True
        with pytest.raises(RuntimeError, match="checkpoint download"):
            grader.run_val_eval(
                EvalRequest(
                    phase="research",
                    checkpoint="remote:/content/trained_ckpt",
                    backend="colab",
                    gpu="L4",
                )
            )
        assert warm.lease_id not in conn._active_eval_leases

        # _pull_remote_checkpoint_from_warm: exception cleanup + success path.
        with pytest.raises(RuntimeError, match="checkpoint download"):
            grader._pull_remote_checkpoint_from_warm(
                conn,
                warm,
                "/content/trained_ckpt",
                99,
                sandbox_tmp_dir / "pull_err",
            )
        assert warm.lease_id not in conn._active_eval_leases

        conn.fail_on_ckpt_stage_out = False
        conn.grace_observations.clear()
        pulled = grader._pull_remote_checkpoint_from_warm(
            conn,
            warm,
            "/content/trained_ckpt",
            100,
            sandbox_tmp_dir / "pull_ok",
        )
        assert (pulled / "weights.pt").read_bytes() == b"ckpt-bytes"
        assert dict(conn.grace_observations)["stage_out_ckpt"] >= 1
        assert warm.lease_id not in conn._active_eval_leases
    finally:
        lease_mgr.release_lab_leases()
        gdb.close()
        db.close()

    # Fallback stub connector exposing only begin_eval_grace / end_eval_grace.
    class _BeginEndOnlyStub(_StubRemoteConnector):
        def __init__(self) -> None:
            super().__init__()
            self.begin_calls = 0
            self.end_calls = 0

        def begin_eval_grace(self, _lease_id: str) -> None:
            self.begin_calls += 1

        def end_eval_grace(self, _lease_id: str) -> None:
            self.end_calls += 1

        def stage_out(
            self,
            handle: WorkerHandle,
            remote_src: str,
            local_dst: Path,
            *,
            anchor_root: Path | None = None,
        ) -> VerifiedManifest:
            _ = anchor_root
            raise RuntimeError("boom")

    stub_conn = _BeginEndOnlyStub()
    with (
        pytest.raises(RuntimeError, match="boom"),
        grader._eval_grace_context(stub_conn, "lease-stub"),
    ):
        stub_conn.stage_out(
            WorkerHandle(lease_id="lease-stub", backend="colab", worker_ref="w"),
            "/x",
            sandbox_tmp_dir / "unused",
        )
    assert stub_conn.begin_calls == 1
    assert stub_conn.end_calls == 1


# ---------------------------------------------------------------------------
# R2 #7: Tight-budget warning in LabDaemon.handle_eval (including live overshoot)
# ---------------------------------------------------------------------------


def test_r2_7_handle_eval_tight_budget_warning_and_live_overshoot(
    sandbox_tmp_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    weave_home = sandbox_tmp_dir / "w"
    paths = LabPaths.for_lab("tight-eval", weave_home=weave_home)
    _init_minimal_lab(paths, max_budget=10.0)
    conn = _StubRemoteConnector(burn_rate=2.73, gpu_shape="L4")
    daemon = LabDaemon(
        paths,
        connectors={"colab": conn},
        sandbox=BwrapSandbox(use_cgroups=False),
        live_log_poll_interval_s=0.0,
    )
    with daemon:
        handle = daemon.lease_manager.acquire_warm_worker(
            "colab", ResourceSpec(backend="colab", gpu="L4")
        )
        dummy_receipt = EvalReceipt(
            eval_id=1,
            lab_id=paths.lab_home.name,
            phase="research",
            primary_metric="pearson_r",
            primary_score=0.9,
            backend="colab",
            gpu_shape="L4",
        )
        monkeypatch.setattr(
            daemon.grader,
            "run_val_eval",
            lambda _req: (dummy_receipt, dummy_receipt),
        )

        # Case 1: 0 < remaining_budget < 0.75 (estimated_cost=9.5, fresh lease -> ~0.50 ccu left).
        with daemon.global_db._write_tx() as tx:
            rec = daemon.global_db.get_lease(handle.lease_id)
            assert rec is not None
            daemon.global_db._persist_updated_lease(
                tx,
                rec.model_copy(update={"estimated_cost": 9.5, "created_at": datetime.now(UTC)}),
            )
        daemon.handle_eval({"phase": "research", "backend": "colab", "gpu": "L4"})
        campaign_log_path = paths.lab_home / "campaign.log"
        log_1 = campaign_log_path.read_text(encoding="utf-8")
        assert "remaining compute budget is tight" in log_1
        assert "live overshoot" not in log_1

        # Case 2: remaining_budget <= 0.0 due to live accrual overshoot on warm lease
        # (settled estimated_cost=9.0 < 10.0, but 3.8h wall-clock at 2.73/hr = 10.374 -> -0.374).
        campaign_log_path.write_text("", encoding="utf-8")
        with daemon.global_db._write_tx() as tx:
            rec = daemon.global_db.get_lease(handle.lease_id)
            assert rec is not None
            daemon.global_db._persist_updated_lease(
                tx,
                rec.model_copy(
                    update={
                        "estimated_cost": 9.0,
                        "created_at": datetime.now(UTC) - timedelta(hours=3, minutes=48),
                    }
                ),
            )
        daemon.handle_eval({"phase": "research", "backend": "colab", "gpu": "L4"})
        log_2 = campaign_log_path.read_text(encoding="utf-8")
        assert "remaining compute budget is tight" in log_2
        assert "0.00 ccu" in log_2
        assert "live overshoot" in log_2


# ---------------------------------------------------------------------------
# R2 #8: live_jobs > 4 MiB rolling log rotation, .tmp cleanup, partial-line/UTF-8 trimming
# ---------------------------------------------------------------------------


def test_r2_8_live_job_log_rotation_tmp_cleanup_and_tail_reading(
    sandbox_tmp_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    weave_home = sandbox_tmp_dir / "w"
    paths = LabPaths.for_lab("log-rot", weave_home=weave_home)
    _init_minimal_lab(paths, max_budget=50.0)
    daemon = LabDaemon(
        paths,
        connectors={"colab": _StubRemoteConnector()},
        sandbox=BwrapSandbox(use_cgroups=False),
        live_log_poll_interval_s=0.0,
    )
    with daemon:
        job_id = "job-rot-01"
        line = "epoch=01 step=10/100 loss=0.1234 utf8=é🚀\n".encode()
        # Write ~3.2 MiB, then append 2.2 MiB so both cur_size+chunk and keep+chunk exceed 4 MiB.
        part1 = line * ((3_200_000 // len(line)) + 1)
        part2 = line * ((2_200_000 // len(line)) + 1)
        daemon._append_live_job_log(job_id, part1)
        daemon._append_live_job_log(job_id, part2)

        log_path = paths.live_jobs_dir / f"{job_id}.log"
        raw = log_path.read_bytes()
        assert len(raw) <= 4 * 1024 * 1024
        assert stat.S_IMODE(log_path.stat().st_mode) == 0o600
        assert not list(paths.live_jobs_dir.glob("*.tmp"))
        decoded = raw.decode("utf-8")
        assert "\ufffd" not in decoded
        assert decoded.startswith("epoch=01 step=10/100")

        # Failure during rotation must clean up any .tmp files.
        def _fail_replace(_src: Any, _dst: Any) -> None:
            raise OSError("simulated replace failure")

        monkeypatch.setattr(os, "replace", _fail_replace)
        daemon._append_live_job_log(job_id, part2)
        assert not [p for p in paths.live_jobs_dir.iterdir() if p.name.endswith(".tmp")]

    # _read_regular_tail_nofollow: drop partial first line & UTF-8 continuation bytes on .log tail.
    tail_log = sandbox_tmp_dir / "tail_utf8.log"
    # Place multi-byte '🚀' (4 bytes) so tail seek_pos lands right inside the continuation bytes.
    tail_log.write_bytes(b"first_line_pad_" + "🚀".encode() + b"_cut\nsecond_line\n")
    text_tail, _ = _read_regular_tail_nofollow(
        tail_log, max_bytes=len(b"\x9f\x9a\x80_cut\nsecond_line\n"), drop_partial_first_line=True
    )
    assert text_tail == "second_line\n"
    assert "\ufffd" not in text_tail

    # No newline in tail starting with UTF-8 continuation bytes -> leading continuation stripped.
    no_nl_log = sandbox_tmp_dir / "no_nl.log"
    no_nl_log.write_bytes(b"XXXX" + "é".encode() + b"tail_ok")
    # Seek into the 2nd byte of 'é' (\xc3 \xa9)
    text_no_nl, _ = _read_regular_tail_nofollow(
        no_nl_log, max_bytes=len(b"\xa9tail_ok"), drop_partial_first_line=True
    )
    assert text_no_nl == "tail_ok"

    # Oversized .json (> _MAX_LIVE_JOB_JSON_BYTES = 256 KiB): from_start=True reads prefix
    # rather than tail-seeking closing brace, and _read_live_jobs_snapshot safely skips it.
    big_json = paths.live_jobs_dir / "job-big.json"
    big_payload = {"job_id": "job-big", "state": "RUNNING", "blob": "A" * (270 * 1024)}
    big_json.write_text(json.dumps(big_payload), encoding="utf-8")
    prefix, _ = _read_regular_tail_nofollow(big_json, max_bytes=256 * 1024, from_start=True)
    assert prefix is not None
    assert prefix.startswith('{"job_id": "job-big"')
    assert len(prefix.encode("utf-8")) == 256 * 1024
    snap = _read_live_jobs_snapshot(paths)
    assert "job-big" not in snap


# ---------------------------------------------------------------------------
# R1 #2: Detached telemetry poller vs cancel / finalization race
# ---------------------------------------------------------------------------


def test_r1_2_poller_cancel_and_finalize_drain_race(sandbox_tmp_dir: Path) -> None:
    # Scenario A: Slow poll() unblocking after cancel cannot overwrite CANCELLED state
    # or emit post-cancel RUNNING job_telemetry.
    weave_home = sandbox_tmp_dir / "w_race"
    paths = LabPaths.for_lab("race-lab", weave_home=weave_home)
    _init_minimal_lab(paths, max_budget=50.0)

    poll_entered = threading.Event()
    allow_poll_return = threading.Event()
    published_events: list[tuple[str, dict[str, Any]]] = []

    class _SlowPollConnector(_StubRemoteConnector):
        def poll(self, ref: JobRef) -> JobStatus:
            poll_entered.set()
            allow_poll_return.wait(timeout=5.0)
            return super().poll(ref)

    conn = _SlowPollConnector(job_state=JobState.RUNNING)
    daemon = LabDaemon(
        paths,
        connectors={"colab": conn},
        sandbox=BwrapSandbox(use_cgroups=False),
        live_log_poll_interval_s=0.03,
    )
    orig_publish = daemon._publish_event

    def _spy_publish(event_type: str, **kwargs: Any) -> None:
        if event_type == "job_telemetry" and isinstance(kwargs.get("data"), dict):
            published_events.append((event_type, dict(kwargs["data"])))
        orig_publish(event_type, **kwargs)

    daemon._publish_event = _spy_publish  # type: ignore[method-assign]

    with daemon:
        res = daemon.handle_exec(
            {"cmd": ["python3", "train.py"], "backend": "colab", "gpu": "L4", "detach": True}
        )
        job_id = str(res["job_id"])
        assert poll_entered.wait(timeout=3.0)

        cancel_res = daemon.handle_exec({"action": "cancel", "job_id": job_id})
        assert cancel_res["state"] == "CANCELLED"
        allow_poll_return.set()
        thr = daemon._jobs[job_id].telemetry_thread
        if thr is not None:
            thr.join(timeout=2.0)

        state_doc = json.loads(
            (paths.live_jobs_dir / f"{job_id}.json").read_text(encoding="utf-8")
        )
        assert state_doc["state"] == "CANCELLED"

        cancel_idx = next(
            i
            for i, (_, data) in enumerate(published_events)
            if data.get("job_id") == job_id and data.get("state") == "CANCELLED"
        )
        post_cancel_states = [
            data.get("state")
            for _, data in published_events[cancel_idx + 1 :]
            if data.get("job_id") == job_id
        ]
        assert "RUNNING" not in post_cancel_states

    # Scenario B: Non-cancelled finalization drains remaining logs and publishes terminal telemetry.
    weave_home_b = sandbox_tmp_dir / "w_drain"
    paths_b = LabPaths.for_lab("drain-lab", weave_home=weave_home_b)
    _init_minimal_lab(paths_b, max_budget=50.0)
    conn_b = _StubRemoteConnector(job_state=JobState.RUNNING)
    events_b: list[dict[str, Any]] = []
    daemon_b = LabDaemon(
        paths_b,
        connectors={"colab": conn_b},
        sandbox=BwrapSandbox(use_cgroups=False),
        live_log_poll_interval_s=30.0,  # Status check hits SUCCEEDED before first poller tick.
    )
    orig_pub_b = daemon_b._publish_event

    def _spy_pub_b(event_type: str, **kwargs: Any) -> None:
        if event_type == "job_telemetry" and isinstance(kwargs.get("data"), dict):
            events_b.append(dict(kwargs["data"]))
        orig_pub_b(event_type, **kwargs)

    daemon_b._publish_event = _spy_pub_b  # type: ignore[method-assign]

    with daemon_b:
        res_b = daemon_b.handle_exec(
            {"cmd": ["python3", "train.py"], "backend": "colab", "gpu": "L4", "detach": True}
        )
        jid_b = str(res_b["job_id"])
        conn_b.append_log(jid_b, "Epoch 3 complete | loss=0.11 | val_r=0.9123\n")
        conn_b.set_job_state(JobState.SUCCEEDED)

        st_b = daemon_b.handle_exec({"action": "status", "job_id": jid_b})
        assert st_b["state"] == "SUCCEEDED"

        log_text = (paths_b.live_jobs_dir / f"{jid_b}.log").read_text(encoding="utf-8")
        assert "val_r=0.9123" in log_text
        state_b = json.loads((paths_b.live_jobs_dir / f"{jid_b}.json").read_text(encoding="utf-8"))
        assert state_b["state"] == "SUCCEEDED"
        assert state_b["log_offset"] > 0
        assert any(
            ev.get("job_id") == jid_b
            and ev.get("state") == "SUCCEEDED"
            and ev.get("log_offset", 0) > 0
            for ev in events_b
        )


# ---------------------------------------------------------------------------
# R1 #1 & R2 #9: Multi-job warm-lease ordering & training telemetry precedence
# ---------------------------------------------------------------------------


def test_r1_1_r2_9_multi_job_warm_lease_and_training_telemetry_ordering() -> None:
    t0 = datetime(2026, 12, 14, 12, 0, 0, tzinfo=UTC)
    lease = LeaseRecord(
        lease_id="lease-warm-1",
        lab_id="lab-order",
        idempotency_key="k-warm",
        backend="colab",
        gpu_shape="L4",
        state=LeaseState.ACTIVE,
        hard_ttl_s=43200,
        idle_reap_s=900,
        max_budget=50.0,
        estimated_cost=1.0,
        burn_rate_per_hr=2.73,
        created_at=t0,
        last_activity_at=t0 + timedelta(minutes=25),
    )

    # Older finished job (started T+0) has fresher live_jobs mtime/updated_at (T+30)
    # than newer running job (started T+25, tool_outputs ts T+25).
    tool_outputs: list[dict[str, Any]] = [
        {
            "row_id": 1,
            "timestamp": t0 + timedelta(minutes=1),
            "tool_name": "run_command",
            "parameters": {"CommandLine": "weave exec --detach -- python3 train.py --epochs 3"},
            "output": "Detached job started: job_id=job-old backend=colab state=RUNNING",
        },
        {
            "row_id": 2,
            "timestamp": t0 + timedelta(minutes=25),
            "tool_name": "run_command",
            "parameters": {"CommandLine": "weave exec --detach -- python3 train.py --epochs 8"},
            "output": json.dumps(
                {
                    "job_id": "job-new",
                    "lease_id": "lease-warm-1",
                    "backend": "colab",
                    "state": "RUNNING",
                    # Status-only record omits started_at -> must fall back to ts_utc!
                }
            ),
        },
    ]
    live_jobs = {
        "job-old": {
            "job_id": "job-old",
            "lease_id": "lease-warm-1",
            "backend": "colab",
            "state": "SUCCEEDED",
            "started_at": t0.isoformat(),
            "_started_dt": t0,
            "_updated_dt": t0 + timedelta(minutes=30),
        },
        "job-new": {
            "job_id": "job-new",
            "lease_id": "lease-warm-1",
            "backend": "colab",
            "state": "RUNNING",
            "started_at": (t0 + timedelta(minutes=25)).isoformat(),
            "command_line": "python3 train.py --epochs 12",
            "checkpoint_dir": "work/ckpts_v12",
            "log_text": "[ep 01] step 10/100 | loss=0.8000 | lr=1.00e-03\n",
            "_started_dt": t0 + timedelta(minutes=25),
            "_updated_dt": t0 + timedelta(minutes=26),
            "log_mtime": t0 + timedelta(minutes=26),
        },
    }

    active_job, _ = _extract_jobs_and_active_job(tool_outputs, [lease], live_jobs=live_jobs)
    assert active_job is not None
    assert active_job["job_id"] == "job-new"
    assert active_job["state"] == "RUNNING"

    # Status-only tool_output without started_at vs older _DETACHED_JOB_RE with started_at.
    tool_outputs_status_only: list[dict[str, Any]] = [
        {
            "row_id": 10,
            "timestamp": t0,
            "tool_name": "run_command",
            "output": "Detached job started: job_id=job-first backend=colab state=RUNNING",
        },
        {
            "row_id": 11,
            "timestamp": t0 + timedelta(minutes=10),
            "tool_name": "run_command",
            "output": json.dumps(
                {
                    "job_id": "job-second",
                    "lease_id": "lease-warm-1",
                    "backend": "colab",
                    "state": "RUNNING",
                }
            ),
        },
    ]
    active_2, _ = _extract_jobs_and_active_job(tool_outputs_status_only, [lease], live_jobs={})
    assert active_2 is not None
    assert active_2["job_id"] == "job-second"

    # R2 #9: live_jobs command_line/checkpoint_dir take precedence over earlier tool_outputs,
    # and lj_log precedes newer tool_outputs tail chunks in selected_outputs.
    telemetry_outputs: list[dict[str, Any]] = [
        {
            "row_id": 5,
            "timestamp": t0 + timedelta(minutes=25),
            "tool_name": "run_command",
            "parameters": {"CommandLine": "weave exec --job-id job-new --epochs 3"},
            "output": "job-new\n--- LOGS ---\n[ep 01] step 10/100 | loss=0.5000 | lr=1.00e-03\n",
        }
    ]
    training, _ = _parse_training_telemetry(
        telemetry_outputs,
        active_job,
        None,
        {},
        live_jobs=live_jobs,
    )
    assert training["total_epochs"] == 12
    # Newer tool_outputs chunk (loss=0.5000) must win over earlier lj_log (loss=0.8000).
    assert training["step_points"][-1]["loss"] == pytest.approx(0.5)


# ---------------------------------------------------------------------------
# R1 #4: LabDaemon.stop() cancels live jobs & web/api.py filters stale prior-episode jobs
# ---------------------------------------------------------------------------


def test_r1_4_daemon_stop_cancels_live_jobs_and_web_filters_stale_cross_episode_jobs(
    sandbox_tmp_dir: Path,
) -> None:
    weave_home = sandbox_tmp_dir / "w"
    labs_root = weave_home / "labs"
    paths = LabPaths.for_lab("ep-clean", weave_home=weave_home)
    _init_minimal_lab(paths, max_budget=50.0)

    conn = _StubRemoteConnector(job_state=JobState.RUNNING)
    daemon = LabDaemon(
        paths,
        connectors={"colab": conn},
        sandbox=BwrapSandbox(use_cgroups=False),
        live_log_poll_interval_s=0.05,
    )
    with daemon:
        res = daemon.handle_exec(
            {"cmd": ["python3", "train.py"], "backend": "colab", "gpu": "L4", "detach": True}
        )
        stopped_jid = str(res["job_id"])
        json_path = paths.live_jobs_dir / f"{stopped_jid}.json"
        _wait_until(lambda: json_path.is_file(), timeout_s=3.0)

    # Exiting `with daemon:` calls daemon.stop() -> live_jobs JSON must be terminal CANCELLED.
    stopped_doc = json.loads(json_path.read_text(encoding="utf-8"))
    assert stopped_doc["state"] == "CANCELLED"
    assert stopped_doc["finished_at"] is not None

    # Cross-episode stale RUNNING job filtering in get_lab_live:
    # Seed Episode 2 turn strictly after daemon.stop(), plus 2 stale Episode 1 RUNNING jobs
    # (terminal & missing lease) and 1 still-live warm-lease job started in Episode 1.
    time.sleep(0.02)
    ep2_start = datetime.now(UTC)
    ep1_time = ep2_start - timedelta(minutes=50)

    db = LabDB(paths.db_path)
    gdb = GlobalLeaseDB(paths.global_leases_db)
    try:
        db.insert_turn(
            TurnEvent(
                event_type="session_started",
                lab_id=paths.lab_home.name,
                episode_id=2,
                turn_index=None,
                isolation_tier=IsolationTier.TIER_A_STRICT,
                message="ep2",
                timestamp=ep2_start,
            )
        )
        LedgerStore(paths, db, FeedbackMode.FULL).refresh_ro_mirror()

        gdb.insert_lease(
            LeaseRecord(
                lease_id="lease-stale-term",
                lab_id=paths.lab_home.name,
                idempotency_key="k-term",
                backend="colab",
                gpu_shape="L4",
                state=LeaseState.TERMINATED,
                hard_ttl_s=43200,
                idle_reap_s=900,
                max_budget=20.0,
                estimated_cost=1.0,
                burn_rate_per_hr=2.73,
                created_at=ep1_time,
                last_activity_at=ep1_time,
                terminated_at=ep1_time + timedelta(minutes=5),
            )
        )
        gdb.insert_lease(
            LeaseRecord(
                lease_id="lease-still-live",
                lab_id=paths.lab_home.name,
                idempotency_key="k-live",
                backend="colab",
                gpu_shape="L4",
                state=LeaseState.ACTIVE,
                hard_ttl_s=43200,
                idle_reap_s=900,
                max_budget=20.0,
                estimated_cost=0.5,
                burn_rate_per_hr=2.73,
                created_at=ep1_time,
                last_activity_at=ep2_start - timedelta(minutes=1),
            )
        )
    finally:
        gdb.close()
        db.close()

    for jid, lid, upd in (
        ("job-stale-term", "lease-stale-term", ep1_time),
        ("job-stale-gone", "lease-nonexistent", ep1_time),
    ):
        atomic_write_text(
            paths.live_jobs_dir / f"{jid}.json",
            json.dumps(
                {
                    "job_id": jid,
                    "lease_id": lid,
                    "backend": "colab",
                    "state": "RUNNING",
                    "started_at": ep1_time.isoformat(),
                    "updated_at": upd.isoformat(),
                }
            ),
            mode=0o600,
        )

    live_only_stale = asyncio.run(get_lab_live(labs_root, paths.lab_home.name))
    assert live_only_stale["active_job"] is None
    feed_titles = [str(ev.get("title") or "") for ev in live_only_stale["feed"]]
    assert not any("job-stale-" in t for t in feed_titles)

    # Now add a prior-episode job whose warm lease is still ACTIVE -> must remain visible!
    atomic_write_text(
        paths.live_jobs_dir / "job-live-warm.json",
        json.dumps(
            {
                "job_id": "job-live-warm",
                "lease_id": "lease-still-live",
                "backend": "colab",
                "state": "RUNNING",
                "started_at": ep1_time.isoformat(),
                "updated_at": (ep2_start - timedelta(minutes=1)).isoformat(),
            }
        ),
        mode=0o600,
    )
    live_with_warm = asyncio.run(get_lab_live(labs_root, paths.lab_home.name))
    assert live_with_warm["active_job"] is not None
    assert live_with_warm["active_job"]["job_id"] == "job-live-warm"
    assert live_with_warm["active_job"]["state"] == "RUNNING"


# ---------------------------------------------------------------------------
# R2 #10 & R3 #1: touch_activity atomicity/monotonicity & PREEMPTED settlement
# ---------------------------------------------------------------------------


def test_r2_10_r3_1_touch_activity_monotonic_live_guard_and_preempted_terminate_settlement(
    tmp_path: Path,
) -> None:
    gdb = GlobalLeaseDB(tmp_path / "leases.db")
    conn = _StubRemoteConnector(burn_rate=2.0, gpu_shape="L4")
    mgr = LeaseManager(
        gdb,
        "lab-touch",
        {"colab": conn},
        max_budget=100.0,
        reserve_budget=5.0,
        hard_ttl_s=43200,
        auto_start_reaper=False,
    )
    try:
        h = mgr.acquire_warm_worker("colab", ResourceSpec(backend="colab", gpu="L4"))
        t1 = datetime.now(UTC) + timedelta(seconds=5)
        rec = gdb.touch_activity(h.lease_id, estimated_cost=5.0, at=t1)
        assert rec.estimated_cost == pytest.approx(5.0)

        # Lower estimated_cost must NOT decrease monotonic estimated_cost.
        rec_low = gdb.touch_activity(h.lease_id, estimated_cost=2.0)
        assert rec_low.estimated_cost == pytest.approx(5.0)

        # Unknown lease_id: GlobalLeaseDB raises KeyError, LeaseManager suppresses cleanly.
        with pytest.raises(KeyError):
            gdb.touch_activity("missing-lease", estimated_cost=1.0)
        mgr.touch_activity("missing-lease", estimated_cost=1.0)

        # Atomic PREEMPTED cost settlement in a single terminate_lease call.
        assert mgr.terminate_lease(
            h.lease_id, final_state=LeaseState.PREEMPTED, estimated_cost=12.5
        ) is True
        settled = gdb.get_lease(h.lease_id)
        assert settled is not None
        assert settled.state == LeaseState.PREEMPTED
        assert settled.estimated_cost == pytest.approx(12.5)
        prev_activity = settled.last_activity_at

        # Terminal lease: touch_activity returns unmodified record; 2nd terminate returns False.
        after_touch = gdb.touch_activity(
            h.lease_id,
            estimated_cost=99.0,
            at=datetime.now(UTC) + timedelta(minutes=10),
        )
        assert after_touch.estimated_cost == pytest.approx(12.5)
        assert after_touch.last_activity_at == prev_activity
        assert (
            mgr.terminate_lease(
                h.lease_id, final_state=LeaseState.PREEMPTED, estimated_cost=50.0
            )
            is False
        )
    finally:
        mgr.release_lab_leases()
        gdb.close()


# ---------------------------------------------------------------------------
# R2 #11: `weave exec --detach` emits ttl_warning to stderr in non-JSON mode
# ---------------------------------------------------------------------------


def test_r2_11_cli_exec_detach_emits_ttl_warning_to_stderr(
    sandbox_tmp_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _FakeBrokerClient:
        def call(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
            assert method == "exec"
            assert params.get("detach") is True
            return {
                "job_id": "job-warn-1",
                "backend": "colab",
                "state": "RUNNING",
                "detached": True,
                "ttl_warning": "Warm colab lease expires in 25m; pass --fresh-lease",
            }

    monkeypatch.setattr(
        "weave.cli.app._build_broker_client", lambda *_a, **_kw: _FakeBrokerClient()
    )
    sock_path = sandbox_tmp_dir / "broker.sock"
    sock_path.write_text("", encoding="utf-8")

    runner = CliRunner()
    res = runner.invoke(
        cli_app,
        [
            "exec",
            "--detach",
            "--backend",
            "colab",
            "--broker-sock",
            str(sock_path),
            "--broker-token",
            "tok",
            "--",
            "python3",
            "train.py",
        ],
    )
    assert res.exit_code == 0, res.output
    assert "Detached job started: job_id=job-warn-1" in res.stdout
    assert "--fresh-lease" in res.stderr
    assert "--fresh-lease" not in res.stdout


# ---------------------------------------------------------------------------
# R3 #3: ColabConnector.run_with_preemption_resume passes lease_expires_at_mono
# ---------------------------------------------------------------------------


def test_r3_3_colab_run_with_preemption_resume_passes_lease_expires_at_mono(
    tmp_path: Path,
) -> None:
    conn = ColabConnector(ColabConfig())
    captured_expiry: list[float | None] = []

    conn.probe = lambda spec: CapacityQuote(  # type: ignore[method-assign]
        backend="colab", available=True, gpu_shape=spec.gpu or "L4", estimated_burn_rate_per_hr=2.73
    )
    conn.provision = lambda spec, *, lease_id, hard_ttl_s=43200, idle_reap_s=900: WorkerHandle(  # type: ignore[method-assign]
        lease_id=lease_id,
        backend="colab",
        worker_ref="w-r33",
        gpu_shape=spec.gpu or "L4",
        work_dir="/content/weave",
        burn_rate_per_hr=2.73,
    )
    def _stub_stage_in(
        handle: WorkerHandle,
        local_src: Path,
        remote_dst: str,
        *,
        cache_sha256: str | None = None,
        exclude_dirs: frozenset[str] = frozenset(),
    ) -> StageManifest:
        return StageManifest(remote_path=remote_dst, local_path=local_src, sha256="0" * 64)

    conn.stage_in = _stub_stage_in  # type: ignore[method-assign]
    conn.submit = lambda handle, job: JobRef(  # type: ignore[method-assign]
        job_id=job.job_id,
        lease_id=handle.lease_id,
        backend="colab",
        worker_ref=handle.worker_ref,
        work_dir=handle.work_dir,
    )
    conn.poll = lambda ref: JobStatus(  # type: ignore[method-assign]
        job_id=ref.job_id, state=JobState.SUCCEEDED, exit_code=0
    )

    def _stub_terminate(handle: WorkerHandle) -> None:
        return None

    conn.terminate = _stub_terminate  # type: ignore[method-assign]

    orig_create = conn.create_checkpoint_mirror_worker

    def _spy_create(*args: Any, **kwargs: Any) -> CheckpointMirrorWorker:
        captured_expiry.append(kwargs.get("lease_expires_at_mono"))
        worker = orig_create(*args, **kwargs)
        worker.start = lambda: None  # type: ignore[method-assign]
        worker.sync_once = lambda: None  # type: ignore[method-assign]
        worker.stop = lambda timeout_s=5.0: None  # type: ignore[method-assign]
        return worker

    conn.create_checkpoint_mirror_worker = _spy_create  # type: ignore[method-assign]

    t_before = time.monotonic()
    conn.run_with_preemption_resume(
        ResourceSpec(backend="colab", gpu="L4"),
        JobSpec(job_id="job-r33", cmd=["python3", "train.py"], cwd="/content/weave"),
        remote_checkpoint_dir="/content/weave/ckpts",
        local_checkpoint_dir=tmp_path / "local_ckpt",
        mirror_archive_dir=tmp_path / "archive",
        hard_ttl_s=3600,
        poll_interval_s=0.01,
    )
    t_after = time.monotonic()
    assert len(captured_expiry) == 1
    assert captured_expiry[0] is not None
    assert (t_before + 3600.0) <= captured_expiry[0] <= (t_after + 3600.0 + 1.0)

    conn.run_with_preemption_resume(
        ResourceSpec(backend="colab", gpu="L4"),
        JobSpec(job_id="job-r33-nottl", cmd=["python3", "train.py"], cwd="/content/weave"),
        remote_checkpoint_dir="/content/weave/ckpts",
        local_checkpoint_dir=tmp_path / "local_ckpt2",
        mirror_archive_dir=tmp_path / "archive2",
        hard_ttl_s=0,
        poll_interval_s=0.01,
    )
    assert captured_expiry[1] is None


def test_terminate_lease_does_not_regress_concurrent_touch_activity_cost(
    tmp_path: Path,
) -> None:
    """Concurrent touch_activity during terminate() must not regress monotonic estimated_cost."""
    gdb = GlobalLeaseDB(tmp_path / "leases.db")
    conn = _StubRemoteConnector(burn_rate=2.0, gpu_shape="L4")
    mgr = LeaseManager(
        gdb,
        "lab-term-race",
        {"colab": conn},
        max_budget=100.0,
        reserve_budget=5.0,
        hard_ttl_s=43200,
        auto_start_reaper=False,
    )
    orig_terminate = conn.terminate

    def _terminate_with_concurrent_touch(handle: WorkerHandle) -> None:
        mgr.touch_activity(handle.lease_id, estimated_cost=9.5)
        orig_terminate(handle)

    conn.terminate = _terminate_with_concurrent_touch  # type: ignore[method-assign]
    try:
        h = mgr.acquire_warm_worker("colab", ResourceSpec(backend="colab", gpu="L4"))
        assert mgr.terminate_lease(
            h.lease_id, final_state=LeaseState.PREEMPTED, estimated_cost=3.0
        ) is True
        settled = gdb.get_lease(h.lease_id)
        assert settled is not None
        assert settled.state == LeaseState.PREEMPTED
        assert settled.estimated_cost >= 9.5
    finally:
        mgr.release_lab_leases()
        gdb.close()


def test_sync_exec_streams_live_jobs_and_publishes_job_telemetry(
    sandbox_tmp_dir: Path,
) -> None:
    """Synchronous `weave exec` streams Zone 1 `live_jobs/` JSON+log and `job_telemetry` live."""
    weave_home = sandbox_tmp_dir / "w_sync_stream"
    paths = LabPaths.for_lab("sync-stream", weave_home=weave_home)
    _init_minimal_lab(paths, max_budget=50.0)

    conn = _StubRemoteConnector(job_state=JobState.RUNNING)
    published_events: list[dict[str, Any]] = []
    daemon = LabDaemon(
        paths,
        connectors={"colab": conn},
        sandbox=BwrapSandbox(use_cgroups=False),
        live_log_poll_interval_s=0.05,
    )
    orig_publish = daemon._publish_event

    def _spy_publish(event_type: str, **kwargs: Any) -> Any:
        if event_type == "job_telemetry":
            published_events.append(
                {
                    "event_type": event_type,
                    "message": kwargs.get("message"),
                    "data": kwargs.get("data"),
                    "branch_id": kwargs.get("branch_id"),
                }
            )
        return orig_publish(event_type, **kwargs)

    daemon._publish_event = _spy_publish  # type: ignore[method-assign]

    exec_result: dict[str, Any] = {}
    exec_error: list[BaseException] = []

    def _run_sync() -> None:
        try:
            res = daemon.handle_exec(
                {
                    "cmd": ["python3", "train.py", "--epochs", "5"],
                    "backend": "colab",
                    "gpu": "L4",
                    "detach": False,
                }
            )
            exec_result.update(res)
        except BaseException as exc:
            exec_error.append(exc)

    with daemon:
        thr = threading.Thread(target=_run_sync, daemon=True)
        thr.start()

        # 1. While the sync job is still RUNNING, Zone 1 live_jobs/<job_id>.json must appear!
        _wait_until(
            lambda: bool(list(paths.live_jobs_dir.glob("*.json"))),
            timeout_s=3.0,
        )
        json_files = list(paths.live_jobs_dir.glob("*.json"))
        assert len(json_files) == 1
        json_path = json_files[0]
        running_doc = json.loads(json_path.read_text(encoding="utf-8"))
        jid = str(running_doc["job_id"])
        assert running_doc["state"] == "RUNNING"
        assert running_doc["backend"] == "colab"
        assert running_doc["finished_at"] is None

        # 2. Stream mid-run stdout lines and confirm live_jobs/<job_id>.log updates BEFORE exit!
        conn.append_log(jid, "[fold 0 | ep 01/05] loss=1.4210 val_r=0.6845 rmse=1.3886\n")
        log_path = paths.live_jobs_dir / f"{jid}.log"
        _wait_until(
            lambda: log_path.is_file()
            and "val_r=0.6845" in log_path.read_text(encoding="utf-8"),
            timeout_s=3.0,
        )
        conn.append_log(jid, "[fold 0 | ep 02/05] loss=1.1820 val_r=0.7120 rmse=1.2940\n")
        _wait_until(
            lambda: "val_r=0.7120" in log_path.read_text(encoding="utf-8"),
            timeout_s=3.0,
        )

        # 3. Complete the job and confirm terminal SUCCEEDED JSON + final drain!
        conn.append_log(jid, "[fold 0 | ep 03/05] loss=1.0210 val_r=0.7285 rmse=1.2510\n")
        conn.set_job_state(JobState.SUCCEEDED)
        thr.join(timeout=5.0)
        assert not thr.is_alive()
        assert not exec_error, f"Sync exec raised: {exec_error[0]}"
        assert exec_result["state"] == "SUCCEEDED"

        final_doc = json.loads(json_path.read_text(encoding="utf-8"))
        assert final_doc["state"] == "SUCCEEDED"
        assert final_doc["finished_at"] is not None
        final_log = log_path.read_text(encoding="utf-8")
        assert "val_r=0.7285" in final_log

        states_published = [ev["data"]["state"] for ev in published_events if ev.get("data")]
        assert "RUNNING" in states_published
        assert "SUCCEEDED" in states_published


def test_exec_staging_holds_active_job_and_is_not_idle_reaped_mid_upload(
    sandbox_tmp_dir: Path,
) -> None:
    """Slow dataset/worktree `stage_in` during `handle_exec` must NOT be idle-reaped mid-upload."""
    weave_home = sandbox_tmp_dir / "w_stage"
    paths = LabPaths.for_lab("stage-reap", weave_home=weave_home)
    _init_minimal_lab(paths, max_budget=50.0)

    conn = _StubRemoteConnector(job_state=JobState.RUNNING)
    daemon = LabDaemon(
        paths,
        connectors={"colab": conn},
        sandbox=BwrapSandbox(use_cgroups=False),
        live_log_poll_interval_s=0.05,
    )
    reap_results_during_stage: list[list[str]] = []
    staged_leases: list[str] = []
    fail_stage = False
    orig_stage_in = conn.stage_in

    def _slow_stage_in(handle: WorkerHandle, local_src: Path, remote_dst: str, **kw: Any) -> Any:
        # Simulate >15 min passing mid-upload (past idle_reap_s=900, well under hard_ttl_s=43200)
        staged_leases.append(handle.lease_id)
        future = datetime.now(UTC) + timedelta(seconds=1200)
        reap_results_during_stage.append(daemon.lease_manager.reap_idle_workers(now=future))
        if fail_stage:
            raise RuntimeError("transient stage upload error")
        return orig_stage_in(handle, local_src, remote_dst, **kw)

    conn.stage_in = _slow_stage_in  # type: ignore[method-assign]
    with daemon:
        res = daemon.handle_exec(
            {"cmd": ["python3", "train.py"], "backend": "colab", "gpu": "L4", "detach": True}
        )
        assert res["job_id"]
        assert reap_results_during_stage, "expected stage_in to run"
        assert all(r == [] for r in reap_results_during_stage), (
            f"Lease was idle-reaped mid-stage_in: {reap_results_during_stage}"
        )
        lease_id = str(res["lease_id"])
        assert daemon.global_db is not None
        live = daemon.global_db.get_lease(lease_id)
        assert live is not None and live.state == LeaseState.ACTIVE

        # Cancel job so lease returns to IDLE, then verify failed stage_in releases active job
        daemon.handle_exec({"action": "cancel", "job_id": str(res["job_id"])})
        fail_stage = True
        with pytest.raises(RuntimeError, match="transient stage upload error"):
            daemon.handle_exec(
                {"cmd": ["python3", "train.py"], "backend": "colab", "gpu": "L4", "detach": True}
            )
        failed_lease_id = staged_leases[-1]
        # After stage_in fails, lease must NOT leak an active job and MUST be reapable once idle
        future_after_fail = datetime.now(UTC) + timedelta(seconds=1200)
        reaped_after_fail = daemon.lease_manager.reap_idle_workers(now=future_after_fail)
        assert failed_lease_id in reaped_after_fail
        assert daemon.global_db.list_live_leases(lab_id=paths.lab_home.name) == []
