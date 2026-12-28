"""Unit tests for branch-scoped compute leases and multi-branch GPU concurrency."""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from weave.connectors.base import (
    CapacityQuote,
    HeartbeatStatus,
    JobRef,
    JobSpec,
    JobStatus,
    StageManifest,
    VerifiedManifest,
    WorkerHandle,
)
from weave.lab.db import BudgetExceededError, GlobalLeaseDB, LeaseConflictError
from weave.lab.leases import LeaseManager
from weave.types import LeaseRecord, LeaseState, ResourceSpec


class _MockComputeConnector:
    """Thread-safe mock `ComputeConnector` supporting custom burn rates and barrier sync."""

    def __init__(
        self,
        *,
        name: str = "colab",
        burn_rate: float = 2.0,
        burn_rates_by_gpu: dict[str | None, float] | None = None,
        available_budget: float | None = 100.0,
        heartbeat_remaining_budget: float | None = None,
        provision_barrier: threading.Barrier | None = None,
    ) -> None:
        self._name = name
        self.burn_rate = burn_rate
        self.burn_rates_by_gpu = dict(burn_rates_by_gpu or {})
        self.available_budget = available_budget
        self.heartbeat_remaining_budget = heartbeat_remaining_budget
        self.provision_barrier = provision_barrier
        self._lock = threading.Lock()
        self.events: list[tuple[Any, ...]] = []
        self.active_handles: dict[str, WorkerHandle] = {}
        self.preempted_leases: set[str] = set()
        self.probe_calls = 0
        self.provision_calls = 0

    @property
    def name(self) -> str:
        return self._name

    def _rate_for(self, gpu: str | None) -> float:
        return self.burn_rates_by_gpu.get(gpu, self.burn_rate)

    def probe(self, spec: ResourceSpec) -> CapacityQuote:
        with self._lock:
            self.probe_calls += 1
            avail_budget = self.available_budget
        return CapacityQuote(
            backend=self._name,
            available=True,
            gpu_shape=spec.gpu,
            estimated_burn_rate_per_hr=self._rate_for(spec.gpu),
            available_budget=avail_budget,
        )

    def provision(
        self,
        spec: ResourceSpec,
        *,
        lease_id: str,
        hard_ttl_s: int = 43200,
        idle_reap_s: int = 900,
    ) -> WorkerHandle:
        barrier = self.provision_barrier
        if barrier is not None:
            barrier.wait(timeout=5.0)
        rate = self._rate_for(spec.gpu)
        handle = WorkerHandle(
            lease_id=lease_id,
            backend=self._name,
            worker_ref=f"{self._name}-{spec.gpu or 'cpu'}-{lease_id}",
            gpu_shape=spec.gpu,
            work_dir=f"/content/{lease_id}",
            burn_rate_per_hr=rate,
        )
        with self._lock:
            self.provision_calls += 1
            self.events.append(("provision", lease_id, spec.gpu))
            self.active_handles[lease_id] = handle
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
        raise NotImplementedError

    def submit(self, handle: WorkerHandle, job: JobSpec) -> JobRef:
        raise NotImplementedError

    def poll(self, ref: JobRef) -> JobStatus:
        raise NotImplementedError

    def tail_logs(
        self, ref: JobRef, *, offset: int = 0, max_bytes: int = 65536
    ) -> tuple[bytes, int]:
        raise NotImplementedError

    def stage_out(self, handle: WorkerHandle, remote_src: str, local_dst: Path) -> VerifiedManifest:
        raise NotImplementedError

    def heartbeat(self, handle: WorkerHandle) -> HeartbeatStatus:
        with self._lock:
            alive = handle.lease_id in self.active_handles
            preempted = handle.lease_id in self.preempted_leases
            rem = self.heartbeat_remaining_budget
        return HeartbeatStatus(
            lease_id=handle.lease_id,
            alive=alive and not preempted,
            preempted=preempted,
            gpu_shape=handle.gpu_shape,
            burn_rate_per_hr=handle.burn_rate_per_hr,
            remaining_budget=rem,
        )

    def terminate(self, handle: WorkerHandle) -> None:
        with self._lock:
            self.events.append(("terminate", handle.lease_id))
            self.active_handles.pop(handle.lease_id, None)

    def list_leases(self) -> list[WorkerHandle]:
        with self._lock:
            return list(self.active_handles.values())


def test_two_branches_acquire_distinct_gpu_leases_concurrently_without_interference(
    tmp_path: Path,
) -> None:
    """Two branches provision concurrently without blocking each other or colliding on GPU shape."""
    gdb = GlobalLeaseDB(tmp_path / "global_leases.db")
    # Barrier(2) proves b1 and b2 genuinely enter connector.provision() concurrently rather than
    # being serialized on a single coarse per-backend lock.
    barrier = threading.Barrier(2)
    connector = _MockComputeConnector(
        burn_rates_by_gpu={"L4": 2.0, "A100+HM": 6.0},
        available_budget=200.0,
        provision_barrier=barrier,
    )
    mgr = LeaseManager(
        gdb,
        "lab-portfolio",
        {"colab": connector},
        max_budget=50.0,
        reserve_budget=5.0,
        max_concurrent_leases=2,
        auto_start_reaper=False,
    )
    try:
        assert mgr._provision_lock_for("colab", "b1") is not mgr._provision_lock_for("colab", "b2")
        assert mgr._provision_lock_for("colab", "b1") is not mgr._provision_lock_for("colab", None)
        assert mgr._provision_lock_for("colab", "b1") is mgr._provision_lock_for("colab", "b1")

        with ThreadPoolExecutor(max_workers=2) as pool:
            f1 = pool.submit(
                mgr.acquire_warm_worker,
                "colab",
                ResourceSpec(backend="colab", gpu="L4"),
                branch_id="b1",
            )
            f2 = pool.submit(
                mgr.acquire_warm_worker,
                "colab",
                ResourceSpec(backend="colab", gpu="A100+HM"),
                branch_id="b2",
            )
            h1 = f1.result(timeout=5.0)
            h2 = f2.result(timeout=5.0)

        connector.provision_barrier = None

        assert h1.lease_id != h2.lease_id
        assert h1.gpu_shape == "L4"
        assert h2.gpu_shape == "A100+HM"
        assert connector.provision_calls == 2
        assert [ev for ev in connector.events if ev[0] == "terminate"] == []

        row1 = gdb.get_lease(h1.lease_id)
        row2 = gdb.get_lease(h2.lease_id)
        assert row1 is not None
        assert row2 is not None
        assert row1.state == LeaseState.ACTIVE
        assert row2.state == LeaseState.ACTIVE
        assert row1.branch_id == "b1"
        assert row2.branch_id == "b2"
        assert "b1" in row1.idempotency_key
        assert "b2" in row2.idempotency_key
        assert row1.metadata.get("branch_id") == "b1"
        assert row2.metadata.get("branch_id") == "b2"

        # Re-acquiring on each branch (exact shape or reuse_any_gpu) reuses its own lease only.
        h1_again = mgr.acquire_warm_worker(
            "colab", ResourceSpec(backend="colab", gpu="L4"), branch_id="b1"
        )
        h2_eval = mgr.acquire_warm_worker(
            "colab", ResourceSpec(backend="colab", gpu=None), reuse_any_gpu=True, branch_id="b2"
        )
        assert h1_again.lease_id == h1.lease_id
        assert h2_eval.lease_id == h2.lease_id
        assert connector.provision_calls == 2

        # Escalating b1's GPU terminates ONLY b1's old lease; b2 remains untouched.
        h1_t4 = mgr.acquire_warm_worker(
            "colab", ResourceSpec(backend="colab", gpu="T4"), branch_id="b1"
        )
        assert h1_t4.lease_id != h1.lease_id
        assert h1_t4.lease_id != h2.lease_id
        assert gdb.get_lease(h1.lease_id).state == LeaseState.TERMINATED  # type: ignore[union-attr]
        assert gdb.get_lease(h2.lease_id).state == LeaseState.ACTIVE  # type: ignore[union-attr]
        assert h2.lease_id in connector.active_handles
    finally:
        mgr.release_lab_leases()
        gdb.close()


def test_same_branch_concurrent_acquires_serialize_to_single_lease(tmp_path: Path) -> None:
    """Two threads acquiring for the same `(backend, branch_id)` share one warm VM."""
    gdb = GlobalLeaseDB(tmp_path / "global_leases_same_branch.db")
    entered = threading.Event()
    release = threading.Event()

    class _SlowConnector(_MockComputeConnector):
        def provision(
            self,
            spec: ResourceSpec,
            *,
            lease_id: str,
            hard_ttl_s: int = 43200,
            idle_reap_s: int = 900,
        ) -> WorkerHandle:
            entered.set()
            assert release.wait(timeout=5.0)
            return super().provision(
                spec, lease_id=lease_id, hard_ttl_s=hard_ttl_s, idle_reap_s=idle_reap_s
            )

    connector = _SlowConnector(burn_rate=2.0)
    mgr = LeaseManager(
        gdb,
        "lab-same-branch",
        {"colab": connector},
        max_budget=50.0,
        reserve_budget=5.0,
        max_concurrent_leases=2,
        auto_start_reaper=False,
    )
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            f1 = pool.submit(
                mgr.acquire_warm_worker,
                "colab",
                ResourceSpec(backend="colab", gpu="L4"),
                branch_id="b1",
            )
            assert entered.wait(timeout=3.0)
            f2 = pool.submit(
                mgr.acquire_warm_worker,
                "colab",
                ResourceSpec(backend="colab", gpu="L4"),
                branch_id="b1",
            )
            release.set()
            h1 = f1.result(timeout=5.0)
            h2 = f2.result(timeout=5.0)

        assert h1.lease_id == h2.lease_id
        assert connector.provision_calls == 1
        assert len(gdb.list_live_leases(lab_id="lab-same-branch", branch_id="b1")) == 1
    finally:
        mgr.release_lab_leases()
        gdb.close()


def test_third_branch_hits_max_concurrent_leases_and_release_frees_slot(tmp_path: Path) -> None:
    """`max_concurrent_leases=2` blocks b3; `release_branch_leases('b1')` frees slot for b3."""
    gdb = GlobalLeaseDB(tmp_path / "global_leases_cap.db")
    connector = _MockComputeConnector(burn_rate=2.0, available_budget=100.0)
    mgr = LeaseManager(
        gdb,
        "lab-cap",
        {"colab": connector},
        max_budget=50.0,
        reserve_budget=5.0,
        max_concurrent_leases=2,
        auto_start_reaper=False,
    )
    try:
        h1 = mgr.acquire_warm_worker(
            "colab", ResourceSpec(backend="colab", gpu="L4"), branch_id="b1"
        )
        h2 = mgr.acquire_warm_worker(
            "colab", ResourceSpec(backend="colab", gpu="A100+HM"), branch_id="b2"
        )

        # Third branch must be rejected with LeaseConflictError BEFORE connector.provision().
        provisions_before = connector.provision_calls
        with pytest.raises(LeaseConflictError, match="Concurrent live lease limit"):
            mgr.acquire_warm_worker(
                "colab", ResourceSpec(backend="colab", gpu="T4"), branch_id="b3"
            )
        assert connector.provision_calls == provisions_before
        assert len(connector.active_handles) == 2

        # Releasing b1 terminates ONLY b1, leaves b2 active, and frees a slot for b3.
        released_count = mgr.release_branch_leases("b1")
        assert released_count == 1
        assert mgr.release_branch_leases("b1") == 0  # idempotent

        row1 = gdb.get_lease(h1.lease_id)
        row2 = gdb.get_lease(h2.lease_id)
        assert row1 is not None and row1.state == LeaseState.TERMINATED
        assert row1.terminated_at is not None
        assert row2 is not None and row2.state == LeaseState.ACTIVE
        assert h1.lease_id not in connector.active_handles
        assert h2.lease_id in connector.active_handles

        # Warm worker lookup reflects b1 gone and b2 still active; single-branch None sees neither.
        assert mgr.get_active_warm_worker("colab", branch_id="b1") is None
        active_b2 = mgr.get_active_warm_worker("colab", branch_id="b2")
        assert active_b2 is not None and active_b2.lease_id == h2.lease_id
        assert mgr.get_active_warm_worker("colab") is None
        assert mgr.get_active_warm_worker("colab", branch_id=None) is None

        # Now b3 can acquire using the freed slot!
        h3 = mgr.acquire_warm_worker(
            "colab", ResourceSpec(backend="colab", gpu="T4"), branch_id="b3"
        )
        assert h3.lease_id not in {h1.lease_id, h2.lease_id}
        row3 = gdb.get_lease(h3.lease_id)
        assert row3 is not None and row3.branch_id == "b3" and row3.state == LeaseState.ACTIVE
        active_b3 = mgr.get_active_warm_worker("colab", branch_id="b3")
        assert active_b3 is not None and active_b3.lease_id == h3.lease_id
    finally:
        mgr.release_lab_leases()
        gdb.close()


def test_release_branch_leases_multi_backend_and_cross_lab_and_null_isolation(
    tmp_path: Path,
) -> None:
    """`release_branch_leases` clears all backends for one branch without touching siblings/null."""
    gdb = GlobalLeaseDB(tmp_path / "global_leases_iso.db")
    colab_conn = _MockComputeConnector(name="colab", burn_rate=2.0)
    ssh_conn = _MockComputeConnector(name="ssh", burn_rate=1.0)
    mgr_lab1 = LeaseManager(
        gdb,
        "lab-1",
        {"colab": colab_conn, "ssh": ssh_conn},
        max_budget=100.0,
        reserve_budget=5.0,
        max_concurrent_leases=10,
        auto_start_reaper=False,
    )
    mgr_lab2 = LeaseManager(
        gdb,
        "lab-2",
        {"colab": colab_conn, "ssh": ssh_conn},
        max_budget=100.0,
        reserve_budget=5.0,
        max_concurrent_leases=10,
        auto_start_reaper=False,
    )
    try:
        # lab-1: b1 on colab + ssh, b2 on colab, single-branch (None) on colab.
        h_b1_colab = mgr_lab1.acquire_warm_worker(
            "colab", ResourceSpec(backend="colab", gpu="L4"), branch_id="b1"
        )
        h_b1_ssh = mgr_lab1.acquire_warm_worker(
            "ssh", ResourceSpec(backend="ssh", gpu="A100"), branch_id="b1"
        )
        h_b2_colab = mgr_lab1.acquire_warm_worker(
            "colab", ResourceSpec(backend="colab", gpu="T4"), branch_id="b2"
        )
        h_single_colab = mgr_lab1.acquire_warm_worker(
            "colab", ResourceSpec(backend="colab", gpu="T4"), branch_id=None
        )
        # lab-2: also has a branch named "b1"!
        h_lab2_b1 = mgr_lab2.acquire_warm_worker(
            "colab", ResourceSpec(backend="colab", gpu="L4"), branch_id="b1"
        )

        # Validation: empty or padded branch_id must fail closed without touching anything.
        for bad in ("", "   ", " b1 "):
            with pytest.raises(ValueError, match="branch_id"):
                mgr_lab1.release_branch_leases(bad)
            with pytest.raises(ValueError, match="branch_id"):
                mgr_lab1.branch_lease_cost(bad)
            with pytest.raises(ValueError, match="branch_id"):
                mgr_lab1.get_active_warm_worker("colab", branch_id=bad)
            with pytest.raises(ValueError, match="branch_id"):
                mgr_lab1.acquire_warm_worker(
                    "colab", ResourceSpec(backend="colab", gpu="T4"), branch_id=bad
                )

        # Release lab-1's b1 across both backends.
        count = mgr_lab1.release_branch_leases("b1")
        assert count == 2
        assert gdb.get_lease(h_b1_colab.lease_id).state == LeaseState.TERMINATED  # type: ignore[union-attr]
        assert gdb.get_lease(h_b1_ssh.lease_id).state == LeaseState.TERMINATED  # type: ignore[union-attr]

        # Sibling branch b2, single-branch None, and lab-2's b1 MUST all remain ACTIVE.
        assert gdb.get_lease(h_b2_colab.lease_id).state == LeaseState.ACTIVE  # type: ignore[union-attr]
        assert gdb.get_lease(h_single_colab.lease_id).state == LeaseState.ACTIVE  # type: ignore[union-attr]
        assert gdb.get_lease(h_lab2_b1.lease_id).state == LeaseState.ACTIVE  # type: ignore[union-attr]

        single_warm = mgr_lab1.get_active_warm_worker("colab")
        assert single_warm is not None and single_warm.lease_id == h_single_colab.lease_id
        b2_warm = mgr_lab1.get_active_warm_worker("colab", branch_id="b2")
        assert b2_warm is not None and b2_warm.lease_id == h_b2_colab.lease_id
        lab2_b1_warm = mgr_lab2.get_active_warm_worker("colab", branch_id="b1")
        assert lab2_b1_warm is not None and lab2_b1_warm.lease_id == h_lab2_b1.lease_id
    finally:
        mgr_lab1.release_lab_leases()
        mgr_lab2.release_lab_leases()
        gdb.close()


def test_branch_lease_cost_sums_terminal_and_live_wall_clock_without_bleeding_branches(
    tmp_path: Path,
) -> None:
    """`branch_lease_cost` sums terminal + live wall-clock accrued cost strictly for one branch."""
    gdb = GlobalLeaseDB(tmp_path / "global_leases_cost.db")
    connector = _MockComputeConnector(burn_rate=4.0, available_budget=100.0)
    mgr = LeaseManager(
        gdb,
        "lab-cost",
        {"colab": connector},
        max_budget=100.0,
        reserve_budget=5.0,
        hard_ttl_s=3600,
        auto_start_reaper=False,
    )
    try:
        base_t = datetime(2026, 12, 15, 12, 0, 0, tzinfo=UTC)

        # b1 terminal lease (realized cost = 3.25; must NOT accrue further wall-clock time).
        gdb.insert_lease(
            LeaseRecord(
                lease_id="b1-term",
                lab_id="lab-cost",
                branch_id="b1",
                idempotency_key="lab-cost:b1:colab:T4:b1-term",
                backend="colab",
                gpu_shape="T4",
                state=LeaseState.TERMINATED,
                hard_ttl_s=3600,
                max_budget=10.0,
                estimated_cost=3.25,
                burn_rate_per_hr=4.0,
                created_at=base_t,
                last_activity_at=base_t,
                terminated_at=base_t + timedelta(minutes=30),
            )
        )
        # b1 live ACTIVE lease: burn_rate=6.0/hr, hard_ttl_s=3600 -> 30 min = 3.0 CCU.
        gdb.insert_lease(
            LeaseRecord(
                lease_id="b1-live",
                lab_id="lab-cost",
                branch_id="b1",
                idempotency_key="lab-cost:b1:colab:A100:b1-live",
                backend="colab",
                gpu_shape="A100",
                state=LeaseState.ACTIVE,
                hard_ttl_s=3600,
                max_budget=12.0,
                estimated_cost=0.5,
                burn_rate_per_hr=6.0,
                created_at=base_t,
                last_activity_at=base_t,
            )
        )
        # b2 live lease (must NOT bleed into b1).
        gdb.insert_lease(
            LeaseRecord(
                lease_id="b2-live",
                lab_id="lab-cost",
                branch_id="b2",
                idempotency_key="lab-cost:b2:colab:A100:b2-live",
                backend="colab",
                gpu_shape="A100",
                state=LeaseState.ACTIVE,
                hard_ttl_s=3600,
                max_budget=20.0,
                estimated_cost=10.0,
                burn_rate_per_hr=10.0,
                created_at=base_t,
                last_activity_at=base_t,
            )
        )
        # Single-branch (None) lease & another lab's "b1" lease (must NOT bleed into lab-cost b1).
        gdb.insert_lease(
            LeaseRecord(
                lease_id="single-live",
                lab_id="lab-cost",
                branch_id=None,
                idempotency_key="lab-cost:colab:T4:single-live",
                backend="colab",
                gpu_shape="T4",
                state=LeaseState.ACTIVE,
                hard_ttl_s=3600,
                max_budget=15.0,
                estimated_cost=7.0,
                burn_rate_per_hr=4.0,
                created_at=base_t,
                last_activity_at=base_t,
            )
        )
        gdb.insert_lease(
            LeaseRecord(
                lease_id="other-lab-b1",
                lab_id="other-lab",
                branch_id="b1",
                idempotency_key="other-lab:b1:colab:T4:other-lab-b1",
                backend="colab",
                gpu_shape="T4",
                state=LeaseState.TERMINATED,
                hard_ttl_s=3600,
                max_budget=50.0,
                estimated_cost=25.0,
                burn_rate_per_hr=4.0,
                created_at=base_t,
                last_activity_at=base_t,
                terminated_at=base_t + timedelta(minutes=10),
            )
        )

        # At t = +1 min: wall_cost for b1-live is 0.1 < recorded estimated_cost 0.5 -> uses 0.5.
        assert mgr.branch_lease_cost("b1", now=base_t + timedelta(minutes=1)) == pytest.approx(
            3.25 + 0.5
        )
        # At t = +30 min: wall_cost for b1-live is 3.0 > 0.5 -> 3.25 + 3.0 = 6.25.
        assert mgr.branch_lease_cost("b1", now=base_t + timedelta(minutes=30)) == pytest.approx(
            3.25 + 3.0
        )
        # At t = +3 hours: live lease clamps at hard_ttl_s (1h -> 6.0), terminal stays 3.25.
        assert mgr.branch_lease_cost("b1", now=base_t + timedelta(hours=3)) == pytest.approx(
            3.25 + 6.0
        )
        # b2 cost: at +30 min, wall_cost=5.0 < estimated_cost=10.0 -> 10.0.
        assert mgr.branch_lease_cost("b2", now=base_t + timedelta(minutes=30)) == pytest.approx(
            10.0
        )
        # Unknown branch returns 0.0.
        assert mgr.branch_lease_cost("nonexistent", now=base_t + timedelta(minutes=30)) == 0.0
    finally:
        mgr.release_lab_leases()
        gdb.close()


def test_global_budget_and_reserve_block_overspend_across_concurrent_branches(
    tmp_path: Path,
) -> None:
    """Global `max_budget` and `reserve_budget` strictly gate concurrent branches."""
    gdb = GlobalLeaseDB(tmp_path / "global_leases_budget.db")
    connector = _MockComputeConnector(burn_rate=4.0, available_budget=100.0)
    mgr = LeaseManager(
        gdb,
        "lab-budget",
        {"colab": connector},
        max_budget=10.0,
        reserve_budget=20.0,
        max_concurrent_leases=4,
        auto_start_reaper=False,
    )
    try:
        # b1 reserves 6.0 out of 10.0 global spendable budget.
        h1 = mgr.acquire_warm_worker(
            "colab",
            ResourceSpec(backend="colab", gpu="L4"),
            max_lease_budget=6.0,
            branch_id="b1",
        )
        # b2 requesting 5.0 would push global committed to 11.0 > 10.0 -> blocked BEFORE provision.
        provisions_before = connector.provision_calls
        with pytest.raises(BudgetExceededError):
            mgr.acquire_warm_worker(
                "colab",
                ResourceSpec(backend="colab", gpu="A100+HM"),
                max_lease_budget=5.0,
                branch_id="b2",
            )
        assert connector.provision_calls == provisions_before

        # b2 fits within remaining 4.0.
        h2 = mgr.acquire_warm_worker(
            "colab",
            ResourceSpec(backend="colab", gpu="T4"),
            max_lease_budget=4.0,
            branch_id="b2",
        )
        # Now global committed == 10.0 -> b3 blocked immediately before probe/provision.
        probes_before = connector.probe_calls
        with pytest.raises(BudgetExceededError):
            mgr.acquire_warm_worker(
                "colab",
                ResourceSpec(backend="colab", gpu="T4"),
                max_lease_budget=1.0,
                branch_id="b3",
            )
        assert connector.probe_calls == probes_before
        assert connector.provision_calls == provisions_before + 1

        # Release both leases (tiny accrued cost) and test reserve_budget gate.
        assert mgr.release_branch_leases("b1") == 1
        assert mgr.release_branch_leases("b2") == 1
        assert h1.lease_id not in connector.active_handles
        assert h2.lease_id not in connector.active_handles

        connector.available_budget = 20.0  # <= reserve_budget (20.0)
        provisions_before_res = connector.provision_calls
        with pytest.raises(BudgetExceededError, match="reserve_budget"):
            mgr.acquire_warm_worker(
                "colab",
                ResourceSpec(backend="colab", gpu="L4"),
                max_lease_budget=2.0,
                branch_id="b3",
            )
        assert connector.provision_calls == provisions_before_res

        # Heartbeat reserve_budget check terminates warm branch lease on reuse.
        connector.available_budget = 100.0
        h3 = mgr.acquire_warm_worker(
            "colab",
            ResourceSpec(backend="colab", gpu="L4"),
            max_lease_budget=2.0,
            branch_id="b3",
        )
        connector.heartbeat_remaining_budget = 19.5
        with pytest.raises(BudgetExceededError, match="reserve_budget"):
            mgr.acquire_warm_worker(
                "colab",
                ResourceSpec(backend="colab", gpu="L4"),
                max_lease_budget=2.0,
                branch_id="b3",
            )
        assert gdb.get_lease(h3.lease_id).state == LeaseState.TERMINATED  # type: ignore[union-attr]
        assert h3.lease_id not in connector.active_handles
    finally:
        mgr.release_lab_leases()
        gdb.close()


def test_concurrent_race_enforces_global_budget_and_concurrency_atomically(tmp_path: Path) -> None:
    """Simultaneous branch provisions never overshoot global budget or `max_concurrent_leases`."""
    gdb = GlobalLeaseDB(tmp_path / "global_leases_race.db")
    connector = _MockComputeConnector(burn_rate=6.0, available_budget=100.0)
    mgr = LeaseManager(
        gdb,
        "lab-race",
        {"colab": connector},
        max_budget=10.0,
        reserve_budget=5.0,
        max_concurrent_leases=4,
        auto_start_reaper=False,
    )
    try:
        start_gate = threading.Barrier(3)
        results: list[WorkerHandle] = []
        errors: list[Exception] = []
        res_lock = threading.Lock()

        def _worker(branch_id: str) -> None:
            start_gate.wait(timeout=5.0)
            try:
                handle = mgr.acquire_warm_worker(
                    "colab",
                    ResourceSpec(backend="colab", gpu="L4"),
                    max_lease_budget=6.0,
                    branch_id=branch_id,
                )
                with res_lock:
                    results.append(handle)
            except Exception as exc:
                with res_lock:
                    errors.append(exc)

        with ThreadPoolExecutor(max_workers=3) as pool:
            futs = [pool.submit(_worker, f"b{i}") for i in range(1, 4)]
            for fut in futs:
                fut.result(timeout=5.0)

        # At most one 6.0 lease fits in max_budget=10.0!
        assert len(results) == 1
        assert len(errors) == 2
        assert all(isinstance(err, BudgetExceededError) for err in errors)
        assert connector.provision_calls == 1
        assert gdb.cross_lab_committed_budget() <= 10.0 + 1e-9
    finally:
        mgr.release_lab_leases()
        gdb.close()

    # Now test a 3-branch simultaneous race against max_concurrent_leases=2 (ample budget).
    gdb2 = GlobalLeaseDB(tmp_path / "global_leases_race_conc.db")
    conn2 = _MockComputeConnector(burn_rate=2.0, available_budget=200.0)
    mgr2 = LeaseManager(
        gdb2,
        "lab-race-conc",
        {"colab": conn2},
        max_budget=100.0,
        reserve_budget=5.0,
        max_concurrent_leases=2,
        auto_start_reaper=False,
    )
    try:
        gate2 = threading.Barrier(3)
        handles2: list[WorkerHandle] = []
        errs2: list[Exception] = []
        lock2 = threading.Lock()

        def _conc_worker(branch_id: str) -> None:
            gate2.wait(timeout=5.0)
            try:
                handle = mgr2.acquire_warm_worker(
                    "colab",
                    ResourceSpec(backend="colab", gpu="L4"),
                    branch_id=branch_id,
                )
                with lock2:
                    handles2.append(handle)
            except Exception as exc:
                with lock2:
                    errs2.append(exc)

        with ThreadPoolExecutor(max_workers=3) as pool:
            futs2 = [pool.submit(_conc_worker, f"b{i}") for i in range(1, 4)]
            for fut in futs2:
                fut.result(timeout=5.0)

        assert len(handles2) == 2
        assert len(errs2) == 1
        assert isinstance(errs2[0], LeaseConflictError)
        assert conn2.provision_calls == 2
        assert len(gdb2.list_live_leases(lab_id="lab-race-conc")) == 2
    finally:
        mgr2.release_lab_leases()
        gdb2.close()


def test_release_branch_leases_settles_cost_reclaims_budget_and_force_fresh_stays_isolated(
    tmp_path: Path,
) -> None:
    """Releasing a branch settles wall-clock cost, frees reserved budget, and isolates rotations."""
    gdb = GlobalLeaseDB(tmp_path / "global_leases_settle.db")
    connector = _MockComputeConnector(burn_rate=360.0, available_budget=200.0)
    mgr = LeaseManager(
        gdb,
        "lab-settle",
        {"colab": connector},
        max_budget=10.0,
        reserve_budget=5.0,
        max_concurrent_leases=4,
        auto_start_reaper=False,
    )
    try:
        # Insert an aged live lease for b1 created 10 seconds ago reserving 8.0 CCU
        # (at 360 CCU/hr = 0.1 CCU/s, accrued cost at release is ~1.0 CCU).
        aged_created = datetime.now(UTC) - timedelta(seconds=10)
        aged_lease = LeaseRecord(
            lease_id="lease-b1-aged",
            lab_id="lab-settle",
            branch_id="b1",
            idempotency_key="lab-settle:b1:colab:L4:lease-b1-aged",
            backend="colab",
            gpu_shape="L4",
            state=LeaseState.ACTIVE,
            hard_ttl_s=3600,
            idle_reap_s=900,
            max_budget=8.0,
            estimated_cost=0.0,
            burn_rate_per_hr=360.0,
            created_at=aged_created,
            last_activity_at=aged_created,
            metadata={"branch_id": "b1"},
        )
        gdb.insert_lease(aged_lease)

        # While b1 holds 8.0 reserved budget, b2 cannot reserve 5.0 out of 10.0.
        with pytest.raises(BudgetExceededError):
            mgr.acquire_warm_worker(
                "colab",
                ResourceSpec(backend="colab", gpu="L4"),
                max_lease_budget=5.0,
                branch_id="b2",
            )

        # Releasing b1 settles wall-clock cost (~1.0 CCU) and frees unspent reserved budget!
        assert mgr.release_branch_leases("b1") == 1
        b1_row = gdb.get_lease("lease-b1-aged")
        assert b1_row is not None
        assert b1_row.state == LeaseState.TERMINATED
        assert 0.9 <= b1_row.estimated_cost <= 3.0
        settled_cost = b1_row.estimated_cost

        # Terminal cost stays frozen even far into the future.
        assert mgr.branch_lease_cost(
            "b1", now=datetime.now(UTC) + timedelta(hours=5)
        ) == pytest.approx(settled_cost)

        # Now b2 can reserve 5.0 and b3 can reserve 2.0 cleanly!
        h_b2 = mgr.acquire_warm_worker(
            "colab",
            ResourceSpec(backend="colab", gpu="L4"),
            max_lease_budget=5.0,
            branch_id="b2",
        )
        h_b3 = mgr.acquire_warm_worker(
            "colab",
            ResourceSpec(backend="colab", gpu="T4"),
            max_lease_budget=2.0,
            branch_id="b3",
        )

        # force_fresh on b2 rotates ONLY b2, leaving b3 untouched even while b3 runs a job.
        mgr.begin_job(h_b3.lease_id, "job-b3")
        with pytest.raises(RuntimeError, match="Cannot rotate lease"):
            mgr.acquire_warm_worker(
                "colab",
                ResourceSpec(backend="colab", gpu="T4"),
                max_lease_budget=2.0,
                force_fresh=True,
                branch_id="b3",
            )

        h_b2_fresh = mgr.acquire_warm_worker(
            "colab",
            ResourceSpec(backend="colab", gpu="L4"),
            max_lease_budget=3.0,
            force_fresh=True,
            branch_id="b2",
        )
        assert h_b2_fresh.lease_id != h_b2.lease_id
        assert gdb.get_lease(h_b2.lease_id).state == LeaseState.TERMINATED  # type: ignore[union-attr]
        assert gdb.get_lease(h_b3.lease_id).state == LeaseState.ACTIVE  # type: ignore[union-attr]

        # Preempted worker heartbeat causes get_active_warm_worker to return None for that branch
        # without affecting sibling branches.
        connector.preempted_leases.add(h_b2_fresh.lease_id)
        assert mgr.get_active_warm_worker("colab", branch_id="b2") is None
        active_b3 = mgr.get_active_warm_worker("colab", branch_id="b3")
        assert active_b3 is not None and active_b3.lease_id == h_b3.lease_id
    finally:
        mgr.release_lab_leases()
        gdb.close()


def test_release_lab_leases_and_reap_idle_workers_cover_all_branches(tmp_path: Path) -> None:
    """`reap_idle_workers` and `release_lab_leases` manage leases across ALL branches cleanly."""
    gdb = GlobalLeaseDB(tmp_path / "global_leases_teardown.db")
    colab_conn = _MockComputeConnector(name="colab", burn_rate=2.0)
    ssh_conn = _MockComputeConnector(name="ssh", burn_rate=1.0)
    mgr = LeaseManager(
        gdb,
        "lab-teardown",
        {"colab": colab_conn, "ssh": ssh_conn},
        max_budget=100.0,
        reserve_budget=5.0,
        idle_reap_s=60,
        max_concurrent_leases=10,
        auto_start_reaper=False,
    )
    other_mgr = LeaseManager(
        gdb,
        "other-lab",
        {"colab": colab_conn, "ssh": ssh_conn},
        max_budget=100.0,
        reserve_budget=5.0,
        idle_reap_s=60,
        max_concurrent_leases=10,
        auto_start_reaper=False,
    )
    try:
        h_b1 = mgr.acquire_warm_worker(
            "colab", ResourceSpec(backend="colab", gpu="L4"), branch_id="b1"
        )
        h_b2 = mgr.acquire_warm_worker(
            "colab", ResourceSpec(backend="colab", gpu="A100+HM"), branch_id="b2"
        )
        h_b3 = mgr.acquire_warm_worker("ssh", ResourceSpec(backend="ssh", gpu="T4"), branch_id="b3")
        h_single = mgr.acquire_warm_worker(
            "colab", ResourceSpec(backend="colab", gpu="T4"), branch_id=None
        )
        h_other = other_mgr.acquire_warm_worker(
            "colab", ResourceSpec(backend="colab", gpu="L4"), branch_id="b1"
        )

        # b1 has an active job; b2 is explicitly IDLE; b3 & single have no running jobs.
        mgr.begin_job(h_b1.lease_id, "job-b1")
        mgr.begin_job(h_b2.lease_id, "job-b2")
        mgr.end_job(h_b2.lease_id, "job-b2")

        reaped = mgr.reap_idle_workers(now=datetime.now(UTC) + timedelta(seconds=120))
        assert set(reaped) == {h_b2.lease_id, h_b3.lease_id, h_single.lease_id}
        # Busy b1 and other_lab's lease remain alive!
        assert gdb.get_lease(h_b1.lease_id).state == LeaseState.ACTIVE  # type: ignore[union-attr]
        assert gdb.get_lease(h_other.lease_id).state == LeaseState.ACTIVE  # type: ignore[union-attr]

        # Re-acquire b2 and single-branch so multiple branches are live before release_lab_leases.
        h_b2_new = mgr.acquire_warm_worker(
            "colab", ResourceSpec(backend="colab", gpu="A100+HM"), branch_id="b2"
        )
        h_single_new = mgr.acquire_warm_worker(
            "colab", ResourceSpec(backend="colab", gpu="T4"), branch_id=None
        )
        assert len(gdb.list_live_leases(lab_id="lab-teardown")) == 3

        # release_lab_leases() MUST tear down ALL branches (b1, b2, None) for lab-teardown!
        mgr.release_lab_leases()
        assert gdb.list_live_leases(lab_id="lab-teardown") == []
        for lid in (h_b1.lease_id, h_b2_new.lease_id, h_single_new.lease_id):
            row = gdb.get_lease(lid)
            assert row is not None and row.state == LeaseState.TERMINATED
            assert lid not in colab_conn.active_handles
            assert lid not in ssh_conn.active_handles

        # Other lab's lease MUST remain untouched!
        assert gdb.get_lease(h_other.lease_id).state == LeaseState.ACTIVE  # type: ignore[union-attr]
        assert h_other.lease_id in colab_conn.active_handles
    finally:
        other_mgr.release_lab_leases()
        gdb.close()


def test_single_branch_mode_preserves_legacy_gpu_escalation_and_isolation(tmp_path: Path) -> None:
    """Single-branch (`branch_id=None`) preserves legacy GPU escalation & metadata format."""
    gdb = GlobalLeaseDB(tmp_path / "global_leases_legacy.db")
    connector = _MockComputeConnector(burn_rate=2.0, available_budget=100.0)
    mgr = LeaseManager(
        gdb,
        "lab-legacy",
        {"colab": connector},
        max_budget=50.0,
        reserve_budget=5.0,
        max_concurrent_leases=4,
        auto_start_reaper=False,
    )
    try:
        # Also have a portfolio branch lease active to ensure legacy escalation never touches it.
        h_b1 = mgr.acquire_warm_worker(
            "colab", ResourceSpec(backend="colab", gpu="L4"), branch_id="b1"
        )

        # Single-branch acquisition (default branch_id=None).
        h_t4 = mgr.acquire_warm_worker("colab", ResourceSpec(backend="colab", gpu="T4"))
        row_t4 = gdb.get_lease(h_t4.lease_id)
        assert row_t4 is not None
        assert row_t4.branch_id is None
        assert row_t4.idempotency_key == f"lab-legacy:colab:T4:{h_t4.lease_id}"
        assert "branch_id" not in row_t4.metadata
        assert row_t4.metadata.get("work_dir") == h_t4.work_dir

        # Escalating T4 -> A100+HM terminates old single-branch T4 cleanly before provisioning A100.
        h_a100 = mgr.acquire_warm_worker("colab", ResourceSpec(backend="colab", gpu="A100+HM"))
        assert h_a100.lease_id != h_t4.lease_id
        assert h_a100.gpu_shape == "A100+HM"
        assert gdb.get_lease(h_t4.lease_id).state == LeaseState.TERMINATED  # type: ignore[union-attr]
        assert gdb.get_lease(h_a100.lease_id).state == LeaseState.ACTIVE  # type: ignore[union-attr]
        assert gdb.get_lease(h_a100.lease_id).branch_id is None  # type: ignore[union-attr]

        term_idx = connector.events.index(("terminate", h_t4.lease_id))
        prov_idx = connector.events.index(("provision", h_a100.lease_id, "A100+HM"))
        assert term_idx < prov_idx

        # Portfolio branch b1 was NEVER terminated during single-branch escalation!
        assert gdb.get_lease(h_b1.lease_id).state == LeaseState.ACTIVE  # type: ignore[union-attr]
        assert h_b1.lease_id in connector.active_handles

        # get_active_warm_worker("colab") returns the single-branch A100+HM handle, NOT b1's L4.
        warm_single = mgr.get_active_warm_worker("colab")
        assert warm_single is not None and warm_single.lease_id == h_a100.lease_id
    finally:
        mgr.release_lab_leases()
        gdb.close()


def test_reap_idle_workers_terminates_runaway_branch_lease_exceeding_max_budget(
    tmp_path: Path,
) -> None:
    """Runaway branch leases exceeding `max_budget` are reaped even with an active job."""
    gdb = GlobalLeaseDB(tmp_path / "global_leases_runaway.db")
    connector = _MockComputeConnector(burn_rate=4.0, available_budget=200.0)
    mgr = LeaseManager(
        gdb,
        "lab-runaway",
        {"colab": connector},
        max_budget=50.0,
        reserve_budget=5.0,
        idle_reap_s=900,
        hard_ttl_s=43200,
        max_concurrent_leases=4,
        auto_start_reaper=False,
    )
    try:
        # Branch b1 has max_budget=2.0 at burn_rate=4.0/hr -> exhausts after 30 minutes!
        h_b1 = mgr.acquire_warm_worker(
            "colab",
            ResourceSpec(backend="colab", gpu="L4"),
            max_lease_budget=2.0,
            branch_id="b1",
        )
        # Branch b2 has max_budget=10.0 at burn_rate=4.0/hr -> only 2.0 spent at 30 min (safe).
        h_b2 = mgr.acquire_warm_worker(
            "colab",
            ResourceSpec(backend="colab", gpu="L4"),
            max_lease_budget=10.0,
            branch_id="b2",
        )
        # Single-branch lease (`branch_id=None`) with active job must keep legacy reap behavior.
        h_single = mgr.acquire_warm_worker(
            "colab",
            ResourceSpec(backend="colab", gpu="L4"),
            max_lease_budget=2.0,
            branch_id=None,
        )

        mgr.begin_job(h_b1.lease_id, "job-b1-runaway")
        mgr.begin_job(h_b2.lease_id, "job-b2-ok")
        mgr.begin_job(h_single.lease_id, "job-single-active")

        # After 35 minutes (accrued ~2.33 CCU > b1.max_budget=2.0), ONLY b1 is reaped!
        reaped = mgr.reap_idle_workers(now=datetime.now(UTC) + timedelta(minutes=35))
        assert reaped == [h_b1.lease_id]
        row_b1 = gdb.get_lease(h_b1.lease_id)
        assert row_b1 is not None
        assert row_b1.state == LeaseState.TERMINATED
        assert row_b1.metadata.get("reaped_reason") == "branch_budget_exceeded"
        assert row_b1.estimated_cost >= 2.0
        assert h_b1.lease_id not in connector.active_handles

        # b2 (under budget) and single-branch (active job) MUST stay alive!
        assert gdb.get_lease(h_b2.lease_id).state == LeaseState.ACTIVE  # type: ignore[union-attr]
        assert gdb.get_lease(h_single.lease_id).state == LeaseState.ACTIVE  # type: ignore[union-attr]
        assert h_b2.lease_id in connector.active_handles
        assert h_single.lease_id in connector.active_handles

        # Attempting to reuse b2's live warm lease with exhausted max_lease_budget=0.0 MUST fail!
        with pytest.raises(BudgetExceededError):
            mgr.acquire_warm_worker(
                "colab",
                ResourceSpec(backend="colab", gpu="L4"),
                max_lease_budget=0.0,
                branch_id="b2",
            )
    finally:
        mgr.release_lab_leases()
        gdb.close()


def test_slow_connector_terminate_releases_manager_lock_for_sibling_branch_jobs(
    tmp_path: Path,
) -> None:
    """Blocking `connector.terminate()` must NOT hold `LeaseManager._lock` or stall siblings."""
    gdb = GlobalLeaseDB(tmp_path / "global_leases_nonblocking_term.db")
    term_entered = threading.Event()
    allow_term_finish = threading.Event()

    class _SlowTerminateConnector(_MockComputeConnector):
        def terminate(self, handle: WorkerHandle) -> None:
            if handle.lease_id == slow_target_id[0]:
                term_entered.set()
                assert allow_term_finish.wait(timeout=5.0)
            super().terminate(handle)

    slow_target_id: list[str] = [""]
    connector = _SlowTerminateConnector(burn_rate=2.0, available_budget=200.0)
    mgr = LeaseManager(
        gdb,
        "lab-nonblock",
        {"colab": connector},
        max_budget=50.0,
        reserve_budget=5.0,
        max_concurrent_leases=4,
        auto_start_reaper=False,
    )
    try:
        h_b1 = mgr.acquire_warm_worker(
            "colab", ResourceSpec(backend="colab", gpu="L4"), branch_id="b1"
        )
        h_b2 = mgr.acquire_warm_worker(
            "colab", ResourceSpec(backend="colab", gpu="T4"), branch_id="b2"
        )
        slow_target_id[0] = h_b1.lease_id

        term_done = threading.Event()
        term_result: list[bool] = []

        def _do_term() -> None:
            term_result.append(mgr.terminate_lease(h_b1.lease_id))
            term_done.set()

        t = threading.Thread(target=_do_term, daemon=True)
        t.start()
        assert term_entered.wait(timeout=3.0)

        # While b1 is blocked inside connector.terminate(), b2's begin_job & end_job MUST succeed
        # immediately without blocking on LeaseManager._lock!
        sibling_done = threading.Event()

        def _sibling_ops() -> None:
            mgr.begin_job(h_b2.lease_id, "job-b2-fast")
            mgr.end_job(h_b2.lease_id, "job-b2-fast", estimated_cost=0.1)
            sibling_done.set()

        t_sib = threading.Thread(target=_sibling_ops, daemon=True)
        t_sib.start()
        assert sibling_done.wait(timeout=2.0), (
            "Sibling branch begin_job/end_job blocked while another lease was in terminate()"
        )
        t_sib.join(timeout=2.0)

        allow_term_finish.set()
        assert term_done.wait(timeout=3.0)
        t.join(timeout=2.0)
        assert term_result == [True]
        assert gdb.get_lease(h_b1.lease_id).state == LeaseState.TERMINATED  # type: ignore[union-attr]
        assert gdb.get_lease(h_b2.lease_id).state == LeaseState.IDLE  # type: ignore[union-attr]
    finally:
        allow_term_finish.set()
        mgr.release_lab_leases()
        gdb.close()
