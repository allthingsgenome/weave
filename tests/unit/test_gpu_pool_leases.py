"""TDD unit tests for M1: GPU pool parsing, capability floor, error taxonomy, and LeaseManager."""

from __future__ import annotations

import threading
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from weave.connectors.base import (
    CapacityQuote,
    CapacityUnavailableError,
    ConnectorAuthError,
    ConnectorCancelledError,
    ConnectorError,
    ConnectorPolicyError,
    HeartbeatStatus,
    InvalidSkuError,
    JobRef,
    JobSpec,
    JobStatus,
    StageManifest,
    VerifiedManifest,
    WorkerHandle,
    is_fail_fast_connector_error,
    is_transient_capacity_error,
)
from weave.connectors.colab import ColabConfig, ColabConnector
from weave.lab.db import BudgetExceededError, GlobalLeaseDB
from weave.lab.leases import LeaseManager
from weave.types import (
    COLAB_GPU_CATALOG,
    HIGH_BURN_GPU_SHAPES,
    HIGH_BURN_RATE_THRESHOLD,
    NON_COLAB_GPU_CATALOG,
    CapacityWaitStatus,
    GpuSkuInfo,
    LeaseRecord,
    LeaseState,
    ResourceSpec,
    compute_lease_ttl_fields,
    parse_gpu_pool,
    resolve_gpu_pool_for_min_vram,
)


class _PoolFakeConnector:
    """Configurable scripted ComputeConnector for pool polling, reuse, and error tests."""

    def __init__(
        self,
        *,
        backend: str = "colab",
        probe_fn: Any = None,
        provision_fn: Any = None,
        heartbeat_fn: Any = None,
        burn_rates: dict[str, float] | None = None,
        available_budget: float | None = 200.0,
    ) -> None:
        self._backend = backend
        self._probe_fn = probe_fn
        self._provision_fn = provision_fn
        self._heartbeat_fn = heartbeat_fn
        self._burn_rates = dict(burn_rates or {})
        self._available_budget = available_budget
        self._stop_event = threading.Event()
        self.active_handles: dict[str, WorkerHandle] = {}
        self.events: list[tuple[Any, ...]] = []

    @property
    def name(self) -> str:
        return self._backend

    @property
    def is_stop_requested(self) -> bool:
        return self._stop_event.is_set()

    def request_stop(self) -> None:
        self._stop_event.set()

    def probe(self, spec: ResourceSpec) -> CapacityQuote:
        self.events.append(("probe", spec.gpu))
        if self._probe_fn is not None:
            return self._probe_fn(spec)
        rate = self._burn_rates.get(spec.gpu or "CPU", 1.5)
        return CapacityQuote(
            backend=self._backend,
            available=True,
            gpu_shape=spec.gpu,
            estimated_burn_rate_per_hr=rate,
            available_budget=self._available_budget,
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
        self.events.append(("provision", lease_id, spec.gpu))
        if self._provision_fn is not None:
            handle = self._provision_fn(spec, lease_id, hard_ttl_s, idle_reap_s)
        else:
            rate = self._burn_rates.get(spec.gpu or "CPU", 1.5)
            handle = WorkerHandle(
                lease_id=lease_id,
                backend=self._backend,
                worker_ref=f"{self._backend}:{spec.gpu or 'cpu'}:{lease_id}",
                gpu_shape=spec.gpu,
                work_dir="/content/weave" if self._backend == "colab" else "/workspace",
                burn_rate_per_hr=rate,
            )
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
        self.events.append(("heartbeat", handle.lease_id))
        if self._heartbeat_fn is not None:
            return self._heartbeat_fn(handle)
        return HeartbeatStatus(
            lease_id=handle.lease_id,
            alive=handle.lease_id in self.active_handles,
            gpu_shape=handle.gpu_shape,
            burn_rate_per_hr=handle.burn_rate_per_hr,
        )

    def terminate(self, handle: WorkerHandle) -> None:
        self.events.append(("terminate", handle.lease_id))
        self.active_handles.pop(handle.lease_id, None)

    def list_leases(self) -> list[WorkerHandle]:
        return list(self.active_handles.values())


# ---------------------------------------------------------------------------
# 1. GPU catalog, parse_gpu_pool, resolve_gpu_pool_for_min_vram, TTL, WaitStatus
# ---------------------------------------------------------------------------


def test_gpu_catalog_constants_and_parse_gpu_pool() -> None:
    assert pytest.approx(2.5) == HIGH_BURN_RATE_THRESHOLD
    assert set(COLAB_GPU_CATALOG) == {
        "CPU",
        "CPU+HM",
        "T4",
        "T4+HM",
        "L4",
        "V5E1",
        "V6E1",
        "A100",
        "A100+HM",
        "G4",
        "H100",
    }
    assert COLAB_GPU_CATALOG["G4"].vram_gb == pytest.approx(96.0)
    assert COLAB_GPU_CATALOG["G4"].default_burn_rate_per_hr == pytest.approx(8.80)
    assert COLAB_GPU_CATALOG["A100+HM"].vram_gb == pytest.approx(80.0)
    assert COLAB_GPU_CATALOG["V5E1"].kind == "tpu"
    assert COLAB_GPU_CATALOG["CPU"].kind == "cpu"
    assert frozenset({"V5E1", "V6E1", "A100", "A100+HM", "G4", "H100"}) == HIGH_BURN_GPU_SHAPES
    assert "A100-80GB" in NON_COLAB_GPU_CATALOG
    assert NON_COLAB_GPU_CATALOG["H200"].vram_gb == pytest.approx(141.0)

    assert parse_gpu_pool(None) == []
    assert parse_gpu_pool("") == []
    assert parse_gpu_pool("   ") == []
    assert parse_gpu_pool("l4") == ["L4"]
    assert parse_gpu_pool("g4, a100+hm, A100, H100, g4") == ["G4", "A100+HM", "A100", "H100"]
    assert parse_gpu_pool(["t4", "L4", "T4", "a100+hm"]) == ["T4", "L4", "A100+HM"]

    for bad in (",", "A100,", ",A100", "A100,,H100", "A100, ,H100"):
        with pytest.raises(ValueError):
            parse_gpu_pool(bad)
    for bad_seq in ([""], ["T4", "  "]):
        with pytest.raises(ValueError):
            parse_gpu_pool(bad_seq)


def test_resolve_gpu_pool_for_min_vram_sorting_filtering_and_errors() -> None:
    # Colab: min_vram=80 with high burn -> A100+HM (7.15) < G4 (8.80) < H100 (18.05)
    assert resolve_gpu_pool_for_min_vram(
        80,
        backend="colab",
        allowed_gpus=[],
        allow_high_burn=True,
    ) == ["A100+HM", "G4", "H100"]

    # Colab: min_vram=16 without high burn -> L4 only (V5E1/V6E1/A100+ excluded)
    assert resolve_gpu_pool_for_min_vram(
        16,
        backend="colab",
        allowed_gpus=[],
        allow_high_burn=False,
    ) == ["L4"]

    # Respects policy.allowed_gpus subset
    assert resolve_gpu_pool_for_min_vram(
        40,
        backend="colab",
        allowed_gpus=["H100", "A100", "L4"],
        allow_high_burn=True,
    ) == ["A100", "H100"]

    # Non-Colab (ssh): uses NON_COLAB_GPU_CATALOG + COLAB_GPU_CATALOG with deterministic sort
    assert resolve_gpu_pool_for_min_vram(
        40,
        backend="ssh",
        allowed_gpus=["H200", "A100-80GB", "A100-40GB", "L4"],
        allow_high_burn=True,
    ) == ["A100-40GB", "A100-80GB", "H200"]

    # Non-Colab allow_high_burn=False filters HIGH_BURN_GPU_SHAPES unless rate_overrides lowers it
    assert resolve_gpu_pool_for_min_vram(
        24,
        backend="ssh",
        allowed_gpus=["L4", "A100", "A10G"],
        allow_high_burn=False,
    ) == ["A10G", "L4"]
    assert resolve_gpu_pool_for_min_vram(
        24,
        backend="ssh",
        allowed_gpus=["L4", "A100"],
        allow_high_burn=False,
        rate_overrides={"A100": 1.0, "L4": 1.5},
    ) == ["A100", "L4"]

    # Extra catalog overrides default
    custom_cat = {
        "MYGPU": GpuSkuInfo(
            shape="MYGPU", vram_gb=64.0, default_burn_rate_per_hr=2.0, high_burn=False
        )
    }
    assert resolve_gpu_pool_for_min_vram(
        48,
        backend="ssh",
        allowed_gpus=[],
        allow_high_burn=False,
        extra_catalog=custom_cat,
    ) == ["MYGPU"]

    # Distinct error: none of policy.allowed_gpus have known VRAM metadata
    with pytest.raises(ValueError, match="known VRAM metadata"):
        resolve_gpu_pool_for_min_vram(
            24,
            backend="ssh",
            allowed_gpus=["CUSTOM_CLUSTER_GPU"],
            allow_high_burn=True,
        )

    # Distinct error: known VRAM exists, but none satisfy floor / allow_high_burn
    with pytest.raises(ValueError, match="allow_high_burn"):
        resolve_gpu_pool_for_min_vram(
            40,
            backend="colab",
            allowed_gpus=["T4", "L4", "A100"],
            allow_high_burn=False,
        )

    # Empty allowed_gpus on ssh raises
    with pytest.raises(ValueError, match=r"policy\.allowed_gpus"):
        resolve_gpu_pool_for_min_vram(24, backend="ssh", allowed_gpus=[], allow_high_burn=True)

    # Local rejected
    with pytest.raises(ValueError, match="local"):
        resolve_gpu_pool_for_min_vram(16, backend="local", allowed_gpus=[], allow_high_burn=False)

    # Invalid min_vram_gb
    for bad_vram in (0, -8.0, float("nan"), float("inf"), True):
        with pytest.raises(ValueError):
            resolve_gpu_pool_for_min_vram(
                bad_vram,
                backend="colab",
                allowed_gpus=[],
                allow_high_burn=True,
            )


def test_compute_lease_ttl_fields_and_capacity_wait_status() -> None:
    old_created = datetime.now(UTC) - timedelta(hours=11)
    prov_lease = LeaseRecord(
        lease_id="lease-prov",
        lab_id="lab-1",
        idempotency_key="k1",
        backend="colab",
        gpu_shape="A100",
        state=LeaseState.PROVISIONING,
        hard_ttl_s=43200,
        created_at=old_created,
        last_activity_at=old_created,
    )
    ttl = compute_lease_ttl_fields(prov_lease)
    assert ttl == {"lease_age_s": 0.0, "remaining_ttl_s": 43200.0, "ttl_warning": None}

    now = datetime.now(UTC)
    status = CapacityWaitStatus(
        request_id="req-123",
        operation="exec",
        backend="colab",
        pool=["G4", "A100+HM"],
        started_at=now,
        updated_at=now,
        round=2,
        elapsed_wait_s=15.0,
        next_retry_s=30.0,
        last_error="412 Allocation refused",
    )
    assert status.state == "WAITING_FOR_CAPACITY"
    assert status.ccu_cost == 0.0
    assert status.burn_rate_per_hr == 0.0


# ---------------------------------------------------------------------------
# 2. Error taxonomy & ColabConnector SKU / probe / provision / from_policy
# ---------------------------------------------------------------------------


def test_connector_error_taxonomy_and_classification() -> None:
    assert issubclass(ConnectorAuthError, CapacityUnavailableError)
    assert issubclass(InvalidSkuError, CapacityUnavailableError)
    assert issubclass(ConnectorPolicyError, CapacityUnavailableError)
    assert ConnectorAuthError("bad oauth").retryable is False
    assert InvalidSkuError("bad sku").retryable is False
    assert ConnectorPolicyError("bad policy").retryable is False

    # Fail-fast errors
    for err in (
        ConnectorCancelledError("cancelled"),
        KeyboardInterrupt(),
        PermissionError("denied"),
        ValueError("bad value"),
        RuntimeError("simulated provision crash"),
        ConnectorAuthError("oauth fail"),
        InvalidSkuError("unknown"),
        ConnectorPolicyError("disallowed"),
        ConnectorError("non-retryable", retryable=False),
        CapacityUnavailableError("Invalid OAuth client secret"),
        CapacityUnavailableError("HTTP 401 unauthorized"),
        CapacityUnavailableError("Colab CCU balance 0.40 <= reserve 0.50"),
        CapacityUnavailableError("disallowed by policy: allow_high_burn=False"),
        CapacityUnavailableError("Invalid choice: 'B200'"),
        CapacityUnavailableError("Colab Apptainer SIF / CLI binary is unavailable"),
    ):
        assert is_fail_fast_connector_error(err) is True, f"Expected fail-fast for {err!r}"
        assert is_transient_capacity_error(err) is False, f"Expected non-transient for {err!r}"

    # Transient capacity errors
    transient_cases: tuple[BaseException, ...] = (
        CapacityUnavailableError("Allocation refused (precondition failed)"),
        TimeoutError("timed out"),
        ConnectorError("Colab CLI timed out after 180.0s"),
        ConnectorError("HTTP 429 too many requests"),
        ConnectorError("503 service unavailable"),
        ConnectorError("WebSocket connection was lost"),
    )
    for t_err in transient_cases:
        assert is_fail_fast_connector_error(t_err) is False, f"Expected non-fail-fast for {t_err!r}"
        assert is_transient_capacity_error(t_err) is True, f"Expected transient for {t_err!r}"


def test_colab_connector_from_policy_sku_validation_and_error_classification(
    sandbox_tmp_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from weave.types import CampaignPolicy

    monkeypatch.delenv("WEAVE_COLAB_ACQUIRE_RETRIES", raising=False)
    policy = CampaignPolicy(lab_id="lab-colab-pol", allowed_backends=["colab"])
    conn_pol = ColabConnector.from_policy(policy)
    assert conn_pol.config.acquire_retries == 0

    budget_script = sandbox_tmp_dir / "colab_budget.py"
    budget_script.write_text("# stub\n", encoding="utf-8")
    conn = ColabConnector(
        ColabConfig(
            colab_cmd="colab",
            budget_script=budget_script,
            staging_root=sandbox_tmp_dir / "stage",
        )
    )

    spawned = False

    def _fail_if_spawned(*_a: Any, **_kw: Any) -> tuple[int, str, str]:
        nonlocal spawned
        spawned = True
        return 0, "{}", ""

    conn._run_cli = _fail_if_spawned  # type: ignore[method-assign]
    with pytest.raises(InvalidSkuError):
        conn.probe(ResourceSpec(backend="colab", gpu="B200"))
    with pytest.raises(InvalidSkuError):
        conn.provision(ResourceSpec(backend="colab", gpu="B200"), lease_id="lease-bad-sku")
    assert spawned is False

    # Transient colab_budget.py failure in probe() -> CapacityQuote(available=False, retryable=True)
    def _transient_budget(*_a: Any, **_kw: Any) -> tuple[int, str, str]:
        return 1, "", "503 service unavailable"

    conn._run_cli = _transient_budget  # type: ignore[method-assign]
    quote = conn.probe(ResourceSpec(backend="colab", gpu="A100"))
    assert quote.available is False
    assert quote.metadata.get("retryable") is True

    # Auth colab_budget.py failure in probe() -> raises ConnectorAuthError immediately
    def _auth_budget(*_a: Any, **_kw: Any) -> tuple[int, str, str]:
        return 1, "", "Invalid OAuth client secret"

    conn._run_cli = _auth_budget  # type: ignore[method-assign]
    with pytest.raises(ConnectorAuthError):
        conn.probe(ResourceSpec(backend="colab", gpu="A100"))

    # provision() classifies auth vs invalid SKU vs transient CapacityUnavailableError
    conn_no_budget = ColabConnector(
        ColabConfig(colab_cmd="colab", budget_script=None, staging_root=sandbox_tmp_dir / "stage2")
    )
    conn_no_budget._run_cli = lambda *_a, **_kw: (1, "", "HTTP 401 unauthorized")  # type: ignore[method-assign]
    with pytest.raises(ConnectorAuthError):
        conn_no_budget.provision(ResourceSpec(backend="colab", gpu="T4"), lease_id="l-auth")

    conn_no_budget._run_cli = lambda *_a, **_kw: (1, "", "Invalid choice: 'L4'")  # type: ignore[method-assign]
    with pytest.raises(InvalidSkuError):
        conn_no_budget.provision(ResourceSpec(backend="colab", gpu="L4"), lease_id="l-sku")

    conn_no_budget._run_cli = lambda *_a, **_kw: (1, "", "Allocation refused (412)")  # type: ignore[method-assign]
    with pytest.raises(CapacityUnavailableError) as exc_info:
        conn_no_budget.provision(ResourceSpec(backend="colab", gpu="L4"), lease_id="l-cap")
    assert not isinstance(exc_info.value, (ConnectorAuthError, InvalidSkuError))


# ---------------------------------------------------------------------------
# 3. GlobalLeaseDB created_at update + PROVISIONING TTL exclusion
# ---------------------------------------------------------------------------


def test_global_lease_db_updates_created_at_and_excludes_provisioning_from_ttl_reap(
    sandbox_tmp_dir: Path,
) -> None:
    gdb = GlobalLeaseDB(sandbox_tmp_dir / "global.db")
    try:
        t0 = datetime.now(UTC) - timedelta(hours=5)
        rec = LeaseRecord(
            lease_id="lease-ttl-1",
            lab_id="lab-ttl",
            idempotency_key="idem-ttl-1",
            backend="colab",
            gpu_shape="A100",
            state=LeaseState.PROVISIONING,
            hard_ttl_s=3600,
            idle_reap_s=600,
            created_at=t0,
            last_activity_at=t0,
        )
        gdb.insert_lease(rec)
        # PROVISIONING must NOT be reaped for hard_ttl_s!
        assert gdb.find_reapable_leases(now=datetime.now(UTC), lab_id="lab-ttl") == []

        t_act = datetime.now(UTC)
        updated = gdb.transition_lease(
            "lease-ttl-1",
            LeaseState.ACTIVE,
            worker_ref="sess-1",
            created_at=t_act,
            last_activity_at=t_act,
        )
        assert abs((updated.created_at - t_act).total_seconds()) < 1.0
        fetched = gdb.get_lease("lease-ttl-1")
        assert fetched is not None
        assert abs((fetched.created_at - t_act).total_seconds()) < 1.0
        # Verify SQL column `created_at` itself was updated too
        with gdb._read_conn() as conn:
            row = conn.execute(
                "SELECT created_at FROM leases WHERE lease_id = ?", ("lease-ttl-1",)
            ).fetchone()
            assert row is not None
            parsed_created = datetime.fromisoformat(str(row["created_at"]))
            assert parsed_created.year == t_act.year
            assert abs((parsed_created - t_act).total_seconds()) < 1.0
    finally:
        gdb.close()


# ---------------------------------------------------------------------------
# 4. LeaseManager pool acquisition, reuse, mismatch guard, backoff, zero cost/TTL, cancel
# ---------------------------------------------------------------------------


def test_lease_manager_pool_empty_reuse_tiebreak_and_mismatch_guard(
    sandbox_tmp_dir: Path,
) -> None:
    gdb = GlobalLeaseDB(sandbox_tmp_dir / "global.db")
    conn = _PoolFakeConnector(backend="colab")
    mgr = LeaseManager(
        gdb,
        "lab-pool",
        {"colab": conn},
        max_budget=50.0,
        reserve_budget=5.0,
        auto_start_reaper=False,
    )
    try:
        with pytest.raises(ValueError, match="gpu_pool"):
            mgr.acquire_warm_worker("colab", ResourceSpec(backend="colab"), gpu_pool=[])

        # Acquire A100 first, then request pool ["L4", "A100"] -> reuses A100 without provision
        h_a100 = mgr.acquire_warm_worker("colab", ResourceSpec(backend="colab", gpu="A100"))
        conn.events.clear()
        h_reused = mgr.acquire_warm_worker(
            "colab", ResourceSpec(backend="colab"), gpu_pool=["L4", "A100"]
        )
        assert h_reused.lease_id == h_a100.lease_id
        assert not any(e[0] == "provision" for e in conn.events)

        # Deterministic tie-breaking: add a second live L4 lease in DB + conn._handles
        l4_handle = WorkerHandle(
            lease_id="lease-l4-in-handles",
            backend="colab",
            worker_ref="colab:L4:extra",
            gpu_shape="L4",
            burn_rate_per_hr=1.62,
        )
        conn.active_handles[l4_handle.lease_id] = l4_handle
        gdb.insert_lease(
            LeaseRecord(
                lease_id=l4_handle.lease_id,
                lab_id="lab-pool",
                idempotency_key="idem-l4-extra",
                backend="colab",
                gpu_shape="L4",
                state=LeaseState.IDLE,
                worker_ref=l4_handle.worker_ref,
                created_at=datetime.now(UTC) - timedelta(minutes=5),
                last_activity_at=datetime.now(UTC),
            )
        )
        mgr._handles[l4_handle.lease_id] = l4_handle
        # Earliest pool index (L4 at 0 < A100 at 1) wins!
        h_tie = mgr.acquire_warm_worker(
            "colab", ResourceSpec(backend="colab"), gpu_pool=["L4", "A100"]
        )
        assert h_tie.lease_id == l4_handle.lease_id

        # Same pool index + both in _handles -> newest created_at wins!
        l4_newer = WorkerHandle(
            lease_id="lease-l4-newer",
            backend="colab",
            worker_ref="colab:L4:newer",
            gpu_shape="L4",
            burn_rate_per_hr=1.62,
        )
        conn.active_handles[l4_newer.lease_id] = l4_newer
        gdb.insert_lease(
            LeaseRecord(
                lease_id=l4_newer.lease_id,
                lab_id="lab-pool",
                idempotency_key="idem-l4-newer",
                backend="colab",
                gpu_shape="L4",
                state=LeaseState.IDLE,
                worker_ref=l4_newer.worker_ref,
                created_at=datetime.now(UTC) - timedelta(seconds=10),
                last_activity_at=datetime.now(UTC),
            )
        )
        mgr._handles[l4_newer.lease_id] = l4_newer
        h_newest = mgr.acquire_warm_worker(
            "colab", ResourceSpec(backend="colab"), gpu_pool=["L4", "A100"]
        )
        assert h_newest.lease_id == l4_newer.lease_id
        # Clean up l4_newer before testing fallback & mismatch guard on l4_handle
        mgr.terminate_lease(l4_newer.lease_id)

        # Heartbeat fallback when lease_id is NOT in mgr._handles (reattach vs dead)
        mgr._handles.pop(l4_handle.lease_id, None)
        mgr._handles.pop(h_a100.lease_id, None)
        # Keep only l4_handle alive on connector; kill h_a100 on connector
        conn.active_handles.pop(h_a100.lease_id, None)
        h_fb = mgr.acquire_warm_worker(
            "colab", ResourceSpec(backend="colab"), gpu_pool=["A100", "L4"]
        )
        assert h_fb.lease_id == l4_handle.lease_id
        assert gdb.get_lease(h_a100.lease_id).state == LeaseState.TERMINATED  # type: ignore[union-attr]

        # Active job on mismatched lease -> refuses with RuntimeError BEFORE terminating or polling
        mgr.begin_job(l4_handle.lease_id, "job-running-1")
        conn.events.clear()
        with pytest.raises(RuntimeError, match="still running"):
            mgr.acquire_warm_worker("colab", ResourceSpec(backend="colab"), gpu_pool=["G4", "H100"])
        assert l4_handle.lease_id in conn.active_handles
        assert not any(e[0] in {"terminate", "probe", "provision"} for e in conn.events)

        # Once job ends (idle mismatched lease) -> terminates with rotated_reason=gpu_pool_mismatch
        mgr.end_job(l4_handle.lease_id, "job-running-1")
        h_g4 = mgr.acquire_warm_worker(
            "colab", ResourceSpec(backend="colab"), gpu_pool=["G4", "H100"]
        )
        assert h_g4.gpu_shape == "G4"
        old_rec = gdb.get_lease(l4_handle.lease_id)
        assert old_rec is not None
        assert old_rec.state == LeaseState.TERMINATED
        assert old_rec.metadata.get("rotated_reason") == "gpu_pool_mismatch"
    finally:
        mgr.release_lab_leases()
        gdb.close()


def test_lease_manager_round_robin_backoff_zero_cost_zero_ttl_and_wait_events(
    sandbox_tmp_dir: Path,
) -> None:
    gdb = GlobalLeaseDB(sandbox_tmp_dir / "global.db")
    attempt_log: list[str] = []
    # Wait inside provision() to prove created_at is set AFTER provision() returns
    provision_delay_s = 0.08

    def _scripted_provision(
        spec: ResourceSpec, lease_id: str, _hard_ttl: int, _idle_reap: int
    ) -> WorkerHandle:
        gpu = spec.gpu or "CPU"
        attempt_log.append(gpu)
        # Round 0 (attempts 1,2): G4 and A100+HM fail transiently
        # Round 1 (attempts 3,4): G4 and A100+HM fail transiently
        # Round 2 (attempt 5): G4 fails, (attempt 6): A100+HM succeeds!
        if len(attempt_log) <= 5:
            raise CapacityUnavailableError(f"412 Allocation refused for {gpu}")
        time.sleep(provision_delay_s)
        return WorkerHandle(
            lease_id=lease_id,
            backend="colab",
            worker_ref=f"colab:{gpu}:{lease_id}",
            gpu_shape=gpu,
            burn_rate_per_hr=7.15,
        )

    conn = _PoolFakeConnector(
        backend="colab",
        provision_fn=_scripted_provision,
        burn_rates={"G4": 8.80, "A100+HM": 7.15},
    )
    wait_events: list[dict[str, Any]] = []
    mgr = LeaseManager(
        gdb,
        "lab-backoff",
        {"colab": conn},
        max_budget=100.0,
        reserve_budget=5.0,
        hard_ttl_s=43200,
        auto_start_reaper=False,
    )
    try:
        t_call_start = datetime.now(UTC)
        handle = mgr.acquire_warm_worker(
            "colab",
            ResourceSpec(backend="colab"),
            gpu_pool=["G4", "A100+HM"],
            wait_poll_schedule_s=(0.01, 0.02, 0.04, 0.08),
            on_wait_event=wait_events.append,
        )
        assert handle.gpu_shape == "A100+HM"
        # Round-robin order across 3 rounds
        assert attempt_log == ["G4", "A100+HM", "G4", "A100+HM", "G4", "A100+HM"]

        # Wait events lifecycle: waiting(round=1), waiting(round=2), acquired
        assert [ev["event"] for ev in wait_events] == ["waiting", "waiting", "acquired"]
        assert wait_events[0]["round"] == 1
        assert wait_events[0]["next_retry_s"] == pytest.approx(0.01)
        assert wait_events[0]["ccu_cost"] == 0.0
        assert wait_events[1]["round"] == 2
        assert wait_events[1]["next_retry_s"] == pytest.approx(0.02)
        assert wait_events[2]["gpu_shape"] == "A100+HM"

        # Zero cost on all failed PROVISIONING attempts
        failed_leases = gdb.list_leases(lab_id="lab-backoff", states=[LeaseState.FAILED])
        assert len(failed_leases) == 5
        assert all(fl.estimated_cost == 0.0 for fl in failed_leases)

        # Zero TTL loss: ACTIVE lease created_at is set AFTER provision() returned (>= delay)
        active_lease = gdb.get_lease(handle.lease_id)
        assert active_lease is not None
        assert active_lease.state == LeaseState.ACTIVE
        assert (active_lease.created_at - t_call_start).total_seconds() >= provision_delay_s
        assert abs((handle.created_at - active_lease.created_at).total_seconds()) < 0.05
        assert active_lease.metadata.get("pool") == ["G4", "A100+HM"]
    finally:
        mgr.release_lab_leases()
        gdb.close()


def test_lease_manager_backoff_schedule_caps_at_600s_with_jitter_and_timeout_clamps(
    sandbox_tmp_dir: Path,
) -> None:
    gdb = GlobalLeaseDB(sandbox_tmp_dir / "global.db")
    conn = _PoolFakeConnector(
        backend="colab",
        probe_fn=lambda spec: CapacityQuote(
            backend="colab", available=False, gpu_shape=spec.gpu, reason="412 capacity limit"
        ),
    )
    mgr = LeaseManager(
        gdb,
        "lab-sched",
        {"colab": conn},
        max_budget=50.0,
        reserve_budget=5.0,
        auto_start_reaper=False,
    )
    recorded_waits: list[dict[str, Any]] = []
    observed_sleeps: list[float] = []
    orig_wait = mgr._acquire_stop_event.wait
    fake_now = [1000.0]

    def _fast_wait(timeout: float | None = None) -> bool:
        if timeout is not None:
            observed_sleeps.append(timeout)
            fake_now[0] += timeout
        return mgr._acquire_stop_event.is_set()

    mgr._acquire_stop_event.wait = _fast_wait  # type: ignore[method-assign]
    import weave.lab.leases as leases_mod

    orig_mono = leases_mod.time.monotonic
    leases_mod.time.monotonic = lambda: fake_now[0]
    try:
        # 1) Deterministic zero-jitter run verifies full adaptive schedule cap at 600s + clamp.
        # Sum of (15+30+60+120+240+360+480+600+600) = 2505; timeout=2510 -> final clamp = 5.0
        with pytest.raises(CapacityUnavailableError):
            mgr.acquire_warm_worker(
                "colab",
                ResourceSpec(backend="colab"),
                gpu_pool=["G4"],
                acquire_timeout_s=2510.0,
                wait_jitter_fraction=0.0,
                on_wait_event=recorded_waits.append,
            )
        waiting_delays = [e["next_retry_s"] for e in recorded_waits if e["event"] == "waiting"]
        assert waiting_delays == [
            15.0,
            30.0,
            60.0,
            120.0,
            240.0,
            360.0,
            480.0,
            600.0,
            600.0,
            5.0,
        ]
        assert recorded_waits[-1]["event"] == "timeout"

        # 2) Default run applies +-15% jitter around the adaptive schedule and clamps to deadline.
        recorded_waits.clear()
        with pytest.raises(CapacityUnavailableError):
            mgr.acquire_warm_worker(
                "colab",
                ResourceSpec(backend="colab"),
                gpu_pool=["G4"],
                acquire_timeout_s=260.0,
                on_wait_event=recorded_waits.append,
            )
        jittered = [e["next_retry_s"] for e in recorded_waits if e["event"] == "waiting"]
        assert len(jittered) >= 4
        for idx, expected_base in enumerate((15.0, 30.0, 60.0, 120.0)):
            assert expected_base * 0.85 <= jittered[idx] <= expected_base * 1.15
        assert recorded_waits[-1]["event"] == "timeout"

        # 3) acquire_timeout_s == 0.0 tries once and fails immediately without sleeping.
        recorded_waits.clear()
        with pytest.raises(CapacityUnavailableError):
            mgr.acquire_warm_worker(
                "colab",
                ResourceSpec(backend="colab"),
                gpu_pool=["G4"],
                acquire_timeout_s=0.0,
                on_wait_event=recorded_waits.append,
            )
        assert recorded_waits == []
    finally:
        leases_mod.time.monotonic = orig_mono
        mgr._acquire_stop_event.wait = orig_wait  # type: ignore[method-assign]
        mgr.release_lab_leases()
        gdb.close()


def test_lease_manager_fail_fast_errors_do_not_poll_or_sleep(
    sandbox_tmp_dir: Path,
) -> None:
    gdb = GlobalLeaseDB(sandbox_tmp_dir / "global.db")
    try:
        # 1. max_burn_rate_per_hr -> ConnectorPolicyError on first candidate
        conn_burn = _PoolFakeConnector(backend="colab", burn_rates={"A100": 5.35})
        mgr = LeaseManager(
            gdb,
            "lab-ff",
            {"colab": conn_burn},
            max_budget=50.0,
            reserve_budget=5.0,
            auto_start_reaper=False,
        )
        events: list[dict[str, Any]] = []
        with pytest.raises(ConnectorPolicyError):
            mgr.acquire_warm_worker(
                "colab",
                ResourceSpec(backend="colab"),
                gpu_pool=["A100", "T4"],
                max_burn_rate_per_hr=2.5,
                on_wait_event=events.append,
            )
        assert events == []
        assert [e for e in conn_burn.events if e[0] == "probe"] == [("probe", "A100")]

        # 2. Auth error -> ConnectorAuthError immediately
        conn_auth = _PoolFakeConnector(
            backend="colab",
            provision_fn=lambda *_a: (_ for _ in ()).throw(ConnectorAuthError("Invalid OAuth")),
        )
        mgr_auth = LeaseManager(
            gdb,
            "lab-ff2",
            {"colab": conn_auth},
            max_budget=50.0,
            reserve_budget=5.0,
            auto_start_reaper=False,
        )
        with pytest.raises(ConnectorAuthError):
            mgr_auth.acquire_warm_worker(
                "colab", ResourceSpec(backend="colab"), gpu_pool=["G4", "A100"]
            )
        assert next(e for e in conn_auth.events if e[0] == "provision")[2] == "G4"
        assert len([e for e in conn_auth.events if e[0] == "provision"]) == 1

        # 3. Invalid SKU -> InvalidSkuError immediately
        conn_sku = _PoolFakeConnector(
            backend="colab",
            probe_fn=lambda _spec: (_ for _ in ()).throw(InvalidSkuError("Bad SKU")),
        )
        mgr_sku = LeaseManager(
            gdb,
            "lab-ff3",
            {"colab": conn_sku},
            max_budget=50.0,
            reserve_budget=5.0,
            auto_start_reaper=False,
        )
        with pytest.raises(InvalidSkuError):
            mgr_sku.acquire_warm_worker(
                "colab", ResourceSpec(backend="colab"), gpu_pool=["BAD", "T4"]
            )
        assert len([e for e in conn_sku.events if e[0] == "probe"]) == 1

        # 4. Reserve budget -> BudgetExceededError immediately
        conn_res = _PoolFakeConnector(backend="colab", available_budget=4.0)
        mgr_res = LeaseManager(
            gdb,
            "lab-ff4",
            {"colab": conn_res},
            max_budget=50.0,
            reserve_budget=5.0,
            auto_start_reaper=False,
        )
        with pytest.raises(BudgetExceededError):
            mgr_res.acquire_warm_worker(
                "colab", ResourceSpec(backend="colab"), gpu_pool=["T4", "L4"]
            )
        assert len([e for e in conn_res.events if e[0] == "probe"]) == 1

        # 5. Balance <= reserve string from probe quote -> BudgetExceededError / fail-fast
        conn_qbal = _PoolFakeConnector(
            backend="colab",
            probe_fn=lambda spec: CapacityQuote(
                backend="colab",
                available=False,
                gpu_shape=spec.gpu,
                reason="Colab CCU balance 0.40 <= reserve 0.50",
            ),
        )
        mgr_qbal = LeaseManager(
            gdb,
            "lab-ff5",
            {"colab": conn_qbal},
            max_budget=50.0,
            reserve_budget=5.0,
            auto_start_reaper=False,
        )
        with pytest.raises(CapacityUnavailableError, match=r"balance 0\.40 <= reserve 0\.50"):
            mgr_qbal.acquire_warm_worker(
                "colab", ResourceSpec(backend="colab"), gpu_pool=["T4", "L4"]
            )
        assert len([e for e in conn_qbal.events if e[0] == "probe"]) == 1
    finally:
        gdb.close()


def test_lease_manager_cancellation_nonblocking_lock_and_ephemeral_isolation(
    sandbox_tmp_dir: Path,
) -> None:
    gdb = GlobalLeaseDB(sandbox_tmp_dir / "global.db")
    conn = _PoolFakeConnector(
        backend="colab",
        probe_fn=lambda spec: CapacityQuote(
            backend="colab", available=False, gpu_shape=spec.gpu, reason="412 Allocation refused"
        ),
    )
    mgr = LeaseManager(
        gdb,
        "lab-cancel",
        {"colab": conn},
        max_budget=50.0,
        reserve_budget=5.0,
        auto_start_reaper=False,
    )
    try:
        # 1. stop_event cancels waiting loop cleanly (< 0.2s) without holding prov_lock
        stop_ev = threading.Event()
        events: list[dict[str, Any]] = []
        exc_box: list[BaseException] = []

        def _waiter() -> None:
            try:
                mgr.acquire_warm_worker(
                    "colab",
                    ResourceSpec(backend="colab"),
                    gpu_pool=["G4"],
                    wait_poll_schedule_s=(60.0,),
                    stop_event=stop_ev,
                    on_wait_event=events.append,
                )
            except BaseException as exc:
                exc_box.append(exc)

        t = threading.Thread(target=_waiter, daemon=True)
        t.start()
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline and not events:
            time.sleep(0.01)
        assert events and events[0]["event"] == "waiting"

        # prov_lock MUST NOT be held while sleeping!
        prov_lock = mgr._provision_lock_for("colab")
        assert prov_lock.acquire(blocking=False) is True
        prov_lock.release()

        t0 = time.monotonic()
        stop_ev.set()
        t.join(timeout=2.0)
        assert not t.is_alive()
        assert time.monotonic() - t0 < 0.3
        assert len(exc_box) == 1 and isinstance(exc_box[0], ConnectorCancelledError)
        assert events[-1]["event"] == "cancelled"

        # 2. LeaseManager.request_stop() also cancels a waiting acquire loop
        events2: list[dict[str, Any]] = []
        exc_box2: list[BaseException] = []
        conn2 = _PoolFakeConnector(
            backend="colab",
            probe_fn=lambda spec: CapacityQuote(
                backend="colab",
                available=False,
                gpu_shape=spec.gpu,
                reason="412 Allocation refused",
            ),
        )
        mgr2 = LeaseManager(
            gdb,
            "lab-cancel-2",
            {"colab": conn2},
            max_budget=50.0,
            reserve_budget=5.0,
            auto_start_reaper=False,
        )
        t2 = threading.Thread(
            target=lambda: _run_and_capture(
                lambda: mgr2.acquire_warm_worker(
                    "colab",
                    ResourceSpec(backend="colab"),
                    gpu_pool=["G4"],
                    wait_poll_schedule_s=(60.0,),
                    on_wait_event=events2.append,
                ),
                exc_box2,
            ),
            daemon=True,
        )
        t2.start()
        deadline2 = time.monotonic() + 3.0
        while time.monotonic() < deadline2 and not events2:
            time.sleep(0.01)
        mgr2.request_stop()
        t2.join(timeout=2.0)
        assert not t2.is_alive()
        assert len(exc_box2) == 1 and isinstance(exc_box2[0], ConnectorCancelledError)
        assert events2[-1]["event"] == "cancelled"

        # 2b. release_lab_leases() cancels an in-flight waiter without poisoning future calls
        events2b: list[dict[str, Any]] = []
        exc_box2b: list[BaseException] = []
        mgr2b = LeaseManager(
            gdb,
            "lab-cancel-2b",
            {"colab": conn2},
            max_budget=50.0,
            reserve_budget=5.0,
            auto_start_reaper=False,
        )
        t2b = threading.Thread(
            target=lambda: _run_and_capture(
                lambda: mgr2b.acquire_warm_worker(
                    "colab",
                    ResourceSpec(backend="colab"),
                    gpu_pool=["G4"],
                    wait_poll_schedule_s=(60.0,),
                    on_wait_event=events2b.append,
                ),
                exc_box2b,
            ),
            daemon=True,
        )
        t2b.start()
        deadline2b = time.monotonic() + 3.0
        while time.monotonic() < deadline2b and not events2b:
            time.sleep(0.01)
        mgr2b.release_lab_leases()
        t2b.join(timeout=2.0)
        assert not t2b.is_alive()
        assert len(exc_box2b) == 1 and isinstance(exc_box2b[0], ConnectorCancelledError)
        assert events2b[-1]["event"] == "cancelled"

        # 3. acquire_ephemeral_worker polls pool cleanly and does NOT disturb warm lease!
        warm_conn = _PoolFakeConnector(
            backend="colab", burn_rates={"T4": 1.13, "L4": 1.62, "A100": 5.35}
        )
        mgr_eph = LeaseManager(
            gdb,
            "lab-eph",
            {"colab": warm_conn},
            max_budget=50.0,
            reserve_budget=5.0,
            auto_start_reaper=False,
        )
        warm_h = mgr_eph.acquire_warm_worker("colab", ResourceSpec(backend="colab", gpu="T4"))
        mgr_eph.begin_job(warm_h.lease_id, "train-job-1")

        eph_attempts: list[str] = []

        def _eph_prov(
            spec: ResourceSpec, lease_id: str, _ttl: int, _idle: int
        ) -> WorkerHandle:
            gpu = spec.gpu or "CPU"
            eph_attempts.append(gpu)
            if len(eph_attempts) == 1:
                raise CapacityUnavailableError("412 refused")
            return WorkerHandle(
                lease_id=lease_id,
                backend="colab",
                worker_ref=f"colab:{gpu}:{lease_id}",
                gpu_shape=gpu,
                burn_rate_per_hr=1.62,
            )

        warm_conn._provision_fn = _eph_prov
        eph_h = mgr_eph.acquire_ephemeral_worker(
            "colab",
            ResourceSpec(backend="colab"),
            lease_id="evalvm-test-1",
            hard_ttl_s=1800,
            idle_reap_s=900,
            lease_metadata={"ephemeral_eval_vm": True, "eval_tag": "1"},
            gpu_pool=["A100", "L4"],
            wait_poll_schedule_s=(0.01,),
        )
        assert eph_h.gpu_shape == "L4"
        assert eph_attempts == ["A100", "L4"]
        assert warm_h.lease_id in warm_conn.active_handles
        assert gdb.get_lease(warm_h.lease_id).state == LeaseState.ACTIVE  # type: ignore[union-attr]
        mgr_eph.release_lab_leases()
    finally:
        mgr.release_lab_leases()
        gdb.close()


def _run_and_capture(fn: Any, box: list[BaseException]) -> None:
    try:
        fn()
    except BaseException as exc:
        box.append(exc)


def test_lease_manager_concurrent_reentry_reuse_cleared_event_and_provisioning_reap_safety(
    sandbox_tmp_dir: Path,
) -> None:
    gdb = GlobalLeaseDB(sandbox_tmp_dir / "global.db")
    try:
        # 1. Concurrent caller acquires warm worker while waiter sleeps; waiter reuses on re-entry
        allow_success = threading.Event()
        waiter_events: list[dict[str, Any]] = []
        waiter_res: list[WorkerHandle] = []
        waiter_err: list[BaseException] = []

        def _probe_gate(spec: ResourceSpec) -> CapacityQuote:
            if not allow_success.is_set():
                return CapacityQuote(
                    backend="colab", available=False, gpu_shape=spec.gpu, reason="412 busy"
                )
            return CapacityQuote(
                backend="colab",
                available=True,
                gpu_shape=spec.gpu,
                estimated_burn_rate_per_hr=1.62,
                available_budget=100.0,
            )

        conn = _PoolFakeConnector(backend="colab", probe_fn=_probe_gate)
        mgr = LeaseManager(
            gdb,
            "lab-reentry",
            {"colab": conn},
            max_budget=50.0,
            reserve_budget=5.0,
            auto_start_reaper=False,
        )
        t = threading.Thread(
            target=lambda: _run_and_capture(
                lambda: waiter_res.append(
                    mgr.acquire_warm_worker(
                        "colab",
                        ResourceSpec(backend="colab"),
                        gpu_pool=["L4"],
                        wait_poll_schedule_s=(0.05,),
                        on_wait_event=waiter_events.append,
                    )
                ),
                waiter_err,
            ),
            daemon=True,
        )
        t.start()
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline and not waiter_events:
            time.sleep(0.005)
        assert waiter_events and waiter_events[0]["event"] == "waiting"

        # Another caller acquires L4 while thread t is sleeping outside prov_lock
        allow_success.set()
        h_other = mgr.acquire_warm_worker("colab", ResourceSpec(backend="colab", gpu="L4"))
        t.join(timeout=3.0)
        assert not t.is_alive()
        assert not waiter_err
        assert len(waiter_res) == 1
        assert waiter_res[0].lease_id == h_other.lease_id
        assert len([e for e in conn.events if e[0] == "provision"]) == 1
        assert waiter_events[-1]["event"] == "acquired"
        mgr.release_lab_leases()

        # 2. Fail-fast after waiting emits "cleared"
        round_num = [0]

        def _probe_then_auth(spec: ResourceSpec) -> CapacityQuote:
            round_num[0] += 1
            if round_num[0] == 1:
                return CapacityQuote(
                    backend="colab", available=False, gpu_shape=spec.gpu, reason="412 busy"
                )
            raise ConnectorAuthError("token expired")

        conn_clr = _PoolFakeConnector(backend="colab", probe_fn=_probe_then_auth)
        mgr_clr = LeaseManager(
            gdb,
            "lab-cleared",
            {"colab": conn_clr},
            max_budget=50.0,
            reserve_budget=5.0,
            auto_start_reaper=False,
        )
        clr_events: list[dict[str, Any]] = []
        with pytest.raises(ConnectorAuthError):
            mgr_clr.acquire_warm_worker(
                "colab",
                ResourceSpec(backend="colab"),
                gpu_pool=["L4"],
                wait_poll_schedule_s=(0.01,),
                on_wait_event=clr_events.append,
            )
        assert [e["event"] for e in clr_events] == ["waiting", "cleared"]
        mgr_clr.release_lab_leases()

        # 3. Old PROVISIONING lease is excluded from reap_idle_workers AND settles at 0.0 wall cost
        old_t = datetime.now(UTC) - timedelta(hours=10)
        prov_rec = LeaseRecord(
            lease_id="lease-prov-old",
            lab_id="lab-prov-safe",
            idempotency_key="idem-prov-old",
            backend="colab",
            gpu_shape="A100",
            state=LeaseState.PROVISIONING,
            hard_ttl_s=3600,
            idle_reap_s=600,
            burn_rate_per_hr=5.35,
            created_at=old_t,
            last_activity_at=old_t,
        )
        gdb.insert_lease(prov_rec)
        mgr_safe = LeaseManager(
            gdb,
            "lab-prov-safe",
            {"colab": conn},
            max_budget=50.0,
            reserve_budget=5.0,
            auto_start_reaper=False,
        )
        assert mgr_safe.reap_idle_workers(now=datetime.now(UTC)) == []
        assert mgr_safe.terminate_lease("lease-prov-old", final_state=LeaseState.FAILED) is True
        settled = gdb.get_lease("lease-prov-old")
        assert settled is not None and settled.estimated_cost == 0.0
    finally:
        gdb.close()


def test_resolve_gpu_pool_for_min_vram_rate_override_validation_and_case_normalization() -> None:
    """Reject bool/non-finite/negative rate_overrides and normalize extra_catalog shapes."""
    for bad_rate in (True, False, float("nan"), float("inf"), float("-inf"), -0.5):
        bad_overrides: dict[str, Any] = {"A100": bad_rate}
        with pytest.raises(ValueError):
            resolve_gpu_pool_for_min_vram(
                15.0,
                backend="ssh",
                allowed_gpus=["A100", "L4"],
                allow_high_burn=False,
                rate_overrides=bad_overrides,
            )

    custom = {
        "mygpu": GpuSkuInfo(
            shape="mygpu", vram_gb=48.0, default_burn_rate_per_hr=10.0, high_burn=False
        )
    }
    assert resolve_gpu_pool_for_min_vram(
        40.0,
        backend="ssh",
        allowed_gpus=[],
        allow_high_burn=False,
        rate_overrides={"MYGPU": 1.0},
        extra_catalog=custom,
    ) == ["MYGPU"]


def test_build_colab_argv_missing_binary_is_fail_fast_and_reuse_error_while_waiting_clears(
    sandbox_tmp_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. _build_colab_argv raises non-retryable CapacityUnavailableError when SIF & colab missing
    bare = ColabConnector(ColabConfig(sif_path=None, colab_cmd=None, budget_script=None))
    bare._sif_path = None
    monkeypatch.setattr("weave.connectors.colab.shutil.which", lambda _cmd: None)
    with pytest.raises(CapacityUnavailableError) as exc_info:
        bare._build_colab_argv(["usage"])
    assert exc_info.value.retryable is False
    assert is_fail_fast_connector_error(exc_info.value) is True

    # 2. If _try_reuse_existing_warm_worker raises after was_waiting=True, "cleared" is emitted
    gdb = GlobalLeaseDB(sandbox_tmp_dir / "global_clear_reuse.db")
    try:
        probe_calls = [0]

        def _probe_busy(spec: ResourceSpec) -> CapacityQuote:
            probe_calls[0] += 1
            return CapacityQuote(
                backend="colab", available=False, gpu_shape=spec.gpu, reason="412 busy"
            )

        conn = _PoolFakeConnector(backend="colab", probe_fn=_probe_busy)
        mgr = LeaseManager(
            gdb,
            "lab-reuse-clr",
            {"colab": conn},
            max_budget=50.0,
            reserve_budget=5.0,
            auto_start_reaper=False,
        )

        # After round 0 fails, insert a live matching lease whose heartbeat reports low balance
        orig_try_reuse = mgr._try_reuse_existing_warm_worker
        reuse_calls = [0]

        def _reuse_raises_on_second(
            backend: str,
            connector: Any,
            target_gpus: list[str | None],
            *,
            reuse_any_gpu: bool,
            force_fresh: bool,
            min_remaining_ttl_s: float | None,
            **kwargs: Any,
        ) -> WorkerHandle | None:
            reuse_calls[0] += 1
            if reuse_calls[0] == 1:
                return orig_try_reuse(
                    backend,
                    connector,
                    target_gpus,
                    reuse_any_gpu=reuse_any_gpu,
                    force_fresh=force_fresh,
                    min_remaining_ttl_s=min_remaining_ttl_s,
                    **kwargs,
                )
            raise BudgetExceededError("Account balance 1.0000 <= reserve_budget 5.0000")

        mgr._try_reuse_existing_warm_worker = _reuse_raises_on_second  # type: ignore[method-assign]
        events: list[dict[str, Any]] = []
        with pytest.raises(BudgetExceededError):
            mgr.acquire_warm_worker(
                "colab",
                ResourceSpec(backend="colab"),
                gpu_pool=["L4"],
                wait_poll_schedule_s=(0.01,),
                on_wait_event=events.append,
            )
        assert [ev["event"] for ev in events] == ["waiting", "cleared"]
        mgr.release_lab_leases()
    finally:
        gdb.close()


def test_lease_manager_batch_pool_probe_concurrency_412_and_fallback(
    sandbox_tmp_dir: Path,
) -> None:
    """Verify Rank 2 concurrency-412 delay floor and Rank 3 batch pool probe integration."""
    import weave.lab.leases as leases_mod

    class _BatchPoolFakeConnector(_PoolFakeConnector):
        def __init__(self, script: list[Any]) -> None:
            super().__init__(backend="colab", burn_rates={"A100": 9.59, "G4": 12.35})
            self._script = list(script)
            self.batch_calls: list[tuple[list[str | None], str]] = []

        def can_batch_pool_probe(self) -> bool:
            return True

        def provision_pool_round(
            self,
            target_gpus: list[str | None],
            *,
            lease_id: str,
            hard_ttl_s: int = 43200,
            idle_reap_s: int = 900,
            max_burn_rate_per_hr: float | None = None,
            reserve_budget: float | None = None,
        ) -> WorkerHandle | None:
            self.batch_calls.append((list(target_gpus), lease_id))
            action = self._script.pop(0)
            if action == "fallback":
                return None
            if action == "c412":
                exc = CapacityUnavailableError("HTTP 412 allocation refused (assignments=1)")
                exc.concurrency_412 = True  # type: ignore[attr-defined]
                raise exc
            if action == "reserve":
                raise CapacityUnavailableError(
                    "Colab CCU balance 49.00 <= reserve 50.00", retryable=False
                )
            won_gpu = str(action)
            h = WorkerHandle(
                lease_id=lease_id,
                backend="colab",
                worker_ref=f"weave-{lease_id}",
                gpu_shape=won_gpu,
                burn_rate_per_hr=self._burn_rates.get(won_gpu, 12.35),
            )
            self.active_handles[lease_id] = h
            return h

    gdb = GlobalLeaseDB(sandbox_tmp_dir / "global_batch.db")
    fake_now = [1000.0]
    orig_mono = leases_mod.time.monotonic
    leases_mod.time.monotonic = lambda: fake_now[0]
    try:
        # Case 1: Round 0 hits concurrency-412 -> floored to 60s even though schedule[0]=15s;
        # Round 1 acquires G4 (2nd candidate) -> DB lease atomically updated to gpu_shape="G4"!
        conn = _BatchPoolFakeConnector(["c412", "G4"])
        mgr = LeaseManager(
            gdb,
            "lab-batch",
            {"colab": conn},
            max_budget=100.0,
            reserve_budget=50.0,
            auto_start_reaper=False,
        )
        orig_wait = mgr._acquire_stop_event.wait

        def _fast_wait(timeout: float | None = None) -> bool:
            if timeout is not None:
                fake_now[0] += timeout
            return mgr._acquire_stop_event.is_set()

        mgr._acquire_stop_event.wait = _fast_wait  # type: ignore[method-assign]
        events: list[dict[str, Any]] = []
        handle = mgr.acquire_warm_worker(
            "colab",
            ResourceSpec(backend="colab"),
            gpu_pool=["A100", "G4"],
            wait_poll_schedule_s=(15.0, 30.0),
            wait_jitter_fraction=0.0,
            on_wait_event=events.append,
        )
        assert handle.gpu_shape == "G4"
        assert len(conn.batch_calls) == 2
        assert [ev["event"] for ev in events] == ["waiting", "acquired"]
        assert events[0]["next_retry_s"] == pytest.approx(60.0)
        db_rec = gdb.get_lease(handle.lease_id)
        assert db_rec is not None
        assert db_rec.state == LeaseState.ACTIVE
        assert db_rec.gpu_shape == "G4"
        mgr.release_lab_leases()
        mgr._acquire_stop_event.wait = orig_wait  # type: ignore[method-assign]

        # Case 2: Reserve exhaustion inside batch probe maps cleanly to BudgetExceededError.
        conn_res = _BatchPoolFakeConnector(["reserve"])
        mgr_res = LeaseManager(
            gdb,
            "lab-batch-res",
            {"colab": conn_res},
            max_budget=100.0,
            reserve_budget=50.0,
            auto_start_reaper=False,
        )
        with pytest.raises(BudgetExceededError, match="reserve"):
            mgr_res.acquire_warm_worker(
                "colab",
                ResourceSpec(backend="colab"),
                gpu_pool=["A100", "G4"],
                wait_poll_schedule_s=(0.01,),
            )

        # Case 3: Returning None (exit 78) falls back cleanly to per-candidate probe+provision.
        conn_fb = _BatchPoolFakeConnector(["fallback"])
        mgr_fb = LeaseManager(
            gdb,
            "lab-batch-fb",
            {"colab": conn_fb},
            max_budget=100.0,
            reserve_budget=5.0,
            auto_start_reaper=False,
        )
        fb_handle = mgr_fb.acquire_warm_worker(
            "colab",
            ResourceSpec(backend="colab"),
            gpu_pool=["A100", "G4"],
            wait_poll_schedule_s=(0.01,),
        )
        assert fb_handle.gpu_shape == "A100"
        assert any(e[0] == "provision" and e[2] == "A100" for e in conn_fb.events)
        mgr_fb.release_lab_leases()
    finally:
        leases_mod.time.monotonic = orig_mono
        gdb.close()


def test_lease_manager_batch_pool_probe_portfolio_branches_protected_endpoints_and_budget_clamping(
    sandbox_tmp_dir: Path,
) -> None:
    """Batch probe preserves branch_id, protected_endpoints, prior_unleased_cost, and H10 clamps."""

    class _PortfolioBatchConnector(_PoolFakeConnector):
        _accepts_protected_endpoints: bool = True

        def __init__(self, script: list[tuple[str, str, float]]) -> None:
            super().__init__(backend="colab", burn_rates={"A100": 9.59, "G4": 12.35})
            self._script = list(script)
            self.received_protected: list[list[str]] = []

        def can_batch_pool_probe(self) -> bool:
            return True

        def estimate_max_pool_burn_rate(self, target_gpus: list[str | None]) -> float:
            return max(self._burn_rates.get(g or "CPU", 1.13) for g in target_gpus)

        def provision_pool_round(
            self,
            target_gpus: list[str | None],
            *,
            lease_id: str,
            hard_ttl_s: int = 43200,
            idle_reap_s: int = 900,
            max_burn_rate_per_hr: float | None = None,
            reserve_budget: float | None = None,
            protected_endpoints: list[str] | None = None,
        ) -> WorkerHandle | None:
            self.received_protected.append(list(protected_endpoints or []))
            won_gpu, ep, init_bal = self._script.pop(0)
            h = WorkerHandle(
                lease_id=lease_id,
                backend="colab",
                worker_ref=f"weave-{lease_id}",
                gpu_shape=won_gpu,
                burn_rate_per_hr=self._burn_rates.get(won_gpu, 12.35),
                metadata={"endpoint": ep, "initial_balance_cu": init_bal},
            )
            self.active_handles[lease_id] = h
            return h

    gdb = GlobalLeaseDB(sandbox_tmp_dir / "global_portfolio_batch.db")
    conn = _PortfolioBatchConnector(
        [
            ("G4", "ep-branch-1", 75.0),
            ("A100", "ep-branch-2", 65.0),
        ]
    )
    mgr = LeaseManager(
        gdb,
        "lab-pf-batch",
        {"colab": conn},
        max_budget=100.0,
        reserve_budget=50.0,
        max_concurrent_leases=2,
        ephemeral_eval_headroom=1,
        auto_start_reaper=False,
    )
    try:
        # 1) Branch b1 acquires G4 without hogging the full 100 CCU lab budget.
        h1 = mgr.acquire_warm_worker(
            "colab",
            ResourceSpec(backend="colab"),
            gpu_pool=["A100", "G4"],
            branch_id="b1",
            wait_poll_schedule_s=(0.01,),
        )
        rec1 = gdb.get_lease(h1.lease_id)
        assert rec1 is not None
        assert rec1.branch_id == "b1"
        assert rec1.gpu_shape == "G4"
        assert rec1.metadata["endpoint"] == "ep-branch-1"
        # Clamped to 1h G4 burn rate (12.35) rather than reserving the entire 100.0 lab budget!
        assert rec1.max_budget == pytest.approx(12.35)
        assert conn.received_protected[0] == []

        # 2) Branch b2 gets ep-branch-1 in protected_endpoints and clamps max_budget by reserve.
        h2 = mgr.acquire_warm_worker(
            "colab",
            ResourceSpec(backend="colab"),
            gpu_pool=["A100", "G4"],
            branch_id="b2",
            max_lease_budget=40.0,
            wait_poll_schedule_s=(0.01,),
        )
        rec2 = gdb.get_lease(h2.lease_id)
        assert rec2 is not None
        assert rec2.branch_id == "b2"
        assert rec2.gpu_shape == "A100"
        assert rec2.metadata["endpoint"] == "ep-branch-2"
        # Account headroom = 65.0 - 50.0 = 15.0 < requested 40.0 -> clamped to 15.0!
        assert rec2.max_budget == pytest.approx(15.0)
        assert conn.received_protected[1] == ["ep-branch-1"]

        # 3) Ephemeral batch probe enforces prior_unleased_cost against lab_budget_cap.
        with pytest.raises(BudgetExceededError):
            mgr.acquire_ephemeral_worker(
                "colab",
                ResourceSpec(backend="colab"),
                gpu_pool=["A100", "G4"],
                branch_id="b1",
                lease_budget=10.0,
                prior_unleased_cost=70.0,  # 12.35 + 15.0 + 70.0 = 97.35 -> remaining 2.65 < 10.0
                wait_poll_schedule_s=(0.01,),
            )
    finally:
        mgr.release_lab_leases()
        gdb.close()

