"""Global cross-lab write-ahead lease manager, idle auto-reaper, and orphan reaper."""

from __future__ import annotations

import contextlib
import math
import random
import sqlite3
import threading
import time
import uuid
import weakref
from collections.abc import Callable, Iterator, Mapping, Sequence
from datetime import UTC, datetime
from typing import Any

from weave.connectors.base import (
    CapacityUnavailableError,
    ComputeConnector,
    ConnectorCancelledError,
    ConnectorPolicyError,
    WorkerHandle,
    WorkerPreemptedError,
    is_fail_fast_connector_error,
    is_transient_capacity_error,
)
from weave.lab.db import BudgetExceededError, GlobalLeaseDB
from weave.types import LeaseRecord, LeaseState, ResourceSpec, normalize_gpu_shape

_LIVE_STATES: tuple[LeaseState, ...] = (
    LeaseState.PROVISIONING,
    LeaseState.ACTIVE,
    LeaseState.IDLE,
    LeaseState.TERMINATING,
)

DEFAULT_WAIT_POLL_SCHEDULE_S: tuple[float, ...] = (
    15.0,
    30.0,
    60.0,
    120.0,
    240.0,
    360.0,
    480.0,
    600.0,
)
DEFAULT_WAIT_JITTER_FRACTION: float = 0.15
_ZERO_BURN_BACKENDS: frozenset[str] = frozenset({"local", "local_gpu", "slurm"})


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _normalize_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def _stop_event_finalizer(stop_event: threading.Event) -> None:
    stop_event.set()


def _require_branch_id(branch_id: str) -> str:
    if not isinstance(branch_id, str) or not branch_id or branch_id != branch_id.strip():
        raise ValueError("branch_id must be a non-empty string without surrounding whitespace")
    return branch_id


def _validate_optional_branch_id(branch_id: str | None) -> str | None:
    if branch_id is None:
        return None
    return _require_branch_id(branch_id)


def _compute_settled_lease_cost(
    lease: LeaseRecord,
    *,
    estimated_cost: float | None = None,
    now: datetime | None = None,
) -> float:
    if lease.state == LeaseState.PROVISIONING:
        candidate_cost = max(0.0, float(estimated_cost)) if estimated_cost is not None else 0.0
        return max(lease.estimated_cost, candidate_cost)
    ref_now = _normalize_utc(now) if now is not None else _utc_now()
    elapsed_s = max(0.0, (ref_now - _normalize_utc(lease.created_at)).total_seconds())
    if lease.hard_ttl_s > 0:
        elapsed_s = min(elapsed_s, float(lease.hard_ttl_s))
    wall_cost = (elapsed_s / 3600.0) * lease.burn_rate_per_hr
    candidate_cost = max(0.0, float(estimated_cost)) if estimated_cost is not None else 0.0
    if lease.burn_rate_per_hr > 0.0 and lease.hard_ttl_s > 0:
        max_ttl_cost = (float(lease.hard_ttl_s) / 3600.0) * lease.burn_rate_per_hr
        candidate_cost = min(candidate_cost, max_ttl_cost)
    return max(lease.estimated_cost, candidate_cost, wall_cost)


def _extract_active_handle_metadata(handle: WorkerHandle) -> dict[str, Any]:
    """Extract persistent handle identity fields (`work_dir`, `session_name`, `endpoint`)."""
    meta: dict[str, Any] = {}
    if isinstance(handle.work_dir, str) and handle.work_dir.strip():
        meta["work_dir"] = handle.work_dir.strip()
    raw_session = handle.metadata.get("session_name")
    if isinstance(raw_session, str) and raw_session.strip():
        meta["session_name"] = raw_session.strip()
    raw_ep = handle.metadata.get("endpoint")
    if isinstance(raw_ep, str) and raw_ep.strip():
        meta["endpoint"] = raw_ep.strip()
    return meta


def _build_handle_from_lease(lease: LeaseRecord) -> WorkerHandle:
    """Reconstruct a `WorkerHandle` from a persisted `LeaseRecord` (restoring `work_dir`)."""
    raw_work_dir = lease.metadata.get("work_dir")
    if isinstance(raw_work_dir, str) and raw_work_dir.strip():
        work_dir = raw_work_dir.strip()
    elif lease.backend == "colab":
        work_dir = "/content/weave"
    else:
        work_dir = "/workspace"
    meta = dict(lease.metadata)
    if (
        lease.backend == "colab"
        and "session_name" not in meta
        and lease.worker_ref
        and not lease.worker_ref.startswith("colab:")
    ):
        meta["session_name"] = lease.worker_ref
    return WorkerHandle(
        lease_id=lease.lease_id,
        backend=lease.backend,
        worker_ref=lease.worker_ref or f"{lease.backend}:{lease.lease_id}",
        gpu_shape=lease.gpu_shape,
        work_dir=work_dir,
        dataset_sha256=lease.dataset_sha256,
        burn_rate_per_hr=lease.burn_rate_per_hr,
        created_at=lease.created_at,
        metadata=meta,
    )


class LeaseManager:
    """Coordinates warm compute leases, GPU escalation, idle auto-reap, and budget ceilings."""

    def __init__(
        self,
        global_db: GlobalLeaseDB,
        lab_id: str,
        connectors: Mapping[str, ComputeConnector],
        *,
        max_budget: float,
        reserve_budget: float,
        idle_reap_s: int = 900,
        hard_ttl_s: int = 43200,
        max_concurrent_leases: int | None = None,
        ephemeral_eval_headroom: int = 0,
        reaper_interval_s: float | None = None,
        auto_start_reaper: bool = True,
    ) -> None:
        if max_budget < 0.0:
            raise ValueError(f"max_budget must be >= 0, got {max_budget}")
        if reserve_budget < 0.0:
            raise ValueError(f"reserve_budget must be >= 0, got {reserve_budget}")
        if idle_reap_s < 1:
            raise ValueError(f"idle_reap_s must be >= 1, got {idle_reap_s}")
        if hard_ttl_s < 1:
            raise ValueError(f"hard_ttl_s must be >= 1, got {hard_ttl_s}")
        if ephemeral_eval_headroom < 0:
            raise ValueError(
                f"ephemeral_eval_headroom must be >= 0, got {ephemeral_eval_headroom}"
            )

        self._global_db = global_db
        self.lab_id = lab_id
        self._connectors = dict(connectors)
        self.max_budget = float(max_budget)
        self.reserve_budget = float(reserve_budget)
        self.idle_reap_s = int(idle_reap_s)
        self.hard_ttl_s = int(hard_ttl_s)
        self.max_concurrent_leases = max_concurrent_leases
        self.ephemeral_eval_headroom = int(ephemeral_eval_headroom)
        self._ephemeral_headroom_delta: int = 0
        self._reaper_interval_s = (
            float(reaper_interval_s)
            if reaper_interval_s is not None
            else min(5.0, max(0.05, float(idle_reap_s) / 2.0))
        )
        if self._reaper_interval_s <= 0.0:
            raise ValueError(f"reaper_interval_s must be > 0, got {self._reaper_interval_s}")

        self._lock = threading.RLock()
        self._reap_lock = threading.RLock()
        self._provision_locks: dict[tuple[str, str | None], threading.Lock] = {}
        self._lease_teardown_locks: dict[str, threading.Lock] = {}
        self._handles: dict[str, WorkerHandle] = {}
        self._active_jobs: dict[str, set[str]] = {}
        self._stop_event = threading.Event()
        self._acquire_stop_event = threading.Event()
        self._active_wait_stops: set[threading.Event] = set()
        self._thread_lock = threading.Lock()
        self._reaper_thread: threading.Thread | None = None
        self._finalizer = weakref.finalize(self, _stop_event_finalizer, self._stop_event)

        provision_lock_path = self._global_db.db_path.parent / "colab_provision.lock"
        for conn in self._connectors.values():
            cfg_lock_fn = getattr(conn, "configure_provision_lock", None)
            if callable(cfg_lock_fn):
                with contextlib.suppress(Exception):
                    cfg_lock_fn(provision_lock_path)

        if auto_start_reaper:
            self.start_reaper()

    def request_stop(self) -> None:
        """Signal any active capacity-wait acquisition loops to abort cleanly."""
        self._acquire_stop_event.set()
        with self._lock:
            wait_stops = list(self._active_wait_stops)
        for ev in wait_stops:
            ev.set()

    def start_reaper(self) -> None:
        """Start the lightweight background idle-reap thread if not already running."""
        with self._thread_lock:
            if self._reaper_thread is not None and self._reaper_thread.is_alive():
                return
            self._stop_event.clear()
            self._reaper_thread = threading.Thread(
                target=self._reaper_loop,
                name=f"weave-lease-reaper-{self.lab_id}",
                daemon=True,
            )
            self._reaper_thread.start()

    def stop_reaper(self, timeout_s: float = 5.0) -> None:
        """Stop the background idle-reap thread and wait up to `timeout_s`."""
        self._stop_event.set()
        with self._thread_lock:
            thread = self._reaper_thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=timeout_s)

    def _reaper_loop(self) -> None:
        while not self._stop_event.is_set():
            if self._stop_event.wait(timeout=self._reaper_interval_s):
                break
            try:
                self.reap_idle_workers()
            except sqlite3.ProgrammingError:
                # Database was closed externally during teardown; exit cleanly.
                break
            except Exception:
                continue

    def _provision_lock_for(
        self,
        backend: str,
        branch_id: str | None = None,
    ) -> threading.Lock:
        norm_branch = _validate_optional_branch_id(branch_id)
        key = (backend, norm_branch)
        with self._lock:
            lock = self._provision_locks.get(key)
            if lock is None:
                lock = threading.Lock()
                self._provision_locks[key] = lock
            return lock

    def _teardown_lock_for(self, lease_id: str) -> threading.Lock:
        with self._lock:
            lock = self._lease_teardown_locks.get(lease_id)
            if lock is None:
                lock = threading.Lock()
                self._lease_teardown_locks[lease_id] = lock
            return lock

    @property
    def effective_ephemeral_eval_headroom(self) -> int:
        """Return total thread-safe ephemeral eval headroom (base + active additive scopes)."""
        with self._lock:
            return max(0, int(self.ephemeral_eval_headroom) + int(self._ephemeral_headroom_delta))

    @contextlib.contextmanager
    def ephemeral_headroom(self, extra: int) -> Iterator[None]:
        """Thread-safely grant additive ephemeral eval lease headroom for parallel replay."""
        if isinstance(extra, bool) or not isinstance(extra, int) or extra < 0:
            raise ValueError(f"extra headroom must be a non-negative int, got {extra!r}")
        if extra == 0:
            yield
            return
        with self._lock:
            self._ephemeral_headroom_delta += extra
        try:
            yield
        finally:
            with self._lock:
                self._ephemeral_headroom_delta = max(0, self._ephemeral_headroom_delta - extra)

    @property
    def global_db(self) -> GlobalLeaseDB:
        """Return the shared cross-lab `GlobalLeaseDB` backing this lease manager."""
        return self._global_db

    def set_max_budget(self, max_budget: float) -> None:
        """Thread-safely update `self.max_budget` live without restarting `LeaseManager`."""
        if (
            isinstance(max_budget, bool)
            or not isinstance(max_budget, (int, float))
            or not math.isfinite(float(max_budget))
            or float(max_budget) < 0.0
        ):
            raise ValueError(f"max_budget must be finite and >= 0, got {max_budget!r}")
        with self._lock:
            self.max_budget = float(max_budget)

    def get_connector(self, backend: str) -> ComputeConnector:
        """Return the registered `ComputeConnector` for `backend`, raising `KeyError` if absent."""
        return self._require_connector(backend)

    def get_active_warm_worker(
        self,
        backend: str,
        *,
        branch_id: str | None = None,
    ) -> WorkerHandle | None:
        """Return any live warm worker handle for `(backend, branch_id)` without altering GPU."""
        norm_branch = _validate_optional_branch_id(branch_id)
        connector = self._require_connector(backend)
        live_leases = self._global_db.list_leases(
            lab_id=self.lab_id,
            states=(LeaseState.ACTIVE, LeaseState.IDLE),
            backend=backend,
            branch_id=norm_branch,
        )
        for lease in live_leases:
            with self._lock:
                handle = self._handles.get(lease.lease_id)
            if handle is None:
                continue
            hb = connector.heartbeat(handle)
            if hb.alive and not hb.preempted:
                return handle
        return None

    def _require_connector(self, backend: str) -> ComputeConnector:
        connector = self._connectors.get(backend)
        if connector is None:
            known = ", ".join(sorted(self._connectors)) or "<none>"
            raise KeyError(f"Unknown compute connector {backend!r} (registered: {known})")
        return connector

    def _handle_for_lease(self, lease: LeaseRecord) -> WorkerHandle:
        with self._lock:
            cached = self._handles.get(lease.lease_id)
        if cached is not None:
            return cached
        return _build_handle_from_lease(lease)

    def _collect_protected_endpoints(
        self,
        backend: str,
        *,
        exclude_lease_id: str | None = None,
    ) -> list[str]:
        live_backend_leases = self._global_db.list_leases(
            lab_id=None,
            states=_LIVE_STATES,
            backend=backend,
        )
        return sorted(
            {
                str(rec.metadata["endpoint"]).strip()
                for rec in live_backend_leases
                if rec.lease_id != exclude_lease_id
                and isinstance(rec.metadata.get("endpoint"), str)
                and str(rec.metadata["endpoint"]).strip()
            }
        )

    def _effective_lab_cap_for_lease(
        self,
        lease: LeaseRecord,
        *,
        conn: sqlite3.Connection | None = None,
    ) -> float:
        with self._lock:
            spendable = self.max_budget
        if conn is not None:
            sql, params = self._global_db._committed_budget_sql(lab_id=self.lab_id)
            row = conn.execute(sql, params).fetchone()
            committed_total = float(row[0]) if row is not None else 0.0
        else:
            committed_total = self._global_db.cross_lab_committed_budget(lab_id=self.lab_id)
        other_committed = max(
            0.0,
            committed_total - max(float(lease.max_budget), float(lease.estimated_cost)),
        )
        cap = max(0.0, spendable - other_committed)
        raw_acct_cap = lease.metadata.get("account_budget_cap")
        if (
            isinstance(raw_acct_cap, (int, float))
            and not isinstance(raw_acct_cap, bool)
            and math.isfinite(float(raw_acct_cap))
            and float(raw_acct_cap) >= 0.0
        ):
            cap = min(cap, float(raw_acct_cap))
        return cap

    def _adjust_live_lease_budget_atomic(
        self,
        lease_id: str,
        *,
        target_max_budget: float,
        lab_budget_cap: float | None = None,
        metadata_updates: Mapping[str, Any] | None = None,
        remove_metadata_keys: Sequence[str] = (),
    ) -> LeaseRecord | None:
        """Atomically tighten or expand `max_budget` (within `lab_budget_cap`) on a live lease."""
        if (
            isinstance(target_max_budget, bool)
            or not isinstance(target_max_budget, (int, float))
            or not math.isfinite(float(target_max_budget))
            or float(target_max_budget) < 0.0
        ):
            raise ValueError(
                f"target_max_budget must be finite and >= 0, got {target_max_budget!r}"
            )
        desired = float(target_max_budget)
        with self._global_db._write_tx() as conn:
            row = conn.execute(
                "SELECT record_json FROM leases WHERE lease_id = ?",
                (lease_id,),
            ).fetchone()
            if row is None:
                return None
            current = LeaseRecord.model_validate_json(str(row["record_json"]))
            if current.state not in _LIVE_STATES:
                return None
            if desired > float(current.max_budget) + 1e-12:
                if lab_budget_cap is not None:
                    sql, params = self._global_db._committed_budget_sql(lab_id=self.lab_id)
                    crow = conn.execute(sql, params).fetchone()
                    lab_committed = float(crow[0]) if crow is not None else 0.0
                    other_committed = max(
                        0.0,
                        lab_committed
                        - max(float(current.max_budget), float(current.estimated_cost)),
                    )
                    max_expandable = max(
                        float(current.max_budget),
                        float(current.estimated_cost),
                        max(0.0, float(lab_budget_cap) - other_committed),
                    )
                    new_budget = min(desired, max_expandable)
                else:
                    new_budget = desired
            else:
                new_budget = max(float(current.estimated_cost), desired)

            new_meta = dict(current.metadata)
            meta_changed = False
            for rk in remove_metadata_keys:
                if rk in new_meta:
                    new_meta.pop(rk, None)
                    meta_changed = True
            if metadata_updates:
                for mk, mv in metadata_updates.items():
                    if new_meta.get(mk) != mv:
                        new_meta[mk] = mv
                        meta_changed = True
            budget_changed = abs(new_budget - float(current.max_budget)) > 1e-12
            if not budget_changed and not meta_changed:
                return current
            updated = current.model_copy(
                update={"max_budget": new_budget, "metadata": new_meta}
            )
            self._global_db._persist_updated_lease(conn, updated)
            return updated

    def _evaluate_reap_decision(
        self,
        lease: LeaseRecord,
        *,
        ref_now: datetime,
        explicit_now: bool,
        conn: sqlite3.Connection | None = None,
    ) -> tuple[bool, dict[str, Any] | None, float | None, bool]:
        """Evaluate `(should_reap, meta_update, cost_override, skip_if_running_jobs)`."""
        if lease.state not in _LIVE_STATES or lease.state == LeaseState.PROVISIONING:
            return False, None, None, True
        check_now = ref_now if explicit_now else _utc_now()
        age_s = (check_now - _normalize_utc(lease.created_at)).total_seconds()
        idle_s = (check_now - _normalize_utc(lease.last_activity_at)).total_seconds()
        has_jobs = self._has_running_jobs(lease.lease_id)

        if age_s >= lease.hard_ttl_s:
            return True, None, None, False

        if lease.max_budget > 0.0 and (lease.branch_id is not None or not has_jobs):
            settled = _compute_settled_lease_cost(lease, now=check_now)
            reason = (
                "branch_budget_exceeded"
                if lease.branch_id is not None
                else "lease_budget_exceeded"
            )
            if lease.metadata.get("soft_budget_reservation") is True:
                effective_cap = self._effective_lab_cap_for_lease(lease, conn=conn)
                if settled >= effective_cap - 1e-12:
                    return True, {"reaped_reason": reason}, settled, False
            elif (
                lease.state == LeaseState.IDLE
                and not has_jobs
                and lease.metadata.get("budget_carved_while_idle") is True
            ):
                effective_cap = self._effective_lab_cap_for_lease(lease, conn=conn)
                raw_pre = lease.metadata.get("pre_carve_max_budget")
                if (
                    isinstance(raw_pre, (int, float))
                    and not isinstance(raw_pre, bool)
                    and math.isfinite(float(raw_pre))
                    and float(raw_pre) > 0.0
                ):
                    effective_cap = min(effective_cap, float(raw_pre))
                if settled >= effective_cap - 1e-12:
                    return True, {"reaped_reason": reason}, settled, False
            elif settled >= lease.max_budget - 1e-12:
                return True, {"reaped_reason": reason}, settled, False

        if (
            lease.state in {LeaseState.IDLE, LeaseState.ACTIVE}
            and not has_jobs
            and idle_s >= lease.idle_reap_s
        ):
            return True, None, None, True

        return False, None, None, True

    def _has_running_jobs(self, lease_id: str) -> bool:
        with self._lock:
            return bool(self._active_jobs.get(lease_id))

    def _terminate_lease_record(
        self,
        lease: LeaseRecord,
        connector: ComputeConnector | None,
        *,
        final_state: LeaseState = LeaseState.TERMINATED,
        estimated_cost: float | None = None,
        metadata_update: dict[str, Any] | None = None,
        skip_if_running_jobs: bool = False,
        allow_db_only: bool = False,
        coordinate_prov_lock: bool = False,
        reap_predicate: (
            Callable[
                [LeaseRecord, sqlite3.Connection],
                tuple[bool, dict[str, Any] | None, float | None, bool],
            ]
            | None
        ) = None,
    ) -> bool:
        """Terminate `lease` outside `self._lock` while serializing per-lease teardown."""
        if connector is None and not allow_db_only:
            return False

        prov_lock = (
            self._provision_lock_for(lease.backend, lease.branch_id)
            if coordinate_prov_lock
            else None
        )
        lease_lock = self._teardown_lock_for(lease.lease_id)

        if prov_lock is not None:
            prov_lock.acquire()
        try:
            lease_lock.acquire()
        except BaseException:
            if prov_lock is not None:
                prov_lock.release()
            raise

        prov_released = False
        try:
            eff_meta = dict(metadata_update) if metadata_update else None
            eff_cost = estimated_cost
            current: LeaseRecord | None = None
            cached_handle: WorkerHandle | None = None

            with self._global_db._write_tx() as conn:
                row = conn.execute(
                    "SELECT record_json FROM leases WHERE lease_id = ?",
                    (lease.lease_id,),
                ).fetchone()
                if row is None:
                    current = None
                else:
                    current = LeaseRecord.model_validate_json(str(row["record_json"]))
                if current is None or current.state not in _LIVE_STATES:
                    with self._lock:
                        if self._lease_teardown_locks.get(lease.lease_id) is lease_lock:
                            self._lease_teardown_locks.pop(lease.lease_id, None)
                    return False

                if skip_if_running_jobs and self._has_running_jobs(lease.lease_id):
                    return False

                if reap_predicate is not None:
                    should_reap, pred_meta, pred_cost, pred_skip = reap_predicate(
                        current, conn
                    )
                    if not should_reap or (
                        pred_skip and self._has_running_jobs(lease.lease_id)
                    ):
                        return False
                    eff_meta = pred_meta
                    eff_cost = pred_cost

                with self._lock:
                    cached_handle = self._handles.pop(lease.lease_id, None)
                    self._active_jobs.pop(lease.lease_id, None)

                if current.state != LeaseState.TERMINATING:
                    terminating_rec = current.model_copy(
                        update={"state": LeaseState.TERMINATING}
                    )
                    self._global_db._persist_updated_lease(conn, terminating_rec)

            if prov_lock is not None:
                prov_lock.release()
                prov_released = True

            handle = cached_handle or _build_handle_from_lease(current)

            term_err: Exception | None = None
            if connector is not None:
                try:
                    connector.terminate(handle)
                except Exception as exc:
                    term_err = exc

            with self._lock:
                self._handles.pop(lease.lease_id, None)
                self._active_jobs.pop(lease.lease_id, None)

            latest = self._global_db.get_lease(lease.lease_id) or current
            if current.state == LeaseState.PROVISIONING:
                accrued = _compute_settled_lease_cost(current, estimated_cost=eff_cost)
            else:
                accrued = _compute_settled_lease_cost(latest, estimated_cost=eff_cost)
            merged_meta = dict(eff_meta) if eff_meta else {}
            if term_err is not None:
                merged_meta["terminate_error"] = str(term_err)
            self._global_db.transition_lease(
                lease.lease_id,
                final_state,
                estimated_cost=accrued,
                metadata_update=merged_meta or None,
            )
            with self._lock:
                if self._lease_teardown_locks.get(lease.lease_id) is lease_lock:
                    self._lease_teardown_locks.pop(lease.lease_id, None)
            return True
        finally:
            if prov_lock is not None and not prov_released:
                prov_lock.release()
            lease_lock.release()

    @staticmethod
    def _resolve_target_gpus(
        spec: ResourceSpec, gpu_pool: Sequence[str | None] | None
    ) -> list[str | None]:
        if gpu_pool is not None:
            if len(gpu_pool) == 0:
                raise ValueError("gpu_pool must not be empty")
            deduped: list[str | None] = []
            seen: set[str | None] = set()
            for item in gpu_pool:
                norm = normalize_gpu_shape(item)
                if norm not in seen:
                    seen.add(norm)
                    deduped.append(norm)
            return deduped
        return [normalize_gpu_shape(spec.gpu)]

    @staticmethod
    def _validate_timeout_and_schedule(
        acquire_timeout_s: float | None,
        wait_poll_schedule_s: Sequence[float],
    ) -> tuple[float | None, tuple[float, ...]]:
        eff_timeout: float | None = None
        if acquire_timeout_s is not None:
            if (
                isinstance(acquire_timeout_s, bool)
                or not isinstance(acquire_timeout_s, (int, float))
                or not math.isfinite(float(acquire_timeout_s))
                or float(acquire_timeout_s) < 0.0
            ):
                raise ValueError(
                    f"acquire_timeout_s must be finite and >= 0, got {acquire_timeout_s!r}"
                )
            eff_timeout = float(acquire_timeout_s)
        if not wait_poll_schedule_s:
            raise ValueError("wait_poll_schedule_s must not be empty")
        schedule: list[float] = []
        for entry in wait_poll_schedule_s:
            if (
                isinstance(entry, bool)
                or not isinstance(entry, (int, float))
                or not math.isfinite(float(entry))
                or float(entry) < 0.0
            ):
                raise ValueError(
                    f"wait_poll_schedule_s entries must be finite and >= 0, got {entry!r}"
                )
            schedule.append(float(entry))
        return eff_timeout, tuple(schedule)

    def _is_acquire_cancelled(
        self,
        connector: ComputeConnector,
        stop_event: threading.Event | None,
        call_stop_event: threading.Event | None = None,
    ) -> bool:
        if self._acquire_stop_event.is_set():
            return True
        if call_stop_event is not None and call_stop_event.is_set():
            return True
        if stop_event is not None and stop_event.is_set():
            return True
        return bool(getattr(connector, "is_stop_requested", False))

    def _wait_interruptibly(
        self,
        sleep_s: float,
        connector: ComputeConnector,
        stop_event: threading.Event | None,
        call_stop_event: threading.Event | None = None,
    ) -> bool:
        if self._is_acquire_cancelled(connector, stop_event, call_stop_event):
            return True
        if sleep_s <= 0.0:
            return False
        deadline = time.monotonic() + sleep_s
        wait_ev = stop_event if stop_event is not None else self._acquire_stop_event
        while True:
            if self._is_acquire_cancelled(connector, stop_event, call_stop_event):
                return True
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                return self._is_acquire_cancelled(connector, stop_event, call_stop_event)
            wait_ev.wait(timeout=min(0.05, remaining))

    @staticmethod
    def _emit_wait_event(
        on_wait_event: Callable[[dict[str, Any]], None] | None,
        payload: dict[str, Any],
    ) -> None:
        if on_wait_event is not None:
            on_wait_event(payload)

    def _try_reuse_existing_warm_worker(
        self,
        backend: str,
        connector: ComputeConnector,
        target_gpus: list[str | None],
        *,
        reuse_any_gpu: bool,
        force_fresh: bool,
        min_remaining_ttl_s: float | None,
        max_lease_budget: float | None = None,
        branch_id: str | None = None,
        prior_unleased_cost: float = 0.0,
        prior_unleased_cost_fn: Callable[[], float] | None = None,
    ) -> WorkerHandle | None:
        norm_branch = _validate_optional_branch_id(branch_id)
        live_for_backend = self._global_db.list_leases(
            lab_id=self.lab_id,
            states=_LIVE_STATES,
            backend=backend,
            branch_id=norm_branch,
        )
        now_check = _utc_now()

        # Pass 1: fail-fast refusal if active jobs block fresh rotation or pool replacement.
        for existing in live_for_backend:
            if existing.metadata.get("ephemeral_eval_vm"):
                continue
            if existing.state not in {LeaseState.ACTIVE, LeaseState.IDLE}:
                continue
            age_s = max(0.0, (now_check - _normalize_utc(existing.created_at)).total_seconds())
            if age_s >= existing.hard_ttl_s:
                continue
            if force_fresh and self._has_running_jobs(existing.lease_id):
                raise RuntimeError(
                    f"Cannot rotate lease {existing.lease_id} with --fresh-lease while "
                    "job(s) are still running; cancel or wait for completion first."
                )
            norm_existing = normalize_gpu_shape(existing.gpu_shape)
            in_pool = reuse_any_gpu or (norm_existing in target_gpus)
            if not in_pool and self._has_running_jobs(existing.lease_id):
                raise RuntimeError(
                    f"Cannot replace mismatched lease {existing.lease_id} ({existing.gpu_shape}) "
                    "while job(s) are still running; cancel or wait for completion first."
                )

        # Pass 2: clean up non-reusable, mismatched, expired, or stale leases.
        candidates: list[LeaseRecord] = []
        for existing in live_for_backend:
            if existing.metadata.get("ephemeral_eval_vm"):
                continue
            age_s = max(0.0, (now_check - _normalize_utc(existing.created_at)).total_seconds())
            remaining_ttl_s = max(0.0, float(existing.hard_ttl_s) - age_s)
            norm_existing = normalize_gpu_shape(existing.gpu_shape)
            in_pool = reuse_any_gpu or (norm_existing in target_gpus)

            if force_fresh and existing.state in {LeaseState.ACTIVE, LeaseState.IDLE}:
                self._terminate_lease_record(
                    existing,
                    connector,
                    metadata_update={"rotated_reason": "fresh_lease_requested"},
                )
                continue
            low_ttl_rotate = (
                min_remaining_ttl_s is not None
                and backend != "local"
                and existing.state in {LeaseState.ACTIVE, LeaseState.IDLE}
                and not self._has_running_jobs(existing.lease_id)
                and remaining_ttl_s < float(min_remaining_ttl_s)
            )
            if low_ttl_rotate:
                self._terminate_lease_record(
                    existing,
                    connector,
                    metadata_update={
                        "rotated_reason": "low_remaining_ttl",
                        "remaining_ttl_s_at_rotate": round(remaining_ttl_s, 1),
                    },
                )
                continue
            if (
                existing.state in {LeaseState.TERMINATING, LeaseState.PROVISIONING}
                or age_s >= existing.hard_ttl_s
            ):
                self._terminate_lease_record(existing, connector)
                continue
            if not in_pool and existing.state in {LeaseState.ACTIVE, LeaseState.IDLE}:
                self._terminate_lease_record(
                    existing,
                    connector,
                    metadata_update={"rotated_reason": "gpu_pool_mismatch"},
                )
                continue
            if existing.state in {LeaseState.ACTIVE, LeaseState.IDLE}:
                candidates.append(existing)

        if not candidates:
            return None

        with self._lock:
            known_handle_ids = set(self._handles)

        def _candidate_sort_key(rec: LeaseRecord) -> tuple[int, int, float]:
            in_handles_rank = 0 if rec.lease_id in known_handle_ids else 1
            norm_gpu = normalize_gpu_shape(rec.gpu_shape)
            if not reuse_any_gpu and norm_gpu in target_gpus:
                pool_rank = target_gpus.index(norm_gpu)
            else:
                pool_rank = 0
            created_rank = -_normalize_utc(rec.created_at).timestamp()
            return (in_handles_rank, pool_rank, created_rank)

        candidates.sort(key=_candidate_sort_key)

        for candidate in candidates:
            handle = self._handle_for_lease(candidate)
            try:
                hb = connector.heartbeat(handle)
            except ConnectorCancelledError:
                raise
            except WorkerPreemptedError:
                self._terminate_lease_record(
                    candidate,
                    connector,
                    final_state=LeaseState.PREEMPTED,
                )
                continue
            except Exception:
                self._terminate_lease_record(candidate, connector)
                continue

            if hb.preempted:
                self._terminate_lease_record(
                    candidate,
                    connector,
                    final_state=LeaseState.PREEMPTED,
                )
                continue
            if not hb.alive:
                self._terminate_lease_record(candidate, connector)
                continue

            if (
                hb.remaining_budget is not None
                and hb.remaining_budget <= self.reserve_budget + 1e-12
            ):
                self._terminate_lease_record(candidate, connector)
                raise BudgetExceededError(
                    f"Account balance {hb.remaining_budget:.4f} <= "
                    f"reserve_budget {self.reserve_budget:.4f}"
                )

            if (
                backend not in _ZERO_BURN_BACKENDS
                and max_lease_budget is not None
                and float(max_lease_budget) <= 1e-12
            ):
                raise BudgetExceededError(
                    f"Requested max_lease_budget ({float(max_lease_budget):.4f}) "
                    f"is exhausted; refusing to reuse warm lease {candidate.lease_id}"
                )

            settled_now = _compute_settled_lease_cost(candidate)
            if backend != "local" and max_lease_budget is not None:
                desired_cap = settled_now + float(max_lease_budget)
            elif backend != "local" and (
                candidate.metadata.get("budget_carved_while_idle")
                or candidate.metadata.get("soft_budget_reservation")
            ):
                chunk = max(float(candidate.burn_rate_per_hr), 0.0)
                desired_cap = max(float(candidate.max_budget), settled_now + chunk)
            else:
                desired_cap = float(candidate.max_budget)

            meta_updates: dict[str, Any] = {}
            remove_keys: list[str] = ["budget_carved_while_idle", "pre_carve_max_budget"]
            if max_lease_budget is not None:
                remove_keys.append("soft_budget_reservation")
            if hb.remaining_budget is not None:
                account_headroom = max(0.0, float(hb.remaining_budget) - self.reserve_budget)
                desired_cap = min(desired_cap, settled_now + account_headroom)
                meta_updates["account_budget_cap"] = settled_now + account_headroom
            desired_cap = max(float(candidate.estimated_cost), desired_cap)

            eff_prior_unleased = max(
                0.0,
                float(
                    prior_unleased_cost_fn()
                    if prior_unleased_cost_fn is not None
                    else prior_unleased_cost
                ),
            )
            with self._lock:
                spendable = self.max_budget
            lab_cap = max(0.0, spendable - eff_prior_unleased)

            needs_budget_update = (
                abs(desired_cap - float(candidate.max_budget)) > 1e-12
                or bool(candidate.metadata.get("budget_carved_while_idle"))
                or (
                    max_lease_budget is not None
                    and bool(candidate.metadata.get("soft_budget_reservation"))
                )
                or bool(meta_updates)
            )
            if needs_budget_update:
                self._adjust_live_lease_budget_atomic(
                    candidate.lease_id,
                    target_max_budget=desired_cap,
                    lab_budget_cap=lab_cap,
                    metadata_updates=meta_updates or None,
                    remove_metadata_keys=remove_keys,
                )

            with self._lock:
                self._handles[candidate.lease_id] = handle
            self._global_db.transition_lease(candidate.lease_id, LeaseState.ACTIVE)
            return handle

        return None

    def _poll_and_provision_pool(
        self,
        backend: str,
        req_spec: ResourceSpec,
        target_gpus: list[str | None],
        *,
        ephemeral: bool,
        lease_id_prefix: str | None = None,
        hard_ttl_s: int | None = None,
        idle_reap_s: int | None = None,
        lease_metadata: dict[str, Any] | None = None,
        allow_over_budget: bool = False,
        prior_unleased_cost: float = 0.0,
        prior_unleased_cost_fn: Callable[[], float] | None = None,
        acquire_timeout_s: float | None = None,
        wait_poll_schedule_s: Sequence[float] | None = None,
        wait_jitter_fraction: float | None = None,
        stop_event: threading.Event | None = None,
        on_wait_event: Callable[[dict[str, Any]], None] | None = None,
        max_burn_rate_per_hr: float | None = None,
        max_lease_budget: float | None = None,
        dataset_sha256: str | None = None,
        reuse_any_gpu: bool = False,
        force_fresh: bool = False,
        min_remaining_ttl_s: float | None = None,
        branch_id: str | None = None,
    ) -> WorkerHandle:
        norm_branch = _validate_optional_branch_id(branch_id)
        connector = self._require_connector(backend)
        using_default_schedule = wait_poll_schedule_s is None
        raw_schedule = (
            DEFAULT_WAIT_POLL_SCHEDULE_S
            if using_default_schedule
            else wait_poll_schedule_s
        )
        assert raw_schedule is not None
        eff_timeout, schedule = self._validate_timeout_and_schedule(
            acquire_timeout_s, raw_schedule
        )
        if wait_jitter_fraction is None:
            eff_jitter = DEFAULT_WAIT_JITTER_FRACTION if using_default_schedule else 0.0
        else:
            if (
                isinstance(wait_jitter_fraction, bool)
                or not math.isfinite(float(wait_jitter_fraction))
                or not (0.0 <= float(wait_jitter_fraction) < 1.0)
            ):
                raise ValueError(
                    f"wait_jitter_fraction must be in [0, 1), got {wait_jitter_fraction!r}"
                )
            eff_jitter = float(wait_jitter_fraction)
        eff_hard_ttl_s = int(hard_ttl_s) if hard_ttl_s is not None else self.hard_ttl_s
        eff_idle_reap_s = int(idle_reap_s) if idle_reap_s is not None else self.idle_reap_s
        pool_labels = [g or "CPU" for g in target_gpus]
        prov_lock = self._provision_lock_for(backend, norm_branch)

        wait_started_mono = time.monotonic()
        wait_started_utc = _utc_now()
        deadline = (wait_started_mono + eff_timeout) if eff_timeout is not None else None
        was_waiting = False
        round_idx = 0
        attempt_counter = 0
        last_transient_exc: BaseException | None = None
        call_stop_event = threading.Event()
        with self._lock:
            self._active_wait_stops.add(call_stop_event)

        try:
            return self._run_poll_and_provision_loop(
                connector=connector,
                backend=backend,
                req_spec=req_spec,
                target_gpus=target_gpus,
                pool_labels=pool_labels,
                prov_lock=prov_lock,
                ephemeral=ephemeral,
                branch_id=norm_branch,
                lease_id_prefix=lease_id_prefix,
                eff_hard_ttl_s=eff_hard_ttl_s,
                eff_idle_reap_s=eff_idle_reap_s,
                lease_metadata=lease_metadata,
                allow_over_budget=allow_over_budget,
                prior_unleased_cost=prior_unleased_cost,
                prior_unleased_cost_fn=prior_unleased_cost_fn,
                eff_timeout=eff_timeout,
                schedule=schedule,
                jitter_fraction=eff_jitter,
                stop_event=stop_event,
                call_stop_event=call_stop_event,
                on_wait_event=on_wait_event,
                max_burn_rate_per_hr=max_burn_rate_per_hr,
                max_lease_budget=max_lease_budget,
                dataset_sha256=dataset_sha256,
                reuse_any_gpu=reuse_any_gpu,
                force_fresh=force_fresh,
                min_remaining_ttl_s=min_remaining_ttl_s,
                wait_started_mono=wait_started_mono,
                wait_started_utc=wait_started_utc,
                deadline=deadline,
                was_waiting=was_waiting,
                round_idx=round_idx,
                attempt_counter=attempt_counter,
                last_transient_exc=last_transient_exc,
            )
        finally:
            with self._lock:
                self._active_wait_stops.discard(call_stop_event)

    def _run_poll_and_provision_loop(
        self,
        *,
        connector: ComputeConnector,
        backend: str,
        req_spec: ResourceSpec,
        target_gpus: list[str | None],
        pool_labels: list[str],
        prov_lock: threading.Lock,
        ephemeral: bool,
        branch_id: str | None,
        lease_id_prefix: str | None,
        eff_hard_ttl_s: int,
        eff_idle_reap_s: int,
        lease_metadata: dict[str, Any] | None,
        allow_over_budget: bool,
        prior_unleased_cost: float,
        prior_unleased_cost_fn: Callable[[], float] | None,
        eff_timeout: float | None,
        schedule: tuple[float, ...],
        jitter_fraction: float,
        stop_event: threading.Event | None,
        call_stop_event: threading.Event,
        on_wait_event: Callable[[dict[str, Any]], None] | None,
        max_burn_rate_per_hr: float | None,
        max_lease_budget: float | None,
        dataset_sha256: str | None,
        reuse_any_gpu: bool,
        force_fresh: bool,
        min_remaining_ttl_s: float | None,
        wait_started_mono: float,
        wait_started_utc: datetime,
        deadline: float | None,
        was_waiting: bool,
        round_idx: int,
        attempt_counter: int,
        last_transient_exc: BaseException | None,
    ) -> WorkerHandle:
        while True:
            if self._is_acquire_cancelled(connector, stop_event, call_stop_event):
                if was_waiting:
                    self._emit_wait_event(
                        on_wait_event,
                        {
                            "event": "cancelled",
                            "backend": backend,
                            "pool": pool_labels,
                            "round": round_idx,
                            "started_at": wait_started_utc,
                            "elapsed_wait_s": max(0.0, time.monotonic() - wait_started_mono),
                            "ccu_cost": 0.0,
                            "last_error": str(last_transient_exc or ""),
                        },
                    )
                raise ConnectorCancelledError(
                    f"Capacity acquisition cancelled for {backend} pool {pool_labels}"
                )

            with prov_lock:
                if self._is_acquire_cancelled(connector, stop_event, call_stop_event):
                    if was_waiting:
                        self._emit_wait_event(
                            on_wait_event,
                            {
                                "event": "cancelled",
                                "backend": backend,
                                "pool": pool_labels,
                                "round": round_idx,
                                "started_at": wait_started_utc,
                                "elapsed_wait_s": max(0.0, time.monotonic() - wait_started_mono),
                                "ccu_cost": 0.0,
                                "last_error": str(last_transient_exc or ""),
                            },
                        )
                    raise ConnectorCancelledError(
                        f"Capacity acquisition cancelled for {backend} pool {pool_labels}"
                    )

                if not ephemeral:
                    try:
                        reused = self._try_reuse_existing_warm_worker(
                            backend,
                            connector,
                            target_gpus,
                            reuse_any_gpu=reuse_any_gpu,
                            force_fresh=force_fresh,
                            min_remaining_ttl_s=min_remaining_ttl_s,
                            max_lease_budget=max_lease_budget,
                            branch_id=branch_id,
                            prior_unleased_cost=prior_unleased_cost,
                            prior_unleased_cost_fn=prior_unleased_cost_fn,
                        )
                    except BaseException as exc:
                        if was_waiting:
                            ev_name = (
                                "cancelled"
                                if isinstance(exc, ConnectorCancelledError)
                                else "cleared"
                            )
                            self._emit_wait_event(
                                on_wait_event,
                                {
                                    "event": ev_name,
                                    "backend": backend,
                                    "pool": pool_labels,
                                    "round": round_idx,
                                    "started_at": wait_started_utc,
                                    "elapsed_wait_s": max(
                                        0.0, time.monotonic() - wait_started_mono
                                    ),
                                    "ccu_cost": 0.0,
                                    "last_error": str(exc),
                                },
                            )
                        raise
                    if reused is not None:
                        if was_waiting:
                            self._emit_wait_event(
                                on_wait_event,
                                {
                                    "event": "acquired",
                                    "backend": backend,
                                    "pool": pool_labels,
                                    "gpu_shape": reused.gpu_shape,
                                    "lease_id": reused.lease_id,
                                    "round": round_idx,
                                    "started_at": wait_started_utc,
                                    "elapsed_wait_s": max(
                                        0.0, time.monotonic() - wait_started_mono
                                    ),
                                    "ccu_cost": 0.0,
                                },
                            )
                        return reused

                if (
                    not ephemeral
                    and backend not in _ZERO_BURN_BACKENDS
                    and max_lease_budget is not None
                    and float(max_lease_budget) <= 1e-12
                ):
                    raise BudgetExceededError(
                        f"Requested max_lease_budget ({float(max_lease_budget):.4f}) "
                        "is exhausted; refusing remote lease acquisition"
                    )

                eff_prior_unleased = max(
                    0.0,
                    float(
                        prior_unleased_cost_fn()
                        if prior_unleased_cost_fn is not None
                        else prior_unleased_cost
                    ),
                )
                committed = (
                    self._global_db.cross_lab_committed_budget(lab_id=self.lab_id)
                    + eff_prior_unleased
                )
                with self._lock:
                    spendable = self.max_budget
                requires_budget = (not allow_over_budget) and (
                    backend not in _ZERO_BURN_BACKENDS
                    or (max_lease_budget is not None and max_lease_budget > 0.0)
                )
                if requires_budget and committed >= spendable - 1e-12:
                    if was_waiting:
                        self._emit_wait_event(
                            on_wait_event,
                            {
                                "event": "cleared",
                                "backend": backend,
                                "pool": pool_labels,
                                "round": round_idx,
                                "started_at": wait_started_utc,
                                "elapsed_wait_s": max(0.0, time.monotonic() - wait_started_mono),
                                "ccu_cost": 0.0,
                                "last_error": "Compute budget exhausted",
                            },
                        )
                    raise BudgetExceededError(
                        f"Compute budget exhausted: committed={committed:.4f} >= "
                        f"max_budget={spendable:.4f}"
                    )

                batch_round_handled = False
                can_batch_fn = getattr(connector, "can_batch_pool_probe", None)
                batch_provision_fn = getattr(connector, "provision_pool_round", None)
                if (
                    callable(can_batch_fn)
                    and can_batch_fn()
                    and callable(batch_provision_fn)
                    and target_gpus
                ):
                    remaining = spendable - committed
                    if max_lease_budget is not None:
                        round_lease_budget = max(0.0, float(max_lease_budget))
                    elif allow_over_budget:
                        round_lease_budget = 0.0
                    else:
                        est_rate_fn = getattr(connector, "estimate_max_pool_burn_rate", None)
                        est_max_burn: float | None = None
                        if callable(est_rate_fn):
                            raw_est = est_rate_fn(target_gpus)
                            if (
                                isinstance(raw_est, (int, float))
                                and not isinstance(raw_est, bool)
                                and math.isfinite(float(raw_est))
                                and float(raw_est) > 0.0
                            ):
                                est_max_burn = float(raw_est)
                        if max_burn_rate_per_hr is not None and max_burn_rate_per_hr > 0.0:
                            est_max_burn = (
                                min(est_max_burn, float(max_burn_rate_per_hr))
                                if est_max_burn is not None
                                else float(max_burn_rate_per_hr)
                            )
                        if est_max_burn is not None:
                            round_lease_budget = min(max(0.0, remaining), est_max_burn)
                        else:
                            round_lease_budget = max(0.0, remaining)

                    enforce_round_cap = (not allow_over_budget) and (
                        round_lease_budget > 0.0 or backend not in _ZERO_BURN_BACKENDS
                    )
                    if enforce_round_cap and (
                        remaining <= 1e-12 or round_lease_budget > remaining + 1e-12
                    ):
                        msg = (
                            f"Compute budget exhausted: committed={committed:.4f}, "
                            f"requested={round_lease_budget:.4f}, spendable={spendable:.4f}"
                        )
                        if was_waiting:
                            self._emit_wait_event(
                                on_wait_event,
                                {
                                    "event": "cleared",
                                    "backend": backend,
                                    "pool": pool_labels,
                                    "round": round_idx,
                                    "started_at": wait_started_utc,
                                    "elapsed_wait_s": max(
                                        0.0, time.monotonic() - wait_started_mono
                                    ),
                                    "ccu_cost": 0.0,
                                    "last_error": msg,
                                },
                            )
                        raise BudgetExceededError(msg)

                    if lease_id_prefix is not None:
                        round_lease_id = (
                            lease_id_prefix
                            if attempt_counter == 0
                            else f"{lease_id_prefix}-r{attempt_counter}"
                        )
                    else:
                        round_lease_id = f"lease-{uuid.uuid4().hex[:12]}"
                    attempt_counter += 1
                    round_meta = dict(lease_metadata) if lease_metadata else {}
                    round_meta.update({"pool": pool_labels, "batch_probe": True})
                    if branch_id is not None:
                        round_idem_key = (
                            f"{self.lab_id}:{branch_id}:{backend}:pool:{round_lease_id}"
                        )
                        round_meta.setdefault("branch_id", branch_id)
                    else:
                        round_idem_key = f"{self.lab_id}:{backend}:pool:{round_lease_id}"
                    now_r = _utc_now()
                    round_lease = LeaseRecord(
                        lease_id=round_lease_id,
                        lab_id=self.lab_id,
                        branch_id=branch_id,
                        idempotency_key=round_idem_key,
                        backend=backend,
                        gpu_shape=target_gpus[0],
                        state=LeaseState.PROVISIONING,
                        hard_ttl_s=eff_hard_ttl_s,
                        idle_reap_s=eff_idle_reap_s,
                        max_budget=round_lease_budget,
                        estimated_cost=0.0,
                        burn_rate_per_hr=0.0,
                        dataset_sha256=dataset_sha256,
                        created_at=now_r,
                        last_activity_at=now_r,
                        metadata=round_meta,
                    )
                    effective_round_cap = max(0.0, spendable - eff_prior_unleased)
                    eff_headroom = self.effective_ephemeral_eval_headroom
                    if eff_headroom > 0:
                        self._global_db.insert_lease(
                            round_lease,
                            lab_budget_cap=effective_round_cap if enforce_round_cap else None,
                            max_concurrent_leases=self.max_concurrent_leases,
                            ephemeral_eval_headroom=eff_headroom,
                        )
                    else:
                        self._global_db.insert_lease(
                            round_lease,
                            lab_budget_cap=effective_round_cap if enforce_round_cap else None,
                            max_concurrent_leases=self.max_concurrent_leases,
                        )
                    round_pending = WorkerHandle(
                        lease_id=round_lease_id,
                        backend=backend,
                        worker_ref=f"{backend}:{round_lease_id}",
                        gpu_shape=target_gpus[0],
                        burn_rate_per_hr=0.0,
                        metadata=dict(round_meta),
                    )
                    batch_kwargs: dict[str, Any] = {
                        "lease_id": round_lease_id,
                        "hard_ttl_s": eff_hard_ttl_s,
                        "idle_reap_s": eff_idle_reap_s,
                        "max_burn_rate_per_hr": max_burn_rate_per_hr,
                        "reserve_budget": self.reserve_budget,
                    }
                    if getattr(connector, "_accepts_protected_endpoints", False):
                        known_eps = self._collect_protected_endpoints(
                            backend, exclude_lease_id=round_lease_id
                        )
                        if known_eps:
                            batch_kwargs["protected_endpoints"] = known_eps
                    if getattr(connector, "_accepts_protected_endpoints_fn", False):
                        batch_kwargs["protected_endpoints_fn"] = (
                            lambda _b=backend, _ex=round_lease_id: (
                                self._collect_protected_endpoints(
                                    _b, exclude_lease_id=_ex
                                )
                            )
                        )
                    round_handle: WorkerHandle | None = None
                    try:
                        round_handle = batch_provision_fn(
                            target_gpus,
                            **batch_kwargs,
                        )
                        if round_handle is None:
                            with contextlib.suppress(Exception):
                                self._global_db.transition_lease(
                                    round_lease_id,
                                    LeaseState.FAILED,
                                    estimated_cost=0.0,
                                    metadata_update={"provision_error": "batch_probe_unsupported"},
                                )
                        else:
                            activated_at = _utc_now()
                            handle_meta = dict(round_handle.metadata)
                            if allow_over_budget:
                                handle_meta["allow_over_budget"] = True
                            round_handle = round_handle.model_copy(
                                update={"created_at": activated_at, "metadata": handle_meta}
                            )
                            with self._lock:
                                self._handles[round_lease_id] = round_handle
                            round_active_meta = _extract_active_handle_metadata(round_handle)
                            if was_waiting:
                                round_active_meta.update(
                                    {
                                        "wait_started_at": wait_started_utc.isoformat(),
                                        "wait_elapsed_s": round(
                                            max(0.0, time.monotonic() - wait_started_mono), 3
                                        ),
                                        "pool": pool_labels,
                                    }
                                )
                            if not allow_over_budget:
                                tight_budget = round_lease_budget
                                if (
                                    max_lease_budget is None
                                    and round_handle.burn_rate_per_hr > 0.0
                                ):
                                    tight_budget = min(
                                        tight_budget, float(round_handle.burn_rate_per_hr)
                                    )
                                    round_active_meta["soft_budget_reservation"] = True
                                init_bal_raw = handle_meta.get("initial_balance_cu")
                                if (
                                    isinstance(init_bal_raw, (int, float))
                                    and not isinstance(init_bal_raw, bool)
                                    and math.isfinite(float(init_bal_raw))
                                ):
                                    account_headroom = max(
                                        0.0, float(init_bal_raw) - self.reserve_budget
                                    )
                                    tight_budget = min(tight_budget, account_headroom)
                                    round_active_meta["account_budget_cap"] = account_headroom
                                if tight_budget < round_lease_budget - 1e-12:
                                    self._global_db.update_lease_max_budget(
                                        round_lease_id,
                                        new_max_budget=tight_budget,
                                    )
                            self._global_db.transition_lease(
                                round_lease_id,
                                LeaseState.ACTIVE,
                                worker_ref=round_handle.worker_ref,
                                gpu_shape=round_handle.gpu_shape,
                                burn_rate_per_hr=round_handle.burn_rate_per_hr,
                                dataset_sha256=round_handle.dataset_sha256 or dataset_sha256,
                                created_at=activated_at,
                                last_activity_at=activated_at,
                                metadata_update=round_active_meta or None,
                            )
                            if was_waiting:
                                self._emit_wait_event(
                                    on_wait_event,
                                    {
                                        "event": "acquired",
                                        "backend": backend,
                                        "pool": pool_labels,
                                        "gpu_shape": round_handle.gpu_shape,
                                        "lease_id": round_handle.lease_id,
                                        "round": round_idx,
                                        "started_at": wait_started_utc,
                                        "elapsed_wait_s": max(
                                            0.0, time.monotonic() - wait_started_mono
                                        ),
                                        "ccu_cost": 0.0,
                                    },
                                )
                            return round_handle
                    except BaseException as exc:
                        with self._lock:
                            self._handles.pop(round_lease_id, None)
                        with contextlib.suppress(Exception):
                            connector.terminate(round_handle or round_pending)
                        with contextlib.suppress(Exception):
                            self._global_db.transition_lease(
                                round_lease_id,
                                LeaseState.FAILED,
                                estimated_cost=0.0,
                                metadata_update={"provision_error": str(exc)},
                            )
                        low_exc = str(exc).lower()
                        if "balance" in low_exc and "reserve" in low_exc:
                            b_exc = BudgetExceededError(str(exc))
                            if was_waiting:
                                self._emit_wait_event(
                                    on_wait_event,
                                    {
                                        "event": "cleared",
                                        "backend": backend,
                                        "pool": pool_labels,
                                        "round": round_idx,
                                        "started_at": wait_started_utc,
                                        "elapsed_wait_s": max(
                                            0.0, time.monotonic() - wait_started_mono
                                        ),
                                        "ccu_cost": 0.0,
                                        "last_error": str(b_exc),
                                    },
                                )
                            raise b_exc from exc
                        if is_fail_fast_connector_error(exc) or not is_transient_capacity_error(
                            exc
                        ):
                            if was_waiting:
                                ev_name = (
                                    "cancelled"
                                    if isinstance(exc, ConnectorCancelledError)
                                    else "cleared"
                                )
                                self._emit_wait_event(
                                    on_wait_event,
                                    {
                                        "event": ev_name,
                                        "backend": backend,
                                        "pool": pool_labels,
                                        "round": round_idx,
                                        "started_at": wait_started_utc,
                                        "elapsed_wait_s": max(
                                            0.0, time.monotonic() - wait_started_mono
                                        ),
                                        "ccu_cost": 0.0,
                                        "last_error": str(exc),
                                    },
                                )
                            raise
                        last_transient_exc = exc
                        batch_round_handled = True

                for gpu_candidate in (() if batch_round_handled else target_gpus):
                    if self._is_acquire_cancelled(connector, stop_event, call_stop_event):
                        if was_waiting:
                            self._emit_wait_event(
                                on_wait_event,
                                {
                                    "event": "cancelled",
                                    "backend": backend,
                                    "pool": pool_labels,
                                    "round": round_idx,
                                    "started_at": wait_started_utc,
                                    "elapsed_wait_s": max(
                                        0.0, time.monotonic() - wait_started_mono
                                    ),
                                    "ccu_cost": 0.0,
                                    "last_error": str(last_transient_exc or ""),
                                },
                            )
                        raise ConnectorCancelledError(
                            f"Capacity acquisition cancelled for {backend} pool {pool_labels}"
                        )

                    cand_spec = (
                        req_spec
                        if req_spec.gpu == gpu_candidate
                        else req_spec.model_copy(update={"gpu": gpu_candidate})
                    )
                    try:
                        quote = connector.probe(cand_spec)
                    except BaseException as exc:
                        if is_fail_fast_connector_error(exc) or not is_transient_capacity_error(
                            exc
                        ):
                            if was_waiting:
                                self._emit_wait_event(
                                    on_wait_event,
                                    {
                                        "event": "cleared",
                                        "backend": backend,
                                        "pool": pool_labels,
                                        "round": round_idx,
                                        "started_at": wait_started_utc,
                                        "elapsed_wait_s": max(
                                            0.0, time.monotonic() - wait_started_mono
                                        ),
                                        "ccu_cost": 0.0,
                                        "last_error": str(exc),
                                    },
                                )
                            raise
                        last_transient_exc = exc
                        continue

                    if (
                        max_burn_rate_per_hr is not None
                        and gpu_candidate is not None
                        and quote.estimated_burn_rate_per_hr > max_burn_rate_per_hr
                    ):
                        msg = (
                            f"Disallowed by policy: {backend}/{gpu_candidate} burn rate "
                            f"{quote.estimated_burn_rate_per_hr:.2f}/hr > "
                            f"max_burn_rate_per_hr {max_burn_rate_per_hr:.2f}/hr "
                            "(allow_high_burn=False)"
                        )
                        if was_waiting:
                            self._emit_wait_event(
                                on_wait_event,
                                {
                                    "event": "cleared",
                                    "backend": backend,
                                    "pool": pool_labels,
                                    "round": round_idx,
                                    "started_at": wait_started_utc,
                                    "elapsed_wait_s": max(
                                        0.0, time.monotonic() - wait_started_mono
                                    ),
                                    "ccu_cost": 0.0,
                                    "last_error": msg,
                                },
                            )
                        raise ConnectorPolicyError(msg)

                    if (
                        quote.available_budget is not None
                        and quote.available_budget <= self.reserve_budget + 1e-12
                    ):
                        msg = (
                            f"Account balance {quote.available_budget:.4f} <= "
                            f"reserve_budget {self.reserve_budget:.4f}"
                        )
                        if was_waiting:
                            self._emit_wait_event(
                                on_wait_event,
                                {
                                    "event": "cleared",
                                    "backend": backend,
                                    "pool": pool_labels,
                                    "round": round_idx,
                                    "started_at": wait_started_utc,
                                    "elapsed_wait_s": max(
                                        0.0, time.monotonic() - wait_started_mono
                                    ),
                                    "ccu_cost": 0.0,
                                    "last_error": msg,
                                },
                            )
                        raise BudgetExceededError(msg)

                    if not quote.available:
                        reason = quote.reason or (
                            f"Connector {backend!r} unavailable for {cand_spec}"
                        )
                        quote_exc = CapacityUnavailableError(reason)
                        if (
                            quote.metadata.get("retryable") is False
                            or is_fail_fast_connector_error(quote_exc, reason=reason)
                            or backend == "local"
                        ):
                            if was_waiting:
                                self._emit_wait_event(
                                    on_wait_event,
                                    {
                                        "event": "cleared",
                                        "backend": backend,
                                        "pool": pool_labels,
                                        "round": round_idx,
                                        "started_at": wait_started_utc,
                                        "elapsed_wait_s": max(
                                            0.0, time.monotonic() - wait_started_mono
                                        ),
                                        "ccu_cost": 0.0,
                                        "last_error": reason,
                                    },
                                )
                            raise quote_exc
                        last_transient_exc = quote_exc
                        continue

                    eff_prior_unleased = max(
                        0.0,
                        float(
                            prior_unleased_cost_fn()
                            if prior_unleased_cost_fn is not None
                            else prior_unleased_cost
                        ),
                    )
                    committed = (
                        self._global_db.cross_lab_committed_budget(lab_id=self.lab_id)
                        + eff_prior_unleased
                    )
                    with self._lock:
                        spendable = self.max_budget
                    remaining = spendable - committed
                    if max_lease_budget is not None:
                        lease_budget = max(0.0, float(max_lease_budget))
                    elif allow_over_budget:
                        lease_budget = (
                            quote.estimated_burn_rate_per_hr * (float(eff_hard_ttl_s) / 3600.0)
                            if quote.estimated_burn_rate_per_hr > 0.0
                            else 0.0
                        )
                    elif quote.estimated_burn_rate_per_hr > 0.0:
                        lease_budget = min(max(0.0, remaining), quote.estimated_burn_rate_per_hr)
                    else:
                        lease_budget = 0.0

                    if quote.available_budget is not None and not allow_over_budget:
                        account_headroom = max(
                            0.0, float(quote.available_budget) - self.reserve_budget
                        )
                        lease_budget = min(lease_budget, account_headroom)

                    enforce_lab_cap = (not allow_over_budget) and (
                        lease_budget > 0.0
                        or quote.estimated_burn_rate_per_hr > 0.0
                        or backend not in _ZERO_BURN_BACKENDS
                    )
                    if enforce_lab_cap and (remaining <= 1e-12 or lease_budget > remaining + 1e-12):
                        msg = (
                            f"Compute budget exhausted: committed={committed:.4f}, "
                            f"requested={lease_budget:.4f}, spendable={spendable:.4f}"
                        )
                        if was_waiting:
                            self._emit_wait_event(
                                on_wait_event,
                                {
                                    "event": "cleared",
                                    "backend": backend,
                                    "pool": pool_labels,
                                    "round": round_idx,
                                    "started_at": wait_started_utc,
                                    "elapsed_wait_s": max(
                                        0.0, time.monotonic() - wait_started_mono
                                    ),
                                    "ccu_cost": 0.0,
                                    "last_error": msg,
                                },
                            )
                        raise BudgetExceededError(msg)

                    if lease_id_prefix is not None:
                        lease_id = (
                            lease_id_prefix
                            if attempt_counter == 0
                            else f"{lease_id_prefix}-r{attempt_counter}"
                        )
                    else:
                        lease_id = f"lease-{uuid.uuid4().hex[:12]}"
                    attempt_counter += 1
                    init_metadata = dict(lease_metadata) if lease_metadata else {}
                    if branch_id is not None:
                        idempotency_key = (
                            f"{self.lab_id}:{branch_id}:{backend}:"
                            f"{cand_spec.gpu or 'cpu'}:{lease_id}"
                        )
                        init_metadata.setdefault("branch_id", branch_id)
                    else:
                        idempotency_key = (
                            f"{self.lab_id}:{backend}:{cand_spec.gpu or 'cpu'}:{lease_id}"
                        )
                    now = _utc_now()
                    lease = LeaseRecord(
                        lease_id=lease_id,
                        lab_id=self.lab_id,
                        branch_id=branch_id,
                        idempotency_key=idempotency_key,
                        backend=backend,
                        gpu_shape=cand_spec.gpu,
                        state=LeaseState.PROVISIONING,
                        hard_ttl_s=eff_hard_ttl_s,
                        idle_reap_s=eff_idle_reap_s,
                        max_budget=lease_budget,
                        estimated_cost=0.0,
                        burn_rate_per_hr=quote.estimated_burn_rate_per_hr,
                        dataset_sha256=dataset_sha256,
                        created_at=now,
                        last_activity_at=now,
                        metadata=init_metadata,
                    )
                    # Write-ahead PROVISIONING record MUST exist before calling provision().
                    effective_lab_cap = max(0.0, spendable - eff_prior_unleased)
                    eff_headroom = self.effective_ephemeral_eval_headroom
                    if eff_headroom > 0:
                        self._global_db.insert_lease(
                            lease,
                            lab_budget_cap=effective_lab_cap if enforce_lab_cap else None,
                            max_concurrent_leases=self.max_concurrent_leases,
                            ephemeral_eval_headroom=eff_headroom,
                        )
                    else:
                        self._global_db.insert_lease(
                            lease,
                            lab_budget_cap=effective_lab_cap if enforce_lab_cap else None,
                            max_concurrent_leases=self.max_concurrent_leases,
                        )

                    pending_handle = WorkerHandle(
                        lease_id=lease_id,
                        backend=backend,
                        worker_ref=f"{backend}:{lease_id}",
                        gpu_shape=cand_spec.gpu,
                        burn_rate_per_hr=quote.estimated_burn_rate_per_hr,
                        metadata=dict(init_metadata),
                    )
                    provisioned_handle: WorkerHandle | None = None
                    try:
                        provisioned_handle = connector.provision(
                            cand_spec,
                            lease_id=lease_id,
                            hard_ttl_s=eff_hard_ttl_s,
                            idle_reap_s=eff_idle_reap_s,
                        )
                        activated_at = _utc_now()
                        handle_meta = dict(provisioned_handle.metadata)
                        if allow_over_budget:
                            handle_meta["allow_over_budget"] = True
                        provisioned_handle = provisioned_handle.model_copy(
                            update={"created_at": activated_at, "metadata": handle_meta}
                        )
                        with self._lock:
                            self._handles[lease_id] = provisioned_handle
                        active_meta_update = _extract_active_handle_metadata(provisioned_handle)
                        if (
                            not allow_over_budget
                            and max_lease_budget is None
                            and quote.estimated_burn_rate_per_hr > 0.0
                        ):
                            active_meta_update["soft_budget_reservation"] = True
                        if quote.available_budget is not None and not allow_over_budget:
                            active_meta_update["account_budget_cap"] = max(
                                0.0, float(quote.available_budget) - self.reserve_budget
                            )
                        if was_waiting:
                            active_meta_update.update(
                                {
                                    "wait_started_at": wait_started_utc.isoformat(),
                                    "wait_elapsed_s": round(
                                        max(0.0, time.monotonic() - wait_started_mono), 3
                                    ),
                                    "pool": pool_labels,
                                }
                            )
                        self._global_db.transition_lease(
                            lease_id,
                            LeaseState.ACTIVE,
                            worker_ref=provisioned_handle.worker_ref,
                            burn_rate_per_hr=provisioned_handle.burn_rate_per_hr,
                            dataset_sha256=provisioned_handle.dataset_sha256 or dataset_sha256,
                            created_at=activated_at,
                            last_activity_at=activated_at,
                            metadata_update=active_meta_update or None,
                        )
                        if was_waiting:
                            self._emit_wait_event(
                                on_wait_event,
                                {
                                    "event": "acquired",
                                    "backend": backend,
                                    "pool": pool_labels,
                                    "gpu_shape": provisioned_handle.gpu_shape,
                                    "lease_id": provisioned_handle.lease_id,
                                    "round": round_idx,
                                    "started_at": wait_started_utc,
                                    "elapsed_wait_s": max(
                                        0.0, time.monotonic() - wait_started_mono
                                    ),
                                    "ccu_cost": 0.0,
                                },
                            )
                        return provisioned_handle
                    except BaseException as exc:
                        with self._lock:
                            self._handles.pop(lease_id, None)
                        with contextlib.suppress(Exception):
                            connector.terminate(provisioned_handle or pending_handle)
                        with contextlib.suppress(Exception):
                            self._global_db.transition_lease(
                                lease_id,
                                LeaseState.FAILED,
                                estimated_cost=0.0,
                                metadata_update={"provision_error": str(exc)},
                            )
                        if is_fail_fast_connector_error(exc) or not is_transient_capacity_error(
                            exc
                        ):
                            if was_waiting:
                                self._emit_wait_event(
                                    on_wait_event,
                                    {
                                        "event": "cleared",
                                        "backend": backend,
                                        "pool": pool_labels,
                                        "round": round_idx,
                                        "started_at": wait_started_utc,
                                        "elapsed_wait_s": max(
                                            0.0, time.monotonic() - wait_started_mono
                                        ),
                                        "ccu_cost": 0.0,
                                        "last_error": str(exc),
                                    },
                                )
                            raise
                        last_transient_exc = exc
                        if bool(getattr(exc, "concurrency_412", False)):
                            break

            # End of round (outside prov_lock so concurrent callers & cancels are never starved).
            if self._is_acquire_cancelled(connector, stop_event, call_stop_event):
                if was_waiting:
                    self._emit_wait_event(
                        on_wait_event,
                        {
                            "event": "cancelled",
                            "backend": backend,
                            "pool": pool_labels,
                            "round": round_idx,
                            "started_at": wait_started_utc,
                            "elapsed_wait_s": max(0.0, time.monotonic() - wait_started_mono),
                            "ccu_cost": 0.0,
                            "last_error": str(last_transient_exc or ""),
                        },
                    )
                raise ConnectorCancelledError(
                    f"Capacity acquisition cancelled for {backend} pool {pool_labels}"
                )

            now_mono = time.monotonic()
            if deadline is not None and (eff_timeout == 0.0 or now_mono >= deadline):
                elapsed = max(0.0, now_mono - wait_started_mono)
                if was_waiting:
                    self._emit_wait_event(
                        on_wait_event,
                        {
                            "event": "timeout",
                            "backend": backend,
                            "pool": pool_labels,
                            "round": round_idx,
                            "started_at": wait_started_utc,
                            "elapsed_wait_s": elapsed,
                            "ccu_cost": 0.0,
                            "last_error": str(last_transient_exc or ""),
                        },
                    )
                detail = str(last_transient_exc or "No capacity available")
                raise CapacityUnavailableError(
                    f"Timed out waiting for {backend} capacity (pool={pool_labels}, "
                    f"elapsed={elapsed:.1f}s): {detail}"
                ) from last_transient_exc

            base_delay_s = float(schedule[min(round_idx, len(schedule) - 1)])
            if bool(getattr(last_transient_exc, "concurrency_412", False)):
                base_delay_s = max(base_delay_s, 60.0)
            if jitter_fraction > 0.0 and base_delay_s > 0.0:
                delay_s = round(
                    base_delay_s
                    * random.uniform(1.0 - jitter_fraction, 1.0 + jitter_fraction),
                    3,
                )
            else:
                delay_s = base_delay_s
            sleep_s = (
                min(delay_s, max(0.0, deadline - now_mono)) if deadline is not None else delay_s
            )
            was_waiting = True
            round_idx += 1
            self._emit_wait_event(
                on_wait_event,
                {
                    "event": "waiting",
                    "state": "WAITING_FOR_CAPACITY",
                    "backend": backend,
                    "pool": pool_labels,
                    "round": round_idx,
                    "started_at": wait_started_utc,
                    "elapsed_wait_s": max(0.0, now_mono - wait_started_mono),
                    "next_retry_s": sleep_s,
                    "ccu_cost": 0.0,
                    "last_error": str(last_transient_exc or ""),
                },
            )
            if self._wait_interruptibly(sleep_s, connector, stop_event, call_stop_event):
                self._emit_wait_event(
                    on_wait_event,
                    {
                        "event": "cancelled",
                        "backend": backend,
                        "pool": pool_labels,
                        "round": round_idx,
                        "started_at": wait_started_utc,
                        "elapsed_wait_s": max(0.0, time.monotonic() - wait_started_mono),
                        "ccu_cost": 0.0,
                        "last_error": str(last_transient_exc or ""),
                    },
                )
                raise ConnectorCancelledError(
                    f"Capacity acquisition cancelled for {backend} pool {pool_labels}"
                )

    def acquire_warm_worker(
        self,
        backend: str,
        spec: ResourceSpec,
        *,
        gpu_pool: Sequence[str | None] | None = None,
        acquire_timeout_s: float | None = None,
        wait_poll_schedule_s: Sequence[float] | None = None,
        wait_jitter_fraction: float | None = None,
        stop_event: threading.Event | None = None,
        on_wait_event: Callable[[dict[str, Any]], None] | None = None,
        max_burn_rate_per_hr: float | None = None,
        max_lease_budget: float | None = None,
        dataset_sha256: str | None = None,
        reuse_any_gpu: bool = False,
        force_fresh: bool = False,
        min_remaining_ttl_s: float | None = None,
        branch_id: str | None = None,
    ) -> WorkerHandle:
        """Acquire or reuse a warm worker for `(backend, branch_id, gpu_pool)` within ceilings.

        When `reuse_any_gpu=True`, any healthy live warm worker on `(backend, branch_id)` is
        reused without altering its GPU shape; otherwise any idle mismatched warm lease for
        that `(backend, branch_id)` is cleanly terminated (refusing if jobs are actively running
        on it) before polling `gpu_pool`.

        When `force_fresh=True`, an idle warm lease on `(backend, branch_id)` is cleanly rotated
        before provisioning a brand-new lease (refusing if jobs are actively running on it).
        When `min_remaining_ttl_s` is set, an idle warm lease with less remaining TTL than the
        floor is automatically rotated.
        """
        target_gpus = self._resolve_target_gpus(spec, gpu_pool)
        req_gpu = target_gpus[0]
        req_spec = (
            spec
            if spec.backend == backend and spec.gpu == req_gpu
            else spec.model_copy(update={"backend": backend, "gpu": req_gpu})
        )
        return self._poll_and_provision_pool(
            backend,
            req_spec,
            target_gpus,
            ephemeral=False,
            acquire_timeout_s=acquire_timeout_s,
            wait_poll_schedule_s=wait_poll_schedule_s,
            wait_jitter_fraction=wait_jitter_fraction,
            stop_event=stop_event,
            on_wait_event=on_wait_event,
            max_burn_rate_per_hr=max_burn_rate_per_hr,
            max_lease_budget=max_lease_budget,
            dataset_sha256=dataset_sha256,
            reuse_any_gpu=reuse_any_gpu,
            force_fresh=force_fresh,
            min_remaining_ttl_s=min_remaining_ttl_s,
            branch_id=branch_id,
        )

    def acquire_ephemeral_worker(
        self,
        backend: str,
        spec: ResourceSpec,
        *,
        lease_id: str | None = None,
        hard_ttl_s: int | None = None,
        idle_reap_s: int | None = None,
        lease_budget: float | None = None,
        lease_metadata: dict[str, Any] | None = None,
        gpu_pool: Sequence[str | None] | None = None,
        acquire_timeout_s: float | None = None,
        wait_poll_schedule_s: Sequence[float] | None = None,
        wait_jitter_fraction: float | None = None,
        stop_event: threading.Event | None = None,
        on_wait_event: Callable[[dict[str, Any]], None] | None = None,
        max_burn_rate_per_hr: float | None = None,
        allow_over_budget: bool = False,
        prior_unleased_cost: float = 0.0,
        prior_unleased_cost_fn: Callable[[], float] | None = None,
        branch_id: str | None = None,
    ) -> WorkerHandle:
        """Provision an isolated ephemeral worker across `gpu_pool` without touching warm leases."""
        target_gpus = self._resolve_target_gpus(spec, gpu_pool)
        req_gpu = target_gpus[0]
        req_spec = (
            spec
            if spec.backend == backend and spec.gpu == req_gpu
            else spec.model_copy(update={"backend": backend, "gpu": req_gpu})
        )
        return self._poll_and_provision_pool(
            backend,
            req_spec,
            target_gpus,
            ephemeral=True,
            lease_id_prefix=lease_id,
            hard_ttl_s=hard_ttl_s,
            idle_reap_s=idle_reap_s,
            lease_metadata=lease_metadata,
            allow_over_budget=allow_over_budget,
            prior_unleased_cost=prior_unleased_cost,
            prior_unleased_cost_fn=prior_unleased_cost_fn,
            acquire_timeout_s=acquire_timeout_s,
            wait_poll_schedule_s=wait_poll_schedule_s,
            wait_jitter_fraction=wait_jitter_fraction,
            stop_event=stop_event,
            on_wait_event=on_wait_event,
            max_burn_rate_per_hr=max_burn_rate_per_hr,
            max_lease_budget=lease_budget,
            branch_id=branch_id,
        )

    def begin_job(self, lease_id: str, job_id: str) -> None:
        """Mark `job_id` as actively running on `lease_id` so idle reap will not fire."""
        with self._lock:
            self._active_jobs.setdefault(lease_id, set()).add(job_id)
        self._global_db.transition_lease(lease_id, LeaseState.ACTIVE)

    def clear_jobs(self, lease_id: str) -> None:
        """Clear in-memory active job tracking for a lease being torn down."""
        with self._lock:
            self._active_jobs.pop(lease_id, None)

    def end_job(
        self,
        lease_id: str,
        job_id: str,
        *,
        estimated_cost: float | None = None,
    ) -> None:
        """Record completion of `job_id` and transition lease to `IDLE` when no jobs remain."""
        with self._lock:
            jobs = self._active_jobs.get(lease_id)
            if jobs is not None:
                jobs.discard(job_id)
                still_running = bool(jobs)
                if not jobs:
                    self._active_jobs.pop(lease_id, None)
            else:
                still_running = False

        current = self._global_db.get_lease(lease_id)
        if current is None or current.state not in _LIVE_STATES:
            return

        next_cost = _compute_settled_lease_cost(current, estimated_cost=estimated_cost)

        if still_running:
            self.touch_activity(lease_id, estimated_cost=next_cost)
            return

        if current.state in {LeaseState.ACTIVE, LeaseState.IDLE}:
            self._global_db.transition_lease(
                lease_id,
                LeaseState.IDLE,
                estimated_cost=next_cost,
            )

    def touch_activity(
        self,
        lease_id: str,
        *,
        estimated_cost: float | None = None,
        at: datetime | None = None,
    ) -> None:
        """Update `last_activity_at` (and optional `estimated_cost`) on a live `lease_id`."""
        with contextlib.suppress(KeyError):
            self._global_db.touch_activity(lease_id, estimated_cost=estimated_cost, at=at)

    def terminate_lease(
        self,
        lease_id: str,
        *,
        final_state: LeaseState = LeaseState.TERMINATED,
        estimated_cost: float | None = None,
        allow_db_only: bool = False,
    ) -> bool:
        """Explicitly terminate `lease_id` and transition it to `final_state`."""
        lease = self._global_db.get_lease(lease_id)
        if lease is None or lease.state not in _LIVE_STATES:
            return False
        connector = self._connectors.get(lease.backend)
        return self._terminate_lease_record(
            lease,
            connector,
            final_state=final_state,
            estimated_cost=estimated_cost,
            allow_db_only=allow_db_only,
        )

    def reap_idle_workers(self, *, now: datetime | None = None) -> list[str]:
        """Terminate this lab's leases past `hard_ttl_s`, idle past `idle_reap_s`, or over cap."""
        explicit_now = now is not None
        ref_now = _normalize_utc(now) if now is not None else _utc_now()
        with self._reap_lock:
            live_leases = self._global_db.list_live_leases(lab_id=self.lab_id)
            reaped: list[str] = []
            for lease in live_leases:
                if lease.state == LeaseState.PROVISIONING:
                    continue
                should_reap, meta_update, cost_override, skip_running = (
                    self._evaluate_reap_decision(
                        lease, ref_now=ref_now, explicit_now=explicit_now
                    )
                )
                if not should_reap:
                    if (
                        lease.metadata.get("soft_budget_reservation") is True
                        and lease.max_budget > 0.0
                    ):
                        check_now = ref_now if explicit_now else _utc_now()
                        settled = _compute_settled_lease_cost(lease, now=check_now)
                        if settled >= lease.max_budget - 1e-12:
                            effective_cap = self._effective_lab_cap_for_lease(lease)
                            if settled < effective_cap - 1e-12:
                                next_chunk = min(
                                    effective_cap,
                                    settled + max(float(lease.burn_rate_per_hr), 1.0),
                                )
                                self._adjust_live_lease_budget_atomic(
                                    lease.lease_id,
                                    target_max_budget=next_chunk,
                                    lab_budget_cap=self.max_budget,
                                )
                    continue

                if skip_running and self._has_running_jobs(lease.lease_id):
                    continue
                connector = self._connectors.get(lease.backend)
                if self._terminate_lease_record(
                    lease,
                    connector,
                    estimated_cost=cost_override,
                    metadata_update=meta_update,
                    skip_if_running_jobs=skip_running,
                    coordinate_prov_lock=True,
                    reap_predicate=lambda fresh, tx_conn: self._evaluate_reap_decision(
                        fresh,
                        ref_now=ref_now,
                        explicit_now=explicit_now,
                        conn=tx_conn,
                    ),
                ):
                    reaped.append(lease.lease_id)
            return reaped

    def reap_all_orphans(self) -> list[str]:
        """Terminate all live leases across all labs and any orphaned connector handles."""
        with self._reap_lock:
            reaped: list[str] = []
            live_leases = self._global_db.list_live_leases(lab_id=None)
            seen_lease_ids: set[str] = set()
            for lease in live_leases:
                connector = self._connectors.get(lease.backend)
                if connector is None:
                    continue
                self._terminate_lease_record(lease, connector)
                reaped.append(lease.lease_id)
                seen_lease_ids.add(lease.lease_id)

            for connector in self._connectors.values():
                for handle in connector.list_leases():
                    if handle.lease_id in seen_lease_ids:
                        continue
                    with contextlib.suppress(Exception):
                        connector.terminate(handle)
                    reaped.append(handle.lease_id)
                    seen_lease_ids.add(handle.lease_id)
            return reaped

    def carve_idle_branch_budget(
        self,
        branch_id: str,
        *,
        needed_budget: float,
        backend: str | None = None,
    ) -> float:
        """Shrink `max_budget` on `IDLE` warm leases with zero active jobs to free budget."""
        norm_branch = _require_branch_id(branch_id)
        if (
            isinstance(needed_budget, bool)
            or not isinstance(needed_budget, (int, float))
            or not math.isfinite(float(needed_budget))
        ):
            raise ValueError(
                f"needed_budget must be a finite number, got {needed_budget!r}"
            )
        needed = float(needed_budget)
        if needed <= 0.0:
            return 0.0

        freed = 0.0
        idle_leases = self._global_db.list_leases(
            lab_id=self.lab_id,
            branch_id=norm_branch,
            states=(LeaseState.IDLE,),
            backend=backend,
        )
        for lease in idle_leases:
            if lease.metadata.get("ephemeral_eval_vm"):
                continue
            prov_lock = self._provision_lock_for(lease.backend, norm_branch)
            with prov_lock:
                if self._has_running_jobs(lease.lease_id):
                    continue
                with self._global_db._write_tx() as conn:
                    row = conn.execute(
                        "SELECT record_json FROM leases WHERE lease_id = ?",
                        (lease.lease_id,),
                    ).fetchone()
                    if row is None:
                        continue
                    current = LeaseRecord.model_validate_json(str(row["record_json"]))
                    if current.state != LeaseState.IDLE:
                        continue
                    settled = _compute_settled_lease_cost(current)
                    carvable = max(0.0, float(current.max_budget) - settled)
                    if carvable <= 1e-12:
                        continue
                    take = min(carvable, needed - freed)
                    new_max_budget = max(
                        float(current.estimated_cost),
                        float(current.max_budget) - take,
                    )
                    clamped_budget = min(
                        float(current.max_budget),
                        max(float(current.estimated_cost), new_max_budget),
                    )
                    new_meta = dict(current.metadata)
                    raw_prev = new_meta.get("pre_carve_max_budget")
                    prev_pre = (
                        float(raw_prev)
                        if isinstance(raw_prev, (int, float))
                        and not isinstance(raw_prev, bool)
                        and math.isfinite(float(raw_prev))
                        else 0.0
                    )
                    new_meta["budget_carved_while_idle"] = True
                    new_meta["pre_carve_max_budget"] = max(float(current.max_budget), prev_pre)
                    updated = current.model_copy(
                        update={"max_budget": clamped_budget, "metadata": new_meta}
                    )
                    self._global_db._persist_updated_lease(conn, updated)
                freed += max(0.0, float(current.max_budget) - float(updated.max_budget))
                if freed >= needed - 1e-12:
                    break
        return freed

    def branch_lease_cost(
        self,
        branch_id: str,
        *,
        now: datetime | None = None,
    ) -> float:
        """Return realized terminal cost plus live wall-clock accrued cost for `branch_id`."""
        norm_branch = _require_branch_id(branch_id)
        ref_now = _normalize_utc(now) if now is not None else _utc_now()
        leases = self._global_db.list_leases(
            lab_id=self.lab_id,
            branch_id=norm_branch,
        )
        total = 0.0
        for lease in leases:
            if lease.state in _LIVE_STATES:
                total += _compute_settled_lease_cost(lease, now=ref_now)
            else:
                total += float(lease.estimated_cost)
        return total

    def release_branch_leases(self, branch_id: str) -> int:
        """Terminate all live leases owned by `(self.lab_id, branch_id)` across all backends."""
        norm_branch = _require_branch_id(branch_id)
        terminated = 0
        with self._reap_lock:
            for lease in self._global_db.list_live_leases(
                lab_id=self.lab_id,
                branch_id=norm_branch,
            ):
                connector = self._connectors.get(lease.backend)
                if self._terminate_lease_record(lease, connector):
                    terminated += 1
        return terminated

    def release_lab_leases(self) -> None:
        """Stop the idle reaper and terminate every live lease owned by `self.lab_id`."""
        with self._lock:
            wait_stops = list(self._active_wait_stops)
        for ev in wait_stops:
            ev.set()
        self.stop_reaper()
        with self._reap_lock:
            for lease in self._global_db.list_live_leases(lab_id=self.lab_id):
                connector = self._connectors.get(lease.backend)
                self._terminate_lease_record(lease, connector)

    def __enter__(self) -> LeaseManager:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.release_lab_leases()


__all__ = ["LeaseManager"]
