"""Unit tests for the zero-cost deterministic Portfolio Efficiency Scorecard (#6)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from weave.lab.scorecard import build_portfolio_scorecard
from weave.types import (
    BranchRecord,
    BranchState,
    CampaignPolicy,
    DecisionAction,
    DecisionRecord,
    EvalReceipt,
    ExplorationMode,
    FeedbackMode,
    RoundAllocation,
    SteeringNoteRecord,
)


def _policy(
    *,
    higher_is_better: bool = True,
    feedback_mode: FeedbackMode = FeedbackMode.FULL,
) -> CampaignPolicy:
    return CampaignPolicy(
        lab_id="sc-lab",
        primary_metric="fragment_all.pearson_r",
        higher_is_better=higher_is_better,
        feedback_mode=feedback_mode,
        exploration_mode=ExplorationMode.PORTFOLIO,
        portfolio_branches=3,
        max_parallel_branches=2,
        budget_unit="ccu",
    )


def _branch(
    branch_id: str,
    *,
    color_slot: int = 0,
    state: BranchState = BranchState.ACTIVE,
    parent_branch_id: str | None = None,
    evals_used: int = 0,
    cumulative_cost: float = 0.0,
    best_eval_id: int | None = None,
    created_round: int = 1,
    pruned_round: int | None = None,
) -> BranchRecord:
    return BranchRecord(
        lab_id="sc-lab",
        branch_id=branch_id,
        display_name=branch_id.title(),
        architecture_family="cnn",
        hypothesis="test",
        state=state,
        color_slot=color_slot,
        parent_branch_id=parent_branch_id,
        evals_used=evals_used,
        cumulative_cost=cumulative_cost,
        best_eval_id=best_eval_id,
        created_round=created_round,
        pruned_round=pruned_round,
    )


def _eval(
    eval_id: int,
    branch_id: str,
    score: float | None,
    *,
    round_id: int = 1,
    compute_cost: float = 1.0,
    higher_is_better: bool = True,
    audit_flags: list[str] | None = None,
) -> EvalReceipt:
    return EvalReceipt(
        eval_id=eval_id,
        lab_id="sc-lab",
        branch_id=branch_id,
        round_id=round_id,
        phase="research",
        primary_metric="fragment_all.pearson_r",
        higher_is_better=higher_is_better,
        primary_score=score,
        compute_cost=compute_cost,
        audit_flags=audit_flags or [],
    )


def _decision(
    decision_id: int,
    branch_id: str,
    action: DecisionAction,
    *,
    eval_id: int | None = None,
) -> DecisionRecord:
    return DecisionRecord(
        decision_id=decision_id,
        lab_id="sc-lab",
        branch_id=branch_id,
        round_id=1,
        action=action,
        eval_id=eval_id,
        rationale=f"{action.value} decision",
    )


def test_scorecard_handles_empty_and_zero_cost_safely() -> None:
    sc = build_portfolio_scorecard(
        policy=_policy(),
        branches=[],
        allocations=[],
        evals=[],
        decisions=[],
        steering_notes=[],
        anchors={},
    )
    assert sc["score_metrics_redacted"] is False
    assert sc["anchor_source"] is None
    assert sc["anchor_score"] is None
    assert sc["summary"]["total_branches"] == 0
    assert sc["summary"]["total_evals"] == 0
    assert sc["summary"]["total_cost"] == 0.0
    assert sc["summary"]["gain_per_cost"] is None
    assert sc["summary"]["gain_per_eval"] is None
    assert sc["summary"]["keep_rate"] is None
    assert sc["coordinator"]["pruned_cost_share"] is None
    assert sc["coordinator"]["mean_steering_lag_s"] is None
    assert sc["branches"] == []

    # Single branch with zero compute cost (e.g., local CPU eval) -> gain_per_cost is None
    br = _branch("b_zero", evals_used=1, cumulative_cost=0.0, best_eval_id=1)
    ev = _eval(1, "b_zero", 0.75, compute_cost=0.0)
    sc_zero = build_portfolio_scorecard(
        policy=_policy(),
        branches=[br],
        allocations=[],
        evals=[ev],
        decisions=[_decision(1, "b_zero", DecisionAction.KEEP, eval_id=1)],
        anchors={"auto_baseline": {"primary_score": 0.60}},
    )
    assert sc_zero["summary"]["gain_over_anchor"] == pytest.approx(0.15)
    assert sc_zero["summary"]["gain_per_cost"] is None
    assert sc_zero["summary"]["gain_per_eval"] == pytest.approx(0.15)
    assert sc_zero["summary"]["keep_rate"] == pytest.approx(1.0)
    assert sc_zero["branches"][0]["gain_per_cost"] is None
    assert sc_zero["branches"][0]["gain_per_eval"] == pytest.approx(0.15)


def test_scorecard_computes_gain_efficiency_forks_limits_and_steering_lag() -> None:
    t0 = datetime(2026, 12, 24, 0, 0, 0, tzinfo=UTC)
    branches = [
        _branch(
            "b_cnn",
            color_slot=0,
            state=BranchState.ACTIVE,
            evals_used=2,
            cumulative_cost=4.0,
            best_eval_id=1,
        ),
        _branch(
            "b_fork",
            color_slot=1,
            state=BranchState.ACTIVE,
            parent_branch_id="b_cnn",
            evals_used=2,
            cumulative_cost=2.0,
            best_eval_id=3,
            created_round=2,
        ),
        _branch(
            "b_pruned",
            color_slot=2,
            state=BranchState.PRUNED,
            evals_used=1,
            cumulative_cost=4.0,
            best_eval_id=5,
            pruned_round=1,
        ),
    ]
    allocations = [
        RoundAllocation(
            round_id=1,
            branch_id="b_cnn",
            budget_cap=5.0,
            eval_cap=3,
            status="completed",
            cost_spent=4.0,
            evals_used=2,
        ),
        RoundAllocation(
            round_id=2,
            branch_id="b_fork",
            budget_cap=5.0,
            eval_cap=3,
            status="completed",
            cost_spent=2.0,
            evals_used=2,
        ),
    ]
    evals = [
        _eval(1, "b_cnn", 0.70, round_id=1, compute_cost=2.0),
        # Limit violation must be excluded from best_score and counted in limit_violation_count
        _eval(
            2,
            "b_cnn",
            0.99,
            round_id=1,
            compute_cost=2.0,
            audit_flags=["limit_exceeded:max_infer_s"],
        ),
        _eval(3, "b_fork", 0.80, round_id=2, compute_cost=1.0),
        _eval(4, "b_fork", 0.72, round_id=2, compute_cost=1.0),
        _eval(5, "b_pruned", 0.55, round_id=1, compute_cost=4.0),
    ]
    decisions = [
        _decision(1, "b_cnn", DecisionAction.KEEP, eval_id=1),
        _decision(2, "b_cnn", DecisionAction.DISCARD, eval_id=2),
        _decision(3, "b_fork", DecisionAction.KEEP, eval_id=3),
        _decision(4, "b_fork", DecisionAction.PIVOT, eval_id=4),
        _decision(5, "b_pruned", DecisionAction.DISCARD, eval_id=5),
    ]
    notes = [
        SteeringNoteRecord(
            note_id=1,
            lab_id="sc-lab",
            message="focus on dilated convs",
            created_at=t0,
            injected_round=2,
            injected_at=t0 + timedelta(seconds=30),
        ),
        SteeringNoteRecord(
            note_id=2,
            lab_id="sc-lab",
            message="check weight decay",
            created_at=t0 + timedelta(seconds=10),
            injected_round=2,
            injected_at=t0 + timedelta(seconds=100),
        ),
        SteeringNoteRecord(
            note_id=3,
            lab_id="sc-lab",
            message="pending note",
            created_at=t0 + timedelta(seconds=120),
        ),
    ]

    sc = build_portfolio_scorecard(
        policy=_policy(higher_is_better=True),
        branches=branches,
        allocations=allocations,
        evals=evals,
        decisions=decisions,
        steering_notes=notes,
        anchors={"auto_baseline": {"primary_score": 0.50}, "trivial": {"primary_score": 0.20}},
    )
    assert sc["anchor_source"] == "auto_baseline"
    assert sc["anchor_score"] == pytest.approx(0.50)

    summ = sc["summary"]
    assert summ["total_rounds"] == 2
    assert summ["total_branches"] == 3
    assert summ["active_branches"] == 2
    assert summ["pruned_branches"] == 1
    assert summ["total_evals"] == 5
    assert summ["valid_evals"] == 4
    assert summ["limit_violation_evals"] == 1
    assert summ["total_cost"] == pytest.approx(10.0)
    assert summ["best_eval_id"] == 3
    assert summ["best_score"] == pytest.approx(0.80)
    assert summ["gain_over_anchor"] == pytest.approx(0.30)
    assert summ["gain_per_cost"] == pytest.approx(0.03)
    assert summ["gain_per_eval"] == pytest.approx(0.06)
    assert summ["keep_count"] == 2
    assert summ["pivot_count"] == 1
    assert summ["discard_count"] == 2
    assert summ["keep_rate"] == pytest.approx(2 / 5)

    coord = sc["coordinator"]
    assert coord["pruned_branches"] == 1
    assert coord["pruned_cost_share"] == pytest.approx(0.4)
    assert coord["forked_branches"] == 1
    assert coord["forks_beating_parent"] == 1
    assert coord["steering_notes_total"] == 3
    assert coord["steering_notes_injected"] == 2
    assert coord["mean_steering_lag_s"] == pytest.approx(60.0)

    by_id = {row["branch_id"]: row for row in sc["branches"]}
    assert by_id["b_cnn"]["best_score"] == pytest.approx(0.70)
    assert by_id["b_cnn"]["limit_violation_count"] == 1
    assert by_id["b_cnn"]["gain_per_cost"] == pytest.approx(0.05)
    assert by_id["b_fork"]["fork_delta_vs_parent"] == pytest.approx(0.10)
    assert by_id["b_fork"]["keep_count"] == 1
    assert by_id["b_fork"]["pivot_count"] == 1


def test_scorecard_lower_is_better_and_strict_redaction() -> None:
    branches = [
        _branch("b1", color_slot=0, evals_used=1, cumulative_cost=2.0, best_eval_id=1),
        _branch(
            "b2",
            color_slot=1,
            parent_branch_id="b1",
            evals_used=1,
            cumulative_cost=2.0,
            best_eval_id=2,
        ),
    ]
    evals = [
        _eval(1, "b1", 0.40, compute_cost=2.0, higher_is_better=False),
        _eval(2, "b2", 0.25, compute_cost=2.0, higher_is_better=False),
    ]
    decisions = [
        _decision(1, "b1", DecisionAction.KEEP, eval_id=1),
        _decision(2, "b2", DecisionAction.KEEP, eval_id=2),
    ]

    sc_low = build_portfolio_scorecard(
        policy=_policy(higher_is_better=False),
        branches=branches,
        allocations=[],
        evals=evals,
        decisions=decisions,
        anchors={"trivial": {"primary_score": 0.60}},
    )
    assert sc_low["anchor_source"] == "trivial"
    assert sc_low["summary"]["best_score"] == pytest.approx(0.25)
    assert sc_low["summary"]["gain_over_anchor"] == pytest.approx(0.35)
    assert sc_low["coordinator"]["forks_beating_parent"] == 1
    assert sc_low["branches"][1]["fork_delta_vs_parent"] == pytest.approx(0.15)

    # Under LADDER or THRESHOLDOUT with strict_redaction=True, score-derived metrics are None
    # while operational counts remain intact.
    for mode in (FeedbackMode.LADDER, FeedbackMode.THRESHOLDOUT):
        sc_red = build_portfolio_scorecard(
            policy=_policy(higher_is_better=False, feedback_mode=mode),
            branches=branches,
            allocations=[],
            evals=evals,
            decisions=decisions,
            anchors={"trivial": {"primary_score": 0.60}},
            strict_redaction=True,
        )
        assert sc_red["score_metrics_redacted"] is True
        assert sc_red["anchor_score"] is None
        assert sc_red["summary"]["best_score"] is None
        assert sc_red["summary"]["gain_over_anchor"] is None
        assert sc_red["summary"]["gain_per_cost"] is None
        assert sc_red["summary"]["gain_per_eval"] is None
        assert sc_red["summary"]["total_evals"] == 2
        assert sc_red["summary"]["total_cost"] == pytest.approx(4.0)
        assert sc_red["summary"]["keep_count"] == 2
        assert sc_red["coordinator"]["forks_beating_parent"] is None
        assert sc_red["coordinator"]["forked_branches"] == 1
        for row in sc_red["branches"]:
            assert row["best_score"] is None
            assert row["gain_over_anchor"] is None
            assert row["gain_per_cost"] is None
            assert row["gain_per_eval"] is None
            assert row["fork_delta_vs_parent"] is None
            assert row["evals_used"] == 1
            assert row["keep_count"] == 1


def test_scorecard_redacts_metric_limit_violations_under_strict_redaction() -> None:
    """M8: under LADDER/THRESHOLDOUT strict_redaction=True, only resource limits count."""
    branches = [_branch("b1", state=BranchState.ACTIVE, best_eval_id=1)]
    evals = [
        _eval(1, "b1", 0.50, audit_flags=["limit_exceeded:metric_floor:m1"]),
        _eval(2, "b1", 0.75, audit_flags=["limit_exceeded:infer_s"]),
    ]
    sc_full = build_portfolio_scorecard(
        policy=_policy(feedback_mode=FeedbackMode.FULL),
        branches=branches,
        allocations=[],
        evals=evals,
        decisions=[],
        anchors={"trivial": {"primary_score": 0.1}},
    )
    assert sc_full["summary"]["limit_violation_evals"] == 2
    assert sc_full["branches"][0]["valid_evals"] == 0

    for mode in (FeedbackMode.LADDER, FeedbackMode.THRESHOLDOUT):
        sc_red = build_portfolio_scorecard(
            policy=_policy(feedback_mode=mode),
            branches=branches,
            allocations=[],
            evals=evals,
            decisions=[],
            anchors={"trivial": {"primary_score": 0.1}},
            strict_redaction=True,
        )
        # Only resource_limit counts; metric_floor_violation is NOT revealed via count!
        assert sc_red["summary"]["limit_violation_evals"] == 1
        assert sc_red["branches"][0]["limit_violation_count"] == 1
        assert sc_red["branches"][0]["valid_evals"] == 1


def test_db_and_lease_manager_ephemeral_headroom_carve_and_reserve_headroom(
    tmp_path: object,
) -> None:
    """H10 + M6: per-lab lease count, ephemeral headroom, idle carve, and reserve floor."""
    from pathlib import Path
    from typing import cast

    from weave.connectors.base import (
        CapacityQuote,
        ComputeConnector,
        HeartbeatStatus,
        JobRef,
        JobSpec,
        JobState,
        JobStatus,
        ResourceSpec,
        StageManifest,
        VerifiedManifest,
        WorkerHandle,
    )
    from weave.lab.db import GlobalLeaseDB, LeaseConflictError
    from weave.lab.leases import LeaseManager
    from weave.types import LeaseRecord, LeaseState

    assert isinstance(tmp_path, Path)

    class _DummyConnector:
        def __init__(self) -> None:
            self.counter = 0

        @property
        def name(self) -> str:
            return "colab"

        def probe(self, spec: ResourceSpec) -> CapacityQuote:
            return CapacityQuote(
                backend="colab",
                available=True,
                gpu_shape=spec.gpu,
                estimated_burn_rate_per_hr=4.0,
                reason="ok",
            )

        def provision(
            self,
            spec: ResourceSpec,
            *,
            lease_id: str,
            hard_ttl_s: int = 43200,
            idle_reap_s: int = 900,
        ) -> WorkerHandle:
            self.counter += 1
            return WorkerHandle(
                lease_id=lease_id,
                backend="colab",
                worker_ref=f"ref-{lease_id}",
                gpu_shape=spec.gpu or "T4",
                burn_rate_per_hr=4.0,
            )

        def heartbeat(self, handle: WorkerHandle) -> HeartbeatStatus:
            return HeartbeatStatus(lease_id=handle.lease_id, alive=True)

        def terminate(self, handle: WorkerHandle) -> None:
            return None

        def stage_in(
            self,
            handle: WorkerHandle,
            local_path: Path,
            remote_path: str,
            *,
            cache_sha256: str | None = None,
        ) -> StageManifest:
            raise NotImplementedError

        def stage_out(
            self,
            handle: WorkerHandle,
            remote_path: str,
            local_path: Path,
            *,
            max_bytes: int | None = None,
        ) -> VerifiedManifest:
            raise NotImplementedError

        def submit(self, handle: WorkerHandle, spec: JobSpec) -> JobRef:
            return JobRef(
                job_id=spec.job_id,
                lease_id=handle.lease_id,
                backend="colab",
                worker_ref=handle.worker_ref,
                work_dir=handle.work_dir,
            )

        def poll(self, ref: JobRef) -> JobStatus:
            return JobStatus(job_id=ref.job_id, state=JobState.SUCCEEDED)

        def cancel(self, ref: JobRef) -> None:
            return None

        def tail_logs(self, ref: JobRef, *, max_bytes: int = 65536) -> str:
            return ""

        def fetch_logs(self, ref: JobRef) -> str:
            return ""

    db = GlobalLeaseDB(tmp_path / "global_leases.db")
    try:
        now = datetime.now(UTC)
        # Other lab's live lease must NOT consume lab-a's max_concurrent_leases=1 slot
        db.insert_lease(
            LeaseRecord(
                lease_id="other-1",
                lab_id="lab-b",
                idempotency_key="ik-other-1",
                backend="colab",
                gpu_shape="T4",
                state=LeaseState.IDLE,
                max_budget=5.0,
                burn_rate_per_hr=4.0,
                created_at=now,
                last_activity_at=now,
            ),
            max_concurrent_leases=1,
            ephemeral_eval_headroom=0,
        )
        # Lab-a warm lease fills the 1 base slot
        db.insert_lease(
            LeaseRecord(
                lease_id="warm-a",
                lab_id="lab-a",
                branch_id="b1",
                idempotency_key="ik-warm-a",
                backend="colab",
                gpu_shape="T4",
                state=LeaseState.IDLE,
                max_budget=8.0,
                estimated_cost=1.0,
                burn_rate_per_hr=4.0,
                created_at=now,
                last_activity_at=now,
                metadata={"branch_id": "b1"},
            ),
            max_concurrent_leases=1,
            ephemeral_eval_headroom=0,
        )
        # Non-ephemeral lease cannot exceed max_concurrent_leases=1 even with headroom=1
        with pytest.raises(LeaseConflictError):
            db.insert_lease(
                LeaseRecord(
                    lease_id="warm-a2",
                    lab_id="lab-a",
                    idempotency_key="ik-warm-a2",
                    backend="colab",
                    gpu_shape="T4",
                    state=LeaseState.IDLE,
                    max_budget=2.0,
                    burn_rate_per_hr=4.0,
                    created_at=now,
                    last_activity_at=now,
                ),
                max_concurrent_leases=1,
                ephemeral_eval_headroom=1,
            )
        # Ephemeral eval VM CAN use ephemeral_eval_headroom=1
        db.insert_lease(
            LeaseRecord(
                lease_id="eph-a",
                lab_id="lab-a",
                idempotency_key="ik-eph-a",
                backend="colab",
                gpu_shape="T4",
                state=LeaseState.PROVISIONING,
                max_budget=2.0,
                burn_rate_per_hr=4.0,
                created_at=now,
                last_activity_at=now,
                metadata={"ephemeral_eval_vm": True},
            ),
            max_concurrent_leases=1,
            ephemeral_eval_headroom=1,
        )
        db.transition_lease("eph-a", LeaseState.TERMINATED)

        # shrink_idle_lease_budget rejects active leases & below-cost shrinks
        with pytest.raises(ValueError):
            db.shrink_idle_lease_budget("warm-a", new_max_budget=0.5)
        shrunk = db.shrink_idle_lease_budget("warm-a", new_max_budget=2.0)
        assert shrunk.max_budget == pytest.approx(2.0)

        # LeaseManager reserve_budget headroom + carve_idle_branch_budget (IDLE only)
        mgr = LeaseManager(
            db,
            "lab-a",
            {"colab": cast(ComputeConnector, _DummyConnector())},
            max_budget=15.0,
            reserve_budget=5.0,
            max_concurrent_leases=2,
            ephemeral_eval_headroom=1,
            auto_start_reaper=False,
        )
        # With warm-a max_budget=2.0, available_budget = 15 - 2 = 13; reserve_budget=5 -> headroom=8
        freed = mgr.carve_idle_branch_budget("b1", needed_budget=1.0, backend="colab")
        assert freed == pytest.approx(1.0)
        warm_after = db.get_lease("warm-a")
        assert warm_after is not None and warm_after.max_budget == pytest.approx(1.0)

        # Active job prevents carving
        mgr.begin_job("warm-a", "job-active")
        assert mgr.carve_idle_branch_budget("b1", needed_budget=1.0, backend="colab") == 0.0
        mgr.end_job("warm-a", "job-active", estimated_cost=0.0)
        # Single-branch idle lease exceeding max_budget (0.5 < 1.0) is reaped cleanly
        single = db.insert_lease(
            LeaseRecord(
                lease_id="single-idle",
                lab_id="lab-a",
                idempotency_key="ik-single-idle",
                backend="colab",
                gpu_shape="T4",
                state=LeaseState.IDLE,
                max_budget=0.5,
                estimated_cost=0.6,
                burn_rate_per_hr=4.0,
                created_at=now,
                last_activity_at=now,
            ),
            max_concurrent_leases=5,
        )
        reaped = mgr.reap_idle_workers()
        assert single.lease_id in reaped
    finally:
        db.close()


def test_portfolio_round_cost_persistence_preserves_existing_usage(
    tmp_path: object,
) -> None:
    """M5: persist_round_cost_spent settles ledger+live cost without wiping on re-allocate."""
    from pathlib import Path
    from typing import Any, cast

    from weave.lab.db import GlobalLeaseDB, LabDB
    from weave.lab.portfolio import PortfolioOrchestrator
    from weave.types import LeaseRecord, LeaseState

    assert isinstance(tmp_path, Path)
    db = LabDB(tmp_path / "lab.db")
    gdb = GlobalLeaseDB(tmp_path / "global_leases.db")
    try:
        pol = _policy()
        db.upsert_branch(_branch("b1", state=BranchState.ACTIVE))
        db.upsert_round_allocation(
            RoundAllocation(
                round_id=1,
                branch_id="b1",
                budget_cap=10.0,
                eval_cap=3,
                evals_used=1,
                cost_spent=0.0,
                status="running",
            )
        )
        # Seed a ledger eval on round 1 costing 1.5 and an active lease costing 0.75
        db.insert_eval(_eval(1, "b1", 0.5, round_id=1, compute_cost=1.5))
        now = datetime.now(UTC)
        gdb.insert_lease(
            LeaseRecord(
                lease_id="l-b1",
                lab_id=pol.lab_id,
                branch_id="b1",
                idempotency_key="ik-l-b1",
                backend="colab",
                gpu_shape="T4",
                state=LeaseState.ACTIVE,
                max_budget=5.0,
                estimated_cost=0.75,
                burn_rate_per_hr=4.0,
                created_at=now,
                last_activity_at=now,
                metadata={"branch_id": "b1", "round_id": 1},
            )
        )

        import threading

        orch = object.__new__(PortfolioOrchestrator)
        orch._rpc_lock = threading.RLock()

        class _StubLM:
            def __init__(self) -> None:
                self.db = gdb

        class _StubLedger:
            def record_portfolio_event(self, *args: Any, **kwargs: Any) -> None:
                return None

        class _StubDaemon:
            def __init__(self) -> None:
                self.db = db
                self.policy = pol
                self.lease_manager = _StubLM()
                self.ledger = _StubLedger()

            def _current_isolation_tier(self) -> Any:
                from weave.types import IsolationTier

                return IsolationTier.TIER_A_STRICT

            def _publish_event(self, *args: Any, **kwargs: Any) -> None:
                return None

            def _branch_round_live_cost(
                self, branch_id: str, alloc: RoundAllocation | None
            ) -> float:
                rid = alloc.round_id if alloc is not None else None
                eval_cost = sum(
                    float(e.compute_cost)
                    for e in self.db.list_evals(branch_id=branch_id)
                    if rid is None or e.round_id == rid
                )
                lease_cost = sum(
                    float(rec.estimated_cost)
                    for rec in self.lease_manager.db.list_live_leases(
                        lab_id=self.policy.lab_id, branch_id=branch_id
                    )
                )
                return eval_cost + lease_cost

            def _branch_total_cost(self, branch_id: str) -> float:
                return self._branch_round_live_cost(branch_id, None)

        orch.daemon = cast(Any, _StubDaemon())
        total = orch.persist_round_cost_spent("b1", 1)
        assert total == pytest.approx(2.25)
        alloc = db.get_round_allocation(1, "b1")
        assert alloc is not None
        assert alloc.cost_spent == pytest.approx(2.25)
        assert alloc.evals_used == 1

        # Re-allocating same (branch_id, round_id) preserves evals_used and cost_spent
        out = orch._handle_allocate_round(
            {"branch_id": "b1", "round_id": 1, "budget_cap": 12.0, "eval_cap": 4}
        )
        assert out["allocation"]["evals_used"] == 1
        assert out["allocation"]["cost_spent"] == pytest.approx(2.25)
    finally:
        db.close()
        gdb.close()


def test_scorecard_excludes_baseline_decisions_from_research_counts() -> None:
    br = _branch("b1", evals_used=2, cumulative_cost=1.0, best_eval_id=2)
    baseline_ev = EvalReceipt(
        eval_id=1,
        lab_id="sc-lab",
        branch_id=None,
        round_id=None,
        phase="baseline",
        primary_metric="fragment_all.pearson_r",
        higher_is_better=True,
        primary_score=0.80,
        compute_cost=0.0,
    )
    research_evs = [
        _eval(2, "b1", 0.95, round_id=1, compute_cost=0.5),
        _eval(3, "b1", 0.90, round_id=1, compute_cost=0.5),
    ]
    baseline_dec = DecisionRecord(
        decision_id=1,
        lab_id="sc-lab",
        branch_id=None,
        round_id=None,
        action=DecisionAction.KEEP,
        eval_id=1,
        rationale="baseline keep",
    )
    research_decs = [
        _decision(2, "b1", DecisionAction.KEEP, eval_id=2),
        _decision(3, "b1", DecisionAction.DISCARD, eval_id=3),
    ]

    sc = build_portfolio_scorecard(
        policy=_policy(),
        branches=[br],
        allocations=[],
        evals=[baseline_ev, *research_evs],
        decisions=[baseline_dec, *research_decs],
        anchors={"auto_baseline": {"primary_score": 0.80}},
    )
    assert sc["summary"]["total_evals"] == 2
    assert sc["summary"]["keep_count"] == 1
    assert sc["summary"]["pivot_count"] == 0
    assert sc["summary"]["discard_count"] == 1
    assert sc["summary"]["keep_rate"] == pytest.approx(0.5)
    assert sc["branches"][0]["keep_count"] == 1
    assert sc["branches"][0]["discard_count"] == 1
    assert sc["branches"][0]["keep_rate"] == pytest.approx(0.5)



