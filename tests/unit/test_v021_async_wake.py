"""Unit tests for v0.2.1 Improvement #3: periodic async Coordinator wakeups & non-blocking runs."""

from __future__ import annotations

import hashlib
import json
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from weave.agents.base import AgentCapabilities, AgentContext, EventCallback, SessionResult
from weave.cli.client import BrokerClient
from weave.lab.db import LabDB
from weave.lab.engine import CampaignEngine, LabDaemon
from weave.lab.ledger import verify_lab_integrity
from weave.lab.workspace import WorkspaceManager
from weave.paths import LabPaths, atomic_write_text
from weave.sandbox import BwrapSandbox
from weave.tasks.base import PreparedSplitFiles
from weave.types import (
    BranchState,
    CampaignPolicy,
    ExplorationMode,
    IsolationTier,
    PortfolioSchedule,
    canonical_json,
)


def _write_policy(paths: LabPaths, policy: CampaignPolicy) -> None:
    paths.ensure_dirs()
    atomic_write_text(paths.policy_path, policy.model_dump_json(indent=2) + "\n", mode=0o600)
    atomic_write_text(
        paths.policy_sha256_path,
        f"{policy.canonical_sha256()}  policy.json\n",
        mode=0o600,
    )


def _make_minimal_splits(paths: LabPaths) -> PreparedSplitFiles:
    data_dir = paths.lab_home / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    sealed_dir = paths.sealed_dir
    sealed_dir.mkdir(parents=True, exist_ok=True)

    seqs = [
        "ACGTACGTACGTACGTACGT",
        "GGGGCCCCGGGGCCCCGGGG",
        "TTTTAAAATTTTAAAATTTT",
        "GCGCGCGCATATATATGCGC",
    ]
    n = len(seqs)
    row_ids = [f"v{i}" for i in range(n)]
    targets = [float(i) * 0.25 + 0.1 for i in range(n)]

    train_path = data_dir / "train.parquet"
    pd.DataFrame({"row_id": [f"t{i}" for i in range(n)], "seq": seqs, "y": targets}).to_parquet(
        train_path, index=False
    )

    val_labels_path = sealed_dir / "val_labels.parquet"
    pd.DataFrame({"row_id": row_ids, "seq": seqs, "y": targets}).to_parquet(
        val_labels_path, index=False
    )

    perm = np.array([2, 0, 3, 1], dtype=np.int64)
    perm_path = sealed_dir / "val_row_permutation.npy"
    np.save(perm_path, perm)

    perm_ids = [row_ids[int(i)] for i in perm]
    perm_seqs = [seqs[int(i)] for i in perm]
    val_inputs_path = sealed_dir / "val_inputs_unlabeled.parquet"
    pd.DataFrame({"row_id": perm_ids, "seq": perm_seqs}).to_parquet(val_inputs_path, index=False)

    example_sub_path = data_dir / "example_submission.parquet"
    pd.DataFrame({"row_id": perm_ids, "y": [0.0] * n}).to_parquet(example_sub_path, index=False)

    prepared = PreparedSplitFiles(
        task_name="seq2function",
        target_kind="scalar",
        id_column="row_id",
        target_columns=["y"],
        n_train=n,
        n_val=n,
        train_path=train_path,
        val_inputs_path=val_inputs_path,
        val_labels_path=val_labels_path,
        val_permutation_path=perm_path,
        example_submission_path=example_sub_path,
        dataset_sha256="a" * 64,
    )
    atomic_write_text(
        sealed_dir / "prepared_splits.json",
        prepared.model_dump_json(indent=2) + "\n",
        mode=0o600,
    )
    return prepared


def _init_portfolio_lab(paths: LabPaths, policy: CampaignPolicy) -> PreparedSplitFiles:
    _write_policy(paths, policy)
    prepared = _make_minimal_splits(paths)
    db = LabDB(paths.db_path)
    try:
        db.set_meta("prepared_splits", prepared.model_dump(mode="json"))
        ws = WorkspaceManager(paths, lab_id=policy.lab_id, db=db)
        ws.init_greenfield(
            {
                "train.py": "print('starter')\n",
                "predict.py": "print('predict')\n",
            }
        )
    finally:
        db.close()
    return prepared


class _CallbackAgent:
    """Thread-safe stub AgentAdapter invoking a caller-provided callback."""

    def __init__(
        self,
        name: str,
        handler: Callable[[AgentContext, int, threading.Event], SessionResult],
    ) -> None:
        self._name = name
        self._handler = handler
        self._lock = threading.Lock()
        self._calls = 0
        self.interrupted = threading.Event()

    @property
    def name(self) -> str:
        return self._name

    @property
    def capabilities(self) -> AgentCapabilities:
        return AgentCapabilities(
            editable_transcript=False,
            default_session_mode="continuous",
            isolation_tier=IsolationTier.TIER_B_EXTERNAL_OAUTH,
        )

    def run_session(
        self,
        ctx: AgentContext,
        on_event: EventCallback | None = None,
    ) -> SessionResult:
        _ = on_event
        with self._lock:
            self._calls += 1
            call_num = self._calls
        return self._handler(ctx, call_num, self.interrupted)

    def interrupt(self) -> None:
        self.interrupted.set()


def _ok_result(ctx: AgentContext, name: str, text: str = "ok") -> SessionResult:
    return SessionResult(
        adapter_name=name,
        isolation_tier=IsolationTier.TIER_B_EXTERNAL_OAUTH,
        session_mode=ctx.session_mode,
        status="completed",
        turns=1,
        final_text=text,
    )


def _create_branch(
    client: BrokerClient,
    branch_id: str,
    *,
    family: str = "cnn",
    round_id: int = 1,
    budget_cap: float = 1.0,
    eval_cap: int = 1,
) -> dict[str, Any]:
    return client.call(
        "portfolio",
        {
            "action": "create_branch",
            "branch_id": branch_id,
            "display_name": branch_id,
            "architecture_family": family,
            "budget_cap": budget_cap,
            "eval_cap": eval_cap,
            "round_id": round_id,
        },
    )


# ---------------------------------------------------------------------------
# 1. Policy canonical SHA-256 backward compatibility & validation
# ---------------------------------------------------------------------------


def test_policy_coordinator_wake_every_canonical_sha256_and_validation(tmp_path: Path) -> None:
    """`coordinator_wake_every=None` preserves legacy SHA-256; setting it changes SHA-256."""
    base_policy = CampaignPolicy(lab_id="compat-wake")
    assert base_policy.coordinator_wake_every is None
    assert '"coordinator_wake_every"' not in base_policy.canonical_json()

    # Exact byte-for-byte compatibility with pre-v0.2.1 legacy policy payloads
    legacy_dumped = base_policy.model_dump(mode="json")
    for key in (
        "exploration_mode",
        "portfolio_branches",
        "max_parallel_branches",
        "portfolio_branch_specs",
        "portfolio_schedule",
        "coordinator_wake_every",
        "min_evals_before_prune",
        "branch_model_tiers",
        "shared_eda_enabled",
        "eval_limits",
    ):
        legacy_dumped.pop(key, None)
    expected_legacy_sha = hashlib.sha256(
        canonical_json(legacy_dumped).encode("utf-8")
    ).hexdigest()
    assert base_policy.canonical_sha256() == expected_legacy_sha

    # Setting coordinator_wake_every alters canonical JSON & SHA-256
    wake_policy = CampaignPolicy(lab_id="compat-wake", coordinator_wake_every=2)
    assert wake_policy.coordinator_wake_every == 2
    assert '"coordinator_wake_every":2' in wake_policy.canonical_json()
    assert wake_policy.canonical_sha256() != expected_legacy_sha

    # Same guarantee in portfolio async mode
    port_default = CampaignPolicy(
        lab_id="port-wake",
        exploration_mode=ExplorationMode.PORTFOLIO,
        portfolio_branches=4,
        max_parallel_branches=2,
        portfolio_schedule=PortfolioSchedule.ASYNC,
    )
    port_wake = port_default.model_copy(update={"coordinator_wake_every": 2})
    assert '"coordinator_wake_every"' not in port_default.canonical_json()
    assert '"coordinator_wake_every":2' in port_wake.canonical_json()
    assert port_default.canonical_sha256() != port_wake.canonical_sha256()

    # Schema bounds validation (1..64)
    assert CampaignPolicy(lab_id="b1", coordinator_wake_every=1).coordinator_wake_every == 1
    assert CampaignPolicy(lab_id="b64", coordinator_wake_every=64).coordinator_wake_every == 64
    with pytest.raises(ValidationError):
        CampaignPolicy(lab_id="bad0", coordinator_wake_every=0)
    with pytest.raises(ValidationError):
        CampaignPolicy(lab_id="bad65", coordinator_wake_every=65)

    # Runtime override validation in run_research / run_portfolio_research
    paths = LabPaths.for_lab("wval", weave_home=tmp_path / "w")
    _init_portfolio_lab(paths, port_default)
    with LabDaemon(paths, sandbox=BwrapSandbox(use_cgroups=False)) as daemon:
        engine = CampaignEngine(daemon)
        for bad_val in (0, -3, True, False):
            with pytest.raises(ValueError, match="coordinator_wake_every"):
                engine.run_research(
                    "mock",
                    coordinator_adapter=_CallbackAgent(
                        "coord", lambda ctx, _n, _i: _ok_result(ctx, "coord")
                    ),
                    branch_adapter_factory=lambda bid: _CallbackAgent(
                        bid, lambda ctx, _n, _i: _ok_result(ctx, bid)
                    ),
                    coordinator_wake_every=bad_val,
                )


# ---------------------------------------------------------------------------
# 2. Periodic mid-wave Coordinator wakeup on oversubscribed queue
# ---------------------------------------------------------------------------


def test_oversubscribed_queue_wakes_coordinator_mid_wave_when_slots_full(
    tmp_path: Path,
) -> None:
    """5 branches, 2 slots, wake_every=2: Coordinator wakes mid-wave with 2 running + 1 queued."""
    paths = LabPaths.for_lab("ovw", weave_home=tmp_path / "w")
    policy = CampaignPolicy(
        lab_id="ovw",
        primary_metric="y.pearson_r",
        exploration_mode=ExplorationMode.PORTFOLIO,
        portfolio_branches=6,
        max_parallel_branches=2,
        portfolio_schedule=PortfolioSchedule.ASYNC,
        coordinator_wake_every=2,
        max_val_evals=20,
        max_compute_budget=30.0,
        shared_eda_enabled=False,
    )
    _init_portfolio_lab(paths, policy)

    b3_started = threading.Event()
    b4_started = threading.Event()
    release_b3_b4 = threading.Event()
    b5_started = threading.Event()
    coord2_snapshot: dict[str, Any] = {}
    coord_calls: list[int] = []

    def _coord_handler(ctx: AgentContext, call_num: int, _int: threading.Event) -> SessionResult:
        coord_calls.append(call_num)
        assert ctx.broker_sock is not None and ctx.broker_token is not None
        client = BrokerClient(ctx.broker_sock, ctx.broker_token, timeout_s=15.0)
        if call_num == 1:
            for bid in ("b1", "b2", "b3", "b4", "b5"):
                _create_branch(client, bid, round_id=1)
            return _ok_result(ctx, "coord", "r0")

        if call_num == 2:
            # Wait briefly for b3 and b4 workers to enter their run_session callbacks
            assert b3_started.wait(timeout=5.0), "b3 did not start to fill slot 1"
            assert b4_started.wait(timeout=5.0), "b4 did not start to fill slot 2"
            status = client.call("portfolio", {"action": "status"})
            states = {b["branch_id"]: b["state"] for b in status["branches"]}
            coord2_snapshot["states"] = states
            coord2_snapshot["in_flight_env"] = ctx.lab_env.get("WEAVE_IN_FLIGHT_BRANCHES")
            coord2_snapshot["b5_started_yet"] = b5_started.is_set()
            # Release b3 and b4 now that we verified mid-wave full-slot wakeup!
            release_b3_b4.set()
            return _ok_result(ctx, "coord", "mid_wave_review")

        status = client.call("portfolio", {"action": "status"})
        states = {b["branch_id"]: b["state"] for b in status["branches"]}
        if all(states.get(bid) == "round_complete" for bid in ("b1", "b2", "b3", "b4", "b5")):
            client.call("decide", {"action": "stop", "rationale": "all_five_reviewed"})
        return _ok_result(ctx, "coord", "followup")

    def _make_branch(branch_id: str) -> _CallbackAgent:
        def _handler(ctx: AgentContext, _n: int, _int: threading.Event) -> SessionResult:
            if branch_id in {"b1", "b2"}:
                return _ok_result(ctx, branch_id)
            if branch_id == "b3":
                b3_started.set()
                assert release_b3_b4.wait(timeout=10.0), "Coordinator #2 never woke mid-wave!"
                return _ok_result(ctx, branch_id)
            if branch_id == "b4":
                b4_started.set()
                assert release_b3_b4.wait(timeout=10.0), "Coordinator #2 never woke mid-wave!"
                return _ok_result(ctx, branch_id)
            if branch_id == "b5":
                b5_started.set()
                return _ok_result(ctx, branch_id)
            return _ok_result(ctx, branch_id)

        return _CallbackAgent(f"branch_{branch_id}", _handler)

    with LabDaemon(paths, sandbox=BwrapSandbox(use_cgroups=False)) as daemon:
        engine = CampaignEngine(daemon)
        summary = engine.run_research(
            "mock",
            coordinator_adapter=_CallbackAgent("coord", _coord_handler),
            branch_adapter_factory=_make_branch,
            max_parallel_branches=2,
        )

    assert summary.stop_reason == "agent_stop"
    assert len(coord_calls) >= 3
    # CRITICAL PROOF: Coordinator #2 woke right after b1 & b2 completed while BOTH
    # b3 and b4 were actively running AND b5 was still queued in pending state!
    assert coord2_snapshot["in_flight_env"] == "b3,b4"
    assert coord2_snapshot["b5_started_yet"] is False
    assert coord2_snapshot["states"]["b1"] == "round_complete"
    assert coord2_snapshot["states"]["b2"] == "round_complete"
    assert coord2_snapshot["states"]["b3"] == "active"
    assert coord2_snapshot["states"]["b4"] == "active"
    assert coord2_snapshot["states"]["b5"] == "pending"

    _, integrity = verify_lab_integrity(paths)
    assert integrity["policy_ok"] is True
    assert integrity["ledger_ok"] is True


# ---------------------------------------------------------------------------
# 3. Non-blocking concurrent Coordinator does NOT block reaping & refilling
# ---------------------------------------------------------------------------


def test_slow_coordinator_does_not_block_reaping_and_refilling_queued_branches(
    tmp_path: Path,
) -> None:
    """Slow Coordinator mid-turn must not block reaping b_second or running/reaping b_queued."""
    paths = LabPaths.for_lab("nbc", weave_home=tmp_path / "w")
    policy = CampaignPolicy(
        lab_id="nbc",
        primary_metric="y.pearson_r",
        exploration_mode=ExplorationMode.PORTFOLIO,
        portfolio_branches=6,
        max_parallel_branches=2,
        portfolio_schedule=PortfolioSchedule.ASYNC,
        coordinator_wake_every=None,  # overridden via run_research(coordinator_wake_every=1)
        max_val_evals=20,
        max_compute_budget=30.0,
        shared_eda_enabled=False,
    )
    _init_portfolio_lab(paths, policy)

    b_second_started = threading.Event()
    coord2_entered = threading.Event()
    coord2_exited = threading.Event()
    b_queued_ran_while_coord_blocked = threading.Event()
    b_fifth_started_while_coord_blocked = threading.Event()
    release_b_third = threading.Event()
    coord2_observations: dict[str, Any] = {}
    coord_thread_names: list[str] = []

    def _coord_handler(ctx: AgentContext, call_num: int, _int: threading.Event) -> SessionResult:
        coord_thread_names.append(threading.current_thread().name)
        assert ctx.broker_sock is not None and ctx.broker_token is not None
        client = BrokerClient(ctx.broker_sock, ctx.broker_token, timeout_s=15.0)
        if call_num == 1:
            # 5 branches across 2 slots:
            # Slot launch order: (b_first, b_second) -> b_third -> b_queued -> b_fifth
            for bid in ("b_first", "b_second", "b_third", "b_queued", "b_fifth"):
                _create_branch(client, bid, round_id=1)
            return _ok_result(ctx, "coord", "r0")

        if call_num == 2:
            # Entered right after b_first finished (wake_every=1); now block mid-turn!
            # For b_fifth to start, the main loop MUST concurrently:
            #   1. Reap b_second while Coordinator #2 is blocked,
            #   2. Launch b_queued into the freed slot,
            #   3. Reap b_queued after it completes,
            #   4. Launch b_fifth into the freed slot!
            coord2_entered.set()
            assert b_fifth_started_while_coord_blocked.wait(timeout=10.0), (
                "Main loop blocked on slow Coordinator #2: b_queued could not start/complete "
                "and b_fifth could not launch while Coordinator #2 was mid-turn!"
            )
            status = client.call("portfolio", {"action": "status"})
            coord2_observations["states_before_coord2_exit"] = {
                b["branch_id"]: b["state"] for b in status["branches"]
            }
            coord2_exited.set()
            release_b_third.set()
            return _ok_result(ctx, "coord", "slow_turn_done")

        status = client.call("portfolio", {"action": "status"})
        states = {b["branch_id"]: b["state"] for b in status["branches"]}
        if all(
            states.get(bid) == "round_complete"
            for bid in ("b_first", "b_second", "b_third", "b_queued", "b_fifth")
        ):
            client.call("decide", {"action": "stop", "rationale": "all_nonblocking_done"})
        return _ok_result(ctx, "coord", "followup")

    def _make_branch(branch_id: str) -> _CallbackAgent:
        def _handler(ctx: AgentContext, _n: int, _int: threading.Event) -> SessionResult:
            if branch_id == "b_first":
                assert b_second_started.wait(timeout=5.0)
                return _ok_result(ctx, branch_id)
            if branch_id == "b_second":
                b_second_started.set()
                # Wait until Coordinator #2 is definitely blocked mid-turn before finishing
                assert coord2_entered.wait(timeout=5.0), "Coordinator #2 never started"
                return _ok_result(ctx, branch_id)
            if branch_id == "b_third":
                # Occupy slot 1 while slot 2 cycles b_second -> b_queued -> b_fifth
                assert release_b_third.wait(timeout=10.0)
                return _ok_result(ctx, branch_id)
            if branch_id == "b_queued":
                assert coord2_entered.is_set() and not coord2_exited.is_set(), (
                    "b_queued did not run while Coordinator #2 was blocked mid-turn!"
                )
                b_queued_ran_while_coord_blocked.set()
                return _ok_result(ctx, branch_id)
            if branch_id == "b_fifth":
                assert coord2_entered.is_set() and not coord2_exited.is_set(), (
                    "b_fifth did not start while Coordinator #2 was still blocked mid-turn!"
                )
                assert b_queued_ran_while_coord_blocked.is_set()
                b_fifth_started_while_coord_blocked.set()
                return _ok_result(ctx, branch_id)
            return _ok_result(ctx, branch_id)

        return _CallbackAgent(f"branch_{branch_id}", _handler)

    with LabDaemon(paths, sandbox=BwrapSandbox(use_cgroups=False)) as daemon:
        engine = CampaignEngine(daemon)
        summary = engine.run_research(
            "mock",
            coordinator_adapter=_CallbackAgent("coord", _coord_handler),
            branch_adapter_factory=_make_branch,
            max_parallel_branches=2,
            coordinator_wake_every=1,
        )

    assert summary.stop_reason == "agent_stop"
    assert b_queued_ran_while_coord_blocked.is_set()
    assert b_fifth_started_while_coord_blocked.is_set()
    # Coordinator #2 ran on the dedicated weave-async-coord worker thread!
    assert any(name.startswith("weave-async-coord") for name in coord_thread_names[1:])
    # Before Coordinator #2 even exited, BOTH b_second and b_queued were already reaped!
    states_mid = coord2_observations["states_before_coord2_exit"]
    assert states_mid["b_first"] == "round_complete"
    assert states_mid["b_second"] == "round_complete"
    assert states_mid["b_queued"] == "round_complete"
    assert states_mid["b_third"] == "active"

    # Verified evidence file refreshed and ledger verified cleanly
    assert paths.shared_verified_evidence_path().is_file()
    _, integrity = verify_lab_integrity(paths)
    assert integrity["policy_ok"] is True
    assert integrity["ledger_ok"] is True
    slot_completed_ids = [
        json.loads(line)["payload"]["branch_id"]
        for line in paths.ledger_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
        and json.loads(line)["kind"] == "event"
        and json.loads(line)["payload"].get("event") == "portfolio_slot_completed"
    ]
    assert set(slot_completed_ids) == {"b_first", "b_second", "b_third", "b_queued", "b_fifth"}


# ---------------------------------------------------------------------------
# 4. Dirty/pending wake when branch finishes during Coordinator + zero infinite spin
# ---------------------------------------------------------------------------


def test_async_dirty_wake_and_clean_termination_without_infinite_spin(
    tmp_path: Path,
) -> None:
    """Branch finishing during Coordinator wakes once more; no new work terminates cleanly."""
    paths = LabPaths.for_lab("dwk", weave_home=tmp_path / "w")
    policy = CampaignPolicy(
        lab_id="dwk",
        primary_metric="y.pearson_r",
        exploration_mode=ExplorationMode.PORTFOLIO,
        portfolio_branches=3,
        max_parallel_branches=2,
        portfolio_schedule=PortfolioSchedule.ASYNC,
        max_val_evals=10,
        max_compute_budget=20.0,
        shared_eda_enabled=False,
    )
    _init_portfolio_lab(paths, policy)

    b2_started = threading.Event()
    coord2_saw_b2_active = threading.Event()
    b2_completed_in_db = threading.Event()
    coord_calls: list[int] = []
    coord3_saw_b2_complete = [False]

    with LabDaemon(paths, sandbox=BwrapSandbox(use_cgroups=False)) as daemon:

        def _coord_handler(
            ctx: AgentContext, call_num: int, _int: threading.Event
        ) -> SessionResult:
            coord_calls.append(call_num)
            assert ctx.broker_sock is not None and ctx.broker_token is not None
            client = BrokerClient(ctx.broker_sock, ctx.broker_token, timeout_s=15.0)
            if call_num == 1:
                _create_branch(client, "b1", round_id=1)
                _create_branch(client, "b2", round_id=1)
                return _ok_result(ctx, "coord", "r0")

            if call_num == 2:
                # Inspect status BEFORE b2 finishes, then stay inside turn until b2 is reaped!
                status = client.call("portfolio", {"action": "status"})
                by_id = {b["branch_id"]: b for b in status["branches"]}
                assert by_id["b2"]["state"] == "active"
                coord2_saw_b2_active.set()
                assert b2_completed_in_db.wait(timeout=5.0)
                # Poll briefly until main loop has actually reaped b2's future (DB state updated)
                deadline = time.monotonic() + 5.0
                while time.monotonic() < deadline:
                    br2 = daemon.db.get_branch("b2")
                    if br2 is not None and br2.state == BranchState.ROUND_COMPLETE:
                        break
                    time.sleep(0.01)
                # Return WITHOUT allocating any work and WITHOUT calling decide stop!
                return _ok_result(ctx, "coord", "saw_stale_snapshot")

            # Call 3: dirty wake MUST run once so Coordinator sees b2's completion!
            status = client.call("portfolio", {"action": "status"})
            by_id = {b["branch_id"]: b for b in status["branches"]}
            coord3_saw_b2_complete[0] = by_id["b2"]["state"] == "round_complete"
            # Create NO new work and do NOT call decide stop -> must terminate cleanly!
            return _ok_result(ctx, "coord", "no_more_work")

        def _make_branch(branch_id: str) -> _CallbackAgent:
            def _handler(ctx: AgentContext, _n: int, _int: threading.Event) -> SessionResult:
                if branch_id == "b1":
                    assert b2_started.wait(timeout=5.0)
                    return _ok_result(ctx, "b1")
                b2_started.set()
                assert coord2_saw_b2_active.wait(timeout=5.0)
                b2_completed_in_db.set()
                return _ok_result(ctx, "b2")

            return _CallbackAgent(f"branch_{branch_id}", _handler)

        engine = CampaignEngine(daemon)
        summary = engine.run_research(
            "mock",
            coordinator_adapter=_CallbackAgent("coord", _coord_handler),
            branch_adapter_factory=_make_branch,
            max_parallel_branches=2,
        )

    assert summary.stop_reason == "agent_completed"
    assert coord3_saw_b2_complete[0] is True
    # Exactly 3 Coordinator passes: R0, #2 (stale while b2 finished), #3 (dirty wake) -> ZERO spin!
    assert coord_calls == [1, 2, 3]
    _, integrity = verify_lab_integrity(paths)
    assert integrity["policy_ok"] is True
    assert integrity["ledger_ok"] is True


# ---------------------------------------------------------------------------
# 5. agent_stop / max_episodes / branch pruning / coord error during concurrent execution
# ---------------------------------------------------------------------------


def test_async_agent_stop_drains_running_branches_cleanly(tmp_path: Path) -> None:
    """Coordinator `decide stop` mid-wave interrupts and cleanly drains in-flight branches."""
    paths = LabPaths.for_lab("cst", weave_home=tmp_path / "w")
    policy = CampaignPolicy(
        lab_id="cst",
        primary_metric="y.pearson_r",
        exploration_mode=ExplorationMode.PORTFOLIO,
        portfolio_branches=4,
        max_parallel_branches=2,
        portfolio_schedule=PortfolioSchedule.ASYNC,
        coordinator_wake_every=1,
        max_val_evals=10,
        max_compute_budget=20.0,
        shared_eda_enabled=False,
    )
    _init_portfolio_lab(paths, policy)

    b2_started = threading.Event()
    b3_started = threading.Event()
    b2_interrupted = threading.Event()
    b3_interrupted = threading.Event()
    b4_started = threading.Event()

    def _coord_handler(ctx: AgentContext, call_num: int, _int: threading.Event) -> SessionResult:
        assert ctx.broker_sock is not None and ctx.broker_token is not None
        client = BrokerClient(ctx.broker_sock, ctx.broker_token, timeout_s=15.0)
        if call_num == 1:
            for bid in ("b1", "b2", "b3", "b4"):
                _create_branch(client, bid, round_id=1)
            return _ok_result(ctx, "coord", "r0")

        assert b2_started.wait(timeout=5.0)
        assert b3_started.wait(timeout=5.0)
        client.call("decide", {"action": "stop", "rationale": "early_stop_mid_wave"})
        return _ok_result(ctx, "coord", "stopped")

    def _make_branch(branch_id: str) -> _CallbackAgent:
        def _handler(ctx: AgentContext, _n: int, interrupted: threading.Event) -> SessionResult:
            if branch_id == "b1":
                assert b2_started.wait(timeout=5.0)
                return _ok_result(ctx, "b1")
            if branch_id == "b2":
                b2_started.set()
                assert interrupted.wait(timeout=5.0), "b2 not interrupted on agent_stop"
                b2_interrupted.set()
                return _ok_result(ctx, "b2")
            if branch_id == "b3":
                b3_started.set()
                assert interrupted.wait(timeout=5.0), "b3 not interrupted on agent_stop"
                b3_interrupted.set()
                return _ok_result(ctx, "b3")
            b4_started.set()
            return _ok_result(ctx, branch_id)

        return _CallbackAgent(f"branch_{branch_id}", _handler)

    with LabDaemon(paths, sandbox=BwrapSandbox(use_cgroups=False)) as daemon:
        engine = CampaignEngine(daemon)
        summary = engine.run_research(
            "mock",
            coordinator_adapter=_CallbackAgent("coord", _coord_handler),
            branch_adapter_factory=_make_branch,
            max_parallel_branches=2,
        )

    assert summary.stop_reason == "agent_stop"
    assert b2_interrupted.is_set()
    assert b3_interrupted.is_set()
    assert not b4_started.is_set()
    _, integrity = verify_lab_integrity(paths)
    assert integrity["policy_ok"] is True
    assert integrity["ledger_ok"] is True


def test_async_max_episodes_drains_concurrent_coordinator_and_workers(tmp_path: Path) -> None:
    """`max_episodes` stops cleanly while Coordinator and branch workers execute concurrently."""
    paths = LabPaths.for_lab("cme", weave_home=tmp_path / "w")
    policy = CampaignPolicy(
        lab_id="cme",
        primary_metric="y.pearson_r",
        exploration_mode=ExplorationMode.PORTFOLIO,
        portfolio_branches=5,
        max_parallel_branches=2,
        portfolio_schedule=PortfolioSchedule.ASYNC,
        coordinator_wake_every=1,
        max_val_evals=10,
        max_compute_budget=20.0,
        shared_eda_enabled=False,
    )
    _init_portfolio_lab(paths, policy)

    b2_started = threading.Event()
    release_b2 = threading.Event()

    def _coord_handler(ctx: AgentContext, call_num: int, _int: threading.Event) -> SessionResult:
        assert ctx.broker_sock is not None and ctx.broker_token is not None
        client = BrokerClient(ctx.broker_sock, ctx.broker_token, timeout_s=15.0)
        if call_num == 1:
            for bid in ("b1", "b2", "b3", "b4", "b5"):
                _create_branch(client, bid, round_id=1)
        return _ok_result(ctx, "coord")

    def _make_branch(branch_id: str) -> _CallbackAgent:
        def _handler(ctx: AgentContext, _n: int, _int: threading.Event) -> SessionResult:
            if branch_id == "b1":
                assert b2_started.wait(timeout=5.0)
                return _ok_result(ctx, "b1")
            if branch_id == "b2":
                b2_started.set()
                release_b2.wait(timeout=0.15)
                return _ok_result(ctx, "b2")
            release_b2.set()
            return _ok_result(ctx, branch_id)

        return _CallbackAgent(f"branch_{branch_id}", _handler)

    with LabDaemon(paths, sandbox=BwrapSandbox(use_cgroups=False)) as daemon:
        engine = CampaignEngine(daemon)
        summary = engine.run_research(
            "mock",
            coordinator_adapter=_CallbackAgent("coord", _coord_handler),
            branch_adapter_factory=_make_branch,
            max_parallel_branches=2,
            max_episodes=4,
        )

    assert summary.stop_reason == "max_episodes"
    assert summary.episodes_run <= 4
    assert summary.episodes_run >= 3
    _, integrity = verify_lab_integrity(paths)
    assert integrity["policy_ok"] is True
    assert integrity["ledger_ok"] is True


def test_async_prune_branch_while_concurrent_coordinator_runs(tmp_path: Path) -> None:
    """Pruning an active branch while Coordinator runs keeps PRUNED and launches replacement."""
    paths = LabPaths.for_lab("cpr", weave_home=tmp_path / "w")
    policy = CampaignPolicy(
        lab_id="cpr",
        primary_metric="y.pearson_r",
        exploration_mode=ExplorationMode.PORTFOLIO,
        portfolio_branches=5,
        max_parallel_branches=2,
        portfolio_schedule=PortfolioSchedule.ASYNC,
        coordinator_wake_every=1,
        max_val_evals=15,
        max_compute_budget=25.0,
        shared_eda_enabled=False,
    )
    _init_portfolio_lab(paths, policy)

    stalled_started = threading.Event()
    queued_started = threading.Event()
    stalled_interrupted = threading.Event()
    release_queued = threading.Event()
    repl_ran = threading.Event()

    def _coord_handler(ctx: AgentContext, call_num: int, _int: threading.Event) -> SessionResult:
        assert ctx.broker_sock is not None and ctx.broker_token is not None
        client = BrokerClient(ctx.broker_sock, ctx.broker_token, timeout_s=15.0)
        if call_num == 1:
            for bid in ("b_fast", "b_stalled", "b_queued"):
                _create_branch(client, bid, round_id=1)
            return _ok_result(ctx, "coord", "r0")

        if call_num == 2:
            assert stalled_started.wait(timeout=5.0)
            assert queued_started.wait(timeout=5.0)
            # Prune b_stalled while b_queued is also running and Coordinator #2 is mid-turn!
            prune_res = client.call(
                "portfolio",
                {
                    "action": "prune_branch",
                    "branch_id": "b_stalled",
                    "rationale": "pruned_mid_wave",
                },
            )
            assert prune_res["ok"] is True
            assert stalled_interrupted.wait(timeout=5.0), "b_stalled was not interrupted!"
            _create_branch(client, "b_repl", family="unet", round_id=2)
            release_queued.set()
            return _ok_result(ctx, "coord", "pruned_and_created_repl")

        status = client.call("portfolio", {"action": "status"})
        by_id = {b["branch_id"]: b for b in status["branches"]}
        if (
            by_id.get("b_queued", {}).get("state") == "round_complete"
            and by_id.get("b_repl", {}).get("state") == "round_complete"
        ):
            client.call("decide", {"action": "stop", "rationale": "prune_and_repl_done"})
        return _ok_result(ctx, "coord", "wait")

    def _make_branch(branch_id: str) -> _CallbackAgent:
        def _handler(ctx: AgentContext, _n: int, interrupted: threading.Event) -> SessionResult:
            if branch_id == "b_fast":
                assert stalled_started.wait(timeout=5.0)
                return _ok_result(ctx, "b_fast")
            if branch_id == "b_stalled":
                stalled_started.set()
                assert interrupted.wait(timeout=5.0)
                stalled_interrupted.set()
                raise RuntimeError("branch pruned mid-wave")
            if branch_id == "b_queued":
                queued_started.set()
                assert release_queued.wait(timeout=5.0)
                return _ok_result(ctx, "b_queued")
            if branch_id == "b_repl":
                repl_ran.set()
                return _ok_result(ctx, "b_repl")
            return _ok_result(ctx, branch_id)

        return _CallbackAgent(f"branch_{branch_id}", _handler)

    with LabDaemon(paths, sandbox=BwrapSandbox(use_cgroups=False)) as daemon:
        engine = CampaignEngine(daemon)
        summary = engine.run_research(
            "mock",
            coordinator_adapter=_CallbackAgent("coord", _coord_handler),
            branch_adapter_factory=_make_branch,
            max_parallel_branches=2,
        )
        stalled_rec = daemon.db.get_branch("b_stalled")
        queued_rec = daemon.db.get_branch("b_queued")
        repl_rec = daemon.db.get_branch("b_repl")
        assert stalled_rec is not None and stalled_rec.state == BranchState.PRUNED
        assert queued_rec is not None and queued_rec.state == BranchState.COMPLETED
        assert repl_rec is not None and repl_rec.state == BranchState.COMPLETED

    assert summary.stop_reason == "agent_stop"
    assert stalled_interrupted.is_set()
    assert repl_ran.is_set()
    _, integrity = verify_lab_integrity(paths)
    assert integrity["policy_ok"] is True
    assert integrity["ledger_ok"] is True


def test_async_coordinator_error_drains_in_flight_branches_cleanly(tmp_path: Path) -> None:
    """Coordinator returning status='error' interrupts and drains running branches cleanly."""
    paths = LabPaths.for_lab("cer", weave_home=tmp_path / "w")
    policy = CampaignPolicy(
        lab_id="cer",
        primary_metric="y.pearson_r",
        exploration_mode=ExplorationMode.PORTFOLIO,
        portfolio_branches=3,
        max_parallel_branches=2,
        portfolio_schedule=PortfolioSchedule.ASYNC,
        coordinator_wake_every=1,
        max_val_evals=10,
        max_compute_budget=20.0,
        shared_eda_enabled=False,
    )
    _init_portfolio_lab(paths, policy)

    b2_started = threading.Event()
    b2_interrupted = threading.Event()

    def _coord_handler(ctx: AgentContext, call_num: int, _int: threading.Event) -> SessionResult:
        assert ctx.broker_sock is not None and ctx.broker_token is not None
        client = BrokerClient(ctx.broker_sock, ctx.broker_token, timeout_s=15.0)
        if call_num == 1:
            _create_branch(client, "b1", round_id=1)
            _create_branch(client, "b2", round_id=1)
            return _ok_result(ctx, "coord", "r0")
        return SessionResult(
            adapter_name="coord",
            isolation_tier=IsolationTier.TIER_B_EXTERNAL_OAUTH,
            session_mode=ctx.session_mode,
            status="error",
            turns=1,
            error="simulated coordinator failure",
        )

    def _make_branch(branch_id: str) -> _CallbackAgent:
        def _handler(ctx: AgentContext, _n: int, interrupted: threading.Event) -> SessionResult:
            if branch_id == "b1":
                assert b2_started.wait(timeout=5.0)
                return _ok_result(ctx, "b1")
            b2_started.set()
            assert interrupted.wait(timeout=5.0), "b2 was not interrupted on coordinator error"
            b2_interrupted.set()
            return _ok_result(ctx, "b2")

        return _CallbackAgent(f"branch_{branch_id}", _handler)

    with LabDaemon(paths, sandbox=BwrapSandbox(use_cgroups=False)) as daemon:
        engine = CampaignEngine(daemon)
        summary = engine.run_research(
            "mock",
            coordinator_adapter=_CallbackAgent("coord", _coord_handler),
            branch_adapter_factory=_make_branch,
            max_parallel_branches=2,
        )

    assert summary.stop_reason == "error"
    assert summary.error == "simulated coordinator failure"
    assert b2_interrupted.is_set()
    _, integrity = verify_lab_integrity(paths)
    assert integrity["policy_ok"] is True
    assert integrity["ledger_ok"] is True


def test_sync_mode_untouched_when_coordinator_wake_every_configured(tmp_path: Path) -> None:
    """Sync schedule keeps round barriers 100% untouched even if `coordinator_wake_every` is set."""
    paths = LabPaths.for_lab("syn", weave_home=tmp_path / "w")
    policy = CampaignPolicy(
        lab_id="syn",
        primary_metric="y.pearson_r",
        exploration_mode=ExplorationMode.PORTFOLIO,
        portfolio_branches=3,
        max_parallel_branches=2,
        portfolio_schedule=PortfolioSchedule.SYNC,
        coordinator_wake_every=1,
        max_val_evals=10,
        max_compute_budget=20.0,
        shared_eda_enabled=False,
    )
    _init_portfolio_lab(paths, policy)

    slow_done = threading.Event()
    coord2_saw_slow_done = [False]

    def _coord_handler(ctx: AgentContext, call_num: int, _int: threading.Event) -> SessionResult:
        assert ctx.broker_sock is not None and ctx.broker_token is not None
        client = BrokerClient(ctx.broker_sock, ctx.broker_token, timeout_s=15.0)
        if call_num == 1:
            _create_branch(client, "b_fast", round_id=1)
            _create_branch(client, "b_slow", round_id=1)
            return _ok_result(ctx, "coord", "r0")
        coord2_saw_slow_done[0] = slow_done.is_set()
        client.call("decide", {"action": "stop", "rationale": "sync_barrier_verified"})
        return _ok_result(ctx, "coord", "r1_barrier")

    def _make_branch(branch_id: str) -> _CallbackAgent:
        def _handler(ctx: AgentContext, _n: int, _int: threading.Event) -> SessionResult:
            if branch_id == "b_slow":
                time.sleep(0.15)
                slow_done.set()
            return _ok_result(ctx, branch_id)

        return _CallbackAgent(f"branch_{branch_id}", _handler)

    with LabDaemon(paths, sandbox=BwrapSandbox(use_cgroups=False)) as daemon:
        engine = CampaignEngine(daemon)
        summary = engine.run_research(
            "mock",
            coordinator_adapter=_CallbackAgent("coord", _coord_handler),
            branch_adapter_factory=_make_branch,
            max_parallel_branches=2,
        )

    assert summary.stop_reason == "agent_stop"
    assert coord2_saw_slow_done[0] is True


def test_dirty_slot_wake_fires_after_partial_coordinator_allocation(tmp_path: Path) -> None:
    """When a branch finishes mid-turn and Coordinator fills only 1 of 2 slots, wake again."""
    paths = LabPaths.for_lab("dirty-partial", weave_home=tmp_path / "w")
    policy = CampaignPolicy(
        lab_id="dirty-partial",
        primary_metric="y.pearson_r",
        exploration_mode=ExplorationMode.PORTFOLIO,
        portfolio_branches=4,
        max_parallel_branches=2,
        portfolio_schedule=PortfolioSchedule.ASYNC,
        max_val_evals=10,
        max_compute_budget=20.0,
        shared_eda_enabled=False,
    )
    _init_portfolio_lab(paths, policy)

    coord2_started = threading.Event()
    b2_done_during_coord2 = threading.Event()
    coord3_woke_while_b3_running = threading.Event()
    b3_started = threading.Event()
    b3_release = threading.Event()
    coord_calls: list[int] = []

    def _coord_handler(ctx: AgentContext, call_num: int, _int: threading.Event) -> SessionResult:
        assert ctx.broker_sock is not None and ctx.broker_token is not None
        client = BrokerClient(ctx.broker_sock, ctx.broker_token, timeout_s=15.0)
        coord_calls.append(call_num)
        if call_num == 1:
            _create_branch(client, "b1", round_id=1)
            _create_branch(client, "b2", round_id=1)
            return _ok_result(ctx, "coord", "r0")
        if call_num == 2:
            # Woken when b1 finished (slot 1 free, b2 still running).
            # Hold until b2 ALSO finishes mid-turn, then allocate ONLY ONE branch (b3) so
            # submitted==1 and len(in_flight)==1 < eff_parallel==2.
            coord2_started.set()
            assert b2_done_during_coord2.wait(timeout=10.0)
            _create_branch(client, "b3", round_id=2)
            return _ok_result(ctx, "coord", "r1_partial")
        # call_num == 3 MUST fire immediately via dirty_slot_wake even while b3 is still held!
        if b3_started.is_set() or not b3_release.is_set():
            coord3_woke_while_b3_running.set()
            b3_release.set()
        client.call("decide", {"action": "stop", "rationale": "partial_dirty_wake_verified"})
        return _ok_result(ctx, "coord", "r2_stop")

    def _make_branch(branch_id: str) -> _CallbackAgent:
        def _handler(ctx: AgentContext, _n: int, _int: threading.Event) -> SessionResult:
            if branch_id == "b1":
                return _ok_result(ctx, branch_id)
            if branch_id == "b2":
                assert coord2_started.wait(timeout=10.0)
                b2_done_during_coord2.set()
                return _ok_result(ctx, branch_id)
            if branch_id == "b3":
                b3_started.set()
                assert b3_release.wait(timeout=10.0), (
                    "Slot 2 starved: dirty_slot_wake did not fire after partial allocation"
                )
                return _ok_result(ctx, branch_id)
            return _ok_result(ctx, branch_id)

        return _CallbackAgent(f"branch_{branch_id}", _handler)

    with LabDaemon(paths, sandbox=BwrapSandbox(use_cgroups=False)) as daemon:
        engine = CampaignEngine(daemon)
        summary = engine.run_research(
            "mock",
            coordinator_adapter=_CallbackAgent("coord", _coord_handler),
            branch_adapter_factory=_make_branch,
            max_parallel_branches=2,
        )

    assert summary.stop_reason == "agent_stop"
    assert coord3_woke_while_b3_running.is_set()
    assert len(coord_calls) >= 3


def test_concurrent_mixed_tier_coordinator_and_branch_preserve_isolation_tiers(
    tmp_path: Path,
) -> None:
    """Tier B Coordinator running concurrently with Tier A branch must not clobber branch tier."""
    paths = LabPaths.for_lab("mixed-tier", weave_home=tmp_path / "w")
    policy = CampaignPolicy(
        lab_id="mixed-tier",
        primary_metric="y.pearson_r",
        exploration_mode=ExplorationMode.PORTFOLIO,
        portfolio_branches=2,
        max_parallel_branches=2,
        portfolio_schedule=PortfolioSchedule.ASYNC,
        coordinator_wake_every=1,
        max_val_evals=10,
        max_compute_budget=20.0,
        shared_eda_enabled=False,
    )
    _init_portfolio_lab(paths, policy)

    coord2_active = threading.Event()
    b2_checked = threading.Event()
    seen_tiers: dict[str, str] = {}

    def _coord_handler(ctx: AgentContext, call_num: int, _int: threading.Event) -> SessionResult:
        assert ctx.broker_sock is not None and ctx.broker_token is not None
        client = BrokerClient(ctx.broker_sock, ctx.broker_token, timeout_s=15.0)
        st = client.call("status", {})
        seen_tiers[f"coord_{call_num}"] = str(st["isolation_tier"])
        if call_num == 1:
            _create_branch(client, "b1", round_id=1)
            _create_branch(client, "b2", round_id=1)
            return _ok_result(ctx, "coord", "r0")
        if call_num == 2:
            coord2_active.set()
            assert b2_checked.wait(timeout=10.0)
            return _ok_result(ctx, "coord", "r1")
        client.call("decide", {"action": "stop", "rationale": "done"})
        return _ok_result(ctx, "coord", "r2")

    class _TierACallbackAgent(_CallbackAgent):
        @property
        def capabilities(self) -> AgentCapabilities:
            return AgentCapabilities(
                editable_transcript=False,
                default_session_mode="continuous",
                isolation_tier=IsolationTier.TIER_A_STRICT,
            )

    def _make_branch(branch_id: str) -> _CallbackAgent:
        def _handler(ctx: AgentContext, _n: int, _int: threading.Event) -> SessionResult:
            assert ctx.broker_sock is not None and ctx.broker_token is not None
            client = BrokerClient(ctx.broker_sock, ctx.broker_token, timeout_s=15.0)
            if branch_id == "b2":
                assert coord2_active.wait(timeout=10.0)
                st = client.call("status", {})
                seen_tiers["b2_during_coord2"] = str(st["isolation_tier"])
                client.call("decide", {"action": "discard", "rationale": "tier check"})
                b2_checked.set()
            return _ok_result(ctx, branch_id)

        return _TierACallbackAgent(f"branch_{branch_id}", _handler)

    tier_b_coord = _CallbackAgent("coord", _coord_handler)

    with LabDaemon(paths, sandbox=BwrapSandbox(use_cgroups=False)) as daemon:
        engine = CampaignEngine(daemon)
        summary = engine.run_research(
            "mock",
            coordinator_adapter=tier_b_coord,
            branch_adapter_factory=_make_branch,
            max_parallel_branches=2,
        )

    assert summary.stop_reason in ("agent_stop", "agent_completed")
    assert seen_tiers["coord_1"] == IsolationTier.TIER_B_EXTERNAL_OAUTH.value
    assert seen_tiers["coord_2"] == IsolationTier.TIER_B_EXTERNAL_OAUTH.value
    assert seen_tiers["b2_during_coord2"] == IsolationTier.TIER_A_STRICT.value
    # Verify branch b2's ledger decision kept Tier A despite Tier B Coordinator running alongside!
    entries = [
        json.loads(line)
        for line in paths.ledger_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    b2_decisions = [
        e
        for e in entries
        if e.get("kind") == "decision" and e.get("payload", {}).get("branch_id") == "b2"
    ]
    assert b2_decisions and b2_decisions[-1]["isolation_tier"] == IsolationTier.TIER_A_STRICT.value
