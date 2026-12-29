"""Unit tests for Addition 3 (multi-parent crossover) and Addition 4 (async portfolio scheduler)."""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
import pytest

import weave.lab.portfolio as portfolio_mod
from weave.agents.base import AgentCapabilities, AgentContext, EventCallback, SessionResult
from weave.cli.client import BrokerClient, BrokerClientError
from weave.lab.db import LabDB
from weave.lab.engine import CampaignEngine, LabDaemon
from weave.lab.ledger import verify_lab_integrity
from weave.lab.portfolio import (
    MAX_SECONDARY_PARENTS,
    PortfolioError,
    PortfolioOrchestrator,
)
from weave.lab.workspace import WorkspaceManager
from weave.paths import LabPaths, atomic_write_text
from weave.sandbox import BwrapSandbox
from weave.tasks.base import PreparedSplitFiles
from weave.types import (
    BranchState,
    CampaignPolicy,
    DecisionAction,
    EvalReceipt,
    ExplorationMode,
    FeedbackMode,
    IsolationTier,
    PortfolioSchedule,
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


def _init_portfolio_lab(
    paths: LabPaths,
    policy: CampaignPolicy,
) -> PreparedSplitFiles:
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
        *,
        on_interrupt: Callable[[], None] | None = None,
    ) -> None:
        self._name = name
        self._handler = handler
        self._on_interrupt = on_interrupt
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
        if self._on_interrupt is not None:
            self._on_interrupt()


def _ok_result(ctx: AgentContext, name: str, text: str = "ok") -> SessionResult:
    return SessionResult(
        adapter_name=name,
        isolation_tier=IsolationTier.TIER_B_EXTERNAL_OAUTH,
        session_mode=ctx.session_mode,
        status="completed",
        turns=1,
        final_text=text,
    )


def _commit_branch_marker(daemon: LabDaemon, branch_id: str, marker: str) -> str:
    ws = daemon.workspace.for_branch(branch_id)
    (ws.worktree_dir / f"{marker}.txt").write_text(f"{marker}\n", encoding="utf-8")
    rec = ws.apply_decision(
        DecisionAction.KEEP,
        f"commit {marker}",
        branch_id=branch_id,
        round_id=1,
    )
    assert rec.git_commit is not None
    daemon.db.update_branch_state(branch_id, BranchState.ROUND_COMPLETE, head_commit=rec.git_commit)
    return rec.git_commit


# ---------------------------------------------------------------------------
# Addition 3: Multi-Parent Crossover Branch Creation & Staging
# ---------------------------------------------------------------------------


def test_crossover_create_branch_secondary_parents_and_parents_shorthand(
    tmp_path: Path,
) -> None:
    """Create crossover branches via secondary_parent_ids (list/CSV) and parents shorthand."""
    paths = LabPaths.for_lab("xover-create", weave_home=tmp_path / ".weave")
    policy = CampaignPolicy(
        lab_id="xover-create",
        primary_metric="y.pearson_r",
        exploration_mode=ExplorationMode.PORTFOLIO,
        portfolio_branches=6,
        max_parallel_branches=2,
        max_val_evals=20,
        max_compute_budget=50.0,
    )
    _init_portfolio_lab(paths, policy)

    with LabDaemon(paths, sandbox=BwrapSandbox(use_cgroups=False)) as daemon:
        orch = PortfolioOrchestrator(daemon)
        orch._handle_create_branch(
            {
                "branch_id": "b1_cnn",
                "display_name": "Dilated CNN",
                "architecture_family": "cnn",
                "budget_cap": 2.0,
                "eval_cap": 1,
                "round_id": 1,
            }
        )
        orch._handle_create_branch(
            {
                "branch_id": "b2_unet",
                "display_name": "Residual U-Net",
                "architecture_family": "unet",
                "budget_cap": 2.0,
                "eval_cap": 1,
                "round_id": 1,
            }
        )
        orch._handle_create_branch(
            {
                "branch_id": "b3_ssm",
                "display_name": "Bidirectional SSM",
                "architecture_family": "ssm",
                "budget_cap": 2.0,
                "eval_cap": 1,
                "round_id": 1,
            }
        )

        b1_head = _commit_branch_marker(daemon, "b1_cnn", "b1_feature")
        b2_head = _commit_branch_marker(daemon, "b2_unet", "b2_feature")
        b3_rec = daemon.db.get_branch("b3_ssm")
        assert b3_rec is not None and b3_rec.head_commit is not None
        b3_head = b3_rec.head_commit

        # 1. Explicit parent_branch_id + CSV secondary_parent_ids with duplicate deduped
        res_csv = orch._handle_create_branch(
            {
                "branch_id": "b_xover_csv",
                "display_name": "CNN+UNet+SSM CSV",
                "architecture_family": "hybrid_cnn_unet_ssm",
                "parent_branch_id": "b1_cnn",
                "secondary_parent_ids": "b2_unet, b3_ssm, b2_unet",
                "budget_cap": 2.0,
                "eval_cap": 1,
                "round_id": 2,
            }
        )
        assert res_csv["ok"] is True
        rec_csv = daemon.db.get_branch("b_xover_csv")
        assert rec_csv is not None
        assert rec_csv.parent_branch_id == "b1_cnn"
        assert rec_csv.parent_commit == b1_head
        assert rec_csv.base_commit == b1_head
        assert rec_csv.secondary_parent_ids == ["b2_unet", "b3_ssm"]
        assert rec_csv.secondary_parent_commits == {"b2_unet": b2_head, "b3_ssm": b3_head}
        # Primary parent file inherited in worktree
        assert (Path(res_csv["worktree_dir"]) / "b1_feature.txt").is_file()

        # 2. Shorthand `parents` as list: first -> parent_branch_id, rest -> secondary_parent_ids
        res_parents_list = orch._handle_create_branch(
            {
                "branch_id": "b_xover_list",
                "display_name": "UNet+CNN List",
                "architecture_family": "hybrid_unet_cnn",
                "parents": ["b2_unet", "b1_cnn", "b3_ssm"],
                "budget_cap": 2.0,
                "eval_cap": 1,
                "round_id": 2,
            }
        )
        assert res_parents_list["ok"] is True
        rec_list = daemon.db.get_branch("b_xover_list")
        assert rec_list is not None
        assert rec_list.parent_branch_id == "b2_unet"
        assert rec_list.parent_commit == b2_head
        assert rec_list.secondary_parent_ids == ["b1_cnn", "b3_ssm"]
        assert rec_list.secondary_parent_commits == {"b1_cnn": b1_head, "b3_ssm": b3_head}
        assert (Path(res_parents_list["worktree_dir"]) / "b2_feature.txt").is_file()

        # 3. Shorthand `parents` as CSV string
        res_parents_csv = orch._handle_create_branch(
            {
                "branch_id": "b_xover_pcsv",
                "display_name": "CNN+SSM CSV",
                "architecture_family": "hybrid_cnn_ssm",
                "parents": "b1_cnn, b3_ssm",
                "budget_cap": 2.0,
                "eval_cap": 1,
                "round_id": 2,
            }
        )
        assert res_parents_csv["ok"] is True
        rec_pcsv = daemon.db.get_branch("b_xover_pcsv")
        assert rec_pcsv is not None
        assert rec_pcsv.parent_branch_id == "b1_cnn"
        assert rec_pcsv.secondary_parent_ids == ["b3_ssm"]
        assert rec_pcsv.secondary_parent_commits == {"b3_ssm": b3_head}

        # 4. Status RPC payload includes secondary_parent_ids and secondary_parent_commits
        status = orch.portfolio_status_payload()
        by_id = {b["branch_id"]: b for b in status["branches"]}
        assert by_id["b_xover_csv"]["secondary_parent_ids"] == ["b2_unet", "b3_ssm"]
        assert by_id["b_xover_csv"]["secondary_parent_commits"] == {
            "b2_unet": b2_head,
            "b3_ssm": b3_head,
        }

    # 5. Ledger records secondary_parent_ids & secondary_parent_commits and verifies cleanly
    _, integrity = verify_lab_integrity(paths)
    assert integrity["policy_ok"] is True
    assert integrity["ledger_ok"] is True
    created_events = [
        json.loads(line)["payload"]
        for line in paths.ledger_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
        and json.loads(line)["kind"] == "event"
        and json.loads(line)["payload"].get("event") == "portfolio_branch_created"
    ]
    xover_ev = next(e for e in created_events if e["branch_id"] == "b_xover_csv")
    assert xover_ev["secondary_parent_ids"] == ["b2_unet", "b3_ssm"]
    assert xover_ev["secondary_parent_commits"] == {"b2_unet": b2_head, "b3_ssm": b3_head}


def test_crossover_create_branch_validation_guards(tmp_path: Path) -> None:
    """Reject unknown, self-ref, primary-duplicate, >4, malformed, or conflicting parents."""
    paths = LabPaths.for_lab("xover-val", weave_home=tmp_path / ".weave")
    policy = CampaignPolicy(
        lab_id="xover-val",
        primary_metric="y.pearson_r",
        exploration_mode=ExplorationMode.PORTFOLIO,
        portfolio_branches=10,
        max_parallel_branches=2,
        max_val_evals=30,
        max_compute_budget=50.0,
    )
    _init_portfolio_lab(paths, policy)

    with LabDaemon(paths, sandbox=BwrapSandbox(use_cgroups=False)) as daemon:
        orch = PortfolioOrchestrator(daemon)
        for idx in range(1, 7):
            orch._handle_create_branch(
                {
                    "branch_id": f"p{idx}",
                    "architecture_family": f"fam_{idx}",
                    "budget_cap": 1.0,
                    "eval_cap": 1,
                    "round_id": 1,
                }
            )

        # 1. Unknown secondary parent
        with pytest.raises(PortfolioError, match="Unknown secondary_parent_id"):
            orch._handle_create_branch(
                {
                    "branch_id": "bad_unknown",
                    "architecture_family": "hybrid",
                    "parent_branch_id": "p1",
                    "secondary_parent_ids": ["ghost_branch"],
                    "budget_cap": 1.0,
                    "eval_cap": 1,
                    "round_id": 2,
                }
            )
        assert not paths.branch_worktree_dir("bad_unknown").exists()

        # 2. Self-reference via secondary_parent_ids and via parents shorthand
        with pytest.raises(PortfolioError, match="cannot reference itself"):
            orch._handle_create_branch(
                {
                    "branch_id": "bad_self",
                    "architecture_family": "hybrid",
                    "parent_branch_id": "p1",
                    "secondary_parent_ids": ["bad_self"],
                    "budget_cap": 1.0,
                    "eval_cap": 1,
                    "round_id": 2,
                }
            )
        with pytest.raises(PortfolioError, match="cannot reference itself"):
            orch._handle_create_branch(
                {
                    "branch_id": "bad_self2",
                    "architecture_family": "hybrid",
                    "parents": ["bad_self2", "p1"],
                    "budget_cap": 1.0,
                    "eval_cap": 1,
                    "round_id": 2,
                }
            )

        # 3. Duplicate of primary parent_branch_id (explicit and via parents shorthand)
        with pytest.raises(PortfolioError, match="duplicate primary parent_branch_id"):
            orch._handle_create_branch(
                {
                    "branch_id": "bad_dup_primary",
                    "architecture_family": "hybrid",
                    "parent_branch_id": "p1",
                    "secondary_parent_ids": ["p1"],
                    "budget_cap": 1.0,
                    "eval_cap": 1,
                    "round_id": 2,
                }
            )
        with pytest.raises(PortfolioError, match="duplicate primary parent_branch_id"):
            orch._handle_create_branch(
                {
                    "branch_id": "bad_dup_parents",
                    "architecture_family": "hybrid",
                    "parents": ["p1", "p2", "p1"],
                    "budget_cap": 1.0,
                    "eval_cap": 1,
                    "round_id": 2,
                }
            )

        # 4. > MAX_SECONDARY_PARENTS (5 secondary parents rejected; 4 allowed!)
        assert MAX_SECONDARY_PARENTS == 4
        with pytest.raises(PortfolioError, match="At most 4 secondary parents"):
            orch._handle_create_branch(
                {
                    "branch_id": "bad_too_many",
                    "architecture_family": "hybrid",
                    "parent_branch_id": "p1",
                    "secondary_parent_ids": ["p2", "p3", "p4", "p5", "p6"],
                    "budget_cap": 1.0,
                    "eval_cap": 1,
                    "round_id": 2,
                }
            )
        ok_four = orch._handle_create_branch(
            {
                "branch_id": "ok_four_sec",
                "architecture_family": "hybrid",
                "parent_branch_id": "p1",
                "secondary_parent_ids": ["p2", "p3", "p4", "p5"],
                "budget_cap": 1.0,
                "eval_cap": 1,
                "round_id": 2,
            }
        )
        assert ok_four["ok"] is True
        rec_four = daemon.db.get_branch("ok_four_sec")
        assert rec_four is not None and len(rec_four.secondary_parent_ids) == 4

        # 5. Path traversal / invalid branch ID rejected by validate_branch_id
        with pytest.raises(ValueError, match="Invalid branch_id"):
            orch._handle_create_branch(
                {
                    "branch_id": "bad_invalid_id",
                    "architecture_family": "hybrid",
                    "secondary_parent_ids": ["../escape"],
                    "budget_cap": 1.0,
                    "eval_cap": 1,
                    "round_id": 2,
                }
            )

        # 6. Malformed empty CSV segment & conflicting parents + parent_branch_id
        with pytest.raises(PortfolioError, match="empty entry"):
            orch._handle_create_branch(
                {
                    "branch_id": "bad_csv",
                    "architecture_family": "hybrid",
                    "secondary_parent_ids": "p1,,p2",
                    "budget_cap": 1.0,
                    "eval_cap": 1,
                    "round_id": 2,
                }
            )
        with pytest.raises(PortfolioError, match="not both"):
            orch._handle_create_branch(
                {
                    "branch_id": "bad_both",
                    "architecture_family": "hybrid",
                    "parent_branch_id": "p1",
                    "parents": ["p1", "p2"],
                    "budget_cap": 1.0,
                    "eval_cap": 1,
                    "round_id": 2,
                }
            )


def test_crossover_branch_round_stages_parent_code_dirs_and_cleans_up(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_run_branch_round calls _snapshot_parent_code_dirs, forwards dirs, and cleans up."""
    paths = LabPaths.for_lab("xover-stage", weave_home=tmp_path / ".weave")
    policy = CampaignPolicy(
        lab_id="xover-stage",
        primary_metric="y.pearson_r",
        exploration_mode=ExplorationMode.PORTFOLIO,
        portfolio_branches=4,
        max_parallel_branches=2,
        max_val_evals=10,
        max_compute_budget=20.0,
    )
    _init_portfolio_lab(paths, policy)

    with LabDaemon(paths, sandbox=BwrapSandbox(use_cgroups=False)) as daemon:
        engine = CampaignEngine(daemon)
        orch = PortfolioOrchestrator(daemon, engine)
        orch._handle_create_branch(
            {
                "branch_id": "p1",
                "architecture_family": "cnn",
                "budget_cap": 1.0,
                "eval_cap": 1,
                "round_id": 1,
            }
        )
        orch._handle_create_branch(
            {
                "branch_id": "p2",
                "architecture_family": "unet",
                "budget_cap": 1.0,
                "eval_cap": 1,
                "round_id": 1,
            }
        )
        orch._handle_create_branch(
            {
                "branch_id": "b_cross",
                "architecture_family": "hybrid",
                "parents": ["p1", "p2"],
                "budget_cap": 1.0,
                "eval_cap": 1,
                "round_id": 2,
            }
        )

        created_roots: list[Path] = []
        observed_overrides: list[dict[str, Any]] = []
        snap_calls: list[dict[str, str]] = []

        def _fake_snapshot_parent_code_dirs(
            parent_commits: dict[str, str],
        ) -> tuple[dict[str, Path], Path]:
            snap_calls.append(dict(parent_commits))
            root = paths.scratch_dir / f"parent_code_test_{len(created_roots)}"
            staged: dict[str, Path] = {}
            for sid in parent_commits:
                pdir = root / sid
                pdir.mkdir(parents=True, exist_ok=True)
                (pdir / "train.py").write_text(f"# snapshot of {sid}\n", encoding="utf-8")
                staged[sid] = pdir
            created_roots.append(root)
            return staged, root

        monkeypatch.setattr(
            daemon, "_snapshot_parent_code_dirs", _fake_snapshot_parent_code_dirs, raising=False
        )

        orig_build_ctx = engine._build_agent_context

        def _spy_build_ctx(**kwargs: Any) -> AgentContext:
            observed_overrides.append(dict(kwargs.get("context_overrides") or {}))
            return orig_build_ctx(**kwargs)

        monkeypatch.setattr(engine, "_build_agent_context", _spy_build_ctx)

        br = daemon.db.get_branch("b_cross")
        al = daemon.db.get_round_allocation(2, "b_cross")
        assert br is not None and al is not None

        def _ok_branch(ctx: AgentContext, _n: int, _int: threading.Event) -> SessionResult:
            # Staged directory MUST exist during the branch session.
            assert len(created_roots) == 1 and created_roots[0].is_dir()
            return _ok_result(ctx, "ok_branch")

        orch._run_branch_round(
            round_id=2,
            branch=br,
            alloc=al,
            adapter_name="ok_branch",
            session_mode="continuous",
            adapter=_CallbackAgent("ok_branch", _ok_branch),
            branch_adapter_factory=None,
            alloc_episode_id=lambda: 1,
            record_result=lambda _r: None,
            context_overrides={},
        )

        assert len(snap_calls) == 1
        assert list(snap_calls[0].keys()) == ["p2"]
        assert "parent_code_dirs" in observed_overrides[0]
        assert set(observed_overrides[0]["parent_code_dirs"].keys()) == {"p2"}
        # Staged root MUST be cleaned up after _run_branch_round finishes!
        assert not created_roots[0].exists()

        # Also verify cleanup happens even when the branch session raises an exception!
        orch._handle_allocate_round(
            {
                "branch_id": "b_cross",
                "round_id": 3,
                "budget_cap": 1.0,
                "eval_cap": 1,
            }
        )
        al3 = daemon.db.get_round_allocation(3, "b_cross")
        assert al3 is not None

        def _boom_branch(_ctx: AgentContext, _n: int, _int: threading.Event) -> SessionResult:
            assert len(created_roots) == 2 and created_roots[1].is_dir()
            raise RuntimeError("simulated worker crash")

        with pytest.raises(RuntimeError, match="simulated worker crash"):
            orch._run_branch_round(
                round_id=3,
                branch=br,
                alloc=al3,
                adapter_name="boom_branch",
                session_mode="continuous",
                adapter=_CallbackAgent("boom_branch", _boom_branch),
                branch_adapter_factory=None,
                alloc_episode_id=lambda: 2,
                record_result=lambda _r: None,
                context_overrides={},
            )
        assert not created_roots[1].exists()


# ---------------------------------------------------------------------------
# Addition 4: Asynchronous Continuous Slot-Filling Timing & Semantics Proofs
# ---------------------------------------------------------------------------


def _run_fast_slow_timing_experiment(
    paths: LabPaths,
    *,
    schedule: PortfolioSchedule,
    monkeypatch: pytest.MonkeyPatch,
) -> dict[str, Any]:
    """Run a 2-slot fast (0.05s) + slow (0.40s) + 3rd-branch experiment in sync or async mode."""
    policy = CampaignPolicy(
        lab_id=paths.lab_home.name,
        primary_metric="y.pearson_r",
        exploration_mode=ExplorationMode.PORTFOLIO,
        portfolio_branches=4,
        max_parallel_branches=2,
        portfolio_schedule=schedule,
        max_val_evals=10,
        max_compute_budget=20.0,
        shared_eda_enabled=False,
    )
    _init_portfolio_lab(paths, policy)

    slow_started = threading.Event()
    slow_finished = threading.Event()
    timings: dict[str, float] = {}
    observations: dict[str, Any] = {
        "coord_wakes": [],
        "prompt_calls": [],
        "slow_running_at_coord_wake": None,
        "slow_running_at_b3_start": None,
        "coord_in_flight_env": None,
    }
    timing_lock = threading.Lock()

    orig_build_coord = portfolio_mod.build_coordinator_prompt

    def _spy_build_coord(
        ctx: AgentContext,
        *args: Any,
        portfolio_schedule: str = "sync",
        in_flight_branches: tuple[str, ...] = (),
        **kwargs: Any,
    ) -> str:
        observations["prompt_calls"].append(
            {
                "round_id": kwargs.get("round_id"),
                "portfolio_schedule": portfolio_schedule,
                "in_flight_branches": tuple(in_flight_branches),
            }
        )
        return orig_build_coord(ctx, *args, **kwargs)

    monkeypatch.setattr(portfolio_mod, "build_coordinator_prompt", _spy_build_coord)

    def _coord_handler(ctx: AgentContext, call_num: int, _int: threading.Event) -> SessionResult:
        assert ctx.broker_sock is not None and ctx.broker_token is not None
        client = BrokerClient(ctx.broker_sock, ctx.broker_token, timeout_s=15.0)
        if call_num == 1:
            client.call(
                "portfolio",
                {
                    "action": "create_branch",
                    "branch_id": "b_fast",
                    "display_name": "Fast Branch",
                    "architecture_family": "cnn",
                    "budget_cap": 2.0,
                    "eval_cap": 1,
                    "round_id": 1,
                },
            )
            client.call(
                "portfolio",
                {
                    "action": "create_branch",
                    "branch_id": "b_slow",
                    "display_name": "Slow Branch",
                    "architecture_family": "transformer",
                    "budget_cap": 2.0,
                    "eval_cap": 1,
                    "round_id": 1,
                },
            )
            return _ok_result(ctx, "coord", "r0")

        now = time.monotonic()
        with timing_lock:
            observations["coord_wakes"].append(now)
            if call_num == 2:
                timings["coord_wake_2"] = now
                observations["slow_running_at_coord_wake"] = (
                    slow_started.is_set() and not slow_finished.is_set()
                )
                observations["coord_in_flight_env"] = ctx.lab_env.get("WEAVE_IN_FLIGHT_BRANCHES")
                observations["coord_schedule_env"] = ctx.lab_env.get("WEAVE_PORTFOLIO_SCHEDULE")

        if call_num == 2:
            # Launch a 3rd branch into the freed slot!
            client.call(
                "portfolio",
                {
                    "action": "create_branch",
                    "branch_id": "b_third",
                    "display_name": "Third Branch",
                    "architecture_family": "ssm",
                    "budget_cap": 2.0,
                    "eval_cap": 1,
                    "round_id": 2,
                },
            )
            return _ok_result(ctx, "coord", "spawned_b_third")

        # Subsequent wakeups: wait until b_slow AND b_third have completed, then stop.
        status = client.call("portfolio", {"action": "status"})
        states = {b["branch_id"]: b["state"] for b in status["branches"]}
        if states.get("b_slow") == "round_complete" and states.get("b_third") == "round_complete":
            client.call("decide", {"action": "stop", "rationale": "all_done"})
        return _ok_result(ctx, "coord", "done")

    def _make_branch(branch_id: str) -> _CallbackAgent:
        def _handler(ctx: AgentContext, _n: int, _int: threading.Event) -> SessionResult:
            t_start = time.monotonic()
            with timing_lock:
                timings[f"{branch_id}_start"] = t_start
            if branch_id == "b_fast":
                # Wait briefly for b_slow to definitely enter its running window first.
                slow_started.wait(timeout=2.0)
                time.sleep(0.05)
            elif branch_id == "b_slow":
                slow_started.set()
                time.sleep(0.40)
            elif branch_id == "b_third":
                with timing_lock:
                    observations["slow_running_at_b3_start"] = (
                        slow_started.is_set() and not slow_finished.is_set()
                    )
                time.sleep(0.05)
            t_end = time.monotonic()
            with timing_lock:
                timings[f"{branch_id}_end"] = t_end
            if branch_id == "b_slow":
                slow_finished.set()
            return _ok_result(ctx, f"branch_{branch_id}")

        return _CallbackAgent(f"branch_{branch_id}", _handler)

    with LabDaemon(paths, sandbox=BwrapSandbox(use_cgroups=False)) as daemon:
        engine = CampaignEngine(daemon)
        summary = engine.run_research(
            "mock",
            coordinator_adapter=_CallbackAgent("coord", _coord_handler),
            branch_adapter_factory=_make_branch,
            max_parallel_branches=2,
        )

    return {
        "summary": summary,
        "timings": timings,
        "observations": observations,
    }


def test_async_slot_filling_launches_new_work_while_slow_branch_still_running(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Real timing proof: async fills freed slot WHILE slow sibling runs; sync stalls at barrier."""
    async_paths = LabPaths.for_lab("timing-async", weave_home=tmp_path / ".weave")
    async_res = _run_fast_slow_timing_experiment(
        async_paths,
        schedule=PortfolioSchedule.ASYNC,
        monkeypatch=monkeypatch,
    )
    assert async_res["summary"].stop_reason == "agent_stop"
    t_a = async_res["timings"]
    obs_a = async_res["observations"]

    # CRITICAL ASYNC PROOF: Coordinator woke AND b_third started strictly BEFORE b_slow finished!
    assert t_a["coord_wake_2"] < t_a["b_slow_end"], (
        f"Async Coordinator stalled for slow branch! "
        f"coord_wake_2={t_a['coord_wake_2']:.4f} >= b_slow_end={t_a['b_slow_end']:.4f}"
    )
    assert t_a["b_third_start"] < t_a["b_slow_end"], (
        f"Async b_third did not fill freed slot while b_slow was running! "
        f"b_third_start={t_a['b_third_start']:.4f} >= b_slow_end={t_a['b_slow_end']:.4f}"
    )
    assert obs_a["slow_running_at_coord_wake"] is True
    assert obs_a["slow_running_at_b3_start"] is True
    assert obs_a["coord_schedule_env"] == "async"
    assert obs_a["coord_in_flight_env"] == "b_slow"

    # Prompt compatibility check: portfolio_schedule and in_flight_branches forwarded accurately.
    wake2_prompt = obs_a["prompt_calls"][1]
    assert wake2_prompt["portfolio_schedule"] == "async"
    assert wake2_prompt["in_flight_branches"] == ("b_slow",)

    # Ledger integrity & async lifecycle events recorded.
    _, integrity = verify_lab_integrity(async_paths)
    assert integrity["policy_ok"] is True
    assert integrity["ledger_ok"] is True
    events = [
        json.loads(line)["payload"].get("event")
        for line in async_paths.ledger_path.read_text(encoding="utf-8").splitlines()
        if line.strip() and json.loads(line)["kind"] == "event"
    ]
    assert "portfolio_slot_started" in events
    assert "portfolio_slot_completed" in events
    assert "portfolio_campaign_completed" in events

    # Contrast against SYNC mode: Coordinator MUST wait until b_slow finishes!
    sync_paths = LabPaths.for_lab("timing-sync", weave_home=tmp_path / ".weave")
    sync_res = _run_fast_slow_timing_experiment(
        sync_paths,
        schedule=PortfolioSchedule.SYNC,
        monkeypatch=monkeypatch,
    )
    assert sync_res["summary"].stop_reason == "agent_stop"
    t_s = sync_res["timings"]
    obs_s = sync_res["observations"]
    assert t_s["coord_wake_2"] >= t_s["b_slow_end"]
    assert t_s["b_third_start"] >= t_s["b_slow_end"]
    assert obs_s["slow_running_at_coord_wake"] is False
    assert obs_s["slow_running_at_b3_start"] is False


def test_async_per_branch_round_allocation_and_zero_stall_queue_refill(
    tmp_path: Path,
) -> None:
    """Fast branch allocates & runs Round 2 while slow branch is still running Round 1."""
    paths = LabPaths.for_lab("async-rounds", weave_home=tmp_path / ".weave")
    policy = CampaignPolicy(
        lab_id="async-rounds",
        primary_metric="y.pearson_r",
        exploration_mode=ExplorationMode.PORTFOLIO,
        portfolio_branches=4,
        max_parallel_branches=2,
        portfolio_schedule=PortfolioSchedule.SYNC,  # overridden via portfolio_schedule="async"
        max_val_evals=12,
        max_compute_budget=30.0,
        shared_eda_enabled=False,
    )
    _init_portfolio_lab(paths, policy)

    slow_started = threading.Event()
    fast_r2_decided = threading.Event()
    slow_finished = threading.Event()
    in_flight_alloc_rejected = False
    past_round_alloc_rejected = False

    def _coord_handler(ctx: AgentContext, call_num: int, _int: threading.Event) -> SessionResult:
        nonlocal in_flight_alloc_rejected, past_round_alloc_rejected
        assert ctx.broker_sock is not None and ctx.broker_token is not None
        client = BrokerClient(ctx.broker_sock, ctx.broker_token, timeout_s=15.0)
        if call_num == 1:
            # Create 3 branches for 2 slots -> b_queued must auto-refill without waiting!
            for bid, fam in (("b_fast", "cnn"), ("b_slow", "transformer"), ("b_queued", "ssm")):
                client.call(
                    "portfolio",
                    {
                        "action": "create_branch",
                        "branch_id": bid,
                        "architecture_family": fam,
                        "budget_cap": 2.0,
                        "eval_cap": 1,
                        "round_id": 1,
                    },
                )
            return _ok_result(ctx, "coord", "r0")

        if call_num == 2:
            # Both b_fast and b_queued finished R1 while b_slow is STILL running R1!
            assert slow_started.is_set() and not slow_finished.is_set()

            # 1. Allocating for in-flight b_slow MUST be rejected.
            try:
                client.call(
                    "portfolio",
                    {
                        "action": "allocate_round",
                        "round_id": 2,
                        "branch_id": "b_slow",
                        "budget_cap": 1.0,
                        "eval_cap": 1,
                    },
                )
            except BrokerClientError as exc:
                in_flight_alloc_rejected = exc.error_type == "PortfolioError"

            # 2. Re-allocating completed round 1 for b_fast MUST be rejected.
            try:
                client.call(
                    "portfolio",
                    {
                        "action": "allocate_round",
                        "round_id": 1,
                        "branch_id": "b_fast",
                        "budget_cap": 1.0,
                        "eval_cap": 1,
                    },
                )
            except BrokerClientError as exc:
                past_round_alloc_rejected = exc.error_type == "PortfolioError"

            # 3. Allocating Round 2 for b_fast while b_slow is still in Round 1 MUST SUCCEED!
            resp = client.call(
                "portfolio",
                {
                    "action": "allocate_round",
                    "round_id": 2,
                    "branch_id": "b_fast",
                    "budget_cap": 2.0,
                    "eval_cap": 1,
                    "directives": "deepen fast branch",
                },
            )
            assert resp["ok"] is True
            return _ok_result(ctx, "coord", "allocated_b_fast_r2")

        # Stop once b_slow finished R1 and b_fast finished R2
        status = client.call("portfolio", {"action": "status"})
        by_id = {b["branch_id"]: b for b in status["branches"]}
        if (
            by_id["b_slow"]["state"] == "round_complete"
            and by_id["b_fast"]["latest_allocation"]["round_id"] == 2
            and by_id["b_fast"]["latest_allocation"]["status"] == "completed"
        ):
            client.call("decide", {"action": "stop", "rationale": "multi_round_async_done"})
        return _ok_result(ctx, "coord", "wait")

    def _make_branch(branch_id: str) -> _CallbackAgent:
        def _handler(ctx: AgentContext, _n: int, _int: threading.Event) -> SessionResult:
            assert ctx.broker_sock is not None and ctx.broker_token is not None
            client = BrokerClient(ctx.broker_sock, ctx.broker_token, timeout_s=15.0)
            round_id = int(ctx.lab_env["WEAVE_ROUND_ID"])
            if branch_id == "b_slow":
                slow_started.set()
                # Stay running until b_fast has completed its Round 2 decision!
                assert fast_r2_decided.wait(timeout=5.0), (
                    "b_fast never ran Round 2 while b_slow ran"
                )
                (ctx.worktree_dir / "slow_r1.txt").write_text("slow\n", encoding="utf-8")
                client.call("decide", {"action": "keep", "rationale": "slow_r1_keep"})
                slow_finished.set()
            elif branch_id == "b_fast":
                slow_started.wait(timeout=2.0)
                if round_id == 1:
                    (ctx.worktree_dir / "fast_r1.txt").write_text("r1\n", encoding="utf-8")
                    client.call("decide", {"action": "keep", "rationale": "fast_r1_keep"})
                elif round_id == 2:
                    assert not slow_finished.is_set()
                    (ctx.worktree_dir / "fast_r2.txt").write_text("r2\n", encoding="utf-8")
                    client.call("decide", {"action": "keep", "rationale": "fast_r2_keep"})
                    fast_r2_decided.set()
            elif branch_id == "b_queued":
                assert slow_started.is_set() and not slow_finished.is_set()
                (ctx.worktree_dir / "queued_r1.txt").write_text("q1\n", encoding="utf-8")
                client.call("decide", {"action": "keep", "rationale": "queued_r1_keep"})
            return _ok_result(ctx, f"branch_{branch_id}")

        return _CallbackAgent(f"branch_{branch_id}", _handler)

    with LabDaemon(paths, sandbox=BwrapSandbox(use_cgroups=False)) as daemon:
        engine = CampaignEngine(daemon)
        summary = engine.run_research(
            "mock",
            coordinator_adapter=_CallbackAgent("coord", _coord_handler),
            branch_adapter_factory=_make_branch,
            max_parallel_branches=2,
            portfolio_schedule="async",
        )
        assert summary.stop_reason == "agent_stop"
        assert in_flight_alloc_rejected is True
        assert past_round_alloc_rejected is True

        # Verify each decision was tagged with its branch's OWN active round_id!
        fast_decs = daemon.db.list_decisions(branch_id="b_fast")
        slow_decs = daemon.db.list_decisions(branch_id="b_slow")
        queued_decs = daemon.db.list_decisions(branch_id="b_queued")
        assert [d.round_id for d in fast_decs] == [1, 2]
        assert [d.round_id for d in slow_decs] == [1]
        assert [d.round_id for d in queued_decs] == [1]


def test_async_global_cap_enforcement_across_overlapping_rounds(tmp_path: Path) -> None:
    """Async cap validation sums ALL pending+running allocations across overlapping rounds."""
    paths = LabPaths.for_lab("async-caps", weave_home=tmp_path / ".weave")
    policy = CampaignPolicy(
        lab_id="async-caps",
        primary_metric="y.pearson_r",
        exploration_mode=ExplorationMode.PORTFOLIO,
        portfolio_branches=4,
        max_parallel_branches=2,
        portfolio_schedule=PortfolioSchedule.ASYNC,
        max_val_evals=4,
        max_compute_budget=10.0,
    )
    _init_portfolio_lab(paths, policy)

    with LabDaemon(paths, sandbox=BwrapSandbox(use_cgroups=False)) as daemon:
        orch = PortfolioOrchestrator(daemon)
        # Round 1: b1 takes (4.0 CCU, 2 evals), b2 takes (2.0 CCU, 1 eval)
        orch._handle_create_branch(
            {
                "branch_id": "b1",
                "architecture_family": "cnn",
                "budget_cap": 4.0,
                "eval_cap": 2,
                "round_id": 1,
            }
        )
        orch._handle_create_branch(
            {
                "branch_id": "b2",
                "architecture_family": "unet",
                "budget_cap": 2.0,
                "eval_cap": 1,
                "round_id": 1,
            }
        )

        # Simulate: b1 is STILL running Round 1; b2 completed Round 1 after 1 eval & 1.0 CCU.
        al1 = daemon.db.get_round_allocation(1, "b1")
        al2 = daemon.db.get_round_allocation(1, "b2")
        assert al1 is not None and al2 is not None
        daemon.db.upsert_round_allocation(al1.model_copy(update={"status": "running"}))
        daemon.db.upsert_round_allocation(
            al2.model_copy(update={"status": "completed", "evals_used": 1, "cost_spent": 1.0})
        )
        ev1 = EvalReceipt(
            eval_id=1,
            lab_id=policy.lab_id,
            branch_id="b2",
            round_id=1,
            phase="research",
            primary_metric=policy.primary_metric,
            higher_is_better=True,
            primary_score=0.75,
            feedback_mode=FeedbackMode.FULL,
            compute_cost=1.0,
            created_at=datetime.now(UTC),
        )
        daemon.ledger.append_eval(ev1)
        # Remaining global: evals = 4 - 1 = 3, budget = 10.0 - 1.0 = 9.0.
        # Committed by in-flight b1 (Round 1): 2 evals, 4.0 CCU.
        # Available for new overlapping Round 2 allocation: 1 eval, 5.0 CCU!

        # Exceeding remaining evals across overlapping rounds (2 + 2 = 4 > 3) MUST fail!
        with pytest.raises(PortfolioError, match="Cumulative active async allocations eval_cap"):
            orch._handle_allocate_round(
                {
                    "branch_id": "b2",
                    "round_id": 2,
                    "budget_cap": 3.0,
                    "eval_cap": 2,
                }
            )

        # Exceeding remaining budget across overlapping rounds (4.0 + 6.0 = 10.0 > 9.0) MUST fail!
        with pytest.raises(PortfolioError, match="Cumulative active async allocations budget_cap"):
            orch._handle_allocate_round(
                {
                    "branch_id": "b2",
                    "round_id": 2,
                    "budget_cap": 6.0,
                    "eval_cap": 1,
                }
            )

        # Exact remaining headroom (5.0 CCU, 1 eval) SUCCEEDS!
        ok_r2 = orch._handle_allocate_round(
            {
                "branch_id": "b2",
                "round_id": 2,
                "budget_cap": 5.0,
                "eval_cap": 1,
            }
        )
        assert ok_r2["ok"] is True

        # Updating b2's own Round 2 allocation excludes its own prior 5.0 CCU -> 4.0 CCU OK!
        upd_r2 = orch._handle_allocate_round(
            {
                "branch_id": "b2",
                "round_id": 2,
                "budget_cap": 4.0,
                "eval_cap": 1,
            }
        )
        assert upd_r2["ok"] is True

        # Pruning in-flight b1 (Round 1, even though max_round_id == 2!) MUST mark its
        # Round 1 allocation 'pruned' and immediately free its 2 evals + 4.0 CCU headroom!
        prune_res = orch._handle_prune_branch({"branch_id": "b1", "rationale": "stalled in R1"})
        assert prune_res["ok"] is True
        b1_alloc_after = daemon.db.get_round_allocation(1, "b1")
        assert b1_alloc_after is not None and b1_alloc_after.status == "pruned"

        # Now b3 can immediately allocate the freed headroom (5.0 CCU, 2 evals)!
        b3_res = orch._handle_create_branch(
            {
                "branch_id": "b3",
                "architecture_family": "ssm",
                "budget_cap": 5.0,
                "eval_cap": 2,
                "round_id": 2,
            }
        )
        assert b3_res["ok"] is True


def test_async_prune_in_flight_branch_without_crashing_pool(tmp_path: Path) -> None:
    """Pruning an in-flight branch cancels jobs/interrupts it and never crashes the async pool."""
    paths = LabPaths.for_lab("async-prune", weave_home=tmp_path / ".weave")
    policy = CampaignPolicy(
        lab_id="async-prune",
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

    slow_started = threading.Event()
    slow_interrupted = threading.Event()
    replacement_ran = threading.Event()
    cancel_calls: list[str] = []

    def _coord_handler(ctx: AgentContext, call_num: int, _int: threading.Event) -> SessionResult:
        assert ctx.broker_sock is not None and ctx.broker_token is not None
        client = BrokerClient(ctx.broker_sock, ctx.broker_token, timeout_s=15.0)
        if call_num == 1:
            client.call(
                "portfolio",
                {
                    "action": "create_branch",
                    "branch_id": "b_fast",
                    "architecture_family": "cnn",
                    "budget_cap": 2.0,
                    "eval_cap": 1,
                    "round_id": 1,
                },
            )
            client.call(
                "portfolio",
                {
                    "action": "create_branch",
                    "branch_id": "b_stalled",
                    "architecture_family": "rnn",
                    "budget_cap": 2.0,
                    "eval_cap": 1,
                    "round_id": 1,
                },
            )
            return _ok_result(ctx, "coord", "r0")

        if call_num == 2:
            # b_fast finished while b_stalled is still in-flight -> prune b_stalled & launch b_repl!
            assert slow_started.is_set()
            prune_resp = client.call(
                "portfolio",
                {
                    "action": "prune_branch",
                    "branch_id": "b_stalled",
                    "rationale": "stalled in flight",
                },
            )
            assert prune_resp["ok"] is True
            client.call(
                "portfolio",
                {
                    "action": "create_branch",
                    "branch_id": "b_repl",
                    "architecture_family": "unet",
                    "budget_cap": 2.0,
                    "eval_cap": 1,
                    "round_id": 2,
                },
            )
            return _ok_result(ctx, "coord", "pruned_and_replaced")

        status = client.call("portfolio", {"action": "status"})
        by_id = {b["branch_id"]: b for b in status["branches"]}
        if by_id["b_repl"]["state"] == "round_complete":
            client.call("decide", {"action": "stop", "rationale": "replacement_done"})
        return _ok_result(ctx, "coord", "wait")

    def _make_branch(branch_id: str) -> _CallbackAgent:
        def _handler(ctx: AgentContext, _n: int, interrupted: threading.Event) -> SessionResult:
            if branch_id == "b_fast":
                slow_started.wait(timeout=2.0)
                time.sleep(0.03)
                return _ok_result(ctx, "b_fast")
            if branch_id == "b_stalled":
                slow_started.set()
                assert interrupted.wait(timeout=5.0), "b_stalled was never interrupted by prune!"
                slow_interrupted.set()
                # Simulate a branch worker raising when its broker RPC fails after pruning.
                raise RuntimeError("branch pruned mid-flight")
            if branch_id == "b_repl":
                replacement_ran.set()
                time.sleep(0.03)
                return _ok_result(ctx, "b_repl")
            return _ok_result(ctx, branch_id)

        return _CallbackAgent(f"branch_{branch_id}", _handler)

    with LabDaemon(paths, sandbox=BwrapSandbox(use_cgroups=False)) as daemon:
        orig_cancel = daemon.cancel_branch_jobs

        def _spy_cancel(bid: str) -> int:
            cancel_calls.append(bid)
            return orig_cancel(bid)

        daemon.cancel_branch_jobs = cast(Any, _spy_cancel)
        engine = CampaignEngine(daemon)
        summary = engine.run_research(
            "mock",
            coordinator_adapter=_CallbackAgent("coord", _coord_handler),
            branch_adapter_factory=_make_branch,
            max_parallel_branches=2,
        )
        assert summary.stop_reason == "agent_stop"
        assert slow_interrupted.is_set()
        assert replacement_ran.is_set()
        assert "b_stalled" in cancel_calls

        stalled_br = daemon.db.get_branch("b_stalled")
        assert stalled_br is not None and stalled_br.state == BranchState.PRUNED
        stalled_al = daemon.db.get_round_allocation(1, "b_stalled")
        assert stalled_al is not None and stalled_al.status == "pruned"
        repl_br = daemon.db.get_branch("b_repl")
        assert repl_br is not None and repl_br.state == BranchState.COMPLETED


def test_async_terminations_and_invalid_schedule(
    tmp_path: Path,
) -> None:
    """Verify max_episodes, max_val_evals, agent_completed, and invalid schedule handling."""
    # 1. max_episodes termination (Round 0 ep1 + b1 ep2 + b2 ep3 -> stops cleanly without ep4)
    p_ep = LabPaths.for_lab("a-ep", weave_home=tmp_path / "w")
    _init_portfolio_lab(
        p_ep,
        CampaignPolicy(
            lab_id="a-ep",
            primary_metric="y.pearson_r",
            exploration_mode=ExplorationMode.PORTFOLIO,
            portfolio_branches=3,
            max_parallel_branches=2,
            portfolio_schedule=PortfolioSchedule.ASYNC,
            max_val_evals=10,
            max_compute_budget=20.0,
            shared_eda_enabled=False,
        ),
    )
    coord_calls_ep = [0]

    def _ep_coord(ctx: AgentContext, call_num: int, _int: threading.Event) -> SessionResult:
        coord_calls_ep[0] = call_num
        assert ctx.broker_sock is not None and ctx.broker_token is not None
        client = BrokerClient(ctx.broker_sock, ctx.broker_token, timeout_s=15.0)
        if call_num == 1:
            for bid in ("b1", "b2"):
                client.call(
                    "portfolio",
                    {
                        "action": "create_branch",
                        "branch_id": bid,
                        "architecture_family": "cnn",
                        "budget_cap": 1.0,
                        "eval_cap": 1,
                        "round_id": 1,
                    },
                )
        return _ok_result(ctx, "coord")

    with LabDaemon(p_ep, sandbox=BwrapSandbox(use_cgroups=False)) as daemon:
        engine = CampaignEngine(daemon)
        with pytest.raises(ValueError, match="portfolio_schedule"):
            engine.run_research(
                "mock",
                coordinator_adapter=_CallbackAgent("coord", _ep_coord),
                branch_adapter_factory=lambda bid: _CallbackAgent(
                    bid, lambda ctx, _n, _i: _ok_result(ctx, bid)
                ),
                max_parallel_branches=2,
                portfolio_schedule="invalid_mode",
            )

        summary_ep = engine.run_research(
            "mock",
            coordinator_adapter=_CallbackAgent("coord", _ep_coord),
            branch_adapter_factory=lambda bid: _CallbackAgent(
                bid, lambda ctx, _n, _i: _ok_result(ctx, bid)
            ),
            max_parallel_branches=2,
            max_episodes=3,
        )
    assert summary_ep.stop_reason == "max_episodes"
    assert summary_ep.episodes_run == 3
    assert coord_calls_ep[0] == 1

    # 2. max_val_evals termination
    p_ev = LabPaths.for_lab("a-ev", weave_home=tmp_path / "w")
    ev_policy = CampaignPolicy(
        lab_id="a-ev",
        primary_metric="y.pearson_r",
        exploration_mode=ExplorationMode.PORTFOLIO,
        portfolio_branches=2,
        max_parallel_branches=2,
        portfolio_schedule=PortfolioSchedule.ASYNC,
        max_val_evals=1,
        max_compute_budget=20.0,
        shared_eda_enabled=False,
    )
    _init_portfolio_lab(p_ev, ev_policy)

    with LabDaemon(p_ev, sandbox=BwrapSandbox(use_cgroups=False)) as daemon:
        def _ev_coord(ctx: AgentContext, call_num: int, _int: threading.Event) -> SessionResult:
            assert ctx.broker_sock is not None and ctx.broker_token is not None
            client = BrokerClient(ctx.broker_sock, ctx.broker_token, timeout_s=15.0)
            if call_num == 1:
                client.call(
                    "portfolio",
                    {
                        "action": "create_branch",
                        "branch_id": "b1",
                        "architecture_family": "cnn",
                        "budget_cap": 1.0,
                        "eval_cap": 1,
                        "round_id": 1,
                    },
                )
            return _ok_result(ctx, "coord")

        def _ev_branch(ctx: AgentContext, _n: int, _int: threading.Event) -> SessionResult:
            rec = EvalReceipt(
                eval_id=1,
                lab_id=ev_policy.lab_id,
                branch_id="b1",
                round_id=1,
                phase="research",
                primary_metric=ev_policy.primary_metric,
                higher_is_better=True,
                primary_score=0.88,
                feedback_mode=FeedbackMode.FULL,
                created_at=datetime.now(UTC),
            )
            daemon.ledger.append_eval(rec)
            return _ok_result(ctx, "b1")

        engine = CampaignEngine(daemon)
        summary_ev = engine.run_research(
            "mock",
            coordinator_adapter=_CallbackAgent("coord", _ev_coord),
            branch_adapter_factory=lambda _bid: _CallbackAgent("b1", _ev_branch),
            max_parallel_branches=2,
        )
        assert summary_ev.stop_reason == "max_val_evals"
        b1_rec = daemon.db.get_branch("b1")
        assert b1_rec is not None and b1_rec.state == BranchState.COMPLETED

    # 3. agent_completed termination (Coordinator allocates nothing new once branches finish)
    p_done = LabPaths.for_lab("a-dn", weave_home=tmp_path / "w")
    _init_portfolio_lab(
        p_done,
        CampaignPolicy(
            lab_id="a-dn",
            primary_metric="y.pearson_r",
            exploration_mode=ExplorationMode.PORTFOLIO,
            portfolio_branches=2,
            max_parallel_branches=2,
            portfolio_schedule=PortfolioSchedule.ASYNC,
            max_val_evals=10,
            max_compute_budget=20.0,
            shared_eda_enabled=False,
        ),
    )

    def _done_coord(ctx: AgentContext, call_num: int, _int: threading.Event) -> SessionResult:
        assert ctx.broker_sock is not None and ctx.broker_token is not None
        client = BrokerClient(ctx.broker_sock, ctx.broker_token, timeout_s=15.0)
        if call_num == 1:
            for bid in ("b1", "b2"):
                client.call(
                    "portfolio",
                    {
                        "action": "create_branch",
                        "branch_id": bid,
                        "architecture_family": "cnn",
                        "budget_cap": 1.0,
                        "eval_cap": 1,
                        "round_id": 1,
                    },
                )
        return _ok_result(ctx, "coord")

    with LabDaemon(p_done, sandbox=BwrapSandbox(use_cgroups=False)) as daemon:
        engine = CampaignEngine(daemon)
        summary_done = engine.run_research(
            "mock",
            coordinator_adapter=_CallbackAgent("coord", _done_coord),
            branch_adapter_factory=lambda bid: _CallbackAgent(
                bid, lambda ctx, _n, _i: _ok_result(ctx, bid)
            ),
            max_parallel_branches=2,
        )
        assert summary_done.stop_reason == "agent_completed"
        for bid in ("b1", "b2"):
            rec = daemon.db.get_branch(bid)
            assert rec is not None and rec.state == BranchState.COMPLETED


def test_async_collect_runnable_ordering_and_resume_with_completed_branches(
    tmp_path: Path,
) -> None:
    """_collect_runnable_allocations orders by (round_id, color_slot, branch_id) & resume wakes."""
    paths = LabPaths.for_lab("a-ord", weave_home=tmp_path / "w")
    policy = CampaignPolicy(
        lab_id="a-ord",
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

    with LabDaemon(paths, sandbox=BwrapSandbox(use_cgroups=False)) as daemon:
        orch = PortfolioOrchestrator(daemon)
        orch._handle_create_branch(
            {
                "branch_id": "b_slot0",
                "architecture_family": "cnn",
                "budget_cap": 1.0,
                "eval_cap": 1,
                "round_id": 2,
            }
        )
        orch._handle_create_branch(
            {
                "branch_id": "b_slot1",
                "architecture_family": "unet",
                "budget_cap": 1.0,
                "eval_cap": 1,
                "round_id": 1,
            }
        )
        orch._handle_create_branch(
            {
                "branch_id": "b_slot2",
                "architecture_family": "ssm",
                "budget_cap": 1.0,
                "eval_cap": 1,
                "round_id": 1,
            }
        )

        # Ordered by (round_id, color_slot, branch_id) across mixed rounds, skipping in-flight
        runnable_all = orch._collect_runnable_allocations()
        assert [(br.branch_id, al.round_id) for br, al in runnable_all] == [
            ("b_slot1", 1),
            ("b_slot2", 1),
            ("b_slot0", 2),
        ]
        runnable_filtered = orch._collect_runnable_allocations(in_flight_branches={"b_slot1"})
        assert [(br.branch_id, al.round_id) for br, al in runnable_filtered] == [
            ("b_slot2", 1),
            ("b_slot0", 2),
        ]

        # Mark all existing allocations completed to simulate resuming right after prior work
        for al in daemon.db.list_round_allocations():
            daemon.db.upsert_round_allocation(al.model_copy(update={"status": "completed"}))
        for br in daemon.db.list_branches():
            daemon.db.update_branch_state(br.branch_id, BranchState.ROUND_COMPLETE)

        resumed_coord_seen = [False]

        def _resume_coord(ctx: AgentContext, _n: int, _i: threading.Event) -> SessionResult:
            resumed_coord_seen[0] = True
            assert ctx.broker_sock is not None and ctx.broker_token is not None
            client = BrokerClient(ctx.broker_sock, ctx.broker_token, timeout_s=15.0)
            client.call("decide", {"action": "stop", "rationale": "resumed_and_stopped"})
            return _ok_result(ctx, "coord")

        engine = CampaignEngine(daemon)
        summary = engine.run_research(
            "mock",
            coordinator_adapter=_CallbackAgent("coord", _resume_coord),
            branch_adapter_factory=lambda bid: _CallbackAgent(
                bid, lambda ctx, _n, _i: _ok_result(ctx, bid)
            ),
            max_parallel_branches=2,
        )
        assert resumed_coord_seen[0] is True
        assert summary.stop_reason == "agent_stop"


def test_update_branch_head_commit_never_unprunes_and_in_flight_cleared_in_finally(
    tmp_path: Path,
) -> None:
    """Blocker #4 & Medium #7 regressions: atomic head_commit update + immediate in-flight clear."""
    paths = LabPaths.for_lab("atomic-head", weave_home=tmp_path / ".weave")
    policy = CampaignPolicy(
        lab_id="atomic-head",
        primary_metric="y.pearson_r",
        exploration_mode=ExplorationMode.PORTFOLIO,
        portfolio_branches=2,
        max_parallel_branches=2,
        portfolio_schedule=PortfolioSchedule.ASYNC,
    )
    _init_portfolio_lab(paths, policy)

    with LabDaemon(paths, sandbox=BwrapSandbox(use_cgroups=False)) as daemon:
        orch = PortfolioOrchestrator(daemon)
        orch._handle_create_branch(
            {
                "branch_id": "b_pruned",
                "architecture_family": "cnn",
                "budget_cap": 1.0,
                "eval_cap": 1,
                "round_id": 1,
            }
        )
        # Prune branch, then invoke atomic head_commit update (simulating async decide race)
        daemon.db.update_branch_state("b_pruned", BranchState.PRUNED, prune_rationale="slow")
        daemon.db.update_branch_head_commit("b_pruned", "a" * 40)
        after = daemon.db.get_branch("b_pruned")
        assert after is not None
        assert after.state == BranchState.PRUNED
        assert after.head_commit == "a" * 40

        # Simulate _run_branch_round finally clearing _in_flight_branch_ids immediately
        orch._in_flight_branch_ids.add("b_done")
        orch._handle_create_branch(
            {
                "branch_id": "b_done",
                "architecture_family": "mlp",
                "budget_cap": 1.0,
                "eval_cap": 1,
                "round_id": 1,
            }
        )
        br = daemon.db.get_branch("b_done")
        al = daemon.db.get_round_allocation(1, "b_done")
        assert br is not None and al is not None
        engine = CampaignEngine(daemon)
        orch.engine = engine
        orch._run_branch_round(
            round_id=1,
            branch=br,
            alloc=al,
            adapter_name="mock",
            session_mode="episodic",
            adapter=_CallbackAgent("b_done", lambda ctx, _n, _i: _ok_result(ctx, "b_done")),
            branch_adapter_factory=None,
            alloc_episode_id=lambda: 1,
            record_result=lambda _r: None,
            context_overrides={},
        )
        assert "b_done" not in orch._in_flight_branch_ids

