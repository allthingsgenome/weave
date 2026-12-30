"""Unit tests for Weave v0.3.0 Portfolio Scale & Multi-Island Diversity."""

from __future__ import annotations

import hashlib
import json
import math
import stat
import threading
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from weave.agents.base import (
    AgentCapabilities,
    AgentContext,
    EventCallback,
    MeterSnapshot,
    SessionResult,
)
from weave.agents.prompt import (
    build_branch_prompt,
    build_coordinator_prompt,
    build_runtime_prompt,
)
from weave.cli.client import BrokerClient
from weave.lab.db import LabDB
from weave.lab.diversity import build_streaming_error_signature, save_error_signature
from weave.lab.engine import CampaignEngine, LabDaemon
from weave.lab.ensemble import (
    EnsembleError,
    EnsembleMemberSpec,
    EnsembleSpec,
    build_multi_lab_diversity_ensemble,
    compute_ensemble_spec_sha256,
    load_ensemble_spec,
)
from weave.lab.evidence import render_verified_evidence_markdown
from weave.lab.ledger import LedgerStore, verify_lab_integrity
from weave.lab.pareto import compute_pareto_frontier
from weave.lab.portfolio import PortfolioError, PortfolioOrchestrator
from weave.lab.workspace import EvalArchiveManifest, WorkspaceManager
from weave.paths import LabPaths, atomic_write_text, hash_directory_tree
from weave.sandbox import BwrapSandbox
from weave.tasks.base import PreparedSplitFiles
from weave.tasks.stats import pearson_r
from weave.types import (
    BranchRecord,
    BranchState,
    CampaignPolicy,
    DecisionAction,
    DecisionRecord,
    EvalReceipt,
    ExplorationMode,
    FeedbackMode,
    IsolationTier,
    RoundAllocation,
    TargetKind,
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


def _make_minimal_splits(
    paths: LabPaths, *, val_df: pd.DataFrame | None = None
) -> PreparedSplitFiles:
    data_dir = paths.lab_home / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    sealed_dir = paths.sealed_dir
    sealed_dir.mkdir(parents=True, exist_ok=True)

    if val_df is None:
        seqs = [
            "ACGTACGTACGTACGTACGT",
            "GGGGCCCCGGGGCCCCGGGG",
            "TTTTAAAATTTTAAAATTTT",
            "GCGCGCGCATATATATGCGC",
        ]
        n = len(seqs)
        val_df = pd.DataFrame(
            {
                "row_id": [f"v{i}" for i in range(n)],
                "sequence": seqs,
                "feat_id": [f"f{i % 2}" for i in range(n)],
                "y": [float(i) * 0.25 + 0.1 for i in range(n)],
            }
        )
    else:
        n = len(val_df)

    train_df = val_df.copy()
    train_df["row_id"] = [f"t{i:04d}" for i in range(n)]
    train_path = data_dir / "train.parquet"
    train_df.to_parquet(train_path, index=False)

    val_labels_path = sealed_dir / "val_labels.parquet"
    val_df.to_parquet(val_labels_path, index=False)

    perm = np.arange(n, dtype=np.int64)[::-1].copy()
    perm_path = sealed_dir / "val_row_permutation.npy"
    np.save(perm_path, perm)

    val_inputs_path = sealed_dir / "val_inputs_unlabeled.parquet"
    val_df.iloc[perm].drop(columns=["y"]).reset_index(drop=True).to_parquet(
        val_inputs_path, index=False
    )
    example_sub_path = data_dir / "example_submission.parquet"
    pd.DataFrame(
        {"row_id": val_df.iloc[perm]["row_id"].tolist(), "y": np.zeros(n, dtype=np.float64)}
    ).to_parquet(example_sub_path, index=False)

    prepared = PreparedSplitFiles(
        task_name="seq2function",
        target_kind=TargetKind.SCALAR,
        id_column="row_id",
        target_columns=["y"],
        feature_columns=["sequence", "feat_id"],
        n_train=n,
        n_val=n,
        train_path=train_path,
        val_inputs_path=val_inputs_path,
        val_labels_path=val_labels_path,
        val_permutation_path=perm_path,
        example_submission_path=example_sub_path,
        dataset_sha256="a" * 64,
        metadata={"column_mapping": {"seq_col": "sequence", "group_col": "feat_id"}},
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
    with LabDB(paths.db_path) as db:
        db.set_meta("prepared_splits", prepared.model_dump(mode="json"))
        ws = WorkspaceManager(paths, lab_id=policy.lab_id, db=db)
        ws.init_greenfield(
            {
                "train.py": "print('starter')\n",
                "predict.py": "print('predict')\n",
            }
        )
    return prepared


class _CallbackAgent:
    """Thread-safe stub AgentAdapter invoking a caller-provided callback."""

    def __init__(
        self,
        name: str,
        handler: Callable[[AgentContext, int, threading.Event], SessionResult],
        *,
        session_mode: str = "continuous",
    ) -> None:
        self._name = name
        self._handler = handler
        self._session_mode = "continuous" if session_mode == "continuous" else "episodic"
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
            default_session_mode=self._session_mode,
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


def _ok_result(
    ctx: AgentContext,
    name: str,
    *,
    status: str = "completed",
    turns: int = 1,
    text: str = "ok",
) -> SessionResult:
    return SessionResult(
        adapter_name=name,
        isolation_tier=IsolationTier.TIER_B_EXTERNAL_OAUTH,
        session_mode=ctx.session_mode,
        status=status,  # type: ignore[arg-type]
        turns=turns,
        final_text=text,
    )


# ---------------------------------------------------------------------------
# 1. CampaignPolicy canonical_sha256 backwards compatibility & schema validation
# ---------------------------------------------------------------------------


def test_campaign_policy_canonical_sha256_omits_v030_defaults_and_validates() -> None:
    legacy_payload = {
        "schema_version": 1,
        "lab_id": "legacy-v021",
        "task_name": "seq2function",
        "primary_metric": "fragment_all.pearson_r",
        "higher_is_better": True,
        "allowed_backends": ["local"],
        "allowed_gpus": [],
        "allow_high_burn": False,
        "max_compute_budget": 0.0,
        "reserve_budget": 0.0,
        "budget_unit": "ccu",
        "max_val_evals": 50,
        "max_episodes": None,
        "idle_reap_s": 900,
        "hard_ttl_s": 43200,
        "checkpoint_sync_interval_s": 600,
        "checkpoint_mirror_keep_last": 2,
        "auto_resume_on_preempt": True,
        "max_preempt_retries": 2,
        "feedback_mode": "full",
        "ladder_step": 0.005,
        "thresholdout_threshold": 0.02,
        "thresholdout_sigma": 0.01,
        "eval_isolation_mode": "strict-blind",
        "separate_eval_vm": False,
        "egress_profile": "packages+literature",
        "extra_egress_domains": [],
        "isolation_tier": "tier_a_strict",
        "sandbox_backend": "auto",
        "baseline_budget_min": 90,
        "baseline_max_evals": 6,
        "rc_consistency_enabled": True,
        "homology_threshold": 0.5,
        "reference_score": None,
        "task_config": {},
        "created_at": "2026-12-20T00:00:00Z",
    }
    expected_legacy_sha = hashlib.sha256(
        canonical_json(legacy_payload).encode("utf-8")
    ).hexdigest()

    loaded = CampaignPolicy.model_validate_json(json.dumps(legacy_payload))
    assert loaded.min_evals_before_prune == 0
    assert loaded.branch_model_tiers == {}
    assert '"min_evals_before_prune"' not in loaded.canonical_json()
    assert '"branch_model_tiers"' not in loaded.canonical_json()
    assert loaded.canonical_sha256() == expected_legacy_sha

    # Setting min_evals_before_prune changes canonical JSON and SHA-256.
    with_prune_guard = loaded.model_copy(update={"min_evals_before_prune": 2})
    assert '"min_evals_before_prune":2' in with_prune_guard.canonical_json()
    assert with_prune_guard.canonical_sha256() != expected_legacy_sha

    # Setting branch_model_tiers changes canonical JSON and SHA-256.
    with_tiers = CampaignPolicy(
        **{
            **legacy_payload,
            "branch_model_tiers": {"fast": "gpt-4o-mini", "deep_1": "o3-pro"},
        }
    )
    assert '"branch_model_tiers"' in with_tiers.canonical_json()
    assert with_tiers.canonical_sha256() != expected_legacy_sha

    # Bounds & validation checks.
    assert CampaignPolicy(lab_id="ok", min_evals_before_prune=64).min_evals_before_prune == 64
    for bad_min in (-1, 65, True):
        with pytest.raises(ValidationError):
            CampaignPolicy(lab_id="bad", min_evals_before_prune=bad_min)  # type: ignore[arg-type]

    for bad_tiers in (
        {"": "gpt-4o-mini"},
        {"Fast": "gpt-4o-mini"},
        {"-dash": "gpt-4o-mini"},
        {"bad key": "gpt-4o-mini"},
        {"a" * 33: "gpt-4o-mini"},
        {"fast": ""},
        {"fast": "   "},
        {"fast": "model\ninjected"},
    ):
        with pytest.raises(ValidationError):
            CampaignPolicy(lab_id="bad-tier", branch_model_tiers=bad_tiers)

    # BranchRecord and RoundAllocation new fields + validation.
    br = BranchRecord(
        branch_id="b1",
        lab_id="lab1",
        display_name="B1",
        architecture_family="cnn",
        model_tier=" fast ",
        model_override=" gpt-4o-mini ",
    )
    assert br.model_tier == "fast"
    assert br.model_override == "gpt-4o-mini"

    alloc = RoundAllocation(
        round_id=1,
        branch_id="b1",
        budget_cap=2.0,
        eval_cap=1,
        max_turns=6,
        time_limit_s=45.0,
    )
    assert alloc.max_turns == 6
    assert alloc.time_limit_s == 45.0
    for bad_mt in (0, -1, 501, True):
        with pytest.raises(ValidationError):
            RoundAllocation(
                round_id=1,
                branch_id="b1",
                budget_cap=1.0,
                eval_cap=1,
                max_turns=bad_mt,  # type: ignore[arg-type]
            )
    for bad_tl in (0.0, -2.5, math.nan, math.inf, True):
        with pytest.raises(ValidationError):
            RoundAllocation(
                round_id=1,
                branch_id="b1",
                budget_cap=1.0,
                eval_cap=1,
                time_limit_s=bad_tl,  # type: ignore[arg-type]
            )


# ---------------------------------------------------------------------------
# 2. Per-branch model tier/override routing, sprint max_turns & time_limit_s
# ---------------------------------------------------------------------------


def test_branch_model_tier_routing_sprint_limits_and_timer_interrupt(tmp_path: Path) -> None:
    paths = LabPaths.for_lab("v030-tiers", weave_home=tmp_path / ".weave")
    policy = CampaignPolicy(
        lab_id="v030-tiers",
        exploration_mode=ExplorationMode.PORTFOLIO,
        portfolio_branches=4,
        max_parallel_branches=1,
        max_val_evals=20,
        branch_model_tiers={"fast": "model-fast-v1", "deep": "model-deep-v2"},
        min_evals_before_prune=2,
    )
    _init_portfolio_lab(paths, policy)

    observed_coord_prompts: list[str] = []
    observed_branch_ctxs: dict[str, list[dict[str, Any]]] = {}
    slow_interrupted_at: dict[str, float] = {}
    invalid_tier_errors: list[str] = []

    def _coord_handler(ctx: AgentContext, call_num: int, _stop: threading.Event) -> SessionResult:
        assert ctx.broker_sock is not None and ctx.broker_token is not None
        assert ctx.system_prompt_override is not None
        observed_coord_prompts.append(ctx.system_prompt_override)
        client = BrokerClient(ctx.broker_sock, ctx.broker_token)

        if call_num == 1:
            # Invalid model_tier must be rejected and list configured tiers.
            with pytest.raises(RuntimeError) as exc_info:
                client.call(
                    "portfolio",
                    {
                        "action": "create_branch",
                        "branch_id": "b_bad",
                        "display_name": "Bad Tier",
                        "architecture_family": "cnn",
                        "budget_cap": 0.0,
                        "eval_cap": 1,
                        "model_tier": "nonexistent",
                    },
                )
            invalid_tier_errors.append(str(exc_info.value))

            # Branch 1: model_tier="fast" -> model-fast-v1, sprint max_turns=4
            r1 = client.call(
                "portfolio",
                {
                    "action": "create_branch",
                    "branch_id": "b_fast",
                    "display_name": "Fast Sprint",
                    "architecture_family": "dilated_cnn",
                    "budget_cap": 0.0,
                    "eval_cap": 1,
                    "model_tier": "fast",
                    "max_turns": 4,
                },
            )
            assert r1["branch"]["model_tier"] == "fast"
            assert r1["branch"]["model_override"] == "model-fast-v1"
            assert r1["allocation"]["max_turns"] == 4

            # Conflicting model_tier + different explicit model must be rejected.
            with pytest.raises(RuntimeError, match="Conflicting model_tier"):
                client.call(
                    "portfolio",
                    {
                        "action": "create_branch",
                        "branch_id": "b_conflict",
                        "display_name": "Conflict",
                        "architecture_family": "transformer",
                        "budget_cap": 0.0,
                        "eval_cap": 1,
                        "model_tier": "deep",
                        "model": "explicit-frontier-model",
                    },
                )

            # Flag-like model string starting with '-' must be rejected.
            with pytest.raises(RuntimeError, match="Invalid model"):
                client.call(
                    "portfolio",
                    {
                        "action": "create_branch",
                        "branch_id": "b_badflag",
                        "display_name": "BadFlag",
                        "architecture_family": "transformer",
                        "budget_cap": 0.0,
                        "eval_cap": 1,
                        "model": "--evil-flag",
                    },
                )

            # Branch 2: explicit model override (omitting model_tier) works cleanly.
            r2 = client.call(
                "portfolio",
                {
                    "action": "create_branch",
                    "branch_id": "b_custom",
                    "display_name": "Custom Frontier",
                    "architecture_family": "transformer",
                    "budget_cap": 0.0,
                    "eval_cap": 1,
                    "model": "explicit-frontier-model",
                    "max_turns": 25,
                },
            )
            assert r2["branch"]["model_tier"] is None
            assert r2["branch"]["model_override"] == "explicit-frontier-model"

            # Branch 3: real sprint time_limit_s timer interrupt (0.15s)
            r3 = client.call(
                "portfolio",
                {
                    "action": "create_branch",
                    "branch_id": "b_timed",
                    "display_name": "Timed Sprint",
                    "architecture_family": "ssm",
                    "budget_cap": 0.0,
                    "eval_cap": 1,
                    "time_limit_s": 0.15,
                },
            )
            assert r3["allocation"]["time_limit_s"] == pytest.approx(0.15)
            return _ok_result(ctx, "coord", text="created")

        if call_num == 2:
            # Round 2 allocate_round sets sprint max_turns=3 on b_fast and omits on b_custom
            a1 = client.call(
                "portfolio",
                {
                    "action": "allocate_round",
                    "round_id": 2,
                    "branch_id": "b_fast",
                    "budget_cap": 0.0,
                    "eval_cap": 1,
                    "max_turns": 3,
                    "time_limit_s": 10.0,
                    "directives": "1-eval sprint check",
                },
            )
            assert a1["allocation"]["max_turns"] == 3
            assert a1["allocation"]["time_limit_s"] == pytest.approx(10.0)
            return _ok_result(ctx, "coord", text="allocated r2")

        client.call("decide", {"action": "stop", "rationale": "done"})
        return _ok_result(ctx, "coord", text="stopped")

    def _make_branch_agent(branch_id: str) -> _CallbackAgent:
        def _handler(ctx: AgentContext, _call_num: int, stop: threading.Event) -> SessionResult:
            observed_branch_ctxs.setdefault(branch_id, []).append(
                {
                    "model": ctx.model,
                    "max_turns": ctx.max_turns,
                    "prompt": ctx.system_prompt_override or "",
                }
            )
            if branch_id == "b_timed":
                t0 = time.monotonic()
                woke = stop.wait(timeout=5.0)
                slow_interrupted_at[branch_id] = time.monotonic() - t0
                assert woke, "Expected threading.Timer to interrupt b_timed within 5s"
                return _ok_result(ctx, f"branch-{branch_id}", status="interrupted", turns=1)
            return _ok_result(ctx, f"branch-{branch_id}", turns=1)

        return _CallbackAgent(f"branch-{branch_id}", _handler, session_mode="continuous")

    coord_agent = _CallbackAgent("coord", _coord_handler, session_mode="continuous")
    daemon = LabDaemon(paths, sandbox=BwrapSandbox(use_cgroups=False))
    engine = CampaignEngine(daemon)

    summary = engine.run_research(
        "coord",
        adapter=None,
        coordinator_adapter=coord_agent,
        branch_adapter_factory=_make_branch_agent,
        max_parallel_branches=1,
        model="default-base-model",
        max_turns=10,
    )
    assert summary.stop_reason == "agent_stop"

    # Invalid tier rejection listed configured tiers
    assert len(invalid_tier_errors) == 1
    assert "deep" in invalid_tier_errors[0] and "fast" in invalid_tier_errors[0]

    # Coordinator prompt surfaced tiers and min_evals_before_prune
    assert observed_coord_prompts
    r0_prompt = observed_coord_prompts[0]
    assert "`fast`=`model-fast-v1`" in r0_prompt
    assert "`deep`=`model-deep-v2`" in r0_prompt
    assert "--model-tier" in r0_prompt
    assert "--max-turns" in r0_prompt
    assert "--time-limit-s" in r0_prompt
    assert "at least 2 completed eval(s) before pruning" in r0_prompt

    # Branch context forwarding:
    # b_fast round 1: tier -> model-fast-v1, max_turns=min(10, 4)=4
    # b_fast round 2: tier -> model-fast-v1, max_turns=min(10, 3)=3
    assert len(observed_branch_ctxs["b_fast"]) == 2
    assert observed_branch_ctxs["b_fast"][0]["model"] == "model-fast-v1"
    assert observed_branch_ctxs["b_fast"][0]["max_turns"] == 4
    assert "max_turns=4" in observed_branch_ctxs["b_fast"][0]["prompt"]
    assert observed_branch_ctxs["b_fast"][1]["model"] == "model-fast-v1"
    assert observed_branch_ctxs["b_fast"][1]["max_turns"] == 3
    assert "max_turns=3" in observed_branch_ctxs["b_fast"][1]["prompt"]
    assert "time_limit_s=10s" in observed_branch_ctxs["b_fast"][1]["prompt"]

    # b_custom round 1: explicit model override wins, max_turns=min(10, 25)=10
    assert observed_branch_ctxs["b_custom"][0]["model"] == "explicit-frontier-model"
    assert observed_branch_ctxs["b_custom"][0]["max_turns"] == 10

    # b_timed round 1: inherits base model, interrupted swiftly by real threading.Timer
    assert observed_branch_ctxs["b_timed"][0]["model"] == "default-base-model"
    assert "time_limit_s=0.15s" in observed_branch_ctxs["b_timed"][0]["prompt"]
    assert "b_timed" in slow_interrupted_at
    assert slow_interrupted_at["b_timed"] < 2.0

    # Timed-out branch completed cleanly (NOT stuck in PENDING/running),
    # and BranchRecord model_tier/model_override persisted cleanly in SQLite.
    with LabDB(paths.db_path) as db:
        fast_br = db.get_branch("b_fast")
        assert fast_br is not None
        assert fast_br.model_tier == "fast"
        assert fast_br.model_override == "model-fast-v1"
        custom_br = db.get_branch("b_custom")
        assert custom_br is not None
        assert custom_br.model_tier is None
        assert custom_br.model_override == "explicit-frontier-model"
        timed_br = db.get_branch("b_timed")
        timed_alloc = db.get_round_allocation(1, "b_timed")
        assert timed_br is not None and timed_br.state == BranchState.COMPLETED
        assert timed_alloc is not None and timed_alloc.status == "completed"

    _, integrity = verify_lab_integrity(paths)
    assert integrity["policy_ok"] is True
    assert integrity["ledger_ok"] is True


def test_sprint_limits_and_episodic_turns(tmp_path: Path) -> None:
    """Validate sprint RPC bounds, status hydration, and multi-episode max_turns capping."""
    paths = LabPaths.for_lab("ep1", weave_home=tmp_path / "w")
    policy = CampaignPolicy(
        lab_id="ep1",
        exploration_mode=ExplorationMode.PORTFOLIO,
        portfolio_branches=2,
        max_parallel_branches=1,
        max_val_evals=10,
    )
    _init_portfolio_lab(paths, policy)

    observed_turns_caps: list[int | None] = []

    def _coord_handler(ctx: AgentContext, call_num: int, _stop: threading.Event) -> SessionResult:
        assert ctx.broker_sock is not None and ctx.broker_token is not None
        client = BrokerClient(ctx.broker_sock, ctx.broker_token)
        if call_num == 1:
            # Unknown tier when policy.branch_model_tiers is empty fails closed.
            with pytest.raises(RuntimeError, match="no branch_model_tiers"):
                client.call(
                    "portfolio",
                    {
                        "action": "create_branch",
                        "branch_id": "b_err1",
                        "display_name": "Err1",
                        "architecture_family": "cnn",
                        "budget_cap": 0.0,
                        "eval_cap": 1,
                        "model_tier": "fast",
                    },
                )
            for bad_kwargs in (
                {"max_turns": 0},
                {"max_turns": 501},
                {"max_turns": True},
                {"time_limit_s": 0.0},
                {"time_limit_s": -5.0},
            ):
                with pytest.raises(RuntimeError):
                    client.call(
                        "portfolio",
                        {
                            "action": "create_branch",
                            "branch_id": "b_err2",
                            "display_name": "Err2",
                            "architecture_family": "cnn",
                            "budget_cap": 0.0,
                            "eval_cap": 1,
                            **bad_kwargs,
                        },
                    )
            client.call(
                "portfolio",
                {
                    "action": "create_branch",
                    "branch_id": "b_ep",
                    "display_name": "Episodic Sprint",
                    "architecture_family": "cnn",
                    "budget_cap": 0.0,
                    "eval_cap": 5,
                    "max_turns": 5,
                    "time_limit_s": 30.0,
                },
            )
            status = client.call("portfolio", {"action": "status"})
            br_info = status["branches"][0]
            assert br_info["latest_allocation"]["max_turns"] == 5
            assert br_info["latest_allocation"]["time_limit_s"] == pytest.approx(30.0)
            return _ok_result(ctx, "coord")

        client.call("decide", {"action": "stop", "rationale": "done"})
        return _ok_result(ctx, "coord")

    def _branch_handler(ctx: AgentContext, call_num: int, _stop: threading.Event) -> SessionResult:
        observed_turns_caps.append(ctx.max_turns)
        # Mutate untracked scratch file so noop detector doesn't stop before max_turns cap
        (ctx.worktree_dir / f"step_{call_num}.txt").write_text(str(call_num), encoding="utf-8")
        # Episode 1 uses 2 turns, episode 2 uses 3 turns -> hits round max_turns=5!
        turns_used = 2 if call_num == 1 else 3
        return _ok_result(ctx, "branch-ep", turns=turns_used)

    daemon = LabDaemon(paths, sandbox=BwrapSandbox(use_cgroups=False))
    engine = CampaignEngine(daemon)
    summary = engine.run_research(
        "coord",
        coordinator_adapter=_CallbackAgent("coord", _coord_handler, session_mode="continuous"),
        branch_adapter_factory=lambda _bid: _CallbackAgent(
            "branch-ep", _branch_handler, session_mode="episodic"
        ),
        max_parallel_branches=1,
    )
    assert summary.stop_reason == "agent_stop"
    # Episode 1 got max_turns=5 (used 2) -> Episode 2 got remaining 3, then stopped.
    assert observed_turns_caps == [5, 3]


# ---------------------------------------------------------------------------
# 3. min_evals_before_prune trial protection guard
# ---------------------------------------------------------------------------


def test_min_evals_before_prune_blocks_premature_prune_and_allows_after_threshold_or_failure(
    tmp_path: Path,
) -> None:
    paths = LabPaths.for_lab("v030-prune-guard", weave_home=tmp_path / ".weave")
    policy = CampaignPolicy(
        lab_id="v030-prune-guard",
        exploration_mode=ExplorationMode.PORTFOLIO,
        portfolio_branches=3,
        max_parallel_branches=2,
        min_evals_before_prune=2,
    )
    _init_portfolio_lab(paths, policy)

    with LabDB(paths.db_path) as db:
        ws = WorkspaceManager(paths, lab_id=policy.lab_id, db=db)
        ledger = LedgerStore(paths, db, policy.feedback_mode)
        released_branches: list[str] = []
        stopped_branches: list[str] = []

        daemon = SimpleNamespace(
            paths=paths,
            policy=policy,
            db=db,
            ledger=ledger,
            workspace=ws,
            _active_round_id=0,
            _current_isolation_tier=lambda: IsolationTier.TIER_A_STRICT,
            _publish_event=lambda *_a, **_kw: None,
            request_branch_stop=lambda bid: stopped_branches.append(bid),
            cancel_branch_jobs=lambda _bid: 0,
            lease_manager=SimpleNamespace(
                release_branch_leases=lambda bid: (released_branches.append(bid) or 0)
            ),
            compute_live_spent=lambda: 0.0,
        )
        orch = PortfolioOrchestrator(daemon)

        orch.handle_portfolio(
            {
                "action": "create_branch",
                "branch_id": "b_trial",
                "display_name": "Trial Branch",
                "architecture_family": "cnn",
                "budget_cap": 0.0,
                "eval_cap": 3,
                "round_id": 1,
            }
        )
        orch.handle_portfolio(
            {
                "action": "create_branch",
                "branch_id": "b_failed",
                "display_name": "Failed Branch",
                "architecture_family": "ssm",
                "budget_cap": 0.0,
                "eval_cap": 3,
                "round_id": 1,
            }
        )

        # 0 evals completed -> blocked by protected trial window.
        with pytest.raises(
            PortfolioError,
            match=(
                r"protected trial window requires at least 2 eval\(s\) "
                r"before pruning \(completed: 0\)"
            ),
        ):
            orch.handle_portfolio(
                {
                    "action": "prune_branch",
                    "branch_id": "b_trial",
                    "rationale": "premature prune attempt",
                }
            )
        assert db.get_branch("b_trial").state == BranchState.PENDING  # type: ignore[union-attr]

        # 1 eval completed -> still blocked.
        db.increment_branch_usage("b_trial", eval_delta=1)
        with pytest.raises(
            PortfolioError,
            match=(
                r"protected trial window requires at least 2 eval\(s\) "
                r"before pruning \(completed: 1\)"
            ),
        ):
            orch.handle_portfolio(
                {
                    "action": "prune_branch",
                    "branch_id": "b_trial",
                    "rationale": "still premature",
                }
            )

        # 2 evals completed -> pruning now succeeds!
        db.increment_branch_usage("b_trial", eval_delta=1)
        res = orch.handle_portfolio(
            {
                "action": "prune_branch",
                "branch_id": "b_trial",
                "rationale": "underperformed after 2 evals",
            }
        )
        assert res["ok"] is True
        assert db.get_branch("b_trial").state == BranchState.PRUNED  # type: ignore[union-attr]

        # Failed branch with 0 evals is ALWAYS allowed to be pruned.
        db.update_branch_state("b_failed", BranchState.FAILED)
        res_fail = orch.handle_portfolio(
            {
                "action": "prune_branch",
                "branch_id": "b_failed",
                "rationale": "branch crashed repeatedly",
            }
        )
        assert res_fail["ok"] is True
        assert db.get_branch("b_failed").state == BranchState.PRUNED  # type: ignore[union-attr]

        # Re-pruning an already PRUNED branch (even with evals_used=0) does not raise.
        res_again = orch.handle_portfolio(
            {
                "action": "prune_branch",
                "branch_id": "b_failed",
                "rationale": "idempotent prune",
            }
        )
        assert res_again["ok"] is True


# ---------------------------------------------------------------------------
# 4. verified_evidence.md Pareto section + Model column + prompt hygiene
# ---------------------------------------------------------------------------


def test_verified_evidence_pareto_section_model_column_and_redaction(tmp_path: Path) -> None:
    policy_hib = CampaignPolicy(
        lab_id="pareto-lab",
        primary_metric="fragment_all.pearson_r",
        higher_is_better=True,
        exploration_mode=ExplorationMode.PORTFOLIO,
        portfolio_branches=3,
        max_parallel_branches=2,
        branch_model_tiers={"fast": "gpt-4o-mini", "deep": "o3"},
        min_evals_before_prune=2,
    )
    b_fast = BranchRecord(
        branch_id="b_fast",
        lab_id="pareto-lab",
        display_name="Fast CNN",
        architecture_family="dilated_cnn",
        state=BranchState.ROUND_COMPLETE,
        best_eval_id=1,
        evals_used=1,
        model_tier="fast",
        model_override="gpt-4o-mini",
    )
    b_deep = BranchRecord(
        branch_id="b_deep",
        lab_id="pareto-lab",
        display_name="Deep Transformer",
        architecture_family="transformer",
        state=BranchState.ROUND_COMPLETE,
        best_eval_id=2,
        evals_used=1,
        model_tier="deep",
        model_override="o3",
    )
    b_dom = BranchRecord(
        branch_id="b_dom",
        lab_id="pareto-lab",
        display_name="Dominated MLP",
        architecture_family="mlp",
        state=BranchState.ROUND_COMPLETE,
        best_eval_id=3,
        evals_used=1,
    )

    e1 = EvalReceipt(
        eval_id=1,
        lab_id="pareto-lab",
        branch_id="b_fast",
        round_id=1,
        phase="research",
        primary_metric="fragment_all.pearson_r",
        higher_is_better=True,
        primary_score=0.72,
        infer_s=0.8,
        ckpt_mb=4.0,
        git_commit="111111111111",
        created_at=datetime(2026, 12, 30, 1, 1, tzinfo=UTC),
    )
    e2 = EvalReceipt(
        eval_id=2,
        lab_id="pareto-lab",
        branch_id="b_deep",
        round_id=1,
        phase="research",
        primary_metric="fragment_all.pearson_r",
        higher_is_better=True,
        primary_score=0.85,
        infer_s=5.2,
        ckpt_mb=48.0,
        git_commit="222222222222",
        created_at=datetime(2026, 12, 30, 1, 2, tzinfo=UTC),
    )
    # Dominated by e1 (lower score, slower, larger)
    e3 = EvalReceipt(
        eval_id=3,
        lab_id="pareto-lab",
        branch_id="b_dom",
        round_id=1,
        phase="research",
        primary_metric="fragment_all.pearson_r",
        higher_is_better=True,
        primary_score=0.60,
        infer_s=3.0,
        ckpt_mb=20.0,
        git_commit="333333333333",
        created_at=datetime(2026, 12, 30, 1, 3, tzinfo=UTC),
    )
    decisions = [
        DecisionRecord(
            decision_id=1,
            lab_id="pareto-lab",
            branch_id="b_deep",
            round_id=1,
            action=DecisionAction.KEEP,
            eval_id=2,
            promoted=True,
            best_eval_id=2,
        )
    ]

    pareto = compute_pareto_frontier(
        [e1, e2, e3],
        primary_metric=policy_hib.primary_metric,
        higher_is_better=True,
        feedback_mode=FeedbackMode.FULL,
    )
    md = render_verified_evidence_markdown(
        lab_id="pareto-lab",
        policy=policy_hib,
        current_round=1,
        branches=[b_fast, b_deep, b_dom],
        sanitized_evals=[e1, e2, e3],
        decisions=decisions,
        pareto=pareto,
    )

    # Model column appears in Branch Standings when any branch specifies tier/override
    assert "| Branch | Family | Model | State |" in md
    assert "`fast` (`gpt-4o-mini`)" in md
    assert "`deep` (`o3`)" in md

    # Dedicated Pareto Frontier section immediately after Branch Standings
    idx_standings = md.index("## Branch Standings")
    idx_pareto = md.index("## Pareto Frontier (Score vs. Speed & Size)")
    idx_evals = md.index("## Recorded Sanitized Evaluations")
    assert idx_standings < idx_pareto < idx_evals

    pareto_block = md[idx_pareto:idx_evals]
    assert "| Branch | Family | Eval | Score | Infer (s) | Ckpt (MiB) |" in pareto_block
    assert "`b_deep`" in pareto_block and "#2" in pareto_block and "0.85" in pareto_block
    assert "`b_fast`" in pareto_block and "#1" in pareto_block and "0.72" in pareto_block
    assert "`b_dom`" not in pareto_block
    # Higher-is-better: 0.85 (#2) must come before 0.72 (#1)
    assert pareto_block.index("#2") < pareto_block.index("#1")

    # Lower-is-better ordering check (e.g. RMSE)
    policy_lib = policy_hib.model_copy(
        update={"primary_metric": "fragment_all.rmse", "higher_is_better": False}
    )
    e1_lib = e1.model_copy(
        update={
            "primary_metric": "fragment_all.rmse",
            "higher_is_better": False,
            "primary_score": 0.40,
        }
    )
    e2_lib = e2.model_copy(
        update={
            "primary_metric": "fragment_all.rmse",
            "higher_is_better": False,
            "primary_score": 0.25,
        }
    )
    pareto_lib = compute_pareto_frontier(
        [e1_lib, e2_lib],
        primary_metric="fragment_all.rmse",
        higher_is_better=False,
        feedback_mode=FeedbackMode.FULL,
    )
    md_lib = render_verified_evidence_markdown(
        lab_id="pareto-lab",
        policy=policy_lib,
        current_round=1,
        branches=[
            b_fast.model_copy(update={"model_tier": None, "model_override": None}),
            b_deep.model_copy(update={"model_tier": None, "model_override": None}),
        ],
        sanitized_evals=[e1_lib, e2_lib],
        decisions=[],
        pareto=pareto_lib,
    )
    # Without any model_tier/model_override, Model column is omitted cleanly
    assert "| Branch | Family | State |" in md_lib
    pareto_lib_block = md_lib[
        md_lib.index("## Pareto Frontier (Score vs. Speed & Size)") : md_lib.index(
            "## Recorded Sanitized Evaluations"
        )
    ]
    assert pareto_lib_block.index("#2") < pareto_lib_block.index("#1")

    # Empty Pareto case
    md_empty = render_verified_evidence_markdown(
        lab_id="pareto-lab",
        policy=policy_hib,
        current_round=0,
        branches=[],
        sanitized_evals=[],
        decisions=[],
        pareto={"redacted": False, "pareto_eval_ids": [], "pareto_branch_ids": []},
    )
    assert "_No Pareto-optimal evaluations recorded yet._" in md_empty

    # Redacted LADDER and THRESHOLDOUT modes MUST redact Pareto section and never leak scores
    for mode in (FeedbackMode.LADDER, FeedbackMode.THRESHOLDOUT):
        pol_red = policy_hib.model_copy(update={"feedback_mode": mode})
        e2_red = e2.model_copy(
            update={"primary_score": None, "redacted": True, "feedback_mode": mode}
        )
        pareto_red = compute_pareto_frontier(
            [e2_red],
            primary_metric=pol_red.primary_metric,
            higher_is_better=True,
            feedback_mode=mode,
        )
        md_red = render_verified_evidence_markdown(
            lab_id="pareto-lab",
            policy=pol_red,
            current_round=1,
            branches=[b_deep],
            sanitized_evals=[e2_red],
            decisions=[],
            pareto=pareto_red,
        )
        p_sec = md_red[
            md_red.index("## Pareto Frontier (Score vs. Speed & Size)") : md_red.index(
                "## Recorded Sanitized Evaluations"
            )
        ]
        assert "_Redacted (" in p_sec
        assert "0.85" not in p_sec
        assert "#2" not in p_sec

    # Prompt hygiene: build_runtime_prompt remains <= 220 words; coordinator prompt stays concise
    wt = tmp_path / "wt"
    wt.mkdir()
    ctx = AgentContext(
        lab_id="pareto-lab",
        session_mode="continuous",
        phase="research",
        worktree_dir=wt,
        host_state_dir=tmp_path / "state",
        initial_meter=MeterSnapshot(budget_unit="ccu"),
    )
    for host_flag in (False, True):
        rt = build_runtime_prompt(ctx, use_host_paths=host_flag)
        assert len(rt.split()) <= 220

    coord_p = build_coordinator_prompt(
        ctx,
        round_id=0,
        target_branches=3,
        max_parallel_branches=2,
        branch_model_tiers={"fast": "gpt-4o-mini", "deep": "o3"},
        min_evals_before_prune=2,
    )
    assert "`fast`=`gpt-4o-mini`" in coord_p
    assert "`deep`=`o3`" in coord_p
    assert "at least 2 completed eval(s) before pruning" in coord_p
    assert "checklist" not in coord_p.lower()
    assert "<system-reminder>" not in coord_p.lower()
    assert len(coord_p.split()) <= 300

    sprint_alloc = RoundAllocation(
        round_id=1,
        branch_id="b_fast",
        budget_cap=2.0,
        eval_cap=1,
        max_turns=6,
        time_limit_s=30.0,
    )
    br_prompt = build_branch_prompt(ctx, branch=b_fast, allocation=sprint_alloc)
    assert "max_turns=6" in br_prompt
    assert "time_limit_s=30s" in br_prompt


# ---------------------------------------------------------------------------
# 5. Multi-island cross-lab build_multi_lab_diversity_ensemble
# ---------------------------------------------------------------------------


def _make_verified_island_lab(
    base_dir: Path,
    *,
    lab_id: str,
    val_df: pd.DataFrame,
    task_name: str = "seq2function",
    primary_metric: str = "fragment_all.pearson_r",
    higher_is_better: bool = True,
) -> tuple[LabPaths, CampaignPolicy, PreparedSplitFiles]:
    paths = LabPaths.for_lab(lab_id, weave_home=base_dir / ".weave")
    paths.ensure_dirs()
    policy = CampaignPolicy(
        lab_id=lab_id,
        task_name=task_name,
        primary_metric=primary_metric,
        higher_is_better=higher_is_better,
        feedback_mode=FeedbackMode.FULL,
    )
    _write_policy(paths, policy)
    prepared = _make_minimal_splits(paths, val_df=val_df)
    prepared = prepared.model_copy(update={"task_name": task_name})
    atomic_write_text(
        paths.sealed_dir / "prepared_splits.json",
        prepared.model_dump_json(indent=2) + "\n",
        mode=0o600,
    )
    with LabDB(paths.db_path) as db:
        db.set_meta("prepared_splits", prepared.model_dump(mode="json"))
    return paths, policy, prepared


def _record_verified_island_eval(
    paths: LabPaths,
    policy: CampaignPolicy,
    *,
    eval_id: int,
    val_df: pd.DataFrame,
    y_pred: np.ndarray,
    branch_id: str,
    infer_s: float = 1.2,
    ckpt_mb: float = 8.0,
    write_manifest: bool = True,
) -> EvalReceipt:
    ev_dir = paths.archive_dir / f"eval_{eval_id:04d}"
    ev_dir.mkdir(parents=True, exist_ok=True)
    preds_path = ev_dir / "val_preds_unpermuted.parquet"
    pd.DataFrame(
        {"row_id": val_df["row_id"].tolist(), "y": np.asarray(y_pred, dtype=np.float64)}
    ).to_parquet(preds_path, index=False)

    y_true = val_df["y"].to_numpy(dtype=np.float64)
    sig = build_streaming_error_signature(y_true, y_pred)
    save_error_signature(ev_dir / "error_signature.npz", sig)

    code_sha = "c" * 64
    ckpt_sha: str | None = "d" * 64
    if write_manifest:
        code_dir = ev_dir / "code_snapshot"
        code_dir.mkdir(parents=True, exist_ok=True)
        (code_dir / "predict.py").write_text(
            f"# {policy.lab_id} eval {eval_id}\n", encoding="utf-8"
        )
        code_sha = hash_directory_tree(code_dir)

        ckpt_dir = ev_dir / "checkpoint"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        (ckpt_dir / "weights.bin").write_bytes(f"{policy.lab_id}:{eval_id}".encode())
        ckpt_sha = hash_directory_tree(ckpt_dir)

        env_dir = ev_dir / "env"
        env_dir.mkdir(parents=True, exist_ok=True)
        manifest = EvalArchiveManifest(
            eval_id=eval_id,
            archive_dir=ev_dir,
            code_snapshot_dir=code_dir,
            code_tree_sha256=code_sha,
            checkpoint_dir=ckpt_dir,
            checkpoint_sha256=ckpt_sha,
            env_dir=env_dir,
            git_commit=f"{eval_id:040x}",
        )
        atomic_write_text(
            ev_dir / "manifest.json",
            manifest.model_dump_json(indent=2) + "\n",
            mode=0o600,
        )

    score = pearson_r(y_true, y_pred)
    rec = EvalReceipt(
        eval_id=eval_id,
        lab_id=policy.lab_id,
        branch_id=branch_id,
        round_id=1,
        phase="research",
        primary_metric=policy.primary_metric,
        higher_is_better=policy.higher_is_better,
        primary_score=score,
        feedback_mode=policy.feedback_mode,
        redacted=False,
        infer_s=infer_s,
        ckpt_mb=ckpt_mb,
        git_commit=f"{eval_id:040x}",
        code_tree_sha256=code_sha,
        checkpoint_sha256=ckpt_sha,
    )
    with LabDB(paths.db_path) as db:
        ledger = LedgerStore(paths, db, policy.feedback_mode)
        ledger.append_eval(rec)
    return rec


def test_single_lab_ensemble_spec_sha256_backwards_compatible() -> None:
    """Single-lab EnsembleSpec digests stay identical when multi-lab fields are default."""
    legacy_dict: dict[str, Any] = {
        "schema_version": 1,
        "ensemble_id": "ens-legacy-1",
        "lab_id": "single-lab",
        "task_name": "seq2function",
        "primary_metric": "fragment_all.pearson_r",
        "higher_is_better": True,
        "method": "caruana",
        "max_members": 3,
        "members": [
            {
                "eval_id": 1,
                "branch_id": "b1",
                "weight": 1.0,
                "val_primary_score": 0.75,
                "git_commit": "a" * 40,
                "code_tree_sha256": "b" * 64,
                "checkpoint_sha256": "c" * 64,
                "archive_dir": "/tmp/archive/eval_0001",
                "infer_s": 1.5,
                "ckpt_mb": 10.0,
            }
        ],
        "val_cv_score": 0.75,
        "val_in_sample_score": 0.75,
        "best_single_eval_id": 1,
        "best_single_val_score": 0.75,
        "val_gain_over_best_single": 0.0,
        "mean_pairwise_error_corr": None,
        "total_infer_s": 1.5,
        "total_ckpt_mb": 10.0,
        "created_at": "2026-12-20T00:00:00Z",
    }
    legacy_sha = hashlib.sha256(canonical_json(legacy_dict).encode("utf-8")).hexdigest()
    legacy_dict["spec_sha256"] = legacy_sha

    loaded = EnsembleSpec.model_validate(legacy_dict)
    assert loaded.best_single_source_lab_id is None
    assert loaded.source_lab_ids == []
    assert loaded.members[0].source_lab_id is None
    assert loaded.compute_spec_sha256() == legacy_sha
    assert compute_ensemble_spec_sha256(legacy_dict) == legacy_sha

    # Setting multi-lab fields changes the canonical SHA-256.
    multi_member = EnsembleMemberSpec(
        **{**loaded.members[0].model_dump(), "source_lab_id": "island-a"}
    )
    multi_spec = loaded.model_copy(
        update={
            "members": [multi_member],
            "best_single_source_lab_id": "island-a",
            "source_lab_ids": ["island-a", "island-b"],
        }
    )
    assert multi_spec.compute_spec_sha256() != legacy_sha


def test_build_multi_lab_diversity_ensemble_colliding_eval_ids_and_fail_closed_checks(
    tmp_path: Path,
) -> None:
    rng = np.random.default_rng(2026)
    n_rows = 120
    alphabet = np.array(list("ACGT"))
    seqs = ["".join(rng.choice(alphabet, size=24).tolist()) for _ in range(n_rows)]
    y_true = np.sin(np.linspace(0.0, 6.0 * math.pi, n_rows)) + 0.4 * rng.normal(size=n_rows)
    shared_val_df = pd.DataFrame(
        {
            "row_id": [f"v{i:04d}" for i in range(n_rows)],
            "sequence": seqs,
            "feat_id": [f"feat_{i % 20:02d}" for i in range(n_rows)],
            "y": y_true.astype(np.float64),
        }
    )

    island_a_paths, island_a_pol, _ = _make_verified_island_lab(
        tmp_path, lab_id="island-a", val_df=shared_val_df
    )
    island_b_paths, island_b_pol, _ = _make_verified_island_lab(
        tmp_path, lab_id="island-b", val_df=shared_val_df
    )
    meta_out_paths = LabPaths.for_lab("meta-ens", weave_home=tmp_path / ".weave")
    meta_out_paths.ensure_dirs()

    # Complementary specialists in different islands BOTH at eval_id=1!
    err_a = rng.normal(0.0, 0.75, size=n_rows)
    err_b = rng.normal(0.0, 0.30, size=n_rows)
    err_c = rng.normal(0.0, 0.65, size=n_rows)
    pred_island_a_1 = y_true + err_a
    pred_island_b_1 = y_true - 0.92 * err_a + err_b
    pred_island_b_2 = y_true + err_c
    pred_noise = rng.normal(0.0, 1.8, size=n_rows)

    rec_a1 = _record_verified_island_eval(
        island_a_paths,
        island_a_pol,
        eval_id=1,
        val_df=shared_val_df,
        y_pred=pred_island_a_1,
        branch_id="b_cnn",
        infer_s=1.1,
        ckpt_mb=7.0,
    )
    _record_verified_island_eval(
        island_a_paths,
        island_a_pol,
        eval_id=2,
        val_df=shared_val_df,
        y_pred=pred_noise,
        branch_id="b_noise_a",
        infer_s=0.5,
        ckpt_mb=2.0,
    )
    rec_b1 = _record_verified_island_eval(
        island_b_paths,
        island_b_pol,
        eval_id=1,  # Intentional collision with island-a#1!
        val_df=shared_val_df,
        y_pred=pred_island_b_1,
        branch_id="b_ssm",
        infer_s=2.4,
        ckpt_mb=16.0,
    )
    rec_b2 = _record_verified_island_eval(
        island_b_paths,
        island_b_pol,
        eval_id=2,
        val_df=shared_val_df,
        y_pred=pred_island_b_2,
        branch_id="b_unet",
        infer_s=1.8,
        ckpt_mb=11.0,
    )

    assert (
        rec_a1.primary_score is not None
        and rec_b1.primary_score is not None
        and rec_b2.primary_score is not None
    )
    best_single_across_islands = max(
        rec_a1.primary_score, rec_b1.primary_score, rec_b2.primary_score
    )

    for method in ("caruana", "simplex", "equal"):
        spec = build_multi_lab_diversity_ensemble(
            [island_a_paths, island_b_paths],
            output_lab_paths=meta_out_paths,
            method=method,
            max_members=3,
            n_cv_folds=5,
            ensemble_id=f"multi-{method}",
            seed=42,
        )
        assert spec.lab_id == "meta-ens"
        assert spec.source_lab_ids == ["island-a", "island-b"]
        assert spec.best_single_eval_id in {1, 2}
        assert spec.best_single_source_lab_id in {"island-a", "island-b"}
        member_pairs = {(m.source_lab_id, m.eval_id) for m in spec.members}
        assert ("island-a", 1) in member_pairs
        assert ("island-b", 1) in member_pairs
        assert ("island-a", 2) not in member_pairs
        assert sum(m.weight for m in spec.members) == pytest.approx(1.0, abs=1e-6)

        # Cross-island blend strictly beats BOTH islands' best single models on OOF CV!
        assert spec.val_cv_score is not None
        assert spec.val_cv_score > best_single_across_islands + 0.05
        assert spec.val_gain_over_best_single is not None
        assert spec.val_gain_over_best_single > 0.05

        # Atomic persistence & SHA-256 verification round-trip.
        saved_path = meta_out_paths.ensembles_dir / f"multi-{method}.json"
        assert saved_path.is_file()
        assert stat.S_IMODE(saved_path.lstat().st_mode) == 0o600
        reloaded = load_ensemble_spec(saved_path)
        assert reloaded.spec_sha256 == spec.spec_sha256
        assert reloaded.source_lab_ids == ["island-a", "island-b"]

    # Tampering with source_lab_ids in saved JSON must fail SHA-256 verification.
    tampered_path = meta_out_paths.ensembles_dir / "tampered.json"
    tampered_data = json.loads(
        (meta_out_paths.ensembles_dir / "multi-caruana.json").read_text(encoding="utf-8")
    )
    tampered_data["source_lab_ids"] = ["island-a", "evil-island"]
    tampered_path.write_text(json.dumps(tampered_data), encoding="utf-8")
    with pytest.raises(EnsembleError, match="SHA-256"):
        load_ensemble_spec(tampered_path)

    # min_gain threshold fallback returns single best model when gain < min_gain.
    strict_spec = build_multi_lab_diversity_ensemble(
        [island_a_paths, island_b_paths],
        output_lab_paths=meta_out_paths,
        method="caruana",
        max_members=3,
        n_cv_folds=5,
        ensemble_id="multi-high-min-gain",
        min_gain=0.95,
    )
    assert len(strict_spec.members) == 1
    assert strict_spec.members[0].weight == pytest.approx(1.0)
    assert strict_spec.val_gain_over_best_single == pytest.approx(0.0)

    # Default output_lab_paths writes into lab_paths_list[0].ensembles_dir.
    default_out_spec = build_multi_lab_diversity_ensemble(
        [island_a_paths, island_b_paths],
        method="caruana",
        ensemble_id="multi-default-out",
    )
    assert default_out_spec.lab_id == "island-a"
    assert (island_a_paths.ensembles_dir / "multi-default-out.json").is_file()

    # Fail-closed #1: Mismatched val_labels SHA-256 rejected with EnsembleError.
    diff_val_df = shared_val_df.copy()
    diff_val_df.loc[0, "y"] = float(diff_val_df.loc[0, "y"]) + 10.0
    island_diff_val, pol_dv, _ = _make_verified_island_lab(
        tmp_path, lab_id="island-diff-val", val_df=diff_val_df
    )
    _record_verified_island_eval(
        island_diff_val,
        pol_dv,
        eval_id=1,
        val_df=diff_val_df,
        y_pred=pred_island_b_1,
        branch_id="b1",
    )
    with pytest.raises(EnsembleError, match="val_labels SHA-256 mismatch"):
        build_multi_lab_diversity_ensemble([island_a_paths, island_diff_val], persist=False)

    # Fail-closed #2: Mismatched task_name rejected with EnsembleError.
    island_diff_task, _pol_dt, _ = _make_verified_island_lab(
        tmp_path,
        lab_id="island-diff-task",
        val_df=shared_val_df,
        task_name="seq2initiation",
        primary_metric="profile.geom_mean",
    )
    with pytest.raises(EnsembleError, match="task_name mismatch"):
        build_multi_lab_diversity_ensemble([island_a_paths, island_diff_task], persist=False)

    # Fail-closed #2b: Mismatched primary_metric rejected with EnsembleError.
    island_diff_metric, _pol_dm, _ = _make_verified_island_lab(
        tmp_path,
        lab_id="island-diff-metric",
        val_df=shared_val_df,
        primary_metric="fragment_all.rmse",
        higher_is_better=False,
    )
    with pytest.raises(EnsembleError, match="primary_metric mismatch"):
        build_multi_lab_diversity_ensemble([island_a_paths, island_diff_metric], persist=False)

    # Fail-closed #3: Duplicate lab_id rejected with EnsembleError.
    with pytest.raises(EnsembleError, match="Duplicate island lab_id"):
        build_multi_lab_diversity_ensemble([island_a_paths, island_a_paths], persist=False)

    # Fail-closed #4: Tampered code_snapshot inside an island archive rejected with EnsembleError.
    island_tampered_arch, pol_ta, _ = _make_verified_island_lab(
        tmp_path, lab_id="island-tampered-arch", val_df=shared_val_df
    )
    _record_verified_island_eval(
        island_tampered_arch,
        pol_ta,
        eval_id=1,
        val_df=shared_val_df,
        y_pred=pred_island_b_1,
        branch_id="b1",
    )
    (island_tampered_arch.archive_dir / "eval_0001" / "code_snapshot" / "predict.py").write_text(
        "# tampered\n", encoding="utf-8"
    )
    with pytest.raises(EnsembleError, match="code_snapshot SHA-256 mismatch"):
        build_multi_lab_diversity_ensemble(
            [island_a_paths, island_tampered_arch], persist=False
        )

    # Fail-closed #5: Symlinked val_labels rejected with EnsembleError.
    island_sym, pol_sym, _ = _make_verified_island_lab(
        tmp_path, lab_id="island-sym", val_df=shared_val_df
    )
    _record_verified_island_eval(
        island_sym, pol_sym, eval_id=1, val_df=shared_val_df, y_pred=pred_island_b_1, branch_id="b1"
    )
    sym_target = tmp_path / "external_labels.parquet"
    shared_val_df.to_parquet(sym_target, index=False)
    lbl_path = island_sym.sealed_dir / "val_labels.parquet"
    lbl_path.unlink()
    lbl_path.symlink_to(sym_target)
    with pytest.raises(EnsembleError, match="Symlink"):
        build_multi_lab_diversity_ensemble([island_a_paths, island_sym], persist=False)

    # Fail-closed #6: Tampered policy.json fails verify_lab_integrity -> EnsembleError.
    island_bad_pol, _pol_bp, _ = _make_verified_island_lab(
        tmp_path, lab_id="island-bad-pol", val_df=shared_val_df
    )
    island_bad_pol.policy_sha256_path.write_text("0" * 64 + "  policy.json\n", encoding="utf-8")
    with pytest.raises(EnsembleError, match="integrity check failed"):
        build_multi_lab_diversity_ensemble([island_a_paths, island_bad_pol], persist=False)


# ---------------------------------------------------------------------------
# 6. N-M1: Sprint `max_turns` exit rolls back dirty tracked edits cleanly
# ---------------------------------------------------------------------------


def test_sprint_max_turns_exit_rolls_back_dirty_tracked_edits(tmp_path: Path) -> None:
    """When a sprint branch hits `max_turns` with uncommitted tracked changes and no decision,
    `_run_branch_round` rolls back the dirty edit cleanly and logs `max_turns/dirty_exit`.
    """
    paths = LabPaths.for_lab("mt1", weave_home=tmp_path / "w")
    policy = CampaignPolicy(
        lab_id="mt1",
        exploration_mode=ExplorationMode.PORTFOLIO,
        portfolio_branches=2,
        max_parallel_branches=1,
        max_val_evals=10,
    )
    _init_portfolio_lab(paths, policy)

    def _coord_handler(ctx: AgentContext, call_num: int, _stop: threading.Event) -> SessionResult:
        assert ctx.broker_sock is not None and ctx.broker_token is not None
        client = BrokerClient(ctx.broker_sock, ctx.broker_token)
        if call_num == 1:
            client.call(
                "portfolio",
                {
                    "action": "create_branch",
                    "branch_id": "b_mt_status",
                    "display_name": "MaxTurns Status Branch",
                    "architecture_family": "cnn",
                    "budget_cap": 0.0,
                    "eval_cap": 2,
                    "max_turns": 3,
                },
            )
            client.call(
                "portfolio",
                {
                    "action": "create_branch",
                    "branch_id": "b_mt_count",
                    "display_name": "MaxTurns Count Branch",
                    "architecture_family": "ssm",
                    "budget_cap": 0.0,
                    "eval_cap": 2,
                    "max_turns": 3,
                },
            )
            return _ok_result(ctx, "coord")
        client.call("decide", {"action": "stop", "rationale": "done"})
        return _ok_result(ctx, "coord")

    def _make_branch_agent(branch_id: str) -> _CallbackAgent:
        if branch_id == "b_mt_status":
            def _h_status(
                ctx: AgentContext, _call_num: int, _stop: threading.Event
            ) -> SessionResult:
                (ctx.worktree_dir / "train.py").write_text(
                    "print('dirty edit on max_turns status')\n", encoding="utf-8"
                )
                return _ok_result(ctx, "branch-b_mt_status", status="max_turns", turns=3)

            return _CallbackAgent("branch-b_mt_status", _h_status, session_mode="continuous")

        def _h_count(
            ctx: AgentContext, call_num: int, _stop: threading.Event
        ) -> SessionResult:
            if call_num == 1:
                (ctx.worktree_dir / "scratch_note.txt").write_text("ep1\n", encoding="utf-8")
                return _ok_result(ctx, "branch-b_mt_count", status="completed", turns=1)
            (ctx.worktree_dir / "train.py").write_text(
                "print('dirty edit on round_turns_used >= max_turns')\n", encoding="utf-8"
            )
            return _ok_result(ctx, "branch-b_mt_count", status="completed", turns=2)

        return _CallbackAgent("branch-b_mt_count", _h_count, session_mode="episodic")

    daemon = LabDaemon(paths, sandbox=BwrapSandbox(use_cgroups=False))
    engine = CampaignEngine(daemon)
    summary = engine.run_research(
        "coord",
        coordinator_adapter=_CallbackAgent("coord", _coord_handler, session_mode="continuous"),
        branch_adapter_factory=_make_branch_agent,
        max_parallel_branches=1,
    )
    assert summary.stop_reason == "agent_stop"

    # Both branch worktrees MUST have their dirty tracked edits rolled back to starter commit.
    for bid in ("b_mt_status", "b_mt_count"):
        b_wt = paths.branch_worktree_dir(bid)
        assert (b_wt / "train.py").read_text(encoding="utf-8") == "print('starter')\n"
        assert engine._has_uncommitted_tracked_changes(worktree_dir=b_wt) is False

    # Ledger must record `crash` events with `reason="max_turns/dirty_exit"` for both branches.
    crash_entries = [
        json.loads(line)
        for line in paths.ledger_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    mt_crashes = [
        e["payload"]
        for e in crash_entries
        if e.get("kind") == "crash"
        and e.get("payload", {}).get("reason") == "max_turns/dirty_exit"
    ]
    assert {p["branch_id"] for p in mt_crashes} == {"b_mt_status", "b_mt_count"}
    assert all(p.get("rollback_commit") for p in mt_crashes)

    _, integrity = verify_lab_integrity(paths)
    assert integrity["policy_ok"] is True
    assert integrity["ledger_ok"] is True


# ---------------------------------------------------------------------------
# 7. N-L4: CLI `weave ensemble --labs` ignores CWD `./<lab_id>/policy.json` shadowing
# ---------------------------------------------------------------------------


def test_cli_ensemble_labs_ignores_cwd_shadowing_for_bare_lab_ids(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Bare `--labs island-a,island-b` resolves strictly via `LabPaths.for_lab`, never shadowed
    by an unrelated `./island-a/policy.json` or `./island-b` symlink in CWD.
    """
    from typer.testing import CliRunner

    from weave.cli.app import app

    rng = np.random.default_rng(77)
    n_rows = 40
    alphabet = np.array(list("ACGT"))
    seqs = ["".join(rng.choice(alphabet, size=24).tolist()) for _ in range(n_rows)]
    y_true = np.sin(np.linspace(0.0, 4.0 * math.pi, n_rows))
    val_df = pd.DataFrame(
        {
            "row_id": [f"v{i:04d}" for i in range(n_rows)],
            "sequence": seqs,
            "feat_id": [f"f{i % 5}" for i in range(n_rows)],
            "y": y_true.astype(np.float64),
        }
    )

    weave_home = tmp_path / ".weave"
    island_a, pol_a, _ = _make_verified_island_lab(tmp_path, lab_id="island-a", val_df=val_df)
    island_b, pol_b, _ = _make_verified_island_lab(tmp_path, lab_id="island-b", val_df=val_df)
    _record_verified_island_eval(
        island_a, pol_a, eval_id=1, val_df=val_df, y_pred=y_true + 0.2, branch_id="b1"
    )
    _record_verified_island_eval(
        island_b, pol_b, eval_id=1, val_df=val_df, y_pred=y_true - 0.2, branch_id="b1"
    )

    # Create unrelated CWD containing a decoy `./island-a/policy.json` and symlink `./island-b`.
    shadow_cwd = tmp_path / "unrelated_cwd"
    (shadow_cwd / "island-a").mkdir(parents=True, exist_ok=True)
    (shadow_cwd / "island-a" / "policy.json").write_text('{"decoy": true}\n', encoding="utf-8")
    (shadow_cwd / "island-b").symlink_to(tmp_path / "nonexistent_target")

    monkeypatch.chdir(shadow_cwd)
    runner = CliRunner()
    res = runner.invoke(
        app,
        [
            "ensemble",
            "--labs",
            "island-a,island-b",
            "--labs-root",
            str(weave_home),
            "--method",
            "equal",
            "--json",
        ],
    )
    assert res.exit_code == 0, res.output
    payload = json.loads(res.output)
    assert payload["source_lab_ids"] == ["island-a", "island-b"]

    # Explicit relative path `./island-a` IS treated as a path and rejected for escaping labs_root.
    res_rel = runner.invoke(
        app,
        [
            "ensemble",
            "--labs",
            "./island-a,island-b",
            "--labs-root",
            str(weave_home),
            "--method",
            "equal",
            "--json",
        ],
    )
    assert res_rel.exit_code != 0
    assert "must reside directly under" in " ".join(res_rel.output.split())
