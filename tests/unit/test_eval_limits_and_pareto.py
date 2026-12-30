"""Unit tests for opt-in Zone 1 eval_limits and passive Pareto-frontier tagging."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from weave.lab.db import LabDB
from weave.lab.ledger import LedgerStore, redact_eval_receipt
from weave.lab.pareto import compute_pareto_frontier
from weave.lab.workspace import WorkspaceManager
from weave.paths import LabPaths
from weave.types import (
    CampaignPolicy,
    DecisionAction,
    EvalLimits,
    EvalReceipt,
    FeedbackMode,
    canonical_json,
    check_eval_limits,
    has_limit_violation,
)


def _make_eval(
    eval_id: int,
    score: float | None,
    *,
    branch_id: str | None = "b1",
    infer_s: float = 1.0,
    ckpt_mb: float = 10.0,
    higher_is_better: bool = True,
    feedback_mode: FeedbackMode = FeedbackMode.FULL,
    redacted: bool = False,
    audit_flags: list[str] | None = None,
) -> EvalReceipt:
    return EvalReceipt(
        eval_id=eval_id,
        lab_id="lim-lab",
        branch_id=branch_id,
        round_id=1,
        phase="research",
        primary_metric="fragment_all.pearson_r",
        higher_is_better=higher_is_better,
        primary_score=score,
        feedback_mode=feedback_mode,
        redacted=redacted,
        infer_s=infer_s,
        ckpt_mb=ckpt_mb,
        audit_flags=audit_flags or [],
    )


def test_campaign_policy_canonical_sha256_omits_empty_eval_limits() -> None:
    base_policy = CampaignPolicy(lab_id="compat-lab")
    dumped_without = base_policy.model_dump(mode="json")
    for key in (
        "exploration_mode",
        "portfolio_branches",
        "max_parallel_branches",
        "portfolio_schedule",
        "coordinator_wake_every",
        "min_evals_before_prune",
        "branch_model_tiers",
        "portfolio_branch_specs",
        "shared_eda_enabled",
        "eval_limits",
    ):
        dumped_without.pop(key, None)
    expected_legacy_sha = hashlib.sha256(
        canonical_json(dumped_without).encode("utf-8")
    ).hexdigest()
    assert base_policy.canonical_sha256() == expected_legacy_sha
    assert '"eval_limits"' not in base_policy.canonical_json()

    constrained = CampaignPolicy(
        lab_id="compat-lab",
        eval_limits=EvalLimits(max_infer_s=15.0, metric_floors={"rc_consistency": 0.9}),
    )
    assert constrained.canonical_sha256() != expected_legacy_sha
    assert '"eval_limits"' in constrained.canonical_json()


def test_check_eval_limits_resource_and_nested_secondary_metrics() -> None:
    limits = EvalLimits(
        max_infer_s=10.0,
        max_ckpt_mb=50.0,
        metric_floors={"rc_consistency": 0.90, "fragment_all.spearman_r": 0.65},
        metric_ceilings={"fragment_all.rmse": 0.40},
    )
    ok_flags = check_eval_limits(
        limits,
        infer_s=8.5,
        ckpt_mb=40.0,
        secondary_metrics={
            "rc_consistency": 0.95,
            "fragment_all": {"spearman_r": 0.72, "rmse": 0.35},
        },
    )
    assert ok_flags == []
    assert not has_limit_violation(ok_flags)

    bad_flags = check_eval_limits(
        limits,
        infer_s=12.5,
        ckpt_mb=65.0,
        secondary_metrics={
            "rc_consistency": 0.82,
            "fragment_all": {"spearman_r": None, "rmse": 0.45},
        },
    )
    assert has_limit_violation(bad_flags)
    assert "limit_exceeded:max_infer_s" in bad_flags
    assert "limit_exceeded:max_ckpt_mb" in bad_flags
    assert "limit_exceeded:metric_floor:rc_consistency" in bad_flags
    assert "limit_exceeded:metric_floor:fragment_all.spearman_r" in bad_flags
    assert "limit_exceeded:metric_ceiling:fragment_all.rmse" in bad_flags


def test_redact_eval_receipt_strips_metric_limit_flags_but_keeps_resource_flags() -> None:
    raw = _make_eval(
        1,
        0.75,
        feedback_mode=FeedbackMode.LADDER,
        audit_flags=[
            "limit_exceeded:max_infer_s",
            "limit_exceeded:max_ckpt_mb",
            "limit_exceeded:metric_floor:rc_consistency",
            "limit_exceeded:metric_ceiling:fragment_all.rmse",
            "calibration_warning",
        ],
    )
    redacted = redact_eval_receipt(raw, FeedbackMode.LADDER)
    assert "limit_exceeded:max_infer_s" in redacted.audit_flags
    assert "limit_exceeded:max_ckpt_mb" in redacted.audit_flags
    assert "calibration_warning" in redacted.audit_flags
    assert "limit_exceeded:metric_floor:rc_consistency" not in redacted.audit_flags
    assert "limit_exceeded:metric_ceiling:fragment_all.rmse" not in redacted.audit_flags


def test_workspace_decision_blocks_auto_and_explicit_promote_on_limit_violation(
    tmp_path: Path,
) -> None:
    paths = LabPaths.for_lab("lim-lab", weave_home=tmp_path / ".weave")
    paths.ensure_dirs()
    db = LabDB(paths.db_path)
    try:
        ws = WorkspaceManager(paths, lab_id="lim-lab", db=db)
        ws.init_greenfield({})
        ledger = LedgerStore(paths, db, FeedbackMode.FULL)

        ev_good = _make_eval(1, 0.70, branch_id=None, infer_s=4.0, ckpt_mb=10.0)
        ev_viol = _make_eval(
            2,
            0.85,
            branch_id=None,
            infer_s=45.0,
            ckpt_mb=10.0,
            audit_flags=["limit_exceeded:max_infer_s"],
        )
        ledger.append_eval(ev_good)
        ledger.append_eval(ev_viol)

        dec1 = ws.apply_decision(
            DecisionAction.KEEP,
            "baseline good model",
            eval_id=1,
            primary_metric="fragment_all.pearson_r",
            higher_is_better=True,
        )
        ledger.append_decision(dec1)
        assert dec1.promoted is True
        assert dec1.best_eval_id == 1

        # Auto-promotion must NOT promote limit-violating eval #2 even though 0.85 > 0.70.
        dec2 = ws.apply_decision(
            DecisionAction.KEEP,
            "slower model kept for study",
            eval_id=2,
            promote=False,
            primary_metric="fragment_all.pearson_r",
            higher_is_better=True,
        )
        assert dec2.promoted is False
        assert dec2.best_eval_id == 1

        # Explicit --promote MUST fail closed on a limit-violating eval.
        with pytest.raises(ValueError, match="limit_exceeded"):
            ws.apply_decision(
                DecisionAction.KEEP,
                "trying to force promote",
                eval_id=2,
                promote=True,
                primary_metric="fragment_all.pearson_r",
                higher_is_better=True,
            )
    finally:
        db.close()


def test_compute_pareto_frontier_dominance_ties_and_redaction() -> None:
    evals = [
        # Fast, lower score -> Pareto optimal on score vs infer_s & ckpt_mb
        _make_eval(1, 0.70, branch_id="b_fast", infer_s=1.0, ckpt_mb=5.0),
        # Dominated by #1 (same score, slower, larger)
        _make_eval(2, 0.70, branch_id="b_dom", infer_s=3.0, ckpt_mb=20.0),
        # High score, slower, large -> Pareto optimal on score
        _make_eval(3, 0.80, branch_id="b_heavy", infer_s=5.0, ckpt_mb=40.0),
        # Mid score, fast, tiny -> Pareto optimal on ckpt_mb & infer_s
        _make_eval(4, 0.75, branch_id="b_mid", infer_s=2.0, ckpt_mb=4.0),
        # Violates limit -> MUST be excluded from Pareto frontier even with score 0.99!
        _make_eval(
            5,
            0.99,
            branch_id="b_illegal",
            infer_s=0.5,
            ckpt_mb=1.0,
            audit_flags=["limit_exceeded:metric_floor:rc_consistency"],
        ),
    ]
    pf = compute_pareto_frontier(
        evals,
        primary_metric="fragment_all.pearson_r",
        higher_is_better=True,
        feedback_mode=FeedbackMode.FULL,
    )
    assert pf["redacted"] is False
    infer_ids = [pt["eval_id"] for pt in pf["score_vs_infer_s"]]
    ckpt_ids = [pt["eval_id"] for pt in pf["score_vs_ckpt_mb"]]
    assert infer_ids == [1, 4, 3]
    assert ckpt_ids == [4, 3]
    assert 2 not in pf["pareto_eval_ids"]
    assert 5 not in pf["pareto_eval_ids"]
    assert set(pf["pareto_branch_ids"]) == {"b_fast", "b_mid", "b_heavy"}

    # Lower-is-better metric direction check
    low_evals = [
        _make_eval(1, 0.50, branch_id="b1", infer_s=1.0, ckpt_mb=5.0, higher_is_better=False),
        _make_eval(2, 0.30, branch_id="b2", infer_s=2.0, ckpt_mb=10.0, higher_is_better=False),
        _make_eval(3, 0.40, branch_id="b3", infer_s=3.0, ckpt_mb=12.0, higher_is_better=False),
    ]
    pf_low = compute_pareto_frontier(
        low_evals,
        primary_metric="fragment_all.pearson_r",
        higher_is_better=False,
        feedback_mode=FeedbackMode.FULL,
    )
    assert [pt["eval_id"] for pt in pf_low["score_vs_infer_s"]] == [1, 2]

    # Strict redaction under LADDER / THRESHOLDOUT
    pf_lad = compute_pareto_frontier(
        evals,
        primary_metric="fragment_all.pearson_r",
        higher_is_better=True,
        feedback_mode=FeedbackMode.LADDER,
        has_redacted_evals=True,
    )
    assert pf_lad["redacted"] is True
    assert pf_lad["pareto_eval_ids"] == []
    assert pf_lad["score_vs_infer_s"] == []

    pf_thr = compute_pareto_frontier(
        evals,
        primary_metric="fragment_all.pearson_r",
        higher_is_better=True,
        feedback_mode=FeedbackMode.THRESHOLDOUT,
    )
    assert pf_thr["redacted"] is True
    assert pf_thr["pareto_branch_ids"] == []


def test_grader_build_agent_receipt_ladder_and_thresholdout_limit_redaction(
    tmp_path: Path,
) -> None:
    import numpy as np

    from weave.lab.grader import BlindedGrader

    def _make_grader(mode: FeedbackMode) -> tuple[BlindedGrader, LabDB]:
        paths = LabPaths.for_lab(f"g-{mode.value}", weave_home=tmp_path / f".weave_{mode.value}")
        paths.ensure_dirs()
        db = LabDB(paths.db_path)
        ledger = LedgerStore(paths, db, mode)
        policy = CampaignPolicy(
            lab_id=f"g-{mode.value}",
            feedback_mode=mode,
            eval_limits=EvalLimits(
                max_infer_s=10.0,
                metric_floors={"rc_consistency": 0.9},
            ),
        )
        grader = object.__new__(BlindedGrader)
        grader.policy = policy
        grader.ledger = ledger
        grader._thresholdout_rng = np.random.default_rng(42)
        return grader, db

    # 1. LADDER: resource-only vs resource+metric produce identical sanitized receipts (zero leak)
    grader_lad, db_lad = _make_grader(FeedbackMode.LADDER)
    try:
        res_only = _make_eval(
            1,
            0.95,
            feedback_mode=FeedbackMode.LADDER,
            audit_flags=["limit_exceeded:max_infer_s"],
        )
        res_and_metric = _make_eval(
            2,
            0.95,
            feedback_mode=FeedbackMode.LADDER,
            audit_flags=[
                "limit_exceeded:max_infer_s",
                "limit_exceeded:metric_floor:rc_consistency",
            ],
        )
        metric_only = _make_eval(
            3,
            0.95,
            feedback_mode=FeedbackMode.LADDER,
            audit_flags=["limit_exceeded:metric_floor:rc_consistency"],
        )
        san_res = grader_lad._build_agent_receipt(res_only)
        san_both = grader_lad._build_agent_receipt(res_and_metric)
        san_met = grader_lad._build_agent_receipt(metric_only)

        assert san_res.redacted is True and san_res.primary_score is None
        assert san_res.feedback_message == "limit_exceeded"
        assert san_res.audit_flags == ["limit_exceeded:max_infer_s"]

        assert san_both.redacted is True and san_both.primary_score is None
        assert san_both.feedback_message == "limit_exceeded"
        assert san_both.audit_flags == ["limit_exceeded:max_infer_s"]

        # Metric-only violation under LADDER is indistinguishable from normal non-improvement.
        assert san_met.redacted is True and san_met.primary_score is None
        assert san_met.feedback_message == "no_significant_improvement"
        assert san_met.audit_flags == []

        # Also verify explicit --promote fails closed on redacted LADDER eval without leaking.
        ws = WorkspaceManager(grader_lad.ledger.paths, lab_id="g-ladder", db=db_lad)
        ws.init_greenfield({})
        grader_lad.ledger.append_eval(metric_only, sanitized_receipt=san_met)
        with pytest.raises(ValueError, match="redacted LADDER"):
            ws.apply_decision(DecisionAction.KEEP, "try promote", eval_id=3, promote=True)
    finally:
        db_lad.close()

    # 2. THRESHOLDOUT: strips metric_floor flag while preserving resource limit flag
    grader_thr, db_thr = _make_grader(FeedbackMode.THRESHOLDOUT)
    try:
        raw_thr = _make_eval(
            1,
            0.90,
            feedback_mode=FeedbackMode.THRESHOLDOUT,
            audit_flags=[
                "limit_exceeded:max_infer_s",
                "limit_exceeded:metric_floor:rc_consistency",
            ],
        ).model_copy(update={"oof_score": 0.88})
        san_thr = grader_thr._build_agent_receipt(raw_thr)
        assert san_thr.redacted is True
        assert san_thr.audit_flags == ["limit_exceeded:max_infer_s"]
    finally:
        db_thr.close()
