"""Unit tests for Zone 1 host-generated verified evidence and citation validation."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest

from weave.agents.base import AgentContext
from weave.agents.prompt import build_branch_prompt, build_coordinator_prompt, build_runtime_prompt
from weave.lab.evidence import (
    extract_explicit_eval_citations,
    render_verified_evidence_markdown,
    validate_findings_eval_citations,
    write_verified_evidence,
)
from weave.paths import LabPaths, SymlinkViolationError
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
)


def _sample_policy(
    *,
    feedback_mode: FeedbackMode = FeedbackMode.FULL,
) -> CampaignPolicy:
    return CampaignPolicy(
        lab_id="ev-lab",
        primary_metric="fragment_all.pearson_r",
        higher_is_better=True,
        feedback_mode=feedback_mode,
        exploration_mode=ExplorationMode.PORTFOLIO,
        portfolio_branches=2,
        max_parallel_branches=2,
    )


def _sample_branch(
    branch_id: str,
    *,
    family: str,
    best_eval_id: int | None = None,
    head_commit: str = "abc1234567890",
    state: BranchState = BranchState.ACTIVE,
) -> BranchRecord:
    return BranchRecord(
        branch_id=branch_id,
        lab_id="ev-lab",
        display_name=branch_id.upper(),
        architecture_family=family,
        hypothesis=f"Test {family}",
        state=state,
        head_commit=head_commit,
        best_eval_id=best_eval_id,
        evals_used=1 if best_eval_id else 0,
        cumulative_cost=1.25 if best_eval_id else 0.0,
    )


def _sample_eval(
    eval_id: int,
    branch_id: str,
    score: float | None,
    *,
    feedback_mode: FeedbackMode = FeedbackMode.FULL,
    redacted: bool = False,
    ci: dict[str, object] | None = None,
    audit_flags: list[str] | None = None,
) -> EvalReceipt:
    return EvalReceipt(
        eval_id=eval_id,
        lab_id="ev-lab",
        branch_id=branch_id,
        round_id=1,
        phase="research",
        primary_metric="fragment_all.pearson_r",
        higher_is_better=True,
        primary_score=score,
        feedback_mode=feedback_mode,
        redacted=redacted,
        bootstrap_ci=ci,
        infer_s=2.5,
        ckpt_mb=12.4,
        compute_cost=1.1,
        git_commit=f"commit{eval_id:06d}",
        audit_flags=audit_flags or [],
        created_at=datetime(2026, 12, 24, 1, eval_id, tzinfo=UTC),
    )


def test_shared_verified_evidence_path_and_symlink_protection(tmp_path: Path) -> None:
    paths = LabPaths.for_lab("ev-lab", weave_home=tmp_path / ".weave")
    paths.ensure_dirs()
    target = paths.shared_verified_evidence_path()
    assert target == paths.shared_memory_dir / "verified_evidence.md"

    written_path, digest = write_verified_evidence(paths, "# Verified\n")
    assert written_path == target
    assert len(digest) == 64
    assert target.read_text(encoding="utf-8") == "# Verified\n"
    assert (target.stat().st_mode & 0o777) == 0o444

    # Pre-planted symlink at verified_evidence.md must fail closed.
    outside = tmp_path / "outside.md"
    outside.write_text("SECRET\n", encoding="utf-8")
    target.chmod(0o644)
    target.unlink()
    target.symlink_to(outside)
    with pytest.raises(SymlinkViolationError):
        write_verified_evidence(paths, "# Attempt\n")
    assert outside.read_text(encoding="utf-8") == "SECRET\n"


def test_extract_explicit_eval_citations_avoids_false_positives() -> None:
    text = """
    # 1. Round 1 Synthesis
    ## 2. Observations
    - CNN improved substantially in eval #1 and Eval#2 (see eval_id=3 and eval_id: 4).
    - Do not confuse #5 standalone, issue #6, PR #7, or commit deadbeef1234 with evals.
    - Re-checked eval 8 as well.
    """
    cited = extract_explicit_eval_citations(text)
    assert cited == [1, 2, 3, 4, 8]


def test_validate_findings_eval_citations_rejects_nonexistent_ids() -> None:
    valid = {1, 2, 3}
    assert validate_findings_eval_citations(
        "Branch A led with eval #1 and eval_id=3.",
        valid_eval_ids=valid,
    ) == [1, 3]
    assert validate_findings_eval_citations(
        "# 1. Pure qualitative synthesis without any eval citations.",
        valid_eval_ids=valid,
    ) == []
    with pytest.raises(ValueError, match="99"):
        validate_findings_eval_citations(
            "Hallucinated improvement in eval #99 and eval #1.",
            valid_eval_ids=valid,
        )


def test_render_verified_evidence_markdown_full_and_redacted_modes() -> None:
    policy_full = _sample_policy(feedback_mode=FeedbackMode.FULL)
    b1 = _sample_branch("b1_cnn", family="dilated_cnn", best_eval_id=1)
    b2 = _sample_branch("b2_ssm", family="mamba_ssm", best_eval_id=2)
    e1 = _sample_eval(
        1,
        "b1_cnn",
        0.7125,
        ci={"delta": 0.042, "ci_low": 0.031, "ci_high": 0.053, "p_two_sided": 0.0002},
    )
    e2 = _sample_eval(2, "b2_ssm", 0.7010)
    d1 = DecisionRecord(
        decision_id=1,
        lab_id="ev-lab",
        branch_id="b1_cnn",
        round_id=1,
        action=DecisionAction.KEEP,
        eval_id=1,
        promoted=True,
        best_eval_id=1,
        git_commit="commit000001",
    )
    diversity = {
        "redacted": False,
        "branch_ids": ["b1_cnn", "b2_ssm"],
        "error_correlation_matrix": [[1.0, 0.42], [0.42, 1.0]],
        "best_pair_blend_gain": {
            "branch_a": "b1_cnn",
            "branch_b": "b2_ssm",
            "eval_a": 1,
            "eval_b": 2,
            "blend_score": 0.735,
            "blend_gain": 0.0225,
        },
    }
    pareto = {
        "redacted": False,
        "pareto_eval_ids": [1, 2],
        "pareto_branch_ids": ["b1_cnn", "b2_ssm"],
    }
    md_full = render_verified_evidence_markdown(
        lab_id="ev-lab",
        policy=policy_full,
        current_round=1,
        branches=[b1, b2],
        sanitized_evals=[e1, e2],
        decisions=[d1],
        diversity=diversity,
        pareto=pareto,
        anchors={"trivial": {"primary_score": 0.0}, "auto_baseline": {"primary_score": 0.55}},
    )
    assert "Host-Verified Portfolio Evidence" in md_full
    assert "0.7125" in md_full
    assert "0.701" in md_full
    assert "0.42" in md_full
    assert "0.0225" in md_full
    assert "b1_cnn" in md_full and "b2_ssm" in md_full
    assert "findings.md" in md_full

    # Ladder / redacted mode must NEVER display raw scores or unredacted diversity.
    policy_ladder = _sample_policy(feedback_mode=FeedbackMode.LADDER)
    e2_red = _sample_eval(
        2,
        "b2_ssm",
        None,
        feedback_mode=FeedbackMode.LADDER,
        redacted=True,
    )
    md_red = render_verified_evidence_markdown(
        lab_id="ev-lab",
        policy=policy_ladder,
        current_round=1,
        branches=[b1, b2],
        sanitized_evals=[e1, e2_red],
        decisions=[d1],
        diversity={"redacted": True, "reason": "ladder feedback mode"},
        pareto={"redacted": True, "pareto_eval_ids": [], "pareto_branch_ids": []},
        anchors={"trivial": {"primary_score": 0.0}},
    )
    assert "REDACTED" in md_red
    assert "0.701" not in md_red
    assert "Redacted" in md_red or "redacted" in md_red


def test_prompts_surface_verified_evidence_within_word_budgets(tmp_path: Path) -> None:
    wt = tmp_path / "wt"
    wt.mkdir()
    shared = tmp_path / "shared_memory"
    shared.mkdir()
    findings = shared / "findings.md"
    findings.write_text("# Findings\n", encoding="utf-8")
    evidence = shared / "verified_evidence.md"
    evidence.write_text("# Host-Verified Portfolio Evidence\n", encoding="utf-8")

    ctx = AgentContext(
        lab_id="ev-lab",
        session_mode="continuous",
        phase="research",
        worktree_dir=wt,
        host_state_dir=tmp_path / "state",
    )
    assert len(build_runtime_prompt(ctx).split()) <= 220

    coord_r0 = build_coordinator_prompt(
        ctx,
        round_id=0,
        target_branches=2,
        max_parallel_branches=2,
        shared_findings_path=findings,
        verified_evidence_path=evidence,
        use_host_paths=False,
    )
    assert len(coord_r0.split()) <= 300
    assert "/lab/shared_memory/verified_evidence.md" in coord_r0

    coord_host = build_coordinator_prompt(
        ctx,
        round_id=1,
        target_branches=2,
        max_parallel_branches=2,
        verified_evidence_path=evidence,
        use_host_paths=True,
    )
    assert str(evidence.resolve()) in coord_host
    assert "/lab/shared_memory/verified_evidence.md" not in coord_host

    branch_rec = _sample_branch("b1_cnn", family="dilated_cnn")
    alloc = RoundAllocation(round_id=1, branch_id="b1_cnn", budget_cap=5.0, eval_cap=3)
    b_prompt = build_branch_prompt(
        ctx,
        branch=branch_rec,
        allocation=alloc,
        shared_findings_path=findings,
        verified_evidence_path=evidence,
        use_host_paths=False,
    )
    assert "/lab/shared_memory/verified_evidence.md" in b_prompt


def test_finalize_portfolio_completion_refreshes_verified_evidence(tmp_path: Path) -> None:
    from types import SimpleNamespace

    from weave.lab.db import LabDB
    from weave.lab.ledger import LedgerStore
    from weave.lab.portfolio import PortfolioOrchestrator
    from weave.lab.workspace import WorkspaceManager
    from weave.types import IsolationTier

    paths = LabPaths.for_lab("ev-fin", weave_home=tmp_path / ".weave")
    paths.ensure_dirs()
    policy = _sample_policy().model_copy(update={"lab_id": "ev-fin"})
    db = LabDB(paths.db_path)
    try:
        ws = WorkspaceManager(paths, lab_id="ev-fin", db=db)
        ws.init_greenfield({})
        ledger = LedgerStore(paths, db, policy.feedback_mode)
        b1 = _sample_branch("b1_cnn", family="cnn").model_copy(
            update={"lab_id": "ev-fin", "color_slot": 0, "state": BranchState.ROUND_COMPLETE}
        )
        b2 = _sample_branch("b2_ssm", family="ssm").model_copy(
            update={"lab_id": "ev-fin", "color_slot": 1, "state": BranchState.ACTIVE}
        )
        db.upsert_branch(b1)
        db.upsert_branch(b2)
        e1 = _sample_eval(1, "b1_cnn", 0.72).model_copy(update={"lab_id": "ev-fin"})
        e2 = _sample_eval(2, "b2_ssm", 0.75).model_copy(update={"lab_id": "ev-fin"})
        ledger.append_eval(e1)
        ledger.append_eval(e2)
        db.upsert_branch(b1.model_copy(update={"best_eval_id": 1, "evals_used": 1}))
        db.upsert_branch(b2.model_copy(update={"best_eval_id": 2, "evals_used": 1}))

        daemon = SimpleNamespace(
            paths=paths,
            policy=policy,
            db=db,
            ledger=ledger,
            workspace=ws,
            _publish_event=lambda *_a, **_kw: None,
        )
        orch = PortfolioOrchestrator(daemon)
        orch._finalize_portfolio_completion(
            policy=policy,
            stop_reason="max_val_evals",
            isolation_tier=IsolationTier.TIER_A_STRICT,
        )

        ev_path = paths.shared_verified_evidence_path()
        assert ev_path.is_file()
        content = ev_path.read_text(encoding="utf-8")
        assert "`completed`" in content
        assert "0.75" in content
        assert "#2" in content
    finally:
        db.close()
