"""Tests for reporting, verified_evidence, scorecard, and weave web breadth visibility."""

from __future__ import annotations

import asyncio
import io
from datetime import UTC, datetime
from pathlib import Path

from rich.console import Console

from weave.cli.reporting import (
    build_campaign_report_data,
    build_lab_status_payload,
    render_campaign_report_markdown,
    render_portfolio_table,
    render_status_panel,
)
from weave.lab.db import LabDB
from weave.lab.ensemble import EnsembleMemberSpec, EnsembleSpec, save_ensemble_spec
from weave.lab.evidence import render_verified_evidence_markdown
from weave.lab.ledger import LedgerStore
from weave.lab.scorecard import build_portfolio_scorecard
from weave.paths import LabPaths, atomic_write_text
from weave.types import (
    BranchRecord,
    BranchState,
    CampaignPolicy,
    EvalReceipt,
    ExplorationMode,
    FeedbackMode,
    PortfolioSchedule,
    RoundAllocation,
)
from weave.web.api import get_lab_ledger, get_lab_live, get_lab_summary


def _build_breadth_fixture_lab(
    tmp_path: Path,
    *,
    lab_id: str = "breadth-vis",
    feedback_mode: FeedbackMode = FeedbackMode.FULL,
) -> tuple[LabPaths, CampaignPolicy, list[BranchRecord], list[RoundAllocation], list[EvalReceipt]]:
    weave_home = tmp_path / ".weave"
    paths = LabPaths.for_lab(lab_id, weave_home=weave_home)
    paths.ensure_dirs(create_worktree=True)

    policy = CampaignPolicy(
        lab_id=lab_id,
        task_name="seq2function",
        primary_metric="fragment_all.pearson_r",
        higher_is_better=True,
        exploration_mode=ExplorationMode.PORTFOLIO,
        portfolio_branches=4,
        max_parallel_branches=2,
        portfolio_schedule=PortfolioSchedule.ASYNC,
        feedback_mode=feedback_mode,
    )
    atomic_write_text(paths.policy_path, policy.canonical_json() + "\n", mode=0o600)
    atomic_write_text(
        paths.policy_sha256_path, policy.canonical_sha256() + "\n", mode=0o600
    )

    b1 = BranchRecord(
        branch_id="b1_cnn",
        lab_id=lab_id,
        display_name="Dilated CNN",
        architecture_family="cnn",
        hypothesis="Local motif convs",
        color_slot=0,
        state=BranchState.ROUND_COMPLETE,
        created_round=1,
        best_eval_id=1,
        evals_used=1,
        cumulative_cost=1.5,
    )
    b2 = BranchRecord(
        branch_id="b2_unet",
        lab_id=lab_id,
        display_name="Multiscale U-Net",
        architecture_family="unet",
        hypothesis="Long-range skip connections",
        color_slot=1,
        state=BranchState.ROUND_COMPLETE,
        created_round=1,
        best_eval_id=2,
        evals_used=1,
        cumulative_cost=1.8,
    )
    b3 = BranchRecord(
        branch_id="b3_xover",
        lab_id=lab_id,
        display_name="CNN+UNet Crossover",
        architecture_family="hybrid",
        hypothesis="Combine dilated stem with U-Net",
        color_slot=2,
        state=BranchState.ACTIVE,
        parent_branch_id="b1_cnn",
        secondary_parent_ids=["b2_unet"],
        secondary_parent_commits={"b2_unet": "b" * 40},
        created_round=2,
        best_eval_id=3,
        evals_used=1,
        cumulative_cost=2.0,
    )
    branches = [b1, b2, b3]
    allocs = [
        RoundAllocation(
            round_id=1, branch_id="b1_cnn", budget_cap=5.0, eval_cap=2, status="completed"
        ),
        RoundAllocation(
            round_id=1, branch_id="b2_unet", budget_cap=5.0, eval_cap=2, status="completed"
        ),
        RoundAllocation(
            round_id=2, branch_id="b3_xover", budget_cap=5.0, eval_cap=2, status="running"
        ),
    ]
    is_redacted = feedback_mode != FeedbackMode.FULL
    evals = [
        EvalReceipt(
            eval_id=1,
            lab_id=lab_id,
            branch_id="b1_cnn",
            round_id=1,
            phase="research",
            primary_metric="fragment_all.pearson_r",
            higher_is_better=True,
            primary_score=None if is_redacted else 0.72,
            feedback_mode=feedback_mode,
            redacted=is_redacted,
            infer_s=2.1,
            ckpt_mb=12.0,
        ),
        EvalReceipt(
            eval_id=2,
            lab_id=lab_id,
            branch_id="b2_unet",
            round_id=1,
            phase="research",
            primary_metric="fragment_all.pearson_r",
            higher_is_better=True,
            primary_score=None if is_redacted else 0.75,
            feedback_mode=feedback_mode,
            redacted=is_redacted,
            infer_s=3.4,
            ckpt_mb=24.0,
        ),
        EvalReceipt(
            eval_id=3,
            lab_id=lab_id,
            branch_id="b3_xover",
            round_id=2,
            phase="research",
            primary_metric="fragment_all.pearson_r",
            higher_is_better=True,
            primary_score=None if is_redacted else 0.81,
            feedback_mode=feedback_mode,
            redacted=is_redacted,
            infer_s=2.8,
            ckpt_mb=18.0,
        ),
    ]

    with LabDB(paths.db_path) as db:
        ledger = LedgerStore(paths, db, feedback_mode)
        ledger.write_anchors({"trivial": {"primary_score": 0.0}})
        for br in branches:
            db.upsert_branch(br.model_copy(update={"best_eval_id": None}))
        for ev in evals:
            db.insert_eval(ev)
        for br in branches:
            db.upsert_branch(br)
        for al in allocs:
            db.upsert_round_allocation(al)
        db.set_meta(
            "teacher_manifest",
            {
                "schema_version": 1,
                "source_lab_id": "stage1-lab",
                "source_ensemble_id": "ens-caruana-001",
                "source_spec_sha256": "a" * 64,
                "task_name": "seq2function",
                "n_teachers": 3,
                "teacher_eval_ids": [1, 2, 3],
                "teacher_weights": [0.4, 0.35, 0.25],
                "target_columns": ["target"],
                "targets_file": "teacher_targets.parquet",
                "targets_sha256": "b" * 64,
                "n_rows": 180,
                "created_at": datetime.now(UTC).isoformat(),
            },
        )
        db.set_meta(
            "catalog_priors",
            [
                {
                    "entry_id": "s1-hybrid-prior",
                    "architecture_family": "hybrid",
                    "task_name": "seq2function",
                }
            ],
        )

    draft_spec = EnsembleSpec(
        schema_version=1,
        ensemble_id="ens-caruana-demo",
        lab_id=lab_id,
        task_name="seq2function",
        primary_metric="fragment_all.pearson_r",
        higher_is_better=True,
        method="caruana",
        max_members=3,
        members=[
            EnsembleMemberSpec(
                eval_id=3,
                branch_id="b3_xover",
                weight=0.6,
                val_primary_score=0.81,
                archive_dir=str(paths.archive_dir / "eval_0003"),
                infer_s=2.8,
                ckpt_mb=18.0,
            ),
            EnsembleMemberSpec(
                eval_id=2,
                branch_id="b2_unet",
                weight=0.4,
                val_primary_score=0.75,
                archive_dir=str(paths.archive_dir / "eval_0002"),
                infer_s=3.4,
                ckpt_mb=24.0,
            ),
        ],
        val_cv_score=0.865,
        val_in_sample_score=0.870,
        best_single_eval_id=3,
        best_single_val_score=0.81,
        val_gain_over_best_single=0.055,
        mean_pairwise_error_corr=0.42,
        total_infer_s=6.2,
        total_ckpt_mb=42.0,
        created_at=datetime.now(UTC),
        spec_sha256="0" * 64,
    )
    spec = draft_spec.model_copy(update={"spec_sha256": draft_spec.compute_spec_sha256()})
    save_ensemble_spec(spec, paths, update_latest=True)

    return paths, policy, branches, allocs, evals


def test_verified_evidence_and_scorecard_surface_schedule_and_crossover_without_leaking_ensembles(
    tmp_path: Path,
) -> None:
    _paths, policy, branches, allocs, evals = _build_breadth_fixture_lab(tmp_path)

    ev_md = render_verified_evidence_markdown(
        lab_id=policy.lab_id,
        policy=policy,
        current_round=2,
        branches=branches,
        sanitized_evals=evals,
        decisions=[],
    )
    assert "**Schedule:** `async`" in ev_md
    assert "| Parents |" in ev_md
    assert "`b1_cnn` +`b2_unet`" in ev_md
    # Zone 1 ensembles MUST NOT appear in Zone 2 verified_evidence.md!
    assert "ens-caruana-demo" not in ev_md

    sc = build_portfolio_scorecard(
        policy=policy,
        branches=branches,
        allocations=allocs,
        evals=evals,
        decisions=[],
        anchors={"trivial": {"primary_score": 0.0}},
    )
    assert sc["portfolio_schedule"] == "async"
    assert sc["summary"]["crossover_branches"] == 1
    assert sc["coordinator"]["crossover_branches"] == 1
    by_id = {row["branch_id"]: row for row in sc["branches"]}
    assert by_id["b3_xover"]["secondary_parent_ids"] == ["b2_unet"]
    assert by_id["b1_cnn"]["secondary_parent_ids"] == []


def test_status_and_report_render_ensembles_distillation_priors_schedule_and_crossover(
    tmp_path: Path,
) -> None:
    paths, _policy, _branches, _allocs, _evals = _build_breadth_fixture_lab(tmp_path)

    status = build_lab_status_payload(paths)
    assert status["portfolio"]["portfolio_schedule"] == "async"
    by_id = {b["branch_id"]: b for b in status["portfolio"]["branches"]}
    assert by_id["b3_xover"]["secondary_parent_ids"] == ["b2_unet"]
    assert len(status["ensembles"]) == 1
    assert status["ensembles"][0]["ensemble_id"] == "ens-caruana-demo"
    assert status["ensembles"][0]["is_latest"] is True
    assert status["teacher_manifest"]["source_lab_id"] == "stage1-lab"
    assert status["catalog_priors"][0]["entry_id"] == "s1-hybrid-prior"

    buf = io.StringIO()
    con = Console(file=buf, width=160, force_terminal=False)
    render_status_panel(con, status)
    status_txt = buf.getvalue()
    assert "ens-caruana-demo" in status_txt
    assert "stage1-lab" in status_txt
    assert "s1-hybrid-prior" in status_txt
    assert "schedule async" in status_txt
    assert "+b2_unet" in status_txt

    pbuf = io.StringIO()
    render_portfolio_table(Console(file=pbuf, width=160, force_terminal=False), status["portfolio"])
    assert "schedule async" in pbuf.getvalue()

    report = build_campaign_report_data(paths)
    md = render_campaign_report_markdown(report)
    assert "Schedule: `async`" in md
    assert "## Diversity Ensembles" in md
    assert "`ens-caruana-demo (latest)`" in md
    assert "## Distillation & Prior Architecture Provenance" in md
    assert "`stage1-lab`" in md
    assert "`s1-hybrid-prior`" in md
    assert "crossover=`1`" in md


def test_web_api_surfaces_breadth_data_and_redacts_ensemble_scores_under_ladder(
    tmp_path: Path,
) -> None:
    # 1. FULL feedback mode: full scores surfaced in summary, live, and ledger
    _paths_full, _, _, _, _ = _build_breadth_fixture_lab(
        tmp_path / "full", lab_id="web-full", feedback_mode=FeedbackMode.FULL
    )
    labs_root_full = tmp_path / "full" / ".weave"
    summary_full = asyncio.run(get_lab_summary(labs_root_full, "web-full"))
    live_full = asyncio.run(get_lab_live(labs_root_full, "web-full"))
    ledger_full = asyncio.run(get_lab_ledger(labs_root_full, "web-full"))

    assert summary_full["portfolio"]["portfolio_schedule"] == "async"
    assert live_full["portfolio"]["portfolio_schedule"] == "async"
    for payload in (summary_full, live_full):
        assert len(payload["ensembles"]) == 1
        ens = payload["ensembles"][0]
        assert ens["ensemble_id"] == "ens-caruana-demo"
        assert ens["redacted"] is False
        assert ens["val_cv_score"] == 0.865
        assert payload["teacher_manifest"]["source_lab_id"] == "stage1-lab"
        assert payload["catalog_priors"][0]["entry_id"] == "s1-hybrid-prior"
        b_map = {b["branch_id"]: b for b in payload["portfolio"]["branches"]}
        assert b_map["b3_xover"]["secondary_parent_ids"] == ["b2_unet"]
    l_map = {b["branch_id"]: b for b in ledger_full["branches"]}
    assert l_map["b3_xover"]["secondary_parent_ids"] == ["b2_unet"]

    # 2. LADDER feedback mode: ensemble numeric validation scores MUST be strictly redacted!
    _paths_lad, _, _, _, _ = _build_breadth_fixture_lab(
        tmp_path / "ladder", lab_id="web-ladder", feedback_mode=FeedbackMode.LADDER
    )
    labs_root_lad = tmp_path / "ladder" / ".weave"
    summary_lad = asyncio.run(get_lab_summary(labs_root_lad, "web-ladder"))
    live_lad = asyncio.run(get_lab_live(labs_root_lad, "web-ladder"))
    for payload in (summary_lad, live_lad):
        ens = payload["ensembles"][0]
        assert ens["redacted"] is True
        assert ens["val_cv_score"] is None
        assert ens["val_in_sample_score"] is None
        assert ens["best_single_val_score"] is None
        assert ens["val_gain_over_best_single"] is None
        assert ens["mean_pairwise_error_corr"] is None
        assert all(m["val_primary_score"] is None for m in ens["members"])
