"""End-to-end integration tests for #1 verified evidence, #4 eval_limits/Pareto, #6 scorecard."""

from __future__ import annotations

import json
import os
import shutil
import stat
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from starlette.testclient import TestClient
from typer.testing import CliRunner

from weave.cli.app import app
from weave.lab.db import LabDB
from weave.lab.ledger import LedgerStore
from weave.lab.portfolio import PortfolioError, PortfolioOrchestrator
from weave.lab.workspace import WorkspaceManager
from weave.paths import LabPaths
from weave.types import (
    BranchRecord,
    BranchState,
    CampaignPolicy,
    DecisionAction,
    DecisionRecord,
    EvalLimits,
    EvalReceipt,
    ExplorationMode,
    FeedbackMode,
    RoundAllocation,
)
from weave.web.server import create_web_app

RUNNER = CliRunner(env={"COLUMNS": "160"})
_STATIC_DIR = Path(__file__).resolve().parents[2] / "src" / "weave" / "web" / "static"


def _write_synthetic_dataset(root: Path, *, seed: int = 707) -> dict[str, Path]:
    rng = np.random.default_rng(seed)
    root.mkdir(parents=True, exist_ok=True)
    bases = np.array(["A", "C", "G", "T"])

    def _seqs(n: int) -> list[str]:
        return ["".join(bases[rng.integers(0, 4, size=32)].tolist()) for _ in range(n)]

    def _gc(s: str) -> float:
        return (s.count("G") + s.count("C")) / max(1, len(s))

    train_seqs = _seqs(24)
    val_seqs = _seqs(16)
    train_df = pd.DataFrame(
        {
            "row_id": [f"tr_{i}" for i in range(len(train_seqs))],
            "sequence": train_seqs,
            "feat_id": [f"tr_feat_{i // 2}" for i in range(len(train_seqs))],
            "chrom": ["chr1"] * len(train_seqs),
            "sense": ["+" if i % 2 == 0 else "-" for i in range(len(train_seqs))],
            "target": [3.0 * _gc(s) - 1.0 for s in train_seqs],
        }
    )
    val_df = pd.DataFrame(
        {
            "row_id": [f"va_{i}" for i in range(len(val_seqs))],
            "sequence": val_seqs,
            "feat_id": [f"va_feat_{i // 2}" for i in range(len(val_seqs))],
            "chrom": ["chr2"] * len(val_seqs),
            "sense": ["+" if i % 2 == 0 else "-" for i in range(len(val_seqs))],
            "target": [3.0 * _gc(s) - 1.0 for s in val_seqs],
        }
    )
    train_csv = root / "train.csv"
    val_csv = root / "val.csv"
    train_df.to_csv(train_csv, index=False)
    val_df.to_csv(val_csv, index=False)
    return {"train": train_csv, "val": val_csv}


def _seed_portfolio_lab(
    weave_home: Path,
    *,
    lab_id: str,
    feedback_mode: FeedbackMode = FeedbackMode.FULL,
) -> LabPaths:
    paths = LabPaths.for_lab(lab_id, weave_home=weave_home)
    paths.ensure_dirs()
    policy = CampaignPolicy(
        lab_id=lab_id,
        task_name="seq2function",
        primary_metric="fragment_all.pearson_r",
        higher_is_better=True,
        feedback_mode=feedback_mode,
        exploration_mode=ExplorationMode.PORTFOLIO,
        portfolio_branches=3,
        max_parallel_branches=2,
        max_val_evals=20,
        max_compute_budget=50.0,
        eval_limits=EvalLimits(
            max_infer_s=10.0,
            max_ckpt_mb=50.0,
            metric_floors={"rc_consistency": 0.90},
        ),
    )
    paths.policy_path.write_text(policy.canonical_json() + "\n", encoding="utf-8")
    paths.policy_sha256_path.write_text(
        f"{policy.canonical_sha256()}  policy.json\n", encoding="utf-8"
    )

    db = LabDB(paths.db_path)
    try:
        ws = WorkspaceManager(paths, lab_id=lab_id, db=db)
        base_sha = ws.init_greenfield({"train.py": "print('init')\n"})
        ledger = LedgerStore(paths, db, feedback_mode)

        anchors = {
            "trivial": {"primary_score": 0.10},
            "auto_baseline": {"primary_score": 0.50},
        }
        db.set_meta("anchors", anchors)
        paths.anchors_path.write_text(json.dumps(anchors), encoding="utf-8")

        b_fast = BranchRecord(
            lab_id=lab_id,
            branch_id="b_fast",
            display_name="Fast CNN",
            architecture_family="cnn",
            hypothesis="compact conv",
            state=BranchState.ACTIVE,
            color_slot=0,
            base_commit=base_sha,
            head_commit=base_sha,
            best_eval_id=None,
            evals_used=2,
            cumulative_cost=4.0,
            created_round=1,
        )
        b_fork = BranchRecord(
            lab_id=lab_id,
            branch_id="b_fork",
            display_name="Forked Residual",
            architecture_family="resnet",
            hypothesis="deeper fork of fast cnn",
            state=BranchState.ACTIVE,
            color_slot=1,
            parent_branch_id="b_fast",
            base_commit=base_sha,
            head_commit=base_sha,
            best_eval_id=None,
            evals_used=1,
            cumulative_cost=2.0,
            created_round=2,
        )
        b_pruned = BranchRecord(
            lab_id=lab_id,
            branch_id="b_pruned",
            display_name="Pruned MLP",
            architecture_family="mlp",
            hypothesis="simple baseline",
            state=BranchState.PRUNED,
            color_slot=2,
            base_commit=base_sha,
            head_commit=base_sha,
            best_eval_id=None,
            evals_used=1,
            cumulative_cost=2.0,
            created_round=1,
            pruned_round=1,
            prune_rationale="underperformed",
        )
        for br in (b_fast, b_fork, b_pruned):
            db.upsert_branch(br)
        db.upsert_round_allocation(
            RoundAllocation(
                round_id=1,
                branch_id="b_fast",
                budget_cap=10.0,
                eval_cap=4,
                status="completed",
                cost_spent=4.0,
                evals_used=2,
            )
        )
        db.upsert_round_allocation(
            RoundAllocation(
                round_id=2,
                branch_id="b_fork",
                budget_cap=10.0,
                eval_cap=4,
                status="completed",
                cost_spent=2.0,
                evals_used=1,
            )
        )

        # Eval #1: fast & valid -> Pareto optimal (low infer_s / low ckpt_mb)
        e1 = EvalReceipt(
            eval_id=1,
            lab_id=lab_id,
            branch_id="b_fast",
            round_id=1,
            phase="research",
            primary_metric="fragment_all.pearson_r",
            higher_is_better=True,
            primary_score=0.70,
            feedback_mode=feedback_mode,
            redacted=(feedback_mode != FeedbackMode.FULL),
            infer_s=1.5,
            ckpt_mb=6.0,
            compute_cost=2.0,
            git_commit=base_sha,
        )
        # Eval #2: high score 0.99 BUT violates max_infer_s -> MUST NOT win or enter Pareto!
        e2 = EvalReceipt(
            eval_id=2,
            lab_id=lab_id,
            branch_id="b_fast",
            round_id=1,
            phase="research",
            primary_metric="fragment_all.pearson_r",
            higher_is_better=True,
            primary_score=0.99,
            feedback_mode=feedback_mode,
            redacted=(feedback_mode != FeedbackMode.FULL),
            infer_s=25.0,
            ckpt_mb=8.0,
            compute_cost=2.0,
            git_commit=base_sha,
            audit_flags=["limit_exceeded:max_infer_s"],
        )
        # Eval #3: higher valid score, slightly heavier -> Pareto optimal
        e3 = EvalReceipt(
            eval_id=3,
            lab_id=lab_id,
            branch_id="b_fork",
            round_id=2,
            phase="research",
            primary_metric="fragment_all.pearson_r",
            higher_is_better=True,
            primary_score=0.82,
            feedback_mode=feedback_mode,
            redacted=(feedback_mode != FeedbackMode.FULL),
            infer_s=4.5,
            ckpt_mb=20.0,
            compute_cost=2.0,
            git_commit=base_sha,
        )
        # Eval #4: dominated by #1 (lower score, slower, larger)
        e4 = EvalReceipt(
            eval_id=4,
            lab_id=lab_id,
            branch_id="b_pruned",
            round_id=1,
            phase="research",
            primary_metric="fragment_all.pearson_r",
            higher_is_better=True,
            primary_score=0.60,
            feedback_mode=feedback_mode,
            redacted=(feedback_mode != FeedbackMode.FULL),
            infer_s=3.0,
            ckpt_mb=15.0,
            compute_cost=2.0,
            git_commit=base_sha,
        )

        for ev in (e1, e2, e3, e4):
            san = (
                ev.model_copy(update={"primary_score": None, "redacted": True})
                if feedback_mode == FeedbackMode.LADDER
                else ev
            )
            ledger.append_eval(ev, sanitized_receipt=san)

        db.upsert_branch(b_fast.model_copy(update={"best_eval_id": 1}))
        db.upsert_branch(b_fork.model_copy(update={"best_eval_id": 3}))
        db.upsert_branch(b_pruned.model_copy(update={"best_eval_id": 4}))

        for dec in (
            DecisionRecord(
                decision_id=1,
                lab_id=lab_id,
                branch_id="b_fast",
                round_id=1,
                action=DecisionAction.KEEP,
                eval_id=1,
                promoted=True,
                best_eval_id=1,
                git_commit=base_sha,
                rationale="keep fast cnn",
            ),
            DecisionRecord(
                decision_id=2,
                lab_id=lab_id,
                branch_id="b_fast",
                round_id=1,
                action=DecisionAction.DISCARD,
                eval_id=2,
                promoted=False,
                best_eval_id=1,
                git_commit=base_sha,
                rationale="exceeded latency limit",
            ),
            DecisionRecord(
                decision_id=3,
                lab_id=lab_id,
                branch_id="b_fork",
                round_id=2,
                action=DecisionAction.KEEP,
                eval_id=3,
                promoted=True,
                best_eval_id=3,
                git_commit=base_sha,
                rationale="fork beat parent",
            ),
            DecisionRecord(
                decision_id=4,
                lab_id=lab_id,
                branch_id="b_pruned",
                round_id=1,
                action=DecisionAction.DISCARD,
                eval_id=4,
                promoted=False,
                best_eval_id=3,
                git_commit=base_sha,
                rationale="pruned weak mlp",
            ),
        ):
            ledger.append_decision(dec)

        t0 = datetime.now(UTC)
        note, _ = ledger.append_steering_note(
            lab_id=lab_id,
            message="prioritize low latency conv blocks",
            author="operator",
            target_branch="b_fast",
            created_at=t0,
        )
        assert note.note_id is not None
        db.mark_steering_notes_injected([note.note_id], round_id=2)
    finally:
        db.close()
    return paths


def test_cli_init_persists_eval_limits_and_valid_policy_anchor(
    sandbox_tmp_dir: Path,
) -> None:
    ds = _write_synthetic_dataset(sandbox_tmp_dir / "data")
    labs_root = sandbox_tmp_dir / ".weave"
    res = RUNNER.invoke(
        app,
        [
            "init",
            "--lab-id",
            "cli-limits-lab",
            "--labs-root",
            str(labs_root),
            "--task",
            "seq2function",
            "--train",
            str(ds["train"]),
            "--val",
            str(ds["val"]),
            "--branches",
            "2",
            "--max-infer-s",
            "12.5",
            "--max-ckpt-mb",
            "80",
            "--metric-floor",
            "rc_consistency=0.92",
            "--metric-ceiling",
            "fragment_all.rmse=0.35",
        ],
    )
    assert res.exit_code == 0, res.output
    paths = LabPaths.for_lab("cli-limits-lab", weave_home=labs_root)
    policy = CampaignPolicy.model_validate_json(paths.policy_path.read_text(encoding="utf-8"))
    assert policy.eval_limits.max_infer_s == pytest.approx(12.5)
    assert policy.eval_limits.max_ckpt_mb == pytest.approx(80.0)
    assert policy.eval_limits.metric_floors == {"rc_consistency": pytest.approx(0.92)}
    assert policy.eval_limits.metric_ceilings == {"fragment_all.rmse": pytest.approx(0.35)}
    anchor_sha = paths.policy_sha256_path.read_text(encoding="utf-8").split()[0]
    assert policy.canonical_sha256() == anchor_sha


def test_end_to_end_verified_evidence_limits_pareto_scorecard_and_web_api(
    tmp_path: Path,
) -> None:
    weave_home = tmp_path / ".weave"
    full_paths = _seed_portfolio_lab(
        weave_home, lab_id="pf-full", feedback_mode=FeedbackMode.FULL
    )
    ladder_paths = _seed_portfolio_lab(
        weave_home, lab_id="pf-ladder", feedback_mode=FeedbackMode.LADDER
    )

    # 1. Verified evidence generation + citation guard via PortfolioOrchestrator (#1)
    for paths, expect_redacted in ((full_paths, False), (ladder_paths, True)):
        policy = CampaignPolicy.model_validate_json(
            paths.policy_path.read_text(encoding="utf-8")
        )
        db = LabDB(paths.db_path)
        try:
            daemon = SimpleNamespace(
                paths=paths,
                policy=policy,
                db=db,
                ledger=LedgerStore(paths, db, policy.feedback_mode),
                workspace=WorkspaceManager(paths, lab_id=policy.lab_id, db=db),
                _current_isolation_tier=lambda tier=policy.isolation_tier: tier,
                _publish_event=lambda *_args, **_kwargs: None,
            )
            orch = PortfolioOrchestrator(daemon)

            ev_path = orch.refresh_verified_evidence(round_id=2)
            assert ev_path is not None and ev_path.is_file()
            assert stat.S_IMODE(os.stat(ev_path).st_mode) == 0o444
            ev_text = ev_path.read_text(encoding="utf-8")
            assert "# Host-Verified Portfolio Evidence:" in ev_text
            if expect_redacted:
                assert "REDACTED" in ev_text
                assert "0.82" not in ev_text
            else:
                assert "0.82" in ev_text
                assert "limit_exceeded:max_infer_s" in ev_text

            # Citation guard rejects fabricated eval #999, accepts real eval #3.
            with pytest.raises(PortfolioError, match="#999"):
                orch._handle_write_shared_findings(
                    {"content": "# Notes\nEval #999 reached 0.99.\n"}
                )
            ok_res = orch._handle_write_shared_findings(
                {"content": "# 1. Summary\nEval #3 beat Eval #1 with good speed.\n"}
            )
            assert ok_res["ok"] is True
            assert ok_res["verified_evidence_path"] == str(ev_path)
            assert paths.shared_findings_path().read_text(encoding="utf-8").startswith(
                "# 1. Summary"
            )
        finally:
            db.close()

    # 2. `weave report --format both` emits Pareto + Scorecard in JSON and Markdown (#4 & #6)
    out_base = tmp_path / "full_report"
    rep = RUNNER.invoke(
        app,
        [
            "report",
            "--lab-id",
            "pf-full",
            "--labs-root",
            str(weave_home),
            "--format",
            "both",
            "--out",
            str(out_base),
        ],
    )
    assert rep.exit_code == 0, rep.output
    json_report = json.loads(out_base.with_suffix(".json").read_text(encoding="utf-8"))
    md_report = out_base.with_suffix(".md").read_text(encoding="utf-8")

    # Limit-violating eval #2 (0.99) excluded from best_eval & Pareto!
    assert json_report["best_eval_id"] == 3
    assert json_report["best_score"] == pytest.approx(0.82)
    pf = json_report["portfolio"]["pareto_frontier"]
    assert pf["redacted"] is False
    assert set(pf["pareto_eval_ids"]) == {1, 3}
    assert set(pf["pareto_branch_ids"]) == {"b_fast", "b_fork"}
    assert 2 not in pf["pareto_eval_ids"]

    sc = json_report["portfolio_scorecard"]
    assert sc["score_metrics_redacted"] is False
    assert sc["anchor_source"] == "auto_baseline"
    assert sc["summary"]["best_score"] == pytest.approx(0.82)
    assert sc["summary"]["gain_over_anchor"] == pytest.approx(0.32)
    assert sc["summary"]["limit_violation_evals"] == 1
    assert sc["coordinator"]["forks_beating_parent"] == 1
    assert sc["coordinator"]["steering_notes_injected"] == 1
    assert sc["coordinator"]["mean_steering_lag_s"] is not None
    assert sc["coordinator"]["mean_steering_lag_s"] >= 0.0

    assert "## Portfolio Efficiency Scorecard" in md_report
    assert "steering notes (coordinator-injected)=`1/1`" in md_report
    assert "(mirrored to `/lab/records/steering_notes.md`)" in md_report
    assert "Pareto Frontier (score vs infer_s)" in md_report
    assert "b_fork" in md_report

    # 3. `weave web` `/api/labs/{id}` and `/api/labs/{id}/live` expose Pareto + Scorecard
    #    with strict Ladder redaction.
    web_app = create_web_app(weave_home, "integration-secret-token")
    with TestClient(web_app) as client:
        headers = {"Authorization": "Bearer integration-secret-token"}

        full_sum = client.get("/api/labs/pf-full/summary", headers=headers)
        assert full_sum.status_code == 200
        full_body = full_sum.json()
        assert full_body["portfolio"]["pareto_frontier"]["redacted"] is False
        assert set(full_body["portfolio"]["pareto_frontier"]["pareto_branch_ids"]) == {
            "b_fast",
            "b_fork",
        }
        assert full_body["portfolio"]["scorecard"]["score_metrics_redacted"] is False
        assert full_body["portfolio"]["scorecard"]["summary"]["gain_over_anchor"] == pytest.approx(
            0.32
        )

        full_live = client.get("/api/labs/pf-full/live", headers=headers)
        assert full_live.status_code == 200
        live_pf = full_live.json()["portfolio"]
        assert live_pf["pareto_frontier"]["redacted"] is False
        assert live_pf["scorecard"]["summary"]["limit_violation_evals"] == 1
        by_b = {b["branch_id"]: b for b in live_pf["branches"]}
        assert by_b["b_fast"]["on_pareto_front"] is True
        assert by_b["b_fork"]["on_pareto_front"] is True
        assert by_b["b_pruned"]["on_pareto_front"] is False

        lad_sum = client.get("/api/labs/pf-ladder/summary", headers=headers)
        assert lad_sum.status_code == 200
        lad_pf = lad_sum.json()["portfolio"]
        assert lad_pf["pareto_frontier"]["redacted"] is True
        assert lad_pf["pareto_frontier"]["pareto_eval_ids"] == []
        assert lad_pf["scorecard"]["score_metrics_redacted"] is True
        assert lad_pf["scorecard"]["summary"]["best_score"] is None
        assert lad_pf["scorecard"]["summary"]["gain_over_anchor"] is None
        assert lad_pf["scorecard"]["summary"]["total_evals"] == 4
        assert lad_pf["scorecard"]["summary"]["limit_violation_evals"] == 1

        lad_live = client.get("/api/labs/pf-ladder/live", headers=headers)
        assert lad_live.status_code == 200
        lad_live_pf = lad_live.json()["portfolio"]
        assert lad_live_pf["pareto_frontier"]["redacted"] is True
        assert lad_live_pf["scorecard"]["score_metrics_redacted"] is True
        for b in lad_live_pf["branches"]:
            assert b["on_pareto_front"] is None

        # 4. Node DOM check of `computePortfolioScorecardState` + `renderPortfolioScorecardPanel`
        node_bin = shutil.which("node")
        assert node_bin is not None
        tv_path = str((_STATIC_DIR / "training_view.js").resolve())
        node_script = (
            'import assert from "node:assert/strict";\n'
            "import { computePortfolioScorecardState, renderPortfolioScorecardPanel } "
            f"from {tv_path!r};\n"
            "function makeMockDoc() {\n"
            "  class El {\n"
            "    constructor(t) { this.tagName=t.toUpperCase(); this.className=''; "
            "this.dataset={}; this.attrs={}; this.title=''; this.hidden=false; "
            "this.tabIndex=0; this.textContent=''; this.children=[]; }\n"
            "    setAttribute(k,v) { this.attrs[k]=String(v); }\n"
            "    append(...n) { this.children.push(...n); }\n"
            "    appendChild(n) { this.children.push(n); return n; }\n"
            "    replaceChildren(...n) { this.children=[...n]; }\n"
            "    querySelectorAll(s) {\n"
            "      const out=[];\n"
            "      const walk=(nd)=>{ for (const c of nd.children) { "
            "const m = s.startsWith('.') ? c.className.split(/\\s+/).includes(s.slice(1)) "
            ": c.tagName===s.toUpperCase(); if (m) out.push(c); walk(c); } };\n"
            "      walk(this); return out;\n"
            "    }\n"
            "    querySelector(s) { return this.querySelectorAll(s)[0] || null; }\n"
            "  }\n"
            "  return { createElement: (t) => new El(t) };\n"
            "}\n"
            f"const fullLive = {json.dumps(full_live.json())};\n"
            f"const ladLive = {json.dumps(lad_live.json())};\n"
            "const doc = makeMockDoc();\n"
            "const panel = doc.createElement('aside');\n"
            "const stFull = computePortfolioScorecardState(fullLive, null);\n"
            "assert.equal(stFull.visible, true);\n"
            "assert.equal(stFull.redacted, false);\n"
            "renderPortfolioScorecardPanel(panel, stFull, { doc });\n"
            "assert.equal(panel.hidden, false);\n"
            "assert.equal(panel.querySelectorAll('.pareto-badge').length, 2);\n"
            "assert.ok(panel.querySelector('.scorecard-pareto-line') !== null);\n"
            "const stLad = computePortfolioScorecardState(ladLive, null);\n"
            "assert.equal(stLad.visible, true);\n"
            "assert.equal(stLad.redacted, true);\n"
            "renderPortfolioScorecardPanel(panel, stLad, { doc });\n"
            "assert.equal(panel.hidden, false);\n"
            "assert.equal(panel.querySelectorAll('.pareto-badge').length, 0);\n"
            "assert.equal(panel.querySelector('.scorecard-pareto-line'), null);\n"
            "assert.equal(\n"
            "  panel.querySelector('.diversity-redacted-badge').textContent,\n"
            "  'REDACTED (ladder/thresholdout)'\n"
            ");\n"
        )
        proc = subprocess.run(
            [node_bin, "--input-type=module", "-e", node_script],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"Node scorecard DOM test failed: {proc.stderr}"
