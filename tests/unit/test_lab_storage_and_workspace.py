from __future__ import annotations

import json
import os
import sqlite3
import stat
import subprocess
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from weave.lab.db import BudgetExceededError, GlobalLeaseDB, InvalidLeaseTransitionError, LabDB
from weave.lab.ledger import LedgerStore
from weave.lab.workspace import EvalArchiveManifest, WorkspaceManager
from weave.paths import LabPaths, SymlinkViolationError
from weave.types import (
    CheckpointMirrorRecord,
    DecisionAction,
    DecisionRecord,
    EvalReceipt,
    FeedbackMode,
    IsolationTier,
    LeaseRecord,
    LeaseState,
    TurnEvent,
)


def _make_receipt(
    eval_id: int,
    *,
    lab_id: str = "test-lab",
    primary_metric: str = "fragment_all.pearson_r",
    higher_is_better: bool = True,
    primary_score: float | None = 0.75,
    feedback_mode: FeedbackMode = FeedbackMode.FULL,
    redacted: bool = False,
    feedback_message: str | None = None,
    sbs_score: float | None = 0.42,
    secondary_metrics: dict[str, object] | None = None,
    bootstrap_ci: dict[str, object] | None = None,
) -> EvalReceipt:
    return EvalReceipt(
        eval_id=eval_id,
        lab_id=lab_id,
        phase="research",
        primary_metric=primary_metric,
        higher_is_better=higher_is_better,
        primary_score=primary_score,
        feedback_mode=feedback_mode,
        redacted=redacted,
        feedback_message=feedback_message,
        oof_score=0.71,
        oof_val_gap=0.04 if not redacted else None,
        oof_val_gap_band="small",
        secondary_metrics=(
            {"fragment_sense.pearson_r": 0.77, "allelic_delta.pearson_r": 0.61}
            if secondary_metrics is None
            else secondary_metrics
        ),
        bootstrap_ci=(
            {"low": 0.71, "high": 0.79, "p_two_sided": 0.002}
            if bootstrap_ci is None
            else bootstrap_ci
        ),
        sbs_score=sbs_score,
        infer_s=1.25,
        ckpt_mb=12.5,
        compute_cost=0.5,
        backend="local",
        isolation_tier=IsolationTier.TIER_A_STRICT,
        git_commit="deadbeef",
        code_tree_sha256="a" * 64,
        checkpoint_sha256="b" * 64,
    )


def _git_run(repo: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", "-C", str(repo), "-c", "user.name=Test", "-c", "user.email=test@local", *args],
        check=True,
        capture_output=True,
        text=True,
    )
    return proc.stdout.strip()


def test_ledger_hash_chain_detects_single_byte_tamper(tmp_lab_paths: LabPaths) -> None:
    tmp_lab_paths.ensure_dirs()
    db = LabDB(tmp_lab_paths.db_path)
    try:
        ledger = LedgerStore(tmp_lab_paths, db, FeedbackMode.FULL)
        e1 = ledger.append_eval(_make_receipt(1, primary_score=0.6123))
        e2 = ledger.append_eval(_make_receipt(2, primary_score=0.7456))
        d1 = ledger.append_decision(
            DecisionRecord(
                lab_id="test-lab",
                action=DecisionAction.KEEP,
                rationale="improved pearson r",
                eval_id=2,
                promoted=True,
                best_eval_id=2,
                git_commit="abc1234",
            )
        )

        assert e1.prev_hash == "GENESIS"
        assert e2.prev_hash == e1.entry_hash
        assert d1.prev_hash == e2.entry_hash

        ok, count, err = ledger.verify_chain()
        assert ok is True
        assert count == 3
        assert err is None

        # Single-byte tamper inside a numeric score in line 2.
        raw_text = tmp_lab_paths.ledger_path.read_text(encoding="utf-8")
        lines = raw_text.splitlines()
        assert len(lines) == 3
        tampered_line = lines[1].replace("0.7456", "0.7457")
        assert tampered_line != lines[1]
        assert len(tampered_line) == len(lines[1])
        tmp_lab_paths.ledger_path.write_text(
            "\n".join([lines[0], tampered_line, lines[2]]) + "\n", encoding="utf-8"
        )

        ok, verified_count, err = ledger.verify_chain()
        assert ok is False
        assert verified_count == 1
        assert err is not None

        # Single-byte tamper in top-level metadata (timestamp year) must also fail.
        tampered_ts = lines[0].replace("2026-", "2025-", 1)
        if tampered_ts != lines[0]:
            tmp_lab_paths.ledger_path.write_text(
                "\n".join([tampered_ts, lines[1], lines[2]]) + "\n", encoding="utf-8"
            )
            ok_ts, verified_ts, err_ts = ledger.verify_chain()
            assert ok_ts is False
            assert verified_ts == 0
            assert err_ts is not None
    finally:
        db.close()


@pytest.mark.parametrize("mode", [FeedbackMode.LADDER, FeedbackMode.THRESHOLDOUT])
def test_dual_ledger_redacts_scores_in_sanitized_mirror_under_ladder_and_thresholdout(
    sandbox_tmp_dir: Path,
    mode: FeedbackMode,
) -> None:
    paths = LabPaths.for_lab(f"lab-{mode.value}", weave_home=sandbox_tmp_dir / ".weave")
    paths.ensure_dirs()
    db = LabDB(paths.db_path)
    try:
        ledger = LedgerStore(paths, db, mode)
        raw_receipt = _make_receipt(
            1,
            lab_id=f"lab-{mode.value}",
            primary_score=0.8194,
            feedback_mode=mode,
            sbs_score=0.5531,
            secondary_metrics={"fragment_sense.pearson_r": 0.8412},
            bootstrap_ci={"low": 0.781, "high": 0.855, "p_two_sided": 0.001},
        )
        sanitized_receipt = EvalReceipt(
            eval_id=1,
            lab_id=f"lab-{mode.value}",
            phase="research",
            primary_metric="fragment_all.pearson_r",
            higher_is_better=True,
            primary_score=None,
            feedback_mode=mode,
            redacted=True,
            feedback_message=(
                "no_significant_improvement" if mode == FeedbackMode.LADDER else "redacted"
            ),
            oof_score=0.71,
            oof_val_gap=None,
            oof_val_gap_band="small",
            secondary_metrics={},
            bootstrap_ci=None,
            sbs_score=None,
            infer_s=1.25,
            ckpt_mb=12.5,
            compute_cost=0.5,
            backend="local",
            isolation_tier=IsolationTier.TIER_A_STRICT,
            git_commit="deadbeef",
            code_tree_sha256="a" * 64,
            checkpoint_sha256="b" * 64,
            created_at=raw_receipt.created_at,
        )

        raw_entry = ledger.append_eval(raw_receipt, sanitized_receipt=sanitized_receipt)
        # Second eval without explicit sanitized_receipt must auto-redact fail-closed
        # and cleanly atomically replace existing 0444 sanitized_ledger.jsonl.
        raw_receipt_2 = _make_receipt(
            2,
            lab_id=f"lab-{mode.value}",
            primary_score=0.9012,
            feedback_mode=mode,
            sbs_score=0.777,
            secondary_metrics={"fragment_sense.pearson_r": 0.9111},
            bootstrap_ci={"low": 0.88, "high": 0.92, "p_two_sided": 0.0001},
        )
        ledger.append_eval(raw_receipt_2)
        ledger.write_anchors({"trivial": 0.0, "auto_baseline": 0.55})
        ledger.refresh_ro_mirror()

        # Zone 1 ledger & DB hold exact unredacted primary/secondary/CI scores.
        raw_ok, raw_count, raw_err = ledger.verify_chain(paths.ledger_path)
        assert raw_ok is True
        assert raw_count == 2
        assert raw_err is None
        raw_text = paths.ledger_path.read_text(encoding="utf-8")
        assert "0.8194" in raw_text
        assert "0.8412" in raw_text
        assert "0.781" in raw_text
        assert "0.9012" in raw_text
        assert db.get_eval(1) == raw_receipt
        assert db.get_eval(2) == raw_receipt_2

        # Zone 2 sanitized mirror has independent hash chain & zero leaked withheld scores.
        sanitized_ledger_file = paths.sanitized_records_dir / "sanitized_ledger.jsonl"
        sanitized_tsv_file = paths.sanitized_records_dir / "sanitized_results.tsv"
        sanitized_receipt_file = paths.sanitized_records_dir / "receipts" / "eval_0001.json"
        sanitized_receipt_file_2 = paths.sanitized_records_dir / "receipts" / "eval_0002.json"
        sanitized_anchors_file = paths.sanitized_records_dir / "anchors.json"

        assert sanitized_ledger_file.exists()
        assert sanitized_tsv_file.exists()
        assert sanitized_receipt_file.exists()
        assert sanitized_receipt_file_2.exists()
        assert sanitized_anchors_file.exists()

        # Must NOT leak raw ledger/results into records_dir or sanitized_records_dir.
        assert not (paths.sanitized_records_dir / "ledger.jsonl").exists()
        assert not (paths.sanitized_records_dir / "results.tsv").exists()
        assert not (paths.records_dir / "ledger.jsonl").exists()

        san_ok, san_count, san_err = ledger.verify_chain(sanitized_ledger_file)
        assert san_ok is True
        assert san_count == 2
        assert san_err is None

        san_ledger_text = sanitized_ledger_file.read_text(encoding="utf-8")
        san_tsv_text = sanitized_tsv_file.read_text(encoding="utf-8")
        san_receipt_text = sanitized_receipt_file.read_text(
            encoding="utf-8"
        ) + sanitized_receipt_file_2.read_text(encoding="utf-8")

        for leaked_val in (
            "0.8194",
            "0.8412",
            "0.781",
            "0.855",
            "0.5531",
            "0.9012",
            "0.9111",
            "0.777",
        ):
            assert leaked_val not in san_ledger_text
            assert leaked_val not in san_tsv_text
            assert leaked_val not in san_receipt_text

        assert "REDACTED" in san_tsv_text
        first_san_entry = json.loads(san_ledger_text.splitlines()[0])
        assert first_san_entry["entry_hash"] != raw_entry.entry_hash

        # All Zone 2 mirrored files must be chmod 0444.
        for ro_file in (
            sanitized_ledger_file,
            sanitized_tsv_file,
            sanitized_receipt_file,
            sanitized_receipt_file_2,
            sanitized_anchors_file,
        ):
            assert stat.S_IMODE(ro_file.stat().st_mode) == 0o444
    finally:
        db.close()


def test_global_lease_db_serializes_concurrent_provisioning_and_budget_accounting(
    sandbox_tmp_dir: Path,
) -> None:
    global_db_path = sandbox_tmp_dir / ".weave" / "global_leases.db"

    # Global budget cap = 8.0 (exact spendable cap; reserve_budget is an account balance floor,
    # never deducted from global_budget_cap or accepted by GlobalLeaseDB.insert_lease).
    # Four concurrent labs each request max_budget = 3.0; at most 2 can succeed atomically.
    def _try_provision(idx: int) -> bool:
        gdb = GlobalLeaseDB(global_db_path)
        try:
            lease = LeaseRecord(
                lease_id=f"lease-{idx}",
                lab_id=f"lab-{idx}",
                idempotency_key=f"idem-{idx}",
                backend="colab",
                gpu_shape="T4",
                state=LeaseState.PROVISIONING,
                max_budget=3.0,
                estimated_cost=0.0,
            )
            try:
                gdb.insert_lease(lease, global_budget_cap=8.0)
                return True
            except BudgetExceededError:
                return False
        finally:
            gdb.close()

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(_try_provision, range(4)))

    assert results.count(True) == 2
    assert results.count(False) == 2

    gdb = GlobalLeaseDB(global_db_path)
    try:
        live = gdb.list_live_leases()
        assert len(live) == 2
        assert gdb.cross_lab_committed_budget() == pytest.approx(6.0)

        # Idempotent retry with same idempotency_key returns existing lease without double-counting.
        dup = gdb.insert_lease(
            live[0].model_copy(update={"lease_id": "different-id-ignored"}),
            global_budget_cap=8.0,
        )
        assert dup.lease_id == live[0].lease_id

        # Removed `reserve_budget` parameter must fail with TypeError (no backwards-compat shim).
        with pytest.raises(TypeError):
            gdb.insert_lease(live[0], global_budget_cap=8.0, reserve_budget=2.0)  # type: ignore[call-arg]

        # Transition first lease ACTIVE -> TERMINATED with actual cost 1.25.
        gdb.transition_lease(live[0].lease_id, LeaseState.ACTIVE, worker_ref="colab-w1")
        gdb.transition_lease(live[0].lease_id, LeaseState.TERMINATED, estimated_cost=1.25)

        # Cannot transition a terminated lease back to ACTIVE.
        with pytest.raises(InvalidLeaseTransitionError):
            gdb.transition_lease(live[0].lease_id, LeaseState.ACTIVE)

        # Actual spent across labs = 1.25; committed = 1.25 (terminated) + 3.0 (live) = 4.25.
        assert gdb.cross_lab_estimated_cost() == pytest.approx(1.25)
        assert gdb.cross_lab_committed_budget() == pytest.approx(4.25)

        # Now another 3.0 lease fits under 8.0 cap (4.25 + 3.0 = 7.25 <= 8.0)!
        third = gdb.insert_lease(
            LeaseRecord(
                lease_id="lease-extra",
                lab_id="lab-extra",
                idempotency_key="idem-extra",
                backend="colab",
                gpu_shape="L4",
                state=LeaseState.PROVISIONING,
                max_budget=3.0,
            ),
            global_budget_cap=8.0,
        )
        assert third.lease_id == "lease-extra"

        # Idle reap query catches IDLE leases past idle_reap_s and live leases past hard_ttl_s.
        old_time = datetime.now(UTC) - timedelta(seconds=1200)
        gdb.transition_lease(live[1].lease_id, LeaseState.IDLE)
        gdb.touch_activity(live[1].lease_id, at=old_time)
        reapable = gdb.find_reapable_leases(now=datetime.now(UTC))
        assert any(r.lease_id == live[1].lease_id for r in reapable)

        # Per-lab `lab_budget_cap` isolates a new lab from historical spend of other labs,
        # while still strictly blocking overspend within that same lab.
        fresh_lab_lease = gdb.insert_lease(
            LeaseRecord(
                lease_id="lease-isolated-1",
                lab_id="lab-isolated",
                idempotency_key="idem-isolated-1",
                backend="colab",
                gpu_shape="A100+HM",
                state=LeaseState.PROVISIONING,
                max_budget=5.0,
            ),
            lab_budget_cap=6.0,
        )
        assert fresh_lab_lease.lease_id == "lease-isolated-1"
        with pytest.raises(BudgetExceededError, match="Lab budget exhausted"):
            gdb.insert_lease(
                LeaseRecord(
                    lease_id="lease-isolated-2",
                    lab_id="lab-isolated",
                    idempotency_key="idem-isolated-2",
                    backend="colab",
                    gpu_shape="A100+HM",
                    state=LeaseState.PROVISIONING,
                    max_budget=2.0,
                ),
                lab_budget_cap=6.0,
            )
    finally:
        gdb.close()


def test_attach_creates_isolated_git_worktree_without_mutating_source_checkout(
    sandbox_tmp_dir: Path,
    tmp_lab_paths: LabPaths,
) -> None:
    tmp_lab_paths.ensure_dirs()
    source_repo = sandbox_tmp_dir / "source_repo"
    source_repo.mkdir()
    _git_run(source_repo, "init", "-b", "main")
    (source_repo / "train.py").write_text("LR = 1e-3\n", encoding="utf-8")
    (source_repo / "dirty_user_notes.txt").write_text("user uncommitted note\n", encoding="utf-8")
    _git_run(source_repo, "add", "train.py")
    _git_run(source_repo, "commit", "-m", "initial commit")

    source_status_before = _git_run(source_repo, "status", "--porcelain")
    source_branch_before = _git_run(source_repo, "rev-parse", "--abbrev-ref", "HEAD")

    ws = WorkspaceManager(tmp_lab_paths)
    base_sha = ws.init_attach(source_repo, branch_name="weave/test-lab", base_ref="HEAD")
    assert len(base_sha) == 40
    assert (tmp_lab_paths.worktree_dir / "train.py").read_text(encoding="utf-8") == "LR = 1e-3\n"
    assert (tmp_lab_paths.worktree_dir / ".git").is_file()

    # Snapshotting an attached worktree must exclude the .git worktree pointer file.
    attach_snap = sandbox_tmp_dir / "attach_snap"
    attach_sha = ws.snapshot_code(attach_snap)
    assert len(attach_sha) == 64
    assert (attach_snap / "train.py").exists()
    assert not (attach_snap / ".git").exists()

    # Mutate tracked file, add untracked source file, and populate preserved directories.
    (tmp_lab_paths.worktree_dir / "train.py").write_text("LR = 999\n", encoding="utf-8")
    (tmp_lab_paths.worktree_dir / "scratch_exp.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_lab_paths.worktree_dir / "memory").mkdir()
    (tmp_lab_paths.worktree_dir / "memory" / "lab_notebook.md").write_text(
        "kept memory\n", encoding="utf-8"
    )
    (tmp_lab_paths.worktree_dir / ".weave_agent").mkdir()
    (tmp_lab_paths.worktree_dir / ".weave_agent" / "transcript.json").write_text(
        "[]\n", encoding="utf-8"
    )
    (tmp_lab_paths.worktree_dir / ".pixi").mkdir()
    (tmp_lab_paths.worktree_dir / ".pixi" / "env_marker").write_text("env\n", encoding="utf-8")

    decision = ws.apply_decision(
        DecisionAction.DISCARD,
        "diverged loss",
        eval_id=None,
        promote=False,
        primary_metric="fragment_all.pearson_r",
        higher_is_better=True,
    )
    assert decision.action == DecisionAction.DISCARD
    assert decision.rollback_commit == base_sha
    assert decision.promoted is False

    # Tracked edit reverted and untracked source removed, while memory/.weave_agent/.pixi survive.
    assert (tmp_lab_paths.worktree_dir / "train.py").read_text(encoding="utf-8") == "LR = 1e-3\n"
    assert not (tmp_lab_paths.worktree_dir / "scratch_exp.py").exists()
    assert (tmp_lab_paths.worktree_dir / "memory" / "lab_notebook.md").exists()
    assert (tmp_lab_paths.worktree_dir / ".weave_agent" / "transcript.json").exists()
    assert (tmp_lab_paths.worktree_dir / ".pixi" / "env_marker").exists()

    # Source repo checkout and status remain 100% untouched.
    assert _git_run(source_repo, "status", "--porcelain") == source_status_before
    assert _git_run(source_repo, "rev-parse", "--abbrev-ref", "HEAD") == source_branch_before
    assert (source_repo / "train.py").read_text(encoding="utf-8") == "LR = 1e-3\n"
    assert (source_repo / "dirty_user_notes.txt").exists()


def test_decide_keep_respects_lower_is_better_and_explicit_promote_flag(
    tmp_lab_paths: LabPaths,
) -> None:
    tmp_lab_paths.ensure_dirs()
    db = LabDB(tmp_lab_paths.db_path)
    try:
        ledger = LedgerStore(tmp_lab_paths, db, FeedbackMode.FULL)
        ws = WorkspaceManager(tmp_lab_paths)
        ws.init_greenfield({"train.py": "v = 1\n", "predict.py": "p = 1\n"})

        # Eval 1: RMSE = 0.50 -> first kept eval promotes automatically.
        (tmp_lab_paths.worktree_dir / "train.py").write_text("v = 2\n", encoding="utf-8")
        ledger.append_eval(
            _make_receipt(
                1,
                primary_metric="fragment_all.rmse",
                higher_is_better=False,
                primary_score=0.50,
            )
        )
        d1 = ws.apply_decision(
            DecisionAction.KEEP,
            "initial baseline rmse",
            eval_id=1,
            promote=False,
            primary_metric="fragment_all.rmse",
            higher_is_better=False,
        )
        ledger.append_decision(d1)
        assert d1.promoted is True
        assert d1.best_eval_id == 1

        # Eval 2: RMSE = 0.41 (< 0.50, lower is better) -> beats best and promotes.
        (tmp_lab_paths.worktree_dir / "train.py").write_text("v = 3\n", encoding="utf-8")
        ledger.append_eval(
            _make_receipt(
                2,
                primary_metric="fragment_all.rmse",
                higher_is_better=False,
                primary_score=0.41,
            )
        )
        d2 = ws.apply_decision(
            DecisionAction.KEEP,
            "lower rmse",
            eval_id=2,
            promote=False,
            primary_metric="fragment_all.rmse",
            higher_is_better=False,
        )
        ledger.append_decision(d2)
        assert d2.promoted is True
        assert d2.best_eval_id == 2

        # Eval 3: RMSE = 0.45 (> 0.41, worse) with promote=False -> kept commit, NOT promoted.
        (tmp_lab_paths.worktree_dir / "train.py").write_text("v = 4\n", encoding="utf-8")
        ledger.append_eval(
            _make_receipt(
                3,
                primary_metric="fragment_all.rmse",
                higher_is_better=False,
                primary_score=0.45,
            )
        )
        d3 = ws.apply_decision(
            DecisionAction.KEEP,
            "keep ablation without promoting",
            eval_id=3,
            promote=False,
            primary_metric="fragment_all.rmse",
            higher_is_better=False,
        )
        ledger.append_decision(d3)
        assert d3.promoted is False
        assert d3.best_eval_id == 2
        assert d3.git_commit != d2.git_commit

        # Eval 4: RMSE = 0.43 (> 0.41, worse) with explicit promote=True -> promoted!
        (tmp_lab_paths.worktree_dir / "train.py").write_text("v = 5\n", encoding="utf-8")
        ledger.append_eval(
            _make_receipt(
                4,
                primary_metric="fragment_all.rmse",
                higher_is_better=False,
                primary_score=0.43,
            )
        )
        d4 = ws.apply_decision(
            DecisionAction.KEEP,
            "10x smaller model with negligible rmse difference",
            eval_id=4,
            promote=True,
            primary_metric="fragment_all.rmse",
            higher_is_better=False,
        )
        ledger.append_decision(d4)
        assert d4.promoted is True
        assert d4.best_eval_id == 4

        # Explicit promote without rationale must fail closed.
        with pytest.raises(ValueError):
            ws.apply_decision(
                DecisionAction.KEEP,
                "   ",
                eval_id=4,
                promote=True,
                primary_metric="fragment_all.rmse",
                higher_is_better=False,
            )

        # Pivot commits HEAD without changing best_eval_id.
        (tmp_lab_paths.worktree_dir / "train.py").write_text("v = 6\n", encoding="utf-8")
        d5 = ws.apply_decision(
            DecisionAction.PIVOT,
            "try new architecture family",
            eval_id=None,
            promote=False,
            primary_metric="fragment_all.rmse",
            higher_is_better=False,
        )
        ledger.append_decision(d5)
        assert d5.action == DecisionAction.PIVOT
        assert d5.promoted is False
        assert d5.best_eval_id == 4
        assert d5.git_commit != d4.git_commit

        # Full mode mirrors raw records into paths.records_dir with 0444 permissions.
        ledger.write_anchors({"trivial": 1.2, "auto_baseline": 0.6})
        for ro_file in (
            tmp_lab_paths.records_dir / "ledger.jsonl",
            tmp_lab_paths.records_dir / "results.tsv",
            tmp_lab_paths.records_dir / "anchors.json",
            tmp_lab_paths.records_dir / "receipts" / "eval_0001.json",
            tmp_lab_paths.records_dir / "receipts" / "eval_0004.json",
        ):
            assert ro_file.exists()
            assert stat.S_IMODE(ro_file.stat().st_mode) == 0o444
        ok_mir, count_mir, err_mir = ledger.verify_chain(tmp_lab_paths.records_dir / "ledger.jsonl")
        assert ok_mir is True
        assert count_mir == 9
        assert err_mir is None
    finally:
        db.close()


def test_archive_eval_artifacts_captures_lockfiles_and_rejects_checkpoint_symlink(
    sandbox_tmp_dir: Path,
    tmp_lab_paths: LabPaths,
) -> None:
    tmp_lab_paths.ensure_dirs()
    ws = WorkspaceManager(tmp_lab_paths)
    ws.init_greenfield(
        {
            "src/model.py": "class Model: pass\n",
            "pixi.toml": "[workspace]\nname='exp'\n",
            "pixi.lock": "version: 6\n",
            "requirements.txt": "numpy>=2.0\n",
            "colab_requirements.txt": "torch>=2.4\n",
        }
    )

    # Create excluded dirs (including symlink inside .pixi) that must NOT enter code_snapshot.
    pixi_bin = tmp_lab_paths.worktree_dir / ".pixi" / "bin"
    pixi_bin.mkdir(parents=True)
    os.symlink("/usr/bin/env", pixi_bin / "env_link")
    (tmp_lab_paths.worktree_dir / "memory").mkdir()
    (tmp_lab_paths.worktree_dir / "memory" / "notes.md").write_text("memo\n", encoding="utf-8")
    (tmp_lab_paths.worktree_dir / ".weave_agent").mkdir()
    (tmp_lab_paths.worktree_dir / ".weave_agent" / "transcript.json").write_text(
        "[]\n", encoding="utf-8"
    )

    snap_dir = sandbox_tmp_dir / "code_snap"
    code_sha = ws.snapshot_code(snap_dir)
    assert len(code_sha) == 64
    assert (snap_dir / "src" / "model.py").exists()
    assert not (snap_dir / ".pixi").exists()
    assert not (snap_dir / "memory").exists()
    assert not (snap_dir / ".weave_agent").exists()
    assert not (snap_dir / ".git").exists()

    # Valid checkpoint archives cleanly with all declarative lockfiles.
    ckpt_ok = sandbox_tmp_dir / "ckpt_ok"
    ckpt_ok.mkdir()
    (ckpt_ok / "weights.bin").write_bytes(b"\x01\x02\x03\x04")

    manifest = ws.archive_eval_artifacts(1, snap_dir, ckpt_ok, tmp_lab_paths.worktree_dir)
    assert isinstance(manifest, EvalArchiveManifest)
    assert manifest.eval_id == 1
    assert manifest.code_tree_sha256 == code_sha
    assert manifest.checkpoint_dir is not None
    assert (manifest.checkpoint_dir / "weights.bin").read_bytes() == b"\x01\x02\x03\x04"
    assert manifest.checkpoint_sha256 is not None
    assert manifest.env_sha256 is not None
    assert set(manifest.env_files) == {
        "pixi.toml",
        "pixi.lock",
        "requirements.txt",
        "colab_requirements.txt",
    }
    for fname in manifest.env_files:
        assert (manifest.env_dir / fname).exists()
    assert (manifest.archive_dir / "manifest.json").exists()

    # Checkpoint containing a nested symlink must fail closed with SymlinkViolationError.
    sealed_secret = tmp_lab_paths.sealed_dir / "val_labels.parquet"
    sealed_secret.write_text("SECRET_LABELS", encoding="utf-8")
    ckpt_evil = sandbox_tmp_dir / "ckpt_evil"
    (ckpt_evil / "nested").mkdir(parents=True)
    os.symlink(sealed_secret, ckpt_evil / "nested" / "leak.parquet")

    with pytest.raises(SymlinkViolationError):
        ws.archive_eval_artifacts(2, snap_dir, ckpt_evil, tmp_lab_paths.worktree_dir)

    # Symlink in workspace source files or masquerading as .git must fail snapshot_code.
    os.symlink(sealed_secret, tmp_lab_paths.worktree_dir / "src" / ".git")
    with pytest.raises(SymlinkViolationError):
        ws.snapshot_code(sandbox_tmp_dir / "code_snap_git_symlink")
    (tmp_lab_paths.worktree_dir / "src" / ".git").unlink()

    os.symlink(sealed_secret, tmp_lab_paths.worktree_dir / "src" / "leak.py")
    with pytest.raises(SymlinkViolationError):
        ws.snapshot_code(sandbox_tmp_dir / "code_snap_evil")

    # Symlinked code_snapshot pointing to archived_code must fail closed before resolve().
    eval3_code = tmp_lab_paths.archive_dir / "eval_0003" / "code_snapshot"
    eval3_code.mkdir(parents=True)
    (eval3_code / "model.py").write_text("x = 1\n", encoding="utf-8")
    code_snap_symlink = sandbox_tmp_dir / "code_snap_symlink"
    os.symlink(eval3_code, code_snap_symlink)
    with pytest.raises(SymlinkViolationError):
        ws.archive_eval_artifacts(3, code_snap_symlink, None, tmp_lab_paths.worktree_dir)


def test_lab_db_get_and_list_sanitized_evals_fail_closed_when_null_in_restricted_modes(
    tmp_lab_paths: LabPaths,
) -> None:
    tmp_lab_paths.ensure_dirs()
    db = LabDB(tmp_lab_paths.db_path)
    try:
        raw_full = _make_receipt(1, feedback_mode=FeedbackMode.FULL)
        db.insert_eval(raw_full, sanitized_receipt=None)
        assert db.get_sanitized_eval(1) == raw_full

        for restricted_mode in (FeedbackMode.LADDER, FeedbackMode.THRESHOLDOUT):
            eval_id = 2 if restricted_mode == FeedbackMode.LADDER else 3
            raw_restricted = _make_receipt(
                eval_id,
                feedback_mode=restricted_mode,
                primary_score=0.9123,
            )
            db.insert_eval(raw_restricted, sanitized_receipt=None)
            with pytest.raises(ValueError, match="sanitized_receipt_json"):
                db.get_sanitized_eval(eval_id)
            with pytest.raises(ValueError, match="sanitized_receipt_json"):
                db.list_sanitized_evals()
    finally:
        db.close()


def test_ledger_append_fails_before_mutating_db_when_chain_corrupted(
    tmp_lab_paths: LabPaths,
) -> None:
    tmp_lab_paths.ensure_dirs()
    db = LabDB(tmp_lab_paths.db_path)
    try:
        ledger = LedgerStore(tmp_lab_paths, db, FeedbackMode.LADDER)
        ledger.append_eval(_make_receipt(1, feedback_mode=FeedbackMode.LADDER, primary_score=0.6))
        assert db.count_evals() == 1

        # Tamper with Zone 1 ledger.jsonl.
        raw_text = tmp_lab_paths.ledger_path.read_text(encoding="utf-8")
        tmp_lab_paths.ledger_path.write_text(raw_text.replace("0.6", "0.9", 1), encoding="utf-8")

        with pytest.raises(ValueError, match="corrupted"):
            ledger.append_eval(
                _make_receipt(2, feedback_mode=FeedbackMode.LADDER, primary_score=0.7)
            )
        assert db.count_evals() == 1
        assert db.get_eval(2) is None

        with pytest.raises(ValueError, match="corrupted"):
            ledger.append_decision(
                DecisionRecord(
                    lab_id="test-lab",
                    action=DecisionAction.PIVOT,
                    rationale="should not persist to db",
                )
            )
        assert db.list_decisions() == []

        # Restore Zone 1 ledger and tamper with sanitized_ledger.jsonl (must abort before DB write).
        tmp_lab_paths.ledger_path.write_text(raw_text, encoding="utf-8")
        san_text = tmp_lab_paths.sanitized_ledger_path.read_text(encoding="utf-8")
        tmp_lab_paths.sanitized_ledger_path.chmod(0o600)
        tmp_lab_paths.sanitized_ledger_path.write_text(
            san_text.replace('"eval_id":1', '"eval_id":9', 1), encoding="utf-8"
        )
        with pytest.raises(ValueError, match="corrupted"):
            ledger.append_eval(
                _make_receipt(2, feedback_mode=FeedbackMode.LADDER, primary_score=0.7)
            )
        assert db.count_evals() == 1
        assert db.get_eval(2) is None
    finally:
        db.close()


def test_lab_db_enforces_wal_foreign_keys_and_stores_all_tables(tmp_lab_paths: LabPaths) -> None:
    tmp_lab_paths.ensure_dirs()
    db = LabDB(tmp_lab_paths.db_path)
    try:
        assert db.journal_mode().lower() == "wal"
        assert db.foreign_keys_enabled() is True

        # Decision referencing non-existent eval_id fails foreign key check.
        with pytest.raises(sqlite3.IntegrityError):
            db.insert_decision(
                DecisionRecord(
                    lab_id="test-lab",
                    action=DecisionAction.KEEP,
                    rationale="bad fk",
                    eval_id=999,
                )
            )

        db.set_meta("status", "running")
        assert db.get_meta("status") == "running"

        db.insert_egress_audit(
            domain="arxiv.org",
            port=443,
            method="CONNECT",
            allowed=True,
            reason="allowlisted",
            profile="packages+literature",
            resolved_ip="128.84.21.199",
        )
        audits = db.list_egress_audit()
        assert len(audits) == 1
        assert audits[0].domain == "arxiv.org"
        assert audits[0].allowed is True

        db.insert_turn(
            TurnEvent(
                event_type="turn_end",
                lab_id="test-lab",
                episode_id=1,
                turn_index=0,
                message="ok",
                data={"tokens": 120},
            )
        )
        turns = db.list_turns(episode_id=1)
        assert len(turns) == 1
        assert turns[0].data == {"tokens": 120}

        mirror = CheckpointMirrorRecord(
            mirror_id="m1",
            lab_id="test-lab",
            job_id="job-1",
            lease_id="lease-1",
            remote_path="/content/ckpt",
            local_path="/workspace/ckpt",
            snapshot_path="/home/user/.weave/labs/test-lab/mirrors/job-1/m1",
            manifest_sha256="c" * 64,
            total_bytes=4096,
            file_count=2,
            verified=True,
        )
        db.insert_checkpoint_mirror(mirror)
        latest = db.get_latest_checkpoint_mirror("job-1")
        assert latest == mirror
    finally:
        db.close()


def test_workspace_rollback_dirty_exit_preserves_memory_and_clears_tracked_edits(
    tmp_lab_paths: LabPaths,
) -> None:
    tmp_lab_paths.ensure_dirs()
    ws = WorkspaceManager(tmp_lab_paths)
    head_sha = ws.init_greenfield({"train.py": "baseline = True\n"})
    (tmp_lab_paths.worktree_dir / "train.py").write_text("broken = True\n", encoding="utf-8")
    (tmp_lab_paths.worktree_dir / "memory").mkdir()
    (tmp_lab_paths.worktree_dir / "memory" / "notes.md").write_text("keep me\n", encoding="utf-8")
    (tmp_lab_paths.worktree_dir / ".weave_agent").mkdir()
    (tmp_lab_paths.worktree_dir / ".weave_agent" / "transcript.json").write_text(
        "[1]\n", encoding="utf-8"
    )

    rolled_sha = ws.rollback_dirty_exit()
    assert rolled_sha == head_sha
    assert (tmp_lab_paths.worktree_dir / "train.py").read_text(encoding="utf-8") == (
        "baseline = True\n"
    )
    assert (tmp_lab_paths.worktree_dir / "memory" / "notes.md").exists()
    assert (tmp_lab_paths.worktree_dir / ".weave_agent" / "transcript.json").exists()


def test_zone1_git_dir_isolation_init_attach_validation_and_thresholdout_metric_limit_block(
    sandbox_tmp_dir: Path,
    tmp_lab_paths: LabPaths,
) -> None:
    from weave.types import CampaignPolicy, EvalLimits

    tmp_lab_paths.ensure_dirs()
    db = LabDB(tmp_lab_paths.db_path)
    try:
        ws = WorkspaceManager(tmp_lab_paths, lab_id="test-lab", db=db)
        ws.init_greenfield({"train.py": "v = 1\n"})
        assert tmp_lab_paths.git_dir.is_dir()
        assert stat.S_IMODE(tmp_lab_paths.git_dir.stat().st_mode) == 0o700
        assert tmp_lab_paths.git_meta_path.is_file()
        assert stat.S_IMODE(tmp_lab_paths.git_meta_path.stat().st_mode) == 0o600
        assert ws.has_git_repo() is True
        assert ws.current_branch() == "main"

        # L3: init_attach rejects leading '-' in branch_name.
        attach_paths = LabPaths.for_lab("attach-val", weave_home=sandbox_tmp_dir / ".weave")
        attach_paths.ensure_dirs()
        attach_ws = WorkspaceManager(attach_paths)
        src_repo = sandbox_tmp_dir / "src_repo_l3"
        src_repo.mkdir()
        _git_run(src_repo, "init", "-b", "main")
        (src_repo / "a.py").write_text("x = 1\n", encoding="utf-8")
        _git_run(src_repo, "add", "a.py")
        _git_run(src_repo, "commit", "-m", "init")
        with pytest.raises(Exception, match="Invalid branch_name"):
            attach_ws.init_attach(src_repo, branch_name="--upload-pack=evil")

        # H11: redacted THRESHOLDOUT eval cannot be agent-promoted when metric limits exist.
        policy = CampaignPolicy(
            lab_id="test-lab",
            feedback_mode=FeedbackMode.THRESHOLDOUT,
            eval_limits=EvalLimits(metric_floors={"auroc": 0.7}),
        )
        tmp_lab_paths.policy_path.write_text(policy.canonical_json() + "\n", encoding="utf-8")
        ledger = LedgerStore(tmp_lab_paths, db, FeedbackMode.THRESHOLDOUT)
        raw = _make_receipt(1, primary_score=0.85, feedback_mode=FeedbackMode.THRESHOLDOUT)
        san = raw.model_copy(
            update={
                "primary_score": 0.84,
                "redacted": True,
                "feedback_message": "thresholdout_noisy",
            }
        )
        ledger.append_eval(raw, sanitized_receipt=san)
        (tmp_lab_paths.worktree_dir / "train.py").write_text("v = 2\n", encoding="utf-8")

        dec = ws.apply_decision(DecisionAction.KEEP, "redacted thresholdout", eval_id=1)
        assert dec.promoted is False
        assert dec.best_eval_id is None
        with pytest.raises(ValueError, match="THRESHOLDOUT"):
            ws.apply_decision(
                DecisionAction.KEEP, "force promote", eval_id=1, promote=True
            )
    finally:
        db.close()
