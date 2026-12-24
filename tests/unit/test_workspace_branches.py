from __future__ import annotations

import os
import stat
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from weave.lab.db import LabDB
from weave.lab.ledger import LedgerStore
from weave.lab.workspace import (
    EvalArchiveManifest,
    WorkspaceError,
    WorkspaceManager,
    resolve_zone1_git_dir,
)
from weave.paths import LabPaths, SymlinkViolationError
from weave.types import (
    BranchRecord,
    BranchState,
    DecisionAction,
    EvalReceipt,
    FeedbackMode,
    IsolationTier,
)


def _git_run(repo: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", "-C", str(repo), "-c", "user.name=Test", "-c", "user.email=test@local", *args],
        check=True,
        capture_output=True,
        text=True,
    )
    return proc.stdout.strip()


def _make_receipt(
    eval_id: int,
    *,
    lab_id: str = "test-lab",
    branch_id: str | None = None,
    round_id: int | None = None,
    primary_metric: str = "fragment_all.pearson_r",
    higher_is_better: bool = True,
    primary_score: float | None = 0.75,
    feedback_mode: FeedbackMode = FeedbackMode.FULL,
    redacted: bool = False,
) -> EvalReceipt:
    return EvalReceipt(
        eval_id=eval_id,
        lab_id=lab_id,
        branch_id=branch_id,
        round_id=round_id,
        phase="research",
        primary_metric=primary_metric,
        higher_is_better=higher_is_better,
        primary_score=primary_score,
        feedback_mode=feedback_mode,
        redacted=redacted,
        infer_s=1.0,
        ckpt_mb=8.0,
        compute_cost=0.25,
        backend="local",
        isolation_tier=IsolationTier.TIER_A_STRICT,
        git_commit="a" * 40,
        code_tree_sha256="b" * 64,
        checkpoint_sha256="c" * 64,
    )


def _make_branch_record(
    branch_id: str,
    *,
    lab_id: str = "test-lab",
    color_slot: int = 0,
    base_commit: str | None = None,
) -> BranchRecord:
    return BranchRecord(
        branch_id=branch_id,
        lab_id=lab_id,
        display_name=branch_id.replace("_", " ").title(),
        architecture_family=f"family_{branch_id}",
        hypothesis=f"Hypothesis for {branch_id}",
        color_slot=color_slot,
        state=BranchState.ACTIVE,
        base_commit=base_commit,
        head_commit=base_commit,
        created_round=1,
    )


def test_concurrent_create_branch_worktrees_isolated_and_lock_safe(
    tmp_lab_paths: LabPaths,
) -> None:
    tmp_lab_paths.ensure_dirs()
    ws = WorkspaceManager(tmp_lab_paths, lab_id="test-lab")
    base_sha = ws.init_greenfield({"train.py": "MODEL = 'base'\n", "predict.py": "P = 1\n"})

    # Add an untracked .weaveignore and base memory note to verify copy + isolation.
    (tmp_lab_paths.worktree_dir / ".weaveignore").write_text("runs/\n*.tmp\n", encoding="utf-8")
    (tmp_lab_paths.worktree_dir / "memory").mkdir(exist_ok=True)
    (tmp_lab_paths.worktree_dir / "memory" / "eda.md").write_text("base eda\n", encoding="utf-8")

    branch_ids = ["b1_dilated_cnn", "b2_borzoi_unet", "b3_hyena_ssm"]

    def _create(bid: str) -> tuple[str, Path, str]:
        wt, sha = ws.create_branch_worktree(bid)
        return bid, wt, sha

    with ThreadPoolExecutor(max_workers=3) as pool:
        created = list(pool.map(_create, branch_ids))

    seen_paths: set[Path] = set()
    seen_git_dirs: set[Path] = set()
    for bid, branch_wt, returned_sha in created:
        assert returned_sha == base_sha
        assert branch_wt == tmp_lab_paths.branch_worktree_dir(bid)
        assert branch_wt not in seen_paths
        seen_paths.add(branch_wt)

        gitdir_txt = tmp_lab_paths.branch_dir(bid) / "gitdir.txt"
        assert gitdir_txt.is_file()
        assert stat.S_IMODE(gitdir_txt.stat().st_mode) == 0o600
        resolved_gd = resolve_zone1_git_dir(tmp_lab_paths, branch_id=bid)
        assert resolved_gd is not None
        assert not resolved_gd.is_relative_to(branch_wt)
        assert resolved_gd not in seen_git_dirs
        seen_git_dirs.add(resolved_gd)

        bws = ws.for_branch(bid)
        assert bws.has_git_repo() is True
        assert bws.current_branch() == f"weave/{bid}"

        assert (branch_wt / ".git").exists()
        assert _git_run(branch_wt, "rev-parse", "--abbrev-ref", "HEAD") == f"weave/{bid}"
        assert _git_run(branch_wt, "rev-parse", "HEAD") == base_sha
        assert (branch_wt / "train.py").read_text(encoding="utf-8") == "MODEL = 'base'\n"
        assert (branch_wt / ".weaveignore").read_text(encoding="utf-8") == "runs/\n*.tmp\n"

        # Each branch has an isolated memory/ directory excluded from git status.
        mem_dir = branch_wt / "memory"
        assert mem_dir.is_dir()
        assert not (mem_dir / "eda.md").exists()
        (mem_dir / "notebook.md").write_text(f"private notes for {bid}\n", encoding="utf-8")
        assert _git_run(branch_wt, "status", "--porcelain", "--", "memory") == ""

    # Confirm private memory files did not leak across branches or into base repo.
    for bid in branch_ids:
        note = (tmp_lab_paths.branch_worktree_dir(bid) / "memory" / "notebook.md").read_text(
            encoding="utf-8"
        )
        assert note == f"private notes for {bid}\n"
    assert not (tmp_lab_paths.worktree_dir / "memory" / "notebook.md").exists()

    # Re-creating an existing branch fails by default, and succeeds cleanly with exist_ok=True.
    with pytest.raises(WorkspaceError):
        ws.create_branch_worktree("b1_dilated_cnn")

    existing_wt, existing_sha = ws.create_branch_worktree("b1_dilated_cnn", exist_ok=True)
    assert existing_wt == tmp_lab_paths.branch_worktree_dir("b1_dilated_cnn")
    assert existing_sha == base_sha


def test_fork_child_branch_from_parent_commit_carries_committed_edits(
    tmp_lab_paths: LabPaths,
) -> None:
    tmp_lab_paths.ensure_dirs()
    ws = WorkspaceManager(tmp_lab_paths, lab_id="test-lab")
    base_sha = ws.init_greenfield(
        {
            "train.py": "ARCH = 'base'\n",
            ".weaveignore": "artifacts/\n",
        }
    )

    parent_wt, parent_base = ws.create_branch_worktree("b_parent")
    assert parent_base == base_sha
    assert (parent_wt / ".weaveignore").read_text(encoding="utf-8") == "artifacts/\n"

    # Commit edits on parent branch and write private parent memory.
    (parent_wt / "train.py").write_text("ARCH = 'parent_v2'\n", encoding="utf-8")
    (parent_wt / "hybrid_head.py").write_text("HEAD = 'multiscale'\n", encoding="utf-8")
    (parent_wt / "memory" / "parent_only.md").write_text("secret parent note\n", encoding="utf-8")

    ws_parent = ws.for_branch("b_parent")
    d_parent = ws_parent.apply_decision(DecisionAction.KEEP, "parent breakthrough", round_id=1)
    parent_head = ws_parent.head_commit()
    assert d_parent.git_commit == parent_head
    assert parent_head != base_sha

    # Fork child directly from parent branch's commit SHA.
    child_wt, child_base = ws.create_branch_worktree("b_child", base_ref=parent_head)
    assert child_base == parent_head
    assert _git_run(child_wt, "rev-parse", "--abbrev-ref", "HEAD") == "weave/b_child"
    assert _git_run(child_wt, "rev-parse", "HEAD") == parent_head
    assert (child_wt / "train.py").read_text(encoding="utf-8") == "ARCH = 'parent_v2'\n"
    assert (child_wt / "hybrid_head.py").read_text(encoding="utf-8") == "HEAD = 'multiscale'\n"
    assert (child_wt / ".weaveignore").read_text(encoding="utf-8") == "artifacts/\n"
    assert (child_wt / "memory").is_dir()
    assert not (child_wt / "memory" / "parent_only.md").exists()

    # Base repo on main stays completely untouched at base_sha.
    assert ws.head_commit() == base_sha
    assert (tmp_lab_paths.worktree_dir / "train.py").read_text(encoding="utf-8") == (
        "ARCH = 'base'\n"
    )
    assert not (tmp_lab_paths.worktree_dir / "hybrid_head.py").exists()

    # exist_ok=True after parent advances HEAD returns parent's current HEAD (not base_sha).
    reopened_wt, reopened_head = ws.create_branch_worktree("b_parent", exist_ok=True)
    assert reopened_wt == parent_wt
    assert reopened_head == parent_head


def test_branch_scoped_decisions_track_per_branch_and_global_best_and_isolate_discard(
    tmp_lab_paths: LabPaths,
) -> None:
    tmp_lab_paths.ensure_dirs()
    db = LabDB(tmp_lab_paths.db_path)
    try:
        ledger = LedgerStore(tmp_lab_paths, db, FeedbackMode.FULL)
        ws = WorkspaceManager(tmp_lab_paths, "test-lab", db=db)
        base_sha = ws.init_greenfield({"train.py": "v = 0\n"})

        wt_a, _ = ws.create_branch_worktree("branch_a")
        wt_b, _ = ws.create_branch_worktree("branch_b")
        wt_c, _ = ws.create_branch_worktree("branch_c")
        db.upsert_branch(_make_branch_record("branch_a", color_slot=0, base_commit=base_sha))
        db.upsert_branch(_make_branch_record("branch_b", color_slot=1, base_commit=base_sha))
        db.upsert_branch(_make_branch_record("branch_c", color_slot=2, base_commit=base_sha))

        ws_a = ws.for_branch("branch_a")
        ws_b = ws.for_branch("branch_b")
        ws_c = ws.for_branch("branch_c")

        assert ws_a.worktree_dir == wt_a
        assert ws_a.branch_id == "branch_a"
        assert ws_b.worktree_dir == wt_b
        assert ws_b.branch_id == "branch_b"
        with pytest.raises(AttributeError):
            ws_a.worktree_dir = wt_b  # type: ignore[misc]
        with pytest.raises(AttributeError):
            ws_a.branch_id = "branch_b"  # type: ignore[misc]

        # 1. Branch A eval 1 = 0.80 -> promotes BOTH Branch A best and Global best.
        (wt_a / "train.py").write_text("v = 'a1'\n", encoding="utf-8")
        ledger.append_eval(_make_receipt(1, branch_id="branch_a", round_id=1, primary_score=0.80))
        d1 = ws_a.apply_decision(DecisionAction.KEEP, "branch a baseline", eval_id=1, round_id=1)
        ledger.append_decision(d1)

        assert d1.branch_id == "branch_a"
        assert d1.round_id == 1
        assert d1.promoted is True
        assert d1.best_eval_id == 1
        assert db.get_best_eval_id() == 1
        assert db.get_best_eval_id("branch_a") == 1
        branch_a_rec = db.get_branch("branch_a")
        assert branch_a_rec is not None
        assert branch_a_rec.best_eval_id == 1
        assert branch_a_rec.head_commit == d1.git_commit

        # 2. Branch B eval 2 = 0.60 (< 0.80) -> promotes Branch B best, keeps Global best = 1!
        (wt_b / "train.py").write_text("v = 'b1'\n", encoding="utf-8")
        ledger.append_eval(_make_receipt(2, branch_id="branch_b", round_id=1, primary_score=0.60))
        d2 = ws_b.apply_decision(DecisionAction.KEEP, "branch b baseline", eval_id=2, round_id=1)
        ledger.append_decision(d2)

        assert d2.branch_id == "branch_b"
        assert d2.round_id == 1
        assert d2.promoted is True
        assert d2.best_eval_id == 1
        assert db.get_best_eval_id() == 1
        assert db.get_best_eval_id("branch_a") == 1
        assert db.get_best_eval_id("branch_b") == 2
        branch_b_rec = db.get_branch("branch_b")
        assert branch_b_rec is not None
        assert branch_b_rec.best_eval_id == 2
        assert branch_b_rec.head_commit == d2.git_commit

        # 3. Branch B eval 3 = 0.55 (< 0.60, promote=False) -> commits head, does not promote.
        (wt_b / "train.py").write_text("v = 'b2_ablation'\n", encoding="utf-8")
        ledger.append_eval(_make_receipt(3, branch_id="branch_b", round_id=1, primary_score=0.55))
        d3 = ws_b.apply_decision(DecisionAction.KEEP, "branch b ablation", eval_id=3, round_id=1)
        ledger.append_decision(d3)

        assert d3.promoted is False
        assert d3.best_eval_id == 1
        assert d3.git_commit != d2.git_commit
        assert db.get_best_eval_id() == 1
        assert db.get_best_eval_id("branch_b") == 2
        branch_b_rec = db.get_branch("branch_b")
        assert branch_b_rec is not None
        assert branch_b_rec.best_eval_id == 2
        assert branch_b_rec.head_commit == d3.git_commit

        # 4. Branch B eval 4 = 0.92 (> 0.80) -> promotes BOTH Branch B best and Global best = 4!
        (wt_b / "train.py").write_text("v = 'b3_winner'\n", encoding="utf-8")
        ledger.append_eval(_make_receipt(4, branch_id="branch_b", round_id=2, primary_score=0.92))
        d4 = ws_b.apply_decision(
            DecisionAction.KEEP, "branch b breakthrough", eval_id=4, round_id=2
        )
        ledger.append_decision(d4)

        assert d4.promoted is True
        assert d4.best_eval_id == 4
        assert db.get_best_eval_id() == 4
        assert db.get_best_eval_id("branch_b") == 4
        assert db.get_best_eval_id("branch_a") == 1

        # 4b. Explicit promote=True on Branch A with lower score (0.72 < 0.92) promotes Branch A's
        # own best without demoting Branch B's superior Global champion (eval 4)!
        (wt_a / "train.py").write_text("v = 'a_compact'\n", encoding="utf-8")
        ledger.append_eval(_make_receipt(5, branch_id="branch_a", round_id=2, primary_score=0.72))
        d5 = ws_a.apply_decision(
            DecisionAction.KEEP,
            "compact branch a architecture",
            eval_id=5,
            promote=True,
            round_id=2,
        )
        ledger.append_decision(d5)
        assert d5.promoted is True
        assert d5.best_eval_id == 4
        assert db.get_best_eval_id() == 4
        assert db.get_best_eval_id("branch_a") == 5
        branch_a_after_promote = db.get_branch("branch_a")
        assert branch_a_after_promote is not None
        assert branch_a_after_promote.best_eval_id == 5

        # 5. PIVOT on Branch A updates Branch A head_commit while preserving Global best = 4.
        (wt_a / "train.py").write_text("v = 'a2_pivot'\n", encoding="utf-8")
        d_piv = ws_a.apply_decision(DecisionAction.PIVOT, "switch to u-net blocks", round_id=2)
        ledger.append_decision(d_piv)

        assert d_piv.branch_id == "branch_a"
        assert d_piv.round_id == 2
        assert d_piv.promoted is False
        assert d_piv.best_eval_id == 4
        assert db.get_best_eval_id() == 4
        branch_a_rec = db.get_branch("branch_a")
        assert branch_a_rec is not None
        assert branch_a_rec.head_commit == d_piv.git_commit
        assert branch_a_rec.best_eval_id == 5

        # 6. DISCARD on Branch A resets ONLY Branch A (not Branch B, not base main).
        (wt_a / "train.py").write_text("v = 'a_broken'\n", encoding="utf-8")
        (wt_a / "scratch_bad.py").write_text("bad = 1\n", encoding="utf-8")
        (wt_a / "memory" / "a_mem.md").write_text("keep a memory\n", encoding="utf-8")
        (wt_b / "train.py").write_text("v = 'b_uncommitted_wip'\n", encoding="utf-8")
        (wt_b / "memory" / "b_mem.md").write_text("keep b memory\n", encoding="utf-8")

        d_disc = ws_a.apply_decision(DecisionAction.DISCARD, "nan loss", round_id=2)
        ledger.append_decision(d_disc)

        assert d_disc.branch_id == "branch_a"
        assert d_disc.round_id == 2
        assert d_disc.best_eval_id == 4
        assert d_disc.rollback_commit == d_piv.git_commit
        assert (wt_a / "train.py").read_text(encoding="utf-8") == "v = 'a2_pivot'\n"
        assert not (wt_a / "scratch_bad.py").exists()
        assert (wt_a / "memory" / "a_mem.md").exists()

        # Sibling Branch B and base main remain completely untouched!
        assert (wt_b / "train.py").read_text(encoding="utf-8") == "v = 'b_uncommitted_wip'\n"
        assert (wt_b / "memory" / "b_mem.md").exists()
        assert ws.head_commit() == base_sha
        assert (tmp_lab_paths.worktree_dir / "train.py").read_text(encoding="utf-8") == "v = 0\n"

        # 7. rollback_dirty_exit on Branch B resets only Branch B's uncommitted tracked edit.
        rolled_b = ws_b.rollback_dirty_exit()
        assert rolled_b == d4.git_commit
        assert (wt_b / "train.py").read_text(encoding="utf-8") == "v = 'b3_winner'\n"
        assert (wt_b / "memory" / "b_mem.md").exists()

        # 8. STOP on Branch A tags branch_id/round_id and preserves global best.
        d_stop = ws_a.apply_decision(DecisionAction.STOP, "round cap reached", round_id=2)
        assert d_stop.branch_id == "branch_a"
        assert d_stop.round_id == 2
        assert d_stop.best_eval_id == 4
        assert d_stop.git_commit == ws_a.head_commit()

        # 9. Concurrent KEEP commits across 3 branches serialize cleanly via shared git_lock.
        def _concurrent_commit(args: tuple[WorkspaceManager, Path, str]) -> str:
            bws, bwt, label = args
            (bwt / "train.py").write_text(f"v = '{label}'\n", encoding="utf-8")
            rec = bws.apply_decision(DecisionAction.KEEP, f"concurrent {label}", round_id=3)
            assert rec.git_commit is not None
            return rec.git_commit

        with ThreadPoolExecutor(max_workers=3) as pool:
            shas = list(
                pool.map(
                    _concurrent_commit,
                    [(ws_a, wt_a, "ca"), (ws_b, wt_b, "cb"), (ws_c, wt_c, "cc")],
                )
            )
        assert len(set(shas)) == 3
        assert ws.head_commit() == base_sha
    finally:
        db.close()


def test_branch_snapshot_and_archive_eval_artifacts_and_symlink_safety(
    sandbox_tmp_dir: Path,
    tmp_lab_paths: LabPaths,
) -> None:
    tmp_lab_paths.ensure_dirs()
    ws = WorkspaceManager(tmp_lab_paths, lab_id="test-lab")
    base_sha = ws.init_greenfield(
        {
            "src/model.py": "MODEL = 'base'\n",
            "requirements.txt": "numpy==1.26\n",
        }
    )

    wt_b1, _ = ws.create_branch_worktree("b1")
    (wt_b1 / "src" / "model.py").write_text("MODEL = 'branch_b1_unet'\n", encoding="utf-8")
    (wt_b1 / "requirements.txt").write_text("torch==2.5.0\n", encoding="utf-8")
    (wt_b1 / ".weaveignore").write_text("scratch_out/\n", encoding="utf-8")
    (wt_b1 / "scratch_out").mkdir()
    (wt_b1 / "scratch_out" / "big.bin").write_bytes(b"ignored")

    ws_b1 = ws.for_branch("b1")
    ws_b1.apply_decision(DecisionAction.KEEP, "branch b1 model", round_id=1)
    b1_head = ws_b1.head_commit()
    assert b1_head != base_sha

    # Excluded dirs (including symlink inside .pixi) must not enter branch snapshot.
    pixi_bin = wt_b1 / ".pixi" / "bin"
    pixi_bin.mkdir(parents=True)
    os.symlink("/usr/bin/env", pixi_bin / "env_link")
    (wt_b1 / "memory" / "notes.md").write_text("branch memory\n", encoding="utf-8")

    snap_dir = sandbox_tmp_dir / "snap_b1"
    code_sha = ws_b1.snapshot_code(snap_dir)
    assert len(code_sha) == 64
    assert (snap_dir / "src" / "model.py").read_text(encoding="utf-8") == (
        "MODEL = 'branch_b1_unet'\n"
    )
    assert not (snap_dir / "scratch_out").exists()
    assert not (snap_dir / "memory").exists()
    assert not (snap_dir / ".pixi").exists()
    assert not (snap_dir / ".git").exists()

    # Archive from branch worktree captures branch's lockfiles and branch HEAD commit.
    ckpt_dir = sandbox_tmp_dir / "ckpt_b1"
    ckpt_dir.mkdir()
    (ckpt_dir / "weights.pt").write_bytes(b"b1weights")

    manifest_1 = ws_b1.archive_eval_artifacts(1, snap_dir, ckpt_dir, ws_b1.worktree_dir)
    assert isinstance(manifest_1, EvalArchiveManifest)
    assert manifest_1.eval_id == 1
    assert manifest_1.git_commit == b1_head
    assert manifest_1.code_tree_sha256 == code_sha
    assert (manifest_1.code_snapshot_dir / "src" / "model.py").read_text(encoding="utf-8") == (
        "MODEL = 'branch_b1_unet'\n"
    )
    assert (manifest_1.env_dir / "requirements.txt").read_text(encoding="utf-8") == "torch==2.5.0\n"

    # Calling archive_eval_artifacts without explicit worktree defaults to branch worktree.
    manifest_2 = ws_b1.archive_eval_artifacts(2, snap_dir, None)
    assert manifest_2.git_commit == b1_head
    assert (manifest_2.env_dir / "requirements.txt").read_text(encoding="utf-8") == "torch==2.5.0\n"

    # Symlink in branch source tree fails snapshot_code.
    sealed_secret = tmp_lab_paths.sealed_dir / "val_labels.parquet"
    sealed_secret.write_text("SECRET", encoding="utf-8")
    os.symlink(sealed_secret, wt_b1 / "src" / "leak.py")
    with pytest.raises(SymlinkViolationError):
        ws_b1.snapshot_code(sandbox_tmp_dir / "snap_evil")
    (wt_b1 / "src" / "leak.py").unlink()

    # Symlink in branch path components fails closed across create/for_branch/remove.
    outside_dir = sandbox_tmp_dir / "outside_target"
    outside_dir.mkdir()
    evil_branch_dir = tmp_lab_paths.branches_dir / "evil_link"
    os.symlink(outside_dir, evil_branch_dir)
    with pytest.raises(SymlinkViolationError):
        ws.create_branch_worktree("evil_link")
    with pytest.raises(SymlinkViolationError):
        ws.for_branch("evil_link")
    with pytest.raises(SymlinkViolationError):
        ws.remove_branch_worktree("evil_link")
    evil_branch_dir.unlink()

    # Symlink at branch worktree leaf also fails closed.
    evil_wt_parent = tmp_lab_paths.branches_dir / "evil_leaf"
    evil_wt_parent.mkdir(parents=True)
    os.symlink(outside_dir, evil_wt_parent / "worktree")
    with pytest.raises(SymlinkViolationError):
        ws.create_branch_worktree("evil_leaf")
    (evil_wt_parent / "worktree").unlink()

    # Symlink at branches_dir root also fails closed.
    paths_sym = LabPaths.for_lab("sym-branches-lab", weave_home=sandbox_tmp_dir / ".weave")
    paths_sym.ensure_dirs()
    paths_sym.branches_dir.rmdir()
    os.symlink(outside_dir, paths_sym.branches_dir)
    ws_sym = WorkspaceManager(paths_sym, lab_id="sym-branches-lab")
    ws_sym.init_greenfield({"train.py": "x = 1\n"})
    with pytest.raises(SymlinkViolationError):
        ws_sym.create_branch_worktree("b_ok")

    # Invalid / reserved branch IDs and malicious base_ref are rejected.
    with pytest.raises(ValueError):
        ws.create_branch_worktree("../escape")
    with pytest.raises(ValueError):
        ws.create_branch_worktree("coordinator")
    with pytest.raises(WorkspaceError):
        ws.create_branch_worktree("b_bad_ref", base_ref="--all")
    with pytest.raises(WorkspaceError):
        ws.create_branch_worktree("b_missing_ref", base_ref="deadbeef" * 5)


def test_remove_branch_worktree_cleanup_and_optional_branch_deletion(
    tmp_lab_paths: LabPaths,
) -> None:
    tmp_lab_paths.ensure_dirs()
    ws = WorkspaceManager(tmp_lab_paths, lab_id="test-lab")
    base_sha = ws.init_greenfield({"train.py": "v = 1\n"})

    wt_tmp, _ = ws.create_branch_worktree("b_temp")
    (wt_tmp / "train.py").write_text("v = 'dirty'\n", encoding="utf-8")
    (wt_tmp / "untracked.py").write_text("u = 1\n", encoding="utf-8")

    # Remove worktree while retaining git branch ref.
    ws.remove_branch_worktree("b_temp", delete_git_branch=False)
    assert not wt_tmp.exists()
    branch_list = _git_run(tmp_lab_paths.worktree_dir, "branch", "--list", "weave/b_temp")
    assert branch_list == "weave/b_temp"

    # Now delete the git branch too, and verify idempotency on repeated call.
    ws.remove_branch_worktree("b_temp", delete_git_branch=True)
    assert _git_run(tmp_lab_paths.worktree_dir, "branch", "--list", "weave/b_temp") == ""
    ws.remove_branch_worktree("b_temp", delete_git_branch=True)

    # Re-creating the branch after full deletion succeeds cleanly.
    wt_recreated, recreated_sha = ws.create_branch_worktree("b_temp")
    assert wt_recreated == tmp_lab_paths.branch_worktree_dir("b_temp")
    assert recreated_sha == base_sha
    assert ws.head_commit() == base_sha


def test_branch_keep_under_ladder_redacted_preserves_anti_oracle_invariant(
    tmp_lab_paths: LabPaths,
) -> None:
    tmp_lab_paths.ensure_dirs()
    db = LabDB(tmp_lab_paths.db_path)
    try:
        ledger = LedgerStore(tmp_lab_paths, db, FeedbackMode.LADDER)
        ws = WorkspaceManager(tmp_lab_paths, "test-lab", db=db)
        base_sha = ws.init_greenfield({"train.py": "v = 0\n"})
        wt_a, _ = ws.create_branch_worktree("branch_a")
        db.upsert_branch(_make_branch_record("branch_a", color_slot=0, base_commit=base_sha))
        ws_a = ws.for_branch("branch_a")

        # Insert a LADDER-redacted eval (sanitized primary_score=None, redacted=True).
        raw = _make_receipt(
            1,
            branch_id="branch_a",
            round_id=1,
            primary_score=0.91,
            feedback_mode=FeedbackMode.LADDER,
            redacted=False,
        )
        sanitized = raw.model_copy(
            update={"primary_score": None, "redacted": True, "feedback_message": "no_improvement"}
        )
        ledger.append_eval(raw, sanitized_receipt=sanitized)

        (wt_a / "train.py").write_text("v = 1\n", encoding="utf-8")
        d1 = ws_a.apply_decision(DecisionAction.KEEP, "redacted keep", eval_id=1, round_id=1)
        ledger.append_decision(d1)

        assert d1.promoted is False
        assert d1.best_eval_id is None
        assert db.get_best_eval_id() is None
        assert db.get_best_eval_id("branch_a") is None
        branch_rec = db.get_branch("branch_a")
        assert branch_rec is not None
        assert branch_rec.best_eval_id is None
        assert branch_rec.head_commit == d1.git_commit
    finally:
        db.close()


def test_single_branch_backwards_compatibility(
    sandbox_tmp_dir: Path,
    tmp_lab_paths: LabPaths,
) -> None:
    tmp_lab_paths.ensure_dirs()
    db = LabDB(tmp_lab_paths.db_path)
    try:
        ledger = LedgerStore(tmp_lab_paths, db, FeedbackMode.FULL)
        # Positional lab_id + keyword db must work cleanly alongside legacy keyword form.
        ws = WorkspaceManager(tmp_lab_paths, "test-lab", db=db)
        assert ws.worktree_dir == tmp_lab_paths.worktree_dir
        assert ws.branch_id is None

        base_sha = ws.init_greenfield({"train.py": "v = 1\n"})
        assert ws.head_commit() == base_sha

        (tmp_lab_paths.worktree_dir / "train.py").write_text("v = 2\n", encoding="utf-8")
        ledger.append_eval(_make_receipt(1, primary_score=0.70))
        d1 = ws.apply_decision(DecisionAction.KEEP, "first keep", eval_id=1)
        ledger.append_decision(d1)

        assert d1.branch_id is None
        assert d1.round_id is None
        assert d1.promoted is True
        assert d1.best_eval_id == 1
        assert db.get_best_eval_id() == 1

        # Worse eval with explicit promote=True overrides best_eval_id in single-branch mode.
        (tmp_lab_paths.worktree_dir / "train.py").write_text("v = 3\n", encoding="utf-8")
        ledger.append_eval(_make_receipt(2, primary_score=0.65))
        d2 = ws.apply_decision(
            DecisionAction.KEEP,
            "explicit promote smaller model",
            eval_id=2,
            promote=True,
        )
        ledger.append_decision(d2)
        assert d2.promoted is True
        assert d2.best_eval_id == 2
        assert db.get_best_eval_id() == 2

        snap = sandbox_tmp_dir / "legacy_snap"
        sha = ws.snapshot_code(snap)
        assert len(sha) == 64
        manifest = ws.archive_eval_artifacts(2, snap, None, tmp_lab_paths.worktree_dir)
        assert manifest.git_commit == ws.head_commit()
    finally:
        db.close()


def test_branch_keep_lower_is_better_and_mirror_exclude_isolation(
    sandbox_tmp_dir: Path,
    tmp_lab_paths: LabPaths,
) -> None:
    from weave.types import CheckpointMirrorRecord

    tmp_lab_paths.ensure_dirs()
    db = LabDB(tmp_lab_paths.db_path)
    try:
        ledger = LedgerStore(tmp_lab_paths, db, FeedbackMode.FULL)
        ws = WorkspaceManager(tmp_lab_paths, "test-lab", db=db)
        base_sha = ws.init_greenfield({"train.py": "v = 0\n"})

        wt_a, _ = ws.create_branch_worktree("b_alpha")
        wt_b, _ = ws.create_branch_worktree("b_beta")
        db.upsert_branch(_make_branch_record("b_alpha", color_slot=0, base_commit=base_sha))
        db.upsert_branch(_make_branch_record("b_beta", color_slot=1, base_commit=base_sha))
        ws_a = ws.for_branch("b_alpha")
        ws_b = ws.for_branch("b_beta")

        # Register a relative checkpoint mirror strictly scoped to b_alpha.
        db.insert_checkpoint_mirror(
            CheckpointMirrorRecord(
                mirror_id="m-alpha-1",
                lab_id="test-lab",
                branch_id="b_alpha",
                job_id="job-a1",
                remote_path="/remote/ckpts",
                local_path="ckpt_alpha",
                snapshot_path=str(tmp_lab_paths.mirrors_dir / "m-alpha-1"),
                manifest_sha256="d" * 64,
            )
        )
        (wt_a / "ckpt_alpha").mkdir()
        (wt_a / "ckpt_alpha" / "weights.bin").write_bytes(b"a")
        (wt_b / "ckpt_alpha").mkdir()
        (wt_b / "ckpt_alpha" / "code.py").write_text("x = 1\n", encoding="utf-8")

        snap_a = sandbox_tmp_dir / "snap_alpha"
        snap_b = sandbox_tmp_dir / "snap_beta"
        ws_a.snapshot_code(snap_a)
        ws_b.snapshot_code(snap_b)
        assert not (snap_a / "ckpt_alpha").exists()
        assert (snap_b / "ckpt_alpha" / "code.py").exists()

        # Passing an evaluated local checkpoint via extra_excludes avoids duplicating weights in
        # code_snapshot while keeping sibling code files intact.
        (wt_b / "checkpoints" / "v1").mkdir(parents=True)
        (wt_b / "checkpoints" / "v1" / "weights.bin").write_bytes(b"heavy")
        (wt_b / "checkpoints" / "loader.py").write_text("x = 2\n", encoding="utf-8")
        snap_b_ex = sandbox_tmp_dir / "snap_beta_excluded_ckpt"
        ws_b.snapshot_code(snap_b_ex, extra_excludes=(wt_b / "checkpoints" / "v1",))
        assert not (snap_b_ex / "checkpoints" / "v1").exists()
        assert (snap_b_ex / "checkpoints" / "loader.py").is_file()

        # lower_is_better: b_alpha gets RMSE=0.40, b_beta gets RMSE=0.55 (promotes b_beta only),
        # then b_beta gets RMSE=0.35 (promotes both b_beta and global).
        ledger.append_eval(
            _make_receipt(
                1,
                branch_id="b_alpha",
                primary_metric="fragment_all.rmse",
                higher_is_better=False,
                primary_score=0.40,
            )
        )
        d1 = ws_a.apply_decision(
            DecisionAction.KEEP,
            "alpha rmse 0.40",
            eval_id=1,
            primary_metric="fragment_all.rmse",
            higher_is_better=False,
        )
        ledger.append_decision(d1)
        assert d1.promoted is True
        assert d1.best_eval_id == 1

        ledger.append_eval(
            _make_receipt(
                2,
                branch_id="b_beta",
                primary_metric="fragment_all.rmse",
                higher_is_better=False,
                primary_score=0.55,
            )
        )
        d2 = ws_b.apply_decision(
            DecisionAction.KEEP,
            "beta rmse 0.55",
            eval_id=2,
            primary_metric="fragment_all.rmse",
            higher_is_better=False,
        )
        ledger.append_decision(d2)
        assert d2.promoted is True
        assert d2.best_eval_id == 1
        assert db.get_best_eval_id() == 1
        assert db.get_best_eval_id("b_beta") == 2

        ledger.append_eval(
            _make_receipt(
                3,
                branch_id="b_beta",
                primary_metric="fragment_all.rmse",
                higher_is_better=False,
                primary_score=0.35,
            )
        )
        d3 = ws_b.apply_decision(
            DecisionAction.KEEP,
            "beta rmse 0.35",
            eval_id=3,
            primary_metric="fragment_all.rmse",
            higher_is_better=False,
        )
        ledger.append_decision(d3)
        assert d3.promoted is True
        assert d3.best_eval_id == 3
        assert db.get_best_eval_id() == 3
        assert db.get_best_eval_id("b_beta") == 3
        assert db.get_best_eval_id("b_alpha") == 1
    finally:
        db.close()
