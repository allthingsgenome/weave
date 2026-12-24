from __future__ import annotations

import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import pytest
from pydantic import ValidationError

from weave.lab.db import GlobalLeaseDB, LabDB, LeaseConflictError
from weave.lab.ledger import LedgerStore, redact_eval_receipt, verify_lab_integrity
from weave.paths import LabPaths, PathContainmentError, validate_branch_id
from weave.types import (
    PORTFOLIO_PALETTE,
    BranchRecord,
    BranchState,
    CampaignPolicy,
    CheckpointMirrorRecord,
    DecisionAction,
    DecisionRecord,
    EvalReceipt,
    ExplorationMode,
    FeedbackMode,
    IsolationTier,
    LeaseRecord,
    LeaseState,
    RoundAllocation,
    TurnEvent,
    branch_color_hex,
    canonical_json,
)


def _make_branch(
    branch_id: str,
    *,
    lab_id: str = "test-lab",
    display_name: str | None = None,
    architecture_family: str = "dilated_conv",
    hypothesis: str = "wide receptive field",
    color_slot: int = 0,
    state: BranchState = BranchState.PENDING,
    created_round: int = 1,
    best_eval_id: int | None = None,
    round_budget_cap: float | None = 50.0,
    round_eval_cap: int | None = 3,
) -> BranchRecord:
    now = datetime.now(UTC)
    return BranchRecord(
        branch_id=branch_id,
        lab_id=lab_id,
        display_name=display_name or f"Branch {branch_id}",
        architecture_family=architecture_family,
        hypothesis=hypothesis,
        color_slot=color_slot,
        state=state,
        created_round=created_round,
        best_eval_id=best_eval_id,
        round_budget_cap=round_budget_cap,
        round_eval_cap=round_eval_cap,
        created_at=now,
        updated_at=now,
    )


def _make_receipt(
    eval_id: int,
    *,
    lab_id: str = "test-lab",
    phase: Literal["baseline", "research", "ood_test"] = "research",
    primary_score: float | None = 0.75,
    feedback_mode: FeedbackMode = FeedbackMode.FULL,
    compute_cost: float = 0.0,
    lease_id: str | None = None,
    branch_id: str | None = None,
    round_id: int | None = None,
) -> EvalReceipt:
    return EvalReceipt(
        eval_id=eval_id,
        lab_id=lab_id,
        phase=phase,
        primary_metric="fragment_all.pearson_r",
        higher_is_better=True,
        primary_score=primary_score,
        feedback_mode=feedback_mode,
        oof_score=0.71,
        oof_val_gap=0.04,
        oof_val_gap_band="small",
        secondary_metrics={"aux": 0.8},
        bootstrap_ci={"low": 0.7, "high": 0.8},
        sbs_score=0.5,
        infer_s=1.0,
        ckpt_mb=10.0,
        compute_cost=compute_cost,
        lease_id=lease_id,
        backend="local",
        isolation_tier=IsolationTier.TIER_A_STRICT,
        git_commit="abc1234",
        code_tree_sha256="a" * 64,
        checkpoint_sha256="b" * 64,
        branch_id=branch_id,
        round_id=round_id,
    )


# ---------------------------------------------------------------------------
# 1. Core portfolio schemas & CampaignPolicy backwards compatibility
# ---------------------------------------------------------------------------


def test_portfolio_palette_and_enums() -> None:
    assert PORTFOLIO_PALETTE == (
        "#2AD2CB",
        "#E99F2D",
        "#A78BFA",
        "#FB7185",
        "#84CC16",
        "#38BDF8",
        "#F472B6",
        "#FACC15",
    )
    for slot in range(16):
        assert branch_color_hex(slot) == PORTFOLIO_PALETTE[slot % len(PORTFOLIO_PALETTE)]

    assert ExplorationMode.SINGLE.value == "single"
    assert ExplorationMode.PORTFOLIO.value == "portfolio"
    assert [s.value for s in BranchState] == [
        "pending",
        "active",
        "round_complete",
        "pruned",
        "completed",
        "failed",
    ]


def test_campaign_policy_backwards_compat_and_portfolio_validation() -> None:
    # Legacy JSON produced before portfolio fields existed must load cleanly
    # and yield the exact same canonical SHA-256 as the pre-portfolio policy payload.
    legacy_payload = {
        "schema_version": 1,
        "lab_id": "epic_csrna_v1",
        "task_name": "seq2initiation",
        "primary_metric": "val_pearson",
        "higher_is_better": True,
        "allowed_backends": ["local", "colab"],
        "allowed_gpus": ["T4", "A100+HM"],
        "allow_high_burn": False,
        "max_compute_budget": 100.0,
        "reserve_budget": 10.0,
        "budget_unit": "ccu",
        "max_val_evals": 25,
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
        "baseline_budget_min": 30,
        "baseline_max_evals": 3,
        "rc_consistency_enabled": True,
        "homology_threshold": 0.5,
        "reference_score": None,
        "task_config": {},
        "created_at": "2026-12-10T00:00:00Z",
    }
    import hashlib

    expected_legacy_sha = hashlib.sha256(canonical_json(legacy_payload).encode("utf-8")).hexdigest()
    loaded = CampaignPolicy.model_validate_json(json.dumps(legacy_payload))

    assert loaded.exploration_mode == ExplorationMode.SINGLE
    assert loaded.portfolio_branches == 1
    assert loaded.max_parallel_branches == 1
    assert loaded.portfolio_branch_specs == []
    assert loaded.shared_eda_enabled is True
    assert loaded.canonical_sha256() == expected_legacy_sha

    # Valid portfolio policy validates and alters canonical SHA-256 on any portfolio mutation.
    portfolio_policy = CampaignPolicy(
        lab_id="lab-port",
        exploration_mode=ExplorationMode.PORTFOLIO,
        portfolio_branches=3,
        max_parallel_branches=2,
        portfolio_branch_specs=["cnn: dilated 1bp cnn", "unet: residual u-net"],
        shared_eda_enabled=True,
    )
    sha_base = portfolio_policy.canonical_sha256()
    assert sha_base != loaded.canonical_sha256()
    assert (
        portfolio_policy.model_copy(update={"shared_eda_enabled": False}).canonical_sha256()
        != sha_base
    )
    assert (
        loaded.model_copy(update={"shared_eda_enabled": False}).canonical_sha256()
        != expected_legacy_sha
    )

    # Portfolio mode requires portfolio_branches >= 2.
    with pytest.raises(ValidationError, match="portfolio_branches"):
        CampaignPolicy(
            lab_id="bad-port",
            exploration_mode=ExplorationMode.PORTFOLIO,
            portfolio_branches=1,
            max_parallel_branches=1,
        )

    # max_parallel_branches cannot exceed portfolio_branches.
    with pytest.raises(ValidationError, match="max_parallel_branches"):
        CampaignPolicy(
            lab_id="bad-par",
            exploration_mode=ExplorationMode.PORTFOLIO,
            portfolio_branches=3,
            max_parallel_branches=4,
        )

    with pytest.raises(ValidationError, match="max_parallel_branches"):
        CampaignPolicy(
            lab_id="bad-single-par",
            exploration_mode=ExplorationMode.SINGLE,
            portfolio_branches=1,
            max_parallel_branches=2,
        )


def test_branch_record_round_allocation_and_tagged_models_strict_validation() -> None:
    b = _make_branch("b1_cnn")
    assert b.state == BranchState.PENDING
    assert b.cumulative_cost == 0.0
    assert b.evals_used == 0

    with pytest.raises(ValidationError):
        BranchRecord.model_validate({**b.model_dump(), "unknown_extra": 1})
    with pytest.raises(ValidationError):
        BranchRecord.model_validate({**b.model_dump(), "cumulative_cost": float("nan")})
    with pytest.raises(ValidationError):
        BranchRecord.model_validate({**b.model_dump(), "best_eval_id": 0})

    alloc = RoundAllocation(
        round_id=1,
        branch_id="b1_cnn",
        budget_cap=25.0,
        eval_cap=3,
        directives="Focus on dilated receptive field.",
    )
    assert alloc.status == "pending"
    assert alloc.cost_spent == 0.0
    assert alloc.evals_used == 0
    with pytest.raises(ValidationError):
        RoundAllocation.model_validate({**alloc.model_dump(), "round_id": 0})
    with pytest.raises(ValidationError):
        RoundAllocation.model_validate({**alloc.model_dump(), "extra_key": True})
    with pytest.raises(ValidationError):
        RoundAllocation.model_validate({**alloc.model_dump(), "budget_cap": float("inf")})

    # Optional branch_id / round_id on existing records.
    receipt = _make_receipt(1, branch_id="b1_cnn", round_id=2)
    assert receipt.branch_id == "b1_cnn"
    assert receipt.round_id == 2
    with pytest.raises(ValidationError):
        _make_receipt(1, round_id=-1)

    dec = DecisionRecord(
        lab_id="test-lab",
        action=DecisionAction.KEEP,
        eval_id=1,
        branch_id="b1_cnn",
        round_id=2,
    )
    assert dec.branch_id == "b1_cnn"
    assert dec.round_id == 2

    turn = TurnEvent(event_type="turn_start", lab_id="test-lab", branch_id="b1_cnn", round_id=0)
    assert turn.branch_id == "b1_cnn"
    assert turn.round_id == 0

    lease = LeaseRecord(
        lease_id="l1",
        lab_id="test-lab",
        idempotency_key="k1",
        backend="colab",
        branch_id="b1_cnn",
    )
    assert lease.branch_id == "b1_cnn"

    mirror = CheckpointMirrorRecord(
        mirror_id="m1",
        lab_id="test-lab",
        job_id="j1",
        remote_path="/content/ckpt",
        local_path="/tmp/local",
        snapshot_path="/tmp/snap",
        manifest_sha256="c" * 64,
        branch_id="b1_cnn",
    )
    assert mirror.branch_id == "b1_cnn"


# ---------------------------------------------------------------------------
# 2. Branch ID validation & LabPaths portfolio containment
# ---------------------------------------------------------------------------


def test_validate_branch_id_and_lab_paths_containment(tmp_path: Path) -> None:
    for good in ("b1", "b1_dilated-cnn", "A", "x" * 48, "branch_01-alpha"):
        assert validate_branch_id(good) == good

    for bad in (
        "",
        ".",
        "..",
        "../escape",
        "a/b",
        "a\\b",
        "has space",
        "-leading-dash",
        "_leading_under",
        "dot.name",
        "x" * 49,
        "coordinator",
        "COORDINATOR",
        "all",
        "ALL",
        "shared",
        "Shared",
        "default",
        "DEFAULT",
    ):
        with pytest.raises(ValueError):
            validate_branch_id(bad)

    weave_home = tmp_path / "weave_home"
    paths = LabPaths.for_lab("port-lab", weave_home=weave_home)
    paths.ensure_dirs()

    assert paths.branches_dir == paths.lab_home / "branches"
    assert paths.shared_memory_dir == paths.lab_home / "shared_memory"
    assert paths.coordinator_state_dir == paths.lab_home / "agent_state" / "coordinator"
    assert paths.branches_dir.is_dir()
    assert paths.shared_memory_dir.is_dir()

    # Portfolio Zone 1 paths must never reside inside worktree_dir.
    for protected in (
        paths.branches_dir,
        paths.shared_memory_dir,
        paths.coordinator_state_dir,
    ):
        assert not protected.is_relative_to(paths.worktree_dir)

    with pytest.raises(PathContainmentError):
        LabPaths(paths.lab_home, worktree_dir=paths.shared_memory_dir / "nested")

    assert paths.branch_dir("b1_cnn") == paths.branches_dir / "b1_cnn"
    assert paths.branch_worktree_dir("b1_cnn") == paths.branches_dir / "b1_cnn" / "worktree"
    assert (
        paths.branch_agent_state_dir("b1_cnn")
        == paths.lab_home / "agent_state" / "branches" / "b1_cnn"
    )
    assert paths.shared_findings_path() == paths.shared_memory_dir / "findings.md"

    with pytest.raises(ValueError):
        paths.branch_dir("../escape")
    with pytest.raises(ValueError):
        paths.branch_worktree_dir("coordinator")

    # Symlink escape inside branches_dir or shared_memory_dir must fail closed.
    outside = tmp_path / "outside"
    outside.mkdir()
    (paths.branches_dir / "evil_branch").symlink_to(outside)
    with pytest.raises(PathContainmentError):
        paths.branch_dir("evil_branch")
    with pytest.raises(PathContainmentError):
        paths.branch_worktree_dir("evil_branch")

    (paths.shared_memory_dir / "findings.md").symlink_to(outside / "secret.md")
    with pytest.raises(PathContainmentError):
        paths.shared_findings_path()


# ---------------------------------------------------------------------------
# 3. Idempotent SQLite migrations on legacy pre-portfolio DBs
# ---------------------------------------------------------------------------


def test_lab_db_migrates_legacy_schema_idempotently(tmp_path: Path) -> None:
    db_path = tmp_path / "legacy_lab.db"
    now_iso = datetime.now(UTC).isoformat()
    legacy_receipt = {
        "eval_id": 1,
        "lab_id": "legacy-lab",
        "phase": "research",
        "primary_metric": "val_pearson",
        "higher_is_better": True,
        "primary_score": 0.62,
        "feedback_mode": "full",
        "redacted": False,
        "infer_s": 1.0,
        "ckpt_mb": 4.0,
        "compute_cost": 1.5,
        "backend": "local",
        "isolation_tier": "tier_a_strict",
        "eval_isolation_mode": "strict-blind",
        "created_at": now_iso,
    }
    legacy_decision = {
        "decision_id": 1,
        "lab_id": "legacy-lab",
        "action": "keep",
        "rationale": "legacy keep",
        "eval_id": 1,
        "promoted": True,
        "best_eval_id": 1,
        "git_commit": "deadbeef",
        "rollback_commit": None,
        "isolation_tier": "tier_a_strict",
        "created_at": now_iso,
    }

    # Build a legacy DB with pre-portfolio table schemas (missing lease_id, branch_id, round_id).
    conn = sqlite3.connect(db_path)
    try:
        conn.executescript(
            """
            CREATE TABLE campaign_meta (
                key TEXT PRIMARY KEY,
                value_json TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE TABLE evals (
                eval_id INTEGER PRIMARY KEY,
                lab_id TEXT NOT NULL,
                phase TEXT NOT NULL,
                primary_metric TEXT NOT NULL,
                higher_is_better INTEGER NOT NULL,
                primary_score REAL,
                feedback_mode TEXT NOT NULL,
                redacted INTEGER NOT NULL,
                sbs_score REAL,
                infer_s REAL NOT NULL,
                ckpt_mb REAL NOT NULL,
                compute_cost REAL NOT NULL,
                backend TEXT NOT NULL,
                gpu_shape TEXT,
                isolation_tier TEXT NOT NULL,
                eval_isolation_mode TEXT NOT NULL,
                git_commit TEXT,
                code_tree_sha256 TEXT,
                checkpoint_sha256 TEXT,
                created_at TEXT NOT NULL,
                receipt_json TEXT NOT NULL,
                sanitized_receipt_json TEXT
            );
            CREATE TABLE decisions (
                decision_id INTEGER PRIMARY KEY AUTOINCREMENT,
                lab_id TEXT NOT NULL,
                action TEXT NOT NULL,
                rationale TEXT NOT NULL,
                eval_id INTEGER REFERENCES evals(eval_id),
                promoted INTEGER NOT NULL,
                best_eval_id INTEGER REFERENCES evals(eval_id),
                git_commit TEXT,
                rollback_commit TEXT,
                isolation_tier TEXT NOT NULL,
                created_at TEXT NOT NULL,
                record_json TEXT NOT NULL
            );
            CREATE TABLE turns (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                event_type TEXT NOT NULL,
                lab_id TEXT NOT NULL,
                episode_id INTEGER,
                turn_index INTEGER,
                isolation_tier TEXT NOT NULL,
                message TEXT NOT NULL,
                data_json TEXT NOT NULL,
                timestamp TEXT NOT NULL
            );
            CREATE TABLE checkpoint_mirrors (
                mirror_id TEXT PRIMARY KEY,
                lab_id TEXT NOT NULL,
                job_id TEXT NOT NULL,
                lease_id TEXT,
                remote_path TEXT NOT NULL,
                local_path TEXT NOT NULL,
                snapshot_path TEXT NOT NULL,
                manifest_sha256 TEXT NOT NULL,
                total_bytes INTEGER NOT NULL,
                file_count INTEGER NOT NULL,
                verified INTEGER NOT NULL,
                synced_at TEXT NOT NULL
            );
            """
        )
        conn.execute(
            """
            INSERT INTO evals (
                eval_id, lab_id, phase, primary_metric, higher_is_better, primary_score,
                feedback_mode, redacted, sbs_score, infer_s, ckpt_mb, compute_cost,
                backend, gpu_shape, isolation_tier, eval_isolation_mode, git_commit,
                code_tree_sha256, checkpoint_sha256, created_at, receipt_json,
                sanitized_receipt_json
            ) VALUES (1, 'legacy-lab', 'research', 'val_pearson', 1, 0.62,
                      'full', 0, NULL, 1.0, 4.0, 1.5, 'local', NULL,
                      'tier_a_strict', 'strict-blind', 'deadbeef', NULL, NULL, ?, ?, NULL)
            """,
            (now_iso, json.dumps(legacy_receipt)),
        )
        conn.execute(
            """
            INSERT INTO decisions (
                decision_id, lab_id, action, rationale, eval_id, promoted, best_eval_id,
                git_commit, rollback_commit, isolation_tier, created_at, record_json
            ) VALUES (1, 'legacy-lab', 'keep', 'legacy keep', 1, 1, 1,
                      'deadbeef', NULL, 'tier_a_strict', ?, ?)
            """,
            (now_iso, json.dumps(legacy_decision)),
        )
        conn.execute(
            """
            INSERT INTO turns (
                event_type, lab_id, episode_id, turn_index, isolation_tier,
                message, data_json, timestamp
            ) VALUES ('turn_end', 'legacy-lab', 1, 0, 'tier_a_strict', 'done', '{}', ?)
            """,
            (now_iso,),
        )
        conn.execute(
            """
            INSERT INTO checkpoint_mirrors (
                mirror_id, lab_id, job_id, lease_id, remote_path, local_path,
                snapshot_path, manifest_sha256, total_bytes, file_count, verified, synced_at
            ) VALUES ('m1', 'legacy-lab', 'j1', NULL, '/r', '/l', '/s', 'abc', 10, 1, 1, ?)
            """,
            (now_iso,),
        )
        conn.commit()
    finally:
        conn.close()

    # Open twice to confirm idempotent migration.
    for _ in range(2):
        db = LabDB(db_path)
        try:
            with db._read_conn() as rconn:
                eval_cols = {
                    str(r["name"]) for r in rconn.execute("PRAGMA table_info(evals)").fetchall()
                }
                dec_cols = {
                    str(r["name"]) for r in rconn.execute("PRAGMA table_info(decisions)").fetchall()
                }
                turn_cols = {
                    str(r["name"]) for r in rconn.execute("PRAGMA table_info(turns)").fetchall()
                }
                mirror_cols = {
                    str(r["name"])
                    for r in rconn.execute("PRAGMA table_info(checkpoint_mirrors)").fetchall()
                }
                tables = {
                    str(r["name"])
                    for r in rconn.execute(
                        "SELECT name FROM sqlite_master WHERE type='table'"
                    ).fetchall()
                }
                indexes = {
                    str(r["name"])
                    for r in rconn.execute(
                        "SELECT name FROM sqlite_master WHERE type='index'"
                    ).fetchall()
                }

            assert {"lease_id", "branch_id", "round_id"}.issubset(eval_cols)
            assert {"branch_id", "round_id"}.issubset(dec_cols)
            assert {"branch_id", "round_id"}.issubset(turn_cols)
            assert "branch_id" in mirror_cols
            assert {"branches", "portfolio_rounds"}.issubset(tables)
            assert {
                "idx_evals_branch",
                "idx_decisions_branch",
                "idx_branches_state",
                "idx_portfolio_rounds_round",
            }.issubset(indexes)

            ev = db.get_eval(1)
            assert ev is not None
            assert ev.branch_id is None
            assert ev.round_id is None
            assert db.get_best_eval_id() == 1

            decs = db.list_decisions()
            assert len(decs) == 1
            assert decs[0].branch_id is None
            assert decs[0].round_id is None

            turns = db.list_turns()
            assert len(turns) == 1
            assert turns[0].branch_id is None
            assert turns[0].round_id is None

            mirrors = db.list_checkpoint_mirrors()
            assert len(mirrors) == 1
            assert mirrors[0].branch_id is None
        finally:
            db.close()


def test_global_lease_db_migrates_legacy_schema_idempotently(tmp_path: Path) -> None:
    gdb_path = tmp_path / "legacy_global_leases.db"
    now_iso = datetime.now(UTC).isoformat()
    legacy_lease_json = json.dumps(
        {
            "lease_id": "lease-legacy",
            "lab_id": "legacy-lab",
            "idempotency_key": "idem-legacy",
            "backend": "colab",
            "gpu_shape": "T4",
            "state": "IDLE",
            "worker_ref": "colab:w1",
            "hard_ttl_s": 43200,
            "idle_reap_s": 900,
            "max_budget": 10.0,
            "estimated_cost": 2.0,
            "burn_rate_per_hr": 1.0,
            "dataset_sha256": None,
            "created_at": now_iso,
            "last_activity_at": now_iso,
            "terminated_at": None,
            "metadata": {},
        }
    )

    conn = sqlite3.connect(gdb_path)
    try:
        conn.executescript(
            """
            CREATE TABLE leases (
                lease_id TEXT PRIMARY KEY,
                lab_id TEXT NOT NULL,
                idempotency_key TEXT NOT NULL UNIQUE,
                backend TEXT NOT NULL,
                gpu_shape TEXT,
                state TEXT NOT NULL,
                worker_ref TEXT,
                hard_ttl_s INTEGER NOT NULL,
                idle_reap_s INTEGER NOT NULL,
                max_budget REAL NOT NULL,
                estimated_cost REAL NOT NULL,
                burn_rate_per_hr REAL NOT NULL,
                dataset_sha256 TEXT,
                created_at TEXT NOT NULL,
                last_activity_at TEXT NOT NULL,
                terminated_at TEXT,
                metadata_json TEXT NOT NULL,
                record_json TEXT NOT NULL
            );
            """
        )
        conn.execute(
            """
            INSERT INTO leases (
                lease_id, lab_id, idempotency_key, backend, gpu_shape, state, worker_ref,
                hard_ttl_s, idle_reap_s, max_budget, estimated_cost, burn_rate_per_hr,
                dataset_sha256, created_at, last_activity_at, terminated_at,
                metadata_json, record_json
            ) VALUES (
                'lease-legacy', 'legacy-lab', 'idem-legacy', 'colab', 'T4', 'IDLE', 'colab:w1',
                43200, 900, 10.0, 2.0, 1.0, NULL, ?, ?, NULL, '{}', ?
            )
            """,
            (now_iso, now_iso, legacy_lease_json),
        )
        conn.commit()
    finally:
        conn.close()

    for _ in range(2):
        gdb = GlobalLeaseDB(gdb_path)
        try:
            with gdb._read_conn() as rconn:
                cols = {
                    str(r["name"]) for r in rconn.execute("PRAGMA table_info(leases)").fetchall()
                }
                indexes = {
                    str(r["name"])
                    for r in rconn.execute(
                        "SELECT name FROM sqlite_master WHERE type='index'"
                    ).fetchall()
                }
            assert "branch_id" in cols
            assert "idx_leases_lab_branch_state" in indexes

            all_leases = gdb.list_leases(lab_id="legacy-lab")
            assert len(all_leases) == 1
            assert all_leases[0].branch_id is None
            assert len(gdb.list_leases(lab_id="legacy-lab", branch_id=None)) == 1
            assert gdb.list_leases(lab_id="legacy-lab", branch_id="b1") == []
        finally:
            gdb.close()


# ---------------------------------------------------------------------------
# 4. LabDB portfolio CRUD, filtered queries, and branch vs global best eval
# ---------------------------------------------------------------------------


def test_lab_db_branches_rounds_and_branch_filtered_queries(tmp_path: Path) -> None:
    db = LabDB(tmp_path / "lab.db")
    try:
        assert db.max_round_id() == 0
        assert db.list_branches() == []
        assert db.get_branch("missing") is None

        b1 = _make_branch("b1_cnn", color_slot=0, state=BranchState.ACTIVE)
        b2 = _make_branch(
            "b2_unet",
            architecture_family="residual_unet",
            color_slot=1,
            state=BranchState.ACTIVE,
        )
        db.upsert_branch(b1)
        db.upsert_branch(b2)

        assert db.get_branch("b1_cnn") == b1
        assert [b.branch_id for b in db.list_branches()] == ["b1_cnn", "b2_unet"]
        assert [b.branch_id for b in db.list_branches(states=[BranchState.ACTIVE])] == [
            "b1_cnn",
            "b2_unet",
        ]
        assert db.list_branches(states=[BranchState.PRUNED]) == []
        assert db.list_branches(states=[]) == []

        # Insert evals across branches & rounds.
        db.insert_eval(
            _make_receipt(
                1,
                branch_id="b1_cnn",
                round_id=1,
                primary_score=0.60,
                compute_cost=1.2,
                lease_id=None,
            )
        )
        db.insert_eval(
            _make_receipt(
                2,
                branch_id="b2_unet",
                round_id=1,
                primary_score=0.78,
                compute_cost=5.0,
                lease_id="lease-b2",  # leased cost should not count in branch_eval_cost
            )
        )
        db.insert_eval(
            _make_receipt(
                3,
                branch_id="b1_cnn",
                round_id=2,
                primary_score=0.72,
                compute_cost=0.8,
                lease_id=None,
            )
        )
        db.insert_eval(
            _make_receipt(
                4,
                phase="baseline",
                branch_id="b1_cnn",
                round_id=1,
                primary_score=0.50,
                compute_cost=0.5,
                lease_id=None,
            )
        )

        # Filtered list_evals & count_evals.
        assert [e.eval_id for e in db.list_evals(branch_id="b1_cnn")] == [1, 3, 4]
        assert [e.eval_id for e in db.list_evals(phase="research", branch_id="b1_cnn")] == [1, 3]
        assert [e.eval_id for e in db.list_evals(branch_id="b2_unet")] == [2]
        assert [e.eval_id for e in db.list_sanitized_evals(branch_id="b1_cnn")] == [1, 3, 4]

        assert db.count_evals(branch_id="b1_cnn") == 3
        assert db.count_evals(phases=("research",), branch_id="b1_cnn") == 2
        assert db.count_evals(phases=("research",), branch_id="b1_cnn", round_id=1) == 1
        assert db.count_evals(phases=("research",), branch_id="b1_cnn", round_id=2) == 1
        assert db.count_evals(branch_id="b2_unet", round_id=1) == 1

        # branch_eval_cost sums unleased eval costs only.
        assert db.branch_eval_cost("b1_cnn") == pytest.approx(2.5)
        assert db.branch_eval_cost("b1_cnn", round_id=1) == pytest.approx(1.7)
        assert db.branch_eval_cost("b1_cnn", round_id=2) == pytest.approx(0.8)
        assert db.branch_eval_cost("b2_unet") == pytest.approx(0.0)

        # Branch decisions & get_best_eval_id (global vs per-branch).
        # Before any decision or branch.best_eval_id, both global & branch best are None.
        assert db.get_best_eval_id() is None
        assert db.get_best_eval_id(branch_id="b1_cnn") is None
        assert db.get_best_eval_id(branch_id="b2_unet") is None

        db.insert_decision(
            DecisionRecord(
                lab_id="test-lab",
                action=DecisionAction.KEEP,
                rationale="b1 initial",
                eval_id=1,
                promoted=True,
                best_eval_id=1,
                branch_id="b1_cnn",
                round_id=1,
            )
        )
        db.insert_decision(
            DecisionRecord(
                lab_id="test-lab",
                action=DecisionAction.KEEP,
                rationale="b2 global best",
                eval_id=2,
                promoted=True,
                best_eval_id=2,
                branch_id="b2_unet",
                round_id=1,
            )
        )
        # b1 promotes eval 3 locally while global best remains eval 2.
        db.insert_decision(
            DecisionRecord(
                lab_id="test-lab",
                action=DecisionAction.KEEP,
                rationale="b1 improved locally",
                eval_id=3,
                promoted=True,
                best_eval_id=2,
                branch_id="b1_cnn",
                round_id=2,
            )
        )

        assert [d.eval_id for d in db.list_decisions(branch_id="b1_cnn")] == [1, 3]
        assert [d.eval_id for d in db.list_decisions(branch_id="b2_unet")] == [2]
        assert db.get_best_eval_id() == 2
        assert db.get_best_eval_id(branch_id="b1_cnn") == 3
        assert db.get_best_eval_id(branch_id="b2_unet") == 2
        b1_best = db.get_best_eval(branch_id="b1_cnn")
        assert b1_best is not None and b1_best.eval_id == 3

        # Updating branches.best_eval_id + clearing nullable round caps via _UNSET sentinel.
        updated_b1 = db.update_branch_state(
            "b1_cnn",
            BranchState.ROUND_COMPLETE,
            head_commit="1111aaa",
            best_eval_id=3,
            round_budget_cap=None,
            round_eval_cap=None,
        )
        assert updated_b1.state == BranchState.ROUND_COMPLETE
        assert updated_b1.head_commit == "1111aaa"
        assert updated_b1.best_eval_id == 3
        assert updated_b1.round_budget_cap is None
        assert updated_b1.round_eval_cap is None

        # Omitting optional kwargs preserves existing values!
        updated_b1_again = db.update_branch_state("b1_cnn", BranchState.ACTIVE)
        assert updated_b1_again.head_commit == "1111aaa"
        assert updated_b1_again.best_eval_id == 3

        # Pruning b2 records pruned_round and prune_rationale.
        pruned_b2 = db.update_branch_state(
            "b2_unet",
            BranchState.PRUNED,
            pruned_round=2,
            prune_rationale="slower convergence",
        )
        assert pruned_b2.state == BranchState.PRUNED
        assert pruned_b2.pruned_round == 2
        assert pruned_b2.prune_rationale == "slower convergence"
        assert [b.branch_id for b in db.list_branches(states=[BranchState.PRUNED])] == ["b2_unet"]

        with pytest.raises(KeyError):
            db.update_branch_state("nonexistent", BranchState.FAILED)
        with pytest.raises(ValidationError):
            db.update_branch_state("b1_cnn", BranchState.ACTIVE, round_budget_cap=-5.0)
        with pytest.raises(ValidationError):
            db.update_branch_state("b1_cnn", BranchState.ACTIVE, round_eval_cap=-1)

        # increment_branch_usage accumulates monotonically.
        inc = db.increment_branch_usage("b1_cnn", cost_delta=4.5, eval_delta=1)
        assert inc.cumulative_cost == pytest.approx(4.5)
        assert inc.evals_used == 1
        inc2 = db.increment_branch_usage("b1_cnn", cost_delta=2.25, eval_delta=2)
        assert inc2.cumulative_cost == pytest.approx(6.75)
        assert inc2.evals_used == 3

        with pytest.raises(ValueError):
            db.increment_branch_usage("b1_cnn", cost_delta=-1.0)
        with pytest.raises(ValueError):
            db.increment_branch_usage("b1_cnn", eval_delta=-1)
        with pytest.raises(KeyError):
            db.increment_branch_usage("missing", cost_delta=1.0)

        # Portfolio rounds CRUD.
        started = datetime.now(UTC)
        r1_b1 = RoundAllocation(
            round_id=1,
            branch_id="b1_cnn",
            budget_cap=30.0,
            eval_cap=2,
            directives="explore kernel sizes",
            status="running",
            started_at=started,
        )
        r1_b2 = RoundAllocation(
            round_id=1,
            branch_id="b2_unet",
            budget_cap=30.0,
            eval_cap=2,
            status="completed",
            cost_spent=12.0,
            evals_used=1,
            started_at=started,
            finished_at=started,
        )
        r2_b1 = RoundAllocation(
            round_id=2,
            branch_id="b1_cnn",
            budget_cap=40.0,
            eval_cap=3,
            status="pending",
        )
        db.upsert_round_allocation(r1_b1)
        db.upsert_round_allocation(r1_b2)
        db.upsert_round_allocation(r2_b1)

        assert db.max_round_id() == 2
        fetched_alloc = db.get_round_allocation(1, "b1_cnn")
        assert fetched_alloc is not None
        assert fetched_alloc.directives == "explore kernel sizes"
        assert db.get_round_allocation(99, "b1_cnn") is None

        assert len(db.list_round_allocations()) == 3
        assert len(db.list_round_allocations(round_id=1)) == 2
        assert len(db.list_round_allocations(branch_id="b1_cnn")) == 2
        assert len(db.list_round_allocations(round_id=2, branch_id="b1_cnn")) == 1

        updated_alloc = db.increment_round_usage(1, "b1_cnn", cost_delta=7.5, eval_delta=1)
        assert updated_alloc.cost_spent == pytest.approx(7.5)
        assert updated_alloc.evals_used == 1

        with pytest.raises(ValueError):
            db.increment_round_usage(1, "b1_cnn", cost_delta=-0.5)
        with pytest.raises(KeyError):
            db.increment_round_usage(5, "b1_cnn", cost_delta=1.0)
        with pytest.raises(sqlite3.IntegrityError):
            db.upsert_round_allocation(
                RoundAllocation(round_id=1, branch_id="unknown_branch", budget_cap=10.0, eval_cap=1)
            )

        # Turns & checkpoint mirrors preserve branch_id / round_id.
        db.insert_turn(
            TurnEvent(
                event_type="assistant_turn",
                lab_id="test-lab",
                episode_id=1,
                turn_index=0,
                branch_id="b1_cnn",
                round_id=1,
                message="hello",
            )
        )
        db.insert_turn(
            TurnEvent(
                event_type="assistant_turn",
                lab_id="test-lab",
                episode_id=1,
                turn_index=1,
                branch_id="b2_unet",
                round_id=1,
                message="world",
            )
        )
        b1_turns = db.list_turns(branch_id="b1_cnn", round_id=1)
        assert len(b1_turns) == 1
        assert b1_turns[0].branch_id == "b1_cnn"
        assert b1_turns[0].round_id == 1

        mirror = CheckpointMirrorRecord(
            mirror_id="m-b1",
            lab_id="test-lab",
            job_id="job-b1",
            lease_id="lease-b1",
            remote_path="/content/b1",
            local_path="/tmp/b1",
            snapshot_path="/tmp/snap/b1",
            manifest_sha256="d" * 64,
            branch_id="b1_cnn",
        )
        db.insert_checkpoint_mirror(mirror)
        assert db.get_latest_checkpoint_mirror("job-b1") == mirror
        assert db.list_checkpoint_mirrors(branch_id="b1_cnn") == [mirror]
        assert db.list_checkpoint_mirrors(branch_id="b2_unet") == []
    finally:
        db.close()


# ---------------------------------------------------------------------------
# 5. GlobalLeaseDB branch filtering & per-branch committed budget
# ---------------------------------------------------------------------------


def test_global_lease_db_branch_filtering_and_committed_budget(tmp_path: Path) -> None:
    gdb = GlobalLeaseDB(tmp_path / "global_leases.db")
    try:
        l_single = LeaseRecord(
            lease_id="lease-single",
            lab_id="lab-1",
            idempotency_key="idem-single",
            backend="colab",
            gpu_shape="T4",
            state=LeaseState.ACTIVE,
            max_budget=10.0,
            estimated_cost=2.0,
            branch_id=None,
        )
        l_b1_live = LeaseRecord(
            lease_id="lease-b1-live",
            lab_id="lab-1",
            idempotency_key="idem-b1-live",
            backend="colab",
            gpu_shape="A100+HM",
            state=LeaseState.ACTIVE,
            max_budget=20.0,
            estimated_cost=6.0,
            branch_id="b1_cnn",
        )
        l_b1_done = LeaseRecord(
            lease_id="lease-b1-done",
            lab_id="lab-1",
            idempotency_key="idem-b1-done",
            backend="colab",
            gpu_shape="L4",
            state=LeaseState.TERMINATED,
            max_budget=15.0,
            estimated_cost=4.5,
            branch_id="b1_cnn",
        )
        l_b2_live = LeaseRecord(
            lease_id="lease-b2-live",
            lab_id="lab-1",
            idempotency_key="idem-b2-live",
            backend="colab",
            gpu_shape="L4",
            state=LeaseState.IDLE,
            max_budget=12.0,
            estimated_cost=18.0,  # estimated > max_budget: max() should pick 18.0
            branch_id="b2_unet",
        )
        l_other_lab = LeaseRecord(
            lease_id="lease-other-lab",
            lab_id="lab-2",
            idempotency_key="idem-other-lab",
            backend="colab",
            gpu_shape="T4",
            state=LeaseState.ACTIVE,
            max_budget=50.0,
            estimated_cost=1.0,
            branch_id="b1_cnn",
        )

        for lease in (l_single, l_b1_live, l_b1_done, l_b2_live, l_other_lab):
            gdb.insert_lease(lease)

        # Idempotency conflict if branch_id differs for the same idempotency_key.
        with pytest.raises(LeaseConflictError):
            gdb.insert_lease(
                l_b1_live.model_copy(update={"lease_id": "lease-conflict", "branch_id": "b2_unet"})
            )

        # Three-way branch_id filtering: _UNSET (default) vs None vs explicit branch_id.
        all_lab1 = gdb.list_leases(lab_id="lab-1")
        assert {lease.lease_id for lease in all_lab1} == {
            "lease-single",
            "lease-b1-live",
            "lease-b1-done",
            "lease-b2-live",
        }
        null_only = gdb.list_leases(lab_id="lab-1", branch_id=None)
        assert [lease.lease_id for lease in null_only] == ["lease-single"]

        b1_all = gdb.list_leases(lab_id="lab-1", branch_id="b1_cnn")
        assert {lease.lease_id for lease in b1_all} == {"lease-b1-live", "lease-b1-done"}
        assert all(lease.branch_id == "b1_cnn" for lease in b1_all)

        b1_live = gdb.list_live_leases(lab_id="lab-1", branch_id="b1_cnn")
        assert [lease.lease_id for lease in b1_live] == ["lease-b1-live"]
        single_live = gdb.list_live_leases(lab_id="lab-1", branch_id=None)
        assert [lease.lease_id for lease in single_live] == ["lease-single"]

        # branch_committed_budget: live uses max(max_budget, estimated_cost), terminal uses actual.
        # b1 in lab-1: 20.0 (live) + 4.5 (terminated) = 24.5 (ignores lab-2's b1_cnn).
        assert gdb.branch_committed_budget("lab-1", "b1_cnn") == pytest.approx(24.5)
        # b2 in lab-1: max(12.0, 18.0) = 18.0.
        assert gdb.branch_committed_budget("lab-1", "b2_unet") == pytest.approx(18.0)
        assert gdb.branch_committed_budget("lab-1", "no-such-branch") == pytest.approx(0.0)
    finally:
        gdb.close()


# ---------------------------------------------------------------------------
# 6. LedgerStore portfolio events, branch preservation, and redaction
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "mode",
    [FeedbackMode.FULL, FeedbackMode.LADDER, FeedbackMode.THRESHOLDOUT],
)
def test_ledger_portfolio_events_and_redaction_preserve_branch_and_chain(
    tmp_path: Path,
    mode: FeedbackMode,
) -> None:
    paths = LabPaths.for_lab(f"port-{mode.value}", weave_home=tmp_path / ".weave")
    paths.ensure_dirs()
    db = LabDB(paths.db_path)
    try:
        ledger = LedgerStore(paths, db, mode)
        raw = _make_receipt(
            1,
            lab_id=f"port-{mode.value}",
            primary_score=0.8321,
            feedback_mode=mode,
            branch_id="b1_cnn",
            round_id=1,
        )

        # Redaction hides scores while preserving branch_id and round_id.
        redacted = redact_eval_receipt(raw, mode)
        assert redacted.redacted is True
        assert redacted.primary_score is None
        assert redacted.oof_val_gap is None
        assert redacted.secondary_metrics == {}
        assert redacted.bootstrap_ci is None
        assert redacted.sbs_score is None
        assert redacted.branch_id == "b1_cnn"
        assert redacted.round_id == 1

        ev_created = ledger.record_portfolio_event(
            "portfolio_branch_created",
            {"branch_id": "b1_cnn", "round_id": 1, "architecture_family": "dilated_conv"},
        )
        assert ev_created.kind == "event"
        assert ev_created.payload["event"] == "portfolio_branch_created"
        assert ev_created.payload["branch_id"] == "b1_cnn"
        assert ev_created.payload["round_id"] == 1

        eval_entry = ledger.append_eval(raw)
        assert eval_entry.payload["branch_id"] == "b1_cnn"
        assert eval_entry.payload["round_id"] == 1

        dec_entry = ledger.append_decision(
            DecisionRecord(
                lab_id=f"port-{mode.value}",
                action=DecisionAction.KEEP,
                rationale="branch keep",
                eval_id=1,
                promoted=True,
                best_eval_id=1,
                branch_id="b1_cnn",
                round_id=1,
            )
        )
        assert dec_entry.payload["branch_id"] == "b1_cnn"
        assert dec_entry.payload["round_id"] == 1

        ev_pruned = ledger.record_portfolio_event(
            "portfolio_branch_pruned",
            {"branch_id": "b1_cnn", "round_id": 2, "rationale": "dominated"},
        )
        assert ev_pruned.payload["event"] == "portfolio_branch_pruned"

        # Hash chain verifies cleanly on Zone 1 ledger.
        ok, count, err = ledger.verify_chain()
        assert ok is True
        assert count == 4
        assert err is None

        # Sanitized mirror verifies cleanly under restricted feedback modes and preserves branch_id.
        if mode in (FeedbackMode.LADDER, FeedbackMode.THRESHOLDOUT):
            san_ok, san_count, san_err = ledger.verify_chain(paths.sanitized_ledger_path)
            assert san_ok is True
            assert san_count == 4
            assert san_err is None
            san_entries = ledger.read_entries(paths.sanitized_ledger_path)
            assert san_entries[0].payload["event"] == "portfolio_branch_created"
            assert san_entries[1].payload["branch_id"] == "b1_cnn"
            assert san_entries[1].payload["round_id"] == 1
            assert san_entries[1].payload["primary_score"] is None
            assert "0.8321" not in paths.sanitized_ledger_path.read_text(encoding="utf-8")

        # Validation: empty event name or conflicting lab_id fails closed.
        with pytest.raises(ValueError):
            ledger.record_portfolio_event("   ", {"branch_id": "b1_cnn"})
        with pytest.raises(ValueError):
            ledger.record_portfolio_event(
                "portfolio_round_started",
                {"lab_id": "other-lab", "round_id": 2},
                lab_id=f"port-{mode.value}",
            )
    finally:
        db.close()


def test_ledger_sanitized_receipt_branch_validation_and_policy_lab_id_resolution(
    tmp_path: Path,
) -> None:
    # Directory name differs from policy.lab_id; record_portfolio_event must resolve from policy.
    paths = LabPaths(tmp_path / "custom_dir_name", weave_home=tmp_path / ".weave")
    paths.ensure_dirs()
    policy = CampaignPolicy(
        lab_id="canonical-lab-id",
        feedback_mode=FeedbackMode.LADDER,
        exploration_mode=ExplorationMode.PORTFOLIO,
        portfolio_branches=2,
        max_parallel_branches=2,
    )
    paths.policy_path.write_text(policy.canonical_json() + "\n", encoding="utf-8")
    paths.policy_sha256_path.write_text(policy.canonical_sha256() + "\n", encoding="utf-8")

    db = LabDB(paths.db_path)
    try:
        ledger = LedgerStore(paths, db, FeedbackMode.LADDER)
        ev = ledger.record_portfolio_event("portfolio_round_started", {"round_id": 1})
        assert ev.lab_id == "canonical-lab-id"

        raw = _make_receipt(
            1,
            lab_id="canonical-lab-id",
            primary_score=0.91,
            feedback_mode=FeedbackMode.LADDER,
            branch_id="b1_cnn",
            round_id=1,
        )
        # Explicit sanitized_receipt missing branch_id/round_id inherits them from raw receipt.
        san_without_branch = redact_eval_receipt(raw, FeedbackMode.LADDER).model_copy(
            update={"branch_id": None, "round_id": None}
        )
        ledger.append_eval(raw, sanitized_receipt=san_without_branch)
        stored_san = db.get_sanitized_eval(1)
        assert stored_san is not None
        assert stored_san.branch_id == "b1_cnn"
        assert stored_san.round_id == 1

        # Mismatched branch_id on sanitized_receipt fails closed before mutating DB or ledger.
        raw2 = _make_receipt(
            2,
            lab_id="canonical-lab-id",
            primary_score=0.92,
            feedback_mode=FeedbackMode.LADDER,
            branch_id="b1_cnn",
            round_id=1,
        )
        bad_san = redact_eval_receipt(raw2, FeedbackMode.LADDER).model_copy(
            update={"branch_id": "b2_unet"}
        )
        with pytest.raises(ValueError, match="branch_id"):
            ledger.append_eval(raw2, sanitized_receipt=bad_san)
        assert db.get_eval(2) is None
    finally:
        db.close()

    verified_policy, integrity = verify_lab_integrity(paths)
    assert verified_policy is not None
    assert integrity["policy_ok"] is True
    assert integrity["ledger_ok"] is True
    assert integrity["sanitized_ledger_ok"] is True
