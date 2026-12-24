"""Unit tests for Milestone 2: schemas, DB migrations/CRUD, ledger mirror, and steering prompts."""

from __future__ import annotations

import os
import sqlite3
import stat
from datetime import UTC, datetime
from pathlib import Path

import pytest
from pydantic import ValidationError

import weave.types as weave_types
from weave.agents.base import AgentContext, MeterSnapshot
from weave.agents.freehand_api import FreehandApiAdapter
from weave.agents.prompt import (
    build_coordinator_prompt,
    build_runtime_prompt,
    format_meter_line,
)
from weave.lab.db import LabDB
from weave.lab.ledger import LedgerStore, redact_eval_receipt
from weave.paths import LabPaths, SymlinkViolationError
from weave.types import (
    EvalReceipt,
    FeedbackMode,
    IsolationTier,
    SteeringNoteRecord,
)


def _make_receipt(
    eval_id: int,
    *,
    lab_id: str = "m2-lab",
    feedback_mode: FeedbackMode = FeedbackMode.FULL,
    redacted: bool = False,
    primary_score: float | None = 0.82,
    max_error_corr_to_prior: float | None = 0.45,
    most_complementary_eval_id: int | None = 1,
    most_complementary_error_corr: float | None = -0.12,
    secondary_metrics: dict[str, object] | None = None,
) -> EvalReceipt:
    return EvalReceipt(
        eval_id=eval_id,
        lab_id=lab_id,
        phase="research",
        primary_metric="fragment_all.pearson_r",
        higher_is_better=True,
        primary_score=primary_score,
        feedback_mode=feedback_mode,
        redacted=redacted,
        oof_score=0.80,
        oof_val_gap=0.02,
        oof_val_gap_band="small",
        secondary_metrics=(
            dict(secondary_metrics)
            if secondary_metrics is not None
            else {"diversity": {"signature_kind": "exact"}}
        ),
        bootstrap_ci={"low": 0.78, "high": 0.85},
        sbs_score=0.6,
        max_error_corr_to_prior=max_error_corr_to_prior,
        most_complementary_eval_id=most_complementary_eval_id,
        most_complementary_error_corr=most_complementary_error_corr,
        isolation_tier=IsolationTier.TIER_A_STRICT,
    )


# ---------------------------------------------------------------------------
# 1. Schemas: EvalReceipt diversity fields & SteeringNoteRecord
# ---------------------------------------------------------------------------


def test_eval_receipt_diversity_fields_and_backwards_compatibility() -> None:
    legacy = EvalReceipt(
        eval_id=1,
        lab_id="legacy-lab",
        primary_metric="val_pearson",
        primary_score=0.71,
    )
    assert legacy.max_error_corr_to_prior is None
    assert legacy.most_complementary_eval_id is None
    assert legacy.most_complementary_error_corr is None

    with_div = _make_receipt(
        2,
        max_error_corr_to_prior=0.63,
        most_complementary_eval_id=1,
        most_complementary_error_corr=-0.18,
    )
    round_tripped = EvalReceipt.model_validate_json(with_div.model_dump_json())
    assert round_tripped.max_error_corr_to_prior == pytest.approx(0.63)
    assert round_tripped.most_complementary_eval_id == 1
    assert round_tripped.most_complementary_error_corr == pytest.approx(-0.18)

    with pytest.raises(ValidationError):
        EvalReceipt.model_validate({**legacy.model_dump(), "unknown_field": 123})
    with pytest.raises(ValidationError):
        EvalReceipt.model_validate({**legacy.model_dump(), "most_complementary_eval_id": 0})
    with pytest.raises(ValidationError):
        EvalReceipt.model_validate({**legacy.model_dump(), "max_error_corr_to_prior": float("nan")})
    with pytest.raises(ValidationError):
        EvalReceipt.model_validate(
            {**legacy.model_dump(), "most_complementary_error_corr": float("inf")}
        )


def test_steering_note_record_schema_and_export() -> None:
    assert "SteeringNoteRecord" in weave_types.__all__

    note = SteeringNoteRecord(
        lab_id="lab-steer",
        message="Focus round 2 on dilated conv kernels.",
        target_branch="b1_cnn",
    )
    assert note.note_id is None
    assert note.ledger_seq is None
    assert note.author == "operator"
    assert note.target_branch == "b1_cnn"
    assert note.injected_round is None
    assert note.injected_at is None
    assert note.created_at.tzinfo is not None

    with pytest.raises(ValidationError):
        SteeringNoteRecord(lab_id="", message="hi")
    with pytest.raises(ValidationError):
        SteeringNoteRecord(lab_id="lab", message="")
    with pytest.raises(ValidationError):
        SteeringNoteRecord(lab_id="lab", message="hi", note_id=0)
    with pytest.raises(ValidationError):
        SteeringNoteRecord(lab_id="lab", message="hi", ledger_seq=0)
    with pytest.raises(ValidationError):
        SteeringNoteRecord(lab_id="lab", message="hi", injected_round=-1)
    with pytest.raises(ValidationError):
        SteeringNoteRecord.model_validate({**note.model_dump(), "extra_key": True})


# ---------------------------------------------------------------------------
# 2. LabDB: eval_diversity_pairs, steering_notes & legacy migration
# ---------------------------------------------------------------------------


def test_lab_db_diversity_pairs_canonical_ordering_and_upsert(tmp_path: Path) -> None:
    db = LabDB(tmp_path / "lab.db")
    try:
        assert db.list_eval_diversity_pairs() == []

        # Out-of-order pair (5, 2) canonicalizes to (2, 5).
        row = db.upsert_eval_diversity_pair(
            5,
            2,
            "fragment_all.pearson_r",
            error_corr=0.31,
            blend_score=0.84,
            best_single_score=0.81,
            blend_gain=0.03,
        )
        assert row["eval_a"] == 2
        assert row["eval_b"] == 5
        assert row["error_corr"] == pytest.approx(0.31)
        assert row["blend_gain"] == pytest.approx(0.03)

        # Upsert with blend fields omitted preserves existing blend values while updating corr.
        updated = db.upsert_eval_diversity_pair(
            2,
            5,
            "fragment_all.pearson_r",
            error_corr=0.29,
        )
        assert updated["error_corr"] == pytest.approx(0.29)
        assert updated["blend_score"] == pytest.approx(0.84)
        assert updated["best_single_score"] == pytest.approx(0.81)
        assert updated["blend_gain"] == pytest.approx(0.03)

        db.upsert_eval_diversity_pair(1, 3, "other_metric", error_corr=-0.2)
        all_pairs = db.list_eval_diversity_pairs()
        assert [(p["eval_a"], p["eval_b"], p["primary_metric"]) for p in all_pairs] == [
            (1, 3, "other_metric"),
            (2, 5, "fragment_all.pearson_r"),
        ]
        filtered = db.list_eval_diversity_pairs(primary_metric="fragment_all.pearson_r")
        assert len(filtered) == 1
        assert filtered[0]["eval_a"] == 2 and filtered[0]["eval_b"] == 5

        with pytest.raises(ValueError):
            db.upsert_eval_diversity_pair(3, 3, "fragment_all.pearson_r", error_corr=1.0)
        with pytest.raises(ValueError):
            db.upsert_eval_diversity_pair(0, 3, "fragment_all.pearson_r", error_corr=0.1)
        with pytest.raises(ValueError):
            db.upsert_eval_diversity_pair(1, 2, "  ", error_corr=0.1)
        with pytest.raises(ValueError):
            db.upsert_eval_diversity_pair(1, 2, "m", error_corr=float("nan"))

        # SQLite CHECK constraint blocks raw out-of-order inserts directly.
        with pytest.raises(sqlite3.IntegrityError), db._write_tx() as conn:
            conn.execute(
                """
                INSERT INTO eval_diversity_pairs (
                    eval_a, eval_b, primary_metric, error_corr, created_at
                ) VALUES (10, 4, 'm', 0.5, ?)
                """,
                (datetime.now(UTC).isoformat(),),
            )
    finally:
        db.close()


def test_lab_db_steering_notes_crud_and_barrier_injection(tmp_path: Path) -> None:
    db = LabDB(tmp_path / "lab.db")
    try:
        assert db.count_steering_notes() == 0
        assert db.list_steering_notes() == []

        n1 = db.insert_steering_note(
            lab_id="lab-1",
            author="operator",
            target_branch="b1_cnn",
            message="Try wider dilation schedule.",
        )
        assert n1.note_id == 1
        assert n1.ledger_seq is None

        n2 = db.insert_steering_note(
            SteeringNoteRecord(
                lab_id="lab-1",
                message="Global note for all branches.",
            )
        )
        assert n2.note_id == 2
        assert db.count_steering_notes() == 2

        db.update_steering_note_seq(1, 10)
        db.update_steering_note_seq(2, 11)
        with pytest.raises(KeyError):
            db.update_steering_note_seq(999, 12)
        with pytest.raises(ValueError):
            db.update_steering_note_seq(1, 0)

        all_notes = db.list_steering_notes()
        assert [n.ledger_seq for n in all_notes] == [10, 11]
        assert db.list_steering_notes(uninjected_only=True) == all_notes

        # Mark note #1 injected at round 1; note #2 remains uninjected.
        db.mark_steering_notes_injected([1], round_id=1)
        uninjected = db.list_steering_notes(uninjected_only=True)
        assert [n.note_id for n in uninjected] == [2]

        refreshed = db.list_steering_notes()
        assert refreshed[0].injected_round == 1
        assert refreshed[0].injected_at is not None
        assert refreshed[1].injected_round is None

        # Re-marking note #1 at round 2 must preserve original injected_round=1.
        db.mark_steering_notes_injected([1, 2], round_id=2)
        assert [n.injected_round for n in db.list_steering_notes()] == [1, 2]
        assert db.list_steering_notes(uninjected_only=True) == []
        assert db.count_steering_notes() == 2

        # Empty list is a safe no-op; invalid round_id/note_id fail closed.
        db.mark_steering_notes_injected([], round_id=3)
        with pytest.raises(ValueError):
            db.mark_steering_notes_injected([1], round_id=-1)
        with pytest.raises(ValueError):
            db.mark_steering_notes_injected([0], round_id=1)
    finally:
        db.close()


def test_lab_db_migrates_existing_db_to_add_diversity_and_steering_tables(tmp_path: Path) -> None:
    db_path = tmp_path / "existing.db"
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
            """
        )
        conn.commit()
    finally:
        conn.close()

    for _ in range(2):
        db = LabDB(db_path)
        try:
            with db._read_conn() as rconn:
                tables = {
                    str(r["name"])
                    for r in rconn.execute(
                        "SELECT name FROM sqlite_master WHERE type='table'"
                    ).fetchall()
                }
            assert {"eval_diversity_pairs", "steering_notes"}.issubset(tables)
            db.upsert_eval_diversity_pair(1, 2, "m", error_corr=0.25)
            assert len(db.list_eval_diversity_pairs()) >= 1
            note = db.insert_steering_note(lab_id="existing", message="note after migration")
            assert note.note_id is not None and note.note_id >= 1
        finally:
            db.close()


# ---------------------------------------------------------------------------
# 3. Ledger redaction & steering_notes.md RO mirror
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", [FeedbackMode.LADDER, FeedbackMode.THRESHOLDOUT])
def test_redact_eval_receipt_and_resolve_sanitized_receipt_clear_diversity(
    tmp_path: Path,
    mode: FeedbackMode,
) -> None:
    raw = _make_receipt(
        2,
        lab_id="red-lab",
        feedback_mode=mode,
        redacted=False,
        max_error_corr_to_prior=0.77,
        most_complementary_eval_id=1,
        most_complementary_error_corr=-0.33,
    )
    redacted = redact_eval_receipt(raw, mode)
    assert redacted.redacted is True
    assert redacted.primary_score is None
    assert redacted.secondary_metrics == {}
    assert redacted.max_error_corr_to_prior is None
    assert redacted.most_complementary_eval_id is None
    assert redacted.most_complementary_error_corr is None

    # Even if an explicit sanitized_receipt with redacted=True still carries diversity fields,
    # LedgerStore._resolve_sanitized_receipt() via append_eval must scrub them fail-closed.
    paths = LabPaths.for_lab("red-lab", weave_home=tmp_path / ".weave")
    paths.ensure_dirs()
    db = LabDB(paths.db_path)
    try:
        ledger = LedgerStore(paths, db, mode)
        leaky_sanitized = raw.model_copy(
            update={
                "redacted": True,
                "feedback_mode": mode,
                "feedback_message": "withheld",
            }
        )
        ledger.append_eval(raw, sanitized_receipt=leaky_sanitized)
        stored_san = db.get_sanitized_eval(2)
        assert stored_san is not None
        assert stored_san.redacted is True
        assert stored_san.secondary_metrics == {}
        assert stored_san.max_error_corr_to_prior is None
        assert stored_san.most_complementary_eval_id is None
        assert stored_san.most_complementary_error_corr is None

        # Raw Zone 1 receipt still preserves full diversity metrics.
        stored_raw = db.get_eval(2)
        assert stored_raw is not None
        assert stored_raw.max_error_corr_to_prior == pytest.approx(0.77)
        assert stored_raw.most_complementary_eval_id == 1
        assert stored_raw.most_complementary_error_corr == pytest.approx(-0.33)
    finally:
        db.close()


def test_ladder_revealed_eval_preserves_diversity_metrics_in_sanitized_ledger(
    tmp_path: Path,
) -> None:
    paths = LabPaths.for_lab("ladder-ok", weave_home=tmp_path / ".weave")
    paths.ensure_dirs()
    db = LabDB(paths.db_path)
    try:
        ledger = LedgerStore(paths, db, FeedbackMode.LADDER)
        raw = _make_receipt(
            3,
            lab_id="ladder-ok",
            feedback_mode=FeedbackMode.LADDER,
            redacted=False,
            primary_score=0.91,
            max_error_corr_to_prior=0.22,
            most_complementary_eval_id=1,
            most_complementary_error_corr=-0.11,
        )
        revealed_san = raw.model_copy(update={"feedback_message": "improved"})
        ledger.append_eval(raw, sanitized_receipt=revealed_san)
        stored_san = db.get_sanitized_eval(3)
        assert stored_san is not None
        assert stored_san.redacted is False
        assert stored_san.max_error_corr_to_prior == pytest.approx(0.22)
        assert stored_san.most_complementary_eval_id == 1
        assert stored_san.most_complementary_error_corr == pytest.approx(-0.11)
    finally:
        db.close()


@pytest.mark.parametrize("mode", [FeedbackMode.FULL, FeedbackMode.LADDER])
def test_refresh_ro_mirror_steering_notes_permissions_cleanup_and_symlink_guard(
    tmp_path: Path,
    mode: FeedbackMode,
) -> None:
    paths = LabPaths.for_lab(f"mirror-{mode.value}", weave_home=tmp_path / ".weave")
    paths.ensure_dirs()
    db = LabDB(paths.db_path)
    try:
        ledger = LedgerStore(paths, db, mode)
        target_dir = (
            paths.sanitized_records_dir
            if mode == FeedbackMode.LADDER
            else paths.records_dir
        )
        notes_file = target_dir / "steering_notes.md"

        # Empty notes -> no file created; pre-existing regular steering_notes.md is unlinked.
        notes_file.write_text("stale\n", encoding="utf-8")
        ledger.refresh_ro_mirror()
        assert not notes_file.exists()

        ts = datetime(2026, 12, 23, 19, 30, 0, tzinfo=UTC)
        db.insert_steering_note(
            lab_id=f"mirror-{mode.value}",
            author="alice",
            target_branch="b2_unet",
            message="Increase dropout to 0.2.",
            created_at=ts,
        )
        ledger.refresh_ro_mirror()
        assert notes_file.is_file()
        assert stat.S_IMODE(os.lstat(notes_file).st_mode) == 0o444
        rendered = notes_file.read_text(encoding="utf-8")
        assert "Note #1" in rendered
        assert "2026-12-23T19:30:00+00:00" in rendered
        assert "alice" in rendered
        assert "b2_unet" in rendered
        assert "Increase dropout to 0.2." in rendered

        # Symlink at steering_notes.md must fail closed.
        outside = tmp_path / "outside.md"
        outside.write_text("secret", encoding="utf-8")
        notes_file.unlink()
        notes_file.symlink_to(outside)
        with pytest.raises(SymlinkViolationError):
            ledger.refresh_ro_mirror()
        notes_file.unlink()

        # Symlink at target_dir itself must fail closed.
        target_dir.rmdir() if not any(target_dir.iterdir()) else None
        if target_dir.exists():
            import shutil

            shutil.rmtree(target_dir)
        symlink_target = tmp_path / "evil_records_dir"
        symlink_target.mkdir()
        target_dir.symlink_to(symlink_target)
        with pytest.raises(SymlinkViolationError):
            ledger.refresh_ro_mirror()
    finally:
        db.close()


# ---------------------------------------------------------------------------
# 4. MeterSnapshot, FreehandApiAdapter._build_meter, format_meter_line & prompts
# ---------------------------------------------------------------------------


def test_format_meter_line_zero_nagging_vs_single_factual_notice() -> None:
    base_stats = MeterSnapshot(
        turn=2,
        max_turns=20,
        context_tokens=5000,
        context_window_tokens=100000,
        tokens_in=1000,
        tokens_cached=500,
        tokens_out=200,
        api_cost_usd=0.0123,
        compute_used=1.0,
        compute_limit=10.0,
        budget_unit="ccu",
        val_evals_used=1,
        max_val_evals=10,
        elapsed_s=90.0,
        best_score=0.75,
        primary_metric="val_pearson",
        backend="local",
    )
    assert base_stats.steering_note_count == 0
    assert base_stats.latest_steering_note_at is None
    assert base_stats.steering_notes_path is None

    two_lines = format_meter_line(base_stats)
    assert len(two_lines.splitlines()) == 2
    assert "steering" not in two_lines.lower()

    with_default_path = format_meter_line(
        MeterSnapshot(
            **{
                **base_stats.__dict__,
                "steering_note_count": 2,
                "latest_steering_note_at": "2026-12-23T19:00:00+00:00",
                "steering_notes_path": None,
            }
        )
    )
    lines_default = with_default_path.splitlines()
    assert len(lines_default) == 3
    assert lines_default[2] == (
        "[weave] operator steering note(s): 2 (read-only: /lab/records/steering_notes.md)"
    )

    with_custom_path = format_meter_line(
        MeterSnapshot(
            **{
                **base_stats.__dict__,
                "steering_note_count": 1,
                "latest_steering_note_at": "2026-12-23T19:05:00+00:00",
                "steering_notes_path": "/tmp/lab/records/steering_notes.md",
            }
        )
    )
    lines_custom = with_custom_path.splitlines()
    assert len(lines_custom) == 3
    assert lines_custom[2] == (
        "[weave] operator steering note(s): 1 "
        "(read-only: /tmp/lab/records/steering_notes.md)"
    )


def test_freehand_api_adapter_build_meter_propagates_steering_fields(tmp_path: Path) -> None:
    worktree = tmp_path / "wt"
    host_state = tmp_path / "state"
    worktree.mkdir()
    host_state.mkdir()

    ctx = AgentContext(
        lab_id="meter-lab",
        session_mode="continuous",
        worktree_dir=worktree,
        host_state_dir=host_state,
        meter_provider=lambda: MeterSnapshot(
            compute_used=2.5,
            compute_limit=10.0,
            steering_note_count=3,
            latest_steering_note_at="2026-12-23T19:10:00+00:00",
            steering_notes_path="/lab/records/steering_notes.md",
        ),
    )
    adapter = FreehandApiAdapter()
    meter = adapter._build_meter(
        ctx,
        turn=4,
        context_tokens=1200,
        tokens_in=500,
        tokens_cached=100,
        tokens_out=50,
        api_cost_usd=0.01,
        elapsed_s=12.0,
    )
    assert meter.steering_note_count == 3
    assert meter.latest_steering_note_at == "2026-12-23T19:10:00+00:00"
    assert meter.steering_notes_path == "/lab/records/steering_notes.md"


def test_coordinator_prompt_steering_notes_injection_and_runtime_word_limit(
    tmp_path: Path,
) -> None:
    worktree = tmp_path / "wt"
    host_state = tmp_path / "state"
    worktree.mkdir()
    host_state.mkdir()

    ctx = AgentContext(
        lab_id="coord-steer-lab",
        session_mode="episodic",
        worktree_dir=worktree,
        host_state_dir=host_state,
    )
    assert len(build_runtime_prompt(ctx).split()) <= 220
    assert len(build_runtime_prompt(ctx, use_host_paths=True).split()) <= 220

    without_notes = build_coordinator_prompt(
        ctx,
        round_id=1,
        target_branches=2,
        max_parallel_branches=2,
    )
    assert "Operator steering notes (audited):" not in without_notes

    notes = [
        SteeringNoteRecord(
            note_id=1,
            lab_id="coord-steer-lab",
            author="operator",
            target_branch="b1_cnn",
            message="Prune b1 if val score lags > 0.05.",
            created_at=datetime(2026, 12, 23, 19, 0, 0, tzinfo=UTC),
        ),
        SteeringNoteRecord(
            note_id=2,
            lab_id="coord-steer-lab",
            author="reviewer",
            target_branch=None,
            message="Try cosine annealing LR.",
            created_at=datetime(2026, 12, 23, 19, 5, 0, tzinfo=UTC),
        ),
    ]
    with_notes = build_coordinator_prompt(
        ctx,
        round_id=1,
        target_branches=2,
        max_parallel_branches=2,
        steering_notes=notes,
    )
    assert "Operator steering notes (audited):" in with_notes
    assert "#1" in with_notes
    assert "2026-12-23T19:00:00+00:00" in with_notes
    assert "branch=b1_cnn" in with_notes
    assert "Prune b1 if val score lags > 0.05." in with_notes
    assert "#2" in with_notes
    assert "author=reviewer" in with_notes
    assert "Try cosine annealing LR." in with_notes
    lowered = with_notes.lower()
    assert "system-reminder" not in lowered
    assert "checklist" not in lowered
    assert "step 1" not in lowered
