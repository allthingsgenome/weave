"""Per-lab SQLite WAL persistence and cross-lab global lease coordinator."""

from __future__ import annotations

import json
import math
import sqlite3
import threading
import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from weave.types import (
    BranchRecord,
    BranchState,
    CheckpointMirrorRecord,
    DecisionRecord,
    EvalReceipt,
    FeedbackMode,
    IsolationTier,
    LeaseRecord,
    LeaseState,
    RoundAllocation,
    SteeringNoteRecord,
    TurnEvent,
    canonical_json,
    normalize_gpu_shape,
)


class _UnsetType:
    """Sentinel distinguishing omitted arguments from explicit `None`."""


_UNSET = _UnsetType()

_LIVE_LEASE_STATES = frozenset(
    {
        LeaseState.PROVISIONING,
        LeaseState.ACTIVE,
        LeaseState.IDLE,
        LeaseState.TERMINATING,
    }
)

_TERMINAL_LEASE_STATES = frozenset(
    {
        LeaseState.TERMINATED,
        LeaseState.PREEMPTED,
        LeaseState.FAILED,
    }
)

_ALLOWED_LEASE_TRANSITIONS: dict[LeaseState, frozenset[LeaseState]] = {
    LeaseState.PROVISIONING: frozenset(
        {
            LeaseState.ACTIVE,
            LeaseState.IDLE,
            LeaseState.TERMINATING,
            LeaseState.TERMINATED,
            LeaseState.PREEMPTED,
            LeaseState.FAILED,
        }
    ),
    LeaseState.ACTIVE: frozenset(
        {
            LeaseState.IDLE,
            LeaseState.TERMINATING,
            LeaseState.TERMINATED,
            LeaseState.PREEMPTED,
            LeaseState.FAILED,
        }
    ),
    LeaseState.IDLE: frozenset(
        {
            LeaseState.ACTIVE,
            LeaseState.TERMINATING,
            LeaseState.TERMINATED,
            LeaseState.PREEMPTED,
            LeaseState.FAILED,
        }
    ),
    LeaseState.TERMINATING: frozenset(
        {
            LeaseState.TERMINATED,
            LeaseState.PREEMPTED,
            LeaseState.FAILED,
        }
    ),
    LeaseState.TERMINATED: frozenset(),
    LeaseState.PREEMPTED: frozenset(),
    LeaseState.FAILED: frozenset(),
}


class BudgetExceededError(RuntimeError):
    """Raised when provisioning would exceed configured global or lab compute budgets."""


class LeaseConflictError(RuntimeError):
    """Raised when a lease insert violates concurrency or idempotency invariants."""


class InvalidLeaseTransitionError(ValueError):
    """Raised when attempting an illegal lease lifecycle transition."""


class EgressAuditRecord(BaseModel):
    """Structured audit log row for host egress proxy and LLM relay decisions."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    audit_id: int | None = Field(default=None, ge=1)
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))
    domain: str = Field(min_length=1)
    port: int | None = Field(default=None, ge=1, le=65535)
    method: str = Field(default="CONNECT", min_length=1)
    allowed: bool
    reason: str = ""
    profile: str = ""
    resolved_ip: str | None = None
    bytes_sent: int = Field(default=0, ge=0)
    bytes_recv: int = Field(default=0, ge=0)


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _normalize_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def _to_iso(dt: datetime) -> str:
    return _normalize_utc(dt).isoformat()


def _parse_iso(raw: str) -> datetime:
    return _normalize_utc(datetime.fromisoformat(raw))


def _ensure_column(
    conn: sqlite3.Connection,
    table: str,
    column: str,
    col_type: str,
) -> None:
    """Idempotently add `column` to `table` if absent on legacy SQLite databases."""
    existing = {
        str(row["name"]) for row in conn.execute(f"PRAGMA table_info({table})").fetchall()
    }
    if column not in existing:
        conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {col_type}")


class _BaseSqliteStore:
    """Thread-safe SQLite WAL wrapper using explicit BEGIN IMMEDIATE write transactions."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path.expanduser().resolve()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn: sqlite3.Connection | None = None
        self._init_with_retry()

    def _connect(self) -> sqlite3.Connection:
        if self._conn is not None:
            return self._conn
        conn = sqlite3.connect(
            self.db_path,
            timeout=10.0,
            isolation_level=None,
            check_same_thread=False,
        )
        try:
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA busy_timeout = 10000;")
            conn.execute("PRAGMA journal_mode = WAL;")
            conn.execute("PRAGMA synchronous = NORMAL;")
            conn.execute("PRAGMA foreign_keys = ON;")
        except BaseException:
            conn.close()
            raise
        self._conn = conn
        return conn

    def _init_with_retry(self) -> None:
        last_exc: sqlite3.OperationalError | None = None
        for attempt in range(8):
            try:
                with self._write_tx() as conn:
                    self._create_schema(conn)
                return
            except sqlite3.OperationalError as exc:
                last_exc = exc
                if "locked" not in str(exc).lower() and "busy" not in str(exc).lower():
                    raise
                time.sleep(0.02 * (attempt + 1))
        if last_exc is not None:
            raise last_exc

    def _create_schema(self, conn: sqlite3.Connection) -> None:
        raise NotImplementedError

    @contextmanager
    def _read_conn(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            yield self._connect()

    @contextmanager
    def _write_tx(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            conn = self._connect()
            conn.execute("BEGIN IMMEDIATE")
            try:
                yield conn
            except BaseException:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
                raise
            else:
                if conn.in_transaction:
                    conn.execute("COMMIT")

    def journal_mode(self) -> str:
        """Return active SQLite journal_mode PRAGMA string."""
        with self._read_conn() as conn:
            row = conn.execute("PRAGMA journal_mode;").fetchone()
            return str(row[0]) if row is not None else ""

    def foreign_keys_enabled(self) -> bool:
        """Return whether SQLite foreign key enforcement is active."""
        with self._read_conn() as conn:
            row = conn.execute("PRAGMA foreign_keys;").fetchone()
            return bool(row is not None and int(row[0]) == 1)

    def close(self) -> None:
        """Close the underlying SQLite connection if open."""
        with self._lock:
            if self._conn is not None:
                self._conn.close()
                self._conn = None

    def __enter__(self) -> _BaseSqliteStore:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


class LabDB(_BaseSqliteStore):
    """Per-lab Zone 1 SQLite WAL persistence store."""

    _SCHEMA_STATEMENTS: tuple[str, ...] = (
        """
        CREATE TABLE IF NOT EXISTS campaign_meta (
            key TEXT PRIMARY KEY,
            value_json TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
        """,
        """
        CREATE TABLE IF NOT EXISTS evals (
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
            lease_id TEXT,
            backend TEXT NOT NULL,
            gpu_shape TEXT,
            isolation_tier TEXT NOT NULL,
            eval_isolation_mode TEXT NOT NULL,
            git_commit TEXT,
            code_tree_sha256 TEXT,
            checkpoint_sha256 TEXT,
            created_at TEXT NOT NULL,
            receipt_json TEXT NOT NULL,
            sanitized_receipt_json TEXT,
            branch_id TEXT,
            round_id INTEGER
        )
        """,
        """
        CREATE TABLE IF NOT EXISTS decisions (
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
            record_json TEXT NOT NULL,
            branch_id TEXT,
            round_id INTEGER
        )
        """,
        """
        CREATE TABLE IF NOT EXISTS egress_audit (
            audit_id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            domain TEXT NOT NULL,
            port INTEGER,
            method TEXT NOT NULL,
            allowed INTEGER NOT NULL,
            reason TEXT NOT NULL,
            profile TEXT NOT NULL,
            resolved_ip TEXT,
            bytes_sent INTEGER NOT NULL DEFAULT 0,
            bytes_recv INTEGER NOT NULL DEFAULT 0
        )
        """,
        """
        CREATE TABLE IF NOT EXISTS turns (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            event_type TEXT NOT NULL,
            lab_id TEXT NOT NULL,
            episode_id INTEGER,
            turn_index INTEGER,
            isolation_tier TEXT NOT NULL,
            message TEXT NOT NULL,
            data_json TEXT NOT NULL,
            timestamp TEXT NOT NULL,
            branch_id TEXT,
            round_id INTEGER
        )
        """,
        """
        CREATE TABLE IF NOT EXISTS checkpoint_mirrors (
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
            synced_at TEXT NOT NULL,
            branch_id TEXT
        )
        """,
        """
        CREATE TABLE IF NOT EXISTS branches (
            branch_id TEXT PRIMARY KEY,
            lab_id TEXT NOT NULL,
            display_name TEXT NOT NULL,
            architecture_family TEXT NOT NULL,
            hypothesis TEXT NOT NULL,
            color_slot INTEGER NOT NULL,
            state TEXT NOT NULL,
            parent_branch_id TEXT,
            parent_commit TEXT,
            base_commit TEXT,
            head_commit TEXT,
            best_eval_id INTEGER REFERENCES evals(eval_id),
            created_round INTEGER NOT NULL,
            pruned_round INTEGER,
            prune_rationale TEXT,
            cumulative_cost REAL NOT NULL DEFAULT 0.0,
            evals_used INTEGER NOT NULL DEFAULT 0,
            round_budget_cap REAL,
            round_eval_cap INTEGER,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            record_json TEXT NOT NULL
        )
        """,
        """
        CREATE TABLE IF NOT EXISTS portfolio_rounds (
            round_id INTEGER NOT NULL,
            branch_id TEXT NOT NULL REFERENCES branches(branch_id),
            budget_cap REAL NOT NULL,
            eval_cap INTEGER NOT NULL,
            directives TEXT NOT NULL DEFAULT '',
            status TEXT NOT NULL,
            cost_spent REAL NOT NULL DEFAULT 0.0,
            evals_used INTEGER NOT NULL DEFAULT 0,
            started_at TEXT,
            finished_at TEXT,
            PRIMARY KEY (round_id, branch_id)
        )
        """,
        """
        CREATE TABLE IF NOT EXISTS eval_diversity_pairs (
            eval_a INTEGER NOT NULL,
            eval_b INTEGER NOT NULL,
            primary_metric TEXT NOT NULL,
            error_corr REAL,
            blend_score REAL,
            best_single_score REAL,
            blend_gain REAL,
            created_at TEXT NOT NULL,
            CHECK (eval_a < eval_b),
            PRIMARY KEY (eval_a, eval_b, primary_metric)
        )
        """,
        """
        CREATE TABLE IF NOT EXISTS steering_notes (
            note_id INTEGER PRIMARY KEY AUTOINCREMENT,
            lab_id TEXT NOT NULL,
            ledger_seq INTEGER,
            author TEXT NOT NULL,
            target_branch TEXT,
            message TEXT NOT NULL,
            injected_round INTEGER,
            injected_at TEXT,
            created_at TEXT NOT NULL
        )
        """,
        "CREATE INDEX IF NOT EXISTS idx_evals_phase ON evals(phase)",
        "CREATE INDEX IF NOT EXISTS idx_decisions_eval ON decisions(eval_id)",
        "CREATE INDEX IF NOT EXISTS idx_egress_audit_ts ON egress_audit(timestamp)",
        "CREATE INDEX IF NOT EXISTS idx_turns_episode ON turns(episode_id, turn_index)",
        """
        CREATE INDEX IF NOT EXISTS idx_checkpoint_mirrors_job
            ON checkpoint_mirrors(job_id, synced_at)
        """,
    )

    _POST_MIGRATION_INDEXES: tuple[str, ...] = (
        "CREATE INDEX IF NOT EXISTS idx_evals_branch ON evals(branch_id, round_id)",
        "CREATE INDEX IF NOT EXISTS idx_decisions_branch ON decisions(branch_id, decision_id)",
        "CREATE INDEX IF NOT EXISTS idx_branches_state ON branches(state)",
        """
        CREATE INDEX IF NOT EXISTS idx_portfolio_rounds_round
            ON portfolio_rounds(round_id, status)
        """,
        """
        CREATE INDEX IF NOT EXISTS idx_eval_diversity_pairs_metric
            ON eval_diversity_pairs(primary_metric, eval_a, eval_b)
        """,
        """
        CREATE INDEX IF NOT EXISTS idx_steering_notes_injected
            ON steering_notes(injected_round, note_id)
        """,
    )

    def _create_schema(self, conn: sqlite3.Connection) -> None:
        for stmt in self._SCHEMA_STATEMENTS:
            conn.execute(stmt)
        _ensure_column(conn, "evals", "lease_id", "TEXT")
        _ensure_column(conn, "evals", "branch_id", "TEXT")
        _ensure_column(conn, "evals", "round_id", "INTEGER")
        _ensure_column(conn, "decisions", "branch_id", "TEXT")
        _ensure_column(conn, "decisions", "round_id", "INTEGER")
        _ensure_column(conn, "turns", "branch_id", "TEXT")
        _ensure_column(conn, "turns", "round_id", "INTEGER")
        _ensure_column(conn, "checkpoint_mirrors", "branch_id", "TEXT")
        for idx_stmt in self._POST_MIGRATION_INDEXES:
            conn.execute(idx_stmt)

    def set_meta(self, key: str, value: Any) -> None:
        """Persist a JSON-serializable key/value pair into `campaign_meta`."""
        serialized = canonical_json(value)
        now_iso = _to_iso(_utc_now())
        with self._write_tx() as conn:
            conn.execute(
                """
                INSERT INTO campaign_meta (key, value_json, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET
                    value_json = excluded.value_json,
                    updated_at = excluded.updated_at
                """,
                (key, serialized, now_iso),
            )

    def get_meta(self, key: str, default: Any = None) -> Any:
        """Fetch a decoded JSON value from `campaign_meta`."""
        with self._read_conn() as conn:
            row = conn.execute(
                "SELECT value_json FROM campaign_meta WHERE key = ?",
                (key,),
            ).fetchone()
            if row is None:
                return default
            return json.loads(str(row["value_json"]))

    def get_all_meta(self) -> dict[str, Any]:
        """Return all `campaign_meta` entries decoded as a dictionary."""
        with self._read_conn() as conn:
            rows = conn.execute("SELECT key, value_json FROM campaign_meta ORDER BY key").fetchall()
            return {str(row["key"]): json.loads(str(row["value_json"])) for row in rows}

    def save_anchors(self, anchors: dict[str, Any]) -> None:
        """Store campaign reference anchors (`trivial`, `auto_baseline`, `reference`)."""
        self.set_meta("anchors", anchors)

    def get_anchors(self) -> dict[str, Any]:
        """Return stored campaign anchors or an empty mapping."""
        raw = self.get_meta("anchors")
        return dict(raw) if isinstance(raw, dict) else {}

    def insert_eval(
        self,
        receipt: EvalReceipt,
        *,
        sanitized_receipt: EvalReceipt | None = None,
    ) -> EvalReceipt:
        """Insert a Zone 1 evaluation receipt (and optional sanitized projection)."""
        receipt_json = canonical_json(receipt.model_dump(mode="json"))
        sanitized_json = (
            canonical_json(sanitized_receipt.model_dump(mode="json"))
            if sanitized_receipt is not None
            else None
        )
        with self._write_tx() as conn:
            conn.execute(
                """
                INSERT INTO evals (
                    eval_id, lab_id, phase, primary_metric, higher_is_better,
                    primary_score, feedback_mode, redacted, sbs_score, infer_s,
                    ckpt_mb, compute_cost, lease_id, backend, gpu_shape, isolation_tier,
                    eval_isolation_mode, git_commit, code_tree_sha256,
                    checkpoint_sha256, created_at, receipt_json, sanitized_receipt_json,
                    branch_id, round_id
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    receipt.eval_id,
                    receipt.lab_id,
                    receipt.phase,
                    receipt.primary_metric,
                    int(receipt.higher_is_better),
                    receipt.primary_score,
                    receipt.feedback_mode.value,
                    int(receipt.redacted),
                    receipt.sbs_score,
                    receipt.infer_s,
                    receipt.ckpt_mb,
                    receipt.compute_cost,
                    receipt.lease_id,
                    receipt.backend,
                    receipt.gpu_shape,
                    receipt.isolation_tier.value,
                    receipt.eval_isolation_mode.value,
                    receipt.git_commit,
                    receipt.code_tree_sha256,
                    receipt.checkpoint_sha256,
                    _to_iso(receipt.created_at),
                    receipt_json,
                    sanitized_json,
                    receipt.branch_id,
                    receipt.round_id,
                ),
            )
        return receipt

    def get_eval(self, eval_id: int) -> EvalReceipt | None:
        """Return the raw Zone 1 `EvalReceipt` for `eval_id`, or None."""
        with self._read_conn() as conn:
            row = conn.execute(
                "SELECT receipt_json FROM evals WHERE eval_id = ?",
                (eval_id,),
            ).fetchone()
            if row is None:
                return None
            return EvalReceipt.model_validate_json(str(row["receipt_json"]))

    @staticmethod
    def _decode_sanitized_eval_row(row: sqlite3.Row) -> EvalReceipt:
        sanitized_json = row["sanitized_receipt_json"]
        if sanitized_json is not None:
            return EvalReceipt.model_validate_json(str(sanitized_json))
        feedback_mode = str(row["feedback_mode"])
        if feedback_mode == FeedbackMode.FULL.value:
            return EvalReceipt.model_validate_json(str(row["receipt_json"]))
        raise ValueError(
            f"Missing sanitized_receipt_json for eval_id={row['eval_id']} "
            f"under feedback_mode={feedback_mode!r}"
        )

    def get_sanitized_eval(self, eval_id: int) -> EvalReceipt | None:
        """Return sanitized projection for `eval_id`, failing closed if null in restricted mode."""
        with self._read_conn() as conn:
            row = conn.execute(
                """
                SELECT eval_id, feedback_mode, receipt_json, sanitized_receipt_json
                FROM evals
                WHERE eval_id = ?
                """,
                (eval_id,),
            ).fetchone()
            if row is None:
                return None
            return self._decode_sanitized_eval_row(row)

    def list_evals(
        self,
        *,
        phase: str | None = None,
        branch_id: str | None = None,
        round_id: int | None = None,
    ) -> list[EvalReceipt]:
        """List raw Zone 1 `EvalReceipt` records ordered by `eval_id`."""
        clauses: list[str] = []
        params: list[Any] = []
        if phase is not None:
            clauses.append("phase = ?")
            params.append(phase)
        if branch_id is not None:
            clauses.append("branch_id = ?")
            params.append(branch_id)
        if round_id is not None:
            clauses.append("round_id = ?")
            params.append(round_id)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT receipt_json FROM evals {where_sql} ORDER BY eval_id ASC"
        with self._read_conn() as conn:
            rows = conn.execute(sql, tuple(params)).fetchall()
            return [EvalReceipt.model_validate_json(str(r["receipt_json"])) for r in rows]

    def list_sanitized_evals(
        self,
        *,
        phase: str | None = None,
        branch_id: str | None = None,
        round_id: int | None = None,
    ) -> list[EvalReceipt]:
        """List sanitized `EvalReceipt` projections ordered by `eval_id`."""
        clauses: list[str] = []
        params: list[Any] = []
        if phase is not None:
            clauses.append("phase = ?")
            params.append(phase)
        if branch_id is not None:
            clauses.append("branch_id = ?")
            params.append(branch_id)
        if round_id is not None:
            clauses.append("round_id = ?")
            params.append(round_id)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"""
            SELECT eval_id, feedback_mode, receipt_json, sanitized_receipt_json
            FROM evals
            {where_sql}
            ORDER BY eval_id ASC
        """
        with self._read_conn() as conn:
            rows = conn.execute(sql, tuple(params)).fetchall()
            return [self._decode_sanitized_eval_row(r) for r in rows]

    def next_eval_id(self) -> int:
        """Return the next monotonic 1-based `eval_id`."""
        with self._read_conn() as conn:
            row = conn.execute("SELECT COALESCE(MAX(eval_id), 0) + 1 FROM evals").fetchone()
            return int(row[0]) if row is not None else 1

    def count_evals(
        self,
        *,
        phases: Sequence[str] | None = None,
        branch_id: str | None = None,
        round_id: int | None = None,
    ) -> int:
        """Count evaluations, optionally restricted by phase, branch, and/or round."""
        clauses: list[str] = []
        params: list[Any] = []
        if phases:
            placeholders = ",".join("?" for _ in phases)
            clauses.append(f"phase IN ({placeholders})")
            params.extend(phases)
        if branch_id is not None:
            clauses.append("branch_id = ?")
            params.append(branch_id)
        if round_id is not None:
            clauses.append("round_id = ?")
            params.append(round_id)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._read_conn() as conn:
            row = conn.execute(
                f"SELECT COUNT(*) FROM evals {where_sql}",
                tuple(params),
            ).fetchone()
            return int(row[0]) if row is not None else 0

    def total_compute_cost(self) -> float:
        """Return cumulative `compute_cost` recorded across evaluations."""
        with self._read_conn() as conn:
            row = conn.execute("SELECT COALESCE(SUM(compute_cost), 0.0) FROM evals").fetchone()
            return float(row[0]) if row is not None else 0.0

    def total_unleased_compute_cost(self) -> float:
        """Return cumulative `compute_cost` for evals not already billed via a lease."""
        with self._read_conn() as conn:
            row = conn.execute(
                "SELECT COALESCE(SUM(compute_cost), 0.0) FROM evals WHERE lease_id IS NULL"
            ).fetchone()
            return float(row[0]) if row is not None else 0.0

    def branch_eval_cost(self, branch_id: str, *, round_id: int | None = None) -> float:
        """Return cumulative unleased eval `compute_cost` for `branch_id` (optionally per round)."""
        clauses = ["branch_id = ?", "lease_id IS NULL"]
        params: list[Any] = [branch_id]
        if round_id is not None:
            clauses.append("round_id = ?")
            params.append(round_id)
        sql = f"SELECT COALESCE(SUM(compute_cost), 0.0) FROM evals WHERE {' AND '.join(clauses)}"
        with self._read_conn() as conn:
            row = conn.execute(sql, tuple(params)).fetchone()
            return float(row[0]) if row is not None else 0.0

    def insert_decision(self, decision: DecisionRecord) -> DecisionRecord:
        """Insert a `DecisionRecord`, assigning `decision_id` if unset."""
        with self._write_tx() as conn:
            if decision.decision_id is None:
                row = conn.execute(
                    "SELECT COALESCE(MAX(decision_id), 0) + 1 FROM decisions"
                ).fetchone()
                assigned_id = int(row[0]) if row is not None else 1
            else:
                assigned_id = decision.decision_id

            stored = decision.model_copy(update={"decision_id": assigned_id})
            record_json = canonical_json(stored.model_dump(mode="json"))
            conn.execute(
                """
                INSERT INTO decisions (
                    decision_id, lab_id, action, rationale, eval_id,
                    promoted, best_eval_id, git_commit, rollback_commit,
                    isolation_tier, created_at, record_json, branch_id, round_id
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    assigned_id,
                    stored.lab_id,
                    stored.action.value,
                    stored.rationale,
                    stored.eval_id,
                    int(stored.promoted),
                    stored.best_eval_id,
                    stored.git_commit,
                    stored.rollback_commit,
                    stored.isolation_tier.value,
                    _to_iso(stored.created_at),
                    record_json,
                    stored.branch_id,
                    stored.round_id,
                ),
            )
            return stored

    def list_decisions(
        self,
        *,
        branch_id: str | None = None,
        round_id: int | None = None,
    ) -> list[DecisionRecord]:
        """List recorded campaign decisions ordered by `decision_id`."""
        clauses: list[str] = []
        params: list[Any] = []
        if branch_id is not None:
            clauses.append("branch_id = ?")
            params.append(branch_id)
        if round_id is not None:
            clauses.append("round_id = ?")
            params.append(round_id)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT record_json FROM decisions {where_sql} ORDER BY decision_id ASC"
        with self._read_conn() as conn:
            rows = conn.execute(sql, tuple(params)).fetchall()
            return [DecisionRecord.model_validate_json(str(r["record_json"])) for r in rows]

    def get_latest_decision(self, *, branch_id: str | None = None) -> DecisionRecord | None:
        """Return the most recent decision record (optionally scoped to `branch_id`), or None."""
        with self._read_conn() as conn:
            if branch_id is None:
                row = conn.execute(
                    "SELECT record_json FROM decisions ORDER BY decision_id DESC LIMIT 1"
                ).fetchone()
            else:
                row = conn.execute(
                    """
                    SELECT record_json FROM decisions
                    WHERE branch_id = ?
                    ORDER BY decision_id DESC LIMIT 1
                    """,
                    (branch_id,),
                ).fetchone()
            if row is None:
                return None
            return DecisionRecord.model_validate_json(str(row["record_json"]))

    def get_best_eval_id(
        self,
        branch_id: str | None = None,
        *,
        include_baseline: bool = False,
    ) -> int | None:
        """Return global `best_eval_id`, or per-branch best when `branch_id` is provided."""
        phase_clause = "" if include_baseline else "AND e.phase != 'baseline'"
        with self._read_conn() as conn:
            if branch_id is None:
                row = conn.execute(
                    f"""
                    SELECT d.best_eval_id
                    FROM decisions d
                    JOIN evals e ON e.eval_id = d.best_eval_id
                    WHERE d.best_eval_id IS NOT NULL
                      {phase_clause}
                    ORDER BY d.decision_id DESC LIMIT 1
                    """
                ).fetchone()
                if row is None or row["best_eval_id"] is None:
                    return None
                return int(row["best_eval_id"])

            branch_row = conn.execute(
                f"""
                SELECT b.best_eval_id
                FROM branches b
                JOIN evals e ON e.eval_id = b.best_eval_id
                WHERE b.branch_id = ? AND b.best_eval_id IS NOT NULL
                  {phase_clause}
                """,
                (branch_id,),
            ).fetchone()
            if branch_row is not None and branch_row["best_eval_id"] is not None:
                return int(branch_row["best_eval_id"])

            promoted_rows = conn.execute(
                """
                SELECT eval_id, best_eval_id FROM decisions
                WHERE branch_id = ? AND promoted = 1
                ORDER BY decision_id DESC
                """,
                (branch_id,),
            ).fetchall()
            for promoted_row in promoted_rows:
                if promoted_row["eval_id"] is not None:
                    cand_eval = conn.execute(
                        f"SELECT eval_id FROM evals e WHERE e.eval_id = ? {phase_clause}",
                        (int(promoted_row["eval_id"]),),
                    ).fetchone()
                    if cand_eval is not None:
                        return int(cand_eval["eval_id"])
                if promoted_row["best_eval_id"] is not None:
                    own_eval = conn.execute(
                        f"""
                        SELECT eval_id FROM evals e
                        WHERE e.eval_id = ? AND e.branch_id = ? {phase_clause}
                        """,
                        (int(promoted_row["best_eval_id"]), branch_id),
                    ).fetchone()
                    if own_eval is not None:
                        return int(own_eval["eval_id"])

            linked_row = conn.execute(
                f"""
                SELECT d.best_eval_id
                FROM decisions d
                JOIN evals e ON e.eval_id = d.best_eval_id
                WHERE d.branch_id = ? AND e.branch_id = ? {phase_clause}
                ORDER BY d.decision_id DESC LIMIT 1
                """,
                (branch_id, branch_id),
            ).fetchone()
            if linked_row is not None and linked_row["best_eval_id"] is not None:
                return int(linked_row["best_eval_id"])
            return None

    def get_best_eval(self, branch_id: str | None = None) -> EvalReceipt | None:
        """Return the current best `EvalReceipt` (global or branch-scoped), or None."""
        best_id = self.get_best_eval_id(branch_id=branch_id)
        if best_id is None:
            return None
        return self.get_eval(best_id)

    def insert_egress_audit(
        self,
        record: EgressAuditRecord | None = None,
        *,
        domain: str = "",
        allowed: bool = False,
        reason: str = "",
        method: str = "CONNECT",
        port: int | None = None,
        profile: str = "",
        resolved_ip: str | None = None,
        bytes_sent: int = 0,
        bytes_recv: int = 0,
        timestamp: datetime | None = None,
    ) -> EgressAuditRecord:
        """Log an egress proxy or LLM relay allow/deny decision."""
        if record is None:
            record = EgressAuditRecord(
                timestamp=timestamp or _utc_now(),
                domain=domain,
                port=port,
                method=method,
                allowed=allowed,
                reason=reason,
                profile=profile,
                resolved_ip=resolved_ip,
                bytes_sent=bytes_sent,
                bytes_recv=bytes_recv,
            )
        with self._write_tx() as conn:
            cur = conn.execute(
                """
                INSERT INTO egress_audit (
                    timestamp, domain, port, method, allowed,
                    reason, profile, resolved_ip, bytes_sent, bytes_recv
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    _to_iso(record.timestamp),
                    record.domain,
                    record.port,
                    record.method,
                    int(record.allowed),
                    record.reason,
                    record.profile,
                    record.resolved_ip,
                    record.bytes_sent,
                    record.bytes_recv,
                ),
            )
            return record.model_copy(update={"audit_id": cur.lastrowid})

    def update_egress_audit_bytes(
        self,
        audit_id: int,
        *,
        bytes_sent: int,
        bytes_recv: int,
    ) -> None:
        """Update transferred byte counters on an existing egress audit record."""
        with self._write_tx() as conn:
            conn.execute(
                "UPDATE egress_audit SET bytes_sent = ?, bytes_recv = ? WHERE audit_id = ?",
                (max(0, int(bytes_sent)), max(0, int(bytes_recv)), audit_id),
            )

    def list_egress_audit(
        self,
        *,
        allowed: bool | None = None,
        limit: int | None = None,
    ) -> list[EgressAuditRecord]:
        """List egress audit log records in chronological order."""
        clauses: list[str] = []
        params: list[Any] = []
        if allowed is not None:
            clauses.append("allowed = ?")
            params.append(int(allowed))
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        limit_sql = ""
        if limit is not None:
            limit_sql = "LIMIT ?"
            params.append(limit)
        sql = f"""
            SELECT audit_id, timestamp, domain, port, method, allowed,
                   reason, profile, resolved_ip, bytes_sent, bytes_recv
            FROM egress_audit
            {where_sql}
            ORDER BY audit_id ASC
            {limit_sql}
        """
        with self._read_conn() as conn:
            rows = conn.execute(sql, tuple(params)).fetchall()
            return [
                EgressAuditRecord(
                    audit_id=int(r["audit_id"]),
                    timestamp=_parse_iso(str(r["timestamp"])),
                    domain=str(r["domain"]),
                    port=int(r["port"]) if r["port"] is not None else None,
                    method=str(r["method"]),
                    allowed=bool(r["allowed"]),
                    reason=str(r["reason"]),
                    profile=str(r["profile"]),
                    resolved_ip=str(r["resolved_ip"]) if r["resolved_ip"] is not None else None,
                    bytes_sent=int(r["bytes_sent"]),
                    bytes_recv=int(r["bytes_recv"]),
                )
                for r in rows
            ]

    def insert_turn(self, event: TurnEvent) -> int:
        """Persist a structured agent/daemon `TurnEvent` and return its row id."""
        data_json = canonical_json(event.data)
        with self._write_tx() as conn:
            cur = conn.execute(
                """
                INSERT INTO turns (
                    event_type, lab_id, episode_id, turn_index,
                    isolation_tier, message, data_json, timestamp,
                    branch_id, round_id
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event.event_type,
                    event.lab_id,
                    event.episode_id,
                    event.turn_index,
                    event.isolation_tier.value,
                    event.message,
                    data_json,
                    _to_iso(event.timestamp),
                    event.branch_id,
                    event.round_id,
                ),
            )
            return int(cur.lastrowid or 0)

    def max_episode_id(self) -> int:
        """Return the highest persisted `episode_id` in `turns`, or `0` if none exist."""
        with self._read_conn() as conn:
            row = conn.execute("SELECT MAX(episode_id) AS m FROM turns").fetchone()
            return int(row["m"]) if (row is not None and row["m"] is not None) else 0

    def list_turns(
        self,
        *,
        episode_id: int | None = None,
        event_type: str | None = None,
        branch_id: str | None = None,
        round_id: int | None = None,
        limit: int | None = None,
    ) -> list[TurnEvent]:
        """List stored `TurnEvent` records filtered optionally by episode, type, branch, round."""
        clauses: list[str] = []
        params: list[Any] = []
        if episode_id is not None:
            clauses.append("episode_id = ?")
            params.append(episode_id)
        if event_type is not None:
            clauses.append("event_type = ?")
            params.append(event_type)
        if branch_id is not None:
            clauses.append("branch_id = ?")
            params.append(branch_id)
        if round_id is not None:
            clauses.append("round_id = ?")
            params.append(round_id)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        limit_sql = ""
        if limit is not None:
            limit_sql = "LIMIT ?"
            params.append(limit)
        sql = f"""
            SELECT event_type, lab_id, episode_id, turn_index,
                   isolation_tier, message, data_json, timestamp,
                   branch_id, round_id
            FROM turns
            {where_sql}
            ORDER BY id ASC
            {limit_sql}
        """
        with self._read_conn() as conn:
            rows = conn.execute(sql, tuple(params)).fetchall()
            return [
                TurnEvent(
                    event_type=str(r["event_type"]),
                    lab_id=str(r["lab_id"]),
                    branch_id=str(r["branch_id"]) if r["branch_id"] is not None else None,
                    round_id=int(r["round_id"]) if r["round_id"] is not None else None,
                    episode_id=int(r["episode_id"]) if r["episode_id"] is not None else None,
                    turn_index=int(r["turn_index"]) if r["turn_index"] is not None else None,
                    isolation_tier=IsolationTier(str(r["isolation_tier"])),
                    message=str(r["message"]),
                    data=json.loads(str(r["data_json"])),
                    timestamp=_parse_iso(str(r["timestamp"])),
                )
                for r in rows
            ]

    def insert_checkpoint_mirror(self, record: CheckpointMirrorRecord) -> CheckpointMirrorRecord:
        """Insert or update a verified mid-job checkpoint mirror record."""
        with self._write_tx() as conn:
            conn.execute(
                """
                INSERT INTO checkpoint_mirrors (
                    mirror_id, lab_id, job_id, lease_id, remote_path,
                    local_path, snapshot_path, manifest_sha256,
                    total_bytes, file_count, verified, synced_at, branch_id
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(mirror_id) DO UPDATE SET
                    verified = excluded.verified,
                    synced_at = excluded.synced_at,
                    branch_id = COALESCE(excluded.branch_id, checkpoint_mirrors.branch_id)
                """,
                (
                    record.mirror_id,
                    record.lab_id,
                    record.job_id,
                    record.lease_id,
                    record.remote_path,
                    record.local_path,
                    record.snapshot_path,
                    record.manifest_sha256,
                    record.total_bytes,
                    record.file_count,
                    int(record.verified),
                    _to_iso(record.synced_at),
                    record.branch_id,
                ),
            )
        return record

    def list_checkpoint_mirrors(
        self,
        *,
        job_id: str | None = None,
        branch_id: str | None = None,
        limit: int | None = None,
    ) -> list[CheckpointMirrorRecord]:
        """List checkpoint mirror sync records ordered chronologically."""
        clauses: list[str] = []
        params: list[Any] = []
        if job_id is not None:
            clauses.append("job_id = ?")
            params.append(job_id)
        if branch_id is not None:
            clauses.append("branch_id = ?")
            params.append(branch_id)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        limit_sql = ""
        if limit is not None:
            limit_sql = "LIMIT ?"
            params.append(limit)
        sql = f"""
            SELECT mirror_id, lab_id, job_id, lease_id, remote_path,
                   local_path, snapshot_path, manifest_sha256,
                   total_bytes, file_count, verified, synced_at, branch_id
            FROM checkpoint_mirrors
            {where_sql}
            ORDER BY synced_at ASC, mirror_id ASC
            {limit_sql}
        """
        with self._read_conn() as conn:
            rows = conn.execute(sql, tuple(params)).fetchall()
            return [self._row_to_mirror(r) for r in rows]

    def get_latest_checkpoint_mirror(self, job_id: str) -> CheckpointMirrorRecord | None:
        """Return the latest verified checkpoint mirror for `job_id`, or None."""
        with self._read_conn() as conn:
            row = conn.execute(
                """
                SELECT mirror_id, lab_id, job_id, lease_id, remote_path,
                       local_path, snapshot_path, manifest_sha256,
                       total_bytes, file_count, verified, synced_at, branch_id
                FROM checkpoint_mirrors
                WHERE job_id = ? AND verified = 1
                ORDER BY synced_at DESC, mirror_id DESC
                LIMIT 1
                """,
                (job_id,),
            ).fetchone()
            return self._row_to_mirror(row) if row is not None else None

    @staticmethod
    def _row_to_mirror(row: sqlite3.Row) -> CheckpointMirrorRecord:
        return CheckpointMirrorRecord(
            mirror_id=str(row["mirror_id"]),
            lab_id=str(row["lab_id"]),
            branch_id=str(row["branch_id"]) if row["branch_id"] is not None else None,
            job_id=str(row["job_id"]),
            lease_id=str(row["lease_id"]) if row["lease_id"] is not None else None,
            remote_path=str(row["remote_path"]),
            local_path=str(row["local_path"]),
            snapshot_path=str(row["snapshot_path"]),
            manifest_sha256=str(row["manifest_sha256"]),
            total_bytes=int(row["total_bytes"]),
            file_count=int(row["file_count"]),
            verified=bool(row["verified"]),
            synced_at=_parse_iso(str(row["synced_at"])),
        )

    # ------------------------------------------------------------------
    # Portfolio branches & round allocations
    # ------------------------------------------------------------------

    @staticmethod
    def _write_branch_row(conn: sqlite3.Connection, record: BranchRecord) -> None:
        record_json = canonical_json(record.model_dump(mode="json"))
        conn.execute(
            """
            INSERT INTO branches (
                branch_id, lab_id, display_name, architecture_family, hypothesis,
                color_slot, state, parent_branch_id, parent_commit, base_commit,
                head_commit, best_eval_id, created_round, pruned_round,
                prune_rationale, cumulative_cost, evals_used, round_budget_cap,
                round_eval_cap, created_at, updated_at, record_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(branch_id) DO UPDATE SET
                lab_id = excluded.lab_id,
                display_name = excluded.display_name,
                architecture_family = excluded.architecture_family,
                hypothesis = excluded.hypothesis,
                color_slot = excluded.color_slot,
                state = excluded.state,
                parent_branch_id = excluded.parent_branch_id,
                parent_commit = excluded.parent_commit,
                base_commit = excluded.base_commit,
                head_commit = excluded.head_commit,
                best_eval_id = excluded.best_eval_id,
                created_round = excluded.created_round,
                pruned_round = excluded.pruned_round,
                prune_rationale = excluded.prune_rationale,
                cumulative_cost = excluded.cumulative_cost,
                evals_used = excluded.evals_used,
                round_budget_cap = excluded.round_budget_cap,
                round_eval_cap = excluded.round_eval_cap,
                created_at = excluded.created_at,
                updated_at = excluded.updated_at,
                record_json = excluded.record_json
            """,
            (
                record.branch_id,
                record.lab_id,
                record.display_name,
                record.architecture_family,
                record.hypothesis,
                record.color_slot,
                record.state.value,
                record.parent_branch_id,
                record.parent_commit,
                record.base_commit,
                record.head_commit,
                record.best_eval_id,
                record.created_round,
                record.pruned_round,
                record.prune_rationale,
                record.cumulative_cost,
                record.evals_used,
                record.round_budget_cap,
                record.round_eval_cap,
                _to_iso(record.created_at),
                _to_iso(record.updated_at),
                record_json,
            ),
        )

    def upsert_branch(self, record: BranchRecord) -> None:
        """Insert or update a `BranchRecord` atomically."""
        with self._write_tx() as conn:
            self._write_branch_row(conn, record)

    def get_branch(self, branch_id: str) -> BranchRecord | None:
        """Return the `BranchRecord` for `branch_id`, or None."""
        with self._read_conn() as conn:
            row = conn.execute(
                "SELECT record_json FROM branches WHERE branch_id = ?",
                (branch_id,),
            ).fetchone()
            if row is None:
                return None
            return BranchRecord.model_validate_json(str(row["record_json"]))

    def list_branches(
        self,
        states: Sequence[BranchState] | None = None,
    ) -> list[BranchRecord]:
        """List portfolio branches ordered by `color_slot`, optionally filtered by `states`."""
        clauses: list[str] = []
        params: list[Any] = []
        if states is not None:
            if not states:
                return []
            placeholders = ",".join("?" for _ in states)
            clauses.append(f"state IN ({placeholders})")
            params.extend(s.value for s in states)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = (
            f"SELECT record_json FROM branches {where_sql} "
            "ORDER BY color_slot ASC, created_at ASC, branch_id ASC"
        )
        with self._read_conn() as conn:
            rows = conn.execute(sql, tuple(params)).fetchall()
            return [BranchRecord.model_validate_json(str(r["record_json"])) for r in rows]

    def update_branch_state(
        self,
        branch_id: str,
        state: BranchState,
        *,
        head_commit: str | _UnsetType | None = _UNSET,
        best_eval_id: int | _UnsetType | None = _UNSET,
        pruned_round: int | _UnsetType | None = _UNSET,
        prune_rationale: str | _UnsetType | None = _UNSET,
        round_budget_cap: float | _UnsetType | None = _UNSET,
        round_eval_cap: int | _UnsetType | None = _UNSET,
    ) -> BranchRecord:
        """Atomically update a branch's state and optional nullable fields."""
        with self._write_tx() as conn:
            row = conn.execute(
                "SELECT record_json FROM branches WHERE branch_id = ?",
                (branch_id,),
            ).fetchone()
            if row is None:
                raise KeyError(f"Unknown branch_id: {branch_id}")
            current = BranchRecord.model_validate_json(str(row["record_json"]))
            updates: dict[str, Any] = {
                "state": state,
                "updated_at": _utc_now(),
            }
            if not isinstance(head_commit, _UnsetType):
                updates["head_commit"] = head_commit
            if not isinstance(best_eval_id, _UnsetType):
                updates["best_eval_id"] = best_eval_id
            if not isinstance(pruned_round, _UnsetType):
                updates["pruned_round"] = pruned_round
            if not isinstance(prune_rationale, _UnsetType):
                updates["prune_rationale"] = prune_rationale
            if not isinstance(round_budget_cap, _UnsetType):
                updates["round_budget_cap"] = round_budget_cap
            if not isinstance(round_eval_cap, _UnsetType):
                updates["round_eval_cap"] = round_eval_cap

            updated = BranchRecord.model_validate(current.model_dump() | updates)
            self._write_branch_row(conn, updated)
            return updated

    def update_branch_head_commit(
        self,
        branch_id: str,
        head_commit: str,
        *,
        best_eval_id: int | _UnsetType | None = _UNSET,
    ) -> BranchRecord | None:
        """Atomically update `head_commit` (and optional `best_eval_id`) preserving `state`."""
        with self._write_tx() as conn:
            row = conn.execute(
                "SELECT record_json FROM branches WHERE branch_id = ?",
                (branch_id,),
            ).fetchone()
            if row is None:
                return None
            current = BranchRecord.model_validate_json(str(row["record_json"]))
            updates: dict[str, Any] = {
                "head_commit": head_commit,
                "updated_at": _utc_now(),
            }
            if not isinstance(best_eval_id, _UnsetType):
                updates["best_eval_id"] = best_eval_id
            updated = BranchRecord.model_validate(current.model_dump() | updates)
            self._write_branch_row(conn, updated)
            return updated

    def increment_branch_usage(
        self,
        branch_id: str,
        *,
        cost_delta: float = 0.0,
        eval_delta: int = 0,
    ) -> BranchRecord:
        """Atomically increment cumulative cost and evaluation count for `branch_id`."""
        if not math.isfinite(cost_delta) or cost_delta < 0.0:
            raise ValueError(f"cost_delta must be finite and >= 0, got {cost_delta}")
        if eval_delta < 0:
            raise ValueError(f"eval_delta must be >= 0, got {eval_delta}")
        with self._write_tx() as conn:
            row = conn.execute(
                "SELECT record_json FROM branches WHERE branch_id = ?",
                (branch_id,),
            ).fetchone()
            if row is None:
                raise KeyError(f"Unknown branch_id: {branch_id}")
            current = BranchRecord.model_validate_json(str(row["record_json"]))
            updated = BranchRecord.model_validate(
                current.model_dump()
                | {
                    "cumulative_cost": current.cumulative_cost + float(cost_delta),
                    "evals_used": current.evals_used + int(eval_delta),
                    "updated_at": _utc_now(),
                }
            )
            self._write_branch_row(conn, updated)
            return updated

    @staticmethod
    def _row_to_round_allocation(row: sqlite3.Row) -> RoundAllocation:
        return RoundAllocation(
            round_id=int(row["round_id"]),
            branch_id=str(row["branch_id"]),
            budget_cap=float(row["budget_cap"]),
            eval_cap=int(row["eval_cap"]),
            directives=str(row["directives"]),
            status=row["status"],
            cost_spent=float(row["cost_spent"]),
            evals_used=int(row["evals_used"]),
            started_at=(
                _parse_iso(str(row["started_at"])) if row["started_at"] is not None else None
            ),
            finished_at=(
                _parse_iso(str(row["finished_at"])) if row["finished_at"] is not None else None
            ),
        )

    def upsert_round_allocation(self, alloc: RoundAllocation) -> None:
        """Insert or update a per-round branch allocation row."""
        with self._write_tx() as conn:
            conn.execute(
                """
                INSERT INTO portfolio_rounds (
                    round_id, branch_id, budget_cap, eval_cap, directives,
                    status, cost_spent, evals_used, started_at, finished_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(round_id, branch_id) DO UPDATE SET
                    budget_cap = excluded.budget_cap,
                    eval_cap = excluded.eval_cap,
                    directives = excluded.directives,
                    status = excluded.status,
                    cost_spent = excluded.cost_spent,
                    evals_used = excluded.evals_used,
                    started_at = excluded.started_at,
                    finished_at = excluded.finished_at
                """,
                (
                    alloc.round_id,
                    alloc.branch_id,
                    alloc.budget_cap,
                    alloc.eval_cap,
                    alloc.directives,
                    alloc.status,
                    alloc.cost_spent,
                    alloc.evals_used,
                    _to_iso(alloc.started_at) if alloc.started_at is not None else None,
                    _to_iso(alloc.finished_at) if alloc.finished_at is not None else None,
                ),
            )

    def get_round_allocation(self, round_id: int, branch_id: str) -> RoundAllocation | None:
        """Fetch a single `(round_id, branch_id)` allocation, or None."""
        with self._read_conn() as conn:
            row = conn.execute(
                """
                SELECT round_id, branch_id, budget_cap, eval_cap, directives,
                       status, cost_spent, evals_used, started_at, finished_at
                FROM portfolio_rounds
                WHERE round_id = ? AND branch_id = ?
                """,
                (round_id, branch_id),
            ).fetchone()
            return self._row_to_round_allocation(row) if row is not None else None

    def list_round_allocations(
        self,
        round_id: int | None = None,
        branch_id: str | None = None,
    ) -> list[RoundAllocation]:
        """List round allocations optionally filtered by `round_id` and/or `branch_id`."""
        clauses: list[str] = []
        params: list[Any] = []
        if round_id is not None:
            clauses.append("round_id = ?")
            params.append(round_id)
        if branch_id is not None:
            clauses.append("branch_id = ?")
            params.append(branch_id)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"""
            SELECT round_id, branch_id, budget_cap, eval_cap, directives,
                   status, cost_spent, evals_used, started_at, finished_at
            FROM portfolio_rounds
            {where_sql}
            ORDER BY round_id ASC, branch_id ASC
        """
        with self._read_conn() as conn:
            rows = conn.execute(sql, tuple(params)).fetchall()
            return [self._row_to_round_allocation(r) for r in rows]

    def max_round_id(self) -> int:
        """Return the highest `round_id` recorded in `portfolio_rounds`, or `0` if empty."""
        with self._read_conn() as conn:
            row = conn.execute("SELECT COALESCE(MAX(round_id), 0) FROM portfolio_rounds").fetchone()
            return int(row[0]) if row is not None else 0

    def increment_round_usage(
        self,
        round_id: int,
        branch_id: str,
        *,
        cost_delta: float = 0.0,
        eval_delta: int = 0,
    ) -> RoundAllocation:
        """Atomically increment `cost_spent` and `evals_used` on a round allocation."""
        if not math.isfinite(cost_delta) or cost_delta < 0.0:
            raise ValueError(f"cost_delta must be finite and >= 0, got {cost_delta}")
        if eval_delta < 0:
            raise ValueError(f"eval_delta must be >= 0, got {eval_delta}")
        with self._write_tx() as conn:
            row = conn.execute(
                """
                SELECT round_id, branch_id, budget_cap, eval_cap, directives,
                       status, cost_spent, evals_used, started_at, finished_at
                FROM portfolio_rounds
                WHERE round_id = ? AND branch_id = ?
                """,
                (round_id, branch_id),
            ).fetchone()
            if row is None:
                raise KeyError(
                    f"Unknown round allocation: round_id={round_id}, branch_id={branch_id!r}"
                )
            current = self._row_to_round_allocation(row)
            updated = RoundAllocation.model_validate(
                current.model_dump()
                | {
                    "cost_spent": current.cost_spent + float(cost_delta),
                    "evals_used": current.evals_used + int(eval_delta),
                }
            )
            conn.execute(
                """
                UPDATE portfolio_rounds
                SET cost_spent = ?, evals_used = ?
                WHERE round_id = ? AND branch_id = ?
                """,
                (updated.cost_spent, updated.evals_used, round_id, branch_id),
            )
            return updated

    # ------------------------------------------------------------------
    # Behavioral diversity pairs & operator steering notes
    # ------------------------------------------------------------------

    def upsert_eval_diversity_pair(
        self,
        eval_a: int,
        eval_b: int,
        primary_metric: str,
        *,
        error_corr: float | None = None,
        blend_score: float | None = None,
        best_single_score: float | None = None,
        blend_gain: float | None = None,
        created_at: datetime | None = None,
    ) -> dict[str, Any]:
        """Insert or update a canonical (`eval_a < eval_b`) pairwise diversity record."""
        if isinstance(eval_a, bool) or not isinstance(eval_a, int) or eval_a < 1:
            raise ValueError(f"eval_a must be an int >= 1, got {eval_a!r}")
        if isinstance(eval_b, bool) or not isinstance(eval_b, int) or eval_b < 1:
            raise ValueError(f"eval_b must be an int >= 1, got {eval_b!r}")
        if eval_a == eval_b:
            raise ValueError(f"eval_a and eval_b must be distinct, got {eval_a}")
        if not isinstance(primary_metric, str) or not primary_metric.strip():
            raise ValueError(f"primary_metric must be non-empty, got {primary_metric!r}")
        metric_clean = primary_metric.strip()

        def _opt_finite(val: float | None, name: str) -> float | None:
            if val is None:
                return None
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                raise ValueError(f"{name} must be a finite number or None, got {val!r}")
            fval = float(val)
            if not math.isfinite(fval):
                raise ValueError(f"{name} must be finite, got {val!r}")
            return fval

        corr_val = _opt_finite(error_corr, "error_corr")
        blend_val = _opt_finite(blend_score, "blend_score")
        single_val = _opt_finite(best_single_score, "best_single_score")
        gain_val = _opt_finite(blend_gain, "blend_gain")

        canon_a, canon_b = (eval_a, eval_b) if eval_a < eval_b else (eval_b, eval_a)
        ts_iso = _to_iso(created_at if created_at is not None else _utc_now())
        with self._write_tx() as conn:
            conn.execute(
                """
                INSERT INTO eval_diversity_pairs (
                    eval_a, eval_b, primary_metric, error_corr,
                    blend_score, best_single_score, blend_gain, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(eval_a, eval_b, primary_metric) DO UPDATE SET
                    error_corr = COALESCE(excluded.error_corr, eval_diversity_pairs.error_corr),
                    blend_score = COALESCE(excluded.blend_score, eval_diversity_pairs.blend_score),
                    best_single_score = COALESCE(
                        excluded.best_single_score, eval_diversity_pairs.best_single_score
                    ),
                    blend_gain = COALESCE(excluded.blend_gain, eval_diversity_pairs.blend_gain),
                    created_at = excluded.created_at
                """,
                (
                    canon_a,
                    canon_b,
                    metric_clean,
                    corr_val,
                    blend_val,
                    single_val,
                    gain_val,
                    ts_iso,
                ),
            )
            row = conn.execute(
                """
                SELECT eval_a, eval_b, primary_metric, error_corr,
                       blend_score, best_single_score, blend_gain, created_at
                FROM eval_diversity_pairs
                WHERE eval_a = ? AND eval_b = ? AND primary_metric = ?
                """,
                (canon_a, canon_b, metric_clean),
            ).fetchone()
            assert row is not None
            return {
                "eval_a": int(row["eval_a"]),
                "eval_b": int(row["eval_b"]),
                "primary_metric": str(row["primary_metric"]),
                "error_corr": (
                    float(row["error_corr"]) if row["error_corr"] is not None else None
                ),
                "blend_score": (
                    float(row["blend_score"]) if row["blend_score"] is not None else None
                ),
                "best_single_score": (
                    float(row["best_single_score"])
                    if row["best_single_score"] is not None
                    else None
                ),
                "blend_gain": (
                    float(row["blend_gain"]) if row["blend_gain"] is not None else None
                ),
                "created_at": str(row["created_at"]),
            }

    def list_eval_diversity_pairs(
        self, primary_metric: str | None = None
    ) -> list[dict[str, Any]]:
        """List pairwise diversity rows ordered by `(eval_a, eval_b, primary_metric)`."""
        clauses: list[str] = []
        params: list[Any] = []
        if primary_metric is not None:
            clauses.append("primary_metric = ?")
            params.append(primary_metric)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"""
            SELECT eval_a, eval_b, primary_metric, error_corr,
                   blend_score, best_single_score, blend_gain, created_at
            FROM eval_diversity_pairs
            {where_sql}
            ORDER BY eval_a ASC, eval_b ASC, primary_metric ASC
        """
        with self._read_conn() as conn:
            rows = conn.execute(sql, tuple(params)).fetchall()
            return [
                {
                    "eval_a": int(r["eval_a"]),
                    "eval_b": int(r["eval_b"]),
                    "primary_metric": str(r["primary_metric"]),
                    "error_corr": (
                        float(r["error_corr"]) if r["error_corr"] is not None else None
                    ),
                    "blend_score": (
                        float(r["blend_score"]) if r["blend_score"] is not None else None
                    ),
                    "best_single_score": (
                        float(r["best_single_score"])
                        if r["best_single_score"] is not None
                        else None
                    ),
                    "blend_gain": (
                        float(r["blend_gain"]) if r["blend_gain"] is not None else None
                    ),
                    "created_at": str(r["created_at"]),
                }
                for r in rows
            ]

    @staticmethod
    def _row_to_steering_note(row: sqlite3.Row) -> SteeringNoteRecord:
        return SteeringNoteRecord(
            note_id=int(row["note_id"]),
            lab_id=str(row["lab_id"]),
            ledger_seq=int(row["ledger_seq"]) if row["ledger_seq"] is not None else None,
            author=str(row["author"]),
            target_branch=(
                str(row["target_branch"]) if row["target_branch"] is not None else None
            ),
            message=str(row["message"]),
            injected_round=(
                int(row["injected_round"]) if row["injected_round"] is not None else None
            ),
            injected_at=(
                _parse_iso(str(row["injected_at"]))
                if row["injected_at"] is not None
                else None
            ),
            created_at=_parse_iso(str(row["created_at"])),
        )

    def insert_steering_note(
        self,
        record: SteeringNoteRecord | None = None,
        *,
        lab_id: str = "",
        author: str = "operator",
        target_branch: str | None = None,
        message: str = "",
        ledger_seq: int | None = None,
        injected_round: int | None = None,
        injected_at: datetime | None = None,
        created_at: datetime | None = None,
    ) -> SteeringNoteRecord:
        """Insert an audited operator steering note and return it with assigned `note_id`."""
        if record is None:
            record = SteeringNoteRecord(
                lab_id=lab_id,
                ledger_seq=ledger_seq,
                author=author,
                target_branch=target_branch,
                message=message,
                injected_round=injected_round,
                injected_at=injected_at,
                created_at=created_at or _utc_now(),
            )
        with self._write_tx() as conn:
            if record.note_id is None:
                cur = conn.execute(
                    """
                    INSERT INTO steering_notes (
                        lab_id, ledger_seq, author, target_branch,
                        message, injected_round, injected_at, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        record.lab_id,
                        record.ledger_seq,
                        record.author,
                        record.target_branch,
                        record.message,
                        record.injected_round,
                        _to_iso(record.injected_at) if record.injected_at is not None else None,
                        _to_iso(record.created_at),
                    ),
                )
                assigned_id = int(cur.lastrowid or 0)
            else:
                assigned_id = record.note_id
                conn.execute(
                    """
                    INSERT INTO steering_notes (
                        note_id, lab_id, ledger_seq, author, target_branch,
                        message, injected_round, injected_at, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        assigned_id,
                        record.lab_id,
                        record.ledger_seq,
                        record.author,
                        record.target_branch,
                        record.message,
                        record.injected_round,
                        _to_iso(record.injected_at) if record.injected_at is not None else None,
                        _to_iso(record.created_at),
                    ),
                )
            return record.model_copy(update={"note_id": assigned_id})

    def update_steering_note_seq(self, note_id: int, seq: int) -> None:
        """Attach the committed ledger `seq` to an existing steering note."""
        if isinstance(note_id, bool) or not isinstance(note_id, int) or note_id < 1:
            raise ValueError(f"note_id must be an int >= 1, got {note_id!r}")
        if isinstance(seq, bool) or not isinstance(seq, int) or seq < 1:
            raise ValueError(f"seq must be an int >= 1, got {seq!r}")
        with self._write_tx() as conn:
            cur = conn.execute(
                "UPDATE steering_notes SET ledger_seq = ? WHERE note_id = ?",
                (seq, note_id),
            )
            if cur.rowcount == 0:
                raise KeyError(f"Unknown note_id: {note_id}")

    def list_steering_notes(self, *, uninjected_only: bool = False) -> list[SteeringNoteRecord]:
        """List steering notes ordered by `note_id`, optionally only uninjected ones."""
        where_sql = "WHERE injected_round IS NULL" if uninjected_only else ""
        sql = f"""
            SELECT note_id, lab_id, ledger_seq, author, target_branch,
                   message, injected_round, injected_at, created_at
            FROM steering_notes
            {where_sql}
            ORDER BY note_id ASC
        """
        with self._read_conn() as conn:
            rows = conn.execute(sql).fetchall()
            return [self._row_to_steering_note(r) for r in rows]

    def count_steering_notes(self, *, uninjected_only: bool = False) -> int:
        """Count persisted steering notes (optionally only uninjected ones)."""
        where_sql = "WHERE injected_round IS NULL" if uninjected_only else ""
        with self._read_conn() as conn:
            row = conn.execute(f"SELECT COUNT(*) FROM steering_notes {where_sql}").fetchone()
            return int(row[0]) if row is not None else 0

    def mark_steering_notes_injected(
        self, note_ids: Sequence[int], round_id: int
    ) -> None:
        """Mark `note_ids` as injected at Coordinator barrier `round_id`."""
        if isinstance(round_id, bool) or not isinstance(round_id, int) or round_id < 0:
            raise ValueError(f"round_id must be an int >= 0, got {round_id!r}")
        clean_ids: list[int] = []
        for nid in note_ids:
            if isinstance(nid, bool) or not isinstance(nid, int) or nid < 1:
                raise ValueError(f"note_ids entries must be ints >= 1, got {nid!r}")
            if nid not in clean_ids:
                clean_ids.append(nid)
        if not clean_ids:
            return
        placeholders = ",".join("?" for _ in clean_ids)
        now_iso = _to_iso(_utc_now())
        with self._write_tx() as conn:
            conn.execute(
                f"""
                UPDATE steering_notes
                SET injected_round = ?, injected_at = ?
                WHERE note_id IN ({placeholders}) AND injected_round IS NULL
                """,
                (round_id, now_iso, *clean_ids),
            )


class GlobalLeaseDB(_BaseSqliteStore):
    """Shared cross-lab `~/.weave/global_leases.db` coordinator with `BEGIN IMMEDIATE` locks."""

    _SCHEMA_STATEMENTS: tuple[str, ...] = (
        """
        CREATE TABLE IF NOT EXISTS leases (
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
            record_json TEXT NOT NULL,
            branch_id TEXT
        )
        """,
        "CREATE INDEX IF NOT EXISTS idx_leases_lab_state ON leases(lab_id, state)",
        """
        CREATE INDEX IF NOT EXISTS idx_leases_state_activity
            ON leases(state, last_activity_at)
        """,
    )

    _POST_MIGRATION_INDEXES: tuple[str, ...] = (
        """
        CREATE INDEX IF NOT EXISTS idx_leases_lab_branch_state
            ON leases(lab_id, branch_id, state)
        """,
    )

    def _create_schema(self, conn: sqlite3.Connection) -> None:
        for stmt in self._SCHEMA_STATEMENTS:
            conn.execute(stmt)
        _ensure_column(conn, "leases", "branch_id", "TEXT")
        for idx_stmt in self._POST_MIGRATION_INDEXES:
            conn.execute(idx_stmt)

    @staticmethod
    def _committed_budget_sql(
        lab_id: str | None = None,
        branch_id: str | _UnsetType | None = _UNSET,
    ) -> tuple[str, tuple[Any, ...]]:
        live_list = ",".join(f"'{s.value}'" for s in sorted(_LIVE_LEASE_STATES, key=str))
        clauses: list[str] = []
        params: list[Any] = []
        if lab_id is not None:
            clauses.append("lab_id = ?")
            params.append(lab_id)
        if not isinstance(branch_id, _UnsetType):
            if branch_id is None:
                clauses.append("branch_id IS NULL")
            else:
                clauses.append("branch_id = ?")
                params.append(branch_id)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"""
            SELECT COALESCE(SUM(
                CASE
                    WHEN state IN ({live_list}) THEN MAX(max_budget, estimated_cost)
                    ELSE estimated_cost
                END
            ), 0.0)
            FROM leases
            {where}
        """
        return sql, tuple(params)

    def insert_lease(
        self,
        lease: LeaseRecord,
        *,
        lab_budget_cap: float | None = None,
        global_budget_cap: float | None = None,
        max_concurrent_leases: int | None = None,
        ephemeral_eval_headroom: int = 0,
    ) -> LeaseRecord:
        """Atomically insert a write-ahead lease inside `BEGIN IMMEDIATE` enforcing ceilings."""
        if ephemeral_eval_headroom < 0:
            raise ValueError(
                f"ephemeral_eval_headroom must be >= 0, got {ephemeral_eval_headroom}"
            )
        with self._write_tx() as conn:
            existing_row = conn.execute(
                "SELECT record_json FROM leases WHERE idempotency_key = ?",
                (lease.idempotency_key,),
            ).fetchone()
            if existing_row is not None:
                existing = LeaseRecord.model_validate_json(str(existing_row["record_json"]))
                if (
                    existing.lab_id != lease.lab_id
                    or existing.branch_id != lease.branch_id
                    or existing.backend != lease.backend
                    or normalize_gpu_shape(existing.gpu_shape)
                    != normalize_gpu_shape(lease.gpu_shape)
                ):
                    raise LeaseConflictError(
                        f"Idempotency key {lease.idempotency_key!r} conflicts with existing lease "
                        f"{existing.lease_id}"
                    )
                return existing

            if max_concurrent_leases is not None:
                live_list = ",".join(f"'{s.value}'" for s in sorted(_LIVE_LEASE_STATES, key=str))
                warm_row = conn.execute(
                    f"""
                    SELECT COUNT(*) FROM leases
                    WHERE state IN ({live_list}) AND lab_id = ?
                      AND COALESCE(json_extract(metadata_json, '$.ephemeral_eval_vm'), 0) != 1
                    """,
                    (lease.lab_id,),
                ).fetchone()
                ephemeral_row = conn.execute(
                    f"""
                    SELECT COUNT(*) FROM leases
                    WHERE state IN ({live_list}) AND lab_id = ?
                      AND COALESCE(json_extract(metadata_json, '$.ephemeral_eval_vm'), 0) = 1
                    """,
                    (lease.lab_id,),
                ).fetchone()
                warm_live_count = int(warm_row[0]) if warm_row is not None else 0
                ephemeral_live_count = int(ephemeral_row[0]) if ephemeral_row is not None else 0
                is_ephemeral_eval = bool(lease.metadata.get("ephemeral_eval_vm"))
                if ephemeral_eval_headroom > 0:
                    if is_ephemeral_eval:
                        if ephemeral_live_count >= ephemeral_eval_headroom:
                            raise LeaseConflictError(
                                f"Concurrent live lease limit ({max_concurrent_leases} + "
                                f"{ephemeral_eval_headroom} ephemeral eval headroom) reached "
                                f"for lab {lease.lab_id!r}"
                            )
                    elif warm_live_count >= max_concurrent_leases:
                        raise LeaseConflictError(
                            f"Concurrent live lease limit ({max_concurrent_leases}) reached "
                            f"for lab {lease.lab_id!r}"
                        )
                elif warm_live_count + ephemeral_live_count >= max_concurrent_leases:
                    raise LeaseConflictError(
                        f"Concurrent live lease limit ({max_concurrent_leases}) reached "
                        f"for lab {lease.lab_id!r}"
                    )

            lease_cost = (
                max(lease.max_budget, lease.estimated_cost)
                if lease.state in _LIVE_LEASE_STATES
                else lease.estimated_cost
            )
            if lab_budget_cap is not None:
                lab_sql, lab_params = self._committed_budget_sql(lab_id=lease.lab_id)
                lab_committed_row = conn.execute(lab_sql, lab_params).fetchone()
                lab_committed = (
                    float(lab_committed_row[0]) if lab_committed_row is not None else 0.0
                )
                if lab_committed + lease_cost > lab_budget_cap + 1e-12:
                    raise BudgetExceededError(
                        f"Lab budget exhausted for {lease.lab_id!r}: "
                        f"committed={lab_committed:.4f} + "
                        f"requested={lease_cost:.4f} > cap={lab_budget_cap:.4f}"
                    )

            if global_budget_cap is not None:
                sql, params = self._committed_budget_sql()
                committed_row = conn.execute(sql, params).fetchone()
                committed = float(committed_row[0]) if committed_row is not None else 0.0
                if committed + lease_cost > global_budget_cap + 1e-12:
                    raise BudgetExceededError(
                        f"Global budget exhausted: committed={committed:.4f} + "
                        f"requested={lease_cost:.4f} > cap={global_budget_cap:.4f}"
                    )

            record_json = canonical_json(lease.model_dump(mode="json"))
            metadata_json = canonical_json(lease.metadata)
            conn.execute(
                """
                INSERT INTO leases (
                    lease_id, lab_id, idempotency_key, backend, gpu_shape,
                    state, worker_ref, hard_ttl_s, idle_reap_s, max_budget,
                    estimated_cost, burn_rate_per_hr, dataset_sha256,
                    created_at, last_activity_at, terminated_at,
                    metadata_json, record_json, branch_id
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    lease.lease_id,
                    lease.lab_id,
                    lease.idempotency_key,
                    lease.backend,
                    lease.gpu_shape,
                    lease.state.value,
                    lease.worker_ref,
                    lease.hard_ttl_s,
                    lease.idle_reap_s,
                    lease.max_budget,
                    lease.estimated_cost,
                    lease.burn_rate_per_hr,
                    lease.dataset_sha256,
                    _to_iso(lease.created_at),
                    _to_iso(lease.last_activity_at),
                    _to_iso(lease.terminated_at) if lease.terminated_at is not None else None,
                    metadata_json,
                    record_json,
                    lease.branch_id,
                ),
            )
            return lease

    def transition_lease(
        self,
        lease_id: str,
        new_state: LeaseState,
        *,
        worker_ref: Any = _UNSET,
        gpu_shape: Any = _UNSET,
        estimated_cost: Any = _UNSET,
        burn_rate_per_hr: Any = _UNSET,
        dataset_sha256: Any = _UNSET,
        metadata_update: dict[str, Any] | None = None,
        created_at: Any = _UNSET,
        terminated_at: Any = _UNSET,
        last_activity_at: datetime | None = None,
    ) -> LeaseRecord:
        """Atomically validate and apply a lease state transition."""
        with self._write_tx() as conn:
            row = conn.execute(
                "SELECT record_json FROM leases WHERE lease_id = ?",
                (lease_id,),
            ).fetchone()
            if row is None:
                raise KeyError(f"Unknown lease_id: {lease_id}")
            current = LeaseRecord.model_validate_json(str(row["record_json"]))
            if current.state != new_state:
                allowed = _ALLOWED_LEASE_TRANSITIONS[current.state]
                if new_state not in allowed:
                    raise InvalidLeaseTransitionError(
                        f"Illegal lease transition for {lease_id}: "
                        f"{current.state.value} -> {new_state.value}"
                    )

            updates: dict[str, Any] = {"state": new_state}
            if worker_ref is not _UNSET:
                updates["worker_ref"] = worker_ref
            if gpu_shape is not _UNSET:
                updates["gpu_shape"] = gpu_shape
            if estimated_cost is not _UNSET and estimated_cost is not None:
                updates["estimated_cost"] = max(
                    float(current.estimated_cost), float(estimated_cost)
                )
            if burn_rate_per_hr is not _UNSET:
                updates["burn_rate_per_hr"] = burn_rate_per_hr
            if dataset_sha256 is not _UNSET:
                updates["dataset_sha256"] = dataset_sha256
            if metadata_update:
                merged_meta = dict(current.metadata)
                merged_meta.update(metadata_update)
                updates["metadata"] = merged_meta
            if created_at is not _UNSET and created_at is not None:
                updates["created_at"] = _normalize_utc(created_at)
            if last_activity_at is not None:
                updates["last_activity_at"] = _normalize_utc(last_activity_at)
            elif new_state in {LeaseState.ACTIVE, LeaseState.IDLE}:
                updates["last_activity_at"] = _utc_now()
            if terminated_at is not _UNSET:
                updates["terminated_at"] = terminated_at
            elif new_state in _TERMINAL_LEASE_STATES and current.terminated_at is None:
                updates["terminated_at"] = _utc_now()

            updated = current.model_copy(update=updates)
            self._persist_updated_lease(conn, updated)
            return updated

    def touch_activity(
        self,
        lease_id: str,
        *,
        estimated_cost: float | None = None,
        at: datetime | None = None,
    ) -> LeaseRecord:
        """Update `last_activity_at` (and optionally `estimated_cost`) on a live lease."""
        with self._write_tx() as conn:
            row = conn.execute(
                "SELECT record_json FROM leases WHERE lease_id = ?",
                (lease_id,),
            ).fetchone()
            if row is None:
                raise KeyError(f"Unknown lease_id: {lease_id}")
            current = LeaseRecord.model_validate_json(str(row["record_json"]))
            if current.state not in _LIVE_LEASE_STATES:
                return current
            updates: dict[str, Any] = {
                "last_activity_at": _normalize_utc(at) if at is not None else _utc_now()
            }
            if estimated_cost is not None:
                updates["estimated_cost"] = max(
                    float(current.estimated_cost), float(estimated_cost)
                )
            updated = current.model_copy(update=updates)
            self._persist_updated_lease(conn, updated)
            return updated

    def shrink_idle_lease_budget(
        self,
        lease_id: str,
        *,
        new_max_budget: float,
    ) -> LeaseRecord:
        """Atomically shrink `max_budget` on an `IDLE` lease inside `BEGIN IMMEDIATE`."""
        if (
            isinstance(new_max_budget, bool)
            or not isinstance(new_max_budget, (int, float))
            or not math.isfinite(float(new_max_budget))
            or float(new_max_budget) < 0.0
        ):
            raise ValueError(
                f"new_max_budget must be finite and >= 0, got {new_max_budget!r}"
            )
        target_budget = float(new_max_budget)
        with self._write_tx() as conn:
            row = conn.execute(
                "SELECT record_json FROM leases WHERE lease_id = ?",
                (lease_id,),
            ).fetchone()
            if row is None:
                raise KeyError(f"Unknown lease_id: {lease_id}")
            current = LeaseRecord.model_validate_json(str(row["record_json"]))
            if current.state != LeaseState.IDLE:
                raise InvalidLeaseTransitionError(
                    f"Cannot shrink max_budget on non-IDLE lease {lease_id} "
                    f"(state={current.state.value})"
                )
            if target_budget < float(current.estimated_cost) - 1e-12:
                raise ValueError(
                    f"new_max_budget ({target_budget:.4f}) cannot be less than "
                    f"estimated_cost ({current.estimated_cost:.4f})"
                )
            clamped_budget = min(
                float(current.max_budget),
                max(float(current.estimated_cost), target_budget),
            )
            updated = current.model_copy(update={"max_budget": clamped_budget})
            self._persist_updated_lease(conn, updated)
            return updated

    def update_lease_max_budget(
        self,
        lease_id: str,
        *,
        new_max_budget: float,
    ) -> LeaseRecord:
        """Atomically tighten `max_budget` on a live (`ACTIVE`/`IDLE`) lease."""
        if (
            isinstance(new_max_budget, bool)
            or not isinstance(new_max_budget, (int, float))
            or not math.isfinite(float(new_max_budget))
            or float(new_max_budget) < 0.0
        ):
            raise ValueError(
                f"new_max_budget must be finite and >= 0, got {new_max_budget!r}"
            )
        target_budget = float(new_max_budget)
        with self._write_tx() as conn:
            row = conn.execute(
                "SELECT record_json FROM leases WHERE lease_id = ?",
                (lease_id,),
            ).fetchone()
            if row is None:
                raise KeyError(f"Unknown lease_id: {lease_id}")
            current = LeaseRecord.model_validate_json(str(row["record_json"]))
            if current.state not in _LIVE_LEASE_STATES:
                return current
            if target_budget < float(current.estimated_cost) - 1e-12:
                target_budget = float(current.estimated_cost)
            clamped_budget = min(
                float(current.max_budget),
                max(float(current.estimated_cost), target_budget),
            )
            if abs(clamped_budget - float(current.max_budget)) <= 1e-12:
                return current
            updated = current.model_copy(update={"max_budget": clamped_budget})
            self._persist_updated_lease(conn, updated)
            return updated

    @staticmethod
    def _persist_updated_lease(conn: sqlite3.Connection, updated: LeaseRecord) -> None:
        conn.execute(
            """
            UPDATE leases SET
                state = ?,
                gpu_shape = ?,
                worker_ref = ?,
                max_budget = ?,
                estimated_cost = ?,
                burn_rate_per_hr = ?,
                dataset_sha256 = ?,
                created_at = ?,
                last_activity_at = ?,
                terminated_at = ?,
                metadata_json = ?,
                record_json = ?
            WHERE lease_id = ?
            """,
            (
                updated.state.value,
                updated.gpu_shape,
                updated.worker_ref,
                updated.max_budget,
                updated.estimated_cost,
                updated.burn_rate_per_hr,
                updated.dataset_sha256,
                _to_iso(updated.created_at),
                _to_iso(updated.last_activity_at),
                _to_iso(updated.terminated_at) if updated.terminated_at is not None else None,
                canonical_json(updated.metadata),
                canonical_json(updated.model_dump(mode="json")),
                updated.lease_id,
            ),
        )

    def get_lease(self, lease_id: str) -> LeaseRecord | None:
        """Retrieve a lease by `lease_id`."""
        with self._read_conn() as conn:
            row = conn.execute(
                "SELECT record_json FROM leases WHERE lease_id = ?",
                (lease_id,),
            ).fetchone()
            return LeaseRecord.model_validate_json(str(row["record_json"])) if row else None

    def get_lease_by_idempotency_key(self, idempotency_key: str) -> LeaseRecord | None:
        """Retrieve a lease by `idempotency_key`."""
        with self._read_conn() as conn:
            row = conn.execute(
                "SELECT record_json FROM leases WHERE idempotency_key = ?",
                (idempotency_key,),
            ).fetchone()
            return LeaseRecord.model_validate_json(str(row["record_json"])) if row else None

    def list_leases(
        self,
        *,
        lab_id: str | None = None,
        branch_id: str | _UnsetType | None = _UNSET,
        states: Sequence[LeaseState] | None = None,
        backend: str | None = None,
    ) -> list[LeaseRecord]:
        """List leases filtered optionally by `lab_id`, `branch_id`, `states`, and `backend`.

        Pass `branch_id=None` to match only single-branch (`branch_id IS NULL`) leases,
        a string to match one branch, or omit it (`_UNSET`) for all branches.
        """
        clauses: list[str] = []
        params: list[Any] = []
        if lab_id is not None:
            clauses.append("lab_id = ?")
            params.append(lab_id)
        if not isinstance(branch_id, _UnsetType):
            if branch_id is None:
                clauses.append("branch_id IS NULL")
            else:
                clauses.append("branch_id = ?")
                params.append(branch_id)
        if states is not None:
            if not states:
                return []
            placeholders = ",".join("?" for _ in states)
            clauses.append(f"state IN ({placeholders})")
            params.extend(s.value for s in states)
        if backend is not None:
            clauses.append("backend = ?")
            params.append(backend)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT record_json FROM leases {where_sql} ORDER BY created_at ASC, lease_id ASC"
        with self._read_conn() as conn:
            rows = conn.execute(sql, tuple(params)).fetchall()
            return [LeaseRecord.model_validate_json(str(r["record_json"])) for r in rows]

    def list_live_leases(
        self,
        *,
        lab_id: str | None = None,
        branch_id: str | _UnsetType | None = _UNSET,
    ) -> list[LeaseRecord]:
        """Return all non-terminal leases (`PROVISIONING`, `ACTIVE`, `IDLE`, `TERMINATING`)."""
        return self.list_leases(
            lab_id=lab_id,
            branch_id=branch_id,
            states=tuple(_LIVE_LEASE_STATES),
        )

    def cross_lab_estimated_cost(self, *, lab_id: str | None = None) -> float:
        """Sum actual `estimated_cost` across all labs or a single `lab_id`."""
        with self._read_conn() as conn:
            if lab_id is None:
                row = conn.execute(
                    "SELECT COALESCE(SUM(estimated_cost), 0.0) FROM leases"
                ).fetchone()
            else:
                row = conn.execute(
                    "SELECT COALESCE(SUM(estimated_cost), 0.0) FROM leases WHERE lab_id = ?",
                    (lab_id,),
                ).fetchone()
            return float(row[0]) if row is not None else 0.0

    def cross_lab_committed_budget(self, *, lab_id: str | None = None) -> float:
        """Sum live reserved ceilings plus terminal actual `estimated_cost` across labs."""
        sql, params = self._committed_budget_sql(lab_id=lab_id)
        with self._read_conn() as conn:
            row = conn.execute(sql, params).fetchone()
            return float(row[0]) if row is not None else 0.0

    def branch_committed_budget(self, lab_id: str, branch_id: str) -> float:
        """Sum live `max(estimated_cost, max_budget)` + terminal `estimated_cost` for one branch."""
        sql, params = self._committed_budget_sql(lab_id=lab_id, branch_id=branch_id)
        with self._read_conn() as conn:
            row = conn.execute(sql, params).fetchone()
            return float(row[0]) if row is not None else 0.0

    def cross_lab_budget_by_lab(self) -> dict[str, float]:
        """Return cumulative `estimated_cost` grouped by `lab_id`."""
        with self._read_conn() as conn:
            rows = conn.execute(
                """
                SELECT lab_id, COALESCE(SUM(estimated_cost), 0.0) AS total_cost
                FROM leases
                GROUP BY lab_id
                ORDER BY lab_id ASC
                """
            ).fetchall()
            return {str(r["lab_id"]): float(r["total_cost"]) for r in rows}

    def find_reapable_leases(
        self,
        *,
        now: datetime | None = None,
        lab_id: str | None = None,
    ) -> list[LeaseRecord]:
        """Return live leases exceeding `hard_ttl_s` or `IDLE` leases exceeding `idle_reap_s`."""
        ref_now = _normalize_utc(now) if now is not None else _utc_now()
        live = self.list_live_leases(lab_id=lab_id)
        reapable: list[LeaseRecord] = []
        for lease in live:
            age_s = (ref_now - _normalize_utc(lease.created_at)).total_seconds()
            idle_s = (ref_now - _normalize_utc(lease.last_activity_at)).total_seconds()
            if (lease.state != LeaseState.PROVISIONING and age_s >= lease.hard_ttl_s) or (
                lease.state == LeaseState.IDLE and idle_s >= lease.idle_reap_s
            ):
                reapable.append(lease)
        return reapable


__all__ = [
    "BudgetExceededError",
    "EgressAuditRecord",
    "GlobalLeaseDB",
    "InvalidLeaseTransitionError",
    "LabDB",
    "LeaseConflictError",
]
