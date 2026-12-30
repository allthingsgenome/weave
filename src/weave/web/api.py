"""Multi-lab discovery, read-only Zone 1 REST queries, control actions, and SSE streaming."""

from __future__ import annotations

import ast
import asyncio
import contextlib
import json
import math
import os
import re
import sqlite3
import stat
import threading
import time
from collections import Counter
from collections.abc import AsyncGenerator, Iterator, Mapping, Sequence
from datetime import UTC, datetime, timedelta
from functools import lru_cache
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from weave.connectors.base import ComputeConnector
from weave.connectors.registry import get_connector
from weave.lab.db import EgressAuditRecord, GlobalLeaseDB
from weave.lab.distill import load_teacher_manifest
from weave.lab.ensemble import EnsembleSpec, load_ensemble_spec
from weave.lab.leases import LeaseManager
from weave.lab.ledger import GENESIS_HASH, compute_entry_hash
from weave.lab.pareto import compute_pareto_frontier
from weave.lab.portfolio import build_portfolio_diversity
from weave.lab.scorecard import build_portfolio_scorecard
from weave.paths import (
    LabPaths,
    PathContainmentError,
    SymlinkViolationError,
    assert_contained_within,
    validate_branch_id,
)
from weave.sandbox import ApptainerSandbox, BwrapSandbox
from weave.types import (
    PORTFOLIO_PALETTE,
    BranchRecord,
    BranchState,
    CampaignPolicy,
    CapacityWaitStatus,
    CheckpointMirrorRecord,
    DecisionRecord,
    EvalReceipt,
    ExplorationMode,
    FeedbackMode,
    IsolationTier,
    LeaseRecord,
    LeaseState,
    LedgerEntry,
    RoundAllocation,
    SteeringNoteRecord,
    TurnEvent,
    branch_color_hex,
    compute_live_lease_accrual,
    has_limit_violation,
    index_decisions_by_eval,
)

_LAB_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_CONTROL_CONNECT_TIMEOUT_S = 0.5
_CONTROL_PING_TIMEOUT_S = 0.5
_CONTROL_STOP_TIMEOUT_S = 5.0
_CONTROL_REAP_TIMEOUT_S = 60.0
_CONTROL_STREAM_LIMIT = 16 * 1024 * 1024
_MAX_STEER_AUTHOR_CHARS = 64
_MAX_STEER_REASON_CHARS = 512
_MAX_STEER_BRANCH_CHARS = 64
_MAX_STEER_BUDGET = 1_000_000.0
_MAX_STEER_EVALS = 100_000
_MAX_LIVE_JOB_JSON_BYTES = 256 * 1024
_MAX_LIVE_JOB_LOG_READ_BYTES = 2 * 1024 * 1024
_CAPACITY_WAIT_FILENAME = "capacity_wait.json"


class InvalidLabIdError(ValueError):
    """Raised when a requested `lab_id` fails strict safe identifier validation."""


class LabNotFoundError(FileNotFoundError):
    """Raised when a validated `lab_id` does not exist under `labs_root`."""


class EvalNotFoundError(FileNotFoundError):
    """Raised when a requested `eval_id` does not exist in the target lab."""


class SteerValidationError(ValueError):
    """Raised when a steering request fails payload or monotonicity validation."""


class LabOfflineError(RuntimeError):
    """Raised when a live control action targets an offline `LabDaemon`."""


def validate_lab_id(lab_id: str) -> str:
    """Validate `lab_id` against `^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$`, rejecting `.` and `..`."""
    if lab_id in {".", ".."} or not _LAB_ID_RE.fullmatch(lab_id):
        raise InvalidLabIdError(
            f"Invalid lab_id {lab_id!r}: must match {_LAB_ID_RE.pattern} and not be '.' or '..'"
        )
    return lab_id


def _looks_like_lab_dir(path: Path) -> bool:
    if os.path.islink(path) or not path.is_dir():
        return False
    return (path / "policy.json").is_file() or (path / "lab.db").is_file()


def resolve_labs_layout(labs_root: Path) -> tuple[Path, Path]:
    """Resolve `(weave_home, labs_dir)` whether given `~/.weave` or `~/.weave/labs`."""
    root = labs_root.expanduser().resolve()
    labs_sub = root / "labs"
    if labs_sub.is_dir() and not os.path.islink(labs_sub):
        return root, labs_sub
    if root.name == "labs":
        return root.parent, root
    if root.is_dir() and not os.path.islink(root):
        try:
            has_direct_lab = any(_looks_like_lab_dir(child) for child in root.iterdir())
        except OSError:
            has_direct_lab = False
        if has_direct_lab:
            weave_home = root.parent if (root.parent / "global_leases.db").is_file() else root
            return weave_home, root
    return root, labs_sub


def _ro_persisted_worktree_dir(lab_home: Path) -> Path | None:
    """Restore persisted `worktree_dir` from `lab.db` (`campaign_meta`) with symlink checks."""
    db_path = lab_home / "lab.db"
    if os.path.islink(db_path) or not db_path.is_file():
        return None
    conn = _open_ro_sqlite(db_path)
    if conn is None:
        return None
    try:
        tables = _ro_table_names(conn)
        raw_wt = _ro_get_meta(conn, tables, "worktree_dir")
    finally:
        conn.close()
    if not isinstance(raw_wt, str) or not raw_wt.strip():
        return None
    cand = Path(raw_wt.strip()).expanduser()
    if any(os.path.islink(p) for p in (cand, *cand.parents)):
        raise SymlinkViolationError(f"Symlink disallowed in persisted worktree_dir: {cand}")
    return cand


def discover_lab_paths(labs_root: Path) -> list[LabPaths]:
    """Discover all valid labs under `labs_root` in sorted `lab_id` order."""
    weave_home, labs_dir = resolve_labs_layout(labs_root)
    if os.path.islink(labs_dir) or not labs_dir.is_dir():
        return []

    discovered: list[LabPaths] = []
    for child in sorted(labs_dir.iterdir(), key=lambda p: p.name):
        if os.path.islink(child) or not child.is_dir():
            continue
        if child.name in {".", ".."} or not _LAB_ID_RE.fullmatch(child.name):
            continue
        if not _looks_like_lab_dir(child):
            continue
        try:
            contained = assert_contained_within(child, labs_dir)
            persisted_wt = _ro_persisted_worktree_dir(contained)
            discovered.append(LabPaths(contained, weave_home=weave_home, worktree_dir=persisted_wt))
        except (PathContainmentError, SymlinkViolationError, ValueError):
            continue
    return discovered


def resolve_lab_paths(labs_root: Path, lab_id: str) -> LabPaths:
    """Resolve and validate `LabPaths` for one `lab_id`, failing closed on traversal/missing."""
    safe_id = validate_lab_id(lab_id)
    weave_home, labs_dir = resolve_labs_layout(labs_root)
    candidate = labs_dir / safe_id
    if os.path.islink(candidate):
        raise InvalidLabIdError(f"Symlinked lab directory disallowed: {safe_id!r}")
    try:
        contained = assert_contained_within(candidate, labs_dir)
    except PathContainmentError as exc:
        raise InvalidLabIdError(str(exc)) from exc
    if _looks_like_lab_dir(contained):
        persisted_wt = _ro_persisted_worktree_dir(contained)
        return LabPaths(contained, weave_home=weave_home, worktree_dir=persisted_wt)

    # Fall back to matching `policy.lab_id` across safe discovered lab directories under
    # `labs_dir` when a lab directory's basename differs from `policy.lab_id`.
    for discovered in discover_lab_paths(labs_root):
        policy = _load_display_policy(discovered)
        if policy is not None and policy.lab_id == safe_id:
            return discovered

    raise LabNotFoundError(f"Lab {safe_id!r} not found under {labs_dir}")


def _select_best_receipt(
    receipts: Sequence[EvalReceipt],
    *,
    primary_metric: str,
    higher_is_better: bool,
) -> EvalReceipt | None:
    best: EvalReceipt | None = None
    best_score: float | None = None
    for rec in receipts:
        if rec.primary_metric != primary_metric:
            continue
        if has_limit_violation(rec.audit_flags):
            continue
        score = rec.primary_score
        if score is None or not math.isfinite(score):
            continue
        if best is None or best_score is None:
            best = rec
            best_score = score
            continue
        if (higher_is_better and score > best_score) or (
            not higher_is_better and score < best_score
        ):
            best = rec
            best_score = score
    return best


def _load_display_policy(paths: LabPaths) -> CampaignPolicy | None:
    pol_path = paths.policy_path
    if os.path.islink(pol_path) or not pol_path.is_file():
        return None
    try:
        return CampaignPolicy.model_validate_json(pol_path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _open_ro_sqlite(
    db_path: Path,
    *,
    check_same_thread: bool = True,
) -> sqlite3.Connection | None:
    """Open SQLite strictly read-only, falling back to `immutable=1` on read-only dirs."""
    if os.path.islink(db_path) or not db_path.is_file():
        return None
    resolved = db_path.resolve()
    ro_uri = f"{resolved.as_uri()}?mode=ro"
    connect_kwargs: dict[str, Any] = {
        "uri": True,
        "timeout": 2.0,
        "check_same_thread": check_same_thread,
    }
    if not check_same_thread:
        connect_kwargs["isolation_level"] = None
    for attempt in range(3):
        conn: sqlite3.Connection | None = None
        try:
            conn = sqlite3.connect(ro_uri, **connect_kwargs)
            conn.row_factory = sqlite3.Row
            with contextlib.suppress(sqlite3.OperationalError):
                conn.execute("PRAGMA query_only = ON;")
            # Probe readability: WAL-mode DBs in a read-only (0o555) directory fail here
            # when SQLite cannot create/mmap `-shm`; fall back to `immutable=1`.
            conn.execute("SELECT 1 FROM sqlite_master LIMIT 1").fetchone()
            return conn
        except sqlite3.OperationalError as exc:
            if conn is not None:
                conn.close()
            err_lower = str(exc).lower()
            if "locked" in err_lower or "busy" in err_lower:
                if attempt < 2:
                    time.sleep(0.05)
                    continue
                return None
            imm_uri = f"{resolved.as_uri()}?mode=ro&immutable=1"
            imm_conn: sqlite3.Connection | None = None
            try:
                imm_conn = sqlite3.connect(imm_uri, **connect_kwargs)
                imm_conn.row_factory = sqlite3.Row
                with contextlib.suppress(sqlite3.OperationalError):
                    imm_conn.execute("PRAGMA query_only = ON;")
                imm_conn.execute("SELECT 1 FROM sqlite_master LIMIT 1").fetchone()
                return imm_conn
            except sqlite3.Error:
                if imm_conn is not None:
                    imm_conn.close()
                return None
        except sqlite3.Error:
            if conn is not None:
                conn.close()
            return None
    return None


def _ro_table_names(conn: sqlite3.Connection) -> set[str]:
    with contextlib.suppress(sqlite3.Error):
        rows = conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'").fetchall()
        return {str(r["name"]) for r in rows}
    return set()


def _ro_table_columns(conn: sqlite3.Connection, table: str) -> set[str]:
    with contextlib.suppress(sqlite3.Error):
        rows = conn.execute(f"PRAGMA table_info({table})").fetchall()
        return {str(r["name"]) for r in rows}
    return set()


def _ro_get_meta(conn: sqlite3.Connection, tables: set[str], key: str) -> Any:
    if "campaign_meta" not in tables:
        return None
    with contextlib.suppress(sqlite3.Error):
        row = conn.execute(
            "SELECT value_json FROM campaign_meta WHERE key = ?",
            (key,),
        ).fetchone()
        if row is not None:
            return _safe_json_loads(str(row["value_json"]))
    return None


def _ro_list_evals(
    conn: sqlite3.Connection,
    tables: set[str],
    *,
    after_eval_id: int | None = None,
) -> list[EvalReceipt]:
    if "evals" not in tables:
        return []
    evals: list[EvalReceipt] = []
    with contextlib.suppress(sqlite3.Error):
        if after_eval_id is not None:
            rows = conn.execute(
                "SELECT receipt_json FROM evals WHERE eval_id > ? ORDER BY eval_id ASC",
                (int(after_eval_id),),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT receipt_json FROM evals ORDER BY eval_id ASC"
            ).fetchall()
        for r in rows:
            with contextlib.suppress(Exception):
                evals.append(EvalReceipt.model_validate_json(str(r["receipt_json"])))
    return evals


def _ro_get_eval_with_sanitized(
    conn: sqlite3.Connection, tables: set[str], eval_id: int
) -> tuple[EvalReceipt, EvalReceipt | None] | None:
    if "evals" not in tables:
        return None
    cols = _ro_table_columns(conn, "evals")
    has_sanitized = "sanitized_receipt_json" in cols
    sql = (
        "SELECT receipt_json, sanitized_receipt_json FROM evals WHERE eval_id = ?"
        if has_sanitized
        else "SELECT receipt_json FROM evals WHERE eval_id = ?"
    )
    with contextlib.suppress(sqlite3.Error):
        row = conn.execute(sql, (eval_id,)).fetchone()
        if row is not None:
            with contextlib.suppress(Exception):
                receipt = EvalReceipt.model_validate_json(str(row["receipt_json"]))
                sanitized: EvalReceipt | None = None
                if has_sanitized and row["sanitized_receipt_json"] is not None:
                    with contextlib.suppress(Exception):
                        sanitized = EvalReceipt.model_validate_json(
                            str(row["sanitized_receipt_json"])
                        )
                return receipt, sanitized
    return None


def _ro_get_eval(conn: sqlite3.Connection, tables: set[str], eval_id: int) -> EvalReceipt | None:
    res = _ro_get_eval_with_sanitized(conn, tables, eval_id)
    return res[0] if res is not None else None


def _ro_unleased_eval_cost(conn: sqlite3.Connection, tables: set[str]) -> float:
    if "evals" not in tables:
        return 0.0
    cols = _ro_table_columns(conn, "evals")
    sql = (
        "SELECT COALESCE(SUM(compute_cost), 0.0) AS c FROM evals WHERE lease_id IS NULL"
        if "lease_id" in cols
        else "SELECT COALESCE(SUM(compute_cost), 0.0) AS c FROM evals"
    )
    with contextlib.suppress(sqlite3.Error):
        row = conn.execute(sql).fetchone()
        if row is not None:
            return _finite_float(row["c"]) or 0.0
    return 0.0


def _ro_list_decisions(
    conn: sqlite3.Connection,
    tables: set[str],
    *,
    after_decision_id: int | None = None,
) -> list[DecisionRecord]:
    if "decisions" not in tables:
        return []
    decisions: list[DecisionRecord] = []
    with contextlib.suppress(sqlite3.Error):
        if after_decision_id is not None:
            rows = conn.execute(
                "SELECT record_json FROM decisions WHERE decision_id > ? ORDER BY decision_id ASC",
                (int(after_decision_id),),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT record_json FROM decisions ORDER BY decision_id ASC"
            ).fetchall()
        for r in rows:
            with contextlib.suppress(Exception):
                decisions.append(DecisionRecord.model_validate_json(str(r["record_json"])))
    return decisions


def _ro_get_best_eval_id(conn: sqlite3.Connection, tables: set[str]) -> int | None:
    if "decisions" not in tables:
        return None
    with contextlib.suppress(sqlite3.Error):
        row = conn.execute(
            """
            SELECT best_eval_id FROM decisions
            WHERE best_eval_id IS NOT NULL
            ORDER BY decision_id DESC LIMIT 1
            """
        ).fetchone()
        if row is not None and row["best_eval_id"] is not None:
            return int(row["best_eval_id"])
    return None


def _ro_list_mirrors(conn: sqlite3.Connection, tables: set[str]) -> list[CheckpointMirrorRecord]:
    if "checkpoint_mirrors" not in tables:
        return []
    mirrors: list[CheckpointMirrorRecord] = []
    with contextlib.suppress(sqlite3.Error):
        mirror_cols = _ro_table_columns(conn, "checkpoint_mirrors")
        has_mirror_branch = "branch_id" in mirror_cols
        mirror_select = (
            """
            SELECT mirror_id, lab_id, job_id, lease_id, remote_path,
                   local_path, snapshot_path, manifest_sha256,
                   total_bytes, file_count, verified, synced_at, branch_id
            FROM checkpoint_mirrors
            ORDER BY synced_at ASC, mirror_id ASC
            """
            if has_mirror_branch
            else """
            SELECT mirror_id, lab_id, job_id, lease_id, remote_path,
                   local_path, snapshot_path, manifest_sha256,
                   total_bytes, file_count, verified, synced_at
            FROM checkpoint_mirrors
            ORDER BY synced_at ASC, mirror_id ASC
            """
        )
        for r in conn.execute(mirror_select).fetchall():
            with contextlib.suppress(Exception):
                synced_dt = _parse_iso_utc(str(r["synced_at"])) or datetime.now(UTC)
                mirrors.append(
                    CheckpointMirrorRecord(
                        mirror_id=str(r["mirror_id"]),
                        lab_id=str(r["lab_id"]),
                        branch_id=(
                            str(r["branch_id"])
                            if has_mirror_branch and r["branch_id"] is not None
                            else None
                        ),
                        job_id=str(r["job_id"]),
                        lease_id=str(r["lease_id"]) if r["lease_id"] is not None else None,
                        remote_path=str(r["remote_path"]),
                        local_path=str(r["local_path"]),
                        snapshot_path=str(r["snapshot_path"]),
                        manifest_sha256=str(r["manifest_sha256"]),
                        total_bytes=int(r["total_bytes"]),
                        file_count=int(r["file_count"]),
                        verified=bool(r["verified"]),
                        synced_at=synced_dt,
                    )
                )
    return mirrors


def _ro_list_egress(
    conn: sqlite3.Connection,
    tables: set[str],
    *,
    after_audit_id: int | None = None,
) -> list[EgressAuditRecord]:
    if "egress_audit" not in tables:
        return []
    records: list[EgressAuditRecord] = []
    with contextlib.suppress(sqlite3.Error):
        if after_audit_id is not None:
            rows = conn.execute(
                """
                SELECT audit_id, timestamp, domain, port, method, allowed,
                       reason, profile, resolved_ip, bytes_sent, bytes_recv
                FROM egress_audit
                WHERE audit_id > ?
                ORDER BY audit_id ASC
                """,
                (int(after_audit_id),),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT audit_id, timestamp, domain, port, method, allowed,
                       reason, profile, resolved_ip, bytes_sent, bytes_recv
                FROM egress_audit
                ORDER BY audit_id ASC
                """
            ).fetchall()
        for r in rows:
            with contextlib.suppress(Exception):
                ts = _parse_iso_utc(str(r["timestamp"])) or datetime.now(UTC)
                records.append(
                    EgressAuditRecord(
                        audit_id=int(r["audit_id"]),
                        timestamp=ts,
                        domain=str(r["domain"]),
                        port=int(r["port"]) if r["port"] is not None else None,
                        method=str(r["method"]),
                        allowed=bool(r["allowed"]),
                        reason=str(r["reason"]),
                        profile=str(r["profile"]),
                        resolved_ip=(
                            str(r["resolved_ip"]) if r["resolved_ip"] is not None else None
                        ),
                        bytes_sent=int(r["bytes_sent"]),
                        bytes_recv=int(r["bytes_recv"]),
                    )
                )
    return records


def _ro_list_branches(conn: sqlite3.Connection, tables: set[str]) -> list[BranchRecord]:
    if "branches" not in tables:
        return []
    branches: list[BranchRecord] = []
    with contextlib.suppress(sqlite3.Error):
        for r in conn.execute(
            "SELECT record_json FROM branches "
            "ORDER BY color_slot ASC, created_at ASC, branch_id ASC"
        ).fetchall():
            with contextlib.suppress(Exception):
                branches.append(BranchRecord.model_validate_json(str(r["record_json"])))
    return branches


def _ro_list_rounds(conn: sqlite3.Connection, tables: set[str]) -> list[RoundAllocation]:
    if "portfolio_rounds" not in tables:
        return []
    rounds: list[RoundAllocation] = []
    with contextlib.suppress(sqlite3.Error):
        for r in conn.execute(
            """
            SELECT round_id, branch_id, budget_cap, eval_cap, directives,
                   status, cost_spent, evals_used, started_at, finished_at
            FROM portfolio_rounds
            ORDER BY round_id ASC, branch_id ASC
            """
        ).fetchall():
            with contextlib.suppress(Exception):
                rounds.append(
                    RoundAllocation(
                        round_id=int(r["round_id"]),
                        branch_id=str(r["branch_id"]),
                        budget_cap=float(r["budget_cap"]),
                        eval_cap=int(r["eval_cap"]),
                        directives=str(r["directives"]),
                        status=r["status"],
                        cost_spent=float(r["cost_spent"]),
                        evals_used=int(r["evals_used"]),
                        started_at=(
                            _parse_iso_utc(str(r["started_at"]))
                            if r["started_at"] is not None
                            else None
                        ),
                        finished_at=(
                            _parse_iso_utc(str(r["finished_at"]))
                            if r["finished_at"] is not None
                            else None
                        ),
                    )
                )
    return rounds


def _ro_list_turns(conn: sqlite3.Connection, tables: set[str]) -> list[TurnEvent]:
    if "turns" not in tables:
        return []
    turns: list[TurnEvent] = []
    with contextlib.suppress(sqlite3.Error):
        turn_cols = _ro_table_columns(conn, "turns")
        has_branch = "branch_id" in turn_cols
        has_round = "round_id" in turn_cols
        extra = ""
        if has_branch:
            extra += ", branch_id"
        if has_round:
            extra += ", round_id"
        rows = conn.execute(
            f"""
            SELECT event_type, lab_id, episode_id, turn_index,
                   isolation_tier, message, data_json, timestamp{extra}
            FROM turns
            ORDER BY id ASC
            """
        ).fetchall()
        for r in rows:
            with contextlib.suppress(Exception):
                parsed = _safe_json_loads(str(r["data_json"]))
                turns.append(
                    TurnEvent(
                        event_type=str(r["event_type"]),
                        lab_id=str(r["lab_id"]),
                        branch_id=(
                            str(r["branch_id"])
                            if has_branch and r["branch_id"] is not None
                            else None
                        ),
                        round_id=(
                            int(r["round_id"])
                            if has_round and r["round_id"] is not None
                            else None
                        ),
                        episode_id=int(r["episode_id"]) if r["episode_id"] is not None else None,
                        turn_index=int(r["turn_index"]) if r["turn_index"] is not None else None,
                        isolation_tier=IsolationTier(str(r["isolation_tier"])),
                        message=str(r["message"]),
                        data=dict(parsed) if isinstance(parsed, Mapping) else {},
                        timestamp=_parse_iso_utc(str(r["timestamp"])) or datetime.now(UTC),
                    )
                )
    return turns


def _ro_db_ledger_counts(paths: LabPaths) -> tuple[int | None, int | None]:
    conn = _open_ro_sqlite(paths.db_path)
    if conn is None:
        return None, None
    try:
        tables = _ro_table_names(conn)
        eval_count = 0
        decision_count = 0
        if "evals" in tables:
            try:
                row = conn.execute("SELECT COUNT(*) FROM evals").fetchone()
                eval_count = int(row[0]) if row is not None else 0
            except sqlite3.Error:
                return None, None
        if "decisions" in tables:
            try:
                row = conn.execute("SELECT COUNT(*) FROM decisions").fetchone()
                decision_count = int(row[0]) if row is not None else 0
            except sqlite3.Error:
                return None, None
        return eval_count, decision_count
    finally:
        conn.close()


def _ro_db_has_ledger_records(paths: LabPaths) -> bool:
    eval_count, decision_count = _ro_db_ledger_counts(paths)
    return bool((eval_count or 0) > 0 or (decision_count or 0) > 0)


def _ro_validate_entry_payload_consistency(entry: LedgerEntry) -> str | None:
    payload = entry.payload
    if "lab_id" in payload and payload["lab_id"] != entry.lab_id:
        return f"payload lab_id {payload['lab_id']!r} != entry lab_id {entry.lab_id!r}"
    if "isolation_tier" in payload and payload["isolation_tier"] != entry.isolation_tier.value:
        return (
            f"payload isolation_tier {payload['isolation_tier']!r} != "
            f"entry isolation_tier {entry.isolation_tier.value!r}"
        )
    if "created_at" in payload:
        try:
            payload_dt = datetime.fromisoformat(str(payload["created_at"]))
        except ValueError as exc:
            return f"invalid payload created_at: {exc}"
        if payload_dt != entry.timestamp:
            return f"payload created_at {payload_dt.isoformat()} != entry.timestamp"
    if entry.kind == "eval" and ("eval_id" not in payload or "primary_metric" not in payload):
        return "eval entry missing eval_id or primary_metric"
    if entry.kind == "decision" and "action" not in payload:
        return "decision entry missing action"
    return None


def _ro_verify_ledger_chain(
    target: Path,
    *,
    db_has_records: bool,
    is_primary: bool,
    db_eval_count: int | None = None,
    db_decision_count: int | None = None,
) -> tuple[bool, int, str | None]:
    if os.path.islink(target):
        return False, 0, f"Symlink disallowed in ledger path: {target}"
    if not target.exists():
        if is_primary:
            if db_has_records:
                return False, 0, f"Ledger file missing while DB has entries: {target}"
            return True, 0, None
        if db_has_records:
            return False, 0, f"Sanitized ledger file missing while DB has entries: {target}"
        return False, 0, f"Ledger file not found: {target}"

    try:
        st = os.lstat(target)
    except OSError as exc:
        return False, 0, f"Failed to stat ledger {target}: {exc}"
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
        return False, 0, f"Non-regular ledger file disallowed: {target}"

    try:
        raw_text = target.read_text(encoding="utf-8")
    except (UnicodeDecodeError, OSError) as exc:
        return False, 0, f"Failed to read ledger {target}: {exc}"

    if not raw_text:
        if db_has_records:
            return False, 0, f"Ledger file truncated to 0 bytes while DB has records: {target}"
        return True, 0, None

    lines = raw_text.splitlines()
    prev_hash = GENESIS_HASH
    expected_lab_id: str | None = None
    eval_entries = 0
    decision_entries = 0

    for idx, line in enumerate(lines, start=1):
        if not line.strip():
            return False, idx - 1, f"Empty ledger line at seq {idx}"
        try:
            entry = LedgerEntry.model_validate_json(line)
        except (ValidationError, ValueError) as exc:
            return False, idx - 1, f"Malformed ledger entry at seq {idx}: {exc}"

        if entry.seq != idx:
            return False, idx - 1, f"Sequence mismatch at line {idx}: got {entry.seq}"
        if entry.prev_hash != prev_hash:
            return (
                False,
                idx - 1,
                f"prev_hash mismatch at seq {idx}: expected {prev_hash}, got {entry.prev_hash}",
            )

        if expected_lab_id is None:
            expected_lab_id = entry.lab_id
        elif entry.lab_id != expected_lab_id:
            return (
                False,
                idx - 1,
                f"lab_id mismatch at seq {idx}: expected {expected_lab_id}, got {entry.lab_id}",
            )

        payload_err = _ro_validate_entry_payload_consistency(entry)
        if payload_err is not None:
            return False, idx - 1, f"Payload consistency error at seq {idx}: {payload_err}"

        try:
            expected_hash = compute_entry_hash(
                entry.prev_hash,
                entry.payload,
                seq=entry.seq,
                kind=entry.kind,
                lab_id=entry.lab_id,
                timestamp=entry.timestamp,
                isolation_tier=entry.isolation_tier,
                hash_version=entry.hash_version,
            )
        except (TypeError, ValueError) as exc:
            return False, idx - 1, f"Canonical JSON error at seq {idx}: {exc}"

        if entry.entry_hash != expected_hash:
            return (
                False,
                idx - 1,
                f"entry_hash mismatch at seq {idx}: expected {expected_hash}, "
                f"got {entry.entry_hash}",
            )

        if entry.kind == "eval":
            eval_entries += 1
        elif entry.kind == "decision":
            decision_entries += 1

        prev_hash = entry.entry_hash

    if (
        db_eval_count is not None
        and db_decision_count is not None
        and (eval_entries < db_eval_count or decision_entries < db_decision_count)
    ):
        return (
                False,
                len(lines),
                f"Ledger truncated vs SQLite counts (evals: {eval_entries} < {db_eval_count}, "
                f"decisions: {decision_entries} < {db_decision_count})",
            )

    return True, len(lines), None


def _verify_lab_integrity_ro(paths: LabPaths) -> tuple[CampaignPolicy | None, dict[str, Any]]:
    """Verify `policy.json`/`policy.sha256` and ledger SHA-256 chains strictly read-only."""
    policy: CampaignPolicy | None = None
    policy_ok = False
    policy_sha: str | None = None
    policy_error: str | None = None

    pol_path = paths.policy_path
    sha_path = paths.policy_sha256_path
    if os.path.islink(pol_path) or os.path.islink(sha_path):
        policy_error = "policy.json or policy.sha256 cannot be a symlink"
    elif not pol_path.is_file() or not sha_path.is_file():
        policy_error = (
            f"Missing policy anchor (policy.json={pol_path.is_file()}, "
            f"policy.sha256={sha_path.is_file()})"
        )
    else:
        try:
            pol_st = os.lstat(pol_path)
            sha_st = os.lstat(sha_path)
            if not stat.S_ISREG(pol_st.st_mode) or not stat.S_ISREG(sha_st.st_mode):
                policy_error = "policy.json or policy.sha256 is not a regular file"
            else:
                tokens = sha_path.read_text(encoding="utf-8").strip().split()
                expected_sha = tokens[0] if tokens else ""
                if not expected_sha:
                    policy_error = "Empty policy.sha256 file"
                else:
                    policy = CampaignPolicy.model_validate_json(
                        pol_path.read_text(encoding="utf-8")
                    )
                    policy_sha = policy.canonical_sha256()
                    if policy_sha == expected_sha:
                        policy_ok = True
                    else:
                        policy_error = (
                            f"SHA-256 mismatch (disk={policy_sha} != anchor={expected_sha})"
                        )
        except Exception as exc:
            policy = None
            policy_error = f"Malformed or unreadable policy anchor: {exc}"

    ledger_ok = False
    ledger_entries = 0
    ledger_error: str | None = None
    sanitized_ok: bool | None = None
    sanitized_entries: int | None = None
    sanitized_error: str | None = None

    if policy is None:
        ledger_error = "Cannot verify ledger without valid policy.json"
    elif os.path.islink(paths.db_path) or not paths.db_path.is_file():
        ledger_error = f"Lab database not found: {paths.db_path}"
    else:
        db_eval_count, db_decision_count = _ro_db_ledger_counts(paths)
        db_has_records = bool((db_eval_count or 0) > 0 or (db_decision_count or 0) > 0)
        ledger_ok, ledger_entries, ledger_error = _ro_verify_ledger_chain(
            paths.ledger_path,
            db_has_records=db_has_records,
            is_primary=True,
            db_eval_count=db_eval_count,
            db_decision_count=db_decision_count,
        )
        if policy.feedback_mode in (FeedbackMode.LADDER, FeedbackMode.THRESHOLDOUT) and (
            paths.sanitized_ledger_path.exists()
            or os.path.islink(paths.sanitized_ledger_path)
            or db_has_records
        ):
            sanitized_ok, sanitized_entries, sanitized_error = _ro_verify_ledger_chain(
                paths.sanitized_ledger_path,
                db_has_records=db_has_records,
                is_primary=False,
                db_eval_count=db_eval_count,
                db_decision_count=db_decision_count,
            )

    integrity = {
        "policy_ok": policy_ok,
        "policy_sha256": policy_sha,
        "policy_error": policy_error,
        "ledger_ok": ledger_ok,
        "ledger_entries": ledger_entries,
        "ledger_error": ledger_error,
        "sanitized_ledger_ok": sanitized_ok,
        "sanitized_ledger_entries": sanitized_entries,
        "sanitized_ledger_error": sanitized_error,
    }
    return policy, integrity


def _inspect_integrity_and_policy(
    paths: LabPaths,
) -> tuple[CampaignPolicy | None, dict[str, Any]]:
    policy, integrity = _verify_lab_integrity_ro(paths)
    if policy is None:
        policy = _load_display_policy(paths)
        if policy is not None and paths.db_path.is_file() and not os.path.islink(paths.db_path):
            db_eval_count, db_decision_count = _ro_db_ledger_counts(paths)
            db_has_records = bool((db_eval_count or 0) > 0 or (db_decision_count or 0) > 0)
            ledger_ok, ledger_entries, ledger_error = _ro_verify_ledger_chain(
                paths.ledger_path,
                db_has_records=db_has_records,
                is_primary=True,
                db_eval_count=db_eval_count,
                db_decision_count=db_decision_count,
            )
            integrity["ledger_ok"] = ledger_ok
            integrity["ledger_entries"] = ledger_entries
            integrity["ledger_error"] = ledger_error
            if policy.feedback_mode in (FeedbackMode.LADDER, FeedbackMode.THRESHOLDOUT) and (
                paths.sanitized_ledger_path.exists()
                or os.path.islink(paths.sanitized_ledger_path)
                or db_has_records
            ):
                san_ok, san_entries, san_err = _ro_verify_ledger_chain(
                    paths.sanitized_ledger_path,
                    db_has_records=db_has_records,
                    is_primary=False,
                    db_eval_count=db_eval_count,
                    db_decision_count=db_decision_count,
                )
                integrity["sanitized_ledger_ok"] = san_ok
                integrity["sanitized_ledger_entries"] = san_entries
                integrity["sanitized_ledger_error"] = san_err

    chain_ok = bool(
        integrity.get("ledger_ok") and (integrity.get("sanitized_ledger_ok") is not False)
    )
    enriched_integrity = {
        **integrity,
        "chain_ok": chain_ok,
        "chain_entries": int(integrity.get("ledger_entries") or 0),
    }
    return policy, enriched_integrity


def _extract_dataset_summary(raw_splits: Any) -> dict[str, Any] | None:
    """Return strictly non-secret dataset metadata derived from `prepared_splits`."""
    if not isinstance(raw_splits, Mapping):
        return None
    raw_kind = raw_splits.get("target_kind")
    target_kind = str(raw_kind).strip() if isinstance(raw_kind, str) and raw_kind.strip() else None

    raw_cols = raw_splits.get("target_columns")
    target_columns = (
        [str(c).strip() for c in raw_cols if isinstance(c, str) and c.strip()]
        if isinstance(raw_cols, Sequence) and not isinstance(raw_cols, (str, bytes))
        else []
    )

    raw_n_train = raw_splits.get("n_train")
    n_train = (
        int(raw_n_train)
        if isinstance(raw_n_train, int) and not isinstance(raw_n_train, bool)
        else None
    )
    raw_n_val = raw_splits.get("n_val")
    n_val = (
        int(raw_n_val)
        if isinstance(raw_n_val, int) and not isinstance(raw_n_val, bool)
        else None
    )

    meta = raw_splits.get("metadata")
    meta_map = meta if isinstance(meta, Mapping) else {}
    raw_geom = meta_map.get("geometry")
    geometry = str(raw_geom).strip() if isinstance(raw_geom, str) and raw_geom.strip() else None

    raw_species = meta_map.get("species")
    if isinstance(raw_species, str):
        species: list[str] | str | None = raw_species.strip() or None
    elif isinstance(raw_species, Sequence) and not isinstance(raw_species, (str, bytes)):
        cleaned_species = [str(s).strip() for s in raw_species if isinstance(s, str) and s.strip()]
        species = cleaned_species or None
    else:
        species = None

    cfg = meta_map.get("config")
    cfg_map = cfg if isinstance(cfg, Mapping) else {}
    has_val_mask = meta_map.get("has_val_mask")
    cfg_val_mask = cfg_map.get("val_mask")
    if meta_map.get("val_mask") is not None:
        val_mask: Any = meta_map.get("val_mask")
    elif has_val_mask is True:
        if isinstance(cfg_val_mask, str) and cfg_val_mask.strip() and cfg_val_mask != "auto":
            val_mask = cfg_val_mask.strip()
        else:
            val_mask = "mask1"
    elif has_val_mask is False:
        val_mask = None
    elif isinstance(cfg_val_mask, str) and cfg_val_mask.strip():
        val_mask = cfg_val_mask.strip()
    else:
        val_mask = None

    return {
        "target_kind": target_kind,
        "target_columns": target_columns,
        "n_train": n_train,
        "n_val": n_val,
        "geometry": geometry,
        "species": species,
        "val_mask": val_mask,
    }


def _sort_branches(branches: Sequence[BranchRecord]) -> list[BranchRecord]:
    return sorted(branches, key=lambda b: (b.color_slot, b.branch_id))


def _resolve_current_round(
    branches: Sequence[BranchRecord],
    rounds: Sequence[RoundAllocation],
    evals: Sequence[EvalReceipt],
    *,
    portfolio_enabled: bool,
) -> int:
    if rounds:
        return max(r.round_id for r in rounds)
    if branches:
        return max(b.created_round for b in branches)
    eval_rounds = [ev.round_id for ev in evals if ev.round_id is not None]
    if eval_rounds:
        return max(eval_rounds)
    return 1 if portfolio_enabled else 0


def _branch_best_eval(
    branch: BranchRecord,
    evals_by_id: Mapping[int, EvalReceipt],
    branch_evals: Sequence[EvalReceipt],
    *,
    primary_metric: str | None,
    higher_is_better: bool,
) -> EvalReceipt | None:
    if branch.best_eval_id is not None and branch.best_eval_id in evals_by_id:
        return evals_by_id[branch.best_eval_id]
    if not branch_evals:
        return None
    eff_metric = primary_metric or branch_evals[0].primary_metric
    return _select_best_receipt(
        branch_evals,
        primary_metric=eff_metric,
        higher_is_better=higher_is_better,
    )


def _branch_evals_used(branch: BranchRecord, branch_evals: Sequence[EvalReceipt]) -> int:
    if branch.evals_used > 0:
        return int(branch.evals_used)
    research_count = sum(1 for ev in branch_evals if ev.phase == "research")
    return research_count if research_count > 0 else len(branch_evals)


def _ro_list_diversity_pairs(conn: sqlite3.Connection, tables: set[str]) -> list[dict[str, Any]]:
    if "eval_diversity_pairs" not in tables:
        return []
    pairs: list[dict[str, Any]] = []
    with contextlib.suppress(sqlite3.Error):
        for r in conn.execute(
            """
            SELECT eval_a, eval_b, primary_metric, error_corr,
                   blend_score, best_single_score, blend_gain, created_at
            FROM eval_diversity_pairs
            ORDER BY eval_a ASC, eval_b ASC, primary_metric ASC
            """
        ).fetchall():
            pairs.append(
                {
                    "eval_a": int(r["eval_a"]),
                    "eval_b": int(r["eval_b"]),
                    "primary_metric": str(r["primary_metric"]),
                    "error_corr": (
                        _finite_float(r["error_corr"]) if r["error_corr"] is not None else None
                    ),
                    "blend_score": (
                        _finite_float(r["blend_score"]) if r["blend_score"] is not None else None
                    ),
                    "best_single_score": (
                        _finite_float(r["best_single_score"])
                        if r["best_single_score"] is not None
                        else None
                    ),
                    "blend_gain": (
                        _finite_float(r["blend_gain"]) if r["blend_gain"] is not None else None
                    ),
                    "created_at": str(r["created_at"]),
                }
            )
    return pairs


def _ro_list_steering_notes(
    conn: sqlite3.Connection,
    tables: set[str],
    *,
    after_note_id: int | None = None,
) -> list[dict[str, Any]]:
    if "steering_notes" not in tables:
        return []
    notes: list[dict[str, Any]] = []
    with contextlib.suppress(sqlite3.Error):
        if after_note_id is not None:
            rows = conn.execute(
                """
                SELECT note_id, lab_id, ledger_seq, author, target_branch,
                       message, injected_round, injected_at, created_at
                FROM steering_notes
                WHERE note_id > ?
                ORDER BY note_id ASC
                """,
                (int(after_note_id),),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT note_id, lab_id, ledger_seq, author, target_branch,
                       message, injected_round, injected_at, created_at
                FROM steering_notes
                ORDER BY note_id ASC
                """
            ).fetchall()
        for r in rows:
            with contextlib.suppress(Exception):
                rec = SteeringNoteRecord(
                    note_id=int(r["note_id"]),
                    lab_id=str(r["lab_id"]),
                    ledger_seq=int(r["ledger_seq"]) if r["ledger_seq"] is not None else None,
                    author=str(r["author"]),
                    target_branch=(
                        str(r["target_branch"]) if r["target_branch"] is not None else None
                    ),
                    message=str(r["message"]),
                    injected_round=(
                        int(r["injected_round"]) if r["injected_round"] is not None else None
                    ),
                    injected_at=(
                        _parse_iso_utc(str(r["injected_at"]))
                        if r["injected_at"] is not None
                        else None
                    ),
                    created_at=_parse_iso_utc(str(r["created_at"])) or datetime.now(UTC),
                )
                notes.append(rec.model_dump(mode="json"))
    return notes


def _build_portfolio_summary(
    policy: CampaignPolicy | None,
    branches: Sequence[BranchRecord],
    rounds: Sequence[RoundAllocation],
    evals: Sequence[EvalReceipt],
    *,
    archive_dir: Path | None = None,
    diversity_pairs: Sequence[Mapping[str, Any]] = (),
    decisions: Sequence[DecisionRecord] = (),
    steering_notes: Sequence[SteeringNoteRecord | Mapping[str, Any]] = (),
    anchors: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    ordered = _sort_branches(branches)
    portfolio_enabled = bool(
        (policy is not None and policy.exploration_mode == ExplorationMode.PORTFOLIO)
        or len(ordered) > 0
    )
    current_round = _resolve_current_round(
        ordered,
        rounds,
        evals,
        portfolio_enabled=portfolio_enabled,
    )
    evals_by_id = {ev.eval_id: ev for ev in evals}
    evals_by_branch: dict[str, list[EvalReceipt]] = {}
    for ev in evals:
        if ev.branch_id is not None:
            evals_by_branch.setdefault(ev.branch_id, []).append(ev)

    primary_metric = policy.primary_metric if policy is not None else None
    higher_is_better = policy.higher_is_better if policy is not None else True

    compact_branches: list[dict[str, Any]] = []
    for b in ordered:
        b_evals = evals_by_branch.get(b.branch_id, [])
        best_ev = _branch_best_eval(
            b,
            evals_by_id,
            b_evals,
            primary_metric=primary_metric,
            higher_is_better=higher_is_better,
        )
        compact_branches.append(
            {
                "branch_id": b.branch_id,
                "display_name": b.display_name,
                "architecture_family": b.architecture_family,
                "state": b.state.value,
                "color_slot": b.color_slot,
                "color_hex": branch_color_hex(b.color_slot),
                "parent_branch_id": b.parent_branch_id,
                "secondary_parent_ids": list(b.secondary_parent_ids),
                "best_eval_id": best_ev.eval_id if best_ev is not None else b.best_eval_id,
                "best_score": (
                    _finite_float(best_ev.primary_score) if best_ev is not None else None
                ),
                "evals_used": _branch_evals_used(b, b_evals),
                "cumulative_cost": float(_finite_float(b.cumulative_cost) or 0.0),
            }
        )

    out: dict[str, Any] = {
        "enabled": portfolio_enabled,
        "current_round": current_round,
        "max_parallel_branches": policy.max_parallel_branches if policy is not None else 1,
        "target_branches": policy.portfolio_branches if policy is not None else 1,
        "portfolio_schedule": (
            policy.portfolio_schedule.value if policy is not None else "sync"
        ),
        "branch_count": len(ordered),
        "active_branch_count": sum(1 for b in ordered if b.state == BranchState.ACTIVE),
        "pruned_branch_count": sum(1 for b in ordered if b.state == BranchState.PRUNED),
        "branches": compact_branches,
    }
    if portfolio_enabled:
        eff_metric = primary_metric or (evals[0].primary_metric if evals else "")
        eff_feedback = policy.feedback_mode if policy is not None else FeedbackMode.FULL
        research_evals = [ev for ev in evals if ev.phase == "research"]
        has_redacted = any(ev.redacted for ev in research_evals)
        diversity = build_portfolio_diversity(
            archive_dir=archive_dir if archive_dir is not None else Path("/nonexistent"),
            branches=ordered,
            eligible_evals=research_evals,
            pairs=diversity_pairs,
            primary_metric=eff_metric,
            higher_is_better=higher_is_better,
            feedback_mode=eff_feedback,
            has_redacted_evals=has_redacted,
            strict_web_redaction=True,
        )
        pareto = compute_pareto_frontier(
            research_evals,
            primary_metric=eff_metric,
            higher_is_better=higher_is_better,
            feedback_mode=eff_feedback,
            has_redacted_evals=has_redacted,
            strict_web_redaction=True,
        )
        pareto_branch_set = set(pareto.get("pareto_branch_ids") or [])
        for cb in compact_branches:
            cb["on_pareto_front"] = (
                None if pareto["redacted"] else (cb["branch_id"] in pareto_branch_set)
            )
        out["diversity"] = diversity
        out["error_correlation_matrix"] = diversity["error_correlation_matrix"]
        out["best_pair_blend_gain"] = diversity["best_pair_blend_gain"]
        out["pareto_frontier"] = pareto
        if policy is not None:
            out["scorecard"] = build_portfolio_scorecard(
                policy=policy,
                branches=ordered,
                allocations=rounds,
                evals=evals,
                decisions=decisions,
                steering_notes=steering_notes,
                anchors=anchors,
                strict_redaction=True,
            )
    return out


def _ro_load_ensembles_for_web(
    paths: LabPaths,
    *,
    feedback_mode: FeedbackMode,
    has_redacted_evals: bool,
) -> list[dict[str, Any]]:
    """Load SHA-256-verified saved ensembles for `weave web`, enforcing strict score redaction."""
    ens_dir = paths.ensembles_dir
    if os.path.islink(ens_dir) or not ens_dir.is_dir():
        return []
    redact_scores = bool(
        feedback_mode in (FeedbackMode.LADDER, FeedbackMode.THRESHOLDOUT)
        or has_redacted_evals
    )
    latest_id: str | None = None
    latest_path = ens_dir / "latest.json"
    if not os.path.islink(latest_path) and latest_path.is_file():
        with contextlib.suppress(Exception):
            latest_id = load_ensemble_spec(latest_path).ensemble_id

    specs: list[EnsembleSpec] = []
    seen_ids: set[str] = set()
    with contextlib.suppress(OSError):
        for entry in sorted(ens_dir.iterdir(), key=lambda p: p.name):
            if entry.name == "latest.json" or entry.suffix != ".json":
                continue
            if os.path.islink(entry) or not entry.is_file():
                continue
            with contextlib.suppress(Exception):
                spec = load_ensemble_spec(entry)
                if spec.ensemble_id not in seen_ids:
                    seen_ids.add(spec.ensemble_id)
                    specs.append(spec)
    specs.sort(key=lambda s: (s.created_at, s.ensemble_id), reverse=True)

    out: list[dict[str, Any]] = []
    for spec in specs:
        dumped = spec.model_dump(mode="json")
        dumped["is_latest"] = bool(latest_id is not None and spec.ensemble_id == latest_id)
        dumped["redacted"] = redact_scores
        if redact_scores:
            dumped["val_cv_score"] = None
            dumped["val_in_sample_score"] = None
            dumped["best_single_val_score"] = None
            dumped["val_gain_over_best_single"] = None
            dumped["mean_pairwise_error_corr"] = None
            for m in dumped.get("members") or []:
                if isinstance(m, dict):
                    m["val_primary_score"] = None
        out.append(dumped)
    return out


def _ro_fallback_teacher_manifest(paths: LabPaths) -> dict[str, Any] | None:
    for cand in (
        paths.lab_home / "public" / "teacher_manifest.json",
        paths.lab_home / "public" / "train" / "teacher_manifest.json",
    ):
        if not os.path.islink(cand) and cand.is_file():
            with contextlib.suppress(Exception):
                return load_teacher_manifest(cand).model_dump(mode="json")
    return None


def _load_lab_db_snapshot(
    paths: LabPaths,
    policy: CampaignPolicy | None,
) -> dict[str, Any]:
    anchors: dict[str, Any] = {}
    conn = _open_ro_sqlite(paths.db_path)
    if conn is None:
        if paths.anchors_path.is_file() and not os.path.islink(paths.anchors_path):
            with contextlib.suppress(Exception):
                raw_anchors = json.loads(paths.anchors_path.read_text(encoding="utf-8"))
                if isinstance(raw_anchors, dict):
                    anchors = raw_anchors
        return {
            "anchors": anchors,
            "dataset": None,
            "evals": [],
            "decisions": [],
            "mirrors": [],
            "egress": [],
            "turns": [],
            "branches": [],
            "rounds": [],
            "diversity_pairs": [],
            "steering_notes": [],
            "teacher_manifest": _ro_fallback_teacher_manifest(paths),
            "catalog_priors": [],
            "best_eval": None,
            "val_evals_used": 0,
            "baseline_evals_used": 0,
            "eval_compute_cost": 0.0,
        }

    try:
        tables = _ro_table_names(conn)
        raw_db_anchors = _ro_get_meta(conn, tables, "anchors")
        if isinstance(raw_db_anchors, dict):
            anchors = raw_db_anchors
        if not anchors and paths.anchors_path.is_file() and not os.path.islink(paths.anchors_path):
            with contextlib.suppress(Exception):
                raw_anchors = json.loads(paths.anchors_path.read_text(encoding="utf-8"))
                if isinstance(raw_anchors, dict):
                    anchors = raw_anchors

        dataset = _extract_dataset_summary(_ro_get_meta(conn, tables, "prepared_splits"))
        raw_tm = _ro_get_meta(conn, tables, "teacher_manifest")
        teacher_manifest = (
            raw_tm if isinstance(raw_tm, dict) else _ro_fallback_teacher_manifest(paths)
        )
        raw_cp = _ro_get_meta(conn, tables, "catalog_priors")
        catalog_priors = (
            [item for item in raw_cp if isinstance(item, dict)]
            if isinstance(raw_cp, list)
            else []
        )
        evals = _ro_list_evals(conn, tables)
        decisions = _ro_list_decisions(conn, tables)
        mirrors = _ro_list_mirrors(conn, tables)
        turns = _ro_list_turns(conn, tables)
        branches = _sort_branches(_ro_list_branches(conn, tables))
        rounds = _ro_list_rounds(conn, tables)
        diversity_pairs = _ro_list_diversity_pairs(conn, tables)
        steering_notes = _ro_list_steering_notes(conn, tables)

        best_eval_id = _ro_get_best_eval_id(conn, tables)
        evals_by_id = {ev.eval_id: ev for ev in evals}
        best_eval: EvalReceipt | None = (
            evals_by_id.get(best_eval_id) if best_eval_id is not None else None
        )
        if best_eval is None and policy is not None:
            best_eval = _select_best_receipt(
                evals,
                primary_metric=policy.primary_metric,
                higher_is_better=policy.higher_is_better,
            )

        val_evals_used = sum(1 for ev in evals if ev.phase == "research")
        baseline_evals_used = sum(1 for ev in evals if ev.phase == "baseline")
        eval_compute_cost = _ro_unleased_eval_cost(conn, tables)

        return {
            "anchors": anchors,
            "dataset": dataset,
            "evals": evals,
            "decisions": decisions,
            "mirrors": mirrors,
            "egress": [],
            "turns": turns,
            "branches": branches,
            "rounds": rounds,
            "diversity_pairs": diversity_pairs,
            "steering_notes": steering_notes,
            "teacher_manifest": teacher_manifest,
            "catalog_priors": catalog_priors,
            "best_eval": best_eval,
            "val_evals_used": val_evals_used,
            "baseline_evals_used": baseline_evals_used,
            "eval_compute_cost": float(eval_compute_cost),
        }
    finally:
        conn.close()


def _load_lab_leases_from_conn(
    gconn: sqlite3.Connection,
    lab_id: str,
) -> tuple[list[LeaseRecord], list[LeaseRecord], float]:
    tables = _ro_table_names(gconn)
    if "leases" not in tables:
        return [], [], 0.0
    all_leases: list[LeaseRecord] = []
    with contextlib.suppress(sqlite3.Error):
        for r in gconn.execute(
            "SELECT record_json FROM leases WHERE lab_id = ? "
            "ORDER BY created_at ASC, lease_id ASC",
            (lab_id,),
        ).fetchall():
            with contextlib.suppress(Exception):
                all_leases.append(LeaseRecord.model_validate_json(str(r["record_json"])))
    live_leases = [ls for ls in all_leases if ls.state in _LIVE_LEASE_STATES]
    lease_cost = sum(_finite_float(ls.estimated_cost) or 0.0 for ls in all_leases)
    return all_leases, live_leases, float(lease_cost)


def _load_lab_leases(
    paths: LabPaths,
    lab_id: str,
) -> tuple[list[LeaseRecord], list[LeaseRecord], float]:
    gconn = _open_ro_sqlite(paths.global_leases_db)
    if gconn is None:
        return [], [], 0.0
    try:
        return _load_lab_leases_from_conn(gconn, lab_id)
    finally:
        gconn.close()


def _latest_timestamp(
    policy: CampaignPolicy | None,
    evals: Sequence[EvalReceipt],
    decisions: Sequence[DecisionRecord],
    turns: Sequence[TurnEvent],
    mirrors: Sequence[CheckpointMirrorRecord],
    paths: LabPaths,
) -> str | None:
    candidates: list[datetime] = []
    if policy is not None and policy.created_at is not None:
        candidates.append(policy.created_at)
    for ev in evals:
        candidates.append(ev.created_at)
    for dec in decisions:
        candidates.append(dec.created_at)
    for turn in turns:
        candidates.append(turn.timestamp)
    for mir in mirrors:
        candidates.append(mir.synced_at)

    if candidates:
        normalized = [
            dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC) for dt in candidates
        ]
        return max(normalized).isoformat()

    for candidate_path in (paths.db_path, paths.policy_path):
        if candidate_path.is_file():
            return datetime.fromtimestamp(candidate_path.stat().st_mtime, tz=UTC).isoformat()
    return None


def _effective_isolation_tier(
    policy: CampaignPolicy | None,
    evals: Sequence[EvalReceipt],
    decisions: Sequence[DecisionRecord],
) -> str:
    if decisions:
        return decisions[-1].isolation_tier.value
    if evals:
        return evals[-1].isolation_tier.value
    if policy is not None:
        return policy.isolation_tier.value
    return "tier_a_strict"


def _is_valid_control_sock(sock_path: Path) -> bool:
    if os.path.islink(sock_path) or not os.path.lexists(sock_path):
        return False
    try:
        st = sock_path.lstat()
    except OSError:
        return False
    return stat.S_ISSOCK(st.st_mode)


def _read_control_token(control_sock: Path) -> str | None:
    """Safely read optional `control.token` beside `control.sock` via `O_NOFOLLOW | O_NONBLOCK`."""
    token_path = control_sock.parent / "control.token"
    try:
        fd = os.open(
            token_path,
            os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_NONBLOCK", 0),
        )
    except OSError:
        return None
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            return None
        with os.fdopen(fd, "rb", closefd=False) as fh:
            raw = fh.read(4096)
    except OSError:
        return None
    finally:
        with contextlib.suppress(OSError):
            os.close(fd)
    try:
        tok = raw.decode("utf-8").strip()
    except UnicodeDecodeError:
        return None
    return tok if tok else None


async def send_control_command(
    control_sock: Path,
    command: str,
    *,
    params: dict[str, Any] | None = None,
    timeout_s: float = _CONTROL_PING_TIMEOUT_S,
) -> dict[str, Any] | None:
    """Send one JSON command over `control.sock` asynchronously and return parsed dict or None."""
    if not _is_valid_control_sock(control_sock):
        return None
    payload: dict[str, Any] = {"command": command, "params": params or {}}
    tok = _read_control_token(control_sock)
    if tok is not None:
        payload["token"] = tok
    try:
        req = (
            json.dumps(
                payload,
                ensure_ascii=False,
                allow_nan=False,
            )
            + "\n"
        )
    except (TypeError, ValueError):
        return None
    try:
        async with asyncio.timeout(timeout_s):
            reader, writer = await asyncio.open_unix_connection(
                str(control_sock),
                limit=_CONTROL_STREAM_LIMIT,
            )
            try:
                writer.write(req.encode("utf-8"))
                await writer.drain()
                raw_line = await reader.readline()
            finally:
                writer.close()
                with contextlib.suppress(OSError):
                    await writer.wait_closed()
    except (OSError, TimeoutError, ValueError):
        return None
    if not raw_line:
        return None
    try:
        parsed = json.loads(raw_line.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None
    return dict(parsed) if isinstance(parsed, dict) else None


async def probe_lab_active(paths: LabPaths) -> tuple[bool, str]:
    """Return `(active, phase)` by probing `run/control.sock` with `ping`."""
    resp = await send_control_command(
        paths.run_dir / "control.sock",
        "ping",
        timeout_s=_CONTROL_PING_TIMEOUT_S,
    )
    if resp is not None and resp.get("ok") is True:
        return True, str(resp.get("phase") or "active")
    return False, "idle"


def _format_mirror_record(record: CheckpointMirrorRecord) -> dict[str, Any]:
    size_mb = round(float(record.total_bytes) / (1024.0 * 1024.0), 4)
    return {
        "mirror_id": record.mirror_id,
        "lab_id": record.lab_id,
        "job_id": record.job_id,
        "lease_id": record.lease_id,
        "sha256": record.manifest_sha256,
        "manifest_sha256": record.manifest_sha256,
        "size_mb": size_mb,
        "total_bytes": record.total_bytes,
        "file_count": record.file_count,
        "synced_at": record.synced_at.isoformat(),
        "verified": record.verified,
        "remote_path": record.remote_path,
        "local_path": record.local_path,
        "snapshot_path": record.snapshot_path,
    }


def _compute_pareto_flags(
    points: Sequence[Mapping[str, Any]],
    *,
    x_key: str,
    higher_is_better: bool,
) -> list[bool]:
    """Compute non-dominated 2D Pareto frontier flags optimizing `(primary_metric_value, -x)`."""
    n = len(points)
    flags = [False] * n
    for i in range(n):
        qi = points[i].get("primary_metric_value")
        xi = points[i].get(x_key)
        if not isinstance(qi, (int, float)) or not math.isfinite(float(qi)):
            continue
        if not isinstance(xi, (int, float)) or not math.isfinite(float(xi)):
            continue
        q_i = float(qi)
        x_i = float(xi)
        dominated = False
        for j in range(n):
            if i == j:
                continue
            qj = points[j].get("primary_metric_value")
            xj = points[j].get(x_key)
            if not isinstance(qj, (int, float)) or not math.isfinite(float(qj)):
                continue
            if not isinstance(xj, (int, float)) or not math.isfinite(float(xj)):
                continue
            q_j = float(qj)
            x_j = float(xj)
            q_ge = q_j >= q_i if higher_is_better else q_j <= q_i
            q_gt = q_j > q_i if higher_is_better else q_j < q_i
            if q_ge and x_j <= x_i and (q_gt or x_j < x_i):
                dominated = True
                break
        flags[i] = not dominated
    return flags


def _decision_map_by_eval(decisions: Sequence[DecisionRecord]) -> dict[int, DecisionRecord]:
    return index_decisions_by_eval(decisions)


def _build_pareto_points(
    evals: Sequence[EvalReceipt],
    decisions: Sequence[DecisionRecord],
    *,
    best_eval_id: int | None,
    higher_is_better: bool,
    branches: Sequence[BranchRecord] = (),
) -> list[dict[str, Any]]:
    dec_by_eval = _decision_map_by_eval(decisions)
    branch_by_id = {b.branch_id: b for b in branches}
    points: list[dict[str, Any]] = []
    for ev in evals:
        dec = dec_by_eval.get(ev.eval_id)
        branch_rec = branch_by_id.get(ev.branch_id) if ev.branch_id is not None else None
        ci = ev.bootstrap_ci if isinstance(ev.bootstrap_ci, Mapping) else None
        ci_low = ci.get("ci_low") if ci is not None else None
        ci_high = ci.get("ci_high") if ci is not None else None
        ci_pair = (
            [float(ci_low), float(ci_high)]
            if isinstance(ci_low, (int, float))
            and isinstance(ci_high, (int, float))
            and math.isfinite(float(ci_low))
            and math.isfinite(float(ci_high))
            else None
        )
        b_delta = ci.get("delta") if ci is not None else None
        b_p = ci.get("p_two_sided") if ci is not None else None

        points.append(
            {
                "eval_id": ev.eval_id,
                "phase": ev.phase,
                "branch_id": ev.branch_id,
                "round_id": ev.round_id,
                "branch_name": branch_rec.display_name if branch_rec is not None else None,
                "branch_color_hex": (
                    branch_color_hex(branch_rec.color_slot) if branch_rec is not None else None
                ),
                "primary_metric_value": ev.primary_score,
                "sbs": ev.sbs_score,
                "infer_s": float(ev.infer_s),
                "ckpt_mb": float(ev.ckpt_mb),
                "compute_cost": float(ev.compute_cost),
                "decision_action": dec.action.value if dec is not None else None,
                "promoted": bool(dec.promoted) if dec is not None else False,
                "is_best": bool(best_eval_id is not None and ev.eval_id == best_eval_id),
                "is_pareto": False,
                "is_pareto_cost": False,
                "timestamp": ev.created_at.isoformat(),
                "oof_score": ev.oof_score,
                "oof_val_gap": ev.oof_val_gap,
                "bootstrap_delta": (
                    float(b_delta)
                    if isinstance(b_delta, (int, float)) and math.isfinite(float(b_delta))
                    else None
                ),
                "bootstrap_ci": ci_pair,
                "bootstrap_p": (
                    float(b_p)
                    if isinstance(b_p, (int, float)) and math.isfinite(float(b_p))
                    else None
                ),
            }
        )

    infer_pareto = _compute_pareto_flags(
        points, x_key="infer_s", higher_is_better=higher_is_better
    )
    cost_pareto = _compute_pareto_flags(
        points, x_key="compute_cost", higher_is_better=higher_is_better
    )
    for idx, pt in enumerate(points):
        pt["is_pareto"] = infer_pareto[idx]
        pt["is_pareto_cost"] = cost_pareto[idx]
    return points


def _build_turn_resource_totals(turns: Sequence[TurnEvent]) -> dict[str, Any]:
    tokens_in = 0
    tokens_cached = 0
    tokens_out = 0
    api_cost_usd = 0.0
    for turn in turns:
        data = turn.data
        if not isinstance(data, Mapping):
            continue
        tokens_in += int(data.get("tokens_in", 0) or 0)
        tokens_cached += int(data.get("tokens_cached", 0) or 0)
        tokens_out += int(data.get("tokens_out", 0) or 0)
        raw_cost = data.get("api_cost_usd")
        if isinstance(raw_cost, (int, float)) and math.isfinite(float(raw_cost)):
            api_cost_usd += float(raw_cost)
    return {
        "tokens_in": tokens_in,
        "tokens_cached": tokens_cached,
        "tokens_out": tokens_out,
        "api_cost_usd": api_cost_usd,
        "total_turns": len(turns),
    }


def _collect_lab_overview_sync(paths: LabPaths) -> dict[str, Any]:
    policy, integrity = _inspect_integrity_and_policy(paths)
    lab_id = policy.lab_id if policy is not None else paths.lab_home.name
    snap = _load_lab_db_snapshot(paths, policy)
    _all_leases, live_leases, lease_cost = _load_lab_leases(paths, lab_id)
    evals: list[EvalReceipt] = snap["evals"]
    decisions: list[DecisionRecord] = snap["decisions"]
    mirrors: list[CheckpointMirrorRecord] = snap["mirrors"]
    turns: list[TurnEvent] = snap["turns"]
    best_eval: EvalReceipt | None = snap["best_eval"]

    compute_used = float(snap["eval_compute_cost"]) + lease_cost
    updated_at = _latest_timestamp(policy, evals, decisions, turns, mirrors, paths)
    effective_tier = _effective_isolation_tier(policy, evals, decisions)
    dataset = snap.get("dataset")

    return {
        "lab_id": lab_id,
        "dir_name": paths.lab_home.name,
        "task": policy.task_name if policy is not None else "unknown",
        "task_name": policy.task_name if policy is not None else "unknown",
        "target_kind": dataset["target_kind"] if isinstance(dataset, Mapping) else None,
        "primary_metric": policy.primary_metric if policy is not None else "",
        "higher_is_better": policy.higher_is_better if policy is not None else True,
        "best_score": best_eval.primary_score if best_eval is not None else None,
        "best_eval_id": best_eval.eval_id if best_eval is not None else None,
        "sbs": best_eval.sbs_score if best_eval is not None else None,
        "val_evals_used": int(snap["val_evals_used"]),
        "max_val_evals": policy.max_val_evals if policy is not None else 0,
        "baseline_evals_used": int(snap["baseline_evals_used"]),
        "baseline_max_evals": policy.baseline_max_evals if policy is not None else 0,
        "isolation_tier": effective_tier,
        "feedback_mode": policy.feedback_mode.value if policy is not None else "full",
        "egress_profile": policy.egress_profile.value if policy is not None else "offline",
        "policy_ok": bool(integrity["policy_ok"]),
        "chain_ok": bool(integrity["chain_ok"]),
        "compute_used": compute_used,
        "max_compute_budget": policy.max_compute_budget if policy is not None else 0.0,
        "budget_unit": policy.budget_unit if policy is not None else "ccu",
        "active_leases": len(live_leases),
        "updated_at": updated_at,
    }


async def list_labs_overview(labs_root: Path) -> list[dict[str, Any]]:
    """Discover all labs under `labs_root` and enrich each with live `control.sock` status."""
    lab_paths_list = await asyncio.to_thread(discover_lab_paths, labs_root)
    overviews = await asyncio.gather(
        *(asyncio.to_thread(_collect_lab_overview_sync, lp) for lp in lab_paths_list)
    )
    active_states = await asyncio.gather(*(probe_lab_active(lp) for lp in lab_paths_list))
    results: list[dict[str, Any]] = []
    for item, (is_active, phase) in zip(overviews, active_states, strict=True):
        results.append({**item, "active": is_active, "phase": phase})
    return results


def _build_lab_summary_sync(paths: LabPaths) -> dict[str, Any]:
    policy, integrity = _inspect_integrity_and_policy(paths)
    lab_id = policy.lab_id if policy is not None else paths.lab_home.name
    snap = _load_lab_db_snapshot(paths, policy)
    _all_leases, live_leases, lease_cost = _load_lab_leases(paths, lab_id)

    evals: list[EvalReceipt] = snap["evals"]
    decisions: list[DecisionRecord] = snap["decisions"]
    mirrors: list[CheckpointMirrorRecord] = snap["mirrors"]
    turns: list[TurnEvent] = snap["turns"]
    best_eval: EvalReceipt | None = snap["best_eval"]

    eval_cost = float(snap["eval_compute_cost"])
    compute_used = eval_cost + lease_cost
    higher_is_better = policy.higher_is_better if policy is not None else True
    best_eval_id = best_eval.eval_id if best_eval is not None else None
    effective_tier = _effective_isolation_tier(policy, evals, decisions)

    branches: list[BranchRecord] = snap["branches"]
    rounds: list[RoundAllocation] = snap["rounds"]

    integrity_out = {
        **integrity,
        "isolation_tier": effective_tier,
    }
    pareto_points = _build_pareto_points(
        evals,
        decisions,
        best_eval_id=best_eval_id,
        higher_is_better=higher_is_better,
        branches=branches,
    )
    verified_mirrors = [m for m in mirrors if m.verified]
    last_mirror = verified_mirrors[-1] if verified_mirrors else (mirrors[-1] if mirrors else None)
    turn_totals = _build_turn_resource_totals(turns)

    now_utc = datetime.now(UTC)
    accrued_delta, burn_rate = _compute_live_lease_accrual(_all_leases, now_utc)
    live_compute_used = compute_used + accrued_delta

    resources = {
        "val_evals_used": int(snap["val_evals_used"]),
        "max_val_evals": policy.max_val_evals if policy is not None else 0,
        "baseline_evals_used": int(snap["baseline_evals_used"]),
        "baseline_max_evals": policy.baseline_max_evals if policy is not None else 0,
        "compute_used": compute_used,
        "live_compute_used": live_compute_used,
        "active_lease_accrued_cost": accrued_delta,
        "active_burn_rate_per_hr": burn_rate,
        "eval_compute_cost": eval_cost,
        "lease_compute_cost": lease_cost,
        "max_compute_budget": policy.max_compute_budget if policy is not None else 0.0,
        "reserve_budget": policy.reserve_budget if policy is not None else 0.0,
        "budget_unit": policy.budget_unit if policy is not None else "ccu",
        "active_leases": len(live_leases),
        **turn_totals,
    }

    steering_notes: list[dict[str, Any]] = list(snap.get("steering_notes", []))
    portfolio_summary = _build_portfolio_summary(
        policy,
        branches,
        rounds,
        evals,
        archive_dir=paths.archive_dir,
        diversity_pairs=snap.get("diversity_pairs", ()),
        decisions=decisions,
        steering_notes=steering_notes,
        anchors=snap.get("anchors"),
    )

    eff_feedback = policy.feedback_mode if policy is not None else FeedbackMode.FULL
    has_redacted = any(ev.redacted for ev in evals if ev.phase == "research")
    ensembles = _ro_load_ensembles_for_web(
        paths, feedback_mode=eff_feedback, has_redacted_evals=has_redacted
    )

    return {
        "lab_id": lab_id,
        "policy": policy.model_dump(mode="json") if policy is not None else {},
        "dataset": snap.get("dataset"),
        "anchors": snap["anchors"],
        "integrity": integrity_out,
        "resources": resources,
        "portfolio": portfolio_summary,
        "ensembles": ensembles,
        "teacher_manifest": snap.get("teacher_manifest"),
        "catalog_priors": snap.get("catalog_priors", []),
        "steering_note_count": len(steering_notes),
        "steering_notes": steering_notes,
        "val_evals_used": resources["val_evals_used"],
        "max_val_evals": resources["max_val_evals"],
        "baseline_evals_used": resources["baseline_evals_used"],
        "baseline_max_evals": resources["baseline_max_evals"],
        "compute_used": compute_used,
        "live_compute_used": live_compute_used,
        "active_lease_accrued_cost": accrued_delta,
        "active_burn_rate_per_hr": burn_rate,
        "max_compute_budget": resources["max_compute_budget"],
        "reserve_budget": resources["reserve_budget"],
        "budget_unit": resources["budget_unit"],
        "best_eval_id": best_eval_id,
        "best_score": best_eval.primary_score if best_eval is not None else None,
        "sbs": best_eval.sbs_score if best_eval is not None else None,
        "total_evals": len(evals),
        "total_decisions": len(decisions),
        "active_lease_count": len(live_leases),
        "last_checkpoint_mirror": _format_mirror_record(last_mirror) if last_mirror else None,
        "updated_at": _latest_timestamp(policy, evals, decisions, turns, mirrors, paths),
        "pareto_points": pareto_points,
    }


async def get_lab_summary(labs_root: Path, lab_id: str) -> dict[str, Any]:
    """Return full campaign policy, anchors, integrity, resource totals, and Pareto points."""
    paths = await asyncio.to_thread(resolve_lab_paths, labs_root, lab_id)
    summary, (is_active, phase) = await asyncio.gather(
        asyncio.to_thread(_build_lab_summary_sync, paths),
        probe_lab_active(paths),
    )
    return {**summary, "active": is_active, "phase": phase}


def _read_unredacted_ledger_sync(paths: LabPaths) -> dict[str, Any]:
    policy, integrity = _inspect_integrity_and_policy(paths)
    lab_id = policy.lab_id if policy is not None else paths.lab_home.name
    snap = _load_lab_db_snapshot(paths, policy)

    entries: list[dict[str, Any]] = []
    if paths.ledger_path.is_file() and not os.path.islink(paths.ledger_path):
        raw_text = paths.ledger_path.read_text(encoding="utf-8")
        for idx, line in enumerate(raw_text.splitlines(), start=1):
            if not line.strip():
                entries.append({"seq": idx, "kind": "corrupt", "raw": line})
                continue
            try:
                parsed = json.loads(line)
                if isinstance(parsed, dict):
                    entries.append(parsed)
                else:
                    entries.append({"seq": idx, "kind": "corrupt", "raw": line})
            except json.JSONDecodeError:
                entries.append({"seq": idx, "kind": "corrupt", "raw": line})

    evals: list[EvalReceipt] = snap["evals"]
    decisions: list[DecisionRecord] = snap["decisions"]
    branches: list[BranchRecord] = _sort_branches(snap["branches"])

    branch_meta_by_id: dict[str, dict[str, Any]] = {
        b.branch_id: {
            "branch_id": b.branch_id,
            "display_name": b.display_name,
            "architecture_family": b.architecture_family,
            "state": b.state.value,
            "color_slot": b.color_slot,
            "color_hex": branch_color_hex(b.color_slot),
            "best_eval_id": b.best_eval_id,
            "created_round": b.created_round,
            "pruned_round": b.pruned_round,
            "prune_rationale": b.prune_rationale,
            "parent_branch_id": b.parent_branch_id,
            "secondary_parent_ids": list(b.secondary_parent_ids),
        }
        for b in branches
    }

    def _annotate_branch_fields(
        item: dict[str, Any],
        branch_id: str | None,
        round_id: int | None,
    ) -> dict[str, Any]:
        bm = branch_meta_by_id.get(branch_id) if branch_id is not None else None
        item["branch_id"] = branch_id
        item["round_id"] = round_id
        item["branch_name"] = bm["display_name"] if bm is not None else None
        item["branch_color_hex"] = bm["color_hex"] if bm is not None else None
        item["branch_state"] = bm["state"] if bm is not None else None
        item["architecture_family"] = bm["architecture_family"] if bm is not None else None
        return item

    serialized_evals = [
        _annotate_branch_fields(ev.model_dump(mode="json"), ev.branch_id, ev.round_id)
        for ev in evals
    ]
    serialized_decisions = [
        _annotate_branch_fields(dec.model_dump(mode="json"), dec.branch_id, dec.round_id)
        for dec in decisions
    ]

    return {
        "lab_id": lab_id,
        "chain_ok": bool(integrity["chain_ok"]),
        "chain_entries": int(integrity["chain_entries"]),
        "chain_error": integrity.get("ledger_error"),
        "policy_ok": bool(integrity["policy_ok"]),
        "sanitized_chain_ok": integrity.get("sanitized_ledger_ok"),
        "isolation_tier": _effective_isolation_tier(policy, evals, decisions),
        "branches": list(branch_meta_by_id.values()),
        "entries": entries,
        "evals": serialized_evals,
        "decisions": serialized_decisions,
    }


async def get_lab_ledger(labs_root: Path, lab_id: str) -> dict[str, Any]:
    """Return unredacted Zone 1 hash-chained ledger entries, evals, and decisions."""
    paths = await asyncio.to_thread(resolve_lab_paths, labs_root, lab_id)
    return await asyncio.to_thread(_read_unredacted_ledger_sync, paths)


def _get_lab_receipt_sync(paths: LabPaths, eval_id: int) -> dict[str, Any]:
    if (
        eval_id < 1
        or eval_id > (1 << 63) - 1
        or os.path.islink(paths.db_path)
        or not paths.db_path.is_file()
    ):
        raise EvalNotFoundError(f"Evaluation {eval_id} not found")

    conn = _open_ro_sqlite(paths.db_path)
    if conn is None:
        raise EvalNotFoundError(f"Evaluation {eval_id} not found")
    try:
        tables = _ro_table_names(conn)
        pair = _ro_get_eval_with_sanitized(conn, tables, eval_id)
        if pair is None:
            raise EvalNotFoundError(f"Evaluation {eval_id} not found")
        receipt, sanitized_receipt = pair
        decisions = _ro_list_decisions(conn, tables)
    finally:
        conn.close()

    diversity_redacted = bool(
        receipt.redacted
        or (sanitized_receipt is not None and sanitized_receipt.redacted)
        or (
            receipt.phase == "research"
            and receipt.feedback_mode in (FeedbackMode.LADDER, FeedbackMode.THRESHOLDOUT)
        )
    )

    linked_decision = _decision_map_by_eval(decisions).get(eval_id)
    secondary = dict(receipt.secondary_metrics)
    calibration = secondary.get("calibration")
    rc_consistency = secondary.get("rc_consistency")
    rc_equivariance = secondary.get("rc_equivariance")
    raw_diagnostics = secondary.get("diagnostics")
    axis_metrics = {
        key: val
        for key, val in secondary.items()
        if key not in {"calibration", "diagnostics"} and val is not None
    }
    diagnostics: dict[str, Any] = {}
    if isinstance(raw_diagnostics, Mapping):
        diagnostics.update(dict(raw_diagnostics))
    diagnostics.update(
        {
            "calibration": calibration if isinstance(calibration, Mapping) else {},
            "oof_val_gap_band": receipt.oof_val_gap_band,
            "rc_consistency": rc_consistency,
            "rc_equivariance": rc_equivariance,
            "rc_symmetry": rc_consistency or rc_equivariance,
        }
    )

    return {
        "eval_id": receipt.eval_id,
        "lab_id": receipt.lab_id,
        "phase": receipt.phase,
        "primary_metric": receipt.primary_metric,
        "higher_is_better": receipt.higher_is_better,
        "primary_score": receipt.primary_score,
        "sbs_score": receipt.sbs_score,
        "feedback_mode": receipt.feedback_mode.value,
        "redacted": receipt.redacted,
        "oof_score": receipt.oof_score,
        "oof_val_gap": receipt.oof_val_gap,
        "oof_val_gap_band": receipt.oof_val_gap_band,
        "max_error_corr_to_prior": (
            None if diversity_redacted else receipt.max_error_corr_to_prior
        ),
        "most_complementary_eval_id": (
            None if diversity_redacted else receipt.most_complementary_eval_id
        ),
        "most_complementary_error_corr": (
            None if diversity_redacted else receipt.most_complementary_error_corr
        ),
        "metrics": {
            "primary_metric": receipt.primary_metric,
            "primary_score": receipt.primary_score,
            "sbs_score": receipt.sbs_score,
            "axes": axis_metrics,
        },
        "secondary_metrics": secondary,
        "diagnostics": diagnostics,
        "bootstrap": receipt.bootstrap_ci,
        "bootstrap_ci": receipt.bootstrap_ci,
        "audit_flags": list(receipt.audit_flags),
        "decision_action": linked_decision.action.value if linked_decision is not None else None,
        "decision_rationale": linked_decision.rationale if linked_decision is not None else None,
        "promoted": bool(linked_decision.promoted) if linked_decision is not None else False,
        "decision": (
            linked_decision.model_dump(mode="json") if linked_decision is not None else None
        ),
        "commit_sha": receipt.git_commit,
        "git_commit": receipt.git_commit,
        "code_tree_sha256": receipt.code_tree_sha256,
        "checkpoint_sha256": receipt.checkpoint_sha256,
        "infer_s": float(receipt.infer_s),
        "ckpt_mb": float(receipt.ckpt_mb),
        "compute_cost": float(receipt.compute_cost),
        "backend": receipt.backend,
        "gpu_shape": receipt.gpu_shape,
        "isolation_tier": receipt.isolation_tier.value,
        "eval_isolation_mode": receipt.eval_isolation_mode.value,
        "created_at": receipt.created_at.isoformat(),
    }


async def get_lab_receipt(labs_root: Path, lab_id: str, eval_id: int) -> dict[str, Any]:
    """Return full multi-axis evaluation receipt, calibration bins, bootstrap CI, and rationale."""
    paths = await asyncio.to_thread(resolve_lab_paths, labs_root, lab_id)
    return await asyncio.to_thread(_get_lab_receipt_sync, paths, eval_id)


def _normalize_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def _finite_float(val: Any) -> float | None:
    if isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        f = float(val)
        return f if math.isfinite(f) else None
    if isinstance(val, str):
        try:
            f = float(val.replace(",", "").strip())
        except ValueError:
            return None
        return f if math.isfinite(f) else None
    return None


def _parse_iso_utc(raw: str | None) -> datetime | None:
    if not raw or not isinstance(raw, str):
        return None
    cleaned = raw.strip()
    if not cleaned:
        return None
    if cleaned.endswith("Z"):
        cleaned = cleaned[:-1] + "+00:00"
    try:
        return _normalize_utc(datetime.fromisoformat(cleaned))
    except ValueError:
        return None


_ACCRUING_LIVE_LEASE_STATES = frozenset(
    {
        LeaseState.ACTIVE,
        LeaseState.IDLE,
        LeaseState.TERMINATING,
    }
)


def _lease_live_estimated_cost(lease: LeaseRecord, now: datetime) -> float:
    est = _finite_float(lease.estimated_cost) or 0.0
    burn = _finite_float(lease.burn_rate_per_hr) or 0.0
    if lease.state in _ACCRUING_LIVE_LEASE_STATES and burn > 0.0:
        ref_now = _normalize_utc(now)
        accrued_delta = compute_live_lease_accrual([lease], now_utc=ref_now)
        return est + accrued_delta
    return est


def _compute_live_lease_accrual(
    leases: Sequence[LeaseRecord],
    now: datetime,
) -> tuple[float, float]:
    ref_now = _normalize_utc(now)
    accruing = [
        lease
        for lease in leases
        if lease.state in _ACCRUING_LIVE_LEASE_STATES
        and (_finite_float(lease.burn_rate_per_hr) or 0.0) > 0.0
    ]
    active_accrued_delta = compute_live_lease_accrual(accruing, now_utc=ref_now)
    active_burn_rate_per_hr = sum(
        _finite_float(lease.burn_rate_per_hr) or 0.0 for lease in accruing
    )
    return active_accrued_delta, active_burn_rate_per_hr


def _serialize_lease_with_live(
    lease: LeaseRecord,
    now: datetime,
    branch_by_id: Mapping[str, BranchRecord] | None = None,
) -> dict[str, Any]:
    data = lease.model_dump(mode="json")
    data["live_estimated_cost"] = _lease_live_estimated_cost(lease, now)
    bid = lease.branch_id
    branch = branch_by_id.get(bid) if (bid is not None and branch_by_id is not None) else None
    data["branch_id"] = bid
    data["branch_name"] = branch.display_name if branch is not None else None
    data["branch_color_hex"] = branch_color_hex(branch.color_slot) if branch is not None else None
    return data


def _format_wait_duration(seconds: float) -> str:
    total = max(0, round(seconds))
    if total < 60:
        return f"{total}s"
    if total < 3600:
        minutes, secs = divmod(total, 60)
        return f"{minutes}m{secs:02d}s"
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    return f"{hours}h{minutes:02d}m{secs:02d}s"


def _refresh_capacity_wait_elapsed(
    raw: Mapping[str, Any],
    ref_now: datetime,
) -> dict[str, Any]:
    data = dict(raw)
    started_dt = _parse_iso_utc(
        str(data["started_at"]) if data.get("started_at") is not None else None
    )
    if started_dt is not None:
        data["elapsed_wait_s"] = round(max(0.0, (ref_now - started_dt).total_seconds()), 1)
    else:
        existing_elapsed = _finite_float(data.get("elapsed_wait_s"))
        data["elapsed_wait_s"] = round(max(0.0, existing_elapsed or 0.0), 1)
    data["ccu_cost"] = 0.0
    data["burn_rate_per_hr"] = 0.0

    raw_waits = data.get("active_waits")
    if isinstance(raw_waits, list):
        refreshed_waits: list[dict[str, Any]] = []
        for entry in raw_waits:
            if not isinstance(entry, Mapping):
                continue
            item = dict(entry)
            item_started = _parse_iso_utc(
                str(item["started_at"]) if item.get("started_at") is not None else None
            )
            if item_started is not None:
                item["elapsed_wait_s"] = round(
                    max(0.0, (ref_now - item_started).total_seconds()), 1
                )
            else:
                item_elapsed = _finite_float(item.get("elapsed_wait_s"))
                item["elapsed_wait_s"] = round(max(0.0, item_elapsed or 0.0), 1)
            item["ccu_cost"] = 0.0
            item["burn_rate_per_hr"] = 0.0
            refreshed_waits.append(item)
        data["active_waits"] = refreshed_waits
    return data


def _read_capacity_wait_sync(
    paths: LabPaths,
    now_utc: datetime | None = None,
) -> dict[str, Any] | None:
    """Safely read and validate `run/capacity_wait.json`, returning `None` if absent/invalid."""
    if os.path.islink(paths.run_dir) or not paths.run_dir.is_dir():
        return None
    wait_path = paths.run_dir / _CAPACITY_WAIT_FILENAME
    if os.path.islink(wait_path) or not wait_path.exists():
        return None
    raw_text = _safe_read_contained_text(
        paths.run_dir,
        wait_path,
        forbidden_roots=(paths.sealed_dir, paths.worktree_dir),
        max_bytes=_MAX_LIVE_JOB_JSON_BYTES,
    )
    if not raw_text:
        return None
    try:
        parsed = CapacityWaitStatus.model_validate_json(raw_text)
    except (ValueError, TypeError):
        return None
    if parsed.state != "WAITING_FOR_CAPACITY":
        return None
    ref_now = _normalize_utc(now_utc) if now_utc is not None else datetime.now(UTC)
    return _refresh_capacity_wait_elapsed(parsed.model_dump(mode="json"), ref_now)


def _get_lab_leases_sync(paths: LabPaths) -> dict[str, Any]:
    policy = _load_display_policy(paths)
    lab_id = policy.lab_id if policy is not None else paths.lab_home.name
    all_leases, live_leases, _lease_cost = _load_lab_leases(paths, lab_id)

    mirrors: list[CheckpointMirrorRecord] = []
    branches: list[BranchRecord] = []
    conn = _open_ro_sqlite(paths.db_path)
    if conn is not None:
        try:
            tables = _ro_table_names(conn)
            mirrors = _ro_list_mirrors(conn, tables)
            branches = _sort_branches(_ro_list_branches(conn, tables))
        finally:
            conn.close()

    branch_by_id = {b.branch_id: b for b in branches}
    now_utc = datetime.now(UTC)
    accrued_delta, burn_rate = _compute_live_lease_accrual(all_leases, now_utc)
    serialized_leases = [
        _serialize_lease_with_live(lease, now_utc, branch_by_id) for lease in all_leases
    ]
    serialized_live = [
        _serialize_lease_with_live(lease, now_utc, branch_by_id) for lease in live_leases
    ]
    live_total_estimated_cost = sum(
        float(item["live_estimated_cost"]) for item in serialized_leases
    )
    capacity_wait = _read_capacity_wait_sync(paths, now_utc)

    mirrors_desc = [_format_mirror_record(m) for m in reversed(mirrors)]
    return {
        "lab_id": lab_id,
        "leases": serialized_leases,
        "active_leases": serialized_live,
        "live_total_estimated_cost": live_total_estimated_cost,
        "active_lease_accrued_cost": accrued_delta,
        "active_burn_rate_per_hr": burn_rate,
        "capacity_wait": capacity_wait,
        "checkpoint_mirrors": mirrors_desc,
        "last_checkpoint_mirror": mirrors_desc[0] if mirrors_desc else None,
    }


async def get_lab_leases(labs_root: Path, lab_id: str) -> dict[str, Any]:
    """Return active and historical leases for `lab_id` plus recent checkpoint mirrors."""
    paths = await asyncio.to_thread(resolve_lab_paths, labs_root, lab_id)
    leases_payload, (is_active, _phase) = await asyncio.gather(
        asyncio.to_thread(_get_lab_leases_sync, paths),
        probe_lab_active(paths),
    )
    if not is_active:
        leases_payload["capacity_wait"] = None
    return leases_payload


def _get_lab_egress_sync(paths: LabPaths) -> dict[str, Any]:
    policy = _load_display_policy(paths)
    lab_id = policy.lab_id if policy is not None else paths.lab_home.name

    rows: list[EgressAuditRecord] = []
    conn = _open_ro_sqlite(paths.db_path)
    if conn is not None:
        try:
            tables = _ro_table_names(conn)
            rows = _ro_list_egress(conn, tables)
        finally:
            conn.close()

    allowed_domains: Counter[str] = Counter()
    blocked_domains: Counter[str] = Counter()
    domain_counts: dict[str, dict[str, int]] = {}
    allowed_count = 0
    blocked_count = 0

    for rec in rows:
        bucket = domain_counts.setdefault(rec.domain, {"total": 0, "allowed": 0, "blocked": 0})
        bucket["total"] += 1
        if rec.allowed:
            allowed_count += 1
            allowed_domains[rec.domain] += 1
            bucket["allowed"] += 1
        else:
            blocked_count += 1
            blocked_domains[rec.domain] += 1
            bucket["blocked"] += 1

    serialized = [rec.model_dump(mode="json") for rec in rows]
    return {
        "lab_id": lab_id,
        "egress_profile": policy.egress_profile.value if policy is not None else "offline",
        "total_requests": len(rows),
        "allowed_count": allowed_count,
        "blocked_count": blocked_count,
        "denied_count": blocked_count,
        "allowed_domains": dict(allowed_domains),
        "blocked_domains": dict(blocked_domains),
        "domain_counts": domain_counts,
        "rows": serialized,
        "records": serialized,
    }


async def get_lab_egress(labs_root: Path, lab_id: str) -> dict[str, Any]:
    """Return `egress_audit` rows and aggregate allowed/blocked domain counts."""
    paths = await asyncio.to_thread(resolve_lab_paths, labs_root, lab_id)
    return await asyncio.to_thread(_get_lab_egress_sync, paths)


def _select_reap_local_sandbox() -> tuple[Any | None, str | None]:
    """Select BwrapSandbox or ApptainerSandbox (via WEAVE_SANDBOX_SIF) for local reap."""
    bwrap_err: str | None = None
    try:
        bwrap = BwrapSandbox()
        if bwrap.is_available():
            return bwrap, None
    except Exception as exc:
        bwrap_err = str(exc)

    env_sif = os.environ.get("WEAVE_SANDBOX_SIF", "").strip()
    if env_sif:
        try:
            sif_path = Path(env_sif).expanduser()
            apptainer = ApptainerSandbox(sif_path=sif_path)
            if apptainer.is_available():
                return apptainer, None
            apptainer_err = f"ApptainerSandbox unavailable for WEAVE_SANDBOX_SIF={sif_path}"
        except Exception as exc:
            apptainer_err = f"ApptainerSandbox init failed for {env_sif!r}: {exc}"
    else:
        apptainer_err = "WEAVE_SANDBOX_SIF is not set"

    detail = (
        f"BwrapSandbox unavailable ({bwrap_err}); {apptainer_err}"
        if bwrap_err
        else f"BwrapSandbox unavailable; {apptainer_err}"
    )
    return None, detail


def _reap_offline_lab_leases_sync(paths: LabPaths) -> dict[str, Any]:
    policy = _load_display_policy(paths)
    lab_id = policy.lab_id if policy is not None else paths.lab_home.name
    if os.path.islink(paths.global_leases_db) or not paths.global_leases_db.is_file():
        return {
            "ok": True,
            "lab_id": lab_id,
            "command": "reap",
            "mode": "global_leases_fallback",
            "reaped": [],
            "skipped_connector_error": [],
            "connector_errors": {},
            "remaining_live_leases": 0,
        }

    gdb = GlobalLeaseDB(paths.global_leases_db)
    try:
        live_leases = gdb.list_live_leases(lab_id=lab_id)
        if not live_leases:
            return {
                "ok": True,
                "lab_id": lab_id,
                "command": "reap",
                "mode": "global_leases_fallback",
                "reaped": [],
                "skipped_connector_error": [],
                "connector_errors": {},
                "remaining_live_leases": 0,
            }

        connectors: dict[str, ComputeConnector] = {}
        connector_errors: dict[str, str] = {}
        for backend in sorted({lease.backend for lease in live_leases}):
            if backend == "local":
                sandbox, sandbox_err = _select_reap_local_sandbox()
                if sandbox is None:
                    connector_errors["local"] = (
                        sandbox_err or "No local sandbox backend available"
                    )
                    continue
                try:
                    connectors["local"] = get_connector(
                        "local",
                        sandbox,
                        state_root=paths.global_leases_db.parent / "reap_scratch",
                    )
                except Exception as exc:
                    connector_errors["local"] = str(exc)
                continue
            try:
                connectors[backend] = get_connector(backend)
            except Exception as exc:
                connector_errors[backend] = str(exc)

        mgr = LeaseManager(
            gdb,
            lab_id,
            connectors,
            max_budget=max(
                sum(max(float(ls.max_budget), float(ls.estimated_cost)) for ls in live_leases),
                1.0,
            ),
            reserve_budget=0.0,
            auto_start_reaper=False,
        )
        reaped: list[str] = []
        skipped_connector_error: list[str] = []
        for lease in live_leases:
            if lease.backend not in connectors:
                connector_errors.setdefault(
                    lease.backend,
                    f"Backend connector {lease.backend!r} unavailable",
                )
                skipped_connector_error.append(lease.lease_id)
                continue
            if mgr.terminate_lease(lease.lease_id, final_state=LeaseState.TERMINATED):
                reaped.append(lease.lease_id)
        remaining = len(gdb.list_live_leases(lab_id=lab_id))
        return {
            "ok": len(skipped_connector_error) == 0,
            "lab_id": lab_id,
            "command": "reap",
            "mode": "global_leases_fallback",
            "reaped": reaped,
            "skipped_connector_error": skipped_connector_error,
            "connector_errors": connector_errors,
            "remaining_live_leases": remaining,
        }
    finally:
        gdb.close()


async def stop_lab(labs_root: Path, lab_id: str) -> dict[str, Any]:
    """Send `stop` over `control.sock` for a live lab daemon."""
    paths = await asyncio.to_thread(resolve_lab_paths, labs_root, lab_id)
    policy = await asyncio.to_thread(_load_display_policy, paths)
    resolved_id = policy.lab_id if policy is not None else paths.lab_home.name
    resp = await send_control_command(
        paths.run_dir / "control.sock",
        "stop",
        params={"reason": "web_stop"},
        timeout_s=_CONTROL_STOP_TIMEOUT_S,
    )
    if resp is None:
        return {
            "ok": False,
            "lab_id": resolved_id,
            "command": "stop",
            "active": False,
            "message": "Lab daemon is not active",
        }
    return {
        "ok": bool(resp.get("ok", True)),
        "lab_id": resolved_id,
        "command": "stop",
        "active": True,
        "response": resp,
    }


async def reap_lab(labs_root: Path, lab_id: str) -> dict[str, Any]:
    """Send `reap` over `control.sock` when live, else reap orphaned leases via `GlobalLeaseDB`."""
    paths = await asyncio.to_thread(resolve_lab_paths, labs_root, lab_id)
    policy = await asyncio.to_thread(_load_display_policy, paths)
    resolved_id = policy.lab_id if policy is not None else paths.lab_home.name
    resp = await send_control_command(
        paths.run_dir / "control.sock",
        "reap",
        params={},
        timeout_s=_CONTROL_REAP_TIMEOUT_S,
    )
    if resp is not None:
        return {
            "ok": bool(resp.get("ok", True)),
            "lab_id": resolved_id,
            "command": "reap",
            "mode": "control_sock",
            "reaped": list(resp.get("reaped", [])),
            "response": resp,
        }
    return await asyncio.to_thread(_reap_offline_lab_leases_sync, paths)


def _get_lab_steering_sync(paths: LabPaths) -> dict[str, Any]:
    policy = _load_display_policy(paths)
    lab_id = policy.lab_id if policy is not None else paths.lab_home.name
    notes: list[dict[str, Any]] = []
    conn = _open_ro_sqlite(paths.db_path)
    if conn is not None:
        try:
            tables = _ro_table_names(conn)
            notes = _ro_list_steering_notes(conn, tables)
        finally:
            conn.close()
    return {
        "lab_id": lab_id,
        "notes": notes,
        "max_compute_budget": float(policy.max_compute_budget) if policy is not None else 0.0,
        "max_val_evals": int(policy.max_val_evals) if policy is not None else 0,
        "budget_unit": policy.budget_unit if policy is not None else "ccu",
    }


async def get_lab_steering(labs_root: Path, lab_id: str) -> dict[str, Any]:
    """Return read-only steering inbox notes and current budget/eval ceilings for `lab_id`."""
    paths = await asyncio.to_thread(resolve_lab_paths, labs_root, lab_id)
    data, (is_active, _phase) = await asyncio.gather(
        asyncio.to_thread(_get_lab_steering_sync, paths),
        probe_lab_active(paths),
    )
    return {**data, "active": is_active}


_ALLOWED_STEER_KEYS: frozenset[str] = frozenset(
    {
        "note",
        "author",
        "target_branch",
        "add_budget",
        "max_compute_budget",
        "add_evals",
        "max_val_evals",
        "reason",
    }
)


def _validate_steer_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(payload, Mapping):
        raise SteerValidationError("Request body must be a JSON object")
    extra_keys = sorted(set(payload.keys()) - _ALLOWED_STEER_KEYS)
    if extra_keys:
        raise SteerValidationError(
            f"Unsupported steer parameter(s): {', '.join(str(k) for k in extra_keys)}"
        )

    clean: dict[str, Any] = {}
    raw_note = payload.get("note")
    if raw_note is not None:
        if not isinstance(raw_note, str):
            raise SteerValidationError("note must be a string")
        if "\x00" in raw_note:
            raise SteerValidationError("note cannot contain NUL bytes")
        stripped = raw_note.strip()
        if not stripped:
            raise SteerValidationError("Steering note cannot be empty")
        if len(stripped.encode("utf-8")) > 16_384:
            raise SteerValidationError("Steering note exceeds 16384 UTF-8 bytes")
        clean["note"] = stripped

    raw_author = payload.get("author")
    if raw_author is not None:
        if not isinstance(raw_author, str):
            raise SteerValidationError("author must be a string")
        if "\x00" in raw_author or not raw_author.strip():
            raise SteerValidationError("author must be a non-empty string without NUL bytes")
        clean_author = raw_author.strip()
        if len(clean_author) > _MAX_STEER_AUTHOR_CHARS:
            raise SteerValidationError(
                f"author exceeds {_MAX_STEER_AUTHOR_CHARS} characters"
            )
        clean["author"] = clean_author

    raw_branch = payload.get("target_branch")
    if raw_branch is not None:
        if not isinstance(raw_branch, str):
            raise SteerValidationError("target_branch must be a string")
        if "\x00" in raw_branch:
            raise SteerValidationError("target_branch cannot contain NUL bytes")
        stripped_branch = raw_branch.strip()
        if stripped_branch:
            if len(stripped_branch) > _MAX_STEER_BRANCH_CHARS:
                raise SteerValidationError(
                    f"target_branch exceeds {_MAX_STEER_BRANCH_CHARS} characters"
                )
            try:
                validate_branch_id(stripped_branch)
            except ValueError as exc:
                raise SteerValidationError(str(exc)) from exc
            clean["target_branch"] = stripped_branch

    raw_reason = payload.get("reason")
    if raw_reason is not None:
        if not isinstance(raw_reason, str):
            raise SteerValidationError("reason must be a string")
        if "\x00" in raw_reason:
            raise SteerValidationError("reason cannot contain NUL bytes")
        clean_reason = raw_reason.strip()
        if len(clean_reason) > _MAX_STEER_REASON_CHARS:
            raise SteerValidationError(
                f"reason exceeds {_MAX_STEER_REASON_CHARS} characters"
            )
        clean["reason"] = clean_reason

    add_budget = payload.get("add_budget")
    max_budget = payload.get("max_compute_budget")
    if add_budget is not None and max_budget is not None:
        raise SteerValidationError("Specify either add_budget or max_compute_budget, not both")
    for key, val in (("add_budget", add_budget), ("max_compute_budget", max_budget)):
        if val is not None:
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                raise SteerValidationError(f"{key} must be a finite number > 0")
            fval = float(val)
            if not math.isfinite(fval) or fval <= 0.0:
                raise SteerValidationError(f"{key} must be finite and > 0")
            if fval > _MAX_STEER_BUDGET:
                raise SteerValidationError(
                    f"{key} exceeds maximum allowed ceiling ({_MAX_STEER_BUDGET:g})"
                )
            clean[key] = fval

    add_evals = payload.get("add_evals")
    max_evals = payload.get("max_val_evals")
    if add_evals is not None and max_evals is not None:
        raise SteerValidationError("Specify either add_evals or max_val_evals, not both")
    for key, val in (("add_evals", add_evals), ("max_val_evals", max_evals)):
        if val is not None:
            if isinstance(val, bool) or not isinstance(val, int) or int(val) < 1:
                raise SteerValidationError(f"{key} must be an integer >= 1")
            ival = int(val)
            if ival > _MAX_STEER_EVALS:
                raise SteerValidationError(
                    f"{key} exceeds maximum allowed ceiling ({_MAX_STEER_EVALS})"
                )
            clean[key] = ival

    has_topup = any(
        k in clean for k in ("add_budget", "max_compute_budget", "add_evals", "max_val_evals")
    )
    if "note" not in clean and not has_topup:
        raise SteerValidationError("steer requires a non-empty 'note' and/or a budget/eval top-up")
    return clean


async def steer_lab(
    labs_root: Path,
    lab_id: str,
    payload: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate and forward a live steering command to `LabDaemon` via `control.sock`."""
    paths = await asyncio.to_thread(resolve_lab_paths, labs_root, lab_id)
    clean_params = _validate_steer_payload(payload)
    resp = await send_control_command(
        paths.run_dir / "control.sock",
        "steer",
        params=clean_params,
        timeout_s=_CONTROL_STOP_TIMEOUT_S,
    )
    if resp is None:
        raise LabOfflineError("Lab daemon is not active")
    if not resp.get("ok"):
        raise SteerValidationError(str(resp.get("error") or "Steering request rejected"))
    return resp


# ---------------------------------------------------------------------------
# SSE Event Stream (live control.sock pub/sub + SQLite fallback polling)
# ---------------------------------------------------------------------------


def _format_sse_event(event_type: str, payload: Mapping[str, Any]) -> str:
    clean_type = event_type.replace("\r", "").replace("\n", "").strip() or "message"
    encoded = json.dumps(dict(payload), separators=(",", ":"), allow_nan=False, default=str)
    return f"event: {clean_type}\ndata: {encoded}\n\n"


def _scan_live_jobs_signatures(paths: LabPaths) -> dict[str, tuple[int, int]]:
    """Return `{filename: (mtime_ns, size)}` for non-symlink files in Zone 1 `live_jobs/`."""
    live_dir = paths.live_jobs_dir
    if not live_dir.is_dir() or os.path.islink(live_dir):
        return {}
    sigs: dict[str, tuple[int, int]] = {}
    with contextlib.suppress(OSError):
        for entry in os.scandir(live_dir):
            name = entry.name
            if name.startswith(".") or not (name.endswith(".json") or name.endswith(".log")):
                continue
            try:
                if entry.is_symlink() or not entry.is_file(follow_symlinks=False):
                    continue
                st = entry.stat(follow_symlinks=False)
                sigs[name] = (int(st.st_mtime_ns), int(st.st_size))
            except OSError:
                continue
    return sigs


def _scan_capacity_wait_signature(paths: LabPaths) -> tuple[int, int] | None:
    """Return `(mtime_ns, size)` for non-symlink `run/capacity_wait.json`, or `None`."""
    if not paths.run_dir.is_dir() or os.path.islink(paths.run_dir):
        return None
    wait_path = paths.run_dir / _CAPACITY_WAIT_FILENAME
    try:
        st = os.lstat(wait_path)
    except OSError:
        return None
    if not stat.S_ISREG(st.st_mode):
        return None
    return (int(st.st_mtime_ns), int(st.st_size))


class _RoDbVersionWatcher:
    """Thread-safe read-only SQLite watcher gating idle polls via `PRAGMA data_version`."""

    def __init__(self, db_path: Path) -> None:
        self._db_path = db_path
        self._lock = threading.Lock()
        self._closed = False
        self._conn: sqlite3.Connection | None = None
        self._inode: tuple[int, int] | None = None
        self._last_data_version: int | None = None

    @property
    def closed(self) -> bool:
        with self._lock:
            return self._closed

    def _current_inode(self) -> tuple[int, int] | None:
        try:
            st = os.lstat(self._db_path)
        except OSError:
            return None
        if not stat.S_ISREG(st.st_mode):
            return None
        return (int(st.st_dev), int(st.st_ino))

    @staticmethod
    def _read_data_version(conn: sqlite3.Connection) -> int | None:
        try:
            row = conn.execute("PRAGMA data_version").fetchone()
            return int(row[0]) if row is not None else None
        except sqlite3.Error:
            return None

    def _close_conn_locked(self) -> None:
        """Close any cached connection while `self._lock` is already held."""
        if self._conn is not None:
            with contextlib.suppress(Exception):
                self._conn.close()
            self._conn = None
        self._inode = None
        self._last_data_version = None

    @contextlib.contextmanager
    def locked_connection_if_changed(
        self,
        *,
        force_reopen: bool = False,
    ) -> Iterator[tuple[sqlite3.Connection | None, bool]]:
        """Hold `self._lock` across version checks and caller read queries.

        Yields `(conn, changed)`:
        - `(None, False)` once closed, or when the DB is missing/unopenable.
        - `(conn, False)` when the DB inode and `PRAGMA data_version` are unchanged.
        - `(conn, True)` when freshly opened or external writes changed `data_version`.
        - `(None, True)` when `PRAGMA data_version` failed and the cached handle was dropped.
        """
        with self._lock:
            if self._closed:
                yield None, False
                return
            if force_reopen:
                self._close_conn_locked()
            inode = self._current_inode()
            if inode is None:
                self._close_conn_locked()
                yield None, False
                return
            if self._conn is None or self._inode != inode:
                self._close_conn_locked()
                conn = _open_ro_sqlite(self._db_path, check_same_thread=False)
                if conn is None:
                    yield None, False
                    return
                self._conn = conn
                self._inode = inode
                self._last_data_version = self._read_data_version(conn)
                yield conn, True
                return
            dv = self._read_data_version(self._conn)
            if dv is None:
                self._close_conn_locked()
                yield None, True
                return
            if self._last_data_version is not None and dv == self._last_data_version:
                yield self._conn, False
                return
            self._last_data_version = dv
            yield self._conn, True

    def close(self) -> None:
        """Permanently close this watcher and its cached SQLite connection under `self._lock`."""
        with self._lock:
            self._closed = True
            self._close_conn_locked()


@contextlib.contextmanager
def _poller_db_connection(
    db_path: Path,
    watcher: _RoDbVersionWatcher | None,
    *,
    force_reopen: bool = False,
) -> Iterator[tuple[sqlite3.Connection | None, bool]]:
    """Acquire a read-only SQLite connection, keeping `watcher._lock` held when pooled."""
    if watcher is not None:
        with watcher.locked_connection_if_changed(force_reopen=force_reopen) as result:
            yield result
        return
    owned_conn = _open_ro_sqlite(db_path)
    try:
        yield owned_conn, True
    finally:
        if owned_conn is not None:
            owned_conn.close()


def _ro_max_pk(conn: sqlite3.Connection, tables: set[str], table: str, pk_col: str) -> int:
    if table not in tables:
        return 0
    with contextlib.suppress(sqlite3.Error):
        row = conn.execute(f"SELECT COALESCE(MAX({pk_col}), 0) FROM {table}").fetchone()
        return int(row[0]) if row is not None else 0
    return 0


def _init_poll_cursor_sync(
    paths: LabPaths,
    lab_id: str,
    *,
    db_watcher: _RoDbVersionWatcher | None = None,
    lease_watcher: _RoDbVersionWatcher | None = None,
) -> dict[str, Any]:
    cursor: dict[str, Any] = {
        "eval_id": 0,
        "decision_id": 0,
        "turn_id": 0,
        "egress_id": 0,
        "mirrors": set(),
        "leases": {},
        "branches": {},
        "max_round_id": 0,
        "completed_rounds": set(),
        "steering_note_id": 0,
        "live_jobs": _scan_live_jobs_signatures(paths),
        "capacity_wait": _scan_capacity_wait_signature(paths),
    }
    with _poller_db_connection(paths.db_path, db_watcher, force_reopen=True) as (conn, _):
        if conn is not None:
            tables = _ro_table_names(conn)
            cursor["eval_id"] = _ro_max_pk(conn, tables, "evals", "eval_id")
            cursor["decision_id"] = _ro_max_pk(conn, tables, "decisions", "decision_id")
            cursor["turn_id"] = _ro_max_pk(conn, tables, "turns", "id")
            cursor["egress_id"] = _ro_max_pk(conn, tables, "egress_audit", "audit_id")
            cursor["steering_note_id"] = _ro_max_pk(conn, tables, "steering_notes", "note_id")
            mirrors = _ro_list_mirrors(conn, tables)
            branches = _ro_list_branches(conn, tables)
            rounds = _ro_list_rounds(conn, tables)
            cursor["mirrors"] = {
                (m.mirror_id, m.synced_at.isoformat(), m.verified) for m in mirrors
            }
            cursor["branches"] = {b.branch_id: b.state.value for b in branches}
            cursor["max_round_id"] = max((r.round_id for r in rounds), default=0)
            by_round: dict[int, list[RoundAllocation]] = {}
            for alloc in rounds:
                by_round.setdefault(alloc.round_id, []).append(alloc)
            cursor["completed_rounds"] = {
                rid
                for rid, allocs in by_round.items()
                if allocs and all(a.status in {"completed", "pruned", "failed"} for a in allocs)
            }

    if lease_watcher is not None:
        with lease_watcher.locked_connection_if_changed(force_reopen=True) as (gconn, _):
            leases = _load_lab_leases_from_conn(gconn, lab_id)[0] if gconn is not None else []
    else:
        leases, _live, _cost = _load_lab_leases(paths, lab_id)
    cursor["leases"] = {
        ls.lease_id: (ls.state.value, ls.estimated_cost, ls.last_activity_at.isoformat())
        for ls in leases
    }
    return cursor


def _poll_sqlite_changes_sync(
    paths: LabPaths,
    lab_id: str,
    cursor: dict[str, Any],
    *,
    db_watcher: _RoDbVersionWatcher | None = None,
    lease_watcher: _RoDbVersionWatcher | None = None,
) -> list[tuple[str, dict[str, Any]]]:
    events: list[tuple[str, dict[str, Any]]] = []
    with _poller_db_connection(paths.db_path, db_watcher) as (conn, db_changed):
        if conn is not None and db_changed:
            tables = _ro_table_names(conn)
            for ev in _ro_list_evals(conn, tables, after_eval_id=int(cursor["eval_id"])):
                if ev.eval_id > cursor["eval_id"]:
                    cursor["eval_id"] = ev.eval_id
                    events.append(
                        (
                            "eval",
                            {
                                "event_type": "eval",
                                "lab_id": lab_id,
                                "message": (
                                    f"Eval #{ev.eval_id} ({ev.phase}): "
                                    f"{ev.primary_metric}={ev.primary_score}"
                                ),
                                "data": ev.model_dump(mode="json"),
                                "timestamp": ev.created_at.isoformat(),
                            },
                        )
                    )

            for dec in _ro_list_decisions(
                conn, tables, after_decision_id=int(cursor["decision_id"])
            ):
                dec_id = dec.decision_id or 0
                if dec_id > cursor["decision_id"]:
                    cursor["decision_id"] = dec_id
                    events.append(
                        (
                            "decision",
                            {
                                "event_type": "decision",
                                "lab_id": lab_id,
                                "message": f"Decision {dec.action.value}",
                                "data": dec.model_dump(mode="json"),
                                "timestamp": dec.created_at.isoformat(),
                            },
                        )
                    )

            turn_rows: list[sqlite3.Row] = []
            if "turns" in tables:
                with contextlib.suppress(sqlite3.Error):
                    turn_rows = conn.execute(
                        """
                        SELECT id, event_type, lab_id, episode_id, turn_index,
                               isolation_tier, message, data_json, timestamp
                        FROM turns
                        WHERE id > ?
                        ORDER BY id ASC
                        """,
                        (cursor["turn_id"],),
                    ).fetchall()
            for r in turn_rows:
                cursor["turn_id"] = int(r["id"])
                ev_type = str(r["event_type"])
                events.append(
                    (
                        ev_type,
                        {
                            "event_type": ev_type,
                            "lab_id": str(r["lab_id"]),
                            "episode_id": (
                                int(r["episode_id"]) if r["episode_id"] is not None else None
                            ),
                            "turn_index": (
                                int(r["turn_index"]) if r["turn_index"] is not None else None
                            ),
                            "isolation_tier": str(r["isolation_tier"]),
                            "message": str(r["message"]),
                            "data": _safe_json_loads(str(r["data_json"])),
                            "timestamp": str(r["timestamp"]),
                        },
                    )
                )

            for rec in _ro_list_egress(
                conn, tables, after_audit_id=int(cursor["egress_id"])
            ):
                aid = rec.audit_id or 0
                if aid > cursor["egress_id"]:
                    cursor["egress_id"] = aid
                    events.append(
                        (
                            "egress",
                            {
                                "event_type": "egress",
                                "lab_id": lab_id,
                                "message": f"{rec.method} {rec.domain}",
                                "data": rec.model_dump(mode="json"),
                                "timestamp": rec.timestamp.isoformat(),
                            },
                        )
                    )

            for mir in _ro_list_mirrors(conn, tables):
                key = (mir.mirror_id, mir.synced_at.isoformat(), mir.verified)
                if key not in cursor["mirrors"]:
                    cursor["mirrors"].add(key)
                    events.append(
                        (
                            "checkpoint_mirror",
                            {
                                "event_type": "checkpoint_mirror",
                                "lab_id": lab_id,
                                "message": f"Mirrored {mir.file_count} file(s)",
                                "data": _format_mirror_record(mir),
                                "timestamp": mir.synced_at.isoformat(),
                            },
                        )
                    )

            prev_branches = cursor.setdefault("branches", {})
            for br in _ro_list_branches(conn, tables):
                prev_state = prev_branches.get(br.branch_id)
                if prev_state is None:
                    prev_branches[br.branch_id] = br.state.value
                    events.append(
                        (
                            "portfolio_branch_created",
                            {
                                "event_type": "portfolio_branch_created",
                                "lab_id": lab_id,
                                "branch_id": br.branch_id,
                                "message": f"Created branch {br.display_name}",
                                "data": br.model_dump(mode="json"),
                                "timestamp": br.created_at.isoformat(),
                            },
                        )
                    )
                elif prev_state != br.state.value:
                    prev_branches[br.branch_id] = br.state.value
                    if br.state == BranchState.PRUNED:
                        events.append(
                            (
                                "portfolio_branch_pruned",
                                {
                                    "event_type": "portfolio_branch_pruned",
                                    "lab_id": lab_id,
                                    "branch_id": br.branch_id,
                                    "message": f"Pruned branch {br.display_name}",
                                    "data": br.model_dump(mode="json"),
                                    "timestamp": br.updated_at.isoformat(),
                                },
                            )
                        )

            rounds = _ro_list_rounds(conn, tables)
            if rounds:
                max_rid = max(r.round_id for r in rounds)
                if max_rid > int(cursor.get("max_round_id", 0)):
                    cursor["max_round_id"] = max_rid
                    events.append(
                        (
                            "portfolio_round_started",
                            {
                                "event_type": "portfolio_round_started",
                                "lab_id": lab_id,
                                "round_id": max_rid,
                                "message": f"Started portfolio round {max_rid}",
                                "data": {"round_id": max_rid},
                                "timestamp": datetime.now(UTC).isoformat(),
                            },
                        )
                    )
                by_round: dict[int, list[RoundAllocation]] = {}
                for alloc in rounds:
                    by_round.setdefault(alloc.round_id, []).append(alloc)
                completed_rounds = cursor.setdefault("completed_rounds", set())
                for rid, allocs in sorted(by_round.items()):
                    if (
                        rid not in completed_rounds
                        and allocs
                        and all(a.status in {"completed", "pruned", "failed"} for a in allocs)
                    ):
                        completed_rounds.add(rid)
                        events.append(
                            (
                                "portfolio_round_completed",
                                {
                                    "event_type": "portfolio_round_completed",
                                    "lab_id": lab_id,
                                    "round_id": rid,
                                    "message": f"Completed portfolio round {rid}",
                                    "data": {"round_id": rid},
                                    "timestamp": datetime.now(UTC).isoformat(),
                                },
                            )
                        )

            for note in _ro_list_steering_notes(
                conn, tables, after_note_id=int(cursor.get("steering_note_id", 0))
            ):
                nid = int(note["note_id"] or 0)
                if nid > int(cursor.get("steering_note_id", 0)):
                    cursor["steering_note_id"] = nid
                    events.append(
                        (
                            "steering_note",
                            {
                                "event_type": "steering_note",
                                "lab_id": lab_id,
                                "branch_id": note.get("target_branch"),
                                "message": f"Operator steering note #{nid}",
                                "data": note,
                                "timestamp": note["created_at"],
                            },
                        )
                    )

    leases_changed = True
    all_leases: list[LeaseRecord] = []
    if lease_watcher is not None:
        with lease_watcher.locked_connection_if_changed() as (gconn, leases_changed):
            if gconn is not None and leases_changed:
                all_leases = _load_lab_leases_from_conn(gconn, lab_id)[0]
    else:
        all_leases, _live_leases, _lease_cost = _load_lab_leases(paths, lab_id)
    if leases_changed:
        for ls in all_leases:
            sig = (ls.state.value, ls.estimated_cost, ls.last_activity_at.isoformat())
            if cursor["leases"].get(ls.lease_id) != sig:
                cursor["leases"][ls.lease_id] = sig
                events.append(
                    (
                        "lease",
                        {
                            "event_type": "lease",
                            "lab_id": lab_id,
                            "message": f"Lease {ls.lease_id} -> {ls.state.value}",
                            "data": ls.model_dump(mode="json"),
                            "timestamp": ls.last_activity_at.isoformat(),
                        },
                    )
                )

    live_sigs = _scan_live_jobs_signatures(paths)
    prev_live_sigs = cursor.get("live_jobs")
    if prev_live_sigs != live_sigs:
        changed = sorted(
            name
            for name, sig in live_sigs.items()
            if not isinstance(prev_live_sigs, Mapping) or prev_live_sigs.get(name) != sig
        )
        cursor["live_jobs"] = live_sigs
        if changed:
            events.append(
                (
                    "job_telemetry",
                    {
                        "event_type": "job_telemetry",
                        "lab_id": lab_id,
                        "message": "Live job telemetry updated",
                        "data": {"changed_files": changed},
                        "timestamp": datetime.now(UTC).isoformat(),
                    },
                )
            )

    wait_sig = _scan_capacity_wait_signature(paths)
    if cursor.get("capacity_wait") != wait_sig:
        cursor["capacity_wait"] = wait_sig
        wait_data = _read_capacity_wait_sync(paths)
        if wait_data is not None:
            pool_list = wait_data.get("pool") or []
            pool_txt = ", ".join(str(p) for p in pool_list) if pool_list else "default"
            wait_msg = f"Waiting for capacity ({pool_txt})"
        else:
            wait_msg = "Capacity wait cleared"
        events.append(
            (
                "capacity_wait",
                {
                    "event_type": "capacity_wait",
                    "lab_id": lab_id,
                    "message": wait_msg,
                    "data": wait_data if wait_data is not None else {"state": "CLEARED"},
                    "timestamp": datetime.now(UTC).isoformat(),
                },
            )
        )
    return events


async def _close_stream_writer(writer: asyncio.StreamWriter) -> None:
    writer.close()
    with contextlib.suppress(OSError, TimeoutError):
        await asyncio.wait_for(writer.wait_closed(), timeout=0.5)


async def _open_control_subscription(
    control_sock: Path,
) -> tuple[asyncio.StreamReader, asyncio.StreamWriter] | None:
    if not _is_valid_control_sock(control_sock):
        return None
    sub_payload: dict[str, Any] = {"action": "subscribe"}
    tok = _read_control_token(control_sock)
    if tok is not None:
        sub_payload["token"] = tok
    sub_line = (json.dumps(sub_payload, separators=(",", ":")) + "\n").encode("utf-8")
    writer: asyncio.StreamWriter | None = None
    try:
        async with asyncio.timeout(_CONTROL_CONNECT_TIMEOUT_S):
            reader, writer = await asyncio.open_unix_connection(
                str(control_sock),
                limit=_CONTROL_STREAM_LIMIT,
            )
            writer.write(sub_line)
            await writer.drain()
            raw_ack = await reader.readline()
            if not raw_ack:
                raise EOFError("Control socket closed before subscribe ack")
            ack = json.loads(raw_ack.decode("utf-8"))
            if not (isinstance(ack, dict) and ack.get("type") == "subscribed" and ack.get("ok")):
                raise ValueError("Invalid control socket subscribe ack")
            return reader, writer
    except (OSError, TimeoutError, EOFError, ValueError, UnicodeDecodeError, json.JSONDecodeError):
        if writer is not None:
            await _close_stream_writer(writer)
        return None


async def stream_lab_events(
    paths: LabPaths,
    *,
    is_disconnected: Any,
    stop_signal: Any,
    asyncio_stop: asyncio.Event | None = None,
    poll_interval_s: float = 1.0,
    keepalive_interval_s: float = 15.0,
) -> AsyncGenerator[str, None]:
    """Stream SSE events from `control.sock` when live, falling back to SQLite polling."""
    policy = await asyncio.to_thread(_load_display_policy, paths)
    lab_id = policy.lab_id if policy is not None else paths.lab_home.name
    control_sock = paths.run_dir / "control.sock"
    db_watcher = _RoDbVersionWatcher(paths.db_path)
    lease_watcher = _RoDbVersionWatcher(paths.global_leases_db)
    sub: tuple[asyncio.StreamReader, asyncio.StreamWriter] | None = None

    def _should_stop() -> bool:
        return bool(stop_signal.is_set()) or (asyncio_stop is not None and asyncio_stop.is_set())

    try:
        sub = await _open_control_subscription(control_sock)
        cursor = await asyncio.to_thread(
            _init_poll_cursor_sync,
            paths,
            lab_id,
            db_watcher=db_watcher,
            lease_watcher=lease_watcher,
        )
        if sub is not None:
            yield ": connected\n\n"
        else:
            yield ": connected (polling)\n\n"

        last_emit = asyncio.get_running_loop().time()

        while not _should_stop() and not await is_disconnected():
            if sub is not None:
                reader, writer = sub
                active_writer: asyncio.StreamWriter | None = writer
                try:
                    while not _should_stop() and not await is_disconnected():
                        read_task = asyncio.create_task(reader.readline())
                        wait_tasks: set[asyncio.Task[Any]] = {read_task}
                        stop_task: asyncio.Task[bool] | None = None
                        if asyncio_stop is not None:
                            stop_task = asyncio.create_task(asyncio_stop.wait())
                            wait_tasks.add(stop_task)
                        done, pending = await asyncio.wait(
                            wait_tasks,
                            timeout=min(keepalive_interval_s, 0.5),
                            return_when=asyncio.FIRST_COMPLETED,
                        )
                        for task in pending:
                            task.cancel()
                        if pending:
                            await asyncio.gather(*pending, return_exceptions=True)

                        if _should_stop() or await is_disconnected():
                            return

                        if read_task not in done:
                            now = asyncio.get_running_loop().time()
                            if now - last_emit >= keepalive_interval_s:
                                yield ": keepalive\n\n"
                                last_emit = now
                            continue

                        try:
                            raw_line = read_task.result()
                        except (OSError, ValueError):
                            raw_line = b""
                        if not raw_line:
                            # Control socket closed/errored; close and fall back to polling.
                            sub = None
                            if active_writer is not None:
                                await _close_stream_writer(active_writer)
                                active_writer = None
                            cursor = await asyncio.to_thread(
                                _init_poll_cursor_sync,
                                paths,
                                lab_id,
                                db_watcher=db_watcher,
                                lease_watcher=lease_watcher,
                            )
                            yield _format_sse_event(
                                "status",
                                {
                                    "lab_id": lab_id,
                                    "active": False,
                                    "reason": "daemon_disconnected",
                                },
                            )
                            last_emit = asyncio.get_running_loop().time()
                            break

                        try:
                            payload = json.loads(raw_line.decode("utf-8"))
                        except (UnicodeDecodeError, json.JSONDecodeError):
                            continue
                        if not isinstance(payload, Mapping):
                            continue
                        ev_type = str(payload.get("event_type") or payload.get("type") or "message")
                        yield _format_sse_event(ev_type, payload)
                        last_emit = asyncio.get_running_loop().time()
                finally:
                    sub = None
                    if active_writer is not None:
                        await _close_stream_writer(active_writer)
                continue

            # Polling mode: check if control.sock became live, otherwise poll SQLite WAL changes.
            sub = await _open_control_subscription(control_sock)
            if sub is not None:
                yield _format_sse_event("status", {"lab_id": lab_id, "active": True})
                last_emit = asyncio.get_running_loop().time()
                continue

            new_events = await asyncio.to_thread(
                _poll_sqlite_changes_sync,
                paths,
                lab_id,
                cursor,
                db_watcher=db_watcher,
                lease_watcher=lease_watcher,
            )
            if new_events:
                for ev_type, payload in new_events:
                    yield _format_sse_event(ev_type, payload)
                last_emit = asyncio.get_running_loop().time()
            else:
                now = asyncio.get_running_loop().time()
                if now - last_emit >= keepalive_interval_s:
                    yield ": keepalive\n\n"
                    last_emit = now

            if asyncio_stop is not None:
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(asyncio_stop.wait(), timeout=poll_interval_s)
            else:
                await asyncio.sleep(poll_interval_s)
    finally:
        def _close_watchers() -> None:
            try:
                db_watcher.close()
            finally:
                lease_watcher.close()

        try:
            close_fut = asyncio.get_running_loop().run_in_executor(None, _close_watchers)
        except RuntimeError:
            try:
                _close_watchers()
            finally:
                if sub is not None:
                    _reader, pending_writer = sub
                    pending_writer.close()
        else:
            try:
                await asyncio.shield(close_fut)
            except BaseException:
                # Under an already-cancelled task/AnyIO cancel scope, `await` raises
                # immediately while `close_fut` stays scheduled in the executor thread
                # to wait for any active poll lock before closing SQLite handles.
                if sub is not None:
                    _reader, pending_writer = sub
                    pending_writer.close()
                raise
            if sub is not None:
                _reader, pending_writer = sub
                await _close_stream_writer(pending_writer)


# ---------------------------------------------------------------------------
# Read-only Live Telemetry & Log Extraction (?mode=ro SQLite URI)
# ---------------------------------------------------------------------------

_DETACHED_JOB_RE = re.compile(
    r"Detached job started:\s*job_id=(?P<job_id>[A-Za-z0-9_.-]+)"
    r"(?:\s+backend=(?P<backend>[A-Za-z0-9_.-]+))?"
    r"(?:\s+state=(?P<state>[A-Za-z0-9_.-]+))?"
)
_CMD_WRAPPER_RE = re.compile(
    r"^(?:Duration:\s*[^\r\n]+\r?\n)?Command exited with code\s+-?\d+\.?\s*\r?\n"
    r"\s*(?:Command output:\s*\r?\n)?",
    re.IGNORECASE,
)
_MODEL_HEADER_RE = re.compile(
    r"\[model\]\s+(?P<arch>\S+).*?params=(?P<params>[\d,]+)(?:\s*\((?P<label>[^)]+)\))?"
)
_MODEL_FALLBACK_RE = re.compile(
    r"(?:^|[|,\s])(?:arch|model_name|model)\s*[:=]\s*(?![/~.])([A-Za-z][A-Za-z0-9_.-]{1,63})(?![A-Za-z0-9_./-])",
    re.IGNORECASE,
)
_PARAMS_FALLBACK_RE = re.compile(
    r"\bparams\s*[:=]\s*([\d,]+(?:\.\d+)?[KMB]?)\b", re.IGNORECASE
)
_SPLIT_HEADER_RE = re.compile(r"\[split\]\s+.*?tag=(?P<tag>\S+)")
_NUM_PATTERN = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
_NUM_END = r"(?![A-Za-z0-9_.])"
_LOG_PREFIX_RE = (
    r"(?:(?:\d{4}-\d{2}-\d{2}[T\s]\d{2}:\d{2}:\d{2}(?:[.,]\d+)?Z?|\d{2}:\d{2}:\d{2})\s+)?"
    r"(?:(?:\[?(?:INFO|DEBUG|WARN|WARNING|TRAIN|EVAL|VAL|VALID|CV|OOF|DEV)\]?)\s+)?"
)
_STEP_PRIMARY_RE = re.compile(
    rf"\[ep\s*(?P<epoch>\d+)\s+(?P<step>\d+)\s*/\s*(?P<total_steps>\d+)\]\s+"
    rf"loss=(?P<loss>{_NUM_PATTERN}){_NUM_END}"
    rf"(?:[^\r\n]{{0,120}}?\blr=(?P<lr>{_NUM_PATTERN}){_NUM_END})?"
    rf"(?:[^\r\n]{{0,120}}?\brate=(?P<rate>[\d,.]+/[a-zA-Z]+))?"
    rf"(?:[^\r\n]{{0,120}}?\bel=(?P<elapsed>\d+(?:\.\d+)?)s)?"
)
_EPOCH_TOKEN_RE = re.compile(
    r"\b(?:epoch|ep)\s*[:=]?\s*(?P<epoch>\d+)(?:\s*/\s*(?P<total_epochs>\d+))?\b",
    re.IGNORECASE,
)
_STEP_FRAC_TOKEN_RE = re.compile(
    r"\b(?:step|iter|batch)\s*[:=]?\s*(?P<step>\d+)\s*/\s*(?P<total_steps>\d+)\b",
    re.IGNORECASE,
)
_EPOCH_SUMMARY_RE = re.compile(
    rf"^\s*{_LOG_PREFIX_RE}(?:\[\s*(?:(?!ep\b|epoch\b)"
    rf"(?P<ep_ctx>[A-Za-z][A-Za-z0-9_.-]{{0,31}}(?:\s+\d+(?:\s*/\s*\d+)?)?)"
    rf"\s*(?:[|,;:\-]\s*|\s+))?)?"
    rf"(?:ep|epoch)\s*[:=]?\s*(?P<epoch>\d+)"
    rf"(?:\s*/\s*(?P<total_epochs>\d+))?(?:\s*\])?(?=\s*[|,:;\-\s])",
    re.IGNORECASE,
)
_STANDALONE_PROGRESS_RE = re.compile(
    rf"^\s*{_LOG_PREFIX_RE}(?:\[\s*)?"
    rf"(?P<unit>step|steps|iter|iteration|round|rounds|timestep|timesteps|"
    rf"episode|fold|folds|trial|trials)\s*"
    rf"[:=#]?\s*(?P<step>\d+)"
    rf"(?:"
    rf"\s*/\s*(?P<total_steps>\d+)(?:\s*\])?(?=\s*[|,:;\-\s])"
    rf"|(?:\s*\])(?=\s*[|,:;\-\s])"
    rf"|(?=\s*[|,:;\-])"
    rf"|(?=\s+[A-Za-z_][A-Za-z0-9_./-]*\s*[:=])"
    rf")",
    re.IGNORECASE,
)
_GBDT_BRACKET_RE = re.compile(r"^\s*\[\s*(?P<round>\d+)\s*\]\s+(?P<rest>.+)$")
_PHASE_STEP_RE = re.compile(
    rf"^\s*{_LOG_PREFIX_RE}\[\s*(?P<phase>[A-Za-z][A-Za-z0-9_.-]{{0,47}})\s+"
    rf"(?P<step>\d+)\s*/\s*(?P<total_steps>\d+)\s*\](?=\s)",
    re.IGNORECASE,
)
_PHASE_DONE_RE = re.compile(
    rf"^\s*{_LOG_PREFIX_RE}\[\s*(?:done|end|finished|summary)\s+"
    rf"(?P<phase>[A-Za-z][A-Za-z0-9_.-]{{0,47}})\s*\](?=\s)",
    re.IGNORECASE,
)
_NON_PHASE_TAGS = frozenset(
    {
        "ep",
        "epoch",
        "step",
        "steps",
        "iter",
        "iteration",
        "batch",
        "round",
        "rounds",
        "info",
        "debug",
        "warn",
        "warning",
        "error",
        "save",
        "ckpt",
        "checkpoint",
        "cache",
        "split",
        "val",
        "valid",
        "validation",
        "eval",
        "test",
        "infer",
        "inference",
        "predict",
        "fold",
        "worker",
        "rank",
        "gpu",
        "data",
        "load",
    }
)
_GBDT_METRIC_RE = re.compile(
    rf"(?P<split>train(?:ing)?|valid(?:ation)?(?:_\d+)?|val(?:_\d+)?|eval(?:_\d+)?|cv)"
    rf"(?:'s)?(?:\s+|-)(?P<metric>[A-Za-z0-9_@.-]+)\s*[:=]\s*(?P<v>{_NUM_PATTERN}){_NUM_END}",
    re.IGNORECASE,
)
_ANY_LOSS_RE = re.compile(
    rf"(?:^|[|,\s])(?P<prefix>(?:train(?:ing)?|val(?:id)?|eval|oof|dev|cv|test)[\s_./-]+)?"
    rf"(?:(?:total|tot|sum|avg|mean|running|batch|step|ep|epoch)[\s_./-]+)?"
    rf"loss\s*[:=]\s*(?P<loss>{_NUM_PATTERN}){_NUM_END}",
    re.IGNORECASE,
)
_FLOAT_PATTERN = r"[-+]?(?:(?:\d+\.\d*|\.\d+)(?:[eE][-+]?\d+)?|\d+[eE][-+]?\d+)"
_COMPOSITE_TOTAL_LOSS_RE = re.compile(
    rf"(?:^|[|,\s])(?P<prefix>(?:train(?:ing)?|val(?:id)?|eval|oof|dev|cv|test)[\s_./-]+)?"
    rf"(?:total|tot)\s*[:=]\s*(?P<loss>{_FLOAT_PATTERN}){_NUM_END}",
    re.IGNORECASE,
)
_LOSS_SUBTERM_RE = re.compile(
    rf"(?:^|[|,\s])(?:bce|ce|mse|mae|nll|pois|poisson|kl|kld|l1|l2|huber|focal|dice|"
    rf"aux|reg|rank|mn|multinom(?:ial)?|cls|ctc|recon)\s*[:=]\s*{_NUM_PATTERN}{_NUM_END}",
    re.IGNORECASE,
)
_VAL_EMA_R_RE = re.compile(
    rf"\bema\s+r\s*=\s*(?P<v>{_NUM_PATTERN}){_NUM_END}", re.IGNORECASE
)
_COMMON_VAL_METRICS_NON_LOSS = (
    r"macro[_-]?geom[_-]?mean|epic[_-]?geom[_-]?mean|geom[_-]?mean|gmean|mean[_-]score|"
    r"log[_-]count[_-]pearson|profile[_-]pearson|pearson_r|pearson|"
    r"fragment[_-]?r|frag[_-]?r|feature[_-]?r|feat[_-]?r|within[_-]?r|"
    r"log[_-]count[_-]spearman|spearman_dense|spearman_avg|spearman_pos|"
    r"spearman[_-]?rho|spearman_r|spearman|rho|"
    r"rocauc|roc[_-]auc|auroc|prauc|pr[_-]auc|auprc|auc|"
    r"active[_-]jsd|profile[_-]jsd|jsd|poisson[_-]nll|strand[_-]dir[_-]r|cosine|"
    r"macro[_-]f1|f1[_-]macro|micro[_-]f1|f1[_-]micro|weighted[_-]f1|f1[_-]weighted|f1_score|f1|"
    r"mcc|kappa|dominant[_-]acc|accuracy|acc|top[-_]?1|top[-_]?5|"
    r"r2_score|r2|rmse|rmsle|mse|mae|mape|smape|huber|nll|bpb|perplexity|ppl|"
    r"bleu|rouge[_-]?l|rouge1|rouge2|rouge|meteor|dice|miou|iou|map@[\d.:]+|map|ndcg|mrr|"
    r"exact_match|em|pass@\d+|pass_at_\d+|reward|return|score|r"
)
_VAL_NAMED_NON_LOSS_RE = re.compile(
    rf"(?:^|[|,\s])(?P<prefix>val|valid|eval|oof|dev|cv|ema)[\s_./-]?"
    rf"(?P<m>{_COMMON_VAL_METRICS_NON_LOSS})\s*[:=]\s*(?P<v>{_NUM_PATTERN}){_NUM_END}",
    re.IGNORECASE,
)
_VAL_LOSS_RE = re.compile(
    rf"(?:^|[|,\s])(?P<prefix>val|valid|eval|oof|dev|cv)[\s_./-]?"
    rf"loss\s*[:=]\s*(?P<v>{_NUM_PATTERN}){_NUM_END}",
    re.IGNORECASE,
)
_UNPREFIXED_VAL_METRICS = (
    r"macro[_-]?geom[_-]?mean|epic[_-]?geom[_-]?mean|geom[_-]?mean|gmean|mean[_-]score|"
    r"log[_-]count[_-]pearson|profile[_-]pearson|pearson_r|pearson|"
    r"fragment[_-]?r|frag[_-]?r|feature[_-]?r|feat[_-]?r|within[_-]?r|"
    r"log[_-]count[_-]spearman|spearman_dense|spearman_avg|spearman_pos|"
    r"spearman[_-]?rho|spearman_r|spearman|rho|"
    r"rocauc|roc[_-]auc|auroc|prauc|pr[_-]auc|auprc|auc|"
    r"active[_-]jsd|profile[_-]jsd|jsd|poisson[_-]nll|strand[_-]dir[_-]r|cosine|"
    r"macro[_-]f1|f1[_-]macro|micro[_-]f1|f1[_-]micro|f1_score|f1|mcc|kappa|dominant[_-]acc|accuracy|acc|"
    r"top[-_]?1|top[-_]?5|r2_score|r2|rmse|rmsle|mae|mape|smape|bpb|perplexity|ppl|"
    r"bleu|rouge[_-]?l|rouge|dice|miou|iou|map@[\d.:]+|map|ndcg|mrr|exact_match|pass@\d+|reward|return"
)
_VAL_UNPREFIXED_RE = re.compile(
    rf"(?:^|[|,\s])(?P<train_pre>(?:train(?:ing)?|tr)[\s_./-]+)?"
    rf"(?P<m>{_UNPREFIXED_VAL_METRICS})\s*[:=]\s*(?P<v>{_NUM_PATTERN}){_NUM_END}",
    re.IGNORECASE,
)
_VAL_RAW_R_RE = re.compile(
    rf"\braw\s+r\s*=\s*(?P<v>{_NUM_PATTERN}){_NUM_END}", re.IGNORECASE
)
_VAL_BARE_R_RE = re.compile(
    rf"(?:^|[|,\s])r\s*=\s*(?P<v>{_NUM_PATTERN}){_NUM_END}", re.IGNORECASE
)
_TR_TIME_RE = re.compile(r"\btr\s*=\s*(?P<tr>\d+(?:\.\d+)?)s", re.IGNORECASE)
_VAL_TIME_RE = re.compile(r"\bval\s*=\s*(?P<vals>\d+(?:\.\d+)?)s", re.IGNORECASE)
_LR_FALLBACK_RE = re.compile(
    rf"\blr\s*[:=]\s*(?P<lr>{_NUM_PATTERN}){_NUM_END}", re.IGNORECASE
)
_RATE_FALLBACK_RE = re.compile(
    r"\brate\s*[:=]\s*(?P<rate>[\d,.]+[kKmM]?/[a-zA-Z]+)", re.IGNORECASE
)
_ELAPSED_FALLBACK_RE = re.compile(
    r"\bel(?:apsed)?\s*[:=]\s*(?P<el>\d+(?:\.\d+)?)s", re.IGNORECASE
)
_CMD_EPOCHS_RE = re.compile(
    r"(?:^|[\s(,\[{;])(?:"
    r"--(?:(?:num|max|total)[_-](?:train[_-])?)?epochs(?:\s+|=)"
    r"|(?:total|num|max|n)[_-](?:train[_-])?epochs\s*[:=]\s*"
    r"|epochs\s*[:=]\s*"
    r")(?P<val>\d+)\b",
    re.IGNORECASE,
)
_CMD_MAX_STEPS_RE = re.compile(
    r"(?:^|[\s(,\[{;])(?:"
    r"--(?:max[_-]?(?:steps?|iters?|iterations?|rounds?)"
    r"|total[_-]?(?:steps?|timesteps?)"
    r"|num[_-]?(?:boost[_-]?rounds?|iters?|iterations?|rounds?|steps?|training[_-]?steps?))(?:\s+|=)"
    r"|(?:max[_-]?(?:steps?|iters?|iterations?|rounds?)"
    r"|total[_-]?(?:steps?|timesteps?)"
    r"|num[_-]?(?:boost[_-]?rounds?|iters?|iterations?|rounds?|steps?|training[_-]?steps?)"
    r"|n[_-]?estimators)\s*[:=]\s*"
    r")(?P<val>\d+)\b",
    re.IGNORECASE,
)
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")

_MAX_LOG_LINE_LEN = 4096
_MAX_MIRROR_TELEMETRY_BYTES = 2 * 1024 * 1024
_MIRROR_METRICS_FILENAMES = ("metrics.jsonl", "train_metrics.jsonl", "weave_metrics.jsonl")
_X_AXIS_LABELS: dict[str, str] = {
    "epoch": "Epoch",
    "phase": "Phase",
    "step": "Step",
    "round": "Round",
    "iter": "Iter",
    "fold": "Fold",
    "trial": "Trial",
}
_METRIC_ALIASES: dict[str, tuple[str, ...]] = {
    "roc_auc": ("rocauc", "auroc", "roc-auc", "auc"),
    "rocauc": ("roc_auc", "auroc", "roc-auc", "auc"),
    "auroc": ("roc_auc", "rocauc", "roc-auc", "auc"),
    "pr_auc": ("prauc", "auprc", "pr-auc"),
    "prauc": ("pr_auc", "auprc", "pr-auc"),
    "auprc": ("pr_auc", "prauc", "pr-auc"),
    "geom_mean": ("macro_geom_mean", "epic_geom_mean", "gmean"),
    "macro_geom_mean": ("geom_mean", "epic_geom_mean", "gmean"),
    "epic_geom_mean": ("geom_mean", "macro_geom_mean", "gmean"),
    "gmean": ("geom_mean", "macro_geom_mean", "epic_geom_mean"),
    "mean_score": ("mean-score",),
    "accuracy": ("acc",),
    "acc": ("accuracy",),
    "macro_f1": ("f1_macro", "f1-macro", "f1"),
    "f1_macro": ("macro_f1", "f1-macro", "f1"),
    "perplexity": ("ppl",),
    "ppl": ("perplexity",),
    "pearson": ("pearson_r", "profile_pearson"),
    "pearson_r": ("pearson", "profile_pearson"),
    "profile_pearson": ("pearson_r", "pearson"),
    "spearman_r": (
        "spearman",
        "spearman_rho",
        "rho",
        "spearman_dense",
        "spearman_avg",
        "spearman_pos",
    ),
    "spearman": (
        "spearman_r",
        "spearman_rho",
        "rho",
        "spearman_dense",
        "spearman_avg",
        "spearman_pos",
    ),
    "spearman_dense": ("spearman", "spearman_r", "spearman_avg", "spearman_pos"),
    "spearman_avg": ("spearman", "spearman_r", "spearman_dense", "spearman_pos"),
    "spearman_pos": ("spearman", "spearman_r", "spearman_dense", "spearman_avg"),
    "jsd": ("active_jsd", "profile_jsd"),
    "active_jsd": ("jsd", "profile_jsd"),
    "profile_jsd": ("jsd", "active_jsd"),
    "poisson_nll": ("poisson-nll",),
    "log_count_pearson": ("log-count-pearson",),
    "log_count_spearman": ("log-count-spearman",),
    "strand_dir_r": ("strand-dir-r",),
    "cosine": ("cos_sim",),
}

_TERMINAL_SESSION_EVENTS = frozenset({"session_completed", "session_max_turns"})
_FAILURE_JOB_STATES = frozenset({"PREEMPTED", "FAILED"})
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
_TERMINAL_JOB_STATES = frozenset(
    {"SUCCEEDED", "FAILED", "PREEMPTED", "CANCELLED", "TERMINATED"}
)
_FILE_EDIT_TOOL_NAMES = frozenset(
    {
        "edit_file",
        "write_file",
        "replace_file_content",
        "write_to_file",
        "multi_replace_file_content",
    }
)
_SHELL_TOOL_NAMES = frozenset({"run_command", "bash", "cli", "command_execution"})


def _clean_copy(text: str) -> str:
    return text.replace("\u2014", ", ").replace(" \u2013 ", " - ").replace("\u2013", "-")


def _truncate_excerpt(text: str | None, limit: int = 1500) -> str | None:
    if not text:
        return None
    stripped = text.strip()
    if not stripped:
        return None
    if len(stripped) <= limit:
        return stripped
    return stripped[: max(0, limit - 3)].rstrip() + "..."


def _safe_json_loads(raw: str | None) -> Any:
    if not raw:
        return {}
    try:
        return json.loads(raw)
    except (TypeError, json.JSONDecodeError):
        return {}


def _extract_job_status_dicts(output: str) -> list[dict[str, Any]]:
    head = output.split("--- LOGS ---", 1)[0] if "--- LOGS ---" in output else output
    decoder = json.JSONDecoder()
    results: list[dict[str, Any]] = []
    idx = 0
    n = len(head)
    while idx < n:
        pos = head.find("{", idx)
        if pos < 0:
            break
        try:
            obj, end_idx = decoder.raw_decode(head, pos)
        except json.JSONDecodeError:
            idx = pos + 1
            continue
        if isinstance(obj, dict) and "job_id" in obj and "state" in obj:
            results.append(obj)
        idx = max(end_idx, pos + 1)
    return results


def _extract_log_body(output: str) -> str:
    if "--- LOGS ---" in output:
        return output.split("--- LOGS ---", 1)[1]
    return _CMD_WRAPPER_RE.sub("", output, count=1)


def _extract_context_positive_int(
    context_parts: Sequence[str],
    pattern: re.Pattern[str],
    *,
    min_val: int = 1,
    max_val: int | None = None,
) -> int | None:
    """Extract a bounded positive integer from launch commands or startup headers."""
    for part in context_parts:
        if not part:
            continue
        found: int | None = None
        for match in pattern.finditer(part[:32768]):
            try:
                val = int(match.group("val"))
            except (TypeError, ValueError):
                continue
            if val < min_val:
                continue
            if max_val is not None and val > max_val:
                continue
            found = val
        if found is not None:
            return found
    return None


def _primary_metric_candidates(primary_metric: str | None) -> tuple[str, ...]:
    """Derive escaped-safe candidate metric tokens (plus aliases) from policy.primary_metric."""
    if not primary_metric:
        return ()
    raw = str(primary_metric).strip()
    if not raw:
        return ()
    candidates: list[str] = []
    seen: set[str] = set()

    def _add(tok: str) -> None:
        cleaned = tok.strip()
        low = cleaned.lower()
        if not cleaned or low in seen or low in {"loss", "train_loss", "training_loss", "r"}:
            return
        seen.add(low)
        candidates.append(cleaned)
        if "_" in cleaned:
            alt = cleaned.replace("_", "-")
            if alt.lower() not in seen:
                seen.add(alt.lower())
                candidates.append(alt)
        elif "-" in cleaned:
            alt = cleaned.replace("-", "_")
            if alt.lower() not in seen:
                seen.add(alt.lower())
                candidates.append(alt)
        for alias in _METRIC_ALIASES.get(low, ()):
            if alias.lower() not in seen:
                seen.add(alias.lower())
                candidates.append(alias)

    _add(raw)
    if "." in raw:
        ns_part, leaf = raw.rsplit(".", 1)
        _add(leaf)
        ns_low = ns_part.strip().lower()
        leaf_low = leaf.strip().lower()
        if leaf_low in {"pearson", "pearson_r", "r"} or leaf_low.endswith(
            ("_pearson", "_pearson_r")
        ):
            if ns_low.startswith(("fragment", "frag")):
                _add("frag_r")
                _add("fragment_r")
            elif ns_low.startswith(("feature", "feat")):
                _add("feat_r")
                _add("feature_r")
    else:
        leaf = raw
    for prefix in ("val_", "valid_", "eval_", "test_", "oof_", "dev_"):
        if leaf.lower().startswith(prefix) and len(leaf) > len(prefix):
            stripped = leaf[len(prefix) :]
            if stripped.lower() != "loss":
                _add(stripped)
    candidates.sort(key=len, reverse=True)
    return tuple(candidates)


@lru_cache(maxsize=64)
def _compile_primary_metric_patterns(
    primary_metric: str,
) -> tuple[re.Pattern[str], re.Pattern[str]] | None:
    candidates = _primary_metric_candidates(primary_metric)
    if not candidates:
        return None
    leaf_low = str(primary_metric).strip().rsplit(".", 1)[-1].lower()
    prefixed_candidates = list(candidates)
    if leaf_low in {"pearson", "pearson_r", "profile_pearson", "corr", "correlation"} or (
        leaf_low.endswith(("_pearson", "_pearson_r", "_corr"))
    ):
        prefixed_candidates.append("r")
    elif "spearman" in leaf_low:
        for short_tok in ("rho", "sp"):
            if short_tok not in {c.lower() for c in prefixed_candidates}:
                prefixed_candidates.append(short_tok)
    escaped_pref = "|".join(re.escape(tok) for tok in prefixed_candidates)
    escaped_bare = "|".join(re.escape(tok) for tok in candidates)
    prefixed_pat = re.compile(
        rf"(?:^|[|,\s])(?P<prefix>val|valid|eval|oof|dev|cv|ema)[\s_./-]?"
        rf"(?P<m>{escaped_pref})\s*[:=]\s*(?P<v>{_NUM_PATTERN}){_NUM_END}",
        re.IGNORECASE,
    )
    bare_pat = re.compile(
        rf"(?:^|[|,\s])(?P<train_pre>(?:train(?:ing)?|tr)[\s_./-]+)?"
        rf"(?P<m>{escaped_bare})\s*[:=]\s*(?P<v>{_NUM_PATTERN}){_NUM_END}",
        re.IGNORECASE,
    )
    return prefixed_pat, bare_pat


def _format_metric_label(prefix: str | None, metric_name: str) -> str:
    clean_m = re.sub(r"[_/]+", " ", metric_name.strip()).strip().lower()
    if prefix:
        p = prefix.strip().lower()
        if p in {"val", "valid", "eval", "oof", "dev", "cv"}:
            return clean_m if clean_m.startswith("val ") else f"val {clean_m}"
        if p == "ema":
            return clean_m if clean_m.startswith("ema ") else f"ema {clean_m}"
        return f"{p} {clean_m}"
    return clean_m


def _extract_train_loss(line: str) -> float | None:
    """Extract training loss from a log line, rejecting val/eval/test/oof loss tokens."""
    for m in _ANY_LOSS_RE.finditer(line):
        prefix = (m.group("prefix") or "").strip().lower()
        if prefix and not prefix.startswith("train"):
            continue
        val = _finite_float(m.group("loss"))
        if val is not None:
            return val
    if _LOSS_SUBTERM_RE.search(line) is not None:
        for m in _COMPOSITE_TOTAL_LOSS_RE.finditer(line):
            prefix = (m.group("prefix") or "").strip().lower()
            if prefix and not prefix.startswith("train"):
                continue
            val = _finite_float(m.group("loss"))
            if val is not None:
                return val
    return None


def _extract_val_metric(
    line: str,
    primary_metric: str | None = None,
    *,
    allow_unprefixed: bool = True,
) -> tuple[float | None, str | None]:
    # 1. Policy primary_metric match (prefixed first, then unprefixed when allowed & non-train)
    if primary_metric:
        compiled = _compile_primary_metric_patterns(str(primary_metric).strip())
        if compiled is not None:
            prefixed_pat, bare_pat = compiled
            m_pref = prefixed_pat.search(line)
            if m_pref is not None:
                val = _finite_float(m_pref.group("v"))
                if val is not None:
                    return val, _format_metric_label(m_pref.group("prefix"), m_pref.group("m"))
            if allow_unprefixed:
                for m_bare in bare_pat.finditer(line):
                    if m_bare.group("train_pre"):
                        continue
                    val = _finite_float(m_bare.group("v"))
                    if val is not None:
                        return val, _format_metric_label(None, m_bare.group("m"))

    # 2. Explicit EMA correlation (preserves canonical "ema r" label)
    m_ema = _VAL_EMA_R_RE.search(line)
    if m_ema is not None:
        val = _finite_float(m_ema.group("v"))
        if val is not None:
            return val, "ema r"

    # 3. Standard prefixed non-loss validation metrics (val_auroc, eval/f1, val_bpb, oof_rmse, etc.)
    m_named = _VAL_NAMED_NON_LOSS_RE.search(line)
    if m_named is not None:
        val = _finite_float(m_named.group("v"))
        if val is not None:
            return val, _format_metric_label(m_named.group("prefix"), m_named.group("m"))

    # 4. Well-known unprefixed validation metrics on summary/eval lines (rejecting train_ prefix)
    if allow_unprefixed:
        for m_unp in _VAL_UNPREFIXED_RE.finditer(line):
            if m_unp.group("train_pre"):
                continue
            raw_m = m_unp.group("m")
            # Avoid misinterpreting Round comparisons (`R1=0.71 -> R2=0.73`) as R-squared (`r2`).
            if raw_m == "R2" and re.search(r"\bR1\s*[:=]", line):
                continue
            val = _finite_float(m_unp.group("v"))
            if val is not None:
                return val, _format_metric_label(None, raw_m)

    # 5. Prefixed val_loss / eval_loss fallback when no richer validation metric is present
    m_vloss = _VAL_LOSS_RE.search(line)
    if m_vloss is not None:
        val = _finite_float(m_vloss.group("v"))
        if val is not None:
            return val, _format_metric_label(m_vloss.group("prefix"), "loss")

    # 6. Legacy correlation fallbacks (strictly gated on summary/eval lines; never step lines)
    if allow_unprefixed:
        m_raw = _VAL_RAW_R_RE.search(line)
        if m_raw is not None:
            val = _finite_float(m_raw.group("v"))
            if val is not None:
                return val, "raw r"
        m_bare_r = _VAL_BARE_R_RE.search(line)
        if m_bare_r is not None:
            val = _finite_float(m_bare_r.group("v"))
            if val is not None and abs(val) <= 1.0001:
                return val, "r"

    return None, None


def _normalize_x_unit(raw_unit: str | None) -> str:
    cleaned = (raw_unit or "").strip().lower()
    if cleaned in {"ep", "epoch", "epochs"}:
        return "epoch"
    if cleaned in {"round", "rounds"}:
        return "round"
    if cleaned in {"fold", "folds"}:
        return "fold"
    if cleaned in {"trial", "trials"}:
        return "trial"
    if cleaned in {"iter", "iters", "iteration", "iterations", "episode", "episodes"}:
        return "iter"
    return "step"


def _safe_read_contained_text(
    allowed_root: Path,
    candidate: Path,
    *,
    forbidden_roots: Sequence[Path] = (),
    max_bytes: int = _MAX_MIRROR_TELEMETRY_BYTES,
) -> str | None:
    """Safely read a regular non-symlink file strictly contained within `allowed_root`."""
    try:
        resolved_root = allowed_root.expanduser().resolve()
        if ".." in candidate.parts:
            return None

        if not candidate.is_absolute():
            walk_base = resolved_root
            rel_parts = candidate.parts
        else:
            try:
                rel_parts = candidate.relative_to(resolved_root).parts
                walk_base = resolved_root
            except ValueError:
                try:
                    rel_parts = candidate.relative_to(allowed_root).parts
                    walk_base = allowed_root
                except ValueError:
                    return None

        if not rel_parts:
            return None

        # Walk only components strictly below the containment root so OS symlinks
        # above root (e.g. /var -> /private/var) are never falsely rejected.
        cur = walk_base
        for part in rel_parts:
            cur = cur / part
            if os.path.islink(cur):
                return None

        resolved_target = assert_contained_within(cur, resolved_root)
        for forbidden in forbidden_roots:
            if resolved_target.is_relative_to(forbidden.expanduser().resolve()):
                return None

        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
        fd = os.open(resolved_target, flags)
        try:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode):
                return None
            if st.st_size <= 0 or st.st_size > max_bytes:
                return None
            chunks: list[bytes] = []
            total = 0
            while True:
                chunk = os.read(fd, min(65536, max_bytes - total + 1))
                if not chunk:
                    break
                total += len(chunk)
                if total > max_bytes:
                    return None
                chunks.append(chunk)
            if not chunks:
                return None
            return b"".join(chunks).decode("utf-8", errors="replace")
        finally:
            os.close(fd)
    except (PathContainmentError, OSError, ValueError):
        return None


def _lookup_nested_metric(metrics: Mapping[str, Any], dotted_key: str) -> float | None:
    cur: Any = metrics
    for part in dotted_key.split("."):
        if not isinstance(cur, Mapping):
            return None
        if part in cur:
            cur = cur[part]
        else:
            matched_val: Any = None
            found = False
            part_l = part.lower()
            for k, v in cur.items():
                if str(k).lower() == part_l:
                    matched_val = v
                    found = True
                    break
            if not found:
                return None
            cur = matched_val
    return _finite_float(cur)


def _extract_metric_from_mapping(
    metrics: Mapping[str, Any],
    primary_metric: str | None,
    *,
    chosen_source: str | None = None,
) -> tuple[float | None, str | None]:
    """Pick the primary validation metric from a structured metrics dict."""
    lower_map = {str(k).lower(): (str(k), v) for k, v in metrics.items()}
    candidates = _primary_metric_candidates(primary_metric)

    # 0. Nested dotted lookup matching exact policy.primary_metric (e.g. fragment_all.pearson_r)
    if primary_metric and "." in primary_metric:
        nested_val = _lookup_nested_metric(metrics, primary_metric)
        if nested_val is not None:
            leaf = primary_metric.rsplit(".", 1)[-1]
            if chosen_source and leaf.lower() in {"pearson_r", "r"}:
                return nested_val, f"{chosen_source.lower()} r"
            return nested_val, _format_metric_label(None, leaf)

    # 1. Exact, prefixed, or alias match against policy.primary_metric
    for cand in candidates:
        cand_l = cand.lower()
        for key_try in (
            cand_l,
            f"val_{cand_l}",
            f"valid_{cand_l}",
            f"eval_{cand_l}",
            f"oof_{cand_l}",
            f"dev_{cand_l}",
            f"val/{cand_l}",
            f"eval/{cand_l}",
            f"val.{cand_l}",
        ):
            if key_try in lower_map:
                orig_k, raw_v = lower_map[key_try]
                val = _finite_float(raw_v)
                if val is not None:
                    if chosen_source and orig_k.lower() in {"pearson_r", "r"}:
                        return val, f"{chosen_source.lower()} r"
                    return val, _format_metric_label(None, orig_k)

    # 2. Common well-known structured validation metric keys (prefixed and unprefixed)
    fallback_keys = (
        "val_score",
        "primary_metric",
        "score",
        "val_macro_geom_mean",
        "macro_geom_mean",
        "val_epic_geom_mean",
        "epic_geom_mean",
        "val_geom_mean",
        "eval_geom_mean",
        "geom_mean",
        "val_gmean",
        "gmean",
        "val_mean_score",
        "mean_score",
        "val_prauc",
        "eval_prauc",
        "prauc",
        "val_pr_auc",
        "pr_auc",
        "val_auprc",
        "auprc",
        "val_rocauc",
        "eval_rocauc",
        "rocauc",
        "val_pearson_r",
        "val_profile_pearson",
        "profile_pearson",
        "pearson_r",
        "val_spearman_dense",
        "spearman_dense",
        "val_spearman_avg",
        "spearman_avg",
        "val_spearman_pos",
        "spearman_pos",
        "val_spearman_r",
        "spearman_r",
        "val_spearman",
        "spearman",
        "val_log_count_pearson",
        "log_count_pearson",
        "val_log_count_spearman",
        "log_count_spearman",
        "val_active_jsd",
        "active_jsd",
        "val_profile_jsd",
        "profile_jsd",
        "val_jsd",
        "jsd",
        "val_poisson_nll",
        "poisson_nll",
        "val_strand_dir_r",
        "strand_dir_r",
        "val_cosine",
        "cosine",
        "val_auroc",
        "val_roc_auc",
        "auroc",
        "roc_auc",
        "val_macro_f1",
        "val_f1_macro",
        "val_f1",
        "eval_f1",
        "macro_f1",
        "f1_macro",
        "f1",
        "val_accuracy",
        "val_acc",
        "eval_accuracy",
        "eval_acc",
        "accuracy",
        "acc",
        "val_r2",
        "r2",
        "val_rmse",
        "rmse",
        "val_mae",
        "mae",
        "val_mse",
        "mse",
        "val_bpb",
        "bpb",
        "val_perplexity",
        "val_ppl",
        "perplexity",
        "ppl",
        "val_dice",
        "dice",
        "val_miou",
        "miou",
        "val_iou",
        "iou",
        "val_map",
        "val_ndcg",
        "ndcg",
        "pass@1",
        "val_reward",
        "reward",
        "return",
        "val_loss",
        "eval_loss",
    )
    for fk in fallback_keys:
        if fk in lower_map:
            orig_k, raw_v = lower_map[fk]
            val = _finite_float(raw_v)
            if val is not None:
                if chosen_source and orig_k.lower() in {"pearson_r", "r"}:
                    return val, f"{chosen_source.lower()} r"
                return val, _format_metric_label(None, orig_k)
    return None, None


def _format_param_count(n_params: Any) -> str | None:
    val = _finite_float(n_params)
    if val is None or val <= 0:
        return None
    if val >= 1e9:
        return f"{val / 1e9:.2f}B"
    if val >= 1e6:
        return f"{val / 1e6:.2f}M"
    if val >= 1e3:
        return f"{val / 1e3:.1f}K"
    return str(int(val))


def _extract_structured_record(
    rec: Mapping[str, Any],
    primary_metric: str | None,
    result: dict[str, Any],
) -> bool:
    """Extract one epoch or step telemetry point from a structured dict into `result`."""
    loss_v = _finite_float(
        rec.get("train_loss") if rec.get("train_loss") is not None else rec.get("loss")
    )
    val_metrics = rec.get("val_metrics")
    chosen_src = str(rec.get("chosen_source")) if rec.get("chosen_source") else None
    val_score: float | None = None
    val_label: str | None = None
    if isinstance(val_metrics, Mapping):
        val_score, val_label = _extract_metric_from_mapping(
            val_metrics,
            primary_metric,
            chosen_source=chosen_src,
        )
    elif rec.get("val_score") is not None:
        val_score = _finite_float(rec.get("val_score"))
        raw_lbl = str(rec.get("val_label") or primary_metric or "val score")
        val_label = _format_metric_label(None, raw_lbl)
    else:
        val_score, val_label = _extract_metric_from_mapping(
            rec, primary_metric, chosen_source=chosen_src
        )

    if loss_v is None and val_score is None:
        return False

    ep_num = _finite_float(rec.get("epoch")) if rec.get("epoch") is not None else None
    raw_u: str | None = None
    if rec.get("round") is not None:
        raw_u = "round"
    elif rec.get("iter") is not None:
        raw_u = "iter"
    elif rec.get("step") is not None:
        raw_u = "step"

    step_num = _finite_float(rec.get(raw_u)) if raw_u is not None else None
    is_fractional_epoch = ep_num is not None and not float(ep_num).is_integer()

    # Route step/round/iter records to step_records whenever epoch is absent, fractional,
    # total_steps is given, or this file already established a step/round/iter series
    # (e.g. Hugging Face Trainer metrics.jsonl with fractional epochs and integer eval epochs).
    if (
        raw_u is not None
        and step_num is not None
        and step_num >= 0
        and (
            ep_num is None
            or is_fractional_epoch
            or rec.get("total_steps") is not None
            or bool(result["step_records"])
        )
    ):
        ts = _finite_float(
            rec.get("total_steps") or rec.get("total_rounds") or rec.get("total_iters")
        )
        if ts is not None and ts > 0:
            result["total_steps"] = int(ts)
        if result["x_unit"] is None:
            result["x_unit"] = raw_u
        step_i = int(step_num)
        new_rec = {
            "x": float(step_num),
            "step": step_i,
            "total_steps": int(ts) if ts is not None and ts > 0 else result["total_steps"],
            "loss": loss_v,
            "val_score": val_score,
            "val_label": val_label,
            "lr": _finite_float(rec.get("lr")),
            "rate": str(rec.get("rate")) if rec.get("rate") else None,
            "elapsed_s": _finite_float(rec.get("elapsed_s")),
        }
        # Merge duplicate step records (e.g. separate train + eval lines at the same step)
        if result["step_records"] and result["step_records"][-1]["step"] == step_i:
            prev = result["step_records"][-1]
            for fld in ("total_steps", "loss", "val_score", "val_label", "lr", "rate", "elapsed_s"):
                if new_rec[fld] is not None:
                    prev[fld] = new_rec[fld]
        else:
            result["step_records"].append(new_rec)
        return True

    if ep_num is not None and ep_num >= 0 and not is_fractional_epoch:
        te = _finite_float(rec.get("total_epochs"))
        if te is not None and te > 0:
            result["total_epochs"] = int(te)
        result["x_unit"] = "epoch"
        ep_i = int(ep_num)
        new_ep = {
            "epoch": ep_i,
            "total_epochs": int(te) if te is not None and te > 0 else result["total_epochs"],
            "loss": loss_v,
            "val_score": val_score,
            "val_label": val_label,
            "tr_s": _finite_float(rec.get("train_s") or rec.get("tr_s")),
            "val_s": _finite_float(rec.get("val_s")),
        }
        if result["epoch_records"] and result["epoch_records"][-1]["epoch"] == ep_i:
            prev_ep = result["epoch_records"][-1]
            for fld in ("total_epochs", "loss", "val_score", "val_label", "tr_s", "val_s"):
                if new_ep[fld] is not None:
                    prev_ep[fld] = new_ep[fld]
        else:
            result["epoch_records"].append(new_ep)
        return True

    return False


def _read_structured_mirror_telemetry(
    paths: LabPaths | None,
    mirrors: Sequence[CheckpointMirrorRecord] | None,
    active_job: Mapping[str, Any] | None,
    policy: CampaignPolicy | None,
    *,
    episode_start_ts: datetime | None = None,
    active_job_context_text: str = "",
) -> dict[str, Any] | None:
    """Read structured epoch/step history from verified checkpoint mirrors or metrics.jsonl.

    Strictly read-only, verified-only, and path-contained within `paths.mirrors_dir`
    (never touching `paths.sealed_dir` or unverified Zone 2 directories).
    """
    if paths is None or not mirrors:
        return None

    target_job_id = str(active_job["job_id"]) if active_job and active_job.get("job_id") else None
    verified = [
        m
        for m in mirrors
        if m.verified and (target_job_id is None or m.job_id == target_job_id)
    ]
    if not verified and target_job_id is not None and active_job_context_text:
        # Resumed jobs inherit a prior job's remote checkpoint directory; match only when
        # a verified mirror's exact remote_path appears as a token in this active job's
        # own command line or log output (preventing cross-model contamination).
        for m in mirrors:
            if not m.verified or not m.remote_path:
                continue
            rp = str(m.remote_path).strip().rstrip("/")
            if len(rp) < 4 or rp.count("/") < 2:
                continue
            if re.search(
                rf"(?<![A-Za-z0-9_.-]){re.escape(rp)}(?![A-Za-z0-9_.-])",
                active_job_context_text,
            ):
                verified.append(m)
    if not verified:
        return None
    chosen = verified[-1]

    # When there is no active job in the current episode, refuse stale mirrors from prior episodes.
    if target_job_id is None:
        if episode_start_ts is None:
            return None
        if _normalize_utc(chosen.synced_at) < _normalize_utc(episode_start_ts):
            return None

    # Only read verified immutable snapshots inside `paths.mirrors_dir` (banning sealed/).
    candidate_entries: list[tuple[Path, Path]] = []
    if chosen.snapshot_path:
        candidate_entries.append((paths.mirrors_dir, Path(chosen.snapshot_path)))
    forbidden = (paths.sealed_dir,)

    primary_metric = policy.primary_metric if policy is not None else None
    result: dict[str, Any] = {
        "model_name": None,
        "model_params": None,
        "architecture_hint": None,
        "total_epochs": None,
        "total_steps": None,
        "x_unit": None,
        "epoch_records": [],
        "step_records": [],
    }
    found_jsonl_history = False
    found_ckpt_history = False

    for allowed_root, cdir in candidate_entries:
        # 1. Optional newline-delimited metrics sidecar (metrics.jsonl / train_metrics.jsonl)
        for fname in _MIRROR_METRICS_FILENAMES:
            raw_jsonl = _safe_read_contained_text(
                allowed_root, cdir / fname, forbidden_roots=forbidden
            )
            if not raw_jsonl:
                continue
            for raw_line in raw_jsonl.splitlines():
                line = raw_line.strip()
                if not line:
                    continue
                rec = _safe_json_loads(line)
                if not isinstance(rec, Mapping):
                    continue
                if rec.get("tag") or rec.get("model_name"):
                    result["model_name"] = str(rec.get("tag") or rec.get("model_name"))
                if rec.get("arch"):
                    result["architecture_hint"] = str(rec.get("arch"))
                if _extract_structured_record(rec, primary_metric, result):
                    found_jsonl_history = True
            if found_jsonl_history:
                break

        # 2. Mirrored checkpoint.json: harvest metadata; read `history` only if JSONL omitted it
        raw_ckpt = _safe_read_contained_text(
            allowed_root, cdir / "checkpoint.json", forbidden_roots=forbidden
        )
        if raw_ckpt:
            ckpt = _safe_json_loads(raw_ckpt)
            if isinstance(ckpt, Mapping):
                if ckpt.get("tag") and not result["model_name"]:
                    result["model_name"] = str(ckpt["tag"])
                if ckpt.get("n_params") is not None and not result["model_params"]:
                    result["model_params"] = _format_param_count(ckpt.get("n_params"))
                mc = ckpt.get("model_config")
                if isinstance(mc, Mapping) and mc.get("arch") and not result["architecture_hint"]:
                    result["architecture_hint"] = str(mc["arch"])
                targs = ckpt.get("train_args")
                if isinstance(targs, Mapping):
                    te = _finite_float(targs.get("epochs"))
                    if te is not None and te > 0 and result["total_epochs"] is None:
                        result["total_epochs"] = int(te)
                    ts = _finite_float(targs.get("max_steps") or targs.get("num_boost_round"))
                    if ts is not None and ts > 0 and result["total_steps"] is None:
                        result["total_steps"] = int(ts)

                if not found_jsonl_history:
                    hist = ckpt.get("history")
                    if isinstance(hist, list):
                        for entry in hist:
                            if isinstance(entry, Mapping) and _extract_structured_record(
                                entry, primary_metric, result
                            ):
                                found_ckpt_history = True

        if found_jsonl_history or found_ckpt_history:
            break

    return result if (found_jsonl_history or found_ckpt_history) else None


def _is_eval_command(tool_name: str, parameters: Mapping[str, Any]) -> bool:
    if tool_name not in _SHELL_TOOL_NAMES:
        return False
    cmd = str(parameters.get("CommandLine") or parameters.get("command") or "").lower()
    return "weave eval" in cmd


def _is_gpu_command(tool_name: str, parameters: Mapping[str, Any]) -> bool:
    if tool_name not in _SHELL_TOOL_NAMES:
        return False
    cmd = str(parameters.get("CommandLine") or parameters.get("command") or "").lower()
    if "weave exec status" in cmd or "weave exec logs" in cmd or "weave exec cancel" in cmd:
        return False
    return "weave exec" in cmd and ("--gpu" in cmd or "--backend" in cmd or "train" in cmd)


def _load_latest_episode_turn_rows(
    conn: sqlite3.Connection,
    *,
    extra_turn_cols: str,
    scope_sql: str = "",
    scope_params: tuple[Any, ...] = (),
    resolve_null_ep_fallback: bool = False,
    limit: int = 3000,
) -> tuple[list[sqlite3.Row], int, int | None]:
    """Load latest-episode turn rows for either the whole table or one branch scope."""
    where_prefix = f"WHERE {scope_sql}" if scope_sql else ""
    and_scope = f" AND {scope_sql}" if scope_sql else ""

    latest_row = conn.execute(
        f"SELECT id, episode_id FROM turns {where_prefix} ORDER BY id DESC LIMIT 1",
        scope_params,
    ).fetchone()
    if latest_row is None:
        return [], 0, None

    raw_ep = latest_row["episode_id"]
    latest_ep = int(raw_ep) if raw_ep is not None else None
    if latest_ep is None and resolve_null_ep_fallback:
        non_null_row = conn.execute(
            f"SELECT id, episode_id FROM turns WHERE episode_id IS NOT NULL{and_scope} "
            "ORDER BY id DESC LIMIT 1",
            scope_params,
        ).fetchone()
        if non_null_row is not None and non_null_row["episode_id"] is not None:
            later_null_start = conn.execute(
                "SELECT 1 FROM turns "
                "WHERE id > ? AND episode_id IS NULL AND event_type = 'session_started'"
                f"{and_scope} LIMIT 1",
                (int(non_null_row["id"]), *scope_params),
            ).fetchone()
            if later_null_start is None:
                latest_ep = int(non_null_row["episode_id"])

    cutoff_id = 0
    term_row = conn.execute(
        "SELECT COALESCE(MAX(id), 0) AS m FROM turns "
        f"WHERE event_type IN ('session_completed', 'session_max_turns'){and_scope}",
        scope_params,
    ).fetchone()
    last_terminal_id = int(term_row["m"]) if term_row is not None else 0

    if latest_ep is not None:
        diff_row = conn.execute(
            "SELECT COALESCE(MAX(id), 0) AS m FROM turns "
            f"WHERE episode_id IS NOT NULL AND episode_id != ?{and_scope}",
            (latest_ep, *scope_params),
        ).fetchone()
        cutoff_id = int(diff_row["m"]) if diff_row is not None else 0

        if last_terminal_id > 0:
            started_row = conn.execute(
                "SELECT MAX(id) AS m FROM turns "
                "WHERE id > ? AND event_type = 'session_started' "
                f"AND (episode_id = ? OR episode_id IS NULL){and_scope}",
                (last_terminal_id, latest_ep, *scope_params),
            ).fetchone()
            if started_row is not None and started_row["m"] is not None:
                cutoff_id = max(cutoff_id, int(started_row["m"]) - 1)
            else:
                prev_term_row = conn.execute(
                    "SELECT COALESCE(MAX(id), 0) AS m FROM turns "
                    "WHERE id < ? AND event_type IN "
                    f"('session_completed', 'session_max_turns'){and_scope}",
                    (last_terminal_id, *scope_params),
                ).fetchone()
                prev_term_id = int(prev_term_row["m"]) if prev_term_row is not None else 0
                if prev_term_id > 0:
                    seg_started = conn.execute(
                        "SELECT MAX(id) AS m FROM turns "
                        "WHERE id > ? AND id <= ? "
                        "AND event_type = 'session_started' "
                        f"AND (episode_id = ? OR episode_id IS NULL){and_scope}",
                        (prev_term_id, last_terminal_id, latest_ep, *scope_params),
                    ).fetchone()
                    if seg_started is not None and seg_started["m"] is not None:
                        cutoff_id = max(cutoff_id, int(seg_started["m"]) - 1)
                    else:
                        cutoff_id = max(cutoff_id, prev_term_id)

        rows = conn.execute(
            f"""
            SELECT id, event_type, lab_id, episode_id, turn_index,
                   isolation_tier, message, data_json, timestamp{extra_turn_cols}
            FROM turns
            WHERE id > ? AND (episode_id = ? OR episode_id IS NULL){and_scope}
            ORDER BY id DESC
            LIMIT ?
            """,
            (cutoff_id, latest_ep, *scope_params, limit),
        ).fetchall()
        rows.reverse()
        if len(rows) < limit:
            scope_total = len(rows)
        else:
            cnt_row = conn.execute(
                "SELECT COUNT(*) AS c FROM turns "
                f"WHERE id > ? AND (episode_id = ? OR episode_id IS NULL){and_scope}",
                (cutoff_id, latest_ep, *scope_params),
            ).fetchone()
            scope_total = int(cnt_row["c"]) if cnt_row is not None else len(rows)
    else:
        if last_terminal_id > 0:
            started_row = conn.execute(
                "SELECT MAX(id) AS m FROM turns "
                f"WHERE id > ? AND event_type = 'session_started'{and_scope}",
                (last_terminal_id, *scope_params),
            ).fetchone()
            if started_row is not None and started_row["m"] is not None:
                cutoff_id = max(cutoff_id, int(started_row["m"]) - 1)
            else:
                prev_term_row = conn.execute(
                    "SELECT COALESCE(MAX(id), 0) AS m FROM turns "
                    "WHERE id < ? AND event_type IN "
                    f"('session_completed', 'session_max_turns'){and_scope}",
                    (last_terminal_id, *scope_params),
                ).fetchone()
                prev_term_id = int(prev_term_row["m"]) if prev_term_row is not None else 0
                if prev_term_id > 0:
                    seg_started = conn.execute(
                        "SELECT MAX(id) AS m FROM turns "
                        "WHERE id > ? AND id <= ? "
                        f"AND event_type = 'session_started'{and_scope}",
                        (prev_term_id, last_terminal_id, *scope_params),
                    ).fetchone()
                    if seg_started is not None and seg_started["m"] is not None:
                        cutoff_id = max(cutoff_id, int(seg_started["m"]) - 1)
                    else:
                        cutoff_id = max(cutoff_id, prev_term_id)

        rows = conn.execute(
            f"""
            SELECT id, event_type, lab_id, episode_id, turn_index,
                   isolation_tier, message, data_json, timestamp{extra_turn_cols}
            FROM turns
            WHERE id > ?{and_scope}
            ORDER BY id DESC
            LIMIT ?
            """,
            (cutoff_id, *scope_params, limit),
        ).fetchall()
        rows.reverse()
        if len(rows) < limit:
            scope_total = len(rows)
        else:
            cnt_row = conn.execute(
                f"SELECT COUNT(*) AS c FROM turns WHERE id > ?{and_scope}",
                (cutoff_id, *scope_params),
            ).fetchone()
            scope_total = int(cnt_row["c"]) if cnt_row is not None else len(rows)

    return rows, scope_total, latest_ep


def _load_ro_lab_data(
    paths: LabPaths,
    lab_id: str,
) -> dict[str, Any]:
    anchors: dict[str, Any] = {}
    evals: list[EvalReceipt] = []
    decisions: list[DecisionRecord] = []
    mirrors: list[CheckpointMirrorRecord] = []
    branches: list[BranchRecord] = []
    rounds: list[RoundAllocation] = []
    diversity_pairs: list[dict[str, Any]] = []
    steering_notes: list[dict[str, Any]] = []
    teacher_manifest: dict[str, Any] | None = None
    catalog_priors: list[dict[str, Any]] = []
    eval_compute_cost = 0.0
    turns: list[dict[str, Any]] = []
    latest_ep: int | None = None
    total_turns = 0

    conn = _open_ro_sqlite(paths.db_path)
    if conn is not None:
        try:
            tables = _ro_table_names(conn)
            raw_db_anchors = _ro_get_meta(conn, tables, "anchors")
            if isinstance(raw_db_anchors, dict):
                anchors = raw_db_anchors
            raw_tm = _ro_get_meta(conn, tables, "teacher_manifest")
            if isinstance(raw_tm, dict):
                teacher_manifest = raw_tm
            raw_cp = _ro_get_meta(conn, tables, "catalog_priors")
            if isinstance(raw_cp, list):
                catalog_priors = [item for item in raw_cp if isinstance(item, dict)]

            evals = _ro_list_evals(conn, tables)
            eval_compute_cost = _ro_unleased_eval_cost(conn, tables)
            decisions = _ro_list_decisions(conn, tables)
            mirrors = _ro_list_mirrors(conn, tables)
            branches = _ro_list_branches(conn, tables)
            rounds = _ro_list_rounds(conn, tables)
            diversity_pairs = _ro_list_diversity_pairs(conn, tables)
            steering_notes = _ro_list_steering_notes(conn, tables)

            if "turns" in tables:
                with contextlib.suppress(sqlite3.Error):
                    turn_cols = _ro_table_columns(conn, "turns")
                    has_turn_branch = "branch_id" in turn_cols
                    has_turn_round = "round_id" in turn_cols
                    extra_turn_cols = ""
                    if has_turn_branch:
                        extra_turn_cols += ", branch_id"
                    if has_turn_round:
                        extra_turn_cols += ", round_id"

                    if has_turn_branch and len(branches) > 0:
                        # Portfolio mode: load latest episode per branch_id plus untagged
                        # coordinator turns so concurrent branches on distinct episode_ids
                        # never drop each other's turn-derived telemetry.
                        global_latest = conn.execute(
                            "SELECT id, episode_id FROM turns ORDER BY id DESC LIMIT 1"
                        ).fetchone()
                        if global_latest is not None:
                            raw_ep = global_latest["episode_id"]
                            latest_ep = int(raw_ep) if raw_ep is not None else None
                            distinct_rows = conn.execute(
                                "SELECT DISTINCT branch_id FROM turns"
                            ).fetchall()
                            combined_rows: list[sqlite3.Row] = []
                            total_turns = 0
                            for drow in distinct_rows:
                                raw_bid = drow["branch_id"]
                                if raw_bid is None:
                                    s_rows, s_total, _ = _load_latest_episode_turn_rows(
                                        conn,
                                        extra_turn_cols=extra_turn_cols,
                                        scope_sql="branch_id IS NULL",
                                        scope_params=(),
                                        resolve_null_ep_fallback=True,
                                    )
                                else:
                                    s_rows, s_total, _ = _load_latest_episode_turn_rows(
                                        conn,
                                        extra_turn_cols=extra_turn_cols,
                                        scope_sql="branch_id = ?",
                                        scope_params=(str(raw_bid),),
                                        resolve_null_ep_fallback=True,
                                    )
                                combined_rows.extend(s_rows)
                                total_turns += s_total
                            combined_rows.sort(key=lambda r: int(r["id"]))
                            rows = combined_rows
                        else:
                            rows = []
                    else:
                        rows, total_turns, latest_ep = _load_latest_episode_turn_rows(
                            conn,
                            extra_turn_cols=extra_turn_cols,
                        )

                    for r in rows:
                        parsed_data = _safe_json_loads(str(r["data_json"]))
                        turns.append(
                            {
                                "id": int(r["id"]),
                                "event_type": str(r["event_type"]),
                                "lab_id": str(r["lab_id"]),
                                "branch_id": (
                                    str(r["branch_id"])
                                    if has_turn_branch and r["branch_id"] is not None
                                    else None
                                ),
                                "round_id": (
                                    int(r["round_id"])
                                    if has_turn_round and r["round_id"] is not None
                                    else None
                                ),
                                "episode_id": (
                                    int(r["episode_id"]) if r["episode_id"] is not None else None
                                ),
                                "turn_index": (
                                    int(r["turn_index"]) if r["turn_index"] is not None else None
                                ),
                                "message": str(r["message"] or ""),
                                "data": parsed_data if isinstance(parsed_data, Mapping) else {},
                                "timestamp": _parse_iso_utc(str(r["timestamp"]))
                                or datetime.now(UTC),
                            }
                        )
        finally:
            conn.close()

    if not anchors and paths.anchors_path.is_file() and not os.path.islink(paths.anchors_path):
        with contextlib.suppress(Exception):
            raw_anchors = json.loads(paths.anchors_path.read_text(encoding="utf-8"))
            if isinstance(raw_anchors, dict):
                anchors = raw_anchors

    if teacher_manifest is None:
        teacher_manifest = _ro_fallback_teacher_manifest(paths)

    all_leases, _live_leases, _lease_cost = _load_lab_leases(paths, lab_id)

    return {
        "anchors": anchors,
        "evals": evals,
        "decisions": decisions,
        "mirrors": mirrors,
        "branches": _sort_branches(branches),
        "rounds": rounds,
        "diversity_pairs": diversity_pairs,
        "steering_notes": steering_notes,
        "teacher_manifest": teacher_manifest,
        "catalog_priors": catalog_priors,
        "eval_compute_cost": eval_compute_cost,
        "turns": turns,
        "latest_ep": latest_ep,
        "total_turns": total_turns,
        "all_leases": all_leases,
    }


_RAW_DUMP_PREFIX_RE = re.compile(
    r"^\{\s*['\"](?:conversation_id|session_id|usage|status|event|type|"
    r"step_update|tool_info|result)['\"]\s*:"
)


def _extract_text_value(val: Any, *, depth: int = 0) -> str:
    """Extract human-readable text from a CLI event field without stringifying raw dicts."""
    if depth > 4 or val is None:
        return ""
    if isinstance(val, str):
        return val.strip()
    if isinstance(val, Mapping):
        for key in ("response", "text", "message", "result", "summary", "text_delta", "content"):
            if key in val:
                extracted = _extract_text_value(val.get(key), depth=depth + 1)
                if extracted:
                    return extracted
        return ""
    if isinstance(val, Sequence) and not isinstance(val, (bytes, bytearray)):
        parts: list[str] = []
        for elem in val:
            if isinstance(elem, Mapping):
                btype = elem.get("type")
                if btype is not None and str(btype) not in {"text", "output_text", "message"}:
                    continue
                extracted = _extract_text_value(elem, depth=depth + 1)
            elif isinstance(elem, str):
                extracted = elem.strip()
            else:
                extracted = ""
            if extracted:
                parts.append(extracted)
        return "\n".join(parts).strip()
    return ""


def _sanitize_note_text(raw: str) -> str:
    """Suppress or unwrap raw JSON / Python dict repr dumps so feed notes stay human-readable."""
    s = raw.strip()
    if not s:
        return ""
    if s.startswith("{"):
        if s.endswith("}") and len(s) <= 32_768:
            parsed: Any = None
            with contextlib.suppress(json.JSONDecodeError, ValueError):
                parsed = json.loads(s)
            if parsed is None:
                with contextlib.suppress(ValueError, SyntaxError, MemoryError, RecursionError):
                    parsed = ast.literal_eval(s)
            if isinstance(parsed, Mapping):
                extracted = _extract_text_value(parsed)
                if extracted and extracted != s:
                    return _sanitize_note_text(extracted)
                return ""
        if _RAW_DUMP_PREFIX_RE.match(s):
            return ""
    return s


def _extract_note_text(data: Mapping[str, Any], message: str) -> str:
    """Extract a clean human-readable assistant note from a turn event."""
    for cand in (data.get("result"), data.get("text"), data.get("message"), message):
        raw = _extract_text_value(cand)
        if not raw:
            continue
        cleaned = _sanitize_note_text(raw)
        if cleaned:
            return cleaned
    return ""


def _normalize_turns(turns: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    active_by_step: dict[tuple[str | None, int | None], dict[int, dict[str, Any]]] = {}
    active_seq: dict[tuple[str | None, int | None], list[dict[str, Any]]] = {}
    active_by_id: dict[tuple[str | None, int | None], dict[str, dict[str, Any]]] = {}

    tool_outputs: list[dict[str, Any]] = []
    tool_outputs_by_branch: dict[str | None, list[dict[str, Any]]] = {}
    assistant_notes: list[dict[str, Any]] = []
    session_events: list[dict[str, Any]] = []

    last_event_at: datetime | None = None
    latest_session_event: str | None = None
    latest_coordinator_turn_at: datetime | None = None
    has_unresolved_failure_by_branch: dict[str | None, bool] = {}

    def _record_tool_output(
        branch_id: str | None,
        item: dict[str, Any],
    ) -> None:
        tool_outputs.append(item)
        tool_outputs_by_branch.setdefault(branch_id, []).append(item)

    def _clear_active_for_partition(
        part_key: tuple[str | None, int | None],
        *,
        ids_only: bool = False,
    ) -> None:
        bid, ep = part_key
        if ep is not None:
            active_by_id.pop(part_key, None)
            if not ids_only:
                active_by_step.pop(part_key, None)
                active_seq.pop(part_key, None)
        else:
            for key in [k for k in active_by_id if k[0] == bid]:
                active_by_id.pop(key, None)
            if not ids_only:
                for key in [k for k in active_by_step if k[0] == bid]:
                    active_by_step.pop(key, None)
                for key in [k for k in active_seq if k[0] == bid]:
                    active_seq.pop(key, None)

    for turn in turns:
        row_id = int(turn["id"])
        ev_type = str(turn["event_type"])
        message = str(turn["message"] or "")
        data = turn["data"] if isinstance(turn["data"], Mapping) else {}
        ts: datetime = turn["timestamp"]
        turn_branch_id = (
            str(turn["branch_id"]).strip()
            if isinstance(turn.get("branch_id"), str) and str(turn["branch_id"]).strip()
            else None
        )
        raw_round = turn.get("round_id")
        turn_round_id = (
            int(raw_round)
            if isinstance(raw_round, int) and not isinstance(raw_round, bool)
            else None
        )
        raw_ep = turn.get("episode_id")
        turn_ep_id = (
            int(raw_ep) if isinstance(raw_ep, int) and not isinstance(raw_ep, bool) else None
        )
        part_key: tuple[str | None, int | None] = (turn_branch_id, turn_ep_id)

        if last_event_at is None or ts > last_event_at:
            last_event_at = ts
        if (
            ev_type.startswith("portfolio_")
            or str(data.get("role") or "").lower() == "coordinator"
            or turn_branch_id == "coordinator"
        ) and (latest_coordinator_turn_at is None or ts > latest_coordinator_turn_at):
            latest_coordinator_turn_at = ts

        if ev_type == "step_update":
            su = data.get("step_update")
            if not isinstance(su, Mapping):
                continue
            step_type = str(su.get("step_type") or "")
            raw_idx = su.get("step_index")
            step_index = (
                raw_idx if isinstance(raw_idx, int) and not isinstance(raw_idx, bool) else None
            )
            state = str(su.get("state") or "").upper()
            tool_info = su.get("tool_info")

            if isinstance(tool_info, Mapping) or step_type == "tool":
                tname = str(
                    (tool_info.get("name") if isinstance(tool_info, Mapping) else None)
                    or su.get("tool_name")
                    or ""
                )
                raw_params = (
                    tool_info.get("parameters") if isinstance(tool_info, Mapping) else None
                )
                params = dict(raw_params) if isinstance(raw_params, Mapping) else {}
                output = (
                    str(tool_info.get("output") or "") if isinstance(tool_info, Mapping) else ""
                )
                if state == "ACTIVE":
                    entry = {
                        "row_id": row_id,
                        "timestamp": ts,
                        "tool_name": tname,
                        "parameters": params,
                        "step_index": step_index,
                        "branch_id": turn_branch_id,
                        "episode_id": turn_ep_id,
                    }
                    if step_index is not None:
                        active_by_step.setdefault(part_key, {})[step_index] = entry
                    else:
                        active_seq.setdefault(part_key, []).append(entry)
                    has_unresolved_failure_by_branch[turn_branch_id] = False
                elif state in {"DONE", "ERROR"}:
                    if step_index is not None:
                        step_bucket = active_by_step.get(part_key)
                        if step_bucket is not None:
                            step_bucket.pop(step_index, None)
                    else:
                        seq_bucket = active_seq.get(part_key)
                        if seq_bucket:
                            for i in range(len(seq_bucket) - 1, -1, -1):
                                if seq_bucket[i]["tool_name"] == tname:
                                    seq_bucket.pop(i)
                                    break
                    _record_tool_output(
                        turn_branch_id,
                        {
                            "row_id": row_id,
                            "timestamp": ts,
                            "tool_name": tname,
                            "parameters": params,
                            "output": output,
                            "state": state,
                            "step_index": step_index,
                            "branch_id": turn_branch_id,
                            "round_id": turn_round_id,
                            "episode_id": turn_ep_id,
                        },
                    )
                    has_unresolved_failure_by_branch[turn_branch_id] = state == "ERROR"
            elif step_type == "agent_response" and state in {"DONE", ""}:
                text = _sanitize_note_text(
                    _extract_text_value(su.get("text_delta")) or _extract_text_value(message)
                )
                if text:
                    assistant_notes.append(
                        {
                            "row_id": row_id,
                            "timestamp": ts,
                            "text": text,
                            "branch_id": turn_branch_id,
                            "round_id": turn_round_id,
                        }
                    )
            continue

        if ev_type == "assistant":
            msg_obj = data.get("message")
            extracted_any = False
            if isinstance(msg_obj, Mapping) and isinstance(msg_obj.get("content"), list):
                for block in msg_obj["content"]:
                    if not isinstance(block, Mapping):
                        continue
                    btype = str(block.get("type") or "")
                    if btype == "tool_use":
                        tname = str(block.get("name") or "")
                        tinput = block.get("input")
                        params = dict(tinput) if isinstance(tinput, Mapping) else {}
                        id_bucket = active_by_id.setdefault(part_key, {})
                        tid = str(block.get("id") or f"row-{row_id}-{len(id_bucket)}")
                        id_bucket[tid] = {
                            "row_id": row_id,
                            "timestamp": ts,
                            "tool_name": tname,
                            "parameters": params,
                            "step_index": None,
                            "branch_id": turn_branch_id,
                            "episode_id": turn_ep_id,
                        }
                        has_unresolved_failure_by_branch[turn_branch_id] = False
                        extracted_any = True
                    elif btype == "text" and block.get("text"):
                        text = _sanitize_note_text(str(block["text"]))
                        if text:
                            assistant_notes.append(
                                {
                                    "row_id": row_id,
                                    "timestamp": ts,
                                    "text": text,
                                    "branch_id": turn_branch_id,
                                    "round_id": turn_round_id,
                                }
                            )
                            extracted_any = True
            if not extracted_any and message.strip():
                cleaned_msg = _sanitize_note_text(message)
                if cleaned_msg:
                    assistant_notes.append(
                        {
                            "row_id": row_id,
                            "timestamp": ts,
                            "text": cleaned_msg,
                            "branch_id": turn_branch_id,
                            "round_id": turn_round_id,
                        }
                    )
            continue

        if ev_type == "user":
            msg_obj = data.get("message")
            if isinstance(msg_obj, Mapping) and isinstance(msg_obj.get("content"), list):
                for block in msg_obj["content"]:
                    if not isinstance(block, Mapping):
                        continue
                    if block.get("type") == "tool_result":
                        tuid = str(block.get("tool_use_id") or "")
                        user_id_bucket = active_by_id.get(part_key)
                        matched = (
                            user_id_bucket.pop(tuid, None) if user_id_bucket is not None else None
                        )
                        if matched is None and tuid:
                            # Fallback within the SAME branch only if episode_id was omitted.
                            for alt_key, alt_bucket in active_by_id.items():
                                if alt_key[0] == turn_branch_id and tuid in alt_bucket:
                                    matched = alt_bucket.pop(tuid, None)
                                    break
                        tname = matched["tool_name"] if matched else "bash"
                        params = matched["parameters"] if matched else {}
                        raw_content = block.get("content")
                        if isinstance(raw_content, list):
                            out_text = "\n".join(
                                str(c.get("text") or "")
                                for c in raw_content
                                if isinstance(c, Mapping)
                            )
                        else:
                            out_text = str(raw_content or "")
                        is_err = bool(block.get("is_error"))
                        _record_tool_output(
                            turn_branch_id,
                            {
                                "row_id": row_id,
                                "timestamp": ts,
                                "tool_name": tname,
                                "parameters": params,
                                "output": out_text,
                                "state": "ERROR" if is_err else "DONE",
                                "step_index": None,
                                "branch_id": turn_branch_id,
                                "round_id": turn_round_id,
                                "episode_id": turn_ep_id,
                            },
                        )
                        has_unresolved_failure_by_branch[turn_branch_id] = is_err
            continue

        if ev_type == "item.completed":
            item = data.get("item")
            if isinstance(item, Mapping):
                itype = str(item.get("type") or "")
                if itype in {"command_execution", "tool_call", "function_call"}:
                    cmd = str(item.get("command") or "")
                    out = str(item.get("aggregated_output") or item.get("output") or "")
                    tname = str(item.get("name") or ("bash" if cmd else "tool"))
                    raw_params = item.get("parameters")
                    params = (
                        {"CommandLine": cmd}
                        if cmd
                        else (dict(raw_params) if isinstance(raw_params, Mapping) else {})
                    )
                    exit_code = item.get("exit_code")
                    st = "ERROR" if isinstance(exit_code, int) and exit_code != 0 else "DONE"
                    _record_tool_output(
                        turn_branch_id,
                        {
                            "row_id": row_id,
                            "timestamp": ts,
                            "tool_name": tname,
                            "parameters": params,
                            "output": out,
                            "state": st,
                            "step_index": None,
                            "branch_id": turn_branch_id,
                            "round_id": turn_round_id,
                            "episode_id": turn_ep_id,
                        },
                    )
                    has_unresolved_failure_by_branch[turn_branch_id] = st == "ERROR"
                elif itype in {"agent_message", "message"} and item.get("text"):
                    text = _sanitize_note_text(str(item["text"]))
                    if text:
                        assistant_notes.append(
                            {
                                "row_id": row_id,
                                "timestamp": ts,
                                "text": text,
                                "branch_id": turn_branch_id,
                                "round_id": turn_round_id,
                            }
                        )
            continue

        if ev_type == "tool_result":
            tname = str(data.get("tool_name") or "bash")
            ti = data.get("tool_info")
            if isinstance(ti, Mapping):
                tname = str(ti.get("name") or tname)
                raw_params = ti.get("parameters")
                params = dict(raw_params) if isinstance(raw_params, Mapping) else {}
                out = str(ti.get("output") or message or "")
            else:
                raw_params = data.get("parameters")
                params = dict(raw_params) if isinstance(raw_params, Mapping) else {}
                out = str(data.get("output") or message or "")
            _record_tool_output(
                turn_branch_id,
                {
                    "row_id": row_id,
                    "timestamp": ts,
                    "tool_name": tname,
                    "parameters": params,
                    "output": out,
                    "state": "DONE",
                    "step_index": None,
                    "branch_id": turn_branch_id,
                    "round_id": turn_round_id,
                    "episode_id": turn_ep_id,
                },
            )
            has_unresolved_failure_by_branch[turn_branch_id] = False
            continue

        if ev_type in {"assistant_turn", "result", "turn.completed"}:
            if ev_type == "result":
                _clear_active_for_partition(part_key, ids_only=True)
            text = _extract_note_text(data, message)
            if text:
                assistant_notes.append(
                    {
                        "row_id": row_id,
                        "timestamp": ts,
                        "text": text,
                        "branch_id": turn_branch_id,
                        "round_id": turn_round_id,
                    }
                )
            continue

        if ev_type == "cli_output":
            out = str(message or data.get("output") or "").strip()
            if out:
                _record_tool_output(
                    turn_branch_id,
                    {
                        "row_id": row_id,
                        "timestamp": ts,
                        "tool_name": "cli",
                        "parameters": {},
                        "output": out,
                        "state": "DONE",
                        "step_index": None,
                        "branch_id": turn_branch_id,
                        "round_id": turn_round_id,
                        "episode_id": turn_ep_id,
                    },
                )
            continue

        if ev_type in {
            "session_started",
            "session_completed",
            "session_interrupted",
            "session_error",
            "session_max_turns",
        }:
            latest_session_event = ev_type
            session_events.append(
                {
                    "row_id": row_id,
                    "timestamp": ts,
                    "event_type": ev_type,
                    "message": message,
                    "branch_id": turn_branch_id,
                    "round_id": turn_round_id,
                }
            )
            if ev_type == "session_started":
                has_unresolved_failure_by_branch[turn_branch_id] = False
            elif ev_type == "session_error":
                has_unresolved_failure_by_branch[turn_branch_id] = True
            if ev_type in {
                "session_completed",
                "session_interrupted",
                "session_error",
                "session_max_turns",
            }:
                _clear_active_for_partition(part_key, ids_only=False)

    open_active_tools: list[dict[str, Any]] = []
    for step_bucket in active_by_step.values():
        open_active_tools.extend(step_bucket.values())
    for seq_bucket in active_seq.values():
        open_active_tools.extend(seq_bucket)
    for id_bucket in active_by_id.values():
        open_active_tools.extend(id_bucket.values())
    open_active_tools.sort(key=lambda item: int(item["row_id"]))

    has_unresolved_failure = any(has_unresolved_failure_by_branch.values())

    return {
        "open_active_tools": open_active_tools,
        "tool_outputs": tool_outputs,
        "tool_outputs_by_branch": tool_outputs_by_branch,
        "assistant_notes": assistant_notes,
        "session_events": session_events,
        "last_event_at": last_event_at,
        "latest_session_event": latest_session_event,
        "latest_coordinator_turn_at": latest_coordinator_turn_at,
        "has_unresolved_failure": has_unresolved_failure,
        "has_unresolved_failure_by_branch": has_unresolved_failure_by_branch,
    }


def _read_regular_tail_nofollow(
    path: Path,
    *,
    max_bytes: int,
    from_start: bool = False,
    drop_partial_first_line: bool = False,
) -> tuple[str | None, datetime | None]:
    """Read up to `max_bytes` from the start or tail of a regular non-symlink UTF-8 file."""
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    try:
        fd = os.open(path, flags)
    except OSError:
        return None, None
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            return None, None
        mtime_dt = datetime.fromtimestamp(st.st_mtime, tz=UTC)
        if st.st_size <= 0:
            return "", mtime_dt
        seek_pos = 0
        if not from_start and max_bytes > 0 and st.st_size > max_bytes:
            seek_pos = st.st_size - max_bytes
            os.lseek(fd, seek_pos, os.SEEK_SET)
        chunks: list[bytes] = []
        total = 0
        while total < max_bytes:
            chunk = os.read(fd, min(65536, max_bytes - total))
            if not chunk:
                break
            chunks.append(chunk)
            total += len(chunk)
        raw = b"".join(chunks)
        if drop_partial_first_line and seek_pos > 0 and raw:
            nl_idx = raw.find(b"\n")
            if nl_idx >= 0:
                raw = raw[nl_idx + 1 :]
            else:
                idx = 0
                while idx < len(raw) and (raw[idx] & 0xC0) == 0x80:
                    idx += 1
                raw = raw[idx:]
        return raw.decode("utf-8", errors="replace"), mtime_dt
    except OSError:
        return None, None
    finally:
        os.close(fd)


def _read_live_jobs_snapshot(
    paths: LabPaths,
    *,
    episode_start_ts: datetime | None = None,
    all_leases: Sequence[LeaseRecord] | None = None,
) -> dict[str, dict[str, Any]]:
    """Read Zone 1 `live_jobs/<job_id>.json` and `.log` telemetry safely (read-only)."""
    live_dir = paths.live_jobs_dir
    if not live_dir.is_dir() or os.path.islink(live_dir):
        return {}
    try:
        resolved_dir = live_dir.expanduser().resolve()
    except OSError:
        return {}

    ep_start_utc = _normalize_utc(episode_start_ts) if episode_start_ts is not None else None
    lease_by_id = {ls.lease_id: ls for ls in all_leases} if all_leases is not None else {}
    live_lease_ids = (
        {ls.lease_id for ls in all_leases if ls.state in _LIVE_LEASE_STATES}
        if all_leases is not None
        else set()
    )
    live_backends = (
        {ls.backend for ls in all_leases if ls.state in _LIVE_LEASE_STATES}
        if all_leases is not None
        else set()
    )
    results: dict[str, dict[str, Any]] = {}
    try:
        entries = sorted(os.scandir(resolved_dir), key=lambda e: e.name)
    except OSError:
        return {}

    for entry in entries:
        name = entry.name
        if name.startswith(".") or not name.endswith(".json"):
            continue
        try:
            if entry.is_symlink() or not entry.is_file(follow_symlinks=False):
                continue
            json_path = assert_contained_within(Path(entry.path), resolved_dir)
        except (OSError, PathContainmentError):
            continue

        raw_text, json_mtime = _read_regular_tail_nofollow(
            json_path, max_bytes=_MAX_LIVE_JOB_JSON_BYTES, from_start=True
        )
        if not raw_text:
            continue
        try:
            parsed = json.loads(raw_text)
        except json.JSONDecodeError:
            continue
        if not isinstance(parsed, Mapping):
            continue

        jid = str(parsed.get("job_id") or "").strip()
        if not jid or not _LAB_ID_RE.fullmatch(jid):
            continue
        state_val = str(parsed.get("state") or "UNKNOWN").strip().upper()
        started_dt = _parse_iso_utc(
            str(parsed["started_at"]) if parsed.get("started_at") is not None else None
        )
        updated_dt = (
            _parse_iso_utc(
                str(parsed["updated_at"]) if parsed.get("updated_at") is not None else None
            )
            or json_mtime
            or started_dt
        )
        finished_dt = _parse_iso_utc(
            str(parsed["finished_at"]) if parsed.get("finished_at") is not None else None
        )
        lid = str(parsed["lease_id"]) if parsed.get("lease_id") else None
        backend_val = str(parsed["backend"]) if parsed.get("backend") else None
        raw_bid = parsed.get("branch_id")
        branch_id_val = (
            str(raw_bid).strip()
            if isinstance(raw_bid, str) and raw_bid.strip()
            else (
                lease_by_id[lid].branch_id
                if lid is not None and lid in lease_by_id and lease_by_id[lid].branch_id
                else None
            )
        )
        raw_rid = parsed.get("round_id")
        round_id_val = (
            int(raw_rid)
            if isinstance(raw_rid, int) and not isinstance(raw_rid, bool)
            else None
        )
        raw_cslot = parsed.get("color_slot")
        color_slot_val = (
            int(raw_cslot)
            if isinstance(raw_cslot, int) and not isinstance(raw_cslot, bool)
            else None
        )

        # Ignore terminal or stale prior-episode live_jobs so old runs do not pollute new runs
        # in single-branch mode. Preserve branch-tagged jobs so multi-branch portfolio plots keep
        # curves for all branches across round/session boundaries.
        ref_dt = finished_dt or updated_dt or started_dt
        if (
            branch_id_val is None
            and ep_start_utc is not None
            and ref_dt is not None
            and _normalize_utc(ref_dt) < ep_start_utc
        ):
            if state_val != "RUNNING":
                continue
            if all_leases is not None:
                lease_rec = lease_by_id.get(lid) if lid is not None else None
                lease_is_terminal = (
                    lease_rec is not None and lease_rec.state in _TERMINAL_LEASE_STATES
                ) or (
                    lid is None
                    and backend_val not in {None, "local"}
                    and backend_val not in live_backends
                    and bool(all_leases)
                )
                lease_not_live = (
                    (lid is not None and lid not in live_lease_ids)
                    or (
                        lid is None
                        and (backend_val in {None, "local"} or backend_val not in live_backends)
                    )
                )
                if lease_is_terminal or (
                    updated_dt is not None
                    and _normalize_utc(updated_dt) < ep_start_utc
                    and lease_not_live
                ):
                    continue

        log_text = ""
        log_mtime: datetime | None = None
        log_path = resolved_dir / f"{jid}.log"
        if os.path.lexists(log_path) and not os.path.islink(log_path):
            with contextlib.suppress(PathContainmentError):
                safe_log = assert_contained_within(log_path, resolved_dir)
                read_log, read_mtime = _read_regular_tail_nofollow(
                    safe_log,
                    max_bytes=_MAX_LIVE_JOB_LOG_READ_BYTES,
                    drop_partial_first_line=True,
                )
                if read_log is not None:
                    log_text = read_log
                    log_mtime = read_mtime

        cmd_line = str(parsed.get("command_line") or "").strip()
        if not cmd_line and isinstance(parsed.get("cmd"), list):
            cmd_line = " ".join(str(tok) for tok in parsed["cmd"]).strip()

        results[jid] = {
            "job_id": jid,
            "lease_id": lid,
            "branch_id": branch_id_val,
            "round_id": round_id_val,
            "color_slot": color_slot_val,
            "backend": backend_val,
            "gpu_shape": str(parsed["gpu_shape"]) if parsed.get("gpu_shape") else None,
            "command_line": cmd_line,
            "state": state_val,
            "started_at": str(parsed["started_at"]) if parsed.get("started_at") else None,
            "heartbeat_at": str(parsed["heartbeat_at"]) if parsed.get("heartbeat_at") else None,
            "updated_at": str(parsed["updated_at"]) if parsed.get("updated_at") else None,
            "finished_at": str(parsed["finished_at"]) if parsed.get("finished_at") else None,
            "preempted": bool(parsed.get("preempted", False)),
            "error": str(parsed["error"]) if parsed.get("error") is not None else None,
            "gpu_stats": (
                parsed.get("gpu_stats")
                if isinstance(parsed.get("gpu_stats"), Mapping)
                else None
            ),
            "checkpoint_dir": (
                str(parsed["checkpoint_dir"]) if parsed.get("checkpoint_dir") else None
            ),
            "local_sync_dir": (
                str(parsed["local_sync_dir"]) if parsed.get("local_sync_dir") else None
            ),
            "log_text": log_text,
            "log_mtime": log_mtime,
            "_started_dt": started_dt,
            "_updated_dt": log_mtime or updated_dt or started_dt,
            "_ref_dt": ref_dt,
            "_json_updated_dt": updated_dt,
        }
    return results


def _job_order_key(rec: Mapping[str, Any]) -> tuple[datetime, datetime, int]:
    ts_utc = _normalize_utc(rec["_ts"])
    raw_started = rec.get("started_at")
    started_dt = _parse_iso_utc(str(raw_started) if raw_started is not None else None)
    started_dt_utc = _normalize_utc(started_dt) if started_dt is not None else ts_utc
    return (started_dt_utc, ts_utc, int(rec["_seq"]))


def _extract_jobs_and_active_job(
    tool_outputs: Sequence[Mapping[str, Any]],
    all_leases: Sequence[LeaseRecord],
    *,
    live_jobs: Mapping[str, Mapping[str, Any]] | None = None,
    episode_start_ts: datetime | None = None,
) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    jobs: dict[str, dict[str, Any]] = {}
    job_events: list[dict[str, Any]] = []
    tool_output_job_ids: set[str] = set()
    lease_by_id = {ls.lease_id: ls for ls in all_leases}
    seq = 0

    for item in tool_outputs:
        output = str(item.get("output") or "")
        ts: datetime = item["timestamp"]
        row_id = int(item["row_id"])

        for m in _DETACHED_JOB_RE.finditer(output):
            jid = m.group("job_id").strip()
            if not jid:
                continue
            tool_output_job_ids.add(jid)
            seq += 1
            is_new = jid not in jobs
            rec = jobs.setdefault(
                jid,
                {
                    "job_id": jid,
                    "lease_id": None,
                    "backend": m.group("backend"),
                    "state": (m.group("state") or "RUNNING").upper(),
                    "started_at": ts.isoformat(),
                    "heartbeat_at": None,
                    "gpu_name": None,
                    "gpu_util_pct": None,
                    "vram_used_mb": None,
                    "vram_total_mb": None,
                    "preempted": False,
                    "_seq": seq,
                    "_row_id": row_id,
                    "_ts": ts,
                },
            )
            if m.group("backend"):
                rec["backend"] = m.group("backend")
            if m.group("state"):
                rec["state"] = m.group("state").upper()
            rec["_seq"] = seq
            rec["_row_id"] = row_id
            rec["_ts"] = ts
            if is_new:
                lj_meta = live_jobs.get(jid) if live_jobs else None
                ev_branch_id = item.get("branch_id") or (
                    lj_meta.get("branch_id") if isinstance(lj_meta, Mapping) else None
                )
                ev_round_id = item.get("round_id")
                if ev_round_id is None and isinstance(lj_meta, Mapping):
                    ev_round_id = lj_meta.get("round_id")
                job_events.append(
                    {
                        "row_id": row_id,
                        "timestamp": ts,
                        "kind": "job",
                        "title": f"Started job {jid}",
                        "detail": f"Backend: {rec.get('backend') or 'unknown'} ({rec['state']})",
                        "raw_excerpt": _truncate_excerpt(output),
                        "branch_id": ev_branch_id,
                        "round_id": ev_round_id,
                    }
                )

        for obj in _extract_job_status_dicts(output):
            jid = str(obj.get("job_id") or "").strip()
            if not jid:
                continue
            tool_output_job_ids.add(jid)
            seq += 1
            prev_state = jobs[jid]["state"] if jid in jobs else None
            rec = jobs.setdefault(
                jid,
                {
                    "job_id": jid,
                    "lease_id": None,
                    "backend": None,
                    "state": "UNKNOWN",
                    "started_at": None,
                    "heartbeat_at": None,
                    "gpu_name": None,
                    "gpu_util_pct": None,
                    "vram_used_mb": None,
                    "vram_total_mb": None,
                    "preempted": False,
                    "_seq": seq,
                    "_row_id": row_id,
                    "_ts": ts,
                },
            )
            if obj.get("lease_id"):
                rec["lease_id"] = str(obj["lease_id"])
            if obj.get("backend"):
                rec["backend"] = str(obj["backend"])
            new_state = str(obj.get("state") or rec["state"]).upper()
            rec["state"] = new_state
            if obj.get("started_at"):
                rec["started_at"] = str(obj["started_at"])
            if obj.get("heartbeat_at"):
                rec["heartbeat_at"] = str(obj["heartbeat_at"])
            rec["preempted"] = bool(obj.get("preempted", rec.get("preempted", False)))

            gs = obj.get("gpu_stats")
            if isinstance(gs, Mapping):
                if gs.get("gpu_name"):
                    rec["gpu_name"] = str(gs["gpu_name"])
                rec["gpu_util_pct"] = _finite_float(gs.get("gpu_util_pct"))
                rec["vram_used_mb"] = _finite_float(gs.get("vram_used_mb"))
                rec["vram_total_mb"] = _finite_float(gs.get("vram_total_mb"))

            rec["_seq"] = seq
            rec["_row_id"] = row_id
            rec["_ts"] = ts

            if prev_state != new_state and new_state in _FAILURE_JOB_STATES:
                lj_meta = live_jobs.get(jid) if live_jobs else None
                ev_branch_id = item.get("branch_id") or (
                    lj_meta.get("branch_id") if isinstance(lj_meta, Mapping) else None
                )
                ev_round_id = item.get("round_id")
                if ev_round_id is None and isinstance(lj_meta, Mapping):
                    ev_round_id = lj_meta.get("round_id")
                job_events.append(
                    {
                        "row_id": row_id,
                        "timestamp": ts,
                        "kind": "alert",
                        "title": f"Job {jid} {new_state.lower()}",
                        "detail": str(obj.get("error") or f"Job transitioned to {new_state}"),
                        "raw_excerpt": _truncate_excerpt(output),
                        "branch_id": ev_branch_id,
                        "round_id": ev_round_id,
                    }
                )

    pending_live_job_events: list[tuple[str, dict[str, Any]]] = []
    if live_jobs:
        ordered_live = sorted(
            live_jobs.values(),
            key=lambda item: (
                _normalize_utc(item["_started_dt"]).isoformat()
                if item.get("_started_dt") is not None
                else "",
                _normalize_utc(item["_updated_dt"]).isoformat()
                if item.get("_updated_dt") is not None
                else "",
                str(item.get("job_id") or ""),
            ),
        )
        live_event_idx = 0
        for lj in ordered_live:
            jid = str(lj["job_id"])
            lj_ts = lj.get("_updated_dt") or lj.get("_started_dt") or datetime.now(UTC)
            lj_ts_utc = _normalize_utc(lj_ts)
            lj_state = str(lj.get("state") or "UNKNOWN").upper()
            lj_gs = lj.get("gpu_stats") if isinstance(lj.get("gpu_stats"), Mapping) else None

            if jid not in jobs:
                live_event_idx += 1
                live_row_id = 900_000 + live_event_idx
                jobs[jid] = {
                    "job_id": jid,
                    "lease_id": lj.get("lease_id"),
                    "backend": lj.get("backend"),
                    "state": lj_state,
                    "started_at": lj.get("started_at") or lj_ts_utc.isoformat(),
                    "heartbeat_at": lj.get("heartbeat_at"),
                    "gpu_name": str(lj_gs["gpu_name"])
                    if lj_gs and lj_gs.get("gpu_name")
                    else None,
                    "gpu_util_pct": _finite_float(lj_gs.get("gpu_util_pct")) if lj_gs else None,
                    "vram_used_mb": _finite_float(lj_gs.get("vram_used_mb")) if lj_gs else None,
                    "vram_total_mb": _finite_float(lj_gs.get("vram_total_mb")) if lj_gs else None,
                    "preempted": bool(lj.get("preempted", False)),
                    "_seq": 0,
                    "_row_id": live_row_id,
                    "_ts": lj_ts_utc,
                }
                pending_live_job_events.append(
                    (
                        jid,
                        {
                            "row_id": live_row_id,
                            "timestamp": lj.get("_started_dt") or lj_ts_utc,
                            "kind": "job",
                            "title": f"Started job {jid}",
                            "detail": f"Backend: {lj.get('backend') or 'unknown'} ({lj_state})",
                            "raw_excerpt": None,
                            "branch_id": lj.get("branch_id"),
                            "round_id": lj.get("round_id"),
                        },
                    )
                )
            else:
                rec = jobs[jid]
                rec_ts_utc = _normalize_utc(rec["_ts"])
                if not rec.get("lease_id") and lj.get("lease_id"):
                    rec["lease_id"] = lj["lease_id"]
                if not rec.get("backend") and lj.get("backend"):
                    rec["backend"] = lj["backend"]
                if not rec.get("started_at") and lj.get("started_at"):
                    rec["started_at"] = lj["started_at"]
                lj_is_fresher = lj_ts_utc >= rec_ts_utc or (
                    rec["state"] == "RUNNING" and lj_state != "RUNNING"
                )
                if lj_is_fresher:
                    rec["state"] = lj_state
                    if lj.get("heartbeat_at"):
                        rec["heartbeat_at"] = lj["heartbeat_at"]
                    rec["preempted"] = bool(lj.get("preempted", rec.get("preempted", False)))
                    if lj_gs is not None:
                        if lj_gs.get("gpu_name"):
                            rec["gpu_name"] = str(lj_gs["gpu_name"])
                        rec["gpu_util_pct"] = _finite_float(lj_gs.get("gpu_util_pct"))
                        rec["vram_used_mb"] = _finite_float(lj_gs.get("vram_used_mb"))
                        rec["vram_total_mb"] = _finite_float(lj_gs.get("vram_total_mb"))
                    rec["_ts"] = lj_ts_utc

    live_lease_ids = {ls.lease_id for ls in all_leases if ls.state in _LIVE_LEASE_STATES}
    live_backends = {ls.backend for ls in all_leases if ls.state in _LIVE_LEASE_STATES}
    has_any_leases = bool(all_leases)
    for rec in jobs.values():
        lid = rec.get("lease_id")
        if lid and lid in lease_by_id:
            lease = lease_by_id[lid]
            if lease.state in _TERMINAL_LEASE_STATES and rec["state"] == "RUNNING":
                rec["state"] = lease.state.value
                rec["preempted"] = lease.state == LeaseState.PREEMPTED
                rec["gpu_util_pct"] = None
                rec["vram_used_mb"] = None
        elif (
            has_any_leases
            and lid is None
            and rec["state"] == "RUNNING"
            and rec.get("backend") not in {None, "local"}
            and rec.get("backend") not in live_backends
        ):
            rec["state"] = LeaseState.TERMINATED.value
            rec["gpu_util_pct"] = None
            rec["vram_used_mb"] = None

    if episode_start_ts is not None and live_jobs:
        ep_start_utc = _normalize_utc(episode_start_ts)
        for jid, rec in list(jobs.items()):
            if jid not in live_jobs or jid in tool_output_job_ids:
                continue
            lj = live_jobs[jid]
            raw_lj_upd = lj.get("updated_at")
            raw_lj_fin = lj.get("finished_at")
            raw_rec_start = rec.get("started_at")
            started_fallback = _parse_iso_utc(
                str(raw_rec_start) if raw_rec_start is not None else None
            )
            updated_at_dt = (
                lj.get("_json_updated_dt")
                or _parse_iso_utc(str(raw_lj_upd) if raw_lj_upd is not None else None)
                or lj.get("_updated_dt")
                or started_fallback
                or rec["_ts"]
            )
            ref_dt = (
                lj.get("_ref_dt")
                or _parse_iso_utc(str(raw_lj_fin) if raw_lj_fin is not None else None)
                or updated_at_dt
            )
            if ref_dt is None or _normalize_utc(ref_dt) >= ep_start_utc:
                continue
            lid = rec.get("lease_id")
            b_name = rec.get("backend")
            lease_not_live = (
                (lid is not None and str(lid) not in live_lease_ids)
                or (
                    lid is None
                    and (b_name in {None, "", "local"} or str(b_name) not in live_backends)
                )
            )
            is_terminal_state = rec["state"] in _TERMINAL_JOB_STATES
            if is_terminal_state or (
                updated_at_dt is not None
                and _normalize_utc(updated_at_dt) < ep_start_utc
                and lease_not_live
            ):
                del jobs[jid]

    for jid, ev in pending_live_job_events:
        if jid in jobs:
            job_events.append(ev)

    # If a remote job was superseded by a newer job on the same lease (warm-lease reuse),
    # or an unpolled remote job (no lease_id/heartbeat) was superseded by a newer polled job
    # on the same remote backend, mark the stale earlier job as UNKNOWN. Never suppress local jobs.
    latest_polled_by_backend: dict[str, tuple[datetime, datetime, int]] = {}
    latest_by_lease: dict[str, tuple[datetime, datetime, int]] = {}
    for rec in jobs.values():
        b_name = rec.get("backend")
        if b_name in {None, "", "local"}:
            continue
        lid = rec.get("lease_id")
        order_key = _job_order_key(rec)
        if lid is not None:
            prev_lease_key = latest_by_lease.get(str(lid))
            if prev_lease_key is None or order_key > prev_lease_key:
                latest_by_lease[str(lid)] = order_key
        if lid is not None or rec.get("heartbeat_at") is not None:
            prev_backend_key = latest_polled_by_backend.get(str(b_name))
            if prev_backend_key is None or order_key > prev_backend_key:
                latest_polled_by_backend[str(b_name)] = order_key
    for rec in jobs.values():
        b_name = rec.get("backend")
        if b_name in {None, "", "local"} or rec["state"] != "RUNNING":
            continue
        lid = rec.get("lease_id")
        order_key = _job_order_key(rec)
        superseded_on_lease = lid is not None and order_key < latest_by_lease[str(lid)]
        superseded_unpolled = (
            lid is None
            and rec.get("heartbeat_at") is None
            and str(b_name) in latest_polled_by_backend
            and order_key < latest_polled_by_backend[str(b_name)]
        )
        if superseded_on_lease or superseded_unpolled:
            rec["state"] = "UNKNOWN"
            rec["gpu_util_pct"] = None
            rec["vram_used_mb"] = None

    if not jobs:
        return None, job_events

    running_jobs = [r for r in jobs.values() if r["state"] == "RUNNING"]
    chosen = max(running_jobs or list(jobs.values()), key=_job_order_key)
    active_job = {
        "job_id": chosen["job_id"],
        "lease_id": chosen["lease_id"],
        "backend": chosen["backend"],
        "state": chosen["state"],
        "started_at": chosen["started_at"],
        "heartbeat_at": chosen["heartbeat_at"],
        "gpu_name": chosen["gpu_name"],
        "gpu_util_pct": chosen["gpu_util_pct"],
        "vram_used_mb": chosen["vram_used_mb"],
        "vram_total_mb": chosen["vram_total_mb"],
        "preempted": bool(chosen["preempted"]),
    }
    return active_job, job_events


def _line_has_training_signal(line: str, primary_metric: str | None) -> bool:
    """Return True if a single log line actually contains parseable training telemetry."""
    if _MODEL_HEADER_RE.search(line):
        return True
    if _STEP_PRIMARY_RE.search(line):
        return True
    if (
        _EPOCH_TOKEN_RE.search(line)
        and _STEP_FRAC_TOKEN_RE.search(line)
        and _extract_train_loss(line) is not None
    ):
        return True
    if _EPOCH_SUMMARY_RE.search(line):
        if _extract_train_loss(line) is not None:
            return True
        if _extract_val_metric(line, primary_metric)[0] is not None:
            return True
    if _STANDALONE_PROGRESS_RE.search(line):
        if _extract_train_loss(line) is not None:
            return True
        if _extract_val_metric(line, primary_metric)[0] is not None:
            return True
    m_gbdt = _GBDT_BRACKET_RE.search(line)
    if m_gbdt is not None and _GBDT_METRIC_RE.search(m_gbdt.group("rest")):
        return True
    m_ps = _PHASE_STEP_RE.search(line)
    if (
        m_ps is not None
        and m_ps.group("phase").lower() not in _NON_PHASE_TAGS
        and (
            _extract_train_loss(line) is not None
            or _extract_val_metric(line, primary_metric, allow_unprefixed=False)[0] is not None
        )
    ):
        return True
    m_pd = _PHASE_DONE_RE.search(line)
    return bool(
        m_pd is not None
        and m_pd.group("phase").lower() not in _NON_PHASE_TAGS
        and (
            _extract_train_loss(line) is not None
            or _extract_val_metric(line, primary_metric)[0] is not None
        )
    )


def _text_has_training_signal(text: str, primary_metric: str | None) -> bool:
    if not text or not text.strip():
        return False
    for raw_ln in re.split(r"[\r\n]+", text):
        ln = raw_ln[:_MAX_LOG_LINE_LEN].strip()
        if ln and _line_has_training_signal(ln, primary_metric):
            return True
    return False


def _select_fallback_training_outputs(
    tool_outputs: Sequence[Mapping[str, Any]],
    live_jobs: Mapping[str, Mapping[str, Any]] | None,
    primary_metric: str | None,
    *,
    exclude_job_id: str | None = None,
) -> tuple[list[tuple[int, datetime, str]], list[str]]:
    """Find the most recent completed shell or live_job output with real training telemetry."""
    best_tool: tuple[datetime, int, str, str] | None = None
    for item in reversed(tool_outputs):
        tname = str(item.get("tool_name") or "")
        if tname not in _SHELL_TOOL_NAMES:
            continue
        output = str(item.get("output") or "")
        body = _extract_log_body(output)
        if not _text_has_training_signal(body, primary_metric):
            continue
        params = item.get("parameters")
        cmd = (
            str(params.get("CommandLine") or params.get("command") or "")
            if isinstance(params, Mapping)
            else ""
        )
        best_tool = (_normalize_utc(item["timestamp"]), int(item["row_id"]), cmd, body)
        break

    best_live: tuple[datetime, Mapping[str, Any], str] | None = None
    if live_jobs:
        ordered_lj = sorted(
            live_jobs.values(),
            key=lambda lj: (
                _normalize_utc(
                    lj.get("log_mtime")
                    or lj.get("_updated_dt")
                    or lj.get("_started_dt")
                    or datetime.min.replace(tzinfo=UTC)
                ),
                str(lj.get("job_id") or ""),
            ),
            reverse=True,
        )
        for lj in ordered_lj:
            jid = str(lj.get("job_id") or "")
            if exclude_job_id is not None and jid == exclude_job_id:
                continue
            lj_log = str(lj.get("log_text") or "")
            if not _text_has_training_signal(lj_log, primary_metric):
                continue
            lj_ts = _normalize_utc(
                lj.get("log_mtime")
                or lj.get("_updated_dt")
                or lj.get("_started_dt")
                or datetime.now(UTC)
            )
            best_live = (lj_ts, lj, lj_log)
            break

    if best_live is not None and (best_tool is None or best_live[0] >= best_tool[0]):
        lj_ts, lj, lj_log = best_live
        ctx: list[str] = []
        cmd_line = str(lj.get("command_line") or "").strip()
        if cmd_line:
            ctx.append(cmd_line)
        ckpt_dir = str(lj.get("checkpoint_dir") or "").strip()
        if ckpt_dir:
            ctx.append(ckpt_dir)
        ctx.append(lj_log)
        return [(0, lj_ts, lj_log)], ctx

    if best_tool is not None:
        ts, rid, cmd, body = best_tool
        ctx = [cmd, body] if cmd else [body]
        return [(rid, ts, body)], ctx

    return [], []


def _parse_training_telemetry(
    tool_outputs: Sequence[Mapping[str, Any]],
    active_job: Mapping[str, Any] | None,
    policy: CampaignPolicy | None,
    anchors: Mapping[str, Any],
    *,
    paths: LabPaths | None = None,
    mirrors: Sequence[CheckpointMirrorRecord] | None = None,
    episode_start_ts: datetime | None = None,
    live_jobs: Mapping[str, Mapping[str, Any]] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    primary_metric = policy.primary_metric if policy is not None else None
    higher_is_better = policy.higher_is_better if policy is not None else True
    primary_candidates_norm = {
        c.lower().replace("-", "_") for c in _primary_metric_candidates(primary_metric)
    }

    selected_outputs: list[tuple[int, datetime, str]] = []
    active_job_context_parts: list[str] = []
    if active_job is not None:
        target_job_id = str(active_job["job_id"])
        job_id_re = re.compile(
            rf"(?<![A-Za-z0-9_.-]){re.escape(target_job_id)}(?![A-Za-z0-9_.-])"
        )
        tool_selected: list[tuple[int, datetime, str]] = []
        tool_context_parts: list[str] = []
        for item in tool_outputs:
            tname = str(item.get("tool_name") or "")
            if tname not in _SHELL_TOOL_NAMES:
                continue
            params = item.get("parameters")
            cmd = (
                str(params.get("CommandLine") or params.get("command") or "")
                if isinstance(params, Mapping)
                else ""
            )
            output = str(item.get("output") or "")
            if job_id_re.search(cmd) or job_id_re.search(output):
                if cmd:
                    tool_context_parts.append(cmd)
                body = _extract_log_body(output)
                if body.strip():
                    tool_selected.append((int(item["row_id"]), item["timestamp"], body))
                    tool_context_parts.append(body)
        if live_jobs and target_job_id in live_jobs:
            lj = live_jobs[target_job_id]
            cmd_line = str(lj.get("command_line") or "").strip()
            if cmd_line:
                active_job_context_parts.append(cmd_line)
            ckpt_dir = str(lj.get("checkpoint_dir") or "").strip()
            if ckpt_dir:
                active_job_context_parts.append(ckpt_dir)
            lj_log = str(lj.get("log_text") or "")
            if lj_log.strip():
                lj_ts = lj.get("log_mtime") or lj.get("_updated_dt") or datetime.now(UTC)
                lj_rid = min((r[0] for r in tool_selected), default=1) - 1
                selected_outputs.append((lj_rid, _normalize_utc(lj_ts), lj_log))
            selected_outputs.extend(tool_selected)
            active_job_context_parts.extend(tool_context_parts)
            if lj_log.strip():
                active_job_context_parts.append(lj_log)
        else:
            selected_outputs.extend(tool_selected)
            active_job_context_parts.extend(tool_context_parts)
        is_active = str(active_job.get("state") or "").upper() == "RUNNING"
        # If the latest job already finished and produced zero training telemetry (e.g., a quick
        # diagnostic `weave exec -- ls -la`), fall back to the latest prior training job/log so
        # the plot stays populated instead of clearing blank. Never inherit when RUNNING.
        if not is_active and not any(
            _text_has_training_signal(body, primary_metric) for _, _, body in selected_outputs
        ):
            has_matching_mirror = bool(
                mirrors and any(m.verified and m.job_id == target_job_id for m in mirrors)
            )
            if not has_matching_mirror:
                fb_outputs, fb_ctx = _select_fallback_training_outputs(
                    tool_outputs,
                    live_jobs,
                    primary_metric,
                    exclude_job_id=target_job_id,
                )
                if fb_outputs:
                    selected_outputs = fb_outputs
                    active_job_context_parts = fb_ctx
    else:
        is_active = False
        selected_outputs, active_job_context_parts = _select_fallback_training_outputs(
            tool_outputs,
            live_jobs,
            primary_metric,
        )

    model_name: str | None = None
    model_params: str | None = None
    architecture_hint: str | None = None

    step_map: dict[tuple[int, int], dict[str, Any]] = {}
    standalone_step_map: dict[int, dict[str, Any]] = {}
    standalone_val_map: dict[float, dict[str, Any]] = {}
    epoch_map: dict[int, dict[str, Any]] = {}
    epoch_meta: dict[int, tuple[int, datetime]] = {}
    phase_order: dict[str, int] = {}
    phase_step_map: dict[tuple[int, int], dict[str, Any]] = {}
    phase_step_val_map: dict[tuple[int, int], dict[str, Any]] = {}
    phase_epoch_map: dict[int, dict[str, Any]] = {}
    phase_epoch_meta: dict[int, tuple[int, datetime]] = {}
    step_val_fallback: tuple[float, str] | None = None
    best_step_val_fallback: float | None = None
    latest_total_epochs: int | None = None
    latest_standalone_total: int | None = None
    detected_standalone_unit: str | None = None
    active_numbered_ep_ctx: str | None = None
    saw_log_points = False

    def _record_step_val_fallback(v_score: float, v_label: str) -> None:
        nonlocal step_val_fallback, best_step_val_fallback
        step_val_fallback = (v_score, v_label)
        if best_step_val_fallback is None or (
            (higher_is_better and v_score > best_step_val_fallback)
            or (not higher_is_better and v_score < best_step_val_fallback)
        ):
            best_step_val_fallback = v_score

    for row_id, ts, body in selected_outputs:
        for raw_line in re.split(r"[\r\n]+", body):
            line = raw_line[:_MAX_LOG_LINE_LEN].strip()
            if not line:
                continue

            m_split = _SPLIT_HEADER_RE.search(line)
            if m_split is not None:
                model_name = m_split.group("tag")

            m_model = _MODEL_HEADER_RE.search(line)
            if m_model is not None:
                architecture_hint = m_model.group("arch")
                model_params = m_model.group("label") or m_model.group("params")
            else:
                if architecture_hint is None:
                    m_mf = _MODEL_FALLBACK_RE.search(line)
                    if m_mf is not None:
                        architecture_hint = m_mf.group(1)
                if model_params is None:
                    m_pf = _PARAMS_FALLBACK_RE.search(line)
                    if m_pf is not None:
                        model_params = m_pf.group(1)

            # 1. Epoch + Step log lines (linear O(N) token checks; zero nested wildcards)
            m_step = _STEP_PRIMARY_RE.search(line)
            if m_step is not None:
                ep = int(m_step.group("epoch"))
                step = int(m_step.group("step"))
                total_steps = int(m_step.group("total_steps"))
                loss_val = _finite_float(m_step.group("loss"))
                if loss_val is None:
                    continue
                lr_val = _finite_float(m_step.group("lr"))
                rate_val = m_step.group("rate")
                el_val = _finite_float(m_step.group("elapsed"))
                step_map[(ep, step)] = {
                    "epoch": ep,
                    "step": step,
                    "total_steps": total_steps,
                    "progress_x": 0.0,
                    "loss": loss_val,
                    "lr": lr_val,
                    "rate": rate_val,
                    "elapsed_s": el_val,
                }
                saw_log_points = True
                continue

            m_ep_tok = _EPOCH_TOKEN_RE.search(line)
            m_sf_tok = _STEP_FRAC_TOKEN_RE.search(line) if m_ep_tok is not None else None
            if m_ep_tok is not None and m_sf_tok is not None:
                loss_val = _extract_train_loss(line)
                if loss_val is None:
                    continue
                ep = int(m_ep_tok.group("epoch"))
                step = int(m_sf_tok.group("step"))
                total_steps = int(m_sf_tok.group("total_steps"))
                raw_te = m_ep_tok.group("total_epochs")
                if raw_te is not None and int(raw_te) > 0:
                    latest_total_epochs = int(raw_te)
                m_lr = _LR_FALLBACK_RE.search(line)
                lr_val = _finite_float(m_lr.group("lr")) if m_lr is not None else None
                m_rate = _RATE_FALLBACK_RE.search(line)
                rate_val = m_rate.group("rate") if m_rate is not None else None
                m_el = _ELAPSED_FALLBACK_RE.search(line)
                el_val = _finite_float(m_el.group("el")) if m_el is not None else None
                v_score, v_label = _extract_val_metric(
                    line, primary_metric, allow_unprefixed=False
                )
                if v_score is not None and v_label is not None:
                    _record_step_val_fallback(v_score, v_label)
                step_map[(ep, step)] = {
                    "epoch": ep,
                    "step": step,
                    "total_steps": total_steps,
                    "progress_x": 0.0,
                    "loss": loss_val,
                    "lr": lr_val,
                    "rate": rate_val,
                    "elapsed_s": el_val,
                }
                saw_log_points = True
                continue

            # 2. Epoch summary log lines (loss OR validation metric, or both)
            m_ep = _EPOCH_SUMMARY_RE.search(line)
            if m_ep is not None:
                ep = int(m_ep.group("epoch"))
                raw_te = m_ep.group("total_epochs")
                total_ep = int(raw_te) if raw_te is not None and int(raw_te) > 0 else None
                loss_val = _extract_train_loss(line)
                val_score, val_label = _extract_val_metric(line, primary_metric)
                if loss_val is None and val_score is None:
                    continue
                raw_ctx = m_ep.group("ep_ctx")
                norm_ctx = (
                    re.sub(r"\s+", " ", raw_ctx.strip().lower())
                    if isinstance(raw_ctx, str) and raw_ctx.strip()
                    else None
                )
                if norm_ctx is not None and any(ch.isdigit() for ch in norm_ctx):
                    if (
                        active_numbered_ep_ctx is not None
                        and norm_ctx != active_numbered_ep_ctx
                        and epoch_map
                        and ep <= max(epoch_map)
                    ):
                        epoch_map.clear()
                        epoch_meta.clear()
                        step_map.clear()
                    active_numbered_ep_ctx = norm_ctx
                if total_ep is not None:
                    latest_total_epochs = total_ep
                m_tr = _TR_TIME_RE.search(line)
                tr_s = _finite_float(m_tr.group("tr")) if m_tr is not None else None
                m_vs = _VAL_TIME_RE.search(line)
                val_s = _finite_float(m_vs.group("vals")) if m_vs is not None else None

                existing = epoch_map.get(ep) or {}
                epoch_map[ep] = {
                    "epoch": ep,
                    "total_epochs": total_ep or existing.get("total_epochs"),
                    "loss": loss_val if loss_val is not None else existing.get("loss"),
                    "val_score": (
                        val_score if val_score is not None else existing.get("val_score")
                    ),
                    "val_label": (
                        val_label if val_label is not None else existing.get("val_label")
                    ),
                    "tr_s": tr_s if tr_s is not None else existing.get("tr_s"),
                    "val_s": val_s if val_s is not None else existing.get("val_s"),
                }
                if ep not in epoch_meta:
                    epoch_meta[ep] = (row_id, ts)
                saw_log_points = True
                continue

            # 3. Standalone step / iter / round / RL-timestep lines (non-epoch training paradigms)
            m_st = _STANDALONE_PROGRESS_RE.search(line)
            if m_st is not None:
                step_num = int(m_st.group("step"))
                raw_ts = m_st.group("total_steps")
                tot_s = int(raw_ts) if raw_ts is not None and int(raw_ts) > 0 else None
                loss_val = _extract_train_loss(line)
                val_score, val_label = _extract_val_metric(line, primary_metric)
                if loss_val is None and val_score is None:
                    continue
                unit = _normalize_x_unit(m_st.group("unit"))
                detected_standalone_unit = unit
                if tot_s is not None:
                    latest_standalone_total = tot_s
                m_lr = _LR_FALLBACK_RE.search(line)
                lr_val = _finite_float(m_lr.group("lr")) if m_lr is not None else None
                m_rate = _RATE_FALLBACK_RE.search(line)
                rate_val = m_rate.group("rate") if m_rate is not None else None
                m_el = _ELAPSED_FALLBACK_RE.search(line)
                el_val = _finite_float(m_el.group("el")) if m_el is not None else None
                if loss_val is not None:
                    standalone_step_map[step_num] = {
                        "epoch": None,
                        "step": step_num,
                        "total_steps": tot_s or latest_standalone_total,
                        "progress_x": float(step_num),
                        "loss": loss_val,
                        "lr": lr_val,
                        "rate": rate_val,
                        "elapsed_s": el_val,
                    }
                if val_score is not None:
                    _record_step_val_fallback(val_score, val_label or primary_metric or "val score")
                    standalone_val_map[float(step_num)] = {
                        "x": float(step_num),
                        "val_score": val_score,
                        "val_label": val_label or primary_metric or "val score",
                        "loss": loss_val,
                        "epoch": None,
                        "step": step_num,
                        "tr_s": None,
                        "val_s": None,
                    }
                saw_log_points = True
                continue

            # 4. GBDT (LightGBM / XGBoost) bracketed boosting rounds
            m_gbdt = _GBDT_BRACKET_RE.search(line)
            if m_gbdt is not None:
                round_num = int(m_gbdt.group("round"))
                rest = m_gbdt.group("rest")
                train_loss: float | None = None
                val_candidates: list[tuple[str, float]] = []
                for mm in _GBDT_METRIC_RE.finditer(rest):
                    split = mm.group("split").lower()
                    m_name = mm.group("metric")
                    m_val = _finite_float(mm.group("v"))
                    if m_val is None:
                        continue
                    if split.startswith("train"):
                        if train_loss is None:
                            train_loss = m_val
                    else:
                        val_candidates.append((m_name, m_val))

                val_score = None
                val_label = None
                if val_candidates:
                    chosen_gbdt: tuple[str, float] | None = None
                    if primary_candidates_norm:
                        for mn, mv in val_candidates:
                            if mn.lower().replace("-", "_") in primary_candidates_norm:
                                chosen_gbdt = (mn, mv)
                                break
                    if chosen_gbdt is None:
                        for mn, mv in val_candidates:
                            if "loss" not in mn.lower():
                                chosen_gbdt = (mn, mv)
                                break
                    if chosen_gbdt is None:
                        chosen_gbdt = val_candidates[0]
                    val_score = chosen_gbdt[1]
                    val_label = _format_metric_label("val", chosen_gbdt[0])

                if train_loss is not None or val_score is not None:
                    detected_standalone_unit = "round"
                    if train_loss is not None:
                        standalone_step_map[round_num] = {
                            "epoch": None,
                            "step": round_num,
                            "total_steps": latest_standalone_total,
                            "progress_x": float(round_num),
                            "loss": train_loss,
                            "lr": None,
                            "rate": None,
                            "elapsed_s": None,
                        }
                    if val_score is not None:
                        _record_step_val_fallback(val_score, val_label or "val score")
                        standalone_val_map[float(round_num)] = {
                            "x": float(round_num),
                            "val_score": val_score,
                            "val_label": val_label or "val score",
                            "loss": train_loss,
                            "epoch": None,
                            "step": round_num,
                            "tr_s": None,
                            "val_s": None,
                        }
                    saw_log_points = True
                    continue

            # 4b. Phase-named multi-stage progress & summary lines
            # (e.g. [phase1_catchup 662/2651] loss=...)
            m_pstep = _PHASE_STEP_RE.search(line)
            if m_pstep is not None:
                phase_name = m_pstep.group("phase")
                phase_key = phase_name.lower()
                if phase_key not in _NON_PHASE_TAGS:
                    loss_val = _extract_train_loss(line)
                    val_score, val_label = _extract_val_metric(
                        line, primary_metric, allow_unprefixed=False
                    )
                    if loss_val is not None or val_score is not None:
                        p_idx = phase_order.setdefault(phase_key, len(phase_order) + 1)
                        step_i = int(m_pstep.group("step"))
                        tot_i = int(m_pstep.group("total_steps"))
                        m_lr = _LR_FALLBACK_RE.search(line)
                        lr_val = _finite_float(m_lr.group("lr")) if m_lr is not None else None
                        m_rate = _RATE_FALLBACK_RE.search(line)
                        rate_val = m_rate.group("rate") if m_rate is not None else None
                        m_el = _ELAPSED_FALLBACK_RE.search(line)
                        el_val = _finite_float(m_el.group("el")) if m_el is not None else None
                        if val_score is not None and val_label is not None:
                            _record_step_val_fallback(val_score, val_label)
                            phase_step_val_map[(p_idx, step_i)] = {
                                "epoch": p_idx,
                                "phase_label": phase_name,
                                "step": step_i,
                                "total_steps": tot_i,
                                "val_score": val_score,
                                "val_label": val_label,
                                "loss": loss_val,
                            }
                        if loss_val is not None:
                            phase_step_map[(p_idx, step_i)] = {
                                "epoch": p_idx,
                                "phase_label": phase_name,
                                "step": step_i,
                                "total_steps": tot_i,
                                "progress_x": 0.0,
                                "loss": loss_val,
                                "lr": lr_val,
                                "rate": rate_val,
                                "elapsed_s": el_val,
                            }
                        saw_log_points = True
                        continue

            m_pdone = _PHASE_DONE_RE.search(line)
            if m_pdone is not None:
                phase_name = m_pdone.group("phase")
                phase_key = phase_name.lower()
                if phase_key not in _NON_PHASE_TAGS:
                    loss_val = _extract_train_loss(line)
                    val_score, val_label = _extract_val_metric(line, primary_metric)
                    if loss_val is not None or val_score is not None:
                        p_idx = phase_order.setdefault(phase_key, len(phase_order) + 1)
                        m_tr = _TR_TIME_RE.search(line)
                        tr_s = _finite_float(m_tr.group("tr")) if m_tr is not None else None
                        m_vs = _VAL_TIME_RE.search(line)
                        val_s = _finite_float(m_vs.group("vals")) if m_vs is not None else None
                        existing_p = phase_epoch_map.get(p_idx) or {}
                        phase_epoch_map[p_idx] = {
                            "epoch": p_idx,
                            "phase_label": phase_name,
                            "total_epochs": None,
                            "loss": loss_val if loss_val is not None else existing_p.get("loss"),
                            "val_score": (
                                val_score if val_score is not None else existing_p.get("val_score")
                            ),
                            "val_label": (
                                val_label if val_label is not None else existing_p.get("val_label")
                            ),
                            "tr_s": tr_s if tr_s is not None else existing_p.get("tr_s"),
                            "val_s": val_s if val_s is not None else existing_p.get("val_s"),
                        }
                        if p_idx not in phase_epoch_meta:
                            phase_epoch_meta[p_idx] = (row_id, ts)
                        saw_log_points = True
                        continue

    # 5. Merge verified structured telemetry from mirrored checkpoint.json / metrics.jsonl
    saw_mirror_points = False
    mirror_tel = _read_structured_mirror_telemetry(
        paths,
        mirrors,
        active_job,
        policy,
        episode_start_ts=episode_start_ts,
        active_job_context_text="\n".join(active_job_context_parts),
    )
    if mirror_tel is not None:
        if model_name is None and mirror_tel.get("model_name"):
            model_name = str(mirror_tel["model_name"])
        if model_params is None and mirror_tel.get("model_params"):
            model_params = str(mirror_tel["model_params"])
        if architecture_hint is None and mirror_tel.get("architecture_hint"):
            architecture_hint = str(mirror_tel["architecture_hint"])
        if latest_total_epochs is None and mirror_tel.get("total_epochs"):
            latest_total_epochs = int(mirror_tel["total_epochs"])
        if latest_standalone_total is None and mirror_tel.get("total_steps"):
            latest_standalone_total = int(mirror_tel["total_steps"])

        for ep_rec in mirror_tel.get("epoch_records") or []:
            ep = int(ep_rec["epoch"])
            existing_ep = epoch_map.get(ep)
            if existing_ep is None:
                epoch_map[ep] = {
                    "epoch": ep,
                    "total_epochs": ep_rec.get("total_epochs") or latest_total_epochs,
                    "loss": ep_rec.get("loss"),
                    "val_score": ep_rec.get("val_score"),
                    "val_label": ep_rec.get("val_label"),
                    "tr_s": ep_rec.get("tr_s"),
                    "val_s": ep_rec.get("val_s"),
                }
                saw_mirror_points = True
            else:
                merged = False
                for field in ("total_epochs", "loss", "val_score", "val_label", "tr_s", "val_s"):
                    if existing_ep.get(field) is None and ep_rec.get(field) is not None:
                        existing_ep[field] = ep_rec[field]
                        merged = True
                if merged:
                    saw_mirror_points = True

        for st_rec in mirror_tel.get("step_records") or []:
            step_num = int(st_rec["step"])
            if mirror_tel.get("x_unit") and detected_standalone_unit is None:
                detected_standalone_unit = str(mirror_tel["x_unit"])
            if st_rec.get("loss") is not None and step_num not in standalone_step_map:
                standalone_step_map[step_num] = {
                    "epoch": None,
                    "step": step_num,
                    "total_steps": st_rec.get("total_steps") or latest_standalone_total,
                    "progress_x": float(step_num),
                    "loss": float(st_rec["loss"]),
                    "lr": st_rec.get("lr"),
                    "rate": st_rec.get("rate"),
                    "elapsed_s": st_rec.get("elapsed_s"),
                }
                saw_mirror_points = True
            if st_rec.get("val_score") is not None and float(step_num) not in standalone_val_map:
                vs = float(st_rec["val_score"])
                vl = str(st_rec.get("val_label") or primary_metric or "val score")
                _record_step_val_fallback(vs, vl)
                standalone_val_map[float(step_num)] = {
                    "x": float(step_num),
                    "val_score": vs,
                    "val_label": vl,
                    "loss": st_rec.get("loss"),
                    "epoch": None,
                    "step": step_num,
                    "tr_s": None,
                    "val_s": None,
                }
                saw_mirror_points = True

    using_phase_paradigm = False
    if not step_map and not epoch_map and (phase_step_map or phase_epoch_map or phase_step_val_map):
        step_map = phase_step_map
        epoch_map = phase_epoch_map
        epoch_meta = phase_epoch_meta
        using_phase_paradigm = True
        if latest_total_epochs is None and phase_order and not is_active:
            latest_total_epochs = len(phase_order)

    standalone_count = len(standalone_step_map) + len(standalone_val_map)
    if step_map or (epoch_map and standalone_count <= len(epoch_map) * 2) or (
        using_phase_paradigm and bool(phase_step_val_map)
    ):
        has_epoch_paradigm = True
    elif standalone_count > 0:
        has_epoch_paradigm = False
    else:
        has_epoch_paradigm = True

    if active_job_context_parts:
        if has_epoch_paradigm and not using_phase_paradigm and latest_total_epochs is None:
            max_obs_ep = max([k[0] for k in step_map] + list(epoch_map.keys()), default=1)
            cmd_epochs = _extract_context_positive_int(
                active_job_context_parts,
                _CMD_EPOCHS_RE,
                min_val=max(1, max_obs_ep),
                max_val=100_000,
            )
            if cmd_epochs is not None:
                latest_total_epochs = cmd_epochs
            elif not step_map and not epoch_map and standalone_count == 0:
                cmd_steps = _extract_context_positive_int(
                    active_job_context_parts,
                    _CMD_MAX_STEPS_RE,
                    min_val=1,
                )
                if cmd_steps is not None:
                    has_epoch_paradigm = False
                    if detected_standalone_unit is None:
                        detected_standalone_unit = "step"
                    latest_standalone_total = cmd_steps
        elif not has_epoch_paradigm and latest_standalone_total is None:
            max_obs_step = max(
                list(standalone_step_map.keys())
                + [
                    int(v["step"])
                    for v in standalone_val_map.values()
                    if v.get("step") is not None
                ],
                default=1,
            )
            cmd_steps = _extract_context_positive_int(
                active_job_context_parts,
                _CMD_MAX_STEPS_RE,
                min_val=max(1, max_obs_step),
            )
            if cmd_steps is not None:
                latest_standalone_total = cmd_steps

    is_zero_indexed_epoch = False
    if has_epoch_paradigm:
        all_ep_nums = [k[0] for k in step_map] + list(epoch_map.keys())
        if using_phase_paradigm:
            all_ep_nums.extend(k[0] for k in phase_step_val_map)
        is_zero_indexed_epoch = bool(all_ep_nums) and min(all_ep_nums) == 0
        for rec in step_map.values():
            ep_i = int(rec["epoch"])
            st_i = int(rec["step"])
            tot_i = int(rec["total_steps"])
            ep_base = ep_i if is_zero_indexed_epoch else max(0, ep_i - 1)
            rec["progress_x"] = (
                round(ep_base + (st_i / tot_i), 4) if tot_i > 0 else float(ep_base)
            )
        x_axis_unit = "phase" if using_phase_paradigm else "epoch"
        step_points = [step_map[k] for k in sorted(step_map)]
        epoch_points = [epoch_map[k] for k in sorted(epoch_map)]
        zero_shift = 1.0 if (is_zero_indexed_epoch and bool(step_map)) else 0.0
        for ep_rec in epoch_points:
            ep_rec["progress_x"] = float(ep_rec["epoch"]) + zero_shift
        val_points: list[dict[str, Any]] = [
            {
                "x": float(ep_rec["epoch"]) + zero_shift,
                "val_score": float(ep_rec["val_score"]),
                "val_label": ep_rec.get("val_label"),
                "loss": ep_rec.get("loss"),
                "epoch": int(ep_rec["epoch"]),
                "phase_label": ep_rec.get("phase_label"),
                "step": None,
                "tr_s": ep_rec.get("tr_s"),
                "val_s": ep_rec.get("val_s"),
            }
            for ep_rec in epoch_points
            if ep_rec.get("val_score") is not None
        ]
        if using_phase_paradigm and phase_step_val_map:
            covered_val_phases = {
                int(vp["epoch"]) for vp in val_points if vp.get("epoch") is not None
            }
            for k in sorted(phase_step_val_map):
                sv = phase_step_val_map[k]
                p_i = int(sv["epoch"])
                if p_i in covered_val_phases:
                    continue
                st_i = int(sv["step"])
                tot_i = int(sv["total_steps"])
                ep_base = p_i if is_zero_indexed_epoch else max(0, p_i - 1)
                px = round(ep_base + (st_i / tot_i), 4) if tot_i > 0 else float(ep_base)
                val_points.append(
                    {
                        "x": px,
                        "val_score": float(sv["val_score"]),
                        "val_label": sv.get("val_label"),
                        "loss": sv.get("loss"),
                        "epoch": p_i,
                        "phase_label": sv.get("phase_label"),
                        "step": st_i,
                        "tr_s": None,
                        "val_s": None,
                    }
                )
            val_points.sort(key=lambda item: float(item["x"]))
    else:
        x_axis_unit = detected_standalone_unit or "step"
        step_points = [standalone_step_map[k] for k in sorted(standalone_step_map)]
        epoch_points = []
        val_points = [standalone_val_map[k] for k in sorted(standalone_val_map)]

    x_axis_label = _X_AXIS_LABELS.get(x_axis_unit, "Step")

    latest_step = step_points[-1] if step_points else None
    latest_epoch = epoch_points[-1] if epoch_points else None

    if has_epoch_paradigm:
        if latest_step is not None and latest_epoch is not None:
            current_epoch: int | None = max(int(latest_step["epoch"]), int(latest_epoch["epoch"]))
        elif latest_step is not None:
            current_epoch = int(latest_step["epoch"])
        elif latest_epoch is not None:
            current_epoch = int(latest_epoch["epoch"])
        else:
            current_epoch = None
        total_epochs = (
            latest_total_epochs
            if latest_total_epochs and latest_total_epochs > 0
            else None
        )
        # Clear stale step counters when a strictly newer epoch summary superseded earlier steps
        step_is_stale = (
            latest_epoch is not None
            and latest_step is not None
            and int(latest_epoch["epoch"]) > int(latest_step["epoch"])
        )
        current_step = (
            int(latest_step["step"])
            if latest_step is not None and not step_is_stale
            else None
        )
        latest_total_steps = (
            int(latest_step["total_steps"])
            if latest_step is not None and not step_is_stale and latest_step.get("total_steps")
            else None
        )
    else:
        current_epoch = None
        total_epochs = None
        raw_val_step = val_points[-1].get("step") if val_points else None
        latest_val_step = int(raw_val_step) if raw_val_step is not None else None
        latest_loss_step = int(latest_step["step"]) if latest_step is not None else None
        if latest_loss_step is not None and latest_val_step is not None:
            current_step = max(latest_loss_step, latest_val_step)
        else:
            current_step = latest_loss_step if latest_loss_step is not None else latest_val_step
        latest_total_steps = (
            latest_standalone_total
            if latest_standalone_total and latest_standalone_total > 0
            else (
                int(latest_step["total_steps"])
                if latest_step is not None and latest_step.get("total_steps")
                else None
            )
        )

    epoch_progress_pct: float | None = None
    if has_epoch_paradigm:
        if latest_epoch is not None and (
            latest_step is None or int(latest_epoch["epoch"]) >= int(latest_step["epoch"])
        ):
            epoch_progress_pct = 100.0
        elif current_step is not None and latest_total_steps is not None and latest_total_steps > 0:
            epoch_progress_pct = round(
                min(100.0, max(0.0, 100.0 * current_step / latest_total_steps)), 1
            )
    elif current_step is not None and latest_total_steps is not None and latest_total_steps > 0:
        epoch_progress_pct = round(
            min(100.0, max(0.0, 100.0 * current_step / latest_total_steps)), 1
        )

    overall_progress_pct: float | None = None
    if current_epoch is not None and total_epochs is not None and total_epochs > 0:
        ep_completed_base = current_epoch if is_zero_indexed_epoch else (current_epoch - 1)
        frac = (ep_completed_base + ((epoch_progress_pct or 0.0) / 100.0)) / float(total_epochs)
        overall_progress_pct = round(min(100.0, max(0.0, frac * 100.0)), 1)
    else:
        overall_progress_pct = epoch_progress_pct

    throughput: str | None = None
    for sp in reversed(step_points):
        if sp.get("rate"):
            throughput = str(sp["rate"])
            break

    eta_s: int | None = None
    obs_durations = [
        float(ep_rec["tr_s"])
        + (float(ep_rec["val_s"]) if ep_rec.get("val_s") is not None else 0.0)
        for ep_rec in epoch_points
        if ep_rec.get("tr_s") is not None and float(ep_rec["tr_s"]) > 0.0
    ]
    if current_epoch is not None and total_epochs is not None and total_epochs > 0:
        ep_completed_base = current_epoch if is_zero_indexed_epoch else (current_epoch - 1)
        rem_epochs = max(
            0.0,
            float(total_epochs) - (ep_completed_base + ((epoch_progress_pct or 0.0) / 100.0)),
        )
        if obs_durations:
            avg_dur = sum(obs_durations) / float(len(obs_durations))
            eta_val = rem_epochs * avg_dur
            if math.isfinite(eta_val) and eta_val >= 0.0:
                eta_s = round(eta_val)
        elif (
            latest_step is not None
            and current_step is not None
            and current_step > 0
            and latest_total_steps is not None
            and latest_total_steps > 0
            and latest_step.get("elapsed_s") is not None
            and float(latest_step["elapsed_s"]) > 0.0
        ):
            extrap_epoch = float(latest_step["elapsed_s"]) * (
                float(latest_total_steps) / float(current_step)
            )
            eta_val = rem_epochs * extrap_epoch
            if math.isfinite(eta_val) and eta_val >= 0.0:
                eta_s = round(eta_val)
    elif (
        latest_step is not None
        and latest_step.get("step") is not None
        and int(latest_step["step"]) > 0
        and latest_total_steps is not None
        and latest_total_steps > 0
        and latest_step.get("elapsed_s") is not None
        and float(latest_step["elapsed_s"]) > 0.0
    ):
        el_val = float(latest_step["elapsed_s"])
        extrap_total = el_val * (float(latest_total_steps) / float(latest_step["step"]))
        eta_val = max(0.0, extrap_total - el_val)
        if math.isfinite(eta_val):
            eta_s = round(eta_val)

    # Pick latest_loss strictly by highest X across both step_points and epoch_points with loss
    latest_loss: float | None = None
    best_loss_x = float("-inf")
    for sp in step_points:
        if sp.get("loss") is not None and sp.get("progress_x") is not None:
            px = float(sp["progress_x"])
            if px >= best_loss_x:
                best_loss_x = px
                latest_loss = float(sp["loss"])
    for ep_rec in epoch_points:
        if ep_rec.get("loss") is not None:
            ep_x = float(ep_rec["epoch"]) + (1.0 if is_zero_indexed_epoch else 0.0)
            if ep_x >= best_loss_x:
                best_loss_x = ep_x
                latest_loss = float(ep_rec["loss"])

    latest_val_score: float | None = None
    latest_val_label: str | None = None
    val_scores: list[float] = []
    for vp in val_points:
        vs = float(vp["val_score"])
        val_scores.append(vs)
        latest_val_score = vs
        raw_vl = vp.get("val_label")
        latest_val_label = str(raw_vl) if raw_vl is not None else None

    if latest_val_score is None and step_val_fallback is not None:
        latest_val_score, latest_val_label = step_val_fallback

    best_local_val_score: float | None = None
    if val_scores:
        best_local_val_score = max(val_scores) if higher_is_better else min(val_scores)
    elif best_step_val_fallback is not None:
        best_local_val_score = best_step_val_fallback

    ref_raw = policy.reference_score if policy is not None else None
    if ref_raw is None:
        ref_entry = anchors.get("reference")
        if isinstance(ref_entry, Mapping):
            ref_raw = ref_entry.get("primary_score")
    reference_score = _finite_float(ref_raw)

    if saw_log_points and saw_mirror_points:
        telemetry_source = "logs+mirror"
    elif saw_mirror_points:
        telemetry_source = "mirror"
    elif saw_log_points:
        telemetry_source = "logs"
    else:
        telemetry_source = "none"

    training = {
        "is_active": is_active,
        "x_axis_unit": x_axis_unit,
        "x_axis_label": x_axis_label,
        "higher_is_better": higher_is_better,
        "primary_metric": primary_metric,
        "source": telemetry_source,
        "current_epoch": current_epoch,
        "total_epochs": total_epochs,
        "current_step": current_step,
        "total_steps": latest_total_steps,
        "epoch_progress_pct": epoch_progress_pct,
        "overall_progress_pct": overall_progress_pct,
        "throughput": throughput,
        "eta_s": eta_s,
        "latest_loss": latest_loss,
        "latest_val_score": latest_val_score,
        "latest_val_label": latest_val_label,
        "best_local_val_score": best_local_val_score,
        "reference_score": reference_score,
        "step_points": step_points,
        "epoch_points": epoch_points,
        "val_points": val_points,
    }
    meta = {
        "model_name": model_name,
        "model_params": model_params,
        "architecture_hint": architecture_hint,
        "epoch_meta": epoch_meta,
    }
    return training, meta


def _fmt_brief_num(v: float) -> str:
    abs_v = abs(v)
    if abs_v == 0.0:
        return "0"
    if abs_v >= 1e5 or (0.0 < abs_v < 1e-3):
        return f"{v:.3e}"
    if abs_v >= 1000.0:
        return f"{v:,.1f}"
    if abs_v >= 100.0:
        return f"{v:.2f}"
    if abs_v >= 10.0:
        return f"{v:.3f}"
    return f"{v:.4f}"


def _build_briefing(
    *,
    agent_state: str,
    model_meta: Mapping[str, Any],
    active_job: Mapping[str, Any] | None,
    training: Mapping[str, Any],
    evals: Sequence[EvalReceipt],
    policy: CampaignPolicy | None,
    all_leases: Sequence[LeaseRecord],
    focus_branch: BranchRecord | None = None,
    capacity_wait: Mapping[str, Any] | None = None,
    has_running_job: bool = False,
) -> dict[str, Any]:
    model_name = model_meta.get("model_name")
    model_params = model_meta.get("model_params")
    architecture_hint = model_meta.get("architecture_hint")
    gpu_name = active_job.get("gpu_name") if active_job else None
    if not gpu_name:
        for ls in reversed(all_leases):
            if ls.state == LeaseState.ACTIVE and ls.gpu_shape:
                gpu_name = ls.gpu_shape
                break

    wait_active_no_job = capacity_wait is not None and not has_running_job
    wait_sentence: str | None = None
    if wait_active_no_job and capacity_wait is not None:
        pool_items = [
            str(item).strip()
            for item in (capacity_wait.get("pool") or [])
            if str(item).strip()
        ]
        pool_str = ", ".join(pool_items) if pool_items else "default"
        backend_str = str(capacity_wait.get("backend") or "remote").strip() or "remote"
        elapsed_s = _finite_float(capacity_wait.get("elapsed_wait_s")) or 0.0
        elapsed_str = _format_wait_duration(elapsed_s)
        unit_str = (policy.budget_unit if policy is not None else "ccu").upper()
        wait_sentence = (
            f"WAITING_FOR_CAPACITY on {backend_str} pool [{pool_str}] "
            f"for {elapsed_str} (0.00 {unit_str})."
        )
        headline = f"WAITING_FOR_CAPACITY on {backend_str} ({pool_str})"
    elif agent_state == "training":
        if model_name and gpu_name:
            headline = f"Training {model_name} on {gpu_name}"
        elif model_name:
            headline = f"Training {model_name}"
        elif gpu_name:
            headline = f"Training on {gpu_name}"
        else:
            headline = "Training candidate model"
    elif agent_state == "evaluating":
        headline = "Evaluating candidate on sealed validation"
    elif agent_state == "waiting":
        headline = (
            f"Waiting for scheduled check on {model_name}"
            if model_name
            else "Waiting for next scheduled check"
        )
    elif agent_state == "alert":
        headline = "Attention required on active campaign"
    elif agent_state == "thinking":
        headline = (
            f"Planning next iteration for {model_name}"
            if model_name
            else "Synthesizing next experiment"
        )
    elif agent_state == "completed":
        headline = "Campaign completed"
    else:
        headline = "Campaign idle"

    sentences: list[str] = []
    if wait_sentence is not None:
        sentences.append(wait_sentence)
    cur_ep = training.get("current_epoch")
    tot_ep = training.get("total_epochs")
    ep_pct = training.get("epoch_progress_pct")
    throughput = training.get("throughput")
    latest_loss = training.get("latest_loss")

    unit_label = str(training.get("x_axis_label") or "Epoch")
    step_pts_for_lbl = training.get("step_points") or []
    epoch_pts_for_lbl = training.get("epoch_points") or []
    latest_phase_lbl: str | None = None
    for pt in reversed([*epoch_pts_for_lbl, *step_pts_for_lbl]):
        if isinstance(pt, Mapping) and pt.get("phase_label"):
            latest_phase_lbl = str(pt["phase_label"])
            break

    if cur_ep is not None:
        if latest_phase_lbl and training.get("x_axis_unit") == "phase":
            ep_part = (
                f"{unit_label} {cur_ep} of {tot_ep} ({latest_phase_lbl})"
                if tot_ep
                else f"{unit_label} {cur_ep} ({latest_phase_lbl})"
            )
        else:
            ep_part = f"{unit_label} {cur_ep} of {tot_ep}" if tot_ep else f"{unit_label} {cur_ep}"
        pct_part = f" is {ep_pct:.0f}% complete" if ep_pct is not None else " is running"
        tp_part = f" at {throughput}" if throughput else ""
        loss_part = (
            f" (loss {_fmt_brief_num(float(latest_loss))})"
            if latest_loss is not None
            else ""
        )
        sentences.append(f"{ep_part}{pct_part}{tp_part}{loss_part}.")
    elif training.get("current_step") is not None:
        x_label = str(training.get("x_axis_label") or "Step")
        cur_s = int(training["current_step"])
        tot_s = training.get("total_steps")
        st_part = f"{x_label} {cur_s:,} of {int(tot_s):,}" if tot_s else f"{x_label} {cur_s:,}"
        pct_part = f" ({ep_pct:.0f}%)" if ep_pct is not None else ""
        tp_part = f" at {throughput}" if throughput else ""
        loss_part = (
            f" (loss {_fmt_brief_num(float(latest_loss))})"
            if latest_loss is not None
            else ""
        )
        sentences.append(f"{st_part}{pct_part}{tp_part}{loss_part}.")

    latest_val = training.get("latest_val_score")
    val_points = training.get("val_points") or []
    epoch_points = training.get("epoch_points") or []
    ref_score = training.get("reference_score")
    higher_is_better = bool(training.get("higher_is_better", True))
    raw_val_lbl = str(
        training.get("latest_val_label")
        or training.get("primary_metric")
        or "Validation"
    )
    if "." in raw_val_lbl:
        raw_val_lbl = raw_val_lbl.rsplit(".", 1)[-1]
    val_subject = f"Validation ({raw_val_lbl.replace('_', ' ')})"

    if latest_val is not None:
        lv_f = float(latest_val)
        ref_str = ""
        if ref_score is not None:
            rf = float(ref_score)
            beat_ref = lv_f >= rf if higher_is_better else lv_f <= rf
            prep = "exceeding" if beat_ref else "toward"
            ref_str = f" {prep} the {_fmt_brief_num(rf)} reference"
        scored_eps = [ep for ep in epoch_points if ep.get("val_score") is not None]
        if scored_eps:
            last_ep_rec = scored_eps[-1]
            last_ep_num = last_ep_rec["epoch"]
            last_ep_tag = (
                f"{unit_label} {last_ep_num} ({last_ep_rec['phase_label']})"
                if last_ep_rec.get("phase_label")
                else f"{unit_label} {last_ep_num}"
            )
            delta_str = ""
            if len(scored_eps) >= 2:
                first_ep = scored_eps[0]
                first_ep_tag = (
                    f"{unit_label} {first_ep['epoch']} ({first_ep['phase_label']})"
                    if first_ep.get("phase_label")
                    else f"{unit_label} {first_ep['epoch']}"
                )
                delta = lv_f - float(first_ep["val_score"])
                sign = "+" if delta >= 0 else ""
                delta_str = f" ({sign}{_fmt_brief_num(delta)} since {first_ep_tag})"
            sentences.append(
                f"{val_subject} reached {_fmt_brief_num(lv_f)} in {last_ep_tag}"
                f"{delta_str}{ref_str}."
            )
        elif val_points:
            x_label = str(training.get("x_axis_label") or "Step")
            last_x = val_points[-1]["x"]
            last_x_txt = f"{int(last_x):,}" if float(last_x).is_integer() else f"{last_x:g}"
            delta_str = ""
            if len(val_points) >= 2:
                first_vp = val_points[0]
                delta = lv_f - float(first_vp["val_score"])
                sign = "+" if delta >= 0 else ""
                first_x_txt = (
                    f"{int(first_vp['x']):,}"
                    if float(first_vp["x"]).is_integer()
                    else f"{first_vp['x']:g}"
                )
                delta_str = f" ({sign}{_fmt_brief_num(delta)} since {x_label} {first_x_txt})"
            sentences.append(
                f"{val_subject} reached {_fmt_brief_num(lv_f)} at {x_label} {last_x_txt}"
                f"{delta_str}{ref_str}."
            )
        else:
            sentences.append(f"{val_subject} is {_fmt_brief_num(lv_f)}{ref_str}.")

    if not sentences:
        if evals:
            higher = policy.higher_is_better if policy is not None else True
            best_ev: EvalReceipt | None = None
            if focus_branch is not None:
                focus_evals = [ev for ev in evals if ev.branch_id == focus_branch.branch_id]
                if focus_evals:
                    eff_metric = (
                        policy.primary_metric
                        if policy is not None
                        else focus_evals[0].primary_metric
                    )
                    best_ev = _select_best_receipt(
                        focus_evals,
                        primary_metric=eff_metric,
                        higher_is_better=higher,
                    )
            if best_ev is None and policy is not None:
                best_ev = _select_best_receipt(
                    evals,
                    primary_metric=policy.primary_metric,
                    higher_is_better=higher,
                )
            if best_ev is not None and best_ev.primary_score is not None:
                best_txt = _fmt_brief_num(float(best_ev.primary_score))
                if focus_branch is not None and best_ev.branch_id == focus_branch.branch_id:
                    sentences.append(
                        f"{len(evals)} sealed evaluation(s) recorded; "
                        f"leading branch {focus_branch.display_name} achieved "
                        f"{best_ev.primary_metric} {best_txt}."
                    )
                else:
                    sentences.append(
                        f"{len(evals)} sealed evaluation(s) recorded; "
                        f"best {best_ev.primary_metric} is {best_txt}."
                    )
            else:
                sentences.append(f"{len(evals)} sealed evaluation(s) recorded.")
        else:
            active_lease_count = sum(1 for ls in all_leases if ls.state == LeaseState.ACTIVE)
            if active_lease_count > 0:
                sentences.append(
                    f"{active_lease_count} active compute lease(s) running "
                    "with 0 sealed evaluations yet."
                )
            elif focus_branch is not None:
                sentences.append(
                    f"Leading branch {focus_branch.display_name} has no active training "
                    "telemetry or sealed evaluations recorded yet."
                )
            else:
                sentences.append("No active training telemetry or sealed evaluations recorded yet.")

    summary = _clean_copy(" ".join(sentences))
    return {
        "headline": _clean_copy(headline),
        "summary": summary,
        "model_name": model_name,
        "model_params": model_params,
        "architecture_hint": architecture_hint,
        "branch_id": focus_branch.branch_id if focus_branch is not None else None,
        "branch_name": focus_branch.display_name if focus_branch is not None else None,
    }


def _clean_note_text(raw: str) -> str:
    text = _MD_LINK_RE.sub(r"\1", raw)
    text = re.sub(r"`([^`]+)`", r"\1", text)
    text = re.sub(r"\s+", " ", text).strip()
    return _clean_copy(text)


def _build_curated_feed(
    *,
    evals: Sequence[EvalReceipt],
    decisions: Sequence[DecisionRecord],
    mirrors: Sequence[CheckpointMirrorRecord],
    training: Mapping[str, Any],
    model_meta: Mapping[str, Any],
    tool_outputs: Sequence[Mapping[str, Any]],
    assistant_notes: Sequence[Mapping[str, Any]],
    job_events: Sequence[Mapping[str, Any]],
    session_events: Sequence[Mapping[str, Any]],
    branches: Sequence[BranchRecord] = (),
    focus_branch_id: str | None = None,
    focus_round_id: int | None = None,
) -> list[dict[str, Any]]:
    items: list[tuple[str, int, dict[str, Any]]] = []
    branch_by_id: dict[str, BranchRecord] = {b.branch_id: b for b in branches}

    def _clean_bid(raw: Any) -> str | None:
        return str(raw).strip() if isinstance(raw, str) and raw.strip() else None

    def _clean_rid(raw: Any) -> int | None:
        return int(raw) if isinstance(raw, int) and not isinstance(raw, bool) else None

    tool_branch_by_row: dict[int, tuple[str | None, int | None]] = {
        int(item["row_id"]): (_clean_bid(item.get("branch_id")), _clean_rid(item.get("round_id")))
        for item in tool_outputs
    }

    def _branch_fields(branch_id: str | None, round_id: int | None) -> dict[str, Any]:
        bm = branch_by_id.get(branch_id) if branch_id is not None else None
        return {
            "branch_id": branch_id,
            "round_id": round_id,
            "branch_name": bm.display_name if bm is not None else None,
            "branch_color_hex": branch_color_hex(bm.color_slot) if bm is not None else None,
        }

    for ev in evals:
        ts_str = _normalize_utc(ev.created_at).isoformat()
        score_str = f"{ev.primary_score:.5f}" if ev.primary_score is not None else "redacted"
        items.append(
            (
                ts_str,
                100000 + ev.eval_id,
                {
                    "id": f"eval-{ev.eval_id}",
                    "timestamp": ts_str,
                    "kind": "eval",
                    "title": _clean_copy(f"Eval #{ev.eval_id} ({ev.phase})"),
                    "detail": _clean_copy(f"{ev.primary_metric} = {score_str}"),
                    "raw_excerpt": None,
                    **_branch_fields(ev.branch_id, ev.round_id),
                },
            )
        )

    for idx, dec in enumerate(decisions):
        ts_str = _normalize_utc(dec.created_at).isoformat()
        rationale = dec.rationale.strip()
        detail = rationale[:240] + ("..." if len(rationale) > 240 else "")
        items.append(
            (
                ts_str,
                110000 + (dec.decision_id or idx),
                {
                    "id": f"decision-{dec.decision_id or idx}",
                    "timestamp": ts_str,
                    "kind": "decision",
                    "title": _clean_copy(f"Decision: {dec.action.value.upper()}"),
                    "detail": _clean_copy(detail or "No rationale recorded"),
                    "raw_excerpt": _truncate_excerpt(rationale) if len(rationale) > 240 else None,
                    **_branch_fields(dec.branch_id, dec.round_id),
                },
            )
        )

    for idx, mir in enumerate(mirrors):
        ts_str = _normalize_utc(mir.synced_at).isoformat()
        size_mb = float(mir.total_bytes) / (1024.0 * 1024.0)
        status_tag = "verified" if mir.verified else "unverified"
        items.append(
            (
                ts_str,
                120000 + idx,
                {
                    "id": f"mirror-{mir.mirror_id}",
                    "timestamp": ts_str,
                    "kind": "mirror",
                    "title": _clean_copy(f"Checkpoint mirrored ({mir.file_count} files)"),
                    "detail": _clean_copy(f"{size_mb:.1f} MB for {mir.job_id} ({status_tag})"),
                    "raw_excerpt": None,
                    **_branch_fields(mir.branch_id, None),
                },
            )
        )

    feed_unit_label = str(training.get("x_axis_label") or "Epoch")
    epoch_meta: dict[int, tuple[int, datetime]] = model_meta.get("epoch_meta") or {}
    epoch_points: list[dict[str, Any]] = list(training.get("epoch_points") or [])
    for ep in epoch_points:
        ep_num = int(ep["epoch"])
        row_id, ep_ts = epoch_meta.get(ep_num, (0, datetime.now(UTC)))
        ep_bid, ep_rid = tool_branch_by_row.get(row_id, (focus_branch_id, focus_round_id))
        ts_str = _normalize_utc(ep_ts).isoformat()
        tot = ep.get("total_epochs")
        phase_lbl = ep.get("phase_label")
        if phase_lbl:
            ep_label = f"{feed_unit_label} {ep_num} ({phase_lbl})"
        elif tot:
            ep_label = f"{feed_unit_label} {ep_num}/{tot}"
        else:
            ep_label = f"{feed_unit_label} {ep_num}"
        parts: list[str] = []
        if ep.get("loss") is not None:
            parts.append(f"loss={_fmt_brief_num(float(ep['loss']))}")
        if ep.get("val_score") is not None:
            v_lbl = ep.get("val_label") or "val"
            parts.append(f"{v_lbl}={_fmt_brief_num(float(ep['val_score']))}")
        if ep.get("tr_s") is not None:
            parts.append(f"tr={round(float(ep['tr_s']))}s")
        items.append(
            (
                ts_str,
                row_id,
                {
                    "id": f"epoch-{ep_num}",
                    "timestamp": ts_str,
                    "kind": "epoch",
                    "title": _clean_copy(f"{ep_label} complete"),
                    "detail": _clean_copy(" | ".join(parts) or "Completed"),
                    "raw_excerpt": None,
                    **_branch_fields(ep_bid, ep_rid),
                },
            )
        )

    step_points: list[dict[str, Any]] = list(training.get("step_points") or [])
    if step_points:
        latest_sp = step_points[-1]
        sp_ep = latest_sp.get("epoch")
        sp_step = latest_sp.get("step")
        sp_tot = latest_sp.get("total_steps")
        sp_phase_lbl = latest_sp.get("phase_label")
        if sp_ep is not None:
            latest_ep_num = int(epoch_points[-1]["epoch"]) if epoch_points else -1
            if not epoch_points or int(sp_ep) > latest_ep_num:
                step_ts = datetime.now(UTC)
                step_row_id = 0
                ep_prefix = f"[ep {int(sp_ep):02d}"
                phase_prefix = f"[{sp_phase_lbl} " if sp_phase_lbl else None
                frac_tok = f"{sp_step}/{sp_tot}" if sp_step is not None and sp_tot else None
                for out_item in reversed(tool_outputs):
                    out_txt = str(out_item.get("output") or "")
                    if (
                        (phase_prefix and phase_prefix in out_txt)
                        or ep_prefix in out_txt
                        or (frac_tok and frac_tok in out_txt)
                    ):
                        step_ts = out_item["timestamp"]
                        step_row_id = int(out_item["row_id"])
                        break
                st_bid, st_rid = tool_branch_by_row.get(
                    step_row_id, (focus_branch_id, focus_round_id)
                )
                ts_str = _normalize_utc(step_ts).isoformat()
                parts = []
                if latest_sp.get("loss") is not None:
                    parts.append(f"loss={_fmt_brief_num(float(latest_sp['loss']))}")
                if latest_sp.get("rate"):
                    parts.append(str(latest_sp["rate"]))
                if latest_sp.get("lr") is not None:
                    parts.append(f"lr={float(latest_sp['lr']):.2e}")
                step_desc = (
                    f"{sp_step}/{sp_tot}"
                    if sp_step is not None and sp_tot
                    else str(sp_step if sp_step is not None else "")
                )
                step_head = (
                    f"{feed_unit_label} {sp_ep} ({sp_phase_lbl}) step {step_desc}"
                    if sp_phase_lbl
                    else f"{feed_unit_label} {sp_ep} step {step_desc}"
                )
                items.append(
                    (
                        ts_str,
                        step_row_id,
                        {
                            "id": f"step-{sp_ep}-{sp_step}",
                            "timestamp": ts_str,
                            "kind": "step",
                            "title": _clean_copy(step_head.strip()),
                            "detail": _clean_copy(" | ".join(parts) or "Running"),
                            "raw_excerpt": None,
                            **_branch_fields(st_bid, st_rid),
                        },
                    )
                )
        elif sp_step is not None:
            x_label = str(training.get("x_axis_label") or "Step")
            step_ts = datetime.now(UTC)
            step_row_id = 0
            tok_candidates = [f"{sp_step}/{sp_tot}"] if sp_tot else []
            tok_candidates.append(f"{x_label.lower()} {sp_step}")
            tok_candidates.append(f"[{sp_step}]")
            for out_item in reversed(tool_outputs):
                out_low = str(out_item.get("output") or "").lower()
                if any(tok in out_low for tok in tok_candidates):
                    step_ts = out_item["timestamp"]
                    step_row_id = int(out_item["row_id"])
                    break
            st_bid, st_rid = tool_branch_by_row.get(
                step_row_id, (focus_branch_id, focus_round_id)
            )
            ts_str = _normalize_utc(step_ts).isoformat()
            parts = []
            if latest_sp.get("loss") is not None:
                parts.append(f"loss={_fmt_brief_num(float(latest_sp['loss']))}")
            if latest_sp.get("rate"):
                parts.append(str(latest_sp["rate"]))
            if latest_sp.get("lr") is not None:
                parts.append(f"lr={float(latest_sp['lr']):.2e}")
            step_title = (
                f"{x_label} {int(sp_step):,}/{int(sp_tot):,}"
                if sp_tot
                else f"{x_label} {int(sp_step):,}"
            )
            items.append(
                (
                    ts_str,
                    step_row_id,
                    {
                        "id": f"step-{sp_step}",
                        "timestamp": ts_str,
                        "kind": "step",
                        "title": _clean_copy(step_title),
                        "detail": _clean_copy(" | ".join(parts) or "Running"),
                        "raw_excerpt": None,
                        **_branch_fields(st_bid, st_rid),
                    },
                )
            )

    for jev in job_events:
        ts_str = _normalize_utc(jev["timestamp"]).isoformat()
        items.append(
            (
                ts_str,
                int(jev["row_id"]),
                {
                    "id": f"job-{jev['row_id']}",
                    "timestamp": ts_str,
                    "kind": str(jev["kind"]),
                    "title": _clean_copy(str(jev["title"])),
                    "detail": _clean_copy(str(jev["detail"])),
                    "raw_excerpt": jev.get("raw_excerpt"),
                    **_branch_fields(
                        _clean_bid(jev.get("branch_id")),
                        _clean_rid(jev.get("round_id")),
                    ),
                },
            )
        )

    for sev in session_events:
        ev_type = str(sev["event_type"])
        if ev_type not in {
            "session_error",
            "session_interrupted",
            "session_completed",
            "session_max_turns",
        }:
            continue
        ts_str = _normalize_utc(sev["timestamp"]).isoformat()
        kind = "alert" if ev_type in {"session_error", "session_interrupted"} else "job"
        items.append(
            (
                ts_str,
                int(sev["row_id"]),
                {
                    "id": f"session-{sev['row_id']}",
                    "timestamp": ts_str,
                    "kind": kind,
                    "title": _clean_copy(ev_type.replace("_", " ").title()),
                    "detail": _clean_copy(str(sev.get("message") or ev_type)),
                    "raw_excerpt": None,
                    **_branch_fields(
                        _clean_bid(sev.get("branch_id")),
                        _clean_rid(sev.get("round_id")),
                    ),
                },
            )
        )

    # Group consecutive file edit tool events (per branch/round) into concise "code" entries
    pending_files: list[str] = []
    pending_ts: datetime | None = None
    pending_row_id = 0
    pending_branch_id: str | None = None
    pending_round_id: int | None = None

    def _flush_code_group() -> None:
        nonlocal pending_files, pending_ts, pending_row_id, pending_branch_id, pending_round_id
        if not pending_files or pending_ts is None:
            return
        unique_names = list(dict.fromkeys(pending_files))
        shown = ", ".join(unique_names[:4])
        extra = f" (+{len(unique_names) - 4} more)" if len(unique_names) > 4 else ""
        ts_str = _normalize_utc(pending_ts).isoformat()
        items.append(
            (
                ts_str,
                pending_row_id,
                {
                    "id": f"code-{pending_row_id}",
                    "timestamp": ts_str,
                    "kind": "code",
                    "title": _clean_copy(f"Updated {shown}{extra}"),
                    "detail": _clean_copy(f"Modified {len(unique_names)} file(s)"),
                    "raw_excerpt": None,
                    **_branch_fields(pending_branch_id, pending_round_id),
                },
            )
        )
        pending_files = []
        pending_ts = None
        pending_row_id = 0
        pending_branch_id = None
        pending_round_id = None

    for item in tool_outputs:
        tname = str(item.get("tool_name") or "")
        if tname in _FILE_EDIT_TOOL_NAMES:
            item_bid = _clean_bid(item.get("branch_id"))
            item_rid = _clean_rid(item.get("round_id"))
            if pending_files and (item_bid != pending_branch_id or item_rid != pending_round_id):
                _flush_code_group()
            params = item.get("parameters")
            raw_path = ""
            if isinstance(params, Mapping):
                raw_path = str(
                    params.get("Path")
                    or params.get("TargetFile")
                    or params.get("path")
                    or params.get("file_path")
                    or ""
                )
            bname = Path(raw_path).name if raw_path else tname
            pending_files.append(bname)
            pending_ts = item["timestamp"]
            pending_row_id = int(item["row_id"])
            pending_branch_id = item_bid
            pending_round_id = item_rid
        else:
            _flush_code_group()
    _flush_code_group()

    for note in assistant_notes:
        raw_text = _sanitize_note_text(str(note.get("text") or ""))
        if not raw_text:
            continue
        cleaned = _clean_note_text(raw_text)
        if len(cleaned) < 12:
            continue
        ts_str = _normalize_utc(note["timestamp"]).isoformat()
        detail = cleaned[:260] + ("..." if len(cleaned) > 260 else "")
        items.append(
            (
                ts_str,
                int(note["row_id"]),
                {
                    "id": f"note-{note['row_id']}",
                    "timestamp": ts_str,
                    "kind": "note",
                    "title": "Assistant update",
                    "detail": detail,
                    "raw_excerpt": _truncate_excerpt(raw_text) if len(cleaned) > 260 else None,
                    **_branch_fields(
                        _clean_bid(note.get("branch_id")),
                        _clean_rid(note.get("round_id")),
                    ),
                },
            )
        )

    items.sort(key=lambda entry: (entry[0], entry[1]), reverse=True)
    return [entry[2] for entry in items[:30]]


def _collect_portfolio_branch_states(
    *,
    paths: LabPaths,
    policy: CampaignPolicy | None,
    anchors: Mapping[str, Any],
    branches: Sequence[BranchRecord],
    rounds: Sequence[RoundAllocation],
    evals: Sequence[EvalReceipt],
    mirrors: Sequence[CheckpointMirrorRecord],
    all_leases: Sequence[LeaseRecord],
    tool_outputs: Sequence[Mapping[str, Any]],
    tool_outputs_by_branch: Mapping[str | None, Sequence[Mapping[str, Any]]] | None = None,
    live_jobs: Mapping[str, Mapping[str, Any]],
) -> tuple[bool, int, list[dict[str, Any]]]:
    ordered = _sort_branches(branches)
    portfolio_enabled = bool(
        (policy is not None and policy.exploration_mode == ExplorationMode.PORTFOLIO)
        or len(ordered) > 0
    )
    current_round = _resolve_current_round(
        ordered,
        rounds,
        evals,
        portfolio_enabled=portfolio_enabled,
    )
    if not ordered:
        return portfolio_enabled, current_round, []

    evals_by_id = {ev.eval_id: ev for ev in evals}
    evals_by_branch: dict[str, list[EvalReceipt]] = {}
    for ev in evals:
        if ev.branch_id is not None:
            evals_by_branch.setdefault(ev.branch_id, []).append(ev)

    alloc_by_branch: dict[str, RoundAllocation] = {}
    for alloc in rounds:
        prev = alloc_by_branch.get(alloc.branch_id)
        if prev is None or alloc.round_id >= prev.round_id:
            alloc_by_branch[alloc.branch_id] = alloc

    primary_metric = policy.primary_metric if policy is not None else None
    higher_is_better = policy.higher_is_better if policy is not None else True

    untagged_outputs: Sequence[Mapping[str, Any]] = (
        tool_outputs_by_branch.get(None, ())
        if tool_outputs_by_branch is not None
        else [item for item in tool_outputs if item.get("branch_id") is None]
    )

    branch_states: list[dict[str, Any]] = []
    for branch in ordered:
        bid = branch.branch_id
        b_live_jobs = {jid: lj for jid, lj in live_jobs.items() if lj.get("branch_id") == bid}
        b_job_ids = set(b_live_jobs)
        b_job_lease_ids = {
            str(lj["lease_id"]) for lj in b_live_jobs.values() if lj.get("lease_id")
        }
        own_leases = [ls for ls in all_leases if ls.branch_id == bid]
        b_leases = [
            ls for ls in all_leases if ls.branch_id == bid or ls.lease_id in b_job_lease_ids
        ]
        b_live_leases = [ls for ls in own_leases if ls.state in _LIVE_LEASE_STATES]
        b_live_lease = b_live_leases[-1] if b_live_leases else None

        own_outputs: Sequence[Mapping[str, Any]] = (
            tool_outputs_by_branch.get(bid, ())
            if tool_outputs_by_branch is not None
            else [item for item in tool_outputs if item.get("branch_id") == bid]
        )
        b_tool_outputs: list[Mapping[str, Any]] = list(own_outputs)
        seen_rows: set[int] = {int(item["row_id"]) for item in b_tool_outputs}
        job_id_patterns = [
            re.compile(rf"(?<![A-Za-z0-9_.-]){re.escape(jid)}(?![A-Za-z0-9_.-])")
            for jid in sorted(b_job_ids)
        ]
        if job_id_patterns and untagged_outputs:
            added_untagged = False
            for item in untagged_outputs:
                rid = int(item["row_id"])
                if rid in seen_rows:
                    continue
                params = item.get("parameters")
                cmd = (
                    str(params.get("CommandLine") or params.get("command") or "")
                    if isinstance(params, Mapping)
                    else ""
                )
                out = str(item.get("output") or "")
                if any(p.search(cmd) or p.search(out) for p in job_id_patterns):
                    seen_rows.add(rid)
                    b_tool_outputs.append(item)
                    added_untagged = True
            if added_untagged:
                b_tool_outputs.sort(key=lambda item: int(item["row_id"]))

        b_active_job, _ = _extract_jobs_and_active_job(
            b_tool_outputs,
            b_leases,
            live_jobs=b_live_jobs,
            episode_start_ts=None,
        )
        b_mirror_job_ids = set(b_job_ids)
        if b_active_job is not None and b_active_job.get("job_id"):
            b_mirror_job_ids.add(str(b_active_job["job_id"]))
        b_mirrors = [
            m
            for m in mirrors
            if m.branch_id == bid or (m.branch_id is None and m.job_id in b_mirror_job_ids)
        ]
        b_training, b_model_meta = _parse_training_telemetry(
            b_tool_outputs,
            b_active_job,
            policy,
            anchors,
            paths=paths,
            mirrors=b_mirrors,
            episode_start_ts=None,
            live_jobs=b_live_jobs,
        )
        b_training["model_name"] = (
            b_model_meta.get("model_name") or b_model_meta.get("architecture_hint")
        )
        b_training["model_params"] = b_model_meta.get("model_params")
        b_training["architecture_hint"] = b_model_meta.get("architecture_hint")

        b_evals = evals_by_branch.get(bid, [])
        best_ev = _branch_best_eval(
            branch,
            evals_by_id,
            b_evals,
            primary_metric=primary_metric,
            higher_is_better=higher_is_better,
        )
        latest_alloc = alloc_by_branch.get(bid)
        round_eval_cap = (
            latest_alloc.eval_cap if latest_alloc is not None else branch.round_eval_cap
        )
        round_budget_cap = (
            latest_alloc.budget_cap if latest_alloc is not None else branch.round_budget_cap
        )
        base_cost_spent = (
            float(latest_alloc.cost_spent)
            if latest_alloc is not None and latest_alloc.cost_spent > 0.0
            else float(_finite_float(branch.cumulative_cost) or 0.0)
        )
        branch_states.append(
            {
                "branch": branch,
                "round_id": (
                    latest_alloc.round_id if latest_alloc is not None else branch.created_round
                ),
                "own_leases": own_leases,
                "live_lease": b_live_lease,
                "active_job": b_active_job,
                "training": b_training,
                "model_meta": b_model_meta,
                "best_eval_id": best_ev.eval_id if best_ev is not None else branch.best_eval_id,
                "best_score": (
                    _finite_float(best_ev.primary_score) if best_ev is not None else None
                ),
                "evals_used": _branch_evals_used(branch, b_evals),
                "round_evals_used": (
                    int(latest_alloc.evals_used) if latest_alloc is not None else None
                ),
                "round_eval_cap": round_eval_cap,
                "base_cost_spent": base_cost_spent,
                "base_cumulative_cost": float(_finite_float(branch.cumulative_cost) or 0.0),
                "round_budget_cap": _finite_float(round_budget_cap),
            }
        )

    return portfolio_enabled, current_round, branch_states


def _branch_has_telemetry(entry: Mapping[str, Any]) -> bool:
    tr = entry.get("training")
    if not isinstance(tr, Mapping):
        return False
    return bool(tr.get("step_points") or tr.get("epoch_points") or tr.get("val_points"))


def _select_portfolio_focus_entry(
    branch_states: Sequence[Mapping[str, Any]],
    *,
    active_job: Mapping[str, Any] | None,
    higher_is_better: bool,
) -> Mapping[str, Any] | None:
    if not branch_states:
        return None

    surviving = [
        entry
        for entry in branch_states
        if entry["branch"].state not in {BranchState.PRUNED, BranchState.FAILED}
    ]

    # 1. Actively running job (prefer surviving branches first).
    for pool in (surviving, branch_states):
        running_entries = [
            entry
            for entry in pool
            if entry["active_job"] is not None
            and str(entry["active_job"].get("state") or "").upper() == "RUNNING"
        ]
        if running_entries:
            if (
                active_job is not None
                and str(active_job.get("state") or "").upper() == "RUNNING"
            ):
                active_jid = active_job.get("job_id")
                for entry in running_entries:
                    if entry["active_job"].get("job_id") == active_jid:
                        return entry
            return running_entries[-1]

    # 2. No branch has a RUNNING job: never fall back to a PRUNED/FAILED branch.
    if not surviving:
        return None

    # 2a. Prefer the winning / highest-scoring surviving branch.
    scored = [
        entry
        for entry in surviving
        if entry.get("best_score") is not None and math.isfinite(float(entry["best_score"]))
    ]
    if scored:
        best_val = (
            max(float(e["best_score"]) for e in scored)
            if higher_is_better
            else min(float(e["best_score"]) for e in scored)
        )
        tied = [e for e in scored if float(e["best_score"]) == best_val]
        if len(tied) == 1:
            return tied[0]
        tied_with_tel = [e for e in tied if _branch_has_telemetry(e)]
        cand = tied_with_tel if tied_with_tel else tied
        return max(
            cand,
            key=lambda e: (
                _normalize_utc(e["branch"].updated_at),
                -int(e["branch"].color_slot),
            ),
        )

    # 2b. No survivor has a sealed score yet: prefer most recent survivor with telemetry or job.
    with_tel = [e for e in surviving if _branch_has_telemetry(e)]
    if with_tel:
        return max(
            with_tel,
            key=lambda e: (
                _normalize_utc(e["branch"].updated_at),
                -int(e["branch"].color_slot),
            ),
        )
    with_job = [e for e in surviving if e["active_job"] is not None]
    if with_job:
        return max(
            with_job,
            key=lambda e: (
                _normalize_utc(e["branch"].updated_at),
                -int(e["branch"].color_slot),
            ),
        )

    # 2c. Otherwise focus the most recently updated surviving branch (with clean source="none").
    return max(
        surviving,
        key=lambda e: (
            _normalize_utc(e["branch"].updated_at),
            -int(e["branch"].color_slot),
        ),
    )


def _collect_live_state_sync(paths: LabPaths) -> dict[str, Any]:
    policy = _load_display_policy(paths)
    lab_id = policy.lab_id if policy is not None else paths.lab_home.name
    ro_data = _load_ro_lab_data(paths, lab_id)

    evals: list[EvalReceipt] = ro_data["evals"]
    decisions: list[DecisionRecord] = ro_data["decisions"]
    mirrors: list[CheckpointMirrorRecord] = ro_data["mirrors"]
    all_leases: list[LeaseRecord] = ro_data["all_leases"]
    turns: list[dict[str, Any]] = ro_data["turns"]
    branches: list[BranchRecord] = ro_data["branches"]
    rounds: list[RoundAllocation] = ro_data["rounds"]

    norm = _normalize_turns(turns)
    episode_start_ts: datetime | None = turns[0]["timestamp"] if turns else None
    live_jobs = _read_live_jobs_snapshot(
        paths, episode_start_ts=episode_start_ts, all_leases=all_leases
    )
    active_job, job_events = _extract_jobs_and_active_job(
        norm["tool_outputs"],
        all_leases,
        live_jobs=live_jobs,
        episode_start_ts=episode_start_ts,
    )
    training, model_meta = _parse_training_telemetry(
        norm["tool_outputs"],
        active_job,
        policy,
        ro_data["anchors"],
        paths=paths,
        mirrors=mirrors,
        episode_start_ts=episode_start_ts,
        live_jobs=live_jobs,
    )

    portfolio_enabled, current_round, branch_states = _collect_portfolio_branch_states(
        paths=paths,
        policy=policy,
        anchors=ro_data["anchors"],
        branches=branches,
        rounds=rounds,
        evals=evals,
        mirrors=mirrors,
        all_leases=all_leases,
        tool_outputs=norm["tool_outputs"],
        tool_outputs_by_branch=norm["tool_outputs_by_branch"],
        live_jobs=live_jobs,
    )

    focus_branch: BranchRecord | None = None
    focus_round_id: int | None = None
    if portfolio_enabled and branch_states:
        higher_is_better = policy.higher_is_better if policy is not None else True
        chosen_entry = _select_portfolio_focus_entry(
            branch_states,
            active_job=active_job,
            higher_is_better=higher_is_better,
        )
        if chosen_entry is not None:
            focus_branch = chosen_entry["branch"]
            focus_round_id = chosen_entry.get("round_id")
            active_job = chosen_entry["active_job"]
            training = dict(chosen_entry["training"])
            model_meta = dict(chosen_entry["model_meta"])
            if not model_meta.get("model_name") and focus_branch.display_name:
                model_meta["model_name"] = focus_branch.display_name
            if not model_meta.get("architecture_hint") and focus_branch.architecture_family:
                model_meta["architecture_hint"] = focus_branch.architecture_family
            if not training.get("model_name") and model_meta.get("model_name"):
                training["model_name"] = model_meta["model_name"]
            if not training.get("architecture_hint") and model_meta.get("architecture_hint"):
                training["architecture_hint"] = model_meta["architecture_hint"]
        else:
            active_job = None
            training, model_meta = _parse_training_telemetry(
                [],
                None,
                policy,
                ro_data["anchors"],
                paths=paths,
                mirrors=[],
                episode_start_ts=None,
                live_jobs={},
            )

    eval_cost = float(ro_data["eval_compute_cost"])
    lease_cost = sum(_finite_float(ls.estimated_cost) or 0.0 for ls in all_leases)
    recorded_used = eval_cost + lease_cost

    verified_mirrors = [m for m in mirrors if m.verified]
    last_mirror = verified_mirrors[-1] if verified_mirrors else (mirrors[-1] if mirrors else None)

    feed = _build_curated_feed(
        evals=evals,
        decisions=decisions,
        mirrors=mirrors,
        training=training,
        model_meta=model_meta,
        tool_outputs=norm["tool_outputs"],
        assistant_notes=norm["assistant_notes"],
        job_events=job_events,
        session_events=norm["session_events"],
        branches=branches,
        focus_branch_id=focus_branch.branch_id if focus_branch is not None else None,
        focus_round_id=focus_round_id,
    )

    capacity_wait = _read_capacity_wait_sync(paths)
    eff_fb = policy.feedback_mode if policy is not None else FeedbackMode.FULL
    has_redacted = any(ev.redacted for ev in evals if ev.phase == "research")
    ensembles = _ro_load_ensembles_for_web(
        paths, feedback_mode=eff_fb, has_redacted_evals=has_redacted
    )

    return {
        "lab_id": lab_id,
        "archive_dir": paths.archive_dir,
        "policy": policy,
        "evals": evals,
        "decisions": decisions,
        "all_leases": all_leases,
        "recorded_used": recorded_used,
        "latest_ep": ro_data["latest_ep"],
        "total_turns": int(ro_data["total_turns"]),
        "norm": norm,
        "active_job": active_job,
        "training": training,
        "model_meta": model_meta,
        "focus_branch": focus_branch,
        "last_mirror": _format_mirror_record(last_mirror) if last_mirror else None,
        "feed": feed,
        "portfolio_enabled": portfolio_enabled,
        "current_round": current_round,
        "branch_states": branch_states,
        "rounds": ro_data["rounds"],
        "anchors": ro_data["anchors"],
        "diversity_pairs": ro_data["diversity_pairs"],
        "steering_notes": ro_data["steering_notes"],
        "ensembles": ensembles,
        "teacher_manifest": ro_data["teacher_manifest"],
        "catalog_priors": ro_data["catalog_priors"],
        "capacity_wait": capacity_wait,
    }


def _build_live_payload_from_state(
    state: Mapping[str, Any],
    *,
    active: bool,
    phase: str,
    now: datetime | None = None,
) -> dict[str, Any]:
    ref_now = _normalize_utc(now) if now is not None else datetime.now(UTC)
    policy: CampaignPolicy | None = state["policy"]
    evals: list[EvalReceipt] = state["evals"]
    decisions: list[DecisionRecord] = state["decisions"]
    all_leases: list[LeaseRecord] = state["all_leases"]
    norm: Mapping[str, Any] = state["norm"]
    active_job: dict[str, Any] | None = state["active_job"]
    training: dict[str, Any] = dict(state["training"])

    accrued_delta, burn_rate = _compute_live_lease_accrual(all_leases, ref_now)
    recorded_used = float(state["recorded_used"])
    live_used = recorded_used + accrued_delta
    active_lease_count = sum(
        1
        for ls in all_leases
        if ls.state
        in {LeaseState.PROVISIONING, LeaseState.ACTIVE, LeaseState.IDLE, LeaseState.TERMINATING}
    )

    open_active_tools: list[Mapping[str, Any]] = norm["open_active_tools"]
    next_check_at: str | None = None
    next_check_label: str | None = None

    if active:
        for tool in reversed(open_active_tools):
            if str(tool.get("tool_name") or "") != "schedule":
                continue
            params = tool.get("parameters")
            if not isinstance(params, Mapping):
                continue
            dur = params.get("DurationSeconds")
            if (
                isinstance(dur, (int, float))
                and not isinstance(dur, bool)
                and math.isfinite(float(dur))
                and float(dur) > 0.0
            ):
                turn_ts = _normalize_utc(tool["timestamp"])
                next_dt: datetime | None
                try:
                    next_dt = turn_ts + timedelta(seconds=float(dur))
                except (OverflowError, ValueError):
                    next_dt = None
                if next_dt is not None and next_dt > ref_now:
                    next_check_at = next_dt.isoformat()
                    raw_prompt = re.sub(r"\s+", " ", str(params.get("Prompt") or "")).strip()
                    if raw_prompt:
                        cleaned = _clean_copy(raw_prompt)
                        next_check_label = (
                            cleaned[:69].rstrip() + "..." if len(cleaned) > 72 else cleaned
                        )
                    else:
                        next_check_label = "Scheduled check-in"
                break

    latest_session_event = norm["latest_session_event"]
    latest_decision_action = decisions[-1].action.value if decisions else None
    has_eval_cmd = any(
        _is_eval_command(str(t.get("tool_name") or ""), t.get("parameters") or {})
        for t in open_active_tools
    )
    has_gpu_cmd = any(
        _is_gpu_command(str(t.get("tool_name") or ""), t.get("parameters") or {})
        for t in open_active_tools
    )
    has_running_job = active_job is not None and str(active_job.get("state") or "") == "RUNNING"

    # Check if latest job itself ended in failure without a subsequent recovery
    job_failure_unresolved = False
    if active_job is not None and str(active_job.get("state") or "") in _FAILURE_JOB_STATES:
        last_tool = norm["tool_outputs"][-1] if norm["tool_outputs"] else None
        if (
            last_tool is None
            or last_tool.get("state") == "ERROR"
            or active_job["job_id"] in str(last_tool.get("output") or "")
        ):
            job_failure_unresolved = True

    portfolio_enabled = bool(state.get("portfolio_enabled", False))
    current_round = int(state.get("current_round", 0))
    branch_states: Sequence[Mapping[str, Any]] = state.get("branch_states") or ()
    if portfolio_enabled and branch_states:
        pruned_branch_ids = {
            entry["branch"].branch_id
            for entry in branch_states
            if entry["branch"].state == BranchState.PRUNED
        }
        failure_by_branch = norm.get("has_unresolved_failure_by_branch")
        if isinstance(failure_by_branch, Mapping):
            has_unresolved_failure = any(
                bool(failed) and bid not in pruned_branch_ids
                for bid, failed in failure_by_branch.items()
            )
        else:
            has_unresolved_failure = bool(norm["has_unresolved_failure"])
    else:
        has_unresolved_failure = bool(norm["has_unresolved_failure"])

    raw_cw = state.get("capacity_wait")
    capacity_wait: dict[str, Any] | None = None
    if active and isinstance(raw_cw, Mapping) and raw_cw.get("state") == "WAITING_FOR_CAPACITY":
        capacity_wait = _refresh_capacity_wait_elapsed(raw_cw, ref_now)

    if not active:
        if (
            latest_session_event in _TERMINAL_SESSION_EVENTS
            or latest_decision_action == "stop"
        ):
            agent_state = "completed"
        else:
            agent_state = "idle"
    elif capacity_wait is not None and not has_running_job:
        agent_state = "waiting"
    elif has_eval_cmd:
        agent_state = "evaluating"
    elif has_running_job or has_gpu_cmd:
        agent_state = "training"
    elif next_check_at is not None:
        agent_state = "waiting"
    elif has_unresolved_failure or job_failure_unresolved:
        agent_state = "alert"
    else:
        agent_state = "thinking"

    if not active:
        training["is_active"] = False

    portfolio_branches_out: list[dict[str, Any]] = []
    for entry in branch_states:
        branch: BranchRecord = entry["branch"]
        b_training = dict(entry["training"])
        if not active:
            b_training["is_active"] = False
        b_own_leases: Sequence[LeaseRecord] = entry["own_leases"]
        b_accrued_delta, _b_burn = _compute_live_lease_accrual(b_own_leases, ref_now)
        b_live_lease: LeaseRecord | None = entry["live_lease"]
        serialized_lease: dict[str, Any] | None = None
        if b_live_lease is not None:
            serialized_lease = {
                "lease_id": b_live_lease.lease_id,
                "branch_id": b_live_lease.branch_id,
                "backend": b_live_lease.backend,
                "gpu_shape": b_live_lease.gpu_shape,
                "state": b_live_lease.state.value,
                "burn_rate_per_hr": float(_finite_float(b_live_lease.burn_rate_per_hr) or 0.0),
                "estimated_cost": float(_finite_float(b_live_lease.estimated_cost) or 0.0),
                "live_estimated_cost": _lease_live_estimated_cost(b_live_lease, ref_now),
            }
        portfolio_branches_out.append(
            {
                "branch_id": branch.branch_id,
                "display_name": branch.display_name,
                "architecture_family": branch.architecture_family,
                "hypothesis": branch.hypothesis,
                "state": branch.state.value,
                "color_slot": branch.color_slot,
                "color_hex": branch_color_hex(branch.color_slot),
                "parent_branch_id": branch.parent_branch_id,
                "secondary_parent_ids": list(branch.secondary_parent_ids),
                "created_round": branch.created_round,
                "pruned_round": branch.pruned_round,
                "prune_rationale": branch.prune_rationale,
                "best_eval_id": entry["best_eval_id"],
                "best_score": entry["best_score"],
                "evals_used": entry["evals_used"],
                "round_evals_used": entry["round_evals_used"],
                "round_eval_cap": entry["round_eval_cap"],
                "cost_spent": float(entry["base_cost_spent"]) + b_accrued_delta,
                "cumulative_cost": float(entry["base_cumulative_cost"]) + b_accrued_delta,
                "round_budget_cap": entry["round_budget_cap"],
                "active_job": (
                    dict(entry["active_job"]) if entry["active_job"] is not None else None
                ),
                "lease": serialized_lease,
                "training": b_training,
            }
        )

    any_branch_job_running = any(
        b.get("active_job") is not None
        and str(b["active_job"].get("state") or "").upper() == "RUNNING"
        for b in portfolio_branches_out
    )
    latest_coord_dt: datetime | None = norm.get("latest_coordinator_turn_at")
    recent_coordinator_event = (
        latest_coord_dt is not None
        and (ref_now - _normalize_utc(latest_coord_dt)).total_seconds() <= 180.0
    )
    coordinator_active = bool(
        portfolio_enabled
        and active
        and not any_branch_job_running
        and (phase.lower() == "coordinator" or recent_coordinator_event)
    )
    portfolio_payload: dict[str, Any] = {
        "enabled": portfolio_enabled,
        "current_round": current_round,
        "max_parallel_branches": policy.max_parallel_branches if policy is not None else 1,
        "target_branches": policy.portfolio_branches if policy is not None else 1,
        "portfolio_schedule": (
            policy.portfolio_schedule.value if policy is not None else "sync"
        ),
        "coordinator_active": coordinator_active,
        "palette": list(PORTFOLIO_PALETTE),
        "branches": portfolio_branches_out,
    }
    if portfolio_enabled:
        eff_metric = (
            policy.primary_metric
            if policy is not None
            else (evals[0].primary_metric if evals else "")
        )
        eff_higher = policy.higher_is_better if policy is not None else True
        eff_feedback = policy.feedback_mode if policy is not None else FeedbackMode.FULL
        raw_arch_dir = state.get("archive_dir")
        archive_dir = raw_arch_dir if isinstance(raw_arch_dir, Path) else Path("/nonexistent")
        research_evals = [ev for ev in evals if ev.phase == "research"]
        has_redacted = any(ev.redacted for ev in research_evals)
        live_branches = [entry["branch"] for entry in branch_states]
        diversity = build_portfolio_diversity(
            archive_dir=archive_dir,
            branches=live_branches,
            eligible_evals=research_evals,
            pairs=state.get("diversity_pairs") or (),
            primary_metric=eff_metric,
            higher_is_better=eff_higher,
            feedback_mode=eff_feedback,
            has_redacted_evals=has_redacted,
            strict_web_redaction=True,
        )
        pareto = compute_pareto_frontier(
            research_evals,
            primary_metric=eff_metric,
            higher_is_better=eff_higher,
            feedback_mode=eff_feedback,
            has_redacted_evals=has_redacted,
            strict_web_redaction=True,
        )
        pareto_branch_set = set(pareto.get("pareto_branch_ids") or [])
        for b_out in portfolio_branches_out:
            b_out["on_pareto_front"] = (
                None if pareto["redacted"] else (b_out["branch_id"] in pareto_branch_set)
            )
        portfolio_payload["diversity"] = diversity
        portfolio_payload["error_correlation_matrix"] = diversity["error_correlation_matrix"]
        portfolio_payload["best_pair_blend_gain"] = diversity["best_pair_blend_gain"]
        portfolio_payload["pareto_frontier"] = pareto
        if policy is not None:
            portfolio_payload["scorecard"] = build_portfolio_scorecard(
                policy=policy,
                branches=live_branches,
                allocations=state.get("rounds") or (),
                evals=evals,
                decisions=decisions,
                steering_notes=state.get("steering_notes") or (),
                anchors=state.get("anchors"),
                strict_redaction=True,
            )

    briefing = _build_briefing(
        agent_state=agent_state,
        model_meta=state["model_meta"],
        active_job=active_job,
        training=training,
        evals=evals,
        policy=policy,
        all_leases=all_leases,
        focus_branch=state.get("focus_branch"),
        capacity_wait=capacity_wait,
        has_running_job=has_running_job,
    )

    steering_notes: list[dict[str, Any]] = list(state.get("steering_notes") or [])
    last_event_at_dt: datetime | None = norm["last_event_at"]
    return {
        "lab_id": state["lab_id"],
        "active": active,
        "phase": phase,
        "server_time": ref_now.isoformat(),
        "agent": {
            "state": agent_state,
            "episode_id": state["latest_ep"],
            "turn_count": state["total_turns"],
            "last_event_at": _normalize_utc(last_event_at_dt).isoformat()
            if last_event_at_dt is not None
            else None,
            "next_check_at": next_check_at,
            "next_check_label": next_check_label,
        },
        "briefing": briefing,
        "capacity_wait": capacity_wait,
        "compute": {
            "recorded_used": recorded_used,
            "live_used": live_used,
            "max_budget": policy.max_compute_budget if policy is not None else 0.0,
            "reserve_budget": policy.reserve_budget if policy is not None else 0.0,
            "unit": policy.budget_unit if policy is not None else "ccu",
            "active_burn_rate_per_hr": burn_rate,
            "active_leases": active_lease_count,
        },
        "active_job": active_job,
        "training": training,
        "portfolio": portfolio_payload,
        "ensembles": state.get("ensembles", []),
        "teacher_manifest": state.get("teacher_manifest"),
        "catalog_priors": state.get("catalog_priors", []),
        "steering_note_count": len(steering_notes),
        "steering_notes": steering_notes,
        "last_mirror": state["last_mirror"],
        "feed": state["feed"],
    }


def _build_lab_live_sync(paths: LabPaths) -> dict[str, Any]:
    state = _collect_live_state_sync(paths)
    return _build_live_payload_from_state(state, active=False, phase="idle")


async def get_lab_live(labs_root: Path, lab_id: str) -> dict[str, Any]:
    """Return read-only live telemetry, training progress, active job, and briefing."""
    paths = await asyncio.to_thread(resolve_lab_paths, labs_root, lab_id)
    state, (is_active, phase) = await asyncio.gather(
        asyncio.to_thread(_collect_live_state_sync, paths),
        probe_lab_active(paths),
    )
    return _build_live_payload_from_state(state, active=is_active, phase=phase)


__all__ = [
    "EvalNotFoundError",
    "InvalidLabIdError",
    "LabNotFoundError",
    "LabOfflineError",
    "SteerValidationError",
    "discover_lab_paths",
    "get_lab_egress",
    "get_lab_leases",
    "get_lab_ledger",
    "get_lab_live",
    "get_lab_receipt",
    "get_lab_steering",
    "get_lab_summary",
    "list_labs_overview",
    "probe_lab_active",
    "reap_lab",
    "resolve_lab_paths",
    "resolve_labs_layout",
    "send_control_command",
    "steer_lab",
    "stop_lab",
    "stream_lab_events",
    "validate_lab_id",
]
