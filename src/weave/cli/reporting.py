"""Rich terminal dashboards and self-contained Markdown/JSON campaign reporting."""

from __future__ import annotations

import contextlib
import errno
import json
import math
import os
import sqlite3
import stat
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import ValidationError
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from weave.lab.catalog import CatalogEntry
from weave.lab.db import EgressAuditRecord
from weave.lab.distill import load_teacher_manifest
from weave.lab.engine import BaselineSummary, CampaignSummary, _probe_control_sock_active
from weave.lab.ensemble import EnsembleSpec, load_ensemble_spec
from weave.lab.ledger import GENESIS_HASH, compute_entry_hash, verify_lab_integrity
from weave.lab.pareto import compute_pareto_frontier
from weave.lab.portfolio import build_portfolio_diversity, resolve_portfolio_winning_commit
from weave.lab.scorecard import build_portfolio_scorecard
from weave.lab.workspace import resolve_zone1_git_dir, run_git_hardened
from weave.paths import LabPaths, assert_contained_within
from weave.types import (
    BranchRecord,
    CampaignPolicy,
    CapacityWaitStatus,
    CheckpointMirrorRecord,
    DecisionRecord,
    EvalReceipt,
    ExplorationMode,
    FeedbackMode,
    LeaseRecord,
    LeaseState,
    LedgerEntry,
    RoundAllocation,
    SteeringNoteRecord,
    branch_color_hex,
    compute_lease_ttl_fields,
    compute_live_lease_accrual,
    has_limit_violation,
    index_decisions_by_eval,
)

_LIVE_LEASE_STATES = frozenset(
    {
        LeaseState.PROVISIONING,
        LeaseState.ACTIVE,
        LeaseState.IDLE,
        LeaseState.TERMINATING,
    }
)


def _fmt_num(value: Any, *, precision: int = 4, fallback: str = "-") -> str:
    if value is None:
        return fallback
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, (int, float)):
        fval = float(value)
        if not math.isfinite(fval):
            return fallback
        return f"{fval:.{precision}g}"
    return str(value)


def _fmt_score(value: Any, *, redacted: bool = False) -> str:
    if redacted and value is None:
        return "REDACTED"
    return _fmt_num(value, precision=6, fallback="-")


def _fmt_bytes(num_bytes: int) -> str:
    if num_bytes < 1024:
        return f"{num_bytes} B"
    if num_bytes < 1024 * 1024:
        return f"{num_bytes / 1024.0:.1f} KiB"
    return f"{num_bytes / (1024.0 * 1024.0):.2f} MiB"


def _git_head_commit(paths: LabPaths) -> str | None:
    try:
        git_dir = resolve_zone1_git_dir(paths)
    except Exception:
        return None
    if git_dir is None:
        return None
    proc = run_git_hardened(
        git_dir,
        paths.worktree_dir,
        "rev-parse",
        "HEAD",
        check=False,
    )
    if proc.returncode != 0:
        return None
    return proc.stdout.strip() or None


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


def _open_ro_sqlite(db_path: Path) -> sqlite3.Connection | None:
    """Open SQLite strictly read-only, falling back to `immutable=1` on read-only dirs."""
    if os.path.islink(db_path) or not db_path.is_file():
        return None
    resolved = db_path.resolve()
    ro_uri = f"{resolved.as_uri()}?mode=ro"
    for attempt in range(3):
        conn: sqlite3.Connection | None = None
        try:
            conn = sqlite3.connect(ro_uri, uri=True, timeout=2.0)
            conn.row_factory = sqlite3.Row
            with contextlib.suppress(sqlite3.OperationalError):
                conn.execute("PRAGMA query_only = ON;")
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
                imm_conn = sqlite3.connect(imm_uri, uri=True, timeout=2.0)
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


def _parse_iso_utc(raw: str | None) -> datetime | None:
    if not raw or not isinstance(raw, str):
        return None
    cleaned = raw.strip()
    if not cleaned:
        return None
    if cleaned.endswith("Z"):
        cleaned = cleaned[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(cleaned)
    except ValueError:
        return None
    return dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)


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
    """Verify host `policy.json`/`policy.sha256` and ledger SHA-256 chains strictly read-only."""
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


def _load_lab_records(
    paths: LabPaths, policy: CampaignPolicy
) -> tuple[
    dict[str, Any],
    list[EvalReceipt],
    list[DecisionRecord],
    list[CheckpointMirrorRecord],
    EvalReceipt | None,
    int,
    int,
    float,
    Any,
    dict[str, Any],
]:
    empty_egress: dict[str, Any] = {
        "total_requests": 0,
        "allowed_count": 0,
        "denied_count": 0,
        "top_domains": {},
        "recent_denied": [],
    }
    anchors: dict[str, Any] = {}
    conn = _open_ro_sqlite(paths.db_path)
    if conn is None:
        if paths.anchors_path.is_file() and not os.path.islink(paths.anchors_path):
            with contextlib.suppress(Exception):
                raw_anchors = json.loads(paths.anchors_path.read_text(encoding="utf-8"))
                if isinstance(raw_anchors, dict):
                    anchors = raw_anchors
        return anchors, [], [], [], None, 0, 0, 0.0, None, empty_egress

    evals: list[EvalReceipt] = []
    decisions: list[DecisionRecord] = []
    mirrors: list[CheckpointMirrorRecord] = []
    egress_records: list[EgressAuditRecord] = []
    eval_compute_cost = 0.0
    split_audit: Any = None
    best_eval_id: int | None = None

    try:
        tables = _ro_table_names(conn)

        if "campaign_meta" in tables:
            with contextlib.suppress(sqlite3.Error):
                row = conn.execute(
                    "SELECT value_json FROM campaign_meta WHERE key = 'anchors'"
                ).fetchone()
                if row is not None:
                    with contextlib.suppress(Exception):
                        raw = json.loads(str(row["value_json"]))
                        if isinstance(raw, dict):
                            anchors = raw
            with contextlib.suppress(sqlite3.Error):
                row = conn.execute(
                    "SELECT value_json FROM campaign_meta WHERE key = 'split_audit'"
                ).fetchone()
                if row is not None:
                    with contextlib.suppress(Exception):
                        split_audit = json.loads(str(row["value_json"]))

        if not anchors and paths.anchors_path.is_file() and not os.path.islink(paths.anchors_path):
            with contextlib.suppress(Exception):
                raw_anchors = json.loads(paths.anchors_path.read_text(encoding="utf-8"))
                if isinstance(raw_anchors, dict):
                    anchors = raw_anchors

        if "evals" in tables:
            with contextlib.suppress(sqlite3.Error):
                for r in conn.execute(
                    "SELECT receipt_json FROM evals ORDER BY eval_id ASC"
                ).fetchall():
                    with contextlib.suppress(Exception):
                        evals.append(EvalReceipt.model_validate_json(str(r["receipt_json"])))
            eval_cols = _ro_table_columns(conn, "evals")
            cost_sql = (
                "SELECT COALESCE(SUM(compute_cost), 0.0) AS c FROM evals WHERE lease_id IS NULL"
                if "lease_id" in eval_cols
                else "SELECT COALESCE(SUM(compute_cost), 0.0) AS c FROM evals"
            )
            with contextlib.suppress(sqlite3.Error):
                crow = conn.execute(cost_sql).fetchone()
                if crow is not None and crow["c"] is not None:
                    val = float(crow["c"])
                    if math.isfinite(val):
                        eval_compute_cost = val

        if "decisions" in tables:
            with contextlib.suppress(sqlite3.Error):
                for r in conn.execute(
                    "SELECT record_json FROM decisions ORDER BY decision_id ASC"
                ).fetchall():
                    with contextlib.suppress(Exception):
                        decisions.append(
                            DecisionRecord.model_validate_json(str(r["record_json"]))
                        )
            with contextlib.suppress(sqlite3.Error):
                brow = conn.execute(
                    """
                    SELECT best_eval_id FROM decisions
                    WHERE best_eval_id IS NOT NULL
                    ORDER BY decision_id DESC LIMIT 1
                    """
                ).fetchone()
                if brow is not None and brow["best_eval_id"] is not None:
                    best_eval_id = int(brow["best_eval_id"])

        if "checkpoint_mirrors" in tables:
            with contextlib.suppress(sqlite3.Error):
                m_cols = _ro_table_columns(conn, "checkpoint_mirrors")
                has_m_branch = "branch_id" in m_cols
                m_select = (
                    """
                    SELECT mirror_id, lab_id, job_id, lease_id, remote_path,
                           local_path, snapshot_path, manifest_sha256,
                           total_bytes, file_count, verified, synced_at, branch_id
                    FROM checkpoint_mirrors
                    ORDER BY synced_at ASC, mirror_id ASC
                    """
                    if has_m_branch
                    else """
                    SELECT mirror_id, lab_id, job_id, lease_id, remote_path,
                           local_path, snapshot_path, manifest_sha256,
                           total_bytes, file_count, verified, synced_at
                    FROM checkpoint_mirrors
                    ORDER BY synced_at ASC, mirror_id ASC
                    """
                )
                for r in conn.execute(m_select).fetchall():
                    with contextlib.suppress(Exception):
                        mirrors.append(
                            CheckpointMirrorRecord(
                                mirror_id=str(r["mirror_id"]),
                                lab_id=str(r["lab_id"]),
                                branch_id=(
                                    str(r["branch_id"])
                                    if has_m_branch and r["branch_id"] is not None
                                    else None
                                ),
                                job_id=str(r["job_id"]),
                                lease_id=(
                                    str(r["lease_id"]) if r["lease_id"] is not None else None
                                ),
                                remote_path=str(r["remote_path"]),
                                local_path=str(r["local_path"]),
                                snapshot_path=str(r["snapshot_path"]),
                                manifest_sha256=str(r["manifest_sha256"]),
                                total_bytes=int(r["total_bytes"]),
                                file_count=int(r["file_count"]),
                                verified=bool(r["verified"]),
                                synced_at=_parse_iso_utc(str(r["synced_at"]))
                                or datetime.now(UTC),
                            )
                        )

        if "egress_audit" in tables:
            with contextlib.suppress(sqlite3.Error):
                for r in conn.execute(
                    """
                    SELECT audit_id, timestamp, domain, port, method, allowed,
                           reason, profile, resolved_ip, bytes_sent, bytes_recv
                    FROM egress_audit
                    ORDER BY audit_id ASC
                    """
                ).fetchall():
                    with contextlib.suppress(Exception):
                        egress_records.append(
                            EgressAuditRecord(
                                audit_id=int(r["audit_id"]),
                                timestamp=_parse_iso_utc(str(r["timestamp"]))
                                or datetime.now(UTC),
                                domain=str(r["domain"]),
                                port=int(r["port"]) if r["port"] is not None else None,
                                method=str(r["method"]),
                                allowed=bool(r["allowed"]),
                                reason=str(r["reason"]),
                                profile=str(r["profile"]),
                                resolved_ip=(
                                    str(r["resolved_ip"])
                                    if r["resolved_ip"] is not None
                                    else None
                                ),
                                bytes_sent=int(r["bytes_sent"]),
                                bytes_recv=int(r["bytes_recv"]),
                            )
                        )
    finally:
        conn.close()

    evals_by_id = {ev.eval_id: ev for ev in evals}
    best_eval: EvalReceipt | None = (
        evals_by_id.get(best_eval_id) if best_eval_id is not None else None
    )
    if best_eval is None:
        best_eval = _select_best_receipt(
            evals,
            primary_metric=policy.primary_metric,
            higher_is_better=policy.higher_is_better,
        )
    val_evals_used = sum(1 for ev in evals if ev.phase == "research")
    baseline_evals_used = sum(1 for ev in evals if ev.phase == "baseline")

    domain_counts: Counter[str] = Counter()
    denied_records: list[dict[str, Any]] = []
    allowed_count = 0
    denied_count = 0
    for rec in egress_records:
        domain_counts[rec.domain] += 1
        if rec.allowed:
            allowed_count += 1
        else:
            denied_count += 1
            denied_records.append(rec.model_dump(mode="json"))

    egress_summary = {
        "total_requests": len(egress_records),
        "allowed_count": allowed_count,
        "denied_count": denied_count,
        "top_domains": dict(domain_counts.most_common(15)),
        "recent_denied": denied_records[-10:],
    }
    return (
        anchors,
        evals,
        decisions,
        mirrors,
        best_eval,
        val_evals_used,
        baseline_evals_used,
        eval_compute_cost,
        split_audit,
        egress_summary,
    )


def _load_lease_records(
    paths: LabPaths, lab_id: str
) -> tuple[list[LeaseRecord], list[LeaseRecord], float]:
    gconn = _open_ro_sqlite(paths.global_leases_db)
    if gconn is None:
        return [], [], 0.0
    try:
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
        lease_cost = sum(
            float(ls.estimated_cost) for ls in all_leases if math.isfinite(ls.estimated_cost)
        )
        return all_leases, live_leases, float(lease_cost)
    finally:
        gconn.close()


def _load_portfolio_records(
    paths: LabPaths,
) -> tuple[list[BranchRecord], list[RoundAllocation], int]:
    conn = _open_ro_sqlite(paths.db_path)
    if conn is None:
        return [], [], 0
    branches: list[BranchRecord] = []
    allocations: list[RoundAllocation] = []
    max_round_id = 0
    try:
        tables = _ro_table_names(conn)
        if "branches" in tables:
            with contextlib.suppress(sqlite3.Error):
                for r in conn.execute(
                    "SELECT record_json FROM branches "
                    "ORDER BY color_slot ASC, created_at ASC, branch_id ASC"
                ).fetchall():
                    with contextlib.suppress(Exception):
                        branches.append(BranchRecord.model_validate_json(str(r["record_json"])))
        if "portfolio_rounds" in tables:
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
                        allocations.append(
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
            max_round_id = max((a.round_id for a in allocations), default=0)
        return branches, allocations, max_round_id
    finally:
        conn.close()


def _ro_list_diversity_pairs(
    conn: sqlite3.Connection,
    tables: set[str],
    *,
    primary_metric: str | None = None,
) -> list[dict[str, Any]]:
    if "eval_diversity_pairs" not in tables:
        return []
    pairs: list[dict[str, Any]] = []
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
    with contextlib.suppress(sqlite3.Error):
        for r in conn.execute(sql, tuple(params)).fetchall():
            pairs.append(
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
            )
    return pairs


def _ro_count_steering_notes(paths: LabPaths) -> int:
    conn = _open_ro_sqlite(paths.db_path)
    if conn is None:
        return 0
    try:
        tables = _ro_table_names(conn)
        if "steering_notes" not in tables:
            return 0
        with contextlib.suppress(sqlite3.Error):
            row = conn.execute("SELECT COUNT(*) FROM steering_notes").fetchone()
            return int(row[0]) if row is not None else 0
        return 0
    finally:
        conn.close()


def _ro_list_steering_notes(paths: LabPaths) -> list[SteeringNoteRecord]:
    conn = _open_ro_sqlite(paths.db_path)
    if conn is None:
        return []
    try:
        tables = _ro_table_names(conn)
        if "steering_notes" not in tables:
            return []
        notes: list[SteeringNoteRecord] = []
        with contextlib.suppress(sqlite3.Error):
            for r in conn.execute(
                """
                SELECT note_id, lab_id, ledger_seq, author, target_branch,
                       message, injected_round, injected_at, created_at
                FROM steering_notes
                ORDER BY note_id ASC
                """
            ).fetchall():
                with contextlib.suppress(Exception):
                    notes.append(
                        SteeringNoteRecord(
                            note_id=int(r["note_id"]),
                            lab_id=str(r["lab_id"]),
                            ledger_seq=(
                                int(r["ledger_seq"]) if r["ledger_seq"] is not None else None
                            ),
                            author=str(r["author"]),
                            target_branch=(
                                str(r["target_branch"])
                                if r["target_branch"] is not None
                                else None
                            ),
                            message=str(r["message"]),
                            injected_round=(
                                int(r["injected_round"])
                                if r["injected_round"] is not None
                                else None
                            ),
                            injected_at=(
                                _parse_iso_utc(str(r["injected_at"]))
                                if r["injected_at"] is not None
                                else None
                            ),
                            created_at=_parse_iso_utc(str(r["created_at"]))
                            or datetime.now(UTC),
                        )
                    )
        return notes
    finally:
        conn.close()


def _ro_load_diversity_context(
    paths: LabPaths,
    policy: CampaignPolicy,
    evals: Sequence[EvalReceipt],
) -> tuple[list[dict[str, Any]], list[EvalReceipt], bool]:
    """Read `eval_diversity_pairs` and feedback-eligible evals strictly read-only."""
    research_evals = [ev for ev in evals if ev.phase == "research"]
    if policy.feedback_mode == FeedbackMode.THRESHOLDOUT:
        return [], [], bool(research_evals)

    conn = _open_ro_sqlite(paths.db_path)
    if conn is None:
        return [], research_evals, False

    try:
        tables = _ro_table_names(conn)
        pairs = _ro_list_diversity_pairs(conn, tables, primary_metric=policy.primary_metric)
        if policy.feedback_mode != FeedbackMode.LADDER:
            return pairs, research_evals, False

        sanitized_evals: list[EvalReceipt] = []
        has_redacted = False
        if "evals" in tables:
            eval_cols = _ro_table_columns(conn, "evals")
            if "sanitized_receipt_json" in eval_cols:
                with contextlib.suppress(sqlite3.Error):
                    rows = conn.execute(
                        """
                        SELECT eval_id, receipt_json, sanitized_receipt_json
                        FROM evals
                        WHERE phase = 'research'
                        ORDER BY eval_id ASC
                        """
                    ).fetchall()
                    for r in rows:
                        raw_san = r["sanitized_receipt_json"]
                        if raw_san is not None:
                            with contextlib.suppress(Exception):
                                rec = EvalReceipt.model_validate_json(str(raw_san))
                                if rec.redacted:
                                    has_redacted = True
                                sanitized_evals.append(rec)
                        else:
                            has_redacted = True
                return pairs, sanitized_evals, has_redacted

        for ev in research_evals:
            if ev.redacted:
                has_redacted = True
            else:
                sanitized_evals.append(ev)
        return pairs, sanitized_evals, has_redacted
    finally:
        conn.close()


def _format_lease_gpu(lease: LeaseRecord | Mapping[str, Any]) -> str:
    if isinstance(lease, Mapping):
        backend = str(lease.get("backend") or "local")
        gpu = lease.get("gpu_shape")
    else:
        backend = lease.backend
        gpu = lease.gpu_shape
    return f"{backend}/{gpu}" if gpu else backend


def _build_host_portfolio_payload(
    paths: LabPaths,
    policy: CampaignPolicy,
    *,
    branches: Sequence[BranchRecord],
    allocations: Sequence[RoundAllocation],
    evals: Sequence[EvalReceipt],
    live_leases: Sequence[LeaseRecord],
    all_leases: Sequence[LeaseRecord],
    val_evals_used: int,
    live_compute_cost: float,
    max_round_id: int,
    now_utc: datetime,
) -> dict[str, Any]:
    """Build host Zone 1 portfolio status payload mirroring `PortfolioOrchestrator`."""
    remaining_evals = max(0, int(policy.max_val_evals) - int(val_evals_used))
    remaining_budget = (
        max(0.0, float(policy.max_compute_budget) - float(live_compute_cost))
        if float(policy.max_compute_budget) > 0.0
        else 0.0
    )

    allocs_by_branch: dict[str, list[RoundAllocation]] = {}
    for alloc in allocations:
        allocs_by_branch.setdefault(alloc.branch_id, []).append(alloc)

    evals_by_branch: dict[str, list[EvalReceipt]] = {}
    for ev in evals:
        if ev.phase == "research" and ev.branch_id is not None:
            evals_by_branch.setdefault(ev.branch_id, []).append(ev)

    live_leases_by_branch: dict[str, list[LeaseRecord]] = {}
    for lease in live_leases:
        if lease.branch_id is not None:
            live_leases_by_branch.setdefault(lease.branch_id, []).append(lease)

    all_leases_by_branch: dict[str, list[LeaseRecord]] = {}
    for lease in all_leases:
        if lease.branch_id is not None:
            all_leases_by_branch.setdefault(lease.branch_id, []).append(lease)

    branch_items: list[dict[str, Any]] = []
    for branch in branches:
        b_evals = evals_by_branch.get(branch.branch_id, [])
        b_allocs = allocs_by_branch.get(branch.branch_id, [])
        latest_alloc = b_allocs[-1] if b_allocs else None

        best_score: float | None = None
        best_eval_id = branch.best_eval_id
        if best_eval_id is not None:
            for ev in b_evals:
                if ev.eval_id == best_eval_id:
                    best_score = ev.primary_score
                    break
        if best_score is None and b_evals:
            best_rec = _select_best_receipt(
                b_evals,
                primary_metric=policy.primary_metric,
                higher_is_better=policy.higher_is_better,
            )
            if best_rec is not None:
                best_eval_id = best_eval_id or best_rec.eval_id
                best_score = best_rec.primary_score

        b_live_leases = live_leases_by_branch.get(branch.branch_id, [])
        b_all_leases = all_leases_by_branch.get(branch.branch_id, [])
        active_gpu = (
            ", ".join(_format_lease_gpu(ls) for ls in b_live_leases) if b_live_leases else None
        )
        branch_eval_cost = sum(float(ev.compute_cost) for ev in b_evals if ev.lease_id is None)
        branch_lease_cost = sum(
            float(ls.estimated_cost) for ls in b_all_leases
        ) + compute_live_lease_accrual(b_live_leases, now_utc=now_utc)
        cumulative_cost = max(float(branch.cumulative_cost), branch_eval_cost + branch_lease_cost)

        memory_dir = paths.branch_worktree_dir(branch.branch_id) / "memory"
        branch_items.append(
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
                "base_commit": branch.base_commit,
                "head_commit": branch.head_commit,
                "best_eval_id": best_eval_id,
                "best_score": best_score,
                "evals_used": branch.evals_used,
                "cumulative_cost": cumulative_cost,
                "round_budget_cap": branch.round_budget_cap,
                "round_eval_cap": branch.round_eval_cap,
                "created_round": branch.created_round,
                "pruned_round": branch.pruned_round,
                "prune_rationale": branch.prune_rationale,
                "memory_dir": str(memory_dir),
                "active_gpu": active_gpu,
                "lease": b_live_leases[-1].model_dump(mode="json") if b_live_leases else None,
                "recent_receipts": [r.model_dump(mode="json") for r in b_evals[-5:]],
                "latest_allocation": (
                    latest_alloc.model_dump(mode="json") if latest_alloc is not None else None
                ),
            }
        )

    shared_findings_str: str | None = None
    verified_evidence_str: str | None = None
    if not os.path.islink(paths.shared_memory_dir):
        with contextlib.suppress(Exception):
            findings_path = paths.shared_findings_path()
            if not os.path.islink(findings_path) and findings_path.is_file():
                shared_findings_str = str(findings_path)
        with contextlib.suppress(Exception):
            ev_path = paths.shared_verified_evidence_path()
            if not os.path.islink(ev_path) and ev_path.is_file():
                verified_evidence_str = str(ev_path)

    pairs, eligible_evals, has_redacted_evals = _ro_load_diversity_context(paths, policy, evals)
    diversity = build_portfolio_diversity(
        archive_dir=paths.archive_dir,
        branches=branches,
        eligible_evals=eligible_evals,
        pairs=pairs,
        primary_metric=policy.primary_metric,
        higher_is_better=policy.higher_is_better,
        feedback_mode=policy.feedback_mode,
        has_redacted_evals=has_redacted_evals,
        strict_web_redaction=False,
    )
    pareto = compute_pareto_frontier(
        eligible_evals,
        primary_metric=policy.primary_metric,
        higher_is_better=policy.higher_is_better,
        feedback_mode=policy.feedback_mode,
        has_redacted_evals=has_redacted_evals,
        strict_web_redaction=False,
    )
    pareto_branch_set = set(pareto.get("pareto_branch_ids") or [])
    for item in branch_items:
        item["on_pareto_front"] = (
            None if pareto["redacted"] else (item["branch_id"] in pareto_branch_set)
        )
    return {
        "ok": True,
        "enabled": True,
        "current_round": max_round_id,
        "target_branches": int(policy.portfolio_branches),
        "max_parallel_branches": int(policy.max_parallel_branches),
        "portfolio_schedule": policy.portfolio_schedule.value,
        "remaining_budget": remaining_budget,
        "remaining_evals": remaining_evals,
        "budget_unit": policy.budget_unit,
        "shared_findings_path": shared_findings_str,
        "verified_evidence_path": verified_evidence_str,
        "branches": branch_items,
        "diversity": diversity,
        "error_correlation_matrix": diversity["error_correlation_matrix"],
        "best_pair_blend_gain": diversity["best_pair_blend_gain"],
        "pareto_frontier": pareto,
    }


def _read_active_capacity_wait(paths: LabPaths, now_utc: datetime) -> dict[str, Any] | None:
    wait_path = paths.run_dir / "capacity_wait.json"
    if not os.path.lexists(wait_path) or os.path.islink(wait_path):
        return None
    try:
        assert_contained_within(wait_path, paths.run_dir)
    except Exception:
        return None
    if not _probe_control_sock_active(paths.run_dir / "control.sock"):
        return None
    try:
        fd = os.open(wait_path, os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_NONBLOCK", 0))
    except OSError as exc:
        if exc.errno in {errno.ENOENT, errno.ELOOP, errno.ENXIO}:
            return None
        return None
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            return None
        with os.fdopen(fd, "r", encoding="utf-8", closefd=False) as fh:
            raw_text = fh.read(256 * 1024)
    except Exception:
        return None
    finally:
        with contextlib.suppress(OSError):
            os.close(fd)

    try:
        status = CapacityWaitStatus.model_validate_json(raw_text)
    except Exception:
        return None

    started = (
        status.started_at.replace(tzinfo=UTC)
        if status.started_at.tzinfo is None
        else status.started_at.astimezone(UTC)
    )
    live_elapsed = round(
        max(float(status.elapsed_wait_s), max(0.0, (now_utc - started).total_seconds())),
        3,
    )
    payload = status.model_dump(mode="json")
    payload["elapsed_wait_s"] = live_elapsed
    if status.active_waits:
        updated_waits: list[dict[str, Any]] = []
        for entry in status.active_waits:
            item = dict(entry)
            raw_started = item.get("started_at")
            if isinstance(raw_started, str):
                with contextlib.suppress(ValueError):
                    dt = datetime.fromisoformat(raw_started)
                    dt_utc = dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)
                    prev_el = float(item.get("elapsed_wait_s") or 0.0)
                    item["elapsed_wait_s"] = round(
                        max(prev_el, max(0.0, (now_utc - dt_utc).total_seconds())), 3
                    )
            updated_waits.append(item)
        payload["active_waits"] = updated_waits
    return payload


def _ro_load_ensembles(paths: LabPaths) -> list[dict[str, Any]]:
    """Read and SHA-256-verify saved Zone 1 `EnsembleSpec` JSON files (newest first)."""
    ens_dir = paths.ensembles_dir
    if os.path.islink(ens_dir) or not ens_dir.is_dir():
        return []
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
    results: list[dict[str, Any]] = []
    for spec in specs:
        dumped = spec.model_dump(mode="json")
        dumped["is_latest"] = bool(latest_id is not None and spec.ensemble_id == latest_id)
        results.append(dumped)
    return results


def _ro_load_breadth_meta(
    paths: LabPaths,
) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    """Read optional Stage 2 `teacher_manifest` and staged `catalog_priors` metadata."""
    teacher_manifest: dict[str, Any] | None = None
    catalog_priors: list[dict[str, Any]] = []
    conn = _open_ro_sqlite(paths.db_path)
    if conn is not None:
        try:
            tables = _ro_table_names(conn)
            if "campaign_meta" in tables:
                for key in ("teacher_manifest", "catalog_priors"):
                    row = conn.execute(
                        "SELECT value_json FROM campaign_meta WHERE key = ?",
                        (key,),
                    ).fetchone()
                    if row is None:
                        continue
                    with contextlib.suppress(Exception):
                        parsed = json.loads(str(row["value_json"]))
                        if key == "teacher_manifest" and isinstance(parsed, dict):
                            teacher_manifest = parsed
                        elif key == "catalog_priors" and isinstance(parsed, list):
                            catalog_priors = [
                                item for item in parsed if isinstance(item, dict)
                            ]
        except sqlite3.Error:
            pass
        finally:
            conn.close()

    if teacher_manifest is None:
        for cand in (
            paths.lab_home / "public" / "teacher_manifest.json",
            paths.lab_home / "public" / "train" / "teacher_manifest.json",
        ):
            if not os.path.islink(cand) and cand.is_file():
                with contextlib.suppress(Exception):
                    teacher_manifest = load_teacher_manifest(cand).model_dump(mode="json")
                    break
    return teacher_manifest, catalog_priors


def build_lab_status_payload(paths: LabPaths) -> dict[str, Any]:
    """Build complete Zone 1 status snapshot for `weave status`."""
    policy, integrity = _verify_lab_integrity_ro(paths)
    if policy is None:
        msg = integrity.get("policy_error") or f"Lab not found at {paths.lab_home}"
        raise FileNotFoundError(msg)

    (
        anchors,
        evals,
        decisions,
        mirrors,
        best_eval,
        val_evals_used,
        baseline_evals_used,
        eval_compute_cost,
        _split_audit,
        _egress_summary,
    ) = _load_lab_records(paths, policy)

    _all_leases, live_leases, lease_cost = _load_lease_records(paths, policy.lab_id)
    settled_compute_cost = eval_compute_cost + lease_cost
    live_compute_cost = settled_compute_cost + compute_live_lease_accrual(live_leases)

    observed_tiers = [ev.isolation_tier.value for ev in evals] + [
        dec.isolation_tier.value for dec in decisions
    ]
    effective_tier = observed_tiers[-1] if observed_tiers else policy.isolation_tier.value

    verified_mirrors = [m for m in mirrors if m.verified]
    last_mirror: CheckpointMirrorRecord | None = (
        verified_mirrors[-1] if verified_mirrors else (mirrors[-1] if mirrors else None)
    )

    now_utc = datetime.now(UTC)
    capacity_wait = _read_active_capacity_wait(paths, now_utc)
    active_lease_dicts: list[dict[str, Any]] = []
    ttl_warnings: list[str] = []
    for lease in live_leases:
        ttl_fields = compute_lease_ttl_fields(lease, now_utc=now_utc)
        entry = {**lease.model_dump(mode="json"), **ttl_fields}
        active_lease_dicts.append(entry)
        if ttl_fields["ttl_warning"]:
            ttl_warnings.append(str(ttl_fields["ttl_warning"]))

    ensembles = _ro_load_ensembles(paths)
    teacher_manifest, catalog_priors = _ro_load_breadth_meta(paths)

    payload: dict[str, Any] = {
        "source": "host_zone1",
        "lab_id": policy.lab_id,
        "lab_home": str(paths.lab_home),
        "worktree_dir": str(paths.worktree_dir),
        "task_name": policy.task_name,
        "primary_metric": policy.primary_metric,
        "higher_is_better": policy.higher_is_better,
        "feedback_mode": policy.feedback_mode.value,
        "eval_isolation_mode": policy.eval_isolation_mode.value,
        "egress_profile": policy.egress_profile.value,
        "isolation_tier": effective_tier,
        "allowed_backends": list(policy.allowed_backends),
        "allowed_gpus": list(policy.allowed_gpus),
        "allow_high_burn": policy.allow_high_burn,
        "val_evals_used": val_evals_used,
        "max_val_evals": policy.max_val_evals,
        "baseline_evals_used": baseline_evals_used,
        "baseline_max_evals": policy.baseline_max_evals,
        "compute_cost": settled_compute_cost,
        "settled_compute_cost": settled_compute_cost,
        "live_compute_cost": live_compute_cost,
        "max_compute_budget": policy.max_compute_budget,
        "reserve_budget": policy.reserve_budget,
        "budget_unit": policy.budget_unit,
        "best_eval_id": best_eval.eval_id if best_eval is not None else None,
        "best_score": best_eval.primary_score if best_eval is not None else None,
        "best_sbs": best_eval.sbs_score if best_eval is not None else None,
        "best_eval": best_eval.model_dump(mode="json") if best_eval is not None else None,
        "anchors": anchors,
        "ensembles": ensembles,
        "teacher_manifest": teacher_manifest,
        "catalog_priors": catalog_priors,
        "active_leases": active_lease_dicts,
        "capacity_wait": capacity_wait,
        "ttl_warnings": ttl_warnings,
        "last_checkpoint_mirror": (
            last_mirror.model_dump(mode="json") if last_mirror is not None else None
        ),
        "head_commit": _git_head_commit(paths),
        "total_evals": len(evals),
        "total_decisions": len(decisions),
        "steering_note_count": _ro_count_steering_notes(paths),
        "policy": policy.model_dump(mode="json"),
        "integrity": integrity,
    }
    if policy.exploration_mode == ExplorationMode.PORTFOLIO:
        branches, allocations, max_round_id = _load_portfolio_records(paths)
        payload["head_commit"] = resolve_portfolio_winning_commit(
            best_eval,
            branches=branches,
            decisions=decisions,
            fallback_commit=payload["head_commit"],
        )
        payload["portfolio"] = _build_host_portfolio_payload(
            paths,
            policy,
            branches=branches,
            allocations=allocations,
            evals=evals,
            live_leases=live_leases,
            all_leases=_all_leases,
            val_evals_used=val_evals_used,
            live_compute_cost=live_compute_cost,
            max_round_id=max_round_id,
            now_utc=now_utc,
        )
    return payload


def build_campaign_report_data(paths: LabPaths) -> dict[str, Any]:
    """Assemble full Zone 1 campaign report payload for Markdown and JSON export."""
    status = build_lab_status_payload(paths)
    policy = CampaignPolicy.model_validate(status["policy"])
    (
        _anchors,
        evals,
        decisions,
        mirrors,
        _best_eval,
        _val_evals_used,
        _baseline_evals_used,
        _eval_compute_cost,
        split_audit,
        egress_summary,
    ) = _load_lab_records(paths, policy)
    all_leases, _live_leases, _lease_cost = _load_lease_records(paths, policy.lab_id)

    report: dict[str, Any] = {
        **status,
        "generated_at": datetime.now(UTC).isoformat(),
        "evals": [ev.model_dump(mode="json") for ev in evals],
        "decisions": [dec.model_dump(mode="json") for dec in decisions],
        "leases": [lease.model_dump(mode="json") for lease in all_leases],
        "checkpoint_mirrors": [m.model_dump(mode="json") for m in mirrors],
        "split_audit": split_audit,
        "egress_summary": egress_summary,
    }
    if policy.exploration_mode == ExplorationMode.PORTFOLIO:
        branches, allocations, _max_round_id = _load_portfolio_records(paths)
        steering_notes = _ro_list_steering_notes(paths)
        report["portfolio_scorecard"] = build_portfolio_scorecard(
            policy=policy,
            branches=branches,
            allocations=allocations,
            evals=evals,
            decisions=decisions,
            steering_notes=steering_notes,
            anchors=_anchors,
            strict_redaction=False,
        )
    return report


def _anchor_score_text(anchors: Mapping[str, Any], key: str) -> str:
    entry = anchors.get(key)
    if entry is None:
        return "-"
    if isinstance(entry, Mapping):
        score = entry.get("primary_score")
        eval_id = entry.get("eval_id")
        txt = _fmt_num(score, precision=6)
        return f"{txt} (eval #{eval_id})" if eval_id is not None else txt
    return _fmt_num(entry, precision=6)


def render_campaign_report_markdown(report: Mapping[str, Any]) -> str:
    """Render a self-contained Markdown report from `build_campaign_report_data`."""
    policy = report.get("policy", {})
    integrity = report.get("integrity", {})
    anchors = report.get("anchors", {})
    best_eval = report.get("best_eval")
    evals: list[Mapping[str, Any]] = list(report.get("evals", []))
    decisions: list[Mapping[str, Any]] = list(report.get("decisions", []))
    leases: list[Mapping[str, Any]] = list(report.get("leases", []))
    mirrors: list[Mapping[str, Any]] = list(report.get("checkpoint_mirrors", []))
    egress = report.get("egress_summary", {})

    dec_by_eval: dict[int, Mapping[str, Any]] = index_decisions_by_eval(decisions)

    direction = "higher is better" if report.get("higher_is_better") else "lower is better"
    lines: list[str] = [
        f"# Weave Campaign Report: `{report.get('lab_id')}`",
        "",
        f"Generated: `{report.get('generated_at', '')}`",
        "",
        "## Overview & Policy",
        "",
        "| Field | Value |",
        "| :--- | :--- |",
        f"| Lab ID | `{report.get('lab_id')}` |",
        f"| Task | `{report.get('task_name')}` |",
        f"| Primary Metric | `{report.get('primary_metric')}` ({direction}) |",
        f"| Isolation Tier | `{report.get('isolation_tier')}` |",
        f"| Feedback Mode | `{report.get('feedback_mode')}` |",
        f"| Eval Isolation Mode | `{report.get('eval_isolation_mode')}` |",
        f"| Egress Profile | `{report.get('egress_profile')}` |",
        f"| Allowed Backends | `{', '.join(policy.get('allowed_backends', []))}` |",
        f"| Allowed GPUs | `{', '.join(policy.get('allowed_gpus', [])) or 'none'}` |",
        f"| Allow High Burn | `{'true' if policy.get('allow_high_burn') else 'false'}` |",
        f"| Head Commit | `{report.get('head_commit') or '-'}` |",
        "",
        "## Integrity Verification",
        "",
        "| Check | Status | Details |",
        "| :--- | :--- | :--- |",
        (
            f"| Policy Anchor (`policy.sha256`) | "
            f"{'PASS' if integrity.get('policy_ok') else 'FAIL'} | "
            f"`{integrity.get('policy_sha256') or integrity.get('policy_error')}` |"
        ),
        (
            f"| Primary Ledger (`ledger.jsonl`) | "
            f"{'PASS' if integrity.get('ledger_ok') else 'FAIL'} | "
            f"entries={integrity.get('ledger_entries', 0)}"
            + (
                f", error={integrity['ledger_error']}"
                if integrity.get("ledger_error")
                else ""
            )
            + " |"
        ),
    ]
    if integrity.get("sanitized_ledger_ok") is not None:
        lines.append(
            f"| Sanitized Ledger | "
            f"{'PASS' if integrity.get('sanitized_ledger_ok') else 'FAIL'} | "
            f"entries={integrity.get('sanitized_ledger_entries', 0)}"
            + (
                f", error={integrity['sanitized_ledger_error']}"
                if integrity.get("sanitized_ledger_error")
                else ""
            )
            + " |"
        )

    unit = str(report.get("budget_unit") or "ccu")
    lines.extend(
        [
            "",
            "## Anchors, Best Result & Budgets",
            "",
            "| Item | Value |",
            "| :--- | :--- |",
            f"| Trivial (`trivial`) | `{_anchor_score_text(anchors, 'trivial')}` |",
            (
                f"| Auto-Baseline (`auto_baseline`) | "
                f"`{_anchor_score_text(anchors, 'auto_baseline')}` |"
            ),
            f"| Reference (`reference`) | `{_anchor_score_text(anchors, 'reference')}` |",
            (
                f"| Best Eval | "
                f"`#{report.get('best_eval_id')}` "
                f"score=`{_fmt_num(report.get('best_score'), precision=6)}` "
                f"sbs=`{_fmt_num(report.get('best_sbs'), precision=4)}` |"
                if report.get("best_eval_id") is not None
                else "| Best Eval | none |"
            ),
            (
                f"| Validation Evals (Research) | "
                f"`{report.get('val_evals_used', 0)} / {report.get('max_val_evals', 0)}` |"
            ),
            (
                f"| Baseline Evals | "
                f"`{report.get('baseline_evals_used', 0)} / "
                f"{report.get('baseline_max_evals', 0)}` |"
            ),
            (
                f"| Compute Spend | "
                f"`{_fmt_num(report.get('compute_cost'), precision=4)} / "
                f"{_fmt_num(report.get('max_compute_budget'), precision=4)} {unit}` "
                f"(account floor `{_fmt_num(report.get('reserve_budget'), precision=4)} {unit}`) |"
            ),
        ]
    )

    if isinstance(best_eval, Mapping) and best_eval.get("bootstrap_ci"):
        ci = best_eval["bootstrap_ci"]
        lines.extend(
            [
                "",
                "### Best Evaluation Clustered Paired Bootstrap",
                "",
                (
                    f"- Delta vs baseline: `{_fmt_num(ci.get('delta'), precision=5)}` "
                    f"(95% CI `[{_fmt_num(ci.get('ci_low'), precision=5)}, "
                    f"{_fmt_num(ci.get('ci_high'), precision=5)}]`, "
                    f"p=`{_fmt_num(ci.get('p_two_sided'), precision=4)}`, "
                    f"clusters={ci.get('n_clusters', 0)})"
                ),
            ]
        )

    portfolio = report.get("portfolio")
    if isinstance(portfolio, Mapping) and portfolio.get("enabled"):
        p_branches = [b for b in (portfolio.get("branches") or []) if isinstance(b, Mapping)]
        target_n = portfolio.get("target_branches", len(p_branches))
        lines.extend(
            [
                "",
                "## Portfolio Branches",
                "",
                (
                    f"- Round: `{portfolio.get('current_round', 0)}` | "
                    f"Branches: `{len(p_branches)} / {target_n}` | "
                    f"Max Parallel: `{portfolio.get('max_parallel_branches', 1)}` | "
                    f"Schedule: `{portfolio.get('portfolio_schedule') or 'sync'}`"
                ),
                "",
            ]
        )
        if p_branches:
            lines.extend(
                [
                    "| Branch ID | Name | Family | State | Round | Best Eval "
                    "| Evals Used | Compute Cost | Active GPU |",
                    "| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | :--- |",
                ]
            )
            for br in p_branches:
                bid = str(br.get("branch_id") or "-").replace("|", "\\|")
                bname = str(br.get("display_name") or bid).replace("|", "\\|")
                bfam = str(br.get("architecture_family") or "-").replace("|", "\\|")
                sec_parents = [
                    str(s).replace("|", "\\|")
                    for s in (br.get("secondary_parent_ids") or [])
                    if s
                ]
                if sec_parents:
                    bfam = f"{bfam} (+{','.join(sec_parents)})"
                bstate = str(br.get("state") or "-")
                bround = _resolve_branch_round(br)
                best_id = br.get("best_eval_id")
                best_sc = br.get("best_score")
                if best_id is not None and best_sc is not None:
                    best_cell = f"#{best_id} ({_fmt_num(best_sc, precision=5)})"
                elif best_id is not None:
                    best_cell = f"#{best_id}"
                else:
                    best_cell = "-"
                evals_cell = str(br.get("evals_used", 0))
                cost_cell = f"{_fmt_num(br.get('cumulative_cost', 0.0), precision=4)} {unit}"
                gpu_cell = str(br.get("active_gpu") or "-")
                lines.append(
                    f"| `{bid}` | {bname} | `{bfam}` | `{bstate}` | {bround} | "
                    f"{best_cell} | {evals_cell} | {cost_cell} | `{gpu_cell}` |"
                )
        else:
            lines.append("_No portfolio branches created yet._")

        pareto = portfolio.get("pareto_frontier")
        if isinstance(pareto, Mapping):
            if pareto.get("redacted"):
                lines.append("")
                lines.append(
                    "- Pareto Frontier: `REDACTED` "
                    f"({pareto.get('reason') or report.get('feedback_mode')})"
                )
            else:
                infer_pts = [
                    pt for pt in (pareto.get("score_vs_infer_s") or []) if isinstance(pt, Mapping)
                ]
                ckpt_pts = [
                    pt for pt in (pareto.get("score_vs_ckpt_mb") or []) if isinstance(pt, Mapping)
                ]
                if infer_pts or ckpt_pts:
                    infer_txt = ", ".join(
                        f"#{pt.get('eval_id')} ({pt.get('branch_id') or '-'}, "
                        f"score={_fmt_num(pt.get('primary_score'), precision=5)}, "
                        f"infer={_fmt_num(pt.get('infer_s'), precision=3)}s)"
                        for pt in infer_pts
                    )
                    ckpt_txt = ", ".join(
                        f"#{pt.get('eval_id')} ({pt.get('branch_id') or '-'}, "
                        f"score={_fmt_num(pt.get('primary_score'), precision=5)}, "
                        f"ckpt={_fmt_num(pt.get('ckpt_mb'), precision=3)}MiB)"
                        for pt in ckpt_pts
                    )
                    lines.append("")
                    if infer_txt:
                        lines.append(f"- Pareto Frontier (score vs infer_s): {infer_txt}")
                    if ckpt_txt:
                        lines.append(f"- Pareto Frontier (score vs ckpt_mb): {ckpt_txt}")

    scorecard = report.get("portfolio_scorecard")
    if isinstance(scorecard, Mapping):
        sc_sum = scorecard.get("summary") or {}
        sc_coord = scorecard.get("coordinator") or {}
        sc_branches = [b for b in (scorecard.get("branches") or []) if isinstance(b, Mapping)]
        sc_unit = str(scorecard.get("budget_unit") or unit)
        lines.extend(["", "## Portfolio Efficiency Scorecard", ""])
        if scorecard.get("score_metrics_redacted"):
            lines.append("- Score-derived metrics: `REDACTED`")
        else:
            lines.append(
                f"- Anchor (`{scorecard.get('anchor_source') or '-'}`): "
                f"`{_fmt_num(scorecard.get('anchor_score'), precision=5)}` | "
                f"Best: `{_fmt_num(sc_sum.get('best_score'), precision=5)}` | "
                f"Gain: `{_fmt_num(sc_sum.get('gain_over_anchor'), precision=5)}` | "
                f"Gain/{sc_unit}: `{_fmt_num(sc_sum.get('gain_per_cost'), precision=4)}` | "
                f"Gain/eval: `{_fmt_num(sc_sum.get('gain_per_eval'), precision=4)}`"
            )
        keep_rate_val = sc_sum.get("keep_rate")
        keep_rate_txt = (
            f"{float(keep_rate_val) * 100.0:.1f}%"
            if isinstance(keep_rate_val, (int, float)) and math.isfinite(float(keep_rate_val))
            else "-"
        )
        pruned_share = sc_coord.get("pruned_cost_share")
        pruned_share_txt = (
            f"{float(pruned_share) * 100.0:.1f}%"
            if isinstance(pruned_share, (int, float)) and math.isfinite(float(pruned_share))
            else "-"
        )
        lines.append(
            f"- Decisions: keep=`{sc_sum.get('keep_count', 0)}`, "
            f"pivot=`{sc_sum.get('pivot_count', 0)}`, "
            f"discard=`{sc_sum.get('discard_count', 0)}` (keep rate `{keep_rate_txt}`) | "
            f"Limit violations: `{sc_sum.get('limit_violation_evals', 0)}`"
        )
        forks_beating = sc_coord.get("forks_beating_parent")
        forks_beating_txt = str(forks_beating) if forks_beating is not None else "-"
        notes_total = int(sc_coord.get("steering_notes_total") or 0)
        notes_injected = int(sc_coord.get("steering_notes_injected") or 0)
        mirror_note = " (mirrored to `/lab/records/steering_notes.md`)" if notes_total > 0 else ""
        lines.append(
            f"- Coordinator: pruned=`{sc_coord.get('pruned_branches', 0)}` "
            f"(cost share `{pruned_share_txt}`), "
            f"forked=`{sc_coord.get('forked_branches', 0)}` "
            f"(crossover=`{sc_coord.get('crossover_branches', 0)}`, "
            f"beating parent: `{forks_beating_txt}`), "
            f"steering notes (coordinator-injected)=`{notes_injected}/{notes_total}` "
            f"(mean lag `{_fmt_num(sc_coord.get('mean_steering_lag_s'), precision=3)}s`)"
            f"{mirror_note}"
        )
        if sc_branches:
            lines.extend(
                [
                    "",
                    "| Branch | State | Best | Gain | Gain/Cost | Gain/Eval "
                    "| K/P/D | Limit Viols | Fork Delta |",
                    "| :--- | :--- | ---: | ---: | ---: | ---: | :--- | ---: | ---: |",
                ]
            )
            for b_row in sc_branches:
                bid = str(b_row.get("branch_id") or "-").replace("|", "\\|")
                kpd = (
                    f"{b_row.get('keep_count', 0)}/"
                    f"{b_row.get('pivot_count', 0)}/"
                    f"{b_row.get('discard_count', 0)}"
                )
                lines.append(
                    f"| `{bid}` | `{b_row.get('state') or '-'}` | "
                    f"{_fmt_num(b_row.get('best_score'), precision=5)} | "
                    f"{_fmt_num(b_row.get('gain_over_anchor'), precision=4)} | "
                    f"{_fmt_num(b_row.get('gain_per_cost'), precision=4)} | "
                    f"{_fmt_num(b_row.get('gain_per_eval'), precision=4)} | "
                    f"{kpd} | {b_row.get('limit_violation_count', 0)} | "
                    f"{_fmt_num(b_row.get('fork_delta_vs_parent'), precision=4)} |"
                )

    report_ensembles = [
        e for e in (report.get("ensembles") or []) if isinstance(e, Mapping)
    ]
    if report_ensembles:
        lines.extend(
            [
                "",
                "## Diversity Ensembles",
                "",
                "| Ensemble ID | Method | Members | OOF-CV Score | Gain vs Best Single "
                "| Mean Error Corr | Infer (s) | Ckpt (MiB) |",
                "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for ens in report_ensembles:
            eid_txt = str(ens.get("ensemble_id") or "-").replace("|", "\\|")
            if ens.get("is_latest"):
                eid_txt = f"{eid_txt} (latest)"
            members_raw = [
                m for m in (ens.get("members") or []) if isinstance(m, Mapping)
            ]
            members_txt = ", ".join(
                f"#{m.get('eval_id')} ({_fmt_num(m.get('weight'), precision=2)})"
                for m in members_raw
            ) or "-"
            gain_val = ens.get("val_gain_over_best_single")
            gain_txt = (
                f"{float(gain_val):+.5g}"
                if isinstance(gain_val, (int, float))
                and not isinstance(gain_val, bool)
                and math.isfinite(float(gain_val))
                else "-"
            )
            lines.append(
                f"| `{eid_txt}` | `{ens.get('method') or '-'}` | {members_txt} | "
                f"{_fmt_num(ens.get('val_cv_score'), precision=6)} | {gain_txt} | "
                f"{_fmt_num(ens.get('mean_pairwise_error_corr'), precision=4)} | "
                f"{_fmt_num(ens.get('total_infer_s'), precision=4)} | "
                f"{_fmt_num(ens.get('total_ckpt_mb'), precision=4)} |"
            )

    t_manifest = report.get("teacher_manifest")
    c_priors = [p for p in (report.get("catalog_priors") or []) if isinstance(p, Mapping)]
    if isinstance(t_manifest, Mapping) or c_priors:
        lines.extend(["", "## Distillation & Prior Architecture Provenance", ""])
        if isinstance(t_manifest, Mapping):
            t_eids = ", ".join(f"#{x}" for x in (t_manifest.get("teacher_eval_ids") or []))
            t_rows = t_manifest.get("n_rows", 0)
            lines.append(
                f"- **Stage 2 Teachers:** `{t_manifest.get('n_teachers', 0)}` teacher(s) "
                f"from `{t_manifest.get('source_lab_id', '-')}` "
                f"(ensemble `{t_manifest.get('source_ensemble_id', '-')}`, "
                f"evals {t_eids or '-'}) -> `{t_manifest.get('targets_file', '-')}` "
                f"({t_rows} train rows)"
            )
        if c_priors:
            prior_labels = ", ".join(
                f"`{p.get('entry_id')}` "
                f"({p.get('architecture_family') or p.get('task_name') or '-'})"
                for p in c_priors
                if p.get("entry_id")
            )
            lines.append(f"- **Staged Catalog Priors (`/lab/priors/`):** {prior_labels}")

    lines.extend(["", "## Evaluation & Decision Trajectory", ""])
    if evals:
        lines.extend(
            [
                "| Eval | Phase | Score | SBS | OOF | Action | Promoted "
                "| Backend | Infer (s) | Ckpt (MiB) | Cost |",
                "| ---: | :--- | ---: | ---: | ---: | :--- | :--- | :--- | ---: | ---: | ---: |",
            ]
        )
        for ev in evals:
            eid = ev.get("eval_id")
            linked_dec = dec_by_eval.get(eid) if isinstance(eid, int) else None
            backend_str = str(ev.get("backend", "local"))
            if ev.get("gpu_shape"):
                backend_str = f"{backend_str}/{ev['gpu_shape']}"
            lines.append(
                f"| {eid} | {ev.get('phase')} | "
                f"{_fmt_score(ev.get('primary_score'), redacted=bool(ev.get('redacted')))} | "
                f"{_fmt_num(ev.get('sbs_score'), precision=4)} | "
                f"{_fmt_num(ev.get('oof_score'), precision=6)} | "
                f"{linked_dec.get('action') if linked_dec else '-'} | "
                f"{str(linked_dec.get('promoted')).lower() if linked_dec else '-'} | "
                f"{backend_str} | "
                f"{_fmt_num(ev.get('infer_s'), precision=4)} | "
                f"{_fmt_num(ev.get('ckpt_mb'), precision=4)} | "
                f"{_fmt_num(ev.get('compute_cost'), precision=4)} |"
            )
    else:
        lines.append("_No evaluations recorded._")

    if decisions:
        lines.extend(
            [
                "",
                "## Decisions",
                "",
                "| ID | Action | Eval | Promoted | Best Eval | Commit | Rationale |",
                "| ---: | :--- | ---: | :--- | ---: | :--- | :--- |",
            ]
        )
        for dec in decisions:
            rationale = str(dec.get("rationale") or "").replace("|", "\\|").replace("\n", " ")
            commit = str(dec.get("git_commit") or "-")[:10]
            lines.append(
                f"| {dec.get('decision_id')} | {dec.get('action')} | "
                f"{dec.get('eval_id') or '-'} | {str(dec.get('promoted')).lower()} | "
                f"{dec.get('best_eval_id') or '-'} | `{commit}` | {rationale} |"
            )

    lines.extend(["", "## Compute Leases & Checkpoint Mirrors", ""])
    lines.append(
        f"- Total leases: `{len(leases)}` (active: `{len(report.get('active_leases', []))}`)"
    )
    n_verified_mirrors = len([m for m in mirrors if m.get("verified")])
    lines.append(f"- Verified checkpoint mirrors: `{n_verified_mirrors}`")
    if mirrors:
        latest = mirrors[-1]
        lines.append(
            f"- Latest mirror: `{latest.get('mirror_id')}` job=`{latest.get('job_id')}` "
            f"files={latest.get('file_count')} bytes={latest.get('total_bytes')} "
            f"sha256=`{str(latest.get('manifest_sha256', ''))[:16]}...`"
        )

    lines.extend(
        [
            "",
            "## Egress Audit",
            "",
            (
                f"- Requests: `{egress.get('total_requests', 0)}` "
                f"(allowed: `{egress.get('allowed_count', 0)}`, "
                f"denied: `{egress.get('denied_count', 0)}`)"
            ),
        ]
    )
    top_domains = egress.get("top_domains") or {}
    if top_domains:
        domain_str = ", ".join(f"`{dom}` ({cnt})" for dom, cnt in top_domains.items())
        lines.append(f"- Top domains: {domain_str}")

    return "\n".join(lines) + "\n"


def render_campaign_report_json(report: Mapping[str, Any]) -> str:
    """Serialize campaign report payload deterministically without NaN/Infinity."""
    return json.dumps(dict(report), indent=2, sort_keys=True, allow_nan=False) + "\n"


# ---------------------------------------------------------------------------
# Rich Terminal Renderers
# ---------------------------------------------------------------------------


def render_init_summary(
    console: Console,
    *,
    paths: LabPaths,
    policy: CampaignPolicy,
    anchors: Mapping[str, Any],
    head_commit: str,
    attached_from: Path | None,
    teacher_manifest: Mapping[str, Any] | None = None,
    catalog_priors: Sequence[Mapping[str, Any]] | None = None,
) -> None:
    """Print Rich summary table after `weave init`."""
    table = Table(title=f"Weave Lab Initialized: {policy.lab_id}", show_header=False)
    table.add_column("Field", style="bold cyan")
    table.add_column("Value")
    table.add_row("Lab Home (Zone 1)", str(paths.lab_home))
    table.add_row("Worktree (Zone 2)", str(paths.worktree_dir))
    table.add_row(
        "Workspace Mode",
        f"attached worktree from {attached_from}" if attached_from else "greenfield repository",
    )
    table.add_row("Head Commit", head_commit[:12])
    table.add_row("Task", policy.task_name)
    direction = "higher is better" if policy.higher_is_better else "lower is better"
    table.add_row("Primary Metric", f"{policy.primary_metric} ({direction})")
    table.add_row("Policy SHA-256", policy.canonical_sha256()[:16] + "...")
    table.add_row("Trivial Anchor", _anchor_score_text(anchors, "trivial"))
    if "reference" in anchors:
        table.add_row("Reference Anchor", _anchor_score_text(anchors, "reference"))
    table.add_row(
        "Budgets",
        f"val_evals={policy.max_val_evals}, "
        f"compute={policy.max_compute_budget:.2f} {policy.budget_unit} "
        f"(account floor {policy.reserve_budget:.2f})",
    )
    table.add_row(
        "Isolation & Egress",
        f"eval={policy.eval_isolation_mode.value}, feedback={policy.feedback_mode.value}, "
        f"egress={policy.egress_profile.value}",
    )
    table.add_row("Allowed Backends", ", ".join(policy.allowed_backends))
    if policy.allowed_gpus:
        table.add_row("Allowed GPUs", ", ".join(policy.allowed_gpus))
    table.add_row("Allow High Burn", "yes" if policy.allow_high_burn else "no")
    if policy.exploration_mode == ExplorationMode.PORTFOLIO:
        table.add_row(
            "Exploration Mode",
            f"portfolio ({policy.portfolio_branches} branches, "
            f"max_parallel={policy.max_parallel_branches}, "
            f"schedule={policy.portfolio_schedule.value}, "
            f"shared_eda={'yes' if policy.shared_eda_enabled else 'no'})",
        )
        if policy.portfolio_branch_specs:
            table.add_row("Branch Specs", "; ".join(policy.portfolio_branch_specs))
    if teacher_manifest is not None:
        table.add_row(
            "Stage 2 Teachers",
            f"{teacher_manifest.get('n_teachers', 0)} teacher(s) from "
            f"{teacher_manifest.get('source_lab_id', '?')} "
            f"({teacher_manifest.get('source_ensemble_id', '?')}) -> "
            f"{teacher_manifest.get('targets_file', '-')}",
        )
    if catalog_priors:
        prior_ids = [str(p.get("entry_id") or "") for p in catalog_priors if p.get("entry_id")]
        table.add_row(
            "Catalog Priors",
            f"{len(prior_ids)} staged at /lab/priors/ ({', '.join(prior_ids)})",
        )
    console.print(table)


def _style_branch_state(state: str) -> str:
    norm = state.strip().lower()
    if norm == "active":
        return "[green]active[/green]"
    if norm == "completed":
        return "[bold green]completed[/bold green]"
    if norm == "round_complete":
        return "[cyan]round_complete[/cyan]"
    if norm == "pending":
        return "[yellow]pending[/yellow]"
    if norm == "pruned":
        return "[dim red]pruned[/dim red]"
    if norm == "failed":
        return "[bold red]failed[/bold red]"
    return state or "-"


def _resolve_branch_round(branch: Mapping[str, Any]) -> str:
    latest_alloc = branch.get("latest_allocation")
    if isinstance(latest_alloc, Mapping) and latest_alloc.get("round_id") is not None:
        return str(latest_alloc["round_id"])
    if branch.get("round_id") is not None:
        return str(branch["round_id"])
    if str(branch.get("state") or "").strip().lower() == "pruned" and (
        branch.get("pruned_round") is not None
    ):
        return str(branch["pruned_round"])
    if branch.get("created_round") is not None:
        return str(branch["created_round"])
    return "-"


def _resolve_branch_active_gpu(
    branch: Mapping[str, Any],
    leases_by_branch: Mapping[str, list[Mapping[str, Any]]],
) -> str:
    direct = branch.get("active_gpu")
    if isinstance(direct, str) and direct.strip():
        return direct.strip()
    lease_obj = branch.get("lease")
    if isinstance(lease_obj, Mapping):
        return _format_lease_gpu(lease_obj)
    bid = str(branch.get("branch_id") or "")
    matched = leases_by_branch.get(bid)
    if matched:
        labels: list[str] = []
        for ls in matched:
            label = _format_lease_gpu(ls)
            if label not in labels:
                labels.append(label)
        if labels:
            return ", ".join(labels)
    return "-"


def render_portfolio_table(
    console: Console,
    portfolio_data: Mapping[str, Any],
    *,
    active_leases: Sequence[Mapping[str, Any]] | None = None,
) -> None:
    """Render a crisp Rich table summarizing multi-branch portfolio state."""
    branches_raw = portfolio_data.get("branches") or []
    branches = [b for b in branches_raw if isinstance(b, Mapping)]
    budget_unit = str(portfolio_data.get("budget_unit") or "ccu")

    meta_parts: list[str] = []
    if portfolio_data.get("current_round") is not None:
        meta_parts.append(f"round {portfolio_data['current_round']}")
    target_branches = portfolio_data.get("target_branches")
    if target_branches is not None:
        meta_parts.append(f"{len(branches)}/{target_branches} branches")
    max_parallel = portfolio_data.get("max_parallel_branches")
    if max_parallel is not None:
        meta_parts.append(f"max parallel {max_parallel}")
    schedule = portfolio_data.get("portfolio_schedule")
    if isinstance(schedule, str) and schedule.strip() and schedule.strip().lower() != "sync":
        meta_parts.append(f"schedule {schedule.strip().lower()}")
    title = f"Portfolio Branches ({', '.join(meta_parts)})" if meta_parts else "Portfolio Branches"

    table = Table(title=title)
    table.add_column("Branch ID", style="bold cyan")
    table.add_column("Name")
    table.add_column("Family")
    table.add_column("State")
    table.add_column("Round", justify="right")
    table.add_column("Best Eval", justify="right")
    table.add_column("Evals Used", justify="right")
    table.add_column("Compute Cost", justify="right")
    table.add_column("Active GPU")

    leases_by_branch: dict[str, list[Mapping[str, Any]]] = {}
    for lease_source in (active_leases, portfolio_data.get("active_leases")):
        if not isinstance(lease_source, Sequence) or isinstance(lease_source, (str, bytes)):
            continue
        for item in lease_source:
            if not isinstance(item, Mapping):
                continue
            bid = item.get("branch_id")
            if isinstance(bid, str) and bid:
                leases_by_branch.setdefault(bid, []).append(item)

    if not branches:
        table.add_row("-", "[dim]No branches created yet[/dim]", "-", "-", "-", "-", "-", "-", "-")
        console.print(table)
        return

    for branch in branches:
        branch_id = str(branch.get("branch_id") or "-")
        display_name = str(branch.get("display_name") or branch_id)
        family = str(branch.get("architecture_family") or "-")
        sec_parents = [str(s) for s in (branch.get("secondary_parent_ids") or []) if s]
        if sec_parents:
            family = f"{family} (+{','.join(sec_parents)})"
        state_txt = _style_branch_state(str(branch.get("state") or "-"))
        round_txt = _resolve_branch_round(branch)

        best_id = branch.get("best_eval_id")
        best_score = branch.get("best_score")
        if best_id is not None and best_score is not None:
            best_txt = f"#{best_id} ({_fmt_num(best_score, precision=5)})"
        elif best_id is not None:
            best_txt = f"#{best_id}"
        elif best_score is not None:
            best_txt = _fmt_num(best_score, precision=5)
        else:
            best_txt = "-"

        evals_used = branch.get("evals_used", 0)
        evals_txt = str(evals_used if evals_used is not None else 0)

        cost_raw = branch.get("cumulative_cost")
        if cost_raw is None:
            cost_raw = branch.get("cost_spent", 0.0)
        cost_txt = f"{_fmt_num(cost_raw, precision=4)} {budget_unit}"

        gpu_txt = _resolve_branch_active_gpu(branch, leases_by_branch)
        table.add_row(
            branch_id,
            display_name,
            family,
            state_txt,
            round_txt,
            best_txt,
            evals_txt,
            cost_txt,
            gpu_txt,
        )

    console.print(table)

    raw_div = portfolio_data.get("diversity")
    div_map = raw_div if isinstance(raw_div, Mapping) else {}
    is_redacted = bool(div_map.get("redacted"))
    if not is_redacted:
        best_pair = portfolio_data.get("best_pair_blend_gain")
        if best_pair is None and div_map:
            best_pair = div_map.get("best_pair_blend_gain")
        matrix = portfolio_data.get("error_correlation_matrix")
        if matrix is None and div_map:
            matrix = div_map.get("error_correlation_matrix")

        summary_parts: list[str] = []
        if isinstance(best_pair, Mapping):
            ba = best_pair.get("branch_a")
            bb = best_pair.get("branch_b")
            raw_gain = best_pair.get("blend_gain")
            raw_blend = best_pair.get("blend_score")
            if (
                isinstance(ba, str)
                and isinstance(bb, str)
                and isinstance(raw_gain, (int, float))
                and not isinstance(raw_gain, bool)
                and math.isfinite(float(raw_gain))
            ):
                gain_f = float(raw_gain)
                sign = "+" if gain_f >= 0.0 else ""
                bp_txt = f"Best Blend Pair: {ba} + {bb} ({sign}{gain_f:.4f}"
                if (
                    isinstance(raw_blend, (int, float))
                    and not isinstance(raw_blend, bool)
                    and math.isfinite(float(raw_blend))
                ):
                    bp_txt += f", blend={_fmt_num(raw_blend, precision=5)}"
                bp_txt += ")"
                summary_parts.append(bp_txt)

        if (
            isinstance(matrix, Sequence)
            and not isinstance(matrix, (str, bytes))
            and len(matrix) >= 2
        ):
            off_diag: list[float] = []
            for i in range(len(matrix)):
                row_i = matrix[i]
                if not isinstance(row_i, Sequence) or isinstance(row_i, (str, bytes)):
                    continue
                for j in range(i + 1, min(len(matrix), len(row_i))):
                    val = row_i[j]
                    if (
                        isinstance(val, (int, float))
                        and not isinstance(val, bool)
                        and math.isfinite(float(val))
                    ):
                        off_diag.append(float(val))
            if off_diag:
                summary_parts.append(
                    f"Error Correlation: min={min(off_diag):.2f}, max={max(off_diag):.2f}"
                )

        if summary_parts:
            console.print(" | ".join(summary_parts))


def render_status_panel(console: Console, status: Mapping[str, Any]) -> None:
    """Render live Rich status table for either Zone 1 host status or Zone 2 broker status."""
    lab_id = str(status.get("lab_id", "default"))
    table = Table(title=f"Weave Lab Status: {lab_id}", show_header=False)
    table.add_column("Field", style="bold cyan")
    table.add_column("Value")

    direction = "higher" if status.get("higher_is_better", True) else "lower"
    table.add_row("Task", str(status.get("task_name", "-")))
    table.add_row("Primary Metric", f"{status.get('primary_metric', '-')} ({direction} is better)")
    table.add_row("Isolation Tier", str(status.get("isolation_tier", "-")))
    table.add_row(
        "Policy Modes",
        f"feedback={status.get('feedback_mode', '-')}, "
        f"egress={status.get('egress_profile', '-')}, "
        f"eval={status.get('eval_isolation_mode', 'strict-blind')}",
    )
    backends_list = [str(b) for b in (status.get("allowed_backends") or [])]
    backends_txt = ", ".join(backends_list) or "local"
    gpus_list = [str(g) for g in (status.get("allowed_gpus") or [])]
    if gpus_list:
        gpus_txt = ", ".join(gpus_list)
    elif any(b != "local" for b in backends_list):
        gpus_txt = "any (within policy)"
    else:
        gpus_txt = "none"
    high_burn_val = status.get("allow_high_burn")
    if high_burn_val is None and isinstance(status.get("policy"), Mapping):
        high_burn_val = status["policy"].get("allow_high_burn")
    table.add_row(
        "Compute Policy",
        f"backends={backends_txt} | gpus={gpus_txt} | "
        f"allow_high_burn={'yes' if high_burn_val else 'no'}",
    )
    table.add_row(
        "Validation Evals",
        f"{status.get('val_evals_used', 0)} / {status.get('max_val_evals', 0)} "
        f"(baseline {status.get('baseline_evals_used', 0)} / "
        f"{status.get('baseline_max_evals', 0)})",
    )
    unit = str(status.get("budget_unit") or "ccu")
    spend_val = (
        status.get("live_compute_cost")
        if status.get("live_compute_cost") is not None
        else status.get("compute_cost")
    )
    table.add_row(
        "Compute Spend",
        f"{_fmt_num(spend_val, precision=4)} / "
        f"{_fmt_num(status.get('max_compute_budget'), precision=4)} {unit} "
        f"(account floor {_fmt_num(status.get('reserve_budget'), precision=4)} {unit})",
    )

    best_id = status.get("best_eval_id")
    best_score = status.get("best_score")
    best_sbs = status.get("best_sbs")
    best_str = (
        f"eval #{best_id}: score={_fmt_num(best_score, precision=6)}, "
        f"SBS={_fmt_num(best_sbs, precision=4)}"
        if best_id is not None
        else "none"
    )
    table.add_row("Best Evaluation", best_str)

    anchors = status.get("anchors") or {}
    table.add_row(
        "Anchors",
        f"trivial={_anchor_score_text(anchors, 'trivial')} | "
        f"auto_baseline={_anchor_score_text(anchors, 'auto_baseline')} | "
        f"reference={_anchor_score_text(anchors, 'reference')}",
    )

    active_leases: list[Mapping[str, Any]] = list(status.get("active_leases") or [])
    if active_leases:
        def _fmt_lease_entry(lease: Mapping[str, Any]) -> str:
            base = (
                f"{lease.get('lease_id')} ({lease.get('backend')}"
                + (f"/{lease['gpu_shape']}" if lease.get("gpu_shape") else "")
                + f", {lease.get('state')}"
            )
            rem = lease.get("remaining_ttl_s")
            if isinstance(rem, (int, float)) and not isinstance(rem, bool):
                rem_m = max(0, round(float(rem) / 60.0))
                hrs, mins = divmod(rem_m, 60)
                ttl_str = f"{hrs}h{mins:02d}m left" if hrs > 0 else f"{mins}m left"
                base += f", ttl={ttl_str}"
            return base + ")"

        lease_txt = ", ".join(_fmt_lease_entry(lease) for lease in active_leases)
    else:
        lease_txt = "none"
    table.add_row("Active Leases", lease_txt)
    cap_wait = status.get("capacity_wait")
    if isinstance(cap_wait, Mapping):
        cw_state = str(cap_wait.get("state") or "WAITING_FOR_CAPACITY")
        cw_backend = str(cap_wait.get("backend") or "-")
        raw_pool = cap_wait.get("pool") or []
        if isinstance(raw_pool, Sequence) and not isinstance(raw_pool, str):
            cw_pool = ",".join(str(x) for x in raw_pool)
        else:
            cw_pool = str(raw_pool)
        raw_elapsed = cap_wait.get("elapsed_wait_s")
        if isinstance(raw_elapsed, (int, float)) and not isinstance(raw_elapsed, bool):
            el_f = max(0.0, float(raw_elapsed))
            if el_f < 60.0:
                elapsed_txt = f"{el_f:.1f}s"
            else:
                mins, secs = divmod(int(el_f), 60)
                hrs, mins = divmod(mins, 60)
                elapsed_txt = f"{hrs}h{mins:02d}m{secs:02d}s" if hrs > 0 else f"{mins}m{secs:02d}s"
        else:
            elapsed_txt = "-"
        raw_retry = cap_wait.get("next_retry_s")
        if isinstance(raw_retry, (int, float)) and not isinstance(raw_retry, bool):
            rf = max(0.0, float(raw_retry))
            retry_txt = f", next_retry={int(rf)}s" if rf.is_integer() else f", next_retry={rf:.1f}s"
        else:
            retry_txt = ""
        cw_cost = float(cap_wait.get("ccu_cost") or 0.0)
        unit_label = "CCU" if unit.lower() == "ccu" else unit
        table.add_row(
            "Capacity Wait",
            f"[yellow]{cw_state}[/yellow] ({cw_backend} pool=[{cw_pool}], "
            f"elapsed={elapsed_txt}, cost={cw_cost:.2f} {unit_label}{retry_txt})",
        )
    for warn in status.get("ttl_warnings") or []:
        table.add_row("TTL Warning", f"[yellow]{warn}[/yellow]")

    mirror = status.get("last_checkpoint_mirror")
    if isinstance(mirror, Mapping):
        mirror_txt = (
            f"{mirror.get('mirror_id')} (job={mirror.get('job_id')}, "
            f"{mirror.get('file_count', 0)} files, "
            f"{_fmt_bytes(int(mirror.get('total_bytes', 0)))}, "
            f"sha256={str(mirror.get('manifest_sha256', ''))[:12]}...)"
        )
    else:
        mirror_txt = "none"
    table.add_row("Last Checkpoint Mirror", mirror_txt)

    integrity = status.get("integrity")
    if isinstance(integrity, Mapping):
        pol_status = (
            "OK" if integrity.get("policy_ok") else f"FAIL ({integrity.get('policy_error')})"
        )
        led_status = (
            f"OK ({integrity.get('ledger_entries', 0)} entries)"
            if integrity.get("ledger_ok")
            else f"FAIL ({integrity.get('ledger_error')})"
        )
        chain_txt = f"policy={pol_status}; ledger SHA-256={led_status}"
        if integrity.get("sanitized_ledger_ok") is not None:
            san_status = (
                f"OK ({integrity.get('sanitized_ledger_entries', 0)} entries)"
                if integrity.get("sanitized_ledger_ok")
                else f"FAIL ({integrity.get('sanitized_ledger_error')})"
            )
            chain_txt += f"; sanitized={san_status}"
        table.add_row("Integrity", chain_txt)

    if status.get("head_commit"):
        table.add_row("Git HEAD", str(status["head_commit"])[:12])

    st_ensembles = [e for e in (status.get("ensembles") or []) if isinstance(e, Mapping)]
    if st_ensembles:
        latest_ens = next((e for e in st_ensembles if e.get("is_latest")), st_ensembles[0])
        gain_v = latest_ens.get("val_gain_over_best_single")
        gain_part = (
            f", gain={float(gain_v):+.5g}"
            if isinstance(gain_v, (int, float))
            and not isinstance(gain_v, bool)
            and math.isfinite(float(gain_v))
            else ""
        )
        table.add_row(
            "Ensembles",
            f"{len(st_ensembles)} saved (latest: {latest_ens.get('ensemble_id')} "
            f"[{latest_ens.get('method', '-')}], "
            f"OOF-CV={_fmt_num(latest_ens.get('val_cv_score'), precision=6)}{gain_part})",
        )

    st_teachers = status.get("teacher_manifest")
    if isinstance(st_teachers, Mapping):
        table.add_row(
            "Stage 2 Teachers",
            f"{st_teachers.get('n_teachers', 0)} teacher(s) from "
            f"{st_teachers.get('source_lab_id', '-')} -> {st_teachers.get('targets_file', '-')}",
        )

    st_priors = [p for p in (status.get("catalog_priors") or []) if isinstance(p, Mapping)]
    if st_priors:
        pids = [str(p.get("entry_id")) for p in st_priors if p.get("entry_id")]
        table.add_row("Catalog Priors", f"{len(pids)} staged ({', '.join(pids)})")

    branch_info = status.get("branch")
    if isinstance(branch_info, Mapping):
        b_round = branch_info.get("round_id")
        b_evals = branch_info.get("round_evals_used", 0)
        b_eval_cap = branch_info.get("round_eval_cap")
        b_cost = branch_info.get("round_cost_spent", 0.0)
        b_budget_cap = branch_info.get("round_budget_cap")
        cap_parts: list[str] = []
        if b_round is not None:
            cap_parts.append(f"round={b_round}")
        if b_eval_cap is not None:
            cap_parts.append(f"round_evals={b_evals}/{b_eval_cap}")
        if b_budget_cap is not None:
            cap_parts.append(
                f"round_cost={_fmt_num(b_cost, precision=4)}/"
                f"{_fmt_num(b_budget_cap, precision=4)} {unit}"
            )
        detail = f" ({', '.join(cap_parts)})" if cap_parts else ""
        table.add_row(
            "Portfolio Branch",
            f"{branch_info.get('branch_id', '-')} [{branch_info.get('state', '-')}]{detail}",
        )

    console.print(table)

    portfolio = status.get("portfolio")
    if isinstance(portfolio, Mapping) and portfolio.get("enabled"):
        render_portfolio_table(console, portfolio, active_leases=active_leases)


def render_baseline_summary(console: Console, summary: BaselineSummary) -> None:
    """Render Rich summary for Phase 0 Auto-Baseline."""
    table = Table(title=f"Phase 0 Auto-Baseline: {summary.lab_id}", show_header=False)
    table.add_column("Field", style="bold cyan")
    table.add_column("Value")
    table.add_row("Agent", summary.adapter_name)
    table.add_row("Status", summary.status)
    table.add_row("Egress Profile", summary.egress_profile.value)
    table.add_row("Evals Run", f"{summary.evals_run} (cap {summary.max_evals})")
    table.add_row("Anchor Written", str(summary.anchor_written))
    best_base_str = (
        f"eval #{summary.best_eval_id}: "
        f"{summary.primary_metric}={_fmt_num(summary.best_score, precision=6)}"
        if summary.best_eval_id is not None
        else "none"
    )
    table.add_row("Best Baseline", best_base_str)
    table.add_row("Elapsed", f"{summary.elapsed_s:.2f}s")
    if summary.error:
        table.add_row("Error", summary.error)
    console.print(table)


def render_campaign_summary(
    console: Console,
    summary: CampaignSummary,
    *,
    portfolio: Mapping[str, Any] | None = None,
) -> None:
    """Render Rich summary for Research Phase completion."""
    table = Table(title=f"Research Campaign Summary: {summary.lab_id}", show_header=False)
    table.add_column("Field", style="bold cyan")
    table.add_column("Value")
    table.add_row("Agent", summary.adapter_name)
    table.add_row("Session Mode", summary.session_mode)
    table.add_row("Stop Reason", summary.stop_reason)
    table.add_row("Episodes / Turns", f"{summary.episodes_run} / {summary.total_turns}")
    table.add_row("Validation Evals Used", str(summary.val_evals_used))
    table.add_row("Compute Cost", _fmt_num(summary.compute_cost, precision=4))
    table.add_row("API Cost (USD)", f"${summary.api_cost_usd:.4f}")
    best_eval_str = (
        f"eval #{summary.best_eval_id}: "
        f"{summary.primary_metric}={_fmt_num(summary.best_score, precision=6)}"
        if summary.best_eval_id is not None
        else "none"
    )
    table.add_row("Best Eval", best_eval_str)
    table.add_row("HEAD Commit", (summary.head_commit or "-")[:12])
    table.add_row("Elapsed", f"{summary.elapsed_s:.2f}s")
    if summary.error:
        table.add_row("Error", summary.error)
    console.print(table)

    effective_portfolio = portfolio
    if effective_portfolio is None:
        cand = getattr(summary, "portfolio", None)
        if isinstance(cand, Mapping):
            effective_portfolio = cand
    if isinstance(effective_portfolio, Mapping) and effective_portfolio.get("enabled"):
        render_portfolio_table(console, effective_portfolio)


def render_eval_receipt(console: Console, receipt: Mapping[str, Any]) -> None:
    """Render Rich summary for a single `weave eval` receipt."""
    eid = receipt.get("eval_id", "?")
    table = Table(title=f"Evaluation Receipt #{eid}", show_header=False)
    table.add_column("Field", style="bold cyan")
    table.add_column("Value")
    table.add_row("Phase", str(receipt.get("phase", "-")))
    table.add_row("Metric", str(receipt.get("primary_metric", "-")))
    table.add_row(
        "Score",
        _fmt_score(receipt.get("primary_score"), redacted=bool(receipt.get("redacted"))),
    )
    if receipt.get("feedback_message"):
        table.add_row("Feedback", str(receipt["feedback_message"]))
    table.add_row("SBS", _fmt_num(receipt.get("sbs_score"), precision=4))
    if receipt.get("oof_score") is not None:
        table.add_row(
            "OOF Score / Gap",
            f"{_fmt_num(receipt.get('oof_score'), precision=6)} "
            f"(band={receipt.get('oof_val_gap_band') or '-'})",
        )
    if bool(receipt.get("redacted")):
        table.add_row("Diversity (Error Corr)", "REDACTED")
    else:
        max_corr = receipt.get("max_error_corr_to_prior")
        comp_id = receipt.get("most_complementary_eval_id")
        comp_corr = receipt.get("most_complementary_error_corr")
        div_parts: list[str] = []
        if (
            isinstance(max_corr, (int, float))
            and not isinstance(max_corr, bool)
            and math.isfinite(float(max_corr))
        ):
            div_parts.append(f"max_corr={_fmt_num(max_corr, precision=4)}")
        if isinstance(comp_id, int) and not isinstance(comp_id, bool) and comp_id >= 1:
            comp_str = f"most_complementary=eval #{comp_id}"
            if (
                isinstance(comp_corr, (int, float))
                and not isinstance(comp_corr, bool)
                and math.isfinite(float(comp_corr))
            ):
                comp_str += f" (r={_fmt_num(comp_corr, precision=4)})"
            div_parts.append(comp_str)
        if div_parts:
            table.add_row("Diversity (Error Corr)", " | ".join(div_parts))
    table.add_row(
        "Latency / Ckpt / Cost",
        f"{_fmt_num(receipt.get('infer_s'), precision=4)}s | "
        f"{_fmt_num(receipt.get('ckpt_mb'), precision=4)} MiB | "
        f"{_fmt_num(receipt.get('compute_cost'), precision=4)}",
    )
    flags = receipt.get("audit_flags") or []
    table.add_row("Audit Flags", ", ".join(flags) if flags else "none")
    console.print(table)


def render_decision_record(console: Console, record: Mapping[str, Any]) -> None:
    """Render Rich summary for `weave decide`."""
    console.print(
        Panel(
            f"action={record.get('action')} | promoted={record.get('promoted')} | "
            f"eval_id={record.get('eval_id')} | best_eval_id={record.get('best_eval_id')} | "
            f"commit={str(record.get('git_commit') or '-')[:12]}",
            title="Decision Recorded",
        )
    )


def render_sealed_test_report(console: Console, result: Mapping[str, Any]) -> None:
    """Render Rich summary table for host-only `weave eval-test` OOD suites."""
    table = Table(title=f"Sealed OOD Evaluation: eval #{result.get('eval_id')}")
    table.add_column("Suite", style="bold cyan")
    table.add_column("Rows", justify="right")
    table.add_column("Primary / Overall")
    table.add_column("Infer (s)", justify="right")

    suites: Mapping[str, Any] = result.get("suites") or {}
    infer_map: Mapping[str, Any] = result.get("infer_s") or {}
    for suite_name, payload in sorted(suites.items()):
        if not isinstance(payload, Mapping):
            continue
        raw_n = payload.get("n_eval")
        if raw_n is None:
            raw_n = payload.get("n_rows")
        n_rows = raw_n if raw_n is not None else "-"

        if "primary_score" in payload:
            score_val = _fmt_num(payload.get("primary_score"), precision=6)
            score_txt = f"{payload.get('primary_metric')}={score_val}"
            flags = payload.get("audit_flags") or []
            if flags:
                score_txt += f" [flags: {', '.join(str(f) for f in flags)}]"
        elif "mask" in payload and "inverted_mask" in payload:
            flags = payload.get("audit_flags") or []
            if flags and payload.get("mask") is None:
                score_txt = f"flagged ({', '.join(str(f) for f in flags)})"
            else:
                parts: list[str] = []
                for split_key in ("mask", "inverted_mask", "total"):
                    split_data = payload.get(split_key)
                    if isinstance(split_data, Mapping):
                        gm = _fmt_num(split_data.get("geom_mean"), precision=5)
                        pr = _fmt_num(split_data.get("prauc"), precision=4)
                        sp = _fmt_num(split_data.get("spearman"), precision=4)
                        parts.append(f"{split_key}: geom_mean={gm} (prauc={pr}, spearman={sp})")
                    else:
                        parts.append(f"{split_key}: -")
                score_txt = "; ".join(parts)
        elif isinstance(payload.get("delta_log_count"), Mapping) or isinstance(
            payload.get("profile_shift"), Mapping
        ):
            dlc = payload.get("delta_log_count")
            dlc_map = dlc if isinstance(dlc, Mapping) else {}
            ps = payload.get("profile_shift")
            ps_map = ps if isinstance(ps, Mapping) else {}
            score_txt = (
                f"delta_log_count r={_fmt_num(dlc_map.get('pearson_r'), precision=5)}, "
                f"rho={_fmt_num(dlc_map.get('spearman_r'), precision=5)}, "
                f"sign_acc={_fmt_num(dlc_map.get('sign_accuracy'), precision=4)}; "
                f"profile_shift jsd_r={_fmt_num(ps_map.get('jsd_pearson_r'), precision=5)}, "
                f"mean_alt_jsd={_fmt_num(ps_map.get('mean_alt_jsd'), precision=4)}"
            )
        else:
            score_txt = (
                f"pearson_r={_fmt_num(payload.get('overall_pearson_r'), precision=5)}, "
                f"spearman_r={_fmt_num(payload.get('overall_spearman_r'), precision=5)}"
            )
        table.add_row(
            suite_name,
            str(n_rows),
            score_txt,
            _fmt_num(infer_map.get(suite_name), precision=4),
        )
    console.print(table)


def render_ensemble_spec(console: Console, spec: EnsembleSpec) -> None:
    """Render Rich summary and member weights table for `weave ensemble`."""
    summary = Table(
        title=f"Diversity Ensemble: {spec.ensemble_id} ({spec.method})", show_header=False
    )
    summary.add_column("Field", style="bold cyan")
    summary.add_column("Value")
    summary.add_row("Lab ID", spec.lab_id)
    summary.add_row("Task / Metric", f"{spec.task_name} / {spec.primary_metric}")
    summary.add_row("OOF-CV Val Score", _fmt_num(spec.val_cv_score, precision=6))
    summary.add_row("In-Sample Val Score", _fmt_num(spec.val_in_sample_score, precision=6))
    summary.add_row(
        "Best Single Member",
        f"eval #{spec.best_single_eval_id} ({_fmt_num(spec.best_single_val_score, precision=6)})",
    )
    gain = spec.val_gain_over_best_single
    gain_txt = f"{gain:+.6g}" if isinstance(gain, float) and math.isfinite(gain) else "-"
    summary.add_row("Val CV Gain vs Best Single", gain_txt)
    summary.add_row(
        "Mean Pairwise Error Corr",
        _fmt_num(spec.mean_pairwise_error_corr, precision=4),
    )
    summary.add_row(
        "Total Infer / Ckpt",
        f"{_fmt_num(spec.total_infer_s, precision=4)} s / "
        f"{_fmt_num(spec.total_ckpt_mb, precision=4)} MiB",
    )
    summary.add_row("Spec SHA-256", spec.spec_sha256[:16] + "...")
    console.print(summary)

    members_table = Table(title="Ensemble Members")
    members_table.add_column("Eval ID", justify="right", style="bold cyan")
    members_table.add_column("Branch")
    members_table.add_column("Weight", justify="right")
    members_table.add_column("Val Score", justify="right")
    members_table.add_column("Infer (s)", justify="right")
    members_table.add_column("Ckpt (MiB)", justify="right")
    for m in spec.members:
        members_table.add_row(
            f"#{m.eval_id}",
            m.branch_id or "-",
            f"{m.weight:.4f}",
            _fmt_num(m.val_primary_score, precision=6),
            _fmt_num(m.infer_s, precision=4),
            _fmt_num(m.ckpt_mb, precision=4),
        )
    console.print(members_table)


def render_sealed_ensemble_report(console: Console, result: Mapping[str, Any]) -> None:
    """Render Rich summary table for host-only `weave eval-test --ensemble`."""
    table = Table(
        title=(
            f"Sealed Ensemble Evaluation: {result.get('ensemble_id')} "
            f"({result.get('method', '-')})"
        )
    )
    table.add_column("Suite", style="bold cyan")
    table.add_column("Rows", justify="right")
    table.add_column("Ensemble Score")
    table.add_column("Best Single", justify="right")
    table.add_column("Delta", justify="right")
    table.add_column("Infer (s)", justify="right")

    suites: Mapping[str, Any] = result.get("suites") or {}
    deltas: Mapping[str, Any] = result.get("delta_vs_best_single") or {}
    infer_map: Mapping[str, Any] = result.get("infer_s") or {}
    for suite_name, payload in sorted(suites.items()):
        if not isinstance(payload, Mapping):
            continue
        raw_n = payload.get("n_eval")
        if raw_n is None:
            raw_n = payload.get("n_rows")
        n_rows = raw_n if raw_n is not None else "-"
        delta_info = deltas.get(suite_name)
        dmap = delta_info if isinstance(delta_info, Mapping) else {}
        ens_score = dmap.get("ensemble_score")
        base_score = dmap.get("best_single_score")
        delta_val = dmap.get("delta")
        metric_name = dmap.get("metric") or payload.get("primary_metric") or "score"
        ens_txt = (
            f"{metric_name}={_fmt_num(ens_score, precision=6)}"
            if ens_score is not None
            else _fmt_num(payload.get("primary_score"), precision=6)
        )
        base_txt = _fmt_num(base_score, precision=6)
        if isinstance(delta_val, (int, float)) and not isinstance(delta_val, bool):
            delta_txt = f"{float(delta_val):+.6g}"
        else:
            delta_txt = "-"
        table.add_row(
            suite_name,
            str(n_rows),
            ens_txt,
            base_txt,
            delta_txt,
            _fmt_num(infer_map.get(suite_name), precision=4),
        )
    console.print(table)


def render_catalog_list(console: Console, entries: Sequence[CatalogEntry]) -> None:
    """Render Rich table for `weave catalog list`."""
    if not entries:
        console.print("No entries in local prior catalog.")
        return
    table = Table(title=f"Local Prior Architecture Catalog ({len(entries)} entries)")
    table.add_column("Entry ID", style="bold cyan")
    table.add_column("Task")
    table.add_column("Family")
    table.add_column("Gain", justify="right")
    table.add_column("Score", justify="right")
    table.add_column("Infer (s)", justify="right")
    table.add_column("Tags")
    for e in entries:
        gain_txt = (
            f"{e.gain_over_anchor:+.5g}"
            if e.gain_over_anchor is not None and math.isfinite(e.gain_over_anchor)
            else "-"
        )
        table.add_row(
            e.entry_id,
            e.task_name,
            e.architecture_family or "-",
            gain_txt,
            _fmt_num(e.primary_score, precision=5),
            _fmt_num(e.infer_s, precision=3),
            ", ".join(e.tags) if e.tags else "-",
        )
    console.print(table)


def render_catalog_entry(
    console: Console, entry: CatalogEntry, files: Sequence[str]
) -> None:
    """Render Rich detail table for `weave catalog inspect`."""
    table = Table(title=f"Catalog Entry: {entry.entry_id}", show_header=False)
    table.add_column("Field", style="bold cyan")
    table.add_column("Value")
    table.add_row("Entry ID", entry.entry_id)
    table.add_row("Source Lab / Eval", f"{entry.source_lab_id} / eval #{entry.source_eval_id}")
    if entry.source_branch_id:
        table.add_row("Source Branch", entry.source_branch_id)
    table.add_row("Task / Metric", f"{entry.task_name} / {entry.primary_metric}")
    table.add_row("Architecture Family", entry.architecture_family or "-")
    if entry.summary:
        table.add_row("Summary", entry.summary)
    table.add_row("Primary Score", _fmt_num(entry.primary_score, precision=6))
    table.add_row("Gain Over Anchor", _fmt_num(entry.gain_over_anchor, precision=6))
    table.add_row(
        "Infer / Ckpt",
        f"{_fmt_num(entry.infer_s, precision=4)} s / "
        f"{_fmt_num(entry.ckpt_mb, precision=4)} MiB",
    )
    table.add_row("Tags", ", ".join(entry.tags) if entry.tags else "-")
    table.add_row("Code SHA-256", entry.code_sha256[:16] + "...")
    table.add_row("Entry SHA-256", entry.entry_sha256[:16] + "...")
    files_preview = ", ".join(files[:12]) + (" ..." if len(files) > 12 else "")
    table.add_row("Code Files", f"{len(files)} file(s): {files_preview}")
    console.print(table)


def render_doctor_report(console: Console, diagnostics: Mapping[str, Any]) -> None:
    """Render Rich diagnostics table for `weave doctor`."""
    table = Table(title="Weave Environment Doctor")
    table.add_column("Component", style="bold cyan")
    table.add_column("Status")
    table.add_column("Details")

    py = diagnostics["python"]
    table.add_row(
        "Python",
        "OK" if py["ok"] else "WARN",
        f"{py['version']} ({py['executable']})",
    )

    apptainer_ready = bool(diagnostics.get("apptainer", {}).get("sandbox_ready"))
    for key, label in (
        ("bwrap", "Bubblewrap (bwrap)"),
        ("apptainer", "Apptainer"),
        ("systemd_run", "systemd-run"),
        ("tmux", "tmux"),
        ("rsync", "rsync"),
    ):
        info = diagnostics[key]
        if key == "bwrap" and info.get("available") and info.get("unshare_ok") is False:
            status_txt = "OPTIONAL" if apptainer_ready else "FAIL"
            base_detail = info.get("version") or info.get("path")
            detail = f"{base_detail} (unshare_error={info.get('unshare_error')})"
        elif key == "bwrap" and not info.get("available") and apptainer_ready:
            status_txt = "OPTIONAL"
            detail = "not found on PATH (using Apptainer sandbox)"
        else:
            status_txt = "OK" if info.get("available") else "MISSING"
            detail = info.get("version") or info.get("path") or "not found on PATH"
            if key == "apptainer" and info.get("available"):
                if info.get("sandbox_ready"):
                    detail = f"{detail} (sandbox_sif={info.get('sandbox_sif')})"
                elif info.get("sandbox_sif"):
                    detail = f"{detail} (sandbox_sif missing: {info.get('sandbox_sif')})"
            if key == "systemd_run" and info.get("available"):
                detail = f"{detail} (user_scope_ready={info.get('user_scope_ready')})"
        table.add_row(label, status_txt, str(detail))

    colab = diagnostics["colab_assets"]
    colab_cli_ok = bool(colab.get("cli_available"))
    colab_sif_ok = bool(colab.get("sif_exists"))
    colab_ok = colab_cli_ok or colab_sif_ok
    colab_parts = ["watchdog=native(colab usage)"]
    colab_parts.append(f"cli={colab.get('cli_path') or 'missing'}")
    if colab.get("sif_path"):
        colab_parts.append(f"sif={colab.get('sif_path')}")
    if colab.get("budget_script"):
        colab_parts.append(f"budget_override={colab.get('budget_script')}")
    table.add_row(
        "Colab Watchdog",
        "OK" if colab_ok else "OPTIONAL",
        " | ".join(colab_parts),
    )

    eps = diagnostics["entry_points"]
    table.add_row(
        "Entry Points",
        "OK",
        f"tasks={eps['tasks']} | connectors={eps['connectors']} | agents={eps['agents']}",
    )

    tmp_guard = diagnostics["host_tmp_non_interference"]
    table.add_row(
        "Host /tmp Isolation",
        "OK" if tmp_guard["ready"] else "FAIL",
        tmp_guard["details"],
    )

    console.print(table)


def render_reap_report(console: Console, payload: Mapping[str, Any]) -> None:
    """Render Rich summary for `weave reap`."""
    mode = "DRY RUN" if payload.get("dry_run") else "RECONCILED"
    table = Table(title=f"Weave Lease Reaper ({mode})", show_header=False)
    table.add_column("Field", style="bold cyan")
    table.add_column("Value")
    table.add_row("Global Leases DB", str(payload.get("global_leases_db", "-")))
    table.add_row("Live Leases Before", str(payload.get("live_leases_before", 0)))
    if payload.get("dry_run"):
        ids = payload.get("reapable_lease_ids") or []
        table.add_row("Would Reap", ", ".join(ids) if ids else "none")
    else:
        ids = payload.get("reaped_lease_ids") or []
        table.add_row("Reaped Leases", ", ".join(ids) if ids else "none")
        skipped_err = payload.get("skipped_connector_error_lease_ids") or []
        if skipped_err:
            table.add_row(
                "Skipped (Connector Error)",
                ", ".join(str(x) for x in skipped_err),
            )
        conn_errors = payload.get("connector_errors") or {}
        if isinstance(conn_errors, Mapping) and conn_errors:
            err_txt = "; ".join(f"{k}: {v}" for k, v in sorted(conn_errors.items()))
            table.add_row("Connector Errors", err_txt)
        table.add_row("Remaining Live Leases", str(payload.get("remaining_live_leases", 0)))
    console.print(table)


__all__ = [
    "build_campaign_report_data",
    "build_lab_status_payload",
    "render_baseline_summary",
    "render_campaign_report_json",
    "render_campaign_report_markdown",
    "render_campaign_summary",
    "render_catalog_entry",
    "render_catalog_list",
    "render_decision_record",
    "render_doctor_report",
    "render_ensemble_spec",
    "render_eval_receipt",
    "render_init_summary",
    "render_portfolio_table",
    "render_reap_report",
    "render_sealed_ensemble_report",
    "render_sealed_test_report",
    "render_status_panel",
    "verify_lab_integrity",
]
