"""Zone 1 host campaign daemon (`LabDaemon`) and orchestration engine (`CampaignEngine`)."""

from __future__ import annotations

import contextlib
import errno
import fcntl
import inspect
import json
import logging
import math
import os
import posixpath
import re
import secrets
import shlex
import shutil
import signal
import socket
import stat
import tarfile
import tempfile
import threading
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any, Literal, cast
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field

import weave.connectors.base as _connectors_base
from weave.agents.base import (
    AgentAdapter,
    AgentContext,
    MeterSnapshot,
    PhaseMode,
    SessionMode,
    SessionResult,
    wrap_zone2_relay_command,
)
from weave.agents.registry import get_agent
from weave.connectors.base import (
    ComputeConnector,
    ConnectorCancelledError,
    ConnectorError,
    JobRef,
    JobSpec,
    JobState,
    JobStatus,
    WorkerHandle,
    resolve_connector_docs_path,
    resolve_connector_gpu_catalog,
)
from weave.connectors.registry import get_connector
from weave.connectors.sync import CheckpointMirrorWorker, probe_checkpoint_directory
from weave.lab.broker import (
    BrokerTokenContext,
    LabBrokerServer,
    LabControlServer,
    PortfolioBrokerHandler,
    get_current_broker_auth,
)
from weave.lab.catalog import (
    CATALOG_EXCLUDED_DIRS,
    MAX_CATALOG_FILE_BYTES,
    MAX_CATALOG_TOTAL_BYTES,
    _is_excluded_filename,
)
from weave.lab.db import BudgetExceededError, EgressAuditRecord, GlobalLeaseDB, LabDB
from weave.lab.egress import HostEgressProxy, HostLlmRelay
from weave.lab.ensemble import EnsembleSpec
from weave.lab.grader import (
    BlindedGrader,
    EvalLimitExceededError,
    EvalRequest,
    GraderError,
    PolicyIntegrityError,
    _validate_optional_timeout,
)
from weave.lab.leases import _ZERO_BURN_BACKENDS, LeaseManager
from weave.lab.ledger import LedgerStore, verify_lab_integrity
from weave.lab.portfolio import (
    BranchBudgetExceededError,
    BranchEvalLimitExceededError,
    PortfolioError,
    PortfolioOrchestrator,
    resolve_portfolio_winning_commit,
)
from weave.lab.workspace import (
    WorkspaceManager,
    resolve_workspace_stage_excludes,
    resolve_zone1_git_dir,
    run_git_hardened,
)
from weave.paths import (
    LabPaths,
    PathContainmentError,
    SymlinkViolationError,
    assert_contained_within,
    assert_no_symlinks,
    atomic_write_text,
    copy_tree_nofollow,
    hash_directory_tree,
    open_dir_nofollow,
    validate_branch_id,
)
from weave.sandbox import MountSpec, SandboxBackend, select_sandbox_backend
from weave.tasks.base import PreparedSplitFiles, TaskSpec
from weave.tasks.registry import get_task
from weave.types import (
    DETACHED_MIN_REMAINING_TTL_S,
    HIGH_BURN_GPU_SHAPES,
    HIGH_BURN_RATE_THRESHOLD,
    LEASE_PRE_EXPIRY_SYNC_S,
    BranchRecord,
    BranchState,
    CampaignPolicy,
    CapacityWaitStatus,
    CheckpointMirrorRecord,
    DecisionAction,
    EgressProfile,
    EvalIsolationMode,
    EvalReceipt,
    ExplorationMode,
    FeedbackMode,
    IsolationTier,
    LeaseRecord,
    LeaseState,
    PortfolioSchedule,
    ResourceSpec,
    RoundAllocation,
    TurnEvent,
    compute_lease_ttl_fields,
    compute_live_lease_accrual,
    has_limit_violation,
    normalize_gpu_shape,
    parse_gpu_pool,
    resolve_gpu_pool_for_min_vram,
)

logger = logging.getLogger(__name__)

_TERMINAL_JOB_STATES: frozenset[JobState] = frozenset(
    {
        JobState.SUCCEEDED,
        JobState.FAILED,
        JobState.PREEMPTED,
        JobState.CANCELLED,
    }
)
_DEFAULT_REMOTE_LIVE_LOG_POLL_S = 25.0
_DEFAULT_LOCAL_LIVE_LOG_POLL_S = 2.0
_MAX_LIVE_JOB_LOG_BYTES = 4 * 1024 * 1024
_TRIM_LIVE_JOB_LOG_BYTES = 2 * 1024 * 1024
_MAX_STEERING_NOTE_BYTES = 16_384
_EVAL_TIGHT_BUDGET_WARN_CCU = 0.75
_ALLOWED_BASELINE_EGRESS: frozenset[EgressProfile] = frozenset(
    {EgressProfile.OFFLINE, EgressProfile.PACKAGES_ONLY}
)
_DEFAULT_PROVIDER_RELAY_PATHS: dict[str, tuple[str, ...]] = {
    "openai": ("/v1/responses", "/v1/chat/completions", "/v1/models"),
    "anthropic": ("/v1/messages", "/v1/messages/count_tokens"),
    "gemini": ("/v1beta/models/", "/v1/models/"),
}
_DEFAULT_PROVIDER_UPSTREAMS: dict[str, str] = {
    "openai": "https://api.openai.com",
    "anthropic": "https://api.anthropic.com",
    "gemini": "https://generativelanguage.googleapis.com",
}
_ADAPTER_DEFAULT_PROVIDERS: dict[str, str] = {
    "claude": "anthropic",
    "codex": "openai",
    "agy": "gemini",
}
_PROVIDER_AUTH_HEADERS: dict[str, tuple[str, str]] = {
    "openai": ("Authorization", "Bearer"),
    "anthropic": ("x-api-key", ""),
    "gemini": ("x-goog-api-key", ""),
}


class BaselineSummary(BaseModel):
    """Structured outcome summary returned by `CampaignEngine.run_baseline`."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    lab_id: str = Field(min_length=1)
    adapter_name: str = Field(min_length=1)
    status: str = Field(min_length=1)
    egress_profile: EgressProfile
    budget_min: int = Field(ge=1)
    max_evals: int = Field(ge=1)
    evals_run: int = Field(default=0, ge=0)
    best_eval_id: int | None = Field(default=None, ge=1)
    best_score: float | None = None
    primary_metric: str = Field(min_length=1)
    higher_is_better: bool = True
    anchor_written: bool = False
    base_head_commit: str | None = None
    baseline_commit: str | None = None
    elapsed_s: float = Field(default=0.0, ge=0.0)
    session_result: SessionResult | None = None
    error: str | None = None


class BudgetAmendmentResult(BaseModel):
    """Host-only Zone 1 audit record returned when a lab's budget/eval ceilings are raised."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    lab_id: str
    amended: bool
    old_max_compute_budget: float
    new_max_compute_budget: float
    old_max_val_evals: int
    new_max_val_evals: int
    current_compute_spent: float
    current_val_evals_used: int
    old_policy_sha256: str
    new_policy_sha256: str
    reason: str = ""
    ledger_seq: int | None = None


def _read_control_token_safe(sock_path: Path) -> str | None:
    """Safely read `control.token` next to `sock_path` via `O_NOFOLLOW | O_NONBLOCK`."""
    token_path = sock_path.parent / "control.token"
    if not os.path.lexists(token_path) or os.path.islink(token_path):
        return None
    try:
        fd = os.open(token_path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except OSError:
        return None
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_size > 4096:
            return None
        raw = os.read(fd, 4096)
    except OSError:
        return None
    finally:
        with contextlib.suppress(OSError):
            os.close(fd)
    try:
        tok = raw.decode("utf-8").strip()
    except UnicodeDecodeError:
        return None
    return tok or None


def _is_daemon_lock_held(lock_path: Path) -> bool:
    """Return True if another daemon holds an exclusive `flock` on `daemon.lock`."""
    if not os.path.lexists(lock_path) or os.path.islink(lock_path):
        return False
    try:
        fd = os.open(lock_path, os.O_RDWR | os.O_NOFOLLOW)
    except OSError:
        return False
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            return exc.errno in (errno.EACCES, errno.EAGAIN)
        with contextlib.suppress(OSError):
            fcntl.flock(fd, fcntl.LOCK_UN)
        return False
    finally:
        with contextlib.suppress(OSError):
            os.close(fd)


def _acquire_daemon_lock(lock_path: Path) -> int:
    """Acquire non-blocking exclusive `fcntl.flock` on `daemon.lock`; fail closed if held."""
    if os.path.islink(lock_path):
        raise SymlinkViolationError(f"Symlink disallowed at daemon lock path: {lock_path}")
    parent_fd = open_dir_nofollow(lock_path.parent, create=True)
    os.close(parent_fd)
    fd = os.open(lock_path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    try:
        os.fchmod(fd, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            if exc.errno in (errno.EACCES, errno.EAGAIN):
                raise RuntimeError(
                    f"Another LabDaemon is already active (exclusive lock held: {lock_path})"
                ) from exc
            raise
        with contextlib.suppress(OSError):
            os.ftruncate(fd, 0)
            os.lseek(fd, 0, os.SEEK_SET)
            os.write(fd, f"{os.getpid()}\n".encode("ascii"))
        return fd
    except BaseException:
        with contextlib.suppress(OSError):
            os.close(fd)
        raise


def _probe_control_sock_active(sock_path: Path, *, timeout_s: float = 0.5) -> bool:
    """Return True if a live `LabDaemon` responds to `ping` on `control.sock`."""
    if not os.path.lexists(sock_path) or os.path.islink(sock_path):
        return False
    tok = _read_control_token_safe(sock_path)
    req_payload: dict[str, Any] = {"action": "ping"}
    if tok is not None:
        req_payload["token"] = tok
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        sock.settimeout(timeout_s)
        sock.connect(str(sock_path))
        sock.sendall((json.dumps(req_payload) + "\n").encode("utf-8"))
        chunks: list[bytes] = []
        total = 0
        while total < 4096:
            part = sock.recv(1024)
            if not part:
                break
            chunks.append(part)
            total += len(part)
            if b"\n" in part:
                break
        line = b"".join(chunks).split(b"\n", 1)[0]
        if not line:
            return False
        parsed = json.loads(line.decode("utf-8"))
        if not isinstance(parsed, dict):
            return False
        if parsed.get("ok") is True:
            return True
        return (
            parsed.get("ok") is False
            and "unauthorized" in str(parsed.get("error", "")).lower()
        )
    except (OSError, TimeoutError, UnicodeDecodeError, json.JSONDecodeError):
        return False
    finally:
        with contextlib.suppress(OSError):
            sock.close()


def _validate_topup_params(
    *,
    add_budget: Any = None,
    max_compute_budget: Any = None,
    add_evals: Any = None,
    max_val_evals: Any = None,
) -> tuple[float | None, float | None, int | None, int | None]:
    """Validate optional monotonic budget and validation-eval top-up arguments."""
    if add_budget is not None and max_compute_budget is not None:
        raise ValueError("Specify either add_budget or max_compute_budget, not both")
    if add_evals is not None and max_val_evals is not None:
        raise ValueError("Specify either add_evals or max_val_evals, not both")

    clean_add_budget: float | None = None
    if add_budget is not None:
        if isinstance(add_budget, bool) or not isinstance(add_budget, (int, float)):
            raise ValueError(f"add_budget must be finite and > 0, got {add_budget!r}")
        val = float(add_budget)
        if not math.isfinite(val) or val <= 0.0:
            raise ValueError(f"add_budget must be finite and > 0, got {add_budget!r}")
        clean_add_budget = val

    clean_max_budget: float | None = None
    if max_compute_budget is not None:
        if isinstance(max_compute_budget, bool) or not isinstance(
            max_compute_budget, (int, float)
        ):
            raise ValueError(
                f"max_compute_budget must be finite and > 0, got {max_compute_budget!r}"
            )
        val = float(max_compute_budget)
        if not math.isfinite(val) or val <= 0.0:
            raise ValueError(
                f"max_compute_budget must be finite and > 0, got {max_compute_budget!r}"
            )
        clean_max_budget = val

    clean_add_evals: int | None = None
    if add_evals is not None:
        if isinstance(add_evals, bool) or not isinstance(add_evals, int) or int(add_evals) < 1:
            raise ValueError(f"add_evals must be an integer >= 1, got {add_evals!r}")
        clean_add_evals = int(add_evals)

    clean_max_evals: int | None = None
    if max_val_evals is not None:
        if (
            isinstance(max_val_evals, bool)
            or not isinstance(max_val_evals, int)
            or int(max_val_evals) < 1
        ):
            raise ValueError(f"max_val_evals must be an integer >= 1, got {max_val_evals!r}")
        clean_max_evals = int(max_val_evals)

    return clean_add_budget, clean_max_budget, clean_add_evals, clean_max_evals


def _compute_monotonic_topup_ceilings(
    policy: CampaignPolicy,
    *,
    effective_spent: float,
    current_val_evals: int,
    add_budget: float | None = None,
    max_compute_budget: float | None = None,
    add_evals: int | None = None,
    max_val_evals: int | None = None,
) -> tuple[float, int]:
    """Compute and enforce strictly monotonic new `(max_compute_budget, max_val_evals)`."""
    old_budget = float(policy.max_compute_budget)
    old_evals = int(policy.max_val_evals)

    if add_budget is not None:
        base_budget = max(old_budget, effective_spent)
        new_budget = round(base_budget + add_budget, 6)
    elif max_compute_budget is not None:
        new_budget = float(max_compute_budget)
        if new_budget < old_budget - 1e-12:
            raise ValueError(
                f"--max-compute-budget ({new_budget:.4g}) cannot lower existing "
                f"policy ceiling ({old_budget:.4g})"
            )
        if new_budget <= effective_spent + 1e-12:
            raise ValueError(
                f"--max-compute-budget ({new_budget:.4g}) must exceed current compute "
                f"spend ({effective_spent:.4f} {policy.budget_unit})"
            )
    else:
        new_budget = old_budget

    if add_evals is not None:
        base_evals = max(old_evals, current_val_evals)
        new_evals = base_evals + add_evals
    elif max_val_evals is not None:
        new_evals = int(max_val_evals)
        if new_evals < old_evals:
            raise ValueError(
                f"--max-val-evals ({new_evals}) cannot lower existing "
                f"policy ceiling ({old_evals})"
            )
        if new_evals <= current_val_evals:
            raise ValueError(
                f"--max-val-evals ({new_evals}) must exceed current research val evals "
                f"used ({current_val_evals})"
            )
    else:
        new_evals = old_evals

    return new_budget, new_evals


def amend_lab_budget(
    paths: LabPaths,
    *,
    add_budget: float | None = None,
    max_compute_budget: float | None = None,
    add_evals: int | None = None,
    max_val_evals: int | None = None,
    reason: str = "",
) -> BudgetAmendmentResult:
    """Host-only monotonic policy amendment for raising compute budget / val eval ceilings.

    Verifies policy & ledger integrity first, refuses while a daemon is active, atomically updates
    `policy.json` + `policy.sha256`, appends a hash-chained `event` to `ledger.jsonl`, and
    refreshes the `:ro` Zone 2 mirror. Never modifies splits, metrics, isolation, or reserve floor.
    """
    clean_add_budget, clean_max_budget, clean_add_evals, clean_max_evals = (
        _validate_topup_params(
            add_budget=add_budget,
            max_compute_budget=max_compute_budget,
            add_evals=add_evals,
            max_val_evals=max_val_evals,
        )
    )

    control_sock = paths.run_dir / "control.sock"
    daemon_lock = paths.run_dir / "daemon.lock"
    if _is_daemon_lock_held(daemon_lock) or _probe_control_sock_active(control_sock):
        raise RuntimeError(
            f"Cannot amend policy for lab {paths.lab_home.name!r} while a daemon is actively "
            "running; stop the active campaign before running `weave resume`."
        )

    paths.run_dir.mkdir(parents=True, exist_ok=True)
    lock_path = paths.run_dir / "policy_amend.lock"
    lock_fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(
                f"Another policy amendment is currently in progress for {paths.lab_home.name!r}"
            ) from exc

        if _is_daemon_lock_held(daemon_lock) or _probe_control_sock_active(control_sock):
            raise RuntimeError(
                f"Cannot amend policy for lab {paths.lab_home.name!r} while a daemon is actively "
                "running; stop the active campaign before running `weave resume`."
            )

        policy, integrity = verify_lab_integrity(paths)
        if policy is None or not integrity.get("policy_ok"):
            raise PolicyIntegrityError(
                str(integrity.get("policy_error") or f"Invalid policy at {paths.policy_path}")
            )
        if not integrity.get("ledger_ok"):
            raise ValueError(
                f"Refusing to amend policy on corrupted ledger: {integrity.get('ledger_error')}"
            )
        if integrity.get("sanitized_ledger_ok") is False:
            raise ValueError(
                "Refusing to amend policy on corrupted sanitized ledger: "
                f"{integrity.get('sanitized_ledger_error')}"
            )

        db = LabDB(paths.db_path)
        try:
            unleased_cost = float(db.total_unleased_compute_cost())
            current_val_evals = int(db.count_evals(phases=("research",)))
            lab_lease_cost = 0.0
            if paths.global_leases_db.is_file() and not os.path.islink(paths.global_leases_db):
                gdb = GlobalLeaseDB(paths.global_leases_db)
                try:
                    lab_lease_cost = float(gdb.cross_lab_estimated_cost(lab_id=policy.lab_id))
                finally:
                    gdb.close()

            lab_spent = unleased_cost + lab_lease_cost
            old_budget = float(policy.max_compute_budget)
            old_evals = int(policy.max_val_evals)
            new_budget, new_evals = _compute_monotonic_topup_ceilings(
                policy,
                effective_spent=lab_spent,
                current_val_evals=current_val_evals,
                add_budget=clean_add_budget,
                max_compute_budget=clean_max_budget,
                add_evals=clean_add_evals,
                max_val_evals=clean_max_evals,
            )

            old_sha = policy.canonical_sha256()
            if math.isclose(new_budget, old_budget, rel_tol=0.0, abs_tol=1e-12) and (
                new_evals == old_evals
            ):
                return BudgetAmendmentResult(
                    lab_id=policy.lab_id,
                    amended=False,
                    old_max_compute_budget=old_budget,
                    new_max_compute_budget=old_budget,
                    old_max_val_evals=old_evals,
                    new_max_val_evals=old_evals,
                    current_compute_spent=lab_spent,
                    current_val_evals_used=current_val_evals,
                    old_policy_sha256=old_sha,
                    new_policy_sha256=old_sha,
                    reason=reason.strip(),
                    ledger_seq=None,
                )

            new_policy = CampaignPolicy.model_validate(
                {
                    **policy.model_dump(mode="python"),
                    "max_compute_budget": new_budget,
                    "max_val_evals": new_evals,
                }
            )
            new_sha = new_policy.canonical_sha256()
            clean_reason = reason.strip() or "operator resume budget amendment"

            orig_policy_text = paths.policy_path.read_text(encoding="utf-8")
            orig_sha_text = paths.policy_sha256_path.read_text(encoding="utf-8")
            ledger = LedgerStore(paths, db, new_policy.feedback_mode)
            ledger.assert_mirror_paths_safe()
            event_payload = {
                "event": "budget_amended",
                "reason": clean_reason,
                "old_max_compute_budget": old_budget,
                "new_max_compute_budget": float(new_policy.max_compute_budget),
                "old_max_val_evals": old_evals,
                "new_max_val_evals": int(new_policy.max_val_evals),
                "compute_spent_at_amendment": round(lab_spent, 6),
                "val_evals_used_at_amendment": current_val_evals,
                "old_policy_sha256": old_sha,
                "new_policy_sha256": new_sha,
            }
            try:
                atomic_write_text(
                    paths.policy_path, new_policy.canonical_json() + "\n", mode=0o600
                )
                atomic_write_text(paths.policy_sha256_path, new_sha + "\n", mode=0o600)
                entry = ledger.append_event(
                    "event",
                    policy.lab_id,
                    event_payload,
                    isolation_tier=policy.isolation_tier,
                )
            except BaseException:
                with contextlib.suppress(OSError):
                    atomic_write_text(paths.policy_path, orig_policy_text, mode=0o600)
                    atomic_write_text(paths.policy_sha256_path, orig_sha_text, mode=0o600)
                raise

            # Record operator amendment in Zone 1 campaign.log (`0o600`) for live tailing.
            with contextlib.suppress(OSError):
                stamp = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
                log_line = (
                    f"[{stamp}] event: budget_amended "
                    f"compute={old_budget:.4g}->{new_policy.max_compute_budget:.4g} "
                    f"{policy.budget_unit} evals={old_evals}->{new_policy.max_val_evals} "
                    f"({clean_reason})\n"
                )
                LabDaemon._append_private_text(paths.lab_home / "campaign.log", log_line)

            return BudgetAmendmentResult(
                lab_id=policy.lab_id,
                amended=True,
                old_max_compute_budget=old_budget,
                new_max_compute_budget=float(new_policy.max_compute_budget),
                old_max_val_evals=old_evals,
                new_max_val_evals=int(new_policy.max_val_evals),
                current_compute_spent=lab_spent,
                current_val_evals_used=current_val_evals,
                old_policy_sha256=old_sha,
                new_policy_sha256=new_sha,
                reason=clean_reason,
                ledger_seq=entry.seq,
            )
        finally:
            db.close()
    finally:
        with contextlib.suppress(OSError):
            fcntl.flock(lock_fd, fcntl.LOCK_UN)
        with contextlib.suppress(OSError):
            os.close(lock_fd)


class CampaignSummary(BaseModel):
    """Structured outcome summary returned by `CampaignEngine.run_research`."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    lab_id: str = Field(min_length=1)
    adapter_name: str = Field(min_length=1)
    session_mode: SessionMode
    stop_reason: str = Field(min_length=1)
    episodes_run: int = Field(default=0, ge=0)
    total_turns: int = Field(default=0, ge=0)
    val_evals_used: int = Field(default=0, ge=0)
    compute_cost: float = Field(default=0.0, ge=0.0)
    api_cost_usd: float = Field(default=0.0, ge=0.0)
    best_eval_id: int | None = Field(default=None, ge=1)
    best_score: float | None = None
    primary_metric: str = Field(min_length=1)
    higher_is_better: bool = True
    head_commit: str | None = None
    elapsed_s: float = Field(default=0.0, ge=0.0)
    episode_results: list[SessionResult] = Field(default_factory=list)
    error: str | None = None


class _DaemonLabDB(LabDB):
    """`LabDB` specialization emitting live egress audit notifications to `LabDaemon`."""

    def __init__(
        self,
        db_path: Path,
        *,
        on_egress_audit: Callable[[EgressAuditRecord], None] | None = None,
    ) -> None:
        self._on_egress_audit = on_egress_audit
        super().__init__(db_path)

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
        saved = super().insert_egress_audit(
            record,
            domain=domain,
            allowed=allowed,
            reason=reason,
            method=method,
            port=port,
            profile=profile,
            resolved_ip=resolved_ip,
            bytes_sent=bytes_sent,
            bytes_recv=bytes_recv,
            timestamp=timestamp,
        )
        if self._on_egress_audit is not None:
            with contextlib.suppress(Exception):
                self._on_egress_audit(saved)
        return saved


class _DaemonGlobalLeaseDB(GlobalLeaseDB):
    """`GlobalLeaseDB` specialization emitting live lease transition events for this lab."""

    def __init__(
        self,
        db_path: Path,
        *,
        lab_id: str,
        on_lease_change: Callable[[LeaseRecord], None] | None = None,
        default_metadata: Mapping[str, Any] | None = None,
    ) -> None:
        self._target_lab_id = lab_id
        self._on_lease_change = on_lease_change
        self._default_metadata = dict(default_metadata) if default_metadata else {}
        super().__init__(db_path)

    def _notify(self, record: LeaseRecord) -> None:
        if self._on_lease_change is not None and record.lab_id == self._target_lab_id:
            with contextlib.suppress(Exception):
                self._on_lease_change(record)

    def insert_lease(
        self,
        lease: LeaseRecord,
        *,
        lab_budget_cap: float | None = None,
        global_budget_cap: float | None = None,
        max_concurrent_leases: int | None = None,
        ephemeral_eval_headroom: int = 0,
    ) -> LeaseRecord:
        if self._default_metadata and lease.lab_id == self._target_lab_id:
            merged_meta = dict(self._default_metadata)
            merged_meta.update(lease.metadata)
            lease = lease.model_copy(update={"metadata": merged_meta})
        saved = super().insert_lease(
            lease,
            lab_budget_cap=lab_budget_cap,
            global_budget_cap=global_budget_cap,
            max_concurrent_leases=max_concurrent_leases,
            ephemeral_eval_headroom=ephemeral_eval_headroom,
        )
        self._notify(saved)
        return saved

    def transition_lease(
        self,
        lease_id: str,
        new_state: LeaseState,
        *,
        worker_ref: Any = ...,
        gpu_shape: Any = ...,
        estimated_cost: Any = ...,
        burn_rate_per_hr: Any = ...,
        dataset_sha256: Any = ...,
        metadata_update: dict[str, Any] | None = None,
        created_at: Any = ...,
        terminated_at: Any = ...,
        last_activity_at: datetime | None = None,
    ) -> LeaseRecord:
        # Delegate only explicitly supplied optional keyword arguments to preserve sentinel logic.
        kwargs: dict[str, Any] = {}
        if worker_ref is not ...:
            kwargs["worker_ref"] = worker_ref
        if gpu_shape is not ...:
            kwargs["gpu_shape"] = gpu_shape
        if estimated_cost is not ...:
            kwargs["estimated_cost"] = estimated_cost
        if burn_rate_per_hr is not ...:
            kwargs["burn_rate_per_hr"] = burn_rate_per_hr
        if dataset_sha256 is not ...:
            kwargs["dataset_sha256"] = dataset_sha256
        if metadata_update is not None:
            kwargs["metadata_update"] = metadata_update
        if created_at is not ...:
            kwargs["created_at"] = created_at
        if terminated_at is not ...:
            kwargs["terminated_at"] = terminated_at
        if last_activity_at is not None:
            kwargs["last_activity_at"] = last_activity_at

        updated = super().transition_lease(lease_id, new_state, **kwargs)
        self._notify(updated)
        return updated


class _TrackedExecJob:
    """In-memory host record for a running or completed `weave exec` job."""

    def __init__(
        self,
        *,
        job_id: str,
        lease_id: str,
        backend: str,
        connector: ComputeConnector,
        handle: WorkerHandle,
        ref: JobRef,
        mirror_worker: CheckpointMirrorWorker | None,
        started_at: float,
        cmd: Sequence[str] = (),
        remote_ckpt_dir: str | None = None,
        resolved_downloads: Sequence[tuple[str, Path]] = (),
        local_sync_dir: Path | None = None,
        started_at_utc: datetime | None = None,
        branch_id: str | None = None,
        round_id: int | None = None,
        color_slot: int | None = None,
        worktree_dir: Path | None = None,
        ephemeral_local: bool = False,
        staging_dir: Path | None = None,
    ) -> None:
        self.job_id = job_id
        self.lease_id = lease_id
        self.backend = backend
        self.connector = connector
        self.handle = handle
        self.ref = ref
        self.mirror_worker = mirror_worker
        self.started_at = started_at
        self.cmd = tuple(cmd)
        self.remote_ckpt_dir = remote_ckpt_dir
        self.resolved_downloads = tuple(resolved_downloads)
        self.local_sync_dir = local_sync_dir
        self.started_at_utc = started_at_utc or datetime.now(UTC)
        self.branch_id = branch_id
        self.round_id = round_id
        self.color_slot = color_slot
        self.worktree_dir = worktree_dir
        self.ephemeral_local = ephemeral_local
        self.staging_dir = staging_dir
        self.detached = False
        self.live_telemetry_enabled = False
        self.telemetry_stop = threading.Event()
        self.telemetry_thread: threading.Thread | None = None
        self.telemetry_log_offset = 0
        self.cancelled = False
        self.finalizing = False
        self.finalized = False
        self.lock = threading.RLock()
        self.finalize_lock = threading.Lock()


def _validate_remote_posix_path(remote_path: str) -> str:
    if not isinstance(remote_path, str) or not remote_path.strip():
        raise PathContainmentError(f"Remote path must be non-empty: {remote_path!r}")
    if any(ch in remote_path for ch in ("\x00", "\n", "\r", "\\")):
        raise PathContainmentError(f"Illegal control character in remote path: {remote_path!r}")
    if ".." in PurePosixPath(remote_path).parts:
        raise PathContainmentError(f"Path traversal disallowed in remote path: {remote_path!r}")
    norm = posixpath.normpath(remote_path)
    if norm.startswith("//"):
        norm = "/" + norm.lstrip("/")
    if norm in {".", ".."} or norm.startswith("../"):
        raise PathContainmentError(f"Illegal normalized remote path: {remote_path!r}")
    return norm


def _is_remote_posix_contained(candidate: str, base: str) -> bool:
    clean_base = base.rstrip("/")
    if not clean_base:
        return False
    return candidate == clean_base or candidate.startswith(clean_base + "/")


def _resolve_remote_posix_against_workdir(raw_path: str, *, work_dir: str) -> str:
    """Resolve and confine remote paths strictly beneath `work_dir` (`handle.work_dir`)."""
    norm = _validate_remote_posix_path(raw_path)
    base = _validate_remote_posix_path(work_dir)
    if base == "/":
        raise PathContainmentError("Remote work_dir cannot be '/'")
    if norm == "/workspace":
        return base
    if norm.startswith("/workspace/"):
        rel = norm.removeprefix("/workspace/")
        resolved = _validate_remote_posix_path(posixpath.join(base, rel))
    elif norm.startswith("/"):
        resolved = norm
    else:
        resolved = _validate_remote_posix_path(posixpath.join(base, norm))
    if not _is_remote_posix_contained(resolved, base):
        raise PathContainmentError(
            f"Remote path {raw_path!r} (resolved {resolved!r}) escapes "
            f"remote work_dir {base!r}"
        )
    return resolved


def _call_stage_out(
    connector: ComputeConnector,
    handle: WorkerHandle,
    remote_src: str,
    local_dst: Path,
    *,
    anchor_root: Path | None = None,
) -> Any:
    """Invoke `connector.stage_out`, forwarding `anchor_root` when the connector accepts it."""
    if anchor_root is not None:
        with contextlib.suppress(TypeError, ValueError):
            sig = inspect.signature(connector.stage_out)
            if "anchor_root" in sig.parameters or any(
                p.kind == inspect.Parameter.VAR_KEYWORD
                for p in sig.parameters.values()
            ):
                return cast(Any, connector.stage_out)(
                    handle,
                    remote_src,
                    local_dst,
                    anchor_root=anchor_root,
                )
    return connector.stage_out(handle, remote_src, local_dst)


def _split_download_spec(raw_item: str) -> tuple[str, str | None]:
    """Parse `remote_path` or `remote_path:local_rel` download specification."""
    cleaned = raw_item.strip()
    if not cleaned:
        raise PathContainmentError(f"Download path must be non-empty: {raw_item!r}")
    if ":" in cleaned:
        remote_part, local_part = cleaned.split(":", 1)
        remote_clean = remote_part.strip()
        local_clean = local_part.strip()
        if not remote_clean or not local_clean or ":" in local_clean:
            raise PathContainmentError(
                f"Invalid download mapping {raw_item!r}; expected '<remote>:<local_rel>'"
            )
        return remote_clean, local_clean
    return cleaned, None


def _resolve_worktree_subpath(raw_path: str, worktree_dir: Path) -> Path:
    root = worktree_dir.expanduser().resolve()
    cleaned = raw_path.strip()
    if not cleaned or any(ch in cleaned for ch in ("\x00", "\n", "\r")):
        raise PathContainmentError(f"Invalid worktree path: {raw_path!r}")
    cand = Path(cleaned)
    if cand.is_absolute():
        if cleaned == "/workspace":
            return root
        if cleaned.startswith("/workspace/"):
            cand = Path(cleaned.removeprefix("/workspace/"))
        elif not cand.is_relative_to(root):
            raise PathContainmentError(f"Path {raw_path!r} escapes worktree {root}")
    lexical = Path(os.path.abspath(str(root / cand))) if not cand.is_absolute() else cand
    if not lexical.is_relative_to(root):
        raise PathContainmentError(f"Path {raw_path!r} escapes worktree {root}")
    cur = root
    for part in lexical.relative_to(root).parts:
        cur = cur / part
        if os.path.islink(cur):
            raise SymlinkViolationError(f"Symlink disallowed in worktree path: {cur}")
    resolved = assert_contained_within(lexical, root)
    if os.path.lexists(resolved):
        assert_no_symlinks(resolved)
    return resolved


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


def _write_all(fd: int, data: bytes) -> None:
    """Write all bytes in `data` to `fd`, retrying short writes."""
    view = memoryview(data)
    written = 0
    while written < len(view):
        n = os.write(fd, view[written:])
        if n <= 0:
            raise OSError("Short/zero write on file descriptor")
        written += n


def _trim_partial_leading_line(data: bytes) -> bytes:
    """Drop a partial leading line (or leading UTF-8 continuation bytes) after slicing."""
    if not data:
        return b""
    idx = data.find(b"\n")
    if idx != -1:
        return data[idx + 1 :]
    pos = 0
    n = len(data)
    while pos < n and (data[pos] & 0xC0) == 0x80:
        pos += 1
    return data[pos:]


def _build_remote_checkpoint_probe(
    connector: ComputeConnector,
    handle: WorkerHandle,
    remote_ckpt_dir: str,
) -> Callable[[], Any]:
    probe_fn = getattr(connector, "probe_remote_checkpoints", None)
    if callable(probe_fn):
        return lambda: probe_fn(handle, remote_ckpt_dir)

    def _fallback_probe() -> Any:
        work_dir = Path(handle.work_dir)
        candidate = (
            Path(remote_ckpt_dir)
            if remote_ckpt_dir.startswith("/") and work_dir.is_dir()
            else work_dir / remote_ckpt_dir
        )
        if candidate.is_dir():
            return probe_checkpoint_directory(candidate)
        return None

    return _fallback_probe


def _sync_regular_file_nofollow(src: Path, dst: Path, *, mode: int = 0o444) -> None:
    """Stream-copy `src` to `dst` with `O_NOFOLLOW`, skipping unchanged `(size, mtime_ns)`."""
    if os.path.islink(src):
        raise SymlinkViolationError(f"Symlink disallowed in public_val_inputs source: {src}")
    if os.path.islink(dst):
        raise SymlinkViolationError(f"Symlink disallowed in public_val_inputs: {dst}")

    try:
        fd = os.open(src, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise SymlinkViolationError(f"Symlink disallowed on open: {src}") from exc
        if exc.errno == errno.ENXIO:
            raise PathContainmentError(f"Non-regular file disallowed: {src}") from exc
        raise

    try:
        src_st = os.fstat(fd)
        if not stat.S_ISREG(src_st.st_mode):
            raise PathContainmentError(f"Non-regular file disallowed: {src}")

        if os.path.lexists(dst):
            if os.path.islink(dst):
                raise SymlinkViolationError(f"Symlink disallowed in public_val_inputs: {dst}")
            dst_st = os.lstat(dst)
            if (
                stat.S_ISREG(dst_st.st_mode)
                and dst_st.st_size == src_st.st_size
                and dst_st.st_mtime_ns == src_st.st_mtime_ns
            ):
                os.chmod(dst, mode)
                return

        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="wb",
                dir=dst.parent,
                prefix=f".{dst.name}.",
                suffix=".tmp",
                delete=False,
            ) as fh:
                tmp_path = Path(fh.name)
                while chunk := os.read(fd, 1024 * 1024):
                    fh.write(chunk)
                fh.flush()
                os.fsync(fh.fileno())
            os.utime(tmp_path, ns=(src_st.st_atime_ns, src_st.st_mtime_ns))
            os.chmod(tmp_path, mode)
            os.replace(tmp_path, dst)
            tmp_path = None
        finally:
            if tmp_path is not None and tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
    finally:
        os.close(fd)


def _mirror_dir_nofollow(src_root: Path, dst_root: Path, *, file_mode: int = 0o444) -> None:
    """Mirror `src_root` into `dst_root` via `O_NOFOLLOW` streaming copy, pruning stale entries."""
    assert_no_symlinks(src_root)
    if not src_root.is_dir():
        raise PathContainmentError(f"Expected directory to mirror: {src_root}")
    if os.path.islink(dst_root):
        raise SymlinkViolationError(f"Symlink disallowed in public_val_inputs: {dst_root}")
    dst_root.mkdir(parents=True, exist_ok=True)
    os.chmod(dst_root, 0o755)

    expected_dirs: set[Path] = set()
    expected_files: set[Path] = set()

    for dirpath, dirnames, filenames in os.walk(src_root, followlinks=False):
        cur_src = Path(dirpath)
        rel_dir = cur_src.relative_to(src_root)
        dirnames.sort()
        for dname in dirnames:
            cand_dir = cur_src / dname
            if os.path.islink(cand_dir):
                raise SymlinkViolationError(f"Symlink disallowed in val_inputs bundle: {cand_dir}")
            rel_sub = rel_dir / dname if rel_dir != Path(".") else Path(dname)
            expected_dirs.add(rel_sub)
            target_sub = dst_root / rel_sub
            if os.path.islink(target_sub):
                raise SymlinkViolationError(
                    f"Symlink disallowed in public_val_inputs: {target_sub}"
                )
            if target_sub.exists() and not target_sub.is_dir():
                target_sub.unlink()
            target_sub.mkdir(parents=True, exist_ok=True)
            os.chmod(target_sub, 0o755)

        for fname in sorted(filenames):
            sfile = cur_src / fname
            if os.path.islink(sfile):
                raise SymlinkViolationError(f"Symlink disallowed in val_inputs bundle: {sfile}")
            rel_file = rel_dir / fname if rel_dir != Path(".") else Path(fname)
            expected_files.add(rel_file)
            _sync_regular_file_nofollow(sfile, dst_root / rel_file, mode=file_mode)

    for dirpath, dirnames, filenames in os.walk(dst_root, topdown=False, followlinks=False):
        cur_dst = Path(dirpath)
        rel_dir = cur_dst.relative_to(dst_root)
        for fname in filenames:
            cand_file = cur_dst / fname
            if os.path.islink(cand_file):
                raise SymlinkViolationError(
                    f"Symlink disallowed in public_val_inputs: {cand_file}"
                )
            rel_file = rel_dir / fname if rel_dir != Path(".") else Path(fname)
            if rel_file not in expected_files:
                cand_file.unlink()
        for dname in dirnames:
            cand_dir = cur_dst / dname
            if os.path.islink(cand_dir):
                raise SymlinkViolationError(f"Symlink disallowed in public_val_inputs: {cand_dir}")
            rel_sub = rel_dir / dname if rel_dir != Path(".") else Path(dname)
            if rel_sub not in expected_dirs:
                cand_dir.rmdir()


@dataclass
class _SessionTelemetryState:
    """Thread-safe mutable telemetry counters for a single-branch or branch-scoped session."""

    turn_count: int = 0
    context_tokens: int = 0
    context_window: int | None = None
    tokens_in: int = 0
    tokens_cached: int = 0
    tokens_out: int = 0
    api_cost_usd: float = 0.0
    max_turns: int | None = None


class LabDaemon(PortfolioBrokerHandler):
    """Trusted Zone 1 host daemon managing persistence, UDS servers, leases, and grading."""

    def __init__(
        self,
        paths: LabPaths,
        *,
        connectors: Mapping[str, ComputeConnector] | None = None,
        sandbox: SandboxBackend | None = None,
        sandbox_sif: Path | None = None,
        task: TaskSpec | None = None,
        llm_relay_config: Mapping[str, Any] | None = None,
        predict_timeout_s: float = 1800.0,
        scorer_timeout_s: float | None = None,
        n_bootstrap_resamples: int = 5000,
        seed: int = 42,
        exec_poll_interval_s: float = 0.05,
        live_log_poll_interval_s: float | None = None,
        acquire_retries: int | None = None,
        acquire_interval_s: float | None = None,
        _preacquired_lock_path: Path | None = None,
    ) -> None:
        self.paths = paths
        self._explicit_connectors = dict(connectors) if connectors is not None else None
        self._explicit_sandbox = sandbox
        self._sandbox_sif = sandbox_sif
        self._explicit_task = task
        self._llm_relay_config = dict(llm_relay_config) if llm_relay_config is not None else None
        self._predict_timeout_s = float(predict_timeout_s)
        self._scorer_timeout_s = _validate_optional_timeout(
            scorer_timeout_s, name="scorer_timeout_s"
        )
        self._n_bootstrap_resamples = int(n_bootstrap_resamples)
        self._seed = int(seed)
        self._exec_poll_interval_s = float(exec_poll_interval_s)
        self._live_log_poll_interval_s = live_log_poll_interval_s
        self._acquire_retries = acquire_retries
        self._acquire_interval_s = acquire_interval_s
        self._preacquired_lock_path: Path | None = (
            _preacquired_lock_path.expanduser().resolve()
            if _preacquired_lock_path is not None
            else None
        )

        self._lock = threading.RLock()
        self._policy_amend_lock = threading.RLock()
        self._ro_docs_lock = threading.Lock()
        self._jobs_lock = threading.Lock()
        self._log_lock = threading.Lock()
        self._decide_lock = threading.Lock()
        self._adapters_lock = threading.RLock()
        self._telemetry_lock = threading.Lock()
        self._waits_lock = threading.Lock()
        self._running = False
        self._started_at: float | None = None
        self._baseline_started_at: float | None = None
        self._baseline_budget_s: float | None = None

        self._policy: CampaignPolicy | None = None
        self._policy_sha256: str | None = None
        self._db: _DaemonLabDB | None = None
        self._global_db: _DaemonGlobalLeaseDB | None = None
        self._ledger: LedgerStore | None = None
        self._workspace: WorkspaceManager | None = None
        self._task: TaskSpec | None = None
        self._sandbox: SandboxBackend | None = None
        self._connectors: dict[str, ComputeConnector] = {}
        self._lease_manager: LeaseManager | None = None
        self._grader: BlindedGrader | None = None

        self._control_server: LabControlServer | None = None
        self._egress_proxy: HostEgressProxy | None = None
        self._llm_relay: HostLlmRelay | None = None
        self._broker_server: LabBrokerServer | None = None
        self._daemon_lock_fd: int | None = None
        self._broker_token: str = secrets.token_urlsafe(32)

        self._jobs: dict[str, _TrackedExecJob] = {}
        self._wait_stops: dict[str, threading.Event] = {}
        self._wait_owners: dict[str, tuple[str, str | None, str]] = {}
        self._active_waits: dict[str, tuple[str | None, CapacityWaitStatus]] = {}
        self._stop_requested = False
        self._stop_reason: str | None = None
        self._agent_stop_requested = False
        self._stop_event = threading.Event()
        self._integrity_error: Exception | None = None

        self._active_phase: PhaseMode | None = None
        self._active_session_mode: SessionMode | None = None
        self._active_episode_id: int | None = None
        self._active_adapter: AgentAdapter | None = None
        self._active_adapters: dict[str, AgentAdapter] = {}
        self._active_adapters_snapshot: tuple[AgentAdapter, ...] = ()
        self._active_tiers: dict[str, IsolationTier] = {}
        self._active_session_modes: dict[str, SessionMode] = {}
        self._active_isolation_tier: IsolationTier | None = None
        self._allowed_backends_override: tuple[str, ...] | None = None
        self._egress_profile_override: EgressProfile | None = None
        self._baseline_max_evals_override: int | None = None
        self._max_parallel_branches_override: int | None = None
        self._active_round_id: int | None = None
        self._branch_stop_flags: dict[str, threading.Event] = {}
        self._branch_round_base_cost: dict[str, float] = {}
        self._branch_budget_locks: dict[str, threading.Lock] = {}
        self._portfolio: PortfolioOrchestrator | None = None

        self._session_turn_count = 0
        self._session_context_tokens = 0
        self._session_context_window: int | None = None
        self._session_tokens_in = 0
        self._session_tokens_cached = 0
        self._session_tokens_out = 0
        self._session_api_cost_usd = 0.0
        self._session_max_turns: int | None = None
        self._branch_telemetry: dict[str, _SessionTelemetryState] = {}

        self._prev_sigint: Any = None
        self._prev_sigterm: Any = None
        self._prev_sighup: Any = None
        self._signals_installed = False

    # ------------------------------------------------------------------
    # Properties & paths
    # ------------------------------------------------------------------

    @property
    def is_running(self) -> bool:
        """Return True while the daemon's Zone 1 services are active."""
        return self._running

    @property
    def broker_sock(self) -> Path:
        return self.paths.run_dir / "broker.sock"

    @property
    def egress_sock(self) -> Path:
        return self.paths.run_dir / "egress.sock"

    @property
    def control_sock(self) -> Path:
        return self.paths.run_dir / "control.sock"

    @property
    def daemon_lock_path(self) -> Path:
        return self.paths.run_dir / "daemon.lock"

    @property
    def llm_relay_sock(self) -> Path | None:
        if self._llm_relay is not None and self._llm_relay.is_running:
            return self.paths.run_dir / "llm_relay.sock"
        return None

    @property
    def broker_token(self) -> str:
        return self._broker_token

    @property
    def stop_requested(self) -> bool:
        return self._stop_requested

    @property
    def stop_reason(self) -> str | None:
        return self._stop_reason

    @property
    def agent_stop_requested(self) -> bool:
        return self._agent_stop_requested

    @property
    def policy(self) -> CampaignPolicy:
        with self._policy_amend_lock:
            if self._policy is None:
                self._policy = self._load_and_verify_disk_policy()
            return self._policy

    @property
    def db(self) -> LabDB:
        if self._db is None:
            raise RuntimeError("LabDaemon has not been started")
        return self._db

    @property
    def global_db(self) -> GlobalLeaseDB:
        if self._global_db is None:
            raise RuntimeError("LabDaemon has not been started")
        return self._global_db

    @property
    def ledger(self) -> LedgerStore:
        if self._ledger is None:
            raise RuntimeError("LabDaemon has not been started")
        return self._ledger

    @property
    def workspace(self) -> WorkspaceManager:
        if self._workspace is None:
            raise RuntimeError("LabDaemon has not been started")
        return self._workspace

    @property
    def task(self) -> TaskSpec:
        if self._task is None:
            raise RuntimeError("LabDaemon has not been started")
        return self._task

    @property
    def sandbox(self) -> SandboxBackend:
        if self._sandbox is None:
            raise RuntimeError("LabDaemon has not been started")
        return self._sandbox

    @property
    def lease_manager(self) -> LeaseManager:
        if self._lease_manager is None:
            raise RuntimeError("LabDaemon has not been started")
        return self._lease_manager

    @property
    def grader(self) -> BlindedGrader:
        if self._grader is None:
            raise RuntimeError("LabDaemon has not been started")
        return self._grader

    @property
    def effective_egress_profile(self) -> EgressProfile:
        if self._egress_profile_override is not None:
            return self._egress_profile_override
        return self.policy.egress_profile

    def _effective_allowed_backends(self) -> tuple[str, ...]:
        if self._allowed_backends_override is not None:
            return self._allowed_backends_override
        return tuple(self.policy.allowed_backends)

    def _effective_baseline_max_evals(self) -> int:
        if self._baseline_max_evals_override is not None:
            return min(self._baseline_max_evals_override, self.policy.baseline_max_evals)
        return self.policy.baseline_max_evals

    def _current_isolation_tier(
        self,
        *,
        branch_id: str | None = None,
        adapter_key: str | None = None,
    ) -> IsolationTier:
        with self._adapters_lock:
            if adapter_key is not None and adapter_key in self._active_tiers:
                return self._active_tiers[adapter_key]
            if branch_id is not None:
                b_tier = self._active_tiers.get(f"branch:{branch_id}")
                if b_tier is not None:
                    return b_tier
            primary_tier = self._active_tiers.get("primary")
            if primary_tier is not None:
                return primary_tier
            if self._active_isolation_tier is not None:
                return self._active_isolation_tier
            if branch_id is None and "coordinator" in self._active_tiers:
                return self._active_tiers["coordinator"]
        return self.policy.isolation_tier

    def effective_max_parallel_branches(self) -> int:
        """Return effective concurrent branch cap clamped to `1..portfolio_branches`."""
        policy = self.policy
        if policy.exploration_mode != ExplorationMode.PORTFOLIO:
            return 1
        raw = (
            self._max_parallel_branches_override
            if self._max_parallel_branches_override is not None
            else policy.max_parallel_branches
        )
        return max(1, min(int(raw), max(1, int(policy.portfolio_branches))))

    def register_active_adapter(
        self,
        key: str,
        adapter: AgentAdapter,
        *,
        session_mode: SessionMode | None = None,
    ) -> None:
        """Register an active agent adapter (single, coordinator, or branch) for clean stop."""
        with self._adapters_lock:
            self._active_adapters[key] = adapter
            self._active_tiers[key] = adapter.capabilities.isolation_tier
            if session_mode is not None:
                self._active_session_modes[key] = session_mode
            self._active_adapters_snapshot = tuple(self._active_adapters.values())

    def unregister_active_adapter(
        self, key: str, adapter: AgentAdapter | None = None
    ) -> None:
        """Unregister a finished agent adapter."""
        with self._adapters_lock:
            existing = self._active_adapters.get(key)
            if existing is not None and (adapter is None or existing is adapter):
                self._active_adapters.pop(key, None)
                self._active_tiers.pop(key, None)
                self._active_session_modes.pop(key, None)
            self._active_adapters_snapshot = tuple(self._active_adapters.values())

    def request_branch_stop(self, branch_id: str) -> None:
        """Mark only `branch_id` as stopped for its current round without stopping siblings."""
        with self._lock:
            flag = self._branch_stop_flags.get(branch_id)
            if flag is None:
                flag = threading.Event()
                self._branch_stop_flags[branch_id] = flag
            flag.set()
        with self._adapters_lock:
            branch_adapter = self._active_adapters.get(f"branch:{branch_id}")
        if branch_adapter is not None:
            with contextlib.suppress(Exception):
                branch_adapter.interrupt()

    def clear_branch_stop(self, branch_id: str) -> None:
        """Clear any prior round stop flag for `branch_id` before starting a new round."""
        with self._lock:
            flag = self._branch_stop_flags.get(branch_id)
            if flag is not None:
                flag.clear()

    def is_branch_stop_requested(self, branch_id: str) -> bool:
        """Return True if `branch_id` requested stop or was pruned during its current round."""
        with self._lock:
            flag = self._branch_stop_flags.get(branch_id)
            return flag.is_set() if flag is not None else False

    def _set_branch_round_base_cost(self, branch_id: str, base_cost: float) -> None:
        with self._lock:
            self._branch_round_base_cost[branch_id] = float(base_cost)

    def _clear_branch_round_base_cost(self, branch_id: str) -> None:
        with self._lock:
            self._branch_round_base_cost.pop(branch_id, None)

    def _branch_total_cost(self, branch_id: str) -> float:
        """Return cumulative unleased eval cost plus settled & live lease cost for `branch_id`."""
        eval_cost = float(self._db.branch_eval_cost(branch_id)) if self._db is not None else 0.0
        lease_cost = (
            float(self._lease_manager.branch_lease_cost(branch_id))
            if self._lease_manager is not None
            else 0.0
        )
        return eval_cost + lease_cost

    def _branch_budget_lock_for(self, branch_id: str) -> threading.Lock:
        with self._lock:
            lock = self._branch_budget_locks.get(branch_id)
            if lock is None:
                lock = threading.Lock()
                self._branch_budget_locks[branch_id] = lock
            return lock

    def _branch_round_live_cost(
        self, branch_id: str, alloc: RoundAllocation | None
    ) -> float:
        """Return current round compute cost for `branch_id` including live lease accrual."""
        with self._lock:
            base_cost = self._branch_round_base_cost.get(branch_id)
        recorded_round = float(alloc.cost_spent) if alloc is not None else 0.0
        live_total = self._branch_total_cost(branch_id)
        if base_cost is not None:
            return max(recorded_round, live_total - base_cost)
        prior_rounds_cost = 0.0
        if self._db is not None:
            for item in self._db.list_round_allocations(branch_id=branch_id):
                if alloc is None or item.round_id < alloc.round_id:
                    prior_rounds_cost += float(item.cost_spent)
        return max(recorded_round, live_total - prior_rounds_cost)

    def _branch_round_committed_cost(
        self,
        branch_id: str,
        alloc: RoundAllocation | None,
        *,
        backend: str | None = None,
        allow_warm_reuse: bool = False,
    ) -> float:
        """Return current round committed compute cost for `branch_id` including reserved leases.

        When `allow_warm_reuse=True` for `backend`, excludes only unspent reserved headroom on
        the replaceable/reusable warm lease for `(backend, branch_id)` while preserving its
        accrued cost and all other backends' reserved `max_budget` ceilings.
        """
        round_live = self._branch_round_live_cost(branch_id, alloc)
        if self._global_db is None:
            return round_live

        eval_cost = float(self._db.branch_eval_cost(branch_id)) if self._db is not None else 0.0
        total_committed = eval_cost + float(
            self._global_db.branch_committed_budget(self.policy.lab_id, branch_id)
        )

        if allow_warm_reuse and backend is not None and backend != "local":
            live_same = self._global_db.list_leases(
                lab_id=self.policy.lab_id,
                states=(LeaseState.ACTIVE, LeaseState.IDLE),
                backend=backend,
                branch_id=branch_id,
            )
            now = datetime.now(UTC)
            reducible = 0.0
            for lease in live_same:
                reserved = max(float(lease.max_budget), float(lease.estimated_cost))
                created_utc = (
                    lease.created_at.replace(tzinfo=UTC)
                    if lease.created_at.tzinfo is None
                    else lease.created_at.astimezone(UTC)
                )
                elapsed_s = max(0.0, (now - created_utc).total_seconds())
                if lease.hard_ttl_s > 0:
                    elapsed_s = min(elapsed_s, float(lease.hard_ttl_s))
                live_cost = max(
                    float(lease.estimated_cost),
                    (elapsed_s / 3600.0) * float(lease.burn_rate_per_hr),
                )
                reducible += max(0.0, reserved - live_cost)
            total_committed = max(0.0, total_committed - reducible)

        with self._lock:
            base_cost = self._branch_round_base_cost.get(branch_id)
        recorded_round = float(alloc.cost_spent) if alloc is not None else 0.0
        if base_cost is not None:
            return max(round_live, recorded_round, total_committed - base_cost)
        prior_rounds_cost = 0.0
        if self._db is not None:
            for item in self._db.list_round_allocations(branch_id=branch_id):
                if alloc is None or item.round_id < alloc.round_id:
                    prior_rounds_cost += float(item.cost_spent)
        return max(round_live, recorded_round, total_committed - prior_rounds_cost)

    def _resolve_request_auth(
        self, params: Mapping[str, Any] | None = None
    ) -> BrokerTokenContext:
        """Resolve Zone 1 authenticated token scope, rejecting sibling `branch_id` spoofing."""
        auth_ctx = get_current_broker_auth()
        if auth_ctx is None:
            auth_ctx = BrokerTokenContext(role="single")
        if auth_ctx.role == "branch" and params is not None and "branch_id" in params:
            supplied = params.get("branch_id")
            if supplied is not None and str(supplied).strip() != auth_ctx.branch_id:
                raise PermissionError(
                    f"Cannot spoof sibling branch_id {supplied!r} "
                    f"(authenticated as branch {auth_ctx.branch_id!r})"
                )
        return auth_ctx

    def _resolve_branch_allocation(self, branch_id: str) -> RoundAllocation | None:
        if self._db is None:
            return None
        allocs = self._db.list_round_allocations(branch_id=branch_id)
        if not allocs:
            return None
        active_rid = self._active_round_id
        if active_rid is not None:
            for alloc in allocs:
                if alloc.round_id == active_rid:
                    return alloc
        return allocs[-1]

    def _require_active_branch_scope(
        self, branch_id: str
    ) -> tuple[BranchRecord, RoundAllocation | None, int | None]:
        """Validate that `branch_id` exists and is eligible (never PRUNED/FAILED/COMPLETE)."""
        branch = self.db.get_branch(branch_id)
        if branch is None:
            raise PermissionError(f"Unknown portfolio branch: {branch_id!r}")
        if branch.state == BranchState.PRUNED:
            raise PermissionError(
                f"Branch {branch_id!r} has been pruned and cannot perform operations"
            )
        if branch.state in {
            BranchState.FAILED,
            BranchState.ROUND_COMPLETE,
            BranchState.COMPLETED,
        }:
            raise PermissionError(
                f"Branch {branch_id!r} is in inactive state {branch.state.value!r}"
            )
        alloc = self._resolve_branch_allocation(branch_id)
        if alloc is not None and alloc.status == "pruned":
            raise PermissionError(f"Branch {branch_id!r} round allocation has been pruned")
        active_round_id = (
            alloc.round_id
            if alloc is not None
            else (
                self._active_round_id
                if self._active_round_id is not None
                else branch.created_round
            )
        )
        return branch, alloc, active_round_id

    # ------------------------------------------------------------------
    # Integrity verification (Policy SHA-256 + Hash-Chained Ledger)
    # ------------------------------------------------------------------

    def _load_and_verify_disk_policy(self) -> CampaignPolicy:
        with self._policy_amend_lock:
            pol_path = self.paths.policy_path
            sha_path = self.paths.policy_sha256_path
            if os.path.islink(pol_path) or os.path.islink(sha_path):
                raise PolicyIntegrityError(
                    "Host policy.json or policy.sha256 cannot be a symlink"
                )
            if not pol_path.is_file() or not sha_path.is_file():
                raise PolicyIntegrityError(
                    f"Missing host policy anchor: policy.json={pol_path.is_file()}, "
                    f"policy.sha256={sha_path.is_file()}"
                )
            sha_tokens = sha_path.read_text(encoding="utf-8").strip().split()
            if not sha_tokens:
                raise PolicyIntegrityError("Empty host policy.sha256 file")
            expected_sha = sha_tokens[0]
            try:
                disk_policy = CampaignPolicy.model_validate_json(
                    pol_path.read_text(encoding="utf-8")
                )
            except Exception as exc:
                raise PolicyIntegrityError(f"Malformed host policy.json: {exc}") from exc
            disk_sha = disk_policy.canonical_sha256()
            if disk_sha != expected_sha:
                raise PolicyIntegrityError(
                    f"Host policy.json SHA-256 mismatch: disk={disk_sha} != anchor={expected_sha}"
                )
            if self._policy_sha256 is not None and disk_sha != self._policy_sha256:
                raise PolicyIntegrityError(
                    "Host policy.json mutated after LabDaemon startup"
                )
            return disk_policy

    def verify_integrity(self) -> CampaignPolicy:
        """Fail closed if host `policy.json`/`policy.sha256` or ledger chains are corrupted."""
        disk_policy = self._load_and_verify_disk_policy()
        if self._ledger is not None:
            with self._ledger._lock:
                ok, count, err = self._ledger.verify_chain(
                    None,
                    expected_lab_id=disk_policy.lab_id,
                )
                if not ok:
                    raise ValueError(
                        f"Corrupted host ledger {self.paths.ledger_path} "
                        f"(verified={count}): {err}"
                    )
                db_has_records = self._ledger._db_has_ledgered_records()
                if disk_policy.feedback_mode in (
                    FeedbackMode.LADDER,
                    FeedbackMode.THRESHOLDOUT,
                ) and (
                    self.paths.sanitized_ledger_path.exists()
                    or os.path.islink(self.paths.sanitized_ledger_path)
                    or db_has_records
                    or count > 0
                ):
                    ok_san, count_san, err_san = self._ledger.verify_chain(
                        self.paths.sanitized_ledger_path,
                        expected_lab_id=disk_policy.lab_id,
                    )
                    if not ok_san:
                        raise ValueError(
                            f"Corrupted sanitized ledger {self.paths.sanitized_ledger_path} "
                            f"(verified={count_san}): {err_san}"
                        )
                    parity_err = self._ledger.verify_sanitized_parity()
                    if parity_err is not None:
                        raise ValueError(
                            f"Corrupted sanitized ledger {self.paths.sanitized_ledger_path}: "
                            f"{parity_err}"
                        )
        return disk_policy

    def _set_integrity_error(self, exc: Exception) -> None:
        with self._lock:
            if self._integrity_error is None:
                self._integrity_error = exc

    def pop_integrity_error(self) -> Exception | None:
        with self._lock:
            err = self._integrity_error
            self._integrity_error = None
            return err

    # ------------------------------------------------------------------
    # Lifecycle (start / stop / signals / context manager)
    # ------------------------------------------------------------------

    def _build_connectors(self, policy: CampaignPolicy) -> dict[str, ComputeConnector]:
        connectors: dict[str, ComputeConnector] = (
            dict(self._explicit_connectors) if self._explicit_connectors is not None else {}
        )
        requested_backends = set(policy.allowed_backends) | {"local"}
        for name in sorted(requested_backends):
            if name in connectors:
                if self._acquire_retries is not None or self._acquire_interval_s is not None:
                    cfg_acq = getattr(connectors[name], "configure_acquisition", None)
                    if callable(cfg_acq):
                        cfg_acq(
                            acquire_retries=self._acquire_retries,
                            acquire_interval_s=self._acquire_interval_s,
                        )
                continue
            if name == "local":
                local_egress = (
                    None
                    if policy.egress_profile == EgressProfile.OFFLINE
                    else self.egress_sock
                )
                connectors["local"] = get_connector(
                    "local",
                    self._sandbox,
                    state_root=self.paths.scratch_dir / "local_connector",
                    default_work_dir=self.paths.worktree_dir,
                    egress_sock=local_egress,
                    scratch_dir=self.paths.scratch_dir / "local_sandbox",
                )
            elif name == "local_gpu":
                local_egress = (
                    None
                    if policy.egress_profile == EgressProfile.OFFLINE
                    else self.egress_sock
                )
                connectors["local_gpu"] = get_connector(
                    "local_gpu",
                    self._sandbox,
                    egress_sock=local_egress,
                    scratch_dir=self.paths.scratch_dir / "local_gpu_sandbox",
                    checkpoint_sync_interval_s=float(policy.checkpoint_sync_interval_s),
                    checkpoint_mirror_keep_last=int(policy.checkpoint_mirror_keep_last),
                )
            else:
                conn = get_connector(name, policy=policy)
                cfg_acq = getattr(conn, "configure_acquisition", None)
                if callable(cfg_acq) and (
                    self._acquire_retries is not None or self._acquire_interval_s is not None
                ):
                    cfg_acq(
                        acquire_retries=self._acquire_retries,
                        acquire_interval_s=self._acquire_interval_s,
                    )
                cfg_cb = getattr(conn, "configure_callbacks", None)
                if callable(cfg_cb):
                    cfg_cb(
                        on_budget_trip=lambda reason, b=name: self.request_stop(
                            reason=f"{b}_budget_tripped:{reason}"
                        ),
                        prior_spend_fn=self._prior_lab_compute_spent,
                    )
                connectors[name] = conn
        return connectors

    def _install_signal_handlers(self) -> None:
        if self._signals_installed or threading.current_thread() is not threading.main_thread():
            return

        def _handle_signal(signum: int, _frame: Any) -> None:
            try:
                sig_name = signal.Signals(signum).name.lower()
            except ValueError:
                sig_name = f"sig_{signum}"
            self._stop_requested = True
            self._stop_reason = f"signal:{sig_name}"
            self._stop_event.set()
            lm = self._lease_manager
            if lm is not None:
                lm._acquire_stop_event.set()
            # Interrupt any active external CLI child immediately (non-blocking killpg) so
            # start_new_session=True children never survive parent SIGTERM/SIGHUP.
            seen_ids: set[int] = set()
            adapter = self._active_adapter
            if adapter is not None:
                seen_ids.add(id(adapter))
                with contextlib.suppress(Exception):
                    adapter.interrupt()
            for active_adp in self._active_adapters_snapshot:
                if id(active_adp) not in seen_ids:
                    seen_ids.add(id(active_adp))
                    with contextlib.suppress(Exception):
                        active_adp.interrupt()
            # Run connector/adapter teardown off the signal stack to avoid reentrant lock deadlock.
            threading.Thread(
                target=self._teardown_active_workers_on_stop,
                name=f"weave-sigstop-{sig_name}",
                daemon=True,
            ).start()

        self._prev_sigint = signal.getsignal(signal.SIGINT)
        self._prev_sigterm = signal.getsignal(signal.SIGTERM)
        self._prev_sighup = (
            signal.getsignal(signal.SIGHUP) if hasattr(signal, "SIGHUP") else None
        )
        signal.signal(signal.SIGINT, _handle_signal)
        signal.signal(signal.SIGTERM, _handle_signal)
        if hasattr(signal, "SIGHUP"):
            signal.signal(signal.SIGHUP, _handle_signal)
        self._signals_installed = True

    def _restore_signal_handlers(self) -> None:
        if not self._signals_installed or threading.current_thread() is not threading.main_thread():
            return
        if self._prev_sigint is not None:
            signal.signal(signal.SIGINT, self._prev_sigint)
        if self._prev_sigterm is not None:
            signal.signal(signal.SIGTERM, self._prev_sigterm)
        if getattr(self, "_prev_sighup", None) is not None and hasattr(signal, "SIGHUP"):
            signal.signal(signal.SIGHUP, self._prev_sighup)
        self._prev_sigint = None
        self._prev_sigterm = None
        self._prev_sighup = None
        self._signals_installed = False

    def start(self) -> LabDaemon:
        """Verify policy & ledger integrity and launch all Zone 1 daemon services."""
        with self._lock:
            if self._running:
                self.verify_integrity()
                return self

            self.paths.ensure_dirs(create_worktree=False)
            lock_already_held = (
                self._preacquired_lock_path is not None
                and self.daemon_lock_path.expanduser().resolve() == self._preacquired_lock_path
            )
            if lock_already_held:
                if _probe_control_sock_active(self.control_sock):
                    raise RuntimeError(
                        f"Another LabDaemon is already active on {self.control_sock}"
                    )
                self._daemon_lock_fd = None
            else:
                lock_fd = _acquire_daemon_lock(self.daemon_lock_path)
                if _probe_control_sock_active(self.control_sock):
                    with contextlib.suppress(OSError):
                        fcntl.flock(lock_fd, fcntl.LOCK_UN)
                    with contextlib.suppress(OSError):
                        os.close(lock_fd)
                    raise RuntimeError(
                        f"Another LabDaemon is already active on {self.control_sock}"
                    )
                self._daemon_lock_fd = lock_fd

            try:
                self._stop_requested = False
                self._stop_reason = None
                self._agent_stop_requested = False
                self._stop_event.clear()
                with self._waits_lock:
                    self._wait_stops.clear()
                    self._wait_owners.clear()
                    self._active_waits.clear()
                    self._unlink_capacity_wait_file()
                self._integrity_error = None
                self._branch_stop_flags.clear()
                self._branch_round_base_cost.clear()
                self._branch_budget_locks.clear()
                with self._telemetry_lock:
                    self._session_turn_count = 0
                    self._session_context_tokens = 0
                    self._session_context_window = None
                    self._session_tokens_in = 0
                    self._session_tokens_cached = 0
                    self._session_tokens_out = 0
                    self._session_api_cost_usd = 0.0
                    self._session_max_turns = None
                    self._branch_telemetry.clear()
                with self._adapters_lock:
                    self._active_adapters.clear()
                    self._active_adapters_snapshot = ()
                self._broker_token = secrets.token_urlsafe(32)

                policy = self._load_and_verify_disk_policy()
                self._policy = policy
                self._policy_sha256 = policy.canonical_sha256()

                self._db = _DaemonLabDB(
                    self.paths.db_path,
                    on_egress_audit=self._on_egress_audit_event,
                )
                self._global_db = _DaemonGlobalLeaseDB(
                    self.paths.global_leases_db,
                    lab_id=policy.lab_id,
                    on_lease_change=self._on_lease_change_event,
                    default_metadata={
                        "control_sock": str(self.control_sock),
                        "lab_home": str(self.paths.lab_home),
                    },
                )
                self._ledger = LedgerStore(self.paths, self._db, policy.feedback_mode)
                self.verify_integrity()
                self._ledger.refresh_ro_mirror()

                self._workspace = WorkspaceManager(
                    self.paths,
                    lab_id=policy.lab_id,
                    db=self._db,
                )
                self._task = (
                    self._explicit_task
                    if self._explicit_task is not None
                    else get_task(policy.task_name)
                )
                sif_path = self._sandbox_sif
                if sif_path is None:
                    env_sif = os.environ.get("WEAVE_SANDBOX_SIF", "").strip()
                    if env_sif:
                        sif_path = Path(env_sif)
                self._sandbox = (
                    self._explicit_sandbox
                    if self._explicit_sandbox is not None
                    else select_sandbox_backend(policy.sandbox_backend, sif_path=sif_path)
                )
                self._connectors = self._build_connectors(policy)
                max_leases: int | None = (
                    self.effective_max_parallel_branches()
                    if policy.exploration_mode == ExplorationMode.PORTFOLIO
                    else None
                )
                eval_headroom = (
                    max_leases
                    if (max_leases is not None and policy.separate_eval_vm)
                    else 0
                )
                self._lease_manager = LeaseManager(
                    self._global_db,
                    policy.lab_id,
                    self._connectors,
                    max_budget=policy.max_compute_budget,
                    reserve_budget=policy.reserve_budget,
                    idle_reap_s=policy.idle_reap_s,
                    hard_ttl_s=policy.hard_ttl_s,
                    max_concurrent_leases=max_leases,
                    ephemeral_eval_headroom=eval_headroom,
                    auto_start_reaper=True,
                )
                self._portfolio = PortfolioOrchestrator(self)
                self._grader = BlindedGrader(
                    self.paths,
                    policy,
                    self._task,
                    self._sandbox,
                    self._workspace,
                    self._ledger,
                    self._lease_manager,
                    predict_timeout_s=self._predict_timeout_s,
                    scorer_timeout_s=self._scorer_timeout_s,
                    n_bootstrap_resamples=self._n_bootstrap_resamples,
                    seed=self._seed,
                    policy_lock=self._policy_amend_lock,
                    has_active_local_worktree_writer=self.has_active_local_worktree_writer,
                )

                self._control_server = LabControlServer(
                    self.control_sock,
                    on_command=self._handle_control_command,
                )
                self._control_server.start_in_thread()

                self._start_egress_proxy_locked(
                    self.effective_egress_profile,
                    extra_domains=(
                        () if self._active_phase == "baseline" else policy.extra_egress_domains
                    ),
                )

                if self._llm_relay_config is not None:
                    self._start_llm_relay_from_config(self._llm_relay_config)

                self._broker_server = LabBrokerServer(
                    self.broker_sock,
                    self._broker_token,
                    self,
                )
                self._broker_server.start_in_thread()

                self._install_signal_handlers()
                (self.paths.lab_home / "agent_state").mkdir(
                    parents=True, exist_ok=True, mode=0o700
                )
                self._running = True
                self._started_at = time.monotonic()
                return self
            except BaseException:
                self.stop()
                raise

    def _start_egress_proxy_locked(
        self,
        profile: EgressProfile,
        *,
        extra_domains: Sequence[str],
    ) -> None:
        if self._db is None:
            raise RuntimeError("LabDB not initialized")
        proxy = HostEgressProxy(
            self.egress_sock,
            profile,
            self._db,
            extra_domains=extra_domains,
        )
        proxy.start_in_thread()
        self._egress_proxy = proxy

    def reconfigure_egress(
        self,
        profile: EgressProfile,
        *,
        extra_domains: Sequence[str] | None = None,
    ) -> None:
        """Restart `HostEgressProxy` with `profile` if running profile differs."""
        with self._lock:
            default_extra = (
                ()
                if self._active_phase == "baseline"
                else tuple(self.policy.extra_egress_domains)
            )
            resolved_extra = (
                tuple(extra_domains) if extra_domains is not None else default_extra
            )
            if not self._running:
                return
            if (
                self._egress_proxy is not None
                and self._egress_proxy.profile == profile
                and extra_domains is None
            ):
                return
            if self._egress_proxy is not None:
                self._egress_proxy.stop_in_thread()
                self._egress_proxy = None
            self._start_egress_proxy_locked(profile, extra_domains=resolved_extra)

    def _start_llm_relay_from_config(self, cfg: Mapping[str, Any]) -> Path:
        if self._db is None:
            raise RuntimeError("LabDB not initialized")
        upstream_url = str(cfg.get("upstream_url", "")).strip()
        api_key = str(cfg.get("api_key", "")).strip()
        if not upstream_url or not api_key:
            raise ValueError("HostLlmRelay config requires non-empty 'upstream_url' and 'api_key'")
        allowed_paths = cfg.get("allowed_paths") or _DEFAULT_PROVIDER_RELAY_PATHS["openai"]
        auth_header_name = str(cfg.get("auth_header_name", "Authorization"))
        auth_scheme = cfg.get("auth_scheme")
        sock = self.paths.run_dir / "llm_relay.sock"
        relay = HostLlmRelay(
            sock,
            upstream_url,
            api_key,
            list(allowed_paths),
            self._db,
            auth_header_name=auth_header_name,
            auth_scheme=str(auth_scheme) if auth_scheme is not None else None,
        )
        relay.start_in_thread()
        self._llm_relay = relay
        return sock

    def ensure_llm_relay(
        self,
        *,
        upstream_url: str,
        api_key: str,
        allowed_paths: Sequence[str] | None = None,
        auth_header_name: str = "Authorization",
        auth_scheme: str | None = None,
    ) -> Path:
        """Ensure `HostLlmRelay` is running on `run/llm_relay.sock` for Tier A CLI agents."""
        with self._lock:
            if self._llm_relay is not None and self._llm_relay.is_running:
                return self.paths.run_dir / "llm_relay.sock"
            return self._start_llm_relay_from_config(
                {
                    "upstream_url": upstream_url,
                    "api_key": api_key,
                    "allowed_paths": list(allowed_paths or _DEFAULT_PROVIDER_RELAY_PATHS["openai"]),
                    "auth_header_name": auth_header_name,
                    "auth_scheme": auth_scheme,
                }
            )

    def _interrupt_all_active_adapters(self) -> None:
        seen_ids: set[int] = set()
        adapters: list[AgentAdapter] = []
        primary = self._active_adapter
        if primary is not None:
            seen_ids.add(id(primary))
            adapters.append(primary)
        with self._adapters_lock:
            for active_adp in self._active_adapters.values():
                if id(active_adp) not in seen_ids:
                    seen_ids.add(id(active_adp))
                    adapters.append(active_adp)
        for adp in adapters:
            with contextlib.suppress(Exception):
                adp.interrupt()

    def _teardown_active_workers_on_stop(self) -> None:
        self._interrupt_all_active_adapters()

        lm = self._lease_manager
        if lm is not None:
            with contextlib.suppress(Exception):
                lm.request_stop()

        with self._waits_lock:
            wait_stops = list(self._wait_stops.values())
        for wait_ev in wait_stops:
            wait_ev.set()

        with self._jobs_lock:
            tracked_jobs = list(self._jobs.values())
        for job in tracked_jobs:
            with job.lock:
                job.cancelled = True
                job.telemetry_stop.set()
            if job.mirror_worker is not None:
                with contextlib.suppress(Exception):
                    job.mirror_worker.stop(timeout_s=1.0)

        for connector in self._connectors.values():
            req_stop = getattr(connector, "request_stop", None)
            if callable(req_stop):
                with contextlib.suppress(Exception):
                    req_stop(grace_s=1.0)
            else:
                reg = getattr(connector, "process_registry", None)
                if reg is not None and callable(getattr(reg, "request_stop", None)):
                    with contextlib.suppress(Exception):
                        reg.request_stop(grace_s=1.0)

    def request_stop(self, *, reason: str = "stop_requested") -> None:
        """Signal graceful stop, interrupt active agent, and kill active connector groups."""
        self._stop_requested = True
        self._stop_reason = reason
        self._stop_event.set()
        self._teardown_active_workers_on_stop()
        self._publish_event(
            "stop",
            message=f"Campaign stop requested: {reason}",
            data={"reason": reason},
        )

    def interrupt_active_adapter(self) -> None:
        """Interrupt all currently executing agent sessions without shutting down the daemon."""
        self._interrupt_all_active_adapters()

    def stop(self) -> None:
        """Unconditionally tear down UDS servers, connectors, leases, and SQLite connections."""
        with self._lock:
            self._running = False
            self._stop_requested = True
            self._stop_event.set()
            self._restore_signal_handlers()

            self._teardown_active_workers_on_stop()

            if self._broker_server is not None:
                with contextlib.suppress(Exception):
                    self._broker_server.stop_in_thread()
                self._broker_server = None

            with self._jobs_lock:
                tracked_for_join = list(self._jobs.values())
                self._jobs.clear()
            for tracked_job in tracked_for_join:
                self._stop_job_telemetry_poller(tracked_job, timeout_s=0.5)
                with tracked_job.lock:
                    if tracked_job.detached and not tracked_job.finalized:
                        tracked_job.cancelled = True
                        self._write_live_job_state(
                            tracked_job,
                            JobStatus(
                                job_id=tracked_job.job_id,
                                state=JobState.CANCELLED,
                                exit_code=-15,
                                finished_at=datetime.now(UTC),
                            ),
                            log_offset=tracked_job.telemetry_log_offset,
                        )
                        tracked_job.finalized = True

            if self._llm_relay is not None:
                with contextlib.suppress(Exception):
                    self._llm_relay.stop_in_thread()
                self._llm_relay = None

            if self._egress_proxy is not None:
                with contextlib.suppress(Exception):
                    self._egress_proxy.stop_in_thread()
                self._egress_proxy = None

            if self._lease_manager is not None:
                with contextlib.suppress(Exception):
                    self._lease_manager.release_lab_leases()
                self._lease_manager = None

            with self._waits_lock:
                self._active_waits.clear()
                self._wait_stops.clear()
                self._wait_owners.clear()
                self._unlink_capacity_wait_file()

            if self._control_server is not None:
                with contextlib.suppress(Exception):
                    self._control_server.stop_in_thread()
                self._control_server = None

            if self._db is not None:
                with contextlib.suppress(Exception):
                    self._db.close()
                self._db = None

            if self._global_db is not None:
                with contextlib.suppress(Exception):
                    self._global_db.close()
                self._global_db = None

            with self._adapters_lock:
                self._active_adapters.clear()
                self._active_tiers.clear()
                self._active_session_modes.clear()
                self._active_adapters_snapshot = ()
            self._portfolio = None
            self._active_round_id = None
            if self._daemon_lock_fd is not None:
                lock_fd = self._daemon_lock_fd
                self._daemon_lock_fd = None
                with contextlib.suppress(OSError):
                    fcntl.flock(lock_fd, fcntl.LOCK_UN)
                with contextlib.suppress(OSError):
                    os.close(lock_fd)

    def __enter__(self) -> LabDaemon:
        return self.start()

    def __exit__(self, *_exc: object) -> None:
        self.stop()

    # ------------------------------------------------------------------
    # Live event publishing & control commands
    # ------------------------------------------------------------------

    @staticmethod
    def _append_private_text(path: Path, text: str) -> None:
        """Atomically create/append to a `0o600` Zone 1 log file without a `0o644` TOCTOU window."""
        path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        try:
            os.fchmod(fd, 0o600)
            with os.fdopen(fd, "a", encoding="utf-8", closefd=False) as fh:
                fh.write(text)
                fh.flush()
        finally:
            os.close(fd)

    def _publish_event(
        self,
        event_type: str,
        *,
        message: str = "",
        data: dict[str, Any] | None = None,
        turn_index: int | None = None,
        isolation_tier: IsolationTier | None = None,
        log_to_file: bool = True,
        campaign_log_message: str | None = None,
        branch_id: str | None = None,
        round_id: int | None = None,
    ) -> None:
        if log_to_file:
            log_msg = message if campaign_log_message is None else campaign_log_message
            branch_tag = f"[{branch_id}] " if branch_id else ""
            self._append_campaign_log(
                f"{branch_tag}{event_type}: {log_msg}"
                if log_msg
                else f"{branch_tag}{event_type}"
            )
        srv = self._control_server
        if srv is None or not srv.is_running:
            return
        lab_id = self._policy.lab_id if self._policy is not None else self.paths.lab_home.name
        ev = TurnEvent(
            event_type=event_type,
            lab_id=lab_id,
            branch_id=branch_id,
            round_id=round_id,
            episode_id=self._active_episode_id,
            turn_index=turn_index,
            isolation_tier=isolation_tier or self._current_isolation_tier(branch_id=branch_id),
            message=message,
            data=data or {},
        )
        srv.publish(ev)

    def _on_egress_audit_event(self, record: EgressAuditRecord) -> None:
        self._publish_event(
            "egress",
            message=f"{record.method} {record.domain} ({'allow' if record.allowed else 'deny'})",
            data=record.model_dump(mode="json"),
            log_to_file=not record.allowed,
        )

    def _on_lease_change_event(self, record: LeaseRecord) -> None:
        self._publish_event(
            "lease",
            message=f"Lease {record.lease_id} -> {record.state.value}",
            data=record.model_dump(mode="json"),
            branch_id=record.branch_id,
        )

    def _on_checkpoint_mirror(self, record: CheckpointMirrorRecord) -> None:
        if self._db is not None:
            self._db.insert_checkpoint_mirror(record)
        self._publish_event(
            "checkpoint_mirror",
            message=f"Mirrored {record.file_count} file(s) ({record.total_bytes} B)",
            data=record.model_dump(mode="json"),
            branch_id=record.branch_id,
        )

    def _append_campaign_log(self, line: str) -> None:
        """Append a single flushed operator-facing line to Zone 1 `campaign.log` (`0o600`)."""
        log_path = self.paths.lab_home / "campaign.log"
        stamp = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        clean = " ".join(line.splitlines()).strip()
        if len(clean) > 320:
            clean = clean[:317] + "..."
        with self._log_lock, contextlib.suppress(OSError):
            self._append_private_text(log_path, f"[{stamp}] {clean}\n")

    def _mirror_turn_event_files(self, event: TurnEvent) -> None:
        """Mirror raw NDJSON per phase/episode and compact single-line updates to `campaign.log`."""
        is_baseline = self._active_phase == "baseline"
        ep_num = int(event.episode_id) if event.episode_id is not None else 0
        ep_filename = "baseline.jsonl" if is_baseline else f"ep_{ep_num:04d}.jsonl"
        ep_jsonl = self.paths.lab_home / "agent_state" / ep_filename
        with self._log_lock, contextlib.suppress(OSError):
            self._append_private_text(ep_jsonl, event.model_dump_json() + "\n")

        ev_type = event.event_type
        msg = (event.message or "").strip()
        summary = ""
        if ev_type == "step_update" and isinstance(event.data, Mapping):
            su = event.data.get("step_update")
            if isinstance(su, Mapping):
                st = str(su.get("step_type") or "").strip().lower()
                state = str(su.get("state") or "").strip().upper()
                ti = su.get("tool_info")
                if (isinstance(ti, Mapping) or st in {"tool", "tool_call"}) and state in {
                    "ACTIVE",
                    "DONE",
                    "ERROR",
                }:
                    tname = str(ti.get("name") or "tool") if isinstance(ti, Mapping) else "tool"
                    summary = f"tool {tname} [{state}]"
                    if state == "ERROR" and msg:
                        summary = f"{summary}: {msg}"
                elif state in {"DONE", "ERROR"} and msg:
                    summary = f"[{state}] {msg}" if state == "ERROR" else msg
        elif ev_type in {
            "session_started",
            "session_completed",
            "session_error",
            "session_interrupted",
            "cli_output",
            "assistant",
            "tool_call",
            "tool_result",
            "result",
        } or msg:
            summary = msg or ev_type

        if summary:
            prefix = "baseline" if is_baseline else f"ep={ep_num}"
            branch_tok = f" [{event.branch_id}]" if event.branch_id else ""
            turn_tok = f" t={event.turn_index}" if event.turn_index is not None else ""
            self._append_campaign_log(f"{prefix}{branch_tok}{turn_tok} {ev_type}: {summary}")

    def record_turn_event(self, event: TurnEvent) -> None:
        """Persist `TurnEvent` into `LabDB`, mirror to plain-text logs, and publish to control."""
        if self._db is not None:
            self._db.insert_turn(event)
        self._mirror_turn_event_files(event)
        if self._control_server is not None and self._control_server.is_running:
            self._control_server.publish(event)

    def _update_session_telemetry(self, event: TurnEvent) -> None:
        data = event.data if isinstance(event.data, Mapping) else None
        tokens_in = int(data.get("tokens_in", 0) or 0) if data is not None else 0
        tokens_cached = int(data.get("tokens_cached", 0) or 0) if data is not None else 0
        tokens_out = int(data.get("tokens_out", 0) or 0) if data is not None else 0
        api_cost_delta = 0.0
        if data is not None:
            raw_cost = data.get("api_cost_usd")
            if (
                isinstance(raw_cost, (int, float))
                and not isinstance(raw_cost, bool)
                and math.isfinite(float(raw_cost))
            ):
                api_cost_delta = max(0.0, float(raw_cost))
        ctx_tokens: int | None = None
        if data is not None and "context_tokens" in data and data["context_tokens"] is not None:
            ctx_tokens = int(data["context_tokens"])

        with self._telemetry_lock:
            self._session_tokens_in += tokens_in
            self._session_tokens_cached += tokens_cached
            self._session_tokens_out += tokens_out
            self._session_api_cost_usd += api_cost_delta
            if event.branch_id is None:
                if event.turn_index is not None:
                    self._session_turn_count = max(
                        self._session_turn_count, event.turn_index + 1
                    )
                if ctx_tokens is not None:
                    self._session_context_tokens = ctx_tokens
            else:
                bstate = self._branch_telemetry.setdefault(
                    event.branch_id, _SessionTelemetryState()
                )
                if event.turn_index is not None:
                    bstate.turn_count = max(bstate.turn_count, event.turn_index + 1)
                bstate.tokens_in += tokens_in
                bstate.tokens_cached += tokens_cached
                bstate.tokens_out += tokens_out
                bstate.api_cost_usd += api_cost_delta
                if ctx_tokens is not None:
                    bstate.context_tokens = ctx_tokens

    def _handle_control_steer(self, params: dict[str, Any]) -> dict[str, Any]:
        """Handle audited live operator steering notes and monotonic budget/eval top-ups."""
        try:
            if not self._running or self._db is None or self._ledger is None:
                raise RuntimeError("LabDaemon is not running")
            if not isinstance(params, Mapping):
                raise ValueError("steer params must be a JSON object")

            raw_note = params.get("note")
            clean_note: str | None = None
            if raw_note is not None:
                if not isinstance(raw_note, str):
                    raise TypeError("note must be a string")
                if "\x00" in raw_note:
                    raise ValueError("note cannot contain NUL bytes")
                stripped_note = raw_note.strip()
                if not stripped_note:
                    raise ValueError("Steering note cannot be empty")
                if len(stripped_note.encode("utf-8")) > _MAX_STEERING_NOTE_BYTES:
                    raise ValueError(
                        f"Steering note exceeds {_MAX_STEERING_NOTE_BYTES} UTF-8 bytes"
                    )
                clean_note = stripped_note

            raw_author = params.get("author")
            if raw_author is None:
                clean_author = "operator"
            else:
                if not isinstance(raw_author, str):
                    raise TypeError("author must be a string")
                if "\x00" in raw_author:
                    raise ValueError("author cannot contain NUL bytes")
                clean_author = raw_author.strip()
                if not clean_author:
                    raise ValueError("author must be non-empty")

            raw_branch = params.get("target_branch")
            clean_branch: str | None = None
            if raw_branch is not None:
                if not isinstance(raw_branch, str):
                    raise TypeError("target_branch must be a string")
                if "\x00" in raw_branch:
                    raise ValueError("target_branch cannot contain NUL bytes")
                stripped_branch = raw_branch.strip()
                clean_branch = stripped_branch if stripped_branch else None

            raw_reason = params.get("reason")
            if raw_reason is None:
                clean_reason = ""
            else:
                if not isinstance(raw_reason, str):
                    raise TypeError("reason must be a string")
                if "\x00" in raw_reason:
                    raise ValueError("reason cannot contain NUL bytes")
                clean_reason = raw_reason.strip()

            add_budget, max_budget, add_evals, max_evals = _validate_topup_params(
                add_budget=params.get("add_budget"),
                max_compute_budget=params.get("max_compute_budget"),
                add_evals=params.get("add_evals"),
                max_val_evals=params.get("max_val_evals"),
            )
            has_topup = any(
                v is not None for v in (add_budget, max_budget, add_evals, max_evals)
            )
            if clean_note is None and not has_topup:
                raise ValueError("steer requires at least a 'note' or a budget/eval top-up")

            # Preflight all integrity, mirror-path, branch, and monotonicity checks BEFORE any
            # mutation of LabDB, policy.json, policy.sha256, or ledger.jsonl.
            policy = self.verify_integrity()
            self.ledger.assert_mirror_paths_safe()
            if clean_branch is not None:
                validate_branch_id(clean_branch)
                if policy.exploration_mode != ExplorationMode.PORTFOLIO:
                    raise ValueError(
                        f"target_branch {clean_branch!r} is only valid in portfolio mode"
                    )
                if self.db.get_branch(clean_branch) is None:
                    raise ValueError(f"Unknown portfolio branch: {clean_branch!r}")

            amendment_result: BudgetAmendmentResult | None = None
            amended_event_payload: dict[str, Any] | None = None
            amended_log_msg: str | None = None
            amended_pub_msg: str | None = None

            if has_topup:
                self.paths.run_dir.mkdir(parents=True, exist_ok=True)
                lock_path = self.paths.run_dir / "policy_amend.lock"
                lock_fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
                try:
                    try:
                        fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError as exc:
                        raise RuntimeError(
                            "Another policy amendment is currently in progress for "
                            f"{self.paths.lab_home.name!r}"
                        ) from exc

                    # Acquire _policy_amend_lock (never BlindedGrader._eval_lock) around
                    # disk policy/sha256 write + in-memory propagation.
                    with self._policy_amend_lock:
                        policy = self.verify_integrity()
                        self.ledger.assert_mirror_paths_safe()
                        lab_spent = float(self.compute_live_spent())
                        current_val_evals = int(self.db.count_evals(phases=("research",)))
                        old_budget = float(policy.max_compute_budget)
                        old_evals = int(policy.max_val_evals)
                        new_budget, new_evals = _compute_monotonic_topup_ceilings(
                            policy,
                            effective_spent=lab_spent,
                            current_val_evals=current_val_evals,
                            add_budget=add_budget,
                            max_compute_budget=max_budget,
                            add_evals=add_evals,
                            max_val_evals=max_evals,
                        )
                        old_sha = policy.canonical_sha256()
                        if math.isclose(
                            new_budget, old_budget, rel_tol=0.0, abs_tol=1e-12
                        ) and (new_evals == old_evals):
                            amendment_result = BudgetAmendmentResult(
                                lab_id=policy.lab_id,
                                amended=False,
                                old_max_compute_budget=old_budget,
                                new_max_compute_budget=old_budget,
                                old_max_val_evals=old_evals,
                                new_max_val_evals=old_evals,
                                current_compute_spent=lab_spent,
                                current_val_evals_used=current_val_evals,
                                old_policy_sha256=old_sha,
                                new_policy_sha256=old_sha,
                                reason=clean_reason,
                                ledger_seq=None,
                            )
                        else:
                            new_policy = CampaignPolicy.model_validate(
                                {
                                    **policy.model_dump(mode="python"),
                                    "max_compute_budget": new_budget,
                                    "max_val_evals": new_evals,
                                }
                            )
                            new_sha = new_policy.canonical_sha256()
                            eff_reason = clean_reason or "operator live steering amendment"
                            orig_policy_text = self.paths.policy_path.read_text(encoding="utf-8")
                            orig_sha_text = self.paths.policy_sha256_path.read_text(
                                encoding="utf-8"
                            )
                            amended_event_payload = {
                                "event": "budget_amended",
                                "reason": eff_reason,
                                "old_max_compute_budget": old_budget,
                                "new_max_compute_budget": float(new_policy.max_compute_budget),
                                "old_max_val_evals": old_evals,
                                "new_max_val_evals": int(new_policy.max_val_evals),
                                "compute_spent_at_amendment": round(lab_spent, 6),
                                "val_evals_used_at_amendment": current_val_evals,
                                "old_policy_sha256": old_sha,
                                "new_policy_sha256": new_sha,
                            }
                            try:
                                atomic_write_text(
                                    self.paths.policy_path,
                                    new_policy.canonical_json() + "\n",
                                    mode=0o600,
                                )
                                atomic_write_text(
                                    self.paths.policy_sha256_path,
                                    new_sha + "\n",
                                    mode=0o600,
                                )
                                amend_entry = self.ledger.append_event(
                                    "event",
                                    policy.lab_id,
                                    amended_event_payload,
                                    isolation_tier=self._current_isolation_tier(),
                                )
                            except BaseException:
                                with contextlib.suppress(OSError):
                                    atomic_write_text(
                                        self.paths.policy_path, orig_policy_text, mode=0o600
                                    )
                                    atomic_write_text(
                                        self.paths.policy_sha256_path, orig_sha_text, mode=0o600
                                    )
                                raise

                            self._policy = new_policy
                            self._policy_sha256 = new_sha
                            if self._lease_manager is not None:
                                self._lease_manager.set_max_budget(
                                    float(new_policy.max_compute_budget)
                                )
                            if self._grader is not None:
                                self._grader.update_policy(new_policy)
                            for conn in self._connectors.values():
                                upd_fn = getattr(conn, "update_budget_ceiling", None)
                                if callable(upd_fn):
                                    upd_fn(float(new_policy.max_compute_budget))

                            policy = new_policy
                            amendment_result = BudgetAmendmentResult(
                                lab_id=new_policy.lab_id,
                                amended=True,
                                old_max_compute_budget=old_budget,
                                new_max_compute_budget=float(new_policy.max_compute_budget),
                                old_max_val_evals=old_evals,
                                new_max_val_evals=int(new_policy.max_val_evals),
                                current_compute_spent=lab_spent,
                                current_val_evals_used=current_val_evals,
                                old_policy_sha256=old_sha,
                                new_policy_sha256=new_sha,
                                reason=eff_reason,
                                ledger_seq=amend_entry.seq,
                            )
                            amended_pub_msg = (
                                f"Live budget amended: compute={old_budget:.4g}->"
                                f"{new_policy.max_compute_budget:.4g} {new_policy.budget_unit}, "
                                f"evals={old_evals}->{new_policy.max_val_evals}"
                            )
                            amended_log_msg = (
                                f"budget_amended compute={old_budget:.4g}->"
                                f"{new_policy.max_compute_budget:.4g} {new_policy.budget_unit} "
                                f"evals={old_evals}->{new_policy.max_val_evals} ({eff_reason})"
                            )
                finally:
                    with contextlib.suppress(OSError):
                        fcntl.flock(lock_fd, fcntl.LOCK_UN)
                    with contextlib.suppress(OSError):
                        os.close(lock_fd)

            if amended_event_payload is not None and amended_pub_msg is not None:
                self._publish_event(
                    "budget_amended",
                    message=amended_pub_msg,
                    campaign_log_message=amended_log_msg,
                    data=amended_event_payload,
                )

            note_rec = None
            if clean_note is not None:
                note_rec, note_entry = self.ledger.append_steering_note(
                    lab_id=policy.lab_id,
                    author=clean_author,
                    target_branch=clean_branch,
                    message=clean_note,
                    isolation_tier=self._current_isolation_tier(branch_id=clean_branch),
                )

                branch_desc = f" branch={clean_branch}" if clean_branch else ""
                preview = " ".join(clean_note.splitlines()).strip()
                if len(preview) > 160:
                    preview = preview[:157] + "..."
                self._publish_event(
                    "steering_note",
                    message=f"Operator steering note #{note_rec.note_id}{branch_desc}: {preview}",
                    campaign_log_message=(
                        f"steering_note #{note_rec.note_id} by {clean_author}"
                        f"{branch_desc}: {preview}"
                    ),
                    data={
                        "note_id": note_rec.note_id,
                        "ledger_seq": note_entry.seq,
                        "author": clean_author,
                        "target_branch": clean_branch,
                        "message": clean_note,
                    },
                    branch_id=clean_branch,
                )

            resp: dict[str, Any] = {
                "ok": True,
                "command": "steer",
                "lab_id": policy.lab_id,
                "note_recorded": note_rec is not None,
                "amended": amendment_result is not None and amendment_result.amended,
            }
            if note_rec is not None:
                resp["note"] = note_rec.model_dump(mode="json")
                resp["note_id"] = note_rec.note_id
                resp["note_ledger_seq"] = note_rec.ledger_seq
            if amendment_result is not None:
                resp["amendment"] = amendment_result.model_dump(mode="json")
                resp["old_max_compute_budget"] = amendment_result.old_max_compute_budget
                resp["new_max_compute_budget"] = amendment_result.new_max_compute_budget
                resp["old_max_val_evals"] = amendment_result.old_max_val_evals
                resp["new_max_val_evals"] = amendment_result.new_max_val_evals
            return resp
        except Exception as exc:
            return {"ok": False, "command": "steer", "error": str(exc)}

    def _handle_control_command(self, command: str, params: dict[str, Any]) -> dict[str, Any]:
        if command == "ping":
            return {
                "ok": True,
                "command": "ping",
                "lab_id": self.policy.lab_id,
                "phase": self._active_phase or "idle",
            }
        if command == "stop":
            self.request_stop(reason=str(params.get("reason") or "control_stop"))
            return {"ok": True, "command": "stop", "lab_id": self.policy.lab_id}
        if command == "reap":
            if bool(params.get("all_orphans", False)):
                reaped = self.lease_manager.reap_all_orphans()
            else:
                reaped = self.lease_manager.reap_idle_workers()
            return {"ok": True, "command": "reap", "reaped": reaped}
        if command == "steer":
            return self._handle_control_steer(params)
        return {"ok": False, "command": command, "error": f"Unknown command: {command}"}

    # ------------------------------------------------------------------
    # Budget, meter, and path resolution helpers
    # ------------------------------------------------------------------

    def compute_spent(self) -> float:
        """Return cumulative realized compute spend (`unleased_evals + global_leases`)."""
        if self._db is None or self._global_db is None:
            return 0.0
        return float(self._db.total_unleased_compute_cost()) + float(
            self._global_db.cross_lab_estimated_cost(lab_id=self.policy.lab_id)
        )

    def compute_live_spent(self) -> float:
        """Return cumulative compute spend including live accrued cost on active leases."""
        settled = self.compute_spent()
        if self._global_db is None:
            return settled
        live_leases = self._global_db.list_live_leases(lab_id=self.policy.lab_id)
        return settled + compute_live_lease_accrual(live_leases)

    def _prior_lab_compute_spent(self, exclude_lease_id: str | None = None) -> float:
        """Return realized compute spend for this lab excluding `exclude_lease_id`."""
        if self._db is None or self._global_db is None:
            return 0.0
        total = float(self._db.total_unleased_compute_cost())
        for lease in self._global_db.list_leases(lab_id=self.policy.lab_id):
            if exclude_lease_id is not None and lease.lease_id == exclude_lease_id:
                continue
            total += float(lease.estimated_cost)
        return total

    def _has_live_warm_worker(
        self,
        backend: str | None = None,
        *,
        gpu: str | None = None,
        gpu_pool: Sequence[str] | None = None,
        match_any_gpu: bool = False,
        branch_id: str | None = None,
    ) -> bool:
        if self._global_db is None or self._lease_manager is None:
            return False
        if backend is not None:
            backends = [backend] if backend != "local" else []
        else:
            backends = [b for b in self._effective_allowed_backends() if b != "local"]
        pool_set: set[str | None] | None = None
        if gpu_pool is not None:
            pool_set = {normalize_gpu_shape(g) for g in gpu_pool}
        elif gpu is not None:
            pool_set = {normalize_gpu_shape(gpu)}
        elif not match_any_gpu:
            pool_set = {None}
        for b_name in backends:
            with contextlib.suppress(Exception):
                connector = self._lease_manager.get_connector(b_name)
                live_leases = self._global_db.list_leases(
                    lab_id=self.policy.lab_id,
                    states=(LeaseState.ACTIVE, LeaseState.IDLE),
                    backend=b_name,
                    branch_id=branch_id,
                )
                for lease in live_leases:
                    if lease.metadata.get("ephemeral_eval_vm"):
                        continue
                    with self._lease_manager._lock:
                        handle = self._lease_manager._handles.get(lease.lease_id)
                    if handle is None:
                        continue
                    hb = connector.heartbeat(handle)
                    if not (hb.alive and not hb.preempted):
                        continue
                    if match_any_gpu or (
                        pool_set is not None
                        and normalize_gpu_shape(handle.gpu_shape) in pool_set
                    ):
                        return True
        return False

    def _committed_excluding_reusable_backend(
        self, backend: str, *, branch_id: str | None = None
    ) -> float:
        """Subtract live ceiling delta for `(backend, branch_id)` (replaceable warm VM)."""
        if self._global_db is None:
            return 0.0
        total_committed = float(
            self._global_db.cross_lab_committed_budget(lab_id=self.policy.lab_id)
        )
        live_same = self._global_db.list_leases(
            lab_id=self.policy.lab_id,
            states=(LeaseState.ACTIVE, LeaseState.IDLE),
            backend=backend,
            branch_id=branch_id,
        )
        reducible = 0.0
        for lease in live_same:
            reserved = max(float(lease.max_budget), float(lease.estimated_cost))
            reducible += max(0.0, reserved - float(lease.estimated_cost))
        return max(0.0, total_committed - reducible)

    def is_compute_budget_exhausted(
        self,
        *,
        backend: str | None = None,
        gpu: str | None = None,
        gpu_pool: Sequence[str] | None = None,
        allow_warm_reuse: bool = True,
        match_any_gpu: bool = False,
        branch_id: str | None = None,
    ) -> bool:
        """Return True when realized spend (or new-lease committed cap) hits spendable ceiling."""
        if backend in _ZERO_BURN_BACKENDS:
            return False
        if not any(b not in _ZERO_BURN_BACKENDS for b in self._effective_allowed_backends()):
            return False
        if self._db is None or self._global_db is None:
            return False
        spendable = self.policy.max_compute_budget
        if spendable <= 1e-12:
            return True

        eval_cost = float(self._db.total_unleased_compute_cost())
        realized_total = eval_cost + float(
            self._global_db.cross_lab_estimated_cost(lab_id=self.policy.lab_id)
        )
        if realized_total >= spendable - 1e-12:
            return True

        # Reusing an already-provisioned live warm worker needs no new budget reservation.
        if backend is None:
            if allow_warm_reuse and self._has_live_warm_worker(
                None, match_any_gpu=True, branch_id=branch_id
            ):
                return False
            committed_total = eval_cost + float(
                self._global_db.cross_lab_committed_budget(lab_id=self.policy.lab_id)
            )
            return committed_total >= spendable - 1e-12

        if allow_warm_reuse and self._has_live_warm_worker(
            backend, gpu=gpu, gpu_pool=gpu_pool, match_any_gpu=match_any_gpu, branch_id=branch_id
        ):
            return False

        effective_committed = (
            self._committed_excluding_reusable_backend(backend, branch_id=branch_id)
            if allow_warm_reuse
            else float(self._global_db.cross_lab_committed_budget(lab_id=self.policy.lab_id))
        )
        return (eval_cost + effective_committed) >= spendable - 1e-12

    def _resolve_prepared_splits(self) -> PreparedSplitFiles | None:
        if self._db is not None:
            raw = self._db.get_meta("prepared_splits")
            if isinstance(raw, dict):
                return PreparedSplitFiles.model_validate(raw)
        sealed_json = self.paths.sealed_dir / "prepared_splits.json"
        if sealed_json.is_file() and not os.path.islink(sealed_json):
            return PreparedSplitFiles.model_validate_json(sealed_json.read_text(encoding="utf-8"))
        return None

    def _resolve_train_data_dir(self, prepared: PreparedSplitFiles | None) -> Path | None:
        if prepared is not None and prepared.train_path.parent.is_dir():
            return prepared.train_path.parent
        fallback = self.paths.lab_home / "public"
        if fallback.is_dir():
            return fallback
        return None

    def _resolve_records_dir(self) -> Path:
        if self.policy.feedback_mode in (FeedbackMode.LADDER, FeedbackMode.THRESHOLDOUT):
            return self.paths.sanitized_records_dir
        return self.paths.records_dir

    def _resolve_public_val_inputs_dir(self, prepared: PreparedSplitFiles | None) -> Path | None:
        if self.policy.eval_isolation_mode != EvalIsolationMode.PUBLIC_VAL_INPUTS:
            return None
        if prepared is None:
            return None
        dest_dir = self.paths.lab_home / "public_val_inputs"
        if os.path.islink(dest_dir):
            raise SymlinkViolationError(f"Symlink disallowed in public_val_inputs: {dest_dir}")
        dest_dir.mkdir(parents=True, exist_ok=True)
        os.chmod(dest_dir, 0o755)

        if prepared.val_inputs_mount_dir is not None:
            assert_no_symlinks(prepared.val_inputs_mount_dir)
            assert_contained_within(prepared.val_inputs_path, prepared.val_inputs_mount_dir)
            _mirror_dir_nofollow(
                prepared.val_inputs_mount_dir, dest_dir / "val_inputs", file_mode=0o444
            )
            example_src = prepared.example_submission_path
            if os.path.islink(example_src):
                raise SymlinkViolationError(
                    f"Symlink disallowed in example_submission_path: {example_src}"
                )
            if example_src.is_file():
                _sync_regular_file_nofollow(
                    example_src, dest_dir / example_src.name, mode=0o444
                )
            return dest_dir

        for src in (prepared.val_inputs_path, prepared.example_submission_path):
            if os.path.islink(src):
                raise SymlinkViolationError(
                    f"Symlink disallowed in public_val_inputs source: {src}"
                )
            if not src.is_file():
                continue
            _sync_regular_file_nofollow(src, dest_dir / src.name, mode=0o444)
        return dest_dir

    def _resolve_compute_docs_dir(self) -> Path | None:
        docs_dir = Path(_connectors_base.__file__).resolve().parent / "docs"
        return docs_dir if docs_dir.is_dir() else None

    def _collect_extra_compute_docs(self) -> list[tuple[str, Path]]:
        """Collect `(filename, src_path)` Markdown guides from configured third-party connectors."""
        if self._lease_manager is None:
            return []
        collected: list[tuple[str, Path]] = []
        seen_names: set[str] = {"README.md"}
        for backend_name in sorted(self._effective_allowed_backends()):
            try:
                connector = self._lease_manager.get_connector(backend_name)
            except KeyError:
                continue
            docs_path = resolve_connector_docs_path(connector)
            if docs_path is None:
                continue
            safe_prefix = (
                re.sub(r"[^A-Za-z0-9._-]+", "_", backend_name).strip("._-") or "connector"
            )
            if docs_path.is_file():
                dst_name = f"{safe_prefix}.md"
                if dst_name.lower() == "readme.md" or dst_name in seen_names:
                    continue
                seen_names.add(dst_name)
                collected.append((dst_name, docs_path))
            elif docs_path.is_dir():
                for entry in sorted(docs_path.iterdir()):
                    if entry.suffix != ".md":
                        continue
                    if os.path.islink(entry):
                        raise SymlinkViolationError(
                            f"Symlink disallowed in connector docs: {entry}"
                        )
                    if not entry.is_file() or entry.name.lower() == "readme.md":
                        continue
                    dst_name = (
                        entry.name
                        if entry.name == f"{safe_prefix}.md"
                        else f"{safe_prefix}_{entry.name}"
                    )
                    if dst_name in seen_names:
                        continue
                    seen_names.add(dst_name)
                    collected.append((dst_name, entry))
        return collected

    def _connector_gpu_catalog(self, backend: str) -> dict[str, Any] | None:
        if self._lease_manager is None:
            return None
        try:
            connector = self._lease_manager.get_connector(backend)
        except KeyError:
            return None
        return resolve_connector_gpu_catalog(connector)

    def _visible_best_summary(
        self, *, branch_id: str | None = None
    ) -> tuple[int | None, float | None, float | None]:
        """Return `(best_eval_id, best_score, best_sbs)` safe under `feedback_mode`."""
        if self._db is None:
            return None, None, None
        best_id = self._db.get_best_eval_id(branch_id=branch_id)
        if self.policy.feedback_mode == FeedbackMode.FULL:
            if best_id is not None:
                rec = self._db.get_eval(best_id)
                if rec is not None:
                    return best_id, rec.primary_score, rec.sbs_score
            best_rec = _select_best_receipt(
                self._db.list_evals(branch_id=branch_id),
                primary_metric=self.policy.primary_metric,
                higher_is_better=self.policy.higher_is_better,
            )
            return (
                (best_rec.eval_id, best_rec.primary_score, best_rec.sbs_score)
                if best_rec
                else (None, None, None)
            )

        sanitized = self._db.list_sanitized_evals(branch_id=branch_id)
        best_san = _select_best_receipt(
            [r for r in sanitized if r.primary_score is not None],
            primary_metric=self.policy.primary_metric,
            higher_is_better=self.policy.higher_is_better,
        )
        return (
            (best_san.eval_id, best_san.primary_score, best_san.sbs_score)
            if best_san
            else (best_id, None, None)
        )

    def _visible_best_score(
        self, *, branch_id: str | None = None
    ) -> tuple[int | None, float | None]:
        """Return `(best_eval_id, best_score)` safe for Zone 2 disclosure under feedback_mode."""
        best_id, best_score, _ = self._visible_best_summary(branch_id=branch_id)
        return best_id, best_score

    def build_meter_snapshot(self, *, branch_id: str | None = None) -> MeterSnapshot:
        """Verify integrity and build current `MeterSnapshot` safe for Zone 2 exposure."""
        self.verify_integrity()
        _, best_score = self._visible_best_score(branch_id=branch_id)
        if self._global_db is not None:
            live_leases = (
                self._global_db.list_live_leases(
                    lab_id=self.policy.lab_id,
                    branch_id=branch_id,
                )
                if branch_id is not None
                else self._global_db.list_live_leases(lab_id=self.policy.lab_id)
            )
        else:
            live_leases = []
        active_backend: str | None = live_leases[-1].backend if live_leases else "local"
        active_gpu: str | None = live_leases[-1].gpu_shape if live_leases else None
        is_baseline = self._active_phase == "baseline" and branch_id is None

        if branch_id is not None:
            with self._telemetry_lock:
                bstate = self._branch_telemetry.get(branch_id)
                turn_count = bstate.turn_count if bstate is not None else 0
                max_turns = bstate.max_turns if bstate is not None else None
                context_tokens = bstate.context_tokens if bstate is not None else 0
                context_window = bstate.context_window if bstate is not None else None
                tokens_in = bstate.tokens_in if bstate is not None else 0
                tokens_cached = bstate.tokens_cached if bstate is not None else 0
                tokens_out = bstate.tokens_out if bstate is not None else 0
                api_cost_usd = bstate.api_cost_usd if bstate is not None else 0.0
            branch = self._db.get_branch(branch_id) if self._db is not None else None
            alloc = self._resolve_branch_allocation(branch_id)
            round_id = (
                alloc.round_id
                if alloc is not None
                else (
                    self._active_round_id
                    if self._active_round_id is not None
                    else (branch.created_round if branch is not None else None)
                )
            )
            round_eval_cap = (
                alloc.eval_cap
                if alloc is not None
                else (branch.round_eval_cap if branch is not None else None)
            )
            evals_used = max(
                alloc.evals_used if alloc is not None else 0,
                (
                    self._db.count_evals(
                        phases=("research",),
                        branch_id=branch_id,
                        round_id=round_id,
                    )
                    if self._db is not None
                    else 0
                ),
            )
            max_evals = (
                int(round_eval_cap)
                if round_eval_cap is not None
                else self.policy.max_val_evals
            )
            round_budget_cap = (
                alloc.budget_cap
                if alloc is not None
                else (branch.round_budget_cap if branch is not None else None)
            )
            compute_used = self._branch_round_live_cost(branch_id, alloc)
            compute_limit = (
                float(round_budget_cap)
                if round_budget_cap is not None
                else self.policy.max_compute_budget
            )
            elapsed_s = max(0.0, time.monotonic() - self._started_at) if self._started_at else 0.0
            time_limit_s: float | None = None
            meter_phase: PhaseMode = "research"
        else:
            with self._telemetry_lock:
                turn_count = self._session_turn_count
                max_turns = self._session_max_turns
                context_tokens = self._session_context_tokens
                context_window = self._session_context_window
                tokens_in = self._session_tokens_in
                tokens_cached = self._session_tokens_cached
                tokens_out = self._session_tokens_out
                api_cost_usd = self._session_api_cost_usd
            compute_used = self.compute_spent()
            compute_limit = self.policy.max_compute_budget
            if is_baseline:
                elapsed_s = (
                    max(0.0, time.monotonic() - self._baseline_started_at)
                    if self._baseline_started_at is not None
                    else 0.0
                )
                time_limit_s = self._baseline_budget_s
                evals_used = (
                    self._db.count_evals(phases=("baseline",)) if self._db is not None else 0
                )
                max_evals = self._effective_baseline_max_evals()
                meter_phase = "baseline"
            else:
                elapsed_s = (
                    max(0.0, time.monotonic() - self._started_at) if self._started_at else 0.0
                )
                time_limit_s = None
                evals_used = (
                    self._db.count_evals(phases=("research",)) if self._db is not None else 0
                )
                max_evals = self.policy.max_val_evals
                meter_phase = "research"

        steering_note_count = self.db.count_steering_notes() if self._db is not None else 0
        latest_steering_note_at: str | None = None
        steering_notes_path: str | None = None
        if steering_note_count > 0 and self._db is not None:
            notes = self._db.list_steering_notes()
            if notes:
                latest_dt = notes[-1].created_at
                latest_dt = (
                    latest_dt.replace(tzinfo=UTC)
                    if latest_dt.tzinfo is None
                    else latest_dt.astimezone(UTC)
                )
                latest_steering_note_at = latest_dt.isoformat()
            steering_notes_path = (
                str(self._resolve_records_dir() / "steering_notes.md")
                if self._current_isolation_tier(branch_id=branch_id)
                == IsolationTier.TIER_B_EXTERNAL_OAUTH
                else "/lab/records/steering_notes.md"
            )

        return MeterSnapshot(
            turn=turn_count,
            max_turns=max_turns,
            context_tokens=context_tokens,
            context_window_tokens=context_window,
            tokens_in=tokens_in,
            tokens_cached=tokens_cached,
            tokens_out=tokens_out,
            api_cost_usd=api_cost_usd,
            compute_used=compute_used,
            compute_limit=compute_limit,
            budget_unit=self.policy.budget_unit,
            val_evals_used=evals_used,
            max_val_evals=max_evals,
            elapsed_s=elapsed_s,
            time_limit_s=time_limit_s,
            phase=meter_phase,
            best_score=best_score,
            primary_metric=self.policy.primary_metric,
            backend=active_backend,
            gpu_shape=active_gpu,
            steering_note_count=steering_note_count,
            latest_steering_note_at=latest_steering_note_at,
            steering_notes_path=steering_notes_path,
        )

    # ------------------------------------------------------------------
    # BrokerHandler RPC endpoints (`exec`, `eval`, `decide`, `status`, `meter`)
    # ------------------------------------------------------------------

    @property
    def _capacity_wait_path(self) -> Path:
        return self.paths.run_dir / "capacity_wait.json"

    def _unlink_capacity_wait_file(self) -> None:
        with contextlib.suppress(OSError):
            self._capacity_wait_path.unlink(missing_ok=True)

    @staticmethod
    def _with_live_wait_elapsed(
        status: CapacityWaitStatus, now_utc: datetime
    ) -> CapacityWaitStatus:
        started = (
            status.started_at.replace(tzinfo=UTC)
            if status.started_at.tzinfo is None
            else status.started_at.astimezone(UTC)
        )
        live_elapsed = round(
            max(float(status.elapsed_wait_s), max(0.0, (now_utc - started).total_seconds())),
            3,
        )
        return status.model_copy(update={"elapsed_wait_s": live_elapsed})

    @staticmethod
    def _scope_wait_key(raw_request_id: str, auth_ctx: BrokerTokenContext) -> str:
        if auth_ctx.role == "branch":
            return f"branch:{auth_ctx.branch_id}:{raw_request_id}"
        return f"{auth_ctx.role}:{raw_request_id}"

    def _build_capacity_wait_snapshot_locked(
        self,
        *,
        now_utc: datetime | None = None,
        branch_id: str | None = None,
        filter_branch: bool = False,
    ) -> CapacityWaitStatus | None:
        items = [
            status
            for entry_branch, status in self._active_waits.values()
            if not filter_branch or entry_branch == branch_id
        ]
        if not items:
            return None
        ordered = sorted(
            items,
            key=lambda item: (item.started_at, item.request_id),
        )
        if now_utc is not None:
            ordered = [self._with_live_wait_elapsed(item, now_utc) for item in ordered]
        primary = ordered[0]
        if len(ordered) > 1:
            summaries = [
                item.model_dump(mode="json", exclude={"active_waits"}) for item in ordered
            ]
            return primary.model_copy(update={"active_waits": summaries})
        return primary.model_copy(update={"active_waits": []})

    def _write_capacity_wait_locked(self) -> None:
        snapshot = self._build_capacity_wait_snapshot_locked()
        if snapshot is None:
            self._unlink_capacity_wait_file()
            return
        atomic_write_text(
            self._capacity_wait_path,
            snapshot.model_dump_json() + "\n",
            mode=0o600,
        )

    def _live_capacity_wait_snapshot(
        self, *, branch_id: str | None = None, filter_branch: bool = False
    ) -> dict[str, Any] | None:
        with self._waits_lock:
            snapshot = self._build_capacity_wait_snapshot_locked(
                now_utc=datetime.now(UTC),
                branch_id=branch_id,
                filter_branch=filter_branch,
            )
            if snapshot is None:
                return None
            return snapshot.model_dump(mode="json")

    def _cleanup_wait_tracking(self, wait_key: str) -> None:
        with self._waits_lock:
            self._wait_stops.pop(wait_key, None)
            self._wait_owners.pop(wait_key, None)
            removed = self._active_waits.pop(wait_key, None)
            if removed is not None:
                if self._active_waits:
                    self._write_capacity_wait_locked()
                else:
                    self._unlink_capacity_wait_file()

    def _make_wait_callback(
        self,
        *,
        wait_key: str,
        request_id: str,
        operation: Literal["exec", "eval"],
        min_vram_gb: float | None,
        acquire_timeout_s: float | None,
        branch_id: str | None = None,
    ) -> Callable[[dict[str, Any]], None]:
        raw_unit = str(self.policy.budget_unit or "ccu")
        unit_label = "CCU" if raw_unit.lower() == "ccu" else raw_unit

        def _on_wait_event(ev: dict[str, Any]) -> None:
            ev_name = str(ev.get("event") or "").strip().lower()
            now_utc = datetime.now(UTC)
            backend = str(ev.get("backend") or "unknown")
            pool = [str(item) for item in (ev.get("pool") or [])]
            elapsed = max(0.0, float(ev.get("elapsed_wait_s") or 0.0))
            round_num = max(1, int(ev.get("round") or 1))
            started_raw = ev.get("started_at")
            started_at = started_raw if isinstance(started_raw, datetime) else now_utc
            last_error = str(ev.get("last_error") or "").strip() or None

            if ev_name == "waiting":
                next_retry_raw = ev.get("next_retry_s")
                next_retry_s = float(next_retry_raw) if next_retry_raw is not None else None
                status = CapacityWaitStatus(
                    state="WAITING_FOR_CAPACITY",
                    request_id=request_id,
                    operation=operation,
                    backend=backend,
                    pool=pool,
                    min_vram_gb=min_vram_gb,
                    acquire_timeout_s=acquire_timeout_s,
                    started_at=started_at,
                    updated_at=now_utc,
                    round=round_num,
                    elapsed_wait_s=round(elapsed, 3),
                    next_retry_s=round(next_retry_s, 3) if next_retry_s is not None else None,
                    ccu_cost=0.0,
                    burn_rate_per_hr=0.0,
                    last_error=last_error,
                )
                with self._waits_lock:
                    self._active_waits[wait_key] = (branch_id, status)
                    self._write_capacity_wait_locked()

                retry_txt = (
                    f"{int(next_retry_s)}s"
                    if next_retry_s is not None and float(next_retry_s).is_integer()
                    else (f"{next_retry_s:.1f}s" if next_retry_s is not None else "-")
                )
                msg = (
                    f"WAITING_FOR_CAPACITY: op={operation} backend={backend} "
                    f"pool={pool} round={round_num} elapsed={elapsed:.1f}s "
                    f"next_retry={retry_txt} cost=0.00 {unit_label}"
                )
                self._publish_event(
                    "capacity_wait",
                    message=msg,
                    campaign_log_message=msg,
                    data=status.model_dump(mode="json"),
                    branch_id=branch_id,
                )
                return

            if ev_name in {"acquired", "cancelled", "timeout", "cleared"}:
                with self._waits_lock:
                    self._active_waits.pop(wait_key, None)
                    if self._active_waits:
                        self._write_capacity_wait_locked()
                    else:
                        self._unlink_capacity_wait_file()

                label_map = {
                    "acquired": "capacity_acquired",
                    "cancelled": "capacity_wait_cancelled",
                    "timeout": "capacity_wait_timeout",
                    "cleared": "capacity_wait_cleared",
                }
                term_label = label_map[ev_name]
                extra = ""
                if ev_name == "acquired":
                    gpu_shape = ev.get("gpu_shape") or "CPU"
                    lease_id = ev.get("lease_id") or "-"
                    extra = f" gpu={gpu_shape} lease_id={lease_id}"
                elif last_error:
                    extra = f" reason={last_error}"
                msg = (
                    f"{term_label}: op={operation} backend={backend} "
                    f"pool={pool} elapsed={elapsed:.1f}s cost=0.00 {unit_label}{extra}"
                )
                payload: dict[str, Any] = {
                    "event": term_label,
                    "request_id": request_id,
                    "operation": operation,
                    "backend": backend,
                    "pool": pool,
                    "round": round_num,
                    "elapsed_wait_s": round(elapsed, 3),
                    "ccu_cost": 0.0,
                }
                if ev.get("gpu_shape") is not None:
                    payload["gpu_shape"] = ev.get("gpu_shape")
                if ev.get("lease_id") is not None:
                    payload["lease_id"] = ev.get("lease_id")
                if last_error:
                    payload["last_error"] = last_error
                self._publish_event(
                    "capacity_wait",
                    message=msg,
                    campaign_log_message=msg,
                    data=payload,
                    branch_id=branch_id,
                )

        return _on_wait_event

    def _policy_rate_overrides(self) -> dict[str, float]:
        colab_cfg = getattr(self.policy, "colab", None)
        raw_overrides = (
            getattr(colab_cfg, "rate_overrides", None) if colab_cfg is not None else None
        )
        out: dict[str, float] = {}
        if isinstance(raw_overrides, Mapping):
            for key, val in raw_overrides.items():
                norm = normalize_gpu_shape(str(key))
                if norm is not None:
                    out[norm] = float(val)
        return out

    def _resolve_requested_gpu_pool(
        self, params: Mapping[str, Any], *, backend: str
    ) -> tuple[list[str] | None, float | None, float | None]:
        raw_gpu = params.get("gpu")
        raw_gpu_pool = params.get("gpu_pool")
        raw_min_vram = params.get("min_vram_gb")
        raw_acquire_timeout = params.get("acquire_timeout_s")

        if (raw_gpu is not None or raw_gpu_pool is not None) and raw_min_vram is not None:
            raise ValueError("Cannot specify both --gpu and --min-vram-gb")

        acquire_timeout_s: float | None = None
        if raw_acquire_timeout is not None:
            if isinstance(raw_acquire_timeout, bool):
                raise ValueError(
                    f"acquire_timeout_s must be finite and >= 0, got {raw_acquire_timeout!r}"
                )
            try:
                acq_val = float(raw_acquire_timeout)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"acquire_timeout_s must be finite and >= 0, got {raw_acquire_timeout!r}"
                ) from exc
            if not math.isfinite(acq_val) or acq_val < 0.0:
                raise ValueError(
                    f"acquire_timeout_s must be finite and >= 0, got {raw_acquire_timeout!r}"
                )
            acquire_timeout_s = acq_val

        if raw_min_vram is not None:
            if isinstance(raw_min_vram, bool):
                raise ValueError(f"min_vram_gb must be finite and > 0, got {raw_min_vram!r}")
            try:
                min_vram_val = float(raw_min_vram)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"min_vram_gb must be finite and > 0, got {raw_min_vram!r}"
                ) from exc
            try:
                resolved_pool = resolve_gpu_pool_for_min_vram(
                    min_vram_val,
                    backend,
                    self.policy.allowed_gpus,
                    self.policy.allow_high_burn,
                    rate_overrides=self._policy_rate_overrides(),
                    extra_catalog=self._connector_gpu_catalog(backend),
                )
            except ValueError as exc:
                raise GraderError(str(exc)) from exc
            return resolved_pool, min_vram_val, acquire_timeout_s

        if raw_gpu_pool is not None:
            if isinstance(raw_gpu_pool, str) or not isinstance(raw_gpu_pool, Sequence):
                raise ValueError("gpu_pool must be a sequence of GPU shape strings")
            parsed_pool = parse_gpu_pool(raw_gpu_pool)
            if not parsed_pool:
                raise ValueError("gpu_pool must not be empty")
            return parsed_pool, None, acquire_timeout_s

        if raw_gpu is not None:
            if not isinstance(raw_gpu, str):
                raise ValueError(f"gpu must be a string, got {type(raw_gpu).__name__}")
            parsed_gpu = parse_gpu_pool(raw_gpu)
            return (parsed_gpu or None), None, acquire_timeout_s

        return None, None, acquire_timeout_s

    def _validate_exec_policy(
        self,
        *,
        backend: str,
        gpu: str | None = None,
        gpu_pool: Sequence[str] | None = None,
        allow_high_burn: bool = False,
    ) -> None:
        allowed_backends = self._effective_allowed_backends()
        if backend not in allowed_backends:
            raise GraderError(
                f"Backend {backend!r} is disallowed by policy (allowed: {list(allowed_backends)})"
            )
        candidates: list[str] = []
        if gpu_pool:
            for item in gpu_pool:
                norm_item = normalize_gpu_shape(item)
                if norm_item is not None:
                    candidates.append(norm_item)
        else:
            norm_gpu = normalize_gpu_shape(gpu)
            if norm_gpu is not None:
                candidates.append(norm_gpu)

        if backend == "local" and candidates:
            raise GraderError("Local CPU backend cannot provision a GPU")

        allowed_upper = {g.upper() for g in self.policy.allowed_gpus}
        rate_overrides = self._policy_rate_overrides()
        extra_catalog = self._connector_gpu_catalog(backend) or {}
        if not self.policy.allow_high_burn and allow_high_burn:
            raise GraderError("High-burn execution is disallowed by policy")

        for cand in candidates:
            if allowed_upper and cand not in allowed_upper:
                raise GraderError(
                    f"GPU shape {cand!r} is disallowed by policy "
                    f"(allowed: {self.policy.allowed_gpus})"
                )
            if not self.policy.allow_high_burn:
                if cand in rate_overrides:
                    if rate_overrides[cand] > HIGH_BURN_RATE_THRESHOLD:
                        raise GraderError(
                            f"High-burn GPU shape {cand!r} is disallowed by policy "
                            "(allow_high_burn=False)"
                        )
                elif cand in extra_catalog:
                    sku_info = extra_catalog[cand]
                    if (
                        sku_info.high_burn
                        or sku_info.default_burn_rate_per_hr > HIGH_BURN_RATE_THRESHOLD
                    ):
                        raise GraderError(
                            f"High-burn GPU shape {cand!r} is disallowed by policy "
                            "(allow_high_burn=False)"
                        )
                elif cand in HIGH_BURN_GPU_SHAPES:
                    raise GraderError(
                        f"High-burn GPU shape {cand!r} is disallowed by policy "
                        "(allow_high_burn=False)"
                    )

    def _snapshot_branch_memory_dirs(
        self,
        branch_memory_dirs: Mapping[str, Path] | None = None,
        *,
        staging_root: Path | None = None,
    ) -> tuple[dict[str, Path], Path | None]:
        """Snapshot branch `memory/` trees into a Zone 1 `0o700` dir via `copy_tree_nofollow`."""
        sources: dict[str, Path] = {}
        if branch_memory_dirs is not None:
            for bid, raw_path in sorted(branch_memory_dirs.items()):
                safe_bid = validate_branch_id(bid)
                sources[safe_bid] = raw_path.expanduser()
        elif self._db is not None:
            for br in self._db.list_branches():
                safe_bid = validate_branch_id(br.branch_id)
                sources[safe_bid] = self.paths.branch_worktree_dir(safe_bid) / "memory"

        if not sources:
            return {}, None

        created_root = staging_root is None
        root = (
            staging_root
            if staging_root is not None
            else self.paths.scratch_dir / f"coord_mem_{uuid.uuid4().hex[:8]}"
        )
        staged: dict[str, Path] = {}
        root_initialized = False
        try:
            for safe_bid, src_mem in sources.items():
                if os.path.islink(src_mem):
                    raise SymlinkViolationError(
                        f"Symlink disallowed in branch memory directory: {src_mem}"
                    )
                if not os.path.lexists(src_mem):
                    continue
                st = os.lstat(src_mem)
                if not stat.S_ISDIR(st.st_mode):
                    continue
                if not root_initialized:
                    if os.path.islink(root):
                        raise SymlinkViolationError(
                            f"Symlink disallowed at memory staging dir: {root}"
                        )
                    root.mkdir(parents=True, exist_ok=True)
                    os.chmod(root, 0o700)
                    root_initialized = True
                dst_mem = root / safe_bid / "memory"
                copy_tree_nofollow(src_mem, dst_mem, anchor_root=root)
                os.chmod(dst_mem.parent, 0o700)
                os.chmod(dst_mem, 0o700)
                staged[safe_bid] = dst_mem
        except BaseException:
            if created_root and root_initialized and not os.path.islink(root):
                shutil.rmtree(root, ignore_errors=True)
            raise

        if not root_initialized:
            return {}, None
        return staged, root

    def _snapshot_parent_code_dirs(
        self,
        parent_commits: Mapping[str, str],
        *,
        staging_root: Path | None = None,
    ) -> tuple[dict[str, Path], Path | None]:
        """Extract immutable Zone 1 git snapshots for secondary crossover parents."""
        if not parent_commits:
            return {}, None

        base_git_dir = resolve_zone1_git_dir(self.paths, branch_id=None)
        if base_git_dir is None:
            raise RuntimeError(
                "Cannot snapshot parent code dirs: no Zone 1 git repository for "
                f"{self.paths.lab_home}"
            )
        work_tree = self.paths.worktree_dir
        created_root = staging_root is None
        parent_snapshots_base = self.paths.lab_home / "parent_snapshots"
        if created_root:
            if os.path.islink(parent_snapshots_base):
                raise SymlinkViolationError(
                    f"Symlink disallowed at parent_snapshots dir: {parent_snapshots_base}"
                )
            parent_snapshots_base.mkdir(parents=True, exist_ok=True)
            os.chmod(parent_snapshots_base, 0o700)
        root = (
            staging_root
            if staging_root is not None
            else parent_snapshots_base / f"parent_code_{uuid.uuid4().hex[:8]}"
        )
        staged: dict[str, Path] = {}
        root_initialized = False

        try:
            for raw_pid, raw_commit in sorted(parent_commits.items()):
                safe_pid = validate_branch_id(raw_pid)
                commit_sha = str(raw_commit or "").strip()
                if (
                    not commit_sha
                    or commit_sha.startswith("-")
                    or ".." in commit_sha
                    or any(ch.isspace() or ord(ch) < 32 for ch in commit_sha)
                ):
                    raise ValueError(
                        f"Invalid git ref/commit {raw_commit!r} for parent branch {safe_pid!r}"
                    )

                if not root_initialized:
                    if os.path.islink(root):
                        raise SymlinkViolationError(
                            f"Symlink disallowed at parent code staging dir: {root}"
                        )
                    root.mkdir(parents=True, exist_ok=True)
                    os.chmod(root, 0o700)
                    root_initialized = True

                dst_parent = root / safe_pid
                dst_parent.mkdir(parents=True, exist_ok=True)
                os.chmod(dst_parent, 0o700)

                parent_git_dir = (
                    resolve_zone1_git_dir(self.paths, branch_id=safe_pid) or base_git_dir
                )
                tar_path = root / f".archive_{safe_pid}_{uuid.uuid4().hex[:8]}.tar"
                try:
                    run_git_hardened(
                        parent_git_dir,
                        work_tree,
                        "archive",
                        "--format=tar",
                        f"--output={tar_path}",
                        commit_sha,
                    )
                    total_bytes = 0
                    with tarfile.open(tar_path, "r:") as tf:
                        for member in tf.getmembers():
                            # Strictly allow regular files only (no symlinks, hardlinks, devices).
                            if not member.isfile():
                                continue
                            raw_name = member.name.lstrip("/")
                            if not raw_name or "\x00" in raw_name:
                                continue
                            rel = PurePosixPath(raw_name)
                            parts = [p for p in rel.parts if p not in {"", "."}]
                            if not parts or any(p == ".." for p in parts):
                                continue
                            if any(part in CATALOG_EXCLUDED_DIRS for part in parts[:-1]):
                                continue
                            fname = parts[-1]
                            if _is_excluded_filename(fname):
                                continue
                            if member.size < 0 or member.size > MAX_CATALOG_FILE_BYTES:
                                continue
                            if total_bytes + member.size > MAX_CATALOG_TOTAL_BYTES:
                                continue
                            extracted = tf.extractfile(member)
                            if extracted is None:
                                continue
                            data = extracted.read(MAX_CATALOG_FILE_BYTES + 1)
                            if len(data) > MAX_CATALOG_FILE_BYTES:
                                continue
                            if total_bytes + len(data) > MAX_CATALOG_TOTAL_BYTES:
                                continue
                            target_file = dst_parent.joinpath(*parts)
                            assert_contained_within(target_file, dst_parent)
                            cur_dir = dst_parent
                            for seg in parts[:-1]:
                                cur_dir = cur_dir / seg
                                if os.path.islink(cur_dir):
                                    raise SymlinkViolationError(
                                        f"Symlink disallowed in parent snapshot dir: {cur_dir}"
                                    )
                                cur_dir.mkdir(exist_ok=True)
                                os.chmod(cur_dir, 0o700)
                            fd = os.open(
                                str(target_file),
                                os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                                0o400,
                            )
                            try:
                                os.write(fd, data)
                            finally:
                                os.close(fd)
                            total_bytes += len(data)
                finally:
                    with contextlib.suppress(OSError):
                        tar_path.unlink()

                staged[safe_pid] = dst_parent
        except BaseException:
            if created_root and root_initialized and not os.path.islink(root):
                shutil.rmtree(root, ignore_errors=True)
            raise

        if not root_initialized:
            return {}, None
        return staged, root

    def _build_local_exec_mounts(
        self,
        *,
        worktree_dir: Path | None = None,
        branch_id: str | None = None,
        role: str = "single",
        coord_mem_staging_root: Path | None = None,
    ) -> list[MountSpec]:
        prepared = self._resolve_prepared_splits()
        effective_wt = worktree_dir if worktree_dir is not None else self.paths.worktree_dir
        mounts: list[MountSpec] = [
            MountSpec(
                host_path=effective_wt,
                container_path="/workspace",
                read_only=False,
            )
        ]
        git_pointer = effective_wt / ".git"
        if git_pointer.is_file() and not os.path.islink(git_pointer):
            mounts.append(
                MountSpec(
                    host_path=Path("/dev/null"),
                    container_path="/workspace/.git",
                    read_only=True,
                )
            )
        train_dir = self._resolve_train_data_dir(prepared)
        if train_dir is not None:
            mounts.append(
                MountSpec(host_path=train_dir, container_path="/lab/data/train", read_only=True)
            )
        val_inputs_dir = self._resolve_public_val_inputs_dir(prepared)
        if val_inputs_dir is not None:
            mounts.append(
                MountSpec(
                    host_path=val_inputs_dir,
                    container_path="/lab/data/val_inputs",
                    read_only=True,
                )
            )
        records_dir = self._resolve_records_dir()
        if records_dir.is_dir():
            mounts.append(
                MountSpec(host_path=records_dir, container_path="/lab/records", read_only=True)
            )
        if self._task is not None and self._task.brief_path.exists():
            brief_target = "/lab/task" if self._task.brief_path.is_dir() else "/lab/task/brief.md"
            mounts.append(
                MountSpec(
                    host_path=self._task.brief_path,
                    container_path=brief_target,
                    read_only=True,
                )
            )
        ro_compute = self.paths.lab_home / "ro_docs" / "compute"
        if ro_compute.is_dir() and not os.path.islink(ro_compute):
            docs_dir: Path | None = ro_compute
        else:
            docs_dir = self._resolve_compute_docs_dir()
        if docs_dir is not None:
            docs_target = "/lab/compute/README.md" if docs_dir.is_file() else "/lab/compute"
            mounts.append(
                MountSpec(host_path=docs_dir, container_path=docs_target, read_only=True)
            )
        shared_dir = self.paths.shared_memory_dir
        if shared_dir.is_dir() and not os.path.islink(shared_dir):
            mounts.append(
                MountSpec(
                    host_path=shared_dir,
                    container_path="/lab/shared_memory",
                    read_only=True,
                )
            )
        priors_dir = self.paths.priors_dir
        if os.path.islink(priors_dir):
            raise SymlinkViolationError(f"Symlink disallowed at priors_dir: {priors_dir}")
        if priors_dir.is_dir():
            mounts.append(
                MountSpec(
                    host_path=priors_dir,
                    container_path="/lab/priors",
                    read_only=True,
                )
            )
        if role == "coordinator" and self._db is not None:
            staged_mems, _ = self._snapshot_branch_memory_dirs(
                staging_root=coord_mem_staging_root
            )
            for safe_bid, staged_mem_dir in sorted(staged_mems.items()):
                mounts.append(
                    MountSpec(
                        host_path=staged_mem_dir,
                        container_path=f"/lab/branches/{safe_bid}/memory",
                        read_only=True,
                    )
                )
        if branch_id is not None and self._db is not None:
            br = self._db.get_branch(branch_id)
            if br is not None and br.secondary_parent_ids:
                parent_commits: dict[str, str] = {}
                for sid in br.secondary_parent_ids:
                    commit = br.secondary_parent_commits.get(sid)
                    if not commit:
                        sec_rec = self._db.get_branch(sid)
                        commit = (
                            (sec_rec.head_commit or sec_rec.base_commit or "HEAD")
                            if sec_rec is not None
                            else "HEAD"
                        )
                    parent_commits[sid] = commit
                parent_stage_root = (
                    coord_mem_staging_root / "parents"
                    if coord_mem_staging_root is not None
                    else None
                )
                staged_parents, _ = self._snapshot_parent_code_dirs(
                    parent_commits,
                    staging_root=parent_stage_root,
                )
                for safe_pid, staged_parent_dir in sorted(staged_parents.items()):
                    mounts.append(
                        MountSpec(
                            host_path=staged_parent_dir,
                            container_path=f"/lab/parents/{safe_pid}",
                            read_only=True,
                        )
                    )
        return mounts

    def _resolve_live_log_poll_interval_s(self, backend: str) -> float | None:
        raw: float | None = self._live_log_poll_interval_s
        if raw is None:
            env_val = os.environ.get("WEAVE_LIVE_LOG_POLL_S")
            if env_val is not None and env_val.strip():
                with contextlib.suppress(ValueError):
                    raw = float(env_val.strip())
        if raw is None:
            raw = (
                _DEFAULT_LOCAL_LIVE_LOG_POLL_S
                if backend == "local"
                else _DEFAULT_REMOTE_LIVE_LOG_POLL_S
            )
        if not math.isfinite(raw) or raw <= 0.0:
            return None
        return max(0.05, float(raw))

    def _lease_ttl_payload(self, lease_id: str) -> dict[str, Any]:
        if self._global_db is None:
            return {}
        lease = self._global_db.get_lease(lease_id)
        if lease is None:
            return {}
        return compute_lease_ttl_fields(lease)

    def _write_live_job_state(
        self,
        job: _TrackedExecJob,
        status: JobStatus | None = None,
        *,
        log_offset: int | None = None,
    ) -> None:
        """Persist Zone 1 host telemetry metadata for a detached job (`0o600` atomic)."""
        with job.lock:
            is_terminal = status is not None and status.state in _TERMINAL_JOB_STATES
            if job.finalized and not is_terminal:
                return
            effective_offset = int(
                log_offset if log_offset is not None else job.telemetry_log_offset
            )
            state_val = status.state.value if status is not None else JobState.RUNNING.value
            now_iso = datetime.now(UTC).isoformat()
            gpu_stats_val = (
                dict(status.gpu_stats)
                if status is not None and isinstance(status.gpu_stats, Mapping)
                else None
            )
            started_iso = (
                status.started_at.isoformat()
                if status is not None and status.started_at is not None
                else job.started_at_utc.isoformat()
            )
            heartbeat_iso = (
                status.heartbeat_at.isoformat()
                if status is not None and status.heartbeat_at is not None
                else None
            )
            finished_iso = (
                status.finished_at.isoformat()
                if status is not None and status.finished_at is not None
                else (now_iso if is_terminal else None)
            )
            payload: dict[str, Any] = {
                "job_id": job.job_id,
                "lease_id": job.lease_id,
                "backend": job.backend,
                "gpu_shape": job.handle.gpu_shape,
                "cmd": list(job.cmd),
                "command_line": shlex.join(job.cmd) if job.cmd else "",
                "state": state_val,
                "started_at": started_iso,
                "heartbeat_at": heartbeat_iso,
                "updated_at": now_iso,
                "finished_at": finished_iso,
                "exit_code": status.exit_code if status is not None else None,
                "preempted": bool(status.preempted) if status is not None else False,
                "error": status.error if status is not None else None,
                "gpu_stats": gpu_stats_val,
                "log_offset": effective_offset,
                "checkpoint_dir": job.remote_ckpt_dir,
                "local_sync_dir": (
                    str(job.local_sync_dir) if job.local_sync_dir is not None else None
                ),
            }
            if job.branch_id is not None:
                payload["branch_id"] = job.branch_id
                payload["round_id"] = job.round_id
                payload["color_slot"] = job.color_slot
            state_path = self.paths.live_jobs_dir / f"{job.job_id}.json"
            with contextlib.suppress(OSError):
                self.paths.live_jobs_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
                atomic_write_text(
                    state_path,
                    json.dumps(payload, sort_keys=True, indent=2) + "\n",
                    mode=0o600,
                )

    def _append_live_job_log(self, job_id: str, chunk: bytes) -> None:
        """Append job log bytes to Zone 1 `live_jobs/<job_id>.log` (`0o600`, bounded 4 MiB)."""
        if not chunk:
            return
        log_path = self.paths.live_jobs_dir / f"{job_id}.log"
        with contextlib.suppress(OSError):
            self.paths.live_jobs_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
            cur_size = 0
            if os.path.lexists(log_path) and not os.path.islink(log_path):
                cur_size = log_path.stat().st_size
            if cur_size + len(chunk) > _MAX_LIVE_JOB_LOG_BYTES:
                # Preserve a rolling tail of recent epochs/steps within the 4 MiB cap.
                keep = b""
                if cur_size > 0:
                    rd_fd = os.open(log_path, os.O_RDONLY | os.O_NOFOLLOW)
                    try:
                        seek_pos = max(0, cur_size - _TRIM_LIVE_JOB_LOG_BYTES)
                        os.lseek(rd_fd, seek_pos, os.SEEK_SET)
                        raw_tail = bytearray()
                        while True:
                            part = os.read(rd_fd, 65536)
                            if not part:
                                break
                            raw_tail.extend(part)
                        keep = bytes(raw_tail)
                        if seek_pos > 0:
                            keep = _trim_partial_leading_line(keep)
                    finally:
                        os.close(rd_fd)
                combined = keep + chunk
                if len(combined) > _MAX_LIVE_JOB_LOG_BYTES:
                    combined = _trim_partial_leading_line(combined[-_MAX_LIVE_JOB_LOG_BYTES:])
                tmp_path = log_path.with_name(f".{log_path.name}.{secrets.token_hex(4)}.tmp")
                fd = os.open(
                    tmp_path,
                    os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW,
                    0o600,
                )
                replaced = False
                try:
                    os.fchmod(fd, 0o600)
                    _write_all(fd, combined)
                    os.fsync(fd)
                    os.close(fd)
                    fd = -1
                    os.replace(tmp_path, log_path)
                    replaced = True
                finally:
                    if fd >= 0:
                        with contextlib.suppress(OSError):
                            os.close(fd)
                    if not replaced:
                        with contextlib.suppress(OSError):
                            tmp_path.unlink(missing_ok=True)
                return

            fd = os.open(log_path, os.O_WRONLY | os.O_CREAT | os.O_APPEND | os.O_NOFOLLOW, 0o600)
            try:
                os.fchmod(fd, 0o600)
                _write_all(fd, chunk)
            finally:
                os.close(fd)

    def _stop_job_telemetry_poller(
        self, job: _TrackedExecJob, *, timeout_s: float = 1.5
    ) -> None:
        job.telemetry_stop.set()
        thr = job.telemetry_thread
        if thr is not None and thr.is_alive() and thr is not threading.current_thread():
            with contextlib.suppress(RuntimeError):
                thr.join(timeout=timeout_s)

    def _start_job_telemetry_poller(self, job: _TrackedExecJob) -> None:
        """Start lightweight host-side polling of a detached job's logs & status into Zone 1."""
        job.detached = True
        job.live_telemetry_enabled = True
        self._write_live_job_state(job, None, log_offset=0)
        self._publish_event(
            "job_telemetry",
            message=f"Detached job {job.job_id} started ({job.backend})",
            data={
                "job_id": job.job_id,
                "lease_id": job.lease_id,
                "backend": job.backend,
                "state": JobState.RUNNING.value,
                "log_offset": 0,
            },
            log_to_file=False,
            branch_id=job.branch_id,
            round_id=job.round_id,
        )
        interval_s = self._resolve_live_log_poll_interval_s(job.backend)
        if interval_s is None:
            return

        def _poll_loop() -> None:
            last_touch = time.monotonic()
            last_sig: tuple[Any, ...] | None = None
            first_tick = True
            while True:
                with job.lock:
                    if (
                        job.telemetry_stop.is_set()
                        or self._stop_requested
                        or job.cancelled
                        or job.finalized
                    ):
                        break
                wait_s = min(interval_s, 5.0) if first_tick else interval_s
                first_tick = False
                if job.telemetry_stop.wait(timeout=wait_s):
                    break
                with job.lock:
                    if (
                        job.telemetry_stop.is_set()
                        or self._stop_requested
                        or job.cancelled
                        or job.finalized
                    ):
                        break

                status: JobStatus | None = None
                try:
                    status = job.connector.poll(job.ref)
                except Exception as exc:
                    logger.debug(
                        "Live telemetry poll failed for job %s: %s", job.job_id, exc
                    )
                    continue

                is_terminal = status.state in _TERMINAL_JOB_STATES
                max_chunks = 8 if is_terminal else 4
                total_new_bytes = 0
                aborted = False
                for _ in range(max_chunks):
                    with job.lock:
                        if (
                            job.telemetry_stop.is_set()
                            or self._stop_requested
                            or job.cancelled
                            or job.finalized
                        ):
                            aborted = True
                            break
                        cur_offset = job.telemetry_log_offset
                    try:
                        chunk, next_offset = job.connector.tail_logs(
                            job.ref,
                            offset=cur_offset,
                            max_bytes=65536,
                        )
                    except Exception as exc:
                        logger.debug(
                            "Live telemetry log tail failed for job %s: %s", job.job_id, exc
                        )
                        break
                    with job.lock:
                        if (
                            job.telemetry_stop.is_set()
                            or self._stop_requested
                            or job.cancelled
                            or job.finalized
                        ):
                            aborted = True
                            break
                        if next_offset > job.telemetry_log_offset:
                            job.telemetry_log_offset = next_offset
                        if not chunk:
                            break
                        self._append_live_job_log(job.job_id, chunk)
                        total_new_bytes += len(chunk)
                    if len(chunk) < 65536:
                        break

                if aborted:
                    break

                with job.lock:
                    if (
                        job.telemetry_stop.is_set()
                        or self._stop_requested
                        or job.cancelled
                        or job.finalized
                    ):
                        break
                    cur_log_offset = job.telemetry_log_offset
                    self._write_live_job_state(job, status, log_offset=cur_log_offset)
                    gs = status.gpu_stats if isinstance(status.gpu_stats, Mapping) else None
                    cur_sig = (
                        status.state.value,
                        cur_log_offset,
                        gs.get("gpu_util_pct") if gs is not None else None,
                        gs.get("vram_used_mb") if gs is not None else None,
                    )
                    if total_new_bytes > 0 or cur_sig != last_sig or is_terminal:
                        last_sig = cur_sig
                        self._publish_event(
                            "job_telemetry",
                            message=f"Job {job.job_id}: {status.state.value}",
                            data={
                                "job_id": job.job_id,
                                "lease_id": job.lease_id,
                                "backend": job.backend,
                                "state": status.state.value,
                                "log_offset": cur_log_offset,
                                "bytes_appended": total_new_bytes,
                                "gpu_stats": dict(gs) if gs is not None else None,
                            },
                            log_to_file=False,
                            branch_id=job.branch_id,
                            round_id=job.round_id,
                        )

                if not is_terminal:
                    now_m = time.monotonic()
                    if (
                        not job.ephemeral_local
                        and now_m - last_touch >= min(30.0, float(self.policy.idle_reap_s) / 4.0)
                    ):
                        with contextlib.suppress(Exception):
                            self.lease_manager.touch_activity(job.lease_id)
                        last_touch = now_m
                else:
                    try:
                        self._finalize_detached_job_if_terminal(job, status, blocking=False)
                    except Exception as exc:
                        logger.warning(
                            "Auto-finalization stage-out error for detached job %s: %s",
                            job.job_id,
                            exc,
                        )
                    break

        thr = threading.Thread(
            target=_poll_loop,
            name=f"weave-job-telemetry-{job.job_id}",
            daemon=True,
        )
        job.telemetry_thread = thr
        thr.start()

    def _finalize_detached_job_if_terminal(
        self,
        job: _TrackedExecJob,
        status: JobStatus,
        *,
        blocking: bool = True,
    ) -> bool:
        """Atomically stage-out downloads and finalize a terminal detached job exactly once."""
        if status.state not in _TERMINAL_JOB_STATES:
            return False
        acquired = job.finalize_lock.acquire(blocking=blocking)
        if not acquired:
            return False
        try:
            with job.lock:
                if job.finalized:
                    return False
                job.finalizing = True
            try:
                if status.state == JobState.SUCCEEDED and job.backend != "local":
                    anchor = (
                        job.worktree_dir
                        if job.worktree_dir is not None
                        else self.paths.worktree_dir
                    )
                    for remote_src, local_dl in job.resolved_downloads:
                        dir_fd = open_dir_nofollow(
                            local_dl.parent, create=True, anchor_root=anchor
                        )
                        os.close(dir_fd)
                        _call_stage_out(
                            job.connector,
                            job.handle,
                            remote_src,
                            local_dl,
                            anchor_root=anchor,
                        )
            finally:
                try:
                    self._finalize_exec_job(
                        job,
                        status,
                        sync_final_mirror=(status.state == JobState.SUCCEEDED),
                    )
                finally:
                    with job.lock:
                        job.finalizing = False
            return True
        finally:
            job.finalize_lock.release()

    def has_active_local_worktree_writer(self, worktree_dir: Path) -> bool:
        """Return True if any live local job currently holds RW access to `worktree_dir`."""
        target = worktree_dir.expanduser().resolve()
        with self._jobs_lock:
            tracked_jobs = list(self._jobs.values())
        for job in tracked_jobs:
            if job.backend != "local":
                continue
            with job.lock:
                if job.finalized or job.cancelled:
                    continue
            job_wt = (
                job.worktree_dir if job.worktree_dir is not None else self.paths.worktree_dir
            ).expanduser().resolve()
            if job_wt != target:
                continue
            # If the OS process already finished before the poller ticked, auto-finalize it.
            try:
                status = job.connector.poll(job.ref)
            except Exception:
                return True
            if status.state in _TERMINAL_JOB_STATES:
                with contextlib.suppress(Exception):
                    self._finalize_detached_job_if_terminal(job, status, blocking=True)
                continue
            return True
        return False

    def _finalize_exec_job(
        self,
        job: _TrackedExecJob,
        status: JobStatus,
        *,
        sync_final_mirror: bool = False,
    ) -> float:
        self._stop_job_telemetry_poller(job, timeout_s=1.5)
        drained_bytes = 0
        if job.detached:
            for _ in range(32):
                with job.lock:
                    if job.finalized or job.cancelled or self._stop_requested:
                        break
                    cur_offset = job.telemetry_log_offset
                try:
                    chunk, next_offset = job.connector.tail_logs(
                        job.ref,
                        offset=cur_offset,
                        max_bytes=65536,
                    )
                except Exception as exc:
                    logger.debug(
                        "Final telemetry log drain failed for job %s: %s", job.job_id, exc
                    )
                    break
                with job.lock:
                    if job.finalized or job.cancelled or self._stop_requested:
                        break
                    if next_offset > job.telemetry_log_offset:
                        job.telemetry_log_offset = next_offset
                    if not chunk:
                        break
                    self._append_live_job_log(job.job_id, chunk)
                    drained_bytes += len(chunk)
                if len(chunk) < 65536:
                    break

        if job.mirror_worker is not None:
            with job.lock:
                should_sync_mirror = (
                    sync_final_mirror
                    and status.state == JobState.SUCCEEDED
                    and not job.cancelled
                    and not job.finalized
                    and not self._stop_requested
                )
            if should_sync_mirror:
                with contextlib.suppress(Exception):
                    job.mirror_worker.sync_once()
            with contextlib.suppress(Exception):
                job.mirror_worker.stop(timeout_s=2.0)

        transitioned_finalized = False
        final_log_offset = 0
        with job.lock:
            elapsed_hr = max(0.0, (time.monotonic() - job.started_at) / 3600.0)
            job_cost = elapsed_hr * job.handle.burn_rate_per_hr
            if not job.finalized:
                transitioned_finalized = True
                if job.detached or job.live_telemetry_enabled:
                    self._write_live_job_state(job, status, log_offset=job.telemetry_log_offset)
                final_log_offset = job.telemetry_log_offset
                job.finalized = True
                if job.ephemeral_local:
                    with contextlib.suppress(Exception):
                        job.connector.terminate(job.handle)
                elif status.state == JobState.PREEMPTED:
                    terminated = False
                    with contextlib.suppress(Exception):
                        terminated = bool(
                            self.lease_manager.terminate_lease(
                                job.lease_id,
                                final_state=LeaseState.PREEMPTED,
                                estimated_cost=job_cost,
                            )
                        )
                    if not terminated:
                        with contextlib.suppress(Exception):
                            self.lease_manager.end_job(
                                job.lease_id,
                                job.job_id,
                                estimated_cost=None,
                            )
                else:
                    with contextlib.suppress(Exception):
                        self.lease_manager.end_job(
                            job.lease_id,
                            job.job_id,
                            estimated_cost=job_cost,
                        )
                if job.staging_dir is not None and not os.path.islink(job.staging_dir):
                    shutil.rmtree(job.staging_dir, ignore_errors=True)
                    job.staging_dir = None
        if (
            transitioned_finalized
            and job.branch_id is not None
            and job.round_id is not None
            and job.backend != "local"
            and self._portfolio is not None
        ):
            with contextlib.suppress(Exception):
                self._portfolio.persist_round_cost_spent(job.branch_id, job.round_id)

        if transitioned_finalized and (job.detached or job.live_telemetry_enabled):
            gs = status.gpu_stats if isinstance(status.gpu_stats, Mapping) else None
            self._publish_event(
                "job_telemetry",
                message=f"Job {job.job_id}: {status.state.value}",
                data={
                    "job_id": job.job_id,
                    "lease_id": job.lease_id,
                    "backend": job.backend,
                    "state": status.state.value,
                    "log_offset": final_log_offset,
                    "bytes_appended": drained_bytes,
                    "gpu_stats": dict(gs) if gs is not None else None,
                },
                log_to_file=False,
                branch_id=job.branch_id,
                round_id=job.round_id,
            )
        return job_cost

    def _assert_job_access(self, job: _TrackedExecJob, auth_ctx: BrokerTokenContext) -> None:
        """Enforce cross-branch job ownership isolation on status/logs/cancel."""
        if auth_ctx.role == "branch":
            if job.branch_id != auth_ctx.branch_id:
                raise PermissionError(
                    f"Branch {auth_ctx.branch_id!r} cannot access job {job.job_id!r} "
                    "owned by another branch"
                )
        elif auth_ctx.role == "coordinator" and job.branch_id is not None:
            raise PermissionError(
                f"Coordinator cannot control branch job {job.job_id!r} "
                f"(owned by branch {job.branch_id!r})"
            )

    def _handle_exec_status(
        self, params: dict[str, Any], auth_ctx: BrokerTokenContext
    ) -> dict[str, Any]:
        job_id = str(params.get("job_id", "")).strip()
        if not job_id:
            raise ValueError("exec status requires non-empty 'job_id'")
        with self._jobs_lock:
            job = self._jobs.get(job_id)
        if job is None:
            raise KeyError(f"Unknown job_id: {job_id}")
        self._assert_job_access(job, auth_ctx)
        status = job.connector.poll(job.ref)
        if status.state in _TERMINAL_JOB_STATES:
            self._finalize_detached_job_if_terminal(job, status, blocking=True)
        else:
            if not job.ephemeral_local:
                with contextlib.suppress(Exception):
                    self.lease_manager.touch_activity(job.lease_id)
            if job.detached:
                self._write_live_job_state(job, status)
        payload = status.model_dump(mode="json")
        payload["lease_id"] = job.lease_id
        payload["backend"] = job.backend
        payload.update(self._lease_ttl_payload(job.lease_id))
        return payload

    def _handle_exec_logs(
        self, params: dict[str, Any], auth_ctx: BrokerTokenContext
    ) -> dict[str, Any]:
        job_id = str(params.get("job_id", "")).strip()
        if not job_id:
            raise ValueError("exec logs requires non-empty 'job_id'")
        offset = int(params.get("offset", 0))
        max_bytes = int(params.get("max_bytes", 65536))
        with self._jobs_lock:
            job = self._jobs.get(job_id)
        if job is None:
            raise KeyError(f"Unknown job_id: {job_id}")
        self._assert_job_access(job, auth_ctx)
        chunk, next_offset = job.connector.tail_logs(job.ref, offset=offset, max_bytes=max_bytes)
        return {
            "job_id": job_id,
            "output": chunk.decode("utf-8", errors="replace"),
            "offset": next_offset,
            "next_offset": next_offset,
            "bytes": len(chunk),
        }

    def _cancel_tracked_job(self, job: _TrackedExecJob) -> bool:
        """Cancel and finalize a single tracked job; return True if newly cancelled."""
        with job.lock:
            if job.finalized:
                return False
            job.cancelled = True
            job.telemetry_stop.set()
        try:
            if job.mirror_worker is not None:
                with contextlib.suppress(Exception):
                    job.mirror_worker.stop(timeout_s=2.0)

            cancel_fn = getattr(job.connector, "cancel_job", None)
            clean_fn = getattr(job.connector, "clean_remote_pgids", None)
            if callable(cancel_fn):
                cancel_fn(job.ref)
            elif callable(clean_fn):
                clean_fn(job.handle)
            elif job.ephemeral_local:
                with contextlib.suppress(Exception):
                    job.connector.terminate(job.handle)
            else:
                self.lease_manager.terminate_lease(job.lease_id, final_state=LeaseState.TERMINATED)
        finally:
            with job.finalize_lock:
                self._finalize_exec_job(
                    job,
                    JobStatus(job_id=job.job_id, state=JobState.CANCELLED, exit_code=-15),
                    sync_final_mirror=False,
                )
        return True

    def cancel_branch_jobs(self, branch_id: str) -> int:
        """Cancel and finalize all live tracked exec jobs belonging to `branch_id`."""
        safe_branch = validate_branch_id(branch_id)
        with self._jobs_lock:
            branch_jobs = [j for j in self._jobs.values() if j.branch_id == safe_branch]
        cancelled_count = 0
        for job in branch_jobs:
            with job.lock:
                if job.finalized:
                    continue
            try:
                if self._cancel_tracked_job(job):
                    cancelled_count += 1
            except Exception as exc:
                logger.warning(
                    "Failed to cancel branch %s job %s: %s",
                    safe_branch,
                    job.job_id,
                    exc,
                )
        return cancelled_count

    def _handle_exec_cancel(
        self, params: dict[str, Any], auth_ctx: BrokerTokenContext | None = None
    ) -> dict[str, Any]:
        job_id = str(params.get("job_id", "")).strip()
        if not job_id:
            raise ValueError("exec cancel requires non-empty 'job_id'")
        with self._jobs_lock:
            job = self._jobs.get(job_id)
        if job is None:
            raise KeyError(f"Unknown job_id: {job_id}")
        if auth_ctx is not None:
            self._assert_job_access(job, auth_ctx)
        self._cancel_tracked_job(job)
        return {"job_id": job_id, "cancelled": True, "state": JobState.CANCELLED.value}

    @staticmethod
    def _coerce_path_list(raw: Any) -> list[str]:
        if isinstance(raw, str):
            return [raw] if raw.strip() else []
        if isinstance(raw, Sequence):
            return [str(item) for item in raw]
        return []

    def _prepare_exec_transfer_specs(
        self,
        params: dict[str, Any],
        *,
        backend: str,
        worktree_dir: Path | None = None,
    ) -> tuple[list[tuple[str, Path]], list[tuple[str, str | None]], str | None, str | None]:
        effective_wt = worktree_dir if worktree_dir is not None else self.paths.worktree_dir
        wt_resolved = effective_wt.expanduser().resolve()
        resolved_uploads: list[tuple[str, Path]] = []
        for rel in self._coerce_path_list(params.get("upload")):
            local_up = _resolve_worktree_subpath(rel, effective_wt)
            if not os.path.lexists(local_up):
                raise FileNotFoundError(f"Upload path not found in worktree: {rel}")
            rel_posix = local_up.relative_to(wt_resolved).as_posix()
            resolved_uploads.append((rel_posix, local_up))

        validated_downloads: list[tuple[str, str | None]] = []
        for item in self._coerce_path_list(params.get("download")):
            remote_spec, local_spec = _split_download_spec(item)
            norm_remote = _validate_remote_posix_path(remote_spec)
            if norm_remote == "/":
                raise PathContainmentError(f"Cannot download filesystem root: {item!r}")
            if local_spec is not None:
                _resolve_worktree_subpath(local_spec, effective_wt)
            elif (
                not norm_remote.startswith("/")
                or norm_remote == "/workspace"
                or norm_remote.startswith("/workspace/")
            ):
                _resolve_worktree_subpath(norm_remote, effective_wt)
            else:
                base_name = PurePosixPath(norm_remote).name
                if not base_name or base_name in {".", ".."}:
                    raise PathContainmentError(
                        f"Cannot derive safe local filename from download path: {item!r}"
                    )
                _resolve_worktree_subpath(base_name, effective_wt)
            validated_downloads.append((norm_remote, local_spec))

        ckpt_dir_raw = params.get("checkpoint_dir")
        ckpt_spec: str | None = None
        if ckpt_dir_raw is not None and str(ckpt_dir_raw).strip():
            ckpt_spec = _validate_remote_posix_path(str(ckpt_dir_raw).strip())
            if ckpt_spec == "/":
                raise PathContainmentError("checkpoint_dir cannot be '/'")

        sync_dir_raw = params.get("sync_dir")
        sync_spec: str | None = None
        if sync_dir_raw is not None and str(sync_dir_raw).strip() and backend != "local":
            sync_clean = str(sync_dir_raw).strip()
            _resolve_worktree_subpath(sync_clean, effective_wt)
            sync_spec = sync_clean

        return resolved_uploads, validated_downloads, ckpt_spec, sync_spec

    def _resolve_exec_transfers_for_handle(
        self,
        *,
        backend: str,
        handle: WorkerHandle,
        download_specs: Sequence[tuple[str, str | None]],
        ckpt_spec: str | None,
        sync_spec: str | None,
        worktree_dir: Path | None = None,
        remote_work_dir: str | None = None,
    ) -> tuple[list[tuple[str, Path]], str | None, Path | None]:
        effective_wt = worktree_dir if worktree_dir is not None else self.paths.worktree_dir
        work_dir = (
            (remote_work_dir or handle.work_dir) if backend != "local" else "/workspace"
        )
        work_base = _validate_remote_posix_path(work_dir).rstrip("/")

        resolved_downloads: list[tuple[str, Path]] = []
        for norm_remote, local_spec in download_specs:
            remote_src = (
                _resolve_remote_posix_against_workdir(norm_remote, work_dir=work_dir)
                if backend != "local"
                else norm_remote
            )
            if local_spec is not None:
                local_dl = _resolve_worktree_subpath(local_spec, effective_wt)
            elif (
                not norm_remote.startswith("/")
                or norm_remote == "/workspace"
                or norm_remote.startswith("/workspace/")
            ):
                local_dl = _resolve_worktree_subpath(norm_remote, effective_wt)
            elif work_base and remote_src.startswith(work_base + "/"):
                local_dl = _resolve_worktree_subpath(
                    remote_src.removeprefix(work_base + "/"),
                    effective_wt,
                )
            else:
                local_dl = _resolve_worktree_subpath(
                    PurePosixPath(remote_src).name,
                    effective_wt,
                )
            resolved_downloads.append((remote_src, local_dl))

        remote_ckpt_dir: str | None = None
        local_sync_dir: Path | None = None
        if ckpt_spec is not None:
            remote_ckpt_dir = (
                _resolve_remote_posix_against_workdir(ckpt_spec, work_dir=work_dir)
                if backend != "local"
                else ckpt_spec
            )
            if backend != "local":
                if sync_spec is not None:
                    local_sync_dir = _resolve_worktree_subpath(sync_spec, effective_wt)
                elif (
                    not ckpt_spec.startswith("/")
                    or ckpt_spec == "/workspace"
                    or ckpt_spec.startswith("/workspace/")
                ):
                    local_sync_dir = _resolve_worktree_subpath(ckpt_spec, effective_wt)
                elif work_base and remote_ckpt_dir.startswith(work_base + "/"):
                    local_sync_dir = _resolve_worktree_subpath(
                        remote_ckpt_dir.removeprefix(work_base + "/"),
                        effective_wt,
                    )
                else:
                    local_sync_dir = _resolve_worktree_subpath(
                        PurePosixPath(remote_ckpt_dir).name or "checkpoints",
                        effective_wt,
                    )

        return resolved_downloads, remote_ckpt_dir, local_sync_dir

    def _build_exec_job_spec(
        self,
        *,
        job_id: str,
        cmd: list[str],
        params: dict[str, Any],
        backend: str,
        detach: bool,
        connector: ComputeConnector,
        handle: WorkerHandle,
        prepared: PreparedSplitFiles | None,
        resolved_uploads: list[tuple[str, Path]],
        remote_ckpt_dir: str | None,
        local_sync_dir: Path | None = None,
        worktree_dir: Path | None = None,
        branch_id: str | None = None,
        remote_work_dir: str | None = None,
        role: str = "single",
        coord_mem_staging_root: Path | None = None,
    ) -> JobSpec:
        effective_wt = worktree_dir if worktree_dir is not None else self.paths.worktree_dir
        effective_remote_wd = remote_work_dir or handle.work_dir
        job_env = dict(params.get("env") or {})
        job_env.setdefault("WEAVE_LAB_ID", self.policy.lab_id)
        job_env.setdefault("WEAVE_JOB_ID", job_id)
        if branch_id is not None:
            job_env.setdefault("WEAVE_BRANCH_ID", branch_id)

        if backend == "local":
            use_egress = (
                self.egress_sock.exists()
                and self.effective_egress_profile != EgressProfile.OFFLINE
            )
            relay_python = (
                "python3"
                if self._sandbox is not None and getattr(self._sandbox, "name", None) == "apptainer"
                else None
            )
            effective_cmd = (
                wrap_zone2_relay_command(
                    cmd,
                    has_egress=True,
                    has_llm_relay=False,
                    python_exe=relay_python,
                )
                if use_egress
                else cmd
            )
            local_scratch = (
                self.paths.scratch_dir / f"local_exec_{branch_id}"
                if branch_id is not None
                else self.paths.scratch_dir / "local_exec"
            )
            return JobSpec(
                job_id=job_id,
                cmd=effective_cmd,
                cwd=str(params.get("cwd") or "/workspace"),
                env=job_env,
                detach=detach,
                heartbeat_s=45,
                idle_self_destruct_s=self.policy.idle_reap_s,
                hard_ttl_s=self.policy.hard_ttl_s,
                checkpoint_dir=remote_ckpt_dir,
                mounts=self._build_local_exec_mounts(
                    worktree_dir=effective_wt,
                    branch_id=branch_id,
                    role=role,
                    coord_mem_staging_root=coord_mem_staging_root,
                ),
                network_none=True,
                egress_sock=self.egress_sock if use_egress else None,
                scratch_dir=local_scratch,
            )

        sync_dirs_to_exclude: list[Path] = []
        if local_sync_dir is not None:
            sync_dirs_to_exclude.append(local_sync_dir)
        with self._jobs_lock:
            for existing_job in self._jobs.values():
                if (
                    branch_id is not None
                    and existing_job.branch_id is not None
                    and existing_job.branch_id != branch_id
                ):
                    continue
                if existing_job.local_sync_dir is not None:
                    sync_dirs_to_exclude.append(existing_job.local_sync_dir)
        if self._db is not None:
            for mirror in self._db.list_checkpoint_mirrors(branch_id=branch_id):
                if mirror.local_path:
                    sync_dirs_to_exclude.append(Path(mirror.local_path))

        stage_excludes = resolve_workspace_stage_excludes(
            effective_wt,
            extra_sync_dirs=sync_dirs_to_exclude,
        )
        connector.stage_in(
            handle,
            effective_wt,
            effective_remote_wd,
            exclude_dirs=stage_excludes,
        )
        self.lease_manager.touch_activity(handle.lease_id)
        train_dir = self._resolve_train_data_dir(prepared)
        if train_dir is not None and train_dir.is_dir():
            remote_train = posixpath.join(effective_remote_wd, "data", "train")
            connector.stage_in(
                handle,
                train_dir,
                remote_train,
                cache_sha256=prepared.dataset_sha256 if prepared is not None else None,
            )
            self.lease_manager.touch_activity(handle.lease_id)
            job_env.setdefault("WEAVE_TRAIN_DATA_DIR", remote_train)
        for rel_posix, local_up in resolved_uploads:
            remote_up = _resolve_remote_posix_against_workdir(
                rel_posix, work_dir=effective_remote_wd
            )
            connector.stage_in(
                handle,
                local_up,
                remote_up,
            )
            self.lease_manager.touch_activity(handle.lease_id)
        raw_cwd = params.get("cwd")
        remote_cwd = (
            _resolve_remote_posix_against_workdir(str(raw_cwd), work_dir=effective_remote_wd)
            if raw_cwd is not None and str(raw_cwd).strip()
            else effective_remote_wd
        )
        if backend == "local_gpu":
            use_egress = (
                self.egress_sock.exists()
                and self.effective_egress_profile != EgressProfile.OFFLINE
            )
            relay_python = (
                "python3"
                if self._sandbox is not None
                and getattr(self._sandbox, "name", None) == "apptainer"
                else None
            )
            effective_cmd = (
                wrap_zone2_relay_command(
                    cmd,
                    has_egress=True,
                    has_llm_relay=False,
                    python_exe=relay_python,
                )
                if use_egress
                else cmd
            )
            gpu_mounts: list[MountSpec] = []
            if train_dir is not None and train_dir.is_dir():
                gpu_mounts.append(
                    MountSpec(
                        host_path=train_dir,
                        container_path="/lab/data/train",
                        read_only=True,
                    )
                )
            gpu_scratch = (
                self.paths.scratch_dir / f"local_gpu_exec_{branch_id}"
                if branch_id is not None
                else self.paths.scratch_dir / "local_gpu_exec"
            )
            return JobSpec(
                job_id=job_id,
                cmd=effective_cmd,
                cwd=remote_cwd,
                env=job_env,
                detach=detach,
                heartbeat_s=45,
                idle_self_destruct_s=self.policy.idle_reap_s,
                hard_ttl_s=self.policy.hard_ttl_s,
                checkpoint_dir=remote_ckpt_dir,
                mounts=gpu_mounts,
                network_none=True,
                egress_sock=self.egress_sock if use_egress else None,
                scratch_dir=gpu_scratch,
            )

        return JobSpec(
            job_id=job_id,
            cmd=cmd,
            cwd=remote_cwd,
            env=job_env,
            detach=detach,
            heartbeat_s=45,
            idle_self_destruct_s=self.policy.idle_reap_s,
            hard_ttl_s=self.policy.hard_ttl_s,
            checkpoint_dir=remote_ckpt_dir,
            network_none=(
                backend == "slurm" and self.effective_egress_profile == EgressProfile.OFFLINE
            ),
        )

    def _start_checkpoint_mirror(
        self,
        *,
        connector: ComputeConnector,
        handle: WorkerHandle,
        job_id: str,
        remote_ckpt_dir: str,
        local_sync_dir: Path,
        interval_s: float | None = None,
        branch_id: str | None = None,
        worktree_dir: Path | None = None,
    ) -> CheckpointMirrorWorker:
        mirror_archive_dir = self.paths.mirrors_dir / job_id
        effective_wt = worktree_dir if worktree_dir is not None else self.paths.worktree_dir
        eff_interval_s = (
            float(interval_s)
            if interval_s is not None
            else float(self.policy.checkpoint_sync_interval_s)
        )
        lease_expires_at_mono: float | None = None
        if self._global_db is not None:
            lease_rec = self._global_db.get_lease(handle.lease_id)
            if lease_rec is not None and lease_rec.backend != "local" and lease_rec.hard_ttl_s > 0:
                ttl_info = compute_lease_ttl_fields(lease_rec)
                lease_expires_at_mono = time.monotonic() + float(ttl_info["remaining_ttl_s"])

        def _tagged_on_mirror(record: CheckpointMirrorRecord) -> None:
            if branch_id is not None and record.branch_id is None:
                record = record.model_copy(update={"branch_id": branch_id})
            self._on_checkpoint_mirror(record)

        create_mirror_fn = getattr(connector, "create_checkpoint_mirror_worker", None)
        if callable(create_mirror_fn):
            extra_mirror_kwargs: dict[str, Any] = {}
            with contextlib.suppress(TypeError, ValueError):
                sig = inspect.signature(create_mirror_fn)
                if "lease_expires_at_mono" in sig.parameters:
                    extra_mirror_kwargs["lease_expires_at_mono"] = lease_expires_at_mono
                if "pre_expiry_sync_s" in sig.parameters:
                    extra_mirror_kwargs["pre_expiry_sync_s"] = float(LEASE_PRE_EXPIRY_SYNC_S)
                if "anchor_root" in sig.parameters:
                    extra_mirror_kwargs["anchor_root"] = effective_wt
            worker = create_mirror_fn(
                handle,
                remote_ckpt_dir,
                local_sync_dir,
                mirror_archive_dir,
                interval_s=eff_interval_s,
                keep_last=int(self.policy.checkpoint_mirror_keep_last),
                job_id=job_id,
                lab_id=self.policy.lab_id,
                on_mirror=_tagged_on_mirror,
                **extra_mirror_kwargs,
            )
            assert isinstance(worker, CheckpointMirrorWorker)
        else:
            worker = CheckpointMirrorWorker(
                interval_s=eff_interval_s,
                remote_probe_fn=_build_remote_checkpoint_probe(
                    connector, handle, remote_ckpt_dir
                ),
                pull_fn=lambda staging_dir: connector.stage_out(
                    handle, remote_ckpt_dir, staging_dir
                ),
                local_target_dir=local_sync_dir,
                mirror_archive_dir=mirror_archive_dir,
                keep_last=int(self.policy.checkpoint_mirror_keep_last),
                on_mirror=_tagged_on_mirror,
                lab_id=self.policy.lab_id,
                job_id=job_id,
                lease_id=handle.lease_id,
                remote_path=remote_ckpt_dir,
                lease_expires_at_mono=lease_expires_at_mono,
                pre_expiry_sync_s=float(LEASE_PRE_EXPIRY_SYNC_S),
                anchor_root=effective_wt,
            )
        worker.start()
        return worker

    def _await_sync_exec(
        self,
        tracked: _TrackedExecJob,
        *,
        timeout_raw: Any,
        resolved_downloads: list[tuple[str, Path]],
    ) -> tuple[JobStatus, bytes, float]:
        deadline = time.monotonic() + float(timeout_raw) if timeout_raw is not None else None
        collected = bytearray()
        offset = 0
        final_status: JobStatus | None = None
        last_touch = time.monotonic()
        last_telemetry_emit = time.monotonic()
        last_emitted_offset = 0
        last_telemetry_sig: tuple[Any, ...] | None = None

        with tracked.lock:
            tracked.live_telemetry_enabled = True
        self._write_live_job_state(tracked, None, log_offset=0)
        self._publish_event(
            "job_telemetry",
            message=f"Job {tracked.job_id} started ({tracked.backend})",
            data={
                "job_id": tracked.job_id,
                "lease_id": tracked.lease_id,
                "backend": tracked.backend,
                "state": JobState.RUNNING.value,
                "log_offset": 0,
            },
            log_to_file=False,
            branch_id=tracked.branch_id,
            round_id=tracked.round_id,
        )

        try:
            while True:
                if self._stop_requested or tracked.cancelled:
                    self._handle_exec_cancel({"job_id": tracked.job_id})
                    raise ConnectorCancelledError(
                        f"Job {tracked.job_id} aborted due to campaign stop"
                    )

                new_bytes = 0
                with contextlib.suppress(ConnectorError, OSError):
                    chunk, offset = tracked.connector.tail_logs(
                        tracked.ref, offset=offset, max_bytes=65536
                    )
                    if chunk:
                        collected.extend(chunk)
                        new_bytes = len(chunk)
                        with tracked.lock:
                            if offset > tracked.telemetry_log_offset:
                                tracked.telemetry_log_offset = offset
                            self._append_live_job_log(tracked.job_id, chunk)

                st = tracked.connector.poll(tracked.ref)
                if st.state in _TERMINAL_JOB_STATES:
                    final_status = st
                    break

                now = time.monotonic()
                gs = st.gpu_stats if isinstance(st.gpu_stats, Mapping) else None
                cur_sig = (
                    st.state.value,
                    gs.get("gpu_util_pct") if gs is not None else None,
                    gs.get("vram_used_mb") if gs is not None else None,
                )
                has_unemitted_log = offset > last_emitted_offset
                emit_interval_s = 0.5
                should_emit = (
                    (
                        has_unemitted_log
                        and (
                            last_emitted_offset == 0
                            or now - last_telemetry_emit >= emit_interval_s
                        )
                    )
                    or cur_sig != last_telemetry_sig
                    or (now - last_telemetry_emit >= 5.0)
                )
                if should_emit:
                    with tracked.lock:
                        if offset > tracked.telemetry_log_offset:
                            tracked.telemetry_log_offset = offset
                        cur_log_offset = tracked.telemetry_log_offset
                    self._write_live_job_state(tracked, st, log_offset=cur_log_offset)
                    bytes_delta = max(0, cur_log_offset - last_emitted_offset)
                    last_emitted_offset = cur_log_offset
                    last_telemetry_emit = now
                    last_telemetry_sig = cur_sig
                    self._publish_event(
                        "job_telemetry",
                        message=f"Job {tracked.job_id}: {st.state.value}",
                        data={
                            "job_id": tracked.job_id,
                            "lease_id": tracked.lease_id,
                            "backend": tracked.backend,
                            "state": st.state.value,
                            "log_offset": cur_log_offset,
                            "bytes_appended": max(bytes_delta, new_bytes),
                            "gpu_stats": dict(gs) if gs is not None else None,
                        },
                        log_to_file=False,
                        branch_id=tracked.branch_id,
                        round_id=tracked.round_id,
                    )

                if deadline is not None and now >= deadline:
                    self._handle_exec_cancel({"job_id": tracked.job_id})
                    raise TimeoutError(f"Job {tracked.job_id} timed out")
                if (
                    not tracked.ephemeral_local
                    and now - last_touch >= min(30.0, float(self.policy.idle_reap_s) / 4.0)
                ):
                    self.lease_manager.touch_activity(tracked.lease_id)
                    last_touch = now

                poll_sleep_s = max(
                    self._exec_poll_interval_s,
                    float(getattr(tracked.connector, "recommended_poll_interval_s", 0.0) or 0.0),
                )
                time.sleep(poll_sleep_s)

            with contextlib.suppress(ConnectorError, OSError):
                while True:
                    chunk, offset = tracked.connector.tail_logs(
                        tracked.ref, offset=offset, max_bytes=65536
                    )
                    if not chunk:
                        break
                    collected.extend(chunk)
                    with tracked.lock:
                        if offset > tracked.telemetry_log_offset:
                            tracked.telemetry_log_offset = offset
                        self._append_live_job_log(tracked.job_id, chunk)

            with tracked.finalize_lock:
                with tracked.lock:
                    already_finalized = tracked.finalized
                    if not already_finalized:
                        tracked.finalizing = True
                if not already_finalized:
                    try:
                        if final_status.state == JobState.SUCCEEDED and tracked.backend != "local":
                            anchor = (
                                tracked.worktree_dir
                                if tracked.worktree_dir is not None
                                else self.paths.worktree_dir
                            )
                            for remote_src, local_dl in resolved_downloads:
                                dir_fd = open_dir_nofollow(
                                    local_dl.parent, create=True, anchor_root=anchor
                                )
                                os.close(dir_fd)
                                _call_stage_out(
                                    tracked.connector,
                                    tracked.handle,
                                    remote_src,
                                    local_dl,
                                    anchor_root=anchor,
                                )
                    finally:
                        try:
                            job_cost = self._finalize_exec_job(
                                tracked,
                                final_status,
                                sync_final_mirror=(final_status.state == JobState.SUCCEEDED),
                            )
                        finally:
                            with tracked.lock:
                                tracked.finalizing = False
                else:
                    job_cost = self._finalize_exec_job(
                        tracked,
                        final_status,
                        sync_final_mirror=False,
                    )
        except BaseException:
            self._finalize_exec_job(
                tracked,
                final_status or JobStatus(job_id=tracked.job_id, state=JobState.CANCELLED),
                sync_final_mirror=(
                    final_status is not None and final_status.state == JobState.SUCCEEDED
                ),
            )
            raise
        assert final_status is not None
        return final_status, bytes(collected), job_cost

    def handle_portfolio(self, params: dict[str, Any]) -> dict[str, Any]:
        """Handle Coordinator-only `weave portfolio` RPC actions."""
        self.verify_integrity()
        auth_ctx = self._resolve_request_auth(params)
        if auth_ctx.role != "coordinator":
            raise PermissionError(
                "Unauthorized: coordinator role required for portfolio operations"
            )
        if self._portfolio is None:
            self._portfolio = PortfolioOrchestrator(self)
        return self._portfolio.handle_portfolio(params)

    def _handle_exec_cancel_wait(
        self, params: dict[str, Any], auth_ctx: BrokerTokenContext
    ) -> dict[str, Any]:
        request_id = str(params.get("request_id") or "").strip()
        if not request_id:
            raise ValueError("cancel_wait requires non-empty 'request_id'")
        wait_key = self._scope_wait_key(request_id, auth_ctx)
        with self._waits_lock:
            wait_stop = self._wait_stops.get(wait_key)
            if wait_stop is None:
                for owner_role, owner_branch, owner_raw_id in self._wait_owners.values():
                    if owner_raw_id == request_id and (
                        owner_role != auth_ctx.role or owner_branch != auth_ctx.branch_id
                    ):
                        raise PermissionError(
                            f"Caller ({auth_ctx.role}, branch={auth_ctx.branch_id!r}) "
                            f"cannot cancel capacity wait {request_id!r} owned by another caller"
                        )
            cancelled = wait_stop is not None
            if wait_stop is not None:
                wait_stop.set()
        return {
            "ok": True,
            "action": "cancel_wait",
            "request_id": request_id,
            "cancelled": cancelled,
        }

    def handle_exec(self, params: dict[str, Any]) -> dict[str, Any]:
        """Handle `weave exec` (`run`, `status`, `logs`, `cancel`, `cancel_wait`)."""
        self.verify_integrity()
        auth_ctx = self._resolve_request_auth(params)
        action = str(params.get("action") or params.get("op") or "run").strip().lower()
        if action == "status":
            return self._handle_exec_status(params, auth_ctx)
        if action == "logs":
            return self._handle_exec_logs(params, auth_ctx)
        if action == "cancel":
            return self._handle_exec_cancel(params, auth_ctx)
        if action == "cancel_wait":
            return self._handle_exec_cancel_wait(params, auth_ctx)
        if action != "run":
            raise ValueError(f"Unsupported exec action: {action!r}")

        if self._stop_requested:
            raise ConnectorCancelledError("Campaign stop requested; refusing new job execution")

        raw_cmd = params.get("cmd")
        if isinstance(raw_cmd, str):
            cmd = ["bash", "-lc", raw_cmd] if raw_cmd.strip() else []
        elif isinstance(raw_cmd, Sequence):
            cmd = [str(tok) for tok in raw_cmd]
        else:
            cmd = []
        if not cmd:
            raise ValueError("exec requires non-empty 'cmd'")

        backend = str(params.get("backend") or "local").strip()
        target_pool, min_vram_val, acquire_timeout_s = self._resolve_requested_gpu_pool(
            params, backend=backend
        )
        primary_gpu = target_pool[0] if target_pool else None
        allow_high_burn = bool(params.get("allow_high_burn", False))
        detach = bool(params.get("detach", False))
        fresh_lease = bool(params.get("fresh_lease", False))
        request_id = str(params.get("request_id") or "").strip() or f"req-{uuid.uuid4().hex[:12]}"
        cpus = params.get("cpus")
        memory_gb = params.get("memory_gb")
        sync_interval_s: float | None = None
        raw_sync_min = params.get("sync_interval_min")
        if raw_sync_min is not None:
            try:
                sync_min_val = float(raw_sync_min)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"sync_interval_min must be a positive number, got {raw_sync_min!r}"
                ) from exc
            if not math.isfinite(sync_min_val) or sync_min_val <= 0.0:
                raise ValueError(
                    f"sync_interval_min must be > 0 and finite, got {raw_sync_min!r}"
                )
            sync_interval_s = sync_min_val * 60.0

        effective_branch_id: str | None = None
        effective_wt: Path = self.paths.worktree_dir
        effective_round_id: int | None = None
        effective_color_slot: int | None = None
        branch_remaining_round_budget: float | None = None

        if auth_ctx.role == "coordinator":
            if not self.policy.shared_eda_enabled:
                raise PermissionError(
                    "Coordinator local EDA execution is disabled by policy "
                    "(shared_eda_enabled=False)"
                )
            if backend != "local" or primary_gpu is not None or target_pool:
                raise PermissionError(
                    "Coordinator is restricted to local CPU-only execution "
                    "(backend='local', no GPU)"
                )
            effective_round_id = self._active_round_id
        elif auth_ctx.role == "branch":
            assert auth_ctx.branch_id is not None
            effective_branch_id = auth_ctx.branch_id
            branch_rec, alloc, active_round_id = self._require_active_branch_scope(
                effective_branch_id
            )
            effective_round_id = active_round_id
            effective_color_slot = branch_rec.color_slot
            effective_wt = self.workspace.for_branch(effective_branch_id).worktree_dir

        self._validate_exec_policy(
            backend=backend,
            gpu=primary_gpu,
            gpu_pool=target_pool,
            allow_high_burn=allow_high_burn,
        )

        resource_spec = ResourceSpec(
            backend=backend,
            gpu=primary_gpu,
            cpus=int(cpus) if cpus is not None else None,
            memory_gb=float(memory_gb) if memory_gb is not None else None,
            allow_high_burn=self.policy.allow_high_burn,
        )
        connector = self.lease_manager.get_connector(backend)
        max_burn_rate_per_hr = (
            None if self.policy.allow_high_burn else float(HIGH_BURN_RATE_THRESHOLD)
        )

        prepared = self._resolve_prepared_splits()
        dataset_sha = prepared.dataset_sha256 if prepared is not None else None
        resolved_uploads, download_specs, ckpt_spec, sync_spec = self._prepare_exec_transfer_specs(
            params,
            backend=backend,
            worktree_dir=effective_wt,
        )
        ephemeral_local = (
            backend == "local"
            and self.policy.exploration_mode == ExplorationMode.PORTFOLIO
        )

        branch_budget_guard: contextlib.AbstractContextManager[Any] = (
            self._branch_budget_lock_for(effective_branch_id)
            if (backend != "local" and effective_branch_id is not None)
            else contextlib.nullcontext()
        )
        with branch_budget_guard:
            branch_remaining_round_budget = None
            if backend != "local" and effective_branch_id is not None:
                branch_rec, alloc, _ = self._require_active_branch_scope(effective_branch_id)
                if backend not in _ZERO_BURN_BACKENDS:
                    round_cap = (
                        alloc.budget_cap if alloc is not None else branch_rec.round_budget_cap
                    )
                    if round_cap is not None:
                        round_committed = self._branch_round_committed_cost(
                            effective_branch_id,
                            alloc,
                            backend=backend,
                            allow_warm_reuse=True,
                        )
                        if round_cap <= 1e-12 or round_committed >= round_cap - 1e-12:
                            raise BranchBudgetExceededError(
                                f"Branch {effective_branch_id!r} round compute budget exhausted "
                                f"({round_committed:.4f}/{round_cap:.4f} {self.policy.budget_unit})"
                            )
                        branch_remaining_round_budget = max(
                            0.0, float(round_cap) - round_committed
                        )

            if backend not in _ZERO_BURN_BACKENDS and self.is_compute_budget_exhausted(
                backend=backend,
                gpu=primary_gpu,
                gpu_pool=target_pool,
                allow_warm_reuse=True,
                match_any_gpu=(primary_gpu is None and not target_pool),
                branch_id=effective_branch_id,
            ):
                raise BudgetExceededError("Compute budget exhausted; refusing remote execution")

            max_lease_budget: float | None = None
            if backend not in _ZERO_BURN_BACKENDS and branch_remaining_round_budget is not None:
                global_committed_eff = self._committed_excluding_reusable_backend(
                    backend, branch_id=effective_branch_id
                )
                global_remaining = max(
                    0.0,
                    float(self.policy.max_compute_budget)
                    - float(self.db.total_unleased_compute_cost())
                    - global_committed_eff,
                )
                max_lease_budget = min(branch_remaining_round_budget, global_remaining)

            if ephemeral_local:
                # Portfolio local CPU commands bypass GlobalLeaseDB so they never consume a
                # `max_concurrent_leases` remote GPU slot held by concurrent branches.
                local_lease_id = f"local-{uuid.uuid4().hex[:12]}"
                handle = connector.provision(
                    resource_spec,
                    lease_id=local_lease_id,
                    hard_ttl_s=self.policy.hard_ttl_s,
                    idle_reap_s=self.policy.idle_reap_s,
                )
            else:
                wait_stop = threading.Event()
                wait_key = self._scope_wait_key(request_id, auth_ctx)
                with self._waits_lock:
                    self._wait_stops[wait_key] = wait_stop
                    self._wait_owners[wait_key] = (
                        auth_ctx.role,
                        effective_branch_id,
                        request_id,
                    )
                try:
                    handle = self.lease_manager.acquire_warm_worker(
                        backend,
                        resource_spec,
                        gpu_pool=target_pool,
                        acquire_timeout_s=acquire_timeout_s,
                        stop_event=wait_stop,
                        on_wait_event=self._make_wait_callback(
                            wait_key=wait_key,
                            request_id=request_id,
                            operation="exec",
                            min_vram_gb=min_vram_val,
                            acquire_timeout_s=acquire_timeout_s,
                            branch_id=effective_branch_id,
                        ),
                        max_burn_rate_per_hr=max_burn_rate_per_hr,
                        max_lease_budget=max_lease_budget,
                        dataset_sha256=dataset_sha,
                        force_fresh=fresh_lease,
                        min_remaining_ttl_s=(
                            float(DETACHED_MIN_REMAINING_TTL_S)
                            if (detach and backend != "local")
                            else None
                        ),
                        branch_id=effective_branch_id,
                    )
                finally:
                    self._cleanup_wait_tracking(wait_key)
        remote_work_dir = (
            _validate_remote_posix_path(posixpath.join(handle.work_dir, effective_branch_id))
            if (backend != "local" and effective_branch_id is not None)
            else handle.work_dir
        )
        resolved_downloads, remote_ckpt_dir, local_sync_dir = (
            self._resolve_exec_transfers_for_handle(
                backend=backend,
                handle=handle,
                download_specs=download_specs,
                ckpt_spec=ckpt_spec,
                sync_spec=sync_spec,
                worktree_dir=effective_wt,
                remote_work_dir=remote_work_dir,
            )
        )

        job_id = f"job-{uuid.uuid4().hex[:12]}"
        # Register active job BEFORE staging large datasets/worktrees so the background
        # idle reaper cannot terminate the warm lease mid-upload.
        if not ephemeral_local:
            self.lease_manager.begin_job(handle.lease_id, job_id)
        mirror_worker: CheckpointMirrorWorker | None = None
        coord_mem_staging: Path | None = (
            self.paths.scratch_dir / f"coord_exec_mem_{job_id}"
            if (
                backend == "local"
                and (auth_ctx.role == "coordinator" or effective_branch_id is not None)
            )
            else None
        )
        try:
            job_spec = self._build_exec_job_spec(
                job_id=job_id,
                cmd=cmd,
                params=params,
                backend=backend,
                detach=detach,
                connector=connector,
                handle=handle,
                prepared=prepared,
                resolved_uploads=resolved_uploads,
                remote_ckpt_dir=remote_ckpt_dir,
                local_sync_dir=local_sync_dir,
                worktree_dir=effective_wt,
                branch_id=effective_branch_id,
                remote_work_dir=remote_work_dir,
                role=auth_ctx.role,
                coord_mem_staging_root=coord_mem_staging,
            )
            if remote_ckpt_dir is not None and local_sync_dir is not None and backend != "local":
                mirror_worker = self._start_checkpoint_mirror(
                    connector=connector,
                    handle=handle,
                    job_id=job_id,
                    remote_ckpt_dir=remote_ckpt_dir,
                    local_sync_dir=local_sync_dir,
                    interval_s=sync_interval_s,
                    branch_id=effective_branch_id,
                    worktree_dir=effective_wt,
                )
            ref = connector.submit(handle, job_spec)
        except BaseException:
            if coord_mem_staging is not None and not os.path.islink(coord_mem_staging):
                shutil.rmtree(coord_mem_staging, ignore_errors=True)
            if mirror_worker is not None:
                with contextlib.suppress(Exception):
                    mirror_worker.stop(timeout_s=1.0)
            if ephemeral_local:
                with contextlib.suppress(Exception):
                    connector.terminate(handle)
            else:
                with contextlib.suppress(Exception):
                    self.lease_manager.end_job(handle.lease_id, job_id, estimated_cost=0.0)
            raise

        tracked = _TrackedExecJob(
            job_id=job_id,
            lease_id=handle.lease_id,
            backend=backend,
            connector=connector,
            handle=handle,
            ref=ref,
            mirror_worker=mirror_worker,
            started_at=time.monotonic(),
            cmd=cmd,
            remote_ckpt_dir=remote_ckpt_dir,
            resolved_downloads=resolved_downloads,
            local_sync_dir=local_sync_dir,
            branch_id=effective_branch_id,
            round_id=effective_round_id,
            color_slot=effective_color_slot,
            worktree_dir=effective_wt,
            ephemeral_local=ephemeral_local,
            staging_dir=(
                coord_mem_staging
                if (coord_mem_staging is not None and coord_mem_staging.exists())
                else None
            ),
        )
        with self._jobs_lock:
            self._jobs[job_id] = tracked

        if detach:
            self._start_job_telemetry_poller(tracked)
            detached_resp: dict[str, Any] = {
                "job_id": job_id,
                "lease_id": handle.lease_id,
                "backend": backend,
                "gpu_shape": handle.gpu_shape,
                "detached": True,
                "state": JobState.RUNNING.value,
            }
            if effective_branch_id is not None:
                detached_resp["branch_id"] = effective_branch_id
            detached_resp.update(self._lease_ttl_payload(handle.lease_id))
            return detached_resp

        final_status, log_bytes, job_cost = self._await_sync_exec(
            tracked,
            timeout_raw=params.get("timeout_s"),
            resolved_downloads=resolved_downloads,
        )
        rc = (
            final_status.exit_code
            if final_status.exit_code is not None
            else (0 if final_status.state == JobState.SUCCEEDED else 1)
        )
        resp: dict[str, Any] = {
            "job_id": job_id,
            "lease_id": handle.lease_id,
            "backend": backend,
            "gpu_shape": handle.gpu_shape,
            "detached": False,
            "state": final_status.state.value,
            "returncode": rc,
            "output": log_bytes.decode("utf-8", errors="replace"),
            "error": final_status.error,
            "compute_cost": job_cost,
        }
        if effective_branch_id is not None:
            resp["branch_id"] = effective_branch_id
        return resp

    def handle_eval(self, params: dict[str, Any]) -> dict[str, Any]:
        """Handle `weave eval` via `BlindedGrader`, publishing raw events to `control.sock`."""
        self.verify_integrity()
        auth_ctx = self._resolve_request_auth(params)
        if auth_ctx.role == "coordinator":
            raise PermissionError("Coordinator cannot submit evaluations directly")
        if self._stop_requested:
            raise ConnectorCancelledError("Campaign stop requested; refusing evaluation")

        raw_phase = params.get("phase")
        phase: str = (
            self._active_phase or "research" if raw_phase is None else str(raw_phase).strip()
        )
        if self._active_phase is not None and phase != self._active_phase:
            raise GraderError(
                f"Eval phase {phase!r} is disallowed during active {self._active_phase!r} phase"
            )

        if phase == "baseline" and self._baseline_max_evals_override is not None:
            used_base = self.db.count_evals(phases=("baseline",))
            if used_base >= self._baseline_max_evals_override:
                raise EvalLimitExceededError(
                    f"Baseline eval cap reached ({used_base}/{self._baseline_max_evals_override})"
                )

        backend = str(params.get("backend") or "local").strip()
        if backend not in self._effective_allowed_backends():
            raise GraderError(
                f"Backend {backend!r} is disallowed by policy "
                f"(allowed: {list(self._effective_allowed_backends())})"
            )

        target_pool, min_vram_val, acquire_timeout_s = self._resolve_requested_gpu_pool(
            params, backend=backend
        )
        primary_gpu = target_pool[0] if target_pool else None
        if backend == "local" and target_pool:
            raise ValueError("Cannot request --gpu with backend='local'")
        request_id = str(params.get("request_id") or "").strip() or f"req-{uuid.uuid4().hex[:12]}"
        self._validate_exec_policy(
            backend=backend,
            gpu=primary_gpu,
            gpu_pool=target_pool,
            allow_high_burn=False,
        )

        effective_branch_id: str | None = None
        active_round_id: int | None = None
        branch_ws: WorkspaceManager | None = None
        branch_wt: Path | None = None
        branch_alloc: RoundAllocation | None = None
        round_eval_cap: int | None = None
        branch_remaining_round_budget: float | None = None

        separate_eval = bool(params.get("separate_eval_vm", False) or self.policy.separate_eval_vm)

        if auth_ctx.role == "branch":
            assert auth_ctx.branch_id is not None
            effective_branch_id = auth_ctx.branch_id
            branch_rec, branch_alloc, active_round_id = self._require_active_branch_scope(
                effective_branch_id
            )
            round_eval_cap = (
                branch_alloc.eval_cap if branch_alloc is not None else branch_rec.round_eval_cap
            )
            round_evals_used = max(
                branch_alloc.evals_used if branch_alloc is not None else 0,
                self.db.count_evals(
                    phases=("research",),
                    branch_id=effective_branch_id,
                    round_id=active_round_id,
                ),
            )
            if round_eval_cap is not None and round_evals_used >= round_eval_cap:
                raise BranchEvalLimitExceededError(
                    f"Branch {effective_branch_id!r} reached round {active_round_id} eval cap "
                    f"({round_evals_used}/{round_eval_cap})"
                )
            branch_ws = self.workspace.for_branch(effective_branch_id)
            branch_wt = branch_ws.worktree_dir

        eval_budget_guard: contextlib.AbstractContextManager[Any] = (
            self._branch_budget_lock_for(effective_branch_id)
            if (backend != "local" and effective_branch_id is not None)
            else contextlib.nullcontext()
        )
        with eval_budget_guard:
            if backend != "local" and effective_branch_id is not None:
                branch_rec, branch_alloc, active_round_id = self._require_active_branch_scope(
                    effective_branch_id
                )
                if backend not in _ZERO_BURN_BACKENDS:
                    round_budget_cap = (
                        branch_alloc.budget_cap
                        if branch_alloc is not None
                        else branch_rec.round_budget_cap
                    )
                    if round_budget_cap is not None:
                        round_committed = self._branch_round_committed_cost(
                            effective_branch_id,
                            branch_alloc,
                            backend=backend,
                            allow_warm_reuse=not separate_eval,
                        )
                        if (
                            separate_eval
                            and float(round_budget_cap) > 1e-12
                            and (
                                round_committed >= float(round_budget_cap) - 1e-12
                                or (float(round_budget_cap) - round_committed)
                                < max(0.5, 0.25 * float(round_budget_cap))
                            )
                        ):
                            round_live = self._branch_round_live_cost(
                                effective_branch_id, branch_alloc
                            )
                            carvable = max(0.0, round_committed - round_live)
                            if carvable > 1e-12:
                                freed = self.lease_manager.carve_idle_branch_budget(
                                    effective_branch_id,
                                    needed_budget=carvable,
                                )
                                if freed > 0.0:
                                    round_committed = self._branch_round_committed_cost(
                                        effective_branch_id,
                                        branch_alloc,
                                        backend=backend,
                                        allow_warm_reuse=False,
                                    )
                        if (
                            round_budget_cap <= 1e-12
                            or round_committed >= round_budget_cap - 1e-12
                        ):
                            raise BranchBudgetExceededError(
                                f"Branch {effective_branch_id!r} round compute budget exhausted "
                                f"({round_committed:.4f}/{round_budget_cap:.4f} "
                                f"{self.policy.budget_unit})"
                            )
                        branch_remaining_round_budget = max(
                            0.0, float(round_budget_cap) - round_committed
                        )

            if (
                separate_eval
                and backend not in _ZERO_BURN_BACKENDS
                and effective_branch_id is not None
            ):
                global_remaining_pre = (
                    float(self.policy.max_compute_budget)
                    - float(self.db.total_unleased_compute_cost())
                    - float(
                        self.global_db.cross_lab_committed_budget(lab_id=self.policy.lab_id)
                    )
                )
                if global_remaining_pre <= 1e-12:
                    self.lease_manager.carve_idle_branch_budget(
                        effective_branch_id,
                        needed_budget=max(1.0, float(self.policy.max_compute_budget) * 0.25),
                    )

            if backend not in _ZERO_BURN_BACKENDS and self.is_compute_budget_exhausted(
                backend=backend,
                gpu=primary_gpu,
                gpu_pool=target_pool,
                allow_warm_reuse=not separate_eval,
                match_any_gpu=(primary_gpu is None and not target_pool),
                branch_id=effective_branch_id,
            ):
                raise BudgetExceededError("Compute budget exhausted; refusing remote evaluation")

            if backend not in _ZERO_BURN_BACKENDS:
                remaining_budget = float(self.policy.max_compute_budget) - self.compute_live_spent()
                if remaining_budget < _EVAL_TIGHT_BUDGET_WARN_CCU:
                    overshoot_note = (
                        f"; live overshoot {-remaining_budget:.2f} {self.policy.budget_unit}"
                        if remaining_budget < 0.0
                        else ""
                    )
                    self._append_campaign_log(
                        f"eval warning: remaining compute budget is tight "
                        f"({max(0.0, remaining_budget):.2f} "
                        f"{self.policy.budget_unit}{overshoot_note}); "
                        "remote evaluation will run under bounded eval budget grace "
                        "(reserve_budget remains strictly enforced)"
                    )

            eval_max_lease_budget: float | None = None
            if backend not in _ZERO_BURN_BACKENDS and branch_remaining_round_budget is not None:
                global_committed_eff = (
                    self._committed_excluding_reusable_backend(
                        backend, branch_id=effective_branch_id
                    )
                    if not separate_eval
                    else float(
                        self.global_db.cross_lab_committed_budget(lab_id=self.policy.lab_id)
                    )
                )
                global_remaining = max(
                    0.0,
                    float(self.policy.max_compute_budget)
                    - float(self.db.total_unleased_compute_cost())
                    - global_committed_eff,
                )
                eval_max_lease_budget = min(branch_remaining_round_budget, global_remaining)

            oof_raw = params.get("oof_score")
            oof_score = float(oof_raw) if oof_raw is not None else None
            req = EvalRequest(
                phase=phase,
                checkpoint=(
                    str(params["checkpoint"]) if params.get("checkpoint") is not None else None
                ),
                preds=str(params["preds"]) if params.get("preds") is not None else None,
                backend=backend,
                gpu=primary_gpu if (target_pool and len(target_pool) == 1) else None,
                gpu_pool=target_pool,
                acquire_timeout_s=acquire_timeout_s,
                oof_score=oof_score,
                separate_eval_vm=bool(params.get("separate_eval_vm", False)),
                branch_id=effective_branch_id,
                round_id=active_round_id,
                worktree_dir=branch_wt,
                workspace=branch_ws,
                branch_round_eval_cap=round_eval_cap,
                max_lease_budget=eval_max_lease_budget,
            )

            wait_stop = threading.Event()
            wait_key = self._scope_wait_key(request_id, auth_ctx)
            with self._waits_lock:
                self._wait_stops[wait_key] = wait_stop
                self._wait_owners[wait_key] = (
                    auth_ctx.role,
                    effective_branch_id,
                    request_id,
                )
            try:
                run_val_fn = self.grader.run_val_eval
                eval_kwargs: dict[str, Any] = {}
                try:
                    sig = inspect.signature(run_val_fn)
                    accepts_var_kw = any(
                        p.kind == inspect.Parameter.VAR_KEYWORD
                        for p in sig.parameters.values()
                    )
                    if accepts_var_kw or "stop_event" in sig.parameters:
                        eval_kwargs["stop_event"] = wait_stop
                    if accepts_var_kw or "on_wait_event" in sig.parameters:
                        eval_kwargs["on_wait_event"] = self._make_wait_callback(
                            wait_key=wait_key,
                            request_id=request_id,
                            operation="eval",
                            min_vram_gb=min_vram_val,
                            acquire_timeout_s=acquire_timeout_s,
                            branch_id=effective_branch_id,
                        )
                except (TypeError, ValueError):
                    eval_kwargs = {}
                raw_receipt, agent_receipt = run_val_fn(req, **eval_kwargs)
            except EvalLimitExceededError as exc:
                if (
                    effective_branch_id is not None
                    and f"Branch {effective_branch_id!r}" in str(exc)
                ):
                    raise BranchEvalLimitExceededError(str(exc)) from exc
                raise
            except BudgetExceededError as exc:
                if (
                    effective_branch_id is not None
                    and branch_remaining_round_budget is not None
                    and "branch" in str(exc).lower()
                ):
                    raise BranchBudgetExceededError(str(exc)) from exc
                raise
            finally:
                self._cleanup_wait_tracking(wait_key)

        if effective_branch_id is not None:
            unleased_cost = raw_receipt.compute_cost if raw_receipt.lease_id is None else 0.0
            self.db.increment_branch_usage(
                effective_branch_id,
                cost_delta=unleased_cost,
                eval_delta=1,
            )
            if branch_alloc is not None:
                self.db.increment_round_usage(
                    branch_alloc.round_id,
                    effective_branch_id,
                    cost_delta=unleased_cost,
                    eval_delta=1,
                )
            if (
                active_round_id is not None
                and backend != "local"
                and self._portfolio is not None
            ):
                with contextlib.suppress(Exception):
                    self._portfolio.persist_round_cost_spent(
                        effective_branch_id, active_round_id
                    )

        eval_log_msg = (
            f"Eval #{raw_receipt.eval_id} ({raw_receipt.phase}): "
            f"{raw_receipt.primary_metric}=REDACTED ({self.policy.feedback_mode.value})"
            if (self.policy.feedback_mode != FeedbackMode.FULL or agent_receipt.redacted)
            else (
                f"Eval #{raw_receipt.eval_id} ({raw_receipt.phase}): "
                f"{raw_receipt.primary_metric}={raw_receipt.primary_score}"
            )
        )
        self._publish_event(
            "eval",
            message=(
                f"Eval #{raw_receipt.eval_id} ({raw_receipt.phase}): "
                f"{raw_receipt.primary_metric}={raw_receipt.primary_score}"
            ),
            campaign_log_message=eval_log_msg,
            data=raw_receipt.model_dump(mode="json"),
            isolation_tier=raw_receipt.isolation_tier,
            branch_id=effective_branch_id,
            round_id=active_round_id,
        )
        return agent_receipt.model_dump(mode="json")

    def handle_decide(self, params: dict[str, Any]) -> dict[str, Any]:
        """Handle `weave decide` (`keep`/`pivot`/`discard`/`stop`), persisting & publishing."""
        self.verify_integrity()
        auth_ctx = self._resolve_request_auth(params)
        raw_action = params.get("action")
        if raw_action is None:
            raise ValueError("decide requires 'action' (keep|pivot|discard|stop)")
        action = DecisionAction(str(raw_action).strip().lower())
        rationale = str(params.get("rationale") or "")
        raw_eval_id = params.get("eval_id")
        eval_id: int | None = None
        linked_ev: EvalReceipt | None = None
        if raw_eval_id is not None:
            if isinstance(raw_eval_id, bool):
                raise ValueError(f"eval_id must be a positive integer, got {raw_eval_id!r}")
            eval_id = int(raw_eval_id)
            if eval_id < 1:
                raise ValueError(f"eval_id must be >= 1, got {eval_id}")
            linked_ev = self.db.get_eval(eval_id)
            if linked_ev is None:
                raise ValueError(
                    f"Unknown eval_id #{eval_id}: evaluation does not exist in LabDB"
                )
        promote = bool(params.get("promote", False))

        effective_branch_id: str | None = None
        active_round_id: int | None = None
        target_ws: WorkspaceManager = self.workspace

        if auth_ctx.role == "coordinator":
            if action not in {DecisionAction.STOP, DecisionAction.PIVOT}:
                raise PermissionError(
                    f"Coordinator cannot execute decide action {action.value!r}; "
                    "only 'stop' and 'pivot' are permitted"
                )
            active_round_id = self._active_round_id
        elif auth_ctx.role == "branch":
            assert auth_ctx.branch_id is not None
            effective_branch_id = auth_ctx.branch_id
            _, _, active_round_id = self._require_active_branch_scope(effective_branch_id)
            if (
                linked_ev is not None
                and linked_ev.branch_id is not None
                and linked_ev.branch_id != effective_branch_id
            ):
                raise PermissionError(
                    f"Branch {effective_branch_id!r} cannot reference eval #{eval_id} "
                    f"owned by sibling branch {linked_ev.branch_id!r}"
                )
            target_ws = self.workspace.for_branch(effective_branch_id)

        with self._decide_lock:
            record = target_ws.apply_decision(
                action,
                rationale,
                eval_id=eval_id,
                promote=promote,
                primary_metric=self.policy.primary_metric,
                higher_is_better=self.policy.higher_is_better,
                isolation_tier=self._current_isolation_tier(branch_id=effective_branch_id),
                branch_id=effective_branch_id,
                round_id=active_round_id,
            )
            entry = self.ledger.append_decision(record)
            if effective_branch_id is not None and record.git_commit:
                self.db.update_branch_head_commit(effective_branch_id, record.git_commit)

        self._publish_event(
            "decision",
            message=f"Decision {action.value}" + (f" (eval #{eval_id})" if eval_id else ""),
            data=dict(entry.payload),
            isolation_tier=record.isolation_tier,
            branch_id=effective_branch_id,
            round_id=active_round_id,
        )

        if action == DecisionAction.STOP:
            if auth_ctx.role == "branch" and effective_branch_id is not None:
                self.request_branch_stop(effective_branch_id)
            else:
                self._agent_stop_requested = True

        return dict(entry.payload)

    def _build_branch_status_fragment(self, branch_id: str) -> dict[str, Any]:
        branch = self.db.get_branch(branch_id)
        if branch is None:
            return {"branch_id": branch_id}
        alloc = self._resolve_branch_allocation(branch_id)
        round_id = (
            alloc.round_id
            if alloc is not None
            else (
                self._active_round_id
                if self._active_round_id is not None
                else branch.created_round
            )
        )
        round_eval_cap = alloc.eval_cap if alloc is not None else branch.round_eval_cap
        round_evals_used = max(
            alloc.evals_used if alloc is not None else 0,
            self.db.count_evals(
                phases=("research",),
                branch_id=branch_id,
                round_id=round_id,
            ),
        )
        round_budget_cap = alloc.budget_cap if alloc is not None else branch.round_budget_cap
        round_cost_spent = self._branch_round_live_cost(branch_id, alloc)
        return {
            "branch_id": branch.branch_id,
            "display_name": branch.display_name,
            "architecture_family": branch.architecture_family,
            "state": branch.state.value,
            "round_id": round_id,
            "round_evals_used": round_evals_used,
            "round_eval_cap": round_eval_cap,
            "round_evals_remaining": (
                max(0, int(round_eval_cap) - round_evals_used)
                if round_eval_cap is not None
                else None
            ),
            "round_cost_spent": round_cost_spent,
            "round_budget_cap": round_budget_cap,
            "round_budget_remaining": (
                max(0.0, float(round_budget_cap) - round_cost_spent)
                if round_budget_cap is not None
                else None
            ),
            "best_eval_id": branch.best_eval_id,
            "cumulative_cost": max(branch.cumulative_cost, self._branch_total_cost(branch_id)),
            "evals_used": branch.evals_used,
        }

    def handle_status(self, params: dict[str, Any]) -> dict[str, Any]:
        """Handle `weave status` returning sanitized lab state, anchors, and budgets."""
        self.verify_integrity()
        auth_ctx = self._resolve_request_auth(params)
        best_eval_id, best_score, best_sbs = self._visible_best_summary()
        all_live_leases = self.global_db.list_live_leases(lab_id=self.policy.lab_id)
        scoped_lease_records = (
            [ls for ls in all_live_leases if ls.branch_id == auth_ctx.branch_id]
            if auth_ctx.role == "branch"
            else all_live_leases
        )
        live_leases = []
        ttl_warnings: list[str] = []
        for lease in scoped_lease_records:
            entry = lease.model_dump(mode="json")
            ttl_info = compute_lease_ttl_fields(lease)
            entry.update(ttl_info)
            if ttl_info["ttl_warning"]:
                ttl_warnings.append(str(ttl_info["ttl_warning"]))
            live_leases.append(entry)

        if auth_ctx.role == "branch" and auth_ctx.branch_id is not None:
            branch_ws = self.workspace.for_branch(auth_ctx.branch_id)
            effective_wt = branch_ws.worktree_dir
            head_commit = branch_ws.head_commit() if branch_ws.has_git_repo() else None
            mirrors = self.db.list_checkpoint_mirrors(branch_id=auth_ctx.branch_id)
        else:
            effective_wt = self.paths.worktree_dir
            head_commit = (
                self.workspace.head_commit()
                if self.workspace.has_git_repo()
                else None
            )
            mirrors = self.db.list_checkpoint_mirrors()

        verified_mirrors = [m for m in mirrors if m.verified]
        last_mirror = (
            verified_mirrors[-1]
            if verified_mirrors
            else (mirrors[-1] if mirrors else None)
        )
        status_adapter_key = (
            "coordinator"
            if (auth_ctx is not None and auth_ctx.role == "coordinator")
            else None
        )
        effective_tier = self._current_isolation_tier(
            branch_id=auth_ctx.branch_id if auth_ctx is not None else None,
            adapter_key=status_adapter_key,
        )
        sanitized_mirror: dict[str, Any] | None = None
        if last_mirror is not None:
            mirror_local_path: str | None = last_mirror.local_path
            if effective_tier == IsolationTier.TIER_A_STRICT:
                mirror_local_path = None
                if last_mirror.local_path:
                    with contextlib.suppress(OSError, ValueError):
                        wt_resolved = effective_wt.expanduser().resolve()
                        mp_resolved = Path(last_mirror.local_path).expanduser().resolve()
                        if mp_resolved == wt_resolved:
                            mirror_local_path = "/workspace"
                        elif mp_resolved.is_relative_to(wt_resolved):
                            rel = mp_resolved.relative_to(wt_resolved).as_posix()
                            mirror_local_path = f"/workspace/{rel}"
            sanitized_mirror = {
                "mirror_id": last_mirror.mirror_id,
                "job_id": last_mirror.job_id,
                "lease_id": last_mirror.lease_id,
                "remote_path": last_mirror.remote_path,
                "local_path": mirror_local_path,
                "manifest_sha256": last_mirror.manifest_sha256,
                "total_bytes": last_mirror.total_bytes,
                "file_count": last_mirror.file_count,
                "verified": last_mirror.verified,
                "synced_at": last_mirror.synced_at.isoformat(),
            }
        settled_cost = self.compute_spent()
        live_cost = settled_cost + compute_live_lease_accrual(all_live_leases)
        payload: dict[str, Any] = {
            "lab_id": self.policy.lab_id,
            "phase": self._active_phase or "idle",
            "task_name": self.policy.task_name,
            "primary_metric": self.policy.primary_metric,
            "higher_is_better": self.policy.higher_is_better,
            "feedback_mode": self.policy.feedback_mode.value,
            "eval_isolation_mode": self.policy.eval_isolation_mode.value,
            "isolation_tier": effective_tier.value,
            "egress_profile": self.effective_egress_profile.value,
            "allowed_backends": list(self._effective_allowed_backends()),
            "allowed_gpus": list(self.policy.allowed_gpus),
            "allow_high_burn": self.policy.allow_high_burn,
            "val_evals_used": self.db.count_evals(phases=("research",)),
            "max_val_evals": self.policy.max_val_evals,
            "baseline_evals_used": self.db.count_evals(phases=("baseline",)),
            "baseline_max_evals": self._effective_baseline_max_evals(),
            "compute_cost": live_cost,
            "live_compute_cost": live_cost,
            "settled_compute_cost": settled_cost,
            "max_compute_budget": self.policy.max_compute_budget,
            "reserve_budget": self.policy.reserve_budget,
            "budget_unit": self.policy.budget_unit,
            "best_eval_id": best_eval_id,
            "best_score": best_score,
            "best_sbs": best_sbs,
            "anchors": self.db.get_anchors(),
            "active_leases": live_leases,
            "capacity_wait": self._live_capacity_wait_snapshot(
                branch_id=auth_ctx.branch_id,
                filter_branch=(auth_ctx.role == "branch"),
            ),
            "ttl_warnings": ttl_warnings,
            "last_checkpoint_mirror": sanitized_mirror,
            "head_commit": head_commit,
        }
        if auth_ctx.role == "branch" and auth_ctx.branch_id is not None:
            payload["branch"] = self._build_branch_status_fragment(auth_ctx.branch_id)
        elif self.policy.exploration_mode == ExplorationMode.PORTFOLIO:
            if self._portfolio is None:
                self._portfolio = PortfolioOrchestrator(self)
            payload["portfolio"] = self._portfolio.portfolio_status_payload()
        return payload

    def handle_meter(self, params: dict[str, Any]) -> dict[str, Any]:
        """Handle `weave meter` returning live telemetry snapshot."""
        auth_ctx = self._resolve_request_auth(params)
        branch_id = auth_ctx.branch_id if auth_ctx.role == "branch" else None
        snap = self.build_meter_snapshot(branch_id=branch_id)
        payload: dict[str, Any] = {
            "turn": snap.turn,
            "max_turns": snap.max_turns,
            "context_tokens": snap.context_tokens,
            "context_window_tokens": snap.context_window_tokens,
            "tokens_in": snap.tokens_in,
            "tokens_cached": snap.tokens_cached,
            "tokens_out": snap.tokens_out,
            "api_cost_usd": snap.api_cost_usd,
            "compute_used": snap.compute_used,
            "compute_limit": snap.compute_limit,
            "budget_unit": snap.budget_unit,
            "val_evals_used": snap.val_evals_used,
            "max_val_evals": snap.max_val_evals,
            "elapsed_s": snap.elapsed_s,
            "time_limit_s": snap.time_limit_s,
            "phase": snap.phase,
            "best_score": snap.best_score,
            "primary_metric": snap.primary_metric,
            "backend": snap.backend,
            "gpu_shape": snap.gpu_shape,
        }
        if auth_ctx.role == "branch" and auth_ctx.branch_id is not None:
            payload["branch"] = self._build_branch_status_fragment(auth_ctx.branch_id)
        elif self.policy.exploration_mode == ExplorationMode.PORTFOLIO:
            if self._portfolio is None:
                self._portfolio = PortfolioOrchestrator(self)
            payload["portfolio"] = self._portfolio.portfolio_status_payload()
        return payload


class CampaignEngine:
    """Orchestrates Phase 0 Auto-Baseline, continuous/episodic research, and sealed OOD tests."""

    def __init__(
        self,
        daemon: LabDaemon,
        *,
        adapters: Mapping[str, AgentAdapter] | None = None,
    ) -> None:
        self.daemon = daemon
        self._adapters = dict(adapters) if adapters is not None else {}
        self._ro_docs_lock = getattr(daemon, "_ro_docs_lock", None) or threading.Lock()

    def _resolve_adapter(
        self,
        adapter_name: str,
        adapter: AgentAdapter | None = None,
    ) -> AgentAdapter:
        if adapter is not None:
            return adapter
        if adapter_name in self._adapters:
            return self._adapters[adapter_name]
        return get_agent(adapter_name)

    @contextlib.contextmanager
    def _ensure_daemon_running(self) -> Any:
        started_here = not self.daemon.is_running
        if started_here:
            self.daemon.start()
        try:
            yield self.daemon
        finally:
            if started_here:
                self.daemon.stop()

    def _maybe_ensure_llm_relay(
        self,
        adapter: AgentAdapter,
        context_overrides: Mapping[str, Any],
    ) -> None:
        needs_relay = (
            adapter.capabilities.isolation_tier == IsolationTier.TIER_A_STRICT
            and adapter.name != "freehand_api"
        ) or bool(context_overrides.get("use_llm_relay", False))
        if not needs_relay or self.daemon.llm_relay_sock is not None:
            return
        raw_provider = context_overrides.get("provider")
        if raw_provider is not None and str(raw_provider).strip():
            provider = str(raw_provider).strip().lower()
        else:
            provider = _ADAPTER_DEFAULT_PROVIDERS.get(adapter.name.lower(), "openai")
        if provider in {
            "openai_responses",
            "responses",
            "openai_chat",
            "openai_completions",
            "chat_completions",
        }:
            provider = "openai"
        api_key = str(context_overrides.get("api_key") or "").strip()
        if not api_key:
            env_map = {
                "openai": "OPENAI_API_KEY",
                "anthropic": "ANTHROPIC_API_KEY",
                "gemini": "GEMINI_API_KEY",
            }
            api_key = os.environ.get(env_map.get(provider, "OPENAI_API_KEY"), "").strip()
        if not api_key:
            return
        upstream = str(
            context_overrides.get("api_base")
            or _DEFAULT_PROVIDER_UPSTREAMS.get(provider, "https://api.openai.com")
        )
        allowed_paths = _DEFAULT_PROVIDER_RELAY_PATHS.get(
            provider, _DEFAULT_PROVIDER_RELAY_PATHS["openai"]
        )
        auth_header_name, auth_scheme = _PROVIDER_AUTH_HEADERS.get(
            provider, ("Authorization", "Bearer")
        )
        self.daemon.ensure_llm_relay(
            upstream_url=upstream,
            api_key=api_key,
            allowed_paths=allowed_paths,
            auth_header_name=auth_header_name,
            auth_scheme=auth_scheme,
        )

    def _stage_ro_docs(
        self,
        raw_brief_path: Path | None,
        raw_compute_docs_dir: Path | None,
        extra_compute_docs: Sequence[tuple[str, Path]] = (),
    ) -> tuple[Path | None, Path | None]:
        """Stage read-only task brief and compute docs into `lab_home/ro_docs` (`0o555`/`0o444`)."""
        ro_root = self.daemon.paths.lab_home / "ro_docs"
        ro_task = ro_root / "task"
        ro_compute = ro_root / "compute"
        for cand in (ro_root, ro_task, ro_compute):
            if os.path.islink(cand):
                raise SymlinkViolationError(f"Symlink disallowed in ro_docs: {cand}")

        staged_brief: Path | None = None
        staged_compute: Path | None = None
        with self._ro_docs_lock:
            if ro_root.exists():
                os.chmod(ro_root, 0o755)
            else:
                ro_root.mkdir(parents=True, exist_ok=True, mode=0o755)
                os.chmod(ro_root, 0o755)
            try:
                if raw_brief_path is not None and raw_brief_path.exists():
                    if os.path.islink(raw_brief_path):
                        raise SymlinkViolationError(
                            f"Symlink disallowed in task brief: {raw_brief_path}"
                        )
                    if ro_task.exists():
                        os.chmod(ro_task, 0o755)
                    else:
                        ro_task.mkdir(parents=True, exist_ok=True, mode=0o755)
                        os.chmod(ro_task, 0o755)
                    try:
                        if raw_brief_path.is_file():
                            dst_brief = ro_task / "brief.md"
                            _sync_regular_file_nofollow(raw_brief_path, dst_brief, mode=0o444)
                            staged_brief = dst_brief
                        elif raw_brief_path.is_dir():
                            _mirror_dir_nofollow(raw_brief_path, ro_task, file_mode=0o444)
                            staged_brief = ro_task
                    finally:
                        if ro_task.exists():
                            os.chmod(ro_task, 0o555)

                if (raw_compute_docs_dir is not None and raw_compute_docs_dir.exists()) or (
                    extra_compute_docs
                ):
                    if raw_compute_docs_dir is not None and os.path.islink(raw_compute_docs_dir):
                        raise SymlinkViolationError(
                            f"Symlink disallowed in compute docs: {raw_compute_docs_dir}"
                        )
                    if ro_compute.exists():
                        os.chmod(ro_compute, 0o755)
                    else:
                        ro_compute.mkdir(parents=True, exist_ok=True, mode=0o755)
                        os.chmod(ro_compute, 0o755)
                    try:
                        if (
                            raw_compute_docs_dir is not None
                            and raw_compute_docs_dir.is_file()
                            and not extra_compute_docs
                        ):
                            dst_doc = ro_compute / raw_compute_docs_dir.name
                            _sync_regular_file_nofollow(
                                raw_compute_docs_dir, dst_doc, mode=0o444
                            )
                            staged_compute = dst_doc
                        else:
                            expected_md: set[str] = set()
                            if raw_compute_docs_dir is not None and raw_compute_docs_dir.is_dir():
                                for entry in sorted(raw_compute_docs_dir.iterdir()):
                                    if entry.suffix != ".md":
                                        continue
                                    if os.path.islink(entry):
                                        raise SymlinkViolationError(
                                            f"Symlink disallowed in compute docs: {entry}"
                                        )
                                    if entry.is_file():
                                        expected_md.add(entry.name)
                                        _sync_regular_file_nofollow(
                                            entry, ro_compute / entry.name, mode=0o444
                                        )
                            elif (
                                raw_compute_docs_dir is not None
                                and raw_compute_docs_dir.is_file()
                            ):
                                expected_md.add(raw_compute_docs_dir.name)
                                _sync_regular_file_nofollow(
                                    raw_compute_docs_dir,
                                    ro_compute / raw_compute_docs_dir.name,
                                    mode=0o444,
                                )
                            for dst_name, src_doc in extra_compute_docs:
                                if os.path.islink(src_doc):
                                    raise SymlinkViolationError(
                                        f"Symlink disallowed in connector docs: {src_doc}"
                                    )
                                if src_doc.is_file():
                                    expected_md.add(dst_name)
                                    _sync_regular_file_nofollow(
                                        src_doc, ro_compute / dst_name, mode=0o444
                                    )
                            for existing in sorted(ro_compute.iterdir()):
                                if os.path.islink(existing):
                                    raise SymlinkViolationError(
                                        f"Symlink disallowed in ro_docs: {existing}"
                                    )
                                if existing.is_file() and existing.name not in expected_md:
                                    existing.unlink()
                            staged_compute = ro_compute
                    finally:
                        if ro_compute.exists():
                            os.chmod(ro_compute, 0o555)
            finally:
                if ro_root.exists():
                    os.chmod(ro_root, 0o555)
        return staged_brief, staged_compute

    def _build_agent_context(
        self,
        *,
        adapter: AgentAdapter,
        session_mode: SessionMode,
        phase: PhaseMode,
        episode_id: int,
        host_state_dir: Path,
        context_overrides: Mapping[str, Any],
        worktree_dir: Path | None = None,
        broker_token: str | None = None,
        branch_id: str | None = None,
        round_id: int | None = None,
        shared_memory_dir: Path | None = None,
        branch_memory_dirs: Mapping[str, Path] | None = None,
        parent_code_dirs: Mapping[str, Path] | None = None,
        priors_dir: Path | None = None,
    ) -> AgentContext:
        host_state_dir.mkdir(parents=True, exist_ok=True)
        os.chmod(host_state_dir, 0o700)
        zone2_scratch = (
            self.daemon.paths.scratch_dir / f"zone2_{branch_id}"
            if branch_id is not None
            else self.daemon.paths.scratch_dir / "zone2"
        )
        zone2_scratch.mkdir(parents=True, exist_ok=True)
        os.chmod(zone2_scratch, 0o700)

        prepared = self.daemon._resolve_prepared_splits()
        train_data_dir = self.daemon._resolve_train_data_dir(prepared)
        records_dir = self.daemon._resolve_records_dir()
        val_inputs_dir = self.daemon._resolve_public_val_inputs_dir(prepared)
        raw_compute_docs_dir = self.daemon._resolve_compute_docs_dir()
        extra_compute_docs = self.daemon._collect_extra_compute_docs()
        raw_brief_path = (
            self.daemon.task.brief_path if self.daemon.task.brief_path.exists() else None
        )
        brief_path, compute_docs_dir = self._stage_ro_docs(
            raw_brief_path,
            raw_compute_docs_dir,
            extra_compute_docs=extra_compute_docs,
        )

        self.daemon.ledger.refresh_ro_mirror()

        effective_wt = (
            worktree_dir if worktree_dir is not None else self.daemon.paths.worktree_dir
        )
        effective_token = (
            broker_token if broker_token is not None else self.daemon.broker_token
        )
        _ = round_id

        def _branch_meter_provider() -> MeterSnapshot:
            return self.daemon.build_meter_snapshot(branch_id=branch_id)

        meter_provider: Callable[[], MeterSnapshot] = (
            _branch_meter_provider
            if branch_id is not None
            else self.daemon.build_meter_snapshot
        )
        staged_branch_memory_dirs: dict[str, Path] = {}
        if branch_memory_dirs:
            staged_branch_memory_dirs, _ = self.daemon._snapshot_branch_memory_dirs(
                branch_memory_dirs
            )

        effective_parent_code_dirs: dict[str, Path] = {}
        raw_override_parents = context_overrides.get("parent_code_dirs")
        if isinstance(raw_override_parents, Mapping):
            for pid, ppath in raw_override_parents.items():
                effective_parent_code_dirs[validate_branch_id(str(pid))] = Path(ppath)
        if parent_code_dirs:
            for pid, ppath in parent_code_dirs.items():
                effective_parent_code_dirs[validate_branch_id(str(pid))] = Path(ppath)

        effective_priors_dir: Path | None = priors_dir
        if effective_priors_dir is None and "priors_dir" in context_overrides:
            raw_priors = context_overrides.get("priors_dir")
            effective_priors_dir = Path(raw_priors) if raw_priors is not None else None
        if effective_priors_dir is None:
            cand_priors = self.daemon.paths.priors_dir
            if os.path.islink(cand_priors):
                raise SymlinkViolationError(f"Symlink disallowed at priors_dir: {cand_priors}")
            if cand_priors.is_dir():
                effective_priors_dir = cand_priors

        ctx_kwargs: dict[str, Any] = {
            "lab_id": self.daemon.policy.lab_id,
            "session_mode": session_mode,
            "worktree_dir": effective_wt,
            "host_state_dir": host_state_dir,
            "phase": phase,
            "train_data_dir": train_data_dir,
            "records_dir": records_dir,
            "task_brief_path": brief_path,
            "compute_docs_dir": compute_docs_dir,
            "val_inputs_dir": val_inputs_dir,
            "broker_sock": self.daemon.broker_sock,
            "broker_token": effective_token,
            "egress_sock": (
                None
                if self.daemon.effective_egress_profile == EgressProfile.OFFLINE
                else self.daemon.egress_sock
            ),
            "llm_relay_sock": self.daemon.llm_relay_sock,
            "sandbox": self.daemon.sandbox,
            "scratch_dir": zone2_scratch,
            "editable_transcript": adapter.capabilities.editable_transcript,
            "episode_id": episode_id,
            "lab_home": self.daemon.paths.lab_home,
            "branch_id": branch_id,
            "shared_memory_dir": shared_memory_dir,
            "branch_memory_dirs": staged_branch_memory_dirs,
            "parent_code_dirs": effective_parent_code_dirs,
            "priors_dir": effective_priors_dir,
            "initial_meter": self.daemon.build_meter_snapshot(branch_id=branch_id),
            "meter_provider": meter_provider,
        }
        for key, val in context_overrides.items():
            if key in {
                "max_turns",
                "default_bash_timeout_s",
                "tool_output_max_chars",
                "user_prompt",
                "extra_system_context",
                "provider",
                "model",
                "api_base",
                "api_key",
                "api_headers",
                "llm_client",
                "request_timeout_s",
                "context_window_tokens",
                "cli_binary",
                "cli_extra_args",
                "cli_env",
                "use_llm_relay",
                "limits",
                "lab_env",
                "baseline_budget_min",
                "baseline_max_evals",
            }:
                ctx_kwargs[key] = val

        if (
            adapter.name == "freehand_api"
            and ctx_kwargs.get("llm_client") is None
            and not str(ctx_kwargs.get("api_key") or "").strip()
        ):
            raw_provider = ctx_kwargs.get("provider") or "openai"
            norm_provider = str(raw_provider).strip().lower()
            provider_env_keys: dict[str, tuple[str, ...]] = {
                "openai": ("OPENAI_API_KEY",),
                "openai_responses": ("OPENAI_API_KEY",),
                "responses": ("OPENAI_API_KEY",),
                "openai_chat": ("OPENAI_API_KEY",),
                "openai_completions": ("OPENAI_API_KEY",),
                "chat_completions": ("OPENAI_API_KEY",),
                "anthropic": ("ANTHROPIC_API_KEY",),
                "gemini": ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
                "vertex": ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
            }
            candidate_env_vars = provider_env_keys.get(norm_provider, ())
            resolved_key = ""
            for env_var in candidate_env_vars:
                val = os.environ.get(env_var, "").strip()
                if val:
                    resolved_key = val
                    break
            if resolved_key:
                ctx_kwargs["api_key"] = resolved_key
            else:
                raw_base = ctx_kwargs.get("api_base")
                api_base_host = (
                    (urlsplit(str(raw_base)).hostname or "").strip().lower()
                    if raw_base
                    else ""
                )
                is_loopback = api_base_host in {"127.0.0.1", "localhost", "::1"}
                if not is_loopback and candidate_env_vars:
                    expected_vars = " or ".join(candidate_env_vars)
                    raise ValueError(
                        f"Missing API key for freehand_api provider {norm_provider!r}: "
                        f"set {expected_vars} in the host environment or pass api_key=..."
                    )

        with self.daemon._telemetry_lock:
            if branch_id is not None:
                bstate = self.daemon._branch_telemetry.setdefault(
                    branch_id, _SessionTelemetryState()
                )
                bstate.max_turns = ctx_kwargs.get("max_turns")
                bstate.context_window = ctx_kwargs.get("context_window_tokens")
            else:
                self.daemon._session_max_turns = ctx_kwargs.get("max_turns")
                self.daemon._session_context_window = ctx_kwargs.get("context_window_tokens")
        return AgentContext(**ctx_kwargs)

    def _run_session_guarded(
        self,
        adapter: AgentAdapter,
        ctx: AgentContext,
        *,
        episode_id: int,
        session_mode: SessionMode,
        adapter_key: str | None = None,
        branch_id: str | None = None,
        round_id: int | None = None,
    ) -> SessionResult:
        self.daemon.verify_integrity()
        reg_key = adapter_key or "primary"
        self.daemon.register_active_adapter(reg_key, adapter, session_mode=session_mode)
        if adapter_key is None:
            self.daemon._active_adapter = adapter
            self.daemon._active_session_mode = session_mode
            self.daemon._active_episode_id = episode_id
            self.daemon._active_isolation_tier = adapter.capabilities.isolation_tier
            with self.daemon._telemetry_lock:
                self.daemon._session_turn_count = 0
        else:
            if branch_id is not None:
                with self.daemon._telemetry_lock:
                    bstate = self.daemon._branch_telemetry.setdefault(
                        branch_id, _SessionTelemetryState()
                    )
                    bstate.turn_count = 0

        def _on_event(event: TurnEvent) -> None:
            try:
                self.daemon.verify_integrity()
            except Exception as exc:
                self.daemon._set_integrity_error(exc)
                with contextlib.suppress(Exception):
                    adapter.interrupt()
                raise

            updates: dict[str, Any] = {
                "lab_id": event.lab_id or self.daemon.policy.lab_id,
                "episode_id": (
                    event.episode_id if event.episode_id is not None else episode_id
                ),
            }
            if branch_id is not None and event.branch_id is None:
                updates["branch_id"] = branch_id
            if round_id is not None and event.round_id is None:
                updates["round_id"] = round_id
            enriched = event.model_copy(update=updates)
            self.daemon.record_turn_event(enriched)
            self.daemon._update_session_telemetry(enriched)

            should_stop_cont = (
                self.daemon.is_branch_stop_requested(branch_id)
                if branch_id is not None
                else self.daemon.agent_stop_requested
            )
            if (
                should_stop_cont
                and enriched.event_type == "tool_result"
                and session_mode == "continuous"
            ):
                with contextlib.suppress(Exception):
                    adapter.interrupt()

        try:
            result = adapter.run_session(ctx, on_event=_on_event)
        finally:
            self.daemon.unregister_active_adapter(reg_key, adapter)
            if adapter_key is None:
                self.daemon._active_adapter = None
                self.daemon._active_session_mode = None
                self.daemon._active_episode_id = None
                self.daemon._active_isolation_tier = None

        integrity_err = self.daemon.pop_integrity_error()
        if integrity_err is not None:
            raise integrity_err
        self.daemon.verify_integrity()
        return result

    def _workspace_for_worktree(self, worktree_dir: Path | None) -> WorkspaceManager:
        if worktree_dir is None:
            return self.daemon.workspace
        resolved_wt = worktree_dir.expanduser().resolve()
        if resolved_wt == self.daemon.paths.worktree_dir:
            return self.daemon.workspace
        if (
            resolved_wt.parent.parent == self.daemon.paths.branches_dir
            and resolved_wt.name == "worktree"
        ):
            return self.daemon.workspace.for_branch(resolved_wt.parent.name)
        return WorkspaceManager(
            self.daemon.paths,
            lab_id=self.daemon.policy.lab_id,
            db=self.daemon.db,
            worktree_dir=resolved_wt,
        )

    def _has_uncommitted_tracked_changes(
        self,
        *,
        worktree_dir: Path | None = None,
        workspace: WorkspaceManager | None = None,
    ) -> bool:
        ws = workspace if workspace is not None else self._workspace_for_worktree(worktree_dir)
        return ws.has_uncommitted_tracked_changes()

    def _workspace_state_token(
        self,
        *,
        worktree_dir: Path | None = None,
        workspace: WorkspaceManager | None = None,
    ) -> tuple[str | None, str]:
        ws = workspace if workspace is not None else self._workspace_for_worktree(worktree_dir)
        wt = ws.worktree_dir
        has_git = ws.has_git_repo()
        head = ws.head_commit() if has_git else None
        try:
            excludes = ws.resolve_stage_excludes()
            tree_hash = hash_directory_tree(wt, exclude_dirs=excludes)
            return head, tree_hash
        except Exception:
            if has_git:
                return head, ws.status_porcelain()
            return head, ""

    # ------------------------------------------------------------------
    # Phase 0 Auto-Baseline
    # ------------------------------------------------------------------

    def run_baseline(
        self,
        adapter_name: str,
        *,
        budget_min: int | None = None,
        max_evals: int | None = None,
        egress_profile: EgressProfile = EgressProfile.PACKAGES_ONLY,
        adapter: AgentAdapter | None = None,
        **context_overrides: Any,
    ) -> BaselineSummary:
        """Run environment-constrained Phase 0 Auto-Baseline and anchor `auto_baseline`."""
        if egress_profile not in _ALLOWED_BASELINE_EGRESS:
            raise ValueError(
                f"Baseline egress_profile must be 'offline' or 'packages-only', "
                f"got {egress_profile.value!r}"
            )
        if budget_min is not None and budget_min < 1:
            raise ValueError(f"budget_min must be >= 1, got {budget_min}")
        if max_evals is not None and max_evals < 1:
            raise ValueError(f"max_evals must be >= 1, got {max_evals}")

        t0 = time.monotonic()
        with self._ensure_daemon_running():
            policy = self.daemon.verify_integrity()
            resolved_adapter = self._resolve_adapter(adapter_name, adapter)
            eff_budget_min = (
                int(policy.baseline_budget_min) if budget_min is None else int(budget_min)
            )
            if max_evals is None:
                eff_max_evals = int(policy.baseline_max_evals)
            else:
                if int(max_evals) > int(policy.baseline_max_evals):
                    raise ValueError(
                        f"Requested baseline max_evals={max_evals} exceeds "
                        f"policy.baseline_max_evals={policy.baseline_max_evals}; "
                        f"configure --baseline-max-evals during 'weave init' or pass "
                        f"--max-evals <= {policy.baseline_max_evals}"
                    )
                eff_max_evals = int(max_evals)

            wt = self.daemon.paths.worktree_dir
            has_git = self.daemon.workspace.has_git_repo()
            base_head = self.daemon.workspace.head_commit() if has_git else None
            base_branch = self.daemon.workspace.current_branch() if has_git else None
            baseline_branch = f"weave/baseline-{uuid.uuid4().hex[:8]}" if has_git else None
            baseline_commit: str | None = None

            if has_git and base_head is not None and baseline_branch is not None:
                self.daemon.workspace.checkout_new_branch(baseline_branch, base_head)

            prev_phase = self.daemon._active_phase
            prev_backends = self.daemon._allowed_backends_override
            prev_egress = self.daemon._egress_profile_override
            prev_base_cap = self.daemon._baseline_max_evals_override
            prev_agent_stop = self.daemon._agent_stop_requested
            prev_base_started = self.daemon._baseline_started_at
            prev_base_budget = self.daemon._baseline_budget_s

            self.daemon._active_phase = "baseline"
            self.daemon._allowed_backends_override = ("local",)
            self.daemon._egress_profile_override = egress_profile
            self.daemon._baseline_max_evals_override = eff_max_evals
            self.daemon._baseline_started_at = time.monotonic()
            self.daemon._baseline_budget_s = float(eff_budget_min) * 60.0
            self.daemon._agent_stop_requested = False
            self.daemon.reconfigure_egress(egress_profile, extra_domains=())

            budget_timer = threading.Timer(
                float(eff_budget_min) * 60.0,
                self.daemon.interrupt_active_adapter,
            )
            budget_timer.daemon = True
            session_result: SessionResult | None = None
            evals_before = self.daemon.db.count_evals(phases=("baseline",))

            try:
                self._maybe_ensure_llm_relay(resolved_adapter, context_overrides)
                baseline_overrides = {
                    **dict(context_overrides),
                    "baseline_budget_min": int(eff_budget_min),
                    "baseline_max_evals": int(eff_max_evals),
                }
                ctx = self._build_agent_context(
                    adapter=resolved_adapter,
                    session_mode=resolved_adapter.capabilities.default_session_mode,
                    phase="baseline",
                    episode_id=1,
                    host_state_dir=self.daemon.paths.lab_home / "agent_state" / "baseline",
                    context_overrides=baseline_overrides,
                )
                budget_timer.start()
                session_result = self._run_session_guarded(
                    resolved_adapter,
                    ctx,
                    episode_id=1,
                    session_mode=resolved_adapter.capabilities.default_session_mode,
                )
            finally:
                budget_timer.cancel()
                if has_git and base_head is not None:
                    baseline_commit = self.daemon.workspace.head_commit()
                    self.daemon.workspace.restore_branch_and_delete(
                        base_branch=base_branch,
                        base_head=base_head,
                        temp_branch=baseline_branch,
                    )

                baseline_transcript = wt / ".weave_agent" / "transcript.json"
                if baseline_transcript.exists() and not os.path.islink(baseline_transcript):
                    baseline_transcript.unlink(missing_ok=True)

                self.daemon._active_phase = prev_phase
                self.daemon._allowed_backends_override = prev_backends
                self.daemon._egress_profile_override = prev_egress
                self.daemon._baseline_max_evals_override = prev_base_cap
                self.daemon._baseline_started_at = prev_base_started
                self.daemon._baseline_budget_s = prev_base_budget
                self.daemon._agent_stop_requested = prev_agent_stop
                if self.daemon.is_running:
                    self.daemon.reconfigure_egress(
                        prev_egress if prev_egress is not None else policy.egress_profile,
                        extra_domains=policy.extra_egress_domains,
                    )

            baseline_evals = self.daemon.db.list_evals(phase="baseline")
            evals_after = len(baseline_evals)
            best_base = _select_best_receipt(
                baseline_evals,
                primary_metric=policy.primary_metric,
                higher_is_better=policy.higher_is_better,
            )

            anchor_written = False
            if best_base is not None:
                anchors = dict(self.daemon.db.get_anchors())
                anchor_payload = {
                    "eval_id": best_base.eval_id,
                    "primary_metric": best_base.primary_metric,
                    "higher_is_better": best_base.higher_is_better,
                    "primary_score": best_base.primary_score,
                    "git_commit": best_base.git_commit,
                    "code_tree_sha256": best_base.code_tree_sha256,
                    "checkpoint_sha256": best_base.checkpoint_sha256,
                    "infer_s": best_base.infer_s,
                    "ckpt_mb": best_base.ckpt_mb,
                }
                anchors["auto_baseline"] = anchor_payload
                self.daemon.ledger.write_anchors(anchors)
                sanitized_anchor_event: dict[str, Any] | None = None
                if policy.feedback_mode != FeedbackMode.FULL:
                    san_auto = self.daemon.ledger.sanitize_anchors_for_mirror(anchors).get(
                        "auto_baseline"
                    )
                    if isinstance(san_auto, Mapping):
                        sanitized_anchor_event = {"anchor": "auto_baseline", **dict(san_auto)}
                    else:
                        sanitized_anchor_event = {
                            "anchor": "auto_baseline",
                            "eval_id": None,
                            "primary_score": None,
                            "redacted": True,
                            "feedback_mode": policy.feedback_mode.value,
                        }
                self.daemon.ledger.append_event(
                    "anchor",
                    policy.lab_id,
                    {"anchor": "auto_baseline", **anchor_payload},
                    isolation_tier=resolved_adapter.capabilities.isolation_tier,
                    sanitized_payload=sanitized_anchor_event,
                )
                anchor_log_msg = (
                    f"Anchored auto_baseline: {best_base.primary_metric}=REDACTED "
                    f"({policy.feedback_mode.value})"
                    if policy.feedback_mode != FeedbackMode.FULL
                    else (
                        f"Anchored auto_baseline eval #{best_base.eval_id}: "
                        f"{best_base.primary_metric}={best_base.primary_score}"
                    )
                )
                self.daemon._publish_event(
                    "anchor",
                    message=(
                        f"Anchored auto_baseline eval #{best_base.eval_id}: "
                        f"{best_base.primary_metric}={best_base.primary_score}"
                    ),
                    campaign_log_message=anchor_log_msg,
                    data={"anchor": "auto_baseline", **anchor_payload},
                )
                anchor_written = True

            return BaselineSummary(
                lab_id=policy.lab_id,
                adapter_name=resolved_adapter.name,
                status=session_result.status if session_result is not None else "error",
                egress_profile=egress_profile,
                budget_min=eff_budget_min,
                max_evals=eff_max_evals,
                evals_run=max(0, evals_after - evals_before),
                best_eval_id=best_base.eval_id if best_base is not None else None,
                best_score=best_base.primary_score if best_base is not None else None,
                primary_metric=policy.primary_metric,
                higher_is_better=policy.higher_is_better,
                anchor_written=anchor_written,
                base_head_commit=base_head,
                baseline_commit=baseline_commit,
                elapsed_s=max(0.0, time.monotonic() - t0),
                session_result=session_result,
                error=session_result.error if session_result is not None else None,
            )

    # ------------------------------------------------------------------
    # Research Phase (continuous & episodic)
    # ------------------------------------------------------------------

    def _check_research_preflight(self) -> tuple[CampaignPolicy, str | None]:
        """Verify policy, ledger, val_eval ceiling, and remote compute budget before episode."""
        policy = self.daemon.verify_integrity()
        if self.daemon.stop_requested:
            return policy, "interrupted"
        if self.daemon.agent_stop_requested:
            return policy, "agent_stop"
        used_evals = self.daemon.db.count_evals(phases=("research",))
        if used_evals >= policy.max_val_evals:
            return policy, "max_val_evals"
        if self.daemon.is_compute_budget_exhausted():
            return policy, "max_compute_budget"
        return policy, None

    def _build_campaign_summary(
        self,
        *,
        policy: CampaignPolicy,
        adapter_name: str,
        session_mode: SessionMode,
        stop_reason: str,
        episode_results: list[SessionResult],
        elapsed_s: float,
        error_msg: str | None = None,
    ) -> CampaignSummary:
        research_evals = self.daemon.db.list_evals(phase="research")
        best_eval_id = self.daemon.db.get_best_eval_id()
        best_rec = self.daemon.db.get_eval(best_eval_id) if best_eval_id is not None else None
        if best_rec is None or best_rec.phase == "baseline":
            best_rec = _select_best_receipt(
                research_evals,
                primary_metric=policy.primary_metric,
                higher_is_better=policy.higher_is_better,
            )
            best_eval_id = best_rec.eval_id if best_rec is not None else None

        base_head_commit: str | None = (
            self.daemon.workspace.head_commit()
            if self.daemon.workspace.has_git_repo()
            else None
        )
        if policy.exploration_mode == ExplorationMode.PORTFOLIO:
            winner_branch_id = best_rec.branch_id if best_rec is not None else None
            winner_branch = (
                self.daemon.db.get_branch(winner_branch_id)
                if winner_branch_id is not None
                else None
            )
            branch_decisions = (
                self.daemon.db.list_decisions(branch_id=winner_branch_id)
                if winner_branch_id is not None
                else ()
            )
            head_commit = resolve_portfolio_winning_commit(
                best_rec,
                branches=(winner_branch,) if winner_branch is not None else (),
                decisions=branch_decisions,
                fallback_commit=base_head_commit,
            )
        else:
            head_commit = base_head_commit

        return CampaignSummary(
            lab_id=policy.lab_id,
            adapter_name=adapter_name,
            session_mode=session_mode,
            stop_reason=stop_reason,
            episodes_run=len(episode_results),
            total_turns=sum(r.turns for r in episode_results),
            val_evals_used=len(research_evals),
            compute_cost=self.daemon.compute_spent(),
            api_cost_usd=sum(r.api_cost_usd for r in episode_results),
            best_eval_id=best_eval_id,
            best_score=best_rec.primary_score if best_rec is not None else None,
            primary_metric=policy.primary_metric,
            higher_is_better=policy.higher_is_better,
            head_commit=head_commit,
            elapsed_s=max(0.0, elapsed_s),
            episode_results=episode_results,
            error=error_msg,
        )

    def run_research(
        self,
        adapter_name: str,
        *,
        session_mode: Literal["auto", "continuous", "episodic"] = "auto",
        max_episodes: int | None = None,
        adapter: AgentAdapter | None = None,
        max_parallel_branches: int | None = None,
        coordinator_model: str | None = None,
        coordinator_adapter: AgentAdapter | None = None,
        branch_adapter_factory: Callable[[str], AgentAdapter] | None = None,
        portfolio_schedule: PortfolioSchedule | str | None = None,
        coordinator_wake_every: int | None = None,
        **context_overrides: Any,
    ) -> CampaignSummary:
        """Execute continuous, episodic, or multi-branch portfolio research within hard ceilings."""
        if session_mode not in {"auto", "continuous", "episodic"}:
            raise ValueError(
                f"session_mode must be 'auto', 'continuous', or 'episodic', got {session_mode!r}"
            )
        if max_episodes is not None and max_episodes < 1:
            raise ValueError(f"max_episodes must be >= 1 when specified, got {max_episodes}")

        if self.daemon.policy.exploration_mode == ExplorationMode.PORTFOLIO:
            orch = PortfolioOrchestrator(self.daemon, self)
            return cast(
                CampaignSummary,
                orch.run_portfolio_research(
                    adapter_name,
                    session_mode=session_mode,
                    max_episodes=max_episodes,
                    adapter=adapter,
                    max_parallel_branches=max_parallel_branches,
                    coordinator_model=coordinator_model,
                    coordinator_adapter=coordinator_adapter,
                    branch_adapter_factory=branch_adapter_factory,
                    portfolio_schedule=portfolio_schedule,
                    coordinator_wake_every=coordinator_wake_every,
                    **context_overrides,
                ),
            )

        t0 = time.monotonic()
        with self._ensure_daemon_running():
            policy = self.daemon.verify_integrity()
            resolved_adapter = self._resolve_adapter(adapter_name, adapter)
            resolved_mode: SessionMode = (
                resolved_adapter.capabilities.default_session_mode
                if session_mode == "auto"
                else session_mode
            )
            effective_max_episodes: int | None
            if max_episodes is not None and policy.max_episodes is not None:
                effective_max_episodes = min(max_episodes, policy.max_episodes)
            elif max_episodes is not None:
                effective_max_episodes = max_episodes
            else:
                effective_max_episodes = policy.max_episodes

            prev_phase = self.daemon._active_phase
            prev_backends = self.daemon._allowed_backends_override
            prev_egress = self.daemon._egress_profile_override
            prev_agent_stop = self.daemon._agent_stop_requested

            self.daemon._active_phase = "research"
            self.daemon._allowed_backends_override = None
            self.daemon._egress_profile_override = None
            self.daemon._agent_stop_requested = False
            self.daemon.reconfigure_egress(
                policy.egress_profile,
                extra_domains=policy.extra_egress_domains,
            )

            episode_results: list[SessionResult] = []
            stop_reason = "agent_completed"
            error_msg: str | None = None

            try:
                self._maybe_ensure_llm_relay(resolved_adapter, context_overrides)
                base_episode_id = self.daemon.db.max_episode_id()

                if resolved_mode == "continuous":
                    policy, blocked_reason = self._check_research_preflight()
                    if blocked_reason is not None:
                        stop_reason = blocked_reason
                    else:
                        cont_ep_id = base_episode_id + 1
                        ctx = self._build_agent_context(
                            adapter=resolved_adapter,
                            session_mode="continuous",
                            phase="research",
                            episode_id=cont_ep_id,
                            host_state_dir=(
                                self.daemon.paths.lab_home / "agent_state" / "research"
                            ),
                            context_overrides=context_overrides,
                        )
                        res = self._run_session_guarded(
                            resolved_adapter,
                            ctx,
                            episode_id=cont_ep_id,
                            session_mode="continuous",
                        )
                        episode_results.append(res)
                        if self.daemon.agent_stop_requested:
                            stop_reason = "agent_stop"
                        elif self.daemon.stop_requested or res.status == "interrupted":
                            raw_reason = self.daemon.stop_reason
                            if raw_reason and "budget_tripped" in raw_reason:
                                stop_reason = "budget_tripped"
                                error_msg = raw_reason
                            else:
                                stop_reason = "interrupted"
                                if raw_reason and raw_reason != "stop_requested":
                                    error_msg = raw_reason
                        elif res.status == "error":
                            stop_reason = "error"
                            error_msg = res.error
                        elif res.status == "max_turns":
                            stop_reason = "max_turns"
                        else:
                            stop_reason = "agent_completed"
                else:
                    # Episodic loop: fresh bounded episodes until ceilings, decide stop, or signal.
                    episodes_run = 0
                    consecutive_noop_errors = 0
                    consecutive_noops = 0
                    while True:
                        policy, blocked_reason = self._check_research_preflight()
                        if blocked_reason is not None:
                            stop_reason = blocked_reason
                            break
                        if (
                            effective_max_episodes is not None
                            and episodes_run >= effective_max_episodes
                        ):
                            stop_reason = "max_episodes"
                            break

                        episodes_run += 1
                        episode_idx = base_episode_id + episodes_run
                        decisions_before = len(self.daemon.db.list_decisions())
                        evals_before = self.daemon.db.count_evals(phases=("research",))
                        ws_before = self._workspace_state_token()
                        ep_state_dir = (
                            self.daemon.paths.lab_home
                            / "agent_state"
                            / f"ep_{episode_idx:04d}_{uuid.uuid4().hex[:6]}"
                        )
                        ctx = self._build_agent_context(
                            adapter=resolved_adapter,
                            session_mode="episodic",
                            phase="research",
                            episode_id=episode_idx,
                            host_state_dir=ep_state_dir,
                            context_overrides=context_overrides,
                        )
                        res = self._run_session_guarded(
                            resolved_adapter,
                            ctx,
                            episode_id=episode_idx,
                            session_mode="episodic",
                        )
                        episode_results.append(res)

                        if self.daemon.agent_stop_requested:
                            stop_reason = "agent_stop"
                            break
                        if self.daemon.stop_requested or res.status == "interrupted":
                            raw_reason = self.daemon.stop_reason
                            if raw_reason and "budget_tripped" in raw_reason:
                                stop_reason = "budget_tripped"
                                error_msg = raw_reason
                            else:
                                stop_reason = "interrupted"
                                if raw_reason and raw_reason != "stop_requested":
                                    error_msg = raw_reason
                            break

                        decisions_after = len(self.daemon.db.list_decisions())
                        evals_after = self.daemon.db.count_evals(phases=("research",))
                        dirty_tracked = self._has_uncommitted_tracked_changes()

                        if decisions_after == decisions_before and dirty_tracked:
                            rollback_sha = self.daemon.workspace.rollback_dirty_exit()
                            crash_payload = {
                                "reason": "crash/no_decision",
                                "episode_id": episode_idx,
                                "rollback_commit": rollback_sha,
                                "session_status": res.status,
                            }
                            self.daemon.ledger.append_event(
                                "crash",
                                policy.lab_id,
                                crash_payload,
                                isolation_tier=resolved_adapter.capabilities.isolation_tier,
                            )
                            self.daemon._publish_event(
                                "decision",
                                message=(
                                    f"Episode {episode_idx} dirty exit rolled back "
                                    "(crash/no_decision)"
                                ),
                                data=crash_payload,
                                isolation_tier=resolved_adapter.capabilities.isolation_tier,
                            )
                            dirty_tracked = False

                        ws_after = self._workspace_state_token()
                        workspace_changed = dirty_tracked or (ws_after != ws_before)

                        evals_delta = evals_after - evals_before
                        decisions_delta = decisions_after - decisions_before
                        if (
                            res.status == "error"
                            and decisions_delta == 0
                            and evals_delta == 0
                            and not workspace_changed
                        ):
                            consecutive_noop_errors += 1
                            if consecutive_noop_errors >= 3:
                                stop_reason = "error"
                                error_msg = res.error
                                break
                        else:
                            consecutive_noop_errors = 0

                        if evals_delta == 0 and decisions_delta == 0 and not workspace_changed:
                            consecutive_noops += 1
                            if consecutive_noops >= 3:
                                stop_reason = "consecutive_noop_episodes"
                                break
                        else:
                            consecutive_noops = 0
            finally:
                self.daemon._active_phase = prev_phase
                self.daemon._allowed_backends_override = prev_backends
                self.daemon._egress_profile_override = prev_egress
                self.daemon._agent_stop_requested = prev_agent_stop

            return self._build_campaign_summary(
                policy=policy,
                adapter_name=resolved_adapter.name,
                session_mode=resolved_mode,
                stop_reason=stop_reason,
                episode_results=episode_results,
                elapsed_s=max(0.0, time.monotonic() - t0),
                error_msg=error_msg,
            )

    # ------------------------------------------------------------------
    # Sealed OOD evaluation (post-campaign host-only replay)
    # ------------------------------------------------------------------

    def run_sealed_test(
        self,
        eval_id: int,
        suites: Mapping[str, Path] | None = None,
        *,
        backend: str = "local",
        gpu: str | None = None,
        separate_eval_vm: bool = False,
        allow_over_budget: bool = False,
        task_config_overrides: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Replay archived `eval_id` against sealed OOD suites without modifying `/lab/records/`."""
        if not self.daemon.is_running and (
            _is_daemon_lock_held(self.daemon.daemon_lock_path)
            or _probe_control_sock_active(self.daemon.control_sock)
        ):
            raise RuntimeError(
                f"Cannot run sealed OOD test for lab {self.daemon.paths.lab_home.name!r} while "
                "another LabDaemon is active (daemon.lock / control.sock in use); "
                "stop the active campaign first."
            )
        with self._ensure_daemon_running():
            self.daemon.verify_integrity()
            resolved_suites = dict(suites) if suites is not None else None
            if not resolved_suites:
                prepared = self.daemon._resolve_prepared_splits()
                if prepared is None or not prepared.ood_inputs_paths:
                    raise ValueError("No OOD suites provided or registered in prepared_splits")
                resolved_suites = dict(prepared.ood_inputs_paths)
            return self.daemon.grader.run_sealed_test(
                eval_id,
                resolved_suites,
                backend=backend,
                gpu=gpu,
                separate_eval_vm=separate_eval_vm,
                allow_over_budget=allow_over_budget,
                task_config_overrides=task_config_overrides,
            )

    def run_sealed_ensemble_test(
        self,
        ensemble: EnsembleSpec,
        suites: Mapping[str, Path] | None = None,
        *,
        backend: str = "local",
        gpu: str | None = None,
        separate_eval_vm: bool = False,
        allow_over_budget: bool = False,
        parallel_replay_workers: int | None = None,
        task_config_overrides: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Replay all archived members of `ensemble` against sealed OOD/test suites."""
        if not self.daemon.is_running and (
            _is_daemon_lock_held(self.daemon.daemon_lock_path)
            or _probe_control_sock_active(self.daemon.control_sock)
        ):
            raise RuntimeError(
                f"Cannot run sealed ensemble test for lab {self.daemon.paths.lab_home.name!r} "
                "while another LabDaemon is active (daemon.lock / control.sock in use); "
                "stop the active campaign first."
            )
        with self._ensure_daemon_running():
            self.daemon.verify_integrity()
            resolved_suites = dict(suites) if suites is not None else None
            if not resolved_suites:
                prepared = self.daemon._resolve_prepared_splits()
                if prepared is None or not prepared.ood_inputs_paths:
                    raise ValueError("No OOD suites provided or registered in prepared_splits")
                resolved_suites = dict(prepared.ood_inputs_paths)
            return self.daemon.grader.run_sealed_ensemble_test(
                ensemble,
                resolved_suites,
                backend=backend,
                gpu=gpu,
                separate_eval_vm=separate_eval_vm,
                allow_over_budget=allow_over_budget,
                parallel_replay_workers=parallel_replay_workers,
                task_config_overrides=task_config_overrides,
            )


__all__ = [
    "BaselineSummary",
    "BranchBudgetExceededError",
    "BranchEvalLimitExceededError",
    "BudgetAmendmentResult",
    "CampaignEngine",
    "CampaignSummary",
    "LabDaemon",
    "PortfolioError",
    "PortfolioOrchestrator",
    "amend_lab_budget",
]
