"""Zone 1 Multi-Branch Portfolio policy, Coordinator RPCs, and Successive Halving orchestrator."""

from __future__ import annotations

import concurrent.futures
import contextlib
import errno
import hashlib
import math
import os
import secrets
import shutil
import stat
import threading
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from weave.agents.base import AgentAdapter, SessionMode, SessionResult
from weave.agents.prompt import build_branch_prompt, build_coordinator_prompt
from weave.agents.registry import get_agent
from weave.lab.broker import BrokerTokenContext
from weave.lab.db import BudgetExceededError
from weave.lab.diversity import compute_signature_error_corr, load_error_signature
from weave.lab.evidence import (
    render_verified_evidence_markdown,
    validate_findings_eval_citations,
    write_verified_evidence,
)
from weave.lab.grader import EvalLimitExceededError
from weave.lab.pareto import compute_pareto_frontier
from weave.paths import (
    SymlinkViolationError,
    atomic_write_text,
    validate_branch_id,
)
from weave.types import (
    PORTFOLIO_PALETTE,
    BranchRecord,
    BranchState,
    CampaignPolicy,
    DecisionRecord,
    EvalReceipt,
    ExplorationMode,
    FeedbackMode,
    IsolationTier,
    RoundAllocation,
    branch_color_hex,
    has_limit_violation,
)

MAX_SHARED_FINDINGS_BYTES = 256 * 1024
_TERMINAL_ALLOC_STATUSES: frozenset[str] = frozenset({"completed", "pruned", "failed"})
_TERMINAL_BRANCH_STATES: frozenset[BranchState] = frozenset(
    {BranchState.PRUNED, BranchState.FAILED}
)
_TERMINAL_COMPLETION_STOP_REASONS: frozenset[str] = frozenset(
    {"max_val_evals", "max_compute_budget", "agent_stop", "agent_completed"}
)


class PortfolioError(RuntimeError):
    """Raised when a Coordinator portfolio RPC or orchestration precondition fails."""


class BranchBudgetExceededError(BudgetExceededError):
    """Raised fail-closed when a branch hits its per-round compute budget ceiling."""


class BranchEvalLimitExceededError(EvalLimitExceededError):
    """Raised fail-closed when a branch hits its per-round validation evaluation ceiling."""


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


def resolve_portfolio_winning_commit(
    best_eval: EvalReceipt | None,
    *,
    branches: Sequence[BranchRecord],
    decisions: Sequence[DecisionRecord] = (),
    fallback_commit: str | None = None,
) -> str | None:
    """Resolve the winning branch's kept commit for a portfolio lab.

    `weave eval` records the commit BEFORE `weave decide keep` commits; when the winning branch
    keeps that evaluation, `WorkspaceManager.apply_decision` updates `branch.head_commit` (and the
    decision's `git_commit`) to the new kept commit. Prefer `branch.head_commit`, falling back to
    the branch's latest matching/recorded decision commit, then `best_eval.git_commit`, then
    `fallback_commit` (base worktree `HEAD`).
    """
    if best_eval is not None and best_eval.branch_id is not None:
        winner_branch = next(
            (br for br in branches if br.branch_id == best_eval.branch_id),
            None,
        )
        if winner_branch is not None and winner_branch.head_commit:
            return winner_branch.head_commit
        for dec in reversed(decisions):
            if (
                dec.branch_id == best_eval.branch_id
                and dec.eval_id == best_eval.eval_id
                and dec.git_commit
            ):
                return dec.git_commit
        for dec in reversed(decisions):
            if dec.branch_id == best_eval.branch_id and dec.git_commit:
                return dec.git_commit
        if best_eval.git_commit:
            return best_eval.git_commit
    if fallback_commit:
        return fallback_commit
    if best_eval is not None and best_eval.git_commit:
        return best_eval.git_commit
    return fallback_commit


def _opt_finite_float(raw: Any) -> float | None:
    if isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)):
        val = float(raw)
        return val if math.isfinite(val) else None
    return None


def build_portfolio_diversity(
    *,
    archive_dir: Path,
    branches: Sequence[BranchRecord],
    eligible_evals: Sequence[EvalReceipt],
    pairs: Sequence[Mapping[str, Any]],
    primary_metric: str,
    higher_is_better: bool,
    feedback_mode: FeedbackMode,
    has_redacted_evals: bool = False,
    strict_web_redaction: bool = False,
) -> dict[str, Any]:
    """Build cross-branch error-correlation matrix and best-pair blend gain payload."""
    branch_ids = [b.branch_id for b in branches]

    if feedback_mode in (FeedbackMode.LADDER, FeedbackMode.THRESHOLDOUT):
        return {
            "redacted": True,
            "feedback_mode": feedback_mode.value,
            "branch_ids": branch_ids,
            "eval_ids": {} if strict_web_redaction else {bid: None for bid in branch_ids},
            "error_correlation_matrix": None,
            "best_pair_blend_gain": None,
        }

    evals_by_branch: dict[str, list[EvalReceipt]] = {}
    for ev in eligible_evals:
        if (
            ev.branch_id is None
            or ev.redacted
            or ev.primary_metric != primary_metric
            or ev.primary_score is None
            or not math.isfinite(ev.primary_score)
        ):
            continue
        evals_by_branch.setdefault(ev.branch_id, []).append(ev)

    eval_ids: dict[str, int | None] = {}
    for branch in branches:
        candidates = evals_by_branch.get(branch.branch_id, [])
        rep: EvalReceipt | None = None
        if branch.best_eval_id is not None:
            for ev in candidates:
                if ev.eval_id == branch.best_eval_id:
                    rep = ev
                    break
        if rep is None and candidates:
            rep = _select_best_receipt(
                candidates,
                primary_metric=primary_metric,
                higher_is_better=higher_is_better,
            )
        eval_ids[branch.branch_id] = rep.eval_id if rep is not None else None

    if len(branches) < 2:
        _ = has_redacted_evals
        return {
            "redacted": False,
            "branch_ids": branch_ids,
            "eval_ids": eval_ids,
            "error_correlation_matrix": None,
            "best_pair_blend_gain": None,
        }

    pair_map: dict[tuple[int, int], Mapping[str, Any]] = {}
    evals_in_pairs: set[int] = set()
    for p in pairs:
        if str(p.get("primary_metric") or "") != primary_metric:
            continue
        raw_ea = p.get("eval_a")
        raw_eb = p.get("eval_b")
        if (
            isinstance(raw_ea, bool)
            or isinstance(raw_eb, bool)
            or not isinstance(raw_ea, int)
            or not isinstance(raw_eb, int)
            or raw_ea < 1
            or raw_eb < 1
            or raw_ea == raw_eb
        ):
            continue
        key = (raw_ea, raw_eb) if raw_ea < raw_eb else (raw_eb, raw_ea)
        pair_map[key] = p
        if (
            _opt_finite_float(p.get("error_corr")) is not None
            or _opt_finite_float(p.get("blend_gain")) is not None
        ):
            evals_in_pairs.add(key[0])
            evals_in_pairs.add(key[1])

    sig_cache: dict[int, dict[str, Any] | None] = {}

    def _sig_path_for(eval_id: int) -> Path | None:
        cand = archive_dir / f"eval_{eval_id:04d}" / "error_signature.npz"
        if os.path.islink(archive_dir) or os.path.islink(cand.parent) or os.path.islink(cand):
            return None
        return cand if cand.is_file() else None

    def _load_sig_cached(eval_id: int) -> dict[str, Any] | None:
        if eval_id in sig_cache:
            return sig_cache[eval_id]
        sig_p = _sig_path_for(eval_id)
        if sig_p is None:
            sig_cache[eval_id] = None
            return None
        try:
            loaded = load_error_signature(sig_p)
        except Exception:
            loaded = None
        sig_cache[eval_id] = loaded
        return loaded

    has_sig: list[bool] = []
    for bid in branch_ids:
        eid = eval_ids[bid]
        if eid is None:
            has_sig.append(False)
        else:
            has_sig.append(_sig_path_for(eid) is not None or eid in evals_in_pairs)

    if sum(1 for ok in has_sig if ok) < 2:
        return {
            "redacted": False,
            "branch_ids": branch_ids,
            "eval_ids": eval_ids,
            "error_correlation_matrix": None,
            "best_pair_blend_gain": None,
        }

    k = len(branches)
    matrix: list[list[float | None]] = [[None] * k for _ in range(k)]
    for i in range(k):
        if has_sig[i]:
            matrix[i][i] = 1.0

    best_pair_blend_gain: dict[str, Any] | None = None
    best_pair_key: tuple[str, str] | None = None
    for i in range(k):
        ea = eval_ids[branch_ids[i]]
        if ea is None or not has_sig[i]:
            continue
        for j in range(i + 1, k):
            eb = eval_ids[branch_ids[j]]
            if eb is None or not has_sig[j]:
                continue
            if ea == eb:
                matrix[i][j] = 1.0
                matrix[j][i] = 1.0
                continue

            row = pair_map.get((ea, eb) if ea < eb else (eb, ea))
            corr = _opt_finite_float(row.get("error_corr")) if row is not None else None
            if corr is None:
                sig_a = _load_sig_cached(ea)
                sig_b = _load_sig_cached(eb)
                if sig_a is not None and sig_b is not None:
                    corr = _opt_finite_float(compute_signature_error_corr(sig_a, sig_b))
            if corr is not None:
                matrix[i][j] = corr
                matrix[j][i] = corr

            if row is not None:
                bg = _opt_finite_float(row.get("blend_gain"))
                bs = _opt_finite_float(row.get("blend_score"))
                bss = _opt_finite_float(row.get("best_single_score"))
                if bg is not None and bs is not None and bss is not None:
                    ba, bb = branch_ids[i], branch_ids[j]
                    if ba <= bb:
                        pair_key = (ba, bb)
                        cand: dict[str, Any] = {
                            "branch_a": ba,
                            "branch_b": bb,
                            "eval_a": ea,
                            "eval_b": eb,
                            "blend_score": bs,
                            "best_single_score": bss,
                            "blend_gain": bg,
                            "metric": primary_metric,
                        }
                    else:
                        pair_key = (bb, ba)
                        cand = {
                            "branch_a": bb,
                            "branch_b": ba,
                            "eval_a": eb,
                            "eval_b": ea,
                            "blend_score": bs,
                            "best_single_score": bss,
                            "blend_gain": bg,
                            "metric": primary_metric,
                        }
                    if best_pair_blend_gain is None or best_pair_key is None:
                        best_pair_blend_gain = cand
                        best_pair_key = pair_key
                    else:
                        prev_bg = float(best_pair_blend_gain["blend_gain"])
                        if bg > prev_bg or (bg == prev_bg and pair_key < best_pair_key):
                            best_pair_blend_gain = cand
                            best_pair_key = pair_key

    return {
        "redacted": False,
        "branch_ids": branch_ids,
        "eval_ids": eval_ids,
        "error_correlation_matrix": matrix,
        "best_pair_blend_gain": best_pair_blend_gain,
    }


def _validate_non_negative_float(raw: Any, *, name: str) -> float:
    if isinstance(raw, bool):
        raise PortfolioError(f"{name} must be a non-negative finite number, got {raw!r}")
    try:
        val = float(raw)
    except (TypeError, ValueError) as exc:
        raise PortfolioError(f"{name} must be a non-negative finite number, got {raw!r}") from exc
    if not math.isfinite(val) or val < 0.0:
        raise PortfolioError(f"{name} must be a non-negative finite number, got {raw!r}")
    return val


def _validate_non_negative_int(raw: Any, *, name: str) -> int:
    if isinstance(raw, bool):
        raise PortfolioError(f"{name} must be a non-negative integer, got {raw!r}")
    if isinstance(raw, float) and not raw.is_integer():
        raise PortfolioError(f"{name} must be a non-negative integer, got {raw!r}")
    try:
        val = int(raw)
    except (TypeError, ValueError) as exc:
        raise PortfolioError(f"{name} must be a non-negative integer, got {raw!r}") from exc
    if val < 0:
        raise PortfolioError(f"{name} must be a non-negative integer, got {raw!r}")
    return val


def _validate_positive_int(raw: Any, *, name: str) -> int:
    val = _validate_non_negative_int(raw, name=name)
    if val < 1:
        raise PortfolioError(f"{name} must be an integer >= 1, got {raw!r}")
    return val


def _validate_git_ref(raw_ref: str, *, name: str) -> str:
    cleaned = raw_ref.strip()
    if (
        not cleaned
        or cleaned.startswith("-")
        or any(ch in cleaned for ch in ("\x00", "\n", "\r", " ", "\t"))
    ):
        raise PortfolioError(f"Invalid {name}: {raw_ref!r}")
    return cleaned


def _copy_base_eda_if_present(base_wt: Path, branch_wt: Path) -> None:
    """Safely seed a new branch's `memory/eda.md` from base Round 0 EDA if present."""
    src_mem = base_wt / "memory"
    src_eda = src_mem / "eda.md"
    dst_mem = branch_wt / "memory"
    dst_eda = dst_mem / "eda.md"
    if os.path.islink(src_mem) or os.path.islink(src_eda) or not os.path.lexists(src_eda):
        return
    if os.path.islink(dst_mem) or os.path.islink(dst_eda) or os.path.lexists(dst_eda):
        return
    try:
        fd = os.open(src_eda, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise SymlinkViolationError(f"Symlink disallowed in EDA file: {src_eda}") from exc
        return
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            return
        chunks: list[bytes] = []
        total = 0
        while chunk := os.read(fd, 65536):
            total += len(chunk)
            if total > MAX_SHARED_FINDINGS_BYTES:
                break
            chunks.append(chunk)
        content = b"".join(chunks).decode("utf-8", errors="replace")
    finally:
        os.close(fd)
    dst_mem.mkdir(parents=True, exist_ok=True)
    atomic_write_text(dst_eda, content, mode=0o644)


class PortfolioOrchestrator:
    """Zone 1 coordinator RPC handler and Multi-Round Successive Halving orchestrator."""

    def __init__(self, daemon: Any, engine: Any = None) -> None:
        self.daemon = daemon
        self.engine = engine
        self._rpc_lock = threading.RLock()

    # ------------------------------------------------------------------
    # Global ceiling & target round helpers
    # ------------------------------------------------------------------

    def _remaining_global_budget_and_evals(self) -> tuple[float, int]:
        policy = self.daemon.policy
        used_evals = int(self.daemon.db.count_evals(phases=("research",)))
        remaining_evals = max(0, int(policy.max_val_evals) - used_evals)
        if float(policy.max_compute_budget) > 0.0:
            live_spent = float(self.daemon.compute_live_spent())
            remaining_budget = max(0.0, float(policy.max_compute_budget) - live_spent)
        else:
            remaining_budget = 0.0
        return remaining_budget, remaining_evals

    def _validate_caps_against_global(
        self,
        raw_budget_cap: Any,
        raw_eval_cap: Any,
        *,
        round_id: int | None = None,
        exclude_branch_id: str | None = None,
    ) -> tuple[float, int]:
        budget_cap = _validate_non_negative_float(raw_budget_cap, name="budget_cap")
        eval_cap = _validate_non_negative_int(raw_eval_cap, name="eval_cap")
        remaining_budget, remaining_evals = self._remaining_global_budget_and_evals()

        committed_round_budget = 0.0
        committed_round_evals = 0
        if round_id is not None:
            for existing in self.daemon.db.list_round_allocations(round_id=round_id):
                if exclude_branch_id is not None and existing.branch_id == exclude_branch_id:
                    continue
                if existing.status in {"pending", "running"}:
                    committed_round_evals += max(
                        0, int(existing.eval_cap) - int(existing.evals_used)
                    )
                    committed_round_budget += max(
                        0.0, float(existing.budget_cap) - float(existing.cost_spent)
                    )

        total_evals_needed = committed_round_evals + eval_cap
        if total_evals_needed > remaining_evals:
            if committed_round_evals > 0 and round_id is not None:
                raise PortfolioError(
                    f"Cumulative round {round_id} eval_cap ({total_evals_needed} = "
                    f"{committed_round_evals} allocated + {eval_cap} requested) "
                    f"exceeds remaining global val evals ({remaining_evals})"
                )
            raise PortfolioError(
                f"eval_cap ({eval_cap}) exceeds remaining global val evals ({remaining_evals})"
            )

        if float(self.daemon.policy.max_compute_budget) > 0.0:
            total_budget_needed = committed_round_budget + budget_cap
            if total_budget_needed > remaining_budget + 1e-6:
                if committed_round_budget > 0.0 and round_id is not None:
                    raise PortfolioError(
                        f"Cumulative round {round_id} budget_cap ({total_budget_needed:.4f} = "
                        f"{committed_round_budget:.4f} allocated + {budget_cap:.4f} requested) "
                        f"exceeds remaining global compute budget "
                        f"({remaining_budget:.4f} {self.daemon.policy.budget_unit})"
                    )
                raise PortfolioError(
                    f"budget_cap ({budget_cap:.4f}) exceeds remaining global compute budget "
                    f"({remaining_budget:.4f} {self.daemon.policy.budget_unit})"
                )
        return budget_cap, eval_cap

    def _next_runnable_round(self, *, min_round: int) -> int | None:
        """Return the lowest `round_id >= min_round` with pending/running work on live branches."""
        branch_map = {b.branch_id: b for b in self.daemon.db.list_branches()}
        candidates: list[int] = []
        for alloc in self.daemon.db.list_round_allocations():
            if alloc.round_id < min_round:
                continue
            if alloc.status not in {"pending", "running"}:
                continue
            br = branch_map.get(alloc.branch_id)
            if br is None or br.state in _TERMINAL_BRANCH_STATES:
                continue
            candidates.append(int(alloc.round_id))
        return min(candidates) if candidates else None

    def _resolve_default_target_round(self) -> int:
        active_round = getattr(self.daemon, "_active_round_id", None)
        min_round = (
            int(active_round) + 1
            if (active_round is not None and active_round > 0)
            else 1
        )
        next_r = self._next_runnable_round(min_round=min_round)
        if next_r is not None:
            return next_r
        max_rid = int(self.daemon.db.max_round_id())
        if max_rid < min_round:
            return min_round
        return max_rid + 1

    # ------------------------------------------------------------------
    # Coordinator RPC dispatcher (`portfolio`)
    # ------------------------------------------------------------------

    def handle_portfolio(self, params: dict[str, Any]) -> dict[str, Any]:
        """Dispatch Coordinator-only portfolio RPC actions."""
        action = str(params.get("action") or "").strip().lower()
        if action == "create_branch":
            return self._handle_create_branch(params)
        if action == "allocate_round":
            return self._handle_allocate_round(params)
        if action == "prune_branch":
            return self._handle_prune_branch(params)
        if action == "write_shared_findings":
            return self._handle_write_shared_findings(params)
        if action in {"status", "list_branches", "summary"}:
            return self.portfolio_status_payload()
        raise PortfolioError(f"Unsupported portfolio action: {action!r}")

    def _handle_create_branch(self, params: dict[str, Any]) -> dict[str, Any]:
        with self._rpc_lock:
            raw_branch_id = params.get("branch_id")
            if not isinstance(raw_branch_id, str) or not raw_branch_id.strip():
                raise PortfolioError("create_branch requires non-empty 'branch_id'")
            safe_branch = validate_branch_id(raw_branch_id.strip())

            if self.daemon.db.get_branch(safe_branch) is not None:
                raise PortfolioError(f"Branch {safe_branch!r} already exists")

            display_name = str(params.get("display_name") or "").strip() or safe_branch
            architecture_family = str(params.get("architecture_family") or "").strip()
            if not architecture_family:
                raise PortfolioError("create_branch requires non-empty 'architecture_family'")
            hypothesis = str(params.get("hypothesis") or "").strip()
            directives = str(params.get("directives") or "").strip()

            raw_round = params.get("round_id")
            target_round = (
                _validate_positive_int(raw_round, name="round_id")
                if raw_round is not None
                else self._resolve_default_target_round()
            )

            budget_cap, eval_cap = self._validate_caps_against_global(
                params.get("budget_cap", 0.0),
                params.get("eval_cap", 0),
                round_id=target_round,
                exclude_branch_id=safe_branch,
            )

            raw_parent_branch = params.get("parent_branch_id")
            parent_branch_id: str | None = None
            if raw_parent_branch is not None and str(raw_parent_branch).strip():
                parent_branch_id = validate_branch_id(str(raw_parent_branch).strip())

            raw_parent_commit = params.get("parent_commit")
            parent_commit: str | None = None
            if raw_parent_commit is not None and str(raw_parent_commit).strip():
                parent_commit = _validate_git_ref(str(raw_parent_commit), name="parent_commit")

            if parent_commit is not None:
                if (
                    parent_branch_id is not None
                    and self.daemon.db.get_branch(parent_branch_id) is None
                ):
                    raise PortfolioError(f"Unknown parent_branch_id: {parent_branch_id!r}")
                base_ref = parent_commit
            elif parent_branch_id is not None:
                parent_rec = self.daemon.db.get_branch(parent_branch_id)
                if parent_rec is None:
                    raise PortfolioError(f"Unknown parent_branch_id: {parent_branch_id!r}")
                base_ref = parent_rec.head_commit or parent_rec.base_commit or "HEAD"
                parent_commit = parent_rec.head_commit or parent_rec.base_commit
            else:
                base_ref = "HEAD"

            branch_wt, base_commit_sha = self.daemon.workspace.create_branch_worktree(
                safe_branch,
                base_ref=base_ref,
            )
            _copy_base_eda_if_present(self.daemon.paths.worktree_dir, branch_wt)

            existing_branches = self.daemon.db.list_branches()
            color_slot = len(existing_branches)
            color_hex = branch_color_hex(color_slot)

            now = datetime.now(UTC)
            branch_rec = BranchRecord(
                branch_id=safe_branch,
                lab_id=self.daemon.policy.lab_id,
                display_name=display_name,
                architecture_family=architecture_family,
                hypothesis=hypothesis,
                color_slot=color_slot,
                state=BranchState.PENDING,
                parent_branch_id=parent_branch_id,
                parent_commit=parent_commit or (base_commit_sha if parent_branch_id else None),
                base_commit=base_commit_sha,
                head_commit=base_commit_sha,
                best_eval_id=None,
                created_round=target_round,
                pruned_round=None,
                prune_rationale=None,
                cumulative_cost=0.0,
                evals_used=0,
                round_budget_cap=budget_cap,
                round_eval_cap=eval_cap,
                created_at=now,
                updated_at=now,
            )
            alloc = RoundAllocation(
                round_id=target_round,
                branch_id=safe_branch,
                budget_cap=budget_cap,
                eval_cap=eval_cap,
                directives=directives,
                status="pending",
            )
            self.daemon.db.upsert_branch(branch_rec)
            self.daemon.db.upsert_round_allocation(alloc)

            event_data: dict[str, Any] = {
                "branch_id": safe_branch,
                "round_id": target_round,
                "display_name": display_name,
                "architecture_family": architecture_family,
                "hypothesis": hypothesis,
                "color_slot": color_slot,
                "color_hex": color_hex,
                "parent_branch_id": parent_branch_id,
                "parent_commit": branch_rec.parent_commit,
                "base_commit": base_commit_sha,
                "budget_cap": budget_cap,
                "eval_cap": eval_cap,
            }
            self.daemon.ledger.record_portfolio_event(
                "portfolio_branch_created",
                event_data,
                lab_id=self.daemon.policy.lab_id,
                isolation_tier=self.daemon._current_isolation_tier(),
            )
            self.daemon._publish_event(
                "portfolio_branch_created",
                message=f"Created branch {safe_branch} ({display_name}) for round {target_round}",
                data=event_data,
                branch_id=safe_branch,
                round_id=target_round,
            )
            return {
                "ok": True,
                "branch": branch_rec.model_dump(mode="json"),
                "allocation": alloc.model_dump(mode="json"),
                "color_hex": color_hex,
                "worktree_dir": str(branch_wt),
            }

    def _handle_allocate_round(self, params: dict[str, Any]) -> dict[str, Any]:
        with self._rpc_lock:
            round_id = _validate_positive_int(params.get("round_id"), name="round_id")
            raw_branch_id = params.get("branch_id")
            if not isinstance(raw_branch_id, str) or not raw_branch_id.strip():
                raise PortfolioError("allocate_round requires non-empty 'branch_id'")
            safe_branch = validate_branch_id(raw_branch_id.strip())

            branch = self.daemon.db.get_branch(safe_branch)
            if branch is None:
                raise PortfolioError(f"Unknown branch_id: {safe_branch!r}")
            if branch.state in _TERMINAL_BRANCH_STATES:
                raise PortfolioError(
                    f"Cannot allocate round for branch {safe_branch!r} "
                    f"in terminal state {branch.state.value!r}"
                )

            active_round = getattr(self.daemon, "_active_round_id", None)
            if active_round is not None and active_round > 0 and round_id <= active_round:
                raise PortfolioError(
                    f"Cannot allocate_round for past/current round {round_id} "
                    f"(active round is {active_round}); allocate a future round (> {active_round})"
                )

            existing_alloc = self.daemon.db.get_round_allocation(round_id, safe_branch)
            if existing_alloc is not None and existing_alloc.status in _TERMINAL_ALLOC_STATUSES:
                raise PortfolioError(
                    f"Cannot re-allocate completed/terminal round {round_id} for branch "
                    f"{safe_branch!r} (status={existing_alloc.status!r})"
                )

            round_allocs = self.daemon.db.list_round_allocations(round_id=round_id)
            if round_allocs and all(a.status in _TERMINAL_ALLOC_STATUSES for a in round_allocs):
                raise PortfolioError(
                    f"Cannot allocate_round for already-completed round {round_id}; "
                    f"allocate a future round (> {round_id})"
                )

            all_allocs = self.daemon.db.list_round_allocations()
            if any(
                a.round_id > round_id
                and a.status in {"running", *_TERMINAL_ALLOC_STATUSES}
                for a in all_allocs
            ):
                raise PortfolioError(
                    f"Cannot allocate_round for past round {round_id}: a later round has "
                    "already started or completed"
                )

            budget_cap, eval_cap = self._validate_caps_against_global(
                params.get("budget_cap", 0.0),
                params.get("eval_cap", 0),
                round_id=round_id,
                exclude_branch_id=safe_branch,
            )
            directives = str(params.get("directives") or "").strip()

            updated_branch = self.daemon.db.update_branch_state(
                safe_branch,
                BranchState.PENDING,
                round_budget_cap=budget_cap,
                round_eval_cap=eval_cap,
            )
            alloc = RoundAllocation(
                round_id=round_id,
                branch_id=safe_branch,
                budget_cap=budget_cap,
                eval_cap=eval_cap,
                evals_used=existing_alloc.evals_used if existing_alloc is not None else 0,
                cost_spent=existing_alloc.cost_spent if existing_alloc is not None else 0.0,
                directives=directives,
                status="pending",
                started_at=existing_alloc.started_at if existing_alloc is not None else None,
            )
            self.daemon.db.upsert_round_allocation(alloc)

            event_data: dict[str, Any] = {
                "round_id": round_id,
                "branch_id": safe_branch,
                "budget_cap": budget_cap,
                "eval_cap": eval_cap,
                "directives": directives,
            }
            self.daemon.ledger.record_portfolio_event(
                "portfolio_round_allocated",
                event_data,
                lab_id=self.daemon.policy.lab_id,
                isolation_tier=self.daemon._current_isolation_tier(),
            )
            self.daemon._publish_event(
                "portfolio_round_allocated",
                message=(
                    f"Allocated round {round_id} for {safe_branch} "
                    f"(budget_cap={budget_cap:.2f}, eval_cap={eval_cap})"
                ),
                data=event_data,
                branch_id=safe_branch,
                round_id=round_id,
            )
            return {
                "ok": True,
                "branch": updated_branch.model_dump(mode="json"),
                "allocation": alloc.model_dump(mode="json"),
            }

    def _handle_prune_branch(self, params: dict[str, Any]) -> dict[str, Any]:
        with self._rpc_lock:
            raw_branch_id = params.get("branch_id")
            if not isinstance(raw_branch_id, str) or not raw_branch_id.strip():
                raise PortfolioError("prune_branch requires non-empty 'branch_id'")
            safe_branch = validate_branch_id(raw_branch_id.strip())
            rationale = str(params.get("rationale") or "").strip()
            if not rationale:
                raise PortfolioError("prune_branch requires a non-empty 'rationale'")

            branch = self.daemon.db.get_branch(safe_branch)
            if branch is None:
                raise PortfolioError(f"Unknown branch_id: {safe_branch!r}")

            current_round = max(1, int(self.daemon.db.max_round_id()))
            updated_branch = self.daemon.db.update_branch_state(
                safe_branch,
                BranchState.PRUNED,
                pruned_round=current_round,
                prune_rationale=rationale,
            )

            now = datetime.now(UTC)
            for alloc in self.daemon.db.list_round_allocations(branch_id=safe_branch):
                if alloc.round_id >= current_round and alloc.status in {"pending", "running"}:
                    self.daemon.db.upsert_round_allocation(
                        alloc.model_copy(update={"status": "pruned", "finished_at": now})
                    )

            self.daemon.request_branch_stop(safe_branch)
            cancel_jobs_fn = getattr(self.daemon, "cancel_branch_jobs", None)
            cancelled_jobs = int(cancel_jobs_fn(safe_branch)) if callable(cancel_jobs_fn) else 0
            released_leases = int(self.daemon.lease_manager.release_branch_leases(safe_branch))

            event_data: dict[str, Any] = {
                "branch_id": safe_branch,
                "round_id": current_round,
                "pruned_round": current_round,
                "rationale": rationale,
                "cancelled_jobs": cancelled_jobs,
                "released_leases": released_leases,
            }
            self.daemon.ledger.record_portfolio_event(
                "portfolio_branch_pruned",
                event_data,
                lab_id=self.daemon.policy.lab_id,
                isolation_tier=self.daemon._current_isolation_tier(),
            )
            self.daemon._publish_event(
                "portfolio_branch_pruned",
                message=f"Pruned branch {safe_branch} at round {current_round}: {rationale}",
                data=event_data,
                branch_id=safe_branch,
                round_id=current_round,
            )
            return {
                "ok": True,
                "branch": updated_branch.model_dump(mode="json"),
                "released_leases": released_leases,
            }

    def refresh_verified_evidence(self, *, round_id: int | None = None) -> Path:
        """Render and atomically write read-only Zone 1 `verified_evidence.md`."""
        with self._rpc_lock:
            policy = self.daemon.policy
            eff_round = (
                int(round_id) if round_id is not None else int(self.daemon.db.max_round_id())
            )
            branches = self.daemon.db.list_branches()
            sanitized_evals = self.daemon.db.list_sanitized_evals(phase="research")
            decisions = self.daemon.db.list_decisions()
            get_san_anchors = getattr(self.daemon.ledger, "get_sanitized_anchors", None)
            anchors = (
                get_san_anchors()
                if callable(get_san_anchors)
                else self.daemon.db.get_anchors()
            )
            pairs = self.daemon.db.list_eval_diversity_pairs(
                primary_metric=policy.primary_metric
            )
            has_redacted = any(ev.redacted for ev in sanitized_evals)
            diversity = build_portfolio_diversity(
                archive_dir=self.daemon.paths.archive_dir,
                branches=branches,
                eligible_evals=sanitized_evals,
                pairs=pairs,
                primary_metric=policy.primary_metric,
                higher_is_better=policy.higher_is_better,
                feedback_mode=policy.feedback_mode,
                has_redacted_evals=has_redacted,
                strict_web_redaction=False,
            )
            pareto = compute_pareto_frontier(
                sanitized_evals,
                primary_metric=policy.primary_metric,
                higher_is_better=policy.higher_is_better,
                feedback_mode=policy.feedback_mode,
                has_redacted_evals=has_redacted,
                strict_web_redaction=False,
            )
            md = render_verified_evidence_markdown(
                lab_id=policy.lab_id,
                policy=policy,
                current_round=eff_round,
                branches=branches,
                sanitized_evals=sanitized_evals,
                decisions=decisions,
                diversity=diversity,
                pareto=pareto,
                anchors=anchors,
            )
            path, _digest = write_verified_evidence(self.daemon.paths, md)
            return path

    def _handle_write_shared_findings(self, params: dict[str, Any]) -> dict[str, Any]:
        with self._rpc_lock:
            content = params.get("content")
            if not isinstance(content, str):
                raise PortfolioError("write_shared_findings requires string 'content'")
            encoded = content.encode("utf-8")
            if len(encoded) > MAX_SHARED_FINDINGS_BYTES:
                raise PortfolioError(
                    f"Shared findings exceed max size of {MAX_SHARED_FINDINGS_BYTES} bytes "
                    f"(got {len(encoded)} bytes)"
                )

            valid_eval_ids = {ev.eval_id for ev in self.daemon.db.list_evals()}
            try:
                cited_eval_ids = validate_findings_eval_citations(
                    content,
                    valid_eval_ids=valid_eval_ids,
                )
            except ValueError as exc:
                raise PortfolioError(str(exc)) from exc

            shared_dir = self.daemon.paths.shared_memory_dir
            if os.path.islink(shared_dir):
                raise SymlinkViolationError(
                    f"Symlink disallowed on shared_memory_dir: {shared_dir}"
                )
            shared_dir.mkdir(parents=True, exist_ok=True)
            os.chmod(shared_dir, 0o755)

            raw_findings = shared_dir / "findings.md"
            if os.path.islink(raw_findings):
                raise SymlinkViolationError(
                    f"Symlink disallowed on shared findings file: {raw_findings}"
                )
            findings_path = self.daemon.paths.shared_findings_path()
            if os.path.islink(findings_path):
                raise SymlinkViolationError(
                    f"Symlink disallowed on shared findings file: {findings_path}"
                )

            # Write read-only (0o444) atomically so both host checks and :ro mounts prevent tamper.
            atomic_write_text(findings_path, content, mode=0o444)
            verified_path = self.refresh_verified_evidence()

            current_round = int(self.daemon.db.max_round_id())
            sha256_hex = hashlib.sha256(encoded).hexdigest()
            event_data: dict[str, Any] = {
                "round_id": current_round,
                "path": str(findings_path),
                "verified_evidence_path": str(verified_path),
                "cited_eval_ids": cited_eval_ids,
                "bytes": len(encoded),
                "sha256": sha256_hex,
            }
            self.daemon.ledger.record_portfolio_event(
                "portfolio_shared_findings_updated",
                event_data,
                lab_id=self.daemon.policy.lab_id,
                isolation_tier=self.daemon._current_isolation_tier(),
            )
            self.daemon._publish_event(
                "portfolio_shared_findings_updated",
                message=f"Updated shared findings ({len(encoded)} bytes)",
                data=event_data,
                round_id=current_round,
            )
            return {
                "ok": True,
                "path": str(findings_path),
                "verified_evidence_path": str(verified_path),
                "cited_eval_ids": cited_eval_ids,
                "bytes": len(encoded),
                "sha256": sha256_hex,
            }

    def portfolio_status_payload(self) -> dict[str, Any]:
        """Return full sanitized portfolio status, branch receipts, and round allocations."""
        policy = self.daemon.policy
        current_round = int(self.daemon.db.max_round_id())
        remaining_budget, remaining_evals = self._remaining_global_budget_and_evals()
        branches = self.daemon.db.list_branches()
        allocations = self.daemon.db.list_round_allocations()
        sanitized_evals = self.daemon.db.list_sanitized_evals(phase="research")

        allocs_by_branch: dict[str, list[RoundAllocation]] = {}
        for alloc in allocations:
            allocs_by_branch.setdefault(alloc.branch_id, []).append(alloc)

        evals_by_branch: dict[str, list[EvalReceipt]] = {}
        for ev in sanitized_evals:
            if ev.branch_id is not None:
                evals_by_branch.setdefault(ev.branch_id, []).append(ev)

        has_redacted = any(ev.redacted for ev in sanitized_evals)
        pareto = compute_pareto_frontier(
            sanitized_evals,
            primary_metric=policy.primary_metric,
            higher_is_better=policy.higher_is_better,
            feedback_mode=policy.feedback_mode,
            has_redacted_evals=has_redacted,
            strict_web_redaction=False,
        )
        pareto_branch_set = set(pareto.get("pareto_branch_ids") or [])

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

            memory_dir = self.daemon.paths.branch_worktree_dir(branch.branch_id) / "memory"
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
                    "base_commit": branch.base_commit,
                    "head_commit": branch.head_commit,
                    "best_eval_id": best_eval_id,
                    "best_score": best_score,
                    "on_pareto_front": (
                        None if pareto["redacted"] else (branch.branch_id in pareto_branch_set)
                    ),
                    "evals_used": branch.evals_used,
                    "cumulative_cost": branch.cumulative_cost,
                    "round_budget_cap": branch.round_budget_cap,
                    "round_eval_cap": branch.round_eval_cap,
                    "created_round": branch.created_round,
                    "pruned_round": branch.pruned_round,
                    "prune_rationale": branch.prune_rationale,
                    "memory_dir": str(memory_dir),
                    "recent_receipts": [r.model_dump(mode="json") for r in b_evals[-5:]],
                    "latest_allocation": (
                        latest_alloc.model_dump(mode="json") if latest_alloc is not None else None
                    ),
                }
            )

        findings_path = self.daemon.paths.shared_findings_path()
        has_findings = not os.path.islink(findings_path) and findings_path.is_file()
        evidence_path = self.daemon.paths.shared_verified_evidence_path()
        has_evidence = not os.path.islink(evidence_path) and evidence_path.is_file()
        pairs = self.daemon.db.list_eval_diversity_pairs(primary_metric=policy.primary_metric)
        diversity = build_portfolio_diversity(
            archive_dir=self.daemon.paths.archive_dir,
            branches=branches,
            eligible_evals=sanitized_evals,
            pairs=pairs,
            primary_metric=policy.primary_metric,
            higher_is_better=policy.higher_is_better,
            feedback_mode=policy.feedback_mode,
            has_redacted_evals=has_redacted,
            strict_web_redaction=False,
        )
        return {
            "ok": True,
            "enabled": policy.exploration_mode == ExplorationMode.PORTFOLIO,
            "current_round": current_round,
            "target_branches": int(policy.portfolio_branches),
            "max_parallel_branches": int(self.daemon.effective_max_parallel_branches()),
            "remaining_budget": remaining_budget,
            "remaining_evals": remaining_evals,
            "budget_unit": policy.budget_unit,
            "shared_findings_path": str(findings_path) if has_findings else None,
            "verified_evidence_path": str(evidence_path) if has_evidence else None,
            "branches": branch_items,
            "diversity": diversity,
            "error_correlation_matrix": diversity["error_correlation_matrix"],
            "best_pair_blend_gain": diversity["best_pair_blend_gain"],
            "pareto_frontier": pareto,
        }

    # ------------------------------------------------------------------
    # Multi-Round Successive Halving Orchestration Loop
    # ------------------------------------------------------------------

    @contextlib.contextmanager
    def _scoped_broker_token(self, ctx: BrokerTokenContext) -> Iterator[str]:
        broker = self.daemon._broker_server
        if broker is None:
            raise PortfolioError("LabBrokerServer is not running")
        token = secrets.token_urlsafe(32)
        broker.register_token(token, ctx)
        try:
            yield token
        finally:
            broker.revoke_token(token)

    def _map_stop_reason(self) -> tuple[str, str | None]:
        raw_reason = self.daemon.stop_reason
        if raw_reason and "budget_tripped" in raw_reason:
            return "budget_tripped", raw_reason
        if raw_reason and raw_reason != "stop_requested":
            return "interrupted", raw_reason
        return "interrupted", None

    def _run_coordinator_pass(
        self,
        *,
        round_id: int,
        coord_adapter: AgentAdapter,
        session_mode: Literal["auto", "continuous", "episodic"],
        eff_parallel: int,
        episode_id: int,
        coordinator_model: str | None,
        context_overrides: Mapping[str, Any],
    ) -> SessionResult:
        policy = self.daemon.policy
        coord_mode: SessionMode = (
            coord_adapter.capabilities.default_session_mode
            if session_mode == "auto"
            else session_mode
        )
        coord_overrides = dict(context_overrides)
        if coordinator_model:
            coord_overrides["model"] = coordinator_model
        lab_env = dict(coord_overrides.get("lab_env") or {})
        lab_env["WEAVE_PORTFOLIO_ROLE"] = "coordinator"
        lab_env["WEAVE_ROUND_ID"] = str(round_id)
        coord_overrides["lab_env"] = lab_env

        self.engine._maybe_ensure_llm_relay(coord_adapter, coord_overrides)
        coord_state_dir = (
            self.daemon.paths.coordinator_state_dir / f"r{round_id:02d}_ep{episode_id:04d}"
        )

        prev_round_id = self.daemon._active_round_id
        self.daemon._active_round_id = round_id
        staged_mem_root: Path | None = None
        try:
            with self._scoped_broker_token(BrokerTokenContext(role="coordinator")) as coord_token:
                branches = self.daemon.db.list_branches()
                branch_memory_dirs = (
                    {
                        b.branch_id: self.daemon.paths.branch_worktree_dir(b.branch_id) / "memory"
                        for b in branches
                    }
                    if round_id > 0
                    else {}
                )
                ctx = self.engine._build_agent_context(
                    adapter=coord_adapter,
                    session_mode=coord_mode,
                    phase="research",
                    episode_id=episode_id,
                    host_state_dir=coord_state_dir,
                    context_overrides=coord_overrides,
                    worktree_dir=self.daemon.paths.worktree_dir,
                    broker_token=coord_token,
                    branch_id=None,
                    round_id=round_id,
                    shared_memory_dir=self.daemon.paths.shared_memory_dir,
                    branch_memory_dirs=branch_memory_dirs,
                )
                if ctx.branch_memory_dirs:
                    first_staged = next(iter(ctx.branch_memory_dirs.values()))
                    cand_root = first_staged.parent.parent
                    scratch_res = self.daemon.paths.scratch_dir.expanduser().resolve()
                    with contextlib.suppress(OSError, ValueError):
                        if cand_root.expanduser().resolve().is_relative_to(scratch_res):
                            staged_mem_root = cand_root
                if round_id >= 1 or self.daemon.db.count_evals() > 0:
                    self.refresh_verified_evidence(round_id=round_id)
                findings_path = self.daemon.paths.shared_findings_path()
                has_findings = not os.path.islink(findings_path) and findings_path.is_file()
                evidence_path = self.daemon.paths.shared_verified_evidence_path()
                has_evidence = not os.path.islink(evidence_path) and evidence_path.is_file()
                remaining_budget, remaining_evals = self._remaining_global_budget_and_evals()
                use_host_paths = (
                    coord_adapter.capabilities.isolation_tier
                    == IsolationTier.TIER_B_EXTERNAL_OAUTH
                )
                pending_notes = self.daemon.db.list_steering_notes(uninjected_only=True)
                coord_prompt = build_coordinator_prompt(
                    ctx,
                    round_id=round_id,
                    target_branches=int(policy.portfolio_branches),
                    max_parallel_branches=eff_parallel,
                    branches=branches,
                    branch_specs=policy.portfolio_branch_specs,
                    shared_findings_path=findings_path if has_findings else None,
                    verified_evidence_path=evidence_path if has_evidence else None,
                    branch_memory_dirs=ctx.branch_memory_dirs or None,
                    remaining_budget=remaining_budget,
                    remaining_evals=remaining_evals,
                    shared_eda_enabled=bool(policy.shared_eda_enabled),
                    steering_notes=pending_notes,
                    use_host_paths=use_host_paths,
                )
                ctx.system_prompt_override = coord_prompt
                res = self.engine._run_session_guarded(
                    coord_adapter,
                    ctx,
                    episode_id=episode_id,
                    session_mode=coord_mode,
                    adapter_key="coordinator",
                    round_id=round_id,
                )
                if (
                    pending_notes
                    and res.status not in {"error", "interrupted"}
                    and not self.daemon.stop_requested
                ):
                    note_ids = [n.note_id for n in pending_notes if n.note_id is not None]
                    if note_ids:
                        self.daemon.db.mark_steering_notes_injected(note_ids, round_id)
                        with contextlib.suppress(Exception):
                            self.daemon.ledger.refresh_ro_mirror()
                return res
        finally:
            if staged_mem_root is not None and not os.path.islink(staged_mem_root):
                shutil.rmtree(staged_mem_root, ignore_errors=True)
            self.daemon._active_round_id = prev_round_id

    def persist_round_cost_spent(self, branch_id: str, round_id: int) -> float:
        """Persist incremental round and branch compute spend to SQLite for crash-resume."""
        safe_branch = validate_branch_id(branch_id)
        lock_fn = getattr(self.daemon, "_branch_budget_lock_for", None)
        guard = lock_fn(safe_branch) if callable(lock_fn) else contextlib.nullcontext()
        with guard:
            alloc = self.daemon.db.get_round_allocation(round_id, safe_branch)
            live_round_cost = float(self.daemon._branch_round_live_cost(safe_branch, alloc))
            if alloc is not None and live_round_cost > float(alloc.cost_spent) + 1e-12:
                self.daemon.db.upsert_round_allocation(
                    alloc.model_copy(update={"cost_spent": live_round_cost})
                )
            branch = self.daemon.db.get_branch(safe_branch)
            if branch is not None:
                live_total = float(self.daemon._branch_total_cost(safe_branch))
                cum_delta = max(0.0, live_total - float(branch.cumulative_cost))
                if cum_delta > 1e-12:
                    self.daemon.db.increment_branch_usage(safe_branch, cost_delta=cum_delta)
            return live_round_cost

    def _run_branch_round(
        self,
        *,
        round_id: int,
        branch: BranchRecord,
        alloc: RoundAllocation,
        adapter_name: str,
        session_mode: Literal["auto", "continuous", "episodic"],
        adapter: AgentAdapter | None,
        branch_adapter_factory: Callable[[str], AgentAdapter] | None,
        alloc_episode_id: Callable[[], int | None],
        record_result: Callable[[SessionResult], None],
        context_overrides: Mapping[str, Any],
    ) -> None:
        branch_id = branch.branch_id
        if self.daemon.stop_requested:
            return

        latest_branch = self.daemon.db.get_branch(branch_id)
        latest_alloc = self.daemon.db.get_round_allocation(round_id, branch_id)
        if (
            latest_branch is None
            or latest_branch.state in _TERMINAL_BRANCH_STATES
            or latest_alloc is None
            or latest_alloc.status in _TERMINAL_ALLOC_STATUSES
        ):
            return

        branch_wt = self.daemon.paths.branch_worktree_dir(branch_id)
        branch_ws = self.daemon.workspace.for_branch(branch_id)
        start_branch_cost = float(self.daemon._branch_total_cost(branch_id))
        prior_round_spent = float(latest_alloc.cost_spent)

        self.daemon.clear_branch_stop(branch_id)
        self.daemon._set_branch_round_base_cost(branch_id, start_branch_cost - prior_round_spent)
        self.daemon.db.update_branch_state(
            branch_id,
            BranchState.ACTIVE,
            round_budget_cap=latest_alloc.budget_cap,
            round_eval_cap=latest_alloc.eval_cap,
        )
        running_alloc = latest_alloc.model_copy(
            update={
                "status": "running",
                "started_at": latest_alloc.started_at or datetime.now(UTC),
            }
        )
        self.daemon.db.upsert_round_allocation(running_alloc)

        if branch_adapter_factory is not None:
            branch_adapter = branch_adapter_factory(branch_id)
        elif adapter is not None:
            branch_adapter = adapter
        elif adapter_name in getattr(self.engine, "_adapters", {}):
            branch_adapter = self.engine._adapters[adapter_name]
        else:
            branch_adapter = get_agent(adapter_name)
        branch_mode: SessionMode = (
            branch_adapter.capabilities.default_session_mode
            if session_mode == "auto"
            else session_mode
        )
        use_host_paths = (
            branch_adapter.capabilities.isolation_tier == IsolationTier.TIER_B_EXTERNAL_OAUTH
        )

        interrupted = False
        unhandled_error = False

        try:
            with self._scoped_broker_token(
                BrokerTokenContext(role="branch", branch_id=branch_id)
            ) as branch_token:
                consecutive_noop_errors = 0
                consecutive_noops = 0
                while True:
                    if self.daemon.stop_requested or self.daemon.is_branch_stop_requested(
                        branch_id
                    ):
                        interrupted = self.daemon.stop_requested
                        break

                    cur_branch = self.daemon.db.get_branch(branch_id)
                    if cur_branch is None or cur_branch.state in _TERMINAL_BRANCH_STATES:
                        break

                    cur_alloc = self.daemon.db.get_round_allocation(round_id, branch_id)
                    if cur_alloc is None or cur_alloc.status in _TERMINAL_ALLOC_STATUSES:
                        break

                    _, blocked = self.engine._check_research_preflight()
                    if blocked is not None:
                        if blocked == "interrupted":
                            interrupted = True
                        break

                    ep_id = alloc_episode_id()
                    if ep_id is None:
                        interrupted = True
                        break
                    branch_state_dir = (
                        self.daemon.paths.branch_agent_state_dir(branch_id)
                        / f"r{round_id:02d}_ep{ep_id:04d}"
                    )
                    findings_path = self.daemon.paths.shared_findings_path()
                    has_findings = not os.path.islink(findings_path) and findings_path.is_file()
                    evidence_path = self.daemon.paths.shared_verified_evidence_path()
                    has_evidence = not os.path.islink(evidence_path) and evidence_path.is_file()

                    branch_overrides = dict(context_overrides)
                    lab_env = dict(branch_overrides.get("lab_env") or {})
                    lab_env["WEAVE_PORTFOLIO_ROLE"] = "branch"
                    lab_env["WEAVE_BRANCH_ID"] = branch_id
                    lab_env["WEAVE_ROUND_ID"] = str(round_id)
                    if has_findings:
                        lab_env["WEAVE_SHARED_FINDINGS_PATH"] = (
                            str(findings_path)
                            if use_host_paths
                            else "/lab/shared_memory/findings.md"
                        )
                    if has_evidence:
                        lab_env["WEAVE_VERIFIED_EVIDENCE_PATH"] = (
                            str(evidence_path)
                            if use_host_paths
                            else "/lab/shared_memory/verified_evidence.md"
                        )
                    branch_overrides["lab_env"] = lab_env

                    self.engine._maybe_ensure_llm_relay(branch_adapter, branch_overrides)
                    ctx = self.engine._build_agent_context(
                        adapter=branch_adapter,
                        session_mode=branch_mode,
                        phase="research",
                        episode_id=ep_id,
                        host_state_dir=branch_state_dir,
                        context_overrides=branch_overrides,
                        worktree_dir=branch_wt,
                        broker_token=branch_token,
                        branch_id=branch_id,
                        round_id=round_id,
                        shared_memory_dir=self.daemon.paths.shared_memory_dir,
                        branch_memory_dirs={},
                    )
                    ctx.system_prompt_override = build_branch_prompt(
                        ctx,
                        branch=cur_branch,
                        allocation=cur_alloc,
                        shared_findings_path=findings_path if has_findings else None,
                        verified_evidence_path=evidence_path if has_evidence else None,
                        use_host_paths=use_host_paths,
                    )

                    decisions_before = len(self.daemon.db.list_decisions(branch_id=branch_id))
                    evals_before = self.daemon.db.count_evals(
                        phases=("research",),
                        branch_id=branch_id,
                        round_id=round_id,
                    )
                    ws_before = self.engine._workspace_state_token(
                        worktree_dir=branch_wt,
                        workspace=branch_ws,
                    )

                    try:
                        res = self.engine._run_session_guarded(
                            branch_adapter,
                            ctx,
                            episode_id=ep_id,
                            session_mode=branch_mode,
                            adapter_key=f"branch:{branch_id}",
                            branch_id=branch_id,
                            round_id=round_id,
                        )
                    except (BranchBudgetExceededError, BranchEvalLimitExceededError):
                        break

                    record_result(res)

                    if self.daemon.stop_requested or res.status == "interrupted":
                        interrupted = True
                        break
                    if self.daemon.is_branch_stop_requested(branch_id):
                        break
                    if branch_mode == "continuous":
                        break

                    decisions_after = len(self.daemon.db.list_decisions(branch_id=branch_id))
                    evals_after = self.daemon.db.count_evals(
                        phases=("research",),
                        branch_id=branch_id,
                        round_id=round_id,
                    )
                    dirty_tracked = self.engine._has_uncommitted_tracked_changes(
                        worktree_dir=branch_wt
                    )

                    if decisions_after == decisions_before and dirty_tracked:
                        rollback_sha = branch_ws.rollback_dirty_exit()
                        crash_payload = {
                            "reason": "crash/no_decision",
                            "branch_id": branch_id,
                            "round_id": round_id,
                            "episode_id": ep_id,
                            "rollback_commit": rollback_sha,
                            "session_status": res.status,
                        }
                        self.daemon.ledger.append_event(
                            "crash",
                            self.daemon.policy.lab_id,
                            crash_payload,
                            isolation_tier=branch_adapter.capabilities.isolation_tier,
                        )
                        self.daemon._publish_event(
                            "decision",
                            message=(
                                f"Branch {branch_id} episode {ep_id} dirty exit rolled back "
                                "(crash/no_decision)"
                            ),
                            data=crash_payload,
                            isolation_tier=branch_adapter.capabilities.isolation_tier,
                            branch_id=branch_id,
                            round_id=round_id,
                        )
                        dirty_tracked = False

                    ws_after = self.engine._workspace_state_token(
                        worktree_dir=branch_wt,
                        workspace=branch_ws,
                    )
                    workspace_changed = dirty_tracked or (ws_after != ws_before)

                    evals_delta = evals_after - evals_before
                    decisions_delta = decisions_after - decisions_before

                    updated_alloc = self.daemon.db.get_round_allocation(round_id, branch_id)
                    if updated_alloc is not None and updated_alloc.evals_used >= (
                        updated_alloc.eval_cap
                    ):
                        break

                    if (
                        res.status == "error"
                        and evals_delta == 0
                        and decisions_delta == 0
                        and not workspace_changed
                    ):
                        consecutive_noop_errors += 1
                        if consecutive_noop_errors >= 2:
                            unhandled_error = True
                            break
                        continue
                    consecutive_noop_errors = 0

                    if evals_delta == 0 and decisions_delta == 0 and not workspace_changed:
                        consecutive_noops += 1
                        if consecutive_noops >= 3:
                            break
                    else:
                        consecutive_noops = 0
        except Exception:
            unhandled_error = True
            raise
        finally:
            self.daemon._clear_branch_round_base_cost(branch_id)
            cancel_jobs_fn = getattr(self.daemon, "cancel_branch_jobs", None)
            if callable(cancel_jobs_fn):
                with contextlib.suppress(Exception):
                    cancel_jobs_fn(branch_id)
            with contextlib.suppress(Exception):
                self.daemon.lease_manager.release_branch_leases(branch_id)

            final_branch_cost = float(self.daemon._branch_total_cost(branch_id))
            cost_delta_this_run = max(0.0, final_branch_cost - start_branch_cost)

            cur_branch = self.daemon.db.get_branch(branch_id)
            if cur_branch is not None:
                cum_delta = max(0.0, final_branch_cost - float(cur_branch.cumulative_cost))
                if cum_delta > 0.0:
                    self.daemon.db.increment_branch_usage(branch_id, cost_delta=cum_delta)

            head_sha: str | None = None
            if branch_ws.has_git_repo():
                with contextlib.suppress(Exception):
                    head_sha = branch_ws.head_commit()

            cur_branch = self.daemon.db.get_branch(branch_id)
            cur_alloc = self.daemon.db.get_round_allocation(round_id, branch_id)
            final_round_cost = max(
                prior_round_spent + cost_delta_this_run,
                float(cur_alloc.cost_spent) if cur_alloc is not None else 0.0,
                float(self.daemon._branch_round_live_cost(branch_id, cur_alloc)),
            )

            if cur_branch is not None and cur_branch.state != BranchState.PRUNED:
                if unhandled_error:
                    self.daemon.db.update_branch_state(
                        branch_id,
                        BranchState.FAILED,
                        head_commit=head_sha or cur_branch.head_commit,
                    )
                    if cur_alloc is not None:
                        self.daemon.db.upsert_round_allocation(
                            cur_alloc.model_copy(
                                update={
                                    "status": "failed",
                                    "cost_spent": final_round_cost,
                                    "finished_at": datetime.now(UTC),
                                }
                            )
                        )
                elif interrupted or self.daemon.stop_requested:
                    self.daemon.db.update_branch_state(
                        branch_id,
                        BranchState.PENDING,
                        head_commit=head_sha or cur_branch.head_commit,
                    )
                    if cur_alloc is not None and cur_alloc.status not in _TERMINAL_ALLOC_STATUSES:
                        self.daemon.db.upsert_round_allocation(
                            cur_alloc.model_copy(
                                update={
                                    "status": "running",
                                    "cost_spent": final_round_cost,
                                }
                            )
                        )
                else:
                    self.daemon.db.update_branch_state(
                        branch_id,
                        BranchState.ROUND_COMPLETE,
                        head_commit=head_sha or cur_branch.head_commit,
                    )
                    if cur_alloc is not None and cur_alloc.status not in _TERMINAL_ALLOC_STATUSES:
                        self.daemon.db.upsert_round_allocation(
                            cur_alloc.model_copy(
                                update={
                                    "status": "completed",
                                    "cost_spent": final_round_cost,
                                    "finished_at": datetime.now(UTC),
                                }
                            )
                        )

    def _finalize_portfolio_completion(
        self,
        *,
        policy: CampaignPolicy,
        stop_reason: str,
        isolation_tier: IsolationTier,
    ) -> None:
        """Mark surviving branches `COMPLETED` and emit `portfolio_campaign_completed`."""
        for br in self.daemon.db.list_branches():
            if br.state in {BranchState.ROUND_COMPLETE, BranchState.ACTIVE}:
                self.daemon.db.update_branch_state(br.branch_id, BranchState.COMPLETED)

        best_eval_id = self.daemon.db.get_best_eval_id()
        best_rec = self.daemon.db.get_eval(best_eval_id) if best_eval_id is not None else None
        if best_rec is None or best_rec.phase == "baseline":
            research_evals = self.daemon.db.list_evals(phase="research")
            best_rec = _select_best_receipt(
                research_evals,
                primary_metric=policy.primary_metric,
                higher_is_better=policy.higher_is_better,
            )
            best_eval_id = best_rec.eval_id if best_rec is not None else None

        winner_branch_id = best_rec.branch_id if best_rec is not None else None
        base_commit = (
            self.daemon.workspace.head_commit()
            if self.daemon.workspace.has_git_repo()
            else None
        )
        winner_branch = (
            self.daemon.db.get_branch(winner_branch_id) if winner_branch_id is not None else None
        )
        branch_decisions = (
            self.daemon.db.list_decisions(branch_id=winner_branch_id)
            if winner_branch_id is not None
            else ()
        )
        winner_commit = resolve_portfolio_winning_commit(
            best_rec,
            branches=(winner_branch,) if winner_branch is not None else (),
            decisions=branch_decisions,
            fallback_commit=base_commit,
        )

        complete_payload: dict[str, Any] = {
            "stop_reason": stop_reason,
            "best_eval_id": best_eval_id,
            "winner_branch_id": winner_branch_id,
            "winner_commit": winner_commit,
        }
        sanitized_complete_payload: dict[str, Any] | None = None
        if policy.feedback_mode != FeedbackMode.FULL:
            sanitized_complete_payload = {
                "stop_reason": stop_reason,
                "best_eval_id": None,
                "winner_branch_id": None,
                "winner_commit": None,
                "redacted": True,
                "feedback_mode": policy.feedback_mode.value,
            }
        self.daemon.ledger.record_portfolio_event(
            "portfolio_campaign_completed",
            complete_payload,
            lab_id=policy.lab_id,
            isolation_tier=isolation_tier,
            sanitized_payload=sanitized_complete_payload,
        )
        if winner_branch_id is not None and best_eval_id is not None:
            winner_summary = f"winner={winner_branch_id} eval=#{best_eval_id}"
        elif best_eval_id is not None:
            winner_summary = f"eval=#{best_eval_id}"
        else:
            winner_summary = "no winner"
        final_round = int(self.daemon.db.max_round_id())
        self.refresh_verified_evidence(round_id=final_round)
        self.daemon._publish_event(
            "portfolio_campaign_completed",
            message=f"Portfolio campaign completed ({stop_reason}; {winner_summary})",
            data=complete_payload,
            isolation_tier=isolation_tier,
            branch_id=winner_branch_id,
            round_id=final_round if final_round > 0 else None,
        )

    def run_portfolio_research(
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
        **context_overrides: Any,
    ) -> Any:
        """Execute Multi-Round Successive Halving portfolio campaign within policy ceilings."""
        if self.engine is None:
            raise PortfolioError("PortfolioOrchestrator requires CampaignEngine to run research")
        if session_mode not in {"auto", "continuous", "episodic"}:
            raise ValueError(
                f"session_mode must be 'auto', 'continuous', or 'episodic', got {session_mode!r}"
            )
        if max_episodes is not None and max_episodes < 1:
            raise ValueError(f"max_episodes must be >= 1 when specified, got {max_episodes}")
        if max_parallel_branches is not None and max_parallel_branches < 1:
            raise ValueError(
                f"max_parallel_branches must be >= 1 when specified, got {max_parallel_branches}"
            )

        t0 = time.monotonic()
        prev_par_override = self.daemon._max_parallel_branches_override
        if max_parallel_branches is not None:
            self.daemon._max_parallel_branches_override = int(max_parallel_branches)

        try:
            with self.engine._ensure_daemon_running():
                policy = self.daemon.verify_integrity()
                eff_parallel = int(self.daemon.effective_max_parallel_branches())

                if adapter is not None and branch_adapter_factory is None and eff_parallel > 1:
                    raise ValueError(
                        "Passing a shared adapter instance with max_parallel_branches > 1 "
                        "requires branch_adapter_factory"
                    )
                if (
                    adapter is None
                    and branch_adapter_factory is None
                    and eff_parallel > 1
                    and adapter_name in getattr(self.engine, "_adapters", {})
                ):
                    raise ValueError(
                        f"Pre-registered shared adapter {adapter_name!r} cannot be used with "
                        "max_parallel_branches > 1; pass branch_adapter_factory instead"
                    )

                prev_lease_conc = self.daemon.lease_manager.max_concurrent_leases
                prev_eval_headroom = self.daemon.lease_manager.ephemeral_eval_headroom
                self.daemon.lease_manager.max_concurrent_leases = eff_parallel
                self.daemon.lease_manager.ephemeral_eval_headroom = (
                    eff_parallel if policy.separate_eval_vm else 0
                )

                resolved_coord = (
                    coordinator_adapter
                    if coordinator_adapter is not None
                    else (
                        adapter
                        if adapter is not None
                        else self.engine._resolve_adapter(adapter_name, None)
                    )
                )
                resolved_mode: SessionMode = (
                    resolved_coord.capabilities.default_session_mode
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
                prev_portfolio = self.daemon._portfolio

                self.daemon._active_phase = "research"
                self.daemon._allowed_backends_override = None
                self.daemon._egress_profile_override = None
                self.daemon._agent_stop_requested = False
                self.daemon._portfolio = self
                self.daemon.reconfigure_egress(
                    policy.egress_profile,
                    extra_domains=policy.extra_egress_domains,
                )

                ep_lock = threading.Lock()
                next_ep_id = int(self.daemon.db.max_episode_id())
                episodes_started = 0
                max_episodes_hit = threading.Event()
                episode_results: list[SessionResult] = []
                stop_reason = "agent_completed"
                error_msg: str | None = None

                def _alloc_ep() -> int:
                    nonlocal next_ep_id, episodes_started
                    with ep_lock:
                        episodes_started += 1
                        next_ep_id += 1
                        return next_ep_id

                def _try_alloc_branch_ep() -> int | None:
                    nonlocal next_ep_id, episodes_started
                    with ep_lock:
                        if (
                            effective_max_episodes is not None
                            and episodes_started >= effective_max_episodes
                        ):
                            max_episodes_hit.set()
                            return None
                        episodes_started += 1
                        next_ep_id += 1
                        return next_ep_id

                def _record_result(res: SessionResult) -> None:
                    with ep_lock:
                        episode_results.append(res)

                try:
                    # Step A: Resume inspection & optional Round 0 Coordinator planning/EDA
                    policy, blocked = self.engine._check_research_preflight()
                    if blocked is not None:
                        stop_reason = blocked
                    else:
                        branches = self.daemon.db.list_branches()
                        current_round = int(self.daemon.db.max_round_id())

                        proceed_to_rounds = True
                        if len(branches) == 0:
                            r0_ep = _alloc_ep()
                            r0_res = self._run_coordinator_pass(
                                round_id=0,
                                coord_adapter=resolved_coord,
                                session_mode=session_mode,
                                eff_parallel=eff_parallel,
                                episode_id=r0_ep,
                                coordinator_model=coordinator_model,
                                context_overrides=context_overrides,
                            )
                            _record_result(r0_res)

                            if self.daemon.agent_stop_requested:
                                stop_reason = "agent_stop"
                                proceed_to_rounds = False
                            elif self.daemon.stop_requested or r0_res.status == "interrupted":
                                stop_reason, error_msg = self._map_stop_reason()
                                proceed_to_rounds = False
                            else:
                                branches = self.daemon.db.list_branches()
                                if len(branches) == 0:
                                    if r0_res.status == "error":
                                        stop_reason = "error"
                                        error_msg = r0_res.error
                                    else:
                                        stop_reason = "coordinator_no_branches"
                                    proceed_to_rounds = False
                                else:
                                    next_r = self._next_runnable_round(min_round=1)
                                    current_round = (
                                        next_r
                                        if next_r is not None
                                        else max(1, int(self.daemon.db.max_round_id()))
                                    )
                        else:
                            next_r = self._next_runnable_round(min_round=1)
                            current_round = (
                                next_r
                                if next_r is not None
                                else max(1, current_round)
                            )

                        # Step B & C: Main Multi-Round Successive Halving Loop
                        while proceed_to_rounds:
                            policy, blocked = self.engine._check_research_preflight()
                            if blocked is not None:
                                stop_reason = blocked
                                break
                            if (
                                effective_max_episodes is not None
                                and len(episode_results) >= effective_max_episodes
                            ):
                                stop_reason = "max_episodes"
                                break

                            allocs = self.daemon.db.list_round_allocations(round_id=current_round)
                            branch_map = {b.branch_id: b for b in self.daemon.db.list_branches()}
                            runnable: list[tuple[BranchRecord, RoundAllocation]] = []
                            for alloc in allocs:
                                br = branch_map.get(alloc.branch_id)
                                if br is None or br.state in _TERMINAL_BRANCH_STATES:
                                    continue
                                if alloc.status in _TERMINAL_ALLOC_STATUSES:
                                    continue
                                runnable.append((br, alloc))
                            runnable.sort(key=lambda item: (item[0].color_slot, item[0].branch_id))

                            if runnable:
                                self.daemon._active_round_id = current_round
                                if current_round > 1 or self.daemon.db.count_evals() > 0:
                                    self.refresh_verified_evidence(round_id=current_round)
                                start_payload: dict[str, Any] = {
                                    "round_id": current_round,
                                    "branches": [br.branch_id for br, _ in runnable],
                                    "max_parallel_branches": eff_parallel,
                                }
                                self.daemon.ledger.record_portfolio_event(
                                    "portfolio_round_started",
                                    start_payload,
                                    lab_id=policy.lab_id,
                                    isolation_tier=resolved_coord.capabilities.isolation_tier,
                                )
                                self.daemon._publish_event(
                                    "portfolio_round_started",
                                    message=f"Started portfolio round {current_round}",
                                    data=start_payload,
                                    round_id=current_round,
                                )

                                worker_errors: list[Exception] = []
                                with concurrent.futures.ThreadPoolExecutor(
                                    max_workers=eff_parallel,
                                    thread_name_prefix=f"weave-r{current_round}",
                                ) as pool:
                                    futures = [
                                        pool.submit(
                                            self._run_branch_round,
                                            round_id=current_round,
                                            branch=br,
                                            alloc=al,
                                            adapter_name=adapter_name,
                                            session_mode=session_mode,
                                            adapter=adapter,
                                            branch_adapter_factory=branch_adapter_factory,
                                            alloc_episode_id=_try_alloc_branch_ep,
                                            record_result=_record_result,
                                            context_overrides=context_overrides,
                                        )
                                        for br, al in runnable
                                    ]
                                    for fut in concurrent.futures.as_completed(futures):
                                        try:
                                            fut.result()
                                        except Exception as exc:
                                            worker_errors.append(exc)

                                integrity_err = self.daemon.pop_integrity_error()
                                if integrity_err is not None:
                                    raise integrity_err

                                if self.daemon.stop_requested:
                                    stop_reason, error_msg = self._map_stop_reason()
                                    break
                                if max_episodes_hit.is_set():
                                    stop_reason = "max_episodes"
                                    break

                                if worker_errors and not any(
                                    a.status == "completed"
                                    for a in self.daemon.db.list_round_allocations(
                                        round_id=current_round
                                    )
                                ):
                                    stop_reason = "error"
                                    error_msg = str(worker_errors[0])
                                    break

                                done_payload: dict[str, Any] = {
                                    "round_id": current_round,
                                    "branches": [br.branch_id for br, _ in runnable],
                                }
                                self.daemon.ledger.record_portfolio_event(
                                    "portfolio_round_completed",
                                    done_payload,
                                    lab_id=policy.lab_id,
                                    isolation_tier=resolved_coord.capabilities.isolation_tier,
                                )
                                self.daemon._publish_event(
                                    "portfolio_round_completed",
                                    message=f"Completed portfolio round {current_round}",
                                    data=done_payload,
                                    round_id=current_round,
                                )

                            # Step C: Round Barrier (Coordinator Review)
                            policy, blocked = self.engine._check_research_preflight()
                            if blocked is not None:
                                stop_reason = blocked
                                break
                            if (
                                effective_max_episodes is not None
                                and len(episode_results) >= effective_max_episodes
                            ):
                                stop_reason = "max_episodes"
                                break

                            barrier_ep = _alloc_ep()
                            barrier_res = self._run_coordinator_pass(
                                round_id=current_round,
                                coord_adapter=resolved_coord,
                                session_mode=session_mode,
                                eff_parallel=eff_parallel,
                                episode_id=barrier_ep,
                                coordinator_model=coordinator_model,
                                context_overrides=context_overrides,
                            )
                            _record_result(barrier_res)

                            if self.daemon.agent_stop_requested:
                                stop_reason = "agent_stop"
                                break
                            if self.daemon.stop_requested or barrier_res.status == "interrupted":
                                stop_reason, error_msg = self._map_stop_reason()
                                break
                            if barrier_res.status == "error":
                                stop_reason = "error"
                                error_msg = barrier_res.error
                                break

                            next_round = self._next_runnable_round(
                                min_round=current_round + 1
                            )
                            if next_round is not None:
                                current_round = next_round
                                continue

                            stop_reason = "agent_completed"
                            break

                    if stop_reason in _TERMINAL_COMPLETION_STOP_REASONS:
                        self._finalize_portfolio_completion(
                            policy=policy,
                            stop_reason=stop_reason,
                            isolation_tier=resolved_coord.capabilities.isolation_tier,
                        )
                finally:
                    self.daemon._active_round_id = None
                    self.daemon._active_phase = prev_phase
                    self.daemon._allowed_backends_override = prev_backends
                    self.daemon._egress_profile_override = prev_egress
                    self.daemon._agent_stop_requested = prev_agent_stop
                    self.daemon._portfolio = prev_portfolio
                    self.daemon.lease_manager.max_concurrent_leases = prev_lease_conc
                    self.daemon.lease_manager.ephemeral_eval_headroom = prev_eval_headroom

                return self.engine._build_campaign_summary(
                    policy=policy,
                    adapter_name=resolved_coord.name,
                    session_mode=resolved_mode,
                    stop_reason=stop_reason,
                    episode_results=episode_results,
                    elapsed_s=max(0.0, time.monotonic() - t0),
                    error_msg=error_msg,
                )
        finally:
            self.daemon._max_parallel_branches_override = prev_par_override


__all__ = [
    "MAX_SHARED_FINDINGS_BYTES",
    "PORTFOLIO_PALETTE",
    "BranchBudgetExceededError",
    "BranchEvalLimitExceededError",
    "PortfolioError",
    "PortfolioOrchestrator",
    "branch_color_hex",
    "build_portfolio_diversity",
    "resolve_portfolio_winning_commit",
]
