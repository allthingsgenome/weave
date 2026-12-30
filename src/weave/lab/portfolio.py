"""Zone 1 Multi-Branch Portfolio policy, Coordinator RPCs, and Successive Halving orchestrator."""

from __future__ import annotations

import concurrent.futures
import contextlib
import dataclasses
import errno
import hashlib
import inspect
import math
import os
import re
import secrets
import shutil
import stat
import threading
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from collections.abc import Set as AbstractSet
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from weave.agents.base import AgentAdapter, AgentContext, SessionMode, SessionResult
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
    PortfolioSchedule,
    RoundAllocation,
    branch_color_hex,
    has_limit_violation,
)

MAX_SHARED_FINDINGS_BYTES = 256 * 1024
MAX_SECONDARY_PARENTS = 4
_AGENT_CONTEXT_FIELDS: frozenset[str] = frozenset(
    f.name for f in dataclasses.fields(AgentContext)
)
_ROUND_LIMITS_META_KEY = "portfolio_round_limits"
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


def _validate_optional_max_turns(raw: Any) -> int | None:
    if raw is None:
        return None
    val = _validate_positive_int(raw, name="max_turns")
    if val > 500:
        raise PortfolioError(f"max_turns must be between 1 and 500, got {raw!r}")
    return val


def _validate_optional_time_limit_s(raw: Any) -> float | None:
    if raw is None:
        return None
    if isinstance(raw, bool):
        raise PortfolioError(f"time_limit_s must be a positive finite number, got {raw!r}")
    try:
        val = float(raw)
    except (TypeError, ValueError) as exc:
        raise PortfolioError(
            f"time_limit_s must be a positive finite number, got {raw!r}"
        ) from exc
    if not math.isfinite(val) or val <= 0.0:
        raise PortfolioError(f"time_limit_s must be a positive finite number, got {raw!r}")
    return val


_PORTFOLIO_MODEL_TIER_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,31}$")
_PORTFOLIO_MODEL_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/@-]{0,127}$")


def _validate_optional_model_str(raw: Any, *, name: str) -> str | None:
    if raw is None:
        return None
    if not isinstance(raw, str):
        raise PortfolioError(f"{name} must be a string, got {raw!r}")
    cleaned = raw.strip()
    if not cleaned:
        return None
    pattern = _PORTFOLIO_MODEL_TIER_RE if name == "model_tier" else _PORTFOLIO_MODEL_ID_RE
    if pattern.fullmatch(cleaned) is None:
        raise PortfolioError(
            f"Invalid {name} {raw!r}: must match {pattern.pattern}"
        )
    return cleaned


def _validate_git_ref(raw_ref: str, *, name: str) -> str:
    cleaned = raw_ref.strip()
    if (
        not cleaned
        or cleaned.startswith("-")
        or any(ch in cleaned for ch in ("\x00", "\n", "\r", " ", "\t"))
    ):
        raise PortfolioError(f"Invalid {name}: {raw_ref!r}")
    return cleaned


def _parse_portfolio_schedule(
    raw: PortfolioSchedule | str | None,
    *,
    default: PortfolioSchedule = PortfolioSchedule.SYNC,
) -> PortfolioSchedule:
    """Resolve an explicit or policy `PortfolioSchedule` (`sync` or `async`)."""
    if raw is None:
        return default
    if isinstance(raw, PortfolioSchedule):
        return raw
    if isinstance(raw, str):
        cleaned = raw.strip().lower()
        if not cleaned:
            return default
        try:
            return PortfolioSchedule(cleaned)
        except ValueError as exc:
            raise ValueError(
                f"portfolio_schedule must be 'sync' or 'async', got {raw!r}"
            ) from exc
    raise ValueError(f"portfolio_schedule must be 'sync' or 'async', got {raw!r}")


def _parse_coordinator_wake_every(raw: Any) -> int | None:
    """Validate optional positive integer `coordinator_wake_every` (>= 1)."""
    if raw is None:
        return None
    if isinstance(raw, bool) or not isinstance(raw, int) or raw < 1:
        raise ValueError(
            f"coordinator_wake_every must be a positive integer >= 1 when specified, got {raw!r}"
        )
    return int(raw)


def _parse_branch_id_list(raw: Any, *, name: str) -> list[str]:
    """Parse a sequence or comma-separated string of branch IDs, validating each entry."""
    if raw is None:
        return []
    if isinstance(raw, str):
        stripped = raw.strip()
        if not stripped:
            return []
        result: list[str] = []
        for segment in raw.split(","):
            cleaned = segment.strip()
            if not cleaned:
                raise PortfolioError(
                    f"Malformed {name} {raw!r}: empty entry in comma-separated list"
                )
            result.append(validate_branch_id(cleaned))
        return result
    if isinstance(raw, (bytes, bytearray)) or not isinstance(raw, Sequence):
        raise PortfolioError(
            f"{name} must be a list of branch IDs or comma-separated string, got {raw!r}"
        )
    result = []
    for item in raw:
        if not isinstance(item, str) or not item.strip():
            raise PortfolioError(f"{name} entries must be non-empty strings, got {item!r}")
        result.append(validate_branch_id(item.strip()))
    return result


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
    atomic_write_text(dst_eda, content, mode=0o644, anchor_root=branch_wt)


class PortfolioOrchestrator:
    """Zone 1 coordinator RPC handler and Multi-Round Successive Halving orchestrator."""

    def __init__(self, daemon: Any, engine: Any = None) -> None:
        self.daemon = daemon
        self.engine = engine
        self._rpc_lock = threading.RLock()
        self._active_schedule: PortfolioSchedule | None = None
        self._in_flight_branch_ids: set[str] = set()
        self._round_limits_cache: dict[tuple[int, str], tuple[int | None, float | None]] = {}

    def _persist_round_limits(
        self,
        round_id: int,
        branch_id: str,
        *,
        max_turns: int | None,
        time_limit_s: float | None,
    ) -> None:
        """Persist optional sprint round limits in SQLite `campaign_meta` and memory cache."""
        with self._rpc_lock:
            cache = getattr(self, "_round_limits_cache", None)
            if cache is None:
                cache = {}
                self._round_limits_cache = cache
            cache_key = (int(round_id), branch_id)
            if max_turns is None and time_limit_s is None:
                cache.pop(cache_key, None)
            else:
                cache[cache_key] = (max_turns, time_limit_s)

            db = getattr(self.daemon, "db", None)
            get_meta = getattr(db, "get_meta", None)
            set_meta = getattr(db, "set_meta", None)
            if callable(get_meta) and callable(set_meta):
                raw = get_meta(_ROUND_LIMITS_META_KEY)
                limits_map = dict(raw) if isinstance(raw, Mapping) else {}
                meta_key = f"{int(round_id)}:{branch_id}"
                if max_turns is None and time_limit_s is None:
                    if meta_key in limits_map:
                        limits_map.pop(meta_key, None)
                        set_meta(_ROUND_LIMITS_META_KEY, limits_map)
                else:
                    limits_map[meta_key] = {
                        "max_turns": max_turns,
                        "time_limit_s": time_limit_s,
                    }
                    set_meta(_ROUND_LIMITS_META_KEY, limits_map)

    def _hydrate_round_allocation(
        self,
        alloc: RoundAllocation | None,
        *,
        fallback_alloc: RoundAllocation | None = None,
    ) -> RoundAllocation | None:
        """Hydrate optional sprint limits (`max_turns`, `time_limit_s`) onto a `RoundAllocation`."""
        if alloc is None:
            return None
        eff_max_turns = alloc.max_turns
        eff_time_limit_s = alloc.time_limit_s

        if eff_max_turns is None or eff_time_limit_s is None:
            db = getattr(self.daemon, "db", None)
            get_meta = getattr(db, "get_meta", None)
            meta_entry: Mapping[str, Any] | None = None
            if callable(get_meta):
                raw = get_meta(_ROUND_LIMITS_META_KEY)
                if isinstance(raw, Mapping):
                    cand = raw.get(f"{alloc.round_id}:{alloc.branch_id}")
                    if isinstance(cand, Mapping):
                        meta_entry = cand
            if meta_entry is not None:
                if eff_max_turns is None and isinstance(meta_entry.get("max_turns"), int):
                    eff_max_turns = int(meta_entry["max_turns"])
                if eff_time_limit_s is None and isinstance(
                    meta_entry.get("time_limit_s"), (int, float)
                ):
                    eff_time_limit_s = float(meta_entry["time_limit_s"])
            else:
                cache = getattr(self, "_round_limits_cache", None)
                cached = cache.get((alloc.round_id, alloc.branch_id)) if cache is not None else None
                if cached is not None:
                    if eff_max_turns is None:
                        eff_max_turns = cached[0]
                    if eff_time_limit_s is None:
                        eff_time_limit_s = cached[1]

        if fallback_alloc is not None:
            if eff_max_turns is None:
                eff_max_turns = fallback_alloc.max_turns
            if eff_time_limit_s is None:
                eff_time_limit_s = fallback_alloc.time_limit_s

        if eff_max_turns != alloc.max_turns or eff_time_limit_s != alloc.time_limit_s:
            return alloc.model_copy(
                update={"max_turns": eff_max_turns, "time_limit_s": eff_time_limit_s}
            )
        return alloc

    def _effective_schedule(self) -> PortfolioSchedule:
        active = getattr(self, "_active_schedule", None)
        if active is not None:
            return active
        raw_policy_sched = getattr(self.daemon.policy, "portfolio_schedule", None)
        return _parse_portfolio_schedule(raw_policy_sched, default=PortfolioSchedule.SYNC)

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
        is_async = self._effective_schedule() == PortfolioSchedule.ASYNC

        committed_round_budget = 0.0
        committed_round_evals = 0
        if is_async:
            branch_map = {b.branch_id: b for b in self.daemon.db.list_branches()}
            live_cost_fn = getattr(self.daemon, "_branch_round_live_cost", None)
            for existing in self.daemon.db.list_round_allocations():
                if existing.status not in {"pending", "running"}:
                    continue
                br = branch_map.get(existing.branch_id)
                if br is not None and br.state in _TERMINAL_BRANCH_STATES:
                    continue
                if (
                    exclude_branch_id is not None
                    and existing.branch_id == exclude_branch_id
                    and (round_id is None or existing.round_id == round_id)
                ):
                    continue
                committed_round_evals += max(
                    0, int(existing.eval_cap) - int(existing.evals_used)
                )
                if existing.status == "running" and callable(live_cost_fn):
                    eff_spent = float(live_cost_fn(existing.branch_id, existing))
                else:
                    eff_spent = float(existing.cost_spent)
                committed_round_budget += max(0.0, float(existing.budget_cap) - eff_spent)
        elif round_id is not None:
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
            if committed_round_evals > 0 and (is_async or round_id is not None):
                scope_label = (
                    "active async allocations"
                    if is_async
                    else f"round {round_id}"
                )
                raise PortfolioError(
                    f"Cumulative {scope_label} eval_cap ({total_evals_needed} = "
                    f"{committed_round_evals} allocated + {eval_cap} requested) "
                    f"exceeds remaining global val evals ({remaining_evals})"
                )
            raise PortfolioError(
                f"eval_cap ({eval_cap}) exceeds remaining global val evals ({remaining_evals})"
            )

        if float(self.daemon.policy.max_compute_budget) > 0.0:
            total_budget_needed = committed_round_budget + budget_cap
            if total_budget_needed > remaining_budget + 1e-6:
                if committed_round_budget > 0.0 and (is_async or round_id is not None):
                    scope_label = (
                        "active async allocations"
                        if is_async
                        else f"round {round_id}"
                    )
                    raise PortfolioError(
                        f"Cumulative {scope_label} budget_cap ({total_budget_needed:.4f} = "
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

            model_tier = _validate_optional_model_str(
                params.get("model_tier"), name="model_tier"
            )
            raw_model = _validate_optional_model_str(params.get("model"), name="model")
            raw_model_override = _validate_optional_model_str(
                params.get("model_override"), name="model_override"
            )
            if (
                raw_model is not None
                and raw_model_override is not None
                and raw_model != raw_model_override
            ):
                raise PortfolioError(
                    "Specify either 'model' or 'model_override', not conflicting values"
                )
            model_override = raw_model if raw_model is not None else raw_model_override

            policy_tiers = dict(getattr(self.daemon.policy, "branch_model_tiers", {}) or {})
            if model_tier is not None:
                if model_tier not in policy_tiers:
                    if policy_tiers:
                        configured = ", ".join(sorted(policy_tiers.keys()))
                        raise PortfolioError(
                            f"Unknown model_tier {model_tier!r}; configured tiers: {configured}"
                        )
                    raise PortfolioError(
                        f"Unknown model_tier {model_tier!r}; "
                        "no branch_model_tiers are configured in policy"
                    )
                tier_model = policy_tiers[model_tier]
                if model_override is not None and model_override != tier_model:
                    raise PortfolioError(
                        f"Conflicting model_tier={model_tier!r} (maps to {tier_model!r}) and "
                        f"model={model_override!r}; omit model_tier to use an explicit model"
                    )
                model_override = tier_model

            max_turns = _validate_optional_max_turns(params.get("max_turns"))
            time_limit_s = _validate_optional_time_limit_s(params.get("time_limit_s"))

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
            raw_parents = params.get("parents")
            raw_secondary = params.get("secondary_parent_ids")
            raw_secondary_alias = params.get("secondary_parents")
            if raw_secondary is not None and raw_secondary_alias is not None:
                raise PortfolioError(
                    "Specify either 'secondary_parent_ids' or 'secondary_parents', not both"
                )
            effective_raw_secondary = (
                raw_secondary if raw_secondary is not None else raw_secondary_alias
            )

            has_explicit_parent = raw_parent_branch is not None and bool(
                str(raw_parent_branch).strip()
            )
            parsed_parents = _parse_branch_id_list(raw_parents, name="parents")
            if has_explicit_parent and parsed_parents:
                raise PortfolioError(
                    "Specify either 'parent_branch_id' or 'parents', not both"
                )
            parsed_secondary = _parse_branch_id_list(
                effective_raw_secondary,
                name="secondary_parent_ids",
            )

            parent_branch_id: str | None = None
            candidate_secondary: list[str] = []
            if has_explicit_parent:
                parent_branch_id = validate_branch_id(str(raw_parent_branch).strip())
                candidate_secondary = parsed_secondary
            elif parsed_parents:
                parent_branch_id = parsed_parents[0]
                candidate_secondary = [*parsed_parents[1:], *parsed_secondary]
            else:
                candidate_secondary = parsed_secondary

            if parent_branch_id == safe_branch:
                raise PortfolioError(
                    f"Branch {safe_branch!r} cannot reference itself as parent_branch_id"
                )

            secondary_parent_ids: list[str] = []
            seen_secondary: set[str] = set()
            for sid in candidate_secondary:
                if sid == safe_branch:
                    raise PortfolioError(
                        f"Branch {safe_branch!r} cannot reference itself in secondary_parent_ids"
                    )
                if parent_branch_id is not None and sid == parent_branch_id:
                    raise PortfolioError(
                        "secondary_parent_ids cannot duplicate primary "
                        f"parent_branch_id {parent_branch_id!r}"
                    )
                if sid not in seen_secondary:
                    seen_secondary.add(sid)
                    secondary_parent_ids.append(sid)

            if len(secondary_parent_ids) > MAX_SECONDARY_PARENTS:
                raise PortfolioError(
                    f"At most {MAX_SECONDARY_PARENTS} secondary parents are allowed, "
                    f"got {len(secondary_parent_ids)}"
                )

            secondary_parent_commits: dict[str, str] = {}
            for sid in secondary_parent_ids:
                sec_rec = self.daemon.db.get_branch(sid)
                if sec_rec is None:
                    raise PortfolioError(f"Unknown secondary_parent_id: {sid!r}")
                secondary_parent_commits[sid] = (
                    sec_rec.head_commit or sec_rec.base_commit or "HEAD"
                )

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
                secondary_parent_ids=secondary_parent_ids,
                secondary_parent_commits=secondary_parent_commits,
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
                model_override=model_override,
                model_tier=model_tier,
                created_at=now,
                updated_at=now,
            )
            alloc = RoundAllocation(
                round_id=target_round,
                branch_id=safe_branch,
                budget_cap=budget_cap,
                eval_cap=eval_cap,
                max_turns=max_turns,
                time_limit_s=time_limit_s,
                directives=directives,
                status="pending",
            )
            self.daemon.db.upsert_branch(branch_rec)
            self.daemon.db.upsert_round_allocation(alloc)
            self._persist_round_limits(
                target_round,
                safe_branch,
                max_turns=max_turns,
                time_limit_s=time_limit_s,
            )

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
                "secondary_parent_ids": secondary_parent_ids,
                "secondary_parent_commits": secondary_parent_commits,
                "base_commit": base_commit_sha,
                "budget_cap": budget_cap,
                "eval_cap": eval_cap,
            }
            if model_override is not None:
                event_data["model_override"] = model_override
            if model_tier is not None:
                event_data["model_tier"] = model_tier
            if max_turns is not None:
                event_data["max_turns"] = max_turns
            if time_limit_s is not None:
                event_data["time_limit_s"] = time_limit_s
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

            is_async = self._effective_schedule() == PortfolioSchedule.ASYNC
            existing_alloc = self.daemon.db.get_round_allocation(round_id, safe_branch)
            if existing_alloc is not None and existing_alloc.status in _TERMINAL_ALLOC_STATUSES:
                raise PortfolioError(
                    f"Cannot re-allocate completed/terminal round {round_id} for branch "
                    f"{safe_branch!r} (status={existing_alloc.status!r})"
                )

            if is_async:
                branch_allocs = self.daemon.db.list_round_allocations(branch_id=safe_branch)
                running_for_branch = [a for a in branch_allocs if a.status == "running"]
                in_flight_ids: AbstractSet[str] = getattr(
                    self, "_in_flight_branch_ids", frozenset()
                )
                if safe_branch in in_flight_ids or running_for_branch:
                    running_rid = (
                        running_for_branch[-1].round_id if running_for_branch else "current"
                    )
                    raise PortfolioError(
                        f"Branch {safe_branch!r} is currently in-flight on round {running_rid}; "
                        "wait for it to finish before allocating a new round"
                    )
                max_done_round = max(
                    (
                        a.round_id
                        for a in branch_allocs
                        if a.status in _TERMINAL_ALLOC_STATUSES
                    ),
                    default=0,
                )
                if round_id <= max_done_round:
                    raise PortfolioError(
                        f"Cannot allocate_round for branch {safe_branch!r} at round {round_id}: "
                        f"branch already completed/terminated up to round {max_done_round}; "
                        f"allocate a round > {max_done_round}"
                    )
            else:
                active_round = getattr(self.daemon, "_active_round_id", None)
                if active_round is not None and active_round > 0 and round_id <= active_round:
                    raise PortfolioError(
                        f"Cannot allocate_round for past/current round {round_id} "
                        f"(active round is {active_round}); allocate a future round "
                        f"(> {active_round})"
                    )

                round_allocs = self.daemon.db.list_round_allocations(round_id=round_id)
                if round_allocs and all(
                    a.status in _TERMINAL_ALLOC_STATUSES for a in round_allocs
                ):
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
            max_turns = _validate_optional_max_turns(params.get("max_turns"))
            time_limit_s = _validate_optional_time_limit_s(params.get("time_limit_s"))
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
                max_turns=max_turns,
                time_limit_s=time_limit_s,
                evals_used=existing_alloc.evals_used if existing_alloc is not None else 0,
                cost_spent=existing_alloc.cost_spent if existing_alloc is not None else 0.0,
                directives=directives,
                status="pending",
                started_at=existing_alloc.started_at if existing_alloc is not None else None,
            )
            self.daemon.db.upsert_round_allocation(alloc)
            self._persist_round_limits(
                round_id,
                safe_branch,
                max_turns=max_turns,
                time_limit_s=time_limit_s,
            )

            event_data: dict[str, Any] = {
                "round_id": round_id,
                "branch_id": safe_branch,
                "budget_cap": budget_cap,
                "eval_cap": eval_cap,
                "directives": directives,
            }
            if max_turns is not None:
                event_data["max_turns"] = max_turns
            if time_limit_s is not None:
                event_data["time_limit_s"] = time_limit_s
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

            min_evals = int(getattr(self.daemon.policy, "min_evals_before_prune", 0) or 0)
            if (
                min_evals > 0
                and branch.evals_used < min_evals
                and branch.state not in {BranchState.FAILED, BranchState.PRUNED}
            ):
                raise PortfolioError(
                    f"Cannot prune branch {safe_branch!r}: protected trial window requires "
                    f"at least {min_evals} eval(s) before pruning "
                    f"(completed: {branch.evals_used})"
                )

            current_round = max(1, int(self.daemon.db.max_round_id()))
            updated_branch = self.daemon.db.update_branch_state(
                safe_branch,
                BranchState.PRUNED,
                pruned_round=current_round,
                prune_rationale=rationale,
            )

            now = datetime.now(UTC)
            for alloc in self.daemon.db.list_round_allocations(branch_id=safe_branch):
                if alloc.status in {"pending", "running"}:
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
            latest_alloc = self._hydrate_round_allocation(b_allocs[-1]) if b_allocs else None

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
                    "secondary_parent_ids": list(branch.secondary_parent_ids),
                    "secondary_parent_commits": dict(branch.secondary_parent_commits),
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
                    "model_override": branch.model_override,
                    "model_tier": branch.model_tier,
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
            "portfolio_schedule": self._effective_schedule().value,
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
        portfolio_schedule: PortfolioSchedule | str = PortfolioSchedule.SYNC,
        in_flight_branches: Sequence[str] = (),
    ) -> SessionResult:
        policy = self.daemon.policy
        schedule_enum = _parse_portfolio_schedule(
            portfolio_schedule, default=PortfolioSchedule.SYNC
        )
        schedule_str = schedule_enum.value
        in_flight_tuple = tuple(in_flight_branches)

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
        lab_env["WEAVE_PORTFOLIO_SCHEDULE"] = schedule_str
        if in_flight_tuple:
            lab_env["WEAVE_IN_FLIGHT_BRANCHES"] = ",".join(in_flight_tuple)
        coord_overrides["lab_env"] = lab_env

        self.engine._maybe_ensure_llm_relay(coord_adapter, coord_overrides)
        coord_state_dir = (
            self.daemon.paths.coordinator_state_dir / f"r{round_id:02d}_ep{episode_id:04d}"
        )

        # In async mode after Round 0, siblings may concurrently run different rounds,
        # so leave `_active_round_id` unset to avoid overriding `_resolve_branch_allocation`.
        prev_round_id = self.daemon._active_round_id
        keep_active_round_unset = (
            schedule_enum == PortfolioSchedule.ASYNC and round_id > 0
        )
        if not keep_active_round_unset:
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
                prompt_params = inspect.signature(build_coordinator_prompt).parameters
                extra_prompt_kwargs: dict[str, Any] = {}
                if "portfolio_schedule" in prompt_params:
                    extra_prompt_kwargs["portfolio_schedule"] = schedule_str
                if "in_flight_branches" in prompt_params:
                    extra_prompt_kwargs["in_flight_branches"] = in_flight_tuple
                if "branch_model_tiers" in prompt_params:
                    extra_prompt_kwargs["branch_model_tiers"] = (
                        getattr(policy, "branch_model_tiers", None) or None
                    )
                if "min_evals_before_prune" in prompt_params:
                    extra_prompt_kwargs["min_evals_before_prune"] = int(
                        getattr(policy, "min_evals_before_prune", 0) or 0
                    )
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
                    **extra_prompt_kwargs,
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
            if not keep_active_round_unset:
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

    def _stage_parent_code_dirs(
        self,
        branch: BranchRecord,
    ) -> tuple[dict[str, Path], Path | None]:
        """Stage read-only secondary crossover parent code snapshots when daemon supports it."""
        if not branch.secondary_parent_ids:
            return {}, None
        snap_fn = getattr(self.daemon, "_snapshot_parent_code_dirs", None)
        if not callable(snap_fn):
            return {}, None

        commits: dict[str, str] = {}
        for sid in branch.secondary_parent_ids:
            commit = branch.secondary_parent_commits.get(sid)
            if not commit:
                sec_rec = self.daemon.db.get_branch(sid)
                commit = (
                    (sec_rec.head_commit or sec_rec.base_commit or "HEAD")
                    if sec_rec is not None
                    else "HEAD"
                )
            commits[sid] = commit

        sig = inspect.signature(snap_fn)
        params = list(sig.parameters.values())
        pos_params = [
            p
            for p in params
            if p.kind
            in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        kw_names = {
            p.name
            for p in params
            if p.kind
            in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
        }
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params)

        raw_res: Any
        if pos_params and pos_params[0].name in {"branch", "branch_record"}:
            raw_res = snap_fn(branch)
        elif pos_params and "commit" in pos_params[0].name:
            raw_res = snap_fn(commits)
        elif pos_params and len(pos_params) >= 2 and "commit" in pos_params[1].name:
            raw_res = snap_fn(list(branch.secondary_parent_ids), commits)
        elif "parent_commits" in kw_names:
            raw_res = (
                snap_fn(list(branch.secondary_parent_ids), parent_commits=commits)
                if pos_params
                else snap_fn(parent_commits=commits)
            )
        elif "secondary_parent_commits" in kw_names:
            raw_res = (
                snap_fn(list(branch.secondary_parent_ids), secondary_parent_commits=commits)
                if pos_params
                else snap_fn(secondary_parent_commits=commits)
            )
        elif "commits" in kw_names:
            raw_res = (
                snap_fn(list(branch.secondary_parent_ids), commits=commits)
                if pos_params
                else snap_fn(commits=commits)
            )
        elif pos_params:
            raw_res = snap_fn(list(branch.secondary_parent_ids))
        elif has_var_kw:
            raw_res = snap_fn(
                secondary_parent_ids=list(branch.secondary_parent_ids),
                secondary_parent_commits=commits,
            )
        else:
            raw_res = snap_fn()

        if isinstance(raw_res, tuple) and len(raw_res) == 2:
            dirs_part, root_part = raw_res
            staged_dirs = (
                {str(k): Path(v) for k, v in dirs_part.items()}
                if isinstance(dirs_part, Mapping)
                else {}
            )
            staging_root = Path(root_part) if root_part is not None else None
            return staged_dirs, staging_root
        if isinstance(raw_res, Mapping):
            return {str(k): Path(v) for k, v in raw_res.items()}, None
        return {}, None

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
            with self._rpc_lock:
                self._in_flight_branch_ids.discard(branch_id)
            return

        with self._rpc_lock:
            latest_branch = self.daemon.db.get_branch(branch_id)
            raw_latest_alloc = self.daemon.db.get_round_allocation(round_id, branch_id)
            if (
                latest_branch is None
                or latest_branch.state in _TERMINAL_BRANCH_STATES
                or raw_latest_alloc is None
                or raw_latest_alloc.status in _TERMINAL_ALLOC_STATUSES
            ):
                self._in_flight_branch_ids.discard(branch_id)
                return

            latest_alloc = self._hydrate_round_allocation(
                raw_latest_alloc, fallback_alloc=alloc
            )
            assert latest_alloc is not None

            branch_wt = self.daemon.paths.branch_worktree_dir(branch_id)
            branch_ws = self.daemon.workspace.for_branch(branch_id)
            start_branch_cost = float(self.daemon._branch_total_cost(branch_id))
            prior_round_spent = float(latest_alloc.cost_spent)

            self.daemon.clear_branch_stop(branch_id)
            self.daemon._set_branch_round_base_cost(
                branch_id, start_branch_cost - prior_round_spent
            )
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
        staged_parent_code_dirs: dict[str, Path] = {}
        staged_parent_root: Path | None = None
        round_timer: threading.Timer | None = None
        round_time_limit_hit = threading.Event()
        round_time_limit_s: float | None = latest_alloc.time_limit_s
        round_started_at = time.monotonic()
        round_turns_used = 0

        def _interrupt_branch() -> None:
            round_time_limit_hit.set()
            with contextlib.suppress(Exception):
                self.daemon.request_branch_stop(branch_id)
            with contextlib.suppress(Exception):
                branch_adapter.interrupt()

        try:
            if round_time_limit_s is not None:
                round_timer = threading.Timer(float(round_time_limit_s), _interrupt_branch)
                round_timer.daemon = True
                round_timer.start()

            if latest_branch.secondary_parent_ids:
                staged_parent_code_dirs, staged_parent_root = self._stage_parent_code_dirs(
                    latest_branch
                )
            with self._scoped_broker_token(
                BrokerTokenContext(role="branch", branch_id=branch_id)
            ) as branch_token:
                consecutive_noop_errors = 0
                consecutive_noops = 0
                while True:
                    if round_time_limit_hit.is_set():
                        break
                    if self.daemon.stop_requested or self.daemon.is_branch_stop_requested(
                        branch_id
                    ):
                        interrupted = self.daemon.stop_requested
                        break

                    cur_branch = self.daemon.db.get_branch(branch_id)
                    if cur_branch is None or cur_branch.state in _TERMINAL_BRANCH_STATES:
                        break

                    raw_cur_alloc = self.daemon.db.get_round_allocation(round_id, branch_id)
                    if raw_cur_alloc is None or raw_cur_alloc.status in _TERMINAL_ALLOC_STATUSES:
                        break
                    cur_alloc = self._hydrate_round_allocation(
                        raw_cur_alloc, fallback_alloc=latest_alloc
                    )
                    assert cur_alloc is not None

                    if cur_alloc.time_limit_s is not None and round_timer is None:
                        round_time_limit_s = float(cur_alloc.time_limit_s)
                        round_timer = threading.Timer(round_time_limit_s, _interrupt_branch)
                        round_timer.daemon = True
                        round_timer.start()

                    if cur_alloc.max_turns is not None and round_turns_used >= int(
                        cur_alloc.max_turns
                    ):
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
                    eff_model_override = (
                        cur_branch.model_override or latest_branch.model_override
                    )
                    if eff_model_override:
                        branch_overrides["model"] = eff_model_override
                    if cur_alloc.max_turns is not None:
                        remaining_turns = max(1, int(cur_alloc.max_turns) - round_turns_used)
                        existing_max_turns = branch_overrides.get("max_turns")
                        if (
                            isinstance(existing_max_turns, int)
                            and not isinstance(existing_max_turns, bool)
                            and existing_max_turns >= 1
                        ):
                            branch_overrides["max_turns"] = min(
                                existing_max_turns, remaining_turns
                            )
                        else:
                            branch_overrides["max_turns"] = remaining_turns
                    if (
                        cur_alloc.time_limit_s is not None
                        and "time_limit_s" in _AGENT_CONTEXT_FIELDS
                    ):
                        elapsed_round_s = max(0.0, time.monotonic() - round_started_at)
                        branch_overrides["time_limit_s"] = max(
                            0.001, float(cur_alloc.time_limit_s) - elapsed_round_s
                        )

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
                    if staged_parent_code_dirs:
                        branch_overrides["parent_code_dirs"] = dict(staged_parent_code_dirs)

                    self.engine._maybe_ensure_llm_relay(branch_adapter, branch_overrides)
                    build_ctx_kwargs: dict[str, Any] = {}
                    if staged_parent_code_dirs:
                        build_ctx_params = inspect.signature(
                            self.engine._build_agent_context
                        ).parameters
                        if "parent_code_dirs" in build_ctx_params:
                            build_ctx_kwargs["parent_code_dirs"] = dict(staged_parent_code_dirs)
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
                        **build_ctx_kwargs,
                    )
                    ctx.system_prompt_override = build_branch_prompt(
                        ctx,
                        branch=cur_branch,
                        allocation=cur_alloc,
                        shared_findings_path=findings_path if has_findings else None,
                        verified_evidence_path=evidence_path if has_evidence else None,
                        use_host_paths=use_host_paths,
                    )

                    if round_time_limit_hit.is_set() or self.daemon.is_branch_stop_requested(
                        branch_id
                    ):
                        break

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
                    round_turns_used += max(0, int(res.turns))

                    if self.daemon.stop_requested:
                        interrupted = True
                        break
                    if round_time_limit_hit.is_set() or self.daemon.is_branch_stop_requested(
                        branch_id
                    ):
                        decisions_on_limit = len(self.daemon.db.list_decisions(branch_id=branch_id))
                        if decisions_on_limit == decisions_before and (
                            self.engine._has_uncommitted_tracked_changes(worktree_dir=branch_wt)
                        ):
                            rollback_sha = branch_ws.rollback_dirty_exit()
                            limit_reason = (
                                "round_time_limit/dirty_exit"
                                if round_time_limit_hit.is_set()
                                else "branch_stop/dirty_exit"
                            )
                            limit_payload = {
                                "reason": limit_reason,
                                "branch_id": branch_id,
                                "round_id": round_id,
                                "episode_id": ep_id,
                                "rollback_commit": rollback_sha,
                                "session_status": res.status,
                            }
                            self.daemon.ledger.append_event(
                                "crash",
                                self.daemon.policy.lab_id,
                                limit_payload,
                                isolation_tier=branch_adapter.capabilities.isolation_tier,
                            )
                            self.daemon._publish_event(
                                "decision",
                                message=(
                                    f"Branch {branch_id} episode {ep_id} dirty exit rolled back "
                                    f"({limit_reason})"
                                ),
                                data=limit_payload,
                                isolation_tier=branch_adapter.capabilities.isolation_tier,
                                branch_id=branch_id,
                                round_id=round_id,
                            )
                        break
                    if res.status == "interrupted":
                        interrupted = True
                        break
                    if cur_alloc.max_turns is not None and (
                        res.status == "max_turns"
                        or round_turns_used >= int(cur_alloc.max_turns)
                    ):
                        decisions_on_max_turns = len(
                            self.daemon.db.list_decisions(branch_id=branch_id)
                        )
                        if decisions_on_max_turns == decisions_before and (
                            self.engine._has_uncommitted_tracked_changes(worktree_dir=branch_wt)
                        ):
                            rollback_sha = branch_ws.rollback_dirty_exit()
                            max_turns_payload = {
                                "reason": "max_turns/dirty_exit",
                                "branch_id": branch_id,
                                "round_id": round_id,
                                "episode_id": ep_id,
                                "rollback_commit": rollback_sha,
                                "session_status": res.status,
                            }
                            self.daemon.ledger.append_event(
                                "crash",
                                self.daemon.policy.lab_id,
                                max_turns_payload,
                                isolation_tier=branch_adapter.capabilities.isolation_tier,
                            )
                            self.daemon._publish_event(
                                "decision",
                                message=(
                                    f"Branch {branch_id} episode {ep_id} dirty exit rolled back "
                                    "(max_turns/dirty_exit)"
                                ),
                                data=max_turns_payload,
                                isolation_tier=branch_adapter.capabilities.isolation_tier,
                                branch_id=branch_id,
                                round_id=round_id,
                            )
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
            if round_timer is not None:
                round_timer.cancel()
            if round_time_limit_hit.is_set() and round_time_limit_s is not None:
                with contextlib.suppress(Exception):
                    self.daemon._publish_event(
                        "portfolio_branch_time_limit",
                        message=(
                            f"Branch {branch_id} round {round_id} reached "
                            f"time_limit_s={round_time_limit_s:g}s"
                        ),
                        data={
                            "branch_id": branch_id,
                            "round_id": round_id,
                            "time_limit_s": round_time_limit_s,
                        },
                        branch_id=branch_id,
                        round_id=round_id,
                    )
            if staged_parent_root is not None and not os.path.islink(staged_parent_root):
                shutil.rmtree(staged_parent_root, ignore_errors=True)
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

            with self._rpc_lock:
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
                        if (
                            cur_alloc is not None
                            and cur_alloc.status not in _TERMINAL_ALLOC_STATUSES
                        ):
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
                        if (
                            cur_alloc is not None
                            and cur_alloc.status not in _TERMINAL_ALLOC_STATUSES
                        ):
                            self.daemon.db.upsert_round_allocation(
                                cur_alloc.model_copy(
                                    update={
                                        "status": "completed",
                                        "cost_spent": final_round_cost,
                                        "finished_at": datetime.now(UTC),
                                    }
                                )
                            )
                self._in_flight_branch_ids.discard(branch_id)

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

    def _collect_runnable_allocations(
        self,
        *,
        in_flight_branches: AbstractSet[str] = frozenset(),
    ) -> list[tuple[BranchRecord, RoundAllocation]]:
        """Collect pending/resumable non-terminal allocations across all non-in-flight branches.

        Ordered deterministically by `(round_id, color_slot, branch_id)`, yielding at most one
        (lowest `round_id`) allocation per branch so no branch executes concurrently with itself.
        """
        branch_map = {b.branch_id: b for b in self.daemon.db.list_branches()}
        candidates: list[tuple[BranchRecord, RoundAllocation]] = []
        for alloc in self.daemon.db.list_round_allocations():
            if alloc.status in _TERMINAL_ALLOC_STATUSES:
                continue
            if alloc.branch_id in in_flight_branches:
                continue
            br = branch_map.get(alloc.branch_id)
            if br is None or br.state in _TERMINAL_BRANCH_STATES:
                continue
            candidates.append((br, alloc))
        candidates.sort(
            key=lambda item: (item[1].round_id, item[0].color_slot, item[0].branch_id)
        )
        selected: list[tuple[BranchRecord, RoundAllocation]] = []
        seen_branches: set[str] = set()
        for br, alloc in candidates:
            if br.branch_id in seen_branches:
                continue
            seen_branches.add(br.branch_id)
            selected.append((br, alloc))
        return selected

    def _run_async_portfolio_loop(
        self,
        *,
        policy: CampaignPolicy,
        adapter_name: str,
        session_mode: Literal["auto", "continuous", "episodic"],
        eff_parallel: int,
        adapter: AgentAdapter | None,
        resolved_coord: AgentAdapter,
        branch_adapter_factory: Callable[[str], AgentAdapter] | None,
        coordinator_model: str | None,
        effective_max_episodes: int | None,
        alloc_ep: Callable[[], int],
        try_alloc_branch_ep: Callable[[], int | None],
        has_episode_budget: Callable[[], bool],
        max_episodes_hit: threading.Event,
        record_result: Callable[[SessionResult], None],
        context_overrides: Mapping[str, Any],
        coordinator_wake_every: int | None = None,
    ) -> tuple[str, str | None]:
        """Execute asynchronous continuous slot-filling portfolio orchestration."""
        effective_wake_every = (
            _parse_coordinator_wake_every(coordinator_wake_every)
            if coordinator_wake_every is not None
            else _parse_coordinator_wake_every(getattr(policy, "coordinator_wake_every", None))
        )

        policy, blocked = self.engine._check_research_preflight()
        if blocked is not None:
            return blocked, None

        branches = self.daemon.db.list_branches()
        if len(branches) == 0:
            r0_ep = alloc_ep()
            r0_res = self._run_coordinator_pass(
                round_id=0,
                coord_adapter=resolved_coord,
                session_mode=session_mode,
                eff_parallel=eff_parallel,
                episode_id=r0_ep,
                coordinator_model=coordinator_model,
                context_overrides=context_overrides,
                portfolio_schedule=PortfolioSchedule.ASYNC,
                in_flight_branches=(),
            )
            record_result(r0_res)

            if self.daemon.agent_stop_requested:
                return "agent_stop", None
            if self.daemon.stop_requested or r0_res.status == "interrupted":
                return self._map_stop_reason()

            branches = self.daemon.db.list_branches()
            if len(branches) == 0:
                if r0_res.status == "error":
                    return "error", r0_res.error
                return "coordinator_no_branches", None

        # Keep `_active_round_id` unset in async mode so each running branch resolves its own
        # latest `RoundAllocation` even while siblings execute in different rounds.
        self.daemon._active_round_id = None

        in_flight: dict[concurrent.futures.Future[None], tuple[str, int]] = {}
        coord_future: concurrent.futures.Future[SessionResult] | None = None
        completed_since_coord = 0
        branch_finished_during_coord = False
        worker_errors: list[tuple[str, int, Exception]] = []
        any_completed = False
        draining = False
        agent_stop_seen = False
        pending_stop_reason: str | None = None
        error_msg: str | None = None

        def _request_stop_in_flight() -> None:
            for bid, _ in list(in_flight.values()):
                with contextlib.suppress(Exception):
                    self.daemon.request_branch_stop(bid)

        def _request_stop_coordinator() -> None:
            if coord_future is not None and not coord_future.done():
                with contextlib.suppress(Exception):
                    resolved_coord.interrupt()

        def _submit_available_slots(pool: concurrent.futures.ThreadPoolExecutor) -> int:
            nonlocal draining, pending_stop_reason
            if (
                draining
                or agent_stop_seen
                or self.daemon.agent_stop_requested
                or self.daemon.stop_requested
                or max_episodes_hit.is_set()
            ):
                return 0
            _, pre_blocked = self.engine._check_research_preflight()
            if pre_blocked is not None:
                draining = True
                if pending_stop_reason is None:
                    pending_stop_reason = pre_blocked
                return 0
            free_slots = eff_parallel - len(in_flight)
            if free_slots <= 0:
                return 0

            with self._rpc_lock:
                active_ids = frozenset(self._in_flight_branch_ids)
                runnable = self._collect_runnable_allocations(in_flight_branches=active_ids)
                to_launch = runnable[:free_slots]
                if not to_launch:
                    return 0

                claimed: list[tuple[BranchRecord, RoundAllocation]] = []
                for br, al in to_launch:
                    if (
                        self.daemon.stop_requested
                        or self.daemon.agent_stop_requested
                        or max_episodes_hit.is_set()
                    ):
                        break
                    cur_br = self.daemon.db.get_branch(br.branch_id)
                    cur_al = self.daemon.db.get_round_allocation(al.round_id, br.branch_id)
                    if (
                        cur_br is None
                        or cur_br.state in _TERMINAL_BRANCH_STATES
                        or cur_al is None
                        or cur_al.status in _TERMINAL_ALLOC_STATUSES
                        or cur_br.branch_id in self._in_flight_branch_ids
                    ):
                        continue
                    self._in_flight_branch_ids.add(cur_br.branch_id)
                    claimed.append((cur_br, cur_al))

            if not claimed:
                return 0

            max_launch_round = max(al.round_id for _, al in claimed)
            if max_launch_round > 1 or self.daemon.db.count_evals() > 0:
                self.refresh_verified_evidence(round_id=max_launch_round)

            submitted = 0
            try:
                for cur_br, cur_al in claimed:
                    slot_payload: dict[str, Any] = {
                        "branch_id": cur_br.branch_id,
                        "round_id": cur_al.round_id,
                        "schedule": PortfolioSchedule.ASYNC.value,
                        "in_flight_count": len(in_flight) + 1,
                        "max_parallel_branches": eff_parallel,
                    }
                    self.daemon.ledger.record_portfolio_event(
                        "portfolio_slot_started",
                        slot_payload,
                        lab_id=policy.lab_id,
                        isolation_tier=resolved_coord.capabilities.isolation_tier,
                    )
                    self.daemon._publish_event(
                        "portfolio_slot_started",
                        message=(
                            f"Started async slot for {cur_br.branch_id} "
                            f"(round {cur_al.round_id})"
                        ),
                        data=slot_payload,
                        branch_id=cur_br.branch_id,
                        round_id=cur_al.round_id,
                    )
                    fut = pool.submit(
                        self._run_branch_round,
                        round_id=cur_al.round_id,
                        branch=cur_br,
                        alloc=cur_al,
                        adapter_name=adapter_name,
                        session_mode=session_mode,
                        adapter=adapter,
                        branch_adapter_factory=branch_adapter_factory,
                        alloc_episode_id=try_alloc_branch_ep,
                        record_result=record_result,
                        context_overrides=context_overrides,
                    )
                    in_flight[fut] = (cur_br.branch_id, cur_al.round_id)
                    submitted += 1
            except BaseException:
                submitted_ids = {bid for bid, _ in in_flight.values()}
                with self._rpc_lock:
                    for cur_br, _ in claimed:
                        if cur_br.branch_id not in submitted_ids:
                            self._in_flight_branch_ids.discard(cur_br.branch_id)
                raise
            return submitted

        def _start_coordinator_async(
            coord_pool: concurrent.futures.ThreadPoolExecutor,
        ) -> bool:
            nonlocal coord_future, completed_since_coord, branch_finished_during_coord
            nonlocal draining, pending_stop_reason
            if coord_future is not None:
                return False
            if (
                draining
                or agent_stop_seen
                or self.daemon.agent_stop_requested
                or self.daemon.stop_requested
                or max_episodes_hit.is_set()
            ):
                return False
            _, pre_blocked = self.engine._check_research_preflight()
            if pre_blocked is not None:
                draining = True
                if pending_stop_reason is None:
                    pending_stop_reason = pre_blocked
                return False
            coord_ep = try_alloc_branch_ep()
            if coord_ep is None:
                max_episodes_hit.set()
                draining = True
                if pending_stop_reason is None:
                    pending_stop_reason = "max_episodes"
                return False

            next_coord_round = max(1, int(self.daemon.db.max_round_id()))
            sorted_in_flight = tuple(sorted({bid for bid, _ in in_flight.values()}))
            completed_since_coord = 0
            branch_finished_during_coord = False
            coord_future = coord_pool.submit(
                self._run_coordinator_pass,
                round_id=next_coord_round,
                coord_adapter=resolved_coord,
                session_mode=session_mode,
                eff_parallel=eff_parallel,
                episode_id=coord_ep,
                coordinator_model=coordinator_model,
                context_overrides=context_overrides,
                portfolio_schedule=PortfolioSchedule.ASYNC,
                in_flight_branches=sorted_in_flight,
            )
            return True

        try:
            with (
                concurrent.futures.ThreadPoolExecutor(
                    max_workers=eff_parallel,
                    thread_name_prefix="weave-async",
                ) as pool,
                concurrent.futures.ThreadPoolExecutor(
                    max_workers=1,
                    thread_name_prefix="weave-async-coord",
                ) as coord_pool,
            ):
                try:
                    _submit_available_slots(pool)

                    # Resume case: branches already exist, all previous allocations are terminal.
                    if not in_flight and not draining:
                        _start_coordinator_async(coord_pool)

                    while in_flight or coord_future is not None:
                        wait_set: list[concurrent.futures.Future[Any]] = list(in_flight.keys())
                        if coord_future is not None:
                            wait_set.append(coord_future)

                        done, _ = concurrent.futures.wait(
                            wait_set,
                            return_when=concurrent.futures.FIRST_COMPLETED,
                        )

                        coord_done = coord_future is not None and coord_future in done
                        branch_done = [fut for fut in done if fut in in_flight]

                        for fut in branch_done:
                            bid, rid = in_flight.pop(fut)
                            with self._rpc_lock:
                                self._in_flight_branch_ids.discard(bid)
                            try:
                                fut.result()
                            except Exception as exc:
                                br_after = self.daemon.db.get_branch(bid)
                                if br_after is None or br_after.state != BranchState.PRUNED:
                                    worker_errors.append((bid, rid, exc))
                                    completed_since_coord += 1
                                    if coord_future is not None:
                                        branch_finished_during_coord = True
                            else:
                                br_after = self.daemon.db.get_branch(bid)
                                al_after = self.daemon.db.get_round_allocation(rid, bid)
                                if al_after is not None and al_after.status == "completed":
                                    any_completed = True
                                if br_after is None or br_after.state != BranchState.PRUNED:
                                    completed_since_coord += 1
                                    if coord_future is not None:
                                        branch_finished_during_coord = True
                                slot_done_payload: dict[str, Any] = {
                                    "branch_id": bid,
                                    "round_id": rid,
                                    "state": (
                                        br_after.state.value
                                        if br_after is not None
                                        else "unknown"
                                    ),
                                    "status": (
                                        al_after.status if al_after is not None else "unknown"
                                    ),
                                    "schedule": PortfolioSchedule.ASYNC.value,
                                }
                                self.daemon.ledger.record_portfolio_event(
                                    "portfolio_slot_completed",
                                    slot_done_payload,
                                    lab_id=policy.lab_id,
                                    isolation_tier=resolved_coord.capabilities.isolation_tier,
                                )
                                self.daemon._publish_event(
                                    "portfolio_slot_completed",
                                    message=f"Completed async slot for {bid} (round {rid})",
                                    data=slot_done_payload,
                                    branch_id=bid,
                                    round_id=rid,
                                )

                        if coord_done:
                            finished_coord = coord_future
                            coord_future = None
                            assert finished_coord is not None
                            coord_res = finished_coord.result()
                            record_result(coord_res)

                            if self.daemon.stop_requested:
                                draining = True
                                pending_stop_reason, error_msg = self._map_stop_reason()
                                _request_stop_in_flight()
                            elif self.daemon.agent_stop_requested:
                                agent_stop_seen = True
                                draining = True
                                pending_stop_reason = "agent_stop"
                                _request_stop_in_flight()
                            elif coord_res.status == "interrupted":
                                draining = True
                                pending_stop_reason, error_msg = self._map_stop_reason()
                                _request_stop_in_flight()
                            elif coord_res.status == "error":
                                draining = True
                                pending_stop_reason = "error"
                                error_msg = coord_res.error
                                _request_stop_in_flight()

                        integrity_err = self.daemon.pop_integrity_error()
                        if integrity_err is not None:
                            raise integrity_err

                        if self.daemon.stop_requested:
                            draining = True
                            pending_stop_reason, error_msg = self._map_stop_reason()
                            _request_stop_in_flight()
                            _request_stop_coordinator()
                            continue

                        if agent_stop_seen or self.daemon.agent_stop_requested:
                            agent_stop_seen = True
                            draining = True
                            if pending_stop_reason is None:
                                pending_stop_reason = "agent_stop"
                            _request_stop_in_flight()
                            continue

                        if max_episodes_hit.is_set():
                            draining = True
                            if pending_stop_reason is None:
                                pending_stop_reason = "max_episodes"
                            continue

                        if branch_done and (
                            self.daemon.db.count_evals() > 0 or self.daemon.db.max_round_id() >= 1
                        ):
                            self.refresh_verified_evidence(
                                round_id=max(1, int(self.daemon.db.max_round_id()))
                            )

                        if not draining:
                            # Immediately refill freed slots from already-queued allocations
                            # without waiting for an active Coordinator pass to finish.
                            _submit_available_slots(pool)

                            # Fail fast if all attempted workers crashed and nothing remains
                            # queued (and no Coordinator pass is active).
                            if (
                                worker_errors
                                and not in_flight
                                and coord_future is None
                                and not any_completed
                                and not self._collect_runnable_allocations()
                            ):
                                draining = True
                                pending_stop_reason = "error"
                                error_msg = str(worker_errors[0][2])
                                break

                            if not draining and coord_future is None:
                                periodic_due = (
                                    effective_wake_every is not None
                                    and completed_since_coord >= effective_wake_every
                                )
                                if coord_done:
                                    dirty_slot_wake = (
                                        branch_finished_during_coord
                                        and len(in_flight) < eff_parallel
                                    )
                                    if periodic_due or dirty_slot_wake:
                                        _start_coordinator_async(coord_pool)
                                else:
                                    if periodic_due or len(in_flight) < eff_parallel:
                                        _start_coordinator_async(coord_pool)
                except BaseException:
                    _request_stop_in_flight()
                    _request_stop_coordinator()
                    raise
        finally:
            with self._rpc_lock:
                self._in_flight_branch_ids.clear()

        if self.daemon.stop_requested:
            return self._map_stop_reason()
        if agent_stop_seen or self.daemon.agent_stop_requested:
            return "agent_stop", None
        if pending_stop_reason is not None:
            return pending_stop_reason, error_msg
        if max_episodes_hit.is_set():
            return "max_episodes", None
        if worker_errors and not any_completed:
            return "error", str(worker_errors[0][2])
        return "agent_completed", None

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
        portfolio_schedule: PortfolioSchedule | str | None = None,
        coordinator_wake_every: int | None = None,
        **context_overrides: Any,
    ) -> Any:
        """Execute sync or async continuous slot-filling portfolio campaign within ceilings."""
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
        explicit_schedule = (
            _parse_portfolio_schedule(portfolio_schedule, default=PortfolioSchedule.SYNC)
            if portfolio_schedule is not None
            else None
        )
        explicit_wake_every = _parse_coordinator_wake_every(coordinator_wake_every)

        t0 = time.monotonic()
        prev_par_override = self.daemon._max_parallel_branches_override
        if max_parallel_branches is not None:
            self.daemon._max_parallel_branches_override = int(max_parallel_branches)

        try:
            with self.engine._ensure_daemon_running():
                policy = self.daemon.verify_integrity()
                effective_schedule = (
                    explicit_schedule
                    if explicit_schedule is not None
                    else _parse_portfolio_schedule(
                        getattr(policy, "portfolio_schedule", None),
                        default=PortfolioSchedule.SYNC,
                    )
                )
                effective_wake_every = (
                    explicit_wake_every
                    if explicit_wake_every is not None
                    else _parse_coordinator_wake_every(
                        getattr(policy, "coordinator_wake_every", None)
                    )
                )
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

                if coordinator_adapter is not None:
                    resolved_coord = coordinator_adapter
                elif (
                    effective_schedule == PortfolioSchedule.ASYNC
                    and adapter is None
                    and adapter_name not in getattr(self.engine, "_adapters", {})
                ):
                    # Dedicated coordinator instance isolated from branch worker instances.
                    resolved_coord = get_agent(adapter_name)
                elif adapter is not None:
                    resolved_coord = adapter
                else:
                    resolved_coord = self.engine._resolve_adapter(adapter_name, None)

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
                prev_schedule = self._active_schedule

                self.daemon._active_phase = "research"
                self.daemon._allowed_backends_override = None
                self.daemon._egress_profile_override = None
                self.daemon._agent_stop_requested = False
                self.daemon._portfolio = self
                self._active_schedule = effective_schedule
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

                def _has_episode_budget() -> bool:
                    with ep_lock:
                        return (
                            effective_max_episodes is None
                            or episodes_started < effective_max_episodes
                        )

                def _record_result(res: SessionResult) -> None:
                    with ep_lock:
                        episode_results.append(res)

                try:
                    if effective_schedule == PortfolioSchedule.ASYNC:
                        stop_reason, error_msg = self._run_async_portfolio_loop(
                            policy=policy,
                            adapter_name=adapter_name,
                            session_mode=session_mode,
                            eff_parallel=eff_parallel,
                            adapter=adapter,
                            resolved_coord=resolved_coord,
                            branch_adapter_factory=branch_adapter_factory,
                            coordinator_model=coordinator_model,
                            effective_max_episodes=effective_max_episodes,
                            alloc_ep=_alloc_ep,
                            try_alloc_branch_ep=_try_alloc_branch_ep,
                            has_episode_budget=_has_episode_budget,
                            max_episodes_hit=max_episodes_hit,
                            record_result=_record_result,
                            context_overrides=context_overrides,
                            coordinator_wake_every=effective_wake_every,
                        )
                    else:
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

                                allocs = self.daemon.db.list_round_allocations(
                                    round_id=current_round
                                )
                                branch_map = {
                                    b.branch_id: b for b in self.daemon.db.list_branches()
                                }
                                runnable: list[tuple[BranchRecord, RoundAllocation]] = []
                                for alloc in allocs:
                                    br = branch_map.get(alloc.branch_id)
                                    if br is None or br.state in _TERMINAL_BRANCH_STATES:
                                        continue
                                    if alloc.status in _TERMINAL_ALLOC_STATUSES:
                                        continue
                                    runnable.append((br, alloc))
                                runnable.sort(
                                    key=lambda item: (item[0].color_slot, item[0].branch_id)
                                )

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
                                if (
                                    self.daemon.stop_requested
                                    or barrier_res.status == "interrupted"
                                ):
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
                    self._active_schedule = prev_schedule
                    with self._rpc_lock:
                        self._in_flight_branch_ids.clear()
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
    "MAX_SECONDARY_PARENTS",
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
