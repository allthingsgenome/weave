"""Zero-cost deterministic Portfolio Efficiency Scorecard built from Zone 1 records."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from typing import Any

from weave.types import (
    BranchRecord,
    BranchState,
    CampaignPolicy,
    DecisionAction,
    DecisionRecord,
    EvalReceipt,
    FeedbackMode,
    RoundAllocation,
    SteeringNoteRecord,
    has_limit_violation,
    has_resource_limit_violation,
)


def _finite_float(val: Any) -> float | None:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    fval = float(val)
    return fval if math.isfinite(fval) else None


def _parse_utc(raw: Any) -> datetime | None:
    if isinstance(raw, datetime):
        return raw.replace(tzinfo=UTC) if raw.tzinfo is None else raw.astimezone(UTC)
    if not isinstance(raw, str):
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


def _safe_div(num: float | None, denom: float | int) -> float | None:
    if num is None or not math.isfinite(num):
        return None
    d = float(denom)
    if not math.isfinite(d) or d <= 0.0:
        return None
    val = num / d
    return val if math.isfinite(val) else None


def _directional_gain(
    score: float | None,
    anchor: float | None,
    *,
    higher_is_better: bool,
) -> float | None:
    if score is None or anchor is None:
        return None
    if not (math.isfinite(score) and math.isfinite(anchor)):
        return None
    return (score - anchor) if higher_is_better else (anchor - score)


def _select_best_valid(
    evals: Sequence[EvalReceipt],
    *,
    primary_metric: str,
    higher_is_better: bool,
    resource_limits_only: bool = False,
) -> EvalReceipt | None:
    limit_fn = has_resource_limit_violation if resource_limits_only else has_limit_violation
    best: EvalReceipt | None = None
    best_score: float | None = None
    for ev in evals:
        if primary_metric and ev.primary_metric != primary_metric:
            continue
        if limit_fn(ev.audit_flags):
            continue
        score = _finite_float(ev.primary_score)
        if score is None:
            continue
        if (
            best is None
            or best_score is None
            or (higher_is_better and score > best_score)
            or (not higher_is_better and score < best_score)
        ):
            best = ev
            best_score = score
    return best


def _extract_anchor_score(
    anchors: Mapping[str, Any] | None,
    valid_research_evals: Sequence[EvalReceipt],
) -> tuple[str | None, float | None]:
    if isinstance(anchors, Mapping):
        for key in ("auto_baseline", "trivial"):
            entry = anchors.get(key)
            if isinstance(entry, Mapping):
                score = _finite_float(entry.get("primary_score"))
                if score is not None:
                    return key, score
            else:
                score = _finite_float(entry)
                if score is not None:
                    return key, score
    for ev in valid_research_evals:
        score = _finite_float(ev.primary_score)
        if score is not None:
            return "first_research_eval", score
    return None, None


def _summarize_steering_notes(
    steering_notes: Sequence[SteeringNoteRecord | Mapping[str, Any]],
) -> tuple[int, int, float | None]:
    total = len(steering_notes)
    injected = 0
    lags: list[float] = []
    for note in steering_notes:
        if isinstance(note, SteeringNoteRecord):
            created_dt = _parse_utc(note.created_at)
            injected_dt = _parse_utc(note.injected_at)
            injected_round = note.injected_round
        elif isinstance(note, Mapping):
            created_dt = _parse_utc(note.get("created_at"))
            injected_dt = _parse_utc(note.get("injected_at"))
            injected_round = note.get("injected_round")
        else:
            continue
        if injected_dt is not None or injected_round is not None:
            injected += 1
        if created_dt is not None and injected_dt is not None:
            lag_s = max(0.0, (injected_dt - created_dt).total_seconds())
            if math.isfinite(lag_s):
                lags.append(lag_s)
    mean_lag = (sum(lags) / len(lags)) if lags else None
    return total, injected, mean_lag


def build_portfolio_scorecard(
    *,
    policy: CampaignPolicy,
    branches: Sequence[BranchRecord],
    allocations: Sequence[RoundAllocation],
    evals: Sequence[EvalReceipt],
    decisions: Sequence[DecisionRecord],
    steering_notes: Sequence[SteeringNoteRecord | Mapping[str, Any]] = (),
    anchors: Mapping[str, Any] | None = None,
    strict_redaction: bool = False,
) -> dict[str, Any]:
    """Compute deterministic portfolio efficiency, decision, and steering analytics."""
    score_metrics_redacted = bool(
        strict_redaction
        and policy.feedback_mode in (FeedbackMode.LADDER, FeedbackMode.THRESHOLDOUT)
    )
    limit_fn = has_resource_limit_violation if score_metrics_redacted else has_limit_violation
    primary_metric = policy.primary_metric
    higher_is_better = bool(policy.higher_is_better)

    research_evals = [ev for ev in evals if ev.phase == "research"]
    valid_research_evals = [
        ev
        for ev in research_evals
        if (not primary_metric or ev.primary_metric == primary_metric)
        and _finite_float(ev.primary_score) is not None
        and not limit_fn(ev.audit_flags)
    ]

    anchor_source, anchor_score = (
        (None, None)
        if score_metrics_redacted
        else _extract_anchor_score(anchors, valid_research_evals)
    )

    evals_by_branch: dict[str, list[EvalReceipt]] = {}
    unbranched_evals: list[EvalReceipt] = []
    for ev in research_evals:
        if ev.branch_id is not None:
            evals_by_branch.setdefault(ev.branch_id, []).append(ev)
        else:
            unbranched_evals.append(ev)

    allocs_by_branch: dict[str, list[RoundAllocation]] = {}
    for alloc in allocations:
        allocs_by_branch.setdefault(alloc.branch_id, []).append(alloc)

    non_research_eval_ids = {
        ev.eval_id for ev in evals if ev.phase != "research" and ev.eval_id is not None
    }
    research_decisions = [
        dec
        for dec in decisions
        if not (dec.eval_id is not None and dec.eval_id in non_research_eval_ids)
    ]

    decisions_by_branch: dict[str, list[DecisionRecord]] = {}
    for dec in research_decisions:
        if dec.branch_id is not None:
            decisions_by_branch.setdefault(dec.branch_id, []).append(dec)

    # First pass: compute per-branch best valid scores so fork deltas can reference parents.
    branch_best_eval: dict[str, EvalReceipt | None] = {}
    branch_best_score: dict[str, float | None] = {}
    for br in branches:
        b_evals = evals_by_branch.get(br.branch_id, [])
        best_ev = _select_best_valid(
            b_evals,
            primary_metric=primary_metric,
            higher_is_better=higher_is_better,
            resource_limits_only=score_metrics_redacted,
        )
        branch_best_eval[br.branch_id] = best_ev
        branch_best_score[br.branch_id] = (
            _finite_float(best_ev.primary_score) if best_ev is not None else None
        )

    per_branch_rows: list[dict[str, Any]] = []
    total_cost = 0.0
    pruned_cost = 0.0
    forks_beating_parent = 0
    forked_branches = 0

    for br in branches:
        b_evals = evals_by_branch.get(br.branch_id, [])
        b_allocs = allocs_by_branch.get(br.branch_id, [])
        b_decs = decisions_by_branch.get(br.branch_id, [])

        b_evals_used = max(int(br.evals_used), len(b_evals))
        b_limit_violations = sum(1 for ev in b_evals if limit_fn(ev.audit_flags))
        b_valid_evals = sum(
            1
            for ev in b_evals
            if (not primary_metric or ev.primary_metric == primary_metric)
            and _finite_float(ev.primary_score) is not None
            and not limit_fn(ev.audit_flags)
        )

        rec_cost = _finite_float(br.cumulative_cost) or 0.0
        eval_cost_sum = sum(_finite_float(ev.compute_cost) or 0.0 for ev in b_evals)
        alloc_cost_sum = sum(_finite_float(a.cost_spent) or 0.0 for a in b_allocs)
        b_cost = max(rec_cost, eval_cost_sum, alloc_cost_sum)
        total_cost += b_cost
        if br.state == BranchState.PRUNED:
            pruned_cost += b_cost

        keep_count = sum(1 for d in b_decs if d.action == DecisionAction.KEEP)
        pivot_count = sum(1 for d in b_decs if d.action == DecisionAction.PIVOT)
        discard_count = sum(1 for d in b_decs if d.action == DecisionAction.DISCARD)
        decided = keep_count + pivot_count + discard_count
        keep_rate = _safe_div(float(keep_count), decided)

        best_ev = branch_best_eval[br.branch_id]
        raw_best_score = branch_best_score[br.branch_id]
        raw_gain = _directional_gain(
            raw_best_score,
            anchor_score,
            higher_is_better=higher_is_better,
        )

        fork_delta: float | None = None
        if br.parent_branch_id is not None:
            forked_branches += 1
            if not score_metrics_redacted:
                parent_score = branch_best_score.get(br.parent_branch_id)
                fork_delta = _directional_gain(
                    raw_best_score,
                    parent_score,
                    higher_is_better=higher_is_better,
                )
                if fork_delta is not None and fork_delta > 0.0:
                    forks_beating_parent += 1

        per_branch_rows.append(
            {
                "branch_id": br.branch_id,
                "display_name": br.display_name,
                "architecture_family": br.architecture_family,
                "state": br.state.value,
                "parent_branch_id": br.parent_branch_id,
                "secondary_parent_ids": list(br.secondary_parent_ids),
                "rounds_allocated": len({a.round_id for a in b_allocs}),
                "evals_used": b_evals_used,
                "valid_evals": b_valid_evals,
                "limit_violation_count": b_limit_violations,
                "cumulative_cost": b_cost,
                "best_eval_id": (
                    None
                    if score_metrics_redacted
                    else (best_ev.eval_id if best_ev is not None else None)
                ),
                "best_score": None if score_metrics_redacted else raw_best_score,
                "gain_over_anchor": None if score_metrics_redacted else raw_gain,
                "gain_per_cost": (
                    None if score_metrics_redacted else _safe_div(raw_gain, b_cost)
                ),
                "gain_per_eval": (
                    None if score_metrics_redacted else _safe_div(raw_gain, b_evals_used)
                ),
                "fork_delta_vs_parent": None if score_metrics_redacted else fork_delta,
                "keep_count": keep_count,
                "pivot_count": pivot_count,
                "discard_count": discard_count,
                "keep_rate": keep_rate,
            }
        )

    total_cost += sum(_finite_float(ev.compute_cost) or 0.0 for ev in unbranched_evals)

    overall_best_ev = _select_best_valid(
        research_evals,
        primary_metric=primary_metric,
        higher_is_better=higher_is_better,
        resource_limits_only=score_metrics_redacted,
    )
    overall_best_score = (
        _finite_float(overall_best_ev.primary_score) if overall_best_ev is not None else None
    )
    overall_gain = _directional_gain(
        overall_best_score,
        anchor_score,
        higher_is_better=higher_is_better,
    )

    total_evals = len(research_evals)
    limit_violation_evals = sum(1 for ev in research_evals if limit_fn(ev.audit_flags))

    total_keep = sum(1 for d in research_decisions if d.action == DecisionAction.KEEP)
    total_pivot = sum(1 for d in research_decisions if d.action == DecisionAction.PIVOT)
    total_discard = sum(1 for d in research_decisions if d.action == DecisionAction.DISCARD)
    total_decided = total_keep + total_pivot + total_discard

    total_rounds = max(
        [a.round_id for a in allocations]
        + [ev.round_id for ev in research_evals if ev.round_id is not None]
        + [br.created_round for br in branches if br.created_round > 0],
        default=0,
    )
    active_branches = sum(1 for br in branches if br.state == BranchState.ACTIVE)
    pruned_branches = sum(1 for br in branches if br.state == BranchState.PRUNED)
    completed_branches = sum(1 for br in branches if br.state == BranchState.COMPLETED)
    failed_branches = sum(1 for br in branches if br.state == BranchState.FAILED)
    crossover_branches = sum(1 for br in branches if br.secondary_parent_ids)

    notes_total, notes_injected, mean_lag_s = _summarize_steering_notes(steering_notes)

    return {
        "score_metrics_redacted": score_metrics_redacted,
        "portfolio_schedule": policy.portfolio_schedule.value,
        "budget_unit": policy.budget_unit,
        "primary_metric": primary_metric,
        "higher_is_better": higher_is_better,
        "anchor_source": None if score_metrics_redacted else anchor_source,
        "anchor_score": None if score_metrics_redacted else anchor_score,
        "summary": {
            "total_rounds": total_rounds,
            "total_branches": len(branches),
            "active_branches": active_branches,
            "pruned_branches": pruned_branches,
            "completed_branches": completed_branches,
            "failed_branches": failed_branches,
            "crossover_branches": crossover_branches,
            "total_evals": total_evals,
            "valid_evals": len(valid_research_evals),
            "limit_violation_evals": limit_violation_evals,
            "total_cost": total_cost,
            "best_eval_id": (
                None
                if score_metrics_redacted
                else (overall_best_ev.eval_id if overall_best_ev is not None else None)
            ),
            "best_score": None if score_metrics_redacted else overall_best_score,
            "gain_over_anchor": None if score_metrics_redacted else overall_gain,
            "gain_per_cost": (
                None if score_metrics_redacted else _safe_div(overall_gain, total_cost)
            ),
            "gain_per_eval": (
                None if score_metrics_redacted else _safe_div(overall_gain, total_evals)
            ),
            "keep_count": total_keep,
            "pivot_count": total_pivot,
            "discard_count": total_discard,
            "keep_rate": _safe_div(float(total_keep), total_decided),
        },
        "coordinator": {
            "pruned_branches": pruned_branches,
            "pruned_cost_share": _safe_div(pruned_cost, total_cost),
            "forked_branches": forked_branches,
            "crossover_branches": crossover_branches,
            "forks_beating_parent": None if score_metrics_redacted else forks_beating_parent,
            "steering_notes_total": notes_total,
            "steering_notes_injected": notes_injected,
            "mean_steering_lag_s": mean_lag_s,
        },
        "branches": per_branch_rows,
    }


__all__ = ["build_portfolio_scorecard"]
