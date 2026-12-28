"""Passive 2D Pareto-frontier tagging (`primary_score` vs. `infer_s` / `ckpt_mb`)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

from weave.types import EvalReceipt, FeedbackMode, has_limit_violation


def _is_dominated(
    cand_score: float,
    cand_cost: float,
    other_score: float,
    other_cost: float,
    *,
    higher_is_better: bool,
) -> bool:
    """Return True if `other` is >= on both axes and strictly better on at least one."""
    score_ge = (
        other_score >= cand_score if higher_is_better else other_score <= cand_score
    )
    score_gt = (
        other_score > cand_score if higher_is_better else other_score < cand_score
    )
    cost_le = other_cost <= cand_cost
    cost_lt = other_cost < cand_cost
    return bool(score_ge and cost_le and (score_gt or cost_lt))


def _pareto_2d(
    candidates: Sequence[EvalReceipt],
    *,
    cost_attr: str,
    higher_is_better: bool,
) -> list[dict[str, Any]]:
    """Compute non-dominated 2D frontier over `(primary_score, cost_attr)` sorted by cost asc."""
    valid: list[tuple[EvalReceipt, float, float]] = []
    for ev in candidates:
        score = ev.primary_score
        cost = getattr(ev, cost_attr, None)
        if score is None or cost is None:
            continue
        f_score = float(score)
        f_cost = float(cost)
        if not (math.isfinite(f_score) and math.isfinite(f_cost)) or f_cost < 0.0:
            continue
        valid.append((ev, f_score, f_cost))

    if not valid:
        return []

    front: list[tuple[EvalReceipt, float, float]] = []
    for idx, (ev, sc, cost) in enumerate(valid):
        dominated = False
        for jdx, (_o_ev, o_sc, o_cost) in enumerate(valid):
            if idx == jdx:
                continue
            if _is_dominated(sc, cost, o_sc, o_cost, higher_is_better=higher_is_better):
                dominated = True
                break
        if not dominated:
            front.append((ev, sc, cost))

    front.sort(
        key=lambda item: (
            item[2],
            -item[1] if higher_is_better else item[1],
            item[0].eval_id,
        )
    )
    return [
        {
            "eval_id": ev.eval_id,
            "branch_id": ev.branch_id,
            "primary_score": sc,
            "infer_s": float(ev.infer_s),
            "ckpt_mb": float(ev.ckpt_mb),
        }
        for ev, sc, _cost in front
    ]


def compute_pareto_frontier(
    evals: Sequence[EvalReceipt],
    *,
    primary_metric: str,
    higher_is_better: bool,
    feedback_mode: FeedbackMode = FeedbackMode.FULL,
    has_redacted_evals: bool = False,
    strict_web_redaction: bool = False,
) -> dict[str, Any]:
    """Compute passive Pareto frontiers (`score` vs `infer_s` and `ckpt_mb`) with redaction."""
    eff_has_redacted = has_redacted_evals or any(ev.redacted for ev in evals)
    should_redact = feedback_mode == FeedbackMode.THRESHOLDOUT or (
        feedback_mode == FeedbackMode.LADDER and (strict_web_redaction or eff_has_redacted)
    )
    if should_redact:
        return {
            "redacted": True,
            "reason": f"Pareto frontier redacted under {feedback_mode.value} feedback mode",
            "axes": ["infer_s", "ckpt_mb"],
            "score_vs_infer_s": [],
            "score_vs_ckpt_mb": [],
            "pareto_eval_ids": [],
            "pareto_branch_ids": [],
        }

    eligible = [
        ev
        for ev in evals
        if ev.phase == "research"
        and ev.primary_metric == primary_metric
        and ev.primary_score is not None
        and math.isfinite(ev.primary_score)
        and not ev.redacted
        and not has_limit_violation(ev.audit_flags)
    ]

    front_infer = _pareto_2d(
        eligible,
        cost_attr="infer_s",
        higher_is_better=higher_is_better,
    )
    front_ckpt = _pareto_2d(
        eligible,
        cost_attr="ckpt_mb",
        higher_is_better=higher_is_better,
    )

    pareto_eval_ids = sorted(
        {int(item["eval_id"]) for item in (*front_infer, *front_ckpt)}
    )
    pareto_branch_ids = sorted(
        {
            str(item["branch_id"])
            for item in (*front_infer, *front_ckpt)
            if item.get("branch_id") is not None
        }
    )
    return {
        "redacted": False,
        "reason": None,
        "axes": ["infer_s", "ckpt_mb"],
        "score_vs_infer_s": front_infer,
        "score_vs_ckpt_mb": front_ckpt,
        "pareto_eval_ids": pareto_eval_ids,
        "pareto_branch_ids": pareto_branch_ids,
    }


__all__ = ["compute_pareto_frontier"]
