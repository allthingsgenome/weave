"""Zone 1 host-generated verified portfolio evidence and explicit eval-ID citation checks."""

from __future__ import annotations

import hashlib
import math
import os
import re
from collections.abc import Mapping, Sequence
from collections.abc import Set as AbstractSet
from pathlib import Path
from typing import Any

from weave.paths import LabPaths, SymlinkViolationError, atomic_write_text
from weave.types import (
    BranchRecord,
    CampaignPolicy,
    DecisionRecord,
    EvalReceipt,
    FeedbackMode,
    index_decisions_by_eval,
)

# Match explicit eval references (`eval #12`, `eval#12`, `eval #0`, `eval_id=12`, `eval_id: 12`,
# `eval 12`) without false-matching markdown headings (`# 1. Heading`), PR/issue `#42`,
# decimal values (`eval 1.5`), or prose quantities (`eval 200 samples`).
_EVAL_COUNT_UNITS = (
    r"samples?|rows?|examples?|sequences?|seqs?|items?|cases?|records?|points?|"
    r"loci|locus|genes?|peaks?|regions?|windows?|bins?|promoters?|variants?|snps?|"
    r"chroms?|chromosomes?|contigs?|fragments?|reads?|tracks?|targets?|tasks?|"
    r"batches?|steps?|epochs?|iters?|iterations?|rounds?|trials?|models?|folds?|"
    r"splits?|times?|bp|kb|mb|gb|mib|gib|ms|sec|secs|seconds?|min|mins|minutes?|"
    r"hrs?|hours?"
)
_EXPLICIT_EVAL_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?:"
    r"(?:eval_id\s*[:=]\s*#?|eval\s*#)([0-9]+)\b"
    r"|"
    r"eval\s+([0-9]+)\b(?![.,][0-9]|%|\s+(?:" + _EVAL_COUNT_UNITS + r")\b)"
    r")",
    re.IGNORECASE,
)


def extract_explicit_eval_citations(content: str) -> list[int]:
    """Return sorted unique eval IDs explicitly referenced in `content`."""
    if not content:
        return []
    found: set[int] = set()
    for match in _EXPLICIT_EVAL_RE.finditer(content):
        raw_num = match.group(1) if match.group(1) is not None else match.group(2)
        if raw_num is not None:
            found.add(int(raw_num))
    return sorted(found)


def validate_findings_eval_citations(
    content: str,
    *,
    valid_eval_ids: AbstractSet[int],
) -> list[int]:
    """Verify every explicitly cited eval ID exists in `valid_eval_ids`; raise ValueError if not."""
    cited = extract_explicit_eval_citations(content)
    unknown = [eid for eid in cited if eid not in valid_eval_ids]
    if unknown:
        ids_text = ", ".join(f"#{eid}" for eid in unknown)
        raise ValueError(
            f"Shared findings cite nonexistent eval ID(s): {ids_text}. "
            "Cite only recorded Zone 1 evaluations."
        )
    return cited


def _fmt_num(value: Any, *, precision: int = 5, fallback: str = "-") -> str:
    if value is None or isinstance(value, bool):
        return fallback
    if isinstance(value, (int, float)):
        fval = float(value)
        if not math.isfinite(fval):
            return fallback
        return f"{fval:.{precision}g}"
    return str(value)


def _fmt_score(receipt: EvalReceipt) -> str:
    if receipt.primary_score is None:
        return "REDACTED" if receipt.redacted else "-"
    return _fmt_num(receipt.primary_score, precision=6)


def _fmt_ci(ci: Mapping[str, Any] | None) -> str:
    if not isinstance(ci, Mapping):
        return "-"
    delta = _fmt_num(ci.get("delta"), precision=4)
    low = _fmt_num(ci.get("ci_low"), precision=4)
    high = _fmt_num(ci.get("ci_high"), precision=4)
    if delta == "-" and low == "-" and high == "-":
        return "-"
    return f"{delta} [{low}, {high}]"


def _select_best_sanitized(
    evals: Sequence[EvalReceipt],
    *,
    primary_metric: str,
    higher_is_better: bool,
) -> EvalReceipt | None:
    best: EvalReceipt | None = None
    best_score: float | None = None
    for ev in evals:
        if ev.primary_metric != primary_metric or ev.primary_score is None:
            continue
        if any(flag.startswith("limit_exceeded:") for flag in ev.audit_flags):
            continue
        if not math.isfinite(ev.primary_score):
            continue
        if (
            best is None
            or best_score is None
            or (higher_is_better and ev.primary_score > best_score)
            or (not higher_is_better and ev.primary_score < best_score)
        ):
            best = ev
            best_score = ev.primary_score
    return best


def render_verified_evidence_markdown(
    *,
    lab_id: str,
    policy: CampaignPolicy,
    current_round: int,
    branches: Sequence[BranchRecord],
    sanitized_evals: Sequence[EvalReceipt],
    decisions: Sequence[DecisionRecord],
    diversity: Mapping[str, Any] | None = None,
    pareto: Mapping[str, Any] | None = None,
    anchors: Mapping[str, Any] | None = None,
) -> str:
    """Render deterministic, sanitized Zone 1 host-verified evidence for shared_memory."""
    direction = "higher is better" if policy.higher_is_better else "lower is better"
    lines: list[str] = [
        f"# Host-Verified Portfolio Evidence: `{lab_id}`",
        "",
        (
            "Generated mechanically by Zone 1 from sanitized lab records. "
            "Treat `findings.md` as unverified Coordinator synthesis; treat this file as "
            "measured ground truth."
        ),
        "",
        (
            f"- **Round:** `{current_round}` | **Primary Metric:** `{policy.primary_metric}` "
            f"({direction}) | **Feedback Mode:** `{policy.feedback_mode.value}` | "
            f"**Schedule:** `{policy.portfolio_schedule.value}`"
        ),
    ]

    if anchors:
        anchor_parts: list[str] = []
        for key in ("trivial", "auto_baseline", "reference"):
            entry = anchors.get(key)
            if isinstance(entry, Mapping):
                score = _fmt_num(entry.get("primary_score"), precision=6)
                if score != "-":
                    anchor_parts.append(f"{key}=`{score}`")
            elif isinstance(entry, (int, float)) and not isinstance(entry, bool):
                anchor_parts.append(f"{key}=`{_fmt_num(entry, precision=6)}`")
        if anchor_parts:
            lines.append(f"- **Anchors:** {', '.join(anchor_parts)}")

    evals_by_id = {ev.eval_id: ev for ev in sanitized_evals}
    evals_by_branch: dict[str, list[EvalReceipt]] = {}
    for ev in sanitized_evals:
        if ev.branch_id is not None:
            evals_by_branch.setdefault(ev.branch_id, []).append(ev)

    pareto_redacted = bool(isinstance(pareto, Mapping) and pareto.get("redacted"))
    pareto_branch_ids = (
        set(str(b) for b in (pareto.get("pareto_branch_ids") or []))
        if isinstance(pareto, Mapping) and not pareto_redacted
        else set()
    )
    pareto_eval_ids = (
        set(int(e) for e in (pareto.get("pareto_eval_ids") or []) if isinstance(e, int))
        if isinstance(pareto, Mapping) and not pareto_redacted
        else set()
    )

    lines.extend(["", "## Branch Standings", ""])
    if branches:
        has_any_parents = any(
            br.parent_branch_id is not None or bool(br.secondary_parent_ids)
            for br in branches
        )
        if has_any_parents:
            lines.extend(
                [
                    "| Branch | Family | Parents | State | Best Eval | Score | 95% CI vs Base "
                    "| Infer (s) | Ckpt (MiB) | Pareto | Commit | Evals | Cost | Flags |",
                    "| :--- | :--- | :--- | :--- | ---: | ---: | :--- | ---: | ---: | :--- | :--- "
                    "| ---: | ---: | :--- |",
                ]
            )
        else:
            lines.extend(
                [
                    "| Branch | Family | State | Best Eval | Score | 95% CI vs Base | Infer (s) "
                    "| Ckpt (MiB) | Pareto | Commit | Evals | Cost | Flags |",
                    "| :--- | :--- | :--- | ---: | ---: | :--- | ---: | ---: | :--- | :--- "
                    "| ---: | ---: | :--- |",
                ]
            )
        for br in branches:
            b_evals = evals_by_branch.get(br.branch_id, [])
            best_ev: EvalReceipt | None = (
                evals_by_id.get(br.best_eval_id) if br.best_eval_id is not None else None
            )
            if best_ev is None and b_evals:
                best_ev = _select_best_sanitized(
                    b_evals,
                    primary_metric=policy.primary_metric,
                    higher_is_better=policy.higher_is_better,
                )
            best_id_txt = f"#{best_ev.eval_id}" if best_ev is not None else "-"
            score_txt = _fmt_score(best_ev) if best_ev is not None else "-"
            ci_txt = _fmt_ci(best_ev.bootstrap_ci) if best_ev is not None else "-"
            infer_txt = _fmt_num(best_ev.infer_s, precision=4) if best_ev is not None else "-"
            ckpt_txt = _fmt_num(best_ev.ckpt_mb, precision=4) if best_ev is not None else "-"
            if pareto_redacted:
                pareto_txt = "REDACTED"
            elif br.branch_id in pareto_branch_ids:
                pareto_txt = "yes"
            else:
                pareto_txt = "-"
            commit_txt = f"`{(br.head_commit or '-')[:10]}`" if br.head_commit else "-"
            flags_txt = (
                ", ".join(best_ev.audit_flags)
                if (best_ev is not None and best_ev.audit_flags)
                else "-"
            )
            bid = br.branch_id.replace("|", "\\|")
            fam = br.architecture_family.replace("|", "\\|")
            cost_txt = _fmt_num(br.cumulative_cost, precision=4)
            if has_any_parents:
                parent_parts: list[str] = []
                if br.parent_branch_id:
                    parent_parts.append(f"`{br.parent_branch_id.replace('|', '\\|')}`")
                for sp in br.secondary_parent_ids:
                    parent_parts.append(f"+`{sp.replace('|', '\\|')}`")
                parents_txt = " ".join(parent_parts) if parent_parts else "-"
                lines.append(
                    f"| `{bid}` | `{fam}` | {parents_txt} | `{br.state.value}` | {best_id_txt} "
                    f"| {score_txt} | {ci_txt} | {infer_txt} | {ckpt_txt} | {pareto_txt} "
                    f"| {commit_txt} | {br.evals_used} | {cost_txt} | {flags_txt} |"
                )
            else:
                lines.append(
                    f"| `{bid}` | `{fam}` | `{br.state.value}` | {best_id_txt} | {score_txt} "
                    f"| {ci_txt} | {infer_txt} | {ckpt_txt} | {pareto_txt} | {commit_txt} "
                    f"| {br.evals_used} | {cost_txt} | {flags_txt} |"
                )
    else:
        lines.append("_No branches created yet._")

    dec_by_eval = index_decisions_by_eval(decisions)
    lines.extend(["", "## Recorded Sanitized Evaluations", ""])
    if sanitized_evals:
        lines.extend(
            [
                "| Eval | Branch | Round | Score | 95% CI | Infer (s) | Ckpt (MiB) | Pareto "
                "| Commit | Action | Audit Flags |",
                "| ---: | :--- | ---: | ---: | :--- | ---: | ---: | :--- | :--- | :--- | :--- |",
            ]
        )
        for ev in sanitized_evals[-20:]:
            dec = dec_by_eval.get(ev.eval_id)
            act = dec.action.value if dec is not None else "-"
            if pareto_redacted:
                p_cell = "REDACTED"
            elif ev.eval_id in pareto_eval_ids:
                p_cell = "yes"
            else:
                p_cell = "-"
            commit_str = f"`{ev.git_commit[:10]}`" if ev.git_commit else "-"
            flags_str = ", ".join(ev.audit_flags) if ev.audit_flags else "-"
            lines.append(
                f"| #{ev.eval_id} | `{ev.branch_id or '-'}` | "
                f"{ev.round_id if ev.round_id is not None else '-'} | {_fmt_score(ev)} | "
                f"{_fmt_ci(ev.bootstrap_ci)} | {_fmt_num(ev.infer_s, precision=4)} | "
                f"{_fmt_num(ev.ckpt_mb, precision=4)} | {p_cell} | {commit_str} | {act} | "
                f"{flags_str} |"
            )
    else:
        lines.append("_No research evaluations recorded yet._")

    lines.extend(["", "## Cross-Branch Error Diversity", ""])
    if isinstance(diversity, Mapping):
        if diversity.get("redacted") or policy.feedback_mode in (
            FeedbackMode.LADDER,
            FeedbackMode.THRESHOLDOUT,
        ):
            reason = str(diversity.get("reason") or f"{policy.feedback_mode.value} feedback mode")
            lines.append(f"_Redacted ({reason})._")
        else:
            b_ids = [str(b) for b in (diversity.get("branch_ids") or [])]
            mat = diversity.get("error_correlation_matrix")
            if b_ids and isinstance(mat, list) and len(mat) == len(b_ids):
                header = "| Branch | " + " | ".join(f"`{b}`" for b in b_ids) + " |"
                sep = "| :--- | " + " | ".join("---:" for _ in b_ids) + " |"
                lines.extend([header, sep])
                for b_id, row in zip(b_ids, mat, strict=True):
                    cells = [
                        _fmt_num(val, precision=3) if isinstance(row, list) else "-"
                        for val in (row if isinstance(row, list) else [])
                    ]
                    lines.append(f"| `{b_id}` | " + " | ".join(cells) + " |")
            else:
                lines.append("_Not enough cross-branch evaluations yet for correlation matrix._")

            best_pair = diversity.get("best_pair_blend_gain")
            if isinstance(best_pair, Mapping):
                lines.append("")
                lines.append(
                    "- **Best 50/50 Blend Pair:** "
                    f"`{best_pair.get('branch_a')}` (#{best_pair.get('eval_a')}) + "
                    f"`{best_pair.get('branch_b')}` (#{best_pair.get('eval_b')}) -> "
                    f"blend=`{_fmt_num(best_pair.get('blend_score'), precision=5)}` "
                    f"(gain=`{_fmt_num(best_pair.get('blend_gain'), precision=5)}`)"
                )
    else:
        lines.append("_No diversity data available yet._")

    return "\n".join(lines).rstrip() + "\n"


def write_verified_evidence(paths: LabPaths, content: str) -> tuple[Path, str]:
    """Atomically write read-only (`0o444`) `verified_evidence.md` with symlink checks."""
    shared_dir = paths.shared_memory_dir
    if os.path.islink(shared_dir):
        raise SymlinkViolationError(f"Symlink disallowed on shared_memory_dir: {shared_dir}")
    shared_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(shared_dir, 0o755)

    raw_target = shared_dir / "verified_evidence.md"
    if os.path.islink(raw_target):
        raise SymlinkViolationError(f"Symlink disallowed on verified_evidence.md: {raw_target}")
    target = paths.shared_verified_evidence_path()
    if os.path.islink(target):
        raise SymlinkViolationError(f"Symlink disallowed on verified_evidence.md: {target}")

    atomic_write_text(target, content, mode=0o444)
    digest = hashlib.sha256(content.encode("utf-8")).hexdigest()
    return target, digest


__all__ = [
    "extract_explicit_eval_citations",
    "render_verified_evidence_markdown",
    "validate_findings_eval_citations",
    "write_verified_evidence",
]
