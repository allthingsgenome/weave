"""Minimal FreeHand descriptive runtime prompt and passive 2-line telemetry meter."""

from __future__ import annotations

import json
import math
import os
from collections.abc import Mapping, Sequence
from pathlib import Path

from weave.agents.base import AgentContext, MeterSnapshot
from weave.types import BranchRecord, PortfolioSchedule, RoundAllocation, SteeringNoteRecord

_CONTINUOUS_CLOSING = "Reply without calling a tool when done to end the campaign."
_EPISODIC_CLOSING = (
    "Reply without calling a tool when this cycle is done; "
    "run `weave decide stop` when the campaign is complete."
)


def _resolve_host_compute_doc_path(path: Path) -> Path:
    resolved = path.expanduser().resolve()
    if resolved.is_dir():
        readme = resolved / "README.md"
        if readme.is_file():
            return readme
    return resolved


def _resolve_priors_prompt_path(priors_dir: Path | None, *, use_host_paths: bool) -> str | None:
    if priors_dir is None:
        return None
    expanded = priors_dir.expanduser()
    if os.path.islink(expanded) or not expanded.is_dir():
        return None
    resolved = expanded.resolve()
    index_file = resolved / "INDEX.md"
    has_index = not os.path.islink(index_file) and index_file.is_file()
    if use_host_paths:
        return str(index_file if has_index else resolved)
    return "/lab/priors/INDEX.md" if has_index else "/lab/priors"


def _resolve_teacher_manifest_prompt_path(
    train_data_dir: Path | None, *, use_host_paths: bool
) -> str | None:
    if train_data_dir is None:
        return None
    expanded_train = train_data_dir.expanduser()
    if os.path.islink(expanded_train) or not expanded_train.is_dir():
        return None
    manifest = expanded_train / "teacher_manifest.json"
    if os.path.islink(manifest) or not manifest.is_file():
        return None
    if use_host_paths:
        return str(manifest.resolve())
    return "/lab/data/train/teacher_manifest.json"


def _resolve_augmented_teacher_manifest_prompt_paths(
    train_data_dir: Path | None, *, use_host_paths: bool
) -> list[str]:
    if train_data_dir is None:
        return []
    expanded_train = train_data_dir.expanduser()
    if os.path.islink(expanded_train) or not expanded_train.is_dir():
        return []
    resolved_dir = expanded_train.resolve()
    refs: list[str] = []
    for cand in sorted(resolved_dir.glob("*_manifest.json")):
        if cand.name == "teacher_manifest.json":
            continue
        if os.path.islink(cand) or not cand.is_file():
            continue
        try:
            st = os.lstat(cand)
            if st.st_size > 65536:
                continue
            parsed = json.loads(cand.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            continue
        if not (isinstance(parsed, dict) and "targets_file" in parsed and "n_teachers" in parsed):
            continue
        refs.append(str(cand.resolve()) if use_host_paths else f"/lab/data/train/{cand.name}")
    return refs


def build_runtime_prompt(ctx: AgentContext, *, use_host_paths: bool = False) -> str:
    """Build a purely descriptive runtime prompt (`<= 220` words, zero checklists/reminders)."""
    if ctx.phase == "baseline":
        baseline_details = ["phase: baseline", "CPU-only local execution", "constrained egress"]
        if ctx.baseline_budget_min is not None:
            baseline_details.append(f"time_limit: {ctx.baseline_budget_min}m")
        if ctx.baseline_max_evals is not None:
            baseline_details.append(f"max_evals: {ctx.baseline_max_evals}")
        header = (
            f"Weave research environment for lab `{ctx.lab_id}` "
            f"({', '.join(baseline_details)})."
        )
    else:
        header = f"Weave research environment for lab `{ctx.lab_id}` (phase: {ctx.phase})."

    if use_host_paths:
        workspace_str = str(ctx.worktree_dir.expanduser().resolve())
        paths_lines = [
            "Paths:",
            f"- `{workspace_str}`: writable project repository.",
        ]
        if ctx.train_data_dir is not None:
            paths_lines.append(
                f"- `{ctx.train_data_dir.expanduser().resolve()}`: "
                "read-only training dataset and metadata."
            )
        if ctx.records_dir is not None:
            paths_lines.append(
                f"- `{ctx.records_dir.expanduser().resolve()}`: "
                "read-only evaluation receipts, anchors, and ledger."
            )
        if ctx.task_brief_path is not None:
            paths_lines.append(
                f"- `{ctx.task_brief_path.expanduser().resolve()}`: "
                "read-only task description, meters, and `predict.py` contract."
            )
        if ctx.compute_docs_dir is not None:
            docs_path = _resolve_host_compute_doc_path(ctx.compute_docs_dir)
            paths_lines.append(
                f"- `{docs_path}`: read-only compute connector manuals."
            )
        if ctx.val_inputs_dir is not None:
            paths_lines.append(
                f"- `{ctx.val_inputs_dir.expanduser().resolve()}`: "
                "read-only unlabeled validation inputs."
            )
        predict_ref = "predict.py"
        transcript_ref = str(
            ctx.worktree_dir.expanduser().resolve() / ".weave_agent" / "transcript.json"
        )
    else:
        paths_lines = [
            "Paths:",
            "- `/workspace`: writable project repository.",
            "- `/lab/data/train`: read-only training dataset and metadata.",
            "- `/lab/records`: read-only evaluation receipts, anchors, and ledger.",
            (
                "- `/lab/task/brief.md`: read-only task description, meters, "
                "and `predict.py` contract."
            ),
            "- `/lab/compute/README.md`: read-only compute connector manuals.",
        ]
        if ctx.val_inputs_dir is not None:
            paths_lines.append("- `/lab/data/val_inputs`: read-only unlabeled validation inputs.")
        predict_ref = "/workspace/predict.py"
        transcript_ref = "/workspace/.weave_agent/transcript.json"

    priors_ref = _resolve_priors_prompt_path(ctx.priors_dir, use_host_paths=use_host_paths)
    if priors_ref is not None:
        paths_lines.append(
            f"- `{priors_ref}`: optional read-only prior architectures from past labs "
            "for reference/inspiration."
        )
    teacher_ref = _resolve_teacher_manifest_prompt_path(
        ctx.train_data_dir, use_host_paths=use_host_paths
    )
    if teacher_ref is not None:
        paths_lines.append(
            f"- `{teacher_ref}` (and `teacher_targets.*`): optional training-split teacher "
            "ensemble mean & std predictions for distillation."
        )
    aug_refs = _resolve_augmented_teacher_manifest_prompt_paths(
        ctx.train_data_dir, use_host_paths=use_host_paths
    )
    if aug_refs:
        aug_label = (
            f"`{aug_refs[0]}`"
            if len(aug_refs) == 1
            else f"`{aug_refs[0]}` (+{len(aug_refs) - 1} more)"
        )
        paths_lines.append(
            f"- {aug_label} (paired `*_inputs.*`, `targets`): optional augmented teacher pool."
        )

    command_lines = [
        "Commands:",
        "- `weave exec [--backend local|local_gpu|slurm|colab|ssh] "
        "[--gpu A,B,C | --min-vram-gb N] "
        "[--acquire-timeout S] [--detach] -- <cmd>`: run jobs within policy bounds.",
        f"- `weave eval [--phase baseline|research] [--gpu A,B,C | --min-vram-gb N] "
        f"[--acquire-timeout S] [--checkpoint DIR]`: "
        f"grade `{predict_ref}` against sealed validation data.",
        '- `weave decide <keep|pivot|discard|stop> --rationale "..."`: '
        "record git checkpoints, rollbacks, or stop.",
        "- `weave status`: inspect remaining budgets and recorded metrics.",
    ]

    context_lines = ["Telemetry & context:"]
    if ctx.editable_transcript:
        context_lines.append(
            f"- `{transcript_ref}`: live message array (text and base64 "
            "image blocks); valid edits between turns are adopted, and invalid edits roll back."
        )
    context_lines.append(
        "- Each turn appends a `[weave]` footer reporting turns, tokens, API cost, compute, "
        "evals, and elapsed time."
    )

    closing = _CONTINUOUS_CLOSING if ctx.session_mode == "continuous" else _EPISODIC_CLOSING
    sections = [
        header,
        "\n".join(paths_lines),
        "\n".join(command_lines),
        "\n".join(context_lines),
    ]
    if ctx.extra_system_context and ctx.extra_system_context.strip():
        sections.append(ctx.extra_system_context.strip())
    sections.append(closing)
    return "\n\n".join(sections)


def _format_elapsed(seconds: float) -> str:
    total = max(0, round(seconds))
    if total < 60:
        return f"{total}s"
    if total < 3600:
        minutes, secs = divmod(total, 60)
        return f"{minutes}m{secs:02d}s"
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    return f"{hours}h{minutes:02d}m{secs:02d}s"


def format_meter_line(stats: MeterSnapshot) -> str:
    """Format a purely factual 2-line `[weave]` telemetry footer."""
    turn_str = f"{stats.turn}/{stats.max_turns}" if stats.max_turns is not None else f"{stats.turn}"
    ctx_str = (
        f"{stats.context_tokens}/{stats.context_window_tokens}"
        if stats.context_window_tokens is not None
        else f"{stats.context_tokens}"
    )
    compute_str = (
        f"{stats.compute_used:.2f}/{stats.compute_limit:.2f} {stats.budget_unit}"
        if stats.compute_limit > 0
        else f"{stats.compute_used:.2f} {stats.budget_unit}"
    )
    evals_label = "baseline_evals" if stats.phase == "baseline" else "val_evals"
    evals_str = (
        f"{stats.val_evals_used}/{stats.max_val_evals}"
        if stats.max_val_evals > 0
        else f"{stats.val_evals_used}"
    )
    elapsed_str = (
        f"{_format_elapsed(stats.elapsed_s)}/{_format_elapsed(stats.time_limit_s)}"
        if stats.time_limit_s is not None and stats.time_limit_s > 0
        else _format_elapsed(stats.elapsed_s)
    )

    if stats.best_score is not None and math.isfinite(stats.best_score):
        metric_label = stats.primary_metric or "score"
        best_str = f"{metric_label}={stats.best_score:.6g}"
    else:
        best_str = "none"

    worker_str = (
        f"{stats.backend}/{stats.gpu_shape}"
        if stats.backend and stats.gpu_shape
        else (stats.backend or "local")
    )

    line1 = (
        f"[weave] turn {turn_str} | ctx {ctx_str} | "
        f"in {stats.tokens_in} (cached {stats.tokens_cached}) out {stats.tokens_out} | "
        f"api ${stats.api_cost_usd:.4f}"
    )
    line2 = (
        f"[weave] compute {compute_str} | {evals_label} {evals_str} | "
        f"elapsed {elapsed_str} | best {best_str} | worker {worker_str}"
    )
    if stats.steering_note_count <= 0:
        return f"{line1}\n{line2}"
    notes_path = stats.steering_notes_path or "/lab/records/steering_notes.md"
    line3 = (
        f"[weave] operator steering note(s): {stats.steering_note_count} "
        f"(read-only: {notes_path})"
    )
    return f"{line1}\n{line2}\n{line3}"


_COORDINATOR_R0_CLOSING = "Reply without calling a tool once initial branches are created."
_COORDINATOR_REVIEW_CLOSING = (
    "Reply without calling a tool when this review pass is done; "
    "run `weave decide stop` to end the campaign."
)


def _budget_unit_suffix(ctx: AgentContext) -> str:
    if ctx.initial_meter is not None and ctx.initial_meter.budget_unit:
        return f" {ctx.initial_meter.budget_unit}"
    return ""


def _format_shared_findings_path(path: Path, *, use_host_paths: bool) -> str:
    if use_host_paths:
        return str(path.expanduser().resolve())
    return "/lab/shared_memory/findings.md"


def _format_verified_evidence_path(path: Path, *, use_host_paths: bool) -> str:
    if use_host_paths:
        return str(path.expanduser().resolve())
    return "/lab/shared_memory/verified_evidence.md"


def _format_branch_memory_path(branch_id: str, mem_dir: Path, *, use_host_paths: bool) -> str:
    if use_host_paths:
        return str(mem_dir.expanduser().resolve())
    posix = mem_dir.as_posix()
    if posix.startswith("/lab/"):
        return posix
    return f"/lab/branches/{branch_id}/memory"


def _format_branch_summary(branch: BranchRecord) -> str:
    details = [
        f"family={branch.architecture_family}",
        f"state={branch.state.value}",
        f"evals={branch.evals_used}",
        f"cost={branch.cumulative_cost:.2f}",
    ]
    if branch.best_eval_id is not None:
        details.append(f"best_eval=#{branch.best_eval_id}")
    if branch.model_tier:
        details.append(f"tier={branch.model_tier}")
    if branch.model_override:
        details.append(f"model={branch.model_override}")
    if branch.parent_branch_id:
        details.append(f"parent={branch.parent_branch_id}")
    if branch.secondary_parent_ids:
        details.append(f"secondary_parents={','.join(branch.secondary_parent_ids)}")
    if branch.pruned_round is not None:
        details.append(f"pruned_round={branch.pruned_round}")
    line = f"  - `{branch.branch_id}` ({branch.display_name}; {', '.join(details)})"
    if branch.hypothesis.strip():
        line += f": {branch.hypothesis.strip()}"
    if branch.prune_rationale and branch.prune_rationale.strip():
        line += f" [prune rationale: {branch.prune_rationale.strip()}]"
    return line


def build_coordinator_prompt(
    ctx: AgentContext,
    *,
    round_id: int,
    target_branches: int,
    max_parallel_branches: int,
    branches: Sequence[BranchRecord] = (),
    branch_specs: Sequence[str] = (),
    shared_findings_path: Path | None = None,
    verified_evidence_path: Path | None = None,
    branch_memory_dirs: Mapping[str, Path] | None = None,
    remaining_budget: float | None = None,
    remaining_evals: int | None = None,
    shared_eda_enabled: bool = True,
    portfolio_schedule: PortfolioSchedule | str = "sync",
    in_flight_branches: Sequence[str] = (),
    steering_notes: Sequence[SteeringNoteRecord] = (),
    branch_model_tiers: Mapping[str, str] | None = None,
    min_evals_before_prune: int = 0,
    include_user_prompt: bool = True,
    use_host_paths: bool = False,
) -> str:
    """Build a concise descriptive prompt for the multi-branch portfolio coordinator."""
    if round_id < 0:
        raise ValueError(f"round_id must be >= 0, got {round_id}")
    if target_branches < 1:
        raise ValueError(f"target_branches must be >= 1, got {target_branches}")
    if max_parallel_branches < 1:
        raise ValueError(f"max_parallel_branches must be >= 1, got {max_parallel_branches}")
    if isinstance(min_evals_before_prune, bool) or min_evals_before_prune < 0:
        raise ValueError(
            f"min_evals_before_prune must be >= 0, got {min_evals_before_prune!r}"
        )
    if remaining_budget is not None and not math.isfinite(remaining_budget):
        raise ValueError(f"remaining_budget must be finite, got {remaining_budget!r}")
    schedule_mode = (
        portfolio_schedule.value
        if isinstance(portfolio_schedule, PortfolioSchedule)
        else str(portfolio_schedule)
    ).strip().lower()
    if schedule_mode not in {"sync", "async"}:
        raise ValueError(
            f"portfolio_schedule must be 'sync' or 'async', got {portfolio_schedule!r}"
        )

    if round_id == 0:
        if shared_eda_enabled:
            header = (
                f"Weave portfolio coordinator for lab `{ctx.lab_id}` "
                f"(round 0: initial local CPU EDA and creation of {target_branches} "
                f"orthogonal architecture branches; max {max_parallel_branches} in parallel)."
            )
        else:
            header = (
                f"Weave portfolio coordinator for lab `{ctx.lab_id}` "
                f"(round 0 planning-only; local `exec` disabled: create {target_branches} "
                f"orthogonal architecture branches; max {max_parallel_branches} in parallel)."
            )
    elif schedule_mode == "async":
        header = (
            f"Weave portfolio coordinator for lab `{ctx.lab_id}` "
            f"(round {round_id} async review: review sealed results, prune underperformers, "
            "synthesize shared findings, optionally fork or hybridize, and allocate "
            f"freed slots or stop; target {target_branches} branches, "
            f"max {max_parallel_branches} in parallel)."
        )
    else:
        header = (
            f"Weave portfolio coordinator for lab `{ctx.lab_id}` "
            f"(round {round_id} review barrier: review sealed results, prune underperformers, "
            "synthesize shared findings, optionally fork or hybridize, and allocate "
            f"round {round_id + 1} or stop; target {target_branches} branches, "
            f"max {max_parallel_branches} in parallel)."
        )

    if use_host_paths:
        workspace_str = str(ctx.worktree_dir.expanduser().resolve())
        paths_lines = [
            "Paths:",
            f"- `{workspace_str}`: writable base project repository.",
        ]
        if ctx.train_data_dir is not None:
            paths_lines.append(
                f"- `{ctx.train_data_dir.expanduser().resolve()}`: "
                "read-only training dataset and metadata."
            )
        if ctx.records_dir is not None:
            paths_lines.append(
                f"- `{ctx.records_dir.expanduser().resolve()}`: "
                "read-only evaluation receipts, anchors, and ledger."
            )
        if ctx.task_brief_path is not None:
            paths_lines.append(
                f"- `{ctx.task_brief_path.expanduser().resolve()}`: "
                "read-only task description, meters, and `predict.py` contract."
            )
        if ctx.compute_docs_dir is not None:
            docs_path = _resolve_host_compute_doc_path(ctx.compute_docs_dir)
            paths_lines.append(f"- `{docs_path}`: read-only compute connector manuals.")
        if ctx.val_inputs_dir is not None:
            paths_lines.append(
                f"- `{ctx.val_inputs_dir.expanduser().resolve()}`: "
                "read-only unlabeled validation inputs."
            )
    else:
        paths_lines = [
            "Paths:",
            "- `/workspace`: writable base project repository.",
            "- `/lab/data/train`: read-only training dataset and metadata.",
            "- `/lab/records`: read-only evaluation receipts, anchors, and ledger.",
            (
                "- `/lab/task/brief.md`: read-only task description, meters, "
                "and `predict.py` contract."
            ),
            "- `/lab/compute/README.md`: read-only compute connector manuals.",
        ]
        if ctx.val_inputs_dir is not None:
            paths_lines.append("- `/lab/data/val_inputs`: read-only unlabeled validation inputs.")

    priors_ref = _resolve_priors_prompt_path(ctx.priors_dir, use_host_paths=use_host_paths)
    if priors_ref is not None:
        paths_lines.append(
            f"- `{priors_ref}`: optional read-only prior architectures from past labs "
            "for reference/inspiration."
        )
    teacher_ref = _resolve_teacher_manifest_prompt_path(
        ctx.train_data_dir, use_host_paths=use_host_paths
    )
    if teacher_ref is not None:
        paths_lines.append(
            f"- `{teacher_ref}` (and `teacher_targets.*`): optional training-split teacher "
            "ensemble mean & std predictions for distillation."
        )
    aug_refs = _resolve_augmented_teacher_manifest_prompt_paths(
        ctx.train_data_dir, use_host_paths=use_host_paths
    )
    if aug_refs:
        aug_label = (
            f"`{aug_refs[0]}`"
            if len(aug_refs) == 1
            else f"`{aug_refs[0]}` (+{len(aug_refs) - 1} more)"
        )
        paths_lines.append(
            f"- {aug_label} (paired `*_inputs.*`, `targets`): optional augmented teacher pool."
        )
    if shared_findings_path is not None:
        findings_ref = _format_shared_findings_path(
            shared_findings_path, use_host_paths=use_host_paths
        )
        paths_lines.append(
            f"- `{findings_ref}`: read-only shared findings brief "
            "(update via `weave portfolio write-shared-findings`)."
        )
    if verified_evidence_path is not None:
        evidence_ref = _format_verified_evidence_path(
            verified_evidence_path, use_host_paths=use_host_paths
        )
        paths_lines.append(
            f"- `{evidence_ref}`: read-only host-verified scores, CIs, commits, and diversity."
        )
    if branch_memory_dirs:
        for branch_id, mem_dir in branch_memory_dirs.items():
            mem_ref = _format_branch_memory_path(branch_id, mem_dir, use_host_paths=use_host_paths)
            paths_lines.append(f"- `{mem_ref}`: read-only `memory/` directory for `{branch_id}`.")

    command_lines = ["Commands:"]
    if round_id == 0 and shared_eda_enabled:
        command_lines.append(
            "- `weave exec --backend local -- <cmd>`: run quick local CPU EDA in the base repo."
        )
    command_lines.extend(
        [
            "- `weave portfolio create-branch --id ID --name NAME --family FAMILY "
            "--hypothesis TEXT --budget-cap CAP --eval-cap N "
            "[--parent-branch ID] [--parent-commit SHA] [--secondary-parents ID1,ID2] "
            "[--model-tier TIER] [--model MODEL] [--max-turns N] [--time-limit-s S] "
            "[--directives TEXT]`: "
            "create, fork, or multi-parent crossover a branch worktree.",
            "- `weave portfolio allocate-round --round R --branch ID "
            "--budget-cap CAP --eval-cap N [--max-turns N] [--time-limit-s S] "
            "[--directives TEXT]`: "
            "set branch caps for the next round.",
            '- `weave portfolio prune-branch --branch ID --rationale "..."`: '
            "prune a branch and release its leases.",
            "- `weave portfolio write-shared-findings --file PATH | --text TEXT`: "
            "publish read-only shared findings.",
            "- `weave portfolio status [--json]`: inspect branch states, scores, and allocations.",
            "- `weave status`: inspect remaining global budgets and recorded metrics.",
            '- `weave decide stop --rationale "..."`: end the campaign.',
        ]
    )

    portfolio_lines = [
        "Portfolio:",
        f"- Target branches: {target_branches} (max parallel: {max_parallel_branches}).",
    ]
    unit_suffix = _budget_unit_suffix(ctx)
    budget_parts: list[str] = []
    if remaining_budget is not None:
        budget_parts.append(f"budget={remaining_budget:.2f}{unit_suffix}")
    if remaining_evals is not None:
        budget_parts.append(f"val_evals={remaining_evals}")
    if budget_parts:
        portfolio_lines.append(f"- Remaining global limits: {', '.join(budget_parts)}.")
    if branch_model_tiers:
        cleaned_tiers = [
            (str(k).strip(), str(v).strip())
            for k, v in sorted(branch_model_tiers.items(), key=lambda kv: str(kv[0]))
            if str(k).strip() and str(v).strip()
        ]
        if cleaned_tiers:
            tiers_text = ", ".join(f"`{k}`=`{v}`" for k, v in cleaned_tiers)
            portfolio_lines.append(
                f"- Model tiers (`--model-tier` / `--model`): {tiers_text}."
            )
    if min_evals_before_prune > 0:
        portfolio_lines.append(
            f"- Prune guard: branches require at least {min_evals_before_prune} "
            "completed eval(s) before pruning (unless failed)."
        )
    if schedule_mode == "async":
        cleaned_in_flight = [b.strip() for b in in_flight_branches if b and b.strip()]
        in_flight_suffix = (
            f" In-flight branches: {', '.join(f'`{b}`' for b in cleaned_in_flight)}."
            if cleaned_in_flight
            else ""
        )
        portfolio_lines.append(
            "- Schedule: asynchronous slot-filling mode (in-flight sibling branches keep "
            "running while you fill freed slots: allocate a next slice, fork a new lineage, "
            "spawn a multi-parent crossover, prune stalled branches, or stop)."
            f"{in_flight_suffix}"
        )

    if round_id == 0:
        portfolio_lines.append(
            "- Branch design: nominate genuinely distinct architecture families "
            "grounded in observed data rather than unverified priors."
        )
    else:
        portfolio_lines.append(
            "- Shared findings separate verified/ablated deltas from unverified "
            "hypotheses; round directives preserve each surviving branch's distinct "
            "architecture family rather than cloning the current leader."
        )

    cleaned_specs = [spec.strip() for spec in branch_specs if spec and spec.strip()]
    if cleaned_specs:
        portfolio_lines.append("- Seeded branch specs:")
        for spec in cleaned_specs:
            portfolio_lines.append(f"  - {spec}")

    if branches:
        portfolio_lines.append("- Branches:")
        for branch in branches:
            portfolio_lines.append(_format_branch_summary(branch))

    closing = _COORDINATOR_R0_CLOSING if round_id == 0 else _COORDINATOR_REVIEW_CLOSING
    sections = [
        header,
        "\n".join(paths_lines),
        "\n".join(command_lines),
        "\n".join(portfolio_lines),
    ]
    if ctx.extra_system_context and ctx.extra_system_context.strip():
        sections.append(ctx.extra_system_context.strip())
    if include_user_prompt and ctx.user_prompt and ctx.user_prompt.strip():
        sections.append(ctx.user_prompt.strip())
    if steering_notes:
        note_lines = ["Operator steering notes (audited):"]
        for note in steering_notes:
            nid = f"#{note.note_id}" if note.note_id is not None else "#?"
            ts = note.created_at.isoformat()
            meta = [ts]
            if note.author and note.author != "operator":
                meta.append(f"author={note.author}")
            if note.target_branch:
                meta.append(f"branch={note.target_branch}")
            note_lines.append(f"- [{nid}] ({', '.join(meta)}): {note.message.strip()}")
        sections.append("\n".join(note_lines))
    sections.append(closing)
    return "\n\n".join(sections)


def build_branch_prompt(
    ctx: AgentContext,
    *,
    branch: BranchRecord,
    allocation: RoundAllocation,
    shared_findings_path: Path | None = None,
    verified_evidence_path: Path | None = None,
    use_host_paths: bool = False,
) -> str:
    """Build a branch researcher prompt extending `build_runtime_prompt` with branch scope."""
    if allocation.branch_id != branch.branch_id:
        raise ValueError(
            f"RoundAllocation branch_id {allocation.branch_id!r} does not match "
            f"BranchRecord branch_id {branch.branch_id!r}"
        )

    base_prompt = build_runtime_prompt(ctx, use_host_paths=use_host_paths)
    scope_lines = [
        "Portfolio branch scope:",
        f"- Branch: `{branch.branch_id}` ({branch.display_name}); "
        f"architecture family: `{branch.architecture_family}`.",
    ]
    if branch.hypothesis.strip():
        scope_lines.append(f"- Hypothesis: {branch.hypothesis.strip()}")
    if branch.parent_branch_id:
        parent_ref = f"`{branch.parent_branch_id}`"
        if branch.parent_commit:
            parent_ref += f" @ `{branch.parent_commit[:12]}`"
        scope_lines.append(f"- Forked from: {parent_ref}.")

    ordered_secondary: list[str] = []
    for pid in branch.secondary_parent_ids:
        cleaned_pid = pid.strip()
        if cleaned_pid and cleaned_pid not in ordered_secondary:
            ordered_secondary.append(cleaned_pid)
    for pid in sorted(ctx.parent_code_dirs):
        cleaned_pid = pid.strip()
        if cleaned_pid and cleaned_pid not in ordered_secondary:
            ordered_secondary.append(cleaned_pid)
    if ordered_secondary:
        parent_entries: list[str] = []
        for pid in ordered_secondary:
            sec_commit = branch.secondary_parent_commits.get(pid)
            label = f"`{pid}`"
            if sec_commit:
                label += f" @ `{sec_commit[:12]}`"
            pdir = ctx.parent_code_dirs.get(pid)
            if use_host_paths:
                if pdir is not None and not os.path.islink(pdir.expanduser()):
                    parent_entries.append(f"{label} at `{pdir.expanduser().resolve()}`")
                else:
                    parent_entries.append(label)
            else:
                parent_entries.append(f"{label} at `/lab/parents/{pid}/`")
        scope_lines.append(
            f"- Secondary crossover parent(s): {', '.join(parent_entries)} "
            "(mounted read-only for side-by-side comparison and architectural crossover)."
        )

    unit_suffix = _budget_unit_suffix(ctx)
    limit_parts = [
        f"budget_cap={allocation.budget_cap:.2f}{unit_suffix}",
        f"eval_cap={allocation.eval_cap}",
    ]
    if allocation.max_turns is not None:
        limit_parts.append(f"max_turns={allocation.max_turns}")
    if allocation.time_limit_s is not None:
        limit_parts.append(f"time_limit_s={allocation.time_limit_s:g}s")
    scope_lines.append(f"- Round {allocation.round_id} limits: {', '.join(limit_parts)}.")
    if allocation.directives.strip():
        scope_lines.append(f"- Round directives: {allocation.directives.strip()}")
    if shared_findings_path is not None:
        findings_ref = _format_shared_findings_path(
            shared_findings_path, use_host_paths=use_host_paths
        )
        scope_lines.append(
            f"- Shared findings (read-only): `{findings_ref}` "
            "(treat entries as hypotheses to test locally within your own "
            "architecture family rather than cloning sibling designs)."
        )
    if verified_evidence_path is not None:
        evidence_ref = _format_verified_evidence_path(
            verified_evidence_path, use_host_paths=use_host_paths
        )
        scope_lines.append(f"- Verified evidence (read-only): `{evidence_ref}`.")

    scope_block = "\n".join(scope_lines)
    closing = _CONTINUOUS_CLOSING if ctx.session_mode == "continuous" else _EPISODIC_CLOSING
    suffix = f"\n\n{closing}"
    if base_prompt.endswith(suffix):
        prefix = base_prompt[: -len(suffix)]
        return f"{prefix}\n\n{scope_block}{suffix}"
    return f"{base_prompt}\n\n{scope_block}"


__all__ = [
    "build_branch_prompt",
    "build_coordinator_prompt",
    "build_runtime_prompt",
    "format_meter_line",
]
