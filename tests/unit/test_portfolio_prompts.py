"""Unit tests for FreeHand multi-branch portfolio coordinator and branch prompts."""

from __future__ import annotations

import ast
import math
from pathlib import Path

import pytest

import weave.agents.prompt as prompt_module
from weave.agents.base import AgentContext, MeterSnapshot
from weave.agents.cli_harnesses import (
    AgyAdapter,
    ClaudeCodeAdapter,
    CodexAdapter,
    _build_cli_prompt,
)
from weave.agents.prompt import (
    build_branch_prompt,
    build_coordinator_prompt,
    build_runtime_prompt,
)
from weave.types import BranchRecord, BranchState, RoundAllocation


def _make_context(
    tmp_path: Path,
    *,
    session_mode: str = "continuous",
    phase: str = "research",
    editable_transcript: bool = True,
    user_prompt: str | None = None,
    extra_system_context: str | None = None,
    include_val_inputs: bool = False,
    budget_unit: str | None = None,
) -> tuple[AgentContext, dict[str, Path]]:
    worktree = tmp_path / "worktree"
    host_state = tmp_path / "host_state"
    train_data = tmp_path / "train_data"
    records = tmp_path / "records"
    task_dir = tmp_path / "task"
    compute_docs = tmp_path / "compute_docs"
    val_inputs = tmp_path / "val_inputs"
    shared_memory = tmp_path / "shared_memory"
    for directory in (
        worktree,
        host_state,
        train_data,
        records,
        task_dir,
        compute_docs,
        val_inputs,
        shared_memory,
    ):
        directory.mkdir(parents=True, exist_ok=True)

    task_brief = task_dir / "brief.md"
    task_brief.write_text("# Task Brief\n", encoding="utf-8")
    (compute_docs / "README.md").write_text("# Compute Docs\n", encoding="utf-8")
    shared_findings = shared_memory / "findings.md"
    shared_findings.write_text("# Shared Findings\n", encoding="utf-8")

    initial_meter = MeterSnapshot(budget_unit=budget_unit) if budget_unit is not None else None
    ctx = AgentContext(
        lab_id="portfolio-lab",
        session_mode="continuous" if session_mode == "continuous" else "episodic",
        phase="baseline" if phase == "baseline" else "research",
        worktree_dir=worktree,
        host_state_dir=host_state,
        train_data_dir=train_data,
        records_dir=records,
        task_brief_path=task_brief,
        compute_docs_dir=compute_docs,
        val_inputs_dir=val_inputs if include_val_inputs else None,
        editable_transcript=editable_transcript,
        user_prompt=user_prompt,
        extra_system_context=extra_system_context,
        initial_meter=initial_meter,
    )
    paths = {
        "worktree": worktree,
        "host_state": host_state,
        "train_data": train_data,
        "records": records,
        "task_brief": task_brief,
        "compute_docs": compute_docs,
        "val_inputs": val_inputs,
        "shared_findings": shared_findings,
    }
    return ctx, paths


def _make_branch(
    branch_id: str = "b1_dilated",
    *,
    display_name: str = "Dilated CNN",
    architecture_family: str = "dilated_conv",
    hypothesis: str = "Multi-scale dilated convolutions capture long-range motif grammar.",
    state: BranchState = BranchState.ACTIVE,
    parent_branch_id: str | None = None,
    parent_commit: str | None = None,
    best_eval_id: int | None = None,
    created_round: int = 1,
    pruned_round: int | None = None,
    prune_rationale: str | None = None,
    cumulative_cost: float = 0.0,
    evals_used: int = 0,
) -> BranchRecord:
    return BranchRecord(
        branch_id=branch_id,
        lab_id="portfolio-lab",
        display_name=display_name,
        architecture_family=architecture_family,
        hypothesis=hypothesis,
        state=state,
        parent_branch_id=parent_branch_id,
        parent_commit=parent_commit,
        best_eval_id=best_eval_id,
        created_round=created_round,
        pruned_round=pruned_round,
        prune_rationale=prune_rationale,
        cumulative_cost=cumulative_cost,
        evals_used=evals_used,
    )


def _assert_freehand_hygiene(prompt: str) -> None:
    lowered = prompt.lower()
    assert "<system-reminder>" not in lowered
    assert "</system-reminder>" not in lowered
    assert "system-reminder" not in lowered
    assert "checklist" not in lowered
    assert "step 1" not in lowered


def test_build_runtime_prompt_remains_unchanged_and_under_word_limit(tmp_path: Path) -> None:
    ctx, paths = _make_context(
        tmp_path,
        session_mode="continuous",
        phase="research",
        editable_transcript=True,
        user_prompt="Should not appear in runtime prompt directly.",
    )
    container_prompt = build_runtime_prompt(ctx)
    assert len(container_prompt.split()) <= 220
    _assert_freehand_hygiene(container_prompt)
    assert "Portfolio branch scope:" not in container_prompt
    assert "weave portfolio" not in container_prompt
    assert "Should not appear in runtime prompt directly." not in container_prompt
    assert "/lab/data/train" in container_prompt
    assert "/lab/records" in container_prompt
    assert "/lab/task/brief.md" in container_prompt
    assert "/lab/compute/README.md" in container_prompt
    assert "/workspace/.weave_agent/transcript.json" in container_prompt
    assert container_prompt.rstrip().endswith(
        "Reply without calling a tool when done to end the campaign."
    )

    host_prompt = build_runtime_prompt(ctx, use_host_paths=True)
    assert len(host_prompt.split()) <= 220
    assert str(paths["worktree"].resolve()) in host_prompt
    assert "/workspace" not in host_prompt


def test_coordinator_prompt_round_zero_without_and_with_branch_specs(tmp_path: Path) -> None:
    ctx, paths = _make_context(
        tmp_path,
        user_prompt="Prioritize biologically interpretable architectures.",
        budget_unit="ccu",
    )

    prompt_no_specs = build_coordinator_prompt(
        ctx,
        round_id=0,
        target_branches=3,
        max_parallel_branches=2,
        shared_findings_path=paths["shared_findings"],
        remaining_budget=150.0,
        remaining_evals=24,
        use_host_paths=False,
    )
    _assert_freehand_hygiene(prompt_no_specs)
    assert len(prompt_no_specs.split()) <= 300
    for token in (
        "portfolio-lab",
        "round 0",
        "3",
        "2",
        "/workspace",
        "/lab/data/train",
        "/lab/records",
        "/lab/task/brief.md",
        "/lab/compute/README.md",
        "/lab/shared_memory/findings.md",
        "weave exec --backend local",
        "weave portfolio create-branch",
        "weave portfolio allocate-round",
        "weave portfolio prune-branch",
        "weave portfolio write-shared-findings",
        "weave portfolio status",
        "weave status",
        "weave decide stop",
        "150.00 ccu",
        "24",
        "Prioritize biologically interpretable architectures.",
    ):
        assert token in prompt_no_specs
    assert str(paths["worktree"].resolve()) not in prompt_no_specs
    assert str(paths["shared_findings"].resolve()) not in prompt_no_specs
    assert "Seeded branch specs:" not in prompt_no_specs

    prompt_with_specs = build_coordinator_prompt(
        ctx,
        round_id=0,
        target_branches=3,
        max_parallel_branches=2,
        branch_specs=[
            "dilated_cnn: multi-scale dilated residual CNN",
            "   ",
            "borzoi_unet: residual U-Net with attention bottleneck",
        ],
        use_host_paths=True,
    )
    _assert_freehand_hygiene(prompt_with_specs)
    assert "Seeded branch specs:" in prompt_with_specs
    assert "dilated_cnn: multi-scale dilated residual CNN" in prompt_with_specs
    assert "borzoi_unet: residual U-Net with attention bottleneck" in prompt_with_specs
    assert str(paths["worktree"].resolve()) in prompt_with_specs
    assert str(paths["train_data"].resolve()) in prompt_with_specs
    assert str(paths["records"].resolve()) in prompt_with_specs
    assert str(paths["task_brief"].resolve()) in prompt_with_specs
    assert str((paths["compute_docs"] / "README.md").resolve()) in prompt_with_specs
    assert "/lab/data/train" not in prompt_with_specs
    assert "/workspace" not in prompt_with_specs


def test_coordinator_prompt_review_barrier_round_one_and_paths(tmp_path: Path) -> None:
    ctx, paths = _make_context(
        tmp_path,
        user_prompt="Keep at least two diverse families alive into round 2.",
        extra_system_context="Primary metric is higher-is-better Pearson r.",
        include_val_inputs=True,
    )
    b1_mem = tmp_path / "branches" / "b1_dilated" / "worktree" / "memory"
    b2_mem = tmp_path / "branches" / "b2_unet" / "worktree" / "memory"
    b1_mem.mkdir(parents=True)
    b2_mem.mkdir(parents=True)

    branches = [
        _make_branch(
            "b1_dilated",
            display_name="Dilated CNN",
            architecture_family="dilated_conv",
            hypothesis="Wide receptive field via exponential dilations.",
            state=BranchState.ROUND_COMPLETE,
            best_eval_id=2,
            cumulative_cost=18.5,
            evals_used=2,
        ),
        _make_branch(
            "b2_unet",
            display_name="Residual U-Net",
            architecture_family="unet",
            hypothesis="Multi-resolution encoder-decoder with skip connections.",
            state=BranchState.PRUNED,
            parent_branch_id="b0_seed",
            best_eval_id=3,
            pruned_round=1,
            prune_rationale="Overfit severely on holdout fold.",
            cumulative_cost=12.0,
            evals_used=1,
        ),
    ]
    mem_dirs = {"b1_dilated": b1_mem, "b2_unet": b2_mem}

    container_prompt = build_coordinator_prompt(
        ctx,
        round_id=1,
        target_branches=3,
        max_parallel_branches=2,
        branches=branches,
        shared_findings_path=paths["shared_findings"],
        branch_memory_dirs=mem_dirs,
        remaining_budget=85.25,
        remaining_evals=14,
        use_host_paths=False,
    )
    _assert_freehand_hygiene(container_prompt)
    assert "weave exec --backend local" not in container_prompt
    for token in (
        "round 1 review barrier",
        "round 2",
        "/lab/data/val_inputs",
        "/lab/shared_memory/findings.md",
        "/lab/branches/b1_dilated/memory",
        "/lab/branches/b2_unet/memory",
        "weave portfolio prune-branch",
        "weave portfolio allocate-round",
        "weave portfolio write-shared-findings",
        "weave portfolio create-branch",
        "weave portfolio status",
        "weave status",
        "weave decide stop",
        "b1_dilated",
        "Dilated CNN",
        "dilated_conv",
        "best_eval=#2",
        "18.50",
        "b2_unet",
        "Residual U-Net",
        "state=pruned",
        "parent=b0_seed",
        "pruned_round=1",
        "Overfit severely on holdout fold.",
        "85.25",
        "14",
        "Primary metric is higher-is-better Pearson r.",
        "Keep at least two diverse families alive into round 2.",
    ):
        assert token in container_prompt
    assert str(b1_mem.resolve()) not in container_prompt
    assert str(paths["shared_findings"].resolve()) not in container_prompt

    host_prompt = build_coordinator_prompt(
        ctx,
        round_id=2,
        target_branches=3,
        max_parallel_branches=2,
        branches=branches,
        shared_findings_path=paths["shared_findings"],
        branch_memory_dirs=mem_dirs,
        remaining_budget=40.0,
        remaining_evals=6,
        use_host_paths=True,
    )
    _assert_freehand_hygiene(host_prompt)
    assert "round 2 review barrier" in host_prompt
    assert "round 3" in host_prompt
    assert str(paths["shared_findings"].resolve()) in host_prompt
    assert str(b1_mem.resolve()) in host_prompt
    assert str(b2_mem.resolve()) in host_prompt
    assert str(paths["val_inputs"].resolve()) in host_prompt
    assert "/lab/shared_memory/findings.md" not in host_prompt
    assert "/lab/branches/" not in host_prompt


def test_coordinator_prompt_preserves_explicit_container_branch_memory_path(
    tmp_path: Path,
) -> None:
    ctx, _ = _make_context(tmp_path)
    prompt = build_coordinator_prompt(
        ctx,
        round_id=1,
        target_branches=2,
        max_parallel_branches=1,
        branch_memory_dirs={"b1": Path("/lab/custom/b1/memory")},
        use_host_paths=False,
    )
    assert "/lab/custom/b1/memory" in prompt


def test_coordinator_prompt_validates_invalid_arguments(tmp_path: Path) -> None:
    ctx, _ = _make_context(tmp_path)
    with pytest.raises(ValueError, match="round_id"):
        build_coordinator_prompt(ctx, round_id=-1, target_branches=2, max_parallel_branches=1)
    with pytest.raises(ValueError, match="target_branches"):
        build_coordinator_prompt(ctx, round_id=0, target_branches=0, max_parallel_branches=1)
    with pytest.raises(ValueError, match="max_parallel_branches"):
        build_coordinator_prompt(ctx, round_id=0, target_branches=2, max_parallel_branches=0)
    with pytest.raises(ValueError, match="remaining_budget"):
        build_coordinator_prompt(
            ctx,
            round_id=1,
            target_branches=2,
            max_parallel_branches=1,
            remaining_budget=math.nan,
        )


def test_branch_prompt_container_and_host_paths_with_and_without_optional_fields(
    tmp_path: Path,
) -> None:
    ctx, paths = _make_context(
        tmp_path,
        session_mode="continuous",
        editable_transcript=True,
        budget_unit="ccu",
    )
    branch = _make_branch(
        "b2_unet_hybrid",
        display_name="Borzoi U-Net Hybrid",
        architecture_family="unet_ssm",
        hypothesis="Combine dilated stem with U-Net skip connections and SSM bottleneck.",
        parent_branch_id="b1_dilated",
        parent_commit="abcdef1234567890",
    )
    allocation = RoundAllocation(
        round_id=2,
        branch_id="b2_unet_hybrid",
        budget_cap=25.5,
        eval_cap=3,
        directives="Apply strand-aware calibration discovered in round 1.",
    )

    container_prompt = build_branch_prompt(
        ctx,
        branch=branch,
        allocation=allocation,
        shared_findings_path=paths["shared_findings"],
        use_host_paths=False,
    )
    _assert_freehand_hygiene(container_prompt)
    for token in (
        "Portfolio branch scope:",
        "b2_unet_hybrid",
        "Borzoi U-Net Hybrid",
        "unet_ssm",
        "Combine dilated stem with U-Net skip connections and SSM bottleneck.",
        "b1_dilated",
        "abcdef123456",
        "Round 2 limits:",
        "budget_cap=25.50 ccu",
        "eval_cap=3",
        "Apply strand-aware calibration discovered in round 1.",
        "/lab/shared_memory/findings.md",
        "/lab/data/train",
        "/workspace/.weave_agent/transcript.json",
        "weave exec",
        "weave eval",
        "weave decide",
    ):
        assert token in container_prompt
    assert str(paths["shared_findings"].resolve()) not in container_prompt
    assert container_prompt.rstrip().endswith(
        "Reply without calling a tool when done to end the campaign."
    )

    host_prompt = build_branch_prompt(
        ctx,
        branch=branch,
        allocation=allocation,
        shared_findings_path=paths["shared_findings"],
        use_host_paths=True,
    )
    _assert_freehand_hygiene(host_prompt)
    assert str(paths["shared_findings"].resolve()) in host_prompt
    assert str(paths["worktree"].resolve()) in host_prompt
    assert "/lab/shared_memory/findings.md" not in host_prompt
    assert "/workspace" not in host_prompt

    minimal_branch = _make_branch(
        "b1_base",
        display_name="Base CNN",
        architecture_family="cnn",
        hypothesis="",
        parent_branch_id=None,
    )
    minimal_alloc = RoundAllocation(
        round_id=1,
        branch_id="b1_base",
        budget_cap=10.0,
        eval_cap=2,
        directives="",
    )
    minimal_prompt = build_branch_prompt(
        ctx,
        branch=minimal_branch,
        allocation=minimal_alloc,
        shared_findings_path=None,
        use_host_paths=False,
    )
    assert "Portfolio branch scope:" in minimal_prompt
    assert "b1_base" in minimal_prompt
    assert "Forked from:" not in minimal_prompt
    assert "Hypothesis:" not in minimal_prompt
    assert "Round directives:" not in minimal_prompt
    assert "Shared findings" not in minimal_prompt
    assert "/lab/shared_memory/findings.md" not in minimal_prompt


def test_branch_prompt_rejects_mismatched_allocation_branch_id(tmp_path: Path) -> None:
    ctx, _ = _make_context(tmp_path)
    branch = _make_branch("b1_dilated")
    mismatched_alloc = RoundAllocation(
        round_id=1,
        branch_id="b2_unet",
        budget_cap=10.0,
        eval_cap=2,
    )
    with pytest.raises(ValueError, match="does not match"):
        build_branch_prompt(ctx, branch=branch, allocation=mismatched_alloc)


def test_branch_prompt_episodic_mode_preserves_extra_context_and_closing(tmp_path: Path) -> None:
    ctx, paths = _make_context(
        tmp_path,
        session_mode="episodic",
        editable_transcript=False,
        extra_system_context="Use float32 checkpoints for reproducibility.",
    )
    branch = _make_branch("b1_dilated", hypothesis="Dilated conv stack")
    alloc = RoundAllocation(
        round_id=1,
        branch_id="b1_dilated",
        budget_cap=15.0,
        eval_cap=2,
        directives="Run fast sanity fold first.",
    )
    prompt = build_branch_prompt(
        ctx,
        branch=branch,
        allocation=alloc,
        shared_findings_path=paths["shared_findings"],
        use_host_paths=False,
    )
    _assert_freehand_hygiene(prompt)
    assert "Use float32 checkpoints for reproducibility." in prompt
    assert "Portfolio branch scope:" in prompt
    assert prompt.index("Use float32 checkpoints for reproducibility.") < prompt.index(
        "Portfolio branch scope:"
    )
    assert prompt.rstrip().endswith(
        "Reply without calling a tool when this cycle is done; "
        "run `weave decide stop` when the campaign is complete."
    )


def test_coordinator_prompt_handles_partial_zero_and_missing_limits_and_optional_paths(
    tmp_path: Path,
) -> None:
    ctx, _ = _make_context(tmp_path)

    only_budget = build_coordinator_prompt(
        ctx,
        round_id=1,
        target_branches=2,
        max_parallel_branches=1,
        remaining_budget=0.0,
        remaining_evals=None,
    )
    assert "budget=0.00" in only_budget
    assert "val_evals=" not in only_budget

    only_evals = build_coordinator_prompt(
        ctx,
        round_id=1,
        target_branches=2,
        max_parallel_branches=1,
        remaining_budget=None,
        remaining_evals=0,
    )
    assert "val_evals=0" in only_evals
    assert "budget=" not in only_evals

    neither = build_coordinator_prompt(
        ctx,
        round_id=0,
        target_branches=2,
        max_parallel_branches=2,
        remaining_budget=None,
        remaining_evals=None,
    )
    assert "Remaining global limits:" not in neither

    sparse_ctx = AgentContext(
        lab_id="sparse-lab",
        session_mode="episodic",
        worktree_dir=tmp_path / "sparse_wt",
        host_state_dir=tmp_path / "sparse_state",
    )
    sparse_prompt = build_coordinator_prompt(
        sparse_ctx,
        round_id=0,
        target_branches=2,
        max_parallel_branches=1,
        use_host_paths=True,
    )
    assert str((tmp_path / "sparse_wt").resolve()) in sparse_prompt
    assert "/workspace" not in sparse_prompt


def test_prompt_module_exports_and_imports_only_weave_types_and_agents_base() -> None:
    assert set(prompt_module.__all__) == {
        "build_branch_prompt",
        "build_coordinator_prompt",
        "build_runtime_prompt",
        "format_meter_line",
    }
    prompt_path = Path(__file__).resolve().parents[2] / "src" / "weave" / "agents" / "prompt.py"
    tree = ast.parse(prompt_path.read_text(encoding="utf-8"), filename=str(prompt_path))
    internal_modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "weave" or alias.name.startswith("weave."):
                    internal_modules.add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if mod == "weave" or mod.startswith("weave."):
                internal_modules.add(mod)
    assert internal_modules == {"weave.agents.base", "weave.types"}


def test_coordinator_prompt_shared_eda_disabled_omits_local_exec_and_notes_planning_only(
    tmp_path: Path,
) -> None:
    ctx, paths = _make_context(
        tmp_path,
        user_prompt="Keep architecture families orthogonal.",
        budget_unit="ccu",
    )

    disabled_prompt = build_coordinator_prompt(
        ctx,
        round_id=0,
        target_branches=3,
        max_parallel_branches=2,
        shared_findings_path=paths["shared_findings"],
        remaining_budget=100.0,
        remaining_evals=12,
        shared_eda_enabled=False,
        use_host_paths=False,
    )
    _assert_freehand_hygiene(disabled_prompt)
    assert len(disabled_prompt.split()) <= 300
    assert "weave exec --backend local" not in disabled_prompt
    assert "weave exec" not in disabled_prompt
    assert "initial local CPU EDA" not in disabled_prompt
    assert "planning-only" in disabled_prompt.lower()
    assert "disabled" in disabled_prompt.lower()
    assert "weave portfolio create-branch" in disabled_prompt
    assert "weave portfolio allocate-round" in disabled_prompt
    assert "weave eval" not in disabled_prompt

    enabled_prompt = build_coordinator_prompt(
        ctx,
        round_id=0,
        target_branches=3,
        max_parallel_branches=2,
        shared_eda_enabled=True,
    )
    assert "weave exec --backend local -- <cmd>" in enabled_prompt

    review_prompt = build_coordinator_prompt(
        ctx,
        round_id=1,
        target_branches=3,
        max_parallel_branches=2,
        shared_eda_enabled=True,
    )
    assert "weave exec --backend local" not in review_prompt


def test_coordinator_prompt_include_user_prompt_flag(tmp_path: Path) -> None:
    ctx, _ = _make_context(tmp_path, user_prompt="Focus on compact dilated CNNs.")

    with_user = build_coordinator_prompt(
        ctx,
        round_id=0,
        target_branches=2,
        max_parallel_branches=2,
    )
    assert "Focus on compact dilated CNNs." in with_user

    without_user = build_coordinator_prompt(
        ctx,
        round_id=0,
        target_branches=2,
        max_parallel_branches=2,
        include_user_prompt=False,
    )
    assert "Focus on compact dilated CNNs." not in without_user


def test_cli_harnesses_use_system_prompt_override_without_double_wrapping(tmp_path: Path) -> None:
    ctx, paths = _make_context(
        tmp_path,
        session_mode="episodic",
        editable_transcript=False,
        user_prompt="Prioritize biologically interpretable architectures.",
        budget_unit="ccu",
    )

    # 1. Coordinator override: must NOT wrap with build_runtime_prompt or prepend `weave eval`,
    #    and must NOT duplicate `ctx.user_prompt` when already embedded in coordinator prompt.
    coord_prompt = build_coordinator_prompt(
        ctx,
        round_id=0,
        target_branches=3,
        max_parallel_branches=2,
        shared_findings_path=paths["shared_findings"],
        shared_eda_enabled=False,
        use_host_paths=True,
    )
    ctx.system_prompt_override = coord_prompt
    cli_coord_prompt = _build_cli_prompt(ctx, editable_transcript=False, use_host_paths=True)
    assert cli_coord_prompt.count("Weave portfolio coordinator") == 1
    assert "Weave research environment for lab" not in cli_coord_prompt
    assert "weave eval" not in cli_coord_prompt
    assert "weave exec --backend local" not in cli_coord_prompt
    assert cli_coord_prompt.count("Prioritize biologically interpretable architectures.") == 1
    assert "[weave] turn " in cli_coord_prompt

    # Verify Agy, Claude, and Codex adapters all emit the override cleanly without `weave eval`.
    for adapter, prompt_arg in (
        (AgyAdapter(), "-p"),
        (ClaudeCodeAdapter(), "-p"),
        (CodexAdapter(), None),
    ):
        cmd = adapter.build_command(ctx)
        rendered = cmd[cmd.index(prompt_arg) + 1] if prompt_arg is not None else cmd[-1]
        assert rendered.startswith("Weave portfolio coordinator")
        assert "weave eval" not in rendered
        assert rendered.count("Prioritize biologically interpretable architectures.") == 1

    # When coordinator prompt is built with include_user_prompt=False, CLI prompt still appends
    # ctx.user_prompt exactly once before the telemetry footer.
    ctx.system_prompt_override = build_coordinator_prompt(
        ctx,
        round_id=0,
        target_branches=3,
        max_parallel_branches=2,
        include_user_prompt=False,
        use_host_paths=True,
    )
    cli_coord_split = _build_cli_prompt(ctx, editable_transcript=False, use_host_paths=True)
    assert cli_coord_split.count("Prioritize biologically interpretable architectures.") == 1

    # 2. Branch override: `build_branch_prompt` composes `build_runtime_prompt` + branch scope
    #    ONCE; passing it via `system_prompt_override` must never double-wrap it.
    branch = _make_branch("b1_dilated", display_name="Dilated CNN")
    alloc = RoundAllocation(
        round_id=1,
        branch_id="b1_dilated",
        budget_cap=20.0,
        eval_cap=3,
        directives="Test exponential dilations.",
    )
    ctx.system_prompt_override = build_branch_prompt(
        ctx,
        branch=branch,
        allocation=alloc,
        shared_findings_path=paths["shared_findings"],
        use_host_paths=True,
    )
    cli_branch_prompt = _build_cli_prompt(ctx, editable_transcript=False, use_host_paths=True)
    assert cli_branch_prompt.count("Weave research environment for lab") == 1
    assert cli_branch_prompt.count("Portfolio branch scope:") == 1
    assert cli_branch_prompt.count("Prioritize biologically interpretable architectures.") == 1

    # 3. Whitespace-only override falls back cleanly to `build_runtime_prompt`.
    ctx.system_prompt_override = "   \n  "
    cli_fallback = _build_cli_prompt(ctx, editable_transcript=False, use_host_paths=True)
    assert cli_fallback.count("Weave research environment for lab") == 1
    assert "Portfolio branch scope:" not in cli_fallback


def test_portfolio_prompts_include_anti_echo_chamber_and_orthogonality_guidance(
    tmp_path: Path,
) -> None:
    ctx, paths = _make_context(tmp_path)

    r0_prompt = build_coordinator_prompt(
        ctx,
        round_id=0,
        target_branches=3,
        max_parallel_branches=2,
        shared_findings_path=paths["shared_findings"],
    )
    _assert_freehand_hygiene(r0_prompt)
    assert len(r0_prompt.split()) <= 300
    assert "genuinely distinct architecture families" in r0_prompt
    assert "observed data" in r0_prompt

    r1_prompt = build_coordinator_prompt(
        ctx,
        round_id=1,
        target_branches=3,
        max_parallel_branches=2,
        shared_findings_path=paths["shared_findings"],
    )
    _assert_freehand_hygiene(r1_prompt)
    assert "verified/ablated deltas" in r1_prompt
    assert "unverified hypotheses" in r1_prompt
    assert "distinct architecture family" in r1_prompt

    branch = _make_branch("b1_dilated", display_name="Dilated CNN")
    alloc = RoundAllocation(
        round_id=2,
        branch_id="b1_dilated",
        budget_cap=10.0,
        eval_cap=2,
    )
    branch_prompt = build_branch_prompt(
        ctx,
        branch=branch,
        allocation=alloc,
        shared_findings_path=paths["shared_findings"],
    )
    _assert_freehand_hygiene(branch_prompt)
    assert "treat entries as hypotheses to test locally" in branch_prompt
    assert "rather than cloning sibling designs" in branch_prompt

