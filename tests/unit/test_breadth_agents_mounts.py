"""Unit tests for breadth agent context, Zone 2 mounts, Tier B permissions, and prompts.

Covers Additions 2 (distillation teacher manifest), 3 (multi-parent crossover),
4 (asynchronous slot-filling portfolio schedule), and 5 (opt-in local prior catalog).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from weave.agents.base import (
    AgentContext,
    MeterSnapshot,
    build_zone2_mounts,
    build_zone2_sandbox_spec,
)
from weave.agents.cli_harnesses import (
    AgyAdapter,
    ClaudeCodeAdapter,
    CodexAdapter,
    _build_agy_settings_json,
    _build_claude_settings_json,
    _collect_readable_lab_dirs,
    _infer_zone1_lab_home,
)
from weave.agents.prompt import (
    build_branch_prompt,
    build_coordinator_prompt,
    build_runtime_prompt,
)
from weave.paths import PathContainmentError, SymlinkViolationError
from weave.sandbox import BwrapSandbox
from weave.types import (
    BranchRecord,
    BranchState,
    PortfolioSchedule,
    RoundAllocation,
)


def _assert_freehand_hygiene(prompt: str) -> None:
    lowered = prompt.lower()
    assert "<system-reminder>" not in lowered
    assert "</system-reminder>" not in lowered
    assert "system-reminder" not in lowered
    assert "checklist" not in lowered
    assert "step 1" not in lowered


def _make_breadth_lab(
    root: Path, *, branch_id: str | None = None
) -> tuple[AgentContext, dict[str, Path]]:
    lab_home = root / "lab"
    for rel in (
        "sealed",
        "ensembles",
        "agent_state",
        "train_data",
        "sanitized_records",
        "ro_docs/task",
        "ro_docs/compute",
        "ro_docs/priors",
        "ro_docs/parents/b1_cnn",
        "ro_docs/parents/b2_unet",
        "shared_memory",
        "worktree",
        "branches/b1_cnn/worktree",
        "branches/b2_unet/worktree",
        "branches/b3_cross/worktree",
    ):
        (lab_home / rel).mkdir(parents=True, exist_ok=True)

    (lab_home / "sealed" / "val_labels.tsv").write_text("row_id\ty\nr1\t0.5\n", encoding="utf-8")
    (lab_home / "ensembles" / "latest.json").write_text(
        '{"ensemble_id":"ens1"}\n', encoding="utf-8"
    )
    brief = lab_home / "ro_docs" / "task" / "brief.md"
    brief.write_text("# Task Brief\n", encoding="utf-8")
    (lab_home / "ro_docs" / "compute" / "README.md").write_text(
        "# Compute Docs\n", encoding="utf-8"
    )
    priors_dir = lab_home / "ro_docs" / "priors"
    (priors_dir / "INDEX.md").write_text("# Prior Catalog\n- dilated_cnn\n", encoding="utf-8")
    parent_b1 = lab_home / "ro_docs" / "parents" / "b1_cnn"
    parent_b2 = lab_home / "ro_docs" / "parents" / "b2_unet"
    (parent_b1 / "model.py").write_text("class DilatedCNN: pass\n", encoding="utf-8")
    (parent_b2 / "model.py").write_text("class ResUNet: pass\n", encoding="utf-8")

    wt = (
        lab_home / "branches" / branch_id / "worktree"
        if branch_id is not None
        else lab_home / "worktree"
    )
    ctx = AgentContext(
        lab_id="breadth-lab",
        session_mode="episodic",
        phase="research",
        worktree_dir=wt,
        host_state_dir=lab_home / "agent_state",
        lab_home=lab_home,
        branch_id=branch_id,
        train_data_dir=lab_home / "train_data",
        records_dir=lab_home / "sanitized_records",
        task_brief_path=brief,
        compute_docs_dir=lab_home / "ro_docs" / "compute",
        shared_memory_dir=lab_home / "shared_memory",
        parent_code_dirs={"b2_unet": parent_b2, "b1_cnn": parent_b1},
        priors_dir=priors_dir,
        initial_meter=MeterSnapshot(budget_unit="ccu"),
    )
    paths = {
        "lab_home": lab_home,
        "worktree": wt,
        "train_data": lab_home / "train_data",
        "sealed": lab_home / "sealed",
        "ensembles": lab_home / "ensembles",
        "priors_dir": priors_dir,
        "parent_b1": parent_b1,
        "parent_b2": parent_b2,
        "shared_memory": lab_home / "shared_memory",
    }
    return ctx, paths


# ---------------------------------------------------------------------------
# 1. AgentContext defaults & build_zone2_mounts (/lab/parents/<id>, /lab/priors)
# ---------------------------------------------------------------------------


def test_agent_context_defaults_and_zone2_mounts_for_parents_and_priors(
    sandbox_tmp_dir: Path,
) -> None:
    # Safe defaults keep existing callers 100% compatible without extra mounts.
    plain_wt = sandbox_tmp_dir / "plain_wt"
    plain_state = sandbox_tmp_dir / "plain_state"
    plain_wt.mkdir()
    plain_state.mkdir()
    plain_ctx = AgentContext(
        lab_id="plain-lab",
        session_mode="continuous",
        worktree_dir=plain_wt,
        host_state_dir=plain_state,
    )
    assert plain_ctx.parent_code_dirs == {}
    assert plain_ctx.priors_dir is None
    plain_targets = {m.container_path for m in build_zone2_mounts(plain_ctx)}
    assert "/lab/priors" not in plain_targets
    assert not any(t.startswith("/lab/parents/") for t in plain_targets)

    # Populated parent_code_dirs + priors_dir mount read-only in deterministic sorted order.
    ctx, paths = _make_breadth_lab(sandbox_tmp_dir / "z2_full", branch_id="b3_cross")
    missing_parent = paths["lab_home"] / "ro_docs" / "parents" / "b9_missing"
    ctx.parent_code_dirs["b9_missing"] = missing_parent

    mounts = build_zone2_mounts(ctx)
    by_target = {m.container_path: m for m in mounts}

    assert "/lab/parents/b1_cnn" in by_target
    assert by_target["/lab/parents/b1_cnn"].host_path == paths["parent_b1"].resolve()
    assert by_target["/lab/parents/b1_cnn"].read_only is True

    assert "/lab/parents/b2_unet" in by_target
    assert by_target["/lab/parents/b2_unet"].host_path == paths["parent_b2"].resolve()
    assert by_target["/lab/parents/b2_unet"].read_only is True

    # Non-existent (non-symlink) parent dir is skipped cleanly.
    assert "/lab/parents/b9_missing" not in by_target

    # Deterministic sorted ordering for /lab/parents/* mounts.
    parent_mount_targets = [
        m.container_path for m in mounts if m.container_path.startswith("/lab/parents/")
    ]
    assert parent_mount_targets == ["/lab/parents/b1_cnn", "/lab/parents/b2_unet"]

    # /lab/priors mount is read-only.
    assert "/lab/priors" in by_target
    assert by_target["/lab/priors"].host_path == paths["priors_dir"].resolve()
    assert by_target["/lab/priors"].read_only is True

    # Live Zone 2 bwrap verification: mounted dirs are readable and strictly read-only.
    sandbox = BwrapSandbox(use_cgroups=False)
    if sandbox.is_available():
        spec = build_zone2_sandbox_spec(
            ctx,
            [
                sys.executable,
                "-c",
                (
                    "from pathlib import Path\n"
                    "assert 'DilatedCNN' in Path('/lab/parents/b1_cnn/model.py').read_text()\n"
                    "assert 'ResUNet' in Path('/lab/parents/b2_unet/model.py').read_text()\n"
                    "assert 'Prior Catalog' in Path('/lab/priors/INDEX.md').read_text()\n"
                    "for p in ('/lab/parents/b1_cnn/tamper.py', '/lab/priors/tamper.md'):\n"
                    "    try:\n"
                    "        Path(p).write_text('bad')\n"
                    "        raise AssertionError(f'expected EROFS for {p}')\n"
                    "    except OSError:\n"
                    "        pass\n"
                    "print('ZONE2_BREADTH_MOUNTS_OK')\n"
                ),
            ],
        )
        res = sandbox.run(spec, timeout_s=15.0)
        assert res.returncode == 0, res.stderr.decode("utf-8", errors="replace")
        assert b"ZONE2_BREADTH_MOUNTS_OK" in res.stdout


def test_zone2_mounts_reject_symlinks_and_invalid_parent_branch_ids(tmp_path: Path) -> None:
    ctx, paths = _make_breadth_lab(tmp_path / "z2_sec", branch_id="b3_cross")

    # 1. Symlinked parent_code_dirs entry raises SymlinkViolationError.
    sym_parent = tmp_path / "sym_parent"
    sym_parent.symlink_to(paths["sealed"])
    ctx.parent_code_dirs = {"b1_cnn": sym_parent}
    with pytest.raises(SymlinkViolationError, match="parent_code_dirs"):
        build_zone2_mounts(ctx)

    # 2. Dangling symlink in parent_code_dirs also raises SymlinkViolationError.
    dangling_parent = tmp_path / "dangling_parent"
    dangling_parent.symlink_to(tmp_path / "does_not_exist")
    ctx.parent_code_dirs = {"b1_cnn": dangling_parent}
    with pytest.raises(SymlinkViolationError, match="parent_code_dirs"):
        build_zone2_mounts(ctx)

    # 3. Path-traversal or reserved parent branch ID fails closed with ValueError.
    ctx.parent_code_dirs = {"../sealed": paths["parent_b1"]}
    with pytest.raises(ValueError, match="branch_id"):
        build_zone2_mounts(ctx)

    ctx.parent_code_dirs = {"coordinator": paths["parent_b1"]}
    with pytest.raises(ValueError, match="branch_id"):
        build_zone2_mounts(ctx)

    # 4. Symlinked priors_dir raises SymlinkViolationError.
    ctx.parent_code_dirs = {}
    sym_priors = tmp_path / "sym_priors"
    sym_priors.symlink_to(paths["sealed"])
    ctx.priors_dir = sym_priors
    with pytest.raises(SymlinkViolationError, match="priors_dir"):
        build_zone2_mounts(ctx)

    # 5. Non-existent (non-symlink) priors_dir is skipped cleanly.
    ctx.priors_dir = tmp_path / "missing_priors"
    assert all(m.container_path != "/lab/priors" for m in build_zone2_mounts(ctx))


# ---------------------------------------------------------------------------
# 2. Tier B permissions: AgyAdapter, ClaudeCodeAdapter, CodexAdapter
# ---------------------------------------------------------------------------


def test_tier_b_agy_and_claude_allow_read_deny_write_parents_priors_and_deny_ensembles(
    tmp_path: Path,
) -> None:
    ctx, paths = _make_breadth_lab(tmp_path / "tier_b", branch_id="b3_cross")
    lab_str = str(paths["lab_home"].resolve())
    p1_str = str(paths["parent_b1"].resolve())
    p2_str = str(paths["parent_b2"].resolve())
    priors_str = str(paths["priors_dir"].resolve())
    ensembles_str = str(paths["ensembles"].resolve())

    # Readable lab dirs include staged parent_code_dirs and priors_dir even on branch workers.
    readable = _collect_readable_lab_dirs(ctx)
    assert paths["parent_b1"].resolve() in readable
    assert paths["parent_b2"].resolve() in readable
    assert paths["priors_dir"].resolve() in readable
    assert paths["ensembles"].resolve() not in readable
    assert paths["sealed"].resolve() not in readable

    # 1. AgyAdapter: allow read + deny write on parent_code_dirs & priors_dir, deny R/W ensembles.
    agy_cmd = AgyAdapter().build_command(ctx)
    agy_add_dirs = [agy_cmd[i + 1] for i, tok in enumerate(agy_cmd) if tok == "--add-dir"]
    assert p1_str in agy_add_dirs
    assert p2_str in agy_add_dirs
    assert priors_str in agy_add_dirs
    assert ensembles_str not in agy_add_dirs

    agy_settings = json.loads(_build_agy_settings_json(ctx))
    agy_allow = agy_settings["permissions"]["allow"]
    agy_deny = agy_settings["permissions"]["deny"]

    for ro_target in (p1_str, p2_str, priors_str):
        assert f"read_file({ro_target})" in agy_allow
        assert f"write_file({ro_target})" in agy_deny
        assert f"read_file({ro_target})" not in agy_deny

    assert f"read_file({ensembles_str})" in agy_deny
    assert f"write_file({ensembles_str})" in agy_deny
    assert f"read_file({lab_str}/branches/b1_cnn)" in agy_deny
    assert f"read_file({lab_str}/branches/b2_unet)" in agy_deny

    # 2. ClaudeCodeAdapter (Tier B): Edit/Write deny on parents & priors, R/E/W deny on ensembles.
    claude_cmd = ClaudeCodeAdapter().build_command(ctx)
    claude_add_dirs = [
        claude_cmd[i + 1] for i, tok in enumerate(claude_cmd) if tok == "--add-dir"
    ]
    assert p1_str in claude_add_dirs
    assert p2_str in claude_add_dirs
    assert priors_str in claude_add_dirs
    assert ensembles_str not in claude_add_dirs

    claude_settings = json.loads(_build_claude_settings_json(ctx))
    claude_deny = claude_settings["permissions"]["deny"]

    for ro_target in (p1_str, p2_str, priors_str):
        assert f"Edit({ro_target})" in claude_deny
        assert f"Edit({ro_target}/**)" in claude_deny
        assert f"Write({ro_target})" in claude_deny
        assert f"Write({ro_target}/**)" in claude_deny
        assert f"Read({ro_target})" not in claude_deny
        assert f"Read({ro_target}/**)" not in claude_deny

    assert f"Read({ensembles_str})" in claude_deny
    assert f"Read({ensembles_str}/**)" in claude_deny
    assert f"Edit({ensembles_str})" in claude_deny
    assert f"Write({ensembles_str})" in claude_deny

    # 3. CodexAdapter (Tier B): MUST STILL NOT pass --add-dir for parents, priors, or any ro dir!
    codex_cmd = CodexAdapter().build_command(ctx)
    assert "--add-dir" not in codex_cmd
    assert "--sandbox" in codex_cmd
    assert codex_cmd[codex_cmd.index("--sandbox") + 1] == "workspace-write"


def test_tier_b_harnesses_reject_symlinks_and_zone1_containment_escapes(tmp_path: Path) -> None:
    ctx, paths = _make_breadth_lab(tmp_path / "tier_b_sec", branch_id="b3_cross")

    # Symlinked priors_dir rejected across all 3 Tier B adapters.
    sym_priors = tmp_path / "sym_priors_b"
    sym_priors.symlink_to(paths["sealed"])
    ctx.priors_dir = sym_priors
    for adapter in (AgyAdapter(), ClaudeCodeAdapter(), CodexAdapter()):
        with pytest.raises(SymlinkViolationError, match="priors_dir"):
            adapter.build_command(ctx)

    # Symlinked parent_code_dirs entry rejected across all 3 Tier B adapters.
    ctx.priors_dir = paths["priors_dir"]
    sym_parent = tmp_path / "sym_parent_b"
    sym_parent.symlink_to(paths["sealed"])
    ctx.parent_code_dirs = {"b1_cnn": sym_parent}
    for adapter in (AgyAdapter(), ClaudeCodeAdapter(), CodexAdapter()):
        with pytest.raises(SymlinkViolationError, match="parent_code_dirs"):
            adapter.build_command(ctx)

    # Directory enclosing sealed/ or host_state_dir raises PathContainmentError across all 3.
    ctx.parent_code_dirs = {"b1_cnn": paths["lab_home"]}
    for adapter in (AgyAdapter(), ClaudeCodeAdapter(), CodexAdapter()):
        with pytest.raises(PathContainmentError):
            adapter.build_command(ctx)

    # _infer_zone1_lab_home discovers lab_home via <lab_home>/ro_docs/priors.
    inferred_ctx = AgentContext(
        lab_id="infer-priors",
        session_mode="episodic",
        worktree_dir=tmp_path / "external_wt",
        host_state_dir=tmp_path / "external_state",
        priors_dir=paths["priors_dir"],
    )
    assert _infer_zone1_lab_home(inferred_ctx) == paths["lab_home"].resolve()


# ---------------------------------------------------------------------------
# 3. Runtime prompt: priors catalog + teacher_manifest.json (container & host)
# ---------------------------------------------------------------------------


def test_runtime_prompt_surfaces_priors_and_teacher_manifest_advisory_under_word_cap(
    tmp_path: Path,
) -> None:
    ctx, paths = _make_breadth_lab(tmp_path / "rt_prompt")
    manifest = paths["train_data"] / "teacher_manifest.json"
    manifest.write_text('{"schema_version": 1, "n_teachers": 3}\n', encoding="utf-8")

    # Container paths (both priors INDEX.md and teacher_manifest.json present).
    container_prompt = build_runtime_prompt(ctx, use_host_paths=False)
    _assert_freehand_hygiene(container_prompt)
    assert len(container_prompt.split()) <= 220
    assert "/lab/priors/INDEX.md" in container_prompt
    assert "optional read-only prior architectures from past labs" in container_prompt
    assert "/lab/data/train/teacher_manifest.json" in container_prompt
    assert "teacher_targets.*" in container_prompt
    assert "optional training-split teacher ensemble mean & std predictions for distillation" in (
        container_prompt
    )
    assert str(paths["priors_dir"].resolve()) not in container_prompt
    assert str(manifest.resolve()) not in container_prompt

    # Host paths (Tier B).
    host_prompt = build_runtime_prompt(ctx, use_host_paths=True)
    _assert_freehand_hygiene(host_prompt)
    assert len(host_prompt.split()) <= 220
    assert str((paths["priors_dir"] / "INDEX.md").resolve()) in host_prompt
    assert str(manifest.resolve()) in host_prompt
    assert "/lab/priors" not in host_prompt
    assert "/lab/data/train/teacher_manifest.json" not in host_prompt

    # Priors dir without INDEX.md falls back cleanly to /lab/priors (or host dir).
    (paths["priors_dir"] / "INDEX.md").unlink()
    no_idx_container = build_runtime_prompt(ctx, use_host_paths=False)
    assert "`/lab/priors`:" in no_idx_container
    assert "/lab/priors/INDEX.md" not in no_idx_container
    no_idx_host = build_runtime_prompt(ctx, use_host_paths=True)
    assert f"`{paths['priors_dir'].resolve()}`:" in no_idx_host

    # Absent or symlinked priors_dir / teacher_manifest.json are omitted cleanly.
    manifest.unlink()
    sym_manifest = paths["train_data"] / "teacher_manifest.json"
    sym_manifest.symlink_to(paths["sealed"] / "val_labels.tsv")
    sym_priors = tmp_path / "sym_priors_rt"
    sym_priors.symlink_to(paths["sealed"])
    ctx.priors_dir = sym_priors
    clean_prompt = build_runtime_prompt(ctx, use_host_paths=False)
    assert "priors" not in clean_prompt.lower()
    assert "teacher_manifest" not in clean_prompt
    assert "distillation" not in clean_prompt.lower()


# ---------------------------------------------------------------------------
# 4. Coordinator prompt: --secondary-parents, async schedule, in_flight_branches
# ---------------------------------------------------------------------------


def test_coordinator_prompt_secondary_parents_and_async_slot_filling_mode(
    tmp_path: Path,
) -> None:
    ctx, paths = _make_breadth_lab(tmp_path / "coord_prompt")
    ctx.priors_dir = None  # Keep default round-0 prompt word count checked cleanly first.

    b1 = BranchRecord(
        branch_id="b1_cnn",
        lab_id="breadth-lab",
        display_name="Dilated CNN",
        architecture_family="dilated_conv",
        hypothesis="Wide receptive field.",
        state=BranchState.ROUND_COMPLETE,
        evals_used=2,
        cumulative_cost=5.0,
    )
    b3 = BranchRecord(
        branch_id="b3_cross",
        lab_id="breadth-lab",
        display_name="CNN-UNet Crossover",
        architecture_family="hybrid_cnn_unet",
        hypothesis="Combine dilated stem with U-Net skip connections.",
        state=BranchState.ACTIVE,
        parent_branch_id="b1_cnn",
        secondary_parent_ids=["b2_unet"],
        evals_used=1,
        cumulative_cost=2.5,
    )

    # Sync default: includes --secondary-parents, keeps review barrier, omits async note.
    sync_prompt = build_coordinator_prompt(
        ctx,
        round_id=1,
        target_branches=4,
        max_parallel_branches=2,
        branches=[b1, b3],
        remaining_budget=80.0,
        remaining_evals=16,
    )
    _assert_freehand_hygiene(sync_prompt)
    assert "[--secondary-parents ID1,ID2]" in sync_prompt
    assert "round 1 review barrier" in sync_prompt
    assert "asynchronous slot-filling mode" not in sync_prompt
    assert "secondary_parents=b2_unet" in sync_prompt

    # Async mode (string and PortfolioSchedule.ASYNC) with in_flight_branches.
    for sched in ("async", PortfolioSchedule.ASYNC):
        async_prompt = build_coordinator_prompt(
            ctx,
            round_id=1,
            target_branches=4,
            max_parallel_branches=2,
            branches=[b1, b3],
            remaining_budget=80.0,
            remaining_evals=16,
            portfolio_schedule=sched,
            in_flight_branches=("b2_unet", "b3_cross"),
        )
        _assert_freehand_hygiene(async_prompt)
        assert "[--secondary-parents ID1,ID2]" in async_prompt
        assert "round 1 async review" in async_prompt
        assert "asynchronous slot-filling mode" in async_prompt
        assert "in-flight sibling branches keep running" in async_prompt
        assert "`b2_unet`" in async_prompt
        assert "`b3_cross`" in async_prompt
        assert "In-flight branches:" in async_prompt

    # Async mode with empty in_flight_branches omits "In-flight branches:" cleanly.
    async_idle = build_coordinator_prompt(
        ctx,
        round_id=0,
        target_branches=3,
        max_parallel_branches=2,
        portfolio_schedule="async",
        in_flight_branches=(),
    )
    _assert_freehand_hygiene(async_idle)
    assert "asynchronous slot-filling mode" in async_idle
    assert "In-flight branches:" not in async_idle

    # Invalid schedule raises ValueError.
    with pytest.raises(ValueError, match="portfolio_schedule"):
        build_coordinator_prompt(
            ctx,
            round_id=0,
            target_branches=3,
            max_parallel_branches=2,
            portfolio_schedule="bogus",
        )

    # Coordinator prompt also exposes staged priors & teacher_manifest.json when present.
    ctx.priors_dir = paths["priors_dir"]
    (paths["train_data"] / "teacher_manifest.json").write_text("{}\n", encoding="utf-8")
    enriched_coord = build_coordinator_prompt(
        ctx,
        round_id=0,
        target_branches=3,
        max_parallel_branches=2,
    )
    assert "/lab/priors/INDEX.md" in enriched_coord
    assert "/lab/data/train/teacher_manifest.json" in enriched_coord


# ---------------------------------------------------------------------------
# 5. Branch prompt: secondary crossover parents (container & host)
# ---------------------------------------------------------------------------


def test_branch_prompt_lists_secondary_crossover_parents_container_and_host(
    tmp_path: Path,
) -> None:
    ctx, paths = _make_breadth_lab(tmp_path / "branch_prompt", branch_id="b3_cross")
    (paths["train_data"] / "teacher_manifest.json").write_text("{}\n", encoding="utf-8")

    branch = BranchRecord(
        branch_id="b3_cross",
        lab_id="breadth-lab",
        display_name="CNN-UNet Crossover",
        architecture_family="hybrid_cnn_unet",
        hypothesis="Combine dilated conv stem with U-Net skip connections.",
        state=BranchState.ACTIVE,
        parent_branch_id="b1_cnn",
        parent_commit="1111222233334444",
        secondary_parent_ids=["b2_unet"],
        secondary_parent_commits={"b2_unet": "aaaa5555bbbb6666"},
    )
    alloc = RoundAllocation(
        round_id=2,
        branch_id="b3_cross",
        budget_cap=15.0,
        eval_cap=3,
        directives="Fuse b1 stem with b2 skip decoder.",
    )

    # Container mode: lists /lab/parents/<pid>/ for both branch.secondary_parent_ids and
    # ctx.parent_code_dirs (deduplicated, preserving branch.secondary_parent_ids order first).
    container_prompt = build_branch_prompt(
        ctx,
        branch=branch,
        allocation=alloc,
        use_host_paths=False,
    )
    _assert_freehand_hygiene(container_prompt)
    assert "Secondary crossover parent(s):" in container_prompt
    assert "`b2_unet` @ `aaaa5555bbbb` at `/lab/parents/b2_unet/`" in container_prompt
    assert "`b1_cnn` at `/lab/parents/b1_cnn/`" in container_prompt
    assert "side-by-side comparison and architectural crossover" in container_prompt
    assert "/lab/priors/INDEX.md" in container_prompt
    assert "/lab/data/train/teacher_manifest.json" in container_prompt

    # Host mode: shows resolved host paths and never leaks /lab/parents/.
    host_prompt = build_branch_prompt(
        ctx,
        branch=branch,
        allocation=alloc,
        use_host_paths=True,
    )
    _assert_freehand_hygiene(host_prompt)
    assert "Secondary crossover parent(s):" in host_prompt
    assert str(paths["parent_b2"].resolve()) in host_prompt
    assert str(paths["parent_b1"].resolve()) in host_prompt
    assert "/lab/parents/" not in host_prompt

    # Branch with secondary_parent_ids only (no ctx.parent_code_dirs) works cleanly in both modes.
    ctx.parent_code_dirs = {}
    only_record_container = build_branch_prompt(ctx, branch=branch, allocation=alloc)
    assert "`b2_unet` @ `aaaa5555bbbb` at `/lab/parents/b2_unet/`" in only_record_container
    only_record_host = build_branch_prompt(
        ctx, branch=branch, allocation=alloc, use_host_paths=True
    )
    assert "`b2_unet` @ `aaaa5555bbbb`" in only_record_host
    assert "/lab/parents/" not in only_record_host

    # Branch without secondary parents or parent_code_dirs omits the line entirely.
    plain_branch = BranchRecord(
        branch_id="b1_cnn",
        lab_id="breadth-lab",
        display_name="Dilated CNN",
        architecture_family="dilated_conv",
        state=BranchState.ACTIVE,
    )
    plain_alloc = RoundAllocation(round_id=1, branch_id="b1_cnn", budget_cap=10.0, eval_cap=2)
    plain_prompt = build_branch_prompt(ctx, branch=plain_branch, allocation=plain_alloc)
    assert "Secondary crossover parent" not in plain_prompt


# ---------------------------------------------------------------------------
# 6. Container definition mountpoints
# ---------------------------------------------------------------------------


def test_sandbox_container_def_creates_parents_and_priors_mountpoints() -> None:
    def_path = Path(__file__).resolve().parents[2] / "containers" / "weave_sandbox_base.def"
    text = def_path.read_text(encoding="utf-8")
    assert "/lab/parents" in text
    assert "/lab/priors" in text
    assert "/lab/branches" in text
    assert "/lab/shared_memory" in text


def test_tier_b_harnesses_allow_reading_parent_snapshots_while_denying_writes(
    tmp_path: Path,
) -> None:
    """Blocker #3 regression: parent_snapshots dir is readable (not rw_deny) & write-denied."""
    ctx, paths = _make_breadth_lab(tmp_path / "tier_b_parent_snap")
    snap_parent = paths["lab_home"] / "parent_snapshots" / "parent_code_deadbeef" / "b2_unet"
    snap_parent.mkdir(parents=True, exist_ok=True)
    (snap_parent / "model.py").write_text("class UNet: pass\n", encoding="utf-8")
    ctx.parent_code_dirs = {"b2_unet": snap_parent}

    resolved_snap = str(snap_parent.resolve())
    resolved_base = str((paths["lab_home"] / "parent_snapshots").resolve())

    # Claude Code: Read allowed (not denied), Write/Edit denied
    claude_settings = json.loads(_build_claude_settings_json(ctx))
    claude_deny = claude_settings["permissions"]["deny"]
    assert not any(
        rule.startswith("Read(") and ("parent_snapshots" in rule or resolved_snap in rule)
        for rule in claude_deny
    )
    assert any(
        rule.startswith(("Write(", "Edit("))
        and (resolved_base in rule or resolved_snap in rule)
        for rule in claude_deny
    )

    # Agy: read_file NOT denied on parent_snapshots, write_file/edit_file denied
    agy_settings = json.loads(_build_agy_settings_json(ctx))
    agy_deny = agy_settings["permissions"]["deny"]
    assert not any(
        rule.startswith("read_file(") and ("parent_snapshots" in rule or resolved_snap in rule)
        for rule in agy_deny
    )
    assert any(
        rule.startswith(("write_file(", "edit_file("))
        and (resolved_base in rule or resolved_snap in rule)
        for rule in agy_deny
    )
