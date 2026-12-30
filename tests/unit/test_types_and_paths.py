from __future__ import annotations

import importlib.metadata
import os
import stat
from pathlib import Path

import pytest
from pydantic import ValidationError

from weave.paths import (
    LabPaths,
    PathContainmentError,
    SymlinkViolationError,
    assert_contained_within,
    assert_no_symlinks,
    atomic_replace_dir_nofollow,
    atomic_replace_file_nofollow,
    atomic_write_text,
    copy_tree_nofollow,
    hash_directory_tree,
    open_dir_nofollow,
    open_subpath_dir_nofollow,
)
from weave.types import (
    CampaignPolicy,
    CheckpointMirrorRecord,
    DecisionAction,
    DecisionRecord,
    EgressProfile,
    EvalIsolationMode,
    EvalReceipt,
    FeedbackMode,
    IsolationTier,
    LeaseRecord,
    LedgerEntry,
    ResourceSpec,
    TargetKind,
    TurnEvent,
)


def test_policy_rejects_unknown_fields_and_computes_canonical_sha256() -> None:
    policy_a = CampaignPolicy(
        lab_id="lab-alpha",
        task_name="seq2function",
        primary_metric="fragment_all.pearson_r",
        higher_is_better=True,
        allowed_backends=["local", "colab"],
        allowed_gpus=["T4", "A100"],
        max_compute_budget=25.0,
        reserve_budget=5.0,
        feedback_mode=FeedbackMode.LADDER,
        eval_isolation_mode=EvalIsolationMode.STRICT_BLIND,
        egress_profile=EgressProfile.PACKAGES_LITERATURE,
        isolation_tier=IsolationTier.TIER_A_STRICT,
        task_config={"b": 2, "a": 1},
    )
    policy_b = CampaignPolicy.model_validate(
        {
            "lab_id": "lab-alpha",
            "task_name": "seq2function",
            "primary_metric": "fragment_all.pearson_r",
            "higher_is_better": True,
            "allowed_backends": ["local", "colab"],
            "allowed_gpus": ["T4", "A100"],
            "max_compute_budget": 25.0,
            "reserve_budget": 5.0,
            "feedback_mode": "ladder",
            "eval_isolation_mode": "strict-blind",
            "egress_profile": "packages+literature",
            "isolation_tier": "tier_a_strict",
            "task_config": {"a": 1, "b": 2},
        }
    )

    assert policy_a.checkpoint_sync_interval_s == 600
    assert policy_a.checkpoint_mirror_keep_last == 2
    assert policy_a.auto_resume_on_preempt is True
    assert policy_a.max_preempt_retries == 2
    assert TargetKind.SCALAR.value == "scalar"
    assert TargetKind.PROFILE_1D.value == "profile_1d"

    digest_a = policy_a.canonical_sha256()
    digest_b = policy_b.canonical_sha256()
    assert len(digest_a) == 64
    assert digest_a == digest_b

    policy_c = policy_a.model_copy(update={"checkpoint_sync_interval_s": 300})
    assert policy_c.canonical_sha256() != digest_a

    with pytest.raises(ValidationError):
        CampaignPolicy.model_validate({"lab_id": "lab-alpha", "unknown_field": True})

    with pytest.raises(ValidationError):
        CampaignPolicy(lab_id="lab-alpha", max_compute_budget=float("nan"))

    with pytest.raises(ValidationError):
        ResourceSpec.model_validate({"backend": "colab", "unexpected": 1})

    with pytest.raises(ValidationError):
        LeaseRecord.model_validate(
            {
                "lease_id": "l1",
                "lab_id": "lab-alpha",
                "idempotency_key": "k1",
                "backend": "local",
                "extra_key": "nope",
            }
        )

    with pytest.raises(ValidationError):
        CheckpointMirrorRecord.model_validate(
            {
                "mirror_id": "m1",
                "lab_id": "lab-alpha",
                "job_id": "j1",
                "remote_path": "/content/ckpt",
                "local_path": "/tmp/local",
                "snapshot_path": "/tmp/snap",
                "manifest_sha256": "abc",
                "bad": 1,
            }
        )

    with pytest.raises(ValidationError):
        EvalReceipt.model_validate(
            {
                "eval_id": 1,
                "lab_id": "lab-alpha",
                "primary_metric": "fragment_all.pearson_r",
                "unknown": 42,
            }
        )

    with pytest.raises(ValidationError):
        LedgerEntry.model_validate(
            {
                "seq": 1,
                "kind": "eval",
                "lab_id": "lab-alpha",
                "payload": {},
                "prev_hash": "GENESIS",
                "entry_hash": "abc",
                "bogus": True,
            }
        )

    with pytest.raises(ValidationError):
        DecisionRecord.model_validate(
            {
                "lab_id": "lab-alpha",
                "action": DecisionAction.KEEP,
                "bogus": True,
            }
        )

    with pytest.raises(ValidationError):
        TurnEvent.model_validate({"event_type": "turn_start", "bogus": 1})


def test_assert_no_symlinks_rejects_single_file_and_nested_symlinks(tmp_path: Path) -> None:
    outside = tmp_path / "outside_secret.txt"
    outside.write_text("TOP_SECRET", encoding="utf-8")

    clean_file = tmp_path / "clean.txt"
    clean_file.write_text("ok", encoding="utf-8")
    assert_no_symlinks(clean_file)

    single_symlink = tmp_path / "single_link.txt"
    single_symlink.symlink_to(outside)
    with pytest.raises(SymlinkViolationError):
        assert_no_symlinks(single_symlink)

    broken_symlink = tmp_path / "broken_link.txt"
    broken_symlink.symlink_to(tmp_path / "does_not_exist")
    with pytest.raises(SymlinkViolationError):
        assert_no_symlinks(broken_symlink)

    tree = tmp_path / "tree"
    nested = tree / "checkpoints" / "epoch_1"
    nested.mkdir(parents=True)
    (nested / "weights.bin").write_bytes(b"weights")
    assert_no_symlinks(tree)

    (nested / "leak.txt").symlink_to(outside)
    with pytest.raises(SymlinkViolationError):
        assert_no_symlinks(tree)

    (nested / "leak.txt").unlink()
    outside_dir = tmp_path / "outside_dir"
    outside_dir.mkdir()
    (tree / "dir_link").symlink_to(outside_dir)
    with pytest.raises(SymlinkViolationError):
        assert_no_symlinks(tree)


def test_assert_no_symlinks_respects_exclude_dirs_for_workspace_env(tmp_path: Path) -> None:
    ws = tmp_path / "workspace"
    (ws / ".pixi" / "envs" / "default" / "bin").mkdir(parents=True)
    (ws / ".venv" / "bin").mkdir(parents=True)
    (ws / "src").mkdir(parents=True)
    (ws / "checkpoints").mkdir(parents=True)

    target = tmp_path / "external_python"
    target.write_text("python", encoding="utf-8")
    (ws / ".pixi" / "envs" / "default" / "bin" / "python").symlink_to(target)
    (ws / ".venv" / "bin" / "python").symlink_to(target)
    (ws / "src" / "train.py").write_text("print('ok')\n", encoding="utf-8")

    # Without exclude_dirs, env symlinks fail closed.
    with pytest.raises(SymlinkViolationError):
        assert_no_symlinks(ws)

    # With explicit exclude_dirs, env symlinks are ignored.
    assert_no_symlinks(ws, exclude_dirs=frozenset({".pixi", ".venv"}))

    # Substring names like .pixi_evil are NOT excluded.
    (ws / ".pixi_evil").mkdir()
    (ws / ".pixi_evil" / "escape").symlink_to(target)
    with pytest.raises(SymlinkViolationError):
        assert_no_symlinks(ws, exclude_dirs=frozenset({".pixi", ".venv"}))
    (ws / ".pixi_evil" / "escape").unlink()
    (ws / ".pixi_evil").rmdir()

    # Symlinks inside src/ or checkpoints/ still fail.
    (ws / "src" / "sneaky.py").symlink_to(target)
    with pytest.raises(SymlinkViolationError):
        assert_no_symlinks(ws, exclude_dirs=frozenset({".pixi", ".venv"}))
    (ws / "src" / "sneaky.py").unlink()

    (ws / "checkpoints" / "ckpt.pt").symlink_to(target)
    with pytest.raises(SymlinkViolationError):
        assert_no_symlinks(ws, exclude_dirs=frozenset({".pixi", ".venv"}))
    (ws / "checkpoints" / "ckpt.pt").unlink()

    # A top-level directory whose name is in exclude_dirs must not itself be a symlink.
    symlinked_env = tmp_path / "ws_symlinked_env"
    symlinked_env.mkdir()
    (symlinked_env / ".venv").symlink_to(tmp_path)
    with pytest.raises(SymlinkViolationError):
        assert_no_symlinks(symlinked_env, exclude_dirs=frozenset({".pixi", ".venv"}))


def test_assert_contained_within_blocks_parent_traversal_and_symlink_escape(tmp_path: Path) -> None:
    root = tmp_path / "work"
    (root / "src").mkdir(parents=True)
    inside = root / "src" / "model.py"
    inside.write_text("x = 1\n", encoding="utf-8")

    outside_dir = tmp_path / "sealed"
    outside_dir.mkdir()
    outside_file = outside_dir / "val_labels.parquet"
    outside_file.write_text("secret", encoding="utf-8")

    sibling_dir = tmp_path / "work_sibling"
    sibling_dir.mkdir()
    sibling_file = sibling_dir / "file.txt"
    sibling_file.write_text("nope", encoding="utf-8")

    assert assert_contained_within(Path("src/model.py"), root) == inside.resolve()
    assert assert_contained_within(inside, root) == inside.resolve()

    with pytest.raises(PathContainmentError):
        assert_contained_within(Path("../sealed/val_labels.parquet"), root)

    with pytest.raises(PathContainmentError):
        assert_contained_within(Path("src/../../sealed/val_labels.parquet"), root)

    with pytest.raises(PathContainmentError):
        assert_contained_within(sibling_file, root)

    escape_link = root / "src" / "escape"
    escape_link.symlink_to(outside_dir)
    with pytest.raises(PathContainmentError):
        assert_contained_within(Path("src/escape/val_labels.parquet"), root)

    dangling_escape = root / "dangling"
    dangling_escape.symlink_to(outside_dir / "nonexistent")
    with pytest.raises(PathContainmentError):
        assert_contained_within(dangling_escape, root)

    loop_a = root / "loop_a"
    loop_b = root / "loop_b"
    loop_a.symlink_to(loop_b)
    loop_b.symlink_to(loop_a)
    with pytest.raises(PathContainmentError):
        assert_contained_within(loop_a, root)


def test_hash_directory_tree_is_deterministic_and_rejects_symlinks(tmp_path: Path) -> None:
    tree_a = tmp_path / "tree_a"
    tree_b = tmp_path / "tree_b"
    for tree in (tree_a, tree_b):
        (tree / "pkg").mkdir(parents=True)
        (tree / "empty_dir").mkdir()
        (tree / "pkg" / "a.py").write_text("print(1)\n", encoding="utf-8")
        (tree / "b.txt").write_text("hello", encoding="utf-8")

    # Different mtimes must not change tree hash.
    os.utime(tree_b / "b.txt", (1000, 1000))

    hash_a = hash_directory_tree(tree_a)
    hash_b = hash_directory_tree(tree_b)
    assert len(hash_a) == 64
    assert hash_a == hash_b

    # Excluded directory changes do not affect hash when excluded.
    (tree_a / ".pixi" / "bin").mkdir(parents=True)
    (tree_a / ".pixi" / "bin" / "python").symlink_to(tmp_path / "missing_py")
    assert hash_directory_tree(tree_a, exclude_dirs=frozenset({".pixi"})) == hash_b

    # Non-excluded symlink fails closed.
    with pytest.raises(SymlinkViolationError):
        hash_directory_tree(tree_a)

    # Content or empty-dir change alters hash.
    (tree_b / "b.txt").write_text("hello!", encoding="utf-8")
    assert hash_directory_tree(tree_b) != hash_a


def test_hash_directory_tree_rejects_fifo_without_hanging(tmp_path: Path) -> None:
    tree = tmp_path / "fifo_tree"
    tree.mkdir()
    (tree / "ok.txt").write_text("hello", encoding="utf-8")
    os.mkfifo(tree / "pipe")

    with pytest.raises(PathContainmentError, match="Non-regular file"):
        hash_directory_tree(tree)


def test_hash_directory_tree_uses_o_nofollow_and_blocks_toctou_symlink_swap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tree = tmp_path / "toctou_tree"
    tree.mkdir()
    target = tree / "weights.bin"
    target.write_bytes(b"clean")
    outside = tmp_path / "outside_secret.txt"
    outside.write_text("SECRET", encoding="utf-8")

    real_open = os.open
    seen_flags: list[int] = []
    seen_dir_fds: list[int | None] = []

    def racing_open(
        path: str | os.PathLike[str], flags: int, *args: object, **kwargs: object
    ) -> int:
        dir_fd = kwargs.get("dir_fd")
        if Path(path) == target or (Path(path).name == "weights.bin" and dir_fd is not None):
            seen_flags.append(flags)
            seen_dir_fds.append(dir_fd if isinstance(dir_fd, int) else None)
            # Simulate a TOCTOU swap occurring after traversal and before open().
            target.unlink()
            target.symlink_to(outside)
        return real_open(path, flags, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(os, "open", racing_open)
    with pytest.raises(SymlinkViolationError):
        hash_directory_tree(tree)

    assert len(seen_flags) == 1
    assert seen_flags[0] & os.O_NOFOLLOW
    assert seen_flags[0] & os.O_NONBLOCK
    assert seen_dir_fds[0] is not None


def test_dir_fd_primitives_reject_intermediate_symlinks_and_replace_atomically(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    anchor = tmp_path / "anchor"
    anchor.mkdir()
    outside_dir = tmp_path / "outside_dir"
    outside_dir.mkdir()
    (outside_dir / "secret.txt").write_text("SECRET", encoding="utf-8")

    # Intermediate symlink inside anchor fails open_dir_nofollow & open_subpath_dir_nofollow.
    (anchor / "hop").symlink_to(outside_dir)
    with pytest.raises(SymlinkViolationError):
        open_dir_nofollow(anchor / "hop" / "nested", create=True, anchor_root=anchor)

    root_fd = open_dir_nofollow(anchor)
    try:
        with pytest.raises(SymlinkViolationError):
            open_subpath_dir_nofollow(root_fd, ["hop"], create=False)
    finally:
        os.close(root_fd)

    # Lexical escape outside anchor_root fails closed.
    with pytest.raises(PathContainmentError):
        open_dir_nofollow(outside_dir, anchor_root=anchor)

    # TOCTOU intermediate directory symlink swap during hash_directory_tree fails closed.
    src_tree = tmp_path / "src_tree"
    (src_tree / "sub").mkdir(parents=True)
    (src_tree / "sub" / "a.txt").write_text("ok", encoding="utf-8")
    real_open = os.open

    def swap_subdir_open(
        path: str | os.PathLike[str], flags: int, *args: object, **kwargs: object
    ) -> int:
        if Path(path).name == "sub" and kwargs.get("dir_fd") is not None:
            (src_tree / "sub" / "a.txt").unlink()
            (src_tree / "sub").rmdir()
            (src_tree / "sub").symlink_to(outside_dir)
        return real_open(path, flags, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(os, "open", swap_subdir_open)
    with pytest.raises(SymlinkViolationError):
        hash_directory_tree(src_tree)
    monkeypatch.undo()

    # copy_tree_nofollow copies regular files & dirs, excludes patterns, and rejects symlinks.
    clean_src = tmp_path / "clean_src"
    (clean_src / "nested").mkdir(parents=True)
    (clean_src / ".git").mkdir()
    (clean_src / ".git" / "ignored").write_text("skip", encoding="utf-8")
    (clean_src / "nested" / "model.py").write_text("x = 1\n", encoding="utf-8")
    os.chmod(clean_src / "nested" / "model.py", 0o640)

    clean_dst = anchor / "copied"
    total_bytes, file_count = copy_tree_nofollow(
        clean_src, clean_dst, exclude_dirs=frozenset({".git"}), anchor_root=anchor
    )
    assert file_count == 1
    assert total_bytes == len(b"x = 1\n")
    assert (clean_dst / "nested" / "model.py").read_text(encoding="utf-8") == "x = 1\n"
    assert stat.S_IMODE((clean_dst / "nested" / "model.py").stat().st_mode) == 0o640
    assert not (clean_dst / ".git").exists()

    # atomic_replace_file_nofollow writes with mode and rejects symlinked target.
    src_file = tmp_path / "payload.bin"
    src_file.write_bytes(b"v2-bytes")
    dst_file = anchor / "sub" / "artifact.bin"
    atomic_replace_file_nofollow(src_file, dst_file, anchor_root=anchor, mode=0o444)
    assert dst_file.read_bytes() == b"v2-bytes"
    assert stat.S_IMODE(dst_file.stat().st_mode) == 0o444

    sym_dst = anchor / "sym_artifact.bin"
    sym_dst.symlink_to(outside_dir / "secret.txt")
    with pytest.raises(SymlinkViolationError):
        atomic_replace_file_nofollow(src_file, sym_dst, anchor_root=anchor)

    # atomic_replace_dir_nofollow swaps cleanly and rolls back on replace failure.
    stage_v1 = tmp_path / "stage_v1"
    stage_v1.mkdir()
    (stage_v1 / "weights.bin").write_bytes(b"v1")
    target_dir = anchor / "mirror_latest"
    atomic_replace_dir_nofollow(stage_v1, target_dir, anchor_root=anchor)
    assert (target_dir / "weights.bin").read_bytes() == b"v1"

    stage_v2 = tmp_path / "stage_v2"
    stage_v2.mkdir()
    (stage_v2 / "weights.bin").write_bytes(b"v2")
    real_replace = os.replace
    replace_calls = 0

    def fail_second_replace(
        src: str | os.PathLike[str], dst: str | os.PathLike[str], **kwargs: object
    ) -> None:
        nonlocal replace_calls
        replace_calls += 1
        if replace_calls == 2:
            raise OSError("simulated atomic dir swap failure")
        real_replace(src, dst, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(os, "replace", fail_second_replace)
    with pytest.raises(OSError, match="simulated atomic dir swap failure"):
        atomic_replace_dir_nofollow(stage_v2, target_dir, anchor_root=anchor)
    monkeypatch.undo()
    assert (target_dir / "weights.bin").read_bytes() == b"v1"

    atomic_replace_dir_nofollow(stage_v2, target_dir, anchor_root=anchor)
    assert (target_dir / "weights.bin").read_bytes() == b"v2"


def test_ledger_entry_hash_version_field() -> None:
    entry_v1 = LedgerEntry(
        seq=1,
        kind="eval",
        lab_id="lab-a",
        payload={},
        prev_hash="GENESIS",
        entry_hash="a" * 64,
    )
    assert entry_v1.hash_version == 1
    entry_v2 = LedgerEntry(
        seq=2,
        kind="eval",
        lab_id="lab-a",
        hash_version=2,
        payload={},
        prev_hash="a" * 64,
        entry_hash="b" * 64,
    )
    assert entry_v2.hash_version == 2
    with pytest.raises(ValidationError):
        LedgerEntry(
            seq=3,
            kind="eval",
            lab_id="lab-a",
            hash_version=3,
            payload={},
            prev_hash="b" * 64,
            entry_hash="c" * 64,
        )


def test_lab_paths_keeps_sealed_outside_worktree(tmp_path: Path, tmp_lab_paths: LabPaths) -> None:
    weave_home = tmp_path / "weave_home"
    paths = LabPaths.for_lab("exp-01", weave_home=weave_home)

    assert paths.lab_home == (weave_home / "labs" / "exp-01").resolve()
    assert paths.db_path == paths.lab_home / "lab.db"
    assert paths.policy_path == paths.lab_home / "policy.json"
    assert paths.sealed_dir == paths.lab_home / "sealed"
    assert paths.records_dir == paths.lab_home / "records"
    assert paths.sanitized_records_dir == paths.lab_home / "sanitized_records"
    assert paths.archive_dir == paths.lab_home / "archive"
    assert paths.mirrors_dir == paths.lab_home / "mirrors"
    assert paths.run_dir == paths.lab_home / "run"
    assert paths.scratch_dir == paths.lab_home / "scratch"
    assert paths.git_dir == paths.lab_home / "git"
    assert paths.git_meta_path == paths.lab_home / "git_meta.json"
    assert paths.worktree_dir == paths.lab_home / "worktree"
    assert paths.global_leases_db == (weave_home / "global_leases.db").resolve()

    # Passing lab_home directly under .../labs/<id> infers global_leases_db cleanly.
    inferred = LabPaths(paths.lab_home)
    assert inferred.global_leases_db == paths.global_leases_db

    tmp_lab_paths.ensure_dirs()
    assert stat.S_IMODE(tmp_lab_paths.lab_home.stat().st_mode) == 0o700
    assert stat.S_IMODE(tmp_lab_paths.sealed_dir.stat().st_mode) == 0o700
    assert tmp_lab_paths.mirrors_dir.is_dir()
    assert not tmp_lab_paths.worktree_dir.exists()

    for zone1_path in (
        paths.db_path,
        paths.policy_path,
        paths.sealed_dir,
        paths.records_dir,
        paths.sanitized_records_dir,
        paths.archive_dir,
        paths.mirrors_dir,
        paths.run_dir,
        paths.global_leases_db,
    ):
        assert not zone1_path.is_relative_to(paths.worktree_dir)

    assert not paths.worktree_dir.is_relative_to(paths.sealed_dir)

    with pytest.raises(PathContainmentError):
        LabPaths(paths.lab_home, worktree_dir=paths.lab_home)

    with pytest.raises(PathContainmentError):
        LabPaths(paths.lab_home, worktree_dir=paths.sealed_dir / "nested")

    with pytest.raises(ValueError):
        LabPaths.for_lab("../escape", weave_home=weave_home)


def test_atomic_write_text_writes_with_mode_and_cleans_temp_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "nested" / "policy.json"
    atomic_write_text(target, '{"ok": true}\n', mode=0o600)

    assert target.read_text(encoding="utf-8") == '{"ok": true}\n'
    mode = stat.S_IMODE(target.stat().st_mode)
    assert mode == 0o600
    assert list(target.parent.iterdir()) == [target]

    atomic_write_text(target, '{"ok": false}\n', mode=0o644)
    assert target.read_text(encoding="utf-8") == '{"ok": false}\n'
    assert stat.S_IMODE(target.stat().st_mode) == 0o644

    def _boom(
        src: str | os.PathLike[str],
        dst: str | os.PathLike[str],
        **kwargs: object,
    ) -> None:
        raise OSError("simulated replace failure")

    monkeypatch.setattr(os, "replace", _boom)
    with pytest.raises(OSError, match="simulated replace failure"):
        atomic_write_text(target, '{"ok": "broken"}\n')
    assert target.read_text(encoding="utf-8") == '{"ok": false}\n'
    assert list(target.parent.iterdir()) == [target]


def test_entry_points_registered() -> None:
    tasks = {ep.name: ep.value for ep in importlib.metadata.entry_points(group="weave.tasks")}
    connectors = {
        ep.name: ep.value for ep in importlib.metadata.entry_points(group="weave.connectors")
    }
    agents = {ep.name: ep.value for ep in importlib.metadata.entry_points(group="weave.agents")}

    assert tasks == {
        "seq2function": "weave.tasks.seq2function:TASK",
        "seq2initiation": "weave.tasks.seq2initiation:TASK",
    }
    assert connectors == {
        "local": "weave.connectors.local:LocalConnector",
        "local_gpu": "weave.connectors.local_gpu:LocalMultiGpuConnector",
        "slurm": "weave.connectors.slurm:SlurmConnector",
        "colab": "weave.connectors.colab:ColabConnector",
        "ssh": "weave.connectors.ssh:SshConnector",
    }
    assert agents == {
        "freehand_api": "weave.agents.freehand_api:FreehandApiAdapter",
        "agy": "weave.agents.cli_harnesses:AgyAdapter",
        "claude": "weave.agents.cli_harnesses:ClaudeCodeAdapter",
        "codex": "weave.agents.cli_harnesses:CodexAdapter",
        "freehand": "weave.agents.cli_harnesses:FreehandCliAdapter",
    }
