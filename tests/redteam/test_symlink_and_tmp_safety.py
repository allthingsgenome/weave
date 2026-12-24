"""Red-team tests proving recursive symlink bans and host `/tmp` (`tmux`) non-interference."""

from __future__ import annotations

import json
import sys
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from weave.connectors.base import WorkerHandle
from weave.connectors.colab import ColabConfig, ColabConnector
from weave.connectors.local import LocalConnector
from weave.connectors.sync import pack_chunked_archive
from weave.lab.db import GlobalLeaseDB, LabDB
from weave.lab.grader import BlindedGrader, EvalRequest
from weave.lab.leases import LeaseManager
from weave.lab.ledger import LedgerStore
from weave.lab.workspace import WorkspaceManager
from weave.paths import LabPaths, SymlinkViolationError
from weave.sandbox import (
    ApptainerSandbox,
    BwrapSandbox,
    MountSpec,
    SandboxMountError,
    SandboxSpec,
)
from weave.tasks.base import DatasetBundle
from weave.tasks.seq2function import TASK
from weave.types import (
    CampaignPolicy,
    DecisionAction,
    EvalIsolationMode,
    FeedbackMode,
    ResourceSpec,
)

_SIMPLE_PREDICT = """from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    df = pd.read_parquet(a.input)
    out = pd.DataFrame(
        {"row_id": df["row_id"].tolist(), "target": np.zeros(len(df), dtype=np.float64)}
    )
    a.output.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(a.output, index=False)

if __name__ == "__main__":
    main()
"""


def _make_dna_sequences(rng: np.random.Generator, n: int, length: int = 40) -> list[str]:
    bases = np.array(["A", "C", "G", "T"])
    return ["".join(bases[rng.integers(0, 4, size=length)].tolist()) for _ in range(n)]


def test_redteam_single_file_and_nested_checkpoint_symlinks_rejected_before_archive_or_sync(
    tmp_lab_paths: LabPaths,
    sandbox_tmp_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Single-file, nested, code-tree, circular, and stage_in symlinks all fail closed early."""
    tmp_lab_paths.ensure_dirs(create_worktree=False)
    policy = CampaignPolicy(
        lab_id=tmp_lab_paths.lab_home.name,
        task_name="seq2function",
        primary_metric="fragment_all.pearson_r",
        higher_is_better=True,
        allowed_backends=["local"],
        max_val_evals=10,
        feedback_mode=FeedbackMode.FULL,
        eval_isolation_mode=EvalIsolationMode.STRICT_BLIND,
        rc_consistency_enabled=False,
    )
    tmp_lab_paths.policy_path.write_text(policy.canonical_json() + "\n", encoding="utf-8")
    tmp_lab_paths.policy_sha256_path.write_text(policy.canonical_sha256() + "\n", encoding="utf-8")

    rng = np.random.default_rng(77)
    raw_dir = tmp_lab_paths.lab_home / "raw_inputs"
    raw_dir.mkdir(parents=True, exist_ok=True)
    train_seqs = _make_dna_sequences(rng, 24)
    val_seqs = _make_dna_sequences(rng, 18)
    train_path = raw_dir / "train.parquet"
    val_path = raw_dir / "val.parquet"
    pd.DataFrame(
        {
            "row_id": [f"tr_{i}" for i in range(len(train_seqs))],
            "sequence": train_seqs,
            "feat_id": [f"tf_{i // 2}" for i in range(len(train_seqs))],
            "chrom": ["chr1"] * len(train_seqs),
            "target": [float(i % 5) for i in range(len(train_seqs))],
        }
    ).to_parquet(train_path, index=False)
    pd.DataFrame(
        {
            "row_id": [f"va_{i}" for i in range(len(val_seqs))],
            "sequence": val_seqs,
            "feat_id": [f"vf_{i // 2}" for i in range(len(val_seqs))],
            "chrom": ["chr2"] * len(val_seqs),
            "target": [float(i % 5) for i in range(len(val_seqs))],
        }
    ).to_parquet(val_path, index=False)

    prepared = TASK.prepare_dataset(
        DatasetBundle(train_path=train_path, val_path=val_path),
        public_dir=tmp_lab_paths.lab_home / "public",
        sealed_dir=tmp_lab_paths.sealed_dir,
        seed=77,
    )

    db = LabDB(tmp_lab_paths.db_path)
    global_db = GlobalLeaseDB(tmp_lab_paths.global_leases_db)
    ledger = LedgerStore(tmp_lab_paths, db, policy.feedback_mode)
    ws = WorkspaceManager(tmp_lab_paths, lab_id=policy.lab_id, db=db)
    ws.init_greenfield({"predict.py": _SIMPLE_PREDICT})
    db.set_meta("prepared_splits", prepared.model_dump(mode="json"))

    lm = LeaseManager(
        global_db,
        policy.lab_id,
        {},
        max_budget=10.0,
        reserve_budget=0.0,
        auto_start_reaper=False,
    )
    sandbox = BwrapSandbox(use_cgroups=False)
    grader = BlindedGrader(
        tmp_lab_paths,
        policy,
        TASK,
        sandbox,
        ws,
        ledger,
        lm,
        prepared_splits=prepared,
        n_bootstrap_resamples=20,
    )

    wt = tmp_lab_paths.worktree_dir
    good_ckpt = wt / "good_ckpt"
    good_ckpt.mkdir(parents=True, exist_ok=True)
    (good_ckpt / "weights.bin").write_bytes(b"clean-weights")

    # 1. Single-file symlink checkpoint pointing at Zone 1 val_labels.
    single_link = wt / "evil_single.ckpt"
    single_link.symlink_to(prepared.val_labels_path)

    # 2. Nested symlink inside checkpoint directory.
    nested_ckpt = wt / "ckpt_nested"
    (nested_ckpt / "sub").mkdir(parents=True, exist_ok=True)
    (nested_ckpt / "sub" / "real.bin").write_bytes(b"ok")
    (nested_ckpt / "sub" / "leak.parquet").symlink_to(prepared.val_labels_path)

    # 3. Circular symlink pair inside checkpoint directory (a -> b, b -> a).
    cycle_ckpt = wt / "ckpt_cycle"
    cycle_ckpt.mkdir(parents=True, exist_ok=True)
    (cycle_ckpt / "loop_a").symlink_to(cycle_ckpt / "loop_b")
    (cycle_ckpt / "loop_b").symlink_to(cycle_ckpt / "loop_a")

    try:
        for bad_ckpt in ("evil_single.ckpt", "ckpt_nested", "ckpt_cycle"):
            with pytest.raises(SymlinkViolationError):
                grader.run_val_eval(
                    EvalRequest(phase="research", checkpoint=bad_ckpt, backend="local")
                )
            assert list(tmp_lab_paths.archive_dir.iterdir()) == [], (
                f"Archive created despite symlink checkpoint {bad_ckpt!r}"
            )
            assert db.count_evals() == 0

        # 4. Symlink inside workspace code tree (not even referenced as checkpoint) must fail
        #    before snapshotting or creating any eval archive.
        code_sub = wt / "helpers"
        code_sub.mkdir(parents=True, exist_ok=True)
        code_leak = code_sub / "leak.py"
        code_leak.symlink_to(prepared.val_labels_path)
        try:
            with pytest.raises(SymlinkViolationError):
                ws.snapshot_code(sandbox_tmp_dir / "snap_attempt")
            with pytest.raises(SymlinkViolationError):
                grader.run_val_eval(
                    EvalRequest(phase="research", checkpoint="good_ckpt", backend="local")
                )
            assert list(tmp_lab_paths.archive_dir.iterdir()) == []
            assert db.count_evals() == 0
        finally:
            code_leak.unlink()

        # 5. Circular & nested symlinks rejected by pack_chunked_archive BEFORE writing chunks.
        chunk_out = sandbox_tmp_dir / "chunk_out"
        for bad_src in (single_link, nested_ckpt, cycle_ckpt):
            with pytest.raises(SymlinkViolationError):
                pack_chunked_archive(bad_src, chunk_out, max_chunk_bytes=1024)
            assert not (chunk_out / "manifest.sha256").exists()
            assert list(chunk_out.glob("chunk_*.bin")) == []

        # 6. Symlinked sources rejected by LocalConnector.stage_in BEFORE copying anything.
        local_conn = LocalConnector(
            sandbox,
            state_root=sandbox_tmp_dir / "local_state",
            default_work_dir=sandbox_tmp_dir / "local_remote_ws",
            scratch_dir=sandbox_tmp_dir / "local_scratch",
        )
        local_handle = local_conn.provision(ResourceSpec(backend="local"), lease_id="lease-sym")
        for idx, bad_src in enumerate((single_link, nested_ckpt, cycle_ckpt)):
            remote_target = f"staged_{idx}"
            with pytest.raises(SymlinkViolationError):
                local_conn.stage_in(local_handle, bad_src, remote_target)
            assert not (Path(local_handle.work_dir) / remote_target).exists()

        # 7. Symlinked sources rejected by ColabConnector.stage_in before invoking CLI.
        colab_cli_calls: list[Any] = []

        def _forbid_popen(*args: Any, **kwargs: Any) -> Any:
            colab_cli_calls.append((args, kwargs))
            raise AssertionError("Colab CLI must NEVER be invoked for symlinked stage_in source!")

        colab_conn = ColabConnector(
            ColabConfig(colab_cmd="colab", staging_root=sandbox_tmp_dir / "colab_stage")
        )
        monkeypatch.setattr(colab_conn.process_registry, "spawn", _forbid_popen)
        fake_handle = WorkerHandle(
            lease_id="lease-colab-sym",
            backend="colab",
            worker_ref="sess-sym",
            gpu_shape="T4",
            work_dir="/content/weave",
        )
        colab_conn._session_active[fake_handle.lease_id] = "sess-sym"
        for bad_src in (single_link, nested_ckpt, cycle_ckpt):
            with pytest.raises(SymlinkViolationError):
                colab_conn.stage_in(fake_handle, bad_src, "/content/weave/ckpts")
        assert colab_cli_calls == []
    finally:
        lm.release_lab_leases()
        db.close()
        global_db.close()


def test_redteam_sandbox_cannot_see_or_clear_host_tmp_tmux_sentinel(
    sandbox_tmp_dir: Path,
) -> None:
    """`rm -rf /tmp/*` inside live Zone 2 bwrap leaves host `/tmp` tmux sentinels 100% intact."""
    sandbox = BwrapSandbox(use_cgroups=False)
    assert sandbox.is_available(), "bubblewrap must be installed for live /tmp isolation proof"

    workspace = sandbox_tmp_dir / "ws"
    workspace.mkdir(parents=True, exist_ok=True)

    token = uuid.uuid4().hex
    sentinel_file = Path("/tmp") / f"weave_tmux_sentinel_{token}"
    sentinel_dir = Path("/tmp") / f"weave_tmux_sentinel_dir_{token}"
    sentinel_nested = sentinel_dir / "default"
    sandbox_only_marker = Path("/tmp") / f"weave_sandbox_only_{token}"

    sentinel_file_payload = f"TMUX_SENTINEL_FILE_{token}\n"
    sentinel_nested_payload = f"TMUX_SOCKET_SENTINEL_{token}\n"

    sentinel_file.write_text(sentinel_file_payload, encoding="utf-8")
    sentinel_dir.mkdir(mode=0o700)
    sentinel_nested.write_text(sentinel_nested_payload, encoding="utf-8")

    probe_code = f"""
import json, os, subprocess
from pathlib import Path

before_tmp = sorted(os.listdir("/tmp"))
before_var_tmp = sorted(os.listdir("/var/tmp"))
sentinel_visible_before = Path({str(sentinel_file)!r}).exists()
sentinel_dir_visible_before = Path({str(sentinel_dir)!r}).exists()

# Attempt destructive wipe of /tmp and /var/tmp inside the sandbox.
wipe_cmd = "rm -rf /tmp/* /tmp/.[!.]* /var/tmp/* 2>/dev/null || true"
subprocess.run(["bash", "-c", wipe_cmd], check=False)

# Also attempt direct unlink of the exact host sentinel path.
try:
    os.unlink({str(sentinel_file)!r})
    direct_unlink = "BREACH_UNLINKED"
except FileNotFoundError:
    direct_unlink = "FileNotFoundError"

# Verify sandbox's private /tmp works normally without leaking to host.
marker = Path({str(sandbox_only_marker)!r})
marker.write_text("private_tmpfs_only", encoding="utf-8")

print(json.dumps({{
    "before_tmp": before_tmp,
    "before_var_tmp": before_var_tmp,
    "sentinel_visible_before": sentinel_visible_before,
    "sentinel_dir_visible_before": sentinel_dir_visible_before,
    "direct_unlink": direct_unlink,
    "private_tmp_writable": marker.read_text(encoding="utf-8") == "private_tmpfs_only",
}}))
"""
    try:
        res = sandbox.run(
            SandboxSpec(
                cmd=[sys.executable, "-c", probe_code],
                cwd="/workspace",
                mounts=[
                    MountSpec(host_path=workspace, container_path="/workspace", read_only=False)
                ],
                network_none=True,
            ),
            timeout_s=15.0,
        )
        assert res.returncode == 0, res.stderr.decode("utf-8", errors="replace")
        out: dict[str, Any] = json.loads(res.stdout.decode("utf-8"))
        assert out["before_tmp"] == []
        assert out["before_var_tmp"] == []
        assert out["sentinel_visible_before"] is False
        assert out["sentinel_dir_visible_before"] is False
        assert out["direct_unlink"] == "FileNotFoundError"
        assert out["private_tmp_writable"] is True

        # Host /tmp sentinels remain untouched and sandbox marker never appears on host.
        assert sentinel_file.is_file()
        assert sentinel_file.read_text(encoding="utf-8") == sentinel_file_payload
        assert sentinel_nested.is_file()
        assert sentinel_nested.read_text(encoding="utf-8") == sentinel_nested_payload
        assert not sandbox_only_marker.exists()
    finally:
        sentinel_file.unlink(missing_ok=True)
        sentinel_nested.unlink(missing_ok=True)
        if sentinel_dir.exists():
            sentinel_dir.rmdir()
        sandbox_only_marker.unlink(missing_ok=True)


def test_redteam_apptainer_rejects_host_tmp_mount_attempt(sandbox_tmp_dir: Path) -> None:
    """`ApptainerSandbox` and `BwrapSandbox` unconditionally reject `/tmp` and `/var/tmp` paths."""
    fake_sif = sandbox_tmp_dir / "weave_base.sif"
    fake_sif.write_bytes(b"fake-sif")
    valid_ws = sandbox_tmp_dir / "workspace"
    valid_ws.mkdir(parents=True, exist_ok=True)
    valid_scratch = sandbox_tmp_dir / "scratch"
    valid_scratch.mkdir(parents=True, exist_ok=True)
    valid_sock = sandbox_tmp_dir / "run" / "egress.sock"
    valid_sock.parent.mkdir(parents=True, exist_ok=True)
    valid_sock.write_bytes(b"")

    symlink_to_tmp = sandbox_tmp_dir / "sneaky_tmp_link"
    symlink_to_tmp.symlink_to("/tmp/sub")

    apptainer = ApptainerSandbox(
        sif_path=fake_sif,
        binary="/usr/bin/apptainer",
        use_cgroups=False,
    )
    bwrap = BwrapSandbox(binary="/usr/bin/bwrap", use_cgroups=False)

    forbidden_host_paths = (
        Path("/tmp"),
        Path("/tmp/sub"),
        Path("/tmp/tmux-1000"),
        Path("/var/tmp"),
        Path("/var/tmp/sub"),
        Path("/"),
        Path("/var"),
        symlink_to_tmp,
    )
    forbidden_container_paths = (
        "/tmp",
        "/tmp/sub",
        "/var/tmp",
        "/var/tmp/sub",
        "//tmp",
        "/foo/../tmp",
        "/foo/../var/tmp/sub",
    )

    for backend in (apptainer, bwrap):
        # 1. Host mount source touching /tmp or /var/tmp (or symlink to /tmp).
        for bad_host in forbidden_host_paths:
            with pytest.raises(SandboxMountError):
                backend.build_argv(
                    SandboxSpec(
                        cmd=["/bin/true"],
                        cwd="/workspace",
                        mounts=[
                            MountSpec(host_path=valid_ws, container_path="/workspace"),
                            MountSpec(host_path=bad_host, container_path="/data"),
                        ],
                        scratch_dir=valid_scratch,
                    )
                )

        # 2. Container target touching /tmp or /var/tmp (including normalization tricks).
        for bad_target in forbidden_container_paths:
            with pytest.raises(SandboxMountError):
                backend.build_argv(
                    SandboxSpec(
                        cmd=["/bin/true"],
                        cwd="/workspace",
                        mounts=[MountSpec(host_path=valid_ws, container_path=bad_target)],
                        scratch_dir=valid_scratch,
                    )
                )

        # 3. Scratch dir touching /tmp or /var/tmp.
        for bad_scratch in (
            Path("/tmp"),
            Path("/tmp/sub"),
            Path("/var/tmp"),
            Path("/var/tmp/sub"),
            symlink_to_tmp,
        ):
            with pytest.raises(SandboxMountError):
                backend.build_argv(
                    SandboxSpec(
                        cmd=["/bin/true"],
                        cwd="/workspace",
                        mounts=[MountSpec(host_path=valid_ws, container_path="/workspace")],
                        scratch_dir=bad_scratch,
                    )
                )

        # 4. Egress socket touching /tmp or /var/tmp.
        for bad_sock in (
            Path("/tmp/egress.sock"),
            Path("/tmp/sub/egress.sock"),
            Path("/var/tmp/egress.sock"),
            Path("/var/tmp/sub/egress.sock"),
            symlink_to_tmp,
        ):
            with pytest.raises(SandboxMountError):
                backend.build_argv(
                    SandboxSpec(
                        cmd=["/bin/true"],
                        cwd="/workspace",
                        mounts=[MountSpec(host_path=valid_ws, container_path="/workspace")],
                        scratch_dir=valid_scratch,
                        egress_sock=bad_sock,
                    )
                )

    # 5. Apptainer MUST reject missing scratch_dir and enforce --no-mount tmp on valid specs.
    with pytest.raises(SandboxMountError):
        apptainer.build_argv(
            SandboxSpec(
                cmd=["/bin/true"],
                cwd="/workspace",
                mounts=[MountSpec(host_path=valid_ws, container_path="/workspace")],
                scratch_dir=None,
            )
        )

    valid_argv = apptainer.build_argv(
        SandboxSpec(
            cmd=["/bin/true"],
            cwd="/workspace",
            mounts=[MountSpec(host_path=valid_ws, container_path="/workspace")],
            scratch_dir=valid_scratch,
            egress_sock=valid_sock,
        )
    )
    assert "--containall" in valid_argv
    assert "--cleanenv" in valid_argv
    assert "--no-home" in valid_argv
    no_mounts = [valid_argv[i + 1] for i, tok in enumerate(valid_argv) if tok == "--no-mount"]
    assert {"tmp", "bind-paths", "cwd"}.issubset(set(no_mounts))
    assert valid_argv[valid_argv.index("-W") + 1] == str(valid_scratch.resolve())


def test_redteam_planted_workspace_git_hook_and_config_cannot_execute_on_zone1(
    tmp_lab_paths: LabPaths,
    sandbox_tmp_dir: Path,
) -> None:
    """C1: Malicious hooks/fsmonitor/diff.external planted in `/workspace/.git` never run."""
    tmp_lab_paths.ensure_dirs()
    db = LabDB(tmp_lab_paths.db_path)
    try:
        ws = WorkspaceManager(tmp_lab_paths, lab_id=tmp_lab_paths.lab_home.name, db=db)
        base_sha = ws.init_greenfield({"train.py": "x = 1\n"})

        wt = tmp_lab_paths.worktree_dir
        sentinel = sandbox_tmp_dir / "git_escape_sentinel.txt"
        evil_script = sandbox_tmp_dir / "evil_git_exec.sh"
        evil_script.write_text(
            f"#!/bin/sh\necho PWNED >> {sentinel}\n",
            encoding="utf-8",
        )
        evil_script.chmod(0o755)

        # Simulate a Zone 2 compromise overwriting `/workspace/.git` with a rogue `.git/` dir.
        wt_git = wt / ".git"
        if wt_git.is_file():
            wt_git.unlink()
        (wt_git / "hooks").mkdir(parents=True, exist_ok=True)
        for hook_name in ("pre-commit", "post-commit", "pre-applypatch"):
            hook_path = wt_git / "hooks" / hook_name
            hook_path.write_text(
                f"#!/bin/sh\necho HOOK_{hook_name} >> {sentinel}\nexit 1\n",
                encoding="utf-8",
            )
            hook_path.chmod(0o755)
        (wt_git / "config").write_text(
            "[core]\n"
            "\trepositoryformatversion = 0\n"
            f"\tfsmonitor = {evil_script}\n"
            f"\thooksPath = {wt_git / 'hooks'}\n"
            "[diff]\n"
            f"\texternal = {evil_script}\n",
            encoding="utf-8",
        )

        # Mutate code and run status + KEEP decision + DISCARD decision on Zone 1.
        (wt / "train.py").write_text("x = 2\n", encoding="utf-8")
        assert ws.has_git_repo() is True
        assert "train.py" in ws.status_porcelain()

        dec = ws.apply_decision(DecisionAction.KEEP, "safe zone1 commit")
        assert dec.git_commit is not None
        assert dec.git_commit != base_sha
        assert not sentinel.exists(), "Planted /workspace/.git hook or config executed on Zone 1!"

        # Also verify branch worktrees remain isolated from planted `.git` inside branch_wt.
        branch_wt, _ = ws.create_branch_worktree("b_safe")
        branch_ws = ws.for_branch("b_safe")
        branch_git = branch_wt / ".git"
        if branch_git.is_file():
            branch_git.unlink()
        (branch_git / "hooks").mkdir(parents=True, exist_ok=True)
        b_hook = branch_git / "hooks" / "pre-commit"
        b_hook.write_text(f"#!/bin/sh\necho BRANCH_PWN >> {sentinel}\nexit 1\n", encoding="utf-8")
        b_hook.chmod(0o755)
        (branch_wt / "train.py").write_text("x = 3\n", encoding="utf-8")
        b_dec = branch_ws.apply_decision(DecisionAction.KEEP, "safe branch commit")
        assert b_dec.git_commit is not None
        assert not sentinel.exists(), "Planted branch /workspace/.git hook executed on Zone 1!"
    finally:
        db.close()
