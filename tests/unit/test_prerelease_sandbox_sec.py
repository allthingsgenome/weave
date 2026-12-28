"""Pre-release security hardening regression tests (Waves 1 + 2: H1, H2, H3, M1, M2, L1-L3)."""

from __future__ import annotations

import asyncio
import hmac
import json
import logging
import os
import shutil
import socket
import stat
import sys
import threading
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

import weave
from weave.lab.broker import (
    LabControlClient,
    LabControlServer,
    control_token_path_for,
    read_control_token,
)
from weave.lab.db import LabDB
from weave.lab.egress import HostEgressProxy, HostLlmRelay
from weave.lab.workspace import (
    EXCLUDED_WORKSPACE_DIRS,
    WorkspaceManager,
    resolve_workspace_stage_excludes,
)
from weave.paths import (
    LabPaths,
    PathContainmentError,
    SymlinkViolationError,
    atomic_write_text,
)
from weave.sandbox import (
    ApptainerSandbox,
    BwrapSandbox,
    MountSpec,
    ResourceLimits,
    SandboxMountError,
    SandboxSpec,
    SandboxUnavailableError,
    wrap_argv_with_cgroups,
)
from weave.types import DecisionAction, EgressProfile, TurnEvent

# ---------------------------------------------------------------------------
# H1: atomic_write_text dir_fd / O_NOFOLLOW + anchor_root hardening
# ---------------------------------------------------------------------------


def test_h1_atomic_write_text_rejects_parent_and_leaf_symlinks_and_anchor_escapes(
    tmp_path: Path,
) -> None:
    anchor = tmp_path / "worktree"
    anchor.mkdir()
    outside = tmp_path / "outside_zone1"
    outside.mkdir()
    secret = outside / "policy.json"
    secret.write_text('{"sealed": true}\n', encoding="utf-8")

    # 1. Symlinked parent directory (unanchored and anchored) must fail closed.
    sym_parent = anchor / ".weave_agent"
    sym_parent.symlink_to(outside)
    with pytest.raises(SymlinkViolationError):
        atomic_write_text(sym_parent / "policy.json", "pwned\n")
    with pytest.raises(SymlinkViolationError):
        atomic_write_text(sym_parent / "policy.json", "pwned\n", anchor_root=anchor)
    with pytest.raises(SymlinkViolationError):
        atomic_write_text(sym_parent / "nested" / "out.txt", "pwned\n", anchor_root=anchor)
    assert secret.read_text(encoding="utf-8") == '{"sealed": true}\n'
    assert not (outside / "nested").exists()

    # 2. Symlink at leaf destination must fail closed without touching target.
    sym_leaf = anchor / "leaf_link.txt"
    sym_leaf.symlink_to(secret)
    with pytest.raises(SymlinkViolationError):
        atomic_write_text(sym_leaf, "overwritten\n", anchor_root=anchor)
    assert secret.read_text(encoding="utf-8") == '{"sealed": true}\n'

    # 3. Lexical escapes & '..' traversal & NUL bytes must fail closed.
    with pytest.raises(PathContainmentError):
        atomic_write_text(outside / "escape.txt", "bad\n", anchor_root=anchor)
    with pytest.raises(PathContainmentError):
        atomic_write_text(anchor / "sub" / ".." / "escape.txt", "bad\n", anchor_root=anchor)
    with pytest.raises(PathContainmentError):
        atomic_write_text(Path(str(anchor) + "/bad\x00.txt"), "bad\n", anchor_root=anchor)

    # 4. Legitimate nested writes succeed with 0o600 default and explicit modes.
    rel_target = Path("memory/notes/eda.md")
    atomic_write_text(rel_target, "# EDA\n", anchor_root=anchor)
    full_target = anchor / rel_target
    assert full_target.read_text(encoding="utf-8") == "# EDA\n"
    assert stat.S_IMODE(full_target.stat().st_mode) == 0o600

    # Replacing an existing 0o444 read-only file succeeds atomically.
    ro_target = anchor / "readonly.json"
    atomic_write_text(ro_target, '{"v":1}\n', mode=0o444, anchor_root=anchor)
    assert stat.S_IMODE(ro_target.stat().st_mode) == 0o444
    atomic_write_text(ro_target, '{"v":2}\n', mode=0o444, anchor_root=anchor)
    assert ro_target.read_text(encoding="utf-8") == '{"v":2}\n'
    assert stat.S_IMODE(ro_target.stat().st_mode) == 0o444


def test_h1_atomic_write_text_uses_dir_fd_and_o_nofollow_against_toctou_swap(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    anchor = tmp_path / "worktree"
    (anchor / "memory").mkdir(parents=True)
    outside = tmp_path / "outside"
    outside.mkdir()
    target = anchor / "memory" / "eda.md"

    real_open = os.open
    observed_temp_flags: list[tuple[int, int | None]] = []

    def inspecting_open(
        path: str | os.PathLike[str], flags: int, *args: object, **kwargs: object
    ) -> int:
        dir_fd = kwargs.get("dir_fd")
        if isinstance(path, str) and path.startswith(".eda.md.") and path.endswith(".tmp"):
            observed_temp_flags.append((flags, dir_fd if isinstance(dir_fd, int) else None))
        return real_open(path, flags, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(os, "open", inspecting_open)
    atomic_write_text(target, "safe content\n", mode=0o644, anchor_root=anchor)
    monkeypatch.undo()

    assert len(observed_temp_flags) == 1
    flags, dir_fd = observed_temp_flags[0]
    assert flags & os.O_WRONLY
    assert flags & os.O_CREAT
    assert flags & os.O_EXCL
    assert flags & os.O_NOFOLLOW
    assert dir_fd is not None
    assert target.read_text(encoding="utf-8") == "safe content\n"

    # Simulate TOCTOU swap of parent dir between caller check and open_dir_nofollow.
    def racing_open(
        path: str | os.PathLike[str], flags: int, *args: object, **kwargs: object
    ) -> int:
        if path == "memory" and kwargs.get("dir_fd") is not None:
            (anchor / "memory" / "eda.md").unlink()
            (anchor / "memory").rmdir()
            (anchor / "memory").symlink_to(outside)
        return real_open(path, flags, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(os, "open", racing_open)
    with pytest.raises(SymlinkViolationError):
        atomic_write_text(target, "raced\n", anchor_root=anchor)
    assert not (outside / "eda.md").exists()


# ---------------------------------------------------------------------------
# H2: _clean_non_preserved_untracked TOCTOU delete & .weaveignore FIFO DoS
# ---------------------------------------------------------------------------


def test_h2_clean_non_preserved_untracked_blocks_toctou_symlink_delete_and_rmdir(
    tmp_lab_paths: LabPaths,
    sandbox_tmp_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tmp_lab_paths.ensure_dirs()
    ws = WorkspaceManager(tmp_lab_paths, lab_id=tmp_lab_paths.lab_home.name)
    ws.init_greenfield({"train.py": "x = 1\n"})
    wt = tmp_lab_paths.worktree_dir

    # Normal cleanup: deletes nested untracked files & prunes empty dirs, preserves memory/ etc.
    (wt / "scratch" / "sub").mkdir(parents=True)
    (wt / "scratch" / "sub" / "tmp.txt").write_text("remove me\n", encoding="utf-8")
    (wt / "memory").mkdir(exist_ok=True)
    (wt / "memory" / "notes.md").write_text("keep me\n", encoding="utf-8")
    outside_target = sandbox_tmp_dir / "external_keep.txt"
    outside_target.write_text("do not delete\n", encoding="utf-8")
    (wt / "dangling_or_external_link").symlink_to(outside_target)

    ws.apply_decision(
        DecisionAction.DISCARD,
        "reset workspace",
        eval_id=None,
        promote=False,
        primary_metric="fragment_all.pearson_r",
        higher_is_better=True,
    )
    assert not (wt / "scratch").exists()
    assert not os.path.lexists(wt / "dangling_or_external_link")
    assert outside_target.read_text(encoding="utf-8") == "do not delete\n"
    assert (wt / "memory" / "notes.md").read_text(encoding="utf-8") == "keep me\n"

    # TOCTOU attack: untracked directory `d/victim.json` is swapped to symlink -> outside_dir
    # AFTER `git ls-files` runs and BEFORE `_clean_non_preserved_untracked` traverses `d`.
    zone1_victim_dir = sandbox_tmp_dir / "zone1_victim"
    zone1_victim_dir.mkdir()
    victim_file = zone1_victim_dir / "victim.json"
    victim_file.write_text("CRITICAL_ZONE1_DATA\n", encoding="utf-8")

    (wt / "raced_dir").mkdir()
    (wt / "raced_dir" / "victim.json").write_text("decoy\n", encoding="utf-8")

    real_open = os.open

    def racing_open(
        path: str | os.PathLike[str], flags: int, *args: object, **kwargs: object
    ) -> int:
        if path == "raced_dir" and kwargs.get("dir_fd") is not None:
            (wt / "raced_dir" / "victim.json").unlink()
            (wt / "raced_dir").rmdir()
            (wt / "raced_dir").symlink_to(zone1_victim_dir)
        return real_open(path, flags, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(os, "open", racing_open)
    with pytest.raises(SymlinkViolationError):
        ws._clean_non_preserved_untracked(wt)
    monkeypatch.undo()

    # Zone 1 victim file MUST remain completely untouched!
    assert victim_file.exists()
    assert victim_file.read_text(encoding="utf-8") == "CRITICAL_ZONE1_DATA\n"


def test_h2_resolve_workspace_stage_excludes_rejects_fifo_and_symlink_without_blocking(
    tmp_path: Path,
) -> None:
    wt_fifo = tmp_path / "wt_fifo"
    wt_fifo.mkdir()
    os.mkfifo(wt_fifo / ".weaveignore")

    t0 = time.monotonic()
    excludes_fifo = resolve_workspace_stage_excludes(wt_fifo)
    elapsed = time.monotonic() - t0
    assert elapsed < 2.0
    assert excludes_fifo == EXCLUDED_WORKSPACE_DIRS

    # Symlinked .weaveignore pointing to external file must NOT be followed.
    outside = tmp_path / "external_ignore.txt"
    outside.write_text("secret_pattern/\n", encoding="utf-8")
    wt_sym = tmp_path / "wt_sym"
    wt_sym.mkdir()
    (wt_sym / ".weaveignore").symlink_to(outside)
    excludes_sym = resolve_workspace_stage_excludes(wt_sym)
    assert "secret_pattern" not in excludes_sym
    assert excludes_sym == EXCLUDED_WORKSPACE_DIRS

    # Directory at .weaveignore must be safely ignored.
    wt_dir = tmp_path / "wt_dir"
    (wt_dir / ".weaveignore").mkdir(parents=True)
    assert resolve_workspace_stage_excludes(wt_dir) == EXCLUDED_WORKSPACE_DIRS

    # Valid regular .weaveignore continues working normally.
    wt_ok = tmp_path / "wt_ok"
    wt_ok.mkdir()
    (wt_ok / ".weaveignore").write_text("# comment\nruns/\n*.ckpt\n", encoding="utf-8")
    excludes_ok = resolve_workspace_stage_excludes(wt_ok)
    assert "runs" in excludes_ok
    assert "*.ckpt" in excludes_ok


# ---------------------------------------------------------------------------
# H3 + M2 + L1: ApptainerSandbox, BwrapSandbox, cgroups, weave_sandbox_base.def
# ---------------------------------------------------------------------------


def test_h3_m2_apptainer_no_eval_no_mount_hostfs_home_tmp_and_apptainerenv(
    monkeypatch: pytest.MonkeyPatch,
    sandbox_tmp_dir: Path,
) -> None:
    fake_sif = sandbox_tmp_dir / "base.sif"
    fake_sif.write_bytes(b"fake-sif")
    scratch_dir = sandbox_tmp_dir / "scratch"
    ws = sandbox_tmp_dir / "workspace"
    ws.mkdir()

    monkeypatch.setenv("APPTAINERENV_HOST_POISON", "evil")
    monkeypatch.setenv("LD_PRELOAD", "/tmp/evil.so")

    backend = ApptainerSandbox(
        sif_path=fake_sif,
        binary="/usr/bin/apptainer",
        bind_python_runtime=False,
        use_cgroups=False,
    )
    secret_token = "broker-tok-secret-value-12345"
    spec = SandboxSpec(
        cmd=["/bin/true"],
        cwd="/workspace",
        mounts=[MountSpec(host_path=ws, container_path="/workspace", read_only=False)],
        env={
            "WEAVE_BROKER_TOKEN": secret_token,
            "COMMA_ATTACK": "1,LD_PRELOAD=/workspace/evil.so",
            "EVAL_ATTACK": "$(echo PWNED_EVAL)",
        },
        scratch_dir=scratch_dir,
    )

    argv = backend.build_argv(spec)
    assert "--no-eval" in argv
    assert "--no-home" in argv
    assert argv[argv.index("--home") + 1] == ":/tmp"
    no_mounts = [argv[i + 1] for i, tok in enumerate(argv) if tok == "--no-mount"]
    assert {"bind-paths", "cwd", "tmp", "hostfs"}.issubset(set(no_mounts))

    # Zero --env flags and zero secret leakage in argv (/proc/<pid>/cmdline).
    assert "--env" not in argv
    assert not any(secret_token in tok for tok in argv)
    assert not any("LD_PRELOAD" in tok for tok in argv)

    launcher_env = backend.build_launcher_env(spec)
    assert "APPTAINERENV_HOST_POISON" not in launcher_env
    assert "LD_PRELOAD" not in launcher_env
    assert "APPTAINERENV_HOME" not in launcher_env
    assert launcher_env["APPTAINERENV_TMPDIR"] == "/tmp"
    assert launcher_env["APPTAINERENV_WEAVE_BROKER_TOKEN"] == secret_token
    assert launcher_env["APPTAINERENV_COMMA_ATTACK"] == "1,LD_PRELOAD=/workspace/evil.so"
    assert launcher_env["APPTAINERENV_EVAL_ATTACK"] == "$(echo PWNED_EVAL)"

    container_env = backend.build_container_env(spec)
    assert container_env["HOME"] == "/tmp"
    assert container_env["TMPDIR"] == "/tmp"

    # Custom HOME is validated and passed via --home :<path>; delimiter injection rejected.
    custom_home_spec = SandboxSpec(
        cmd=["/bin/true"],
        cwd="/workspace",
        mounts=[MountSpec(host_path=ws, container_path="/workspace", read_only=False)],
        env={"HOME": "/workspace"},
        scratch_dir=scratch_dir,
    )
    custom_argv = backend.build_argv(custom_home_spec)
    assert custom_argv[custom_argv.index("--home") + 1] == ":/workspace"

    bad_home_spec = SandboxSpec(
        cmd=["/bin/true"],
        cwd="/workspace",
        mounts=[MountSpec(host_path=ws, container_path="/workspace", read_only=False)],
        env={"HOME": "/tmp:/host"},
        scratch_dir=scratch_dir,
    )
    with pytest.raises(SandboxMountError):
        backend.build_argv(bad_home_spec)


def test_h3_m2_apptainer_live_blocks_comma_injection_shell_eval_and_sets_home_tmp(
    sandbox_tmp_dir: Path,
) -> None:
    candidate_sifs: list[Path] = []
    if os.environ.get("WEAVE_SANDBOX_SIF"):
        candidate_sifs.append(Path(os.environ["WEAVE_SANDBOX_SIF"]))
    apptainer_dir = Path.home() / "containers" / "apptainer"
    if apptainer_dir.is_dir():
        candidate_sifs.extend(sorted(apptainer_dir.glob("*.sif")))
    sif = next((p for p in candidate_sifs if p.is_file()), None)
    if sif is None or shutil.which("apptainer") is None:
        pytest.skip("Apptainer binary or local SIF unavailable for live H3/M2 verification")

    ws = sandbox_tmp_dir / "ws"
    ws.mkdir()
    scratch_dir = sandbox_tmp_dir / "scratch"
    backend = ApptainerSandbox(sif_path=sif, bind_python_runtime=False, use_cgroups=False)
    token = "secret-apptainer-token-98765"

    res = backend.run(
        SandboxSpec(
            cmd=[
                "/bin/sh",
                "-c",
                (
                    'printf "HOME=%s\\nTMPDIR=%s\\nCOMMA=%s\\nEVAL=%s\\n'
                    'LD_PRELOAD=%s\\nTOKEN=%s\\n" '
                    '"$HOME" "$TMPDIR" "$COMMA_VAR" "$EVAL_VAR" '
                    '"${LD_PRELOAD:-UNSET}" "$WEAVE_BROKER_TOKEN"'
                ),
            ],
            cwd="/tmp",
            mounts=[MountSpec(host_path=ws, container_path="/workspace", read_only=False)],
            env={
                "COMMA_VAR": "1,LD_PRELOAD=/workspace/evil.so",
                "EVAL_VAR": "$(echo PWNED_EVAL)",
                "WEAVE_BROKER_TOKEN": token,
            },
            network_none=True,
            scratch_dir=scratch_dir,
        ),
        timeout_s=20.0,
    )
    assert res.returncode == 0, res.stderr.decode("utf-8", "replace")
    assert "Overriding HOME" not in res.stderr.decode("utf-8", "replace")
    assert not any(token in tok for tok in res.argv)

    kv: dict[str, str] = {}
    for line in res.stdout.decode("utf-8").splitlines():
        k, _, v = line.partition("=")
        kv[k] = v
    assert kv["HOME"] == "/tmp"
    assert kv["TMPDIR"] == "/tmp"
    assert kv["COMMA"] == "1,LD_PRELOAD=/workspace/evil.so"
    assert kv["EVAL"] == "$(echo PWNED_EVAL)"
    assert kv["LD_PRELOAD"] == "UNSET"
    assert kv["TOKEN"] == token


def test_h3_bwrap_passes_env_via_args_fd_hiding_broker_token_from_cmdline(
    sandbox_tmp_dir: Path,
) -> None:
    sandbox = BwrapSandbox(use_cgroups=False)
    if not sandbox.is_available():
        pytest.skip("bwrap unavailable")

    ws = sandbox_tmp_dir / "workspace"
    ws.mkdir()
    secret = "super-secret-bwrap-broker-token-xyz"

    # 1. Small env (pipe path): token reaches child, absent from result.argv & /proc/1/cmdline.
    spec = SandboxSpec(
        cmd=[
            sys.executable,
            "-c",
            (
                "import json, os; "
                "print(json.dumps({"
                "'tok': os.environ.get('WEAVE_BROKER_TOKEN'), "
                "'comma': os.environ.get('COMMA_VAR'), "
                "'home': os.environ.get('HOME'), "
                "'fds': sorted(int(x) for x in os.listdir('/proc/self/fd') if x.isdigit())"
                "}))"
            ),
        ],
        cwd="/workspace",
        mounts=[MountSpec(host_path=ws, container_path="/workspace", read_only=False)],
        env={
            "WEAVE_BROKER_TOKEN": secret,
            "COMMA_VAR": "1,LD_PRELOAD=/evil.so",
        },
        network_none=True,
    )
    res = sandbox.run(spec, timeout_s=15.0)
    assert res.returncode == 0, res.stderr.decode("utf-8", "replace")
    assert "--args" in res.argv
    assert "--setenv" not in res.argv
    assert not any(secret in tok for tok in res.argv)
    payload = json.loads(res.stdout.decode("utf-8"))
    assert payload["tok"] == secret
    assert payload["comma"] == "1,LD_PRELOAD=/evil.so"
    assert payload["home"] == "/tmp"

    # Verify popen() also delivers env via --args fd without leaking secret.
    proc = sandbox.popen(spec)
    out, err = proc.communicate(timeout=15.0)
    assert proc.returncode == 0, err.decode("utf-8", "replace")
    assert json.loads(out.decode("utf-8"))["tok"] == secret

    # 2. Large env (> 32 KiB, unlinked TemporaryFile fallback path) works cleanly too.
    big_val = "A" * 40_000
    big_spec = SandboxSpec(
        cmd=[
            sys.executable,
            "-c",
            "import os; print(len(os.environ['BIG_ENV']), os.environ['WEAVE_BROKER_TOKEN'])",
        ],
        cwd="/workspace",
        mounts=[MountSpec(host_path=ws, container_path="/workspace", read_only=False)],
        env={"BIG_ENV": big_val, "WEAVE_BROKER_TOKEN": secret},
        network_none=True,
    )
    big_res = sandbox.run(big_spec, timeout_s=15.0)
    assert big_res.returncode == 0, big_res.stderr.decode("utf-8", "replace")
    assert not any(secret in tok for tok in big_res.argv)
    assert big_res.stdout.decode("utf-8").strip() == f"40000 {secret}"

    # 3. Verify cgroups + --args fd + net_relay work together end-to-end inside bwrap.
    uds_path = sandbox_tmp_dir / "egress_h3.sock"
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(str(uds_path))
    srv.listen(2)
    srv.settimeout(10.0)

    def _serve_once() -> None:
        try:
            conn, _ = srv.accept()
        except OSError:
            return
        try:
            data = conn.recv(4096)
            conn.sendall(b"RELAY_OK:" + data)
        finally:
            conn.close()

    thread = threading.Thread(target=_serve_once, daemon=True)
    thread.start()
    weave_src_root = str(Path(weave.__file__).resolve().parent.parent)
    relay_script = """
import os, socket, subprocess, sys, time
from pathlib import Path

port_file = Path("/tmp/relay_h3.port")
proc = subprocess.Popen(
    [
        sys.executable, "-m", "weave.sandbox.net_relay",
        "--uds", "/run/weave/egress.sock", "--port-file", str(port_file),
    ],
)
try:
    deadline = time.monotonic() + 5.0
    while not port_file.exists() and time.monotonic() < deadline:
        time.sleep(0.05)
    port = int(port_file.read_text(encoding="utf-8").strip())
    with socket.create_connection(("127.0.0.1", port), timeout=5.0) as sock:
        sock.sendall(os.environ["WEAVE_BROKER_TOKEN"].encode("utf-8"))
        sock.shutdown(socket.SHUT_WR)
        reply = sock.recv(4096)
    print(reply.decode("utf-8"))
finally:
    proc.terminate()
    proc.wait(timeout=5.0)
"""
    try:
        cg_sandbox = BwrapSandbox(use_cgroups=True)
        relay_res = cg_sandbox.run(
            SandboxSpec(
                cmd=[sys.executable, "-c", relay_script],
                cwd="/workspace",
                mounts=[MountSpec(host_path=ws, container_path="/workspace", read_only=False)],
                env={"WEAVE_BROKER_TOKEN": secret, "PYTHONPATH": weave_src_root},
                network_none=True,
                egress_sock=uds_path,
                limits=ResourceLimits(memory_max="256M", tasks_max=64, cpu_quota="100%"),
            ),
            timeout_s=15.0,
        )
        assert relay_res.returncode == 0, relay_res.stderr.decode("utf-8", "replace")
        assert not any(secret in tok for tok in relay_res.argv)
        assert relay_res.stdout.decode("utf-8").strip() == f"RELAY_OK:{secret}"
    finally:
        srv.close()
        thread.join(timeout=2.0)


def test_m2_sandbox_base_def_has_all_zone2_zone3_mountpoints_and_runtime_notes() -> None:
    def_path = Path(__file__).resolve().parents[2] / "containers" / "weave_sandbox_base.def"
    text = def_path.read_text(encoding="utf-8")
    assert "export HOME=/tmp" in text
    for mountpoint in (
        "/workspace",
        "/lab/data/train",
        "/lab/data/val_inputs",
        "/lab/records",
        "/lab/task",
        "/lab/compute",
        "/lab/shared_memory",
        "/lab/branches",
        "/run/weave",
        "/in",
        "/ckpt",
        "/out",
    ):
        assert mountpoint in text, f"Missing mountpoint {mountpoint!r} in weave_sandbox_base.def"
    assert "@sha256:" in text
    assert "net_relay" in text


def test_l1_cgroups_logs_warning_on_fail_open_and_raises_when_strict(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr("weave.sandbox.cgroups.is_systemd_run_available", lambda binary=None: False)
    limits = ResourceLimits(memory_max="256M", tasks_max=32)
    base_argv = ["/usr/bin/bwrap", "--", "/bin/true"]

    with caplog.at_level(logging.WARNING, logger="weave.sandbox.cgroups"):
        out = wrap_argv_with_cgroups(base_argv, limits, strict=False)
    assert out == base_argv
    assert any("without cgroup limits" in rec.message for rec in caplog.records)

    with pytest.raises(SandboxUnavailableError):
        wrap_argv_with_cgroups(base_argv, limits, strict=True)


# ---------------------------------------------------------------------------
# M1: LabControlServer / LabControlClient HMAC control token authentication
# ---------------------------------------------------------------------------


async def _raw_control_rpc(sock_path: Path, payload: Mapping[str, Any]) -> dict[str, Any]:
    async with asyncio.timeout(5.0):
        reader, writer = await asyncio.open_unix_connection(str(sock_path))
        try:
            writer.write((json.dumps(dict(payload)) + "\n").encode("utf-8"))
            await writer.drain()
            raw = await reader.readline()
            assert raw, "Expected JSON error or response line from control.sock"
            parsed = json.loads(raw.decode("utf-8"))
            assert isinstance(parsed, dict)
            return parsed
        finally:
            writer.close()
            await writer.wait_closed()


async def test_m1_control_server_requires_hmac_token_for_all_commands_and_subscribe(
    sandbox_tmp_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sock_path = sandbox_tmp_dir / "run" / "control.sock"
    token_path = control_token_path_for(sock_path)
    assert token_path == sock_path.parent / "control.token"

    handled: list[tuple[str, dict[str, Any]]] = []

    def on_command(cmd: str, params: dict[str, Any]) -> dict[str, Any]:
        handled.append((cmd, params))
        return {"ok": True, "command": cmd}

    server = LabControlServer(sock_path, on_command=on_command)
    await server.start()
    try:
        assert token_path.is_file()
        assert stat.S_IMODE(token_path.stat().st_mode) == 0o600
        tok = read_control_token(sock_path)
        assert tok is not None
        assert len(tok) == 64
        assert server.auth_token == tok

        # Missing, empty, wrong, or non-string tokens rejected on every op.
        for bad_req in (
            {"command": "ping"},
            {"command": "ping", "token": ""},
            {"command": "ping", "token": "wrong-token"},
            {"command": "ping", "token": 12345},
            {"command": "stop"},
            {"command": "stop", "token": "wrong-token"},
            {"command": "reap", "params": {"all_orphans": True}},
            {"command": "steer", "params": {"add_budget": 100.0}},
            {"action": "subscribe"},
            {"action": "subscribe", "token": "wrong-token"},
        ):
            resp = await _raw_control_rpc(sock_path, bad_req)
            assert resp == {"ok": False, "error": "Unauthorized: invalid control token"}

        assert handled == []
        assert server.stop_requested is False

        # Verify hmac.compare_digest is invoked on verification.
        compare_calls = 0
        real_compare = hmac.compare_digest

        def counting_compare(a: bytes, b: bytes) -> bool:
            nonlocal compare_calls
            compare_calls += 1
            return real_compare(a, b)

        monkeypatch.setattr(hmac, "compare_digest", counting_compare)
        ok_ping = await _raw_control_rpc(sock_path, {"command": "ping", "token": tok})
        monkeypatch.undo()
        assert ok_ping["ok"] is True
        assert compare_calls >= 1

        # Authenticated subscribe works and receives published TurnEvents.
        async with asyncio.timeout(5.0):
            sub_r, sub_w = await asyncio.open_unix_connection(str(sock_path))
            try:
                sub_w.write((json.dumps({"action": "subscribe", "token": tok}) + "\n").encode())
                await sub_w.drain()
                ack = json.loads((await sub_r.readline()).decode("utf-8"))
                assert ack == {"ok": True, "type": "subscribed"}
                server.publish(TurnEvent(event_type="turn_start", lab_id="lab-1"))
                ev = json.loads((await sub_r.readline()).decode("utf-8"))
                assert ev["event_type"] == "turn_start"
            finally:
                sub_w.close()
                await sub_w.wait_closed()

        # LabControlClient auto-loads token and rejects wrong explicit token.
        auto_client = LabControlClient(sock_path)
        assert (await asyncio.to_thread(auto_client.ping))["ok"] is True
        assert (await asyncio.to_thread(auto_client.steer, note="hi"))["ok"] is True

        wrong_client = LabControlClient(sock_path, auth_token="bad-token")
        bad_resp = await asyncio.to_thread(wrong_client.ping)
        assert bad_resp["ok"] is False
        assert bad_resp["error"] == "Unauthorized: invalid control token"
    finally:
        await server.stop()

    assert not sock_path.exists()
    assert not token_path.exists()
    assert read_control_token(sock_path) is None


def test_m1_control_server_explicit_token_and_read_control_token_safety(
    sandbox_tmp_dir: Path,
) -> None:
    sock_path = sandbox_tmp_dir / "custom" / "control.sock"
    with pytest.raises(ValueError):
        LabControlServer(sock_path, auth_token="")
    with pytest.raises(ValueError):
        LabControlServer(sock_path, auth_token=" padded ")
    with pytest.raises(ValueError):
        LabControlClient(sock_path, auth_token="")

    server = LabControlServer(sock_path, auth_token="explicit-secret-token")
    with server.in_thread():
        assert read_control_token(sock_path) == "explicit-secret-token"
        assert LabControlClient(sock_path).ping()["ok"] is True
        assert LabControlClient(sock_path, auth_token="explicit-secret-token").ping()["ok"] is True
        assert LabControlClient(sock_path, auth_token="wrong").ping()["ok"] is False
    assert not control_token_path_for(sock_path).exists()

    # read_control_token must reject FIFO (without hanging), symlink, and directory.
    fifo_dir = sandbox_tmp_dir / "fifo_run"
    fifo_dir.mkdir()
    os.mkfifo(fifo_dir / "control.token")
    t0 = time.monotonic()
    assert read_control_token(fifo_dir / "control.sock") is None
    assert time.monotonic() - t0 < 2.0

    sym_dir = sandbox_tmp_dir / "sym_run"
    sym_dir.mkdir()
    secret = sandbox_tmp_dir / "secret.txt"
    secret.write_text("leaked-token\n", encoding="utf-8")
    (sym_dir / "control.token").symlink_to(secret)
    assert read_control_token(sym_dir / "control.sock") is None

    dir_tok = sandbox_tmp_dir / "dir_run"
    (dir_tok / "control.token").mkdir(parents=True)
    assert read_control_token(dir_tok / "control.sock") is None


# ---------------------------------------------------------------------------
# L2: egress.py Latin-1 superscript digits & oversized numeric headers
# ---------------------------------------------------------------------------


async def _send_raw_uds(sock_path: Path, raw_request: bytes) -> bytes:
    async with asyncio.timeout(5.0):
        reader, writer = await asyncio.open_unix_connection(str(sock_path))
        try:
            writer.write(raw_request)
            await writer.drain()
            return await reader.readuntil(b"\r\n\r\n")
        finally:
            writer.close()
            await writer.wait_closed()


async def test_l2_egress_rejects_latin1_superscript_digits_and_huge_content_length(
    sandbox_tmp_dir: Path,
) -> None:
    db = LabDB(sandbox_tmp_dir / "lab.db")
    egress_sock = sandbox_tmp_dir / "egress.sock"
    relay_sock = sandbox_tmp_dir / "relay.sock"
    try:
        proxy = HostEgressProxy(egress_sock, EgressProfile.PACKAGES_ONLY, db)
        await proxy.start()
        try:
            for bad_req in (
                b"CONNECT pypi.org:\xb2 HTTP/1.1\r\nHost: pypi.org:443\r\n\r\n",
                b"CONNECT pypi.org:\xb3 HTTP/1.1\r\nHost: pypi.org:443\r\n\r\n",
                b"CONNECT pypi.org:\xb9 HTTP/1.1\r\nHost: pypi.org:443\r\n\r\n",
                b"GET http://pypi.org/ HTTP/1.1\r\nHost: pypi.org\r\nContent-Length: \xb2\r\n\r\n",
                b"GET http://pypi.org/ HTTP/1.1\r\nHost: pypi.org\r\nContent-Length: \xb3\r\n\r\n",
                b"GET http://pypi.org/ HTTP/1.1\r\nHost: pypi.org\r\nContent-Length: \xb9\r\n\r\n",
                (
                    b"GET http://pypi.org/ HTTP/1.1\r\nHost: pypi.org\r\n"
                    b"Content-Length: " + (b"9" * 5000) + b"\r\n\r\n"
                ),
            ):
                head = await _send_raw_uds(egress_sock, bad_req)
                assert head.startswith(b"HTTP/1.1 400"), (bad_req[:60], head)
        finally:
            await proxy.stop()

        relay = HostLlmRelay(
            relay_sock,
            "http://127.0.0.1:9",
            api_key="dummy-key",
            allowed_paths=["/v1/messages"],
            db=db,
        )
        await relay.start()
        try:
            for bad_relay_req in (
                b"POST /v1/messages HTTP/1.1\r\nHost: llm\r\nContent-Length: \xb2\r\n\r\n",
                (
                    b"POST /v1/messages HTTP/1.1\r\nHost: llm\r\n"
                    b"Transfer-Encoding: chunked\r\n\r\n+5\r\nhello\r\n0\r\n\r\n"
                ),
                (
                    b"POST /v1/messages HTTP/1.1\r\nHost: llm\r\n"
                    b"Transfer-Encoding: chunked\r\n\r\n1_0\r\n0123456789abcdef\r\n0\r\n\r\n"
                ),
            ):
                head = await _send_raw_uds(relay_sock, bad_relay_req)
                assert head.startswith(b"HTTP/1.1 400"), (bad_relay_req[:60], head)
        finally:
            await relay.stop()
    finally:
        db.close()


# ---------------------------------------------------------------------------
# L3: LabPaths.__init__ symmetric Zone 1 overlap guard
# ---------------------------------------------------------------------------


def test_l3_lab_paths_rejects_worktree_inside_all_zone1_protected_paths(
    tmp_path: Path,
) -> None:
    weave_home = tmp_path / ".weave"
    base = LabPaths.for_lab("sym-guard", weave_home=weave_home)

    protected_dirs = (
        base.sealed_dir,
        base.records_dir,
        base.sanitized_records_dir,
        base.archive_dir,
        base.mirrors_dir,
        base.live_jobs_dir,
        base.run_dir,
        base.scratch_dir,
        base.branches_dir,
        base.shared_memory_dir,
        base.lab_home / "agent_state",
        base.lab_home / "agent_state" / "branches" / "b1",
        base.coordinator_state_dir,
        base.git_dir,
    )
    for pdir in protected_dirs:
        with pytest.raises(PathContainmentError):
            LabPaths(base.lab_home, weave_home=weave_home, worktree_dir=pdir)
        with pytest.raises(PathContainmentError):
            LabPaths(base.lab_home, weave_home=weave_home, worktree_dir=pdir / "nested_wt")

    # Zone 1 files and ancestors enclosing Zone 1 paths are also rejected.
    for pfile in (base.db_path, base.policy_path, base.ledger_path, base.global_leases_db):
        with pytest.raises(PathContainmentError):
            LabPaths(base.lab_home, weave_home=weave_home, worktree_dir=pfile)
    with pytest.raises(PathContainmentError):
        LabPaths(base.lab_home, weave_home=weave_home, worktree_dir=base.lab_home)

    # Disjoint external worktree remains allowed.
    ok_wt = tmp_path / "external_worktree"
    ok_paths = LabPaths(base.lab_home, weave_home=weave_home, worktree_dir=ok_wt)
    assert ok_paths.worktree_dir == ok_wt.resolve()
