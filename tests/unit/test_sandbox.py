from __future__ import annotations

import asyncio
import errno
import json
import os
import shutil
import socket
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from weave.paths import SymlinkViolationError
from weave.sandbox import (
    ApptainerSandbox,
    BwrapSandbox,
    MountSpec,
    ResourceLimits,
    SandboxMountError,
    SandboxSpec,
    SandboxUnavailableError,
    is_systemd_run_available,
    select_sandbox_backend,
    validate_mounts_forbid_host_tmp,
    wrap_argv_with_cgroups,
)
from weave.sandbox.base import (
    validate_egress_sock_forbid_host_tmp,
    validate_scratch_dir_forbid_host_tmp,
)
from weave.sandbox.net_relay import start_tcp_to_uds_relay


def test_validate_mounts_forbids_host_tmp_and_var_tmp(
    sandbox_tmp_dir: Path, tmp_path: Path
) -> None:
    workspace = sandbox_tmp_dir / "workspace"
    workspace.mkdir()

    # Dedicated workspace dir strictly outside /tmp and /var/tmp is allowed.
    validate_mounts_forbid_host_tmp(
        [MountSpec(host_path=workspace, container_path="/workspace", read_only=False)]
    )

    forbidden_specs = [
        # Host /tmp, /var/tmp, any subpaths under them, and ancestors exposing them
        MountSpec(host_path=Path("/tmp"), container_path="/data"),
        MountSpec(host_path=Path("/tmp/sub"), container_path="/data"),
        MountSpec(host_path=Path("/var/tmp"), container_path="/data"),
        MountSpec(host_path=Path("/var/tmp/sub"), container_path="/data"),
        MountSpec(host_path=Path("/"), container_path="/host"),
        MountSpec(host_path=Path("/var"), container_path="/hostvar"),
        MountSpec(host_path=Path("/tmp/tmux-1000"), container_path="/data"),
        MountSpec(host_path=Path("/tmp/tmux-1000/default"), container_path="/data"),
        MountSpec(host_path=Path("/var/tmp/tmux-1000"), container_path="/data"),
        MountSpec(host_path=Path("/tmp/ssh-agent123"), container_path="/data"),
        MountSpec(host_path=Path("/tmp/.X11-unix"), container_path="/data"),
        MountSpec(host_path=Path("/tmp/systemd-private-abc"), container_path="/data"),
        MountSpec(host_path=tmp_path / "pytest_under_tmp", container_path="/workspace"),
        # Container destination targeting /tmp, /var/tmp, or children thereof
        MountSpec(host_path=workspace, container_path="/tmp"),
        MountSpec(host_path=workspace, container_path="/tmp/sub"),
        MountSpec(host_path=workspace, container_path="/var/tmp"),
        MountSpec(host_path=workspace, container_path="/var/tmp/sub"),
        MountSpec(host_path=workspace, container_path="//tmp"),
        MountSpec(host_path=workspace, container_path="/foo/../tmp"),
        MountSpec(host_path=workspace, container_path="/foo/../var/tmp/x"),
        MountSpec(host_path=workspace, container_path="/"),
        MountSpec(host_path=workspace, container_path="relative/path"),
    ]
    for spec in forbidden_specs:
        with pytest.raises(SandboxMountError):
            validate_mounts_forbid_host_tmp([spec])

    # Egress sockets and scratch dirs under /tmp or /var/tmp must fail closed.
    for bad_sock in (
        Path("/tmp/egress.sock"),
        Path("/var/tmp/egress.sock"),
        Path("/tmp"),
    ):
        with pytest.raises(SandboxMountError):
            validate_egress_sock_forbid_host_tmp(bad_sock)

    for bad_scratch in (
        Path("/tmp"),
        Path("/tmp/scratch"),
        Path("/var/tmp"),
        Path("/var/tmp/scratch"),
    ):
        with pytest.raises(SandboxMountError):
            validate_scratch_dir_forbid_host_tmp(bad_scratch)

    # Backends reject egress_sock and scratch_dir under /tmp fail-closed in build_argv.
    bwrap = BwrapSandbox(binary="/usr/bin/bwrap", use_cgroups=False)
    with pytest.raises(SandboxMountError):
        bwrap.build_argv(
            SandboxSpec(
                cmd=["/bin/true"],
                cwd="/workspace",
                mounts=[MountSpec(host_path=workspace, container_path="/workspace")],
                env={},
                egress_sock=Path("/tmp/egress.sock"),
            )
        )
    with pytest.raises(SandboxMountError):
        bwrap.build_argv(
            SandboxSpec(
                cmd=["/bin/true"],
                cwd="/workspace",
                mounts=[MountSpec(host_path=workspace, container_path="/workspace")],
                env={},
                scratch_dir=Path("/tmp/scratch"),
            )
        )

    fake_sif = sandbox_tmp_dir / "base.sif"
    fake_sif.write_bytes(b"fake")
    apptainer = ApptainerSandbox(sif_path=fake_sif, binary="/usr/bin/apptainer", use_cgroups=False)
    valid_scratch = sandbox_tmp_dir / "scratch"
    with pytest.raises(SandboxMountError):
        apptainer.build_argv(
            SandboxSpec(
                cmd=["/bin/true"],
                cwd="/workspace",
                mounts=[MountSpec(host_path=workspace, container_path="/workspace")],
                env={},
                egress_sock=Path("/tmp/egress.sock"),
                scratch_dir=valid_scratch,
            )
        )
    with pytest.raises(SandboxMountError):
        apptainer.build_argv(
            SandboxSpec(
                cmd=["/bin/true"],
                cwd="/workspace",
                mounts=[MountSpec(host_path=workspace, container_path="/workspace")],
                env={},
                scratch_dir=Path("/tmp/scratch"),
            )
        )

    # Symlink pointing to host /tmp or /tmp/sub must fail closed with SandboxMountError.
    link_to_tmp = sandbox_tmp_dir / "link_to_tmp"
    link_to_tmp.symlink_to("/tmp")
    with pytest.raises(SandboxMountError):
        validate_mounts_forbid_host_tmp([MountSpec(host_path=link_to_tmp, container_path="/data")])

    link_to_tmp_sub = sandbox_tmp_dir / "link_to_tmp_sub"
    link_to_tmp_sub.symlink_to("/tmp/sub")
    with pytest.raises(SandboxMountError):
        validate_mounts_forbid_host_tmp(
            [MountSpec(host_path=link_to_tmp_sub, container_path="/data")]
        )

    # Symlink mount source pointing anywhere else must also fail closed.
    link_to_ws = sandbox_tmp_dir / "link_to_ws"
    link_to_ws.symlink_to(workspace)
    with pytest.raises(SandboxMountError):
        validate_mounts_forbid_host_tmp([MountSpec(host_path=link_to_ws, container_path="/data")])

    # Nested symlink inside mount when forbid_symlinks=True raises SymlinkViolationError.
    nested_link = workspace / "sneaky.txt"
    nested_link.symlink_to("/etc/hostname")
    with pytest.raises(SymlinkViolationError):
        validate_mounts_forbid_host_tmp(
            [MountSpec(host_path=workspace, container_path="/workspace", forbid_symlinks=True)]
        )


def test_bwrap_live_hides_host_tmp_and_sealed_dir_and_enforces_ro_and_net_none(
    sandbox_tmp_dir: Path,
) -> None:
    sandbox = BwrapSandbox()
    assert sandbox.is_available(), "bubblewrap must be installed on this host"

    workspace = sandbox_tmp_dir / "workspace"
    records = sandbox_tmp_dir / "records"
    sealed = sandbox_tmp_dir / "sealed"
    workspace.mkdir()
    records.mkdir()
    sealed.mkdir(mode=0o700)

    (records / "ledger.jsonl").write_text('{"seq":1}\n', encoding="utf-8")
    sealed_file = sealed / "val_labels.tsv"
    sealed_file.write_text("SECRET_LABEL=42\n", encoding="utf-8")

    # Create a single sentinel file in host /tmp and clean up only that file afterward.
    fd, sentinel_name = tempfile.mkstemp(prefix="weave_host_sentinel_", dir="/tmp")
    os.close(fd)
    sentinel_path = Path(sentinel_name)
    sentinel_path.write_text("HOST_TMP_SENTINEL\n", encoding="utf-8")
    sandbox_only_name = f"weave_sandbox_only_{os.getpid()}_{time.time_ns()}.txt"

    probe_script = f"""
import errno, json, os, socket
from pathlib import Path

out = {{}}
out["sentinel_exists"] = Path({str(sentinel_path)!r}).exists()
out["sealed_exists"] = Path({str(sealed_file)!r}).exists()
out["resolv_exists"] = Path("/etc/resolv.conf").exists()
out["tmp_initial_entries"] = sorted(os.listdir("/tmp"))

# Writing inside private /tmp must work.
sandbox_tmp_file = Path("/tmp") / {sandbox_only_name!r}
sandbox_tmp_file.write_text("inside_sandbox\\n", encoding="utf-8")
out["tmp_writable"] = sandbox_tmp_file.read_text(encoding="utf-8").strip() == "inside_sandbox"

# Writing inside /workspace (rw) must work.
Path("/workspace/created.txt").write_text("ok\\n", encoding="utf-8")
out["workspace_writable"] = True

# Reading /lab/records (ro) must work, writing must fail with EROFS.
out["records_readable"] = "seq" in Path("/lab/records/ledger.jsonl").read_text(encoding="utf-8")
try:
    Path("/lab/records/tamper.txt").write_text("bad\\n", encoding="utf-8")
    out["records_write_errno"] = 0
except OSError as exc:
    out["records_write_errno"] = exc.errno

# Outbound network must fail under --unshare-all (network_none=True).
try:
    sock = socket.create_connection(("1.1.1.1", 80), timeout=1.0)
    sock.close()
    out["net_blocked"] = False
except OSError as exc:
    out["net_blocked"] = True
    out["net_errno"] = exc.errno

print(json.dumps(out))
"""

    try:
        spec = SandboxSpec(
            cmd=[sys.executable, "-c", probe_script],
            cwd="/workspace",
            mounts=[
                MountSpec(host_path=workspace, container_path="/workspace", read_only=False),
                MountSpec(host_path=records, container_path="/lab/records", read_only=True),
            ],
            env={"WEAVE_TEST_VAR": "present"},
            network_none=True,
        )
        result = sandbox.run(spec, timeout_s=15.0)
        assert result.returncode == 0, (
            f"bwrap failed (rc={result.returncode}): {result.stderr.decode('utf-8', 'replace')}"
        )
        assert not result.timed_out

        payload: dict[str, Any] = json.loads(result.stdout.decode("utf-8"))
        assert payload["sentinel_exists"] is False
        assert payload["sealed_exists"] is False
        assert payload["resolv_exists"] is False
        assert payload["tmp_initial_entries"] == []
        assert payload["tmp_writable"] is True
        assert payload["workspace_writable"] is True
        assert payload["records_readable"] is True
        assert payload["records_write_errno"] == errno.EROFS
        assert payload["net_blocked"] is True

        # Host workspace received the write, host /tmp did NOT receive sandbox_only_name,
        # and host sentinel file remains untouched.
        assert (workspace / "created.txt").read_text(encoding="utf-8").strip() == "ok"
        assert not (Path("/tmp") / sandbox_only_name).exists()
        assert sentinel_path.exists()
        assert sentinel_path.read_text(encoding="utf-8").strip() == "HOST_TMP_SENTINEL"
    finally:
        sentinel_path.unlink(missing_ok=True)


def test_apptainer_argv_enforces_strict_isolation_and_private_workdir(
    sandbox_tmp_dir: Path,
) -> None:
    fake_sif = sandbox_tmp_dir / "weave_sandbox_base.sif"
    fake_sif.write_bytes(b"fake-sif")
    scratch_dir = sandbox_tmp_dir / "scratch" / "run-001"
    records_dir = sandbox_tmp_dir / "records"
    work_dir = sandbox_tmp_dir / "workspace"
    sock_path = sandbox_tmp_dir / "run" / "egress.sock"
    records_dir.mkdir()
    work_dir.mkdir()
    sock_path.parent.mkdir()
    sock_path.write_bytes(b"")

    backend = ApptainerSandbox(sif_path=fake_sif, binary="/usr/bin/apptainer", use_cgroups=False)
    spec = SandboxSpec(
        cmd=["python3", "-c", "print('ok')"],
        cwd="/workspace",
        mounts=[
            MountSpec(host_path=records_dir, container_path="/lab/records", read_only=True),
            MountSpec(host_path=work_dir, container_path="/workspace", read_only=False),
        ],
        env={"WEAVE_LAB": "demo"},
        network_none=True,
        egress_sock=sock_path,
        scratch_dir=scratch_dir,
    )
    argv = backend.build_argv(spec)

    assert argv[0] == "/usr/bin/apptainer"
    assert argv[1] == "exec"
    for flag in (
        "--containall",
        "--cleanenv",
        "--no-eval",
        "--no-home",
        "--net",
        "--network=none",
        "--writable-tmpfs",
    ):
        assert flag in argv

    # Verify --home :/tmp sets HOME without mounting host home
    assert "--home" in argv
    assert argv[argv.index("--home") + 1] == ":/tmp"

    # Verify --no-mount pairs for bind-paths, cwd, tmp, and hostfs
    no_mount_targets = [argv[i + 1] for i, tok in enumerate(argv) if tok == "--no-mount"]
    assert "bind-paths" in no_mount_targets
    assert "cwd" in no_mount_targets
    assert "tmp" in no_mount_targets
    assert "hostfs" in no_mount_targets

    # Verify -W points to dedicated per-sandbox scratch dir
    w_idx = argv.index("-W")
    assert argv[w_idx + 1] == str(scratch_dir.resolve())

    # Verify -B mounts include :ro, :rw, and egress socket
    bind_specs = [argv[i + 1] for i, tok in enumerate(argv) if tok == "-B"]
    assert f"{records_dir.resolve()}:/lab/records:ro" in bind_specs
    assert f"{work_dir.resolve()}:/workspace:rw" in bind_specs
    assert f"{sock_path.resolve()}:/run/weave/egress.sock:rw" in bind_specs

    # Verify pwd, sif, cmd, absence of CLI --env (no cmdline token leak or comma injection),
    # and APPTAINERENV_* launcher env forwarding (including injected Python runtime PATH).
    assert "--pwd" in argv
    assert argv[argv.index("--pwd") + 1] == "/workspace"
    assert "--env" not in argv
    launcher_env = backend.build_launcher_env(spec)
    assert launcher_env["APPTAINERENV_WEAVE_LAB"] == "demo"
    assert launcher_env["APPTAINERENV_TMPDIR"] == "/tmp"
    assert "APPTAINERENV_HOME" not in launcher_env
    assert str(Path(sys.prefix).resolve() / "bin") in launcher_env["APPTAINERENV_PATH"]
    assert argv[-4:] == [str(fake_sif.resolve()), "python3", "-c", "print('ok')"]

    # bind_python_runtime=False omits host Python runtime binds and PATH injection.
    no_rt_backend = ApptainerSandbox(
        sif_path=fake_sif,
        binary="/usr/bin/apptainer",
        bind_python_runtime=False,
        use_cgroups=False,
    )
    no_rt_argv = no_rt_backend.build_argv(spec)
    assert "--env" not in no_rt_argv
    no_rt_env = no_rt_backend.build_launcher_env(spec)
    assert no_rt_env["APPTAINERENV_WEAVE_LAB"] == "demo"
    assert no_rt_env["APPTAINERENV_TMPDIR"] == "/tmp"
    assert "APPTAINERENV_PATH" not in no_rt_env

    # Missing scratch_dir or forbidden /tmp or /var/tmp scratch_dir must fail closed.
    spec_no_scratch = SandboxSpec(
        cmd=["/bin/true"],
        cwd="/workspace",
        mounts=[MountSpec(host_path=work_dir, container_path="/workspace", read_only=False)],
        env={},
        scratch_dir=None,
    )
    with pytest.raises(SandboxMountError):
        backend.build_argv(spec_no_scratch)

    for bad_scratch in (
        Path("/tmp"),
        Path("/tmp/scratch"),
        Path("/var/tmp"),
        Path("/var/tmp/scratch"),
        Path("/tmp/tmux-1000"),
    ):
        spec_bad_scratch = SandboxSpec(
            cmd=["/bin/true"],
            cwd="/workspace",
            mounts=[MountSpec(host_path=work_dir, container_path="/workspace", read_only=False)],
            env={},
            scratch_dir=bad_scratch,
        )
        with pytest.raises(SandboxMountError):
            backend.build_argv(spec_bad_scratch)


def test_select_sandbox_backend_fails_closed_when_unavailable(
    monkeypatch: pytest.MonkeyPatch, sandbox_tmp_dir: Path
) -> None:
    fake_sif = sandbox_tmp_dir / "base.sif"
    fake_sif.write_bytes(b"fake")

    # Neither bwrap nor apptainer available -> fail closed.
    monkeypatch.setattr(shutil, "which", lambda _name: None)
    with pytest.raises(SandboxUnavailableError):
        select_sandbox_backend("auto", sif_path=fake_sif)
    with pytest.raises(SandboxUnavailableError):
        select_sandbox_backend("bwrap")
    with pytest.raises(SandboxUnavailableError):
        select_sandbox_backend("apptainer", sif_path=fake_sif)

    # Only apptainer available: succeeds if sif exists, fails closed if sif missing.
    monkeypatch.setattr(
        shutil,
        "which",
        lambda name: "/usr/bin/apptainer" if name == "apptainer" else None,
    )
    with pytest.raises(SandboxUnavailableError):
        select_sandbox_backend("auto", sif_path=None)
    with pytest.raises(SandboxUnavailableError):
        select_sandbox_backend("auto", sif_path=sandbox_tmp_dir / "missing.sif")

    selected = select_sandbox_backend("auto", sif_path=fake_sif)
    assert isinstance(selected, ApptainerSandbox)
    assert selected.name == "apptainer"

    # Both available: "auto" prefers bwrap.
    monkeypatch.setattr(
        shutil,
        "which",
        lambda name: f"/usr/bin/{name}" if name in {"bwrap", "apptainer"} else None,
    )
    preferred = select_sandbox_backend("auto", sif_path=fake_sif)
    assert isinstance(preferred, BwrapSandbox)
    assert preferred.name == "bwrap"

    # Explicit unsandboxed/unknown backends always fail closed.
    for bad in ("none", "host", "docker"):
        with pytest.raises(SandboxUnavailableError):
            select_sandbox_backend(bad, sif_path=fake_sif)


def test_cgroups_wraps_argv_with_systemd_run_user_scope_when_available(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    base_argv = ["/usr/bin/bwrap", "--unshare-all", "--", "/bin/true"]
    limits = ResourceLimits(memory_max="512M", tasks_max=64, cpu_quota="150%")

    monkeypatch.setattr("weave.sandbox.cgroups.is_systemd_run_available", lambda binary=None: True)
    monkeypatch.setattr(shutil, "which", lambda name: "/usr/bin/systemd-run")

    wrapped = wrap_argv_with_cgroups(base_argv, limits)
    assert wrapped == [
        "/usr/bin/systemd-run",
        "--user",
        "--scope",
        "--quiet",
        "-p",
        "MemoryMax=512M",
        "-p",
        "TasksMax=64",
        "-p",
        "CPUQuota=150%",
        "--",
        *base_argv,
    ]

    # When systemd-run is unavailable, gracefully returns original argv.
    monkeypatch.setattr("weave.sandbox.cgroups.is_systemd_run_available", lambda binary=None: False)
    assert wrap_argv_with_cgroups(base_argv, limits) == base_argv

    # Empty limits do not wrap even when available.
    monkeypatch.setattr("weave.sandbox.cgroups.is_systemd_run_available", lambda binary=None: True)
    assert wrap_argv_with_cgroups(base_argv, ResourceLimits()) == base_argv
    assert wrap_argv_with_cgroups(base_argv, None) == base_argv

    # Rejects unsafe/invalid limit values.
    with pytest.raises(ValueError):
        ResourceLimits(tasks_max=0)
    with pytest.raises(ValueError):
        ResourceLimits(memory_max="512M; rm -rf /")
    with pytest.raises(ValueError):
        ResourceLimits(cpu_quota="not-a-percent")


def test_bwrap_live_with_cgroups_and_timeout(sandbox_tmp_dir: Path) -> None:
    sandbox = BwrapSandbox()
    workspace = sandbox_tmp_dir / "workspace"
    workspace.mkdir()

    # Live cgroup-wrapped execution when systemd-run user scope is active.
    limits = ResourceLimits(memory_max="256M", tasks_max=64, cpu_quota="100%")
    spec = SandboxSpec(
        cmd=[sys.executable, "-c", "print('cg_ok')"],
        cwd="/workspace",
        mounts=[MountSpec(host_path=workspace, container_path="/workspace", read_only=False)],
        env={},
        limits=limits,
    )
    if is_systemd_run_available():
        argv = sandbox.build_argv(spec)
        assert "systemd-run" in Path(argv[0]).name
        assert "--scope" in argv
    res = sandbox.run(spec, timeout_s=15.0)
    assert res.returncode == 0
    assert res.stdout.decode("utf-8").strip() == "cg_ok"

    # Timeout cleanly terminates the sandbox process group.
    slow_spec = SandboxSpec(
        cmd=[sys.executable, "-c", "import time; time.sleep(30)"],
        cwd="/workspace",
        mounts=[MountSpec(host_path=workspace, container_path="/workspace", read_only=False)],
        env={},
    )
    t0 = time.monotonic()
    timed_res = sandbox.run(slow_spec, timeout_s=0.35)
    elapsed = time.monotonic() - t0
    assert timed_res.timed_out is True
    assert timed_res.returncode != 0
    assert elapsed < 5.0


def test_bwrap_popen_streams_stdout(sandbox_tmp_dir: Path) -> None:
    sandbox = BwrapSandbox()
    workspace = sandbox_tmp_dir / "workspace"
    workspace.mkdir()
    spec = SandboxSpec(
        cmd=[sys.executable, "-c", "print('streamed')"],
        cwd="/workspace",
        mounts=[MountSpec(host_path=workspace, container_path="/workspace", read_only=False)],
        env={},
    )
    proc = sandbox.popen(spec)
    out, err = proc.communicate(timeout=10.0)
    assert proc.returncode == 0
    assert out.decode("utf-8").strip() == "streamed"
    assert err == b""


@pytest.mark.asyncio
async def test_net_relay_bridges_local_tcp_to_unix_socket(sandbox_tmp_dir: Path) -> None:
    uds_path = sandbox_tmp_dir / "echo.sock"
    port_file = sandbox_tmp_dir / "relay.port"

    async def handle_uds(
        reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        try:
            while data := await reader.read(4096):
                writer.write(b"ECHO:" + data)
                await writer.drain()
        finally:
            writer.close()
            await writer.wait_closed()

    uds_server = await asyncio.start_unix_server(handle_uds, path=str(uds_path))
    relay = await start_tcp_to_uds_relay(uds_path, port_file=port_file)

    try:
        assert port_file.exists()
        port = int(port_file.read_text(encoding="utf-8").strip())
        assert port == relay.port
        assert port > 0

        reader, writer = await asyncio.open_connection("127.0.0.1", port)
        try:
            payload = b"hello-weave-relay-12345"
            writer.write(payload)
            await writer.drain()
            writer.write_eof()

            response = await asyncio.wait_for(reader.read(), timeout=5.0)
            assert response == b"ECHO:" + payload
        finally:
            writer.close()
            await writer.wait_closed()
    finally:
        await relay.close()
        uds_server.close()
        await uds_server.wait_closed()


def test_net_relay_cli_inside_live_bwrap_networkless_sandbox(sandbox_tmp_dir: Path) -> None:
    """Verify net_relay runs via `python -m weave.sandbox.net_relay` inside networkless bwrap."""
    uds_path = sandbox_tmp_dir / "egress.sock"
    workspace = sandbox_tmp_dir / "workspace"
    workspace.mkdir()

    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(str(uds_path))
    srv.listen(2)
    srv.settimeout(10.0)

    def _serve_once() -> None:
        conn, _ = srv.accept()
        try:
            data = conn.recv(4096)
            conn.sendall(b"HOST_UDS:" + data)
        finally:
            conn.close()

    thread = threading.Thread(target=_serve_once, daemon=True)
    thread.start()

    inner_script = """
import socket, subprocess, sys, time
from pathlib import Path

port_file = Path("/tmp/relay.port")
proc = subprocess.Popen(
    [
        sys.executable,
        "-m",
        "weave.sandbox.net_relay",
        "--uds",
        "/run/weave/egress.sock",
        "--port-file",
        str(port_file),
    ],
)
try:
    deadline = time.monotonic() + 5.0
    while not port_file.exists() and time.monotonic() < deadline:
        time.sleep(0.05)
    port = int(port_file.read_text(encoding="utf-8").strip())
    with socket.create_connection(("127.0.0.1", port), timeout=5.0) as sock:
        sock.sendall(b"from-zone2")
        sock.shutdown(socket.SHUT_WR)
        reply = sock.recv(4096)
    print(reply.decode("utf-8"))
finally:
    proc.terminate()
    proc.wait(timeout=5.0)
"""
    try:
        sandbox = BwrapSandbox()
        spec = SandboxSpec(
            cmd=[sys.executable, "-c", inner_script],
            cwd="/workspace",
            mounts=[MountSpec(host_path=workspace, container_path="/workspace", read_only=False)],
            env={},
            network_none=True,
            egress_sock=uds_path,
        )
        result = sandbox.run(spec, timeout_s=15.0)
        assert result.returncode == 0, (
            f"net_relay inside bwrap failed: {result.stderr.decode('utf-8', 'replace')}"
        )
        assert result.stdout.decode("utf-8").strip() == "HOST_UDS:from-zone2"
    finally:
        thread.join(timeout=2.0)
        srv.close()


def test_bwrap_argv_toggles_share_net_and_resolv_conf(sandbox_tmp_dir: Path) -> None:
    workspace = sandbox_tmp_dir / "workspace"
    workspace.mkdir()
    sandbox = BwrapSandbox(binary="/usr/bin/bwrap", use_cgroups=False)

    net_none_argv = sandbox.build_argv(
        SandboxSpec(
            cmd=["/bin/true"],
            cwd="/workspace",
            mounts=[MountSpec(host_path=workspace, container_path="/workspace", read_only=False)],
            env={},
            network_none=True,
        )
    )
    assert "--unshare-all" in net_none_argv
    assert "--share-net" not in net_none_argv
    assert "/etc/resolv.conf" not in net_none_argv

    shared_net_argv = sandbox.build_argv(
        SandboxSpec(
            cmd=["/bin/true"],
            cwd="/workspace",
            mounts=[MountSpec(host_path=workspace, container_path="/workspace", read_only=False)],
            env={},
            network_none=False,
        )
    )
    assert "--share-net" in shared_net_argv
    if Path("/etc/resolv.conf").exists():
        assert "/etc/resolv.conf" in shared_net_argv


def test_apptainer_rejects_bind_delimiter_injection_and_strips_host_env(
    monkeypatch: pytest.MonkeyPatch, sandbox_tmp_dir: Path
) -> None:
    from weave.sandbox.apptainer import _sanitized_host_env

    fake_sif = sandbox_tmp_dir / "base.sif"
    fake_sif.write_bytes(b"fake")
    scratch_dir = sandbox_tmp_dir / "scratch" / "run-2"
    bad_dir = sandbox_tmp_dir / "bad:colon"
    bad_dir.mkdir()
    comma_dir = sandbox_tmp_dir / "bad,comma"
    comma_dir.mkdir()

    backend = ApptainerSandbox(sif_path=fake_sif, binary="/usr/bin/apptainer", use_cgroups=False)
    for bad_path in (bad_dir, comma_dir):
        with pytest.raises(SandboxMountError):
            backend.build_argv(
                SandboxSpec(
                    cmd=["/bin/true"],
                    cwd="/workspace",
                    mounts=[MountSpec(host_path=bad_path, container_path="/workspace")],
                    env={},
                    scratch_dir=scratch_dir,
                )
            )

    monkeypatch.setenv("APPTAINER_BIND", "/tmp:/tmp")
    monkeypatch.setenv("SINGULARITY_BINDPATH", "/tmp:/tmp")
    monkeypatch.setenv("APPTAINERENV_LEAK", "secret")
    monkeypatch.setenv("WEAVE_KEEP_HOST_VAR", "ok")
    cleaned = _sanitized_host_env()
    assert "APPTAINER_BIND" not in cleaned
    assert "SINGULARITY_BINDPATH" not in cleaned
    assert "APPTAINERENV_LEAK" not in cleaned
    assert cleaned["WEAVE_KEEP_HOST_VAR"] == "ok"


@pytest.mark.asyncio
async def test_net_relay_rejects_non_loopback_host(sandbox_tmp_dir: Path) -> None:
    with pytest.raises(ValueError, match="loopback"):
        await start_tcp_to_uds_relay(sandbox_tmp_dir / "egress.sock", host="0.0.0.0")


def test_apptainer_live_hides_host_tmp_and_enforces_ro(sandbox_tmp_dir: Path) -> None:
    raw_sif = os.environ.get("WEAVE_SANDBOX_SIF")
    if not raw_sif:
        pytest.skip("WEAVE_SANDBOX_SIF not set")
    sif = Path(raw_sif)
    backend = ApptainerSandbox(sif_path=sif, use_cgroups=False)
    if not backend.is_available():
        pytest.skip("Apptainer or test SIF not available on host")

    ro_dir = sandbox_tmp_dir / "records"
    ro_dir.mkdir()
    (ro_dir / "rec.txt").write_text("immutable\n", encoding="utf-8")
    scratch_dir = sandbox_tmp_dir / "scratch" / "apptainer-live"

    fd, sentinel_name = tempfile.mkstemp(prefix="weave_apptainer_sentinel_", dir="/tmp")
    os.close(fd)
    sentinel_path = Path(sentinel_name)
    sentinel_path.write_text("HOST_TMP_ONLY\n", encoding="utf-8")
    try:
        spec = SandboxSpec(
            cmd=[
                "/bin/sh",
                "-c",
                (
                    f"test ! -e {sentinel_path} && "
                    "cat /lab/records/rec.txt && "
                    "(! touch /lab/records/tamper 2>/dev/null) && "
                    "echo APPTAINER_ISOLATED_OK"
                ),
            ],
            cwd="/tmp",
            mounts=[MountSpec(host_path=ro_dir, container_path="/lab/records", read_only=True)],
            env={"WEAVE_CHECK": "1"},
            network_none=True,
            scratch_dir=scratch_dir,
        )
        res = backend.run(spec, timeout_s=20.0)
        assert res.returncode == 0, res.stderr.decode("utf-8", "replace")
        stdout_text = res.stdout.decode("utf-8")
        assert "immutable" in stdout_text
        assert "APPTAINER_ISOLATED_OK" in stdout_text
        assert sentinel_path.exists()
        assert sentinel_path.read_text(encoding="utf-8").strip() == "HOST_TMP_ONLY"
    finally:
        sentinel_path.unlink(missing_ok=True)


def test_sandbox_base_def_exists_and_specifies_lean_runtime() -> None:
    import re

    def_path = Path(__file__).resolve().parents[2] / "containers" / "weave_sandbox_base.def"
    assert def_path.is_file()
    text = def_path.read_text(encoding="utf-8")
    assert "Bootstrap:" in text
    assert "python:3.12" in text
    assert "git" in text
    assert "ca-certificates" in text
    assert "pixi" in text
    assert "sha256sum -c -" in text
    assert "curl -fsSL https://pixi.sh/install.sh | bash" not in text

    sha_matches = re.findall(r'PIXI_SHA256="([^"]+)"', text)
    assert len(sha_matches) >= 2
    for digest in sha_matches:
        assert re.fullmatch(r"[0-9a-f]{64}", digest), f"Invalid PIXI_SHA256 digest: {digest!r}"
