from __future__ import annotations

import io
import json
import os
import signal
import subprocess
import sys
import tarfile
import threading
import time
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from weave.connectors.base import (
    CapacityQuote,
    ComputeConnector,
    ConnectorCancelledError,
    HeartbeatStatus,
    JobRef,
    JobSpec,
    JobState,
    JobStatus,
    ProcessRegistry,
    StageManifest,
    SyncIntegrityError,
    VerifiedManifest,
    WorkerHandle,
)
from weave.connectors.local import LocalConnector
from weave.connectors.registry import (
    discover_connectors,
    get_connector,
    list_connectors,
    load_connector_class,
)
from weave.connectors.supervisor import render_remote_supervisor_script
from weave.connectors.sync import (
    CheckpointMirrorWorker,
    pack_chunked_archive,
    probe_checkpoint_directory,
    unpack_and_verify_chunks,
)
from weave.lab.db import BudgetExceededError, GlobalLeaseDB
from weave.lab.leases import LeaseManager
from weave.paths import PathContainmentError, SymlinkViolationError, hash_directory_tree
from weave.sandbox import BwrapSandbox, MountSpec
from weave.types import CheckpointMirrorRecord, LeaseState, ResourceSpec


def _wait_until(predicate: Any, *, timeout_s: float = 10.0, interval_s: float = 0.05) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(interval_s)
    raise AssertionError(f"Condition was not met within {timeout_s:.1f}s")


def test_chunked_sync_splits_verifies_reassembles_and_rejects_tampered_chunk_or_symlink(
    sandbox_tmp_dir: Path,
) -> None:
    src_dir = sandbox_tmp_dir / "payload"
    (src_dir / "nested").mkdir(parents=True)
    (src_dir / "weights.bin").write_bytes(os.urandom(350_000))
    (src_dir / "nested" / "config.json").write_text('{"hidden_dim": 256}\n', encoding="utf-8")
    (src_dir / ".git").mkdir()
    (src_dir / ".git" / "ignored_link").symlink_to("/etc/hostname")

    expected_tree_hash = hash_directory_tree(src_dir, exclude_dirs=frozenset({".git"}))

    chunks_dir = sandbox_tmp_dir / "chunks"
    manifest_path = pack_chunked_archive(
        src_dir,
        chunks_dir,
        max_chunk_bytes=64 * 1024,
        exclude_dirs=frozenset({".git"}),
    )
    assert manifest_path.exists()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert len(manifest["chunks"]) >= 3

    dest_dir = sandbox_tmp_dir / "restored"
    unpack_and_verify_chunks(manifest_path, dest_dir)
    assert hash_directory_tree(dest_dir) == expected_tree_hash
    assert not (dest_dir / ".git").exists()

    # Tamper a single byte in the middle chunk -> must fail closed without touching existing dest.
    chunk_1_path = chunks_dir / manifest["chunks"][1]["filename"]
    original_bytes = bytearray(chunk_1_path.read_bytes())
    original_bytes[0] ^= 0xFF
    chunk_1_path.write_bytes(bytes(original_bytes))

    tampered_dest = sandbox_tmp_dir / "tampered_dest"
    tampered_dest.mkdir()
    (tampered_dest / "keep.txt").write_text("good", encoding="utf-8")
    with pytest.raises(SyncIntegrityError):
        unpack_and_verify_chunks(manifest_path, tampered_dest)
    assert (tampered_dest / "keep.txt").read_text(encoding="utf-8") == "good"

    # Symlink inside non-excluded tree must fail closed during packing.
    bad_src = sandbox_tmp_dir / "bad_payload"
    bad_src.mkdir()
    (bad_src / "leak.txt").symlink_to("/etc/passwd")
    with pytest.raises(SymlinkViolationError):
        pack_chunked_archive(bad_src, sandbox_tmp_dir / "bad_chunks")

    # Crafted tar archive containing symlink, hardlink, OR parent traversal must fail closed.
    for attack_name in ("symlink", "hardlink", "traversal"):
        craft_dir = sandbox_tmp_dir / f"craft_{attack_name}"
        craft_dir.mkdir()
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w:gz") as tf:
            if attack_name == "symlink":
                info = tarfile.TarInfo("evil_link")
                info.type = tarfile.SYMTYPE
                info.linkname = "/etc/passwd"
                tf.addfile(info)
            elif attack_name == "hardlink":
                info = tarfile.TarInfo("evil_hardlink")
                info.type = tarfile.LNKTYPE
                info.linkname = "/etc/passwd"
                tf.addfile(info)
            else:
                data = b"pwned"
                info = tarfile.TarInfo("../escape.txt")
                info.size = len(data)
                tf.addfile(info, io.BytesIO(data))
        archive_bytes = buf.getvalue()
        chunk_file = craft_dir / "chunk_00000.bin"
        chunk_file.write_bytes(archive_bytes)
        import hashlib

        archive_sha = hashlib.sha256(archive_bytes).hexdigest()
        crafted_manifest = craft_dir / "manifest.sha256"
        crafted_manifest.write_text(
            json.dumps(
                {
                    "version": 1,
                    "archive_name": "archive.tar.gz",
                    "archive_sha256": archive_sha,
                    "tree_sha256": None,
                    "source_kind": "dir",
                    "total_bytes": len(archive_bytes),
                    "payload_bytes": 0,
                    "file_count": 1,
                    "max_chunk_bytes": len(archive_bytes) + 1,
                    "chunks": [
                        {
                            "index": 0,
                            "filename": "chunk_00000.bin",
                            "size": len(archive_bytes),
                            "sha256": archive_sha,
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        expected_exc = (
            SymlinkViolationError
            if attack_name in {"symlink", "hardlink"}
            else PathContainmentError
        )
        with pytest.raises(expected_exc):
            unpack_and_verify_chunks(crafted_manifest, sandbox_tmp_dir / f"out_{attack_name}")

    # Single-file pack/unpack round-trip also verifies SHA-256 cleanly.
    single_file = sandbox_tmp_dir / "single.pt"
    single_file.write_bytes(b"single-checkpoint-bytes" * 4000)
    single_chunks = sandbox_tmp_dir / "single_chunks"
    single_manifest = pack_chunked_archive(single_file, single_chunks, max_chunk_bytes=8192)
    single_dest = sandbox_tmp_dir / "single_restored"
    unpack_and_verify_chunks(single_manifest, single_dest)
    assert (single_dest / "single.pt").read_bytes() == single_file.read_bytes()


def test_checkpoint_mirror_worker_syncs_periodically_ignores_tmp_files_skips_unchanged_and_preserves_previous_good_on_truncated_pull(  # noqa: E501
    sandbox_tmp_dir: Path,
) -> None:
    remote_dir = sandbox_tmp_dir / "remote_ckpt"
    local_target = sandbox_tmp_dir / "workspace" / "ckpt"
    mirror_archive = sandbox_tmp_dir / "mirrors" / "job-1"
    remote_dir.mkdir(parents=True)

    (remote_dir / "model.bin").write_bytes(b"v1-checkpoint-payload" * 50)
    (remote_dir / "meta.json").write_text('{"step": 100}\n', encoding="utf-8")
    v1_hash = hash_directory_tree(remote_dir)

    pull_calls = 0
    inject_mode = "normal"
    recorded_mirrors: list[CheckpointMirrorRecord] = []

    def remote_probe_fn() -> Any:
        return probe_checkpoint_directory(remote_dir)

    def pull_fn(staging_dir: Path) -> None:
        nonlocal pull_calls
        pull_calls += 1
        if inject_mode == "truncated":
            # Simulate mid-pull VM drop delivering truncated model.bin!
            (staging_dir / "model.bin").write_bytes(b"v1-trun")
            (staging_dir / "meta.json").write_text('{"step": 300}\n', encoding="utf-8")
            return
        if inject_mode == "symlink":
            (staging_dir / "evil").symlink_to("/etc/passwd")
            return
        for item in sorted(remote_dir.iterdir()):
            if item.name.endswith((".tmp", ".part")):
                continue
            (staging_dir / item.name).write_bytes(item.read_bytes())

    worker = CheckpointMirrorWorker(
        interval_s=0.05,
        remote_probe_fn=remote_probe_fn,
        pull_fn=pull_fn,
        local_target_dir=local_target,
        mirror_archive_dir=mirror_archive,
        keep_last=2,
        on_mirror=recorded_mirrors.append,
        lab_id="lab-sync",
        job_id="job-1",
    )

    worker.start()
    try:
        _wait_until(lambda: len(recorded_mirrors) >= 1)
        assert pull_calls == 1
        assert hash_directory_tree(local_target) == v1_hash
        assert recorded_mirrors[0].manifest_sha256 == v1_hash

        # Unchanged remote + partial `.tmp` and `.part` files must NOT trigger another pull.
        (remote_dir / "next.pt.tmp").write_bytes(b"partial-write")
        (remote_dir / "weights.part").write_bytes(b"incomplete")
        time.sleep(0.18)
        assert pull_calls == 1
        assert hash_directory_tree(local_target) == v1_hash

        # Promote v2 atomically on remote -> worker syncs v2.
        (remote_dir / "model.bin").write_bytes(b"v2-checkpoint-payload" * 60)
        (remote_dir / "meta.json").write_text('{"step": 200}\n', encoding="utf-8")
        (remote_dir / "next.pt.tmp").unlink()
        (remote_dir / "weights.part").unlink()
        v2_hash = hash_directory_tree(remote_dir)

        _wait_until(lambda: len(recorded_mirrors) >= 2)
        assert pull_calls == 2
        assert hash_directory_tree(local_target) == v2_hash

        # Now simulate VM drop delivering truncated/corrupt archive for v3!
        inject_mode = "truncated"
        (remote_dir / "model.bin").write_bytes(b"v3-checkpoint-payload" * 70)
        (remote_dir / "meta.json").write_text('{"step": 300}\n', encoding="utf-8")
        pulls_before_bad = pull_calls
        _wait_until(lambda: pull_calls >= pulls_before_bad + 1)
        time.sleep(0.1)

        # Previous verified good v2 local target MUST remain intact & uncorrupted!
        assert hash_directory_tree(local_target) == v2_hash
        assert len(recorded_mirrors) == 2

        # Symlink injected during pull must also fail in staging without touching v2 local copy!
        inject_mode = "symlink"
        pulls_before_sym = pull_calls
        _wait_until(lambda: pull_calls >= pulls_before_sym + 1)
        assert isinstance(worker.last_error, SymlinkViolationError)
        assert hash_directory_tree(local_target) == v2_hash

        # Keep-last=2 archive retention: verify v2 & v3 remain after v3 succeeds cleanly.
        inject_mode = "normal"
        v3_hash = hash_directory_tree(remote_dir)
        _wait_until(lambda: len(recorded_mirrors) >= 3)
        assert hash_directory_tree(local_target) == v3_hash
        snapshots = sorted(
            p for p in mirror_archive.iterdir() if p.is_dir() and not p.name.startswith(".")
        )
        assert len(snapshots) == 2
        snap_hashes = {hash_directory_tree(s) for s in snapshots}
        assert snap_hashes == {v2_hash, v3_hash}
    finally:
        worker.stop(timeout_s=3.0)


def test_remote_supervisor_runs_detached_writes_atomic_state_and_escalates_sigkill_on_pgid(
    sandbox_tmp_dir: Path,
) -> None:
    work_dir = sandbox_tmp_dir / "sup_work"
    state_dir = sandbox_tmp_dir / "sup_state"
    work_dir.mkdir()
    state_dir.mkdir()
    child_pid_file = work_dir / "child.pid"
    grandchild_pid_file = work_dir / "grandchild.pid"

    # Child spawns a grandchild and both ignore SIGTERM to test PGID SIGKILL escalation.
    child_code = f"""
import os, signal, subprocess, sys, time
from pathlib import Path

signal.signal(signal.SIGTERM, signal.SIG_IGN)
gc = subprocess.Popen(
    [
        sys.executable,
        "-c",
        "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(60)",
    ],
)
Path({str(grandchild_pid_file)!r}).write_text(str(gc.pid), encoding="utf-8")
Path({str(child_pid_file)!r}).write_text(str(os.getpid()), encoding="utf-8")
print("line-one", flush=True)
time.sleep(0.05)
print("line-two", flush=True)
while True:
    time.sleep(0.5)
"""

    script_text = render_remote_supervisor_script(
        job_id="job-sup-1",
        cmd=[sys.executable, "-c", child_code],
        work_dir=str(work_dir),
        heartbeat_s=1,
        idle_self_destruct_s=60,
        hard_ttl_s=60,
        state_dir=str(state_dir),
        term_grace_s=0.3,
    )
    script_path = state_dir / "supervisor.py"
    script_path.write_text(script_text, encoding="utf-8")

    proc = subprocess.Popen(
        [sys.executable, str(script_path), "--daemon"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    out, err = proc.communicate(timeout=10)
    assert proc.returncode == 0, f"Daemon launch failed: {err}"
    launch_info = json.loads(out.strip())
    sup_pid = int(launch_info["pid"])

    state_file = state_dir / "state.json"
    log_file = state_dir / "job.log"

    _wait_until(
        lambda: (
            state_file.exists()
            and child_pid_file.exists()
            and grandchild_pid_file.exists()
            and b"line-two" in log_file.read_bytes()
        )
    )

    running_state = json.loads(state_file.read_text(encoding="utf-8"))
    assert running_state["job_id"] == "job-sup-1"
    assert running_state["state"] == "RUNNING"
    child_pid = int(child_pid_file.read_text(encoding="utf-8"))
    grandchild_pid = int(grandchild_pid_file.read_text(encoding="utf-8"))

    # Verify byte-offset log tailing works incrementally.
    raw_log = log_file.read_bytes()
    first_chunk = raw_log[:8]
    rest_chunk = raw_log[8:]
    assert first_chunk + rest_chunk == raw_log
    assert b"line-one" in raw_log and b"line-two" in raw_log

    # Send SIGTERM to supervisor: child ignores SIGTERM, so supervisor MUST escalate SIGKILL
    # to the child's entire PGID (killing both child and grandchild!) and update state.json.
    os.kill(sup_pid, signal.SIGTERM)

    _wait_until(
        lambda: json.loads(state_file.read_text(encoding="utf-8"))["state"] != "RUNNING",
        timeout_s=5.0,
    )
    final_state = json.loads(state_file.read_text(encoding="utf-8"))
    assert final_state["state"] == "FAILED"
    assert final_state["finished_at"] is not None

    def _pid_dead(pid: int) -> bool:
        try:
            pid_res, _ = os.waitpid(pid, os.WNOHANG)
            if pid_res == pid:
                return True
        except ChildProcessError:
            pass
        try:
            os.kill(pid, 0)
            return False
        except ProcessLookupError:
            return True

    _wait_until(lambda: _pid_dead(child_pid) and _pid_dead(grandchild_pid), timeout_s=3.0)

    # Also verify independent idle_self_destruct_s watchdog terminates silent child.
    idle_state_dir = sandbox_tmp_dir / "sup_idle_state"
    idle_script = render_remote_supervisor_script(
        job_id="job-idle-1",
        cmd=[sys.executable, "-c", "import time; time.sleep(30)"],
        work_dir=str(work_dir),
        heartbeat_s=1,
        idle_self_destruct_s=1,
        hard_ttl_s=60,
        state_dir=str(idle_state_dir),
        term_grace_s=0.2,
    )
    idle_script_path = idle_state_dir / "supervisor.py"
    idle_state_dir.mkdir()
    idle_script_path.write_text(idle_script, encoding="utf-8")
    idle_proc = subprocess.Popen(
        [sys.executable, str(idle_script_path)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        idle_proc.wait(timeout=5.0)
        idle_state = json.loads((idle_state_dir / "state.json").read_text(encoding="utf-8"))
        assert idle_state["state"] == "FAILED"
        assert idle_state["reason"] == "idle_self_destruct"
    finally:
        if idle_proc.poll() is None:
            idle_proc.kill()
            idle_proc.wait(timeout=2.0)


def test_local_connector_executes_inside_bwrap_sandbox_and_tails_logs_by_offset(
    sandbox_tmp_dir: Path,
) -> None:
    sandbox = BwrapSandbox(use_cgroups=False)
    assert sandbox.is_available(), "bwrap must be installed"

    state_root = sandbox_tmp_dir / "local_state"
    work_dir = sandbox_tmp_dir / "local_work"
    data_src = sandbox_tmp_dir / "data_src"
    data_src.mkdir()
    (data_src / "train.tsv").write_text("id\tseq\n1\tACGT\n", encoding="utf-8")

    connector = LocalConnector(
        sandbox=sandbox,
        state_root=state_root,
        default_work_dir=work_dir,
    )
    assert isinstance(connector, ComputeConnector)
    assert connector.name == "local"

    quote = connector.probe(ResourceSpec(backend="local"))
    assert quote.available is True
    assert quote.estimated_burn_rate_per_hr == 0.0
    assert connector.probe(ResourceSpec(backend="local", gpu="A100")).available is False

    handle = connector.provision(ResourceSpec(backend="local"), lease_id="lease-local-1")
    assert len(connector.list_leases()) == 1

    stage_in_manifest = connector.stage_in(
        handle, data_src, "inputs", cache_sha256=hash_directory_tree(data_src)
    )
    assert stage_in_manifest.cached_hit is False
    stage_in_cached = connector.stage_in(
        handle, data_src, "inputs", cache_sha256=stage_in_manifest.sha256
    )
    assert stage_in_cached.cached_hit is True

    script = (
        "import os, socket, time\n"
        "from pathlib import Path\n"
        "assert Path('/workspace/inputs/train.tsv').exists()\n"
        "try:\n"
        "    socket.create_connection(('1.1.1.1', 80), timeout=0.5)\n"
        "    raise AssertionError('network should be disabled')\n"
        "except OSError:\n"
        "    pass\n"
        "print('chunk-alpha', flush=True)\n"
        "time.sleep(0.1)\n"
        "print('chunk-beta', flush=True)\n"
        "Path('/workspace/out_dir').mkdir(exist_ok=True)\n"
        "Path('/workspace/out_dir/result.txt').write_text('done-42\\n', encoding='utf-8')\n"
    )
    ref = connector.submit(
        handle,
        JobSpec(
            job_id="local-job-1",
            cmd=[sys.executable, "-c", script],
            cwd="/workspace",
            mounts=[MountSpec(host_path=work_dir, container_path="/workspace", read_only=False)],
            network_none=True,
        ),
    )

    collected = bytearray()
    offset = 0
    final_status: JobStatus | None = None
    deadline = time.monotonic() + 15.0
    while time.monotonic() < deadline:
        chunk, offset = connector.tail_logs(ref, offset=offset, max_bytes=12)
        if chunk:
            collected.extend(chunk)
        st = connector.poll(ref)
        if st.state in {JobState.SUCCEEDED, JobState.FAILED, JobState.CANCELLED}:
            final_status = st
            break
        time.sleep(0.05)

    # Drain any remaining trailing bytes after completion.
    while True:
        chunk, offset = connector.tail_logs(ref, offset=offset, max_bytes=12)
        if not chunk:
            break
        collected.extend(chunk)

    assert final_status is not None
    assert final_status.state == JobState.SUCCEEDED
    assert final_status.exit_code == 0
    text = collected.decode("utf-8")
    assert "chunk-alpha" in text and "chunk-beta" in text

    out_dest = sandbox_tmp_dir / "staged_out"
    verified = connector.stage_out(handle, "/workspace/out_dir", out_dest)
    assert verified.verified is True
    assert (out_dest / "result.txt").read_text(encoding="utf-8").strip() == "done-42"

    hb = connector.heartbeat(handle)
    assert hb.alive is True

    # Verify path-escape and symlink protections on LocalConnector staging.
    with pytest.raises(PathContainmentError):
        connector.stage_out(handle, "../escape", out_dest)
    sym_src = sandbox_tmp_dir / "bad_stage_in"
    sym_src.mkdir()
    (sym_src / "link").symlink_to("/etc/passwd")
    with pytest.raises(SymlinkViolationError):
        connector.stage_in(handle, sym_src, "bad_inputs")

    # Verify request_stop() kills running sandboxed job cleanly and blocks subsequent submits.
    long_ref = connector.submit(
        handle,
        JobSpec(
            job_id="local-job-cancel",
            cmd=[sys.executable, "-c", "import time; time.sleep(60)"],
            cwd="/workspace",
        ),
    )
    assert connector.poll(long_ref).state == JobState.RUNNING
    connector.request_stop(grace_s=0.25)
    assert connector.poll(long_ref).state == JobState.CANCELLED
    with pytest.raises(ConnectorCancelledError):
        connector.submit(
            handle,
            JobSpec(job_id="local-job-after-stop", cmd=[sys.executable, "-c", "print(1)"]),
        )

    connector.terminate(handle)
    assert connector.list_leases() == []


def test_process_registry_kills_pgid_and_blocks_post_cancel_spawns() -> None:
    registry = ProcessRegistry()
    proc = registry.spawn(
        [
            sys.executable,
            "-c",
            "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(60)",
        ]
    )
    assert proc.pid in registry.active_pids()
    time.sleep(0.05)

    killed = registry.kill_all(grace_s=0.25)
    assert killed == 1
    assert proc.poll() is not None
    assert registry.active_pids() == []

    with pytest.raises(ConnectorCancelledError):
        registry.spawn([sys.executable, "-c", "print('should not run')"])


class _FakeGpuConnector:
    def __init__(self, *, burn_rate: float = 2.0, available_budget: float | None = 100.0) -> None:
        self.burn_rate = burn_rate
        self.available_budget = available_budget
        self.events: list[tuple[Any, ...]] = []
        self.active_handles: dict[str, WorkerHandle] = {}
        self.fail_next_provision = False

    @property
    def name(self) -> str:
        return "colab"

    def probe(self, spec: ResourceSpec) -> CapacityQuote:
        return CapacityQuote(
            backend="colab",
            available=True,
            gpu_shape=spec.gpu,
            estimated_burn_rate_per_hr=self.burn_rate,
            available_budget=self.available_budget,
        )

    def provision(
        self,
        spec: ResourceSpec,
        *,
        lease_id: str,
        hard_ttl_s: int = 43200,
        idle_reap_s: int = 900,
    ) -> WorkerHandle:
        self.events.append(("provision", lease_id, spec.gpu))
        if self.fail_next_provision:
            self.fail_next_provision = False
            raise RuntimeError("simulated provision crash")
        handle = WorkerHandle(
            lease_id=lease_id,
            backend="colab",
            worker_ref=f"vm-{spec.gpu}-{lease_id}",
            gpu_shape=spec.gpu,
            work_dir="/content/work",
            burn_rate_per_hr=self.burn_rate,
        )
        self.active_handles[lease_id] = handle
        return handle

    def stage_in(
        self,
        handle: WorkerHandle,
        local_src: Path,
        remote_dst: str,
        *,
        cache_sha256: str | None = None,
        exclude_dirs: frozenset[str] = frozenset(),
    ) -> StageManifest:
        raise NotImplementedError

    def submit(self, handle: WorkerHandle, job: JobSpec) -> JobRef:
        raise NotImplementedError

    def poll(self, ref: JobRef) -> JobStatus:
        raise NotImplementedError

    def tail_logs(
        self, ref: JobRef, *, offset: int = 0, max_bytes: int = 65536
    ) -> tuple[bytes, int]:
        raise NotImplementedError

    def stage_out(self, handle: WorkerHandle, remote_src: str, local_dst: Path) -> VerifiedManifest:
        raise NotImplementedError

    def heartbeat(self, handle: WorkerHandle) -> HeartbeatStatus:
        return HeartbeatStatus(
            lease_id=handle.lease_id,
            alive=handle.lease_id in self.active_handles,
            gpu_shape=handle.gpu_shape,
            burn_rate_per_hr=self.burn_rate,
        )

    def terminate(self, handle: WorkerHandle) -> None:
        self.events.append(("terminate", handle.lease_id))
        self.active_handles.pop(handle.lease_id, None)

    def list_leases(self) -> list[WorkerHandle]:
        return list(self.active_handles.values())


def test_lease_manager_writes_provisioning_before_call_and_recycles_on_gpu_escalation(
    sandbox_tmp_dir: Path,
) -> None:
    global_db = GlobalLeaseDB(sandbox_tmp_dir / "global_leases.db")
    seen_before_provision: list[LeaseState] = []

    class _CheckingConnector(_FakeGpuConnector):
        def provision(
            self,
            spec: ResourceSpec,
            *,
            lease_id: str,
            hard_ttl_s: int = 43200,
            idle_reap_s: int = 900,
        ) -> WorkerHandle:
            row = global_db.get_lease(lease_id)
            assert row is not None, "Write-ahead PROVISIONING row must exist before provision()"
            seen_before_provision.append(row.state)
            assert row.state == LeaseState.PROVISIONING
            return super().provision(
                spec, lease_id=lease_id, hard_ttl_s=hard_ttl_s, idle_reap_s=idle_reap_s
            )

    connector = _CheckingConnector(burn_rate=2.0)
    mgr = LeaseManager(
        global_db,
        "lab-alpha",
        {"colab": connector},
        max_budget=20.0,
        reserve_budget=2.0,
        idle_reap_s=900,
        auto_start_reaper=False,
    )
    try:
        h_t4 = mgr.acquire_warm_worker("colab", ResourceSpec(backend="colab", gpu="T4"))
        assert seen_before_provision == [LeaseState.PROVISIONING]
        lease_t4 = global_db.get_lease(h_t4.lease_id)
        assert lease_t4 is not None and lease_t4.state == LeaseState.ACTIVE

        # Re-acquiring same (backend, T4) reuses the warm worker without calling provision again.
        h_t4_reused = mgr.acquire_warm_worker("colab", ResourceSpec(backend="colab", gpu="T4"))
        assert h_t4_reused.lease_id == h_t4.lease_id
        assert len([e for e in connector.events if e[0] == "provision"]) == 1

        # Escalating T4 -> A100 MUST terminate T4 cleanly before provisioning A100.
        h_a100 = mgr.acquire_warm_worker("colab", ResourceSpec(backend="colab", gpu="A100"))
        assert h_a100.lease_id != h_t4.lease_id
        assert h_a100.gpu_shape == "A100"
        t4_after = global_db.get_lease(h_t4.lease_id)
        assert t4_after is not None and t4_after.state == LeaseState.TERMINATED
        assert ("terminate", h_t4.lease_id) in connector.events
        term_idx = connector.events.index(("terminate", h_t4.lease_id))
        prov_a100_idx = connector.events.index(("provision", h_a100.lease_id, "A100"))
        assert term_idx < prov_a100_idx

        # Simulated provision failure MUST invoke terminate() on pending lease and mark FAILED.
        connector.fail_next_provision = True
        mgr.release_lab_leases()
        with pytest.raises(RuntimeError, match="simulated provision crash"):
            mgr.acquire_warm_worker("colab", ResourceSpec(backend="colab", gpu="L4"))
        failed_leases = global_db.list_leases(lab_id="lab-alpha", states=[LeaseState.FAILED])
        assert len(failed_leases) == 1
        assert ("terminate", failed_leases[0].lease_id) in connector.events
    finally:
        mgr.release_lab_leases()
        global_db.close()


def test_lease_manager_blocks_provision_when_budget_exhausted_and_reaps_idle_workers(
    sandbox_tmp_dir: Path,
) -> None:
    global_db = GlobalLeaseDB(sandbox_tmp_dir / "global_leases.db")
    connector = _FakeGpuConnector(burn_rate=2.0, available_budget=100.0)
    # Option A: max_budget=8.0 is full spendable cap; reserve_budget=25.0 (> max_budget!) is
    # strictly the minimum external account balance floor.
    mgr = LeaseManager(
        global_db,
        "lab-beta",
        {"colab": connector},
        max_budget=8.0,
        reserve_budget=25.0,
        idle_reap_s=60,
        auto_start_reaper=False,
    )
    try:
        # Acquire worker consuming 4.0 out of full 8.0 spendable cap.
        h1 = mgr.acquire_warm_worker(
            "colab", ResourceSpec(backend="colab", gpu="T4"), max_lease_budget=4.0
        )
        mgr.touch_activity(h1.lease_id)

        # While a job is actively running on h1, idle reap must NOT terminate it.
        mgr.begin_job(h1.lease_id, "job-running")
        future_t = datetime.now(UTC) + timedelta(seconds=120)
        assert mgr.reap_idle_workers(now=future_t) == []
        assert h1.lease_id in connector.active_handles

        # Once job ends, lease becomes IDLE and past idle_reap_s is reaped.
        mgr.end_job(h1.lease_id, "job-running")
        reaped = mgr.reap_idle_workers(now=datetime.now(UTC) + timedelta(seconds=120))
        assert reaped == [h1.lease_id]
        assert h1.lease_id not in connector.active_handles
        assert global_db.get_lease(h1.lease_id).state == LeaseState.TERMINATED  # type: ignore[union-attr]

        # Test automatic background reaper thread with idle_reap_s=1.
        auto_mgr = LeaseManager(
            global_db,
            "lab-auto",
            {"colab": connector},
            max_budget=8.0,
            reserve_budget=25.0,
            idle_reap_s=1,
            reaper_interval_s=0.05,
            auto_start_reaper=True,
        )
        try:
            h_auto = auto_mgr.acquire_warm_worker(
                "colab", ResourceSpec(backend="colab", gpu="T4"), max_lease_budget=2.0
            )
            _wait_until(lambda: h_auto.lease_id not in connector.active_handles, timeout_s=4.0)
            row_auto = global_db.get_lease(h_auto.lease_id)
            assert row_auto is not None and row_auto.state == LeaseState.TERMINATED
        finally:
            auto_mgr.release_lab_leases()

        # Exhaust lab-beta's full max_budget (8.0) and verify lab-beta is blocked BEFORE
        # probe/provision, while a separate lab (lab-gamma) with its own 8.0 cap is unaffected.
        remaining_beta = 8.0 - global_db.cross_lab_committed_budget(lab_id="lab-beta")
        h2 = mgr.acquire_warm_worker(
            "colab", ResourceSpec(backend="colab", gpu="T4"), max_lease_budget=remaining_beta
        )
        mgr_beta_ssh = LeaseManager(
            global_db,
            "lab-beta",
            {"colab": connector, "ssh": connector},
            max_budget=8.0,
            reserve_budget=25.0,
            idle_reap_s=60,
            auto_start_reaper=False,
        )
        provisions_before = len([e for e in connector.events if e[0] == "provision"])
        with pytest.raises(BudgetExceededError):
            mgr_beta_ssh.acquire_warm_worker(
                "ssh", ResourceSpec(backend="ssh", gpu="L4"), max_lease_budget=1.0
            )
        assert len([e for e in connector.events if e[0] == "provision"]) == provisions_before

        mgr2 = LeaseManager(
            global_db,
            "lab-gamma",
            {"colab": connector},
            max_budget=8.0,
            reserve_budget=25.0,
            idle_reap_s=60,
            auto_start_reaper=False,
        )
        # lab-gamma has 0.0 spent of its own 8.0 cap, so lab-beta's spend does NOT block it.
        h_gamma = mgr2.acquire_warm_worker(
            "colab", ResourceSpec(backend="colab", gpu="T4"), max_lease_budget=2.0
        )
        assert h_gamma.lease_id != h2.lease_id
        mgr2.terminate_lease(h_gamma.lease_id)

        # Account balance <= reserve_budget (25.0) STILL blocks all labs across the account.
        mgr.terminate_lease(h2.lease_id)
        connector.available_budget = 25.0
        with pytest.raises(BudgetExceededError):
            mgr2.acquire_warm_worker(
                "colab", ResourceSpec(backend="colab", gpu="T4"), max_lease_budget=1.0
            )

        # Verify reap_all_orphans cleans up across labs.
        connector.available_budget = 100.0
        h3 = mgr2.acquire_warm_worker(
            "colab", ResourceSpec(backend="colab", gpu="T4"), max_lease_budget=2.0
        )
        orphans = mgr.reap_all_orphans()
        assert h3.lease_id in orphans
        assert connector.list_leases() == []
    finally:
        mgr.release_lab_leases()
        global_db.close()


def test_connector_registry_discovers_builtin_entry_points(sandbox_tmp_dir: Path) -> None:
    names = list_connectors()
    assert {"local", "colab", "ssh"}.issubset(set(names))

    eps = discover_connectors()
    assert isinstance(eps, Mapping)
    assert eps["local"].value == "weave.connectors.local:LocalConnector"
    assert eps["colab"].value == "weave.connectors.colab:ColabConnector"
    assert eps["ssh"].value == "weave.connectors.ssh:SshConnector"

    local_cls = load_connector_class("local")
    assert local_cls is LocalConnector

    instance = get_connector(
        "local",
        sandbox=BwrapSandbox(use_cgroups=False),
        state_root=sandbox_tmp_dir / "reg_state",
        default_work_dir=sandbox_tmp_dir / "reg_work",
    )
    assert isinstance(instance, LocalConnector)
    assert instance.name == "local"

    with pytest.raises(KeyError):
        load_connector_class("does-not-exist")


def test_checkpoint_mirror_worker_resumes_snapshot_sequence_across_restarts(
    sandbox_tmp_dir: Path,
) -> None:
    remote_dir = sandbox_tmp_dir / "remote_restart"
    local_target = sandbox_tmp_dir / "workspace" / "ckpt_restart"
    mirror_archive = sandbox_tmp_dir / "mirrors" / "job-restart"
    remote_dir.mkdir(parents=True)

    def pull_fn(staging_dir: Path) -> None:
        for item in sorted(remote_dir.iterdir()):
            if item.name.endswith((".tmp", ".part")):
                continue
            (staging_dir / item.name).write_bytes(item.read_bytes())

    # Worker 1 executes two syncs -> snap_000001_*, snap_000002_*
    (remote_dir / "weights.bin").write_bytes(b"ckpt-v1")
    worker1 = CheckpointMirrorWorker(
        interval_s=1.0,
        remote_probe_fn=lambda: probe_checkpoint_directory(remote_dir),
        pull_fn=pull_fn,
        local_target_dir=local_target,
        mirror_archive_dir=mirror_archive,
        keep_last=2,
        job_id="job-restart",
    )
    rec1 = worker1.sync_once()
    assert rec1 is not None
    assert Path(rec1.snapshot_path).name.startswith("snap_000001_")

    (remote_dir / "weights.bin").write_bytes(b"ckpt-v2")
    rec2 = worker1.sync_once()
    assert rec2 is not None
    assert Path(rec2.snapshot_path).name.startswith("snap_000002_")

    # Worker 2 restarts against the existing mirror_archive_dir -> 3rd sync MUST be snap_000003_*
    # and MUST prune snap_000001_* while retaining snap_000002_* and snap_000003_*.
    (remote_dir / "weights.bin").write_bytes(b"ckpt-v3")
    worker2 = CheckpointMirrorWorker(
        interval_s=1.0,
        remote_probe_fn=lambda: probe_checkpoint_directory(remote_dir),
        pull_fn=pull_fn,
        local_target_dir=local_target,
        mirror_archive_dir=mirror_archive,
        keep_last=2,
        job_id="job-restart",
    )
    rec3 = worker2.sync_once()
    assert rec3 is not None
    assert Path(rec3.snapshot_path).name.startswith("snap_000003_")

    snap_names = sorted(
        p.name for p in mirror_archive.iterdir() if p.is_dir() and not p.name.startswith(".")
    )
    assert len(snap_names) == 2
    assert snap_names[0].startswith("snap_000002_")
    assert snap_names[1].startswith("snap_000003_")
    assert (local_target / "weights.bin").read_bytes() == b"ckpt-v3"

    # Also verify extra stray file detection error reports extra=[...] accurately.
    (remote_dir / "weights.bin").write_bytes(b"ckpt-v4")

    def pull_with_extra(staging_dir: Path) -> None:
        pull_fn(staging_dir)
        (staging_dir / "stray.bin").write_bytes(b"unexpected")

    worker3 = CheckpointMirrorWorker(
        interval_s=1.0,
        remote_probe_fn=lambda: probe_checkpoint_directory(remote_dir),
        pull_fn=pull_with_extra,
        local_target_dir=local_target,
        mirror_archive_dir=mirror_archive,
        keep_last=2,
        job_id="job-restart",
    )
    with pytest.raises(SyncIntegrityError, match=r"extra=\['stray\.bin'\]"):
        worker3.sync_once()


def test_lease_manager_serializes_concurrent_acquire_and_replaces_expired_hard_ttl(
    sandbox_tmp_dir: Path,
) -> None:
    global_db = GlobalLeaseDB(sandbox_tmp_dir / "global_leases_conc.db")
    prov_entered = threading.Event()
    release_prov = threading.Event()
    non_blocking_ok = threading.Event()

    class _SlowProvisionConnector(_FakeGpuConnector):
        def provision(
            self,
            spec: ResourceSpec,
            *,
            lease_id: str,
            hard_ttl_s: int = 43200,
            idle_reap_s: int = 900,
        ) -> WorkerHandle:
            prov_entered.set()
            assert release_prov.wait(timeout=5.0)
            return super().provision(
                spec, lease_id=lease_id, hard_ttl_s=hard_ttl_s, idle_reap_s=idle_reap_s
            )

    connector = _SlowProvisionConnector(burn_rate=2.0)
    mgr = LeaseManager(
        global_db,
        "lab-conc",
        {"colab": connector},
        max_budget=20.0,
        reserve_budget=2.0,
        idle_reap_s=900,
        hard_ttl_s=60,
        auto_start_reaper=False,
    )
    try:
        # Pre-create a lease on another backend to verify begin_job/end_job are NOT blocked
        # while slow colab connector.provision() runs.
        local_conn = _FakeGpuConnector(burn_rate=0.0)
        mgr._connectors["local_other"] = local_conn
        h_other = mgr.acquire_warm_worker("local_other", ResourceSpec(backend="local_other"))

        with ThreadPoolExecutor(max_workers=2) as pool:
            f1 = pool.submit(
                mgr.acquire_warm_worker, "colab", ResourceSpec(backend="colab", gpu="T4")
            )
            assert prov_entered.wait(timeout=3.0)
            # Launch second concurrent colab acquire AND run begin_job/end_job on other lease.
            f2 = pool.submit(
                mgr.acquire_warm_worker, "colab", ResourceSpec(backend="colab", gpu="T4")
            )
            mgr.begin_job(h_other.lease_id, "j1")
            mgr.end_job(h_other.lease_id, "j1")
            non_blocking_ok.set()
            release_prov.set()
            h1 = f1.result(timeout=5.0)
            h2 = f2.result(timeout=5.0)

        assert non_blocking_ok.is_set()
        assert h1.lease_id == h2.lease_id
        assert len([e for e in connector.events if e[0] == "provision"]) == 1
        assert len(connector.list_leases()) == 1

        # Now verify expired hard_ttl_s lease is terminated and replaced on acquire.
        ttl_db = GlobalLeaseDB(sandbox_tmp_dir / "global_leases_ttl.db")
        ttl_conn = _FakeGpuConnector(burn_rate=2.0)
        ttl_mgr = LeaseManager(
            ttl_db,
            "lab-ttl",
            {"colab": ttl_conn},
            max_budget=20.0,
            reserve_budget=2.0,
            idle_reap_s=60,
            hard_ttl_s=1,
            auto_start_reaper=False,
        )
        try:
            h_old = ttl_mgr.acquire_warm_worker("colab", ResourceSpec(backend="colab", gpu="T4"))
            time.sleep(1.1)
            h_new = ttl_mgr.acquire_warm_worker("colab", ResourceSpec(backend="colab", gpu="T4"))
            assert h_new.lease_id != h_old.lease_id
            old_row = ttl_db.get_lease(h_old.lease_id)
            new_row = ttl_db.get_lease(h_new.lease_id)
            assert old_row is not None and old_row.state == LeaseState.TERMINATED
            assert new_row is not None and new_row.state == LeaseState.ACTIVE
            assert ("terminate", h_old.lease_id) in ttl_conn.events
        finally:
            ttl_mgr.release_lab_leases()
            ttl_db.close()
    finally:
        mgr.release_lab_leases()
        global_db.close()


def test_final_review_leases_supervisor_policy_connector_and_local_offline_egress(
    sandbox_tmp_dir: Path,
) -> None:
    from weave.connectors.colab import ColabConnector
    from weave.connectors.ssh import SshConnector
    from weave.types import CampaignPolicy

    # 1. C1: LeaseManager.end_job is strictly monotonic (never clobbers higher warm-lease cost).
    gdb = GlobalLeaseDB(sandbox_tmp_dir / "mono_leases.db")
    conn = _FakeGpuConnector(burn_rate=2.0)
    mgr = LeaseManager(
        gdb,
        "lab-mono",
        {"colab": conn},
        max_budget=50.0,
        reserve_budget=5.0,
        auto_start_reaper=False,
    )
    try:
        h = mgr.acquire_warm_worker("colab", ResourceSpec(backend="colab", gpu="T4"))
        mgr.begin_job(h.lease_id, "j1")
        mgr.begin_job(h.lease_id, "j2")
        mgr.touch_activity(h.lease_id, estimated_cost=4.5)

        # Completing j1 while j2 is still running with a smaller delta must keep >= 4.5.
        mgr.end_job(h.lease_id, "j1", estimated_cost=0.1)
        rec_mid = gdb.get_lease(h.lease_id)
        assert rec_mid is not None and rec_mid.estimated_cost >= 4.5

        # Completing j2 (transitioning to IDLE) with smaller delta must STILL keep >= 4.5.
        mgr.end_job(h.lease_id, "j2", estimated_cost=0.05)
        rec_end = gdb.get_lease(h.lease_id)
        assert rec_end is not None
        assert rec_end.state == LeaseState.IDLE
        assert rec_end.estimated_cost >= 4.5

        # 2. C3: acquire_warm_worker terminates provisioned handle & clears _handles on DB failure.
        orig_transition = gdb.transition_lease

        def _boom_on_active(lease_id: str, new_state: LeaseState, **kwargs: Any) -> Any:
            if new_state == LeaseState.ACTIVE:
                raise RuntimeError("simulated DB active failure")
            return orig_transition(lease_id, new_state, **kwargs)

        gdb.transition_lease = _boom_on_active  # type: ignore[method-assign]
        try:
            conn.events.clear()
            with pytest.raises(RuntimeError, match="simulated DB active failure"):
                mgr.acquire_warm_worker("colab", ResourceSpec(backend="colab", gpu="A100"))
            term_events = [ev[1] for ev in conn.events if ev[0] == "terminate"]
            prov_events = [ev[1] for ev in conn.events if ev[0] == "provision"]
            assert len(prov_events) == 1
            leaked_id = prov_events[0]
            assert leaked_id in term_events
            assert leaked_id not in mgr._handles
            failed_lease = gdb.get_lease(leaked_id)
            assert failed_lease is not None and failed_lease.state == LeaseState.FAILED
        finally:
            gdb.transition_lease = orig_transition  # type: ignore[method-assign]
    finally:
        mgr.release_lab_leases()
        gdb.close()

    # 3. I2: Supervisor handles Popen OSError cleanly (writes FAILED state.json + logs error)
    #    and rejects '.' / '..' job_ids.
    for bad_id in (".", "..", "a/b", ""):
        with pytest.raises(ValueError, match="Invalid job_id"):
            render_remote_supervisor_script(bad_id, ["echo", "hi"], str(sandbox_tmp_dir))

    sup_dir = sandbox_tmp_dir / "sup_oserror"
    sup_dir.mkdir(parents=True, exist_ok=True)
    state_dir = sup_dir / "state"
    script_text = render_remote_supervisor_script(
        "job-missing-bin",
        ["/nonexistent-weave-binary-does-not-exist-xyz"],
        str(sup_dir),
        state_dir=str(state_dir),
    )
    script_file = sup_dir / "sup.py"
    script_file.write_text(script_text, encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, str(script_file)],
        capture_output=True,
        text=True,
        timeout=10.0,
        check=False,
    )
    assert proc.returncode == 127
    state_json = json.loads((state_dir / "state.json").read_text(encoding="utf-8"))
    assert state_json["state"] == "FAILED"
    assert state_json["exit_code"] == 127
    assert "spawn_error" in str(state_json["reason"])
    assert "Failed to launch command" in (state_dir / "job.log").read_text(encoding="utf-8")

    # 4. I10: ColabConnector.from_policy & get_connector(..., policy=policy) wiring.
    pol_with_budget = CampaignPolicy(
        lab_id="lab-pol",
        max_compute_budget=30.0,
        reserve_budget=5.0,
        checkpoint_sync_interval_s=180,
        checkpoint_mirror_keep_last=4,
        max_preempt_retries=3,
    )
    colab_inst = get_connector("colab", policy=pol_with_budget)
    assert isinstance(colab_inst, ColabConnector)
    assert colab_inst.config.max_ccu == pytest.approx(30.0)
    assert colab_inst.config.reserve_ccu == pytest.approx(5.0)
    assert colab_inst.config.checkpoint_sync_interval_s == pytest.approx(180.0)
    assert colab_inst.config.checkpoint_mirror_keep_last == 4
    assert colab_inst.config.max_preempt_retries == 3
    assert colab_inst.config.auto_watchdog is True

    pol_zero = CampaignPolicy(lab_id="lab-zero", max_compute_budget=0.0, reserve_budget=0.0)
    colab_zero = get_connector("colab", policy=pol_zero)
    assert isinstance(colab_zero, ColabConnector)
    assert colab_zero.config.auto_watchdog is False
    assert colab_zero.config.max_ccu is None
    assert colab_zero.config.reserve_ccu is None

    ssh_inst = get_connector("ssh", policy=pol_with_budget)
    assert isinstance(ssh_inst, SshConnector)

    # 5. I15: LocalConnector.submit does NOT inherit self._egress_sock when network_none=True.
    captured_specs: list[Any] = []

    class _SpySandbox(BwrapSandbox):
        def popen(self, spec: Any, **kwargs: Any) -> Any:
            captured_specs.append(spec)
            return super().popen(spec, **kwargs)

    spy_sb = _SpySandbox(use_cgroups=False)
    fake_sock = sandbox_tmp_dir / "egress.sock"
    fake_sock.write_text("", encoding="utf-8")
    local_conn = LocalConnector(
        sandbox=spy_sb,
        state_root=sandbox_tmp_dir / "local_offline_state",
        default_work_dir=sandbox_tmp_dir / "local_offline_ws",
        egress_sock=fake_sock,
        scratch_dir=sandbox_tmp_dir / "local_offline_scratch",
    )
    lh = local_conn.provision(ResourceSpec(backend="local"), lease_id="lease-local-off")
    try:
        ref = local_conn.submit(
            lh,
            JobSpec(
                job_id="job-offline-check",
                cmd=[sys.executable, "-c", "print('ok')"],
                network_none=True,
                egress_sock=None,
            ),
        )
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            if local_conn.poll(ref).state == JobState.SUCCEEDED:
                break
            time.sleep(0.02)
        assert len(captured_specs) == 1
        assert captured_specs[0].egress_sock is None
    finally:
        local_conn.terminate(lh)


def test_lease_manager_normalizes_gpu_case_and_reuses_any_gpu_warm_worker(
    sandbox_tmp_dir: Path,
) -> None:
    """Case-insensitive GPU shapes reuse leases, and reuse_any_gpu=True preserves active GPU VMs."""
    from weave.types import CampaignPolicy, LeaseRecord, normalize_gpu_shape

    assert normalize_gpu_shape(" t4+hm ") == "T4+HM"
    assert normalize_gpu_shape("   ") is None
    assert normalize_gpu_shape(None) is None

    pol = CampaignPolicy(lab_id="lab-norm", allowed_gpus=["t4+hm", " a100+hm "])
    assert pol.allowed_gpus == ["T4+HM", "A100+HM"]

    spec_lower = ResourceSpec(backend="colab", gpu="t4+hm")
    assert spec_lower.gpu == "T4+HM"
    rec_lower = LeaseRecord(
        lease_id="lease-norm",
        lab_id="lab-norm",
        idempotency_key="k1",
        backend="colab",
        gpu_shape="a100+hm",
    )
    assert rec_lower.gpu_shape == "A100+HM"

    global_db = GlobalLeaseDB(sandbox_tmp_dir / "global_leases_norm.db")
    connector = _FakeGpuConnector(burn_rate=1.27, available_budget=100.0)
    mgr = LeaseManager(
        global_db,
        "lab-norm",
        {"colab": connector},
        max_budget=50.0,
        reserve_budget=5.0,
        idle_reap_s=900,
        auto_start_reaper=False,
    )
    try:
        h1 = mgr.acquire_warm_worker("colab", ResourceSpec(backend="colab", gpu="t4+hm"))
        assert h1.gpu_shape == "T4+HM"

        # Mixed/upper case requests MUST reuse the exact same warm worker without reprovisioning.
        h2 = mgr.acquire_warm_worker("colab", ResourceSpec(backend="colab", gpu="T4+HM"))
        h3 = mgr.acquire_warm_worker("colab", ResourceSpec(backend="colab", gpu="T4+hm"))
        assert h2.lease_id == h1.lease_id
        assert h3.lease_id == h1.lease_id
        assert len([e for e in connector.events if e[0] == "provision"]) == 1
        assert len([e for e in connector.events if e[0] == "terminate"]) == 0

        # reuse_any_gpu=True with gpu=None MUST keep the warm T4+HM worker alive.
        h_eval = mgr.acquire_warm_worker(
            "colab",
            ResourceSpec(backend="colab", gpu=None),
            reuse_any_gpu=True,
        )
        assert h_eval.lease_id == h1.lease_id
        assert h_eval.gpu_shape == "T4+HM"
        assert len([e for e in connector.events if e[0] == "provision"]) == 1
        assert len([e for e in connector.events if e[0] == "terminate"]) == 0

        # Explicitly requesting a different shape without reuse_any_gpu still escalates cleanly.
        h_a100 = mgr.acquire_warm_worker("colab", ResourceSpec(backend="colab", gpu="a100+hm"))
        assert h_a100.lease_id != h1.lease_id
        assert h_a100.gpu_shape == "A100+HM"
        assert ("terminate", h1.lease_id) in connector.events
    finally:
        mgr.release_lab_leases()
        global_db.close()


def test_checkpoint_mirror_worker_anchor_root_rejects_intermediate_symlink_swap(
    sandbox_tmp_dir: Path,
) -> None:
    """C3: CheckpointMirrorWorker rejects intermediate symlink swaps beneath anchor_root."""
    remote_dir = sandbox_tmp_dir / "remote_c3"
    remote_dir.mkdir(parents=True)
    (remote_dir / "weights.bin").write_bytes(b"v1-weights")

    worktree = sandbox_tmp_dir / "worktree"
    sub_dir = worktree / "sub"
    sub_dir.mkdir(parents=True)
    outside = sandbox_tmp_dir / "outside_target"
    outside.mkdir()

    local_target = sub_dir / "ckpt"
    mirror_archive = sandbox_tmp_dir / "mirrors" / "job-c3"

    def pull_fn(staging_dir: Path) -> None:
        for item in sorted(remote_dir.iterdir()):
            (staging_dir / item.name).write_bytes(item.read_bytes())

    worker = CheckpointMirrorWorker(
        interval_s=1.0,
        remote_probe_fn=lambda: probe_checkpoint_directory(remote_dir),
        pull_fn=pull_fn,
        local_target_dir=local_target,
        mirror_archive_dir=mirror_archive,
        keep_last=2,
        job_id="job-c3",
        anchor_root=worktree,
    )
    rec = worker.sync_once()
    assert rec is not None
    assert (local_target / "weights.bin").read_bytes() == b"v1-weights"

    # Simulate Zone 2 swapping intermediate `worktree/sub` for a symlink to `outside`!
    import shutil

    shutil.rmtree(sub_dir)
    sub_dir.symlink_to(outside)
    (remote_dir / "weights.bin").write_bytes(b"v2-weights")

    with pytest.raises(SymlinkViolationError):
        worker.sync_once()
    assert not (outside / "ckpt").exists()

    # Target completely outside anchor_root also fails with PathContainmentError.
    worker_escape = CheckpointMirrorWorker(
        interval_s=1.0,
        remote_probe_fn=lambda: probe_checkpoint_directory(remote_dir),
        pull_fn=pull_fn,
        local_target_dir=outside / "escaped_ckpt",
        mirror_archive_dir=sandbox_tmp_dir / "mirrors" / "job-c3-esc",
        keep_last=2,
        job_id="job-c3-esc",
        anchor_root=worktree,
    )
    with pytest.raises(PathContainmentError):
        worker_escape.sync_once()


def test_unpack_and_verify_chunks_enforces_tar_member_and_uncompressed_byte_bounds(
    sandbox_tmp_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """M3: unpack_and_verify_chunks rejects tar bombs exceeding member or byte bounds."""
    import hashlib

    from weave.connectors import sync as sync_mod

    assert sync_mod.MAX_TAR_MEMBERS == 100_000
    assert sync_mod.MAX_TAR_UNCOMPRESSED_BYTES == 8 * 1024 * 1024 * 1024

    def _build_chunk_manifest(
        dir_path: Path, entries: list[tuple[str, bytes]]
    ) -> Path:
        dir_path.mkdir(parents=True, exist_ok=True)
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w:gz") as tf:
            for name, payload in entries:
                info = tarfile.TarInfo(name)
                info.size = len(payload)
                tf.addfile(info, io.BytesIO(payload))
        archive_bytes = buf.getvalue()
        (dir_path / "chunk_00000.bin").write_bytes(archive_bytes)
        archive_sha = hashlib.sha256(archive_bytes).hexdigest()
        mpath = dir_path / "manifest.sha256"
        mpath.write_text(
            json.dumps(
                {
                    "version": 1,
                    "archive_name": "archive.tar.gz",
                    "archive_sha256": archive_sha,
                    "tree_sha256": None,
                    "source_kind": "dir",
                    "total_bytes": len(archive_bytes),
                    "payload_bytes": sum(len(p) for _, p in entries),
                    "file_count": len(entries),
                    "max_chunk_bytes": len(archive_bytes) + 1,
                    "chunks": [
                        {
                            "index": 0,
                            "filename": "chunk_00000.bin",
                            "size": len(archive_bytes),
                            "sha256": archive_sha,
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        return mpath

    # 1. Exceeding MAX_TAR_MEMBERS raises SyncIntegrityError before extraction.
    m_members = _build_chunk_manifest(
        sandbox_tmp_dir / "bomb_members",
        [(f"f_{i}.txt", b"x") for i in range(4)],
    )
    dest_members = sandbox_tmp_dir / "out_members"
    with monkeypatch.context() as mp:
        mp.setattr(sync_mod, "MAX_TAR_MEMBERS", 3)
        with pytest.raises(SyncIntegrityError, match="member count"):
            unpack_and_verify_chunks(m_members, dest_members)
    assert not dest_members.exists()

    # 2. Exceeding MAX_TAR_UNCOMPRESSED_BYTES raises SyncIntegrityError before extraction.
    m_bytes = _build_chunk_manifest(
        sandbox_tmp_dir / "bomb_bytes",
        [("big_zero.bin", b"\x00" * 2048)],
    )
    dest_bytes = sandbox_tmp_dir / "out_bytes"
    with monkeypatch.context() as mp:
        mp.setattr(sync_mod, "MAX_TAR_UNCOMPRESSED_BYTES", 1024)
        with pytest.raises(SyncIntegrityError, match="uncompressed size"):
            unpack_and_verify_chunks(m_bytes, dest_bytes)
    assert not dest_bytes.exists()


def test_unpack_and_verify_chunks_anchor_root_rejects_intermediate_symlink_swap(
    sandbox_tmp_dir: Path,
) -> None:
    """C3: unpack_and_verify_chunks stages in Zone 1 and rejects intermediate symlinks."""
    src_dir = sandbox_tmp_dir / "unpack_src"
    src_dir.mkdir()
    (src_dir / "model.bin").write_bytes(b"verified-model-bytes")
    chunks_dir = sandbox_tmp_dir / "unpack_chunks"
    manifest_path = pack_chunked_archive(src_dir, chunks_dir, max_chunk_bytes=64 * 1024)

    worktree = sandbox_tmp_dir / "worktree"
    worktree.mkdir()
    outside = sandbox_tmp_dir / "outside_dir"
    outside.mkdir()
    (worktree / "sub").symlink_to(outside)

    # Intermediate symlink swap under anchor_root must fail closed with zero writes outside.
    with pytest.raises(SymlinkViolationError):
        unpack_and_verify_chunks(
            manifest_path,
            worktree / "sub" / "ckpt",
            anchor_root=worktree,
        )
    assert list(outside.iterdir()) == []

    # Destination escaping anchor_root must fail with PathContainmentError.
    with pytest.raises(PathContainmentError):
        unpack_and_verify_chunks(
            manifest_path,
            outside / "escaped",
            anchor_root=worktree,
        )
    assert list(outside.iterdir()) == []

    # Valid relative destination resolves cleanly inside anchor_root.
    unpack_and_verify_chunks(manifest_path, Path("clean/ckpt"), anchor_root=worktree)
    assert (worktree / "clean" / "ckpt" / "model.bin").read_bytes() == b"verified-model-bytes"
