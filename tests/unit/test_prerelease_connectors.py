"""Regression tests for pre-release connector & lease findings (H11-H17, M9-M14, L15)."""

from __future__ import annotations

import contextlib
import json
import os
import posixpath
import shutil
import subprocess
import sys
import threading
import time
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from weave.connectors import colab as colab_mod
from weave.connectors._remote import (
    parse_marked_json,
    render_remote_clean_pgids_code,
    render_remote_launch_code,
)
from weave.connectors.base import (
    CapacityQuote,
    CapacityUnavailableError,
    ConnectorCancelledError,
    ConnectorError,
    ConnectorPolicyError,
    HeartbeatStatus,
    JobRef,
    JobSpec,
    JobState,
    JobStatus,
    StageManifest,
    VerifiedManifest,
    WorkerHandle,
    WorkerPreemptedError,
    is_fail_fast_connector_error,
    is_transient_capacity_error,
    resolve_connector_docs_path,
    resolve_connector_gpu_catalog,
)
from weave.connectors.colab import ColabConfig, ColabConnector
from weave.connectors.ssh import SshConnector, SshTarget
from weave.connectors.supervisor import render_remote_supervisor_script
from weave.lab.db import GlobalLeaseDB
from weave.lab.leases import LeaseManager
from weave.paths import SymlinkViolationError
from weave.types import CampaignPolicy, GpuSkuInfo, LeaseRecord, LeaseState, ResourceSpec


class _StubConnector:
    """Minimal configurable ComputeConnector stub for LeaseManager regression tests."""

    def __init__(
        self,
        *,
        name: str = "colab",
        burn_rate: float = 2.0,
        available_budget: float | None = 200.0,
        work_dir: str = "/content/weave",
        endpoint: str | None = None,
    ) -> None:
        self._name = name
        self.burn_rate = burn_rate
        self.available_budget = available_budget
        self.work_dir = work_dir
        self.endpoint = endpoint
        self.terminated: list[WorkerHandle] = []
        self.active: dict[str, WorkerHandle] = {}
        self.heartbeat_alive = True

    @property
    def name(self) -> str:
        return self._name

    def probe(self, spec: ResourceSpec) -> CapacityQuote:
        return CapacityQuote(
            backend=self._name,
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
        meta: dict[str, Any] = {
            "session_name": f"weave-{lease_id}",
            "hard_ttl_s": hard_ttl_s,
            "idle_reap_s": idle_reap_s,
        }
        if self.endpoint is not None:
            meta["endpoint"] = self.endpoint
        h = WorkerHandle(
            lease_id=lease_id,
            backend=self._name,
            worker_ref=f"weave-{lease_id}",
            gpu_shape=spec.gpu,
            work_dir=self.work_dir,
            burn_rate_per_hr=self.burn_rate,
            metadata=meta,
        )
        self.active[lease_id] = h
        return h

    def stage_in(
        self,
        handle: WorkerHandle,
        local_src: Path,
        remote_dst: str,
        *,
        cache_sha256: str | None = None,
        exclude_dirs: frozenset[str] = frozenset(),
    ) -> StageManifest:
        return StageManifest(remote_path=remote_dst, local_path=local_src, sha256="a" * 64)

    def submit(self, handle: WorkerHandle, job: JobSpec) -> JobRef:
        return JobRef(
            job_id=job.job_id,
            lease_id=handle.lease_id,
            backend=self._name,
            worker_ref=handle.worker_ref,
            work_dir=handle.work_dir,
        )

    def poll(self, ref: JobRef) -> JobStatus:
        return JobStatus(job_id=ref.job_id, state=JobState.SUCCEEDED, exit_code=0)

    def tail_logs(
        self, ref: JobRef, *, offset: int = 0, max_bytes: int = 65536
    ) -> tuple[bytes, int]:
        return b"", offset

    def stage_out(
        self, handle: WorkerHandle, remote_src: str, local_dst: Path
    ) -> VerifiedManifest:
        return VerifiedManifest(remote_path=remote_src, local_path=local_dst, sha256="b" * 64)

    def heartbeat(self, handle: WorkerHandle) -> HeartbeatStatus:
        return HeartbeatStatus(
            lease_id=handle.lease_id,
            alive=self.heartbeat_alive,
            gpu_shape=handle.gpu_shape,
            burn_rate_per_hr=handle.burn_rate_per_hr,
            remaining_budget=self.available_budget,
        )

    def terminate(self, handle: WorkerHandle) -> None:
        self.terminated.append(handle)
        self.active.pop(handle.lease_id, None)

    def list_leases(self) -> list[WorkerHandle]:
        return list(self.active.values())


# ---------------------------------------------------------------------------
# H11: SshConnector._run_rsync omits --append-verify so in-place edits work
# ---------------------------------------------------------------------------


def test_h11_ssh_rsync_omits_append_verify_and_handles_inplace_edits(
    sandbox_tmp_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """H11: SshConnector._run_rsync uses `-az -s --partial` without `--append-verify`."""
    remote_root = sandbox_tmp_dir / "remote_host"
    remote_root.mkdir(parents=True)
    conn = SshConnector(
        SshTarget(
            host="example.test",
            user="tester",
            remote_root=str(remote_root),
            staging_root=sandbox_tmp_dir / "stage",
        )
    )

    recorded_rsync_argvs: list[list[str]] = []

    def _local_run_process(
        argv: Sequence[str],
        *,
        stdin_bytes: bytes | None = None,
        allow_during_stop: bool = False,
        timeout_s: float | None = None,
    ) -> tuple[int, str, str]:
        argv_list = list(argv)
        if Path(argv_list[0]).name == "ssh":
            proc = subprocess.run(
                [sys.executable, "-"],
                input=stdin_bytes,
                capture_output=True,
                check=False,
            )
            return (
                proc.returncode,
                proc.stdout.decode("utf-8", errors="replace"),
                proc.stderr.decode("utf-8", errors="replace"),
            )
        assert Path(argv_list[0]).name == "rsync"
        recorded_rsync_argvs.append(argv_list)
        assert argv_list[:4] == ["rsync", "-az", "-s", "--partial"]
        assert "--append-verify" not in argv_list

        # Execute real rsync locally (stripping `-e <ssh>` and `user@host:` prefix).
        e_idx = argv_list.index("-e")
        local_argv = argv_list[:e_idx] + argv_list[e_idx + 2 :]
        src_raw = local_argv[-2]
        dst_raw = local_argv[-1]
        local_argv[-2] = src_raw.split(":", 1)[1] if ":" in src_raw else src_raw
        local_argv[-1] = dst_raw.split(":", 1)[1] if ":" in dst_raw else dst_raw
        if shutil.which("rsync"):
            proc = subprocess.run(local_argv, capture_output=True, text=True, check=False)
            return proc.returncode, proc.stdout, proc.stderr
        # Fallback if rsync binary is absent in minimal environments
        shutil.copytree(local_argv[-2], local_argv[-1], dirs_exist_ok=True)
        return 0, "", ""

    monkeypatch.setattr(conn, "_run_process", _local_run_process)

    handle = conn.provision(ResourceSpec(backend="ssh"), lease_id="lease-h11")
    src_dir = sandbox_tmp_dir / "workspace"
    src_dir.mkdir()
    script = src_dir / "train.py"
    remote_dst = posixpath.join(handle.work_dir, "code")

    # 1. Initial upload (100 bytes).
    v1 = ("x" * 99) + "\n"
    script.write_text(v1, encoding="utf-8")
    m1 = conn.stage_in(handle, src_dir, remote_dst)
    assert Path(remote_dst, "train.py").read_text(encoding="utf-8") == v1

    # 2. Equal-size in-place edit (100 bytes, newer mtime -> would fail with --append-verify!).
    v2 = ("y" * 99) + "\n"
    assert len(v2) == len(v1)
    script.write_text(v2, encoding="utf-8")
    future_t = time.time() + 5.0
    os.utime(script, (future_t, future_t))
    m2 = conn.stage_in(handle, src_dir, remote_dst)
    assert m2.sha256 != m1.sha256
    assert Path(remote_dst, "train.py").read_text(encoding="utf-8") == v2

    # 3. Smaller in-place edit (25 bytes -> would fail with --append-verify!).
    v3 = "print('shorter script')\n"
    assert len(v3) < len(v2)
    script.write_text(v3, encoding="utf-8")
    m3 = conn.stage_in(handle, src_dir, remote_dst)
    assert m3.sha256 != m2.sha256
    assert Path(remote_dst, "train.py").read_text(encoding="utf-8") == v3
    assert len(recorded_rsync_argvs) == 3

    # ssh.md matches implementation
    ssh_doc = Path(colab_mod.__file__).resolve().parent / "docs" / "ssh.md"
    ssh_doc_text = ssh_doc.read_text(encoding="utf-8")
    assert "--append-verify" not in ssh_doc_text
    assert "rsync -az -s --partial" in ssh_doc_text


# ---------------------------------------------------------------------------
# H12: ColabConnector.probe() always uses catalog default_rate, live_rate in metadata
# ---------------------------------------------------------------------------


def test_h12_colab_probe_always_uses_catalog_default_rate_for_policy_and_billing(
    sandbox_tmp_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """H12: probe() never returns account-wide Usage rate as estimated_burn_rate_per_hr."""
    conn = ColabConnector(ColabConfig(colab_cmd="colab", keepalive_interval_s=0.0))
    usage_text = {"out": "Current balance: 150.00 compute units\nUsage rate: 0.07/hr\n"}

    def _fake_cli(
        argv: Sequence[str],
        *,
        allow_during_stop: bool = False,
        timeout_s: float | None = None,
    ) -> tuple[int, str, str]:
        if "usage" in argv:
            return 0, usage_text["out"], ""
        return 0, "ok\n", ""

    monkeypatch.setattr(conn, "_run_cli", _fake_cli)

    # Case 1: Active CPU session (0.07/hr) MUST NOT let H100 (18.05/hr) bypass allow_high_burn!
    q_h100 = conn.probe(ResourceSpec(backend="colab", gpu="H100"))
    assert q_h100.estimated_burn_rate_per_hr == pytest.approx(18.05)
    assert q_h100.metadata["live_rate"] == pytest.approx(0.07)

    gdb = GlobalLeaseDB(sandbox_tmp_dir / "h12.db")
    mgr = LeaseManager(
        gdb,
        "lab-h12",
        {"colab": conn},
        max_budget=50.0,
        reserve_budget=10.0,
        auto_start_reaper=False,
    )
    try:
        with pytest.raises(ConnectorPolicyError, match="allow_high_burn"):
            mgr.acquire_warm_worker(
                "colab",
                ResourceSpec(backend="colab", gpu="H100"),
                max_burn_rate_per_hr=2.5,
                wait_poll_schedule_s=(0.01,),
            )

        # Case 2: Two active L4s (3.24/hr) MUST NOT falsely deny probing/provisioning T4 (1.13/hr)!
        usage_text["out"] = "Current balance: 150.00 compute units\nUsage rate: 3.24/hr\n"
        q_t4 = conn.probe(ResourceSpec(backend="colab", gpu="T4"))
        assert q_t4.estimated_burn_rate_per_hr == pytest.approx(1.13)
        assert q_t4.metadata["live_rate"] == pytest.approx(3.24)

        h_t4 = mgr.acquire_warm_worker(
            "colab",
            ResourceSpec(backend="colab", gpu="T4"),
            max_burn_rate_per_hr=2.5,
            wait_poll_schedule_s=(0.01,),
        )
        assert h_t4.burn_rate_per_hr == pytest.approx(1.13)
    finally:
        mgr.release_lab_leases()
        gdb.close()


# ---------------------------------------------------------------------------
# H13: Anchored state_dir, os.kill(supervisor_pid), Colab clean_remote_pgids allow_during_stop
# ---------------------------------------------------------------------------


def test_h13_anchored_state_dir_supervisor_kill_and_colab_clean_allow_during_stop(
    sandbox_tmp_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """H13: state_dir anchored under handle.work_dir; supervisor_pid killed via os.kill."""
    # 1. ColabConnector.submit anchors state_dir under handle.work_dir even with custom job.cwd.
    colab_conn = ColabConnector(ColabConfig(colab_cmd="colab", keepalive_interval_s=0.0))
    colab_handle = WorkerHandle(
        lease_id="lease-h13-colab",
        backend="colab",
        worker_ref="weave-h13",
        work_dir="/content/weave",
    )
    colab_conn._session_active[colab_handle.lease_id] = "weave-h13"
    colab_conn._lease_sessions[colab_handle.lease_id] = "weave-h13"
    colab_conn._leases[colab_handle.lease_id] = colab_handle

    captured_colab_codes: list[str] = []

    def _fake_colab_exec(
        session_name: str,
        python_code: str,
        *,
        allow_during_stop: bool = False,
        timeout_s: float | None = None,
    ) -> tuple[int, str, str]:
        captured_colab_codes.append(python_code)
        return 0, 'WEAVE_JSON:{"pid": 999, "state_path": "/x", "log_path": "/y"}\n', ""

    monkeypatch.setattr(colab_conn, "_run_colab_exec_script", _fake_colab_exec)

    ref_colab = colab_conn.submit(
        colab_handle,
        JobSpec(
            job_id="job-branch-b1",
            cmd=["python3", "train.py"],
            cwd="/workspace/branches/b1",
        ),
    )
    assert ref_colab.work_dir == "/content/weave/branches/b1"
    assert ref_colab.state_path == "/content/weave/.weave_jobs/job-branch-b1/state.json"
    assert ref_colab.log_path == "/content/weave/.weave_jobs/job-branch-b1/job.log"

    # 2. SshConnector.submit anchors state_dir under handle.work_dir even with isolated eval cwd.
    ssh_conn = SshConnector(
        SshTarget(host="example.test", remote_root=str(sandbox_tmp_dir / "ssh_h13"))
    )
    ssh_handle = WorkerHandle(
        lease_id="lease-h13-ssh",
        backend="ssh",
        worker_ref="ssh:example.test:lease-h13-ssh",
        work_dir="/remote/leases/lease-h13-ssh/workspace",
    )
    ssh_conn._leases[ssh_handle.lease_id] = ssh_handle
    monkeypatch.setattr(
        ssh_conn,
        "_run_remote_python",
        lambda _code, **_kw: {"pid": 888, "state_path": "/s", "log_path": "/l"},
    )
    ref_ssh = ssh_conn.submit(
        ssh_handle,
        JobSpec(
            job_id="job-eval-9",
            cmd=["python3", "predict.py"],
            cwd="/remote/evals/eval_9",
        ),
    )
    assert ref_ssh.work_dir == "/remote/evals/eval_9"
    assert (
        ref_ssh.state_path
        == "/remote/leases/lease-h13-ssh/workspace/.weave_jobs/job-eval-9/state.json"
    )
    assert (
        ref_ssh.log_path
        == "/remote/leases/lease-h13-ssh/workspace/.weave_jobs/job-eval-9/job.log"
    )

    # 3. Live double-forked supervisor in custom cwd is killed by render_remote_clean_pgids_code.
    worker_root = sandbox_tmp_dir / "live_worker"
    custom_cwd = sandbox_tmp_dir / "live_eval_cwd"
    worker_root.mkdir()
    custom_cwd.mkdir()
    state_dir = worker_root / ".weave_jobs" / "job-live-clean"
    sup_script = render_remote_supervisor_script(
        job_id="job-live-clean",
        cmd=[sys.executable, "-c", "import time; time.sleep(60)"],
        work_dir=str(custom_cwd),
        state_dir=str(state_dir),
    )
    launch_code = render_remote_launch_code(sup_script, {}, str(state_dir))
    launch_proc = subprocess.run(
        [sys.executable, "-c", launch_code],
        capture_output=True,
        text=True,
        timeout=15,
        check=True,
    )
    _ = parse_marked_json(launch_proc.stdout)

    state_file = state_dir / "state.json"
    deadline = time.monotonic() + 5.0
    state_data: dict[str, Any] = {}
    while time.monotonic() < deadline:
        if state_file.is_file():
            state_data = json.loads(state_file.read_text(encoding="utf-8"))
            if state_data.get("state") == "RUNNING" and state_data.get("child_pid"):
                break
        time.sleep(0.05)
    sup_pid = int(state_data["supervisor_pid"])
    child_pid = int(state_data["child_pid"])
    # Verify double-forked supervisor is NOT a process group leader (os.killpg(sup_pid) would fail!)
    assert os.getpgid(sup_pid) != sup_pid
    try:
        clean_code = render_remote_clean_pgids_code(str(worker_root))
        clean_proc = subprocess.run(
            [sys.executable, "-c", clean_code],
            capture_output=True,
            text=True,
            timeout=15,
            check=True,
        )
        clean_res = parse_marked_json(clean_proc.stdout)
        assert sup_pid in clean_res["killed_supervisor_pids"]
        assert (
            child_pid in clean_res["killed_pgids"]
            or int(state_data["child_pgid"]) in clean_res["killed_pgids"]
        )

        # Confirm both supervisor_pid and child_pid are truly dead!
        for dead_pid in (sup_pid, child_pid):
            with pytest.raises(ProcessLookupError):
                os.kill(dead_pid, 0)
    finally:
        for maybe_pid in (child_pid, sup_pid):
            with contextlib.suppress(OSError):
                os.kill(maybe_pid, 9)

    # 4. ColabConnector.clean_remote_pgids supports allow_during_stop=True after request_stop().
    allow_flags: list[bool] = []

    def _spy_run_cli(
        argv: Sequence[str],
        *,
        allow_during_stop: bool = False,
        timeout_s: float | None = None,
    ) -> tuple[int, str, str]:
        allow_flags.append(allow_during_stop)
        return 0, 'WEAVE_JSON:{"killed_pgids": [1234], "killed_supervisor_pids": [5678]}\n', ""

    orig_exec_fn = ColabConnector._run_colab_exec_script.__get__(colab_conn, ColabConnector)
    monkeypatch.setattr(colab_conn, "_run_colab_exec_script", orig_exec_fn)
    monkeypatch.setattr(colab_conn, "_run_cli", _spy_run_cli)
    colab_conn.request_stop()

    with pytest.raises(ConnectorCancelledError):
        colab_conn.clean_remote_pgids(colab_handle, allow_during_stop=False)

    killed_count = colab_conn.clean_remote_pgids(colab_handle, allow_during_stop=True)
    assert killed_count == 2
    assert allow_flags == [True]


# ---------------------------------------------------------------------------
# H14: Cross-process flock, fresh protected_endpoints before reconcile, non-batch endpoint
# ---------------------------------------------------------------------------


def test_h14_cross_process_flock_fresh_reconcile_endpoints_and_nonbatch_endpoint(
    sandbox_tmp_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """H14: Cross-process flock serializes Colab assign; reconcile refreshes DB endpoints."""
    gdb = GlobalLeaseDB(sandbox_tmp_dir / "global_leases.db")
    expected_lock = (sandbox_tmp_dir / "colab_provision.lock").resolve()

    # 1. Cross-process flock blocks ColabConnector.provision() until child process releases it.
    conn_lock = ColabConnector(
        ColabConfig(
            colab_cmd="colab",
            staging_root=sandbox_tmp_dir / "st1",
            keepalive_interval_s=0.0,
        )
    )
    mgr = LeaseManager(
        gdb,
        "lab-h14",
        {"colab": conn_lock},
        max_budget=100.0,
        reserve_budget=5.0,
        auto_start_reaper=False,
    )
    assert conn_lock._effective_provision_lock_path() == expected_lock

    entered_new = threading.Event()

    def _fake_nonbatch_cli(
        argv: Sequence[str],
        *,
        allow_during_stop: bool = False,
        timeout_s: float | None = None,
    ) -> tuple[int, str, str]:
        if "usage" in argv:
            return 0, "Current balance: 100.00 compute units\nUsage rate: 0.00/hr\n", ""
        if "new" in argv:
            entered_new.set()
            return 0, "Session created (endpoint: m-s-nonbatch-99)\n", ""
        return 0, "ok\n", ""

    monkeypatch.setattr(conn_lock, "_run_cli", _fake_nonbatch_cli)

    ready_file = sandbox_tmp_dir / "child_locked"
    release_file = sandbox_tmp_dir / "child_release"
    locker_code = "\n".join(
        [
            "import fcntl, pathlib, time",
            f"p = pathlib.Path({str(expected_lock)!r})",
            "p.parent.mkdir(parents=True, exist_ok=True)",
            "fh = open(p, 'a+')",
            "fcntl.flock(fh.fileno(), fcntl.LOCK_EX)",
            f"pathlib.Path({str(ready_file)!r}).write_text('locked')",
            f"while not pathlib.Path({str(release_file)!r}).exists(): time.sleep(0.02)",
            "fcntl.flock(fh.fileno(), fcntl.LOCK_UN)",
            "fh.close()",
        ]
    )
    child = subprocess.Popen([sys.executable, "-c", locker_code])
    try:
        deadline = time.monotonic() + 5.0
        while not ready_file.exists() and time.monotonic() < deadline:
            time.sleep(0.02)
        assert ready_file.exists()

        acquired: list[WorkerHandle] = []
        errs: list[BaseException] = []

        def _do_acquire() -> None:
            try:
                acquired.append(
                    mgr.acquire_warm_worker("colab", ResourceSpec(backend="colab", gpu="T4"))
                )
            except BaseException as exc:
                errs.append(exc)

        t = threading.Thread(target=_do_acquire)
        t.start()
        # Must remain blocked while other process holds flock!
        assert not entered_new.wait(timeout=0.25)

        # Release child process lock -> provision immediately proceeds and persists endpoint!
        release_file.write_text("go", encoding="utf-8")
        t.join(timeout=5.0)
        assert not errs
        assert len(acquired) == 1
        assert acquired[0].metadata.get("endpoint") == "m-s-nonbatch-99"
        rec = gdb.get_lease(acquired[0].lease_id)
        assert rec is not None
        assert rec.metadata.get("endpoint") == "m-s-nonbatch-99"
    finally:
        release_file.write_text("go", encoding="utf-8")
        child.wait(timeout=5)
        mgr.release_lab_leases()

    # 2. Host-side _reconcile_leaked_endpoints refreshes protected_endpoints from global_leases.db!
    sif_file = sandbox_tmp_dir / "real_h14.sif"
    sif_file.write_bytes(b"#!/usr/bin/env run-singularity\nSIF_MAGIC\x00" + b"\x00" * 64)
    conn_batch = ColabConnector(
        ColabConfig(
            sif_path=sif_file,
            staging_root=sandbox_tmp_dir / "st2",
            keepalive_interval_s=0.0,
        )
    )
    mgr_batch = LeaseManager(
        gdb,
        "lab-h14-batch",
        {"colab": conn_batch},
        max_budget=100.0,
        reserve_budget=5.0,
        auto_start_reaper=False,
    )
    reconcile_keep_seen: list[list[str]] = []

    def _batch_timeout_cli(
        argv: Sequence[str],
        *,
        allow_during_stop: bool = False,
        timeout_s: float | None = None,
    ) -> tuple[int, str, str]:
        argv_list = list(argv)
        if "stop" in argv_list:
            return 0, "stopped\n", ""
        if any("before_eps = set(json.loads(sys.argv[2]))" in tok for tok in argv_list):
            reconcile_keep_seen.append(json.loads(argv_list[-2]))
            return 0, 'WEAVE_JSON:{"reaped": []}\n', ""
        snap_path = Path(argv_list[-1])
        snap_path.write_text(json.dumps({"before_endpoints": ["ep-before-0"]}), encoding="utf-8")
        # Simulate another concurrent lab writing a freshly acquired endpoint to global_leases.db
        # AFTER this probe started and BEFORE host-side reconciliation runs!
        gdb.insert_lease(
            LeaseRecord(
                lease_id="lease-other-lab-fresh",
                lab_id="other-lab",
                idempotency_key="other-lab:colab:A100:fresh",
                backend="colab",
                gpu_shape="A100",
                state=LeaseState.ACTIVE,
                worker_ref="weave-other-fresh",
                metadata={"endpoint": "ep-fresh-other-lab"},
            )
        )
        raise ConnectorError("Colab CLI timed out after 300s")

    monkeypatch.setattr(conn_batch, "_run_cli", _batch_timeout_cli)
    try:
        with pytest.raises(CapacityUnavailableError):
            mgr_batch.acquire_warm_worker(
                "colab",
                ResourceSpec(backend="colab"),
                gpu_pool=["A100"],
                acquire_timeout_s=0.0,
                wait_poll_schedule_s=(0.01,),
            )
        assert len(reconcile_keep_seen) == 1
        assert "ep-before-0" in reconcile_keep_seen[0]
        assert "ep-fresh-other-lab" in reconcile_keep_seen[0]
    finally:
        mgr_batch.release_lab_leases()
        gdb.close()


# ---------------------------------------------------------------------------
# H15: Persisted work_dir/session_name, SshConnector env, allow_db_only, cross-restart reuse
# ---------------------------------------------------------------------------


def test_h15_persisted_handle_fields_ssh_env_allow_db_only_and_cross_restart_reuse(
    sandbox_tmp_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """H15: Persist work_dir/session_name, load WEAVE_SSH_HOST, guard allow_db_only, rehydrate."""
    # 1. SshConnector() auto-loads SshTarget.from_env() when WEAVE_SSH_HOST is set.
    monkeypatch.delenv("WEAVE_SSH_HOST", raising=False)
    assert SshConnector().target is None
    monkeypatch.setenv("WEAVE_SSH_HOST", "gpu-box.internal")
    monkeypatch.setenv("WEAVE_SSH_USER", "researcher")
    monkeypatch.setenv("WEAVE_SSH_PORT", "2222")
    ssh_auto = SshConnector()
    assert ssh_auto.target is not None
    assert ssh_auto.target.host == "gpu-box.internal"
    assert ssh_auto.target.user == "researcher"
    assert ssh_auto.target.port == 2222

    # 2. allow_db_only=False refuses TERMINATED transition when connector is missing.
    gdb = GlobalLeaseDB(sandbox_tmp_dir / "h15.db")
    try:
        gdb.insert_lease(
            LeaseRecord(
                lease_id="lease-orphan-missing-conn",
                lab_id="lab-h15",
                idempotency_key="lab-h15:custom:gpu:1",
                backend="custom_missing",
                state=LeaseState.ACTIVE,
                worker_ref="custom:1",
                metadata={"work_dir": "/custom/work", "session_name": "sess-1"},
            )
        )
        mgr_empty = LeaseManager(
            gdb,
            "lab-h15",
            {},
            max_budget=10.0,
            reserve_budget=0.0,
            auto_start_reaper=False,
        )
        assert mgr_empty.terminate_lease("lease-orphan-missing-conn") is False
        still_live = gdb.get_lease("lease-orphan-missing-conn")
        assert still_live is not None and still_live.state == LeaseState.ACTIVE

        # Explicit allow_db_only=True allows DB-only settlement.
        assert (
            mgr_empty.terminate_lease("lease-orphan-missing-conn", allow_db_only=True)
            is True
        )
        done_rec = gdb.get_lease("lease-orphan-missing-conn")
        assert done_rec is not None and done_rec.state == LeaseState.TERMINATED

        # 3. Cross-restart SSH reuse: work_dir persisted, rehydrated on heartbeat, stage_in works!
        remote_root = sandbox_tmp_dir / "ssh_restart_remote"
        remote_root.mkdir()
        target = SshTarget(
            host="example.test",
            remote_root=str(remote_root),
            staging_root=sandbox_tmp_dir / "ssh_stage",
        )

        def _make_ssh_conn() -> SshConnector:
            c = SshConnector(target)

            def _local_proc(
                argv: Sequence[str],
                *,
                stdin_bytes: bytes | None = None,
                allow_during_stop: bool = False,
                timeout_s: float | None = None,
            ) -> tuple[int, str, str]:
                argv_list = list(argv)
                if Path(argv_list[0]).name == "ssh":
                    if "-O" in argv_list:
                        return 0, "", ""
                    proc = subprocess.run(
                        [sys.executable, "-"],
                        input=stdin_bytes,
                        capture_output=True,
                        check=False,
                    )
                    return (
                        proc.returncode,
                        proc.stdout.decode("utf-8", errors="replace"),
                        proc.stderr.decode("utf-8", errors="replace"),
                    )
                e_idx = argv_list.index("-e")
                local_argv = argv_list[:e_idx] + argv_list[e_idx + 2 :]
                src_p = local_argv[-2].split(":", 1)[-1]
                dst_p = local_argv[-1].split(":", 1)[-1]
                Path(dst_p).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src_p, dst_p)
                return 0, "", ""

            monkeypatch.setattr(c, "_run_process", _local_proc)
            return c

        ssh1 = _make_ssh_conn()
        mgr1 = LeaseManager(
            gdb,
            "lab-h15-ssh",
            {"ssh": ssh1},
            max_budget=50.0,
            reserve_budget=0.0,
            auto_start_reaper=False,
        )
        h1 = mgr1.acquire_warm_worker("ssh", ResourceSpec(backend="ssh"))
        persisted = gdb.get_lease(h1.lease_id)
        assert persisted is not None
        assert persisted.metadata.get("work_dir") == h1.work_dir

        # Simulate daemon restart: brand-new SshConnector + LeaseManager reading same GlobalLeaseDB.
        ssh2 = _make_ssh_conn()
        mgr2 = LeaseManager(
            gdb,
            "lab-h15-ssh",
            {"ssh": ssh2},
            max_budget=50.0,
            reserve_budget=0.0,
            auto_start_reaper=False,
        )
        reused_ssh = mgr2.acquire_warm_worker("ssh", ResourceSpec(backend="ssh"))
        assert reused_ssh.lease_id == h1.lease_id
        assert reused_ssh.work_dir == h1.work_dir
        assert h1.lease_id in ssh2._leases

        # stage_in on rehydrated handle MUST NOT crash with Unknown SSH lease!
        f_in = sandbox_tmp_dir / "payload.txt"
        f_in.write_text("hello-rehydrated\n", encoding="utf-8")
        st_m = ssh2.stage_in(reused_ssh, f_in, posixpath.join(reused_ssh.work_dir, "payload.txt"))
        assert Path(st_m.remote_path).read_text(encoding="utf-8") == "hello-rehydrated\n"

        # If remote work_dir vanished before restart, heartbeat returns alive=False -> new lease.
        shutil.rmtree(reused_ssh.work_dir)
        ssh3 = _make_ssh_conn()
        mgr3 = LeaseManager(
            gdb,
            "lab-h15-ssh",
            {"ssh": ssh3},
            max_budget=50.0,
            reserve_budget=0.0,
            auto_start_reaper=False,
        )
        fresh_ssh = mgr3.acquire_warm_worker("ssh", ResourceSpec(backend="ssh"))
        assert fresh_ssh.lease_id != h1.lease_id
        mgr3.release_lab_leases()

        # 4. Cross-restart Colab reuse rehydrates _session_active so start_keepalive stays alive!
        c1 = ColabConnector(ColabConfig(colab_cmd="colab", keepalive_interval_s=0.0))
        monkeypatch.setattr(
            c1,
            "_run_cli",
            lambda argv, **_kw: (
                (0, "Current balance: 100.00 compute units\nUsage rate: 0.00/hr\n", "")
                if "usage" in argv
                else (0, "ok\n", "")
            ),
        )
        mgr_c1 = LeaseManager(
            gdb,
            "lab-h15-colab",
            {"colab": c1},
            max_budget=50.0,
            reserve_budget=5.0,
            auto_start_reaper=False,
        )
        hc1 = mgr_c1.acquire_warm_worker("colab", ResourceSpec(backend="colab", gpu="T4"))
        rec_c1 = gdb.get_lease(hc1.lease_id)
        assert rec_c1 is not None
        assert rec_c1.metadata.get("work_dir") == "/content/weave"
        assert rec_c1.metadata.get("session_name") == hc1.metadata["session_name"]

        c2 = ColabConnector(ColabConfig(colab_cmd="colab", keepalive_interval_s=0.05))
        keepalive_seen = threading.Event()

        def _c2_cli(
            argv: Sequence[str],
            *,
            allow_during_stop: bool = False,
            timeout_s: float | None = None,
        ) -> tuple[int, str, str]:
            if "status" in argv:
                return 0, "active\n", ""
            if "exec" in argv:
                keepalive_seen.set()
                return 0, 'WEAVE_JSON:{"keepalive": true}\n', ""
            return 0, "ok\n", ""

        monkeypatch.setattr(c2, "_run_cli", _c2_cli)
        mgr_c2 = LeaseManager(
            gdb,
            "lab-h15-colab",
            {"colab": c2},
            max_budget=50.0,
            reserve_budget=5.0,
            auto_start_reaper=False,
        )
        reused_c = mgr_c2.acquire_warm_worker("colab", ResourceSpec(backend="colab", gpu="T4"))
        assert reused_c.lease_id == hc1.lease_id
        assert reused_c.lease_id in c2._session_active
        assert reused_c.lease_id in c2._leases
        c2._session_last_exec_mono[c2._session_active[reused_c.lease_id]] = 0.0
        c2.start_keepalive(reused_c, interval_s=0.03)
        assert keepalive_seen.wait(timeout=3.0)
        c2.stop_keepalive(reused_c.lease_id)
        mgr_c2.release_lab_leases()
    finally:
        gdb.close()


# ---------------------------------------------------------------------------
# H16: Soft 1h reservation vs hard cap, carve_idle_branch_budget survival, atomic reuse expansion
# ---------------------------------------------------------------------------


def test_h16_soft_reservation_carve_survival_and_atomic_reuse_expansion(
    sandbox_tmp_dir: Path,
) -> None:
    """H16: 1h chunk doesn't kill warm VM; carving preserves warm VM; reuse expands cap."""
    gdb = GlobalLeaseDB(sandbox_tmp_dir / "h16.db")
    conn = _StubConnector(burn_rate=2.0, available_budget=200.0)
    mgr = LeaseManager(
        gdb,
        "lab-h16",
        {"colab": conn},
        max_budget=50.0,
        reserve_budget=5.0,
        idle_reap_s=900,
        hard_ttl_s=43200,
        max_concurrent_leases=4,
        auto_start_reaper=False,
    )
    try:
        # 1. Single-branch warm lease with max_lease_budget=None gets 1h initial reservation (2.0),
        #    survives 2+ hours with abundant lab max_budget=50.0, and rolls chunk forward!
        h_single = mgr.acquire_warm_worker("colab", ResourceSpec(backend="colab", gpu="L4"))
        rec_s = gdb.get_lease(h_single.lease_id)
        assert rec_s is not None
        assert rec_s.max_budget == pytest.approx(2.0)
        assert rec_s.metadata.get("soft_budget_reservation") is True

        t_2h = datetime.now(UTC) + timedelta(hours=2)
        mgr.touch_activity(h_single.lease_id, at=t_2h - timedelta(seconds=30))
        assert mgr.reap_idle_workers(now=t_2h) == []
        rec_rolled = gdb.get_lease(h_single.lease_id)
        assert rec_rolled is not None and rec_rolled.state == LeaseState.ACTIVE
        assert rec_rolled.max_budget > 4.0

        # If lab max_budget IS actually exhausted, soft-reserved lease IS reaped cleanly.
        mgr.set_max_budget(3.5)
        reaped_over = mgr.reap_idle_workers(now=t_2h)
        assert reaped_over == [h_single.lease_id]
        rec_dead = gdb.get_lease(h_single.lease_id)
        assert rec_dead is not None and rec_dead.state == LeaseState.TERMINATED
        assert rec_dead.metadata.get("reaped_reason") == "lease_budget_exceeded"

        # 2. carve_idle_branch_budget frees eval headroom WITHOUT reap_idle_workers killing it!
        mgr.set_max_budget(50.0)
        h_b1 = mgr.acquire_warm_worker(
            "colab",
            ResourceSpec(backend="colab", gpu="L4"),
            max_lease_budget=6.0,
            branch_id="b1",
        )
        mgr.begin_job(h_b1.lease_id, "job-1")
        mgr.end_job(h_b1.lease_id, "job-1", estimated_cost=1.0)
        freed = mgr.carve_idle_branch_budget("b1", needed_budget=5.0, backend="colab")
        assert freed == pytest.approx(5.0, abs=0.05)
        carved_rec = gdb.get_lease(h_b1.lease_id)
        assert carved_rec is not None
        assert carved_rec.max_budget == pytest.approx(1.0, abs=0.05)
        assert carved_rec.metadata.get("budget_carved_while_idle") is True

        # 60s later (settled > carved max_budget=1.0, but < idle_reap_s=900 and < pre_carve=6.0):
        # reap_idle_workers MUST NOT destroy the carved warm worker!
        assert mgr.reap_idle_workers(now=datetime.now(UTC) + timedelta(seconds=60)) == []
        still_warm = gdb.get_lease(h_b1.lease_id)
        assert still_warm is not None and still_warm.state == LeaseState.IDLE

        # 3. Reusing the carved warm worker with larger max_lease_budget atomically EXPANDS cap!
        reused_b1 = mgr.acquire_warm_worker(
            "colab",
            ResourceSpec(backend="colab", gpu="L4"),
            max_lease_budget=8.0,
            branch_id="b1",
        )
        assert reused_b1.lease_id == h_b1.lease_id
        expanded = gdb.get_lease(h_b1.lease_id)
        assert expanded is not None
        assert expanded.max_budget >= 8.5  # settled (~1.0) + 8.0 = ~9.0
        assert not expanded.metadata.get("budget_carved_while_idle")

        # Expansion is strictly capped by remaining lab headroom!
        # Committed so far: h_single (~4.0) + h_b1 (~9.0) = ~13.0; set lab cap to 20.0.
        mgr.set_max_budget(20.0)
        h_b2 = mgr.acquire_warm_worker(
            "colab",
            ResourceSpec(backend="colab", gpu="T4"),
            max_lease_budget=2.0,
            branch_id="b2",
        )
        mgr.end_job(h_b2.lease_id, "none")
        # Request 50.0 for b2 -> capped strictly within remaining lab headroom (20.0)!
        reused_b2 = mgr.acquire_warm_worker(
            "colab",
            ResourceSpec(backend="colab", gpu="T4"),
            max_lease_budget=50.0,
            branch_id="b2",
        )
        assert reused_b2.lease_id == h_b2.lease_id
        b2_rec = gdb.get_lease(h_b2.lease_id)
        assert b2_rec is not None
        assert b2_rec.max_budget > 5.0
        assert gdb.cross_lab_committed_budget(lab_id="lab-h16") <= 20.0 + 1e-6
    finally:
        mgr.release_lab_leases()
        gdb.close()


# ---------------------------------------------------------------------------
# H17: Colab watchdog concurrent tracking, external live_rate detection, 0.0 max_ccu
# ---------------------------------------------------------------------------


def test_h17_colab_watchdog_concurrent_sum_external_rate_and_zero_max_ccu(
    sandbox_tmp_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """H17: Mark all leases concurrent, detect external rate natively, sum live burn, keep 0.0."""
    # 1. Preserve max_ccu = 0.0 in from_policy() and update_budget_ceiling(0.0).
    pol_zero = CampaignPolicy(lab_id="lab-zero", max_compute_budget=0.0, reserve_budget=0.0)
    conn_z = ColabConnector.from_policy(pol_zero)
    assert conn_z.config.max_ccu == 0.0
    assert conn_z.config.auto_watchdog is True

    conn_z.update_budget_ceiling(10.0)
    assert conn_z.config.max_ccu == pytest.approx(10.0)
    conn_z.update_budget_ceiling(0.0)
    assert conn_z.config.max_ccu == 0.0

    # watchdog_tick trips immediately when max_ccu == 0.0!
    h_z = WorkerHandle(
        lease_id="lease-z",
        backend="colab",
        worker_ref="weave-z",
        gpu_shape="T4",
        burn_rate_per_hr=1.13,
        metadata={"initial_balance_cu": 100.0},
    )
    monkeypatch.setattr(
        conn_z,
        "_probe_budget_single",
        lambda _h: {"balance_cu": 100.0, "rate_cu_hr": 1.13, "live_rate_cu_hr": 1.13},
    )
    monkeypatch.setattr(conn_z, "terminate", lambda _h: None)
    assert conn_z.watchdog_tick(h_z) is True
    assert conn_z.budget_tripped_reason is not None
    assert "max_ccu 0.00" in conn_z.budget_tripped_reason

    # 2. Provisioning Lease 2 marks BOTH Lease 1 and Lease 2 concurrent & sums ALL live leases!
    conn = ColabConnector(
        ColabConfig(
            colab_cmd="colab",
            max_ccu=5.0,
            reserve_ccu=10.0,
            keepalive_interval_s=0.0,
        )
    )
    monkeypatch.setattr(
        conn,
        "_run_cli",
        lambda argv, **_kw: (
            (0, "Current balance: 100.00 compute units\nUsage rate: 0.00/hr\n", "")
            if "usage" in argv
            else (0, "ok\n", "")
        ),
    )
    h1 = conn.provision(ResourceSpec(backend="colab", gpu="A100"), lease_id="lease-c1")
    assert h1.lease_id not in conn._lease_saw_concurrent
    h2 = conn.provision(ResourceSpec(backend="colab", gpu="A100"), lease_id="lease-c2")
    assert h1.lease_id in conn._lease_saw_concurrent
    assert h2.lease_id in conn._lease_saw_concurrent

    # Each A100 ran 35 minutes (~3.12 CCU each -> 6.24 CCU combined > max_ccu=5.0,
    # even though each single lease alone is 3.12 < 5.0!).
    conn._lease_started_mono[h1.lease_id] = time.monotonic() - 2100.0
    conn._lease_started_mono[h2.lease_id] = time.monotonic() - 2100.0
    monkeypatch.setattr(
        conn,
        "_probe_budget_single",
        lambda _h: {"balance_cu": 93.0, "rate_cu_hr": 10.7, "live_rate_cu_hr": 10.7},
    )
    terminated_ids: list[str] = []
    monkeypatch.setattr(conn, "terminate", lambda h: terminated_ids.append(h.lease_id))
    assert conn.watchdog_tick(h1) is True
    assert terminated_ids == [h1.lease_id]
    assert conn.budget_tripped_reason is not None and "max_ccu" in conn.budget_tripped_reason

    # 3. Single local lease detects EXTERNAL concurrency natively via live_rate > burn_rate * 1.1!
    conn_ext = ColabConnector(
        ColabConfig(
            colab_cmd="colab",
            max_ccu=5.0,
            reserve_ccu=10.0,
            keepalive_interval_s=0.0,
        )
    )
    h_ext = WorkerHandle(
        lease_id="lease-ext",
        backend="colab",
        worker_ref="weave-ext",
        gpu_shape="L4",
        burn_rate_per_hr=1.62,
        metadata={"initial_balance_cu": 100.0, "hard_ttl_s": 43200},
    )
    conn_ext._leases[h_ext.lease_id] = h_ext
    conn_ext._lease_started_mono[h_ext.lease_id] = time.monotonic() - 60.0  # ~0.027 CCU
    # Balance dropped 20 CCU due to an external H100 (live_rate=19.67 > 1.62*1.1=1.782)!
    monkeypatch.setattr(
        conn_ext,
        "_probe_budget_single",
        lambda _h: {"balance_cu": 80.0, "rate_cu_hr": 19.67, "live_rate_cu_hr": 19.67},
    )
    assert conn_ext.watchdog_tick(h_ext) is False
    assert h_ext.lease_id in conn_ext._lease_saw_concurrent


# ---------------------------------------------------------------------------
# M9: reap_idle_workers re-verifies fresh predicate & coordinates with prov_lock
# ---------------------------------------------------------------------------


def test_m9_reap_idle_workers_rechecks_predicate_and_coordinates_with_prov_lock(
    sandbox_tmp_dir: Path,
) -> None:
    """M9: Concurrent reuse or touch_activity aborts stale idle reap cleanly."""
    gdb = GlobalLeaseDB(sandbox_tmp_dir / "m9.db")
    conn = _StubConnector(burn_rate=1.0, available_budget=200.0)
    mgr = LeaseManager(
        gdb,
        "lab-m9",
        {"colab": conn},
        max_budget=50.0,
        reserve_budget=5.0,
        idle_reap_s=60,
        auto_start_reaper=False,
    )
    try:
        h = mgr.acquire_warm_worker("colab", ResourceSpec(backend="colab", gpu="T4"))
        old_act = datetime.now(UTC) - timedelta(seconds=120)
        mgr.end_job(h.lease_id, "j1")
        gdb.touch_activity(h.lease_id, at=old_act)

        # Hold prov_lock to simulate `_try_reuse_existing_warm_worker` in progress,
        # start reap_idle_workers in a background thread, then refresh activity & transition ACTIVE
        # before releasing prov_lock -> reap MUST re-verify fresh DB record and NOT kill the lease!
        prov_lock = mgr._provision_lock_for("colab", None)
        prov_lock.acquire()
        reap_results: list[list[str]] = []

        def _run_reap() -> None:
            reap_results.append(mgr.reap_idle_workers())

        reap_thread = threading.Thread(target=_run_reap)
        reap_thread.start()
        time.sleep(0.1)  # Let reap_idle_workers read stale IDLE row and block on prov_lock.

        # Reuse refreshes last_activity_at to now and moves to ACTIVE while holding prov_lock!
        gdb.transition_lease(h.lease_id, LeaseState.ACTIVE, last_activity_at=datetime.now(UTC))
        prov_lock.release()
        reap_thread.join(timeout=5.0)

        assert reap_results == [[]]
        assert conn.terminated == []
        fresh = gdb.get_lease(h.lease_id)
        assert fresh is not None and fresh.state == LeaseState.ACTIVE
    finally:
        mgr.release_lab_leases()
        gdb.close()


# ---------------------------------------------------------------------------
# M10: Batch provision post-acquire error still terminates actively billing VM
# ---------------------------------------------------------------------------


def test_m10_batch_provision_post_acquire_error_terminates_billing_vm(
    sandbox_tmp_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """M10: Error in post-provision ACTIVE transition / callback terminates the acquired VM."""
    gdb = GlobalLeaseDB(sandbox_tmp_dir / "m10.db")

    class _BatchStub(_StubConnector):
        def can_batch_pool_probe(self) -> bool:
            return True

        def provision_pool_round(
            self,
            target_gpus: Sequence[str | None],
            *,
            lease_id: str,
            hard_ttl_s: int = 43200,
            idle_reap_s: int = 900,
            max_burn_rate_per_hr: float | None = None,
            reserve_budget: float | None = None,
            protected_endpoints: Sequence[str] | None = None,
        ) -> WorkerHandle | None:
            return self.provision(
                ResourceSpec(backend="colab", gpu=target_gpus[0]),
                lease_id=lease_id,
                hard_ttl_s=hard_ttl_s,
                idle_reap_s=idle_reap_s,
            )

    conn = _BatchStub(endpoint="ep-billing-vm")
    mgr = LeaseManager(
        gdb,
        "lab-m10",
        {"colab": conn},
        max_budget=50.0,
        reserve_budget=5.0,
        auto_start_reaper=False,
    )
    orig_transition = gdb.transition_lease

    def _boom_on_active(
        lease_id: str,
        new_state: LeaseState,
        *args: Any,
        **kwargs: Any,
    ) -> LeaseRecord:
        if new_state == LeaseState.ACTIVE:
            raise RuntimeError("simulated DB failure after VM acquired")
        return orig_transition(lease_id, new_state, *args, **kwargs)

    monkeypatch.setattr(gdb, "transition_lease", _boom_on_active)
    try:
        with pytest.raises(RuntimeError, match="simulated DB failure"):
            mgr.acquire_warm_worker(
                "colab",
                ResourceSpec(backend="colab"),
                gpu_pool=["T4"],
                wait_poll_schedule_s=(0.01,),
            )
        assert len(conn.terminated) == 1
        assert conn.terminated[0].metadata.get("endpoint") == "ep-billing-vm"
        leases = gdb.list_leases(lab_id="lab-m10")
        assert len(leases) == 1 and leases[0].state == LeaseState.FAILED
    finally:
        gdb.close()


# ---------------------------------------------------------------------------
# M11: Consistent _is_preemption_detail across all 7 Colab upload/download/submit paths
# ---------------------------------------------------------------------------


def test_m11_consistent_preemption_detection_across_all_colab_paths(
    sandbox_tmp_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """M11: Transient 503/429 with '404' -> ConnectorError; real 404 -> WorkerPreemptedError."""
    conn = ColabConnector(
        ColabConfig(
            colab_cmd="colab",
            staging_root=sandbox_tmp_dir / "stage",
            keepalive_interval_s=0.0,
        )
    )
    handle = WorkerHandle(
        lease_id="lease-m11",
        backend="colab",
        worker_ref="weave-m11",
        work_dir="/content/weave",
    )
    conn._session_active[handle.lease_id] = "weave-m11"
    conn._lease_sessions[handle.lease_id] = "weave-m11"
    conn._leases[handle.lease_id] = handle

    transient_503_with_404 = "HTTP 503 Service Unavailable (upstream request_id=40410)"
    real_404_preempt = "HTTP 404 Not Found: session weave-m11 does not exist"

    small_file = sandbox_tmp_dir / "small.txt"
    small_file.write_text("abc", encoding="utf-8")

    # 1. _upload_files_serial & 2. _download_files_serial
    monkeypatch.setattr(conn, "_run_cli", lambda _a, **_kw: (1, "", transient_503_with_404))
    with pytest.raises(ConnectorError) as exc_up_t:
        conn._upload_files_serial("weave-m11", [(small_file, "/content/a.bin")])
    assert not isinstance(exc_up_t.value, WorkerPreemptedError)
    with pytest.raises(ConnectorError) as exc_dl_t:
        conn._download_files_serial("weave-m11", [("/content/a.bin", sandbox_tmp_dir / "a.bin")])
    assert not isinstance(exc_dl_t.value, WorkerPreemptedError)

    monkeypatch.setattr(conn, "_run_cli", lambda _a, **_kw: (1, "", real_404_preempt))
    with pytest.raises(WorkerPreemptedError):
        conn._upload_files_serial("weave-m11", [(small_file, "/content/a.bin")])
    with pytest.raises(WorkerPreemptedError):
        conn._download_files_serial("weave-m11", [("/content/a.bin", sandbox_tmp_dir / "a.bin")])

    # 3. _transfer_files_batch
    sif_file = sandbox_tmp_dir / "batch_m11.sif"
    sif_file.write_bytes(b"#!/usr/bin/env run-singularity\nSIF_MAGIC\x00" + b"\x00" * 64)
    conn_b = ColabConnector(
        ColabConfig(sif_path=sif_file, staging_root=sandbox_tmp_dir / "stage_b")
    )
    monkeypatch.setattr(conn_b, "_run_cli", lambda _a, **_kw: (1, "", transient_503_with_404))
    with pytest.raises(ConnectorError) as exc_bt:
        conn_b._transfer_files_batch(
            "upload",
            "weave-m11",
            [(str(small_file), "/content/1"), (str(small_file), "/content/2")],
            staging_dir=sandbox_tmp_dir,
            fallback_fn=lambda: None,
        )
    assert not isinstance(exc_bt.value, WorkerPreemptedError)
    monkeypatch.setattr(conn_b, "_run_cli", lambda _a, **_kw: (1, "", real_404_preempt))
    with pytest.raises(WorkerPreemptedError):
        conn_b._transfer_files_batch(
            "upload",
            "weave-m11",
            [(str(small_file), "/content/1"), (str(small_file), "/content/2")],
            staging_dir=sandbox_tmp_dir,
            fallback_fn=lambda: None,
        )

    # 4. stage_in direct single-file upload
    monkeypatch.setattr(conn, "_exec_marked_json", lambda *_a, **_kw: {"ok": True})
    monkeypatch.setattr(conn, "_run_cli", lambda _a, **_kw: (1, "", real_404_preempt))
    with pytest.raises(WorkerPreemptedError):
        conn.stage_in(handle, small_file, "/content/weave/small.txt")
    monkeypatch.setattr(conn, "_run_cli", lambda _a, **_kw: (1, "", transient_503_with_404))
    with pytest.raises(ConnectorError) as exc_s_up:
        conn.stage_in(handle, small_file, "/content/weave/small.txt")
    assert not isinstance(exc_s_up.value, WorkerPreemptedError)

    # 5. submit
    monkeypatch.setattr(
        conn,
        "_run_colab_exec_script",
        lambda *_a, **_kw: (1, "", "HTTP 429 Too Many Requests id=404"),
    )

    def _raise_429(*_a: Any, **_kw: Any) -> dict[str, Any]:
        raise ConnectorError("HTTP 429")

    monkeypatch.setattr(conn, "_exec_marked_json", _raise_429)
    with pytest.raises(ConnectorError) as exc_sub_t:
        conn.submit(handle, JobSpec(job_id="j-m11-t", cmd=["echo", "hi"]))
    assert not isinstance(exc_sub_t.value, WorkerPreemptedError)

    monkeypatch.setattr(
        conn, "_run_colab_exec_script", lambda *_a, **_kw: (1, "", real_404_preempt)
    )
    with pytest.raises(WorkerPreemptedError):
        conn.submit(handle, JobSpec(job_id="j-m11-p", cmd=["echo", "hi"]))

    # 6. _stage_out_impl direct single-file download
    monkeypatch.setattr(
        conn,
        "_exec_marked_json",
        lambda *_a, **_kw: {"mode": "direct_file", "sha256": "0" * 64},
    )
    monkeypatch.setattr(conn, "_run_cli", lambda _a, **_kw: (1, "", real_404_preempt))
    with pytest.raises(WorkerPreemptedError):
        conn.stage_out(handle, "/content/weave/out.bin", sandbox_tmp_dir / "out.bin")
    monkeypatch.setattr(conn, "_run_cli", lambda _a, **_kw: (1, "", transient_503_with_404))
    with pytest.raises(ConnectorError) as exc_so_f:
        conn.stage_out(handle, "/content/weave/out.bin", sandbox_tmp_dir / "out.bin")
    assert not isinstance(exc_so_f.value, WorkerPreemptedError)

    # 7. _stage_out_impl manifest download
    monkeypatch.setattr(
        conn,
        "_exec_marked_json",
        lambda *_a, **_kw: {"mode": "chunked"},
    )
    monkeypatch.setattr(conn, "_run_cli", lambda _a, **_kw: (1, "", real_404_preempt))
    with pytest.raises(WorkerPreemptedError):
        conn.stage_out(handle, "/content/weave/out_dir", sandbox_tmp_dir / "out_dir")
    monkeypatch.setattr(conn, "_run_cli", lambda _a, **_kw: (1, "", transient_503_with_404))
    with pytest.raises(ConnectorError) as exc_so_m:
        conn.stage_out(handle, "/content/weave/out_dir", sandbox_tmp_dir / "out_dir")
    assert not isinstance(exc_so_m.value, WorkerPreemptedError)


# ---------------------------------------------------------------------------
# M12: _BUDGET_FAIL_FAST_PATTERNS avoids false positives on bare "reserve"
# ---------------------------------------------------------------------------


def test_m12_budget_fail_fast_patterns_do_not_abort_on_transient_reserved_errors() -> None:
    """M12: Transient cloud errors mentioning 'reserved'/'reservation' keep polling."""
    for transient_msg in (
        "Reserved instance pool temporarily unavailable, try again",
        "GPU reservation timed out waiting for allocation",
        "Capacity reserve pool busy (HTTP 503)",
    ):
        exc = CapacityUnavailableError(transient_msg)
        assert is_fail_fast_connector_error(exc) is False
        assert is_transient_capacity_error(exc) is True

    for budget_msg in (
        "reserve_budget floor reached",
        "Account dropped to reserve_ccu limit",
        "Colab CCU balance 18.00 <= reserve 20.00",
        "Compute balance below reserve threshold",
        "Budget exhausted for lab",
    ):
        exc = CapacityUnavailableError(budget_msg)
        assert is_fail_fast_connector_error(exc) is True
        assert is_transient_capacity_error(exc) is False


# ---------------------------------------------------------------------------
# M13: Custom connector docs_path & gpu_catalog validation hardening
# ---------------------------------------------------------------------------


def test_m13_custom_connector_docs_path_and_gpu_catalog_hardening(
    sandbox_tmp_dir: Path,
) -> None:
    """M13: docs_path handles symlinked venv prefixes & '..'; gpu_catalog rejects bad entries."""
    # 1. docs_path through a symlinked venv ancestor AND `..` segment succeeds!
    real_env = sandbox_tmp_dir / "real_env"
    pkg_dir = real_env / "site-packages" / "my_pkg"
    docs_dir = real_env / "site-packages" / "docs"
    pkg_dir.mkdir(parents=True)
    docs_dir.mkdir(parents=True)
    doc_file = docs_dir / "guide.md"
    doc_file.write_text("# Plugin Guide\n", encoding="utf-8")

    sym_env = sandbox_tmp_dir / "venv_link"
    sym_env.symlink_to(real_env)

    class _DocsConn:
        name = "plugin"

        def __init__(self, p: Path) -> None:
            self.docs_path = p

    # File via symlinked ancestor + `..`
    via_venv_file = sym_env / "site-packages" / "my_pkg" / ".." / "docs" / "guide.md"
    assert resolve_connector_docs_path(_DocsConn(via_venv_file)) == doc_file.resolve()

    # Dir via symlinked ancestor + `..`
    via_venv_dir = sym_env / "site-packages" / "my_pkg" / ".." / "docs"
    assert resolve_connector_docs_path(_DocsConn(via_venv_dir)) == docs_dir.resolve()

    # Symlinked leaf file or dir is still rejected!
    sym_leaf = docs_dir / "evil_leaf.md"
    sym_leaf.symlink_to(doc_file)
    with pytest.raises(SymlinkViolationError):
        resolve_connector_docs_path(_DocsConn(sym_leaf))
    # Symlinked child inside docs_dir is also rejected!
    with pytest.raises(SymlinkViolationError):
        resolve_connector_docs_path(_DocsConn(via_venv_dir))
    sym_leaf.unlink()

    sym_dir = sandbox_tmp_dir / "sym_docs_dir"
    sym_dir.symlink_to(docs_dir)
    with pytest.raises(SymlinkViolationError):
        resolve_connector_docs_path(_DocsConn(sym_dir))

    # 2. gpu_catalog rejects empty keys, bool/negative/non-finite numbers, and alias mismatches!
    class _CatConn:
        name = "plugin"

        def __init__(self, cat: dict[Any, Any]) -> None:
            self.gpu_catalog = cat

    bad_catalogs: list[dict[Any, Any]] = [
        {"": GpuSkuInfo(shape="X", vram_gb=16.0, default_burn_rate_per_hr=1.0, high_burn=False)},
        {"   ": GpuSkuInfo(shape="X", vram_gb=16.0, default_burn_rate_per_hr=1.0, high_burn=False)},
        {
            "A100": GpuSkuInfo(
                shape="H100", vram_gb=80.0, default_burn_rate_per_hr=5.0, high_burn=True
            )
        },
        {
            "X1": GpuSkuInfo(
                shape="X1", vram_gb=float("nan"), default_burn_rate_per_hr=1.0, high_burn=False
            )
        },
        {
            "X2": GpuSkuInfo(
                shape="X2", vram_gb=16.0, default_burn_rate_per_hr=float("nan"), high_burn=False
            )
        },
        {
            "X3": GpuSkuInfo(
                shape="X3", vram_gb=16.0, default_burn_rate_per_hr=float("inf"), high_burn=False
            )
        },
        {
            "X4": GpuSkuInfo(
                shape="X4", vram_gb=-1.0, default_burn_rate_per_hr=1.0, high_burn=False
            )
        },
        {
            "X5": GpuSkuInfo(
                shape="X5", vram_gb=16.0, default_burn_rate_per_hr=-0.5, high_burn=False
            )
        },
        {
            "X6": GpuSkuInfo(
                shape="X6", vram_gb=True, default_burn_rate_per_hr=1.0, high_burn=False  # type: ignore[arg-type]
            )
        },
        {
            "X7": GpuSkuInfo(
                shape="X7", vram_gb=16.0, default_burn_rate_per_hr=False, high_burn=False  # type: ignore[arg-type]
            )
        },
        {
            "a100": GpuSkuInfo(
                shape="a100", vram_gb=40.0, default_burn_rate_per_hr=5.0, high_burn=True
            ),
            "A100": GpuSkuInfo(
                shape="A100", vram_gb=80.0, default_burn_rate_per_hr=7.0, high_burn=True
            ),
        },
    ]
    for bad in bad_catalogs:
        with pytest.raises(ValueError):
            resolve_connector_gpu_catalog(_CatConn(bad))


# ---------------------------------------------------------------------------
# M14 & L15: Agent-facing connector docs & connector source hygiene
# ---------------------------------------------------------------------------


def test_m14_and_l15_connector_docs_alignment_and_hygiene() -> None:
    """M14/L15: Docs reflect caller-driven PREEMPTED resume and accurate CLI flags."""
    docs_root = Path(colab_mod.__file__).resolve().parent / "docs"
    readme = (docs_root / "README.md").read_text(encoding="utf-8")
    colab_doc = (docs_root / "colab.md").read_text(encoding="utf-8")
    ssh_doc = (docs_root / "ssh.md").read_text(encoding="utf-8")

    assert "WEAVE_RESUME_DIR" not in readme
    assert "WEAVE_RESUME_DIR" not in colab_doc
    assert "PREEMPTED" in readme and "PREEMPTED" in colab_doc
    assert "Global `colab` flags (`--auth`, `--config`)" in colab_doc
    assert "--append-verify" not in ssh_doc
    assert "rsync -az -s --partial" in ssh_doc

    connectors_dir = Path(colab_mod.__file__).resolve().parent
    for py_file in connectors_dir.glob("*.py"):
        text = py_file.read_text(encoding="utf-8")
        assert "/home/" not in text, py_file
        assert "/Users/" not in text, py_file
