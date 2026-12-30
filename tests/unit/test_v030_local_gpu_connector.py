"""Comprehensive unit tests for v0.3.0 native `LocalMultiGpuConnector` (`local_gpu`)."""

from __future__ import annotations

import json
import os
import signal
import stat
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pytest

from weave.connectors.base import (
    CapacityUnavailableError,
    ComputeConnector,
    ConnectorCancelledError,
    InvalidSkuError,
    JobSpec,
    JobState,
    _signal_proc_group,
    is_fail_fast_connector_error,
    is_transient_capacity_error,
    resolve_connector_docs_path,
    resolve_connector_gpu_catalog,
)
from weave.connectors.local_gpu import (
    WEAVE_LOCAL_GPU_STATE_ROOT_ENV,
    WEAVE_LOCAL_GPUS_ENV,
    GpuDeviceInfo,
    LocalMultiGpuConnector,
    discover_local_gpus,
    normalize_nvidia_gpu_name,
    parse_gpu_request,
    parse_local_gpus_env,
)
from weave.paths import PathContainmentError, SymlinkViolationError
from weave.sandbox import BwrapSandbox, SandboxMountError, SandboxResult, SandboxSpec
from weave.types import CampaignPolicy, ResourceSpec


def _wait_for_job(
    conn: LocalMultiGpuConnector,
    ref: Any,
    *,
    timeout_s: float = 15.0,
) -> Any:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        status = conn.poll(ref)
        if status.state not in {JobState.PENDING, JobState.RUNNING}:
            return status
        time.sleep(0.05)
    raise TimeoutError(f"Job {ref.job_id} did not finish within {timeout_s}s")


def _drain_logs(conn: LocalMultiGpuConnector, ref: Any) -> str:
    chunks: list[bytes] = []
    offset = 0
    while True:
        data, next_offset = conn.tail_logs(ref, offset=offset, max_bytes=128)
        if not data:
            break
        chunks.append(data)
        offset = next_offset
    return b"".join(chunks).decode("utf-8", errors="replace")


def test_protocol_conformance_hooks_and_from_policy(
    sandbox_tmp_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify ComputeConnector conformance, docs_path, gpu_catalog, and from_policy."""
    state_root = sandbox_tmp_dir / "local_gpu_state"
    monkeypatch.setenv(WEAVE_LOCAL_GPUS_ENV, "0:H100:81920,1:A100:40960,2:H100:81920")
    monkeypatch.setenv(WEAVE_LOCAL_GPU_STATE_ROOT_ENV, str(state_root))

    policy = CampaignPolicy(
        lab_id="lab-local-gpu",
        allowed_backends=["local", "local_gpu"],
        allowed_gpus=["H100", "A100"],
        sandbox_backend="bwrap",
    )
    conn = LocalMultiGpuConnector.from_policy(policy)
    assert isinstance(conn, ComputeConnector)
    assert conn.name == "local_gpu"
    assert conn.supports_parallel_replay is True
    assert conn.state_root == state_root.resolve()

    docs = resolve_connector_docs_path(conn)
    assert docs is not None
    assert docs.name == "local_gpu.md"
    assert docs.is_file()
    doc_text = docs.read_text(encoding="utf-8")
    assert "local_gpu" in doc_text
    assert "WEAVE_LOCAL_GPUS" in doc_text

    catalog = resolve_connector_gpu_catalog(conn)
    assert catalog is not None
    assert set(catalog) == {"H100", "A100"}
    assert catalog["H100"].vram_gb == 80.0
    assert catalog["A100"].vram_gb == 40.0
    assert catalog["H100"].default_burn_rate_per_hr == 0.0
    assert catalog["H100"].high_burn is False
    assert catalog["A100"].high_burn is False


def test_gpu_discovery_env_override_and_mocked_nvidia_smi(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify WEAVE_LOCAL_GPUS parsing, mocked nvidia-smi discovery, and SKU normalization."""
    # 1. WEAVE_LOCAL_GPUS parsing
    devs = parse_local_gpus_env("0:L4:24576, 1:H100:81920:GPU-abc-123")
    assert devs == [
        GpuDeviceInfo(index=0, name="L4", gpu_shape="L4", vram_mib=24576, uuid=None),
        GpuDeviceInfo(
            index=1,
            name="H100",
            gpu_shape="H100",
            vram_mib=81920,
            uuid="GPU-abc-123",
        ),
    ]
    assert devs[0].vram_gb == 24.0
    assert devs[1].vram_gb == 80.0
    assert parse_local_gpus_env("none") == []

    for bad in ("0:L4:24576,0:L4:24576", "-1:L4:24576", "abc:L4:24576", "0:", "0:L4:-10"):
        with pytest.raises(ValueError):
            parse_local_gpus_env(bad)

    # 2. WEAVE_LOCAL_GPUS takes precedence over nvidia-smi
    def _fail_if_called(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("nvidia-smi should not be called when WEAVE_LOCAL_GPUS is set")

    monkeypatch.setattr(subprocess, "run", _fail_if_called)
    monkeypatch.setenv(WEAVE_LOCAL_GPUS_ENV, "0:L4:24576,1:L4:24576")
    assert [d.index for d in discover_local_gpus()] == [0, 1]

    # 3. Mocked nvidia-smi discovery (shell=False, timeout=10.0) and name mapping
    monkeypatch.delenv(WEAVE_LOCAL_GPUS_ENV, raising=False)
    captured_calls: list[tuple[Any, dict[str, Any]]] = []

    smi_stdout = "\n".join(
        [
            "0, NVIDIA H100 80GB HBM3, 81559, GPU-1111",
            "1, NVIDIA A100-SXM4-80GB, 81920, GPU-2222",
            "2, NVIDIA L40S, 46068, GPU-3333",
            "3, NVIDIA L4, 23034, GPU-4444",
            "4, Tesla T4, 15360, GPU-5555",
            "5, Tesla V100-SXM2-32GB, 32768, GPU-6666",
            "6, NVIDIA GeForce RTX 4090, 24564, GPU-7777",
            "7, NVIDIA RTX A6000, 49140, [N/A]",
        ]
    )

    def _fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        captured_calls.append((cmd, kwargs))
        return subprocess.CompletedProcess(cmd, 0, stdout=smi_stdout, stderr="")

    monkeypatch.setattr(subprocess, "run", _fake_run)
    discovered = discover_local_gpus()
    assert len(captured_calls) == 1
    cmd, kwargs = captured_calls[0]
    assert cmd == [
        "nvidia-smi",
        "--query-gpu=index,name,memory.total,uuid",
        "--format=csv,noheader,nounits",
    ]
    assert kwargs["shell"] is False
    assert kwargs["timeout"] == 10.0
    assert [(d.index, d.gpu_shape, d.vram_mib, d.uuid) for d in discovered] == [
        (0, "H100", 81559, "GPU-1111"),
        (1, "A100", 81920, "GPU-2222"),
        (2, "L40S", 46068, "GPU-3333"),
        (3, "L4", 23034, "GPU-4444"),
        (4, "T4", 15360, "GPU-5555"),
        (5, "V100", 32768, "GPU-6666"),
        (6, "RTX4090", 24564, "GPU-7777"),
        (7, "RTXA6000", 49140, None),
    ]
    assert normalize_nvidia_gpu_name("NVIDIA H200 SXM 141GB") == "H200"

    # 4. Graceful empty list when nvidia-smi is missing, fails, or times out
    def _raise_missing(*_args: Any, **_kwargs: Any) -> Any:
        raise FileNotFoundError("nvidia-smi")

    monkeypatch.setattr(subprocess, "run", _raise_missing)
    assert discover_local_gpus() == []

    def _raise_timeout(cmd: list[str], **_kwargs: Any) -> Any:
        raise subprocess.TimeoutExpired(cmd, 10.0)

    monkeypatch.setattr(subprocess, "run", _raise_timeout)
    assert discover_local_gpus() == []

    # 5. Request grammar parsing
    assert parse_gpu_request(None) == (None, 1)
    assert parse_gpu_request("l4") == ("L4", 1)
    assert parse_gpu_request("2xL4") == ("L4", 2)
    assert parse_gpu_request("L4:2") == ("L4", 2)
    assert parse_gpu_request("2xH100") == ("H100", 2)
    assert parse_gpu_request("H100:2") == ("H100", 2)
    for bad_req in ("0xL4", "L4:0", ":2", "2x", "2xL4:3", "L4:abc"):
        with pytest.raises(InvalidSkuError):
            parse_gpu_request(bad_req)


def test_exclusive_in_process_gpu_slot_locking_and_release(
    sandbox_tmp_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two leases never share a GPU; 3rd raises retryable CapacityUnavailableError until release."""
    monkeypatch.setenv(WEAVE_LOCAL_GPUS_ENV, "0:L4:24576,1:L4:24576")
    state_root = sandbox_tmp_dir / "shared_state"

    conn_a = LocalMultiGpuConnector(BwrapSandbox(), state_root=state_root)
    conn_b = LocalMultiGpuConnector(BwrapSandbox(), state_root=state_root)

    # Probe succeeds and does NOT hold any locks afterwards.
    q0 = conn_a.probe(ResourceSpec(backend="local_gpu", gpu=None))
    assert q0.available is True
    assert q0.gpu_shape == "L4"
    assert q0.estimated_burn_rate_per_hr == 0.0
    assert conn_a._held_gpu_indices == set()

    # Lease 1 (spec.gpu=None -> allocates 1 free GPU of any shape)
    h1 = conn_a.provision(ResourceSpec(backend="local_gpu", gpu=None), lease_id="lease-1")
    try:
        assert h1.backend == "local_gpu"
        assert h1.gpu_shape == "L4"
        assert h1.burn_rate_per_hr == 0.0
        assert h1.metadata["gpu_indices"] == [0]
        assert h1.metadata["cuda_visible_devices"] == "0"
        assert stat.S_IMODE(Path(h1.work_dir).stat().st_mode) == 0o700
        lock_file_0 = state_root / "gpu_locks" / "gpu_0.lock"
        assert lock_file_0.is_file()
        assert stat.S_IMODE(lock_file_0.stat().st_mode) == 0o600

        # Lease 2 on a SECOND connector instance in the same process gets GPU 1 (never GPU 0!)
        h2 = conn_b.provision(ResourceSpec(backend="local_gpu", gpu="L4"), lease_id="lease-2")
        try:
            assert h2.metadata["gpu_indices"] == [1]
            assert h2.metadata["cuda_visible_devices"] == "1"

            # Both GPUs busy -> probe reports unavailable + retryable
            q_busy = conn_a.probe(ResourceSpec(backend="local_gpu", gpu="L4"))
            assert q_busy.available is False
            assert q_busy.metadata["retryable"] is True

            # 3rd request raises retryable CapacityUnavailableError
            with pytest.raises(CapacityUnavailableError) as exc_info:
                conn_a.provision(ResourceSpec(backend="local_gpu", gpu="L4"), lease_id="lease-3")
            assert exc_info.value.retryable is True
            assert is_transient_capacity_error(exc_info.value) is True
            assert is_fail_fast_connector_error(exc_info.value) is False

            # Heartbeat reflects active lease
            hb1 = conn_a.heartbeat(h1)
            assert hb1.alive is True
            assert hb1.vram_total_mb == 24576.0
            assert hb1.metadata["gpu_indices"] == [0]

            # Terminating lease 1 immediately frees GPU 0
            conn_a.terminate(h1)
            conn_a.terminate(h1)  # idempotent
            assert conn_a.heartbeat(h1).alive is False
            assert conn_a._held_gpu_indices == set()
            assert conn_a.list_leases() == []

            assert conn_b.probe(ResourceSpec(backend="local_gpu", gpu="L4")).available is True
            h3 = conn_b.provision(ResourceSpec(backend="local_gpu", gpu="L4"), lease_id="lease-3")
            try:
                assert h3.metadata["gpu_indices"] == [0]
                assert h3.metadata["cuda_visible_devices"] == "0"
                assert len(conn_b.list_leases()) == 2
            finally:
                conn_b.terminate(h3)
        finally:
            conn_b.terminate(h2)
    finally:
        conn_a.terminate(h1)

    # Unsupported SKU & exceeding host total fail fast (non-retryable)
    with pytest.raises(InvalidSkuError) as bad_sku:
        conn_a.provision(ResourceSpec(backend="local_gpu", gpu="H100"), lease_id="lease-h100")
    assert bad_sku.value.retryable is False
    assert is_fail_fast_connector_error(bad_sku.value) is True

    with pytest.raises(CapacityUnavailableError) as too_many:
        conn_a.provision(ResourceSpec(backend="local_gpu", gpu="3xL4"), lease_id="lease-3xl4")
    assert too_many.value.retryable is False
    assert is_fail_fast_connector_error(too_many.value) is True


def test_cross_process_exclusive_gpu_slot_locking_and_crash_recovery(
    sandbox_tmp_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Prove cross-process `flock` exclusion across separate Python processes + SIGKILL release."""
    monkeypatch.setenv(WEAVE_LOCAL_GPUS_ENV, "0:L4:24576,1:L4:24576")
    state_root = sandbox_tmp_dir / "xproc_state"
    conn = LocalMultiGpuConnector(BwrapSandbox(), state_root=state_root)

    child_script = """
import json, sys
from pathlib import Path
from weave.connectors.local_gpu import LocalMultiGpuConnector
from weave.sandbox import BwrapSandbox
from weave.types import ResourceSpec

state_root = Path(sys.argv[1])
lease_id = sys.argv[2]
conn = LocalMultiGpuConnector(BwrapSandbox(), state_root=state_root)
handle = conn.provision(ResourceSpec(backend="local_gpu", gpu="L4"), lease_id=lease_id)
print(json.dumps({"gpu_indices": handle.metadata["gpu_indices"]}), flush=True)
sys.stdin.readline()
conn.terminate(handle)
print(json.dumps({"released": True}), flush=True)
"""
    child_env = dict(os.environ)
    child_env[WEAVE_LOCAL_GPUS_ENV] = "0:L4:24576,1:L4:24576"

    h_parent = conn.provision(ResourceSpec(backend="local_gpu", gpu="L4"), lease_id="parent-1")
    try:
        assert h_parent.metadata["gpu_indices"] == [0]

        proc = subprocess.Popen(
            [sys.executable, "-c", child_script, str(state_root), "child-1"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=child_env,
        )
        try:
            assert proc.stdout is not None and proc.stdin is not None
            ready_line = proc.stdout.readline()
            assert ready_line, f"Child failed to start: {proc.stderr.read() if proc.stderr else ''}"
            child_info = json.loads(ready_line)
            assert child_info["gpu_indices"] == [1]

            # Both GPUs now held across 2 OS processes -> 3rd request fails retryably
            q_busy = conn.probe(ResourceSpec(backend="local_gpu", gpu="L4"))
            assert q_busy.available is False
            assert q_busy.metadata["retryable"] is True
            with pytest.raises(CapacityUnavailableError) as exc_info:
                conn.provision(ResourceSpec(backend="local_gpu", gpu="L4"), lease_id="parent-2")
            assert exc_info.value.retryable is True

            # Signal child to release lease cleanly
            proc.stdin.write("release\n")
            proc.stdin.flush()
            rel_line = proc.stdout.readline()
            assert json.loads(rel_line)["released"] is True
            proc.wait(timeout=10.0)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=5.0)

        # Parent can now immediately acquire GPU 1
        h_parent_2 = conn.provision(
            ResourceSpec(backend="local_gpu", gpu="L4"), lease_id="parent-2"
        )
        assert h_parent_2.metadata["gpu_indices"] == [1]
        conn.terminate(h_parent_2)

        # Crash recovery: child holds GPU 1 and is SIGKILLed -> kernel frees flock immediately
        proc_crash = subprocess.Popen(
            [sys.executable, "-c", child_script, str(state_root), "child-crash"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=child_env,
        )
        try:
            assert proc_crash.stdout is not None
            crash_ready = json.loads(proc_crash.stdout.readline())
            assert crash_ready["gpu_indices"] == [1]
            assert conn.probe(ResourceSpec(backend="local_gpu", gpu="L4")).available is False
            proc_crash.kill()
            proc_crash.wait(timeout=5.0)
        finally:
            if proc_crash.poll() is None:
                proc_crash.kill()
                proc_crash.wait(timeout=5.0)

        h_recovered = conn.provision(
            ResourceSpec(backend="local_gpu", gpu="L4"), lease_id="parent-recovered"
        )
        try:
            assert h_recovered.metadata["gpu_indices"] == [1]
        finally:
            conn.terminate(h_recovered)
    finally:
        conn.terminate(h_parent)


def test_atomic_all_or_nothing_multi_gpu_reservation(
    sandbox_tmp_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Requesting 2xL4 when only 1 is free leaks 0 locks and raises retryable error."""
    monkeypatch.setenv(WEAVE_LOCAL_GPUS_ENV, "0:L4:24576,1:L4:24576")
    conn = LocalMultiGpuConnector(BwrapSandbox(), state_root=sandbox_tmp_dir / "multi_state")

    h1 = conn.provision(ResourceSpec(backend="local_gpu", gpu="L4"), lease_id="single-0")
    try:
        assert h1.metadata["gpu_indices"] == [0]

        for multi_req in ("2xL4", "L4:2"):
            q = conn.probe(ResourceSpec(backend="local_gpu", gpu=multi_req))
            assert q.available is False
            assert q.metadata["retryable"] is True
            assert q.metadata["free_gpu_indices"] == [1]

            with pytest.raises(CapacityUnavailableError) as exc_info:
                conn.provision(
                    ResourceSpec(backend="local_gpu", gpu=multi_req),
                    lease_id=f"fail-{multi_req.replace(':', '_')}",
                )
            assert exc_info.value.retryable is True
            # Crucial: GPU 1 must NOT be leaked after failed atomic multi-GPU reservation!
            assert conn._held_gpu_indices == {0}
            assert conn.probe(ResourceSpec(backend="local_gpu", gpu="L4")).available is True

        # GPU 1 is still acquirable immediately
        h2 = conn.provision(ResourceSpec(backend="local_gpu", gpu="L4"), lease_id="single-1")
        assert h2.metadata["gpu_indices"] == [1]
        conn.terminate(h2)
    finally:
        conn.terminate(h1)

    # Now both L4s are free -> both `2xL4` and `L4:2` reserve [0, 1] cleanly
    h_2x = conn.provision(ResourceSpec(backend="local_gpu", gpu="2xL4"), lease_id="dual-a")
    try:
        assert h_2x.gpu_shape == "2XL4"
        assert h_2x.metadata["gpu_indices"] == [0, 1]
        assert h_2x.metadata["cuda_visible_devices"] == "0,1"
        assert conn._held_gpu_indices == {0, 1}
    finally:
        conn.terminate(h_2x)
    assert conn._held_gpu_indices == set()

    h_colon = conn.provision(ResourceSpec(backend="local_gpu", gpu="L4:2"), lease_id="dual-b")
    try:
        assert h_colon.gpu_shape == "L4:2"
        assert h_colon.metadata["gpu_indices"] == [0, 1]
        assert h_colon.metadata["cuda_visible_devices"] == "0,1"
    finally:
        conn.terminate(h_colon)

    # Heterogeneous host: 2xH100 reserves only the H100 indices [0, 2], leaving A100 [1] free
    monkeypatch.setenv(WEAVE_LOCAL_GPUS_ENV, "0:H100:81920,1:A100:81920,2:H100:81920")
    h_h100 = conn.provision(ResourceSpec(backend="local_gpu", gpu="2xH100"), lease_id="dual-h100")
    try:
        assert h_h100.metadata["gpu_indices"] == [0, 2]
        assert h_h100.metadata["cuda_visible_devices"] == "0,2"
        h_a100 = conn.provision(ResourceSpec(backend="local_gpu", gpu="A100"), lease_id="one-a100")
        try:
            assert h_a100.metadata["gpu_indices"] == [1]
            assert h_a100.metadata["cuda_visible_devices"] == "1"
        finally:
            conn.terminate(h_a100)
    finally:
        conn.terminate(h_h100)


def test_real_bwrap_cuda_visible_devices_pinning_and_secret_scrubbing(
    sandbox_tmp_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Inside real `bwrap`, `CUDA_VISIBLE_DEVICES` is pinned and `WEAVE_*` secrets are scrubbed."""
    bwrap = BwrapSandbox()
    if not bwrap.is_available():
        pytest.skip("bwrap binary not available")

    monkeypatch.setenv(WEAVE_LOCAL_GPUS_ENV, "0:L4:24576,1:L4:24576")
    monkeypatch.setenv("WEAVE_API_KEY", "host-secret-api-key")
    monkeypatch.setenv("WEAVE_BROKER_TOKEN", "host-secret-broker-token")

    conn = LocalMultiGpuConnector(bwrap, state_root=sandbox_tmp_dir / "bwrap_state")
    h0 = conn.provision(ResourceSpec(backend="local_gpu", gpu="L4"), lease_id="bwrap-0")
    h1 = conn.provision(ResourceSpec(backend="local_gpu", gpu="L4"), lease_id="bwrap-1")
    try:
        probe_py = (
            "import json, os; "
            "print(json.dumps({"
            "'CUDA_VISIBLE_DEVICES': os.environ.get('CUDA_VISIBLE_DEVICES'), "
            "'NVIDIA_VISIBLE_DEVICES': os.environ.get('NVIDIA_VISIBLE_DEVICES'), "
            "'CUDA_DEVICE_ORDER': os.environ.get('CUDA_DEVICE_ORDER'), "
            "'WEAVE_API_KEY': os.environ.get('WEAVE_API_KEY'), "
            "'WEAVE_BROKER_TOKEN': os.environ.get('WEAVE_BROKER_TOKEN'), "
            "'WEAVE_SECRET_CUSTOM': os.environ.get('WEAVE_SECRET_CUSTOM'), "
            "'WEAVE_LOCAL_GPUS': os.environ.get('WEAVE_LOCAL_GPUS'), "
            "'WEAVE_JOB_ID': os.environ.get('WEAVE_JOB_ID'), "
            "'USER_PARAM': os.environ.get('USER_PARAM')"
            "}), flush=True)"
        )
        adversarial_env = {
            "CUDA_VISIBLE_DEVICES": "0,1,2,3",
            "cuda_visible_devices": "99",
            "NVIDIA_VISIBLE_DEVICES": "all",
            "CUDA_DEVICE_ORDER": "FASTEST_FIRST",
            "WEAVE_API_KEY": "job-injected-api-key",
            "WEAVE_BROKER_TOKEN": "job-injected-broker-token",
            "WEAVE_SECRET_CUSTOM": "top-secret",
            "WEAVE_LOCAL_GPUS": "0:H100:81920",
            "WEAVE_JOB_ID": "job-allowed-id",
            "USER_PARAM": "lr=3e-4",
        }

        ref0 = conn.submit(
            h0,
            JobSpec(
                job_id="pin-job-0",
                cmd=[sys.executable, "-c", probe_py],
                cwd="/workspace",
                env=adversarial_env,
            ),
        )
        ref1 = conn.submit(
            h1,
            JobSpec(
                job_id="pin-job-1",
                cmd=[sys.executable, "-c", probe_py],
                cwd=h1.work_dir,
                env=adversarial_env,
            ),
        )

        st0 = _wait_for_job(conn, ref0)
        st1 = _wait_for_job(conn, ref1)
        assert st0.state == JobState.SUCCEEDED, _drain_logs(conn, ref0)
        assert st1.state == JobState.SUCCEEDED, _drain_logs(conn, ref1)

        out0 = json.loads(_drain_logs(conn, ref0).strip())
        out1 = json.loads(_drain_logs(conn, ref1).strip())

        assert out0["CUDA_VISIBLE_DEVICES"] == "0"
        assert out0["NVIDIA_VISIBLE_DEVICES"] == "0"
        assert out0["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID"
        assert out1["CUDA_VISIBLE_DEVICES"] == "1"
        assert out1["NVIDIA_VISIBLE_DEVICES"] == "1"
        assert out1["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID"

        for out in (out0, out1):
            assert out["WEAVE_API_KEY"] is None
            assert out["WEAVE_BROKER_TOKEN"] is None
            assert out["WEAVE_SECRET_CUSTOM"] is None
            assert out["WEAVE_LOCAL_GPUS"] is None
            assert out["WEAVE_JOB_ID"] == "job-allowed-id"
            assert out["USER_PARAM"] == "lr=3e-4"
    finally:
        conn.terminate(h0)
        conn.terminate(h1)

    # Multi-GPU 2xL4 pins CUDA_VISIBLE_DEVICES="0,1" inside real bwrap
    h_dual = conn.provision(ResourceSpec(backend="local_gpu", gpu="2xL4"), lease_id="bwrap-dual")
    try:
        ref_d = conn.submit(
            h_dual,
            JobSpec(
                job_id="pin-job-dual",
                cmd=[sys.executable, "-c", "import os; print(os.environ['CUDA_VISIBLE_DEVICES'])"],
                cwd="/workspace",
                env={"CUDA_VISIBLE_DEVICES": "0"},
            ),
        )
        assert _wait_for_job(conn, ref_d).state == JobState.SUCCEEDED
        assert _drain_logs(conn, ref_d).strip() == "0,1"
    finally:
        conn.terminate(h_dual)


def test_apptainer_sandbox_spec_auto_scratch_and_pinning(
    sandbox_tmp_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify ApptainerSandbox gets a private `0o700` scratch_dir, pinned GPU env, and clean env."""
    monkeypatch.setenv(WEAVE_LOCAL_GPUS_ENV, "0:L4:24576")
    recorded_specs: list[SandboxSpec] = []

    class _FakeApptainerSandbox:
        @property
        def name(self) -> str:
            return "apptainer"

        def is_available(self) -> bool:
            return True

        def build_argv(self, spec: SandboxSpec) -> list[str]:
            return list(spec.cmd)

        def run(
            self,
            spec: SandboxSpec,
            *,
            timeout_s: float | None = None,
            stdin: bytes | None = None,
        ) -> SandboxResult:
            return SandboxResult(returncode=0, stdout=b"", stderr=b"", argv=list(spec.cmd))

        def popen(
            self,
            spec: SandboxSpec,
            *,
            stdin: int | None = subprocess.PIPE,
            stdout: int | None = subprocess.PIPE,
            stderr: int | None = subprocess.PIPE,
        ) -> subprocess.Popen[bytes]:
            recorded_specs.append(spec)
            return subprocess.Popen(
                [sys.executable, "-c", "print('ok')"],
                stdin=stdin,
                stdout=stdout,
                stderr=stderr,
                start_new_session=True,
            )

    conn = LocalMultiGpuConnector(
        _FakeApptainerSandbox(),
        state_root=sandbox_tmp_dir / "apptainer_state",
    )
    handle = conn.provision(ResourceSpec(backend="local_gpu", gpu="L4"), lease_id="app-1")
    try:
        ref = conn.submit(
            handle,
            JobSpec(
                job_id="app-job-1",
                cmd=["python3", "train.py"],
                cwd="/workspace",
                env={
                    "CUDA_VISIBLE_DEVICES": "7",
                    "WEAVE_BROKER_TOKEN": "secret",
                    "APPTAINERENV_EVIL": "1",
                    "BATCH_SIZE": "32",
                },
            ),
        )
        assert _wait_for_job(conn, ref).state == JobState.SUCCEEDED
        assert len(recorded_specs) == 1
        spec = recorded_specs[0]
        assert spec.scratch_dir is not None
        assert spec.scratch_dir.is_dir()
        assert stat.S_IMODE(spec.scratch_dir.stat().st_mode) == 0o700
        assert spec.env["CUDA_VISIBLE_DEVICES"] == "0"
        assert spec.env["NVIDIA_VISIBLE_DEVICES"] == "0"
        assert spec.env["BATCH_SIZE"] == "32"
        assert "WEAVE_BROKER_TOKEN" not in spec.env
        assert "APPTAINERENV_EVIL" not in spec.env
    finally:
        conn.terminate(handle)


def test_lock_and_staging_symlink_and_traversal_rejection(
    sandbox_tmp_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reject symlinks in gpu_locks, stage_in, and stage_out, plus path traversal escapes."""
    monkeypatch.setenv(WEAVE_LOCAL_GPUS_ENV, "0:L4:24576,1:L4:24576")

    # 1. Symlinked gpu_locks directory rejected via open_dir_nofollow
    bad_state_dir = sandbox_tmp_dir / "bad_lockdir_state"
    bad_state_dir.mkdir()
    decoy_dir = sandbox_tmp_dir / "decoy_locks"
    decoy_dir.mkdir()
    (bad_state_dir / "gpu_locks").symlink_to(decoy_dir)
    conn_bad_dir = LocalMultiGpuConnector(BwrapSandbox(), state_root=bad_state_dir)
    with pytest.raises(SymlinkViolationError):
        conn_bad_dir.probe(ResourceSpec(backend="local_gpu", gpu="L4"))
    with pytest.raises(SymlinkViolationError):
        conn_bad_dir.provision(ResourceSpec(backend="local_gpu", gpu="L4"), lease_id="bad-1")

    # 2. Symlinked gpu_0.lock file rejected via O_NOFOLLOW (and leaks 0 locks)
    bad_lockfile_state = sandbox_tmp_dir / "bad_lockfile_state"
    (bad_lockfile_state / "gpu_locks").mkdir(parents=True)
    decoy_file = sandbox_tmp_dir / "decoy.txt"
    decoy_file.write_text("decoy", encoding="utf-8")
    (bad_lockfile_state / "gpu_locks" / "gpu_0.lock").symlink_to(decoy_file)
    conn_bad_file = LocalMultiGpuConnector(BwrapSandbox(), state_root=bad_lockfile_state)
    with pytest.raises(SymlinkViolationError):
        conn_bad_file.provision(ResourceSpec(backend="local_gpu", gpu="L4"), lease_id="bad-2")
    assert conn_bad_file._held_gpu_indices == set()

    # 3. stage_in & stage_out valid operations, cache hit, symlink and traversal rejection
    conn = LocalMultiGpuConnector(BwrapSandbox(), state_root=sandbox_tmp_dir / "stage_state")
    handle = conn.provision(ResourceSpec(backend="local_gpu", gpu="L4"), lease_id="stage-1")
    try:
        src_dir = sandbox_tmp_dir / "src_tree"
        src_dir.mkdir()
        (src_dir / "train.py").write_text("print('train')\n", encoding="utf-8")

        m1 = conn.stage_in(handle, src_dir, "/workspace/code", cache_sha256="hint")
        assert m1.cached_hit is False
        assert m1.file_count == 1
        m2 = conn.stage_in(handle, src_dir, "/workspace/code", cache_sha256="hint")
        assert m2.cached_hit is True
        assert m2.sha256 == m1.sha256

        # stage_in: symlink in source rejected
        sym_src = sandbox_tmp_dir / "sym_src"
        sym_src.mkdir()
        (sym_src / "link.py").symlink_to(decoy_file)
        with pytest.raises(SymlinkViolationError):
            conn.stage_in(handle, sym_src, "/workspace/evil_code")

        # stage_in: traversal rejected
        for bad_dst in ("/workspace/../../etc/passwd", "../escape.txt", "/etc/passwd"):
            with pytest.raises(PathContainmentError):
                conn.stage_in(handle, src_dir / "train.py", bad_dst)

        # stage_in: symlink inside workspace destination rejected
        ws_sym = Path(handle.work_dir) / "ws_link"
        ws_sym.symlink_to(decoy_file)
        with pytest.raises(SymlinkViolationError):
            conn.stage_in(handle, src_dir / "train.py", "/workspace/ws_link")

        # stage_out: symlink inside workspace rejected
        out_dir = sandbox_tmp_dir / "outputs"
        out_dir.mkdir()
        with pytest.raises(SymlinkViolationError):
            conn.stage_out(handle, "/workspace/ws_link", out_dir / "stolen.txt")

        # stage_out: traversal & anchor_root escape rejected
        for bad_src in ("/workspace/../../etc/passwd", "../outside", "/etc/passwd"):
            with pytest.raises(PathContainmentError):
                conn.stage_out(handle, bad_src, out_dir / "out.txt")

        with pytest.raises(PathContainmentError):
            conn.stage_out(
                handle,
                "/workspace/code/train.py",
                sandbox_tmp_dir / "outside_anchor.py",
                anchor_root=out_dir,
            )

        # stage_out: symlink destination rejected
        sym_dst = out_dir / "sym_out.py"
        sym_dst.symlink_to(decoy_file)
        with pytest.raises(SymlinkViolationError):
            conn.stage_out(handle, "/workspace/code/train.py", sym_dst, anchor_root=out_dir)

        # stage_out: valid file + directory transfers with SHA-256 verification
        file_manifest = conn.stage_out(
            handle, "/workspace/code/train.py", out_dir / "train_copy.py", anchor_root=out_dir
        )
        assert file_manifest.verified is True
        assert (out_dir / "train_copy.py").read_text(encoding="utf-8") == "print('train')\n"

        dir_manifest = conn.stage_out(
            handle, "/workspace/code", out_dir / "code_copy", anchor_root=out_dir
        )
        assert dir_manifest.verified is True
        assert dir_manifest.sha256 == m1.sha256
        assert (out_dir / "code_copy" / "train.py").read_text(encoding="utf-8") == (
            "print('train')\n"
        )

        # stage_in replacing handle.work_dir itself (LabDaemon remote-style sync)
        ws_sync_src = sandbox_tmp_dir / "ws_sync_src"
        ws_sync_src.mkdir()
        (ws_sync_src / "run.py").write_text("print('synced')\n", encoding="utf-8")
        m_root = conn.stage_in(handle, ws_sync_src, handle.work_dir)
        assert m_root.file_count == 1
        assert (Path(handle.work_dir) / "run.py").read_text(encoding="utf-8") == (
            "print('synced')\n"
        )
    finally:
        conn.terminate(handle)


def test_isolated_eval_dir_remove_dir_and_clean_remote_pgids(
    sandbox_tmp_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify prepare_isolated_eval_dir, remove_remote_dir, and clean_remote_pgids."""
    bwrap = BwrapSandbox()
    if not bwrap.is_available():
        pytest.skip("bwrap binary not available")

    monkeypatch.setenv(WEAVE_LOCAL_GPUS_ENV, "0:L4:24576")
    conn = LocalMultiGpuConnector(bwrap, state_root=sandbox_tmp_dir / "eval_state")
    handle = conn.provision(ResourceSpec(backend="local_gpu", gpu="L4"), lease_id="eval-lease")
    try:
        # 1. Isolated eval dir is 0o700 and strictly outside handle.work_dir
        eval_dir_str = conn.prepare_isolated_eval_dir(handle, eval_id=7)
        eval_dir = Path(eval_dir_str)
        work_dir = Path(handle.work_dir).resolve()
        assert eval_dir.is_dir()
        assert stat.S_IMODE(eval_dir.stat().st_mode) == 0o700
        assert not eval_dir.is_relative_to(work_dir)

        # Stage a checkpoint in work_dir and an eval script into eval_dir, then execute in bwrap
        local_ckpt = sandbox_tmp_dir / "model.ckpt"
        local_ckpt.write_text("weights-v1", encoding="utf-8")
        conn.stage_in(handle, local_ckpt, f"{handle.work_dir}/ckpt/model.ckpt")

        local_predict = sandbox_tmp_dir / "predict.py"
        local_predict.write_text(
            "import os, pathlib\n"
            f"ckpt = pathlib.Path({f'{handle.work_dir}/ckpt/model.ckpt'!r}).read_text()\n"
            f"out = pathlib.Path({f'{eval_dir_str}/out/preds.txt'!r})\n"
            "out.parent.mkdir(parents=True, exist_ok=True)\n"
            "out.write_text(f\"{ckpt}|gpu={os.environ['CUDA_VISIBLE_DEVICES']}\")\n",
            encoding="utf-8",
        )
        conn.stage_in(handle, local_predict, f"{eval_dir_str}/code/predict.py")

        ref_eval = conn.submit(
            handle,
            JobSpec(
                job_id="eval-run-7",
                cmd=[sys.executable, f"{eval_dir_str}/code/predict.py"],
                cwd=f"{eval_dir_str}/code",
            ),
        )
        eval_status = _wait_for_job(conn, ref_eval)
        assert eval_status.state == JobState.SUCCEEDED, _drain_logs(conn, ref_eval)

        preds_local = sandbox_tmp_dir / "preds.txt"
        conn.stage_out(handle, f"{eval_dir_str}/out/preds.txt", preds_local)
        assert preds_local.read_text(encoding="utf-8") == "weights-v1|gpu=0"

        # 2. remove_remote_dir unlinks internal symlinks without touching external targets
        external_victim = sandbox_tmp_dir / "do_not_delete.txt"
        external_victim.write_text("safe", encoding="utf-8")
        (eval_dir / "sneaky_link").symlink_to(external_victim)
        conn.remove_remote_dir(handle, eval_dir_str)
        assert not eval_dir.exists()
        assert external_victim.read_text(encoding="utf-8") == "safe"

        # Refuses to remove worker root or state root
        with pytest.raises(ValueError, match="worker root"):
            conn.remove_remote_dir(handle, handle.work_dir)
        with pytest.raises(PathContainmentError):
            conn.remove_remote_dir(handle, str(conn.state_root))
        with pytest.raises(PathContainmentError):
            conn.remove_remote_dir(handle, str(sandbox_tmp_dir))

        # 3. clean_remote_pgids kills lingering jobs while keeping lease + GPU lock active
        ref_sleep = conn.submit(
            handle,
            JobSpec(
                job_id="lingering-train",
                cmd=[sys.executable, "-c", "import time; time.sleep(60)"],
                cwd="/workspace",
            ),
        )
        assert conn.poll(ref_sleep).state == JobState.RUNNING
        killed = conn.clean_remote_pgids(handle)
        assert killed >= 1
        assert conn.poll(ref_sleep).state == JobState.CANCELLED
        assert conn.heartbeat(handle).alive is True
        assert conn._held_gpu_indices == {0}
    finally:
        conn.terminate(handle)


def test_request_stop_kills_jobs_and_releases_gpu_locks(
    sandbox_tmp_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """request_stop() kills running job PGIDs, frees GPU locks, and blocks further launches."""
    bwrap = BwrapSandbox()
    if not bwrap.is_available():
        pytest.skip("bwrap binary not available")

    monkeypatch.setenv(WEAVE_LOCAL_GPUS_ENV, "0:L4:24576")
    state_root = sandbox_tmp_dir / "stop_state"
    conn = LocalMultiGpuConnector(bwrap, state_root=state_root)

    handle = conn.provision(ResourceSpec(backend="local_gpu", gpu="L4"), lease_id="stop-1")
    ref = conn.submit(
        handle,
        JobSpec(
            job_id="stop-sleep",
            cmd=[sys.executable, "-c", "import time; time.sleep(60)"],
            cwd="/workspace",
        ),
    )
    assert conn.poll(ref).state == JobState.RUNNING

    killed = conn.request_stop(grace_s=1.0)
    assert killed >= 1
    assert conn.is_stop_requested is True
    assert conn.poll(ref).state == JobState.CANCELLED
    assert conn.list_leases() == []
    assert conn._held_gpu_indices == set()

    # Idempotent terminate after stop, and new provisions fail closed with ConnectorCancelledError
    conn.terminate(handle)
    with pytest.raises(ConnectorCancelledError):
        conn.provision(ResourceSpec(backend="local_gpu", gpu="L4"), lease_id="stop-2")

    # A fresh connector on the same state_root can immediately acquire the freed GPU 0
    conn2 = LocalMultiGpuConnector(bwrap, state_root=state_root)
    h2 = conn2.provision(ResourceSpec(backend="local_gpu", gpu="L4"), lease_id="after-stop")
    try:
        assert h2.metadata["gpu_indices"] == [0]
    finally:
        conn2.terminate(h2)


def test_concurrent_threads_gpu_race_and_checkpoint_mirror(
    sandbox_tmp_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Concurrent threads racing for 2 GPUs never double-allocate; mirror sync ignores .tmp."""
    import concurrent.futures

    monkeypatch.setenv(WEAVE_LOCAL_GPUS_ENV, "0:L4:24576,1:L4:24576")
    conn = LocalMultiGpuConnector(BwrapSandbox(), state_root=sandbox_tmp_dir / "race_state")

    def _try_provision(i: int) -> Any:
        try:
            return conn.provision(
                ResourceSpec(backend="local_gpu", gpu="L4"),
                lease_id=f"race-{i}",
            )
        except CapacityUnavailableError as exc:
            assert exc.retryable is True
            return None

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(_try_provision, range(8)))

    acquired = [h for h in results if h is not None]
    try:
        assert len(acquired) == 2
        indices = sorted(h.metadata["gpu_indices"][0] for h in acquired)
        assert indices == [0, 1]

        # Checkpoint mirror worker syncs verified files and ignores .tmp partials
        h0 = acquired[0]
        remote_ckpt = Path(h0.work_dir) / "ckpts"
        remote_ckpt.mkdir(parents=True, exist_ok=True)
        (remote_ckpt / "weights.bin").write_bytes(b"ckpt-v1")
        (remote_ckpt / "weights.bin.tmp").write_bytes(b"partial-ignore")

        local_sync = sandbox_tmp_dir / "local_ckpt_sync"
        mirror_archive = sandbox_tmp_dir / "mirror_archive"
        worker = conn.create_checkpoint_mirror_worker(
            h0,
            f"{h0.work_dir}/ckpts",
            local_sync,
            mirror_archive,
            interval_s=60.0,
            keep_last=2,
            job_id="race-job-0",
            lab_id="lab-race",
            anchor_root=sandbox_tmp_dir,
        )
        rec = worker.sync_once()
        assert rec is not None
        assert rec.verified is True
        assert (local_sync / "weights.bin").read_bytes() == b"ckpt-v1"
        assert not (local_sync / "weights.bin.tmp").exists()
    finally:
        for h in acquired:
            conn.terminate(h)
    assert conn._held_gpu_indices == set()


def test_lease_manager_multi_branch_isolation_and_unavailable_sandbox(
    sandbox_tmp_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify LeaseManager multi-branch allocation, warm reuse, and unavailable sandbox probe."""
    from weave.lab.db import GlobalLeaseDB
    from weave.lab.leases import LeaseManager

    monkeypatch.setenv(WEAVE_LOCAL_GPUS_ENV, "0:L4:24576,1:L4:24576")
    state_root = sandbox_tmp_dir / "lm_state"
    conn = LocalMultiGpuConnector(BwrapSandbox(), state_root=state_root)
    global_db = GlobalLeaseDB(sandbox_tmp_dir / "global_leases.db")
    lm = LeaseManager(
        global_db,
        "lab-mgpu",
        {"local_gpu": conn},
        max_budget=10.0,
        reserve_budget=0.0,
        max_concurrent_leases=2,
        auto_start_reaper=False,
    )
    try:
        h_b1 = lm.acquire_warm_worker(
            "local_gpu",
            ResourceSpec(backend="local_gpu", gpu="L4"),
            branch_id="branch-a",
            acquire_timeout_s=1.0,
        )
        h_b2 = lm.acquire_warm_worker(
            "local_gpu",
            ResourceSpec(backend="local_gpu", gpu="L4"),
            branch_id="branch-b",
            acquire_timeout_s=1.0,
        )
        assert h_b1.metadata["gpu_indices"] == [0]
        assert h_b2.metadata["gpu_indices"] == [1]

        # Warm reuse returns the exact same lease & GPU for branch-a without double-locking
        h_b1_again = lm.acquire_warm_worker(
            "local_gpu",
            ResourceSpec(backend="local_gpu", gpu="L4"),
            branch_id="branch-a",
            acquire_timeout_s=1.0,
        )
        assert h_b1_again.lease_id == h_b1.lease_id
        assert h_b1_again.metadata["gpu_indices"] == [0]

        reaped = lm.reap_all_orphans()
        assert len(reaped) == 2
        assert conn._held_gpu_indices == set()
        assert conn.probe(ResourceSpec(backend="local_gpu", gpu="2xL4")).available is True
    finally:
        lm.stop_reaper()
        global_db.close()

    # Probe reports non-retryable failure when sandbox is unavailable
    unavailable_bwrap = BwrapSandbox(binary="/nonexistent/bwrap")
    monkeypatch.setattr(unavailable_bwrap, "is_available", lambda: False)
    conn_unavail = LocalMultiGpuConnector(unavailable_bwrap, state_root=state_root)
    q_unavail = conn_unavail.probe(ResourceSpec(backend="local_gpu", gpu="L4"))
    assert q_unavail.available is False
    assert q_unavail.metadata["retryable"] is False


def test_local_gpu_blinded_eval_forces_network_none_and_dev_bind_nv(
    sandbox_tmp_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Audit C1/C3: blinded eval forces network_none; bwrap --dev-bind & apptainer --nv."""
    from weave.sandbox import ApptainerSandbox, MountSpec, SandboxSpec

    # 1. Verify BwrapSandbox renders --dev-bind for dev_bind=True and rejects non-/dev targets
    bwrap = BwrapSandbox(binary="/usr/bin/bwrap")
    bwrap_argv = bwrap.build_argv(
        SandboxSpec(
            cmd=["python3", "-c", "pass"],
            cwd="/workspace",
            mounts=[
                MountSpec(
                    host_path=sandbox_tmp_dir,
                    container_path="/workspace",
                    read_only=False,
                ),
                MountSpec(
                    host_path=Path("/dev/urandom"),
                    container_path="/dev/nvidia0",
                    read_only=False,
                    dev_bind=True,
                ),
            ],
            network_none=True,
        )
    )
    assert "--dev-bind" in bwrap_argv
    idx = bwrap_argv.index("--dev-bind")
    assert bwrap_argv[idx + 2] == "/dev/nvidia0"

    # 2. Verify ApptainerSandbox passes --nv and omits redundant -B /dev/nvidia*
    fake_sif = sandbox_tmp_dir / "ml.sif"
    fake_sif.write_bytes(b"sif")
    apptainer = ApptainerSandbox(fake_sif, binary="/usr/bin/apptainer", use_cgroups=False)
    app_argv = apptainer.build_argv(
        SandboxSpec(
            cmd=["python3", "-c", "pass"],
            cwd="/workspace",
            mounts=[
                MountSpec(
                    host_path=sandbox_tmp_dir,
                    container_path="/workspace",
                    read_only=False,
                ),
                MountSpec(
                    host_path=Path("/dev/urandom"),
                    container_path="/dev/nvidia0",
                    read_only=False,
                    dev_bind=True,
                ),
            ],
            scratch_dir=sandbox_tmp_dir / "app_scratch",
            network_none=True,
            enable_nv=True,
        )
    )
    assert "--nv" in app_argv
    assert "--net" in app_argv and "--network=none" in app_argv
    assert not any("/dev/nvidia0" in tok for tok in app_argv)

    # 3. LocalMultiGpuConnector blinded eval forces network_none=True & egress_sock=None (C1)
    monkeypatch.setenv(WEAVE_LOCAL_GPUS_ENV, "0:L4:24576")
    recorded_specs: list[SandboxSpec] = []

    class _SpySandbox:
        name = "bwrap"

        def is_available(self) -> bool:
            return True

        def build_argv(self, spec: SandboxSpec) -> list[str]:
            recorded_specs.append(spec)
            return [sys.executable, "-c", "pass"]

        def popen(self, spec: SandboxSpec, **_kwargs: Any) -> Any:
            recorded_specs.append(spec)
            return subprocess.Popen(
                [sys.executable, "-c", "pass"],
                start_new_session=True,
            )

    fake_egress = sandbox_tmp_dir / "egress.sock"
    fake_egress.write_text("", encoding="utf-8")
    conn = LocalMultiGpuConnector(
        _SpySandbox(),  # type: ignore[arg-type]
        state_root=sandbox_tmp_dir / "c1_state",
        egress_sock=fake_egress,
    )
    handle = conn.provision(ResourceSpec(backend="local_gpu", gpu="L4"), lease_id="c1-lease")
    try:
        eval_dir = conn.prepare_isolated_eval_dir(handle, eval_id=1)
        code_dir = Path(eval_dir) / "code"
        code_dir.mkdir(parents=True, exist_ok=True)
        conn.submit(
            handle,
            JobSpec(
                job_id="c1-eval-job",
                cmd=["python3", "predict.py"],
                cwd=str(code_dir),
                network_none=False,
                egress_sock=fake_egress,
            ),
        )
        assert recorded_specs
        spec_used = recorded_specs[-1]
        assert spec_used.network_none is True
        assert spec_used.egress_sock is None
        assert spec_used.enable_nv is True
    finally:
        conn.terminate(handle)


def test_signal_proc_group_never_signals_own_pgid(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """N-C1: `_signal_proc_group` falls back to `send_signal` when child shares our PGID."""
    own_pgid = os.getpgrp()
    killpg_calls: list[tuple[int, int]] = []
    real_killpg = os.killpg

    def _spy_killpg(pgid: int, sig: int) -> None:
        if pgid <= 0 or pgid == own_pgid:
            raise AssertionError(
                f"os.killpg must NEVER be called with caller's own PGID ({pgid})"
            )
        killpg_calls.append((pgid, sig))
        real_killpg(pgid, sig)

    monkeypatch.setattr(os, "killpg", _spy_killpg)

    # 1. Child sharing caller's PGID -> signals ONLY child, never os.killpg(own_pgid, ...)
    same_pgid_proc = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(30)"],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        assert os.getpgid(same_pgid_proc.pid) == own_pgid
        _signal_proc_group(same_pgid_proc, signal.SIGTERM)
        rc = same_pgid_proc.wait(timeout=5.0)
        assert rc == -signal.SIGTERM
        assert killpg_calls == []
    finally:
        if same_pgid_proc.poll() is None:
            same_pgid_proc.kill()
            same_pgid_proc.wait(timeout=5.0)

    # Already-exited child is a clean no-op
    _signal_proc_group(same_pgid_proc, signal.SIGTERM)
    assert killpg_calls == []

    # 2. Child in its own session -> signals via os.killpg(child_pgid, sig)
    own_session_proc = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(30)"],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    try:
        child_pgid = os.getpgid(own_session_proc.pid)
        assert child_pgid != own_pgid
        _signal_proc_group(own_session_proc, signal.SIGTERM)
        rc2 = own_session_proc.wait(timeout=5.0)
        assert rc2 == -signal.SIGTERM
        assert killpg_calls == [(child_pgid, signal.SIGTERM)]
    finally:
        if own_session_proc.poll() is None:
            own_session_proc.kill()
            own_session_proc.wait(timeout=5.0)


def test_local_gpu_offline_egress_isolation_and_explicit_allowlist(
    sandbox_tmp_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """N-H1: offline non-eval jobs skip default egress_sock; explicit passes; eval strips."""
    monkeypatch.setenv(WEAVE_LOCAL_GPUS_ENV, "0:L4:24576")
    recorded_specs: list[SandboxSpec] = []

    class _SpySandbox:
        name = "bwrap"

        def is_available(self) -> bool:
            return True

        def build_argv(self, spec: SandboxSpec) -> list[str]:
            return [sys.executable, "-c", "pass"]

        def popen(
            self,
            spec: SandboxSpec,
            *,
            stdin: int | None = subprocess.PIPE,
            stdout: int | None = subprocess.PIPE,
            stderr: int | None = subprocess.PIPE,
        ) -> subprocess.Popen[bytes]:
            recorded_specs.append(spec)
            return subprocess.Popen(
                [sys.executable, "-c", "pass"],
                stdin=stdin,
                stdout=stdout,
                stderr=stderr,
                start_new_session=True,
            )

    fake_egress = sandbox_tmp_dir / "egress.sock"
    fake_egress.write_text("", encoding="utf-8")
    conn = LocalMultiGpuConnector(
        _SpySandbox(),  # type: ignore[arg-type]
        state_root=sandbox_tmp_dir / "nh1_state",
        egress_sock=fake_egress,
    )
    handle = conn.provision(ResourceSpec(backend="local_gpu", gpu="L4"), lease_id="nh1-lease")
    try:
        # 1. Offline non-eval job (network_none=True, egress_sock=None) must NOT inherit egress_sock
        ref_offline = conn.submit(
            handle,
            JobSpec(
                job_id="nh1-offline",
                cmd=["python3", "train.py"],
                cwd="/workspace",
                network_none=True,
                egress_sock=None,
            ),
        )
        assert _wait_for_job(conn, ref_offline).state == JobState.SUCCEEDED
        assert recorded_specs[-1].network_none is True
        assert recorded_specs[-1].egress_sock is None

        # 2. Allowlisted non-eval training with explicit job.egress_sock forwards it
        ref_allow = conn.submit(
            handle,
            JobSpec(
                job_id="nh1-allowlist",
                cmd=["python3", "train.py"],
                cwd="/workspace",
                network_none=True,
                egress_sock=fake_egress,
            ),
        )
        assert _wait_for_job(conn, ref_allow).state == JobState.SUCCEEDED
        assert recorded_specs[-1].network_none is True
        assert recorded_specs[-1].egress_sock == fake_egress

        # 3. Non-eval job with network_none=False inherits connector default egress_sock
        ref_online = conn.submit(
            handle,
            JobSpec(
                job_id="nh1-online",
                cmd=["python3", "train.py"],
                cwd="/workspace",
                network_none=False,
                egress_sock=None,
            ),
        )
        assert _wait_for_job(conn, ref_online).state == JobState.SUCCEEDED
        assert recorded_specs[-1].network_none is False
        assert recorded_specs[-1].egress_sock == fake_egress

        # 4. Blinded eval ALWAYS strips egress_sock and forces network_none=True
        eval_dir = conn.prepare_isolated_eval_dir(handle, eval_id=42)
        code_dir = Path(eval_dir) / "code"
        code_dir.mkdir(parents=True, exist_ok=True)
        ref_eval = conn.submit(
            handle,
            JobSpec(
                job_id="nh1-eval",
                cmd=["python3", "predict.py"],
                cwd=str(code_dir),
                network_none=True,
                egress_sock=fake_egress,
            ),
        )
        assert _wait_for_job(conn, ref_eval).state == JobState.SUCCEEDED
        assert recorded_specs[-1].network_none is True
        assert recorded_specs[-1].egress_sock is None
    finally:
        conn.terminate(handle)


def test_local_gpu_apptainer_static_scratch_allocates_distinct_per_job_dirs(
    sandbox_tmp_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """N-H3: Apptainer static scratch_dir allocates distinct 0o700 per-job dirs safely."""
    monkeypatch.setenv(WEAVE_LOCAL_GPUS_ENV, "0:L4:24576")
    recorded_specs: list[SandboxSpec] = []

    class _MockApptainerSandbox:
        @property
        def name(self) -> str:
            return "apptainer"

        def is_available(self) -> bool:
            return True

        def build_argv(self, spec: SandboxSpec) -> list[str]:
            return list(spec.cmd)

        def run(
            self,
            spec: SandboxSpec,
            *,
            timeout_s: float | None = None,
            stdin: bytes | None = None,
        ) -> SandboxResult:
            return SandboxResult(returncode=0, stdout=b"", stderr=b"", argv=list(spec.cmd))

        def popen(
            self,
            spec: SandboxSpec,
            *,
            stdin: int | None = subprocess.PIPE,
            stdout: int | None = subprocess.PIPE,
            stderr: int | None = subprocess.PIPE,
        ) -> subprocess.Popen[bytes]:
            recorded_specs.append(spec)
            return subprocess.Popen(
                [sys.executable, "-c", "pass"],
                stdin=stdin,
                stdout=stdout,
                stderr=stderr,
                start_new_session=True,
            )

    static_scratch = sandbox_tmp_dir / "shared_apptainer_scratch"
    conn = LocalMultiGpuConnector(
        _MockApptainerSandbox(),
        state_root=sandbox_tmp_dir / "nh3_state",
        scratch_dir=static_scratch,
    )
    handle = conn.provision(ResourceSpec(backend="local_gpu", gpu="L4"), lease_id="nh3-lease")
    try:
        ref_1 = conn.submit(
            handle,
            JobSpec(job_id="nh3-job-1", cmd=["python3", "eval.py"], cwd="/workspace"),
        )
        assert _wait_for_job(conn, ref_1).state == JobState.SUCCEEDED
        scratch_1 = recorded_specs[-1].scratch_dir
        assert scratch_1 is not None
        assert scratch_1 != static_scratch.resolve()
        assert scratch_1 == (static_scratch / "nh3-lease" / "nh3-job-1").resolve()
        assert scratch_1.is_dir()
        assert stat.S_IMODE(scratch_1.stat().st_mode) == 0o700

        # A sibling job's internal scratch symlink must NOT interfere with submitting job 2.
        (scratch_1 / "worker_link").symlink_to(sandbox_tmp_dir)

        ref_2 = conn.submit(
            handle,
            JobSpec(job_id="nh3-job-2", cmd=["python3", "eval.py"], cwd="/workspace"),
        )
        assert _wait_for_job(conn, ref_2).state == JobState.SUCCEEDED
        scratch_2 = recorded_specs[-1].scratch_dir
        assert scratch_2 is not None
        assert scratch_2 != static_scratch.resolve()
        assert scratch_2 != scratch_1
        assert scratch_2 == (static_scratch / "nh3-lease" / "nh3-job-2").resolve()
        assert scratch_2.is_dir()
        assert stat.S_IMODE(scratch_2.stat().st_mode) == 0o700

        # Pre-planted symlink at the target per-job scratch subdir is rejected fail-closed.
        decoy = sandbox_tmp_dir / "decoy_scratch"
        decoy.mkdir()
        (static_scratch / "nh3-lease" / "nh3-job-sym").symlink_to(decoy)
        with pytest.raises(SymlinkViolationError):
            conn.submit(
                handle,
                JobSpec(job_id="nh3-job-sym", cmd=["python3", "eval.py"], cwd="/workspace"),
            )
    finally:
        conn.terminate(handle)

    # Host /tmp static scratch_dir is rejected fail-closed.
    conn_tmp = LocalMultiGpuConnector(
        _MockApptainerSandbox(),
        state_root=sandbox_tmp_dir / "nh3_tmp_state",
        scratch_dir=Path("/tmp/weave_forbidden_apptainer_scratch"),
    )
    h_tmp = conn_tmp.provision(
        ResourceSpec(backend="local_gpu", gpu="L4"), lease_id="nh3-tmp-lease"
    )
    try:
        with pytest.raises(SandboxMountError):
            conn_tmp.submit(
                h_tmp,
                JobSpec(job_id="nh3-tmp-job", cmd=["python3", "eval.py"], cwd="/workspace"),
            )
    finally:
        conn_tmp.terminate(h_tmp)

    # Symlinked static scratch_dir root is rejected fail-closed.
    real_root = sandbox_tmp_dir / "real_scratch_root"
    real_root.mkdir()
    sym_root = sandbox_tmp_dir / "sym_scratch_root"
    sym_root.symlink_to(real_root)
    conn_sym = LocalMultiGpuConnector(
        _MockApptainerSandbox(),
        state_root=sandbox_tmp_dir / "nh3_sym_state",
        scratch_dir=sym_root,
    )
    h_sym = conn_sym.provision(
        ResourceSpec(backend="local_gpu", gpu="L4"), lease_id="nh3-sym-lease"
    )
    try:
        with pytest.raises(SymlinkViolationError):
            conn_sym.submit(
                h_sym,
                JobSpec(job_id="nh3-sym-job", cmd=["python3", "eval.py"], cwd="/workspace"),
            )
    finally:
        conn_sym.terminate(h_sym)


def test_daemon_local_gpu_exec_leaves_scratch_dir_none_for_per_job_apptainer_dirs(
    sandbox_tmp_dir: Path,
) -> None:
    """Audit P3-L1: LabDaemon local_gpu exec passes scratch_dir=None for per-job Apptainer -W."""
    from unittest.mock import MagicMock

    from weave.connectors.base import WorkerHandle
    from weave.lab.engine import LabDaemon
    from weave.paths import LabPaths
    from weave.types import CampaignPolicy, EgressProfile

    paths = LabPaths.for_lab("p3l1-lab", weave_home=sandbox_tmp_dir / ".weave")
    paths.worktree_dir.mkdir(parents=True, exist_ok=True)
    pub_dir = paths.lab_home / "public"
    pub_dir.mkdir(parents=True, exist_ok=True)
    (pub_dir / "train.parquet").write_bytes(b"stub")

    daemon = LabDaemon(paths, sandbox=BwrapSandbox(use_cgroups=False))
    daemon._policy = CampaignPolicy(
        lab_id="p3l1-lab",
        allowed_backends=["local", "local_gpu"],
        allowed_gpus=["L4"],
        egress_profile=EgressProfile.OFFLINE,
    )
    daemon._lease_manager = MagicMock()

    connector = MagicMock()
    handle = WorkerHandle(
        lease_id="lease-p3l1",
        backend="local_gpu",
        worker_ref="local_gpu:0",
        gpu_shape="L4",
        work_dir="/workspace",
    )
    spec = daemon._build_exec_job_spec(
        job_id="job-detach-1",
        cmd=["python3", "train.py"],
        params={},
        backend="local_gpu",
        detach=True,
        connector=connector,
        handle=handle,
        prepared=None,
        resolved_uploads=[],
        remote_ckpt_dir=None,
        worktree_dir=paths.worktree_dir,
        branch_id="b1",
    )
    assert spec.scratch_dir is None
    assert spec.network_none is True
    assert spec.egress_sock is None
