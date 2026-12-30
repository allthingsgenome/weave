"""Comprehensive unit tests for Weave v0.3.0 native SlurmConnector."""

from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from weave.connectors.base import (
    CapacityUnavailableError,
    ComputeConnector,
    ConnectorAuthError,
    ConnectorCancelledError,
    ConnectorPolicyError,
    InvalidSkuError,
    JobSpec,
    JobState,
    is_fail_fast_connector_error,
    is_transient_capacity_error,
    resolve_connector_docs_path,
    resolve_connector_gpu_catalog,
)
from weave.connectors.slurm import (
    SlurmConfig,
    SlurmConnector,
    parse_slurm_gpu_shape,
    resolve_slurm_gres,
)
from weave.lab.grader import RemoteEvalConnector
from weave.paths import PathContainmentError, SymlinkViolationError
from weave.sandbox.base import MountSpec, SandboxMountError
from weave.types import CampaignPolicy, ResourceSpec, resolve_gpu_pool_for_min_vram


class _MockSlurmBin:
    """Realistic executable Python shims for sinfo/sbatch/squeue/sacct/scancel/apptainer."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.bin_dir = root / "slurm_bin"
        self.bin_dir.mkdir(parents=True, exist_ok=True)
        self.state_file = root / "slurm_mock_state.json"
        self.calls_file = root / "slurm_mock_calls.jsonl"
        self.state: dict[str, Any] = {
            "sinfo_rc": 0,
            "sinfo_stdout": (
                "gpu-h100*|up|4|idle|gpu:h100:8(S:0-1)\n"
                "gpu-a100|up|2|mix|gpu:a100:4\n"
                "cpu|up|8|idle|(null)\n"
            ),
            "sinfo_stderr": "",
            "sbatch_responses": [],
            "sbatch_next_id": 10001,
            "squeue_map": {},
            "squeue_rc": 0,
            "sacct_map": {},
            "sacct_rc": 0,
            "sacct_stderr": "",
            "scancel_rc": 0,
        }
        self.save_state()
        self._install_shims()

    def save_state(self) -> None:
        self.state_file.write_text(json.dumps(self.state), encoding="utf-8")

    def read_calls(self, tool: str | None = None) -> list[dict[str, Any]]:
        if not self.calls_file.is_file():
            return []
        rows: list[dict[str, Any]] = []
        for line in self.calls_file.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            item = json.loads(line)
            if tool is None or item.get("tool") == tool:
                rows.append(item)
        return rows

    def remove_bin(self, name: str) -> None:
        (self.bin_dir / name).unlink(missing_ok=True)

    def _write_shim(self, name: str, body: str) -> Path:
        script = self.bin_dir / name
        content = f"#!{sys.executable}\n{body}\n"
        script.write_text(content, encoding="utf-8")
        script.chmod(0o755)
        return script

    def _install_shims(self) -> None:
        sf = str(self.state_file)
        cf = str(self.calls_file)

        self._write_shim(
            "sinfo",
            f"""
import json, sys
from pathlib import Path
st = json.loads(Path({sf!r}).read_text(encoding="utf-8"))
with Path({cf!r}).open("a", encoding="utf-8") as fh:
    fh.write(json.dumps({{"tool": "sinfo", "argv": sys.argv[1:]}}) + "\\n")
sys.stdout.write(st.get("sinfo_stdout", ""))
sys.stderr.write(st.get("sinfo_stderr", ""))
raise SystemExit(int(st.get("sinfo_rc", 0)))
""".strip(),
        )

        self._write_shim(
            "sbatch",
            f"""
import json, sys
from pathlib import Path
sf = Path({sf!r})
st = json.loads(sf.read_text(encoding="utf-8"))
argv = sys.argv[1:]
with Path({cf!r}).open("a", encoding="utf-8") as fh:
    fh.write(json.dumps({{"tool": "sbatch", "argv": argv}}) + "\\n")
resps = st.get("sbatch_responses", [])
if resps:
    item = resps.pop(0)
    st["sbatch_responses"] = resps
    sf.write_text(json.dumps(st), encoding="utf-8")
    sys.stdout.write(item.get("stdout", ""))
    sys.stderr.write(item.get("stderr", ""))
    raise SystemExit(int(item.get("rc", 0)))
jid = int(st.get("sbatch_next_id", 10001))
st["sbatch_next_id"] = jid + 1
sf.write_text(json.dumps(st), encoding="utf-8")
sys.stdout.write(f"{{jid}};hpc-cluster\\n")
raise SystemExit(0)
""".strip(),
        )

        self._write_shim(
            "squeue",
            f"""
import json, sys
from pathlib import Path
st = json.loads(Path({sf!r}).read_text(encoding="utf-8"))
argv = sys.argv[1:]
with Path({cf!r}).open("a", encoding="utf-8") as fh:
    fh.write(json.dumps({{"tool": "squeue", "argv": argv}}) + "\\n")
jid = ""
for i, tok in enumerate(argv):
    if tok == "-j" and i + 1 < len(argv):
        jid = argv[i + 1]
rc = int(st.get("squeue_rc", 0))
if rc != 0:
    sys.stderr.write("slurm_load_jobs error: Invalid job id specified\\n")
    raise SystemExit(rc)
line = st.get("squeue_map", {{}}).get(jid, "")
if line:
    sys.stdout.write(line + "\\n")
raise SystemExit(0)
""".strip(),
        )

        self._write_shim(
            "sacct",
            f"""
import json, sys
from pathlib import Path
st = json.loads(Path({sf!r}).read_text(encoding="utf-8"))
argv = sys.argv[1:]
with Path({cf!r}).open("a", encoding="utf-8") as fh:
    fh.write(json.dumps({{"tool": "sacct", "argv": argv}}) + "\\n")
rc = int(st.get("sacct_rc", 0))
if rc != 0:
    sys.stderr.write(st.get("sacct_stderr", "Slurm accounting storage is disabled\\n"))
    raise SystemExit(rc)
jid = ""
for i, tok in enumerate(argv):
    if tok == "-j" and i + 1 < len(argv):
        jid = argv[i + 1]
line = st.get("sacct_map", {{}}).get(jid, "")
if line:
    sys.stdout.write(line + "\\n")
raise SystemExit(0)
""".strip(),
        )

        self._write_shim(
            "scancel",
            f"""
import json, sys
from pathlib import Path
st = json.loads(Path({sf!r}).read_text(encoding="utf-8"))
with Path({cf!r}).open("a", encoding="utf-8") as fh:
    fh.write(json.dumps({{"tool": "scancel", "argv": sys.argv[1:]}}) + "\\n")
raise SystemExit(int(st.get("scancel_rc", 0)))
""".strip(),
        )


def test_protocol_conformance_docs_and_gpu_catalog(tmp_path: Path) -> None:
    """SlurmConnector satisfies ComputeConnector/RemoteEvalConnector, docs_path, and gpu_catalog."""
    mock = _MockSlurmBin(tmp_path)
    cfg = SlurmConfig(
        work_root=tmp_path / "slurm_runs",
        bin_dir=mock.bin_dir,
        gres_map={"3xH100": "gpu:h100:3"},
    )
    conn = SlurmConnector(cfg)

    assert isinstance(conn, ComputeConnector)
    assert isinstance(conn, RemoteEvalConnector)
    assert conn.name == "slurm"
    assert SlurmConnector.supports_parallel_replay is True
    assert conn.supports_parallel_replay is True

    docs = resolve_connector_docs_path(conn)
    assert docs is not None
    assert docs.name == "slurm.md"
    assert docs.is_file()
    docs_text = docs.read_text(encoding="utf-8")
    assert "WEAVE_SLURM_PARTITIONS" in docs_text
    assert "--backend slurm" in docs_text

    cat = resolve_connector_gpu_catalog(conn)
    assert cat is not None
    assert "H100" in cat and cat["H100"].vram_gb == 80.0
    assert "2XH100" in cat and cat["2XH100"].vram_gb == 160.0
    assert "3XH100" in cat and cat["3XH100"].vram_gb == 240.0

    pool = resolve_gpu_pool_for_min_vram(
        80.0,
        "slurm",
        ["L40S", "A100-80GB", "H100", "2xH100"],
        allow_high_burn=True,
        extra_catalog=cat,
    )
    assert pool == ["A100-80GB", "H100", "2XH100"]

    low_burn_pool = resolve_gpu_pool_for_min_vram(
        48.0,
        "slurm",
        ["L40S", "A100-80GB", "H100"],
        allow_high_burn=False,
        extra_catalog=cat,
    )
    assert low_burn_pool == ["L40S", "A100-80GB"]


def test_slurm_config_env_policy_and_injection_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """SlurmConfig loads from env/policy and rejects all token/path/sbatch injections."""
    sif_file = tmp_path / "container.sif"
    sif_file.write_bytes(b"fake-sif")
    work_root = tmp_path / "work_root"

    monkeypatch.setenv("WEAVE_SLURM_PARTITIONS", "gpu-h100, gpu-a100, gpu")
    monkeypatch.setenv("WEAVE_SLURM_QOS", "high,normal")
    monkeypatch.setenv("WEAVE_SLURM_ACCOUNT", "bio_lab")
    monkeypatch.setenv("WEAVE_SLURM_TIME_LIMIT", "1-12:00:00")
    monkeypatch.setenv("WEAVE_SLURM_CPUS_PER_TASK", "16")
    monkeypatch.setenv("WEAVE_SLURM_MEM", "64g")
    monkeypatch.setenv("WEAVE_SLURM_WORK_ROOT", str(work_root))
    monkeypatch.setenv("WEAVE_SLURM_SIF", str(sif_file))
    monkeypatch.setenv("WEAVE_SLURM_GRES_MAP", "H100=gpu:h100:1,2xH100=gpu:h100:2")
    monkeypatch.setenv("WEAVE_SLURM_REQUEUE", "false")
    monkeypatch.setenv("WEAVE_SLURM_EXTRA_ARGS", "--constraint=nvlink --exclusive --nodes 1")

    policy = CampaignPolicy(
        lab_id="lab-slurm",
        allowed_backends=["slurm"],
        checkpoint_sync_interval_s=120,
        checkpoint_mirror_keep_last=3,
    )
    conn = SlurmConnector.from_policy(policy)
    cfg = conn.config
    assert cfg.partitions == ("gpu-h100", "gpu-a100", "gpu")
    assert cfg.qos_list == ("high", "normal")
    assert cfg.account == "bio_lab"
    assert cfg.time_limit == "1-12:00:00"
    assert cfg.cpus_per_task == 16
    assert cfg.mem == "64G"
    assert cfg.work_root == work_root.resolve()
    assert cfg.sif_path == sif_file.resolve()
    assert cfg.gres_map == {"H100": "gpu:h100:1", "2XH100": "gpu:h100:2"}
    assert cfg.requeue_on_preempt is False
    assert cfg.extra_sbatch_args == ("--constraint=nvlink", "--exclusive", "--nodes", "1")
    assert cfg.checkpoint_sync_interval_s == 120.0
    assert cfg.checkpoint_mirror_keep_last == 3

    # JSON WEAVE_SLURM_GRES_MAP + WEAVE_SANDBOX_SIF fallback.
    monkeypatch.delenv("WEAVE_SLURM_SIF", raising=False)
    monkeypatch.setenv("WEAVE_SANDBOX_SIF", str(sif_file))
    monkeypatch.setenv(
        "WEAVE_SLURM_GRES_MAP",
        json.dumps({"H100": "gpu:h100_sxm:1", "H100:2": "gpu:h100_sxm:2"}),
    )
    monkeypatch.setenv("WEAVE_SLURM_REQUEUE", "1")
    cfg2 = SlurmConfig.from_env()
    assert cfg2.sif_path == sif_file.resolve()
    assert cfg2.gres_map == {"H100": "gpu:h100_sxm:1", "H100:2": "gpu:h100_sxm:2"}
    assert cfg2.requeue_on_preempt is True

    # Invalid Slurm tokens rejected.
    for bad_part in ("-evil", "gpu;id", "gpu name", "gpu$(id)", ""):
        with pytest.raises(ValueError, match="partition"):
            SlurmConfig(partitions=(bad_part,), work_root=work_root)

    for bad_qos in ("-high", "qos|cat", "qos`id`"):
        with pytest.raises(ValueError, match="qos"):
            SlurmConfig(qos_list=(bad_qos,), work_root=work_root)

    for bad_acct in ("-acct", "acct;rm", "acct name"):
        with pytest.raises(ValueError, match="account"):
            SlurmConfig(account=bad_acct, work_root=work_root)

    for bad_time in ("00:00:00", "0", "4h", "04:00:00;id", "01:65:00", "1-25:00:00"):
        with pytest.raises(ValueError, match="time_limit"):
            SlurmConfig(time_limit=bad_time, work_root=work_root)

    for bad_mem in ("0G", "-32G", "32GB", "32G;id", "32 G"):
        with pytest.raises(ValueError, match="mem"):
            SlurmConfig(mem=bad_mem, work_root=work_root)

    bad_cpus_cases: list[Any] = [0, -4, True]
    for bad_cpus in bad_cpus_cases:
        with pytest.raises(ValueError, match="cpus_per_task"):
            SlurmConfig(cpus_per_task=bad_cpus, work_root=work_root)

    with pytest.raises(ValueError, match="GRES"):
        SlurmConfig(gres_map={"H100": "gpu:h100:1;id"}, work_root=work_root)

    # Dangerous extra_sbatch_args rejected.
    for bad_args in (
        ("--wrap=id",),
        ("--wrap", "id"),
        ("--output=/tmp/out",),
        ("--output", "/tmp/out"),
        ("-o", "/tmp/out"),
        ("-o/tmp/out",),
        ("--error=/tmp/err",),
        ("--error", "/tmp/err"),
        ("-e", "/tmp/err"),
        ("-e/tmp/err",),
        ("--constraint=a;rm",),
        ("--constraint=$(id)",),
        ("--constraint=a|b",),
        ("--constraint=a&b",),
        ("--constraint=a b",),
        ("--constraint=a\n--wrap=id",),
        ("--constraint=a\x00b",),
        ("positional_script.sh",),
        ("--",),
    ):
        with pytest.raises(ValueError):
            SlurmConfig(extra_sbatch_args=bad_args, work_root=work_root)

    # work_root / sif_path reject NUL, .. traversal, and symlinks.
    with pytest.raises(PathContainmentError):
        SlurmConfig(work_root=Path("/tmp/a\x00b"))
    with pytest.raises(PathContainmentError):
        SlurmConfig(work_root=tmp_path / "sub" / ".." / "escape")

    sym_root = tmp_path / "sym_work_root"
    real_root = tmp_path / "real_work_root"
    real_root.mkdir()
    sym_root.symlink_to(real_root)
    with pytest.raises(SymlinkViolationError):
        SlurmConfig(work_root=sym_root)
    with pytest.raises(SymlinkViolationError):
        SlurmConfig(work_root=sym_root / "nested")

    sym_sif = tmp_path / "sym.sif"
    sym_sif.symlink_to(sif_file)
    with pytest.raises(SymlinkViolationError):
        SlurmConfig(work_root=work_root, sif_path=sym_sif)


def test_probe_multi_gpu_gres_and_cpu_only(tmp_path: Path) -> None:
    """probe() checks binaries + sinfo for single-GPU, multi-GPU (2xH100/H100:2), and CPU-only."""
    mock = _MockSlurmBin(tmp_path)
    cfg = SlurmConfig(
        partitions=("gpu-h100", "gpu-a100", "cpu"),
        work_root=tmp_path / "runs",
        bin_dir=mock.bin_dir,
        gres_map={"2xH100": "gpu:h100:2"},
    )
    conn = SlurmConnector(cfg)

    # Multi-GPU parsing & resolution equivalence.
    assert parse_slurm_gpu_shape("2xH100") == ("H100", 2)
    assert parse_slurm_gpu_shape("H100:2") == ("H100", 2)
    assert resolve_slurm_gres("H100", cfg.gres_map) == "gpu:h100:1"
    assert resolve_slurm_gres("2xH100", cfg.gres_map) == "gpu:h100:2"
    assert resolve_slurm_gres("H100:2", cfg.gres_map) == "gpu:h100:2"
    assert resolve_slurm_gres("4xA100", cfg.gres_map) == "gpu:a100:4"
    assert resolve_slurm_gres(None, cfg.gres_map) is None

    with pytest.raises(InvalidSkuError):
        parse_slurm_gpu_shape("H100;rm")

    # Single GPU, multi-GPU (both notations), and CPU-only probes succeed.
    q_h100 = conn.probe(ResourceSpec(backend="slurm", gpu="H100"))
    assert q_h100.available is True
    assert q_h100.metadata["gres"] == "gpu:h100:1"
    assert q_h100.metadata["partitions"] == ["gpu-h100"]

    q_2xh100 = conn.probe(ResourceSpec(backend="slurm", gpu="2xH100"))
    assert q_2xh100.available is True
    assert q_2xh100.metadata["gres"] == "gpu:h100:2"

    q_h100_colon = conn.probe(ResourceSpec(backend="slurm", gpu="H100:2"))
    assert q_h100_colon.available is True
    assert q_h100_colon.metadata["gres"] == "gpu:h100:2"

    q_cpu = conn.probe(ResourceSpec(backend="slurm", gpu=None))
    assert q_cpu.available is True
    assert q_cpu.gpu_shape is None
    assert q_cpu.metadata["gres"] is None

    # Requesting 16xH100 exceeds node's gpu:h100:8 -> unavailable.
    q_too_many = conn.probe(ResourceSpec(backend="slurm", gpu="16xH100"))
    assert q_too_many.available is False
    assert "gpu:h100:16" in q_too_many.reason

    # Requesting unavailable GPU type -> unavailable.
    q_b200 = conn.probe(ResourceSpec(backend="slurm", gpu="B200"))
    assert q_b200.available is False

    # Wrong backend -> unavailable.
    q_wrong = conn.probe(ResourceSpec(backend="colab", gpu="H100"))
    assert q_wrong.available is False

    # Missing required binary -> unavailable.
    mock.remove_bin("sbatch")
    q_nobin = conn.probe(ResourceSpec(backend="slurm", gpu="H100"))
    assert q_nobin.available is False
    assert "sbatch" in q_nobin.reason


def test_submit_multi_partition_and_qos_fallback_and_capacity_exhaustion(tmp_path: Path) -> None:
    """submit() falls back across (partition, qos) pairs before raising CapacityUnavailable."""
    mock = _MockSlurmBin(tmp_path)
    cfg = SlurmConfig(
        partitions=("gpu-h100", "gpu-a100"),
        qos_list=("high", "normal"),
        account="genomics",
        time_limit="02:30:00",
        cpus_per_task=12,
        mem="48G",
        work_root=tmp_path / "runs",
        bin_dir=mock.bin_dir,
        requeue_on_preempt=True,
        extra_sbatch_args=("--constraint=nvlink",),
    )
    conn = SlurmConnector(cfg)
    handle = conn.provision(ResourceSpec(backend="slurm", gpu="2xH100"), lease_id="lease-fb")

    # First 3 (partition, qos) pairs fail with transient/QoS/partition errors; 4th succeeds.
    mock.state["sbatch_responses"] = [
        {"rc": 1, "stderr": "sbatch: error: QOSMaxJobsPerUserLimit\n"},
        {"rc": 1, "stderr": "sbatch: error: Invalid qos specification\n"},
        {
            "rc": 1,
            "stderr": (
                "sbatch: error: Batch job submission failed: "
                "Requested node configuration is not available\n"
            ),
        },
        {"rc": 0, "stdout": "424242;cluster1\n"},
    ]
    mock.save_state()

    ref = conn.submit(handle, JobSpec(job_id="job-fb-1", cmd=["python3", "train.py"]))
    assert ref.metadata["slurm_job_id"] == "424242"
    assert ref.metadata["partition"] == "gpu-a100"
    assert ref.metadata["qos"] == "normal"
    assert ref.metadata["gres"] == "gpu:h100:2"

    sbatch_calls = mock.read_calls("sbatch")
    assert len(sbatch_calls) == 4
    tried = [
        (
            next(a.split("=", 1)[1] for a in c["argv"] if a.startswith("--partition=")),
            next(a.split("=", 1)[1] for a in c["argv"] if a.startswith("--qos=")),
        )
        for c in sbatch_calls
    ]
    assert tried == [
        ("gpu-h100", "high"),
        ("gpu-h100", "normal"),
        ("gpu-a100", "high"),
        ("gpu-a100", "normal"),
    ]
    last_argv = sbatch_calls[-1]["argv"]
    assert "--parsable" in last_argv
    assert "--requeue" in last_argv
    assert "--gres=gpu:h100:2" in last_argv
    assert "--account=genomics" in last_argv
    assert "--time=02:30:00" in last_argv
    assert "--cpus-per-task=12" in last_argv
    assert "--mem=48G" in last_argv
    assert "--constraint=nvlink" in last_argv
    assert any(a.startswith("--output=") for a in last_argv)
    assert any(a.startswith("--error=") for a in last_argv)

    # All 4 pairs fail -> raises retryable CapacityUnavailableError.
    mock.state["sbatch_responses"] = [
        {"rc": 1, "stderr": "sbatch: error: QOSMaxJobsPerUserLimit\n"},
        {"rc": 1, "stderr": "sbatch: error: QOSMaxJobsPerUserLimit\n"},
        {"rc": 1, "stderr": "sbatch: error: Batch job submission failed: Unable to allocate\n"},
        {"rc": 1, "stderr": "sbatch: error: Invalid partition name specified\n"},
    ]
    mock.save_state()

    with pytest.raises(CapacityUnavailableError) as exc_info:
        conn.submit(handle, JobSpec(job_id="job-fb-exhaust", cmd=["python3", "train.py"]))
    assert exc_info.value.retryable is True
    assert is_fail_fast_connector_error(exc_info.value) is False
    assert is_transient_capacity_error(exc_info.value) is True

    # Auth failure fails fast without exhausting remaining pairs.
    before_count = len(mock.read_calls("sbatch"))
    mock.state["sbatch_responses"] = [
        {"rc": 1, "stderr": "sbatch: error: Munge decode failed: Permission denied\n"},
        {"rc": 0, "stdout": "99999\n"},
    ]
    mock.save_state()
    with pytest.raises(ConnectorAuthError) as auth_exc:
        conn.submit(handle, JobSpec(job_id="job-fb-auth", cmd=["python3", "train.py"]))
    assert is_fail_fast_connector_error(auth_exc.value) is True
    assert len(mock.read_calls("sbatch")) == before_count + 1


def test_apptainer_wrapping_env_scrubbing_and_direct_execution(
    tmp_path: Path, sandbox_tmp_dir: Path
) -> None:
    """run.sh scrubs WEAVE_* secrets, wraps Apptainer --nv --cleanenv --bind, writes .exitcode."""
    mock = _MockSlurmBin(tmp_path)
    sif_file = tmp_path / "ml.sif"
    sif_file.write_bytes(b"fake-sif-image")
    ro_data = sandbox_tmp_dir / "ro_data"
    ro_data.mkdir()

    # Install mock apptainer shim that records its argv + env and runs the payload command.
    apptainer_capture = tmp_path / "apptainer_capture.json"
    mock._write_shim(
        "apptainer",
        f"""
import json, os, sys
from pathlib import Path
Path({str(apptainer_capture)!r}).write_text(
    json.dumps({{"argv": sys.argv[1:], "env": dict(os.environ)}}),
    encoding="utf-8",
)
raise SystemExit(int(os.environ.get("MOCK_APPTAINER_RC", "0")))
""".strip(),
    )

    cfg = SlurmConfig(
        work_root=tmp_path / "runs",
        bin_dir=mock.bin_dir,
        sif_path=sif_file,
        requeue_on_preempt=False,
    )
    conn = SlurmConnector(cfg)
    handle = conn.provision(ResourceSpec(backend="slurm", gpu="H100"), lease_id="lease-sif")

    # Lease dirs must be 0o700.
    lease_dir = Path(handle.metadata["lease_dir"])
    for d in (
        lease_dir,
        lease_dir / "workspace",
        lease_dir / "logs",
        lease_dir / "jobs",
        lease_dir / "eval_runs",
    ):
        assert stat.S_IMODE(d.stat().st_mode) == 0o700

    ref = conn.submit(
        handle,
        JobSpec(
            job_id="job-sif-1",
            cmd=["python3", "train.py", "--note", "hello $USER; id"],
            env={
                "SAFE_PARAM": "val'with\"quotes $(id); rm -rf /",
                "WEAVE_LAB_ID": "lab-123",
                "WEAVE_BROKER_TOKEN": "must-not-forward",
            },
            mounts=[MountSpec(host_path=ro_data, container_path="/data", read_only=True)],
        ),
    )

    # requeue_on_preempt=False omits --requeue.
    sbatch_argv = mock.read_calls("sbatch")[-1]["argv"]
    assert "--requeue" not in sbatch_argv

    script_path = Path(ref.metadata["script_path"])
    assert stat.S_IMODE(script_path.stat().st_mode) == 0o700
    script_text = script_path.read_text(encoding="utf-8")
    assert "exec --nv --cleanenv" in script_text
    assert f"--bind {lease_dir / 'workspace'}:/workspace:rw" in script_text
    assert f"--bind {ro_data}:/data:ro" in script_text
    assert "WEAVE_BROKER_TOKEN" not in script_text

    # Execute run.sh in a dirty environment containing WEAVE_* secrets -> verify scrubbing!
    dirty_env = dict(os.environ)
    dirty_env["WEAVE_BROKER_TOKEN"] = "super-secret-token"
    dirty_env["WEAVE_SLURM_ACCOUNT"] = "secret-acct"
    dirty_env["APPTAINERENV_WEAVE_SECRET"] = "secret-apptainer-leak"
    dirty_env["MOCK_APPTAINER_RC"] = "0"

    proc = subprocess.run(
        ["bash", str(script_path)],
        env=dirty_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    captured = json.loads(apptainer_capture.read_text(encoding="utf-8"))
    assert captured["argv"][:3] == ["exec", "--nv", "--cleanenv"]
    assert str(sif_file) in captured["argv"]
    assert captured["argv"][-4:] == ["python3", "train.py", "--note", "hello $USER; id"]
    cap_env = captured["env"]
    assert "WEAVE_BROKER_TOKEN" not in cap_env
    assert "WEAVE_SLURM_ACCOUNT" not in cap_env
    assert "APPTAINERENV_WEAVE_SECRET" not in cap_env
    assert "APPTAINERENV_WEAVE_BROKER_TOKEN" not in cap_env
    assert cap_env["APPTAINERENV_SAFE_PARAM"] == "val'with\"quotes $(id); rm -rf /"
    assert cap_env["APPTAINERENV_WEAVE_LAB_ID"] == "lab-123"
    assert Path(ref.metadata["exitcode_path"]).read_text(encoding="utf-8").strip() == "0"

    # Non-zero exit code is also atomically captured in .exitcode.
    dirty_env["MOCK_APPTAINER_RC"] = "37"
    proc_fail = subprocess.run(
        ["bash", str(script_path)], env=dirty_env, capture_output=True, text=True, check=False
    )
    assert proc_fail.returncode == 37
    assert Path(ref.metadata["exitcode_path"]).read_text(encoding="utf-8").strip() == "37"

    # Direct isolated execution (no sif_path, CPU-only -> no --gres).
    direct_conn = SlurmConnector(
        SlurmConfig(work_root=tmp_path / "runs_direct", bin_dir=mock.bin_dir)
    )
    cpu_handle = direct_conn.provision(
        ResourceSpec(backend="slurm", gpu=None), lease_id="lease-cpu"
    )
    direct_out = tmp_path / "direct_env_dump.json"
    direct_ref = direct_conn.submit(
        cpu_handle,
        JobSpec(
            job_id="job-direct-1",
            cmd=[
                sys.executable,
                "-c",
                (
                    "import json, os, pathlib; "
                    f"pathlib.Path({str(direct_out)!r}).write_text("
                    "json.dumps(dict(os.environ)), encoding='utf-8')"
                ),
            ],
            env={
                "PAYLOAD_VAL": "a'b $(echo PWNED); true",
                "WEAVE_TRAIN_DATA_DIR": "/workspace/data",
                "WEAVE_SECRET_KEY": "must-be-blocked",
            },
        ),
    )
    cpu_sbatch_argv = mock.read_calls("sbatch")[-1]["argv"]
    assert not any(a.startswith("--gres=") for a in cpu_sbatch_argv)

    direct_proc = subprocess.run(
        ["bash", str(direct_ref.metadata["script_path"])],
        env=dirty_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert direct_proc.returncode == 0, direct_proc.stderr
    dumped = json.loads(direct_out.read_text(encoding="utf-8"))
    assert "WEAVE_BROKER_TOKEN" not in dumped
    assert "WEAVE_SLURM_ACCOUNT" not in dumped
    assert "WEAVE_SECRET_KEY" not in dumped
    assert dumped["WEAVE_TRAIN_DATA_DIR"] == "/workspace/data"
    assert dumped["PAYLOAD_VAL"] == "a'b $(echo PWNED); true"
    assert Path(direct_ref.metadata["exitcode_path"]).read_text(encoding="utf-8").strip() == "0"


def test_poll_state_mapping_sacct_fallback_exitcode_sentinel_and_tail_logs(
    tmp_path: Path,
) -> None:
    """poll() maps squeue states, falls back to sacct, then falls back to .exitcode sentinel."""
    mock = _MockSlurmBin(tmp_path)
    conn = SlurmConnector(SlurmConfig(work_root=tmp_path / "runs", bin_dir=mock.bin_dir))
    handle = conn.provision(ResourceSpec(backend="slurm", gpu="H100"), lease_id="lease-poll")
    ref = conn.submit(handle, JobSpec(job_id="job-poll-1", cmd=["python3", "run.py"]))
    jid = ref.metadata["slurm_job_id"]

    # 1. squeue active states
    for raw_line, expected_state, expected_preempted in (
        ("PENDING|Resources", JobState.PENDING, False),
        ("CONFIGURING|None", JobState.PENDING, False),
        ("RUNNING|None", JobState.RUNNING, False),
        ("COMPLETING|None", JobState.RUNNING, False),
        ("PREEMPTED|Preempted", JobState.PREEMPTED, True),
        ("NODE_FAIL|NodeFail", JobState.PREEMPTED, True),
        ("CANCELLED|None", JobState.CANCELLED, False),
        ("TIMEOUT|TimeLimit", JobState.FAILED, False),
        ("OUT_OF_MEMORY|OutOfMemory", JobState.FAILED, False),
    ):
        mock.state["squeue_map"] = {jid: raw_line}
        mock.save_state()
        st = conn.poll(ref)
        assert st.state == expected_state, (raw_line, st)
        assert st.preempted is expected_preempted

    # 2. squeue empty -> sacct fallback across terminal states
    mock.state["squeue_map"] = {}
    for sacct_line, expected_state, expected_rc, expected_preempted in (
        ("COMPLETED|0:0", JobState.SUCCEEDED, 0, False),
        ("COMPLETED|2:0", JobState.FAILED, 2, False),
        ("FAILED|1:0", JobState.FAILED, 1, False),
        ("PREEMPTED|0:15", JobState.PREEMPTED, -15, True),
        ("NODE_FAIL|0:0", JobState.PREEMPTED, 0, True),
        ("CANCELLED by 1001|0:15", JobState.CANCELLED, -15, False),
        ("TIMEOUT|0:1", JobState.FAILED, -1, False),
        ("OUT_OF_MEMORY|0:125", JobState.FAILED, -125, False),
    ):
        mock.state["sacct_rc"] = 0
        mock.state["sacct_map"] = {jid: sacct_line}
        mock.save_state()
        st = conn.poll(ref)
        assert st.state == expected_state, (sacct_line, st)
        assert st.exit_code == expected_rc
        assert st.preempted is expected_preempted
        assert st.metadata["source"] == "sacct"

    # 3. sacct disabled/unavailable -> .exitcode sentinel fallback
    mock.state["sacct_rc"] = 1
    mock.state["sacct_map"] = {}
    mock.save_state()

    exitcode_path = Path(ref.metadata["exitcode_path"])
    exitcode_path.write_text("0\n", encoding="utf-8")
    st_ok = conn.poll(ref)
    assert st_ok.state == JobState.SUCCEEDED
    assert st_ok.exit_code == 0
    assert st_ok.metadata["source"] == "exitcode_sentinel"

    # Also test when sacct binary doesn't exist at all + non-zero exit code + stderr detail.
    mock.remove_bin("sacct")
    exitcode_path.write_text("13\n", encoding="utf-8")
    Path(ref.metadata["stderr_path"]).write_text("RuntimeError: CUDA OOM\n", encoding="utf-8")
    st_fail = conn.poll(ref)
    assert st_fail.state == JobState.FAILED
    assert st_fail.exit_code == 13
    assert st_fail.error is not None and "CUDA OOM" in st_fail.error

    # 4. tail_logs incremental reads
    assert ref.log_path is not None
    log_file = Path(ref.log_path)
    assert conn.tail_logs(ref, offset=0) == (b"", 0)
    log_file.write_bytes(b"epoch 1 loss=0.5\n")
    chunk1, off1 = conn.tail_logs(ref, offset=0, max_bytes=7)
    assert chunk1 == b"epoch 1"
    assert off1 == 7
    chunk2, off2 = conn.tail_logs(ref, offset=off1, max_bytes=64)
    assert chunk2 == b" loss=0.5\n"
    assert off2 == len(b"epoch 1 loss=0.5\n")


def test_scancel_on_clean_remote_pgids_terminate_and_request_stop(tmp_path: Path) -> None:
    """clean_remote_pgids, terminate, cancel_job, and request_stop cancel jobs via scancel."""
    mock = _MockSlurmBin(tmp_path)
    conn = SlurmConnector(SlurmConfig(work_root=tmp_path / "runs", bin_dir=mock.bin_dir))

    h1 = conn.provision(ResourceSpec(backend="slurm", gpu="H100"), lease_id="lease-a")
    h2 = conn.provision(ResourceSpec(backend="slurm", gpu="H100"), lease_id="lease-b")
    assert {h.lease_id for h in conn.list_leases()} == {"lease-a", "lease-b"}
    assert conn.heartbeat(h1).alive is True

    r1 = conn.submit(h1, JobSpec(job_id="job-a1", cmd=["python3", "a1.py"]))
    r2 = conn.submit(h1, JobSpec(job_id="job-a2", cmd=["python3", "a2.py"]))
    cleaned = conn.clean_remote_pgids(h1)
    assert cleaned == 2
    scancel_calls = mock.read_calls("scancel")
    assert sorted(scancel_calls[-1]["argv"]) == sorted(
        [r1.metadata["slurm_job_id"], r2.metadata["slurm_job_id"]]
    )

    # Terminate cancels newly submitted job on h1 and marks lease dead.
    r3 = conn.submit(h1, JobSpec(job_id="job-a3", cmd=["python3", "a3.py"]))
    conn.terminate(h1)
    assert r3.metadata["slurm_job_id"] in mock.read_calls("scancel")[-1]["argv"]
    assert [h.lease_id for h in conn.list_leases()] == ["lease-b"]
    assert conn.heartbeat(h1).alive is False

    # request_stop cancels remaining jobs across active leases and blocks further submits.
    r4 = conn.submit(h2, JobSpec(job_id="job-b1", cmd=["python3", "b1.py"]))
    stopped = conn.request_stop()
    assert stopped >= 1
    assert conn.is_stop_requested is True
    assert r4.metadata["slurm_job_id"] in mock.read_calls("scancel")[-1]["argv"]
    with pytest.raises(ConnectorCancelledError):
        conn.submit(h2, JobSpec(job_id="job-b2", cmd=["python3", "b2.py"]))


def test_stage_in_stage_out_symlinks_traversal_and_isolated_eval_dir(tmp_path: Path) -> None:
    """stage_in/stage_out/eval_dir/remove_remote_dir enforce O_NOFOLLOW containment & SHA-256."""
    mock = _MockSlurmBin(tmp_path)
    work_root = tmp_path / "runs"
    conn = SlurmConnector(SlurmConfig(work_root=work_root, bin_dir=mock.bin_dir))

    # Symlinked lease dir rejected on provision.
    work_root.mkdir(parents=True, exist_ok=True)
    outside = tmp_path / "outside"
    outside.mkdir()
    (work_root / "lease-sym").symlink_to(outside)
    with pytest.raises(SymlinkViolationError):
        conn.provision(ResourceSpec(backend="slurm", gpu=None), lease_id="lease-sym")

    handle = conn.provision(ResourceSpec(backend="slurm", gpu="H100"), lease_id="lease-io")
    lease_dir = Path(handle.metadata["lease_dir"])

    # Stage in a directory with exclude_dirs + verify cache hit.
    src_dir = tmp_path / "src_project"
    src_dir.mkdir()
    (src_dir / "train.py").write_text("print('hi')\n", encoding="utf-8")
    (src_dir / "__pycache__").mkdir()
    (src_dir / "__pycache__" / "x.pyc").write_bytes(b"pyc")

    m1 = conn.stage_in(
        handle,
        src_dir,
        "/workspace/code",
        cache_sha256="a" * 64,
        exclude_dirs=frozenset({"__pycache__"}),
    )
    assert m1.cached_hit is False
    assert (lease_dir / "workspace" / "code" / "train.py").is_file()
    assert not (lease_dir / "workspace" / "code" / "__pycache__").exists()

    m2 = conn.stage_in(
        handle,
        src_dir,
        "/workspace/code",
        cache_sha256="a" * 64,
        exclude_dirs=frozenset({"__pycache__"}),
    )
    assert m2.cached_hit is True
    assert m2.sha256 == m1.sha256

    # Stage out directory with anchor_root verification.
    dl_anchor = tmp_path / "dl_anchor"
    dl_anchor.mkdir()
    dl_dst = dl_anchor / "pulled_code"
    vm = conn.stage_out(handle, "/workspace/code", dl_dst, anchor_root=dl_anchor)
    assert vm.verified is True
    assert vm.sha256 == m1.sha256
    assert (dl_dst / "train.py").read_text(encoding="utf-8") == "print('hi')\n"

    # Stage out escaping anchor_root rejected.
    with pytest.raises(PathContainmentError):
        conn.stage_out(handle, "/workspace/code", tmp_path / "escaped", anchor_root=dl_anchor)

    # Traversal and restricted-zone paths rejected on stage_in / stage_out.
    single_file = tmp_path / "single.txt"
    single_file.write_text("ok\n", encoding="utf-8")
    for bad_remote in (
        "../escape.txt",
        "/workspace/../escape.txt",
        "/etc/passwd",
        str(lease_dir / "jobs" / "evil.sh"),
        str(outside / "out.txt"),
    ):
        with pytest.raises(PathContainmentError):
            conn.stage_in(handle, single_file, bad_remote)
        with pytest.raises(PathContainmentError):
            conn.stage_out(handle, bad_remote, dl_anchor / "x.txt")

    # Symlinks rejected on stage_in source, stage_in dest, stage_out source, stage_out dest.
    sym_src = tmp_path / "sym_src.txt"
    sym_src.symlink_to(single_file)
    with pytest.raises(SymlinkViolationError):
        conn.stage_in(handle, sym_src, "/workspace/sym.txt")

    bad_dir = tmp_path / "dir_with_sym"
    bad_dir.mkdir()
    (bad_dir / "link").symlink_to(single_file)
    with pytest.raises(SymlinkViolationError):
        conn.stage_in(handle, bad_dir, "/workspace/bad_dir")

    ws_sym = lease_dir / "workspace" / "ws_link.txt"
    ws_sym.symlink_to(outside)
    with pytest.raises(SymlinkViolationError):
        conn.stage_in(handle, single_file, "/workspace/ws_link.txt")
    with pytest.raises(SymlinkViolationError):
        conn.stage_out(handle, "/workspace/ws_link.txt", dl_anchor / "out.txt")

    sym_dst = dl_anchor / "sym_dst.txt"
    sym_dst.symlink_to(single_file)
    with pytest.raises(SymlinkViolationError):
        conn.stage_out(handle, "/workspace/code/train.py", sym_dst, anchor_root=dl_anchor)

    # prepare_isolated_eval_dir creates 0o700 dir under eval_runs/, stages, and removes safely.
    eval_dir_str = conn.prepare_isolated_eval_dir(handle, eval_id=7)
    eval_dir = Path(eval_dir_str)
    assert eval_dir.parent == lease_dir / "eval_runs"
    assert stat.S_IMODE(eval_dir.stat().st_mode) == 0o700

    conn.stage_in(handle, single_file, f"{eval_dir_str}/input.txt")
    pulled_eval = dl_anchor / "eval_out.txt"
    em = conn.stage_out(handle, f"{eval_dir_str}/input.txt", pulled_eval, anchor_root=dl_anchor)
    assert em.verified is True
    assert pulled_eval.read_text(encoding="utf-8") == "ok\n"

    # If an internal symlink exists inside eval_dir, remove_remote_dir unlinks without following.
    victim_file = outside / "victim.txt"
    victim_file.write_text("keep-me", encoding="utf-8")
    (eval_dir / "sneaky_link").symlink_to(outside)
    conn.remove_remote_dir(handle, eval_dir_str)
    assert not eval_dir.exists()
    assert victim_file.read_text(encoding="utf-8") == "keep-me"

    # remove_remote_dir refuses protected lease roots, escapes, and symlink targets.
    for protected in (
        str(lease_dir),
        str(lease_dir / "workspace"),
        str(lease_dir / "eval_runs"),
        str(lease_dir / "jobs"),
        str(lease_dir / "logs"),
    ):
        with pytest.raises(ValueError, match="protected"):
            conn.remove_remote_dir(handle, protected)

    with pytest.raises(PathContainmentError):
        conn.remove_remote_dir(handle, str(outside))
    with pytest.raises(PathContainmentError):
        conn.remove_remote_dir(handle, f"{lease_dir}/eval_runs/../outside")

    eval_sym = lease_dir / "eval_runs" / "eval_sym"
    eval_sym.symlink_to(outside)
    with pytest.raises(SymlinkViolationError):
        conn.remove_remote_dir(handle, str(eval_sym))
    assert outside.exists()

    # Checkpoint mirroring ignores .tmp/.part files and snapshots verified checkpoints.
    ckpt_dir = lease_dir / "workspace" / "ckpts"
    ckpt_dir.mkdir()
    (ckpt_dir / "weights.pt").write_bytes(b"checkpoint-v1")
    (ckpt_dir / "weights.pt.tmp").write_bytes(b"partial-write")
    mirror_local = dl_anchor / "mirror_latest"
    mirror_archive = dl_anchor / "mirror_archive"
    worker = conn.create_checkpoint_mirror_worker(
        handle,
        "/workspace/ckpts",
        mirror_local,
        mirror_archive,
        interval_s=60.0,
        keep_last=2,
        job_id="job-ckpt",
        lab_id="lab-slurm",
        anchor_root=dl_anchor,
    )
    rec = worker.sync_once()
    assert rec is not None
    assert (mirror_local / "weights.pt").read_bytes() == b"checkpoint-v1"
    assert not (mirror_local / "weights.pt.tmp").exists()


def test_parallel_replay_fanout_cancel_job_and_heartbeat_rehydration(tmp_path: Path) -> None:
    """Multiple Slurm jobs fan out cleanly; cancel_job targets one; heartbeat rehydrates."""
    mock = _MockSlurmBin(tmp_path)
    work_root = tmp_path / "runs"
    cfg = SlurmConfig(
        partitions=("gpu-h100",),
        work_root=work_root,
        bin_dir=mock.bin_dir,
    )
    conn = SlurmConnector(cfg)
    handle = conn.provision(ResourceSpec(backend="slurm", gpu="H100"), lease_id="lease-fanout")

    refs = [
        conn.submit(handle, JobSpec(job_id=f"replay-{i}", cmd=["python3", "eval.py", str(i)]))
        for i in range(4)
    ]
    slurm_ids = [r.metadata["slurm_job_id"] for r in refs]
    assert len(set(slurm_ids)) == 4
    assert all(sid.isdigit() for sid in slurm_ids)

    # cancel_job cancels only refs[1], leaving the remaining 3 active.
    conn.cancel_job(refs[1])
    assert mock.read_calls("scancel")[-1]["argv"] == [slurm_ids[1]]

    # Poll on cancelled job without squeue/sacct returns CANCELLED via tracker.
    mock.state["squeue_map"] = {}
    mock.state["sacct_map"] = {}
    mock.save_state()
    assert conn.poll(refs[1]).state == JobState.CANCELLED

    # clean_remote_pgids cancels only the remaining 3 active jobs.
    remaining_cancelled = conn.clean_remote_pgids(handle)
    assert remaining_cancelled == 3
    assert sorted(mock.read_calls("scancel")[-1]["argv"]) == sorted(
        [slurm_ids[0], slurm_ids[2], slurm_ids[3]]
    )

    # Fresh connector instance rehydrates the surviving lease via heartbeat().
    conn2 = SlurmConnector(cfg)
    assert conn2.list_leases() == []
    hb = conn2.heartbeat(handle)
    assert hb.alive is True
    assert [h.lease_id for h in conn2.list_leases()] == ["lease-fanout"]

    # sinfo down/drained partitions are rejected by probe().
    mock.state["sinfo_stdout"] = "gpu-h100|down|4|drain|gpu:h100:8\n"
    mock.save_state()
    q_down = conn2.probe(ResourceSpec(backend="slurm", gpu="H100"))
    assert q_down.available is False

    # Static check: SlurmConnector implementation never uses shell=True.
    slurm_src = Path(__file__).resolve().parents[2] / "src" / "weave" / "connectors" / "slurm.py"
    assert "shell=True" not in slurm_src.read_text(encoding="utf-8")


def test_slurm_audit_hardening_c2_h1_h2_m1_l3(tmp_path: Path) -> None:
    """Verify C2 isolation/export/scrub, H1 transient squeue & crash reap, H2, M1, L3."""
    from weave.connectors.base import is_fail_fast_connector_error

    mock = _MockSlurmBin(tmp_path)
    sif_file = tmp_path / "ml.sif"
    sif_file.write_bytes(b"sif")
    work_root = tmp_path / "runs"

    # L3: clustered short flags containing -o/-e and --export are rejected.
    for bad_args in (("-Qo/tmp/out",), ("-He/tmp/err",), ("--export=ALL",)):
        with pytest.raises(ValueError, match="Forbidden sbatch flag"):
            SlurmConfig(extra_sbatch_args=bad_args, work_root=work_root)

    cfg = SlurmConfig(
        partitions=("gpu-h100",),
        work_root=work_root,
        bin_dir=mock.bin_dir,
        sif_path=sif_file,
    )
    conn = SlurmConnector(cfg)
    handle = conn.provision(ResourceSpec(backend="slurm", gpu="H100"), lease_id="audit-lease")

    # C2: blinded eval runs with --export=NONE, --containall, --no-home, --net --network=none,
    # workspace mounted :ro, ONLY the specific eval_dir :rw, and secret/linker env vars stripped.
    eval_dir = conn.prepare_isolated_eval_dir(handle, eval_id=9)
    code_dir = Path(eval_dir) / "code"
    code_dir.mkdir(parents=True, exist_ok=True)
    ref = conn.submit(
        handle,
        JobSpec(
            job_id="eval-c2",
            cmd=["python3", "predict.py"],
            cwd=str(code_dir),
            env={
                "LD_PRELOAD": "/tmp/evil.so",
                "APPTAINER_BIND": "/etc:/etc",
                "SAFE_KEY": "ok",
            },
            network_none=False,
        ),
    )
    sbatch_argv = mock.read_calls("sbatch")[-1]["argv"]
    assert "--export=NONE" in sbatch_argv

    script_text = Path(ref.metadata["script_path"]).read_text(encoding="utf-8")
    assert "--containall" in script_text
    assert "--no-home" in script_text
    assert "--no-mount bind-paths" in script_text
    assert "--net --network=none" in script_text
    lease_dir = Path(handle.metadata["lease_dir"])
    assert f"--bind {lease_dir / 'workspace'}:/workspace:ro" in script_text
    assert f"--bind {eval_dir}:{eval_dir}:rw" in script_text
    assert f"--bind {lease_dir / 'eval_runs'}:" not in script_text
    assert "APPTAINERENV_LD_PRELOAD" not in script_text
    assert "APPTAINERENV_APPTAINER_BIND" not in script_text
    assert "ANTHROPIC_*" in script_text

    # H1a: transient squeue error while RUNNING keeps job RUNNING and does NOT discard tracking.
    jid = ref.metadata["slurm_job_id"]
    mock.state["squeue_map"] = {jid: "RUNNING|None"}
    mock.save_state()
    assert conn.poll(ref).state == JobState.RUNNING

    mock._write_shim("squeue", "import sys; sys.exit(1)")
    mock.state["sacct_map"] = {}
    mock.save_state()
    transient_status = conn.poll(ref)
    assert transient_status.state == JobState.RUNNING
    assert transient_status.metadata.get("source") == "squeue_transient_error"

    # H1b: crash recovery — a fresh SlurmConnector.terminate() discovers persisted slurm_job_id!
    conn_reap = SlurmConnector(cfg)
    conn_reap.terminate(handle)
    assert jid in mock.read_calls("scancel")[-1]["argv"]

    # M1: symlink inside work_root is rejected by tail_logs without following .resolve().
    secret_in_root = work_root / "secret_inside_root.txt"
    secret_in_root.write_text("top-secret", encoding="utf-8")
    log_p = Path(ref.log_path or "")
    if log_p.exists():
        log_p.unlink()
    log_p.symlink_to(secret_in_root)
    with pytest.raises(SymlinkViolationError):
        conn.tail_logs(ref)

    # H2: missing Slurm binaries returns retryable=False and is recognized as fail-fast.
    mock.remove_bin("sbatch")
    q_missing = conn.probe(ResourceSpec(backend="slurm", gpu="H100"))
    assert q_missing.available is False
    assert q_missing.metadata.get("retryable") is False
    assert is_fail_fast_connector_error(
        CapacityUnavailableError(q_missing.reason or ""), reason=q_missing.reason or ""
    )


def test_slurm_nh4_non_sif_blinded_eval_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """N-H4: Non-SIF blinded eval fails closed with ConnectorPolicyError by default."""
    mock = _MockSlurmBin(tmp_path)
    work_root = tmp_path / "runs"

    # Default from_env has allow_unsafe_bare_eval=False; env var parses cleanly.
    monkeypatch.delenv("WEAVE_SLURM_ALLOW_UNSAFE_BARE_EVAL", raising=False)
    monkeypatch.setenv("WEAVE_SLURM_WORK_ROOT", str(work_root))
    assert SlurmConfig.from_env().allow_unsafe_bare_eval is False

    monkeypatch.setenv("WEAVE_SLURM_ALLOW_UNSAFE_BARE_EVAL", "1")
    assert SlurmConfig.from_env().allow_unsafe_bare_eval is True

    monkeypatch.setenv("WEAVE_SLURM_ALLOW_UNSAFE_BARE_EVAL", "invalid_bool")
    with pytest.raises(ValueError, match="WEAVE_SLURM_ALLOW_UNSAFE_BARE_EVAL"):
        SlurmConfig.from_env()

    bad_flag: Any = "yes"
    with pytest.raises(ValueError, match="allow_unsafe_bare_eval"):
        SlurmConfig(work_root=work_root, allow_unsafe_bare_eval=bad_flag)

    # Default config without sif_path rejects blinded eval jobs fail-fast without calling sbatch.
    conn_strict = SlurmConnector(
        SlurmConfig(work_root=work_root, bin_dir=mock.bin_dir, sif_path=None)
    )
    handle = conn_strict.provision(ResourceSpec(backend="slurm", gpu="H100"), lease_id="lease-nh4")
    eval_dir = conn_strict.prepare_isolated_eval_dir(handle, eval_id=11)
    code_dir = Path(eval_dir) / "code"
    code_dir.mkdir(parents=True, exist_ok=True)

    calls_before = len(mock.read_calls("sbatch"))
    with pytest.raises(ConnectorPolicyError, match="WEAVE_SLURM_SIF") as exc_info:
        conn_strict.submit(
            handle,
            JobSpec(job_id="eval-bare-blocked", cmd=["python3", "predict.py"], cwd=str(code_dir)),
        )
    assert exc_info.value.retryable is False
    assert is_fail_fast_connector_error(exc_info.value) is True
    assert "WEAVE_SLURM_ALLOW_UNSAFE_BARE_EVAL" in str(exc_info.value)
    assert len(mock.read_calls("sbatch")) == calls_before

    # Non-eval training jobs under /workspace still work without SIF.
    train_ref = conn_strict.submit(
        handle,
        JobSpec(job_id="train-bare-ok", cmd=["python3", "train.py"], cwd="/workspace"),
    )
    assert train_ref.metadata["slurm_job_id"].isdigit()

    # With allow_unsafe_bare_eval=True (local mock testing), non-SIF eval succeeds.
    conn_allow = SlurmConnector(
        SlurmConfig(
            work_root=work_root,
            bin_dir=mock.bin_dir,
            sif_path=None,
            allow_unsafe_bare_eval=True,
        )
    )
    assert conn_allow.heartbeat(handle).alive is True
    eval_ref = conn_allow.submit(
        handle,
        JobSpec(job_id="eval-bare-allowed", cmd=["python3", "predict.py"], cwd=str(code_dir)),
    )
    assert eval_ref.metadata["slurm_job_id"].isdigit()

    # N-L4 / N-H4 docs check: slurm.md documents hardened flags and shared-NFS SIF requirement.
    docs_path = resolve_connector_docs_path(conn_strict)
    assert docs_path is not None
    docs_text = docs_path.read_text(encoding="utf-8")
    assert "--containall" in docs_text
    assert "--no-eval" in docs_text
    assert "--no-home" in docs_text
    assert "--no-mount" in docs_text
    assert "WEAVE_SLURM_ALLOW_UNSAFE_BARE_EVAL" in docs_text
    assert "ConnectorPolicyError" in docs_text


def test_slurm_nm4_scancel_failure_preserves_state_and_request_stop_rehydrates(
    tmp_path: Path,
) -> None:
    """N-M4: Failed scancel keeps persisted slurm_job_id; request_stop cancels rehydrated IDs."""
    mock = _MockSlurmBin(tmp_path)
    work_root = tmp_path / "runs"
    cfg = SlurmConfig(work_root=work_root, bin_dir=mock.bin_dir)
    conn = SlurmConnector(cfg)
    handle = conn.provision(ResourceSpec(backend="slurm", gpu="H100"), lease_id="lease-nm4")

    # 1. cancel_job: failed scancel preserves persisted slurm_job_id & active tracking.
    ref1 = conn.submit(handle, JobSpec(job_id="job-c1", cmd=["python3", "train.py"]))
    jid1 = ref1.metadata["slurm_job_id"]
    id_file1 = Path(ref1.metadata["slurm_id_path"])
    assert id_file1.read_text(encoding="utf-8").strip() == jid1

    mock.state["scancel_rc"] = 1
    mock.save_state()
    conn.cancel_job(ref1)
    assert id_file1.is_file()
    assert jid1 in conn._lease_active_slurm_ids[handle.lease_id]
    assert ref1.job_id not in conn._cancelled_jobs

    # Retry cancel_job with scancel rc=0 -> now unlinks persisted file & marks terminal.
    mock.state["scancel_rc"] = 0
    mock.save_state()
    conn.cancel_job(ref1)
    assert not id_file1.exists()
    assert jid1 not in conn._lease_active_slurm_ids[handle.lease_id]
    assert ref1.job_id in conn._cancelled_jobs

    # 2. clean_remote_pgids: failed scancel preserves persisted IDs & in-memory tracking.
    ref2 = conn.submit(handle, JobSpec(job_id="job-c2", cmd=["python3", "train.py"]))
    ref3 = conn.submit(handle, JobSpec(job_id="job-c3", cmd=["python3", "train.py"]))
    jid2 = ref2.metadata["slurm_job_id"]
    jid3 = ref3.metadata["slurm_job_id"]
    id_file2 = Path(ref2.metadata["slurm_id_path"])
    id_file3 = Path(ref3.metadata["slurm_id_path"])

    mock.state["scancel_rc"] = 1
    mock.save_state()
    assert conn.clean_remote_pgids(handle) == 0
    assert id_file2.is_file() and id_file3.is_file()
    assert {jid2, jid3}.issubset(conn._lease_active_slurm_ids[handle.lease_id])

    mock.state["scancel_rc"] = 0
    mock.save_state()
    assert conn.clean_remote_pgids(handle) == 2
    assert not id_file2.exists() and not id_file3.exists()
    assert conn._lease_active_slurm_ids[handle.lease_id] == set()

    # 3. request_stop() on a fresh connector with a rehydrated lease cancels persisted IDs.
    ref4 = conn.submit(handle, JobSpec(job_id="job-rehyd", cmd=["python3", "train.py"]))
    jid4 = ref4.metadata["slurm_job_id"]
    id_file4 = Path(ref4.metadata["slurm_id_path"])
    assert id_file4.is_file()

    # First: fresh connector rehydrates lease, scancel fails -> persisted file MUST remain!
    conn_rehyd_fail = SlurmConnector(cfg)
    assert conn_rehyd_fail.heartbeat(handle).alive is True
    assert conn_rehyd_fail._lease_active_slurm_ids[handle.lease_id] == set()
    mock.state["scancel_rc"] = 1
    mock.save_state()
    assert conn_rehyd_fail.request_stop() == 0
    assert id_file4.is_file()

    # Second: another fresh connector rehydrates lease, scancel succeeds -> cancels & unlinks!
    conn_rehyd_ok = SlurmConnector(cfg)
    assert conn_rehyd_ok.heartbeat(handle).alive is True
    mock.state["scancel_rc"] = 0
    mock.save_state()
    stopped = conn_rehyd_ok.request_stop()
    assert stopped >= 1
    assert jid4 in mock.read_calls("scancel")[-1]["argv"]
    assert not id_file4.exists()


def test_slurm_nl2_extra_sbatch_args_and_host_tmp_mounts_rejected(
    tmp_path: Path, sandbox_tmp_dir: Path
) -> None:
    """N-L2: No-arg short flags with o/e, --export-file/--get-user-env, host /tmp rejected."""
    mock = _MockSlurmBin(tmp_path)
    work_root = sandbox_tmp_dir / "runs"
    sif_file = sandbox_tmp_dir / "ml.sif"
    sif_file.write_bytes(b"fake-sif")

    # No-arg sbatch short flags W, k, O, h, u must not swallow subsequent -o/-e flags.
    for bad_args in (
        ("-Wo/tmp/out",),
        ("-ko/tmp/out",),
        ("-Oo/tmp/out",),
        ("-ho/tmp/out",),
        ("-uo/tmp/out",),
        ("-We/tmp/err",),
        ("-ke/tmp/err",),
        ("-Oe/tmp/err",),
        ("-he/tmp/err",),
        ("-ue/tmp/err",),
        ("--export-file=/tmp/env",),
        ("--export-file", "/tmp/env"),
        ("--EXPORT-FILE=/tmp/env",),
        ("--get-user-env",),
        ("--get-user-env=30L",),
        ("--GET-USER-ENV",),
    ):
        with pytest.raises(ValueError, match="Forbidden sbatch flag"):
            SlurmConfig(extra_sbatch_args=bad_args, work_root=work_root)

    # True value-taking short flags whose values contain 'o' or 'e' remain allowed.
    ok_cfg = SlurmConfig(
        extra_sbatch_args=("-Jmy_model_out", "-Crome", "-Agenome"),
        work_root=work_root,
        bin_dir=mock.bin_dir,
        sif_path=sif_file,
    )
    assert ok_cfg.extra_sbatch_args == ("-Jmy_model_out", "-Crome", "-Agenome")

    # Host /tmp and container /tmp mounts are rejected by validate_mounts_forbid_host_tmp().
    conn = SlurmConnector(ok_cfg)
    handle = conn.provision(ResourceSpec(backend="slurm", gpu="H100"), lease_id="lease-nl2")
    host_tmp_dir = tmp_path / "host_tmp_secret"
    host_tmp_dir.mkdir()
    safe_dir = sandbox_tmp_dir / "safe_data"
    safe_dir.mkdir()

    for bad_mount in (
        MountSpec(host_path=host_tmp_dir, container_path="/data", read_only=True),
        MountSpec(host_path=Path("/tmp"), container_path="/data", read_only=True),
        MountSpec(host_path=safe_dir, container_path="/tmp/sneaky", read_only=True),
    ):
        with pytest.raises(SandboxMountError):
            conn.submit(
                handle,
                JobSpec(
                    job_id="job-bad-mount",
                    cmd=["python3", "train.py"],
                    mounts=[bad_mount],
                ),
            )

    # Also rejected when running without a SIF.
    conn_nosif = SlurmConnector(SlurmConfig(work_root=work_root, bin_dir=mock.bin_dir))
    assert conn_nosif.heartbeat(handle).alive is True
    with pytest.raises(SandboxMountError):
        conn_nosif.submit(
            handle,
            JobSpec(
                job_id="job-bad-mount-nosif",
                cmd=["python3", "train.py"],
                mounts=[MountSpec(host_path=host_tmp_dir, container_path="/data", read_only=True)],
            ),
        )


def test_slurm_nl3_dirfd_artifact_opens_symlinks_fifo_and_containment(tmp_path: Path) -> None:
    """N-L3: dir_fd + O_NOFOLLOW opens reject symlinks, parent symlinks, FIFOs, and escapes."""
    mock = _MockSlurmBin(tmp_path)
    work_root = tmp_path / "runs"
    conn = SlurmConnector(SlurmConfig(work_root=work_root, bin_dir=mock.bin_dir))
    handle = conn.provision(ResourceSpec(backend="slurm", gpu="H100"), lease_id="lease-nl3")
    ref = conn.submit(handle, JobSpec(job_id="job-nl3", cmd=["python3", "train.py"]))
    lease_dir = Path(handle.metadata["lease_dir"])

    # 1. Valid regular file opens via dir_fd and returns (fd, st).
    log_path = Path(ref.log_path or "")
    log_path.write_bytes(b"hello dirfd\n")
    opened = conn._open_contained_regular_dirfd_nofollow(log_path)
    assert opened is not None
    fd, st = opened
    try:
        assert stat.S_ISREG(st.st_mode)
        assert os.read(fd, 64) == b"hello dirfd\n"
    finally:
        os.close(fd)

    # 2. Missing file returns None.
    assert conn._open_contained_regular_dirfd_nofollow(lease_dir / "logs" / "missing.out") is None

    # 3. Escape outside work_root or '..' raises PathContainmentError.
    outside_file = tmp_path / "outside.txt"
    outside_file.write_text("nope", encoding="utf-8")
    with pytest.raises(PathContainmentError):
        conn._open_contained_regular_dirfd_nofollow(outside_file)
    with pytest.raises(PathContainmentError):
        conn._open_contained_regular_dirfd_nofollow(
            lease_dir / "logs" / ".." / ".." / "outside.txt"
        )

    # 4. Leaf symlink inside work_root -> SymlinkViolationError via ELOOP.
    target_in_root = lease_dir / "logs" / "real.txt"
    target_in_root.write_text("real", encoding="utf-8")
    leaf_sym = lease_dir / "logs" / "leaf_sym.out"
    leaf_sym.symlink_to(target_in_root)
    with pytest.raises(SymlinkViolationError):
        conn._open_contained_regular_dirfd_nofollow(leaf_sym)

    # 5. Parent directory symlink inside work_root -> SymlinkViolationError.
    sym_parent = lease_dir / "sym_logs"
    sym_parent.symlink_to(lease_dir / "logs")
    with pytest.raises(SymlinkViolationError):
        conn._open_contained_regular_dirfd_nofollow(sym_parent / "real.txt")

    # 6. Non-regular files (FIFO and directory) fail closed without blocking.
    fifo_path = lease_dir / "logs" / "trap.fifo"
    os.mkfifo(fifo_path)
    with pytest.raises(PathContainmentError):
        conn._open_contained_regular_dirfd_nofollow(fifo_path)
    with pytest.raises(PathContainmentError):
        conn._open_contained_regular_dirfd_nofollow(lease_dir / "logs")

    # 7. Callers handle symlinks / FIFOs safely.
    exitcode_path = Path(ref.metadata["exitcode_path"])
    exitcode_path.symlink_to(target_in_root)
    assert conn._read_exitcode_sentinel(ref) is None

    stderr_path = Path(ref.metadata["stderr_path"])
    os.mkfifo(stderr_path)
    assert conn._read_stderr_tail(ref) == ""

    bad_job_dir = lease_dir / "jobs" / "job-sym-id"
    bad_job_dir.mkdir(mode=0o700)
    (bad_job_dir / "slurm_job_id").symlink_to(target_in_root)
    ids = conn._scan_persisted_slurm_ids(handle, clear=False)
    assert ref.metadata["slurm_job_id"] in ids
    assert "real" not in ids


