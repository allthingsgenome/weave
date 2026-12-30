# Authoring Custom Compute Connectors (`ComputeConnector`)

Weave discovers compute backends lazily via standard Python `importlib.metadata` entry points (`weave.connectors`). You can add a cloud or cluster backend—such as **Google Cloud (GCP)**, **AWS EC2**, **Modal**, or **RunPod**—as an external Python package without modifying Weave's core `lab`, `cli`, or `leases` modules.

> **Shortcut for built-in clusters & static VMs:** Weave already ships built-in connectors for `local`, `local_gpu` (exclusive multi-GPU workstations), `slurm` (native Slurm HPC clusters), `colab`, and `ssh` (any static GCP/AWS/university GPU VM with SSH access—see [Remote Compute & HPC Setup](remote-compute.md)). Build a custom connector when you want **on-demand cloud VM/job provisioning, cloud spot preemption handling, cloud-native billing (`--budget-unit usd`), or custom schedulers (PBS/LSF/Kubernetes)**.

---

## 1. The `ComputeConnector` Protocol

Your connector class must satisfy `weave.connectors.base.ComputeConnector` (verified at load time by `weave.connectors.registry.get_connector`):

### Required Interface

| Member | Purpose |
| :--- | :--- |
| `name` (`@property -> str`) | Unique backend identifier matching the entry-point name (e.g. `"gcp"`, `"aws"`). |
| `probe(spec: ResourceSpec) -> CapacityQuote` | Pre-flight availability, hourly burn rate (`estimated_burn_rate_per_hr`), optional remaining account balance (`available_budget`), and `budget_unit` (e.g. `"usd"`). |
| `provision(spec, *, lease_id, hard_ttl_s=43200, idle_reap_s=900) -> WorkerHandle` | Allocate a worker/VM and return its `WorkerHandle` (`worker_ref`, `gpu_shape`, `work_dir`, `burn_rate_per_hr`). |
| `stage_in(handle, local_src, remote_dst, *, cache_sha256=None, exclude_dirs=frozenset()) -> StageManifest` | Upload files/directories to the worker (forbidding symlinks and reusing SHA-256 cached datasets when `cache_sha256` is supplied). |
| `submit(handle, job: JobSpec) -> JobRef` | Launch a synchronous or detached (`job.detach=True`) remote command and return an opaque `JobRef`. |
| `poll(ref: JobRef) -> JobStatus` | Return current `JobState` (`PENDING`, `RUNNING`, `SUCCEEDED`, `FAILED`, `PREEMPTED`, `CANCELLED`), `exit_code`, and `preempted` flag. |
| `tail_logs(ref: JobRef, *, offset=0, max_bytes=65536) -> tuple[bytes, int]` | Incrementally read remote job logs starting at byte `offset`, returning `(chunk_bytes, next_offset)`. |
| `stage_out(handle, remote_src, local_dst) -> VerifiedManifest` | Download and SHA-256 verify artifacts back to the host (optionally accepting `*, anchor_root=None` for symlink-safe containment). |
| `heartbeat(handle) -> HeartbeatStatus` | Check whether the worker is still alive or was preempted (`alive`, `preempted`, optional `remaining_budget`). |
| `terminate(handle) -> None` | Unconditionally tear down the worker/VM—even if called mid-provision after cancellation. |
| `list_leases() -> list[WorkerHandle]` | Return all currently tracked live handles for orphan reconciliation (`weave reap`). |

### Error Classification (Fail-Fast vs. Retryable)

`LeaseManager` uses `weave.connectors.base.is_fail_fast_connector_error()` to decide whether to poll or abort immediately:
- **Retryable (triggers polite jittered backoff):** `CapacityUnavailableError` (default `retryable=True`), `TimeoutError`, transient HTTP 429/502/503/504 or quota-full errors.
- **Fail-fast (aborts immediately without sleeping):** `ConnectorAuthError`, `InvalidSkuError`, `ConnectorPolicyError`, `ConnectorCancelledError`, or any `ConnectorError(..., retryable=False)`.
- **Preemption:** Raise `WorkerPreemptedError` (or return `JobState.PREEMPTED` / `HeartbeatStatus(alive=False, preempted=True)`) so Weave triggers checkpoint-mirror recovery cleanly.

---

## 2. Optional Plugin Hooks (Full Feature Parity)

Weave resolves these optional hooks dynamically via `getattr`, so minimal connectors work immediately while full-featured cloud connectors get seamless Zone 2 docs, `--min-vram-gb` selection, checkpoint mirroring, and isolated remote evaluation:

- **`from_policy(cls, policy: CampaignPolicy) -> ComputeConnector`**
  Called automatically by `LabDaemon._build_connectors()` when instantiating the backend for a campaign. Read cloud credentials/project/region from host environment variables (`GOOGLE_CLOUD_PROJECT`, `AWS_REGION`, etc.) and apply policy budgets (`policy.max_compute_budget`, `policy.reserve_budget`, `policy.checkpoint_sync_interval_s`, `policy.checkpoint_mirror_keep_last`).
- **`gpu_catalog` attribute or `gpu_catalog() -> Mapping[str, GpuSkuInfo]`**
  Maps your backend's SKU/instance names (e.g. `"g5.xlarge"`, `"a2-highgpu-1g"`, `"L4"`) to `weave.types.GpuSkuInfo(shape=..., vram_gb=..., default_burn_rate_per_hr=..., high_burn=...)`. Automatically powers:
  - `weave exec --backend gcp --min-vram-gb 40` (cheapest-first SKU sorting within `policy.allowed_gpus`).
  - `policy.allow_high_burn=False` enforcement in both `LabDaemon` and `BlindedGrader`.
- **`docs_path` attribute or `docs_path() -> Path | None`**
  Path to a concise Markdown file (e.g. `gcp.md`) or directory of `*.md` files describing your backend's GPU shapes, pricing, and caveats. Weave stages it read-only (`0o444`, symlink-safe) into Zone 2 `/lab/compute/<backend>.md` alongside `/lab/compute/README.md` so the agent discovers your backend automatically.
- **`supports_parallel_replay: bool` (default `False`)**
  Set `supports_parallel_replay = True` on multi-GPU or cluster backends (such as `local_gpu` and `slurm`) that can safely fan out concurrent isolated workers. Automatically enables parallel `K`-worker ensemble replay (`weave eval-test --ensemble ... --parallel-workers K`) and parallel Stage 2 teacher distillation (`weave init --teachers ... --teacher-parallel-workers K` / `weave distill-label --teacher-parallel-workers K`).
- **`cancel_job(ref: JobRef) -> None`**
  Enables targeted per-job cancellation (`weave exec cancel <job_id>`, e.g., `scancel` on Slurm or PGID termination on `local_gpu`) without terminating the entire worker lease.
- **`recommended_poll_interval_s: float`**
  Optional polling interval hint (in seconds, e.g. `5.0`) used by `LabDaemon` and `BlindedGrader` to avoid hammering batch schedulers or remote endpoints during `poll()`.
- **`configure_acquisition(*, acquire_retries=..., acquire_interval_s=...)`**
  Receives runtime `--acquire-retries` and `--acquire-interval-s` overrides from `LabDaemon`.
- **`request_stop(*, grace_s: float = 3.0) -> int` and `is_stop_requested: bool`**
  Enables instant PGID abort of in-flight CLI/SDK calls when the operator sends `Ctrl-C`, cancels a capacity wait, or trips a budget limit (use `weave.connectors.base.ProcessRegistry`).
- **`configure_callbacks(*, on_budget_trip=..., prior_spend_fn=...)`**
  Registers host daemon callbacks for background spend watchdogs.
- **`create_checkpoint_mirror_worker(handle, remote_checkpoint_dir, local_target_dir, mirror_archive_dir, ...)`**
  Enables periodic `K=2` atomic checkpoint mirroring during detached jobs (`weave.connectors.sync.CheckpointMirrorWorker`).
- **`clean_remote_pgids(handle, *, allow_during_stop=False) -> int`, `prepare_isolated_eval_dir(handle, eval_id) -> str`, `remove_remote_dir(handle, remote_dir)`**
  Enables isolated blinded remote evaluation (`weave eval --backend gcp --checkpoint remote:...`) on the active warm worker.
- **`can_batch_pool_probe() -> bool` + `provision_pool_round(target_gpus, *, lease_id, ...)`**
  Optional single-round multi-SKU pool probing optimization (used by `ColabConnector`).

---

## 3. Cloud VM Blueprint (Reusing Weave's SSH/Supervisor Helpers)

For VM-based cloud connectors (GCP Compute Engine, AWS EC2, Lambda, RunPod), you do **not** have to reimplement detached job supervision, log tailing, rsync chunking, or checkpoint mirroring:

1. Use the cloud SDK/CLI (`google-cloud-compute`, `boto3`, etc.) in `probe()`, `provision()`, `heartbeat()`, and `terminate()` to create/check/delete an on-demand or spot GPU VM.
2. Once the VM boots with an IP and SSH key, delegate `stage_in`, `submit`, `poll`, `tail_logs`, `stage_out`, `create_checkpoint_mirror_worker`, `clean_remote_pgids`, and `prepare_isolated_eval_dir` to a per-lease `weave.connectors.ssh.SshConnector(SshTarget(host=vm_ip, ...))` (or reuse `weave.connectors.supervisor.render_remote_supervisor_script` and `weave.connectors.sync`).

### Minimal Skeleton (`my_gcp_pkg/connector.py`)

```python
from __future__ import annotations

import os
from pathlib import Path
from weave.connectors.base import (
    CapacityQuote,
    ComputeConnector,
    ConnectorAuthError,
    HeartbeatStatus,
    JobRef,
    JobSpec,
    JobStatus,
    StageManifest,
    VerifiedManifest,
    WorkerHandle,
)
from weave.types import CampaignPolicy, GpuSkuInfo, ResourceSpec

_GCP_GPU_CATALOG: dict[str, GpuSkuInfo] = {
    "G2-STANDARD-4": GpuSkuInfo(
        shape="G2-STANDARD-4", vram_gb=24.0, default_burn_rate_per_hr=0.84, high_burn=False
    ),
    "A2-HIGHGPU-1G": GpuSkuInfo(
        shape="A2-HIGHGPU-1G", vram_gb=40.0, default_burn_rate_per_hr=3.67, high_burn=True
    ),
}


class GcpConnector:
    """Example dynamic GCP Compute Engine GPU connector."""

    docs_path: Path = Path(__file__).resolve().parent / "gcp.md"
    supports_parallel_replay: bool = False  # Set True if each worker uses an isolated VM/slot

    def __init__(self, *, project: str | None = None, zone: str = "us-central1-a") -> None:
        self._project = project or os.environ.get("GOOGLE_CLOUD_PROJECT", "").strip()
        self._zone = zone
        self._leases: dict[str, WorkerHandle] = {}

    @classmethod
    def from_policy(cls, policy: CampaignPolicy) -> GcpConnector:
        _ = policy
        return cls(
            project=os.environ.get("GOOGLE_CLOUD_PROJECT"),
            zone=os.environ.get("WEAVE_GCP_ZONE", "us-central1-a"),
        )

    @property
    def name(self) -> str:
        return "gcp"

    def gpu_catalog(self) -> dict[str, GpuSkuInfo]:
        return dict(_GCP_GPU_CATALOG)

    def probe(self, spec: ResourceSpec) -> CapacityQuote:
        if not self._project:
            raise ConnectorAuthError("GOOGLE_CLOUD_PROJECT is not configured")
        sku = (spec.gpu or "G2-STANDARD-4").upper()
        info = _GCP_GPU_CATALOG.get(sku)
        return CapacityQuote(
            backend="gcp",
            available=info is not None,
            gpu_shape=sku,
            estimated_burn_rate_per_hr=info.default_burn_rate_per_hr if info else 0.0,
            budget_unit="usd",
            reason="" if info else f"Unknown GCP SKU: {sku}",
        )

    def provision(
        self,
        spec: ResourceSpec,
        *,
        lease_id: str,
        hard_ttl_s: int = 43200,
        idle_reap_s: int = 900,
    ) -> WorkerHandle:
        # 1. Create Compute Engine VM labeled with lease_id
        # 2. Wait for SSH readiness and attach an internal SshConnector(SshTarget(...))
        ...

    def stage_in(self, handle: WorkerHandle, local_src: Path, remote_dst: str, *, cache_sha256: str | None = None, exclude_dirs: frozenset[str] = frozenset()) -> StageManifest: ...
    def submit(self, handle: WorkerHandle, job: JobSpec) -> JobRef: ...
    def poll(self, ref: JobRef) -> JobStatus: ...
    def tail_logs(self, ref: JobRef, *, offset: int = 0, max_bytes: int = 65536) -> tuple[bytes, int]: ...
    def stage_out(self, handle: WorkerHandle, remote_src: str, local_dst: Path, *, anchor_root: Path | None = None) -> VerifiedManifest: ...
    def heartbeat(self, handle: WorkerHandle) -> HeartbeatStatus: ...
    def terminate(self, handle: WorkerHandle) -> None: ...
    def list_leases(self) -> list[WorkerHandle]:
        return list(self._leases.values())
```

---

## 4. Registering, Packaging & Using Your Connector

Register the connector in your package's `pyproject.toml` and bundle its Markdown guide:

```toml
[project.entry-points."weave.connectors"]
gcp = "my_gcp_pkg.connector:GcpConnector"

[tool.setuptools.package-data]
"my_gcp_pkg" = ["gcp.md"]
```

After installing your package into the Weave environment (`pixi add --pypi my_gcp_pkg --path /path/to/my_gcp_pkg --editable` or `pip install -e .`), verify discovery and launch a campaign:

```bash
# Confirm "gcp" appears in entry_points.connectors
pixi run weave doctor --json

# Initialize a USD-budgeted campaign using your new connector
pixi run weave init \
  --lab-id gcp-run-v1 \
  --task seq2function \
  --train ./train.parquet \
  --val ./val.parquet \
  --allowed-backends local,gcp \
  --allowed-gpus G2-STANDARD-4,A2-HIGHGPU-1G \
  --allow-high-burn \
  --max-compute-budget 25.0 \
  --budget-unit usd
```

---

## 5. Security & Reliability Checklist for New Connectors

1. **Keep cloud credentials strictly in Zone 1:** Never forward `GOOGLE_APPLICATION_CREDENTIALS`, `AWS_SECRET_ACCESS_KEY`, or cloud metadata access into the Zone 2 agent sandbox.
2. **Idempotent, zero-leak teardown:** `terminate(handle)` must cleanly destroy remote instances even if `provision()` was cancelled mid-boot; label remote VMs with `lease_id` so `weave reap` can reconcile orphans.
3. **PGID process cleanup:** Spawn host CLI subprocesses through `weave.connectors.base.ProcessRegistry` (`start_new_session=True`) so `request_stop()` tears down child trees cleanly.
4. **Symlink-safe transfers & private staging:** Reject symlinks with `weave.paths.assert_no_symlinks()`, honor optional `anchor_root` in `stage_out()` via `atomic_replace_file_nofollow()` / `atomic_replace_dir_nofollow()`, and create local staging directories with `0o700` permissions.
5. **Shared-filesystem Zone 1 isolation (HPC clusters):** If compute nodes share NFS/Lustre/GPFS with `$WEAVE_HOME/labs/<id>/sealed/`, fail closed (`ConnectorPolicyError`) on blinded evaluation unless container isolation (e.g., hardened Apptainer `--containall --no-home --net --network=none` with `/workspace:ro`, as implemented by `SlurmConnector`) prevents `predict.py` from reading Zone 1 sealed labels.
6. **Test contract compliance:** Verify `isinstance(conn, ComputeConnector)`, `resolve_connector_gpu_catalog(conn)`, `resolve_connector_docs_path(conn)`, fail-fast auth/SKU error classification, and mid-provision cancellation teardown.
