# Remote Compute & HPC Setup

Weave decouples **where the agent thinks** (local Zone 2 sandbox) from **where models train and evaluate** (`local`, `local_gpu`, `slurm`, `colab`, `ssh`, or any custom plugin—see [Authoring Custom Connectors](custom-connectors.md)). This guide covers Google Colab GPUs, remote SSH GPU servers, local multi-GPU workstations, native Slurm HPC clusters, Apptainer sandboxing, and global lease cleanup.

---

## 1. Google Colab (`colab` backend)

The `colab` connector runs remote GPU/TPU jobs via `google-colab-cli`, either directly from `colab` on `PATH` or inside an Apptainer container (`WEAVE_COLAB_SIF`).

### Prerequisites & Configuration

1. Install and authenticate [`google-colab-cli`](https://github.com/googlecolab/google-colab-cli) (via `colab` on `PATH` or an Apptainer `.sif` image).
2. Point Weave at your Colab container (if using Apptainer):
   ```bash
   export WEAVE_COLAB_SIF=/path/to/google-colab-cli.sif
   # Optional: override native `colab usage` watchdog with an external ledger script
   # export WEAVE_COLAB_BUDGET_SCRIPT=/path/to/colab_budget.py
   ```
   Weave automatically passes `-B` bind mounts for external host paths (`WEAVE_HOME`, staging directories, config paths, and uploaded/downloaded file parents) when running inside Apptainer.
3. Verify discovery:
   ```bash
   pixi run weave doctor
   ```

### Budget Guardrails & High-Burn Gating

Enable Colab at `weave init` with explicit spend caps and an account reserve floor:

```bash
pixi run weave init \
  --lab-id colab-run-v1 \
  --task seq2function \
  --train ./train.parquet \
  --val ./val.parquet \
  --allowed-backends local,colab \
  --allowed-gpus T4,T4+hm,L4,A100,G4 \
  --allow-high-burn \
  --max-compute-budget 50.0 \
  --reserve-budget 20.0 \
  --idle-reap-min 15 \
  --checkpoint-sync-min 10
```

- **`--max-compute-budget` vs. `--reserve-budget`:** `max_compute_budget` is the campaign's spend cap (in CCU); `reserve_budget` is the minimum external Colab account balance floor. The reserve floor is **never deducted** from your campaign budget—it independently halts runs if your total account balance drops to or below the floor.
- **Native CCU watchdog:** Even without `WEAVE_COLAB_BUDGET_SCRIPT`, `ColabConnector` runs a single-probe `colab usage` watchdog that triggers immediate PGID termination + `colab stop` on budget or reserve breach.
- **High-burn gate (`--allow-high-burn`):** Shapes above `2.5 CCU/hr` (`V5E1`, `V6E1`, `A100`, `A100+HM`, `G4`, `H100`) are blocked unless `--allow-high-burn` is explicitly enabled in policy.

### Ordered GPU Pools, Backoff & Preemption Recovery

Inside Zone 2, agents can request an ordered pool or a VRAM floor:

```bash
# Try G4 first, then A100+hm, then A100
weave exec --backend colab --gpu G4,A100+hm,A100 --detach --checkpoint-dir checkpoints -- python3 train.py

# Or auto-select eligible allowed_gpus >= 40 GB VRAM, cheapest first
weave exec --backend colab --min-vram-gb 40 --detach --checkpoint-dir checkpoints -- python3 train.py
```

Key runtime protections built into `ColabConnector` and `LeaseManager`:
- **Single-container batch pool probing:** When running via Apptainer SIF, Weave probes the entire requested GPU pool in one container launch with an endpoint-diff orphan guard serialized across parallel portfolio branches.
- **Polite jittered backoff & zero-cost waiting:** Transient capacity refusals (HTTP 412/503) back off along `15s -> 30s -> 60s -> 120s -> 240s -> 360s -> 480s -> 600s` with `±15%` jitter (`>=60s` floor on active-session `412`). While `WAITING_FOR_CAPACITY`, Colab burns `0.00 CCU` and loses `0s` of lease TTL.
- **Anti-abuse & fail-fast guards:** Auth failures, invalid SKUs, reserve exhaustion, and Colab anti-abuse/denylist responses (`outcome=5`) fail immediately without retrying.
- **Preemption mirroring:** Detached jobs run under `supervisor.py --daemon` (immune to WebSocket drops), mirror verified checkpoints locally (`K=2` atomic snapshots), and expose `WEAVE_RESUME_DIR` upon VM replacement.

---

## 2. Remote SSH GPU Servers (`ssh` backend)

Use `ssh` to run training and blinded remote evaluation on your own Linux GPU workstation or university/cloud server over OpenSSH + `rsync`.

### Configuration

Ensure passwordless SSH key authentication works (`ssh -o BatchMode=yes user@host true`) and `rsync` + `python3` exist on both host and remote, then export:

```bash
export WEAVE_SSH_HOST="gpu-node.example.org"        # required
export WEAVE_SSH_USER="researcher"                  # optional (defaults to SSH config/local user)
export WEAVE_SSH_PORT="22"                          # optional (default: 22)
export WEAVE_SSH_IDENTITY_FILE="$HOME/.ssh/id_ed25519"  # optional
export WEAVE_SSH_REMOTE_ROOT="~/.weave_remote"      # optional (default: user-private ~/.weave_remote, 0o700)
# export WEAVE_SSH_CONTROL_DIR="$HOME/.weave/ssh_ctrl"  # optional (default: $WEAVE_HOME/ssh_ctrl, 0o700)
# export WEAVE_SSH_CONNECT_TIMEOUT_S="15"               # optional (default: 15)
```

> **Multi-user server safety:** When `WEAVE_SSH_REMOTE_ROOT` is unset, Weave resolves `~/.weave_remote` on the remote host with `0o700` permissions and UID-ownership checks rather than sharing `/tmp/weave` across users.

Initialize your lab with `--allowed-backends local,ssh`:

```bash
pixi run weave init \
  --lab-id ssh-gpu-v1 \
  --task seq2function \
  --train ./train.parquet \
  --val ./val.parquet \
  --allowed-backends local,ssh \
  --allowed-gpus A100-80GB,L40S \
  --max-val-evals 20
```

How `SshConnector` operates:
- Multiplexes connections with OpenSSH `ControlMaster=auto` (`ControlPersist=120`, `ServerAliveInterval=30`, `BatchMode=yes`).
- Stages datasets and checkpoints via resumable `rsync -az -s --partial` with full-tree SHA-256 verification, symlink rejection, and `<remote_root>/.weave_cache/datasets/<sha256>` reuse.
- Launches detached jobs via `supervisor.py --daemon` and cleans lingering remote PGIDs on teardown or before isolated remote evaluation.

---

## 3. Local Multi-GPU Workstations (`local_gpu` backend)

Use `local_gpu` to run concurrent portfolio branches, parallel ensemble replays, or independent multi-island labs on a single multi-GPU host with exclusive cross-process `fcntl.flock` GPU slot locking (`0.00` burn rate).

```bash
# Optional: restrict visible GPU pool (otherwise auto-discovered via nvidia-smi)
# export WEAVE_LOCAL_GPUS="0:H100:81920,1:H100:81920,2:H100:81920,3:H100:81920"
# Optional: override lock/lease state root (default: $WEAVE_HOME/local_gpu)
# export WEAVE_LOCAL_GPU_STATE_ROOT="$HOME/.weave/local_gpu"

pixi run weave init \
  --lab-id mgpu-island-a \
  --task seq2function \
  --train ./train.parquet \
  --val ./val.parquet \
  --branches 8 \
  --max-parallel-branches 4 \
  --portfolio-schedule async \
  --coordinator-wake-every 2 \
  --min-evals-before-prune 2 \
  --branch-model-tier deep=claude-opus-4-6 \
  --branch-model-tier sprint=gemini-2.5-flash \
  --allowed-backends local,local_gpu \
  --allowed-gpus H100,2xH100
```

How `LocalMultiGpuConnector` isolates GPUs:
- **Exclusive `flock` slot locks:** Guards each GPU index with a non-blocking exclusive `fcntl.flock` file (`gpu_<idx>.lock` under `WEAVE_LOCAL_GPU_STATE_ROOT/gpu_locks/`) plus in-process tracking, supporting multi-GPU atomic reservations (`2xH100`, `H100:2`).
- **Sandbox GPU pinning:** Runs jobs inside `bwrap` (mounting only the lease's reserved `/dev/nvidia<idx>` and shared NVIDIA control nodes via `--dev-bind`) or `Apptainer` (`--nv`) with `CUDA_VISIBLE_DEVICES`, `NVIDIA_VISIBLE_DEVICES`, and `CUDA_DEVICE_ORDER=PCI_BUS_ID` pinned and host `WEAVE_*` secrets scrubbed.
- **Offline Zone 3 eval & parallel replay:** Blinded evaluations (`weave eval`, `weave eval-test --parallel-workers`, `weave init --teachers --teacher-parallel-workers`) enforce `--network=none` with `/workspace` mounted read-only and fan out across free GPUs (`supports_parallel_replay = true`).

---

## 4. Native Slurm HPC Clusters (`slurm` backend)

Use `slurm` to scale parallel branches, parallel `K`-GPU ensemble sealed replay, and parallel teacher distillation across Slurm partitions with `sbatch --export=NONE`, Apptainer `.sif` Zone 3 isolation, multi-partition/QoS fallback, and preemption `--requeue`.

> **Shared-NFS Zone 1 Isolation Requirement (Apptainer SIF):** On Slurm clusters, compute nodes almost always mount the same shared NFS/Lustre/GPFS home or scratch filesystems where Zone 1 sealed labels (`$WEAVE_HOME/labs/<id>/sealed/`) reside. To prevent untrusted `predict.py` code from reading Zone 1 sealed splits over the shared filesystem, `SlurmConnector` **fails closed (`ConnectorPolicyError`)** for blinded evaluation (`weave eval`, sealed `eval-test`, and teacher replay) unless `WEAVE_SLURM_SIF` or `WEAVE_SANDBOX_SIF` points to an Apptainer `.sif` image (enforcing hardened `--cleanenv --containall --no-eval --no-home --home :<home> --no-mount bind-paths --no-mount cwd --no-mount tmp --no-mount hostfs -W <job_tmp> --net --network=none --writable-tmpfs` isolation with `/workspace:ro` and only the single eval directory `:rw`). `WEAVE_SLURM_ALLOW_UNSAFE_BARE_EVAL=1` exists strictly for local mock testing and must never be set on real clusters.

```bash
export WEAVE_SLURM_PARTITIONS="gpu-h100,gpu-a100,gpu"
export WEAVE_SLURM_QOS="normal,preempt"              # optional CSV fallback order
export WEAVE_SLURM_ACCOUNT="genomics-alloc"          # optional
export WEAVE_SLURM_WORK_ROOT="/scratch/$USER/weave"  # shared cluster filesystem (default: $WEAVE_HOME/slurm_runs)
export WEAVE_SLURM_SIF="/path/to/weave_sandbox_base.sif"
# export WEAVE_SLURM_TIME_LIMIT="04:00:00"           # optional (default: 04:00:00)
# export WEAVE_SLURM_CPUS_PER_TASK="8"               # optional (default: 8)
# export WEAVE_SLURM_MEM="32G"                       # optional (default: 32G)
# export WEAVE_SLURM_REQUEUE="true"                  # optional (default: true; passes --requeue)
# export WEAVE_SLURM_GRES_MAP="H100=gpu:h100:1,2xH100=gpu:h100:2,A100=gpu:a100:1"
# export WEAVE_SLURM_EXTRA_ARGS="--constraint=h100"  # optional validated sbatch flags
# export WEAVE_SLURM_BIN_DIR="/opt/slurm/bin"        # optional Slurm client binary directory

pixi run weave init \
  --lab-id slurm-cluster-v1 \
  --task seq2function \
  --train ./train.parquet \
  --val ./val.parquet \
  --branches 16 \
  --max-parallel-branches 8 \
  --portfolio-schedule async \
  --coordinator-wake-every 4 \
  --min-evals-before-prune 2 \
  --allowed-backends local,slurm \
  --allowed-gpus H100,A100,2xH100
```

See [`src/weave/connectors/docs/slurm.md`](../src/weave/connectors/docs/slurm.md) for the complete `WEAVE_SLURM_*` reference and GRES / fallback details.

Multi-island ensembling & parallel cluster replay:

```bash
# Combine top diverse models across independent island labs sharing identical val splits
pixi run weave ensemble --labs island-a,island-b --method caruana --max-members 6
pixi run weave eval-test --lab-id island-a --ensemble latest --backend slurm --gpu H100 --parallel-workers 6
```

---

## 5. HPC & Ubuntu 24.04 Apptainer Sandboxing

On HPC clusters without `bubblewrap`—or Ubuntu 24.04 systems where AppArmor restricts unprivileged user namespaces (`bwrap --unshare-all` fails)—Weave supports **Apptainer** as a drop-in Zone 2 / Zone 3 sandbox backend.

### Step 1: Build the Sandbox SIF Image

Weave ships a pinned Apptainer definition file at [`containers/weave_sandbox_base.def`](../containers/weave_sandbox_base.def) (Python 3.12 + SHA-256-verified Pixi + `git` + `ca-certificates` + standard Weave mount points):

```bash
apptainer build weave_sandbox_base.sif containers/weave_sandbox_base.def
```

*(On clusters without root/fakeroot build privileges, build with `apptainer build --fakeroot` or build locally and copy the `.sif` file to the cluster.)*

### Step 2: Configure & Verify with `weave doctor`

```bash
export WEAVE_SANDBOX_SIF=/path/to/weave_sandbox_base.sif
pixi run weave doctor
# Or pass the path explicitly without exporting:
pixi run weave doctor --sandbox-sif /path/to/weave_sandbox_base.sif
```

When `apptainer` and a valid `WEAVE_SANDBOX_SIF` are present, `weave doctor` passes (`exit 0`) even if `bwrap` is absent or restricted.

### Step 3: Initialize & Run with Apptainer

```bash
pixi run weave init \
  --lab-id hpc-lab-v1 \
  --task seq2function \
  --train /scratch/user/data/train.parquet \
  --val /scratch/user/data/val.parquet \
  --sandbox-backend apptainer \
  --allowed-backends local

pixi run weave baseline --lab-id hpc-lab-v1 --sandbox-sif "$WEAVE_SANDBOX_SIF"
pixi run weave run --lab-id hpc-lab-v1 --sandbox-sif "$WEAVE_SANDBOX_SIF"
```

*(With `--sandbox-backend auto`—the default—Weave uses `bwrap` when live `bwrap --unshare-all` works and automatically falls back to `Apptainer` when `WEAVE_SANDBOX_SIF` / `--sandbox-sif` is configured.)*

---

## 6. Global Lease Accounting & Orphan Cleanup (`weave reap`)

All remote leases across every lab on the host are recorded write-ahead in `$WEAVE_HOME/global_leases.db` (default `~/.weave/global_leases.db`). Idle remote workers auto-reap after `--idle-reap-min` (default `15` minutes).

To inspect or manually clean up leases after an unexpected crash or `SIGKILL`:

```bash
# Preview reapable/live leases without mutating anything
pixi run weave reap --dry-run

# Reconcile and terminate orphaned/expired leases for one lab
pixi run weave reap --lab-id colab-run-v1

# Reconcile using an explicit Zone 1 --lab-home path
pixi run weave reap --lab-home /data/weave/labs/colab-run-v1
```
