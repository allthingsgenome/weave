# Slurm Compute Connector (`slurm`)

Submits GPU and CPU jobs to a Slurm HPC cluster using `sbatch`, `squeue`, `sacct`, and `scancel` over a shared POSIX filesystem, with optional Apptainer `.sif` isolation, multi-partition/QoS fallback, and parallel job fan-out (`supports_parallel_replay = true`).

## Host Environment Configuration

| Environment Variable | Default | Description |
| :--- | :--- | :--- |
| `WEAVE_SLURM_PARTITIONS` | *(unset)* | Comma-separated partition fallback order (e.g. `gpu-h100,gpu-a100,gpu`). |
| `WEAVE_SLURM_QOS` | *(unset)* | Optional comma-separated QoS fallback order (e.g. `high,normal`). |
| `WEAVE_SLURM_ACCOUNT` | *(unset)* | Slurm allocation account passed via `--account`. |
| `WEAVE_SLURM_TIME_LIMIT` | `04:00:00` | Job wall-clock limit passed via `--time`. |
| `WEAVE_SLURM_CPUS_PER_TASK` | `8` | Default CPU cores per task passed via `--cpus-per-task`. |
| `WEAVE_SLURM_MEM` | `32G` | Default memory limit passed via `--mem`. |
| `WEAVE_SLURM_WORK_ROOT` | `$WEAVE_HOME/slurm_runs` | Shared filesystem root for `0o700` per-lease directories. |
| `WEAVE_SLURM_SIF` / `WEAVE_SANDBOX_SIF` | *(unset)* | Apptainer `.sif` image (**required for blinded evaluation** on shared-NFS clusters); wraps execution in hardened `apptainer exec [--nv] --cleanenv --containall --no-eval --no-home --home :<home> --no-mount bind-paths --no-mount cwd --no-mount tmp --no-mount hostfs -W <job_tmp> [--net --network=none] --writable-tmpfs --bind ...`. |
| `WEAVE_SLURM_ALLOW_UNSAFE_BARE_EVAL` | `false` | **Local mock testing only.** Allows bare (non-SIF) blinded eval on Slurm; never enable on shared cluster filesystems where Zone 1 sealed labels are mounted. |
| `WEAVE_SLURM_GRES_MAP` | *(unset)* | JSON object or `K=V,K2=V2` mapping normalized GPU shapes to `--gres` strings (e.g. `H100=gpu:h100:1,2xH100=gpu:h100:2`). |
| `WEAVE_SLURM_REQUEUE` | `true` | Passes `--requeue` to `sbatch` for preemptible partitions. |
| `WEAVE_SLURM_EXTRA_ARGS` | *(unset)* | Optional validated extra `sbatch` flags (`--wrap`, `--output`, `--error`, `--export`, `--export-file`, `--get-user-env`, `-o`, `-e`, clustered variants, and shell metacharacters are rejected). |
| `WEAVE_SLURM_BIN_DIR` | *(unset)* | Optional directory override for Slurm client binaries (`sbatch`, `squeue`, `sacct`, `scancel`, `sinfo`). |

## GPU Shapes & Multi-GPU Requests

- **Single-GPU, Multi-GPU & CPU-Only:** Pass `--backend slurm` with a single GPU (`--gpu H100`, `--gpu A100-80GB`, `--gpu L40S`), a multi-GPU shape (`--gpu 2xH100` or `--gpu H100:2`, `--gpu 4xA100`), `--min-vram-gb <N>`, or omit `--gpu` for CPU-only jobs (no `--gres` flag).
- **GRES Resolution:** Shapes look up `WEAVE_SLURM_GRES_MAP` first (matching both `2xH100` and `H100:2` forms) and otherwise synthesize `gpu:<model>:<count>` (or `gpu:<count>` for generic `GPU`).
- **Pre-Flight Probing:** `probe()` checks `sbatch`, `squeue`, and `scancel` availability and queries `sinfo` for `up` partitions whose GRES satisfies the requested GPU model and count.

## Submission, Fallback, Isolation & Polling

- **Lease Layout (`0o700`):** Each lease owns an isolated `0o700` directory under `<work_root>/<lease_id>/` containing `workspace/`, `logs/`, `jobs/`, and `eval_runs/` (symlinks and path traversals are rejected via `O_NOFOLLOW`).
- **Wrapper Script & Env Scrubbing:** `submit()` passes `--export=NONE` to `sbatch` and generates an atomic `0o700` `jobs/<job_id>/run.sh` script that scrubs inherited `WEAVE_*`, `APPTAINER_*`, `SINGULARITY_*`, `LD_*`, and provider/cloud API secret variables, applies validated `job.env` with `shlex.quote`, runs inside hardened `apptainer exec [--nv] --cleanenv --containall --no-eval --no-home --home :<home> --no-mount bind-paths --no-mount cwd --no-mount tmp --no-mount hostfs -W <job_tmp> [--net --network=none] --writable-tmpfs --bind ...` when a `.sif` image is configured (or isolated `HOME`/`TMPDIR` for non-eval jobs otherwise), and atomically writes `.exitcode` upon exit.
- **Multi-Partition & QoS Fallback:** When `sbatch --parsable` fails with transient quota, partition, or QoS errors (`QOSMaxJobsPerUserLimit`, `Invalid qos`, `Requested node configuration`, `Batch job submission failed`), `submit()` iterates the next `(partition, qos)` pair before raising retryable `CapacityUnavailableError`.
- **Status Polling & Preemption:** `poll()` queries `squeue -h -j <id> -o "%T|%R"`, falls back to `sacct -n -P -j <id> --format=State,ExitCode`, and finally falls back to the `.exitcode` sentinel file if `sacct` is unavailable. `PREEMPTED` and `NODE_FAIL` map to `JobState.PREEMPTED` (`preempted=true`).
- **Cancellation & Teardown:** `terminate()`, `request_stop()`, `cancel_job()`, and `clean_remote_pgids()` invoke `scancel` on tracked Slurm job IDs.

## Staging, Checkpoints & Isolated Evaluation

- **Verified Staging:** `stage_in()` and `stage_out()` perform symlink-free `O_NOFOLLOW` copies with SHA-256 verification and atomic directory/file swaps.
- **Atomic Checkpoints:** Write checkpoints to `.tmp`/`.part` files and atomically `os.replace()` into the checkpoint directory so periodic mirroring ignores partial writes.
- **Isolated Blinded Eval & Shared-NFS Zone 1 SIF Requirement:** `prepare_isolated_eval_dir()` allocates a `0o700` directory under `<lease_dir>/eval_runs/`, and `remove_remote_dir()` performs containment-checked `O_NOFOLLOW` cleanup while refusing to delete lease roots. Because Slurm compute nodes typically share NFS/Lustre/GPFS filesystems with the host storing Zone 1 sealed labels (`$WEAVE_HOME/labs/<id>/sealed/`), blinded evaluation on Slurm **fails closed (`ConnectorPolicyError`)** unless an Apptainer `.sif` image is configured via `WEAVE_SLURM_SIF` or `WEAVE_SANDBOX_SIF` (so Zone 3 executes inside `--containall --cleanenv --no-eval --no-home --no-mount ... --net --network=none` with `/workspace:ro` and only the single eval directory `:rw`). `WEAVE_SLURM_ALLOW_UNSAFE_BARE_EVAL=1` bypasses this gate **strictly for local mock testing** and must never be enabled on real clusters.
