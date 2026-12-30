# Security Policy

## Reporting a Vulnerability

If you discover a security issue in Weave—especially a sandbox escape, Zone 1/Zone 2 boundary bypass, validation/test leakage vector, credential exposure, or ledger tampering bypass—please report it responsibly rather than opening a public issue:

- Use GitHub Security Advisories ("Report a vulnerability") on `https://github.com/allthingsgenome/weave/security/advisories/new`, or contact the maintainer (`@allthingsgenome`) privately.
- Please include reproduction steps, affected version/commit, and the relevant isolation tier (`tier_a_strict` vs. `tier_b_external_oauth`).

## Supported Versions

| Version | Supported |
| :--- | :--- |
| `0.3.x` | Yes |
| `< 0.3.0` | No |

## Security Architecture & Boundaries

Weave enforces experimental integrity and host isolation across three OS/host zones:

- **Zone 1 (Trusted Host):** Owns `lab.db`, `policy.json`, `policy.sha256`, dual raw/sanitized SHA-256 hash-chained ledgers (`ledger.jsonl` / `sanitized_ledger.jsonl`), `EnsembleSpec.spec_sha256`-verified ensembles (`ensembles/`), `sealed/` validation/test labels, Zone 1 `git` repositories (`git/` / `git_meta.json`), compute leases, egress proxy, `HostLlmRelay`, and isolated `python -I` grading & ensemble blending (`_grade_worker` launched with `python -I` in a scrubbed environment).
- **Zone 2 (Untrusted Agent Sandbox):** Runs inside `bubblewrap` (`--unshare-all --clearenv --tmpfs /tmp --tmpfs /var/tmp`) or `Apptainer` (`--containall --cleanenv --no-eval --no-home --no-mount bind-paths --no-mount cwd --no-mount tmp --no-mount hostfs -W <scratch_dir>`) with private `/tmp`, read-only overmounted `/workspace/.git` (`--ro-bind /dev/null /workspace/.git`), and no direct network or Zone 1 secret access.
- **Zone 3 (Blinded Evaluation):** Executes `predict.py` inside an isolated offline (`--network=none`) sandbox or remote evaluation environment against unlabeled sealed inputs—without exposing labels or ground-truth files to Zone 2—before Zone 1 validates, blends (for ensembles), and scores the resulting predictions via `python -I` (`_grade_worker`).

### Cluster & Multi-GPU Compute Isolation

- **Local Multi-GPU (`local_gpu`):** Guards each GPU index with a cross-process exclusive `fcntl.flock` lock (`gpu_<idx>.lock` under `WEAVE_LOCAL_GPU_STATE_ROOT`, default `$WEAVE_HOME/local_gpu`), scrubs host `WEAVE_*` secrets, and pins `CUDA_VISIBLE_DEVICES`, `NVIDIA_VISIBLE_DEVICES`, and `CUDA_DEVICE_ORDER=PCI_BUS_ID` inside the sandbox. Under `bwrap`, only the lease's reserved `/dev/nvidia<idx>` and shared NVIDIA control nodes are mounted via `--dev-bind`; under `Apptainer`, `--nv` passes CUDA driver libs while pinning visibility via `APPTAINERENV_*`. Blinded evaluation enforces offline `--network=none` with `/workspace` mounted read-only.
- **Slurm HPC (`slurm`):** Submits via `sbatch --export=NONE` with a `0o700` wrapper script that scrubs inherited `WEAVE_*`, `APPTAINER_*`, `SINGULARITY_*`, `LD_*`, and provider/cloud secret variables. Because Slurm compute nodes typically mount the same shared NFS/Lustre/GPFS filesystems holding Zone 1 `sealed/` labels, blinded evaluation **fails closed (`ConnectorPolicyError`)** unless `WEAVE_SLURM_SIF` or `WEAVE_SANDBOX_SIF` points to an Apptainer `.sif` image—wrapping Zone 3 in hardened `apptainer exec [--nv] --cleanenv --containall --no-eval --no-home --home :<home> --no-mount bind-paths --no-mount cwd --no-mount tmp --no-mount hostfs -W <job_tmp> --net --network=none --writable-tmpfs` with `/workspace:ro` and only the single eval directory `:rw`. `WEAVE_SLURM_ALLOW_UNSAFE_BARE_EVAL=1` exists strictly for local mock testing and must never be set on shared cluster filesystems.

### Isolation Tiers

- `tier_a_strict` (`freehand_api`, `freehand`, and relay-backed `claude` / `codex`): Full clean-room container isolation where API credentials never enter Zone 2. `freehand_api` calls LLM providers directly from Zone 1 while running every shell command inside the Zone 2 sandbox, whereas Tier A CLI harnesses (`freehand` and relay-backed `claude` / `codex`) run inside the Zone 2 sandbox and route LLM traffic through `HostLlmRelay`.
- `tier_b_external_oauth` (`agy`, and OAuth-backed `claude` / `codex`): Wraps external OAuth CLI harnesses on the host with allowlisted environment variables and read-only staged briefs/docs. Per-harness write/read restrictions depend on upstream CLI support: `agy` applies generated Zone 1 and user-customization read/write-deny rules, `codex` runs under `--sandbox workspace-write` scoped to the worktree, and `claude` relies on Tier B deny rules and host CLI permission settings. Host-loaded CLI startup hooks/plugins cannot be fully suppressed without upstream CLI support; use `tier_a_strict` when strict clean-room isolation is required.
