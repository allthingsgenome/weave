# Weave Compute Connectors (`/lab/compute/`)

Weave executes commands via `weave exec` across configured compute backends (`local`, `local_gpu`, `slurm`, `colab`, `ssh`, or any installed third-party `weave.connectors` plugin) within `policy.json` bounds. Run `weave status` (or `weave status --json`) first to check `allowed_backends`, `allowed_gpus`, `allow_high_burn`, remaining compute budget, and any active warm leases. Backend-specific guides live alongside this file in `/lab/compute/<backend>.md` (including `local_gpu.md` for exclusive local multi-GPU slot allocation and `slurm.md` for HPC Slurm + Apptainer clusters).

## Selecting & Escalating Compute

```bash
weave exec --backend local -- python train.py
weave exec --backend local_gpu --gpu L4 --detach -- python train.py
weave exec --backend slurm --gpu H100 --detach -- python train.py
weave exec --backend colab --gpu T4 -- python train.py
weave exec --backend colab --gpu T4+hm,L4 --detach -- python train.py
weave exec --backend colab --min-vram-gb 80 --acquire-timeout 600 --detach -- python train_large.py
weave eval --backend colab --gpu G4,A100+hm,A100 --checkpoint remote:/content/ckpt
weave exec status <job_id>
weave exec logs <job_id>
weave exec cancel <job_id>
```

- **Ordered GPU Pools & Capability Floor:** Pass `--gpu A,B,C` (e.g. `--gpu G4,A100+hm,A100,H100` or `--gpu T4+hm,L4`) on `weave exec` / `weave eval` to try candidates in order, or pass `--min-vram-gb <N>` to auto-select all qualifying SKUs sorted cheapest-first within `policy.allowed_gpus` and `allow_high_burn` (`--gpu` and `--min-vram-gb` are mutually exclusive).
- **Persistent Pool Polling & `--acquire-timeout`:** `LeaseManager` runs round-robin pool acquisition across backends with polite jittered backoff (`15s -> 30s -> 60s -> 120s -> 240s -> 360s -> 480s -> 600s` cap, `±15%` jitter) until a qualifying GPU allocates or you cancel (`Ctrl-C`, `cancel_wait`, or `weave reap` host-side). Pass `--acquire-timeout <S>` as an optional escape hatch; by default remote `weave exec` (including `--detach`) and `weave eval` wait until capacity allocates without a `1200s` socket cliff.
- **Zero Cost & Zero TTL Loss While Waiting:** Waiting in `WAITING_FOR_CAPACITY` (visible in `weave status`, `weave web`, and `campaign.log`) burns `0.00 CCU` and loses `0s` of lease TTL because `created_at` is recorded only after allocation succeeds. Auth, budget/reserve, policy, and invalid-SKU errors fail fast without polling; transient capacity/network refusals trigger pool backoff.
- **Warm Worker Reuse & Mismatched Lease Guard:** If a live warm worker is already in the requested pool, `LeaseManager` reuses it immediately and keeps `/lab/data/train` cached by SHA-256. GPU shape names are normalized case-insensitively (`t4+hm` == `T4+HM`). If an existing warm lease is outside the requested pool and idle, it is cleanly terminated before provisioning from the new pool (download or mirror checkpoints first); if jobs are actively running on the mismatched lease, replacement is refused cleanly until those jobs finish or are cancelled.
- **High-RAM & GPU Escalation:** Append `+hm` on Colab for high-RAM SKUs (`CPU+hm`, `T4+hm`, `A100+hm` — see `/lab/compute/colab.md` for RAM/VRAM tiers and CCU burn rates). High-burn shapes (`A100`, `A100+HM`, `G4`, `H100`, `V5E1`, `V6E1`, or `> 2.5 CCU/hr`) require `allow_high_burn=true` in policy.
- **Idle Auto-Reap:** Idle warm workers are automatically terminated after the policy idle window (`idle_reap_s`, default `900s`).
- **Budget Ceilings:** Provisioning and job submission fail closed if campaign compute spend reaches `max_compute_budget` or external account balance drops to or below `reserve_budget` (the account reserve floor, never deducted from `max_compute_budget`).

## Staging & Checkpoint Durability

- Transfer explicit directories/files with `--upload <path>` and `--download <path>`; transfers above `10 MiB` use chunked SHA-256 verification and forbid symlinks.
- **Atomic Checkpoint Writes:** Always write checkpoints to a `.tmp` / `.part` path first, flush/fsync, and atomically `os.replace()` into the target checkpoint directory. Periodic checkpoint mirroring ignores `.tmp`/`.part` files and rotates verified local snapshots atomically so a truncated pull never corrupts your previous verified checkpoint.
- **Preemption Recovery:** When a remote VM is reclaimed (`PREEMPTED`), `weave exec` preserves the latest verified local checkpoint mirror and reports `PREEMPTED` (terminating the dead lease). Re-submit `weave exec` with your preserved local checkpoint directory uploaded (e.g. `--upload <local_ckpt_dir>` and `--checkpoint-dir <remote_ckpt_dir>`) to resume training on a replacement VM.
- **Direct Remote Eval:** Use `weave eval --backend colab --checkpoint remote:<path>` to evaluate checkpoints directly on the active warm worker before archiving into Zone 1. Omitting `--gpu` automatically reuses the active warm worker without replacing it; passing a different `--gpu SHAPE` pulls the remote checkpoint to Zone 1 first before switching shapes (or add `--separate-eval-vm` to keep the training worker intact).
- **Live Dashboard Telemetry:** To plot live training and local CV curves in `weave web`, emit flushed stdout lines with `loss=<val>` (e.g. `[ep 1/10 step 100/899] loss=0.42 lr=1e-3` and `[ep 1/10] val_<metric>=0.51`) or append JSON objects (`epoch`, `step`, `loss`, metric) to `metrics.jsonl` inside `--checkpoint-dir`.
