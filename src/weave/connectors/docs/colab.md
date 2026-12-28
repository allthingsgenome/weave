# Colab Compute Connector (`colab`)

Runs remote GPU/TPU jobs via `google-colab-cli` (`colab` CLI on `PATH` or Apptainer `WEAVE_COLAB_SIF`), with built-in native `colab usage` CCU guardrails (and optional external `WEAVE_COLAB_BUDGET_SCRIPT` override).

## Hardware Shapes & High-RAM (`+hm`)

Pass `--gpu <SHAPE>` or an ordered pool `--gpu A,B,C` (e.g. `--gpu G4,A100+hm,A100,H100`) on `weave exec` / `weave eval` (case-insensitive; normalized to uppercase), or pass `--min-vram-gb <N>` to auto-sort eligible SKUs cheapest-first within `policy.allowed_gpus`. Optional `--acquire-timeout <S>` bounds capacity wait duration (default: wait until allocated or cancelled). Appending `+hm` passes `--high-mem` to Colab. Single-shape accelerators (`L4`, `G4`, `H100`, `V5E1`, `V6E1`) have no separate `+hm` SKU. Check `weave status` for `allowed_gpus` and `allow_high_burn`.

| `--gpu` Shape | Hardware (VRAM / System RAM) | Seeded Rate (CCU/hr) | Policy Tier |
| :--- | :--- | :---: | :--- |
| *(omitted)* or `CPU` | ~2 vCPU, ~13 GB RAM | `0.07` | Standard |
| `CPU+hm` | ~8 vCPU, ~51 GB RAM | `0.14` | Standard |
| `T4` | T4 15 GB VRAM, 13 GB RAM | `1.13` | Standard |
| `T4+hm` | T4 15 GB VRAM, 51 GB RAM | `1.27` | Standard |
| `L4` | L4 24 GB VRAM, 53 GB RAM | `1.62` | Standard |
| `V5E1` | TPU v5e1, 16 GB HBM | `3.03` | High-burn (`allow_high_burn=true`) |
| `V6E1` | TPU v6e1, 32 GB HBM | `3.90` | High-burn (`allow_high_burn=true`) |
| `A100` | A100 40 GB VRAM | `5.35` | High-burn (`allow_high_burn=true`) |
| `A100+hm` | A100 80 GB VRAM (High-RAM) | `7.15` | High-burn (`allow_high_burn=true`) |
| `G4` | RTX PRO 6000 96 GB VRAM | `8.80` | High-burn (`allow_high_burn=true`) |
| `H100` | H100 80 GB VRAM | `18.05` | High-burn (`allow_high_burn=true`) |

## Runtime & Budget Guardrails

- **Auth & Environment:** Global `colab` flags (`--auth`, `--config`) always precede subcommands (optional `colab_budget.py` additionally accepts `--state-dir`); `AGY_STRIPPED_ENV_VARS` proxy/CA variables are stripped before every CLI call so Jupyter WebSocket upgrades succeed.
- **Fail-Fast vs. Transient Capacity Polling:** Invalid Colab SKUs, OAuth/authentication errors, anti-abuse circuit-breaker responses, reserve/budget exhaustion, and policy violations (`allowed_gpus`, `allow_high_burn`) fail immediately without polling. Transient capacity refusals (HTTP 412/503, quota/capacity limits, timeouts, WebSocket drops) are retried round-robin across the requested pool by `LeaseManager` with polite jittered backoff (`15s -> 30s -> 60s -> 120s -> 240s -> 360s -> 480s -> 600s` cap, `±15%` jitter).
- **Zero-Cost & Zero-TTL Waiting:** While `WAITING_FOR_CAPACITY`, Colab burns `0.00 CCU` and loses `0s` of lease TTL (`created_at` is set only when the VM becomes `ACTIVE`).
- **Single-Probe CCU Watchdog:** Active leases run a single-probe watchdog (`colab usage` natively, or `log-probe` when optional `WEAVE_COLAB_BUDGET_SCRIPT` is configured) per tick and trigger immediate PGID stop + `colab stop` when `balance <= max(policy_reserve, plan_reserve)` or `spent >= max_ccu`.
- **Zero-Leak Teardown:** Every CLI subprocess uses `ProcessRegistry` (`Popen(start_new_session=True)`). `request_stop()` kills PGIDs mid-provision, skips post-cancel downloads, and still tears down pending VMs.

## Staging, Detached Runs & Preemption Recovery

- **Chunked Sync & Cache:** Transfers above `10 MiB` split into `<=12 MiB` SHA-256 verified parts; `cache_sha256` hits `/content/.weave_cache/datasets/<sha256>` without re-uploading.
- **Detached Supervisor:** `colab exec --timeout 0` launches `supervisor.py --daemon` (`os.setsid()`). WebSocket drops (`Connection was lost`) never kill training; `poll()` and `tail_logs(offset)` reconnect and read `state.json` and `job.log`.
- **Atomic Checkpoints & Preemption Recovery:** Write checkpoints to `.tmp`/`.part` files first, flush/fsync, then `os.replace()` into your checkpoint directory. On VM `PREEMPTED`, `weave exec` preserves the verified `K=2` local checkpoint mirror and reports `PREEMPTED` so you can re-submit `weave exec` with the preserved local mirror uploaded to resume training on a replacement VM.
