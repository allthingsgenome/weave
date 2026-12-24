---
name: weave
description: >-
  Operate Weave virtual research laboratories across host setup (init, baseline,
  run, eval-test, status, report, doctor, reap) and sandboxed research cycles
  (exec, eval, decide, status) under 3-zone OS isolation.
---

# Weave Research Laboratory

Weave separates trusted host grading and accounting (**Zone 1**) from the sandboxed research bench (**Zone 2**) and networkless validation inference (**Zone 3**).

## Zone 2 Bench Layout & Broker Commands

Inside a running campaign, the workspace and read-only lab mounts expose:
- `/workspace`: writable isolated git worktree (`memory/`, `.weave_agent/`, local `.pixi`/`.venv`).
- `/lab/data/train`: read-only training split (`train.parquet`, `example_submission.parquet`, `dataset_meta.json`).
- `/lab/records`: read-only evaluation receipts, `anchors.json`, `results.tsv`, and hash-chained ledger (sanitized in `ladder`/`thresholdout` modes).
- `/lab/task/brief.md` and `/lab/compute/README.md`: read-only task contract and compute connector manuals.
- `/lab/data/val_inputs`: mounted only when initialized with `--eval-isolation-mode public-val-inputs`.

Sandboxed commands delegate to the host daemon over `/run/weave/broker.sock`:
- `weave exec [--backend local|colab|ssh] [--gpu SHAPE] [--detach] [--upload PATH] [--download PATH] [--checkpoint-dir DIR] -- <cmd...>`: execute commands within policy backend, GPU, and compute budget caps. Detached runs expose `weave exec status|logs|cancel <job_id>`.
- `weave eval [--checkpoint DIR] [--preds PATH] [--phase baseline|research] [--backend local|colab|ssh] [--gpu SHAPE] [--oof-score SCORE] [--separate-eval-vm] [--json]`: grade `predict.py` against Zone 1 sealed validation labels and archive code, checkpoint, and lockfiles (`pixi.lock`, `requirements.txt`).
- `weave decide <keep|pivot|discard|stop> [--eval-id N] [--promote] --rationale "..."`: commit or reset tracked worktree edits while preserving `memory/`, `.weave_agent/`, and local virtualenvs.
- `weave status [--json]`: inspect budgets, visible best evaluation, anchors, and active leases.

Write checkpoints to a `.tmp` or `.part` file first and atomically replace into `--checkpoint-dir` so periodic local mirroring and `PREEMPTED` auto-resume (`WEAVE_RESUME_DIR`) never capture partial weights. Symlinks are rejected inside code snapshots, checkpoints, and staged transfers.

## Host Operator Commands

- `weave clean-splits --train <raw> --val <val> --out <clean>`: host staging utility dropping leaky train rows (exact, RC, group, chrom, MinHash homology) against a frozen validation split.
- `weave init --lab-id <id> --train <path> --val <path> [--attach <repo>]`: validate splits fail-closed (no exact, RC, group, chromosome, or MinHash homology leakage; `--strand-aware` for directional assays), anchor `policy.json` + `policy.sha256` and the `trivial` floor in Zone 1, and create an isolated worktree.
- `weave baseline --lab-id <id> [--agent freehand_api]`: run optional CPU-only, constrained-egress Phase 0 Auto-Baseline to anchor `auto_baseline`.
- `weave run --lab-id <id> [--agent freehand_api] [--session-mode auto|continuous|episodic]`: run autonomous research within `max_val_evals` and `max_compute_budget`.
- `weave eval-test --lab-id <id> --eval-id <n> [--suite name=path]`: replay an archived evaluation against sealed OOD suites host-side.
- `weave status`, `weave report --format md|json|both`, `weave doctor`, and `weave reap [--dry-run]`: verify policy/ledger SHA-256 chains, probe `bwrap`/`apptainer`/Colab readiness, export reports, and terminate orphaned leases in `global_leases.db`.
