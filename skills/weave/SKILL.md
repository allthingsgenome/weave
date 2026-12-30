---
name: weave
description: >-
  Operate Weave virtual research laboratories across host setup and lifecycle
  (clean-splits, init, baseline, run, resume, note, steer, ensemble,
  distill-label, catalog, eval-test, export-submission, status, report, web,
  doctor, reap) and sandboxed research cycles (exec, eval, decide, portfolio,
  status) under 3-zone OS isolation.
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
- Optional read-only mounts when active: `/lab/shared/` (portfolio shared findings & verified evidence), `/lab/parents/<id>/` (multi-parent crossover snapshots), and `/lab/priors/` (staged local prior catalog).

Sandboxed commands delegate to the host daemon over `/run/weave/broker.sock`:
- `weave exec [--backend local|local_gpu|slurm|colab|ssh] [--gpu SHAPE] [--min-vram-gb N] [--acquire-timeout S] [--detach] [--fresh-lease] [--upload PATH] [--download PATH] [--checkpoint-dir DIR] -- <cmd...>`: execute commands within policy backend, GPU, and compute budget caps. Detached runs expose `weave exec status|logs|cancel <job_id>`.
- `weave eval [--checkpoint DIR] [--preds PATH] [--phase baseline|research] [--backend local|local_gpu|slurm|colab|ssh] [--gpu SHAPE] [--min-vram-gb N] [--acquire-timeout S] [--oof-score SCORE] [--separate-eval-vm] [--json]`: grade `predict.py` against Zone 1 sealed validation labels and archive code, checkpoint, and lockfiles (`pixi.lock`, `requirements.txt`).
- `weave decide <keep|pivot|discard|stop> [--eval-id N] [--promote] --rationale "..."`: commit or reset tracked worktree edits while preserving `memory/`, `.weave_agent/`, and local virtualenvs.
- `weave portfolio <create-branch|allocate-round|prune-branch|write-shared-findings|status>`: Coordinator-only portfolio controls (supporting `--parents`, `--model`, `--model-tier`, `--max-turns`, `--time-limit-s`).
- `weave status [--json]`: inspect budgets, visible best evaluation, anchors, and active leases.

Write checkpoints to a `.tmp` or `.part` file first and atomically replace into `--checkpoint-dir` so periodic local mirroring and `PREEMPTED` auto-resume (`WEAVE_RESUME_DIR`) never capture partial weights. Symlinks are rejected inside code snapshots, checkpoints, and staged transfers.

## Host Operator Commands

- `weave clean-splits --train <raw> --val <val> --out <clean>`: host staging utility dropping leaky train rows (exact, RC, group, chrom, MinHash homology) against a frozen validation split.
- `weave init --lab-id <id> --train <path> --val <path> [--attach <repo>]`: validate splits fail-closed (`--strand-aware` for directional assays), anchor `policy.json` + `policy.sha256` and the `trivial` floor in Zone 1, and create an isolated worktree. Supports `eval_limits` (`--max-infer-s`, `--max-ckpt-mb`, `--metric-floor`, `--metric-ceiling`), portfolio mode (`--branches >= 2`, `--max-parallel-branches`, `--portfolio-schedule sync|async`, `--coordinator-wake-every`, `--min-evals-before-prune`, `--branch-model-tier`, `--branch-spec`), Stage 2 distillation (`--teachers`, `--teacher-extra-inputs`, `--teacher-parallel-workers`, `--teacher-prefer-oof`), and `--catalog-priors`.
- `weave baseline --lab-id <id> [--agent freehand_api] [--sandbox-sif PATH]`: run optional CPU-only, constrained-egress Phase 0 Auto-Baseline to anchor `auto_baseline`.
- `weave run` / `weave resume --lab-id <id> [--agent freehand_api] [--session-mode auto|continuous|episodic] [--web] [--max-parallel-branches N] [--portfolio-schedule sync|async] [--coordinator-wake-every N] [--coordinator-model MODEL] [--sandbox-sif PATH]`: run or resume autonomous research (`weave resume` adds audited `--add-budget` / `--add-evals` top-ups).
- `weave note "<msg>" --lab-id <id>` and `weave steer --lab-id <id> [--note "..."] [--add-budget X] [--add-evals N]`: inject live non-blocking guidance or monotonic budget/eval top-ups into a running `LabDaemon`.
- `weave ensemble [--lab-id <id> | --labs a,b] --method caruana|simplex|equal --max-members 5`: build SHA-256-verified (`spec_sha256`) OOF-CV diversity ensembles strictly in Zone 1 (single-lab or cross-island).
- `weave distill-label --teachers <src> --inputs <path> (--lab-id <id> | --out <dir>) [--teacher-backend local|local_gpu|slurm|colab|ssh] [--teacher-parallel-workers N]`: label an unlabeled augmented sequence pool in Zone 3 using verified teachers.
- `weave catalog <publish|list|inspect|remove>`: manage sanitized local prior architectures (`~/.weave/catalog/`).
- `weave eval-test --lab-id <id> (--eval-id <n> | --ensemble latest) [--suite name=path] [--backend local|local_gpu|slurm|colab|ssh] [--gpu SHAPE] [--parallel-workers N] [--allow-over-budget]`: replay an archived evaluation or ensemble against sealed test/OOD suites host-side.
- `weave export-submission --lab-id <id> --eval-id <n> --template-bed <bed.gz> --output <out.txt.gz>`: quantize, validate, and export EPIC submissions.
- `weave status`, `weave report --format md|json|both`, `weave web`, `weave doctor`, and `weave reap [--dry-run]`: verify policy/ledger SHA-256 chains, launch the localhost dashboard, probe `bwrap`/`apptainer`/Colab readiness, export reports, and terminate orphaned leases in `global_leases.db`.
