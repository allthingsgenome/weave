---
name: weave-setup
description: >-
  Use when preparing raw datasets, designing leakage-free splits, choosing lab
  paths, compute connectors, metrics, feedback modes, or budgets before weave
  init, or onboarding a new domain not covered by existing Weave tasks.
---

# Weave Lab Setup & Data Ingestion

Host onboarding before Zone 2 exists: probe first, interview step-by-step via `ask_question`, stage leak-free splits outside the repo, and verify `weave init`.

## 1. Probe First

Before asking, inspect:
- `pixi run weave doctor --json` (sandboxes, Colab `.sif`/budget, registered `tasks`/`connectors`/`agents`).
- Raw files (format, rows, cols, dtypes, `NaN`/`±inf`, dup/RC overlap, targets, size).
- Target repo (`git status`, tracked data) if `--attach` is planned.

## 2. Select Mode & Interview Step-by-Step

- **Mode 1 (`seq2function`, `seq2initiation`, etc.):** Fits a registered task.
- **Mode 2 (New `TaskSpec`):** New modalities/audits/metrics (Perturb-seq, protein fitness, ADMET); read `references/taskspec-scaffolding.md` first.

Resolve all **5 mandatory areas** interactively:
1. Post a short factual probe summary (tooling, Colab balance, schema, pitfalls) — never batch questions in text.
2. Ask **one question per call** in dependency order via `ask_question` (single-item array; plain text only if unavailable).
3. Offer 2–4 concrete options with the best choice first prefixed `(Recommended)` (UI adds numbering + `Other`).
4. Probe checkable facts instead of asking; never skip unresolved areas to assume defaults.

| Area | Decisions to Confirm |
| :--- | :--- |
| **Splits & OOD** | Scale/subset, group axis (chrom, locus, homology, donor/rep, perturbation), col map, dup/`NaN`/`±inf` policy, `--test`, `--ism`, `--motif-grammar`, `--synthetic`, `--ood name=path`. |
| **Lab Paths** | Zone 1 (`--labs-root`/`--lab-home`), Zone 2 (`--workspace` or `--attach <repo> --base-ref <ref>`), disk quota. Never `/tmp` or `/var/tmp`. |
| **Connectors** | `--allowed-backends` (`local`,`local_gpu`,`slurm`,`colab`,`ssh`), `--allowed-gpus`, `--allow-high-burn`, `--max-compute-budget`, `--reserve-budget`, `--budget-unit`, `--checkpoint-sync-min`, `--idle-reap-min`. Report Colab balance; `local_gpu` uses `nvidia-smi`/`WEAVE_LOCAL_GPUS`; `slurm` needs `WEAVE_SLURM_*` + `WEAVE_SLURM_SIF`/`WEAVE_SANDBOX_SIF` for blinded eval; `ssh` needs `SshTarget` (`WEAVE_SSH_HOST`). |
| **Metrics & Policy** | `--primary-metric` + direction, `--reference-score`, `--max-val-evals`, `eval_limits` (`--max-infer-s`, `--max-ckpt-mb`, `--metric-floor`, `--metric-ceiling`), portfolio (`--branches >= 2`, `--portfolio-schedule sync|async`, `--coordinator-wake-every`, `--min-evals-before-prune`, `--branch-model-tier`), optional `--teachers`/`--catalog-priors`, `--feedback-mode` (`full`\|`ladder`\|`thresholdout`), `--eval-isolation-mode` (`strict-blind`\|`public-val-inputs`), `--egress-profile` (`offline`\|`packages-only`\|`packages+literature`\|`packages+literature+hf`\|`open`), `--agent`/provider. |
| **Phase 0 & Brief** | Run CPU-only `weave baseline` first? Scope (`--user-prompt`). (Mode 2: gotchas for `<4 KB` `brief.md`.) |

## 3. Stage, Scaffold & Verify

1. Stage leak-free splits to a **non-`/tmp` dir outside `--attach` repo** (`<labs-root>/staging/<lab-id>/`) via `weave clean-splits` (or `TaskSpec.prepare_dataset`); assert zero leakage.
2. **Minimal starter:** Never pre-bake a ConvNet, transformer, or tuned `train.py`; leave modeling to `weave baseline`/`weave run`.
3. **Mode 2 only:** Build `src/weave/tasks/<name>/` per `references/taskspec-scaffolding.md` (never edit `src/weave/lab/`), register `weave.tasks` entry point, run `pixi install` (never `pip`), pass `test_import_dag.py` + task tests.
4. For `--attach`, verify `git ls-tree -r --name-only <base-ref>` has zero raw tables, val labels, or test files.
5. Run `pixi run weave init ...` (omit unset optional cols), verify intact SHA-256 chain via `pixi run weave status --lab-id <id> --labs-root <root>`, and hand off `weave baseline`, `weave run --web`, `weave ensemble`, `weave eval-test`, and `weave reap`.

## Red Flags (Refuse & Correct)

- **Batching/skipping areas:** Never dump multiple areas in one turn or assume defaults; ask one `ask_question` at a time.
- **`/tmp` or `/var/tmp` paths:** Fail-closed (protects host `tmux`); require persistent paths.
- **Splitting inside `--attach` repo:** Leaks labels into Zone 2 `HEAD`.
- **Pre-baked strong `train.py`:** Breaks FreeHand and `auto_baseline`.
- **Editing `src/weave/lab/` or forcing `seq2function`:** Breaks AST DAG/DNA audits; use Mode 2.
