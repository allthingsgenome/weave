<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo-dark.png" />
    <source media="(prefers-color-scheme: light)" srcset="assets/logo.png" />
    <img src="assets/logo.png" alt="Weave" width="520" />
  </picture>
</p>

<p align="center">
  <strong>An autonomous virtual research laboratory that leaves scientific decisions to the model<br />and enforces experimental integrity in OS and host boundaries.</strong>
</p>

<p align="center">
  <a href="#architecture">Architecture</a> ·
  <a href="#installation--prerequisites">Installation</a> ·
  <a href="#quickstart">Quickstart</a> ·
  <a href="#guides">Guides</a> ·
  <a href="#web-dashboard">Web Dashboard</a> ·
  <a href="#cli-reference">CLI Reference</a> ·
  <a href="#extending-weave">Extending Weave</a> ·
  <a href="#implemented-tasks">Implemented Tasks</a> ·
  <a href="#public-models-built-with-weave">Models Built with Weave</a>
</p>

---

## Why Weave?

Most autonomous ML research harnesses fail at one of two extremes. Rigid search pipelines lock capable models inside narrow templates, hand-coded heuristics, and arbitrary timeouts that prevent real scientific iteration. Open-ended agent loops go too far in the other direction, relying on prompt instructions to prevent validation leakage, metric gaming, silent dataset contamination, or runaway cloud GPU bills.

Built on Microsoft's [FreeHand](https://github.com/microsoft/FreeHand) thesis, **Weave** resolves this tension by giving the model genuine scientific agency while enforcing every integrity guarantee mechanically at the OS and host boundary. Agents get a full shell, an isolated git worktree, pluggable remote GPU connectors, and domain-specific diagnostic meters, while validation labels, statistical grading, hash-chained lab records, and compute budgets live strictly outside the agent's reach:

| What the Model Owns | What the Host Lab Enforces |
| :--- | :--- |
| Hypotheses, architectures, code, and self-managed context | 3-Zone OS mount-namespace isolation (`bubblewrap` / `Apptainer`) |
| General shell access inside an isolated git worktree | Blinded evaluation with sealed validation/test labels (`python -I`) |
| Compute escalation within policy caps (`local`, `local_gpu`, `slurm`, `colab`, `ssh`) | Unconditional host `/tmp` & `/var/tmp` protection (never touches `tmux`) |
| Experiment decisions (`keep`, `pivot`, `discard`, `stop`) | Immutable SHA-256 hash-chained ledger and hard eval/budget ceilings |
| Optional Phase 0 simple baselines (`auto_baseline` anchor) | Write-ahead global lease tracking and periodic checkpoint mirroring |

---

## Architecture

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/architecture-dark.png" />
    <source media="(prefers-color-scheme: light)" srcset="assets/architecture.png" />
    <img src="assets/architecture.png" alt="Weave 3-Zone Architecture" width="100%" />
  </picture>
</p>

Weave integrates five modular components connected via lazy Python entry points:

- **Compute Connectors (`weave.connectors`)** — Uniform 7-verb protocol across `local`, `local_gpu` (exclusive `flock` GPU pinning), `slurm` (multi-partition/QoS fallback + hardened Apptainer eval), `colab`, and `ssh` (`SshTarget.from_env()`, defaulting to user-private `~/.weave_remote`), with warm GPU workers, parallel cluster replay, single-container Colab batch GPU pool probing, detached supervision, chunked SHA-256 sync, checkpoint mirroring with preemption recovery, native `colab usage` budget watchdogs, write-ahead global leases (`~/.weave/global_leases.db`), and plugin hooks (`gpu_catalog`, Zone 2 `docs_path`, `supports_parallel_replay`).

- **Agent Layer (`weave.agents`)** — Built-in FreeHand direct-API runtime (`freehand_api` for OpenAI, Anthropic, and Gemini) plus external CLI adapters (`agy`, `claude`, `codex`, `freehand`) supporting single-branch research and Coordinator-directed **portfolio exploration** (`--branches >= 2`, `--portfolio-schedule sync|async`, `--min-evals-before-prune`, heterogeneous `--branch-model-tier`, multi-parent `--parents` crossover forks, host-verified `verified_evidence.md`, Zone 1 behavioral diversity metrics, and honest isolation-tier stamping).

- **Tasks (`weave.tasks`)** — Pluggable `TaskSpec` contract (`seq2function`, `seq2initiation`) pairing host-side split audits, clustered paired bootstrap, Scaled Benchmark Score (`SBS`), hard `eval_limits` (`metric_floors`/`metric_ceilings`/latency/checkpoint size), and Ladder/Thresholdout feedback gating with concise `<4 KB` agent briefs.

- **3-Zone Sandbox (`weave.sandbox`)** — Fail-closed `bubblewrap` and `Apptainer` (`--sandbox-sif` / `WEAVE_SANDBOX_SIF`) isolation with private `/tmp`, `systemd-run` cgroup caps, read-only overmounted `/workspace/.git`, a domain-allowlisted host egress proxy, and a Zone 1 LLM credential relay.

- **Research Lab (`weave.lab`)** — Per-campaign `LabDaemon` and `CampaignEngine` coordinating the UDS JSON-RPC broker, SQLite WAL state, dual raw/sanitized hash-chained ledgers, Zone 1 isolated git worktrees, live steering inbox (`weave steer` / `weave note`), host-only OOF-CV diversity ensembling (`weave ensemble`, including cross-island `--labs`), Stage 2 teacher→student distillation (`weave init --teachers` / `weave distill-label`), opt-in local prior architecture catalog (`weave catalog`), and blinded Zone 3 / remote GPU grading.

---

## Installation & Prerequisites

Weave targets **Linux (`x86_64` / `pixi` `linux-64`)** with **Python `>=3.12,<3.13`** and **[Pixi](https://pixi.sh)**:

- **Sandbox isolation (required):** [`bubblewrap`](https://github.com/containers/bubblewrap) (`bwrap`) with unprivileged user namespaces enabled, **or** [`Apptainer`](https://apptainer.org/) / Singularity with a `.sif` image (`--sandbox-sif` or `WEAVE_SANDBOX_SIF`; see [`containers/weave_sandbox_base.def`](containers/weave_sandbox_base.def)).
- **Optional host tools:** `systemd-run` (per-run cgroup memory/CPU limits), `nvidia-smi` / `WEAVE_LOCAL_GPUS` (for `local_gpu`), Slurm `sbatch`/`squeue`/`sacct`/`scancel` + `WEAVE_SLURM_SIF` or `WEAVE_SANDBOX_SIF` (for `slurm`), `rsync` + `ssh` (for `ssh` via `WEAVE_SSH_*`, defaulting to `~/.weave_remote`), and `colab` CLI or `WEAVE_COLAB_SIF` (for `colab`).
- **LLM credentials (`freehand_api`):** Export `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, or `GEMINI_API_KEY` (`GOOGLE_API_KEY`) on the host; keys are resolved strictly in Zone 1 and relayed over UDS so secrets never enter Zone 2.

```bash
git clone https://github.com/allthingsgenome/weave.git weave
cd weave
pixi install
pixi run weave doctor   # verifies Python, sandbox backend (bwrap or Apptainer + WEAVE_SANDBOX_SIF), systemd-run, entry points, and /tmp isolation
```

---

## Quickstart

### 1. Initialize a Lab

```bash
# Single-branch seq2function lab with eval_limits
pixi run weave init \
  --lab-id mpra-promoter-v1 \
  --task seq2function \
  --train /path/to/train.parquet \
  --val /path/to/val.parquet \
  --test /path/to/test.parquet \
  --primary-metric fragment_all.pearson_r \
  --allowed-backends local,colab \
  --max-val-evals 12 \
  --max-compute-budget 20.0 \
  --max-infer-s 30 \
  --max-ckpt-mb 512 \
  --metric-floor rc_consistency.pearson_r=0.80

# Multi-branch portfolio exploration (--branches >= 2, optional async slot-filling)
pixi run weave init \
  --lab-id initiation-portfolio-v1 \
  --task seq2initiation \
  --train /path/to/train.init.yaml \
  --val /path/to/val.init.yaml \
  --primary-metric epic.geom_mean \
  --task-config preset=epic \
  --branches 4 \
  --max-parallel-branches 2 \
  --portfolio-schedule async \
  --branch-spec "cnn: dilated residual CNN" \
  --branch-spec "unet: multiscale U-Net"
```

> Pass `--attach /path/to/repo --base-ref HEAD` to branch an isolated git worktree from an existing repository, `--workspace <path>` for a custom Zone 2 worktree path, or `--metric-ceiling <key>=<val>` for upper-bound `eval_limits` (`metric_floors`/`metric_ceilings`).

### 2. Optional Phase 0 Auto-Baseline

Build fast CPU-only simple baselines to anchor `auto_baseline`, then hand off a clean `HEAD` to research (defaults to `90m` / `6` evals, configurable at `weave init` via `--baseline-budget-min` / `--baseline-max-evals`):

```bash
pixi run weave baseline --lab-id mpra-promoter-v1 --agent freehand_api
```

### 3. Run & Steer Autonomous Research

```bash
pixi run weave run --lab-id mpra-promoter-v1 --agent freehand_api --web
# Portfolio mode with runtime concurrency & Coordinator model overrides (or Apptainer --sandbox-sif):
pixi run weave run --lab-id initiation-portfolio-v1 --max-parallel-branches 2 --coordinator-model gpt-4.1 --web
# Live non-blocking operator guidance & monotonic budget/eval top-ups while running:
pixi run weave note "Prioritize GC-normalized strand heads." --lab-id mpra-promoter-v1
pixi run weave steer --lab-id mpra-promoter-v1 --add-budget 10.0 --add-evals 6 --reason "validation curve improving"
```

> **Isolation tiers:** `freehand_api` runs under `tier_a_strict` (strict clean-room container isolation). External OAuth CLI adapters such as `--agent agy` run under `tier_b_external_oauth`, which stages read-only briefs/docs and blocks tool reads of Zone 1 and user customization dirs (`~/.gemini`, `~/.agents`, `~/.claude`), though host-loaded `agy` startup hooks/plugins cannot be suppressed without upstream CLI support; use `tier_a_strict` when strict clean-room isolation is required. See [`SECURITY.md`](SECURITY.md) for boundary details.

Inside Zone 2, the agent runs jobs, evaluates checkpoints, and commits decisions via the trusted host broker:

```bash
weave exec --backend colab --gpu L4 --detach --upload train.py --checkpoint-dir checkpoints -- python3 train.py
weave eval --checkpoint remote:/content/weave/checkpoints --backend colab --gpu L4
weave decide keep --eval-id 8 --promote --rationale "RC-equivariant head lifts validation r (+0.033)"
```

### 4. Ensemble, Distill, Catalog, Report & Sealed Test

```bash
pixi run weave status --lab-id mpra-promoter-v1
pixi run weave report --lab-id mpra-promoter-v1 --format both --out ./reports/mpra
pixi run weave eval-test --lab-id mpra-promoter-v1 --eval-id 8

# Host-only OOF-CV diversity ensembling & sealed ensemble replay:
pixi run weave ensemble --lab-id mpra-promoter-v1 --method caruana --max-members 5
pixi run weave eval-test --lab-id mpra-promoter-v1 --ensemble latest

# Publish a sanitized architecture prior and launch a Stage 2 compact distilled student lab:
pixi run weave catalog publish --lab-id mpra-promoter-v1 --tags mpra,cnn
pixi run weave init --lab-id mpra-student-v1 --train /path/to/train.parquet --val /path/to/val.parquet \
  --teachers mpra-promoter-v1 --catalog-priors auto --max-infer-s 10 --max-ckpt-mb 64

pixi run weave export-submission --lab-id initiation-portfolio-v1 --eval-id 8 --template-bed /path/to/template.test.bed.gz --output submission.txt.gz
pixi run weave reap
```

---

## Guides

- **[End-to-End Quickstart (`docs/quickstart.md`)](docs/quickstart.md)** — 5-minute local walkthrough generating a synthetic `seq2function` dataset, running `weave init` → `weave baseline` → `weave run --web` → `weave eval-test`, and launching multi-branch Portfolio Mode.
- **[Remote Compute & HPC Setup (`docs/remote-compute.md`)](docs/remote-compute.md)** — Configuring Google Colab GPUs (`WEAVE_COLAB_SIF`, native `colab usage` watchdogs, GPU pools), remote SSH GPU servers (`WEAVE_SSH_*`), local multi-GPU workstations (`local_gpu`), native Slurm HPC clusters (`slurm`, `WEAVE_SLURM_*`), Apptainer sandboxing on HPC/Ubuntu 24.04 (`WEAVE_SANDBOX_SIF`), and `weave reap`.
- **[Authoring Custom Tasks (`docs/custom-tasks.md`)](docs/custom-tasks.md)** — Implementing and registering a new `TaskSpec` domain pack, optional Portfolio Mode diversity hooks, `<4 KB` agent briefs, and anti-leakage checks.
- **[Authoring Custom Connectors (`docs/custom-connectors.md`)](docs/custom-connectors.md)** — Adding a new cloud or cluster backend (GCP, AWS, Modal, RunPod) via `ComputeConnector`, custom `gpu_catalog()`, `supports_parallel_replay`, and Zone 2 `/lab/compute/` `docs_path`.

---

## Web Dashboard

Launch the local, token-authenticated `weave web` dashboard on `127.0.0.1` alongside a run (`--web`) or standalone at any time:

```bash
pixi run weave web --lab-id mpra-promoter-v1 --port 8765
```

Open the printed tokenized `http://127.0.0.1:8765/?token=...` URL in your browser to monitor live single-branch or multi-branch portfolio trajectories, the Portfolio Efficiency Scorecard, multi-axis evaluation receipts, hash-chained ledger records, live steering and budget/eval top-ups, active leases, and egress audits.

---

## CLI Reference

| Command | Role | Description |
| :--- | :--- | :--- |
| `weave clean-splits` | Host | Drop leaky train rows (exact, RC, group, chrom, MinHash) against a frozen validation split |
| `weave init` | Host | Seal splits, audit leakage fail-closed, write `policy.json`, create isolated worktree |
| `weave baseline` | Host | Run CPU-only Phase 0 Auto-Baseline to anchor `auto_baseline` |
| `weave run` | Host | Launch continuous or episodic autonomous research (optional `--web`) |
| `weave resume` | Host | Resume a lab with optional audited compute-budget or val-eval top-ups |
| `weave exec` | Agent | Run sync or detached compute jobs (`status`, `logs`, `cancel`, `--fresh-lease`) with checkpoint mirroring |
| `weave eval` | Agent | Submit a checkpoint or predictions for blinded Zone 1/Zone 3 or remote evaluation |
| `weave decide` | Agent | Record `keep`, `pivot`, `discard`, or `stop` with git checkpoint/rollback |
| `weave portfolio` | Coordinator | Create/fork/crossover (`--parents`) or prune branches, allocate rounds, write shared findings |
| `weave ensemble` | Host | Build SHA-256-verified OOF-CV diversity ensembles (`caruana`, `simplex`, `equal`) within a lab or across islands (`--labs`) |
| `weave distill-label` | Host | Label an unlabeled augmented sequence pool in Zone 3 using verified teachers (mean + epistemic std) |
| `weave catalog` | Host | Publish, list, inspect, and remove sanitized local prior architectures (`~/.weave/catalog/`) |
| `weave note` | Host | Send an audited non-blocking human steering note to a live `LabDaemon` |
| `weave steer` | Host | Send a steering note and/or monotonic budget/eval top-up to a live `LabDaemon` |
| `weave eval-test` | Host | Replay an archived evaluation (`--eval-id`) or ensemble (`--ensemble`) against sealed test/OOD suites |
| `weave export-submission` | Host | Quantize, validate, and export EPIC `.txt.gz` (and optional `.bed.gz`) submissions |
| `weave status` | Host / Agent | Show policy, anchors, best eval, budgets, leases, mirrors, and integrity |
| `weave report` | Host | Export self-contained Markdown and/or JSON campaign reports |
| `weave web` | Host | Start the localhost `weave web` dashboard (with session cookie + CSRF protection) |
| `weave doctor` | Host | Probe sandbox backends (`bwrap --unshare-all`, `apptainer`), assets, entry points, and `/tmp` guards |
| `weave reap` | Host | Reconcile `global_leases.db` and terminate orphaned or expired leases (`--lab-home`, `--dry-run`) |

---

## Extending Weave

Register new domain tasks (see [Authoring Custom Tasks](docs/custom-tasks.md)), compute backends (see [Authoring Custom Connectors](docs/custom-connectors.md)), or agent harnesses via standard `entry-points` in [`pyproject.toml`](pyproject.toml):

```toml
[project.entry-points."weave.tasks"]
my_domain = "my_pkg.task:TASK"              # implements weave.tasks.base.TaskSpec

[project.entry-points."weave.connectors"]
my_cloud = "my_pkg.cloud:CloudConnector"    # implements weave.connectors.base.ComputeConnector

[project.entry-points."weave.agents"]
my_agent = "my_pkg.agent:MyAgentAdapter"    # implements weave.agents.base.AgentAdapter
```

---

## Implemented Tasks

Weave currently ships with two genomics task packs (new domains can be added via `weave.tasks` entry points):

- **`seq2function`** — Predicts scalar or multi-target regulatory activity from DNA/RNA sequences (e.g., promoter/enhancer MPRAs, STARR-seq, variant effect assays). Hill-climbs held-out prediction accuracy (`fragment_all.pearson_r` by default) while tracking strand balance, reverse-complement consistency, variant (`alt − ref`) effects, calibration, and homology leakage.

- **`seq2initiation`** — Predicts base-resolution (1 bp), strand-specific transcription initiation profiles from DNA (e.g., csRNA-seq, PRO-cap, CAGE, GRO-cap). Hill-climbs combined shape and magnitude accuracy (`profile.geom_mean` or `epic.geom_mean` for EPIC benchmarks) while enforcing reverse-complement equivariance, repeat soft-masking, and contig-level split separation.

---

## Public Models Built with Weave

- **[Helixa](https://github.com/allthingsgenome/helixa)** (Hugging Face Weights: [K562](https://huggingface.co/allthingsgenome/helixa-k562)) — Open-source PyTorch package, CLI, and `safetensors` model family for quantitative human promoter activity prediction, variant effect scoring, and nucleotide-resolution regulatory grammar discovery. Built using Weave's `seq2function` lab, its compact **517k-parameter** fragment-native hybrid CNN–Transformer (`HelixaNet`, 5-fold ensemble) outperforms the larger published 5-fold PARM baseline (742k params/fold) across all four GSE301246 K562 benchmarks — including held-out test fragment Pearson *r* (**0.872** vs. 0.836), saturated mutagenesis ISM (**0.418** vs. 0.399), motif insertion grammar (**0.421** vs. 0.166), and synthetic promoters (Spearman *ρ* **0.773** vs. 0.739).

---

## License & Security

Released under the [MIT License](LICENSE). See [`SECURITY.md`](SECURITY.md) for responsible disclosure and 3-Zone security architecture details.
