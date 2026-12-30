# Weave Quickstart (5-Minute Local Walkthrough)

This guide walks through a complete local end-to-end Weave run on a small synthetic `seq2function` dataset—from environment verification and lab initialization through Phase 0 Auto-Baseline, autonomous research with `weave web`, sealed test replay, and cleanup.

---

## 1. Install & Verify Your Environment

Weave targets **Linux (`x86_64`)** with **Python 3.12** and **[Pixi](https://pixi.sh)**. You need either `bubblewrap` (`bwrap`) with unprivileged user namespaces enabled, or `Apptainer` with a sandbox `.sif` image (see [Remote Compute & HPC Setup](remote-compute.md#5-hpc--ubuntu-2404-apptainer-sandboxing)).

```bash
git clone https://github.com/allthingsgenome/weave.git weave
cd weave
pixi install
pixi run weave doctor
```

`weave doctor` checks Python, sandbox isolation (`bwrap` or `Apptainer` + `WEAVE_SANDBOX_SIF`), host `/tmp` non-interference, optional tools (`systemd-run`, `tmux`, `rsync`), and registered entry points.

Export an LLM API key for the built-in Zone 1 `freehand_api` runtime (secrets stay strictly in Zone 1 and are relayed over a Unix domain socket—never exposed inside the Zone 2 sandbox):

```bash
# Export whichever provider you want to use:
export OPENAI_API_KEY="sk-..."      # default provider: openai
# export ANTHROPIC_API_KEY="sk-ant-..."
# export GEMINI_API_KEY="AIza..."   # or GOOGLE_API_KEY
```

---

## 2. Generate a Clean Synthetic Dataset

Weave's `weave init` audits train/validation splits **fail-closed** for exact duplicates, reverse-complement overlap, shared locus/group IDs (`feat_id`), shared chromosomes (`chrom`), and k-mer MinHash homology.

Run the snippet below to generate a small, leakage-free synthetic `seq2function` dataset where activity correlates with GC content and a short TATA-like motif:

```bash
pixi run python - <<'PY'
from pathlib import Path
import numpy as np
import pandas as pd

out = Path("./demo_data")
out.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(42)
bases = np.array(list("ACGT"))

def make_split(n: int, chroms: list[str], prefix: str) -> pd.DataFrame:
    rows = []
    for i in range(n):
        seq = "".join(rng.choice(bases, size=120))
        gc = (seq.count("G") + seq.count("C")) / len(seq)
        motif = 1.0 if "TATAAA" in seq or "TTTATA" in seq else 0.0
        y = 3.0 * gc + 0.8 * motif + float(rng.normal(0.0, 0.08))
        rows.append(
            {
                "row_id": f"{prefix}_{i:04d}",
                "sequence": seq,
                "feat_id": f"{prefix}_locus_{i // 2:04d}",
                "chrom": chroms[i % len(chroms)],
                "sense": "+" if i % 2 == 0 else "-",
                "activity": y,
            }
        )
    return pd.DataFrame(rows)

make_split(240, ["chr1", "chr2"], "tr").to_parquet(out / "train.parquet", index=False)
make_split(80, ["chr3"], "va").to_parquet(out / "val.parquet", index=False)
make_split(80, ["chr4"], "te").to_parquet(out / "test.parquet", index=False)
print("Wrote synthetic splits to", out.resolve())
PY
```

> **Tip for real datasets:** If your raw training table has rows that overlap your frozen validation split, run `pixi run weave clean-splits --train raw_train.parquet --val val.parquet --out clean_train.parquet` first to drop leaky rows with an audited SHA-256 cleaning manifest.

---

## 3. Initialize a Lab (`weave init`)

Initialize a local CPU lab with hard ceilings on validation evaluations, inference latency, checkpoint size, and reverse-complement consistency:

```bash
pixi run weave init \
  --lab-id demo-s2f \
  --task seq2function \
  --train ./demo_data/train.parquet \
  --val ./demo_data/val.parquet \
  --test ./demo_data/test.parquet \
  --target-cols activity \
  --primary-metric fragment_all.pearson_r \
  --allowed-backends local \
  --egress-profile offline \
  --max-val-evals 6 \
  --baseline-budget-min 10 \
  --baseline-max-evals 2 \
  --max-infer-s 30 \
  --max-ckpt-mb 256 \
  --metric-floor rc_consistency.pearson_r=0.80
```

What `weave init` creates on disk:
- **Zone 1 (`~/.weave/labs/demo-s2f/`):** `policy.json` (plus `policy.sha256`), sealed validation/test labels, row permutations, SQLite WAL state (`lab.db`), and isolated git metadata. Never mounted into the agent sandbox.
- **Zone 2 (`~/.weave/labs/demo-s2f/worktree/`):** Isolated git worktree seeded with starter `train.py` and `predict.py` templates (override location with `--workspace <path>`, or branch from an existing repo with `--attach <repo> --base-ref HEAD`).

---

## 4. Run Phase 0 Auto-Baseline (`weave baseline`)

Phase 0 runs an environment-constrained CPU baseline session to anchor `auto_baseline` for Scaled Benchmark Score (`SBS`) without polluting the research branch's `HEAD`. Defaults are `90` minutes / `6` evaluations (overridden to `10m / 2 evals` above via `--baseline-budget-min` and `--baseline-max-evals`):

```bash
pixi run weave baseline \
  --lab-id demo-s2f \
  --agent freehand_api \
  --egress-profile offline
```

*(Pass `--provider anthropic --model claude-sonnet-4-5` or `--provider gemini --model gemini-2.5-pro` if you exported a non-OpenAI key.)*

---

## 5. Run & Steer Autonomous Research (`weave run`)

Launch the autonomous research campaign alongside the live localhost dashboard:

```bash
pixi run weave run \
  --lab-id demo-s2f \
  --agent freehand_api \
  --web
```

Open the tokenized `http://127.0.0.1:8765/?token=...` URL printed at startup to monitor live validation trajectories, multi-axis receipts, Pareto efficiency, and hash-chained ledger entries.

While a campaign is running, you can inject audited non-blocking guidance or monotonic budget/eval top-ups from another terminal without restarting the agent:

```bash
pixi run weave note "Try a lightweight k-mer + CNN hybrid with reverse-complement pooling." --lab-id demo-s2f
pixi run weave steer --lab-id demo-s2f --add-evals 4 --reason "validation score still climbing"
```

---

## 6. Inspect, Report, Sealed Test Replay & Cleanup

After the campaign finishes (or stops cleanly):

```bash
# Inspect current best eval, anchors, ledger integrity, and leases
pixi run weave status --lab-id demo-s2f

# Export self-contained Markdown + JSON campaign summary
pixi run weave report --lab-id demo-s2f --format both --out ./reports/demo_s2f

# Replay your best archived eval ID (e.g. --eval-id 3) against sealed test / OOD suites
pixi run weave eval-test --lab-id demo-s2f --eval-id 3

# Verify zero orphaned leases remain
pixi run weave reap --dry-run
```

---

## 7. Scaling Up: Multi-Branch Portfolio Mode

To explore multiple genuinely distinct model families in parallel under a Coordinator agent (with successive halving, behavioral diversity tracking, and shared findings), pass `--branches >= 2` at `weave init`:

```bash
pixi run weave init \
  --lab-id demo-portfolio \
  --task seq2function \
  --train ./demo_data/train.parquet \
  --val ./demo_data/val.parquet \
  --test ./demo_data/test.parquet \
  --target-cols activity \
  --primary-metric fragment_all.pearson_r \
  --allowed-backends local \
  --egress-profile offline \
  --max-val-evals 12 \
  --branches 3 \
  --max-parallel-branches 2 \
  --portfolio-schedule async \
  --branch-spec "kmer: regularized k-mer ridge/GBM model" \
  --branch-spec "cnn: reverse-complement equivariant 1D CNN" \
  --branch-spec "hybrid: motif-stem + residual dilated blocks"

pixi run weave run \
  --lab-id demo-portfolio \
  --agent freehand_api \
  --max-parallel-branches 2 \
  --web
```

In portfolio mode, `--portfolio-schedule async` refills freed slots immediately without waiting for slow siblings (optionally add `--coordinator-wake-every N`, `--min-evals-before-prune N`, and repeatable `--branch-model-tier tier=model` for heterogeneous frontier + sprint branches). The Coordinator can also bound sprint rounds with `--max-turns` / `--time-limit-s` and fork multi-parent crossovers via `weave portfolio create-branch --parents primary,secondary` (mounting secondary parents read-only at `/lab/parents/<id>/`). For multi-island cluster runs on `local_gpu` or `slurm`, combine top models across labs with `weave ensemble --labs island-a,island-b` (see [Remote Compute & HPC Setup](remote-compute.md)).

---

## 8. Ensembling, Stage 2 Distillation & Local Prior Catalog

After a portfolio (or single-branch) campaign produces diverse models, you can blend them strictly in Zone 1, replay the ensemble on sealed test data, publish sanitized winning code to your local prior catalog, and distill the ensemble into a compact Stage 2 student:

```bash
# 1. Host-only OOF-CV diversity ensembling (caruana | simplex | equal)
pixi run weave ensemble --lab-id demo-portfolio --method caruana --max-members 5

# 2. Replay the full ensemble inside Zone 3 on sealed held-out test / OOD suites
pixi run weave eval-test --lab-id demo-portfolio --ensemble latest

# 3. Publish a sanitized code prior (no weights, datasets, or secrets) to ~/.weave/catalog/
pixi run weave catalog publish --lab-id demo-portfolio --tags seq2function,cnn
pixi run weave catalog list --task seq2function

# 4. Initialize a Stage 2 compact student lab with teacher soft targets (public train ONLY)
#    and read-only staged catalog priors at /lab/priors/INDEX.md
pixi run weave init \
  --lab-id demo-student \
  --task seq2function \
  --train ./demo_data/train.parquet \
  --val ./demo_data/val.parquet \
  --test ./demo_data/test.parquet \
  --target-cols activity \
  --teachers demo-portfolio \
  --teacher-extra-inputs ./demo_data/aug_unlabeled.parquet \
  --catalog-priors auto \
  --max-infer-s 10 \
  --max-ckpt-mb 64

# 5. Or label additional unlabeled augmented sequence pools anytime with verified teachers:
pixi run weave distill-label \
  --teachers demo-portfolio \
  --inputs ./demo_data/aug_unlabeled.parquet \
  --lab-id demo-student
```

*(For GPU teacher inference during Stage 2 init, pass `--teacher-backend local_gpu|slurm|colab|ssh --teacher-gpu <SHAPE>`—plus `--teacher-parallel-workers N` on `local_gpu`/`slurm` and `--teacher-prefer-oof` when teachers archived `oof_train_preds.*`.)*

See [Remote Compute & HPC Setup](remote-compute.md) to add local multi-GPU, Slurm HPC, Colab, or SSH GPUs, or [Authoring Custom Tasks](custom-tasks.md) to plug in your own benchmark.
