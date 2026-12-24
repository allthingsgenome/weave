---
name: weave-seq2function
description: >-
  Guidance for the Weave seq2function DNA/RNA sequence-to-function task pack,
  covering the predict.py contract, +/-inf and multi-target metrics, allelic
  delta and RC consistency axes, split leakage audits, and sealed OOD suites.
---

# Weave `seq2function` Task Pack

Predict quantitative regulatory or functional scalar `(N,)` or multi-target `(N, T)` outputs from DNA/RNA nucleotide sequences.

## Prediction Contract (`predict.py`)

Every evaluation—validation, reverse-complement consistency, and sealed OOD replay—invokes:

```bash
python predict.py --input <unlabeled.parquet> --checkpoint <dir> --output <preds.parquet>
```

- **Input:** row-permuted Parquet table with `row_id`, sequence column, and non-label metadata features (zero target columns).
- **Output:** Parquet matching `example_submission.parquet` (`row_id` plus exact target columns in `dataset_meta.json`).
- **Invariants:** preserve exact `row_id` strings without dropping, duplicating, or fabricating rows, and emit strictly finite `float32`/`float64` values (`NaN` or `±inf` predictions trigger `non_finite_predictions` and yield a `None` score).

## Data Mapping, `±inf` Semantics & Multi-Target Scoring

`weave init --task seq2function` accepts Parquet, CSV, TSV, and HDF5 datasets with explicit column flags (`--seq-col`, `--id-col`, `--target-cols`, `--group-col`, `--chrom-col`, `--strand-col`, `--allele-group-col`, `--allele-role-col`, `--ood-target-col`) and metric direction resolution (`--primary-metric`, `--higher-is-better`/`--lower-is-better`).

- **Ground-truth `NaN` / `±inf`:** loaded faithfully; finite meters (`pearson_r`, `spearman_r`, `r2`, `rmse`, `mae`, OLS calibration, and the `trivial` constant-mean anchor) mask to `np.isfinite(y_true)`, whereas `spearman_inf_safe` ranks `-inf < finite < +inf`.
- **Multi-target `(N, T)`:** axis scores compute unweighted macro averages across valid targets while preserving per-target metrics in Zone 1 receipts.

## Evaluation Axes, Calibration & Split Integrity

- **Axes:** `fragment_all`, `fragment_sense`, `fragment_antisense`, `feature_all` (group-mean per valid locus), `allelic_delta` (paired `alt - ref` difference correlations and `sign_accuracy`), `rc_consistency` (`f(x)` vs `f(rc(x))`), 10-decile OLS calibration, centered/scaled clustered paired bootstrap 95% CIs, and Simple Baseline Strength (`sbs_score`).
- **Split-leakage audit (fail-closed at `weave init`):** checks exact sequence, canonical RC, `group_col`, `chrom_col`, and streaming OPH MinHash k-mer Jaccard homology (`k=11` for median `<=500 bp`, `k=15` for `>500 bp`; default `0.5`). Pass `--strand-aware` for directional assays (RC warning + forward k-mers), or pre-clean frozen holdouts with `weave clean-splits`.
- **Cluster ID hygiene:** `None`, `NaN`, empty strings, `"nan"`, and `"none"` are treated as ungrouped singletons during audits, feature aggregation, and clustered bootstrap—mirror this in local CV splits.

## Sealed OOD Suites (`weave eval-test`)

Host-only `weave eval-test` evaluates archived `(code_snapshot, checkpoint, lockfile_env)` bundles across:
- `heldout_test`: full `seq2function` evaluation receipt on sealed test splits.
- `ism`: groups by `promoter_id` (or `--ood-group-col ism=<col>`) with optional WT-subtracted MUT delta scoring via `--ood-role-col ism=<col>`; reports overall + per-promoter mean/median Pearson and Spearman *r*.
- `motif_grammar`: groups by `profile_id` (or composite `--ood-group-col motif_grammar=<c1>+<c2>`); skips ungrouped controls from `per_profile` while scoring all rows in `overall_*`.
- `synthetic`: groups by `length_bucket` (or `--ood-group-col synthetic=<col>`, else sequence length), reporting overall + per-bucket correlations.
- Custom `--ood <name>=<path>` / `--suite <name>=<path>`: scores overall metrics plus `per_group` when `--ood-group-col <name>=<col>` (or `group_col`) is present.
