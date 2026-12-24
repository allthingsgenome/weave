# seq2function Task Brief

Predict quantitative regulatory or functional scalar activity `(N,)` or multi-target `(N, T)` outputs from DNA/RNA nucleotide sequences.

## Required Prediction Contract

Your workspace must expose an executable inference entrypoint matching:

```bash
python predict.py --input <unlabeled.parquet> --checkpoint <dir> --output <preds.parquet>
```

- **Input:** Parquet table containing `row_id`, the sequence column, and any non-label metadata features (row order is permuted; zero target columns are present).
- **Output:** Parquet table matching `example_submission.parquet` (`row_id` + exact target columns in `dataset_meta.json`).
- **Invariants:** Preserve exact `row_id` values (do not drop, duplicate, or fabricate IDs) and emit strictly finite `float32`/`float64` predictions. Any `NaN` or `±inf` prediction triggers `non_finite_predictions` and fails evaluation.
- The identical `predict.py` contract is invoked on validation inputs, reverse-complement inputs (`rc_consistency`), and sealed OOD suites (`heldout_test`, `ism`, `motif_grammar`, `synthetic`).

## Data & Biological Meters

Inspect `/lab/data/train/dataset_meta.json` and `/lab/data/train/train.parquet` for schema and column mappings.

- **Ground-truth `NaN` and `±inf`:** Real assay labels can contain `NaN` (missing) and `-inf`/`+inf` (detection-limit censoring). Finite meters (`pearson_r`, `spearman_r`, `r2`, `rmse`, `mae`, OLS calibration) mask to `np.isfinite(y_true)`; `spearman_inf_safe` ranks `-inf < finite < +inf`.
- **Multi-target `(N, T)`:** Aggregate scores report the unweighted macro mean across valid targets plus per-target breakdowns.
- **Evaluation axes:**
  - `fragment_all`, `fragment_sense`, `fragment_antisense`: per-fragment correlation/error and strand balance.
  - `feature_all`: mean-aggregated accuracy per valid locus/feature group (`group_col`).
  - `allelic_delta`: paired `alt - ref` difference correlation and directional `sign_accuracy`.
  - `rc_consistency`: agreement between `f(x)` and `f(rc(x))`.
  - **Calibration:** OLS slope/intercept and 10-decile prediction bias bins.

## Domain Loopholes & Local Hygiene

1. **Leakage-free local CV:** Never random-split fragments. Group local folds by locus (`group_col`), chromosome (`chrom_col`), reverse-complement canonical sequence, and k-mer homology (`k=11` for `<=500 bp`, `k=15` for `>500 bp` after stripping `N`s).
2. **Cluster ID hygiene:** Treat `None`, `NaN`, `""`, `"nan"`, and `"none"` group IDs as ungrouped singletons—never merge them into one giant pseudo-locus.
3. **Sequence invariants:** Test reverse-complement consistency and invariance to `N`-masked flanks/padding; avoid learning flanking-`N` or GC-only shortcuts.
4. **Variant sensitivity:** Global correlation can mask flat or inverted `alt - ref` allelic deltas and poor calibration slope/extremes.
5. **Phase 0 baselines:** Design your own dataset-appropriate local CV and simple baseline(s) before scaling complexity.
