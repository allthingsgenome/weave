# seq2initiation Task Brief

Predict base-resolution, strand-specific (`+` and `-`) 1D transcription initiation profiles from DNA sequences.

## Required Prediction Contract

Your workspace must expose an inference entrypoint matching:

```bash
python predict.py --input <unlabeled_input> --checkpoint <dir> --output <preds.npz>
```

Two dataset geometries exist (inspect `/lab/data/train/dataset_meta.json`):

1. **Windowed (`geometry == "windowed"`):**
   - **Input:** `.npz` containing `row_id` and `sequences` (`(N,)`, row-permuted, case-preserved; zero targets/controls).
   - **Output:** `.npz` containing exact `row_id` and `preds` of shape `(N, 2, L)` or `(N, T, 2, L)` (`0`=`+`, `1`=`-`, both ascending genomic orientation).
2. **Native (`geometry == "native"` or `"multi_species"`):**
   - **Input:** `.init.yaml` manifest referencing relative case-preserved `genome.fa` (+ `.fai`) and 6-column `template.*.bed.gz` (all `+` intervals precede `-` intervals, ascending `[start, end)`), plus `total_positions` and `track_names`.
   - **Output:** `.npz` with key `preds` (or raw `.npy` bytes written directly to `--output`) of shape `(total_positions,)` or `(T, total_positions)` matching template position order.

**Invariants:** Emit strictly finite `float32`/`float64` predictions (`NaN`/`±inf` trigger `non_finite_predictions` and `primary_score=None`). Zone 1 loads outputs strictly with `allow_pickle=False`.

## Critical 5'->3' Minus-Strand Alignment Rule

When fetching `-`-strand DNA in `5'->3'` orientation (`RC(seq[start:end])`), reverse your per-base `-`-strand model predictions (`pred[::-1]`) before writing template positions! Unreversed `-`-strand predictions pass coarse 100 bp correlation while collapsing 1 bp `prauc`/`spearman` and RC equivariance.

## Dual-Mode Scoring & Calibration

- **`profile.*` mode (default `profile.geom_mean`):** Unbounded continuous/count predictions (PRO-cap, CAGE, GRO-cap). Also evaluates `active.*` (`jsd`, `cosine`, `profile_pearson`, `log_count_pearson`, `log_count_spearman`, `poisson_nll`), `multiscale.{10,100,1000}bp_pearson`, and `strand.{dir_r,dominant_acc}`.
- **`epic.*` mode (`preset=epic` / `epic.geom_mean`):** Predictions MUST lie strictly in `[0.0, 1.0]` (out-of-range values trigger `out_of_unit_interval` and `primary_score=None`). Predictions are 5-decimal quantized (`score_scale=100_000`) for exact histogram PR-AUC and positives-only dense-rank Spearman (`geom_mean = sqrt(prauc * spearman)`). Monitor `q_gap` and avoid `quantization_collapse`.

## Biological Hygiene & Local CV

1. **Preserve lowercase soft-masking:** GenArk lowercase bases mark repeats depleted for initiation; never `.upper()` raw sequences!
2. **N-base suppression:** Suppress spurious predictions over `N`/`n` assembly gaps (`n_base_nonzero_pred_rate`).
3. **Training-only auxiliaries:** `/lab/data/train` may include `srna_control`, `rep1`, `rep2` (never present at eval/OOD time).
4. **RC equivariance:** Models must satisfy $f(\text{RC}(S))_{+,j} = f(S)_{-,L-1-j}$ (equivariance, not invariance).
5. **Leakage-free local CV:** Split strictly by contig (never random-split windows or separate `+` and `-` strands of the same contig).
