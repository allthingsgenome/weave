---
name: weave-seq2initiation
description: >-
  Guidance for the Weave seq2initiation (TargetKind.PROFILE_1D) 1 bp
  strand-specific transcription initiation task pack: windowed and native
  predict.py contracts, 5'->3' minus-strand reversal, dual-mode
  profile.*/epic.* metrics, split audits, OOD suites, and EPIC export.
---

# Weave `seq2initiation` Task Pack

Predict base-resolution, strand-specific (`+` and `-`) 1 bp transcription initiation profiles (`csRNA-seq`, `PRO-cap`, `CAGE`, `GRO-cap`, `Start-seq`) from DNA sequences.

## Prediction Contract (`predict.py`)

Validation, RC equivariance, and sealed OOD replay invoke:

```bash
python predict.py --input <unlabeled_input> --checkpoint <dir> --output <preds.npz>
```

- **Windowed (`*.npz`):** Input has `row_id` and `sequences` `(N,)` (permuted, case-preserved; no targets/controls). Emit matching `row_id` and finite `float32`/`float64` `preds` of shape `(N, 2, L)` or `(N, T, 2, L)` (`0`=`+`, `1`=`-`).
- **Native / multi-species (`*.init.yaml`):** Read-only `/in` manifest references case-preserved `genome.fa` (+ `.fai`) and 6-col `template.*.bed.gz` (`+` intervals before `-`, ascending `[start, end)`). Emit `.npz` (`preds`) or raw `.npy` of shape `(total_positions,)` or `(T, total_positions)`.
- **5'->3' Minus-Strand Rule:** `IndexedFasta.fetch(chrom, start, end, "-")` returns `5'->3'` `RC(seq[start:end])`. Models scoring `5'->3'` `-`-strand DNA MUST reverse per-base outputs (`pred[::-1]`) before writing template positions.
- **Security:** Zone 1 loads predictions inside `python -I` with `allow_pickle=False`.

## Supported Inputs (`weave init --task seq2initiation`)

1. **Windowed NPZ / HDF5 (`*.npz`, `*.h5`, `*.hdf5`):** `sequences` `(N,)` + `targets` `(N, 2, L)` or `(N, T, 2, L)`, optional `srna_control`/`rep1`/`rep2`/`mask1`/`mask2` (auxiliaries stay in `/lab/data/train` only).
2. **EPIC Archive Dir:** Auto-discovers `genome/genome.fa[.gz]`, `for_participants/template.{train,test}.bed.gz`, `csRNA-train.{txt,bin}.gz`, `ground_truth/csRNA-test.*`, `scoring/mask{1,2}-test.*`.
3. **Native Manifest (`*.init.yaml`):** `genome_fasta`, `template_bed`, `species`, `assembly`, `csrna_track` or `plus_track`+`minus_track` (`.bw`/`.bigWig`/`.fw`, `.bedGraph[.gz]`, `.npy`), `minus_track_sign` (`"auto"|"nonnegative"|"negate"`).
4. **Multi-Species Manifest (`*.multi.yaml`):** Concatenated species manifests with `species_slices`.

## Dual-Mode Metrics, Masking & Split Audit

- **General (`profile.geom_mean`):** Unquantized scale plus `active.*` (`jsd`, `cosine`, `profile_pearson`, `log_count_pearson`, `log_count_spearman`, `poisson_nll`), `multiscale.{10,100,1000}bp_pearson`, `strand.{dir_r,dominant_acc}`, and `rc_equivariance.*`.
- **EPIC (`--task-config preset=epic` or `epic.*`):** Enforces `[0, 1]` bounds (`out_of_unit_interval` -> `primary_score=None`), 5-decimal quantization (`score_scale=100_000`), exact histogram PR-AUC, positives-only dense-rank Spearman, `q_gap`, and `quantization_collapse` guard.
- **Masking (`val_mask="auto"`):** Scores `weave eval` strictly on `mask1` and auto-registers `epic_masked_split` for host-only `weave eval-test`.
- **Split audit (fail-closed):** Checks contig disjointness, strand-split contigs, exact/RC window overlap, GC balance, and uppercase non-repeat `k=15` OPH MinHash containment (ignoring lowercase repeat masking).

## Sealed OOD Suites & EPIC Export

- `weave eval-test` scores `heldout_test`, `epic_masked_split` (`mask`, `inverted_mask`, `total`), `cross_species`, and `variant_effect` (`alt` vs `ref` `delta_log_count.*` and `profile_shift.*`).
- `weave export-submission` writes quantized `.txt.gz`, validates line count, `<= 9 * N` raw bytes, and `^(0(\.[0-9]{0,5})?|1(\.0{0,5})?)$`, and optionally converts to RLE 6-col `.bed.gz`.
