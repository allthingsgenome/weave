# Mode 2 Reference: Scaffolding a New Weave `TaskSpec` Plugin

Use this reference when onboarding a scientific domain not covered by an existing registered `weave.tasks` entry point (for example: Perturb-seq, protein fitness, drug ADMET, single-cell annotation, or 1D genomic profiles).

## 1. Architectural & Import-DAG Rules (Enforced by `tests/unit/test_import_dag.py`)

- Place the plugin under `src/weave/tasks/<task_name>/` (or an installable external package). **Never** add concrete task code or imports inside `src/weave/lab/`.
- Allowed internal imports inside `weave.tasks.<task_name>`:
  - `weave.types`, `weave.paths`, `weave.tasks.base`, `weave.tasks.stats`
- Forbidden imports inside `weave.tasks.<task_name>`:
  - `weave.lab.*`, `weave.connectors.*`, `weave.agents.*`, `weave.cli.*`, `weave.web.*`

Recommended layout:

```text
src/weave/tasks/<task_name>/
├── __init__.py          # TaskSpec implementation + module-level `TASK` singleton
├── data.py              # Dataset loading, label stripping, row permutation, SHA-256 manifest
├── splits.py            # Fail-closed domain split-leakage audit
├── metrics.py           # Primary/secondary axes, trivial floor, calibration, bootstrap, OOD
├── brief.md             # <4 KB Zone 2 agent brief (I/O contract, metrics, domain loopholes)
└── templates/
    ├── __init__.py
    ├── predict.py       # Minimal schema-compliant prediction stub
    └── train.py         # Minimal smoke-test training stub (NO tuned model)
```

## 2. Exact `TaskSpec` Protocol Contract (`src/weave/tasks/base.py`)

Implement every attribute and method of `weave.tasks.base.TaskSpec`:

- **Attributes:**
  - `name: str` — unique task identifier matching the entry-point name.
  - `target_kind: TargetKind` — `TargetKind.SCALAR` (single `(N,)` or multi-target `(N, T)` tables) or `TargetKind.PROFILE_1D`.
  - `brief_path: Path` — path to `brief.md` (must stay `<4 KB`, zero hardcoded user paths).
  - `default_primary_metric: str` — default metric when `--primary-metric` is omitted.
  - `metric_directions: Mapping[str, bool]` — explicit `{metric_name: higher_is_better}` map for every supported metric (used fail-closed by `resolve_metric_direction`).
- **Methods:**
  - `prepare_dataset(bundle: DatasetBundle, *, public_dir: Path, sealed_dir: Path, seed: int = 42) -> PreparedSplitFiles`
    - Write Zone 2 public files (`train.parquet`, `example_submission.parquet`, `dataset_meta.json`) into `public_dir`.
    - Write Zone 1 sealed files (`val_inputs_unlabeled.parquet`, `val_labels.parquet`, `val_permutation.parquet`, plus any OOD input/label pairs) into `sealed_dir`.
    - Strip all target columns from unlabeled validation/OOD inputs and apply a deterministic row permutation using `seed`.
    - Set `rc_val_inputs_path=None` for non-nucleotide domains so `BlindedGrader` skips reverse-complement passes.
    - Compute deterministic SHA-256 digests (`sha256_manifest` and aggregate `dataset_sha256`).
  - `audit_splits(prepared: PreparedSplitFiles, *, task_config: Mapping[str, Any] | None = None, homology_threshold: float = 0.5) -> SplitAuditReport`
    - Fail closed (`ok=False` with clear `errors`) on any domain leakage (duplicate entities, shared donors/replicates/scaffolds/genes/loci, control leakage, or similarity overlap).
  - `compute_trivial_floor(prepared: PreparedSplitFiles, *, primary_metric: str | None = None, task_config: Mapping[str, Any] | None = None) -> dict[str, Any]`
    - Score a zero-parameter constant predictor (e.g., training mean or zero perturbation delta) on the actual configured `primary_metric` to anchor `SBS`.
  - `evaluate(prepared, predictions_path, *, primary_metric=None, baseline_predictions_path=None, rc_predictions_path=None, trivial_score=None, reference_score=None, n_resamples=5000, seed=42, task_config=None) -> EvalReport`
    - Reuse `weave.tasks.stats` (`clustered_paired_bootstrap`, `compute_sbs`, `is_valid_group_value`, `normalize_cluster_ids`) and `sanitize_json_numbers`.
    - Flag degenerate predictions (`constant_predictions`, `non_finite_predictions`) cleanly instead of emitting bogus correlations.
  - `evaluate_ood(prepared, ood_predictions, *, task_config=None) -> dict[str, Any]`
    - Grade each sealed OOD suite and return JSON-sanitized summary dicts.
  - `scaffold_templates(dest_dir: Path, *, overwrite: bool = False) -> list[Path]`
    - Write minimal `predict.py` and `train.py` stubs implementing `python predict.py --input <unlabeled.parquet> --checkpoint <dir> --output <preds.parquet>`.

## 3. Critical Integration Gotchas

1. **Ignore unrelated `task_config` keys:** `weave init` populates `bundle.task_config` with standard CLI column options (such as `seq_col`, `chrom_col`, `homology_threshold`). Parse `task_config` with `ConfigDict(extra="ignore")` or extract only your task's keys.
2. **Use `pixi`, never `pip`:** Add any new runtime dependency (e.g. `anndata`) to `pixi.toml` and `pyproject.toml`, register the entry point and bundle `brief.md` in `pyproject.toml`:
   ```toml
   [project.entry-points."weave.tasks"]
   <task_name> = "weave.tasks.<task_name>:TASK"

   [tool.setuptools.package-data]
   "weave.tasks.<task_name>" = ["brief.md"]
   ```
   And add `brief.md` to `MANIFEST.in` so source distributions (`sdist`) also include it:
   ```text
   include src/weave/tasks/<task_name>/brief.md
   ```
   *(For external packages, use `"<pkg_name>" = ["brief.md"]` and `include src/<pkg_name>/brief.md`.)*
   Then refresh the environment with `pixi install` (which maintains the editable install via `[pypi-dependencies]`).
3. **Write a crisp `<4 KB` `brief.md`:** State the exact `predict.py` CLI/schema contract, primary & secondary metrics, trivial floor semantics, and **domain-specific loopholes/gotchas** (e.g., batch/control leakage, degenerate constant outputs, target scaling, cluster ID hygiene).
4. **Verify before running `weave init`:**
   - Add unit tests in `tests/unit/test_<task_name>.py` covering `prepare_dataset`, fail-closed `audit_splits`, `compute_trivial_floor`, `evaluate` (including constant/NaN predictions), `evaluate_ood`, and `scaffold_templates`.
   - Run:
     ```bash
     pixi run pytest tests/unit/test_import_dag.py tests/unit/test_<task_name>.py -v
     pixi run weave doctor --json   # confirm <task_name> appears in entry_points.tasks
     ```
