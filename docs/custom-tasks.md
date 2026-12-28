# Authoring Custom Tasks (`TaskSpec`)

Weave discovers domain tasks lazily via standard Python `importlib.metadata` entry points (`weave.tasks`). You can plug in a new scientific benchmark, data format, or metric suite in an external Python package—or directly inside `src/weave/tasks/`—without modifying `weave.lab` or `weave.cli`.

---

## 1. The Two-Half Design

Every Weave task consists of two halves:

1. **Host grading & hygiene (`TaskSpec` in Zone 1):** Strips labels, permutes validation rows, audits split leakage fail-closed, computes the trivial anchor, and grades agent predictions against sealed labels.
2. **Concise agent brief (`brief.md` mounted read-only in Zone 2):** A `<4 KB` Markdown document mounted at `/lab/task/brief.md` that describes the prediction I/O contract, evaluation axes, and domain loopholes—**never** dictating architectures, hyperparameters, or search recipes (keeping scientific agency with the model).

Reference implementations in this repo:
- [`src/weave/tasks/seq2function/`](../src/weave/tasks/seq2function/__init__.py) — scalar `(N,)` and multi-target `(N, T)` sequence-to-function modeling (`TargetKind.SCALAR`).
- [`src/weave/tasks/seq2initiation/`](../src/weave/tasks/seq2initiation/__init__.py) — 1 bp strand-specific 1D initiation profiles (`TargetKind.PROFILE_1D`).

---

## 2. The `TaskSpec` Protocol

Your task object must satisfy `weave.tasks.base.TaskSpec` (a `@runtime_checkable` Protocol verified by `weave.tasks.registry.get_task`):

### Required Attributes

| Attribute | Type | Description |
| :--- | :--- | :--- |
| `name` | `str` | Unique task identifier matching the entry-point name (e.g. `"my_task"`). |
| `target_kind` | `weave.types.TargetKind` | Output geometry (`TargetKind.SCALAR` or `TargetKind.PROFILE_1D`). |
| `brief_path` | `Path` | Path to the packaged `brief.md` file (keep `< 4 KB`). |
| `default_primary_metric` | `str` | Fallback metric key when `--primary-metric` is omitted at `weave init`. |
| `metric_directions` | `Mapping[str, bool]` | Explicit `{metric_key: higher_is_better}` map. Weave **fails closed** on unknown metrics via `resolve_metric_direction()`. |

### Required Methods

```python
from collections.abc import Mapping
from pathlib import Path
from typing import Any
from weave.tasks.base import (
    DatasetBundle,
    EvalReport,
    PreparedSplitFiles,
    SplitAuditReport,
    TaskSpec,
)
from weave.types import TargetKind

class MyDomainTask:
    name: str = "my_domain"
    target_kind: TargetKind = TargetKind.SCALAR
    brief_path: Path = Path(__file__).resolve().parent / "brief.md"
    default_primary_metric: str = "overall.pearson_r"
    metric_directions: Mapping[str, bool] = {
        "overall.pearson_r": True,
        "overall.spearman_r": True,
        "overall.rmse": False,
        "overall.mae": False,
    }

    def prepare_dataset(
        self,
        bundle: DatasetBundle,
        *,
        public_dir: Path,
        sealed_dir: Path,
        seed: int = 42,
    ) -> PreparedSplitFiles:
        """Write training data + example_submission to `public_dir`, and sealed
        validation/test/OOD inputs, labels, and row permutations to `sealed_dir`.
        Compute SHA-256 digests for `sha256_manifest` and `dataset_sha256`.
        """
        ...

    def audit_splits(
        self,
        prepared: PreparedSplitFiles,
        *,
        task_config: Mapping[str, Any] | None = None,
        homology_threshold: float = 0.5,
    ) -> SplitAuditReport:
        """Fail closed (`ok=False` with actionable `errors`) on exact duplicates,
        group/cluster overlap, or similarity leakage between train and val.
        """
        ...

    def compute_trivial_floor(
        self,
        prepared: PreparedSplitFiles,
        *,
        primary_metric: str | None = None,
        task_config: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Score a zero-parameter constant predictor on sealed val labels to
        anchor the Scaled Benchmark Score (`SBS`).
        """
        ...

    def evaluate(
        self,
        prepared: PreparedSplitFiles,
        predictions_path: Path,
        *,
        primary_metric: str | None = None,
        baseline_predictions_path: Path | None = None,
        rc_predictions_path: Path | None = None,
        trivial_score: float | None = None,
        reference_score: float | None = None,
        n_resamples: int = 5000,
        seed: int = 42,
        task_config: Mapping[str, Any] | None = None,
    ) -> EvalReport:
        """Score predictions on Zone 1 sealed labels. Return finite JSON-safe
        numbers (`sanitize_json_numbers`), bootstrap CI when baseline predictions
        are provided, and `audit_flags` for NaN/Inf or schema violations.
        """
        ...

    def evaluate_ood(
        self,
        prepared: PreparedSplitFiles,
        ood_predictions: Mapping[str, Path],
        *,
        task_config: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Evaluate sealed held-out test and OOD suites (`weave eval-test`)."""
        ...

    def scaffold_templates(
        self,
        dest_dir: Path,
        *,
        overwrite: bool = False,
    ) -> list[Path]:
        """Write minimal starter `train.py` and `predict.py` into `dest_dir`."""
        ...

TASK: TaskSpec = MyDomainTask()
```

---

## 3. Optional Hooks (Portfolio Diversity, Custom Formats & Split Cleaning)

Weave resolves these optional methods dynamically via `getattr`, so existing `TaskSpec` implementations stay backwards compatible:

- **`resolve_default_primary_metric(task_config) -> str`** — Choose a default primary metric dynamically from `--task-config` (e.g., `seq2initiation` switches to `epic.geom_mean` when `preset=epic`).
- **`validate_and_unpermute_predictions(prepared, raw_preds_path, unpermuted_out_path, *, is_rc=False, task_config=None) -> Path`** — Custom validation and row-unpermutation for non-Parquet prediction formats (e.g., `.npz`/`.npy`).
- **`prepare_ood_suite(suite_name, suite_path, prepared, scratch_root, *, seed=42, task_config=None) -> tuple[Path, Path, Path | None]`** — Prepare ad-hoc `--suite name=path` files passed at `weave eval-test` time.
- **`build_error_signature(prepared, predictions_path, signature_out_path, *, primary_metric=None, task_config=None) -> dict[str, Any]`** — Emit a compact Zone 1 residual signature (`.npz`) powering **behavioral diversity** metrics in Portfolio Mode (uses `weave.tasks.base.compute_streaming_error_signature` / `save_error_signature_npz`).
- **`compute_pair_blend_gain(prepared, preds_a_path, preds_b_path, *, primary_metric=None, sig_a_path=None, sig_b_path=None, task_config=None) -> dict[str, Any] | None`** — Measure pairwise ensemble gain between sibling portfolio branches on sealed validation predictions.
- **`clean_splits(train_path, val_path, output_path, *, task_config=None, homology_threshold=0.5, manifest_path=None) -> SplitCleanReport`** — Enables `weave clean-splits --task <name>`.

---

## 4. Registering & Packaging Your Task

Register the task via an entry point in your package's `pyproject.toml` and include `brief.md` in `package-data`:

```toml
[project.entry-points."weave.tasks"]
my_domain = "my_pkg.task:TASK"

[tool.setuptools.package-data]
"my_pkg" = ["brief.md"]
```

After installing your package into the Weave environment (`pixi add --pypi my_pkg --path /path/to/my_pkg --editable` or `pip install -e .`), verify lazy discovery:

```bash
pixi run weave doctor --json
# Confirm "my_domain" appears in entry_points.tasks
```

Then initialize a lab with `--task my_domain` and pass any task-specific options via repeatable `--task-config key=value` (or `--task-config-json config.yaml`):

```bash
pixi run weave init \
  --lab-id my-domain-v1 \
  --task my_domain \
  --train ./train.parquet \
  --val ./val.parquet \
  --task-config preset=default
```

---

## 5. Security & Integrity Checklist for New Tasks

Before using a custom task in real campaigns, verify these invariants:

1. **Zero label leakage into Zone 2:** `val_inputs_path` (and any OOD inputs) MUST strip every target column and permute row order deterministically using `seed`, storing the inverse mapping only in `sealed_dir`.
2. **Symlink-safe & pickle-free loading:** Use `weave.tasks.base.open_regular_nofollow()` and `np.load(..., allow_pickle=False)` when reading agent-generated prediction files in Zone 1.
3. **Fail-closed non-finite handling:** Reject `NaN` or `±inf` predictions by recording `"non_finite_predictions"` in `EvalReport.audit_flags` and returning `primary_score=None`, and pass all metrics through `sanitize_json_numbers()`.
4. **Explicit metric directions:** Register every metric that users might pass to `--primary-metric`, `--metric-floor`, or `--metric-ceiling` in `metric_directions` so Ladder/Thresholdout gating, Pareto frontier tagging, and `eval_limits` work accurately.
5. **Descriptive, concise `brief.md`:** Keep `brief.md` under `4 KB` and focused on I/O schema, scoring definitions, and domain pitfalls.
6. **Add a smoke test:** Verify `isinstance(TASK, TaskSpec)`, round-trip `prepare_dataset` → `audit_splits` → `compute_trivial_floor` → `evaluate`, and test that duplicate train/val rows fail `audit_splits` with `ok=False`.
