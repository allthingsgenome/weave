"""Flagship `seq2function` v1 task pack implementing Weave's `TaskSpec` protocol."""

from __future__ import annotations

import os
import tempfile
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from weave.paths import SymlinkViolationError, assert_no_symlinks, atomic_write_text
from weave.tasks.base import (
    STREAMING_CHUNK_SIZE,
    DatasetBundle,
    EvalReport,
    PreparedSplitFiles,
    SplitAuditReport,
    SplitCleanReport,
    TaskSpec,
    compute_streaming_error_signature,
    save_error_signature_npz,
)
from weave.tasks.seq2function.data import (
    Seq2FunctionConfig,
    prepare_seq2function_dataset,
)
from weave.tasks.seq2function.metrics import (
    METRIC_DIRECTIONS,
    compute_rc_consistency,
    compute_seq2function_trivial_floor,
    evaluate_seq2function,
    load_and_align_predictions,
    resolve_seq2function_metric_direction,
    spearman_inf_safe,
)
from weave.tasks.seq2function.ood import evaluate_seq2function_ood
from weave.tasks.seq2function.splits import (
    audit_seq2function_splits,
    clean_seq2function_splits,
)
from weave.tasks.seq2function.templates import TEMPLATE_DIR, TEMPLATE_FILES
from weave.tasks.stats import safe_finite_float
from weave.types import TargetKind

_BRIEF_PATH = Path(__file__).resolve().parent / "brief.md"


def resolve_metric_direction(metric_name: str) -> bool:
    """Resolve explicit `higher_is_better` boolean for any `seq2function` metric."""
    return resolve_seq2function_metric_direction(metric_name)


class Seq2FunctionTask:
    """Two-half `seq2function` v1 `TaskSpec` implementation."""

    name: str = "seq2function"
    target_kind: TargetKind = TargetKind.SCALAR
    brief_path: Path = _BRIEF_PATH
    default_primary_metric: str = "fragment_all.pearson_r"
    metric_directions: Mapping[str, bool] = METRIC_DIRECTIONS

    def prepare_dataset(
        self,
        bundle: DatasetBundle,
        *,
        public_dir: Path,
        sealed_dir: Path,
        seed: int = 42,
    ) -> PreparedSplitFiles:
        """Ingest, label-strip, permute, and checksum train/val/OOD splits."""
        return prepare_seq2function_dataset(
            bundle,
            public_dir=public_dir,
            sealed_dir=sealed_dir,
            seed=seed,
        )

    def audit_splits(
        self,
        prepared: PreparedSplitFiles,
        *,
        task_config: Mapping[str, Any] | None = None,
        homology_threshold: float = 0.5,
    ) -> SplitAuditReport:
        """Run fail-closed exact, RC, group, chrom, and MinHash homology checks."""
        return audit_seq2function_splits(
            prepared,
            task_config=task_config,
            homology_threshold=homology_threshold,
        )

    def clean_splits(
        self,
        train_path: Path,
        val_path: Path,
        output_path: Path,
        *,
        task_config: Mapping[str, Any] | None = None,
        homology_threshold: float = 0.5,
        manifest_path: Path | None = None,
    ) -> SplitCleanReport:
        """Clean leaky train rows against frozen `val` using the same audit criteria."""
        return clean_seq2function_splits(
            train_path,
            val_path,
            output_path,
            task_config=task_config,
            homology_threshold=homology_threshold,
            manifest_path=manifest_path,
        )

    def compute_trivial_floor(
        self,
        prepared: PreparedSplitFiles,
        *,
        primary_metric: str | None = None,
        task_config: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Evaluate the no-parameter constant-mean baseline floor."""
        return compute_seq2function_trivial_floor(
            prepared,
            primary_metric=primary_metric or self.default_primary_metric,
            task_config=task_config,
        )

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
        """Grade predictions on Zone 1 sealed labels with clustered paired bootstrap."""
        return evaluate_seq2function(
            prepared,
            predictions_path,
            primary_metric=primary_metric or self.default_primary_metric,
            baseline_predictions_path=baseline_predictions_path,
            rc_predictions_path=rc_predictions_path,
            trivial_score=trivial_score,
            reference_score=reference_score,
            n_resamples=n_resamples,
            seed=seed,
            task_config=task_config,
        )

    def evaluate_ood(
        self,
        prepared: PreparedSplitFiles,
        ood_predictions: Mapping[str, Path],
        *,
        task_config: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Evaluate sealed out-of-distribution test suites."""
        return evaluate_seq2function_ood(
            prepared,
            ood_predictions,
            task_config=task_config,
        )

    def build_error_signature(
        self,
        prepared: PreparedSplitFiles,
        predictions_path: Path,
        signature_out_path: Path,
        *,
        primary_metric: str | None = None,
        task_config: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Compute and write Zone 1 `error_signature.npz` aligned by `row_id`."""
        _ = primary_metric, task_config
        assert_no_symlinks(prepared.val_labels_path)
        assert_no_symlinks(predictions_path)
        val_labels = pd.read_parquet(prepared.val_labels_path)
        target_cols = list(prepared.target_columns)
        y_pred_2d, has_non_finite = load_and_align_predictions(
            val_labels, predictions_path, target_cols
        )
        if has_non_finite:
            raise ValueError("Predictions contain non-finite values")
        y_true_2d = val_labels[target_cols].to_numpy(dtype=np.float64)
        yt_flat = y_true_2d.ravel()
        yp_flat = y_pred_2d.ravel()
        total = int(yt_flat.size)

        def _chunks() -> Iterator[tuple[np.ndarray, np.ndarray, np.ndarray | None]]:
            for start in range(0, total, STREAMING_CHUNK_SIZE):
                end = min(start + STREAMING_CHUNK_SIZE, total)
                yield yt_flat[start:end], yp_flat[start:end], None

        sig = compute_streaming_error_signature(
            _chunks,
            known_total_elems=total,
            has_mask=False,
        )
        save_error_signature_npz(signature_out_path, sig)
        return {
            "n_active": int(sig["n_active"]),
            "signature_kind": str(sig["signature_kind"]),
            "residual_mean": float(sig["residual_mean"]),
            "residual_std": float(sig["residual_std"]),
        }

    def compute_pair_blend_gain(
        self,
        prepared: PreparedSplitFiles,
        preds_a_path: Path,
        preds_b_path: Path,
        *,
        primary_metric: str | None = None,
        sig_a_path: Path | None = None,
        sig_b_path: Path | None = None,
        task_config: Mapping[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        """Evaluate 50/50 prediction blend and return direction-safe `blend_gain`."""
        _ = sig_a_path, sig_b_path
        assert_no_symlinks(prepared.val_labels_path)
        assert_no_symlinks(preds_a_path)
        assert_no_symlinks(preds_b_path)
        metric = primary_metric or self.default_primary_metric
        higher_is_better = resolve_seq2function_metric_direction(metric)

        val_labels = pd.read_parquet(prepared.val_labels_path)
        target_cols = list(prepared.target_columns)
        y_a_2d, nf_a = load_and_align_predictions(val_labels, preds_a_path, target_cols)
        y_b_2d, nf_b = load_and_align_predictions(val_labels, preds_b_path, target_cols)
        if nf_a or nf_b:
            return None

        rep_a = evaluate_seq2function(
            prepared,
            preds_a_path,
            primary_metric=metric,
            n_resamples=0,
            task_config=task_config,
        )
        rep_b = evaluate_seq2function(
            prepared,
            preds_b_path,
            primary_metric=metric,
            n_resamples=0,
            task_config=task_config,
        )
        score_a = safe_finite_float(rep_a.primary_score)
        score_b = safe_finite_float(rep_b.primary_score)
        if score_a is None or score_b is None:
            return None

        y_blend_2d = 0.5 * (y_a_2d + y_b_2d)
        blend_data: dict[str, Any] = {"row_id": val_labels["row_id"].tolist()}
        for j, col in enumerate(target_cols):
            blend_data[col] = y_blend_2d[:, j]
        blend_df = pd.DataFrame(blend_data)

        with tempfile.TemporaryDirectory(prefix="weave_s2f_blend_") as tmp_dir:
            blend_path = Path(tmp_dir) / "blend.parquet"
            blend_df.to_parquet(blend_path, index=False)
            rep_blend = evaluate_seq2function(
                prepared,
                blend_path,
                primary_metric=metric,
                n_resamples=0,
                task_config=task_config,
            )
        blend_score = safe_finite_float(rep_blend.primary_score)
        if blend_score is None:
            return None

        best_single = max(score_a, score_b) if higher_is_better else min(score_a, score_b)
        blend_gain = (
            float(blend_score - best_single)
            if higher_is_better
            else float(best_single - blend_score)
        )
        return {
            "blend_score": blend_score,
            "best_single_score": best_single,
            "blend_gain": blend_gain,
            "metric": metric,
            "higher_is_better": higher_is_better,
        }

    def scaffold_templates(
        self,
        dest_dir: Path,
        *,
        overwrite: bool = False,
    ) -> list[Path]:
        """Write starter `train.py` and `predict.py` files into `dest_dir`."""
        resolved_dest = dest_dir.expanduser().resolve()
        if os.path.islink(dest_dir) or os.path.islink(resolved_dest):
            raise SymlinkViolationError(f"Symlink disallowed at template destination: {dest_dir}")
        resolved_dest.mkdir(parents=True, exist_ok=True)
        written: list[Path] = []
        for filename in TEMPLATE_FILES:
            src = TEMPLATE_DIR / filename
            dst = resolved_dest / filename
            if os.path.islink(dst):
                raise SymlinkViolationError(f"Symlink disallowed at template file: {dst}")
            if dst.exists() and not overwrite:
                continue
            atomic_write_text(dst, src.read_text(encoding="utf-8"))
            written.append(dst)
        return written


TASK: TaskSpec = Seq2FunctionTask()

__all__ = [
    "METRIC_DIRECTIONS",
    "TASK",
    "Seq2FunctionConfig",
    "Seq2FunctionTask",
    "compute_rc_consistency",
    "resolve_metric_direction",
    "spearman_inf_safe",
]
