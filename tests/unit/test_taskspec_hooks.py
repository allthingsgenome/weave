from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any, ClassVar

import pytest
from pydantic import ValidationError

from weave.tasks.base import (
    DatasetBundle,
    EvalReport,
    PreparedSplitFiles,
    SplitAuditReport,
    TaskSpec,
    resolve_task_default_primary_metric,
)
from weave.types import TargetKind


def test_prepared_split_files_legacy_and_profile1d_roundtrip(tmp_path: Path) -> None:
    digest = "a" * 64
    legacy_payload: dict[str, Any] = {
        "task_name": "seq2function",
        "target_kind": TargetKind.SCALAR,
        "target_columns": ["target"],
        "train_path": tmp_path / "train.parquet",
        "val_inputs_path": tmp_path / "val_inputs.parquet",
        "val_labels_path": tmp_path / "val_labels.parquet",
        "val_permutation_path": tmp_path / "val_perm.npy",
        "example_submission_path": tmp_path / "example_submission.parquet",
        "n_train": 10,
        "n_val": 5,
        "dataset_sha256": digest,
    }
    legacy = PreparedSplitFiles.model_validate(legacy_payload)
    assert legacy.prediction_file_ext == ".parquet"
    assert legacy.val_inputs_mount_dir is None
    assert legacy.rc_val_inputs_mount_dir is None
    assert legacy.ood_inputs_mount_dirs == {}
    assert legacy.val_permutation_path == tmp_path / "val_perm.npy"

    legacy_roundtrip = PreparedSplitFiles.model_validate_json(legacy.model_dump_json())
    assert legacy_roundtrip == legacy

    val_mount = tmp_path / "val_inputs"
    rc_mount = tmp_path / "rc_val_inputs"
    ood_mount = tmp_path / "ood" / "heldout_test"
    profile_payload: dict[str, Any] = {
        "task_name": "seq2initiation",
        "target_kind": TargetKind.PROFILE_1D,
        "target_columns": ["csrna_plus", "csrna_minus"],
        "train_path": tmp_path / "train.init.yaml",
        "val_inputs_path": val_mount / "val_unlabeled.init.yaml",
        "val_labels_path": tmp_path / "val_labels.npz",
        "val_permutation_path": None,
        "val_inputs_mount_dir": val_mount,
        "rc_val_inputs_mount_dir": rc_mount,
        "ood_inputs_mount_dirs": {"heldout_test": ood_mount},
        "example_submission_path": tmp_path / "example_submission.npz",
        "prediction_file_ext": ".npz",
        "n_train": 100,
        "n_val": 40,
        "dataset_sha256": digest,
    }
    profile = PreparedSplitFiles.model_validate(profile_payload)
    assert profile.val_permutation_path is None
    assert profile.val_inputs_mount_dir == val_mount
    assert profile.rc_val_inputs_mount_dir == rc_mount
    assert profile.ood_inputs_mount_dirs == {"heldout_test": ood_mount}
    assert profile.prediction_file_ext == ".npz"

    profile_roundtrip = PreparedSplitFiles.model_validate_json(profile.model_dump_json())
    assert profile_roundtrip == profile

    with pytest.raises(ValidationError):
        PreparedSplitFiles.model_validate({**profile_payload, "prediction_file_ext": ""})

    with pytest.raises(ValidationError):
        PreparedSplitFiles.model_validate({**profile_payload, "unexpected_extra": 1})


class _LegacyTask:
    name = "legacy_task"
    target_kind = TargetKind.SCALAR
    brief_path = Path("brief.md")
    default_primary_metric = "fragment_all.pearson_r"
    metric_directions: ClassVar[dict[str, bool]] = {"fragment_all.pearson_r": True}

    def prepare_dataset(
        self,
        bundle: DatasetBundle,
        *,
        public_dir: Path,
        sealed_dir: Path,
        seed: int = 42,
    ) -> PreparedSplitFiles:
        raise NotImplementedError

    def audit_splits(
        self,
        prepared: PreparedSplitFiles,
        *,
        task_config: Mapping[str, Any] | None = None,
        homology_threshold: float = 0.5,
    ) -> SplitAuditReport:
        raise NotImplementedError

    def compute_trivial_floor(
        self,
        prepared: PreparedSplitFiles,
        *,
        primary_metric: str | None = None,
        task_config: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        raise NotImplementedError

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
        raise NotImplementedError

    def evaluate_ood(
        self,
        prepared: PreparedSplitFiles,
        ood_predictions: Mapping[str, Path],
        *,
        task_config: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        raise NotImplementedError

    def scaffold_templates(
        self,
        dest_dir: Path,
        *,
        overwrite: bool = False,
    ) -> list[Path]:
        raise NotImplementedError


class _HookedTask(_LegacyTask):
    name = "hooked_task"
    target_kind = TargetKind.PROFILE_1D
    default_primary_metric = "profile.geom_mean"
    metric_directions: ClassVar[dict[str, bool]] = {
        "profile.geom_mean": True,
        "epic.geom_mean": True,
    }

    def resolve_default_primary_metric(
        self, task_config: Mapping[str, Any] | None = None
    ) -> str:
        if task_config and task_config.get("preset") == "epic":
            return "epic.geom_mean"
        return self.default_primary_metric


def test_resolve_task_default_primary_metric_fallback_and_hook() -> None:
    legacy = _LegacyTask()
    assert isinstance(legacy, TaskSpec)
    assert resolve_task_default_primary_metric(legacy) == "fragment_all.pearson_r"
    assert (
        resolve_task_default_primary_metric(legacy, {"preset": "epic"})
        == "fragment_all.pearson_r"
    )

    hooked = _HookedTask()
    assert isinstance(hooked, TaskSpec)
    assert resolve_task_default_primary_metric(hooked) == "profile.geom_mean"
    assert resolve_task_default_primary_metric(hooked, {"preset": "general"}) == "profile.geom_mean"
    assert resolve_task_default_primary_metric(hooked, {"preset": "epic"}) == "epic.geom_mean"
