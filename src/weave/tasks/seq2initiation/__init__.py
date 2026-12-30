"""`seq2initiation` (`TargetKind.PROFILE_1D`) task pack implementing Weave's `TaskSpec`."""

from __future__ import annotations

import math
import os
import tempfile
import zipfile
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any, Literal

import numpy as np

from weave.paths import SymlinkViolationError, assert_no_symlinks, atomic_write_text
from weave.tasks.base import (
    SIGNATURE_MAX_SAMPLE,
    STREAMING_CHUNK_SIZE,
    DatasetBundle,
    EvalReport,
    PreparedSplitFiles,
    SplitAuditReport,
    TaskSpec,
    compute_streaming_error_signature,
    inspect_array_metadata,
    iter_array_file_chunks,
    load_error_signature_npz,
    open_regular_nofollow,
    save_error_signature_npz,
)
from weave.tasks.profile_stats import (
    compute_epic_scores,
    continuous_prauc_rocauc,
    denoise_valid_mask,
    positives_rank_metrics,
)
from weave.tasks.seq2initiation.config import Seq2InitiationConfig
from weave.tasks.seq2initiation.data import (
    prepare_seq2initiation_dataset,
    prepare_seq2initiation_ood_suite,
    validate_and_unpermute_seq2initiation_predictions,
)
from weave.tasks.seq2initiation.metrics import (
    METRIC_DIRECTIONS,
    compute_seq2initiation_trivial_floor,
    evaluate_seq2initiation,
    resolve_seq2initiation_metric_direction,
)
from weave.tasks.seq2initiation.ood import evaluate_seq2initiation_ood
from weave.tasks.seq2initiation.splits import (
    _load_native_manifest_entries,
    audit_seq2initiation_splits,
)
from weave.tasks.seq2initiation.submission import (
    convert_submission_to_bed,
    validate_epic_submission,
    write_epic_submission,
)
from weave.tasks.seq2initiation.templates import TEMPLATE_DIR, TEMPLATE_FILES
from weave.tasks.stats import safe_finite_float
from weave.types import TargetKind

_BRIEF_PATH = Path(__file__).resolve().parent / "brief.md"


def resolve_metric_direction(metric_name: str) -> bool:
    """Resolve explicit `higher_is_better` boolean for any `seq2initiation` metric."""
    return resolve_seq2initiation_metric_direction(metric_name)


def _merge_init_config(
    prepared: PreparedSplitFiles,
    task_config: Mapping[str, Any] | None,
) -> Seq2InitiationConfig:
    merged: dict[str, Any] = {}
    if isinstance(prepared.metadata.get("config"), Mapping):
        merged.update(dict(prepared.metadata["config"]))
    if task_config:
        merged.update(dict(task_config))
    return Seq2InitiationConfig.from_mapping(merged)


def _decode_str_list(raw: Any) -> list[str]:
    out: list[str] = []
    for item in np.asarray(raw).tolist():
        if isinstance(item, (bytes, np.bytes_)):
            out.append(bytes(item).decode("utf-8"))
        elif item is None:
            out.append("")
        else:
            out.append(str(item))
    return out


def _inspect_npz_keys(path: Path) -> set[str]:
    with open_regular_nofollow(path) as handle, zipfile.ZipFile(handle, "r") as zf:
        return set(zf.namelist())


def _load_small_npz_key(path: Path, key: str) -> np.ndarray:
    with open_regular_nofollow(path) as handle, np.load(handle, allow_pickle=False) as zf:
        return np.asarray(zf[key])


class _ChunkCursor:
    """Pull exact-size slices sequentially from an iterator of 1D numpy chunks."""

    def __init__(self, it: Iterator[np.ndarray]) -> None:
        self._it = it
        self._buf: np.ndarray | None = None
        self._pos = 0

    def take(self, n: int) -> np.ndarray:
        if n <= 0:
            return np.empty(0, dtype=np.float32)
        parts: list[np.ndarray] = []
        rem = n
        while rem > 0:
            if self._buf is None or self._pos >= self._buf.size:
                self._buf = next(self._it)
                self._pos = 0
            avail = int(self._buf.size - self._pos)
            take_n = min(rem, avail)
            parts.append(self._buf[self._pos : self._pos + take_n])
            self._pos += take_n
            rem -= take_n
        return parts[0] if len(parts) == 1 else np.concatenate(parts)


def _broadcast_win_mask_chunk(
    mask_slice: np.ndarray,
    y_shape: tuple[int, ...],
    mask_shape: tuple[int, ...],
    w_cur: int,
) -> np.ndarray:
    target_chunk_shape = (w_cur, *y_shape[1:])
    if mask_shape == y_shape:
        return np.asarray(mask_slice, dtype=bool)
    if len(y_shape) == 3:
        if len(mask_shape) == 2 and mask_shape == (y_shape[0], y_shape[2]):
            return np.broadcast_to(mask_slice[:, None, :], target_chunk_shape)
        if len(mask_shape) == 1 and mask_shape == (y_shape[0],):
            return np.broadcast_to(mask_slice[:, None, None], target_chunk_shape)
    elif len(y_shape) == 4:
        if len(mask_shape) == 3 and mask_shape == (y_shape[0], y_shape[2], y_shape[3]):
            return np.broadcast_to(mask_slice[:, None, :, :], target_chunk_shape)
        if len(mask_shape) == 2 and mask_shape == (y_shape[0], y_shape[3]):
            return np.broadcast_to(mask_slice[:, None, None, :], target_chunk_shape)
        if len(mask_shape) == 2 and mask_shape == (y_shape[0], y_shape[1]):
            return np.broadcast_to(mask_slice[:, :, None, None], target_chunk_shape)
        if len(mask_shape) == 1 and mask_shape == (y_shape[0],):
            return np.broadcast_to(mask_slice[:, None, None, None], target_chunk_shape)
    return np.broadcast_to(mask_slice, target_chunk_shape)


def _iter_aligned_seq2init_chunks(
    labels_path: Path,
    preds_path: Path,
    *,
    y_shape: tuple[int, ...],
    pred_is_npy: bool,
    has_mask1: bool,
    mask_shape: tuple[int, ...] | None,
    window_order: np.ndarray | None,
    chunk_size: int = STREAMING_CHUNK_SIZE,
) -> Iterator[tuple[np.ndarray, np.ndarray, np.ndarray | None]]:
    pred_key = None if pred_is_npy else "preds"
    if window_order is not None:
        yt_arr = _load_small_npz_key(labels_path, "targets")
        with open_regular_nofollow(preds_path) as handle, np.load(
            handle, allow_pickle=False
        ) as zf:
            yp_arr = np.asarray(zf["preds"])[window_order]
        m_arr = (
            np.asarray(_load_small_npz_key(labels_path, "mask1"), dtype=bool)
            if has_mask1
            else None
        )
        m_bcast = (
            _broadcast_win_mask_chunk(m_arr, y_shape, m_arr.shape, y_shape[0]).ravel()
            if m_arr is not None
            else None
        )
        yt_flat = yt_arr.ravel()
        yp_flat = yp_arr.ravel()
        total = int(yt_flat.size)
        for start in range(0, total, chunk_size):
            end = min(start + chunk_size, total)
            yield (
                yt_flat[start:end],
                yp_flat[start:end],
                m_bcast[start:end] if m_bcast is not None else None,
            )
        return

    yt_iter = iter_array_file_chunks(labels_path, key="targets", chunk_size=chunk_size)
    yp_iter = iter_array_file_chunks(preds_path, key=pred_key, chunk_size=chunk_size)

    if not has_mask1:
        for yt_c, yp_c in zip(yt_iter, yp_iter, strict=True):
            yield yt_c, yp_c, None
        return

    assert mask_shape is not None
    if mask_shape == y_shape:
        m_iter = iter_array_file_chunks(labels_path, key="mask1", chunk_size=chunk_size)
        for yt_c, yp_c, m_c in zip(yt_iter, yp_iter, m_iter, strict=True):
            yield yt_c, yp_c, np.asarray(m_c, dtype=bool)
        return

    if len(y_shape) == 2 and mask_shape == (y_shape[1],):
        n_tracks, _track_len = y_shape
        yt_cur = _ChunkCursor(yt_iter)
        yp_cur = _ChunkCursor(yp_iter)
        for _t in range(n_tracks):
            for m_c in iter_array_file_chunks(labels_path, key="mask1", chunk_size=chunk_size):
                m_bool = np.asarray(m_c, dtype=bool)
                n_c = int(m_bool.size)
                yield yt_cur.take(n_c), yp_cur.take(n_c), m_bool
        return

    # Windowed lower-rank mask1 broadcast (windowed datasets are compact)
    m_full = np.asarray(_load_small_npz_key(labels_path, "mask1"), dtype=bool)
    elems_per_win = int(math.prod(y_shape[1:]))
    wins_per_chunk = max(1, chunk_size // max(1, elems_per_win))
    yt_cur = _ChunkCursor(yt_iter)
    yp_cur = _ChunkCursor(yp_iter)
    n_win = int(y_shape[0])
    for w_start in range(0, n_win, wins_per_chunk):
        w_end = min(w_start + wins_per_chunk, n_win)
        w_cur = w_end - w_start
        m_chunk = _broadcast_win_mask_chunk(
            m_full[w_start:w_end], y_shape, mask_shape, w_cur
        ).ravel()
        n_c = w_cur * elems_per_win
        yield yt_cur.take(n_c), yp_cur.take(n_c), m_chunk


def _resolve_window_order_if_needed(
    prepared: PreparedSplitFiles,
    labels_path: Path,
    preds_path: Path,
    *,
    is_windowed: bool,
    pred_is_npy: bool,
) -> np.ndarray | None:
    if not is_windowed:
        return None
    label_keys = _inspect_npz_keys(labels_path)
    if "row_id.npy" not in label_keys:
        return None
    label_ids = [s.strip() for s in _decode_str_list(_load_small_npz_key(labels_path, "row_id"))]
    if pred_is_npy:
        return None
    pred_keys = _inspect_npz_keys(preds_path)
    if "row_id.npy" not in pred_keys:
        return None
    pred_ids = [s.strip() for s in _decode_str_list(_load_small_npz_key(preds_path, "row_id"))]
    if pred_ids == label_ids:
        return None
    if len(pred_ids) != len(label_ids) or len(set(pred_ids)) != len(pred_ids) or set(
        pred_ids
    ) != set(label_ids):
        raise ValueError("Prediction row_ids do not match validation labels")
    idx_by_id = {rid: idx for idx, rid in enumerate(pred_ids)}
    return np.asarray([idx_by_id[rid] for rid in label_ids], dtype=np.int64)


def _iter_label_and_mask_chunks(
    labels_path: Path,
    *,
    y_shape: tuple[int, ...],
    has_mask1: bool,
    mask_shape: tuple[int, ...] | None,
    chunk_size: int = STREAMING_CHUNK_SIZE,
) -> Iterator[tuple[np.ndarray, np.ndarray | None]]:
    yt_iter = iter_array_file_chunks(labels_path, key="targets", chunk_size=chunk_size)
    if not has_mask1:
        for yt_c in yt_iter:
            yield yt_c, None
        return
    assert mask_shape is not None
    if mask_shape == y_shape:
        m_iter = iter_array_file_chunks(labels_path, key="mask1", chunk_size=chunk_size)
        for yt_c, m_c in zip(yt_iter, m_iter, strict=True):
            yield yt_c, np.asarray(m_c, dtype=bool)
        return
    if len(y_shape) == 2 and mask_shape == (y_shape[1],):
        n_tracks, _ = y_shape
        yt_cur = _ChunkCursor(yt_iter)
        for _t in range(n_tracks):
            for m_c in iter_array_file_chunks(labels_path, key="mask1", chunk_size=chunk_size):
                m_bool = np.asarray(m_c, dtype=bool)
                yield yt_cur.take(int(m_bool.size)), m_bool
        return
    m_full = np.asarray(_load_small_npz_key(labels_path, "mask1"), dtype=bool)
    elems_per_win = int(math.prod(y_shape[1:]))
    wins_per_chunk = max(1, chunk_size // max(1, elems_per_win))
    yt_cur = _ChunkCursor(yt_iter)
    n_win = int(y_shape[0])
    for w_start in range(0, n_win, wins_per_chunk):
        w_end = min(w_start + wins_per_chunk, n_win)
        w_cur = w_end - w_start
        m_chunk = _broadcast_win_mask_chunk(
            m_full[w_start:w_end], y_shape, mask_shape, w_cur
        ).ravel()
        yield yt_cur.take(w_cur * elems_per_win), m_chunk


def _extract_sampled_targets_and_tracks(
    labels_path: Path,
    *,
    y_shape: tuple[int, ...],
    has_mask1: bool,
    mask_shape: tuple[int, ...] | None,
    n_active_expected: int,
    sample_indices: np.ndarray,
    is_windowed: bool,
    is_multitrack: bool,
    n_tracks: int,
) -> tuple[np.ndarray, np.ndarray]:
    m_sample = int(sample_indices.size)
    y_true_s = np.empty(m_sample, dtype=np.float64)
    track_s = np.empty(m_sample, dtype=np.int32)

    active_offset = 0
    flat_offset = 0
    sample_cursor = 0
    for yt_c, m_c in _iter_label_and_mask_chunks(
        labels_path,
        y_shape=y_shape,
        has_mask1=has_mask1,
        mask_shape=mask_shape,
    ):
        yt_1d = np.asarray(yt_c).ravel()
        n_c = int(yt_1d.size)
        if n_c == 0:
            continue
        valid = np.isfinite(yt_1d)
        if m_c is not None:
            valid &= np.asarray(m_c, dtype=bool).ravel()

        if bool(np.all(valid)):
            n_act_c = n_c
            act_flat_pos: np.ndarray | None = None
            yt_act = yt_1d
        else:
            local_act = np.flatnonzero(valid)
            n_act_c = int(local_act.size)
            if n_act_c == 0:
                flat_offset += n_c
                continue
            act_flat_pos = flat_offset + local_act
            yt_act = yt_1d[local_act]

        if sample_cursor < m_sample:
            end_cursor = sample_cursor + int(
                np.searchsorted(
                    sample_indices[sample_cursor:], active_offset + n_act_c, side="left"
                )
            )
            if end_cursor > sample_cursor:
                local_idx = sample_indices[sample_cursor:end_cursor] - active_offset
                y_true_s[sample_cursor:end_cursor] = yt_act[local_idx].astype(np.float64)
                if not is_multitrack or n_tracks <= 1:
                    track_s[sample_cursor:end_cursor] = 0
                else:
                    picked_flat = (
                        flat_offset + local_idx
                        if act_flat_pos is None
                        else act_flat_pos[local_idx]
                    )
                    if is_windowed:
                        win_track_span = int(math.prod(y_shape[2:]))
                        track_s[sample_cursor:end_cursor] = (
                            (picked_flat // win_track_span) % n_tracks
                        ).astype(np.int32)
                    else:
                        track_s[sample_cursor:end_cursor] = (
                            picked_flat // y_shape[1]
                        ).astype(np.int32)
                sample_cursor = end_cursor

        active_offset += n_act_c
        flat_offset += n_c

    if active_offset != n_active_expected or sample_cursor != m_sample:
        raise ValueError(
            f"Sample extraction mismatch: active={active_offset}/{n_active_expected}, "
            f"sampled={sample_cursor}/{m_sample}"
        )
    return y_true_s, track_s


def _score_sampled_epic_or_profile(
    yt_s: np.ndarray,
    yp_s: np.ndarray,
    track_s: np.ndarray,
    *,
    metric: str,
    n_tracks: int,
    config: Seq2InitiationConfig,
) -> float | None:
    axis, stat_raw = metric.split(".", 1)
    stat_key = (
        stat_raw[len("macro_") :]
        if (axis == "epic" and stat_raw.startswith("macro_"))
        else stat_raw
    )
    per_track_vals: list[float] = []

    for t in range(n_tracks):
        mask_t = track_s == t if n_tracks > 1 else slice(None)
        yt_t = yt_s[mask_t]
        yp_t = yp_s[mask_t]
        if yt_t.size == 0:
            continue
        if axis == "epic":
            ep = compute_epic_scores(
                yt_t,
                yp_t,
                score_scale=config.score_scale,
                noise_threshold=config.noise_threshold,
            )
            val = safe_finite_float(ep.get(stat_key))
        else:
            valid = denoise_valid_mask(yt_t, noise_threshold=config.noise_threshold)
            yt_v = yt_t[valid]
            yp_v = yp_t[valid]
            pos_mask = yt_v > 0.0
            cont = continuous_prauc_rocauc(pos_mask, yp_v)
            ranks = positives_rank_metrics(
                yt_v[pos_mask], yp_v[pos_mask], epic_zero_fallback=False
            )
            sp_dense = ranks["spearman_dense"]
            prof_map: dict[str, Any] = {
                "geom_mean": (
                    float(math.sqrt(max(cont["prauc"], 0.0) * max(sp_dense, 0.0)))
                    if sp_dense is not None
                    else None
                ),
                "prauc": cont["prauc"],
                "rocauc": cont["rocauc"],
                "spearman_dense": sp_dense,
                "spearman_avg": ranks["spearman_avg"],
                "pearson": ranks["pearson"],
            }
            val = safe_finite_float(prof_map.get(stat_key))
        if val is None:
            return None
        per_track_vals.append(val)

    if not per_track_vals:
        return None
    return float(np.mean(per_track_vals))


class Seq2InitiationTask:
    """Two-half `seq2initiation` (`TargetKind.PROFILE_1D`) `TaskSpec` implementation."""

    name: str = "seq2initiation"
    target_kind: TargetKind = TargetKind.PROFILE_1D
    brief_path: Path = _BRIEF_PATH
    default_primary_metric: str = "profile.geom_mean"
    metric_directions: Mapping[str, bool] = METRIC_DIRECTIONS

    def resolve_default_primary_metric(
        self,
        task_config: Mapping[str, Any] | None = None,
    ) -> str:
        """Resolve config-aware default metric (`epic.geom_mean` for `preset='epic'`)."""
        cfg = Seq2InitiationConfig.from_mapping(task_config)
        if cfg.preset == "epic":
            return "epic.geom_mean"
        return self.default_primary_metric

    def get_brief(self) -> str:
        """Return the Zone 2 agent brief text."""
        return _BRIEF_PATH.read_text(encoding="utf-8")

    def get_templates(self) -> dict[str, str]:
        """Return starter template file contents keyed by filename."""
        return {
            filename: (TEMPLATE_DIR / filename).read_text(encoding="utf-8")
            for filename in TEMPLATE_FILES
        }

    def prepare_dataset(
        self,
        bundle: DatasetBundle,
        *,
        public_dir: Path,
        sealed_dir: Path,
        seed: int = 42,
    ) -> PreparedSplitFiles:
        """Ingest, contig-split, label-strip, RC-probe, and checksum `seq2initiation` splits."""
        return prepare_seq2initiation_dataset(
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
        """Run fail-closed contig, interval, strand, GC, and uppercase-MinHash audits."""
        return audit_seq2initiation_splits(
            prepared,
            task_config=task_config,
            homology_threshold=homology_threshold,
        )

    def load_native_manifest_entries(
        self, manifest_path: Path
    ) -> list[tuple[str, Path, Path, bool]]:
        """Load `(species, genome_fasta, template_bed, species_explicit)` entries from YAML."""
        return _load_native_manifest_entries(manifest_path)

    def validate_and_unpermute_predictions(
        self,
        prepared: PreparedSplitFiles,
        raw_preds_path: Path,
        unpermuted_out_path: Path,
        *,
        is_rc: bool = False,
        task_config: Mapping[str, Any] | None = None,
    ) -> Path:
        """Validate untrusted `.npz`/`.npy` predictions (`allow_pickle=False`) & unpermute."""
        return validate_and_unpermute_seq2initiation_predictions(
            prepared,
            raw_preds_path,
            unpermuted_out_path,
            is_rc=is_rc,
            task_config=task_config,
        )

    def prepare_ood_suite(
        self,
        suite_name: str,
        suite_path: Path,
        prepared: PreparedSplitFiles,
        scratch_root: Path,
        *,
        seed: int = 42,
        task_config: Mapping[str, Any] | None = None,
    ) -> tuple[Path, Path, Path | None]:
        """Prepare a sealed OOD suite (`inputs_entry, labels_path, optional_mount_dir`)."""
        return prepare_seq2initiation_ood_suite(
            suite_name,
            suite_path,
            prepared,
            scratch_root,
            seed=seed,
            task_config=task_config,
        )

    def compute_trivial_floor(
        self,
        prepared: PreparedSplitFiles,
        *,
        primary_metric: str | None = None,
        task_config: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Evaluate the no-parameter constant-mean training-signal baseline floor."""
        return compute_seq2initiation_trivial_floor(
            prepared,
            primary_metric=primary_metric,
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
        """Grade 1D initiation predictions on Zone 1 sealed labels with 50 kb block bootstrap."""
        return evaluate_seq2initiation(
            prepared,
            predictions_path,
            primary_metric=primary_metric,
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
        return evaluate_seq2initiation_ood(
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
        """Stream `val_labels` and `predictions_path` to write `error_signature.npz`."""
        assert_no_symlinks(prepared.val_labels_path)
        assert_no_symlinks(predictions_path)
        config = _merge_init_config(prepared, task_config)
        sig_mode: Literal["residual", "prediction"] = (
            "prediction"
            if (config.preset == "epic" or (primary_metric or "").startswith("epic."))
            else "residual"
        )
        geometry = str(prepared.metadata.get("geometry", "windowed"))
        is_windowed = prepared.val_inputs_mount_dir is None and geometry == "windowed"

        y_shape, _, _, _ = inspect_array_metadata(prepared.val_labels_path, key="targets")
        label_keys = _inspect_npz_keys(prepared.val_labels_path)
        if config.val_mask == "mask1" and "mask1.npy" not in label_keys:
            raise ValueError("val_mask='mask1' requested, but val_labels lacks 'mask1'")
        has_mask1 = (config.val_mask != "all") and ("mask1.npy" in label_keys)
        mask_shape = (
            inspect_array_metadata(prepared.val_labels_path, key="mask1")[0]
            if has_mask1
            else None
        )

        # Probe prediction format (.npy vs .npz with 'preds')
        try:
            pred_shape, _, pred_dtype, pred_is_npy = inspect_array_metadata(
                predictions_path, key="preds"
            )
        except zipfile.BadZipFile:
            pred_shape, _, pred_dtype, pred_is_npy = inspect_array_metadata(
                predictions_path, key=None
            )
        if pred_dtype.hasobject or pred_dtype == np.bool_ or not np.issubdtype(
            pred_dtype, np.number
        ):
            raise ValueError(f"Predictions must have numeric dtype, got {pred_dtype}")
        if pred_shape != y_shape:
            raise ValueError(
                f"Prediction shape {pred_shape} does not match expected {y_shape}"
            )

        window_order = _resolve_window_order_if_needed(
            prepared,
            prepared.val_labels_path,
            predictions_path,
            is_windowed=is_windowed,
            pred_is_npy=pred_is_npy,
        )
        total_elems = int(math.prod(y_shape))

        def _chunks() -> Iterator[tuple[np.ndarray, np.ndarray, np.ndarray | None]]:
            for yt_c, yp_c, m_c in _iter_aligned_seq2init_chunks(
                prepared.val_labels_path,
                predictions_path,
                y_shape=y_shape,
                pred_is_npy=pred_is_npy,
                has_mask1=has_mask1,
                mask_shape=mask_shape,
                window_order=window_order,
            ):
                if not bool(np.all(np.isfinite(yp_c))):
                    raise ValueError("Predictions contain non-finite values")
                yield yt_c, yp_c, m_c

        sig = compute_streaming_error_signature(
            _chunks,
            known_total_elems=total_elems,
            has_mask=has_mask1,
            mode=sig_mode,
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
        """Compute 50/50 blend gain on `epic.*`/`profile.*` sample or bounded contiguous splits."""
        assert_no_symlinks(prepared.val_labels_path)
        assert_no_symlinks(preds_a_path)
        assert_no_symlinks(preds_b_path)
        config = _merge_init_config(prepared, task_config)
        metric = primary_metric or self.resolve_default_primary_metric(task_config)
        higher_is_better = resolve_seq2initiation_metric_direction(metric)
        require_unit = config.requires_unit_interval(metric) or metric.startswith("epic.")

        axis = metric.split(".", 1)[0] if "." in metric else ""
        if axis not in {"epic", "profile", "active", "multiscale", "strand"}:
            return None

        y_shape, _, _, _ = inspect_array_metadata(prepared.val_labels_path, key="targets")
        total_elems = int(math.prod(y_shape))
        if total_elems < 2:
            return None

        geometry = str(prepared.metadata.get("geometry", "windowed"))
        is_windowed = prepared.val_inputs_mount_dir is None and geometry == "windowed"
        n_tracks = len(prepared.target_columns)
        is_multitrack = bool(
            prepared.metadata.get(
                "is_multitrack",
                (len(y_shape) == 4) if is_windowed else (len(y_shape) == 2),
            )
        )

        # Contiguous-window/interval metrics require <= 262,144 elements to evaluate exact real fn.
        if axis in {"active", "multiscale", "strand"} and total_elems > SIGNATURE_MAX_SAMPLE:
            return None

        # Exact contiguous regime (fits <= 262,144 elements): run exact evaluate_seq2initiation
        if total_elems <= SIGNATURE_MAX_SAMPLE:
            rep_a = evaluate_seq2initiation(
                prepared,
                preds_a_path,
                primary_metric=metric,
                n_resamples=0,
                task_config=task_config,
            )
            rep_b = evaluate_seq2initiation(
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

            def _load_aligned_small(path: Path) -> np.ndarray:
                _, _, _, is_npy = inspect_array_metadata(path, key="preds")
                if is_npy:
                    with open_regular_nofollow(path) as handle:
                        arr = np.asarray(np.load(handle, allow_pickle=False), dtype=np.float64)
                else:
                    with open_regular_nofollow(path) as handle, np.load(
                        handle, allow_pickle=False
                    ) as zf:
                        arr = np.asarray(zf["preds"], dtype=np.float64)
                win_ord = _resolve_window_order_if_needed(
                    prepared,
                    prepared.val_labels_path,
                    path,
                    is_windowed=is_windowed,
                    pred_is_npy=is_npy,
                )
                return arr[win_ord] if win_ord is not None else arr

            y_a = _load_aligned_small(preds_a_path)
            y_b = _load_aligned_small(preds_b_path)
            if y_a.shape != y_shape or y_b.shape != y_shape:
                return None
            y_blend = (0.5 * (y_a + y_b)).astype(np.float32)
            if require_unit:
                y_blend = np.clip(y_blend, 0.0, 1.0)

            with tempfile.TemporaryDirectory(prefix="weave_s2i_blend_") as tmp_dir:
                blend_path = Path(tmp_dir) / "blend.npz"
                payload: dict[str, Any] = {"preds": y_blend}
                if is_windowed and "row_id.npy" in _inspect_npz_keys(prepared.val_labels_path):
                    payload["row_id"] = _load_small_npz_key(prepared.val_labels_path, "row_id")
                np.savez(blend_path, **payload)
                rep_blend = evaluate_seq2initiation(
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

        # Streaming sampled regime (total_elems > 262,144) for epic.* and profile.*
        label_keys = _inspect_npz_keys(prepared.val_labels_path)
        has_mask1 = (config.val_mask != "all") and ("mask1.npy" in label_keys)
        mask_shape = (
            inspect_array_metadata(prepared.val_labels_path, key="mask1")[0]
            if has_mask1
            else None
        )

        with tempfile.TemporaryDirectory(prefix="weave_s2i_sig_") as tmp_dir:
            tmp_root = Path(tmp_dir)
            if sig_a_path is not None:
                sig_a = load_error_signature_npz(sig_a_path)
            else:
                tmp_a = tmp_root / "sig_a.npz"
                self.build_error_signature(
                    prepared,
                    preds_a_path,
                    tmp_a,
                    primary_metric=metric,
                    task_config=task_config,
                )
                sig_a = load_error_signature_npz(tmp_a)

            if sig_b_path is not None:
                sig_b = load_error_signature_npz(sig_b_path)
            else:
                tmp_b = tmp_root / "sig_b.npz"
                self.build_error_signature(
                    prepared,
                    preds_b_path,
                    tmp_b,
                    primary_metric=metric,
                    task_config=task_config,
                )
                sig_b = load_error_signature_npz(tmp_b)

        n_active = int(sig_a["n_active"])
        if n_active != int(sig_b["n_active"]) or n_active < 2:
            return None
        e_a = np.asarray(sig_a["residual_sample"], dtype=np.float64)
        e_b = np.asarray(sig_b["residual_sample"], dtype=np.float64)
        if e_a.shape != e_b.shape or e_a.size < 2:
            return None

        sample_indices = np.linspace(0, n_active - 1, int(e_a.size), dtype=np.int64)
        y_true_s, track_s = _extract_sampled_targets_and_tracks(
            prepared.val_labels_path,
            y_shape=y_shape,
            has_mask1=has_mask1,
            mask_shape=mask_shape,
            n_active_expected=n_active,
            sample_indices=sample_indices,
            is_windowed=is_windowed,
            is_multitrack=is_multitrack,
            n_tracks=n_tracks,
        )

        use_prediction_sig = (config.preset == "epic") or metric.startswith("epic.")
        mode_a = sig_a.get("signature_mode") or (
            "prediction" if use_prediction_sig else "residual"
        )
        mode_b = sig_b.get("signature_mode") or (
            "prediction" if use_prediction_sig else "residual"
        )
        y_a_s = (
            np.asarray(sig_a["prediction_sample"], dtype=np.float64)
            if "prediction_sample" in sig_a
            else (
                np.clip(y_true_s, 0.0, 1.0) + e_a
                if mode_a == "prediction"
                else (y_true_s + e_a)
            )
        )
        y_b_s = (
            np.asarray(sig_b["prediction_sample"], dtype=np.float64)
            if "prediction_sample" in sig_b
            else (
                np.clip(y_true_s, 0.0, 1.0) + e_b
                if mode_b == "prediction"
                else (y_true_s + e_b)
            )
        )
        y_blend_s = 0.5 * (y_a_s + y_b_s)
        if require_unit:
            y_a_s = np.clip(y_a_s, 0.0, 1.0)
            y_b_s = np.clip(y_b_s, 0.0, 1.0)
            y_blend_s = np.clip(y_blend_s, 0.0, 1.0)
        if not (
            bool(np.all(np.isfinite(y_a_s)))
            and bool(np.all(np.isfinite(y_b_s)))
            and bool(np.all(np.isfinite(y_blend_s)))
        ):
            return None

        score_a = _score_sampled_epic_or_profile(
            y_true_s, y_a_s, track_s, metric=metric, n_tracks=n_tracks, config=config
        )
        score_b = _score_sampled_epic_or_profile(
            y_true_s, y_b_s, track_s, metric=metric, n_tracks=n_tracks, config=config
        )
        blend_score = _score_sampled_epic_or_profile(
            y_true_s, y_blend_s, track_s, metric=metric, n_tracks=n_tracks, config=config
        )
        if score_a is None or score_b is None or blend_score is None:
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


TASK: TaskSpec = Seq2InitiationTask()

__all__ = [
    "METRIC_DIRECTIONS",
    "TASK",
    "Seq2InitiationConfig",
    "Seq2InitiationTask",
    "convert_submission_to_bed",
    "resolve_metric_direction",
    "validate_epic_submission",
    "write_epic_submission",
]
