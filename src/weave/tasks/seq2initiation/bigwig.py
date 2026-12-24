"""Lazy `figwig`-first / `pyBigWig`-fallback adapter for `.bw`, `.bigWig`, and `.fw` tracks."""

from __future__ import annotations

import importlib
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np

from weave.paths import assert_no_symlinks


def _optional_import(module_name: str) -> Any | None:
    try:
        return importlib.import_module(module_name)
    except ImportError:
        return None


def _normalize_batch_output(arr: Any, n_rows: int, width: int) -> np.ndarray:
    out = np.asarray(arr, dtype=np.float32)
    if out.ndim == 3 and out.shape[1] == 1:
        out = out[:, 0, :]
    elif out.ndim == 1 and n_rows == 1:
        out = out.reshape(1, width)
    if out.shape != (n_rows, width):
        raise ValueError(
            f"Unexpected figwig array shape {out.shape}; expected ({n_rows}, {width})"
        )
    return out


def _read_with_figwig(
    figwig_mod: Any,
    path: Path,
    intervals: Sequence[tuple[str, int, int]],
) -> np.ndarray:
    if not intervals:
        return np.empty(0, dtype=np.float32)

    is_fw = path.suffix.lower() == ".fw"
    reader_cls = (
        getattr(figwig_mod, "FigWigReader", None)
        or getattr(figwig_mod, "BigWigReader", None)
        if is_fw
        else getattr(figwig_mod, "BigWigReader", None)
    )

    if reader_cls is not None:
        reader = reader_cls(str(path))
        try:
            if callable(getattr(reader, "values", None)):
                chunks = [
                    np.asarray(reader.values(chrom, start, end), dtype=np.float32).reshape(-1)
                    for chrom, start, end in intervals
                    if end > start
                ]
                return np.concatenate(chunks) if chunks else np.empty(0, dtype=np.float32)

            if callable(getattr(reader, "read", None)):
                by_width: dict[int, list[tuple[int, str, int]]] = defaultdict(list)
                for idx, (chrom, start, end) in enumerate(intervals):
                    width = end - start
                    if width > 0:
                        by_width[width].append((idx, chrom, start))

                ordered_parts: list[np.ndarray | None] = [None] * len(intervals)
                for width, group in by_width.items():
                    chroms = [item[1] for item in group]
                    starts = [item[2] for item in group]
                    batch = _normalize_batch_output(
                        reader.read(chroms, starts, width=width),
                        len(group),
                        width,
                    )
                    for row_i, (orig_idx, _, _) in enumerate(group):
                        ordered_parts[orig_idx] = batch[row_i]
                non_empty = [part for part in ordered_parts if part is not None]
                return np.concatenate(non_empty) if non_empty else np.empty(0, dtype=np.float32)
        finally:
            close_fn = getattr(reader, "close", None)
            if callable(close_fn):
                close_fn()

    read_fn = (
        getattr(figwig_mod, "read_figwig", None)
        or getattr(figwig_mod, "read_bigwig", None)
        if is_fw
        else getattr(figwig_mod, "read_bigwig", None)
    )
    if callable(read_fn):
        by_width = defaultdict(list)
        for idx, (chrom, start, end) in enumerate(intervals):
            width = end - start
            if width > 0:
                by_width[width].append((idx, chrom, start))
        ordered_parts = [None] * len(intervals)
        for width, group in by_width.items():
            chroms = [item[1] for item in group]
            starts = [item[2] for item in group]
            batch = _normalize_batch_output(
                read_fn([str(path)], chroms, starts, width=width),
                len(group),
                width,
            )
            for row_i, (orig_idx, _, _) in enumerate(group):
                ordered_parts[orig_idx] = batch[row_i]
        non_empty = [part for part in ordered_parts if part is not None]
        return np.concatenate(non_empty) if non_empty else np.empty(0, dtype=np.float32)

    raise ImportError(
        "Installed 'figwig' module lacks BigWigReader/FigWigReader/read_bigwig interfaces"
    )


def _read_with_pybigwig(
    pybw_mod: Any,
    path: Path,
    intervals: Sequence[tuple[str, int, int]],
) -> np.ndarray:
    if not intervals:
        return np.empty(0, dtype=np.float32)

    handle = pybw_mod.open(str(path))
    try:
        chunks = [
            np.asarray(handle.values(chrom, start, end, numpy=True), dtype=np.float32).reshape(-1)
            for chrom, start, end in intervals
            if end > start
        ]
        return np.concatenate(chunks) if chunks else np.empty(0, dtype=np.float32)
    finally:
        close_fn = getattr(handle, "close", None)
        if callable(close_fn):
            close_fn()


def _apply_sign_mode(
    arr: np.ndarray,
    *,
    path: Path,
    sign_mode: Literal["auto", "nonnegative", "negate"],
) -> tuple[np.ndarray, bool]:
    if arr.size == 0:
        return arr.astype(np.float32, copy=False), sign_mode == "negate"

    min_val = float(np.min(arr))
    max_val = float(np.max(arr))

    if sign_mode == "nonnegative":
        if min_val < 0.0:
            raise ValueError(
                f"Track {path} contains negative values (min={min_val}) "
                "with sign_mode='nonnegative'"
            )
        return arr.astype(np.float32, copy=False), False

    if sign_mode == "negate":
        if max_val > 0.0:
            raise ValueError(
                f"Track {path} contains positive values (max={max_val}) with sign_mode='negate'"
            )
        negated = np.where(arr == 0.0, np.float32(0.0), -arr).astype(np.float32, copy=False)
        return negated, True

    if sign_mode == "auto":
        if min_val < 0.0 and max_val > 0.0:
            raise ValueError(
                f"Mixed-sign values in track {path} (min={min_val}, max={max_val}); "
                "cannot infer sign_mode='auto'"
            )
        if min_val < 0.0:
            return np.abs(arr).astype(np.float32, copy=False), True
        return arr.astype(np.float32, copy=False), False

    raise ValueError(f"Unsupported sign_mode {sign_mode!r}")


def read_bigwig_intervals(
    path: Path,
    intervals: Sequence[tuple[str, int, int]],
    *,
    sign_mode: Literal["auto", "nonnegative", "negate"] = "nonnegative",
) -> tuple[np.ndarray, bool]:
    """Read `intervals` from `.bw`/`.bigWig`/`.fw` via `figwig` (preferred) or `pyBigWig`.

    Returns `(concat_float32, abs_applied)`.
    """
    if sign_mode not in ("auto", "nonnegative", "negate"):
        raise ValueError(f"Unsupported sign_mode {sign_mode!r}")
    assert_no_symlinks(path)
    for chrom, start, end in intervals:
        if start < 0 or end < start:
            raise ValueError(f"Invalid interval {chrom}:{start}-{end}")

    is_fw = path.suffix.lower() == ".fw"
    figwig_mod = _optional_import("figwig")
    if figwig_mod is not None:
        raw = _read_with_figwig(figwig_mod, path, intervals)
    elif is_fw:
        raise ImportError(
            "Reading FigWig (.fw) files requires optional package 'figwig'. "
            "Install with: pixi add --pypi figwig"
        )
    else:
        pybw_mod = _optional_import("pyBigWig")
        if pybw_mod is None:
            raise ImportError(
                "Reading BigWig (.bw/.bigWig) files requires optional package 'figwig' "
                "or 'pyBigWig'. Install with: pixi add --pypi figwig (or pixi add pybigwig)"
            )
        raw = _read_with_pybigwig(pybw_mod, path, intervals)

    arr = np.asarray(raw, dtype=np.float32)
    if np.isnan(arr).any():
        arr = np.where(np.isnan(arr), np.float32(0.0), arr).astype(np.float32, copy=False)
    if not np.isfinite(arr).all():
        raise ValueError(f"Non-finite values (Inf/-Inf) read from track {path}")

    return _apply_sign_mode(arr, path=path, sign_mode=sign_mode)


__all__ = ["read_bigwig_intervals"]
