"""Minimal starter training script for `seq2initiation` (windowed & native)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def _compute_track_means(targets: np.ndarray, *, is_windowed: bool) -> list[float]:
    if is_windowed:
        view = targets.transpose(1, 0, 2, 3) if targets.ndim == 4 else targets[None, ...]
    elif targets.ndim == 2:
        view = targets
    else:
        view = targets[None, :]

    means: list[float] = []
    for t in range(view.shape[0]):
        vals = view[t].astype(np.float64, copy=False).ravel()
        fin = vals[np.isfinite(vals)]
        means.append(float(np.mean(fin)) if fin.size > 0 else 0.0)
    return means


def main() -> None:
    parser = argparse.ArgumentParser(description="Starter seq2initiation training entrypoint")
    parser.add_argument("--data-dir", type=Path, required=True, help="Path to public train data")
    parser.add_argument(
        "--output-dir",
        "--out-dir",
        dest="output_dir",
        type=Path,
        required=True,
        help="Checkpoint output directory",
    )
    args = parser.parse_args()

    meta = json.loads((args.data_dir / "dataset_meta.json").read_text(encoding="utf-8"))
    geometry = str(meta.get("geometry", "windowed"))
    track_names: list[str] = list(meta.get("track_names", ["initiation"]))
    n_tracks = int(meta.get("n_tracks", len(track_names)))
    is_multitrack = bool(meta.get("is_multitrack", n_tracks > 1))

    cfg = meta.get("config") or {}
    preset = str(cfg.get("preset", "general"))
    req_unit_raw = cfg.get("require_unit_interval")
    require_unit_interval = bool(req_unit_raw) if req_unit_raw is not None else (preset == "epic")

    train_npz = args.data_dir / "train.npz"
    if geometry == "windowed" and train_npz.is_file():
        with np.load(train_npz, allow_pickle=False) as zf:
            targets = np.asarray(zf["targets"], dtype=np.float32)
        track_means = _compute_track_means(targets, is_windowed=True)
    else:
        targets = np.asarray(
            np.load(args.data_dir / "targets.npy", allow_pickle=False),
            dtype=np.float32,
        )
        track_means = _compute_track_means(targets, is_windowed=False)

    if require_unit_interval:
        track_means = [float(min(1.0, max(0.0, m))) for m in track_means]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_payload = {
        "geometry": geometry,
        "track_names": track_names,
        "n_tracks": n_tracks,
        "is_multitrack": is_multitrack,
        "track_means": track_means,
        "require_unit_interval": require_unit_interval,
    }
    (args.output_dir / "checkpoint.json").write_text(
        json.dumps(checkpoint_payload, indent=2) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
