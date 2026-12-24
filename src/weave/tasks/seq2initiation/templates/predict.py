"""Universal `seq2initiation` prediction contract starter (`predict.py`)."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
from typing import Any

import numpy as np
import yaml


def _count_bed_positions(bed_path: Path) -> int:
    with open(bed_path, "rb") as raw_in:
        is_gz = raw_in.read(2) == b"\x1f\x8b"
    total = 0
    with (
        gzip.open(bed_path, "rt", encoding="utf-8")
        if is_gz
        else open(bed_path, encoding="utf-8")
    ) as handle:
        for line in handle:
            s = line.strip()
            if not s or s.startswith("#") or s.startswith("track ") or s.startswith("browser "):
                continue
            parts = s.split("\t") if "\t" in s else s.split()
            if len(parts) >= 3:
                total += int(parts[2]) - int(parts[1])
    return total


def _resolve_native_total_positions(manifest_path: Path, doc: dict[str, Any]) -> int:
    if "total_positions" in doc:
        return int(doc["total_positions"])
    if isinstance(doc.get("species"), list):
        total = 0
        for entry in doc["species"]:
            if isinstance(entry, dict) and "total_positions" in entry:
                total += int(entry["total_positions"])
            elif isinstance(entry, dict) and "template_bed" in entry:
                total += _count_bed_positions(manifest_path.parent / str(entry["template_bed"]))
        return total
    return _count_bed_positions(manifest_path.parent / str(doc["template_bed"]))


def main() -> None:
    parser = argparse.ArgumentParser(description="seq2initiation prediction entrypoint")
    parser.add_argument(
        "--input", type=Path, required=True, help="Unlabeled .npz or .init.yaml input"
    )
    parser.add_argument("--checkpoint", type=Path, required=True, help="Trained checkpoint dir")
    parser.add_argument("--output", type=Path, required=True, help="Output predictions .npz")
    args = parser.parse_args()

    ckpt = json.loads((args.checkpoint / "checkpoint.json").read_text(encoding="utf-8"))
    track_means: list[float] = [float(x) for x in ckpt["track_means"]]
    is_multitrack = bool(ckpt.get("is_multitrack", len(track_means) > 1))

    args.output.parent.mkdir(parents=True, exist_ok=True)

    if args.input.suffix.lower() == ".npz":
        with np.load(args.input, allow_pickle=False) as zf:
            row_id = np.asarray(zf["row_id"])
            seqs = np.asarray(zf["sequences"])
        n_rows = len(seqs)
        if n_rows == 0:
            seq_len = 0
        else:
            first = seqs[0]
            seq_str = first.decode("utf-8") if isinstance(first, (bytes, np.bytes_)) else str(first)
            seq_len = len(seq_str)

        if is_multitrack:
            preds = np.empty((n_rows, len(track_means), 2, seq_len), dtype=np.float32)
            for t, mean_val in enumerate(track_means):
                preds[:, t, :, :] = np.float32(mean_val)
        else:
            preds = np.full((n_rows, 2, seq_len), np.float32(track_means[0]), dtype=np.float32)

        with open(args.output, "wb") as handle:
            np.savez(handle, row_id=row_id, preds=preds)
        return

    doc = yaml.safe_load(args.input.read_text(encoding="utf-8"))
    if not isinstance(doc, dict):
        raise ValueError(f"Expected YAML mapping in {args.input}")
    total_positions = _resolve_native_total_positions(args.input, doc)
    manifest_tracks = doc.get("track_names")
    if isinstance(manifest_tracks, list) and len(manifest_tracks) > 1:
        is_multitrack = True

    if is_multitrack:
        preds = np.empty((len(track_means), total_positions), dtype=np.float32)
        for t, mean_val in enumerate(track_means):
            preds[t, :] = np.float32(mean_val)
    else:
        preds = np.full((total_positions,), np.float32(track_means[0]), dtype=np.float32)

    with open(args.output, "wb") as handle:
        np.savez(handle, preds=preds)


if __name__ == "__main__":
    main()
