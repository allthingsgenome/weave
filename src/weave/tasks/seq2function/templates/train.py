"""Minimal starter training script for `seq2function`."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser(description="Starter seq2function training entrypoint")
    parser.add_argument("--data-dir", type=Path, required=True, help="Path to public train data")
    parser.add_argument(
        "--output-dir", type=Path, required=True, help="Checkpoint output directory"
    )
    args = parser.parse_args()

    meta = json.loads((args.data_dir / "dataset_meta.json").read_text(encoding="utf-8"))
    train_df = pd.read_parquet(args.data_dir / "train.parquet")
    target_cols: list[str] = list(meta["target_columns"])

    means: dict[str, float] = {}
    for col in target_cols:
        vals = train_df[col].to_numpy(dtype=np.float64)
        fin = vals[np.isfinite(vals)]
        means[col] = float(np.mean(fin)) if fin.size > 0 else 0.0

    args.output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_payload = {
        "seq_column": meta["seq_column"],
        "target_columns": target_cols,
        "target_means": means,
    }
    (args.output_dir / "checkpoint.json").write_text(
        json.dumps(checkpoint_payload, indent=2) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
