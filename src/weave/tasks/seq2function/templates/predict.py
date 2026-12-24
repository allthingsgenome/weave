"""Universal `seq2function` prediction contract starter (`predict.py`)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser(description="seq2function prediction entrypoint")
    parser.add_argument("--input", type=Path, required=True, help="Unlabeled input parquet")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Trained checkpoint dir")
    parser.add_argument("--output", type=Path, required=True, help="Output predictions parquet")
    args = parser.parse_args()

    ckpt = json.loads((args.checkpoint / "checkpoint.json").read_text(encoding="utf-8"))
    target_cols: list[str] = list(ckpt["target_columns"])
    target_means: dict[str, float] = dict(ckpt["target_means"])

    input_df = pd.read_parquet(args.input)
    n_rows = len(input_df)
    out_data: dict[str, object] = {"row_id": input_df["row_id"].tolist()}
    for col in target_cols:
        out_data[col] = np.full(n_rows, float(target_means.get(col, 0.0)), dtype=np.float64)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(out_data).to_parquet(args.output, index=False)


if __name__ == "__main__":
    main()
