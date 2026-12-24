"""Dataset loading, schema validation, label-stripping, permutation, and checksums."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Collection, Mapping
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from weave.paths import atomic_write_text
from weave.tasks.base import DatasetBundle, PreparedSplitFiles
from weave.types import TargetKind, canonical_json

_COMPLEMENT_TABLE = str.maketrans(
    "ACGTURYKMSWBDHVNacgturykmswbdhvn",
    "TGCAAYRMKSWVHDBNtgcaayrmkswvhdbn",
)
_NON_TARGET_COORD_COLS = frozenset(
    {"start", "end", "pos", "position", "length", "split", "fold"}
)


class Seq2FunctionConfig(BaseModel):
    """Flexible column-mapping and split-audit settings for `seq2function`."""

    model_config = ConfigDict(extra="ignore", allow_inf_nan=False)

    seq_col: str = Field(default="sequence", min_length=1)
    id_col: str = Field(default="row_id", min_length=1)
    target_cols: list[str] | None = None
    group_col: str | None = "feat_id"
    chrom_col: str | None = "chrom"
    strand_col: str | None = "sense"
    allele_group_col: str | None = "variant_id"
    allele_role_col: str | None = "allele_role"
    ood_target_col: str | None = None
    ood_target_cols: dict[str, str] = Field(default_factory=dict)
    ood_group_cols: dict[str, str] = Field(default_factory=dict)
    ood_role_cols: dict[str, str] = Field(default_factory=dict)
    homology_k: int | None = Field(default=None, ge=3, le=31)
    homology_threshold: float = Field(default=0.5, gt=0.0, le=1.0)
    minhash_num_perm: int = Field(default=128, ge=16)
    strand_aware: bool = False

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any] | None) -> Seq2FunctionConfig:
        """Construct configuration from an optional mapping, defaulting cleanly."""
        if not raw:
            return cls()
        return cls.model_validate(dict(raw))


def reverse_complement(seq: str) -> str:
    """Return DNA/RNA IUPAC reverse complement of `seq`."""
    return seq.translate(_COMPLEMENT_TABLE)[::-1]


def sha256_file(path: Path) -> str:
    """Return hex SHA-256 digest for `path`."""
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


def _decode_h5_strings(values: np.ndarray) -> list[str]:
    out: list[str] = []
    for item in values.tolist():
        if isinstance(item, (bytes, np.bytes_)):
            out.append(bytes(item).decode("utf-8"))
        elif item is None:
            out.append("")
        else:
            out.append(str(item))
    return out


def _decode_h5_col_attr(raw_attr: Any) -> list[str]:
    if isinstance(raw_attr, np.ndarray):
        items = raw_attr.tolist()
    elif isinstance(raw_attr, (list, tuple)):
        items = list(raw_attr)
    else:
        return []
    cols: list[str] = []
    for item in items:
        if isinstance(item, (bytes, np.bytes_)):
            cols.append(bytes(item).decode("utf-8"))
        else:
            cols.append(str(item))
    return cols


def _load_hdf5_table(path: Path) -> pd.DataFrame:
    columns: dict[str, Any] = {}
    with h5py.File(path, "r") as handle:
        group: h5py.Group = handle
        top_datasets = [k for k, v in handle.items() if isinstance(v, h5py.Dataset)]
        top_groups = [k for k, v in handle.items() if isinstance(v, h5py.Group)]
        if not top_datasets and len(top_groups) == 1:
            sub = handle[top_groups[0]]
            if isinstance(sub, h5py.Group):
                group = sub

        for key, item in group.items():
            if not isinstance(item, h5py.Dataset):
                continue
            arr = item[...]
            if arr.ndim == 1:
                if arr.dtype.kind in {"S", "O", "U"}:
                    columns[key] = _decode_h5_strings(arr)
                else:
                    columns[key] = arr
            elif arr.ndim == 2:
                if arr.shape[1] == 1:
                    col_1d = arr[:, 0]
                    columns[key] = (
                        _decode_h5_strings(col_1d)
                        if col_1d.dtype.kind in {"S", "O", "U"}
                        else col_1d
                    )
                else:
                    attr_cols = _decode_h5_col_attr(
                        item.attrs.get("columns", item.attrs.get("target_cols"))
                    )
                    if len(attr_cols) == arr.shape[1]:
                        col_names = attr_cols
                    else:
                        prefix = (
                            "target"
                            if key in {"y", "target", "targets", "label", "labels"}
                            else key
                        )
                        col_names = [f"{prefix}_{j}" for j in range(arr.shape[1])]
                    for j, cname in enumerate(col_names):
                        columns[cname] = arr[:, j]
            else:
                raise ValueError(
                    f"Unsupported HDF5 dataset rank {arr.ndim} for {key!r} in {path}"
                )

    if not columns:
        raise ValueError(f"No 1D/2D datasets found in HDF5 file {path}")
    return pd.DataFrame(columns)


def load_table(path: Path) -> pd.DataFrame:
    """Load a tabular dataset from Parquet, CSV, TSV, or HDF5 without clipping `NaN`/`±inf`."""
    resolved = path.expanduser().resolve()
    if not resolved.exists():
        raise FileNotFoundError(f"Dataset file not found: {resolved}")

    suffixes = [s.lower() for s in resolved.suffixes]
    if not suffixes:
        raise ValueError(f"Cannot infer dataset format without extension: {resolved}")

    last = suffixes[-1]
    prev = suffixes[-2] if len(suffixes) >= 2 else ""

    if last in {".parquet", ".pq"}:
        return pd.read_parquet(resolved)
    if last in {".tsv", ".txt"} or (last == ".gz" and prev in {".tsv", ".txt"}):
        return pd.read_csv(resolved, sep="\t")
    if last == ".csv" or (last == ".gz" and prev == ".csv"):
        return pd.read_csv(resolved, sep=",")
    if last in {".h5", ".hdf5"}:
        return _load_hdf5_table(resolved)
    raise ValueError(f"Unsupported dataset format {''.join(suffixes)!r} for {resolved}")


def detect_target_columns(df: pd.DataFrame, config: Seq2FunctionConfig) -> list[str]:
    """Resolve explicit target columns or auto-detect numeric target columns."""
    if config.target_cols:
        missing = [c for c in config.target_cols if c not in df.columns]
        if missing:
            raise ValueError(f"Configured target_cols missing from dataset: {missing}")
        return list(config.target_cols)

    excluded = {
        config.seq_col,
        config.id_col,
        "row_id",
        config.group_col,
        config.chrom_col,
        config.strand_col,
        config.allele_group_col,
        config.allele_role_col,
    }
    excluded_clean = {c for c in excluded if c is not None}

    numeric_cols: list[str] = []
    for col in df.columns:
        col_str = str(col)
        if col_str in excluded_clean:
            continue
        series = df[col]
        if pd.api.types.is_bool_dtype(series):
            continue
        if pd.api.types.is_numeric_dtype(series):
            numeric_cols.append(col_str)

    filtered = [c for c in numeric_cols if c.lower() not in _NON_TARGET_COORD_COLS]
    candidates = filtered if filtered else numeric_cols
    if not candidates:
        raise ValueError(
            f"Could not auto-detect numeric target columns from columns {list(df.columns)}"
        )
    return candidates


def _normalize_sequences(df: pd.DataFrame, seq_col: str, *, context: str) -> pd.DataFrame:
    if seq_col not in df.columns:
        raise ValueError(f"Missing sequence column {seq_col!r} in {context}")
    out = df.copy()
    raw = out[seq_col]
    if raw.isna().any():
        raise ValueError(f"Null/NaN values found in sequence column {seq_col!r} ({context})")
    cleaned = [str(v).strip().upper() for v in raw.tolist()]
    if any(not s for s in cleaned):
        raise ValueError(f"Empty sequence strings found in {seq_col!r} ({context})")
    out[seq_col] = cleaned
    return out


def _assign_row_id(
    df: pd.DataFrame,
    *,
    id_col: str,
    prefix: str,
    context: str,
) -> pd.DataFrame:
    out = df.copy()
    if id_col in out.columns:
        raw_ids = out[id_col]
        if raw_ids.isna().any():
            raise ValueError(f"Null/NaN values found in id column {id_col!r} ({context})")
        ids = [str(v).strip() for v in raw_ids.tolist()]
        if any(not v for v in ids):
            raise ValueError(f"Empty values found in id column {id_col!r} ({context})")
        if len(set(ids)) != len(ids):
            raise ValueError(f"Duplicate IDs found in id column {id_col!r} ({context})")
        out["row_id"] = ids
        if id_col != "row_id":
            out = out.drop(columns=[id_col])
    else:
        out["row_id"] = [f"{prefix}_{i}" for i in range(len(out))]
    return out


def _coerce_targets_float64(
    df: pd.DataFrame,
    target_cols: list[str],
    *,
    context: str,
) -> pd.DataFrame:
    out = df.copy()
    for col in target_cols:
        if col not in out.columns:
            raise ValueError(f"Missing target column {col!r} in {context}")
        out[col] = pd.to_numeric(out[col], errors="raise").astype(np.float64)
    return out


def _select_label_columns(
    df: pd.DataFrame,
    *,
    seq_col: str,
    target_cols: list[str],
    config: Seq2FunctionConfig,
    extra_cols: tuple[str, ...] = (),
) -> list[str]:
    ordered: list[str] = ["row_id", seq_col, *target_cols]
    optional = [
        config.group_col,
        config.chrom_col,
        config.strand_col,
        config.allele_group_col,
        config.allele_role_col,
        *extra_cols,
    ]
    for col in optional:
        if col is not None and col in df.columns and col not in ordered:
            ordered.append(col)
    return ordered


def parse_ood_group_spec(spec: str) -> tuple[str, ...]:
    """Parse a single column or `+`-delimited composite OOD group column spec."""
    raw = spec.strip()
    if not raw:
        raise ValueError("OOD group column specification must be non-empty")
    parts = tuple(tok.strip() for tok in raw.split("+"))
    if any(not p for p in parts):
        raise ValueError(
            f"Invalid OOD group column specification {spec!r}; empty segment around '+'"
        )
    return parts


def resolve_ood_group_spec(
    suite: str,
    config: Seq2FunctionConfig,
    available_cols: Collection[str],
) -> tuple[str | None, tuple[str, ...]]:
    """Resolve `(group_spec, component_columns)` for an OOD suite (fail-closed on missing cols)."""
    col_set = set(available_cols)
    if suite in config.ood_group_cols:
        spec = config.ood_group_cols[suite]
        cols = parse_ood_group_spec(spec)
        missing = [c for c in cols if c not in col_set]
        if missing:
            raise ValueError(
                f"{suite} OOD dataset missing configured group column(s) {missing} "
                f"(from ood_group_cols[{suite!r}]={spec!r})"
            )
        return spec, cols

    if suite == "ism":
        if "promoter_id" not in col_set:
            raise ValueError(
                "ISM OOD dataset requires 'promoter_id' column "
                "(or configure ood_group_cols['ism'] / --ood-group-col ism=<col>)"
            )
        return "promoter_id", ("promoter_id",)

    if suite == "motif_grammar":
        if "profile_id" not in col_set:
            raise ValueError(
                "motif_grammar OOD dataset requires 'profile_id' column "
                "(or configure ood_group_cols['motif_grammar'] / "
                "--ood-group-col motif_grammar=<col>)"
            )
        return "profile_id", ("profile_id",)

    if suite == "synthetic":
        if "length_bucket" in col_set:
            return "length_bucket", ("length_bucket",)
        return None, ()

    if config.group_col is not None and config.group_col in col_set:
        return config.group_col, (config.group_col,)
    return None, ()


def resolve_ood_role_col(
    suite: str,
    config: Seq2FunctionConfig,
    available_cols: Collection[str],
) -> str | None:
    """Resolve optional role column (e.g. WT/MUT) for an OOD suite, failing closed if missing."""
    raw = config.ood_role_cols.get(suite)
    if raw is None:
        return None
    role_col = raw.strip()
    if not role_col:
        raise ValueError(f"Configured ood_role_cols[{suite!r}] must be non-empty")
    if role_col not in set(available_cols):
        raise ValueError(
            f"{suite} OOD dataset missing configured role column {role_col!r} "
            f"(from ood_role_cols[{suite!r}])"
        )
    return role_col


def _prepare_ood_suite(
    suite: str,
    path: Path,
    *,
    config: Seq2FunctionConfig,
    target_cols: list[str],
    ood_dir: Path,
    rng: np.random.Generator,
) -> tuple[Path, Path, str | None]:
    ood_df = load_table(path)
    seq_col = config.seq_col if config.seq_col in ood_df.columns else "sequence"
    ood_df = _normalize_sequences(ood_df, seq_col, context=f"ood:{suite}")
    ood_df = _assign_row_id(ood_df, id_col=config.id_col, prefix=suite, context=f"ood:{suite}")

    group_cols: tuple[str, ...] = ()
    role_col: str | None = None
    if suite != "heldout_test":
        _, group_cols = resolve_ood_group_spec(suite, config, ood_df.columns)
        role_col = resolve_ood_role_col(suite, config, ood_df.columns)

    configured_col = config.ood_target_cols.get(suite) or config.ood_target_col
    if configured_col is not None and configured_col not in target_cols:
        raise ValueError(
            f"Configured ood_target_col {configured_col!r} for suite {suite!r} "
            f"is not in dataset target_cols {target_cols}"
        )

    mapped_target_col: str | None = None
    if all(c in ood_df.columns for c in target_cols):
        ood_targets = list(target_cols)
    elif "target" in ood_df.columns:
        if len(target_cols) == 1:
            ood_targets = ["target"]
            mapped_target_col = configured_col or target_cols[0]
        elif configured_col is not None:
            ood_targets = ["target"]
            mapped_target_col = configured_col
        else:
            raise ValueError(
                f"OOD suite {suite!r} has single 'target' column for multi-target task "
                f"{target_cols}; set task_config['ood_target_col'] (or "
                f"task_config['ood_target_cols'][{suite!r}]) to map which target column it grades"
            )
    elif configured_col is not None and configured_col in ood_df.columns:
        ood_targets = [configured_col]
        mapped_target_col = configured_col
    else:
        raise ValueError(
            f"OOD suite {suite!r} missing target columns {target_cols} (or 'target')"
        )

    ood_df = _coerce_targets_float64(ood_df, ood_targets, context=f"ood:{suite}")

    n_ood = len(ood_df)
    perm = rng.permutation(n_ood) if n_ood > 1 else np.arange(n_ood, dtype=np.int64)
    ood_perm_df = ood_df.iloc[perm].reset_index(drop=True)
    ood_inputs_df = ood_perm_df.drop(columns=ood_targets)
    assert set(ood_inputs_df.columns).isdisjoint(set(ood_targets)), (
        f"Target column leakage detected in OOD unlabeled inputs for {suite!r}"
    )

    extra_cols = tuple(
        dict.fromkeys([*group_cols, *((role_col,) if role_col is not None else ())])
    )

    label_cols = _select_label_columns(
        ood_df,
        seq_col=seq_col,
        target_cols=ood_targets,
        config=config,
        extra_cols=extra_cols,
    )
    ood_labels_df = ood_df[label_cols].copy()

    inputs_path = ood_dir / f"{suite}_inputs_unlabeled.parquet"
    labels_path = ood_dir / f"{suite}_labels.parquet"
    ood_inputs_df.to_parquet(inputs_path, index=False)
    ood_labels_df.to_parquet(labels_path, index=False)
    return inputs_path, labels_path, mapped_target_col


def prepare_seq2function_dataset(
    bundle: DatasetBundle,
    *,
    public_dir: Path,
    sealed_dir: Path,
    seed: int = 42,
) -> PreparedSplitFiles:
    """Prepare public train/example_submission and Zone 1 sealed val/OOD split artifacts."""
    config = Seq2FunctionConfig.from_mapping(bundle.task_config)
    public_root = public_dir.expanduser().resolve()
    sealed_root = sealed_dir.expanduser().resolve()
    ood_root = sealed_root / "ood"
    public_root.mkdir(parents=True, exist_ok=True)
    sealed_root.mkdir(parents=True, exist_ok=True)
    ood_root.mkdir(parents=True, exist_ok=True)

    train_df = load_table(bundle.train_path)
    val_df = load_table(bundle.val_path)
    if len(train_df) == 0 or len(val_df) == 0:
        raise ValueError(
            "Train and val datasets must be non-empty "
            f"(got train={len(train_df)}, val={len(val_df)})"
        )

    train_df = _normalize_sequences(train_df, config.seq_col, context="train")
    val_df = _normalize_sequences(val_df, config.seq_col, context="val")
    train_df = _assign_row_id(train_df, id_col=config.id_col, prefix="train", context="train")
    val_df = _assign_row_id(val_df, id_col=config.id_col, prefix="val", context="val")

    target_cols = detect_target_columns(train_df, config)
    train_df = _coerce_targets_float64(train_df, target_cols, context="train")
    val_df = _coerce_targets_float64(val_df, target_cols, context="val")

    n_val = len(val_df)
    rng = np.random.default_rng(seed)
    if n_val > 1:
        perm = rng.permutation(n_val)
        if np.array_equal(perm, np.arange(n_val)):
            perm = np.roll(perm, 1)
    else:
        perm = np.arange(n_val, dtype=np.int64)

    val_perm_df = val_df.iloc[perm].reset_index(drop=True)
    val_inputs_df = val_perm_df.drop(columns=target_cols)
    assert set(val_inputs_df.columns).isdisjoint(set(target_cols)), (
        "Target columns leaked into val_inputs_unlabeled.parquet"
    )

    rc_val_inputs_df = val_inputs_df.copy()
    rc_val_inputs_df[config.seq_col] = [
        reverse_complement(seq) for seq in rc_val_inputs_df[config.seq_col].tolist()
    ]

    example_sub_data: dict[str, Any] = {"row_id": val_inputs_df["row_id"].tolist()}
    for col in target_cols:
        example_sub_data[col] = np.zeros(n_val, dtype=np.float64)
    example_sub_df = pd.DataFrame(example_sub_data)

    val_label_cols = _select_label_columns(
        val_df,
        seq_col=config.seq_col,
        target_cols=target_cols,
        config=config,
    )
    val_labels_df = val_df[val_label_cols].copy()

    train_out = public_root / "train.parquet"
    example_sub_out = public_root / "example_submission.parquet"
    meta_out = public_root / "dataset_meta.json"
    val_inputs_out = sealed_root / "val_inputs_unlabeled.parquet"
    val_labels_out = sealed_root / "val_labels.parquet"
    val_perm_out = sealed_root / "val_row_permutation.npy"
    rc_val_inputs_out = sealed_root / "rc_val_inputs_unlabeled.parquet"

    train_df.to_parquet(train_out, index=False)
    example_sub_df.to_parquet(example_sub_out, index=False)
    val_inputs_df.to_parquet(val_inputs_out, index=False)
    val_labels_df.to_parquet(val_labels_out, index=False)
    rc_val_inputs_df.to_parquet(rc_val_inputs_out, index=False)
    np.save(val_perm_out, perm.astype(np.int64))

    feature_cols = [c for c in val_inputs_df.columns if c != "row_id"]
    public_meta = {
        "task_name": "seq2function",
        "target_kind": TargetKind.SCALAR.value,
        "id_column": "row_id",
        "seq_column": config.seq_col,
        "target_columns": target_cols,
        "feature_columns": feature_cols,
        "n_train": len(train_df),
        "n_val": int(n_val),
        "column_mapping": config.model_dump(mode="json"),
    }
    atomic_write_text(meta_out, json.dumps(public_meta, indent=2, sort_keys=True) + "\n")

    ood_inputs_paths: dict[str, Path] = {}
    ood_labels_paths: dict[str, Path] = {}
    ood_target_mapping: dict[str, str] = {}
    ood_sources = dict(bundle.ood_paths)
    if bundle.test_path is not None and "heldout_test" not in ood_sources:
        ood_sources["heldout_test"] = bundle.test_path

    for suite, ood_path in sorted(ood_sources.items()):
        in_p, lbl_p, mapped_col = _prepare_ood_suite(
            suite,
            ood_path,
            config=config,
            target_cols=target_cols,
            ood_dir=ood_root,
            rng=rng,
        )
        ood_inputs_paths[suite] = in_p
        ood_labels_paths[suite] = lbl_p
        if mapped_col is not None:
            ood_target_mapping[suite] = mapped_col

    manifest: dict[str, str] = {
        "train": sha256_file(train_out),
        "example_submission": sha256_file(example_sub_out),
        "dataset_meta": sha256_file(meta_out),
        "val_inputs": sha256_file(val_inputs_out),
        "val_labels": sha256_file(val_labels_out),
        "val_permutation": sha256_file(val_perm_out),
        "rc_val_inputs": sha256_file(rc_val_inputs_out),
    }
    for suite, in_p in ood_inputs_paths.items():
        manifest[f"ood.{suite}.inputs"] = sha256_file(in_p)
    for suite, lbl_p in ood_labels_paths.items():
        manifest[f"ood.{suite}.labels"] = sha256_file(lbl_p)

    checksums_out = sealed_root / "checksums.json"
    atomic_write_text(checksums_out, json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    dataset_sha256 = hashlib.sha256(canonical_json(manifest).encode("utf-8")).hexdigest()

    return PreparedSplitFiles(
        task_name="seq2function",
        target_kind=TargetKind.SCALAR,
        id_column="row_id",
        target_columns=target_cols,
        feature_columns=feature_cols,
        train_path=train_out,
        val_inputs_path=val_inputs_out,
        val_labels_path=val_labels_out,
        val_permutation_path=val_perm_out,
        example_submission_path=example_sub_out,
        rc_val_inputs_path=rc_val_inputs_out,
        ood_inputs_paths=ood_inputs_paths,
        ood_labels_paths=ood_labels_paths,
        n_train=len(train_df),
        n_val=int(n_val),
        sha256_manifest=manifest,
        dataset_sha256=dataset_sha256,
        metadata={
            "column_mapping": config.model_dump(mode="json"),
            "ood_target_mapping": ood_target_mapping,
        },
    )


__all__ = [
    "Seq2FunctionConfig",
    "detect_target_columns",
    "load_table",
    "parse_ood_group_spec",
    "prepare_seq2function_dataset",
    "resolve_ood_group_spec",
    "resolve_ood_role_col",
    "reverse_complement",
    "sha256_file",
]
