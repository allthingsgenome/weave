"""Unit tests for the opt-in local prior architecture catalog (`weave.lab.catalog`)."""

from __future__ import annotations

import json
import os
import stat
import threading
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from weave.lab.catalog import (
    MAX_CATALOG_FILE_BYTES,
    MAX_CATALOG_TOTAL_BYTES,
    MAX_PRIORS_INDEX_BYTES,
    CatalogEntry,
    CatalogError,
    CatalogIndex,
    default_catalog_dir,
    inspect_catalog_entry,
    list_catalog_entries,
    publish_lab_to_catalog,
    remove_catalog_entry,
    stage_catalog_priors_for_lab,
    validate_entry_id,
)
from weave.lab.db import LabDB
from weave.lab.workspace import EvalArchiveManifest
from weave.paths import (
    LabPaths,
    PathContainmentError,
    SymlinkViolationError,
    atomic_write_text,
    hash_directory_tree,
)
from weave.types import (
    BranchRecord,
    BranchState,
    CampaignPolicy,
    DecisionAction,
    DecisionRecord,
    EvalReceipt,
    ExplorationMode,
    FeedbackMode,
)


def _write_lab_policy(paths: LabPaths, policy: CampaignPolicy) -> None:
    paths.ensure_dirs()
    atomic_write_text(paths.policy_path, policy.canonical_json() + "\n", mode=0o600)
    atomic_write_text(paths.policy_sha256_path, policy.canonical_sha256() + "\n", mode=0o600)


def _archive_code_files(
    paths: LabPaths,
    eval_id: int,
    files: dict[str, str | bytes],
    *,
    write_manifest: bool = True,
) -> tuple[Path, str]:
    """Create a verified `archive/eval_NNNN/{code_snapshot,manifest.json}` fixture."""
    eval_dir = paths.archive_dir / f"eval_{eval_id:04d}"
    code_dir = eval_dir / "code_snapshot"
    env_dir = eval_dir / "env"
    code_dir.mkdir(parents=True, exist_ok=True)
    env_dir.mkdir(parents=True, exist_ok=True)

    for rel, content in files.items():
        dst = code_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(content, bytes):
            dst.write_bytes(content)
        else:
            dst.write_text(content, encoding="utf-8")

    code_sha = hash_directory_tree(code_dir)
    if write_manifest:
        manifest = EvalArchiveManifest(
            eval_id=eval_id,
            archive_dir=eval_dir,
            code_snapshot_dir=code_dir,
            code_tree_sha256=code_sha,
            env_dir=env_dir,
            git_commit=f"deadbeef{eval_id:04d}",
        )
        atomic_write_text(
            eval_dir / "manifest.json",
            manifest.model_dump_json(indent=2) + "\n",
            mode=0o444,
        )
    return code_dir, code_sha


def _make_lab_fixture(
    tmp_path: Path,
    lab_id: str,
    *,
    task_name: str = "seq2function",
    primary_metric: str = "fragment_all.pearson_r",
    higher_is_better: bool = True,
    feedback_mode: FeedbackMode = FeedbackMode.FULL,
    anchors: dict[str, Any] | None = None,
    branches: list[BranchRecord] | None = None,
    evals: list[tuple[EvalReceipt, dict[str, str | bytes]]] | None = None,
    decisions: list[DecisionRecord] | None = None,
) -> LabPaths:
    weave_home = tmp_path / ".weave"
    paths = LabPaths.for_lab(lab_id, weave_home=weave_home)
    is_portfolio = bool(branches)
    policy = CampaignPolicy(
        lab_id=lab_id,
        task_name=task_name,
        primary_metric=primary_metric,
        higher_is_better=higher_is_better,
        feedback_mode=feedback_mode,
        exploration_mode=ExplorationMode.PORTFOLIO if is_portfolio else ExplorationMode.SINGLE,
        portfolio_branches=max(2, len(branches)) if is_portfolio else 1,
        max_parallel_branches=min(2, max(2, len(branches))) if is_portfolio else 1,
    )
    _write_lab_policy(paths, policy)

    db = LabDB(paths.db_path)
    try:
        if anchors is not None:
            db.save_anchors(anchors)
        for br in branches or []:
            db.upsert_branch(br.model_copy(update={"best_eval_id": None}))
        for receipt, code_files in evals or []:
            _, code_sha = _archive_code_files(paths, receipt.eval_id, code_files)
            stored = receipt.model_copy(update={"code_tree_sha256": code_sha})
            db.insert_eval(stored)
        for br in branches or []:
            if br.best_eval_id is not None:
                db.upsert_branch(br)
        for dec in decisions or []:
            db.insert_decision(dec)
    finally:
        db.close()
    return paths


def _make_receipt(
    eval_id: int,
    lab_id: str,
    *,
    phase: str = "research",
    branch_id: str | None = None,
    primary_metric: str = "fragment_all.pearson_r",
    higher_is_better: bool = True,
    primary_score: float | None = 0.75,
    sbs_score: float | None = 0.5,
    infer_s: float = 1.5,
    ckpt_mb: float = 10.0,
    feedback_mode: FeedbackMode = FeedbackMode.FULL,
    audit_flags: list[str] | None = None,
    created_at: datetime | None = None,
) -> EvalReceipt:
    assert phase in ("baseline", "research", "ood_test")
    return EvalReceipt(
        eval_id=eval_id,
        lab_id=lab_id,
        branch_id=branch_id,
        phase=phase,  # type: ignore[arg-type]
        primary_metric=primary_metric,
        higher_is_better=higher_is_better,
        primary_score=primary_score,
        feedback_mode=feedback_mode,
        sbs_score=sbs_score,
        infer_s=infer_s,
        ckpt_mb=ckpt_mb,
        audit_flags=audit_flags or [],
        created_at=created_at or datetime(2026, 12, 29, 8, eval_id, tzinfo=UTC),
    )


def _restore_tree_perms(root: Path) -> None:
    """Helper for cleaning up read-only `0o555`/`0o444` test dirs after assertions."""
    if not root.exists() or os.path.islink(root):
        return
    for cur, dirs, files in os.walk(root):
        os.chmod(cur, 0o700)
        for d in dirs:
            os.chmod(Path(cur) / d, 0o700)
        for f in files:
            os.chmod(Path(cur) / f, 0o600)


# ---------------------------------------------------------------------------
# Validation & schema tests
# ---------------------------------------------------------------------------


def test_default_catalog_dir_and_entry_id_validation(tmp_path: Path) -> None:
    wh = tmp_path / "custom_weave"
    assert default_catalog_dir(wh) == wh.resolve() / "catalog"

    assert validate_entry_id("convnext-v1.0_best") == "convnext-v1.0_best"
    assert validate_entry_id("A" * 128) == "A" * 128

    for bad in (
        "",
        ".",
        "..",
        "../escape",
        "foo/bar",
        "foo\\bar",
        ".leading-dot",
        "-leading-dash",
        "has space",
        "bad\x00nul",
        "A" * 129,
    ):
        with pytest.raises(ValueError):
            validate_entry_id(bad)


def test_catalog_models_enforce_strict_pydantic_rules() -> None:
    sha = "a" * 64
    entry = CatalogEntry(
        entry_id="prior-1",
        source_lab_id="lab-1",
        source_eval_id=1,
        task_name="seq2function",
        primary_metric="pearson_r",
        code_sha256=sha,
        entry_sha256=sha,
    )
    assert entry.schema_version == 1

    # extra="forbid"
    with pytest.raises(ValidationError):
        CatalogEntry(
            entry_id="prior-1",
            source_lab_id="lab-1",
            source_eval_id=1,
            task_name="seq2function",
            primary_metric="pearson_r",
            code_sha256=sha,
            entry_sha256=sha,
            unexpected_field="nope",  # type: ignore[call-arg]
        )

    # allow_inf_nan=False
    with pytest.raises(ValidationError):
        CatalogEntry(
            entry_id="prior-1",
            source_lab_id="lab-1",
            source_eval_id=1,
            task_name="seq2function",
            primary_metric="pearson_r",
            primary_score=float("nan"),
            code_sha256=sha,
            entry_sha256=sha,
        )

    # Mismatched index key rejected
    with pytest.raises(ValidationError):
        CatalogIndex(entries={"wrong-key": entry})


# ---------------------------------------------------------------------------
# Publish, list, inspect, remove lifecycle
# ---------------------------------------------------------------------------


def test_publish_default_best_research_eval_and_explicit_eval_id(tmp_path: Path) -> None:
    cat_dir = tmp_path / "catalog"
    branch = BranchRecord(
        branch_id="convnext",
        lab_id="lab-alpha",
        display_name="ConvNeXt",
        architecture_family="ConvNeXt-1D",
        hypothesis="Multi-scale dilated convs improve regulatory activity prediction",
        state=BranchState.ACTIVE,
        best_eval_id=2,
    )
    paths = _make_lab_fixture(
        tmp_path,
        "lab-alpha",
        anchors={"auto_baseline": {"primary_score": 0.60}},
        branches=[branch],
        evals=[
            (
                _make_receipt(1, "lab-alpha", phase="baseline", primary_score=0.60),
                {"predict.py": "print('baseline')\n"},
            ),
            (
                _make_receipt(
                    2,
                    "lab-alpha",
                    phase="research",
                    branch_id="convnext",
                    primary_score=0.78,
                    sbs_score=0.72,
                    infer_s=2.1,
                    ckpt_mb=18.5,
                ),
                {"predict.py": "print('convnext-v2')\n", "src/model.py": "class Net: pass\n"},
            ),
            # Higher score, but violated eval_limits -> MUST be skipped by default selector!
            (
                _make_receipt(
                    3,
                    "lab-alpha",
                    phase="research",
                    branch_id="convnext",
                    primary_score=0.95,
                    audit_flags=["limit_exceeded:max_infer_s"],
                ),
                {"predict.py": "print('too-slow')\n"},
            ),
            # Sealed ood_test eval -> MUST NEVER be picked or explicitly publishable!
            (
                _make_receipt(
                    4,
                    "lab-alpha",
                    phase="ood_test",
                    branch_id="convnext",
                    primary_score=0.99,
                ),
                {"predict.py": "print('ood')\n"},
            ),
        ],
        decisions=[
            DecisionRecord(
                lab_id="lab-alpha",
                branch_id="convnext",
                action=DecisionAction.KEEP,
                rationale="Dilated ConvNeXt beat baseline by +0.18 Pearson r",
                eval_id=2,
                promoted=True,
                best_eval_id=2,
            )
        ],
    )

    # Default publish picks best valid research eval (#2), skipping limit-violator #3 & ood_test #4
    entry = publish_lab_to_catalog(
        paths,
        entry_id="alpha-convnext",
        tags=["ConvNeXt", "dilated", "convnext"],
        catalog_dir=cat_dir,
    )
    assert entry.entry_id == "alpha-convnext"
    assert entry.source_lab_id == "lab-alpha"
    assert entry.source_eval_id == 2
    assert entry.source_branch_id == "convnext"
    assert entry.architecture_family == "ConvNeXt-1D"
    assert entry.summary == "Dilated ConvNeXt beat baseline by +0.18 Pearson r"
    assert entry.primary_score == pytest.approx(0.78)
    assert entry.anchor_score == pytest.approx(0.60)
    assert entry.gain_over_anchor == pytest.approx(0.18)
    assert entry.sbs_score == pytest.approx(0.72)
    assert entry.tags == ["ConvNeXt", "dilated"]

    # Check lockfile & index permissions (0o600)
    assert (cat_dir / "catalog.lock").is_file()
    assert ((cat_dir / "index.json").stat().st_mode & 0o777) == 0o600
    manifest_mode = (cat_dir / "entries" / "alpha-convnext" / "manifest.json").stat().st_mode
    assert (manifest_mode & 0o777) == 0o600

    # Duplicate without overwrite fails
    with pytest.raises(CatalogError, match="already exists"):
        publish_lab_to_catalog(paths, entry_id="alpha-convnext", catalog_dir=cat_dir)

    # Explicit eval_id=1 publishes baseline eval cleanly
    entry_base = publish_lab_to_catalog(
        paths,
        eval_id=1,
        entry_id="alpha-baseline",
        summary="Clean baseline",
        catalog_dir=cat_dir,
    )
    assert entry_base.source_eval_id == 1
    assert entry_base.primary_score == pytest.approx(0.60)
    assert entry_base.gain_over_anchor == pytest.approx(0.0)

    # Explicit ood_test eval_id MUST be rejected
    with pytest.raises(CatalogError, match="ood_test"):
        publish_lab_to_catalog(paths, eval_id=4, entry_id="alpha-ood", catalog_dir=cat_dir)

    # Overwrite=True replaces entry cleanly
    replaced = publish_lab_to_catalog(
        paths,
        eval_id=2,
        entry_id="alpha-convnext",
        summary="Updated summary",
        overwrite=True,
        catalog_dir=cat_dir,
    )
    assert replaced.summary == "Updated summary"


def test_publish_fallback_to_baseline_and_lower_is_better_direction(tmp_path: Path) -> None:
    cat_dir = tmp_path / "catalog"
    # Lab with ONLY baseline evals + lower_is_better metric
    paths = _make_lab_fixture(
        tmp_path,
        "lab-mse",
        task_name="seq2initiation",
        primary_metric="jsd_loss",
        higher_is_better=False,
        anchors={"trivial": 0.50},
        evals=[
            (
                _make_receipt(
                    1,
                    "lab-mse",
                    phase="baseline",
                    primary_metric="jsd_loss",
                    higher_is_better=False,
                    primary_score=0.35,
                ),
                {"predict.py": "print('loss-0.35')\n"},
            ),
            (
                _make_receipt(
                    2,
                    "lab-mse",
                    phase="baseline",
                    primary_metric="jsd_loss",
                    higher_is_better=False,
                    primary_score=0.22,
                ),
                {"predict.py": "print('loss-0.22')\n"},
            ),
        ],
    )

    entry = publish_lab_to_catalog(paths, catalog_dir=cat_dir)
    assert entry.source_eval_id == 2
    assert entry.higher_is_better is False
    assert entry.primary_score == pytest.approx(0.22)
    assert entry.anchor_score == pytest.approx(0.50)
    # Lower is better -> gain = anchor - score = +0.28
    assert entry.gain_over_anchor == pytest.approx(0.28)


def test_list_inspect_tamper_detection_and_remove(tmp_path: Path) -> None:
    cat_dir = tmp_path / "catalog"
    assert list_catalog_entries(catalog_dir=cat_dir) == []
    assert remove_catalog_entry("missing-entry", catalog_dir=cat_dir) is False

    lab_a = _make_lab_fixture(
        tmp_path,
        "lab-a",
        task_name="seq2function",
        anchors={"auto_baseline": 0.50},
        evals=[
            (
                _make_receipt(
                    1,
                    "lab-a",
                    primary_score=0.65,
                    sbs_score=0.60,
                    created_at=datetime(2026, 12, 29, 1, 0, tzinfo=UTC),
                ),
                {"predict.py": "x = 1\n", "model/net.py": "class A: pass\n"},
            )
        ],
    )
    lab_b = _make_lab_fixture(
        tmp_path,
        "lab-b",
        task_name="seq2function",
        anchors={"auto_baseline": 0.50},
        evals=[
            (
                _make_receipt(
                    1,
                    "lab-b",
                    primary_score=0.80,
                    sbs_score=0.75,
                    created_at=datetime(2026, 12, 29, 2, 0, tzinfo=UTC),
                ),
                {"predict.py": "x = 2\n"},
            )
        ],
    )
    lab_c = _make_lab_fixture(
        tmp_path,
        "lab-c",
        task_name="seq2initiation",
        primary_metric="profile_corr",
        anchors={"auto_baseline": 0.40},
        evals=[
            (
                _make_receipt(
                    1,
                    "lab-c",
                    primary_metric="profile_corr",
                    primary_score=0.75,
                    sbs_score=0.90,
                    created_at=datetime(2026, 12, 29, 3, 0, tzinfo=UTC),
                ),
                {"predict.py": "x = 3\n"},
            )
        ],
    )

    publish_lab_to_catalog(lab_a, entry_id="entry-a", tags=["cnn", "fast"], catalog_dir=cat_dir)
    publish_lab_to_catalog(lab_b, entry_id="entry-b", tags=["transformer"], catalog_dir=cat_dir)
    publish_lab_to_catalog(lab_c, entry_id="entry-c", tags=["CNN"], catalog_dir=cat_dir)

    # Sorted by gain_over_anchor desc: entry-c (+0.35), entry-b (+0.30), entry-a (+0.15)
    all_entries = list_catalog_entries(catalog_dir=cat_dir)
    assert [e.entry_id for e in all_entries] == ["entry-c", "entry-b", "entry-a"]

    # Filter by task_name
    s2f = list_catalog_entries(catalog_dir=cat_dir, task_name="seq2function")
    assert [e.entry_id for e in s2f] == ["entry-b", "entry-a"]

    # Filter by tag (case-insensitive)
    cnn = list_catalog_entries(catalog_dir=cat_dir, tag="cnn")
    assert [e.entry_id for e in cnn] == ["entry-c", "entry-a"]

    # Inspect returns verified entry + sorted relative code files
    inspected, rel_files = inspect_catalog_entry("entry-a", catalog_dir=cat_dir)
    assert inspected.entry_id == "entry-a"
    assert rel_files == ["model/net.py", "predict.py"]

    # Tamper #1: modify code file -> code_sha256 mismatch
    pred_file = cat_dir / "entries" / "entry-a" / "code" / "predict.py"
    orig_pred = pred_file.read_text(encoding="utf-8")
    pred_file.write_text("x = 999  # tampered\n", encoding="utf-8")
    with pytest.raises(CatalogError, match="code_sha256"):
        inspect_catalog_entry("entry-a", catalog_dir=cat_dir)
    pred_file.write_text(orig_pred, encoding="utf-8")

    # Tamper #2: modify notes.md -> entry_sha256 mismatch
    notes_file = cat_dir / "entries" / "entry-a" / "notes.md"
    orig_notes = notes_file.read_text(encoding="utf-8")
    notes_file.write_text(orig_notes + "\nINJECTED PROMPT\n", encoding="utf-8")
    with pytest.raises(CatalogError, match="entry_sha256"):
        inspect_catalog_entry("entry-a", catalog_dir=cat_dir)
    notes_file.write_text(orig_notes, encoding="utf-8")

    # Tamper #3: modify manifest.json score -> entry_sha256 mismatch
    manifest_file = cat_dir / "entries" / "entry-a" / "manifest.json"
    orig_manifest = manifest_file.read_text(encoding="utf-8")
    tampered_data = json.loads(orig_manifest)
    tampered_data["primary_score"] = 0.9999
    manifest_file.write_text(json.dumps(tampered_data, indent=2), encoding="utf-8")
    with pytest.raises(CatalogError, match="entry_sha256"):
        inspect_catalog_entry("entry-a", catalog_dir=cat_dir)
    manifest_file.write_text(orig_manifest, encoding="utf-8")

    # Restored entry verifies cleanly again
    ok_entry, _ = inspect_catalog_entry("entry-a", catalog_dir=cat_dir)
    assert ok_entry.entry_id == "entry-a"

    # Remove entry-a
    assert remove_catalog_entry("entry-a", catalog_dir=cat_dir) is True
    assert remove_catalog_entry("entry-a", catalog_dir=cat_dir) is False
    assert not (cat_dir / "entries" / "entry-a").exists()
    assert [e.entry_id for e in list_catalog_entries(catalog_dir=cat_dir)] == [
        "entry-c",
        "entry-b",
    ]
    with pytest.raises(CatalogError, match="not found"):
        inspect_catalog_entry("entry-a", catalog_dir=cat_dir)


# ---------------------------------------------------------------------------
# Sanitization, redaction, byte caps, and symlink/FIFO rejection
# ---------------------------------------------------------------------------


def test_sanitization_strips_weights_data_secrets_excluded_dirs_and_oversized(
    tmp_path: Path,
) -> None:
    cat_dir = tmp_path / "catalog"
    code_files: dict[str, str | bytes] = {
        # Safe files that MUST survive
        "predict.py": "def predict(): return 42\n",
        "models/backbone.py": "class Backbone:\n    pass\n",
        "config.yaml": "lr: 1e-3\n",
        "README.md": "# Architecture\n",
        # Forbidden binary/weight/data/secret files that MUST be stripped
        "weights.pt": b"fake-pt-weights",
        "model.pth": b"fake-pth",
        "best.ckpt": b"fake-ckpt",
        "model.safetensors": b"fake-st",
        "model.onnx": b"fake-onnx",
        "weights.bin": b"fake-bin",
        "state.pkl": b"fake-pkl",
        "state.pickle": b"fake-pickle",
        "train.parquet": b"PAR1fake",
        "val.pq": b"PAR1fake",
        "arrays.npz": b"PKfake",
        "embed.npy": b"\x93NUMPY",
        "tracks.h5": b"HDFfake",
        "tracks.hdf5": b"HDFfake",
        "signal.bw": b"bw",
        "signal.bigwig": b"bw",
        "genome.fa": ">chr1\nACGT\n",
        "genome.fasta": ">chr1\nACGT\n",
        "reads.fastq": "@r1\nACGT\n+\nIIII\n",
        "reads.fq": "@r1\nACGT\n+\nIIII\n",
        "align.bam": b"bam",
        "peaks.bed": "chr1\t0\t10\n",
        "archive.tar.gz": b"gz",
        "data.bz2": b"bz2",
        "data.xz": b"xz",
        "bundle.zip": b"zip",
        "bundle.tar": b"tar",
        "lab.db": b"sqlite",
        "meta.sqlite": b"sqlite",
        "meta.sqlite3": b"sqlite",
        ".env": "OPENAI_API_KEY=sk-secret-123\n",
        ".env.local": "HF_TOKEN=hf_secret\n",
        "server.pem": "-----BEGIN PRIVATE KEY-----\n",
        "tls.key": "secret-key",
        "control.token": "broker-secret-token",
        "val_preds_unpermuted.txt": "leaked-preds\n",
        "nested/only_weights/model.pt": b"should-prune-empty-parent-dir",
        "raw_binary.dat": b"abc\x00def",
        "bad_utf8.txt": b"\xff\xfe\xfd",
        # Oversized text file (> 512 KiB) MUST be skipped
        "huge_log.txt": "A" * (MAX_CATALOG_FILE_BYTES + 1024),
        # Forbidden directories that MUST be stripped entirely
        ".git/HEAD": "ref: refs/heads/main\n",
        ".venv/lib/site.py": "venv\n",
        ".pixi/envs/default/info.txt": "pixi\n",
        "__pycache__/predict.cpython-312.pyc": b"\x00pyc",
        ".pytest_cache/README.md": "cache\n",
        ".mypy_cache/3.12/info.json": "{}\n",
        ".ruff_cache/CACHEDIR.TAG": "tag\n",
        ".weave_agent/state.json": "{}\n",
        "checkpoints/last.txt": "ckpt\n",
        "outputs/run1.txt": "out\n",
        "data/train.txt": "raw-data\n",
        "wandb/run.log": "wandb\n",
        "lightning_logs/version_0/hparams.yaml": "lr: 1\n",
        "sealed/val_labels.txt": "TOP_SECRET_LABELS\n",
    }

    paths = _make_lab_fixture(
        tmp_path,
        "lab-sanitize",
        anchors={"auto_baseline": 0.5},
        evals=[(_make_receipt(1, "lab-sanitize", primary_score=0.7), code_files)],
    )

    entry = publish_lab_to_catalog(
        paths,
        entry_id="sanitized-clean",
        summary=(
            "Trained from /home/alice/private/exp and inspected sealed/val_labels.parquet "
            "plus val_preds_unpermuted.parquet"
        ),
        architecture_family="ResNet (/home/alice/models)",
        tags=["clean", "/home/alice/tag"],
        catalog_dir=cat_dir,
    )

    inspected, rel_files = inspect_catalog_entry("sanitized-clean", catalog_dir=cat_dir)
    assert inspected.entry_id == entry.entry_id
    assert rel_files == ["README.md", "config.yaml", "models/backbone.py", "predict.py"]

    # Pruned empty dir (nested/only_weights) must not exist
    code_root = cat_dir / "entries" / "sanitized-clean" / "code"
    assert not (code_root / "nested").exists()
    assert not (code_root / ".git").exists()
    assert not (code_root / ".venv").exists()
    assert not (code_root / "sealed").exists()

    # No personal paths, sealed/ references, or val_preds_unpermuted in manifest.json or notes.md
    manifest_text = (cat_dir / "entries" / "sanitized-clean" / "manifest.json").read_text(
        encoding="utf-8"
    )
    notes_text = (cat_dir / "entries" / "sanitized-clean" / "notes.md").read_text(encoding="utf-8")
    for blob in (manifest_text, notes_text):
        assert "/home/alice" not in blob
        assert "sealed/val_labels" not in blob
        assert "val_preds_unpermuted" not in blob
        assert str(paths.lab_home) not in blob


def test_sanitization_rejects_symlinks_and_fifos_in_code_snapshot(tmp_path: Path) -> None:
    cat_dir = tmp_path / "catalog"
    secret = tmp_path / "outside_secret.txt"
    secret.write_text("TOP_SECRET\n", encoding="utf-8")

    paths = _make_lab_fixture(
        tmp_path,
        "lab-sym",
        evals=[(_make_receipt(1, "lab-sym", primary_score=0.7), {"predict.py": "pass\n"})],
    )
    code_dir = paths.archive_dir / "eval_0001" / "code_snapshot"

    # 1. File symlink inside code_snapshot -> rejected with SymlinkViolationError
    (code_dir / "leak.py").symlink_to(secret)
    with pytest.raises(SymlinkViolationError):
        publish_lab_to_catalog(paths, entry_id="sym-leak", catalog_dir=cat_dir)
    assert not (cat_dir / "entries" / "sym-leak").exists()
    (code_dir / "leak.py").unlink()

    # 2. Directory symlink inside code_snapshot -> rejected with SymlinkViolationError
    outside_dir = tmp_path / "outside_dir"
    outside_dir.mkdir()
    (outside_dir / "a.py").write_text("secret\n", encoding="utf-8")
    (code_dir / "linked_dir").symlink_to(outside_dir)
    with pytest.raises(SymlinkViolationError):
        publish_lab_to_catalog(paths, entry_id="sym-dir-leak", catalog_dir=cat_dir)
    assert not (cat_dir / "entries" / "sym-dir-leak").exists()
    (code_dir / "linked_dir").unlink()

    # 3. FIFO inside code_snapshot -> rejected with PathContainmentError (never blocks!)
    fifo_path = code_dir / "pipe.txt"
    os.mkfifo(fifo_path)
    try:
        with pytest.raises(PathContainmentError):
            publish_lab_to_catalog(paths, entry_id="fifo-leak", catalog_dir=cat_dir)
        assert not (cat_dir / "entries" / "fifo-leak").exists()
    finally:
        fifo_path.unlink()


def test_sanitization_enforces_total_code_byte_cap(tmp_path: Path) -> None:
    cat_dir = tmp_path / "catalog"
    # 10 files x 450 KiB = 4.5 MiB > MAX_CATALOG_TOTAL_BYTES (4 MiB), each <= 512 KiB
    chunk = "x" * (450 * 1024)
    big_files: dict[str, str | bytes] = {f"mod_{i:02d}.py": chunk for i in range(10)}
    assert 10 * len(chunk) > MAX_CATALOG_TOTAL_BYTES

    paths = _make_lab_fixture(
        tmp_path,
        "lab-huge",
        evals=[(_make_receipt(1, "lab-huge", primary_score=0.7), big_files)],
    )
    with pytest.raises(CatalogError, match="total byte cap"):
        publish_lab_to_catalog(paths, entry_id="too-large", catalog_dir=cat_dir)
    assert not (cat_dir / "entries" / "too-large").exists()


def test_feedback_mode_blinded_allow_raw_scores_flag(tmp_path: Path) -> None:
    cat_dir = tmp_path / "catalog"
    paths = _make_lab_fixture(
        tmp_path,
        "lab-ladder",
        feedback_mode=FeedbackMode.LADDER,
        anchors={"auto_baseline": 0.55},
        evals=[
            (
                _make_receipt(
                    1,
                    "lab-ladder",
                    primary_score=0.77,
                    sbs_score=0.68,
                    feedback_mode=FeedbackMode.LADDER,
                ),
                {"predict.py": "pass\n"},
            )
        ],
    )

    # allow_raw_scores=False omits raw primary_score / anchor / gain / sbs
    blinded_entry = publish_lab_to_catalog(
        paths,
        entry_id="ladder-blinded",
        allow_raw_scores=False,
        catalog_dir=cat_dir,
    )
    assert blinded_entry.primary_score is None
    assert blinded_entry.anchor_score is None
    assert blinded_entry.gain_over_anchor is None
    assert blinded_entry.sbs_score is None
    notes_blinded = (cat_dir / "entries" / "ladder-blinded" / "notes.md").read_text(
        encoding="utf-8"
    )
    notes_without_ts = "\n".join(
        line for line in notes_blinded.splitlines() if "Published" not in line
    )
    assert "0.77" not in notes_without_ts
    assert "omitted" in notes_blinded

    # allow_raw_scores=True (default for host operator) includes Zone 1 val score
    raw_entry = publish_lab_to_catalog(
        paths,
        entry_id="ladder-raw",
        catalog_dir=cat_dir,
    )
    assert raw_entry.primary_score == pytest.approx(0.77)
    assert raw_entry.gain_over_anchor == pytest.approx(0.22)


def test_publish_rejects_tampered_archive_and_tampered_policy(tmp_path: Path) -> None:
    cat_dir = tmp_path / "catalog"
    paths = _make_lab_fixture(
        tmp_path,
        "lab-tamper",
        evals=[(_make_receipt(1, "lab-tamper", primary_score=0.7), {"predict.py": "v=1\n"})],
    )

    # Tamper archived code_snapshot -> publish fails closed
    snap_file = paths.archive_dir / "eval_0001" / "code_snapshot" / "predict.py"
    snap_file.write_text("v=999\n", encoding="utf-8")
    with pytest.raises(CatalogError, match="SHA-256 mismatch"):
        publish_lab_to_catalog(paths, entry_id="tampered-arch", catalog_dir=cat_dir)
    snap_file.write_text("v=1\n", encoding="utf-8")

    # Tamper policy.sha256 -> publish fails closed
    paths.policy_sha256_path.write_text("0" * 64 + "\n", encoding="utf-8")
    with pytest.raises(CatalogError, match=r"policy\.sha256"):
        publish_lab_to_catalog(paths, entry_id="tampered-pol", catalog_dir=cat_dir)


# ---------------------------------------------------------------------------
# Stage priors for lab (`stage_catalog_priors_for_lab`)
# ---------------------------------------------------------------------------


def test_stage_catalog_priors_auto_and_explicit_with_readonly_perms_and_index(
    tmp_path: Path,
) -> None:
    cat_dir = tmp_path / "catalog"
    priors_dir = tmp_path / "new_lab" / "ro_docs" / "priors"

    # Empty catalog + auto selector returns [] without failing
    assert (
        stage_catalog_priors_for_lab(
            target_priors_dir=priors_dir,
            selector="auto",
            task_name="seq2function",
            catalog_dir=cat_dir,
        )
        == []
    )

    base_ts = datetime(2026, 12, 29, 8, 0, tzinfo=UTC)
    specs = [
        ("prior-low", "seq2function", 0.55, 0.50, "MLP", "Small baseline MLP", 0),
        ("prior-mid", "seq2function", 0.72, 0.50, "ConvNeXt", "Multi-scale dilated ConvNeXt", 1),
        (
            "prior-top",
            "seq2function",
            0.84,
            0.50,
            "Hybrid-CNN-Attn",
            "Residual CNN stem with RoPE transformer block " + ("details " * 120),
            2,
        ),
        ("prior-other-task", "seq2initiation", 0.91, 0.40, "UNet-1D", "Profile UNet", 3),
    ]
    for eid, task, score, anchor, fam, summ, idx in specs:
        lab_p = _make_lab_fixture(
            tmp_path,
            f"lab-{eid}",
            task_name=task,
            anchors={"auto_baseline": anchor},
            evals=[
                (
                    _make_receipt(
                        1,
                        f"lab-{eid}",
                        primary_score=score,
                        sbs_score=score - 0.1,
                        created_at=base_ts + timedelta(minutes=idx),
                    ),
                    {"predict.py": f"# {eid}\n", "pkg/net.py": f"NAME = {eid!r}\n"},
                )
            ],
        )
        publish_lab_to_catalog(
            lab_p,
            entry_id=eid,
            architecture_family=fam,
            summary=summ,
            catalog_dir=cat_dir,
        )

    try:
        # 1. Auto selector with max_priors=2 picks top 2 matching task_name="seq2function"
        staged_auto = stage_catalog_priors_for_lab(
            target_priors_dir=priors_dir,
            selector="auto",
            task_name="seq2function",
            catalog_dir=cat_dir,
            max_priors=2,
        )
        assert [e.entry_id for e in staged_auto] == ["prior-top", "prior-mid"]
        assert (priors_dir / "prior-top" / "code" / "predict.py").is_file()
        assert (priors_dir / "prior-mid" / "code" / "pkg" / "net.py").is_file()
        assert not (priors_dir / "prior-low").exists()
        assert not (priors_dir / "prior-other-task").exists()

        # Verify INDEX.md content and < 4 KiB strict budget
        index_md_path = priors_dir / "INDEX.md"
        index_md = index_md_path.read_text(encoding="utf-8")
        assert len(index_md.encode("utf-8")) < MAX_PRIORS_INDEX_BYTES
        assert "prior-top" in index_md
        assert "Hybrid-CNN-Attn" in index_md
        assert "/lab/priors/prior-top/code/" in index_md
        assert "/lab/priors/prior-mid/code/" in index_md
        assert "ConvNeXt" in index_md

        # Verify read-only permissions: 0o555 on ALL dirs, 0o444 on ALL files!
        assert (priors_dir.stat().st_mode & 0o777) == 0o555
        assert (index_md_path.stat().st_mode & 0o777) == 0o444
        for cur, dirs, files in os.walk(priors_dir):
            assert (stat.S_IMODE(os.lstat(cur).st_mode)) == 0o555
            for d in dirs:
                assert (stat.S_IMODE(os.lstat(Path(cur) / d).st_mode)) == 0o555
            for f in files:
                assert (stat.S_IMODE(os.lstat(Path(cur) / f).st_mode)) == 0o444

        # 2. Re-staging over existing 0o555 priors_dir with explicit comma-separated IDs
        staged_explicit = stage_catalog_priors_for_lab(
            target_priors_dir=priors_dir,
            selector="prior-low, prior-other-task",
            task_name="seq2function",
            catalog_dir=cat_dir,
        )
        assert [e.entry_id for e in staged_explicit] == ["prior-low", "prior-other-task"]
        assert (priors_dir / "prior-low" / "code" / "predict.py").is_file()
        assert (priors_dir / "prior-other-task" / "code" / "predict.py").is_file()
        assert not (priors_dir / "prior-top").exists()
        assert (priors_dir.stat().st_mode & 0o777) == 0o555

        # 3. Explicit sequence selector also works
        staged_seq = stage_catalog_priors_for_lab(
            target_priors_dir=priors_dir,
            selector=["prior-mid"],
            task_name="seq2function",
            catalog_dir=cat_dir,
        )
        assert [e.entry_id for e in staged_seq] == ["prior-mid"]

        # 4. Tampered catalog entry MUST fail closed before staging
        tamper_target = cat_dir / "entries" / "prior-mid" / "code" / "predict.py"
        tamper_target.write_text("# CORRUPTED\n", encoding="utf-8")
        with pytest.raises(CatalogError, match="code_sha256"):
            stage_catalog_priors_for_lab(
                target_priors_dir=tmp_path / "other_lab" / "priors",
                selector=["prior-mid"],
                task_name="seq2function",
                catalog_dir=cat_dir,
            )
        assert not (tmp_path / "other_lab" / "priors").exists()
    finally:
        _restore_tree_perms(priors_dir)


def test_stage_and_catalog_symlink_rejection(tmp_path: Path) -> None:
    real_cat = tmp_path / "real_catalog"
    real_cat.mkdir()
    sym_cat = tmp_path / "sym_catalog"
    sym_cat.symlink_to(real_cat)

    with pytest.raises(SymlinkViolationError):
        list_catalog_entries(catalog_dir=sym_cat)

    real_priors = tmp_path / "real_priors"
    real_priors.mkdir()
    sym_priors = tmp_path / "sym_priors"
    sym_priors.symlink_to(real_priors)

    with pytest.raises(SymlinkViolationError):
        stage_catalog_priors_for_lab(
            target_priors_dir=sym_priors,
            selector="auto",
            task_name="seq2function",
            catalog_dir=real_cat,
        )


def test_concurrent_publish_and_list_flock_safety(tmp_path: Path) -> None:
    cat_dir = tmp_path / "catalog"
    labs: list[tuple[str, LabPaths]] = []
    for i in range(6):
        lid = f"lab-conc-{i}"
        lp = _make_lab_fixture(
            tmp_path,
            lid,
            anchors={"auto_baseline": 0.5},
            evals=[
                (
                    _make_receipt(1, lid, primary_score=0.6 + 0.02 * i),
                    {"predict.py": f"val = {i}\n"},
                )
            ],
        )
        labs.append((f"conc-entry-{i}", lp))

    errors: list[BaseException] = []

    def _worker(eid: str, lp: LabPaths) -> None:
        try:
            publish_lab_to_catalog(lp, entry_id=eid, catalog_dir=cat_dir)
            _ = list_catalog_entries(catalog_dir=cat_dir)
            entry, files = inspect_catalog_entry(eid, catalog_dir=cat_dir)
            assert entry.entry_id == eid
            assert files == ["predict.py"]
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=_worker, args=(eid, lp)) for eid, lp in labs]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors, f"Concurrent catalog errors: {errors}"
    entries = list_catalog_entries(catalog_dir=cat_dir)
    assert len(entries) == 6
    assert entries[0].entry_id == "conc-entry-5"


def test_default_catalog_dir_from_paths_and_empty_after_sanitization(tmp_path: Path) -> None:
    # 1. Publishing without catalog_dir uses paths.catalog_dir (<weave_home>/catalog)
    paths_ok = _make_lab_fixture(
        tmp_path,
        "lab-default-dir",
        anchors={"auto_baseline": 0.4},
        evals=[(_make_receipt(1, "lab-default-dir", primary_score=0.65), {"predict.py": "pass\n"})],
    )
    entry = publish_lab_to_catalog(paths_ok)
    assert entry.entry_id == "lab-default-dir-eval-0001"
    assert (paths_ok.catalog_dir / "index.json").is_file()
    assert len(list_catalog_entries(catalog_dir=paths_ok.catalog_dir)) == 1

    # 2. Code snapshot containing ONLY excluded files raises CatalogError (no empty prior)
    paths_empty = _make_lab_fixture(
        tmp_path,
        "lab-only-weights",
        evals=[
            (
                _make_receipt(1, "lab-only-weights", primary_score=0.7),
                {"weights.pt": b"pt", ".env": "SECRET=1\n", "data/train.parquet": b"pq"},
            )
        ],
    )
    with pytest.raises(CatalogError, match="zero safe text/code files"):
        publish_lab_to_catalog(paths_empty, entry_id="empty-prior")
    assert not (paths_empty.catalog_dir / "entries" / "empty-prior").exists()


def test_symlink_lock_index_and_code_entry_fail_closed(tmp_path: Path) -> None:
    cat_dir = tmp_path / "catalog"
    paths = _make_lab_fixture(
        tmp_path,
        "lab-symlinks",
        evals=[(_make_receipt(1, "lab-symlinks", primary_score=0.7), {"predict.py": "pass\n"})],
    )
    publish_lab_to_catalog(paths, entry_id="good-prior", catalog_dir=cat_dir)

    outside = tmp_path / "outside.txt"
    outside.write_text("OUTSIDE\n", encoding="utf-8")

    # Symlink planted inside published code/ -> inspect fails closed
    code_sym = cat_dir / "entries" / "good-prior" / "code" / "evil.py"
    code_sym.symlink_to(outside)
    with pytest.raises(SymlinkViolationError):
        inspect_catalog_entry("good-prior", catalog_dir=cat_dir)
    code_sym.unlink()

    # Symlink planted at index.json -> list fails closed
    index_path = cat_dir / "index.json"
    orig_index = index_path.read_text(encoding="utf-8")
    index_path.unlink()
    index_path.symlink_to(outside)
    with pytest.raises(SymlinkViolationError):
        list_catalog_entries(catalog_dir=cat_dir)
    index_path.unlink()
    index_path.write_text(orig_index, encoding="utf-8")

    # Symlink planted at catalog.lock -> list & publish fail closed
    lock_path = cat_dir / "catalog.lock"
    lock_path.unlink()
    lock_path.symlink_to(outside)
    with pytest.raises(SymlinkViolationError):
        list_catalog_entries(catalog_dir=cat_dir)
    lock_path.unlink()


def test_stage_selector_validation_and_index_size_cap_many_entries(tmp_path: Path) -> None:
    cat_dir = tmp_path / "catalog"
    priors_dir = tmp_path / "many_priors"

    with pytest.raises(ValueError, match="max_priors"):
        stage_catalog_priors_for_lab(
            target_priors_dir=priors_dir,
            selector="auto",
            task_name="seq2function",
            catalog_dir=cat_dir,
            max_priors=0,
        )
    with pytest.raises(ValueError, match="empty"):
        stage_catalog_priors_for_lab(
            target_priors_dir=priors_dir,
            selector="   ",
            task_name="seq2function",
            catalog_dir=cat_dir,
        )
    with pytest.raises(CatalogError, match="not found"):
        stage_catalog_priors_for_lab(
            target_priors_dir=priors_dir,
            selector="nonexistent-entry",
            task_name="seq2function",
            catalog_dir=cat_dir,
        )

    # Publish 25 entries with long summaries and stage all explicitly -> INDEX.md stays < 4 KiB
    ids: list[str] = []
    for i in range(25):
        eid = f"many-prior-{i:02d}"
        ids.append(eid)
        lp = _make_lab_fixture(
            tmp_path,
            f"lab-many-{i:02d}",
            anchors={"auto_baseline": 0.5},
            evals=[(_make_receipt(1, f"lab-many-{i:02d}", primary_score=0.6), {"a.py": "x=1\n"})],
        )
        publish_lab_to_catalog(
            lp,
            entry_id=eid,
            architecture_family=f"Family-{i:02d}",
            summary=f"Architecture {i} " + ("long detailed notes " * 30),
            catalog_dir=cat_dir,
        )

    try:
        staged = stage_catalog_priors_for_lab(
            target_priors_dir=priors_dir,
            selector=ids,
            task_name="seq2function",
            catalog_dir=cat_dir,
        )
        assert len(staged) == 25
        index_bytes = (priors_dir / "INDEX.md").read_bytes()
        assert len(index_bytes) < MAX_PRIORS_INDEX_BYTES
    finally:
        _restore_tree_perms(priors_dir)

