"""End-to-end integration tests for `weave` Typer CLI, Rich reporting, and `agy` skill bundle."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pandas as pd
import pytest
import yaml
from typer.testing import CliRunner

from weave.agents.base import (
    AgentCapabilities,
    AgentContext,
    EventCallback,
    SessionResult,
)
from weave.cli.client import BrokerClient
from weave.lab.broker import LabBrokerServer, LabControlServer
from weave.lab.db import GlobalLeaseDB, LabDB
from weave.lab.engine import LabDaemon
from weave.paths import LabPaths
from weave.sandbox import BwrapSandbox
from weave.types import (
    CampaignPolicy,
    CheckpointMirrorRecord,
    IsolationTier,
    LeaseRecord,
    LeaseState,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
RUNNER = CliRunner()

_PREDICT_GC_SCRIPT = """from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    df = pd.read_parquet(args.input)
    cfg = json.loads((args.checkpoint / "checkpoint.json").read_text(encoding="utf-8"))
    slope = float(cfg.get("slope", 3.0))
    bias = float(cfg.get("bias", -1.0))

    preds = []
    for seq in df["sequence"].tolist():
        s = str(seq).upper()
        gc = (s.count("G") + s.count("C")) / max(1, len(s))
        preds.append(slope * gc + bias)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {"row_id": df["row_id"].tolist(), "target": np.asarray(preds, dtype=np.float64)}
    ).to_parquet(args.output, index=False)


if __name__ == "__main__":
    main()
"""


def _make_sequences(rng: np.random.Generator, n: int, length: int = 48) -> list[str]:
    bases = np.array(["A", "C", "G", "T"])
    return ["".join(bases[rng.integers(0, 4, size=length)].tolist()) for _ in range(n)]


def _gc(seq: str) -> float:
    s = seq.upper()
    return (s.count("G") + s.count("C")) / max(1, len(s))


def _write_synthetic_dataset(
    root: Path, *, leaky: bool = False, seed: int = 101
) -> dict[str, Path]:
    rng = np.random.default_rng(seed)
    root.mkdir(parents=True, exist_ok=True)

    train_seqs = _make_sequences(rng, 24, 48)
    val_seqs = (
        train_seqs[:6] + _make_sequences(rng, 12, 48)
        if leaky
        else _make_sequences(rng, 18, 48)
    )
    test_seqs = _make_sequences(rng, 14, 48)
    ism_seqs = _make_sequences(rng, 10, 48)
    motif_seqs = _make_sequences(rng, 10, 48)
    syn_seqs = _make_sequences(rng, 8, 48) + _make_sequences(rng, 8, 64)

    train_df = pd.DataFrame(
        {
            "row_id": [f"tr_{i}" for i in range(len(train_seqs))],
            "sequence": train_seqs,
            "feat_id": [f"tr_feat_{i // 2}" for i in range(len(train_seqs))],
            "chrom": ["chr1"] * len(train_seqs),
            "sense": ["+" if i % 2 == 0 else "-" for i in range(len(train_seqs))],
            "target": [3.0 * _gc(s) - 1.0 for s in train_seqs],
        }
    )
    val_df = pd.DataFrame(
        {
            "row_id": [f"va_{i}" for i in range(len(val_seqs))],
            "sequence": val_seqs,
            "feat_id": (
                ["tr_feat_0"] * 6 + [f"va_feat_{i // 2}" for i in range(len(val_seqs) - 6)]
                if leaky
                else [f"va_feat_{i // 2}" for i in range(len(val_seqs))]
            ),
            "chrom": ["chr1" if leaky else "chr2"] * len(val_seqs),
            "sense": ["+" if i % 2 == 0 else "-" for i in range(len(val_seqs))],
            "target": [
                3.0 * _gc(s) - 1.0 + float(rng.normal(0.0, 0.02)) for s in val_seqs
            ],
        }
    )
    test_df = pd.DataFrame(
        {
            "row_id": [f"te_{i}" for i in range(len(test_seqs))],
            "sequence": test_seqs,
            "feat_id": [f"te_feat_{i // 2}" for i in range(len(test_seqs))],
            "chrom": ["chr3"] * len(test_seqs),
            "sense": ["+" if i % 2 == 0 else "-" for i in range(len(test_seqs))],
            "target": [3.0 * _gc(s) - 1.0 for s in test_seqs],
        }
    )
    ism_df = pd.DataFrame(
        {
            "row_id": [f"ism_{i}" for i in range(len(ism_seqs))],
            "promoter_id": [f"prom_{i // 5}" for i in range(len(ism_seqs))],
            "sequence": ism_seqs,
            "target": [3.0 * _gc(s) - 1.0 for s in ism_seqs],
        }
    )
    motif_df = pd.DataFrame(
        {
            "row_id": [f"mg_{i}" for i in range(len(motif_seqs))],
            "profile_id": [f"prof_{i // 5}" for i in range(len(motif_seqs))],
            "sequence": motif_seqs,
            "target": [3.0 * _gc(s) - 1.0 for s in motif_seqs],
        }
    )
    syn_df = pd.DataFrame(
        {
            "row_id": [f"syn_{i}" for i in range(len(syn_seqs))],
            "length_bucket": ["len_48"] * 8 + ["len_64"] * 8,
            "sequence": syn_seqs,
            "target": [3.0 * _gc(s) - 1.0 for s in syn_seqs],
        }
    )

    paths = {
        "train": root / "train.parquet",
        "val": root / "val.parquet",
        "test": root / "test.parquet",
        "ism": root / "ism.parquet",
        "motif_grammar": root / "motif_grammar.parquet",
        "synthetic": root / "synthetic.parquet",
    }
    train_df.to_parquet(paths["train"], index=False)
    val_df.to_parquet(paths["val"], index=False)
    test_df.to_parquet(paths["test"], index=False)
    ism_df.to_parquet(paths["ism"], index=False)
    motif_df.to_parquet(paths["motif_grammar"], index=False)
    syn_df.to_parquet(paths["synthetic"], index=False)
    return paths


def test_cli_init_status_report_doctor_reap_end_to_end_on_synthetic_seq2function_dataset(
    sandbox_tmp_dir: Path,
) -> None:
    from weave.cli.app import app

    data_paths = _write_synthetic_dataset(sandbox_tmp_dir / "raw_data", leaky=False)
    labs_root = sandbox_tmp_dir / ".weave"
    lab_id = "seq-demo-01"

    init_res = RUNNER.invoke(
        app,
        [
            "init",
            "--lab-id",
            lab_id,
            "--task",
            "seq2function",
            "--train",
            str(data_paths["train"]),
            "--val",
            str(data_paths["val"]),
            "--test",
            str(data_paths["test"]),
            "--ism",
            str(data_paths["ism"]),
            "--motif-grammar",
            str(data_paths["motif_grammar"]),
            "--synthetic",
            str(data_paths["synthetic"]),
            "--labs-root",
            str(labs_root),
            "--max-val-evals",
            "12",
            "--max-compute-budget",
            "25.0",
            "--reserve-budget",
            "5.0",
            "--reference-score",
            "0.85",
        ],
    )
    assert init_res.exit_code == 0, init_res.output

    lab_paths = LabPaths.for_lab(lab_id, weave_home=labs_root)
    assert lab_paths.policy_path.is_file()
    assert lab_paths.policy_sha256_path.is_file()
    assert lab_paths.sealed_dir.is_dir()
    assert lab_paths.anchors_path.is_file()
    assert (lab_paths.worktree_dir / ".git").exists()
    assert (lab_paths.worktree_dir / "predict.py").is_file()
    assert (lab_paths.worktree_dir / "train.py").is_file()

    policy = CampaignPolicy.model_validate_json(lab_paths.policy_path.read_text(encoding="utf-8"))
    assert policy.lab_id == lab_id
    assert policy.primary_metric == "fragment_all.pearson_r"
    assert policy.higher_is_better is True
    assert policy.max_val_evals == 12
    assert policy.max_compute_budget == pytest.approx(25.0)
    assert policy.reserve_budget == pytest.approx(5.0)
    assert policy.reference_score == pytest.approx(0.85)
    assert (
        lab_paths.policy_sha256_path.read_text(encoding="utf-8").strip().split()[0]
        == policy.canonical_sha256()
    )

    anchors = json.loads(lab_paths.anchors_path.read_text(encoding="utf-8"))
    assert "trivial" in anchors
    assert anchors["reference"]["primary_score"] == pytest.approx(0.85)

    # Record a verified checkpoint mirror + an orphaned lease to verify status & reap surfaces.
    db = LabDB(lab_paths.db_path)
    try:
        db.insert_checkpoint_mirror(
            CheckpointMirrorRecord(
                mirror_id="mirror-001",
                lab_id=lab_id,
                job_id="job-orphan-1",
                lease_id="lease-orphan-1",
                remote_path="/content/ckpt",
                local_path=str(lab_paths.worktree_dir / "ckpt"),
                snapshot_path=str(lab_paths.mirrors_dir / "job-orphan-1" / "snap_1"),
                manifest_sha256="a" * 64,
                total_bytes=2048,
                file_count=2,
                verified=True,
            )
        )
    finally:
        db.close()

    global_db = GlobalLeaseDB(labs_root / "global_leases.db")
    try:
        old_ts = datetime.now(UTC) - timedelta(hours=2)
        global_db.insert_lease(
            LeaseRecord(
                lease_id="lease-orphan-1",
                lab_id=lab_id,
                idempotency_key=f"{lab_id}:local:cpu:orphan-1",
                backend="local",
                gpu_shape=None,
                state=LeaseState.IDLE,
                hard_ttl_s=3600,
                idle_reap_s=300,
                max_budget=0.0,
                estimated_cost=0.0,
                burn_rate_per_hr=0.0,
                created_at=old_ts,
                last_activity_at=old_ts,
            )
        )
    finally:
        global_db.close()

    # 1. `weave status` (Rich + JSON)
    status_rich = RUNNER.invoke(
        app, ["status", "--lab-id", lab_id, "--labs-root", str(labs_root)]
    )
    assert status_rich.exit_code == 0, status_rich.output
    assert lab_id in status_rich.output
    assert "trivial" in status_rich.output
    assert "0.85" in status_rich.output
    assert "lease-orphan-1" in status_rich.output
    assert "mirror-001" in status_rich.output or "2048" in status_rich.output

    status_json_res = RUNNER.invoke(
        app, ["status", "--lab-id", lab_id, "--labs-root", str(labs_root), "--json"]
    )
    assert status_json_res.exit_code == 0, status_json_res.output
    status_payload = json.loads(status_json_res.output)
    assert status_payload["lab_id"] == lab_id
    assert status_payload["integrity"]["policy_ok"] is True
    assert status_payload["integrity"]["ledger_ok"] is True
    assert "trivial" in status_payload["anchors"]
    assert "reference" in status_payload["anchors"]
    assert len(status_payload["active_leases"]) == 1
    assert status_payload["last_checkpoint_mirror"]["mirror_id"] == "mirror-001"

    # 2. `weave doctor` (Rich + JSON)
    doctor_rich = RUNNER.invoke(app, ["doctor"])
    assert doctor_rich.exit_code == 0, doctor_rich.output
    assert "0.9.0" in doctor_rich.output
    assert "1.5.5" in doctor_rich.output

    doctor_json_res = RUNNER.invoke(app, ["doctor", "--json"])
    assert doctor_json_res.exit_code == 0, doctor_json_res.output
    doc = json.loads(doctor_json_res.output)
    assert doc["python"]["ok"] is True
    assert "0.9.0" in str(doc["bwrap"]["version"])
    assert "1.5.5" in str(doc["apptainer"]["version"])
    assert "seq2function" in doc["entry_points"]["tasks"]
    assert set(["local", "colab", "ssh"]).issubset(set(doc["entry_points"]["connectors"]))
    assert set(["freehand_api", "agy", "claude", "codex", "freehand"]).issubset(
        set(doc["entry_points"]["agents"])
    )
    assert doc["host_tmp_non_interference"]["ready"] is True
    assert "colab_assets" in doc

    # 3. `weave report` (both md + json)
    out_prefix = sandbox_tmp_dir / "reports" / "campaign_summary"
    report_res = RUNNER.invoke(
        app,
        [
            "report",
            "--lab-id",
            lab_id,
            "--labs-root",
            str(labs_root),
            "--format",
            "both",
            "--out",
            str(out_prefix),
        ],
    )
    assert report_res.exit_code == 0, report_res.output
    md_file = out_prefix.with_suffix(".md")
    json_file = out_prefix.with_suffix(".json")
    assert md_file.is_file()
    assert json_file.is_file()
    md_text = md_file.read_text(encoding="utf-8")
    assert lab_id in md_text
    assert "fragment_all.pearson_r" in md_text
    assert "trivial" in md_text
    report_data = json.loads(json_file.read_text(encoding="utf-8"))
    assert report_data["lab_id"] == lab_id
    assert report_data["integrity"]["ledger_ok"] is True
    assert "anchors" in report_data

    # 4. `weave reap` (--dry-run then live)
    reap_dry = RUNNER.invoke(
        app, ["reap", "--labs-root", str(labs_root), "--dry-run", "--json"]
    )
    assert reap_dry.exit_code == 0, reap_dry.output
    dry_payload = json.loads(reap_dry.output)
    assert dry_payload["dry_run"] is True
    assert "lease-orphan-1" in dry_payload["reapable_lease_ids"]

    reap_live = RUNNER.invoke(app, ["reap", "--labs-root", str(labs_root), "--json"])
    assert reap_live.exit_code == 0, reap_live.output
    live_payload = json.loads(reap_live.output)
    assert "lease-orphan-1" in live_payload["reaped_lease_ids"]
    assert live_payload["remaining_live_leases"] == 0

    global_db_after = GlobalLeaseDB(labs_root / "global_leases.db")
    try:
        rec = global_db_after.get_lease("lease-orphan-1")
        assert rec is not None
        assert rec.state == LeaseState.TERMINATED
    finally:
        global_db_after.close()


def test_cli_init_rejects_leaky_val_split_fail_closed(sandbox_tmp_dir: Path) -> None:
    from weave.cli.app import app

    leaky_paths = _write_synthetic_dataset(sandbox_tmp_dir / "leaky_data", leaky=True)
    labs_root = sandbox_tmp_dir / ".weave"
    lab_id = "leaky-lab"

    res = RUNNER.invoke(
        app,
        [
            "init",
            "--lab-id",
            lab_id,
            "--task",
            "seq2function",
            "--train",
            str(leaky_paths["train"]),
            "--val",
            str(leaky_paths["val"]),
            "--labs-root",
            str(labs_root),
        ],
    )
    assert res.exit_code != 0
    combined = res.output.lower()
    assert "audit" in combined or "overlap" in combined or "leak" in combined

    lab_paths = LabPaths.for_lab(lab_id, weave_home=labs_root)
    assert not lab_paths.policy_path.exists()
    assert not lab_paths.policy_sha256_path.exists()
    assert not (lab_paths.worktree_dir / ".git").exists()


def test_cli_init_supports_lower_is_better_metric_direction(sandbox_tmp_dir: Path) -> None:
    from weave.cli.app import app

    data_paths = _write_synthetic_dataset(sandbox_tmp_dir / "rmse_data", leaky=False)
    labs_root = sandbox_tmp_dir / ".weave"

    # Case 1: explicit --lower-is-better with fragment_all.rmse
    res_explicit = RUNNER.invoke(
        app,
        [
            "init",
            "--lab-id",
            "rmse-explicit",
            "--task",
            "seq2function",
            "--train",
            str(data_paths["train"]),
            "--val",
            str(data_paths["val"]),
            "--labs-root",
            str(labs_root),
            "--primary-metric",
            "fragment_all.rmse",
            "--lower-is-better",
        ],
    )
    assert res_explicit.exit_code == 0, res_explicit.output
    pol_explicit = CampaignPolicy.model_validate_json(
        LabPaths.for_lab("rmse-explicit", weave_home=labs_root)
        .policy_path.read_text(encoding="utf-8")
    )
    assert pol_explicit.primary_metric == "fragment_all.rmse"
    assert pol_explicit.higher_is_better is False

    # Case 2: omitted direction flag auto-resolves from task.metric_directions
    res_auto = RUNNER.invoke(
        app,
        [
            "init",
            "--lab-id",
            "rmse-auto",
            "--task",
            "seq2function",
            "--train",
            str(data_paths["train"]),
            "--val",
            str(data_paths["val"]),
            "--labs-root",
            str(labs_root),
            "--primary-metric",
            "fragment_all.rmse",
        ],
    )
    assert res_auto.exit_code == 0, res_auto.output
    pol_auto = CampaignPolicy.model_validate_json(
        LabPaths.for_lab("rmse-auto", weave_home=labs_root)
        .policy_path.read_text(encoding="utf-8")
    )
    assert pol_auto.primary_metric == "fragment_all.rmse"
    assert pol_auto.higher_is_better is False

    # Case 3: contradictory --higher-is-better on rmse fails closed
    res_bad = RUNNER.invoke(
        app,
        [
            "init",
            "--lab-id",
            "rmse-bad",
            "--task",
            "seq2function",
            "--train",
            str(data_paths["train"]),
            "--val",
            str(data_paths["val"]),
            "--labs-root",
            str(labs_root),
            "--primary-metric",
            "fragment_all.rmse",
            "--higher-is-better",
        ],
    )
    assert res_bad.exit_code != 0


def test_skills_stay_under_4kb_and_plugin_json_is_valid() -> None:
    plugin_path = REPO_ROOT / "plugin.json"
    assert plugin_path.is_file(), f"Missing {plugin_path}"
    plugin_data = json.loads(plugin_path.read_text(encoding="utf-8"))
    assert plugin_data["name"] == "weave"
    assert isinstance(plugin_data.get("version"), str) and plugin_data["version"]
    assert isinstance(plugin_data.get("description"), str) and plugin_data["description"]

    expected_skills = {
        "weave": REPO_ROOT / "skills" / "weave" / "SKILL.md",
        "weave-seq2function": REPO_ROOT / "skills" / "weave-seq2function" / "SKILL.md",
        "weave-seq2initiation": REPO_ROOT / "skills" / "weave-seq2initiation" / "SKILL.md",
        "weave-setup": REPO_ROOT / "skills" / "weave-setup" / "SKILL.md",
    }
    setup_ref = REPO_ROOT / "skills" / "weave-setup" / "references" / "taskspec-scaffolding.md"
    assert setup_ref.is_file(), f"Missing {setup_ref}"
    setup_ref_text = setup_ref.read_text(encoding="utf-8")
    assert "/home/" not in setup_ref_text and "/Users/" not in setup_ref_text
    for folder_name, skill_path in expected_skills.items():
        assert skill_path.is_file(), f"Missing {skill_path}"
        raw_bytes = skill_path.read_bytes()
        assert len(raw_bytes) < 4096, f"{skill_path} exceeds 4 KB ({len(raw_bytes)} bytes)"
        text = raw_bytes.decode("utf-8")
        assert "/home/" not in text, f"Hardcoded user path found in {skill_path}"
        assert "/Users/" not in text, f"Hardcoded user path found in {skill_path}"
        match = re.match(r"^---\n(.*?)\n---\n", text, flags=re.DOTALL)
        assert match is not None, f"Missing YAML frontmatter in {skill_path}"
        frontmatter = yaml.safe_load(match.group(1))
        assert isinstance(frontmatter, dict)
        assert frontmatter.get("name") == folder_name
        desc = frontmatter.get("description")
        assert isinstance(desc, str) and desc.strip()

    agy_bin = shutil.which("agy")
    if agy_bin is not None:
        proc = subprocess.run(
            [agy_bin, "plugin", "validate", str(REPO_ROOT), "--strict", "--json"],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        assert proc.returncode == 0, f"agy plugin validate failed: {proc.stdout}\n{proc.stderr}"
        report = json.loads(proc.stdout)
        findings = report.get("findings", []) if isinstance(report, dict) else []
        severe = [
            f for f in findings if isinstance(f, dict) and f.get("severity") in {"error", "warning"}
        ]
        assert not severe, f"agy plugin validate reported errors/warnings: {severe}"


def test_cli_attach_broker_exec_eval_decide_status_and_sealed_eval_test(
    sandbox_tmp_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from weave.cli.app import app

    # Create an existing user git repository and commit starter predict.py
    src_repo = sandbox_tmp_dir / "existing_repo"
    src_repo.mkdir()
    subprocess.run(["git", "-C", str(src_repo), "init", "-b", "main"], check=True)
    (src_repo / "predict.py").write_text(_PREDICT_GC_SCRIPT, encoding="utf-8")
    (src_repo / "train.py").write_text("print('train')\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(src_repo), "add", "."], check=True)
    subprocess.run(
        [
            "git",
            "-C",
            str(src_repo),
            "-c",
            "user.name=Dev",
            "-c",
            "user.email=dev@local",
            "commit",
            "-m",
            "initial repo",
        ],
        check=True,
    )
    orig_head = subprocess.run(
        ["git", "-C", str(src_repo), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()

    data_paths = _write_synthetic_dataset(sandbox_tmp_dir / "attach_data", leaky=False, seed=77)
    lab_home = sandbox_tmp_dir / "custom_labs" / "labs" / "attached-01"

    init_res = RUNNER.invoke(
        app,
        [
            "init",
            "--lab-id",
            "attached-01",
            "--lab-home",
            str(lab_home),
            "--attach",
            str(src_repo),
            "--base-ref",
            "HEAD",
            "--train",
            str(data_paths["train"]),
            "--val",
            str(data_paths["val"]),
            "--test",
            str(data_paths["test"]),
            "--ism",
            str(data_paths["ism"]),
        ],
    )
    assert init_res.exit_code == 0, init_res.output

    paths = LabPaths(lab_home)
    assert (paths.worktree_dir / "predict.py").is_file()

    # Drive exec / eval / decide / status via BrokerClient over live LabDaemon
    daemon = LabDaemon(paths, sandbox=BwrapSandbox(), n_bootstrap_resamples=100)
    with daemon:
        monkeypatch.setenv("WEAVE_BROKER_SOCK", str(daemon.broker_sock))
        monkeypatch.setenv("WEAVE_BROKER_TOKEN", daemon.broker_token)

        exec_res = RUNNER.invoke(
            app,
            [
                "exec",
                "--backend",
                "local",
                "--json",
                "--",
                "python",
                "-c",
                "import json; from pathlib import Path; "
                "p = Path('/workspace/ckpt'); p.mkdir(exist_ok=True); "
                "(p / 'checkpoint.json').write_text(json.dumps({'slope': 3.0, 'bias': -1.0})); "
                "print('ckpt-written')",
            ],
        )
        assert exec_res.exit_code == 0, exec_res.output
        exec_payload = json.loads(exec_res.output)
        assert exec_payload["returncode"] == 0
        assert "ckpt-written" in exec_payload["output"]

        eval_res = RUNNER.invoke(
            app,
            ["eval", "--checkpoint", "ckpt", "--phase", "research", "--json"],
        )
        assert eval_res.exit_code == 0, eval_res.output
        eval_payload = json.loads(eval_res.output)
        assert eval_payload["eval_id"] == 1
        assert eval_payload["primary_score"] > 0.9

        decide_res = RUNNER.invoke(
            app,
            [
                "decide",
                "keep",
                "--eval-id",
                "1",
                "--rationale",
                "GC linear model reaches r > 0.9",
                "--json",
            ],
        )
        assert decide_res.exit_code == 0, decide_res.output
        decide_payload = json.loads(decide_res.output)
        assert decide_payload["action"] == "keep"
        assert decide_payload["promoted"] is True

        sandbox_status = RUNNER.invoke(app, ["status", "--json"])
        assert sandbox_status.exit_code == 0, sandbox_status.output
        sandbox_status_payload = json.loads(sandbox_status.output)
        assert sandbox_status_payload["best_eval_id"] == 1
        assert sandbox_status_payload["val_evals_used"] == 1

    # Source repo remains completely unmutated on its original HEAD.
    after_head = subprocess.run(
        ["git", "-C", str(src_repo), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    assert after_head == orig_head

    # Run host-only sealed OOD grading (`weave eval-test`)
    monkeypatch.delenv("WEAVE_BROKER_SOCK", raising=False)
    monkeypatch.delenv("WEAVE_BROKER_TOKEN", raising=False)
    ood_out = sandbox_tmp_dir / "ood_report.json"
    eval_test_res = RUNNER.invoke(
        app,
        [
            "eval-test",
            "--lab-home",
            str(lab_home),
            "--eval-id",
            "1",
            "--json",
            "--out",
            str(ood_out),
        ],
    )
    assert eval_test_res.exit_code == 0, eval_test_res.output
    assert ood_out.is_file()
    ood_payload = json.loads(ood_out.read_text(encoding="utf-8"))
    assert "heldout_test" in ood_payload["suites"]
    assert "ism" in ood_payload["suites"]
    assert ood_payload["suites"]["heldout_test"]["primary_score"] > 0.9


@dataclass
class _StubCliAgent:
    name: str = "stub_cli"
    handler: Callable[[AgentContext, EventCallback | None], SessionResult] | None = None
    calls: int = 0
    phases: list[str] = field(default_factory=list)

    @property
    def capabilities(self) -> AgentCapabilities:
        return AgentCapabilities(
            editable_transcript=False,
            default_session_mode="episodic",
            isolation_tier=IsolationTier.TIER_A_STRICT,
        )

    def run_session(
        self, ctx: AgentContext, on_event: EventCallback | None = None
    ) -> SessionResult:
        self.calls += 1
        self.phases.append(ctx.phase)
        assert ctx.broker_sock is not None and ctx.broker_token is not None
        client = BrokerClient(ctx.broker_sock, ctx.broker_token)
        if ctx.phase == "baseline":
            ckpt_dir = ctx.worktree_dir / "base_ckpt"
            ckpt_dir.mkdir(exist_ok=True)
            (ckpt_dir / "checkpoint.json").write_text(
                json.dumps({"slope": 2.5, "bias": 0.0}), encoding="utf-8"
            )
            client.call("eval", {"phase": "baseline", "checkpoint": "base_ckpt"})
            client.call("decide", {"action": "keep", "eval_id": 1, "rationale": "base"})
        else:
            client.call("decide", {"action": "stop", "rationale": "complete"})
        return SessionResult(
            adapter_name=self.name,
            isolation_tier=IsolationTier.TIER_A_STRICT,
            session_mode=ctx.session_mode,
            status="completed",
            turns=1,
        )

    def interrupt(self) -> None:
        return


def test_cli_baseline_run_and_web_server(
    sandbox_tmp_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from weave.cli import app as cli_app_mod
    from weave.cli.app import app

    data_paths = _write_synthetic_dataset(sandbox_tmp_dir / "run_data", leaky=False, seed=88)
    labs_root = sandbox_tmp_dir / ".weave"
    lab_id = "camp-01"

    init_res = RUNNER.invoke(
        app,
        [
            "init",
            "--lab-id",
            lab_id,
            "--train",
            str(data_paths["train"]),
            "--val",
            str(data_paths["val"]),
            "--labs-root",
            str(labs_root),
        ],
    )
    assert init_res.exit_code == 0, init_res.output

    lab_paths = LabPaths.for_lab(lab_id, weave_home=labs_root)
    (lab_paths.worktree_dir / "predict.py").write_text(_PREDICT_GC_SCRIPT, encoding="utf-8")
    subprocess.run(["git", "-C", str(lab_paths.worktree_dir), "add", "predict.py"], check=True)
    subprocess.run(
        [
            "git",
            "-C",
            str(lab_paths.worktree_dir),
            "-c",
            "user.name=Weave",
            "-c",
            "user.email=weave@local",
            "commit",
            "-m",
            "use gc predict",
        ],
        check=True,
    )

    stub = _StubCliAgent()
    monkeypatch.setattr("weave.lab.engine.get_agent", lambda _name: stub)

    base_res = RUNNER.invoke(
        app,
        [
            "baseline",
            "--lab-id",
            lab_id,
            "--labs-root",
            str(labs_root),
            "--agent",
            "freehand_api",
            "--egress-profile",
            "offline",
            "--json",
        ],
    )
    assert base_res.exit_code == 0, base_res.output
    base_payload = json.loads(base_res.output)
    assert base_payload["anchor_written"] is True
    assert base_payload["best_score"] > 0.9

    run_res = RUNNER.invoke(
        app,
        [
            "run",
            "--lab-id",
            lab_id,
            "--labs-root",
            str(labs_root),
            "--agent",
            "freehand_api",
            "--session-mode",
            "episodic",
            "--max-episodes",
            "2",
            "--json",
        ],
    )
    assert run_res.exit_code == 0, run_res.output
    run_payload = json.loads(run_res.output)
    assert run_payload["stop_reason"] == "agent_stop"

    # 1. `weave web` rejects non-loopback host by default.
    bad_host_res = RUNNER.invoke(
        app,
        ["web", "--labs-root", str(labs_root), "--host", "0.0.0.0", "--port", "0"],
    )
    assert bad_host_res.exit_code != 0

    # 2. `weave web` starts live HTTP/SSE server and shuts down cleanly on exit.
    captured_web_urls: list[str] = []
    real_start_web = cli_app_mod.start_web_server

    def _spy_start_web(
        root: Path,
        *,
        host: str = "127.0.0.1",
        port: int = 0,
        allow_remote: bool = False,
        auth_token: str | None = None,
        lab_id: str | None = None,
    ) -> tuple[str, str, Callable[[], None]]:
        url, tok, stop_fn = real_start_web(
            root,
            host=host,
            port=port,
            allow_remote=allow_remote,
            auth_token=auth_token,
            lab_id=lab_id,
        )
        captured_web_urls.append(url)
        return url, tok, stop_fn

    monkeypatch.setattr(cli_app_mod, "start_web_server", _spy_start_web)

    web_checked: list[str] = []

    def _probe_and_exit() -> None:
        assert len(captured_web_urls) == 1
        url = captured_web_urls[-1]
        base_url = url.split("/?", 1)[0]
        with httpx.Client(trust_env=False, timeout=5.0, follow_redirects=True) as http_client:
            root_r = http_client.get(url)
            assert root_r.status_code == 200
            assert "token=" not in str(root_r.url)
            labs_r = http_client.get(f"{base_url}/api/labs")
            assert labs_r.status_code == 200
            assert any(item["lab_id"] == lab_id for item in labs_r.json()["labs"])
        web_checked.append(base_url)

    monkeypatch.setattr(cli_app_mod, "_wait_for_web_shutdown", _probe_and_exit)
    web_res = RUNNER.invoke(
        app,
        ["web", "--labs-root", str(labs_root), "--lab-id", lab_id, "--port", "0"],
    )
    assert web_res.exit_code == 0, web_res.output
    assert len(web_checked) == 1
    assert captured_web_urls[0] in web_res.output
    # After `weave web` exits, server is stopped cleanly.
    with (
        httpx.Client(trust_env=False, timeout=1.0) as dead_client,
        pytest.raises(httpx.HTTPError),
    ):
        dead_client.get(web_checked[0])

    # 3. `weave run --web --web-port 0` runs live web dashboard alongside research loop.
    seen_during_run: list[bool] = []

    class _CheckingStubAgent(_StubCliAgent):
        def run_session(
            self, ctx: AgentContext, on_event: EventCallback | None = None
        ) -> SessionResult:
            live_url = captured_web_urls[-1]
            base_url = live_url.split("/?", 1)[0]
            with httpx.Client(
                trust_env=False, timeout=5.0, follow_redirects=True
            ) as http_client:
                assert http_client.get(live_url).status_code == 200
                labs_data = http_client.get(f"{base_url}/api/labs").json()["labs"]
                target = next(item for item in labs_data if item["lab_id"] == lab_id)
                assert target["active"] is True
                seen_during_run.append(True)
            return super().run_session(ctx, on_event)

    monkeypatch.setattr("weave.lab.engine.get_agent", lambda _name: _CheckingStubAgent())
    run_web_res = RUNNER.invoke(
        app,
        [
            "run",
            "--lab-id",
            lab_id,
            "--labs-root",
            str(labs_root),
            "--agent",
            "freehand_api",
            "--session-mode",
            "episodic",
            "--max-episodes",
            "1",
            "--web",
            "--web-port",
            "0",
        ],
    )
    assert run_web_res.exit_code == 0, run_web_res.output
    assert seen_during_run == [True]
    run_base = captured_web_urls[-1].split("/?", 1)[0]
    with (
        httpx.Client(trust_env=False, timeout=1.0) as dead_client,
        pytest.raises(httpx.HTTPError),
    ):
        dead_client.get(run_base)


def test_cli_init_full_policy_flags_and_custom_columns(sandbox_tmp_dir: Path) -> None:
    from weave.cli.app import app

    rng = np.random.default_rng(314)
    raw_dir = sandbox_tmp_dir / "custom_cols"
    raw_dir.mkdir(parents=True, exist_ok=True)
    tr_seqs = _make_sequences(rng, 16, 48)
    va_seqs = _make_sequences(rng, 12, 48)

    tr_df = pd.DataFrame(
        {
            "custom_id": [f"tr_{i}" for i in range(16)],
            "dna": tr_seqs,
            "locus": [f"loc_{i // 2}" for i in range(16)],
            "chr_name": ["chr1"] * 16,
            "strand_dir": ["+" if i % 2 == 0 else "-" for i in range(16)],
            "var_id": [f"v_tr_{i // 2}" for i in range(16)],
            "role": ["ref" if i % 2 == 0 else "alt" for i in range(16)],
            "activity_a": [2.0 * _gc(s) for s in tr_seqs],
            "activity_b": [1.0 - _gc(s) for s in tr_seqs],
        }
    )
    va_df = pd.DataFrame(
        {
            "custom_id": [f"va_{i}" for i in range(12)],
            "dna": va_seqs,
            "locus": [f"vloc_{i // 2}" for i in range(12)],
            "chr_name": ["chr2"] * 12,
            "strand_dir": ["+" if i % 2 == 0 else "-" for i in range(12)],
            "var_id": [f"v_va_{i // 2}" for i in range(12)],
            "role": ["ref" if i % 2 == 0 else "alt" for i in range(12)],
            "activity_a": [2.0 * _gc(s) for s in va_seqs],
            "activity_b": [1.0 - _gc(s) for s in va_seqs],
        }
    )
    tr_path = raw_dir / "train.csv"
    va_path = raw_dir / "val.csv"
    tr_df.to_csv(tr_path, index=False)
    va_df.to_csv(va_path, index=False)

    labs_root = sandbox_tmp_dir / ".weave"
    res = RUNNER.invoke(
        app,
        [
            "init",
            "--lab-id",
            "custom-col-lab",
            "--train",
            str(tr_path),
            "--val",
            str(va_path),
            "--labs-root",
            str(labs_root),
            "--seq-col",
            "dna",
            "--id-col",
            "custom_id",
            "--target-cols",
            "activity_a,activity_b",
            "--group-col",
            "locus",
            "--chrom-col",
            "chr_name",
            "--strand-col",
            "strand_dir",
            "--allele-group-col",
            "var_id",
            "--allele-role-col",
            "role",
            "--ood-target-col",
            "activity_a",
            "--homology-threshold",
            "0.45",
            "--feedback-mode",
            "ladder",
            "--ladder-step",
            "0.01",
            "--eval-isolation-mode",
            "public-val-inputs",
            "--egress-profile",
            "packages-only",
            "--allowed-backends",
            "local,colab",
            "--allowed-gpus",
            "t4,a100",
            "--allow-high-burn",
            "--checkpoint-sync-min",
            "5",
            "--idle-reap-min",
            "10",
            "--json",
        ],
    )
    assert res.exit_code == 0, res.output
    payload = json.loads(res.output)
    pol = payload["policy"]
    assert pol["feedback_mode"] == "ladder"
    assert pol["ladder_step"] == pytest.approx(0.01)
    assert pol["eval_isolation_mode"] == "public-val-inputs"
    assert pol["egress_profile"] == "packages-only"
    assert pol["allowed_backends"] == ["local", "colab"]
    assert pol["allowed_gpus"] == ["T4", "A100"]
    assert pol["allow_high_burn"] is True
    assert pol["checkpoint_sync_interval_s"] == 300
    assert pol["idle_reap_s"] == 600
    assert pol["homology_threshold"] == pytest.approx(0.45)
    assert pol["task_config"]["target_cols"] == ["activity_a", "activity_b"]
    assert pol["task_config"]["ood_target_col"] == "activity_a"


def test_cli_detached_exec_status_logs_cancel_and_reap_lab_filter(
    sandbox_tmp_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from weave.cli.app import app

    data_paths = _write_synthetic_dataset(sandbox_tmp_dir / "det_data", leaky=False, seed=99)
    labs_root = sandbox_tmp_dir / ".weave"
    lab_id = "detached-lab"

    init_res = RUNNER.invoke(
        app,
        [
            "init",
            "--lab-id",
            lab_id,
            "--train",
            str(data_paths["train"]),
            "--val",
            str(data_paths["val"]),
            "--labs-root",
            str(labs_root),
        ],
    )
    assert init_res.exit_code == 0, init_res.output
    paths = LabPaths.for_lab(lab_id, weave_home=labs_root)

    daemon = LabDaemon(paths, sandbox=BwrapSandbox(), n_bootstrap_resamples=50)
    with daemon:
        monkeypatch.setenv("WEAVE_BROKER_SOCK", str(daemon.broker_sock))
        monkeypatch.setenv("WEAVE_BROKER_TOKEN", daemon.broker_token)

        detach_res = RUNNER.invoke(
            app,
            [
                "exec",
                "--backend",
                "local",
                "--detach",
                "--json",
                "--",
                sys.executable,
                "-c",
                "import time; print('hello-detached', flush=True); time.sleep(10)",
            ],
        )
        assert detach_res.exit_code == 0, detach_res.output
        det_payload = json.loads(detach_res.output)
        assert det_payload["detached"] is True
        job_id = det_payload["job_id"]

        # Poll briefly until log output appears, testing both positional and flag forms
        log_output = ""
        for _ in range(25):
            logs_res = RUNNER.invoke(app, ["exec", "logs", job_id])
            assert logs_res.exit_code == 0, logs_res.output
            if "hello-detached" in logs_res.output:
                log_output = logs_res.output
                break
            time.sleep(0.05)
        assert "hello-detached" in log_output

        st_res = RUNNER.invoke(app, ["exec", "status", job_id, "--json"])
        assert st_res.exit_code == 0, st_res.output
        assert json.loads(st_res.output)["job_id"] == job_id

        cancel_res = RUNNER.invoke(
            app, ["exec", "--action", "cancel", "--job-id", job_id, "--json"]
        )
        assert cancel_res.exit_code == 0, cancel_res.output
        assert json.loads(cancel_res.output)["cancelled"] is True

    # Test `weave reap --lab-id` selective reaping across two labs
    monkeypatch.delenv("WEAVE_BROKER_SOCK", raising=False)
    monkeypatch.delenv("WEAVE_BROKER_TOKEN", raising=False)
    gdb = GlobalLeaseDB(labs_root / "global_leases.db")
    try:
        old_ts = datetime.now(UTC) - timedelta(hours=1)
        for lid in ("lab-alpha", "lab-beta"):
            gdb.insert_lease(
                LeaseRecord(
                    lease_id=f"lease-{lid}",
                    lab_id=lid,
                    idempotency_key=f"{lid}:local:cpu:1",
                    backend="local",
                    state=LeaseState.IDLE,
                    created_at=old_ts,
                    last_activity_at=old_ts,
                )
            )
    finally:
        gdb.close()

    reap_alpha = RUNNER.invoke(
        app, ["reap", "--labs-root", str(labs_root), "--lab-id", "lab-alpha", "--json"]
    )
    assert reap_alpha.exit_code == 0, reap_alpha.output
    alpha_payload = json.loads(reap_alpha.output)
    assert alpha_payload["reaped_lease_ids"] == ["lease-lab-alpha"]

    gdb_check = GlobalLeaseDB(labs_root / "global_leases.db")
    try:
        a_lease = gdb_check.get_lease("lease-lab-alpha")
        b_lease = gdb_check.get_lease("lease-lab-beta")
        assert a_lease is not None and a_lease.state == LeaseState.TERMINATED
        assert b_lease is not None and b_lease.state == LeaseState.IDLE
    finally:
        gdb_check.close()

    # Verify console script entry point (`weave --help`)
    weave_bin = Path(sys.executable).parent / "weave"
    cli_proc = subprocess.run(
        [str(weave_bin), "--help"],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert cli_proc.returncode == 0, cli_proc.stderr
    expected_subcmds = (
        "init",
        "baseline",
        "run",
        "exec",
        "eval",
        "decide",
        "eval-test",
        "status",
        "report",
        "web",
        "doctor",
        "reap",
    )
    for subcmd in expected_subcmds:
        assert subcmd in cli_proc.stdout


def test_cli_broker_client_timeouts_for_exec_and_eval(
    sandbox_tmp_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from weave.cli import app as cli_app_mod
    from weave.cli.app import _build_broker_client, app

    sock_path = sandbox_tmp_dir / "broker.sock"
    token = "test-broker-token"
    monkeypatch.setenv("WEAVE_BROKER_SOCK", str(sock_path))
    monkeypatch.setenv("WEAVE_BROKER_TOKEN", token)

    # 1. BrokerClient defaults to blocking socket (timeout_s=None) so long runs never truncate.
    direct = BrokerClient(sock_path, token)
    assert direct.timeout_s is None
    from_env = BrokerClient.from_env()
    assert from_env.timeout_s is None

    # 2. _build_broker_client defaults to 300.0 unless overridden (e.g. None for sync exec/eval).
    assert _build_broker_client(None, None).timeout_s == 300.0
    assert _build_broker_client(None, None, timeout_s=None).timeout_s is None

    class _StubBrokerHandler:
        def handle_exec(self, params: dict[str, Any]) -> dict[str, Any]:
            return {
                "job_id": "job-1",
                "lease_id": "lease-1",
                "backend": "local",
                "detached": bool(params.get("detach", False)),
                "state": "SUCCEEDED",
                "returncode": 0,
                "output": "ok\n",
            }

        def handle_eval(self, params: dict[str, Any]) -> dict[str, Any]:
            return {
                "eval_id": 1,
                "lab_id": "test",
                "phase": str(params.get("phase") or "research"),
                "primary_metric": "fragment_all.pearson_r",
                "higher_is_better": True,
                "primary_score": 0.91,
                "feedback_mode": "full",
                "redacted": False,
                "infer_s": 0.1,
                "ckpt_mb": 1.0,
                "compute_cost": 0.0,
                "audit_flags": [],
            }

        def handle_decide(self, params: dict[str, Any]) -> dict[str, Any]:
            return {"action": str(params.get("action", "keep"))}

        def handle_status(self, params: dict[str, Any]) -> dict[str, Any]:
            return {"lab_id": "test"}

        def handle_meter(self, params: dict[str, Any]) -> dict[str, Any]:
            return {}

    observed_timeouts: list[tuple[str, float | None]] = []
    real_build = _build_broker_client

    def _recording_build(
        broker_sock: Path | None,
        broker_token: str | None,
        *,
        timeout_s: float | None = 300.0,
    ) -> BrokerClient:
        client = real_build(broker_sock, broker_token, timeout_s=timeout_s)
        orig_call = client.call

        def _wrapped_call(method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
            observed_timeouts.append((method, client.timeout_s))
            return orig_call(method, params)

        monkeypatch.setattr(client, "call", _wrapped_call)
        return client

    monkeypatch.setattr(cli_app_mod, "_build_broker_client", _recording_build)

    server = LabBrokerServer(sock_path, token, _StubBrokerHandler())
    with server.in_thread():
        # Verify real socket call works with timeout_s=None.
        assert direct.call("status", {})["lab_id"] == "test"

        # Sync exec without --timeout-s -> timeout_s=None
        res_sync = RUNNER.invoke(app, ["exec", "--json", "--", "echo", "hi"])
        assert res_sync.exit_code == 0, res_sync.output

        # Sync exec with small --timeout-s 10 -> max(300.0, 10 + 30) = 300.0
        res_short = RUNNER.invoke(
            app, ["exec", "--timeout-s", "10", "--json", "--", "echo", "hi"]
        )
        assert res_short.exit_code == 0, res_short.output

        # Sync exec with large --timeout-s 500 -> max(300.0, 500 + 30) = 530.0
        res_long = RUNNER.invoke(
            app, ["exec", "--timeout-s", "500", "--json", "--", "echo", "hi"]
        )
        assert res_long.exit_code == 0, res_long.output

        # Detached exec -> None (unlimited capacity wait + cold-start headroom)
        res_det = RUNNER.invoke(app, ["exec", "--detach", "--json", "--", "echo", "hi"])
        assert res_det.exit_code == 0, res_det.output

        # Remote sync exec with --timeout-s 500 (no --acquire-timeout) -> None
        res_remote_sync = RUNNER.invoke(
            app,
            ["exec", "--backend", "colab", "--timeout-s", "500", "--json", "--", "echo", "hi"],
        )
        assert res_remote_sync.exit_code == 0, res_remote_sync.output

        # Remote sync exec with --timeout-s 500 --acquire-timeout 120 -> 680.0
        res_remote_acq = RUNNER.invoke(
            app,
            [
                "exec",
                "--backend",
                "colab",
                "--timeout-s",
                "500",
                "--acquire-timeout",
                "120",
                "--json",
                "--",
                "echo",
                "hi",
            ],
        )
        assert res_remote_acq.exit_code == 0, res_remote_acq.output

        # Remote sync exec with --timeout-s 10 --acquire-timeout 0 -> max(300.0, 10 + 30) = 300.0
        res_remote_zero = RUNNER.invoke(
            app,
            [
                "exec",
                "--backend",
                "colab",
                "--timeout-s",
                "10",
                "--acquire-timeout",
                "0",
                "--json",
                "--",
                "echo",
                "hi",
            ],
        )
        assert res_remote_zero.exit_code == 0, res_remote_zero.output

        # Sync eval -> timeout_s=None
        res_eval = RUNNER.invoke(app, ["eval", "--checkpoint", "ckpt", "--json"])
        assert res_eval.exit_code == 0, res_eval.output

    assert observed_timeouts == [
        ("exec", None),
        ("exec", 300.0),
        ("exec", 530.0),
        ("exec", None),
        ("exec", None),
        ("exec", 680.0),
        ("exec", 300.0),
        ("eval", None),
    ]


def test_cli_reap_uses_extended_control_sock_timeout_for_slow_remote_teardown(
    sandbox_tmp_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from weave.cli import app as cli_app_mod
    from weave.cli.app import _probe_control_sock, app

    labs_root = sandbox_tmp_dir / ".weave"
    lab_id = "slow-reap-lab"
    lab_paths = LabPaths.for_lab(lab_id, weave_home=labs_root)
    lab_paths.ensure_dirs()

    gdb = GlobalLeaseDB(labs_root / "global_leases.db")
    try:
        old_ts = datetime.now(UTC) - timedelta(hours=1)
        gdb.insert_lease(
            LeaseRecord(
                lease_id="lease-slow-colab",
                lab_id=lab_id,
                idempotency_key=f"{lab_id}:colab:T4:1",
                backend="colab",
                gpu_shape="T4",
                state=LeaseState.IDLE,
                created_at=old_ts,
                last_activity_at=old_ts,
            )
        )
    finally:
        gdb.close()

    probe_timeouts: list[tuple[str, float]] = []
    real_probe = _probe_control_sock

    def _recording_probe(
        control_sock: Path,
        command: str = "ping",
        *,
        timeout_s: float = 1.0,
    ) -> dict[str, Any] | None:
        probe_timeouts.append((command, timeout_s))
        return real_probe(control_sock, command, timeout_s=timeout_s)

    monkeypatch.setattr(cli_app_mod, "_probe_control_sock", _recording_probe)

    def _on_control(command: str, _params: dict[str, Any]) -> dict[str, Any]:
        if command == "ping":
            return {"ok": True, "command": "ping", "lab_id": lab_id}
        if command == "reap":
            # Delay > 1.0s to prove remote teardown replies are not dropped by ping's 1.0s timeout.
            time.sleep(1.2)
            gdb_inner = GlobalLeaseDB(labs_root / "global_leases.db")
            try:
                gdb_inner.transition_lease("lease-slow-colab", LeaseState.TERMINATED)
            finally:
                gdb_inner.close()
            return {"ok": True, "command": "reap", "reaped": ["lease-slow-colab"]}
        return {"ok": False, "command": command}

    ctrl_server = LabControlServer(lab_paths.run_dir / "control.sock", on_command=_on_control)
    with ctrl_server.in_thread():
        reap_res = RUNNER.invoke(app, ["reap", "--labs-root", str(labs_root), "--json"])

    assert reap_res.exit_code == 0, reap_res.output
    payload = json.loads(reap_res.output)
    assert payload["reaped_lease_ids"] == ["lease-slow-colab"]
    assert payload["remaining_live_leases"] == 0
    assert ("ping", 1.0) in probe_timeouts
    reap_calls = [t for cmd, t in probe_timeouts if cmd == "reap"]
    assert len(reap_calls) == 1 and reap_calls[0] >= 60.0


def test_final_review_cli_readonly_status_report_doctor_tmp_and_empty_broker_env(
    sandbox_tmp_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from weave.cli.app import app

    labs_root = sandbox_tmp_dir / ".weave_final"
    data_paths = _write_synthetic_dataset(sandbox_tmp_dir / "final_ds")

    init_res = RUNNER.invoke(
        app,
        [
            "init",
            "--lab-id",
            "readonly-lab",
            "--labs-root",
            str(labs_root),
            "--train",
            str(data_paths["train"]),
            "--val",
            str(data_paths["val"]),
            "--json",
        ],
    )
    assert init_res.exit_code == 0, init_res.output
    lab_paths = LabPaths.for_lab("readonly-lab", weave_home=labs_root)

    # 1. I5: Read-only `weave status` and `weave report` MUST NOT create an empty lab.db!
    for suffix in ("", "-wal", "-shm"):
        p = Path(str(lab_paths.db_path) + suffix)
        p.unlink(missing_ok=True)
    assert not lab_paths.db_path.exists()

    st_res = RUNNER.invoke(
        app,
        ["status", "--lab-id", "readonly-lab", "--labs-root", str(labs_root), "--json"],
    )
    assert st_res.exit_code == 0, st_res.output
    assert not lab_paths.db_path.exists()

    rep_res = RUNNER.invoke(
        app,
        [
            "report",
            "--lab-id",
            "readonly-lab",
            "--labs-root",
            str(labs_root),
            "--format",
            "json",
        ],
    )
    assert rep_res.exit_code == 0, rep_res.output
    assert not lab_paths.db_path.exists()

    # 2. I7: Empty WEAVE_BROKER_SOCK="" / WEAVE_BROKER_TOKEN="" MUST NOT coerce to Path(".")
    #    or hijack host `weave status`.
    monkeypatch.setenv("WEAVE_HOME", str(labs_root))
    monkeypatch.setenv("WEAVE_BROKER_SOCK", "")
    monkeypatch.setenv("WEAVE_BROKER_TOKEN", "   ")
    st_empty_env = RUNNER.invoke(app, ["status", "--lab-id", "readonly-lab", "--json"])
    assert st_empty_env.exit_code == 0, st_empty_env.output
    st_payload = json.loads(st_empty_env.output)
    assert st_payload["source"] == "host_zone1"
    assert st_payload["lab_id"] == "readonly-lab"

    # 3. I6: `weave doctor` MUST succeed cleanly when WEAVE_HOME resides under /tmp!
    monkeypatch.setenv("WEAVE_HOME", "/tmp/weave_doctor_tmp_probe_dir")
    doc_res = RUNNER.invoke(app, ["doctor", "--json"])
    assert doc_res.exit_code == 0, doc_res.output
    doc_payload = json.loads(doc_res.output)
    assert doc_payload["host_tmp_non_interference"]["ready"] is True


def test_cli_init_and_eval_test_custom_ood_group_role_and_suite_names(
    sandbox_tmp_dir: Path,
) -> None:
    from weave.cli.app import app

    rng = np.random.default_rng(808)
    raw_dir = sandbox_tmp_dir / "ood_cli_custom"
    raw_dir.mkdir(parents=True, exist_ok=True)
    tr_seqs = _make_sequences(rng, 20, 48)
    va_seqs = _make_sequences(rng, 16, 48)

    tr_df = pd.DataFrame(
        {
            "row_id": [f"tr_{i}" for i in range(20)],
            "sequence": tr_seqs,
            "feat_id": [f"f_tr_{i // 2}" for i in range(20)],
            "chrom": ["chr1"] * 20,
            "Log2RPM_K562": [2.0 * _gc(s) for s in tr_seqs],
        }
    )
    va_df = pd.DataFrame(
        {
            "row_id": [f"va_{i}" for i in range(16)],
            "sequence": va_seqs,
            "feat_id": [f"f_va_{i // 2}" for i in range(16)],
            "chrom": ["chr2"] * 16,
            "Log2RPM_K562": [2.0 * _gc(s) for s in va_seqs],
        }
    )
    ism_seqs = _make_sequences(rng, 10, 48)
    ism_df = pd.DataFrame(
        {
            "promoter": ["P1"] * 5 + ["P2"] * 5,
            "seq_type": ["WT", "MUT", "MUT", "MUT", "MUT"] * 2,
            "sequence": ism_seqs,
            "Log2RPM_K562": [2.0 * _gc(s) for s in ism_seqs],
        }
    )
    mg_seqs = _make_sequences(rng, 12, 48)
    mg_df = pd.DataFrame(
        {
            "promoter": ["A"] * 5 + ["B"] * 5 + ["A", "B"],
            "inserted_motif": ["SP1"] * 5 + ["NRF1"] * 5 + ["", None],
            "sequence": mg_seqs,
            "Log2RPM_K562": [2.0 * _gc(s) for s in mg_seqs],
        }
    )
    syn_seqs = _make_sequences(rng, 10, 48)
    syn_df = pd.DataFrame(
        {
            "library": ["short"] * 5 + ["long"] * 5,
            "sequence": syn_seqs,
            "Log2RPM_K562": [2.0 * _gc(s) for s in syn_seqs],
        }
    )
    custom_seqs = _make_sequences(rng, 10, 48)
    custom_df = pd.DataFrame(
        {
            "locus": ["L1"] * 5 + ["L2"] * 5,
            "sequence": custom_seqs,
            "Log2RPM_K562": [2.0 * _gc(s) for s in custom_seqs],
        }
    )
    adhoc_seqs = _make_sequences(rng, 10, 48)
    adhoc_df = pd.DataFrame(
        {
            "region": ["R1"] * 5 + ["R2"] * 5,
            "sequence": adhoc_seqs,
            "Log2RPM_K562": [2.0 * _gc(s) for s in adhoc_seqs],
        }
    )

    tr_p = raw_dir / "train.parquet"
    va_p = raw_dir / "val.parquet"
    ism_p = raw_dir / "ism.tsv"
    mg_p = raw_dir / "motif.tsv"
    syn_p = raw_dir / "synth.tsv"
    custom_p = raw_dir / "enhancers.tsv"
    adhoc_p = raw_dir / "adhoc.tsv"
    tr_df.to_parquet(tr_p, index=False)
    va_df.to_parquet(va_p, index=False)
    ism_df.to_csv(ism_p, sep="\t", index=False)
    mg_df.to_csv(mg_p, sep="\t", index=False)
    syn_df.to_csv(syn_p, sep="\t", index=False)
    custom_df.to_csv(custom_p, sep="\t", index=False)
    adhoc_df.to_csv(adhoc_p, sep="\t", index=False)

    labs_root = sandbox_tmp_dir / ".weave_ood_cli"
    init_res = RUNNER.invoke(
        app,
        [
            "init",
            "--lab-id",
            "ood-custom-lab",
            "--train",
            str(tr_p),
            "--val",
            str(va_p),
            "--ism",
            str(ism_p),
            "--motif-grammar",
            str(mg_p),
            "--synthetic",
            str(syn_p),
            "--ood",
            f"enhancers={custom_p}",
            "--ood-group-col",
            "ism=promoter",
            "--ood-group-col",
            "motif_grammar=promoter+inserted_motif",
            "--ood-group-col",
            "synthetic=library",
            "--ood-group-col",
            "enhancers=locus",
            "--ood-role-col",
            "ism=seq_type",
            "--max-compute-budget",
            "50",
            "--reserve-budget",
            "200",
            "--labs-root",
            str(labs_root),
            "--json",
        ],
    )
    assert init_res.exit_code == 0, init_res.output
    init_payload = json.loads(init_res.output)
    assert init_payload["policy"]["max_compute_budget"] == pytest.approx(50.0)
    assert init_payload["policy"]["reserve_budget"] == pytest.approx(200.0)
    tc = init_payload["policy"]["task_config"]
    assert tc["ood_group_cols"] == {
        "ism": "promoter",
        "motif_grammar": "promoter+inserted_motif",
        "synthetic": "library",
        "enhancers": "locus",
    }
    assert tc["ood_role_cols"] == {"ism": "seq_type"}

    # Produce one archived eval via LabDaemon + broker, then run `weave eval-test`
    lab_paths = LabPaths.for_lab("ood-custom-lab", weave_home=labs_root)
    (lab_paths.worktree_dir / "predict.py").write_text(
        _PREDICT_GC_SCRIPT.replace('"target":', '"Log2RPM_K562":'),
        encoding="utf-8",
    )
    ckpt_dir = lab_paths.worktree_dir / "checkpoints" / "m1"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    (ckpt_dir / "checkpoint.json").write_text('{"slope": 2.0, "bias": 0.0}\n', encoding="utf-8")

    with LabDaemon(
        lab_paths,
        sandbox=BwrapSandbox(use_cgroups=False),
        n_bootstrap_resamples=20,
    ) as daemon:
        client = BrokerClient(daemon.broker_sock, daemon.broker_token)
        rec = client.call("eval", {"checkpoint": "checkpoints/m1", "backend": "local"})
        eval_id = int(rec["eval_id"])

    # 1. Replay all initialized suites (`ism`, `motif_grammar`, `synthetic`, `enhancers`)
    et_res = RUNNER.invoke(
        app,
        [
            "eval-test",
            "--lab-id",
            "ood-custom-lab",
            "--labs-root",
            str(labs_root),
            "--eval-id",
            str(eval_id),
            "--json",
        ],
    )
    assert et_res.exit_code == 0, et_res.output
    et_payload = json.loads(et_res.output)
    suites = et_payload["suites"]
    assert set(suites.keys()) == {"ism", "motif_grammar", "synthetic", "enhancers"}
    assert suites["ism"]["n_promoters"] == 2
    assert suites["ism"]["role_mode"] == "wt_delta"
    assert suites["motif_grammar"]["n_profiles"] == 2
    assert set(suites["synthetic"]["per_bucket"].keys()) == {"short", "long"}
    assert suites["enhancers"]["n_groups"] == 2
    assert set(suites["enhancers"]["per_group"].keys()) == {"L1", "L2"}

    # 2. Replay an ad-hoc custom suite with CLI `--ood-group-col` override
    adhoc_res = RUNNER.invoke(
        app,
        [
            "eval-test",
            "--lab-id",
            "ood-custom-lab",
            "--labs-root",
            str(labs_root),
            "--eval-id",
            str(eval_id),
            "--suite",
            f"adhoc={adhoc_p}",
            "--ood-group-col",
            "adhoc=region",
            "--json",
        ],
    )
    assert adhoc_res.exit_code == 0, adhoc_res.output
    adhoc_payload = json.loads(adhoc_res.output)
    assert adhoc_payload["suites"]["adhoc"]["n_groups"] == 2
    assert set(adhoc_payload["suites"]["adhoc"]["per_group"].keys()) == {"R1", "R2"}


def test_cli_clean_splits_and_init_strand_aware_end_to_end(sandbox_tmp_dir: Path) -> None:
    from weave.cli.app import app

    rng = np.random.default_rng(515)
    raw_dir = sandbox_tmp_dir / "cli_clean_raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    comp = str.maketrans("ACGT", "TGCA")

    def _rc(seq: str) -> str:
        return seq.translate(comp)[::-1]

    va_seqs = _make_sequences(rng, 10, 120)
    tr_clean = _make_sequences(rng, 14, 120)
    hom_seq = va_seqs[2][:-3] + ("A" if va_seqs[2][-3] != "A" else "G") + va_seqs[2][-2:]

    va_df = pd.DataFrame(
        {
            "row_id": [f"va_{i}" for i in range(10)],
            "sequence": va_seqs,
            "feat_id": [f"fv_{i}" for i in range(10)],
            "target": [_gc(s) for s in va_seqs],
        }
    )
    # 1. RC-only overlap pair: fails default `weave init`, succeeds with `--strand-aware`
    tr_rc_only = pd.DataFrame(
        {
            "row_id": [f"tr_{i}" for i in range(15)],
            "sequence": [*tr_clean, _rc(va_seqs[0])],
            "feat_id": [f"ft_{i}" for i in range(15)],
            "target": [_gc(s) for s in [*tr_clean, _rc(va_seqs[0])]],
        }
    )
    va_p = raw_dir / "val.parquet"
    tr_rc_p = raw_dir / "train_rc.parquet"
    va_df.to_parquet(va_p, index=False)
    tr_rc_only.to_parquet(tr_rc_p, index=False)

    labs_root = sandbox_tmp_dir / ".weave_sa"
    fail_res = RUNNER.invoke(
        app,
        [
            "init",
            "--lab-id",
            "strict-rc-fail",
            "--train",
            str(tr_rc_p),
            "--val",
            str(va_p),
            "--chrom-col",
            "none",
            "--labs-root",
            str(labs_root),
        ],
    )
    assert fail_res.exit_code != 0

    sa_res = RUNNER.invoke(
        app,
        [
            "init",
            "--lab-id",
            "strand-aware-ok",
            "--train",
            str(tr_rc_p),
            "--val",
            str(va_p),
            "--chrom-col",
            "none",
            "--strand-aware",
            "--labs-root",
            str(labs_root),
            "--json",
        ],
    )
    assert sa_res.exit_code == 0, sa_res.output
    sa_payload = json.loads(sa_res.output)
    assert sa_payload["policy"]["task_config"]["strand_aware"] is True

    # 2. Dirty train (exact + RC + group + MinHash homolog) -> `clean-splits` -> `init`
    extra_clean = _make_sequences(rng, 1, 120)[0]
    tr_dirty = pd.DataFrame(
        {
            "row_id": [f"d_{i}" for i in range(18)],
            "sequence": [*tr_clean, va_seqs[0], _rc(va_seqs[1]), extra_clean, hom_seq],
            "feat_id": [*(f"ft_{i}" for i in range(14)), "fx0", "fx1", "fv_0", "fx3"],
            "target": [0.5] * 18,
        }
    )
    tr_dirty_p = raw_dir / "train_dirty.parquet"
    tr_cleaned_p = raw_dir / "train_cleaned.parquet"
    manifest_p = raw_dir / "clean_manifest.json"
    tr_dirty.to_parquet(tr_dirty_p, index=False)

    clean_res = RUNNER.invoke(
        app,
        [
            "clean-splits",
            "--train",
            str(tr_dirty_p),
            "--val",
            str(va_p),
            "--out",
            str(tr_cleaned_p),
            "--manifest",
            str(manifest_p),
            "--chrom-col",
            "none",
            "--homology-threshold",
            "0.5",
            "--json",
        ],
    )
    assert clean_res.exit_code == 0, clean_res.output
    clean_payload = json.loads(clean_res.output)
    assert clean_payload["n_train_before"] == 18
    assert clean_payload["n_train_after"] == 14
    assert clean_payload["dropped_total"] == 4
    assert manifest_p.is_file()

    # Subsequent strict `weave init` on the cleaned split MUST succeed!
    init_clean_res = RUNNER.invoke(
        app,
        [
            "init",
            "--lab-id",
            "cleaned-ok",
            "--train",
            str(tr_cleaned_p),
            "--val",
            str(va_p),
            "--chrom-col",
            "none",
            "--labs-root",
            str(labs_root),
            "--json",
        ],
    )
    assert init_clean_res.exit_code == 0, init_clean_res.output


def test_cli_baseline_defaults_and_init_flags(
    sandbox_tmp_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from weave.cli.app import app

    ds = _write_synthetic_dataset(sandbox_tmp_dir / "base_data", leaky=False, seed=89)
    labs_root = sandbox_tmp_dir / ".weave_base_defaults"

    # 1. Default `weave init` seals baseline_budget_min=90, baseline_max_evals=6.
    def_res = RUNNER.invoke(
        app,
        [
            "init",
            "--lab-id",
            "base-def",
            "--labs-root",
            str(labs_root),
            "--train",
            str(ds["train"]),
            "--val",
            str(ds["val"]),
            "--json",
        ],
    )
    assert def_res.exit_code == 0, def_res.output
    def_paths = LabPaths.for_lab("base-def", weave_home=labs_root)
    def_pol = CampaignPolicy.model_validate_json(def_paths.policy_path.read_text(encoding="utf-8"))
    assert def_pol.baseline_budget_min == 90
    assert def_pol.baseline_max_evals == 6

    # 2. Custom --baseline-budget-min and --baseline-max-evals persist cleanly.
    cust_res = RUNNER.invoke(
        app,
        [
            "init",
            "--lab-id",
            "base-cust",
            "--labs-root",
            str(labs_root),
            "--train",
            str(ds["train"]),
            "--val",
            str(ds["val"]),
            "--baseline-budget-min",
            "120",
            "--baseline-max-evals",
            "8",
            "--json",
        ],
    )
    assert cust_res.exit_code == 0, cust_res.output
    cust_paths = LabPaths.for_lab("base-cust", weave_home=labs_root)
    cust_pol = CampaignPolicy.model_validate_json(
        cust_paths.policy_path.read_text(encoding="utf-8")
    )
    assert cust_pol.baseline_budget_min == 120
    assert cust_pol.baseline_max_evals == 8

    (cust_paths.worktree_dir / "predict.py").write_text(_PREDICT_GC_SCRIPT, encoding="utf-8")
    subprocess.run(["git", "-C", str(cust_paths.worktree_dir), "add", "predict.py"], check=True)
    subprocess.run(
        [
            "git",
            "-C",
            str(cust_paths.worktree_dir),
            "-c",
            "user.name=Weave",
            "-c",
            "user.email=weave@local",
            "commit",
            "-m",
            "use gc predict",
        ],
        check=True,
    )

    # 3. `weave baseline` inherits policy defaults when omitted and rejects > policy ceiling.
    stub = _StubCliAgent()
    monkeypatch.setattr("weave.lab.engine.get_agent", lambda _name: stub)

    bad_res = RUNNER.invoke(
        app,
        [
            "baseline",
            "--lab-id",
            "base-cust",
            "--labs-root",
            str(labs_root),
            "--agent",
            "freehand_api",
            "--egress-profile",
            "offline",
            "--max-evals",
            "9",
        ],
    )
    assert bad_res.exit_code != 0
    assert "exceeds policy.baseline_max_evals=8" in bad_res.output

    ok_res = RUNNER.invoke(
        app,
        [
            "baseline",
            "--lab-id",
            "base-cust",
            "--labs-root",
            str(labs_root),
            "--agent",
            "freehand_api",
            "--egress-profile",
            "offline",
            "--json",
        ],
    )
    assert ok_res.exit_code == 0, ok_res.output
    ok_payload = json.loads(ok_res.output)
    assert ok_payload["budget_min"] == 120
    assert ok_payload["max_evals"] == 8


def test_cli_doctor_accepts_apptainer_sandbox_sif_when_bwrap_unavailable(
    sandbox_tmp_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`weave doctor` passes on Apptainer-only hosts when WEAVE_SANDBOX_SIF or --sandbox-sif set."""
    import weave.cli.app as cli_app_mod

    app = cli_app_mod.app

    fake_apptainer = sandbox_tmp_dir / "apptainer"
    fake_apptainer.write_text("#!/bin/sh\necho 'apptainer version 1.3.5'\n", encoding="utf-8")
    fake_apptainer.chmod(0o755)
    fake_sif = sandbox_tmp_dir / "weave_sandbox.sif"
    fake_sif.write_bytes(b"SIF_MAGIC\x00")

    def _which_apptainer_only(name: str) -> str | None:
        if name == "bwrap":
            return None
        if name == "apptainer":
            return str(fake_apptainer)
        return None

    monkeypatch.setattr(cli_app_mod.shutil, "which", _which_apptainer_only)
    monkeypatch.delenv("WEAVE_SANDBOX_SIF", raising=False)

    # 1. Without WEAVE_SANDBOX_SIF, neither bwrap nor Apptainer sandbox is ready -> exit 1.
    no_sif = RUNNER.invoke(app, ["doctor", "--json"])
    assert no_sif.exit_code == 1
    no_sif_doc = json.loads(no_sif.output)
    assert no_sif_doc["ok"] is False
    assert no_sif_doc["bwrap"]["available"] is False
    assert no_sif_doc["apptainer"]["available"] is True
    assert no_sif_doc["apptainer"]["sandbox_ready"] is False

    # 2. With WEAVE_SANDBOX_SIF set to a valid file, doctor exits 0 (both JSON and Rich).
    monkeypatch.setenv("WEAVE_SANDBOX_SIF", str(fake_sif))
    with_env = RUNNER.invoke(app, ["doctor", "--json"])
    assert with_env.exit_code == 0, with_env.output
    env_doc = json.loads(with_env.output)
    assert env_doc["ok"] is True
    assert env_doc["apptainer"]["sandbox_ready"] is True
    assert env_doc["apptainer"]["sandbox_sif"] == str(fake_sif)

    rich_res = RUNNER.invoke(app, ["doctor"])
    assert rich_res.exit_code == 0, rich_res.output
    assert "OPTIONAL" in rich_res.output

    # 3. Also succeeds when bwrap exists but user namespaces are blocked + --sandbox-sif flag set.
    monkeypatch.delenv("WEAVE_SANDBOX_SIF", raising=False)
    monkeypatch.setattr(
        cli_app_mod.shutil,
        "which",
        lambda name: "/usr/bin/bwrap" if name == "bwrap" else _which_apptainer_only(name),
    )
    monkeypatch.setattr(
        cli_app_mod,
        "_probe_bwrap_unshare",
        lambda _b: (False, "Operation not permitted"),
    )
    with_flag = RUNNER.invoke(app, ["doctor", "--json", "--sandbox-sif", str(fake_sif)])
    assert with_flag.exit_code == 0, with_flag.output
    flag_doc = json.loads(with_flag.output)
    assert flag_doc["ok"] is True
    assert flag_doc["bwrap"]["unshare_ok"] is False
    assert flag_doc["apptainer"]["sandbox_ready"] is True



