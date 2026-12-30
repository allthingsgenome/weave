"""Full local CPU (`bwrap` + `python -I`) E2E test for v0.2.1 hardening improvements.

Exercises end-to-end through real CLI + Zone 1/2/3 isolation (live SSE lock stress
runs separately in `tests/unit/test_v021_web_sse_lock.py`):
1. Async portfolio with `--coordinator-wake-every 2` + non-blocking concurrent Coordinator
   (verifying mid-wave wakeup while queue keeps slots full AND finishing branches refill
   slots while Coordinator is blocked mid-turn).
2. `weave ensemble` + `weave eval-test --ensemble` running isolated `python -I` `"blend"` mode
   inside `_grade_worker.py` AND exact replay of `best_single_eval_id`.
3. `weave init --teachers ... --teacher-extra-inputs <aug.parquet>` AND `weave distill-label`
   labeling an unlabeled augmented sequence pool (stripping accidental label columns, running
   content-level val/test anti-leakage checks, staging `0o444` unlabeled inputs + teacher
   mean/std + manifest directly in `/lab/data/train/`, training a sandboxed Stage 2 student
   using ONLY `/lab/data/train/` with zero host smuggling, and verifying sealed test accuracy!).
"""

from __future__ import annotations

import json
import os
import stat
import sys
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from weave.agents.base import (
    AgentCapabilities,
    AgentContext,
    EventCallback,
    SessionResult,
)
from weave.agents.prompt import build_runtime_prompt
from weave.cli.app import app
from weave.cli.client import BrokerClient
from weave.lab.db import LabDB
from weave.lab.engine import CampaignEngine, LabDaemon
from weave.lab.ledger import verify_lab_integrity
from weave.paths import LabPaths
from weave.sandbox import BwrapSandbox
from weave.types import IsolationTier, PortfolioSchedule

RUNNER = CliRunner(env={"COLUMNS": "160"})
_BWRAP_AVAILABLE = BwrapSandbox(use_cgroups=False).is_available()

_MOTIF_A = "GATA"
_MOTIF_B = "CACGTG"


def _signals(seq: str) -> tuple[float, float, float]:
    s = seq.upper()
    gc = (s.count("G") + s.count("C")) / max(1, len(s))
    ma = float(s.count(_MOTIF_A) + s.count("TATC"))
    mb = float(s.count(_MOTIF_B))
    return gc, ma, mb


def _make_sequences(rng: np.random.Generator, n: int, length: int = 64) -> list[str]:
    alphabet = np.array(["A", "C", "G", "T"])
    seqs: list[str] = []
    for _ in range(n):
        p_gc = float(rng.uniform(0.25, 0.75))
        probs = [(1.0 - p_gc) / 2.0, p_gc / 2.0, p_gc / 2.0, (1.0 - p_gc) / 2.0]
        chars = list(rng.choice(alphabet, size=length, p=probs))
        for motif in (_MOTIF_A, _MOTIF_B):
            for _ in range(int(rng.integers(0, 3))):
                pos = int(rng.integers(0, length - len(motif)))
                chars[pos : pos + len(motif)] = list(motif)
        seqs.append("".join(chars))
    return seqs


def _write_dataset_with_aug_pool(root: Path, *, seed: int = 2027) -> dict[str, Path]:
    rng = np.random.default_rng(seed)
    root.mkdir(parents=True, exist_ok=True)
    out: dict[str, Path] = {}
    for split, (prefix, n_rows, chrom) in (
        ("train", ("tr", 60, "chr1")),
        ("val", ("va", 120, "chr2")),
        ("test", ("te", 120, "chr3")),
    ):
        seqs = _make_sequences(rng, n_rows)
        ys = [
            4.0 * (gc - 0.5) + 0.85 * ma + 0.95 * mb + float(rng.normal(0.0, 0.12))
            for gc, ma, mb in (_signals(s) for s in seqs)
        ]
        df = pd.DataFrame(
            {
                "row_id": [f"{prefix}_{i:04d}" for i in range(n_rows)],
                "sequence": seqs,
                "feat_id": [f"{prefix}_g_{i // 4:03d}" for i in range(n_rows)],
                "chrom": [chrom] * n_rows,
                "sense": ["+" if i % 2 == 0 else "-" for i in range(n_rows)],
                "target": np.asarray(ys, dtype=np.float64),
            }
        )
        p = root / f"{split}.parquet"
        df.to_parquet(p, index=False)
        out[split] = p

    # Unlabeled EvoAug-style augmented pool (4x larger than train) with an intentional
    # decoy `target` column to verify fail-closed label stripping before Zone 3 inference!
    aug_seqs = _make_sequences(rng, 240)
    aug_df = pd.DataFrame(
        {
            "row_id": [f"aug_{i:04d}" for i in range(len(aug_seqs))],
            "sequence": aug_seqs,
            "target": np.full(len(aug_seqs), -9999.0, dtype=np.float64),
        }
    )
    aug_p = root / "aug_pool.parquet"
    aug_df.to_parquet(aug_p, index=False)
    out["aug"] = aug_p
    return out


def _specialist_scripts(mode: str) -> tuple[str, str]:
    feat_expr = {
        "gc": '[(s.count("G") + s.count("C")) / max(1, len(s)), 1.0]',
        "motif_a": '[float(s.count("GATA") + s.count("TATC")), 1.0]',
        "motif_b": '[float(s.count("CACGTG")), 1.0]',
        "gc_a": (
            '[(s.count("G") + s.count("C")) / max(1, len(s)), '
            'float(s.count("GATA") + s.count("TATC")), 1.0]'
        ),
    }[mode]
    train_py = f"""from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd

def feats(seqs):
    return np.asarray([{feat_expr} for s in (str(x).upper() for x in seqs)], dtype=np.float64)

df = pd.read_parquet("/lab/data/train/train.parquet")
X = feats(df["sequence"].tolist())
w, *_ = np.linalg.lstsq(X, df["target"].to_numpy(dtype=np.float64), rcond=None)
ckpt = Path("checkpoints/{mode}")
ckpt.mkdir(parents=True, exist_ok=True)
(ckpt / "w.json").write_text(json.dumps({{"w": w.tolist()}}) + "\\n", encoding="utf-8")
"""
    predict_py = f"""from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd

def feats(seqs):
    return np.asarray([{feat_expr} for s in (str(x).upper() for x in seqs)], dtype=np.float64)

p = argparse.ArgumentParser()
p.add_argument("--input", type=Path, required=True)
p.add_argument("--checkpoint", type=Path, required=True)
p.add_argument("--output", type=Path, required=True)
args = p.parse_args()
df = pd.read_parquet(args.input)
assert "target" not in df.columns, "Label column leaked into predict input!"
w = np.asarray(json.loads((args.checkpoint / "w.json").read_text())["w"], dtype=np.float64)
preds = feats(df["sequence"].tolist()) @ w
args.output.parent.mkdir(parents=True, exist_ok=True)
pd.DataFrame({{"row_id": df["row_id"].tolist(), "target": preds}}).to_parquet(
    args.output, index=False
)
"""
    return train_py, predict_py


_AUG_STUDENT_TRAIN = """from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd

def feats(seqs):
    rows = []
    for raw in seqs:
        s = str(raw).upper()
        rows.append([
            (s.count("G") + s.count("C")) / max(1, len(s)),
            float(s.count("GATA") + s.count("TATC")),
            float(s.count("CACGTG")),
            1.0,
        ])
    return np.asarray(rows, dtype=np.float64)

train_dir = Path("/lab/data/train")
tr_df = pd.read_parquet(train_dir / "train.parquet")
t_df = pd.read_parquet(train_dir / "teacher_targets.parquet")
aug_t_df = pd.read_parquet(train_dir / "teacher_aug_targets.parquet")
aug_seq_df = pd.read_parquet(train_dir / "teacher_aug_targets_inputs.parquet")
assert "target" not in aug_seq_df.columns, "Decoy target column leaked into staged aug inputs!"

# Verify read-only 0o444 enforcement inside Zone 3 bwrap for targets, inputs, and manifest
for p in (
    train_dir / "teacher_aug_targets.parquet",
    train_dir / "teacher_aug_targets_inputs.parquet",
    train_dir / "teacher_aug_targets_manifest.json",
):
    assert p.is_file(), f"Missing {p}"
    try:
        p.write_text("tamper", encoding="utf-8")
    except OSError:
        pass
    else:
        raise AssertionError(f"Expected read-only file: {p}")

m_tr = tr_df.merge(t_df, on="row_id", how="inner")
m_aug = aug_seq_df.merge(aug_t_df, on="row_id", how="inner")
assert len(m_aug) == 240

X = np.vstack([feats(m_tr["sequence"].tolist()), feats(m_aug["sequence"].tolist())])
y = np.concatenate([
    0.5 * m_tr["target"].to_numpy(dtype=np.float64)
    + 0.5 * m_tr["target__teacher_mean"].to_numpy(dtype=np.float64),
    m_aug["target__teacher_mean"].to_numpy(dtype=np.float64),
])
std = np.concatenate([
    m_tr["target__teacher_std"].to_numpy(dtype=np.float64),
    m_aug["target__teacher_std"].to_numpy(dtype=np.float64),
])
sw = np.sqrt(1.0 / (1.0 + np.maximum(0.0, std)))[:, None]
w, *_ = np.linalg.lstsq(X * sw, y * sw[:, 0], rcond=None)
ckpt = Path("checkpoints/aug_student")
ckpt.mkdir(parents=True, exist_ok=True)
(ckpt / "w.json").write_text(
    json.dumps({"w": w.tolist(), "n_total_rows": int(len(X))}) + "\\n", encoding="utf-8"
)
"""

_AUG_STUDENT_PREDICT = """from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd

def feats(seqs):
    rows = []
    for raw in seqs:
        s = str(raw).upper()
        rows.append([
            (s.count("G") + s.count("C")) / max(1, len(s)),
            float(s.count("GATA") + s.count("TATC")),
            float(s.count("CACGTG")),
            1.0,
        ])
    return np.asarray(rows, dtype=np.float64)

p = argparse.ArgumentParser()
p.add_argument("--input", type=Path, required=True)
p.add_argument("--checkpoint", type=Path, required=True)
p.add_argument("--output", type=Path, required=True)
args = p.parse_args()
df = pd.read_parquet(args.input)
w = np.asarray(json.loads((args.checkpoint / "w.json").read_text())["w"], dtype=np.float64)
preds = feats(df["sequence"].tolist()) @ w
args.output.parent.mkdir(parents=True, exist_ok=True)
pd.DataFrame({"row_id": df["row_id"].tolist(), "target": preds}).to_parquet(
    args.output, index=False
)
"""


@dataclass
class _FnAdapter:
    name: str
    handler: Any
    capabilities: AgentCapabilities = field(
        default_factory=lambda: AgentCapabilities(
            editable_transcript=False,
            default_session_mode="episodic",
            isolation_tier=IsolationTier.TIER_A_STRICT,
        )
    )
    calls: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def run_session(
        self,
        ctx: AgentContext,
        *,
        on_event: EventCallback | None = None,
    ) -> SessionResult:
        with self._lock:
            self.calls += 1
            n = self.calls
        return self.handler(ctx, n, on_event)


def _ok(ctx: AgentContext, name: str) -> SessionResult:
    return SessionResult(
        adapter_name=name,
        isolation_tier=IsolationTier.TIER_A_STRICT,
        session_mode=ctx.session_mode,
        status="completed",
        turns=1,
    )


@pytest.mark.skipif(not _BWRAP_AVAILABLE, reason="bwrap sandbox unavailable")
def test_v021_hardening_full_local_cpu_e2e(sandbox_tmp_dir: Path) -> None:
    """E2E local CPU test of non-blocking async coord, python -I blend, & aug distill."""
    data = _write_dataset_with_aug_pool(sandbox_tmp_dir / "data", seed=2027)
    labs_root = sandbox_tmp_dir / ".weave"

    # ------------------------------------------------------------------
    # 1. `weave init` with `--portfolio-schedule async --coordinator-wake-every 2`
    # ------------------------------------------------------------------
    init1 = RUNNER.invoke(
        app,
        [
            "init",
            "--lab-id",
            "v021-stage1",
            "--train",
            str(data["train"]),
            "--val",
            str(data["val"]),
            "--test",
            str(data["test"]),
            "--labs-root",
            str(labs_root),
            "--branches",
            "4",
            "--max-parallel-branches",
            "2",
            "--portfolio-schedule",
            "async",
            "--coordinator-wake-every",
            "2",
            "--skip-shared-eda",
            "--max-val-evals",
            "10",
            "--egress-profile",
            "offline",
            "--json",
        ],
    )
    assert init1.exit_code == 0, init1.output
    p1 = json.loads(init1.output)["policy"]
    assert p1["portfolio_schedule"] == PortfolioSchedule.ASYNC.value
    assert p1["coordinator_wake_every"] == 2

    stage1_paths = LabPaths.for_lab("v021-stage1", weave_home=labs_root)

    # ------------------------------------------------------------------
    # 2. Async portfolio proving mid-wave wakeup (wake_every=2) while 4 branches queued
    #    AND non-blocking Coordinator (4th branch runs while Coordinator is blocked mid-turn!)
    # ------------------------------------------------------------------
    coord_midwave_entered = threading.Event()
    b4_completed_during_coord = threading.Event()
    coord_wake_count = 0
    started_branches = 0
    branch_scores: dict[str, float] = {}
    lock = threading.Lock()

    def _coord(ctx: AgentContext, call_num: int, on_event: EventCallback | None) -> SessionResult:
        nonlocal coord_wake_count
        _ = on_event
        assert ctx.broker_sock is not None and ctx.broker_token is not None
        client = BrokerClient(ctx.broker_sock, ctx.broker_token, timeout_s=120.0)
        with lock:
            coord_wake_count += 1
        if call_num == 1:
            for bid, mode in (
                ("b_gc", "gc"),
                ("b_ma", "motif_a"),
                ("b_mb", "motif_b"),
                ("b_gca", "gc_a"),
            ):
                client.call(
                    "portfolio",
                    {
                        "action": "create_branch",
                        "branch_id": bid,
                        "display_name": f"Branch {mode}",
                        "architecture_family": mode,
                        "hypothesis": f"Specialist {mode}",
                        "budget_cap": 0.0,
                        "eval_cap": 1,
                    },
                )
        elif call_num == 2:
            # Mid-wave wakeup fired right after 2 completions even though b_mb & b_gca queued!
            # Hold Coordinator mid-turn until b_gca proves non-blocking execution!
            coord_midwave_entered.set()
            b4_completed_during_coord.wait(timeout=45.0)
        return _ok(ctx, "coord")

    mode_by_branch = {
        "b_gc": "gc",
        "b_ma": "motif_a",
        "b_mb": "motif_b",
        "b_gca": "gc_a",
    }

    def _branch(ctx: AgentContext, _n: int, _ev: EventCallback | None) -> SessionResult:
        nonlocal started_branches
        assert ctx.branch_id is not None
        assert ctx.broker_sock is not None and ctx.broker_token is not None
        bid = ctx.branch_id
        with lock:
            started_branches += 1
            is_fourth = started_branches == 4
        if is_fourth:
            # Wait until Coordinator is actively blocked mid-turn to prove this branch's
            # real bwrap exec + eval runs concurrently while Coordinator is in flight!
            assert coord_midwave_entered.wait(timeout=15.0), (
                "Mid-wave Coordinator did not wake before 4th branch started"
            )
        mode = mode_by_branch[bid]
        train_py, predict_py = _specialist_scripts(mode)
        (ctx.worktree_dir / "train.py").write_text(train_py, encoding="utf-8")
        (ctx.worktree_dir / "predict.py").write_text(predict_py, encoding="utf-8")

        client = BrokerClient(ctx.broker_sock, ctx.broker_token, timeout_s=180.0)
        ex = client.call(
            "exec",
            {"action": "run", "cmd": f"{sys.executable} train.py", "backend": "local"},
        )
        assert ex.get("returncode") == 0, ex
        rec = client.call(
            "eval",
            {
                "checkpoint": f"checkpoints/{mode}",
                "predict_cmd": (
                    f"{sys.executable} predict.py "
                    "--input {input} --checkpoint {checkpoint} --output {output}"
                ),
                "backend": "local",
                "notes": mode,
            },
        )
        client.call(
            "decide",
            {"action": "keep", "rationale": f"keep {mode}", "eval_id": int(rec["eval_id"])},
        )
        with lock:
            branch_scores[bid] = float(rec["primary_score"])
        if is_fourth:
            b4_completed_during_coord.set()
        return _ok(ctx, f"branch-{bid}")

    daemon1 = LabDaemon(stage1_paths, sandbox=BwrapSandbox(use_cgroups=False))
    engine1 = CampaignEngine(daemon1)
    summary1 = engine1.run_research(
        "scripted",
        branch_adapter_factory=lambda bid: _FnAdapter(name=f"branch-{bid}", handler=_branch),
        coordinator_adapter=_FnAdapter(name="coord", handler=_coord),
    )
    assert summary1.stop_reason != "error", summary1.error
    assert coord_midwave_entered.is_set(), "Mid-wave coordinator wakeup (wake_every=2) never fired"
    assert b4_completed_during_coord.is_set(), (
        "4th branch did not run concurrently with Coordinator"
    )
    assert set(branch_scores) == {"b_gc", "b_ma", "b_mb", "b_gca"}
    pol_int, integrity = verify_lab_integrity(stage1_paths)
    assert pol_int is not None
    assert integrity["policy_ok"] is True, integrity
    assert integrity["ledger_ok"] is True, integrity

    # ------------------------------------------------------------------
    # 3. `weave ensemble` + `weave eval-test --ensemble latest` (real `python -I` blend!)
    # ------------------------------------------------------------------
    ens_res = RUNNER.invoke(
        app,
        [
            "ensemble",
            "--lab-id",
            "v021-stage1",
            "--labs-root",
            str(labs_root),
            "--method",
            "caruana",
            "--max-members",
            "4",
            "--json",
        ],
    )
    assert ens_res.exit_code == 0, ens_res.output
    ens_spec = json.loads(ens_res.output)
    assert ens_spec["val_cv_score"] > ens_spec["best_single_val_score"] + 0.05

    sealed_res = RUNNER.invoke(
        app,
        [
            "eval-test",
            "--lab-id",
            "v021-stage1",
            "--labs-root",
            str(labs_root),
            "--ensemble",
            "latest",
            "--json",
        ],
    )
    assert sealed_res.exit_code == 0, sealed_res.output
    sealed = json.loads(sealed_res.output)
    td = sealed["delta_vs_best_single"]["heldout_test"]
    assert td["ensemble_score"] > 0.94
    assert td["delta"] > 0.05

    # ------------------------------------------------------------------
    # 4. `weave init --teachers ... --teacher-extra-inputs` + standalone `weave distill-label`
    # ------------------------------------------------------------------
    init2 = RUNNER.invoke(
        app,
        [
            "init",
            "--lab-id",
            "v021-stage2",
            "--train",
            str(data["train"]),
            "--val",
            str(data["val"]),
            "--test",
            str(data["test"]),
            "--labs-root",
            str(labs_root),
            "--teachers",
            "v021-stage1",
            "--teacher-extra-inputs",
            str(data["aug"]),
            "--egress-profile",
            "offline",
            "--json",
        ],
    )
    assert init2.exit_code == 0, init2.output
    init2_data = json.loads(init2.output)
    assert init2_data["teacher_manifest"]["n_rows"] == 60
    assert init2_data["teacher_aug_manifest"]["n_rows"] == 240
    assert init2_data["teacher_aug_manifest"]["targets_file"] == "teacher_aug_targets.parquet"
    assert (
        init2_data["teacher_aug_manifest"]["inputs_file"]
        == "teacher_aug_targets_inputs.parquet"
    )
    assert len(init2_data["teacher_aug_manifest"]["inputs_sha256"]) == 64

    stage2_paths = LabPaths.for_lab("v021-stage2", weave_home=labs_root)
    aug_pq = stage2_paths.lab_home / "public" / "teacher_aug_targets.parquet"
    aug_in_pq = stage2_paths.lab_home / "public" / "teacher_aug_targets_inputs.parquet"
    aug_mf = stage2_paths.lab_home / "public" / "teacher_aug_targets_manifest.json"
    assert stat.S_IMODE(os.lstat(aug_pq).st_mode) == 0o444
    assert stat.S_IMODE(os.lstat(aug_in_pq).st_mode) == 0o444
    assert stat.S_IMODE(os.lstat(aug_mf).st_mode) == 0o444
    assert "target" not in pd.read_parquet(aug_in_pq).columns
    aug_targets_df = pd.read_parquet(aug_pq)
    # Verify decoy `-9999` label was stripped (teacher mean is finite around [-2, 6], NOT -9999!)
    assert float(aug_targets_df["target__teacher_mean"].min()) > -10.0
    assert float(aug_targets_df["target__teacher_std"].mean()) > 0.05

    # Also test standalone CLI `weave distill-label --out <dir>`
    standalone_out = sandbox_tmp_dir / "standalone_aug"
    dl_res = RUNNER.invoke(
        app,
        [
            "distill-label",
            "--teachers",
            "v021-stage1",
            "--inputs",
            str(data["aug"]),
            "--out",
            str(standalone_out),
            "--labs-root",
            str(labs_root),
            "--output-prefix",
            "custom_aug",
            "--json",
        ],
    )
    assert dl_res.exit_code == 0, dl_res.output
    dl_manifest = json.loads(dl_res.output)
    assert dl_manifest["targets_file"] == "custom_aug.parquet"
    assert dl_manifest["inputs_file"] == "custom_aug_inputs.parquet"
    assert (standalone_out / "custom_aug.parquet").is_file()
    assert (standalone_out / "custom_aug_inputs.parquet").is_file()
    assert (standalone_out / "custom_aug_manifest.json").is_file()

    # Also test target-lab CLI `weave distill-label --lab-id` + multi-prefix & ledger integrity
    dl_lab_res = RUNNER.invoke(
        app,
        [
            "distill-label",
            "--teachers",
            "v021-stage1",
            "--inputs",
            str(data["aug"]),
            "--lab-id",
            "v021-stage2",
            "--labs-root",
            str(labs_root),
            "--output-prefix",
            "extra_pool",
            "--json",
        ],
    )
    assert dl_lab_res.exit_code == 0, dl_lab_res.output
    dl_lab_mf = json.loads(dl_lab_res.output)
    assert dl_lab_mf["targets_file"] == "extra_pool.parquet"
    assert dl_lab_mf["inputs_file"] == "extra_pool_inputs.parquet"
    assert (
        stat.S_IMODE(
            os.lstat(stage2_paths.lab_home / "public" / "extra_pool.parquet").st_mode
        )
        == 0o444
    )
    assert (
        stat.S_IMODE(
            os.lstat(stage2_paths.lab_home / "public" / "extra_pool_inputs.parquet").st_mode
        )
        == 0o444
    )
    db2 = LabDB(stage2_paths.db_path)
    try:
        saved_pools = db2.get_meta("teacher_aug_manifests")
    finally:
        db2.close()
    assert isinstance(saved_pools, list) and len(saved_pools) == 2
    assert {p["targets_file"] for p in saved_pools} == {
        "teacher_aug_targets.parquet",
        "extra_pool.parquet",
    }
    meta2 = json.loads(
        (stage2_paths.lab_home / "public" / "dataset_meta.json").read_text(encoding="utf-8")
    )
    assert len(meta2["teacher_aug_pools"]) == 2
    ledger_lines = [
        json.loads(line)
        for line in stage2_paths.ledger_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert any(
        entry.get("payload", {}).get("event") == "augmented_teacher_targets_staged"
        and entry.get("payload", {}).get("output_prefix") == "extra_pool"
        for entry in ledger_lines
    )
    pol2, int2 = verify_lab_integrity(stage2_paths)
    assert pol2 is not None
    assert int2["policy_ok"] is True, int2
    assert int2["ledger_ok"] is True, int2

    # Train compact Stage 2 student using ONLY mounted `/lab/data/train/` (zero host smuggling!)
    student_eval_id: int | None = None

    def _student(ctx: AgentContext, _n: int, _ev: EventCallback | None) -> SessionResult:
        nonlocal student_eval_id
        assert ctx.broker_sock is not None and ctx.broker_token is not None
        prompt_text = build_runtime_prompt(ctx, use_host_paths=False)
        assert len(prompt_text.split()) <= 220
        assert "/lab/data/train/" in prompt_text and "_manifest.json" in prompt_text
        (ctx.worktree_dir / "train.py").write_text(_AUG_STUDENT_TRAIN, encoding="utf-8")
        (ctx.worktree_dir / "predict.py").write_text(_AUG_STUDENT_PREDICT, encoding="utf-8")
        client = BrokerClient(ctx.broker_sock, ctx.broker_token, timeout_s=180.0)
        ex = client.call(
            "exec", {"action": "run", "cmd": f"{sys.executable} train.py", "backend": "local"}
        )
        assert ex.get("returncode") == 0, ex
        rec = client.call(
            "eval",
            {
                "checkpoint": "checkpoints/aug_student",
                "predict_cmd": (
                    f"{sys.executable} predict.py "
                    "--input {input} --checkpoint {checkpoint} --output {output}"
                ),
                "backend": "local",
                "notes": "Stage 2 student trained on train + 4x teacher-labeled aug pool",
            },
        )
        client.call(
            "decide",
            {"action": "keep", "rationale": "keep aug student", "eval_id": int(rec["eval_id"])},
        )
        student_eval_id = int(rec["eval_id"])
        return _ok(ctx, "student")

    daemon2 = LabDaemon(stage2_paths, sandbox=BwrapSandbox(use_cgroups=False))
    engine2 = CampaignEngine(daemon2)
    summary2 = engine2.run_research(
        "student",
        max_episodes=1,
        adapter=_FnAdapter(name="student", handler=_student),
    )
    assert summary2.stop_reason != "error", summary2.error
    assert student_eval_id is not None

    st_test_res = RUNNER.invoke(
        app,
        [
            "eval-test",
            "--lab-id",
            "v021-stage2",
            "--labs-root",
            str(labs_root),
            "--eval-id",
            str(student_eval_id),
            "--json",
        ],
    )
    assert st_test_res.exit_code == 0, st_test_res.output
    st_suite = json.loads(st_test_res.output)["suites"]["heldout_test"]
    st_score = float(
        st_suite["primary_score"]
        if st_suite.get("primary_score") is not None
        else st_suite["overall_pearson_r"]
    )
    assert st_score > 0.94
    assert st_score > float(td["best_single_score"]) + 0.05

    print(
        "\n[v0.2.1 HARDENING LOCAL CPU E2E SUMMARY]\n"
        f"  Stage 1 async (wake_every=2, non-blocking coord) val: {branch_scores}\n"
        f"  Stage 1 Caruana OOF-CV val: {ens_spec['val_cv_score']:.5f} "
        f"(gain={ens_spec['val_gain_over_best_single']:+.5f})\n"
        f"  Stage 1 sealed test ensemble (python -I blend): {td['ensemble_score']:.5f} "
        f"(best single={td['best_single_score']:.5f}, delta={td['delta']:+.5f})\n"
        f"  Stage 2 augmented-pool distilled student sealed test: {st_score:.5f} "
        f"(60 train + 240 aug teacher rows; "
        f"delta vs best single={st_score - td['best_single_score']:+.5f})\n"
    )
