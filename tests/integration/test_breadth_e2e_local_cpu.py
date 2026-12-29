"""End-to-end local CPU (`bwrap`) integration tests covering all 5 FreeHand-safe breadth additions.

Validates:
1. First-class OOF-CV diversity ensembling (`weave ensemble`) & sealed replay
   (`weave eval-test --ensemble`).
2. Stage 2 Teacher -> Student distillation (`weave init --teachers ...`) inside Zone 3
   strictly on label-stripped public train, with read-only `0o444` teacher mean + std.
3. Multi-parent crossover forks (`weave portfolio create-branch --parents / --secondary-parents`)
   mounted read-only at `/lab/parents/<id>/` from immutable Zone 1 git objects.
4. Asynchronous continuous slot-filling portfolio scheduling (`--portfolio-schedule async`)
   filling freed slots immediately while slow siblings remain in flight.
5. Opt-in local prior architecture catalog (`weave catalog publish|list|inspect|remove` +
   `weave init --catalog-priors auto`) staged read-only at `/lab/priors/`.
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
    build_zone2_mounts,
)
from weave.cli.app import app
from weave.cli.client import BrokerClient
from weave.lab.db import LabDB
from weave.lab.engine import CampaignEngine, LabDaemon
from weave.lab.ledger import verify_lab_integrity
from weave.paths import LabPaths
from weave.sandbox import BwrapSandbox, SandboxSpec
from weave.types import IsolationTier, PortfolioSchedule

RUNNER = CliRunner(env={"COLUMNS": "160"})
_BWRAP_AVAILABLE = BwrapSandbox(use_cgroups=False).is_available()

# ---------------------------------------------------------------------------
# Synthetic 3-signal biological sequence-to-function dataset
# ---------------------------------------------------------------------------

_MOTIF_A = "GATA"
_MOTIF_B = "CACGTG"


def _compute_signals(seq: str) -> tuple[float, float, float]:
    s = seq.upper()
    gc = (s.count("G") + s.count("C")) / max(1, len(s))
    motif_a = float(s.count(_MOTIF_A) + s.count("TATC"))
    motif_b = float(s.count(_MOTIF_B))
    return gc, motif_a, motif_b


def _make_three_signal_sequences(rng: np.random.Generator, n: int, length: int = 64) -> list[str]:
    alphabet = np.array(["A", "C", "G", "T"])
    seqs: list[str] = []
    for _ in range(n):
        # Vary base GC probability across sequences so GC has strong variance.
        p_gc = float(rng.uniform(0.25, 0.75))
        probs = [(1.0 - p_gc) / 2.0, p_gc / 2.0, p_gc / 2.0, (1.0 - p_gc) / 2.0]
        chars = list(rng.choice(alphabet, size=length, p=probs))
        # Independently implant 0..2 copies of motif A and 0..2 copies of motif B.
        n_a = int(rng.integers(0, 3))
        n_b = int(rng.integers(0, 3))
        for _ in range(n_a):
            pos = int(rng.integers(0, length - len(_MOTIF_A)))
            chars[pos : pos + len(_MOTIF_A)] = list(_MOTIF_A)
        for _ in range(n_b):
            pos = int(rng.integers(0, length - len(_MOTIF_B)))
            chars[pos : pos + len(_MOTIF_B)] = list(_MOTIF_B)
        seqs.append("".join(chars))
    return seqs


def _write_three_signal_dataset(root: Path, *, seed: int = 2026) -> dict[str, Path]:
    rng = np.random.default_rng(seed)
    root.mkdir(parents=True, exist_ok=True)
    splits: dict[str, tuple[str, int, str]] = {
        "train": ("tr", 180, "chr1"),
        "val": ("va", 120, "chr2"),
        "test": ("te", 120, "chr3"),
    }
    out_paths: dict[str, Path] = {}
    for split_name, (prefix, n_rows, chrom) in splits.items():
        seqs = _make_three_signal_sequences(rng, n_rows, length=64)
        targets: list[float] = []
        for s in seqs:
            gc, ma, mb = _compute_signals(s)
            y = 4.0 * (gc - 0.5) + 0.85 * ma + 0.95 * mb + float(rng.normal(0.0, 0.08))
            targets.append(y)
        df = pd.DataFrame(
            {
                "row_id": [f"{prefix}_{i:04d}" for i in range(n_rows)],
                "sequence": seqs,
                "feat_id": [f"{prefix}_grp_{i // 4:03d}" for i in range(n_rows)],
                "chrom": [chrom] * n_rows,
                "sense": ["+" if i % 2 == 0 else "-" for i in range(n_rows)],
                "target": np.asarray(targets, dtype=np.float64),
            }
        )
        p = root / f"{split_name}.parquet"
        df.to_parquet(p, index=False)
        out_paths[split_name] = p
    return out_paths


# ---------------------------------------------------------------------------
# Specialist & crossover model templates (pure NumPy/Pandas CPU models)
# ---------------------------------------------------------------------------

_FEATURE_LIB_GC = """from __future__ import annotations

import numpy as np


def extract_gc_features(seqs: list[str]) -> np.ndarray:
    vals = [(str(s).upper().count("G") + str(s).upper().count("C")) / max(1, len(s)) for s in seqs]
    return np.asarray(vals, dtype=np.float64).reshape(-1, 1)
"""

_FEATURE_LIB_MOTIF_A = """from __future__ import annotations

import numpy as np


def extract_motif_a_features(seqs: list[str]) -> np.ndarray:
    vals = [float(str(s).upper().count("GATA") + str(s).upper().count("TATC")) for s in seqs]
    return np.asarray(vals, dtype=np.float64).reshape(-1, 1)
"""

_FEATURE_LIB_MOTIF_B = """from __future__ import annotations

import numpy as np


def extract_motif_b_features(seqs: list[str]) -> np.ndarray:
    vals = [float(str(s).upper().count("CACGTG")) for s in seqs]
    return np.asarray(vals, dtype=np.float64).reshape(-1, 1)
"""


def _make_specialist_scripts(feature_fn: str, mode: str) -> tuple[str, str]:
    train_script = f"""from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from feature_lib import {feature_fn} as extract_features


def main() -> None:
    df = pd.read_parquet("/lab/data/train/train.parquet")
    X = extract_features(df["sequence"].tolist())
    X_aug = np.hstack([X, np.ones((X.shape[0], 1), dtype=np.float64)])
    y = df["target"].to_numpy(dtype=np.float64)
    w, *_ = np.linalg.lstsq(X_aug, y, rcond=None)
    ckpt = Path("checkpoints/{mode}")
    ckpt.mkdir(parents=True, exist_ok=True)
    (ckpt / "weights.json").write_text(
        json.dumps({{"mode": "{mode}", "weights": w.tolist()}}, indent=2) + "\\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
"""

    predict_script = f"""from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from feature_lib import {feature_fn} as extract_features


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    df = pd.read_parquet(args.input)
    cfg = json.loads((args.checkpoint / "weights.json").read_text(encoding="utf-8"))
    w = np.asarray(cfg["weights"], dtype=np.float64)
    X = extract_features(df["sequence"].tolist())
    X_aug = np.hstack([X, np.ones((X.shape[0], 1), dtype=np.float64)])
    preds = X_aug @ w
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({{"row_id": df["row_id"].tolist(), "target": preds}}).to_parquet(
        args.output, index=False
    )


if __name__ == "__main__":
    main()
"""
    return train_script, predict_script


_HYBRID_CROSSOVER_TRAIN = """from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

from feature_lib import extract_gc_features


def _load_secondary_parent_fn():
    parent_file = Path("/lab/parents/motif_a_branch/feature_lib.py")
    assert parent_file.is_file(), f"Missing mounted secondary parent code: {parent_file}"
    # Verify secondary parent mount is strictly read-only inside sandbox
    try:
        (parent_file.parent / "forbidden_write.txt").write_text("oops", encoding="utf-8")
    except OSError:
        pass
    else:
        raise AssertionError("Secondary parent mount was unexpectedly writable!")
    spec = importlib.util.spec_from_file_location("parent_motif_a", parent_file)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.extract_motif_a_features


def main() -> None:
    extract_motif_a_features = _load_secondary_parent_fn()
    df = pd.read_parquet("/lab/data/train/train.parquet")
    seqs = df["sequence"].tolist()
    X = np.hstack([extract_gc_features(seqs), extract_motif_a_features(seqs)])
    X_aug = np.hstack([X, np.ones((X.shape[0], 1), dtype=np.float64)])
    y = df["target"].to_numpy(dtype=np.float64)
    w, *_ = np.linalg.lstsq(X_aug, y, rcond=None)
    ckpt = Path("checkpoints/hybrid_xover")
    ckpt.mkdir(parents=True, exist_ok=True)
    (ckpt / "weights.json").write_text(
        json.dumps({"mode": "hybrid_gc_motif_a", "weights": w.tolist()}, indent=2) + "\\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
"""

_HYBRID_CROSSOVER_PREDICT = """from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from feature_lib import extract_gc_features


def extract_motif_a_features(seqs: list[str]) -> np.ndarray:
    vals = [float(str(s).upper().count("GATA") + str(s).upper().count("TATC")) for s in seqs]
    return np.asarray(vals, dtype=np.float64).reshape(-1, 1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    df = pd.read_parquet(args.input)
    cfg = json.loads((args.checkpoint / "weights.json").read_text(encoding="utf-8"))
    w = np.asarray(cfg["weights"], dtype=np.float64)
    seqs = df["sequence"].tolist()
    X = np.hstack([extract_gc_features(seqs), extract_motif_a_features(seqs)])
    X_aug = np.hstack([X, np.ones((X.shape[0], 1), dtype=np.float64)])
    preds = X_aug @ w
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"row_id": df["row_id"].tolist(), "target": preds}).to_parquet(
        args.output, index=False
    )


if __name__ == "__main__":
    main()
"""

_STUDENT_DISTILL_TRAIN = """from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


def extract_all_features(seqs: list[str]) -> np.ndarray:
    rows = []
    for seq in seqs:
        s = str(seq).upper()
        gc = (s.count("G") + s.count("C")) / max(1, len(s))
        ma = float(s.count("GATA") + s.count("TATC"))
        mb = float(s.count("CACGTG"))
        rows.append([gc, ma, mb, 1.0])
    return np.asarray(rows, dtype=np.float64)


def main() -> None:
    train_dir = Path("/lab/data/train")
    priors_idx = Path("/lab/priors/INDEX.md")
    manifest_p = train_dir / "teacher_manifest.json"
    teacher_p = train_dir / "teacher_targets.parquet"

    assert priors_idx.is_file(), "Missing mounted /lab/priors/INDEX.md"
    assert manifest_p.is_file(), "Missing mounted /lab/data/train/teacher_manifest.json"
    assert teacher_p.is_file(), "Missing mounted /lab/data/train/teacher_targets.parquet"

    # Verify both /lab/priors and /lab/data/train are strictly read-only inside sandbox
    for ro_target in (priors_idx.parent / "ro_probe.txt", train_dir / "ro_probe.txt"):
        try:
            ro_target.write_text("forbidden", encoding="utf-8")
        except OSError:
            pass
        else:
            raise AssertionError(f"Expected read-only mount at {ro_target}")

    train_df = pd.read_parquet(train_dir / "train.parquet")
    teacher_df = pd.read_parquet(teacher_p)
    merged = train_df.merge(teacher_df, on="row_id", how="inner")
    assert len(merged) == len(train_df), "Teacher targets row count mismatch"

    X = extract_all_features(merged["sequence"].tolist())
    y_true = merged["target"].to_numpy(dtype=np.float64)
    y_teacher = merged["target__teacher_mean"].to_numpy(dtype=np.float64)
    y_std = merged["target__teacher_std"].to_numpy(dtype=np.float64)

    # Blend hard ground-truth labels with teacher soft targets, down-weighting high uncertainty
    y_blend = 0.5 * y_true + 0.5 * y_teacher
    sample_w = 1.0 / (1.0 + np.maximum(0.0, y_std))
    sw = np.sqrt(sample_w)[:, None]
    w, *_ = np.linalg.lstsq(X * sw, y_blend * sw[:, 0], rcond=None)

    ckpt = Path("checkpoints/student")
    ckpt.mkdir(parents=True, exist_ok=True)
    (ckpt / "weights.json").write_text(
        json.dumps({"weights": w.tolist(), "n_rows": int(len(merged))}, indent=2) + "\\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
"""

_STUDENT_DISTILL_PREDICT = """from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def extract_all_features(seqs: list[str]) -> np.ndarray:
    rows = []
    for seq in seqs:
        s = str(seq).upper()
        gc = (s.count("G") + s.count("C")) / max(1, len(s))
        ma = float(s.count("GATA") + s.count("TATC"))
        mb = float(s.count("CACGTG"))
        rows.append([gc, ma, mb, 1.0])
    return np.asarray(rows, dtype=np.float64)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    df = pd.read_parquet(args.input)
    cfg = json.loads((args.checkpoint / "weights.json").read_text(encoding="utf-8"))
    w = np.asarray(cfg["weights"], dtype=np.float64)
    preds = extract_all_features(df["sequence"].tolist()) @ w
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"row_id": df["row_id"].tolist(), "target": preds}).to_parquet(
        args.output, index=False
    )


if __name__ == "__main__":
    main()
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
            call_num = self.calls
        return self.handler(ctx, call_num, on_event)


def _ok_result(ctx: AgentContext, adapter_name: str) -> SessionResult:
    return SessionResult(
        adapter_name=adapter_name,
        isolation_tier=IsolationTier.TIER_A_STRICT,
        session_mode=ctx.session_mode,
        status="completed",
        turns=1,
    )


def _exec_and_eval_in_branch(
    ctx: AgentContext,
    *,
    checkpoint_rel: str,
    rationale: str,
) -> dict[str, Any]:
    assert ctx.broker_sock is not None and ctx.broker_token is not None
    client = BrokerClient(ctx.broker_sock, ctx.broker_token, timeout_s=180.0)
    exec_res = client.call(
        "exec",
        {
            "action": "run",
            "cmd": f"{sys.executable} train.py",
            "backend": "local",
        },
    )
    assert exec_res.get("returncode") == 0, f"train.py failed: {exec_res}"
    receipt = client.call(
        "eval",
        {
            "checkpoint": checkpoint_rel,
            "predict_cmd": (
                f"{sys.executable} predict.py "
                "--input {{input}} --checkpoint {{checkpoint}} --output {{output}}"
            ),
            "backend": "local",
            "notes": rationale,
        },
    )
    client.call(
        "decide",
        {
            "action": "keep",
            "rationale": rationale,
            "eval_id": int(receipt["eval_id"]),
        },
    )
    return receipt


@pytest.mark.skipif(not _BWRAP_AVAILABLE, reason="bwrap sandbox unavailable")
def test_breadth_all_five_additions_full_local_cpu_pipeline(sandbox_tmp_dir: Path) -> None:
    """Full local CPU `bwrap` pipeline exercising all 5 FreeHand-safe breadth additions."""
    data = _write_three_signal_dataset(sandbox_tmp_dir / "data", seed=2026)
    labs_root = sandbox_tmp_dir / ".weave"

    # ------------------------------------------------------------------
    # 1. `weave init` with `--portfolio-schedule async` (Addition 4)
    # ------------------------------------------------------------------
    init_res = RUNNER.invoke(
        app,
        [
            "init",
            "--lab-id",
            "stage1-async",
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
            "--skip-shared-eda",
            "--max-val-evals",
            "12",
            "--egress-profile",
            "offline",
            "--json",
        ],
    )
    assert init_res.exit_code == 0, init_res.output
    init_payload = json.loads(init_res.output)
    assert init_payload["policy"]["portfolio_schedule"] == PortfolioSchedule.ASYNC.value

    stage1_paths = LabPaths.for_lab("stage1-async", weave_home=labs_root)

    # ------------------------------------------------------------------
    # 2. Async continuous slot-filling + Multi-parent crossover (Additions 3 & 4)
    # ------------------------------------------------------------------
    motif_a_started = threading.Event()
    motif_b_started_while_a_running = threading.Event()
    motif_a_still_active = False
    state_lock = threading.Lock()
    observed_async_overlap = False
    hybrid_zone2_ro_verified = False
    branch_scores: dict[str, float] = {}
    branch_eval_ids: dict[str, int] = {}

    def _coord_handler(
        ctx: AgentContext, call_num: int, on_event: EventCallback | None
    ) -> SessionResult:
        _ = on_event
        assert ctx.broker_sock is not None and ctx.broker_token is not None
        client = BrokerClient(ctx.broker_sock, ctx.broker_token, timeout_s=120.0)
        if call_num == 1:
            assert ctx.system_prompt_override is not None
            assert "async" in ctx.system_prompt_override.lower()
            assert "--secondary-parents" in ctx.system_prompt_override
            for bid, name, fam in (
                ("gc_branch", "GC Specialist", "gc_linear"),
                ("motif_a_branch", "Motif-A Specialist", "motif_a_linear"),
                ("motif_b_branch", "Motif-B Specialist", "motif_b_linear"),
            ):
                client.call(
                    "portfolio",
                    {
                        "action": "create_branch",
                        "branch_id": bid,
                        "display_name": name,
                        "architecture_family": fam,
                        "hypothesis": f"Model {fam} signal",
                        "budget_cap": 0.0,
                        "eval_cap": 1,
                    },
                )
        else:
            status = client.call("portfolio", {"action": "status"})
            existing = {b["branch_id"] for b in status.get("branches", [])}
            if (
                "hybrid_xover" not in existing
                and "gc_branch" in branch_eval_ids
                and "motif_a_branch" in branch_eval_ids
            ):
                # Multi-parent crossover via `--parents` shorthand (primary=gc, secondary=motif_a)
                xover_resp = client.call(
                    "portfolio",
                    {
                        "action": "create_branch",
                        "branch_id": "hybrid_xover",
                        "display_name": "GC+MotifA Crossover",
                        "architecture_family": "hybrid_crossover",
                        "hypothesis": "Combine GC and Motif-A from two parents",
                        "parents": ["gc_branch", "motif_a_branch"],
                        "budget_cap": 0.0,
                        "eval_cap": 1,
                    },
                )
                assert xover_resp["branch"]["parent_branch_id"] == "gc_branch"
                assert xover_resp["branch"]["secondary_parent_ids"] == ["motif_a_branch"]
        return _ok_result(ctx, "coord")

    def _branch_handler(
        ctx: AgentContext, call_num: int, on_event: EventCallback | None
    ) -> SessionResult:
        nonlocal motif_a_still_active, observed_async_overlap, hybrid_zone2_ro_verified
        _ = (call_num, on_event)
        bid = ctx.branch_id
        assert bid is not None

        if bid == "gc_branch":
            train_py, predict_py = _make_specialist_scripts("extract_gc_features", "gc")
            (ctx.worktree_dir / "feature_lib.py").write_text(_FEATURE_LIB_GC, encoding="utf-8")
            (ctx.worktree_dir / "train.py").write_text(train_py, encoding="utf-8")
            (ctx.worktree_dir / "predict.py").write_text(predict_py, encoding="utf-8")
            # Wait briefly until motif_a has entered so gc_branch is guaranteed to finish first.
            motif_a_started.wait(timeout=10.0)
            receipt = _exec_and_eval_in_branch(
                ctx, checkpoint_rel="checkpoints/gc", rationale="GC-only specialist"
            )
        elif bid == "motif_a_branch":
            with state_lock:
                motif_a_still_active = True
            motif_a_started.set()
            # Hold slot until motif_b_branch proves async slot-filling took gc_branch's freed slot!
            motif_b_started_while_a_running.wait(timeout=30.0)
            train_py, predict_py = _make_specialist_scripts("extract_motif_a_features", "motif_a")
            (ctx.worktree_dir / "feature_lib.py").write_text(
                _FEATURE_LIB_MOTIF_A, encoding="utf-8"
            )
            (ctx.worktree_dir / "train.py").write_text(train_py, encoding="utf-8")
            (ctx.worktree_dir / "predict.py").write_text(predict_py, encoding="utf-8")
            receipt = _exec_and_eval_in_branch(
                ctx, checkpoint_rel="checkpoints/motif_a", rationale="Motif-A specialist"
            )
            with state_lock:
                motif_a_still_active = False
        elif bid == "motif_b_branch":
            with state_lock:
                if motif_a_still_active:
                    observed_async_overlap = True
            motif_b_started_while_a_running.set()
            train_py, predict_py = _make_specialist_scripts("extract_motif_b_features", "motif_b")
            (ctx.worktree_dir / "feature_lib.py").write_text(
                _FEATURE_LIB_MOTIF_B, encoding="utf-8"
            )
            (ctx.worktree_dir / "train.py").write_text(train_py, encoding="utf-8")
            (ctx.worktree_dir / "predict.py").write_text(predict_py, encoding="utf-8")
            receipt = _exec_and_eval_in_branch(
                ctx, checkpoint_rel="checkpoints/motif_b", rationale="Motif-B specialist"
            )
        elif bid == "hybrid_xover":
            # Verify Zone 2 sandbox exposes secondary parent read-only at /lab/parents/
            assert "motif_a_branch" in ctx.parent_code_dirs
            assert ctx.sandbox is not None
            z2_mounts = build_zone2_mounts(ctx)
            z2_probe = ctx.sandbox.run(
                SandboxSpec(
                    cmd=[
                        sys.executable,
                        "-c",
                        (
                            "from pathlib import Path\n"
                            "p = Path('/lab/parents/motif_a_branch/feature_lib.py')\n"
                            "assert p.is_file() and 'extract_motif_a_features' in p.read_text()\n"
                            "try:\n"
                            "    (p.parent / 'nope.txt').write_text('x')\n"
                            "except OSError:\n"
                            "    print('RO_OK')\n"
                            "else:\n"
                            "    raise SystemExit(2)\n"
                        ),
                    ],
                    cwd="/workspace",
                    mounts=z2_mounts,
                    network_none=True,
                )
            )
            assert z2_probe.returncode == 0 and b"RO_OK" in z2_probe.stdout, z2_probe.stderr
            hybrid_zone2_ro_verified = True

            # Primary parent (gc_branch) already gave us feature_lib.py with extract_gc_features!
            assert (ctx.worktree_dir / "feature_lib.py").is_file()
            (ctx.worktree_dir / "train.py").write_text(_HYBRID_CROSSOVER_TRAIN, encoding="utf-8")
            (ctx.worktree_dir / "predict.py").write_text(
                _HYBRID_CROSSOVER_PREDICT, encoding="utf-8"
            )
            receipt = _exec_and_eval_in_branch(
                ctx,
                checkpoint_rel="checkpoints/hybrid_xover",
                rationale="Multi-parent crossover combining GC + Motif-A",
            )
        else:
            raise AssertionError(f"Unexpected branch_id {bid!r}")

        with state_lock:
            branch_scores[bid] = float(receipt["primary_score"])
            branch_eval_ids[bid] = int(receipt["eval_id"])
        return _ok_result(ctx, f"scripted-{bid}")

    daemon1 = LabDaemon(stage1_paths, sandbox=BwrapSandbox(use_cgroups=False))
    engine1 = CampaignEngine(daemon1)
    summary1 = engine1.run_research(
        "scripted",
        branch_adapter_factory=lambda bid: _FnAdapter(
            name=f"scripted-{bid}", handler=_branch_handler
        ),
        coordinator_adapter=_FnAdapter(name="coord", handler=_coord_handler),
        portfolio_schedule=PortfolioSchedule.ASYNC,
    )
    assert summary1.stop_reason != "error", summary1.error
    assert observed_async_overlap, "Async scheduler did not fill freed slot while slow sibling ran"
    assert hybrid_zone2_ro_verified, "Zone 2 read-only /lab/parents/<id> check did not run"
    assert set(branch_scores) == {"gc_branch", "motif_a_branch", "motif_b_branch", "hybrid_xover"}
    # Crossover hybrid (GC + Motif A) must beat both individual parents on validation!
    assert branch_scores["hybrid_xover"] > branch_scores["gc_branch"] + 0.10
    assert branch_scores["hybrid_xover"] > branch_scores["motif_a_branch"] + 0.10
    integrity_ok, integrity_errs = verify_lab_integrity(stage1_paths)
    assert integrity_ok, integrity_errs

    # ------------------------------------------------------------------
    # 3. `weave ensemble` + `weave eval-test --ensemble` (Addition 1)
    # ------------------------------------------------------------------
    ens_res = RUNNER.invoke(
        app,
        [
            "ensemble",
            "--lab-id",
            "stage1-async",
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
    assert len(ens_spec["members"]) >= 2
    assert ens_spec["val_cv_score"] > ens_spec["best_single_val_score"] + 0.05
    assert (stage1_paths.ensembles_dir / "latest.json").is_file()

    # Also smoke-check simplex & equal methods with --no-update-latest so latest stays Caruana
    for alt_method in ("simplex", "equal"):
        alt_res = RUNNER.invoke(
            app,
            [
                "ensemble",
                "--lab-id",
                "stage1-async",
                "--labs-root",
                str(labs_root),
                "--method",
                alt_method,
                "--max-members",
                "4",
                "--no-update-latest",
                "--json",
            ],
        )
        assert alt_res.exit_code == 0, alt_res.output
        alt_spec = json.loads(alt_res.output)
        assert alt_spec["method"] == alt_method
        assert alt_spec["val_cv_score"] > alt_spec["best_single_val_score"] + 0.03

    latest_payload = json.loads(
        (stage1_paths.ensembles_dir / "latest.json").read_text(encoding="utf-8")
    )
    assert latest_payload["ensemble_id"] == ens_spec["ensemble_id"]
    assert latest_payload["method"] == "caruana"

    # Replay latest ensemble on sealed held-out test suite inside Zone 3 `bwrap`
    sealed_ens_res = RUNNER.invoke(
        app,
        [
            "eval-test",
            "--lab-id",
            "stage1-async",
            "--labs-root",
            str(labs_root),
            "--ensemble",
            "latest",
            "--json",
        ],
    )
    assert sealed_ens_res.exit_code == 0, sealed_ens_res.output
    sealed_ens = json.loads(sealed_ens_res.output)
    test_delta = sealed_ens["delta_vs_best_single"]["heldout_test"]
    assert test_delta["ensemble_score"] > 0.94
    assert test_delta["delta"] > 0.05
    best_single_test_score = float(test_delta["best_single_score"])

    # ------------------------------------------------------------------
    # 4. `weave catalog publish|list|inspect` (Addition 5)
    # ------------------------------------------------------------------
    pub_res = RUNNER.invoke(
        app,
        [
            "catalog",
            "publish",
            "--lab-id",
            "stage1-async",
            "--labs-root",
            str(labs_root),
            "--eval-id",
            str(branch_eval_ids["hybrid_xover"]),
            "--entry-id",
            "s1-hybrid-prior",
            "--summary",
            "Two-signal GC + Motif-A crossover architecture",
            "--tags",
            "synthetic,crossover",
            "--json",
        ],
    )
    assert pub_res.exit_code == 0, pub_res.output
    pub_entry = json.loads(pub_res.output)
    assert pub_entry["entry_id"] == "s1-hybrid-prior"

    list_res = RUNNER.invoke(
        app,
        ["catalog", "list", "--labs-root", str(labs_root), "--task", "seq2function", "--json"],
    )
    assert list_res.exit_code == 0, list_res.output
    listed = json.loads(list_res.output)
    assert any(item["entry_id"] == "s1-hybrid-prior" for item in listed)

    insp_res = RUNNER.invoke(
        app,
        ["catalog", "inspect", "s1-hybrid-prior", "--labs-root", str(labs_root), "--json"],
    )
    assert insp_res.exit_code == 0, insp_res.output
    insp_payload = json.loads(insp_res.output)
    assert "predict.py" in insp_payload["files"]
    assert all(not f.endswith((".parquet", ".pt", ".ckpt", ".env")) for f in insp_payload["files"])

    # ------------------------------------------------------------------
    # 5. Stage 2 Distillation (`--teachers`) + `--catalog-priors auto` (Additions 2 & 5)
    # ------------------------------------------------------------------
    init2_res = RUNNER.invoke(
        app,
        [
            "init",
            "--lab-id",
            "stage2-student",
            "--train",
            str(data["train"]),
            "--val",
            str(data["val"]),
            "--test",
            str(data["test"]),
            "--labs-root",
            str(labs_root),
            "--teachers",
            "stage1-async",
            "--catalog-priors",
            "auto",
            "--max-infer-s",
            "30",
            "--max-ckpt-mb",
            "64",
            "--egress-profile",
            "offline",
            "--json",
        ],
    )
    assert init2_res.exit_code == 0, init2_res.output
    init2_payload = json.loads(init2_res.output)
    assert init2_payload["teacher_manifest"]["source_lab_id"] == "stage1-async"
    assert init2_payload["teacher_manifest"]["n_teachers"] >= 2
    assert len(init2_payload["catalog_priors"]) == 1
    assert init2_payload["catalog_priors"][0]["entry_id"] == "s1-hybrid-prior"

    stage2_paths = LabPaths.for_lab("stage2-student", weave_home=labs_root)
    teacher_pq = stage2_paths.lab_home / "public" / "teacher_targets.parquet"
    teacher_mf = stage2_paths.lab_home / "public" / "teacher_manifest.json"
    priors_idx = stage2_paths.priors_dir / "INDEX.md"

    assert teacher_pq.is_file() and teacher_mf.is_file() and priors_idx.is_file()
    assert stat.S_IMODE(os.lstat(teacher_pq).st_mode) == 0o444
    assert stat.S_IMODE(os.lstat(teacher_mf).st_mode) == 0o444
    assert stat.S_IMODE(os.lstat(priors_idx).st_mode) == 0o444
    assert priors_idx.stat().st_size <= 4096

    # Strict anti-leakage check: teacher targets contain ONLY train split IDs!
    tr_ids = set(pd.read_parquet(data["train"])["row_id"].tolist())
    va_ids = set(pd.read_parquet(data["val"])["row_id"].tolist())
    te_ids = set(pd.read_parquet(data["test"])["row_id"].tolist())
    t_df = pd.read_parquet(teacher_pq)
    t_ids = set(t_df["row_id"].tolist())
    assert t_ids == tr_ids
    assert t_ids.isdisjoint(va_ids) and t_ids.isdisjoint(te_ids)
    assert float(t_df["target__teacher_std"].mean()) > 0.05

    # Train a single compact distilled student inside real Zone 2/Zone 3 `bwrap`!
    student_eval_id: int | None = None

    def _student_handler(
        ctx: AgentContext, call_num: int, on_event: EventCallback | None
    ) -> SessionResult:
        nonlocal student_eval_id
        _ = (call_num, on_event)
        assert ctx.priors_dir == stage2_paths.priors_dir
        (ctx.worktree_dir / "train.py").write_text(_STUDENT_DISTILL_TRAIN, encoding="utf-8")
        (ctx.worktree_dir / "predict.py").write_text(_STUDENT_DISTILL_PREDICT, encoding="utf-8")
        receipt = _exec_and_eval_in_branch(
            ctx,
            checkpoint_rel="checkpoints/student",
            rationale="Compact distilled student combining all 3 signals via teacher soft targets",
        )
        student_eval_id = int(receipt["eval_id"])
        return _ok_result(ctx, "student_scripted")

    daemon2 = LabDaemon(stage2_paths, sandbox=BwrapSandbox(use_cgroups=False))
    engine2 = CampaignEngine(daemon2)
    summary2 = engine2.run_research(
        "student_scripted",
        max_episodes=1,
        adapter=_FnAdapter(name="student_scripted", handler=_student_handler),
    )
    assert summary2.stop_reason != "error", summary2.error
    assert student_eval_id is not None

    # Replay single distilled student on sealed held-out test suite!
    student_test_res = RUNNER.invoke(
        app,
        [
            "eval-test",
            "--lab-id",
            "stage2-student",
            "--labs-root",
            str(labs_root),
            "--eval-id",
            str(student_eval_id),
            "--json",
        ],
    )
    assert student_test_res.exit_code == 0, student_test_res.output
    student_test = json.loads(student_test_res.output)
    student_suite = student_test["suites"]["heldout_test"]
    student_test_score = float(
        student_suite.get("primary_score")
        if student_suite.get("primary_score") is not None
        else student_suite["overall_pearson_r"]
    )
    assert student_test_score > 0.94
    assert student_test_score > best_single_test_score + 0.05

    print(
        "\n[LOCAL CPU E2E SUMMARY]\n"
        f"  Stage 1 val scores: {branch_scores}\n"
        f"  Stage 1 Caruana OOF-CV val: {ens_spec['val_cv_score']:.5f} "
        f"(best single={ens_spec['best_single_val_score']:.5f}, "
        f"gain={ens_spec['val_gain_over_best_single']:+.5f}, "
        f"mean_err_corr={ens_spec['mean_pairwise_error_corr']})\n"
        f"  Stage 1 sealed test ensemble: {test_delta['ensemble_score']:.5f} "
        f"(best single={best_single_test_score:.5f}, delta={test_delta['delta']:+.5f})\n"
        f"  Stage 2 distilled student sealed test: {student_test_score:.5f} "
        f"(delta vs best single Stage 1={student_test_score - best_single_test_score:+.5f})\n"
    )

    # Clean catalog remove verification
    rm_res = RUNNER.invoke(
        app,
        ["catalog", "remove", "s1-hybrid-prior", "--labs-root", str(labs_root), "--json"],
    )
    assert rm_res.exit_code == 0, rm_res.output
    assert json.loads(rm_res.output)["removed"] is True


def test_cli_eval_test_mutual_exclusion_and_create_branch_parents_cli(
    sandbox_tmp_dir: Path,
) -> None:
    """Verify CLI validation for eval-test, ensemble, init --portfolio-schedule, and --parents."""
    data = _write_three_signal_dataset(sandbox_tmp_dir / "data_cli", seed=77)
    labs_root = sandbox_tmp_dir / ".weave"

    # Invalid --portfolio-schedule rejected cleanly
    bad_sched = RUNNER.invoke(
        app,
        [
            "init",
            "--lab-id",
            "bad-sched",
            "--train",
            str(data["train"]),
            "--val",
            str(data["val"]),
            "--labs-root",
            str(labs_root),
            "--branches",
            "2",
            "--portfolio-schedule",
            "turbo",
        ],
    )
    assert bad_sched.exit_code != 0
    assert not (labs_root / "labs" / "bad-sched").exists()

    # Valid lab init for CLI mutual-exclusion checks
    ok_init = RUNNER.invoke(
        app,
        [
            "init",
            "--lab-id",
            "cli-val",
            "--train",
            str(data["train"]),
            "--val",
            str(data["val"]),
            "--labs-root",
            str(labs_root),
            "--branches",
            "3",
            "--portfolio-schedule",
            "async",
            "--skip-shared-eda",
        ],
    )
    assert ok_init.exit_code == 0, ok_init.output
    assert "schedule=async" in ok_init.output

    # `eval-test` rejects neither and both of --eval-id / --ensemble
    neither = RUNNER.invoke(
        app, ["eval-test", "--lab-id", "cli-val", "--labs-root", str(labs_root)]
    )
    assert neither.exit_code != 0
    both = RUNNER.invoke(
        app,
        [
            "eval-test",
            "--lab-id",
            "cli-val",
            "--labs-root",
            str(labs_root),
            "--eval-id",
            "1",
            "--ensemble",
            "latest",
        ],
    )
    assert both.exit_code != 0

    # `ensemble` rejects invalid method
    bad_method = RUNNER.invoke(
        app,
        [
            "ensemble",
            "--lab-id",
            "cli-val",
            "--labs-root",
            str(labs_root),
            "--method",
            "magic",
        ],
    )
    assert bad_method.exit_code != 0

    # Live Coordinator broker test of `weave portfolio create-branch --parents` CLI
    paths = LabPaths.for_lab("cli-val", weave_home=labs_root)
    daemon = LabDaemon(paths, sandbox=BwrapSandbox(use_cgroups=False))
    with daemon:
        from weave.lab.broker import BrokerTokenContext

        assert daemon._broker_server is not None
        tok = "coord-cli-test-token"
        daemon._broker_server.register_token(tok, BrokerTokenContext(role="coordinator"))
        try:
            for bid in ("b1", "b2"):
                r = RUNNER.invoke(
                    app,
                    [
                        "portfolio",
                        "create-branch",
                        "--id",
                        bid,
                        "--name",
                        f"Branch {bid}",
                        "--family",
                        f"fam_{bid}",
                        "--budget-cap",
                        "0",
                        "--eval-cap",
                        "1",
                        "--broker-sock",
                        str(daemon.broker_sock),
                        "--broker-token",
                        tok,
                    ],
                )
                assert r.exit_code == 0, r.output

            r_xover = RUNNER.invoke(
                app,
                [
                    "portfolio",
                    "create-branch",
                    "--id",
                    "b3_xover",
                    "--name",
                    "Crossover b1+b2",
                    "--family",
                    "hybrid",
                    "--parents",
                    "b1,b2",
                    "--budget-cap",
                    "0",
                    "--eval-cap",
                    "1",
                    "--broker-sock",
                    str(daemon.broker_sock),
                    "--broker-token",
                    tok,
                ],
            )
            assert r_xover.exit_code == 0, r_xover.output
            assert "Secondary Parents" in r_xover.output
            assert "b2" in r_xover.output

            with LabDB(paths.db_path) as db:
                rec = db.get_branch("b3_xover")
                assert rec is not None
                assert rec.parent_branch_id == "b1"
                assert rec.secondary_parent_ids == ["b2"]
                assert "b2" in rec.secondary_parent_commits
        finally:
            daemon._broker_server.revoke_token(tok)
