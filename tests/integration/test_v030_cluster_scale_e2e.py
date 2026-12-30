"""Full local CPU + multi-GPU + Slurm-shim E2E test for Weave v0.3.0 Cluster Scale.

Exercises end-to-end through real CLI, Zone 1/2/3 `bwrap`, and isolated `python -I`:
1. Pluggable connector discovery (`local_gpu` & `slurm` entry points).
2. Two independent multi-island labs (`island-a`, `island-b`) running on `LocalMultiGpuConnector`
   (`WEAVE_LOCAL_GPUS=0:L4:24576,1:L4:24576`) with exclusive `flock` GPU slot pinning,
   zero-burn `max_compute_budget=0.0`, heterogeneous `--branch-model-tier` routing,
   sprint `--max-turns`, `--min-evals-before-prune 2` enforcement, and Pareto frontier
   `verified_evidence.md`.
3. Cross-island `weave ensemble --labs island-a,island-b` (handling colliding `eval_id=1`)
   and parallel `local_gpu` sealed ensemble replay (`weave eval-test --ensemble latest
   --backend local_gpu --parallel-workers 2`) via isolated `python -I` blending.
4. Native `SlurmConnector` (executable `sinfo`/`sbatch`/`squeue`/`sacct`/`scancel` shims
   with partition fallback `busy-part -> gpu-part`) running parallel teacher distillation
   (`weave init --teachers island-a --teacher-extra-inputs ... --teacher-backend slurm
   --teacher-parallel-workers 3 --teacher-prefer-oof`) + Stage 2 sandboxed student.
"""

from __future__ import annotations

import json
import os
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
from weave.cli.app import app
from weave.cli.client import BrokerClient
from weave.connectors.registry import list_connectors
from weave.lab.engine import CampaignEngine, LabDaemon
from weave.lab.ledger import verify_lab_integrity
from weave.paths import LabPaths
from weave.sandbox import BwrapSandbox
from weave.types import IsolationTier, PortfolioSchedule

RUNNER = CliRunner()
_BWRAP_AVAILABLE = BwrapSandbox(use_cgroups=False).is_available()


def _make_sequences(rng: np.random.Generator, n: int, length: int = 64) -> list[str]:
    alphabet = np.array(list("ACGT"))
    seqs: list[str] = []
    for i in range(n):
        arr = rng.choice(alphabet, size=length).tolist()
        if i % 3 == 0:
            arr[10:14] = list("GATA")
        if i % 4 == 0:
            arr[30:36] = list("CACGTG")
        if i % 5 == 0:
            arr[44:48] = list("TATC")
        seqs.append("".join(arr))
    return seqs


def _true_signal(seqs: list[str], rng: np.random.Generator) -> np.ndarray:
    vals = []
    for s in seqs:
        gc = (s.count("G") + s.count("C")) / max(1, len(s))
        m_a = float(s.count("GATA") + s.count("TATC"))
        m_b = float(s.count("CACGTG"))
        vals.append(3.2 * gc + 1.8 * m_a + 2.3 * m_b)
    return np.asarray(vals, dtype=np.float64) + rng.normal(0.0, 0.04, size=len(seqs))


def _write_dataset(root: Path, *, seed: int = 3030) -> dict[str, Path]:
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    out: dict[str, Path] = {}
    for split, n in (("train", 64), ("val", 80), ("test", 80)):
        seqs = _make_sequences(rng, n)
        df = pd.DataFrame(
            {
                "row_id": [f"{split}_{i:04d}" for i in range(n)],
                "sequence": seqs,
                "target": _true_signal(seqs, rng),
            }
        )
        p = root / f"{split}.parquet"
        df.to_parquet(p, index=False)
        out[split] = p

    aug_seqs = _make_sequences(rng, 220)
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


def _specialist_scripts(mode: str, *, emit_oof_train_preds: bool = False) -> tuple[str, str]:
    feat_expr = {
        "gc": '[(s.count("G") + s.count("C")) / max(1, len(s)), 1.0]',
        "motif_a": '[float(s.count("GATA") + s.count("TATC")), 1.0]',
        "motif_b": '[float(s.count("CACGTG")), 1.0]',
        "gc_a": (
            '[(s.count("G") + s.count("C")) / max(1, len(s)), '
            'float(s.count("GATA") + s.count("TATC")), 1.0]'
        ),
    }[mode]
    oof_block = (
        """
oof = np.empty(len(df), dtype=np.float64)
y_all = df["target"].to_numpy(dtype=np.float64)
mid = len(df) // 2
for tr_sl, va_sl in ((slice(0, mid), slice(mid, len(df))), (slice(mid, len(df)), slice(0, mid))):
    w_fold, *_ = np.linalg.lstsq(X[tr_sl], y_all[tr_sl], rcond=None)
    oof[va_sl] = X[va_sl] @ w_fold
pd.DataFrame({"row_id": df["row_id"].tolist(), "target": oof}).to_parquet(
    ckpt / "oof_train_preds.parquet", index=False
)
"""
        if emit_oof_train_preds
        else ""
    )
    train_py = f"""from __future__ import annotations
import json, os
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
(ckpt / "w.json").write_text(
    json.dumps({{"w": w.tolist(), "cuda_visible": os.environ.get("CUDA_VISIBLE_DEVICES")}}) + "\\n",
    encoding="utf-8",
)
{oof_block}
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


_STAGE2_STUDENT_TRAIN = """from __future__ import annotations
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
aug_in_df = pd.read_parquet(train_dir / "teacher_aug_targets_inputs.parquet")
assert "target" not in aug_in_df.columns

m_tr = tr_df.merge(t_df, on="row_id", how="inner")
m_aug = aug_in_df.merge(aug_t_df, on="row_id", how="inner")
assert len(m_aug) == 220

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
ckpt = Path("checkpoints/cluster_student")
ckpt.mkdir(parents=True, exist_ok=True)
(ckpt / "w.json").write_text(json.dumps({"w": w.tolist()}) + "\\n", encoding="utf-8")
"""

_STAGE2_STUDENT_PREDICT = """from __future__ import annotations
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


def _install_slurm_shims(bin_dir: Path, state_dir: Path) -> None:
    """Create race-free executable mock Slurm CLI binaries for E2E testing."""
    bin_dir.mkdir(parents=True, exist_ok=True)
    state_dir.mkdir(parents=True, exist_ok=True)
    py = sys.executable
    state_repr = repr(str(state_dir))

    sinfo_py = (
        f"#!{py}\n"
        'print("busy-part|up|2|idle|gpu:h100:2")\n'
        'print("gpu-part|up|4|idle|gpu:h100:4")\n'
    )

    sbatch_py = (
        f"#!{py}\n"
        "import fcntl, json, subprocess, sys\n"
        "from pathlib import Path\n"
        f"state_dir = Path({state_repr})\n"
        "args = sys.argv[1:]\n"
        "partition = None\n"
        "out_file = ''\n"
        "err_file = ''\n"
        "script = ''\n"
        "i = 0\n"
        "while i < len(args):\n"
        "    a = args[i]\n"
        "    if a.startswith('--partition='):\n"
        "        partition = a.split('=', 1)[1]\n"
        "    elif a == '--partition' and i + 1 < len(args):\n"
        "        partition = args[i + 1]\n"
        "        i += 1\n"
        "    elif a.startswith('--output='):\n"
        "        out_file = a.split('=', 1)[1]\n"
        "    elif a.startswith('--error='):\n"
        "        err_file = a.split('=', 1)[1]\n"
        "    elif not a.startswith('-'):\n"
        "        script = a\n"
        "    i += 1\n"
        "lock_file = (state_dir / '.lock').open('a+', encoding='utf-8')\n"
        "fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)\n"
        "try:\n"
        "    log_file = state_dir / 'submissions.jsonl'\n"
        "    if partition == 'busy-part':\n"
        "        with log_file.open('a', encoding='utf-8') as fh:\n"
        "            fh.write(json.dumps({'partition': partition, 'rejected': True}) + '\\n')\n"
        "        sys.stderr.write(\n"
        "            'sbatch: error: Batch job submission failed: QOSMaxJobsPerUserLimit\\n'\n"
        "        )\n"
        "        sys.exit(1)\n"
        "    counter_file = state_dir / 'next_id.txt'\n"
        "    jid = int(counter_file.read_text().strip()) if counter_file.exists() else 5000\n"
        "    counter_file.write_text(str(jid + 1), encoding='utf-8')\n"
        "    rec_path = state_dir / f'job_{jid}.json'\n"
        "    rec_path.write_text(\n"
        "        json.dumps(\n"
        "            {'job_id': jid, 'partition': partition, 'state': 'RUNNING', 'rc': 0}\n"
        "        ),\n"
        "        encoding='utf-8',\n"
        "    )\n"
        "    with log_file.open('a', encoding='utf-8') as fh:\n"
        "        fh.write(\n"
        "            json.dumps(\n"
        "                {'job_id': jid, 'partition': partition, 'rejected': False}\n"
        "            ) + '\\n'\n"
        "        )\n"
        "finally:\n"
        "    fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)\n"
        "    lock_file.close()\n"
        "runner_code = (\n"
        "    'import json, subprocess, sys; from pathlib import Path; '\n"
        "    'script, out_s, err_s, rec_s, jid_s, part_s = sys.argv[1:7]; '\n"
        "    'out_f = Path(out_s).open(\"wb\") if out_s else subprocess.DEVNULL; '\n"
        "    'err_f = Path(err_s).open(\"wb\") if err_s else subprocess.DEVNULL; '\n"
        "    'p = subprocess.run([\"/bin/bash\", script], stdout=out_f, stderr=err_f); '\n"
        "    'st = \"COMPLETED\" if p.returncode == 0 else \"FAILED\"; '\n"
        "    'tmp = Path(rec_s + \".tmp\"); '\n"
        "    'tmp.write_text(json.dumps({\"job_id\": int(jid_s), \"partition\": part_s or None, '\n"
        "    '\"state\": st, \"rc\": p.returncode}), encoding=\"utf-8\"); '\n"
        "    'tmp.replace(rec_s)'\n"
        ")\n"
        "subprocess.Popen(\n"
        "    [\n"
        "        sys.executable,\n"
        "        '-c',\n"
        "        runner_code,\n"
        "        script,\n"
        "        out_file,\n"
        "        err_file,\n"
        "        str(rec_path),\n"
        "        str(jid),\n"
        "        partition or '',\n"
        "    ],\n"
        "    start_new_session=True,\n"
        ")\n"
        "print(f'{jid};cluster')\n"
    )

    squeue_py = (
        f"#!{py}\n"
        "import json, sys\n"
        "from pathlib import Path\n"
        f"state_dir = Path({state_repr})\n"
        "jid = None\n"
        "args = sys.argv[1:]\n"
        "for idx, a in enumerate(args):\n"
        "    if a == '-j' and idx + 1 < len(args):\n"
        "        jid = args[idx + 1]\n"
        "    elif a.startswith('-j') and len(a) > 2:\n"
        "        jid = a[2:]\n"
        "if jid:\n"
        "    rec_p = state_dir / f'job_{jid}.json'\n"
        "    if rec_p.exists():\n"
        "        rec = json.loads(rec_p.read_text(encoding='utf-8'))\n"
        "        if rec['state'] in ('PENDING', 'RUNNING'):\n"
        "            print(f\"{rec['state']}|None\")\n"
    )

    sacct_py = (
        f"#!{py}\n"
        "import json, sys\n"
        "from pathlib import Path\n"
        f"state_dir = Path({state_repr})\n"
        "jid = None\n"
        "args = sys.argv[1:]\n"
        "for idx, a in enumerate(args):\n"
        "    if a == '-j' and idx + 1 < len(args):\n"
        "        jid = args[idx + 1]\n"
        "    elif a.startswith('-j') and len(a) > 2:\n"
        "        jid = a[2:]\n"
        "if jid:\n"
        "    rec_p = state_dir / f'job_{jid}.json'\n"
        "    if rec_p.exists():\n"
        "        rec = json.loads(rec_p.read_text(encoding='utf-8'))\n"
        "        print(f\"{rec['state']}|{rec['rc']}:0\")\n"
    )

    scancel_py = (
        f"#!{py}\n"
        "import json, sys\n"
        "from pathlib import Path\n"
        f"state_dir = Path({state_repr})\n"
        "for a in sys.argv[1:]:\n"
        "    if a.isdigit():\n"
        "        rec_p = state_dir / f'job_{a}.json'\n"
        "        if rec_p.exists():\n"
        "            rec = json.loads(rec_p.read_text(encoding='utf-8'))\n"
        "            rec['state'] = 'CANCELLED'\n"
        "            rec_p.write_text(json.dumps(rec), encoding='utf-8')\n"
    )

    for name, content in (
        ("sinfo", sinfo_py),
        ("sbatch", sbatch_py),
        ("squeue", squeue_py),
        ("sacct", sacct_py),
        ("scancel", scancel_py),
    ):
        p = bin_dir / name
        p.write_text(content, encoding="utf-8")
        os.chmod(p, 0o755)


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
def test_v030_cluster_scale_full_e2e(
    sandbox_tmp_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Full v0.3.0 E2E: local_gpu + Slurm shims + model tiers + multi-island + OOF distill."""
    # 1. Verify pluggable connector discovery includes both new v0.3.0 cluster connectors
    registered = list_connectors()
    assert "local_gpu" in registered, registered
    assert "slurm" in registered, registered

    data = _write_dataset(sandbox_tmp_dir / "data", seed=3030)
    labs_root = sandbox_tmp_dir / ".weave"
    gpu_state_root = sandbox_tmp_dir / "shared_gpu_state"
    slurm_bin = sandbox_tmp_dir / "slurm_bin"
    slurm_state = sandbox_tmp_dir / "slurm_state"
    slurm_work_root = sandbox_tmp_dir / "slurm_work"
    _install_slurm_shims(slurm_bin, slurm_state)

    monkeypatch.setenv("WEAVE_LOCAL_GPUS", "0:L4:24576,1:L4:24576")
    monkeypatch.setenv("WEAVE_LOCAL_GPU_STATE_ROOT", str(gpu_state_root))
    monkeypatch.setenv("WEAVE_SLURM_PARTITIONS", "busy-part,gpu-part")
    monkeypatch.setenv("WEAVE_SLURM_WORK_ROOT", str(slurm_work_root))
    monkeypatch.setenv("WEAVE_SLURM_SIF", "")
    monkeypatch.setenv("WEAVE_SLURM_ALLOW_UNSAFE_BARE_EVAL", "1")
    monkeypatch.setenv("WEAVE_SANDBOX_SIF", "")
    monkeypatch.setenv("PATH", f"{slurm_bin}:{os.environ.get('PATH', '')}")

    # ------------------------------------------------------------------
    # 2. Initialize Island A (model tiers, min-evals-before-prune=2, local_gpu, slurm)
    #    and Island B (identical val split, independent exploration)
    # ------------------------------------------------------------------
    init_a = RUNNER.invoke(
        app,
        [
            "init",
            "--lab-id",
            "island-a",
            "--train",
            str(data["train"]),
            "--val",
            str(data["val"]),
            "--test",
            str(data["test"]),
            "--labs-root",
            str(labs_root),
            "--branches",
            "2",
            "--max-parallel-branches",
            "2",
            "--portfolio-schedule",
            "async",
            "--coordinator-wake-every",
            "1",
            "--min-evals-before-prune",
            "2",
            "--branch-model-tier",
            "deep=frontier-x",
            "--branch-model-tier",
            "sprint=fast-mini",
            "--allowed-backends",
            "local,local_gpu,slurm",
            "--allowed-gpus",
            "L4,H100",
            "--allow-high-burn",
            "--max-compute-budget",
            "0.0",
            "--skip-shared-eda",
            "--max-val-evals",
            "10",
            "--egress-profile",
            "offline",
            "--json",
        ],
    )
    assert init_a.exit_code == 0, init_a.output
    pol_a = json.loads(init_a.output)["policy"]
    assert pol_a["portfolio_schedule"] == PortfolioSchedule.ASYNC.value
    assert pol_a["min_evals_before_prune"] == 2
    assert pol_a["branch_model_tiers"] == {"deep": "frontier-x", "sprint": "fast-mini"}

    init_b = RUNNER.invoke(
        app,
        [
            "init",
            "--lab-id",
            "island-b",
            "--train",
            str(data["train"]),
            "--val",
            str(data["val"]),
            "--test",
            str(data["test"]),
            "--labs-root",
            str(labs_root),
            "--branches",
            "2",
            "--max-parallel-branches",
            "2",
            "--portfolio-schedule",
            "async",
            "--allowed-backends",
            "local,local_gpu,slurm",
            "--allowed-gpus",
            "L4,H100",
            "--allow-high-burn",
            "--max-compute-budget",
            "0.0",
            "--skip-shared-eda",
            "--max-val-evals",
            "10",
            "--egress-profile",
            "offline",
            "--json",
        ],
    )
    assert init_b.exit_code == 0, init_b.output

    paths_a = LabPaths.for_lab("island-a", weave_home=labs_root)
    paths_b = LabPaths.for_lab("island-b", weave_home=labs_root)

    # ------------------------------------------------------------------
    # 3. Run Island A: model tiers, sprint max_turns, min-evals prune protection,
    #    exclusive local_gpu execution, and Pareto frontier verified_evidence.md
    # ------------------------------------------------------------------
    observed_models: dict[str, str | None] = {}
    observed_max_turns: dict[str, int | None] = {}
    observed_cuda_vis: dict[str, str | None] = {}
    prune_blocked_msg: list[str] = []
    lock_a = threading.Lock()

    def _coord_a(ctx: AgentContext, call_num: int, _ev: EventCallback | None) -> SessionResult:
        assert ctx.broker_sock is not None and ctx.broker_token is not None
        client = BrokerClient(ctx.broker_sock, ctx.broker_token, timeout_s=120.0)
        if call_num == 1:
            client.call(
                "portfolio",
                {
                    "action": "create_branch",
                    "branch_id": "b_gc",
                    "display_name": "GC Specialist",
                    "architecture_family": "gc",
                    "hypothesis": "GC content",
                    "budget_cap": 0.0,
                    "eval_cap": 1,
                    "model_tier": "deep",
                },
            )
            client.call(
                "portfolio",
                {
                    "action": "create_branch",
                    "branch_id": "b_ma",
                    "display_name": "Motif-A Sprint",
                    "architecture_family": "motif_a",
                    "hypothesis": "GATA/TATC sprint",
                    "budget_cap": 0.0,
                    "eval_cap": 1,
                    "model_tier": "sprint",
                    "max_turns": 4,
                },
            )
        elif call_num == 2 and not prune_blocked_msg:
            # Attempt premature prune on a branch with only 1 eval (< min_evals_before_prune=2)
            try:
                client.call(
                    "portfolio",
                    {
                        "action": "prune_branch",
                        "branch_id": "b_gc",
                        "rationale": "premature prune test",
                    },
                )
            except Exception as exc:
                prune_blocked_msg.append(str(exc))
        return _ok(ctx, "coord-a")

    def _branch_a(ctx: AgentContext, _n: int, _ev: EventCallback | None) -> SessionResult:
        assert ctx.branch_id is not None
        assert ctx.broker_sock is not None and ctx.broker_token is not None
        bid = ctx.branch_id
        mode = "gc" if bid == "b_gc" else "motif_a"
        with lock_a:
            observed_models[bid] = ctx.model
            observed_max_turns[bid] = ctx.max_turns

        train_py, predict_py = _specialist_scripts(
            mode, emit_oof_train_preds=(mode == "gc")
        )
        (ctx.worktree_dir / "train.py").write_text(train_py, encoding="utf-8")
        (ctx.worktree_dir / "predict.py").write_text(predict_py, encoding="utf-8")
        client = BrokerClient(ctx.broker_sock, ctx.broker_token, timeout_s=180.0)
        ex = client.call(
            "exec",
            {
                "action": "run",
                "cmd": f"{sys.executable} train.py",
                "backend": "local_gpu",
                "gpu": "L4",
                "download": [f"checkpoints/{mode}"],
            },
        )
        assert ex.get("returncode") == 0, ex
        w_meta = json.loads((ctx.worktree_dir / f"checkpoints/{mode}/w.json").read_text())
        with lock_a:
            observed_cuda_vis[bid] = w_meta.get("cuda_visible")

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
        return _ok(ctx, f"branch-{bid}")

    daemon_a = LabDaemon(paths_a, sandbox=BwrapSandbox(use_cgroups=False))
    summary_a = CampaignEngine(daemon_a).run_research(
        "scripted",
        branch_adapter_factory=lambda bid: _FnAdapter(name=f"a-{bid}", handler=_branch_a),
        coordinator_adapter=_FnAdapter(name="coord-a", handler=_coord_a),
    )
    assert summary_a.stop_reason not in {"error", "coordinator_no_branches"}, (
        f"Unexpected summary_a={summary_a}"
    )
    assert observed_models == {"b_gc": "frontier-x", "b_ma": "fast-mini"}
    assert observed_max_turns["b_ma"] == 4
    assert all(v in {"0", "1"} for v in observed_cuda_vis.values()), observed_cuda_vis
    assert prune_blocked_msg and "protected trial window" in prune_blocked_msg[0].lower()

    ev_md = paths_a.shared_verified_evidence_path().read_text(encoding="utf-8")
    assert "## Pareto Frontier (Score vs. Speed & Size)" in ev_md
    assert "| Model |" in ev_md

    # ------------------------------------------------------------------
    # 4. Run Island B (complementary motif_b + gc_a, colliding eval_id=1!)
    # ------------------------------------------------------------------
    def _coord_b(ctx: AgentContext, call_num: int, _ev: EventCallback | None) -> SessionResult:
        assert ctx.broker_sock is not None and ctx.broker_token is not None
        client = BrokerClient(ctx.broker_sock, ctx.broker_token, timeout_s=120.0)
        if call_num == 1:
            for bid, mode in (("b_mb", "motif_b"), ("b_gca", "gc_a")):
                client.call(
                    "portfolio",
                    {
                        "action": "create_branch",
                        "branch_id": bid,
                        "display_name": f"IslandB {mode}",
                        "architecture_family": mode,
                        "hypothesis": f"Island B {mode}",
                        "budget_cap": 0.0,
                        "eval_cap": 1,
                    },
                )
        return _ok(ctx, "coord-b")

    def _branch_b(ctx: AgentContext, _n: int, _ev: EventCallback | None) -> SessionResult:
        assert ctx.branch_id is not None
        assert ctx.broker_sock is not None and ctx.broker_token is not None
        bid = ctx.branch_id
        mode = "motif_b" if bid == "b_mb" else "gc_a"
        train_py, predict_py = _specialist_scripts(
            mode, emit_oof_train_preds=(mode == "gc")
        )
        (ctx.worktree_dir / "train.py").write_text(train_py, encoding="utf-8")
        (ctx.worktree_dir / "predict.py").write_text(predict_py, encoding="utf-8")
        client = BrokerClient(ctx.broker_sock, ctx.broker_token, timeout_s=180.0)
        ex = client.call(
            "exec",
            {
                "action": "run",
                "cmd": f"{sys.executable} train.py",
                "backend": "local_gpu",
                "gpu": "L4",
                "download": [f"checkpoints/{mode}"],
            },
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
        return _ok(ctx, f"branch-{bid}")

    daemon_b = LabDaemon(paths_b, sandbox=BwrapSandbox(use_cgroups=False))
    summary_b = CampaignEngine(daemon_b).run_research(
        "scripted",
        branch_adapter_factory=lambda bid: _FnAdapter(name=f"b-{bid}", handler=_branch_b),
        coordinator_adapter=_FnAdapter(name="coord-b", handler=_coord_b),
    )
    assert summary_b.stop_reason != "error", summary_b.error

    # Note: Island A's `b_gc` archived authentic 2-fold `oof_train_preds.parquet` inside
    # its checkpoint directory, while the remaining 3 specialists did not -> verifying
    # `--teacher-prefer-oof` cleanly yields `train_label_mode == "oof_mixed"`.

    # ------------------------------------------------------------------
    # 5. Cross-Island Multi-Lab Ensemble + Parallel `local_gpu` Sealed Replay!
    # ------------------------------------------------------------------
    ens_res = RUNNER.invoke(
        app,
        [
            "ensemble",
            "--labs",
            "island-a,island-b",
            "--lab-id",
            "island-a",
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
    member_labs = {m["source_lab_id"] for m in ens_spec["members"]}
    assert member_labs == {"island-a", "island-b"}, ens_spec["members"]
    assert ens_spec["val_cv_score"] > ens_spec["best_single_val_score"] + 0.10

    # Parallel K-GPU sealed ensemble replay on local_gpu (2 exclusive GPU slots + python -I blend!)
    sealed_res = RUNNER.invoke(
        app,
        [
            "eval-test",
            "--lab-id",
            "island-a",
            "--labs-root",
            str(labs_root),
            "--ensemble",
            "latest",
            "--backend",
            "local_gpu",
            "--gpu",
            "L4",
            "--parallel-workers",
            "2",
            "--json",
        ],
    )
    assert sealed_res.exit_code == 0, sealed_res.output
    sealed = json.loads(sealed_res.output)
    td = sealed["delta_vs_best_single"]["heldout_test"]
    assert td["ensemble_score"] > 0.95
    assert td["delta"] > 0.10

    # ------------------------------------------------------------------
    # 6. Native Slurm Parallel Teacher Distillation + Augmented Pool + OOF Train Preds
    # ------------------------------------------------------------------
    init_s2 = RUNNER.invoke(
        app,
        [
            "init",
            "--lab-id",
            "stage2-cluster",
            "--train",
            str(data["train"]),
            "--val",
            str(data["val"]),
            "--test",
            str(data["test"]),
            "--labs-root",
            str(labs_root),
            "--teachers",
            "island-a",
            "--teacher-extra-inputs",
            str(data["aug"]),
            "--teacher-backend",
            "slurm",
            "--teacher-gpu",
            "H100",
            "--teacher-parallel-workers",
            "3",
            "--teacher-prefer-oof",
            "--egress-profile",
            "offline",
            "--json",
        ],
    )
    assert init_s2.exit_code == 0, init_s2.output
    s2_data = json.loads(init_s2.output)
    assert s2_data["teacher_manifest"]["train_label_mode"] == "oof_mixed"
    assert s2_data["teacher_aug_manifest"]["n_rows"] == 220
    assert (
        s2_data["teacher_aug_manifest"]["inputs_file"]
        == "teacher_aug_targets_inputs.parquet"
    )

    # Confirm Slurm shim experienced partition fallback (`busy-part` rejected -> `gpu-part` ran)
    subs = [
        json.loads(line)
        for line in (slurm_state / "submissions.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert any(s.get("partition") == "busy-part" and s.get("rejected") for s in subs)
    assert any(s.get("partition") == "gpu-part" and not s.get("rejected") for s in subs)

    # Train compact Stage 2 student reading ONLY `/lab/data/train/` inside real `bwrap`!
    paths_s2 = LabPaths.for_lab("stage2-cluster", weave_home=labs_root)
    student_eval_id: int | None = None

    def _student(ctx: AgentContext, _n: int, _ev: EventCallback | None) -> SessionResult:
        nonlocal student_eval_id
        assert ctx.broker_sock is not None and ctx.broker_token is not None
        (ctx.worktree_dir / "train.py").write_text(_STAGE2_STUDENT_TRAIN, encoding="utf-8")
        (ctx.worktree_dir / "predict.py").write_text(_STAGE2_STUDENT_PREDICT, encoding="utf-8")
        client = BrokerClient(ctx.broker_sock, ctx.broker_token, timeout_s=180.0)
        ex = client.call(
            "exec", {"action": "run", "cmd": f"{sys.executable} train.py", "backend": "local"}
        )
        assert ex.get("returncode") == 0, ex
        rec = client.call(
            "eval",
            {
                "checkpoint": "checkpoints/cluster_student",
                "predict_cmd": (
                    f"{sys.executable} predict.py "
                    "--input {input} --checkpoint {checkpoint} --output {output}"
                ),
                "backend": "local",
                "notes": "Stage 2 student distilled from Slurm multi-island teachers",
            },
        )
        client.call(
            "decide",
            {"action": "keep", "rationale": "keep cluster student", "eval_id": int(rec["eval_id"])},
        )
        student_eval_id = int(rec["eval_id"])
        return _ok(ctx, "student")

    daemon_s2 = LabDaemon(paths_s2, sandbox=BwrapSandbox(use_cgroups=False))
    summary_s2 = CampaignEngine(daemon_s2).run_research(
        "student",
        max_episodes=1,
        adapter=_FnAdapter(name="student", handler=_student),
    )
    assert summary_s2.stop_reason != "error", summary_s2.error
    assert student_eval_id is not None

    st_test = RUNNER.invoke(
        app,
        [
            "eval-test",
            "--lab-id",
            "stage2-cluster",
            "--labs-root",
            str(labs_root),
            "--eval-id",
            str(student_eval_id),
            "--json",
        ],
    )
    assert st_test.exit_code == 0, st_test.output
    st_suite = json.loads(st_test.output)["suites"]["heldout_test"]
    st_score = float(
        st_suite["primary_score"]
        if st_suite.get("primary_score") is not None
        else st_suite["overall_pearson_r"]
    )
    assert st_score > 0.95
    assert st_score > float(td["best_single_score"]) + 0.10

    for lp in (paths_a, paths_b, paths_s2):
        pol, integ = verify_lab_integrity(lp)
        assert pol is not None
        assert integ["policy_ok"] is True, integ
        assert integ["ledger_ok"] is True, integ

    print(
        "\n[v0.3.0 CLUSTER SCALE E2E SUMMARY]\n"
        f"  Connectors registered: {registered}\n"
        f"  Island A model tiers verified: {observed_models} "
        f"(sprint max_turns={observed_max_turns['b_ma']})\n"
        f"  Island A local_gpu CUDA_VISIBLE_DEVICES: {observed_cuda_vis}\n"
        f"  Multi-island Caruana OOF-CV val ({sorted(member_labs)}): "
        f"{ens_spec['val_cv_score']:.5f} (gain={ens_spec['val_gain_over_best_single']:+.5f})\n"
        f"  Parallel local_gpu sealed test ensemble (python -I blend): {td['ensemble_score']:.5f} "
        f"(best single={td['best_single_score']:.5f}, delta={td['delta']:+.5f})\n"
        f"  Slurm parallel + OOF-mixed + aug-pool distilled student sealed test: {st_score:.5f} "
        f"(delta vs best single={st_score - td['best_single_score']:+.5f})\n"
    )
