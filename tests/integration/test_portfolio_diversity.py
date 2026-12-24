"""Black-box E2E integration tests for Zone 1 Behavioral Diversity (#2)."""

from __future__ import annotations

import json
import os
import sqlite3
import stat
import tracemalloc
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import yaml
from rich.console import Console
from starlette.testclient import TestClient

from weave.agents.base import (
    AgentCapabilities,
    AgentContext,
    EventCallback,
    SessionResult,
    emit_turn_event,
)
from weave.cli.client import BrokerClient
from weave.cli.reporting import (
    build_campaign_report_data,
    build_lab_status_payload,
    render_eval_receipt,
    render_portfolio_table,
)
from weave.lab.db import GlobalLeaseDB, LabDB
from weave.lab.engine import CampaignEngine, LabDaemon
from weave.lab.grader import BlindedGrader, EvalRequest
from weave.lab.leases import LeaseManager
from weave.lab.ledger import LedgerStore
from weave.lab.workspace import WorkspaceManager
from weave.paths import LabPaths
from weave.sandbox import BwrapSandbox
from weave.tasks.base import DatasetBundle, PreparedSplitFiles
from weave.tasks.registry import get_task
from weave.tasks.seq2initiation.fasta import write_contigs_with_fai
from weave.types import (
    BranchRecord,
    BranchState,
    CampaignPolicy,
    EgressProfile,
    EvalIsolationMode,
    EvalReceipt,
    ExplorationMode,
    FeedbackMode,
    IsolationTier,
    RoundAllocation,
)
from weave.web.server import create_web_app

_S2F_PREDICT = """from __future__ import annotations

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
    if "target" in df.columns:
        raise RuntimeError("LEAKAGE: target column present in val_inputs")
    cfg = json.loads((args.checkpoint / "checkpoint.json").read_text(encoding="utf-8"))
    gc_w = float(cfg.get("gc_weight", 3.0))
    a_w = float(cfg.get("a_weight", 0.0))
    bias = float(cfg.get("bias", -1.0))

    preds = []
    for seq in df["sequence"].tolist():
        s = str(seq).upper()
        gc = (s.count("G") + s.count("C")) / max(1, len(s))
        a_frac = s.count("A") / max(1, len(s))
        preds.append(gc_w * gc + a_w * a_frac + bias)

    out_df = pd.DataFrame(
        {
            "row_id": df["row_id"].tolist(),
            "target": np.asarray(preds, dtype=np.float64),
        }
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_parquet(args.output, index=False)


if __name__ == "__main__":
    main()
"""


_S2I_NATIVE_PREDICT = """from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import yaml


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    manifest = yaml.safe_load(args.input.read_text(encoding="utf-8"))
    if "targets" in manifest or "csrna_track" in manifest:
        raise RuntimeError("LEAKAGE: validation labels present in val_inputs manifest")
    total_pos = int(manifest["total_positions"])
    fa_rel = manifest.get("genome_fasta")
    fa_path = (args.input.parent / str(fa_rel)) if fa_rel else None
    seq_lines: list[str] = []
    if fa_path is not None and fa_path.is_file():
        for line in fa_path.read_text(encoding="utf-8").splitlines():
            if line and not line.startswith(">"):
                seq_lines.append(line.strip().upper())
    seq = "".join(seq_lines)
    half = total_pos // 2
    motif = np.zeros(total_pos, dtype=np.float32)
    if len(seq) >= half and half > 3:
        seq_b = np.frombuffer(seq[:half].encode("ascii"), dtype=np.uint8)
        g0 = (seq_b == ord("G")).astype(np.float32)
        c0 = (seq_b == ord("C")).astype(np.float32)
        a_prev = np.zeros(half, dtype=np.float32)
        a_prev[1:] = (seq_b[:-1] == ord("A")).astype(np.float32)
        t_next = np.zeros(half, dtype=np.float32)
        t_next[:-1] = (seq_b[1:] == ord("T")).astype(np.float32)
        g_next2 = np.zeros(half, dtype=np.float32)
        g_next2[:-2] = (seq_b[2:] == ord("G")).astype(np.float32)
        motif[:half] = g0 * (0.20 + 0.15 * a_prev + 0.15 * t_next + 0.15 * g_next2)
        motif[half : 2 * half] = c0 * (0.20 + 0.15 * a_prev + 0.15 * t_next + 0.15 * g_next2)

    cfg = json.loads((args.checkpoint / "checkpoint.json").read_text(encoding="utf-8"))
    base = float(cfg.get("base", 0.15))
    amp = float(cfg.get("amp", 0.14))
    phase = float(cfg.get("phase", 1.0))

    idx = np.arange(total_pos, dtype=np.float32)
    wave = np.sin(idx * 0.031).astype(np.float32)
    arr = np.clip(motif + base + phase * amp * wave, 0.0, 1.0).astype(np.float32)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.output, preds=arr)


if __name__ == "__main__":
    main()
"""


class _StubAgent:
    def __init__(
        self,
        name: str,
        handler: Any,
        *,
        isolation_tier: IsolationTier = IsolationTier.TIER_B_EXTERNAL_OAUTH,
    ) -> None:
        self.name = name
        self._handler = handler
        self._isolation_tier = isolation_tier
        self.calls = 0

    @property
    def capabilities(self) -> AgentCapabilities:
        return AgentCapabilities(
            editable_transcript=False,
            default_session_mode="episodic",
            isolation_tier=self._isolation_tier,
        )

    def run_session(
        self,
        ctx: AgentContext,
        on_event: EventCallback | None = None,
    ) -> SessionResult:
        self.calls += 1
        return self._handler(ctx, self.calls, on_event)

    def interrupt(self) -> None:
        return


def _init_seq2func_portfolio_lab(
    paths: LabPaths,
    *,
    feedback_mode: FeedbackMode = FeedbackMode.FULL,
    ladder_step: float = 0.05,
    seed: int = 51,
) -> tuple[CampaignPolicy, PreparedSplitFiles, np.ndarray]:
    paths.ensure_dirs(create_worktree=False)
    policy = CampaignPolicy(
        lab_id=paths.lab_home.name,
        task_name="seq2function",
        primary_metric="fragment_all.pearson_r",
        higher_is_better=True,
        allowed_backends=["local"],
        allowed_gpus=[],
        max_compute_budget=25.0,
        reserve_budget=0.0,
        max_val_evals=12,
        baseline_max_evals=2,
        feedback_mode=feedback_mode,
        ladder_step=ladder_step,
        eval_isolation_mode=EvalIsolationMode.STRICT_BLIND,
        egress_profile=EgressProfile.OFFLINE,
        rc_consistency_enabled=False,
        exploration_mode=ExplorationMode.PORTFOLIO,
        portfolio_branches=3,
        max_parallel_branches=2,
        shared_eda_enabled=False,
    )
    paths.policy_path.write_text(policy.canonical_json() + "\n", encoding="utf-8")
    paths.policy_sha256_path.write_text(policy.canonical_sha256() + "\n", encoding="utf-8")

    rng = np.random.default_rng(seed)
    bases = np.array(["A", "C", "G", "T"])

    def _seqs(n: int) -> list[str]:
        return ["".join(bases[rng.integers(0, 4, size=48)].tolist()) for _ in range(n)]

    def _gc(s: str) -> float:
        return (s.count("G") + s.count("C")) / max(1, len(s))

    raw_dir = paths.lab_home / "raw_inputs"
    raw_dir.mkdir(parents=True, exist_ok=True)
    tr_seqs = _seqs(32)
    va_seqs = _seqs(36)
    tr_path = raw_dir / "train.parquet"
    va_path = raw_dir / "val.parquet"

    val_targets = np.asarray(
        [3.0 * _gc(s) - 1.0 + float(rng.normal(0.0, 0.02)) for s in va_seqs],
        dtype=np.float64,
    )
    pd.DataFrame(
        {
            "row_id": [f"tr_{i}" for i in range(len(tr_seqs))],
            "sequence": tr_seqs,
            "feat_id": [f"tf_{i // 2}" for i in range(len(tr_seqs))],
            "chrom": ["chr1"] * len(tr_seqs),
            "target": [3.0 * _gc(s) - 1.0 for s in tr_seqs],
        }
    ).to_parquet(tr_path, index=False)
    pd.DataFrame(
        {
            "row_id": [f"va_{i}" for i in range(len(va_seqs))],
            "sequence": va_seqs,
            "feat_id": [f"vf_{i // 3}" for i in range(len(va_seqs))],
            "chrom": ["chr2"] * len(va_seqs),
            "target": val_targets,
        }
    ).to_parquet(va_path, index=False)

    task = get_task("seq2function")
    prepared = task.prepare_dataset(
        DatasetBundle(train_path=tr_path, val_path=va_path),
        public_dir=paths.lab_home / "public",
        sealed_dir=paths.sealed_dir,
        seed=seed,
    )
    db = LabDB(paths.db_path)
    try:
        db.set_meta("prepared_splits", prepared.model_dump(mode="json"))
        ledger = LedgerStore(paths, db, policy.feedback_mode)
        trivial = task.compute_trivial_floor(prepared, primary_metric=policy.primary_metric)
        ledger.write_anchors({"trivial": trivial})
    finally:
        db.close()

    ws = WorkspaceManager(paths, lab_id=policy.lab_id)
    ws.init_greenfield({"predict.py": _S2F_PREDICT, "requirements.txt": "numpy\npandas\n"})
    return policy, prepared, val_targets


def _init_seq2init_native_portfolio_lab(
    paths: LabPaths,
    *,
    contig_len: int = 200_000,
    seed: int = 67,
) -> tuple[CampaignPolicy, PreparedSplitFiles]:
    paths.ensure_dirs(create_worktree=False)
    policy = CampaignPolicy(
        lab_id=paths.lab_home.name,
        task_name="seq2initiation",
        primary_metric="epic.geom_mean",
        higher_is_better=True,
        allowed_backends=["local"],
        allowed_gpus=[],
        max_compute_budget=25.0,
        reserve_budget=0.0,
        max_val_evals=10,
        baseline_max_evals=2,
        feedback_mode=FeedbackMode.FULL,
        eval_isolation_mode=EvalIsolationMode.STRICT_BLIND,
        egress_profile=EgressProfile.OFFLINE,
        rc_consistency_enabled=False,
        exploration_mode=ExplorationMode.PORTFOLIO,
        portfolio_branches=2,
        max_parallel_branches=1,
        shared_eda_enabled=False,
        task_config={"preset": "epic", "require_unit_interval": True, "profile_window_bp": 500},
    )
    paths.policy_path.write_text(policy.canonical_json() + "\n", encoding="utf-8")
    paths.policy_sha256_path.write_text(policy.canonical_sha256() + "\n", encoding="utf-8")

    rng = np.random.default_rng(seed)
    bases = np.array(list("ACGT"))
    raw = paths.lab_home / "raw_s2i_native"
    raw.mkdir(parents=True, exist_ok=True)

    def _build_split(name: str, chrom: str, length: int) -> Path:
        sdir = raw / name
        sdir.mkdir(parents=True, exist_ok=True)
        seq_str = "".join(rng.choice(bases, size=length))
        fa_path = sdir / "genome.fa"
        write_contigs_with_fai({chrom: seq_str}, fa_path)
        bed_path = sdir / f"template.{name}.bed"
        bed_path.write_text(
            f"{chrom}\t0\t{length}\t.\t0\t+\n{chrom}\t0\t{length}\t.\t0\t-\n",
            encoding="utf-8",
        )
        total_pos = 2 * length
        seq_b = np.frombuffer(seq_str.encode("ascii"), dtype=np.uint8)
        g0 = (seq_b == ord("G")).astype(np.float32)
        c0 = (seq_b == ord("C")).astype(np.float32)
        a_prev = np.zeros(length, dtype=np.float32)
        a_prev[1:] = (seq_b[:-1] == ord("A")).astype(np.float32)
        t_next = np.zeros(length, dtype=np.float32)
        t_next[:-1] = (seq_b[1:] == ord("T")).astype(np.float32)
        g_next2 = np.zeros(length, dtype=np.float32)
        g_next2[:-2] = (seq_b[2:] == ord("G")).astype(np.float32)
        y = np.zeros(total_pos, dtype=np.float32)
        y[:length] = g0 * (0.20 + 0.15 * a_prev + 0.15 * t_next + 0.15 * g_next2)
        y[length:] = c0 * (0.20 + 0.15 * a_prev + 0.15 * t_next + 0.15 * g_next2)
        m1 = np.ones(total_pos, dtype=np.bool_)
        m1[::11] = False
        np.save(sdir / "targets.npy", y, allow_pickle=False)
        np.save(sdir / "mask1.npy", m1, allow_pickle=False)
        manifest = {
            "format": "seq2initiation_native_v1",
            "species": "synthetic",
            "assembly": "syn1",
            "genome_fasta": "genome.fa",
            "template_bed": bed_path.name,
            "csrna_track": "targets.npy",
            "mask1_track": "mask1.npy",
            "track_name": "signal",
        }
        yaml_path = sdir / f"{name}.init.yaml"
        yaml_path.write_text(yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8")
        return yaml_path

    tr_yaml = _build_split("train", "chr1", 2_000)
    va_yaml = _build_split("val", "chr2", contig_len)
    task = get_task("seq2initiation")
    prepared = task.prepare_dataset(
        DatasetBundle(
            train_path=tr_yaml,
            val_path=va_yaml,
            task_config=dict(policy.task_config),
        ),
        public_dir=paths.lab_home / "public",
        sealed_dir=paths.sealed_dir,
        seed=seed,
    )
    db = LabDB(paths.db_path)
    try:
        db.set_meta("prepared_splits", prepared.model_dump(mode="json"))
        ledger = LedgerStore(paths, db, policy.feedback_mode)
        trivial = task.compute_trivial_floor(
            prepared,
            primary_metric=policy.primary_metric,
            task_config=policy.task_config,
        )
        ledger.write_anchors({"trivial": trivial})
    finally:
        db.close()

    ws = WorkspaceManager(paths, lab_id=policy.lab_id)
    ws.init_greenfield({"predict.py": _S2I_NATIVE_PREDICT, "requirements.txt": "numpy\n"})
    return policy, prepared


def _assert_no_val_labels_in_payload(payload: Any, sentinel_values: list[float]) -> None:
    encoded = json.dumps(payload, sort_keys=True)
    assert "val_labels" not in encoded
    for val in sentinel_values:
        # Check exact high-precision target strings never leak into JSON payloads
        assert f"{val:.12f}" not in encoded


def test_portfolio_campaign_diversity_seq2function_e2e_and_web_surfacing(
    sandbox_tmp_dir: Path,
) -> None:
    weave_home = sandbox_tmp_dir / ".weave"
    paths = LabPaths.for_lab("div-s2f-e2e", weave_home=weave_home)
    _policy, _prepared, val_targets = _init_seq2func_portfolio_lab(paths, seed=53)

    coord_status_snapshots: list[dict[str, Any]] = []
    branch_receipts: dict[str, dict[str, Any]] = {}

    def _coord_handler(
        ctx: AgentContext, call_num: int, on_event: EventCallback | None
    ) -> SessionResult:
        assert ctx.broker_sock is not None and ctx.broker_token is not None
        client = BrokerClient(ctx.broker_sock, ctx.broker_token, timeout_s=30.0)
        emit_turn_event(
            on_event,
            event_type="assistant",
            ctx=ctx,
            isolation_tier=IsolationTier.TIER_B_EXTERNAL_OAUTH,
            turn_index=0,
            message=f"coord {call_num}",
        )
        if call_num == 1:
            for bid, name, fam in (
                ("b1_pos_a", "Branch Pos-A", "cnn"),
                ("b2_neg_a", "Branch Neg-A", "unet"),
                ("b3_clone", "Branch Clone-A", "ssm"),
            ):
                created = client.call(
                    "portfolio",
                    {
                        "action": "create_branch",
                        "branch_id": bid,
                        "display_name": name,
                        "architecture_family": fam,
                        "hypothesis": f"Hypothesis {bid}",
                        "budget_cap": 6.0,
                        "eval_cap": 1,
                    },
                )
                assert created["ok"] is True
        else:
            st = client.call("portfolio", {"action": "status"})
            coord_status_snapshots.append(st)
            client.call("decide", {"action": "stop", "rationale": "All branches evaluated"})
        return SessionResult(
            adapter_name="mock_coord",
            isolation_tier=IsolationTier.TIER_B_EXTERNAL_OAUTH,
            session_mode=ctx.session_mode,
            status="completed",
            turns=1,
            final_text="done",
        )

    branch_cfgs: dict[str, dict[str, float]] = {
        "b1_pos_a": {"gc_weight": 2.4, "a_weight": 0.9, "bias": -0.8},
        "b2_neg_a": {"gc_weight": 2.4, "a_weight": -0.9, "bias": -0.8},
        "b3_clone": {"gc_weight": 2.42, "a_weight": 0.88, "bias": -0.8},
    }

    def _make_branch_adapter(branch_id: str) -> _StubAgent:
        def _handler(
            ctx: AgentContext, _call_num: int, _on_event: EventCallback | None
        ) -> SessionResult:
            assert ctx.broker_sock is not None and ctx.broker_token is not None
            client = BrokerClient(ctx.broker_sock, ctx.broker_token, timeout_s=30.0)
            ckpt = ctx.worktree_dir / "ckpt"
            ckpt.mkdir(parents=True, exist_ok=True)
            (ckpt / "checkpoint.json").write_text(
                json.dumps(branch_cfgs[branch_id]),
                encoding="utf-8",
            )
            ev = client.call("eval", {"backend": "local", "checkpoint": "ckpt"})
            branch_receipts[branch_id] = ev
            client.call(
                "decide",
                {
                    "action": "keep",
                    "eval_id": int(ev["eval_id"]),
                    "rationale": f"Keep {branch_id}",
                },
            )
            return SessionResult(
                adapter_name=f"mock_{branch_id}",
                isolation_tier=IsolationTier.TIER_B_EXTERNAL_OAUTH,
                session_mode=ctx.session_mode,
                status="completed",
                turns=1,
                final_text=branch_id,
            )

        return _StubAgent(f"mock_{branch_id}", _handler)

    with LabDaemon(paths, sandbox=BwrapSandbox(), n_bootstrap_resamples=10) as daemon:
        engine = CampaignEngine(daemon)
        summary = engine.run_research(
            "mock",
            coordinator_adapter=_StubAgent("mock_coord", _coord_handler),
            branch_adapter_factory=_make_branch_adapter,
            max_parallel_branches=1,
        )

    assert summary.stop_reason == "agent_stop"
    assert summary.val_evals_used == 3
    assert len(coord_status_snapshots) == 1

    # 1. Verify Zone 1 error_signature.npz files exist (0o444) and NEVER leak to Zone 2
    for eid in (1, 2, 3):
        sig_file = paths.archive_dir / f"eval_{eid:04d}" / "error_signature.npz"
        assert sig_file.is_file()
        assert stat.S_IMODE(os.lstat(sig_file).st_mode) == 0o444

    for zone2_dir in (paths.records_dir, paths.sanitized_records_dir, paths.worktree_dir):
        assert not list(zone2_dir.rglob("error_signature.npz"))
        assert not list(zone2_dir.rglob("val_labels*"))
    for bid in branch_cfgs:
        assert not list(paths.branch_worktree_dir(bid).rglob("error_signature.npz"))
        assert not list(paths.branch_worktree_dir(bid).rglob("val_labels*"))

    # 2. Verify EvalReceipt diversity metrics: b3_clone (eval 3) most complementary is b2_neg_a (2)
    r1 = branch_receipts["b1_pos_a"]
    r2 = branch_receipts["b2_neg_a"]
    r3 = branch_receipts["b3_clone"]
    assert r1["max_error_corr_to_prior"] is None
    assert r2["most_complementary_eval_id"] == 1
    assert r2["most_complementary_error_corr"] is not None
    assert r3["most_complementary_eval_id"] == 2
    assert r3["max_error_corr_to_prior"] is not None
    assert r3["most_complementary_error_corr"] is not None
    assert r3["max_error_corr_to_prior"] > r3["most_complementary_error_corr"]

    # 3. Verify portfolio_status_payload() & host build_lab_status_payload()
    coord_st = coord_status_snapshots[0]
    for st_source in (coord_st, build_lab_status_payload(paths)["portfolio"]):
        assert st_source["error_correlation_matrix"] is not None
        mat = st_source["error_correlation_matrix"]
        assert len(mat) == 3 and all(len(row) == 3 for row in mat)
        for i in range(3):
            assert mat[i][i] == pytest.approx(1.0)
            for j in range(i + 1, 3):
                assert mat[i][j] == pytest.approx(mat[j][i])
        # b1_pos_a and b3_clone errors correlate strongly (~ +1.0); b1 & b2 are negative/low
        assert mat[0][2] > 0.9
        assert mat[0][1] < mat[0][2]
        blend = st_source["best_pair_blend_gain"]
        assert blend is not None
        assert {blend["branch_a"], blend["branch_b"]} & {"b1_pos_a", "b3_clone"}
        assert "b2_neg_a" in {blend["branch_a"], blend["branch_b"]}
        assert blend["blend_gain"] > 0.0

    # 4. Verify CLI reporting renders matrix / blend summary and receipt diversity
    host_status = build_lab_status_payload(paths)
    buf = Console(record=True, width=160)
    render_portfolio_table(buf, host_status["portfolio"])
    render_eval_receipt(buf, r3)
    rendered = buf.export_text()
    assert "Best Blend Pair" in rendered
    assert "Error Correlation" in rendered
    assert "Diversity (Error Corr)" in rendered
    assert "eval #2" in rendered

    # 5. Verify weave web endpoints (/summary, /live, /receipts/{eval_id}) and zero leakage
    app = create_web_app(weave_home, "web-token-div-s2f")
    headers = {"Authorization": "Bearer web-token-div-s2f"}
    sentinel_vals = [float(x) for x in val_targets[:5]]
    with TestClient(app) as client:
        for ep in (
            f"/api/labs/{paths.lab_home.name}/summary",
            f"/api/labs/{paths.lab_home.name}/live",
        ):
            resp = client.get(ep, headers=headers)
            assert resp.status_code == 200
            data = resp.json()
            p_data = data["portfolio"]
            assert p_data["diversity"]["redacted"] is False
            assert p_data["error_correlation_matrix"] == coord_st["error_correlation_matrix"]
            assert p_data["best_pair_blend_gain"] is not None
            assert p_data["best_pair_blend_gain"]["blend_gain"] > 0.0
            _assert_no_val_labels_in_payload(data, sentinel_vals)

        rec_resp = client.get(f"/api/labs/{paths.lab_home.name}/receipts/3", headers=headers)
        assert rec_resp.status_code == 200
        rec_data = rec_resp.json()
        assert rec_data["max_error_corr_to_prior"] == pytest.approx(r3["max_error_corr_to_prior"])
        assert rec_data["most_complementary_eval_id"] == 2
        assert rec_data["most_complementary_error_corr"] == pytest.approx(
            r3["most_complementary_error_corr"]
        )
        _assert_no_val_labels_in_payload(rec_data, sentinel_vals)


def test_portfolio_diversity_seq2initiation_streaming_bounded_ram(
    sandbox_tmp_dir: Path,
) -> None:
    weave_home = sandbox_tmp_dir / ".weave"
    paths = LabPaths.for_lab("div-s2i-native", weave_home=weave_home)
    policy, prepared = _init_seq2init_native_portfolio_lab(paths, contig_len=200_000, seed=71)

    db = LabDB(paths.db_path)
    global_db = GlobalLeaseDB(paths.global_leases_db)
    ws = WorkspaceManager(paths, lab_id=policy.lab_id, db=db)
    lease_mgr = LeaseManager(
        global_db,
        policy.lab_id,
        {},
        max_budget=policy.max_compute_budget,
        reserve_budget=0.0,
        auto_start_reaper=False,
    )
    ledger = LedgerStore(paths, db, policy.feedback_mode)
    task = get_task("seq2initiation")
    grader = BlindedGrader(
        paths,
        policy,
        task,
        BwrapSandbox(use_cgroups=False),
        ws,
        ledger,
        lease_mgr,
        prepared_splits=prepared,
        n_bootstrap_resamples=0,
    )
    try:
        # Seed 2 branches with opposite error phases dominating residuals
        for idx, (bid, cfg) in enumerate(
            (
                ("b1_wave_pos", {"base": 0.15, "amp": 0.14, "phase": 1.0}),
                ("b2_wave_neg", {"base": 0.15, "amp": 0.14, "phase": -1.0}),
            )
        ):
            wt, base_sha = ws.create_branch_worktree(bid)
            ckpt = wt / "ckpt"
            ckpt.mkdir(parents=True, exist_ok=True)
            (ckpt / "checkpoint.json").write_text(json.dumps(cfg), encoding="utf-8")
            db.upsert_branch(
                BranchRecord(
                    branch_id=bid,
                    lab_id=policy.lab_id,
                    display_name=bid,
                    architecture_family="wave",
                    color_slot=idx,
                    state=BranchState.ACTIVE,
                    base_commit=base_sha,
                    head_commit=base_sha,
                )
            )
            db.upsert_round_allocation(
                RoundAllocation(
                    round_id=1,
                    branch_id=bid,
                    budget_cap=10.0,
                    eval_cap=2,
                    status="running",
                )
            )

        tracemalloc.start()
        try:
            _raw1, ag1 = grader.run_val_eval(
                EvalRequest(
                    checkpoint="ckpt",
                    branch_id="b1_wave_pos",
                    round_id=1,
                    worktree_dir=paths.branch_worktree_dir("b1_wave_pos"),
                )
            )
            _raw2, ag2 = grader.run_val_eval(
                EvalRequest(
                    checkpoint="ckpt",
                    branch_id="b2_wave_neg",
                    round_id=1,
                    worktree_dir=paths.branch_worktree_dir("b2_wave_neg"),
                )
            )
            _cur, peak_bytes = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()

        assert peak_bytes < 32 * 1024 * 1024
        assert ag1.primary_score is not None and ag2.primary_score is not None
        assert ag2.most_complementary_eval_id == 1
        assert ag2.most_complementary_error_corr is not None
        assert ag2.most_complementary_error_corr < -0.5
        assert ag2.secondary_metrics["diversity"]["signature_kind"] == "streaming_binned_sample"

        sig1 = paths.archive_dir / "eval_0001" / "error_signature.npz"
        sig2 = paths.archive_dir / "eval_0002" / "error_signature.npz"
        assert sig1.is_file() and sig2.is_file()
        assert sig1.stat().st_size < 2 * 1024 * 1024
    finally:
        db.close()
        global_db.close()

    # Host status & weave web expose symmetric matrix & positive blend gain
    host_st = build_lab_status_payload(paths)
    p_host = host_st["portfolio"]
    assert p_host["diversity"]["redacted"] is False
    mat = p_host["error_correlation_matrix"]
    assert len(mat) == 2
    assert mat[0][0] == pytest.approx(1.0)
    assert mat[1][1] == pytest.approx(1.0)
    assert mat[0][1] == pytest.approx(mat[1][0])
    assert mat[0][1] < -0.5
    assert p_host["best_pair_blend_gain"] is not None
    assert p_host["best_pair_blend_gain"]["blend_gain"] > 0.0

    app = create_web_app(weave_home, "web-token-s2i")
    headers = {"Authorization": "Bearer web-token-s2i"}
    with TestClient(app) as client:
        for ep in (
            f"/api/labs/{paths.lab_home.name}/summary",
            f"/api/labs/{paths.lab_home.name}/live",
        ):
            resp = client.get(ep, headers=headers)
            assert resp.status_code == 200
            data = resp.json()
            assert data["portfolio"]["diversity"]["redacted"] is False
            assert data["portfolio"]["error_correlation_matrix"][0][1] < -0.5
            assert data["portfolio"]["best_pair_blend_gain"]["blend_gain"] > 0.0


@pytest.mark.parametrize("mode", [FeedbackMode.LADDER, FeedbackMode.THRESHOLDOUT])
def test_portfolio_diversity_redaction_ladder_and_thresholdout(
    sandbox_tmp_dir: Path,
    mode: FeedbackMode,
) -> None:
    weave_home = sandbox_tmp_dir / ".weave"
    paths = LabPaths.for_lab(f"div-redact-{mode.value}", weave_home=weave_home)
    policy, prepared, _val_targets = _init_seq2func_portfolio_lab(
        paths, feedback_mode=mode, ladder_step=0.25, seed=83
    )

    db = LabDB(paths.db_path)
    global_db = GlobalLeaseDB(paths.global_leases_db)
    ws = WorkspaceManager(paths, lab_id=policy.lab_id, db=db)
    lease_mgr = LeaseManager(
        global_db,
        policy.lab_id,
        {},
        max_budget=policy.max_compute_budget,
        reserve_budget=0.0,
        auto_start_reaper=False,
    )
    ledger = LedgerStore(paths, db, policy.feedback_mode)
    grader = BlindedGrader(
        paths,
        policy,
        get_task("seq2function"),
        BwrapSandbox(use_cgroups=False),
        ws,
        ledger,
        lease_mgr,
        prepared_splits=prepared,
        n_bootstrap_resamples=0,
    )
    try:
        for idx, (bid, cfg) in enumerate(
            (
                ("b1_base", {"gc_weight": 2.4, "a_weight": 0.9, "bias": -0.8}),
                ("b2_nonimp", {"gc_weight": 2.41, "a_weight": -0.9, "bias": -0.8}),
            )
        ):
            wt, base_sha = ws.create_branch_worktree(bid)
            ckpt = wt / "ckpt"
            ckpt.mkdir(parents=True, exist_ok=True)
            (ckpt / "checkpoint.json").write_text(json.dumps(cfg), encoding="utf-8")
            db.upsert_branch(
                BranchRecord(
                    branch_id=bid,
                    lab_id=policy.lab_id,
                    display_name=bid,
                    architecture_family="mlp",
                    color_slot=idx,
                    state=BranchState.ACTIVE,
                    base_commit=base_sha,
                    head_commit=base_sha,
                )
            )
            db.upsert_round_allocation(
                RoundAllocation(
                    round_id=1,
                    branch_id=bid,
                    budget_cap=10.0,
                    eval_cap=2,
                    status="running",
                )
            )

        _raw1, ag1 = grader.run_val_eval(
            EvalRequest(
                checkpoint="ckpt",
                branch_id="b1_base",
                round_id=1,
                oof_score=0.70,
                worktree_dir=paths.branch_worktree_dir("b1_base"),
            )
        )
        raw2, ag2 = grader.run_val_eval(
            EvalRequest(
                checkpoint="ckpt",
                branch_id="b2_nonimp",
                round_id=1,
                oof_score=0.70,
                worktree_dir=paths.branch_worktree_dir("b2_nonimp"),
            )
        )

        # Zone 1 raw receipt retains diversity; agent receipt #2 is redacted
        assert raw2.most_complementary_eval_id == 1
        assert ag2.redacted is True
        assert ag2.max_error_corr_to_prior is None
        assert ag2.most_complementary_eval_id is None
        assert ag2.most_complementary_error_corr is None
        assert ag2.secondary_metrics == {}
        if mode == FeedbackMode.THRESHOLDOUT:
            assert ag1.redacted is True
            assert ag1.max_error_corr_to_prior is None
            assert ag1.secondary_metrics == {}
    finally:
        db.close()
        global_db.close()

    # Check agent-facing sanitized_records, portfolio_status_payload, host status & weave web
    san_eval2_file = paths.sanitized_records_dir / "eval_0002.json"
    if san_eval2_file.is_file():
        san_doc = json.loads(san_eval2_file.read_text(encoding="utf-8"))
        assert san_doc["redacted"] is True
        assert san_doc["max_error_corr_to_prior"] is None
        assert san_doc["most_complementary_eval_id"] is None
        assert san_doc["most_complementary_error_corr"] is None
        assert san_doc["secondary_metrics"] == {}
    san_ledger_lines = [
        json.loads(line)
        for line in paths.sanitized_ledger_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    san_eval2_entries = [
        e for e in san_ledger_lines if e.get("kind") == "eval" and e["payload"]["eval_id"] == 2
    ]
    assert len(san_eval2_entries) == 1
    assert san_eval2_entries[0]["payload"]["redacted"] is True
    assert san_eval2_entries[0]["payload"]["max_error_corr_to_prior"] is None
    assert san_eval2_entries[0]["payload"]["most_complementary_eval_id"] is None
    assert san_eval2_entries[0]["payload"]["most_complementary_error_corr"] is None

    # PortfolioOrchestrator.portfolio_status_payload() respects redaction rules
    with LabDaemon(paths, sandbox=BwrapSandbox()) as daemon:
        assert daemon._portfolio is not None
        p_coord = daemon._portfolio.portfolio_status_payload()
        assert p_coord["error_correlation_matrix"] is None
        assert p_coord["best_pair_blend_gain"] is None
        if mode == FeedbackMode.THRESHOLDOUT:
            assert p_coord["diversity"]["redacted"] is True

    host_p = build_lab_status_payload(paths)["portfolio"]
    assert host_p["error_correlation_matrix"] is None
    assert host_p["best_pair_blend_gain"] is None

    # Check weave web redaction: matrix and blend gain MUST ALWAYS be redacted under both
    # `ladder` and `thresholdout`.
    app = create_web_app(weave_home, f"tok-{mode.value}")
    headers = {"Authorization": f"Bearer tok-{mode.value}"}
    with TestClient(app) as client:
        for ep in (
            f"/api/labs/{paths.lab_home.name}/summary",
            f"/api/labs/{paths.lab_home.name}/live",
        ):
            resp = client.get(ep, headers=headers)
            assert resp.status_code == 200
            p_web = resp.json()["portfolio"]
            assert p_web["diversity"]["redacted"] is True
            assert p_web["error_correlation_matrix"] is None
            assert p_web["best_pair_blend_gain"] is None

        # Even if a stored receipt in Zone 1 has redacted=True, /receipts/{id} redacts diversity
        rec2 = client.get(f"/api/labs/{paths.lab_home.name}/receipts/2", headers=headers).json()
        assert rec2["eval_id"] == 2
        assert "val_labels" not in json.dumps(rec2)


def test_portfolio_diversity_ladder_revealed_exposes_to_coordinator_but_redacts_on_web(
    sandbox_tmp_dir: Path,
) -> None:
    weave_home = sandbox_tmp_dir / ".weave"
    paths = LabPaths.for_lab("div-ladder-revealed", weave_home=weave_home)
    policy, prepared, _val_targets = _init_seq2func_portfolio_lab(
        paths, feedback_mode=FeedbackMode.LADDER, ladder_step=0.01, seed=89
    )

    db = LabDB(paths.db_path)
    global_db = GlobalLeaseDB(paths.global_leases_db)
    ws = WorkspaceManager(paths, lab_id=policy.lab_id, db=db)
    lease_mgr = LeaseManager(
        global_db,
        policy.lab_id,
        {},
        max_budget=policy.max_compute_budget,
        reserve_budget=0.0,
        auto_start_reaper=False,
    )
    ledger = LedgerStore(paths, db, policy.feedback_mode)
    grader = BlindedGrader(
        paths,
        policy,
        get_task("seq2function"),
        BwrapSandbox(use_cgroups=False),
        ws,
        ledger,
        lease_mgr,
        prepared_splits=prepared,
        n_bootstrap_resamples=0,
    )
    try:
        # Both branches strictly improve by > ladder_step (0.01), so BOTH are revealed!
        for idx, (bid, cfg) in enumerate(
            (
                ("b1_weak", {"gc_weight": 1.2, "a_weight": 0.9, "bias": -0.5}),
                ("b2_strong", {"gc_weight": 2.9, "a_weight": -0.3, "bias": -1.0}),
            )
        ):
            wt, base_sha = ws.create_branch_worktree(bid)
            ckpt = wt / "ckpt"
            ckpt.mkdir(parents=True, exist_ok=True)
            (ckpt / "checkpoint.json").write_text(json.dumps(cfg), encoding="utf-8")
            db.upsert_branch(
                BranchRecord(
                    branch_id=bid,
                    lab_id=policy.lab_id,
                    display_name=bid,
                    architecture_family="mlp",
                    color_slot=idx,
                    state=BranchState.ACTIVE,
                    base_commit=base_sha,
                    head_commit=base_sha,
                )
            )
            db.upsert_round_allocation(
                RoundAllocation(
                    round_id=1,
                    branch_id=bid,
                    budget_cap=10.0,
                    eval_cap=2,
                    status="running",
                )
            )

        _r1, ag1 = grader.run_val_eval(
            EvalRequest(
                checkpoint="ckpt",
                branch_id="b1_weak",
                round_id=1,
                worktree_dir=paths.branch_worktree_dir("b1_weak"),
            )
        )
        _r2, ag2 = grader.run_val_eval(
            EvalRequest(
                checkpoint="ckpt",
                branch_id="b2_strong",
                round_id=1,
                worktree_dir=paths.branch_worktree_dir("b2_strong"),
            )
        )
        assert ag1.redacted is False
        assert ag2.redacted is False
        assert ag2.most_complementary_eval_id == 1
    finally:
        db.close()
        global_db.close()

    # Coordinator portfolio_status_payload() AND verified_evidence.md redact under LADDER (H8)
    with LabDaemon(paths, sandbox=BwrapSandbox()) as daemon:
        assert daemon._portfolio is not None
        p_coord = daemon._portfolio.portfolio_status_payload()
        assert p_coord["diversity"]["redacted"] is True
        assert p_coord["error_correlation_matrix"] is None
        assert p_coord["best_pair_blend_gain"] is None
        ev_md_path = daemon._portfolio.refresh_verified_evidence()
        ev_md_text = ev_md_path.read_text(encoding="utf-8")
        assert "_Redacted (ladder feedback mode)._" in ev_md_text

    # weave web STILL redacts matrix & blend gain under LADDER
    app = create_web_app(weave_home, "tok-ladder-rev")
    headers = {"Authorization": "Bearer tok-ladder-rev"}
    with TestClient(app) as client:
        for ep in (
            f"/api/labs/{paths.lab_home.name}/summary",
            f"/api/labs/{paths.lab_home.name}/live",
        ):
            p_web = client.get(ep, headers=headers).json()["portfolio"]
            assert p_web["diversity"]["redacted"] is True
            assert p_web["error_correlation_matrix"] is None
            assert p_web["best_pair_blend_gain"] is None


def test_legacy_lab_db_without_diversity_or_steering_tables_loads_safely(
    sandbox_tmp_dir: Path,
) -> None:
    weave_home = sandbox_tmp_dir / ".weave"
    paths = LabPaths.for_lab("legacy-no-new-tables", weave_home=weave_home)
    paths.ensure_dirs(create_worktree=False)

    policy = CampaignPolicy(
        lab_id="legacy-no-new-tables",
        task_name="seq2function",
        primary_metric="fragment_all.pearson_r",
        higher_is_better=True,
        allowed_backends=["local"],
        max_compute_budget=10.0,
        max_val_evals=5,
        feedback_mode=FeedbackMode.FULL,
        eval_isolation_mode=EvalIsolationMode.STRICT_BLIND,
        egress_profile=EgressProfile.OFFLINE,
        exploration_mode=ExplorationMode.PORTFOLIO,
        portfolio_branches=2,
        max_parallel_branches=1,
    )
    paths.policy_path.write_text(policy.canonical_json() + "\n", encoding="utf-8")
    paths.policy_sha256_path.write_text(policy.canonical_sha256() + "\n", encoding="utf-8")

    ev1 = EvalReceipt(
        eval_id=1,
        lab_id=policy.lab_id,
        branch_id="b1",
        round_id=1,
        phase="research",
        primary_metric=policy.primary_metric,
        higher_is_better=True,
        primary_score=0.75,
        backend="local",
        created_at=datetime.now(UTC),
    )

    # Create a legacy lab.db WITHOUT eval_diversity_pairs or steering_notes tables
    conn = sqlite3.connect(paths.db_path)
    try:
        conn.executescript(
            """
            CREATE TABLE campaign_meta (
                key TEXT PRIMARY KEY,
                value_json TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE TABLE evals (
                eval_id INTEGER PRIMARY KEY,
                lab_id TEXT NOT NULL,
                phase TEXT NOT NULL,
                primary_metric TEXT NOT NULL,
                higher_is_better INTEGER NOT NULL,
                primary_score REAL,
                feedback_mode TEXT NOT NULL,
                redacted INTEGER NOT NULL,
                sbs_score REAL,
                infer_s REAL NOT NULL,
                ckpt_mb REAL NOT NULL,
                compute_cost REAL NOT NULL,
                backend TEXT NOT NULL,
                gpu_shape TEXT,
                isolation_tier TEXT NOT NULL,
                eval_isolation_mode TEXT NOT NULL,
                git_commit TEXT,
                code_tree_sha256 TEXT,
                checkpoint_sha256 TEXT,
                lease_id TEXT,
                branch_id TEXT,
                round_id INTEGER,
                created_at TEXT NOT NULL,
                receipt_json TEXT NOT NULL,
                sanitized_receipt_json TEXT
            );
            CREATE TABLE decisions (
                decision_id INTEGER PRIMARY KEY AUTOINCREMENT,
                lab_id TEXT NOT NULL,
                action TEXT NOT NULL,
                eval_id INTEGER,
                promoted INTEGER NOT NULL,
                best_eval_id INTEGER,
                branch_id TEXT,
                round_id INTEGER,
                created_at TEXT NOT NULL,
                record_json TEXT NOT NULL
            );
            CREATE TABLE branches (
                branch_id TEXT PRIMARY KEY,
                lab_id TEXT NOT NULL,
                display_name TEXT NOT NULL,
                architecture_family TEXT NOT NULL,
                state TEXT NOT NULL,
                color_slot INTEGER NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                record_json TEXT NOT NULL
            );
            CREATE TABLE portfolio_rounds (
                round_id INTEGER NOT NULL,
                branch_id TEXT NOT NULL,
                budget_cap REAL NOT NULL,
                eval_cap INTEGER NOT NULL,
                directives TEXT NOT NULL,
                status TEXT NOT NULL,
                cost_spent REAL NOT NULL,
                evals_used INTEGER NOT NULL,
                started_at TEXT,
                finished_at TEXT,
                PRIMARY KEY (round_id, branch_id)
            );
            """
        )
        now_iso = datetime.now(UTC).isoformat()
        conn.execute(
            """
            INSERT INTO evals (
                eval_id, lab_id, phase, primary_metric, higher_is_better,
                primary_score, feedback_mode, redacted, sbs_score, infer_s,
                ckpt_mb, compute_cost, backend, gpu_shape, isolation_tier,
                eval_isolation_mode, git_commit, code_tree_sha256,
                checkpoint_sha256, lease_id, branch_id, round_id,
                created_at, receipt_json, sanitized_receipt_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                1,
                policy.lab_id,
                "research",
                policy.primary_metric,
                1,
                0.75,
                "full",
                0,
                None,
                0.2,
                1.0,
                0.0,
                "local",
                None,
                "tier_a_strict",
                "strict-blind",
                None,
                None,
                None,
                None,
                "b1",
                1,
                now_iso,
                ev1.model_dump_json(),
                ev1.model_dump_json(),
            ),
        )
        br = BranchRecord(
            branch_id="b1",
            lab_id=policy.lab_id,
            display_name="Legacy Branch",
            architecture_family="cnn",
            color_slot=0,
            state=BranchState.ACTIVE,
            best_eval_id=1,
        )
        conn.execute(
            """
            INSERT INTO branches (
                branch_id, lab_id, display_name, architecture_family,
                state, color_slot, created_at, updated_at, record_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "b1",
                policy.lab_id,
                "Legacy Branch",
                "cnn",
                "active",
                0,
                now_iso,
                now_iso,
                br.model_dump_json(),
            ),
        )
        conn.commit()
    finally:
        conn.close()

    # Read-only host reporting & weave web must NOT fail with OperationalError
    status_payload = build_lab_status_payload(paths)
    assert status_payload["steering_note_count"] == 0
    assert status_payload["portfolio"]["error_correlation_matrix"] is None

    report_data = build_campaign_report_data(paths)
    assert report_data["lab_id"] == policy.lab_id

    app = create_web_app(weave_home, "tok-legacy")
    headers = {"Authorization": "Bearer tok-legacy"}
    with TestClient(app) as client:
        for ep in (
            "/api/labs",
            f"/api/labs/{policy.lab_id}/summary",
            f"/api/labs/{policy.lab_id}/live",
            f"/api/labs/{policy.lab_id}/steering",
            f"/api/labs/{policy.lab_id}/receipts/1",
        ):
            r = client.get(ep, headers=headers)
            assert r.status_code == 200, f"Unexpected status on {ep}: {r.text}"
        steering_resp = client.get(
            f"/api/labs/{policy.lab_id}/steering", headers=headers
        )
        assert steering_resp.json()["notes"] == []
