"""Red-team boundary, memory, concurrency, and symlink probes for #2 and #5."""

from __future__ import annotations

import asyncio
import json
import math
import subprocess
import sys
import threading
import tracemalloc
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from starlette.testclient import TestClient

from weave.agents.base import MeterSnapshot
from weave.agents.prompt import format_meter_line
from weave.lab.db import GlobalLeaseDB, LabDB
from weave.lab.diversity import (
    build_streaming_error_signature,
    compute_signature_error_corr,
    load_error_signature,
    save_error_signature,
)
from weave.lab.engine import LabDaemon
from weave.lab.grader import BlindedGrader, EvalRequest
from weave.lab.leases import LeaseManager
from weave.lab.ledger import LedgerStore, verify_lab_integrity
from weave.lab.portfolio import build_portfolio_diversity
from weave.lab.workspace import WorkspaceManager
from weave.paths import LabPaths, SymlinkViolationError
from weave.sandbox import BwrapSandbox
from weave.tasks.base import DatasetBundle, PreparedSplitFiles
from weave.tasks.registry import get_task
from weave.tasks.seq2initiation import Seq2InitiationTask
from weave.types import (
    BranchRecord,
    BranchState,
    CampaignPolicy,
    EgressProfile,
    EvalIsolationMode,
    EvalReceipt,
    ExplorationMode,
    FeedbackMode,
    RoundAllocation,
    TargetKind,
)
from weave.web.api import send_control_command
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
    cfg = json.loads((args.checkpoint / "checkpoint.json").read_text(encoding="utf-8"))
    mode = cfg.get("mode", "linear")
    vals: list[float] = []
    for i, seq in enumerate(df["sequence"].tolist()):
        s = str(seq).upper()
        gc = (s.count("G") + s.count("C")) / max(1, len(s))
        ac = s.count("A") / max(1, len(s))
        if mode == "nan" and i == 0:
            vals.append(float("nan"))
        elif mode == "inf" and i == 0:
            vals.append(float("inf"))
        elif mode == "const":
            vals.append(float(cfg.get("c", 0.5)))
        else:
            vals.append(
                float(cfg.get("gc_w", 3.0)) * gc
                + float(cfg.get("a_w", 0.0)) * ac
                + float(cfg.get("bias", -1.0))
            )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {"row_id": df["row_id"].tolist(), "target": np.asarray(vals, dtype=np.float64)}
    ).to_parquet(args.output, index=False)


if __name__ == "__main__":
    main()
"""


def _setup_s2f_lab(
    root: Path,
    lab_id: str,
    *,
    feedback_mode: FeedbackMode = FeedbackMode.FULL,
    exploration_mode: ExplorationMode = ExplorationMode.PORTFOLIO,
    max_compute_budget: float = 20.0,
    max_val_evals: int = 10,
    seed: int = 101,
) -> tuple[LabPaths, CampaignPolicy, PreparedSplitFiles]:
    weave_home = root / ".weave"
    paths = LabPaths.for_lab(lab_id, weave_home=weave_home)
    paths.ensure_dirs(create_worktree=False)
    policy = CampaignPolicy(
        lab_id=lab_id,
        task_name="seq2function",
        primary_metric="fragment_all.pearson_r",
        higher_is_better=True,
        allowed_backends=["local"],
        allowed_gpus=[],
        max_compute_budget=max_compute_budget,
        reserve_budget=0.0,
        max_val_evals=max_val_evals,
        baseline_max_evals=2,
        feedback_mode=feedback_mode,
        ladder_step=0.05,
        eval_isolation_mode=EvalIsolationMode.STRICT_BLIND,
        egress_profile=EgressProfile.OFFLINE,
        rc_consistency_enabled=False,
        exploration_mode=exploration_mode,
        portfolio_branches=3 if exploration_mode == ExplorationMode.PORTFOLIO else 1,
        max_parallel_branches=2 if exploration_mode == ExplorationMode.PORTFOLIO else 1,
        shared_eda_enabled=False,
    )
    paths.policy_path.write_text(policy.canonical_json() + "\n", encoding="utf-8")
    paths.policy_sha256_path.write_text(policy.canonical_sha256() + "\n", encoding="utf-8")

    rng = np.random.default_rng(seed)
    bases = np.array(["A", "C", "G", "T"])

    def _seqs(n: int) -> list[str]:
        return ["".join(bases[rng.integers(0, 4, size=40)].tolist()) for _ in range(n)]

    def _gc(s: str) -> float:
        return (s.count("G") + s.count("C")) / max(1, len(s))

    raw_dir = paths.lab_home / "raw_inputs"
    raw_dir.mkdir(parents=True, exist_ok=True)
    tr_seqs = _seqs(24)
    va_seqs = _seqs(30)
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
        ledger.write_anchors(
            {"trivial": task.compute_trivial_floor(prepared, primary_metric=policy.primary_metric)}
        )
    finally:
        db.close()

    ws = WorkspaceManager(paths, lab_id=policy.lab_id)
    ws.init_greenfield({"predict.py": _S2F_PREDICT, "requirements.txt": "numpy\npandas\n"})
    return paths, policy, prepared


def test_diversity_math_and_grader_boundaries(sandbox_tmp_dir: Path) -> None:
    """Probe 0-prior, identical, opposite, orthogonal, constant, NaN/Inf, tie-break, symlinks."""
    yt = np.linspace(0.0, 1.0, 1000)
    e1 = np.sin(np.arange(1000) * 0.1)
    sig_1 = build_streaming_error_signature(yt, yt + e1)
    assert math.isclose(
        compute_signature_error_corr(sig_1, build_streaming_error_signature(yt, yt + e1)) or 0.0,
        1.0,
        abs_tol=1e-6,
    )
    assert math.isclose(
        compute_signature_error_corr(sig_1, build_streaming_error_signature(yt, yt - e1)) or 0.0,
        -1.0,
        abs_tol=1e-6,
    )
    r_orth = compute_signature_error_corr(
        sig_1,
        build_streaming_error_signature(yt, yt + np.cos(np.arange(1000) * 0.1)),
    )
    assert r_orth is not None and abs(r_orth) < 0.05
    assert (
        compute_signature_error_corr(
            sig_1,
            build_streaming_error_signature(np.zeros(1000), np.full(1000, 0.5)),
        )
        is None
    )
    assert (
        compute_signature_error_corr(
            sig_1,
            build_streaming_error_signature(yt[:500], yt[:500] + e1[:500]),
        )
        is None
    )

    paths, policy, prepared = _setup_s2f_lab(sandbox_tmp_dir / "div", "div-probe")
    db = LabDB(paths.db_path)
    global_db = GlobalLeaseDB(paths.global_leases_db)
    ws = WorkspaceManager(paths, lab_id=policy.lab_id, db=db)
    lm = LeaseManager(
        global_db,
        policy.lab_id,
        {},
        max_budget=20.0,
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
        lm,
        prepared_splits=prepared,
        n_bootstrap_resamples=0,
    )
    try:
        for i, (bid, cfg) in enumerate(
            [
                ("b1", {"mode": "linear", "gc_w": 2.0, "a_w": 0.5, "bias": -0.5}),
                ("b2", {"mode": "linear", "gc_w": 2.0, "a_w": 0.5, "bias": -0.5}),
                ("b3", {"mode": "linear", "gc_w": 2.0, "a_w": -0.5, "bias": -0.5}),
                ("b4_nan", {"mode": "nan"}),
                ("b5_inf", {"mode": "inf"}),
                ("b6_const", {"mode": "const", "c": 0.25}),
            ]
        ):
            wt, sha = ws.create_branch_worktree(bid)
            ckpt = wt / "ckpt"
            ckpt.mkdir(parents=True, exist_ok=True)
            (ckpt / "checkpoint.json").write_text(json.dumps(cfg), encoding="utf-8")
            db.upsert_branch(
                BranchRecord(
                    branch_id=bid,
                    lab_id=policy.lab_id,
                    display_name=bid,
                    architecture_family=f"fam_{i}",
                    color_slot=i,
                    state=BranchState.ACTIVE,
                    base_commit=sha,
                    head_commit=sha,
                )
            )
            db.upsert_round_allocation(
                RoundAllocation(
                    round_id=1,
                    branch_id=bid,
                    budget_cap=5.0,
                    eval_cap=5,
                    status="running",
                )
            )

        r1, a1 = grader.run_val_eval(
            EvalRequest(
                checkpoint="ckpt",
                branch_id="b1",
                round_id=1,
                worktree_dir=paths.branch_worktree_dir("b1"),
            )
        )
        assert a1.max_error_corr_to_prior is None
        assert a1.most_complementary_eval_id is None
        assert a1.most_complementary_error_corr is None

        r2, a2 = grader.run_val_eval(
            EvalRequest(
                checkpoint="ckpt",
                branch_id="b2",
                round_id=1,
                worktree_dir=paths.branch_worktree_dir("b2"),
            )
        )
        assert a2.max_error_corr_to_prior == pytest.approx(1.0, abs=1e-6)

        _r3, a3 = grader.run_val_eval(
            EvalRequest(
                checkpoint="ckpt",
                branch_id="b3",
                round_id=1,
                worktree_dir=paths.branch_worktree_dir("b3"),
            )
        )
        assert a3.most_complementary_eval_id == 1

        for bid in ("b4_nan", "b5_inf", "b6_const"):
            r_bad, a_bad = grader.run_val_eval(
                EvalRequest(
                    checkpoint="ckpt",
                    branch_id=bid,
                    round_id=1,
                    worktree_dir=paths.branch_worktree_dir(bid),
                )
            )
            assert r_bad.primary_score is None
            assert a_bad.max_error_corr_to_prior is None
            assert a_bad.most_complementary_eval_id is None
            assert not (
                paths.archive_dir / f"eval_{r_bad.eval_id:04d}" / "error_signature.npz"
            ).exists()

        # Symlink trap on error_signature.npz & reverse-order tie-breaking in _grade_worker
        sym_dir = sandbox_tmp_dir / "sym_trap"
        sym_dir.mkdir(parents=True, exist_ok=True)
        outside = sym_dir / "outside.txt"
        outside.write_text("secret", encoding="utf-8")
        sym_sig = sym_dir / "error_signature.npz"
        sym_sig.symlink_to(outside)
        with pytest.raises(SymlinkViolationError):
            save_error_signature(sym_sig, sig_1)
        with pytest.raises(SymlinkViolationError):
            load_error_signature(sym_sig)

        req_file = sym_dir / "req.json"
        out_file = sym_dir / "out.json"
        sig_e1 = paths.archive_dir / "eval_0001" / "error_signature.npz"
        sig_e2 = paths.archive_dir / "eval_0002" / "error_signature.npz"
        ev3_preds = paths.archive_dir / "eval_0003" / "val_preds_unpermuted.parquet"
        req_file.write_text(
            json.dumps(
                {
                    "mode": "val",
                    "task_name": "seq2function",
                    "prepared_splits": prepared.model_dump(mode="json"),
                    "predictions_path": str(ev3_preds),
                    "primary_metric": policy.primary_metric,
                    "n_resamples": 0,
                    "signature_out_path": str(sym_dir / "out_sig.npz"),
                    "prior_evals": [
                        {
                            "eval_id": 2,
                            "branch_id": "b2",
                            "primary_score": r2.primary_score,
                            "signature_path": str(sig_e2),
                        },
                        {
                            "eval_id": 1,
                            "branch_id": "b1",
                            "primary_score": r1.primary_score,
                            "signature_path": str(sig_e1),
                        },
                    ],
                }
            ),
            encoding="utf-8",
        )
        proc = subprocess.run(
            [
                sys.executable,
                "-I",
                "-m",
                "weave.lab._grade_worker",
                "--request",
                str(req_file),
                "--output",
                str(out_file),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr
        assert json.loads(out_file.read_text(encoding="utf-8"))["diversity"][
            "most_complementary_eval_id"
        ] == 1
    finally:
        db.close()
        global_db.close()

    div_partial = build_portfolio_diversity(
        archive_dir=paths.archive_dir,
        branches=[
            BranchRecord(
                branch_id="b_a",
                lab_id="l",
                display_name="A",
                architecture_family="f1",
                color_slot=0,
                best_eval_id=1,
            ),
            BranchRecord(
                branch_id="b_b",
                lab_id="l",
                display_name="B",
                architecture_family="f2",
                color_slot=1,
                best_eval_id=None,
            ),
            BranchRecord(
                branch_id="b_c",
                lab_id="l",
                display_name="C",
                architecture_family="f3",
                color_slot=2,
                best_eval_id=2,
            ),
        ],
        eligible_evals=[
            EvalReceipt(
                eval_id=1,
                lab_id="l",
                branch_id="b_a",
                phase="research",
                primary_metric="m",
                higher_is_better=True,
                primary_score=0.8,
                backend="local",
            ),
            EvalReceipt(
                eval_id=2,
                lab_id="l",
                branch_id="b_c",
                phase="research",
                primary_metric="m",
                higher_is_better=True,
                primary_score=0.7,
                backend="local",
            ),
        ],
        pairs=[
            {
                "eval_a": 1,
                "eval_b": 2,
                "primary_metric": "m",
                "error_corr": -0.25,
                "blend_score": 0.85,
                "best_single_score": 0.8,
                "blend_gain": 0.05,
            }
        ],
        primary_metric="m",
        higher_is_better=True,
        feedback_mode=FeedbackMode.FULL,
    )
    mat = div_partial["error_correlation_matrix"]
    assert mat == [[1.0, None, -0.25], [None, None, None], [-0.25, None, 1.0]]


def test_seq2initiation_streaming_peak_ram_under_32mib_for_multi_million_positions(
    sandbox_tmp_dir: Path,
) -> None:
    """Regression probe: arrays >= STREAMING_CHUNK_SIZE (2M) must stay <= 32 MiB peak RAM."""
    sub_root = sandbox_tmp_dir / "s2i_4m"
    sub_root.mkdir(parents=True, exist_ok=True)
    contig_len = 4_000_000
    labels_path = sub_root / "val_labels.npz"
    preds_a_path = sub_root / "preds_a.npz"
    preds_b_path = sub_root / "preds_b.npz"
    sig_a_path = sub_root / "sig_a.npz"
    sig_b_path = sub_root / "sig_b.npz"

    targets = np.zeros(contig_len, dtype=np.float32)
    targets[::500] = 0.8
    wave = (0.05 * np.sin(np.arange(contig_len, dtype=np.float32) * 0.01)).astype(np.float32)
    np.savez(labels_path, targets=targets)
    np.savez(preds_a_path, preds=np.clip(targets + wave, 0.0, 1.0).astype(np.float32))
    np.savez(preds_b_path, preds=np.clip(targets - wave, 0.0, 1.0).astype(np.float32))
    del targets, wave

    dummy_in = sub_root / "inputs.yaml"
    dummy_in.write_text(f"total_positions: {contig_len}\n", encoding="utf-8")
    dummy_tr = sub_root / "train.npz"
    dummy_tr.write_bytes(b"")
    prepared = PreparedSplitFiles(
        task_name="seq2initiation",
        target_kind=TargetKind.PROFILE_1D,
        id_column="row_id",
        target_columns=["csrna_track"],
        train_path=dummy_tr,
        val_inputs_path=dummy_in,
        val_labels_path=labels_path,
        val_inputs_mount_dir=sub_root,
        example_submission_path=dummy_in,
        prediction_file_ext=".npz",
        n_train=1,
        n_val=1,
        dataset_sha256="0" * 64,
        metadata={
            "geometry": "native_intervals",
            "is_multitrack": False,
            "config": {"preset": "epic", "val_mask": "all"},
        },
    )
    task = get_task("seq2initiation")
    assert isinstance(task, Seq2InitiationTask)

    tracemalloc.start()
    try:
        task.build_error_signature(prepared, preds_a_path, sig_a_path)
        task.build_error_signature(prepared, preds_b_path, sig_b_path)
        task.compute_pair_blend_gain(
            prepared,
            preds_a_path,
            preds_b_path,
            primary_metric="epic.geom_mean",
            sig_a_path=sig_a_path,
            sig_b_path=sig_b_path,
        )
        _cur, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert peak_bytes <= 32 * 1024 * 1024, (
        f"Streaming peak RAM {peak_bytes / (1024 * 1024):.2f} MiB exceeds 32 MiB spec bound"
    )


def test_steering_validation_atomicity_and_concurrency(sandbox_tmp_dir: Path) -> None:
    """Probe steering validation, atomic rejection, zero nagging, web CSRF, and concurrency."""
    footer0 = format_meter_line(
        MeterSnapshot(
            turn=1,
            context_tokens=100,
            tokens_in=50,
            tokens_out=20,
            api_cost_usd=0.01,
            compute_used=1.0,
            compute_limit=10.0,
            val_evals_used=1,
            max_val_evals=5,
            elapsed_s=12.0,
        )
    )
    assert len(footer0.splitlines()) == 2
    assert "steering" not in footer0.lower()

    paths, _, _ = _setup_s2f_lab(
        sandbox_tmp_dir / "steer",
        "steer-probe",
        exploration_mode=ExplorationMode.PORTFOLIO,
        max_compute_budget=10.0,
        max_val_evals=4,
    )

    async def _run() -> None:
        with LabDaemon(paths, sandbox=BwrapSandbox()) as daemon:
            _, sha = daemon.workspace.create_branch_worktree("b1")
            daemon.db.upsert_branch(
                BranchRecord(
                    branch_id="b1",
                    lab_id=daemon.policy.lab_id,
                    display_name="b1",
                    architecture_family="cnn",
                    color_slot=0,
                    state=BranchState.ACTIVE,
                    base_commit=sha,
                    head_commit=sha,
                )
            )
            sock = daemon.control_sock
            assert not (paths.records_dir / "steering_notes.md").exists()

            for bad_params in (
                {"note": "   \n\t "},
                {"note": "🚀" * 4097},  # > 16,384 UTF-8 bytes
                {"note": "bad\x00note"},
                {"note": "hi", "target_branch": "unknown_branch"},
                {"max_compute_budget": 9.0},
                {"add_budget": -1.0},
                {"add_budget": 1.0, "max_compute_budget": 12.0},
                {"max_val_evals": 3},
                {"add_evals": 0},
                {"add_evals": 1, "max_val_evals": 6},
                {"note": "MUST_NOT_PERSIST", "max_compute_budget": 5.0},
            ):
                resp = await send_control_command(sock, "steer", params=bad_params)
                assert resp is not None and resp.get("ok") is False
            assert daemon.db.count_steering_notes() == 0
            assert not (paths.records_dir / "steering_notes.md").exists()

            errors: list[str] = []
            stop_flag = threading.Event()

            def _verifier() -> None:
                while not stop_flag.is_set():
                    try:
                        daemon.verify_integrity()
                        daemon.build_meter_snapshot()
                    except Exception as exc:
                        errors.append(f"{type(exc).__name__}: {exc}")
                        return

            threads = [threading.Thread(target=_verifier, daemon=True) for _ in range(2)]
            for t in threads:
                t.start()
            for idx in range(10):
                ok_resp = await send_control_command(
                    sock,
                    "steer",
                    params={
                        "add_budget": 1.0,
                        "add_evals": 1,
                        "note": f"note {idx}",
                        "target_branch": "b1",
                    },
                )
                assert ok_resp is not None and ok_resp.get("ok") is True
            stop_flag.set()
            for t in threads:
                t.join(timeout=2.0)
            assert errors == []

    asyncio.run(_run())

    app = create_web_app(sandbox_tmp_dir / "steer" / ".weave", "tok-s")
    with TestClient(app) as client:
        assert client.get("/?token=tok-s").status_code == 200
        csrf = client.get("/api/session").json()["csrf_token"]
        assert (
            client.post(
                "/api/labs/steer-probe/steer",
                json={"note": "missing csrf"},
            ).status_code
            == 403
        )
        assert (
            client.post(
                "/api/labs/steer-probe/steer",
                headers={"X-Weave-CSRF": csrf},
                json={"note": "offline"},
            ).status_code
            == 409
        )


def test_steering_symlink_trap_fails_atomically_without_partial_ledger_mutation(
    sandbox_tmp_dir: Path,
) -> None:
    """Regression probe: symlink at steering_notes.md must fail BEFORE mutating DB/ledger."""
    paths, _, _ = _setup_s2f_lab(
        sandbox_tmp_dir / "sym_steer",
        "sym-steer",
        exploration_mode=ExplorationMode.SINGLE,
        max_compute_budget=10.0,
        max_val_evals=4,
    )
    outside = sandbox_tmp_dir / "outside_target.txt"
    outside.write_text("do not overwrite", encoding="utf-8")

    async def _run() -> dict[str, Any] | None:
        with LabDaemon(paths, sandbox=BwrapSandbox()) as daemon:
            (paths.records_dir / "steering_notes.md").symlink_to(outside)
            resp = await send_control_command(
                daemon.control_sock,
                "steer",
                params={"add_budget": 5.0, "note": "trap note"},
            )
            assert daemon.db.count_steering_notes() == 0
            assert len(daemon.ledger.read_entries()) == 0, (
                "Partial ledger entries persisted despite failed steer: "
                f"{[e.payload for e in daemon.ledger.read_entries()]}"
            )
            return resp

    resp = asyncio.run(_run())
    assert resp is not None and resp.get("ok") is False
    assert outside.read_text(encoding="utf-8") == "do not overwrite"
    pol_after = CampaignPolicy.model_validate_json(paths.policy_path.read_text(encoding="utf-8"))
    assert pol_after.max_compute_budget == pytest.approx(10.0)
    _, integ = verify_lab_integrity(paths)
    assert integ["policy_ok"] is True
    assert integ["ledger_ok"] is True


def test_redteam_egress_proxy_defaults_relay_path_method_and_uds_limits(
    sandbox_tmp_dir: Path,
) -> None:
    """M2 + M3: HostEgressProxy port allowlist, HostLlmRelay hardening, BaseUdsServer cap."""
    import socket
    import time

    from weave.lab._uds import BaseUdsServer
    from weave.lab.egress import HostEgressProxy, HostLlmRelay, _normalize_and_check_relay_path

    db = LabDB(sandbox_tmp_dir / "egress_test.db")
    try:
        # M2a: HostEgressProxy defaults to ports 80 and 443 only
        proxy = HostEgressProxy(
            sandbox_tmp_dir / "egress.sock",
            EgressProfile.PACKAGES_ONLY,
            db,
            extra_domains=["example.com"],
        )
        assert proxy._allowed_ports == frozenset({80, 443})
        assert proxy.is_domain_allowed("example.com")[0] is True

        # Verify non-80/443 CONNECT returns 403 over live UDS proxy
        with proxy.in_thread():
            c_proxy = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            c_proxy.settimeout(2.0)
            c_proxy.connect(str(sandbox_tmp_dir / "egress.sock"))
            c_proxy.sendall(b"CONNECT example.com:8443 HTTP/1.1\r\nHost: example.com:8443\r\n\r\n")
            resp_head = c_proxy.recv(512).decode("latin-1")
            c_proxy.close()
        assert "403" in resp_head

        # M2b: HostLlmRelay rejects double-encoded %25, ; matrix params, and non-POST methods
        allowed_prefixes = ("/v1/responses", "/v1beta/models/")
        assert _normalize_and_check_relay_path("/v1/responses", allowed_prefixes) == (
            "/v1/responses",
            "",
        )
        assert (
            _normalize_and_check_relay_path(
                "/v1beta/models/gemini-2.5-pro:generateContent", allowed_prefixes
            )
            is not None
        )
        assert (
            _normalize_and_check_relay_path("/v1/responses%252f..%252fadmin", allowed_prefixes)
            is None
        )
        assert _normalize_and_check_relay_path("/v1/responses;bypass=1", allowed_prefixes) is None
        assert _normalize_and_check_relay_path("/v1/files", allowed_prefixes) is None

        relay = HostLlmRelay(
            sandbox_tmp_dir / "relay.sock",
            "http://127.0.0.1:9",
            "test-key",
            ["/v1/responses"],
            db,
        )
        assert relay._allowed_methods == frozenset({"POST"})
        with relay.in_thread():
            c_rel = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            c_rel.settimeout(2.0)
            c_rel.connect(str(sandbox_tmp_dir / "relay.sock"))
            c_rel.sendall(b"DELETE /v1/responses HTTP/1.1\r\nHost: localhost\r\n\r\n")
            rel_head = c_rel.recv(512).decode("latin-1")
            c_rel.close()
        assert "405" in rel_head
    finally:
        db.close()

    # M3: BaseUdsServer enforces max_concurrent_clients
    class _SlowServer(BaseUdsServer):
        def __init__(self, sock: Path) -> None:
            super().__init__(sock, max_concurrent_clients=1)
            self.release = threading.Event()

        async def _handle_client(
            self,
            reader: asyncio.StreamReader,
            writer: asyncio.StreamWriter,
        ) -> None:
            await asyncio.to_thread(self.release.wait, 2.0)
            writer.write(b"ok\n")
            await writer.drain()

    sock_path = sandbox_tmp_dir / "cap.sock"
    srv = _SlowServer(sock_path)
    with srv.in_thread():
        c1 = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        c1.settimeout(2.0)
        c1.connect(str(sock_path))
        deadline = time.monotonic() + 1.0
        while len(srv._tasks) < 1 and time.monotonic() < deadline:
            time.sleep(0.01)

        c2 = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        c2.settimeout(1.0)
        c2.connect(str(sock_path))
        # Second connection is immediately closed (EOF) because max_concurrent_clients=1
        assert c2.recv(16) == b""
        c2.close()

        srv.release.set()
        assert c1.recv(16) == b"ok\n"
        c1.close()

