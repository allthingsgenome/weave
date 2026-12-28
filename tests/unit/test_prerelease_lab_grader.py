"""Pre-release Waves 1 + 2 regression tests for lab engine, grader, DB, ledger, and portfolio."""

from __future__ import annotations

import gzip
import json
import os
import socket
import stat
import subprocess
import sys
import threading
import time
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pandas as pd
import pytest

import weave.lab._grade_worker as grade_worker
from weave.cli.client import BrokerClient
from weave.connectors.base import (
    CapacityQuote,
    ConnectorCancelledError,
    JobRef,
    JobSpec,
    JobState,
    JobStatus,
    StageManifest,
    WorkerHandle,
)
from weave.lab.broker import BrokerTokenContext
from weave.lab.db import GlobalLeaseDB, LabDB, LeaseConflictError
from weave.lab.engine import (
    CampaignEngine,
    LabDaemon,
    _probe_control_sock_active,
    _read_control_token_safe,
)
from weave.lab.evidence import (
    extract_explicit_eval_citations,
    validate_findings_eval_citations,
)
from weave.lab.grader import (
    BlindedGrader,
    EvalLimitExceededError,
    EvalRequest,
    GraderError,
    PredictionValidationError,
    _compute_bundle_size_mb,
    _resolve_single_branch_remote_checkpoint_path,
)
from weave.lab.leases import LeaseManager
from weave.lab.ledger import (
    GENESIS_HASH,
    LedgerStore,
    compute_entry_hash,
    verify_lab_integrity,
)
from weave.lab.pareto import compute_pareto_frontier
from weave.lab.portfolio import PortfolioError, PortfolioOrchestrator
from weave.lab.workspace import WorkspaceManager
from weave.paths import LabPaths, PathContainmentError, SymlinkViolationError, atomic_write_text
from weave.sandbox import BwrapSandbox
from weave.tasks.base import EvalReport, PreparedSplitFiles, save_error_signature_npz
from weave.tasks.seq2function import TASK as SEQ2FUNC_TASK
from weave.types import (
    BranchRecord,
    BranchState,
    CampaignPolicy,
    DecisionAction,
    DecisionRecord,
    EvalIsolationMode,
    EvalLimits,
    EvalReceipt,
    ExplorationMode,
    FeedbackMode,
    IsolationTier,
    LeaseRecord,
    LeaseState,
    LedgerEntry,
)


def _write_policy(paths: LabPaths, policy: CampaignPolicy) -> None:
    paths.ensure_dirs()
    atomic_write_text(paths.policy_path, policy.model_dump_json(indent=2) + "\n", mode=0o600)
    atomic_write_text(
        paths.policy_sha256_path,
        f"{policy.canonical_sha256()}  policy.json\n",
        mode=0o600,
    )


def _make_seq2func_splits(paths: LabPaths) -> PreparedSplitFiles:
    data_dir = paths.lab_home / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    sealed_dir = paths.sealed_dir
    sealed_dir.mkdir(parents=True, exist_ok=True)

    seqs = [
        "ACGTACGTACGTACGTACGT",
        "GGGGCCCCGGGGCCCCGGGG",
        "TTTTAAAATTTTAAAATTTT",
        "GCGCGCGCATATATATGCGC",
        "ACGTGGGGCCCCAAAATTTT",
        "CCCCTTTTGGGGAAAACCCC",
    ]
    n = len(seqs)
    row_ids = [f"v{i}" for i in range(n)]
    targets = [float(i) * 0.25 + 0.1 for i in range(n)]

    train_path = data_dir / "train.parquet"
    pd.DataFrame({"row_id": [f"t{i}" for i in range(n)], "seq": seqs, "y": targets}).to_parquet(
        train_path, index=False
    )

    val_labels_path = sealed_dir / "val_labels.parquet"
    pd.DataFrame({"row_id": row_ids, "seq": seqs, "y": targets}).to_parquet(
        val_labels_path, index=False
    )

    perm = np.array([3, 0, 5, 1, 4, 2], dtype=np.int64)
    perm_path = sealed_dir / "val_row_permutation.npy"
    np.save(perm_path, perm)

    perm_ids = [row_ids[int(i)] for i in perm]
    perm_seqs = [seqs[int(i)] for i in perm]
    val_inputs_path = sealed_dir / "val_inputs_unlabeled.parquet"
    pd.DataFrame({"row_id": perm_ids, "seq": perm_seqs}).to_parquet(val_inputs_path, index=False)

    example_sub_path = data_dir / "example_submission.parquet"
    pd.DataFrame({"row_id": perm_ids, "y": [0.0] * n}).to_parquet(example_sub_path, index=False)

    prepared = PreparedSplitFiles(
        task_name="seq2function",
        target_kind="scalar",
        id_column="row_id",
        target_columns=["y"],
        n_train=n,
        n_val=n,
        train_path=train_path,
        val_inputs_path=val_inputs_path,
        val_labels_path=val_labels_path,
        val_permutation_path=perm_path,
        example_submission_path=example_sub_path,
        dataset_sha256="a" * 64,
    )
    atomic_write_text(
        sealed_dir / "prepared_splits.json",
        prepared.model_dump_json(indent=2) + "\n",
        mode=0o600,
    )
    return prepared


def _make_receipt(
    eval_id: int,
    *,
    lab_id: str = "test-lab",
    phase: str = "research",
    branch_id: str | None = None,
    round_id: int | None = None,
    primary_score: float | None = 0.75,
    feedback_mode: FeedbackMode = FeedbackMode.FULL,
    redacted: bool = False,
    oof_score: float | None = None,
    audit_flags: list[str] | None = None,
    created_at: datetime | None = None,
) -> EvalReceipt:
    return EvalReceipt(
        eval_id=eval_id,
        lab_id=lab_id,
        branch_id=branch_id,
        round_id=round_id,
        phase="baseline" if phase == "baseline" else "research",
        primary_metric="fragment_all.pearson_r",
        higher_is_better=True,
        primary_score=primary_score,
        feedback_mode=feedback_mode,
        redacted=redacted,
        oof_score=oof_score,
        infer_s=1.0,
        ckpt_mb=2.0,
        compute_cost=0.1,
        backend="local",
        git_commit=f"{eval_id:040x}",
        code_tree_sha256="c" * 64,
        audit_flags=list(audit_flags or []),
        created_at=created_at if created_at is not None else datetime.now(UTC),
    )


def _init_minimal_lab(
    paths: LabPaths,
    policy: CampaignPolicy,
    *,
    starter_files: dict[str, str] | None = None,
) -> PreparedSplitFiles:
    _write_policy(paths, policy)
    prepared = _make_seq2func_splits(paths)
    db = LabDB(paths.db_path)
    try:
        db.set_meta("prepared_splits", prepared.model_dump(mode="json"))
        ws = WorkspaceManager(paths, lab_id=policy.lab_id, db=db)
        files = {
            "train.py": "print('starter')\n",
            "predict.py": (
                "import argparse, pandas as pd\n"
                "p = argparse.ArgumentParser()\n"
                "p.add_argument('--input', required=True)\n"
                "p.add_argument('--checkpoint', required=True)\n"
                "p.add_argument('--output', required=True)\n"
                "a = p.parse_args()\n"
                "df = pd.read_parquet(a.input)\n"
                "pd.DataFrame({'row_id': df['row_id'], 'y': [0.5] * len(df)})"
                ".to_parquet(a.output, index=False)\n"
            ),
        }
        if starter_files:
            files.update(starter_files)
        ws.init_greenfield(files)
    finally:
        db.close()
    return prepared


def _inprocess_grade_worker(
    monkeypatch: pytest.MonkeyPatch,
    payload: dict[str, Any],
    _scratch_root: Path,
) -> dict[str, Any]:
    """Execute worktree `_grade_worker._execute_request` directly in-process for unit tests."""
    fake_sys = SimpleNamespace(flags=SimpleNamespace(isolated=True), stderr=sys.stderr)
    with monkeypatch.context() as mp:
        mp.setattr(grade_worker, "sys", fake_sys)
        try:
            return grade_worker._execute_request(payload)
        except ValueError as exc:
            raise PredictionValidationError(f"Host scorer validation failed: {exc}") from exc


# ---------------------------------------------------------------------------
# Cross-worker interface: _probe_control_sock_active + control.token
# ---------------------------------------------------------------------------


def test_probe_control_sock_active_sends_control_token_and_rejects_symlink_token(
    tmp_path: Path,
) -> None:
    sock_path = tmp_path / "control.sock"
    token_path = tmp_path / "control.token"
    secret = "tok-super-secret-123"
    token_path.write_text(f"  {secret}\n", encoding="utf-8")

    received: list[dict[str, Any]] = []
    ready = threading.Event()
    stop = threading.Event()

    def _serve() -> None:
        srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        srv.bind(str(sock_path))
        srv.listen(4)
        srv.settimeout(0.1)
        ready.set()
        try:
            while not stop.is_set():
                try:
                    conn, _ = srv.accept()
                except TimeoutError:
                    continue
                with conn:
                    raw = conn.recv(4096)
                    msg = json.loads(raw.decode("utf-8").strip())
                    received.append(msg)
                    if msg.get("token") == secret:
                        conn.sendall(b'{"ok":true}\n')
                    else:
                        conn.sendall(
                            b'{"ok":false,"error":"Unauthorized: invalid control token"}\n'
                        )
        finally:
            srv.close()

    thr = threading.Thread(target=_serve, daemon=True)
    thr.start()
    assert ready.wait(timeout=2.0)
    try:
        assert _probe_control_sock_active(sock_path) is True
        assert received[-1] == {"action": "ping", "token": secret}

        # Symlinked control.token must NOT be read (O_NOFOLLOW); unauthorized reply still active!
        outside = tmp_path / "outside.txt"
        outside.write_text(secret, encoding="utf-8")
        token_path.unlink()
        token_path.symlink_to(outside)
        assert _read_control_token_safe(sock_path) is None
        assert _probe_control_sock_active(sock_path) is True
        assert "token" not in received[-1]
    finally:
        stop.set()
        thr.join(timeout=2.0)


# ---------------------------------------------------------------------------
# C1: Coordinator branch_memory_dirs staging + Zone 3 local detached job guard
# ---------------------------------------------------------------------------


def test_c1_coordinator_branch_memory_dirs_staged_in_zone1_0700_and_rejects_symlink(
    tmp_path: Path,
) -> None:
    paths = LabPaths.for_lab("c1-coord", weave_home=tmp_path / ".weave")
    policy = CampaignPolicy(
        lab_id="c1-coord",
        primary_metric="y.pearson_r",
        exploration_mode=ExplorationMode.PORTFOLIO,
        portfolio_branches=2,
        max_parallel_branches=1,
    )
    _init_minimal_lab(paths, policy)

    with LabDaemon(paths, sandbox=BwrapSandbox(use_cgroups=False)) as daemon:
        wt_b1, sha = daemon.workspace.create_branch_worktree("b1")
        mem_dir = wt_b1 / "memory"
        mem_dir.mkdir(parents=True, exist_ok=True)
        (mem_dir / "notes.md").write_text("original note\n", encoding="utf-8")
        daemon.db.upsert_branch(
            BranchRecord(
                branch_id="b1",
                lab_id="c1-coord",
                display_name="B1",
                architecture_family="cnn",
                base_commit=sha,
                head_commit=sha,
            )
        )

        # 1. Local exec mounts for coordinator must point to Zone 1 0o700 snapshot, NOT worktree.
        mounts = daemon._build_local_exec_mounts(role="coordinator")
        mem_mounts = [m for m in mounts if m.container_path == "/lab/branches/b1/memory"]
        assert len(mem_mounts) == 1
        staged_dir = mem_mounts[0].host_path
        assert mem_mounts[0].read_only is True
        assert staged_dir.resolve().is_relative_to(paths.scratch_dir.resolve())
        assert not staged_dir.resolve().is_relative_to(wt_b1.resolve())
        assert stat.S_IMODE(os.lstat(staged_dir.parent.parent).st_mode) == 0o700
        assert (staged_dir / "notes.md").read_text(encoding="utf-8") == "original note\n"

        # Mutating the worktree memory/ afterwards does not alter the Zone 1 snapshot!
        (mem_dir / "notes.md").write_text("raced mutation\n", encoding="utf-8")
        assert (staged_dir / "notes.md").read_text(encoding="utf-8") == "original note\n"

        # 2. CampaignEngine._build_agent_context also stages branch_memory_dirs in Zone 1 0o700.
        engine = CampaignEngine(daemon)
        stub_adapter = SimpleNamespace(
            name="stub",
            capabilities=SimpleNamespace(editable_transcript=False),
        )
        ctx = engine._build_agent_context(
            adapter=cast(Any, stub_adapter),
            session_mode="episodic",
            phase="research",
            episode_id=1,
            host_state_dir=paths.coordinator_state_dir / "r01_ep0001",
            context_overrides={},
            branch_memory_dirs={"b1": mem_dir},
        )
        ctx_staged = ctx.branch_memory_dirs["b1"]
        assert ctx_staged.resolve().is_relative_to(paths.scratch_dir.resolve())
        assert not ctx_staged.resolve().is_relative_to(wt_b1.resolve())
        assert (ctx_staged / "notes.md").read_text(encoding="utf-8") == "raced mutation\n"

        # 3. Symlink swap inside branch memory/ fails closed with SymlinkViolationError.
        (mem_dir / "leak").symlink_to(paths.sealed_dir)
        with pytest.raises(SymlinkViolationError):
            daemon._build_local_exec_mounts(role="coordinator")
        (mem_dir / "leak").unlink()

        # 4. Replacing memory/ itself with a symlink to sealed/ fails closed.
        (mem_dir / "notes.md").unlink()
        mem_dir.rmdir()
        mem_dir.symlink_to(paths.sealed_dir)
        with pytest.raises(SymlinkViolationError):
            daemon._build_local_exec_mounts(role="coordinator")


def test_c1_local_zone3_predict_blocks_when_live_detached_local_job_holds_worktree_rw(
    tmp_path: Path,
) -> None:
    paths = LabPaths.for_lab("c1-local", weave_home=tmp_path / ".weave")
    policy = CampaignPolicy(lab_id="c1-local", primary_metric="y.pearson_r")
    prepared = _init_minimal_lab(paths, policy)

    class _FakeSandbox:
        name = "bwrap"

        def __init__(self) -> None:
            self.calls = 0

        def run(self, spec: Any, *, timeout_s: float | None = None) -> Any:
            _ = (spec, timeout_s)
            self.calls += 1
            raise AssertionError("sandbox.run must not be called while detached local job is live")

    class _StubLocalConnector:
        def __init__(self) -> None:
            self.state = JobState.RUNNING

        def probe(self, _spec: Any) -> CapacityQuote:
            return CapacityQuote(backend="local", available=True, estimated_burn_rate_per_hr=0.0)

        def provision(self, *_a: Any, lease_id: str = "l1", **_kw: Any) -> WorkerHandle:
            return WorkerHandle(
                lease_id=lease_id,
                backend="local",
                worker_ref="local",
                work_dir="/workspace",
                burn_rate_per_hr=0.0,
            )

        def submit(self, handle: WorkerHandle, job: JobSpec) -> JobRef:
            return JobRef(
                job_id=job.job_id,
                lease_id=handle.lease_id,
                backend="local",
                worker_ref=handle.worker_ref,
                work_dir=handle.work_dir,
            )

        def poll(self, ref: JobRef) -> JobStatus:
            return JobStatus(job_id=ref.job_id, state=self.state, exit_code=0)

        def tail_logs(
            self, _ref: JobRef, offset: int = 0, max_bytes: int = 65536
        ) -> tuple[bytes, int]:
            _ = max_bytes
            return b"", offset

        def terminate(self, _handle: WorkerHandle) -> None:
            return None

    fake_sb = _FakeSandbox()
    local_conn = _StubLocalConnector()
    with LabDaemon(
        paths,
        connectors={"local": cast(Any, local_conn)},
        sandbox=cast(Any, fake_sb),
        live_log_poll_interval_s=3600.0,
    ) as daemon:
        # Launch a detached local job on the base worktree.
        res = daemon.handle_exec(
            {"cmd": ["sleep", "60"], "backend": "local", "detach": True}
        )
        assert res["detached"] is True
        assert daemon.has_active_local_worktree_writer(paths.worktree_dir) is True
        assert daemon.has_active_local_worktree_writer(tmp_path / "other_wt") is False

        # Local Zone 3 predict with mount_workspace_envs=True must fail closed!
        code_dir = tmp_path / "code"
        code_dir.mkdir()
        (code_dir / "predict.py").write_text("print('hi')\n", encoding="utf-8")
        with pytest.raises(GraderError, match="wait for or cancel"):
            daemon.grader._run_local_zone3_predict(
                code_dir=code_dir,
                checkpoint_src=None,
                input_path=prepared.val_inputs_path,
                output_file=tmp_path / "out" / "preds.parquet",
                scratch_root=tmp_path / "scratch",
                mount_workspace_envs=True,
                worktree_dir=paths.worktree_dir,
            )
        assert fake_sb.calls == 0

        # Once the detached local job reaches SUCCEEDED, it auto-finalizes and unblocks eval!
        local_conn.state = JobState.SUCCEEDED
        assert daemon.has_active_local_worktree_writer(paths.worktree_dir) is False


# ---------------------------------------------------------------------------
# C2: Singleton daemon.lock + control.sock check & run_sealed_test fail-closed
# ---------------------------------------------------------------------------


def test_c2_lab_daemon_singleton_lock_and_sealed_test_fail_closed(tmp_path: Path) -> None:
    paths = LabPaths.for_lab("c2-lock", weave_home=tmp_path / ".weave")
    policy = CampaignPolicy(lab_id="c2-lock", primary_metric="y.pearson_r")
    _init_minimal_lab(paths, policy)

    d1 = LabDaemon(paths, sandbox=BwrapSandbox(use_cgroups=False))
    d1.start()
    try:
        assert d1.daemon_lock_path.is_file()
        assert stat.S_IMODE(os.lstat(d1.daemon_lock_path).st_mode) == 0o600
        assert _probe_control_sock_active(d1.control_sock) is True

        # Second LabDaemon must fail closed WITHOUT clobbering d1's live sockets.
        d2 = LabDaemon(paths, sandbox=BwrapSandbox(use_cgroups=False))
        with pytest.raises(RuntimeError, match="already active"):
            d2.start()
        assert _probe_control_sock_active(d1.control_sock) is True
        assert d1.broker_sock.exists()

        # CampaignEngine.run_sealed_test on a separate daemon must also fail closed.
        eng2 = CampaignEngine(LabDaemon(paths, sandbox=BwrapSandbox(use_cgroups=False)))
        with pytest.raises(RuntimeError, match="Cannot run sealed OOD test"):
            eng2.run_sealed_test(1, {"s": paths.sealed_dir / "val_inputs_unlabeled.parquet"})
        assert _probe_control_sock_active(d1.control_sock) is True
    finally:
        d1.stop()

    # After stop(), a fresh LabDaemon acquires the lock and starts cleanly.
    with LabDaemon(paths, sandbox=BwrapSandbox(use_cgroups=False)) as d3:
        assert d3.is_running is True


# ---------------------------------------------------------------------------
# C3: Bundle size (code_snapshot + checkpoint) & --preds disallowed with limits
# ---------------------------------------------------------------------------


def test_c3_bundle_size_counts_code_snapshot_and_rejects_preds_under_limits(
    tmp_path: Path,
) -> None:
    code_dir = tmp_path / "code"
    code_dir.mkdir()
    (code_dir / "weights.bin").write_bytes(b"x" * (2 * 1024 * 1024))
    git_dir = code_dir / ".git"
    git_dir.mkdir()
    (git_dir / "pack.bin").write_bytes(b"g" * (5 * 1024 * 1024))

    # 1. Weights in code_snapshot counted even when ckpt_src is None; .git excluded.
    assert _compute_bundle_size_mb(code_dir, None) == pytest.approx(2.0, rel=1e-3)

    # 2. Checkpoint inside code_snapshot is NOT double-counted.
    inner_ckpt = code_dir / "weights.bin"
    assert _compute_bundle_size_mb(code_dir, inner_ckpt) == pytest.approx(2.0, rel=1e-3)

    # 3. Separate checkpoint directory is summed with code_snapshot.
    ext_ckpt = tmp_path / "ckpt"
    ext_ckpt.mkdir()
    (ext_ckpt / "model.pt").write_bytes(b"y" * (1 * 1024 * 1024))
    assert _compute_bundle_size_mb(code_dir, ext_ckpt) == pytest.approx(3.0, rel=1e-3)

    # 4. _validate_eval_preflight rejects --preds when max_infer_s or max_ckpt_mb is set.
    for limits, expect_reject in (
        (EvalLimits(max_infer_s=10.0), True),
        (EvalLimits(max_ckpt_mb=50.0), True),
        (EvalLimits(), False),
    ):
        paths = LabPaths.for_lab(
            f"c3-lim-{int(expect_reject)}-{limits.max_infer_s}",
            weave_home=tmp_path / ".weave",
        )
        policy = CampaignPolicy(
            lab_id=paths.lab_home.name,
            primary_metric="fragment_all.pearson_r",
            eval_isolation_mode=EvalIsolationMode.PUBLIC_VAL_INPUTS,
            eval_limits=limits,
        )
        _init_minimal_lab(paths, policy)
        with LabDaemon(paths, sandbox=BwrapSandbox(use_cgroups=False)) as daemon:
            req = EvalRequest(preds="preds.parquet", backend="local")
            if expect_reject:
                with pytest.raises(PredictionValidationError, match="max_infer_s or max_ckpt_mb"):
                    daemon.grader._validate_eval_preflight(req)
            else:
                daemon.grader._validate_eval_preflight(req)


# ---------------------------------------------------------------------------
# H5: LADDER / THRESHOLDOUT Zone 2 redaction of anchors & portfolio completion
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", [FeedbackMode.LADDER, FeedbackMode.THRESHOLDOUT])
def test_h5_zone2_anchors_and_portfolio_completion_redact_raw_scores(
    tmp_path: Path,
    mode: FeedbackMode,
) -> None:
    paths = LabPaths.for_lab(f"h5-{mode.value}", weave_home=tmp_path / ".weave")
    policy = CampaignPolicy(
        lab_id=f"h5-{mode.value}",
        primary_metric="fragment_all.pearson_r",
        feedback_mode=mode,
        exploration_mode=ExplorationMode.PORTFOLIO,
        portfolio_branches=2,
        max_parallel_branches=1,
    )
    _init_minimal_lab(paths, policy)
    db = LabDB(paths.db_path)
    try:
        ledger = LedgerStore(paths, db, mode)
        ws = WorkspaceManager(paths, lab_id=policy.lab_id, db=db)

        # Baseline eval #1: revealed under LADDER (0.50), redacted under THRESHOLDOUT.
        b1_raw = _make_receipt(
            1, lab_id=policy.lab_id, phase="baseline", primary_score=0.50, feedback_mode=mode
        )
        b1_san = (
            b1_raw.model_copy(update={"redacted": False, "feedback_message": "improved"})
            if mode == FeedbackMode.LADDER
            else b1_raw.model_copy(update={"primary_score": 0.48, "redacted": True})
        )
        ledger.append_eval(b1_raw, sanitized_receipt=b1_san)

        # Baseline eval #2: higher raw score (0.5173) but REDACTED in LADDER & THRESHOLDOUT.
        b2_raw = _make_receipt(
            2, lab_id=policy.lab_id, phase="baseline", primary_score=0.5173, feedback_mode=mode
        )
        b2_san = b2_raw.model_copy(
            update={
                "primary_score": None if mode == FeedbackMode.LADDER else 0.49,
                "redacted": True,
            }
        )
        ledger.append_eval(b2_raw, sanitized_receipt=b2_san)

        raw_anchor = {
            "eval_id": 2,
            "primary_metric": "fragment_all.pearson_r",
            "higher_is_better": True,
            "primary_score": 0.5173,
        }
        ledger.write_anchors({"trivial": {"primary_score": 0.0}, "auto_baseline": raw_anchor})
        ledger.append_event("anchor", policy.lab_id, {"anchor": "auto_baseline", **raw_anchor})

        # Zone 1 retains exact raw auto_baseline (0.5173, eval #2).
        z1_anchors = json.loads(paths.anchors_path.read_text(encoding="utf-8"))
        assert z1_anchors["auto_baseline"]["primary_score"] == pytest.approx(0.5173)
        assert z1_anchors["auto_baseline"]["eval_id"] == 2

        # Zone 2 anchors & sanitized_ledger MUST NOT leak 0.5173 or eval #2.
        z2_anchors_text = (paths.sanitized_records_dir / "anchors.json").read_text(encoding="utf-8")
        z2_anchors = json.loads(z2_anchors_text)
        assert "0.5173" not in z2_anchors_text
        if mode == FeedbackMode.LADDER:
            assert z2_anchors["auto_baseline"]["eval_id"] == 1
            assert z2_anchors["auto_baseline"]["primary_score"] == pytest.approx(0.50)
        else:
            assert z2_anchors["auto_baseline"]["eval_id"] is None
            assert z2_anchors["auto_baseline"]["primary_score"] is None
            assert z2_anchors["auto_baseline"]["redacted"] is True

        # _finalize_portfolio_completion redacts winner_branch_id & best_eval_id in Zone 2.
        db.upsert_branch(
            BranchRecord(
                branch_id="b_win",
                lab_id=policy.lab_id,
                display_name="Winner",
                architecture_family="cnn",
                state=BranchState.ROUND_COMPLETE,
            )
        )
        r3_raw = _make_receipt(
            3,
            lab_id=policy.lab_id,
            phase="research",
            branch_id="b_win",
            primary_score=0.9123,
            feedback_mode=mode,
        )
        ledger.append_eval(r3_raw)

        daemon = SimpleNamespace(
            paths=paths,
            policy=policy,
            db=db,
            ledger=ledger,
            workspace=ws,
            _publish_event=lambda *_a, **_kw: None,
        )
        orch = PortfolioOrchestrator(daemon)
        orch._finalize_portfolio_completion(
            policy=policy,
            stop_reason="max_val_evals",
            isolation_tier=IsolationTier.TIER_A_STRICT,
        )

        # Zone 1 ledger has true winner; Zone 2 sanitized_ledger redacts winner & raw score!
        raw_comp = [
            e for e in ledger.read_entries(paths.ledger_path)
            if e.kind == "event" and e.payload.get("event") == "portfolio_campaign_completed"
        ][-1]
        san_comp = [
            e for e in ledger.read_entries(paths.sanitized_ledger_path)
            if e.kind == "event" and e.payload.get("event") == "portfolio_campaign_completed"
        ][-1]
        assert raw_comp.payload["best_eval_id"] == 3
        assert raw_comp.payload["winner_branch_id"] == "b_win"
        assert san_comp.payload["best_eval_id"] is None
        assert san_comp.payload["winner_branch_id"] is None
        assert san_comp.payload["winner_commit"] is None
        assert san_comp.payload["redacted"] is True

        san_text = paths.sanitized_ledger_path.read_text(encoding="utf-8")
        assert "0.5173" not in san_text
        assert "0.9123" not in san_text
        ev_md = paths.shared_verified_evidence_path().read_text(encoding="utf-8")
        assert "0.5173" not in ev_md
        assert "0.9123" not in ev_md

        _, integrity = verify_lab_integrity(paths)
        assert integrity["ledger_ok"] is True
        assert integrity["sanitized_ledger_ok"] is True
    finally:
        db.close()


# ---------------------------------------------------------------------------
# H6: ThresholdoutState persisted in LabDB campaign_meta and reloaded on init
# ---------------------------------------------------------------------------


def test_h6_thresholdout_state_persists_in_db_and_reloads_across_restart(
    tmp_path: Path,
) -> None:
    paths = LabPaths.for_lab("h6-svt", weave_home=tmp_path / ".weave")
    policy = CampaignPolicy(
        lab_id="h6-svt",
        primary_metric="fragment_all.pearson_r",
        feedback_mode=FeedbackMode.THRESHOLDOUT,
        max_val_evals=1,
        baseline_max_evals=1,
        thresholdout_threshold=0.02,
        thresholdout_sigma=0.01,
    )
    prepared = _init_minimal_lab(paths, policy)
    db = LabDB(paths.db_path)
    gdb = GlobalLeaseDB(paths.global_leases_db)
    try:
        ledger = LedgerStore(paths, db, policy.feedback_mode)
        ws = WorkspaceManager(paths, lab_id=policy.lab_id, db=db)
        lm = LeaseManager(
            gdb,
            policy.lab_id,
            {},
            max_budget=10.0,
            reserve_budget=0.0,
            auto_start_reaper=False,
        )
        grader1 = BlindedGrader(
            paths,
            policy,
            SEQ2FUNC_TASK,
            BwrapSandbox(use_cgroups=False),
            ws,
            ledger,
            lm,
            prepared_splits=prepared,
            thresholdout_rng=np.random.default_rng(12345),
        )
        # 1. Below-threshold query draws & caches SVT gamma -> persisted in DB!
        r0 = _make_receipt(
            1,
            lab_id=policy.lab_id,
            primary_score=0.50,
            oof_score=0.50,
            feedback_mode=FeedbackMode.THRESHOLDOUT,
        )
        san0 = grader1._build_agent_receipt(r0)
        assert san0.feedback_message == "thresholdout_within_threshold"
        saved_meta0 = db.get_meta("thresholdout_state")
        assert isinstance(saved_meta0, dict)
        assert saved_meta0["above_threshold_count"] == 0
        assert isinstance(saved_meta0["gamma"], float)
        gamma0 = saved_meta0["gamma"]

        # Simulate daemon restart -> new BlindedGrader reloads exact persisted gamma!
        grader1b = BlindedGrader(
            paths,
            policy,
            SEQ2FUNC_TASK,
            BwrapSandbox(use_cgroups=False),
            ws,
            ledger,
            lm,
            prepared_splits=prepared,
            thresholdout_rng=np.random.default_rng(99999),
        )
        assert grader1b._thresholdout_state.gamma == pytest.approx(gamma0)
        assert grader1b._thresholdout_state.above_threshold_count == 0

        # 2. Diverging queries increment above_threshold_count & persist across restarts.
        r1 = _make_receipt(
            2,
            lab_id=policy.lab_id,
            primary_score=0.90,
            oof_score=0.10,
            feedback_mode=FeedbackMode.THRESHOLDOUT,
        )
        san1 = grader1b._build_agent_receipt(r1)
        assert san1.feedback_message == "thresholdout_diverged_noised"
        saved_meta = db.get_meta("thresholdout_state")
        assert isinstance(saved_meta, dict)
        assert saved_meta["above_threshold_count"] == 1

        grader2 = BlindedGrader(
            paths,
            policy,
            SEQ2FUNC_TASK,
            BwrapSandbox(use_cgroups=False),
            ws,
            ledger,
            lm,
            prepared_splits=prepared,
            thresholdout_rng=np.random.default_rng(99999),
        )
        assert grader2._thresholdout_state.above_threshold_count == 1

        # Second diverging query hits max_above_threshold_queries=2, third must fail closed!
        r2 = _make_receipt(
            3,
            lab_id=policy.lab_id,
            primary_score=0.90,
            oof_score=0.10,
            feedback_mode=FeedbackMode.THRESHOLDOUT,
        )
        grader2._build_agent_receipt(r2)
        assert db.get_meta("thresholdout_state")["above_threshold_count"] == 2

        grader3 = BlindedGrader(
            paths,
            policy,
            SEQ2FUNC_TASK,
            BwrapSandbox(use_cgroups=False),
            ws,
            ledger,
            lm,
            prepared_splits=prepared,
            thresholdout_rng=np.random.default_rng(777),
        )
        assert grader3._thresholdout_state.above_threshold_count == 2
        with pytest.raises(ValueError, match="Thresholdout above-threshold query budget exhausted"):
            grader3._build_agent_receipt(r2)
    finally:
        db.close()
        gdb.close()


# ---------------------------------------------------------------------------
# H7: Default tabular validation inside _grade_worker.py (bounded + python -I)
# ---------------------------------------------------------------------------


def test_h7_grade_worker_tabular_validate_mode_bounds_and_grader_routing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths = LabPaths.for_lab("h7-val", weave_home=tmp_path / ".weave")
    policy = CampaignPolicy(
        lab_id="h7-val",
        primary_metric="fragment_all.pearson_r",
        eval_isolation_mode=EvalIsolationMode.PUBLIC_VAL_INPUTS,
    )
    prepared = _init_minimal_lab(paths, policy)

    # 1. Valid gzipped CSV predictions validated & unpermuted inside _grade_worker mode="validate"
    val_in = pd.read_parquet(prepared.val_inputs_path)
    raw_csv_gz = tmp_path / "preds.csv.gz"
    pred_df = pd.DataFrame(
        {"row_id": val_in["row_id"], "y": [float(i) for i in range(len(val_in))]}
    )
    pred_df.to_csv(raw_csv_gz, index=False, compression="gzip")

    out_pq = tmp_path / "unpermuted.parquet"
    res = _inprocess_grade_worker(
        monkeypatch,
        {
            "mode": "validate",
            "task_name": "seq2function",
            "prepared_splits": prepared.model_dump(mode="json"),
            "raw_preds_path": str(raw_csv_gz),
            "unpermuted_out_path": str(out_pq),
        },
        tmp_path,
    )
    assert res["ok"] is True and res["isolated"] is True
    unperm = pd.read_parquet(out_pq)
    assert unperm["row_id"].tolist() == [f"v{i}" for i in range(6)]

    # 2. On-disk byte cap rejects oversized file fail-closed.
    with pytest.raises(PredictionValidationError, match="exceeds maximum allowed"):
        _inprocess_grade_worker(
            monkeypatch,
            {
                "mode": "validate",
                "task_name": "seq2function",
                "prepared_splits": prepared.model_dump(mode="json"),
                "raw_preds_path": str(raw_csv_gz),
                "unpermuted_out_path": str(tmp_path / "out_cap.parquet"),
                "max_pred_bytes": 10,
            },
            tmp_path,
        )

    # 3. Gzip decompression bomb (small on disk, huge uncompressed) rejected fail-closed!
    bomb_gz = tmp_path / "bomb.csv.gz"
    with gzip.open(bomb_gz, "wb") as gz:
        gz.write(b"row_id,y\n" + b"v0,0.0\n" * 5000)
    assert bomb_gz.stat().st_size < 4096
    with pytest.raises(PredictionValidationError, match="decompressed size exceeds"):
        _inprocess_grade_worker(
            monkeypatch,
            {
                "mode": "validate",
                "task_name": "seq2function",
                "prepared_splits": prepared.model_dump(mode="json"),
                "raw_preds_path": str(bomb_gz),
                "unpermuted_out_path": str(tmp_path / "out_bomb.parquet"),
                "max_pred_bytes": 100_000,
                "max_pred_decompressed_bytes": 2048,
            },
            tmp_path,
        )

    # 4. BlindedGrader.run_val_eval routes seq2function validation via _invoke_grade_worker!
    import weave.lab.grader as grader_mod

    def _forbid_inprocess(*_a: Any, **_kw: Any) -> Any:
        raise AssertionError("In-process _validate_and_unpermute_predictions must NOT be called")

    monkeypatch.setattr(grader_mod, "_validate_and_unpermute_predictions", _forbid_inprocess)
    wt_preds = paths.worktree_dir / "my_preds.parquet"
    pred_df.to_parquet(wt_preds, index=False)

    worker_modes: list[str] = []
    with LabDaemon(paths, sandbox=BwrapSandbox(use_cgroups=False)) as daemon:
        def _fake_invoke(payload: dict[str, Any], scratch: Path) -> dict[str, Any]:
            worker_modes.append(str(payload.get("mode")))
            return _inprocess_grade_worker(monkeypatch, payload, scratch)

        monkeypatch.setattr(daemon.grader, "_invoke_grade_worker", _fake_invoke)
        raw_r, _ = daemon.grader.run_val_eval(
            EvalRequest(preds="my_preds.parquet", backend="local")
        )
        assert raw_r.eval_id == 1
        assert worker_modes == ["validate", "val"]


# ---------------------------------------------------------------------------
# H18: GlobalLeaseDB.insert_lease separates warm leases vs ephemeral eval headroom
# ---------------------------------------------------------------------------


def test_h18_global_lease_db_ephemeral_eval_headroom_does_not_block_warm_leases(
    tmp_path: Path,
) -> None:
    gdb = GlobalLeaseDB(tmp_path / "global_leases.db")
    try:
        now = datetime.now(UTC)

        def _mk(lid: str, *, eph: bool = False) -> LeaseRecord:
            return LeaseRecord(
                lease_id=lid,
                lab_id="lab-h18",
                idempotency_key=f"ik-{lid}",
                backend="colab",
                gpu_shape="T4",
                state=LeaseState.ACTIVE,
                max_budget=2.0,
                burn_rate_per_hr=1.0,
                created_at=now,
                last_activity_at=now,
                metadata={"ephemeral_eval_vm": True} if eph else {},
            )

        # max_concurrent_leases=2, ephemeral_eval_headroom=2:
        # Warm W1 + Ephemeral E1 -> Sibling Warm W2 MUST succeed!
        gdb.insert_lease(_mk("w1"), max_concurrent_leases=2, ephemeral_eval_headroom=2)
        gdb.insert_lease(_mk("e1", eph=True), max_concurrent_leases=2, ephemeral_eval_headroom=2)
        gdb.insert_lease(_mk("w2"), max_concurrent_leases=2, ephemeral_eval_headroom=2)

        # Warm W3 exceeds warm cap (2) -> rejected.
        with pytest.raises(LeaseConflictError, match="Concurrent live lease limit"):
            gdb.insert_lease(_mk("w3"), max_concurrent_leases=2, ephemeral_eval_headroom=2)

        # Ephemeral E2 fits inside ephemeral_eval_headroom=2 -> succeeds.
        gdb.insert_lease(_mk("e2", eph=True), max_concurrent_leases=2, ephemeral_eval_headroom=2)

        # Ephemeral E3 exceeds ephemeral_eval_headroom=2 -> rejected.
        with pytest.raises(LeaseConflictError, match="Concurrent live lease limit"):
            gdb.insert_lease(
                _mk("e3", eph=True),
                max_concurrent_leases=2,
                ephemeral_eval_headroom=2,
            )

        # With ephemeral_eval_headroom=0 on another lab, warm+ephemeral share base cap.
        gdb.insert_lease(
            _mk("w_zero_1").model_copy(update={"lab_id": "lab-zero"}),
            max_concurrent_leases=1,
            ephemeral_eval_headroom=0,
        )
        with pytest.raises(LeaseConflictError, match="Concurrent live lease limit"):
            gdb.insert_lease(
                _mk("e_zero_1", eph=True).model_copy(update={"lab_id": "lab-zero"}),
                max_concurrent_leases=1,
                ephemeral_eval_headroom=0,
            )
    finally:
        gdb.close()


# ---------------------------------------------------------------------------
# H19: Detached job auto-finalization + cancel_branch_jobs on prune & round exit
# ---------------------------------------------------------------------------


def test_h19_detached_job_auto_finalizes_and_cancel_branch_jobs_on_prune_and_round_exit(
    tmp_path: Path,
) -> None:
    paths = LabPaths.for_lab("h19-jobs", weave_home=tmp_path / ".weave")
    policy = CampaignPolicy(
        lab_id="h19-jobs",
        primary_metric="y.pearson_r",
        allowed_backends=["local", "colab"],
        allowed_gpus=["T4"],
        max_compute_budget=20.0,
        exploration_mode=ExplorationMode.PORTFOLIO,
        portfolio_branches=2,
        max_parallel_branches=2,
    )
    _init_minimal_lab(paths, policy)

    class _MockRemote:
        def __init__(self) -> None:
            self.states: dict[str, JobState] = {}
            self.stage_out_calls: list[str] = []
            self.cancelled_jobs: list[str] = []

        def probe(self, spec: Any) -> CapacityQuote:
            return CapacityQuote(
                backend="colab",
                gpu_shape=spec.gpu or "T4",
                available=True,
                estimated_burn_rate_per_hr=1.0,
            )

        def provision(self, spec: Any, *, lease_id: str, **_kw: Any) -> WorkerHandle:
            _ = spec
            return WorkerHandle(
                lease_id=lease_id,
                backend="colab",
                worker_ref=f"ref-{lease_id}",
                gpu_shape="T4",
                work_dir="/content/weave",
                burn_rate_per_hr=1.0,
            )

        def stage_in(
            self, handle: WorkerHandle, local_src: Path, remote_dst: str, **_kw: Any
        ) -> StageManifest:
            _ = handle
            return StageManifest(
                local_path=local_src, remote_path=remote_dst, sha256="a" * 64
            )

        def stage_out(
            self, handle: WorkerHandle, remote_src: str, local_dst: Path, **_kw: Any
        ) -> StageManifest:
            _ = handle
            self.stage_out_calls.append(remote_src)
            local_dst.parent.mkdir(parents=True, exist_ok=True)
            local_dst.write_text("downloaded-artifact\n", encoding="utf-8")
            return StageManifest(
                local_path=local_dst, remote_path=remote_src, sha256="a" * 64
            )

        def submit(self, handle: WorkerHandle, job: JobSpec) -> JobRef:
            self.states[job.job_id] = JobState.RUNNING
            return JobRef(
                job_id=job.job_id,
                lease_id=handle.lease_id,
                backend="colab",
                worker_ref=handle.worker_ref,
                work_dir=handle.work_dir,
            )

        def poll(self, ref: JobRef) -> JobStatus:
            st = self.states.get(ref.job_id, JobState.RUNNING)
            return JobStatus(
                job_id=ref.job_id,
                state=st,
                exit_code=0 if st == JobState.SUCCEEDED else None,
            )

        def tail_logs(
            self, _ref: JobRef, offset: int = 0, max_bytes: int = 65536
        ) -> tuple[bytes, int]:
            _ = max_bytes
            return b"", offset

        def cancel_job(self, ref: JobRef) -> None:
            self.cancelled_jobs.append(ref.job_id)
            self.states[ref.job_id] = JobState.CANCELLED

        def terminate(self, _handle: WorkerHandle) -> None:
            return None

    remote = _MockRemote()
    with LabDaemon(
        paths,
        connectors={"colab": cast(Any, remote)},
        sandbox=BwrapSandbox(use_cgroups=False),
        live_log_poll_interval_s=0.05,
    ) as daemon:
        orch = PortfolioOrchestrator(daemon)
        orch._handle_create_branch(
            {
                "branch_id": "b1",
                "architecture_family": "cnn",
                "budget_cap": 5.0,
                "eval_cap": 2,
                "round_id": 1,
            }
        )
        orch._handle_create_branch(
            {
                "branch_id": "b2",
                "architecture_family": "unet",
                "budget_cap": 5.0,
                "eval_cap": 2,
                "round_id": 1,
            }
        )
        daemon.db.update_branch_state("b1", BranchState.ACTIVE)
        daemon.db.update_branch_state("b2", BranchState.ACTIVE)

        assert daemon._broker_server is not None
        daemon._broker_server.register_token(
            "tok-b1", BrokerTokenContext(role="branch", branch_id="b1")
        )
        daemon._broker_server.register_token(
            "tok-b2", BrokerTokenContext(role="branch", branch_id="b2")
        )
        b1_client = BrokerClient(daemon.broker_sock, "tok-b1", timeout_s=15.0)
        b2_client = BrokerClient(daemon.broker_sock, "tok-b2", timeout_s=15.0)

        # 1. Detached remote job auto-finalizes + downloads when terminal WITHOUT polling --status!
        j1 = b1_client.call(
            "exec",
            {
                "cmd": ["python3", "train.py"],
                "backend": "colab",
                "gpu": "T4",
                "detach": True,
                "download": ["out.txt"],
            },
        )
        j1_id = str(j1["job_id"])
        remote.states[j1_id] = JobState.SUCCEEDED

        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline and not daemon._jobs[j1_id].finalized:
            time.sleep(0.02)
        assert daemon._jobs[j1_id].finalized is True
        dl_text = (paths.branch_worktree_dir("b1") / "out.txt").read_text(encoding="utf-8")
        assert dl_text == "downloaded-artifact\n"
        assert len(remote.stage_out_calls) == 1

        # Subsequent exec status is idempotent (no duplicate stage_out!).
        st1 = b1_client.call("exec", {"action": "status", "job_id": j1_id})
        assert st1["state"] == JobState.SUCCEEDED.value
        assert len(remote.stage_out_calls) == 1

        # 2. Pruning branch b1 cancels any newly launched live detached job on b1!
        j2 = b1_client.call(
            "exec",
            {
                "cmd": ["python3", "long.py"],
                "backend": "colab",
                "gpu": "T4",
                "detach": True,
            },
        )
        j2_id = str(j2["job_id"])
        prune_resp = orch._handle_prune_branch({"branch_id": "b1", "rationale": "slow"})
        assert prune_resp["ok"] is True
        assert daemon._jobs[j2_id].cancelled is True
        assert daemon._jobs[j2_id].finalized is True
        assert j2_id in remote.cancelled_jobs

        # 3. Direct cancel_branch_jobs cleans up live detached job on b2.
        j3 = b2_client.call(
            "exec",
            {
                "cmd": ["python3", "long_b2.py"],
                "backend": "colab",
                "gpu": "T4",
                "detach": True,
            },
        )
        j3_id = str(j3["job_id"])
        assert daemon.cancel_branch_jobs("b2") == 1
        assert daemon._jobs[j3_id].cancelled is True
        assert daemon._jobs[j3_id].finalized is True
        assert j3_id in remote.cancelled_jobs


# ---------------------------------------------------------------------------
# M3: _grade_worker guards blend_fn exceptions while re-raising SymlinkViolationError
# ---------------------------------------------------------------------------


def test_m3_grade_worker_guards_blend_fn_exceptions_and_reraises_symlink(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths = LabPaths.for_lab("m3-blend", weave_home=tmp_path / ".weave")
    prepared = _make_seq2func_splits(paths)
    preds = tmp_path / "curr.parquet"
    prior_preds = tmp_path / "prior.parquet"
    df = pd.read_parquet(prepared.val_labels_path)[["row_id", "y"]]
    df.to_parquet(preds, index=False)
    df.to_parquet(prior_preds, index=False)

    class _BlendTask:
        name = "blend_stub"

        def __init__(self, exc: Exception) -> None:
            self._exc = exc

        def evaluate(self, *_a: Any, **_kw: Any) -> EvalReport:
            return EvalReport(
                primary_metric="y.pearson_r",
                higher_is_better=True,
                primary_score=0.9,
            )

        def build_error_signature(
            self, _prep: Any, _p: Path, out: Path, **_kw: Any
        ) -> dict[str, Any]:
            save_error_signature_npz(
                out,
                {
                    "signature_kind": "exact",
                    "residual_sample": np.array(
                        [0.1, -0.2, 0.3, -0.1, 0.2, -0.3], dtype=np.float32
                    ),
                    "binned_residuals": np.array([0.1, -0.1], dtype=np.float64),
                    "binned_counts": np.array([3, 3], dtype=np.int64),
                    "residual_mean": 0.0,
                    "residual_std": 0.2,
                    "n_active": 6,
                },
            )
            return {"signature_kind": "exact"}

        def compute_pair_blend_gain(self, *_a: Any, **_kw: Any) -> dict[str, Any]:
            raise self._exc

    req = {
        "mode": "val",
        "task_name": "blend_stub",
        "prepared_splits": prepared.model_dump(mode="json"),
        "predictions_path": str(preds),
        "primary_metric": "y.pearson_r",
        "signature_out_path": str(tmp_path / "sig_curr.npz"),
        "prior_evals": [{"eval_id": 1, "preds_path": str(prior_preds), "primary_score": 0.8}],
    }

    # Generic Exception in blend_fn is caught -> eval succeeds with blend_gain=None.
    monkeypatch.setattr(grade_worker, "get_task", lambda _name: _BlendTask(RuntimeError("corrupt")))
    out = _inprocess_grade_worker(monkeypatch, req, tmp_path)
    assert out["ok"] is True
    assert out["diversity"]["pairs"][0]["blend_gain"] is None

    # SymlinkViolationError in blend_fn is re-raised fail-closed.
    monkeypatch.setattr(
        grade_worker, "get_task", lambda _name: _BlendTask(SymlinkViolationError("symlink"))
    )
    with pytest.raises(SymlinkViolationError, match="symlink"):
        _inprocess_grade_worker(monkeypatch, req, tmp_path)


# ---------------------------------------------------------------------------
# M4: handle_decide validates eval_id exists BEFORE git/branch mutation
# ---------------------------------------------------------------------------


def test_m4_handle_decide_validates_eval_id_before_git_or_branch_mutation(
    tmp_path: Path,
) -> None:
    paths = LabPaths.for_lab("m4-decide", weave_home=tmp_path / ".weave")
    policy = CampaignPolicy(lab_id="m4-decide", primary_metric="y.pearson_r")
    _init_minimal_lab(paths, policy)

    with LabDaemon(paths, sandbox=BwrapSandbox(use_cgroups=False)) as daemon:
        head_before = daemon.workspace.head_commit()
        train_py = paths.worktree_dir / "train.py"
        train_py.write_text("print('uncommitted edit')\n", encoding="utf-8")

        with pytest.raises(ValueError, match="Unknown eval_id #999"):
            daemon.handle_decide({"action": "keep", "eval_id": 999, "rationale": "missing eval"})

        # Worktree was NOT committed or rolled back, HEAD unchanged, DB has 0 decisions!
        assert daemon.workspace.head_commit() == head_before
        assert train_py.read_text(encoding="utf-8") == "print('uncommitted edit')\n"
        assert daemon.db.list_decisions() == []

        with pytest.raises(ValueError, match="eval_id must be >= 1"):
            daemon.handle_decide({"action": "keep", "eval_id": 0, "rationale": "zero"})


# ---------------------------------------------------------------------------
# M5: Ledger UTC normalization, exact counts, lab_id, parity, no v2->v1 downgrade
# ---------------------------------------------------------------------------


def test_m5_ledger_utc_normalization_exact_counts_lab_id_parity_and_no_v2_downgrade(
    tmp_path: Path,
) -> None:
    paths = LabPaths.for_lab("m5-ledger", weave_home=tmp_path / ".weave")
    policy = CampaignPolicy(
        lab_id="m5-ledger",
        primary_metric="y.pearson_r",
        feedback_mode=FeedbackMode.LADDER,
    )
    _init_minimal_lab(paths, policy)

    db = LabDB(paths.db_path)
    try:
        ledger = LedgerStore(paths, db, FeedbackMode.LADDER)

        # 1. Naive created_at on eval, decision, steering_note, event normalizes to UTC cleanly.
        naive_ts = datetime(2026, 12, 24, 12, 0, 0)
        ledger.append_eval(_make_receipt(1, lab_id="m5-ledger", created_at=naive_ts))
        ledger.append_decision(
            DecisionRecord(
                lab_id="m5-ledger",
                action=DecisionAction.KEEP,
                eval_id=1,
                promoted=True,
                best_eval_id=1,
                created_at=naive_ts,
            )
        )
        ledger.append_steering_note(
            lab_id="m5-ledger",
            message="check regularization",
            created_at=naive_ts,
        )
        ledger.append_event("event", "m5-ledger", {"event": "note"}, timestamp=naive_ts)

        ok, cnt, err = ledger.verify_chain()
        assert ok is True and cnt == 4 and err is None
        _, integ = verify_lab_integrity(paths)
        assert integ["ledger_ok"] is True
        assert integ["sanitized_ledger_ok"] is True

        # 2. Naive-vs-aware mismatch in payload["created_at"] returns (False, ...), NOT TypeError!
        entries = ledger.read_entries()
        bad_payload = dict(entries[0].payload)
        bad_payload["created_at"] = "2026-12-24T12:00:00"  # naive string vs UTC entry.timestamp
        bad_hash = compute_entry_hash(
            GENESIS_HASH,
            bad_payload,
            seq=1,
            kind=entries[0].kind,
            lab_id=entries[0].lab_id,
            timestamp=entries[0].timestamp,
            isolation_tier=entries[0].isolation_tier,
            hash_version=2,
        )
        tampered_naive = entries[0].model_copy(
            update={"payload": bad_payload, "entry_hash": bad_hash}
        )
        naive_file = tmp_path / "naive_mismatch.jsonl"
        naive_file.write_text(tampered_naive.model_dump_json() + "\n", encoding="utf-8")
        ok_n, _, err_n = ledger.verify_chain(naive_file, check_db_counts=False)
        assert ok_n is False and err_n is not None and "timezone" in err_n.lower()

        # 3. v2 -> v1 hash_version downgrade is rejected fail-closed.
        v1_payload = {
            "event": "downgrade",
            "lab_id": "m5-ledger",
            "created_at": entries[0].timestamp.isoformat(),
        }
        v1_hash = compute_entry_hash(entries[0].entry_hash, v1_payload, hash_version=1)
        v1_entry = LedgerEntry(
            seq=2,
            kind="event",
            lab_id="m5-ledger",
            timestamp=entries[0].timestamp,
            isolation_tier=IsolationTier.TIER_A_STRICT,
            hash_version=1,
            payload=v1_payload,
            prev_hash=entries[0].entry_hash,
            entry_hash=v1_hash,
        )
        downgrade_file = tmp_path / "downgrade.jsonl"
        downgrade_file.write_text(
            entries[0].model_dump_json() + "\n" + v1_entry.model_dump_json() + "\n",
            encoding="utf-8",
        )
        ok_dg, _, err_dg = ledger.verify_chain(downgrade_file, check_db_counts=False)
        assert ok_dg is False and err_dg is not None and "downgrade" in err_dg.lower()

        # 4. lab_id mismatch against policy.lab_id fails verify_chain().
        ok_lid, _, err_lid = ledger.verify_chain(None, expected_lab_id="other-lab")
        assert ok_lid is False and err_lid is not None and "lab_id mismatch" in err_lid

        # 5. sanitized_ledger.jsonl parity mismatch fails verify_lab_integrity().
        orig_san = paths.sanitized_ledger_path.read_text(encoding="utf-8")
        paths.sanitized_ledger_path.chmod(0o600)
        paths.sanitized_ledger_path.write_text(
            "\n".join(orig_san.splitlines()[:3]) + "\n",
            encoding="utf-8",
        )
        _, integ_desync = verify_lab_integrity(paths)
        assert integ_desync["ledger_ok"] is True
        assert integ_desync["sanitized_ledger_ok"] is False
        assert "count" in str(integ_desync["sanitized_ledger_error"]).lower()
        paths.sanitized_ledger_path.write_text(orig_san, encoding="utf-8")
        paths.sanitized_ledger_path.chmod(0o444)

        # 6. Deleting a steering_notes row from SQLite fails exact `==` count check!
        with db._write_tx() as conn:
            conn.execute("DELETE FROM steering_notes")
        ok_del, _, err_del = ledger.verify_chain()
        assert ok_del is False and err_del is not None and "steering_notes" in err_del
    finally:
        db.close()


# ---------------------------------------------------------------------------
# M6: Portfolio past-round rejection, lowest pending round, episodic noops>=3
# ---------------------------------------------------------------------------


def test_m6_portfolio_past_round_rejection_lowest_round_and_episodic_noops(
    tmp_path: Path,
) -> None:
    paths = LabPaths.for_lab("m6-pf", weave_home=tmp_path / ".weave")
    policy = CampaignPolicy(
        lab_id="m6-pf",
        primary_metric="y.pearson_r",
        exploration_mode=ExplorationMode.PORTFOLIO,
        portfolio_branches=2,
        max_parallel_branches=1,
        max_val_evals=10,
        max_compute_budget=20.0,
    )
    _init_minimal_lab(paths, policy)

    with LabDaemon(paths, sandbox=BwrapSandbox(use_cgroups=False)) as daemon:
        engine = CampaignEngine(daemon)
        orch = PortfolioOrchestrator(daemon, engine)
        orch._handle_create_branch(
            {
                "branch_id": "b1",
                "architecture_family": "cnn",
                "budget_cap": 2.0,
                "eval_cap": 2,
                "round_id": 1,
            }
        )
        # Mark Round 1 completed -> re-allocating Round 1 MUST fail!
        a1 = daemon.db.get_round_allocation(1, "b1")
        assert a1 is not None
        daemon.db.upsert_round_allocation(a1.model_copy(update={"status": "completed"}))
        with pytest.raises(PortfolioError, match="completed"):
            orch._handle_allocate_round(
                {"branch_id": "b1", "round_id": 1, "budget_cap": 2.0, "eval_cap": 1}
            )

        # Allocate Round 2 and Round 3 -> _next_runnable_round must choose Round 2 (NOT max=3)!
        orch._handle_allocate_round(
            {"branch_id": "b1", "round_id": 2, "budget_cap": 2.0, "eval_cap": 1}
        )
        orch._handle_allocate_round(
            {"branch_id": "b1", "round_id": 3, "budget_cap": 2.0, "eval_cap": 1}
        )
        assert daemon.db.max_round_id() == 3
        assert orch._next_runnable_round(min_round=2) == 2

        # Active round guard rejects allocating <= _active_round_id.
        daemon._active_round_id = 2
        try:
            with pytest.raises(PortfolioError, match="past/current round"):
                orch._handle_allocate_round(
                    {"branch_id": "b1", "round_id": 2, "budget_cap": 1.0, "eval_cap": 1}
                )
        finally:
            daemon._active_round_id = None

        # Episodic _run_branch_round tolerates a 1st dirty-exit rollback and runs 3 no-ops.
        calls: list[int] = []

        class _EpisodicStub:
            name = "ep_stub"
            capabilities = SimpleNamespace(
                default_session_mode="episodic",
                isolation_tier=IsolationTier.TIER_B_EXTERNAL_OAUTH,
                editable_transcript=False,
            )

            def run_session(self, ctx: Any, *, on_event: Any = None) -> Any:
                _ = on_event
                calls.append(ctx.episode_id)
                if len(calls) == 1:
                    # Dirty tracked edit without weave decide -> triggers rollback_dirty_exit!
                    (ctx.worktree_dir / "train.py").write_text("# dirty ep1\n", encoding="utf-8")
                from weave.agents.base import SessionResult

                return SessionResult(
                    adapter_name="ep_stub",
                    isolation_tier=IsolationTier.TIER_B_EXTERNAL_OAUTH,
                    session_mode="episodic",
                    status="completed",
                    turns=1,
                )

            def interrupt(self) -> None:
                return None

        ep_counter = [0]

        def _alloc_ep() -> int:
            ep_counter[0] += 1
            return ep_counter[0]

        br = daemon.db.get_branch("b1")
        al2 = daemon.db.get_round_allocation(2, "b1")
        assert br is not None and al2 is not None
        orch._run_branch_round(
            round_id=2,
            branch=br,
            alloc=al2,
            adapter_name="ep_stub",
            session_mode="episodic",
            adapter=cast(Any, _EpisodicStub()),
            branch_adapter_factory=None,
            alloc_episode_id=_alloc_ep,
            record_result=lambda _r: None,
            context_overrides={},
        )
        # Must NOT abort on episode 1 dirty rollback; executes 3 consecutive no-op episodes!
        assert len(calls) == 3


# ---------------------------------------------------------------------------
# M7: BlindedGrader._eval_lock concurrency + stop_event checks
# ---------------------------------------------------------------------------


def test_m7_grader_eval_lock_allows_parallel_predict_and_honors_stop_event(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths = LabPaths.for_lab("m7-conc", weave_home=tmp_path / ".weave")
    policy = CampaignPolicy(
        lab_id="m7-conc",
        primary_metric="fragment_all.pearson_r",
        max_val_evals=5,
    )
    prepared = _init_minimal_lab(paths, policy)
    val_in = pd.read_parquet(prepared.val_inputs_path)
    pred_df = pd.DataFrame({"row_id": val_in["row_id"], "y": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]})

    with LabDaemon(paths, sandbox=BwrapSandbox(use_cgroups=False)) as daemon:
        monkeypatch.setattr(
            daemon.grader,
            "_invoke_grade_worker",
            lambda payload, scratch: _inprocess_grade_worker(monkeypatch, payload, scratch),
        )

        # 1. Two concurrent run_val_eval calls overlap inside predict (barrier proves parallel).
        barrier = threading.Barrier(2, timeout=3.0)

        def _parallel_predict(**kwargs: Any) -> float:
            barrier.wait()
            out_file = Path(kwargs["output_file"])
            out_file.parent.mkdir(parents=True, exist_ok=True)
            pred_df.to_parquet(out_file, index=False)
            return 0.05

        monkeypatch.setattr(daemon.grader, "_run_local_zone3_predict", _parallel_predict)

        results: list[EvalReceipt] = []
        errs: list[Exception] = []

        def _worker() -> None:
            try:
                raw_r, _ = daemon.grader.run_val_eval(EvalRequest(backend="local"))
                results.append(raw_r)
            except Exception as exc:
                errs.append(exc)

        t1 = threading.Thread(target=_worker)
        t2 = threading.Thread(target=_worker)
        t1.start()
        t2.start()
        t1.join(timeout=5.0)
        t2.join(timeout=5.0)
        assert errs == []
        assert sorted(r.eval_id for r in results) == [1, 2]

        # 2. stop_event set BEFORE run raises ConnectorCancelledError without running predict.
        pre_stop = threading.Event()
        pre_stop.set()
        with pytest.raises(ConnectorCancelledError):
            daemon.grader.run_val_eval(EvalRequest(backend="local"), stop_event=pre_stop)
        assert daemon.db.count_evals() == 2

        # 3. stop_event set DURING predict cancels BEFORE commit (no eval #3 or archive dir!).
        mid_stop = threading.Event()

        def _predict_then_cancel(**kwargs: Any) -> float:
            out_file = Path(kwargs["output_file"])
            out_file.parent.mkdir(parents=True, exist_ok=True)
            pred_df.to_parquet(out_file, index=False)
            mid_stop.set()
            return 0.05

        monkeypatch.setattr(daemon.grader, "_run_local_zone3_predict", _predict_then_cancel)
        with pytest.raises(ConnectorCancelledError):
            daemon.grader.run_val_eval(EvalRequest(backend="local"), stop_event=mid_stop)
        assert daemon.db.count_evals() == 2
        assert not (paths.archive_dir / "eval_0003").exists()

        # 4. In-flight slot reservation prevents exceeding max_val_evals during concurrent runs.
        daemon.grader.policy = daemon.grader.policy.model_copy(update={"max_val_evals": 3})
        _write_policy(paths, daemon.grader.policy)
        entered = threading.Event()
        release = threading.Event()

        def _slow_predict(**kwargs: Any) -> float:
            entered.set()
            release.wait(timeout=3.0)
            out_file = Path(kwargs["output_file"])
            out_file.parent.mkdir(parents=True, exist_ok=True)
            pred_df.to_parquet(out_file, index=False)
            return 0.05

        monkeypatch.setattr(daemon.grader, "_run_local_zone3_predict", _slow_predict)
        t_slow = threading.Thread(
            target=lambda: daemon.grader.run_val_eval(EvalRequest(backend="local"))
        )
        t_slow.start()
        assert entered.wait(timeout=2.0)
        try:
            with pytest.raises(EvalLimitExceededError):
                daemon.grader.run_val_eval(EvalRequest(backend="local"))
        finally:
            release.set()
            t_slow.join(timeout=5.0)
        assert daemon.db.count_evals() == 3


# ---------------------------------------------------------------------------
# M8: Baseline decisions preserved but excluded from research best/winner eval
# ---------------------------------------------------------------------------


def test_m8_baseline_decide_excluded_from_research_best_eval_id(tmp_path: Path) -> None:
    paths = LabPaths.for_lab("m8-base", weave_home=tmp_path / ".weave")
    policy = CampaignPolicy(lab_id="m8-base", primary_metric="y.pearson_r")
    _init_minimal_lab(paths, policy)

    db = LabDB(paths.db_path)
    try:
        ledger = LedgerStore(paths, db, FeedbackMode.FULL)
        # Baseline eval #1 kept via `weave decide keep` during run_baseline.
        ledger.append_eval(_make_receipt(1, lab_id="m8-base", phase="baseline", primary_score=0.95))
        ledger.append_decision(
            DecisionRecord(
                lab_id="m8-base",
                action=DecisionAction.KEEP,
                eval_id=1,
                promoted=True,
                best_eval_id=1,
                rationale="baseline keep",
            )
        )
        assert db.get_best_eval_id() is None
        assert db.get_best_eval_id(include_baseline=True) == 1

        # Research eval #2 kept -> get_best_eval_id returns #2.
        ledger.append_eval(_make_receipt(2, lab_id="m8-base", phase="research", primary_score=0.80))
        ledger.append_decision(
            DecisionRecord(
                lab_id="m8-base",
                action=DecisionAction.KEEP,
                eval_id=2,
                promoted=True,
                best_eval_id=2,
                rationale="research keep",
            )
        )
        assert db.get_best_eval_id() == 2
    finally:
        db.close()


# ---------------------------------------------------------------------------
# M20: Single-branch relative remote: checkpoint path resolution
# ---------------------------------------------------------------------------


def test_m20_single_branch_resolves_relative_remote_checkpoint_against_workdir() -> None:
    handle = WorkerHandle(
        lease_id="lease-m20",
        backend="colab",
        worker_ref="sess-1",
        work_dir="/content/weave",
        burn_rate_per_hr=1.0,
    )
    assert (
        _resolve_single_branch_remote_checkpoint_path("checkpoints/best.pt", handle=handle)
        == "/content/weave/checkpoints/best.pt"
    )
    assert (
        _resolve_single_branch_remote_checkpoint_path(
            "/workspace/checkpoints/best.pt", handle=handle
        )
        == "/content/weave/checkpoints/best.pt"
    )
    assert (
        _resolve_single_branch_remote_checkpoint_path("/content/weave/ckpts/m.pt", handle=handle)
        == "/content/weave/ckpts/m.pt"
    )
    with pytest.raises(PathContainmentError):
        _resolve_single_branch_remote_checkpoint_path("../etc/passwd", handle=handle)


def test_m20_single_branch_grader_resolves_relative_remote_checkpoint_end_to_end(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths = LabPaths.for_lab("m20-e2e", weave_home=tmp_path / ".weave")
    policy = CampaignPolicy(
        lab_id="m20-e2e",
        primary_metric="fragment_all.pearson_r",
        allowed_backends=["local", "colab"],
        allowed_gpus=["T4"],
        max_compute_budget=10.0,
    )
    prepared = _init_minimal_lab(paths, policy)
    val_in = pd.read_parquet(prepared.val_inputs_path)
    pred_df = pd.DataFrame({"row_id": val_in["row_id"], "y": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]})

    staged_out_paths: list[str] = []

    class _RemoteM20:
        def probe(self, spec: Any) -> CapacityQuote:
            return CapacityQuote(
                backend="colab",
                gpu_shape=spec.gpu or "T4",
                available=True,
                estimated_burn_rate_per_hr=1.0,
            )

        def provision(self, spec: Any, *, lease_id: str, **_kw: Any) -> WorkerHandle:
            return WorkerHandle(
                lease_id=lease_id,
                backend="colab",
                worker_ref=f"ref-{lease_id}",
                gpu_shape=spec.gpu or "T4",
                work_dir="/content/weave",
                burn_rate_per_hr=1.0,
            )

        def stage_in(
            self, handle: WorkerHandle, local_src: Path, remote_dst: str, **_kw: Any
        ) -> StageManifest:
            _ = handle
            return StageManifest(
                local_path=local_src, remote_path=remote_dst, sha256="a" * 64
            )

        def stage_out(
            self, handle: WorkerHandle, remote_src: str, local_dst: Path, **_kw: Any
        ) -> StageManifest:
            _ = handle
            staged_out_paths.append(remote_src)
            if remote_src.endswith("best.pt"):
                local_dst.mkdir(parents=True, exist_ok=True)
                ckpt_file = local_dst / "best.pt"
                ckpt_file.write_bytes(b"weights")
                return StageManifest(
                    local_path=ckpt_file, remote_path=remote_src, sha256="a" * 64
                )
            local_dst.parent.mkdir(parents=True, exist_ok=True)
            pred_df.to_parquet(local_dst, index=False)
            return StageManifest(
                local_path=local_dst, remote_path=remote_src, sha256="a" * 64
            )

        def submit(self, handle: WorkerHandle, job: JobSpec) -> JobRef:
            return JobRef(
                job_id=job.job_id,
                lease_id=handle.lease_id,
                backend="colab",
                worker_ref=handle.worker_ref,
                work_dir=handle.work_dir,
            )

        def poll(self, ref: JobRef) -> JobStatus:
            return JobStatus(job_id=ref.job_id, state=JobState.SUCCEEDED, exit_code=0)

        def tail_logs(
            self, _ref: JobRef, offset: int = 0, max_bytes: int = 65536
        ) -> tuple[bytes, int]:
            _ = max_bytes
            return b"", offset

        def terminate(self, _handle: WorkerHandle) -> None:
            return None

    with LabDaemon(
        paths,
        connectors={"colab": cast(Any, _RemoteM20())},
        sandbox=BwrapSandbox(use_cgroups=False),
    ) as daemon:
        monkeypatch.setattr(
            daemon.grader,
            "_invoke_grade_worker",
            lambda payload, scratch: _inprocess_grade_worker(monkeypatch, payload, scratch),
        )
        raw_r, _ = daemon.grader.run_val_eval(
            EvalRequest(backend="colab", gpu="T4", checkpoint="remote:checkpoints/best.pt")
        )
        assert raw_r.eval_id == 1
        assert "/content/weave/checkpoints/best.pt" in staged_out_paths


def test_h19_run_branch_round_finally_cancels_live_detached_job(tmp_path: Path) -> None:
    paths = LabPaths.for_lab("h19-round", weave_home=tmp_path / ".weave")
    policy = CampaignPolicy(
        lab_id="h19-round",
        primary_metric="fragment_all.pearson_r",
        allowed_backends=["local", "colab"],
        allowed_gpus=["T4"],
        max_compute_budget=20.0,
        exploration_mode=ExplorationMode.PORTFOLIO,
        portfolio_branches=2,
        max_parallel_branches=1,
    )
    _init_minimal_lab(paths, policy)

    cancelled_ids: list[str] = []

    class _RemoteRound:
        def probe(self, spec: Any) -> CapacityQuote:
            return CapacityQuote(
                backend="colab",
                gpu_shape=spec.gpu or "T4",
                available=True,
                estimated_burn_rate_per_hr=1.0,
            )

        def provision(self, spec: Any, *, lease_id: str, **_kw: Any) -> WorkerHandle:
            return WorkerHandle(
                lease_id=lease_id,
                backend="colab",
                worker_ref=f"ref-{lease_id}",
                gpu_shape=spec.gpu or "T4",
                work_dir="/content/weave",
                burn_rate_per_hr=1.0,
            )

        def stage_in(
            self, handle: WorkerHandle, local_src: Path, remote_dst: str, **_kw: Any
        ) -> StageManifest:
            _ = handle
            return StageManifest(
                local_path=local_src, remote_path=remote_dst, sha256="a" * 64
            )

        def stage_out(
            self, handle: WorkerHandle, remote_src: str, local_dst: Path, **_kw: Any
        ) -> StageManifest:
            _ = handle
            return StageManifest(
                local_path=local_dst, remote_path=remote_src, sha256="a" * 64
            )

        def submit(self, handle: WorkerHandle, job: JobSpec) -> JobRef:
            return JobRef(
                job_id=job.job_id,
                lease_id=handle.lease_id,
                backend="colab",
                worker_ref=handle.worker_ref,
                work_dir=handle.work_dir,
            )

        def poll(self, ref: JobRef) -> JobStatus:
            return JobStatus(job_id=ref.job_id, state=JobState.RUNNING)

        def tail_logs(
            self, _ref: JobRef, offset: int = 0, max_bytes: int = 65536
        ) -> tuple[bytes, int]:
            _ = max_bytes
            return b"", offset

        def cancel_job(self, ref: JobRef) -> None:
            cancelled_ids.append(ref.job_id)

        def terminate(self, _handle: WorkerHandle) -> None:
            return None

    with LabDaemon(
        paths,
        connectors={"colab": cast(Any, _RemoteRound())},
        sandbox=BwrapSandbox(use_cgroups=False),
        live_log_poll_interval_s=3600.0,
    ) as daemon:
        engine = CampaignEngine(daemon)
        orch = PortfolioOrchestrator(daemon, engine)
        orch._handle_create_branch(
            {
                "branch_id": "b1",
                "architecture_family": "cnn",
                "budget_cap": 5.0,
                "eval_cap": 1,
                "round_id": 1,
            }
        )
        launched_job_id: list[str] = []

        class _LaunchDetachedStub:
            name = "launch_stub"
            capabilities = SimpleNamespace(
                default_session_mode="continuous",
                isolation_tier=IsolationTier.TIER_B_EXTERNAL_OAUTH,
                editable_transcript=False,
            )

            def run_session(self, ctx: Any, *, on_event: Any = None) -> Any:
                _ = on_event
                assert ctx.broker_sock is not None and ctx.broker_token is not None
                client = BrokerClient(ctx.broker_sock, ctx.broker_token, timeout_s=15.0)
                det = client.call(
                    "exec",
                    {
                        "cmd": ["python3", "train.py"],
                        "backend": "colab",
                        "gpu": "T4",
                        "detach": True,
                    },
                )
                launched_job_id.append(str(det["job_id"]))
                from weave.agents.base import SessionResult

                return SessionResult(
                    adapter_name="launch_stub",
                    isolation_tier=IsolationTier.TIER_B_EXTERNAL_OAUTH,
                    session_mode="continuous",
                    status="completed",
                    turns=1,
                )

            def interrupt(self) -> None:
                return None

        br = daemon.db.get_branch("b1")
        al = daemon.db.get_round_allocation(1, "b1")
        assert br is not None and al is not None
        orch._run_branch_round(
            round_id=1,
            branch=br,
            alloc=al,
            adapter_name="launch_stub",
            session_mode="continuous",
            adapter=cast(Any, _LaunchDetachedStub()),
            branch_adapter_factory=None,
            alloc_episode_id=lambda: 1,
            record_result=lambda _r: None,
            context_overrides={},
        )
        assert len(launched_job_id) == 1
        jid = launched_job_id[0]
        assert jid in cancelled_ids
        assert daemon._jobs[jid].cancelled is True
        assert daemon._jobs[jid].finalized is True


@pytest.mark.parametrize("mode", [FeedbackMode.LADDER, FeedbackMode.THRESHOLDOUT])
def test_h5_run_baseline_redacts_zone2_anchors_and_ledger(
    sandbox_tmp_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    mode: FeedbackMode,
) -> None:
    lab_id = f"h5b-{mode.value[:3]}"
    paths = LabPaths.for_lab(lab_id, weave_home=sandbox_tmp_dir / ".weave")
    policy = CampaignPolicy(
        lab_id=lab_id,
        primary_metric="fragment_all.pearson_r",
        feedback_mode=mode,
        ladder_step=0.05,
        baseline_max_evals=2,
    )
    prepared = _init_minimal_lab(paths, policy)
    val_in = pd.read_parquet(prepared.val_inputs_path)
    val_lbl = pd.read_parquet(prepared.val_labels_path).set_index("row_id")
    ordered_y = val_lbl.loc[val_in["row_id"], "y"].to_numpy(dtype=np.float64)

    with LabDaemon(paths, sandbox=BwrapSandbox(use_cgroups=False)) as daemon:
        monkeypatch.setattr(
            daemon.grader,
            "_invoke_grade_worker",
            lambda payload, scratch: _inprocess_grade_worker(monkeypatch, payload, scratch),
        )
        call_idx = [0]

        def _predict_base(**kwargs: Any) -> float:
            call_idx[0] += 1
            out_file = Path(kwargs["output_file"])
            out_file.parent.mkdir(parents=True, exist_ok=True)
            # Eval #1: moderately correlated; Eval #2: tiny improvement (< ladder_step) -> redacted
            noise = (
                np.array([0.4, -0.3, 0.2, -0.4, 0.3, -0.2])
                if call_idx[0] == 1
                else np.array([0.38, -0.29, 0.19, -0.38, 0.29, -0.19])
            )
            pd.DataFrame({"row_id": val_in["row_id"], "y": ordered_y + noise}).to_parquet(
                out_file, index=False
            )
            return 0.05

        monkeypatch.setattr(daemon.grader, "_run_local_zone3_predict", _predict_base)

        class _BaseStub:
            name = "base_stub"
            capabilities = SimpleNamespace(
                default_session_mode="continuous",
                isolation_tier=IsolationTier.TIER_B_EXTERNAL_OAUTH,
                editable_transcript=False,
            )

            def run_session(self, ctx: Any, *, on_event: Any = None) -> Any:
                _ = on_event
                assert ctx.broker_sock is not None and ctx.broker_token is not None
                client = BrokerClient(ctx.broker_sock, ctx.broker_token, timeout_s=15.0)
                client.call(
                    "eval", {"phase": "baseline", "backend": "local", "oof_score": 0.50}
                )
                client.call(
                    "eval", {"phase": "baseline", "backend": "local", "oof_score": 0.50}
                )
                from weave.agents.base import SessionResult

                return SessionResult(
                    adapter_name="base_stub",
                    isolation_tier=IsolationTier.TIER_B_EXTERNAL_OAUTH,
                    session_mode="continuous",
                    status="completed",
                    turns=1,
                )

            def interrupt(self) -> None:
                return None

        engine = CampaignEngine(daemon)
        summary = engine.run_baseline("base_stub", adapter=cast(Any, _BaseStub()))
        assert summary.anchor_written is True
        assert summary.best_eval_id == 2
        assert summary.best_score is not None

        # Zone 1 anchors.json has exact raw eval #2 score.
        z1 = json.loads(paths.anchors_path.read_text(encoding="utf-8"))
        assert z1["auto_baseline"]["eval_id"] == 2
        assert z1["auto_baseline"]["primary_score"] == pytest.approx(summary.best_score)

        # Zone 2 anchors.json & sanitized_ledger.jsonl MUST NOT leak eval #2 or raw score!
        z2 = json.loads((paths.sanitized_records_dir / "anchors.json").read_text(encoding="utf-8"))
        san_anchor_ev = [
            e for e in daemon.ledger.read_entries(paths.sanitized_ledger_path) if e.kind == "anchor"
        ][-1]
        if mode == FeedbackMode.LADDER:
            assert z2["auto_baseline"]["eval_id"] == 1
            assert san_anchor_ev.payload["eval_id"] == 1
        else:
            assert z2["auto_baseline"]["eval_id"] is None
            assert z2["auto_baseline"]["primary_score"] is None
            assert san_anchor_ev.payload["eval_id"] is None
            assert san_anchor_ev.payload["primary_score"] is None

        _, integ = verify_lab_integrity(paths)
        assert integ["ledger_ok"] is True
        assert integ["sanitized_ledger_ok"] is True


# ---------------------------------------------------------------------------
# L7: Pareto any(ev.redacted), ledger strip_metric_limit_flags, evidence regex
# ---------------------------------------------------------------------------


def test_l7_pareto_redacted_scan_ledger_flag_strip_and_evidence_regex(tmp_path: Path) -> None:
    # 1. pareto.py redacts under LADDER even if caller passed has_redacted_evals=False
    ev_vis = _make_receipt(1, primary_score=0.80, feedback_mode=FeedbackMode.LADDER, redacted=False)
    ev_red = _make_receipt(2, primary_score=None, feedback_mode=FeedbackMode.LADDER, redacted=True)
    pf = compute_pareto_frontier(
        [ev_vis, ev_red],
        primary_metric="fragment_all.pearson_r",
        higher_is_better=True,
        feedback_mode=FeedbackMode.LADDER,
        has_redacted_evals=False,
    )
    assert pf["redacted"] is True

    # 2. _resolve_sanitized_receipt strips metric limit flags on external redacted receipts
    paths = LabPaths.for_lab("l7-led", weave_home=tmp_path / ".weave")
    paths.ensure_dirs()
    db = LabDB(paths.db_path)
    try:
        ledger = LedgerStore(paths, db, FeedbackMode.LADDER)
        raw = _make_receipt(
            1,
            lab_id="l7-led",
            feedback_mode=FeedbackMode.LADDER,
            audit_flags=["limit_exceeded:max_infer_s", "limit_exceeded:metric_floor:rc"],
        )
        ext_san = raw.model_copy(update={"primary_score": None, "redacted": True})
        resolved = ledger._resolve_sanitized_receipt(raw, ext_san)
        assert "limit_exceeded:max_infer_s" in resolved.audit_flags
        assert "limit_exceeded:metric_floor:rc" not in resolved.audit_flags
    finally:
        db.close()

    # 3. evidence.py ignores prose quantities while catching eval #0 / eval_id=0
    prose = (
        "We ran eval 200 samples, eval 1000 bp, and eval 1.5x speedup; "
        "see eval #1 and eval 8 as well."
    )
    assert extract_explicit_eval_citations(prose) == [1, 8]
    assert extract_explicit_eval_citations("Cited eval #0 and eval_id=0.") == [0]
    with pytest.raises(ValueError, match="#0"):
        validate_findings_eval_citations("Hallucinated eval #0.", valid_eval_ids={1, 2})


def test_grade_worker_main_cli_roundtrip_under_isolated_python_in_worktree(
    tmp_path: Path,
) -> None:
    """Verify `_grade_worker.py` `main()` works end-to-end when invoked directly via `python -I`."""
    paths = LabPaths.for_lab("gw-cli", weave_home=tmp_path / ".weave")
    prepared = _make_seq2func_splits(paths)
    val_in = pd.read_parquet(prepared.val_inputs_path)
    raw_preds = tmp_path / "preds.parquet"
    pd.DataFrame({"row_id": val_in["row_id"], "y": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]}).to_parquet(
        raw_preds, index=False
    )
    req_path = tmp_path / "req.json"
    out_path = tmp_path / "out.json"
    unperm_path = tmp_path / "unperm.parquet"
    req_path.write_text(
        json.dumps(
            {
                "mode": "validate",
                "task_name": "seq2function",
                "prepared_splits": prepared.model_dump(mode="json"),
                "raw_preds_path": str(raw_preds),
                "unpermuted_out_path": str(unperm_path),
            }
        ),
        encoding="utf-8",
    )
    worker_script = Path(grade_worker.__file__).resolve()
    proc = subprocess.run(
        [
            sys.executable,
            "-I",
            str(worker_script),
            "--request",
            str(req_path),
            "--output",
            str(out_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    result = json.loads(out_path.read_text(encoding="utf-8"))
    assert result["ok"] is True
    assert result["isolated"] is True
    assert Path(result["unpermuted_path"]).is_file()
