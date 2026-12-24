"""Regression tests for all trial-run hardening fixes (#1-#11)."""

from __future__ import annotations

import errno
import json
import os
import socket
import stat
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from weave.agents.base import AgentContext, MeterSnapshot
from weave.agents.cli_harnesses import AgyAdapter
from weave.agents.prompt import build_runtime_prompt, format_meter_line
from weave.cli.reporting import build_lab_status_payload, render_campaign_report_markdown
from weave.connectors.base import (
    CapacityUnavailableError,
    ConnectorCancelledError,
    ConnectorError,
    WorkerPreemptedError,
)
from weave.connectors.colab import ColabConfig, ColabConnector
from weave.connectors.sync import pack_chunked_archive
from weave.lab.broker import LabBrokerServer
from weave.lab.db import EgressAuditRecord, GlobalLeaseDB, LabDB
from weave.lab.engine import LabDaemon
from weave.lab.ledger import LedgerStore, _build_results_tsv
from weave.lab.workspace import WorkspaceManager, resolve_workspace_stage_excludes
from weave.paths import LabPaths, hash_directory_tree, is_excluded_relative_path
from weave.tasks.seq2function.metrics import (
    _aggregate_allelic_deltas,
    _aggregate_feature_groups,
    compute_axis_metrics,
)
from weave.tasks.stats import _is_constant_array, pearson_r
from weave.types import (
    CampaignPolicy,
    CheckpointMirrorRecord,
    DecisionAction,
    DecisionRecord,
    EvalReceipt,
    FeedbackMode,
    IsolationTier,
    LeaseRecord,
    LeaseState,
    ResourceSpec,
    TurnEvent,
    compute_live_lease_accrual,
    index_decisions_by_eval,
)
from weave.web.api import _decision_map_by_eval
from weave.web.server import start_web_server

# ---------------------------------------------------------------------------
# #1 & #2: Colab batched chunk upload & GPU acquisition retries
# ---------------------------------------------------------------------------


def test_colab_acquisition_retries_on_transient_412_and_cleans_up(
    sandbox_tmp_dir: Path,
) -> None:
    """Transient HTTP 412 / ConnectorError timeout retry cleanly without corrupting CCU budget."""
    with pytest.raises(ValueError, match="finite"):
        ColabConfig(acquire_interval_s=float("nan"))
    with pytest.raises(ValueError, match="finite"):
        ColabConfig(acquire_interval_s=float("inf"))

    sif_file = sandbox_tmp_dir / "colab.sif"
    sif_file.write_bytes(b"#!/usr/bin/env run-singularity\n\x00SIF_MAGIC\x00" + b"\x00" * 64)
    fake_budget = sandbox_tmp_dir / "colab_budget.py"
    fake_budget.write_text("# stub\n", encoding="utf-8")

    conn = ColabConnector(
        ColabConfig(
            sif_path=sif_file,
            budget_script=fake_budget,
            acquire_retries=2,
            acquire_interval_s=0.01,
            keepalive_interval_s=0.0,
        )
    )
    calls: list[list[str]] = []
    new_attempts = 0

    def _fake_run_cli(
        argv: Any, *, allow_during_stop: bool = False, timeout_s: float | None = None
    ) -> tuple[int, str, str]:
        nonlocal new_attempts
        argv_list = list(argv)
        calls.append(argv_list)
        if str(fake_budget) in argv_list:
            if "status" in argv_list:
                return (
                    0,
                    json.dumps(
                        {
                            "live": {"balance_cu": 250.0, "active_assignments": 0},
                            "plan": {"reserve_ccu": 10.0},
                            "sessions": {"orphan_count": 0},
                            "estimated_hours_by_profile": [
                                {"profile": "A100", "rate_cu_hr": 5.35}
                            ],
                        }
                    ),
                    "",
                )
            if "log-start" in argv_list:
                return 0, json.dumps({"balance_cu": 250.0}), ""
            if "log-stop" in argv_list:
                return 0, json.dumps({"ok": True}), ""
        if "new" in argv_list:
            new_attempts += 1
            if new_attempts == 1:
                return 1, "", "Allocation refused (precondition failed)"
            if new_attempts == 2:
                # Real exception raised by _run_cli on subprocess timeout
                raise ConnectorError("Colab CLI timed out after 180.0s: ['colab', 'new']")
            return 0, "Session created", ""
        if "stop" in argv_list:
            return 0, "Stopped", ""
        return 0, "", ""

    conn._run_cli = _fake_run_cli  # type: ignore[method-assign]

    handle = conn.provision(ResourceSpec(backend="colab", gpu="A100"), lease_id="lease-retry-ok")
    assert handle.gpu_shape == "A100"
    assert new_attempts == 3
    stop_calls = [c for c in calls if "stop" in c and str(fake_budget) not in c]
    log_start_calls = [c for c in calls if "log-start" in c]
    log_stop_calls = [c for c in calls if "log-stop" in c]
    assert len(stop_calls) == 2
    assert len(log_start_calls) == 1
    # Intermediate retries must NEVER emit log-stop when a later attempt succeeds!
    assert len(log_stop_calls) == 0

    # Exhausted timeouts must emit exactly ONE final log-stop (no double stop)
    calls.clear()

    def _always_timeout_cli(
        argv: Any, *, allow_during_stop: bool = False, timeout_s: float | None = None
    ) -> tuple[int, str, str]:
        argv_list = list(argv)
        calls.append(argv_list)
        if str(fake_budget) in argv_list:
            if "status" in argv_list:
                return 0, json.dumps({"live": {"balance_cu": 250.0}, "plan": {}}), ""
            return 0, json.dumps({"ok": True, "balance_cu": 250.0}), ""
        if "new" in argv_list:
            raise ConnectorError("Colab CLI timed out after 180.0s")
        return 0, "Stopped", ""

    conn._run_cli = _always_timeout_cli  # type: ignore[method-assign]
    with pytest.raises(ConnectorError, match="timed out"):
        conn.provision(ResourceSpec(backend="colab", gpu="A100"), lease_id="lease-timeout-all")
    # log-start runs only after `colab new` succeeds (no ghost pre_flight entries on failure).
    assert len([c for c in calls if "log-start" in c]) == 0
    assert len([c for c in calls if "log-stop" in c]) == 1
    # 2 intermediate stops + 1 final outer stop = 3 (not 4!)
    assert len([c for c in calls if "stop" in c and str(fake_budget) not in c]) == 3

    # Non-transient error must NOT retry
    non_transient_attempts = 0
    conn._budget_script = None

    def _non_transient_cli(
        argv: Any, *, allow_during_stop: bool = False, timeout_s: float | None = None
    ) -> tuple[int, str, str]:
        nonlocal non_transient_attempts
        argv_list = list(argv)
        if "new" in argv_list:
            non_transient_attempts += 1
            return 1, "", "Invalid OAuth client secret"
        return 0, "", ""

    conn._run_cli = _non_transient_cli  # type: ignore[method-assign]
    with pytest.raises(CapacityUnavailableError, match="Invalid OAuth"):
        conn.provision(ResourceSpec(backend="colab", gpu="A100"), lease_id="lease-fail-fast")
    assert non_transient_attempts == 1

    # Stop request during retry backoff interrupts immediately
    conn2 = ColabConnector(
        ColabConfig(
            sif_path=sif_file,
            acquire_retries=2,
            acquire_interval_s=5.0,
            keepalive_interval_s=0.0,
        )
    )
    conn2._budget_script = None

    def _cancel_on_first(
        argv: Any, *, allow_during_stop: bool = False, timeout_s: float | None = None
    ) -> tuple[int, str, str]:
        if "new" in list(argv):
            conn2.request_stop()
            return 1, "", "Allocation refused (precondition failed)"
        return 0, "", ""

    conn2._run_cli = _cancel_on_first  # type: ignore[method-assign]
    t0 = time.monotonic()
    with pytest.raises(ConnectorCancelledError):
        conn2.provision(ResourceSpec(backend="colab", gpu="L4"), lease_id="lease-cancel-retry")
    assert time.monotonic() - t0 < 1.0


def test_colab_batch_chunk_upload_uses_single_sif_invocation_and_falls_back(
    sandbox_tmp_dir: Path,
) -> None:
    """Multi-chunk transfers require SIF_MAGIC, batch into one call, detect preempt, & fall back."""
    fake_non_sif = sandbox_tmp_dir / "not_a_sif.sif"
    fake_non_sif.write_bytes(b"\x00" * 2048)
    assert not ColabConnector(ColabConfig(sif_path=fake_non_sif))._can_batch_upload_in_sif()

    sif_file = sandbox_tmp_dir / "real_magic.sif"
    sif_file.write_bytes(b"#!/usr/bin/env run-singularity\n\x00SIF_MAGIC\x00" + b"\x00" * 128)

    stage_dir = sandbox_tmp_dir / "stage"
    stage_dir.mkdir()
    f1 = stage_dir / "chunk_0000.tar.gz"
    f2 = stage_dir / "manifest.sha256"
    f1.write_bytes(b"chunk-data")
    f2.write_text("{}", encoding="utf-8")
    pairs = [(f1, "/content/.weave_stage/c0"), (f2, "/content/.weave_stage/manifest.sha256")]

    conn = ColabConnector(ColabConfig(sif_path=sif_file, keepalive_interval_s=0.0))
    assert conn._can_batch_upload_in_sif()
    invocations: list[list[str]] = []

    def _fake_batch_ok(
        argv: Any, *, allow_during_stop: bool = False, timeout_s: float | None = None
    ) -> tuple[int, str, str]:
        argv_list = list(argv)
        invocations.append(argv_list)
        assert "python3" in argv_list
        assert "-c" in argv_list
        assert timeout_s is not None and timeout_s >= 300.0
        return 0, 'WEAVE_JSON:{"transferred": 2, "uploaded": 2, "total": 2}\n', ""

    conn._run_cli = _fake_batch_ok  # type: ignore[method-assign]
    conn._upload_files_batch("weave-s1", pairs, staging_dir=stage_dir)
    assert len(invocations) == 1
    assert not (stage_dir / "_weave_upload_batch.json").exists()

    # Batched download path
    invocations.clear()
    dl_pairs = [("/content/.weave_stage/c0", f1), ("/content/.weave_stage/c1", f2)]

    def _fake_dl_ok(
        argv: Any, *, allow_during_stop: bool = False, timeout_s: float | None = None
    ) -> tuple[int, str, str]:
        argv_list = list(argv)
        invocations.append(argv_list)
        assert "download" in argv_list
        return 0, 'WEAVE_JSON:{"transferred": 2, "downloaded": 2, "total": 2}\n', ""

    conn._run_cli = _fake_dl_ok  # type: ignore[method-assign]
    conn._download_files_batch("weave-s1", dl_pairs, staging_dir=stage_dir)
    assert len(invocations) == 1
    assert not (stage_dir / "_weave_download_batch.json").exists()

    # Session preemption during batch transfer raises WorkerPreemptedError
    def _fake_preempt(
        argv: Any, *, allow_during_stop: bool = False, timeout_s: float | None = None
    ) -> tuple[int, str, str]:
        return 1, "", "HTTP 410 runtime terminated"

    conn._run_cli = _fake_preempt  # type: ignore[method-assign]
    with pytest.raises(WorkerPreemptedError):
        conn._upload_files_batch("weave-s1", pairs, staging_dir=stage_dir)

    # Fallback path when container lacks colab_cli (rc=78)
    invocations.clear()

    def _fake_batch_unsupported(
        argv: Any, *, allow_during_stop: bool = False, timeout_s: float | None = None
    ) -> tuple[int, str, str]:
        argv_list = list(argv)
        invocations.append(argv_list)
        if "python3" in argv_list:
            return 78, "WEAVE_COLAB_BATCH_UNSUPPORTED: no colab_cli\n", ""
        return 0, "Uploaded", ""

    conn._run_cli = _fake_batch_unsupported  # type: ignore[method-assign]
    conn._upload_files_batch("weave-s1", pairs, staging_dir=stage_dir)
    assert len(invocations) == 3  # 1 batch probe + 2 serial `colab upload` fallbacks
    assert all("upload" in c for c in invocations[1:])


# ---------------------------------------------------------------------------
# #3: Workspace staging excludes `--sync-dir` and `.weaveignore`
# ---------------------------------------------------------------------------


def test_workspace_stage_excludes_sync_dirs_and_weaveignore(sandbox_tmp_dir: Path) -> None:
    weave_home = sandbox_tmp_dir / ".weave_ign"
    paths = LabPaths.for_lab("lab-ign", weave_home=weave_home)
    paths.ensure_dirs(create_worktree=True)
    wt = paths.worktree_dir
    (wt / "train.py").write_text("print('ok')\n", encoding="utf-8")
    (wt / ".weaveignore").write_text(
        "# ignore large checkpoints & test rsync-style globs\n"
        ".\n"
        "*.pt\n"
        "scratch_out/\n"
        "checkpoints/*.bin\n"
        "deep/**/*.tmp\n"
        "build*\n",
        encoding="utf-8",
    )
    (wt / "model.pt").write_bytes(b"weights")
    (wt / "scratch_out").mkdir()
    (wt / "scratch_out" / "dump.bin").write_bytes(b"junk")
    (wt / "checkpoints" / "sub").mkdir(parents=True)
    (wt / "checkpoints" / "top.bin").write_bytes(b"ignored-top")
    (wt / "checkpoints" / "sub" / "nested.bin").write_bytes(b"kept-nested")
    sync_dir = wt / "ckpts_mirror" / "v4_run"
    sync_dir.mkdir(parents=True)
    (sync_dir / "resume_state.pt").write_bytes(b"huge")

    # Relative extra_sync_dirs resolves against worktree_dir, not process CWD
    excludes = resolve_workspace_stage_excludes(
        wt, extra_sync_dirs=[Path("ckpts_mirror/v4_run")]
    )
    assert "." not in excludes
    assert is_excluded_relative_path("ckpts_mirror/v4_run", excludes)
    assert is_excluded_relative_path("ckpts_mirror/v4_run/resume_state.pt", excludes)
    assert is_excluded_relative_path("model.pt", excludes)
    assert is_excluded_relative_path("scratch_out/dump.bin", excludes)
    # Segment-aware glob: `*` must NOT cross `/`, while `**` DOES cross `/`
    assert is_excluded_relative_path("checkpoints/top.bin", excludes)
    assert not is_excluded_relative_path("checkpoints/sub/nested.bin", excludes)
    assert not is_excluded_relative_path("other/checkpoints/top.bin", excludes)
    assert is_excluded_relative_path("deep/a.tmp", excludes)
    assert is_excluded_relative_path("deep/a/b/c.tmp", excludes)
    # Non-slash glob matches ancestor directory component too
    assert is_excluded_relative_path("build_cache/out.py", excludes)
    assert not is_excluded_relative_path("train.py", excludes)

    # Hash and chunked archive both ignore the excluded files/dirs identically
    h1 = hash_directory_tree(wt, exclude_dirs=excludes)
    (sync_dir / "extra.bin").write_bytes(b"changed")
    (wt / "model.pt").write_bytes(b"changed-weights")
    h2 = hash_directory_tree(wt, exclude_dirs=excludes)
    assert h1 == h2

    out_stage = sandbox_tmp_dir / "chunks"
    manifest_path = pack_chunked_archive(wt, out_stage, exclude_dirs=excludes)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    # train.py, .weaveignore, and checkpoints/sub/nested.bin only
    assert manifest["file_count"] == 3

    # WorkspaceManager.snapshot_code also respects `.weaveignore`
    wm = WorkspaceManager(paths, lab_id="lab-ign")
    snap_dir = sandbox_tmp_dir / "snap"
    wm.snapshot_code(snap_dir)
    assert (snap_dir / "train.py").is_file()
    assert not (snap_dir / "model.pt").exists()
    assert not (snap_dir / "scratch_out").exists()
    assert not (snap_dir / "checkpoints" / "top.bin").exists()
    assert (snap_dir / "checkpoints" / "sub" / "nested.bin").is_file()


# ---------------------------------------------------------------------------
# #4 & #5: Phase 0 baseline limits in prompt/meter + Tier B `agy` isolation
# ---------------------------------------------------------------------------


def test_baseline_prompt_and_meter_expose_time_and_eval_limits(sandbox_tmp_dir: Path) -> None:
    wt = sandbox_tmp_dir / "ws"
    wt.mkdir()
    state_dir = sandbox_tmp_dir / "state"
    state_dir.mkdir()
    ctx = AgentContext(
        lab_id="lab-base",
        session_mode="episodic",
        worktree_dir=wt,
        host_state_dir=state_dir,
        phase="baseline",
        baseline_budget_min=30,
        baseline_max_evals=3,
    )
    prompt = build_runtime_prompt(ctx, use_host_paths=True)
    assert "time_limit: 30m" in prompt
    assert "max_evals: 3" in prompt
    assert len(prompt.split()) <= 220

    meter = format_meter_line(
        MeterSnapshot(
            phase="baseline",
            val_evals_used=1,
            max_val_evals=3,
            elapsed_s=125.0,
            time_limit_s=1800.0,
            backend="local",
        )
    )
    assert "baseline_evals 1/3" in meter
    assert "elapsed 2m05s/30m00s" in meter


def test_agy_adapter_disables_slash_commands_and_denies_global_customizations(
    sandbox_tmp_dir: Path,
) -> None:
    lab_home = sandbox_tmp_dir / "lab_home"
    (lab_home / "sealed").mkdir(parents=True)
    wt = lab_home / "worktree"
    wt.mkdir()
    state_dir = lab_home / "agent_state"
    state_dir.mkdir()
    ctx = AgentContext(
        lab_id="lab-agy",
        session_mode="episodic",
        worktree_dir=wt,
        host_state_dir=state_dir,
        records_dir=lab_home / "sanitized_records",
        model="gemini-4-neon-xhigh",
    )
    cmd = AgyAdapter().build_command(ctx)
    assert "--disable-slash-commands" in cmd
    settings_idx = cmd.index("--settings")
    settings = json.loads(cmd[settings_idx + 1])
    deny_rules = settings["permissions"]["deny"]
    home_str = str(Path.home().expanduser().resolve())
    lab_str = str(lab_home.resolve())
    # Wholesale ~/.gemini, ~/.agents, ~/.claude denies
    assert f"read_file({home_str}/.gemini)" in deny_rules
    assert f"write_file({home_str}/.gemini)" in deny_rules
    assert f"read_file({home_str}/.agents)" in deny_rules
    assert f"read_file({home_str}/.claude)" in deny_rules
    # Zone 1 logs & artifacts denied
    for rel in ("campaign.log", "results.tsv", "mirrors", "scratch", "tmp", "records"):
        assert f"read_file({lab_str}/{rel})" in deny_rules


# ---------------------------------------------------------------------------
# #6: `weave report` preserves promoted `keep` over trailing `stop`
# ---------------------------------------------------------------------------


def test_report_markdown_preserves_promoted_keep_over_trailing_stop() -> None:
    report = {
        "lab_id": "lab-rep",
        "generated_at": "2026-12-13T00:00:00Z",
        "task_name": "seq2function",
        "primary_metric": "fragment_all.pearson_r",
        "higher_is_better": True,
        "isolation_tier": "tier_b_external_oauth",
        "feedback_mode": "full",
        "eval_isolation_mode": "strict-blind",
        "egress_profile": "packages-only",
        "policy": {"allowed_backends": ["local"], "allowed_gpus": []},
        "integrity": {"policy_ok": True, "policy_sha256": "abc", "ledger_ok": True},
        "anchors": {},
        "best_eval_id": 4,
        "best_score": 0.864526,
        "best_sbs": 1.0053,
        "evals": [
            {
                "eval_id": 4,
                "phase": "research",
                "primary_score": 0.864526,
                "sbs_score": 1.0053,
                "backend": "colab",
                "gpu_shape": "L4",
                "infer_s": 218.9,
                "ckpt_mb": 47.49,
                "compute_cost": 0.56,
                "redacted": False,
            }
        ],
        "decisions": [
            {
                "decision_id": 5,
                "action": "keep",
                "eval_id": 4,
                "promoted": True,
                "best_eval_id": 4,
                "git_commit": "4b098a7c3bd2",
                "rationale": "Promoted best model",
            },
            {
                "decision_id": 6,
                "action": "stop",
                "eval_id": 4,
                "promoted": False,
                "best_eval_id": 4,
                "git_commit": "4b098a7c3bd2",
                "rationale": "Campaign complete",
            },
        ],
        "leases": [],
        "checkpoint_mirrors": [],
        "egress_summary": {"total_requests": 0, "allowed_count": 0, "denied_count": 0},
    }
    md = render_campaign_report_markdown(report)
    traj_section = md.split("## Evaluation & Decision Trajectory")[1].split("## Decisions")[0]
    assert "| 4 | research | 0.864526 | 1.005 | - | keep | true |" in traj_section

    # Verify shared helper + results.tsv + web api all enforce the same precedence & reject bools
    raw_with_bool: list[dict[str, Any]] = [
        {"eval_id": True, "action": "discard", "promoted": False},
        {"eval_id": 4, "action": "keep", "promoted": True},
        {"eval_id": 4, "action": "stop", "promoted": False},
    ]
    indexed = index_decisions_by_eval(raw_with_bool)
    assert 1 not in indexed
    assert indexed[4]["action"] == "keep"
    assert indexed[4]["promoted"] is True

    rec_keep = DecisionRecord(
        decision_id=5,
        lab_id="lab-rep",
        action=DecisionAction.KEEP,
        eval_id=4,
        promoted=True,
        best_eval_id=4,
        rationale="Promoted best model",
    )
    rec_stop = DecisionRecord(
        decision_id=6,
        lab_id="lab-rep",
        action=DecisionAction.STOP,
        eval_id=4,
        promoted=False,
        best_eval_id=4,
        rationale="Campaign complete",
    )
    assert _decision_map_by_eval([rec_keep, rec_stop])[4].action == DecisionAction.KEEP
    ev4 = EvalReceipt(
        eval_id=4,
        lab_id="lab-rep",
        phase="research",
        primary_metric="fragment_all.pearson_r",
        primary_score=0.864526,
    )
    tsv = _build_results_tsv([ev4], [rec_keep, rec_stop], sanitized=False)
    assert "\tkeep\ttrue\t" in tsv


# ---------------------------------------------------------------------------
# #7 & #9: Broker `handle_status` parity & plain-text `campaign.log`
# ---------------------------------------------------------------------------


def test_broker_handle_status_parity_and_campaign_log_mirror(sandbox_tmp_dir: Path) -> None:
    weave_home = sandbox_tmp_dir / ".weave"
    paths = LabPaths.for_lab("lab-status", weave_home=weave_home)
    paths.ensure_dirs()
    paths.worktree_dir.mkdir(parents=True, exist_ok=True)

    policy = CampaignPolicy(
        lab_id="lab-status",
        allowed_backends=["local", "colab"],
        allowed_gpus=["L4"],
        max_compute_budget=100.0,
        reserve_budget=50.0,
    )
    paths.policy_path.write_text(policy.canonical_json() + "\n", encoding="utf-8")
    paths.policy_sha256_path.write_text(policy.canonical_sha256() + "\n", encoding="utf-8")

    db = LabDB(paths.db_path)
    try:
        ledger = LedgerStore(paths, db, policy.feedback_mode)
        ev = EvalReceipt(
            eval_id=1,
            lab_id="lab-status",
            phase="research",
            primary_metric="fragment_all.pearson_r",
            primary_score=0.861,
            sbs_score=1.002,
            compute_cost=1.5,
            backend="colab",
        )
        ledger.append_eval(ev, sanitized_receipt=ev)
        db.insert_checkpoint_mirror(
            CheckpointMirrorRecord(
                mirror_id="mir-1",
                lab_id="lab-status",
                job_id="job-1",
                lease_id="lease-1",
                remote_path="/content/ckpts/m1",
                local_path=str(paths.worktree_dir / "memory" / "m1"),
                snapshot_path=str(paths.mirrors_dir / "job-1" / "snap_1"),
                manifest_sha256="a" * 64,
                total_bytes=4096,
                file_count=2,
                verified=True,
            )
        )
    finally:
        db.close()

    gdb = GlobalLeaseDB(paths.global_leases_db)
    try:
        started = datetime.now(UTC) - timedelta(minutes=30)
        gdb.insert_lease(
            LeaseRecord(
                lease_id="lease-live-1",
                lab_id="lab-status",
                idempotency_key="lab-status:colab:L4:lease-live-1",
                backend="colab",
                gpu_shape="L4",
                state=LeaseState.ACTIVE,
                hard_ttl_s=3600,
                idle_reap_s=900,
                max_budget=10.0,
                estimated_cost=0.1,
                burn_rate_per_hr=2.73,
                created_at=started,
                last_activity_at=started,
            )
        )
        # PROVISIONING lease must NOT accrue live billing
        gdb.insert_lease(
            LeaseRecord(
                lease_id="lease-prov-1",
                lab_id="lab-status",
                idempotency_key="lab-status:colab:A100:lease-prov-1",
                backend="colab",
                gpu_shape="A100",
                state=LeaseState.PROVISIONING,
                hard_ttl_s=3600,
                idle_reap_s=900,
                max_budget=10.0,
                estimated_cost=0.0,
                burn_rate_per_hr=50.0,
                created_at=datetime.now(UTC) - timedelta(hours=2),
                last_activity_at=datetime.now(UTC) - timedelta(hours=2),
            )
        )
    finally:
        gdb.close()

    # Verify hard_ttl_s clamping on compute_live_lease_accrual directly
    old_lease = LeaseRecord(
        lease_id="lease-clamped",
        lab_id="lab-status",
        idempotency_key="k",
        backend="colab",
        state=LeaseState.ACTIVE,
        hard_ttl_s=1800,  # 0.5 hr max
        burn_rate_per_hr=4.0,
        estimated_cost=0.0,
        created_at=datetime.now(UTC) - timedelta(hours=10),
    )
    assert compute_live_lease_accrual([old_lease]) == pytest.approx(2.0, rel=1e-3)

    daemon = LabDaemon(paths, connectors={"colab": ColabConnector(ColabConfig())})
    with daemon:
        st = daemon.handle_status({})
        assert st["best_eval_id"] == 1
        assert st["best_score"] == pytest.approx(0.861)
        assert st["best_sbs"] == pytest.approx(1.002)
        assert st["last_checkpoint_mirror"] is not None
        assert st["last_checkpoint_mirror"]["mirror_id"] == "mir-1"
        assert "snapshot_path" not in st["last_checkpoint_mirror"]
        # Tier A strict must rewrite host local_path to /workspace/...
        assert st["last_checkpoint_mirror"]["local_path"] == "/workspace/memory/m1"
        # 30 min at 2.73/hr ~ 1.365 live cost (PROVISIONING 50/hr excluded!)
        settled = st["settled_compute_cost"]
        assert settled + 1.0 < st["compute_cost"] < settled + 2.0

        # Offline host status payload keeps settled compute_cost and exposes live_compute_cost
        host_st = build_lab_status_payload(paths)
        assert host_st["live_compute_cost"] == pytest.approx(st["live_compute_cost"], abs=0.05)
        assert host_st["compute_cost"] == pytest.approx(st["settled_compute_cost"])
        assert host_st["settled_compute_cost"] == pytest.approx(st["settled_compute_cost"])

        # handle_meter exposes phase and time_limit_s
        daemon._active_phase = "baseline"
        daemon._baseline_budget_s = 1800.0
        meter_payload = daemon.handle_meter({})
        assert meter_payload["phase"] == "baseline"
        assert meter_payload["time_limit_s"] == pytest.approx(1800.0)

        # Baseline turn events must go to baseline.jsonl (no collision with research ep_0001.jsonl)
        daemon.record_turn_event(
            TurnEvent(
                event_type="assistant",
                lab_id="lab-status",
                episode_id=1,
                turn_index=0,
                message="Baseline probe complete",
            )
        )
        daemon._active_phase = "research"
        daemon.record_turn_event(
            TurnEvent(
                event_type="assistant",
                lab_id="lab-status",
                episode_id=2,
                turn_index=5,
                message="Finished epoch 4 validation",
            )
        )
        # step_update with tool_call + ERROR must appear in campaign.log
        daemon.record_turn_event(
            TurnEvent(
                event_type="step_update",
                lab_id="lab-status",
                episode_id=2,
                turn_index=6,
                message="Command timed out",
                data={
                    "step_update": {
                        "step_type": "tool_call",
                        "state": "error",
                        "tool_info": {"name": "run_command"},
                    }
                },
            )
        )
        # Allowed egress must NOT spam campaign.log; denied egress MUST be logged
        daemon._on_egress_audit_event(
            EgressAuditRecord(
                method="CONNECT",
                domain="pypi.org",
                allowed=True,
                reason="allowlist",
            )
        )
        daemon._on_egress_audit_event(
            EgressAuditRecord(
                method="CONNECT",
                domain="evil.example",
                allowed=False,
                reason="denied",
            )
        )

    camp_log = paths.lab_home / "campaign.log"
    base_jsonl = paths.lab_home / "agent_state" / "baseline.jsonl"
    ep_jsonl = paths.lab_home / "agent_state" / "ep_0002.jsonl"
    assert camp_log.is_file()
    assert base_jsonl.is_file()
    assert ep_jsonl.is_file()
    assert not (paths.lab_home / "agent_state" / "ep_0001.jsonl").exists()
    assert stat.S_IMODE(os.stat(camp_log).st_mode) == 0o600
    assert stat.S_IMODE(os.stat(ep_jsonl).st_mode) == 0o600
    log_txt = camp_log.read_text(encoding="utf-8")
    assert "Finished epoch 4 validation" in log_txt
    assert "tool run_command [ERROR]: Command timed out" in log_txt
    assert "evil.example (deny)" in log_txt
    assert "pypi.org (allow)" not in log_txt
    assert '"episode_id":2' in ep_jsonl.read_text(encoding="utf-8").replace(" ", "")

    # Under LADDER feedback_mode, raw eval score must be redacted in campaign.log
    paths_lad = LabPaths.for_lab("lab-ladder-log", weave_home=weave_home)
    paths_lad.ensure_dirs(create_worktree=True)
    pol_lad = CampaignPolicy(
        lab_id="lab-ladder-log",
        feedback_mode=FeedbackMode.LADDER,
        allowed_backends=["local"],
    )
    paths_lad.policy_path.write_text(pol_lad.canonical_json() + "\n", encoding="utf-8")
    paths_lad.policy_sha256_path.write_text(pol_lad.canonical_sha256() + "\n", encoding="utf-8")
    d_lad = LabDaemon(paths_lad)
    with d_lad:
        raw_ev = EvalReceipt(
            eval_id=1,
            lab_id="lab-ladder-log",
            phase="research",
            primary_metric="fragment_all.pearson_r",
            primary_score=0.912345,
            feedback_mode=FeedbackMode.LADDER,
            redacted=False,
        )
        red_ev = raw_ev.model_copy(update={"primary_score": None, "redacted": True})
        d_lad._publish_event(
            "eval",
            message=f"Eval #1 (research): fragment_all.pearson_r={raw_ev.primary_score}",
            campaign_log_message="Eval #1 (research): fragment_all.pearson_r=REDACTED (ladder)",
            data=raw_ev.model_dump(mode="json"),
            isolation_tier=IsolationTier.TIER_A_STRICT,
        )
        assert red_ev.redacted
    lad_txt = (paths_lad.lab_home / "campaign.log").read_text(encoding="utf-8")
    assert "0.912345" not in lad_txt
    assert "REDACTED (ladder)" in lad_txt


# ---------------------------------------------------------------------------
# #8: Constant predictor `feature_all.pearson_r` numerical stability
# ---------------------------------------------------------------------------


def test_constant_predictor_feature_all_pearson_is_none() -> None:
    rng = np.random.default_rng(7)
    # Uneven group sizes (3, 7, 13, 29, ...) previously caused 1-ULP mean drift on 2.74608855...
    const_val = 2.746088551234567
    groups: list[str] = []
    for g in range(80):
        groups.extend([f"feat_{g}"] * ((g % 19) + 1))
    n = len(groups)
    y_true = rng.normal(loc=2.5, scale=1.5, size=(n, 1))
    y_pred = np.full((n, 1), const_val, dtype=np.float64)

    ft, fp, _, _ = _aggregate_feature_groups(y_true, y_pred, None, groups)
    assert _is_constant_array(fp[:, 0])
    assert pearson_r(ft[:, 0], fp[:, 0]) is None
    macro, _ = compute_axis_metrics(ft, fp, ["Log2RPM_K562"])
    assert macro["pearson_r"] is None

    # Even if an external caller introduces ~1e-15 ULP jitter around a constant,
    # it must still be treated as constant.
    jittered = np.full(100, const_val, dtype=np.float64) + rng.uniform(-1e-15, 1e-15, size=100)
    assert _is_constant_array(jittered)
    assert pearson_r(rng.normal(size=100), jittered) is None

    # Real small signal (1e-6) AND tiny-scale signal (1e-13) must NOT be treated as constant
    real_signal = const_val + np.linspace(0.0, 1e-6, 100)
    assert not _is_constant_array(real_signal)
    assert pearson_r(real_signal, real_signal) == pytest.approx(1.0)

    tiny_signal = np.array([1e-13, 2e-13, 3e-13, 4e-13], dtype=np.float64)
    assert not _is_constant_array(tiny_signal)
    assert pearson_r(tiny_signal, tiny_signal) == pytest.approx(1.0)

    # Constant predictor allelic deltas must also remain exact constant (pearson_r -> None)
    var_ids: list[str] = []
    roles: list[str] = []
    for v_i in range(30):
        var_ids.extend([f"v_{v_i}"] * 3)
        roles.extend(["ref"] * 3)
        var_ids.extend([f"v_{v_i}"] * 7)
        roles.extend(["alt"] * 7)
    nv = len(var_ids)
    dt, dp, _, _, _ = _aggregate_allelic_deltas(
        rng.normal(size=(nv, 1)),
        np.full((nv, 1), const_val, dtype=np.float64),
        None,
        var_ids,
        roles,
    )
    assert _is_constant_array(dp[:, 0])
    assert pearson_r(dt[:, 0], dp[:, 0]) is None


# ---------------------------------------------------------------------------
# #10: Broker UDS cleanly handles peer disconnect mid-RPC
# ---------------------------------------------------------------------------


def test_broker_handles_peer_disconnect_without_unhandled_task_error(
    sandbox_tmp_dir: Path,
) -> None:
    sock_path = sandbox_tmp_dir / "broker.sock"

    class _SlowHandler:
        def handle_exec(self, params: dict[str, Any]) -> dict[str, Any]:
            time.sleep(0.15)
            return {"ok": True}

        def handle_eval(self, params: dict[str, Any]) -> dict[str, Any]:
            return {}

        def handle_decide(self, params: dict[str, Any]) -> dict[str, Any]:
            return {}

        def handle_status(self, params: dict[str, Any]) -> dict[str, Any]:
            return {}

        def handle_meter(self, params: dict[str, Any]) -> dict[str, Any]:
            return {}

    server = LabBrokerServer(sock_path, "secret-tok", _SlowHandler())
    unhandled: list[dict[str, Any]] = []
    with server.in_thread():
        assert server._loop is not None
        server._loop.call_soon_threadsafe(
            server._loop.set_exception_handler,
            lambda _loop, ctx: unhandled.append(dict(ctx)),
        )
        time.sleep(0.02)

        # Connect, send a valid slow RPC, and immediately close socket before reply arrives
        cli = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        cli.connect(str(sock_path))
        req = json.dumps({"jsonrpc": "2.0", "id": 1, "token": "secret-tok", "method": "exec"})
        cli.sendall((req + "\n").encode("utf-8"))
        cli.close()
        time.sleep(0.3)

        # Broker must remain healthy for subsequent clients with zero unhandled task exceptions
        cli2 = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        cli2.connect(str(sock_path))
        req2 = json.dumps({"jsonrpc": "2.0", "id": 2, "token": "secret-tok", "method": "status"})
        cli2.sendall((req2 + "\n").encode("utf-8"))
        resp = json.loads(cli2.recv(4096).decode("utf-8"))
        cli2.close()
        assert resp["id"] == 2
        assert resp["result"] == {}
    assert unhandled == []


# ---------------------------------------------------------------------------
# #11a: `weave web` port collision auto-fallback & actionable explicit error
# ---------------------------------------------------------------------------


def test_web_server_port_collision_fallback_and_explicit_hint(sandbox_tmp_dir: Path) -> None:
    weave_home = sandbox_tmp_dir / ".weave"
    weave_home.mkdir()

    # Occupy an ephemeral port on 127.0.0.1
    blocker = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    blocker.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    blocker.bind(("127.0.0.1", 0))
    blocker.listen(1)
    busy_port = int(blocker.getsockname()[1])
    try:
        # Explicit port (fallback_on_conflict=False) fails with helpful --port 0 hint
        with pytest.raises(OSError) as exc_info:
            start_web_server(
                weave_home, host="127.0.0.1", port=busy_port, fallback_on_conflict=False
            )
        assert exc_info.value.errno == errno.EADDRINUSE
        assert "--port 0" in str(exc_info.value)

        # Default fallback_on_conflict=True automatically binds a free port instead
        url, _tok, stop_fn = start_web_server(
            weave_home, host="127.0.0.1", port=busy_port, fallback_on_conflict=True
        )
        try:
            assert f":{busy_port}/" not in url
            assert url.startswith("http://127.0.0.1:")
        finally:
            stop_fn()
    finally:
        blocker.close()
