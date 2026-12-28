"""Unit and daemon tests for Milestone 4: live steering, top-ups, and TOCTOU safety."""

from __future__ import annotations

import json
import os
import socket
import stat
import threading
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from weave.agents.prompt import format_meter_line
from weave.connectors.base import (
    CapacityQuote,
    HeartbeatStatus,
    JobRef,
    JobSpec,
    JobState,
    JobStatus,
    StageManifest,
    VerifiedManifest,
    WorkerHandle,
)
from weave.connectors.colab import ColabConfig, ColabConnector
from weave.lab.broker import LabControlClient, read_control_token
from weave.lab.db import BudgetExceededError, LabDB
from weave.lab.engine import LabDaemon
from weave.lab.grader import EvalLimitExceededError
from weave.lab.ledger import LedgerStore, verify_lab_integrity
from weave.lab.workspace import WorkspaceManager
from weave.paths import LabPaths
from weave.sandbox import BwrapSandbox
from weave.tasks.base import DatasetBundle
from weave.tasks.seq2function import TASK
from weave.types import (
    BranchRecord,
    BranchState,
    CampaignPolicy,
    EgressProfile,
    EvalIsolationMode,
    ExplorationMode,
    FeedbackMode,
    IsolationTier,
    LeaseRecord,
    LeaseState,
    ResourceSpec,
)

_DUMMY_PREDICT_PY = """from __future__ import annotations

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
    gc_weight = float(cfg.get("gc_weight", 1.0))
    preds = [
        gc_weight * ((str(s).upper().count("G") + str(s).upper().count("C")) / max(1, len(str(s))))
        for s in df["sequence"].tolist()
    ]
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


def _make_dna_sequences(rng: np.random.Generator, n: int, length: int = 36) -> list[str]:
    bases = np.array(["A", "C", "G", "T"])
    return ["".join(bases[rng.integers(0, 4, size=length)].tolist()) for _ in range(n)]


def _init_steering_lab(
    paths: LabPaths,
    *,
    feedback_mode: FeedbackMode = FeedbackMode.FULL,
    isolation_tier: IsolationTier = IsolationTier.TIER_A_STRICT,
    exploration_mode: ExplorationMode = ExplorationMode.SINGLE,
    allowed_backends: list[str] | None = None,
    allowed_gpus: list[str] | None = None,
    max_compute_budget: float = 10.0,
    max_val_evals: int = 3,
    seed: int = 19,
) -> CampaignPolicy:
    paths.ensure_dirs(create_worktree=False)
    policy = CampaignPolicy(
        lab_id=paths.lab_home.name,
        task_name="seq2function",
        primary_metric="fragment_all.pearson_r",
        higher_is_better=True,
        allowed_backends=allowed_backends or ["local"],
        allowed_gpus=allowed_gpus or [],
        max_compute_budget=max_compute_budget,
        reserve_budget=0.0,
        max_val_evals=max_val_evals,
        baseline_max_evals=2,
        feedback_mode=feedback_mode,
        isolation_tier=isolation_tier,
        eval_isolation_mode=EvalIsolationMode.STRICT_BLIND,
        egress_profile=EgressProfile.OFFLINE,
        exploration_mode=exploration_mode,
        portfolio_branches=2 if exploration_mode == ExplorationMode.PORTFOLIO else 1,
        max_parallel_branches=1,
        rc_consistency_enabled=False,
    )
    paths.policy_path.write_text(policy.canonical_json() + "\n", encoding="utf-8")
    paths.policy_sha256_path.write_text(policy.canonical_sha256() + "\n", encoding="utf-8")

    rng = np.random.default_rng(seed)
    raw_dir = paths.lab_home / "raw_inputs"
    raw_dir.mkdir(parents=True, exist_ok=True)
    train_seqs = _make_dna_sequences(rng, 20)
    val_seqs = _make_dna_sequences(rng, 20)
    train_path = raw_dir / "train.parquet"
    val_path = raw_dir / "val.parquet"

    def _gc(seq: str) -> float:
        return (seq.count("G") + seq.count("C")) / max(1, len(seq))

    pd.DataFrame(
        {
            "row_id": [f"tr_{i}" for i in range(len(train_seqs))],
            "sequence": train_seqs,
            "feat_id": ["f0"] * len(train_seqs),
            "chrom": ["chr1"] * len(train_seqs),
            "target": [2.0 * _gc(s) - 0.5 for s in train_seqs],
        }
    ).to_parquet(train_path, index=False)
    pd.DataFrame(
        {
            "row_id": [f"va_{i}" for i in range(len(val_seqs))],
            "sequence": val_seqs,
            "feat_id": ["f1"] * len(val_seqs),
            "chrom": ["chr2"] * len(val_seqs),
            "target": [2.0 * _gc(s) - 0.5 + float(rng.normal(0.0, 0.02)) for s in val_seqs],
        }
    ).to_parquet(val_path, index=False)

    prepared = TASK.prepare_dataset(
        DatasetBundle(train_path=train_path, val_path=val_path),
        public_dir=paths.lab_home / "public",
        sealed_dir=paths.sealed_dir,
        seed=seed,
    )
    db = LabDB(paths.db_path)
    try:
        db.set_meta("prepared_splits", prepared.model_dump(mode="json"))
        ledger = LedgerStore(paths, db, policy.feedback_mode)
        ledger.write_anchors(
            {"trivial": TASK.compute_trivial_floor(prepared, primary_metric=policy.primary_metric)}
        )
    finally:
        db.close()

    ws = WorkspaceManager(paths, lab_id=policy.lab_id)
    ws.init_greenfield({"predict.py": _DUMMY_PREDICT_PY, "requirements.txt": "numpy\n"})
    ckpt_dir = paths.worktree_dir / "ckpt_v1"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    (ckpt_dir / "checkpoint.json").write_text(json.dumps({"gc_weight": 2.0}), encoding="utf-8")
    return policy


class _FakeRemoteConnector:
    """Minimal remote ComputeConnector stub implementing `update_budget_ceiling`."""

    def __init__(self, backend_name: str = "colab", burn_rate: float = 1.0) -> None:
        self.name = backend_name
        self.burn_rate = burn_rate
        self.updated_ceilings: list[float] = []
        self._handles: dict[str, WorkerHandle] = {}

    def update_budget_ceiling(self, max_budget: float) -> None:
        self.updated_ceilings.append(float(max_budget))

    def probe(self, spec: ResourceSpec) -> CapacityQuote:
        return CapacityQuote(
            backend=self.name,
            available=True,
            gpu_shape=spec.gpu,
            estimated_burn_rate_per_hr=self.burn_rate,
            available_budget=100.0,
            budget_unit="ccu",
        )

    def provision(
        self,
        spec: ResourceSpec,
        *,
        lease_id: str,
        hard_ttl_s: int = 43200,
        idle_reap_s: int = 900,
    ) -> WorkerHandle:
        _ = (hard_ttl_s, idle_reap_s)
        handle = WorkerHandle(
            lease_id=lease_id,
            backend=self.name,
            worker_ref=f"{self.name}:{lease_id}",
            gpu_shape=spec.gpu,
            work_dir="/content/weave",
            burn_rate_per_hr=self.burn_rate,
        )
        self._handles[lease_id] = handle
        return handle

    def stage_in(
        self,
        handle: WorkerHandle,
        local_src: Path,
        remote_dst: str,
        *,
        cache_sha256: str | None = None,
        exclude_dirs: frozenset[str] = frozenset(),
    ) -> StageManifest:
        _ = (handle, cache_sha256, exclude_dirs)
        return StageManifest(remote_path=remote_dst, local_path=local_src, sha256="0" * 64)

    def submit(self, handle: WorkerHandle, job: JobSpec) -> JobRef:
        return JobRef(
            job_id=job.job_id,
            lease_id=handle.lease_id,
            backend=self.name,
            worker_ref=handle.worker_ref,
            work_dir=handle.work_dir,
        )

    def poll(self, ref: JobRef) -> JobStatus:
        return JobStatus(job_id=ref.job_id, state=JobState.SUCCEEDED, exit_code=0)

    def tail_logs(
        self, ref: JobRef, *, offset: int = 0, max_bytes: int = 65536
    ) -> tuple[bytes, int]:
        _ = (ref, max_bytes)
        return b"", offset

    def stage_out(
        self, handle: WorkerHandle, remote_src: str, local_dst: Path
    ) -> VerifiedManifest:
        _ = handle
        return VerifiedManifest(
            remote_path=remote_src,
            local_path=local_dst,
            sha256="0" * 64,
            verified=True,
        )

    def heartbeat(self, handle: WorkerHandle) -> HeartbeatStatus:
        return HeartbeatStatus(
            lease_id=handle.lease_id,
            alive=handle.lease_id in self._handles,
            preempted=False,
            gpu_shape=handle.gpu_shape,
            burn_rate_per_hr=self.burn_rate,
        )

    def terminate(self, handle: WorkerHandle) -> None:
        self._handles.pop(handle.lease_id, None)

    def list_leases(self) -> list[WorkerHandle]:
        return list(self._handles.values())


class _EventSubscriber:
    """Line-buffered UDS control.sock subscriber helper."""

    def __init__(self, sock_path: Path) -> None:
        self._sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self._sock.settimeout(3.0)
        self._sock.connect(str(sock_path))
        token = read_control_token(sock_path)
        payload = json.dumps({"action": "subscribe", "token": token}) + "\n"
        self._sock.sendall(payload.encode("utf-8"))
        self._reader = self._sock.makefile("r", encoding="utf-8")
        ack = json.loads(self._reader.readline())
        assert ack["type"] == "subscribed"

    def read_event(self, event_type: str) -> dict[str, Any]:
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            line = self._reader.readline()
            if not line:
                break
            if not line.strip():
                continue
            payload = json.loads(line)
            if payload.get("event_type") == event_type:
                return dict(payload)
        raise AssertionError(f"Did not receive {event_type!r} event on control.sock")

    def close(self) -> None:
        self._reader.close()
        self._sock.close()


def test_control_client_offline_and_unknown_command_handling(sandbox_tmp_dir: Path) -> None:
    missing = sandbox_tmp_dir / "missing.sock"
    client = LabControlClient(missing, timeout_s=1.0)
    resp = client.steer(note="hello")
    assert resp["ok"] is False
    assert resp["command"] == "steer"
    assert "unavailable" in str(resp["error"]).lower()

    bad_cmd = client.send_command("bogus")
    assert bad_cmd["ok"] is False
    assert "Unknown command" in str(bad_cmd["error"])


def test_steer_note_persists_ledger_ro_mirror_campaign_log_and_sse(
    tmp_lab_paths: LabPaths,
) -> None:
    _init_steering_lab(
        tmp_lab_paths,
        feedback_mode=FeedbackMode.LADDER,
        isolation_tier=IsolationTier.TIER_A_STRICT,
    )
    with LabDaemon(tmp_lab_paths, sandbox=BwrapSandbox()) as daemon:
        sub = _EventSubscriber(daemon.control_sock)
        try:
            client = LabControlClient(daemon.control_sock)
            resp = client.steer(
                note="Try a 2-layer CNN with residual skip connections.",
                author="operator",
            )
            assert resp["ok"] is True
            assert resp["command"] == "steer"
            assert resp["note_recorded"] is True
            assert resp["amended"] is False
            assert resp["note_id"] == 1
            assert resp["note_ledger_seq"] >= 1

            ev = sub.read_event("steering_note")
            assert ev["data"]["note_id"] == 1
            assert ev["data"]["author"] == "operator"
            assert "residual skip connections" in ev["data"]["message"]
        finally:
            sub.close()

        notes = daemon.db.list_steering_notes()
        assert len(notes) == 1
        assert notes[0].note_id == 1
        assert notes[0].author == "operator"
        assert notes[0].ledger_seq == resp["note_ledger_seq"]

        # LADDER mode writes read-only steering_notes.md into sanitized_records_dir (`0o444`).
        ro_notes = tmp_lab_paths.sanitized_records_dir / "steering_notes.md"
        assert ro_notes.is_file()
        assert stat.S_IMODE(os.lstat(ro_notes).st_mode) == 0o444
        md_text = ro_notes.read_text(encoding="utf-8")
        assert "Note #1" in md_text
        assert "operator" in md_text
        assert "residual skip connections" in md_text

        # Both ledgers stay valid and hash-chained.
        _, integrity = verify_lab_integrity(tmp_lab_paths)
        assert integrity["policy_ok"] is True
        assert integrity["ledger_ok"] is True
        assert integrity["sanitized_ledger_ok"] is True

        raw_entries = daemon.ledger.read_entries()
        assert any(
            e.kind == "event" and e.payload.get("event") == "steering_note"
            for e in raw_entries
        )
        san_entries = daemon.ledger.read_entries(tmp_lab_paths.sanitized_ledger_path)
        assert any(
            e.kind == "event" and e.payload.get("event") == "steering_note"
            for e in san_entries
        )

        # campaign.log contains a 1-line summary.
        log_text = (tmp_lab_paths.lab_home / "campaign.log").read_text(encoding="utf-8")
        assert "steering_note #1" in log_text


def test_build_meter_snapshot_tier_a_vs_tier_b_and_zero_nagging(
    sandbox_tmp_dir: Path,
) -> None:
    paths_a = LabPaths.for_lab("meter-tier-a", weave_home=sandbox_tmp_dir / ".weave")
    _init_steering_lab(
        paths_a,
        feedback_mode=FeedbackMode.FULL,
        isolation_tier=IsolationTier.TIER_A_STRICT,
    )
    with LabDaemon(paths_a, sandbox=BwrapSandbox()) as daemon_a:
        snap0 = daemon_a.build_meter_snapshot()
        assert snap0.steering_note_count == 0
        assert snap0.latest_steering_note_at is None
        assert snap0.steering_notes_path is None
        footer0 = format_meter_line(snap0)
        assert len(footer0.splitlines()) == 2
        assert "steering" not in footer0.lower()

        resp = LabControlClient(daemon_a.control_sock).steer(note="Check GC baseline.")
        assert resp["ok"] is True
        snap1 = daemon_a.build_meter_snapshot()
        assert snap1.steering_note_count == 1
        assert snap1.latest_steering_note_at is not None
        assert snap1.steering_notes_path == "/lab/records/steering_notes.md"
        footer1 = format_meter_line(snap1)
        assert len(footer1.splitlines()) == 3
        assert "/lab/records/steering_notes.md" in footer1.splitlines()[2]

    paths_b = LabPaths.for_lab("meter-tier-b", weave_home=sandbox_tmp_dir / ".weave")
    _init_steering_lab(
        paths_b,
        feedback_mode=FeedbackMode.LADDER,
        isolation_tier=IsolationTier.TIER_B_EXTERNAL_OAUTH,
    )
    with LabDaemon(paths_b, sandbox=BwrapSandbox()) as daemon_b:
        resp_b = LabControlClient(daemon_b.control_sock).steer(note="Host path notice check.")
        assert resp_b["ok"] is True
        snap_b = daemon_b.build_meter_snapshot()
        assert snap_b.steering_note_count == 1
        assert snap_b.steering_notes_path == str(
            paths_b.sanitized_records_dir / "steering_notes.md"
        )
        assert snap_b.latest_steering_note_at is not None
        assert snap_b.latest_steering_note_at == datetime.fromisoformat(
            snap_b.latest_steering_note_at
        ).astimezone(UTC).isoformat()


def test_steer_validate_before_mutate_and_branch_monotonic_guards(
    sandbox_tmp_dir: Path,
) -> None:
    # 1. Single-mode lab rejects target_branch and invalid top-up does NOT commit note.
    paths_single = LabPaths.for_lab("single-steer", weave_home=sandbox_tmp_dir / ".weave")
    _init_steering_lab(
        paths_single,
        exploration_mode=ExplorationMode.SINGLE,
        max_compute_budget=10.0,
        max_val_evals=2,
    )
    with LabDaemon(paths_single, sandbox=BwrapSandbox()) as daemon:
        client = LabControlClient(daemon.control_sock)

        # Empty request fails cleanly without dropping UDS connection.
        empty_resp = client.send_command("steer", {})
        assert empty_resp["ok"] is False
        assert empty_resp["command"] == "steer"

        # Invalid top-up paired with valid note MUST NOT persist the note.
        for bad_params in (
            {"note": "Valid note text", "add_budget": -2.0},
            {"note": "Valid note text", "max_compute_budget": 5.0},
            {"note": "Valid note text", "add_budget": 2.0, "max_compute_budget": 15.0},
            {"note": "Valid note text", "add_evals": 0},
            {"note": "Valid note text", "add_evals": 1.5},
            {"note": "Valid note text", "add_evals": True},
            {"note": "Valid note text", "max_val_evals": 1},
            {"note": "Valid note text", "add_evals": 1, "max_val_evals": 4},
            {"note": "Valid note text", "target_branch": "b1_cnn"},
        ):
            r = client.send_command("steer", bad_params)
            assert r["ok"] is False, f"Expected failure for {bad_params!r}, got {r!r}"
            assert daemon.db.count_steering_notes() == 0
            assert not (paths_single.records_dir / "steering_notes.md").exists()
            assert daemon.policy.max_compute_budget == pytest.approx(10.0)
            assert daemon.policy.max_val_evals == 2

        # Invalid note paired with valid top-up MUST NOT mutate budget or evals.
        for bad_note in ("", "   ", "bad\x00note", "x" * 16_385, 123):
            r2 = client.send_command(
                "steer",
                {"note": bad_note, "add_budget": 5.0, "add_evals": 2},
            )
            assert r2["ok"] is False
            assert daemon.db.count_steering_notes() == 0
            assert daemon.policy.max_compute_budget == pytest.approx(10.0)
            assert daemon.policy.max_val_evals == 2

        # Daemon remains completely healthy after rejecting bad steers.
        ping = client.ping()
        assert ping["ok"] is True

    # 2. Portfolio mode validates target_branch against BranchRecord and branch_id rules.
    paths_port = LabPaths.for_lab("port-steer", weave_home=sandbox_tmp_dir / ".weave")
    _init_steering_lab(
        paths_port,
        exploration_mode=ExplorationMode.PORTFOLIO,
        max_compute_budget=20.0,
        max_val_evals=4,
    )
    with LabDaemon(paths_port, sandbox=BwrapSandbox()) as daemon_p:
        daemon_p.db.upsert_branch(
            BranchRecord(
                branch_id="b1_cnn",
                lab_id=daemon_p.policy.lab_id,
                display_name="CNN",
                architecture_family="cnn",
                color_slot=0,
                state=BranchState.ACTIVE,
            )
        )
        client_p = LabControlClient(daemon_p.control_sock)

        bad_branch = client_p.steer(note="Target missing", target_branch="b99_unknown")
        assert bad_branch["ok"] is False
        assert "Unknown portfolio branch" in str(bad_branch["error"])
        assert daemon_p.db.count_steering_notes() == 0

        reserved_branch = client_p.steer(note="Bad ref", target_branch="coordinator")
        assert reserved_branch["ok"] is False
        assert daemon_p.db.count_steering_notes() == 0

        ok_branch = client_p.steer(note="Try dilated blocks", target_branch="b1_cnn")
        assert ok_branch["ok"] is True
        assert ok_branch["note"]["target_branch"] == "b1_cnn"


def test_live_budget_and_eval_topup_unblocks_running_daemon_without_restart(
    tmp_lab_paths: LabPaths,
) -> None:
    _init_steering_lab(
        tmp_lab_paths,
        feedback_mode=FeedbackMode.FULL,
        allowed_backends=["local", "colab"],
        allowed_gpus=["T4"],
        max_compute_budget=1.0,
        max_val_evals=1,
    )
    remote_conn = _FakeRemoteConnector("colab", burn_rate=1.0)
    colab_conn = ColabConnector(ColabConfig(max_ccu=1.0, reserve_ccu=0.0, colab_cmd="echo"))

    with LabDaemon(
        tmp_lab_paths,
        connectors={"colab": remote_conn},
        sandbox=BwrapSandbox(),
    ) as daemon:
        # Also test ColabConnector live update_budget_ceiling directly.
        daemon._connectors["colab_real"] = colab_conn

        # 1. Run 1 local val eval -> hits max_val_evals=1.
        r1 = daemon.handle_eval({"checkpoint": "ckpt_v1", "backend": "local"})
        assert r1["eval_id"] == 1
        with pytest.raises(EvalLimitExceededError):
            daemon.handle_eval({"checkpoint": "ckpt_v1", "backend": "local"})

        # 2. Exhaust compute budget=1.0 via global lease -> hits BudgetExceededError.
        daemon.global_db.insert_lease(
            LeaseRecord(
                lease_id="lease-spent-1",
                lab_id=daemon.policy.lab_id,
                idempotency_key=f"{daemon.policy.lab_id}:colab:T4:spent-1",
                backend="colab",
                gpu_shape="T4",
                state=LeaseState.TERMINATED,
                estimated_cost=1.0,
                max_budget=1.0,
                burn_rate_per_hr=1.0,
            )
        )
        with pytest.raises(BudgetExceededError):
            daemon.lease_manager.acquire_warm_worker(
                "colab",
                ResourceSpec(backend="colab", gpu="T4"),
            )
        with pytest.raises(BudgetExceededError):
            daemon.handle_exec({"cmd": ["echo", "blocked"], "backend": "colab", "gpu": "T4"})

        # Monotonic guard rejects setting ceiling <= current spend or <= current val_evals_used.
        client = LabControlClient(daemon.control_sock)
        assert client.steer(max_compute_budget=1.0)["ok"] is False
        assert client.steer(max_val_evals=1)["ok"] is False

        # 3. Live top-up via control.sock WITHOUT restarting LabDaemon.
        sub = _EventSubscriber(daemon.control_sock)
        try:
            steer_resp = client.steer(
                note="Raise budget and eval ceiling to keep exploring.",
                add_budget=4.0,
                add_evals=2,
                reason="val curve still improving",
            )
            assert steer_resp["ok"] is True
            assert steer_resp["amended"] is True
            assert steer_resp["note_recorded"] is True
            assert steer_resp["old_max_compute_budget"] == pytest.approx(1.0)
            assert steer_resp["new_max_compute_budget"] == pytest.approx(5.0)
            assert steer_resp["old_max_val_evals"] == 1
            assert steer_resp["new_max_val_evals"] == 3

            ev_amend = sub.read_event("budget_amended")
            assert ev_amend["data"]["new_max_compute_budget"] == pytest.approx(5.0)
            assert ev_amend["data"]["new_max_val_evals"] == 3
            ev_note = sub.read_event("steering_note")
            assert ev_note["data"]["note_id"] == 1
        finally:
            sub.close()

        # Verify in-memory + disk state updated immediately without restart.
        assert daemon.policy.max_compute_budget == pytest.approx(5.0)
        assert daemon.policy.max_val_evals == 3
        assert daemon.lease_manager.max_budget == pytest.approx(5.0)
        assert daemon.grader.policy.max_compute_budget == pytest.approx(5.0)
        assert daemon.grader.policy.max_val_evals == 3
        assert remote_conn.updated_ceilings == [5.0]
        assert colab_conn.config.max_ccu == pytest.approx(5.0)
        assert daemon.verify_integrity().max_compute_budget == pytest.approx(5.0)

        # 4. Subsequent eval, exec, and lease acquisition now succeed on the same daemon.
        r2 = daemon.handle_eval({"checkpoint": "ckpt_v1", "backend": "local"})
        assert r2["eval_id"] == 2
        exec_res = daemon.handle_exec(
            {"cmd": ["echo", "unblocked"], "backend": "colab", "gpu": "T4"}
        )
        assert exec_res["state"] == JobState.SUCCEEDED.value
        handle = daemon.lease_manager.acquire_warm_worker(
            "colab",
            ResourceSpec(backend="colab", gpu="T4"),
        )
        assert handle.backend == "colab"
        daemon.lease_manager.terminate_lease(handle.lease_id)

        # Verify budget_amended + steering_note persisted in ledger.jsonl.
        events = [
            e.payload.get("event")
            for e in daemon.ledger.read_entries()
            if e.kind == "event"
        ]
        assert "budget_amended" in events
        assert "steering_note" in events


def test_colab_connector_update_budget_ceiling_unblocks_watchdog_tick(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    conn = ColabConnector(ColabConfig(max_ccu=1.0, reserve_ccu=0.0))
    handle = WorkerHandle(
        lease_id="lease-wd-1",
        backend="colab",
        worker_ref="sess-1",
        gpu_shape="L4",
        burn_rate_per_hr=2.0,
        metadata={"initial_balance_cu": 50.0, "hard_ttl_s": 3600},
    )
    monkeypatch.setattr(
        conn,
        "_probe_budget_single",
        lambda _h: {"balance_cu": 48.5, "spent_ccu": 1.5, "session_listed": True},
    )
    conn.update_budget_ceiling(5.0)
    assert conn.config.max_ccu == pytest.approx(5.0)
    assert conn.watchdog_tick(handle) is False
    assert conn.is_stop_requested is False


def test_concurrent_verify_integrity_stress_during_live_topups_no_toctou_error(
    tmp_lab_paths: LabPaths,
) -> None:
    _init_steering_lab(
        tmp_lab_paths,
        feedback_mode=FeedbackMode.LADDER,
        max_compute_budget=10.0,
        max_val_evals=5,
    )
    with LabDaemon(tmp_lab_paths, sandbox=BwrapSandbox()) as daemon:
        stop_readers = threading.Event()
        errors: list[Exception] = []

        def _reader_loop() -> None:
            while not stop_readers.is_set():
                try:
                    daemon.verify_integrity()
                    daemon.grader._verify_policy_integrity()
                    daemon.build_meter_snapshot()
                except Exception as exc:
                    errors.append(exc)
                    return

        readers = [threading.Thread(target=_reader_loop, daemon=True) for _ in range(4)]
        for t in readers:
            t.start()

        client = LabControlClient(daemon.control_sock)
        try:
            for idx in range(15):
                resp = client.steer(
                    note=f"Stress top-up #{idx + 1}",
                    add_budget=1.0,
                    add_evals=1,
                )
                assert resp["ok"] is True, resp
        finally:
            stop_readers.set()
            for t in readers:
                t.join(timeout=3.0)

        assert errors == []
        assert daemon.policy.max_compute_budget == pytest.approx(25.0)
        assert daemon.policy.max_val_evals == 20
        _, integrity = verify_lab_integrity(tmp_lab_paths)
        assert integrity["policy_ok"] is True
        assert integrity["ledger_ok"] is True
        assert integrity["sanitized_ledger_ok"] is True
