"""Black-box E2E integration tests for Live Non-Blocking Steering Inbox (#5)."""

from __future__ import annotations

import json
import os
import stat
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from starlette.testclient import TestClient
from typer.testing import CliRunner

from weave.agents.base import (
    AgentCapabilities,
    AgentContext,
    EventCallback,
    SessionResult,
    emit_turn_event,
)
from weave.agents.prompt import format_meter_line
from weave.cli.app import app
from weave.cli.client import BrokerClient
from weave.cli.reporting import build_lab_status_payload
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
from weave.lab.db import BudgetExceededError, LabDB
from weave.lab.engine import CampaignEngine, LabDaemon
from weave.lab.grader import EvalLimitExceededError
from weave.lab.ledger import LedgerStore, verify_lab_integrity
from weave.lab.workspace import WorkspaceManager
from weave.paths import LabPaths
from weave.sandbox import BwrapSandbox
from weave.tasks.base import DatasetBundle
from weave.tasks.seq2function import TASK
from weave.types import (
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
from weave.web.server import create_web_app

RUNNER = CliRunner(env={"COLUMNS": "160"})

_PREDICT_PY = """from __future__ import annotations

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
    gc_weight = float(cfg.get("gc_weight", 2.0))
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


def _init_lab(
    paths: LabPaths,
    *,
    feedback_mode: FeedbackMode = FeedbackMode.FULL,
    isolation_tier: IsolationTier = IsolationTier.TIER_A_STRICT,
    exploration_mode: ExplorationMode = ExplorationMode.SINGLE,
    allowed_backends: list[str] | None = None,
    allowed_gpus: list[str] | None = None,
    max_compute_budget: float = 10.0,
    max_val_evals: int = 4,
    seed: int = 97,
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
        rc_consistency_enabled=False,
        exploration_mode=exploration_mode,
        portfolio_branches=2 if exploration_mode == ExplorationMode.PORTFOLIO else 1,
        max_parallel_branches=1,
        shared_eda_enabled=False,
    )
    paths.policy_path.write_text(policy.canonical_json() + "\n", encoding="utf-8")
    paths.policy_sha256_path.write_text(policy.canonical_sha256() + "\n", encoding="utf-8")

    rng = np.random.default_rng(seed)
    bases = np.array(["A", "C", "G", "T"])

    def _seqs(n: int) -> list[str]:
        return ["".join(bases[rng.integers(0, 4, size=36)].tolist()) for _ in range(n)]

    def _gc(s: str) -> float:
        return (s.count("G") + s.count("C")) / max(1, len(s))

    raw_dir = paths.lab_home / "raw_inputs"
    raw_dir.mkdir(parents=True, exist_ok=True)
    tr_seqs = _seqs(20)
    va_seqs = _seqs(20)
    tr_path = raw_dir / "train.parquet"
    va_path = raw_dir / "val.parquet"

    pd.DataFrame(
        {
            "row_id": [f"tr_{i}" for i in range(len(tr_seqs))],
            "sequence": tr_seqs,
            "feat_id": ["f0"] * len(tr_seqs),
            "chrom": ["chr1"] * len(tr_seqs),
            "target": [2.0 * _gc(s) - 0.5 for s in tr_seqs],
        }
    ).to_parquet(tr_path, index=False)
    pd.DataFrame(
        {
            "row_id": [f"va_{i}" for i in range(len(va_seqs))],
            "sequence": va_seqs,
            "feat_id": ["f1"] * len(va_seqs),
            "chrom": ["chr2"] * len(va_seqs),
            "target": [2.0 * _gc(s) - 0.5 + float(rng.normal(0.0, 0.02)) for s in va_seqs],
        }
    ).to_parquet(va_path, index=False)

    prepared = TASK.prepare_dataset(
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
            {"trivial": TASK.compute_trivial_floor(prepared, primary_metric=policy.primary_metric)}
        )
    finally:
        db.close()

    ws = WorkspaceManager(paths, lab_id=policy.lab_id)
    ws.init_greenfield({"predict.py": _PREDICT_PY, "requirements.txt": "numpy\npandas\n"})
    ckpt = paths.worktree_dir / "ckpt"
    ckpt.mkdir(parents=True, exist_ok=True)
    (ckpt / "checkpoint.json").write_text(json.dumps({"gc_weight": 2.0}), encoding="utf-8")
    return policy


@dataclass
class _MockRemoteConnector:
    backend_name: str = "colab"
    burn_rate: float = 1.0
    updated_ceilings: list[float] = field(default_factory=list)
    _handles: dict[str, WorkerHandle] = field(default_factory=dict)

    @property
    def name(self) -> str:
        return self.backend_name

    def update_budget_ceiling(self, max_budget: float) -> None:
        self.updated_ceilings.append(float(max_budget))

    def probe(self, spec: ResourceSpec) -> CapacityQuote:
        return CapacityQuote(
            backend=self.backend_name,
            available=True,
            gpu_shape=spec.gpu or "T4",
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
            backend=self.backend_name,
            worker_ref=f"{self.backend_name}:{lease_id}",
            gpu_shape=spec.gpu or "T4",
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
        return StageManifest(local_path=local_src, remote_path=remote_dst, sha256="0" * 64)

    def submit(self, handle: WorkerHandle, job: JobSpec) -> JobRef:
        return JobRef(
            job_id=job.job_id,
            lease_id=handle.lease_id,
            backend=self.backend_name,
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


@dataclass
class _StubAgent:
    name: str
    handler: Any
    isolation_tier: IsolationTier = IsolationTier.TIER_B_EXTERNAL_OAUTH
    calls: int = 0

    @property
    def capabilities(self) -> AgentCapabilities:
        return AgentCapabilities(
            editable_transcript=False,
            default_session_mode="episodic",
            isolation_tier=self.isolation_tier,
        )

    def run_session(
        self,
        ctx: AgentContext,
        on_event: EventCallback | None = None,
    ) -> SessionResult:
        self.calls += 1
        return self._handler(ctx, self.calls, on_event) if hasattr(self, "_handler") else (
            self.handler(ctx, self.calls, on_event)
        )

    def interrupt(self) -> None:
        return


def test_steering_inbox_zero_nagging_and_cli_web_note_flow(
    sandbox_tmp_dir: Path,
) -> None:
    weave_home = sandbox_tmp_dir / ".weave"
    paths = LabPaths.for_lab("steer-notes-e2e", weave_home=weave_home)
    _init_lab(
        paths,
        feedback_mode=FeedbackMode.LADDER,
        isolation_tier=IsolationTier.TIER_A_STRICT,
    )

    token = "steer-web-token"
    app_web = create_web_app(weave_home, token)

    with LabDaemon(paths, sandbox=BwrapSandbox()) as daemon, TestClient(app_web) as client:
        # 1. Zero automated nagging: 0 steering notes -> strictly 2 footer lines & no .md file
        snap0 = daemon.build_meter_snapshot()
        assert snap0.steering_note_count == 0
        assert snap0.steering_notes_path is None
        footer0 = format_meter_line(snap0)
        assert len(footer0.splitlines()) == 2
        assert "steering" not in footer0.lower()
        assert not (paths.records_dir / "steering_notes.md").exists()
        assert not (paths.sanitized_records_dir / "steering_notes.md").exists()

        # 2. Send first human note via CLI (`weave note`)
        cli_res = RUNNER.invoke(
            app,
            [
                "note",
                "Check feature-level residuals on chr2.",
                "--lab-id",
                paths.lab_home.name,
                "--labs-root",
                str(weave_home),
                "--author",
                "operator",
                "--json",
            ],
        )
        assert cli_res.exit_code == 0, cli_res.output
        cli_payload = json.loads(cli_res.output)
        assert cli_payload["ok"] is True
        assert cli_payload["note_recorded"] is True
        assert cli_payload["note_id"] == 1

        # 3. Verify weave web CSRF & validation before sending second note via web POST /steer
        assert client.get(f"/?token={token}").status_code == 200
        csrf_token = client.get("/api/session").json()["csrf_token"]

        # 403 without CSRF or with wrong CSRF
        assert (
            client.post(
                f"/api/labs/{paths.lab_home.name}/steer",
                json={"note": "No CSRF"},
            ).status_code
            == 403
        )
        assert (
            client.post(
                f"/api/labs/{paths.lab_home.name}/steer",
                headers={"X-Weave-CSRF": "wrong-csrf"},
                json={"note": "Wrong CSRF"},
            ).status_code
            == 403
        )

        # 400 on invalid / empty / non-monotonic inputs
        for bad_body in (
            {},
            {"note": "   "},
            {"add_budget": -5.0},
            {"max_compute_budget": 1.0},
            {"add_evals": 0},
            {"target_branch": "b1_unknown"},
        ):
            bad_resp = client.post(
                f"/api/labs/{paths.lab_home.name}/steer",
                headers={"X-Weave-CSRF": csrf_token},
                json=bad_body,
            )
            assert bad_resp.status_code == 400, (
                f"Expected 400 for {bad_body!r}, got {bad_resp.text}"
            )

        # 200 on valid web note
        ok_resp = client.post(
            f"/api/labs/{paths.lab_home.name}/steer",
            headers={"X-Weave-CSRF": csrf_token},
            json={"note": "Use cosine decay schedule.", "author": "reviewer"},
        )
        assert ok_resp.status_code == 200, ok_resp.text
        ok_data = ok_resp.json()
        assert ok_data["ok"] is True
        assert ok_data["note_id"] == 2

        # 4. Verify read-only steering_notes.md (`0o444`), [weave] footer notice, ledger & web GET
        ro_notes = paths.sanitized_records_dir / "steering_notes.md"
        assert ro_notes.is_file()
        assert stat.S_IMODE(os.lstat(ro_notes).st_mode) == 0o444
        md_text = ro_notes.read_text(encoding="utf-8")
        assert "Check feature-level residuals on chr2." in md_text
        assert "Use cosine decay schedule." in md_text

        snap2 = daemon.build_meter_snapshot()
        assert snap2.steering_note_count == 2
        assert snap2.steering_notes_path == "/lab/records/steering_notes.md"
        footer2 = format_meter_line(snap2)
        lines2 = footer2.splitlines()
        assert len(lines2) == 3
        assert lines2[2] == (
            "[weave] operator steering note(s): 2 "
            "(read-only: /lab/records/steering_notes.md)"
        )

        # Verify hash-chained ledger.jsonl AND sanitized_ledger.jsonl
        _, integrity = verify_lab_integrity(paths)
        assert integrity["policy_ok"] is True
        assert integrity["ledger_ok"] is True
        assert integrity["sanitized_ledger_ok"] is True
        raw_events = [
            e for e in daemon.ledger.read_entries() if e.payload.get("event") == "steering_note"
        ]
        san_events = [
            e
            for e in daemon.ledger.read_entries(paths.sanitized_ledger_path)
            if e.payload.get("event") == "steering_note"
        ]
        assert len(raw_events) == 2
        assert len(san_events) == 2

        # Verify GET /steering, /summary, /live, and host status payload
        st_get = client.get(f"/api/labs/{paths.lab_home.name}/steering").json()
        assert st_get["active"] is True
        assert len(st_get["notes"]) == 2
        assert [n["note_id"] for n in st_get["notes"]] == [1, 2]

        sum_data = client.get(f"/api/labs/{paths.lab_home.name}/summary").json()
        assert sum_data["steering_note_count"] == 2
        live_data = client.get(f"/api/labs/{paths.lab_home.name}/live").json()
        assert live_data["steering_note_count"] == 2

        host_status = build_lab_status_payload(paths)
        assert host_status["steering_note_count"] == 2

    # 5. Once daemon stops, POST /steer returns 409 (LabOfflineError)
    with TestClient(app_web) as client:
        assert client.get(f"/?token={token}").status_code == 200
        csrf_off = client.get("/api/session").json()["csrf_token"]
        off_resp = client.post(
            f"/api/labs/{paths.lab_home.name}/steer",
            headers={"X-Weave-CSRF": csrf_off},
            json={"note": "Daemon is offline"},
        )
        assert off_resp.status_code == 409


def test_steering_notes_injected_once_at_portfolio_coordinator_barrier(
    sandbox_tmp_dir: Path,
) -> None:
    weave_home = sandbox_tmp_dir / ".weave"
    paths = LabPaths.for_lab("steer-port-barrier", weave_home=weave_home)
    _init_lab(
        paths,
        exploration_mode=ExplorationMode.PORTFOLIO,
        max_compute_budget=30.0,
        max_val_evals=8,
    )

    coordinator_prompts: list[tuple[int, str]] = []
    sent_note_during_r1 = False

    def _coord_handler(
        ctx: AgentContext, call_num: int, on_event: EventCallback | None
    ) -> SessionResult:
        assert ctx.broker_sock is not None and ctx.broker_token is not None
        assert ctx.system_prompt_override is not None
        coordinator_prompts.append((call_num, ctx.system_prompt_override))
        client = BrokerClient(ctx.broker_sock, ctx.broker_token, timeout_s=30.0)
        emit_turn_event(
            on_event,
            event_type="assistant",
            ctx=ctx,
            isolation_tier=IsolationTier.TIER_B_EXTERNAL_OAUTH,
            turn_index=0,
            message=f"coord call {call_num}",
        )
        if call_num == 1:
            # Round 0: create 2 branches
            for bid, fam in (("b1_cnn", "cnn"), ("b2_unet", "unet")):
                client.call(
                    "portfolio",
                    {
                        "action": "create_branch",
                        "branch_id": bid,
                        "display_name": bid,
                        "architecture_family": fam,
                        "hypothesis": f"Try {fam}",
                        "budget_cap": 8.0,
                        "eval_cap": 1,
                    },
                )
        elif call_num == 2:
            # Round 1 barrier: allocate Round 2 for b1_cnn
            client.call(
                "portfolio",
                {
                    "action": "allocate_round",
                    "round_id": 2,
                    "branch_id": "b1_cnn",
                    "budget_cap": 8.0,
                    "eval_cap": 1,
                    "directives": "Follow operator guidance",
                },
            )
        else:
            # Round 2 barrier: stop
            client.call("decide", {"action": "stop", "rationale": "Barrier check complete"})
        return SessionResult(
            adapter_name="mock_coord",
            isolation_tier=IsolationTier.TIER_B_EXTERNAL_OAUTH,
            session_mode=ctx.session_mode,
            status="completed",
            turns=1,
            final_text=f"coord_{call_num}",
        )

    def _make_branch_adapter(branch_id: str) -> _StubAgent:
        def _handler(
            ctx: AgentContext, _call_num: int, _on_event: EventCallback | None
        ) -> SessionResult:
            nonlocal sent_note_during_r1
            assert ctx.broker_sock is not None and ctx.broker_token is not None
            round_id = int(ctx.lab_env["WEAVE_ROUND_ID"])
            client = BrokerClient(ctx.broker_sock, ctx.broker_token, timeout_s=30.0)
            ckpt = ctx.worktree_dir / "ckpt"
            ckpt.mkdir(parents=True, exist_ok=True)
            (ckpt / "checkpoint.json").write_text(json.dumps({"gc_weight": 2.0}), encoding="utf-8")
            ev = client.call("eval", {"backend": "local", "checkpoint": "ckpt"})
            client.call(
                "decide",
                {"action": "keep", "eval_id": int(ev["eval_id"]), "rationale": "keep"},
            )

            # Inject audited operator notes via `weave note` CLI before Round 1 barrier!
            if round_id == 1 and not sent_note_during_r1:
                sent_note_during_r1 = True
                res1 = RUNNER.invoke(
                    app,
                    [
                        "note",
                        "Prioritize b1_cnn and test residual depth.",
                        "--branch",
                        "b1_cnn",
                        "--lab-id",
                        paths.lab_home.name,
                        "--labs-root",
                        str(weave_home),
                    ],
                )
                assert res1.exit_code == 0, res1.output
                res2 = RUNNER.invoke(
                    app,
                    [
                        "note",
                        "Keep learning rate below 3e-4.",
                        "--lab-id",
                        paths.lab_home.name,
                        "--labs-root",
                        str(weave_home),
                    ],
                )
                assert res2.exit_code == 0, res2.output

            return SessionResult(
                adapter_name=f"mock_{branch_id}",
                isolation_tier=IsolationTier.TIER_B_EXTERNAL_OAUTH,
                session_mode=ctx.session_mode,
                status="completed",
                turns=1,
                final_text=f"{branch_id}_r{round_id}",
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
    assert len(coordinator_prompts) == 3

    _r0_call, prompt_r0 = coordinator_prompts[0]
    _r1_call, prompt_r1_barrier = coordinator_prompts[1]
    _r2_call, prompt_r2_barrier = coordinator_prompts[2]

    # Round 0 had no notes yet
    assert "Operator steering notes (audited):" not in prompt_r0

    # Round 1 barrier MUST receive both pending operator notes
    assert "Operator steering notes (audited):" in prompt_r1_barrier
    assert "Prioritize b1_cnn and test residual depth." in prompt_r1_barrier
    assert "branch=b1_cnn" in prompt_r1_barrier
    assert "Keep learning rate below 3e-4." in prompt_r1_barrier

    # Round 2 barrier MUST NOT re-inject already-injected notes
    assert "Operator steering notes (audited):" not in prompt_r2_barrier
    assert "Prioritize b1_cnn and test residual depth." not in prompt_r2_barrier

    # Verify DB & weave web GET /steering report injected_round == 1
    app_web = create_web_app(weave_home, "tok-barrier")
    with TestClient(app_web) as client:
        st = client.get(
            f"/api/labs/{paths.lab_home.name}/steering",
            headers={"Authorization": "Bearer tok-barrier"},
        ).json()
        assert len(st["notes"]) == 2
        assert all(n["injected_round"] == 1 for n in st["notes"])
        assert all(n["injected_at"] is not None for n in st["notes"])


def test_live_monotonic_topup_via_cli_and_web_unblocks_running_daemon(
    sandbox_tmp_dir: Path,
) -> None:
    weave_home = sandbox_tmp_dir / ".weave"
    paths = LabPaths.for_lab("steer-topup-e2e", weave_home=weave_home)
    _init_lab(
        paths,
        feedback_mode=FeedbackMode.FULL,
        allowed_backends=["local", "colab"],
        allowed_gpus=["T4"],
        max_compute_budget=1.0,
        max_val_evals=1,
    )
    remote_conn = _MockRemoteConnector("colab", burn_rate=1.0)
    colab_conn = ColabConnector(ColabConfig(max_ccu=1.0, reserve_ccu=0.0, colab_cmd="echo"))

    token = "topup-web-token"
    app_web = create_web_app(weave_home, token)

    with (
        LabDaemon(paths, connectors={"colab": remote_conn}, sandbox=BwrapSandbox()) as daemon,
        TestClient(app_web) as web_client,
    ):
        daemon._connectors["colab_real"] = colab_conn

        # 1. Exhaust eval ceiling (max_val_evals=1) and compute budget (1.0 ccu)
        r1 = daemon.handle_eval({"checkpoint": "ckpt", "backend": "local"})
        assert r1["eval_id"] == 1
        with pytest.raises(EvalLimitExceededError):
            daemon.handle_eval({"checkpoint": "ckpt", "backend": "local"})

        daemon.global_db.insert_lease(
            LeaseRecord(
                lease_id="lease-spent-e2e",
                lab_id=daemon.policy.lab_id,
                idempotency_key=f"{daemon.policy.lab_id}:colab:T4:spent",
                backend="colab",
                gpu_shape="T4",
                state=LeaseState.TERMINATED,
                estimated_cost=1.0,
                max_budget=1.0,
                burn_rate_per_hr=1.0,
            )
        )
        with pytest.raises(BudgetExceededError):
            daemon.handle_exec({"cmd": ["echo", "blocked"], "backend": "colab", "gpu": "T4"})
        with pytest.raises(BudgetExceededError):
            daemon.lease_manager.acquire_warm_worker(
                "colab",
                ResourceSpec(backend="colab", gpu="T4"),
            )

        # 2. Non-monotonic / decreasing / conflicting top-ups rejected via CLI and Web
        for bad_cli in (
            [
                "steer",
                "--max-compute-budget",
                "1.0",
                "--lab-id",
                paths.lab_home.name,
                "--labs-root",
                str(weave_home),
            ],
            [
                "steer",
                "--max-compute-budget",
                "0.5",
                "--lab-id",
                paths.lab_home.name,
                "--labs-root",
                str(weave_home),
            ],
            [
                "steer",
                "--max-val-evals",
                "1",
                "--lab-id",
                paths.lab_home.name,
                "--labs-root",
                str(weave_home),
            ],
            [
                "steer",
                "--add-budget",
                "1.0",
                "--max-compute-budget",
                "5.0",
                "--lab-id",
                paths.lab_home.name,
                "--labs-root",
                str(weave_home),
            ],
            [
                "steer",
                "--add-evals",
                "1",
                "--max-val-evals",
                "5",
                "--lab-id",
                paths.lab_home.name,
                "--labs-root",
                str(weave_home),
            ],
        ):
            bad_r = RUNNER.invoke(app, bad_cli)
            assert bad_r.exit_code != 0, f"Expected CLI failure for {bad_cli}: {bad_r.output}"

        assert web_client.get(f"/?token={token}").status_code == 200
        csrf_token = web_client.get("/api/session").json()["csrf_token"]
        for bad_web in (
            {"max_compute_budget": 1.0},
            {"max_compute_budget": 0.8},
            {"max_val_evals": 1},
            {"add_budget": 1.0, "max_compute_budget": 3.0},
            {"add_evals": 1, "max_val_evals": 3},
        ):
            w_bad = web_client.post(
                f"/api/labs/{paths.lab_home.name}/steer",
                headers={"X-Weave-CSRF": csrf_token},
                json=bad_web,
            )
            assert w_bad.status_code == 400, f"Expected 400 for {bad_web}: {w_bad.text}"

        # 3. Live monotonic top-up via CLI (`weave steer --add-budget ... --add-evals ...`)
        cli_ok = RUNNER.invoke(
            app,
            [
                "steer",
                "--note",
                "CLI top-up to continue search",
                "--add-budget",
                "3.0",
                "--add-evals",
                "2",
                "--reason",
                "cli monotonic top-up",
                "--lab-id",
                paths.lab_home.name,
                "--labs-root",
                str(weave_home),
                "--json",
            ],
        )
        assert cli_ok.exit_code == 0, cli_ok.output
        cli_data = json.loads(cli_ok.output)
        assert cli_data["ok"] is True
        assert cli_data["amended"] is True
        assert cli_data["old_max_compute_budget"] == pytest.approx(1.0)
        assert cli_data["new_max_compute_budget"] == pytest.approx(4.0)
        assert cli_data["old_max_val_evals"] == 1
        assert cli_data["new_max_val_evals"] == 3

        # Verify immediate live effect WITHOUT restarting LabDaemon
        assert daemon.policy.max_compute_budget == pytest.approx(4.0)
        assert daemon.policy.max_val_evals == 3
        assert daemon.lease_manager.max_budget == pytest.approx(4.0)
        assert daemon.grader.policy.max_compute_budget == pytest.approx(4.0)
        assert daemon.grader.policy.max_val_evals == 3
        assert remote_conn.updated_ceilings[-1] == pytest.approx(4.0)
        assert colab_conn.config.max_ccu == pytest.approx(4.0)

        # Unblocked eval + exec + warm worker acquisition on the SAME running daemon!
        r2 = daemon.handle_eval({"checkpoint": "ckpt", "backend": "local"})
        assert r2["eval_id"] == 2
        ex = daemon.handle_exec({"cmd": ["echo", "unblocked"], "backend": "colab", "gpu": "T4"})
        assert ex["state"] == JobState.SUCCEEDED.value
        handle = daemon.lease_manager.acquire_warm_worker(
            "colab",
            ResourceSpec(backend="colab", gpu="T4"),
        )
        assert handle.backend == "colab"
        daemon.lease_manager.terminate_lease(handle.lease_id)

        # 4. Second live monotonic top-up via weave web (`POST /steer` with max_compute_budget)
        web_ok = web_client.post(
            f"/api/labs/{paths.lab_home.name}/steer",
            headers={"X-Weave-CSRF": csrf_token},
            json={
                "note": "Web top-up for extra evals",
                "max_compute_budget": 8.0,
                "max_val_evals": 5,
                "reason": "web top-up",
            },
        )
        assert web_ok.status_code == 200, web_ok.text
        web_data = web_ok.json()
        assert web_data["amended"] is True
        assert web_data["new_max_compute_budget"] == pytest.approx(8.0)
        assert web_data["new_max_val_evals"] == 5

        assert daemon.policy.max_compute_budget == pytest.approx(8.0)
        assert daemon.policy.max_val_evals == 5
        assert daemon.lease_manager.max_budget == pytest.approx(8.0)
        assert daemon.grader.policy.max_compute_budget == pytest.approx(8.0)
        assert daemon.grader.policy.max_val_evals == 5
        assert remote_conn.updated_ceilings[-1] == pytest.approx(8.0)
        assert colab_conn.config.max_ccu == pytest.approx(8.0)

        # Verify policy.json + policy.sha256 + hash-chained ledger.jsonl recorded budget_amended
        verified_policy = daemon.verify_integrity()
        assert verified_policy.max_compute_budget == pytest.approx(8.0)
        assert verified_policy.max_val_evals == 5
        _, integrity = verify_lab_integrity(paths)
        assert integrity["policy_ok"] is True
        assert integrity["ledger_ok"] is True

        amend_events = [
            e
            for e in daemon.ledger.read_entries()
            if e.kind == "event" and e.payload.get("event") == "budget_amended"
        ]
        assert len(amend_events) == 2
        assert amend_events[0].payload["new_max_compute_budget"] == pytest.approx(4.0)
        assert amend_events[1].payload["new_max_compute_budget"] == pytest.approx(8.0)

        # GET /steering reflects updated ceilings and both notes
        st = web_client.get(f"/api/labs/{paths.lab_home.name}/steering").json()
        assert st["max_compute_budget"] == pytest.approx(8.0)
        assert st["max_val_evals"] == 5
        assert len(st["notes"]) == 2
