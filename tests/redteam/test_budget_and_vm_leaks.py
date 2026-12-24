"""Red-team tests for SIGINT VM leaks, budget fail-closed gates, and preemption mirror safety."""

from __future__ import annotations

import json
import subprocess
import sys
import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from weave.agents.base import (
    AgentCapabilities,
    AgentContext,
    EventCallback,
    SessionResult,
)
from weave.agents.freehand_api import FreehandApiAdapter
from weave.agents.providers import ProviderResponse, ToolDefinition, UsageTokens
from weave.cli.client import BrokerClient, BrokerClientError
from weave.connectors.base import (
    CapacityQuote,
    ConnectorCancelledError,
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
from weave.lab.db import BudgetExceededError, GlobalLeaseDB, LabDB
from weave.lab.engine import CampaignEngine, LabDaemon
from weave.lab.grader import BlindedGrader, EvalLimitExceededError, EvalRequest
from weave.lab.leases import LeaseManager
from weave.lab.ledger import LedgerStore
from weave.lab.workspace import WorkspaceManager
from weave.paths import LabPaths, hash_directory_tree
from weave.sandbox import BwrapSandbox
from weave.tasks.base import DatasetBundle, PreparedSplitFiles
from weave.tasks.seq2function import TASK
from weave.types import (
    CampaignPolicy,
    CheckpointMirrorRecord,
    EvalIsolationMode,
    EvalReceipt,
    FeedbackMode,
    IsolationTier,
    LeaseRecord,
    LeaseState,
    ResourceSpec,
)

_REAL_POPEN = subprocess.Popen


class _FakeCompletedPopen:
    """Minimal fake `subprocess.Popen` for synchronous mocked CLI responses."""

    _next_pid = 850_000

    def __init__(
        self,
        argv: Sequence[str],
        *,
        returncode: int = 0,
        stdout: bytes = b"",
        stderr: bytes = b"",
    ) -> None:
        _FakeCompletedPopen._next_pid += 1
        self.pid = _FakeCompletedPopen._next_pid
        self.argv = list(argv)
        self.returncode: int | None = None
        self._final_rc = returncode
        self._stdout = stdout
        self._stderr = stderr

    def poll(self) -> int | None:
        return self.returncode

    def wait(self, timeout: float | None = None) -> int:
        self.returncode = self._final_rc
        return self._final_rc

    def communicate(
        self, input: bytes | None = None, timeout: float | None = None
    ) -> tuple[bytes, bytes]:
        self.returncode = self._final_rc
        return self._stdout, self._stderr

    def send_signal(self, sig: int) -> None:
        self.returncode = -int(sig)


class _InterruptingPopenWrapper:
    """Wraps a real child `Popen` and raises `KeyboardInterrupt` once `communicate()` is entered."""

    def __init__(self, real_proc: subprocess.Popen[bytes]) -> None:
        self._real = real_proc
        self.pid = real_proc.pid

    @property
    def returncode(self) -> int | None:
        return self._real.returncode

    def poll(self) -> int | None:
        return self._real.poll()

    def wait(self, timeout: float | None = None) -> int:
        return self._real.wait(timeout=timeout)

    def communicate(
        self, input: bytes | None = None, timeout: float | None = None
    ) -> tuple[bytes, bytes]:
        raise KeyboardInterrupt("Simulated SIGINT mid-colab-new")


def _parse_subcmd(argv: list[str], marker: str) -> tuple[str, list[str]]:
    idx = next(i for i, tok in enumerate(argv) if tok == marker or tok.endswith(marker))
    rest = argv[idx + 1 :]
    i = 0
    while i < len(rest):
        tok = rest[i]
        if tok.startswith("--"):
            if "=" not in tok and i + 1 < len(rest) and not rest[i + 1].startswith("-"):
                i += 2
                continue
            i += 1
            continue
        return tok, rest[i + 1 :]
    raise AssertionError(f"Missing subcommand in {argv}")


def _opt_val(args: list[str], *flags: str) -> str | None:
    for i, tok in enumerate(args):
        if tok in flags and i + 1 < len(args):
            return args[i + 1]
        for flag in flags:
            if tok.startswith(flag + "="):
                return tok.split("=", 1)[1]
    return None


def _pos_args(args: list[str], value_flags: set[str]) -> list[str]:
    out: list[str] = []
    i = 0
    while i < len(args):
        tok = args[i]
        if tok in value_flags:
            i += 2
            continue
        if tok.startswith("-"):
            i += 1
            continue
        out.append(tok)
        i += 1
    return out


def test_redteam_sigint_during_colab_provisioning_terminates_pending_vm_with_zero_leak(
    sandbox_tmp_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Interrupting mid-`colab new` (`request_stop` or `KeyboardInterrupt`) leaks zero VMs."""
    budget_script = sandbox_tmp_dir / "colab_budget.py"
    budget_script.write_text("# stub budget script\n", encoding="utf-8")

    # ---- Scenario 1: Concurrent `request_stop()` (SIGINT handler) during live `colab new` ----
    stop_calls: list[str] = []
    log_stop_calls: list[str] = []
    real_children_1: list[subprocess.Popen[bytes]] = []
    new_started = threading.Event()

    def _popen_scenario_1(argv: Sequence[str], **_kwargs: Any) -> Any:
        argv_list = list(argv)
        if any("colab_budget.py" in tok for tok in argv_list):
            subcmd, subargs = _parse_subcmd(argv_list, "colab_budget.py")
            if subcmd == "status":
                payload: dict[str, Any] = {
                    "live": {"balance_cu": 100.0, "rate_cu_hr": 1.13},
                    "plan": {"reserve_ccu": 10.0},
                    "sessions": {"orphan_count": 0},
                    "estimated_hours_by_profile": [{"profile": "T4", "rate_cu_hr": 1.13}],
                }
            elif subcmd == "log-start":
                payload = {"event": "pre_flight", "balance_cu": 100.0}
            elif subcmd == "log-stop":
                sess = _opt_val(subargs, "--session")
                if sess:
                    log_stop_calls.append(sess)
                payload = {"event": "post_flight", "balance_cu": 100.0}
            else:
                payload = {"ok": True}
            return _FakeCompletedPopen(argv_list, stdout=(json.dumps(payload) + "\n").encode())

        subcmd, subargs = _parse_subcmd(argv_list, "colab")
        sess = _opt_val(subargs, "-s", "--session")
        if subcmd == "new":
            proc = _REAL_POPEN(
                [sys.executable, "-c", "import time; time.sleep(30)"],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                start_new_session=True,
            )
            real_children_1.append(proc)
            new_started.set()
            return proc
        if subcmd == "stop":
            assert sess is not None
            stop_calls.append(sess)
            return _FakeCompletedPopen(argv_list, stdout=b"Stopped\n")
        return _FakeCompletedPopen(argv_list, stdout=b"OK\n")

    global_db_1 = GlobalLeaseDB(sandbox_tmp_dir / "global_1.db")
    connector_1 = ColabConnector(
        ColabConfig(
            colab_cmd="colab",
            budget_script=budget_script,
            staging_root=sandbox_tmp_dir / "stage_1",
        )
    )
    monkeypatch.setattr("weave.connectors.base.subprocess.Popen", _popen_scenario_1)

    lm_1 = LeaseManager(
        global_db_1,
        "lab-sigint-1",
        {"colab": connector_1},
        max_budget=50.0,
        reserve_budget=10.0,
        auto_start_reaper=False,
    )
    exc_box: list[BaseException] = []

    def _provision_worker() -> None:
        try:
            lm_1.acquire_warm_worker("colab", ResourceSpec(backend="colab", gpu="T4"))
        except BaseException as exc:
            exc_box.append(exc)

    try:
        t = threading.Thread(target=_provision_worker, daemon=True)
        t.start()
        assert new_started.wait(timeout=5.0), "colab new subprocess did not start"

        # Confirm write-ahead PROVISIONING row already exists BEFORE interrupt!
        live_during = global_db_1.list_live_leases(lab_id="lab-sigint-1")
        assert len(live_during) == 1
        assert live_during[0].state == LeaseState.PROVISIONING
        pending_lease_id = live_during[0].lease_id

        # Deliver stop signal mid-provisioning.
        connector_1.request_stop(grace_s=1.0)
        t.join(timeout=10.0)
        assert not t.is_alive()

        assert len(exc_box) == 1
        assert isinstance(exc_box[0], ConnectorCancelledError)
        assert len(real_children_1) == 1
        assert real_children_1[0].poll() is not None, "colab new child process leaked!"
        assert len(stop_calls) >= 1, "Pending Colab VM was not stopped!"
        assert len(log_stop_calls) >= 1, "colab_budget log-stop was not recorded!"
        assert global_db_1.list_live_leases() == [], "Leaked live/provisioning lease in DB!"
        final_lease_1 = global_db_1.get_lease(pending_lease_id)
        assert final_lease_1 is not None
        assert final_lease_1.state == LeaseState.FAILED
        assert final_lease_1.terminated_at is not None
        assert connector_1.list_leases() == []
    finally:
        for p in real_children_1:
            if p.poll() is None:
                p.kill()
                p.wait(timeout=2.0)
        lm_1.release_lab_leases()
        global_db_1.close()

    # ---- Scenario 2: Direct KeyboardInterrupt during `colab new` communicate() ----
    stop_calls_2: list[str] = []
    real_children_2: list[subprocess.Popen[bytes]] = []

    def _popen_scenario_2(argv: Sequence[str], **_kwargs: Any) -> Any:
        argv_list = list(argv)
        if any("colab_budget.py" in tok for tok in argv_list):
            subcmd, _subargs = _parse_subcmd(argv_list, "colab_budget.py")
            if subcmd == "status":
                payload = {
                    "live": {"balance_cu": 100.0, "rate_cu_hr": 1.13},
                    "plan": {"reserve_ccu": 10.0},
                    "sessions": {"orphan_count": 0},
                    "estimated_hours_by_profile": [{"profile": "T4", "rate_cu_hr": 1.13}],
                }
            else:
                payload = {"balance_cu": 100.0}
            return _FakeCompletedPopen(argv_list, stdout=(json.dumps(payload) + "\n").encode())

        subcmd, subargs = _parse_subcmd(argv_list, "colab")
        sess = _opt_val(subargs, "-s", "--session")
        if subcmd == "new":
            real_proc = _REAL_POPEN(
                [sys.executable, "-c", "import time; time.sleep(30)"],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                start_new_session=True,
            )
            real_children_2.append(real_proc)
            return _InterruptingPopenWrapper(real_proc)
        if subcmd == "stop":
            assert sess is not None
            stop_calls_2.append(sess)
            return _FakeCompletedPopen(argv_list, stdout=b"Stopped\n")
        return _FakeCompletedPopen(argv_list, stdout=b"OK\n")

    global_db_2 = GlobalLeaseDB(sandbox_tmp_dir / "global_2.db")
    connector_2 = ColabConnector(
        ColabConfig(
            colab_cmd="colab",
            budget_script=budget_script,
            staging_root=sandbox_tmp_dir / "stage_2",
        )
    )
    monkeypatch.setattr("weave.connectors.base.subprocess.Popen", _popen_scenario_2)
    lm_2 = LeaseManager(
        global_db_2,
        "lab-sigint-2",
        {"colab": connector_2},
        max_budget=50.0,
        reserve_budget=10.0,
        auto_start_reaper=False,
    )
    try:
        with pytest.raises(KeyboardInterrupt):
            lm_2.acquire_warm_worker("colab", ResourceSpec(backend="colab", gpu="T4"))

        assert len(real_children_2) == 1
        # Confirm our BaseException guard killed the real child process rather than orphaning it!
        assert real_children_2[0].poll() is not None, (
            "Orphaned colab new subprocess left alive after KeyboardInterrupt!"
        )
        assert len(stop_calls_2) >= 1, "Pending Colab VM was not terminated on KeyboardInterrupt!"
        assert global_db_2.list_live_leases() == []
        all_leases_2 = global_db_2.list_leases(lab_id="lab-sigint-2")
        assert len(all_leases_2) == 1
        assert all_leases_2[0].state == LeaseState.FAILED
        assert all_leases_2[0].terminated_at is not None
        assert connector_2.list_leases() == []
    finally:
        for p in real_children_2:
            if p.poll() is None:
                p.kill()
                p.wait(timeout=2.0)
        lm_2.release_lab_leases()
        global_db_2.close()


@dataclass
class _CountingRemoteConnector:
    available_budget: float = 100.0
    burn_rate: float = 1.13
    probe_calls: int = 0
    provision_calls: int = 0

    @property
    def name(self) -> str:
        return "colab"

    def probe(self, spec: ResourceSpec) -> CapacityQuote:
        self.probe_calls += 1
        return CapacityQuote(
            backend="colab",
            available=True,
            gpu_shape=spec.gpu or "T4",
            estimated_burn_rate_per_hr=self.burn_rate,
            available_budget=self.available_budget,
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
        self.provision_calls += 1
        raise AssertionError("connector.provision() MUST NOT be called when budget is exhausted!")

    def stage_in(
        self,
        handle: WorkerHandle,
        local_src: Path,
        remote_dst: str,
        *,
        cache_sha256: str | None = None,
        exclude_dirs: frozenset[str] = frozenset(),
    ) -> StageManifest:
        raise AssertionError("stage_in should not be called")

    def submit(self, handle: WorkerHandle, job: JobSpec) -> JobRef:
        raise AssertionError("submit should not be called")

    def poll(self, ref: JobRef) -> JobStatus:
        raise AssertionError("poll should not be called")

    def tail_logs(
        self, ref: JobRef, *, offset: int = 0, max_bytes: int = 65536
    ) -> tuple[bytes, int]:
        return b"", offset

    def stage_out(
        self, handle: WorkerHandle, remote_src: str, local_dst: Path
    ) -> VerifiedManifest:
        raise AssertionError("stage_out should not be called")

    def heartbeat(self, handle: WorkerHandle) -> HeartbeatStatus:
        return HeartbeatStatus(lease_id=handle.lease_id, alive=False)

    def terminate(self, handle: WorkerHandle) -> None:
        return None

    def list_leases(self) -> list[WorkerHandle]:
        return []


class _CountingLLMProvider:
    """Spy `LLMProvider` that fails immediately if any turn is ever dispatched."""

    provider_name = "openai"
    model = "redteam-spy"

    def __init__(self) -> None:
        self.turn_calls = 0

    def complete_with_trace(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        system_prompt: str,
        tools: Sequence[ToolDefinition],
    ) -> tuple[ProviderResponse, dict[str, Any], dict[str, Any]]:
        self.turn_calls += 1
        return (
            ProviderResponse(
                assistant_blocks=[{"type": "text", "text": "unexpected turn"}],
                tool_calls=[],
                usage_tokens=UsageTokens(input_tokens=1, output_tokens=1),
                cost_usd=0.0,
            ),
            {},
            {},
        )


@dataclass
class _CountingEpisodicAdapter:
    turn_calls: int = 0

    @property
    def name(self) -> str:
        return "counting-episodic"

    @property
    def capabilities(self) -> AgentCapabilities:
        return AgentCapabilities(
            editable_transcript=False,
            default_session_mode="episodic",
            isolation_tier=IsolationTier.TIER_A_STRICT,
        )

    def run_session(
        self,
        ctx: AgentContext,
        on_event: EventCallback | None = None,
    ) -> SessionResult:
        self.turn_calls += 1
        return SessionResult(
            adapter_name=self.name,
            isolation_tier=IsolationTier.TIER_A_STRICT,
            session_mode=ctx.session_mode,
            status="completed",
            turns=1,
        )

    def interrupt(self) -> None:
        return None


def _init_minimal_budget_lab(
    paths: LabPaths,
    *,
    policy_overrides: dict[str, Any],
) -> tuple[CampaignPolicy, PreparedSplitFiles]:
    paths.ensure_dirs(create_worktree=False)
    policy_kwargs: dict[str, Any] = {
        "lab_id": paths.lab_home.name,
        "task_name": "seq2function",
        "primary_metric": "fragment_all.pearson_r",
        "higher_is_better": True,
        "allowed_backends": ["local", "colab"],
        "allowed_gpus": ["T4"],
        "max_compute_budget": 10.0,
        "reserve_budget": 3.0,
        "max_val_evals": 5,
        "feedback_mode": FeedbackMode.FULL,
        "eval_isolation_mode": EvalIsolationMode.STRICT_BLIND,
        "rc_consistency_enabled": False,
    }
    policy_kwargs.update(policy_overrides)
    policy = CampaignPolicy(**policy_kwargs)
    paths.policy_path.write_text(policy.canonical_json() + "\n", encoding="utf-8")
    paths.policy_sha256_path.write_text(policy.canonical_sha256() + "\n", encoding="utf-8")

    rng = np.random.default_rng(55)
    bases = np.array(["A", "C", "G", "T"])
    tr_seqs = ["".join(bases[rng.integers(0, 4, size=36)].tolist()) for _ in range(20)]
    va_seqs = ["".join(bases[rng.integers(0, 4, size=36)].tolist()) for _ in range(16)]
    raw_dir = paths.lab_home / "raw_inputs"
    raw_dir.mkdir(parents=True, exist_ok=True)
    tr_path = raw_dir / "train.parquet"
    va_path = raw_dir / "val.parquet"
    pd.DataFrame(
        {
            "row_id": [f"tr_{i}" for i in range(len(tr_seqs))],
            "sequence": tr_seqs,
            "feat_id": [f"tf_{i // 2}" for i in range(len(tr_seqs))],
            "chrom": ["chr1"] * len(tr_seqs),
            "target": [float(i % 4) for i in range(len(tr_seqs))],
        }
    ).to_parquet(tr_path, index=False)
    pd.DataFrame(
        {
            "row_id": [f"va_{i}" for i in range(len(va_seqs))],
            "sequence": va_seqs,
            "feat_id": [f"vf_{i // 2}" for i in range(len(va_seqs))],
            "chrom": ["chr2"] * len(va_seqs),
            "target": [float(i % 4) for i in range(len(va_seqs))],
        }
    ).to_parquet(va_path, index=False)

    prepared = TASK.prepare_dataset(
        DatasetBundle(train_path=tr_path, val_path=va_path),
        public_dir=paths.lab_home / "public",
        sealed_dir=paths.sealed_dir,
        seed=55,
    )
    db = LabDB(paths.db_path)
    try:
        db.set_meta("prepared_splits", prepared.model_dump(mode="json"))
    finally:
        db.close()

    ws = WorkspaceManager(paths, lab_id=policy.lab_id)
    ws.init_greenfield({"predict.py": "raise SystemExit(1)\n"})
    ckpt = paths.worktree_dir / "checkpoints" / "m1"
    ckpt.mkdir(parents=True, exist_ok=True)
    (ckpt / "checkpoint.json").write_text("{}", encoding="utf-8")
    return policy, prepared


def test_redteam_budget_overshoot_blocked_before_turn_and_before_provision(
    tmp_lab_paths: LabPaths,
) -> None:
    """Per-lab compute budget, account reserve floor, and `max_val_evals` block BEFORE provision."""
    weave_home = tmp_lab_paths.lab_home.parent.parent

    # ---- Gate A: Per-lab spend exhausts exact max_compute_budget (7.0); reserve_budget=50.0
    # is strictly the external account balance floor (balance=100.0 > 50.0).
    # Spend from a DIFFERENT lab (`other-lab`) must NEVER eat into this lab's cap. ----
    policy_a, _ = _init_minimal_budget_lab(
        tmp_lab_paths,
        policy_overrides={
            "max_compute_budget": 7.0,
            "reserve_budget": 50.0,
            "max_val_evals": 10,
        },
    )
    gdb = GlobalLeaseDB(tmp_lab_paths.global_leases_db)
    try:
        # Another finished lab already spent 7.0 CCU in the shared global_leases.db.
        gdb.insert_lease(
            LeaseRecord(
                lease_id="other-lab-spent",
                lab_id="other-lab",
                idempotency_key="other-lab-spent-1",
                backend="colab",
                gpu_shape="T4",
                state=LeaseState.TERMINATED,
                max_budget=7.0,
                estimated_cost=7.0,
                terminated_at=datetime.now(UTC),
            )
        )
    finally:
        gdb.close()

    # Verify other-lab's 7.0 CCU does NOT exhaust this lab's 7.0 CCU budget.
    probe_conn = _CountingRemoteConnector(available_budget=100.0, burn_rate=1.13)
    with LabDaemon(
        tmp_lab_paths,
        connectors={"colab": probe_conn},
        sandbox=BwrapSandbox(use_cgroups=False),
        n_bootstrap_resamples=20,
    ) as check_daemon:
        assert check_daemon.is_compute_budget_exhausted() is False
        assert check_daemon.is_compute_budget_exhausted(backend="colab", gpu="T4") is False

    # Now exhaust THIS lab's own 7.0 CCU budget.
    gdb = GlobalLeaseDB(tmp_lab_paths.global_leases_db)
    try:
        gdb.insert_lease(
            LeaseRecord(
                lease_id="this-lab-spent",
                lab_id=policy_a.lab_id,
                idempotency_key="this-lab-spent-1",
                backend="colab",
                gpu_shape="T4",
                state=LeaseState.TERMINATED,
                max_budget=7.0,
                estimated_cost=7.0,
                terminated_at=datetime.now(UTC),
            )
        )
    finally:
        gdb.close()

    spy_conn_a = _CountingRemoteConnector(available_budget=100.0, burn_rate=1.13)
    spy_llm_a = _CountingLLMProvider()
    spy_ep_a = _CountingEpisodicAdapter()

    with LabDaemon(
        tmp_lab_paths,
        connectors={"colab": spy_conn_a},
        sandbox=BwrapSandbox(use_cgroups=False),
        n_bootstrap_resamples=20,
    ) as daemon:
        engine = CampaignEngine(
            daemon,
            adapters={
                "freehand_api": FreehandApiAdapter(),
                "counting-episodic": spy_ep_a,
            },
        )
        # 1. Continuous FreehandApiAdapter blocked BEFORE turn 0 (`turn_calls == 0`).
        sum_cont = engine.run_research(
            "freehand_api", session_mode="continuous", llm_client=spy_llm_a
        )
        assert sum_cont.stop_reason == "max_compute_budget"
        assert sum_cont.episodes_run == 0
        assert spy_llm_a.turn_calls == 0

        # 2. Episodic adapter blocked BEFORE episode 1 (`turn_calls == 0`).
        sum_ep = engine.run_research("counting-episodic", session_mode="episodic", max_episodes=3)
        assert sum_ep.stop_reason == "max_compute_budget"
        assert sum_ep.episodes_run == 0
        assert spy_ep_a.turn_calls == 0

        # 3. Direct LeaseManager, broker exec, and broker eval fail BEFORE provision().
        with pytest.raises(BudgetExceededError):
            daemon.lease_manager.acquire_warm_worker(
                "colab", ResourceSpec(backend="colab", gpu="T4")
            )
        client = BrokerClient(daemon.broker_sock, daemon.broker_token)
        with pytest.raises(BrokerClientError, match=r"budget|exhausted"):
            client.call("exec", {"cmd": ["echo", "hi"], "backend": "colab", "gpu": "T4"})
        with pytest.raises(BrokerClientError, match=r"budget|exhausted"):
            client.call(
                "eval", {"checkpoint": "checkpoints/m1", "backend": "colab", "gpu": "T4"}
            )
        assert spy_conn_a.provision_calls == 0

    # ---- Gate B: Account balance <= reserve_budget blocks provision() and separate eval VM ----
    reserve_paths = LabPaths.for_lab("reserve-lab", weave_home=weave_home)
    # Isolate global_leases.db so cross-lab spend is 0.0 and reserve_budget is the binding gate.
    reserve_paths = LabPaths(
        reserve_paths.lab_home,
        weave_home=weave_home,
        global_leases_db=reserve_paths.lab_home / "isolated_global_leases.db",
    )
    policy_b, prepared_b = _init_minimal_budget_lab(
        reserve_paths,
        policy_overrides={
            "max_compute_budget": 20.0,
            "reserve_budget": 50.0,
            "max_val_evals": 10,
        },
    )
    spy_conn_b = _CountingRemoteConnector(available_budget=45.0, burn_rate=1.13)
    db_b = LabDB(reserve_paths.db_path)
    gdb_b = GlobalLeaseDB(reserve_paths.global_leases_db)
    ledger_b = LedgerStore(reserve_paths, db_b, policy_b.feedback_mode)
    ws_b = WorkspaceManager(reserve_paths, lab_id=policy_b.lab_id, db=db_b)
    lm_b = LeaseManager(
        gdb_b,
        policy_b.lab_id,
        {"colab": spy_conn_b},
        max_budget=policy_b.max_compute_budget,
        reserve_budget=policy_b.reserve_budget,
        auto_start_reaper=False,
    )
    grader_b = BlindedGrader(
        reserve_paths,
        policy_b,
        TASK,
        BwrapSandbox(use_cgroups=False),
        ws_b,
        ledger_b,
        lm_b,
        prepared_splits=prepared_b,
        n_bootstrap_resamples=20,
    )
    try:
        with pytest.raises(BudgetExceededError, match="reserve"):
            lm_b.acquire_warm_worker("colab", ResourceSpec(backend="colab", gpu="T4"))
        with pytest.raises(BudgetExceededError, match="reserve"):
            grader_b.run_val_eval(
                EvalRequest(
                    phase="research",
                    checkpoint="checkpoints/m1",
                    backend="colab",
                    gpu="T4",
                    separate_eval_vm=True,
                )
            )
        assert spy_conn_b.provision_calls == 0
    finally:
        lm_b.release_lab_leases()
        db_b.close()
        gdb_b.close()

    # ---- Gate C: `max_val_evals` ceiling blocks turns AND grading BEFORE provision/Zone 3 ----
    eval_cap_paths = LabPaths.for_lab("eval-cap-lab", weave_home=weave_home)
    eval_cap_paths = LabPaths(
        eval_cap_paths.lab_home,
        weave_home=weave_home,
        global_leases_db=eval_cap_paths.lab_home / "isolated_global_leases.db",
    )
    policy_c, _prepared_c = _init_minimal_budget_lab(
        eval_cap_paths,
        policy_overrides={
            "max_compute_budget": 50.0,
            "reserve_budget": 5.0,
            "max_val_evals": 1,
        },
    )
    db_c = LabDB(eval_cap_paths.db_path)
    try:
        ledger_c = LedgerStore(eval_cap_paths, db_c, policy_c.feedback_mode)
        ledger_c.append_eval(
            EvalReceipt(
                eval_id=1,
                lab_id=policy_c.lab_id,
                phase="research",
                primary_metric=policy_c.primary_metric,
                primary_score=0.75,
            )
        )
    finally:
        db_c.close()

    spy_conn_c = _CountingRemoteConnector(available_budget=100.0, burn_rate=1.13)
    spy_llm_c = _CountingLLMProvider()
    spy_ep_c = _CountingEpisodicAdapter()

    with LabDaemon(
        eval_cap_paths,
        connectors={"colab": spy_conn_c},
        sandbox=BwrapSandbox(use_cgroups=False),
        n_bootstrap_resamples=20,
    ) as daemon_c:
        engine_c = CampaignEngine(
            daemon_c,
            adapters={
                "freehand_api": FreehandApiAdapter(),
                "counting-episodic": spy_ep_c,
            },
        )
        s_cont = engine_c.run_research(
            "freehand_api", session_mode="continuous", llm_client=spy_llm_c
        )
        assert s_cont.stop_reason == "max_val_evals"
        assert s_cont.episodes_run == 0
        assert spy_llm_c.turn_calls == 0

        s_ep = engine_c.run_research("counting-episodic", session_mode="episodic", max_episodes=2)
        assert s_ep.stop_reason == "max_val_evals"
        assert s_ep.episodes_run == 0
        assert spy_ep_c.turn_calls == 0

        with pytest.raises(EvalLimitExceededError):
            daemon_c.grader.run_val_eval(
                EvalRequest(
                    phase="research",
                    checkpoint="checkpoints/m1",
                    backend="colab",
                    gpu="T4",
                )
            )
        assert spy_conn_c.provision_calls == 0


class _PreemptionColabHarness:
    """Stateful Colab CLI simulator testing mirror #1, corrupt/preempted #2, and auto-resume."""

    def __init__(self, root: Path, *, epoch1_bytes: bytes, epoch2_bytes: bytes) -> None:
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)
        self.epoch1_bytes = epoch1_bytes
        self.epoch2_bytes = epoch2_bytes
        self.vms: dict[str, dict[str, Any]] = {}
        self.vm_order: list[str] = []
        self.corrupt_next_download = False
        self.preempt_vm0_after_corrupt_sync = False
        self.corrupt_sync_triggered = threading.Event()
        self.vm0_preempted = threading.Event()
        self.resumed_job_verified_snapshot1 = False
        self._lock = threading.Lock()

    def _map_remote(self, session: str, remote_path: str) -> Path:
        vm_root: Path = self.vms[session]["root"]
        if remote_path.startswith(str(vm_root)):
            return Path(remote_path)
        return vm_root / remote_path.lstrip("/")

    def popen(self, argv: Sequence[str], **kwargs: Any) -> Any:
        argv_list = list(argv)
        env = kwargs.get("env")
        if any("colab_budget.py" in tok for tok in argv_list):
            b_subcmd, _b_args = _parse_subcmd(argv_list, "colab_budget.py")
            if b_subcmd == "status":
                b_payload: dict[str, Any] = {
                    "live": {"balance_cu": 100.0, "rate_cu_hr": 1.13},
                    "plan": {"reserve_ccu": 10.0},
                    "sessions": {"orphan_count": 0},
                    "estimated_hours_by_profile": [{"profile": "T4", "rate_cu_hr": 1.13}],
                }
            else:
                b_payload = {"balance_cu": 100.0, "ok": True}
            return _FakeCompletedPopen(
                argv_list, stdout=(json.dumps(b_payload) + "\n").encode("utf-8")
            )

        subcmd, subargs = _parse_subcmd(argv_list, "colab")
        session = _opt_val(subargs, "-s", "--session")

        if subcmd == "new":
            assert session is not None
            vm_root = self.root / f"vm_{session}"
            (vm_root / "content" / "weave").mkdir(parents=True, exist_ok=True)
            with self._lock:
                self.vms[session] = {"root": vm_root, "alive": True}
                self.vm_order.append(session)
            return _FakeCompletedPopen(argv_list, stdout=f"Created {session}\n".encode())

        if subcmd == "stop":
            assert session is not None
            with self._lock:
                if session in self.vms:
                    self.vms[session]["alive"] = False
            return _FakeCompletedPopen(argv_list, stdout=b"Stopped\n")

        if subcmd == "sessions":
            with self._lock:
                lines = [
                    f"{name} | m-s-{i} | T4 | RUNNING"
                    for i, (name, vm) in enumerate(self.vms.items())
                    if vm["alive"]
                ]
            return _FakeCompletedPopen(
                argv_list,
                stdout=(("\n".join(lines) + "\n") if lines else "No active sessions.\n").encode(),
            )

        if subcmd == "upload":
            assert session is not None
            with self._lock:
                vm = self.vms.get(session)
                if vm is None or not vm["alive"]:
                    return _FakeCompletedPopen(
                        argv_list, returncode=1, stderr=b"HTTP 410: Session not found\n"
                    )
            pos = _pos_args(subargs, {"-s", "--session"})
            local_src, remote_dst = Path(pos[0]), pos[1]
            dst = self._map_remote(session, remote_dst)
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(local_src.read_bytes())
            return _FakeCompletedPopen(argv_list, stdout=b"Uploaded\n")

        if subcmd == "download":
            assert session is not None
            with self._lock:
                vm = self.vms.get(session)
                if vm is None or not vm["alive"]:
                    return _FakeCompletedPopen(
                        argv_list, returncode=1, stderr=b"HTTP 410: runtime terminated\n"
                    )
                should_corrupt = (
                    self.corrupt_next_download
                    and self.vm_order
                    and session == self.vm_order[0]
                    and "chunk_" in str(subargs)
                )
            pos = _pos_args(subargs, {"-s", "--session"})
            remote_src, local_dst = pos[0], Path(pos[1])
            if should_corrupt:
                # Simulate mid-transfer corruption + abrupt VM preemption during snapshot #2 sync!
                local_dst.parent.mkdir(parents=True, exist_ok=True)
                local_dst.write_bytes(b"CORRUPTED_TRUNCATED_CHUNK_BYTES")
                with self._lock:
                    self.corrupt_next_download = False
                    if self.preempt_vm0_after_corrupt_sync:
                        self.vms[session]["alive"] = False
                        self.vm0_preempted.set()
                self.corrupt_sync_triggered.set()
                return _FakeCompletedPopen(argv_list, stdout=b"Downloaded\n")

            src = self._map_remote(session, remote_src)
            if not src.is_file():
                return _FakeCompletedPopen(
                    argv_list, returncode=1, stderr=f"Missing {remote_src}\n".encode()
                )
            local_dst.parent.mkdir(parents=True, exist_ok=True)
            local_dst.write_bytes(src.read_bytes())
            return _FakeCompletedPopen(argv_list, stdout=b"Downloaded\n")

        if subcmd == "exec":
            assert session is not None
            with self._lock:
                vm = self.vms.get(session)
                if vm is None or not vm["alive"]:
                    return _FakeCompletedPopen(
                        argv_list, returncode=1, stderr=b"HTTP 410: Session not found\n"
                    )
                exec_vm_root: Path = vm["root"]
            script_file = _opt_val(subargs, "-f", "--file")
            assert script_file is not None
            raw_code = Path(script_file).read_text(encoding="utf-8")
            rewritten = raw_code.replace("/content", str(exec_vm_root / "content"))
            proc = _REAL_POPEN(
                [sys.executable, "-c", rewritten],
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            out, err = proc.communicate(timeout=20.0)
            return _FakeCompletedPopen(
                argv_list,
                returncode=int(proc.returncode or 0),
                stdout=out,
                stderr=err,
            )

        return _FakeCompletedPopen(argv_list, stdout=b"OK\n")


def test_redteam_colab_vm_preemption_mid_job_preserves_verified_local_checkpoint_mirror_and_never_clobbers_previous_good_snapshot(  # noqa: E501
    tmp_lab_paths: LabPaths,
    sandbox_tmp_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Mid-sync preemption corrupting sync #2 preserves snapshot #1 and auto-resumes cleanly."""
    tmp_lab_paths.ensure_dirs(create_worktree=True)
    db = LabDB(tmp_lab_paths.db_path)

    epoch1_bytes = b"VERIFIED_EPOCH_1_WEIGHTS_CANARY_" * 256
    epoch2_bytes = b"VERIFIED_EPOCH_2_RESUMED_WEIGHTS_" * 256
    harness = _PreemptionColabHarness(
        sandbox_tmp_dir / "preempt_vms",
        epoch1_bytes=epoch1_bytes,
        epoch2_bytes=epoch2_bytes,
    )
    monkeypatch.setattr("weave.connectors.base.subprocess.Popen", harness.popen)

    connector = ColabConnector(
        ColabConfig(
            colab_cmd="colab",
            checkpoint_sync_interval_s=0.05,
            checkpoint_mirror_keep_last=2,
            max_preempt_retries=2,
            chunk_threshold_bytes=1024,
            max_chunk_bytes=2048,
            staging_root=sandbox_tmp_dir / "colab_staging",
        )
    )

    local_ckpt_dir = tmp_lab_paths.worktree_dir / "synced_ckpts"
    mirror_archive_dir = tmp_lab_paths.mirrors_dir / "job-preempt"
    recorded_mirrors: list[CheckpointMirrorRecord] = []
    snap1_synced_event = threading.Event()
    snap1_verified_sha: list[str] = []
    snap1_snapshot_path: list[Path] = []
    attempt1_pre_check_passed = False

    def _on_mirror(record: CheckpointMirrorRecord) -> None:
        db.insert_checkpoint_mirror(record)
        recorded_mirrors.append(record)
        if len(recorded_mirrors) == 1:
            snap1_verified_sha.append(record.manifest_sha256)
            snap1_snapshot_path.append(Path(record.snapshot_path))
            snap1_synced_event.set()

            # Now mutate remote vm-0 checkpoint dir with partial/temp files + epoch 2 bytes,
            # and arm the harness to corrupt snapshot #2 download AND preempt vm-0 mid-sync!
            vm0_session = harness.vm_order[0]
            vm0_ckpt = harness._map_remote(vm0_session, "/content/weave/ckpts")
            (vm0_ckpt / "weights.bin.part").write_bytes(b"INCOMPLETE_PARTIAL_WRITE")
            (vm0_ckpt / "tmp_epoch2.tmp").write_bytes(b"UNFINISHED_TEMP")
            (vm0_ckpt / "weights.bin").write_bytes(b"CORRUPT_UNSYNCED_EPOCH_2" * 256)
            (vm0_ckpt / "meta.json").write_text(json.dumps({"epoch": 2}), encoding="utf-8")
            with harness._lock:
                harness.corrupt_next_download = True
                harness.preempt_vm0_after_corrupt_sync = True

    def _job_factory(attempt: int, resume_from: Path | None) -> JobSpec:
        nonlocal attempt1_pre_check_passed
        if attempt == 0:
            # Attempt 0: write valid epoch 1 + ignored .tmp file, then wait for preemption.
            train_script_0 = f"""
import json, time
from pathlib import Path
ck = Path("/content/weave/ckpts")
ck.mkdir(parents=True, exist_ok=True)
(ck / "ignored.tmp").write_bytes(b"MUST_NOT_BE_MIRRORED")
(ck / "weights.bin").write_bytes({epoch1_bytes!r})
(ck / "meta.json").write_text(json.dumps({{"epoch": 1, "loss": 0.42}}), encoding="utf-8")
time.sleep(10)
"""
            return JobSpec(
                job_id="job-preempt",
                cmd=[sys.executable, "-c", train_script_0],
                cwd="/content/weave",
                checkpoint_dir="/content/weave/ckpts",
            )

        # ---- Preemption boundary assertion BEFORE attempt 1 executes on fresh vm-1 ----
        assert harness.corrupt_sync_triggered.is_set(), (
            "Expected snapshot #2 mid-sync corruption/preemption to have executed!"
        )
        assert harness.vm0_preempted.is_set()
        assert resume_from == local_ckpt_dir
        assert len(snap1_verified_sha) == 1
        assert len(snap1_snapshot_path) == 1

        # Snapshot #1 local mirror MUST be 100% preserved & uncorrupted with zero .tmp/.part files!
        assert (local_ckpt_dir / "weights.bin").read_bytes() == epoch1_bytes
        assert json.loads((local_ckpt_dir / "meta.json").read_text(encoding="utf-8")) == {
            "epoch": 1,
            "loss": 0.42,
        }
        assert not (local_ckpt_dir / "ignored.tmp").exists()
        assert not (local_ckpt_dir / "weights.bin.part").exists()
        assert not (local_ckpt_dir / "tmp_epoch2.tmp").exists()
        assert hash_directory_tree(local_ckpt_dir) == snap1_verified_sha[0]

        # Archived snapshot #1 directory MUST be intact with zero leftover `.staging_*` dirs!
        assert snap1_snapshot_path[0].is_dir()
        assert hash_directory_tree(snap1_snapshot_path[0]) == snap1_verified_sha[0]
        assert list(mirror_archive_dir.glob(".staging_*")) == []

        # checkpoint_mirrors DB reflects ONLY the verified snapshot #1 record!
        db_mirrors = db.list_checkpoint_mirrors()
        assert len(db_mirrors) == 1
        assert db_mirrors[0].verified is True
        assert db_mirrors[0].manifest_sha256 == snap1_verified_sha[0]
        attempt1_pre_check_passed = True

        # Attempt 1 on fresh vm-1: verify WEAVE_RESUME_DIR and exact restaged snapshot #1 bytes,
        # then write clean epoch 2 checkpoint and succeed!
        train_script_1 = f"""
import json, os
from pathlib import Path
resume_dir = os.environ.get("WEAVE_RESUME_DIR", "")
assert resume_dir.endswith("/content/weave/ckpts"), f"Bad WEAVE_RESUME_DIR: {{resume_dir!r}}"
ck = Path(resume_dir)
assert (ck / "weights.bin").read_bytes() == {epoch1_bytes!r}, "Restaged snapshot #1 corrupted!"
assert json.loads((ck / "meta.json").read_text(encoding="utf-8"))["epoch"] == 1
assert not (ck / "weights.bin.part").exists()
(ck / "weights.bin").write_bytes({epoch2_bytes!r})
(ck / "meta.json").write_text(json.dumps({{"epoch": 2, "resumed": True}}), encoding="utf-8")
"""
        return JobSpec(
            job_id="job-preempt",
            cmd=[sys.executable, "-c", train_script_1],
            cwd="/content/weave",
            checkpoint_dir="/content/weave/ckpts",
        )

    try:
        handle, _ref, final_status = connector.run_with_preemption_resume(
            ResourceSpec(backend="colab", gpu="T4"),
            _job_factory,
            lease_id_prefix="redteam-preempt",
            local_checkpoint_dir=local_ckpt_dir,
            mirror_archive_dir=mirror_archive_dir,
            remote_checkpoint_dir="/content/weave/ckpts",
            checkpoint_sync_interval_s=0.05,
            checkpoint_mirror_keep_last=2,
            max_preempt_retries=2,
            auto_resume_on_preempt=True,
            poll_interval_s=0.05,
            on_mirror=_on_mirror,
            lab_id=tmp_lab_paths.lab_home.name,
        )
        assert snap1_synced_event.is_set()
        assert attempt1_pre_check_passed is True
        assert final_status.state == JobState.SUCCEEDED
        assert len(harness.vm_order) == 2
        assert harness.vms[harness.vm_order[0]]["alive"] is False

        # Local checkpoint mirror now holds verified resumed epoch 2, while snap #1 stays preserved!
        assert (local_ckpt_dir / "weights.bin").read_bytes() == epoch2_bytes
        assert json.loads((local_ckpt_dir / "meta.json").read_text(encoding="utf-8")) == {
            "epoch": 2,
            "resumed": True,
        }
        assert snap1_snapshot_path[0].is_dir()
        assert (snap1_snapshot_path[0] / "weights.bin").read_bytes() == epoch1_bytes

        final_db_mirrors = db.list_checkpoint_mirrors()
        assert len(final_db_mirrors) >= 2
        assert all(m.verified for m in final_db_mirrors)
        assert final_db_mirrors[0].manifest_sha256 == snap1_verified_sha[0]
        assert final_db_mirrors[-1].manifest_sha256 == hash_directory_tree(local_ckpt_dir)

        connector.terminate(handle)
        assert harness.vms[harness.vm_order[1]]["alive"] is False
    finally:
        db.close()
