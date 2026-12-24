"""Unit and CLI E2E tests for host-only `weave resume` and `amend_lab_budget`."""

from __future__ import annotations

import json
import os
import stat
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from weave.agents.base import (
    AgentCapabilities,
    AgentContext,
    EventCallback,
    SessionResult,
    emit_turn_event,
)
from weave.cli.app import app
from weave.lab.broker import LabControlServer
from weave.lab.db import GlobalLeaseDB, LabDB
from weave.lab.engine import amend_lab_budget
from weave.lab.grader import PolicyIntegrityError
from weave.lab.ledger import LedgerStore, verify_lab_integrity
from weave.paths import LabPaths
from weave.types import (
    CampaignPolicy,
    EvalReceipt,
    FeedbackMode,
    IsolationTier,
    LeaseRecord,
    LeaseState,
    TurnEvent,
)

RUNNER = CliRunner()


def _seed_exhausted_lab(
    weave_home: Path,
    lab_id: str,
    *,
    feedback_mode: FeedbackMode = FeedbackMode.LADDER,
    max_compute_budget: float = 10.0,
    spent_compute: float = 10.5,
    max_val_evals: int = 1,
    val_evals_used: int = 1,
) -> LabPaths:
    paths = LabPaths.for_lab(lab_id, weave_home=weave_home)
    paths.ensure_dirs(create_worktree=True)
    policy = CampaignPolicy(
        lab_id=lab_id,
        allowed_backends=["local", "colab"],
        allowed_gpus=["L4"],
        max_compute_budget=max_compute_budget,
        reserve_budget=5.0,
        max_val_evals=max_val_evals,
        feedback_mode=feedback_mode,
    )
    paths.policy_path.write_text(policy.canonical_json() + "\n", encoding="utf-8")
    paths.policy_sha256_path.write_text(policy.canonical_sha256() + "\n", encoding="utf-8")

    db = LabDB(paths.db_path)
    try:
        ledger = LedgerStore(paths, db, policy.feedback_mode)
        for i in range(1, val_evals_used + 1):
            ev = EvalReceipt(
                eval_id=i,
                lab_id=lab_id,
                phase="research",
                primary_metric="fragment_all.pearson_r",
                primary_score=0.80 + 0.01 * i,
                feedback_mode=feedback_mode,
                compute_cost=0.0,
                backend="colab",
                lease_id=f"lease-{i}",
            )
            ledger.append_eval(ev)
        # Seed prior episodes 1 and 2 in turns so resume continuity can be verified
        db.insert_turn(
            TurnEvent(
                event_type="session_started",
                lab_id=lab_id,
                episode_id=1,
                turn_index=0,
                message="ep1",
            )
        )
        db.insert_turn(
            TurnEvent(
                event_type="session_completed",
                lab_id=lab_id,
                episode_id=2,
                turn_index=0,
                message="ep2",
            )
        )
    finally:
        db.close()

    gdb = GlobalLeaseDB(paths.global_leases_db)
    try:
        gdb.insert_lease(
            LeaseRecord(
                lease_id=f"lease-prior-{lab_id}",
                lab_id=lab_id,
                idempotency_key=f"{lab_id}:colab:L4:prior-1",
                backend="colab",
                gpu_shape="L4",
                state=LeaseState.TERMINATED,
                estimated_cost=spent_compute,
                max_budget=max_compute_budget,
                burn_rate_per_hr=2.73,
            )
        )
    finally:
        gdb.close()
    return paths


class _RecordingStopAdapter:
    """Deterministic stub adapter that records received episode IDs and exits cleanly."""

    def __init__(self, seen_episodes: list[int]) -> None:
        self._seen = seen_episodes

    @property
    def name(self) -> str:
        return "stub_resume"

    @property
    def capabilities(self) -> AgentCapabilities:
        return AgentCapabilities(
            default_session_mode="episodic",
            editable_transcript=False,
            isolation_tier=IsolationTier.TIER_B_EXTERNAL_OAUTH,
        )

    def run_session(
        self,
        ctx: AgentContext,
        *,
        on_event: EventCallback | None = None,
    ) -> SessionResult:
        assert ctx.episode_id is not None
        self._seen.append(ctx.episode_id)
        emit_turn_event(
            on_event,
            event_type="assistant",
            ctx=ctx,
            turn_index=0,
            isolation_tier=IsolationTier.TIER_B_EXTERNAL_OAUTH,
            message=f"Resumed episode {ctx.episode_id}",
        )
        # Trigger clean agent stop via broker socket? Or just return completed with max_episodes=1.
        return SessionResult(
            adapter_name=self.name,
            session_mode=ctx.session_mode,
            isolation_tier=IsolationTier.TIER_B_EXTERNAL_OAUTH,
            status="completed",
            turns=1,
            final_text="done",
        )

    def interrupt(self) -> None:
        return


def test_amend_lab_budget_guards_integrity_monotonicity_and_active_daemon(
    sandbox_tmp_dir: Path,
) -> None:
    weave_home = sandbox_tmp_dir / ".weave"
    paths = _seed_exhausted_lab(
        weave_home, "lab-amend-guards", max_val_evals=3, val_evals_used=3
    )

    # 1. Conflicting or invalid inputs fail cleanly
    with pytest.raises(ValueError, match="not both"):
        amend_lab_budget(paths, add_budget=10.0, max_compute_budget=25.0)
    with pytest.raises(ValueError, match="not both"):
        amend_lab_budget(paths, add_evals=2, max_val_evals=5)
    with pytest.raises(ValueError, match="finite"):
        amend_lab_budget(paths, add_budget=float("nan"))
    with pytest.raises(ValueError, match="finite"):
        amend_lab_budget(paths, add_budget=-5.0)
    with pytest.raises(ValueError, match="cannot lower"):
        amend_lab_budget(paths, max_compute_budget=5.0)
    with pytest.raises(ValueError, match="must exceed current compute spend"):
        amend_lab_budget(paths, max_compute_budget=10.2)
    with pytest.raises(ValueError, match="cannot lower"):
        amend_lab_budget(paths, max_val_evals=2)
    with pytest.raises(ValueError, match="must exceed current research val evals"):
        amend_lab_budget(paths, max_val_evals=3)

    # 2. Active daemon on control.sock blocks amendment
    def _on_ctrl(command: str, _params: dict[str, Any]) -> dict[str, Any]:
        return {"ok": True, "command": command, "phase": "research"}

    ctrl = LabControlServer(paths.run_dir / "control.sock", on_command=_on_ctrl)
    with ctrl.in_thread(), pytest.raises(RuntimeError, match="actively running"):
        amend_lab_budget(paths, add_budget=20.0)

    # 3. Tampered policy.json fails closed with PolicyIntegrityError
    orig_pol = paths.policy_path.read_text(encoding="utf-8")
    try:
        tampered = json.loads(orig_pol)
        tampered["max_compute_budget"] = 999.0
        paths.policy_path.write_text(json.dumps(tampered) + "\n", encoding="utf-8")
        with pytest.raises(PolicyIntegrityError):
            amend_lab_budget(paths, add_budget=20.0)
    finally:
        paths.policy_path.write_text(orig_pol, encoding="utf-8")

    # 4. Valid monotonic top-up updates policy.json + policy.sha256 + both ledgers atomically
    res = amend_lab_budget(
        paths,
        add_budget=25.0,
        add_evals=3,
        reason="v4 still climbing",
    )
    assert res.amended is True
    # 10.5 spent > 10.0 cap -> 10.5 + 25.0 = 35.5 fresh ceiling
    assert res.old_max_compute_budget == pytest.approx(10.0)
    assert res.new_max_compute_budget == pytest.approx(35.5)
    assert res.old_max_val_evals == 3
    assert res.new_max_val_evals == 6
    assert res.old_policy_sha256 != res.new_policy_sha256
    assert res.ledger_seq is not None and res.ledger_seq >= 4

    pol_after, integrity = verify_lab_integrity(paths)
    assert pol_after is not None
    assert integrity["policy_ok"] is True
    assert integrity["ledger_ok"] is True
    assert integrity["sanitized_ledger_ok"] is True
    assert pol_after.max_compute_budget == pytest.approx(35.5)
    assert pol_after.max_val_evals == 6
    # Reserve floor & immutable policy fields untouched
    assert pol_after.reserve_budget == pytest.approx(5.0)

    # 5. Historical spend from an unrelated lab must NOT inflate `amend_lab_budget` for this lab.
    other_paths = _seed_exhausted_lab(
        weave_home,
        "lab-amend-isolated",
        max_compute_budget=500.0,
        spent_compute=355.0,
        max_val_evals=10,
        val_evals_used=1,
    )
    gdb = GlobalLeaseDB(other_paths.global_leases_db)
    try:
        gdb.insert_lease(
            LeaseRecord(
                lease_id="lease-unrelated-prior-lab",
                lab_id="unrelated-prior-lab",
                idempotency_key="idem-unrelated-prior-lab",
                backend="colab",
                gpu_shape="A100+HM",
                state=LeaseState.TERMINATED,
                max_budget=150.0,
                estimated_cost=200.0,
            )
        )
    finally:
        gdb.close()

    isolated_res = amend_lab_budget(
        other_paths,
        add_budget=100.0,
        reason="top up this lab only",
    )
    # 355.0 spent < 500.0 cap -> 500.0 + 100.0 = 600.0 (NOT 555.0 + 100.0 = 655.0!)
    assert isolated_res.old_max_compute_budget == pytest.approx(500.0)
    assert isolated_res.new_max_compute_budget == pytest.approx(600.0)
    assert pol_after.feedback_mode == FeedbackMode.LADDER

    # Ledger event recorded with old/new hashes and rationale
    entries = [
        json.loads(line)
        for line in paths.ledger_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    amend_ev = entries[-1]
    assert amend_ev["kind"] == "event"
    assert amend_ev["payload"]["event"] == "budget_amended"
    assert amend_ev["payload"]["old_policy_sha256"] == res.old_policy_sha256
    assert amend_ev["payload"]["new_policy_sha256"] == res.new_policy_sha256
    assert amend_ev["payload"]["reason"] == "v4 still climbing"

    camp_log = paths.lab_home / "campaign.log"
    assert camp_log.is_file()
    assert stat.S_IMODE(os.stat(camp_log).st_mode) == 0o600
    assert "budget_amended" in camp_log.read_text(encoding="utf-8")


def test_cli_run_hint_and_resume_topup_episode_continuity_and_budget_only(
    sandbox_tmp_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import weave.lab.engine as engine_mod

    weave_home = sandbox_tmp_dir / ".weave"
    paths = _seed_exhausted_lab(
        weave_home,
        "lab-cli-resume",
        feedback_mode=FeedbackMode.FULL,
        max_compute_budget=10.0,
        spent_compute=10.5,
        max_val_evals=1,
        val_evals_used=1,
    )

    seen_episodes: list[int] = []
    stub_adapter = _RecordingStopAdapter(seen_episodes)

    def _fake_get_agent(name: str) -> Any:
        if name == "stub_resume":
            return stub_adapter
        raise KeyError(f"Unknown agent {name!r}")

    monkeypatch.setattr(engine_mod, "get_agent", _fake_get_agent)

    # 1. `weave run` on exhausted lab exits with max_val_evals and prints `weave resume` hint
    run_res = RUNNER.invoke(
        app,
        [
            "run",
            "--labs-root",
            str(weave_home),
            "--lab-id",
            "lab-cli-resume",
            "--agent",
            "stub_resume",
        ],
    )
    assert run_res.exit_code == 0, run_res.output
    assert "weave resume" in run_res.output
    assert "--add-evals" in run_res.output
    assert seen_episodes == []

    # 1b. When only compute budget is exhausted, `weave run` hints `--add-budget`
    weave_home_b = sandbox_tmp_dir / ".weave_hint"
    paths_b = _seed_exhausted_lab(
        weave_home_b,
        "lab-cli-budget-hint",
        feedback_mode=FeedbackMode.FULL,
        max_compute_budget=10.0,
        spent_compute=10.5,
        max_val_evals=10,
        val_evals_used=1,
    )
    assert paths_b.policy_path.is_file()
    run_b_res = RUNNER.invoke(
        app,
        [
            "run",
            "--labs-root",
            str(weave_home_b),
            "--lab-id",
            "lab-cli-budget-hint",
            "--agent",
            "stub_resume",
        ],
    )
    assert run_b_res.exit_code == 0, run_b_res.output
    assert "weave resume" in run_b_res.output
    assert "--add-budget" in run_b_res.output

    # 2. Invalid --agent on `weave resume` must fail BEFORE mutating policy.json
    sha_before = paths.policy_sha256_path.read_text(encoding="utf-8").strip()
    bad_agent_res = RUNNER.invoke(
        app,
        [
            "resume",
            "--labs-root",
            str(weave_home),
            "--lab-id",
            "lab-cli-resume",
            "--add-budget",
            "20",
            "--agent",
            "nonexistent_agent",
        ],
    )
    assert bad_agent_res.exit_code != 0
    assert paths.policy_sha256_path.read_text(encoding="utf-8").strip() == sha_before

    # 3. `--budget-only` without any budget/eval flag fails cleanly
    bad_only = RUNNER.invoke(
        app,
        [
            "resume",
            "--labs-root",
            str(weave_home),
            "--lab-id",
            "lab-cli-resume",
            "--budget-only",
        ],
    )
    assert bad_only.exit_code != 0

    # 4. `weave resume --add-budget 20 --add-evals 2` amends ceilings AND runs episode #3
    res_resume = RUNNER.invoke(
        app,
        [
            "resume",
            "--labs-root",
            str(weave_home),
            "--lab-id",
            "lab-cli-resume",
            "--add-budget",
            "20",
            "--add-evals",
            "2",
            "--reason",
            "continue stage 2",
            "--agent",
            "stub_resume",
            "--max-episodes",
            "1",
            "--json",
        ],
    )
    assert res_resume.exit_code == 0, res_resume.output
    # Parse stdout JSON cleanly even when budget confirmation goes to stderr
    json_start = res_resume.output.index("{")
    summary_payload = json.loads(res_resume.output[json_start:])
    assert summary_payload["episodes_run"] == 1
    assert summary_payload["stop_reason"] == "max_episodes"
    # Monotonic episode_id continues past prior episodes 1 and 2!
    assert seen_episodes == [3]
    assert (paths.lab_home / "agent_state" / "ep_0003.jsonl").is_file()

    # 5. `weave resume` with NO budget flags resumes cleanly without altering policy_sha256
    sha_mid = paths.policy_sha256_path.read_text(encoding="utf-8").strip()
    res_plain = RUNNER.invoke(
        app,
        [
            "resume",
            "--labs-root",
            str(weave_home),
            "--lab-id",
            "lab-cli-resume",
            "--agent",
            "stub_resume",
            "--max-episodes",
            "1",
            "--json",
        ],
    )
    assert res_plain.exit_code == 0, res_plain.output
    assert paths.policy_sha256_path.read_text(encoding="utf-8").strip() == sha_mid
    assert seen_episodes == [3, 4]

    # 6. `weave resume --budget-only --max-compute-budget 50 --json` amends without launching agent
    res_only = RUNNER.invoke(
        app,
        [
            "resume",
            "--labs-root",
            str(weave_home),
            "--lab-id",
            "lab-cli-resume",
            "--max-compute-budget",
            "50",
            "--budget-only",
            "--json",
        ],
    )
    assert res_only.exit_code == 0, res_only.output
    only_payload = json.loads(res_only.output)
    assert only_payload["amended"] is True
    assert only_payload["new_max_compute_budget"] == pytest.approx(50.0)
    assert seen_episodes == [3, 4]  # No new episode launched

    pol_final, integrity_final = verify_lab_integrity(paths)
    assert pol_final is not None
    assert integrity_final["policy_ok"] is True
    assert integrity_final["ledger_ok"] is True
    assert pol_final.max_compute_budget == pytest.approx(50.0)
    assert pol_final.max_val_evals == 3
