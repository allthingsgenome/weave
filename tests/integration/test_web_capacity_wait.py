"""Integration tests for `weave web` capacity wait telemetry, leases, and SSE cursor."""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from starlette.testclient import TestClient

from weave.lab.broker import LabControlServer
from weave.lab.db import LabDB
from weave.paths import LabPaths, atomic_write_text
from weave.types import CampaignPolicy, CapacityWaitStatus, TurnEvent
from weave.web.api import (
    _init_poll_cursor_sync,
    _poll_sqlite_changes_sync,
    _read_capacity_wait_sync,
    _scan_live_jobs_signatures,
    stream_lab_events,
)
from weave.web.server import create_web_app


def _seed_wait_lab(
    weave_home: Path,
    lab_id: str,
    *,
    budget_unit: str = "ccu",
    open_gpu_tool: bool = False,
    running_job: bool = False,
) -> LabPaths:
    paths = LabPaths.for_lab(lab_id, weave_home=weave_home)
    paths.ensure_dirs(create_worktree=False)

    policy = CampaignPolicy(
        lab_id=lab_id,
        task_name="seq2function",
        primary_metric="fragment_all.pearson_r",
        higher_is_better=True,
        allowed_backends=["local", "colab"],
        allowed_gpus=["T4", "L4", "A100+HM", "G4"],
        allow_high_burn=True,
        max_compute_budget=50.0,
        reserve_budget=2.0,
        budget_unit=budget_unit,
    )
    atomic_write_text(paths.policy_path, policy.canonical_json() + "\n", mode=0o600)
    atomic_write_text(paths.policy_sha256_path, policy.canonical_sha256() + "\n", mode=0o600)

    now = datetime.now(UTC)
    db = LabDB(paths.db_path)
    try:
        db.insert_turn(
            TurnEvent(
                event_type="session_started",
                lab_id=lab_id,
                episode_id=1,
                turn_index=0,
                timestamp=now - timedelta(minutes=5),
            )
        )
        if open_gpu_tool:
            db.insert_turn(
                TurnEvent(
                    event_type="step_update",
                    lab_id=lab_id,
                    episode_id=1,
                    turn_index=1,
                    data={
                        "step_update": {
                            "step_type": "tool",
                            "step_index": 1,
                            "state": "ACTIVE",
                            "tool_info": {
                                "name": "run_command",
                                "parameters": {
                                    "CommandLine": (
                                        "weave exec --backend colab --gpu G4,A100+HM "
                                        "-- python train.py"
                                    )
                                },
                                "output": "",
                            },
                        }
                    },
                    timestamp=now - timedelta(minutes=1),
                )
            )
    finally:
        db.close()

    if running_job:
        atomic_write_text(
            paths.live_jobs_dir / "job-running-1.json",
            json.dumps(
                {
                    "job_id": "job-running-1",
                    "backend": "colab",
                    "gpu_shape": "L4",
                    "state": "RUNNING",
                    "started_at": (now - timedelta(minutes=2)).isoformat(),
                    "updated_at": now.isoformat(),
                }
            )
            + "\n",
            mode=0o600,
        )
    return paths


def _write_capacity_wait(
    paths: LabPaths,
    *,
    started_at: datetime,
    updated_at: datetime | None = None,
    pool: list[str] | None = None,
    round_num: int = 2,
    next_retry_s: float = 30.0,
    active_waits: list[dict[str, Any]] | None = None,
) -> Path:
    status = CapacityWaitStatus(
        request_id="req-wait-1",
        operation="exec",
        backend="colab",
        pool=pool if pool is not None else ["G4", "A100+HM"],
        min_vram_gb=None,
        acquire_timeout_s=None,
        started_at=started_at,
        updated_at=updated_at or started_at,
        round=round_num,
        elapsed_wait_s=0.0,
        next_retry_s=next_retry_s,
        ccu_cost=0.0,
        burn_rate_per_hr=0.0,
        last_error="412 allocation refused",
        active_waits=active_waits if active_waits is not None else [],
    )
    wait_path = paths.run_dir / "capacity_wait.json"
    atomic_write_text(wait_path, status.model_dump_json(indent=2) + "\n", mode=0o600)
    return wait_path


def test_read_capacity_wait_sync_validates_computes_live_elapsed_and_rejects_bad_files(
    sandbox_tmp_dir: Path,
) -> None:
    weave_home = sandbox_tmp_dir / ".weave_cw_read"
    paths = _seed_wait_lab(weave_home, "lab-cw-read")
    now = datetime(2026, 6, 1, 12, 5, 0, tzinfo=UTC)

    # Missing file -> None
    assert _read_capacity_wait_sync(paths, now) is None

    # Corrupt JSON -> None
    wait_path = paths.run_dir / "capacity_wait.json"
    wait_path.write_text("{corrupt json", encoding="utf-8")
    assert _read_capacity_wait_sync(paths, now) is None

    # Wrong/stale state -> None
    wait_path.write_text(json.dumps({"state": "CLEARED", "request_id": "x"}), encoding="utf-8")
    assert _read_capacity_wait_sync(paths, now) is None

    # Valid file computes live elapsed_wait_s for top-level and active_waits
    started_primary = now - timedelta(seconds=75)
    started_secondary = now - timedelta(seconds=20)
    _write_capacity_wait(
        paths,
        started_at=started_primary,
        updated_at=now - timedelta(seconds=10),
        active_waits=[
            {
                "request_id": "req-wait-1",
                "operation": "exec",
                "backend": "colab",
                "pool": ["G4", "A100+HM"],
                "started_at": started_primary.isoformat(),
                "elapsed_wait_s": 0.0,
            },
            {
                "request_id": "req-wait-2",
                "operation": "eval",
                "backend": "ssh",
                "pool": ["A100-80GB"],
                "started_at": started_secondary.isoformat(),
                "elapsed_wait_s": 0.0,
            },
        ],
    )
    parsed = _read_capacity_wait_sync(paths, now)
    assert parsed is not None
    assert parsed["state"] == "WAITING_FOR_CAPACITY"
    assert parsed["elapsed_wait_s"] == pytest.approx(75.0)
    assert parsed["ccu_cost"] == pytest.approx(0.0)
    assert parsed["burn_rate_per_hr"] == pytest.approx(0.0)
    assert len(parsed["active_waits"]) == 2
    assert parsed["active_waits"][0]["elapsed_wait_s"] == pytest.approx(75.0)
    assert parsed["active_waits"][1]["elapsed_wait_s"] == pytest.approx(20.0)

    # Symlinked capacity_wait.json must be rejected cleanly
    real_target = sandbox_tmp_dir / "outside_wait.json"
    real_target.write_text(wait_path.read_text(encoding="utf-8"), encoding="utf-8")
    wait_path.unlink()
    wait_path.symlink_to(real_target)
    assert _read_capacity_wait_sync(paths, now) is None


def test_web_live_and_leases_expose_capacity_wait_when_active_only(
    sandbox_tmp_dir: Path,
) -> None:
    weave_home = sandbox_tmp_dir / ".weave_cw_http"
    paths = _seed_wait_lab(weave_home, "lab-cw-http", open_gpu_tool=True)
    started_at = datetime.now(UTC) - timedelta(seconds=95)
    _write_capacity_wait(paths, started_at=started_at, pool=["G4", "A100+HM"])

    token = "cw-web-token"
    headers = {"Authorization": f"Bearer {token}"}
    app = create_web_app(weave_home, token)

    # 1. Daemon offline (stale capacity_wait.json) -> both /live and /leases return None
    with TestClient(app) as client:
        offline_live = client.get("/api/labs/lab-cw-http/live", headers=headers).json()
        assert offline_live["active"] is False
        assert offline_live["capacity_wait"] is None
        assert offline_live["agent"]["state"] == "idle"

        offline_leases = client.get("/api/labs/lab-cw-http/leases", headers=headers).json()
        assert offline_leases["capacity_wait"] is None

    # 2. Daemon online -> /live & /leases expose capacity_wait, waiting state, briefing, 0.00 CCU
    ctrl = LabControlServer(
        paths.run_dir / "control.sock",
        on_command=lambda cmd, _p: {"ok": True, "command": cmd, "phase": "research"},
    )
    with ctrl.in_thread(), TestClient(app) as client:
        live = client.get("/api/labs/lab-cw-http/live", headers=headers).json()
        assert live["active"] is True
        cw = live["capacity_wait"]
        assert cw is not None
        assert cw["state"] == "WAITING_FOR_CAPACITY"
        assert cw["pool"] == ["G4", "A100+HM"]
        assert cw["elapsed_wait_s"] >= 90.0
        assert cw["ccu_cost"] == pytest.approx(0.0)
        assert cw["burn_rate_per_hr"] == pytest.approx(0.0)
        assert live["agent"]["state"] == "waiting"
        assert "WAITING_FOR_CAPACITY" in live["briefing"]["headline"]
        assert "G4, A100+HM" in live["briefing"]["headline"]
        assert "WAITING_FOR_CAPACITY" in live["briefing"]["summary"]
        assert "0.00 CCU" in live["briefing"]["summary"]
        assert live["compute"]["live_used"] == pytest.approx(0.0)
        assert "\u2014" not in live["briefing"]["headline"]
        assert "\u2014" not in live["briefing"]["summary"]

        leases = client.get("/api/labs/lab-cw-http/leases", headers=headers).json()
        assert leases["capacity_wait"] is not None
        assert leases["capacity_wait"]["state"] == "WAITING_FOR_CAPACITY"
        assert leases["capacity_wait"]["ccu_cost"] == pytest.approx(0.0)

    # 3. If a job IS RUNNING concurrently, agent state stays "training"
    run_paths = _seed_wait_lab(
        weave_home, "lab-cw-running", open_gpu_tool=True, running_job=True
    )
    _write_capacity_wait(run_paths, started_at=started_at, pool=["H100"])
    ctrl_run = LabControlServer(
        run_paths.run_dir / "control.sock",
        on_command=lambda cmd, _p: {"ok": True, "command": cmd, "phase": "research"},
    )
    with ctrl_run.in_thread(), TestClient(app) as client:
        live_run = client.get("/api/labs/lab-cw-running/live", headers=headers).json()
        assert live_run["capacity_wait"] is not None
        assert live_run["agent"]["state"] == "training"


def test_capacity_wait_sse_cursor_isolation_and_change_events(
    sandbox_tmp_dir: Path,
) -> None:
    weave_home = sandbox_tmp_dir / ".weave_cw_sse"
    paths = _seed_wait_lab(weave_home, "lab-cw-sse")

    cursor = _init_poll_cursor_sync(paths, "lab-cw-sse")
    assert cursor["capacity_wait"] is None
    assert cursor["live_jobs"] == {}
    assert _poll_sqlite_changes_sync(paths, "lab-cw-sse", cursor) == []

    # Writing capacity_wait.json emits ("capacity_wait", ...) without polluting live_jobs cursor
    started = datetime.now(UTC) - timedelta(seconds=15)
    wait_path = _write_capacity_wait(paths, started_at=started, round_num=1, next_retry_s=15.0)
    assert _scan_live_jobs_signatures(paths) == {}

    events_appear = _poll_sqlite_changes_sync(paths, "lab-cw-sse", cursor)
    assert [ev_type for ev_type, _ in events_appear] == ["capacity_wait"]
    assert events_appear[0][1]["data"]["state"] == "WAITING_FOR_CAPACITY"
    assert events_appear[0][1]["data"]["pool"] == ["G4", "A100+HM"]
    assert cursor["capacity_wait"] is not None
    assert cursor["live_jobs"] == {}

    # No-op poll emits nothing
    assert _poll_sqlite_changes_sync(paths, "lab-cw-sse", cursor) == []

    # Updating capacity_wait.json emits another ("capacity_wait", ...)
    _write_capacity_wait(
        paths,
        started_at=started,
        updated_at=datetime.now(UTC),
        round_num=2,
        next_retry_s=30.0,
    )
    events_update = _poll_sqlite_changes_sync(paths, "lab-cw-sse", cursor)
    assert [ev_type for ev_type, _ in events_update] == ["capacity_wait"]
    assert events_update[0][1]["data"]["round"] == 2

    # Unlinking capacity_wait.json emits cleared event and resets cursor["capacity_wait"] to None
    wait_path.unlink()
    events_clear = _poll_sqlite_changes_sync(paths, "lab-cw-sse", cursor)
    assert [ev_type for ev_type, _ in events_clear] == ["capacity_wait"]
    assert events_clear[0][1]["data"]["state"] == "CLEARED"
    assert cursor["capacity_wait"] is None

    # Verify stream_lab_events delivers `event: capacity_wait` in polling fallback mode
    async def _collect_one_sse_event() -> list[str]:
        stop_ev = asyncio.Event()

        class _NeverStop:
            def is_set(self) -> bool:
                return False

        async def _never_disconnected() -> bool:
            return False

        chunks: list[str] = []
        gen = stream_lab_events(
            paths,
            is_disconnected=_never_disconnected,
            stop_signal=_NeverStop(),
            asyncio_stop=stop_ev,
            poll_interval_s=0.02,
        )
        try:
            first = await anext(gen)
            chunks.append(first)
            _write_capacity_wait(paths, started_at=datetime.now(UTC), round_num=1)
            for _ in range(25):
                item = await asyncio.wait_for(anext(gen), timeout=2.0)
                chunks.append(item)
                if "event: capacity_wait" in item:
                    break
        finally:
            stop_ev.set()
            await gen.aclose()
        return chunks

    sse_chunks = asyncio.run(_collect_one_sse_event())
    assert any("event: capacity_wait" in chunk for chunk in sse_chunks)
