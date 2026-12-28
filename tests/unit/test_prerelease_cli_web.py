"""Regression tests for pre-release CLI, Web Dashboard, Docs, Skills, and Packaging fixes."""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import json
import re
import shutil
import socket
import sqlite3
import subprocess
import sys
import tarfile
import threading
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from starlette.testclient import TestClient
from typer.testing import CliRunner

from weave.cli import app as cli_app_mod
from weave.cli.app import _build_reap_connectors, _probe_control_sock
from weave.cli.app import app as cli_app
from weave.cli.reporting import render_reap_report
from weave.lab.db import GlobalLeaseDB, LabDB
from weave.paths import LabPaths
from weave.types import (
    CampaignPolicy,
    DecisionAction,
    DecisionRecord,
    EvalReceipt,
    LeaseRecord,
    LeaseState,
    compute_live_lease_accrual,
)
from weave.web import api as web_api_mod
from weave.web.api import (
    _compute_live_lease_accrual,
    _init_poll_cursor_sync,
    _lease_live_estimated_cost,
    _load_lab_db_snapshot,
    _open_control_subscription,
    _poll_sqlite_changes_sync,
    _reap_offline_lab_leases_sync,
    _RoDbVersionWatcher,
    reap_lab,
    resolve_lab_paths,
    send_control_command,
    stream_lab_events,
)
from weave.web.server import _GuardedSSEResponse, create_web_app

REPO_ROOT = Path(__file__).resolve().parents[2]
RUNNER = CliRunner()


def _short_sock_dir(tmp_path: Path) -> Path:
    """Create a short directory under /tmp for UDS sockets (<107 byte sun_path limit)."""
    d = tmp_path / "s"
    d.mkdir(parents=True, exist_ok=True)
    if len(str(d / "control.sock").encode("utf-8")) <= 95:
        return d
    import tempfile

    return Path(tempfile.mkdtemp(prefix="wv_sock_"))


def _seed_minimal_lab(
    weave_home: Path,
    dir_name: str,
    *,
    policy_lab_id: str | None = None,
) -> tuple[LabPaths, CampaignPolicy]:
    lab_dir = weave_home / "labs" / dir_name
    paths = LabPaths(lab_dir, weave_home=weave_home)
    paths.ensure_dirs()
    effective_id = policy_lab_id or dir_name
    policy = CampaignPolicy(
        lab_id=effective_id,
        task_name="seq2function",
        primary_metric="fragment_all.pearson_r",
        higher_is_better=True,
        max_val_evals=10,
        max_compute_budget=25.0,
        allowed_backends=["local", "colab"],
    )
    paths.policy_path.write_text(policy.model_dump_json(indent=2), encoding="utf-8")
    paths.policy_sha256_path.write_text(policy.canonical_sha256() + "\n", encoding="utf-8")
    db = LabDB(paths.db_path)
    db.close()
    return paths, policy


# ---------------------------------------------------------------------------
# Cross-worker contract: control.token auth payload over control.sock
# ---------------------------------------------------------------------------


def test_control_token_included_in_cli_and_web_control_requests_and_rejects_symlinks(
    tmp_path: Path,
) -> None:
    sock_dir = _short_sock_dir(tmp_path)
    cleanup_dir = sock_dir if not sock_dir.is_relative_to(tmp_path) else None
    sock_path = sock_dir / "control.sock"
    token_path = sock_dir / "control.token"
    received: list[dict[str, Any]] = []

    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(str(sock_path))
    srv.listen(8)
    srv.settimeout(5.0)
    stop_srv = threading.Event()

    def _serve() -> None:
        while not stop_srv.is_set():
            try:
                conn, _ = srv.accept()
            except TimeoutError:
                continue
            except OSError:
                break
            with conn:
                conn.settimeout(2.0)
                data = b""
                while b"\n" not in data:
                    chunk = conn.recv(4096)
                    if not chunk:
                        break
                    data += chunk
                if not data:
                    continue
                req = json.loads(data.decode("utf-8"))
                received.append(req)
                if req.get("action") == "subscribe":
                    conn.sendall(b'{"type":"subscribed","ok":true}\n')
                    time.sleep(0.05)
                else:
                    conn.sendall(b'{"ok":true,"command":"ping"}\n')

    t = threading.Thread(target=_serve, daemon=True)
    t.start()
    try:
        # 1. Valid regular control.token is included by CLI and Web helpers.
        token_path.write_text("secret-ctrl-tok-123\n", encoding="utf-8")
        cli_resp = _probe_control_sock(sock_path, "ping", timeout_s=2.0)
        assert cli_resp is not None and cli_resp["ok"] is True

        web_resp = asyncio.run(send_control_command(sock_path, "ping", timeout_s=2.0))
        assert web_resp is not None and web_resp["ok"] is True

        async def _sub_once() -> None:
            sub = await _open_control_subscription(sock_path)
            assert sub is not None
            _reader, writer = sub
            writer.close()
            with contextlib.suppress(OSError):
                await writer.wait_closed()

        asyncio.run(_sub_once())
        assert len(received) == 3
        assert received[0]["token"] == "secret-ctrl-tok-123"
        assert received[1]["token"] == "secret-ctrl-tok-123"
        assert received[2]["action"] == "subscribe"
        assert received[2]["token"] == "secret-ctrl-tok-123"

        # 2. Symlinked control.token is ignored fail-closed (O_NOFOLLOW).
        received.clear()
        real_secret = tmp_path / "real_secret.txt"
        real_secret.write_text("do-not-read-symlink\n", encoding="utf-8")
        token_path.unlink()
        token_path.symlink_to(real_secret)

        _probe_control_sock(sock_path, "ping", timeout_s=2.0)
        asyncio.run(send_control_command(sock_path, "ping", timeout_s=2.0))
        asyncio.run(_sub_once())
        assert len(received) == 3
        for req in received:
            assert "token" not in req
    finally:
        stop_srv.set()
        srv.close()
        t.join(timeout=2.0)
        if cleanup_dir is not None:
            shutil.rmtree(cleanup_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# H15: Offline reap Apptainer fallback & fail-closed unconstructible backends
# ---------------------------------------------------------------------------


def test_h15_reap_local_falls_back_to_apptainer_when_bwrap_unavailable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_sif = tmp_path / "sandbox.sif"
    fake_sif.write_bytes(b"fake-sif")

    class _UnavailableBwrap:
        def is_available(self) -> bool:
            return False

    class _FakeApptainer:
        def __init__(self, sif_path: Path) -> None:
            self.sif_path = sif_path

        def is_available(self) -> bool:
            return self.sif_path.is_file()

    captured_sandboxes: list[Any] = []

    class _StubLocalConnector:
        @property
        def name(self) -> str:
            return "local"

        def terminate(self, handle: Any) -> None:
            return None

    def _fake_get_connector(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "local":
            captured_sandboxes.append(args[0])
            return _StubLocalConnector()
        raise KeyError(f"Unknown connector {name}")

    monkeypatch.setenv("WEAVE_SANDBOX_SIF", str(fake_sif))
    monkeypatch.setattr(cli_app_mod, "BwrapSandbox", _UnavailableBwrap)
    monkeypatch.setattr(cli_app_mod, "ApptainerSandbox", _FakeApptainer)
    monkeypatch.setattr(cli_app_mod, "get_connector", _fake_get_connector)

    errors: dict[str, str] = {}
    cli_conns = _build_reap_connectors({"local"}, tmp_path, errors=errors)
    assert "local" in cli_conns
    assert errors == {}
    assert len(captured_sandboxes) == 1
    assert isinstance(captured_sandboxes[0], _FakeApptainer)
    assert captured_sandboxes[0].sif_path == fake_sif

    # Also verify web/api.py `_reap_offline_lab_leases_sync` uses Apptainer fallback.
    weave_home = tmp_path / ".weave"
    paths, _ = _seed_minimal_lab(weave_home, "apptainer-reap-lab")
    gdb = GlobalLeaseDB(paths.global_leases_db)
    try:
        old_ts = datetime.now(UTC) - timedelta(hours=1)
        gdb.insert_lease(
            LeaseRecord(
                lease_id="lease-local-app",
                lab_id="apptainer-reap-lab",
                idempotency_key="apptainer-reap-lab:local:cpu:1",
                backend="local",
                state=LeaseState.IDLE,
                created_at=old_ts,
                last_activity_at=old_ts,
            )
        )
    finally:
        gdb.close()

    monkeypatch.setattr(web_api_mod, "BwrapSandbox", _UnavailableBwrap)
    monkeypatch.setattr(web_api_mod, "ApptainerSandbox", _FakeApptainer)
    monkeypatch.setattr(web_api_mod, "get_connector", _fake_get_connector)

    web_res = _reap_offline_lab_leases_sync(paths)
    assert web_res["ok"] is True
    assert web_res["reaped"] == ["lease-local-app"]
    assert web_res["connector_errors"] == {}
    assert web_res["remaining_live_leases"] == 0
    assert len(captured_sandboxes) == 2
    assert isinstance(captured_sandboxes[1], _FakeApptainer)


def test_h15_reap_skips_unconstructible_backend_unless_force_db_only(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    weave_home = tmp_path / ".weave"
    paths, _ = _seed_minimal_lab(weave_home, "broken-backend-lab")
    gdb = GlobalLeaseDB(paths.global_leases_db)
    try:
        old_ts = datetime.now(UTC) - timedelta(hours=1)
        gdb.insert_lease(
            LeaseRecord(
                lease_id="lease-missing-cloud",
                lab_id="broken-backend-lab",
                idempotency_key="broken-backend-lab:missing_cloud:gpu:1",
                backend="missing_cloud",
                gpu_shape="H200",
                state=LeaseState.IDLE,
                created_at=old_ts,
                last_activity_at=old_ts,
            )
        )
    finally:
        gdb.close()

    # 1. Web offline reap refuses DB termination when connector cannot be built.
    web_res = _reap_offline_lab_leases_sync(paths)
    assert web_res["ok"] is False
    assert web_res["reaped"] == []
    assert web_res["skipped_connector_error"] == ["lease-missing-cloud"]
    assert "missing_cloud" in web_res["connector_errors"]
    assert web_res["remaining_live_leases"] == 1

    # 2. CLI `weave reap` without `--force-db-only` records error and leaves lease live.
    cli_res = RUNNER.invoke(
        cli_app,
        ["reap", "--labs-root", str(weave_home), "--lab-id", "broken-backend-lab", "--json"],
    )
    assert cli_res.exit_code == 1, cli_res.output
    cli_payload = json.loads(cli_res.output)
    assert cli_payload["ok"] is False
    assert cli_payload["reaped_lease_ids"] == []
    assert cli_payload["skipped_connector_error_lease_ids"] == ["lease-missing-cloud"]
    assert "missing_cloud" in cli_payload["connector_errors"]
    assert cli_payload["remaining_live_leases"] == 1

    gdb_check = GlobalLeaseDB(paths.global_leases_db)
    try:
        rec = gdb_check.get_lease("lease-missing-cloud")
        assert rec is not None and rec.state == LeaseState.IDLE
    finally:
        gdb_check.close()

    # Verify render_reap_report handles connector errors cleanly.
    from rich.console import Console

    buf_console = Console(record=True, width=120)
    render_reap_report(buf_console, cli_payload)
    rendered = buf_console.export_text()
    assert "Skipped (Connector Error)" in rendered
    assert "missing_cloud" in rendered

    # 3. Explicit `--force-db-only` transitions lease in DB while still surfacing connector_errors.
    force_res = RUNNER.invoke(
        cli_app,
        [
            "reap",
            "--labs-root",
            str(weave_home),
            "--lab-id",
            "broken-backend-lab",
            "--force-db-only",
            "--json",
        ],
    )
    assert force_res.exit_code == 0, force_res.output
    force_payload = json.loads(force_res.output)
    assert force_payload["ok"] is True
    assert force_payload["force_db_only"] is True
    assert force_payload["reaped_lease_ids"] == ["lease-missing-cloud"]
    assert "missing_cloud" in force_payload["connector_errors"]
    assert force_payload["remaining_live_leases"] == 0

    gdb_after = GlobalLeaseDB(paths.global_leases_db)
    try:
        rec_after = gdb_after.get_lease("lease-missing-cloud")
        assert rec_after is not None and rec_after.state == LeaseState.TERMINATED
    finally:
        gdb_after.close()


# ---------------------------------------------------------------------------
# H21: SSE HEAD short-circuit & early disconnect slot release
# ---------------------------------------------------------------------------


def test_h21_sse_head_short_circuit_and_early_disconnect_no_slot_leak(
    tmp_path: Path,
) -> None:
    weave_home = tmp_path / ".weave"
    _seed_minimal_lab(weave_home, "sse-lab")
    token = "sse-head-tok"
    headers = {"Authorization": f"Bearer {token}"}
    app = create_web_app(weave_home, token, max_sse_connections=1)

    with TestClient(app) as client:
        # Unauthenticated HEAD still fails with 401.
        assert client.head("/api/labs/sse-lab/events").status_code == 401
        # Missing lab HEAD fails with 404.
        assert client.head("/api/labs/no-such-lab/events", headers=headers).status_code == 404
        # Repeated authenticated HEAD requests return 200 text/event-stream and never leak slots.
        for _ in range(5):
            head_resp = client.head("/api/labs/sse-lab/events", headers=headers)
            assert head_resp.status_code == 200
            assert "text/event-stream" in head_resp.headers.get("content-type", "")
            assert head_resp.content == b""

    # Direct ASGI test of `_GuardedSSEResponse` on early disconnect before iteration.
    closed_inner = False
    released_slot = False

    async def _never_iterated_inner() -> Any:
        try:
            yield ": connected\n\n"
        finally:
            nonlocal closed_inner
            closed_inner = True

    inner = _never_iterated_inner()
    aclose_called = False
    orig_aclose = inner.aclose

    class _InnerProxy:
        async def aclose(self) -> None:
            nonlocal aclose_called
            aclose_called = True
            await orig_aclose()

    def _on_close() -> None:
        nonlocal released_slot
        released_slot = True

    async def _blocking_body() -> Any:
        await asyncio.sleep(10.0)
        yield ": never\n\n"

    resp = _GuardedSSEResponse(
        _blocking_body(),
        inner_stream=_InnerProxy(),
        on_close=_on_close,
    )

    async def _run_early_disconnect() -> None:
        scope: dict[str, Any] = {
            "type": "http",
            "asgi": {"version": "3.0", "spec_version": "2.3"},
            "http_version": "1.1",
            "method": "GET",
            "scheme": "http",
            "path": "/api/labs/sse-lab/events",
            "raw_path": b"/api/labs/sse-lab/events",
            "query_string": b"",
            "headers": [],
        }

        async def _receive() -> dict[str, Any]:
            return {"type": "http.disconnect"}

        async def _send(_msg: Any) -> None:
            await asyncio.sleep(0.05)

        await resp(scope, _receive, _send)

    asyncio.run(_run_early_disconnect())
    assert aclose_called is True
    assert released_slot is True


# ---------------------------------------------------------------------------
# H22: policy.lab_id != lab_home.name across web endpoints, SSE, and reap
# ---------------------------------------------------------------------------


def test_h22_policy_lab_id_differs_from_directory_name(tmp_path: Path) -> None:
    weave_home = tmp_path / ".weave"
    paths, _policy = _seed_minimal_lab(
        weave_home,
        dir_name="custom-dir-name",
        policy_lab_id="canonical-lab-id",
    )
    gdb = GlobalLeaseDB(paths.global_leases_db)
    try:
        old_ts = datetime.now(UTC) - timedelta(hours=1)
        gdb.insert_lease(
            LeaseRecord(
                lease_id="lease-canon-1",
                lab_id="canonical-lab-id",
                idempotency_key="canonical-lab-id:colab:T4:1",
                backend="colab",
                gpu_shape="T4",
                state=LeaseState.IDLE,
                hard_ttl_s=3600,
                idle_reap_s=300,
                max_budget=10.0,
                estimated_cost=0.5,
                burn_rate_per_hr=1.5,
                created_at=old_ts,
                last_activity_at=old_ts,
            )
        )
    finally:
        gdb.close()

    # resolve_lab_paths finds canonical-lab-id by falling back to policy.lab_id.
    resolved = resolve_lab_paths(weave_home, "canonical-lab-id")
    assert resolved.lab_home == paths.lab_home

    # Direct symlink with canonical-lab-id name is still rejected fail-closed.
    outside = tmp_path / "outside_dir"
    outside.mkdir()
    sym = weave_home / "labs" / "evil-link"
    sym.symlink_to(outside)
    with pytest.raises(web_api_mod.InvalidLabIdError):
        resolve_lab_paths(weave_home, "evil-link")

    token = "mismatch-tok"
    headers = {"Authorization": f"Bearer {token}"}
    app = create_web_app(weave_home, token)
    with TestClient(app) as client:
        labs_resp = client.get("/api/labs", headers=headers)
        assert labs_resp.status_code == 200
        labs = labs_resp.json()["labs"]
        assert len(labs) == 1
        assert labs[0]["lab_id"] == "canonical-lab-id"
        assert labs[0]["dir_name"] == "custom-dir-name"

        for suffix in ("summary", "live", "ledger", "leases", "egress", "steering"):
            r = client.get(f"/api/labs/canonical-lab-id/{suffix}", headers=headers)
            assert r.status_code == 200, f"{suffix} failed: {r.text}"
            assert r.json()["lab_id"] == "canonical-lab-id"

        leases_payload = client.get("/api/labs/canonical-lab-id/leases", headers=headers).json()
        assert len(leases_payload["leases"]) == 1
        assert leases_payload["leases"][0]["lease_id"] == "lease-canon-1"

        # Verify SSE stream_lab_events resolves policy.lab_id for global_leases.db polling.
        async def _verify_sse_lease_event() -> list[str]:
            stop_evt = threading.Event()
            async_stop = asyncio.Event()

            async def _not_disc() -> bool:
                return False

            gen = stream_lab_events(
                resolved,
                is_disconnected=_not_disc,
                stop_signal=stop_evt,
                asyncio_stop=async_stop,
                poll_interval_s=0.02,
            )
            chunks: list[str] = []
            try:
                first = await asyncio.wait_for(anext(gen), timeout=2.0)
                chunks.append(first)
                gdb2 = GlobalLeaseDB(paths.global_leases_db)
                try:
                    gdb2.insert_lease(
                        LeaseRecord(
                            lease_id="lease-canon-2",
                            lab_id="canonical-lab-id",
                            idempotency_key="canonical-lab-id:colab:L4:2",
                            backend="colab",
                            gpu_shape="L4",
                            state=LeaseState.ACTIVE,
                            created_at=datetime.now(UTC),
                            last_activity_at=datetime.now(UTC),
                        )
                    )
                finally:
                    gdb2.close()
                ev_chunk = await asyncio.wait_for(anext(gen), timeout=3.0)
                chunks.append(ev_chunk)
            finally:
                stop_evt.set()
                async_stop.set()
                await gen.aclose()
            return chunks

        sse_chunks = asyncio.run(_verify_sse_lease_event())
        assert any("event: lease" in c and "lease-canon-2" in c for c in sse_chunks)
        assert any('"lab_id":"canonical-lab-id"' in c for c in sse_chunks)

        # Verify reap_lab resolves policy.lab_id (not dir_name) and reaps canonical-lab-id leases.
        reap_res = asyncio.run(reap_lab(weave_home, "canonical-lab-id"))
        assert reap_res["lab_id"] == "canonical-lab-id"
        assert set(reap_res["reaped"]) == {"lease-canon-1", "lease-canon-2"}


# ---------------------------------------------------------------------------
# M18: weave clean-splits symlink rejection
# ---------------------------------------------------------------------------


def test_m18_clean_splits_rejects_symlinks_on_inputs_and_outputs(tmp_path: Path) -> None:
    real_train = tmp_path / "train.parquet"
    real_val = tmp_path / "val.parquet"
    pd.DataFrame(
        {"row_id": ["t1"], "sequence": ["ACGTACGTACGT"], "feat_id": ["f1"], "target": [0.5]}
    ).to_parquet(real_train, index=False)
    pd.DataFrame(
        {"row_id": ["v1"], "sequence": ["TGCATGCATGCA"], "feat_id": ["f2"], "target": [0.1]}
    ).to_parquet(real_val, index=False)

    # 1. Symlinked --train rejected.
    sym_train = tmp_path / "train_link.parquet"
    sym_train.symlink_to(real_train)
    out_ok = tmp_path / "cleaned.parquet"
    res_tr = RUNNER.invoke(
        cli_app,
        ["clean-splits", "--train", str(sym_train), "--val", str(real_val), "--out", str(out_ok)],
    )
    assert res_tr.exit_code != 0
    assert not out_ok.exists()

    # 2. Symlinked --val rejected.
    sym_val = tmp_path / "val_link.parquet"
    sym_val.symlink_to(real_val)
    res_va = RUNNER.invoke(
        cli_app,
        ["clean-splits", "--train", str(real_train), "--val", str(sym_val), "--out", str(out_ok)],
    )
    assert res_va.exit_code != 0
    assert not out_ok.exists()

    # 3. Symlinked --out rejected without touching symlink target.
    victim = tmp_path / "victim.txt"
    victim.write_text("do-not-overwrite", encoding="utf-8")
    sym_out = tmp_path / "out_link.parquet"
    sym_out.symlink_to(victim)
    res_out = RUNNER.invoke(
        cli_app,
        ["clean-splits", "--train", str(real_train), "--val", str(real_val), "--out", str(sym_out)],
    )
    assert res_out.exit_code != 0
    assert victim.read_text(encoding="utf-8") == "do-not-overwrite"

    # 4. Symlinked parent directory of --out rejected.
    real_dir = tmp_path / "real_out_dir"
    real_dir.mkdir()
    sym_dir = tmp_path / "sym_out_dir"
    sym_dir.symlink_to(real_dir)
    res_dir = RUNNER.invoke(
        cli_app,
        [
            "clean-splits",
            "--train",
            str(real_train),
            "--val",
            str(real_val),
            "--out",
            str(sym_dir / "nested.parquet"),
        ],
    )
    assert res_dir.exit_code != 0
    assert not (real_dir / "nested.parquet").exists()


# ---------------------------------------------------------------------------
# M19: Incremental offline SSE polling + data_version gating + IDLE accrual
# ---------------------------------------------------------------------------


def test_m19_incremental_sqlite_polling_data_version_and_no_unused_egress_scan(
    tmp_path: Path,
) -> None:
    weave_home = tmp_path / ".weave"
    paths, policy = _seed_minimal_lab(weave_home, "poll-opt-lab")

    # 1. Default offline SSE poll_interval_s is >= 1.0s.
    sig = inspect.signature(stream_lab_events)
    assert sig.parameters["poll_interval_s"].default >= 1.0

    # 2. _load_lab_db_snapshot does NOT query egress_audit.
    traced_sql: list[str] = []
    real_open = web_api_mod._open_ro_sqlite

    def _tracing_open(
        db_path: Path, *, check_same_thread: bool = True
    ) -> sqlite3.Connection | None:
        conn = real_open(db_path, check_same_thread=check_same_thread)
        if conn is not None:
            conn.set_trace_callback(traced_sql.append)
        return conn

    orig_open = web_api_mod._open_ro_sqlite
    web_api_mod._open_ro_sqlite = _tracing_open  # type: ignore[assignment]
    try:
        _load_lab_db_snapshot(paths, policy)
        assert not any("egress_audit" in q for q in traced_sql), traced_sql

        # 3. _RoDbVersionWatcher gates idle polls on PRAGMA data_version and incremental PKs.
        traced_sql.clear()
        db_watcher = _RoDbVersionWatcher(paths.db_path)
        lease_watcher = _RoDbVersionWatcher(paths.global_leases_db)
        try:
            cursor = _init_poll_cursor_sync(
                paths,
                "poll-opt-lab",
                db_watcher=db_watcher,
                lease_watcher=lease_watcher,
            )
            traced_sql.clear()

            # Idle poll: PRAGMA data_version unchanged -> zero table scans!
            idle_events = _poll_sqlite_changes_sync(
                paths,
                "poll-opt-lab",
                cursor,
                db_watcher=db_watcher,
                lease_watcher=lease_watcher,
            )
            assert idle_events == []
            assert any("PRAGMA data_version" in q for q in traced_sql)
            assert not any("FROM evals" in q for q in traced_sql)
            assert not any("FROM egress_audit" in q for q in traced_sql)
            assert not any("FROM decisions" in q for q in traced_sql)
            assert not any("FROM steering_notes" in q for q in traced_sql)

            # Insert new rows in another connection -> triggers incremental WHERE <pk> > ? queries.
            db = LabDB(paths.db_path)
            try:
                ev_id = db.next_eval_id()
                db.insert_eval(
                    EvalReceipt(
                        eval_id=ev_id,
                        lab_id="poll-opt-lab",
                        phase="research",
                        primary_metric="fragment_all.pearson_r",
                        higher_is_better=True,
                        primary_score=0.77,
                        git_commit="a" * 40,
                        code_tree_sha256="b" * 64,
                        backend="local",
                    )
                )
                db.insert_decision(
                    DecisionRecord(
                        lab_id="poll-opt-lab",
                        action=DecisionAction.KEEP,
                        eval_id=ev_id,
                        best_eval_id=ev_id,
                        promoted=True,
                        rationale="improved",
                        git_commit="a" * 40,
                    )
                )
                db.insert_egress_audit(
                    domain="pypi.org",
                    port=443,
                    method="CONNECT",
                    allowed=True,
                    reason="allowlisted",
                    profile="packages-only",
                )
                db.insert_steering_note(
                    lab_id="poll-opt-lab",
                    author="operator",
                    message="try residual blocks",
                )
            finally:
                db.close()

            traced_sql.clear()
            new_events = _poll_sqlite_changes_sync(
                paths,
                "poll-opt-lab",
                cursor,
                db_watcher=db_watcher,
                lease_watcher=lease_watcher,
            )
            ev_types = {t for t, _ in new_events}
            assert {"eval", "decision", "egress", "steering_note"} <= ev_types
            assert any("WHERE eval_id >" in q for q in traced_sql)
            assert any("WHERE decision_id >" in q for q in traced_sql)
            assert any("WHERE audit_id >" in q for q in traced_sql)
            assert any("WHERE note_id >" in q for q in traced_sql)
        finally:
            db_watcher.close()
            lease_watcher.close()
    finally:
        web_api_mod._open_ro_sqlite = orig_open


def test_m19_web_live_lease_accrual_matches_types_compute_live_lease_accrual() -> None:
    now = datetime.now(UTC)
    leases = [
        LeaseRecord(
            lease_id="l-active",
            lab_id="lab1",
            idempotency_key="k1",
            backend="colab",
            gpu_shape="L4",
            state=LeaseState.ACTIVE,
            hard_ttl_s=43200,
            idle_reap_s=900,
            max_budget=50.0,
            estimated_cost=0.5,
            burn_rate_per_hr=2.0,
            created_at=now - timedelta(hours=1),
            last_activity_at=now,
        ),
        LeaseRecord(
            lease_id="l-idle",
            lab_id="lab1",
            idempotency_key="k2",
            backend="colab",
            gpu_shape="T4",
            state=LeaseState.IDLE,
            hard_ttl_s=43200,
            idle_reap_s=900,
            max_budget=50.0,
            estimated_cost=0.25,
            burn_rate_per_hr=1.0,
            created_at=now - timedelta(hours=2),
            last_activity_at=now - timedelta(minutes=5),
        ),
        LeaseRecord(
            lease_id="l-term",
            lab_id="lab1",
            idempotency_key="k3",
            backend="colab",
            gpu_shape="T4",
            state=LeaseState.TERMINATING,
            hard_ttl_s=1800,
            idle_reap_s=900,
            max_budget=50.0,
            estimated_cost=0.1,
            burn_rate_per_hr=2.0,
            created_at=now - timedelta(hours=3),
            last_activity_at=now,
        ),
        LeaseRecord(
            lease_id="l-prov",
            lab_id="lab1",
            idempotency_key="k4",
            backend="colab",
            gpu_shape="A100",
            state=LeaseState.PROVISIONING,
            hard_ttl_s=43200,
            idle_reap_s=900,
            max_budget=50.0,
            estimated_cost=0.0,
            burn_rate_per_hr=5.0,
            created_at=now - timedelta(hours=1),
            last_activity_at=now,
        ),
        LeaseRecord(
            lease_id="l-done",
            lab_id="lab1",
            idempotency_key="k5",
            backend="colab",
            gpu_shape="A100",
            state=LeaseState.TERMINATED,
            hard_ttl_s=43200,
            idle_reap_s=900,
            max_budget=50.0,
            estimated_cost=1.2,
            burn_rate_per_hr=5.0,
            created_at=now - timedelta(hours=4),
            last_activity_at=now - timedelta(hours=1),
        ),
    ]
    live_subset = [ls for ls in leases if ls.state != LeaseState.TERMINATED]
    expected_delta = compute_live_lease_accrual(live_subset, now_utc=now)
    web_delta, web_burn = _compute_live_lease_accrual(leases, now)
    assert web_delta == pytest.approx(expected_delta, abs=1e-9)
    assert web_burn == pytest.approx(2.0 + 1.0 + 2.0, abs=1e-9)
    assert _lease_live_estimated_cost(leases[1], now) == pytest.approx(2.0, abs=1e-6)
    assert _lease_live_estimated_cost(leases[2], now) == pytest.approx(1.0, abs=1e-6)
    assert _lease_live_estimated_cost(leases[3], now) == pytest.approx(0.0, abs=1e-6)
    assert _lease_live_estimated_cost(leases[4], now) == pytest.approx(1.2, abs=1e-6)


# ---------------------------------------------------------------------------
# L13: Non-finite CLI float rejection, Origin vs Host hardening, JS polish
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad_val", ["inf", "-inf", "nan"])
def test_l13_cli_rejects_non_finite_floats(tmp_path: Path, bad_val: str) -> None:
    weave_home = tmp_path / ".weave"
    _seed_minimal_lab(weave_home, "float-lab")

    r_run = RUNNER.invoke(
        cli_app,
        [
            "run",
            "--lab-id",
            "float-lab",
            "--labs-root",
            str(weave_home),
            "--acquire-interval-s",
            bad_val,
        ],
    )
    assert r_run.exit_code != 0

    r_resume = RUNNER.invoke(
        cli_app,
        [
            "resume",
            "--lab-id",
            "float-lab",
            "--labs-root",
            str(weave_home),
            "--acquire-interval-s",
            bad_val,
        ],
    )
    assert r_resume.exit_code != 0

    r_eval_test = RUNNER.invoke(
        cli_app,
        [
            "eval-test",
            "--eval-id",
            "1",
            "--lab-id",
            "float-lab",
            "--labs-root",
            str(weave_home),
            "--acquire-interval-s",
            bad_val,
        ],
    )
    assert r_eval_test.exit_code != 0

    r_exec_to = RUNNER.invoke(
        cli_app,
        ["exec", "--timeout-s", bad_val, "--", "echo", "hi"],
    )
    assert r_exec_to.exit_code != 0

    r_exec_sync = RUNNER.invoke(
        cli_app,
        ["exec", "--sync-interval-min", bad_val, "--", "echo", "hi"],
    )
    assert r_exec_sync.exit_code != 0


def test_l13_web_origin_authority_must_match_host_header(tmp_path: Path) -> None:
    weave_home = tmp_path / ".weave"
    _seed_minimal_lab(weave_home, "origin-lab")
    token = "origin-tok"

    local_app = create_web_app(weave_home, token, allow_remote=False)
    with TestClient(local_app, headers={"Authorization": f"Bearer {token}"}) as client:
        # Exact match allowed.
        ok = client.get(
            "/api/labs",
            headers={"Host": "127.0.0.1:8765", "Origin": "http://127.0.0.1:8765"},
        )
        assert ok.status_code == 200

        # Cross-port loopback Origin rejected.
        bad_port = client.get(
            "/api/labs",
            headers={"Host": "127.0.0.1:8765", "Origin": "http://127.0.0.1:9999"},
        )
        assert bad_port.status_code == 403

        # Cross-host loopback alias mismatch (localhost vs 127.0.0.1) rejected.
        bad_alias = client.get(
            "/api/labs",
            headers={"Host": "127.0.0.1:8765", "Origin": "http://localhost:8765"},
        )
        assert bad_alias.status_code == 403

    # Defense-in-depth under allow_remote=True: cross-origin Origin still rejected.
    remote_app = create_web_app(weave_home, token, allow_remote=True)
    with TestClient(remote_app, headers={"Authorization": f"Bearer {token}"}) as client:
        ok_remote = client.get(
            "/api/labs",
            headers={
                "Host": "remote.example.internal:8420",
                "Origin": "http://remote.example.internal:8420",
            },
        )
        assert ok_remote.status_code == 200

        evil_origin = client.get(
            "/api/labs",
            headers={
                "Host": "remote.example.internal:8420",
                "Origin": "https://evil.com",
            },
        )
        assert evil_origin.status_code == 403


def test_l13_js_401_stops_polling_and_ledger_noop_topup_message() -> None:
    node_bin = shutil.which("node")
    assert node_bin is not None
    static_dir = REPO_ROOT / "src" / "weave" / "web" / "static"

    # 1. Verify app.js contains sessionExpired guards clearing pollTimer and visibilitychange.
    app_js = (static_dir / "app.js").read_text(encoding="utf-8")
    assert "sessionExpired" in app_js
    assert "stopPolling" in app_js
    assert "clearInterval(pollTimer)" in app_js
    assert "!state.sessionExpired" in app_js

    # 2. Run ledger_view.js in Node.js to confirm `amended === false` shows accurate status.
    lv_path = str((static_dir / "ledger_view.js").resolve())
    js_test = f"""
import {{ createLedgerView }} from "file://{lv_path}";

function makeEl(tag) {{
  const listeners = {{}};
  const attrs = {{}};
  const cls = new Set();
  return {{
    tagName: tag.toUpperCase(),
    className: "",
    textContent: "",
    value: "",
    disabled: false,
    dataset: {{}},
    children: [],
    classList: {{
      add(...cs) {{ for (const c of cs) cls.add(c); }},
      remove(...cs) {{ for (const c of cs) cls.delete(c); }},
      toggle(c, on) {{ if (on) cls.add(c); else cls.delete(c); }},
      contains(c) {{ return cls.has(c); }},
    }},
    setAttribute(k, v) {{ attrs[k] = String(v); }},
    removeAttribute(k) {{ delete attrs[k]; }},
    getAttribute(k) {{ return attrs[k]; }},
    append(...nodes) {{ this.children.push(...nodes); }},
    appendChild(node) {{ this.children.push(node); return node; }},
    replaceChildren(...nodes) {{ this.children = [...nodes]; }},
    addEventListener(ev, fn) {{ (listeners[ev] ||= []).push(fn); }},
    async dispatch(ev, payload = {{}}) {{
      for (const fn of listeners[ev] || []) {{ await fn(payload); }}
    }},
    focus() {{}},
  }};
}}

globalThis.document = {{ createElement: makeEl }};
const host = makeEl("div");
let modeRes = {{ ok: true, data: {{ amended: false }} }};
const view = createLedgerView(host, {{
  onSteer: async () => modeRes,
  onRefreshSteering: async () => {{}},
}});
view.update({{
  status: "ready",
  summary: {{ lab_id: "l1", policy: {{ task_name: "seq2function", feedback_mode: "full" }} }},
  steering: {{ active: true, max_compute_budget: 20, max_val_evals: 10, notes: [] }},
  live: {{ active: true }},
  ledger: {{ entries: [] }},
}});

function walk(node, out = []) {{
  out.push(node);
  for (const c of node.children || []) walk(c, out);
  return out;
}}
const all = walk(host);
const budgetForm = all.find((n) => n.dataset && n.dataset.role === "steering-budget-form");
const modeSelect = all.find((n) => n.id === "steering-topup-mode");
const budgetInput = all.find((n) => n.id === "steering-budget-amount");
const budgetStatus = all.find((n) => n.dataset && n.dataset.role === "budget-form-status");
modeSelect.value = "add";
budgetInput.value = "5";
await budgetForm.dispatch("submit", {{ preventDefault() {{}} }});
if (!budgetStatus.textContent.toLowerCase().includes("no ceiling change")) {{
  console.error("Unexpected no-op status:", budgetStatus.textContent);
  process.exit(1);
}}
modeRes = {{ ok: true, data: {{ amended: true }} }};
budgetInput.value = "5";
await budgetForm.dispatch("submit", {{ preventDefault() {{}} }});
if (!budgetStatus.textContent.toLowerCase().includes("updated")) {{
  console.error("Unexpected updated status:", budgetStatus.textContent);
  process.exit(1);
}}
console.log("OK");
"""
    proc = subprocess.run(
        [node_bin, "--input-type=module", "-e", js_test],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Node test failed:\n{proc.stdout}\n{proc.stderr}"


# ---------------------------------------------------------------------------
# H23, M20, L14: Packaging, sdist, docs, skills, and Markdown link integrity
# ---------------------------------------------------------------------------


def test_h23_m20_l14_packaging_sdist_docs_and_skills(tmp_path: Path) -> None:
    manifest_text = (REPO_ROOT / "MANIFEST.in").read_text(encoding="utf-8")
    assert "recursive-include docs *.md" in manifest_text
    assert "prune docs/superpowers" in manifest_text
    assert "prune .superpowers" in manifest_text
    assert "global-exclude __pycache__ *.py[cod]" in manifest_text

    # Build sdist and confirm docs/*.md are included while superpowers/pycache are excluded.
    sdist_dir = tmp_path / "sdist_out"
    sdist_dir.mkdir(parents=True, exist_ok=True)
    build_script = (
        "import sys; "
        "from setuptools import build_meta; "
        "print(build_meta.build_sdist(sys.argv[1]))"
    )
    proc = subprocess.run(
        [sys.executable, "-c", build_script, str(sdist_dir)],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0, f"build_sdist failed:\n{proc.stdout}\n{proc.stderr}"
    tarballs = list(sdist_dir.glob("*.tar.gz"))
    assert len(tarballs) == 1
    with tarfile.open(tarballs[0], "r:gz") as tf:
        names = tf.getnames()
    for doc_name in (
        "docs/quickstart.md",
        "docs/remote-compute.md",
        "docs/custom-tasks.md",
        "docs/custom-connectors.md",
    ):
        assert any(n.endswith(f"/{doc_name}") for n in names), f"Missing {doc_name} in sdist"
    assert not any("superpowers" in n for n in names)
    assert not any("__pycache__" in n or n.endswith(".pyc") for n in names)

    # Docs & security assertions.
    remote_doc = (REPO_ROOT / "docs" / "remote-compute.md").read_text(encoding="utf-8")
    assert "https://github.com/googlecolab/google-colab-cli" in remote_doc
    assert "https://github.com/google/colab-cli" not in remote_doc

    for doc_rel in ("docs/custom-tasks.md", "docs/custom-connectors.md"):
        doc_txt = (REPO_ROOT / doc_rel).read_text(encoding="utf-8")
        assert "pixi add --pypi -e" not in doc_txt
        assert "--path /path/to/" in doc_txt and "--editable" in doc_txt

    security_txt = (REPO_ROOT / "SECURITY.md").read_text(encoding="utf-8")
    assert "`tier_a_strict` (`freehand_api`, `freehand`" in security_txt
    assert "HostLlmRelay" in security_txt
    assert "_grade_worker" in security_txt
    assert "--sandbox workspace-write" in security_txt
    assert "`tier_b_external_oauth` (`agy`, `claude`, `codex`, `freehand`)" not in security_txt

    # M20 & L14 assertions.
    readme_txt = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert "remote:/content/weave/checkpoints" in readme_txt
    assert "remote:checkpoints/best.pt" not in readme_txt

    pixi_txt = (REPO_ROOT / "pixi.toml").read_text(encoding="utf-8")
    assert 'setuptools = ">=77.0.3"' in pixi_txt

    scaffold_txt = (
        REPO_ROOT / "skills" / "weave-setup" / "references" / "taskspec-scaffolding.md"
    ).read_text(encoding="utf-8")
    assert "[tool.setuptools.package-data]" in scaffold_txt
    assert "MANIFEST.in" in scaffold_txt
    assert "brief.md" in scaffold_txt

    seq2fn_skill = (REPO_ROOT / "skills" / "weave-seq2function" / "SKILL.md").read_text(
        encoding="utf-8"
    )
    assert "Scaled Benchmark Score" in seq2fn_skill
    assert "Simple Baseline Strength" not in seq2fn_skill


def test_markdown_local_links_and_anchors_are_valid() -> None:
    def _slugify_github_heading(text: str) -> str:
        # Remove inline markdown formatting (code ticks, bold/italic markers).
        cleaned = re.sub(r"`([^`]*)`", r"\1", text).strip().lower()
        cleaned = re.sub(r"[^\w\s-]", "", cleaned)
        cleaned = re.sub(r"\s", "-", cleaned)
        return cleaned

    def _collect_anchors(md_path: Path) -> set[str]:
        anchors: set[str] = set()
        counts: dict[str, int] = {}
        in_fence = False
        for line in md_path.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if stripped.startswith("```"):
                in_fence = not in_fence
                continue
            if in_fence:
                continue
            m = re.match(r"^#{1,6}\s+(.+?)\s*#*$", stripped)
            if m:
                slug = _slugify_github_heading(m.group(1))
                idx = counts.get(slug, 0)
                counts[slug] = idx + 1
                anchors.add(slug if idx == 0 else f"{slug}-{idx}")
        return anchors

    md_files: list[Path] = [
        REPO_ROOT / "README.md",
        REPO_ROOT / "SECURITY.md",
        *sorted((REPO_ROOT / "docs").glob("*.md")),
        *sorted((REPO_ROOT / "skills").rglob("*.md")),
    ]
    anchor_cache = {p.resolve(): _collect_anchors(p) for p in md_files}
    link_re = re.compile(r"(?:href=[\"']([^\"']+)[\"']|\[[^\]]+\]\(([^)]+)\))")

    for md_path in md_files:
        text = md_path.read_text(encoding="utf-8")
        # Strip fenced code blocks before scanning links.
        text_no_code = re.sub(r"```.*?```", "", text, flags=re.DOTALL)
        for m in link_re.finditer(text_no_code):
            raw_target = (m.group(1) or m.group(2) or "").strip()
            if not raw_target or raw_target.startswith(("http://", "https://", "mailto:")):
                continue
            target_no_title = raw_target.split()[0]
            if target_no_title.startswith("#"):
                anchor = target_no_title[1:]
                assert anchor in anchor_cache[md_path.resolve()], (
                    f"Broken anchor #{anchor} in {md_path.relative_to(REPO_ROOT)}"
                )
                continue
            file_part, _, frag = target_no_title.partition("#")
            resolved_target = (md_path.parent / file_part).resolve()
            assert resolved_target.exists(), (
                f"Broken relative link {raw_target!r} in {md_path.relative_to(REPO_ROOT)}"
            )
            if frag and resolved_target.suffix == ".md":
                if resolved_target not in anchor_cache:
                    anchor_cache[resolved_target] = _collect_anchors(resolved_target)
                assert frag in anchor_cache[resolved_target], (
                    f"Broken cross-file anchor {raw_target!r} in {md_path.relative_to(REPO_ROOT)}"
                )
