"""Concurrency and teardown regression tests for SSE SQLite watcher locking."""

from __future__ import annotations

import asyncio
import contextlib
import sqlite3
import threading
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import anyio
import httpx
import pytest

import weave.web.api as web_api_mod
import weave.web.server as web_server_mod
from weave.lab.db import GlobalLeaseDB, LabDB
from weave.paths import LabPaths
from weave.types import CampaignPolicy, EvalReceipt, LeaseRecord, LeaseState
from weave.web.api import (
    _init_poll_cursor_sync,
    _poll_sqlite_changes_sync,
    _RoDbVersionWatcher,
    stream_lab_events,
)


def _seed_lab(weave_home: Path, lab_id: str) -> LabPaths:
    lab_dir = weave_home / "labs" / lab_id
    paths = LabPaths(lab_dir, weave_home=weave_home)
    paths.ensure_dirs()
    policy = CampaignPolicy(
        lab_id=lab_id,
        task_name="seq2function",
        primary_metric="fragment_all.pearson_r",
        higher_is_better=True,
        max_val_evals=500,
        max_compute_budget=100.0,
        allowed_backends=["local", "colab"],
    )
    paths.policy_path.write_text(policy.model_dump_json(indent=2), encoding="utf-8")
    paths.policy_sha256_path.write_text(policy.canonical_sha256() + "\n", encoding="utf-8")
    db = LabDB(paths.db_path)
    try:
        ev_id = db.next_eval_id()
        db.insert_eval(
            EvalReceipt(
                eval_id=ev_id,
                lab_id=lab_id,
                phase="baseline",
                primary_metric="fragment_all.pearson_r",
                higher_is_better=True,
                primary_score=0.50,
                git_commit="a" * 40,
                code_tree_sha256="b" * 64,
                backend="local",
            )
        )
    finally:
        db.close()
    gdb = GlobalLeaseDB(paths.global_leases_db)
    try:
        gdb.insert_lease(
            LeaseRecord(
                lease_id=f"lease-{lab_id}-0",
                lab_id=lab_id,
                idempotency_key=f"{lab_id}:local:0",
                backend="local",
                gpu_shape="cpu",
                state=LeaseState.ACTIVE,
                created_at=datetime.now(UTC),
                last_activity_at=datetime.now(UTC),
            )
        )
    finally:
        gdb.close()
    return paths


def _insert_eval(db_path: Path, lab_id: str, score: float) -> int:
    db = LabDB(db_path)
    try:
        ev_id = db.next_eval_id()
        db.insert_eval(
            EvalReceipt(
                eval_id=ev_id,
                lab_id=lab_id,
                phase="research",
                primary_metric="fragment_all.pearson_r",
                higher_is_better=True,
                primary_score=score,
                git_commit="c" * 40,
                code_tree_sha256="d" * 64,
                backend="local",
            )
        )
        return ev_id
    finally:
        db.close()


def test_watcher_locked_connection_blocks_close_until_query_exits_and_never_reopens(
    tmp_path: Path,
) -> None:
    paths = _seed_lab(tmp_path / ".weave", "lab-lock-order")
    watcher = _RoDbVersionWatcher(paths.db_path)

    inside_query = threading.Event()
    allow_exit = threading.Event()
    close_started = threading.Event()
    close_finished = threading.Event()
    errors: list[BaseException] = []
    observed_count: list[int] = []

    def _reader() -> None:
        try:
            with watcher.locked_connection_if_changed() as (conn, changed):
                assert conn is not None
                assert changed is True
                inside_query.set()
                assert allow_exit.wait(timeout=5.0)
                # Connection must remain valid and open while this thread holds `_lock`,
                # even though the closer thread is actively blocked in `watcher.close()`.
                row = conn.execute("SELECT COUNT(*) FROM evals").fetchone()
                assert row is not None
                observed_count.append(int(row[0]))
        except BaseException as exc:  # pragma: no cover - assertion target
            errors.append(exc)

    def _closer() -> None:
        try:
            assert inside_query.wait(timeout=5.0)
            close_started.set()
            watcher.close()
            close_finished.set()
        except BaseException as exc:  # pragma: no cover - assertion target
            errors.append(exc)

    t_reader = threading.Thread(target=_reader, daemon=True)
    t_closer = threading.Thread(target=_closer, daemon=True)
    t_reader.start()
    t_closer.start()

    assert close_started.wait(timeout=5.0)
    # `close()` MUST block while `_reader` holds the watcher lock.
    assert not close_finished.wait(timeout=0.06)

    allow_exit.set()
    t_reader.join(timeout=5.0)
    t_closer.join(timeout=5.0)

    assert not errors, errors
    assert observed_count == [1]
    assert close_finished.is_set()
    assert watcher.closed is True
    assert watcher._conn is None

    # Closed watcher must never reopen, even with `force_reopen=True`, and `close()` is idempotent.
    with watcher.locked_connection_if_changed() as (conn, changed):
        assert conn is None
        assert changed is False
    with watcher.locked_connection_if_changed(force_reopen=True) as (conn, changed):
        assert conn is None
        assert changed is False
    assert watcher._conn is None
    watcher.close()
    assert watcher.closed is True
    assert watcher._conn is None


def test_watcher_locked_connection_concurrent_poll_and_close_stress(
    tmp_path: Path,
) -> None:
    """Hammer `locked_connection_if_changed` concurrently with `close()` across 250 cycles."""
    paths = _seed_lab(tmp_path / ".weave", "lab-watcher-stress")
    num_cycles = 250
    num_readers = 6
    errors: list[BaseException] = []

    for cycle in range(num_cycles):
        if cycle % 10 == 0:
            _insert_eval(paths.db_path, "lab-watcher-stress", 0.5 + (cycle * 0.001))

        watcher = _RoDbVersionWatcher(paths.db_path)
        # Pre-warm the cached SQLite connection on half the cycles so `close()` collides
        # both with cached-handle `PRAGMA data_version` checks AND cold opens.
        if cycle % 2 == 0:
            with watcher.locked_connection_if_changed() as (warm_conn, _):
                assert warm_conn is not None
            if cycle % 4 == 0:
                _insert_eval(paths.db_path, "lab-watcher-stress", 0.6 + (cycle * 0.0005))

        barrier = threading.Barrier(num_readers + 1)

        def _poller(
            w: _RoDbVersionWatcher = watcher,
            b: threading.Barrier = barrier,
            c: int = cycle,
        ) -> None:
            try:
                b.wait(timeout=5.0)
                for step in range(4):
                    force = (step == 2) and (c % 5 == 0)
                    with w.locked_connection_if_changed(force_reopen=force) as (conn, _changed):
                        if conn is not None:
                            dv = conn.execute("PRAGMA data_version").fetchone()
                            cnt = conn.execute("SELECT COUNT(*) FROM evals").fetchone()
                            assert dv is not None
                            assert cnt is not None
            except BaseException as exc:  # pragma: no cover - assertion target
                errors.append(exc)

        def _closer(
            w: _RoDbVersionWatcher = watcher,
            b: threading.Barrier = barrier,
        ) -> None:
            try:
                b.wait(timeout=5.0)
                w.close()
            except BaseException as exc:  # pragma: no cover - assertion target
                errors.append(exc)

        threads = [threading.Thread(target=_poller, daemon=True) for _ in range(num_readers)]
        threads.append(threading.Thread(target=_closer, daemon=True))
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10.0)
            assert not t.is_alive(), f"Thread hung on cycle {cycle}"

        assert not errors, f"Cycle {cycle} raised errors: {errors[:5]}"
        assert watcher.closed is True
        assert watcher._conn is None


def test_poll_sqlite_changes_sync_concurrent_with_close_stress(
    tmp_path: Path,
) -> None:
    """Hammer `_init_poll_cursor_sync` + `_poll_sqlite_changes_sync` racing `close()`."""
    lab_id = "lab-poll-sync-stress"
    paths = _seed_lab(tmp_path / ".weave", lab_id)
    num_cycles = 150
    num_pollers = 4
    errors: list[BaseException] = []

    for cycle in range(num_cycles):
        db_watcher = _RoDbVersionWatcher(paths.db_path)
        lease_watcher = _RoDbVersionWatcher(paths.global_leases_db)
        base_cursor = _init_poll_cursor_sync(
            paths,
            lab_id,
            db_watcher=db_watcher,
            lease_watcher=lease_watcher,
        )
        if cycle % 3 == 0:
            _insert_eval(paths.db_path, lab_id, 0.55 + (cycle * 0.001))

        barrier = threading.Barrier(num_pollers + 1)

        def _worker(
            worker_idx: int,
            dw: _RoDbVersionWatcher = db_watcher,
            lw: _RoDbVersionWatcher = lease_watcher,
            b: threading.Barrier = barrier,
            seed_cursor: dict[str, Any] = base_cursor,
        ) -> None:
            local_cursor: dict[str, Any] = {
                **seed_cursor,
                "mirrors": set(seed_cursor["mirrors"]),
                "leases": dict(seed_cursor["leases"]),
                "branches": dict(seed_cursor["branches"]),
                "completed_rounds": set(seed_cursor["completed_rounds"]),
                "live_jobs": dict(seed_cursor["live_jobs"]),
            }
            try:
                b.wait(timeout=5.0)
                for step in range(3):
                    if worker_idx == 0 and step == 1:
                        local_cursor = _init_poll_cursor_sync(
                            paths,
                            lab_id,
                            db_watcher=dw,
                            lease_watcher=lw,
                        )
                    else:
                        _poll_sqlite_changes_sync(
                            paths,
                            lab_id,
                            local_cursor,
                            db_watcher=dw,
                            lease_watcher=lw,
                        )
            except BaseException as exc:  # pragma: no cover - assertion target
                errors.append(exc)

        def _closer(
            dw: _RoDbVersionWatcher = db_watcher,
            lw: _RoDbVersionWatcher = lease_watcher,
            b: threading.Barrier = barrier,
        ) -> None:
            try:
                b.wait(timeout=5.0)
                dw.close()
                lw.close()
            except BaseException as exc:  # pragma: no cover - assertion target
                errors.append(exc)

        threads = [
            threading.Thread(target=_worker, args=(idx,), daemon=True)
            for idx in range(num_pollers)
        ]
        threads.append(threading.Thread(target=_closer, daemon=True))
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10.0)
            assert not t.is_alive(), f"Thread hung on cycle {cycle}"

        assert not errors, f"Cycle {cycle} raised errors: {errors[:5]}"
        assert db_watcher.closed is True
        assert db_watcher._conn is None
        assert lease_watcher.closed is True
        assert lease_watcher._conn is None


@pytest.mark.parametrize("cancel_mode", ["asyncio_task", "anyio_cancel_scope"])
async def test_stream_lab_events_cancel_mid_poll_waits_for_lock_and_closes_cleanly(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    cancel_mode: str,
) -> None:
    """Cancel `stream_lab_events` while a worker thread is mid-SQLite query under lock."""
    lab_id = f"lab-mid-poll-{cancel_mode}"
    paths = _seed_lab(tmp_path / ".weave", lab_id)

    created_watchers: list[_RoDbVersionWatcher] = []

    class _TrackingWatcher(_RoDbVersionWatcher):
        def __init__(self, db_path: Path) -> None:
            super().__init__(db_path)
            created_watchers.append(self)

    poll_entered = threading.Event()
    release_poll = threading.Event()
    poll_errors: list[BaseException] = []
    real_list_evals = web_api_mod._ro_list_evals
    hook_armed = threading.Event()

    def _paused_list_evals(
        conn: sqlite3.Connection,
        tables: set[str],
        *,
        after_eval_id: int | None = None,
    ) -> list[EvalReceipt]:
        if hook_armed.is_set() and after_eval_id is not None:
            hook_armed.clear()
            poll_entered.set()
            # Keep `db_watcher._lock` held while the event loop cancels `stream_lab_events`.
            release_poll.wait(timeout=5.0)
            try:
                # Must succeed without `ProgrammingError` or segfault because `close()` waits.
                row = conn.execute("SELECT COUNT(*) FROM evals").fetchone()
                assert row is not None
                return real_list_evals(conn, tables, after_eval_id=after_eval_id)
            except BaseException as exc:  # pragma: no cover - assertion target
                poll_errors.append(exc)
                raise
        return real_list_evals(conn, tables, after_eval_id=after_eval_id)

    monkeypatch.setattr(web_api_mod, "_RoDbVersionWatcher", _TrackingWatcher)
    monkeypatch.setattr(web_api_mod, "_ro_list_evals", _paused_list_evals)

    stop_evt = threading.Event()
    async_stop = asyncio.Event()

    async def _not_disconnected() -> bool:
        return False

    gen = stream_lab_events(
        paths,
        is_disconnected=_not_disconnected,
        stop_signal=stop_evt,
        asyncio_stop=async_stop,
        poll_interval_s=0.01,
    )

    first = await asyncio.wait_for(anext(gen), timeout=5.0)
    assert first.startswith(": connected")
    assert len(created_watchers) == 2

    # Trigger an external write so the next poll enters `_ro_list_evals` with `changed=True`.
    _insert_eval(paths.db_path, lab_id, 0.77)
    hook_armed.set()

    if cancel_mode == "asyncio_task":
        next_task = asyncio.create_task(anext(gen))
        assert await asyncio.to_thread(poll_entered.wait, 5.0)
        next_task.cancel()
        # Give the cancelled task a moment to enter `finally:` and contend on `_lock`,
        # then release the in-flight worker thread.
        await asyncio.sleep(0.05)
        release_poll.set()
        with pytest.raises(asyncio.CancelledError):
            await next_task
    else:
        async def _consume_under_anyio() -> None:
            try:
                await anext(gen)
            finally:
                with contextlib.suppress(Exception):
                    await gen.aclose()

        async with anyio.create_task_group() as tg:
            tg.start_soon(_consume_under_anyio)
            assert await asyncio.to_thread(poll_entered.wait, 5.0)
            tg.cancel_scope.cancel()

        # Release the worker thread AFTER AnyIO cancelled the stream task group.
        release_poll.set()

    # Wait briefly for any shielded executor close task to acquire the released lock and finish.
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        if all(w.closed and w._conn is None for w in created_watchers):
            break
        await asyncio.sleep(0.01)

    assert not poll_errors, poll_errors
    assert all(w.closed is True for w in created_watchers)
    assert all(w._conn is None for w in created_watchers)


async def test_web_sse_rapid_connect_disconnect_stress(
    sandbox_tmp_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Stress rapid SSE connect/disconnect cycles against live SQLite polling and writes."""
    weave_home = sandbox_tmp_dir / ".weave"
    lab_id = "lab-sse-rapid-stress"
    paths = _seed_lab(weave_home, lab_id)

    orig_stream = web_server_mod.stream_lab_events

    def _fast_poll_stream(*args: Any, **kwargs: Any) -> Any:
        kwargs["poll_interval_s"] = 0.01
        return orig_stream(*args, **kwargs)

    monkeypatch.setattr(web_server_mod, "stream_lab_events", _fast_poll_stream)

    url_with_token, _tok, stop_web = web_server_mod.start_web_server(
        weave_home,
        host="127.0.0.1",
        port=0,
    )
    base_url = url_with_token.split("/?", 1)[0]

    stop_writer = threading.Event()
    writer_errors: list[BaseException] = []

    def _writer_loop() -> None:
        idx = 0
        while not stop_writer.is_set() and idx < 40:
            try:
                _insert_eval(paths.db_path, lab_id, 0.6 + (idx * 0.005))
                idx += 1
            except BaseException as exc:  # pragma: no cover - assertion target
                writer_errors.append(exc)
                break
            time.sleep(0.015)

    writer_thread = threading.Thread(target=_writer_loop, daemon=True)
    writer_thread.start()

    try:
        async with httpx.AsyncClient(
            trust_env=False,
            timeout=10.0,
            follow_redirects=True,
        ) as client:
            auth_resp = await client.get(url_with_token)
            assert auth_resp.status_code == 200

            async def _churn_once(idx: int) -> None:
                async with client.stream(
                    "GET", f"{base_url}/api/labs/{lab_id}/events"
                ) as resp:
                    assert resp.status_code == 200
                    lines = resp.aiter_lines()
                    first_line = await asyncio.wait_for(anext(lines), timeout=5.0)
                    assert first_line.startswith(":") or first_line.startswith("event:")
                    if idx % 3 == 0:
                        # Briefly hold so server enters SQLite poll before abrupt disconnect.
                        await asyncio.sleep(0.015)

            # Run 32 rapid connect/disconnect cycles in concurrent waves of 4.
            for wave in range(8):
                await asyncio.gather(*(_churn_once(wave * 4 + j) for j in range(4)))

            stop_writer.set()
            await asyncio.to_thread(writer_thread.join, 5.0)
            assert not writer_errors, writer_errors

            # Confirm server remains completely healthy and streams a live eval event cleanly.
            await asyncio.sleep(0.05)
            async with client.stream("GET", f"{base_url}/api/labs/{lab_id}/events") as final_resp:
                assert final_resp.status_code == 200
                lines = final_resp.aiter_lines()
                hello = await asyncio.wait_for(anext(lines), timeout=5.0)
                assert hello.startswith(":")
                _insert_eval(paths.db_path, lab_id, 0.99)
                saw_eval = False
                for _ in range(20):
                    line = await asyncio.wait_for(anext(lines), timeout=5.0)
                    if line == "event: eval":
                        saw_eval = True
                        break
                assert saw_eval
    finally:
        stop_writer.set()
        writer_thread.join(timeout=5.0)
        stop_web()


@pytest.mark.asyncio
async def test_sse_teardown_falls_back_synchronously_when_executor_shutting_down(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If `run_in_executor` raises RuntimeError during teardown, watchers still close safely."""
    weave_home = tmp_path / ".weave"
    paths = _seed_lab(weave_home, "sse-exec-shutdown")
    closed_watchers: list[_RoDbVersionWatcher] = []
    orig_close = _RoDbVersionWatcher.close

    def _spy_close(self: _RoDbVersionWatcher) -> None:
        closed_watchers.append(self)
        orig_close(self)

    monkeypatch.setattr(_RoDbVersionWatcher, "close", _spy_close)

    async def _not_disconnected() -> bool:
        return False

    gen = stream_lab_events(
        paths,
        is_disconnected=_not_disconnected,
        stop_signal=threading.Event(),
        poll_interval_s=0.02,
        keepalive_interval_s=60.0,
    )
    first_chunk = await asyncio.wait_for(anext(gen), timeout=5.0)
    assert first_chunk.startswith(":") or first_chunk.startswith("event:")

    loop = asyncio.get_running_loop()

    def _raise_shutdown(*_args: Any, **_kwargs: Any) -> Any:
        raise RuntimeError("cannot schedule new futures after shutdown")

    monkeypatch.setattr(loop, "run_in_executor", _raise_shutdown)
    await gen.aclose()

    assert len(closed_watchers) == 2
    assert all(w._closed for w in closed_watchers)
