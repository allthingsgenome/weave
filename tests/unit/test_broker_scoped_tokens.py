"""Unit tests for role-scoped HMAC broker tokens and Zone 1 ContextVar auth transport."""

from __future__ import annotations

import asyncio
import hmac
import threading
import time
from collections.abc import Awaitable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError
from pathlib import Path
from typing import Any, cast

import pytest

from weave.cli.client import BrokerClient, BrokerClientError
from weave.lab.broker import (
    BrokerHandler,
    BrokerTokenContext,
    LabBrokerServer,
    broker_auth_scope,
    get_current_broker_auth,
)


def _ctx_payload(ctx: BrokerTokenContext | None) -> dict[str, Any]:
    return {
        "present": ctx is not None,
        "role": None if ctx is None else ctx.role,
        "branch_id": None if ctx is None else ctx.branch_id,
    }


class _SyncRecordingHandler:
    """Sync 6-method broker handler recording `get_current_broker_auth()` via `to_thread`."""

    def __init__(self, *, barrier: threading.Barrier | None = None) -> None:
        self._barrier = barrier
        self._lock = threading.Lock()
        self.calls: list[tuple[str, BrokerTokenContext | None, dict[str, Any]]] = []

    def _record(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        ctx_before = get_current_broker_auth()
        if self._barrier is not None:
            self._barrier.wait(timeout=5.0)
            time.sleep(0.01)
        ctx_after = get_current_broker_auth()
        assert ctx_before == ctx_after
        with self._lock:
            self.calls.append((method, ctx_after, dict(params)))
        return {"method": method, "auth": _ctx_payload(ctx_after), "params": params}

    def handle_exec(self, params: dict[str, Any]) -> dict[str, Any]:
        return self._record("exec", params)

    def handle_eval(self, params: dict[str, Any]) -> dict[str, Any]:
        return self._record("eval", params)

    def handle_decide(self, params: dict[str, Any]) -> dict[str, Any]:
        return self._record("decide", params)

    def handle_status(self, params: dict[str, Any]) -> dict[str, Any]:
        return self._record("status", params)

    def handle_meter(self, params: dict[str, Any]) -> dict[str, Any]:
        return self._record("meter", params)

    def handle_portfolio(self, params: dict[str, Any]) -> dict[str, Any]:
        return self._record("portfolio", params)


class _AsyncRecordingHandler:
    """Async 6-method broker handler verifying ContextVar isolation across awaits."""

    def __init__(self, *, wait_count: int = 0) -> None:
        self._wait_count = wait_count
        self._arrived = 0
        self._release_event: asyncio.Event | None = None
        self.calls: list[tuple[str, BrokerTokenContext | None, dict[str, Any]]] = []

    async def _record(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        ctx_before = get_current_broker_auth()
        if self._wait_count > 1:
            if self._release_event is None:
                self._release_event = asyncio.Event()
            self._arrived += 1
            if self._arrived >= self._wait_count:
                self._release_event.set()
            await asyncio.wait_for(self._release_event.wait(), timeout=5.0)
        await asyncio.sleep(0.01)
        ctx_after = get_current_broker_auth()
        assert ctx_before == ctx_after
        self.calls.append((method, ctx_after, dict(params)))
        return {"method": method, "auth": _ctx_payload(ctx_after), "params": params}

    async def handle_exec(self, params: dict[str, Any]) -> dict[str, Any]:
        return await self._record("exec", params)

    async def handle_eval(self, params: dict[str, Any]) -> dict[str, Any]:
        return await self._record("eval", params)

    async def handle_decide(self, params: dict[str, Any]) -> dict[str, Any]:
        return await self._record("decide", params)

    async def handle_status(self, params: dict[str, Any]) -> dict[str, Any]:
        return await self._record("status", params)

    async def handle_meter(self, params: dict[str, Any]) -> dict[str, Any]:
        return await self._record("meter", params)

    async def handle_portfolio(self, params: dict[str, Any]) -> dict[str, Any]:
        return await self._record("portfolio", params)


class _LegacyFiveMethodHandler:
    """Backwards-compatible 5-method handler without `handle_portfolio`."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, BrokerTokenContext | None]] = []

    def _record(self, method: str) -> dict[str, Any]:
        ctx = get_current_broker_auth()
        self.calls.append((method, ctx))
        return {"method": method, "auth": _ctx_payload(ctx)}

    def handle_exec(self, params: dict[str, Any]) -> dict[str, Any]:
        return self._record("exec")

    def handle_eval(self, params: dict[str, Any]) -> dict[str, Any]:
        return self._record("eval")

    def handle_decide(self, params: dict[str, Any]) -> dict[str, Any]:
        return self._record("decide")

    def handle_status(self, params: dict[str, Any]) -> dict[str, Any]:
        return self._record("status")

    def handle_meter(self, params: dict[str, Any]) -> dict[str, Any]:
        return self._record("meter")


def test_broker_token_context_validation() -> None:
    single = BrokerTokenContext(role="single")
    assert single.role == "single"
    assert single.branch_id is None

    coord = BrokerTokenContext(role="coordinator")
    assert coord.role == "coordinator"
    assert coord.branch_id is None

    branch = BrokerTokenContext(role="branch", branch_id="b1_unet")
    assert branch.role == "branch"
    assert branch.branch_id == "b1_unet"

    with pytest.raises(FrozenInstanceError):
        branch.branch_id = "b2"  # type: ignore[misc]

    for bad_branch_id in (None, "", "   ", " b1", "b1 ", "\tb1", "b1\n"):
        with pytest.raises(ValueError):
            BrokerTokenContext(role="branch", branch_id=bad_branch_id)

    for non_branch_role in ("single", "coordinator"):
        for unexpected_branch_id in ("b1", "", " "):
            with pytest.raises(ValueError):
                BrokerTokenContext(
                    role=cast(Any, non_branch_role),
                    branch_id=unexpected_branch_id,
                )

    with pytest.raises(ValueError):
        BrokerTokenContext(role=cast(Any, "admin"))


def test_broker_auth_scope_contextvar_nesting_and_cleanup() -> None:
    assert get_current_broker_auth() is None

    outer = BrokerTokenContext(role="coordinator")
    inner = BrokerTokenContext(role="branch", branch_id="b1")

    with broker_auth_scope(outer):
        assert get_current_broker_auth() == outer
        with broker_auth_scope(inner):
            assert get_current_broker_auth() == inner
        assert get_current_broker_auth() == outer

    assert get_current_broker_auth() is None

    with pytest.raises(RuntimeError, match="boom"), broker_auth_scope(inner):
        assert get_current_broker_auth() == inner
        raise RuntimeError("boom")

    assert get_current_broker_auth() is None


def test_token_registry_validation_and_constant_time_scan(
    sandbox_tmp_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sock_path = sandbox_tmp_dir / "broker.sock"
    server = LabBrokerServer(sock_path, "primary-tok", _LegacyFiveMethodHandler())

    # Duplicate primary token rejected even with a different role
    with pytest.raises(ValueError):
        server.register_token("primary-tok", BrokerTokenContext(role="coordinator"))

    # Empty or non-string tokens rejected
    with pytest.raises(ValueError):
        server.register_token("", BrokerTokenContext(role="coordinator"))
    with pytest.raises(ValueError):
        server.register_token(cast(Any, None), BrokerTokenContext(role="coordinator"))
    with pytest.raises(TypeError):
        server.register_token("bad-ctx-tok", cast(Any, {"role": "coordinator"}))

    coord_ctx = BrokerTokenContext(role="coordinator")
    b1_ctx = BrokerTokenContext(role="branch", branch_id="b1")
    b2_ctx = BrokerTokenContext(role="branch", branch_id="b2")
    server.register_token("coord-tok", coord_ctx)
    server.register_token("b1-tok", b1_ctx)
    server.register_token("b2-tok", b2_ctx)

    # Duplicate secondary token rejected
    with pytest.raises(ValueError):
        server.register_token("b1-tok", BrokerTokenContext(role="branch", branch_id="b3"))

    # Constant-time scan must check every registered token (no short-circuiting on first match)
    real_compare_digest = hmac.compare_digest
    compare_calls = 0

    def counting_compare(a: bytes, b: bytes) -> bool:
        nonlocal compare_calls
        compare_calls += 1
        return real_compare_digest(a, b)

    monkeypatch.setattr(hmac, "compare_digest", counting_compare)

    for raw_tok, expected in (
        ("primary-tok", BrokerTokenContext(role="single")),
        ("coord-tok", coord_ctx),
        ("b1-tok", b1_ctx),
        ("b2-tok", b2_ctx),
        ("unknown-tok", None),
        ("", None),
    ):
        compare_calls = 0
        assert server._authenticate_token(raw_tok) == expected
        assert compare_calls == 4

    monkeypatch.setattr(hmac, "compare_digest", real_compare_digest)

    # Revocation returns True once, False afterwards, and allows clean re-registration
    assert server.revoke_token("nonexistent-tok") is False
    assert server.revoke_token("") is False
    assert server.revoke_token("\ud800") is False
    assert server._authenticate_token("\ud800") is None
    with pytest.raises(ValueError, match="UTF-8"):
        server.register_token("\ud800", BrokerTokenContext(role="coordinator"))
    assert server.revoke_token("b1-tok") is True
    assert server.revoke_token("b1-tok") is False
    assert server._authenticate_token("b1-tok") is None

    re_ctx = BrokerTokenContext(role="branch", branch_id="b1_v2")
    server.register_token("b1-tok", re_ctx)
    assert server._authenticate_token("b1-tok") == re_ctx


def test_primary_token_defaults_to_single_in_sync_and_async_handlers(
    sandbox_tmp_dir: Path,
) -> None:
    expected_auth = {"present": True, "role": "single", "branch_id": None}
    handlers: tuple[_SyncRecordingHandler | _AsyncRecordingHandler, ...] = (
        _SyncRecordingHandler(),
        _AsyncRecordingHandler(),
    )

    for idx, handler in enumerate(handlers):
        sock_path = sandbox_tmp_dir / f"broker_primary_{idx}.sock"
        server = LabBrokerServer(sock_path, "primary-secret", handler)
        with server.in_thread():
            client = BrokerClient(sock_path, "primary-secret", timeout_s=5.0)
            for method in ("exec", "eval", "decide", "status", "meter"):
                resp = client.call(method, {"probe": method})
                assert resp["method"] == method
                assert resp["auth"] == expected_auth
        assert get_current_broker_auth() is None

    # Also verify a sync method returning an awaitable sees auth both before and after await
    class _SyncReturningAwaitableHandler:
        def handle_exec(self, params: dict[str, Any]) -> dict[str, Any]:
            return {}

        def handle_eval(self, params: dict[str, Any]) -> dict[str, Any]:
            return {}

        def handle_decide(self, params: dict[str, Any]) -> dict[str, Any]:
            return {}

        def handle_status(self, params: dict[str, Any]) -> Awaitable[dict[str, Any]]:
            sync_ctx = get_current_broker_auth()

            async def _finish() -> dict[str, Any]:
                await asyncio.sleep(0.01)
                async_ctx = get_current_broker_auth()
                return {
                    "sync_auth": _ctx_payload(sync_ctx),
                    "async_auth": _ctx_payload(async_ctx),
                }

            return _finish()

        def handle_meter(self, params: dict[str, Any]) -> dict[str, Any]:
            return {}

    sock_await = sandbox_tmp_dir / "broker_sync_awaitable.sock"
    server_await = LabBrokerServer(sock_await, "primary-secret", _SyncReturningAwaitableHandler())
    with server_await.in_thread():
        client = BrokerClient(sock_await, "primary-secret", timeout_s=5.0)
        resp = client.call("status", {})
        assert resp["sync_auth"] == expected_auth
        assert resp["async_auth"] == expected_auth


def test_single_and_branch_tokens_rejected_on_portfolio_rpc(sandbox_tmp_dir: Path) -> None:
    handlers: tuple[_SyncRecordingHandler | _AsyncRecordingHandler, ...] = (
        _SyncRecordingHandler(),
        _AsyncRecordingHandler(),
    )
    for idx, handler in enumerate(handlers):
        sock_path = sandbox_tmp_dir / f"broker_reject_{idx}.sock"
        server = LabBrokerServer(sock_path, "single-tok", handler)
        server.register_token("branch-b1-tok", BrokerTokenContext(role="branch", branch_id="b1"))

        with server.in_thread():
            single_client = BrokerClient(sock_path, "single-tok", timeout_s=5.0)
            branch_client = BrokerClient(sock_path, "branch-b1-tok", timeout_s=5.0)

            with pytest.raises(BrokerClientError) as single_exc:
                single_client.call("portfolio", {"action": "summary"})
            assert single_exc.value.code == -32001
            assert "coordinator role required" in str(single_exc.value)

            with pytest.raises(BrokerClientError) as branch_exc:
                branch_client.call(
                    "portfolio",
                    {"action": "prune_branch", "role": "coordinator", "branch_id": None},
                )
            assert branch_exc.value.code == -32001
            assert "coordinator role required" in str(branch_exc.value)

            # Neither call ever reached handle_portfolio
            assert handler.calls == []


def test_coordinator_token_succeeds_on_portfolio_and_standard_rpcs(
    sandbox_tmp_dir: Path,
) -> None:
    expected_coord = {"present": True, "role": "coordinator", "branch_id": None}
    handlers: tuple[_SyncRecordingHandler | _AsyncRecordingHandler, ...] = (
        _SyncRecordingHandler(),
        _AsyncRecordingHandler(),
    )

    for idx, handler in enumerate(handlers):
        sock_path = sandbox_tmp_dir / f"broker_coord_{idx}.sock"
        server = LabBrokerServer(sock_path, "single-tok", handler)
        server.register_token("coord-tok", BrokerTokenContext(role="coordinator"))

        with server.in_thread():
            coord_client = BrokerClient(sock_path, "coord-tok", timeout_s=5.0)
            resp = coord_client.call("portfolio", {"action": "create_branch", "branch_id": "b1"})
            assert resp["method"] == "portfolio"
            assert resp["auth"] == expected_coord

            for method in ("exec", "eval", "decide", "status", "meter"):
                std_resp = coord_client.call(method, {"k": method})
                assert std_resp["method"] == method
                assert std_resp["auth"] == expected_coord


def test_concurrent_branch_tokens_isolated_across_sync_threads_and_async_tasks(
    sandbox_tmp_dir: Path,
) -> None:
    # 1. Sync handlers via `asyncio.to_thread` forced to overlap at a Barrier
    sync_handler = _SyncRecordingHandler(barrier=threading.Barrier(2))
    sync_sock = sandbox_tmp_dir / "broker_concurrent_sync.sock"
    sync_server = LabBrokerServer(sync_sock, "single-tok", sync_handler)
    sync_server.register_token("b1-tok", BrokerTokenContext(role="branch", branch_id="b1"))
    sync_server.register_token("b2-tok", BrokerTokenContext(role="branch", branch_id="b2"))

    with sync_server.in_thread():
        b1_client = BrokerClient(sync_sock, "b1-tok", timeout_s=5.0)
        b2_client = BrokerClient(sync_sock, "b2-tok", timeout_s=5.0)

        with ThreadPoolExecutor(max_workers=2) as pool:
            f1 = pool.submit(
                b1_client.call,
                "exec",
                {"branch_id": "b2", "role": "coordinator", "cmd": ["train_b1"]},
            )
            f2 = pool.submit(
                b2_client.call,
                "eval",
                {"branch_id": "b1", "role": "single", "phase": "research"},
            )
            r1 = f1.result(timeout=5.0)
            r2 = f2.result(timeout=5.0)

        assert r1["auth"] == {"present": True, "role": "branch", "branch_id": "b1"}
        assert r2["auth"] == {"present": True, "role": "branch", "branch_id": "b2"}

    # 2. Async handlers forced to overlap across an await boundary
    async_handler = _AsyncRecordingHandler(wait_count=2)
    async_sock = sandbox_tmp_dir / "broker_concurrent_async.sock"
    async_server = LabBrokerServer(async_sock, "single-tok", async_handler)
    async_server.register_token("b1-tok", BrokerTokenContext(role="branch", branch_id="b1"))
    async_server.register_token("b2-tok", BrokerTokenContext(role="branch", branch_id="b2"))

    with async_server.in_thread():
        b1_client = BrokerClient(async_sock, "b1-tok", timeout_s=5.0)
        b2_client = BrokerClient(async_sock, "b2-tok", timeout_s=5.0)

        with ThreadPoolExecutor(max_workers=2) as pool:
            f1 = pool.submit(b1_client.call, "exec", {"branch_id": "spoofed"})
            f2 = pool.submit(b2_client.call, "eval", {"branch_id": "spoofed"})
            r1 = f1.result(timeout=5.0)
            r2 = f2.result(timeout=5.0)

        assert r1["auth"] == {"present": True, "role": "branch", "branch_id": "b1"}
        assert r2["auth"] == {"present": True, "role": "branch", "branch_id": "b2"}

    # 3. High-concurrency mixed-role stress test (zero cross-contamination)
    burst_handler = _SyncRecordingHandler()
    burst_sock = sandbox_tmp_dir / "broker_burst.sock"
    burst_server = LabBrokerServer(burst_sock, "single-tok", burst_handler)
    burst_server.register_token("coord-tok", BrokerTokenContext(role="coordinator"))
    burst_server.register_token("b1-tok", BrokerTokenContext(role="branch", branch_id="b1"))
    burst_server.register_token("b2-tok", BrokerTokenContext(role="branch", branch_id="b2"))

    identities: list[tuple[str, str, dict[str, Any]]] = [
        ("single-tok", "status", {"present": True, "role": "single", "branch_id": None}),
        ("coord-tok", "portfolio", {"present": True, "role": "coordinator", "branch_id": None}),
        ("b1-tok", "exec", {"present": True, "role": "branch", "branch_id": "b1"}),
        ("b2-tok", "eval", {"present": True, "role": "branch", "branch_id": "b2"}),
    ]

    with burst_server.in_thread(), ThreadPoolExecutor(max_workers=8) as pool:
        futures = []
        for idx in range(40):
            tok, method, expected = identities[idx % len(identities)]
            client = BrokerClient(burst_sock, tok, timeout_s=5.0)
            fut = pool.submit(
                client.call,
                method,
                {"idx": idx, "branch_id": "wrong", "role": "coordinator"},
            )
            futures.append((fut, expected))
        for fut, expected in futures:
            resp = fut.result(timeout=10.0)
            assert resp["auth"] == expected


def test_revoking_branch_token_immediately_rejects_subsequent_calls(
    sandbox_tmp_dir: Path,
) -> None:
    sock_path = sandbox_tmp_dir / "broker_revoke.sock"
    handler = _SyncRecordingHandler()
    server = LabBrokerServer(sock_path, "single-tok", handler)
    server.register_token("b1-tok", BrokerTokenContext(role="branch", branch_id="b1"))
    server.register_token("b2-tok", BrokerTokenContext(role="branch", branch_id="b2"))

    with server.in_thread():
        b1_client = BrokerClient(sock_path, "b1-tok", timeout_s=5.0)
        b2_client = BrokerClient(sock_path, "b2-tok", timeout_s=5.0)
        single_client = BrokerClient(sock_path, "single-tok", timeout_s=5.0)

        assert b1_client.call("exec", {"step": 1})["auth"]["branch_id"] == "b1"
        assert b2_client.call("exec", {"step": 1})["auth"]["branch_id"] == "b2"

        assert server.revoke_token("b1-tok") is True
        assert server.revoke_token("b1-tok") is False

        with pytest.raises(BrokerClientError) as exc_info:
            b1_client.call("exec", {"step": 2})
        assert exc_info.value.code == -32001
        assert "Unauthorized" in str(exc_info.value)

        # Sibling branch and primary token remain unaffected
        assert b2_client.call("status", {})["auth"] == {
            "present": True,
            "role": "branch",
            "branch_id": "b2",
        }
        assert single_client.call("status", {})["auth"] == {
            "present": True,
            "role": "single",
            "branch_id": None,
        }


def test_legacy_five_method_handler_without_handle_portfolio_returns_32601(
    sandbox_tmp_dir: Path,
) -> None:
    legacy_handler = _LegacyFiveMethodHandler()
    assert isinstance(legacy_handler, BrokerHandler)

    sock_path = sandbox_tmp_dir / "broker_legacy.sock"
    server = LabBrokerServer(sock_path, "single-tok", legacy_handler)
    server.register_token("coord-tok", BrokerTokenContext(role="coordinator"))
    server.register_token("b1-tok", BrokerTokenContext(role="branch", branch_id="b1"))

    with server.in_thread():
        coord_client = BrokerClient(sock_path, "coord-tok", timeout_s=5.0)
        single_client = BrokerClient(sock_path, "single-tok", timeout_s=5.0)
        branch_client = BrokerClient(sock_path, "b1-tok", timeout_s=5.0)

        # Coordinator is authorized but legacy handler lacks `handle_portfolio` -> -32601
        with pytest.raises(BrokerClientError) as coord_exc:
            coord_client.call("portfolio", {"action": "summary"})
        assert coord_exc.value.code == -32601
        assert "Method not found" in str(coord_exc.value)

        # Non-coordinators are still rejected with -32001 BEFORE handler lookup
        for non_coord_client in (single_client, branch_client):
            with pytest.raises(BrokerClientError) as exc_info:
                non_coord_client.call("portfolio", {"action": "summary"})
            assert exc_info.value.code == -32001
            assert "coordinator role required" in str(exc_info.value)

        # Standard methods continue working for coordinator on the legacy handler
        resp = coord_client.call("status", {})
        assert resp["auth"] == {"present": True, "role": "coordinator", "branch_id": None}
