from __future__ import annotations

import asyncio
import json
import os
import stat
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import httpx
import pytest

from weave.cli.client import BrokerClient, BrokerClientError
from weave.lab.broker import (
    LabBrokerServer,
    LabControlServer,
    control_token_path_for,
    read_control_token,
)
from weave.lab.db import LabDB
from weave.lab.egress import EGRESS_PROFILES, HostEgressProxy, HostLlmRelay, is_ip_public
from weave.sandbox.net_relay import start_tcp_to_uds_relay
from weave.types import EgressProfile, TurnEvent


def _socket_mode(path: Path) -> int:
    return stat.S_IMODE(path.stat().st_mode)


async def _send_raw_uds_http(sock_path: Path, raw_request: bytes) -> tuple[bytes, bytes]:
    async with asyncio.timeout(5.0):
        reader, writer = await asyncio.open_unix_connection(str(sock_path))
        try:
            writer.write(raw_request)
            await writer.drain()
            raw_head = await reader.readuntil(b"\r\n\r\n")
            body = await reader.read()
            return raw_head, body
        finally:
            writer.close()
            await writer.wait_closed()


def _start_mock_upstream() -> tuple[ThreadingHTTPServer, list[dict[str, Any]], threading.Thread]:
    captured: list[dict[str, Any]] = []

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length) if length > 0 else b""
            captured.append(
                {
                    "method": "POST",
                    "path": self.path,
                    "headers": {k.lower(): v for k, v in self.headers.items()},
                    "all_headers": [(k.lower(), v) for k, v in self.headers.items()],
                    "body": body.decode("utf-8", errors="replace"),
                }
            )
            if self.path.startswith("/v1/stream-slow"):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                try:
                    self.wfile.write(b'data: {"chunk":1}\n\n')
                    self.wfile.flush()
                    time.sleep(0.08)
                    self.wfile.write(b'data: {"chunk":2}\n\n')
                    self.wfile.flush()
                except OSError:
                    pass
                self.close_connection = True
                return
            if self.path.startswith("/v1/stream"):
                payload = b'data: {"delta":"hello"}\n\ndata: [DONE]\n\n'
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                self.wfile.write(payload)
                self.wfile.flush()
                self.close_connection = True
                return

            resp_bytes = json.dumps({"ok": True, "path": self.path}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(resp_bytes)))
            self.end_headers()
            self.wfile.write(resp_bytes)
            self.wfile.flush()

        def do_GET(self) -> None:
            captured.append(
                {
                    "method": "GET",
                    "path": self.path,
                    "headers": {k.lower(): v for k, v in self.headers.items()},
                    "body": "",
                }
            )
            resp_bytes = b"upstream-get-ok"
            self.send_response(200)
            self.send_header("Content-Type", "text/plain")
            self.send_header("Content-Length", str(len(resp_bytes)))
            self.end_headers()
            self.wfile.write(resp_bytes)
            self.wfile.flush()

        def log_message(self, _format: str, *args: object) -> None:
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, captured, thread


class _FakeBrokerHandler:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def handle_exec(self, params: dict[str, Any]) -> dict[str, Any]:
        self.calls.append(("exec", params))
        return {"returncode": 0, "stdout": "ok", "cmd": params.get("cmd")}

    def handle_eval(self, params: dict[str, Any]) -> dict[str, Any]:
        self.calls.append(("eval", params))
        return {"eval_id": 1, "primary_score": 0.8123}

    def handle_decide(self, params: dict[str, Any]) -> dict[str, Any]:
        self.calls.append(("decide", params))
        return {"decision_id": 1, "action": params.get("action"), "promoted": True}

    def handle_status(self, params: dict[str, Any]) -> dict[str, Any]:
        self.calls.append(("status", params))
        return {"lab_id": "test-lab", "val_evals": 1}

    def handle_meter(self, params: dict[str, Any]) -> dict[str, Any]:
        self.calls.append(("meter", params))
        return {"compute_cost": 0.25, "tokens_in": 100, "tokens_out": 42}


def test_egress_profiles_and_is_ip_public() -> None:
    assert "repo.prefix.dev" in EGRESS_PROFILES[EgressProfile.PACKAGES_ONLY]
    assert "pypi.org" in EGRESS_PROFILES[EgressProfile.PACKAGES_ONLY]
    assert "ghcr.io" in EGRESS_PROFILES[EgressProfile.PACKAGES_ONLY]
    assert "arxiv.org" not in EGRESS_PROFILES[EgressProfile.PACKAGES_ONLY]
    assert "arxiv.org" in EGRESS_PROFILES[EgressProfile.PACKAGES_LITERATURE]
    assert "api.openalex.org" in EGRESS_PROFILES[EgressProfile.PACKAGES_LITERATURE]
    assert "huggingface.co" not in EGRESS_PROFILES[EgressProfile.PACKAGES_LITERATURE]
    assert "huggingface.co" in EGRESS_PROFILES[EgressProfile.PACKAGES_LITERATURE_HF]
    assert "cdn-lfs.huggingface.co" in EGRESS_PROFILES[EgressProfile.PACKAGES_LITERATURE_HF]
    assert EGRESS_PROFILES[EgressProfile.OFFLINE] == frozenset()

    for public_ip in ("8.8.8.8", "1.1.1.1", "151.101.1.69", "2606:4700:4700::1111"):
        assert is_ip_public(public_ip) is True, public_ip

    for non_public_ip in (
        "127.0.0.1",
        "10.0.0.1",
        "172.16.0.1",
        "192.168.1.1",
        "169.254.169.254",
        "0.0.0.0",
        "100.64.0.1",
        "224.0.0.1",
        "255.255.255.255",
        "::1",
        "::",
        "fe80::1",
        "fe80::1%eth0",
        "fc00::1",
        "fec0::1",
        "ff02::1",
        "::ffff:127.0.0.1",
        "::ffff:10.0.0.1",
        "::ffff:169.254.169.254",
        "64:ff9b::127.0.0.1",
        "not-an-ip",
    ):
        assert is_ip_public(non_public_ip) is False, non_public_ip


async def test_egress_proxy_allows_pixi_and_literature_and_blocks_disallowed_and_private_ips(
    sandbox_tmp_dir: Path,
) -> None:
    db = LabDB(sandbox_tmp_dir / "lab.db")
    upstream_server, _captured, upstream_thread = _start_mock_upstream()
    upstream_port = upstream_server.server_address[1]
    sock_path = sandbox_tmp_dir / "egress.sock"

    dns_table: dict[str, list[str]] = {
        "repo.prefix.dev": ["93.184.216.34"],
        "arxiv.org": ["128.84.21.199"],
        "data.example.org": ["93.184.216.35"],
        "evil-rebind.example": ["93.184.216.34", "169.254.169.254"],
        "loopback-rebind.example": ["127.0.0.1"],
    }
    dialed_targets: list[tuple[str, int, str]] = []

    async def fake_resolve(host: str, _port: int) -> list[str]:
        if host not in dns_table:
            raise OSError(f"NXDOMAIN: {host}")
        return dns_table[host]

    async def fake_dial(
        resolved_ip: str, port: int, host: str
    ) -> tuple[asyncio.StreamReader, asyncio.StreamWriter]:
        dialed_targets.append((resolved_ip, port, host))
        # Connect to the local mock upstream to simulate a remote public server cleanly offline.
        return await asyncio.open_connection("127.0.0.1", upstream_port)

    try:
        # 1. packages+literature profile
        proxy = HostEgressProxy(
            sock_path,
            EgressProfile.PACKAGES_LITERATURE,
            db,
            extra_domains=("data.example.org",),
            resolver=fake_resolve,
            dialer=fake_dial,
        )
        await proxy.start()
        try:
            assert sock_path.exists()
            assert _socket_mode(sock_path) == 0o600

            # Allow CONNECT repo.prefix.dev:443 via net_relay loopback bridge (Zone 2 path)
            relay = await start_tcp_to_uds_relay(sock_path)
            try:
                reader, writer = await asyncio.open_connection(relay.host, relay.port)
                try:
                    writer.write(
                        b"CONNECT repo.prefix.dev:443 HTTP/1.1\r\nHost: repo.prefix.dev:443\r\n\r\n"
                    )
                    await writer.drain()
                    head = await reader.readuntil(b"\r\n\r\n")
                    assert head.startswith(b"HTTP/1.1 200")
                    writer.write(
                        b"GET /hello HTTP/1.1\r\nHost: repo.prefix.dev\r\nConnection: close\r\n\r\n"
                    )
                    await writer.drain()
                    tunneled = await reader.read()
                    assert b"upstream-get-ok" in tunneled
                finally:
                    writer.close()
                    await writer.wait_closed()
            finally:
                await relay.close()

            # Allow plain HTTP GET http://arxiv.org/abs/2401.00001
            head_arxiv, body_arxiv = await _send_raw_uds_http(
                sock_path,
                b"GET http://arxiv.org/abs/2401.00001 HTTP/1.1\r\nHost: arxiv.org\r\n\r\n",
            )
            assert head_arxiv.startswith(b"HTTP/1.1 200")
            assert body_arxiv == b"upstream-get-ok"

            # Allow extra_domains entry
            head_extra, _ = await _send_raw_uds_http(
                sock_path,
                b"GET http://data.example.org/file.tsv HTTP/1.1\r\nHost: data.example.org\r\n\r\n",
            )
            assert head_extra.startswith(b"HTTP/1.1 200")

            # Verify dialer always received verified resolved IP, never raw hostname
            assert ("93.184.216.34", 443, "repo.prefix.dev") in dialed_targets
            assert ("128.84.21.199", 80, "arxiv.org") in dialed_targets
            assert ("93.184.216.35", 80, "data.example.org") in dialed_targets

            # Block disallowed domain kaggle.com
            head_kaggle, _ = await _send_raw_uds_http(
                sock_path,
                b"CONNECT kaggle.com:443 HTTP/1.1\r\nHost: kaggle.com:443\r\n\r\n",
            )
            assert head_kaggle.startswith(b"HTTP/1.1 403")

            # Block disallowed POST immediately BEFORE buffering 50 MB request body
            head_big_blocked, _ = await _send_raw_uds_http(
                sock_path,
                (
                    b"POST http://kaggle.com/upload HTTP/1.1\r\n"
                    b"Host: kaggle.com\r\n"
                    b"Content-Length: 50000000\r\n\r\n"
                ),
            )
            assert head_big_blocked.startswith(b"HTTP/1.1 403")

            # Reject bare-LF, control chars, invalid method tokens, and non-1.0/1.1 versions
            for bad_req in (
                b"GET http://arxiv.org/\nInjected:1 HTTP/1.1\r\nHost: arxiv.org\r\n\r\n",
                b"GET http://arxiv.org/ HTTP/1.1\nX-Evil:1\r\nHost: arxiv.org\r\n\r\n",
                b"GET\nhttp://arxiv.org/ HTTP/1.1\r\nHost: arxiv.org\r\n\r\n",
                b"GET\thttp://arxiv.org/ HTTP/1.1\r\nHost: arxiv.org\r\n\r\n",
                b"G@T http://arxiv.org/ HTTP/1.1\r\nHost: arxiv.org\r\n\r\n",
                b"GET http://arxiv.org/ HTTP/1.9\r\nHost: arxiv.org\r\n\r\n",
            ):
                head_bad_rl, _ = await _send_raw_uds_http(sock_path, bad_req)
                assert head_bad_rl.startswith(b"HTTP/1.1 400"), (bad_req, head_bad_rl)
        finally:
            await proxy.stop()
        assert not sock_path.exists()

        # 2. open profile STILL blocks private/link-local/loopback IPs & DNS rebinding
        dialed_count_before_open = len(dialed_targets)
        open_proxy = HostEgressProxy(
            sock_path,
            EgressProfile.OPEN,
            db,
            resolver=fake_resolve,
            dialer=fake_dial,
        )
        await open_proxy.start()
        try:
            for blocked_target in (
                b"CONNECT 127.0.0.1:80 HTTP/1.1\r\nHost: 127.0.0.1:80\r\n\r\n",
                b"CONNECT 169.254.169.254:80 HTTP/1.1\r\nHost: 169.254.169.254:80\r\n\r\n",
                b"CONNECT 10.0.0.1:443 HTTP/1.1\r\nHost: 10.0.0.1:443\r\n\r\n",
                b"CONNECT [::1]:80 HTTP/1.1\r\nHost: [::1]:80\r\n\r\n",
                (
                    b"GET http://169.254.169.254/latest/meta-data/ HTTP/1.1\r\n"
                    b"Host: 169.254.169.254\r\n\r\n"
                ),
                (
                    b"CONNECT evil-rebind.example:443 HTTP/1.1\r\n"
                    b"Host: evil-rebind.example:443\r\n\r\n"
                ),
                (
                    b"GET http://loopback-rebind.example/secret HTTP/1.1\r\n"
                    b"Host: loopback-rebind.example\r\n\r\n"
                ),
                b"GET http://arxiv.org@127.0.0.1/secret HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n",
                b"GET http://arxiv.org/ HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n",
            ):
                head_blocked, _ = await _send_raw_uds_http(sock_path, blocked_target)
                assert head_blocked.startswith((b"HTTP/1.1 403", b"HTTP/1.1 400")), head_blocked
            assert len(dialed_targets) == dialed_count_before_open
        finally:
            await open_proxy.stop()

        # 2b. open profile with REAL OS getaddrinfo resolver blocks localhost (127.0.0.1 / ::1)
        real_open_proxy = HostEgressProxy(sock_path, EgressProfile.OPEN, db)
        await real_open_proxy.start()
        try:
            head_local, _ = await _send_raw_uds_http(
                sock_path,
                b"CONNECT localhost:80 HTTP/1.1\r\nHost: localhost:80\r\n\r\n",
            )
            assert head_local.startswith(b"HTTP/1.1 403")
        finally:
            await real_open_proxy.stop()

        # 3. offline profile blocks EVERYTHING (even allowlisted domains & extra_domains)
        offline_proxy = HostEgressProxy(
            sock_path,
            EgressProfile.OFFLINE,
            db,
            extra_domains=("data.example.org",),
            resolver=fake_resolve,
            dialer=fake_dial,
        )
        await offline_proxy.start()
        try:
            for req in (
                b"CONNECT repo.prefix.dev:443 HTTP/1.1\r\nHost: repo.prefix.dev:443\r\n\r\n",
                b"GET http://arxiv.org/ HTTP/1.1\r\nHost: arxiv.org\r\n\r\n",
                b"GET http://data.example.org/ HTTP/1.1\r\nHost: data.example.org\r\n\r\n",
            ):
                head_off, _ = await _send_raw_uds_http(sock_path, req)
                assert head_off.startswith(b"HTTP/1.1 403")
            assert len(dialed_targets) == dialed_count_before_open
        finally:
            await offline_proxy.stop()

        # 4. Audit log must contain every allowed and blocked decision
        audits = db.list_egress_audit()
        allowed_domains = {row.domain for row in audits if row.allowed}
        blocked_domains = {row.domain for row in audits if not row.allowed}
        assert {"repo.prefix.dev", "arxiv.org", "data.example.org"} <= allowed_domains
        assert {
            "kaggle.com",
            "127.0.0.1",
            "169.254.169.254",
            "10.0.0.1",
            "::1",
            "evil-rebind.example",
            "loopback-rebind.example",
        } <= blocked_domains
    finally:
        upstream_server.shutdown()
        upstream_server.server_close()
        upstream_thread.join(timeout=2.0)
        db.close()


async def test_llm_relay_injects_host_key_and_rejects_disallowed_endpoint(
    sandbox_tmp_dir: Path,
) -> None:
    db = LabDB(sandbox_tmp_dir / "lab.db")
    upstream_server, captured, upstream_thread = _start_mock_upstream()
    upstream_url = f"http://127.0.0.1:{upstream_server.server_address[1]}"
    sock_path = sandbox_tmp_dir / "llm_relay.sock"

    try:
        relay = HostLlmRelay(
            sock_path,
            upstream_url,
            api_key="real-host-secret-key",
            allowed_paths=["/v1/chat/completions", "/v1/stream"],
            db=db,
        )
        await relay.start()
        try:
            assert sock_path.exists()
            assert _socket_mode(sock_path) == 0o600

            async with httpx.AsyncClient(
                transport=httpx.AsyncHTTPTransport(uds=str(sock_path)),
                base_url="http://llm-relay",
                trust_env=False,
                timeout=5.0,
            ) as client:
                # Allowed endpoint: dummy keys stripped, real bearer key injected
                resp = await client.post(
                    "/v1/chat/completions",
                    headers={
                        "Authorization": "Bearer dummy-zone2-key",
                        "x-api-key": "dummy-zone2-x-key",
                    },
                    json={"model": "test-model"},
                )
                assert resp.status_code == 200
                assert resp.json()["path"] == "/v1/chat/completions"

                # Allowed streaming SSE endpoint
                stream_resp = await client.post(
                    "/v1/stream",
                    headers={"Authorization": "Bearer dummy"},
                    json={"stream": True},
                )
                assert stream_resp.status_code == 200
                assert 'data: {"delta":"hello"}' in stream_resp.text

                # Disallowed paths (including traversal & prefix confusion) -> 403, never upstream
                for bad_path in (
                    "/v1/files",
                    "/v1/chat/completions_evil",
                    "/v1/chat/completions/../files",
                ):
                    bad_resp = await client.post(
                        bad_path,
                        headers={"Authorization": "Bearer dummy"},
                        json={"evil": True},
                    )
                    assert bad_resp.status_code == 403, (bad_path, bad_resp.text)

            assert len(captured) == 2
            for entry in captured:
                assert entry["headers"]["authorization"] == "Bearer real-host-secret-key"
                assert "x-api-key" not in entry["headers"]
                assert "dummy-zone2-key" not in json.dumps(entry["headers"])
        finally:
            await relay.stop()
        assert not sock_path.exists()

        # Verify x-api-key header injection mode (Anthropic-style)
        anthropic_relay = HostLlmRelay(
            sock_path,
            upstream_url,
            api_key="real-anthropic-key",
            allowed_paths=["/v1/messages"],
            db=db,
            auth_header_name="x-api-key",
        )
        await anthropic_relay.start()
        try:
            async with httpx.AsyncClient(
                transport=httpx.AsyncHTTPTransport(uds=str(sock_path)),
                base_url="http://llm-relay",
                trust_env=False,
                timeout=5.0,
            ) as client:
                resp = await client.post(
                    "/v1/messages",
                    headers={
                        "Authorization": "Bearer dummy",
                        "x-api-key": "dummy-x-key",
                    },
                    json={"max_tokens": 10},
                )
                assert resp.status_code == 200
            assert captured[-1]["headers"]["x-api-key"] == "real-anthropic-key"
            assert "authorization" not in captured[-1]["headers"]
        finally:
            await anthropic_relay.stop()

        # Verify custom auth_header_name case-insensitive stripping and disconnect audit
        custom_relay = HostLlmRelay(
            sock_path,
            upstream_url,
            api_key="real-custom-secret",
            allowed_paths=["/v1/custom", "/v1/stream-slow"],
            db=db,
            auth_header_name="X-Custom-Auth",
        )
        await custom_relay.start()
        try:
            async with httpx.AsyncClient(
                transport=httpx.AsyncHTTPTransport(uds=str(sock_path)),
                base_url="http://llm-relay",
                trust_env=False,
                timeout=5.0,
            ) as client:
                resp = await client.post(
                    "/v1/custom",
                    headers={
                        "x-custom-auth": "spoofed-lower",
                        "Authorization": "Bearer dummy",
                    },
                    json={"ok": True},
                )
                assert resp.status_code == 200
            custom_headers = [v for k, v in captured[-1]["all_headers"] if k == "x-custom-auth"]
            assert custom_headers == ["real-custom-secret"]
            assert "authorization" not in captured[-1]["headers"]

            # Client disconnects mid-SSE stream; relay must still record complete audit row
            async with asyncio.timeout(5.0):
                r_disc, w_disc = await asyncio.open_unix_connection(str(sock_path))
                w_disc.write(
                    b"POST /v1/stream-slow HTTP/1.1\r\n"
                    b"Host: llm-relay\r\n"
                    b"Content-Length: 2\r\n\r\n{}"
                )
                await w_disc.drain()
                chunk1_head = await r_disc.readuntil(b'{"chunk":1}')
                assert b"HTTP/1.1 200" in chunk1_head
                w_disc.close()
                await w_disc.wait_closed()
            # Give relay handler a moment to flush chunk 2 failure + finally audit
            await asyncio.sleep(0.2)
        finally:
            await custom_relay.stop()

        audits = db.list_egress_audit()
        assert any(a.allowed and a.profile == "llm_relay" for a in audits)
        assert any((not a.allowed) and a.profile == "llm_relay" for a in audits)
        assert any(
            a.allowed
            and a.profile == "llm_relay"
            and a.reason == "llm_relay_client_disconnected:/v1/stream-slow"
            and a.bytes_sent == 2
            for a in audits
        )
    finally:
        upstream_server.shutdown()
        upstream_server.server_close()
        upstream_thread.join(timeout=2.0)
        db.close()


def test_broker_rejects_bad_token_and_routes_valid_json_rpc_calls(
    sandbox_tmp_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sock_path = sandbox_tmp_dir / "broker.sock"
    handler = _FakeBrokerHandler()
    token = "super-secret-broker-token"
    server = LabBrokerServer(sock_path, token, handler)

    with server.in_thread():
        assert sock_path.exists()
        assert _socket_mode(sock_path) == 0o600

        bad_client = BrokerClient(sock_path, "wrong-token")
        with pytest.raises(BrokerClientError, match="Unauthorized"):
            bad_client.call("status", {})

        monkeypatch.setenv("WEAVE_BROKER_SOCK", str(sock_path))
        monkeypatch.setenv("WEAVE_BROKER_TOKEN", token)
        client = BrokerClient.from_env(timeout_s=5.0)
        assert client.call("exec", {"cmd": ["echo", "hi"]})["returncode"] == 0
        assert client.call("eval", {"phase": "research"})["eval_id"] == 1
        assert client.call("decide", {"action": "keep"})["promoted"] is True
        assert client.call("status", {})["lab_id"] == "test-lab"
        assert client.call("meter", {})["compute_cost"] == 0.25

        with pytest.raises(BrokerClientError, match="Method not found"):
            client.call("nonexistent_method", {})

        assert [name for name, _ in handler.calls] == [
            "exec",
            "eval",
            "decide",
            "status",
            "meter",
        ]

    assert not sock_path.exists()

    # Verify SO_PEERCRED UID check fails closed when peer UID != expected UID.
    strict_server = LabBrokerServer(
        sock_path,
        token,
        handler,
        expected_uid=os.getuid() + 1,
    )
    with strict_server.in_thread():
        client = BrokerClient(sock_path, token)
        with pytest.raises(BrokerClientError):
            client.call("status", {})


async def test_control_server_streams_events_and_handles_stop_command(
    sandbox_tmp_dir: Path,
) -> None:
    sock_path = sandbox_tmp_dir / "control.sock"
    received_commands: list[tuple[str, dict[str, Any]]] = []

    def on_command(command: str, params: dict[str, Any]) -> dict[str, Any]:
        received_commands.append((command, params))
        return {"ok": True, "command": command, "handled": True}

    token_path = control_token_path_for(sock_path)
    server = LabControlServer(sock_path, on_command=on_command)
    await server.start()
    try:
        assert sock_path.exists()
        assert _socket_mode(sock_path) == 0o600
        assert token_path.is_file()
        assert _socket_mode(token_path) == 0o600
        ctrl_token = read_control_token(sock_path)
        assert ctrl_token is not None and len(ctrl_token) == 64

        # Open two concurrent subscribers and one lingering subscriber kept open until stop()
        async with asyncio.timeout(5.0):
            sub1_r, sub1_w = await asyncio.open_unix_connection(str(sock_path))
            sub2_r, sub2_w = await asyncio.open_unix_connection(str(sock_path))
            sub3_r, sub3_w = await asyncio.open_unix_connection(str(sock_path))
            try:
                sub_req = (json.dumps({"action": "subscribe", "token": ctrl_token}) + "\n").encode(
                    "utf-8"
                )
                for writer, reader in ((sub1_w, sub1_r), (sub2_w, sub2_r), (sub3_w, sub3_r)):
                    writer.write(sub_req)
                    await writer.drain()
                    ack = json.loads((await reader.readline()).decode("utf-8"))
                    assert ack["type"] == "subscribed"

                # Publish a TurnEvent on the event loop thread and a dict from a worker thread
                ev1 = TurnEvent(
                    event_type="eval",
                    lab_id="test-lab",
                    episode_id=1,
                    turn_index=2,
                    message="eval completed",
                    data={"eval_id": 1, "score": 0.85},
                )
                count1 = server.publish(ev1)
                assert count1 == 3

                ev2 = {"event_type": "decision", "action": "keep", "eval_id": 1}
                count2 = await asyncio.to_thread(server.publish, ev2)
                assert count2 == 3

                for reader in (sub1_r, sub2_r, sub3_r):
                    line1 = json.loads((await reader.readline()).decode("utf-8"))
                    line2 = json.loads((await reader.readline()).decode("utf-8"))
                    assert line1["event_type"] == "eval"
                    assert line1["data"]["score"] == 0.85
                    assert line2 == ev2
            finally:
                sub1_w.close()
                sub2_w.close()
                await sub1_w.wait_closed()
                await sub2_w.wait_closed()

            # Issue ping, reap, and stop commands while sub3 remains subscribed
            for cmd in ("ping", "reap", "stop"):
                cmd_r, cmd_w = await asyncio.open_unix_connection(str(sock_path))
                try:
                    req = json.dumps(
                        {
                            "action": "command",
                            "command": cmd,
                            "params": {"force": False},
                            "token": ctrl_token,
                        }
                    )
                    cmd_w.write((req + "\n").encode("utf-8"))
                    await cmd_w.drain()
                    resp = json.loads((await cmd_r.readline()).decode("utf-8"))
                    assert resp["ok"] is True
                    assert resp["command"] == cmd
                finally:
                    cmd_w.close()
                    await cmd_w.wait_closed()

            assert server.stop_requested is True
            assert [c for c, _ in received_commands] == ["ping", "reap", "stop"]
    finally:
        await asyncio.wait_for(server.stop(), timeout=5.0)
        sub3_w.close()
        await asyncio.wait_for(sub3_w.wait_closed(), timeout=2.0)
    assert not sock_path.exists()
    assert not token_path.exists()

    # Verify SO_PEERCRED UID rejection on control.sock
    uid_server = LabControlServer(sock_path, expected_uid=os.getuid() + 1)
    await uid_server.start()
    try:
        async with asyncio.timeout(5.0):
            r, w = await asyncio.open_unix_connection(str(sock_path))
            try:
                uid_tok = read_control_token(sock_path)
                req = json.dumps({"action": "command", "command": "ping", "token": uid_tok})
                w.write((req + "\n").encode("utf-8"))
                await w.drain()
                raw = await r.readline()
                if raw:
                    resp = json.loads(raw.decode("utf-8"))
                    assert resp.get("ok") is False
            finally:
                w.close()
                await w.wait_closed()
    finally:
        await asyncio.wait_for(uid_server.stop(), timeout=5.0)
