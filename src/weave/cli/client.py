"""Thin sandbox-side Unix domain socket JSON-RPC client for `broker.sock`."""

from __future__ import annotations

import itertools
import json
import os
import socket
from pathlib import Path
from typing import Any

from weave.types import canonical_json


class BrokerClientError(RuntimeError):
    """Raised when a broker UDS transport, authentication, or RPC invocation fails."""

    def __init__(
        self,
        message: str,
        *,
        code: int | None = None,
        error_type: str | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.error_type = error_type


class BrokerClient:
    """Synchronous UDS client talking newline-delimited JSON-RPC to `LabBrokerServer`."""

    def __init__(
        self,
        sock_path: Path | str,
        token: str,
        *,
        timeout_s: float | None = None,
    ) -> None:
        if not token or not isinstance(token, str):
            raise ValueError("BrokerClient token must be a non-empty string")
        self.sock_path = Path(sock_path)
        self._token = token
        self.timeout_s = timeout_s
        self._id_counter = itertools.count(1)

    @classmethod
    def from_env(cls, *, timeout_s: float | None = None) -> BrokerClient:
        """Construct a `BrokerClient` from `WEAVE_BROKER_SOCK` and `WEAVE_BROKER_TOKEN`."""
        sock_env = os.environ.get("WEAVE_BROKER_SOCK", "").strip()
        token_env = os.environ.get("WEAVE_BROKER_TOKEN", "")
        if not sock_env or not token_env:
            raise BrokerClientError(
                "Missing WEAVE_BROKER_SOCK or WEAVE_BROKER_TOKEN in environment"
            )
        return cls(Path(sock_env), token_env, timeout_s=timeout_s)

    def call(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        """Execute a single authenticated JSON-RPC call over UDS and return the result mapping."""
        if not method or not isinstance(method, str):
            raise ValueError("RPC method must be a non-empty string")
        req_id = next(self._id_counter)
        payload = {
            "jsonrpc": "2.0",
            "id": req_id,
            "method": method,
            "params": params if params is not None else {},
            "token": self._token,
        }
        wire_bytes = (canonical_json(payload) + "\n").encode("utf-8")

        try:
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
                sock.settimeout(self.timeout_s)
                sock.connect(str(self.sock_path))
                sock.sendall(wire_bytes)
                with sock.makefile("r", encoding="utf-8") as reader:
                    raw_line = reader.readline()
        except OSError as exc:
            raise BrokerClientError(
                f"Broker UDS request to {self.sock_path} failed: {exc}"
            ) from exc

        if not raw_line:
            raise BrokerClientError(f"Broker closed connection without response ({method})")

        try:
            resp = json.loads(raw_line)
        except json.JSONDecodeError as exc:
            raise BrokerClientError(f"Invalid JSON response from broker: {exc}") from exc

        if not isinstance(resp, dict):
            raise BrokerClientError("Malformed JSON-RPC response from broker")

        error = resp.get("error")
        if error is not None:
            if isinstance(error, dict):
                msg = str(error.get("message", "Unknown broker error"))
                code_raw = error.get("code")
                code = int(code_raw) if isinstance(code_raw, int) else None
                data = error.get("data")
                err_type = (
                    str(data.get("type")) if isinstance(data, dict) and "type" in data else None
                )
                raise BrokerClientError(msg, code=code, error_type=err_type)
            raise BrokerClientError(str(error))

        if resp.get("id") != req_id:
            raise BrokerClientError(
                f"Mismatched JSON-RPC response id: expected {req_id!r}, got {resp.get('id')!r}"
            )
        result = resp.get("result")
        if not isinstance(result, dict):
            raise BrokerClientError(f"Expected JSON object result from broker, got {type(result)}")
        return result


__all__ = ["BrokerClient", "BrokerClientError"]
