"""Host-owned Zone 1 UDS JSON-RPC broker (`broker.sock`) and control pub/sub (`control.sock`)."""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import hmac
import inspect
import json
import os
import secrets
import socket
import stat
import threading
from collections.abc import Awaitable, Callable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

from weave.lab._uds import BaseUdsServer, verify_peer_uid
from weave.paths import (
    PathContainmentError,
    SymlinkViolationError,
    atomic_write_text,
    open_dir_nofollow,
)
from weave.types import TurnEvent, canonical_json

_METHOD_DISPATCH: dict[str, str] = {
    "exec": "handle_exec",
    "eval": "handle_eval",
    "decide": "handle_decide",
    "status": "handle_status",
    "meter": "handle_meter",
    "portfolio": "handle_portfolio",
}

_VALID_CONTROL_COMMANDS: frozenset[str] = frozenset({"ping", "stop", "reap", "steer"})
_CONTROL_TOKEN_FILENAME = "control.token"
_MAX_CONTROL_TOKEN_BYTES = 4096

ControlCommandHandler = Callable[
    [str, dict[str, Any]],
    dict[str, Any] | Awaitable[dict[str, Any]],
]


def control_token_path_for(sock_path: Path) -> Path:
    """Return the Zone 1 `0600` control token file path alongside `control.sock`."""
    return Path(sock_path).expanduser().parent / _CONTROL_TOKEN_FILENAME


def read_control_token(sock_path: Path) -> str | None:
    """Read the `0600` control token next to `sock_path` via `O_NOFOLLOW | O_NONBLOCK`."""
    token_path = control_token_path_for(sock_path)
    try:
        parent_fd = open_dir_nofollow(token_path.parent, create=False)
    except (OSError, SymlinkViolationError, PathContainmentError):
        return None
    try:
        try:
            fd = os.open(
                token_path.name,
                os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK,
                dir_fd=parent_fd,
            )
        except OSError:
            return None
        try:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode):
                return None
            chunks: list[bytes] = []
            remaining = _MAX_CONTROL_TOKEN_BYTES
            while remaining > 0:
                chunk = os.read(fd, min(1024, remaining))
                if not chunk:
                    break
                chunks.append(chunk)
                remaining -= len(chunk)
            raw = b"".join(chunks).decode("utf-8", errors="strict").strip()
            return raw if raw else None
        except (OSError, UnicodeDecodeError):
            return None
        finally:
            os.close(fd)
    finally:
        os.close(parent_fd)


@dataclass(frozen=True)
class BrokerTokenContext:
    """Zone 1 authenticated role and branch scope resolved from a broker HMAC token."""

    role: Literal["single", "coordinator", "branch"]
    branch_id: str | None = None

    def __post_init__(self) -> None:
        if self.role == "branch":
            if (
                not isinstance(self.branch_id, str)
                or not self.branch_id
                or self.branch_id != self.branch_id.strip()
            ):
                raise ValueError(
                    "BrokerTokenContext with role='branch' requires a non-empty stripped branch_id"
                )
        elif self.role in ("single", "coordinator"):
            if self.branch_id is not None:
                raise ValueError(
                    f"BrokerTokenContext with role={self.role!r} must have branch_id=None"
                )
        else:
            raise ValueError(f"Unsupported BrokerTokenContext role: {self.role!r}")


_CURRENT_BROKER_AUTH: contextvars.ContextVar[BrokerTokenContext | None] = contextvars.ContextVar(
    "weave_broker_auth",
    default=None,
)


def get_current_broker_auth() -> BrokerTokenContext | None:
    """Return the Zone 1 HMAC-authenticated broker token context for the active RPC."""
    return _CURRENT_BROKER_AUTH.get()


@contextlib.contextmanager
def broker_auth_scope(ctx: BrokerTokenContext | None) -> Iterator[None]:
    """Bind `ctx` into the Zone 1 broker auth ContextVar for the duration of a scope."""
    reset_token = _CURRENT_BROKER_AUTH.set(ctx)
    try:
        yield
    finally:
        _CURRENT_BROKER_AUTH.reset(reset_token)


class _MethodNotFoundError(LookupError):
    """Raised internally when a broker handler does not implement a dispatched RPC method."""


@runtime_checkable
class BrokerHandler(Protocol):
    """Zone 1 host handler protocol invoked by `LabBrokerServer`."""

    def handle_exec(self, params: dict[str, Any]) -> dict[str, Any] | Awaitable[dict[str, Any]]: ...

    def handle_eval(self, params: dict[str, Any]) -> dict[str, Any] | Awaitable[dict[str, Any]]: ...

    def handle_decide(
        self, params: dict[str, Any]
    ) -> dict[str, Any] | Awaitable[dict[str, Any]]: ...

    def handle_status(
        self, params: dict[str, Any]
    ) -> dict[str, Any] | Awaitable[dict[str, Any]]: ...

    def handle_meter(
        self, params: dict[str, Any]
    ) -> dict[str, Any] | Awaitable[dict[str, Any]]: ...


@runtime_checkable
class PortfolioBrokerHandler(BrokerHandler, Protocol):
    """Extended Zone 1 handler protocol adding Coordinator-only `handle_portfolio`."""

    def handle_portfolio(
        self, params: dict[str, Any]
    ) -> dict[str, Any] | Awaitable[dict[str, Any]]: ...


async def _write_json_line(writer: asyncio.StreamWriter, payload: Mapping[str, Any]) -> bool:
    """Write a canonical JSON line, returning False cleanly if the peer already disconnected."""
    encoded = (canonical_json(dict(payload)) + "\n").encode("utf-8")
    try:
        writer.write(encoded)
        await writer.drain()
    except (ConnectionResetError, BrokenPipeError, ConnectionAbortedError, OSError):
        return False
    return True


def _jsonrpc_error(req_id: Any, code: int, message: str, *, data: Any = None) -> dict[str, Any]:
    err: dict[str, Any] = {"code": code, "message": message}
    if data is not None:
        err["data"] = data
    return {"jsonrpc": "2.0", "id": req_id, "error": err}


class LabBrokerServer(BaseUdsServer):
    """Zone 1 UDS newline-delimited JSON-RPC broker verified by `SO_PEERCRED` + HMAC token."""

    def __init__(
        self,
        sock_path: Path,
        token: str,
        handler: BrokerHandler,
        *,
        expected_uid: int | None = None,
        max_line_bytes: int = 16 * 1024 * 1024,
        read_timeout_s: float = 30.0,
        max_concurrent_clients: int = 64,
    ) -> None:
        if not token or not isinstance(token, str):
            raise ValueError("LabBrokerServer token must be a non-empty string")
        if read_timeout_s <= 0.0:
            raise ValueError(f"read_timeout_s must be > 0, got {read_timeout_s}")
        super().__init__(
            sock_path,
            stream_limit=max_line_bytes,
            max_concurrent_clients=max_concurrent_clients,
        )
        self._token_lock = threading.RLock()
        self._tokens: list[tuple[bytes, BrokerTokenContext]] = []
        self._handler = handler
        self._expected_uid = os.getuid() if expected_uid is None else expected_uid
        self._read_timeout_s = float(read_timeout_s)
        self.register_token(token, BrokerTokenContext(role="single"))

    def register_token(self, token: str, ctx: BrokerTokenContext) -> None:
        """Register a role-scoped HMAC token on this broker server."""
        if not isinstance(token, str) or not token:
            raise ValueError("Broker token must be a non-empty string")
        if not isinstance(ctx, BrokerTokenContext):
            raise TypeError("Broker token context must be a BrokerTokenContext")
        try:
            token_bytes = token.encode("utf-8")
        except UnicodeEncodeError as exc:
            raise ValueError("Broker token must be valid UTF-8") from exc
        with self._token_lock:
            duplicate = False
            for existing_bytes, _ in self._tokens:
                if hmac.compare_digest(existing_bytes, token_bytes):
                    duplicate = True
            if duplicate:
                raise ValueError("Broker token is already registered")
            self._tokens.append((token_bytes, ctx))

    def revoke_token(self, token: str) -> bool:
        """Revoke a previously registered HMAC token, returning True if it was present."""
        if not isinstance(token, str) or not token:
            return False
        try:
            token_bytes = token.encode("utf-8")
        except UnicodeEncodeError:
            return False
        with self._token_lock:
            kept: list[tuple[bytes, BrokerTokenContext]] = []
            removed = False
            for existing_bytes, ctx in self._tokens:
                if hmac.compare_digest(existing_bytes, token_bytes):
                    removed = True
                else:
                    kept.append((existing_bytes, ctx))
            if removed:
                self._tokens = kept
            return removed

    def _authenticate_token(self, raw_token: str) -> BrokerTokenContext | None:
        """Resolve `raw_token` to its `BrokerTokenContext` via constant-time full scan."""
        if not isinstance(raw_token, str):
            return None
        try:
            raw_bytes = raw_token.encode("utf-8")
        except UnicodeEncodeError:
            return None
        with self._token_lock:
            snapshot = list(self._tokens)
        matched: BrokerTokenContext | None = None
        for token_bytes, ctx in snapshot:
            if hmac.compare_digest(raw_bytes, token_bytes):
                matched = ctx
        return matched

    async def _dispatch_method(self, attr_name: str, params: dict[str, Any]) -> dict[str, Any]:
        fn = getattr(self._handler, attr_name, None)
        if fn is None or not callable(fn):
            raise _MethodNotFoundError(attr_name)
        if inspect.iscoroutinefunction(fn):
            result = await fn(params)
        else:
            result = await asyncio.to_thread(fn, params)
            if inspect.isawaitable(result):
                result = await result
        if not isinstance(result, dict):
            raise TypeError(f"Broker handler {attr_name} must return a dict, got {type(result)}")
        return result

    async def _handle_client(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
    ) -> None:
        try:
            verify_peer_uid(writer, self._expected_uid)
        except PermissionError as exc:
            await _write_json_line(writer, _jsonrpc_error(None, -32001, str(exc)))
            return

        while True:
            try:
                raw_line = await asyncio.wait_for(
                    reader.readline(), timeout=self._read_timeout_s
                )
            except TimeoutError:
                await _write_json_line(
                    writer, _jsonrpc_error(None, -32700, "Request read timed out")
                )
                return
            except ValueError:
                await _write_json_line(
                    writer, _jsonrpc_error(None, -32700, "Request exceeds line limit")
                )
                return
            except OSError:
                return

            if not raw_line:
                return

            try:
                req = json.loads(raw_line.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                await _write_json_line(writer, _jsonrpc_error(None, -32700, "Invalid JSON"))
                return

            if not isinstance(req, dict):
                await _write_json_line(writer, _jsonrpc_error(None, -32600, "Invalid Request"))
                return

            req_id = req.get("id")
            raw_token = req.get("token")
            auth_ctx = self._authenticate_token(raw_token) if isinstance(raw_token, str) else None
            if auth_ctx is None:
                await _write_json_line(
                    writer,
                    _jsonrpc_error(req_id, -32001, "Unauthorized: invalid broker token"),
                )
                return

            method = req.get("method")
            if not isinstance(method, str) or method not in _METHOD_DISPATCH:
                if not await _write_json_line(
                    writer,
                    _jsonrpc_error(req_id, -32601, f"Method not found: {method!r}"),
                ):
                    return
                continue

            if method == "portfolio" and auth_ctx.role != "coordinator":
                await _write_json_line(
                    writer,
                    _jsonrpc_error(
                        req_id,
                        -32001,
                        "Unauthorized: coordinator role required for portfolio operations",
                    ),
                )
                return

            params = req.get("params")
            if params is None:
                params = {}
            if not isinstance(params, dict):
                if not await _write_json_line(
                    writer,
                    _jsonrpc_error(req_id, -32602, "Invalid params: expected JSON object"),
                ):
                    return
                continue

            try:
                with broker_auth_scope(auth_ctx):
                    result = await self._dispatch_method(_METHOD_DISPATCH[method], params)
            except _MethodNotFoundError:
                if not await _write_json_line(
                    writer,
                    _jsonrpc_error(req_id, -32601, f"Method not found: {method!r}"),
                ):
                    return
                continue
            except Exception as exc:
                if not await _write_json_line(
                    writer,
                    _jsonrpc_error(
                        req_id,
                        -32000,
                        str(exc),
                        data={"type": type(exc).__name__},
                    ),
                ):
                    return
                continue

            if not await _write_json_line(
                writer, {"jsonrpc": "2.0", "id": req_id, "result": result}
            ):
                return


class LabControlServer(BaseUdsServer):
    """Host-only UDS control server supporting live event streaming and Stop/Reap RPCs."""

    def __init__(
        self,
        sock_path: Path,
        *,
        auth_token: str | None = None,
        on_command: ControlCommandHandler | None = None,
        expected_uid: int | None = None,
        max_subscriber_queue: int = 1024,
        read_timeout_s: float = 30.0,
    ) -> None:
        if read_timeout_s <= 0.0:
            raise ValueError(f"read_timeout_s must be > 0, got {read_timeout_s}")
        if auth_token is not None:
            if (
                not isinstance(auth_token, str)
                or not auth_token
                or auth_token != auth_token.strip()
            ):
                raise ValueError(
                    "LabControlServer auth_token must be a non-empty stripped string"
                )
            try:
                auth_token.encode("utf-8")
            except UnicodeEncodeError as exc:
                raise ValueError("LabControlServer auth_token must be valid UTF-8") from exc
        super().__init__(sock_path)
        self._configured_auth_token = auth_token
        self._auth_token: str | None = auth_token
        self._auth_token_bytes: bytes | None = (
            auth_token.encode("utf-8") if auth_token is not None else None
        )
        self._token_path: Path | None = None
        self._on_command = on_command
        self._expected_uid = os.getuid() if expected_uid is None else expected_uid
        self._max_subscriber_queue = max_subscriber_queue
        self._read_timeout_s = float(read_timeout_s)
        self._subscribers: set[asyncio.Queue[str | None]] = set()
        self._sub_lock = threading.Lock()
        self._stop_requested = False
        self._stop_event: asyncio.Event | None = None

    @property
    def auth_token(self) -> str | None:
        """Return the active HMAC control token for this server."""
        return self._auth_token

    @property
    def token_path(self) -> Path:
        """Return the `0600` control token file path alongside `control.sock`."""
        return control_token_path_for(self.sock_path)

    @property
    def stop_requested(self) -> bool:
        """Return True after a `stop` control command has been received."""
        return self._stop_requested

    def _verify_auth_token(self, raw_token: Any) -> bool:
        expected = self._auth_token_bytes
        if expected is None or not isinstance(raw_token, str) or not raw_token:
            return False
        try:
            provided = raw_token.encode("utf-8")
        except UnicodeEncodeError:
            return False
        return hmac.compare_digest(provided, expected)

    def _unlink_token_file(self) -> None:
        token_path = self._token_path or control_token_path_for(self.sock_path)
        self._token_path = None
        try:
            parent_fd = open_dir_nofollow(token_path.parent, create=False)
        except (OSError, SymlinkViolationError, PathContainmentError):
            return
        try:
            try:
                st = os.lstat(token_path.name, dir_fd=parent_fd)
            except FileNotFoundError:
                return
            if not stat.S_ISLNK(st.st_mode) and not stat.S_ISDIR(st.st_mode):
                with contextlib.suppress(OSError):
                    os.unlink(token_path.name, dir_fd=parent_fd)
        finally:
            os.close(parent_fd)

    async def _on_before_start(self) -> None:
        self._stop_requested = False
        self._stop_event = asyncio.Event()
        token = (
            self._configured_auth_token
            if self._configured_auth_token is not None
            else secrets.token_hex(32)
        )
        token_path = control_token_path_for(self.sock_path)
        atomic_write_text(token_path, token + "\n", mode=0o600)
        self._auth_token = token
        self._auth_token_bytes = token.encode("utf-8")
        self._token_path = token_path

    async def _on_before_drain(self) -> None:
        with self._sub_lock:
            subscribers = list(self._subscribers)
        for queue in subscribers:
            self._push_to_queue(queue, None)

    async def _on_after_stop(self) -> None:
        self._unlink_token_file()
        if self._configured_auth_token is None:
            self._auth_token = None
            self._auth_token_bytes = None

    async def wait_stopped(self) -> None:
        """Suspend until a `stop` control command arrives."""
        if self._stop_event is None:
            self._stop_event = asyncio.Event()
        if self._stop_requested:
            return
        await self._stop_event.wait()

    @staticmethod
    def _push_to_queue(queue: asyncio.Queue[str | None], item: str | None) -> None:
        if queue.full():
            with contextlib.suppress(asyncio.QueueEmpty):
                queue.get_nowait()
        with contextlib.suppress(asyncio.QueueFull):
            queue.put_nowait(item)

    def _enqueue_all(self, line: str) -> None:
        with self._sub_lock:
            subscribers = list(self._subscribers)
        for queue in subscribers:
            self._push_to_queue(queue, line)

    def publish(self, event: TurnEvent | Mapping[str, Any]) -> int:
        """Broadcast a structured JSON event to all connected subscribers."""
        payload = event.model_dump(mode="json") if isinstance(event, TurnEvent) else dict(event)
        line = canonical_json(payload) + "\n"

        with self._sub_lock:
            subscriber_count = len(self._subscribers)

        loop = self._loop
        if loop is None or loop.is_closed():
            return 0

        try:
            running_loop = asyncio.get_running_loop()
        except RuntimeError:
            running_loop = None

        if running_loop is loop:
            self._enqueue_all(line)
        else:
            with contextlib.suppress(RuntimeError):
                loop.call_soon_threadsafe(self._enqueue_all, line)
        return subscriber_count

    async def _serve_subscriber(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
    ) -> None:
        queue: asyncio.Queue[str | None] = asyncio.Queue(maxsize=self._max_subscriber_queue)
        with self._sub_lock:
            self._subscribers.add(queue)
        eof_task = asyncio.create_task(reader.read(1))
        try:
            if not await _write_json_line(writer, {"type": "subscribed", "ok": True}):
                return
            while True:
                get_task = asyncio.create_task(queue.get())
                done, _ = await asyncio.wait(
                    {get_task, eof_task},
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if eof_task in done:
                    if not get_task.done():
                        get_task.cancel()
                        with contextlib.suppress(asyncio.CancelledError):
                            await get_task
                    if not eof_task.result():
                        return
                    eof_task = asyncio.create_task(reader.read(1))
                    if get_task not in done:
                        continue
                item = get_task.result()
                if item is None:
                    return
                writer.write(item.encode("utf-8"))
                await writer.drain()
        except OSError:
            return
        finally:
            if not eof_task.done():
                eof_task.cancel()
            await asyncio.gather(eof_task, return_exceptions=True)
            with self._sub_lock:
                self._subscribers.discard(queue)

    async def _run_command(self, command: str, params: dict[str, Any]) -> dict[str, Any]:
        if command not in _VALID_CONTROL_COMMANDS:
            return {"ok": False, "command": command, "error": f"Unknown command: {command}"}

        if command == "stop":
            self._stop_requested = True
            if self._stop_event is not None:
                self._stop_event.set()

        if self._on_command is None:
            return {"ok": True, "command": command}

        try:
            if inspect.iscoroutinefunction(self._on_command):
                resp = await self._on_command(command, params)
            else:
                resp = await asyncio.to_thread(self._on_command, command, params)
                if inspect.isawaitable(resp):
                    resp = await resp
        except Exception as exc:
            return {"ok": False, "command": command, "error": str(exc)}
        if not isinstance(resp, Mapping):
            return {
                "ok": False,
                "command": command,
                "error": f"Control handler returned invalid type: {type(resp).__name__}",
            }
        result = dict(resp)
        result.setdefault("ok", True)
        result.setdefault("command", command)
        return result

    async def _handle_client(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
    ) -> None:
        try:
            verify_peer_uid(writer, self._expected_uid)
        except PermissionError as exc:
            await _write_json_line(writer, {"ok": False, "error": str(exc)})
            return

        try:
            raw_line = await asyncio.wait_for(
                reader.readline(), timeout=self._read_timeout_s
            )
        except (TimeoutError, ValueError, OSError):
            return
        if not raw_line:
            return

        try:
            req = json.loads(raw_line.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            await _write_json_line(writer, {"ok": False, "error": "Invalid JSON request"})
            return

        if not isinstance(req, dict):
            await _write_json_line(writer, {"ok": False, "error": "Expected JSON object"})
            return

        if not self._verify_auth_token(req.get("token")):
            await _write_json_line(
                writer,
                {"ok": False, "error": "Unauthorized: invalid control token"},
            )
            return

        action = req.get("action") or req.get("op") or req.get("method")
        if action == "subscribe":
            await self._serve_subscriber(reader, writer)
            return

        command = req.get("command")
        if command is None and isinstance(action, str) and action in _VALID_CONTROL_COMMANDS:
            command = action
        if not isinstance(command, str):
            await _write_json_line(writer, {"ok": False, "error": "Missing command"})
            return

        raw_params = req.get("params")
        params = dict(raw_params) if isinstance(raw_params, dict) else {}
        response = await self._run_command(command, params)
        await _write_json_line(writer, response)


class LabControlClient:
    """Host-only synchronous UDS client for `control.sock` (`ping`, `stop`, `reap`, `steer`)."""

    def __init__(
        self,
        sock_path: Path,
        *,
        auth_token: str | None = None,
        timeout_s: float = 5.0,
    ) -> None:
        if auth_token is not None and (not isinstance(auth_token, str) or not auth_token):
            raise ValueError("LabControlClient auth_token must be a non-empty string")
        self.sock_path = Path(sock_path)
        self._auth_token = auth_token
        self.timeout_s = float(timeout_s)

    def send_command(
        self,
        command: str,
        params: Mapping[str, Any] | None = None,
        *,
        timeout_s: float | None = None,
    ) -> dict[str, Any]:
        """Send one control command over `control.sock`, returning a structured dict response."""
        if command not in _VALID_CONTROL_COMMANDS:
            return {"ok": False, "command": command, "error": f"Unknown command: {command}"}
        if not os.path.lexists(self.sock_path) or os.path.islink(self.sock_path):
            return {
                "ok": False,
                "command": command,
                "error": f"Control socket unavailable: {self.sock_path}",
            }
        eff_timeout = self.timeout_s if timeout_s is None else float(timeout_s)
        eff_token = (
            self._auth_token
            if self._auth_token is not None
            else read_control_token(self.sock_path)
        )
        payload: dict[str, Any] = {"command": command, "params": dict(params or {})}
        if eff_token is not None:
            payload["token"] = eff_token
        try:
            encoded = canonical_json(payload)
            req_line = (encoded + "\n").encode("utf-8")
        except Exception as exc:
            return {"ok": False, "command": command, "error": f"Invalid control params: {exc}"}

        try:
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
                sock.settimeout(eff_timeout)
                sock.connect(str(self.sock_path))
                sock.sendall(req_line)
                chunks: list[bytes] = []
                total = 0
                max_resp_bytes = 1024 * 1024
                while total < max_resp_bytes:
                    part = sock.recv(4096)
                    if not part:
                        break
                    chunks.append(part)
                    total += len(part)
                    if b"\n" in part:
                        break
                raw_line = b"".join(chunks).split(b"\n", 1)[0]
        except (OSError, TimeoutError) as exc:
            return {"ok": False, "command": command, "error": str(exc)}

        if not raw_line:
            return {
                "ok": False,
                "command": command,
                "error": "Empty response (EOF) from control.sock",
            }
        try:
            parsed = json.loads(raw_line.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            return {
                "ok": False,
                "command": command,
                "error": f"Malformed JSON response from control.sock: {exc}",
            }
        if not isinstance(parsed, dict):
            return {
                "ok": False,
                "command": command,
                "error": "Non-object response from control.sock",
            }
        result = dict(parsed)
        result.setdefault("command", command)
        return result

    def ping(self, *, timeout_s: float | None = None) -> dict[str, Any]:
        return self.send_command("ping", timeout_s=timeout_s)

    def stop(
        self, *, reason: str | None = None, timeout_s: float | None = None
    ) -> dict[str, Any]:
        params = {"reason": reason} if reason is not None else {}
        return self.send_command("stop", params=params, timeout_s=timeout_s)

    def reap(
        self, *, all_orphans: bool = False, timeout_s: float | None = None
    ) -> dict[str, Any]:
        return self.send_command(
            "reap", params={"all_orphans": bool(all_orphans)}, timeout_s=timeout_s
        )

    def steer(
        self,
        *,
        note: str | None = None,
        author: str | None = None,
        target_branch: str | None = None,
        add_budget: float | None = None,
        max_compute_budget: float | None = None,
        add_evals: int | None = None,
        max_val_evals: int | None = None,
        reason: str | None = None,
        timeout_s: float | None = None,
    ) -> dict[str, Any]:
        params: dict[str, Any] = {}
        if note is not None:
            params["note"] = note
        if author is not None:
            params["author"] = author
        if target_branch is not None:
            params["target_branch"] = target_branch
        if add_budget is not None:
            params["add_budget"] = add_budget
        if max_compute_budget is not None:
            params["max_compute_budget"] = max_compute_budget
        if add_evals is not None:
            params["add_evals"] = add_evals
        if max_val_evals is not None:
            params["max_val_evals"] = max_val_evals
        if reason is not None:
            params["reason"] = reason
        return self.send_command("steer", params=params, timeout_s=timeout_s)


__all__ = [
    "BrokerHandler",
    "BrokerTokenContext",
    "ControlCommandHandler",
    "LabBrokerServer",
    "LabControlClient",
    "LabControlServer",
    "PortfolioBrokerHandler",
    "broker_auth_scope",
    "control_token_path_for",
    "get_current_broker_auth",
    "read_control_token",
]
