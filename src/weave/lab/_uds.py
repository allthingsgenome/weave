"""Shared Unix domain socket lifecycle, `0600` binding, and `SO_PEERCRED` helpers."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import socket
import struct
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Self

logger = logging.getLogger(__name__)
_MAX_UDS_PATH_BYTES = 107


def validate_uds_path(sock_path: Path) -> Path:
    """Validate Unix socket path length, reject directories/symlinks, and clean stale sockets."""
    expanded = sock_path.expanduser()
    encoded = str(expanded).encode("utf-8")
    if len(encoded) > _MAX_UDS_PATH_BYTES:
        raise ValueError(
            f"Unix socket path exceeds {_MAX_UDS_PATH_BYTES}-byte sun_path limit: {expanded}"
        )
    if os.path.islink(expanded):
        raise ValueError(f"Symlinked Unix socket path is disallowed: {expanded}")
    if expanded.is_dir():
        raise IsADirectoryError(f"Unix socket path cannot be a directory: {expanded}")
    expanded.parent.mkdir(parents=True, exist_ok=True)
    if os.path.lexists(expanded):
        expanded.unlink()
    return expanded


def verify_peer_uid(writer: asyncio.StreamWriter, expected_uid: int) -> int:
    """Verify connecting client UID via Linux `SO_PEERCRED`, failing closed on mismatch."""
    raw_sock = writer.get_extra_info("socket")
    if raw_sock is None:
        raise PermissionError("Missing underlying socket for SO_PEERCRED verification")
    so_peercred = getattr(socket, "SO_PEERCRED", None)
    if so_peercred is None:
        raise PermissionError("SO_PEERCRED is unsupported on this platform")
    cred = raw_sock.getsockopt(socket.SOL_SOCKET, so_peercred, struct.calcsize("3i"))
    _pid, peer_uid, _gid = struct.unpack("3i", cred)
    if int(peer_uid) != int(expected_uid):
        raise PermissionError(
            f"Peer UID {peer_uid} does not match expected host UID {expected_uid}"
        )
    return int(peer_uid)


async def close_writer(writer: asyncio.StreamWriter) -> None:
    """Close an asyncio StreamWriter cleanly, suppressing transport disconnect errors."""
    with contextlib.suppress(OSError):
        if not writer.is_closing():
            writer.close()
        await writer.wait_closed()


class BaseUdsServer:
    """Base async Unix domain socket server with `0600` permissions and background-thread mode."""

    def __init__(
        self,
        sock_path: Path,
        *,
        stream_limit: int = 65536,
        max_concurrent_clients: int = 64,
    ) -> None:
        if max_concurrent_clients < 1:
            raise ValueError(
                f"max_concurrent_clients must be >= 1, got {max_concurrent_clients}"
            )
        self.sock_path = Path(sock_path)
        self._stream_limit = stream_limit
        self._max_concurrent_clients = int(max_concurrent_clients)
        self._bound_path: Path | None = None
        self._server: asyncio.AbstractServer | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._tasks: set[asyncio.Task[None]] = set()
        self._thread: threading.Thread | None = None
        self._thread_stop_fut: asyncio.Future[None] | None = None

    @property
    def is_running(self) -> bool:
        """Return True while the UDS server is actively listening."""
        return self._server is not None

    async def start(self) -> None:
        """Bind the Unix domain socket (`0600`) and start accepting connections."""
        if self._server is not None:
            raise RuntimeError(f"UDS server already running on {self.sock_path}")
        bound_path = validate_uds_path(self.sock_path)
        self._loop = asyncio.get_running_loop()
        await self._on_before_start()
        try:
            server = await asyncio.start_unix_server(
                self._on_client_connected,
                path=str(bound_path),
                limit=self._stream_limit,
            )
            os.chmod(bound_path, 0o600)
        except BaseException:
            with contextlib.suppress(OSError):
                if os.path.lexists(bound_path) and not bound_path.is_dir():
                    bound_path.unlink()
            self._loop = None
            await self._on_after_stop()
            raise
        self._bound_path = bound_path
        self._server = server

    async def stop(self) -> None:
        """Stop listening, drain/cancel active client handlers, and unlink the socket file."""
        server = self._server
        self._server = None
        if server is not None:
            server.close()

        await self._on_before_drain()

        if self._tasks:
            for task in list(self._tasks):
                task.cancel()
            await asyncio.gather(*list(self._tasks), return_exceptions=True)
            self._tasks.clear()

        if server is not None:
            with contextlib.suppress(OSError, TimeoutError):
                await asyncio.wait_for(server.wait_closed(), timeout=2.0)

        await self._on_after_stop()

        target = self._bound_path or self.sock_path
        self._bound_path = None
        self._loop = None
        with contextlib.suppress(OSError):
            if os.path.lexists(target) and not os.path.islink(target) and not target.is_dir():
                target.unlink()

    async def __aenter__(self) -> Self:
        await self.start()
        return self

    async def __aexit__(self, *_exc: object) -> None:
        await self.stop()

    def start_in_thread(self, *, timeout_s: float = 5.0) -> None:
        """Run the async server on a dedicated background thread until `stop_in_thread()`."""
        if self._thread is not None and self._thread.is_alive():
            raise RuntimeError(f"UDS background thread already running for {self.sock_path}")

        ready = threading.Event()
        errors: list[BaseException] = []

        def _thread_main() -> None:
            async def _serve() -> None:
                loop = asyncio.get_running_loop()
                stop_fut: asyncio.Future[None] = loop.create_future()
                self._thread_stop_fut = stop_fut
                try:
                    await self.start()
                except BaseException as exc:
                    errors.append(exc)
                    ready.set()
                    return
                ready.set()
                try:
                    await stop_fut
                finally:
                    await self.stop()

            asyncio.run(_serve())

        thread = threading.Thread(
            target=_thread_main,
            name=f"weave-uds-{self.sock_path.name}",
            daemon=True,
        )
        self._thread = thread
        thread.start()
        if not ready.wait(timeout=timeout_s):
            self.stop_in_thread(timeout_s=timeout_s)
            raise TimeoutError(f"Timed out waiting for UDS server to start on {self.sock_path}")
        if errors:
            thread.join(timeout=timeout_s)
            self._thread = None
            self._thread_stop_fut = None
            raise errors[0]

    def stop_in_thread(self, *, timeout_s: float = 5.0) -> None:
        """Signal the background UDS server thread to shut down and wait for exit."""
        loop = self._loop
        stop_fut = self._thread_stop_fut
        thread = self._thread
        if loop is not None and stop_fut is not None and not loop.is_closed():
            with contextlib.suppress(RuntimeError):
                loop.call_soon_threadsafe(
                    lambda: None if stop_fut.done() else stop_fut.set_result(None)
                )
        if thread is not None:
            thread.join(timeout=timeout_s)
        self._thread = None
        self._thread_stop_fut = None

    @contextlib.contextmanager
    def in_thread(self, *, timeout_s: float = 5.0) -> Iterator[Self]:
        """Context manager starting and cleanly tearing down the server in a background thread."""
        self.start_in_thread(timeout_s=timeout_s)
        try:
            yield self
        finally:
            self.stop_in_thread(timeout_s=timeout_s)

    def _on_client_connected(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
    ) -> None:
        if len(self._tasks) >= self._max_concurrent_clients:
            logger.warning(
                "Rejecting UDS client on %s: max_concurrent_clients=%d reached",
                self.sock_path,
                self._max_concurrent_clients,
            )
            with contextlib.suppress(OSError):
                writer.close()
            return
        task = asyncio.create_task(self._client_wrapper(reader, writer))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def _client_wrapper(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
    ) -> None:
        try:
            await self._handle_client(reader, writer)
        except (ConnectionResetError, BrokenPipeError, ConnectionAbortedError):
            logger.debug("UDS client disconnected on %s", self.sock_path)
        finally:
            await close_writer(writer)

    async def _on_before_start(self) -> None:
        return

    async def _on_before_drain(self) -> None:
        return

    async def _on_after_stop(self) -> None:
        return

    async def _handle_client(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
    ) -> None:
        raise NotImplementedError
