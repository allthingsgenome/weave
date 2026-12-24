"""Zero-dependency stdlib asyncio loopback TCP <-> Unix domain socket relay.

Runs inside a networkless Zone 2 sandbox namespace (`--unshare-net` / `--network=none`)
to bridge `HTTP_PROXY` / `HTTPS_PROXY` traffic on `127.0.0.1` to the host-owned
`/run/weave/egress.sock` socket.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import os
import signal
import socket
import tempfile
from collections.abc import Sequence
from pathlib import Path

_ALLOWED_LOOPBACK_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "::1", "localhost"})
_BUFFER_SIZE = 65536


def _write_port_file_atomic(port_file: Path, port: int) -> None:
    """Atomically write the bound TCP port number to `port_file`."""
    port_file.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=port_file.parent,
            prefix=f".{port_file.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            handle.write(f"{port}\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, port_file)
        tmp_path = None
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


async def _pipe_half_duplex(
    reader: asyncio.StreamReader,
    writer: asyncio.StreamWriter,
) -> None:
    """Forward bytes from `reader` to `writer` until EOF, propagating half-close."""
    try:
        while chunk := await reader.read(_BUFFER_SIZE):
            writer.write(chunk)
            await writer.drain()
        if writer.can_write_eof():
            writer.write_eof()
    except OSError:
        with contextlib.suppress(OSError):
            writer.close()


async def _close_writer(writer: asyncio.StreamWriter) -> None:
    with contextlib.suppress(OSError):
        writer.close()
        await writer.wait_closed()


class TcpToUdsRelay:
    """Running loopback TCP server bridging each accepted connection to a Unix socket."""

    def __init__(
        self,
        server: asyncio.Server,
        uds_path: Path,
        host: str,
        port: int,
        tasks: set[asyncio.Task[None]],
    ) -> None:
        self._server = server
        self.uds_path = uds_path
        self.host = host
        self.port = port
        self._tasks = tasks

    async def close(self) -> None:
        """Stop accepting new connections and cleanly close active relay streams."""
        self._server.close()
        await self._server.wait_closed()
        if self._tasks:
            for task in list(self._tasks):
                task.cancel()
            await asyncio.gather(*list(self._tasks), return_exceptions=True)
            self._tasks.clear()


async def start_tcp_to_uds_relay(
    uds_path: Path,
    *,
    host: str = "127.0.0.1",
    port: int = 0,
    port_file: Path | None = None,
) -> TcpToUdsRelay:
    """Start a loopback-only TCP server forwarding bidirectionally to `uds_path`."""
    if host not in _ALLOWED_LOOPBACK_HOSTS:
        raise ValueError(f"net_relay only permits loopback host bindings, got {host!r}")

    resolved_uds = Path(uds_path)
    active_tasks: set[asyncio.Task[None]] = set()

    async def _bridge_client(
        tcp_reader: asyncio.StreamReader,
        tcp_writer: asyncio.StreamWriter,
    ) -> None:
        uds_writer: asyncio.StreamWriter | None = None
        try:
            uds_reader, uds_writer = await asyncio.open_unix_connection(str(resolved_uds))
        except OSError:
            await _close_writer(tcp_writer)
            return

        t_up = asyncio.create_task(_pipe_half_duplex(tcp_reader, uds_writer))
        t_down = asyncio.create_task(_pipe_half_duplex(uds_reader, tcp_writer))
        try:
            await asyncio.gather(t_up, t_down)
        finally:
            for subtask in (t_up, t_down):
                if not subtask.done():
                    subtask.cancel()
            await asyncio.gather(t_up, t_down, return_exceptions=True)
            await _close_writer(tcp_writer)
            await _close_writer(uds_writer)

    def _on_connect(
        tcp_reader: asyncio.StreamReader,
        tcp_writer: asyncio.StreamWriter,
    ) -> None:
        task = asyncio.create_task(_bridge_client(tcp_reader, tcp_writer))
        active_tasks.add(task)
        task.add_done_callback(active_tasks.discard)

    family = socket.AF_INET6 if host == "::1" else socket.AF_INET
    server = await asyncio.start_server(
        _on_connect,
        host=host,
        port=port,
        family=family,
    )
    sockets = server.sockets
    if not sockets:
        server.close()
        await server.wait_closed()
        raise RuntimeError("Failed to bind loopback TCP listener for net_relay")

    bound_port = int(sockets[0].getsockname()[1])
    if port_file is not None:
        _write_port_file_atomic(Path(port_file), bound_port)

    return TcpToUdsRelay(
        server=server,
        uds_path=resolved_uds,
        host=host,
        port=bound_port,
        tasks=active_tasks,
    )


async def run_tcp_to_uds_relay(
    uds_path: Path,
    *,
    host: str = "127.0.0.1",
    port: int = 0,
    port_file: Path | None = None,
    stop_event: asyncio.Event | None = None,
) -> None:
    """Run the TCP-to-UDS relay until `stop_event` is set or SIGINT/SIGTERM arrives."""
    relay = await start_tcp_to_uds_relay(
        uds_path,
        host=host,
        port=port,
        port_file=port_file,
    )
    shutdown = stop_event or asyncio.Event()
    loop = asyncio.get_running_loop()
    installed_signals: list[signal.Signals] = []
    if stop_event is None:
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                loop.add_signal_handler(sig, shutdown.set)
                installed_signals.append(sig)
            except NotImplementedError:
                pass
    try:
        await shutdown.wait()
    finally:
        for sig in installed_signals:
            with contextlib.suppress(NotImplementedError):
                loop.remove_signal_handler(sig)
        await relay.close()


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="weave.sandbox.net_relay",
        description="Bridge loopback TCP connections bidirectionally to a Unix domain socket.",
    )
    parser.add_argument(
        "--uds",
        type=Path,
        required=True,
        help="Path to the target Unix domain socket (e.g. /run/weave/egress.sock).",
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Loopback bind host (default: 127.0.0.1).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=0,
        help="Loopback TCP port (default: 0 for ephemeral).",
    )
    parser.add_argument(
        "--port-file",
        type=Path,
        default=None,
        help="Optional path where the bound TCP port will be atomically written.",
    )
    return parser.parse_args(list(argv) if argv is not None else None)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    asyncio.run(
        run_tcp_to_uds_relay(
            args.uds,
            host=args.host,
            port=args.port,
            port_file=args.port_file,
        )
    )
    return 0


__all__ = [
    "TcpToUdsRelay",
    "main",
    "run_tcp_to_uds_relay",
    "start_tcp_to_uds_relay",
]


if __name__ == "__main__":
    raise SystemExit(main())
