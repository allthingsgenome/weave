"""Zone 1 host egress domain-allowlisting proxy and credential-injecting LLM relay."""

from __future__ import annotations

import asyncio
import contextlib
import ipaddress
import json
import os
import posixpath
import re
import socket
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from http import HTTPStatus
from pathlib import Path
from urllib.parse import unquote, urlsplit

import httpx

from weave.lab._uds import BaseUdsServer, close_writer, verify_peer_uid
from weave.lab.db import LabDB
from weave.types import EgressProfile

AsyncResolver = Callable[[str, int], Awaitable[Sequence[str]]]
AsyncDialer = Callable[
    [str, int, str], Awaitable[tuple[asyncio.StreamReader, asyncio.StreamWriter]]
]

_PACKAGES_ONLY_DOMAINS: frozenset[str] = frozenset(
    {
        "pypi.org",
        "files.pythonhosted.org",
        "prefix.dev",
        "repo.prefix.dev",
        "fast.prefix.dev",
        "conda.anaconda.org",
        "anaconda.org",
        "ghcr.io",
    }
)

_LITERATURE_DOMAINS: frozenset[str] = frozenset(
    {
        "arxiv.org",
        "export.arxiv.org",
        "biorxiv.org",
        "api.biorxiv.org",
        "medrxiv.org",
        "eutils.ncbi.nlm.nih.gov",
        "pubmed.ncbi.nlm.nih.gov",
        "api.openalex.org",
        "api.semanticscholar.org",
        "www.ebi.ac.uk",
        "github.com",
        "raw.githubusercontent.com",
        "objects.githubusercontent.com",
    }
)

_HF_DOMAINS: frozenset[str] = frozenset(
    {
        "huggingface.co",
        "cdn-lfs.huggingface.co",
        "cdn-lfs-us-1.huggingface.co",
    }
)

EGRESS_PROFILES: dict[EgressProfile, frozenset[str]] = {
    EgressProfile.OFFLINE: frozenset(),
    EgressProfile.PACKAGES_ONLY: _PACKAGES_ONLY_DOMAINS,
    EgressProfile.PACKAGES_LITERATURE: _PACKAGES_ONLY_DOMAINS | _LITERATURE_DOMAINS,
    EgressProfile.PACKAGES_LITERATURE_HF: (
        _PACKAGES_ONLY_DOMAINS | _LITERATURE_DOMAINS | _HF_DOMAINS
    ),
    EgressProfile.OPEN: frozenset(),
}

_BUFFER_SIZE = 65536
_MAX_HEADER_BYTES = 65536
_MAX_RELAY_BODY_BYTES = 64 * 1024 * 1024
_HTTP_TOKEN_RE = re.compile(r"^[!#$%&'*+\-.^_`|~0-9A-Za-z]+$")
_ALLOWED_HTTP_VERSIONS: frozenset[str] = frozenset({"HTTP/1.0", "HTTP/1.1"})

_HOP_BY_HOP_HEADERS: frozenset[str] = frozenset(
    {
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "proxy-connection",
        "te",
        "trailers",
        "transfer-encoding",
        "upgrade",
    }
)

_CLIENT_AUTH_HEADERS: frozenset[str] = frozenset(
    {
        "authorization",
        "x-api-key",
        "x-goog-api-key",
        "api-key",
        "proxy-authorization",
    }
)


class _BadHttpRequestError(ValueError):
    """Raised when an incoming HTTP/1.x request is malformed or ambiguous."""


@dataclass(frozen=True)
class _DialSuccess:
    resolved_ip: str
    reader: asyncio.StreamReader
    writer: asyncio.StreamWriter


@dataclass(frozen=True)
class _DialFailure:
    status: HTTPStatus
    reason: str
    resolved_ip: str | None = None


@dataclass(frozen=True)
class _HttpRequestHead:
    method: str
    target: str
    version: str
    headers: tuple[tuple[str, str], ...]
    raw_bytes: int

    def get_header(self, name: str) -> str | None:
        target_name = name.lower()
        for key, value in self.headers:
            if key.lower() == target_name:
                return value
        return None


def is_ip_public(ip_str: str) -> bool:
    """Return True iff `ip_str` is a globally routable public IPv4 or IPv6 address."""
    clean = ip_str.strip()
    if not clean or "%" in clean:
        return False
    try:
        ip = ipaddress.ip_address(clean)
    except ValueError:
        return False

    if isinstance(ip, ipaddress.IPv6Address):
        if ip.ipv4_mapped is not None:
            return is_ip_public(str(ip.ipv4_mapped))
        if ip.sixtofour is not None and not is_ip_public(str(ip.sixtofour)):
            return False
        if ip.teredo is not None or ip.is_site_local:
            return False

    return bool(
        ip.is_global
        and not ip.is_private
        and not ip.is_loopback
        and not ip.is_link_local
        and not ip.is_multicast
        and not ip.is_reserved
        and not ip.is_unspecified
    )


def _normalize_domain_pattern(raw: str) -> str:
    cleaned = raw.strip().rstrip(".").lower()
    if not cleaned or any(ch in cleaned for ch in ("/", "@", ":", " ", "\t", "\r", "\n", "\x00")):
        raise ValueError(f"Invalid egress domain pattern: {raw!r}")
    if "*" in cleaned and (not cleaned.startswith("*.") or "*" in cleaned[2:] or len(cleaned) <= 2):
        raise ValueError(f"Unsupported wildcard pattern in egress allowlist: {raw!r}")
    return cleaned


def _normalize_host(raw_host: str) -> str:
    host = raw_host.strip()
    if host.startswith("[") and host.endswith("]"):
        host = host[1:-1]
    return host.rstrip(".").lower()


def _is_ip_literal(host: str) -> bool:
    if "%" in host:
        return True
    try:
        ipaddress.ip_address(host)
    except ValueError:
        return False
    return True


def _host_matches_allowlist(host: str, allowlist: frozenset[str]) -> bool:
    if host in allowlist:
        return True
    return any(pattern.startswith("*.") and host.endswith(pattern[1:]) for pattern in allowlist)


def _parse_host_port(authority: str, *, default_port: int | None) -> tuple[str, int]:
    cleaned = authority.strip()
    if not cleaned or any(ch in cleaned for ch in ("@", "/", "\\", " ", "\t", "\r", "\n", "\x00")):
        raise _BadHttpRequestError(f"Invalid authority {authority!r}")

    if cleaned.startswith("["):
        end_bracket = cleaned.find("]")
        if end_bracket <= 1:
            raise _BadHttpRequestError(f"Invalid IPv6 authority {authority!r}")
        host = cleaned[1:end_bracket]
        rest = cleaned[end_bracket + 1 :]
        if not rest:
            if default_port is None:
                raise _BadHttpRequestError(f"Missing port in CONNECT authority {authority!r}")
            return _normalize_host(host), default_port
        if not rest.startswith(":"):
            raise _BadHttpRequestError(f"Malformed IPv6 authority {authority!r}")
        port_str = rest[1:]
    elif ":" in cleaned:
        host, port_str = cleaned.rsplit(":", 1)
    else:
        if default_port is None:
            raise _BadHttpRequestError(f"Missing port in CONNECT authority {authority!r}")
        norm = _normalize_host(cleaned)
        if not norm:
            raise _BadHttpRequestError(f"Empty host in authority {authority!r}")
        return norm, default_port

    norm_host = _normalize_host(host)
    if not norm_host:
        raise _BadHttpRequestError(f"Empty host in authority {authority!r}")
    if not port_str or not (port_str.isascii() and port_str.isdigit()):
        raise _BadHttpRequestError(f"Invalid port in authority {authority!r}")
    try:
        port = int(port_str)
    except ValueError as exc:
        raise _BadHttpRequestError(f"Invalid port in authority {authority!r}") from exc
    if port < 1 or port > 65535:
        raise _BadHttpRequestError(f"Port out of range in authority {authority!r}")
    return norm_host, port


def _has_control_chars(value: str, *, allow_tab: bool = False) -> bool:
    for ch in value:
        code = ord(ch)
        if allow_tab and code == 0x09:
            continue
        if code < 0x20 or code == 0x7F:
            return True
    return False


def _validate_header_line(raw_line: str) -> tuple[str, str]:
    if raw_line.startswith((" ", "\t")) or ":" not in raw_line:
        raise _BadHttpRequestError("Malformed HTTP header line")
    name, value = raw_line.split(":", 1)
    stripped_name = name.strip()
    if not stripped_name or not _HTTP_TOKEN_RE.fullmatch(stripped_name):
        raise _BadHttpRequestError(f"Invalid HTTP header name: {name!r}")
    stripped_val = value.strip()
    if _has_control_chars(stripped_val, allow_tab=True):
        raise _BadHttpRequestError("Control characters disallowed in HTTP header value")
    return stripped_name, stripped_val


async def _read_http_request_head(
    reader: asyncio.StreamReader,
    *,
    timeout_s: float = 30.0,
) -> _HttpRequestHead | None:
    try:
        raw_head = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), timeout=timeout_s)
    except asyncio.IncompleteReadError as exc:
        if not exc.partial:
            return None
        raise _BadHttpRequestError("Truncated HTTP request headers") from exc
    except asyncio.LimitOverrunError as exc:
        raise _BadHttpRequestError("HTTP request headers exceed maximum size") from exc

    if len(raw_head) > _MAX_HEADER_BYTES:
        raise _BadHttpRequestError("HTTP request headers exceed maximum size")

    text = raw_head[:-4].decode("latin-1")
    lines = text.split("\r\n")
    if not lines or not lines[0]:
        raise _BadHttpRequestError("Empty HTTP request line")
    request_line = lines[0]
    if _has_control_chars(request_line):
        raise _BadHttpRequestError("Control characters disallowed in HTTP request line")
    parts = request_line.split(" ")
    if len(parts) != 3:
        raise _BadHttpRequestError(f"Malformed HTTP request line: {request_line!r}")
    method, target, version = parts
    if not _HTTP_TOKEN_RE.fullmatch(method):
        raise _BadHttpRequestError(f"Invalid HTTP method: {method!r}")
    if not target or _has_control_chars(target):
        raise _BadHttpRequestError(f"Invalid HTTP request target: {target!r}")
    if version not in _ALLOWED_HTTP_VERSIONS:
        raise _BadHttpRequestError(f"Unsupported HTTP version: {version!r}")

    headers: list[tuple[str, str]] = []
    content_lengths: list[int] = []
    has_transfer_encoding = False
    for line in lines[1:]:
        name, val = _validate_header_line(line)
        lower_name = name.lower()
        if lower_name == "content-length":
            if not val or not (val.isascii() and val.isdigit()):
                raise _BadHttpRequestError(f"Invalid Content-Length: {val!r}")
            try:
                content_lengths.append(int(val))
            except ValueError as exc:
                raise _BadHttpRequestError(f"Invalid Content-Length: {val!r}") from exc
        elif lower_name == "transfer-encoding":
            has_transfer_encoding = True
        headers.append((name, val))

    if has_transfer_encoding and content_lengths:
        raise _BadHttpRequestError("Combined Transfer-Encoding and Content-Length disallowed")
    if len(set(content_lengths)) > 1:
        raise _BadHttpRequestError("Conflicting Content-Length headers disallowed")

    return _HttpRequestHead(
        method=method.upper(),
        target=target,
        version=version,
        headers=tuple(headers),
        raw_bytes=len(raw_head),
    )


async def _read_chunked_body(
    reader: asyncio.StreamReader,
    *,
    max_bytes: int,
    timeout_s: float = 60.0,
) -> bytes:
    chunks: list[bytes] = []
    total = 0
    while True:
        size_line = await asyncio.wait_for(reader.readuntil(b"\r\n"), timeout=timeout_s)
        size_token = size_line[:-2].split(b";", 1)[0].strip()
        if not size_token or not all(b in b"0123456789abcdefABCDEF" for b in size_token):
            raise _BadHttpRequestError("Invalid chunked body size")
        try:
            chunk_size = int(size_token, 16)
        except ValueError as exc:
            raise _BadHttpRequestError("Invalid chunked body size") from exc
        if chunk_size < 0 or total + chunk_size > max_bytes:
            raise _BadHttpRequestError("Chunked body exceeds allowed limit")
        if chunk_size == 0:
            while True:
                trailer = await asyncio.wait_for(reader.readuntil(b"\r\n"), timeout=timeout_s)
                if trailer == b"\r\n":
                    break
            return b"".join(chunks)
        data = await asyncio.wait_for(reader.readexactly(chunk_size), timeout=timeout_s)
        crlf = await asyncio.wait_for(reader.readexactly(2), timeout=timeout_s)
        if crlf != b"\r\n":
            raise _BadHttpRequestError("Missing CRLF after chunk payload")
        chunks.append(data)
        total += chunk_size


async def _read_http_body(
    reader: asyncio.StreamReader,
    head: _HttpRequestHead,
    *,
    max_bytes: int = _MAX_RELAY_BODY_BYTES,
    timeout_s: float = 60.0,
) -> bytes:
    te = head.get_header("transfer-encoding")
    if te is not None:
        if "chunked" not in [part.strip().lower() for part in te.split(",")]:
            raise _BadHttpRequestError(f"Unsupported Transfer-Encoding: {te!r}")
        return await _read_chunked_body(reader, max_bytes=max_bytes, timeout_s=timeout_s)

    cl_raw = head.get_header("content-length")
    if cl_raw is None:
        return b""
    if not cl_raw or not (cl_raw.isascii() and cl_raw.isdigit()):
        raise _BadHttpRequestError(f"Invalid Content-Length: {cl_raw!r}")
    try:
        content_length = int(cl_raw)
    except ValueError as exc:
        raise _BadHttpRequestError(f"Invalid Content-Length: {cl_raw!r}") from exc
    if content_length > max_bytes:
        raise _BadHttpRequestError("Request body exceeds allowed limit")
    if content_length == 0:
        return b""
    return await asyncio.wait_for(reader.readexactly(content_length), timeout=timeout_s)


async def _write_http_error(
    writer: asyncio.StreamWriter,
    status: HTTPStatus,
    message: str,
    *,
    json_body: bool = False,
) -> None:
    if json_body:
        body_bytes = json.dumps(
            {"error": {"message": message, "status": int(status)}},
            separators=(",", ":"),
        ).encode("utf-8")
        content_type = "application/json"
    else:
        body_bytes = (message + "\n").encode("utf-8")
        content_type = "text/plain; charset=utf-8"

    head = (
        f"HTTP/1.1 {int(status)} {status.phrase}\r\n"
        f"Content-Type: {content_type}\r\n"
        f"Content-Length: {len(body_bytes)}\r\n"
        "Connection: close\r\n"
        "\r\n"
    ).encode("ascii")
    with contextlib.suppress(OSError):
        writer.write(head + body_bytes)
        await writer.drain()


async def _pump_stream(
    reader: asyncio.StreamReader,
    writer: asyncio.StreamWriter,
) -> int:
    total = 0
    try:
        while chunk := await reader.read(_BUFFER_SIZE):
            writer.write(chunk)
            await writer.drain()
            total += len(chunk)
        if writer.can_write_eof():
            writer.write_eof()
    except OSError:
        with contextlib.suppress(OSError):
            writer.close()
    return total


async def _default_resolve(host: str, port: int) -> list[str]:
    loop = asyncio.get_running_loop()
    infos = await loop.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    ips: list[str] = []
    for info in infos:
        addr = str(info[4][0])
        if addr not in ips:
            ips.append(addr)
    return ips


async def _default_dial(
    resolved_ip: str,
    port: int,
    _host: str,
) -> tuple[asyncio.StreamReader, asyncio.StreamWriter]:
    return await asyncio.open_connection(resolved_ip, port)


class HostEgressProxy(BaseUdsServer):
    """Host-owned Zone 1 UDS HTTP/CONNECT proxy enforcing domain allowlists and public-IP checks."""

    def __init__(
        self,
        sock_path: Path,
        profile: EgressProfile,
        db: LabDB,
        extra_domains: Sequence[str] = (),
        *,
        resolver: AsyncResolver | None = None,
        dialer: AsyncDialer | None = None,
        connect_timeout_s: float = 15.0,
        allowed_ports: frozenset[int] | None = frozenset({80, 443}),
        expected_uid: int | None = None,
        max_concurrent_clients: int = 64,
    ) -> None:
        super().__init__(sock_path, max_concurrent_clients=max_concurrent_clients)
        self.profile = EgressProfile(profile)
        self._db = db
        normalized_extra = frozenset(_normalize_domain_pattern(d) for d in extra_domains)
        self._allowlist: frozenset[str] = EGRESS_PROFILES[self.profile] | normalized_extra
        self._resolve: AsyncResolver = resolver or _default_resolve
        self._dial: AsyncDialer = dialer or _default_dial
        self._connect_timeout_s = connect_timeout_s
        self._allowed_ports = allowed_ports
        self._expected_uid = os.getuid() if expected_uid is None else expected_uid

    def is_domain_allowed(self, host: str) -> tuple[bool, str]:
        """Evaluate static allowlist/profile policy for a normalized host or IP string."""
        norm = _normalize_host(host)
        if not norm:
            return False, "empty_host"
        if self.profile == EgressProfile.OFFLINE:
            return False, "profile_offline"
        if _is_ip_literal(norm):
            if not is_ip_public(norm):
                return False, "non_public_ip"
            if self.profile == EgressProfile.OPEN or norm in self._allowlist:
                return True, "allowed_public_ip"
            return False, "domain_not_allowlisted"
        if self.profile == EgressProfile.OPEN:
            return True, "profile_open"
        if _host_matches_allowlist(norm, self._allowlist):
            return True, "domain_allowlisted"
        return False, "domain_not_allowlisted"

    def _audit(
        self,
        *,
        domain: str,
        port: int | None,
        method: str,
        allowed: bool,
        reason: str,
        resolved_ip: str | None = None,
        bytes_sent: int = 0,
        bytes_recv: int = 0,
    ) -> int | None:
        row = self._db.insert_egress_audit(
            domain=domain or "<invalid>",
            port=port,
            method=method,
            allowed=allowed,
            reason=reason,
            profile=self.profile.value,
            resolved_ip=resolved_ip,
            bytes_sent=bytes_sent,
            bytes_recv=bytes_recv,
        )
        return row.audit_id

    async def _resolve_and_dial(
        self,
        host: str,
        port: int,
    ) -> _DialSuccess | _DialFailure:
        if _is_ip_literal(host):
            if not is_ip_public(host):
                return _DialFailure(HTTPStatus.FORBIDDEN, "non_public_ip", host)
            candidates = [host]
        else:
            try:
                raw_ips = await asyncio.wait_for(
                    self._resolve(host, port),
                    timeout=self._connect_timeout_s,
                )
            except (OSError, TimeoutError):
                return _DialFailure(HTTPStatus.BAD_GATEWAY, "dns_resolution_failed", None)
            candidates = [ip.strip() for ip in raw_ips if ip.strip()]
            if not candidates:
                return _DialFailure(HTTPStatus.BAD_GATEWAY, "dns_resolution_empty", None)
            for ip_str in candidates:
                if not is_ip_public(ip_str):
                    return _DialFailure(HTTPStatus.FORBIDDEN, "non_public_ip", ip_str)

        last_ip: str | None = candidates[0]
        for resolved_ip in candidates:
            last_ip = resolved_ip
            try:
                up_reader, up_writer = await asyncio.wait_for(
                    self._dial(resolved_ip, port, host),
                    timeout=self._connect_timeout_s,
                )
                return _DialSuccess(resolved_ip, up_reader, up_writer)
            except (OSError, TimeoutError):
                continue

        return _DialFailure(HTTPStatus.BAD_GATEWAY, "upstream_connect_failed", last_ip)

    async def _authorize_and_connect(
        self,
        *,
        host: str,
        port: int,
        method: str,
        client_writer: asyncio.StreamWriter,
    ) -> tuple[int | None, asyncio.StreamReader, asyncio.StreamWriter] | None:
        if self._allowed_ports is not None and port not in self._allowed_ports:
            self._audit(
                domain=host,
                port=port,
                method=method,
                allowed=False,
                reason="port_not_allowed",
            )
            await _write_http_error(client_writer, HTTPStatus.FORBIDDEN, "Port not permitted")
            return None

        allowed, reason = self.is_domain_allowed(host)
        if not allowed:
            self._audit(
                domain=host,
                port=port,
                method=method,
                allowed=False,
                reason=reason,
                resolved_ip=host if _is_ip_literal(host) else None,
            )
            await _write_http_error(
                client_writer, HTTPStatus.FORBIDDEN, f"Egress blocked: {reason}"
            )
            return None

        dial_result = await self._resolve_and_dial(host, port)
        if isinstance(dial_result, _DialFailure):
            self._audit(
                domain=host,
                port=port,
                method=method,
                allowed=False,
                reason=dial_result.reason,
                resolved_ip=dial_result.resolved_ip,
            )
            await _write_http_error(
                client_writer,
                dial_result.status,
                f"Egress blocked: {dial_result.reason}",
            )
            return None

        audit_id = self._audit(
            domain=host,
            port=port,
            method=method,
            allowed=True,
            reason=reason,
            resolved_ip=dial_result.resolved_ip,
        )
        return audit_id, dial_result.reader, dial_result.writer

    async def _handle_connect(
        self,
        head: _HttpRequestHead,
        client_reader: asyncio.StreamReader,
        client_writer: asyncio.StreamWriter,
    ) -> None:
        try:
            host, port = _parse_host_port(head.target, default_port=None)
        except _BadHttpRequestError as exc:
            self._audit(
                domain=head.target[:120] or "<malformed>",
                port=None,
                method="CONNECT",
                allowed=False,
                reason="malformed_connect_target",
            )
            await _write_http_error(client_writer, HTTPStatus.BAD_REQUEST, str(exc))
            return

        connected = await self._authorize_and_connect(
            host=host,
            port=port,
            method="CONNECT",
            client_writer=client_writer,
        )
        if connected is None:
            return
        audit_id, up_reader, up_writer = connected

        bytes_sent = 0
        bytes_recv = 0
        try:
            client_writer.write(b"HTTP/1.1 200 Connection Established\r\n\r\n")
            await client_writer.drain()
            t_up = asyncio.create_task(_pump_stream(client_reader, up_writer))
            t_down = asyncio.create_task(_pump_stream(up_reader, client_writer))
            try:
                bytes_sent, bytes_recv = await asyncio.gather(t_up, t_down)
            finally:
                for task in (t_up, t_down):
                    if not task.done():
                        task.cancel()
                await asyncio.gather(t_up, t_down, return_exceptions=True)
        finally:
            await close_writer(up_writer)
            if audit_id is not None and (bytes_sent > 0 or bytes_recv > 0):
                self._db.update_egress_audit_bytes(
                    audit_id,
                    bytes_sent=bytes_sent,
                    bytes_recv=bytes_recv,
                )

    async def _handle_http_forward(
        self,
        head: _HttpRequestHead,
        client_reader: asyncio.StreamReader,
        client_writer: asyncio.StreamWriter,
    ) -> None:
        parsed = urlsplit(head.target)
        if parsed.scheme:
            if parsed.scheme.lower() != "http" or not parsed.hostname:
                self._audit(
                    domain=parsed.hostname or head.target[:120],
                    port=parsed.port,
                    method=head.method,
                    allowed=False,
                    reason="unsupported_proxy_scheme",
                )
                await _write_http_error(
                    client_writer, HTTPStatus.FORBIDDEN, "Only http:// proxy URLs are allowed"
                )
                return
            if parsed.username is not None or parsed.password is not None:
                self._audit(
                    domain=_normalize_host(parsed.hostname),
                    port=parsed.port or 80,
                    method=head.method,
                    allowed=False,
                    reason="userinfo_disallowed",
                )
                await _write_http_error(
                    client_writer, HTTPStatus.FORBIDDEN, "Credentials in proxy URL are forbidden"
                )
                return
            host = _normalize_host(parsed.hostname)
            try:
                port = parsed.port or 80
            except ValueError:
                await _write_http_error(client_writer, HTTPStatus.BAD_REQUEST, "Invalid URL port")
                return
            host_hdr = head.get_header("host")
            if host_hdr is not None:
                try:
                    hdr_host, _ = _parse_host_port(host_hdr, default_port=80)
                except _BadHttpRequestError as exc:
                    await _write_http_error(client_writer, HTTPStatus.BAD_REQUEST, str(exc))
                    return
                if hdr_host != host:
                    self._audit(
                        domain=host,
                        port=port,
                        method=head.method,
                        allowed=False,
                        reason="host_header_mismatch",
                    )
                    await _write_http_error(
                        client_writer, HTTPStatus.BAD_REQUEST, "Host header disagrees with URL"
                    )
                    return
            origin_target = (parsed.path or "/") + (f"?{parsed.query}" if parsed.query else "")
        else:
            host_hdr = head.get_header("host")
            if not host_hdr or not head.target.startswith("/"):
                await _write_http_error(
                    client_writer, HTTPStatus.BAD_REQUEST, "Missing Host or invalid target"
                )
                return
            try:
                host, port = _parse_host_port(host_hdr, default_port=80)
            except _BadHttpRequestError as exc:
                await _write_http_error(client_writer, HTTPStatus.BAD_REQUEST, str(exc))
                return
            origin_target = head.target

        connected = await self._authorize_and_connect(
            host=host,
            port=port,
            method=head.method,
            client_writer=client_writer,
        )
        if connected is None:
            return
        audit_id, up_reader, up_writer = connected

        bytes_sent = 0
        bytes_recv = 0
        try:
            try:
                req_body = await _read_http_body(client_reader, head)
            except TimeoutError:
                await _write_http_error(
                    client_writer, HTTPStatus.REQUEST_TIMEOUT, "Request body read timed out"
                )
                return
            except (_BadHttpRequestError, asyncio.IncompleteReadError) as exc:
                await _write_http_error(client_writer, HTTPStatus.BAD_REQUEST, str(exc))
                return

            host_header_value = f"[{host}]" if ":" in host else host
            if port != 80:
                host_header_value = f"{host_header_value}:{port}"

            out_lines = [
                f"{head.method} {origin_target} HTTP/1.1",
                f"Host: {host_header_value}",
            ]
            for key, value in head.headers:
                lower = key.lower()
                if lower in _HOP_BY_HOP_HEADERS or lower in {"host", "content-length"}:
                    continue
                out_lines.append(f"{key}: {value}")
            if (
                req_body
                or head.get_header("content-length") is not None
                or head.get_header("transfer-encoding") is not None
                or head.method in {"POST", "PUT", "PATCH"}
            ):
                out_lines.append(f"Content-Length: {len(req_body)}")
            out_lines.append("Connection: close")
            upstream_head = ("\r\n".join(out_lines) + "\r\n\r\n").encode("latin-1")

            bytes_sent = len(upstream_head) + len(req_body)
            up_writer.write(upstream_head + req_body)
            await up_writer.drain()
            bytes_recv = await _pump_stream(up_reader, client_writer)
        finally:
            await close_writer(up_writer)
            if audit_id is not None and (bytes_sent > 0 or bytes_recv > 0):
                self._db.update_egress_audit_bytes(
                    audit_id,
                    bytes_sent=bytes_sent,
                    bytes_recv=bytes_recv,
                )

    async def _handle_client(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
    ) -> None:
        try:
            verify_peer_uid(writer, self._expected_uid)
        except PermissionError:
            await _write_http_error(writer, HTTPStatus.FORBIDDEN, "Peer UID rejected")
            return

        try:
            head = await _read_http_request_head(reader)
        except (_BadHttpRequestError, TimeoutError) as exc:
            await _write_http_error(writer, HTTPStatus.BAD_REQUEST, str(exc))
            return
        if head is None:
            return

        if head.method == "CONNECT":
            await self._handle_connect(head, reader, writer)
        else:
            await self._handle_http_forward(head, reader, writer)


def _normalize_allowed_prefix(raw_path: str) -> str:
    if not raw_path or not raw_path.startswith("/"):
        raise ValueError(f"allowed_paths entries must start with '/': {raw_path!r}")
    if any(ch in raw_path for ch in ("?", "#", " ", "\r", "\n", "\x00")) or "//" in raw_path:
        raise ValueError(f"Invalid allowed_paths prefix: {raw_path!r}")
    return raw_path


def _normalize_and_check_relay_path(
    raw_target: str,
    allowed_prefixes: tuple[str, ...],
) -> tuple[str, str] | None:
    if not raw_target.startswith("/") or raw_target.startswith("//"):
        return None
    if any(ch in raw_target for ch in ("\r", "\n", "\x00", "#")):
        return None
    path_part, sep, query = raw_target.partition("?")
    if "//" in path_part or "\\" in path_part or ";" in path_part:
        return None
    for seg in path_part.split("/"):
        once = unquote(seg)
        twice = unquote(once)
        if "%" in once or once != twice:
            return None
        if once in {".", ".."} or any(
            ch in once for ch in ("/", "\\", "\x00", ";", "?", "#")
        ):
            return None
    normalized = posixpath.normpath(path_part)
    if path_part.endswith("/") and normalized != "/":
        normalized += "/"

    for prefix in allowed_prefixes:
        if prefix == "/":
            return normalized, (f"?{query}" if sep else "")
        if prefix.endswith("/"):
            if normalized.startswith(prefix):
                return normalized, (f"?{query}" if sep else "")
        elif normalized == prefix or normalized.startswith(prefix + "/"):
            return normalized, (f"?{query}" if sep else "")
    return None


class HostLlmRelay(BaseUdsServer):
    """Zone 1 UDS HTTP relay injecting host-only API credentials for allowed LLM paths."""

    def __init__(
        self,
        sock_path: Path,
        upstream_url: str,
        api_key: str,
        allowed_paths: Sequence[str],
        db: LabDB,
        *,
        auth_header_name: str = "Authorization",
        auth_scheme: str | None = None,
        allowed_methods: frozenset[str] = frozenset({"POST"}),
        timeout_s: float = 300.0,
        transport: httpx.AsyncBaseTransport | None = None,
        trust_env: bool | None = None,
        expected_uid: int | None = None,
        max_concurrent_clients: int = 64,
    ) -> None:
        super().__init__(sock_path, max_concurrent_clients=max_concurrent_clients)
        parsed = urlsplit(upstream_url)
        if (
            parsed.scheme.lower() not in {"http", "https"}
            or not parsed.netloc
            or not parsed.hostname
        ):
            raise ValueError(f"Invalid upstream_url for HostLlmRelay: {upstream_url!r}")
        if not api_key or any(ch in api_key for ch in ("\r", "\n", "\x00")):
            raise ValueError("HostLlmRelay api_key must be non-empty without control chars")
        if not auth_header_name or not _HTTP_TOKEN_RE.fullmatch(auth_header_name):
            raise ValueError(f"Invalid auth_header_name: {auth_header_name!r}")

        self._upstream_origin = f"{parsed.scheme}://{parsed.netloc}"
        self._upstream_base_path = parsed.path.rstrip("/")
        self._upstream_host = _normalize_host(parsed.hostname)
        self._upstream_port = parsed.port or (443 if parsed.scheme.lower() == "https" else 80)
        self._auth_header_name = auth_header_name
        effective_scheme = (
            "Bearer"
            if auth_scheme is None and auth_header_name.lower() == "authorization"
            else (auth_scheme or "")
        )
        self._auth_header_value = f"{effective_scheme} {api_key}" if effective_scheme else api_key
        self._allowed_paths = tuple(_normalize_allowed_prefix(p) for p in allowed_paths)
        self._allowed_methods = frozenset(m.upper() for m in allowed_methods)
        self._db = db
        self._timeout_s = timeout_s
        self._transport = transport
        self._trust_env = (
            self._upstream_host not in {"127.0.0.1", "::1", "localhost"}
            if trust_env is None
            else trust_env
        )
        self._expected_uid = os.getuid() if expected_uid is None else expected_uid
        self._client: httpx.AsyncClient | None = None

    async def _on_before_start(self) -> None:
        self._client = httpx.AsyncClient(
            base_url=self._upstream_origin,
            timeout=self._timeout_s,
            transport=self._transport,
            trust_env=self._trust_env,
        )

    async def _on_after_stop(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    def _audit(
        self,
        *,
        method: str,
        allowed: bool,
        reason: str,
        bytes_sent: int = 0,
        bytes_recv: int = 0,
    ) -> None:
        self._db.insert_egress_audit(
            domain=self._upstream_host,
            port=self._upstream_port,
            method=method,
            allowed=allowed,
            reason=reason,
            profile="llm_relay",
            bytes_sent=bytes_sent,
            bytes_recv=bytes_recv,
        )

    async def _handle_client(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
    ) -> None:
        try:
            verify_peer_uid(writer, self._expected_uid)
        except PermissionError:
            await _write_http_error(
                writer, HTTPStatus.FORBIDDEN, "Peer UID rejected", json_body=True
            )
            return

        try:
            head = await _read_http_request_head(reader)
        except (_BadHttpRequestError, TimeoutError) as exc:
            await _write_http_error(writer, HTTPStatus.BAD_REQUEST, str(exc), json_body=True)
            return
        if head is None:
            return

        if head.method == "CONNECT":
            self._audit(method="CONNECT", allowed=False, reason="connect_disallowed_on_llm_relay")
            await _write_http_error(
                writer, HTTPStatus.FORBIDDEN, "CONNECT disallowed on LLM relay", json_body=True
            )
            return

        if head.method not in self._allowed_methods:
            self._audit(
                method=head.method,
                allowed=False,
                reason=f"disallowed_method:{head.method}",
            )
            await _write_http_error(
                writer,
                HTTPStatus.METHOD_NOT_ALLOWED,
                f"HTTP method {head.method!r} is not permitted by HostLlmRelay",
                json_body=True,
            )
            return

        checked = _normalize_and_check_relay_path(head.target, self._allowed_paths)
        if checked is None:
            self._audit(
                method=head.method,
                allowed=False,
                reason=f"disallowed_path:{head.target[:160]}",
            )
            await _write_http_error(
                writer,
                HTTPStatus.FORBIDDEN,
                f"Endpoint path {head.target!r} is not permitted by HostLlmRelay",
                json_body=True,
            )
            return
        norm_path, query_suffix = checked

        try:
            body = await _read_http_body(reader, head)
        except TimeoutError:
            await _write_http_error(
                writer, HTTPStatus.REQUEST_TIMEOUT, "Request body read timed out", json_body=True
            )
            return
        except (_BadHttpRequestError, asyncio.IncompleteReadError) as exc:
            await _write_http_error(writer, HTTPStatus.BAD_REQUEST, str(exc), json_body=True)
            return

        fwd_headers: dict[str, str] = {}
        strip_names = (
            _HOP_BY_HOP_HEADERS
            | _CLIENT_AUTH_HEADERS
            | {"host", "content-length", self._auth_header_name.lower()}
        )
        for key, value in head.headers:
            if key.lower() in strip_names:
                continue
            fwd_headers[key] = value
        fwd_headers[self._auth_header_name] = self._auth_header_value

        if self._client is None:
            await _write_http_error(
                writer, HTTPStatus.SERVICE_UNAVAILABLE, "LLM relay not running", json_body=True
            )
            return

        upstream_path = f"{self._upstream_base_path}{norm_path}{query_suffix}"
        bytes_recv = 0
        audit_allowed = False
        audit_reason = "llm_relay_incomplete"
        headers_sent = False
        try:
            async with self._client.stream(
                head.method,
                upstream_path,
                headers=fwd_headers,
                content=body,
            ) as response:
                reason_phrase = response.reason_phrase or "OK"
                resp_lines = [f"HTTP/1.1 {response.status_code} {reason_phrase}"]
                resp_strip = _HOP_BY_HOP_HEADERS | {"content-length", "content-encoding"}
                for key, value in response.headers.multi_items():
                    if key.lower() in resp_strip:
                        continue
                    resp_lines.append(f"{key}: {value}")
                no_body = (
                    head.method == "HEAD"
                    or response.status_code < 200
                    or response.status_code in {204, 304}
                )
                if not no_body:
                    resp_lines.append("Transfer-Encoding: chunked")
                resp_lines.append("Connection: close")
                audit_allowed = True
                audit_reason = f"llm_relay_allowed:{norm_path}"
                try:
                    writer.write(("\r\n".join(resp_lines) + "\r\n\r\n").encode("latin-1"))
                    await writer.drain()
                    headers_sent = True

                    if not no_body:
                        async for chunk in response.aiter_bytes():
                            if not chunk:
                                continue
                            frame = f"{len(chunk):x}\r\n".encode("ascii") + chunk + b"\r\n"
                            writer.write(frame)
                            await writer.drain()
                            bytes_recv += len(chunk)
                        writer.write(b"0\r\n\r\n")
                        await writer.drain()
                except OSError:
                    audit_reason = f"llm_relay_client_disconnected:{norm_path}"
        except httpx.HTTPError as exc:
            audit_allowed = False
            audit_reason = f"upstream_error:{type(exc).__name__}"
            if not headers_sent:
                await _write_http_error(
                    writer,
                    HTTPStatus.BAD_GATEWAY,
                    f"Upstream LLM request failed: {type(exc).__name__}",
                    json_body=True,
                )
        finally:
            self._audit(
                method=head.method,
                allowed=audit_allowed,
                reason=audit_reason,
                bytes_sent=len(body),
                bytes_recv=bytes_recv,
            )


__all__ = [
    "EGRESS_PROFILES",
    "AsyncDialer",
    "AsyncResolver",
    "HostEgressProxy",
    "HostLlmRelay",
    "is_ip_public",
]
