"""Token-authenticated Starlette + Uvicorn HTTP/SSE server for `weave web`."""

from __future__ import annotations

import asyncio
import contextlib
import errno
import hashlib
import hmac
import ipaddress
import json
import mimetypes
import os
import secrets
import socket
import sys
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlencode, urlsplit

import uvicorn
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, Response, StreamingResponse
from starlette.routing import Route
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from weave.paths import PathContainmentError, SymlinkViolationError, assert_contained_within
from weave.web.api import (
    EvalNotFoundError,
    InvalidLabIdError,
    LabNotFoundError,
    LabOfflineError,
    SteerValidationError,
    get_lab_egress,
    get_lab_leases,
    get_lab_ledger,
    get_lab_live,
    get_lab_receipt,
    get_lab_steering,
    get_lab_summary,
    list_labs_overview,
    reap_lab,
    resolve_lab_paths,
    steer_lab,
    stop_lab,
    stream_lab_events,
)

_STATIC_DIR = Path(__file__).resolve().parent / "static"
_SESSION_COOKIE_NAME = "weave_session"
_MAX_ACTIVE_SESSIONS = 512
_SESSION_TTL_SECONDS = 12 * 3600
_MAX_STEER_BODY_BYTES = 64 * 1024
_DEFAULT_MAX_SSE_CONNECTIONS = 16

_CSP_HEADER = (
    "default-src 'self'; "
    "script-src 'self'; "
    "style-src 'self'; "
    "img-src 'self' data:; "
    "connect-src 'self'; "
    "object-src 'none'; "
    "base-uri 'none'; "
    "frame-ancestors 'none'"
)

_SECURITY_HEADERS: dict[str, str] = {
    "Content-Security-Policy": _CSP_HEADER,
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
}


class _NoSignalUvicornServer(uvicorn.Server):
    """Uvicorn server subclass skipping signal-handler hooks for clean background embedding."""

    def install_signal_handlers(self) -> None:
        return


def _is_loopback_host(host: str) -> bool:
    cleaned = host.strip().strip("[]")
    if not cleaned:
        return False
    if cleaned.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(cleaned).is_loopback
    except ValueError:
        return False


def _canonicalize_authority_host(hostname: str) -> str:
    cleaned = hostname.strip().strip("[]").lower()
    try:
        return str(ipaddress.ip_address(cleaned))
    except ValueError:
        return cleaned


def _parse_host_authority(raw_host: str | None) -> tuple[str, int | None] | None:
    if not raw_host or not isinstance(raw_host, str):
        return None
    cleaned = raw_host.strip()
    if not cleaned or any(ch.isspace() or ch in "/\\@\x00" for ch in cleaned):
        return None
    if cleaned.startswith("["):
        end_idx = cleaned.find("]")
        if end_idx <= 1:
            return None
        addr = cleaned[1:end_idx]
        rest = cleaned[end_idx + 1 :]
        if not rest:
            return addr, None
        if not rest.startswith(":"):
            return None
        port_part = rest[1:]
        if not port_part or not port_part.isascii() or not port_part.isdigit():
            return None
        port_num = int(port_part)
        if not (1 <= port_num <= 65535):
            return None
        return addr, port_num
    if ":" in cleaned:
        host_part, port_part = cleaned.rsplit(":", 1)
        if (
            not host_part
            or ":" in host_part
            or not port_part
            or not port_part.isascii()
            or not port_part.isdigit()
        ):
            return None
        port_num = int(port_part)
        if not (1 <= port_num <= 65535):
            return None
        return host_part, port_num
    return cleaned, None


def _extract_hostname_from_host_header(raw_host: str | None) -> str | None:
    parsed = _parse_host_authority(raw_host)
    return parsed[0] if parsed is not None else None


def _is_allowed_loopback_authority(hostname: str | None, *, client_host: str | None) -> bool:
    if not hostname:
        return False
    if _is_loopback_host(hostname):
        return True
    return hostname.lower() == "testserver" and client_host == "testclient"


class _GuardedSSEResponse(StreamingResponse):
    """StreamingResponse ensuring SSE cleanup and slot release even on early disconnect."""

    def __init__(
        self,
        content: Any,
        *,
        inner_stream: Any,
        on_close: Callable[[], None],
        headers: dict[str, str] | None = None,
    ) -> None:
        super().__init__(content, media_type="text/event-stream", headers=headers)
        self._inner_stream = inner_stream
        self._on_close = on_close

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            try:
                aclose = getattr(self._inner_stream, "aclose", None)
                if callable(aclose):
                    with contextlib.suppress(Exception):
                        await aclose()
            finally:
                self._on_close()


class _WebHardeningMiddleware:
    """Pure ASGI middleware enforcing security headers, loopback Host/Origin, and Sec-Fetch-Site."""

    def __init__(self, app: ASGIApp, *, allow_remote: bool = False) -> None:
        self.app = app
        self.allow_remote = allow_remote

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        request = Request(scope, receive=receive)
        client_host = request.client.host if request.client is not None else None
        req_scheme = str(scope.get("scheme") or "http").lower()
        host_authority = _parse_host_authority(request.headers.get("host"))

        sec_fetch_site = (request.headers.get("sec-fetch-site") or "").strip().lower()
        if sec_fetch_site == "cross-site":
            resp = _error_response("Forbidden: cross-site request rejected", status_code=403)
            await resp(scope, receive, send)
            return

        raw_origin = request.headers.get("origin")
        if raw_origin is not None:
            origin_clean = raw_origin.strip()
            if not origin_clean or origin_clean.lower() == "null":
                resp = _error_response("Forbidden: null or empty Origin", status_code=403)
                await resp(scope, receive, send)
                return
            try:
                parsed_origin = urlsplit(origin_clean)
                origin_port = parsed_origin.port
            except ValueError:
                resp = _error_response("Forbidden: malformed Origin header", status_code=403)
                await resp(scope, receive, send)
                return
            if (
                parsed_origin.scheme not in {"http", "https"}
                or not parsed_origin.hostname
                or parsed_origin.username is not None
                or parsed_origin.password is not None
                or parsed_origin.path not in {"", "/"}
                or parsed_origin.query
                or parsed_origin.fragment
            ):
                resp = _error_response("Forbidden: invalid Origin header", status_code=403)
                await resp(scope, receive, send)
                return
            if not self.allow_remote and not _is_allowed_loopback_authority(
                parsed_origin.hostname, client_host=client_host
            ):
                resp = _error_response("Forbidden: non-loopback Origin header", status_code=403)
                await resp(scope, receive, send)
                return
            if host_authority is None:
                resp = _error_response(
                    "Forbidden: missing or invalid Host header for Origin check",
                    status_code=403,
                )
                await resp(scope, receive, send)
                return
            host_name, host_port = host_authority
            eff_origin_port = (
                origin_port
                if origin_port is not None
                else (443 if parsed_origin.scheme == "https" else 80)
            )
            eff_host_port = (
                host_port if host_port is not None else (443 if req_scheme == "https" else 80)
            )
            if (
                _canonicalize_authority_host(parsed_origin.hostname),
                eff_origin_port,
            ) != (
                _canonicalize_authority_host(host_name),
                eff_host_port,
            ):
                resp = _error_response(
                    "Forbidden: Origin authority does not match Host header",
                    status_code=403,
                )
                await resp(scope, receive, send)
                return

        if not self.allow_remote:
            req_host_name = host_authority[0] if host_authority is not None else None
            if not _is_allowed_loopback_authority(req_host_name, client_host=client_host):
                resp = _error_response("Forbidden: non-loopback Host header", status_code=403)
                await resp(scope, receive, send)
                return

        async def _send_with_security_headers(message: Message) -> None:
            if message["type"] == "http.response.start":
                raw_headers = list(message.get("headers") or [])
                existing_keys = {k.lower() for k, _ in raw_headers}
                for key, value in _SECURITY_HEADERS.items():
                    key_bytes = key.lower().encode("latin-1")
                    if key_bytes not in existing_keys:
                        raw_headers.append((key_bytes, value.encode("latin-1")))
                message = {**message, "headers": raw_headers}
            await send(message)

        await self.app(scope, receive, _send_with_security_headers)


def _bind_single_port(cleaned: str, port: int) -> tuple[socket.socket, str, int]:
    infos = socket.getaddrinfo(
        cleaned,
        port,
        family=socket.AF_UNSPEC,
        type=socket.SOCK_STREAM,
        flags=socket.AI_PASSIVE,
    )
    infos_sorted = sorted(infos, key=lambda info: 0 if info[0] == socket.AF_INET else 1)
    last_err: OSError | None = None
    for family, socktype, proto, _canon, sockaddr in infos_sorted:
        sock = socket.socket(family, socktype, proto)
        try:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind(sockaddr)
            sock.listen(128)
            bound_port = int(sock.getsockname()[1])
            return sock, cleaned, bound_port
        except OSError as exc:
            last_err = exc
            sock.close()
    if last_err is not None:
        raise last_err
    raise OSError(f"Could not bind socket for host={cleaned!r}, port={port}")


def _bind_loopback_or_optin_socket(
    host: str,
    port: int,
    *,
    fallback_on_conflict: bool = False,
) -> tuple[socket.socket, str, int]:
    cleaned = host.strip().strip("[]")
    if port < 0 or port > 65535:
        raise ValueError(f"Port must be in 0..65535, got {port}")

    try:
        return _bind_single_port(cleaned, port)
    except OSError as exc:
        if exc.errno != errno.EADDRINUSE or port == 0:
            raise
        if not fallback_on_conflict:
            raise OSError(
                errno.EADDRINUSE,
                f"Port {port} is already in use on {cleaned}. "
                "Re-run with port 0 (e.g. --port 0 or --web-port 0) for an ephemeral port "
                "or choose another free port.",
            ) from exc

    for candidate in range(port + 1, min(65535, port + 10) + 1):
        try:
            return _bind_single_port(cleaned, candidate)
        except OSError as exc:
            if exc.errno != errno.EADDRINUSE:
                raise
    return _bind_single_port(cleaned, 0)


def _extract_bearer_token(auth_header: str) -> str | None:
    parts = auth_header.strip().split(None, 1)
    if len(parts) != 2 or parts[0].lower() != "bearer":
        return None
    return parts[1].strip()


def _error_response(detail: str, *, status_code: int) -> JSONResponse:
    resp = JSONResponse({"detail": detail}, status_code=status_code)
    resp.headers["Cache-Control"] = "no-store"
    for k, v in _SECURITY_HEADERS.items():
        resp.headers[k] = v
    return resp


def _api_json(data: Any, *, status_code: int = 200) -> JSONResponse:
    resp = JSONResponse(data, status_code=status_code)
    resp.headers["Cache-Control"] = "no-store"
    for k, v in _SECURITY_HEADERS.items():
        resp.headers[k] = v
    return resp


def _resolve_static_file(rel_path: str) -> Path | None:
    raw = rel_path.lstrip("/")
    if not raw or any(ch in raw for ch in ("\x00", "\\")):
        return None
    rel = Path(raw)
    if rel.is_absolute() or ".." in rel.parts:
        return None
    static_root = _STATIC_DIR.resolve()
    # Walk lexical components BEFORE .resolve() so symlinks pointing inside static_dir are caught.
    cur = static_root
    for part in rel.parts:
        cur = cur / part
        if os.path.islink(cur):
            return None
    candidate = static_root / rel
    try:
        contained = assert_contained_within(candidate, static_root)
    except PathContainmentError:
        return None
    if os.path.islink(contained) or not contained.is_file():
        return None
    return contained


def create_web_app(
    labs_root: Path,
    auth_token: str,
    *,
    allow_remote: bool = False,
    session_ttl_s: float = _SESSION_TTL_SECONDS,
    max_sse_connections: int = _DEFAULT_MAX_SSE_CONNECTIONS,
) -> Starlette:
    """Create the token- and CSRF-protected Starlette ASGI app for `weave web`."""
    if not isinstance(auth_token, str) or not auth_token:
        raise ValueError("auth_token must be a non-empty string")
    if session_ttl_s <= 0:
        raise ValueError("session_ttl_s must be > 0")
    if max_sse_connections < 1:
        raise ValueError("max_sse_connections must be >= 1")

    resolved_labs_root = labs_root.expanduser().resolve()
    auth_token_bytes = auth_token.encode("utf-8")
    session_hmac_key = secrets.token_bytes(32)
    bearer_csrf_token = secrets.token_urlsafe(32)
    sessions: OrderedDict[str, tuple[str, float]] = OrderedDict()
    sessions_lock = threading.Lock()
    sse_lock = threading.Lock()
    active_sse_connections = 0
    stop_signal = threading.Event()
    cookie_max_age = max(1, int(session_ttl_s))

    def _prune_expired_sessions_locked(now: float) -> None:
        expired = [sid for sid, (_csrf, exp) in sessions.items() if exp <= now]
        for sid in expired:
            sessions.pop(sid, None)

    def _issue_session() -> tuple[str, str]:
        sid = secrets.token_urlsafe(32)
        csrf = secrets.token_urlsafe(32)
        sig = hmac.new(session_hmac_key, sid.encode("utf-8"), hashlib.sha256).hexdigest()
        now = time.monotonic()
        with sessions_lock:
            _prune_expired_sessions_locked(now)
            sessions[sid] = (csrf, now + session_ttl_s)
            sessions.move_to_end(sid)
            while len(sessions) > _MAX_ACTIVE_SESSIONS:
                sessions.popitem(last=False)
        return f"{sid}.{sig}", csrf

    def _verify_cookie(raw_cookie: str | None) -> tuple[str, str] | None:
        if not raw_cookie or "." not in raw_cookie:
            return None
        sid, sig = raw_cookie.split(".", 1)
        if not sid or not sig:
            return None
        expected_sig = hmac.new(
            session_hmac_key, sid.encode("utf-8"), hashlib.sha256
        ).hexdigest()
        if not hmac.compare_digest(sig.encode("utf-8"), expected_sig.encode("utf-8")):
            return None
        now = time.monotonic()
        with sessions_lock:
            entry = sessions.get(sid)
            if entry is None:
                return None
            csrf, expires_at = entry
            if expires_at <= now:
                sessions.pop(sid, None)
                return None
            sessions.move_to_end(sid)
            return sid, csrf

    def _authenticate(
        request: Request,
        *,
        allow_query_token: bool = False,
    ) -> tuple[str, str] | None:
        auth_header = request.headers.get("authorization")
        if auth_header is not None:
            provided = _extract_bearer_token(auth_header)
            if provided is None:
                return None
            if hmac.compare_digest(provided.encode("utf-8"), auth_token_bytes):
                return ("bearer", bearer_csrf_token)
            return None

        if allow_query_token and "token" in request.query_params:
            q_token = request.query_params.get("token", "")
            if hmac.compare_digest(q_token.encode("utf-8"), auth_token_bytes):
                return ("query_token", "")
            return None

        verified_cookie = _verify_cookie(request.cookies.get(_SESSION_COOKIE_NAME))
        if verified_cookie is not None:
            return ("cookie", verified_cookie[1])
        return None

    @asynccontextmanager
    async def _lifespan(app: Starlette) -> Any:
        loop = asyncio.get_running_loop()
        asyncio_stop = asyncio.Event()
        if stop_signal.is_set():
            asyncio_stop.set()
        app.state.loop = loop
        app.state.asyncio_stop = asyncio_stop
        yield
        stop_signal.set()
        asyncio_stop.set()

    async def index_page(request: Request) -> Response:
        auth = _authenticate(request, allow_query_token=True)
        if auth is None:
            return _error_response("Unauthorized", status_code=401)

        auth_mode, _ = auth
        is_https = request.url.scheme == "https"

        def _attach_session_cookie(target_resp: Response) -> None:
            existing = _verify_cookie(request.cookies.get(_SESSION_COOKIE_NAME))
            if existing is not None:
                sid = existing[0]
                sig = hmac.new(
                    session_hmac_key, sid.encode("utf-8"), hashlib.sha256
                ).hexdigest()
                cookie_val = f"{sid}.{sig}"
            else:
                cookie_val, _csrf = _issue_session()
            target_resp.set_cookie(
                key=_SESSION_COOKIE_NAME,
                value=cookie_val,
                max_age=cookie_max_age,
                path="/",
                secure=is_https,
                httponly=True,
                samesite="strict",
            )

        if auth_mode == "query_token":
            kept_params = [
                (k, v) for k, v in request.query_params.multi_items() if k != "token"
            ]
            location = f"/?{urlencode(kept_params)}" if kept_params else "/"
            redirect_resp = Response(
                status_code=303,
                headers={
                    "Location": location,
                    "Cache-Control": "no-store",
                    **_SECURITY_HEADERS,
                },
            )
            _attach_session_cookie(redirect_resp)
            return redirect_resp

        index_file = _resolve_static_file("index.html")
        if index_file is None:
            return _error_response("Web UI static index.html is missing", status_code=404)

        resp: Response = FileResponse(index_file, media_type="text/html; charset=utf-8")
        resp.headers["Cache-Control"] = "no-store"
        for k, v in _SECURITY_HEADERS.items():
            resp.headers[k] = v

        if auth_mode == "bearer":
            _attach_session_cookie(resp)
        return resp

    async def static_file(request: Request) -> Response:
        if _authenticate(request) is None:
            return _error_response("Unauthorized", status_code=401)
        rel_path = str(request.path_params.get("path", ""))
        resolved = _resolve_static_file(rel_path)
        if resolved is None:
            return _error_response("Static asset not found", status_code=404)
        media_type, _ = mimetypes.guess_type(str(resolved))
        resp = FileResponse(resolved, media_type=media_type or "application/octet-stream")
        for k, v in _SECURITY_HEADERS.items():
            resp.headers[k] = v
        return resp

    async def api_session(request: Request) -> Response:
        auth = _authenticate(request)
        if auth is None:
            return _error_response("Unauthorized", status_code=401)
        _mode, csrf_token = auth
        return _api_json(
            {
                "authenticated": True,
                "csrf_token": csrf_token,
                "labs_root": str(resolved_labs_root),
            }
        )

    async def api_labs(request: Request) -> Response:
        if _authenticate(request) is None:
            return _error_response("Unauthorized", status_code=401)
        labs = await list_labs_overview(resolved_labs_root)
        return _api_json({"labs": labs, "count": len(labs)})

    async def _run_lab_handler(
        request: Request,
        coro_fn: Callable[..., Any],
        *extra_args: Any,
    ) -> Response:
        if _authenticate(request) is None:
            return _error_response("Unauthorized", status_code=401)
        lab_id = str(request.path_params.get("lab_id", ""))
        try:
            payload = await coro_fn(resolved_labs_root, lab_id, *extra_args)
        except (InvalidLabIdError, SymlinkViolationError, PathContainmentError) as exc:
            return _error_response(str(exc), status_code=400)
        except (LabNotFoundError, EvalNotFoundError) as exc:
            return _error_response(str(exc), status_code=404)
        return _api_json(payload)

    async def api_lab_summary(request: Request) -> Response:
        return await _run_lab_handler(request, get_lab_summary)

    async def api_lab_ledger(request: Request) -> Response:
        return await _run_lab_handler(request, get_lab_ledger)

    async def api_lab_receipt(request: Request) -> Response:
        if _authenticate(request) is None:
            return _error_response("Unauthorized", status_code=401)
        lab_id = str(request.path_params.get("lab_id", ""))
        raw_eval_id = str(request.path_params.get("eval_id", ""))
        try:
            eval_id = int(raw_eval_id)
        except ValueError:
            return _error_response(f"Invalid eval_id {raw_eval_id!r}", status_code=400)
        if not (1 <= eval_id <= (1 << 63) - 1):
            return _error_response(f"Invalid eval_id {raw_eval_id!r}", status_code=400)
        try:
            payload = await get_lab_receipt(resolved_labs_root, lab_id, eval_id)
        except (InvalidLabIdError, SymlinkViolationError, PathContainmentError) as exc:
            return _error_response(str(exc), status_code=400)
        except (LabNotFoundError, EvalNotFoundError) as exc:
            return _error_response(str(exc), status_code=404)
        return _api_json(payload)

    async def api_lab_leases(request: Request) -> Response:
        return await _run_lab_handler(request, get_lab_leases)

    async def api_lab_egress(request: Request) -> Response:
        return await _run_lab_handler(request, get_lab_egress)

    async def api_lab_live(request: Request) -> Response:
        return await _run_lab_handler(request, get_lab_live)

    async def api_lab_steering(request: Request) -> Response:
        return await _run_lab_handler(request, get_lab_steering)

    async def api_lab_events(request: Request) -> Response:
        nonlocal active_sse_connections
        if _authenticate(request) is None:
            return _error_response("Unauthorized", status_code=401)
        lab_id = str(request.path_params.get("lab_id", ""))
        try:
            paths = await asyncio.to_thread(resolve_lab_paths, resolved_labs_root, lab_id)
        except (InvalidLabIdError, SymlinkViolationError, PathContainmentError) as exc:
            return _error_response(str(exc), status_code=400)
        except LabNotFoundError as exc:
            return _error_response(str(exc), status_code=404)

        headers = {
            "Cache-Control": "no-cache, no-transform",
            "X-Accel-Buffering": "no",
            **_SECURITY_HEADERS,
        }
        if request.method == "HEAD":
            return Response(
                content=b"",
                status_code=200,
                media_type="text/event-stream",
                headers=headers,
            )

        with sse_lock:
            if active_sse_connections >= max_sse_connections:
                return _error_response(
                    "Too many concurrent SSE event streams", status_code=429
                )
            active_sse_connections += 1

        released = False

        def _release_sse_slot() -> None:
            nonlocal active_sse_connections, released
            with sse_lock:
                if not released:
                    released = True
                    active_sse_connections = max(0, active_sse_connections - 1)

        try:
            asyncio_stop = getattr(request.app.state, "asyncio_stop", None)
            inner_stream = stream_lab_events(
                paths,
                is_disconnected=request.is_disconnected,
                stop_signal=stop_signal,
                asyncio_stop=asyncio_stop,
            )

            async def _guarded_stream() -> Any:
                try:
                    async for item in inner_stream:
                        yield item
                finally:
                    with contextlib.suppress(Exception):
                        await inner_stream.aclose()
                    _release_sse_slot()

            return _GuardedSSEResponse(
                _guarded_stream(),
                inner_stream=inner_stream,
                on_close=_release_sse_slot,
                headers=headers,
            )
        except Exception:
            _release_sse_slot()
            raise

    async def _run_csrf_post(request: Request, action_fn: Callable[..., Any]) -> Response:
        auth = _authenticate(request)
        if auth is None:
            return _error_response("Unauthorized", status_code=401)
        _mode, expected_csrf = auth
        provided_csrf = request.headers.get("x-weave-csrf", "")
        if not provided_csrf or not hmac.compare_digest(
            provided_csrf.encode("utf-8"), expected_csrf.encode("utf-8")
        ):
            return _error_response("Invalid or missing X-Weave-CSRF token", status_code=403)

        lab_id = str(request.path_params.get("lab_id", ""))
        try:
            payload = await action_fn(resolved_labs_root, lab_id)
        except (InvalidLabIdError, SymlinkViolationError, PathContainmentError) as exc:
            return _error_response(str(exc), status_code=400)
        except LabNotFoundError as exc:
            return _error_response(str(exc), status_code=404)
        return _api_json(payload)

    async def api_lab_stop(request: Request) -> Response:
        return await _run_csrf_post(request, stop_lab)

    async def api_lab_reap(request: Request) -> Response:
        return await _run_csrf_post(request, reap_lab)

    async def api_lab_steer(request: Request) -> Response:
        auth = _authenticate(request)
        if auth is None:
            return _error_response("Unauthorized", status_code=401)
        _mode, expected_csrf = auth
        provided_csrf = request.headers.get("x-weave-csrf", "")
        if not provided_csrf or not hmac.compare_digest(
            provided_csrf.encode("utf-8"), expected_csrf.encode("utf-8")
        ):
            return _error_response("Invalid or missing X-Weave-CSRF token", status_code=403)

        content_len_hdr = request.headers.get("content-length")
        if content_len_hdr is not None:
            try:
                if int(content_len_hdr) > _MAX_STEER_BODY_BYTES:
                    return _error_response(
                        "Request body exceeds 64 KiB limit", status_code=413
                    )
            except ValueError:
                return _error_response("Invalid Content-Length header", status_code=400)

        chunks: list[bytes] = []
        total_bytes = 0
        async for chunk in request.stream():
            if not chunk:
                continue
            total_bytes += len(chunk)
            if total_bytes > _MAX_STEER_BODY_BYTES:
                return _error_response(
                    "Request body exceeds 64 KiB limit", status_code=413
                )
            chunks.append(chunk)
        raw_body = b"".join(chunks)

        try:
            body = json.loads(raw_body.decode("utf-8")) if raw_body.strip() else {}
        except (UnicodeDecodeError, json.JSONDecodeError):
            return _error_response("Invalid JSON request body", status_code=400)
        if not isinstance(body, dict):
            return _error_response("Request body must be a JSON object", status_code=400)

        lab_id = str(request.path_params.get("lab_id", ""))
        try:
            payload = await steer_lab(resolved_labs_root, lab_id, body)
        except (
            InvalidLabIdError,
            SteerValidationError,
            SymlinkViolationError,
            PathContainmentError,
        ) as exc:
            return _error_response(str(exc), status_code=400)
        except LabNotFoundError as exc:
            return _error_response(str(exc), status_code=404)
        except LabOfflineError as exc:
            return _error_response(str(exc), status_code=409)
        return _api_json(payload, status_code=200)

    routes = [
        Route("/", index_page, methods=["GET"]),
        Route("/static/{path:path}", static_file, methods=["GET"]),
        Route("/api/session", api_session, methods=["GET"]),
        Route("/api/labs", api_labs, methods=["GET"]),
        Route("/api/labs/{lab_id}/summary", api_lab_summary, methods=["GET"]),
        Route("/api/labs/{lab_id}/ledger", api_lab_ledger, methods=["GET"]),
        Route("/api/labs/{lab_id}/receipts/{eval_id}", api_lab_receipt, methods=["GET"]),
        Route("/api/labs/{lab_id}/leases", api_lab_leases, methods=["GET"]),
        Route("/api/labs/{lab_id}/egress", api_lab_egress, methods=["GET"]),
        Route("/api/labs/{lab_id}/live", api_lab_live, methods=["GET"]),
        Route("/api/labs/{lab_id}/steering", api_lab_steering, methods=["GET"]),
        Route("/api/labs/{lab_id}/events", api_lab_events, methods=["GET", "HEAD"]),
        Route("/api/labs/{lab_id}/stop", api_lab_stop, methods=["POST"]),
        Route("/api/labs/{lab_id}/reap", api_lab_reap, methods=["POST"]),
        Route("/api/labs/{lab_id}/steer", api_lab_steer, methods=["POST"]),
    ]

    async def _server_error_handler(_request: Request, _exc: Exception) -> Response:
        return _error_response("Internal Server Error", status_code=500)

    app = Starlette(
        routes=routes,
        lifespan=_lifespan,
        exception_handlers={500: _server_error_handler},
    )
    app.add_middleware(_WebHardeningMiddleware, allow_remote=allow_remote)
    app.state.stop_signal = stop_signal
    app.state.loop = None
    app.state.asyncio_stop = None

    def _trigger_shutdown() -> None:
        stop_signal.set()
        loop = getattr(app.state, "loop", None)
        ev = getattr(app.state, "asyncio_stop", None)
        if loop is not None and ev is not None and not loop.is_closed():
            with contextlib.suppress(RuntimeError):
                loop.call_soon_threadsafe(ev.set)

    app.state.trigger_shutdown = _trigger_shutdown
    return app


def start_web_server(
    labs_root: Path,
    *,
    host: str = "127.0.0.1",
    port: int = 0,
    allow_remote: bool = False,
    auth_token: str | None = None,
    lab_id: str | None = None,
    fallback_on_conflict: bool = False,
) -> tuple[str, str, Callable[[], None]]:
    """Start the `weave web` HTTP/SSE server in a background thread.

    Binds strictly to loopback addresses unless `allow_remote=True` is passed.
    Returns `(url_with_token, auth_token, stop_fn)`.
    """
    if not _is_loopback_host(host) and not allow_remote:
        raise ValueError(
            f"Refusing to bind non-loopback host {host!r}; "
            "pass allow_remote=True (--allow-remote) to override"
        )
    if not _is_loopback_host(host):
        sys.stderr.write(
            f"WARNING: weave web is binding non-loopback host {host!r} (--allow-remote). "
            "Traffic uses plain HTTP unless fronted by a TLS reverse proxy or SSH tunnel; "
            "bearer/session tokens may be exposed on untrusted networks.\n"
        )
        sys.stderr.flush()

    token = auth_token if auth_token is not None else secrets.token_urlsafe(32)
    app = create_web_app(labs_root, token, allow_remote=allow_remote)
    sock, bound_host, bound_port = _bind_loopback_or_optin_socket(
        host, port, fallback_on_conflict=fallback_on_conflict
    )

    config = uvicorn.Config(
        app,
        host=bound_host,
        port=bound_port,
        log_level="warning",
        access_log=False,
        timeout_graceful_shutdown=1,
    )
    server = _NoSignalUvicornServer(config)
    started_evt = threading.Event()
    errors: list[BaseException] = []

    def _run() -> None:
        try:
            async def _serve() -> None:
                serve_task = asyncio.create_task(server.serve(sockets=[sock]))
                while not serve_task.done() and not server.started:
                    await asyncio.sleep(0.01)
                if serve_task.done():
                    await serve_task
                    if not server.started:
                        raise RuntimeError("Uvicorn web server exited before startup completed")
                started_evt.set()
                await serve_task

            asyncio.run(_serve())
        except BaseException as exc:
            errors.append(exc)
        finally:
            started_evt.set()
            with contextlib.suppress(OSError):
                sock.close()

    thread = threading.Thread(target=_run, name=f"weave-web-{bound_port}", daemon=True)
    thread.start()

    if not started_evt.wait(timeout=5.0):
        app.state.trigger_shutdown()
        server.should_exit = True
        thread.join(timeout=2.0)
        with contextlib.suppress(OSError):
            sock.close()
        raise TimeoutError(f"Timed out starting weave web server on {bound_host}:{bound_port}")

    if errors:
        thread.join(timeout=2.0)
        with contextlib.suppress(OSError):
            sock.close()
        raise errors[0]

    stopped = False
    stop_lock = threading.Lock()

    def _stop() -> None:
        nonlocal stopped
        with stop_lock:
            if stopped:
                return
            stopped = True
        app.state.trigger_shutdown()
        server.should_exit = True
        thread.join(timeout=5.0)
        with contextlib.suppress(OSError):
            sock.close()

    display_host = f"[{bound_host}]" if ":" in bound_host else bound_host
    url = f"http://{display_host}:{bound_port}/?token={quote(token, safe='')}"
    if lab_id:
        url = f"{url}&lab={quote(lab_id, safe='')}"
    return url, token, _stop


__all__ = [
    "create_web_app",
    "start_web_server",
]
