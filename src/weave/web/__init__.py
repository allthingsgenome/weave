"""Token-authenticated local Zone 1 HTTP/SSE dashboard backend for Weave."""

from weave.web.server import create_web_app, start_web_server

__all__ = [
    "create_web_app",
    "start_web_server",
]
