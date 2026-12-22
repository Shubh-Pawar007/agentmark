"""Serverless entrypoint: serve the Agentmark dashboard (agentmark.web) on Vercel.

The dashboard is built on the standard library's ``http.server``; this module
bridges it to a WSGI callable so Vercel's Python runtime can host it unchanged.
"""

from __future__ import annotations

import io
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SRC = os.path.join(_ROOT, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

os.environ.setdefault("AGENTMARK_DB", "/tmp/agentmark-runs.db")

from agentmark.web import make_server  # noqa: E402

_SERVER = make_server("127.0.0.1", 0, os.path.join(_ROOT, "examples"))
_Handler = _SERVER.RequestHandlerClass


class _FakeSocket:
    """Minimal socket stand-in so BaseHTTPRequestHandler reads/writes buffers."""

    def __init__(self, rfile: io.BytesIO, wfile: io.BytesIO) -> None:
        self._rfile = rfile
        self._wfile = wfile

    def makefile(self, mode: str = "rb", *args, **kwargs) -> io.BytesIO:
        return self._wfile if "w" in mode else self._rfile

    def sendall(self, data: bytes) -> None:
        self._wfile.write(data)


def _raw_request(environ: dict) -> bytes:
    method = environ.get("REQUEST_METHOD", "GET")
    path = environ.get("PATH_INFO") or "/"
    query = environ.get("QUERY_STRING") or ""
    target = path + ("?" + query if query else "")
    lines = ["%s %s HTTP/1.1" % (method, target)]
    for key, value in environ.items():
        if key.startswith("HTTP_"):
            header = key[5:].replace("_", "-").title()
            if header.lower() == "content-length":
                continue
            lines.append("%s: %s" % (header, value))
    if "HTTP_HOST" not in environ:
        lines.append("Host: localhost")
    body = b""
    try:
        length = int(environ.get("CONTENT_LENGTH") or 0)
    except (TypeError, ValueError):
        length = 0
    if length:
        body = environ["wsgi.input"].read(length)
        lines.append("Content-Length: %d" % len(body))
    return ("\r\n".join(lines) + "\r\n\r\n").encode("latin-1") + body


def app(environ, start_response):
    rfile = io.BytesIO(_raw_request(environ))
    wfile = io.BytesIO()
    _Handler(_FakeSocket(rfile, wfile), ("127.0.0.1", 0), _SERVER)
    raw = wfile.getvalue()
    head, _, payload = raw.partition(b"\r\n\r\n")
    header_lines = head.decode("latin-1").split("\r\n")
    status = "200 OK"
    if header_lines and " " in header_lines[0]:
        status = header_lines[0].split(" ", 1)[1]
    headers = []
    for line in header_lines[1:]:
        if ":" in line:
            name, value = line.split(":", 1)
            headers.append((name.strip(), value.strip()))
    start_response(status, headers)
    return [payload]
