"""Access control for the local web UI.

The server only listens on 127.0.0.1, but any local process or any web page
open in the browser can still send requests to it. Defences:
- a random token (persisted in <data>/ui_secret), given in the URL opened from
  the tray, becomes a long-lived HttpOnly SameSite=Strict cookie; every request
  needs it, so a bookmark works after the first visit;
- the Host header must be 127.0.0.1, localhost or the configured host name
  (e.g. memorylog.localhost, loopback by definition) on our port (DNS rebinding);
- state-changing requests need an X-CSRF-Token header;
- a strict Content-Security-Policy (no inline scripts, no external resources).
"""

from __future__ import annotations

import hmac
import time
from urllib.parse import urlencode

from fastapi import FastAPI, Request
from fastapi.responses import PlainTextResponse, RedirectResponse, Response

COOKIE = "memorylog_session"
# The tray-icon favicon carries no data: served without the cookie (Host is still checked)
# so the browser shows it on the access-denied page and in bookmarks too.
PUBLIC_PATHS = frozenset(
    {"/favicon.ico", "/icon/active.png", "/icon/paused.png", "/icon/meeting.png"}
)
COOKIE_MAX_AGE_S = 400 * 24 * 3600  # browsers cap persistent cookies at 400 days
DENIED = (
    "Acceso no autorizado. Abre la interfaz una vez desde el icono de memorylog en la "
    "bandeja (menú «Abrir interfaz»); a partir de ahí este navegador recordará el acceso."
)
CSP = (
    "default-src 'self'; img-src 'self' data:; media-src 'self'; style-src 'self'; "
    "script-src 'self'; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; "
    "form-action 'self'"
)


class IdleTracker:
    def __init__(self) -> None:
        self.last = time.monotonic()

    def touch(self) -> None:
        self.last = time.monotonic()

    def idle_seconds(self) -> float:
        return time.monotonic() - self.last


def _same(a: str | None, b: str) -> bool:
    return a is not None and hmac.compare_digest(a.encode(), b.encode())


def _apply_headers(response: Response) -> Response:
    response.headers["Content-Security-Policy"] = CSP
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers.setdefault("Cache-Control", "no-store")
    return response


def install(
    app: FastAPI, token: str, csrf: str, allowed_hosts: set[str], idle: IdleTracker
) -> None:
    @app.middleware("http")
    async def guard(request: Request, call_next) -> Response:
        if request.headers.get("host", "").lower() not in allowed_hosts:
            return _apply_headers(PlainTextResponse("Host no permitido.", status_code=400))
        given = request.query_params.get("t")
        if (
            given is None
            and request.method in ("GET", "HEAD")
            and (request.url.path in PUBLIC_PATHS)
        ):
            return _apply_headers(await call_next(request))
        if given is not None:
            if not _same(given, token):
                return _apply_headers(PlainTextResponse(DENIED, status_code=401))
            if request.headers.get("x-background") != "1":
                idle.touch()
            rest = {k: v for k, v in request.query_params.items() if k != "t"}
            target = request.url.path + (f"?{urlencode(rest)}" if rest else "")
            response = RedirectResponse(target, status_code=303)
            response.set_cookie(
                COOKIE,
                token,
                max_age=COOKIE_MAX_AGE_S,
                httponly=True,
                samesite="strict",
                path="/",
            )
            return _apply_headers(response)
        if not _same(request.cookies.get(COOKIE), token):
            return _apply_headers(PlainTextResponse(DENIED, status_code=401))
        if request.method not in ("GET", "HEAD") and not _same(
            request.headers.get("x-csrf-token"), csrf
        ):
            return _apply_headers(PlainTextResponse("Falta el token CSRF.", status_code=403))
        # Automatic polling from an open tab (status, auto-refresh) must not keep
        # the server alive forever; only authenticated real use resets the idle timer.
        if request.headers.get("x-background") != "1":
            idle.touch()
        response = await call_next(request)
        return _apply_headers(response)
