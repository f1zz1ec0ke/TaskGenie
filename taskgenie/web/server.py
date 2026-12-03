"""aiohttp application: auth, static frontend, REST API and the WebSocket.

REST endpoints (all under /api, all require auth):
  GET server                      mode, config summary, whether a session runs
  GET pair                        phone-pairing URLs (with token) for the QR code
  GET sessions                    every session on disk
  GET sessions/{sid}/view?until=  projection of a session replayed from its
                                  event log (optionally up to event N)
  GET agents/{aid}?session=       full agent detail: charter, message history,
                                  activity (live session or a past one)
  GET workspace?session=          deliverable files + which agent wrote them
  GET workspace/file?path=&session=      text preview
  GET workspace/download?path=&session=  download (attachment, never rendered)
  GET export?session=             zip of the project directory
  GET stats?session=              deterministic run stats
WebSocket: /ws (see web/hub.py).
"""

from __future__ import annotations

import asyncio
import html
import io
import ipaddress
import logging
import os
import socket
import ssl
import webbrowser
import zipfile
from pathlib import Path
from typing import Any
from urllib.parse import urlencode

from aiohttp import web

from taskgenie import stats as stats_module
from taskgenie.agent import Agent
from taskgenie.artifacts import render_markdown
from taskgenie.config import CONFIG
from taskgenie.event_logger import read_events
from taskgenie.session import Session
from taskgenie.tools.work import _safe_open, _safe_path
from taskgenie.viewmodel import ViewModel
from taskgenie.web.hub import WebHub
from taskgenie.web.security import (
    COOKIE_MAX_AGE,
    DOWNLOAD_HEADERS,
    SECURITY_HEADERS,
    Network,
    address_allowed,
    cookie_name,
    origin_matches,
    token_matches,
    valid_session_id,
)

logger = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).parent / "static"
PREVIEW_LIMIT = 512 * 1024
DOWNLOAD_LIMIT = 200 * 1024 * 1024
EXPORT_LIMIT = 500 * 1024 * 1024
WORKSPACE_LIST_LIMIT = 5000

_LOCKED_PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>TaskGenie: locked</title><style>
body{font:16px/1.5 system-ui,sans-serif;background:#0f1115;color:#e6e6e6;
display:grid;place-items:center;min-height:100vh;margin:0;padding:16px}
main{max-width:30rem}h1{font-size:1.25rem}code{background:#222;padding:.1em .3em;border-radius:4px}
</style></head><body><main><h1>TaskGenie is locked</h1>
<p>Open the link printed in the terminal where TaskGenie is running; it
contains an access token. On a phone, use <b>Pair phone</b> in the web UI on
your computer and scan the QR code.</p>
<p>The token is stored in <code>.taskgenie/web_token</code>.</p></main></body></html>"""

# Served for a ?token= sign-in link: sets the cookie, then reloads without
# the token (meta refresh: the CSP allows no inline script).
_SIGNED_IN_PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta http-equiv="refresh" content="0;url={target}">
<title>TaskGenie</title></head><body><p><a href="{target}">Continue to TaskGenie</a></p>
</body></html>"""


class WebApp:
    """The aiohttp application plus the state its handlers need."""

    def __init__(
        self,
        hub: WebHub,
        *,
        token: str,
        networks: list[Network],
        tls: bool,
    ) -> None:
        self.hub = hub
        self.token = token
        self.cookie_name = cookie_name(token)
        self.networks = networks
        self.tls = tls
        self.urls: list[str] = []
        self._events_cache: dict[str, tuple[float, int, list[dict[str, Any]]]] = {}
        self.app = web.Application(middlewares=[self._guard], client_max_size=1024**2)
        r = self.app.router
        r.add_get("/", self._index)
        r.add_get("/ws", self._ws)
        r.add_get("/api/server", self._server)
        r.add_get("/api/pair", self._pair)
        r.add_get("/api/sessions", self._sessions)
        r.add_get("/api/sessions/{sid}/view", self._session_view)
        r.add_get("/api/agents/{aid}", self._agent)
        r.add_get("/api/workspace", self._workspace)
        r.add_get("/api/workspace/file", self._workspace_file)
        r.add_get("/api/workspace/download", self._workspace_download)
        r.add_get("/api/export", self._export)
        r.add_get("/api/stats", self._stats)
        r.add_static("/static/", STATIC_DIR, show_index=False, follow_symlinks=False)

    # -- auth -------------------------------------------------------------------

    @web.middleware
    async def _guard(self, request: web.Request, handler: Any) -> web.StreamResponse:
        if not address_allowed(request.remote, self.networks):
            return web.Response(status=403, text="Forbidden: address not allowed\n")
        query_token = request.query.get("token")
        if query_token is not None:
            if not token_matches(query_token, self.token):
                return self._locked(request)
            # Swap the URL token for a cookie and drop it from the address bar.
            # Not with a 303: when the link was opened from another site (a
            # webmail, a chat), the redirected request still counts as
            # cross-site and the SameSite=Strict cookie isn't sent, so the
            # first page would say "locked". A refresh from our own page is
            # same-site.
            params = {k: v for k, v in request.query.items() if k != "token"}
            # One leading slash: "//host" would be a link to another site.
            path = "/" + request.path.lstrip("/")
            target = path + (f"?{urlencode(params)}" if params else "")
            response: web.StreamResponse = web.Response(
                text=_SIGNED_IN_PAGE.format(target=html.escape(target, quote=True)),
                content_type="text/html",
            )
            response.headers["Cache-Control"] = "no-store"
            response.set_cookie(
                self.cookie_name,
                self.token,
                max_age=COOKIE_MAX_AGE,
                httponly=True,
                samesite="Strict",
                secure=self.tls,
                path="/",
            )
            _harden(response)
            return response
        if not token_matches(request.cookies.get(self.cookie_name), self.token):
            return self._locked(request)
        try:
            response = await handler(request)
        except web.HTTPException as exc:
            _harden(exc)
            raise
        _harden(response)
        if request.path.startswith("/api/"):
            response.headers.setdefault("Cache-Control", "no-store")
        elif request.path.startswith("/static/"):
            response.headers.setdefault("Cache-Control", "no-cache")
        return response

    def _locked(self, request: web.Request) -> web.Response:
        if request.path.startswith("/api/") or request.path == "/ws":
            response = web.json_response({"error": "unauthorized"}, status=401)
        else:
            response = web.Response(
                status=401, text=_LOCKED_PAGE, content_type="text/html"
            )
        _harden(response)
        return response

    # -- pages ------------------------------------------------------------------

    async def _index(self, request: web.Request) -> web.StreamResponse:
        response = web.FileResponse(STATIC_DIR / "index.html")
        response.headers["Cache-Control"] = "no-cache"
        return response

    async def _ws(self, request: web.Request) -> web.StreamResponse:
        scheme = "https" if self.tls else "http"
        if not origin_matches(request.headers.get("Origin"), request.host, scheme):
            return web.Response(status=403, text="Forbidden: cross-origin WebSocket\n")
        ws = web.WebSocketResponse(heartbeat=20, max_msg_size=1024**2)
        await ws.prepare(request)
        await self.hub.serve(ws)
        return ws

    # -- REST -------------------------------------------------------------------

    async def _server(self, request: web.Request) -> web.Response:
        return web.json_response(self.hub.server_state(), dumps=_dumps)

    async def _pair(self, request: web.Request) -> web.Response:
        lan = [u for u in self.urls if "127.0.0.1" not in u and "localhost" not in u]
        return web.json_response(
            {
                "urls": [f"{u}?token={self.token}" for u in (lan or self.urls)],
                "lan": bool(lan),
                "host": CONFIG.web_host,
                "secure": self.tls,
            }
        )

    async def _sessions(self, request: web.Request) -> web.Response:
        rows = Session.list_all()
        active = self.hub.manager.session_id if self.hub.manager.busy else None
        for row in rows:
            row["active"] = row["session_id"] == active
        return web.json_response(
            {"sessions": rows, "server": self.hub.server_state()}, dumps=_dumps
        )

    def _session(self, sid: str | None) -> Session:
        """The session a request refers to: `sid` if given, else the one the
        UI is showing. Raises HTTPNotFound."""
        sid = sid or self.hub.vm.session_id
        if not sid or not valid_session_id(sid):
            raise web.HTTPNotFound(text="no such session")
        try:
            return Session.load(sid)
        except (FileNotFoundError, ValueError) as e:
            raise web.HTTPNotFound(text=str(e)) from e

    def _is_live(self, sid: str | None) -> bool:
        """True if `sid` (or the default) is the session whose agents are in
        this process's Agent.REGISTRY."""
        manager = self.hub.manager
        current = manager.session_id
        return (
            current is not None
            and (sid is None or sid == current)
            and (self.hub.vm.session_id == current)
        )

    def _events(self, session: Session) -> list[dict[str, Any]]:
        path = session.events_path
        try:
            st = path.stat()
        except FileNotFoundError:
            return []
        cached = self._events_cache.get(session.session_id)
        if cached is not None and cached[0] == st.st_mtime and cached[1] == st.st_size:
            return cached[2]
        rows = read_events(path)
        self._events_cache[session.session_id] = (st.st_mtime, st.st_size, rows)
        while len(self._events_cache) > 4:
            self._events_cache.pop(next(iter(self._events_cache)))
        return rows

    def _replay(self, session: Session, until: int | None = None) -> ViewModel:
        return ViewModel.replay(
            self._events(session),
            session.session_id,
            until=until,
            info={
                "session_id": session.session_id,
                "task": session.data.task,
                "project_dir": str(session.project_dir),
                "started_at": session.data.started_at,
            },
        )

    async def _session_view(self, request: web.Request) -> web.Response:
        session = self._session(request.match_info["sid"])
        rows = self._events(session)
        until_raw = request.query.get("until")
        until = None
        if until_raw not in (None, ""):
            try:
                until = max(0, min(len(rows), int(until_raw)))
            except ValueError as e:
                raise web.HTTPBadRequest(text="until must be an integer") from e
        vm = await asyncio.to_thread(self._replay, session, until)
        if vm.phase == "idle" or (
            until is None and not self._is_live(session.session_id)
        ):
            # Older logs have no session events, and headless runs end
            # without a closing phase; for a finished session the saved
            # status is the truth.
            vm.phase = session.data.status
        step = max(1, len(rows) // 400)
        final_report_html = None
        if vm.report is None:
            # Sessions from before `report` events: use the last report saved
            # in the session history.
            last_done = next(
                (h for h in reversed(session.data.history) if h.get("kind") == "done"),
                None,
            )
            if last_done and last_done.get("text"):
                final_report_html = render_markdown(last_done["text"])
        return web.json_response(
            {
                "session_id": session.session_id,
                "status": session.data.status,
                "total": len(rows),
                "until": len(rows) if until is None else until,
                "marks": [
                    {"i": i, "ts": rows[i].get("ts"), "kind": rows[i].get("kind")}
                    for i in range(0, len(rows), step)
                ],
                "snapshot": vm.snapshot(log_tail=1000),
                "files": vm.file_attribution(),
                "final_report_html": final_report_html,
            },
            dumps=_dumps,
        )

    async def _agent(self, request: web.Request) -> web.Response:
        aid = request.match_info["aid"]
        sid = request.query.get("session") or None
        if self._is_live(sid) and aid in Agent.REGISTRY:
            agent = Agent.REGISTRY[aid]
            detail = self.hub.vm.agent_detail(aid) or {}
            detail.update(
                live=True,
                system_prompt=agent.system_prompt,
                messages=agent.messages,
                compaction_stats=dict(agent.compaction_stats),
                inbox=list(agent.inbox),
                model=agent._model_override() or CONFIG.model or "(auto)",
                status=agent.status,
            )
            return web.json_response(detail, dumps=_dumps)
        session = self._session(sid)
        saved = session.data.agents.get(aid)
        vm = await asyncio.to_thread(self._replay, session)
        replayed = vm.agent_detail(aid)
        if saved is None and replayed is None:
            raise web.HTTPNotFound(text="no such agent")
        past: dict[str, Any] = replayed or {
            "id": aid,
            "name": (saved or {}).get("name", aid),
        }
        if saved is not None:
            past.update(
                system_prompt=saved.get("system_prompt", ""),
                messages=saved.get("messages", []),
                compaction_stats=saved.get("compaction_stats", {}),
                inbox=saved.get("inbox", []),
                status=saved.get("status", past.get("status")),
            )
        past["live"] = False
        return web.json_response(past, dumps=_dumps)

    def _project_dir(self, request: web.Request) -> Path:
        sid = request.query.get("session") or None
        if self._is_live(sid) and Agent.WORKSPACE_ROOT:
            return Path(Agent.WORKSPACE_ROOT)
        return self._session(sid).project_dir

    async def _workspace(self, request: web.Request) -> web.Response:
        sid = request.query.get("session") or None
        base = self._project_dir(request)
        if self._is_live(sid):
            attribution = self.hub.vm.file_attribution()
        else:
            attribution = (
                await asyncio.to_thread(self._replay, self._session(sid))
            ).file_attribution()
        files, truncated = await asyncio.to_thread(_list_files, base)
        for entry in files:
            entry["writes"] = attribution.get(entry["path"], [])
        return web.json_response(
            {"root": str(base), "files": files, "truncated": truncated}, dumps=_dumps
        )

    def _open_workspace_file(self, request: web.Request) -> tuple[Path, int]:
        base = self._project_dir(request)
        rel = request.query.get("path") or ""
        try:
            target = _safe_path(str(base), rel)
            fd = _safe_open(target, base, os.O_RDONLY)
        except (ValueError, OSError) as e:
            raise web.HTTPNotFound(text=f"cannot open {rel!r}: {e}") from e
        return target, fd

    async def _workspace_file(self, request: web.Request) -> web.Response:
        _target, fd = self._open_workspace_file(request)
        try:
            size = os.fstat(fd).st_size
            data = os.read(fd, PREVIEW_LIMIT + 1)
        finally:
            os.close(fd)
        truncated = len(data) > PREVIEW_LIMIT
        data = data[:PREVIEW_LIMIT]
        binary = b"\x00" in data[:8192]
        text = None
        if not binary:
            try:
                text = data.decode("utf-8")
            except UnicodeDecodeError:
                if truncated:
                    text = data.decode("utf-8", errors="ignore")
                else:
                    binary = True
        return web.json_response(
            {
                "path": request.query.get("path"),
                "size": size,
                "binary": binary,
                "truncated": truncated,
                "text": text,
            }
        )

    async def _workspace_download(self, request: web.Request) -> web.Response:
        target, fd = self._open_workspace_file(request)
        try:
            size = os.fstat(fd).st_size
            if size > DOWNLOAD_LIMIT:
                raise web.HTTPRequestEntityTooLarge(
                    max_size=DOWNLOAD_LIMIT, actual_size=size
                )
            chunks = []
            while chunk := os.read(fd, 1 << 20):
                chunks.append(chunk)
        finally:
            os.close(fd)
        return web.Response(
            body=b"".join(chunks),
            content_type="application/octet-stream",
            headers={
                "Content-Disposition": _attachment(target.name),
                **DOWNLOAD_HEADERS,
            },
        )

    async def _export(self, request: web.Request) -> web.Response:
        base = self._project_dir(request)
        body = await asyncio.to_thread(_zip_dir, base)
        return web.Response(
            body=body,
            content_type="application/zip",
            headers={
                "Content-Disposition": _attachment(f"{base.name}.zip"),
                **DOWNLOAD_HEADERS,
            },
        )

    async def _stats(self, request: web.Request) -> web.Response:
        session = self._session(request.query.get("session") or None)
        stats = await asyncio.to_thread(
            stats_module.compute, session.events_path, session.data.ceo_id
        )
        return web.json_response(stats_module.to_dict(stats), dumps=_dumps)


# -- helpers ---------------------------------------------------------------------------


def _dumps(obj: Any) -> str:
    import json

    return json.dumps(obj, default=str)


def _harden(response: web.StreamResponse) -> None:
    for key, value in SECURITY_HEADERS.items():
        response.headers.setdefault(key, value)


def _attachment(name: str) -> str:
    safe = "".join(c if c.isalnum() or c in "._-" else "_" for c in name) or "download"
    return f'attachment; filename="{safe}"'


def _list_files(base: Path) -> tuple[list[dict[str, Any]], bool]:
    out: list[dict[str, Any]] = []
    if not base.exists():
        return out, False
    for root, dirs, files in os.walk(base, followlinks=False):
        dirs.sort()
        for name in sorted(files):
            if name.endswith(".tg-edit-tmp"):
                continue
            full = Path(root) / name
            try:
                st = full.lstat()
            except OSError:
                continue
            rel = full.relative_to(base).as_posix()
            out.append(
                {
                    "path": rel,
                    "size": st.st_size,
                    "mtime": st.st_mtime,
                    "symlink": full.is_symlink(),
                }
            )
            if len(out) >= WORKSPACE_LIST_LIMIT:
                return out, True
    return out, False


def _zip_dir(base: Path) -> bytes:
    if not base.exists():
        raise web.HTTPNotFound(text="the project directory doesn't exist yet")
    buf = io.BytesIO()
    total = 0
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for root, dirs, files in os.walk(base, followlinks=False):
            dirs.sort()
            for name in sorted(files):
                full = Path(root) / name
                if full.is_symlink() or name.endswith(".tg-edit-tmp"):
                    continue
                total += full.stat().st_size
                if total > EXPORT_LIMIT:
                    raise web.HTTPRequestEntityTooLarge(
                        max_size=EXPORT_LIMIT, actual_size=total
                    )
                zf.write(full, (Path(base.name) / full.relative_to(base)).as_posix())
    return buf.getvalue()


def lan_addresses() -> list[str]:
    """This machine's private IPv4 addresses (what a phone on the LAN or VPN
    would use). No packets are sent."""
    found: set[str] = set()
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("10.255.255.255", 1))
            found.add(s.getsockname()[0])
    except OSError:
        pass
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            found.add(str(info[4][0]))
    except OSError:
        pass
    out = []
    for ip in found:
        try:
            addr = ipaddress.ip_address(ip)
        except ValueError:
            continue
        if addr.is_loopback or addr.is_unspecified:
            continue
        if addr.is_private or addr in ipaddress.ip_network("100.64.0.0/10"):
            out.append(ip)
    return sorted(out)


class WebServer:
    """Starts the app on the first free port at or above the configured one."""

    def __init__(self, web_app: WebApp, host: str, port: int) -> None:
        self.web_app = web_app
        self.host = host
        self.port = port
        self._runner: web.AppRunner | None = None

    async def start(self) -> list[str]:
        ssl_ctx = None
        if CONFIG.web_cert:
            ssl_ctx = ssl.create_default_context(ssl.Purpose.CLIENT_AUTH)
            ssl_ctx.load_cert_chain(CONFIG.web_cert, CONFIG.web_key)
        self._runner = web.AppRunner(self.web_app.app, access_log=None)
        await self._runner.setup()
        last_error: OSError | None = None
        for port in range(self.port, self.port + 20):
            site = web.TCPSite(self._runner, self.host, port, ssl_context=ssl_ctx)
            try:
                await site.start()
            except OSError as e:
                last_error = e
                continue
            self.port = port
            break
        else:
            await self._runner.cleanup()
            raise OSError(
                f"no free port in {self.port}-{self.port + 19} on {self.host}: {last_error}"
            )
        scheme = "https" if ssl_ctx else "http"
        if self.host in ("0.0.0.0", "::", ""):
            hosts = ["127.0.0.1", *lan_addresses()]
        else:
            hosts = [self.host]
        self.web_app.urls = [
            f"{scheme}://{f'[{h}]' if ':' in h else h}:{self.port}/" for h in hosts
        ]
        return self.web_app.urls

    async def stop(self) -> None:
        if self._runner is not None:
            await self._runner.cleanup()
            self._runner = None


async def open_browser(url: str) -> None:
    """Open `url` without blocking the event loop (webbrowser can block)."""
    try:
        await asyncio.to_thread(webbrowser.open, url)
    except Exception:
        logger.debug("could not open a browser", exc_info=True)
