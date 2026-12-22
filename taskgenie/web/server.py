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
  GET export?session=             zip of release/ if it has files, else of the project
                                  (scope=all / scope=release say which), streamed
  (Both take check=1: the same checks, answered as JSON, before the browser
  is sent to the download -- an error saved as a file is no answer.)
  GET stats?session=              deterministic run stats
WebSocket: /ws (see web/hub.py).
"""

from __future__ import annotations

import asyncio
import hashlib
import html
import io
import ipaddress
import logging
import os
import re
import socket
import ssl
import stat
import time
import webbrowser
from pathlib import Path
from typing import Any
from urllib.parse import urlencode

from aiohttp import web

from taskgenie import stats as stats_module
from taskgenie.artifacts import render_markdown
from taskgenie.config import CONFIG
from taskgenie.images import picture_urls
from taskgenie.llm import LLM
from taskgenie.replay import build_view, index_for
from taskgenie.runner import ActiveSession
from taskgenie.session import Session
from taskgenie.settings import SETTINGS
from taskgenie.tools.work import (
    _UNLISTED_DIRS,
    RELEASE_DIR,
    _safe_open,
    _safe_path,
    _shown_name,
    release_files,
    walk_files,
    zip_workspace,
)
from taskgenie.viewmodel import ViewModel
from taskgenie.web.hub import WebHub
from taskgenie.web.security import (
    COOKIE_MAX_AGE,
    DOWNLOAD_HEADERS,
    SECURITY_HEADERS,
    Network,
    address_allowed,
    cookie_name,
    csp_connect_src,
    origin_matches,
    public_urls,
    token_matches,
    valid_session_id,
)

logger = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).parent / "static"
PREVIEW_LIMIT = 512 * 1024
# The biggest picture the Files tab shows (a 4K screenshot is a few MB).
IMAGE_PREVIEW_LIMIT = 25 * 1024 * 1024
# How long one piece of a streamed zip may wait for the browser to take it
# before the export is given up (a tab closed mid-download).
EXPORT_WRITE_TIMEOUT = 300.0
WORKSPACE_LIST_LIMIT = 5000
# The shortest a workspace listing is reused for (seconds): see _listing.
LISTING_MIN_AGE = 2.0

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
        # session id -> (log size, mtime, stats): recomputed only when the
        # log has changed (the Stats view polls while a session runs).
        self._stats_cache: dict[str, stats_module.StatsAccumulator] = {}
        self._stats_locks: dict[str, asyncio.Lock] = {}
        # Workspace listings (see _listing): project dir -> (when, how long
        # the walk took, the listing), and one walk at a time per project.
        self._listings: dict[str, tuple[float, float, Any]] = {}
        self._listing_locks: dict[str, asyncio.Lock] = {}
        self.app = web.Application(middlewares=[self._guard], client_max_size=1024**2)
        r = self.app.router
        r.add_get("/", self._index)
        r.add_get("/ws", self._ws)
        r.add_get("/api/server", self._server)
        r.add_get("/api/pair", self._pair)
        r.add_get("/api/settings", self._settings)
        r.add_get("/api/models", self._models)
        r.add_get("/api/sessions", self._sessions)
        r.add_get("/api/sessions/{sid}/view", self._session_view)
        r.add_get("/api/agents/{aid}", self._agent)
        r.add_get("/api/agents/{aid}/picture", self._agent_picture)
        r.add_get("/api/workspace", self._workspace)
        r.add_get("/api/workspace/file", self._workspace_file)
        r.add_get("/api/workspace/download", self._workspace_download)
        r.add_get("/api/workspace/image", self._workspace_image)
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
            _harden(response, request)
            return response
        if not token_matches(request.cookies.get(self.cookie_name), self.token):
            return self._locked(request)
        try:
            response = await handler(request)
        except web.HTTPException as exc:
            _harden(exc, request)
            raise
        _harden(response, request)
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
        _harden(response, request)
        return response

    # -- pages ------------------------------------------------------------------

    async def _index(self, request: web.Request) -> web.StreamResponse:
        response = web.FileResponse(STATIC_DIR / "index.html")
        response.headers["Cache-Control"] = "no-cache"
        return response

    async def _ws(self, request: web.Request) -> web.StreamResponse:
        if not origin_matches(
            request.headers.get("Origin"), request.host, self.tls, public_urls()
        ):
            return web.Response(status=403, text="Forbidden: cross-origin WebSocket\n")
        ws = web.WebSocketResponse(heartbeat=20, max_msg_size=1024**2)
        await ws.prepare(request)
        pinned = request.query.get("session")
        await self.hub.serve(
            ws, pinned if pinned and valid_session_id(pinned) else None
        )
        return ws

    # -- REST -------------------------------------------------------------------

    async def _server(self, request: web.Request) -> web.Response:
        return web.json_response(self.hub.server_state(), dumps=_dumps)

    async def _pair(self, request: web.Request) -> web.Response:
        public = public_urls()
        # In Docker the addresses here are the container's own (172.x):
        # no phone reaches those. Only TASKGENIE_PUBLIC_URL says where.
        container = os.path.exists("/.dockerenv")
        lan = public or (
            []
            if container
            else [u for u in self.urls if "127.0.0.1" not in u and "localhost" not in u]
        )
        return web.json_response(
            {
                "urls": [f"{u}?token={self.token}" for u in (lan or self.urls)],
                "lan": bool(lan),
                "container": container,
                "host": CONFIG.web_host,
                "secure": self.tls,
            }
        )

    async def _settings(self, request: web.Request) -> web.Response:
        return web.json_response(SETTINGS.state(), dumps=_dumps)

    async def _models(self, request: web.Request) -> web.Response:
        """The models the server has, to choose from (or why it doesn't say)."""
        try:
            return web.json_response({"models": await LLM.list_models()})
        except Exception as e:  # noqa: BLE001 -- whatever is wrong with that server: the page says it
            return web.json_response({"models": [], "error": str(e)[:300]})

    async def _sessions(self, request: web.Request) -> web.Response:
        # (Reads every session's state.json: in a thread.)
        rows = await asyncio.to_thread(Session.list_all)
        for row in rows:
            row["active"] = self.hub.manager.is_running(row["session_id"])
        return web.json_response(
            {"sessions": rows, "server": self.hub.server_state()}, dumps=_dumps
        )

    async def _session(self, sid: str | None) -> Session:
        """The session a request refers to: `sid` if given, else the newest
        one. Raises HTTPNotFound."""
        sid = sid or self.hub.latest_session_id
        if not sid or not valid_session_id(sid):
            raise web.HTTPNotFound(text="no such session")
        try:
            # Without the agent files: no endpoint needs them all, and with
            # hundreds of agents reading them is the slow part. In a thread,
            # like every file read here: this loop serves every browser.
            return await asyncio.to_thread(Session.load, sid, agents=False)
        except (FileNotFoundError, ValueError) as e:
            raise web.HTTPNotFound(text=str(e)) from e

    def _live(self, sid: str | None) -> ActiveSession | None:
        """`sid` (or the newest session) if this process is running it: its
        agents are in memory and the hub has its view."""
        active = self.hub.manager.get(sid or self.hub.latest_session_id)
        if active is None or not active.running or active.org is None:
            return None
        if self.hub.view(active.session_id) is None:
            return None
        return active

    def _is_live(self, sid: str | None) -> bool:
        return self._live(sid) is not None

    def _replay(self, session: Session, until: int | None = None) -> ViewModel:
        return build_view(session, until)[0]

    async def _session_view(self, request: web.Request) -> web.Response:
        session = await self._session(request.match_info["sid"])
        idx = await asyncio.to_thread(index_for, session)
        total = len(idx)
        until_raw = request.query.get("until")
        until = None
        if until_raw not in (None, ""):
            try:
                until = max(0, min(total, int(until_raw)))
            except ValueError as e:
                raise web.HTTPBadRequest(text="until must be an integer") from e
        vm, _rows = await asyncio.to_thread(build_view, session, until)
        marks = await asyncio.to_thread(idx.marks)
        if vm.phase == "idle" or (
            until is None and not self._is_live(session.session_id)
        ):
            # Older logs have no session events, and headless runs end
            # without a closing phase; for a finished session the saved
            # status is the truth.
            vm.phase = await asyncio.to_thread(lambda: session.shown_status)
        final_report_html = None
        if vm.report is None:
            # Sessions from before `report` events: use the last report saved
            # in the session history.
            last_done = next(
                (h for h in reversed(session.data.history) if h.get("kind") == "done"),
                None,
            )
            if last_done and last_done.get("text"):
                final_report_html = await asyncio.to_thread(
                    render_markdown, last_done["text"]
                )
        return web.json_response(
            {
                "session_id": session.session_id,
                "status": session.data.status,
                "total": total,
                "until": total if until is None else until,
                "marks": marks,
                "snapshot": vm.snapshot(log_tail=1000),
                "files": vm.file_attribution(),
                "final_report_html": final_report_html,
            },
            dumps=_dumps,
        )

    async def _agent(self, request: web.Request) -> web.Response:
        aid = request.match_info["aid"]
        sid = request.query.get("session") or None
        # `until`: the agent as it was after that many events (a replay --
        # of a running session too, so this comes before the live answer).
        until_raw = request.query.get("until")
        until = None
        if until_raw not in (None, ""):
            try:
                until = max(0, int(until_raw))
            except ValueError as e:
                raise web.HTTPBadRequest(text="until must be an integer") from e
        # `fields=charter` (the system prompt, model) or `fields=detail` (the
        # rest, for a replay step): without the history, which can be MBs.
        with_history = request.query.get("fields") not in ("charter", "detail")
        active = self._live(sid) if until is None else None
        agent = (
            active.org.agents.get(aid)
            if active is not None and active.org is not None
            else None
        )
        if active is not None and agent is not None:
            vm = self.hub.view(active.session_id)
            detail = (vm.agent_detail(aid) if vm is not None else None) or {}

            def snapshot() -> dict[str, Any]:
                # On the session's loop (AGENTS.md: agents are reached with
                # active.call): copies, taken between its steps.
                return {
                    "system_prompt": agent.system_prompt,
                    "messages": list(agent.messages) if with_history else [],
                    "compaction_stats": dict(agent.compaction_stats),
                    "inbox": list(agent.inbox),
                    "model": agent._model_override() or CONFIG.model or "(auto)",
                    "status": agent.status,
                }

            try:
                live = await active.call(snapshot)
            except RuntimeError:
                live = None  # (it ended just now: as saved, below)
            if live is not None:
                live["messages"] = _picture_placeholders(live["messages"])
                detail.update(live=True, **live)
                return web.json_response(detail, dumps=_dumps)
        session = await self._session(sid)
        saved = await asyncio.to_thread(
            lambda: session.load_agent(aid, history=with_history)
        )
        vm = await asyncio.to_thread(self._replay, session, until)
        replayed = vm.agent_detail(aid)
        if saved is None and replayed is None:
            raise web.HTTPNotFound(text="no such agent")
        if until is not None and replayed is None:
            raise web.HTTPNotFound(text="not hired yet at this point of the replay")
        past: dict[str, Any] = replayed or {
            "id": aid,
            "name": (saved or {}).get("name", aid),
        }
        if saved is not None:
            past.update(
                system_prompt=saved.get("system_prompt", ""),
                messages=_picture_placeholders(saved.get("messages", [])),
                compaction_stats=saved.get("compaction_stats", {}),
                inbox=saved.get("inbox", []),
            )
            if until is None:  # the saved status is the end state
                past["status"] = saved.get("status", past.get("status"))
        past["live"] = False
        return web.json_response(past, dumps=_dumps)

    async def _agent_picture(self, request: web.Request) -> web.Response:
        """One picture of an agent's history (by its id: see
        `_picture_placeholders`), for the History tab to show on demand."""
        aid = request.match_info["aid"]
        sid = request.query.get("session") or None
        wanted = request.query.get("id", "")
        if not wanted:
            raise web.HTTPBadRequest(text="which picture? (id)")
        active = self._live(sid)
        agent = (
            active.org.agents.get(aid)
            if active is not None and active.org is not None
            else None
        )
        messages: list[dict[str, Any]] | None = None
        if active is not None and agent is not None:
            try:
                # (On the session's loop: AGENTS.md -- agents are reached
                # with active.call.)
                messages = await active.call(lambda: list(agent.messages))
            except RuntimeError:
                messages = None  # (it ended just now: as saved, below)
        if messages is None:
            session = await self._session(sid)
            saved = await asyncio.to_thread(
                lambda: session.load_agent(aid, history=True)
            )
            if saved is None:
                raise web.HTTPNotFound(text="no such agent")
            messages = saved.get("messages", [])
        found = next(
            (u for u in picture_urls(messages) if _picture_id(u) == wanted), None
        )
        if found is None or not _PICTURE_URL.match(found):
            raise web.HTTPNotFound(text="that picture isn't in the history any more")
        return web.json_response({"url": found})

    async def _project_dir(self, request: web.Request) -> Path:
        sid = request.query.get("session") or None
        active = self._live(sid)
        if active is not None:
            return active.session.project_dir
        return (await self._session(sid)).project_dir

    async def _workspace(self, request: web.Request) -> web.Response:
        sid = request.query.get("session") or None
        base = await self._project_dir(request)
        active = self._live(sid)
        live_vm = self.hub.view(active.session_id) if active is not None else None
        if live_vm is not None:
            attribution = live_vm.file_attribution()
        else:
            attribution = (
                await asyncio.to_thread(self._replay, await self._session(sid))
            ).file_attribution()
        files, truncated, skipped = await self._listing(base)
        body = {
            "root": str(base),
            # From the folder, not the listing: past its cap, release/ may
            # not be in it.
            "release": await asyncio.to_thread(release_files, base),
            "files": [
                {**entry, "writes": attribution.get(entry["path"], [])}
                for entry in files
            ],
            "truncated": truncated,
            "skipped_dirs": skipped[:50],
        }
        text = _dumps(body)
        # The same as the browser has (it polls every few seconds): said in a
        # few bytes, instead of megabytes it would draw again for nothing.
        version = hashlib.sha1(text.encode(), usedforsecurity=False).hexdigest()[:16]
        if request.query.get("since") == version:
            return web.json_response({"unchanged": True, "version": version})
        return web.json_response(text=text[:-1] + f', "version": "{version}"}}')

    async def _listing(
        self, base: Path
    ) -> tuple[list[dict[str, Any]], bool, list[str]]:
        """The workspace's files, walked again only when the last walk is
        older than five times what it took (at least LISTING_MIN_AGE): on a
        shared folder (Docker Desktop's) a stat costs a millisecond or two,
        and a big project's walk took seconds -- every 4 s, per browser. One
        walk at a time per project; browsers asking meanwhile share it."""
        key = str(base)
        lock = self._listing_locks.setdefault(key, asyncio.Lock())
        async with lock:
            hit = self._listings.get(key)
            if hit is not None and time.monotonic() - hit[0] < max(
                LISTING_MIN_AGE, 5 * hit[1]
            ):
                return hit[2]
            start = time.monotonic()
            result = await asyncio.to_thread(_list_files, base)
            self._listings.pop(key, None)
            self._listings[key] = (time.monotonic(), time.monotonic() - start, result)
            while len(self._listings) > 8:
                gone = next(iter(self._listings))
                self._listings.pop(gone)
                self._listing_locks.pop(gone, None)
            return result

    async def _open_workspace_file(self, request: web.Request) -> tuple[Path, int]:
        base = await self._project_dir(request)
        rel = request.query.get("path") or ""
        try:
            target = _safe_path(str(base), rel, "workspace")
            fd = _safe_open(target, base, os.O_RDONLY)
        except (ValueError, OSError) as e:
            raise web.HTTPNotFound(text=f"cannot open {rel!r}: {e}") from e
        return target, fd

    async def _workspace_file(self, request: web.Request) -> web.Response:
        _target, fd = await self._open_workspace_file(request)
        try:
            size = os.fstat(fd).st_size
            data = await asyncio.to_thread(os.read, fd, PREVIEW_LIMIT + 1)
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
        # A picture the Files tab can show (/api/workspace/image): by what the
        # file holds, not its name.
        image = _image_kind(data) if size <= IMAGE_PREVIEW_LIMIT else None
        return web.json_response(
            {
                "path": request.query.get("path"),
                "size": size,
                "binary": binary,
                "truncated": truncated,
                "text": text,
                "image": image,
            }
        )

    async def _workspace_download(self, request: web.Request) -> web.StreamResponse:
        target, fd = await self._open_workspace_file(request)
        try:
            # No size cap: it's sent in pieces, never held whole.
            size = os.fstat(fd).st_size
            if request.query.get("check"):
                return web.json_response({"ok": True, "size": size})
            return await _send_file(
                request,
                fd,
                size,
                "application/octet-stream",
                {"Content-Disposition": _attachment(target.name)},
            )
        finally:
            os.close(fd)

    async def _workspace_image(self, request: web.Request) -> web.StreamResponse:
        """A workspace picture for the Files tab's <img>: only a PNG, JPEG,
        GIF or WebP by its first bytes (never SVG, which can hold script),
        sent as that type with the downloads' sandbox and nosniff -- opened
        on its own, it's a picture, never a page on the UI's origin."""
        _target, fd = await self._open_workspace_file(request)
        try:
            size = os.fstat(fd).st_size
            if size > IMAGE_PREVIEW_LIMIT:
                raise web.HTTPRequestEntityTooLarge(
                    max_size=IMAGE_PREVIEW_LIMIT, actual_size=size
                )
            kind = _image_kind(await asyncio.to_thread(os.pread, fd, 16, 0))
            if kind is None:
                raise web.HTTPUnsupportedMediaType(
                    text="not a PNG, JPEG, GIF or WebP picture: download it to open"
                )
            return await _send_file(request, fd, size, f"image/{kind}", {})
        finally:
            os.close(fd)

    async def _export(self, request: web.Request) -> web.StreamResponse:
        base = await self._project_dir(request)
        # Nothing selected: the release/ folder if there is one, else the
        # whole project. ?scope=all / ?scope=release says which, for a
        # button that labelled one (release: 404 if there's none).
        scope = request.query.get("scope")
        has_release = await asyncio.to_thread(release_files, base)
        if scope == "release" and not has_release:
            raise web.HTTPNotFound(text="there is no release/ folder with files yet")
        release = has_release and scope != "all"
        if not await asyncio.to_thread(base.is_dir):
            raise web.HTTPNotFound(text="the project directory doesn't exist yet")
        name = f"{base.name}-release.zip" if release else f"{base.name}.zip"
        if request.query.get("check"):
            return web.json_response({"ok": True, "name": name})
        # Streamed as it's zipped (in a thread): no size cap, no copy on
        # disk, and the browser's download starts at once. No length, so no
        # percentage; a failure part-way breaks the connection, and the
        # browser says the download failed (not a short zip that "worked").
        response = web.StreamResponse(
            headers={
                "Content-Type": "application/zip",
                "Content-Disposition": _attachment(name),
                **DOWNLOAD_HEADERS,
            }
        )
        _harden(response, request)  # sent with prepare(), before the middleware
        await response.prepare(request)
        sink = _ResponseSink(asyncio.get_running_loop(), response)
        only = RELEASE_DIR if release else None

        def build() -> None:
            with io.BufferedWriter(sink, 1 << 20) as out:
                zip_workspace(base, None, out, only)

        try:
            await asyncio.to_thread(build)
        except Exception as e:  # noqa: BLE001 -- the browser went, a disk error ...: the download ends here
            logger.info("export of %s stopped: %s", base.name, e)
            if request.transport is not None:
                request.transport.close()
            return response
        finally:
            sink.gone = True  # a thread still writing (we were cancelled) stops
        await response.write_eof()
        return response

    async def _stats(self, request: web.Request) -> web.Response:
        """A session's stats, kept per session and fed only the log rows
        added since the last request (a running session's log grows to
        hundreds of MB). One request at a time per session."""
        session = await self._session(request.query.get("session") or None)
        sid = session.session_id
        lock = self._stats_locks.setdefault(sid, asyncio.Lock())
        async with lock:
            acc = self._stats_cache.get(sid)
            try:
                size = session.events_path.stat().st_size
            except FileNotFoundError:
                size = 0
            if acc is None or size < acc.offset:  # new, or the log was replaced
                acc = stats_module.StatsAccumulator(session.data.ceo_id)
            self._stats_cache.pop(sid, None)
            self._stats_cache[sid] = acc  # most recently used last
            while len(self._stats_cache) > 8:
                gone = next(iter(self._stats_cache))
                self._stats_cache.pop(gone)
                self._stats_locks.pop(gone, None)
            out = await asyncio.to_thread(
                lambda: stats_module.to_dict(
                    acc.feed_from(session.events_path).result()
                )
            )
        return web.json_response(out, dumps=_dumps)


# -- helpers ---------------------------------------------------------------------------


def _dumps(obj: Any) -> str:
    import json

    return json.dumps(obj, default=str)


def _harden(response: web.StreamResponse, request: web.Request) -> None:
    for key, value in SECURITY_HEADERS.items():
        response.headers.setdefault(key, value)
    # The page's WebSocket may only go back to this server, not to any host.
    if "Content-Security-Policy" in response.headers and request.host:
        response.headers["Content-Security-Policy"] = response.headers[
            "Content-Security-Policy"
        ].replace("connect-src 'self' ws: wss:", csp_connect_src(request.host))


async def _send_file(
    request: web.Request,
    fd: int,
    size: int,
    content_type: str,
    headers: dict[str, str],
) -> web.StreamResponse:
    """A workspace file sent from `fd` with the downloads' headers, in 1 MB
    pieces each read in a thread: a big file read (or buffered whole) on the
    event loop would stall every session."""
    response = web.StreamResponse(headers={**headers, **DOWNLOAD_HEADERS})
    response.content_type = content_type
    response.content_length = size
    _harden(response, request)  # sent with prepare(), before the middleware
    await response.prepare(request)
    remaining = size
    while remaining > 0:
        chunk = await asyncio.to_thread(os.read, fd, min(remaining, 1 << 20))
        if not chunk:
            break  # the file shrank meanwhile: the client sees it short
        remaining -= len(chunk)
        await response.write(chunk)
    await response.write_eof()
    return response


def _image_kind(head: bytes) -> str | None:
    """The kind of picture a file's first bytes say it is: the bitmaps a
    browser shows (and view_image takes), or None."""
    if head.startswith(b"\x89PNG\r\n\x1a\n"):
        return "png"
    if head.startswith(b"\xff\xd8\xff"):
        return "jpeg"
    if head.startswith((b"GIF87a", b"GIF89a")):
        return "gif"
    if head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return "webp"
    return None


def _attachment(name: str) -> str:
    safe = "".join(c if c.isalnum() or c in "._-" else "_" for c in name) or "download"
    return f'attachment; filename="{safe}"'


def _list_files(base: Path) -> tuple[list[dict[str, Any]], bool, list[str]]:
    """The workspace's files (through folder handles: never into a linked
    folder, even one swapped in while it walks), the cap reached or not,
    and the dependency / cache folders not listed -- they filled the cap
    and hid the deliverables (node_modules sorts first)."""
    out: list[dict[str, Any]] = []
    skipped: list[str] = []
    if not base.exists():
        return out, False, skipped
    for full in walk_files(base, skip_dirs=_UNLISTED_DIRS, skipped=skipped):
        if full.name.endswith((".tg-edit-tmp", ".tg-tmp")):
            continue
        try:
            st = full.lstat()
        except OSError:
            continue
        rel = full.relative_to(base).as_posix()
        shown = _shown_name(rel)
        out.append(
            {
                # (Not UTF-8: listed with U+FFFD; it can't be opened by that
                # name -- said so, rather than the page failing on it.)
                "path": shown,
                **({"bad_name": True} if shown != rel else {}),
                "size": st.st_size,
                "mtime": st.st_mtime,
                "symlink": stat.S_ISLNK(st.st_mode),
                # Another name for a file elsewhere: not shown or downloaded.
                "hardlink": stat.S_ISREG(st.st_mode) and st.st_nlink > 1,
            }
        )
        if len(out) >= WORKSPACE_LIST_LIMIT:
            return out, True, skipped
    return out, False, skipped


# The pictures the History tab shows: the bitmaps view_image makes.
_PICTURE_URL = re.compile(r"data:image/(png|jpeg|gif|webp);base64,")


def _picture_id(url: str) -> str:
    """A picture's id in a history, the same in every process: its length
    and a hash of its ends (a whole 11 MB picture hashed for every history
    request would hold the loop)."""
    ends = (url[:65536] + url[-65536:]).encode("utf-8", "replace")
    return f"{len(url):x}-{hashlib.sha1(ends, usedforsecurity=False).hexdigest()[:16]}"


def _picture_placeholders(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """An agent's history without its pictures' data. One picture is up to
    ~11 MB of base64: a history of them, encoded in one json.dumps on the
    web UI's loop, held up every session. Each becomes {"type": "picture",
    "id", "kind", "bytes"}, and the History tab loads it on demand by id
    (/api/agents/{aid}/picture?id=) -- not by place: a compaction in
    between moved the places, and "Show" gave another picture."""
    out: list[dict[str, Any]] = []
    n = 0
    for m in messages:
        content = m.get("content")
        if not isinstance(content, list) or not any(
            isinstance(p, dict) and p.get("type") == "image_url" for p in content
        ):
            out.append(m)
            continue
        parts: list[Any] = []
        for p in content:
            if isinstance(p, dict) and p.get("type") == "image_url":
                url = str((p.get("image_url") or {}).get("url", ""))
                kind = _PICTURE_URL.match(url)
                parts.append(
                    {
                        "type": "picture",
                        "id": _picture_id(url),
                        "n": n,
                        "kind": kind.group(1) if kind else "",
                        "bytes": len(url.partition(",")[2]) * 3 // 4,
                    }
                )
                n += 1
            else:
                parts.append(p)
        out.append({**m, "content": parts})
    return out


class _ResponseSink(io.RawIOBase):
    """A write-only, unseekable file over a streamed response, for a thread
    (zipfile writes a stream with data descriptors). Each write waits until
    the loop has sent it: the browser's pace is the zip's."""

    def __init__(self, loop: asyncio.AbstractEventLoop, response: web.StreamResponse):
        self.loop = loop
        self.response = response
        self.gone = False

    def writable(self) -> bool:
        return True

    def write(self, b: Any) -> int:
        if self.gone:
            raise ConnectionResetError("the download was stopped")
        data = bytes(b)
        done = asyncio.run_coroutine_threadsafe(self.response.write(data), self.loop)
        try:
            done.result(EXPORT_WRITE_TIMEOUT)
        except TimeoutError:
            done.cancel()
            raise
        return len(data)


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
