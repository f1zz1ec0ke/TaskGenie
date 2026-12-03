"""The web hub: projects bus events into a ViewModel and keeps every
connected browser in sync.

  - One bus subscription feeds the ViewModel (only the active session's
    events are applied; see events.SESSION_ID).
  - Every FLUSH_INTERVAL the hub sends each browser the changes since the
    last flush, batched into one message.
  - Live token streams (live.LIVE) go only to browsers watching that agent.
  - If a browser falls behind (its send queue fills) or the bus dropped
    events for us, that browser gets a fresh full snapshot instead of a
    patch it couldn't apply correctly.
  - Commands from browsers (answer a prompt, message / pause / fire an
    agent, start or resume a session) are executed here.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
from typing import Any

from aiohttp import web

from taskgenie.agent import Agent
from taskgenie.event_logger import read_events
from taskgenie.events import BUS, SESSION_ID, Event
from taskgenie.interaction import FOLLOWUP_COMMANDS, PromptBroker
from taskgenie.live import LIVE
from taskgenie.runner import SessionManager
from taskgenie.session import Session
from taskgenie.viewmodel import ViewModel
from taskgenie.web.security import valid_session_id

logger = logging.getLogger(__name__)

FLUSH_INTERVAL = 0.1
OUT_QUEUE_MAX = 2000
MAX_MESSAGE_CHARS = 20_000


def coalesce_deltas(deltas: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Merge runs of same-kind text deltas so a burst of tokens is one
    message entry, not hundreds."""
    out: list[dict[str, Any]] = []
    for d in deltas:
        prev = out[-1] if out else None
        kind = d.get("type")
        if (
            prev is not None
            and kind in ("content", "reasoning", "tool_args")
            and prev.get("type") == kind
            and prev.get("index") == d.get("index")
        ):
            prev["text"] = prev.get("text", "") + d.get("text", "")
        else:
            out.append(dict(d))
    return out


class Connection:
    def __init__(self, ws: web.WebSocketResponse) -> None:
        self.ws = ws
        self.watching: str | None = None
        self.live: list[dict[str, Any]] = []
        self.needs_resync = False
        self.out: asyncio.Queue[str] = asyncio.Queue(maxsize=OUT_QUEUE_MAX)
        self.writer: asyncio.Task[None] | None = None

    def send(self, msg: dict[str, Any]) -> None:
        if self.needs_resync:
            return  # a snapshot is coming; don't queue patches it supersedes
        try:
            self.out.put_nowait(json.dumps(msg, default=str))
        except asyncio.QueueFull:
            self.needs_resync = True
            while not self.out.empty():
                self.out.get_nowait()

    async def write_loop(self) -> None:
        while True:
            data = await self.out.get()
            await self.ws.send_str(data)


class CommandError(Exception):
    pass


class WebHub:
    def __init__(
        self,
        manager: SessionManager,
        broker: PromptBroker,
        *,
        mode: str,
        server_info: dict[str, Any],
    ) -> None:
        self.manager = manager
        self.broker = broker
        self.mode = mode  # "run" (one session, then exit) or "serve"
        self.server_info = server_info
        self.vm = ViewModel(None)
        self.conns: set[Connection] = set()
        self._queue: asyncio.Queue[Event] | None = None
        self._dropped_seen = 0
        self._live_state: dict[str, bool] = {}
        self._resync_all = False
        self._sessions_changed = False
        self._tasks: list[asyncio.Task[None]] = []
        manager.add_listener(self._on_session)
        LIVE.add_listener(self._on_live)

    # -- lifecycle ---------------------------------------------------------------

    async def start(self) -> None:
        self._queue = BUS.subscribe(maxsize=100_000)
        self._tasks = [
            asyncio.create_task(self._consume(), name="web-consume"),
            asyncio.create_task(self._flush_loop(), name="web-flush"),
        ]

    async def stop(self) -> None:
        for task in self._tasks:
            task.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        self._tasks = []
        if self._queue is not None:
            BUS.unsubscribe(self._queue)
            self._queue = None
        LIVE.remove_listener(self._on_live)
        for conn in list(self.conns):
            with contextlib.suppress(Exception):
                await conn.ws.close()

    def _on_session(self, event: str, session: Session) -> None:
        if event == "starting":
            self.vm.reset(
                session.session_id,
                {
                    "session_id": session.session_id,
                    "task": session.data.task,
                    "project_dir": str(session.project_dir),
                    "started_at": session.data.started_at,
                },
            )
            # A resumed session already has history: replay its log first so
            # counters, activity, the event log and file attribution carry
            # on from where it stopped. (Runs before the session emits
            # anything new; those events arrive through the bus after.)
            try:
                for row in read_events(session.events_path):
                    self.vm.apply_dict(row)
            except Exception:
                logger.warning(
                    "could not replay %s", session.events_path, exc_info=True
                )
            self.vm.restarted()
            self.vm.phase = "running"
            self.vm.prompt = None
            self.vm.take_changes()  # everyone gets a fresh snapshot below
            self._resync_all = True
        self._sessions_changed = True

    async def _consume(self) -> None:
        assert self._queue is not None
        while True:
            event = await self._queue.get()
            try:
                self.vm.apply(event)
            except Exception:
                logger.warning("view model failed on %s", event.kind, exc_info=True)

    def _on_live(self, agent_id: str, delta: dict[str, Any]) -> None:
        kind = delta.get("type")
        if kind == "begin":
            self._live_state[agent_id] = True
        elif kind == "end":
            self._live_state[agent_id] = False
        for conn in self.conns:
            if conn.watching == agent_id:
                conn.live.append(delta)

    # -- pushing ---------------------------------------------------------------

    async def _flush_loop(self) -> None:
        while True:
            await asyncio.sleep(FLUSH_INTERVAL)
            try:
                self.flush()
            except Exception:
                logger.warning("web flush failed", exc_info=True)

    def flush(self) -> None:
        if self._queue is not None:
            dropped = BUS.dropped_count(self._queue)
            if dropped > self._dropped_seen:
                # We missed events; the projection may be wrong. Rebuild what
                # we can from live agent state and resync everyone.
                self._dropped_seen = dropped
                self._resync_all = True
        resync_all, self._resync_all = self._resync_all, False
        changes = self.vm.take_changes()
        live_state, self._live_state = self._live_state, {}
        sessions_changed, self._sessions_changed = self._sessions_changed, False
        snapshot: dict[str, Any] | None = None
        for conn in list(self.conns):
            if resync_all or conn.needs_resync:
                conn.needs_resync = False
                if snapshot is None:
                    snapshot = self.snapshot_message()
                conn.send(snapshot)
                conn.live = []
                if conn.watching:
                    self._send_watch_state(conn)
            else:
                if changes is not None:
                    conn.send(
                        {
                            "t": "patch",
                            "agents": changes["agents"],
                            "log": changes["log"],
                            "activity": [
                                {"agent_id": aid, **entry}
                                for aid, entry in changes["activity"]
                                if aid == conn.watching
                            ],
                            "session": changes.get("session"),
                        }
                    )
                if live_state:
                    conn.send({"t": "live_state", "states": live_state})
                if conn.live and conn.watching:
                    conn.send(
                        {
                            "t": "live",
                            "agent_id": conn.watching,
                            "deltas": coalesce_deltas(conn.live),
                        }
                    )
                    conn.live = []
            if sessions_changed:
                conn.send({"t": "sessions_changed", "server": self.server_state()})

    def server_state(self) -> dict[str, Any]:
        return {
            **self.server_info,
            "mode": self.mode,
            "busy": self.manager.busy,
            "active_session": self.manager.session_id if self.manager.busy else None,
        }

    def snapshot_message(self) -> dict[str, Any]:
        active = self.manager.session_id if self.manager.busy else None
        if active is not None and self.vm.session_id == active:
            # Safety net for agents whose spawn events we never saw. Their
            # changes stay queued: the next patch takes them to every other
            # browser too (an agent patch is an upsert, so the one getting
            # this snapshot doesn't mind seeing them twice).
            self.vm.seed_from_registry(Agent.REGISTRY)
        return {
            "t": "snapshot",
            "server": self.server_state(),
            "session": self.vm.snapshot() if self.vm.session_id else None,
            "live": LIVE.active(),
        }

    def _send_watch_state(self, conn: Connection) -> None:
        aid = conn.watching
        if aid is None:
            return
        conn.send({"t": "agent_detail", "agent": self.vm.agent_detail(aid)})
        conn.send({"t": "live_snapshot", "agent_id": aid, "gen": LIVE.snapshot(aid)})

    # -- connections -------------------------------------------------------------

    async def serve(self, ws: web.WebSocketResponse) -> None:
        # Hand everyone already connected what's pending first: the snapshot
        # below includes it, and if it stayed queued the next patch would
        # repeat it (duplicated log lines) to the new browser.
        self.flush()
        conn = Connection(ws)
        self.conns.add(conn)
        conn.writer = asyncio.create_task(conn.write_loop(), name="web-writer")
        conn.send(self.snapshot_message())
        try:
            async for raw in ws:
                if raw.type != web.WSMsgType.TEXT:
                    continue
                try:
                    msg = json.loads(raw.data)
                except ValueError:
                    continue
                if not isinstance(msg, dict):
                    continue
                req_id = msg.get("id")
                try:
                    result = await self.handle(conn, msg)
                    if req_id is not None:
                        conn.send(
                            {"t": "ack", "id": req_id, "ok": True, **(result or {})}
                        )
                except CommandError as e:
                    if req_id is not None:
                        conn.send(
                            {"t": "ack", "id": req_id, "ok": False, "error": str(e)}
                        )
        finally:
            self.conns.discard(conn)
            if conn.writer is not None:
                conn.writer.cancel()
                await asyncio.gather(conn.writer, return_exceptions=True)

    # -- commands ------------------------------------------------------------------

    async def handle(
        self, conn: Connection, msg: dict[str, Any]
    ) -> dict[str, Any] | None:
        kind = msg.get("t")
        if kind == "watch":
            aid = msg.get("agent_id")
            # Same as on connect: the detail sent below already holds any
            # pending activity, which mustn't follow in the next patch too.
            self.flush()
            conn.watching = aid if isinstance(aid, str) and aid else None
            conn.live = []
            self._send_watch_state(conn)
            return None
        if kind == "hello":
            return None
        if kind in ("reply", "abandon"):
            text = (
                None
                if kind == "abandon"
                else _text(msg.get("text"), "Your reply is empty.")
            )
            if not self.broker.reply(msg.get("prompt_id"), text):
                raise CommandError("That prompt is no longer open.")
            return None
        if kind == "command":
            name = str(msg.get("name") or "")
            command = f"/{name}"
            if command not in FOLLOWUP_COMMANDS:
                raise CommandError(f"Unknown command {command}.")
            pending = self.broker.pending
            if pending is None or pending.kind != "followup":
                raise CommandError(f"{command} is only available between turns.")
            self.broker.reply(pending.id, command)
            return None
        if kind in ("agent_message", "agent_pause", "agent_resume", "agent_fire"):
            return self._agent_command(kind, msg)
        if kind == "start_session":
            self._require_serve()
            task = _text(msg.get("task"), "Describe the task first.")
            project = (msg.get("project") or "").strip() or None
            try:
                self.manager.start_new(task, project=project)
            except (RuntimeError, ValueError, OSError) as e:
                raise CommandError(str(e)) from e
            return {"session_id": self.manager.session_id}
        if kind == "resume_session":
            self._require_serve()
            sid = str(msg.get("session_id") or "")
            if not valid_session_id(sid):
                raise CommandError("Invalid session id.")
            try:
                self.manager.resume(sid)
            except (RuntimeError, ValueError, FileNotFoundError) as e:
                raise CommandError(str(e)) from e
            return {"session_id": self.manager.session_id}
        if kind == "stop_session":
            if not self.manager.busy:
                raise CommandError("No session is running.")
            await self.manager.shutdown()
            return None
        raise CommandError(f"Unknown request {kind!r}.")

    def _require_serve(self) -> None:
        if self.mode != "serve":
            raise CommandError(
                "Starting or resuming sessions from the browser needs `taskgenie --serve`."
            )
        if self.manager.busy:
            raise CommandError("A session is already running. Stop or finish it first.")

    def _agent_command(self, kind: str, msg: dict[str, Any]) -> dict[str, Any] | None:
        if not self.manager.busy:
            raise CommandError("No session is running.")
        aid = msg.get("agent_id")
        agent = Agent.REGISTRY.get(aid) if isinstance(aid, str) else None
        if agent is None:
            raise CommandError("That agent isn't part of the running session.")
        targets = _subtree(agent) if msg.get("subtree") else [agent]
        # Run inside the session's context so the events this causes are
        # tagged with its id like the agents' own.
        token = SESSION_ID.set(self.manager.session_id)
        try:
            if kind == "agent_message":
                text = _text(msg.get("text"), "The message is empty.")
                if len(text) > MAX_MESSAGE_CHARS:
                    raise CommandError(
                        f"Messages are limited to {MAX_MESSAGE_CHARS:,} characters."
                    )
                agent.post_user_message(text)
                running = agent.status == "working"
                return {
                    "delivery": "next turn" if running else "when it next runs",
                }
            if kind == "agent_pause":
                for a in targets:
                    a.pause()
                return {"count": len(targets)}
            if kind == "agent_resume":
                for a in targets:
                    a.resume()
                return {"count": len(targets)}
            try:
                return {"result": agent.fire_by_user(str(msg.get("reason") or ""))}
            except ValueError as e:
                raise CommandError(str(e)) from e
        finally:
            SESSION_ID.reset(token)


def _text(value: Any, empty_error: str) -> str:
    text = str(value or "").strip()
    if not text:
        raise CommandError(empty_error)
    return text


def _subtree(agent: Agent) -> list[Agent]:
    out = [agent]
    for child in agent.children:
        out.extend(_subtree(child))
    return out
