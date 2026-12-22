"""The web hub: projects bus events into a ViewModel per session and keeps
every connected browser in sync.

  - One bus subscription feeds the ViewModels: each event goes to the view
    of the session it's tagged with (see events.SESSION_ID). The server can
    run several sessions at once; each browser connection watches one
    (by default whichever started most recently).
  - Every FLUSH_INTERVAL the hub sends each browser the changes to its
    session since the last flush, batched into one message.
  - Live token streams (live.LIVE) go only to browsers watching that agent.
  - The model queue (scheduler) goes to every browser, at most once a flush.
  - If a browser falls behind (its send queue fills) or the bus dropped
    events for us, that browser gets a fresh full snapshot instead of a
    patch it couldn't apply correctly.
  - Commands from browsers (answer a prompt, message / pause / fire an
    agent, start, resume or stop a session) are executed here.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import threading
import time
from typing import Any

from aiohttp import web

from taskgenie.agent import Agent
from taskgenie.config import CONFIG
from taskgenie.events import BUS, Event
from taskgenie.interaction import FOLLOWUP_COMMANDS, PromptBroker
from taskgenie.live import LIVE
from taskgenie.llm import LLM
from taskgenie.replay import build_view, update_checkpoint
from taskgenie.runner import ActiveSession, SessionManager
from taskgenie.scheduler import SlotScheduler
from taskgenie.session import Session
from taskgenie.settings import SETTINGS
from taskgenie.viewmodel import ViewModel
from taskgenie.web.security import valid_session_id

logger = logging.getLogger(__name__)

FLUSH_INTERVAL = 0.1
OUT_QUEUE_MAX = 2000
MAX_MESSAGE_CHARS = 20_000
# Views of finished sessions kept for browsers still looking at them.
KEEP_ENDED_VIEWS = 8
# A running session's view checkpoint is refreshed once its log has grown
# this much (checked every CHECKPOINT_INTERVAL seconds).
CHECKPOINT_EVERY_BYTES = 4 * 1024 * 1024
CHECKPOINT_INTERVAL = 60.0
# Most often the model queue is pushed to browsers (seconds).
SCHED_INTERVAL = 1.0
# Commands handled one after another, in the order sent (what the tab shows
# depends on their order); the rest each run on their own.
_IN_ORDER = frozenset({"watch", "watch_session", "hello"})


def coalesce_deltas(deltas: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Merge runs of same-kind text deltas so a burst of tokens is one
    message entry, not hundreds."""
    out: list[dict[str, Any]] = []
    for d in deltas:
        prev: dict[str, Any] = out[-1] if out else {}
        kind = d.get("type")
        if (
            prev
            and kind in ("content", "reasoning", "tool_args")
            and prev.get("type") == kind
            and prev.get("index") == d.get("index")
        ):
            prev["text"] = prev.get("text", "") + d.get("text", "")
            if "seq" in d:
                prev["seq"] = d["seq"]  # the run's text goes up to its last piece
        else:
            out.append(dict(d))
    return out


def after_snapshot(
    deltas: list[dict[str, Any]], floor: int
) -> tuple[list[dict[str, Any]], int]:
    """The pieces a browser doesn't have yet: those numbered past `floor`
    (the last piece in the snapshot it was sent), until a new generation
    begins (numbered from 1 again). Returns them and the floor after.
    Filtered here, before coalescing: a merged run that straddled the
    snapshot's number was dropped whole by the browser."""
    out = []
    for d in deltas:
        if d.get("type") == "begin":
            floor = 0
            out.append(d)
        elif isinstance(d.get("seq"), int) and d["seq"] <= floor:
            continue
        else:
            out.append(d)
    return out, floor


class Connection:
    def __init__(self, ws: web.WebSocketResponse) -> None:
        self.ws = ws
        # The session this browser shows, and whether it should switch to a
        # session that starts later (until the user picks one).
        self.session_id: str | None = None
        self.follow_latest = True
        self.watching: str | None = None  # agent whose detail / tokens it gets
        self.live: list[dict[str, Any]] = []
        # The last streamed piece the watched agent's snapshot held: the
        # browser has the pieces up to it (see after_snapshot).
        self.live_floor = 0
        self.needs_resync = False
        self.out: asyncio.Queue[str] = asyncio.Queue(maxsize=OUT_QUEUE_MAX)
        self.writer: asyncio.Task[None] | None = None

    def send(self, msg: dict[str, Any]) -> None:
        ack = msg.get("t") == "ack"
        if self.needs_resync and not ack:
            return  # a snapshot is coming; don't queue patches it supersedes
        data = json.dumps(msg, default=str)
        try:
            self.out.put_nowait(data)
        except asyncio.QueueFull:
            # Drop the queued updates (the snapshot replaces them) but keep
            # replies to commands: the browser is waiting on those, and a
            # command that ran but never answered invites a retry.
            self.needs_resync = True
            kept = []
            while not self.out.empty():
                queued = self.out.get_nowait()
                if queued.startswith('{"t": "ack"'):
                    kept.append(queued)
            for queued in [*kept, data] if ack else kept:
                self.out.put_nowait(queued)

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
        scheduler: SlotScheduler | None = None,
    ) -> None:
        self.manager = manager
        self.broker = broker
        self.mode = mode  # "run" (one session, then exit) or "serve"
        self.server_info = server_info
        # session id -> its projection; insertion order = start order
        self.views: dict[str, ViewModel] = {}
        self.latest_session_id: str | None = None
        # Sessions whose view is being rebuilt from their log (in a thread):
        # their live events wait here until it's done.
        self._loading: dict[str, list[Event]] = {}
        self._checkpointing: set[str] = set()
        self._checkpointed_size: dict[str, int] = {}
        self._background: set[asyncio.Task[Any]] = set()
        self.conns: set[Connection] = set()
        self._queue: asyncio.Queue[Event] | None = None
        self._dropped_seen = 0
        self._live_state: dict[str, bool] = {}
        # Live tokens arrive on the sessions' threads: they're buffered
        # (per connection, and _live_state) under this lock.
        self._live_lock = threading.Lock()
        self._resync_all = False
        self._sessions_changed = False
        self._tasks: list[asyncio.Task[None]] = []
        self.scheduler = scheduler or LLM.scheduler
        self._sched_changed = False
        self._sched_sent = 0.0
        self._running_sig: tuple[tuple[str, str, bool], ...] = ()
        manager.add_listener(self._on_session)
        LIVE.add_listener(self._on_live)
        self.scheduler.add_listener(self._on_sched)

    # -- lifecycle ---------------------------------------------------------------

    async def start(self) -> None:
        self._queue = BUS.subscribe(maxsize=100_000)
        self._tasks = [
            asyncio.create_task(self._consume(), name="web-consume"),
            asyncio.create_task(self._flush_loop(), name="web-flush"),
            asyncio.create_task(self._checkpoint_loop(), name="web-checkpoints"),
        ]

    async def stop(self) -> None:
        for task in [*self._tasks, *self._background]:
            task.cancel()
        await asyncio.gather(*self._tasks, *self._background, return_exceptions=True)
        self._tasks = []
        self._background = set()
        if self._queue is not None:
            BUS.unsubscribe(self._queue)
            self._queue = None
        LIVE.remove_listener(self._on_live)
        self.scheduler.remove_listener(self._on_sched)
        for conn in list(self.conns):
            with contextlib.suppress(Exception):
                await conn.ws.close()

    # -- sessions ------------------------------------------------------------------

    def view(self, session_id: str | None) -> ViewModel | None:
        return self.views.get(session_id) if session_id else None

    def open_view(self, session_id: str, info: dict[str, Any]) -> ViewModel:
        """A fresh projection for `session_id` (replacing any old one)."""
        vm = ViewModel(session_id)
        vm.info = dict(info)
        self.views.pop(session_id, None)
        self.views[session_id] = vm
        self.latest_session_id = session_id
        return vm

    def _on_session(self, event: str, active: ActiveSession) -> None:
        session = active.session
        sid = session.session_id
        if event == "starting":
            vm = self.open_view(sid, _info(session))
            vm.phase = "running"
            self._loading.pop(sid, None)  # an older load of it is now stale
            # Measured by the session before it started writing (here,
            # later, rows it had written since were counted twice).
            size = active.log_offset
            if size:
                # A resumed session already has history: rebuild its view
                # (counters, activity, the event log, file attribution) from
                # the log written so far -- in a thread, it can be big. Its
                # new events are held until then; they're past `size`, so
                # nothing is applied twice.
                held: list[Event] = []
                self._loading[sid] = held
                self._spawn(self._load_view(session, size, held))
            for conn in self.conns:
                if conn.session_id == sid or conn.follow_latest:
                    conn.session_id = sid
                    conn.watching = None
                    conn.needs_resync = True
        elif event == "ended":
            self._prune_views()
            # Next time this session is opened (resumed, replayed), its view
            # starts from here instead of the top of the log.
            self._spawn(self._checkpoint(session))
        self._sessions_changed = True

    def _spawn(self, coro: Any) -> None:
        task = asyncio.get_running_loop().create_task(coro)
        self._background.add(task)
        task.add_done_callback(self._background.discard)

    async def _load_view(self, session: Session, size: int, held: list[Event]) -> None:
        """Rebuild a resumed session's view from its log (up to `size`),
        then apply the live events `held` back meanwhile. If the session was
        started again before this finished, a newer load owns the view and
        this one's result is dropped."""
        sid = session.session_id
        try:
            vm, _rows = await asyncio.to_thread(build_view, session, end_offset=size)
        except Exception:
            logger.warning("could not rebuild the view of %s", sid, exc_info=True)
            vm = ViewModel(sid)
        if self._loading.get(sid) is not held:
            return  # superseded by a newer start of this session
        del self._loading[sid]
        vm.info = _info(session)
        vm.restarted()
        vm.phase = "running"
        vm.prompt = None
        if self.views.get(sid) is None:
            return  # pruned meanwhile
        self.views[sid] = vm
        for event in held:
            self._apply(vm, event)
        vm.take_changes()  # its viewers get a fresh snapshot
        for conn in self.conns:
            if conn.session_id == sid:
                conn.needs_resync = True

    async def _checkpoint(self, session: Session) -> None:
        sid = session.session_id
        if sid in self._checkpointing:
            return
        self._checkpointing.add(sid)
        try:
            size = session.events_path.stat().st_size
            await asyncio.to_thread(update_checkpoint, session)
            self._checkpointed_size[sid] = size
        except FileNotFoundError:
            pass
        except Exception:
            logger.warning("view checkpoint for %s failed", sid, exc_info=True)
        finally:
            self._checkpointing.discard(sid)

    async def _checkpoint_loop(self) -> None:
        while True:
            await asyncio.sleep(CHECKPOINT_INTERVAL)
            for active in self.manager.running():
                try:
                    size = active.session.events_path.stat().st_size
                except (FileNotFoundError, AttributeError):
                    continue
                # Every 4 MB of log at first, then every quarter of what's
                # there: a checkpoint of a big session's view is tens of MB
                # to write, so their number grows with the log's logarithm.
                done = self._checkpointed_size.get(active.session_id, 0)
                if size - done >= max(CHECKPOINT_EVERY_BYTES, done // 4):
                    self._spawn(self._checkpoint(active.session))

    def _prune_views(self) -> None:
        watched = {c.session_id for c in self.conns}
        ended = [
            sid
            for sid in self.views
            if not self.manager.is_running(sid) and sid != self.latest_session_id
        ]
        for sid in ended[: max(0, len(ended) - KEEP_ENDED_VIEWS)]:
            if sid not in watched:
                del self.views[sid]

    async def _consume(self) -> None:
        assert self._queue is not None
        while True:
            event = await self._queue.get()
            # Untagged events (emitted outside any session's task) belong to
            # no session: they're dropped here, as the session logs do.
            vm = self.views.get(event.session_id) if event.session_id else None
            if vm is None:
                continue
            held = self._loading.get(vm.session_id or "")
            if held is not None:
                held.append(event)
                continue
            self._apply(vm, event)

    def _apply(self, vm: ViewModel, event: Event) -> None:
        try:
            vm.apply(event)
            if event.kind == "session" and "name" in event.data:
                self._sessions_changed = True  # (its name in every tab's list)
        except Exception:
            logger.warning("view model failed on %s", event.kind, exc_info=True)

    def _sched_for_browsers(self) -> dict[str, Any]:
        """The model queue as browsers use it: counts, the outage, and each
        waiting request as [agent id, lane, seconds waited] (no labels --
        300 queued agents were 33 KB per update)."""
        snap = self.scheduler.snapshot()
        snap["queue"] = [
            [q["agent_id"], q["lane"], q["waited"]] for q in snap.get("queue", [])
        ]
        snap.pop("running_agents", None)
        return snap

    def _on_sched(self) -> None:
        self._sched_changed = True

    def _on_live(self, agent_id: str, delta: dict[str, Any]) -> None:
        """A streamed piece, on the producing session's thread: buffered for
        the next flush (on the UI's loop)."""
        kind = delta.get("type")
        with self._live_lock:
            if kind == "begin":
                self._live_state[agent_id] = True
            elif kind == "end":
                self._live_state[agent_id] = False
            for conn in list(self.conns):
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
                # We missed events; the projections may be wrong. Rebuild
                # what we can from live agent state and resync everyone.
                self._dropped_seen = dropped
                self._resync_all = True
        resync_all, self._resync_all = self._resync_all, False
        changes = {sid: vm.take_changes() for sid, vm in self.views.items()}
        # Every browser lists the running sessions (and which need you), not
        # just the one it shows: tell them when a phase or prompt changes.
        running_sig = tuple(
            (sid, vm.phase, vm.prompt is not None)
            for sid, vm in self.views.items()
            if self.manager.is_running(sid)
        )
        if running_sig != self._running_sig:
            self._running_sig = running_sig
            self._sessions_changed = True
        with self._live_lock:
            live_state, self._live_state = self._live_state, {}
            live = {conn: conn.live for conn in self.conns if conn.live}
            for conn in live:
                conn.live = []
        sessions_changed, self._sessions_changed = self._sessions_changed, False
        sched: dict[str, Any] | None = None
        # At most once a second: with hundreds of agents the queue changes
        # many times a second, and every browser gets each change.
        now = time.monotonic()
        if self._sched_changed and now - self._sched_sent >= SCHED_INTERVAL:
            self._sched_changed = False
            self._sched_sent = now
            sched = {"t": "sched", "sched": self._sched_for_browsers()}
        snapshots: dict[str | None, dict[str, Any]] = {}
        for conn in list(self.conns):
            if resync_all or conn.needs_resync:
                conn.needs_resync = False
                if conn.session_id not in snapshots:
                    snapshots[conn.session_id] = self.snapshot_message(conn.session_id)
                conn.send(self._snapshot_for(conn, snapshots[conn.session_id]))
                if conn.watching:
                    self._send_watch_state(conn)
            else:
                change = changes.get(conn.session_id) if conn.session_id else None
                if (
                    change is not None
                    and conn.watching
                    and any(a.get("id") == conn.watching for a in change["agents"])
                ):
                    # The inspector shows the watched agent's full task,
                    # report and follow-ups; patches carry them truncated.
                    vm = self.views.get(conn.session_id or "")
                    watched = vm.agents.get(conn.watching) if vm else None
                    if watched is not None:
                        conn.send(
                            {
                                "t": "agent_detail_fields",
                                "agent_id": watched.id,
                                "task": watched.task,
                                "narration": watched.narration,
                                "report": watched.report,
                                "follow_ups": list(watched.follow_ups),
                            }
                        )
                if change is not None:
                    conn.send(
                        {
                            "t": "patch",
                            "agents": change["agents"],
                            "log": change["log"],
                            "activity": [
                                {"agent_id": aid, **entry}
                                for aid, entry in change["activity"]
                                if aid == conn.watching
                            ],
                            "chat": change.get("chat", []),
                            "deliverables": change.get("deliverables", {}),
                            "session": change.get("session"),
                        }
                    )
                if live_state:
                    conn.send({"t": "live_state", "states": live_state})
                pending = live.get(conn)
                if pending:
                    pending, conn.live_floor = after_snapshot(pending, conn.live_floor)
                if pending and conn.watching:
                    conn.send(
                        {
                            "t": "live",
                            "agent_id": conn.watching,
                            "deltas": coalesce_deltas(pending),
                        }
                    )
                if sched is not None:
                    conn.send(sched)  # (a snapshot already carries it)
            if sessions_changed:
                conn.send({"t": "sessions_changed", "server": self.server_state()})

    def server_state(self) -> dict[str, Any]:
        running = []
        for active in self.manager.running():
            vm = self.views.get(active.session_id)
            running.append(
                {
                    "session_id": active.session_id,
                    "name": active.session.name,
                    "task": active.session.data.task,
                    "started_at": active.session.data.started_at,
                    "phase": vm.phase if vm is not None else "starting",
                    "needs_you": vm is not None and vm.prompt is not None,
                    # Paused: "pausing" (`finishing` agents still have a
                    # model call to finish), "jobs" (none has; `jobs` still
                    # run a tool) or "paused".
                    "hold": active.hold,
                    "finishing": active.finishing,
                    "jobs": active.jobs,
                }
            )
        return {
            **self.server_info,
            "model": CONFIG.model or "(auto-detect)",
            "base_url": CONFIG.base_url,
            "max_depth": CONFIG.max_depth,
            "max_turns": CONFIG.max_turns_per_agent,
            "max_concurrent_llm": CONFIG.max_concurrent_llm,
            "priority_slots": CONFIG.reserved_priority_slots,
            "stream": CONFIG.stream,
            "narrator": CONFIG.narrator,
            "cost_per_million": CONFIG.token_cost_per_million,
            "mode": self.mode,
            "busy": bool(running),
            "running": running,
            "max_sessions": self.manager.max_sessions,
        }

    @staticmethod
    def _snapshot_for(conn: Connection, snapshot: dict[str, Any]) -> dict[str, Any]:
        """A session's snapshot plus what this connection is: pinned to
        the session (or following the newest), and the agent it streams.
        The browser re-asks for its inspected agent when they differ (the
        server stops streaming one when the session is switched or
        resumed)."""
        return {**snapshot, "pinned": not conn.follow_latest, "watching": conn.watching}

    def snapshot_message(self, session_id: str | None) -> dict[str, Any]:
        vm = self.view(session_id)
        active = self.manager.get(session_id)
        if vm is not None and active is not None and active.running and active.org:
            # Safety net for agents whose spawn events we never saw. Their
            # changes stay queued: the next patch takes them to every other
            # browser too (an agent patch is an upsert, so the one getting
            # this snapshot doesn't mind seeing them twice). A copy: the
            # session (another thread) may be hiring right now.
            vm.seed_from_registry(dict(active.org.agents))
        return {
            "t": "snapshot",
            "server": self.server_state(),
            "session": vm.snapshot() if vm is not None else None,
            "live": LIVE.active(),
            "sched": self._sched_for_browsers(),
        }

    def _send_watch_state(self, conn: Connection) -> None:
        aid = conn.watching
        vm = self.view(conn.session_id)
        if aid is None or vm is None:
            return
        conn.send({"t": "agent_detail", "agent": vm.agent_detail(aid)})
        gen = LIVE.snapshot(aid)
        conn.live_floor = int((gen or {}).get("seq") or 0)
        conn.send({"t": "live_snapshot", "agent_id": aid, "gen": gen})

    # -- connections -------------------------------------------------------------

    async def serve(
        self, ws: web.WebSocketResponse, session_id: str | None = None
    ) -> None:
        """One browser connection. `session_id`: the session the tab was
        pinned to before reconnecting -- its first snapshot is that one,
        not the newest (which would reset the tab and replay its alerts)."""
        # Hand everyone already connected what's pending first: the snapshot
        # below includes it, and if it stayed queued the next patch would
        # repeat it (duplicated log lines) to the new browser.
        self.flush()
        conn = Connection(ws)
        conn.session_id = self.latest_session_id
        if session_id is not None and session_id in self.views:
            conn.session_id = session_id
            conn.follow_latest = False
        self.conns.add(conn)
        conn.writer = asyncio.create_task(conn.write_loop(), name="web-writer")
        conn.send(self._snapshot_for(conn, self.snapshot_message(conn.session_id)))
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
                if msg.get("t") in _IN_ORDER:
                    await self._command(conn, msg)
                else:
                    # In a task of its own: a Stop of a big session (its
                    # saves) held up everything else this tab sent meanwhile
                    # -- an answer to another session's question, say. Not
                    # cancelled when the tab goes: what the user sent is
                    # done (a Resume cancelled mid-load kept the session's
                    # lock until a restart).
                    task = asyncio.create_task(self._command(conn, msg))
                    self._background.add(task)
                    task.add_done_callback(self._background.discard)
        finally:
            self.conns.discard(conn)
            if conn.writer is not None:
                conn.writer.cancel()
                await asyncio.gather(conn.writer, return_exceptions=True)

    # -- commands ------------------------------------------------------------------

    async def _command(self, conn: Connection, msg: dict[str, Any]) -> None:
        """Handle one command and acknowledge it (by its id)."""
        req_id = msg.get("id")
        try:
            result = await self.handle(conn, msg)
            if req_id is not None:
                conn.send({"t": "ack", "id": req_id, "ok": True, **(result or {})})
        except CommandError as e:
            if req_id is not None:
                conn.send({"t": "ack", "id": req_id, "ok": False, "error": str(e)})
        except asyncio.CancelledError:
            raise
        except Exception as e:  # a malformed command ("project": 5) is that command's error, not the connection's end
            logger.warning("browser command %r failed", msg.get("t"), exc_info=True)
            if req_id is not None:
                conn.send(
                    {
                        "t": "ack",
                        "id": req_id,
                        "ok": False,
                        "error": f"{type(e).__name__}: {e}",
                    }
                )

    async def handle(
        self, conn: Connection, msg: dict[str, Any]
    ) -> dict[str, Any] | None:
        kind = msg.get("t")
        if kind == "watch":
            aid = msg.get("agent_id")
            # Same as on connect: the detail sent below already holds any
            # pending activity, which mustn't follow in the next patch too.
            self.flush()
            with self._live_lock:
                conn.watching = aid if isinstance(aid, str) and aid else None
                conn.live = []
            self._send_watch_state(conn)
            return None
        if kind == "watch_session":
            sid = msg.get("session_id")
            if sid is None:
                conn.follow_latest = True
                sid = self.latest_session_id
            elif not isinstance(sid, str) or sid not in self.views:
                raise CommandError("That session isn't open here; replay or resume it.")
            else:
                conn.follow_latest = False
            # Switch first, then flush: the flush sends this browser the new
            # session's snapshot (and everyone else what's pending).
            conn.session_id = sid
            with self._live_lock:
                conn.watching = None
                conn.live = []
            conn.needs_resync = True
            self.flush()
            return None
        if kind == "hello":
            return None
        if kind in ("reply", "abandon"):
            text = (
                None
                if kind == "abandon"
                else _text(msg.get("text"), "Your reply is empty.")
            )
            if text is not None and len(text) > MAX_MESSAGE_CHARS:
                raise CommandError(
                    f"Replies are limited to {MAX_MESSAGE_CHARS:,} characters."
                )
            prompt_id = msg.get("prompt_id")
            if not isinstance(prompt_id, str) or not prompt_id:
                # (Without one, the broker answers the newest prompt of any
                # session -- the terminal's way, not a tab's.)
                raise CommandError("Which prompt? (prompt_id is missing)")
            if not self.broker.reply(prompt_id, text):
                raise CommandError("That prompt is no longer open.")
            return None
        if kind == "command":
            self._check_shown_session(conn, msg)
            name = str(msg.get("name") or "")
            command = f"/{name}"
            if command not in FOLLOWUP_COMMANDS:
                raise CommandError(f"Unknown command {command}.")
            pending = self.broker.pending_for(conn.session_id)
            if pending is None or pending.kind != "followup":
                raise CommandError(f"{command} is only available between turns.")
            if not self.broker.reply(pending.id, command):
                raise CommandError(
                    f"{command} wasn't run: the session was just given its next "
                    "step from somewhere else."
                )
            return None
        if kind in ("agent_message", "agent_pause", "agent_resume", "agent_fire"):
            return await self._agent_command(conn, kind, msg)
        if kind == "chat_send":
            return await self._chat_send(conn, msg)
        if kind in ("narrator_voices", "narrator_on"):
            return await self._narrator(conn, msg)
        if kind == "start_session":
            self._require_serve()
            task = _text(msg.get("task"), "Describe the task first.")
            if len(task) > MAX_MESSAGE_CHARS:
                # (As a message: it's sent again to every browser with each
                # change to the sessions.)
                raise CommandError(
                    f"A task is limited to {MAX_MESSAGE_CHARS:,} characters."
                )
            project = (msg.get("project") or "").strip() or None
            try:
                active = self.manager.start_new(task, project=project)
            except (RuntimeError, ValueError, OSError) as e:
                raise CommandError(str(e)) from e
            self._show(conn, active.session_id)
            return {"session_id": active.session_id}
        if kind == "resume_session":
            self._require_serve()
            sid = str(msg.get("session_id") or "")
            if not valid_session_id(sid):
                raise CommandError("Invalid session id.")
            try:
                active = await self.manager.resume_async(sid)
            except (RuntimeError, ValueError, FileNotFoundError) as e:
                raise CommandError(str(e)) from e
            self._show(conn, active.session_id)
            return {"session_id": active.session_id}
        if kind == "rename_session":
            sid = str(msg.get("session_id") or "")
            if not valid_session_id(sid):
                raise CommandError("Invalid session id.")
            name = _text(msg.get("name"), "Give the session a name first.")
            try:
                name = await self.manager.rename(sid, name)
            except (RuntimeError, ValueError, OSError) as e:
                raise CommandError(str(e)) from e
            vm = self.views.get(sid)
            if vm is not None and vm.info.get("name") != name:
                vm.rename(name)
            self._sessions_changed = True
            return {"name": name}
        if kind == "stop_session":
            sid = msg.get("session_id") or conn.session_id
            if not isinstance(sid, str) or not self.manager.is_running(sid):
                raise CommandError("That session isn't running.")
            await self.manager.stop(sid)
            return None
        if kind in ("pause_session", "unpause_session"):
            sid = msg.get("session_id") or conn.session_id
            if not isinstance(sid, str) or not self.manager.is_running(sid):
                raise CommandError("That session isn't running.")
            try:
                if kind == "pause_session":
                    await self.manager.pause(sid)
                else:
                    await self.manager.unpause(sid)
            except RuntimeError as e:
                raise CommandError(str(e)) from e
            return None
        if kind == "save_settings":
            return await self._save_settings(msg.get("changes"))
        raise CommandError(f"Unknown request {kind!r}.")

    async def _save_settings(self, changes: Any) -> dict[str, Any]:
        """Settings changed on their page (name -> value; null: back to the
        environment's)."""
        if not isinstance(changes, dict) or not changes:
            raise CommandError("Nothing was changed.")
        most = CONFIG.max_sessions
        try:
            # (Writes a file: in a thread.)
            await asyncio.to_thread(SETTINGS.save, changes)
        except ValueError as e:
            raise CommandError(str(e)) from e
        except OSError as e:
            raise CommandError(f"Not saved: {e}") from e
        if self.mode == "serve" and CONFIG.max_sessions != most:
            self.manager.max_sessions = CONFIG.max_sessions
        self._sessions_changed = True  # (every page gets the server's state)
        return {"settings": SETTINGS.state()}

    @staticmethod
    def _check_shown_session(conn: Connection, msg: dict[str, Any]) -> None:
        """Refuse a message the user typed into another session than this
        connection is on now: a tab following the newest session switches
        when one starts, and the text must not reach the new one's CEO."""
        if "session_id" in msg and msg.get("session_id") != conn.session_id:
            raise CommandError(
                "This tab has just switched to another session, so that wasn't "
                "sent. Check which conversation you're in and send it again."
            )

    async def _chat_send(self, conn: Connection, msg: dict[str, Any]) -> dict[str, Any]:
        """What the user typed in the conversation, routed by the session's
        state: it answers the CEO's open question / blocker, or is the next
        follow-up between turns; mid-run it's a message to the CEO (which
        wakes it); with no session yet it starts one (serve mode)."""
        self._check_shown_session(conn, msg)
        text = _text(msg.get("text"), "Say something first.")
        if len(text) > MAX_MESSAGE_CHARS:
            raise CommandError(
                f"Messages are limited to {MAX_MESSAGE_CHARS:,} characters."
            )
        sid = conn.session_id
        prompt = self.broker.pending_for(sid) if sid else None
        # (If another device answered it a moment ago, this one isn't the
        # answer any more: it goes to the CEO as a message below.)
        if prompt is not None and self.broker.reply(prompt.id, text):
            return {"routed": prompt.kind}
        active = self.manager.get(sid)
        if prompt is not None and (
            active is None or not active.running or active.ceo is None
        ):
            raise CommandError(
                "That was just answered from another device, so your message "
                "wasn't sent. Send it again."
            )
        if active is not None and active.running and active.ceo is not None:
            ceo = active.ceo
            try:
                # On the session's loop: the CEO lives there.
                delivery = await active.call(lambda: ceo.post_user_message(text))
            except RuntimeError as e:
                raise CommandError(str(e)) from e
            return {"routed": "message", "delivery": delivery}
        if active is not None and active.running:
            # Starting or resuming: its CEO isn't there yet.
            raise CommandError(
                "The session is still starting: send it again in a moment."
            )
        if sid is not None and self.view(sid) is not None:
            raise CommandError(
                "This session has ended. Resume it from Sessions to keep talking, "
                "or start a new one."
            )
        self._require_serve()
        try:
            active = self.manager.start_new(text)
        except (RuntimeError, ValueError, OSError) as e:
            raise CommandError(str(e)) from e
        self._show(conn, active.session_id)
        return {"routed": "started", "session_id": active.session_id}

    async def _narrator(self, conn: Connection, msg: dict[str, Any]) -> dict[str, Any]:
        """The narrator of the running session shown, from its next entry on:
        who it is (`voices`: one, or two for a commentary duo), or whether it
        talks at all (`on`)."""
        active = self.manager.get(conn.session_id)
        narrator = getattr(active, "narrator", None) if active is not None else None
        if active is None or not active.running or narrator is None:
            raise CommandError("The narrator only talks while a session runs.")
        voices, on = msg.get("voices"), msg.get("on")
        if msg.get("t") == "narrator_on":
            if not isinstance(on, bool):
                raise CommandError("Say whether the narrator is on or off.")
        elif (
            not isinstance(voices, list)
            or not 1 <= len(voices) <= 2
            or not all(isinstance(v, str) for v in voices)
        ):
            raise CommandError("Pick one narrator, or two for a commentary duo.")

        def run() -> dict[str, Any]:
            try:
                if msg.get("t") == "narrator_on":
                    return {"on": narrator.set_on(on)}
                return {"voices": narrator.set_voices(voices)}
            except ValueError as e:
                raise CommandError(str(e)) from e

        try:
            # On the session's loop, in its context: the narrator lives there,
            # and the event it publishes belongs to the session.
            return await active.call(run)
        except RuntimeError as e:
            raise CommandError(str(e)) from e

    def _show(self, conn: Connection, session_id: str) -> None:
        """Point the browser that started / resumed a session at it (its
        view opens a moment later, when the session's task starts)."""
        conn.session_id = session_id
        conn.follow_latest = False
        conn.watching = None

    def _require_serve(self) -> None:
        if self.mode != "serve":
            raise CommandError(
                "Starting or resuming sessions from the browser needs `taskgenie --serve`."
            )

    async def _agent_command(
        self, conn: Connection, kind: str, msg: dict[str, Any]
    ) -> dict[str, Any] | None:
        active = self.manager.get(conn.session_id)
        if active is None or not active.running or active.org is None:
            raise CommandError(
                "This session isn't running. Resume it to reach its agents."
            )
        org = active.org
        aid = msg.get("agent_id")
        text = ""
        if kind == "agent_message":
            text = _text(msg.get("text"), "The message is empty.")
            if len(text) > MAX_MESSAGE_CHARS:
                raise CommandError(
                    f"Messages are limited to {MAX_MESSAGE_CHARS:,} characters."
                )

        def run() -> dict[str, Any]:
            # On the session's loop (its agents live there), in its context:
            # the events this causes are tagged with its id like the agents'.
            agent = org.agents.get(aid) if isinstance(aid, str) else None
            if agent is None:
                raise CommandError("That agent isn't part of the running session.")
            targets = _subtree(agent) if msg.get("subtree") else [agent]
            if kind == "agent_message":
                return {"delivery": agent.post_user_message(text)}
            if kind == "agent_pause":
                for a in targets:
                    a.pause()
                return {"count": len(targets)}
            if kind == "agent_resume":
                for a in targets:
                    a.resume()
                return {"count": len(targets)}
            try:
                reason = str(msg.get("reason") or "")
                if len(reason) > MAX_MESSAGE_CHARS:
                    raise CommandError(
                        f"A reason is limited to {MAX_MESSAGE_CHARS:,} characters."
                    )
                return {"result": agent.fire_by_user(reason)}
            except ValueError as e:
                raise CommandError(str(e)) from e

        try:
            return await active.call(run)
        except RuntimeError as e:
            raise CommandError(str(e)) from e


def _info(session: Session) -> dict[str, Any]:
    return {
        "session_id": session.session_id,
        "name": session.name,
        "task": session.data.task,
        "project_dir": str(session.project_dir),
        "started_at": session.data.started_at,
    }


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
