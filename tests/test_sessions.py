"""Several sessions in one process (`taskgenie --serve`): each has its own
org, prompt and view; browsers watch one at a time; a resumed session's
view is rebuilt from its log without blocking the server.

Standalone: `python -m tests.test_sessions`. No model is used.
"""

from __future__ import annotations

import asyncio
import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from aiohttp.test_utils import TestClient, TestServer

from taskgenie import agent as agent_module
from taskgenie.event_logger import read_events
from taskgenie.interaction import PromptBroker
from taskgenie.org import current_org
from taskgenie.runner import RunOptions, SessionManager
from taskgenie.web.hub import WebHub
from taskgenie.web.security import parse_networks
from taskgenie.web.server import WebApp
from tests.helpers import ThreadEvent, quiet_console
from tests.test_web_ui import TOKEN, _origin, _sign_in, _tc, isolated


class _TeamLLM:
    """Each session's CEO hires a worker, assigns it, waits and completes;
    the worker holds until `release` is set, so sessions overlap."""

    def __init__(self) -> None:
        self.release = ThreadEvent()  # set here, awaited on the session's thread
        self.turns: dict[str, int] = {}

    async def model_name(self) -> str:
        return "team"

    async def chat(self, messages, tools=None, **_kwargs):
        system = messages[0]["content"]
        task = next((m["content"] for m in messages if m.get("role") == "user"), "")[
            :40
        ]
        who = ("CEO" if "CEO of TaskGenie" in system else "W") + task
        n = self.turns.get(who, 0)
        self.turns[who] = n + 1
        results = [
            json.loads(m["content"])
            for m in messages
            if m.get("role") == "tool" and m["content"].startswith("{")
        ]
        if not who.startswith("CEO"):
            await self.release.wait()
            calls = [_tc("d", "complete", report="done")]
        elif n == 0:
            calls = [
                _tc("h", "hire", name="Builder", role_type="worker", role_prompt="b")
            ]
        elif n == 1:
            aid = next(r["agent_id"] for r in results if "agent_id" in r)
            calls = [_tc("a", "assign", agent_id=aid, task="build")]
        elif n == 2:
            handle = next(r["task_handle"] for r in results if "task_handle" in r)
            calls = [_tc("w", "await_results", task_handles=[handle])]
        else:
            calls = [_tc("c", "complete", report="finished")]
        return {"content": "", "tool_calls": calls}


async def _wait_for(predicate, timeout: float = 8.0) -> None:
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() > deadline:
            raise AssertionError("timed out waiting")
        await asyncio.sleep(0.02)


async def test_sessions_run_side_by_side(tmp_path: Path) -> None:
    with isolated(tmp_path):
        llm = _TeamLLM()
        agent_module.LLM = llm
        broker = PromptBroker()
        manager = SessionManager(
            broker=broker, console=quiet_console(), options=RunOptions(), max_sessions=2
        )
        a = manager.start_new("first job")
        b = manager.start_new("second job")
        try:
            try:
                manager.start_new("third job")
                raise AssertionError("the third session is over the limit")
            except RuntimeError as e:
                assert "limit is 2" in str(e)
            await _wait_for(
                lambda: all(
                    x.org is not None and len(x.org.agents) == 2 for x in (a, b)
                )
            )
            assert a.org is not b.org and not set(a.org.agents) & set(b.org.agents)
            assert current_org().agents == {}, "nothing leaks into the default org"
            llm.release.set()
            await _wait_for(
                lambda: (
                    broker.pending_for(a.session_id) is not None
                    and broker.pending_for(b.session_id) is not None
                )
            )
            assert {p.session_id for p in broker.prompts()} == {
                a.session_id,
                b.session_id,
            }
            for x in (a, b):
                broker.reply(broker.pending_for(x.session_id).id, None)
            assert await asyncio.wait_for(a.wait(), 5) == 0
            assert await asyncio.wait_for(b.wait(), 5) == 0
        finally:
            await manager.shutdown()
        for x in (a, b):
            rows = read_events(x.session.events_path)
            assert rows and {r["session_id"] for r in rows} == {x.session_id}
            builders = [
                r for r in rows if r["kind"] == "spawn" and r["agent_name"] == "Builder"
            ]
            assert len(builders) == 1, "each log has its own session's agents only"
    print("[sessions_run_side_by_side] OK")


async def _ws_messages(ws, seconds: float) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    deadline = time.monotonic() + seconds
    while (left := deadline - time.monotonic()) > 0:
        try:
            out.append(await ws.receive_json(timeout=left))
        except TimeoutError:
            break
    return out


async def test_browsers_watch_one_session_each(tmp_path: Path) -> None:
    with isolated(tmp_path):
        llm = _TeamLLM()
        agent_module.LLM = llm
        broker = PromptBroker()
        manager = SessionManager(
            broker=broker, console=quiet_console(), options=RunOptions(), max_sessions=2
        )
        hub = WebHub(manager, broker, mode="serve", server_info={})
        await hub.start()
        app = WebApp(hub, token=TOKEN, networks=parse_networks("private"), tls=False)
        client = TestClient(TestServer(app.app))
        await client.start_server()
        try:
            await _sign_in(client)
            headers = {"Origin": _origin(client)}
            starter = await client.ws_connect("/ws", headers=headers)
            follower = await client.ws_connect("/ws", headers=headers)
            await starter.receive_json(timeout=5)
            await follower.receive_json(timeout=5)

            await starter.send_json(
                {"t": "start_session", "task": "first job", "id": 1}
            )
            await _wait_for(lambda: manager.latest is not None)
            first = manager.latest
            await _wait_for(lambda: hub.view(first.session_id) is not None)
            await starter.send_json(
                {"t": "start_session", "task": "second job", "id": 2}
            )
            await _wait_for(lambda: manager.latest is not first)
            second = manager.latest
            await _wait_for(lambda: len(manager.running()) == 2)
            await _wait_for(lambda: hub.view(second.session_id) is not None)
            await _wait_for(
                lambda: all(
                    x.org is not None and len(x.org.agents) == 2
                    for x in (first, second)
                )
            )

            conns = {id(c.ws): c for c in hub.conns}
            assert len(conns) == 2
            by_role = sorted(hub.conns, key=lambda c: c.follow_latest)
            starter_conn, follower_conn = by_role
            assert follower_conn.session_id == second.session_id, "followed the newest"
            assert starter_conn.session_id == second.session_id, "shows what it started"

            # The follower switches back to the first session explicitly.
            # (Its backlog first: a snapshot of the second session may still
            # be queued when both started within one flush.)
            await _ws_messages(follower, 0.3)
            await follower.send_json(
                {"t": "watch_session", "session_id": first.session_id, "id": 3}
            )
            seen = await _ws_messages(follower, 0.6)
            snap = [m for m in seen if m["t"] == "snapshot"][-1]
            assert snap["session"]["session_id"] == first.session_id
            names = {a["name"] for a in snap["session"]["agents"].values()}
            assert names == {"CEO", "Builder"}
            running = {r["session_id"] for r in snap["server"]["running"]}
            assert running == {first.session_id, second.session_id}

            # Agent commands act on the watched session's agents only.
            other_builder = next(
                aid for aid, ag in second.org.agents.items() if ag.name == "Builder"
            )
            await follower.send_json(
                {"t": "agent_pause", "agent_id": other_builder, "id": 4}
            )
            ack = next(m for m in await _ws_messages(follower, 0.5) if m.get("id") == 4)
            assert not ack["ok"] and "isn't part" in ack["error"]

            llm.release.set()
            await _wait_for(
                lambda: (
                    broker.pending_for(first.session_id) is not None
                    and broker.pending_for(second.session_id) is not None
                )
            )
            await asyncio.sleep(0.3)
            status = await (await client.get("/api/server")).json()
            assert all(r["needs_you"] for r in status["running"]), status["running"]

            # `/done` from the follower ends only the session it's watching.
            await follower.send_json({"t": "command", "name": "done", "id": 5})
            assert await asyncio.wait_for(first.wait(), 5) == 0
            assert second.running
            await starter.send_json({"t": "stop_session", "id": 6})
            await _wait_for(lambda: not second.running)
            await starter.close()
            await follower.close()
        finally:
            await manager.shutdown()
            await client.close()
            await hub.stop()
    print("[browsers_watch_one_session_each] OK")


async def test_resumed_view_carries_on_from_the_log(tmp_path: Path) -> None:
    """A resumed session's view is rebuilt from its log in a thread; events
    from the new run that arrive meanwhile are applied after it, once."""
    with isolated(tmp_path):
        llm = _TeamLLM()
        llm.release.set()
        agent_module.LLM = llm
        broker = PromptBroker()
        manager = SessionManager(
            broker=broker, console=quiet_console(), options=RunOptions()
        )
        hub = WebHub(manager, broker, mode="serve", server_info={})
        await hub.start()
        try:
            first = manager.start_new("resume me")
            await _wait_for(lambda: broker.pending_for(first.session_id) is not None)
            calls_before = hub.view(first.session_id).llm_calls
            broker.reply(broker.pending_for(first.session_id).id, None)
            await asyncio.wait_for(first.wait(), 5)
            await _wait_for(lambda: first.session.view_path.exists())

            again = manager.resume(first.session_id)
            await _wait_for(lambda: broker.pending_for(again.session_id) is not None)
            await _wait_for(lambda: again.session_id not in hub._loading)
            vm = hub.view(again.session_id)
            # A finished session resumes straight to its follow-up prompt:
            # the counters carry on from the log -- not reset, not doubled.
            assert calls_before > 0 and vm.llm_calls == calls_before, (
                vm.llm_calls,
                calls_before,
            )
            names = sorted(a.name for a in vm.agents.values())
            assert names == ["Builder", "CEO"], names
            broker.reply(broker.pending_for(again.session_id).id, None)
            await asyncio.wait_for(again.wait(), 5)
        finally:
            await manager.shutdown()
            await hub.stop()
    print("[resumed_view_carries_on_from_the_log] OK")


async def _async_tests(root: Path) -> None:
    for name in ("side", "browsers", "resume"):
        (root / name).mkdir()
    await test_sessions_run_side_by_side(root / "side")
    await test_browsers_watch_one_session_each(root / "browsers")
    await test_resumed_view_carries_on_from_the_log(root / "resume")


def main() -> int:
    root = Path(tempfile.mkdtemp(prefix="tg-sessions-"))
    asyncio.run(_async_tests(root))
    print("\nAll session tests passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
