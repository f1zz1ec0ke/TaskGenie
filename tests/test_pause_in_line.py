"""A pause takes agents out of the model's line. One whose call only waits --
for a slot, for a server that's down, before another try -- holds at once and
gets in line again when the pause ends; only replies being written are waited
for. (The real client and queue, against a small HTTP server.)

Standalone: `python -m tests.test_pause_in_line`. No model is used.
"""

from __future__ import annotations

import asyncio
import json
import sys
import tempfile
import time
from collections.abc import Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from aiohttp import web

from taskgenie import agent as agent_module
from taskgenie import archivist as archivist_module
from taskgenie.agent import Agent
from taskgenie.archivist import SELF_COMPACTION_MARKER
from taskgenie.events import BUS
from taskgenie.interaction import PromptBroker
from taskgenie.prompts import worker_prompt
from taskgenie.runner import RunOptions, SessionManager
from taskgenie.session import Session
from tests.helpers import quiet_console
from tests.test_review_rt4 import _install
from tests.test_server_errors import _chunk, _say, _sse, serving
from tests.test_sessions import _wait_for
from tests.test_web_ui import isolated

ONE_SLOT = {"max_concurrent_llm": 1}


def _who(body: dict[str, Any]) -> str:
    system = str(body["messages"][0]["content"])
    if "CEO of TaskGenie" in system:
        return "CEO"
    return system.split("You are ", 1)[1].split(",", 1)[0]


async def _calls(request: web.Request, *calls: dict[str, Any]) -> web.StreamResponse:
    deltas = [
        {
            "index": i,
            "id": f"{c['name']}-{i}-{time.monotonic_ns()}",
            "type": "function",
            "function": {"name": c["name"], "arguments": json.dumps(c["args"])},
        }
        for i, c in enumerate(calls)
    ]
    return await _sse(
        request, _chunk({"tool_calls": deltas}, "tool_calls"), b"data: [DONE]\n\n"
    )


def _call(tool: str, **args: Any) -> dict[str, Any]:
    return {"name": tool, "args": args}


class Company:
    """The server: a CEO who hires `size` workers, has them all work and
    completes; each worker's reply waits for `release`. `down`: 503 to all."""

    def __init__(self, size: int = 4) -> None:
        self.size = size
        self.release = asyncio.Event()
        self.down = False
        self.asked: list[tuple[str, list[dict[str, Any]]]] = []

    def workers(self) -> list[str]:
        return [who for who, _messages in self.asked if who != "CEO"]

    async def __call__(
        self, request: web.Request, body: dict[str, Any]
    ) -> web.StreamResponse:
        if self.down:
            return web.json_response({"error": "down"}, status=503)
        who, messages = _who(body), body["messages"]
        self.asked.append((who, messages))
        if who != "CEO":
            await self.release.wait()
            return await _calls(request, _call("complete", report=f"{who} is done"))
        told = "\n".join(str(m["content"]) for m in messages if m.get("role") == "tool")
        rows = [json.loads(x) for x in told.splitlines() if x.startswith("{")]
        ids = [r["agent_id"] for r in rows if "agent_id" in r and "role_type" in r]
        handles = [r["task_handle"] for r in rows if "task_handle" in r]
        turn = sum(1 for m in messages if m.get("role") == "assistant")
        if turn == 0:
            hires = (
                _call("hire", name=f"W{i}", role_type="worker", role_prompt="b")
                for i in range(self.size)
            )
            return await _calls(request, *hires)
        if turn == 1:
            return await _calls(
                request, *(_call("assign", agent_id=i, task="build") for i in ids)
            )
        if turn == 2:
            return await _calls(request, _call("await_results", task_handles=handles))
        return await _calls(request, _call("complete", report="finished"))


@asynccontextmanager
async def _session(tmp_path: Path, company: Company, **settings: Any):
    """A session of `company`'s, its model client and its manager."""
    with isolated(tmp_path):
        async with serving(company, **{**ONE_SLOT, **settings}) as (_server, client):
            agent_module.LLM = client  # type: ignore[assignment]
            manager = SessionManager(
                broker=PromptBroker(),
                console=quiet_console(),
                options=RunOptions(),
                max_sessions=1,
            )
            try:
                yield manager, manager.start_new("build it all"), client
            finally:
                company.release.set()
                company.down = False
                await manager.shutdown()


async def test_a_pause_empties_the_line(tmp_path: Path) -> None:
    """One slot, four agents: a pause was "pausing" until each of the three in
    line had had its reply. Now it waits for the one being written; the
    others hold, and get in line again on Resume -- each asked once."""
    company = Company(4)
    async with _session(tmp_path, company) as (manager, active, client):
        line = client.scheduler.busy_snapshot
        await _wait_for(lambda: len(company.workers()) == 1 and line() == (1, 3))
        first = company.workers()[0]
        told: list[int] = []
        tell = manager._notify

        def notify(what: str, about: Any) -> None:
            if what == "hold":
                told.append(about.finishing)
            tell(what, about)

        manager._notify = notify  # type: ignore[method-assign]
        await manager.pause(active.session_id)
        await _wait_for(lambda: line() == (1, 0), 2)
        await _wait_for(lambda: (active.hold, active.finishing) == ("pausing", 1))
        assert max(told) == 1, f"counted those that had left the line: {told}"
        await asyncio.sleep(0.6)
        assert active.hold == "pausing", "paused with a reply being written"

        company.release.set()
        await _wait_for(lambda: active.hold == "paused", 5)
        assert company.workers() == [first], "asked the model while paused"
        assert line() == (0, 0)

        await manager.unpause(active.session_id)
        broker = manager.broker
        await _wait_for(lambda: broker.pending_for(active.session_id) is not None)
        assert sorted(company.workers()) == ["W0", "W1", "W2", "W3"], company.workers()
        org = active.org
        assert org is not None
        left = [a.name for a in org.agents.values() if a._call or a.at_model]
        assert not left, left
    print("[a_pause_empties_the_line] OK")


async def test_a_pause_doesnt_wait_for_a_server_thats_down(tmp_path: Path) -> None:
    """The engine is stopped, then the session paused: it was "pausing" until
    the engine was back. It's paused and saved, and nobody asks the server
    again until it ends."""
    company = Company(3)
    async with _session(tmp_path, company, llm_retry_seconds=60) as (
        manager,
        active,
        client,
    ):
        await _wait_for(lambda: len(company.workers()) == 1)
        # The reply being written is lost with the server, too.
        company.down = True
        company.release.set()
        await _wait_for(lambda: client.scheduler.outage is not None)
        await manager.pause(active.session_id)
        await _wait_for(lambda: active.hold == "paused", 3)
        saved = Session.load(active.session_id).data
        runs = saved.paused_runs or {}
        assert runs, "where each agent was isn't saved"
        asked = len(company.asked)
        company.down = False
        await asyncio.sleep(0.7)
        assert len(company.asked) == asked, "asked the server while paused"
        await manager.unpause(active.session_id)
        broker = manager.broker
        await _wait_for(lambda: broker.pending_for(active.session_id) is not None, 15)
        assert set(company.workers()) == {"W0", "W1", "W2"}
        assert client.scheduler.outage is None
    print("[a_pause_doesnt_wait_for_a_server_thats_down] OK")


async def test_a_restart_finds_them_where_they_held(tmp_path: Path) -> None:
    """Paused with two of three workers in line, then TaskGenie stopped and
    started again: they make the call they were waiting to make -- their task
    once, no word of an interruption -- and the session ends as it would."""
    company = Company(3)
    options = RunOptions(headless=True)

    def manager() -> SessionManager:
        return SessionManager(broker=None, console=quiet_console(), options=options)

    with isolated(tmp_path):
        async with serving(company, **ONE_SLOT) as (_server, client):
            agent_module.LLM = client  # type: ignore[assignment]
            first, second = manager(), manager()
            try:
                active = first.start_new("build it all")
                sid = active.session_id
                await _wait_for(lambda: client.scheduler.busy_snapshot() == (1, 2))
                await first.pause(sid)
                await _wait_for(lambda: client.scheduler.busy_snapshot() == (1, 0), 2)
                company.release.set()
                await _wait_for(lambda: active.hold == "paused", 5)
            finally:
                company.release.set()
                await first.shutdown()
            before = len(company.asked)
            try:
                again = await second.resume_async(sid)
                code = await asyncio.wait_for(again.wait(), 10)
            finally:
                await second.shutdown()
        final = Session.load(sid).data
    assert code == 0 and final.status == "done", (code, final.status)
    after = company.asked[before:]
    assert sorted(who for who, _ in after if who != "CEO") == sorted(
        {"W0", "W1", "W2"} - {who for who, _ in company.asked[:before]}
    ), [who for who, _ in after]
    for who, messages in after:
        if who != "CEO":
            assert [m["role"] for m in messages] == ["system", "user"], messages[1:]
            assert str(messages[1]["content"]).count("build") == 1, messages[1]
    print("[a_restart_finds_them_where_they_held] OK")


@asynccontextmanager
async def _worker(chat: Callable[..., Any], **settings: Any):
    """A worker, its client (one slot) and a way to take that slot."""
    async with serving(chat, **{**ONE_SLOT, **settings}) as (_server, client):
        restore = _install(client)
        archivist_module.LLM, saved = client, archivist_module.LLM  # type: ignore[assignment]
        prompt = worker_prompt("Dev", "Boss", "Build.")
        dev = Agent(name="Dev", role_type="worker", system_prompt=prompt)
        try:
            yield dev, client
        finally:
            archivist_module.LLM = saved
            restore()


async def test_one_agent_paused_in_line_hears_what_came_meanwhile() -> None:
    """Paused from its own controls while in line: out of the line at once.
    A message that comes while it holds is in the request it makes then."""
    asked: list[list[dict[str, Any]]] = []

    async def chat(request: web.Request, body: dict[str, Any]) -> web.StreamResponse:
        asked.append(body["messages"])
        return await _calls(request, _call("complete", report="done"))

    async with _worker(chat) as (dev, client):
        async with client.scheduler.slot("worker"):
            run = asyncio.ensure_future(dev.run("build it"))
            await _wait_for(lambda: client.scheduler.busy_snapshot() == (1, 1))
            assert not dev.settled() and dev.at_model
            dev.pause()
            await _wait_for(dev.settled, 2)
            assert client.scheduler.busy_snapshot() == (1, 0), "still in line"
            dev.post_user_message("Use blue.")
        await asyncio.sleep(0.1)
        assert not asked, "asked the model while paused"
        # Paused again before it could get going: it holds again.
        dev.resume()
        dev.pause()
        await asyncio.sleep(0.05)
        assert dev.settled() and not asked
        dev.resume()
        result = await asyncio.wait_for(run, 5)
        assert result.kind == "done", result
        assert len(asked) == 1 and "Use blue." in str(asked[0][-1]["content"]), asked
        # (Two user messages in a row are sent as one.)
        assert "build it" in str(asked[0][-1]["content"]), asked[0]
        kept = [str(m["content"]) for m in dev.messages if m.get("role") == "user"]
        assert sum("Use blue." in text for text in kept) == 1, kept
        assert not dev.at_model and dev._call is None
    print("[one_agent_paused_in_line_hears_what_came_meanwhile] OK")


async def test_the_reply_being_written_is_never_cut() -> None:
    """A request that's out is the server's: the pause waits for its reply. One
    that fails then doesn't go again until the pause ends."""
    out, go, asked = asyncio.Event(), asyncio.Event(), []

    async def chat(request: web.Request, body: dict[str, Any]) -> web.StreamResponse:
        asked.append(body)
        out.set()
        await go.wait()
        if len(asked) == 1:
            return web.json_response({"error": "crashed"}, status=503)
        return await _calls(request, _call("complete", report="done"))

    async with _worker(chat, llm_retry_seconds=30) as (dev, _client):
        run = asyncio.ensure_future(dev.run("build it"))
        await asyncio.wait_for(out.wait(), 5)
        dev.pause()
        await asyncio.sleep(0.2)
        assert not dev.settled() and dev._call is not None, "cut off mid-reply"
        go.set()
        await _wait_for(dev.settled, 2)  # (it failed: held before the next try)
        await asyncio.sleep(0.6)
        assert len(asked) == 1, "tried again while paused"
        dev.resume()
        result = await asyncio.wait_for(run, 8)
        assert result.kind == "done" and len(asked) == 2, (result, len(asked))
    print("[the_reply_being_written_is_never_cut] OK")


async def test_fired_or_stopped_in_line_it_ends() -> None:
    """Its run cancelled (fired, a Stop) while in line, or while it holds
    there: it ends -- it isn't taken for the pause's doing and tried again."""

    async def chat(request: web.Request, _body: dict[str, Any]) -> web.StreamResponse:
        return await _say(request, "no")

    for paused in (False, True):
        async with (
            _worker(chat) as (dev, client),
            client.scheduler.slot("worker"),
        ):
            run = asyncio.ensure_future(dev.run("build it"))
            await _wait_for(lambda: client.scheduler.busy_snapshot() == (1, 1))
            if paused:
                dev.pause()  # (and cancelled in the same breath)
            run.cancel()
            done, _ = await asyncio.wait([run], timeout=2)
            assert done, "still running after it was cancelled"
            assert client.scheduler.busy_snapshot() == (1, 0)
            assert dev._call is None and not dev.at_model
    print("[fired_or_stopped_in_line_it_ends] OK")


async def test_a_compaction_holds_in_line_too() -> None:
    """Its summary's request waits in line when the pause comes: it holds, the
    summary is asked for after, of the same history, and the time it held
    isn't the compaction's. The Archivist's request the same."""
    asked: list[str] = []

    async def chat(request: web.Request, body: dict[str, Any]) -> web.StreamResponse:
        asked.append(str(body["messages"][-1]["content"]))
        return await _say(request, "Built the first half.")

    for forced in (False, True):
        asked.clear()
        async with _worker(chat, ctx_window_tokens=2000) as (dev, client):
            dev.messages.append({"role": "user", "content": "Build it."})
            for i in range(30):
                dev.messages.append({"role": "assistant", "content": f"{i} " * 100})
                dev.messages.append({"role": "user", "content": "go on"})
            dev.status = "working"  # (as in a run: idle, mail would start one)
            events = BUS.subscribe()
            try:
                async with client.scheduler.slot("worker"):
                    work = asyncio.ensure_future(dev._maybe_compact(force=forced))
                    await _wait_for(lambda: client.scheduler.busy_snapshot() == (1, 1))
                    assert dev.at_model
                    dev.pause()
                    await _wait_for(lambda: dev._held, 2)
                    assert client.scheduler.busy_snapshot() == (1, 0), "still in line"
                    dev.post_user_message("Use blue.")
                await asyncio.sleep(1.2)
                assert not asked, "asked for a summary while paused"
                dev.resume()
                assert await asyncio.wait_for(work, 5), "not compacted"
                took = dev.compaction_stats["duration_ms"]
                assert took < 1000, f"the pause counted: {took:.0f} ms"
                assert len(asked) == 1, asked
                assert (SELF_COMPACTION_MARKER in asked[0]) is not forced
                # (The message waits for the turn.)
                assert dev.inbox and "Use blue." not in str(dev.messages)
                assert "Built the first half." in str(dev.messages)
            finally:
                BUS.unsubscribe(events)
    print("[a_compaction_holds_in_line_too] OK")


async def _async_tests(root: Path) -> None:
    await test_a_pause_empties_the_line(root / "line")
    await test_a_pause_doesnt_wait_for_a_server_thats_down(root / "down")
    await test_a_restart_finds_them_where_they_held(root / "restart")
    await test_one_agent_paused_in_line_hears_what_came_meanwhile()
    await test_the_reply_being_written_is_never_cut()
    await test_fired_or_stopped_in_line_it_ends()
    await test_a_compaction_holds_in_line_too()


def main() -> int:
    asyncio.run(_async_tests(Path(tempfile.mkdtemp())))
    print("All pause-in-line tests passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
