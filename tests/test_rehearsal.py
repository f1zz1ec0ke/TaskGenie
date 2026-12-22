"""Scale and chaos rehearsal against the scripted model server
(scripts/demo_llm.py): a generated company, faults injected into replies,
and a server with a fixed number of slots. Runs the real LLM client, model
queue, agents and session runner end to end -- no real model.

Standalone: `python -m tests.test_rehearsal`. Bigger runs by hand:
`python scripts/demo_llm.py --company 300 --chaos 0.05 --slots 8`.
"""

from __future__ import annotations

import asyncio
import json
import random
import sys
import tempfile
import time
from collections import Counter
from functools import partial
from pathlib import Path
from typing import Any

import aiohttp
from aiohttp import web
from aiohttp.test_utils import TestServer

from taskgenie import agent as agent_module
from taskgenie import archivist as archivist_module
from taskgenie.agent import Agent
from taskgenie.event_logger import iter_events
from taskgenie.llm import LMStudioClient
from taskgenie.prompts import worker_prompt
from taskgenie.runner import ActiveSession, RunOptions, SessionManager
from taskgenie.session import Session
from taskgenie.settings import SETTINGS
from tests.fakes import demo_module
from tests.helpers import (
    dangling,
    fresh_settings,
    isolated,
    quiet_console,
    wait_for,
)


async def _rehearse(
    tmp_path: Path,
    *,
    company: int,
    chaos: float,
    seed: int,
    slots: int,
    speed: float = 0,
    priority_slots: int = 1,
) -> tuple[int, dict, Session, float]:
    demo = demo_module()
    server = TestServer(
        demo.make_app(
            speed, False, True, company=company, chaos=chaos, seed=seed, slots=slots
        )
    )
    await server.start_server()
    url = f"http://{server.host}:{server.port}/v1"
    with isolated(
        tmp_path,
        base_url=url,
        api_key="x",
        model="demo",
        max_concurrent_llm=slots,
        priority_slots=priority_slots,
        stream=True,
    ):
        client = LMStudioClient()
        saved_archivist = archivist_module.LLM
        agent_module.LLM = client
        archivist_module.LLM = client
        manager = SessionManager(
            broker=None, console=quiet_console(), options=RunOptions(headless=True)
        )
        started = time.monotonic()
        try:
            active = manager.start_new("Rehearse the whole company")
            code = await asyncio.wait_for(active.wait(), 240)
        finally:
            await manager.shutdown()
            archivist_module.LLM = saved_archivist
        elapsed = time.monotonic() - started
        stats_url = f"http://{server.host}:{server.port}/demo/stats"
        async with aiohttp.ClientSession() as http, http.get(stats_url) as r:
            stats = await r.json()
        session = Session.load(active.session_id)
    await server.close()
    return code, stats, session, elapsed


async def test_company_with_chaos_finishes_within_the_slots(tmp_path: Path) -> None:
    demo = demo_module()
    shape = demo.Company(40)
    code, stats, session, elapsed = await _rehearse(
        tmp_path, company=40, chaos=0.15, seed=7, slots=4
    )
    assert code == 0, (code, stats)
    assert session.data.status == "done"
    agents = session.data.agents
    assert len(agents) == shape.total, (len(agents), shape.total)
    assert sum(stats["faults"].values()) >= 5, stats["faults"]
    # TaskGenie never sent the server more than its slots.
    assert stats["peak"] <= 4 and stats["queued_at_server"] == 0, stats
    # The model's reasoning went back with its turns.
    assert stats["reasoning_sent_back"] > 0, stats
    files = list(session.project_dir.rglob("*.md"))
    leaves = shape.depts * shape.workers
    errored = sum(1 for a in agents.values() if a["status"] == "error")
    # A worker hit by an injected context overflow (nothing to compact yet)
    # ends in error; everyone else delivers.
    assert len(files) + errored >= leaves, (len(files), errored, leaves)
    assert errored <= stats["faults"].get("context", 0), (errored, stats["faults"])
    print(
        f"[company_with_chaos_finishes_within_the_slots] OK "
        f"({len(agents)} agents, {stats['requests']} calls, "
        f"faults {dict(stats['faults'])}, {elapsed:.1f}s)"
    )


def _settled(active: ActiveSession) -> bool:
    return active.hold == "paused" or not active.running


async def test_a_company_comes_through_pauses_restarts_and_mail(
    tmp_path: Path,
) -> None:
    """At random moments: a pause, a restart on top of it (as an update is
    installed), a message from the user to anyone, one agent held for a
    moment, a server's error. Each pause is over soon, nothing is stopped
    mid-task by it, and the company delivers what it would have: everyone's
    work, each task given once."""
    seed = random.randrange(10_000)
    rng = random.Random(seed)
    demo = demo_module()
    # (Not those an agent may end by: here nobody's work is lost.)
    ends = ("context", "empty", "text_call")
    demo.FAULTS = tuple(f for f in demo.FAULTS if f[0] not in ends)
    shape = demo.Company(40)
    server = TestServer(
        demo.make_app(4, False, True, company=40, chaos=0.08, seed=seed, slots=8)
    )
    await server.start_server()
    did: Counter[str] = Counter()

    async def meddle(manager: SessionManager, active: ActiveSession) -> None:
        """For a moment, or until the session's over."""
        for _ in range(rng.randrange(1, 6)):
            if not active.running:
                return
            did[what := rng.choice(("mail", "hold one", "hold all"))] += 1
            who = rng.random()

            def one(what: str = what, who: float = who) -> Agent:
                assert active.org is not None
                agents = list(active.org.agents.values())
                agent = agents[int(who * len(agents))]
                if what == "mail":
                    agent.post_user_message("How is it going?")
                else:
                    agent.pause()
                return agent

            try:
                if what == "hold all":
                    await manager.pause(active.session_id)
                    await asyncio.sleep(rng.uniform(0, 0.3))
                    await manager.unpause(active.session_id)
                    continue
                agent = await active.call(one)
                await asyncio.sleep(rng.uniform(0, 0.3))
                if what == "hold one":
                    await active.call(agent.resume)
            except RuntimeError:  # (it has just ended)
                return

    with isolated(
        tmp_path,
        base_url=f"http://{server.host}:{server.port}/v1",
        api_key="x",
        model="demo",
        max_concurrent_llm=8,
        stream=True,
    ):
        client = LMStudioClient()
        saved_archivist = archivist_module.LLM
        agent_module.LLM = client
        archivist_module.LLM = client
        sid = ""
        code = None
        try:
            for restart in range(7):
                manager = SessionManager(
                    broker=None,
                    console=quiet_console(),
                    options=RunOptions(headless=True),
                )
                try:
                    if sid:
                        active = await manager.resume_async(sid)
                    else:
                        active = manager.start_new("Rehearse the whole company")
                    sid = active.session_id
                    over = asyncio.ensure_future(active.wait())
                    await asyncio.wait({over}, timeout=rng.uniform(0.1, 0.8))
                    await meddle(manager, active)
                    if restart == 6:
                        await asyncio.wait({over}, timeout=60)
                    if not active.running:
                        code = await asyncio.wait_for(over, 20)
                        break
                    assert restart < 6, f"it never finished (seed {seed})"
                    try:
                        await manager.pause(sid)
                        await wait_for(partial(_settled, active), 20)
                    except RuntimeError:  # (it has just ended)
                        pass
                    if not active.running:
                        code = await asyncio.wait_for(over, 20)
                        break
                finally:
                    await manager.shutdown()
                did["restart"] += 1
                saved = Session.load(sid).data
                for agent in saved.agents.values():
                    assert not dangling(agent["messages"]), (agent["name"], seed)
        finally:
            archivist_module.LLM = saved_archivist
        session = Session.load(sid)
        rows = [row for _offset, row in iter_events(session.events_path)]
    await server.close()
    agents = session.data.agents
    ended = Counter(a["status"] for a in agents.values())
    assert (code, ended) == (0, {"done": shape.total}), (code, ended, seed, did)
    files = [f for f in session.project_dir.rglob("*.md") if f.name != "README.md"]
    assert len(files) >= shape.depts * shape.workers, (len(files), seed)
    # Nobody was given its work again, or told that some was lost.
    assigned = Counter(r["data"]["agent_id"] for r in rows if r["kind"] == "assign")
    assert set(assigned.values()) == {1}, (assigned.most_common(3), seed)
    told = [
        str(m.get("content"))
        for a in agents.values()
        for m in a["messages"]
        if m.get("role") == "tool"
    ]
    assert not [t for t in told if "no longer live" in t or "was lost" in t], seed
    print(
        f"[a_company_comes_through_pauses_restarts_and_mail] OK (seed {seed}, "
        f"{dict(did)})"
    )


async def test_a_company_goes_on_through_changed_settings(tmp_path: Path) -> None:
    """Every few moments the user sets another server, with a model and a key
    only that one takes, and another number of slots. Nobody's run fails of
    it, and no server gets more at once than was ever allowed."""
    seed = random.randrange(10_000)
    rng = random.Random(seed)
    demo = demo_module()
    shape = demo.Company(40)
    strangers: list[str] = []

    async def place(name: str) -> TestServer:
        @web.middleware
        async def check(request: web.Request, handler: Any) -> web.StreamResponse:
            if request.method == "POST":
                if request.headers["Authorization"] != f"Bearer key-{name}":
                    strangers.append(name)
                model = (await request.json())["model"]
                if model != name:
                    error = {"message": f"The model `{model}` does not exist."}
                    return web.json_response({"error": error}, status=404)
            return await handler(request)

        app = demo.make_app(4, False, True, company=40, chaos=0, seed=seed, slots=4)
        app.middlewares.append(check)
        server = TestServer(app)
        await server.start_server()
        return server

    servers = {name: await place(name) for name in ("a", "b")}

    def choice(name: str) -> dict[str, Any]:
        slots = rng.randint(1, 4)
        return {
            "TASKGENIE_BASE_URL": f"http://127.0.0.1:{servers[name].port}/v1",
            "TASKGENIE_API_KEY": f"key-{name}",
            "TASKGENIE_MODEL": name,
            "TASKGENIE_WORKER_MODEL": rng.choice(("", name)),
            "TASKGENIE_MAX_CONCURRENT_LLM": slots,
            "TASKGENIE_PRIORITY_SLOTS": rng.randint(-1, slots - 1),
        }

    changes = 0
    with isolated(tmp_path), fresh_settings(stream=True):
        client = LMStudioClient()
        SETTINGS.on_change(client.settings_changed)
        SETTINGS.save(choice("a"))
        saved_archivist = archivist_module.LLM
        agent_module.LLM = archivist_module.LLM = client
        manager = SessionManager(
            broker=None, console=quiet_console(), options=RunOptions(headless=True)
        )
        try:
            active = manager.start_new("Rehearse the whole company")
            until = time.monotonic() + 50
            while active.running and time.monotonic() < until:
                await asyncio.to_thread(SETTINGS.save, choice(rng.choice("ab")))
                changes += 1
                await asyncio.sleep(rng.uniform(0, 0.15))
            assert not active.running, f"it got stuck (seed {seed})"
            code = await active.wait()
        finally:
            await manager.shutdown()
            archivist_module.LLM = saved_archivist
            SETTINGS._listeners.remove(client.settings_changed)
        agents = Session.load(active.session_id).data.agents
    asked = {}
    for name, server in servers.items():
        async with (
            aiohttp.ClientSession() as http,
            http.get(server.make_url("/demo/stats")) as r,
        ):
            asked[name] = await r.json()
        await server.close()
    states = Counter(a["status"] for a in agents.values())
    assert code == 0 and states["error"] == 0, (seed, code, states)
    assert len(agents) == shape.total, (seed, len(agents))
    assert not strangers, f"a key went to the other server (seed {seed})"
    assert all(s["requests"] > 5 and s["peak"] <= 4 for s in asked.values()), asked
    assert changes > 5, changes
    print(f"[a_company_goes_on_through_changed_settings] OK ({changes} changes)")


async def test_an_agent_compacts_itself_over_http(tmp_path: Path) -> None:
    """A worker with a long history fills its window and summarises itself
    in its own conversation -- through the real client, queue and
    streaming, against the demo server -- then carries on and finishes.
    The model's reasoning goes back with its turns."""
    demo = demo_module()
    server = TestServer(demo.make_app(0, False, True, company=20))
    await server.start_server()
    url = f"http://{server.host}:{server.port}/v1"
    with isolated(
        tmp_path,
        base_url=url,
        api_key="x",
        model="demo",
        stream=True,
        ctx_window_tokens=7400,
    ):
        client = LMStudioClient()
        saved_archivist = archivist_module.LLM
        agent_module.LLM = client
        archivist_module.LLM = client
        try:
            worker = Agent(
                name="Dept1W1",
                role_type="worker",
                system_prompt=worker_prompt(
                    "Dept1W1", "Dept1", "Write the Dept1 notes."
                ),
            )
            # An earlier assignment and thirty turns of reading notes.
            worker.messages.append({"role": "user", "content": "Read the old notes."})
            for i in range(30):
                worker.messages.append(
                    {
                        "role": "assistant",
                        "content": f"Reading part {i}.",
                        "tool_calls": [
                            {
                                "id": f"r{i}",
                                "type": "function",
                                "function": {
                                    "name": "read_file",
                                    "arguments": f'{{"path": "notes-{i}.md"}}',
                                },
                            }
                        ],
                    }
                )
                worker.messages.append(
                    {"role": "tool", "tool_call_id": f"r{i}", "content": "z" * 600}
                )
            result = await worker.run("Deliver the Dept1W1 part of: rehearse")
        finally:
            archivist_module.LLM = saved_archivist
        async with aiohttp.ClientSession() as http:
            stats_url = f"http://{server.host}:{server.port}/demo/stats"
            async with http.get(stats_url) as r:
                stats = await r.json()
    await server.close()
    assert result.kind == "done", result
    assert stats["compactions"] == 1, stats
    summary = worker.messages[2]["content"]
    assert summary.startswith("[archived summary of") and "written by you" in summary
    assert worker.compaction_stats["count"] == 1, worker.compaction_stats
    assert len(worker.messages) < 20, len(worker.messages)
    assert any(m.get("reasoning_content") for m in worker.messages), "reasoning dropped"
    print(
        f"[an_agent_compacts_itself_over_http] OK ({len(worker.messages)} messages after)"
    )


def test_the_demo_ceo_retries_a_refused_assignment() -> None:
    """The smoke test failed now and then: the user's "how's it going?"
    reached EngineManager just before the CEO assigned it, so the assign was
    refused (it was answering) -- and the scripted CEO never tried again."""
    demo = demo_module()

    def tool(call_id: str, result: dict) -> dict:
        return {"role": "tool", "tool_call_id": call_id, "content": json.dumps(result)}

    def turn(*calls: tuple[str, str, dict], content: str = "") -> dict:
        return {
            "role": "assistant",
            "content": content,
            "tool_calls": [
                {
                    "id": cid,
                    "type": "function",
                    "function": {"name": name, "arguments": json.dumps(args)},
                }
                for cid, name, args in calls
            ],
        }

    messages = [
        {"role": "system", "content": "You are the CEO of TaskGenie"},
        {"role": "user", "content": "Build a platformer with ball pits"},
        turn(
            ("h1", "hire", {"name": "EngineManager"}),
            ("h2", "hire", {"name": "DocsManager"}),
        ),
        tool("h1", {"agent_id": "eng-1", "name": "EngineManager"}),
        tool("h2", {"agent_id": "docs-1", "name": "DocsManager"}),
        turn(
            ("a1", "assign", {"agent_id": "eng-1"}),
            ("a2", "assign", {"agent_id": "docs-1"}),
        ),
        tool(
            "a1",
            {
                "error": "EngineManager is answering a message right now. Try again in a moment."
            },
        ),
        tool("a2", {"task_handle": "task-d", "agent_id": "docs-1"}),
    ]
    plan = demo._plan("CEO", messages, ask=False)
    assigns = [
        json.loads(c["arguments"]) for c in plan["calls"] if c["name"] == "assign"
    ]
    assert plan["content"].startswith(demo._RETRY), plan
    assert [a["agent_id"] for a in assigns] == ["eng-1"], assigns
    # Once it's accepted, the script carries on where it was: waiting.
    messages += [
        turn(
            ("w1", "wait_for_messages", {}),
            ("a3", "assign", {"agent_id": "eng-1"}),
            content=plan["content"],
        ),
        tool("w1", {"messages": []}),
        tool("a3", {"task_handle": "task-e", "agent_id": "eng-1"}),
    ]
    plan = demo._plan("CEO", messages, ask=False)
    awaited = [
        json.loads(c["arguments"])
        for c in plan["calls"]
        if c["name"] == "await_results"
    ]
    assert awaited and set(awaited[0]["task_handles"]) == {"task-d", "task-e"}, plan
    print("[the_demo_ceo_retries_a_refused_assignment] OK")


def main() -> int:
    test_the_demo_ceo_retries_a_refused_assignment()
    root = Path(tempfile.mkdtemp(prefix="tg-rehearsal-"))
    asyncio.run(test_company_with_chaos_finishes_within_the_slots(root))
    (root / "restarts").mkdir()
    asyncio.run(
        test_a_company_comes_through_pauses_restarts_and_mail(root / "restarts")
    )
    (root / "settings").mkdir()
    (root / "compact").mkdir()
    asyncio.run(test_a_company_goes_on_through_changed_settings(root / "settings"))
    asyncio.run(test_an_agent_compacts_itself_over_http(root / "compact"))
    print("\nRehearsal passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
