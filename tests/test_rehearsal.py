"""Scale and chaos rehearsal against the scripted model server
(scripts/demo_llm.py): a generated company, faults injected into replies,
and a server with a fixed number of slots. Runs the real LLM client, model
queue, agents and session runner end to end -- no real model.

Standalone: `python -m tests.test_rehearsal`. Bigger runs by hand:
`python scripts/demo_llm.py --company 300 --chaos 0.05 --slots 8`.
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
import sys
import tempfile
import time
from pathlib import Path

import aiohttp
from aiohttp.test_utils import TestServer

from taskgenie import agent as agent_module
from taskgenie import archivist as archivist_module
from taskgenie.agent import Agent
from taskgenie.llm import LMStudioClient
from taskgenie.prompts import worker_prompt
from taskgenie.runner import RunOptions, SessionManager
from taskgenie.session import Session
from tests.helpers import quiet_console
from tests.test_web_ui import isolated

_DEMO = Path(__file__).resolve().parent.parent / "scripts" / "demo_llm.py"


def _demo_module():
    spec = importlib.util.spec_from_file_location("demo_llm", _DEMO)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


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
    demo = _demo_module()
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
    demo = _demo_module()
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


async def test_an_agent_compacts_itself_over_http(tmp_path: Path) -> None:
    """A worker with a long history fills its window and summarises itself
    in its own conversation -- through the real client, queue and
    streaming, against the demo server -- then carries on and finishes.
    The model's reasoning goes back with its turns."""
    demo = _demo_module()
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
    demo = _demo_module()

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
    (root / "compact").mkdir()
    asyncio.run(test_an_agent_compacts_itself_over_http(root / "compact"))
    print("\nRehearsal passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
