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
import sys
import tempfile
import time
from pathlib import Path

import aiohttp
from aiohttp.test_utils import TestServer

from taskgenie import agent as agent_module
from taskgenie import archivist as archivist_module
from taskgenie.llm import LMStudioClient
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
            code = await asyncio.wait_for(active.task, 240)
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


def main() -> int:
    root = Path(tempfile.mkdtemp(prefix="tg-rehearsal-"))
    asyncio.run(test_company_with_chaos_finishes_within_the_slots(root))
    print("\nRehearsal passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
