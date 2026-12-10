"""Five sessions at once in one process, against the scripted model server
(scripts/demo_llm.py): the real LLM client, model queue, agents, session
runner and workspace history, no real model. Each session runs a generated
company with a few injected faults; one is paused mid-run while the others
go on, one is stopped. Checks that they share the model's slots and nothing
else: each delivers into its own project, logs only its own agents, keeps its
own history, and a pause or a stop in one doesn't touch the others.

Standalone: `python -m tests.test_multi_session`.
"""

from __future__ import annotations

import asyncio
import json
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

import aiohttp
from aiohttp.test_utils import TestServer

from taskgenie import agent as agent_module
from taskgenie import archivist as archivist_module
from taskgenie.llm import LMStudioClient
from taskgenie.runner import ActiveSession, RunOptions, SessionManager
from taskgenie.session import Session
from taskgenie.versions import WorkspaceVersions, git_dir_for
from tests.helpers import quiet_console
from tests.test_rehearsal import _demo_module
from tests.test_web_ui import isolated

SESSIONS = 5
COMPANY = 24  # agents per session
SLOTS = 4


async def _until(check, timeout: float, what: str) -> None:
    deadline = time.monotonic() + timeout
    while not check():
        if time.monotonic() > deadline:
            raise AssertionError(f"timed out waiting for {what}")
        await asyncio.sleep(0.02)


async def test_five_sessions_share_the_model_and_nothing_else(tmp_path: Path) -> None:
    demo = _demo_module()
    shape = demo.Company(COMPANY)
    leaves = shape.depts * max(1, shape.teams) * shape.workers
    server = TestServer(
        demo.make_app(
            # (a little slower than instant, so the sessions overlap)
            50,
            False,
            True,
            company=COMPANY,
            chaos=0.04,
            seed=11,
            slots=SLOTS,
        )
    )
    await server.start_server()
    base = f"http://{server.host}:{server.port}"
    http = aiohttp.ClientSession()

    async def demo_stats() -> dict:
        async with http.get(f"{base}/demo/stats") as r:
            return await r.json()

    requests_by: Counter[str] = Counter()

    async def poll() -> None:
        # Requests per session: the conversation id is "<session>/<agent>".
        while True:
            stats = await demo_stats()
            requests_by.clear()
            for conv, n in stats["by_conversation"].items():
                requests_by[conv.split("/", 1)[0]] += n
            await asyncio.sleep(0.02)

    with isolated(
        tmp_path,
        base_url=f"{base}/v1",
        api_key="x",
        model="demo",
        max_concurrent_llm=SLOTS,
        priority_slots=1,
        stream=True,
    ):
        client = LMStudioClient()
        saved_archivist = archivist_module.LLM
        agent_module.LLM = client
        archivist_module.LLM = client
        manager = SessionManager(
            broker=None,
            console=quiet_console(),
            options=RunOptions(headless=True),
            max_sessions=SESSIONS,
        )
        poller = asyncio.ensure_future(poll())
        started = time.monotonic()
        try:
            names = ["alpha", "bravo", "charlie", "delta", "echo"]
            sessions: dict[str, ActiveSession] = {
                n: manager.start_new(f"Rehearse the {n} company", project=n)
                for n in names
            }
            sid = {n: a.session_id for n, a in sessions.items()}

            # The limit holds: a sixth is refused while five run.
            try:
                manager.start_new("one too many", project="foxtrot")
            except RuntimeError as e:
                assert "limit is 5" in str(e), e
            else:
                raise AssertionError("a sixth session started")

            # Bravo is paused once its company is at work; echo is stopped.
            await _until(lambda: requests_by[sid["bravo"]] >= 6, 60, "bravo to start")
            await manager.pause(sid["bravo"])
            await _until(
                lambda: sessions["bravo"].hold == "paused", 60, "bravo to pause"
            )
            await asyncio.sleep(0.1)  # (the poller catches up)
            bravo_paused_at = requests_by[sid["bravo"]]

            await _until(lambda: requests_by[sid["echo"]] >= 6, 60, "echo to start")
            await manager.stop(sid["echo"])
            await asyncio.sleep(0.1)
            echo_stopped_at = requests_by[sid["echo"]]

            codes = {}
            for n in ("alpha", "charlie", "delta"):
                codes[n] = await asyncio.wait_for(sessions[n].wait(), 240)
            await asyncio.sleep(0.1)
            # Three sessions finished while bravo held: it asked for nothing.
            assert sessions["bravo"].running and sessions["bravo"].hold == "paused"
            assert requests_by[sid["bravo"]] == bravo_paused_at, (
                "bravo called the model while paused",
                requests_by[sid["bravo"]],
                bravo_paused_at,
            )

            await manager.unpause(sid["bravo"])
            codes["bravo"] = await asyncio.wait_for(sessions["bravo"].wait(), 240)
            await asyncio.sleep(0.1)
            assert requests_by[sid["echo"]] == echo_stopped_at, "echo went on"
            elapsed = time.monotonic() - started
            stats = await demo_stats()
        finally:
            poller.cancel()
            await manager.shutdown()
            archivist_module.LLM = saved_archivist
            await http.close()

        assert codes == dict.fromkeys(("alpha", "charlie", "delta", "bravo"), 0), codes
        # The five shared the server's slots: never more in flight, never a
        # request queued at the server.
        assert stats["peak"] <= SLOTS and stats["queued_at_server"] == 0, stats
        # Every request came from one of the five sessions' agents.
        assert set(requests_by) <= set(sid.values()), set(requests_by)

        projects = set()
        for n, s in sid.items():
            session = Session.load(s)
            agents = session.data.agents
            project = session.project_dir
            projects.add(project)
            # Its events: its own agents, tagged with its own id.
            mine = set(agents)
            with session.events_path.open(encoding="utf-8") as log:
                for line in log:
                    row = json.loads(line)
                    assert row["session_id"] == s, (n, row["session_id"])
                    assert row["agent_id"] in mine or row["agent_id"] in (
                        "",
                        "session",
                    ), (n, row["agent_id"], row["kind"])
            if n == "echo":
                assert session.data.status != "done", session.data.status
                continue
            assert session.data.status == "done", (n, session.data.status)
            assert len(agents) == shape.total, (n, len(agents), shape.total)
            # Its deliverables are in its own project, all of them (a worker
            # hit by an injected context overflow ends in error instead).
            files = [p for p in project.rglob("*.md") if p.name != "README.md"]
            errored = sum(1 for a in agents.values() if a["status"] == "error")
            assert len(files) + errored >= leaves, (n, len(files), errored, leaves)
            assert all(f.read_text().startswith("# Dept") for f in files), n
            # Its own history: every file delivered is in it. (Which worker
            # a commit names isn't checked: one commit takes a burst of
            # workers finishing, named after the first.)
            versions = WorkspaceVersions.open(project)
            if versions is not None:
                assert git_dir_for(project).is_dir()
                tracked = set(versions.git("ls-files").splitlines())
                for f in files:
                    rel = f.relative_to(project).as_posix()
                    assert rel in tracked, (n, rel, sorted(tracked)[:10])
        assert len(projects) == SESSIONS, projects
        assert len({git_dir_for(p) for p in projects}) == SESSIONS
    await server.close()
    print(
        f"[five_sessions_share_the_model_and_nothing_else] OK "
        f"({SESSIONS} x {shape.total} agents, {stats['requests']} calls, "
        f"faults {dict(stats['faults'])}, {elapsed:.1f}s)"
    )


async def _main() -> None:
    await test_five_sessions_share_the_model_and_nothing_else(Path(tempfile.mkdtemp()))


def main() -> int:
    asyncio.run(_main())
    print("\nAll multi-session tests passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
