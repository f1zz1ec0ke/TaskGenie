"""Background jobs (taskgenie/tools/jobs.py): a server that keeps running
between snippets, its log, and every way a job ends -- stop_job, its agent's
run ending, a pause, its maximum lifetime, the caps -- plus a snippet that
runs out of time returning what it printed.

Standalone: `python -m tests.test_jobs`. The runner is the tests' own
(tests/__init__.py); no model is used.
"""

from __future__ import annotations

import asyncio
import json
import socket
import sys
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from taskgenie import agent as agent_module
from taskgenie.config import CONFIG
from taskgenie.interaction import PromptBroker
from taskgenie.org import current_org
from taskgenie.runner import RunOptions, SessionManager
from taskgenie.tools import jobs, work
from tests.fakes import ScriptLLM, reply
from tests.helpers import (
    install,
    isolated,
    make_team,
    quiet_console,
    restore_config,
    set_config,
    tc,
    wait_for,
)


def _port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _server(port: int, banner: str = "up") -> dict[str, Any]:
    code = (
        "import http.server, sys\n"
        f"print('{banner}', flush=True)\n"
        "class H(http.server.BaseHTTPRequestHandler):\n"
        "    def do_GET(self):\n"
        "        self.send_response(200); self.end_headers(); self.wfile.write(b'hello-from-job')\n"
        "    def log_message(self, *a): print('request', flush=True)\n"
        f"http.server.HTTPServer(('127.0.0.1', {port}), H).serve_forever()\n"
    )
    return {"code": code, "language": "python", "name": "web"}


def _fetch(port: int) -> dict[str, Any]:
    code = (
        "import time, urllib.request\n"
        "for _ in range(50):\n"
        "    try:\n"
        f"        print(urllib.request.urlopen('http://127.0.0.1:{port}', timeout=2).read().decode()); break\n"
        "    except OSError:\n"
        "        time.sleep(0.2)\n"
        "else:\n"
        "    print('NO ANSWER')\n"
    )
    return {"code": code, "language": "python"}


async def _until(cond: Callable[[], bool], timeout: float = 10.0) -> None:
    end = time.monotonic() + timeout
    while not cond():
        assert time.monotonic() < end, "timed out"
        await asyncio.sleep(0.1)


async def _answers(dev: Any, port: int) -> bool:
    out = await work._exec_code(dev, _fetch(port))
    return "hello-from-job" in out


def _id(started: str) -> str:
    return started.split("job ", 1)[1].split(" ", 1)[0]


async def test_a_job_outlives_the_snippet_and_is_tested_from_the_next() -> None:
    restore = install(ScriptLLM({}))
    try:
        _ceo, _mgr, dev = make_team()
        port = _port()
        started = await jobs._start_job(dev, _server(port))
        assert started.startswith("started."), started
        job_id = _id(started)
        # A later snippet reaches it (it's not stopped when start_job returns).
        assert await _answers(dev, port), "the server didn't answer"
        status = await jobs._job_status(dev, {"job_id": job_id})
        assert "RUNNING" in status and "up" in status and "request" in status, status
        assert f".jobs/{job_id}.log" in status, status
        listing = await jobs._job_status(dev, {})
        assert job_id in listing and "RUNNING" in listing, listing
        # Its log is a file in scratch, readable by the file tools.
        log = await work._read_file(dev, {"path": f".jobs/{job_id}.log"})
        assert "up" in log, log
        # Not another agent's.
        other = await jobs._job_status(_mgr, {"job_id": job_id})
        assert "no job" in other, other
        stopped = await jobs._stop_job(dev, {"job_id": job_id})
        assert "STOPPED" in stopped and "stop_job" in stopped, stopped
        # ... and everything it started is gone, in the runner.
        assert not await _answers_once(dev, port), "the server survived stop_job"
        again = await jobs._stop_job(dev, {"job_id": job_id})
        assert "STOPPED" in again, again
    finally:
        jobs.stop_all(wait=2)
        restore()
    print("[a_job_outlives_the_snippet_and_is_tested_from_the_next] OK")


async def _answers_once(dev: Any, port: int) -> bool:
    code = (
        "import urllib.request\n"
        "try:\n"
        f"    print(urllib.request.urlopen('http://127.0.0.1:{port}', timeout=2).read().decode())\n"
        "except OSError:\n"
        "    print('REFUSED')\n"
    )
    for _ in range(40):  # (the runner ends the run a moment after the client)
        out = await work._exec_code(dev, {"code": code, "language": "python"})
        if "REFUSED" in out:
            return False
        await asyncio.sleep(0.25)
    return True


async def test_a_job_that_fails_to_start_says_so() -> None:
    restore = install(ScriptLLM({}))
    try:
        _ceo, _mgr, dev = make_team()
        out = await jobs._start_job(
            dev, {"code": "echo oops >&2; exit 3", "language": "shell"}
        )
        assert "already ended" in out and "EXITED with code 3" in out, out
        assert "oops" in out, out
    finally:
        jobs.stop_all(wait=2)
        restore()
    print("[a_job_that_fails_to_start_says_so] OK")


async def test_jobs_end_with_the_agents_run() -> None:
    port = _port()
    llm = ScriptLLM(
        {
            "Dev": lambda n, _m: (
                reply(
                    tc("a", "start_job", **_server(port)),
                )
                if n == 0
                else reply(tc("b", "complete", report="done"))
            ),
        }
    )
    restore = install(llm)
    try:
        _ceo, _mgr, dev = make_team()
        await dev.run("serve")
        assert not jobs._running(dev.id), "a job outlived its agent's run"
        assert not await _answers_once(dev, port), "the server outlived the run"
        text = await jobs._job_status(dev, {})
        assert "STOPPED" in text and "run ended" in text, text
    finally:
        jobs.stop_all(wait=2)
        restore()
    print("[jobs_end_with_the_agents_run] OK")


async def test_a_pause_stops_jobs_and_job_status_says_so() -> None:
    restore = install(ScriptLLM({}))
    try:
        _ceo, _mgr, dev = make_team()
        started = await jobs._start_job(dev, {"code": "sleep 600", "language": "shell"})
        job_id = _id(started)
        dev.paused = True
        task = asyncio.ensure_future(dev._checkpoint())
        await _until(lambda: not jobs._running(dev.id))
        status = await jobs._job_status(dev, {"job_id": job_id})
        assert "STOPPED" in status and "pause" in status, status
        dev.paused = False
        dev.release_hold()
        await asyncio.wait_for(task, 5)
        # After a restart the record is gone: the message says what to do.
        jobs._JOBS.clear()
        gone = await jobs._job_status(dev, {"job_id": job_id})
        assert "start it again" in gone, gone
    finally:
        jobs.stop_all(wait=2)
        restore()
    print("[a_pause_stops_jobs_and_job_status_says_so] OK")


async def test_a_pause_stops_the_jobs_of_who_waits_for_messages() -> None:
    """An agent in `wait_for_messages` counts as holding at once: its jobs
    ran on through the pause, up to 15 minutes. Its session's pause or its
    own, begun before the wait or during it."""
    restore = install(ScriptLLM({}))
    try:
        ceo, _mgr, dev = make_team()
        dev.status = "working"

        def pause(on: bool, own: bool) -> None:
            if own:
                (dev.pause if on else dev.resume)()
                return
            dev.org.holding = on
            for a in list(dev.org.agents.values()) if on else ():
                a.hold_now()  # (as SessionManager.pause does)

        for own, first in ((True, "wait"), (False, "wait"), (False, "pause")):
            code = {"code": "sleep 600", "language": "shell"}
            job_id = _id(await jobs._start_job(dev, code))
            if first == "pause":
                pause(True, own)
                assert jobs._running(dev.id), "it's mid-turn: not yet"
            wait = asyncio.ensure_future(dev._tool_wait_for_messages(60))
            await _until(lambda: dev.waiting_on)
            if first == "wait":
                assert jobs._running(dev.id)
                pause(True, own)
            assert dev.settled()
            await _until(lambda: not jobs._running(dev.id))
            status = await jobs._job_status(dev, {"job_id": job_id})
            assert "STOPPED" in status and "pause" in status, status
            pause(False, own)
            dev.receive_mail("go", ceo)
            await asyncio.wait_for(wait, 5)
            dev.inbox.clear()
            dev._mail_waiter().clear()
    finally:
        jobs.stop_all(wait=2)
        restore()
    print("[a_pause_stops_the_jobs_of_who_waits_for_messages] OK")


async def test_pausing_a_session_stops_them_too(tmp_path: Path) -> None:
    """The same, from Pause in the browser: paused, no job is left running."""

    def ceo(n: int, messages: list) -> Any:
        if n == 0:
            hire = {"name": "Dev", "role_type": "worker", "role_prompt": "build"}
            return reply(tc("h", "hire", **hire))
        said = [json.loads(m["content"]) for m in messages if m["role"] == "tool"]
        if n == 1:
            return reply(tc("a", "assign", agent_id=said[0]["agent_id"], task="go"))
        return reply(tc("w", "await_results", task_handles=[said[1]["task_handle"]]))

    def dev(n: int, _messages: list) -> Any:
        if n == 0:
            return reply(tc("j", "start_job", code="sleep 600", language="shell"))
        return reply(tc("m", "wait_for_messages", timeout_seconds=60))

    with isolated(tmp_path, max_depth=1):
        agent_module.LLM = ScriptLLM({"CEO": ceo, "Dev": dev})  # type: ignore[assignment]
        manager = SessionManager(
            broker=PromptBroker(), console=quiet_console(), options=RunOptions()
        )
        try:
            active = manager.start_new("build it")

            def worker() -> Any:
                agents = list(active.org.agents.values()) if active.org else []
                return next((a for a in agents if a.name == "Dev"), None)

            await wait_for(lambda: worker() is not None and worker().waiting_on)
            assert jobs._running(worker().id)
            await manager.pause(active.session_id)
            await wait_for(lambda: active.hold == "paused")
            await wait_for(lambda: not jobs._running(worker().id), 5)
        finally:
            await manager.shutdown()
            jobs.stop_all(wait=2)
    print("[pausing_a_session_stops_them_too] OK")


async def test_a_pause_empties_the_line_for_code_too() -> None:
    """Snippets waiting for a slot ran after the pause had begun, one after
    the other: with a slow one in front, the session wasn't paused for as
    long as they all took."""
    restore = install(ScriptLLM({}))
    config = set_config(exec_concurrency=1)
    try:
        _ceo, _mgr, dev = make_team()
        scratch = Path(dev.scratch_dir)
        first = "touch begun; while [ ! -e go ]; do sleep 0.05; done; echo finished"

        def run(code: str) -> asyncio.Task[str]:
            args = {"code": code, "language": "shell"}
            return asyncio.create_task(work._exec_code(dev, args))

        running = run(first)
        await _until((scratch / "begun").exists)
        in_line = [run(f"touch ran{i}") for i in range(3)]
        await asyncio.sleep(0.2)
        dev.org.holding = True
        done, _ = await asyncio.wait(in_line, timeout=5)
        assert len(done) == 3, "still in line, or running"
        for t in in_line:
            said = t.result()
            assert said.startswith("[paused]") and "hasn't run" in said, said
        # The one that had begun finishes, and its output is kept.
        assert not running.done()
        (scratch / "go").touch()
        assert "finished" in await asyncio.wait_for(running, 20)
        assert not list(scratch.glob("ran*"))
        # (A call made in a turn that's finishing runs, if there's a slot.)
        assert "exit_code=0" in await run("touch ran-later")
    finally:
        current_org().holding = False
        restore_config(config)
        restore()
    print("[a_pause_empties_the_line_for_code_too] OK")


async def test_the_caps_refuse() -> None:
    restore = install(ScriptLLM({}))
    old = (CONFIG.jobs_per_agent, CONFIG.jobs_total)
    try:
        _ceo, mgr, dev = make_team()
        object.__setattr__(CONFIG, "jobs_per_agent", 2)
        object.__setattr__(CONFIG, "jobs_total", 3)
        sleeper = {"code": "sleep 600", "language": "shell"}
        a = await jobs._start_job(dev, sleeper)
        b = await jobs._start_job(dev, sleeper)
        assert a.startswith("started.") and b.startswith("started."), (a, b)
        c = await jobs._start_job(dev, sleeper)
        assert "refused" in c and "per agent" in c and "stop_job" in c, c
        d = await jobs._start_job(mgr, sleeper)
        assert d.startswith("started."), d
        e = await jobs._start_job(mgr, sleeper)
        assert "refused" in e and "across" in e, e
        # Stopping one makes room.
        await jobs._stop_job(dev, {"job_id": _id(a)})
        f = await jobs._start_job(dev, sleeper)
        assert f.startswith("started."), f
    finally:
        object.__setattr__(CONFIG, "jobs_per_agent", old[0])
        object.__setattr__(CONFIG, "jobs_total", old[1])
        jobs.stop_all(wait=2)
        restore()
    print("[the_caps_refuse] OK")


async def test_a_job_stops_at_its_maximum_lifetime() -> None:
    restore = install(ScriptLLM({}))
    old = CONFIG.job_max_seconds
    try:
        _ceo, _mgr, dev = make_team()
        object.__setattr__(CONFIG, "job_max_seconds", 2)
        started = await jobs._start_job(dev, {"code": "sleep 600", "language": "shell"})
        job_id = _id(started)
        await _until(lambda: not jobs._running(dev.id), timeout=10)
        status = await jobs._job_status(dev, {"job_id": job_id})
        assert "STOPPED" in status and "maximum lifetime" in status, status
    finally:
        object.__setattr__(CONFIG, "job_max_seconds", old)
        jobs.stop_all(wait=2)
        restore()
    print("[a_job_stops_at_its_maximum_lifetime] OK")


async def test_a_timed_out_snippet_returns_what_it_printed() -> None:
    restore = install(ScriptLLM({}))
    old = CONFIG.exec_timeout_seconds
    try:
        _ceo, _mgr, dev = make_team()
        object.__setattr__(CONFIG, "exec_timeout_seconds", 2)
        out = await work._exec_code(
            dev,
            {
                "language": "shell",
                "code": "echo first-line; echo err-line >&2; sleep 600",
            },
        )
        assert "killed after 2 s" in out, out
        assert "first-line" in out and "err-line" in out, out
        assert "start_job" in out and "job_status" in out, out
        silent = await work._exec_code(dev, {"language": "shell", "code": "sleep 600"})
        assert "killed after" in silent and "printed nothing" in silent, silent
    finally:
        object.__setattr__(CONFIG, "exec_timeout_seconds", old)
        restore()
    print("[a_timed_out_snippet_returns_what_it_printed] OK")


async def test_the_tools_are_registered_for_workers_only() -> None:
    from taskgenie.tools import REGISTRY

    work_names = {t["function"]["name"] for t in REGISTRY.work_tools()}
    mgmt_names = {t["function"]["name"] for t in REGISTRY.management_tools()}
    for name in ("start_job", "job_status", "stop_job"):
        assert name in work_names and name not in mgmt_names, name
    print("[the_tools_are_registered_for_workers_only] OK")


async def _async_tests() -> None:
    await test_a_job_outlives_the_snippet_and_is_tested_from_the_next()
    await test_a_job_that_fails_to_start_says_so()
    await test_jobs_end_with_the_agents_run()
    await test_a_pause_stops_jobs_and_job_status_says_so()
    await test_a_pause_stops_the_jobs_of_who_waits_for_messages()
    await test_pausing_a_session_stops_them_too(Path(tempfile.mkdtemp()))
    await test_a_pause_empties_the_line_for_code_too()
    await test_the_caps_refuse()
    await test_a_job_stops_at_its_maximum_lifetime()
    await test_a_timed_out_snippet_returns_what_it_printed()
    await test_the_tools_are_registered_for_workers_only()


def main() -> int:
    asyncio.run(_async_tests())
    print("\nAll job tests passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
