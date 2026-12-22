"""Stopping: a cancel reaches the whole team and is never swallowed, a lead
that ends or is fired takes its team with it, and a stopped session (Stop,
Ctrl+C, `docker stop`) saves what it had and lets go of everything.

Standalone: `python -m tests.test_stop`. No model is used.
"""

from __future__ import annotations

import asyncio
import json
import os
import signal
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from taskgenie import agent as agent_module
from taskgenie import narrator as narrator_module
from taskgenie import runner as runner_module
from taskgenie.agent import Agent
from taskgenie.config import CONFIG
from taskgenie.events import BUS
from taskgenie.interaction import PromptBroker
from taskgenie.org import current_org
from taskgenie.prompts import CEO_ROLE_PROMPT
from taskgenie.result import RunResult
from taskgenie.runner import (
    ActiveSession,
    RunOptions,
    SessionManager,
    cancel_tree_tasks,
    reset_team,
)
from taskgenie.session import Session
from tests.fakes import ScriptLLM, TeamLLM, reply
from tests.helpers import (
    ThreadEvent,
    auto_answer,
    forever,
    install,
    isolated,
    make_pair,
    make_team,
    never_answered,
    quiet_console,
    tc,
    wait_for,
    wait_until_settled,
)

# -- a cancel reaches everyone, once ------------------------------------------------


# Ctrl+C during await_results was swallowed.
async def test_ctrl_c_during_await_results_propagates() -> None:
    def ceo(n: int, _m: list) -> dict[str, Any]:
        if n == 0:
            return reply(
                tc("c0", "hire", name="Eng", role_type="manager", role_prompt="x")
            )
        if n == 1:
            eng = next(a for a in current_org().agents.values() if a.name == "Eng")
            return reply(tc("c1", "assign", agent_id=eng.id, task="build"))
        if n == 2:
            boss = next(a for a in current_org().agents.values() if a.name == "CEO")
            return reply(
                tc("c2", "await_results", task_handles=list(boss.task_assignments))
            )
        return reply(tc(f"c{n}", "complete", report="kept running after Ctrl+C"))

    llm = ScriptLLM({"CEO": ceo, "Eng": forever})
    restore = install(llm)
    try:
        ceo_agent = Agent(name="CEO", role_type="ceo", system_prompt=CEO_ROLE_PROMPT)

        async def session_main() -> RunResult:
            # The session's top-level task awaiting the CEO, as in the runner.
            return await asyncio.create_task(ceo_agent.run("do it"))

        main = asyncio.create_task(session_main())
        await wait_until_settled(lambda: "CEO#2" in llm.calls and "Eng#0" in llm.calls)
        main.cancel()  # what asyncio.Runner does on SIGINT
        try:
            await main
            raise AssertionError("Ctrl+C was swallowed: main task returned normally")
        except asyncio.CancelledError:
            pass
        assert "CEO#3" not in llm.calls, f"CEO kept calling the LLM: {llm.calls}"
        eng = next(a for a in current_org().agents.values() if a.name == "Eng")
        assert ceo_agent.status == "interrupted", ceo_agent.status
        assert eng.status == "interrupted", eng.status
        assert never_answered(ceo_agent.messages) == []
        assert never_answered(eng.messages) == []
        await_reply = next(
            m for m in ceo_agent.messages if m.get("tool_call_id") == "c2"
        )
        assert "[interrupted" in await_reply["content"]
        assert "assign" in await_reply["content"]
        # The snapshot taken after Ctrl+C must still serialize.
        json.dumps(
            {a.id: a.to_dict() for a in current_org().agents.values()}, default=str
        )
    finally:
        restore()
    print("[ctrl_c_during_await_results_propagates] OK")


async def test_await_results_still_reports_cancelled_child() -> None:
    restore = install(ScriptLLM({}))
    try:
        boss, kid = make_pair()
        t = asyncio.create_task(forever())
        boss.task_assignments["h"] = t
        boss.task_targets["h"] = kid.id
        await asyncio.sleep(0)
        t.cancel()
        res = await boss._tool_await_results(["h"])
        assert res == {"h": {"status": "cancelled"}}, res
    finally:
        restore()
    print("[await_results_still_reports_cancelled_child] OK")


async def test_drain_reraises_its_own_cancellation() -> None:
    """A Ctrl+C landing while an agent drains its children at a terminal
    exit must propagate (it used to be swallowed, letting the agent and,
    through `await t`, its parent carry on). The shield still lets the
    children finish unwinding."""
    restore = install(ScriptLLM({}))
    try:
        agent = Agent(name="M", role_type="manager", system_prompt="m")
        unwound = asyncio.Event()

        async def slow_to_unwind() -> None:
            try:
                await asyncio.sleep(3600)
            except asyncio.CancelledError:
                await asyncio.sleep(0.3)
                unwound.set()
                raise

        child = asyncio.create_task(slow_to_unwind())
        await asyncio.sleep(0)
        agent.task_assignments["h"] = child
        drain = asyncio.create_task(agent._drain_pending_assignments())
        await asyncio.sleep(0.05)
        drain.cancel()
        try:
            await drain
            raise AssertionError("drain swallowed its own cancellation")
        except asyncio.CancelledError:
            pass
        await asyncio.wait_for(unwound.wait(), timeout=2)
        await asyncio.gather(child, return_exceptions=True)
    finally:
        restore()
    print("[drain_reraises_its_own_cancellation] OK")


async def test_a_stuck_task_holds_nobody_up_past_the_limit() -> None:
    """The limits on waiting for cancelled tasks weren't any: they waited
    for one that took its time to end, however long."""
    restore = install(ScriptLLM({}))

    async def stuck() -> None:
        end = time.monotonic() + 3
        while (left := end - time.monotonic()) > 0:
            try:
                await asyncio.sleep(left)
            except asyncio.CancelledError:
                pass

    async def fails() -> None:
        raise RuntimeError("it broke as it ended")

    try:
        ceo, mgr, _dev = make_team()
        mgr._DRAIN_TIMEOUT_SECONDS = 0.2  # type: ignore[misc]
        for stop in (
            lambda: cancel_tree_tasks(ceo.org, 0.2),
            mgr._drain_pending_assignments,
        ):
            tasks = [asyncio.create_task(stuck()), asyncio.create_task(fails())]
            mgr.task_assignments = {f"h{i}": t for i, t in enumerate(tasks)}
            await asyncio.sleep(0)
            began = time.monotonic()
            await stop()
            took = time.monotonic() - began
            assert took < 1.5, f"a limit of 0.2 s took {took:.1f} s"
            await asyncio.gather(*tasks, return_exceptions=True)
    finally:
        restore()
    print("[a_stuck_task_holds_nobody_up_past_the_limit] OK")


# fire couldn't stop a manager; didn't cascade.
async def test_fire_stops_manager_in_await_results_and_cascades() -> None:
    def mgr(n: int, _m: list) -> dict[str, Any]:
        me = next(a for a in current_org().agents.values() if a.name == "Mgr")
        if n == 0:
            return reply(
                tc("m0", "hire", name="Wkr", role_type="worker", role_prompt="w")
            )
        if n == 1:
            wkr = next(a for a in current_org().agents.values() if a.name == "Wkr")
            return reply(tc("m1", "assign", agent_id=wkr.id, task="t"))
        if n == 2:
            return reply(
                tc("m2", "await_results", task_handles=list(me.task_assignments))
            )
        return reply(tc(f"m{n}", "list_workspace"), content="zombie turn")

    llm = ScriptLLM({"mgr": mgr, "Wkr": forever})
    restore = install(llm)
    try:
        boss = Agent(name="Boss", role_type="ceo", system_prompt="boss")
        manager = Agent(
            name="Mgr", role_type="manager", system_prompt="mgr", parent=boss, depth=1
        )
        boss.children.append(manager)
        boss.task_assignments["h"] = asyncio.create_task(manager.run("job"))
        boss.task_targets["h"] = manager.id
        await wait_until_settled(lambda: "mgr#2" in llm.calls and "Wkr#0" in llm.calls)
        calls_at_fire = len(llm.calls)

        msg = boss._tool_fire(manager.id, "no longer needed")
        assert "1 subordinate" in msg, msg
        try:
            await boss.task_assignments["h"]
            raise AssertionError("fired manager's task completed normally")
        except asyncio.CancelledError:
            pass
        await asyncio.sleep(0.05)
        assert len(llm.calls) == calls_at_fire, (
            f"zombie calls: {llm.calls[calls_at_fire:]}"
        )
        worker = next(a for a in current_org().agents.values() if a.name == "Wkr")
        assert manager.status == "fired", manager.status
        assert worker.status == "fired", worker.status
        assert never_answered(manager.messages) == []
    finally:
        restore()
    print("[fire_stops_manager_in_await_results_and_cascades] OK")


async def test_fire_cancels_workers_of_a_paused_manager() -> None:
    """A manager that returned 'blocked' leaves its workers running (pauses
    don't drain). Firing the manager must still stop them."""
    llm = ScriptLLM({"wkr": forever})
    restore = install(llm)
    try:
        boss = Agent(name="Boss", role_type="ceo", system_prompt="boss")
        manager = Agent(
            name="Mgr", role_type="manager", system_prompt="mgr", parent=boss, depth=1
        )
        worker = Agent(
            name="Wkr", role_type="worker", system_prompt="wkr", parent=manager, depth=2
        )
        boss.children.append(manager)
        manager.children.append(worker)
        wt = asyncio.create_task(worker.run("t"))
        manager.task_assignments["hw"] = wt
        manager.task_targets["hw"] = worker.id
        manager._set_status("blocked")
        await wait_until_settled(lambda: "wkr#0" in llm.calls)

        boss._tool_fire(manager.id, "re-org")
        try:
            await wt
        except asyncio.CancelledError:
            pass
        assert wt.cancelled(), "paused manager's worker kept running"
        assert worker.status == "fired", worker.status
    finally:
        restore()
    print("[fire_cancels_workers_of_a_paused_manager] OK")


async def test_reset_team_cancels_grandchild_tasks() -> None:
    llm = ScriptLLM({"wkr": forever})
    restore = install(llm)
    try:
        ceo = Agent(name="CEO", role_type="ceo", system_prompt="ceo")
        manager = Agent(
            name="Mgr", role_type="manager", system_prompt="mgr", parent=ceo, depth=1
        )
        worker = Agent(
            name="Wkr", role_type="worker", system_prompt="wkr", parent=manager, depth=2
        )
        ceo.children.append(manager)
        manager.children.append(worker)
        wt = asyncio.create_task(worker.run("t"))
        manager.task_assignments["hw"] = wt
        manager.task_targets["hw"] = worker.id
        manager._set_status("blocked")
        await wait_until_settled(lambda: "wkr#0" in llm.calls)

        session = SimpleNamespace(
            mark_reset=lambda n: None, data=SimpleNamespace(retired_tokens=0)
        )
        fired = await reset_team(session, ceo)  # type: ignore[arg-type]
        assert fired == 2, fired
        assert wt.done(), "/reset left a grandchild running"
    finally:
        restore()
    print("[reset_team_cancels_grandchild_tasks] OK")


# -- a lead that ends takes its team with it ----------------------------------------


async def test_the_ceo_finishing_stops_its_whole_team() -> None:
    def eng(n: int, messages: list) -> dict[str, Any]:
        return reply(tc("b", "report_blocker", reason="need creds", needs="a key"))

    restore = install(ScriptLLM({"Eng": eng}))
    try:
        ceo, mgr, dev = make_team()
        stuck = asyncio.ensure_future(asyncio.sleep(3600))
        mgr.task_assignments["h"] = (
            stuck  # a worker left running under a blocked manager
        )
        mgr.task_targets["h"] = dev.id
        await ceo._drain_pending_assignments()
        await asyncio.sleep(0)
        assert stuck.cancelled(), "the blocked manager's team outlived the CEO"
    finally:
        restore()
    print("[the_ceo_finishing_stops_its_whole_team] OK")


async def test_a_finishing_manager_ends_its_whole_team() -> None:
    """Only the CEO drained its subtree: a manager finishing left a blocked
    sub-manager's workers running, using slots and the workspace."""
    from taskgenie.agent import Agent
    from taskgenie.org import current_org

    org = current_org()
    org.agents.clear()
    m = Agent(name="M", role_type="manager", system_prompt="m")
    s = Agent(name="S", role_type="manager", system_prompt="s", parent=m)
    m.children = [s]
    worker_task = asyncio.ensure_future(asyncio.sleep(60))
    s.task_assignments["t1"] = worker_task  # its (blocked) worker's run
    m.parent = Agent(name="CEO", role_type="ceo", system_prompt="c")  # not the root
    await m._drain_pending_assignments()
    assert worker_task.cancelled()
    org.agents.clear()
    print("[a_finishing_manager_ends_its_whole_team] OK")


# -- a session is stopped -----------------------------------------------------------


def test_cancel_while_waiting_at_a_prompt_snapshots_and_exits_130(
    tmp_path: Path,
) -> None:
    """R75, after the web UI: Ctrl+C while the session waits for the user
    must still snapshot and exit 130. Prompts are async now (PromptBroker),
    so the cancel arrives as CancelledError inside broker.ask."""
    from taskgenie.interaction import PromptBroker
    from taskgenie.runner import RunOptions, SessionRunner

    class _AskingLLM:
        async def model_name(self) -> str:
            return "asking"

        async def chat(self, messages, tools=None, **_kwargs):
            return {
                "content": "",
                "tool_calls": [
                    {
                        "id": "q1",
                        "name": "ask_user",
                        "arguments": json.dumps({"question": "X or Y?"}),
                    }
                ],
            }

    original_llm, original_dir = agent_module.LLM, CONFIG.data_dir
    object.__setattr__(CONFIG, "data_dir", str(tmp_path))
    agent_module.LLM = _AskingLLM()  # type: ignore[assignment]
    try:
        current_org().agents.clear()
        current_org().scratch_root = current_org().workspace_root = str(tmp_path)
        session = Session.create("prompt cancel test")
        ceo = Agent(name="CEO", role_type="ceo", system_prompt=CEO_ROLE_PROMPT)
        broker = PromptBroker()
        runner = SessionRunner(
            session,
            ceo,
            broker=broker,
            console=quiet_console(),
            event_logger=None,
            options=RunOptions(),
        )

        async def scenario() -> int:
            task = asyncio.create_task(runner.run("do it"))
            for _ in range(200):
                if broker.pending is not None:
                    break
                await asyncio.sleep(0.01)
            assert broker.pending is not None and broker.pending.kind == "question"
            task.cancel()  # what asyncio.Runner does on Ctrl+C
            return await task

        rc = asyncio.run(scenario())
        assert rc == 130, rc
        assert broker.pending is None, "the prompt must close on cancel"
        reloaded = Session.load(session.session_id)
        assert reloaded.data.status == "asking", "resume must re-ask the question"
    finally:
        agent_module.LLM = original_llm
        object.__setattr__(CONFIG, "data_dir", original_dir)
    print("[cancel_while_waiting_at_a_prompt_snapshots_and_exits_130] OK")


class _AskWhileWorkingLLM:
    """CEO: hire a worker, assign it, then ask the user while the worker is
    still busy (its model call never returns until cancelled)."""

    def __init__(self) -> None:
        self.turns = 0

    async def model_name(self) -> str:
        return "ask"

    async def chat(self, messages, tools=None, **_kwargs):
        if "CEO of TaskGenie" not in messages[0]["content"]:
            await asyncio.Event().wait()  # works forever
        n = self.turns
        self.turns += 1
        results = [
            json.loads(m["content"])
            for m in messages
            if m.get("role") == "tool" and m["content"].startswith("{")
        ]
        if n == 0:
            calls = [
                tc("h", "hire", name="Builder", role_type="manager", role_prompt="b")
            ]
        elif n == 1:
            aid = next(r["agent_id"] for r in results if "agent_id" in r)
            calls = [tc("a", "assign", agent_id=aid, task="build it")]
        else:
            calls = [
                tc("q", "ask_user", question="Red or blue?", options=["red", "blue"])
            ]
        return {"content": "", "tool_calls": calls}


def _saved_status(session_id: str, name: str) -> str:
    agents = Session.load(session_id).data.agents
    return next(a["status"] for a in agents.values() if a["name"] == name)


async def test_stop_at_a_question_saves_running_subordinates_as_interrupted(
    tmp_path: Path,
) -> None:
    """Finding 1: the save used to happen before the still-running
    subordinates were cancelled, so they were saved as 'working' and a
    resumed CEO could neither re-assign nor await them."""
    for how in ("stop", "abandon"):
        with isolated(tmp_path / how):
            agent_module.LLM = _AskWhileWorkingLLM()
            broker = PromptBroker()
            if how == "abandon":
                auto_answer(broker, [None])
            manager = SessionManager(
                broker=broker, console=quiet_console(), options=RunOptions()
            )
            started = manager.start_new("ask while working")
            try:
                if how == "stop":
                    await wait_for(
                        lambda b=broker: (
                            b.pending is not None and b.pending.kind == "question"
                        )
                    )
                    code = await manager.shutdown()
                    assert code == 130, code
                else:
                    code = await asyncio.wait_for(started.wait(), 5)
                    assert code == 2, code
            finally:
                await manager.shutdown()
            sid = manager.latest.session_id
            assert _saved_status(sid, "Builder") == "interrupted", how
    print("[stop_at_a_question_saves_running_subordinates_as_interrupted] OK")


async def test_actions_at_the_last_prompt_are_saved(tmp_path: Path) -> None:
    """Firing someone at the final follow-up prompt happens after the turn's
    own save; ending the session must still persist it."""

    class _QuickTeamLLM:
        def __init__(self) -> None:
            self.turns: dict[str, int] = {}

        async def model_name(self) -> str:
            return "quick"

        async def chat(self, messages, tools=None, **_kwargs):
            who = "CEO" if "CEO of TaskGenie" in messages[0]["content"] else "W"
            n = self.turns.get(who, 0)
            self.turns[who] = n + 1
            results = [
                json.loads(m["content"])
                for m in messages
                if m.get("role") == "tool" and m["content"].startswith("{")
            ]
            if who == "W":
                calls = [tc("d", "complete", report="done")]
            elif n == 0:
                calls = [
                    tc(
                        "h",
                        "hire",
                        name="Builder",
                        role_type="manager",
                        role_prompt="b",
                    )
                ]
            elif n == 1:
                aid = next(r["agent_id"] for r in results if "agent_id" in r)
                calls = [tc("a", "assign", agent_id=aid, task="x")]
            elif n == 2:
                handle = next(r["task_handle"] for r in results if "task_handle" in r)
                calls = [tc("w", "await_results", task_handles=[handle])]
            else:
                calls = [tc("c", "complete", report="all done")]
            return {"content": "", "tool_calls": calls}

    with isolated(tmp_path):
        agent_module.LLM = _QuickTeamLLM()
        broker = PromptBroker()
        manager = SessionManager(
            broker=broker, console=quiet_console(), options=RunOptions()
        )
        started = manager.start_new("quick team")
        try:
            await wait_for(
                lambda: broker.pending is not None and broker.pending.kind == "followup"
            )
            org = manager.latest.org
            builder = next(a for a in org.agents.values() if a.name == "Builder")
            builder.fire_by_user("not needed any more")
            broker.reply(broker.pending.id, None)  # end the session
            assert await asyncio.wait_for(started.wait(), 5) == 0
        finally:
            await manager.shutdown()
        assert _saved_status(manager.latest.session_id, "Builder") == "fired"
    print("[actions_at_the_last_prompt_are_saved] OK")


async def test_a_session_crash_is_reported_and_shutdown_survives(
    tmp_path: Path,
) -> None:
    """Finding 4: an exception escaping the runner used to kill the session
    task silently (the UI stayed on 'running') and made shutdown() raise."""
    saved_run = runner_module.SessionRunner.run

    async def broken_run(self, message=None, plan=None):
        raise PermissionError("state.json is locked")

    runner_module.SessionRunner.run = broken_run  # type: ignore[method-assign]
    queue = BUS.subscribe()
    try:
        with isolated(tmp_path):
            manager = SessionManager(
                broker=None, console=quiet_console(), options=RunOptions(headless=True)
            )
            started = manager.start_new("doomed")
            assert await asyncio.wait_for(started.wait(), 5) == 1
            assert await manager.shutdown() == 1, "no re-raise from a finished session"
            events = []
            while not queue.empty():
                events.append(queue.get_nowait())
            ended = [
                e
                for e in events
                if e.kind == "session" and e.data.get("phase") == "ended"
            ]
            assert ended and ended[-1].data["outcome"] == "crashed", events
            assert any(
                e.kind == "session" and "PermissionError" in e.data.get("notice", "")
                for e in events
            )
    finally:
        runner_module.SessionRunner.run = saved_run  # type: ignore[method-assign]
        BUS.unsubscribe(queue)
    print("[a_session_crash_is_reported_and_shutdown_survives] OK")


async def test_a_stop_during_the_closing_narration_still_cleans_up(
    tmp_path: Path,
) -> None:
    """A Stop while the closing narration waited on the model cancelled the
    rest of the session's cleanup: its run lock stayed held (resuming it
    failed until a restart) and listeners never heard it ended."""

    class _CEO:
        async def model_name(self) -> str:
            return "m"

        async def chat(self, messages: list, tools: Any = None, **_kwargs: Any) -> Any:
            return reply(tc("c", "complete", report="done"))

    calls: list[int] = []

    class _Hangs:
        async def chat(self, messages: list, **_kwargs: Any) -> Any:
            calls.append(1)
            await asyncio.sleep(3600)

    ended = ThreadEvent()
    with isolated(tmp_path, narrator=True):
        agent_module.LLM = _CEO()  # type: ignore[assignment]
        saved = narrator_module.LLM
        narrator_module.LLM = _Hangs()  # type: ignore[assignment]
        broker = PromptBroker()
        answered = auto_answer(broker, [None])  # end it at the follow-up
        manager = SessionManager(
            broker=broker, console=quiet_console(), options=RunOptions()
        )
        manager.add_listener(lambda event, _active: event == "ended" and ended.set())
        try:
            active = manager.start_new("say hi")
            await wait_for(lambda: answered and calls)
            await asyncio.sleep(0.5)  # into the closing narration, waiting on the model
            active.cancel()
            active.cancel()  # a second click
            await asyncio.wait_for(active.wait(), 15)
            await asyncio.wait_for(ended.wait(), 5)
            again = Session.load(active.session_id)
            again.acquire_run_lock()  # the lock went with the session
            again.release_run_lock()
        finally:
            narrator_module.LLM = saved
            await manager.shutdown()
    print("[a_stop_during_the_closing_narration_still_cleans_up] OK")


def test_a_second_stop_is_one() -> None:
    sent: list[Any] = []
    active = ActiveSession(session=SimpleNamespace(session_id="s"))  # type: ignore[arg-type]
    active.task = SimpleNamespace(cancel=lambda: None)  # type: ignore[assignment]
    active.loop = SimpleNamespace(call_soon_threadsafe=sent.append)  # type: ignore[assignment]
    active.cancel()
    active.cancel()
    assert len(sent) == 1, "a second Stop would cut the cleanup short"
    print("[a_second_stop_is_one] OK")


async def test_shutdown_stops_every_session_at_once() -> None:
    from taskgenie.runner import SessionManager

    manager = SessionManager(broker=None, console=quiet_console())
    cancelled: dict[str, float] = {}
    started = time.monotonic()

    def fake(sid: str) -> Any:
        done = asyncio.Event()

        def cancel() -> None:
            cancelled[sid] = time.monotonic() - started
            asyncio.get_running_loop().call_later(0.5, done.set)

        async def wait() -> int:
            await done.wait()
            return 130

        return SimpleNamespace(running=True, cancel=cancel, wait=wait, session_id=sid)

    for sid in ("a", "b", "c"):
        manager.sessions[sid] = fake(sid)  # type: ignore[assignment]
    await manager.shutdown()
    assert max(cancelled.values()) < 0.3, cancelled  # (one at a time: 0, 0.5, 1.0)
    print("[shutdown_stops_every_session_at_once] OK")


def test_serve_says_143_on_docker_stop(tmp_path: Path) -> None:
    import socket
    import subprocess

    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]

    env = {
        **os.environ,
        "TASKGENIE_DATA_DIR": str(tmp_path / "data"),
        "TASKGENIE_NARRATOR": "false",
    }
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "taskgenie",
            "--serve",
            "--no-browser",
            "--port",
            str(port),
        ],
        env=env,
        cwd=str(Path(__file__).resolve().parent.parent),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    time.sleep(4)
    proc.send_signal(signal.SIGTERM)
    assert proc.wait(60) == 143, proc.returncode
    print("[serve_says_143_on_docker_stop] OK")


async def test_a_finished_session_lets_go_of_its_agents(tmp_path: Path) -> None:
    """A finished session kept every agent's history in memory (and a Resume
    of it loaded a second copy beside)."""
    from taskgenie.interaction import PromptBroker
    from taskgenie.runner import RunOptions, SessionManager

    saved_narrator = CONFIG.narrator
    object.__setattr__(CONFIG, "narrator", False)
    saved_llm = agent_module.LLM
    with isolated(tmp_path):
        llm = TeamLLM()
        llm.release.set()
        agent_module.LLM = llm  # type: ignore[assignment]
        broker = PromptBroker()
        manager = SessionManager(
            broker=broker, console=quiet_console(), options=RunOptions()
        )
        try:
            active = manager.start_new("let go")
            await wait_for(lambda: broker.pending_for(active.session_id) is not None)
            broker.reply(broker.pending_for(active.session_id).id, None)  # type: ignore[union-attr]
            await asyncio.wait_for(active.wait(), 5)
            await asyncio.sleep(0.2)
            assert active.org is None and active.ceo is None
            assert active.session.data.agents == {}
            try:
                active.session.save()
                raise AssertionError("saved a released session")
            except RuntimeError:
                pass
            again = await manager.resume_async(active.session_id)
            await wait_for(lambda: broker.pending_for(again.session_id) is not None)
            broker.reply(broker.pending_for(again.session_id).id, None)  # type: ignore[union-attr]
            await asyncio.wait_for(again.wait(), 5)
        finally:
            await manager.shutdown()
            agent_module.LLM = saved_llm
            object.__setattr__(CONFIG, "narrator", saved_narrator)
    print("[a_finished_session_lets_go_of_its_agents] OK")


async def _async_tests(root: Path) -> None:
    await test_ctrl_c_during_await_results_propagates()
    await test_await_results_still_reports_cancelled_child()
    await test_drain_reraises_its_own_cancellation()
    await test_a_stuck_task_holds_nobody_up_past_the_limit()
    await test_fire_stops_manager_in_await_results_and_cascades()
    await test_fire_cancels_workers_of_a_paused_manager()
    await test_reset_team_cancels_grandchild_tasks()
    await test_the_ceo_finishing_stops_its_whole_team()
    await test_a_finishing_manager_ends_its_whole_team()
    await test_stop_at_a_question_saves_running_subordinates_as_interrupted(
        root / "stop-at-a"
    )
    await test_actions_at_the_last_prompt_are_saved(root / "last")
    await test_a_session_crash_is_reported_and_shutdown_survives(root / "crash")
    await test_a_stop_during_the_closing_narration_still_cleans_up(root / "stop")
    await test_shutdown_stops_every_session_at_once()
    await test_a_finished_session_lets_go_of_its_agents(root / "letgo")


def main() -> int:
    root = Path(tempfile.mkdtemp(prefix="tg-stop-"))
    for name in (
        "cancel-while-waiting",
        "stop-at-a",
        "last",
        "crash",
        "stop",
        "serve",
        "letgo",
    ):
        (root / name).mkdir()
    asyncio.run(_async_tests(root))
    test_cancel_while_waiting_at_a_prompt_snapshots_and_exits_130(
        root / "cancel-while-waiting"
    )
    test_a_second_stop_is_one()
    test_serve_says_143_on_docker_stop(root / "serve")
    print("All stop tests passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
