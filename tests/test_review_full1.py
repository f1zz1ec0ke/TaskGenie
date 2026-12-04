"""Regression tests for the full-codebase review at 0ebb6f1 (the backend
findings; the frontend ones are checked with a browser).

Standalone: `python -m tests.test_review_full1`. No real model is used.
"""

from __future__ import annotations

import asyncio
import io
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

from aiohttp.test_utils import TestClient, TestServer
from rich.console import Console

from taskgenie import agent as agent_module
from taskgenie.agent import Agent
from taskgenie.events import Event
from taskgenie.interaction import PromptBroker
from taskgenie.org import current_org
from taskgenie.runner import RunOptions, SessionManager, SessionRunner
from taskgenie.stats import AgentSummary, RunStats, render_panel
from taskgenie.tools import work
from taskgenie.viewmodel import CHAT_CAP, ViewModel
from taskgenie.web.hub import OUT_QUEUE_MAX, Connection, WebHub
from taskgenie.web.security import parse_networks
from taskgenie.web.server import WebApp
from tests.helpers import quiet_console
from tests.test_review_rt4 import ScriptLLM, _install, reply, tc
from tests.test_sessions import _TeamLLM, _wait_for
from tests.test_web_ui import TOKEN, _sign_in, isolated


def _team() -> tuple[Agent, Agent, Agent]:
    ceo = Agent(name="CEO", role_type="ceo", system_prompt="CEO of TaskGenie")
    mgr = Agent(
        name="Eng",
        role_type="manager",
        system_prompt="You are Eng, a manager",
        parent=ceo,
        depth=1,
    )
    ceo.children.append(mgr)
    dev = Agent(
        name="Dev",
        role_type="worker",
        system_prompt="You are Dev, a worker",
        parent=mgr,
        depth=2,
    )
    mgr.children.append(dev)
    return ceo, mgr, dev


def _dangling(messages: list[dict[str, Any]]) -> list[str]:
    """Tool calls without a reply before the next assistant turn."""
    out: list[str] = []
    open_ids: list[str] = []
    for m in messages:
        if m.get("role") == "assistant":
            out += open_ids
            open_ids = [c["id"] for c in m.get("tool_calls") or []]
        elif m.get("role") == "tool" and m.get("tool_call_id") in open_ids:
            open_ids.remove(m["tool_call_id"])
    return out + open_ids


# -- one run per agent ---------------------------------------------------------------


async def test_one_agent_never_runs_twice() -> None:
    """Two assigns, or an assign and a message, to one agent in a single
    turn: one run; the second assign is refused, the message is mail."""
    seen: dict[str, Any] = {}

    def eng(n: int, messages: list) -> dict[str, Any]:
        dev = next(a for a in current_org().agents.values() if a.name == "Dev")
        if n == 0:
            return reply(
                tc("a1", "assign", agent_id=dev.id, task="Write part A"),
                tc("a2", "assign", agent_id=dev.id, task="Write part B"),
                tc("m1", "message", to=dev.id, text="Also add tests."),
            )
        if n == 1:
            seen["batch"] = [m["content"] for m in messages if m.get("role") == "tool"][
                -3:
            ]
            handle = json.loads(seen["batch"][0])["task_handle"]
            return reply(tc("w", "await_results", task_handles=[handle]))
        return reply(tc("c", "complete", report="ok"))

    def dev_turn(n: int, messages: list) -> dict[str, Any]:
        if n == 0:
            return reply(tc("d0", "list_workspace"))
        return reply(tc("d1", "complete", report="done"))

    restore = _install(ScriptLLM({"Eng": eng, "Dev": dev_turn}))
    try:
        _ceo, mgr, dev = _team()
        result = await asyncio.wait_for(mgr.run("build"), 10)
        assert result.kind == "done", result
        assign2, msg = seen["batch"][1], seen["batch"][2]
        assert "already running another task" in assign2, assign2
        assert "at their next step" in msg, msg
        user = [m["content"] for m in dev.messages if m["role"] == "user"]
        assert user[0] == "Write part A" and "Also add tests." in user[1], user
        assert len(user) == 2 and _dangling(dev.messages) == [], dev.messages
        assert dev._run_task is None or dev._run_task.done()
    finally:
        restore()
    print("[one_agent_never_runs_twice] OK")


async def test_answering_leaves_a_blocked_manager_and_its_team_alone() -> None:
    def eng(n: int, messages: list) -> dict[str, Any]:
        if "between assignments" in messages[-1]["content"]:
            return reply(
                tc("r", "complete", report="Waiting on the key; Dev is on it.")
            )
        raise AssertionError("only the answer run talks")

    restore = _install(ScriptLLM({"Eng": eng}))
    try:
        ceo, mgr, dev = _team()
        work_task = asyncio.ensure_future(asyncio.sleep(3600))
        mgr.task_assignments["h"] = work_task
        mgr.task_targets["h"] = dev.id
        mgr._set_status("blocked", reason="needs the API key")
        mgr.current_task = "Ship the API"
        dev._set_status("working")
        await ceo._tool_message(mgr.id, "Any progress?")
        await _wait_for(lambda: bool(ceo.inbox))
        assert "Dev is on it" in ceo.inbox[0]["text"]
        assert not work_task.done(), "the team's work was cancelled"
        assert mgr.status == "blocked" and mgr.current_task == "Ship the API"
        assert dev.status == "working"
        work_task.cancel()
    finally:
        restore()
    print("[answering_leaves_a_blocked_manager_and_its_team_alone] OK")


# -- tool calls ------------------------------------------------------------------------


async def test_broken_arguments_are_not_kept_in_the_history() -> None:
    """Servers parse each stored call's arguments into a dict for the chat
    template on every request: a broken string would fail them all."""

    def dev_turn(n: int, messages: list) -> dict[str, Any]:
        if n == 0:
            return reply(
                {"id": "b1", "name": "list_workspace", "arguments": '{"path": '},
                {"id": "b2", "name": "list_workspace", "arguments": "[1, 2]"},
            )
        return reply(tc("c", "complete", report="ok"))

    restore = _install(ScriptLLM({"Dev": dev_turn}))
    try:
        _ceo, _mgr, dev = _team()
        await dev.run("go")
        first = next(m for m in dev.messages if m["role"] == "assistant")
        assert [c["function"]["arguments"] for c in first["tool_calls"]] == ["{}", "{}"]
        errors = [m["content"] for m in dev.messages if m["role"] == "tool"][:2]
        assert 'You sent: {"path":' in errors[0] and "JSON object" in errors[0], errors[
            0
        ]
        assert "not list" in errors[1], errors[1]
        for m in dev.messages:  # every stored call parses to a dict
            for c in m.get("tool_calls") or []:
                assert isinstance(json.loads(c["function"]["arguments"] or "{}"), dict)
    finally:
        restore()
    print("[broken_arguments_are_not_kept_in_the_history] OK")


async def test_agents_only_run_their_own_tools() -> None:
    def ceo_turn(n: int, messages: list) -> dict[str, Any]:
        if n == 0:
            return reply(tc("x", "exec_code", language="python", code="print(1)"))
        return reply(tc("c", "complete", report="ok"))

    def dev_turn(n: int, messages: list) -> dict[str, Any]:
        if n == 0:
            return reply(
                tc("q", "ask_user", question="Red or blue?"),
                tc("h", "hire", name="X", role_type="worker", role_prompt="x"),
            )
        return reply(tc("c", "complete", report="ok"))

    restore = _install(ScriptLLM({"CEO": ceo_turn, "Dev": dev_turn}))
    try:
        ceo, _mgr, dev = _team()
        assert (await ceo.run("go")).kind == "done"
        assert "[unknown_tool] exec_code is not one of your tools" in ceo.messages[-2][
            "content"
        ] or any(
            "[unknown_tool] exec_code" in str(m.get("content")) for m in ceo.messages
        )
        result = await dev.run("go")
        assert result.kind == "done", "a worker's ask_user must not pause the run"
        replies = [str(m["content"]) for m in dev.messages if m["role"] == "tool"]
        assert any("[unknown_tool] ask_user" in r for r in replies), replies
        assert any("[unknown_tool] hire" in r for r in replies), replies
    finally:
        restore()
    print("[agents_only_run_their_own_tools] OK")


# -- names, paths, shells -----------------------------------------------------------------


def test_hired_names_never_become_paths() -> None:
    restore = _install(ScriptLLM({}))
    try:
        _ceo, mgr, _dev = _team()
        root = os.path.realpath(current_org().scratch_root)
        for name in (
            "../../escaped",
            "C:/Windows/abs",
            "/etc/x",
            "Writer: Chapter 1",
            "QA/Tester",
        ):
            out = mgr._tool_hire(name=name, role_type="worker", role_prompt="x")
            assert "agent_id" in out, out
            child = current_org().agents[out["agent_id"]]
            assert child.name == name
            scratch = os.path.realpath(child.scratch_dir)
            assert os.path.dirname(scratch) == root, (name, scratch)
            assert all(ch.isalnum() or ch in "-_" for ch in child.id), child.id
        legacy = work.scratch_for("../../old-session-id", current_org().scratch_root)
        assert os.path.dirname(os.path.realpath(legacy)) == root, legacy
    finally:
        restore()
    print("[hired_names_never_become_paths] OK")


def test_windows_shell_skips_the_wsl_launcher() -> None:
    if os.name != "nt":
        print("[windows_shell_skips_the_wsl_launcher] skipped (not Windows)")
        return
    system32 = os.path.join(
        os.environ.get("SystemRoot", r"C:\Windows"), "System32", "bash.exe"
    )
    assert work._is_wsl_launcher(system32)
    assert work._is_wsl_launcher(
        r"C:\Users\x\AppData\Local\Microsoft\WindowsApps\bash.exe"
    )
    saved_which, saved_isfile = work.shutil.which, work.os.path.isfile
    fake_git_bash = r"D:\tools\Git\bin\bash.exe"
    work.shutil.which = lambda n: {
        "bash": system32,
        "git": r"D:\tools\Git\cmd\git.exe",
    }.get(n)
    work.os.path.isfile = lambda p: p in (system32, fake_git_bash)
    try:
        assert work._find_shell() == fake_git_bash
    finally:
        work.shutil.which, work.os.path.isfile = saved_which, saved_isfile
    print("[windows_shell_skips_the_wsl_launcher] OK")


# -- terminal ------------------------------------------------------------------------------


def test_agent_text_is_not_rich_markup() -> None:
    a = AgentSummary(name="[bold]W[/]", role_type="worker", status="blocked")
    a.blocker = {"needs": "read access to [/data/input.csv]"}
    a.tool_calls["[x]"] += 1
    stats = RunStats(
        agents={"w": a},
        hires=0,
        fires=0,
        rehires=0,
        blockers_total=1,
        blockers_escalated_to_user=0,
        blockers_resolved_internally=1,
        reviews_accepted=0,
        reviews_rejected=0,
        tool_call_total=1,
        llm_calls_total=0,
        prompt_tokens_total=0,
        completion_tokens_total=0,
        questions_asked=0,
        follow_ups_total=0,
        duration_seconds=None,
        started_at=None,
        ended_at=None,
    )
    out = io.StringIO()
    Console(file=out, width=200, color_system=None).print(render_panel(stats))
    text = out.getvalue()
    assert "[/data/input.csv]" in text and "[bold]W[/]" in text, text
    print("[agent_text_is_not_rich_markup] OK")


# -- web ------------------------------------------------------------------------------------


def test_command_replies_survive_a_resync() -> None:
    conn = Connection(None)  # type: ignore[arg-type]
    conn.send({"t": "ack", "id": 1, "ok": True})
    for i in range(OUT_QUEUE_MAX + 5):
        conn.send({"t": "patch", "n": i})
    assert conn.needs_resync
    conn.send({"t": "ack", "id": 2, "ok": True})
    conn.send({"t": "patch", "n": -1})
    queued = []
    while not conn.out.empty():
        queued.append(json.loads(conn.out.get_nowait()))
    assert [m["id"] for m in queued if m["t"] == "ack"] == [1, 2], queued
    assert all(m["t"] == "ack" for m in queued), (
        "updates the snapshot replaces are dropped"
    )
    print("[command_replies_survive_a_resync] OK")


def test_chat_ids_stay_unique_past_the_cap() -> None:
    vm = ViewModel("s")
    for i in range(CHAT_CAP + 50):
        vm.apply(
            Event(
                "chat",
                "session",
                "Session",
                data={"role": "user", "text": str(i)},
                ts=1.0,
            )
        )
    ids = [e["id"] for e in vm.chat]
    assert len(ids) == len(set(ids)) == CHAT_CAP
    again = ViewModel.from_state(json.loads(json.dumps(vm.to_state())))
    again.apply(
        Event("chat", "session", "Session", data={"role": "user", "text": "x"}, ts=1.0)
    )
    assert again.chat[-1]["id"] not in ids
    print("[chat_ids_stay_unique_past_the_cap] OK")


async def test_a_message_that_wakes_an_agent_is_not_left_unread() -> None:
    from tests.helpers import BusRecorder

    def eng(n: int, messages: list) -> dict[str, Any]:
        return reply(tc("r", "complete", report="fine"))

    restore = _install(ScriptLLM({"Eng": eng}))
    rec = BusRecorder()
    try:
        ceo, mgr, _dev = _team()
        mgr.status = "done"
        await ceo._tool_message(mgr.id, "All good?")
        await _wait_for(lambda: bool(ceo.inbox))
        vm = rec.projection()
        assert vm.agents[mgr.id].inbox_pending == 0
    finally:
        rec.close()
        restore()
    print("[a_message_that_wakes_an_agent_is_not_left_unread] OK")


def test_a_message_typed_between_turns_is_the_follow_up() -> None:
    restore = _install(ScriptLLM({}))
    try:
        ceo, mgr, _dev = _team()
        ceo.post_user_message("Now add sound.")
        ceo.inbox.append(
            {
                "text": "a reply",
                "ts": 0,
                "from_id": mgr.id,
                "from_name": "Eng",
                "reply": True,
            }
        )
        runner = SessionRunner.__new__(SessionRunner)
        runner.ceo = ceo
        assert runner._take_parked_messages() == "Now add sound."
        assert [m.get("from_id") for m in ceo.inbox] == [mgr.id], "agent mail stays"
        assert runner._take_parked_messages() is None
    finally:
        restore()
    print("[a_message_typed_between_turns_is_the_follow_up] OK")


async def test_resume_reads_in_a_thread_once(tmp_path: Path) -> None:
    with isolated(tmp_path):
        llm = _TeamLLM()
        llm.release.set()
        agent_module.LLM = llm
        broker = PromptBroker()
        manager = SessionManager(
            broker=broker, console=quiet_console(), options=RunOptions(), max_sessions=2
        )
        try:
            first = manager.start_new("resume me")
            await _wait_for(lambda: broker.pending_for(first.session_id) is not None)
            broker.reply(broker.pending_for(first.session_id).id, None)
            await asyncio.wait_for(first.wait(), 5)
            a = asyncio.ensure_future(manager.resume_async(first.session_id))
            b = asyncio.ensure_future(manager.resume_async(first.session_id))
            done = await asyncio.gather(a, b, return_exceptions=True)
            ok = [d for d in done if not isinstance(d, BaseException)]
            errors = [str(d) for d in done if isinstance(d, BaseException)]
            assert len(ok) == 1 and len(errors) == 1, done
            assert "already" in errors[0], errors
            again = ok[0]
            await _wait_for(lambda: broker.pending_for(again.session_id) is not None)
            broker.reply(broker.pending_for(again.session_id).id, None)
            await asyncio.wait_for(again.wait(), 5)
        finally:
            await manager.shutdown()
    print("[resume_reads_in_a_thread_once] OK")


async def test_replay_shows_an_agent_at_the_scrub_point(tmp_path: Path) -> None:
    with isolated(tmp_path):
        llm = _TeamLLM()
        llm.release.set()
        agent_module.LLM = llm
        broker = PromptBroker()
        manager = SessionManager(
            broker=broker, console=quiet_console(), options=RunOptions(), max_sessions=1
        )
        hub = WebHub(manager, broker, mode="serve", server_info={})
        await hub.start()
        app = WebApp(hub, token=TOKEN, networks=parse_networks("private"), tls=False)
        client = TestClient(TestServer(app.app))
        await client.start_server()
        try:
            first = manager.start_new("replay me")
            await _wait_for(lambda: broker.pending_for(first.session_id) is not None)
            broker.reply(broker.pending_for(first.session_id).id, None)
            await asyncio.wait_for(first.wait(), 5)
            sid = first.session_id
            builder = next(
                a.id for a in first.org.agents.values() if a.name == "Builder"
            )
            await _sign_in(client)
            r = await client.get(f"/api/sessions/{sid}/view")
            total = (await r.json())["total"]
            # Find a point where the Builder exists but hasn't finished.
            statuses = []
            for until in range(total + 1):
                r = await client.get(
                    f"/api/agents/{builder}?session={sid}&until={until}"
                )
                if r.status == 200:
                    statuses.append((await r.json())["status"])
            assert "working" in statuses and statuses[-1] == "done", statuses
            r = await client.get(f"/api/agents/{builder}?session={sid}")
            assert (await r.json())["status"] == "done"
        finally:
            await client.close()
            await manager.shutdown()
            await hub.stop()
    print("[replay_shows_an_agent_at_the_scrub_point] OK")


async def _async_tests(root: Path) -> None:
    await test_one_agent_never_runs_twice()
    await test_answering_leaves_a_blocked_manager_and_its_team_alone()
    await test_broken_arguments_are_not_kept_in_the_history()
    await test_agents_only_run_their_own_tools()
    await test_a_message_that_wakes_an_agent_is_not_left_unread()
    for name in ("resume", "replay"):
        (root / name).mkdir()
    await test_resume_reads_in_a_thread_once(root / "resume")
    await test_replay_shows_an_agent_at_the_scrub_point(root / "replay")


def main() -> int:
    root = Path(tempfile.mkdtemp(prefix="tg-full1-"))
    asyncio.run(_async_tests(root))
    test_hired_names_never_become_paths()
    test_windows_shell_skips_the_wsl_launcher()
    test_agent_text_is_not_rich_markup()
    test_command_replies_survive_a_resync()
    test_chat_ids_stay_unique_past_the_cap()
    test_a_message_typed_between_turns_is_the_follow_up()
    print("\nAll full-review regression tests passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
