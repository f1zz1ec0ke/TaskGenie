"""Review of the web UI round (v2 round 1): session lifecycle, keeping
several browsers in sync, the event log, auth cookie, project names.

Standalone: `python -m tests.test_review_web1`. No real model is used.
"""

from __future__ import annotations

import asyncio
import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from taskgenie import agent as agent_module
from taskgenie import runner as runner_module
from taskgenie.agent import Agent, seal_unanswered_tool_calls
from taskgenie.event_logger import JSONLEventLogger, read_events
from taskgenie.events import BUS, Event
from taskgenie.interaction import PromptBroker
from taskgenie.org import current_org
from taskgenie.runner import RunOptions, SessionManager
from taskgenie.session import Session
from taskgenie.viewmodel import ViewModel
from taskgenie.web.hub import WebHub
from taskgenie.web.security import cookie_name
from tests.helpers import auto_answer, quiet_console
from tests.test_web_ui import (
    TOKEN,
    _FakeManager,
    _origin,
    _sign_in,
    _tc,
    isolated,
    web_client,
)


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
                _tc("h", "hire", name="Builder", role_type="worker", role_prompt="b")
            ]
        elif n == 1:
            aid = next(r["agent_id"] for r in results if "agent_id" in r)
            calls = [_tc("a", "assign", agent_id=aid, task="build it")]
        else:
            calls = [
                _tc("q", "ask_user", question="Red or blue?", options=["red", "blue"])
            ]
        return {"content": "", "tool_calls": calls}


async def _wait_for(predicate, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() > deadline:
            raise AssertionError("timed out waiting")
        await asyncio.sleep(0.02)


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
                    await _wait_for(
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
                calls = [_tc("d", "complete", report="done")]
            elif n == 0:
                calls = [
                    _tc(
                        "h", "hire", name="Builder", role_type="worker", role_prompt="b"
                    )
                ]
            elif n == 1:
                aid = next(r["agent_id"] for r in results if "agent_id" in r)
                calls = [_tc("a", "assign", agent_id=aid, task="x")]
            elif n == 2:
                handle = next(r["task_handle"] for r in results if "task_handle" in r)
                calls = [_tc("w", "await_results", task_handles=[handle])]
            else:
                calls = [_tc("c", "complete", report="all done")]
            return {"content": "", "tool_calls": calls}

    with isolated(tmp_path):
        agent_module.LLM = _QuickTeamLLM()
        broker = PromptBroker()
        manager = SessionManager(
            broker=broker, console=quiet_console(), options=RunOptions()
        )
        started = manager.start_new("quick team")
        try:
            await _wait_for(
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


def test_a_saved_working_agent_loads_as_interrupted_and_sealed(tmp_path: Path) -> None:
    """A state.json written mid-turn (the process died) must not resume an
    agent as 'working' or with tool calls that never got a reply."""
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": "s"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "a",
                    "type": "function",
                    "function": {"name": "read_workspace", "arguments": "{}"},
                },
                {
                    "id": "b",
                    "type": "function",
                    "function": {"name": "await_results", "arguments": "{}"},
                },
            ],
        },
        {"role": "tool", "tool_call_id": "a", "content": "ok"},
    ]
    assert seal_unanswered_tool_calls(messages) == 1
    assert [m.get("tool_call_id") for m in messages[2:]] == ["a", "b"]
    assert "no longer live" in messages[3]["content"]
    assert seal_unanswered_tool_calls(messages) == 0, "idempotent"

    with isolated(tmp_path):
        worker = Agent(name="W", role_type="worker", system_prompt="w")
        worker.messages.append(
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "x",
                        "type": "function",
                        "function": {"name": "exec", "arguments": "{}"},
                    }
                ],
            }
        )
        saved = worker.to_dict()
        saved["status"] = "working"
        Agent.bulk_load({saved["id"]: saved})
        loaded = current_org().agents[saved["id"]]
        assert loaded.status == "interrupted"
        assert (
            loaded.messages[-1]
            == {
                "role": "tool",
                "tool_call_id": "x",
                "content": loaded.messages[-1]["content"],
            }
            and "interrupted" in loaded.messages[-1]["content"]
        )
    print("[a_saved_working_agent_loads_as_interrupted_and_sealed] OK")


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


async def _messages_for(ws, seconds: float) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    deadline = time.monotonic() + seconds
    while (left := deadline - time.monotonic()) > 0:
        try:
            out.append(await ws.receive_json(timeout=left))
        except TimeoutError:
            break
    return out


async def test_a_new_browser_does_not_swallow_updates_for_the_others(
    tmp_path: Path,
) -> None:
    """Finding 2: connecting threw away every change queued since the last
    flush, so browsers already connected never saw them."""
    with isolated(tmp_path):
        manager = _FakeManager()
        manager.add_running("s1")
        async with web_client(manager) as (client, hub, _broker):
            vm = hub.open_view("s1", {"session_id": "s1", "task": "t"})
            await _sign_in(client)
            headers = {"Origin": _origin(client)}
            first = await client.ws_connect("/ws", headers=headers)
            assert (await first.receive_json(timeout=5))["t"] == "snapshot"
            vm.apply(Event("spawn", "w", "W", data={"role_type": "worker", "depth": 1}))
            second = await client.ws_connect("/ws", headers=headers)
            snap = await second.receive_json(timeout=5)
            assert "w" in snap["session"]["agents"]
            seen = await _messages_for(first, 0.5)
            assert any(
                m["t"] == "patch" and any(a["id"] == "w" for a in m["agents"])
                for m in seen
            ), seen
            await first.close()
            await second.close()
    print("[a_new_browser_does_not_swallow_updates_for_the_others] OK")


async def test_watching_an_agent_does_not_duplicate_its_activity(
    tmp_path: Path,
) -> None:
    """Finding 7: the detail sent on `watch` already held unflushed
    activity, and the next patch repeated it."""
    with isolated(tmp_path):
        manager = _FakeManager()
        manager.add_running("s1")
        async with web_client(manager) as (client, hub, _broker):
            vm = hub.open_view("s1", {"session_id": "s1", "task": "t"})
            vm.apply(Event("spawn", "w", "W", data={"role_type": "worker", "depth": 1}))
            await _sign_in(client)
            ws = await client.ws_connect("/ws", headers={"Origin": _origin(client)})
            await ws.receive_json(timeout=5)
            await _messages_for(ws, 0.3)
            vm.apply(
                Event(
                    "tool_call",
                    "w",
                    "W",
                    data={"tool": "read_workspace", "args": {"path": "a"}},
                )
            )
            await ws.send_json({"t": "watch", "agent_id": "w"})
            seen = await _messages_for(ws, 0.5)
            entries = [
                e
                for m in seen
                for e in (
                    m["agent"]["activity"]
                    if m["t"] == "agent_detail"
                    else m.get("activity", [])
                    if m["t"] == "patch"
                    else []
                )
                if e.get("tool") == "read_workspace" or "read_workspace" in str(e)
            ]
            assert len(entries) == 1, entries
            await ws.close()
    print("[watching_an_agent_does_not_duplicate_its_activity] OK")


def test_view_model_restart_clears_replayed_pauses_and_report_patches() -> None:
    """Finding 3: a pause replayed from an earlier process showed a Resume
    button that did nothing. Finding 10: every patch carried the report."""
    vm = ViewModel("s1")
    vm.apply(Event("spawn", "w", "W", data={"role_type": "worker", "depth": 1}))
    vm.apply(Event("control", "w", "W", data={"action": "pause"}))
    assert vm.agents["w"].paused
    vm.take_changes()
    vm.restarted()
    assert not vm.agents["w"].paused
    assert vm.take_changes()["agents"][0]["paused"] is False

    vm.apply(Event("report", "session", "Session", data={"report": "# R", "ts": 1}))
    with_report = vm.take_changes()["session"]
    assert with_report["report"]["report"] == "# R" and "story" not in with_report
    vm.apply(Event("state", "w", "W", data={"status": "working"}))
    later = vm.take_changes()["session"]
    assert "report" not in later and "story" not in later, later.keys()
    assert vm.snapshot()["report"]["report"] == "# R", "a snapshot has everything"
    print("[view_model_restart_clears_replayed_pauses_and_report_patches] OK")


async def test_reports_are_logged_whole(tmp_path: Path) -> None:
    """Finding 6: the 16 KB per-field cap cut long reports in the log that
    replays and resumed sessions show them from."""
    logger = JSONLEventLogger(tmp_path / "events.jsonl", session_id=None)
    logger.start()
    report = "r" * 40_000
    BUS.publish(Event("report", "session", "Session", data={"report": report}))
    BUS.publish(
        Event(
            "tool_call",
            "w",
            "W",
            data={"tool": "write_workspace", "args": {"content": "c" * 40_000}},
        )
    )
    await logger.drain()
    await logger.stop()
    rows = read_events(tmp_path / "events.jsonl")
    by_kind = {r["kind"]: r for r in rows}
    assert by_kind["report"]["data"]["report"] == report
    assert "truncated for log" in by_kind["tool_call"]["data"]["args"]["content"]
    print("[reports_are_logged_whole] OK")


def test_cookie_names_and_project_names(tmp_path: Path) -> None:
    """Finding 5: servers with different tokens share no cookie. Finding 9:
    a project name can't point outside the projects folder."""
    assert cookie_name("a") != cookie_name("b")
    assert cookie_name(TOKEN).startswith(
        "taskgenie_auth_"
    ) and TOKEN not in cookie_name(TOKEN)
    with isolated(tmp_path):
        for bad in (
            "../outside",
            "..",
            "a/b",
            "a\\b",
            "C:evil",
            "C:/evil",
            "/abs",
            " ",
        ):
            try:
                Session.create("t", project=bad)
            except ValueError:
                continue
            raise AssertionError(f"project {bad!r} should be refused")
        session = Session.create("t", project="my-game")
        assert session.project_dir.name == "my-game"
    print("[cookie_names_and_project_names] OK")


async def test_web_start_session_refuses_a_bad_project(tmp_path: Path) -> None:
    with isolated(tmp_path):
        manager = SessionManager(broker=PromptBroker(), console=quiet_console())
        hub = WebHub(manager, PromptBroker(), mode="serve", server_info={})
        try:
            await hub.handle(
                None, {"t": "start_session", "task": "x", "project": "../../x"}
            )  # type: ignore[arg-type]
            raise AssertionError("a project outside TaskGenie/ must be refused")
        except Exception as e:  # noqa: BLE001
            assert "plain folder name" in str(e), e
        assert not manager.busy
    print("[web_start_session_refuses_a_bad_project] OK")


async def _async_tests(root: Path) -> None:
    for name in ("stop", "last", "crash", "sync", "watch", "log", "proj"):
        (root / name).mkdir()
    await test_stop_at_a_question_saves_running_subordinates_as_interrupted(
        root / "stop"
    )
    await test_actions_at_the_last_prompt_are_saved(root / "last")
    await test_a_session_crash_is_reported_and_shutdown_survives(root / "crash")
    await test_a_new_browser_does_not_swallow_updates_for_the_others(root / "sync")
    await test_watching_an_agent_does_not_duplicate_its_activity(root / "watch")
    await test_reports_are_logged_whole(root / "log")
    await test_web_start_session_refuses_a_bad_project(root / "proj")


def main() -> int:
    root = Path(tempfile.mkdtemp(prefix="tg-web1-"))
    asyncio.run(_async_tests(root))
    for name in ("load", "names"):
        (root / name).mkdir()
    test_a_saved_working_agent_loads_as_interrupted_and_sealed(root / "load")
    test_view_model_restart_clears_replayed_pauses_and_report_patches()
    test_cookie_names_and_project_names(root / "names")
    print("\nAll web review (round 1) tests passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
