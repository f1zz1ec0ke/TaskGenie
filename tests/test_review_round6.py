"""Regression tests for the sixth review round: the session lifecycle, the
model client, agents' waits and refusals, the web view, files.
(The runner itself: tests/test_runner_container.py.)

Run: python -m tests.test_review_round6
"""

from __future__ import annotations

import asyncio
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import taskgenie.agent as agent_module
from taskgenie.config import CONFIG
from taskgenie.session import Session
from tests.test_web_ui import isolated

# -- sessions ---------------------------------------------------------------------


async def test_a_cancelled_resume_gives_its_lock_back(tmp_path: Path) -> None:
    """A resume cancelled while its files loaded (the tab closed) left the
    thread to take the session's lock -- and nobody to give it back: every
    later resume said "running in another TaskGenie process"."""
    from taskgenie.interaction import PromptBroker
    from taskgenie.runner import RunOptions, SessionManager
    from tests.helpers import quiet_console
    from tests.test_review_full1 import _TeamLLM, _wait_for

    saved_narrator = CONFIG.narrator
    object.__setattr__(CONFIG, "narrator", False)
    saved_llm = agent_module.LLM
    with isolated(tmp_path):
        llm = _TeamLLM()
        llm.release.set()
        agent_module.LLM = llm  # type: ignore[assignment]
        broker = PromptBroker()
        manager = SessionManager(
            broker=broker, console=quiet_console(), options=RunOptions(), max_sessions=2
        )
        real = Session.lock_and_load
        try:
            first = manager.start_new("resume me")
            await _wait_for(lambda: broker.pending_for(first.session_id) is not None)
            broker.reply(broker.pending_for(first.session_id).id, None)  # type: ignore[union-attr]
            await asyncio.wait_for(first.wait(), 5)
            sid = first.session_id

            def slow(session_id: str) -> Session:
                s = real(session_id)
                time.sleep(0.5)  # (a big session: seconds)
                return s

            Session.lock_and_load = staticmethod(slow)  # type: ignore[method-assign]
            task = asyncio.ensure_future(manager.resume_async(sid))
            await asyncio.sleep(0.1)
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            await asyncio.sleep(1.0)  # (the thread finishes)
            Session.lock_and_load = staticmethod(real)  # type: ignore[method-assign]
            assert not Session.run_lock_held(CONFIG.sessions_dir / sid), "lock kept"
            again = await manager.resume_async(sid)
            await _wait_for(lambda: broker.pending_for(sid) is not None)
            broker.reply(broker.pending_for(sid).id, None)  # type: ignore[union-attr]
            await asyncio.wait_for(again.wait(), 5)
        finally:
            Session.lock_and_load = staticmethod(real)  # type: ignore[method-assign]
            await manager.shutdown()
            agent_module.LLM = saved_llm
            object.__setattr__(CONFIG, "narrator", saved_narrator)
    print("[a_cancelled_resume_gives_its_lock_back] OK")


async def test_a_stop_during_the_answers_save_keeps_it(tmp_path: Path) -> None:
    """The user's answer was saved first and its turn staged later: a Stop
    landing during that save resumed with neither -- a generic "you were
    interrupted", the answer to be typed again."""
    import os

    from taskgenie.agent import Agent
    from taskgenie.interaction import PromptBroker
    from taskgenie.org import current_org
    from taskgenie.prompts import CEO_ROLE_PROMPT
    from taskgenie.runner import RunOptions, SessionRunner, plan_resume
    from taskgenie.session import PROJECTS_ROOT_ENV
    from tests.helpers import auto_answer, quiet_console
    from tests.test_loop import ScriptedLLM, tc

    class AskThenDone(ScriptedLLM):
        def _respond(self, who: Any, turn: int, messages: Any) -> Any:
            if turn == 0:
                return {
                    "content": "",
                    "tool_calls": [
                        tc(
                            "q1",
                            "ask_user",
                            question="Which colour?",
                            options=["RED", "BLUE"],
                            context="",
                        )
                    ],
                }
            return {"content": "", "tool_calls": [tc("c1", "complete", report="done")]}

    saved = {
        k: getattr(CONFIG, k) for k in ("data_dir", "narrator", "autosave_seconds")
    }
    saved_llm = agent_module.LLM
    saved_env = os.environ.get(PROJECTS_ROOT_ENV)
    real = Session.save_async
    try:
        object.__setattr__(CONFIG, "data_dir", str(tmp_path / "data"))
        object.__setattr__(CONFIG, "narrator", False)
        object.__setattr__(CONFIG, "autosave_seconds", 0.0)
        os.environ[PROJECTS_ROOT_ENV] = str(tmp_path / "projects")
        current_org().agents.clear()
        session = Session.create("answer lost")
        current_org().scratch_root = str(session.scratch_root)
        current_org().workspace_root = str(session.project_dir)
        agent_module.LLM = AskThenDone()  # type: ignore[assignment]
        ceo = Agent(name="CEO", role_type="ceo", system_prompt=CEO_ROLE_PROMPT)
        broker = PromptBroker()
        auto_answer(broker, ["BLUE-ANSWER"])
        fired: list[int] = []

        async def save_async(self: Session, stage: Any = None) -> Any:
            if (
                self.data.history
                and self.data.history[-1]["kind"] == "answer"
                and not fired
            ):
                fired.append(1)
                asyncio.current_task().cancel()  # type: ignore[union-attr]  # (the Stop)
            return await real(self, stage)

        Session.save_async = save_async  # type: ignore[method-assign]
        runner = SessionRunner(
            session,
            ceo,
            broker=broker,
            console=quiet_console(),
            event_logger=None,
            options=RunOptions(),
        )
        await runner.run(session.data.task)
        Session.save_async = real  # type: ignore[method-assign]
        assert fired, "the Stop never landed"
        plan = plan_resume(Session.load(session.session_id))
        assert plan.kind == "replay" and "BLUE-ANSWER" in str(plan.data), plan
    finally:
        Session.save_async = real  # type: ignore[method-assign]
        agent_module.LLM = saved_llm
        for k, v in saved.items():
            object.__setattr__(CONFIG, k, v)
        if saved_env is None:
            os.environ.pop(PROJECTS_ROOT_ENV, None)
        else:
            os.environ[PROJECTS_ROOT_ENV] = saved_env
    print("[a_stop_during_the_answers_save_keeps_it] OK")


def test_old_scratch_moves_whole_or_not_at_all(tmp_path: Path) -> None:
    """A copy cut short (a full disk) was taken for a finished one next
    time -- "already there" -- and the original deleted: a 3 MB file ended
    up 1 MB. Links (node_modules/.bin) were dropped, then deleted with it."""
    import os

    from taskgenie import session as session_module

    old = tmp_path / "old"
    (old / "node_modules" / ".bin").mkdir(parents=True)
    big = os.urandom(3 * 1024 * 1024)
    (old / "data.bin").write_bytes(big)
    (old / "node_modules" / "tool.js").write_text("x")
    os.symlink("../tool.js", old / "node_modules" / ".bin" / "tool")
    new = CONFIG.work_dir / f"move-{tmp_path.name}"
    real_fsync = os.fsync
    calls = {"n": 0}

    def full_disk(fd: int) -> None:
        calls["n"] += 1
        if calls["n"] == 1:
            raise OSError(28, "No space left on device")
        real_fsync(fd)

    session_module.os.fsync = full_disk  # type: ignore[attr-defined]
    try:
        session_module._move_tree(old, new)
    finally:
        session_module.os.fsync = real_fsync  # type: ignore[attr-defined]
    assert old.exists(), "the original went after a failed copy"
    assert not [f for f in os.listdir(new) if "moving" in f], os.listdir(new)
    session_module._move_tree(old, new)  # again, with room
    assert not old.exists()
    assert (new / "data.bin").read_bytes() == big, "a partial copy was kept"
    link = new / "node_modules" / ".bin" / "tool"
    assert link.is_symlink() and os.readlink(link) == "../tool.js"
    print("[old_scratch_moves_whole_or_not_at_all] OK")


def test_session_folders_and_their_list(tmp_path: Path) -> None:
    """A copied folder saved into the original (its saves went by the id
    inside); one malformed state.json hid every session from --list; a
    delete between a lock check and the rmtree deleted a resuming one."""
    import shutil

    from taskgenie.session import delete_session_folder

    with isolated(tmp_path):
        first = Session.create("copied")
        first.save()
        copy = CONFIG.sessions_dir / f"{first.session_id}-copy"
        shutil.copytree(first.root_dir, copy)
        loaded = Session.load(copy.name)
        assert loaded.session_id == copy.name and loaded.root_dir == copy
        (CONFIG.sessions_dir / "broken").mkdir()
        (CONFIG.sessions_dir / "broken" / "state.json").write_bytes(b"\xff\xfe[")
        (CONFIG.sessions_dir / "listy").mkdir()
        (CONFIG.sessions_dir / "listy" / "state.json").write_text("[1, 2]")
        ids = sorted(r["session_id"] for r in Session.list_all())
        assert ids == sorted([first.session_id, copy.name]), ids
        held = Session.lock_and_load(first.session_id)
        try:
            try:
                delete_session_folder(first.root_dir)
                raise AssertionError("deleted a running session")
            except RuntimeError:
                pass
        finally:
            held.release_run_lock()
        (first.root_dir / ".state-abc.tmp").write_text("left by a kill")
        Session.lock_and_load(first.session_id).release_run_lock()
        assert not (first.root_dir / ".state-abc.tmp").exists(), "temp file kept"
        delete_session_folder(first.root_dir)
        assert not first.root_dir.exists()
    print("[session_folders_and_their_list] OK")


async def test_a_session_that_fails_to_start_says_so(tmp_path: Path) -> None:
    """A resume whose project folder couldn't be made published its crash
    untagged (before the session's id was set), so the web UI dropped it
    and showed nothing."""
    import shutil

    from taskgenie.interaction import PromptBroker
    from taskgenie.runner import RunOptions, SessionManager
    from tests.helpers import BusRecorder, quiet_console
    from tests.test_review_full1 import _TeamLLM, _wait_for

    saved_narrator = CONFIG.narrator
    object.__setattr__(CONFIG, "narrator", False)
    saved_llm = agent_module.LLM
    with isolated(tmp_path):
        llm = _TeamLLM()
        llm.release.set()
        agent_module.LLM = llm  # type: ignore[assignment]
        broker = PromptBroker()
        manager = SessionManager(
            broker=broker, console=quiet_console(), options=RunOptions(), max_sessions=2
        )
        heard: list[str] = []
        manager.add_listener(lambda event, active: heard.append(event))
        try:
            first = manager.start_new("then break its folder")
            await _wait_for(lambda: broker.pending_for(first.session_id) is not None)
            broker.reply(broker.pending_for(first.session_id).id, None)  # type: ignore[union-attr]
            await asyncio.wait_for(first.wait(), 5)
            sid = first.session_id
            project = first.session.project_dir
            shutil.rmtree(project)
            project.write_text("a file where the folder goes")
            heard.clear()
            recorder = BusRecorder()
            again = await manager.resume_async(sid)
            await asyncio.wait_for(again.wait(), 5)
            await asyncio.sleep(0.2)
            crashed = [
                e
                for e in recorder.events()
                if e.kind == "session" and (e.data or {}).get("outcome") == "crashed"
            ]
            recorder.close()
            assert crashed and crashed[0].session_id == sid, crashed
            assert heard[:1] == ["starting"] and heard[-1] == "ended", heard
        finally:
            await manager.shutdown()
            agent_module.LLM = saved_llm
            object.__setattr__(CONFIG, "narrator", saved_narrator)
    print("[a_session_that_fails_to_start_says_so] OK")


# -- agents ------------------------------------------------------------------------


async def test_only_a_real_hold_wakes_the_manager() -> None:
    """await_results returned for any wait for messages: a worker polling
    with 1 s waits woke its lead 6 times in 5 s (a model turn each), and a
    lead waiting for its own worker's answer was reported "holding for your
    go-ahead". Now: a wait of _HOLD_SECONDS, with nobody it waits on still
    working."""
    from tests.test_review_full1 import _team

    saved = agent_module._HOLD_SECONDS
    agent_module._HOLD_SECONDS = 0.3
    try:
        ceo, mgr, dev = _team()
        loop = asyncio.get_running_loop()
        task: asyncio.Future[Any] = loop.create_future()
        ceo.task_assignments["t-mgr"] = task  # type: ignore[assignment]
        ceo.task_targets["t-mgr"] = mgr.id

        # The manager waits for its busy worker's answer: not holding.
        dev_busy: asyncio.Future[Any] = loop.create_future()
        dev._run_task = dev_busy  # type: ignore[assignment]  # (busy)
        mgr._awaiting[dev.id] = time.time()
        awaiting = asyncio.ensure_future(ceo._tool_await_results(["t-mgr"]))
        waiting = asyncio.ensure_future(mgr._tool_wait_for_messages(600))
        await asyncio.sleep(0.6)
        assert not awaiting.done(), "a lead waiting on its own worker was 'holding'"

        # Its worker done: now it's waiting on nobody -- after the hold time.
        dev._run_task = None  # (nothing else said: it looks again)
        out = await asyncio.wait_for(awaiting, 4)
        assert out["t-mgr"].get("waiting_for_messages") is True, out

        # A worker polling with waits shorter than the hold never counts.
        agent_module._HOLD_SECONDS = 1.5
        waiting.cancel()
        await asyncio.gather(waiting, return_exceptions=True)
        mgr._awaiting.clear()
        awaiting = asyncio.ensure_future(ceo._tool_await_results(["t-mgr"]))
        for _ in range(4):
            await asyncio.wait_for(
                mgr._tool_wait_for_messages(1), 3
            )  # (times out: 1 s)
        assert not awaiting.done(), "a polling worker woke its manager"
        awaiting.cancel()
        await asyncio.gather(awaiting, return_exceptions=True)
        task.cancel()
    finally:
        agent_module._HOLD_SECONDS = saved
    print("[only_a_real_hold_wakes_the_manager] OK")


async def test_a_worker_holding_for_its_leads_go_is_reported() -> None:
    """The worker messaged its lead "ready, waiting for GO" and waited; the
    lead -- busy, awaiting that very worker -- counted as someone the worker
    waited on: never reported, both waited out the worker's wait."""
    from tests.test_review_full1 import _team

    saved = agent_module._HOLD_SECONDS
    agent_module._HOLD_SECONDS = 0.2
    try:
        _ceo, mgr, dev = _team()
        loop = asyncio.get_running_loop()
        task: asyncio.Future[Any] = loop.create_future()
        mgr.task_assignments["t-dev"] = task  # type: ignore[assignment]
        mgr.task_targets["t-dev"] = dev.id
        dev._awaiting[mgr.id] = time.time()  # (it told its lead)
        awaiting = asyncio.ensure_future(mgr._tool_await_results(["t-dev"]))
        mgr._run_task = awaiting  # type: ignore[assignment]  # (busy: awaiting)
        waiting = asyncio.ensure_future(dev._tool_wait_for_messages(600))
        out = await asyncio.wait_for(awaiting, 3)
        assert out["t-dev"].get("waiting_for_messages") is True, out
        waiting.cancel()
        await asyncio.gather(waiting, return_exceptions=True)
        task.cancel()
    finally:
        agent_module._HOLD_SECONDS = saved
    print("[a_worker_holding_for_its_leads_go_is_reported] OK")


def test_ending_a_turn_is_refused_only_for_its_own_team() -> None:
    """A worker that told its lead something (the lead busy awaiting that
    very worker) was refused `complete`: "ending your turn stops them"."""
    from tests.test_review_full1 import _team

    _ceo, mgr, dev = _team()
    loop = asyncio.new_event_loop()
    try:
        busy = loop.create_future()
        mgr._run_task = busy  # type: ignore[assignment]
        dev._awaiting[mgr.id] = time.time()
        assert dev._unanswered_refusal("complete") is None
        dev_busy = loop.create_future()
        dev._run_task = dev_busy  # type: ignore[assignment]
        mgr._awaiting[dev.id] = time.time()
        assert mgr._unanswered_refusal("complete") is not None, "its own team: refused"
    finally:
        loop.close()
    print("[ending_a_turn_is_refused_only_for_its_own_team] OK")


async def test_the_right_hint_for_a_tool_not_its_own() -> None:
    from tests.test_review_full1 import _team

    _ceo, mgr, _dev = _team()
    out = await mgr._execute_tool("reply_to_user", {"text": "hi"})
    assert "[unknown_tool]" in out and "worker's tool" not in out, out
    out = await mgr._execute_tool("write_workspace", {"path": "a", "content": "b"})
    assert "worker's tool" in out, out
    print("[the_right_hint_for_a_tool_not_its_own] OK")


async def test_an_extra_argument_doesnt_stop_a_message() -> None:
    """A live run: a lead's `message` also carried `task_handles: []` -- a
    TypeError (the management tools take their arguments as keywords), and
    the message never went. It's ignored, as the other tools ignore one."""
    from tests.test_review_full1 import _team

    _ceo, mgr, dev = _team()
    busy = asyncio.get_running_loop().create_future()
    dev._run_task = busy  # type: ignore[assignment]
    try:
        out = await mgr._execute_tool(
            "message", {"to": dev.id, "text": "heads-up", "task_handles": []}
        )
        assert "Sent to" in out, out
        assert [m["text"] for m in dev.inbox] == ["heads-up"], dev.inbox
        out = await mgr._execute_tool("check_status", {"verbose": True})
        assert "TypeError" not in str(out), out
    finally:
        busy.cancel()
    print("[an_extra_argument_doesnt_stop_a_message] OK")


async def _cut_off_once(prompt_tokens: int) -> tuple[Any, list[int], list[list]]:
    """A worker whose first reply is cut off at the output limit with
    `prompt_tokens` of history: its result, the compactions (history
    lengths), and what each of its calls was sent."""
    from tests.test_review_full1 import _team
    from tests.test_review_rt4 import ScriptLLM, _install, reply, tc

    compacted: list[int] = []
    sent: list[list] = []

    async def fake_compact(_name: str, messages: list, **_kw: Any) -> list:
        compacted.append(len(messages))
        return [messages[0], {"role": "user", "content": "the summary"}, messages[-1]]

    def dev(n: int, messages: list) -> dict[str, Any]:
        sent.append(list(messages))
        if n == 0:
            return {
                "content": "",
                "tool_calls": [],
                "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": 32768},
                "finish_reason": "length",
                "reasoning": "Actually, wait. Let me reconsider. " * 40,
            }
        return reply(tc("c", "complete", report="spec assembled"))

    restore = _install(ScriptLLM({"Dev": dev}))
    saved = agent_module.compact_messages
    agent_module.compact_messages = fake_compact
    try:
        _boss, _mgr, worker = _team()
        result = await worker.run("assemble the spec")
    finally:
        agent_module.compact_messages = saved
        restore()
    return result, compacted, sent


async def test_a_long_history_cut_off_is_compacted_first() -> None:
    """A live run: a worker cut off at the output limit with its history at
    90K, 101K and 104K tokens (well under the compaction mark) ended its
    task with an error and was fired. Thinking runs in circles more the
    longer the history: a long one is compacted before it tries again."""
    window = CONFIG.ctx_window_tokens
    result, compacted, sent = await _cut_off_once(int(window * 0.5))
    assert result.kind == "done", result
    assert len(compacted) == 1, compacted
    assert len(sent) == 2 and "the summary" in str(sent[1]), sent
    # A short history: not worth a compaction -- just the nudge, as before.
    result, compacted, sent = await _cut_off_once(int(window * 0.1))
    assert result.kind == "done", result
    assert compacted == [], compacted
    assert "the summary" not in str(sent[1])
    print("[a_long_history_cut_off_is_compacted_first] OK")


async def test_a_resumed_agent_keeps_track_of_its_files() -> None:
    """A resumed agent had no workspace_stamps (set in __init__ only): its
    own rewrites were warned about at every version, for good."""
    from taskgenie.agent import Agent
    from taskgenie.org import current_org
    from taskgenie.tools import work
    from tests.test_review_full1 import _team

    _ceo, _mgr, dev = _team()
    ws = Path(tempfile.mkdtemp())
    current_org().workspace_root = str(ws)
    data = dev.to_dict()
    for a in list(current_org().agents.values()):
        current_org().agents.pop(a.id, None)
    Agent.bulk_load(
        {d["id"]: d for d in [_ceo.to_dict(), _mgr.to_dict(), data]}, current_org()
    )
    resumed = current_org().agents[dev.id]
    resumed.workspace_dir = str(ws)
    (ws / "own.md").write_text("v1", encoding="utf-8")
    await work._read_workspace(resumed, {"path": "own.md"})
    for version in ("v2", "v3"):
        out = await work._write_workspace(
            resumed, {"path": "own.md", "content": version, "mode": "overwrite"}
        )
        assert "WARNING" not in out, out
    print("[a_resumed_agent_keeps_track_of_its_files] OK")


def test_a_blocked_agent_answering_stays_blocked_in_view() -> None:
    from taskgenie.events import Event
    from taskgenie.viewmodel import ViewModel

    vm = ViewModel("s")
    vm.apply(Event("spawn", "w", "W", session_id="s", data={"role_type": "worker"}))
    vm.apply(
        Event(
            "blocked",
            "w",
            "W",
            session_id="s",
            data={"reason": "no key", "needs": "a key"},
        )
    )
    vm.apply(
        Event(
            "state",
            "w",
            "W",
            session_id="s",
            data={"status": "working", "task": "q?", "reply": True},
        )
    )
    vm.apply(
        Event(
            "state",
            "w",
            "W",
            session_id="s",
            data={"status": "blocked", "task": "t", "restored": True},
        )
    )
    assert (
        vm.agents["w"].status == "blocked" and vm.agents["w"].blocker_reason == "no key"
    )
    print("[a_blocked_agent_answering_stays_blocked_in_view] OK")


# -- MCP ---------------------------------------------------------------------------


async def test_mcp_config_shapes_and_lost_calls(tmp_path: Path) -> None:
    """A well-formed mcp.json of the wrong shape crashed TaskGenie at start
    (a restart loop); a call whose connection died during it was made again
    (a commit, a message: twice); closing swallowed its caller's cancel."""
    from types import SimpleNamespace

    from taskgenie import mcp_client
    from taskgenie.mcp_client import MCPClient

    tmp_path.mkdir(parents=True, exist_ok=True)
    for raw in ('{"mcpServers": []}', "[]", '"x"', '{"mcpServers": {"a": 5}}'):
        path = tmp_path / "mcp.json"
        path.write_text(raw, encoding="utf-8")
        client = await MCPClient.from_config(path)
        assert client.registered_tools == [], raw

    calls = {"n": 0}

    class _Session:
        async def call_tool(self, **_kw: Any) -> Any:
            calls["n"] += 1
            raise RuntimeError("Connection closed")

    client = MCPClient()
    client._connections["s"] = SimpleNamespace(session=_Session())  # type: ignore[assignment]

    async def reconnect(_name: str, _old: Any) -> bool:
        return True

    client._reconnect = reconnect  # type: ignore[method-assign]
    out = await client._call_tool("s", "commit", {})
    assert calls["n"] == 1 and "may or may not have" in out, (calls, out)

    conn = mcp_client._Connection.__new__(mcp_client._Connection)
    conn._done = asyncio.Event()
    conn._task = asyncio.ensure_future(asyncio.sleep(30))
    closing = asyncio.ensure_future(conn.close())
    await asyncio.sleep(0.05)
    closing.cancel()
    try:
        await closing
        raise AssertionError("close() swallowed its caller's cancellation")
    except asyncio.CancelledError:
        pass
    print("[mcp_config_shapes_and_lost_calls] OK")


# -- the model client ------------------------------------------------------------


def _status_error(
    status: int, message: str, headers: dict[str, str] | None = None
) -> Exception:
    import httpx
    from openai import InternalServerError, RateLimitError

    request = httpx.Request("POST", "http://x/v1/chat/completions")
    response = httpx.Response(status, request=request, headers=headers or {})
    error = RateLimitError if status == 429 else InternalServerError
    return error(message, response=response, body=None)


async def test_rate_limits_wait_without_stopping_others() -> None:
    """A 429 marked the server down for every session, then counted as "this
    request only" and gave up after ~5 tries. It waits as long as the server
    says (Retry-After), and others' calls go on meanwhile."""
    from tests.test_review_round4 import _client, _ok, _restore, _setting

    tries = {"x": 0}

    async def create(**kw: Any) -> Any:
        if kw["messages"][-1]["content"] == "x":
            tries["x"] += 1
            if tries["x"] <= 6:
                raise _status_error(429, "Rate limit reached", {"retry-after": "0.05"})
        return _ok()

    saved = _setting(stream=False, llm_retry_seconds=30)
    try:
        client = _client(create)
        others = [
            client.chat([{"role": "user", "content": "y"}], lane="worker")
            for _ in range(3)
        ]
        result, *_ = await asyncio.gather(
            client.chat([{"role": "user", "content": "x"}], lane="worker"), *others
        )
        assert result["content"] == "ok" and tries["x"] == 7, tries
        assert client.endpoint.wait_for(object()) == 0, "a 429 marked the server down"
    finally:
        _restore(saved)
    print("[rate_limits_wait_without_stopping_others] OK")


async def test_trouble_after_a_recovery_is_new_trouble() -> None:
    """The retry window ran from a call's first trouble ever: a call that
    met an outage, then streamed for longer than the window, then lost its
    connection, wasn't retried at all."""
    from tests.test_review_round4 import _restore, _setting
    from tests.test_web_ui import STREAM, _client_with, _FakeStream

    calls = {"n": 0}

    async def create(**kw: Any) -> Any:
        calls["n"] += 1
        if calls["n"] == 1:
            raise _status_error(503, "loading the model")
        if calls["n"] == 2:
            await asyncio.sleep(1.2)  # streams past the 1 s window, then drops
            return _FakeStream(STREAM, fail_after=3)
        return _FakeStream(STREAM)

    saved = _setting(stream=True, llm_retry_seconds=1)
    try:
        client = _client_with(create)
        client.endpoint._PROBE_MAX_SECONDS = 0.05  # (probes at once, nearly)
        result = await client.chat(
            [{"role": "user", "content": "go"}], on_delta=lambda _d: None, lane="worker"
        )
        assert calls["n"] == 3 and result["tool_calls"], calls
    finally:
        _restore(saved)
    print("[trouble_after_a_recovery_is_new_trouble] OK")


async def test_a_server_error_inside_the_stream_is_retried() -> None:
    """vLLM, OpenRouter and LiteLLM report trouble mid-stream as an error
    event; the SDK raises a bare APIError for it, and the run ended."""
    import httpx
    from openai import APIError

    from tests.test_review_round4 import _restore, _setting
    from tests.test_web_ui import STREAM, _client_with

    class _ErrorStream:
        def __aiter__(self) -> Any:
            return self._gen()

        async def _gen(self) -> Any:
            yield STREAM[0]
            raise APIError(
                "the engine is overloaded",
                httpx.Request("POST", "http://x/v1/chat/completions"),
                body={"code": 503, "message": "overloaded"},
            )

        async def close(self) -> None:
            pass

    from tests.test_web_ui import _FakeStream

    calls = {"n": 0}

    async def create(**kw: Any) -> Any:
        calls["n"] += 1
        return _ErrorStream() if calls["n"] == 1 else _FakeStream(STREAM)

    saved = _setting(stream=True, llm_retry_seconds=30)
    try:
        client = _client_with(create)
        result = await client.chat(
            [{"role": "user", "content": "go"}], on_delta=lambda _d: None, lane="worker"
        )
        assert calls["n"] >= 2 and result["tool_calls"], calls
    finally:
        _restore(saved)
    print("[a_server_error_inside_the_stream_is_retried] OK")


def test_streamed_calls_go_by_their_id() -> None:
    from taskgenie.llm import _StreamAccumulator
    from tests.test_web_ui import _chunk

    acc = _StreamAccumulator(lambda _d: None)
    for delta in (
        {
            "tool_calls": [
                {"index": 0, "id": "call_a", "name": "read", "arguments": '{"path":'}
            ]
        },
        {
            "tool_calls": [
                {"index": 0, "id": "call_b", "name": "read", "arguments": '{"path":'}
            ]
        },
        {"tool_calls": [{"index": 0, "arguments": ' "b"}'}]},
        {"tool_calls": [{"index": None, "id": "call_a", "arguments": ' "a"}'}]},
    ):
        acc.feed(_chunk(delta))
    calls = {c["id"]: c["arguments"] for c in acc.result()["tool_calls"]}
    assert calls == {"call_a": '{"path": "a"}', "call_b": '{"path": "b"}'}, calls
    print("[streamed_calls_go_by_their_id] OK")


def test_the_room_newer_servers_say() -> None:
    import httpx
    from openai import BadRequestError

    from taskgenie.llm import _room_for_reply

    def refusal(text: str) -> Exception:
        request = httpx.Request("POST", "http://x/v1/chat/completions")
        return BadRequestError(
            text, response=httpx.Response(400, request=request), body=None
        )

    for text in (
        (
            "'max_tokens' or 'max_completion_tokens' is too large: 12000. This model's "
            "maximum context length is 32768 tokens and your request has 21000 input "
            "tokens (12000 > 32768 - 21000)."
        ),
        (
            "Requested token count exceeds the model's maximum context length of 32768 "
            "tokens. You requested a total of 33000 tokens: 21000 tokens from the input "
            "messages and 12000 tokens for the completion."
        ),
        (
            "This model's maximum context length is 32768 tokens. However, you requested "
            "33000 tokens (21000 in the messages, 12000 in the completion)."
        ),
    ):
        assert _room_for_reply(refusal(text)) == 32768 - 21000 - 16, text
    print("[the_room_newer_servers_say] OK")


async def test_too_many_pictures_unnamed_is_learned() -> None:
    """Refused for the number of pictures without a limit named, with every
    picture fine before: a refused request, a retry and a check at every
    turn. It's learned as one fewer."""
    from taskgenie import images
    from tests.test_review_round4 import (
        _client,
        _history,
        _ok,
        _restore,
        _setting,
        _urls,
    )
    from tests.test_view_image import _png, _refusal

    a = images.data_url("image/png", _png(20, 20))
    b = images.data_url("image/png", _png(21, 21))
    sent: list[int] = []

    async def create(**kw: Any) -> Any:
        sent.append(len(_urls(kw["messages"])))
        if len(_urls(kw["messages"])) > 1:
            raise _refusal(400, "invalid request")
        return _ok()

    saved = _setting(stream=False)
    try:
        client = _client(create)
        await client.chat(_history(a), lane="worker")
        await client.chat(_history(b), lane="worker")  # each fine alone
        await client.chat(_history(a, b), lane="worker")  # refused, retried without
        assert client._picture_limits.get("m") == 1, client._picture_limits
        sent.clear()
        await client.chat(_history(a, b), lane="worker")
        assert sent == [1], sent  # one request, the newest picture
    finally:
        _restore(saved)
    print("[too_many_pictures_unnamed_is_learned] OK")


# -- pass 2 --------------------------------------------------------------------------


async def _fails(call: Any, timeout: float = 10) -> BaseException:
    """The exception `call` ends with (TimeoutError: it didn't end)."""
    try:
        await asyncio.wait_for(call, timeout)
    except Exception as e:  # noqa: BLE001 -- returned for the test to look at
        return e
    raise AssertionError("it went through")


async def test_a_request_that_never_works_stops() -> None:
    """Pass 1 let a call's window start over after every recovery: a stream
    that always started, then dropped, was retried forever (27 tries in 8 s
    with a 1 s window) -- and an always-429 request too."""
    from taskgenie import llm as llm_module
    from tests.test_review_round4 import _client, _ok, _restore, _setting
    from tests.test_web_ui import STREAM, _client_with, _FakeStream

    calls = {"n": 0}

    async def dropping(**kw: Any) -> Any:
        calls["n"] += 1
        return _FakeStream(STREAM, fail_after=2)

    saved = _setting(stream=True, llm_retry_seconds=1)
    # The backoff's random part (0 to 0.5 s), fixed: how many tries fit in the
    # 1 s window depends on it (5 to 11, and one run in twenty had 7 or more).
    real_random, llm_module.random = (
        llm_module.random,
        SimpleNamespace(uniform=lambda _low, high: high),  # type: ignore[assignment]
    )
    try:
        client = _client_with(dropping)
        client.endpoint._PROBE_MAX_SECONDS = 0.05
        error = await _fails(
            client.chat(
                [{"role": "user", "content": "go"}],
                on_delta=lambda _d: None,
                lane="worker",
            )
        )
        assert not isinstance(error, TimeoutError), (
            f"still retrying after 10 s: {calls}"
        )
        assert calls["n"] <= 6, calls
    finally:
        llm_module.random = real_random
        _restore(saved)

    tries = {"x": 0}

    async def limited(**kw: Any) -> Any:
        if kw["messages"][-1]["content"] == "x":
            tries["x"] += 1
            raise _status_error(429, "Rate limit reached", {"retry-after": "0"})
        return _ok()

    saved = _setting(stream=False, llm_retry_seconds=2)
    try:
        client = _client(limited)

        async def others() -> None:
            while True:
                await client.chat([{"role": "user", "content": "y"}], lane="worker")
                await asyncio.sleep(0.05)

        background = asyncio.ensure_future(others())
        started = time.monotonic()
        error = await _fails(
            client.chat([{"role": "user", "content": "x"}], lane="worker")
        )
        assert not isinstance(error, TimeoutError), (
            "an always-429 call retried past its window"
        )
        assert time.monotonic() - started < 5 and tries["x"] <= 4, tries  # (1 s floor)
        background.cancel()
        await asyncio.gather(background, return_exceptions=True)

        too_big = {"n": 0}

        async def huge(**kw: Any) -> Any:
            too_big["n"] += 1
            raise _status_error(
                429,
                "Request too large for gpt-x: tokens per min. Limit 30000, Requested 50000. The input or output tokens must be reduced",
            )

        client = _client(huge)
        await _fails(client.chat([{"role": "user", "content": "z"}], lane="worker"))
        assert too_big["n"] == 1, too_big
    finally:
        _restore(saved)
    print("[a_request_that_never_works_stops] OK")


async def test_the_server_is_back_at_the_probes_first_words() -> None:
    """After an outage the probe call held every other call back until its
    whole reply was done -- a long one ran out their windows: the server
    was answering all along."""
    from tests.test_review_round4 import _restore, _setting
    from tests.test_web_ui import STREAM, _client_with

    class _SlowStream:
        def __aiter__(self) -> Any:
            return self._gen()

        async def _gen(self) -> Any:
            yield STREAM[0]
            await asyncio.sleep(3)  # a long reply
            for c in STREAM[1:]:
                yield c

        async def close(self) -> None:
            pass

    from tests.test_web_ui import _FakeStream

    calls = {"n": 0}

    async def create(**kw: Any) -> Any:
        calls["n"] += 1
        if calls["n"] <= 2:
            raise _status_error(503, "restarting")
        if kw["messages"][-1]["content"] == "long":
            return _SlowStream()
        return _FakeStream(STREAM)

    saved = _setting(stream=True, llm_retry_seconds=2)
    try:
        client = _client_with(create)
        client.endpoint._PROBE_MAX_SECONDS = 0.05
        long = asyncio.ensure_future(
            client.chat(
                [{"role": "user", "content": "long"}],
                on_delta=lambda _d: None,
                lane="worker",
            )
        )
        short = asyncio.ensure_future(
            client.chat(
                [{"role": "user", "content": "short"}],
                on_delta=lambda _d: None,
                lane="worker",
            )
        )
        result = await asyncio.wait_for(short, 10)  # raised ModelServerDown before
        assert result["tool_calls"], result
        await asyncio.wait_for(long, 10)
    finally:
        _restore(saved)
    print("[the_server_is_back_at_the_probes_first_words] OK")


def test_stream_errors_as_openrouter_sends_them() -> None:
    import httpx
    from openai import APIError

    from taskgenie.llm import _rate_limited_in_stream, _transient_in_stream

    request = httpx.Request("POST", "http://x/v1/chat/completions")
    for body, transient, rate in (
        (
            {"code": "server_error", "message": "Provider disconnected unexpectedly"},
            True,
            False,
        ),
        ({"code": 429, "message": "slow down"}, True, True),
        ({"code": "invalid_request", "message": "bad"}, False, False),
    ):
        e = APIError(body["message"], request, body=body)
        assert _transient_in_stream(e) is transient, body
        assert _rate_limited_in_stream(e) is rate, body
    print("[stream_errors_as_openrouter_sends_them] OK")


async def test_a_failed_resume_can_be_tried_again(tmp_path: Path) -> None:
    """Pass 1 cleared "being resumed" only on success or cancellation: a
    resume that failed (locked elsewhere, a corrupt file) blocked every
    later one until a restart."""
    from taskgenie.runner import RunOptions, SessionManager
    from tests.helpers import quiet_console

    with isolated(tmp_path):
        session = Session.create("locked elsewhere")
        session.save()
        manager = SessionManager(
            broker=None, console=quiet_console(), options=RunOptions()
        )
        held = Session.lock_and_load(session.session_id)
        try:
            try:
                await manager.resume_async(session.session_id)
                raise AssertionError("resumed a locked session")
            except RuntimeError as e:
                assert "another TaskGenie process" in str(e), e
        finally:
            held.release_run_lock()
        assert session.session_id not in manager._resuming
    print("[a_failed_resume_can_be_tried_again] OK")


def test_names_that_arent_utf8(tmp_path: Path) -> None:
    """A file name that isn't UTF-8 (an unzipped latin-1 archive) froze the
    web UI (encodeURIComponent threw in a render) and failed the export as
    "413 Request Entity Too Large"."""
    import io
    import os
    import zipfile

    from taskgenie.tools.work import ExportTooLarge, zip_workspace
    from taskgenie.web.server import _list_files

    base = tmp_path / "proj"
    base.mkdir(parents=True)
    os.close(
        os.open(os.fsencode(base) + b"/caf\xe9.txt", os.O_CREAT | os.O_WRONLY, 0o644)
    )
    (base / "ok.txt").write_text("x")
    files, _cap, _skipped = _list_files(base)
    names = {f["path"]: f.get("bad_name", False) for f in files}
    assert names == {"caf\ufffd.txt": True, "ok.txt": False}, names
    out = io.BytesIO()
    zip_workspace(base, 10_000_000, out)
    assert (
        f"{base.name}/caf\ufffd.txt"
        in zipfile.ZipFile(io.BytesIO(out.getvalue())).namelist()
    )
    (base / "big.bin").write_bytes(b"x" * 5000)
    try:
        zip_workspace(base, 1000, io.BytesIO())
        raise AssertionError("no size limit")
    except ExportTooLarge:
        pass
    print("[names_that_arent_utf8] OK")


async def test_a_tab_reply_names_its_prompt() -> None:
    from tests.test_web_ui import _FakeManager, _origin, _sign_in, web_client

    with isolated(Path(tempfile.mkdtemp())):
        async with web_client(_FakeManager()) as (client, _hub, _broker):
            await _sign_in(client)
            ws = await client.ws_connect("/ws", headers={"Origin": _origin(client)})
            await ws.receive_json(timeout=5)
            await ws.send_json({"t": "reply", "text": "yes", "id": 7})
            while True:
                reply = await ws.receive_json(timeout=5)
                if reply.get("t") == "ack":
                    break
            assert reply["ok"] is False and "prompt_id" in reply["error"], reply
            await ws.close()
    print("[a_tab_reply_names_its_prompt] OK")


def test_session_files_kept_and_long_names_moved(tmp_path: Path) -> None:
    import os

    from taskgenie import session as session_module

    with isolated(tmp_path):
        session = Session.create("view temps")
        session.save()
        (session.root_dir / ".view-abc.tmp").write_text("being written by the UI")
        (session.root_dir / ".state-abc.tmp").write_text("left by a kill")
        Session.lock_and_load(session.session_id).release_run_lock()
        assert (session.root_dir / ".view-abc.tmp").exists(), "the UI's checkpoint went"
        assert not (session.root_dir / ".state-abc.tmp").exists()
    old = tmp_path / "old"
    old.mkdir()
    name = "\u6587" * 80 + ".txt"  # 243 bytes
    (old / name).write_text("kept")
    new = CONFIG.work_dir / f"long-{tmp_path.name}"
    session_module._move_tree(old, new)
    assert (new / name).read_text() == "kept" and not old.exists()
    assert len(os.fsencode(name)) < 255
    print("[session_files_kept_and_long_names_moved] OK")


# -- pass 3 --------------------------------------------------------------------------


async def test_a_flapping_server_is_ridden_out() -> None:
    """Pass 2: a lone call whose streams started and then failed gave up
    after 5 tries (~10 s) -- its own first chunk reset the backoff, made
    each failure a new trouble, and counted as "others went through"."""
    from tests.test_review_round4 import _restore, _setting
    from tests.test_web_ui import STREAM, _client_with, _FakeStream

    started = time.monotonic()
    calls = {"n": 0}

    async def create(**kw: Any) -> Any:
        calls["n"] += 1
        if time.monotonic() - started < 2.0:
            return _FakeStream(STREAM, fail_after=2)  # starts, then drops
        return _FakeStream(STREAM)

    saved = _setting(stream=True, llm_retry_seconds=4)
    try:
        client = _client_with(create)
        client.endpoint._PROBE_MAX_SECONDS = 0.05
        result = await asyncio.wait_for(
            client.chat(
                [{"role": "user", "content": "go"}],
                on_delta=lambda _d: None,
                lane="worker",
            ),
            20,
        )
        assert result["tool_calls"] and calls["n"] > 5, calls
    finally:
        _restore(saved)
    print("[a_flapping_server_is_ridden_out] OK")


async def test_reply_runs_and_rehires_leave_nothing_behind() -> None:
    """A reply run that assigned work completed without it ("I've put W on
    it" -- its outcome never reported); a rehired agent kept its compaction
    back-off; /reset kept the CEO's unread results of the old team."""
    from tests.test_review_full1 import _team

    ceo, mgr, dev = _team()
    loop = asyncio.get_running_loop()
    running: asyncio.Future[Any] = loop.create_future()
    mgr._run_answering = True
    mgr.task_assignments["t-1"] = running  # type: ignore[assignment]
    mgr._reply_assigned.add("t-1")
    refusal = mgr._reply_work_refusal()
    assert refusal is not None and "t-1" in refusal, refusal
    assert mgr._reply_work_refusal() is None, "refused twice"
    running.cancel()
    mgr._run_answering = False

    dev._compaction_failures, dev._compaction_retry_at = 3, 300
    mgr._tool_rehire(dev.id, "You are Dev, again")
    assert (dev._compaction_failures, dev._compaction_retry_at) == (0, 0)

    from taskgenie.runner import reset_team

    ceo._restored_results = {"task-x": {"status": "done"}}
    ceo._delivered_handles = {"task-y"}
    fake = SimpleNamespace(
        data=SimpleNamespace(retired_tokens=0), mark_reset=lambda _n: None
    )
    await reset_team(fake, ceo)  # type: ignore[arg-type]
    assert ceo._restored_results == {} and ceo._delivered_handles == set()
    print("[reply_runs_and_rehires_leave_nothing_behind] OK")


def test_the_last_report_is_the_last_one() -> None:
    import json

    from taskgenie.artifacts import _last_report

    def complete(args: dict[str, Any], content: str = "") -> dict[str, Any]:
        return {
            "role": "assistant",
            "content": content,
            "tool_calls": [
                {"function": {"name": "complete", "arguments": json.dumps(args)}}
            ],
        }

    messages = [
        complete({"report": "the first assignment's"}),
        complete({}, "the latest, as text"),
    ]
    assert _last_report(messages) == "the latest, as text"
    print("[the_last_report_is_the_last_one] OK")


async def test_files_snippets_and_names_pass3(tmp_path: Path) -> None:
    """Overwrites truncated in place (a reader saw half; a failed write lost
    the old file); a Python snippet over 64 KB couldn't import from its
    folder; a huge expression broke the language guess; names that aren't
    UTF-8 broke a resume (old scratch) and an export (its skipped list)."""
    import io
    import os

    from taskgenie import session as session_module
    from taskgenie.tools import work

    ws = Path(tempfile.mkdtemp())
    agent = SimpleNamespace(
        name="Dev",
        scratch_dir=work.scratch_for("Dev-p3", str(CONFIG.work_dir / "p3" / "scratch")),
        workspace_dir=str(ws),
        read_workspace_paths=set(),
        workspace_stamps={},
    )
    (ws / "doc.md").write_text("v1", encoding="utf-8")
    os.chmod(ws / "doc.md", 0o640)
    before = os.stat(ws / "doc.md").st_ino
    await work._file_info(agent, {"paths": ["doc.md"]})  # (seen: may replace it)
    await work._write_workspace(
        agent, {"path": "doc.md", "content": "v2", "mode": "overwrite"}
    )
    st = os.stat(ws / "doc.md")
    assert st.st_ino != before and (ws / "doc.md").read_text() == "v2", (
        "written in place"
    )
    assert st.st_mode & 0o777 == 0o640, oct(st.st_mode)
    (Path(agent.scratch_dir) / "new.md").write_text("v3", encoding="utf-8")
    before = st.st_ino
    out = await work._copy_to_workspace(
        agent,
        {"scratch_path": "new.md", "workspace_path": "doc.md", "mode": "overwrite"},
    )
    assert "copied" in out and os.stat(ws / "doc.md").st_ino != before, out

    (ws / "game.py").write_text("VALUE = 42\n", encoding="utf-8")
    code = "import game\nprint(game.VALUE)\n" + "# padding\n" * 8000
    out = await work._exec_workspace(agent, {"language": "python", "code": code})
    assert "42" in out, out[:400]

    assert work._guess_language("1+" * 30000 + "1") in ("python", "shell")

    old = tmp_path / "old"
    old.mkdir(parents=True)
    bad = os.fsencode(old) + b"/caf\xe9.txt"
    Path(os.fsdecode(bad)).write_bytes(b"kept")
    new = CONFIG.work_dir / f"p3-{tmp_path.name}"
    session_module._move_tree(old, new)  # no UnicodeEncodeError
    assert Path(os.fsdecode(os.fsencode(new) + b"/caf\xe9.txt")).read_bytes() == b"kept"

    proj = tmp_path / "proj"
    (proj / "d\udce9" / "node_modules").mkdir(parents=True)
    os.symlink("/etc/hostname", os.fsencode(proj) + b"/lnk\xe9")
    (proj / "ok.txt").write_text("x")
    work.zip_workspace(proj, 10_000_000, io.BytesIO())  # no UnicodeEncodeError
    print("[files_snippets_and_names_pass3] OK")


async def test_a_finished_session_lets_go_of_its_agents(tmp_path: Path) -> None:
    """A finished session kept every agent's history in memory (and a Resume
    of it loaded a second copy beside)."""
    from taskgenie.interaction import PromptBroker
    from taskgenie.runner import RunOptions, SessionManager
    from tests.helpers import quiet_console
    from tests.test_review_full1 import _TeamLLM, _wait_for

    saved_narrator = CONFIG.narrator
    object.__setattr__(CONFIG, "narrator", False)
    saved_llm = agent_module.LLM
    with isolated(tmp_path):
        llm = _TeamLLM()
        llm.release.set()
        agent_module.LLM = llm  # type: ignore[assignment]
        broker = PromptBroker()
        manager = SessionManager(
            broker=broker, console=quiet_console(), options=RunOptions()
        )
        try:
            active = manager.start_new("let go")
            await _wait_for(lambda: broker.pending_for(active.session_id) is not None)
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
            await _wait_for(lambda: broker.pending_for(again.session_id) is not None)
            broker.reply(broker.pending_for(again.session_id).id, None)  # type: ignore[union-attr]
            await asyncio.wait_for(again.wait(), 5)
        finally:
            await manager.shutdown()
            agent_module.LLM = saved_llm
            object.__setattr__(CONFIG, "narrator", saved_narrator)
    print("[a_finished_session_lets_go_of_its_agents] OK")


async def _async_tests(root: Path) -> None:
    await test_a_cancelled_resume_gives_its_lock_back(root / "resume")
    await test_a_stop_during_the_answers_save_keeps_it(root / "answer")
    await test_a_session_that_fails_to_start_says_so(root / "fails")
    await test_only_a_real_hold_wakes_the_manager()
    await test_a_worker_holding_for_its_leads_go_is_reported()
    await test_the_right_hint_for_a_tool_not_its_own()
    await test_an_extra_argument_doesnt_stop_a_message()
    await test_a_long_history_cut_off_is_compacted_first()
    await test_a_resumed_agent_keeps_track_of_its_files()
    await test_mcp_config_shapes_and_lost_calls(root / "mcp")
    await test_a_request_that_never_works_stops()
    await test_the_server_is_back_at_the_probes_first_words()
    await test_a_failed_resume_can_be_tried_again(root / "failed-resume")
    await test_a_tab_reply_names_its_prompt()
    await test_a_flapping_server_is_ridden_out()
    await test_reply_runs_and_rehires_leave_nothing_behind()
    await test_files_snippets_and_names_pass3(root / "p3files")
    await test_a_finished_session_lets_go_of_its_agents(root / "letgo")
    await test_rate_limits_wait_without_stopping_others()
    await test_trouble_after_a_recovery_is_new_trouble()
    await test_a_server_error_inside_the_stream_is_retried()
    await test_too_many_pictures_unnamed_is_learned()


def main() -> int:
    root = Path(tempfile.mkdtemp(prefix="tg-round6-"))
    asyncio.run(_async_tests(root))
    test_streamed_calls_go_by_their_id()
    test_ending_a_turn_is_refused_only_for_its_own_team()
    test_a_blocked_agent_answering_stays_blocked_in_view()
    test_old_scratch_moves_whole_or_not_at_all(root / "move")
    test_session_folders_and_their_list(root / "folders")
    test_the_room_newer_servers_say()
    test_stream_errors_as_openrouter_sends_them()
    test_names_that_arent_utf8(root / "names")
    test_session_files_kept_and_long_names_moved(root / "temps")
    test_the_last_report_is_the_last_one()
    print("All round-six review tests passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
