"""Pausing a session: every agent finishes the reply it's writing and its tool
calls, and holds at its next turn boundary; agents that start meanwhile hold
at once (those in line for the model: tests/test_pause_in_line.py). When
nobody is mid-turn the session is saved and "paused": Resume goes on from
there, and a Stop loses nothing in progress.

Standalone: `python -m tests.test_session_pause`. No model is used.
"""

from __future__ import annotations

import asyncio
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

from taskgenie import agent as agent_module
from taskgenie.config import CONFIG
from taskgenie.prompts import TOOLS_NOTE_PREFIX
from taskgenie.session import Session
from taskgenie.tools.registry import REGISTRY
from tests.fakes import ScriptLLM, TeamLLM, reply
from tests.helpers import (
    ThreadEvent,
    auto_answer,
    install,
    isolated,
    make_team,
    quiet_console,
    restore_config,
    set_config,
    tc,
    wait_for,
)


async def test_an_agent_holds_while_its_session_is_paused() -> None:
    """A run that starts while its session is paused holds before its first
    model call; one paused on its own stays paused when the session goes on."""
    llm = ScriptLLM({"Dev": lambda _n, _m: reply(tc("c", "complete", report="done"))})
    restore = install(llm)
    _boss, _mgr, worker = make_team()
    org = worker.org
    try:
        org.holding = True
        run = asyncio.ensure_future(worker.run("build it"))
        await wait_for(lambda: worker._held)
        assert llm.turns.get("Dev", 0) == 0, "called the model while paused"
        assert worker.settled()
        worker.pause()  # (from its own controls, too)
        org.holding = False
        worker.release_hold()
        await asyncio.sleep(0.05)
        assert worker._held and llm.turns.get("Dev", 0) == 0, "its own pause ended"
        worker.resume()
        result = await asyncio.wait_for(run, 5)
        assert result.kind == "done" and llm.turns["Dev"] == 1, result
        assert worker.settled() and not worker._held
    finally:
        org.holding = False
        restore()
    print("[an_agent_holds_while_its_session_is_paused] OK")


async def _paused_mid_reply(tmp_path: Path, then: str) -> None:
    """A session paused while its worker is writing a reply (and its CEO
    awaits it): the reply and its tool call finish, the CEO's wait returns,
    and the CEO holds before its next call -- "paused", saved. Then `then`:
    "resume" (the run goes on to its end) or "stop" (nothing was lost)."""
    from taskgenie.interaction import PromptBroker
    from taskgenie.runner import RunOptions, SessionManager

    saved_narrator = CONFIG.narrator
    object.__setattr__(CONFIG, "narrator", False)
    saved_llm = agent_module.LLM
    with isolated(tmp_path):
        llm = TeamLLM()  # (its worker's reply waits for `release`)
        agent_module.LLM = llm  # type: ignore[assignment]
        broker = PromptBroker()
        manager = SessionManager(
            broker=broker, console=quiet_console(), options=RunOptions(), max_sessions=1
        )

        def turns(prefix: str) -> int:
            return sum(n for who, n in llm.turns.items() if who.startswith(prefix))

        try:
            active = manager.start_new("pause me")
            sid = active.session_id
            await wait_for(lambda: turns("W") == 1 and turns("CEO") == 3)
            await manager.pause(sid)
            assert active.hold == "pausing"
            await wait_for(lambda: active.finishing == 1)  # the worker, mid-reply
            await asyncio.sleep(0.6)
            assert active.hold == "pausing", "paused while a reply was being written"

            llm.release.set()
            await wait_for(lambda: active.hold == "paused")
            assert turns("CEO") == 3, "the CEO called the model while paused"
            org = active.org
            assert org is not None
            state: dict[str, Any] = await active.call(
                lambda: {
                    a.name: (a.status, a._held, a.settled())
                    for a in org.agents.values()
                }
            )
            assert state["Builder"][0] == "done", state
            assert state["CEO"][1:] == (True, True), state
            unsaved = await active.call(
                lambda: active.session.has_unsaved_agents(org.agents)
            )
            assert not unsaved, "paused before it was saved"

            if then == "resume":
                await manager.unpause(sid)
                assert active.hold is None
                await wait_for(lambda: broker.pending_for(sid) is not None)
                assert turns("CEO") == 4  # its next turn: complete
                broker.reply(broker.pending_for(sid).id, None)  # type: ignore[union-attr]
                await asyncio.wait_for(active.wait(), 5)
            else:
                await manager.stop(sid)
                saved = Session.load(sid)
                ceo = saved.data.agents[saved.data.ceo_id or ""]
                replies = [m for m in ceo["messages"] if m.get("role") == "tool"]
                last = str(replies[-1]["content"])
                # The worker's report reached the CEO; nothing was cut off.
                assert '"done"' in last and "cancel" not in last.lower(), last
                builder = next(
                    a for a in saved.data.agents.values() if a.get("name") == "Builder"
                )
                assert builder.get("status") == "done", builder.get("status")
        finally:
            llm.release.set()
            await manager.shutdown()
            agent_module.LLM = saved_llm
            object.__setattr__(CONFIG, "narrator", saved_narrator)


async def test_a_paused_session_finishes_its_turns_then_goes_on(tmp_path: Path) -> None:
    await _paused_mid_reply(tmp_path, "resume")
    print("[a_paused_session_finishes_its_turns_then_goes_on] OK")


async def test_a_paused_session_stops_without_losing_anything(tmp_path: Path) -> None:
    await _paused_mid_reply(tmp_path, "stop")
    print("[a_paused_session_stops_without_losing_anything] OK")


async def test_what_changes_during_the_save_is_saved_too(tmp_path: Path) -> None:
    """An agent that changes while the pause's save runs (its wait had just
    got its result; here, a message comes in) isn't on disk yet: "paused" was
    said all the same."""
    from taskgenie import agent as agent_module
    from taskgenie import runner as runner_module
    from taskgenie.interaction import PromptBroker
    from taskgenie.runner import RunOptions, SessionManager

    saved_narrator = CONFIG.narrator
    object.__setattr__(CONFIG, "narrator", False)
    saved_llm, real_save = agent_module.LLM, runner_module.save_snapshot
    during: list[str] = []
    unsaved: list[bool] = []

    def paused(what: str, active: Any) -> None:
        # (On the session's own loop, the moment it says so.)
        if what == "hold" and active.hold == "paused":
            unsaved.append(active.session.has_unsaved_agents(active.org.agents))
        tell(what, active)

    async def save(session: Any, ceo: Any) -> None:
        await real_save(session, ceo)
        if ceo.org.holding and all(a.settled() for a in ceo.org.agents.values()):
            if not during:
                ceo.post_user_message("one more thing")
            during.append("saved")

    with isolated(tmp_path):
        llm = TeamLLM()
        llm.release.set()
        agent_module.LLM = llm  # type: ignore[assignment]
        manager = SessionManager(
            broker=PromptBroker(),
            console=quiet_console(),
            options=RunOptions(),
            max_sessions=1,
        )
        try:
            active = manager.start_new("pause me")
            await wait_for(lambda: active.org is not None and active.org.agents)
            runner_module.save_snapshot = save
            tell = manager._notify
            manager._notify = paused  # type: ignore[method-assign]
            await manager.pause(active.session_id)
            await wait_for(lambda: bool(unsaved))
            assert during, "no save while it was pausing"
            assert unsaved == [False], "paused before it was saved"
        finally:
            runner_module.save_snapshot = real_save
            await manager.shutdown()
            agent_module.LLM = saved_llm
            object.__setattr__(CONFIG, "narrator", saved_narrator)
    print("[what_changes_during_the_save_is_saved_too] OK")


async def test_the_model_is_free_while_a_job_runs(tmp_path: Path) -> None:
    """An agent running code when its session is paused: the pause said
    "pausing", as if the model were in use, until the code ended. The agents
    are paused, a job is running; its result is saved without a model call,
    and only then is it "paused"."""
    from taskgenie.interaction import PromptBroker
    from taskgenie.runner import RunOptions, SessionManager

    code = (
        "import os, time\n"
        "open('begun', 'w').close()\n"
        "while not os.path.exists('go'): time.sleep(0.02)\n"
        "print('42 laps')\n"
    )

    class CodeLLM(_TreeLLM):
        async def chat(self, messages, tools=None, **kwargs):
            reply = await super().chat(messages, tools, **kwargs)
            if reply["tool_calls"][0]["name"] == "write_file":
                reply["tool_calls"] = [
                    tc("x", "exec_code", language="python", code=code)
                ]
            return reply

    saved_narrator = CONFIG.narrator
    object.__setattr__(CONFIG, "narrator", False)
    saved_llm = agent_module.LLM
    told: list[tuple[Any, ...]] = []
    with isolated(tmp_path):
        llm = CodeLLM()
        agent_module.LLM = llm  # type: ignore[assignment]
        manager = SessionManager(
            broker=PromptBroker(),
            console=quiet_console(),
            options=RunOptions(),
            max_sessions=1,
        )
        tell = manager._notify

        def notify(what: str, active: Any) -> None:
            if what == "hold":
                told.append((active.hold, active.finishing, active.jobs))
            tell(what, active)

        manager._notify = notify  # type: ignore[method-assign]
        go = None
        try:
            active = manager.start_new("time a lap")
            await wait_for(lambda: len(llm.requests.get("Dev", [])) == 1)
            await manager.pause(active.session_id)
            # Dev's reply is still being written: the model is in use.
            await wait_for(lambda: (active.hold, active.finishing) == ("pausing", 1))
            llm.release.set()
            await wait_for(lambda: active.hold == "jobs")
            assert (active.finishing, active.jobs) == (0, 1)
            org = active.org
            assert org is not None
            dev = next(a for a in org.agents.values() if a.name == "Dev")
            begun = Path(dev.scratch_dir) / "begun"
            await wait_for(begun.exists, 30)  # (a busy machine starts code slowly)
            calls = {who: len(r) for who, r in llm.requests.items()}
            await asyncio.sleep(0.7)  # (the watch looks twice a second)
            assert active.hold == "jobs", "paused before the code had ended"

            go = Path(dev.scratch_dir) / "go"
            go.touch()
            await wait_for(lambda: active.hold == "paused")
            assert {w: len(r) for w, r in llm.requests.items()} == calls, "a model call"
            saved = Session.load(active.session_id).data.agents[dev.id]["messages"]
            assert saved[-1]["role"] == "tool" and "42 laps" in saved[-1]["content"]
            # (Which of the first two it saw depends on when it looked.)
            assert [t for t in told if t[0] != "pausing"] == [
                *(("jobs", 0, 1), ("paused", 0, 0))
            ], told
            await manager.unpause(active.session_id)
            await wait_for(lambda: len(llm.requests["Dev"]) == 2)
            assert "42 laps" in str(llm.requests["Dev"][1][-1]["content"])
        finally:
            llm.release.set()
            await manager.shutdown()
            agent_module.LLM = saved_llm
            object.__setattr__(CONFIG, "narrator", saved_narrator)
    print("[the_model_is_free_while_a_job_runs] OK")


class _TreeLLM:
    """CEO -> Lead (a manager) -> Dev (a worker). Each lead hires, assigns
    and awaits, then completes; Dev writes a file -- its reply waits for
    `release` -- then completes. Every request is kept, by who made it."""

    def __init__(self) -> None:
        self.release = ThreadEvent()
        self.requests: dict[str, list[list[dict[str, Any]]]] = {}

    async def model_name(self) -> str:
        return "tree"

    async def chat(self, messages, tools=None, **_kwargs):
        import json

        system = messages[0]["content"]
        who = (
            "CEO"
            if "CEO of TaskGenie" in system
            else "Lead"
            if "ROLE:Lead" in system
            else "Dev"
        )
        n = len(self.requests.setdefault(who, []))
        self.requests[who].append([dict(m) for m in messages])
        results = [
            json.loads(m["content"])
            for m in messages
            if m.get("role") == "tool" and str(m["content"]).startswith("{")
        ]
        if who == "Dev":
            if n == 0:
                await self.release.wait()
                calls = [tc("f", "write_file", path="notes.md", content="half")]
            else:
                calls = [tc("d", "complete", report="built")]
        elif n == 0:
            kid, role = ("Lead", "manager") if who == "CEO" else ("Dev", "worker")
            calls = [
                tc("h", "hire", name=kid, role_type=role, role_prompt=f"ROLE:{kid}"),
                tc("l", "deliverables", add=["The tree"]),
            ]
        elif n == 1:
            aid = next(r["agent_id"] for r in results if "agent_id" in r)
            calls = [
                tc("a", "assign", agent_id=aid, task="build it", deliverables=["d1"])
            ]
        elif n == 2:
            handle = next(r["task_handle"] for r in results if "task_handle" in r)
            calls = [tc("w", "await_results", task_handles=[handle])]
        else:
            calls = [tc("c", "complete", report=f"{who}: done")]
        return {"content": "", "tool_calls": calls}


async def test_a_paused_session_resumes_in_place_after_a_restart(
    tmp_path: Path,
) -> None:
    """Paused while Dev is writing a reply, then TaskGenie stopped (an
    update) and started again: on Resume nobody is woken or re-assigned.
    Dev (it was between turns) is told to continue; Lead and the CEO (they
    were waiting) wait again on the same task handles, without a call to the
    model, and the session ends as it would have -- no question asked."""
    from taskgenie.runner import RESUMED_NOTE, RunOptions, SessionManager

    def calls(who: str) -> int:
        return len(llm.requests.get(who, []))

    saved_narrator = CONFIG.narrator
    object.__setattr__(CONFIG, "narrator", False)
    saved_llm = agent_module.LLM
    with isolated(tmp_path):
        llm = _TreeLLM()
        agent_module.LLM = llm  # type: ignore[assignment]
        options = RunOptions(headless=True)
        first = SessionManager(broker=None, console=quiet_console(), options=options)
        try:
            active = first.start_new("build the tree")
            sid = active.session_id
            await wait_for(lambda: calls("Dev") == 1 and calls("Lead") == 3)
            await first.pause(sid)
            llm.release.set()
            await wait_for(lambda: active.hold == "paused")
            runs = active.session.data.paused_runs or {}
            modes = {
                active.org.agents[aid].name: r["mode"]  # type: ignore[union-attr]
                for aid, r in runs.items()
            }
            assert modes == {"CEO": "waiting", "Lead": "waiting", "Dev": "active"}, (
                modes
            )
        finally:
            await first.shutdown()  # (as an update does)
        saved = Session.load(sid)
        assert len(saved.data.paused_runs or {}) == 3, saved.data.paused_runs
        before = {who: calls(who) for who in ("CEO", "Lead", "Dev")}
        assert before == {"CEO": 3, "Lead": 3, "Dev": 1}, before

        second = SessionManager(broker=None, console=quiet_console(), options=options)
        try:
            again = await second.resume_async(sid)
            code = await asyncio.wait_for(again.wait(), 10)
        finally:
            await second.shutdown()
        final = Session.load(sid)
        agent_module.LLM = saved_llm
        object.__setattr__(CONFIG, "narrator", saved_narrator)

    assert code == 0, code
    # One more call each: Dev's to carry on, the leads' once their wait
    # brought the result. Nobody re-decided anything.
    assert {w: calls(w) for w in ("CEO", "Lead", "Dev")} == {
        "CEO": 4,
        "Lead": 4,
        "Dev": 2,
    }, {w: calls(w) for w in ("CEO", "Lead", "Dev")}
    dev_last = llm.requests["Dev"][1][-1]
    assert dev_last == {"role": "user", "content": RESUMED_NOTE}, dev_last
    for who in ("CEO", "Lead"):
        sent = llm.requests[who][3]
        replies = [m for m in sent if m.get("role") == "tool"]
        assert not any("interrupted" in str(m["content"]) for m in replies), who
        assert '"status": "done"' in str(replies[-1]["content"]), (who, replies[-1])
        # (What it was for went on being worked on, too.)
        assert "The tree: finished, awaiting" in str(replies[-1]["content"]), who
    assert final.data.status == "done" and not final.data.paused_runs
    print("[a_paused_session_resumes_in_place_after_a_restart] OK")


async def test_after_an_update_everyone_hears_of_their_own_tools(
    tmp_path: Path,
) -> None:
    """TaskGenie updated while a session is paused: only agents that were
    between turns were told what changed in the tools, and of every role's.
    The CEO and the managers, waiting on their teams, never were. (Also a
    session from before agents kept what they know.)"""
    from taskgenie.runner import RunOptions, SessionManager

    def tool(name: str) -> dict[str, Any]:
        parameters = {"type": "object", "properties": {}}
        function = {"name": name, "description": "new", "parameters": parameters}
        return {"type": "function", "function": function}

    saved_settings = set_config(narrator=False)
    saved_llm = agent_module.LLM
    options = RunOptions(headless=True)
    try:
        for before_this in (False, True):
            with isolated(tmp_path / str(before_this)):
                llm = _TreeLLM()
                agent_module.LLM = llm  # type: ignore[assignment]
                first = SessionManager(
                    broker=None, console=quiet_console(), options=options
                )
                try:
                    active = first.start_new("build the tree")
                    sid = active.session_id
                    await wait_for(
                        lambda llm=llm: (
                            len(llm.requests.get("Dev", [])) == 1
                            and len(llm.requests.get("Lead", [])) == 3
                        )
                    )
                    await first.pause(sid)
                    llm.release.set()
                    await wait_for(lambda active=active: active.hold == "paused")
                finally:
                    await first.shutdown()
                if before_this:
                    heads = list((CONFIG.sessions_dir / sid / "agents").glob("*.json"))
                    assert len(heads) >= 3, heads
                    for head in heads:
                        state = json.loads(head.read_text(encoding="utf-8"))
                        del state["told_tools"]
                        head.write_text(json.dumps(state), encoding="utf-8")
                REGISTRY.register(tool("for_leads"), kind="management")
                REGISTRY.register(tool("for_workers"), kind="work")
                second = SessionManager(
                    broker=None, console=quiet_console(), options=options
                )
                try:
                    again = await second.resume_async(sid)
                    assert await asyncio.wait_for(again.wait(), 10) == 0
                finally:
                    await second.shutdown()
                    REGISTRY.unregister("for_leads")
                    REGISTRY.unregister("for_workers")
                for who, own, others in (
                    ("CEO", "for_leads", "for_workers"),
                    ("Lead", "for_leads", "for_workers"),
                    ("Dev", "for_workers", "for_leads"),
                ):
                    told = [
                        str(m["content"])
                        for m in llm.requests[who][-1]
                        if str(m.get("content")).startswith(TOOLS_NOTE_PREFIX)
                    ]
                    assert len(told) == 1, (who, before_this, told)
                    assert f"New: `{own}`." in told[0] and others not in told[0], told
    finally:
        agent_module.LLM = saved_llm
        restore_config(saved_settings)
    print("[after_an_update_everyone_hears_of_their_own_tools] OK")


class _AskLLM:
    """A CEO that asks, then completes with what it was last told."""

    def __init__(self) -> None:
        self.calls = 0

    async def model_name(self) -> str:
        return "ask"

    async def chat(self, messages, tools=None, **_kwargs):
        self.calls += 1
        if self.calls == 1:
            turn = tc("q", "ask_user", question="Red or blue?")
        else:
            turn = tc("c", "complete", report=str(messages[-1]["content"]))
        return {"content": "", "tool_calls": [turn]}


async def test_an_answer_given_while_paused_survives_a_stop(tmp_path: Path) -> None:
    """Paused with the CEO's question open, answered, then stopped: where the
    CEO held with the answer wasn't recorded ("paused" had been saved once
    already), so the resume asked the user for guidance instead."""
    from taskgenie.interaction import PromptBroker
    from taskgenie.runner import RunOptions, SessionManager

    with isolated(tmp_path):
        llm = _AskLLM()
        agent_module.LLM = llm  # type: ignore[assignment]
        broker = PromptBroker()
        first = SessionManager(
            broker=broker, console=quiet_console(), options=RunOptions()
        )
        try:
            active = first.start_new("paint it")
            sid = active.session_id
            await wait_for(lambda: broker.pending_for(sid) is not None)
            await first.pause(sid)
            await wait_for(lambda: active.hold == "paused")
            assert active.session.data.paused_runs == {}, "nobody was running"
            broker.reply(broker.pending_for(sid).id, "blue")  # type: ignore[union-attr]
            await wait_for(
                lambda: bool(Session.load(sid, agents=False).data.paused_runs)
            )
            assert active.hold == "paused" and llm.calls == 1
        finally:
            await first.shutdown()
        broker = PromptBroker()
        prompts = auto_answer(broker, [None])
        second = SessionManager(
            broker=broker, console=quiet_console(), options=RunOptions()
        )
        try:
            await asyncio.wait_for(second.resume(sid).wait(), 10)
        finally:
            await second.shutdown()
    assert [p.kind for p in prompts] == ["followup"], [p.data for p in prompts]
    assert "blue" in prompts[0].data["report"], prompts[0].data
    print("[an_answer_given_while_paused_survives_a_stop] OK")


async def test_a_pause_is_paused_only_once_its_on_disk(tmp_path: Path) -> None:
    """A pause whose save failed (a full disk) said "Paused ... nothing is
    lost" over an old save. It stays "pausing" and saves again."""
    from taskgenie import runner as runner_module
    from taskgenie import session as session_module
    from taskgenie.interaction import PromptBroker
    from taskgenie.runner import RunOptions, SessionManager

    write = session_module._atomic_write_text
    retry = runner_module.HOLD_SAVE_RETRY_SECONDS
    failed: list[Path] = []

    def full_disk(path: Path, text: str) -> None:
        failed.append(path)
        raise OSError(28, "No space left on device")

    with isolated(tmp_path):
        llm = TeamLLM()
        agent_module.LLM = llm  # type: ignore[assignment]
        manager = SessionManager(
            broker=PromptBroker(), console=quiet_console(), options=RunOptions()
        )
        runner_module.HOLD_SAVE_RETRY_SECONDS = 0.1
        try:
            active = manager.start_new("pause me")
            await wait_for(lambda: sum(llm.turns.values()) == 4)
            session_module._atomic_write_text = full_disk
            await manager.pause(active.session_id)
            llm.release.set()
            await wait_for(lambda: len(failed) >= 3)  # (it tries again)
            assert active.hold == "pausing" and active.finishing == 0, active.hold
            session_module._atomic_write_text = write
            await wait_for(lambda: active.hold == "paused")
            saved = Session.load(active.session_id)
            assert saved.data.paused_runs, "paused, but where isn't on disk"
        finally:
            session_module._atomic_write_text = write
            runner_module.HOLD_SAVE_RETRY_SECONDS = retry
            llm.release.set()
            await manager.shutdown()
    print("[a_pause_is_paused_only_once_its_on_disk] OK")


class _BlockedLeadLLM(_TreeLLM):
    """`_TreeLLM`, but Lead reports a blocker with Dev at work, and the CEO
    asks the user about it."""

    async def chat(self, messages, tools=None, **_kwargs):
        system = messages[0]["content"]
        who = "Lead" if "ROLE:Lead" in system else "CEO"
        if "ROLE:Dev" not in system:
            n = len(self.requests.get(who, []))
            if (who, n) in (("Lead", 2), ("CEO", 3)):
                self.requests[who].append([dict(m) for m in messages])
                call = (
                    tc("b", "report_blocker", reason="no key", needs="an API key")
                    if who == "Lead"
                    else tc("q", "ask_user", question="API key?")
                )
                return {"content": "", "tool_calls": [call]}
        return await super().chat(messages, tools)


async def test_a_blocked_managers_workers_resume_in_place(tmp_path: Path) -> None:
    """A blocked manager isn't running, but its workers are: at the pause
    Dev was between turns, and the resume left it "interrupted" (its manager
    hadn't "come back")."""
    from taskgenie.interaction import PromptBroker
    from taskgenie.runner import RESUMED_NOTE, RunOptions, SessionManager

    with isolated(tmp_path):
        llm = _BlockedLeadLLM()
        agent_module.LLM = llm  # type: ignore[assignment]
        broker = PromptBroker()
        first = SessionManager(
            broker=broker, console=quiet_console(), options=RunOptions()
        )
        try:
            active = first.start_new("build the tree")
            sid = active.session_id
            await wait_for(lambda: broker.pending_for(sid) is not None)
            await wait_for(lambda: len(llm.requests.get("Dev", [])) == 1)
            await first.pause(sid)
            llm.release.set()
            await wait_for(lambda: active.hold == "paused")
        finally:
            await first.shutdown()

        broker = PromptBroker()
        second = SessionManager(
            broker=broker, console=quiet_console(), options=RunOptions()
        )
        try:
            again = second.resume(sid)
            await wait_for(lambda: broker.pending_for(sid) is not None)
            await wait_for(lambda: len(llm.requests["Dev"]) == 2, timeout=4)
            org = again.org
            assert org is not None

            def status() -> dict[str, str]:
                return {a.name: a.status for a in list(org.agents.values())}

            await wait_for(lambda: status()["Dev"] == "done")
            assert status()["Lead"] == "blocked", status()
            lead = next(a for a in org.agents.values() if a.name == "Lead")
            unread = await again.call(lead._undelivered_results)
        finally:
            await second.shutdown()
    assert llm.requests["Dev"][1][-1] == {"role": "user", "content": RESUMED_NOTE}
    assert [r["report"] for r in unread.values()] == ["built"], unread
    print("[a_blocked_managers_workers_resume_in_place] OK")


def test_only_a_history_as_it_was_at_the_pause_resumes_in_place() -> None:
    """`restore_paused_history`: the waits it was in come back (their
    "interrupted" replies from the Stop dropped); between turns, nothing to
    make again; anything else -- a history that moved on, a call that wasn't
    a wait -- isn't touched, and the agent resumes the usual way."""
    from taskgenie.agent import Agent

    def call(cid: str, name: str) -> dict[str, Any]:
        return {
            "id": cid,
            "type": "function",
            "function": {"name": name, "arguments": "{}"},
        }

    def reply(cid: str, text: str = "ok") -> dict[str, Any]:
        return {"role": "tool", "tool_call_id": cid, "content": text}

    head = [{"role": "system", "content": "s"}, {"role": "user", "content": "task"}]
    batch = {
        "role": "assistant",
        "content": "",
        "tool_calls": [call("m", "message"), call("w", "await_results")],
    }

    def agent(messages: list[dict[str, Any]]) -> Agent:
        a = Agent.__new__(Agent)
        a.messages = messages
        return a

    # Waiting, saved at the pause (the message's reply in, the wait's not).
    a = agent([*head, batch, reply("m")])
    assert [c["id"] for c in a.restore_paused_history(4) or []] == ["w"]
    # ... then a Stop sealed the wait: dropped, the history as it was.
    a = agent([*head, batch, reply("m"), reply("w", "[interrupted: ...]")])
    assert [c["name"] for c in a.restore_paused_history(4) or []] == ["await_results"]
    assert len(a.messages) == 4
    # Between turns: nothing to make again.
    done = {"role": "assistant", "content": "", "tool_calls": [call("x", "write_file")]}
    assert agent([*head, done, reply("x")]).restore_paused_history(4) == []
    # Not as it was: moved on, a turn past the pause, a call that's no wait.
    assert agent([*head]).restore_paused_history(5) is None
    moved = agent([*head, done, reply("x"), {"role": "user", "content": "more"}])
    assert moved.restore_paused_history(4) is None and len(moved.messages) == 5
    assert agent([*head, done]).restore_paused_history(3) is None
    print("[only_a_history_as_it_was_at_the_pause_resumes_in_place] OK")


async def _async_tests(root: Path) -> None:
    await test_an_agent_holds_while_its_session_is_paused()
    await test_a_paused_session_finishes_its_turns_then_goes_on(root / "resume")
    await test_a_paused_session_stops_without_losing_anything(root / "stop")
    await test_what_changes_during_the_save_is_saved_too(root / "during")
    await test_the_model_is_free_while_a_job_runs(root / "job")
    await test_a_paused_session_resumes_in_place_after_a_restart(root / "in-place")
    await test_after_an_update_everyone_hears_of_their_own_tools(root / "tools")
    await test_an_answer_given_while_paused_survives_a_stop(root / "answer")
    await test_a_pause_is_paused_only_once_its_on_disk(root / "full")
    await test_a_blocked_managers_workers_resume_in_place(root / "blocked")


def main() -> int:
    test_only_a_history_as_it_was_at_the_pause_resumes_in_place()
    root = Path(tempfile.mkdtemp(prefix="tg-pause-"))
    asyncio.run(_async_tests(root))
    print("\nAll session pause tests passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
