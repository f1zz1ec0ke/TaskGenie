"""Talking to the CEO and agents talking to each other: the mailbox,
`await_results` waking for mail, `message` (to busy and idle agents),
`wait_for_messages`, `check_status`, `reply_to_user`, `stand_by`, the chat
timeline, and the hub routing what you type in the chat.

Standalone: `python -m tests.test_messaging`. No real model is used.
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
from taskgenie.agent import Agent
from taskgenie.archivist import is_instruction
from taskgenie.check import classify
from taskgenie.events import BUS, Event
from taskgenie.interaction import PromptBroker
from taskgenie.org import current_org
from taskgenie.prompts import NEVER_ANSWERED_NOTE
from taskgenie.result import RunResult
from taskgenie.viewmodel import ViewModel
from taskgenie.web.hub import CommandError, Connection, WebHub
from tests.fakes import FakeManager, ScriptLLM, reply
from tests.helpers import BusRecorder, install, isolated, make_team, tc


async def _wait_until(cond, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while not cond():
        if time.monotonic() > deadline:
            raise AssertionError("timed out")
        await asyncio.sleep(0.01)


async def test_await_results_wakes_for_mail_and_resumes() -> None:
    restore = install(ScriptLLM({}))
    try:
        ceo, mgr, _ = make_team()
        gate = asyncio.Event()

        async def work() -> RunResult:
            await gate.wait()
            return RunResult(kind="done", report="built it")

        task = asyncio.create_task(work())
        ceo.task_assignments["h1"] = task
        ceo.task_targets["h1"] = mgr.id
        waiting = asyncio.create_task(ceo._tool_await_results(["h1"]))
        await _wait_until(lambda: ceo.waiting_on == [mgr.id])
        assert ceo.post_user_message("how's it going?") == "when it next runs"
        result = await asyncio.wait_for(waiting, 2)
        assert (
            result["h1"]["status"] == "still_running"
            and result["h1"]["agent_name"] == "Eng"
        )
        assert result["_note"]["status"] == "woken" and ceo.waiting_on == []
        assert "h1" not in ceo._read_results

        ceo._deliver_mail()
        assert ceo.messages[-1]["content"] == (
            "[Message from the user, who is supervising this run]: how's it going?"
        )
        assert not ceo._mail_waiter().is_set(), "reading the mail clears the wake-up"
        gate.set()
        again = await asyncio.wait_for(ceo._tool_await_results(["h1"]), 2)
        saved = again["h1"].pop("report_saved", "")
        assert again == {"h1": {"status": "done", "report": "built it"}}, again
        assert saved.startswith("reports/h1-"), saved  # (kept in the CEO's scratch)
    finally:
        restore()
    print("[await_results_wakes_for_mail_and_resumes] OK")


async def test_message_a_busy_agent_wakes_it() -> None:
    restore = install(ScriptLLM({}))
    try:
        ceo, mgr, wkr = make_team()
        mgr.status = "working"
        mgr.task_assignments["h"] = asyncio.create_task(asyncio.sleep(3600))
        mgr.task_targets["h"] = wkr.id
        waiting = asyncio.create_task(mgr._tool_await_results(["h"]))
        await asyncio.sleep(0.05)
        out = await ceo._tool_message(mgr.id, "Where are you at?")
        assert "at their next step" in out
        partial = await asyncio.wait_for(waiting, 2)
        assert partial["h"]["status"] == "still_running"
        mgr._deliver_mail()
        assert mgr.messages[-1]["content"] == (
            f"[Message from CEO, your manager (id {ceo.id})]: Where are you at?"
        )
        # Answering back up, by "manager" (at work: it's the CEO's turn).
        ceo.status = "working"
        assert "Sent to CEO" in await mgr._tool_message("manager", "Half done.")
        assert ceo.inbox[-1]["from_id"] == mgr.id
        ceo._deliver_mail()
        assert ceo.messages[-1]["content"].startswith(
            "[Message from Eng, your direct report"
        )
        mgr.task_assignments["h"].cancel()
    finally:
        restore()
    print("[message_a_busy_agent_wakes_it] OK")


async def test_a_blocker_reaches_the_lead_as_mail() -> None:
    """`report_blocker` mails the manager, waking a wait it is in."""
    restore = install(
        ScriptLLM(
            {
                "Dev": lambda n, m: reply(
                    tc("b", "report_blocker", reason="no key", needs="a key")
                ),
            }
        )
    )
    try:
        _ceo, mgr, wkr = make_team()
        mgr.status = "working"
        mgr.task_assignments["h"] = asyncio.create_task(asyncio.sleep(3600))
        mgr.task_targets["h"] = wkr.id
        waiting = asyncio.create_task(mgr._tool_await_results(["h"]))
        await asyncio.sleep(0.05)
        res = await wkr.run("Do the thing")
        assert res.kind == "blocked", res.kind
        partial = await asyncio.wait_for(waiting, 2)
        assert partial["h"]["status"] == "still_running"
        assert len(mgr.inbox) == 1 and mgr.inbox[0]["from_id"] == wkr.id
        assert "no key" in mgr.inbox[0]["text"] and "a key" in mgr.inbox[0]["text"]
        mgr.task_assignments["h"].cancel()
    finally:
        restore()
    print("[a_blocker_reaches_the_lead_as_mail] OK")


async def test_message_an_idle_agent_gets_a_reply() -> None:
    """An idle agent is woken to answer; its report comes back as a reply.
    A reply never wakes anyone (no ping-pong)."""

    def script(who: str):
        def run(n: int, messages: list) -> dict[str, Any]:
            if who == "Eng":
                assert "You're between assignments" in messages[-1]["content"]
                return reply(tc("r", "complete", report="All four files are written."))
            raise AssertionError(f"{who} shouldn't run")

        return run

    restore = install(ScriptLLM({"Eng": script("Eng"), "CEO": script("CEO")}))
    try:
        ceo, mgr, _ = make_team()
        mgr.status = "done"
        out = await ceo._tool_message(mgr.id, "Did the files land?")
        assert "woken to answer" in out
        await _wait_until(lambda: bool(ceo.inbox))
        assert (
            ceo.inbox[0]["reply"]
            and ceo.inbox[0]["text"] == "All four files are written."
        )
        assert mgr.status == "done" and not mgr.side_tasks
        ceo._deliver_mail()
        assert ceo.messages[-1]["content"].startswith(
            "[Reply from Eng, your direct report"
        )
    finally:
        restore()
    print("[message_an_idle_agent_gets_a_reply] OK")


def _company() -> dict[str, Agent]:
    """CEO -> Audio, Eng (managers); Audio -> Music (a manager); Eng -> Dev."""

    def hire(name: str, role: str, parent: Agent, charter: str) -> Agent:
        a = Agent(
            name=name,
            role_type=role,
            system_prompt=f"You are {name}, a {role} hired by {parent.name}.\n\n"
            f"Charter:\n---\n{charter}\n---\n",
            parent=parent,
            depth=parent.depth + 1,
        )
        parent.children.append(a)
        return a

    ceo = Agent(name="CEO", role_type="ceo", system_prompt="CEO of TaskGenie")
    audio = hire("Audio", "manager", ceo, "Owns the game's audio: engine sound, music.")
    eng = hire("Eng", "manager", ceo, "Owns the game engine and the build.")
    music = hire("Music", "manager", audio, "Owns the soundtrack.")
    dev = hire("Dev", "worker", eng, "Writes physics.js.")
    return {a.name: a for a in (ceo, audio, eng, music, dev)}


def test_leads_message_any_lead() -> None:
    restore = install(ScriptLLM({}))
    try:
        c = _company()
        # A lead deep in one department reaches a director in another.
        assert c["Music"]._resolve_recipient(c["Eng"].id) is c["Eng"]
        assert c["Eng"]._resolve_recipient("Music") is c["Music"]  # (by name)
        # Workers keep their own chain; the CEO is reached through it.
        refused = c["Dev"]._resolve_recipient(c["Audio"].id)
        assert isinstance(refused, str) and "ask your manager" in refused, refused
        refused = c["Music"]._resolve_recipient(c["CEO"].id)
        assert isinstance(refused, str) and "own chain" in refused, refused
        assert c["Audio"]._resolve_recipient("manager") is c["CEO"]
        # A lead's worker isn't another lead's to message.
        assert isinstance(c["Audio"]._resolve_recipient(c["Dev"].id), str)
        # Who's who: the other leads, what they own.
        listing = c["Music"]._tool_directory()
        assert "Eng (id" in listing and "engine and the build" in listing, listing
        assert "Audio (id" in listing and "CEO (id" not in listing, listing
        assert "Dev" not in listing and "Music (id" not in listing, listing
        only = c["Music"]._tool_directory(query="build")
        assert "Eng (id" in only and "Audio (id" not in only, only
        # The mail says who it's from.
        label = c["Eng"]._mail_label({"from_id": c["Music"].id, "from_name": "Music"})
        assert "a lead in another team" in label, label
    finally:
        restore()
    print("[leads_message_any_lead] OK")


async def test_mail_wakes_an_idle_lead_whoever_sends_it() -> None:
    """A company where everyone was answering someone couldn't wake an idle
    lead: a run that mail had started woke nobody but its own team. Nine
    messages waited for that lead to be given work."""

    def lead(name: str, peer: str):
        def run(n: int, messages: list) -> dict[str, Any]:
            if n == 0:
                return reply(tc("m", "message", to=peer, text="Which engine?"))
            if n == 1:
                return reply(tc("w", "wait_for_messages", seconds=5))
            assert "[Reply from Eng, a lead" in messages[-1]["content"], messages[-1]
            return reply(tc("c", "complete", report=f"{name} asked: Eng says V8."))

        return run

    def eng(n: int, messages: list) -> dict[str, Any]:
        assert "Audio is waiting for your answer" in messages[-1]["content"]
        return reply(tc("c", "complete", report="V8."))

    restore = install(ScriptLLM({"Audio": lead("Audio", "Eng"), "Eng": eng}))
    try:
        team = _company()
        for name in ("Audio", "Eng", "Music", "Dev"):
            team[name].status = "done"
        out = await team["CEO"]._tool_message(team["Audio"].id, "Which engine?")
        assert "idle and have been woken" in out, out
        await _wait_until(lambda: bool(team["CEO"].inbox))
        assert team["CEO"].inbox[0]["text"] == "Audio asked: Eng says V8."
        assert team["Eng"].status == "done" and not team["Eng"].inbox
    finally:
        restore()
    print("[mail_wakes_an_idle_lead_whoever_sends_it] OK")


async def test_two_agents_cant_wake_each_other_forever() -> None:
    """Each run mail starts thanks the other, who's idle by then. It ends,
    and the last one is told not to wait."""
    told: list[str] = []

    def polite(peer: str):
        async def run(n: int, messages: list) -> dict[str, Any]:
            # (This run's: a reply may have come since.)
            said = next(
                m
                for m in reversed(messages)
                if m["role"] == "tool" or "You're between" in str(m["content"])
            )
            if said["role"] == "tool":
                told.append(said["content"])
                return reply(tc(f"c{n}", "complete", report="Done."))
            await _wait_until(lambda: not team[peer]._busy())
            return reply(tc(f"m{n}", "message", to=peer, text="Thank you!"))

        return run

    llm = ScriptLLM({"Audio": polite("Eng"), "Eng": polite("Audio")})
    restore = install(llm)
    try:
        team = _company()
        for name in ("Audio", "Eng"):
            team[name].status = "done"
        await team["CEO"]._tool_message(team["Eng"].id, "Thank Audio for me.")
        await _wait_until(lambda: bool(told) and "Left for" in told[-1])
        await _wait_until(lambda: not any(a._busy() for a in team.values()))
        runs = sum(llm.turns.values()) // 2
        assert runs <= 1 + agent_module._MAX_MAIL_HOPS, (runs, told)
        assert "Don't send it again" in told[-1], told
        # What waits for the last one is read when it next works, and a
        # message from someone at work wakes it as ever.
        waits = next(a for a in team.values() if a.inbox and a.role_type != "ceo")
        out = await team["CEO"]._tool_message(waits.id, "Still there?")
        assert "woken" in out, out
        await _wait_until(lambda: not waits.inbox and not waits._busy())
    finally:
        restore()
    print("[two_agents_cant_wake_each_other_forever] OK")


async def test_two_agents_dont_just_talk_forever() -> None:
    """A lead at work thanks its worker for each answer. The worker, idle, is
    woken to answer; the answer is mail to read before the lead may end its
    task; it answers that. Hundreds of turns, and its task never ended."""
    from taskgenie.agent import _MAX_TALK

    refused: list[str] = []

    def eng(n: int, messages: list) -> dict[str, Any]:
        last = str(messages[-1]["content"])
        if last.startswith("[error] Not sent"):
            refused.append(last)
        elif n == 0 or last.startswith("[Reply from"):
            return reply(tc(f"m{n}", "message", to=dev.id, text="Thanks!"))
        elif "still working on an answer" in last:
            return reply(tc(f"w{n}", "wait_for_messages", seconds=5))
        return reply(tc(f"c{n}", "complete", report="It's built."))

    welcome = lambda n, m: reply(tc(f"d{n}", "complete", report="You're welcome!"))
    llm = ScriptLLM({"Eng": eng, "Dev": welcome})
    restore = install(llm)
    try:
        ceo, mgr, dev = make_team()
        result = await asyncio.wait_for(mgr.run("Build it"), 20)
        assert result.report == "It's built.", result
        assert llm.turns["Dev"] == _MAX_TALK and len(refused) == 1, llm.turns
        assert classify(refused[0]) == "only_talk", refused

        # Work by either of them, and they may talk again.
        assert "Not sent" in await mgr._tool_message(dev.id, "One more thing")
        await dev._execute_tool("list_workspace", {})
        assert "Sent to" in await mgr._tool_message(dev.id, "One more thing")
        # (And the count is of one pair.)
        assert "Sent to" in await mgr._tool_message("manager", "It's built")
        await _wait_until(lambda: not any(a._busy() for a in (ceo, mgr, dev)))
    finally:
        restore()
    print("[two_agents_dont_just_talk_forever] OK")


async def test_mail_that_comes_as_a_run_ends_is_answered() -> None:
    """After its last look at its mail, before its run is over: the sender
    was told "at their next step", and there wasn't one."""

    def dev(n: int, messages: list) -> dict[str, Any]:
        if n == 0:
            return reply(tc("c", "complete", report="Written."))
        assert "Is it fast?" in messages[-1]["content"], messages[-1]
        return reply(tc("d", "complete", report="60 fps."))

    restore = install(ScriptLLM({"Dev": dev}))
    try:
        _ceo, mgr, wkr = make_team()
        drain, sent = wkr._drain_pending_assignments, []

        async def late() -> None:
            if not sent:
                sent.append(await mgr._tool_message(wkr.id, "Is it fast?"))
            await drain()

        wkr._drain_pending_assignments = late  # type: ignore[method-assign]
        handle = mgr._tool_assign(wkr.id, "write physics.js")["task_handle"]
        result = await mgr.task_assignments[handle]
        assert result.report == "Written." and "at their next step" in sent[0], sent
        await _wait_until(lambda: bool(mgr.inbox))
        assert mgr.inbox[0]["reply"] and mgr.inbox[0]["text"] == "60 fps."
        assert wkr.status == "done" and wkr.current_task == "write physics.js"
    finally:
        restore()
    print("[mail_that_comes_as_a_run_ends_is_answered] OK")


async def test_a_message_left_unanswered_is_closed_before_the_next_task() -> None:
    """An idle agent woken to answer, and stopped before it did, got its next
    task right after "do only what the message asks, then call `complete`"
    (user messages in a row reach the server as one): it answered, and
    nothing of the task was done. However far it had come, and however it
    was stopped: a kill included."""
    stuck = asyncio.Event()
    looks_first = False
    fails = False

    async def eng(_n: int, messages: list) -> Any:
        if fails:
            raise RuntimeError("the server is gone")
        last = str(messages[-1]["content"])
        if "How is it going?" in last and looks_first:
            return reply(tc("s", "check_status"))
        if "And now?" not in last and not last.startswith(("Build", "Test")):
            stuck.set()
            await asyncio.sleep(60)
        return reply(tc("c", "complete", report="ok"))

    def said(agent: Agent) -> list[str]:
        return [m["content"] for m in agent.messages if m["role"] == "user"]

    restore = install(ScriptLLM({"Eng": eng}))
    try:
        for looks_first in (False, True):
            _ceo, mgr, _dev = make_team()
            stuck.clear()
            mgr.post_user_message("How is it going?")
            await asyncio.wait_for(stuck.wait(), 5)
            # (What a kill leaves on disk: no `finally` ran.)
            Agent.bulk_load({mgr.id: json.loads(json.dumps(mgr.to_dict()))})
            killed = current_org().agents[mgr.id]
            for t in list(mgr.side_tasks):
                t.cancel()
            await asyncio.gather(*mgr.side_tasks, return_exceptions=True)
            for agent in (mgr, killed):
                for task in ("Build the engine", "Test it"):
                    assert (await agent.run(task)).kind == "done"
                texts = said(agent)
                assert "How is it going?" in texts[0] and "`complete`" in texts[0]
                assert texts[1:] == [NEVER_ANSWERED_NOTE, "Build the engine", "Test it"]
        assert not is_instruction({"role": "user", "content": NEVER_ANSWERED_NOTE})

        # One it did answer needs none; one its model failed at does.
        mgr.post_user_message("And now?")
        await _wait_until(lambda: not mgr._busy())
        await mgr.run("Build more")
        assert said(mgr)[-1] == "Build more"
        assert said(mgr).count(NEVER_ANSWERED_NOTE) == 1, said(mgr)
        fails = True
        mgr.post_user_message("And now?")
        await _wait_until(lambda: not mgr._busy())
        fails = False
        await mgr.run("Test more")
        assert said(mgr)[-2:] == [NEVER_ANSWERED_NOTE, "Test more"], said(mgr)
    finally:
        restore()
    print("[a_message_left_unanswered_is_closed_before_the_next_task] OK")


async def test_the_user_wakes_an_idle_agent_too() -> None:
    def eng(n: int, messages: list) -> dict[str, Any]:
        assert "the user is waiting for your answer" in messages[-1]["content"]
        return reply(tc("c", "complete", report="Two files left."))

    restore, bus = install(ScriptLLM({"Eng": eng})), BusRecorder()
    try:
        ceo, mgr, wkr = make_team()
        mgr.status = "done"
        assert mgr.post_user_message("How far?").startswith("now")
        await _wait_until(lambda: not mgr._busy())
        # Said on the user's behalf, it wakes nobody; and the CEO's turns are
        # its session's to start.
        assert wkr.post_notice("Dev was fired.") == "when it next runs"
        assert ceo.post_user_message("And you?") == "when it next runs"
        vm = bus.projection()
        assert mgr.status == "done" and not mgr.inbox
        said = [(c["kind"], c.get("name"), c["text"]) for c in vm.chat]
        assert ("ceo", "Eng", "Two files left.") in said, said
        assert vm.agents[mgr.id].inbox_pending == 0
    finally:
        bus.close()
        restore()
    print("[the_user_wakes_an_idle_agent_too] OK")


async def test_who_may_message_whom() -> None:
    restore = install(ScriptLLM({}))
    try:
        ceo, mgr, wkr = make_team()
        other = Agent(
            name="Docs", role_type="manager", system_prompt="m", parent=ceo, depth=1
        )
        ceo.children.append(other)
        # Leads reach any lead; a worker stays in its chain.
        other.status = "working"
        assert "Sent to Docs" in await mgr._tool_message(other.id, "hi")
        assert "isn't in your team" in await wkr._tool_message(other.id, "hi")
        assert "no manager" in await ceo._tool_message("manager", "hi")
        assert "no agent" in await ceo._tool_message("nobody-1", "hi")
        wkr.status = "working"
        assert "Sent to Dev" in await ceo._tool_message(wkr.id, "skip-level hello")
        mgr.status = "working"
        assert "Sent to Eng" in await wkr._tool_message("manager", "a question")
        assert "empty" in await wkr._tool_message("manager", "  ")
    finally:
        restore()
    print("[who_may_message_whom] OK")


async def test_wait_for_messages() -> None:
    restore = install(ScriptLLM({}))
    try:
        _ceo, mgr, wkr = make_team()
        assert await wkr._tool_wait_for_messages(1) == "No messages arrived in 1s."
        waiting = asyncio.create_task(wkr._tool_wait_for_messages(30))
        await asyncio.sleep(0.05)
        wkr.status = "working"
        await mgr._tool_message(wkr.id, "Use tabs, not spaces.")
        assert "arrived" in await asyncio.wait_for(waiting, 2)
    finally:
        restore()
    print("[wait_for_messages] OK")


def test_check_status_reads_the_live_team() -> None:
    restore = install(ScriptLLM({}))
    try:
        ceo, mgr, wkr = make_team()
        mgr._set_status("working", task="Build the engine")
        mgr.current_task = "Build the engine"
        mgr.waiting_on = [wkr.id]
        mgr.last_said = "Waiting for Dev."
        wkr._set_status("working")
        wkr.current_task = "Write physics.py"
        wkr.last_tool = ("write_workspace", time.time() - 5, "path=physics.py")
        wkr.inbox.append({"text": "x", "ts": 0})
        out = ceo._tool_check_status()
        assert "2 in scope: 2 working" in out, out
        assert (
            "Eng (manager" in out
            and 'task: "Build the engine"' in out
            and "waiting on Dev" in out
        )
        assert "  - Dev (worker" in out and "write_workspace(path=physics.py)" in out
        assert "1 unread message" in out and 'last said: "Waiting for Dev."' in out
        shallow = ceo._tool_check_status(depth=1)
        assert "Dev (worker" not in shallow and "team: 1 working" in shallow
        assert "isn't in your team" in mgr._tool_check_status([ceo.id])
        assert "no team" in wkr._tool_check_status()
    finally:
        restore()
    print("[check_status_reads_the_live_team] OK")


async def test_reply_to_user_and_stand_by() -> None:
    def ceo_script(n: int, _m: list) -> dict[str, Any]:
        if n == 0:
            return reply(tc("a", "reply_to_user", text="All good so far."))
        return reply(tc("b", "stand_by", note="just chatting"))

    restore = install(ScriptLLM({"CEO": ceo_script}))
    queue = BUS.subscribe()
    try:
        ceo, _mgr, _ = make_team()
        result = await ceo.run("USER FOLLOW-UP: everything ok?")
        assert result.kind == "standby" and ceo.status == "idle"
        chats = []
        while not queue.empty():
            ev = queue.get_nowait()
            if ev.kind == "chat":
                chats.append(ev.data)
        assert chats == [{"role": "ceo", "text": "All good so far."}]
    finally:
        BUS.unsubscribe(queue)
        restore()
    print("[reply_to_user_and_stand_by] OK")


async def test_stand_by_waits_for_running_work() -> None:
    def ceo_script(n: int, messages: list) -> dict[str, Any]:
        if n == 0:
            return reply(tc("a", "stand_by"))
        if n == 1:
            assert "still running" in messages[-1]["content"]
            return reply(tc("b", "complete", report="ok"))
        # (`complete` asks too, once: it would stop that work.)
        assert "still going on" in messages[-1]["content"]
        return reply(tc("c", "complete", report="ok"))

    restore = install(ScriptLLM({"CEO": ceo_script}))
    try:
        ceo, mgr, _ = make_team()
        ceo.task_assignments["h"] = asyncio.create_task(asyncio.sleep(3600))
        ceo.task_targets["h"] = mgr.id
        result = await ceo.run("USER FOLLOW-UP: hi?")
        assert result.kind == "done"
    finally:
        restore()
    print("[stand_by_waits_for_running_work] OK")


def test_resume_after_a_stand_by_turn() -> None:
    from taskgenie.runner import plan_resume
    from taskgenie.session import Session

    root = Path(tempfile.mkdtemp(prefix="tg-standby-"))
    from taskgenie.config import CONFIG

    saved = CONFIG.data_dir
    object.__setattr__(CONFIG, "data_dir", str(root))
    try:
        session = Session.create("task")
        session.mark_done("# The report")
        session.mark_followup("how did it go?")
        session.mark_standby("answered a question")
        plan = plan_resume(session)
        assert plan.kind == "followup" and plan.data["report"] == "# The report", plan
    finally:
        object.__setattr__(CONFIG, "data_dir", saved)
    print("[resume_after_a_stand_by_turn] OK")


async def test_firing_stops_a_reply_and_wakes_run_downhill() -> None:
    started: list[str] = []

    def script(who: str):
        async def slow(n: int, messages: list) -> dict[str, Any]:
            started.append(who)
            if who == "Eng" and n == 0:
                # Woken to answer the CEO: asks its own (idle) worker.
                dev = next(a for a in current_org().agents.values() if a.name == "Dev")
                return reply(tc("m", "message", to=dev.id, text="status?"))
            await asyncio.sleep(3600)
            raise AssertionError("unreachable")

        return slow

    restore = install(ScriptLLM({"Eng": script("Eng"), "Dev": script("Dev")}))
    try:
        ceo, mgr, wkr = make_team()
        mgr.status = wkr.status = "done"
        await ceo._tool_message(mgr.id, "How are things?")
        await _wait_until(lambda: "Dev" in started)
        assert wkr._in_reply_run, "a manager answering may wake its own team"
        ceo._tool_fire(mgr.id, "reorg")
        await _wait_until(lambda: not mgr.side_tasks and not wkr.side_tasks)
        assert mgr.status == "fired" and wkr.status == "fired"
        assert any(
            "Eng was stopped before answering: they were fired" in m["text"]
            for m in ceo.inbox
        )
    finally:
        restore()
    print("[firing_stops_a_reply_and_wakes_run_downhill] OK")


def test_mail_is_not_pinned_as_the_task() -> None:
    assert is_instruction({"role": "user", "content": "Build a game"})
    assert not is_instruction(
        {"role": "user", "content": "[Message from the user, ...]: hi"}
    )
    assert not is_instruction(
        {"role": "user", "content": "[Reply from Eng (id x)]: done"}
    )
    print("[mail_is_not_pinned_as_the_task] OK")


def test_inbox_senders_survive_a_save() -> None:
    restore = install(ScriptLLM({}))
    try:
        ceo, mgr, _ = make_team()
        ceo.inbox.append(
            {
                "text": "hi",
                "ts": 1.0,
                "from_id": mgr.id,
                "from_name": "Eng",
                "reply": True,
            }
        )
        ceo.inbox.append({"text": "old style", "ts": 2.0})
        saved = json.loads(
            json.dumps({a.id: a.to_dict() for a in current_org().agents.values()})
        )
        Agent.bulk_load(saved)
        back = current_org().agents[ceo.id]
        back._deliver_mail()
        text = back.messages[-1]["content"]
        assert (
            text.startswith("[Reply from Eng, your direct report")
            and "supervising this run]: old style" in text
        )
    finally:
        restore()
    print("[inbox_senders_survive_a_save] OK")


def test_the_view_knows_who_is_awaiting_others() -> None:
    """The chat status says "3 working, 1 active": an agent in
    `await_results` or `wait_for_messages` is working, not active; the
    flag ends with the call, when it stops working, and in a checkpoint."""
    vm = ViewModel("s")

    def ev(kind: str, aid: str, **data: Any) -> None:
        vm.apply(Event(kind, aid, aid.upper(), data=data, ts=1.0))

    for aid in ("lead", "dev", "pm"):
        ev("spawn", aid, role_type="manager", parent_id=None)
        ev("state", aid, status="working")
    ev("tool_call", "lead", tool="await_results", args={})  # (no handles: all)
    ev("tool_call", "pm", tool="wait_for_messages", args={"timeout": 60})
    ev("tool_call", "dev", tool="exec_code", args={"code": "1"})

    def awaiting() -> set[str]:
        return {a for a, v in vm.agents.items() if v.summary()["awaiting"]}

    assert awaiting() == {"lead", "pm"}, awaiting()
    again = ViewModel.from_state(json.loads(json.dumps(vm.to_state())))
    assert {a for a, v in again.agents.items() if v.awaiting} == {"lead", "pm"}
    ev("tool_result", "lead", tool="await_results", result="{}")
    ev("state", "pm", status="done")
    assert awaiting() == set(), awaiting()
    print("[the_view_knows_who_is_awaiting_others] OK")


def test_the_chat_timeline() -> None:
    vm = ViewModel("s1")
    vm.apply(Event("spawn", "ceo", "CEO", data={"role_type": "ceo", "depth": 0}))
    vm.apply(
        Event(
            "spawn",
            "m",
            "Eng",
            data={"role_type": "manager", "depth": 1, "parent_id": "ceo"},
        )
    )
    vm.apply(
        Event(
            "spawn",
            "w",
            "Dev",
            data={"role_type": "worker", "depth": 2, "parent_id": "m"},
        )
    )
    vm.take_changes()
    vm.apply(
        Event(
            "chat",
            "session",
            "Session",
            data={"role": "user", "text": "Build it", "prompt_kind": "task"},
        )
    )
    vm.apply(
        Event("hire", "ceo", "CEO", data={"child_name": "Eng", "role_type": "manager"})
    )
    vm.apply(
        Event(
            "user_message",
            "ceo",
            "CEO",
            data={"text": "how's it going?", "delivered": False},
        )
    )
    vm.apply(
        Event("tool_call", "ceo", "CEO", data={"tool": "check_status", "args": {}})
    )
    vm.apply(
        Event(
            "mail",
            "ceo",
            "CEO",
            data={"to_id": "m", "to_name": "Eng", "text": "status?"},
        )
    )
    vm.apply(
        Event(
            "mail",
            "m",
            "Eng",
            data={"to_id": "ceo", "to_name": "CEO", "text": "half", "reply": False},
        )
    )
    vm.apply(
        Event(
            "mail",
            "m",
            "Eng",
            data={"to_id": "w", "to_name": "Dev", "text": "internal"},
        )
    )
    vm.apply(Event("chat", "ceo", "CEO", data={"role": "ceo", "text": "Half done."}))
    vm.apply(
        Event("user_message", "w", "Dev", data={"text": "psst", "delivered": False})
    )
    vm.apply(
        Event(
            "question",
            "ceo",
            "CEO",
            data={"question": "Red or blue?", "options": ["red", "blue"]},
        )
    )
    vm.apply(Event("report", "session", "Session", data={"report": "# Done"}))
    kinds = [(e["kind"], e.get("text")) for e in vm.chat]
    assert kinds == [
        ("user", "Build it"),
        ("system", "CEO hired Eng as manager"),
        ("user", "how's it going?"),
        ("system", "CEO is checking on the team"),
        ("mail", "status?"),
        ("mail", "half"),
        ("ceo", "Half done."),
        ("user", "psst"),
        ("question", "Red or blue?"),
        ("report", "# Done"),
    ], kinds
    assert vm.chat[7]["to_name"] == "Dev", "a message to someone else says who"
    assert vm.agents["m"].inbox_pending == 1
    vm.apply(Event("mail_read", "m", "Eng", data={"count": 1}))
    assert vm.agents["m"].inbox_pending == 0
    changes = vm.take_changes()
    assert len(changes["chat"]) == 10 and vm.take_changes() is None
    assert len(vm.snapshot()["chat"]) == 10
    again = ViewModel.from_state(json.loads(json.dumps(vm.to_state())))
    assert list(again.chat) == list(vm.chat)
    print("[the_chat_timeline] OK")


async def test_the_chat_box_routes_by_state(tmp_path: Path) -> None:
    with isolated(tmp_path):
        manager = FakeManager()
        broker = PromptBroker()
        hub = WebHub(manager, broker, mode="serve", server_info={})
        conn = Connection(None)  # type: ignore[arg-type]
        # No session yet: it starts one.
        out = await hub._chat_send(conn, {"text": "Build a game"})
        assert out["routed"] == "started" and manager.started == [
            ("Build a game", None)
        ]
        assert conn.session_id == "s-new"
        # Running: a message to the CEO.
        active = manager.sessions["s-new"]
        ceo = Agent(name="CEO", role_type="ceo", system_prompt="c", org=active.org)
        active.ceo = ceo
        hub.open_view("s-new", {})
        out = await hub._chat_send(conn, {"text": "how's it going?"})
        assert out["routed"] == "message" and ceo.inbox[-1]["text"] == "how's it going?"
        # A question open: it's the answer.
        from taskgenie.events import SESSION_ID

        async def ask() -> str | None:
            SESSION_ID.set("s-new")
            return await broker.ask("question", {"question": "Red or blue?"})

        asking = asyncio.create_task(ask())
        await asyncio.sleep(0.01)
        assert (await hub._chat_send(conn, {"text": "blue"}))["routed"] == "question"
        assert await asking == "blue"
        # An ended session: refused, not a new session by accident.
        active.running = False
        try:
            await hub._chat_send(conn, {"text": "hello?"})
            raise AssertionError("an ended session can't be chatted to")
        except CommandError as e:
            assert "ended" in str(e)
    print("[the_chat_box_routes_by_state] OK")


async def _async_tests(root: Path) -> None:
    await test_await_results_wakes_for_mail_and_resumes()
    await test_message_a_busy_agent_wakes_it()
    await test_a_blocker_reaches_the_lead_as_mail()
    await test_message_an_idle_agent_gets_a_reply()
    await test_mail_wakes_an_idle_lead_whoever_sends_it()
    await test_two_agents_cant_wake_each_other_forever()
    await test_two_agents_dont_just_talk_forever()
    await test_mail_that_comes_as_a_run_ends_is_answered()
    await test_a_message_left_unanswered_is_closed_before_the_next_task()
    await test_the_user_wakes_an_idle_agent_too()
    await test_who_may_message_whom()
    test_leads_message_any_lead()
    await test_wait_for_messages()
    await test_reply_to_user_and_stand_by()
    await test_stand_by_waits_for_running_work()
    await test_firing_stops_a_reply_and_wakes_run_downhill()
    (root / "route").mkdir()
    await test_the_chat_box_routes_by_state(root / "route")


def main() -> int:
    root = Path(tempfile.mkdtemp(prefix="tg-msg-"))
    asyncio.run(_async_tests(root))
    test_check_status_reads_the_live_team()
    test_mail_is_not_pinned_as_the_task()
    test_resume_after_a_stand_by_turn()
    test_inbox_senders_survive_a_save()
    test_the_view_knows_who_is_awaiting_others()
    test_the_chat_timeline()
    print("\nAll messaging tests passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
