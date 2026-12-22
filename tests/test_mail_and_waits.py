"""Mail between agents, and what waits for it: an answer is waited for before
a turn ends, a message typed at any moment reaches the agent it's for, and
answering one leaves the agent's own task as it was.

Standalone: `python -m tests.test_mail_and_waits`. No model is used.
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
from taskgenie.events import BUS, SESSION_ID, Event
from taskgenie.interaction import PromptBroker
from taskgenie.org import current_org
from taskgenie.runner import (
    RunOptions,
    SessionManager,
    SessionRunner,
    cancel_tree_tasks,
    interrupted_resume_note,
)
from taskgenie.viewmodel import ViewModel
from taskgenie.web.hub import Connection, WebHub
from tests.fakes import FakeManager, ScriptLLM, reply
from tests.helpers import (
    BusRecorder,
    ThreadEvent,
    install,
    isolated,
    make_team,
    quiet_console,
    restore_config,
    set_config,
    tc,
    wait_for,
)

# -- answering, and back to work ----------------------------------------------------


async def test_answering_leaves_a_blocked_manager_and_its_team_alone() -> None:
    def eng(n: int, messages: list) -> dict[str, Any]:
        if "you're blocked: needs the API key" in messages[-1]["content"]:
            return reply(
                tc("r", "complete", report="Waiting on the key; Dev is on it.")
            )
        raise AssertionError("only the answer run talks")

    restore = install(ScriptLLM({"Eng": eng}))
    try:
        ceo, mgr, dev = make_team()
        work_task = asyncio.ensure_future(asyncio.sleep(3600))
        mgr.task_assignments["h"] = work_task
        mgr.task_targets["h"] = dev.id
        mgr._set_status("blocked", reason="needs the API key")
        mgr.blocker_reason = "needs the API key"
        mgr.current_task = "Ship the API"
        dev._set_status("working")
        await ceo._tool_message(mgr.id, "Any progress?")
        await wait_for(lambda: bool(ceo.inbox))
        assert "Dev is on it" in ceo.inbox[0]["text"]
        assert not work_task.done(), "the team's work was cancelled"
        assert mgr.status == "blocked" and mgr.current_task == "Ship the API"
        assert mgr.blocker_reason == "needs the API key"
        assert dev.status == "working"
        work_task.cancel()
    finally:
        restore()
    print("[answering_leaves_a_blocked_manager_and_its_team_alone] OK")


async def test_back_to_its_task_after_answering() -> None:
    def eng(n: int, messages: list) -> dict[str, Any]:
        return reply(tc("c", "complete", report="answered"))

    restore = install(ScriptLLM({"Eng": eng}))
    queue = BUS.subscribe()
    try:
        _ceo, mgr, _dev = make_team()
        mgr.current_task = "build the engine"
        mgr.status = "idle"
        await mgr.run("[Message from the user]: how's it going?", answering=True)
        vm = ViewModel(None)
        vm.apply(
            Event("spawn", mgr.id, "Eng", data={"role_type": "manager", "depth": 1})
        )
        while not queue.empty():
            event = queue.get_nowait()
            if event.agent_id == mgr.id:
                vm.apply(event, force=True)
        assert vm.agents[mgr.id].task == "build the engine", vm.agents[mgr.id].task
    finally:
        BUS.unsubscribe(queue)
        restore()
    print("[back_to_its_task_after_answering] OK")


async def test_a_reply_carries_its_follow_ups_and_status() -> None:
    """What an agent suggests while answering (a TOOL REQUEST) went
    nowhere; and saved mid-reply, a finished manager came back
    "interrupted" and its finished work was assigned again."""
    team: dict[str, Any] = {}
    seen: list[str] = []

    def eng(turn: int, messages: list) -> Any:
        seen.append(team["mgr"].to_dict()["status"])  # a save, mid-reply
        return reply(
            tc(
                "f",
                "suggest_follow_up",
                what_is_needed="TOOL REQUEST: ffmpeg",
                rationale="video",
                who_should_do_it="operator",
            ),
            tc("c", "complete", report="here's the status"),
        )

    restore = install(ScriptLLM({"Eng": eng}))
    try:
        ceo, mgr, _dev = make_team()
        team["mgr"] = mgr
        mgr._set_status("done")
        got: list[str] = []
        ceo.receive_mail = lambda text, sender, reply=False: got.append(text) or ""  # type: ignore[method-assign]
        mgr._start_reply_run({"text": "status?", "seq": 1, "from_id": ceo.id})
        for _ in range(100):
            await asyncio.sleep(0.02)
            if got:
                break
        assert got and "TOOL REQUEST: ffmpeg" in got[0], got
        assert seen == ["done"], seen  # saved as the status it goes back to
        assert mgr.status == "done"
    finally:
        restore()
    print("[a_reply_carries_its_follow_ups_and_status] OK")


async def _unfinished(lead: Agent, agent: Agent, how: str) -> str:
    """`agent`, given a task by its lead that ends before it's finished;
    returns its handle."""
    lead.status = "working"  # (a blocker doesn't wake it: it would answer)
    said = await lead._execute_tool(
        "assign", {"agent_id": agent.id, "task": "Write the parser", **_ITEM}
    )
    handle = str(said["task_handle"])
    if how == "interrupted":
        await asyncio.sleep(0.02)  # (it's at its model)
        lead.task_assignments[handle].cancel()
    await wait_for(lambda: not agent._busy())
    assert agent.status == how, agent.status
    assert len(lead.inbox) == (how == "blocked"), lead.inbox
    lead.inbox.clear()
    lead.status = "idle"
    return handle


_ITEM = {"deliverables": ["d1"]}


async def test_a_message_can_finish_an_unfinished_task() -> None:
    """Told "go on with it", an agent that had been interrupted (or given the
    key it was blocked for) did, and completed: back to interrupted it went, as
    after any answer, and the CEO was told at the next resume to assign finished
    work again."""
    now = {"how": ""}
    asked: list[str] = []

    def dev(n: int, messages: list) -> Any:
        said = messages[-1]["content"]
        if said == "Write the parser":
            if now["how"] == "error":
                raise ValueError("no such model")
            if now["how"] == "blocked":
                return reply(tc("b", "report_blocker", reason="no key", needs="a key"))
            if now["how"] == "exhausted":
                return reply(tc(f"n{n}", "list_workspace"))
            return asyncio.sleep(3600)
        asked.append(said)
        return reply(
            tc("c", "complete", report="It parses everything.", task_finished=True)
        )

    def eng(n: int, messages: list) -> Any:
        raise AssertionError("its lead isn't woken: nothing is asked of it")

    for how in ("interrupted", "restart", "error", "exhausted", "blocked"):
        for sender in ("lead", "user", "CEO"):
            now["how"] = how
            asked.clear()
            restore = install(ScriptLLM({"Dev": dev, "Eng": eng}))
            bus, saved = BusRecorder(), set_config(max_turns_per_agent=1)
            try:
                ceo, mgr, worker = make_team()
                await mgr._execute_tool("deliverables", {"add": ["Parser"]})
                ended = "interrupted" if how == "restart" else how
                handle = await _unfinished(mgr, worker, ended)
                files = ["src/lexer.py"]
                worker._run_files = set(files)
                if how == "restart":
                    team, files = (ceo, mgr, worker), []  # (those aren't saved)
                    saves = json.loads(json.dumps({a.id: a.to_dict() for a in team}))
                    Agent.bulk_load(saves)
                    ceo, mgr, worker = (current_org().agents[a.id] for a in team)
                item = mgr.deliverables.items["d1"]
                assert item.state == ("blocked" if how == "blocked" else "stopped")
                if ended != "interrupted":  # (its lead has read how it ended)
                    await mgr._tool_await_results([handle])
                if sender == "user":
                    worker.post_user_message("Go on with the parser.")
                else:
                    who = mgr if sender == "lead" else ceo
                    await who._tool_message(worker.id, "Go on with the parser.")
                await wait_for(lambda: not worker._busy() and worker.status != ended)  # noqa: B023
                case = (how, sender)
                assert len(asked) == 1 and '"Write the parser"' in asked[0], asked
                why = "you're blocked: no key" if how == "blocked" else "cut off"
                assert why in asked[0] and "between assign" not in asked[0], asked
                assert worker.status == "done", case
                assert worker.to_dict()["status"] == "done", case
                assert worker.current_task == "Write the parser", case
                view = bus.projection().agents[worker.id]
                assert (view.status, view.report) == ("done", "It parses everything.")
                assert view.blocker_reason == worker.blocker_reason == "", case
                assert interrupted_resume_note(ceo) is None, case
                # Its lead has it to review, and hears so, once.
                assert item.state == "review", (case, item.state)
                assert len(mgr.inbox) == 1 and handle in mgr.inbox[0]["text"], case
                full = "It parses everything." in mgr.inbox[0]["text"]
                assert full == (sender == "lead"), case
                if sender == "CEO":
                    assert "It parses everything." in ceo.inbox[0]["text"]
                # The task's own handle has the result: in a save too.
                kept = mgr.to_dict()["pending_results"]
                assert kept[handle]["status"] == "done", (case, kept)
                got = (await mgr._tool_await_results([handle]))[handle]
                assert got["report"] == "It parses everything.", (case, got)
                assert got.get("files_written", []) == files, (case, got)
                mgr._tool_review(handle, True, "")
                assert item.state == "done"
            finally:
                restore_config(saved)
                bus.close()
                restore()
    print("[a_message_can_finish_an_unfinished_task] OK")


async def test_an_answer_alone_leaves_the_task_open() -> None:
    """Only the agent knows which it was: without its word, a question about
    unfinished work mustn't make it look finished. And its word counts only
    for a task that was cut off."""
    says: dict[str, Any] = {}

    def dev(n: int, messages: list) -> Any:
        if messages[-1]["content"] == "Write the parser":
            return asyncio.sleep(3600)
        return reply(tc("c", "complete", report="About half.", **says))

    restore = install(ScriptLLM({"Dev": dev}))
    bus = BusRecorder()
    try:
        _ceo, mgr, worker = make_team()
        await mgr._execute_tool("deliverables", {"add": ["Parser"]})
        handle = await _unfinished(mgr, worker, "interrupted")
        for given in ({}, {"task_finished": False}):
            says.clear()
            says.update(given)
            worker.post_user_message("How far did you get?")
            await wait_for(lambda: not worker._busy())
            assert worker.status == "interrupted", given
            assert mgr.deliverables.items["d1"].state == "stopped"
            assert not mgr.inbox and handle not in mgr._restored_results
        # Done, or not given any: there's no task to finish.
        says["task_finished"] = True
        for status in ("done", "idle"):
            worker._set_status(status)
            worker.post_user_message("How far did you get?")
            await wait_for(lambda: not worker._busy())
            assert worker.status == status
            assert not mgr.inbox
        assert bus.projection().agents[worker.id].report == ""
    finally:
        bus.close()
        restore()
    print("[an_answer_alone_leaves_the_task_open] OK")


async def test_a_task_finished_by_a_message_is_checked_as_any() -> None:
    """Its report is the task's: files it names that aren't there, or nothing
    said, are pointed out, as they aren't in a short answer. And a lead that's
    waiting on the rest of its team gets it at once."""
    reports = ["placeholder", "It's in src/parser.py.", "It's in src/parser.py."]
    refused: list[str] = []

    def dev(n: int, messages: list) -> Any:
        said = str(messages[-1]["content"])
        if said == "Write the parser":
            return asyncio.sleep(3600)
        if messages[-1]["role"] == "tool":
            refused.append(said)
        report = reports[len(refused)]
        return reply(tc(f"c{n}", "complete", report=report, task_finished=True))

    restore = install(ScriptLLM({"Dev": dev}))
    try:
        _ceo, mgr, worker = make_team()
        worker.workspace_dir = tempfile.mkdtemp()
        await mgr._execute_tool("deliverables", {"add": ["Parser"]})
        handle = await _unfinished(mgr, worker, "interrupted")
        other = asyncio.ensure_future(asyncio.sleep(3600))
        mgr.task_assignments["task-other"] = other
        waiting = asyncio.create_task(mgr._tool_await_results([handle, "task-other"]))
        await asyncio.sleep(0.02)
        worker.post_user_message("Go on with the parser.")
        got = await asyncio.wait_for(waiting, 5)
        assert got["task-other"]["status"] == "still_running", got
        assert got[handle]["status"] == "done", got
        assert "src/parser.py" in got[handle]["report"]
        assert len(refused) == 2, refused
        assert "all your manager gets" in refused[0], refused
        assert "aren't there: src/parser.py" in refused[1], refused
        other.cancel()
    finally:
        restore()
    print("[a_task_finished_by_a_message_is_checked_as_any] OK")


async def test_finishing_a_task_by_a_message_ends_its_teams_work() -> None:
    """A blocked manager's team goes on working. An answer leaves it alone;
    the end of its task stops it, as ever -- told so first."""
    refused: list[str] = []

    def eng(n: int, messages: list) -> Any:
        if messages[-1]["role"] == "tool":
            refused.append(messages[-1]["content"])
        return reply(tc(f"c{n}", "complete", report="Shipped.", task_finished=True))

    restore = install(ScriptLLM({"Eng": eng}))
    try:
        ceo, mgr, dev = make_team()
        work = asyncio.ensure_future(asyncio.sleep(3600))
        mgr.task_assignments["h"] = work
        mgr.task_targets["h"] = dev.id
        mgr.current_task, mgr.blocker_reason = "Ship the API", "no key"
        mgr._set_status("blocked", reason="no key")
        await ceo._tool_message(mgr.id, "The key is in secrets/key.txt.")
        await wait_for(lambda: bool(ceo.inbox))
        assert len(refused) == 1 and "still going on: h (Dev)" in refused[0], refused
        assert "stops it" in refused[0]
        assert mgr.status == "done" and work.cancelled()
    finally:
        restore()
    print("[finishing_a_task_by_a_message_ends_its_teams_work] OK")


async def test_a_reply_cancelled_before_it_starts_still_answers() -> None:
    restore = install(
        ScriptLLM({"Eng": lambda n, m: reply(tc("e", "complete", report="x"))})
    )
    try:
        boss, mgr, _dev = make_team()
        mgr.status = "done"
        await boss._tool_message(mgr.id, "status?")
        for t in list(mgr.side_tasks):
            t.cancel()  # before its first step (a fire in the same batch)
        await asyncio.sleep(0.05)
        assert any("stopped before answering" in m["text"] for m in boss.inbox), (
            boss.inbox
        )
        await cancel_tree_tasks(boss.org)
    finally:
        restore()
    print("[a_reply_cancelled_before_it_starts_still_answers] OK")


def test_messages_have_a_size_limit() -> None:
    restore = install(ScriptLLM({}))
    try:
        boss, mgr, _dev = make_team()
        out = asyncio.run(
            boss._tool_message(mgr.id, "x" * (agent_module.MAX_MESSAGE_CHARS + 1))
        )
        assert out.startswith("[error]") and "workspace file" in out
    finally:
        restore()
    print("[messages_have_a_size_limit] OK")


# -- what the user types ------------------------------------------------------------


async def test_a_message_that_wakes_an_agent_is_not_left_unread() -> None:
    def eng(n: int, messages: list) -> dict[str, Any]:
        return reply(tc("r", "complete", report="fine"))

    restore = install(ScriptLLM({"Eng": eng}))
    rec = BusRecorder()
    try:
        ceo, mgr, _dev = make_team()
        mgr.status = "done"
        await ceo._tool_message(mgr.id, "All good?")
        await wait_for(lambda: bool(ceo.inbox))
        vm = rec.projection()
        assert vm.agents[mgr.id].inbox_pending == 0
    finally:
        rec.close()
        restore()
    print("[a_message_that_wakes_an_agent_is_not_left_unread] OK")


def test_a_message_typed_between_turns_is_the_follow_up() -> None:
    restore = install(ScriptLLM({}))
    try:
        ceo, mgr, _dev = make_team()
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


def test_harness_notices_arent_the_users_words() -> None:
    restore = install(ScriptLLM({}))
    try:
        ceo, mgr, _dev = make_team()
        mgr.fire_by_user("not needed")
        runner = SessionRunner.__new__(SessionRunner)
        runner.ceo = ceo
        assert runner._take_parked_messages() is None, (
            "a fire notice became a follow-up"
        )
        assert ceo.inbox and ceo.inbox[0].get("notice")
        vm = ViewModel("s")
        vm.apply(Event("spawn", ceo.id, "CEO", data={"role_type": "ceo", "depth": 0}))
        vm.apply(
            Event(
                "user_message",
                ceo.id,
                "CEO",
                data={"text": "I fired Eng", "delivered": False, "notice": True},
            )
        )
        assert vm.chat[-1]["kind"] == "system" and "Told CEO" in vm.chat[-1]["text"]
    finally:
        restore()
    print("[harness_notices_arent_the_users_words] OK")


class _AskingLLM:
    """The CEO's first call blocks until released, then asks a question;
    after that it completes."""

    def __init__(self) -> None:
        self.started = ThreadEvent()
        self.release = ThreadEvent()
        self.calls: list[list[dict[str, Any]]] = []

    async def model_name(self) -> str:
        return "asking"

    async def chat(self, messages, tools=None, **_kwargs):
        self.calls.append([dict(m) for m in messages])
        if len(self.calls) == 1:
            self.started.set()
            await self.release.wait()
            return reply(tc("q", "ask_user", question="Postgres or SQLite?"))
        return reply(tc("c", "complete", report="done"))


async def test_a_message_sent_mid_call_isnt_the_answer(tmp_path: Path) -> None:
    with isolated(tmp_path):
        llm = _AskingLLM()
        agent_module.LLM = llm
        broker = PromptBroker()
        manager = SessionManager(
            broker=broker, console=quiet_console(), options=RunOptions()
        )
        try:
            active = manager.start_new("build a thing")
            await asyncio.wait_for(llm.started.wait(), 5)
            ceo = active.ceo
            assert ceo is not None
            await active.call(lambda: ceo.post_user_message("how's it going?"))
            llm.release.set()
            await wait_for(lambda: broker.pending is not None)
            assert broker.pending.kind == "question", (
                "the chat message became the answer"
            )
            broker.reply(broker.pending.id, "Postgres")
            await wait_for(
                lambda: broker.pending is not None and broker.pending.kind == "followup"
            )
            broker.reply(broker.pending.id, None)
            await asyncio.wait_for(active.wait(), 5)
        finally:
            await manager.shutdown()
        answers = [h for h in active.session.data.history if h["kind"] == "answer"]
        assert [h["text"] for h in answers] == ["Postgres"], answers
        sent = json.dumps(llm.calls[1])
        assert "Postgres" in sent and "how's it going?" in sent, "both reach the CEO"
    print("[a_message_sent_mid_call_isnt_the_answer] OK")


async def test_a_late_chat_message_reaches_the_ceo(tmp_path: Path) -> None:
    restore = install(ScriptLLM({}))
    try:
        with isolated(tmp_path):
            manager = FakeManager()
            active = manager.add_running("s1")
            boss, _mgr, _dev = make_team()
            active.ceo = boss
            broker = PromptBroker()
            hub = WebHub(manager, broker, mode="serve", server_info={})
            hub.open_view("s1", {})
            conn = Connection(None)  # type: ignore[arg-type]
            conn.session_id = "s1"

            async def ask() -> str | None:
                SESSION_ID.set("s1")
                return await broker.ask("question", {"question": "SQLite or Postgres?"})

            asking = asyncio.create_task(ask())
            await asyncio.sleep(0.01)
            assert broker.reply(broker.pending.id, "SQLite")  # the phone, first
            out = await hub._chat_send(conn, {"text": "Postgres, and add backups"})
            assert out["routed"] == "message", out
            assert boss.inbox[-1]["text"] == "Postgres, and add backups"
            assert await asking == "SQLite"
    finally:
        restore()
    print("[a_late_chat_message_reaches_the_ceo] OK")


# -- a turn doesn't end under someone answering it ----------------------------------


async def test_stand_by_waits_for_the_answer() -> None:
    ids: dict[str, str] = {}

    async def eng_answers() -> dict[str, Any]:
        await asyncio.sleep(0.3)
        return reply(
            tc("e1", "complete", report="Eng: API done, 2 of 3 endpoints tested.")
        )

    def ceo(n: int, messages: list) -> dict[str, Any]:
        if n == 0:
            return reply(
                tc("c1", "message", to=ids["mgr"], text="How's it going?"),
                tc("c2", "stand_by", note="asked Eng"),
            )
        if n == 1:
            assert "still working on an answer" in str(messages[-1]["content"]), (
                messages[-1]
            )
            return reply(tc("c3", "wait_for_messages", seconds=10))
        heard = [
            str(m["content"]) for m in messages if "Reply from" in str(m.get("content"))
        ]
        return reply(tc("c4", "reply_to_user", text=heard[-1]), tc("c5", "stand_by"))

    restore = install(ScriptLLM({"CEO": ceo, "Eng": lambda n, m: eng_answers()}))
    try:
        boss, mgr, _dev = make_team()
        ids["mgr"] = mgr.id
        mgr.status = "done"
        result = await boss.run("USER FOLLOW-UP: how is Eng doing?")
        assert result.kind == "standby"
        relayed = [
            tc_["function"]["arguments"]
            for m in boss.messages
            for tc_ in m.get("tool_calls") or []
            if tc_["function"]["name"] == "reply_to_user"
        ]
        assert relayed and "endpoints tested" in relayed[-1], relayed
    finally:
        restore()
    print("[stand_by_waits_for_the_answer] OK")


async def test_ending_a_turn_waits_for_new_mail_and_answers() -> None:
    """Mail that came during an agent's last turn was never read (there
    was no next turn); the "still answering you" warning came once per set
    of agents for the agent's whole life."""

    team: dict[str, Any] = {}

    def dev(turn: int, messages: list) -> Any:
        if turn == 0:
            # Mail arrives while this turn is being generated: its last.
            team["dev"].receive_mail("also add tests", team["mgr"])
            return reply(tc("c1", "complete", report="first"))
        return reply(tc("c2", "complete", report="read it"))

    restore = install(ScriptLLM({"Dev": dev}))
    try:
        _ceo, mgr, worker = make_team()
        team.update(dev=worker, mgr=mgr)
        result = await worker.run("build it")
        assert result.report == "read it", result
        assert any("also add tests" in str(m.get("content")) for m in worker.messages)
        # The warning: again for a new message to the same agent.
        mgr._awaiting[worker.id] = time.time()
        worker._busy = lambda: True  # type: ignore[method-assign]
        assert mgr._unanswered_refusal("complete") is not None
        assert mgr._unanswered_refusal("complete") is None  # once...
        worker._busy = lambda: False  # type: ignore[method-assign]
        assert mgr._unanswered_refusal("complete") is None
        assert worker.id not in mgr._awaiting, "a stopped agent isn't awaited"
        mgr._awaiting[worker.id] = time.time()
        worker._busy = lambda: True  # type: ignore[method-assign]
        assert mgr._unanswered_refusal("complete") is not None, "...per wait"
    finally:
        restore()
    print("[ending_a_turn_waits_for_new_mail_and_answers] OK")


def test_ending_a_turn_is_refused_only_for_its_own_team() -> None:
    """A worker that told its lead something (the lead busy awaiting that
    very worker) was refused `complete`: "ending your turn stops them"."""
    _ceo, mgr, dev = make_team()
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


# -- a worker that holds for its lead -----------------------------------------------


async def test_a_lead_hears_its_worker_is_waiting_for_it() -> None:
    """Live run: a lead told its tester to hold for GO, then awaited the
    tester's task; the tester waited for messages. Each waited for the
    other until the tester's 10-minute wait ran out. await_results returns
    once every task it's waiting on is held by a wait for mail."""
    import taskgenie.agent as agent_module

    saved_hold = agent_module._HOLD_SECONDS
    agent_module._HOLD_SECONDS = 0.05  # (a wait counts as holding after this)
    try:
        _ceo, mgr, dev = make_team()
        loop = asyncio.get_running_loop()
        hold: asyncio.Future[Any] = loop.create_future()  # the tester's task
        busy: asyncio.Future[Any] = loop.create_future()  # another worker's
        mgr.task_assignments.update({"t-tester": hold, "t-other": busy})  # type: ignore[dict-item]
        mgr.task_targets.update({"t-tester": dev.id, "t-other": "nobody"})

        # While another task is still working, the tester's wait doesn't end it.
        awaiting = asyncio.ensure_future(
            mgr._tool_await_results(["t-tester", "t-other"])
        )
        waiting = asyncio.ensure_future(dev._tool_wait_for_messages(600))
        await asyncio.sleep(0.05)
        assert not awaiting.done(), "returned while another worker was working"
        from taskgenie.result import RunResult

        busy.set_result(RunResult(kind="done", report="fixed"))
        out = await asyncio.wait_for(awaiting, 2)
        assert out["t-other"]["status"] == "done", out
        assert out["t-tester"].get("waiting_for_messages") is True, out
        assert (
            "message" in out["_note"]["message"] and "Dev" in out["_note"]["message"]
        ), out

        # Told once per wait: awaiting again blocks (no loop of model calls).
        again = asyncio.ensure_future(mgr._tool_await_results(["t-tester"]))
        await asyncio.sleep(0.05)
        assert not again.done(), "the same wait was reported twice"
        # The tester gets its GO, then waits again: that's news.
        dev.inbox.append({"from_id": mgr.id, "from_name": mgr.name, "text": "GO"})
        dev._mail_waiter().set()
        await asyncio.wait_for(waiting, 2)
        dev._mail_waiter().clear()
        dev.inbox.clear()
        waiting = asyncio.ensure_future(dev._tool_wait_for_messages(600))
        out = await asyncio.wait_for(again, 2)
        assert out["t-tester"].get("waiting_for_messages") is True, out
        waiting.cancel()
        await asyncio.gather(waiting, return_exceptions=True)
        hold.cancel()
    finally:
        agent_module._HOLD_SECONDS = saved_hold
    print("[a_lead_hears_its_worker_is_waiting_for_it] OK")


async def test_only_a_real_hold_wakes_the_manager() -> None:
    """await_results returned for any wait for messages: a worker polling
    with 1 s waits woke its lead 6 times in 5 s (a model turn each), and a
    lead waiting for its own worker's answer was reported "holding for your
    go-ahead". Now: a wait of _HOLD_SECONDS, with nobody it waits on still
    working."""
    saved = agent_module._HOLD_SECONDS
    agent_module._HOLD_SECONDS = 0.3
    try:
        ceo, mgr, dev = make_team()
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
    saved = agent_module._HOLD_SECONDS
    agent_module._HOLD_SECONDS = 0.2
    try:
        _ceo, mgr, dev = make_team()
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


async def _async_tests(root: Path) -> None:
    await test_answering_leaves_a_blocked_manager_and_its_team_alone()
    await test_back_to_its_task_after_answering()
    await test_a_reply_carries_its_follow_ups_and_status()
    await test_a_message_can_finish_an_unfinished_task()
    await test_an_answer_alone_leaves_the_task_open()
    await test_a_task_finished_by_a_message_is_checked_as_any()
    await test_finishing_a_task_by_a_message_ends_its_teams_work()
    await test_a_reply_cancelled_before_it_starts_still_answers()
    await test_a_message_that_wakes_an_agent_is_not_left_unread()
    await test_a_message_sent_mid_call_isnt_the_answer(root / "ask")
    await test_a_late_chat_message_reaches_the_ceo(root / "late")
    await test_stand_by_waits_for_the_answer()
    await test_ending_a_turn_waits_for_new_mail_and_answers()
    await test_a_lead_hears_its_worker_is_waiting_for_it()
    await test_only_a_real_hold_wakes_the_manager()
    await test_a_worker_holding_for_its_leads_go_is_reported()


def main() -> int:
    root = Path(tempfile.mkdtemp(prefix="tg-mail-and-waits-"))
    for name in ("ask", "late"):
        (root / name).mkdir()
    asyncio.run(_async_tests(root))
    test_messages_have_a_size_limit()
    test_a_message_typed_between_turns_is_the_follow_up()
    test_harness_notices_arent_the_users_words()
    test_ending_a_turn_is_refused_only_for_its_own_team()
    print("All mail tests passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
