"""Resuming a session: where its turn is picked up, what the agents are told
of the interruption, results nobody had read yet, and a resume that fails or
is cancelled on the way.

Standalone: `python -m tests.test_resume`. No model is used.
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
from taskgenie.archivist import ARCHIVED_SUMMARY_PREFIX, PINNED_INSTRUCTION_MARKER
from taskgenie.config import CONFIG
from taskgenie.interaction import PromptBroker
from taskgenie.org import current_org
from taskgenie.result import RunResult
from taskgenie.runner import (
    ResumePlan,
    RunOptions,
    SessionManager,
    SessionRunner,
    plan_resume,
)
from taskgenie.runner import interrupted_resume_note as _interrupted_resume_note
from taskgenie.session import Session
from tests.fakes import ScriptedLLM, ScriptLLM, TeamLLM
from tests.helpers import (
    BusRecorder,
    auto_answer,
    forever,
    install,
    isolated,
    make_pair,
    make_team,
    quiet_console,
    tc,
    wait_for,
)

# -- where the turn is picked up ----------------------------------------------------


def test_resume_finds_the_turn_exactly() -> None:
    """A pending turn counted as delivered if any user message contained it:
    a turn "yes" was found in "yes, and also...", and never sent again."""
    from taskgenie.archivist import ARCHIVED_SUMMARY_PREFIX, PINNED_INSTRUCTION_MARKER
    from taskgenie.runner import _has_turn

    assert not _has_turn({"role": "user", "content": "yes, and add tests"}, "yes")
    assert _has_turn({"role": "user", "content": "yes"}, "yes")
    pinned = f"{ARCHIVED_SUMMARY_PREFIX}] ...{PINNED_INSTRUCTION_MARKER}yes"
    assert _has_turn({"role": "user", "content": pinned}, "yes")
    print("[resume_finds_the_turn_exactly] OK")


def test_resume_finds_the_turn_where_it_was(tmp_path: Path) -> None:
    from taskgenie.runner import plan_resume

    with isolated(tmp_path):
        session = Session.create("yes twice")
        session.data.ceo_id = "ceo"
        session.data.status = "running"
        session.data.pending_turn = "yes"
        session.data.pending_turn_at = 4
        session.data.agents = {
            "ceo": {
                "id": "ceo",
                "name": "CEO",
                "status": "working",
                "messages": [
                    {"role": "system", "content": "CEO of TaskGenie"},
                    {"role": "user", "content": "build it"},
                    {"role": "assistant", "content": "ok?"},
                    {"role": "user", "content": "yes"},  # the first yes
                ],
            }
        }
        assert plan_resume(session).kind == "replay", "the second yes was lost"
    print("[resume_finds_the_turn_where_it_was] OK")


def test_resume_after_a_compaction_during_the_turn(tmp_path: Path) -> None:
    """Compacted during the turn, the CEO's history put the turn's message
    in the summary (index 2), before where it was to go: it was sent again."""
    from taskgenie.archivist import ARCHIVED_SUMMARY_PREFIX, PINNED_INSTRUCTION_MARKER
    from taskgenie.runner import plan_resume

    with isolated(tmp_path):
        session = Session.create("compacted turn")
        session.data.ceo_id = "ceo"
        session.data.status = "running"
        session.data.pending_turn = "yes"
        session.data.pending_turn_at = 4
        session.data.pending_turn_compactions = 0
        summary = f"{ARCHIVED_SUMMARY_PREFIX} of 9 earlier messages, written by you]: ...{PINNED_INSTRUCTION_MARKER}yes"
        session.data.agents = {
            "ceo": {
                "id": "ceo",
                "name": "CEO",
                "status": "working",
                "compaction_stats": {"count": 1},
                "messages": [
                    {"role": "system", "content": "CEO of TaskGenie"},
                    {"role": "user", "content": "build it"},
                    {"role": "user", "content": summary},
                    *({"role": "assistant", "content": f"step {i}"} for i in range(6)),
                ],
            }
        }
        assert plan_resume(session).kind != "replay", "the turn was sent twice"
    print("[resume_after_a_compaction_during_the_turn] OK")


def test_a_compacted_turn_isnt_sent_again(tmp_path: Path) -> None:
    with isolated(tmp_path):
        session = Session.create("compacted")
        pending = "USER FOLLOW-UP: add a dark mode"
        session.data.pending_turn = pending
        session.data.ceo_id = "ceo"
        session.data.history.append({"kind": "followup", "text": "add a dark mode"})
        session.data.agents = {
            "ceo": {
                "id": "ceo",
                "name": "CEO",
                "status": "working",
                "messages": [
                    {"role": "system", "content": "CEO of TaskGenie"},
                    {
                        "role": "user",
                        # A compaction's summary, as archivist.py writes it:
                        # the latest instruction pinned verbatim, last.
                        "content": f"{ARCHIVED_SUMMARY_PREFIX} of 9 earlier messages, "
                        f"written by you]: ...{PINNED_INSTRUCTION_MARKER}{pending}",
                    },
                ],
            }
        }
        assert plan_resume(session).kind != "replay"
    print("[a_compacted_turn_isnt_sent_again] OK")


# -- what the agents are told -------------------------------------------------------


def test_interrupted_resume_note() -> None:
    restore = install(ScriptLLM({}))
    try:
        ceo = Agent(name="CEO", role_type="ceo", system_prompt="ceo")
        assert _interrupted_resume_note(ceo) is None
        eng = Agent(
            name="Eng", role_type="manager", system_prompt="e", parent=ceo, depth=1
        )
        ok = Agent(
            name="Docs", role_type="manager", system_prompt="d", parent=ceo, depth=1
        )
        w = Agent(name="W", role_type="worker", system_prompt="w", parent=eng, depth=2)
        ceo.children += [eng, ok]
        eng.children.append(w)
        eng._set_status("interrupted")
        ok._set_status("done")
        w._set_status("interrupted")
        note = _interrupted_resume_note(ceo)
        assert note is not None
        assert "Eng (manager" in note and eng.id in note
        assert "Docs" not in note
        assert "1 agent(s) further down" in note
    finally:
        restore()
    print("[interrupted_resume_note] OK")


# Honest resume -- interrupted status, persisted results, stale handles.
async def test_unread_results_survive_snapshot_and_stale_handles_explain() -> None:
    restore = install(ScriptLLM({}))
    try:
        boss, kid = make_pair()

        async def finished() -> RunResult:
            return RunResult(kind="done", report="kid report")

        done_t = asyncio.create_task(finished())
        seen_t = asyncio.create_task(finished())
        cut_t = asyncio.create_task(forever())
        await asyncio.gather(done_t, seen_t)
        cut_t.cancel()
        await asyncio.gather(cut_t, return_exceptions=True)
        for h, t in (("h-done", done_t), ("h-seen", seen_t), ("h-cut", cut_t)):
            boss.task_assignments[h] = t
            boss.task_targets[h] = kid.id
        await boss._tool_await_results(["h-seen"])
        kid._set_status("interrupted")

        snap = {a.id: a.to_dict() for a in current_org().agents.values()}
        snap = json.loads(json.dumps(snap))  # round-trip like state.json
        assert set(snap[boss.id]["pending_results"]) == {"h-done"}, snap[boss.id][
            "pending_results"
        ]

        Agent.bulk_load(snap)
        boss2 = current_org().agents[boss.id]
        res = await boss2._tool_await_results(["h-done", "h-cut", "h-bogus"])
        assert res["h-done"]["report"] == "kid report", res
        assert "no longer live" in res["h-cut"]["error"], res
        assert "Kid" in res["h-cut"]["error"] and "assign" in res["h-cut"]["error"]
        assert "interrupted" in res["h-cut"]["error"]
        assert res["h-bogus"] == {"status": "error", "error": "unknown task_handle"}
        assert boss2.to_dict()["pending_results"] == {}, "delivered result re-persisted"
    finally:
        restore()
    print("[unread_results_survive_snapshot_and_stale_handles_explain] OK")


def _restarted(agent_id: str) -> Agent:
    """Every agent saved, and loaded again as a new process would."""
    saved = json.dumps({a.id: a.to_dict() for a in current_org().agents.values()})
    Agent.bulk_load(json.loads(saved))
    return current_org().agents[agent_id]


async def test_a_result_waits_through_any_number_of_restarts() -> None:
    """A result counted as read once a wait for it began, not when it was
    handed over. Waiting for two, with the first one in, a lead was told
    after a second restart to assign it again: the finished work was lost."""
    restore = install(ScriptLLM({}))
    try:
        boss, kid = make_pair()

        async def finished() -> RunResult:
            return RunResult(kind="done", report="part A, all of it")

        boss.task_assignments["h-a"] = asyncio.create_task(finished())
        boss.task_targets.update({"h-a": kid.id, "h-b": kid.id})
        other: asyncio.Task[Any] | None = None
        for _restart in range(3):
            # (B goes on after each restart: runner.reattach_paused_runs.)
            other = asyncio.create_task(forever())
            boss.task_assignments["h-b"] = other
            wait = asyncio.create_task(boss._tool_await_results(["h-a", "h-b"]))
            await wait_for(lambda b=boss: b.waiting_on)
            boss = _restarted(boss.id)
            for t in (wait, other):
                t.cancel()
            await asyncio.gather(wait, other, return_exceptions=True)
        res = await boss._tool_await_results(["h-a"])
        assert res["h-a"]["report"] == "part A, all of it", res
    finally:
        restore()
    print("[a_result_waits_through_any_number_of_restarts] OK")


async def test_a_result_read_before_a_restart_isnt_lost_work() -> None:
    """Awaited again after a restart, a result it had read was "no longer
    live: `assign` it again"; and its fact sheet forgot where the reports
    are."""
    restore = install(ScriptLLM({}))
    try:
        boss, kid = make_pair()

        async def ended(kind: Any) -> RunResult:
            return RunResult(kind=kind, report="the numbers", reason="no key")

        for h, kind in (("h-done", "done"), ("h-stuck", "blocked")):
            boss.task_assignments[h] = asyncio.create_task(ended(kind))
            boss.task_targets[h] = kid.id
        first = await boss._tool_await_results(["h-done", "h-stuck"])
        assert first["h-done"]["report"] == "the numbers", first

        boss = _restarted(boss.id)
        assert f"h-done -> reports/h-done-{kid.name}.md" in boss._compaction_facts()
        res = await boss._tool_await_results(["h-done", "h-stuck"])
        done, stuck = res["h-done"], res["h-stuck"]
        assert (done["status"], stuck["status"]) == ("done", "blocked"), res
        assert done["report_saved"] == first["h-done"]["report_saved"], res
        for told in (done, stuck):
            assert "don't assign it again" in told["message"], told
        assert "report_saved" not in stuck, stuck
        # (And after another one.)
        boss = _restarted(boss.id)
        res = await boss._tool_await_results(["h-done"])
        assert res["h-done"]["report_saved"] == done["report_saved"], res
    finally:
        restore()
    print("[a_result_read_before_a_restart_isnt_lost_work] OK")


async def test_a_replayed_turn_says_who_was_interrupted() -> None:
    restore = install(ScriptLLM({}))
    try:
        ceo, mgr, _dev = make_team()
        mgr.status = "interrupted"
        runner = SessionRunner.__new__(SessionRunner)
        runner.ceo = ceo
        runner.notice = lambda *a, **k: None  # type: ignore[method-assign]
        message = await runner._resolve_resume(
            ResumePlan("replay", {"message": "do it"})
        )
        assert message is not None and message.startswith("do it") and "Eng" in message
    finally:
        restore()
    print("[a_replayed_turn_says_who_was_interrupted] OK")


def test_the_budget_remembers_reset_agents(tmp_path: Path) -> None:
    from taskgenie.runner import activate

    with isolated(tmp_path):
        session = Session.create("budget")
        session.data.retired_tokens = 910_000
        # In a copy of the context: activate() sets the session id and org
        # for what runs after it (left set, every later test's events were
        # tagged with this session).
        import contextvars

        org = contextvars.copy_context().run(activate, session)
        assert org.retired_tokens == 910_000, "kept across a resume"
    print("[the_budget_remembers_reset_agents] OK")


# -- starting it --------------------------------------------------------------------


async def test_resume_reads_in_a_thread_once(tmp_path: Path) -> None:
    with isolated(tmp_path):
        llm = TeamLLM()
        llm.release.set()
        agent_module.LLM = llm
        broker = PromptBroker()
        manager = SessionManager(
            broker=broker, console=quiet_console(), options=RunOptions(), max_sessions=2
        )
        try:
            first = manager.start_new("resume me")
            await wait_for(lambda: broker.pending_for(first.session_id) is not None)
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
            await wait_for(lambda: broker.pending_for(again.session_id) is not None)
            broker.reply(broker.pending_for(again.session_id).id, None)
            await asyncio.wait_for(again.wait(), 5)
        finally:
            await manager.shutdown()
    print("[resume_reads_in_a_thread_once] OK")


async def test_a_cancelled_resume_gives_its_lock_back(tmp_path: Path) -> None:
    """A resume cancelled while its files loaded (the tab closed) left the
    thread to take the session's lock -- and nobody to give it back: every
    later resume said "running in another TaskGenie process"."""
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
            broker=broker, console=quiet_console(), options=RunOptions(), max_sessions=2
        )
        real = Session.lock_and_load
        try:
            first = manager.start_new("resume me")
            await wait_for(lambda: broker.pending_for(first.session_id) is not None)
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
            await wait_for(lambda: broker.pending_for(sid) is not None)
            broker.reply(broker.pending_for(sid).id, None)  # type: ignore[union-attr]
            await asyncio.wait_for(again.wait(), 5)
        finally:
            Session.lock_and_load = staticmethod(real)  # type: ignore[method-assign]
            await manager.shutdown()
            agent_module.LLM = saved_llm
            object.__setattr__(CONFIG, "narrator", saved_narrator)
    print("[a_cancelled_resume_gives_its_lock_back] OK")


async def test_a_failed_resume_can_be_tried_again(tmp_path: Path) -> None:
    """Pass 1 cleared "being resumed" only on success or cancellation: a
    resume that failed (locked elsewhere, a corrupt file) blocked every
    later one until a restart."""
    from taskgenie.runner import RunOptions, SessionManager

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


async def test_a_session_that_fails_to_start_says_so(tmp_path: Path) -> None:
    """A resume whose project folder couldn't be made published its crash
    untagged (before the session's id was set), so the web UI dropped it
    and showed nothing."""
    import shutil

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
            broker=broker, console=quiet_console(), options=RunOptions(), max_sessions=2
        )
        heard: list[str] = []
        manager.add_listener(lambda event, active: heard.append(event))
        try:
            first = manager.start_new("then break its folder")
            await wait_for(lambda: broker.pending_for(first.session_id) is not None)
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


async def _async_tests(root: Path) -> None:
    await test_unread_results_survive_snapshot_and_stale_handles_explain()
    await test_a_result_waits_through_any_number_of_restarts()
    await test_a_result_read_before_a_restart_isnt_lost_work()
    await test_a_replayed_turn_says_who_was_interrupted()
    await test_resume_reads_in_a_thread_once(root / "resume-reads-in")
    await test_a_cancelled_resume_gives_its_lock_back(root / "a-cancelled-resume")
    await test_a_failed_resume_can_be_tried_again(root / "failed-resume")
    await test_a_session_that_fails_to_start_says_so(root / "fails")
    await test_a_stop_during_the_answers_save_keeps_it(root / "answer")


def main() -> int:
    root = Path(tempfile.mkdtemp(prefix="tg-resume-"))
    for name in (
        "resume",
        "resume-after-a",
        "compacted",
        "budget",
        "resume-reads-in",
        "a-cancelled-resume",
        "failed-resume",
        "fails",
        "answer",
    ):
        (root / name).mkdir()
    asyncio.run(_async_tests(root))
    test_resume_finds_the_turn_exactly()
    test_resume_finds_the_turn_where_it_was(root / "resume")
    test_resume_after_a_compaction_during_the_turn(root / "resume-after-a")
    test_a_compacted_turn_isnt_sent_again(root / "compacted")
    test_interrupted_resume_note()
    test_the_budget_remembers_reset_agents(root / "budget")
    print("All resume tests passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
