"""What an agent refuses, or puts right, when the harness itself gets it wrong:
two runs at once, a tool call left without its reply, a note that a compaction
would take for the task, an event without its session.

Standalone: `python -m tests.test_agent_guards`. No model is used.
"""

from __future__ import annotations

import asyncio
import logging
import sys

from taskgenie.events import BUS, SESSION_ID
from taskgenie.org import Org, current_org
from tests.fakes import ScriptLLM, reply
from tests.helpers import dangling, install, make_team, tc, wait_for


async def test_a_second_run_is_refused_and_the_first_goes_on() -> None:
    """Two runs of one agent interleave their messages. Whoever starts one is
    to check `_busy()`; one who didn't is refused, not let in."""
    go = asyncio.Event()

    async def dev(_n: int, _m: list) -> dict:
        await go.wait()
        return reply(tc("c", "complete", report="done"))

    llm = ScriptLLM({"Dev": dev})
    restore = install(llm)
    try:
        _boss, _mgr, worker = make_team()
        first = asyncio.ensure_future(worker.run("build it"))
        worker._own_run(first)
        await wait_for(lambda: llm.turns.get("Dev") == 1)
        before = list(worker.messages)
        for second in (worker.run("again"), worker.resume_paused("again", [], None)):
            try:
                await second
            except RuntimeError as e:
                assert "already running" in str(e), e
            else:
                raise AssertionError("a second run was let in")
        assert worker.messages == before and worker.status == "working"
        go.set()
        result = await asyncio.wait_for(first, 5)
        assert result.kind == "done" and llm.turns["Dev"] == 1, result
        # Over: the next one is its only one.
        assert (await worker.run("more")).kind == "done"
    finally:
        restore()
    print("[a_second_run_is_refused_and_the_first_goes_on] OK")


async def test_a_call_left_unanswered_doesnt_end_the_agent() -> None:
    """A tool call without its reply makes the server refuse every later
    request. A turn that ends early answers its calls; should one forget, the
    next turn does, before the request -- and says so in the log."""
    llm = ScriptLLM({"Dev": lambda _n, _m: reply(tc("c", "complete", report="done"))})
    restore = install(llm)
    said: list[str] = []
    handler = logging.Handler()
    handler.emit = lambda r: said.append(r.getMessage())  # type: ignore[method-assign]
    log = logging.getLogger("taskgenie.agent")
    log.addHandler(handler)
    try:
        _boss, _mgr, worker = make_team()
        call = {"name": "list_workspace", "arguments": "{}"}
        worker.messages.append(
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": "lost", "type": "function", "function": call}],
            }
        )
        worker.inbox.append({"text": "How is it going?"})
        assert (await worker.run("build it")).kind == "done"
        assert not dangling(worker.messages), worker.messages
        roles = [m["role"] for m in worker.messages]
        at = roles.index("assistant")
        assert roles[at + 1] == "tool", roles  # right after its call
        assert any("1 tool call(s) left unanswered" in s for s in said), said
        said.clear()
        assert (await worker.run("more")).kind == "done"
        assert not said, said
    finally:
        log.removeHandler(handler)
        restore()
    print("[a_call_left_unanswered_doesnt_end_the_agent] OK")


async def test_a_note_never_looks_like_the_task() -> None:
    """A compaction keeps the latest instruction word for word: a note of the
    harness's own that it doesn't know would replace the agent's task there."""
    restore = install(ScriptLLM({}))
    try:
        _boss, _mgr, worker = make_team()
        try:
            worker._add_note("By the way, the weather is nice.")
        except ValueError as e:
            assert "is_instruction" in str(e), e
        else:
            raise AssertionError("taken for an instruction, and added")
        n = len(worker.messages)
        worker._told_date = "another day"
        worker._tell_date()
        worker._told_tools = {}
        worker._tell_tools()
        assert len(worker.messages) == n + 2
    finally:
        restore()
    print("[a_note_never_looks_like_the_task] OK")


async def test_an_agents_events_are_its_sessions() -> None:
    """Whoever caused it, and from wherever: an event of no session is
    dropped by the page, the log and the narrator."""
    restore = install(ScriptLLM({}))
    queue = BUS.subscribe()
    try:
        _boss, _mgr, worker = make_team()
        while not queue.empty():
            queue.get_nowait()
        assert SESSION_ID.get() is None
        worker.org = Org("s-1")
        worker.pause()
        worker.org = current_org()  # (no session's: as the code around it says)
        token = SESSION_ID.set("s-2")
        worker.resume()
        SESSION_ID.reset(token)
        got = [queue.get_nowait() for _ in range(queue.qsize())]
        assert [(e.data["action"], e.session_id) for e in got] == [
            ("pause", "s-1"),
            ("resume", "s-2"),
        ], got
    finally:
        BUS.unsubscribe(queue)
        restore()
    print("[an_agents_events_are_its_sessions] OK")


async def test_a_notice_isnt_the_users_words() -> None:
    restore = install(ScriptLLM({}))
    queue = BUS.subscribe()
    try:
        _boss, mgr, _worker = make_team()
        mgr.status = "working"  # (idle, it would wake for the user's)
        while not queue.empty():
            queue.get_nowait()
        mgr.post_notice("I fired your subordinate Dev.")
        mgr.post_user_message("Use blue.")
        told = [queue.get_nowait() for _ in range(queue.qsize())]
        assert [e.data["notice"] for e in told if e.kind == "user_message"] == [
            True,
            False,
        ], told
        assert [bool(m.get("notice")) for m in mgr.inbox] == [True, False], mgr.inbox
    finally:
        BUS.unsubscribe(queue)
        restore()
    print("[a_notice_isnt_the_users_words] OK")


async def _async_tests() -> None:
    await test_a_second_run_is_refused_and_the_first_goes_on()
    await test_a_call_left_unanswered_doesnt_end_the_agent()
    await test_a_note_never_looks_like_the_task()
    await test_an_agents_events_are_its_sessions()
    await test_a_notice_isnt_the_users_words()


def main() -> int:
    asyncio.run(_async_tests())
    print("All agent-guard tests passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
