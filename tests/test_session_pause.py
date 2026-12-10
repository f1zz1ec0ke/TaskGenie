"""Pausing a session: every agent finishes the turn it's in -- its reply,
its tool calls -- and holds at its next turn boundary; agents that start
meanwhile hold at once. When nobody is mid-turn the session is saved and
"paused": Resume goes on from there, and a Stop loses nothing in progress.

Standalone: `python -m tests.test_session_pause`. No model is used.
"""

from __future__ import annotations

import asyncio
import sys
import tempfile
from pathlib import Path
from typing import Any

from taskgenie import agent as agent_module
from taskgenie.config import CONFIG
from taskgenie.session import Session


async def test_an_agent_holds_while_its_session_is_paused() -> None:
    """A run that starts while its session is paused holds before its first
    model call; one paused on its own stays paused when the session goes on."""
    from tests.test_review_full1 import _team
    from tests.test_review_rt4 import ScriptLLM, _install, reply, tc
    from tests.test_sessions import _wait_for

    llm = ScriptLLM({"Dev": lambda _n, _m: reply(tc("c", "complete", report="done"))})
    restore = _install(llm)
    _boss, _mgr, worker = _team()
    org = worker.org
    try:
        org.holding = True
        run = asyncio.ensure_future(worker.run("build it"))
        await _wait_for(lambda: worker._held)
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
    from tests.helpers import quiet_console
    from tests.test_sessions import _TeamLLM, _wait_for
    from tests.test_web_ui import isolated

    saved_narrator = CONFIG.narrator
    object.__setattr__(CONFIG, "narrator", False)
    saved_llm = agent_module.LLM
    with isolated(tmp_path):
        llm = _TeamLLM()  # (its worker's reply waits for `release`)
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
            await _wait_for(lambda: turns("W") == 1 and turns("CEO") == 3)
            await manager.pause(sid)
            assert active.hold == "pausing"
            await _wait_for(lambda: active.finishing == 1)  # the worker, mid-reply
            await asyncio.sleep(0.6)
            assert active.hold == "pausing", "paused while a reply was being written"

            llm.release.set()
            await _wait_for(lambda: active.hold == "paused")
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
                await _wait_for(lambda: broker.pending_for(sid) is not None)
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


class _TreeLLM:
    """CEO -> Lead (a manager) -> Dev (a worker). Each lead hires, assigns
    and awaits, then completes; Dev writes a file -- its reply waits for
    `release` -- then completes. Every request is kept, by who made it."""

    def __init__(self) -> None:
        from tests.helpers import ThreadEvent

        self.release = ThreadEvent()
        self.requests: dict[str, list[list[dict[str, Any]]]] = {}

    async def model_name(self) -> str:
        return "tree"

    async def chat(self, messages, tools=None, **_kwargs):
        import json

        from tests.test_sessions import _tc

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
                calls = [_tc("f", "write_file", path="notes.md", content="half")]
            else:
                calls = [_tc("d", "complete", report="built")]
        elif n == 0:
            kid, role = ("Lead", "manager") if who == "CEO" else ("Dev", "worker")
            calls = [
                _tc("h", "hire", name=kid, role_type=role, role_prompt=f"ROLE:{kid}")
            ]
        elif n == 1:
            aid = next(r["agent_id"] for r in results if "agent_id" in r)
            calls = [_tc("a", "assign", agent_id=aid, task="build it")]
        elif n == 2:
            handle = next(r["task_handle"] for r in results if "task_handle" in r)
            calls = [_tc("w", "await_results", task_handles=[handle])]
        else:
            calls = [_tc("c", "complete", report=f"{who}: done")]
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
    from tests.helpers import quiet_console
    from tests.test_sessions import _wait_for
    from tests.test_web_ui import isolated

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
            await _wait_for(lambda: calls("Dev") == 1 and calls("Lead") == 3)
            await first.pause(sid)
            llm.release.set()
            await _wait_for(lambda: active.hold == "paused")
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
    assert final.data.status == "done" and not final.data.paused_runs
    print("[a_paused_session_resumes_in_place_after_a_restart] OK")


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
    await test_a_paused_session_resumes_in_place_after_a_restart(root / "in-place")


def main() -> int:
    test_only_a_history_as_it_was_at_the_pause_resumes_in_place()
    root = Path(tempfile.mkdtemp(prefix="tg-pause-"))
    asyncio.run(_async_tests(root))
    print("\nAll session pause tests passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
