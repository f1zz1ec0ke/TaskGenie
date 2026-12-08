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


async def _async_tests(root: Path) -> None:
    await test_an_agent_holds_while_its_session_is_paused()
    await test_a_paused_session_finishes_its_turns_then_goes_on(root / "resume")
    await test_a_paused_session_stops_without_losing_anything(root / "stop")


def main() -> int:
    root = Path(tempfile.mkdtemp(prefix="tg-pause-"))
    asyncio.run(_async_tests(root))
    print("\nAll session pause tests passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
