"""How a session ends: what's sent to it once it's over is refused, not lost,
and its slot is free, though it still writes its story's closing entry.

Standalone: `python -m tests.test_session_end`. No model is used.
"""

from __future__ import annotations

import asyncio
import contextlib
import sys
import tempfile
from pathlib import Path
from typing import Any

from taskgenie import agent as agent_module
from taskgenie import narrator as narrator_module
from taskgenie import runner as runner_module
from taskgenie.agent import Agent
from taskgenie.config import CONFIG
from taskgenie.interaction import PromptBroker
from taskgenie.runner import (
    RunOptions,
    SessionManager,
    SessionRunner,
)
from taskgenie.session import Session
from taskgenie.web.hub import CommandError, Connection, WebHub
from tests.helpers import ThreadEvent, auto_answer, quiet_console
from tests.test_sessions import _wait_for
from tests.test_web_ui import _tc, isolated


class _Script:
    """The CEO's turns, one after the other (the last one again after)."""

    def __init__(self, *turns: list[dict[str, Any]]) -> None:
        self.turns = turns
        self.seen: list[str] = []  # the last message of each request

    async def model_name(self) -> str:
        return "script"

    async def close_loop_client(self) -> None:
        pass

    async def chat(self, messages, tools=None, **_kwargs):
        self.seen.append(str(messages[-1]["content"]))
        turn = self.turns[min(len(self.seen), len(self.turns)) - 1]
        return {"content": "", "tool_calls": turn}


_DONE = [_tc("c", "complete", report="done")]


async def test_a_message_after_the_end_is_refused_not_lost(tmp_path: Path) -> None:
    """Ended with /done, a session writes a closing story entry (up to a
    minute). A chat message sent meanwhile was "delivered" to a CEO nobody
    would run again, after its last save; and the session kept its slot."""

    class _SlowNarrator:
        async def chat(self, *_a, **_kw):
            await told.wait()
            return {"content": "And so it ends.", "tool_calls": []}

    told = ThreadEvent()
    saved_llm = narrator_module.LLM
    with isolated(tmp_path):
        object.__setattr__(CONFIG, "narrator", True)  # (isolated puts it back)
        narrator_module.LLM = _SlowNarrator()  # type: ignore[assignment]
        agent_module.LLM = _Script(_DONE)  # type: ignore[assignment]
        broker = PromptBroker()
        manager = SessionManager(
            broker=broker, console=quiet_console(), options=RunOptions()
        )
        hub = WebHub(manager, broker, mode="serve", server_info={})
        await hub.start()
        try:
            first = manager.start_new("first job")
            sid = first.session_id
            await _wait_for(lambda: broker.pending_for(sid) is not None)
            assert [r["session_id"] for r in hub.server_state()["running"]] == [sid]
            ceo = first.ceo
            assert ceo is not None
            broker.reply(broker.pending_for(sid).id, "/done")  # type: ignore[union-attr]
            await _wait_for(lambda: hub.views[sid].phase == "ended")
            await _wait_for(lambda: first.closing)
            assert not first.finished.done(), "still writing its closing entry"

            assert hub.server_state()["running"] == [], "listed as running"
            conn = Connection(None)  # type: ignore[arg-type]
            conn.session_id = sid
            for msg in (
                {"t": "chat_send", "text": "add a dark mode"},
                {"t": "agent_message", "agent_id": ceo.id, "text": "hello?"},
            ):
                try:
                    await hub.handle(conn, msg)
                except CommandError as e:
                    assert "Resume it" in str(e), e
                else:
                    raise AssertionError(f"{msg['t']} was taken by an ended session")
            # (A click that was on its way as it ended.)
            try:
                await first.call(lambda: ceo.post_user_message("too late"))
            except RuntimeError as e:
                assert "has ended" in str(e), e
            else:
                raise AssertionError("reached an agent of an ended session")
            assert ceo.inbox == [], ceo.inbox

            # Its slot (there's one) is free for another...
            second = manager.start_new("second job")
            await _wait_for(lambda: broker.pending_for(second.session_id) is not None)
            assert not first.finished.done()
            # ... and resuming it doesn't wait for the story.
            manager.max_sessions = 2
            again = await asyncio.wait_for(manager.resume_async(sid), 5)
            assert first.finished.done() and again.running
            await _wait_for(lambda: broker.pending_for(sid) is not None)
        finally:
            told.set()
            await manager.shutdown()
            await hub.stop()
            narrator_module.LLM = saved_llm
    print("[a_message_after_the_end_is_refused_not_lost] OK")


async def test_the_last_save_comes_after_closing_even_when_stopped(
    tmp_path: Path,
) -> None:
    """Closed first, then the last save: a message is in it or refused. And
    a Stop that lands between the two doesn't skip the save."""
    steps: list[str] = []
    at_the_wait = asyncio.Event()
    cancel_tree_tasks = runner_module.cancel_tree_tasks

    async def slow_cancel(org: Any, timeout: float = 2.0) -> None:
        if "closing" in steps:
            at_the_wait.set()
            await asyncio.sleep(30)
        await cancel_tree_tasks(org, timeout)

    with isolated(tmp_path):
        agent_module.LLM = _Script(_DONE)  # type: ignore[assignment]
        session = Session.create("end it")
        broker = PromptBroker()
        auto_answer(broker, [None])
        runner = SessionRunner(
            session,
            Agent(name="CEO", role_type="ceo", system_prompt="..."),
            broker=broker,
            console=quiet_console(),
            event_logger=None,
            options=RunOptions(),
            on_closing=lambda: steps.append("closing"),
        )
        save = runner._save

        async def noted_save() -> bool:
            steps.append("save")
            return await save()

        runner._save = noted_save  # type: ignore[method-assign]
        runner_module.cancel_tree_tasks = slow_cancel  # type: ignore[assignment]
        try:
            run = asyncio.create_task(runner.run("end it"))
            await asyncio.wait_for(at_the_wait.wait(), 5)
            run.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await run
        finally:
            runner_module.cancel_tree_tasks = cancel_tree_tasks
    assert steps.count("closing") == 1 and steps[-2:] == ["closing", "save"], steps
    print("[the_last_save_comes_after_closing_even_when_stopped] OK")


async def _async_tests(root: Path) -> None:
    await test_a_message_after_the_end_is_refused_not_lost(root / "closing")
    await test_the_last_save_comes_after_closing_even_when_stopped(root / "save")


def main() -> int:
    root = Path(tempfile.mkdtemp(prefix="tg-end-"))
    asyncio.run(_async_tests(root))
    print("\nAll session end tests passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
