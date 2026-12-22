"""The CEO hears its team while it waits for the user: at a question or a
blocker the team goes on, and what a manager asked lay unread until the user
answered. It's woken to answer, and the user's answer still starts its turn.

Standalone: `python -m tests.test_ceo_mail`. No real model is used.
"""

from __future__ import annotations

import asyncio
import sys
import tempfile
from pathlib import Path
from typing import Any

from taskgenie import runner as runner_module
from taskgenie.agent import Agent
from taskgenie.interaction import Prompt, PromptBroker
from taskgenie.org import current_org
from taskgenie.runner import RunOptions, SessionRunner
from taskgenie.session import Session
from tests.fakes import ScriptLLM, reply
from tests.helpers import (
    BusRecorder,
    install,
    isolated,
    make_team,
    quiet_console,
    tc,
    wait_for,
)


class _Company:
    """A CEO that hires Eng, gives it work and asks the user something; Eng
    asks the CEO something once the user has the question."""

    def __init__(self, first: str = "ask_user", early: bool = False) -> None:
        self.broker = PromptBroker()
        self.prompts: list[Prompt] = []
        self.broker.add_listener(self._on_prompt)
        self.first = first
        self.early = early  # (Eng asks before the user has the question.)
        self.eng_heard: list[str] = []
        self.ceo_saw: list[str] = []
        self.answering = asyncio.Event()
        self.answer_now = asyncio.Event()
        self.llm = ScriptLLM({"CEO": self.ceo, "Eng": self.eng})

    def _on_prompt(self, action: str, prompt: Prompt) -> None:
        if action == "open":
            self.prompts.append(prompt)

    def agent(self, name: str) -> Agent:
        return next(a for a in current_org().agents.values() if a.name == name)

    async def ceo(self, n: int, messages: list) -> dict[str, Any]:
        said = str(messages[-1]["content"])
        self.ceo_saw.append(said)
        if n == 0:
            hire = {"name": "Eng", "role_type": "manager", "role_prompt": "Owns it."}
            return reply(tc("h", "hire", **hire))
        if n == 1:
            eng = self.agent("Eng").id
            return reply(tc("a", "assign", agent_id=eng, task="Build it."))
        if n == 2:
            if self.early:
                await wait_for(lambda: bool(self.agent("CEO").inbox))
            if self.first == "ask_user":
                return reply(tc("q", "ask_user", question="Red or blue?"))
            return reply(tc("b", "report_blocker", reason="No key.", needs="A key."))
        if "You're between assignments" in said:
            self.answering.set()
            await self.answer_now.wait()
            # (Tried first: the user has a question already.)
            return reply(tc("q2", "ask_user", question="V8?"))
        if "You're only answering a message" in said:
            return reply(tc("c", "complete", report="V8."))
        if "await_results" not in said and "Red" in said:
            handles = list(self.agent("CEO").task_assignments)
            return reply(tc("w", "await_results", task_handles=handles))
        return reply(tc(f"c{n}", "complete", report="All built."))

    async def eng(self, n: int, messages: list) -> dict[str, Any]:
        if n == 0:
            await wait_for(lambda: self.early or bool(self.prompts))
            return reply(tc("m", "message", to="manager", text="Which engine?"))
        if n == 1:
            self.eng_heard.append(str(messages[-1]["content"]))
            return reply(tc("w", "wait_for_messages", seconds=20))
        self.eng_heard.append(str(messages[-1]["content"]))
        return reply(tc("c", "complete", report="Built."))


async def _run(company: _Company) -> tuple[SessionRunner, asyncio.Task[int]]:
    session = Session.create("build an engine")
    current_org().scratch_root = str(session.scratch_root)
    ceo = Agent(name="CEO", role_type="ceo", system_prompt="CEO of TaskGenie")
    runner = SessionRunner(
        session,
        ceo,
        broker=company.broker,
        console=quiet_console(),
        event_logger=None,
        options=RunOptions(),
    )
    return runner, asyncio.ensure_future(runner.run(session.data.task))


async def _reached(tmp_path: Path, first: str, kind: str, early: bool = False) -> None:
    company = _Company(first, early)
    with isolated(tmp_path):
        restore, bus = install(company.llm), BusRecorder()
        try:
            _runner, run = await _run(company)
            await asyncio.wait_for(company.answering.wait(), 5)
            assert ("woken to answer" in company.eng_heard[0]) is not early
            company.answer_now.set()
            await wait_for(lambda: len(company.eng_heard) == 2)
            assert company.eng_heard[1].endswith(": V8."), company.eng_heard
            # The user's question is as it was: one prompt, still open.
            ceo = company.agent("CEO")
            await wait_for(lambda: not ceo._busy())
            assert [p.kind for p in company.prompts] == [kind]
            view = bus.projection().agents[ceo.id]
            if first == "ask_user":
                assert (view.status, view.question) == ("asking", "Red or blue?")
            else:
                assert (view.status, view.blocker_reason) == ("blocked", "No key.")
            assert ceo.status == "blocked"
            assert company.broker.reply(company.prompts[0].id, "Red")
            await wait_for(lambda: len(company.prompts) == 2)
            assert company.prompts[1].kind == "followup"
            assert any("Red" in s for s in company.ceo_saw), company.ceo_saw
            company.broker.reply(company.prompts[1].id, None)
            assert await asyncio.wait_for(run, 5) == 0
        finally:
            bus.close()
            restore()


async def test_a_manager_reaches_the_ceo_while_the_user_thinks(tmp_path: Path) -> None:
    await _reached(tmp_path / "question", "ask_user", "question")
    await _reached(tmp_path / "blocker", "report_blocker", "blocker")
    print("[a_manager_reaches_the_ceo_while_the_user_thinks] OK")


async def test_mail_from_before_the_question_is_answered_too(tmp_path: Path) -> None:
    """It came while the CEO was writing the question."""
    await _reached(tmp_path / "early", "ask_user", "question", early=True)
    print("[mail_from_before_the_question_is_answered_too] OK")


async def _answered_meanwhile(tmp_path: Path, seconds: float) -> None:
    saved = runner_module._CEO_ANSWER_SECONDS
    runner_module._CEO_ANSWER_SECONDS = seconds
    company = _Company()
    with isolated(tmp_path):
        restore = install(company.llm)
        try:
            _runner, run = await _run(company)
            await asyncio.wait_for(company.answering.wait(), 5)
            assert company.broker.reply(company.prompts[0].id, "Red")
            await asyncio.sleep(0.05)
            assert not any("Red" in s for s in company.ceo_saw), "two runs"
            if seconds > 1:
                company.answer_now.set()
            await wait_for(lambda: len(company.eng_heard) == 2)
            heard = company.eng_heard[1]
            assert ("V8." in heard) == (seconds > 1), heard
            assert ("stopped before answering" in heard) == (seconds < 1), heard
            await wait_for(lambda: len(company.prompts) == 2)
            assert any("Red" in s for s in company.ceo_saw), company.ceo_saw
            company.broker.reply(company.prompts[1].id, None)
            assert await asyncio.wait_for(run, 5) == 0
        finally:
            runner_module._CEO_ANSWER_SECONDS = saved
            restore()


async def test_the_users_answer_doesnt_wait_long_for_it(tmp_path: Path) -> None:
    """Answered while the CEO is writing to the manager: its turn starts when
    that's done, or a while after without it -- and the manager hears so."""
    await _answered_meanwhile(tmp_path / "stopped", 0.2)
    await _answered_meanwhile(tmp_path / "finished", 5.0)
    print("[the_users_answer_doesnt_wait_long_for_it] OK")


async def test_what_the_user_typed_stays_for_the_next_turn() -> None:
    """The CEO answering a manager doesn't read the user's message as its
    mail: it's the follow-up its session starts a turn with."""
    llm = ScriptLLM({"CEO": lambda _n, _m: reply(tc("c", "complete", report="V8."))})
    restore = install(llm)
    try:
        ceo = Agent(name="CEO", role_type="ceo", system_prompt="CEO of TaskGenie")
        eng = Agent(
            name="Eng",
            role_type="manager",
            system_prompt="You are Eng, a manager",
            parent=ceo,
            depth=1,
        )
        ceo.children.append(eng)
        eng.status = "working"
        ceo.post_user_message("Now add sound.")
        await eng._tool_message("manager", "Which engine?")
        await wait_for(lambda: bool(eng.inbox) and not ceo._busy())
        assert eng.inbox[0]["text"] == "V8.", eng.inbox
        assert [m["text"] for m in ceo.inbox] == ["Now add sound."]
        assert "Now add sound." not in str(ceo.messages)
    finally:
        restore()
    print("[what_the_user_typed_stays_for_the_next_turn] OK")


async def test_waiting_ends_only_for_mail_the_ceo_is_shown() -> None:
    """With the user's next message in its mailbox, the CEO -- answering a
    manager -- waited for messages, was told "you have new messages; they're
    shown next", was shown none, and waited again: a call to the model each
    time, for nothing."""
    said: list[str] = []

    async def answers(n: int, messages: list[dict[str, Any]]) -> dict[str, Any]:
        said.extend(m["content"] for m in messages[-1:] if m["role"] == "tool")
        if n == 0:
            asyncio.get_running_loop().call_later(
                0.3, ceo.post_user_message, "And make it blue."
            )
            return reply(tc("w", "wait_for_messages", seconds=1))
        return reply(tc("c", "complete", report="V8."))

    restore = install(ScriptLLM({"CEO": answers}))
    try:
        ceo, eng, _dev = make_team()
        eng.status = "working"
        ceo.post_user_message("Now add sound.")
        await eng._tool_message("manager", "Which engine?")
        await wait_for(lambda: bool(eng.inbox) and not ceo._busy())
        assert said == ["No messages arrived in 1s."], said
        assert len(ceo.inbox) == 2, ceo.inbox
    finally:
        restore()
    print("[waiting_ends_only_for_mail_the_ceo_is_shown] OK")


async def _async_tests(root: Path) -> None:
    await test_a_manager_reaches_the_ceo_while_the_user_thinks(root / "asks")
    await test_mail_from_before_the_question_is_answered_too(root / "early")
    await test_the_users_answer_doesnt_wait_long_for_it(root / "answers")
    await test_what_the_user_typed_stays_for_the_next_turn()
    await test_waiting_ends_only_for_mail_the_ceo_is_shown()


def main() -> int:
    with tempfile.TemporaryDirectory() as d:
        asyncio.run(_async_tests(Path(d)))
    print("All CEO mail tests passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
