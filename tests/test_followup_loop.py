"""Multi-turn interactive session: CEO completes, user gives a follow-up,
CEO completes again. Exercises the follow-up prompt and the /done, /retry
and /reset commands through the real SessionRunner + PromptBroker (the
same path the web UI and the terminal use).

Run with: python -m tests.test_followup_loop
"""

from __future__ import annotations

import asyncio
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from taskgenie import agent as agent_module
from taskgenie.agent import Agent
from taskgenie.config import CONFIG
from taskgenie.interaction import PromptBroker
from taskgenie.org import current_org
from taskgenie.prompts import CEO_ROLE_PROMPT
from taskgenie.runner import RunOptions, SessionRunner, plan_resume, reset_team
from taskgenie.session import PROJECTS_ROOT_ENV, Session
from tests.helpers import auto_answer, quiet_console
from tests.test_loop import ScriptedLLM, tc


class TwoTurnLLM(ScriptedLLM):
    """CEO completes twice -- once on the initial task, once on a follow-up."""

    def _respond(self, who, turn, messages):
        if turn == 0:
            return {
                "content": "Initial task. Doing it now.",
                "tool_calls": [
                    tc(
                        "c1",
                        "complete",
                        report="# Initial answer\n\nDone.\n\n## Process retrospective\n\nClean first run.",
                    )
                ],
            }
        if turn == 1:
            # By turn 1 we should be processing a follow-up.
            last_user = messages[-1]["content"]
            assert "USER FOLLOW-UP" in last_user
            assert "make it harder" in last_user.lower()
            return {
                "content": "Applying follow-up.",
                "tool_calls": [
                    tc(
                        "c2",
                        "complete",
                        report="# Updated answer\n\nMade it harder.\n\n## Process retrospective\n\nClean second turn.",
                    )
                ],
            }
        return {"content": "?", "tool_calls": [tc("x", "complete", report="?")]}


def _setup_session(tmp_path: Path) -> Session:
    object.__setattr__(CONFIG, "data_dir", str(tmp_path / "data"))
    CONFIG.sessions_dir.mkdir(parents=True, exist_ok=True)
    os.environ[PROJECTS_ROOT_ENV] = str(tmp_path / "projects")
    current_org().agents.clear()
    session = Session.create("multi-turn task")
    current_org().scratch_root = str(session.scratch_root)
    current_org().workspace_root = str(session.project_dir)
    return session


def _runner(session: Session, ceo: Agent, broker: PromptBroker) -> SessionRunner:
    return SessionRunner(
        session,
        ceo,
        broker=broker,
        console=quiet_console(),
        event_logger=None,
        options=RunOptions(),
    )


async def test_followup_round_trip(tmp_path: Path) -> None:
    """CEO completes -> user gives a follow-up -> CEO completes again -> /done."""
    original_data_dir = CONFIG.data_dir
    try:
        session = _setup_session(tmp_path)
        agent_module.LLM = TwoTurnLLM()  # type: ignore[assignment]
        ceo = Agent(name="CEO", role_type="ceo", system_prompt=CEO_ROLE_PROMPT)
        broker = PromptBroker()
        prompts = auto_answer(broker, ["make it harder", "/done"])

        rc = await _runner(session, ceo, broker).run(session.data.task)

        assert rc == 0
        assert [p.kind for p in prompts] == ["followup", "followup"]
        # The first follow-up prompt carries the report the UI shows.
        assert "Initial answer" in prompts[0].data["report"]
        kinds = [h["kind"] for h in session.data.history]
        assert kinds.count("done") >= 2
        followup_entry = next(
            h for h in session.data.history if h["kind"] == "followup"
        )
        assert "make it harder" in followup_entry["text"]
        assert session.data.status == "done"
        md_path = session.root_dir / "final.md"
        assert "Updated answer" in md_path.read_text(encoding="utf-8")
    finally:
        object.__setattr__(CONFIG, "data_dir", original_data_dir)
    print("[followup_round_trip] OK")


async def test_retry_replays_last_followup(tmp_path: Path) -> None:
    """/retry reuses the previous follow-up."""

    class ThreeTurnLLM(ScriptedLLM):
        def _respond(self, who, turn, messages):
            return {
                "content": f"turn {turn}",
                "tool_calls": [
                    tc(f"c{turn}", "complete", report=f"turn-{turn} report")
                ],
            }

    original_data_dir = CONFIG.data_dir
    try:
        session = _setup_session(tmp_path)
        agent_module.LLM = ThreeTurnLLM()  # type: ignore[assignment]
        ceo = Agent(name="CEO", role_type="ceo", system_prompt=CEO_ROLE_PROMPT)
        broker = PromptBroker()
        auto_answer(broker, ["tweak A", "/retry", "/done"])

        rc = await _runner(session, ceo, broker).run(session.data.task)

        assert rc == 0
        followups = [h for h in session.data.history if h["kind"] == "followup"]
        assert [f["text"] for f in followups] == ["tweak A", "tweak A"]
    finally:
        object.__setattr__(CONFIG, "data_dir", original_data_dir)
    print("[retry_replays_last_followup] OK")


async def test_retry_without_previous_followup_keeps_prompt_open(
    tmp_path: Path,
) -> None:
    """/retry before any follow-up is a notice, not the end of the session."""

    class OneTurnLLM(ScriptedLLM):
        def _respond(self, who, turn, messages):
            return {
                "content": "",
                "tool_calls": [tc(f"c{turn}", "complete", report="r")],
            }

    original_data_dir = CONFIG.data_dir
    try:
        session = _setup_session(tmp_path)
        agent_module.LLM = OneTurnLLM()  # type: ignore[assignment]
        ceo = Agent(name="CEO", role_type="ceo", system_prompt=CEO_ROLE_PROMPT)
        broker = PromptBroker()
        prompts = auto_answer(broker, ["/retry", "/done"])

        rc = await _runner(session, ceo, broker).run(session.data.task)

        assert rc == 0
        assert len(prompts) == 2
        assert "No previous follow-up" in prompts[1].data["notice"]
    finally:
        object.__setattr__(CONFIG, "data_dir", original_data_dir)
    print("[retry_without_previous_followup_keeps_prompt_open] OK")


class _OneReportLLM(ScriptedLLM):
    """Completes every turn; keeps the messages that started them."""

    def __init__(self) -> None:
        super().__init__()
        self.asked: list[str] = []

    def _respond(self, who, turn, messages):
        self.asked.append(messages[-1]["content"])
        return {"content": "", "tool_calls": [tc(f"c{turn}", "complete", report="r")]}


async def test_retry_finds_a_followup_given_before_a_resume(tmp_path: Path) -> None:
    """/retry knew only the follow-ups given since the process started, and
    not the first one a resumed session was given either."""
    original_data_dir = CONFIG.data_dir
    try:
        session = _setup_session(tmp_path)
        agent_module.LLM = _OneReportLLM()  # type: ignore[assignment]
        ceo = Agent(name="CEO", role_type="ceo", system_prompt=CEO_ROLE_PROMPT)
        broker = PromptBroker()
        auto_answer(broker, ["add tests", "/done"])
        assert await _runner(session, ceo, broker).run(session.data.task) == 0

        # (The session as a resume finds it: a runner that knows nothing.)
        broker = PromptBroker()
        prompts = auto_answer(broker, ["/retry", "/done"])
        assert await _runner(session, ceo, broker).run(plan=plan_resume(session)) == 0

        followups = [h["text"] for h in session.data.history if h["kind"] == "followup"]
        assert followups == ["add tests", "add tests"], followups
        assert not any("No previous" in p.data["notice"] for p in prompts)
    finally:
        object.__setattr__(CONFIG, "data_dir", original_data_dir)
    print("[retry_finds_a_followup_given_before_a_resume] OK")


async def test_a_followup_can_start_with_a_path(tmp_path: Path) -> None:
    """ "/workspace/game.py crashes" was refused as an unknown command."""
    path = "/workspace/game.py crashes on start, fix it"
    original_data_dir = CONFIG.data_dir
    try:
        session = _setup_session(tmp_path)
        llm = _OneReportLLM()
        agent_module.LLM = llm  # type: ignore[assignment]
        ceo = Agent(name="CEO", role_type="ceo", system_prompt=CEO_ROLE_PROMPT)
        broker = PromptBroker()
        prompts = auto_answer(broker, [path, "/undo", "/done"])
        assert await _runner(session, ceo, broker).run(session.data.task) == 0
        assert path in llm.asked[1], llm.asked
        # A command that isn't one still is.
        assert "Unknown command /undo" in prompts[2].data["notice"]
        assert len(llm.asked) == 2, llm.asked
    finally:
        object.__setattr__(CONFIG, "data_dir", original_data_dir)
    print("[a_followup_can_start_with_a_path] OK")


async def test_reset_fires_team_but_keeps_ceo(tmp_path: Path) -> None:
    """/reset fires every subordinate, records history, keeps CEO + workspace."""
    original_data_dir = CONFIG.data_dir
    try:
        session = _setup_session(tmp_path)
        ceo = Agent(name="CEO", role_type="ceo", system_prompt="...")
        mgr = Agent(
            name="Mgr", role_type="manager", system_prompt="...", parent=ceo, depth=1
        )
        ceo.children.append(mgr)
        worker = Agent(
            name="Worker", role_type="worker", system_prompt="...", parent=mgr, depth=2
        )
        mgr.children.append(worker)
        (session.project_dir / "keepme.txt").write_text("preserved", encoding="utf-8")

        fired = await reset_team(session, ceo)

        assert fired == 2  # mgr + worker
        assert ceo.status != "fired"
        assert mgr.status == "fired"
        assert worker.status == "fired"
        assert ceo.children == []
        # Fired agents are dropped from the registry (so successive resets
        # don't grow state.json); the web view still shows them as fired.
        assert set(current_org().agents) == {ceo.id}
        last_msg = ceo.messages[-1]
        assert last_msg["role"] == "user" and "/reset" in last_msg["content"]
        assert (session.project_dir / "keepme.txt").read_text(
            encoding="utf-8"
        ) == "preserved"
        reset_entries = [h for h in session.data.history if h["kind"] == "reset"]
        assert len(reset_entries) == 1
        assert reset_entries[0]["payload"]["fired_count"] == 2
    finally:
        object.__setattr__(CONFIG, "data_dir", original_data_dir)
    print("[reset_fires_team_but_keeps_ceo] OK")


async def main() -> int:
    with tempfile.TemporaryDirectory() as d:
        await test_followup_round_trip(Path(d))
    with tempfile.TemporaryDirectory() as d:
        await test_retry_replays_last_followup(Path(d))
    with tempfile.TemporaryDirectory() as d:
        await test_retry_without_previous_followup_keeps_prompt_open(Path(d))
    with tempfile.TemporaryDirectory() as d:
        await test_retry_finds_a_followup_given_before_a_resume(Path(d))
    with tempfile.TemporaryDirectory() as d:
        await test_a_followup_can_start_with_a_path(Path(d))
    with tempfile.TemporaryDirectory() as d:
        await test_reset_fires_team_but_keeps_ceo(Path(d))
    print("\nAll follow-up loop tests passed.")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
