"""A session's name: the CEO's on its first run, or the user's, which stays.

Standalone: `python -m tests.test_session_names`. No model is used.
"""

from __future__ import annotations

import asyncio
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

from taskgenie import agent as agent_module
from taskgenie import terminal
from taskgenie.config import CONFIG
from taskgenie.interaction import Prompt, PromptBroker
from taskgenie.replay import build_view
from taskgenie.runner import RunOptions, SessionManager
from taskgenie.session import NAME_CHARS, Session, clean_name
from taskgenie.tools.registry import REGISTRY
from taskgenie.web.hub import CommandError, Connection, WebHub
from tests.helpers import ThreadEvent, quiet_console
from tests.test_sessions import _tc, _wait_for
from tests.test_web_ui import isolated

TASK = "# Task\n\nBuild a platformer with ball pits.\nIt must run in a browser, and ..."


class _NamingLLM:
    """The CEO names the session and, once `go` is set, tries another name
    and completes."""

    def __init__(self, *names: str) -> None:
        self.names = names
        self.go = ThreadEvent()
        self.told: list[str] = []

    async def model_name(self) -> str:
        return "naming"

    async def chat(self, messages: list, tools: Any = None, **_kwargs: Any) -> dict:
        told = [m["content"] for m in messages if m.get("role") == "tool"]
        self.told = told
        if len(told) < len(self.names):
            if told:
                await self.go.wait()
            name = self.names[len(told)]
            calls = [_tc(f"n{len(told)}", "name_session", name=name)]
        else:
            calls = [_tc("c", "complete", report="done")]
        return {"content": "", "tool_calls": calls}


def test_names_are_one_short_line(tmp_path: Path) -> None:
    assert clean_name(' "Ball-pit\n  platformer" ') == "Ball-pit platformer"
    assert clean_name("## C# parser") == "C# parser"
    assert clean_name("evil\x1b[2Jname\u202e") == "evil [2Jname"
    long = clean_name("word " * 40)
    assert len(long) <= NAME_CHARS and long.endswith("word\u2026")
    for empty in ("", "  \n", '""'):
        try:
            clean_name(empty)
            raise AssertionError(f"took {empty!r} for a name")
        except ValueError:
            pass
    with isolated(tmp_path):
        # Not named yet: how its task starts, not all of it.
        assert Session.create(TASK).name == "Task"
        assert Session.create("Fix the login page\nDetails: ...").name == (
            "Fix the login page"
        )
        assert len(Session.create("explain " * 50).name) <= 60
    others = [*REGISTRY.management_tools(), *REGISTRY.work_tools()]
    assert "name_session" in {t["function"]["name"] for t in REGISTRY.ceo_only_tools()}
    assert "name_session" not in {t["function"]["name"] for t in others}
    print("[names_are_one_short_line] OK")


async def test_the_ceo_names_it_the_users_name_stays(tmp_path: Path) -> None:
    llm = _NamingLLM("Ball-pit platformer", "Something else")
    saved_llm, saved_narrator = agent_module.LLM, CONFIG.narrator
    object.__setattr__(CONFIG, "narrator", False)
    agent_module.LLM = llm  # type: ignore[assignment]
    with isolated(tmp_path):
        broker = PromptBroker()
        manager = SessionManager(
            broker=broker, console=quiet_console(), options=RunOptions()
        )
        hub = WebHub(manager, broker, mode="serve", server_info={})
        await hub.start()
        conn = Connection(None)  # type: ignore[arg-type]
        try:
            active = manager.start_new(TASK)
            sid = conn.session_id = active.session_id

            def shown() -> list[str]:
                view = hub.views[sid].session_json()["info"]["name"]
                return [view, *(r["name"] for r in hub.server_state()["running"])]

            await _wait_for(lambda: active.session.name == "Ball-pit platformer")
            await _wait_for(lambda: shown() == ["Ball-pit platformer"] * 2)

            rename = {"t": "rename_session", "session_id": sid}
            out = await hub.handle(conn, {**rename, "name": "  My game\n"})
            assert out == {"name": "My game"}
            await _wait_for(lambda: shown() == ["My game"] * 2)
            # On disk soon, though no agent has done anything since.
            await _wait_for(lambda: Session.list_all()[0]["name"] == "My game")
            for bad, why in ((" ", "a name first"), ('""', "can't be empty")):
                try:
                    await hub.handle(conn, {**rename, "name": bad})
                    raise AssertionError(f"took {bad!r}")
                except CommandError as e:
                    assert why in str(e), e

            llm.go.set()  # the CEO tries again
            await _wait_for(lambda: broker.pending_for(sid) is not None)
            assert 'named this session "My game"' in llm.told[1], llm.told
            await manager.stop(sid)
            saved = Session.load(sid, agents=False)
            assert (saved.name, saved.data.task) == ("My game", TASK)
            final = json.loads((saved.root_dir / "final.json").read_text())
            assert final["name"] == "My game" and final["task"] == TASK

            # Renamed once it's over: its file, the open view, a replay (whose
            # log still says the old name).
            out = await hub.handle(conn, {**rename, "name": "Ball pit 1"})
            assert out == {"name": "Ball pit 1"} and shown() == ["Ball pit 1"]
            view, _rows = build_view(Session.load(sid, agents=False))
            assert view.info["name"] == "Ball pit 1"
        finally:
            llm.go.set()
            await manager.shutdown()
            await hub.stop()
            agent_module.LLM = saved_llm
            object.__setattr__(CONFIG, "narrator", saved_narrator)
    print("[the_ceo_names_it_the_users_name_stays] OK")


def test_renaming_a_saved_session_changes_only_that(tmp_path: Path) -> None:
    with isolated(tmp_path):
        session = Session.create(TASK)
        session.data.retired_tokens = 7
        session.save()
        before = json.loads(session.state_path.read_text())
        assert Session.rename_saved(session.session_id, "Ball pit") == "Ball pit"
        after = json.loads(session.state_path.read_text())
        assert after == {**before, "name": "Ball pit", "named_by": "user"}
        assert not Session.run_lock_held(session.root_dir)

        # Another process runs it: that one has its state, and would save
        # over the name.
        session.acquire_run_lock()
        try:
            Session.rename_saved(session.session_id, "Lost")
            raise AssertionError("renamed a session that's running elsewhere")
        except RuntimeError:
            pass
        finally:
            session.release_run_lock()
        assert Session.load(session.session_id).name == "Ball pit"
        for unknown in ("2026-01-01-none-00000000", "../sessions"):
            try:
                Session.rename_saved(unknown, "x")
                raise AssertionError(f"renamed {unknown}")
            except FileNotFoundError:
                pass
            assert not (CONFIG.sessions_dir / unknown / "session.lock").exists()
    print("[renaming_a_saved_session_changes_only_that] OK")


def test_a_name_isnt_markup_in_the_terminal() -> None:
    """The CEO writes it, and it's in the title of a prompt's panel."""
    console = quiet_console()
    prompt = Prompt(id="p", kind="followup", session_id="s-a3f9", data={})
    with console.capture() as out:
        terminal.print_prompt(console, prompt, None, session_label="#a3f9 [red]x[/y]")
    assert "[red]x[/y]" in out.get(), out.get()
    print("[a_name_isnt_markup_in_the_terminal] OK")


def main() -> int:
    root = Path(tempfile.mkdtemp(prefix="tg-names-"))
    for name in ("short", "live", "saved"):
        (root / name).mkdir()
    test_names_are_one_short_line(root / "short")
    asyncio.run(test_the_ceo_names_it_the_users_name_stays(root / "live"))
    test_renaming_a_saved_session_changes_only_that(root / "saved")
    test_a_name_isnt_markup_in_the_terminal()
    print("\nAll session name tests passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
