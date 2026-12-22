"""The terminal: what an agent wrote is printed as plain text, with no markup
and no escape sequences; the command line; and answering several sessions.

Standalone: `python -m tests.test_terminal`. No model is used.
"""

from __future__ import annotations

import asyncio
import io
import sys
import tempfile
from pathlib import Path

from rich.console import Console
from rich.text import Text

from taskgenie.__main__ import _wire_terminal
from taskgenie.events import SESSION_ID, Event
from taskgenie.interaction import (
    Prompt,
    PromptBroker,
    pick_terminal_prompt,
    session_tag,
)
from taskgenie.runner import SessionRunner
from taskgenie.session import Session
from taskgenie.stats import AgentSummary, RunStats, render_panel
from taskgenie.terminal import EventPrinter, format_event, print_prompt
from taskgenie.viewmodel import ViewModel
from tests.fakes import FakeManager
from tests.helpers import isolated, wait_for

# -- agents' text is only text ------------------------------------------------------


def _terminal_line(event: Event) -> str:
    """Render an event the way the terminal prints it (plain Text, never
    parsed as Rich markup) and return what a user would see."""
    line = format_event(event)
    assert line is not None
    buf = Console(
        file=io.StringIO(),
        force_terminal=False,
        width=300,
        color_system=None,
        record=True,
    )
    buf.print(Text(line))
    return buf.export_text()


def test_agent_name_with_markup_is_escaped_in_log() -> None:
    """An LLM that picks the agent name `[red]EVIL[/]` must see exactly that
    in the web UI's log (the browser renders it as text) and in the
    terminal (printed as plain Text, never parsed as Rich markup)."""
    vm = ViewModel(None)
    vm.apply(
        Event("spawn", "a1", "[red]EVIL[/]", data={"role_type": "worker", "depth": 1})
    )
    entry = vm.log[-1]
    assert entry["agent_name"] == "[red]EVIL[/]"
    assert "[red]EVIL[/]" in entry["text"]
    out = _terminal_line(
        Event("spawn", "a1", "[red]EVIL[/]", data={"role_type": "worker"})
    )
    assert "[red]EVIL[/]" in out, out
    print("[agent_name_with_markup_is_escaped_in_log] OK")


def test_blocker_reason_with_markup_is_escaped_in_log() -> None:
    """A blocker reason containing markup must stay literal everywhere."""
    vm = ViewModel(None)
    vm.apply(Event("spawn", "a1", "Worker", data={"role_type": "worker", "depth": 1}))
    blocked = Event(
        "blocked",
        "a1",
        "Worker",
        data={
            "reason": "[link=file:///etc/passwd]click me[/link]",
            "needs": "[bold]hack everything[/]",
        },
    )
    vm.apply(blocked)
    assert "[link=file:///etc/passwd]click me[/link]" in vm.log[-1]["text"]
    assert vm.agents["a1"].blocker_needs == "[bold]hack everything[/]"
    out = _terminal_line(blocked)
    assert "[link=file:///etc/passwd]click me[/link]" in out, out
    print("[blocker_reason_with_markup_is_escaped_in_log] OK")


def test_tool_args_with_markup_is_escaped_in_log() -> None:
    """Tool arguments are LLM-generated; markup in them must stay literal."""
    vm = ViewModel(None)
    vm.apply(Event("spawn", "a1", "Worker", data={"role_type": "worker", "depth": 1}))
    vm.apply(
        Event(
            "tool_call",
            "a1",
            "Worker",
            data={"tool": "write", "args": {"content": "[red]boom[/]"}},
        )
    )
    assert "[red]boom[/]" in vm.log[-1]["text"], vm.log[-1]
    assert vm.agents["a1"].activity_log[-1]["tool_args"]["content"] == "[red]boom[/]"
    print("[tool_args_with_markup_is_escaped_in_log] OK")


def test_agent_text_is_not_rich_markup() -> None:
    a = AgentSummary(name="[bold]W[/]", role_type="worker", status="blocked")
    a.blocker = {"needs": "read access to [/data/input.csv]"}
    a.tool_calls["[x]"] += 1
    stats = RunStats(
        agents={"w": a},
        hires=0,
        fires=0,
        rehires=0,
        blockers_total=1,
        blockers_escalated_to_user=0,
        blockers_resolved_internally=1,
        reviews_accepted=0,
        reviews_rejected=0,
        tool_call_total=1,
        llm_calls_total=0,
        prompt_tokens_total=0,
        completion_tokens_total=0,
        questions_asked=0,
        follow_ups_total=0,
        duration_seconds=None,
        started_at=None,
        ended_at=None,
    )
    out = io.StringIO()
    Console(file=out, width=200, color_system=None).print(render_panel(stats))
    text = out.getvalue()
    assert "[/data/input.csv]" in text and "[bold]W[/]" in text, text
    print("[agent_text_is_not_rich_markup] OK")


ESC = "\x1b"


def test_agent_text_cant_send_terminal_escapes() -> None:
    evil = f"hi {ESC}]52;c;ZXZpbA=={chr(7)} {ESC}]0;title{chr(7)} {ESC}[2J done"
    out = io.StringIO()
    console = Console(file=out, force_terminal=True, width=200)
    printer = EventPrinter(lambda: ["s1"], console=console)
    printer.print_event(
        Event("chat", "ceo", "CEO", data={"role": "ceo", "text": evil}, session_id="s1")
    )
    prompt = Prompt(
        id="p",
        kind="question",
        data={"question": evil, "options": [evil]},
        session_id="s1",
    )
    print_prompt(console, prompt, None)
    text = out.getvalue()
    assert f"{ESC}]" not in text and f"{ESC}[2J" not in text, repr(text[:300])
    assert "hi" in text and "done" in text
    print("[agent_text_cant_send_terminal_escapes] OK")


def test_terminal_prints_are_cleaned() -> None:
    runner = SessionRunner.__new__(SessionRunner)
    import contextlib
    import io

    err = io.StringIO()
    with contextlib.redirect_stderr(err):
        runner._err("CEO asked: \x1b]52;c;ZXZpbA==\x07 hi")
    assert "\x1b" not in err.getvalue() and "hi" in err.getvalue()
    print("[terminal_prints_are_cleaned] OK")


# -- what's typed -------------------------------------------------------------------


def test_the_cli_takes_brackets(tmp_path: Path) -> None:
    from taskgenie.__main__ import _delete_session, _list_sessions, _show_tree

    with isolated(tmp_path):
        session = Session.create("tree")
        session.save()
        assert _list_sessions(filter_text="[/]") == 0
        assert _delete_session("a[/b]", force=True) == 1
        assert _show_tree(session.session_id) in (0, 1)
    print("[the_cli_takes_brackets] OK")


async def test_the_terminal_names_sessions_and_asks_which(tmp_path: Path) -> None:
    """W24: with two sessions waiting, the terminal answered whichever
    prompt opened last, and its panels didn't say whose they were."""
    broker = PromptBroker()
    out = io.StringIO()
    console = Console(file=out, width=120)
    manager = FakeManager()
    manager.max_sessions = 2
    a_sid, b_sid = "2026-01-01-shop-aaa1", "2026-01-01-blog-bbb2"
    for sid in (a_sid, b_sid):
        manager.add_running(sid)
    on_line = _wire_terminal(console, manager, broker, [], read_stdin=False)

    async def ask(sid: str, question: str) -> str | None:
        SESSION_ID.set(sid)
        return await broker.ask("question", {"question": question, "options": []})

    a = asyncio.create_task(ask(a_sid, "Which database (A)?"))
    b = asyncio.create_task(ask(b_sid, "Delete the old posts (B)?"))
    # (Said once both are asked: 10 ms wasn't always enough on a busy machine.)
    await wait_for(
        lambda: all(session_tag(sid) in out.getvalue() for sid in (a_sid, b_sid))
    )

    on_line("Postgres")
    await asyncio.sleep(0.01)
    assert not a.done() and not b.done(), "an untagged answer is ambiguous"
    assert "Several sessions are waiting" in out.getvalue()

    on_line(f"{session_tag(a_sid)} Postgres")
    await asyncio.sleep(0.01)
    assert a.done() and a.result() == "Postgres" and not b.done()
    on_line("no")  # only B is left: no tag needed
    await asyncio.sleep(0.01)
    assert b.result() == "no"

    target, _text, error = pick_terminal_prompt([], "#zzzz hi")
    assert target is None and error
    print("[the_terminal_names_sessions_and_asks_which] OK")


async def _async_tests(root: Path) -> None:
    await test_the_terminal_names_sessions_and_asks_which(root / "terminal")


def main() -> int:
    root = Path(tempfile.mkdtemp(prefix="tg-terminal-"))
    for name in ("cli", "terminal"):
        (root / name).mkdir()
    asyncio.run(_async_tests(root))
    test_agent_name_with_markup_is_escaped_in_log()
    test_blocker_reason_with_markup_is_escaped_in_log()
    test_tool_args_with_markup_is_escaped_in_log()
    test_agent_text_is_not_rich_markup()
    test_agent_text_cant_send_terminal_escapes()
    test_terminal_prints_are_cleaned()
    test_the_cli_takes_brackets(root / "cli")
    print("All terminal tests passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
