"""How a session ends: what's sent to it once it's over is refused, not lost,
and its slot is free, though it still writes its story's closing entry; a
headless run's result is what the CEO told the user, and a question it ended
on is asked again; half an emoji in a report, or a bad --output, costs only
itself.

Standalone: `python -m tests.test_session_end`. No model is used.
"""

from __future__ import annotations

import asyncio
import contextlib
import io
import json
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

from taskgenie import __main__ as main_module
from taskgenie import agent as agent_module
from taskgenie import narrator as narrator_module
from taskgenie import runner as runner_module
from taskgenie import terminal
from taskgenie.agent import Agent
from taskgenie.config import CONFIG
from taskgenie.events import BUS, Event
from taskgenie.interaction import PromptBroker
from taskgenie.runner import (
    RunOptions,
    SessionManager,
    SessionRunner,
    write_project_readme,
)
from taskgenie.session import Session
from taskgenie.web.hub import CommandError, Connection, WebHub
from tests.helpers import BusRecorder, ThreadEvent, auto_answer, quiet_console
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


async def _headless(
    start: Callable[[SessionManager], Any], **options: Any
) -> tuple[int | None, str, str, Session]:
    """One headless session: (exit code, stdout, stderr, session)."""
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        manager = SessionManager(
            broker=None,
            console=quiet_console(),
            options=RunOptions(headless=True, **options),
        )
        active = start(manager)
        code = await asyncio.wait_for(active.wait(), 10)
        await manager.shutdown()
    return code, out.getvalue(), err.getvalue(), active.session


async def test_a_headless_answer_is_the_result(tmp_path: Path) -> None:
    """A headless CEO that answers with `reply_to_user` and `stand_by`: exit
    code 0 and not a word on stdout."""
    script = (
        [_tc("a", "reply_to_user", text="The answer is 4.")],
        [_tc("b", "reply_to_user", text="(In base 10.)")],
        [_tc("s", "stand_by", note="answered")],
    )
    copy = tmp_path / "answer.html"
    with isolated(tmp_path):
        agent_module.LLM = _Script(*script)  # type: ignore[assignment]
        code, out, _err, session = await _headless(
            lambda m: m.start_new("2+2?"), extra_output=copy
        )
        assert (code, out) == (0, "The answer is 4.\n\n(In base 10.)\n"), (code, out)
        assert "The answer is 4." in copy.read_text(encoding="utf-8")
        assert not list(session.root_dir.glob("final.*")), "it's no report"

        agent_module.LLM = _Script(*script)  # type: ignore[assignment]
        code, out, _err, _session = await _headless(
            lambda m: m.start_new("2+2?"), json_output=True
        )
        result = json.loads(out)
        assert code == 0 and result["status"] == "done", result
        assert result["report"] == "The answer is 4.\n\n(In base 10.)", result

        # Nothing said: the note it stood by with.
        agent_module.LLM = _Script(script[-1])  # type: ignore[assignment]
        code, out, _err, _session = await _headless(lambda m: m.start_new("2+2?"))
        assert (code, out) == (0, "answered\n"), (code, out)
    print("[a_headless_answer_is_the_result] OK")


async def test_a_headless_question_is_asked_on_resume(tmp_path: Path) -> None:
    """A headless run that ends on a question (exit code 2) was saved as
    abandoned: resumed with a user there, it offered a follow-up, and the
    question was gone."""
    asks = [_tc("q", "ask_user", question="Red or blue?")]
    blocked = [_tc("b", "report_blocker", reason="no key", needs="an API key")]
    with isolated(tmp_path):
        for turn, status, kind in (
            (asks, "asking", "question"),
            (blocked, "blocked", "blocker"),
        ):
            agent_module.LLM = llm = _Script(turn, _DONE)  # type: ignore[assignment]
            code, _out, _err, session = await _headless(
                lambda m: m.start_new("paint it")
            )
            sid = session.session_id
            assert code == 2 and Session.load(sid).data.status == status
            broker = PromptBroker()
            prompts = auto_answer(broker, ["blue", None])
            manager = SessionManager(
                broker=broker, console=quiet_console(), options=RunOptions()
            )
            await asyncio.wait_for(manager.resume(sid).wait(), 10)
            await manager.shutdown()
            assert [p.kind for p in prompts] == [kind, "followup"], prompts
            assert "blue" in llm.seen[1], llm.seen

        # A finished session has nothing to resume headless: an error, and
        # its exit code says so too.
        code, out, _err, _session = await _headless(
            lambda m: m.resume(sid), json_output=True
        )
        assert code == 1 and json.loads(out)["status"] == "error", (code, out)
    print("[a_headless_question_is_asked_on_resume] OK")


async def test_half_an_emoji_doesnt_end_the_session(tmp_path: Path) -> None:
    r"""A model cut off `\ud83d\ude00` in its arguments: the report's file
    raised UnicodeEncodeError, and the finished session "crashed"."""
    report = "All done \ud83d and tested."
    with isolated(tmp_path):
        agent_module.LLM = _Script([_tc("c", "complete", report=report)])  # type: ignore[assignment]
        recorder = BusRecorder()
        try:
            code, out, _err, session = await _headless(lambda m: m.start_new("do it"))
            reports = [e for e in recorder.events() if e.kind == "report"]
        finally:
            recorder.close()
        assert code == 0 and "All done " in out and len(reports) == 1, (code, out)
        assert sorted(reports[0].data["artifacts"]) == ["html", "json", "md"]
        assert "and tested." in (session.project_dir / "README.md").read_text("utf-8")

        # (Whatever cleans the model's text before: what writes it copes.)
        session = Session.create("write it")
        written = write_project_readme(session, report)
        assert written is not None and "and tested." in written[0].read_text("utf-8")
        docs = runner_module.report_documents(
            session, {"agents": [], "ceo_follow_ups": []}, report, None
        )
        for path in runner_module.write_final(session, docs).values():
            assert "and tested." in path.read_text("utf-8")
        assert terminal.clean(report) == "All done  and tested."
    print("[half_an_emoji_doesnt_end_the_session] OK")


async def test_an_event_that_cant_be_printed_costs_only_its_line() -> None:
    """One exception in the terminal's printer ended it: no event line, for
    any session, until a restart."""
    out = io.StringIO()
    printer = terminal.EventPrinter(lambda: ["s"], stream=out)
    print_event = printer.print_event

    def flaky(event: Event) -> None:
        if event.data.get("message") == "bad":
            raise UnicodeEncodeError("utf-8", "\ud83d", 0, 1, "surrogates not allowed")
        print_event(event)

    printer.print_event = flaky  # type: ignore[method-assign]
    printer.start()
    try:
        for text in ("bad", "good"):
            BUS.publish(Event("error", "a", "Dev", data={"message": text}))
        await _wait_for(lambda: "good" in out.getvalue(), timeout=3)
    finally:
        await printer.stop()
    print("[an_event_that_cant_be_printed_costs_only_its_line] OK")


async def test_a_failed_output_copy_costs_only_itself(tmp_path: Path) -> None:
    """--output into a folder that went meanwhile: the report event listed no
    artifacts, though final.* were written."""
    with isolated(tmp_path):
        agent_module.LLM = _Script(_DONE)  # type: ignore[assignment]
        recorder = BusRecorder()
        try:
            code, _out, err, _session = await _headless(
                lambda m: m.start_new("do it"), extra_output=tmp_path / "gone" / "r.md"
            )
            reports = [e for e in recorder.events() if e.kind == "report"]
        finally:
            recorder.close()
        assert code == 0 and "failed to write artifacts" in err, err
        assert sorted(reports[0].data["artifacts"]) == ["html", "json", "md"]
    print("[a_failed_output_copy_costs_only_itself] OK")


def test_a_bad_output_path_is_refused_before_the_run(tmp_path: Path) -> None:
    """--output's folder is checked with the arguments, not after the run."""
    runs: list[Any] = []

    async def fake_main(**kwargs: Any) -> int:
        runs.append(kwargs["extra_output"])
        return 0

    def run(output: Path) -> int:
        sys.argv = ["taskgenie", "--headless", "do it", "-o", str(output)]
        with contextlib.redirect_stderr(io.StringIO()) as err:
            try:
                main_module.cli()
            except SystemExit as e:
                assert not e.code or "--output" in err.getvalue(), err.getvalue()
                return int(e.code or 0)
        raise AssertionError("cli() returned")

    saved_argv, saved_main = sys.argv, main_module._main
    main_module._main = fake_main  # type: ignore[assignment]
    try:
        assert run(tmp_path / "nowhere" / "report.html") == 2
        assert run(tmp_path) == 2
        assert runs == []
        assert run(tmp_path / "report.html") == 0
        assert runs == [tmp_path / "report.html"]
    finally:
        sys.argv, main_module._main = saved_argv, saved_main
    print("[a_bad_output_path_is_refused_before_the_run] OK")


async def _async_tests(root: Path) -> None:
    await test_a_message_after_the_end_is_refused_not_lost(root / "closing")
    await test_the_last_save_comes_after_closing_even_when_stopped(root / "save")
    await test_a_headless_answer_is_the_result(root / "answer")
    await test_a_headless_question_is_asked_on_resume(root / "question")
    await test_half_an_emoji_doesnt_end_the_session(root / "emoji")
    await test_an_event_that_cant_be_printed_costs_only_its_line()
    await test_a_failed_output_copy_costs_only_itself(root / "copy")


def main() -> int:
    root = Path(tempfile.mkdtemp(prefix="tg-end-"))
    for name in ("answer", "copy"):
        (root / name).mkdir()
    asyncio.run(_async_tests(root))
    test_a_bad_output_path_is_refused_before_the_run(root)
    print("\nAll session end tests passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
