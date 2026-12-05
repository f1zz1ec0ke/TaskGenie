"""Regression tests for the third full-codebase review (at 59d10f7), the
append-only agent journals, and sessions on their own threads.

Standalone: `python -m tests.test_review_full3`. No real model is used.
"""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import zipfile
from pathlib import Path
from typing import Any

from taskgenie import agent as agent_module
from taskgenie import narrator as narrator_module
from taskgenie import replay
from taskgenie import session as session_module
from taskgenie.agent import _fit_args
from taskgenie.archivist import ARCHIVED_SUMMARY_PREFIX, PINNED_INSTRUCTION_MARKER
from taskgenie.config import CONFIG
from taskgenie.events import BUS, SESSION_ID, Event
from taskgenie.interaction import PromptBroker
from taskgenie.llm import LMStudioClient
from taskgenie.prompts import CUT_OFF_NUDGE
from taskgenie.runner import (
    ResumePlan,
    RunOptions,
    SessionManager,
    SessionRunner,
    export_project,
    plan_resume,
    snapshot,
)
from taskgenie.scheduler import SlotScheduler
from taskgenie.session import Session, read_journal
from taskgenie.tools import work
from taskgenie.viewmodel import ViewModel
from taskgenie.web.hub import Connection, WebHub
from tests.helpers import ThreadEvent, quiet_console
from tests.test_review_full1 import _team
from tests.test_review_rt4 import ScriptLLM, _install, reply, tc
from tests.test_sessions import _wait_for
from tests.test_web_ui import isolated

# -- a message typed while the CEO works isn't the answer to its question -----------


class _AskingLLM:
    """The CEO's first call blocks until released, then asks a question;
    after that it completes."""

    def __init__(self) -> None:
        self.started = ThreadEvent()
        self.release = ThreadEvent()
        self.calls: list[list[dict[str, Any]]] = []

    async def model_name(self) -> str:
        return "asking"

    async def chat(self, messages, tools=None, **_kwargs):
        self.calls.append([dict(m) for m in messages])
        if len(self.calls) == 1:
            self.started.set()
            await self.release.wait()
            return reply(tc("q", "ask_user", question="Postgres or SQLite?"))
        return reply(tc("c", "complete", report="done"))


async def test_a_message_sent_mid_call_isnt_the_answer(tmp_path: Path) -> None:
    with isolated(tmp_path):
        llm = _AskingLLM()
        agent_module.LLM = llm
        broker = PromptBroker()
        manager = SessionManager(
            broker=broker, console=quiet_console(), options=RunOptions()
        )
        try:
            active = manager.start_new("build a thing")
            await asyncio.wait_for(llm.started.wait(), 5)
            ceo = active.ceo
            assert ceo is not None
            await active.call(lambda: ceo.post_user_message("how's it going?"))
            llm.release.set()
            await _wait_for(lambda: broker.pending is not None)
            assert broker.pending.kind == "question", (
                "the chat message became the answer"
            )
            broker.reply(broker.pending.id, "Postgres")
            await _wait_for(
                lambda: broker.pending is not None and broker.pending.kind == "followup"
            )
            broker.reply(broker.pending.id, None)
            await asyncio.wait_for(active.wait(), 5)
        finally:
            await manager.shutdown()
        answers = [h for h in active.session.data.history if h["kind"] == "answer"]
        assert [h["text"] for h in answers] == ["Postgres"], answers
        sent = json.dumps(llm.calls[1])
        assert "Postgres" in sent and "how's it going?" in sent, "both reach the CEO"
    print("[a_message_sent_mid_call_isnt_the_answer] OK")


# -- the team keeps being saved while the CEO waits on the user ----------------------


class _BusyTeamLLM:
    def __init__(self) -> None:
        self.release = ThreadEvent()
        self.turns: dict[str, int] = {}

    async def model_name(self) -> str:
        return "busy"

    async def chat(self, messages, tools=None, **_kwargs):
        ceo = "CEO of TaskGenie" in messages[0]["content"]
        who = "CEO" if ceo else "W"
        n = self.turns.get(who, 0)
        self.turns[who] = n + 1
        results = [
            json.loads(m["content"])
            for m in messages
            if m.get("role") == "tool" and m["content"].startswith("{")
        ]
        if not ceo:
            if self.release.is_set():
                return reply(tc(f"d{n}", "complete", report="done"))
            await asyncio.sleep(0.02)
            return reply(tc(f"l{n}", "list_workspace"))
        if n == 0:
            return reply(
                tc("h", "hire", name="Builder", role_type="worker", role_prompt="b")
            )
        if n == 1:
            aid = next(r["agent_id"] for r in results if "agent_id" in r)
            return reply(tc("a", "assign", agent_id=aid, task="build"))
        if n == 2:
            return reply(tc("q", "ask_user", question="Blue or red?"))
        if n == 3:
            handle = next(r["task_handle"] for r in results if "task_handle" in r)
            return reply(tc("w", "await_results", task_handles=[handle]))
        return reply(tc("c", "complete", report="finished"))


async def test_the_team_is_saved_while_a_question_waits(tmp_path: Path) -> None:
    with isolated(tmp_path, autosave_seconds=0.2):
        llm = _BusyTeamLLM()
        agent_module.LLM = llm
        broker = PromptBroker()
        manager = SessionManager(
            broker=broker, console=quiet_console(), options=RunOptions()
        )
        try:
            active = manager.start_new("keep busy")
            await _wait_for(lambda: broker.pending is not None)

            def builder_turns() -> int:
                saved = Session.load(active.session_id)
                return next(
                    len(a["messages"])
                    for a in saved.data.agents.values()
                    if a["name"] == "Builder"
                )

            await asyncio.sleep(0.3)
            before = builder_turns()
            await asyncio.sleep(0.8)
            after = builder_turns()
            assert after > before, (before, after)
            llm.release.set()
            broker.reply(broker.pending.id, "Blue")
            await _wait_for(
                lambda: broker.pending is not None and broker.pending.kind == "followup"
            )
            broker.reply(broker.pending.id, None)
            await asyncio.wait_for(active.wait(), 5)
        finally:
            llm.release.set()
            await manager.shutdown()
    print("[the_team_is_saved_while_a_question_waits] OK")


# -- resume after the CEO compacted itself mid-turn ------------------------------------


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


async def test_a_replayed_turn_says_who_was_interrupted() -> None:
    restore = _install(ScriptLLM({}))
    try:
        ceo, mgr, _dev = _team()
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


# -- exec: output is capped, and Python prints UTF-8 ----------------------------------


async def test_exec_output_is_capped() -> None:
    restore = _install(ScriptLLM({}))
    try:
        _ceo, _mgr, dev = _team()
        flood = "import sys\nchunk = 'x' * (1 << 20)\nfor _ in range(100):\n    sys.stdout.write(chunk)\n"
        out = await work._exec_code(dev, {"language": "python", "code": flood})
        assert "more than 64 MB of output" in out and len(out) < 400_000, out[:200]
        big = "print('HEAD'); print('y' * 600_000); print('TAIL')"
        out = await work._exec_code(dev, {"language": "python", "code": big})
        assert "exit_code=0" in out and "HEAD" in out and "TAIL" in out, out[:200]
        assert "bytes of output not kept" in out and len(out) < 400_000
    finally:
        restore()
    print("[exec_output_is_capped] OK")


async def test_python_snippets_print_unicode() -> None:
    restore = _install(ScriptLLM({}))
    try:
        _ceo, _mgr, dev = _team()
        out = await work._exec_code(
            dev, {"language": "python", "code": "print('all passed ✓ → 日本')"}
        )
        assert "exit_code=0" in out and "✓" in out, out
    finally:
        restore()
    print("[python_snippets_print_unicode] OK")


# -- the narrator keeps little --------------------------------------------------------


def test_the_narrator_keeps_events_short() -> None:
    event = Event(
        "tool_result", "a", "A", data={"result": "z" * 100_000, "n": 3, "x": {"y": 1}}
    )
    slim = narrator_module._slim(event)
    assert (
        len(slim.data["result"]) <= narrator_module._FIELD_CHARS and slim.data["n"] == 3
    )
    assert isinstance(slim.data["x"], str)
    assert event.data["result"] == "z" * 100_000, "the bus's event is untouched"
    assert narrator_module._QUEUE_EVENTS <= 500
    print("[the_narrator_keeps_events_short] OK")


# -- arguments fitted to the schemas --------------------------------------------------


async def test_arguments_are_fitted_to_the_schemas() -> None:
    assert _fit_args("assign", {"agent_id": "x", "task": {"goal": "a"}})[0][
        "task"
    ].startswith("{")
    assert _fit_args("await_results", {"task_handles": "t1"})[0]["task_handles"] == [
        "t1"
    ]
    assert _fit_args("check_status", {"depth": "2"})[0]["depth"] == 2
    assert _fit_args("check_status", {"depth": "deep"})[1] is not None

    def dev(n: int, messages: list) -> dict[str, Any]:
        return reply(tc("c", "complete", report="ok"))

    restore = _install(ScriptLLM({"Dev": dev}))
    try:
        _ceo, mgr, child = _team()
        out = mgr._tool_assign(agent_id=child.id, task={"goal": "write app.py"})
        assert "task_handle" in out, out
        await asyncio.gather(*mgr.task_assignments.values())
        assert all(isinstance(m.get("content"), str) for m in child.messages)
    finally:
        restore()
    print("[arguments_are_fitted_to_the_schemas] OK")


# -- workspace walks --------------------------------------------------------------------


async def test_listing_skips_dependencies_and_is_capped() -> None:
    restore = _install(ScriptLLM({}))
    try:
        _ceo, _mgr, dev = _team()
        base = Path(dev.workspace_dir)
        for d in ("node_modules/pkg", ".git/objects", "src"):
            (base / d).mkdir(parents=True, exist_ok=True)
        (base / "node_modules/pkg/index.js").write_text("x", encoding="utf-8")
        (base / ".git/objects/ab").write_text("x", encoding="utf-8")
        (base / "src/app.py").write_text("print(1)", encoding="utf-8")
        many = base / "many"
        many.mkdir()
        for i in range(work._LIST_MAX_FILES + 50):
            (many / f"f{i:05d}.txt").write_text("", encoding="utf-8")
        out = await work._list_workspace(dev, {})
        assert "src" in out and "app.py" in out
        assert "index.js" not in out and "node_modules/" in out.replace("\\", "/")
        more = len(os.listdir(many)) - work._LIST_DIR_FILES
        assert f"and {more:,} more files here" in out, out[-400:]
    finally:
        restore()
    print("[listing_skips_dependencies_and_is_capped] OK")


def _make_link(link: Path, target: Path) -> bool:
    if os.name == "nt":
        made = subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(link), str(target)],
            capture_output=True,
            check=False,
        )
        return made.returncode == 0
    link.symlink_to(target, target_is_directory=True)
    return True


def test_export_doesnt_follow_links(tmp_path: Path) -> None:
    with isolated(tmp_path):
        session = Session.create("export links")
        outside = Path(tempfile.mkdtemp(prefix="tg-outside-"))
        (outside / "secret.txt").write_text("secret", encoding="utf-8")
        (session.project_dir / "app.py").write_text("print(1)", encoding="utf-8")
        link = session.project_dir / "linked"
        if not _make_link(link, outside):
            print("[export_doesnt_follow_links] skipped (can't make a link)")
            return
        try:
            names = zipfile.ZipFile(export_project(session)).namelist()
            assert any(n.endswith("app.py") for n in names) and not any(
                "secret" in n for n in names
            ), names
        finally:
            if os.name == "nt":
                os.rmdir(link)
            else:
                link.unlink()
    print("[export_doesnt_follow_links] OK")


# -- one process per session ------------------------------------------------------------


def test_a_session_runs_in_one_process_at_a_time(tmp_path: Path) -> None:
    with isolated(tmp_path):
        session = Session.create("locked")
        session.save()
        session.acquire_run_lock()
        probe = (
            "import sys, os\n"
            "sys.path.insert(0, sys.argv[1])\n"
            "os.environ['TASKGENIE_DATA_DIR'] = sys.argv[3]\n"
            "from taskgenie.session import Session\n"
            "try:\n"
            "    Session.load(sys.argv[2]).acquire_run_lock()\n"
            "    print('got it')\n"
            "except RuntimeError:\n"
            "    print('refused')\n"
        )
        repo = str(Path(__file__).resolve().parents[1])

        def other() -> str:
            out = subprocess.run(
                [
                    sys.executable,
                    "-c",
                    probe,
                    repo,
                    session.session_id,
                    str(CONFIG.data_dir),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            return out.stdout.strip() or out.stderr[-300:]

        try:
            assert other() == "refused"
        finally:
            session.release_run_lock()
        assert other() == "got it"
    print("[a_session_runs_in_one_process_at_a_time] OK")


# -- replay midpoints ---------------------------------------------------------------------


def test_replay_midpoints_give_the_same_view(tmp_path: Path) -> None:
    with isolated(tmp_path):
        session = Session.create("midpoints")
        session.save()
        rows = 12_000
        with session.events_path.open("w", encoding="utf-8") as f:
            for i in range(10):
                f.write(
                    json.dumps(
                        {
                            "kind": "spawn",
                            "agent_id": f"a{i}",
                            "agent_name": f"A{i}",
                            "ts": 1.0,
                            "session_id": session.session_id,
                            "data": {
                                "role_type": "worker",
                                "depth": 1,
                                "parent_id": None,
                            },
                        }
                    )
                    + "\n"
                )
            for i in range(rows):
                f.write(
                    json.dumps(
                        {
                            "kind": "tool_call",
                            "agent_id": f"a{i % 10}",
                            "agent_name": "A",
                            "ts": 2.0 + i,
                            "session_id": session.session_id,
                            "data": {
                                "tool": "write_workspace",
                                "args": {"path": f"f{i % 50}.py"},
                            },
                        }
                    )
                    + "\n"
                )
        replay._MIDPOINTS.clear()
        replay.build_view(session)  # lays midpoints down
        assert replay._MIDPOINTS, "a full scan should leave midpoints"
        at = int(rows * 0.77)
        via, _ = replay.build_view(session, at)
        replay._MIDPOINTS.clear()
        fresh, _ = replay.build_view(session, at)
        same = json.dumps(via.to_state(), sort_keys=True, default=str) == json.dumps(
            fresh.to_state(), sort_keys=True, default=str
        )
        assert same
    print("[replay_midpoints_give_the_same_view] OK")


# -- small ones ------------------------------------------------------------------------------


def test_session_ids_never_collide(tmp_path: Path) -> None:
    with isolated(tmp_path):
        original = session_module.make_session_id
        ids = iter(
            ["2026-01-01-dup-0000", "2026-01-01-dup-0000", "2026-01-01-dup-1111"]
        )
        session_module.make_session_id = lambda task: next(ids)
        try:
            a = Session.create("dup")
            b = Session.create("dup")
        finally:
            session_module.make_session_id = original
        assert a.session_id != b.session_id and b.session_id.endswith("1111")
    print("[session_ids_never_collide] OK")


async def test_back_to_its_task_after_answering() -> None:
    def eng(n: int, messages: list) -> dict[str, Any]:
        return reply(tc("c", "complete", report="answered"))

    restore = _install(ScriptLLM({"Eng": eng}))
    queue = BUS.subscribe()
    try:
        _ceo, mgr, _dev = _team()
        mgr.current_task = "build the engine"
        mgr.status = "idle"
        await mgr.run("[Message from the user]: how's it going?", answering=True)
        vm = ViewModel(None)
        vm.apply(
            Event("spawn", mgr.id, "Eng", data={"role_type": "manager", "depth": 1})
        )
        while not queue.empty():
            event = queue.get_nowait()
            if event.agent_id == mgr.id:
                vm.apply(event, force=True)
        assert vm.agents[mgr.id].task == "build the engine", vm.agents[mgr.id].task
    finally:
        BUS.unsubscribe(queue)
        restore()
    print("[back_to_its_task_after_answering] OK")


def test_windows_device_names_are_refused() -> None:
    if os.name != "nt":
        print("[windows_device_names_are_refused] skipped (not Windows)")
        return
    d = tempfile.mkdtemp()
    for name in ("NUL", "sub/nul.txt", "COM1.log", "notes\\aux"):
        try:
            work._safe_path(d, name)
            raise AssertionError(f"{name} was allowed")
        except ValueError as e:
            assert "device" in str(e)
    for name in ("console.txt", "null.py", "com10.txt"):
        work._safe_path(d, name)
    print("[windows_device_names_are_refused] OK")


class _SilentLLM:
    def __init__(self, finish_reason: str) -> None:
        self.finish_reason = finish_reason
        self.seen: list[list[dict[str, Any]]] = []

    async def model_name(self) -> str:
        return "silent"

    async def chat(self, messages, tools=None, **_kwargs):
        self.seen.append(list(messages))
        return {
            "content": "",
            "tool_calls": [],
            "finish_reason": self.finish_reason,
            "usage": {},
        }


async def test_an_agent_that_says_nothing_hasnt_succeeded() -> None:
    for finish in ("stop", "length"):
        llm = _SilentLLM(finish)
        restore = _install(llm)
        try:
            _ceo, _mgr, dev = _team()
            result = await dev.run("write it")
            assert result.kind == "error" and "no answer" in (result.error or ""), (
                result
            )
            if finish == "length":
                assert llm.seen[1][-1]["content"] == CUT_OFF_NUDGE
        finally:
            restore()
    print("[an_agent_that_says_nothing_hasnt_succeeded] OK")


async def test_requests_name_their_conversation() -> None:
    sent: list[dict[str, Any]] = []

    async def create(**kwargs):
        sent.append(kwargs)
        from types import SimpleNamespace

        msg = SimpleNamespace(content="ok", tool_calls=None)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=msg, finish_reason="stop")],
            usage=SimpleNamespace(prompt_tokens=1, completion_tokens=1),
        )

    from types import SimpleNamespace

    client = LMStudioClient()
    client._make_client = lambda: SimpleNamespace(  # type: ignore[method-assign]
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))
    )
    client._model = "m"
    token = SESSION_ID.set("s1")
    try:
        await client.chat([{"role": "user", "content": "hi"}], agent_id="a1")
        await client.chat(
            [{"role": "user", "content": "hi"}],
            agent_id="a1",
            conversation="a1/archivist",
        )
    finally:
        SESSION_ID.reset(token)
    assert sent[0]["extra_body"] == {CONFIG.conversation_field: "s1/a1"}, sent[0]
    assert sent[1]["extra_body"] == {CONFIG.conversation_field: "s1/a1/archivist"}
    real = LMStudioClient()._make_client()
    assert real.max_retries == 0, "the SDK must not retry inside a model slot"
    assert real.timeout == CONFIG.request_timeout_seconds
    print("[requests_name_their_conversation] OK")


# -- journals ---------------------------------------------------------------------------------


def _journal_lines(session: Session, aid: str) -> int:
    entry = session.data.agent_index[aid]
    return (session.agents_dir / entry["journal"]).read_bytes().count(b"\n")


def test_a_crashed_save_leaves_no_duplicate_messages(tmp_path: Path) -> None:
    restore = _install(ScriptLLM({}))
    try:
        with isolated(tmp_path):
            session = Session.create("journal crash")
            ceo, _mgr, dev = _team()
            snapshot(session, ceo)
            dev.messages.append({"role": "user", "content": "lost in the crash"})
            original = session_module._atomic_write_text

            def dies_at_commit(path, text):
                if Path(path).name == "state.json":
                    raise OSError("power cut")
                return original(path, text)

            session_module._atomic_write_text = dies_at_commit
            try:
                snapshot(session, ceo)
                raise AssertionError("the save should have failed")
            except OSError:
                pass
            finally:
                session_module._atomic_write_text = original
            loaded = Session.load(session.session_id)
            assert (
                loaded.data.agents[dev.id]["messages"][-1]["content"]
                != "lost in the crash"
            )
            dev.messages.append({"role": "user", "content": "after"})
            snapshot(session, ceo)
            loaded = Session.load(session.session_id)
            saved = loaded.data.agents[dev.id]["messages"]
            assert [m["content"] for m in saved[-2:]] == ["lost in the crash", "after"]
            assert _journal_lines(loaded, dev.id) == len(dev.messages), (
                "the failed save's tail stayed"
            )
    finally:
        restore()
    print("[a_crashed_save_leaves_no_duplicate_messages] OK")


def test_a_replaced_or_edited_history_starts_a_new_journal(tmp_path: Path) -> None:
    restore = _install(ScriptLLM({}))
    try:
        with isolated(tmp_path):
            session = Session.create("journal rewrite")
            ceo, _mgr, dev = _team()
            dev.messages.append({"role": "user", "content": "one"})
            snapshot(session, ceo)
            first = session.data.agent_index[dev.id]["journal"]
            dev.messages = [
                dev.messages[0],
                {"role": "user", "content": "[summary]"},
            ]  # a compaction
            snapshot(session, ceo)
            second = session.data.agent_index[dev.id]["journal"]
            assert second != first and (session.agents_dir / first).exists()
            snapshot(session, ceo)  # gone a save later
            assert not (session.agents_dir / first).exists()
            # An insert before the end (replies sealed in on resume).
            dev.messages.insert(1, {"role": "user", "content": "inserted"})
            snapshot(session, ceo)
            third = session.data.agent_index[dev.id]["journal"]
            assert third != second
            loaded = Session.load(session.session_id)
            assert [
                m["content"] for m in loaded.data.agents[dev.id]["messages"][1:]
            ] == [
                "inserted",
                "[summary]",
            ]
    finally:
        restore()
    print("[a_replaced_or_edited_history_starts_a_new_journal] OK")


def test_format_two_sessions_load_and_convert(tmp_path: Path) -> None:
    with isolated(tmp_path):
        session = Session.create("format two")
        agent = {
            "id": "ceo",
            "name": "CEO",
            "status": "done",
            "messages": [{"role": "system", "content": "c"}],
        }
        session.agents_dir.mkdir(parents=True, exist_ok=True)
        (session.agents_dir / "ceo-g1.json").write_text(
            json.dumps(agent), encoding="utf-8"
        )
        state = json.loads(
            session_module.json.dumps(
                {
                    "session_id": session.session_id,
                    "task": "t",
                    "started_at": "",
                    "last_saved_at": "",
                    "status": "done",
                    "ceo_id": "ceo",
                    "project_dir": str(session.project_dir),
                    "agents": {},
                    "history": [],
                    "tool_signature": {},
                    "state_format": 2,
                    "save_generation": 1,
                    "agent_index": {"ceo": {"file": "ceo-g1.json", "name": "CEO"}},
                }
            )
        )
        session.state_path.write_text(json.dumps(state), encoding="utf-8")
        loaded = Session.load(session.session_id)
        assert loaded.data.agents["ceo"]["messages"][0]["content"] == "c"
        loaded.data.agents["ceo"]["messages"].append(
            {"role": "user", "content": "more"}
        )
        loaded.snapshot_agents(loaded.data.agents)
        loaded.save()
        again = Session.load(session.session_id)
        assert again.data.state_format == 3 and again.data.agent_index["ceo"].get(
            "journal"
        )
        assert [m["content"] for m in again.data.agents["ceo"]["messages"]] == [
            "c",
            "more",
        ]
        assert (
            read_journal(
                again.agents_dir / again.data.agent_index["ceo"]["journal"],
                2,
                again.data.agent_index["ceo"]["journal_bytes"],
            )[1]["content"]
            == "more"
        )
    print("[format_two_sessions_load_and_convert] OK")


# -- sessions on their own threads ----------------------------------------------------------


class _ThreadSpyLLM:
    def __init__(self) -> None:
        self.threads: set[int] = set()
        self.release = ThreadEvent()

    async def model_name(self) -> str:
        return "spy"

    async def chat(self, messages, tools=None, **_kwargs):
        self.threads.add(threading.get_ident())
        await self.release.wait()
        return reply(tc("c", "complete", report="done"))


async def test_sessions_run_on_their_own_threads(tmp_path: Path) -> None:
    with isolated(tmp_path):
        llm = _ThreadSpyLLM()
        agent_module.LLM = llm
        manager = SessionManager(
            broker=None,
            console=quiet_console(),
            options=RunOptions(headless=True),
            max_sessions=2,
        )
        try:
            a = manager.start_new("first")
            b = manager.start_new("second")
            await _wait_for(lambda: len(llm.threads) == 2)
            assert threading.get_ident() not in llm.threads
            assert a.loop is not b.loop and a.loop is not asyncio.get_running_loop()
            # Reaching into a session runs on its loop, in its context.
            where = await a.call(lambda: (threading.get_ident(), SESSION_ID.get()))
            assert where[0] in llm.threads and where[1] == a.session_id
            llm.release.set()
            assert await asyncio.wait_for(a.wait(), 5) == 0
            assert await asyncio.wait_for(b.wait(), 5) == 0
        finally:
            llm.release.set()
            await manager.shutdown()
    print("[sessions_run_on_their_own_threads] OK")


async def test_hub_commands_run_on_the_sessions_thread(tmp_path: Path) -> None:
    with isolated(tmp_path):
        llm = _ThreadSpyLLM()
        agent_module.LLM = llm
        broker = PromptBroker()
        manager = SessionManager(
            broker=broker, console=quiet_console(), options=RunOptions()
        )
        hub = WebHub(manager, broker, mode="serve", server_info={})
        try:
            active = manager.start_new("command me")
            await _wait_for(lambda: llm.threads and active.ceo is not None)
            ceo = active.ceo
            seen: list[int] = []
            original = ceo.post_user_message

            def spy(text: str, **kw: Any) -> str:
                seen.append(threading.get_ident())
                return original(text, **kw)

            ceo.post_user_message = spy  # type: ignore[method-assign]
            conn = Connection(None)  # type: ignore[arg-type]
            conn.session_id = active.session_id
            out = await hub._chat_send(conn, {"text": "status?"})
            assert out["routed"] == "message" and seen and seen[0] in llm.threads
        finally:
            llm.release.set()
            await manager.shutdown()
    print("[hub_commands_run_on_the_sessions_thread] OK")


async def test_the_bus_and_the_queue_work_across_threads() -> None:
    queue = BUS.subscribe()
    got_slot: list[int] = []
    scheduler = SlotScheduler(1)

    def other_thread() -> None:
        async def main() -> None:
            for i in range(50):
                BUS.publish(Event("narrate", "x", "X", data={"i": i}, session_id="t"))
            async with scheduler.slot("worker"):
                got_slot.append(threading.get_ident())
                await asyncio.sleep(0.05)

        asyncio.run(main())

    try:
        async with scheduler.slot("worker"):
            thread = threading.Thread(target=other_thread)
            thread.start()
            await asyncio.sleep(0.1)
            assert not got_slot, "the other loop must wait for the slot"
        await asyncio.to_thread(thread.join, 5)
        assert got_slot, "it got the slot once this loop let it go"
        seen = []
        deadline = time.monotonic() + 2
        while len(seen) < 50 and time.monotonic() < deadline:
            try:
                seen.append(queue.get_nowait().data["i"])
            except asyncio.QueueEmpty:
                await asyncio.sleep(0.01)
        assert seen == list(range(50)), seen[:10]
    finally:
        BUS.unsubscribe(queue)
    print("[the_bus_and_the_queue_work_across_threads] OK")


async def _async_tests(root: Path) -> None:
    for name in ("ask", "busy", "threads", "hub"):
        (root / name).mkdir()
    await test_a_message_sent_mid_call_isnt_the_answer(root / "ask")
    await test_the_team_is_saved_while_a_question_waits(root / "busy")
    await test_a_replayed_turn_says_who_was_interrupted()
    await test_exec_output_is_capped()
    await test_python_snippets_print_unicode()
    await test_arguments_are_fitted_to_the_schemas()
    await test_listing_skips_dependencies_and_is_capped()
    await test_back_to_its_task_after_answering()
    await test_an_agent_that_says_nothing_hasnt_succeeded()
    await test_requests_name_their_conversation()
    await test_sessions_run_on_their_own_threads(root / "threads")
    await test_hub_commands_run_on_the_sessions_thread(root / "hub")
    await test_the_bus_and_the_queue_work_across_threads()


def main() -> int:
    root = Path(tempfile.mkdtemp(prefix="tg-full3-"))
    asyncio.run(_async_tests(root))
    for name, fn in (
        ("compacted", test_a_compacted_turn_isnt_sent_again),
        ("export", test_export_doesnt_follow_links),
        ("lock", test_a_session_runs_in_one_process_at_a_time),
        ("midpoints", test_replay_midpoints_give_the_same_view),
        ("ids", test_session_ids_never_collide),
        ("crash", test_a_crashed_save_leaves_no_duplicate_messages),
        ("rewrite", test_a_replaced_or_edited_history_starts_a_new_journal),
        ("format2", test_format_two_sessions_load_and_convert),
    ):
        (root / name).mkdir()
        fn(root / name)
    test_the_narrator_keeps_events_short()
    test_windows_device_names_are_refused()
    print("\nAll third-review regression tests passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
