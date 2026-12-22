"""Saving a session: while a turn runs, while a question waits, one save after
another -- and a crash at any point leaves the last save whole.

Loading: `tests/test_session_loading.py`. The journals' format:
`tests/test_storage.py`.

Standalone: `python -m tests.test_saving`. No model is used.
"""

from __future__ import annotations

import asyncio
import json
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

from taskgenie import agent as agent_module
from taskgenie import runner as runner_module
from taskgenie import session as session_module
from taskgenie.agent import Agent
from taskgenie.config import CONFIG
from taskgenie.interaction import PromptBroker
from taskgenie.org import current_org
from taskgenie.runner import (
    RunOptions,
    SessionManager,
    plan_resume,
    save_snapshot,
    snapshot,
)
from taskgenie.session import Session, read_journal
from tests.fakes import ScriptLLM, reply
from tests.helpers import (
    ThreadEvent,
    ceo_with_workers,
    install,
    isolated,
    make_team,
    quiet_console,
    set_config,
    tc,
    wait_for,
)

# -- while the session runs ---------------------------------------------------------


class _StuckTeamLLM:
    """The CEO hires and assigns a worker that never finishes (until released)."""

    def __init__(self) -> None:
        self.release = ThreadEvent()  # set here, awaited on the session's thread
        self.turns: dict[str, int] = {}

    async def model_name(self) -> str:
        return "stuck"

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
            await self.release.wait()
            return reply(tc("d", "complete", report="done"))
        if n == 0:
            return reply(
                tc("h", "hire", name="Builder", role_type="manager", role_prompt="b")
            )
        if n == 1:
            return reply(
                tc(
                    "a",
                    "assign",
                    agent_id=next(r["agent_id"] for r in results if "agent_id" in r),
                    task="build",
                )
            )
        if n == 2:
            handle = next(r["task_handle"] for r in results if "task_handle" in r)
            return reply(tc("w", "await_results", task_handles=[handle]))
        return reply(tc("c", "complete", report="finished"))


async def test_a_session_is_saved_while_its_turn_runs(tmp_path: Path) -> None:
    with isolated(tmp_path, autosave_seconds=0.2):
        llm = _StuckTeamLLM()
        agent_module.LLM = llm
        manager = SessionManager(
            broker=PromptBroker(), console=quiet_console(), options=RunOptions()
        )
        try:
            active = manager.start_new("build something big")
            sid = active.session_id
            await wait_for(lambda: llm.turns.get("W", 0) >= 1)
            await asyncio.sleep(0.6)  # a couple of autosaves
            listed = [s["session_id"] for s in Session.list_all()]
            assert sid in listed, listed
            saved = Session.load(sid)  # what a crash right now would leave
            names = {a["name"]: a["status"] for a in saved.data.agents.values()}
            assert names.get("Builder") == "working", names
            assert saved.data.pending_turn == "build something big"
            plan = plan_resume(saved)
            assert plan.kind == "blocker", (
                "the CEO's saved history has the turn: 'continue' works"
            )
            # Saved before the CEO's history had the message: send it again.
            ceo = saved.data.agents[saved.data.ceo_id]
            ceo["messages"] = [m for m in ceo["messages"] if m.get("role") != "user"]
            plan = plan_resume(saved)
            assert (
                plan.kind == "replay" and plan.data["message"] == "build something big"
            ), plan
        finally:
            llm.release.set()
            await manager.shutdown()
    print("[a_session_is_saved_while_its_turn_runs] OK")


async def test_autosave_is_changed_while_a_session_runs(tmp_path: Path) -> None:
    """Off when it started, it stayed off: a session of hours was only saved
    with its turn, whatever Settings said by then."""
    step, runner_module._AUTOSAVE_STEP_SECONDS = (
        runner_module._AUTOSAVE_STEP_SECONDS,
        0.05,
    )
    with isolated(tmp_path, autosave_seconds=0.0):
        llm = _StuckTeamLLM()
        agent_module.LLM = llm
        manager = SessionManager(
            broker=PromptBroker(), console=quiet_console(), options=RunOptions()
        )
        try:
            active = manager.start_new("build something big")
            await wait_for(lambda: llm.turns.get("W", 0) >= 1)
            await asyncio.sleep(0.3)

            def builder() -> list[str]:
                saved = Session.load(active.session_id).data.agents.values()
                return [a["name"] for a in saved if a["name"] == "Builder"]

            assert builder() == [], "it's off"
            set_config(autosave_seconds=0.1)
            await wait_for(lambda: builder() == ["Builder"])
        finally:
            runner_module._AUTOSAVE_STEP_SECONDS = step
            llm.release.set()
            await manager.shutdown()
    print("[autosave_is_changed_while_a_session_runs] OK")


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
                tc("h", "hire", name="Builder", role_type="manager", role_prompt="b")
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
            await wait_for(lambda: broker.pending is not None)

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
            await wait_for(
                lambda: broker.pending is not None and broker.pending.kind == "followup"
            )
            broker.reply(broker.pending.id, None)
            await asyncio.wait_for(active.wait(), 5)
        finally:
            llm.release.set()
            await manager.shutdown()
    print("[the_team_is_saved_while_a_question_waits] OK")


def test_reads_survive_concurrent_saves(tmp_path: Path) -> None:
    restore = install(ScriptLLM({}))
    try:
        with isolated(tmp_path):
            session = Session.create("read while saving")
            ceo, _mgr, dev = make_team()
            snapshot(session, ceo)
            stop = threading.Event()
            errors: list[BaseException] = []

            def reader() -> None:
                while not stop.is_set():
                    try:
                        Session.load(session.session_id)
                    except BaseException as e:  # noqa: BLE001 -- collected for the assertion
                        errors.append(e)

            threads = [threading.Thread(target=reader) for _ in range(2)]
            for t in threads:
                t.start()
            try:
                for i in range(40):
                    # Replaced histories (new journals) and changed heads.
                    dev.messages = [*dev.messages, {"role": "user", "content": str(i)}]
                    dev._set_status("working" if i % 2 else "idle")
                    snapshot(session, ceo)
            finally:
                stop.set()
                for t in threads:
                    t.join()
            assert not errors, errors[:2]
    finally:
        restore()
    print("[reads_survive_concurrent_saves] OK")


# -- one save after another ---------------------------------------------------------


async def test_a_queued_save_stages_when_its_turn_comes(tmp_path: Path) -> None:
    """Staged before the save lock, a save queued behind a long one took the
    agents' state from before the long one finished -- and committed it
    with journals from after."""
    with isolated(tmp_path):
        session = Session.create("stage")
        events: list[str] = []
        real_write = session._write

        def slow_write(prepared: Any) -> Any:
            events.append("write-start")
            time.sleep(0.4)
            events.append("write-end")
            return real_write(prepared)

        session._write = slow_write  # type: ignore[method-assign]
        first = asyncio.ensure_future(session.save_async())
        await asyncio.sleep(0.1)  # the first save is writing
        await session.save_async(stage=lambda: events.append("staged"))
        await first
        assert events.index("staged") > events.index("write-end"), events
    print("[a_queued_save_stages_when_its_turn_comes] OK")


async def test_a_cancelled_save_never_overlaps_the_next(tmp_path: Path) -> None:
    """W21: cancelling save_async released its lock while the thread kept
    writing; the next save ran alongside, and the older one could finish
    last (deleting the newer one's files)."""
    with isolated(tmp_path):
        session = Session.create("cancel save")
        ceo = ceo_with_workers(6)
        original = session_module._atomic_write_text
        active = {"now": 0, "peak": 0}
        lock = threading.Lock()

        def slow_write(path, text):
            with lock:
                active["now"] += 1
                active["peak"] = max(active["peak"], active["now"])
            try:
                time.sleep(0.05)
                return original(path, text)
            finally:
                with lock:
                    active["now"] -= 1

        session_module._atomic_write_text = slow_write
        try:
            session.data.status = "old"
            first = asyncio.create_task(save_snapshot(session, ceo))
            await asyncio.sleep(0.02)
            first.cancel()
            session.data.status = "new"
            ceo.children[0].messages.append({"role": "user", "content": "newer"})
            await save_snapshot(session, ceo)
            try:
                await first
                raise AssertionError("the cancelled save must re-raise")
            except asyncio.CancelledError:
                pass
        finally:
            session_module._atomic_write_text = original
        # The pool writes up to 8 agent files at once, but two saves never
        # run together: at most 7 here (6 workers + the CEO).
        assert active["peak"] <= 7, active
        loaded = Session.load(session.session_id)
        assert loaded.data.status == "new"
        assert (
            loaded.data.agents[ceo.children[0].id]["messages"][-1]["content"] == "newer"
        )
        assert len(loaded.data.agents) == 7
    print("[a_cancelled_save_never_overlaps_the_next] OK")


def test_an_older_save_never_lands_after_a_newer_one(tmp_path: Path) -> None:
    with isolated(tmp_path):
        session = Session.create("ordering")
        ceo = ceo_with_workers(2)
        session.set_ceo(ceo.id)
        session.snapshot_agents(
            {a.id: a.to_dict() for a in current_org().agents.values()}
        )
        session.data.status = "first"
        older = session._prepare()
        session.data.status = "second"
        newer = session._prepare()
        session._write(newer)
        session._write(older)  # e.g. a save thread that was slow
        assert (
            json.loads(session.state_path.read_text(encoding="utf-8"))["status"]
            == "second"
        )
    print("[an_older_save_never_lands_after_a_newer_one] OK")


# -- a crash in the middle ----------------------------------------------------------


def test_session_save_cleans_tempfile_on_json_dump_failure(tmp_path: Path) -> None:
    """R18 was supposed to clean up the tempfile on json.dump failure, but
    the previous impl captured tmp_path AFTER the write succeeded, so the
    cleanup branch was skipped on the failure it was meant to handle.
    Verify the round-three fix: tmp_path captured FIRST, finally runs."""
    object.__setattr__(CONFIG, "data_dir", str(tmp_path / "data"))
    try:
        session = Session.create("save fail test")

        # An object json can't natively serialise, where even
        # default=str fails (str raises). asdict happily passes the
        # whole thing through; json.dump then calls our `default=str`
        # on it, which raises, mid-write.
        class _UnserializableLooksLikeNothing:
            def __str__(self) -> str:
                raise RuntimeError("simulated str() failure mid-dump")

        session.data.history.append(
            {"kind": "task", "payload": _UnserializableLooksLikeNothing()}
        )

        try:
            session.save()
        except (RuntimeError, TypeError, ValueError):
            pass
        else:
            raise AssertionError("expected json.dump to raise on unserialisable")

        leftover = list(session.root_dir.glob(".state-*.json.tmp"))
        assert leftover == [], (
            f"R39 broken: temp files left in {session.root_dir}: {leftover}"
        )
        print("[session_save_cleans_tempfile_on_json_dump_failure] OK")
    finally:
        object.__setattr__(CONFIG, "data_dir", ".taskgenie")


def test_a_crash_mid_save_leaves_the_last_save_whole(tmp_path: Path) -> None:
    """W25: changed agents were rewritten in place before state.json, so a
    crash in between mixed two saves. They now go to new files and
    state.json (written last) is the commit point."""
    with isolated(tmp_path):
        session = Session.create("crash mid save")
        ceo = ceo_with_workers(2)
        snapshot(session, ceo)
        before = sorted(p.name for p in session.agents_dir.iterdir())

        original = session_module._atomic_write_text

        def dies_at_commit(path, text):
            if Path(path).name == "state.json":
                raise OSError("power cut")
            return original(path, text)

        hire = Agent(
            name="Late", role_type="worker", system_prompt="w", parent=ceo, depth=1
        )
        ceo.children.append(hire)
        ceo.messages.append({"role": "user", "content": "new turn"})
        session_module._atomic_write_text = dies_at_commit
        try:
            snapshot(session, ceo)
            raise AssertionError("the save should have failed")
        except OSError:
            pass
        finally:
            session_module._atomic_write_text = original

        loaded = Session.load(session.session_id)
        assert set(loaded.data.agents) == {ceo.id, *(c.id for c in ceo.children[:2])}
        assert loaded.data.agents[ceo.id]["messages"][-1]["content"] != "new turn"
        for name in before:
            assert (session.agents_dir / name).exists(), name
        # The next good save takes everything; the one after sweeps the
        # orphans (the previous save's files stay one save, for readers).
        snapshot(session, ceo)
        snapshot(session, ceo)
        loaded = Session.load(session.session_id)
        assert hire.id in loaded.data.agents
        referenced = {e["file"] for e in loaded.data.agent_index.values()} | {
            e["journal"] for e in loaded.data.agent_index.values()
        }
        assert {p.name for p in session.agents_dir.iterdir()} == referenced
    print("[a_crash_mid_save_leaves_the_last_save_whole] OK")


def _journal_lines(session: Session, aid: str) -> int:
    entry = session.data.agent_index[aid]
    return (session.agents_dir / entry["journal"]).read_bytes().count(b"\n")


def test_a_crashed_save_leaves_no_duplicate_messages(tmp_path: Path) -> None:
    restore = install(ScriptLLM({}))
    try:
        with isolated(tmp_path):
            session = Session.create("journal crash")
            ceo, _mgr, dev = make_team()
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


# -- journals -----------------------------------------------------------------------


def test_a_replaced_or_edited_history_starts_a_new_journal(tmp_path: Path) -> None:
    restore = install(ScriptLLM({}))
    try:
        with isolated(tmp_path):
            session = Session.create("journal rewrite")
            ceo, _mgr, dev = make_team()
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


def test_a_history_with_half_a_character_is_whole_when_read(tmp_path: Path) -> None:
    """Saved before those were kept out: its agent could make no request."""
    messages = [
        {"role": "tool", "tool_call_id": "a", "content": "caf\udce9.txt"},
        {"role": "assistant", "content": "fine: \U0001f600"},
    ]
    tmp_path.mkdir(parents=True, exist_ok=True)
    path = tmp_path / "j.jsonl"
    path.write_text("".join(json.dumps(m) + "\n" for m in messages), "ascii")
    read = read_journal(path, 2, path.stat().st_size)
    assert [m["content"] for m in read] == ["caf\ufffd.txt", "fine: \U0001f600"], read
    print("[a_history_with_half_a_character_is_whole_when_read] OK")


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


async def _async_tests(root: Path) -> None:
    await test_a_session_is_saved_while_its_turn_runs(root / "autosave")
    await test_autosave_is_changed_while_a_session_runs(root / "autosave-changed")
    await test_the_team_is_saved_while_a_question_waits(root / "busy")
    await test_a_queued_save_stages_when_its_turn_comes(root / "save")
    await test_a_cancelled_save_never_overlaps_the_next(root / "cancel")


def main() -> int:
    root = Path(tempfile.mkdtemp(prefix="tg-saving-"))
    for name in (
        "autosave",
        "autosave-changed",
        "busy",
        "reads",
        "save",
        "cancel",
        "order",
        "session-save-cleans",
        "crash",
        "a-crashed-save",
        "rewrite",
        "format2",
    ):
        (root / name).mkdir()
    asyncio.run(_async_tests(root))
    test_reads_survive_concurrent_saves(root / "reads")
    test_an_older_save_never_lands_after_a_newer_one(root / "order")
    test_session_save_cleans_tempfile_on_json_dump_failure(root / "session-save-cleans")
    test_a_crash_mid_save_leaves_the_last_save_whole(root / "crash")
    test_a_crashed_save_leaves_no_duplicate_messages(root / "a-crashed-save")
    test_a_replaced_or_edited_history_starts_a_new_journal(root / "rewrite")
    test_a_history_with_half_a_character_is_whole_when_read(root / "half")
    test_format_two_sessions_load_and_convert(root / "format2")
    print("All saving tests passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
