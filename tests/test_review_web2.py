"""Review of the scale round (v2 round 2): saving under cancellation and
on Windows, crash consistency, re-resuming while a view loads, the terminal
with several sessions, events that belong to no session.

Standalone: `python -m tests.test_review_web2`. No model is used.
"""

from __future__ import annotations

import asyncio
import io
import json
import sys
import tempfile
import threading
import time
from pathlib import Path
from types import SimpleNamespace

from rich.console import Console

from taskgenie import session as session_module
from taskgenie.__main__ import _wire_terminal
from taskgenie.agent import Agent
from taskgenie.events import SESSION_ID, Event
from taskgenie.interaction import PromptBroker, pick_terminal_prompt, session_tag
from taskgenie.org import current_org
from taskgenie.runner import save_snapshot, snapshot
from taskgenie.session import Session
from taskgenie.viewmodel import ViewModel
from taskgenie.web import hub as hub_module
from taskgenie.web.hub import WebHub
from tests.test_web_ui import _FakeManager, isolated


def _team(n: int) -> Agent:
    ceo = Agent(name="CEO", role_type="ceo", system_prompt="c")
    ceo.children = [
        Agent(name=f"W{i}", role_type="worker", system_prompt="w", parent=ceo, depth=1)
        for i in range(n)
    ]
    return ceo


async def test_a_cancelled_save_never_overlaps_the_next(tmp_path: Path) -> None:
    """W21: cancelling save_async released its lock while the thread kept
    writing; the next save ran alongside, and the older one could finish
    last (deleting the newer one's files)."""
    with isolated(tmp_path):
        session = Session.create("cancel save")
        ceo = _team(6)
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
        ceo = _team(2)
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


def test_access_denied_is_retried(tmp_path: Path) -> None:
    """W22: on Windows, replacing (or reading) state.json while a web
    request has it open fails for a moment; that used to crash the session
    (or 500 the request)."""
    saved = session_module._RETRY_ACCESS_DENIED
    session_module._RETRY_ACCESS_DENIED = True
    try:
        calls = {"n": 0}

        def flaky() -> str:
            calls["n"] += 1
            if calls["n"] < 3:
                raise PermissionError(13, "Access is denied")
            return "ok"

        assert session_module._retry_on_windows(flaky) == "ok" and calls["n"] == 3

        def always() -> None:
            raise PermissionError(13, "Access is denied")

        try:
            session_module._retry_on_windows(always)
            raise AssertionError("gives up eventually")
        except PermissionError:
            pass
    finally:
        session_module._RETRY_ACCESS_DENIED = saved

    if sys.platform == "win32":
        # The real thing: readers polling state.json (far more often than
        # the UI's every few seconds) while saves replace it.
        with isolated(tmp_path):
            session = Session.create("windows replace")
            ceo = _team(3)
            snapshot(session, ceo)
            stop = threading.Event()
            errors: list[BaseException] = []

            def reader() -> None:
                while not stop.is_set():
                    try:
                        Session.load(session.session_id, agents=False)
                    except BaseException as e:  # noqa: BLE001 -- collected for the assertion
                        errors.append(e)
                    time.sleep(0.003)

            threads = [threading.Thread(target=reader) for _ in range(3)]
            for t in threads:
                t.start()
            try:
                for i in range(60):
                    ceo.messages.append({"role": "user", "content": str(i)})
                    snapshot(session, ceo)
            finally:
                stop.set()
                for t in threads:
                    t.join()
            assert not errors, errors[:3]
    print("[access_denied_is_retried] OK")


def test_a_crash_mid_save_leaves_the_last_save_whole(tmp_path: Path) -> None:
    """W25: changed agents were rewritten in place before state.json, so a
    crash in between mixed two saves. They now go to new files and
    state.json (written last) is the commit point."""
    with isolated(tmp_path):
        session = Session.create("crash mid save")
        ceo = _team(2)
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


def test_loading_refuses_to_lose_agents(tmp_path: Path) -> None:
    """W26: an unreadable agent file was skipped (and then deleted by the
    next save); a session loaded without its agents could be saved empty."""
    with isolated(tmp_path):
        session = Session.create("lose nothing")
        ceo = _team(2)
        snapshot(session, ceo)
        light = Session.load(session.session_id, agents=False)
        try:
            light.save()
            raise AssertionError("saving a session loaded without agents must fail")
        except RuntimeError:
            pass
        entry = next(e for aid, e in light.data.agent_index.items() if aid != ceo.id)
        (session.agents_dir / entry["file"]).unlink()
        try:
            Session.load(session.session_id)
            raise AssertionError("a missing agent file must fail the load")
        except ValueError as e:
            assert "can't be read" in str(e)
    print("[loading_refuses_to_lose_agents] OK")


async def test_a_second_start_supersedes_a_loading_view(tmp_path: Path) -> None:
    """W23: resuming a session again while its view was still being rebuilt
    let the first load take the second one's held events, losing some."""
    with isolated(tmp_path):
        manager = _FakeManager()
        hub = WebHub(manager, PromptBroker(), mode="serve", server_info={})
        session = Session.create("reload")
        session.events_path.write_text(
            json.dumps({"kind": "llm_call", "agent_id": "a", "ts": 1.0, "data": {}})
            + "\n",
            encoding="utf-8",
        )
        gates = [asyncio.Event(), asyncio.Event()]
        calls = {"n": 0}

        def slow_build(sess, end_offset=None):
            n = calls["n"]
            calls["n"] += 1
            while not gates[n].is_set():
                time.sleep(0.01)
            vm = ViewModel(sess.session_id)
            vm.llm_calls = 1
            return vm, 1

        saved = hub_module.build_view
        hub_module.build_view = slow_build
        try:
            active = SimpleNamespace(
                session=session,
                session_id=session.session_id,
                log_offset=session.events_path.stat().st_size,
            )
            hub._on_session("starting", active)
            await asyncio.sleep(0.05)
            hub._on_session("starting", active)  # resumed again
            await asyncio.sleep(0.05)

            def llm_call() -> Event:
                return Event(
                    "llm_call", "a", "A", data={}, session_id=session.session_id
                )

            hub._loading[session.session_id].append(llm_call())
            gates[0].set()  # the stale first load finishes first
            await asyncio.sleep(0.1)
            assert session.session_id in hub._loading, "the newer load still owns it"
            hub._loading[session.session_id].append(llm_call())
            gates[1].set()
            for _ in range(100):
                if session.session_id not in hub._loading:
                    break
                await asyncio.sleep(0.02)
            vm = hub.view(session.session_id)
            assert vm is not None and vm.llm_calls == 3, vm.llm_calls if vm else None
        finally:
            hub_module.build_view = saved
            for task in list(hub._background):
                task.cancel()
    print("[a_second_start_supersedes_a_loading_view] OK")


async def test_the_terminal_names_sessions_and_asks_which(tmp_path: Path) -> None:
    """W24: with two sessions waiting, the terminal answered whichever
    prompt opened last, and its panels didn't say whose they were."""
    broker = PromptBroker()
    out = io.StringIO()
    console = Console(file=out, width=120)
    manager = _FakeManager()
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
    await asyncio.sleep(0.01)
    shown = out.getvalue()
    assert session_tag(a_sid) in shown and session_tag(b_sid) in shown, shown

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
    for name in ("cancel", "reload", "terminal"):
        (root / name).mkdir()
    await test_a_cancelled_save_never_overlaps_the_next(root / "cancel")
    await test_a_second_start_supersedes_a_loading_view(root / "reload")
    await test_the_terminal_names_sessions_and_asks_which(root / "terminal")


def main() -> int:
    root = Path(tempfile.mkdtemp(prefix="tg-web2-"))
    asyncio.run(_async_tests(root))
    for name in ("order", "denied", "crash", "lose"):
        (root / name).mkdir()
    test_an_older_save_never_lands_after_a_newer_one(root / "order")
    test_access_denied_is_retried(root / "denied")
    test_a_crash_mid_save_leaves_the_last_save_whole(root / "crash")
    test_loading_refuses_to_lose_agents(root / "lose")
    print("\nAll web review (round 2) tests passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
