"""The view a browser is shown: what events make of it, a replay up to a point
in the log, and a session that's resumed or loaded again.

Standalone: `python -m tests.test_web_view`. No model is used.
"""

from __future__ import annotations

import asyncio
import json
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from aiohttp.test_utils import TestClient, TestServer

from taskgenie import agent as agent_module
from taskgenie import replay
from taskgenie.events import Event
from taskgenie.interaction import PromptBroker
from taskgenie.replay import _MIDPOINT_BUDGET_BYTES, view_from_lines, view_lines
from taskgenie.runner import RunOptions, SessionManager
from taskgenie.session import Session
from taskgenie.viewmodel import CHAT_CAP, FILE_WRITES_CAP, ViewModel
from taskgenie.viewmodel import trim_for_activity as _trim_for_activity
from taskgenie.web import hub as hub_module
from taskgenie.web.hub import WebHub
from taskgenie.web.security import parse_networks
from taskgenie.web.server import WebApp
from tests.fakes import TOKEN, FakeManager, TeamLLM, sign_in
from tests.helpers import isolated, quiet_console, wait_for

# -- what events make of it ---------------------------------------------------------


def test_chat_ids_stay_unique_past_the_cap() -> None:
    vm = ViewModel("s")
    for i in range(CHAT_CAP + 50):
        vm.apply(
            Event(
                "chat",
                "session",
                "Session",
                data={"role": "user", "text": str(i)},
                ts=1.0,
            )
        )
    ids = [e["id"] for e in vm.chat]
    assert len(ids) == len(set(ids)) == CHAT_CAP
    again = ViewModel.from_state(json.loads(json.dumps(vm.to_state())))
    again.apply(
        Event("chat", "session", "Session", data={"role": "user", "text": "x"}, ts=1.0)
    )
    assert again.chat[-1]["id"] not in ids
    print("[chat_ids_stay_unique_past_the_cap] OK")


# An empty narrate event does NOT reset the thinking timer (touch).
def test_empty_narrate_does_not_touch_view() -> None:
    from taskgenie.viewmodel import ViewModel

    vm = ViewModel(None)
    vm.apply(Event("spawn", "a1", "Worker", data={"role_type": "worker", "depth": 1}))
    view = vm.agents["a1"]
    # Manually set last_activity into the past so we can detect a reset.
    view.last_activity = time.time() - 100.0
    view.status = "working"
    old_activity = view.last_activity

    vm.apply(Event("narrate", "a1", "Worker", data={"text": ""}))
    assert view.last_activity == old_activity, (
        "empty narrate should NOT reset last_activity; the UI's "
        "'active N ago' / quiet-agent indicators depend on this"
    )
    # And a non-empty narrate should still touch.
    vm.apply(Event("narrate", "a1", "Worker", data={"text": "hello"}))
    assert view.last_activity > old_activity, "non-empty narrate should touch"
    print("[empty_narrate_does_not_touch_view] OK")


def test_activity_trim_recurses() -> None:
    big = "x" * 500
    trimmed = _trim_for_activity({"a": big, "b": {"c": big}, "d": [big]})
    assert len(trimmed["a"]) < len(big)
    assert len(trimmed["b"]["c"]) < len(big)
    assert len(trimmed["d"][0]) < len(big)
    # Strings short of the threshold pass through.
    trimmed = _trim_for_activity({"short": "small string"})
    assert trimmed["short"] == "small string"
    print("[activity_trim_recurses] OK")


def test_live_pieces_carry_numbers() -> None:
    """After a resync the browser got a snapshot, then the pieces buffered
    meanwhile -- already in it: the text doubled. Each piece has its
    number, the snapshot the latest; the browser skips what it has."""
    from taskgenie.live import LIVE

    seen: list[dict[str, Any]] = []

    def listener(_aid: str, d: dict[str, Any]) -> None:
        seen.append(d)

    LIVE.add_listener(listener)
    try:
        LIVE.begin("g1", "Gen")
        LIVE.delta("g1", {"type": "content", "text": "a"})
        LIVE.delta("g1", {"type": "content", "text": "b"})
        snap = LIVE.snapshot("g1")
        LIVE.delta("g1", {"type": "content", "text": "c"})
    finally:
        LIVE.remove_listener(listener)
        LIVE.end("g1")
    numbered = [d["seq"] for d in seen if d.get("type") == "content"]
    assert numbered == [1, 2, 3] and snap is not None and snap["seq"] == 2
    print("[live_pieces_carry_numbers] OK")


def test_the_view_after_a_reply_and_an_answer() -> None:
    from taskgenie.event_logger import TRUNCATED_MARK
    from taskgenie.viewmodel import ViewModel

    vm = ViewModel("s")
    vm.apply(Event("spawn", "w", "W", session_id="s", data={"role_type": "worker"}))
    vm.apply(
        Event(
            "complete",
            "w",
            "W",
            session_id="s",
            data={"report": "the long deliverable report"},
        )
    )
    vm.apply(
        Event(
            "complete",
            "w",
            "W",
            session_id="s",
            data={"report": "yes, it's in docs/", "reply": True},
        )
    )
    assert vm.agents["w"].report == "the long deliverable report", "a reply replaced it"
    vm.apply(
        Event(
            "blocked",
            "w",
            "W",
            session_id="s",
            data={"reason": "no key", "needs": "a key"},
        )
    )
    vm.apply(
        Event(
            "state",
            "w",
            "W",
            session_id="s",
            data={"status": "working", "task": "go on"},
        )
    )
    assert vm.agents["w"].blocker_reason == "", "an answered blocker stayed"
    vm.apply(
        Event(
            "report",
            "ceo",
            "CEO",
            session_id="s",
            data={
                "report": "**done**",
                "report_html": f"<p>cut{TRUNCATED_MARK} 9 chars]",
                "excerpt_html": "<p>x</p>",
                "html_v": 2,
            },
        )
    )
    assert "<strong>done</strong>" in vm.report["report_html"], "cut HTML was shown"
    print("[the_view_after_a_reply_and_an_answer] OK")


def test_a_blocked_agent_answering_stays_blocked_in_view() -> None:
    from taskgenie.events import Event
    from taskgenie.viewmodel import ViewModel

    vm = ViewModel("s")
    vm.apply(Event("spawn", "w", "W", session_id="s", data={"role_type": "worker"}))
    vm.apply(
        Event(
            "blocked",
            "w",
            "W",
            session_id="s",
            data={"reason": "no key", "needs": "a key"},
        )
    )
    vm.apply(
        Event(
            "state",
            "w",
            "W",
            session_id="s",
            data={"status": "working", "task": "q?", "reply": True},
        )
    )
    vm.apply(
        Event(
            "state",
            "w",
            "W",
            session_id="s",
            data={"status": "blocked", "task": "t", "restored": True},
        )
    )
    assert (
        vm.agents["w"].status == "blocked" and vm.agents["w"].blocker_reason == "no key"
    )
    print("[a_blocked_agent_answering_stays_blocked_in_view] OK")


# -- replayed and saved -------------------------------------------------------------


async def test_replay_shows_an_agent_at_the_scrub_point(tmp_path: Path) -> None:
    with isolated(tmp_path):
        llm = TeamLLM()
        llm.release.set()
        agent_module.LLM = llm
        broker = PromptBroker()
        manager = SessionManager(
            broker=broker, console=quiet_console(), options=RunOptions(), max_sessions=1
        )
        hub = WebHub(manager, broker, mode="serve", server_info={})
        await hub.start()
        app = WebApp(hub, token=TOKEN, networks=parse_networks("private"), tls=False)
        client = TestClient(TestServer(app.app))
        await client.start_server()
        try:
            first = manager.start_new("replay me")
            await wait_for(lambda: broker.pending_for(first.session_id) is not None)
            broker.reply(broker.pending_for(first.session_id).id, None)
            await asyncio.wait_for(first.wait(), 5)
            sid = first.session_id
            # (From what's saved: a finished session lets go of its org.)
            saved = Session.load(sid, agents=False).data.agent_index
            builder = next(
                aid for aid, e in saved.items() if e.get("name") == "Builder"
            )
            await sign_in(client)
            r = await client.get(f"/api/sessions/{sid}/view")
            total = (await r.json())["total"]
            # Find a point where the Builder exists but hasn't finished.
            statuses = []
            for until in range(total + 1):
                r = await client.get(
                    f"/api/agents/{builder}?session={sid}&until={until}"
                )
                if r.status == 200:
                    statuses.append((await r.json())["status"])
            assert "working" in statuses and statuses[-1] == "done", statuses
            r = await client.get(f"/api/agents/{builder}?session={sid}")
            assert (await r.json())["status"] == "done"
        finally:
            await client.close()
            await manager.shutdown()
            await hub.stop()
    print("[replay_shows_an_agent_at_the_scrub_point] OK")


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
                                "role_type": "manager",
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


def test_views_round_trip_line_by_line() -> None:
    vm = ViewModel("s")
    from taskgenie.events import Event

    vm.apply(
        Event(
            "spawn", "a", "A", data={"role_type": "worker", "depth": 1}, session_id="s"
        )
    )
    for i in range(FILE_WRITES_CAP + 15):
        vm.apply(
            Event(
                "tool_call",
                "a",
                "A",
                data={"tool": "write_workspace", "args": {"path": "x.py"}},
                session_id="s",
            )
        )
        vm.apply(
            Event(
                "tool_result",
                "a",
                "A",
                data={"tool": "write_workspace", "result": "ok"},
                session_id="s",
            )
        )
    assert len(vm.files["x.py"]) == FILE_WRITES_CAP
    back = view_from_lines(view_lines(vm))

    def dump(v: ViewModel) -> str:
        return json.dumps(v.to_state(), sort_keys=True, default=str)

    assert dump(back) == dump(vm)
    assert _MIDPOINT_BUDGET_BYTES <= 128 * 1024 * 1024
    print("[views_round_trip_line_by_line] OK")


# -- resumed and loaded again -------------------------------------------------------


def test_view_model_restart_clears_replayed_pauses_and_report_patches() -> None:
    """Finding 3: a pause replayed from an earlier process showed a Resume
    button that did nothing. Finding 10: every patch carried the report."""
    vm = ViewModel("s1")
    vm.apply(Event("spawn", "w", "W", data={"role_type": "worker", "depth": 1}))
    vm.apply(Event("control", "w", "W", data={"action": "pause"}))
    assert vm.agents["w"].paused
    vm.take_changes()
    vm.restarted()
    assert not vm.agents["w"].paused
    assert vm.take_changes()["agents"][0]["paused"] is False

    vm.apply(Event("report", "session", "Session", data={"report": "# R", "ts": 1}))
    with_report = vm.take_changes()["session"]
    assert with_report["report"]["report"] == "# R" and "story" not in with_report
    vm.apply(Event("state", "w", "W", data={"status": "working"}))
    later = vm.take_changes()["session"]
    assert "report" not in later and "story" not in later, later.keys()
    assert vm.snapshot()["report"]["report"] == "# R", "a snapshot has everything"
    print("[view_model_restart_clears_replayed_pauses_and_report_patches] OK")


def test_a_resume_keeps_a_blocked_agents_progress() -> None:
    """A resume says again who's blocked, without the partial progress: what
    the page knew stays, and its activity doesn't list the blocker twice."""
    from taskgenie.viewmodel import ViewModel

    vm = ViewModel("s")
    vm.apply(Event("spawn", "w", "W", session_id="s", data={"role_type": "worker"}))
    vm.apply(
        Event(
            "blocked",
            "w",
            "W",
            session_id="s",
            data={
                "reason": "no key",
                "needs": "a key",
                "partial_progress": "half done",
            },
        )
    )
    activity = list(vm.agents["w"].activity_log)
    assert [entry["kind"] for entry in activity].count("blocked") == 1, activity
    vm.apply(
        Event(
            "blocked",
            "w",
            "W",
            session_id="s",
            data={
                "reason": "no key",
                "needs": "a key",
                "partial_progress": "",
                "replay": True,
            },
        )
    )
    assert vm.agents["w"].partial_progress == "half done"
    assert vm.agents["w"].status == "blocked"
    assert vm.agents["w"].activity_log == activity
    print("[a_resume_keeps_a_blocked_agents_progress] OK")


async def test_the_view_starts_where_the_session_measured(tmp_path: Path) -> None:
    """The hub measured the log itself, after the session had begun writing
    to it: those rows were rebuilt into the view and applied again live (the
    task twice in the chat, counters doubled)."""
    with isolated(tmp_path):
        hub = WebHub(FakeManager(), PromptBroker(), mode="serve", server_info={})
        session = Session.create("fresh")
        # Rows this run wrote after starting (they come to the hub live).
        session.events_path.write_text(
            json.dumps(
                {
                    "kind": "user_message",
                    "agent_id": "c",
                    "ts": 1.0,
                    "data": {"text": "hi"},
                }
            )
            + "\n",
            encoding="utf-8",
        )
        active = SimpleNamespace(
            session=session, session_id=session.session_id, log_offset=0
        )
        hub._on_session("starting", active)
        assert session.session_id not in hub._loading, (
            "nothing to rebuild: it's all live"
        )
    print("[the_view_starts_where_the_session_measured] OK")


async def test_a_second_start_supersedes_a_loading_view(tmp_path: Path) -> None:
    """W23: resuming a session again while its view was still being rebuilt
    let the first load take the second one's held events, losing some."""
    with isolated(tmp_path):
        manager = FakeManager()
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


async def _async_tests(root: Path) -> None:
    await test_replay_shows_an_agent_at_the_scrub_point(root / "replay")
    await test_the_view_starts_where_the_session_measured(root / "view")
    await test_a_second_start_supersedes_a_loading_view(root / "reload")


def main() -> int:
    root = Path(tempfile.mkdtemp(prefix="tg-web-view-"))
    for name in ("replay", "midpoints", "view", "reload"):
        (root / name).mkdir()
    asyncio.run(_async_tests(root))
    test_chat_ids_stay_unique_past_the_cap()
    test_empty_narrate_does_not_touch_view()
    test_activity_trim_recurses()
    test_live_pieces_carry_numbers()
    test_the_view_after_a_reply_and_an_answer()
    test_a_blocked_agent_answering_stays_blocked_in_view()
    test_replay_midpoints_give_the_same_view(root / "midpoints")
    test_views_round_trip_line_by_line()
    test_view_model_restart_clears_replayed_pauses_and_report_patches()
    test_a_resume_keeps_a_blocked_agents_progress()
    print("All web-view tests passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
