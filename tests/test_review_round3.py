"""Regression tests for the third review round (a targeted review of the
day's work, and an open review of the whole project): a session's cleanup,
snippets that leave processes behind, export and the project README with
links and pipes, the web view's first events, compaction's pinned
instruction, and the rest of the round's fixes.
"""

from __future__ import annotations

import asyncio
import io
import json
import os
import sys
import tempfile
import time
import zipfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from taskgenie import agent as agent_module
from taskgenie import narrator as narrator_module
from taskgenie.archivist import _latest_instruction
from taskgenie.config import CONFIG
from taskgenie.event_logger import JSONLEventLogger
from taskgenie.events import BUS
from taskgenie.interaction import PromptBroker
from taskgenie.prompts import CUT_OFF_NUDGE, NO_TOOL_CALL_NUDGE
from taskgenie.runner import (
    ActiveSession,
    RunOptions,
    SessionManager,
    write_project_readme,
)
from taskgenie.session import Session
from taskgenie.tools import work
from taskgenie.web.hub import WebHub
from tests.helpers import ThreadEvent, auto_answer, quiet_console
from tests.test_review_rt4 import reply, tc
from tests.test_sessions import _wait_for
from tests.test_web_ui import _FakeManager, isolated


def _agent(root: Path) -> Any:
    ws, scratch = root / "ws", root / "sess" / "agents" / "a1"
    ws.mkdir(parents=True)
    scratch.mkdir(parents=True)
    return SimpleNamespace(name="Dev", workspace_dir=str(ws), scratch_dir=str(scratch))


# -- a session's cleanup ---------------------------------------------------------


async def test_a_stop_during_the_closing_narration_still_cleans_up(
    tmp_path: Path,
) -> None:
    """A Stop while the closing narration waited on the model cancelled the
    rest of the session's cleanup: its run lock stayed held (resuming it
    failed until a restart) and listeners never heard it ended."""

    class _CEO:
        async def model_name(self) -> str:
            return "m"

        async def chat(self, messages: list, tools: Any = None, **_kwargs: Any) -> Any:
            return reply(tc("c", "complete", report="done"))

    calls: list[int] = []

    class _Hangs:
        async def chat(self, messages: list, **_kwargs: Any) -> Any:
            calls.append(1)
            await asyncio.sleep(3600)

    ended = ThreadEvent()
    with isolated(tmp_path, narrator=True):
        agent_module.LLM = _CEO()  # type: ignore[assignment]
        saved = narrator_module.LLM
        narrator_module.LLM = _Hangs()  # type: ignore[assignment]
        broker = PromptBroker()
        answered = auto_answer(broker, [None])  # end it at the follow-up
        manager = SessionManager(
            broker=broker, console=quiet_console(), options=RunOptions()
        )
        manager.add_listener(lambda event, _active: event == "ended" and ended.set())
        try:
            active = manager.start_new("say hi")
            await _wait_for(lambda: answered and calls)
            await asyncio.sleep(0.5)  # into the closing narration, waiting on the model
            active.cancel()
            active.cancel()  # a second click
            await asyncio.wait_for(active.wait(), 15)
            await asyncio.wait_for(ended.wait(), 5)
            again = Session.load(active.session_id)
            again.acquire_run_lock()  # the lock went with the session
            again.release_run_lock()
        finally:
            narrator_module.LLM = saved
            await manager.shutdown()
    print("[a_stop_during_the_closing_narration_still_cleans_up] OK")


async def test_a_log_that_fails_isnt_the_end(tmp_path: Path) -> None:
    """The event log dying (it couldn't open, a full disk) took the
    session's cleanup with it: stop() raised, its subscription stayed."""
    before = len(BUS._subscribers)
    folder = tmp_path / "events.jsonl"
    folder.mkdir()  # can't be opened as a file
    logger_ = JSONLEventLogger(folder, session_id="s")
    logger_.start()
    await asyncio.sleep(0.1)
    await logger_.stop()  # doesn't raise
    assert len(BUS._subscribers) == before, "the subscription went"
    print("[a_log_that_fails_isnt_the_end] OK")


def test_a_second_stop_is_one() -> None:
    sent: list[Any] = []
    active = ActiveSession(session=SimpleNamespace(session_id="s"))  # type: ignore[arg-type]
    active.task = SimpleNamespace(cancel=lambda: None)  # type: ignore[assignment]
    active.loop = SimpleNamespace(call_soon_threadsafe=sent.append)  # type: ignore[assignment]
    active.cancel()
    active.cancel()
    assert len(sent) == 1, "a second Stop would cut the cleanup short"
    print("[a_second_stop_is_one] OK")


# -- snippets ------------------------------------------------------------------------


async def test_a_background_server_doesnt_hold_the_call(tmp_path: Path) -> None:
    """`npm run dev & curl ...`: the snippet exits, the server it left holds
    its output open -- the call waited to the timeout and said TIMEOUT. Now
    it's stopped after a moment, and the real exit code comes back."""
    saved = CONFIG.exec_timeout_seconds
    object.__setattr__(CONFIG, "exec_timeout_seconds", 40)
    try:
        code = (
            "import subprocess, sys\n"
            "subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
            "print('server started')\n"
        )
        start = time.monotonic()
        out = await work._exec_code(
            _agent(tmp_path), {"language": "python", "code": code}
        )
        took = time.monotonic() - start
    finally:
        object.__setattr__(CONFIG, "exec_timeout_seconds", saved)
    assert took < 20, (took, out)
    assert "exit_code=0" in out and "server started" in out, out
    assert "running in the background" in out and "TIMEOUT" not in out, out
    print("[a_background_server_doesnt_hold_the_call] OK")


async def test_escaped_processes_end_with_the_call(tmp_path: Path) -> None:
    """`setsid` left the process group, and outlived the call."""
    if not sys.platform.startswith("linux"):
        print("[escaped_processes_end_with_the_call] skipped (Linux: /proc)")
        return
    pid_file = tmp_path / "pid"
    code = (
        "import subprocess, sys\n"
        "p = subprocess.Popen(['sleep', '60'], start_new_session=True,\n"
        "                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)\n"
        f"open({str(pid_file)!r}, 'w').write(str(p.pid))\n"
    )
    out = await work._exec_code(_agent(tmp_path), {"language": "python", "code": code})
    assert "exit_code=0" in out, out
    pid = int(pid_file.read_text())
    for _ in range(50):
        try:
            state = Path(f"/proc/{pid}/stat").read_text().split()[2]
        except OSError:
            break  # gone
        if state == "Z":
            break  # killed (a zombie until its new parent reaps it)
        await asyncio.sleep(0.1)
    else:
        raise AssertionError(f"pid {pid} outlived the call")
    print("[escaped_processes_end_with_the_call] OK")


# -- export and the README -----------------------------------------------------------


def test_export_reads_through_the_checks(tmp_path: Path) -> None:
    """Export checked a file, then reopened it by name: one swapped for a
    link in between went into the zip (a host secret, say). Each file is now
    opened like an agent's read -- a link, hardlink or pipe stays out."""
    base = tmp_path / "proj"
    base.mkdir()
    (base / "ok.txt").write_text("fine", encoding="utf-8")
    outside = tmp_path / "secret.txt"
    outside.write_text("ssh key", encoding="utf-8")
    made_link = False
    try:
        (base / "notes.txt").symlink_to(outside)
        made_link = True
    except OSError:
        pass  # (Windows without the right to make links)
    if hasattr(os, "mkfifo"):
        os.mkfifo(base / "pipe.txt")
    saved = work.is_link
    work.is_link = lambda _path: False  # as if the walk saw it before the swap
    try:
        out = io.BytesIO()
        work.zip_workspace(base, 10_000_000, out)  # no hang on the pipe
    finally:
        work.is_link = saved
    names = zipfile.ZipFile(io.BytesIO(out.getvalue())).namelist()
    # (What was left out is listed in the zip.)
    assert names == ["proj/ok.txt", "proj/TASKGENIE_SKIPPED.txt"], names
    print(
        f"[export_reads_through_the_checks] OK{'' if made_link else ' (no link made here)'}"
    )


def test_the_readme_isnt_waited_on(tmp_path: Path) -> None:
    """A pipe named README.md: the end of the CEO's turn waited on it forever."""
    if not hasattr(os, "mkfifo"):
        print("[the_readme_isnt_waited_on] skipped (no named pipes here)")
        return
    from concurrent.futures import ThreadPoolExecutor

    with isolated(tmp_path):
        session = Session.create("pipe")
        session.project_dir.mkdir(parents=True, exist_ok=True)
        os.mkfifo(session.project_dir / "README.md")
        with ThreadPoolExecutor(1) as pool:
            written = pool.submit(write_project_readme, session, "the report").result(
                timeout=10
            )
        assert written is not None and written[0].name == "TASKGENIE_REPORT.md", written
    print("[the_readme_isnt_waited_on] OK")


# -- the web view ----------------------------------------------------------------------


async def test_the_view_starts_where_the_session_measured(tmp_path: Path) -> None:
    """The hub measured the log itself, after the session had begun writing
    to it: those rows were rebuilt into the view and applied again live (the
    task twice in the chat, counters doubled)."""
    with isolated(tmp_path):
        hub = WebHub(_FakeManager(), PromptBroker(), mode="serve", server_info={})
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


# -- compaction ------------------------------------------------------------------------


def test_compaction_doesnt_pin_a_nudge() -> None:
    """The harness's "your reply was cut off" counted as the agent's latest
    instruction: the user's real one was summarised away."""
    task = "USER FOLLOW-UP: switch the database to Postgres"
    band = [
        {"role": "user", "content": task},
        {"role": "assistant", "content": "On it." * 50},
        {"role": "user", "content": CUT_OFF_NUDGE},
        {"role": "user", "content": NO_TOOL_CALL_NUDGE},
    ]
    assert _latest_instruction(band) == task
    print("[compaction_doesnt_pin_a_nudge] OK")


# -- saving, deleting, resuming --------------------------------------------------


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


def test_a_running_session_isnt_deleted_or_loaded_unlocked(tmp_path: Path) -> None:
    """`--delete` of a running session half-deleted it (Windows) and broke
    its saves; resume loaded it before taking its lock."""
    from taskgenie.__main__ import _delete_session

    with isolated(tmp_path):
        session = Session.create("busy")
        session.save()
        session.acquire_run_lock()  # "another process" runs it
        try:
            assert Session.run_lock_held(session.root_dir)
            assert _delete_session(session.session_id, force=True) == 1
            assert session.root_dir.exists()
            try:
                Session.lock_and_load(session.session_id)
            except RuntimeError:
                pass
            else:
                raise AssertionError("loaded while another process had it")
        finally:
            session.release_run_lock()
        assert not Session.run_lock_held(session.root_dir)
        loaded = Session.lock_and_load(session.session_id)  # now it's free
        assert (
            Session.run_lock_held(loaded.root_dir) is False
            or loaded._lock_fd is not None
        )
        loaded.release_run_lock()
        assert _delete_session(session.session_id, force=True) == 0
        assert not session.root_dir.exists()
    print("[a_running_session_isnt_deleted_or_loaded_unlocked] OK")


def test_resume_finds_the_turn_exactly() -> None:
    """A pending turn counted as delivered if any user message contained it:
    a turn "yes" was found in "yes, and also...", and never sent again."""
    from taskgenie.archivist import ARCHIVED_SUMMARY_PREFIX, PINNED_INSTRUCTION_MARKER
    from taskgenie.runner import _has_turn

    assert not _has_turn({"role": "user", "content": "yes, and add tests"}, "yes")
    assert _has_turn({"role": "user", "content": "yes"}, "yes")
    pinned = f"{ARCHIVED_SUMMARY_PREFIX}] ...{PINNED_INSTRUCTION_MARKER}yes"
    assert _has_turn({"role": "user", "content": pinned}, "yes")
    print("[resume_finds_the_turn_exactly] OK")


# -- logs and stats ----------------------------------------------------------------


async def test_a_cut_off_log_row_doesnt_swallow_the_next(tmp_path: Path) -> None:
    from taskgenie.events import SESSION_ID, Event

    path = tmp_path / "events.jsonl"
    path.write_text(
        '{"kind": "spawn", "agent_id": "a"}\n{"kind": "llm_ca', encoding="utf-8"
    )
    logger_ = JSONLEventLogger(path, session_id="s")
    logger_.start()
    token = SESSION_ID.set("s")
    try:
        BUS.publish(Event("narrate", "a", "A", data={"text": "first of this run"}))
    finally:
        SESSION_ID.reset(token)
    await logger_.drain()
    await logger_.stop()
    rows = path.read_text(encoding="utf-8").splitlines()
    assert rows[1] == '{"kind": "llm_ca', rows
    assert json.loads(rows[2])["data"]["text"] == "first of this run"
    print("[a_cut_off_log_row_doesnt_swallow_the_next] OK")


def test_stats_take_who_replays_bring_back() -> None:
    """Replayed spawns and states (a resume) were skipped whole: a worker
    resumed as interrupted stayed "working", and an agent whose only spawn
    row was a replay dropped out with its tokens."""
    from taskgenie.stats import StatsAccumulator

    acc = StatsAccumulator()
    for row in (
        {
            "kind": "spawn",
            "agent_id": "w",
            "agent_name": "W",
            "data": {"role_type": "worker", "replay": True},
        },
        {
            "kind": "state",
            "agent_id": "w",
            "data": {"status": "interrupted", "replay": True},
        },
        {"kind": "blocked", "agent_id": "w", "data": {"replay": True}},
        {
            "kind": "llm_call",
            "agent_id": "w",
            "data": {"prompt_tokens": 100, "completion_tokens": 5},
        },
    ):
        acc.feed(row)
    stats = acc.result()
    assert (
        stats.agents["w"].status == "interrupted" and stats.agents["w"].llm_calls == 1
    )
    assert stats.blockers_total == 0, "replays aren't counted"
    print("[stats_take_who_replays_bring_back] OK")


# -- the team -----------------------------------------------------------------------


async def test_a_finishing_manager_ends_its_whole_team() -> None:
    """Only the CEO drained its subtree: a manager finishing left a blocked
    sub-manager's workers running, using slots and the workspace."""
    from taskgenie.agent import Agent
    from taskgenie.org import current_org

    org = current_org()
    org.agents.clear()
    m = Agent(name="M", role_type="manager", system_prompt="m")
    s = Agent(name="S", role_type="manager", system_prompt="s", parent=m)
    m.children = [s]
    worker_task = asyncio.ensure_future(asyncio.sleep(60))
    s.task_assignments["t1"] = worker_task  # its (blocked) worker's run
    m.parent = Agent(name="CEO", role_type="ceo", system_prompt="c")  # not the root
    await m._drain_pending_assignments()
    assert worker_task.cancelled()
    org.agents.clear()
    print("[a_finishing_manager_ends_its_whole_team] OK")


def test_the_budget_remembers_reset_agents(tmp_path: Path) -> None:
    from taskgenie.runner import activate

    with isolated(tmp_path):
        session = Session.create("budget")
        session.data.retired_tokens = 910_000
        # In a copy of the context: activate() sets the session id and org
        # for what runs after it (left set, every later test's events were
        # tagged with this session).
        import contextvars

        org = contextvars.copy_context().run(activate, session)
        assert org.retired_tokens == 910_000, "kept across a resume"
    print("[the_budget_remembers_reset_agents] OK")


# -- the web UI -------------------------------------------------------------------------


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


def test_the_view_makes_its_own_report_html() -> None:
    from taskgenie.events import Event
    from taskgenie.viewmodel import ViewModel

    vm = ViewModel("s")
    vm.apply(
        Event(
            "report",
            "ceo",
            "CEO",
            data={"report": "**done**", "report_html": "<img src=x onerror=alert(1)>"},
            session_id="s",
        )
    )
    assert (
        "onerror" not in vm.report["report_html"]
        and "<strong>done</strong>" in vm.report["report_html"]
    )
    print("[the_view_makes_its_own_report_html] OK")


def test_history_pictures_come_on_demand() -> None:
    from taskgenie.images import ImageReply, data_url
    from taskgenie.web.server import _picture_placeholders

    url = data_url("image/png", b"\x89PNG\r\n\x1a\n" + b"\x00" * 3000)
    messages = [
        {"role": "user", "content": "look"},
        {
            "role": "tool",
            "tool_call_id": "v",
            "content": ImageReply("shot.png", url).content(),
        },
    ]
    out = _picture_placeholders(messages)
    assert out[0] is messages[0]
    picture = out[1]["content"][1]
    from taskgenie.web.server import _picture_id

    assert picture == {
        "type": "picture",
        "id": _picture_id(url),
        "n": 0,
        "kind": "png",
        "bytes": len(url.partition(",")[2]) * 3 // 4,
    }
    assert "base64" not in json.dumps(out)
    # The id names the picture, not its place: the same in any history.
    assert _picture_id(url) != _picture_id(url[:-4] + "AAAA")
    print("[history_pictures_come_on_demand] OK")


async def test_a_malformed_command_doesnt_end_the_connection(tmp_path: Path) -> None:
    from tests.test_web_ui import _origin, _sign_in, web_client

    with isolated(tmp_path):
        async with web_client(_FakeManager()) as (client, _hub, _broker):
            await _sign_in(client)
            ws = await client.ws_connect("/ws", headers={"Origin": _origin(client)})
            await ws.receive_json(timeout=5)

            async def request(msg: dict[str, Any]) -> dict[str, Any]:
                await ws.send_json(msg)
                while True:
                    reply_ = await ws.receive_json(timeout=5)
                    if reply_.get("t") == "ack" and reply_.get("id") == msg["id"]:
                        return reply_

            bad = await request(
                {"t": "start_session", "task": "x", "project": 5, "id": 1}
            )
            assert bad["ok"] is False, bad
            long_reply = await request(
                {"t": "reply", "prompt_id": "p", "text": "x" * 20_001, "id": 2}
            )
            assert long_reply["ok"] is False and "limited" in long_reply["error"], (
                long_reply
            )
            assert not ws.closed, "the connection stays"
            await ws.close()
    print("[a_malformed_command_doesnt_end_the_connection] OK")


# -- odds and ends ------------------------------------------------------------------------


def test_odds_and_ends() -> None:
    from taskgenie import voices

    for _ in range(500):
        assert len(voices.resolve("surprise+cynic")) == 2
    print("[odds_and_ends] OK")


def test_the_narrator_shrinks_what_it_has() -> None:
    """Refused as too long by a server smaller than the configured window:
    halving relative to the budget found nothing to drop."""
    c = narrator_module._Conversation(transcript=[f"You: {i}" for i in range(40)])
    for i in range(6):
        c.turns.append(
            {
                "user": {"role": "user", "content": "e" * 400},
                "assistant": {"role": "assistant", "content": f"line {i}"},
                "heard": None,
                "said": f"line {i}",
            }
        )
    assert narrator_module._shrink(c, None)
    assert (
        len(c.turns) == 3
        and c.transcript[0] == "You: 20"
        and c.transcript[-1] == "You: line 2"
    )
    print("[the_narrator_shrinks_what_it_has] OK")


async def _async_tests(root: Path) -> None:
    for name, fn in (
        ("stop", test_a_stop_during_the_closing_narration_still_cleans_up),
        ("log", test_a_log_that_fails_isnt_the_end),
        ("bg", test_a_background_server_doesnt_hold_the_call),
        ("escaped", test_escaped_processes_end_with_the_call),
        ("view", test_the_view_starts_where_the_session_measured),
        ("save", test_a_queued_save_stages_when_its_turn_comes),
        ("cutrow", test_a_cut_off_log_row_doesnt_swallow_the_next),
        ("ws", test_a_malformed_command_doesnt_end_the_connection),
    ):
        (root / name).mkdir()
        await fn(root / name)
    await test_a_finishing_manager_ends_its_whole_team()


def main() -> int:
    root = Path(tempfile.mkdtemp(prefix="tg-round3-"))
    test_a_second_stop_is_one()
    test_compaction_doesnt_pin_a_nudge()
    test_resume_finds_the_turn_exactly()
    test_stats_take_who_replays_bring_back()
    test_live_pieces_carry_numbers()
    test_the_view_makes_its_own_report_html()
    test_history_pictures_come_on_demand()
    test_odds_and_ends()
    test_the_narrator_shrinks_what_it_has()
    for name, fn in (
        ("export", test_export_reads_through_the_checks),
        ("readme", test_the_readme_isnt_waited_on),
        ("delete", test_a_running_session_isnt_deleted_or_loaded_unlocked),
        ("budget", test_the_budget_remembers_reset_agents),
    ):
        (root / name).mkdir()
        fn(root / name)
    asyncio.run(_async_tests(root))
    print("\nAll round-three review tests passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
