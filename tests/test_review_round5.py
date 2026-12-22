"""Regression tests for the fifth review round (after the runner split):
resume, the model client, pictures, the web UI, files, stats, the CLI.
(The runner itself: tests/test_runner_container.py.)

Run: python -m tests.test_review_round5
"""

from __future__ import annotations

import asyncio
import io
import os
import signal
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from taskgenie import images
from taskgenie.config import CONFIG
from taskgenie.events import Event
from taskgenie.session import Session
from taskgenie.tools import work
from tests.test_review_round4 import _client, _history, _ok, _restore, _setting, _urls
from tests.test_view_image import _png, _refusal
from tests.test_web_ui import isolated

# -- resume ----------------------------------------------------------------------


def test_resume_after_a_compaction_during_the_turn(tmp_path: Path) -> None:
    """Compacted during the turn, the CEO's history put the turn's message
    in the summary (index 2), before where it was to go: it was sent again."""
    from taskgenie.archivist import ARCHIVED_SUMMARY_PREFIX, PINNED_INSTRUCTION_MARKER
    from taskgenie.runner import plan_resume

    with isolated(tmp_path):
        session = Session.create("compacted turn")
        session.data.ceo_id = "ceo"
        session.data.status = "running"
        session.data.pending_turn = "yes"
        session.data.pending_turn_at = 4
        session.data.pending_turn_compactions = 0
        summary = f"{ARCHIVED_SUMMARY_PREFIX} of 9 earlier messages, written by you]: ...{PINNED_INSTRUCTION_MARKER}yes"
        session.data.agents = {
            "ceo": {
                "id": "ceo",
                "name": "CEO",
                "status": "working",
                "compaction_stats": {"count": 1},
                "messages": [
                    {"role": "system", "content": "CEO of TaskGenie"},
                    {"role": "user", "content": "build it"},
                    {"role": "user", "content": summary},
                    *({"role": "assistant", "content": f"step {i}"} for i in range(6)),
                ],
            }
        }
        assert plan_resume(session).kind != "replay", "the turn was sent twice"
    print("[resume_after_a_compaction_during_the_turn] OK")


# -- the model client ------------------------------------------------------------


async def test_the_reply_limit_the_server_says() -> None:
    """vLLM says the prompt's real size when prompt + max_tokens don't fit:
    the request goes once more with exactly the room there is."""
    sent: list[int] = []

    async def create(**kw: Any) -> Any:
        sent.append(kw["max_tokens"])
        if kw["max_tokens"] + 28000 > 32768:  # (the real prompt: 28,000)
            raise _refusal(
                400,
                "This model's maximum context length is 32768 tokens. However, you "
                "requested 33768 tokens (28000 in the messages, 5768 in the completion).",
            )
        return _ok()

    saved = _setting(ctx_window_tokens=32768, max_output_tokens=32768, stream=False)
    try:
        client = _client(create)
        await client.chat([{"role": "user", "content": "x" * 80_000}], lane="worker")
        assert sent[-1] == 32768 - 28000 - 16 and len(sent) == 2, sent
    finally:
        _restore(saved)
    print("[the_reply_limit_the_server_says] OK")


async def test_a_request_that_fails_alone_stops() -> None:
    """A 500 for this request only ("failed to parse input") while others
    go through was retried for the whole outage window (10 minutes)."""
    calls = {"bad": 0}

    async def create(**kw: Any) -> Any:
        if kw["messages"][-1]["content"] == "bad":
            calls["bad"] += 1
            raise _refusal(500, "Failed to parse input")
        return _ok()

    saved = _setting(stream=False, llm_retry_seconds=600)
    real_sleep = asyncio.sleep
    asyncio.sleep = lambda *_a, **_k: real_sleep(0.01)  # type: ignore[assignment]
    try:
        client = _client(create)

        async def others() -> None:
            for _ in range(200):
                await client.chat([{"role": "user", "content": "fine"}], lane="worker")
                await real_sleep(0.01)

        background = asyncio.ensure_future(others())
        started = time.monotonic()
        try:
            await client.chat([{"role": "user", "content": "bad"}], lane="worker")
            raise AssertionError("it didn't give up")
        except Exception as e:  # noqa: BLE001 -- the 500 itself
            assert "parse input" in str(e), e
        assert time.monotonic() - started < 60 and calls["bad"] <= 6, calls
        background.cancel()
        await asyncio.gather(background, return_exceptions=True)
    finally:
        asyncio.sleep = real_sleep  # type: ignore[assignment]
        _restore(saved)
    print("[a_request_that_fails_alone_stops] OK")


def test_giving_up_raises_a_new_error_each_time() -> None:
    from taskgenie.llm import _Endpoint
    from taskgenie.scheduler import SlotScheduler

    endpoint = _Endpoint(SlotScheduler(2))
    endpoint.failed(object(), ConnectionError("refused"))
    first, second = endpoint.give_up(), endpoint.give_up()
    assert first is not second and "refused" in str(first)
    endpoint.succeeded(object())
    assert endpoint._last_error == "", "nothing kept after it's back"
    print("[giving_up_raises_a_new_error_each_time] OK")


async def test_pictures_by_position_and_only_named_limits() -> None:
    shot = images.data_url("image/png", _png(20, 20))
    other = images.data_url("image/png", _png(21, 21))
    # The same picture viewed twice is two pictures: the newest one kept.
    kept = images.keep_newest_pictures(_history(shot, shot), 1, "[older]")
    assert len(_urls(kept)) == 1 and "[older]" in str(kept[2]["content"])
    # A refusal that names no limit doesn't make one (an unreadable picture
    # among three left every agent one picture for good).
    sent: list[list[str]] = []

    async def create(**kw: Any) -> Any:
        urls = _urls(kw["messages"])
        sent.append(urls)
        if other in urls:
            raise _refusal(400, "invalid image")
        return _ok()

    saved = _setting(stream=False)
    try:
        client = _client(create)
        await client.chat(_history(shot), lane="worker")  # carried fine: good
        await client.chat(_history(shot, other), lane="worker")
        assert "m" not in client._picture_limits, client._picture_limits
        assert images.picture_key(other) in client._bad_pictures
        assert images.picture_key(shot) not in client._bad_pictures, (
            "it went through before"
        )
    finally:
        _restore(saved)
    print("[pictures_by_position_and_only_named_limits] OK")


async def test_a_cut_off_summary_isnt_taken() -> None:
    from taskgenie import archivist

    async def chat(_messages: list) -> dict[str, Any]:
        return {"content": "The team built the eng", "finish_reason": "length"}

    plan = archivist._plan(
        [{"role": "system", "content": "s"}, {"role": "user", "content": "t"}]
        + [
            {"role": "user" if i % 2 else "assistant", "content": f"m{i}"}
            for i in range(40)
        ],
        4,
    )
    try:
        await archivist._summary_in_context(chat, [], plan)
        raise AssertionError("half a summary was taken")
    except archivist._NoSummary:
        pass
    print("[a_cut_off_summary_isnt_taken] OK")


async def test_a_narration_leaves_the_only_reserved_slot() -> None:
    from taskgenie.scheduler import SlotScheduler
    from tests.test_scheduler import _Holder, _settle

    sched = SlotScheduler(4, reserved=1)
    log: list[str] = []
    workers = [_Holder(sched, "worker", f"w{i}", log) for i in range(5)]
    await _settle()
    narrator = _Holder(sched, "background", "narrator", log)
    await _settle()
    assert not narrator.started.is_set(), "it took the only slot a lead has"
    for h in [*workers, narrator]:
        h.release.set()
    for h in workers:
        await h.task
    await narrator.task
    print("[a_narration_leaves_the_only_reserved_slot] OK")


# -- sessions and the web UI ------------------------------------------------------


async def test_shutdown_stops_every_session_at_once() -> None:
    from taskgenie.runner import SessionManager
    from tests.helpers import quiet_console

    manager = SessionManager(broker=None, console=quiet_console())
    cancelled: dict[str, float] = {}
    started = time.monotonic()

    def fake(sid: str) -> Any:
        done = asyncio.Event()

        def cancel() -> None:
            cancelled[sid] = time.monotonic() - started
            asyncio.get_running_loop().call_later(0.5, done.set)

        async def wait() -> int:
            await done.wait()
            return 130

        return SimpleNamespace(running=True, cancel=cancel, wait=wait, session_id=sid)

    for sid in ("a", "b", "c"):
        manager.sessions[sid] = fake(sid)  # type: ignore[assignment]
    await manager.shutdown()
    assert max(cancelled.values()) < 0.3, cancelled  # (one at a time: 0, 0.5, 1.0)
    print("[shutdown_stops_every_session_at_once] OK")


async def test_a_lead_calling_a_workers_tool_is_told_so() -> None:
    """Live run: a manager called write_workspace (a worker's tool) with
    the wrong arguments and was told "missing `content`, call it again"
    -- which it never could -- then completed with a "placeholder" report
    and was fired. It's told the tool isn't its own, and to delegate."""
    from tests.test_review_full1 import _team
    from tests.test_review_rt4 import ScriptLLM, _install, reply, tc

    seen: list[str] = []

    def eng(turn: int, messages: list) -> Any:
        if turn == 0:
            return reply(
                tc("w", "write_workspace", path="design/DOC.md", report="placeholder")
            )
        seen.append(str(messages[-1].get("content")))
        return reply(tc("c", "complete", report="delegated"))

    restore = _install(ScriptLLM({"Eng": eng}))
    try:
        _ceo, mgr, _dev = _team()
        await mgr.run("merge the drafts")
    finally:
        restore()
    assert (
        seen and "[unknown_tool] write_workspace is not one of your tools" in seen[0]
    ), seen
    assert "worker" in seen[0] and "tool_args_error" not in seen[0], seen
    print("[a_lead_calling_a_workers_tool_is_told_so] OK")


async def test_the_live_runs_tool_slips() -> None:
    """A live run's mistakes, each now caught or explained:
    - exec_* without `language` (2): guessed from the code;
    - Python sent as shell (1): run, and told it's Python;
    - a screenshot's absolute scratch path to view_image (2): found there;
    - overwrite warnings for an integrator that owns its file (7): only if
      someone else changed it since this agent read or wrote it;
    - a missing argument (4): the message names what did arrive."""
    from taskgenie.agent import _fit_args

    assert work._guess_language("import os\nprint(os.getcwd())") == "python"
    assert work._guess_language("ls -la && npm test") == "shell"
    assert work._guess_language("ls -la") == "shell"  # (parses as `ls - la`)
    assert work._guess_language("x = 1\nprint(x)") == "python"
    assert work._guess_language("#!/bin/bash\necho hi") == "shell"

    agent = SimpleNamespace(
        name="Dev",
        scratch_dir=work.scratch_for("Dev-r6", str(CONFIG.work_dir / "r6" / "scratch")),
        workspace_dir=tempfile.mkdtemp(),
        read_workspace_paths=set(),
        workspace_stamps={},
    )
    out = await work._exec_code(agent, {"code": "print(6 * 7)"})
    assert "42" in out, out
    out = await work._exec_code(
        agent, {"language": "shell", "code": "t = open('x.md').read()\nprint(t)"}
    )
    assert "run it with language='python'" in out, out

    shot = Path(agent.scratch_dir) / "shots" / "menu.png"
    shot.parent.mkdir(parents=True)
    shot.write_bytes(_png(32, 24))
    reply = work._view_image_io(agent, {"path": str(shot)})  # area left out
    assert isinstance(reply, images.ImageReply), reply
    assert "ERROR" in str(work._view_image_io(agent, {"path": "/etc/passwd"}))

    ws = Path(agent.workspace_dir)
    (ws / "CONTRACT.md").write_text("v1", encoding="utf-8")
    await work._read_workspace(agent, {"path": "CONTRACT.md"})
    for version in ("v2", "v3"):
        out = await work._write_workspace(
            agent, {"path": "CONTRACT.md", "content": version, "mode": "overwrite"}
        )
        assert out.startswith("wrote"), out  # its own file, changed by nobody else
    await asyncio.sleep(0.01)
    (ws / "CONTRACT.md").write_text("someone else's change", encoding="utf-8")
    out = await work._write_workspace(
        agent, {"path": "CONTRACT.md", "content": "v4", "mode": "overwrite"}
    )
    assert "refused" in out, out  # changed by someone else since

    # A workspace file edited with the scratch's edit_file: told where it is.
    (ws / "tests").mkdir()
    (ws / "tests" / "run.py").write_text("x = 1\n", encoding="utf-8")
    out = await work._edit_file(
        agent, {"path": "tests/run.py", "old_text": "x = 1", "new_text": "x = 2"}
    )
    assert "IS in the shared workspace" in out and "edit_workspace" in out, out
    out = await work._read_workspace(agent, {"path": "shots/menu.png"})
    assert "IS in your scratch" in out, out
    out = await work._read_file(agent, {"path": "nowhere.txt"})
    assert "does not exist" in out and "IS in" not in out, out

    _args, problem = _fit_args(
        "edit_file", {"file": "a.py", "old_text": "x", "new_text": "y"}
    )
    assert problem is not None and "`file`" in problem and "`path`" in problem, problem
    print("[the_live_runs_tool_slips] OK")


async def test_a_lead_hears_its_worker_is_waiting_for_it() -> None:
    """Live run: a lead told its tester to hold for GO, then awaited the
    tester's task; the tester waited for messages. Each waited for the
    other until the tester's 10-minute wait ran out. await_results returns
    once every task it's waiting on is held by a wait for mail."""
    import taskgenie.agent as agent_module
    from tests.test_review_full1 import _team

    saved_hold = agent_module._HOLD_SECONDS
    agent_module._HOLD_SECONDS = 0.05  # (a wait counts as holding after this)
    try:
        _ceo, mgr, dev = _team()
        loop = asyncio.get_running_loop()
        hold: asyncio.Future[Any] = loop.create_future()  # the tester's task
        busy: asyncio.Future[Any] = loop.create_future()  # another worker's
        mgr.task_assignments.update({"t-tester": hold, "t-other": busy})  # type: ignore[dict-item]
        mgr.task_targets.update({"t-tester": dev.id, "t-other": "nobody"})

        # While another task is still working, the tester's wait doesn't end it.
        awaiting = asyncio.ensure_future(
            mgr._tool_await_results(["t-tester", "t-other"])
        )
        waiting = asyncio.ensure_future(dev._tool_wait_for_messages(600))
        await asyncio.sleep(0.05)
        assert not awaiting.done(), "returned while another worker was working"
        from taskgenie.result import RunResult

        busy.set_result(RunResult(kind="done", report="fixed"))
        out = await asyncio.wait_for(awaiting, 2)
        assert out["t-other"]["status"] == "done", out
        assert out["t-tester"].get("waiting_for_messages") is True, out
        assert (
            "message" in out["_note"]["message"] and "Dev" in out["_note"]["message"]
        ), out

        # Told once per wait: awaiting again blocks (no loop of model calls).
        again = asyncio.ensure_future(mgr._tool_await_results(["t-tester"]))
        await asyncio.sleep(0.05)
        assert not again.done(), "the same wait was reported twice"
        # The tester gets its GO, then waits again: that's news.
        dev.inbox.append({"from_id": mgr.id, "from_name": mgr.name, "text": "GO"})
        dev._mail_waiter().set()
        await asyncio.wait_for(waiting, 2)
        dev._mail_waiter().clear()
        dev.inbox.clear()
        waiting = asyncio.ensure_future(dev._tool_wait_for_messages(600))
        out = await asyncio.wait_for(again, 2)
        assert out["t-tester"].get("waiting_for_messages") is True, out
        waiting.cancel()
        await asyncio.gather(waiting, return_exceptions=True)
        hold.cancel()
    finally:
        agent_module._HOLD_SECONDS = saved_hold
    print("[a_lead_hears_its_worker_is_waiting_for_it] OK")


async def test_a_placeholder_report_is_refused_once() -> None:
    """Live run: two leads completed with "placeholder" (their deliverable
    unwritten) and were fired with their teams. The first such `complete`
    in a run is refused; a second goes through; a real report never is."""
    from tests.test_review_full1 import _team
    from tests.test_review_rt4 import ScriptLLM, _install, reply, tc

    seen: list[str] = []

    def eng(turn: int, messages: list) -> Any:
        if turn > 0:
            seen.append(str(messages[-1].get("content")))
        if turn == 0:
            return reply(tc("c0", "complete", report="placeholder"))
        return reply(tc(f"c{turn}", "complete", report="placeholder2"))

    restore = _install(ScriptLLM({"Eng": eng}))
    try:
        _ceo, mgr, _dev = _team()
        result = await mgr.run("write qa/BUGS.md")
    finally:
        restore()
    assert len(seen) == 1 and "it's all your manager gets" in seen[0], seen
    assert result.report == "placeholder2", result  # (the second goes through)
    assert (
        mgr._placeholder_refusal(
            {"report": "Wrote qa/BUGS.md (13 bugs); checked by QAReviewer."}
        )
        is None
    )
    print("[a_placeholder_report_is_refused_once] OK")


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


def test_chat_is_kept_whole_in_the_log() -> None:
    from taskgenie.event_logger import _FIELD_LIMITS

    assert _FIELD_LIMITS["chat"] >= 20_000 and _FIELD_LIMITS["user_message"] >= 20_000
    print("[chat_is_kept_whole_in_the_log] OK")


async def test_a_slow_command_doesnt_hold_the_tab(tmp_path: Path) -> None:
    from taskgenie.web import hub as hub_module
    from tests.test_web_ui import _FakeManager, _origin, _sign_in, web_client

    with isolated(tmp_path):
        async with web_client(_FakeManager()) as (client, hub, _broker):
            real = hub.handle

            async def handle(conn: Any, msg: dict[str, Any]) -> Any:
                if msg.get("t") == "stop_session":
                    await asyncio.sleep(3)  # a big session's saves
                    return {}
                return await real(conn, msg)

            hub.handle = handle  # type: ignore[method-assign]
            await _sign_in(client)
            ws = await client.ws_connect("/ws", headers={"Origin": _origin(client)})
            await ws.receive_json(timeout=5)
            await ws.send_json({"t": "stop_session", "session_id": "a", "id": 1})
            started = time.monotonic()
            await ws.send_json({"t": "start_session", "task": "x" * 20_001, "id": 2})
            while True:
                reply = await ws.receive_json(timeout=10)
                if reply.get("t") == "ack":
                    break
            assert reply["id"] == 2 and time.monotonic() - started < 2, reply
            assert "limited" in reply["error"], reply
            await ws.close()
            assert hub_module._IN_ORDER
    print("[a_slow_command_doesnt_hold_the_tab] OK")


# -- files ------------------------------------------------------------------------


async def test_files_snippets_and_lists() -> None:
    from taskgenie.context import dump_large_tool_result
    from taskgenie.runner import _read_plain_file
    from taskgenie.terminal import print_workspace

    base = Path(tempfile.mkdtemp())
    # A long non-ASCII snippet: by bytes, it goes by file (E2BIG before).
    agent = SimpleNamespace(
        name="Dev",
        scratch_dir=work.scratch_for("Dev-r5", str(CONFIG.work_dir / "r5" / "scratch")),
        workspace_dir=str(base),
    )
    code = "x = '" + "字" * 50_000 + "'\nprint(len(x))"
    out = await work._exec_code(agent, {"language": "python", "code": code})
    assert "exit_code=0" in out and "50000" in out, out[:300]
    # A long CJK file name: its temp name fits.
    name = "文" * 80 + ".txt"
    (base / name).write_text("a", encoding="utf-8")
    work.replace_safe(base / name, base, b"b")
    assert (base / name).read_text() == "b"
    # A small spill threshold doesn't make 1-byte parts.
    _, parts = dump_large_tool_result(
        "x" * 20_000, str(base / "spill"), 1, "c1", "t", 100
    )
    assert parts is not None and len(parts) <= 20, len(parts or [])
    # A huge README.md isn't read whole.
    (base / "README.md").write_bytes(b"x" * 2048)
    try:
        _read_plain_file(base / "README.md", base, limit=1024)
        raise AssertionError("read past the limit")
    except OSError:
        pass
    # The terminal's list skips node_modules.
    (base / "node_modules" / "x").mkdir(parents=True)
    (base / "node_modules" / "x" / "i.js").write_text("1")
    from rich.console import Console

    console = Console(record=True, width=200, file=io.StringIO())
    print_workspace(console, base)
    listed = console.export_text()
    assert "README.md" in listed and "node_modules" not in listed, listed
    print("[files_snippets_and_lists] OK")


def test_old_scratch_moves_past_odd_files(tmp_path: Path) -> None:
    with isolated(tmp_path):
        session = Session.create("odd files")
        session.save()
        old = session.root_dir / "scratch" / "Dev-1"
        old.mkdir(parents=True)
        (old / "notes.txt").write_text("kept")
        os.mkfifo(old / "pipe")
        (old / "tool").write_text("#!/bin/sh\n")
        os.chmod(old / "tool", 0o755)
        session.move_work_dirs()  # no exception for the pipe
        new = session.work_dir / "scratch" / "Dev-1"
        assert (new / "notes.txt").read_text() == "kept"
        assert os.stat(new / "tool").st_mode & 0o111, "modes kept"
        assert not (new / "pipe").exists()
        session.move_work_dirs()  # again: nothing breaks
    print("[old_scratch_moves_past_odd_files] OK")


# -- stats and settings -----------------------------------------------------------


def test_wall_time_is_time_running() -> None:
    from taskgenie.stats import StatsAccumulator

    acc = StatsAccumulator()
    for ts in (0, 60, 120, 86_400 + 120, 86_400 + 180):
        acc.feed(
            {"kind": "narrate", "agent_id": "a", "ts": 1_700_000_000 + ts, "data": {}}
        )
    assert acc.result().duration_seconds == 180, acc.result().duration_seconds
    print("[wall_time_is_time_running] OK")


def test_settings_say_what_they_mean() -> None:
    from taskgenie.config import _env_bool

    for raw, want in (("on", True), ("Enabled", True), ("off", False), ("", False)):
        os.environ["TG_TEST_FLAG"] = raw
        assert _env_bool("TG_TEST_FLAG", not want) is want, raw
    os.environ["TG_TEST_FLAG"] = "maybe"
    try:
        _env_bool("TG_TEST_FLAG", True)
        raise AssertionError("'maybe' was taken")
    except ValueError:
        pass
    finally:
        del os.environ["TG_TEST_FLAG"]
    print("[settings_say_what_they_mean] OK")


def test_serve_says_143_on_docker_stop(tmp_path: Path) -> None:
    import socket
    import subprocess

    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]

    env = {
        **os.environ,
        "TASKGENIE_DATA_DIR": str(tmp_path / "data"),
        "TASKGENIE_NARRATOR": "false",
    }
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "taskgenie",
            "--serve",
            "--no-browser",
            "--port",
            str(port),
        ],
        env=env,
        cwd=str(Path(__file__).resolve().parent.parent),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    time.sleep(4)
    proc.send_signal(signal.SIGTERM)
    assert proc.wait(60) == 143, proc.returncode
    print("[serve_says_143_on_docker_stop] OK")


async def _async_tests(root: Path) -> None:
    await test_the_reply_limit_the_server_says()
    await test_a_request_that_fails_alone_stops()
    await test_pictures_by_position_and_only_named_limits()
    await test_a_cut_off_summary_isnt_taken()
    await test_a_narration_leaves_the_only_reserved_slot()
    await test_shutdown_stops_every_session_at_once()
    await test_a_slow_command_doesnt_hold_the_tab(root / "tab")
    await test_files_snippets_and_lists()
    await test_a_lead_calling_a_workers_tool_is_told_so()
    await test_the_live_runs_tool_slips()
    await test_a_lead_hears_its_worker_is_waiting_for_it()
    await test_a_placeholder_report_is_refused_once()


def main() -> int:
    root = Path(tempfile.mkdtemp(prefix="tg-round5-"))
    test_resume_after_a_compaction_during_the_turn(root / "resume")
    test_giving_up_raises_a_new_error_each_time()
    asyncio.run(_async_tests(root))
    test_the_view_after_a_reply_and_an_answer()
    test_chat_is_kept_whole_in_the_log()
    test_old_scratch_moves_past_odd_files(root / "odd")
    test_wall_time_is_time_running()
    test_settings_say_what_they_mean()
    test_serve_says_143_on_docker_stop(root / "serve")
    print("All round-five review tests passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
