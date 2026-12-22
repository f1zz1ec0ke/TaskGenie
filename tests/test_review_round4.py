"""Regression tests for the fourth review round (after agents' code moved
to the runner container): the model client, agents' turns and mail, the
web UI, files and exports, the CLI.

Run: python -m tests.test_review_round4
"""

from __future__ import annotations

import asyncio
import io
import os
import struct
import sys
import tempfile
import time
import zipfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from taskgenie import images
from taskgenie.config import CONFIG
from taskgenie.events import Event
from taskgenie.llm import LMStudioClient
from taskgenie.session import Session
from taskgenie.tools import work
from tests.test_review_full1 import _team
from tests.test_review_rt4 import ScriptLLM, _install, reply, tc
from tests.test_view_image import _png, _refusal
from tests.test_web_ui import _FakeManager, isolated

# -- the model client ------------------------------------------------------------


def _ok() -> Any:
    msg = SimpleNamespace(content="ok", tool_calls=None)
    return SimpleNamespace(
        choices=[SimpleNamespace(message=msg, finish_reason="stop")],
        usage=SimpleNamespace(prompt_tokens=1, completion_tokens=1),
    )


def _client(create: Any, models: Any = None) -> LMStudioClient:
    client = LMStudioClient()
    client._make_client = lambda: SimpleNamespace(  # type: ignore[method-assign]
        chat=SimpleNamespace(completions=SimpleNamespace(create=create)),
        models=SimpleNamespace(list=models),
    )
    client._model = "m" if models is None else ""
    return client


def _setting(**values: Any) -> dict[str, Any]:
    saved = {k: getattr(CONFIG, k) for k in values}
    for k, v in values.items():
        object.__setattr__(CONFIG, k, v)
    return saved


def _restore(saved: dict[str, Any]) -> None:
    for k, v in saved.items():
        object.__setattr__(CONFIG, k, v)


async def test_the_reply_fits_the_window() -> None:
    """vLLM refuses prompt + max_tokens past the model's length (as a
    context error): with a 32K window and 32K replies, nothing went."""
    sent: list[dict[str, Any]] = []

    async def create(**kw: Any) -> Any:
        sent.append(kw)
        return _ok()

    saved = _setting(ctx_window_tokens=32768, max_output_tokens=32768, stream=False)
    try:
        client = _client(create)
        await client.chat(
            [{"role": "user", "content": "x" * 30_000}], lane="worker"
        )  # ~10K tokens
        # (A fair estimate of the prompt -- 30,000 characters, ~7,500 tokens;
        # a server that says the real size gets an exact limit: round 5.)
        assert 1024 <= sent[0]["max_tokens"] <= 32768 - 7_000, sent[0]["max_tokens"]
        await client.chat([{"role": "user", "content": "short"}], lane="worker")
        assert sent[1]["max_tokens"] > 30_000, sent[1]["max_tokens"]
    finally:
        _restore(saved)
    print("[the_reply_fits_the_window] OK")


async def test_the_model_is_found_through_an_outage() -> None:
    import httpx
    from openai import APIConnectionError

    calls = {"n": 0}

    async def models() -> Any:
        calls["n"] += 1
        if calls["n"] < 3:
            raise APIConnectionError(request=httpx.Request("GET", "http://x/v1/models"))
        return SimpleNamespace(
            data=[
                SimpleNamespace(id="text-embedding-nomic"),
                SimpleNamespace(id="qwen"),
            ]
        )

    saved = _setting(llm_retry_seconds=30)
    real_sleep = asyncio.sleep
    asyncio.sleep = lambda *_a, **_k: real_sleep(0)  # type: ignore[assignment]
    try:
        client = _client(lambda **_k: _ok(), models)
        assert await client.model_name() == "qwen", "not the embedding model"
        assert calls["n"] == 3
    finally:
        asyncio.sleep = real_sleep  # type: ignore[assignment]
        _restore(saved)
    print("[the_model_is_found_through_an_outage] OK")


async def test_a_model_without_temperature() -> None:
    sent: list[dict[str, Any]] = []

    async def create(**kw: Any) -> Any:
        sent.append(dict(kw))
        if "temperature" in kw:
            raise _refusal(
                400,
                "Unsupported value: 'temperature' does not support 0.1 with this "
                "model. Only the default (1) value is supported.",
            )
        return _ok()

    saved = _setting(stream=False)
    try:
        client = _client(create)
        assert (await client.chat([{"role": "user", "content": "hi"}], lane="worker"))[
            "content"
        ] == "ok"
        await client.chat([{"role": "user", "content": "again"}], lane="worker")
        assert [("temperature" in k) for k in sent] == [True, False, False], sent
    finally:
        _restore(saved)
    print("[a_model_without_temperature] OK")


def _history(*urls: str) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = [{"role": "user", "content": "check the screens"}]
    for i, url in enumerate(urls):
        out += [
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": f"v{i}",
                        "type": "function",
                        "function": {"name": "view_image", "arguments": "{}"},
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": f"v{i}",
                "content": images.ImageReply(f"shot{i}.png", url).content(),
            },
        ]
    return out


def _urls(messages: list[dict[str, Any]]) -> list[str]:
    return images.picture_urls(messages)


async def test_a_server_that_takes_one_picture_per_request() -> None:
    """vLLM's limit_mm_per_prompt: "At most 1 image(s) may be provided in
    one request". The probe passed (one picture), so the newest picture was
    blamed: every new screenshot was left out, the first resent forever."""
    shots = [images.data_url("image/png", _png(10 + i, 10)) for i in range(3)]
    sent: list[list[str]] = []

    async def create(**kw: Any) -> Any:
        urls = _urls(kw["messages"])
        sent.append(urls)
        if len(urls) > 1:
            raise _refusal(400, "At most 1 image(s) may be provided in one request.")
        return _ok()

    saved = _setting(stream=False)
    try:
        client = _client(create)
        await client.chat(_history(shots[0], shots[1]), lane="worker")
        assert sent[-1] == [shots[1]], "the newest went"
        before = len(sent)
        await client.chat(_history(*shots), lane="worker")
        assert sent[before:] == [[shots[2]]], "learned: only the newest, at once"
        assert not client._bad_pictures and "m" not in client.no_pictures
    finally:
        _restore(saved)
    print("[a_server_that_takes_one_picture_per_request] OK")


async def test_the_picture_check_decides_only_when_told() -> None:
    """Any refusal of the check made the model "no pictures" for the life
    of the process; now only one that says images aren't supported."""
    shot = images.data_url("image/png", _png(30, 30))

    async def create(**kw: Any) -> Any:
        if _urls(kw["messages"]):
            raise _refusal(400, "invalid image: could not decode")  # the check too
        return _ok()

    saved = _setting(stream=False)
    try:
        client = _client(create)
        await client.chat(_history(shot), lane="worker")
        assert "m" not in client.no_pictures, "a refusal that says nothing"
    finally:
        _restore(saved)
    import base64

    png = base64.b64decode(images.tiny_png().partition(",")[2])
    assert images.image_info(png).width == 64  # type: ignore[union-attr]
    print("[the_picture_check_decides_only_when_told] OK")


def test_a_gif_is_as_big_as_its_frames() -> None:
    gif = (
        b"GIF89a"
        + struct.pack("<HH", 1, 1)
        + bytes([0, 0, 0])
        + b"\x21\xf9\x04\x00\x00\x00\x00\x00"
        + b"\x2c"
        + struct.pack("<HHHH", 0, 0, 12000, 12000)
        + b"\x00"
        + b"\x02\x02\x4c\x01\x00\x3b"
    )
    info = images.image_info(gif)
    assert info is not None and (info.width, info.height) == (12000, 12000)
    assert images.too_big(info), "a 1x1 screen hid a 12000x12000 frame"
    print("[a_gif_is_as_big_as_its_frames] OK")


# -- agents' turns and mail ------------------------------------------------------------


async def test_ending_a_turn_waits_for_new_mail_and_answers() -> None:
    """Mail that came during an agent's last turn was never read (there
    was no next turn); the "still answering you" warning came once per set
    of agents for the agent's whole life."""

    team: dict[str, Any] = {}

    def dev(turn: int, messages: list) -> Any:
        if turn == 0:
            # Mail arrives while this turn is being generated: its last.
            team["dev"].receive_mail("also add tests", team["mgr"])
            return reply(tc("c1", "complete", report="first"))
        return reply(tc("c2", "complete", report="read it"))

    restore = _install(ScriptLLM({"Dev": dev}))
    try:
        _ceo, mgr, worker = _team()
        team.update(dev=worker, mgr=mgr)
        result = await worker.run("build it")
        assert result.report == "read it", result
        assert any("also add tests" in str(m.get("content")) for m in worker.messages)
        # The warning: again for a new message to the same agent.
        mgr._awaiting[worker.id] = time.time()
        worker._busy = lambda: True  # type: ignore[method-assign]
        assert mgr._unanswered_refusal("complete") is not None
        assert mgr._unanswered_refusal("complete") is None  # once...
        worker._busy = lambda: False  # type: ignore[method-assign]
        assert mgr._unanswered_refusal("complete") is None
        assert worker.id not in mgr._awaiting, "a stopped agent isn't awaited"
        mgr._awaiting[worker.id] = time.time()
        worker._busy = lambda: True  # type: ignore[method-assign]
        assert mgr._unanswered_refusal("complete") is not None, "...per wait"
    finally:
        restore()
    print("[ending_a_turn_waits_for_new_mail_and_answers] OK")


async def test_a_reply_carries_its_follow_ups_and_status() -> None:
    """What an agent suggests while answering (a TOOL REQUEST) went
    nowhere; and saved mid-reply, a finished manager came back
    "interrupted" and its finished work was assigned again."""
    team: dict[str, Any] = {}
    seen: list[str] = []

    def eng(turn: int, messages: list) -> Any:
        seen.append(team["mgr"].to_dict()["status"])  # a save, mid-reply
        return reply(
            tc(
                "f",
                "suggest_follow_up",
                what_is_needed="TOOL REQUEST: ffmpeg",
                rationale="video",
                who_should_do_it="operator",
            ),
            tc("c", "complete", report="here's the status"),
        )

    restore = _install(ScriptLLM({"Eng": eng}))
    try:
        ceo, mgr, _dev = _team()
        team["mgr"] = mgr
        mgr._set_status("done")
        got: list[str] = []
        ceo.receive_mail = lambda text, sender, reply=False: got.append(text) or ""  # type: ignore[method-assign]
        mgr._start_reply_run({"text": "status?", "seq": 1, "from_id": ceo.id})
        for _ in range(100):
            await asyncio.sleep(0.02)
            if got:
                break
        assert got and "TOOL REQUEST: ffmpeg" in got[0], got
        assert seen == ["done"], seen  # saved as the status it goes back to
        assert mgr.status == "done"
    finally:
        restore()
    print("[a_reply_carries_its_follow_ups_and_status] OK")


def test_a_fired_agent_isnt_rehired() -> None:
    restore = _install(ScriptLLM({}))
    try:
        _ceo, mgr, dev = _team()
        dev._set_status("fired")
        assert "was fired" in mgr._tool_rehire(dev.id, "new charter")
    finally:
        restore()
    print("[a_fired_agent_isnt_rehired] OK")


async def test_waiting_for_nothing_counts_as_a_turn() -> None:
    def dev(turn: int, messages: list) -> Any:
        return reply(tc(f"w{turn}", "wait_for_messages", seconds=1))

    saved = _setting(max_turns_per_agent=3)
    restore = _install(ScriptLLM({"Dev": dev}))
    try:
        _ceo, _mgr, worker = _team()
        started = time.monotonic()
        result = await asyncio.wait_for(worker.run("poll"), 30)
        assert result.kind == "exhausted" and "turn limit" in result.error, result
        assert time.monotonic() - started < 15
    finally:
        restore()
        _restore(saved)
    print("[waiting_for_nothing_counts_as_a_turn] OK")


def test_resume_finds_the_turn_where_it_was(tmp_path: Path) -> None:
    from taskgenie.runner import plan_resume

    with isolated(tmp_path):
        session = Session.create("yes twice")
        session.data.ceo_id = "ceo"
        session.data.status = "running"
        session.data.pending_turn = "yes"
        session.data.pending_turn_at = 4
        session.data.agents = {
            "ceo": {
                "id": "ceo",
                "name": "CEO",
                "status": "working",
                "messages": [
                    {"role": "system", "content": "CEO of TaskGenie"},
                    {"role": "user", "content": "build it"},
                    {"role": "assistant", "content": "ok?"},
                    {"role": "user", "content": "yes"},  # the first yes
                ],
            }
        }
        assert plan_resume(session).kind == "replay", "the second yes was lost"
    print("[resume_finds_the_turn_where_it_was] OK")


async def test_the_archivist_is_counted() -> None:
    from taskgenie import agent as agent_module

    async def fake_compact(name: str, messages: list, **kw: Any) -> list:
        kw["outcome"]["archivist_calls"] = [
            {"usage": {"prompt_tokens": 50_000, "completion_tokens": 900}}
        ]
        kw["outcome"]["by"] = "archivist"
        return messages[:2]

    restore = _install(ScriptLLM({}))
    saved = agent_module.compact_messages
    agent_module.compact_messages = fake_compact  # type: ignore[assignment]
    try:
        _ceo, _mgr, dev = _team()
        dev.messages += [{"role": "user", "content": "x" * 100} for _ in range(20)]
        await dev._maybe_compact(force=True)
        assert dev.prompt_tokens >= 50_000 and dev.completion_tokens >= 900, (
            dev.prompt_tokens,
            dev.completion_tokens,
        )
    finally:
        agent_module.compact_messages = saved  # type: ignore[assignment]
        restore()
    print("[the_archivist_is_counted] OK")


# -- the web UI ---------------------------------------------------------------------------


def test_live_pieces_after_the_snapshot() -> None:
    from taskgenie.web.hub import after_snapshot, coalesce_deltas

    pieces = [
        {"type": "content", "text": c, "seq": i} for i, c in enumerate("abcdef", 1)
    ]
    fresh, floor = after_snapshot(pieces[2:], 3)  # the snapshot held "abc"
    merged = coalesce_deltas(fresh)
    assert merged == [{"type": "content", "text": "def", "seq": 6}], merged
    begin = [{"type": "begin"}, {"type": "content", "text": "x", "seq": 1}]
    fresh, floor = after_snapshot(begin, 6)
    assert len(fresh) == 2 and floor == 0, "a new generation starts again"
    print("[live_pieces_after_the_snapshot] OK")


def test_reports_are_rendered_once() -> None:
    from taskgenie.artifacts import REPORT_HTML_VERSION, render_report
    from taskgenie.viewmodel import ViewModel

    html, excerpt = render_report("**done**")
    vm = ViewModel("s")
    vm.apply(
        Event(
            "report",
            "ceo",
            "CEO",
            session_id="s",
            data={
                "report": "**done**",
                "report_html": html,
                "excerpt_html": excerpt,
                "html_v": REPORT_HTML_VERSION,
            },
        )
    )
    assert vm.report["report_html"] == html
    old = ViewModel("s")
    old.apply(
        Event(
            "report",
            "ceo",
            "CEO",
            session_id="s",
            data={"report": "**done**", "report_html": "<img src=x onerror=alert(1)>"},
        )
    )
    assert "onerror" not in old.report["report_html"], "an old log's HTML isn't trusted"
    print("[reports_are_rendered_once] OK")


def test_a_resume_keeps_a_blocked_agents_progress() -> None:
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
    activity = (
        len(vm.agents["w"].activity) if hasattr(vm.agents["w"], "activity") else None
    )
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
    if activity is not None:
        assert len(vm.agents["w"].activity) == activity
    print("[a_resume_keeps_a_blocked_agents_progress] OK")


async def test_pairing_and_downloads(tmp_path: Path) -> None:
    from tests.test_web_ui import _sign_in, web_client

    with isolated(tmp_path):
        saved = _setting(public_url="http://100.64.1.2:8765")
        try:
            async with web_client(_FakeManager()) as (client, _hub, _broker):
                await _sign_in(client)
                data = await (await client.get("/api/pair")).json()
                assert data["lan"] and data["urls"][0].startswith(
                    "http://100.64.1.2:8765/?token="
                )
        finally:
            _restore(saved)
    print("[pairing_and_downloads] OK")


# -- files and exports ---------------------------------------------------------------------


def test_exports_and_listings() -> None:
    from taskgenie.web.server import _list_files

    base = Path(tempfile.mkdtemp()) / "proj"
    (base / "src").mkdir(parents=True)
    (base / "src" / "app.py").write_text("print(1)")
    (base / "node_modules" / "left-pad").mkdir(parents=True)
    (base / "node_modules" / "left-pad" / "index.js").write_text("x")
    (base / "future.bin").write_text("from 2200")
    os.utime(base / "future.bin", (7258118400, 7258118400))
    os.link(base / "src" / "app.py", base / "hard.py")
    out = io.BytesIO()
    work.zip_workspace(base, 10**8, out)
    with zipfile.ZipFile(out) as zf:
        names = zf.namelist()
        note = zf.read(f"proj/{work.SKIPPED_NOTE}").decode()
    assert "proj/future.bin" in names, "a file dated 2200 broke the export"
    assert not any("node_modules" in n for n in names[:-1]) and "node_modules/" in note
    # (Both names of a hardlinked file have two links: both left out, said.)
    assert "hard.py" in note and "src/app.py" in note, note
    files, _truncated, skipped = _list_files(base)
    paths = {f["path"]: f for f in files}
    assert "src/app.py" in paths and not any(
        p.startswith("node_modules") for p in paths
    )
    assert skipped == ["node_modules/"] and paths["hard.py"]["hardlink"], (
        skipped,
        paths,
    )
    print("[exports_and_listings] OK")


def test_edits_capped_crlf_and_one_lock_per_file() -> None:
    base = Path(tempfile.mkdtemp())
    (base / "win.txt").write_bytes(b"line one\r\nline two\r\nline three\r\n")
    msg = work._edit_once(
        base,
        {
            "path": "win.txt",
            "old_text": "line one\nline two",
            "new_text": "first\nsecond",
        },
        area="workspace",
        shown="win.txt",
        missing="",
        stale="",
    )
    assert msg.startswith("edited"), msg
    assert (base / "win.txt").read_bytes() == b"first\r\nsecond\r\nline three\r\n"
    (base / "big.txt").write_bytes(b"x" * (work.READ_MAX_BYTES + 1))
    msg = work._edit_once(
        base,
        {"path": "big.txt", "old_text": "x", "new_text": "y"},
        area="workspace",
        shown="big.txt",
        missing="",
        stale="",
    )
    assert "too large" in msg, msg
    keys = []
    saved = work._FILE_LOCKS

    class Spy:
        def __init__(self, i: int) -> None:
            self.i = i

        def __enter__(self) -> None:
            keys.append(self.i)

        def __exit__(self, *_a: object) -> None:
            return None

    work._FILE_LOCKS = [Spy(i) for i in range(len(saved))]  # type: ignore[assignment]
    try:
        agent = SimpleNamespace(workspace_dir=str(base))
        for name in ("App.py", "app.py"):
            work._under_file_lock(lambda _a, _b: "", agent, {}, name)
    finally:
        work._FILE_LOCKS = saved
    assert keys[0] == keys[1], "App.py and app.py: one file on a Windows disk"
    print("[edits_capped_crlf_and_one_lock_per_file] OK")


def test_mcp_tool_names_any_api_takes() -> None:
    from taskgenie.mcp_client import _tool_name

    assert _tool_name("files.read") == "files_read"
    assert _tool_name("my server__do it") == "my_server__do_it"
    long = _tool_name("x" * 100)
    assert len(long) == 64 and long != _tool_name("x" * 99)
    print("[mcp_tool_names_any_api_takes] OK")


# -- the CLI and the bus ------------------------------------------------------------------


def test_the_cli_takes_brackets(tmp_path: Path) -> None:
    from taskgenie.__main__ import _delete_session, _list_sessions, _show_tree

    with isolated(tmp_path):
        session = Session.create("tree")
        session.save()
        assert _list_sessions(filter_text="[/]") == 0
        assert _delete_session("a[/b]", force=True) == 1
        assert _show_tree(session.session_id) in (0, 1)
    print("[the_cli_takes_brackets] OK")


async def test_a_dropped_event_doesnt_stall_the_log() -> None:
    from taskgenie.events import _BoundedSubscription

    sub = _BoundedSubscription(2, asyncio.get_running_loop())
    for i in range(5):
        sub.put(Event("narrate", "a", "A", data={"i": i}))
    while not sub.queue.empty():
        sub.queue.get_nowait()
        sub.queue.task_done()
    await asyncio.wait_for(sub.queue.join(), 1)  # waited its full timeout before
    print("[a_dropped_event_doesnt_stall_the_log] OK")


async def _async_tests(root: Path) -> None:
    await test_the_reply_fits_the_window()
    await test_the_model_is_found_through_an_outage()
    await test_a_model_without_temperature()
    await test_a_server_that_takes_one_picture_per_request()
    await test_the_picture_check_decides_only_when_told()
    await test_ending_a_turn_waits_for_new_mail_and_answers()
    await test_a_reply_carries_its_follow_ups_and_status()
    await test_waiting_for_nothing_counts_as_a_turn()
    await test_the_archivist_is_counted()
    await test_pairing_and_downloads(root / "pair")
    await test_a_dropped_event_doesnt_stall_the_log()


def main() -> int:
    root = Path(tempfile.mkdtemp(prefix="tg-round4-"))
    asyncio.run(_async_tests(root))
    test_a_gif_is_as_big_as_its_frames()
    test_a_fired_agent_isnt_rehired()
    test_resume_finds_the_turn_where_it_was(root / "resume")
    test_live_pieces_after_the_snapshot()
    test_reports_are_rendered_once()
    test_a_resume_keeps_a_blocked_agents_progress()
    test_exports_and_listings()
    test_edits_capped_crlf_and_one_lock_per_file()
    test_mcp_tool_names_any_api_takes()
    test_the_cli_takes_brackets(root / "cli")
    print("All round-four review tests passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
