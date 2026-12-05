"""Regression tests for the second full-codebase review (at 7dc0143).

Standalone: `python -m tests.test_review_full2`. No real model is used.
"""

from __future__ import annotations

import asyncio
import io
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from aiohttp.test_utils import TestClient, TestServer
from rich.console import Console

from taskgenie import agent as agent_module
from taskgenie.agent import Agent
from taskgenie.config import CONFIG
from taskgenie.context import tool_output_limit_bytes
from taskgenie.events import Event
from taskgenie.interaction import Prompt, PromptBroker
from taskgenie.llm import is_context_length_error
from taskgenie.runner import RunOptions, SessionManager, SessionRunner, plan_resume
from taskgenie.session import Session
from taskgenie.terminal import EventPrinter, print_prompt
from taskgenie.tools import work
from taskgenie.viewmodel import ViewModel
from taskgenie.web.hub import CommandError, Connection, WebHub
from taskgenie.web.security import parse_networks
from taskgenie.web.server import WebApp, _list_files, _zip_dir
from tests.helpers import ThreadEvent, quiet_console
from tests.test_review_full1 import _team
from tests.test_review_rt4 import ScriptLLM, _install, reply, tc
from tests.test_sessions import _wait_for
from tests.test_web_ui import TOKEN, _FakeManager, _sign_in, isolated

ESC = "\x1b"


# -- leads read what was too big to inline -----------------------------------------------


async def test_leads_can_read_their_saved_output() -> None:
    restore = _install(ScriptLLM({}))
    try:
        ceo, mgr, _dev = _team()
        for lead in (ceo, mgr):
            assert "read_file" in {t["function"]["name"] for t in lead.tools}
            Path(lead.scratch_dir, "tool-t1-await_results-x-1.log").write_text(
                "part one", encoding="utf-8"
            )
            out = await lead._execute_tool(
                "read_file", {"path": "tool-t1-await_results-x-1.log"}
            )
            assert out == "part one", out
    finally:
        restore()
    print("[leads_can_read_their_saved_output] OK")


def test_check_status_stays_small_for_a_big_org() -> None:
    restore = _install(ScriptLLM({}))
    try:
        ceo = Agent(name="CEO", role_type="ceo", system_prompt="CEO of TaskGenie")
        for d in range(10):
            mgr = Agent(
                name=f"Dept{d}",
                role_type="manager",
                system_prompt="m",
                parent=ceo,
                depth=1,
            )
            ceo.children.append(mgr)
            for w in range(30):
                dev = Agent(
                    name=f"Dept{d}W{w}",
                    role_type="worker",
                    system_prompt="w",
                    parent=mgr,
                    depth=2,
                )
                dev.current_task = "Write part of the thing " * 4
                dev.last_said = "Working on it, details follow " * 3
                mgr.children.append(dev)
        out = ceo._tool_check_status()
        assert len(out) < 30_000, len(out)
        assert "310 in scope" in out and "Showing 1 level(s) instead of 2" in out, out[
            :300
        ]
        assert "team: 30 idle" in out
        deep = ceo._tool_check_status(agent_ids=[ceo.children[0].id])
        assert "Dept0W29" in deep, "asking for one team shows its members"
    finally:
        restore()
    print("[check_status_stays_small_for_a_big_org] OK")


# -- saved during a turn, and a crashed turn resumes with its message -------------------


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
                tc("h", "hire", name="Builder", role_type="worker", role_prompt="b")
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
            await _wait_for(lambda: llm.turns.get("W", 0) >= 1)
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


# -- tools, arguments, reports -------------------------------------------------------------


def test_every_stored_call_has_object_arguments() -> None:
    w = Agent.__new__(Agent)
    calls = [
        {"id": "a", "name": "x", "arguments": '{"path": "a"}'},
        {"id": "b", "name": "x", "arguments": '{"path": '},
        {"id": "c", "name": "x", "arguments": "[1]"},
        {"id": "d", "name": "x", "arguments": ""},
    ]
    msg = Agent._build_assistant_message(w, "", calls)
    assert [c["function"]["arguments"] for c in msg["tool_calls"]] == [
        '{"path": "a"}',
        "{}",
        "{}",
        "{}",
    ]
    print("[every_stored_call_has_object_arguments] OK")


async def test_a_report_that_isnt_a_string_is_kept_as_text() -> None:
    restore = _install(
        ScriptLLM(
            {
                "CEO": lambda n, m: reply(
                    tc("c", "complete", report={"summary": "ok", "files": ["a.py"]})
                )
            }
        )
    )
    try:
        ceo, _mgr, _dev = _team()
        result = await ceo.run("go")
        assert isinstance(result.report, str) and '"summary": "ok"' in result.report
    finally:
        restore()
    print("[a_report_that_isnt_a_string_is_kept_as_text] OK")


async def test_the_ceo_finishing_stops_its_whole_team() -> None:
    def eng(n: int, messages: list) -> dict[str, Any]:
        return reply(tc("b", "report_blocker", reason="need creds", needs="a key"))

    restore = _install(ScriptLLM({"Eng": eng}))
    try:
        ceo, mgr, dev = _team()
        stuck = asyncio.ensure_future(asyncio.sleep(3600))
        mgr.task_assignments["h"] = (
            stuck  # a worker left running under a blocked manager
        )
        mgr.task_targets["h"] = dev.id
        await ceo._drain_pending_assignments()
        await asyncio.sleep(0)
        assert stuck.cancelled(), "the blocked manager's team outlived the CEO"
    finally:
        restore()
    print("[the_ceo_finishing_stops_its_whole_team] OK")


def test_hiring_at_the_depth_limit() -> None:
    restore = _install(ScriptLLM({}))
    saved = CONFIG.max_depth
    object.__setattr__(CONFIG, "max_depth", 2)
    try:
        _ceo, mgr, _dev = _team()  # mgr at depth 1: its hires land on the last level
        assert "agent_id" in mgr._tool_hire(
            name="Tester", role_type="worker", role_prompt="t"
        )
        refused = mgr._tool_hire(name="Lead", role_type="manager", role_prompt="m")
        assert "Hire a worker instead" in refused["error"], refused
    finally:
        object.__setattr__(CONFIG, "max_depth", saved)
        restore()
    print("[hiring_at_the_depth_limit] OK")


def test_models_get_clean_tool_schemas() -> None:
    restore = _install(ScriptLLM({}))
    try:
        ceo, _mgr, dev = _team()
        for agent in (ceo, dev):
            for t in agent.tools:
                assert set(t["function"]) <= {"name", "description", "parameters"}, t[
                    "function"
                ].keys()
    finally:
        restore()
    print("[models_get_clean_tool_schemas] OK")


# -- context limits and overflow wording -------------------------------------------------


def test_tool_output_limit_follows_the_window() -> None:
    saved = CONFIG.ctx_window_tokens
    try:
        for window, expected in (
            (8000, 8192),
            (64_000, 48_000),
            (1_000_000, CONFIG.dump_tool_output_above_bytes),
        ):
            object.__setattr__(CONFIG, "ctx_window_tokens", window)
            assert tool_output_limit_bytes() == min(
                expected, CONFIG.dump_tool_output_above_bytes
            ), window
    finally:
        object.__setattr__(CONFIG, "ctx_window_tokens", saved)
    print("[tool_output_limit_follows_the_window] OK")


def test_overflow_errors_from_every_server_are_recognised() -> None:
    class E(Exception):
        def __init__(self, msg: str, body: dict | None = None) -> None:
            super().__init__(msg)
            self.body = body

    for e in (
        E("the request exceeds the available context size, try increasing it"),
        E(
            "bad request",
            {"error": {"type": "exceed_context_size_error", "message": "x"}},
        ),
        E(
            "The number of tokens to keep from the initial prompt is greater than the context length"
        ),
        E("This model's maximum context length is 4096 tokens"),
    ):
        assert is_context_length_error(e), str(e)
    assert not is_context_length_error(E("context length cache hit 0%"))
    print("[overflow_errors_from_every_server_are_recognised] OK")


# -- the terminal ---------------------------------------------------------------------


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


# -- exec on Windows -----------------------------------------------------------------------


def _alive(pid: int) -> bool:
    import ctypes

    k32 = ctypes.WinDLL("kernel32")
    k32.OpenProcess.restype = ctypes.c_void_p
    handle = k32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
    if not handle:
        return False
    code = ctypes.c_ulong()
    k32.GetExitCodeProcess(ctypes.c_void_p(handle), ctypes.byref(code))
    k32.CloseHandle(ctypes.c_void_p(handle))
    return code.value == 259  # STILL_ACTIVE


async def test_windows_exec_times_out_and_works() -> None:
    if os.name != "nt":
        print("[windows_exec_times_out_and_works] skipped (not Windows)")
        return
    restore = _install(ScriptLLM({}))
    saved = CONFIG.exec_timeout_seconds
    object.__setattr__(CONFIG, "exec_timeout_seconds", 2)
    try:
        _ceo, _mgr, dev = _team()
        code = (
            "import os, subprocess, sys, time\n"
            "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
            "open('child.pid', 'w').write(str(child.pid))\n"
            "time.sleep(60)\n"
        )
        started = time.monotonic()
        out = await work._exec_code(dev, {"language": "python", "code": code})
        assert "TIMEOUT" in out and time.monotonic() - started < 10, out
        pid = int(Path(dev.scratch_dir, "child.pid").read_text())
        await asyncio.sleep(0.5)
        assert not _alive(pid), "the snippet's child outlived the timeout"
        # The environment Windows programs need: asyncio, sockets.
        out = await work._exec_code(
            dev,
            {"language": "python", "code": "import asyncio, socket; print('net ok')"},
        )
        assert "exit_code=0" in out and "net ok" in out, out
    finally:
        object.__setattr__(CONFIG, "exec_timeout_seconds", saved)
        restore()
    print("[windows_exec_times_out_and_works] OK")


def test_links_arent_followed_out_of_the_workspace() -> None:
    base = Path(tempfile.mkdtemp(prefix="tg-ws-"))
    outside = Path(tempfile.mkdtemp(prefix="tg-outside-"))
    (outside / "secret.txt").write_text("secret", encoding="utf-8")
    (base / "real.txt").write_text("mine", encoding="utf-8")
    link = base / "linked"
    if os.name == "nt":
        made = subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(link), str(outside)],
            capture_output=True,
            check=False,
        )
        if made.returncode != 0:
            print(
                "[links_arent_followed_out_of_the_workspace] skipped (can't make a junction)"
            )
            return
    else:
        link.symlink_to(outside, target_is_directory=True)
    try:
        names = [p.name for p in work.walk_files(base)]
        assert names == ["real.txt"], names
        files, _ = _list_files(base)
        assert [f["path"] for f in files] == ["real.txt"], files
        import zipfile

        archive = _zip_dir(base)  # a file (streamed, then deleted)
        try:
            with zipfile.ZipFile(archive) as zf:
                zipped = zf.namelist()
        finally:
            archive.unlink()
        assert all("secret" not in n for n in zipped), zipped
    finally:
        if os.name == "nt":
            os.rmdir(link)  # removes the junction, not its target
        else:
            link.unlink()
    print("[links_arent_followed_out_of_the_workspace] OK")


# -- web: the session a message is for, what the tab watches, headers --------------------


async def test_a_message_for_another_session_is_refused(tmp_path: Path) -> None:
    with isolated(tmp_path):
        manager = _FakeManager()
        hub = WebHub(manager, PromptBroker(), mode="serve", server_info={})
        conn = Connection(None)  # type: ignore[arg-type]
        conn.session_id = "s-other"  # the tab just followed a new session
        try:
            await hub._chat_send(conn, {"text": "for the old one", "session_id": None})
            raise AssertionError("sent to the wrong session")
        except CommandError as e:
            assert "switched" in str(e)
        try:
            await hub.handle(
                conn, {"t": "command", "name": "reset", "session_id": "s-old"}
            )
            raise AssertionError("ran in the wrong session")
        except CommandError as e:
            assert "switched" in str(e)
        snap = hub._snapshot_for(conn, {"t": "snapshot"})
        assert snap["pinned"] is False and snap["watching"] is None
    print("[a_message_for_another_session_is_refused] OK")


async def test_pages_only_connect_back_to_their_server(tmp_path: Path) -> None:
    with isolated(tmp_path):
        manager = _FakeManager()
        hub = WebHub(manager, PromptBroker(), mode="serve", server_info={})
        app = WebApp(hub, token=TOKEN, networks=parse_networks("private"), tls=False)
        client = TestClient(TestServer(app.app))
        await client.start_server()
        try:
            await _sign_in(client)
            r = await client.get("/")
            csp = r.headers["Content-Security-Policy"]
            host = f"{client.host}:{client.port}"
            assert f"connect-src 'self' ws://{host} wss://{host}" in csp, csp
            assert "ws: wss:" not in csp
        finally:
            await client.close()
    print("[pages_only_connect_back_to_their_server] OK")


def test_harness_notices_arent_the_users_words() -> None:
    restore = _install(ScriptLLM({}))
    try:
        ceo, mgr, _dev = _team()
        mgr.fire_by_user("not needed")
        runner = SessionRunner.__new__(SessionRunner)
        runner.ceo = ceo
        assert runner._take_parked_messages() is None, (
            "a fire notice became a follow-up"
        )
        assert ceo.inbox and ceo.inbox[0].get("notice")
        vm = ViewModel("s")
        vm.apply(Event("spawn", ceo.id, "CEO", data={"role_type": "ceo", "depth": 0}))
        vm.apply(
            Event(
                "user_message",
                ceo.id,
                "CEO",
                data={"text": "I fired Eng", "delivered": False, "notice": True},
            )
        )
        assert vm.chat[-1]["kind"] == "system" and "Told CEO" in vm.chat[-1]["text"]
    finally:
        restore()
    print("[harness_notices_arent_the_users_words] OK")


def test_the_report_page_loads_nothing_remote() -> None:
    from taskgenie.artifacts import _wrap_html

    page = _wrap_html("t", "<p><img src='https://evil.example/x.png'></p>", {})
    assert (
        "Content-Security-Policy" in page
        and "default-src 'none'" in page
        and "img-src data:" in page
    )
    print("[the_report_page_loads_nothing_remote] OK")


async def _async_tests(root: Path) -> None:
    await test_leads_can_read_their_saved_output()
    (root / "autosave").mkdir()
    await test_a_session_is_saved_while_its_turn_runs(root / "autosave")
    await test_a_report_that_isnt_a_string_is_kept_as_text()
    await test_the_ceo_finishing_stops_its_whole_team()
    await test_windows_exec_times_out_and_works()
    for name in ("route", "csp"):
        (root / name).mkdir()
    await test_a_message_for_another_session_is_refused(root / "route")
    await test_pages_only_connect_back_to_their_server(root / "csp")


def main() -> int:
    root = Path(tempfile.mkdtemp(prefix="tg-full2-"))
    asyncio.run(_async_tests(root))
    test_check_status_stays_small_for_a_big_org()
    test_every_stored_call_has_object_arguments()
    test_hiring_at_the_depth_limit()
    test_models_get_clean_tool_schemas()
    test_tool_output_limit_follows_the_window()
    test_overflow_errors_from_every_server_are_recognised()
    test_agent_text_cant_send_terminal_escapes()
    test_links_arent_followed_out_of_the_workspace()
    test_harness_notices_arent_the_users_words()
    test_the_report_page_loads_nothing_remote()
    print("\nAll second-review regression tests passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
