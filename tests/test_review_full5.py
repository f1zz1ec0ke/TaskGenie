"""Regression tests for the fifth full-codebase review (at 707f44e).

Standalone: `python -m tests.test_review_full5`. No real model is used.
"""

from __future__ import annotations

import asyncio
import json
import sys
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any

from aiohttp import web
from aiohttp.test_utils import TestServer

from taskgenie import agent as agent_module
from taskgenie import archivist as archivist_module
from taskgenie.archivist import CompactionTransientFailure
from taskgenie.config import CONFIG
from taskgenie.events import SESSION_ID
from taskgenie.interaction import PromptBroker
from taskgenie.llm import LMStudioClient
from taskgenie.mcp_client import MCPClient
from taskgenie.result import RunResult
from taskgenie.runner import REPORT_FILE, cancel_tree_tasks, write_project_readme
from taskgenie.session import Session
from taskgenie.tools import work
from taskgenie.web.hub import Connection, WebHub
from tests.test_review_full1 import _team
from tests.test_review_rt4 import ScriptLLM, _install, reply, tc
from tests.test_web_ui import _FakeManager, isolated

# -- a model server outage is ridden out, one probe at a time ---------------------------


async def test_an_outage_is_ridden_out(tmp_path: Path) -> None:
    state = {
        "down_until": time.monotonic() + 5.0,  # long enough for a probe in it
        "in_flight": 0,
        "peak_down": 0,
        "calls": 0,
    }

    clients: list[LMStudioClient] = []

    async def completions(request: web.Request) -> web.Response:
        state["calls"] += 1
        if time.monotonic() < state["down_until"]:
            # Once the client knows it's down, only its probe comes in (the
            # first burst, sent while it looked healthy, may overlap).
            known_down = bool(clients) and clients[0].endpoint.down_since is not None
            state["in_flight"] += 1
            if known_down:
                state["peak_down"] = max(state["peak_down"], state["in_flight"])
            await asyncio.sleep(0.05)
            state["in_flight"] -= 1
            return web.json_response(
                {"error": {"message": "loading model"}}, status=503
            )
        return web.json_response(
            {
                "id": "x",
                "object": "chat.completion",
                "created": 0,
                "model": "m",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": "ok"},
                    }
                ],
                "usage": {
                    "prompt_tokens": 1,
                    "completion_tokens": 1,
                    "total_tokens": 2,
                },
            }
        )

    app = web.Application()
    app.router.add_post("/v1/chat/completions", completions)
    server = TestServer(app)
    await server.start_server()
    try:
        url = f"http://{server.host}:{server.port}/v1"
        with isolated(
            tmp_path,
            base_url=url,
            api_key="x",
            model="m",
            stream=False,
            llm_retry_seconds=30.0,
        ):
            client = LMStudioClient()
            clients.append(client)
            results = await asyncio.gather(
                *(
                    client.chat(
                        [{"role": "user", "content": str(i)}],
                        agent_id=f"a{i}",
                        lane="worker",
                    )
                    for i in range(6)
                )
            )
            assert all(r["content"] == "ok" for r in results)
            assert state["peak_down"] == 1, (
                f"{state['peak_down']} requests at once while down"
            )
            assert (
                client.endpoint.down_since is None and client.scheduler.outage is None
            )
            # Past the retry budget it does fail.
            state["down_until"] = time.monotonic() + 60
            object.__setattr__(CONFIG, "llm_retry_seconds", 1.0)
            started = time.monotonic()
            try:
                await client.chat([{"role": "user", "content": "x"}], lane="worker")
                raise AssertionError("an endless outage must fail eventually")
            except Exception as e:  # noqa: BLE001 -- any transient error type
                assert "loading model" in str(e) or isinstance(e, TimeoutError), e
            assert time.monotonic() - started < 10
    finally:
        await server.close()
    print("[an_outage_is_ridden_out] OK")


# -- the report never replaces the team's README -----------------------------------------


def test_the_report_keeps_off_the_teams_readme(tmp_path: Path) -> None:
    with isolated(tmp_path):
        session = Session.create("readme")
        readme = session.project_dir / "README.md"
        path, digest = write_project_readme(session, "first report")
        assert path == readme and digest
        session.data.readme_digest = digest
        # Ours and unchanged: the next report replaces it.
        path, digest = write_project_readme(session, "second report")
        assert path == readme and "second report" in readme.read_text(encoding="utf-8")
        session.data.readme_digest = digest
        # A worker rewrote it: theirs stays, the report goes beside it.
        readme.write_text("# mytool\n\npip install mytool\n", encoding="utf-8")
        path, digest = write_project_readme(session, "third report")
        assert path.name == REPORT_FILE and digest is None
        assert readme.read_text(encoding="utf-8").startswith("# mytool")
        assert "third report" in path.read_text(encoding="utf-8")
    print("[the_report_keeps_off_the_teams_readme] OK")


# -- the CEO waits for an answer before standing by -------------------------------------


async def test_stand_by_waits_for_the_answer() -> None:
    ids: dict[str, str] = {}

    async def eng_answers() -> dict[str, Any]:
        await asyncio.sleep(0.3)
        return reply(
            tc("e1", "complete", report="Eng: API done, 2 of 3 endpoints tested.")
        )

    def ceo(n: int, messages: list) -> dict[str, Any]:
        if n == 0:
            return reply(
                tc("c1", "message", to=ids["mgr"], text="How's it going?"),
                tc("c2", "stand_by", note="asked Eng"),
            )
        if n == 1:
            assert "still working on an answer" in str(messages[-1]["content"]), (
                messages[-1]
            )
            return reply(tc("c3", "wait_for_messages", seconds=10))
        heard = [
            str(m["content"]) for m in messages if "Reply from" in str(m.get("content"))
        ]
        return reply(tc("c4", "reply_to_user", text=heard[-1]), tc("c5", "stand_by"))

    restore = _install(ScriptLLM({"CEO": ceo, "Eng": lambda n, m: eng_answers()}))
    try:
        boss, mgr, _dev = _team()
        ids["mgr"] = mgr.id
        mgr.status = "done"
        result = await boss.run("USER FOLLOW-UP: how is Eng doing?")
        assert result.kind == "standby"
        relayed = [
            tc_["function"]["arguments"]
            for m in boss.messages
            for tc_ in m.get("tool_calls") or []
            if tc_["function"]["name"] == "reply_to_user"
        ]
        assert relayed and "endpoints tested" in relayed[-1], relayed
    finally:
        restore()
    print("[stand_by_waits_for_the_answer] OK")


async def test_a_reply_cancelled_before_it_starts_still_answers() -> None:
    restore = _install(
        ScriptLLM({"Eng": lambda n, m: reply(tc("e", "complete", report="x"))})
    )
    try:
        boss, mgr, _dev = _team()
        mgr.status = "done"
        await boss._tool_message(mgr.id, "status?")
        for t in list(mgr.side_tasks):
            t.cancel()  # before its first step (a fire in the same batch)
        await asyncio.sleep(0.05)
        assert any("stopped before answering" in m["text"] for m in boss.inbox), (
            boss.inbox
        )
        await cancel_tree_tasks(boss.org)
    finally:
        restore()
    print("[a_reply_cancelled_before_it_starts_still_answers] OK")


def test_messages_have_a_size_limit() -> None:
    restore = _install(ScriptLLM({}))
    try:
        boss, mgr, _dev = _team()
        out = asyncio.run(
            boss._tool_message(mgr.id, "x" * (agent_module.MAX_MESSAGE_CHARS + 1))
        )
        assert out.startswith("[error]") and "workspace file" in out
    finally:
        restore()
    print("[messages_have_a_size_limit] OK")


# -- compaction failures back off -----------------------------------------------------------


async def test_failed_compactions_back_off() -> None:
    attempts = {"n": 0}

    async def failing(*_a: Any, **_k: Any) -> Any:
        attempts["n"] += 1
        raise CompactionTransientFailure("the model won't summarise")

    restore = _install(ScriptLLM({}))
    saved = agent_module.compact_messages, agent_module.should_compact
    agent_module.compact_messages = failing
    agent_module.should_compact = lambda *_a, **_k: True
    try:
        _boss, _mgr, dev = _team()
        for i in range(60):
            dev.messages.append({"role": "user", "content": f"turn {i}"})
            await dev._maybe_compact()
        assert attempts["n"] <= 5, attempts  # was every 4 messages: 15
        assert dev.compaction_stats["failed"] == attempts["n"]
        await dev._maybe_compact(force=True)  # an overflow still compacts
        assert attempts["n"] >= 2
    finally:
        agent_module.compact_messages, agent_module.should_compact = saved
        restore()
    print("[failed_compactions_back_off] OK")


def test_the_archivist_streams() -> None:
    import inspect

    assert "on_delta=_discard" in inspect.getsource(
        archivist_module._summary_by_archivist
    )
    print("[the_archivist_streams] OK")


# -- mcp.json is UTF-8 ---------------------------------------------------------------------------


async def test_mcp_json_is_read_as_utf8(tmp_path: Path) -> None:
    path = tmp_path / "mcp.json"
    path.write_text(
        json.dumps(
            {"mcpServers": {"_note": {"env": {"ROOT": "C:/Users/José", "x": "č"}}}},
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    seen: list[dict[str, Any]] = []
    original = MCPClient._connect_all

    async def capture(self: MCPClient, servers: dict[str, Any]) -> None:
        seen.append(servers)

    MCPClient._connect_all = capture  # type: ignore[method-assign]
    try:
        client = await MCPClient.from_config(path)
    finally:
        MCPClient._connect_all = original  # type: ignore[method-assign]
    assert "<config>" not in client.connect_errors
    assert seen[0]["_note"]["env"]["ROOT"] == "C:/Users/José"
    bad = tmp_path / "bad.json"
    bad.write_bytes(b'{"mcpServers": {"x": "\xff\xfe"}}')
    assert "<config>" in (await MCPClient.from_config(bad)).connect_errors
    print("[mcp_json_is_read_as_utf8] OK")


# -- a chat message after another device's answer goes to the CEO -------------------------


async def test_a_late_chat_message_reaches_the_ceo(tmp_path: Path) -> None:
    restore = _install(ScriptLLM({}))
    try:
        with isolated(tmp_path):
            manager = _FakeManager()
            active = manager.add_running("s1")
            boss, _mgr, _dev = _team()
            active.ceo = boss
            broker = PromptBroker()
            hub = WebHub(manager, broker, mode="serve", server_info={})
            hub.open_view("s1", {})
            conn = Connection(None)  # type: ignore[arg-type]
            conn.session_id = "s1"

            async def ask() -> str | None:
                SESSION_ID.set("s1")
                return await broker.ask("question", {"question": "SQLite or Postgres?"})

            asking = asyncio.create_task(ask())
            await asyncio.sleep(0.01)
            assert broker.reply(broker.pending.id, "SQLite")  # the phone, first
            out = await hub._chat_send(conn, {"text": "Postgres, and add backups"})
            assert out["routed"] == "message", out
            assert boss.inbox[-1]["text"] == "Postgres, and add backups"
            assert await asking == "SQLite"
    finally:
        restore()
    print("[a_late_chat_message_reaches_the_ceo] OK")


# -- small ones -------------------------------------------------------------------------------------


async def test_tool_results_keep_non_ascii_text() -> None:
    def ceo(n: int, messages: list) -> dict[str, Any]:
        if n == 0:
            return reply(
                tc(
                    "h",
                    "hire",
                    name="Größe",
                    role_type="manager",
                    role_prompt="Daten 日本",
                )
            )
        return reply(tc("c", "complete", report="ok"))

    restore = _install(ScriptLLM({"CEO": ceo}))
    try:
        boss, _mgr, _dev = _team()
        await boss.run("hire")
        result = next(
            m
            for m in boss.messages
            if m.get("role") == "tool" and "agent_id" in str(m["content"])
        )
        assert "Größe" in result["content"] and "\\u" not in result["content"], result[
            "content"
        ]
    finally:
        restore()
    print("[tool_results_keep_non_ascii_text] OK")


def test_agent_ids_never_collide() -> None:
    restore = _install(ScriptLLM({}))
    real = uuid.uuid4
    fixed = uuid.UUID("12345678123456781234567812345678")
    calls = {"n": 0}

    def fake() -> uuid.UUID:
        calls["n"] += 1
        return fixed if calls["n"] <= 3 else real()

    uuid.uuid4 = fake  # type: ignore[assignment]
    try:
        boss, mgr, _dev = _team()
        a = agent_module.Agent(
            name="W", role_type="worker", system_prompt="w", parent=mgr, depth=2
        )
        b = agent_module.Agent(
            name="W", role_type="worker", system_prompt="w", parent=mgr, depth=2
        )
        assert (
            a.id != b.id and boss.org.agents[a.id] is a and boss.org.agents[b.id] is b
        )
    finally:
        uuid.uuid4 = real  # type: ignore[assignment]
        restore()
    print("[agent_ids_never_collide] OK")


async def test_waiting_turns_dont_use_up_the_limit() -> None:
    """Waits that bring something (here: mail, after a while) don't count
    toward the turn limit. (One that brings nothing does: see
    test_review_round4.test_waiting_for_nothing_counts_as_a_turn.)"""
    team: dict[str, Any] = {}

    def dev(n: int, messages: list) -> dict[str, Any]:
        if n < 4:
            asyncio.get_running_loop().call_later(
                1.2, lambda: team["dev"].receive_mail(f"update {n}", team["mgr"])
            )
            return reply(tc(f"w{n}", "wait_for_messages", seconds=5))
        return reply(tc("c", "complete", report="done"))

    restore = _install(ScriptLLM({"Dev": dev}))
    saved = CONFIG.max_turns_per_agent
    object.__setattr__(CONFIG, "max_turns_per_agent", 2)
    try:
        _boss, mgr, worker = _team()
        team.update(dev=worker, mgr=mgr)
        result = await worker.run("wait a while, then finish")
        assert result.kind == "done", result
    finally:
        object.__setattr__(CONFIG, "max_turns_per_agent", saved)
        restore()
    print("[waiting_turns_dont_use_up_the_limit] OK")


async def test_compaction_counts_are_per_assignment() -> None:
    restore = _install(
        ScriptLLM({"Dev": lambda n, m: reply(tc("c", "complete", report="ok"))})
    )
    try:
        _boss, _mgr, dev = _team()
        dev.compaction_stats["count"] = 5  # earlier assignments
        result = await dev.run("a new task")
        assert result.compaction_stats.get("count") == 0, result.compaction_stats
        assert dev.to_dict()["compaction_stats"]["count"] == 5
        payload = RunResult(
            kind="done", compaction_stats=result.compaction_stats
        ).to_tool_payload()
        assert "compaction" not in payload
    finally:
        restore()
    print("[compaction_counts_are_per_assignment] OK")


def test_the_agent_limit() -> None:
    restore = _install(ScriptLLM({}))
    saved = CONFIG.max_agents
    try:
        _boss, mgr, _dev = _team()
        object.__setattr__(CONFIG, "max_agents", 3)
        refused = mgr._tool_hire(name="Extra", role_type="worker", role_prompt="w")
        assert "agent limit" in refused.get("error", ""), refused
        object.__setattr__(CONFIG, "max_agents", 0)
        assert "agent_id" in mgr._tool_hire(
            name="Extra", role_type="worker", role_prompt="w"
        )
    finally:
        object.__setattr__(CONFIG, "max_agents", saved)
        restore()
    print("[the_agent_limit] OK")


async def test_copy_from_workspace_records_on_the_loop() -> None:
    restore = _install(ScriptLLM({}))
    try:
        _boss, _mgr, dev = _team()
        Path(dev.workspace_dir, "data.csv").write_text("a,b\n", encoding="utf-8")
        out = await work._copy_from_workspace(
            dev, {"workspace_path": "data.csv", "scratch_path": "d.csv"}
        )
        assert out.startswith("copied") and "data.csv" in dev.read_workspace_paths
    finally:
        restore()
    print("[copy_from_workspace_records_on_the_loop] OK")


def test_browsers_get_a_compact_queue(tmp_path: Path) -> None:
    with isolated(tmp_path):
        hub = WebHub(_FakeManager(), PromptBroker(), mode="serve", server_info={})
        sched = hub._sched_for_browsers()
        assert "running_agents" not in sched and isinstance(sched["queue"], list)
        assert "outage" in sched
    print("[browsers_get_a_compact_queue] OK")


async def test_a_call_without_its_arguments_is_explained() -> None:
    """A long write_file call arrived empty from a real server: the agent got
    `KeyError: 'path'` instead of being told what went missing."""

    def dev(n: int, messages: list) -> dict[str, Any]:
        if n == 0:
            return reply(tc("w0", "write_file"))  # no arguments at all
        if n == 1:
            return reply(tc("w1", "write_file", path="a.txt"))  # no content
        return reply(tc("c", "complete", report="ok"))

    restore = _install(ScriptLLM({"Dev": dev}))
    try:
        _boss, _mgr, worker = _team()
        result = await worker.run("write a file")
        assert result.kind == "done", result
        replies = [
            str(m["content"]) for m in worker.messages if m.get("role") == "tool"
        ]
        assert "arrived with no arguments" in replies[0] and "`path`" in replies[0], (
            replies[0]
        )
        assert "smaller parts" in replies[0]
        assert "missing `content`" in replies[1] and "KeyError" not in replies[1], (
            replies[1]
        )
    finally:
        restore()
    print("[a_call_without_its_arguments_is_explained] OK")


async def test_the_story_is_told_when_a_turn_ends() -> None:
    """The narrator ran on a 45 s timer with a 3-event minimum only: a turn's
    ending (the CEO's `complete`, then the phase change -- 2 events) could go
    untold, and a session that stopped was never narrated at all."""
    from taskgenie import narrator as narrator_module
    from taskgenie.events import BUS, Event

    told: list[str] = []

    class _Model:
        async def chat(self, messages: list, **_kwargs: Any) -> dict[str, Any]:
            told.append(messages[-1]["content"])
            return {"content": f"story {len(told)}"}

    saved = narrator_module.LLM, narrator_module.NARRATE_INTERVAL
    narrator_module.LLM = _Model()  # type: ignore[assignment]
    narrator_module.NARRATE_INTERVAL = 3600.0  # the timer never fires here
    token = SESSION_ID.set("s-story")
    try:
        n = narrator_module.StoryNarrator(session_id="s-story")
        await n.start()
        await asyncio.sleep(0.05)
        BUS.publish(Event("complete", "ceo", "CEO", data={"report": "Shipped."}))
        BUS.publish(
            Event("session", "session", "Session", data={"phase": "awaiting_followup"})
        )
        for _ in range(100):
            if told:
                break
            await asyncio.sleep(0.05)
        assert told and "CEO" in told[0], told
        # What happened after the latest entry is told when the session stops...
        BUS.publish(Event("chat", "ceo", "CEO", data={"text": "Goodbye."}))
        await asyncio.sleep(0.05)
        await n.stop()
        assert len(told) == 2 and "Goodbye" in told[1], told
        # ...but not when it's cancelled (Ctrl+C): nobody waits on the model.
        n = narrator_module.StoryNarrator(session_id="s-story")
        await n.start()
        await asyncio.sleep(0.05)
        BUS.publish(Event("chat", "ceo", "CEO", data={"text": "Stopping."}))
        await asyncio.sleep(0.05)
        await n.stop(final=False)
        assert len(told) == 2, told
    finally:
        narrator_module.LLM, narrator_module.NARRATE_INTERVAL = saved
        SESSION_ID.reset(token)
    print("[the_story_is_told_when_a_turn_ends] OK")


async def test_scratch_files_can_be_edited() -> None:
    """Workers had no way to edit a scratch file (a test harness): they
    rewrote it whole, string-replaced it through exec_code, or tried
    edit_workspace with ../scratch paths and got `Path escapes scratch dir`
    -- for a workspace tool."""
    restore = _install(ScriptLLM({}))
    try:
        _boss, _mgr, dev = _team()
        Path(dev.scratch_dir, "harness.js").write_text(
            "run(1);\nrun(2);\n", encoding="utf-8"
        )
        out = await work._edit_file(
            dev, {"path": "harness.js", "old_text": "run(2);", "new_text": "run(3);"}
        )
        assert out.startswith("edited harness.js"), out
        assert (
            Path(dev.scratch_dir, "harness.js").read_text(encoding="utf-8")
            == "run(1);\nrun(3);\n"
        )
        for args, expect in (
            ({"path": "nope.js", "old_text": "a", "new_text": "b"}, "Use `write_file`"),
            (
                {"path": "harness.js", "old_text": "run(9);", "new_text": "x"},
                "`read_file`",
            ),
            ({"path": "harness.js", "old_text": "run(", "new_text": "x"}, "2 times"),
        ):
            reply_ = await work._edit_file(dev, args)
            assert reply_.startswith("ERROR") and expect in reply_, reply_
        assert "edit_file" in [t["function"]["name"] for t in dev.tools]
        # A workspace tool pointed at scratch says where things are.
        try:
            await work._edit_workspace(
                dev, {"path": "../scratch/harness.js", "old_text": "a", "new_text": "b"}
            )
            raise AssertionError("a path outside the workspace was accepted")
        except ValueError as e:
            assert "outside the workspace" in str(e) and "edit_file" in str(e), e
    finally:
        restore()
    print("[scratch_files_can_be_edited] OK")


def test_agents_say_what_tools_are_missing() -> None:
    from taskgenie.prompts import CEO_ROLE_PROMPT, manager_prompt, worker_prompt

    assert "TOOL REQUEST:" in worker_prompt("W", "Lead", "x")
    assert "pass it up unchanged" in manager_prompt("Lead", "CEO", "x")
    assert "## Tool requests" in CEO_ROLE_PROMPT
    print("[agents_say_what_tools_are_missing] OK")


def test_the_browser_note_follows_the_setting() -> None:
    from taskgenie.prompts import manager_prompt, worker_prompt

    saved = CONFIG.exec_browser
    try:
        object.__setattr__(CONFIG, "exec_browser", False)
        assert "REAL BROWSER" not in worker_prompt("W", "L", "x")
        assert "REAL BROWSER" not in manager_prompt("L", "C", "x")
        object.__setattr__(CONFIG, "exec_browser", True)
        assert "sync_playwright" in worker_prompt("W", "L", "x")
        assert "REAL BROWSER" in manager_prompt("L", "C", "x")
    finally:
        object.__setattr__(CONFIG, "exec_browser", saved)
    print("[the_browser_note_follows_the_setting] OK")


def test_tests_go_where_others_can_rerun_them() -> None:
    from taskgenie.prompts import manager_prompt, worker_prompt

    assert "`tests/`" in worker_prompt(
        "W", "Lead", "x"
    ) and "edit_file" in worker_prompt("W", "Lead", "x")
    assert "`tests/`" in manager_prompt("Lead", "CEO", "x")
    print("[tests_go_where_others_can_rerun_them] OK")


async def test_replies_have_a_length_limit(tmp_path: Path) -> None:
    """A real run: one reply thought in circles for 12 minutes, 177k tokens,
    until the context was full -- no request set a limit."""
    bodies: list[dict] = []

    async def completions(request: web.Request) -> web.Response:
        bodies.append(await request.json())
        return web.json_response(
            {
                "id": "x",
                "object": "chat.completion",
                "created": 0,
                "model": "m",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": "ok"},
                    }
                ],
                "usage": {
                    "prompt_tokens": 1,
                    "completion_tokens": 1,
                    "total_tokens": 2,
                },
            }
        )

    app = web.Application()
    app.router.add_post("/v1/chat/completions", completions)
    server = TestServer(app)
    await server.start_server()
    try:
        url = f"http://{server.host}:{server.port}/v1"
        with isolated(tmp_path, base_url=url, api_key="x", model="m", stream=False):
            await LMStudioClient().chat(
                [{"role": "user", "content": "hi"}], lane="worker"
            )
            object.__setattr__(CONFIG, "max_output_tokens", 0)
            await LMStudioClient().chat(
                [{"role": "user", "content": "hi"}], lane="worker"
            )
            object.__setattr__(CONFIG, "max_output_tokens", 32768)
        assert bodies[0].get("max_tokens") == 32768, bodies[0]
        assert (
            "max_tokens" not in bodies[1] and "max_completion_tokens" not in bodies[1]
        )
    finally:
        await server.close()
    print("[replies_have_a_length_limit] OK")


async def test_a_runaway_reasoning_is_clipped() -> None:
    from taskgenie.prompts import CUT_OFF_NUDGE

    loop = "But wait -- is that the right conversion? " * 15000  # ~630k chars

    def dev(n: int, messages: list) -> dict[str, Any]:
        if n == 0:
            return {
                "content": "",
                "tool_calls": [],
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 177687,
                    "total_tokens": 177697,
                },
                "finish_reason": "length",
                "reasoning": "Level 1 camera faces +z. "
                + loop
                + "B) Fix the level data.",
            }
        return reply(tc("c", "complete", report="decided: fix the level data"))

    restore = _install(ScriptLLM({"Dev": dev}))
    try:
        _boss, _mgr, worker = _team()
        result = await worker.run("check the camera directions")
        assert result.kind == "done", result
        stored = next(m for m in worker.messages if m.get("role") == "assistant")
        thought = str(stored.get("reasoning_content") or "")
        assert (
            len(thought) < 10_000 and "characters of this reasoning dropped" in thought
        ), len(thought)
        assert thought.startswith("Level 1 camera") and thought.endswith(
            "B) Fix the level data."
        )
        assert any(m.get("content") == CUT_OFF_NUDGE for m in worker.messages)
        assert "thought for too long" in CUT_OFF_NUDGE
    finally:
        restore()
    print("[a_runaway_reasoning_is_clipped] OK")


def test_concurrent_writes_into_new_folders_stay_inside(tmp_path: Path) -> None:
    """Concurrent writes into folders another write is creating stay
    inside, and none is refused as leading outside (on Windows `resolve()`
    once refused half of them)."""
    import threading

    refused: list[str] = []
    for rnd in range(40):
        start = threading.Barrier(12)

        def write(i: int, rnd: int = rnd, start: threading.Barrier = start) -> None:
            start.wait()
            try:
                p = work._safe_path(str(tmp_path), f"r{rnd}/src/f{i}.py", "workspace")
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text("x", encoding="utf-8")
            except ValueError as e:
                refused.append(str(e))

        threads = [threading.Thread(target=write, args=(i,)) for i in range(12)]
        for th in threads:
            th.start()
        for th in threads:
            th.join()
    assert not refused, f"{len(refused)} refused, e.g. {refused[0]}"
    # Real escapes are still refused.
    for bad in ("../outside.py", "r0/../../outside.py"):
        try:
            work._safe_path(str(tmp_path), bad, "workspace")
            raise AssertionError(f"accepted {bad}")
        except ValueError:
            pass
    print("[concurrent_writes_into_new_folders_stay_inside] OK")


def test_small_things_from_the_second_run() -> None:
    """The 4D run: 8 of its 11 errors were exec calls without `language`
    (the refusal didn't say what it takes), and a tests/__pycache__ folder
    shipped with the deliverables."""
    from taskgenie.agent import _fit_args

    # Now not even an error: `language` left out is guessed from the code
    # (round 5: shell, for this one).
    _args, problem = _fit_args("exec_workspace", {"code": "node tests/run.js"})
    assert problem is None, problem
    assert work._guess_language("node tests/run.js") == "shell"
    assert work._scrubbed_env()["PYTHONDONTWRITEBYTECODE"] == "1"
    print("[small_things_from_the_second_run] OK")


async def _async_tests(root: Path) -> None:
    for name in ("outage", "mcp", "late"):
        (root / name).mkdir()
    await test_an_outage_is_ridden_out(root / "outage")
    await test_stand_by_waits_for_the_answer()
    await test_a_reply_cancelled_before_it_starts_still_answers()
    await test_failed_compactions_back_off()
    await test_mcp_json_is_read_as_utf8(root / "mcp")
    await test_a_late_chat_message_reaches_the_ceo(root / "late")
    await test_tool_results_keep_non_ascii_text()
    await test_waiting_turns_dont_use_up_the_limit()
    await test_compaction_counts_are_per_assignment()
    await test_copy_from_workspace_records_on_the_loop()
    await test_a_call_without_its_arguments_is_explained()
    await test_the_story_is_told_when_a_turn_ends()
    await test_scratch_files_can_be_edited()
    (root / "limit").mkdir()
    await test_replies_have_a_length_limit(root / "limit")
    await test_a_runaway_reasoning_is_clipped()


def main() -> int:
    root = Path(tempfile.mkdtemp(prefix="tg-full5-"))
    asyncio.run(_async_tests(root))
    for name, fn in (
        ("readme", test_the_report_keeps_off_the_teams_readme),
        ("queue", test_browsers_get_a_compact_queue),
    ):
        (root / name).mkdir()
        fn(root / name)
    test_messages_have_a_size_limit()
    test_the_archivist_streams()
    test_agent_ids_never_collide()
    test_the_agent_limit()
    test_tests_go_where_others_can_rerun_them()
    test_small_things_from_the_second_run()
    (root / "race").mkdir()
    test_concurrent_writes_into_new_folders_stay_inside(root / "race")
    test_agents_say_what_tools_are_missing()
    test_the_browser_note_follows_the_setting()
    print("\nAll fifth-review regression tests passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
