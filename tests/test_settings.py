"""The settings changed in the browser: which there are, what's saved, and that
what's running goes on with them.

Standalone: `python -m tests.test_settings`.
"""

from __future__ import annotations

import ast
import asyncio
import contextlib
import json
import logging
import os
import re
import subprocess
import sys
import tempfile
import time
from dataclasses import fields, replace
from pathlib import Path
from typing import Any

from aiohttp import web

from taskgenie import config as config_module
from taskgenie import llm as llm_module
from taskgenie.config import CONFIG, Config
from taskgenie.llm import LMStudioClient
from taskgenie.scheduler import SlotScheduler
from taskgenie.settings import ALL_SETTINGS, BY_ENV, ELSEWHERE, SETTINGS, env_name
from taskgenie.tools import work
from taskgenie.tools.wsindex import CONTENTS, FileStat
from tests.fakes import (
    FakeManager,
    api_refusal,
    client_with,
    ok_reply,
    origin,
    say,
    serving,
    sign_in,
    web_client,
)
from tests.helpers import fresh_settings, isolated, wait_for

ROOT = Path(__file__).resolve().parent.parent
KEY = "TASKGENIE_API_KEY"
URL = "TASKGENIE_BASE_URL"


def refused(changes: dict[str, Any]) -> str:
    before = replace(CONFIG)
    saved = SETTINGS.path.read_bytes() if SETTINGS.path.exists() else None
    try:
        SETTINGS.save(changes)
    except ValueError as e:
        assert replace(CONFIG) == before, "changed all the same"
        now = SETTINGS.path.read_bytes() if SETTINGS.path.exists() else None
        assert now == saved, "written all the same"
        return str(e)
    raise AssertionError(f"taken: {changes}")


def row(env: str) -> dict[str, Any]:
    return next(r for r in SETTINGS.state()["settings"] if r["env"] == env)


# -- which there are --------------------------------------------------------


def test_every_setting_is_on_the_page_or_says_why_not() -> None:
    """A setting added to Config and forgotten here would be one more that
    only a file can change."""
    here, named = {s.field for s in ALL_SETTINGS}, {f.name for f in fields(Config)}
    assert here | set(ELSEWHERE) == named, (here | set(ELSEWHERE)) ^ named
    assert not here & set(ELSEWHERE)
    assert len(BY_ENV) == len(ALL_SETTINGS)
    code = (ROOT / "taskgenie" / "config.py").read_text(encoding="utf-8")
    documented = (ROOT / ".env.example").read_text(encoding="utf-8")
    for field, env in [
        *((s.field, s.env) for s in ALL_SETTINGS),
        *((name, env_name(name)) for name in ELSEWHERE),
    ]:
        # (The address and the key are looked up by functions.)
        line = rf'{field}: \w+ = (_env\w*\(\s*"{env}"|_resolve)'
        assert re.search(line, code), (field, env)
        assert f"{env}=" in documented, env
    print("[every_setting_is_on_the_page_or_says_why_not] OK")


def test_the_page_takes_what_config_takes() -> None:
    """Every setting's own value, and the least and most it says it takes."""
    for s in ALL_SETTINGS:
        value = getattr(CONFIG, s.field)
        assert s.parse(value) == value, s.env
        for bound in (s.least, s.most):
            if bound is not None:
                assert s.parse(bound) == bound
                replace(CONFIG, **{s.field: s.parse(bound)})  # (no ValueError)
        if s.kind in ("int", "float"):
            assert s.least is not None, s.env
    print("[the_page_takes_what_config_takes] OK")


def test_what_is_taken_at_import_waits_for_a_restart() -> None:
    """Tools' descriptions name some limits, and stay as they are while agents
    work: a setting read as a module is imported can't change before that."""
    later = {s.field for s in ALL_SETTINGS if s.applies == "restart"}
    found = set()
    for path in (ROOT / "taskgenie").rglob("*.py"):
        waiting: list[ast.AST] = [ast.parse(path.read_text(encoding="utf-8"))]
        while waiting:
            node = waiting.pop()
            later_on = ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda
            name = getattr(node, "name", "")
            if isinstance(node, later_on) and not name.startswith("register_"):
                continue  # (registering is done at import)
            if (
                isinstance(node, ast.Attribute)
                and isinstance(node.value, ast.Name)
                and node.value.id == "CONFIG"
            ):
                found.add(node.attr)
            waiting.extend(ast.iter_child_nodes(node))
    assert found >= {"exec_timeout_seconds", "jobs_total", "vision"}, found
    assert found <= later, f"read at import, and said to hold at once: {found - later}"
    print("[what_is_taken_at_import_waits_for_a_restart] OK")


# -- saving -----------------------------------------------------------------


def test_saved_over_the_environment_and_taken_back() -> None:
    heard: list[set[str]] = []
    SETTINGS.on_change(heard.append)
    try:
        with fresh_settings(max_sessions=3, exec_timeout_seconds=600) as path:
            SETTINGS.save({"TASKGENIE_MAX_SESSIONS": "7", "TASKGENIE_STREAM": False})
            assert CONFIG.max_sessions == 7 and CONFIG.stream is False
            assert heard == [{"max_sessions", "stream"}]
            assert path.stat().st_mode & 0o777 == 0o600
            assert json.loads(path.read_text()) == {
                "TASKGENIE_MAX_SESSIONS": 7,
                "TASKGENIE_STREAM": False,
            }
            shown = row("TASKGENIE_MAX_SESSIONS")
            assert (shown["value"], shown["environment"]) == (7, 3)
            assert shown["saved"] and not shown["waiting"]
            # Named in tools' descriptions: saved, and told as waiting.
            SETTINGS.save({"TASKGENIE_EXEC_TIMEOUT": 1800})
            assert CONFIG.exec_timeout_seconds == 600
            assert row("TASKGENIE_EXEC_TIMEOUT")["waiting"]
            assert len(heard) == 1, "nothing changed yet"
            SETTINGS.save({"TASKGENIE_MAX_SESSIONS": None})
            assert CONFIG.max_sessions == 3 and heard[-1] == {"max_sessions"}
            assert not row("TASKGENIE_MAX_SESSIONS")["saved"]
            assert "TASKGENIE_MAX_SESSIONS" not in json.loads(path.read_text())
            # Another TaskGenie with this data dir saved something meanwhile.
            path.write_text(json.dumps({"TASKGENIE_MAX_AGENTS": 40}))
            SETTINGS.save({"TASKGENIE_MAX_DEPTH": 4})
            assert CONFIG.max_agents == 40 and CONFIG.max_depth == 4
    finally:
        SETTINGS._listeners.remove(heard.append)
    print("[saved_over_the_environment_and_taken_back] OK")


def test_the_next_start_has_them() -> None:
    """From the first import on: a tool's description says the saved limit."""
    data = Path(tempfile.mkdtemp())
    code = (
        "from taskgenie.config import CONFIG\n"
        "from taskgenie.tools.registry import REGISTRY\n"
        "from taskgenie import llm\n"
        "from taskgenie.settings import SETTINGS\n"
        "import taskgenie.tools.work\n"
        "tools = {t['function']['name']: t['function']['description']"
        " for t in REGISTRY.work_tools()}\n"
        "print(CONFIG.max_concurrent_llm, llm.LLM.scheduler.slots,"
        " 'up to 30 min' in tools['exec_code'], 'view_image' in tools,"
        " SETTINGS.problem)\n"
    )
    env = {
        **os.environ,
        "TASKGENIE_DATA_DIR": str(data),
        "TASKGENIE_MAX_CONCURRENT_LLM": "4",
    }

    def start(first: str, code: str = code) -> str:
        return subprocess.run(
            [sys.executable, "-c", first + code],
            env=env,
            capture_output=True,
            text=True,
            check=True,
            cwd=ROOT,
        ).stdout.strip()

    assert start("") == "4 4 False True"
    saved = {
        "TASKGENIE_MAX_CONCURRENT_LLM": 8,
        "TASKGENIE_EXEC_TIMEOUT": 1800,
        "TASKGENIE_VISION": False,
    }
    (data / "settings.json").write_text(json.dumps(saved))
    assert start("") == "8 8 True False"
    # Whichever of the two is imported first.
    assert start("import taskgenie.settings\n") == "8 8 True False"
    # Whoever imports CONFIG has them, whatever else is imported by then (the
    # package itself imports nearly everything: not here).
    alone = (
        "import sys, types\n"
        "package = sys.modules['taskgenie'] = types.ModuleType('taskgenie')\n"
        "package.__path__ = ['taskgenie']\n"
        "from taskgenie.config import CONFIG\n"
    )
    assert start(alone, "print(CONFIG.max_concurrent_llm)") == "8"
    # Saved ones that can't be used (the environment changed since, say) don't
    # keep it from starting: there'd be no page to put them right on.
    (data / "settings.json").write_text('{"TASKGENIE_PRIORITY_SLOTS": 6}')
    out = start("")
    assert out.startswith("4 4 False True The settings saved in the browser"), out
    assert '"Of those, only for leads"' in out, out
    print("[the_next_start_has_them] OK")


def test_what_cannot_be_is_refused_whole() -> None:
    with fresh_settings(max_concurrent_llm=4, priority_slots=-1):
        for env, value, said in [
            ("TASKGENIE_MAX_SESSIONS", 0, "Sessions: at least 1"),
            ("TASKGENIE_MAX_SESSIONS", 2.5, "whole number"),
            ("TASKGENIE_MAX_SESSIONS", "", "whole number"),
            ("TASKGENIE_MAX_SESSIONS", True, "whole number"),
            ("TASKGENIE_MAX_SESSIONS", [3], "whole number"),
            ("TASKGENIE_TEMPERATURE", "nan", "a number"),
            ("TASKGENIE_TEMPERATURE", float("inf"), "a number"),
            ("TASKGENIE_TEMPERATURE", 2.1, "at most 2"),
            ("TASKGENIE_STREAM", "yes", "on or off"),
            ("TASKGENIE_MODEL", 5, "text"),
            ("TASKGENIE_MODEL", "a\nb", "one line"),
            ("TASKGENIE_LOG_LEVEL", "LOUD", "one of DEBUG"),
            ("TASKGENIE_NARRATOR_STYLE", "nobody", "no narrator voice"),
            (URL, "", "needed"),
            (URL, "localhost:1234/v1", "http://"),
            (URL, "file:///etc/passwd", "http://"),
            (URL, "http://x:port/v1", "http://"),
            (KEY, "sk-ключ", "isn't one"),
            ("TASKGENIE_PRIORITY_SLOTS", 4, '"Requests to the model"'),
            # Not from here, whoever asks: who may open the page, what of the
            # environment agents' code sees, anything else.
            ("TASKGENIE_WEB_TOKEN", "x", "can't be set here"),
            ("TASKGENIE_WEB_ALLOWED_NETWORKS", "0.0.0.0/0", "can't be set here"),
            ("TASKGENIE_EXEC_ENV_PASSTHROUGH", KEY, "can't be set here"),
            ("PATH", "/tmp", "can't be set here"),
            ("api_key_for", "http://x", "can't be set here"),
        ]:
            # (With one that could be: neither is saved.)
            error = refused({"TASKGENIE_MAX_DEPTH": 5, env: value})
            assert said in error, (env, value, error)
        # Two that only go together.
        SETTINGS.save(
            {"TASKGENIE_PRIORITY_SLOTS": 6, "TASKGENIE_MAX_CONCURRENT_LLM": 8}
        )
        assert "Of those" in refused({"TASKGENIE_MAX_CONCURRENT_LLM": None})
    print("[what_cannot_be_is_refused_whole] OK")


def test_a_broken_file_is_said_and_left_alone() -> None:
    with fresh_settings(max_sessions=3) as path:
        path.write_text("{oops")
        SETTINGS.load()
        assert "can't be read" in SETTINGS.problem and CONFIG.max_sessions == 3
        assert "can't be read" in refused({"TASKGENIE_MAX_SESSIONS": 4})
        # One that can be read, and not used: put right on the page.
        path.write_text('{"TASKGENIE_MAX_SESSIONS": -1, "TASKGENIE_MAX_DEPTH": "5"}')
        SETTINGS.problem = ""
        SETTINGS.load()
        assert "at least 1" in SETTINGS.problem
        assert SETTINGS.saved() == [], "none of them is used"
        assert row("TASKGENIE_MAX_SESSIONS")["value"] == -1
        SETTINGS.save({"TASKGENIE_MAX_SESSIONS": 4})
        assert (CONFIG.max_sessions, CONFIG.max_depth) == (4, 5)
        assert SETTINGS.problem == "" and row("TASKGENIE_MAX_DEPTH")["value"] == 5
        # A name this version doesn't know is kept, for the one that does.
        path.write_text('{"TASKGENIE_LATER": 1}')
        SETTINGS.save({"TASKGENIE_MAX_SESSIONS": 6})
        assert json.loads(path.read_text())["TASKGENIE_LATER"] == 1
    print("[a_broken_file_is_said_and_left_alone] OK")


def test_a_key_only_goes_to_its_own_server() -> None:
    """The environment's key is for the environment's address, a saved one for
    the address it was entered with: another one set on the page (by anyone
    with the link) isn't sent either."""
    names = (KEY, URL, "OPENAI_API_KEY", "OPENAI_BASE_URL")
    before = {k: os.environ.get(k) for k in names}
    try:
        os.environ.update({KEY: "sk-env", URL: "http://box:1234/v1"})
        os.environ.pop("OPENAI_BASE_URL", None)
        os.environ["OPENAI_API_KEY"] = "sk-openai"
        with fresh_settings(base_url="http://box:1234/v1", api_key="sk-env") as path:
            assert row(KEY)["in_use"]
            SETTINGS.save({URL: "http://box:1234/v2"})
            assert CONFIG.api_key == "sk-env", "the same server"
            for other in ("http://evil/v1", "http://box:8080/v1", "https://box:1234"):
                SETTINGS.save({URL: other})
                assert CONFIG.api_key == "lm-studio", other
                assert not row(KEY)["in_use"]
            SETTINGS.save({URL: "https://api.openai.com/v1"})
            assert CONFIG.api_key == "sk-openai", "OpenAI's own"
            SETTINGS.save({URL: "http://two/v1", KEY: " sk-two "})
            assert CONFIG.api_key == "sk-two"
            SETTINGS.save({URL: "http://three/v1"})
            assert CONFIG.api_key == "lm-studio"
            assert row(KEY)["saved_for"] == "http://two/v1"
            SETTINGS.save({URL: "http://two/v1"})
            assert CONFIG.api_key == "sk-two" and row(KEY)["saved_for"] is None
            # Never shown, wherever it's from.
            assert "sk-" not in json.dumps(SETTINGS.state())
            SETTINGS.save({URL: None})
            assert CONFIG.api_key == "sk-env"
            SETTINGS.save({KEY: ""})
            left = json.loads(path.read_text())
            assert left == {}, left
    finally:
        for name, value in before.items():
            os.environ.pop(name, None)
            if value is not None:
                os.environ[name] = value
    print("[a_key_only_goes_to_its_own_server] OK")


# -- while it runs ------------------------------------------------------------


def _ask(client: LMStudioClient, name: str, **kwargs: Any) -> asyncio.Task[Any]:
    messages = [{"role": "user", "content": name}]
    return asyncio.create_task(
        client.chat(
            messages, lane="worker", agent_id=name, on_delta=lambda _d: None, **kwargs
        )
    )


def _said(request: dict[str, Any]) -> str:
    return str(request["messages"][-1]["content"])


def _counting(endpoint: Any) -> list[None]:
    """One item for each failure it's told of from now on."""
    told: list[None] = []
    failed = endpoint.failed

    def count(*args: Any) -> None:
        told.append(None)
        failed(*args)

    endpoint.failed = count
    return told


async def test_calls_in_line_go_out_with_the_new_settings() -> None:
    """Hundreds of agents may be waiting when the server or a model is
    changed. Sent as they were made, each would ask the new server for a model
    it doesn't have, and its agent's run would fail."""
    hold = asyncio.Event()

    async def old(request: web.Request, body: dict[str, Any]) -> web.StreamResponse:
        await hold.wait()
        return await say(request, "old")

    async def new(request: web.Request, body: dict[str, Any]) -> web.StreamResponse:
        if body["model"] not in ("big", "small"):
            return web.json_response({"error": {"message": "no such model"}}, 404)
        return await say(request, "new")

    limits = {"max_concurrent_llm": 1, "worker_model": "tiny"}
    async with serving(new) as (second, _), serving(old, **limits) as (first, client):
        with fresh_settings():
            SETTINGS.on_change(client.settings_changed)
            try:
                running = _ask(client, "running")
                await wait_for(lambda: len(first.requests) == 1)

                def workers() -> str:
                    return CONFIG.worker_model

                waiting = [
                    _ask(client, "a", model_override=workers),
                    _ask(client, "b"),
                    _ask(client, "c", model_override=workers),
                ]
                await wait_for(lambda: client.scheduler.busy_snapshot() == (1, 3))
                await asyncio.to_thread(
                    SETTINGS.save,
                    {
                        URL: second.url,
                        "TASKGENIE_MODEL": "big",
                        "TASKGENIE_WORKER_MODEL": "small",
                        "TASKGENIE_TEMPERATURE": 0.7,
                    },
                )
                await asyncio.sleep(0.05)
                assert not second.requests, "the slot is still taken"
                hold.set()
                # The reply being written is finished as it was asked for.
                assert (await running)["content"] == "old"
                assert [(await t)["content"] for t in waiting] == ["new"] * 3
                assert len(first.requests) == 1
                asked = [
                    (_said(r), r["model"], r["temperature"]) for r in second.requests
                ]
                assert asked == [
                    ("a", "small", 0.7),
                    ("b", "big", 0.7),
                    ("c", "small", 0.7),
                ], asked
            finally:
                SETTINGS._listeners.remove(client.settings_changed)
    print("[calls_in_line_go_out_with_the_new_settings] OK")


async def test_a_server_that_is_down_is_changed_for_another() -> None:
    """What this page is needed for most. Agents waited out the old address's
    outage for minutes, and one probing it at a time."""

    async def new(request: web.Request, _body: dict[str, Any]) -> web.StreamResponse:
        return await say(request, "new")

    async with serving(new) as (server, _):
        # (The model not known: it's asked for, and that fails too.)
        config = {"llm_retry_seconds": 60, "base_url": "http://127.0.0.1:9/v1"}
        for model in ("m", ""):
            with fresh_settings(**config, model=model):
                client = LMStudioClient()
                failures = _counting(client.endpoint)
                SETTINGS.on_change(client.settings_changed)
                try:
                    calls = [_ask(client, str(i)) for i in range(4)]
                    # Twice by now, the one that probes it, or (listing the
                    # models) each of them: the next try is 4 s away.
                    await wait_for(
                        lambda: client.endpoint._failures >= 2 or len(failures) >= 8  # noqa: B023
                    )
                    since = time.monotonic()
                    SETTINGS.save({URL: server.url})
                    assert client.scheduler.outage is None
                    replies = await asyncio.wait_for(asyncio.gather(*calls), 10)
                    assert [r["content"] for r in replies] == ["new"] * 4
                    assert time.monotonic() - since < 3
                    assert client.endpoint.down_since is None
                finally:
                    SETTINGS._listeners.remove(client.settings_changed)
                    await client.close_loop_client()
    print("[a_server_that_is_down_is_changed_for_another] OK")


async def test_a_refusal_from_before_the_change_is_asked_again() -> None:
    """The change came while the old settings' request was being refused (a
    wrong model name, put right just then)."""
    asked: list[str] = []

    async def create(**kwargs: Any) -> Any:
        asked.append(kwargs["model"])
        if kwargs["model"] == "wrong":
            SETTINGS.save({"TASKGENIE_MODEL": "right"})
            raise api_refusal(400, "no such model")
        if kwargs["model"] == "right" and len(asked) == 2:
            SETTINGS.save({"TASKGENIE_MODEL": "best"})
            raise api_refusal(500, "loading")
        return ok_reply()

    with fresh_settings(model="wrong"):
        client = client_with(create)
        client._model = "wrong"
        SETTINGS.on_change(client.settings_changed)
        try:
            messages = [{"role": "user", "content": "hi"}]
            assert (await client.chat(messages, lane="worker"))["content"] == "ok"
            assert asked == ["wrong", "right", "best"], asked
            assert client.endpoint.down_since is None, "the old settings' trouble"
        finally:
            SETTINGS._listeners.remove(client.settings_changed)
    print("[a_refusal_from_before_the_change_is_asked_again] OK")


async def test_the_queue_is_resized_while_it_is_full() -> None:
    queue = SlotScheduler(1)
    first = await queue.acquire("worker")
    waiting = [asyncio.create_task(queue.acquire("worker")) for _ in range(4)]
    await asyncio.sleep(0)
    queue.resize(3, 0, 1)
    await asyncio.sleep(0.01)
    assert [t.done() for t in waiting] == [True, True, False, False]
    # Fewer: what runs goes on, and nothing starts until there's room.
    queue.resize(1, 0, 1)
    queue.release(first)
    queue.release(waiting[0].result())
    await asyncio.sleep(0.01)
    assert not waiting[2].done()
    queue.release(waiting[1].result())
    await asyncio.sleep(0.01)
    assert waiting[2].done() and not waiting[3].done()
    # Slots kept for leads from now on: a worker waits, a lead doesn't.
    queue.resize(2, 1, 1)
    await asyncio.sleep(0.01)
    assert not waiting[3].done()
    await asyncio.wait_for(queue.acquire("ceo"), 1)
    waiting[3].cancel()
    await asyncio.gather(waiting[3], return_exceptions=True)
    print("[the_queue_is_resized_while_it_is_full] OK")


def test_the_other_parts_hear_of_it() -> None:
    """Who took a value at the start, one by one."""
    level = logging.getLogger().level
    CONTENTS.clear()
    try:
        with fresh_settings(exec_concurrency=1, search_cache_mb=1):
            slots = work._Slots()
            assert slots.acquire() and not slots.acquire()
            SETTINGS.save({"TASKGENIE_EXEC_CONCURRENCY": 2})
            assert slots.acquire() and not slots.acquire()
            SETTINGS.save({"TASKGENIE_EXEC_CONCURRENCY": 1})
            slots.release()
            assert not slots.acquire(), "one still runs"
            slots.release()
            assert slots.acquire()

            for i in range(8):
                stat = FileStat(100_000, i, i, i, 1)
                CONTENTS._keep(("/ws", str(i)), stat, os.urandom(100_000))
            assert len(CONTENTS._kept) == 8
            SETTINGS.save({"TASKGENIE_SEARCH_CACHE_MB": 0})
            assert not CONTENTS._kept and CONTENTS.bytes == 0

            SETTINGS.save({"TASKGENIE_MAX_CONCURRENT_LLM": 5})
            assert llm_module.LLM.scheduler.slots == 5
        assert llm_module.LLM.scheduler.slots == CONFIG.max_concurrent_llm
        config_module.set_log_level("debug")
        assert logging.getLogger().level == logging.DEBUG
    finally:
        CONTENTS.clear()
        logging.getLogger().setLevel(level)
    print("[the_other_parts_hear_of_it] OK")


async def test_saved_from_the_browser() -> None:
    manager = FakeManager()
    with isolated(Path(tempfile.mkdtemp())), fresh_settings(max_sessions=1):
        async with web_client(manager) as (client, _hub, _broker):
            assert (await client.get("/api/settings")).status == 401
            await sign_in(client)
            state = await (await client.get("/api/settings")).json()
            assert {r["group"] for r in state["settings"]} == set(state["groups"])
            headers = {"Origin": origin(client)}
            async with client.ws_connect("/ws", headers=headers) as ws:

                async def save(changes: Any) -> tuple[dict[str, Any], Any]:
                    """The answer, and the server's state if it's sent."""
                    await ws.send_json(
                        {"t": "save_settings", "id": 1, "changes": changes}
                    )
                    ack = server = None
                    with contextlib.suppress(asyncio.TimeoutError):
                        while ack is None or (ack["ok"] and server is None):
                            msg = await asyncio.wait_for(ws.receive_json(), 3)
                            ack = msg if msg["t"] == "ack" else ack
                            if msg["t"] == "sessions_changed":
                                server = msg["server"]
                    assert ack is not None
                    return ack, server

                ack, server = await save(
                    {
                        "TASKGENIE_MAX_SESSIONS": 5,
                        "TASKGENIE_TOKEN_COST_PER_MILLION": 2,
                        KEY: "sk-secret",
                    }
                )
                assert ack["ok"], ack
                # In force, and every open page hears of it.
                assert manager.max_sessions == 5
                assert server["max_sessions"] == 5 and server["cost_per_million"] == 2
                assert "sk-secret" not in json.dumps([ack, server])
                shown = await (await client.get("/api/settings")).text()
                assert "sk-secret" not in shown
                for bad in (None, {}, [1], {"TASKGENIE_WEB_PORT": 1}):
                    ack, _ = await save(bad)
                    assert not ack["ok"] and ack["error"], bad
        # A run of one session stays one.
        single = FakeManager()
        async with web_client(single, mode="run") as (client, hub, _broker):
            await hub._save_settings({"TASKGENIE_MAX_SESSIONS": 9})
            assert CONFIG.max_sessions == 9 and single.max_sessions == 1
    print("[saved_from_the_browser] OK")


async def test_the_page_lists_the_servers_models() -> None:
    async def chat(request: web.Request, _body: dict[str, Any]) -> web.StreamResponse:
        return await say(request, "ok")

    async with serving(chat) as (server, _):
        server.models = ["one", "two"]
        with fresh_settings():
            async with web_client(FakeManager()) as (client, _hub, _broker):
                await sign_in(client)
                SETTINGS.save({URL: server.url})
                got = await (await client.get("/api/models")).json()
                assert got == {"models": ["one", "two"]}
                SETTINGS.save({URL: "http://127.0.0.1:9/v1"})
                got = await (await client.get("/api/models")).json()
                assert got["models"] == [] and got["error"], got
        await llm_module.LLM.close_loop_client()
    print("[the_page_lists_the_servers_models] OK")


async def amain() -> None:
    await test_calls_in_line_go_out_with_the_new_settings()
    await test_a_server_that_is_down_is_changed_for_another()
    await test_a_refusal_from_before_the_change_is_asked_again()
    await test_the_queue_is_resized_while_it_is_full()
    await test_saved_from_the_browser()
    await test_the_page_lists_the_servers_models()


def main() -> int:
    test_every_setting_is_on_the_page_or_says_why_not()
    test_the_page_takes_what_config_takes()
    test_what_is_taken_at_import_waits_for_a_restart()
    test_saved_over_the_environment_and_taken_back()
    test_the_next_start_has_them()
    test_what_cannot_be_is_refused_whole()
    test_a_broken_file_is_said_and_left_alone()
    test_a_key_only_goes_to_its_own_server()
    test_the_other_parts_hear_of_it()
    asyncio.run(amain())
    print("All settings tests passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
