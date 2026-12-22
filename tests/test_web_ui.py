"""Tests for the web UI round: streaming + live channel, agent controls,
session tagging, the view model, prompts, security, the aiohttp server and
WebSocket protocol, and a full session driven from a WebSocket client.

No test talks to a real model: LLMs are scripted, and the Story Mode
narrator (which would call the configured endpoint) is switched off.

Run with: python -m tests.test_web_ui
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import sys
import tempfile
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from aiohttp.test_utils import TestClient, TestServer

from taskgenie import agent as agent_module
from taskgenie.agent import Agent
from taskgenie.artifacts import render_markdown
from taskgenie.config import CONFIG
from taskgenie.event_logger import JSONLEventLogger, read_events
from taskgenie.events import BUS, SESSION_ID, Event, belongs_to
from taskgenie.interaction import Prompt, PromptBroker, interpret_terminal_line
from taskgenie.live import LIVE, LiveHub
from taskgenie.llm import LMStudioClient
from taskgenie.org import Org, current_org
from taskgenie.prompts import CEO_ROLE_PROMPT
from taskgenie.runner import RunOptions, SessionManager
from taskgenie.session import PROJECTS_ROOT_ENV, Session, _projects_root
from taskgenie.stats import compute as stats_compute
from taskgenie.stats import to_dict as stats_to_dict
from taskgenie.viewmodel import ViewModel
from taskgenie.web.hub import WebHub, coalesce_deltas
from taskgenie.web.security import (
    address_allowed,
    cookie_name,
    load_or_create_token,
    origin_matches,
    parse_networks,
    valid_session_id,
)
from taskgenie.web.server import WebApp
from tests.helpers import quiet_console

TOKEN = "test-token-123"


@contextlib.contextmanager
def isolated(tmp: Path, **config: Any):
    """Temp data/projects dirs, scratch/workspace roots, no narrator, and
    a clean registry -- restored afterwards."""
    saved_config = {k: getattr(CONFIG, k) for k in ("data_dir", "narrator", *config)}
    saved_env = os.environ.get(PROJECTS_ROOT_ENV)
    saved_llm = agent_module.LLM
    saved_roots = (current_org().scratch_root, current_org().workspace_root)
    object.__setattr__(CONFIG, "data_dir", str(tmp / "data"))
    object.__setattr__(CONFIG, "narrator", False)
    for k, v in config.items():
        object.__setattr__(CONFIG, k, v)
    os.environ[PROJECTS_ROOT_ENV] = str(tmp / "projects")
    current_org().agents.clear()
    current_org().scratch_root = str(tmp / "scratch")
    current_org().workspace_root = str(tmp / "ws")
    try:
        yield
    finally:
        for k, v in saved_config.items():
            object.__setattr__(CONFIG, k, v)
        if saved_env is None:
            os.environ.pop(PROJECTS_ROOT_ENV, None)
        else:
            os.environ[PROJECTS_ROOT_ENV] = saved_env
        agent_module.LLM = saved_llm
        current_org().scratch_root, current_org().workspace_root = saved_roots
        current_org().agents.clear()
        LIVE.clear()


def _tc(call_id: str, tool: str, /, **args: Any) -> dict[str, Any]:
    return {"id": call_id, "name": tool, "arguments": json.dumps(args)}


# ---------------------------------------------------------------------------
# Streaming
# ---------------------------------------------------------------------------


def _chunk(delta: dict[str, Any] | None = None, finish: str | None = None, usage=None):
    choices = []
    if delta is not None or finish is not None:
        d = delta or {}
        tool_calls = [
            SimpleNamespace(
                index=t.get("index"),
                id=t.get("id"),
                function=SimpleNamespace(
                    name=t.get("name"), arguments=t.get("arguments")
                ),
            )
            for t in d.get("tool_calls", [])
        ] or None
        choices.append(
            SimpleNamespace(
                index=0,
                delta=SimpleNamespace(
                    content=d.get("content"),
                    reasoning_content=d.get("reasoning"),
                    tool_calls=tool_calls,
                ),
                finish_reason=finish,
            )
        )
    return SimpleNamespace(choices=choices, usage=usage)


class _FakeStream:
    def __init__(self, chunks: list[Any], fail_after: int | None = None) -> None:
        self.chunks = chunks
        self.fail_after = fail_after
        self.closed = False

    def __aiter__(self):
        return self._gen()

    async def _gen(self):
        for i, c in enumerate(self.chunks):
            if self.fail_after is not None and i == self.fail_after:
                # The HTTP library the installed SDK uses (httpx2 for newer
                # ones: with only httpx's error in the list, this passed
                # while a real drop ended the agent's run).
                import importlib

                try:
                    http = importlib.import_module("httpx2")
                except ImportError:
                    http = importlib.import_module("httpx")
                raise http.ReadError("connection dropped mid-stream")
            yield c

    async def close(self) -> None:
        self.closed = True


def _client_with(create) -> LMStudioClient:
    client = LMStudioClient()
    client._make_client = lambda: SimpleNamespace(  # type: ignore[method-assign]
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))
    )
    client._model = "m"
    return client


STREAM = [
    _chunk({"reasoning": "Two "}),
    _chunk({"reasoning": "facets."}),
    _chunk({"content": "Hiring "}),
    _chunk({"content": "now."}),
    _chunk(
        {"tool_calls": [{"index": 0, "id": "call_a", "name": "hire", "arguments": ""}]}
    ),
    _chunk({"tool_calls": [{"index": 0, "arguments": '{"name": "E'}]}),
    _chunk(
        {
            "tool_calls": [
                {"index": 1, "id": "call_b", "name": "hire", "arguments": '{"name"'}
            ]
        }
    ),
    _chunk({"tool_calls": [{"index": 0, "arguments": 'ng"}'}]}),
    _chunk({"tool_calls": [{"index": 1, "arguments": ': "Docs"}'}]}),
    _chunk(finish="tool_calls"),
    _chunk(usage=SimpleNamespace(prompt_tokens=120, completion_tokens=30)),
]


async def test_stream_reassembles_reply_and_reports_deltas() -> None:
    seen_requests: list[dict[str, Any]] = []
    stream = _FakeStream(STREAM)

    async def create(**kwargs):
        seen_requests.append(kwargs)
        return stream

    deltas: list[dict[str, Any]] = []
    result = await _client_with(create).chat(
        [{"role": "user", "content": "go"}], on_delta=deltas.append, lane="worker"
    )
    assert result["content"] == "Hiring now."
    assert result["reasoning"] == "Two facets."
    assert [
        (t["id"], t["name"], json.loads(t["arguments"])) for t in result["tool_calls"]
    ] == [
        ("call_a", "hire", {"name": "Eng"}),
        ("call_b", "hire", {"name": "Docs"}),
    ]
    assert result["finish_reason"] == "tool_calls"
    assert result["usage"] == {
        "prompt_tokens": 120,
        "completion_tokens": 30,
        "cached_tokens": 0,
    }
    assert seen_requests[0]["stream"] is True
    assert seen_requests[0]["stream_options"] == {"include_usage": True}
    assert deltas[0] == {"type": "reset"}
    assert {"type": "tool_name", "index": 1, "name": "hire"} in deltas
    assert "".join(d["text"] for d in deltas if d["type"] == "content") == "Hiring now."
    assert stream.closed, "the HTTP stream must be released"
    print("[stream_reassembles_reply_and_reports_deltas] OK")


async def test_stream_tolerates_missing_index_and_id() -> None:
    chunks = [
        _chunk({"tool_calls": [{"name": "complete", "arguments": '{"rep'}]}),
        _chunk({"tool_calls": [{"arguments": 'ort": "ok"}'}]}),
        _chunk(finish="tool_calls"),
    ]

    async def create(**kwargs):
        return _FakeStream(chunks)

    result = await _client_with(create).chat(
        [{"role": "user", "content": "x"}], on_delta=lambda d: None, lane="worker"
    )
    assert len(result["tool_calls"]) == 1
    call = result["tool_calls"][0]
    assert call["name"] == "complete" and json.loads(call["arguments"]) == {
        "report": "ok"
    }
    assert call["id"].startswith("call_"), "a missing id gets generated"
    print("[stream_tolerates_missing_index_and_id] OK")


async def test_stream_falls_back_when_server_rejects_stream_options() -> None:
    import httpx
    from openai import BadRequestError

    calls: list[dict[str, Any]] = []

    async def create(**kwargs):
        calls.append(kwargs)
        if "stream_options" in kwargs:
            request = httpx.Request("POST", "http://x/v1/chat/completions")
            response = httpx.Response(400, request=request)
            raise BadRequestError(
                "Unrecognized request argument: stream_options",
                response=response,
                body=None,
            )
        return _FakeStream(STREAM[:4] + [_chunk(finish="stop")])

    client = _client_with(create)
    result = await client.chat(
        [{"role": "user", "content": "x"}], on_delta=lambda d: None, lane="worker"
    )
    assert result["content"] == "Hiring now."
    assert "stream_options" not in calls[-1]
    await client.chat(
        [{"role": "user", "content": "x"}], on_delta=lambda d: None, lane="worker"
    )
    assert "stream_options" not in calls[-1], "remembered: don't ask again"
    print("[stream_falls_back_when_server_rejects_stream_options] OK")


async def test_stream_retry_after_mid_stream_drop_resets_live_view() -> None:
    attempts = {"n": 0}

    async def create(**kwargs):
        attempts["n"] += 1
        return _FakeStream(STREAM, fail_after=3 if attempts["n"] == 1 else None)

    import taskgenie.llm as llm_module

    real_sleep = llm_module.asyncio.sleep

    async def no_sleep(_s):
        await real_sleep(0)

    llm_module.asyncio.sleep = no_sleep  # type: ignore[assignment]
    try:
        hub = LiveHub()
        hub.begin("a1", "A")
        result = await _client_with(create).chat(
            [{"role": "user", "content": "x"}],
            on_delta=lambda d: hub.delta("a1", d),
            lane="worker",
        )
    finally:
        llm_module.asyncio.sleep = real_sleep  # type: ignore[assignment]
    assert attempts["n"] == 2
    assert result["content"] == "Hiring now."
    # The partial text from the failed attempt was cleared, not duplicated.
    assert hub.snapshot("a1")["content"] == "Hiring now."
    print("[stream_retry_after_mid_stream_drop_resets_live_view] OK")


async def test_non_streaming_captures_reasoning_and_missing_ids() -> None:
    msg = SimpleNamespace(
        content="hi",
        reasoning_content="thinking",
        tool_calls=[
            SimpleNamespace(
                id=None, function=SimpleNamespace(name="complete", arguments="{}")
            )
        ],
    )

    async def create(**kwargs):
        assert "stream" not in kwargs
        return SimpleNamespace(
            choices=[SimpleNamespace(message=msg, finish_reason="tool_calls")],
            usage=SimpleNamespace(prompt_tokens=5, completion_tokens=2),
        )

    result = await _client_with(create).chat(
        [{"role": "user", "content": "x"}], lane="worker"
    )
    assert result["reasoning"] == "thinking"
    assert result["tool_calls"][0]["id"].startswith("call_")
    print("[non_streaming_captures_reasoning_and_missing_ids] OK")


# ---------------------------------------------------------------------------
# Live hub + agent integration
# ---------------------------------------------------------------------------


def test_live_hub_buffers_and_isolates_listener_errors() -> None:
    hub = LiveHub()
    seen: list[tuple[str, str]] = []

    def bad(agent_id, delta):
        raise RuntimeError("viewer bug")

    hub.add_listener(bad)
    hub.add_listener(lambda aid, d: seen.append((aid, d["type"])))
    hub.begin("a1", "A")
    hub.delta("a1", {"type": "content", "text": "he"})
    hub.delta("a1", {"type": "content", "text": "llo"})
    hub.delta("a1", {"type": "tool_name", "index": 0, "name": "hire"})
    hub.delta("a1", {"type": "tool_args", "index": 0, "text": "{}"})
    snap = hub.snapshot("a1")
    assert snap["content"] == "hello"
    assert snap["tool_calls"] == [{"index": 0, "name": "hire", "arguments": "{}"}]
    assert hub.active() == ["a1"]
    hub.end("a1")
    hub.delta("a1", {"type": "content", "text": "late"})  # dropped
    assert hub.snapshot("a1") is None and hub.active() == []
    assert seen[0] == ("a1", "begin") and seen[-1] == ("a1", "end")
    print("[live_hub_buffers_and_isolates_listener_errors] OK")


class _StreamingLLM:
    """Scripted LLM that streams its reply through on_delta."""

    def __init__(self, replies: list[dict[str, Any]]) -> None:
        self.replies = replies
        self.messages_seen: list[list[dict[str, Any]]] = []

    async def model_name(self) -> str:
        return "scripted"

    async def chat(self, messages, tools=None, on_delta=None, **_kwargs):
        self.messages_seen.append(list(messages))
        reply = (
            self.replies.pop(0)
            if self.replies
            else {"content": "", "tool_calls": [_tc("z", "complete", report="ok")]}
        )
        if on_delta:
            on_delta({"type": "reset"})
            for word in reply.get("content", "").split(" "):
                on_delta({"type": "content", "text": word + " "})
        if asyncio.iscoroutine(reply.get("wait")):
            await reply["wait"]
        return {
            "content": reply.get("content", ""),
            "tool_calls": reply.get("tool_calls", []),
            "usage": {"prompt_tokens": 3, "completion_tokens": 1},
        }


async def test_agent_streams_into_live_hub(tmp_path: Path) -> None:
    with isolated(tmp_path):
        agent_module.LLM = _StreamingLLM(
            [
                {
                    "content": "working on it",
                    "tool_calls": [_tc("c", "complete", report="r")],
                }
            ]
        )
        seen: list[dict[str, Any]] = []

        def listener(aid: str, d: dict[str, Any]) -> None:
            seen.append(d)

        LIVE.add_listener(listener)
        try:
            a = Agent(name="W", role_type="worker", system_prompt="w")
            result = await a.run("task")
        finally:
            LIVE.remove_listener(listener)
        assert result.kind == "done"
        kinds = [d["type"] for d in seen]
        assert kinds[0] == "begin" and kinds[-1] == "end"
        assert (
            "".join(d.get("text", "") for d in seen if d["type"] == "content").strip()
            == "working on it"
        )
    print("[agent_streams_into_live_hub] OK")


# ---------------------------------------------------------------------------
# Agent controls
# ---------------------------------------------------------------------------


async def test_user_message_is_delivered_at_the_next_turn(tmp_path: Path) -> None:
    with isolated(tmp_path):
        gate = asyncio.Event()
        llm = _StreamingLLM(
            [
                {
                    "content": "first",
                    "tool_calls": [_tc("a", "list_workspace")],
                    "wait": gate.wait(),
                },
                {
                    "content": "second",
                    "tool_calls": [_tc("b", "complete", report="done")],
                },
            ]
        )
        agent_module.LLM = llm
        rec = BUS.subscribe()
        try:
            a = Agent(name="W", role_type="worker", system_prompt="w")
            task = asyncio.create_task(a.run("task"))
            await asyncio.sleep(0.02)
            a.post_user_message("use pygame")  # arrives mid-turn
            assert a.inbox and a.inbox[0]["text"] == "use pygame"
            gate.set()
            await task
        finally:
            events = []
            while not rec.empty():
                events.append(rec.get_nowait())
            BUS.unsubscribe(rec)
        assert a.inbox == []
        second_call = llm.messages_seen[1]
        assert second_call[-1]["role"] == "user"
        assert "use pygame" in second_call[-1]["content"]
        assert "supervising this run" in second_call[-1]["content"]
        um = [e for e in events if e.kind == "user_message"]
        assert [e.data["delivered"] for e in um] == [False, True]
    print("[user_message_is_delivered_at_the_next_turn] OK")


async def test_pause_holds_at_the_turn_boundary_until_resume(tmp_path: Path) -> None:
    with isolated(tmp_path):
        llm = _StreamingLLM(
            [
                {"content": "one", "tool_calls": [_tc("a", "list_workspace")]},
                {"content": "two", "tool_calls": [_tc("b", "complete", report="done")]},
            ]
        )
        agent_module.LLM = llm
        a = Agent(name="W", role_type="worker", system_prompt="w")
        a.pause()
        task = asyncio.create_task(a.run("task"))
        await asyncio.sleep(0.05)
        assert not llm.messages_seen, "a paused agent must not call the LLM"
        assert not task.done()
        a.resume()
        result = await asyncio.wait_for(task, 2)
        assert result.kind == "done" and len(llm.messages_seen) == 2
    print("[pause_holds_at_the_turn_boundary_until_resume] OK")


async def test_cancel_while_paused_interrupts(tmp_path: Path) -> None:
    with isolated(tmp_path):
        agent_module.LLM = _StreamingLLM([])
        a = Agent(name="W", role_type="worker", system_prompt="w")
        a.pause()
        task = asyncio.create_task(a.run("task"))
        await asyncio.sleep(0.02)
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task
        assert a.status == "interrupted"
    print("[cancel_while_paused_interrupts] OK")


def test_fire_by_user_tells_the_parent(tmp_path: Path) -> None:
    with isolated(tmp_path):
        boss = Agent(name="Boss", role_type="manager", system_prompt="b")
        kid = Agent(
            name="Kid", role_type="worker", system_prompt="k", parent=boss, depth=1
        )
        boss.children.append(kid)
        result = kid.fire_by_user("wrong approach")
        assert "Fired Kid" in result
        assert kid.status == "fired"
        assert (
            "wrong approach" in boss.inbox[0]["text"]
            and kid.id in boss.inbox[0]["text"]
        )
        assert "already fired" in kid.fire_by_user("again")
        ceo = Agent(name="CEO", role_type="ceo", system_prompt="c")
        try:
            ceo.fire_by_user("x")
            raise AssertionError("the CEO must not be fireable")
        except ValueError:
            pass
    print("[fire_by_user_tells_the_parent] OK")


def test_inbox_survives_snapshot_and_rehydrate(tmp_path: Path) -> None:
    with isolated(tmp_path):
        a = Agent(name="W", role_type="worker", system_prompt="w")
        a.status = "working"  # (idle, it would be woken to answer)
        a.post_user_message("remember this")
        d = json.loads(json.dumps(a.to_dict()))
        Agent.bulk_load({a.id: d})
        b = current_org().agents[a.id]
        assert [m["text"] for m in b.inbox] == ["remember this"]
        assert b.paused is False
    print("[inbox_survives_snapshot_and_rehydrate] OK")


# ---------------------------------------------------------------------------
# Session tagging + event log filtering
# ---------------------------------------------------------------------------


async def test_events_are_tagged_with_their_session(tmp_path: Path) -> None:
    async def emit(sid: str | None) -> Event:
        if sid:
            SESSION_ID.set(sid)

        async def inner() -> Event:  # a child task inherits the context
            return Event("narrate", "a", "A")

        return await asyncio.create_task(inner())

    assert (await asyncio.create_task(emit("s1"))).session_id == "s1"
    assert (await asyncio.create_task(emit(None))).session_id is None
    ev = Event("narrate", "a", "A", session_id="s2")
    assert belongs_to(ev, "s2") and not belongs_to(ev, "s1")
    assert belongs_to(Event("narrate", "a", "A"), "s1"), "untagged events are accepted"

    path = tmp_path / "events.jsonl"
    logger = JSONLEventLogger(path, session_id="s1")
    logger.start()
    BUS.publish(Event("narrate", "a", "A", data={"text": "mine"}, session_id="s1"))
    BUS.publish(Event("narrate", "a", "A", data={"text": "other"}, session_id="s0"))
    # Untagged: nobody's. With several sessions it would land in every log.
    BUS.publish(Event("narrate", "a", "A", data={"text": "nobody"}, session_id=None))
    await logger.drain()
    await logger.stop()
    rows = read_events(path)
    assert [r["data"]["text"] for r in rows] == ["mine"]
    assert rows[0]["session_id"] == "s1"
    print("[events_are_tagged_with_their_session] OK")


# ---------------------------------------------------------------------------
# View model
# ---------------------------------------------------------------------------


def _ev(kind: str, aid: str = "w", name: str = "W", **data: Any) -> Event:
    return Event(kind, aid, name, data=data)


def test_view_model_attribution_and_changes() -> None:
    vm = ViewModel("s1")
    vm.apply(_ev("spawn", "ceo", "CEO", role_type="ceo", depth=0))
    vm.apply(_ev("spawn", role_type="worker", depth=1, parent_id="ceo"))
    first = vm.take_changes()
    assert first and {a["id"] for a in first["agents"]} == {"ceo", "w"}
    assert vm.take_changes() is None, "no changes, no patch"

    vm.apply(
        _ev(
            "tool_call",
            tool="write_workspace",
            args={"path": "./src//game.py", "content": "x"},
        )
    )
    vm.apply(
        _ev("tool_result", tool="write_workspace", result="wrote (created) 1 chars")
    )
    vm.apply(
        _ev(
            "tool_call", tool="write_workspace", args={"path": "dup.py", "content": "x"}
        )
    )
    vm.apply(
        _ev(
            "tool_result",
            tool="write_workspace",
            result="ERROR: workspace/dup.py already exists.",
        )
    )
    vm.apply(
        _ev(
            "tool_call",
            tool="copy_to_workspace",
            args={"scratch_path": "a", "workspace_path": "bin/x"},
        )
    )
    vm.apply(_ev("tool_result", tool="copy_to_workspace", result="copied 3 bytes"))
    files = vm.file_attribution()
    assert set(files) == {"src/game.py", "bin/x"}, files
    assert files["src/game.py"][0]["agent_name"] == "W"

    vm.apply(_ev("user_message", text="hi", delivered=False))
    vm.apply(_ev("control", action="pause"))
    assert vm.agents["w"].inbox_pending == 1 and vm.agents["w"].paused
    vm.apply(_ev("user_message", text="hi", delivered=True))
    vm.apply(_ev("control", action="resume"))
    assert vm.agents["w"].inbox_pending == 0 and not vm.agents["w"].paused

    vm.apply(
        Event("story", "narrator", "Narrator", data={"text": "Middle management."})
    )
    vm.apply(
        Event(
            "prompt",
            "session",
            "Session",
            data={"action": "open", "prompt": {"id": "p1", "kind": "followup"}},
        )
    )
    assert vm.session_json()["prompt"]["id"] == "p1"
    vm.apply(
        Event(
            "prompt",
            "session",
            "Session",
            data={"action": "close", "prompt": {"id": "p0"}},
        )
    )
    assert vm.prompt is not None, "closing a different prompt doesn't clear this one"
    vm.apply(
        Event(
            "prompt",
            "session",
            "Session",
            data={"action": "close", "prompt": {"id": "p1"}},
        )
    )
    assert vm.prompt is None
    changes = vm.take_changes()
    assert changes["session"]["story"][0]["text"] == "Middle management."
    assert any(e["agent_id"] == "w" for e in changes["log"])
    print("[view_model_attribution_and_changes] OK")


def test_view_model_ignores_other_sessions_and_replays() -> None:
    vm = ViewModel("s1")
    vm.apply(Event("spawn", "a", "A", data={"role_type": "ceo"}, session_id="s0"))
    assert vm.agents == {}
    rows = [
        {
            "kind": "spawn",
            "agent_id": "c",
            "agent_name": "CEO",
            "ts": 1.0,
            "data": {"role_type": "ceo", "depth": 0},
        },
        {
            "kind": "state",
            "agent_id": "c",
            "agent_name": "CEO",
            "ts": 2.0,
            "data": {"status": "working", "task": "t"},
        },
        {
            "kind": "llm_call",
            "agent_id": "c",
            "agent_name": "CEO",
            "ts": 3.0,
            "data": {"prompt_tokens": 10, "completion_tokens": 2},
        },
        {
            "kind": "state",
            "agent_id": "c",
            "agent_name": "CEO",
            "ts": 4.0,
            "data": {"status": "done"},
        },
    ]
    assert ViewModel.replay(rows, "x", until=2).agents["c"].status == "working"
    full = ViewModel.replay(rows, "x")
    assert full.agents["c"].status == "done" and full.prompt_tokens == 10
    print("[view_model_ignores_other_sessions_and_replays] OK")


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------


async def test_prompt_broker_first_reply_wins() -> None:
    broker = PromptBroker()
    events = BUS.subscribe()
    try:
        task = asyncio.create_task(
            broker.ask("question", {"question": "X?", "options": ["a", "b"]})
        )
        await asyncio.sleep(0)
        p = broker.pending
        assert p is not None and p.kind == "question"
        assert not broker.reply("stale-id", "nope")
        assert broker.reply(p.id, "a")
        assert not broker.reply(p.id, "b"), "second reply is ignored"
        assert await task == "a"
        assert broker.pending is None
        kinds = []
        while not events.empty():
            e = events.get_nowait()
            if e.kind == "prompt":
                kinds.append(e.data["action"])
        assert kinds == ["open", "close"]
        try:
            broker.reply(None, "x")
        except Exception as e:
            raise AssertionError(
                f"reply with nothing pending must be a no-op, got {e}"
            ) from e
    finally:
        BUS.unsubscribe(events)
    print("[prompt_broker_first_reply_wins] OK")


def test_interpret_terminal_line() -> None:
    q = Prompt("question", {"options": ["Desktop", "Browser"]})
    assert interpret_terminal_line(q, "2") == (True, "Browser")
    assert interpret_terminal_line(q, "7") == (True, "7")
    assert interpret_terminal_line(q, "  ") == (False, None), (
        "a stray Enter isn't an answer"
    )
    assert interpret_terminal_line(q, "abandon") == (True, None)
    assert interpret_terminal_line(q, None) == (True, None)  # EOF
    f = Prompt("followup", {})
    assert interpret_terminal_line(f, "/done") == (True, "/done")
    assert interpret_terminal_line(f, "exit") == (True, "exit"), (
        "only question/blocker treat words as abandon"
    )
    print("[interpret_terminal_line] OK")


# ---------------------------------------------------------------------------
# Security helpers
# ---------------------------------------------------------------------------


def test_security_helpers(tmp_path: Path) -> None:
    nets = parse_networks("private")
    for ip in (
        "127.0.0.1",
        "192.168.1.20",
        "10.8.0.3",
        "172.20.1.1",
        "100.101.102.103",
        "::1",
        "::ffff:192.168.1.5",
        "fd12::1",
    ):
        assert address_allowed(ip, nets), ip
    for ip in ("8.8.8.8", "2001:4860::1", "::ffff:8.8.8.8", "", None, "not-an-ip"):
        assert not address_allowed(ip, nets), ip
    assert address_allowed("203.0.113.9", parse_networks("private, 203.0.113.0/24"))
    try:
        parse_networks("10.0.0.0/33")
        raise AssertionError("a bad CIDR must be rejected")
    except ValueError:
        pass
    assert valid_session_id("2026-12-03-build-a-game-ab12")
    for bad in ("../x", "a/b", "..", "", "a\\b", ".hidden"):
        assert not valid_session_id(bad), bad
    assert origin_matches("http://127.0.0.1:8765", "127.0.0.1:8765", "http")
    assert not origin_matches("http://evil.example", "127.0.0.1:8765", "http")
    assert not origin_matches(None, "127.0.0.1:8765", "http")

    token = load_or_create_token(tmp_path)
    assert len(token) >= 24 and load_or_create_token(tmp_path) == token, "persisted"
    print("[security_helpers] OK")


def test_projects_root_avoids_the_package_dir(tmp_path: Path) -> None:
    saved = os.environ.get(PROJECTS_ROOT_ENV)
    try:
        package_dir = Path(agent_module.__file__).resolve().parent
        os.environ[PROJECTS_ROOT_ENV] = str(package_dir)
        root = _projects_root()
        assert root != package_dir and root.name.endswith("-projects"), root
        os.environ[PROJECTS_ROOT_ENV] = str(tmp_path / "TaskGenie")
        assert _projects_root() == (tmp_path / "TaskGenie").resolve()
    finally:
        if saved is None:
            os.environ.pop(PROJECTS_ROOT_ENV, None)
        else:
            os.environ[PROJECTS_ROOT_ENV] = saved
    print("[projects_root_avoids_the_package_dir] OK")


def test_markdown_is_safe_and_renders_tables() -> None:
    out = render_markdown(
        "| a |\n|---|\n| 1 |\n\n[x](javascript:alert(1)) <img src=x onerror=alert(1)>"
    )
    assert "<table>" in out
    assert "javascript:" not in out.split("href=")[-1] if "href=" in out else True
    assert "<img" not in out, "raw HTML must be escaped"
    print("[markdown_is_safe_and_renders_tables] OK")


def test_stats_to_dict_is_json_safe(tmp_path: Path) -> None:
    """Regression: dataclasses.asdict turned Counter fields into tuple-keyed
    garbage, so `taskgenie --json` crashed whenever an agent used a tool."""
    path = tmp_path / "events.jsonl"
    rows = [
        {
            "kind": "spawn",
            "agent_id": "a",
            "agent_name": "A",
            "ts": 1.0,
            "data": {"role_type": "worker"},
        },
        {
            "kind": "tool_call",
            "agent_id": "a",
            "agent_name": "A",
            "ts": 2.0,
            "data": {"tool": "write_workspace"},
        },
        {
            "kind": "tool_call",
            "agent_id": "a",
            "agent_name": "A",
            "ts": 3.0,
            "data": {"tool": "write_workspace"},
        },
    ]
    path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    d = json.loads(json.dumps(stats_to_dict(stats_compute(path))))
    assert d["agents"]["a"]["tool_calls"] == {"write_workspace": 2}
    print("[stats_to_dict_is_json_safe] OK")


def test_coalesce_deltas() -> None:
    out = coalesce_deltas(
        [
            {"type": "content", "text": "a"},
            {"type": "content", "text": "b"},
            {"type": "tool_args", "index": 0, "text": "{"},
            {"type": "tool_args", "index": 1, "text": "["},
            {"type": "tool_args", "index": 1, "text": "]"},
            {"type": "end"},
        ]
    )
    assert out == [
        {"type": "content", "text": "ab"},
        {"type": "tool_args", "index": 0, "text": "{"},
        {"type": "tool_args", "index": 1, "text": "[]"},
        {"type": "end"},
    ]
    print("[coalesce_deltas] OK")


# ---------------------------------------------------------------------------
# Server
# ---------------------------------------------------------------------------


class _FakeActive:
    def __init__(self, session_id: str) -> None:
        self.session_id = session_id
        self.running = True
        self.hold: str | None = None  # (not paused)
        self.finishing = 0
        self.jobs = 0
        self.org = Org(session_id)
        self.session = SimpleNamespace(
            session_id=session_id,
            name=f"task {session_id}",
            data=SimpleNamespace(task=f"task {session_id}", started_at=""),
        )

    async def call(self, fn):
        """As ActiveSession.call for a session on this loop: in its context."""
        if not self.running:
            raise RuntimeError("This session isn't running.")
        token = SESSION_ID.set(self.session_id)
        try:
            return fn()
        finally:
            SESSION_ID.reset(token)


class _FakeManager:
    """Just enough of SessionManager for the hub and server."""

    def __init__(self) -> None:
        self.sessions: dict[str, _FakeActive] = {}
        self.max_sessions = 1
        self.listeners: list[Any] = []
        self.started: list[tuple[str, str | None]] = []

    def add_running(self, session_id: str) -> _FakeActive:
        self.sessions[session_id] = _FakeActive(session_id)
        return self.sessions[session_id]

    @property
    def busy(self) -> bool:
        return bool(self.running())

    def get(self, session_id):
        return self.sessions.get(session_id) if session_id else None

    def running(self):
        return [a for a in self.sessions.values() if a.running]

    def is_running(self, session_id) -> bool:
        active = self.get(session_id)
        return active is not None and active.running

    def add_listener(self, fn) -> None:
        self.listeners.append(fn)

    def start_new(self, task: str, project: str | None = None):
        if len(self.running()) >= self.max_sessions:
            raise RuntimeError("a session is already running")
        self.started.append((task, project))
        return self.add_running("s-new")

    def resume(self, sid):
        raise FileNotFoundError(f"no session: {sid}")

    async def resume_async(self, sid):
        return self.resume(sid)

    async def stop(self, session_id):
        if session_id in self.sessions:
            self.sessions[session_id].running = False

    async def shutdown(self):
        for sid in list(self.sessions):
            await self.stop(sid)


@contextlib.asynccontextmanager
async def web_client(manager: Any, mode: str = "serve", networks: str = "private"):
    broker = PromptBroker()
    hub = WebHub(manager, broker, mode=mode, server_info={"version": "test"})
    await hub.start()
    app = WebApp(hub, token=TOKEN, networks=parse_networks(networks), tls=False)
    client = TestClient(TestServer(app.app))
    await client.start_server()
    try:
        yield client, hub, broker
    finally:
        await client.close()
        await hub.stop()


def _origin(client: TestClient) -> str:
    return f"http://{client.host}:{client.port}"


async def _sign_in(client: TestClient) -> None:
    r = await client.get(f"/?token={TOKEN}", allow_redirects=False)
    # A same-site refresh, not a redirect (a cross-site redirect wouldn't
    # carry the SameSite=Strict cookie), to the URL without the token.
    assert r.status == 200
    body = await r.text()
    assert 'http-equiv="refresh" content="0;url=/"' in body and TOKEN not in body
    assert cookie_name(TOKEN) in r.headers.get("Set-Cookie", "")
    assert (
        "HttpOnly" in r.headers["Set-Cookie"]
        and "SameSite=Strict" in r.headers["Set-Cookie"]
    )


async def test_server_auth_and_headers(tmp_path: Path) -> None:
    with isolated(tmp_path):
        async with web_client(_FakeManager()) as (client, _hub, _broker):
            r = await client.get("/")
            assert r.status == 401 and "locked" in (await r.text()).lower()
            assert (await client.get("/api/server")).status == 401
            assert (await client.get("/static/js/app.js")).status == 401
            assert (await client.get("/?token=wrong")).status == 401
            await _sign_in(client)
            r = await client.get("/")
            assert r.status == 200 and '<div id="app">' in await r.text()
            assert "default-src 'self'" in r.headers["Content-Security-Policy"]
            assert r.headers["X-Frame-Options"] == "DENY"
            r = await client.get("/api/server")
            assert (await r.json())["mode"] == "serve" and r.headers[
                "Cache-Control"
            ] == "no-store"
            assert (await client.get("/static/js/app.js")).status == 200
    print("[server_auth_and_headers] OK")


async def test_server_rejects_disallowed_networks(tmp_path: Path) -> None:
    with isolated(tmp_path):
        async with web_client(_FakeManager(), networks="10.0.0.0/8") as (
            client,
            _hub,
            _broker,
        ):
            r = await client.get(f"/?token={TOKEN}")
            assert r.status == 403
    print("[server_rejects_disallowed_networks] OK")


async def test_websocket_origin_and_commands(tmp_path: Path) -> None:
    with isolated(tmp_path):
        manager = _FakeManager()
        async with web_client(manager) as (client, _hub, _broker):
            await _sign_in(client)
            try:
                await client.ws_connect(
                    "/ws", headers={"Origin": "http://evil.example"}
                )
                raise AssertionError("cross-origin WebSocket must be refused")
            except Exception as e:  # noqa: BLE001
                assert "403" in str(e), e
            ws = await client.ws_connect("/ws", headers={"Origin": _origin(client)})
            snap = await ws.receive_json(timeout=5)
            assert snap["t"] == "snapshot" and snap["server"]["mode"] == "serve"

            async def request(msg: dict[str, Any]) -> dict[str, Any]:
                msg = {**msg, "id": request.n}
                request.n += 1
                await ws.send_json(msg)
                while True:
                    reply = await ws.receive_json(timeout=5)
                    if reply.get("t") == "ack" and reply.get("id") == msg["id"]:
                        return reply

            request.n = 1
            assert not (await request({"t": "reply", "prompt_id": "x", "text": "hi"}))[
                "ok"
            ]
            assert not (
                await request({"t": "agent_message", "agent_id": "a", "text": "x"})
            )["ok"]
            assert not (await request({"t": "bogus"}))["ok"]
            bad = await request({"t": "resume_session", "session_id": "../etc"})
            assert not bad["ok"] and "Invalid" in bad["error"], bad
            ok = await request(
                {"t": "start_session", "task": "  build it  ", "project": ""}
            )
            assert ok["ok"] and manager.started == [("build it", None)]
            again = await request({"t": "start_session", "task": "another"})
            assert not again["ok"] and "already running" in again["error"]
            await ws.close()
    print("[websocket_origin_and_commands] OK")


async def test_run_mode_refuses_session_management(tmp_path: Path) -> None:
    with isolated(tmp_path):
        async with web_client(_FakeManager(), mode="run") as (client, _hub, _broker):
            await _sign_in(client)
            ws = await client.ws_connect("/ws", headers={"Origin": _origin(client)})
            await ws.receive_json(timeout=5)
            await ws.send_json({"t": "start_session", "task": "x", "id": 1})
            while True:
                reply = await ws.receive_json(timeout=5)
                if reply.get("t") == "ack":
                    break
            assert not reply["ok"] and "--serve" in reply["error"]
            await ws.close()
    print("[run_mode_refuses_session_management] OK")


async def test_workspace_endpoints_are_safe(tmp_path: Path) -> None:
    with isolated(tmp_path):
        session = Session.create("files task")
        (session.project_dir / "src").mkdir(parents=True, exist_ok=True)
        (session.project_dir / "src" / "game.py").write_bytes(b"print('hi')\n")
        (session.project_dir / "page.html").write_text(
            "<script>alert(1)</script>", encoding="utf-8"
        )
        (session.project_dir / "blob.bin").write_bytes(b"\x00\x01\x02")
        (tmp_path / "secret.txt").write_text("top secret", encoding="utf-8")
        session.save()
        sid = session.session_id
        async with web_client(_FakeManager()) as (client, _hub, _broker):
            await _sign_in(client)
            files = await (await client.get(f"/api/workspace?session={sid}")).json()
            assert {f["path"] for f in files["files"]} == {
                "src/game.py",
                "page.html",
                "blob.bin",
            }
            text = await (
                await client.get(f"/api/workspace/file?session={sid}&path=src/game.py")
            ).json()
            assert text["text"] == "print('hi')\n" and not text["binary"]
            binary = await (
                await client.get(f"/api/workspace/file?session={sid}&path=blob.bin")
            ).json()
            assert binary["binary"] and binary["text"] is None
            for escape in ("../secret.txt", "../../secret.txt", "/etc/passwd"):
                r = await client.get(f"/api/workspace/file?session={sid}&path={escape}")
                assert r.status == 404, (escape, r.status)
            r = await client.get(
                f"/api/workspace/download?session={sid}&path=page.html"
            )
            assert r.status == 200
            assert r.headers["Content-Type"].startswith("application/octet-stream")
            assert r.headers["Content-Disposition"].startswith("attachment")
            assert "sandbox" in r.headers["Content-Security-Policy"]
            assert r.headers["X-Content-Type-Options"] == "nosniff"
            r = await client.get(f"/api/export?session={sid}")
            assert r.status == 200 and (await r.read())[:2] == b"PK"
            for bad in ("..%2F..%2Fx", "nope"):
                assert (await client.get(f"/api/sessions/{bad}/view")).status == 404
    print("[workspace_endpoints_are_safe] OK")


async def test_export_is_the_release_folder_when_there_is_one(tmp_path: Path) -> None:
    """Nothing selected: release/ (as <project>-release.zip) if it has files,
    else the whole project; scope= picks one, and `release` 404s without."""
    import io
    import zipfile

    with isolated(tmp_path):
        session = Session.create("release task")
        (session.project_dir / "notes.md").write_text("draft", encoding="utf-8")
        session.save()
        sid = session.session_id
        name = session.project_dir.name

        async def names(r: Any) -> set[str]:
            return set(zipfile.ZipFile(io.BytesIO(await r.read())).namelist())

        async with web_client(_FakeManager()) as (client, _hub, _broker):
            await _sign_in(client)
            r = await client.get(f"/api/export?session={sid}")
            assert r.status == 200 and f"{name}.zip" in r.headers["Content-Disposition"]
            assert await names(r) == {f"{name}/notes.md"}
            assert (
                await client.get(f"/api/export?session={sid}&scope=release")
            ).status == 404
            # An empty release/ is no release.
            (session.project_dir / "release").mkdir()
            r = await client.get(f"/api/export?session={sid}")
            assert f"{name}.zip" in r.headers["Content-Disposition"]
            (session.project_dir / "release" / "app.py").write_text(
                "x", encoding="utf-8"
            )
            for query in ("", "&scope=release"):
                r = await client.get(f"/api/export?session={sid}{query}")
                assert r.status == 200
                assert f"{name}-release.zip" in r.headers["Content-Disposition"]
                assert await names(r) == {"release/app.py"}, query
            r = await client.get(f"/api/export?session={sid}&scope=all")
            assert f"{name}.zip" in r.headers["Content-Disposition"]
            assert await names(r) == {f"{name}/notes.md", f"{name}/release/app.py"}
    print("[export_is_the_release_folder_when_there_is_one] OK")


async def test_downloads_have_no_size_cap_and_say_why_they_cant(tmp_path: Path) -> None:
    """A 1.6 GB release (audio) came back as "release.txt": the export's
    500 MB cap (and the 200 MB one on a file) answered with an error the
    browser saved as a file. Exports are streamed as they're zipped (already
    compressed files stored), files sent whole whatever their size, and
    check=1 answers first, as JSON, so the UI says why one can't be had."""
    import io
    import zipfile

    from taskgenie.web import server as server_module

    assert not hasattr(server_module, "EXPORT_LIMIT")
    assert not hasattr(server_module, "DOWNLOAD_LIMIT")
    with isolated(tmp_path):
        session = Session.create("big release task")
        rel = session.project_dir / "release"
        rel.mkdir(parents=True)
        big = os.urandom(3 << 20)  # (more than the zip's 1 MB write buffer)
        (rel / "stems.zip").write_bytes(big)
        (rel / "notes.md").write_text("hello " * 1000, encoding="utf-8")
        session.save()
        sid = session.session_id
        name = session.project_dir.name
        async with web_client(_FakeManager()) as (client, _hub, _broker):
            await _sign_in(client)
            listing = await (await client.get(f"/api/workspace?session={sid}")).json()
            assert listing["release"] is True
            r = await client.get(f"/api/export?session={sid}&check=1")
            assert r.status == 200
            assert await r.json() == {"ok": True, "name": f"{name}-release.zip"}
            r = await client.get(f"/api/export?session={sid}")
            assert r.status == 200 and "Content-Length" not in r.headers  # streamed
            zf = zipfile.ZipFile(io.BytesIO(await r.read()))
            assert zf.read("release/stems.zip") == big
            assert zf.getinfo("release/stems.zip").compress_type == zipfile.ZIP_STORED
            assert zf.getinfo("release/notes.md").compress_type == zipfile.ZIP_DEFLATED
            assert zf.testzip() is None
            r = await client.get(
                f"/api/workspace/download?path=release/stems.zip&session={sid}&check=1"
            )
            assert await r.json() == {"ok": True, "size": len(big)}
            r = await client.get(
                f"/api/workspace/download?path=release/stems.zip&session={sid}"
            )
            assert r.status == 200 and await r.read() == big
            # What can't be had says so before the browser goes to it.
            r = await client.get(
                f"/api/workspace/download?path=gone.wav&session={sid}&check=1"
            )
            assert r.status == 404 and "gone.wav" in await r.text()
            r = await client.get(f"/api/export?session={sid}&scope=all&check=1")
            assert (await r.json())["name"] == f"{name}.zip"
            for f in rel.iterdir():
                f.unlink()
            r = await client.get(f"/api/export?session={sid}&scope=release&check=1")
            assert r.status == 404 and "release" in await r.text()
            listing = await (await client.get(f"/api/workspace?session={sid}")).json()
            assert listing["release"] is False
    print("[downloads_have_no_size_cap_and_say_why_they_cant] OK")


async def test_a_big_workspace_isnt_walked_and_sent_every_poll(tmp_path: Path) -> None:
    """A 380-agent run's project: 7,855 files on Docker Desktop's shared
    folder took 4 s to list, every 4 s per open Files tab, and 1.7 MB went
    to the phone each time. The listing is reused for a while (5x what the
    walk took), and a browser that has it is told "unchanged"."""
    from taskgenie.web import server as server_module

    with isolated(tmp_path):
        session = Session.create("listing task")
        session.project_dir.mkdir(parents=True, exist_ok=True)
        (session.project_dir / "a.txt").write_text("a", encoding="utf-8")
        session.save()
        sid = session.session_id
        saved = server_module.LISTING_MIN_AGE
        server_module.LISTING_MIN_AGE = 0.3
        try:
            async with web_client(_FakeManager()) as (client, _hub, _broker):
                await _sign_in(client)
                url = f"/api/workspace?session={sid}"
                first = await (await client.get(url)).json()
                assert [f["path"] for f in first["files"]] == ["a.txt"]
                version = first["version"]
                same = await (await client.get(f"{url}&since={version}")).json()
                assert same == {"unchanged": True, "version": version}, same
                # Written just now: the listing in hand is reused a moment...
                (session.project_dir / "b.txt").write_text("b", encoding="utf-8")
                again = await (await client.get(f"{url}&since={version}")).json()
                assert again.get("unchanged"), again
                # ...then walked again, and the browser gets the new one.
                await asyncio.sleep(0.4)
                fresh = await (await client.get(f"{url}&since={version}")).json()
                assert [f["path"] for f in fresh["files"]] == ["a.txt", "b.txt"], fresh
                assert fresh["version"] != version
        finally:
            server_module.LISTING_MIN_AGE = saved
    print("[a_big_workspace_isnt_walked_and_sent_every_poll] OK")


async def test_workspace_pictures_are_shown_safely(tmp_path: Path) -> None:
    """The Files tab shows the screenshots agents take: a picture is sent for
    an <img> only if its bytes are a PNG, JPEG, GIF or WebP -- not by its
    name, never an SVG (script) -- with the downloads' sandbox and nosniff."""
    import base64

    from taskgenie.web import server as server_module

    png = base64.b64decode(
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg=="
    )
    with isolated(tmp_path):
        session = Session.create("pictures task")
        shots = session.project_dir / "shots"
        shots.mkdir(parents=True, exist_ok=True)
        (shots / "title.png").write_bytes(png)
        (shots / "photo.jpg").write_bytes(b"\xff\xd8\xff\xe0" + b"\x00" * 64)
        (shots / "fake.png").write_text("<script>alert(1)</script>", encoding="utf-8")
        (shots / "logo.svg").write_text(
            '<svg xmlns="http://www.w3.org/2000/svg"><script>alert(1)</script></svg>',
            encoding="utf-8",
        )
        session.save()
        sid = session.session_id
        async with web_client(_FakeManager()) as (client, _hub, _broker):

            async def kind(path: str) -> Any:
                r = await client.get(f"/api/workspace/file?session={sid}&path={path}")
                return (await r.json())["image"]

            await _sign_in(client)
            assert await kind("shots/title.png") == "png"
            assert await kind("shots/photo.jpg") == "jpeg"
            assert await kind("shots/fake.png") is None
            assert await kind("shots/logo.svg") is None
            r = await client.get(
                f"/api/workspace/image?session={sid}&path=shots/title.png"
            )
            assert r.status == 200 and await r.read() == png
            assert r.headers["Content-Type"] == "image/png"
            assert "Content-Disposition" not in r.headers
            assert "sandbox" in r.headers["Content-Security-Policy"]
            assert r.headers["X-Content-Type-Options"] == "nosniff"
            assert r.headers["Cache-Control"] == "no-store"
            for path in ("shots/fake.png", "shots/logo.svg"):
                r = await client.get(f"/api/workspace/image?session={sid}&path={path}")
                assert r.status == 415, (path, r.status)
            for escape in ("../secret.png", "/etc/passwd"):
                r = await client.get(
                    f"/api/workspace/image?session={sid}&path={escape}"
                )
                assert r.status == 404, (escape, r.status)
            saved = server_module.IMAGE_PREVIEW_LIMIT
            server_module.IMAGE_PREVIEW_LIMIT = 10
            try:
                assert await kind("shots/title.png") is None
                r = await client.get(
                    f"/api/workspace/image?session={sid}&path=shots/title.png"
                )
                assert r.status == 413, r.status
            finally:
                server_module.IMAGE_PREVIEW_LIMIT = saved
    print("[workspace_pictures_are_shown_safely] OK")


# ---------------------------------------------------------------------------
# End to end: a session driven entirely from a WebSocket client
# ---------------------------------------------------------------------------


class _TeamLLM:
    """CEO hires a worker, assigns it, waits, completes; the worker writes a
    file and completes. Streams content through on_delta."""

    def __init__(self) -> None:
        self.turns: dict[str, int] = {}

    async def model_name(self) -> str:
        return "team"

    async def chat(self, messages, tools=None, on_delta=None, **_kwargs):
        sysprompt = messages[0]["content"]
        who = "CEO" if "CEO of TaskGenie" in sysprompt else "Builder"
        n = self.turns.get(who, 0)
        self.turns[who] = n + 1
        if on_delta:
            on_delta({"type": "content", "text": f"{who} turn {n}"})
        # Slow enough that a client watching the CEO sees later turns stream.
        await asyncio.sleep(0.12)
        if who == "CEO":
            results = [
                json.loads(m["content"])
                for m in messages
                if m.get("role") == "tool" and m["content"].startswith("{")
            ]
            if n == 0:
                calls = [
                    _tc(
                        "h",
                        "hire",
                        name="Builder",
                        role_type="worker",
                        role_prompt="build",
                    )
                ]
            elif n == 1:
                aid = next(r["agent_id"] for r in results if "agent_id" in r)
                calls = [_tc("a", "assign", agent_id=aid, task="write main.py")]
            elif n == 2:
                handle = next(r["task_handle"] for r in results if "task_handle" in r)
                calls = [_tc("w", "await_results", task_handles=[handle])]
            else:
                calls = [
                    _tc(
                        "c",
                        "complete",
                        report="# Done\n\n| a | b |\n|---|---|\n| 1 | 2 |",
                    )
                ]
        else:
            calls = (
                [_tc("f", "write_workspace", path="main.py", content="print(1)\n")]
                if n == 0
                else [_tc("d", "complete", report="wrote main.py")]
            )
        return {
            "content": f"{who} turn {n}",
            "tool_calls": calls,
            "usage": {"prompt_tokens": 10, "completion_tokens": 2},
        }


async def test_session_driven_from_a_websocket_client(tmp_path: Path) -> None:
    with isolated(tmp_path):
        agent_module.LLM = _TeamLLM()
        broker = PromptBroker()
        manager = SessionManager(
            broker=broker, console=quiet_console(), options=RunOptions()
        )
        hub = WebHub(manager, broker, mode="serve", server_info={})
        await hub.start()
        app = WebApp(hub, token=TOKEN, networks=parse_networks("private"), tls=False)
        client = TestClient(TestServer(app.app))
        await client.start_server()
        try:
            await _sign_in(client)
            ws = await client.ws_connect("/ws", headers={"Origin": _origin(client)})
            await ws.send_json(
                {"t": "start_session", "task": "make a tiny program", "id": 1}
            )
            agents: dict[str, dict[str, Any]] = {}
            prompt = None
            live_chars = 0
            watched = False
            deadline = time.monotonic() + 15
            while prompt is None and time.monotonic() < deadline:
                msg = await ws.receive_json(timeout=10)
                if msg["t"] == "snapshot" and msg.get("session"):
                    agents.update(msg["session"]["agents"])
                    prompt = msg["session"].get("prompt")
                elif msg["t"] == "patch":
                    for a in msg["agents"]:
                        agents[a["id"]] = a
                    if msg.get("session") and msg["session"].get("prompt"):
                        prompt = msg["session"]["prompt"]
                elif msg["t"] == "live":
                    live_chars += sum(len(d.get("text", "")) for d in msg["deltas"])
                if not watched:
                    ceo = next((a for a in agents.values() if a["role"] == "ceo"), None)
                    if ceo:
                        await ws.send_json({"t": "watch", "agent_id": ceo["id"]})
                        watched = True
            assert prompt is not None and prompt["kind"] == "followup", (
                "session should finish its first turn"
            )
            names = {a["name"]: a["status"] for a in agents.values()}
            assert names == {"CEO": "done", "Builder": "done"}, names
            assert live_chars > 0, "live tokens should stream to a watching client"
            files = await (await client.get("/api/workspace")).json()
            main_py = next(f for f in files["files"] if f["path"] == "main.py")
            assert main_py["writes"][0]["agent_name"] == "Builder"
            server = await (await client.get("/api/server")).json()
            latest = manager.latest
            assert server["busy"] and [r["session_id"] for r in server["running"]] == [
                latest.session_id
            ]

            await ws.send_json({"t": "command", "name": "done", "id": 2})
            assert await asyncio.wait_for(latest.wait(), 10) == 0
            session = Session.load(latest.session_id)
            assert session.data.status == "done"
            rows = read_events(session.events_path)
            assert rows and all(r.get("session_id") == session.session_id for r in rows)
            assert any(
                r["kind"] == "report" and "<table>" in r["data"]["report_html"]
                for r in rows
            )
            view = await (
                await client.get(f"/api/sessions/{session.session_id}/view?until=5")
            ).json()
            assert view["until"] == 5 and view["total"] == len(rows)
            await ws.close()
        finally:
            await manager.shutdown()
            await client.close()
            await hub.stop()
    print("[session_driven_from_a_websocket_client] OK")


async def test_session_manager_runs_one_session_at_a_time(tmp_path: Path) -> None:
    with isolated(tmp_path):
        # A thread's event: the session runs on its own thread and loop.
        gate = threading.Event()

        class _SlowLLM:
            async def model_name(self) -> str:
                return "slow"

            async def chat(self, messages, tools=None, **_kwargs):
                while not gate.is_set():
                    await asyncio.sleep(0.01)
                return {"content": "", "tool_calls": [_tc("c", "complete", report="r")]}

        agent_module.LLM = _SlowLLM()
        events: list[str] = []
        manager = SessionManager(
            broker=None, console=quiet_console(), options=RunOptions(headless=True)
        )
        manager.add_listener(lambda ev, s: events.append(ev))
        first = manager.start_new("first")
        try:
            await asyncio.sleep(0.05)
            assert manager.busy
            try:
                manager.start_new("second")
                raise AssertionError("a second concurrent session must be refused")
            except RuntimeError:
                pass
            gate.set()
            code = await asyncio.wait_for(first.wait(), 5)
        finally:
            await manager.shutdown()
        assert code == 0 and not manager.busy
        assert events == ["starting", "closing", "ended"]
    print("[session_manager_runs_one_session_at_a_time] OK")


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------


async def test_error_turn_offers_a_follow_up(tmp_path: Path) -> None:
    """An error no longer ends an interactive session outright: the user can
    retry from the browser. Ending it there still exits with 1."""
    from taskgenie.runner import SessionRunner
    from tests.helpers import auto_answer

    class _FailingLLM:
        async def model_name(self) -> str:
            return "x"

        async def chat(self, *a, **kw):
            raise RuntimeError("endpoint down")

    with isolated(tmp_path):
        agent_module.LLM = _FailingLLM()
        session = Session.create("error task")
        ceo = Agent(name="CEO", role_type="ceo", system_prompt=CEO_ROLE_PROMPT)
        broker = PromptBroker()
        prompts = auto_answer(broker, [None])
        runner = SessionRunner(
            session,
            ceo,
            broker=broker,
            console=quiet_console(),
            event_logger=None,
            options=RunOptions(),
        )
        code = await runner.run(session.data.task)
        assert code == 1
        assert (
            prompts[0].kind == "followup"
            and "endpoint down" in prompts[0].data["error"]
        )
        assert Session.load(session.session_id).data.status == "error"
    print("[error_turn_offers_a_follow_up] OK")


# ---------------------------------------------------------------------------
# Runner (main)
# ---------------------------------------------------------------------------


async def _async_tests(root: Path) -> None:
    await test_stream_reassembles_reply_and_reports_deltas()
    await test_stream_tolerates_missing_index_and_id()
    await test_stream_falls_back_when_server_rejects_stream_options()
    await test_stream_retry_after_mid_stream_drop_resets_live_view()
    await test_non_streaming_captures_reasoning_and_missing_ids()
    for name in (
        "stream",
        "msg",
        "pause",
        "cancel",
        "tag",
        "auth",
        "nets",
        "ws",
        "runmode",
        "files",
        "e2e",
        "one",
        "error",
    ):
        (root / name).mkdir()
    await test_agent_streams_into_live_hub(root / "stream")
    await test_user_message_is_delivered_at_the_next_turn(root / "msg")
    await test_pause_holds_at_the_turn_boundary_until_resume(root / "pause")
    await test_cancel_while_paused_interrupts(root / "cancel")
    await test_events_are_tagged_with_their_session(root / "tag")
    await test_prompt_broker_first_reply_wins()
    await test_server_auth_and_headers(root / "auth")
    await test_server_rejects_disallowed_networks(root / "nets")
    await test_websocket_origin_and_commands(root / "ws")
    await test_run_mode_refuses_session_management(root / "runmode")
    await test_workspace_endpoints_are_safe(root / "files")
    await test_workspace_pictures_are_shown_safely(root / "pictures")
    await test_export_is_the_release_folder_when_there_is_one(root / "release")
    await test_downloads_have_no_size_cap_and_say_why_they_cant(root / "big-release")
    await test_a_big_workspace_isnt_walked_and_sent_every_poll(root / "listing")
    await test_session_driven_from_a_websocket_client(root / "e2e")
    await test_session_manager_runs_one_session_at_a_time(root / "one")
    await test_error_turn_offers_a_follow_up(root / "error")


def _sync_tests(root: Path) -> None:
    test_live_hub_buffers_and_isolates_listener_errors()
    for name in ("fire", "inbox", "sec", "proj", "stats"):
        (root / name).mkdir()
    test_fire_by_user_tells_the_parent(root / "fire")
    test_inbox_survives_snapshot_and_rehydrate(root / "inbox")
    test_view_model_attribution_and_changes()
    test_view_model_ignores_other_sessions_and_replays()
    test_interpret_terminal_line()
    test_security_helpers(root / "sec")
    test_projects_root_avoids_the_package_dir(root / "proj")
    test_markdown_is_safe_and_renders_tables()
    test_stats_to_dict_is_json_safe(root / "stats")
    test_coalesce_deltas()


def main() -> int:
    root = Path(tempfile.mkdtemp(prefix="tg-web-"))
    asyncio.run(_async_tests(root))
    _sync_tests(root)
    print("\nAll web UI tests passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
