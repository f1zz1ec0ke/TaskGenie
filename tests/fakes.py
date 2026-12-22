"""Stand-ins used by several test files: scripted models for agents, streams
and errors as the SDK gives them, a small HTTP model server, and just enough
of a session manager for the web hub and server.
"""

from __future__ import annotations

import asyncio
import contextlib
import importlib.util
import json
import re
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from taskgenie.events import SESSION_ID
from taskgenie.interaction import PromptBroker
from taskgenie.llm import LMStudioClient
from taskgenie.org import Org
from taskgenie.web.hub import WebHub
from taskgenie.web.security import cookie_name, parse_networks
from taskgenie.web.server import WebApp
from tests.helpers import ThreadEvent, restore_config, set_config, tc

# -- agents' models, scripted --------------------------------------------------


USAGE = {"prompt_tokens": 1, "completion_tokens": 1}


def reply(*calls: dict[str, Any], content: str = "") -> dict[str, Any]:
    """A reply for `ScriptLLM`: its tool calls, and the text with them."""
    return {"content": content, "tool_calls": list(calls), "usage": dict(USAGE)}


def speaker(messages: list[dict[str, Any]]) -> str:
    """Whose request this is, by its system prompt (the whole prompt if it
    names nobody)."""
    sysprompt = messages[0]["content"]
    if "CEO of TaskGenie" in sysprompt:
        return "CEO"
    m = re.search(r"You are ([A-Za-z0-9_]+), a (manager|worker)", sysprompt)
    return m.group(1) if m else sysprompt


class ScriptLLM:
    """Per-agent scripted LLM. `script[name](turn, messages)` returns a
    reply dict, or a coroutine (e.g. one that sleeps forever)."""

    def __init__(self, script: dict[str, Callable[[int, list], Any]]) -> None:
        self.script = script
        self.turns: dict[str, int] = {}
        self.calls: list[str] = []

    async def model_name(self) -> str:
        return "scripted"

    async def chat(self, messages, tools=None, **_kwargs):
        who = speaker(messages)
        n = self.turns.get(who, 0)
        self.turns[who] = n + 1
        self.calls.append(f"{who}#{n}")
        out = self.script[who](n, messages)
        if asyncio.iscoroutine(out):
            out = await out
        return out


def agent_name_from_sysprompt(sysprompt: str) -> str:
    """Whose request this is, by its system prompt ("UNKNOWN" if it names
    nobody)."""
    if "CEO of TaskGenie" in sysprompt:
        return "CEO"
    m = re.search(r"You are ([A-Za-z0-9_]+), a (manager|worker)", sysprompt)
    return m.group(1) if m else "UNKNOWN"


def last_tool_results(messages):
    """The (tool, reply) pairs of the latest assistant message's calls."""
    results = []
    last_assistant_idx = -1
    for i in range(len(messages) - 1, -1, -1):
        if messages[i]["role"] == "assistant" and messages[i].get("tool_calls"):
            last_assistant_idx = i
            break
    if last_assistant_idx < 0:
        return results
    tool_calls = messages[last_assistant_idx]["tool_calls"]
    for j, tc_ in enumerate(tool_calls):
        idx = last_assistant_idx + 1 + j
        if idx < len(messages) and messages[idx]["role"] == "tool":
            results.append((tc_["function"]["name"], messages[idx]["content"]))
    return results


class ScriptedLLM:
    """Base class. Subclasses define _respond(who, turn, messages)."""

    def __init__(self) -> None:
        self._turn: dict[str, int] = {}

    async def model_name(self) -> str:
        return "scripted-mock"

    async def chat(self, messages, tools=None, **_kwargs):
        who = agent_name_from_sysprompt(messages[0]["content"])
        turn = self._turn.get(who, 0)
        self._turn[who] = turn + 1
        return self._respond(who, turn, messages)

    def _respond(self, who, turn, messages):
        raise NotImplementedError


class EscalationLLM(ScriptedLLM):
    """Worker blocks because code exec is stubbed. Manager escalates. CEO escalates
    to user. After user unblock, CEO retries with the new info and completes."""

    def _respond(self, who, turn, messages):
        last_results = last_tool_results(messages)
        if who == "CEO":
            return self._ceo(turn, last_results, messages)
        if who == "AnalysisMgr":
            return self._mgr(turn, last_results)
        if who.startswith("Quant"):
            return self._worker(turn)
        return {"content": "stuck", "tool_calls": [tc("x", "complete", report="?")]}

    def _ceo(self, turn, last_results, messages):
        # Detect whether we've been resumed: look for a 2nd user message containing UNBLOCK.
        user_msgs = [m for m in messages if m["role"] == "user"]
        resumed = any("USER UNBLOCK" in m.get("content", "") for m in user_msgs)

        if not resumed:
            if turn == 0:
                return {
                    "content": "I'll need an analysis department.",
                    "tool_calls": [
                        tc(
                            "c-1",
                            "hire",
                            name="AnalysisMgr",
                            role_type="manager",
                            role_prompt="Compute some numbers from a local dataset.",
                        )
                    ],
                }
            if turn == 1:
                mgr_id = json.loads(last_results[0][1])["agent_id"]
                return {
                    "content": "Assigning.",
                    "tool_calls": [
                        tc("c-2", "assign", agent_id=mgr_id, task="Run analysis.")
                    ],
                }
            if turn == 2:
                handle = json.loads(last_results[0][1])["task_handle"]
                return {
                    "content": "Awaiting.",
                    "tool_calls": [tc("c-3", "await_results", task_handles=[handle])],
                }
            if turn == 3:
                # Got blocked result from manager → escalate to user.
                results = json.loads(last_results[0][1])
                blocker = next(iter(results.values()))
                return {
                    "content": "My team is stuck and I cannot route around it. Escalating to the user.",
                    "tool_calls": [
                        tc(
                            "c-4",
                            "report_blocker",
                            reason=f"AnalysisMgr reports: {blocker.get('reason', '')}",
                            needs="A working sandboxed code execution tool (or instructions to skip this analysis).",
                            partial_progress=blocker.get("partial_progress", ""),
                        )
                    ],
                }

        # Resumed branch — read the user's guidance and complete accordingly.
        last_user = user_msgs[-1]["content"]
        if "skip" in last_user.lower():
            return {
                "content": "User said to skip — wrapping with caveat.",
                "tool_calls": [
                    tc(
                        "c-5",
                        "complete",
                        report=(
                            "FINAL ANSWER:\nUser opted to skip the numeric analysis. "
                            "Reporting partial-progress only."
                        ),
                    )
                ],
            }
        return {
            "content": "User responded — wrapping up.",
            "tool_calls": [
                tc(
                    "c-5",
                    "complete",
                    report=f"FINAL ANSWER (with user unblock):\n{last_user}",
                )
            ],
        }

    def _mgr(self, turn, last_results):
        if turn == 0:
            return {
                "content": "Hiring a quant worker.",
                "tool_calls": [
                    tc(
                        "m-1",
                        "hire",
                        name="Quant",
                        role_type="worker",
                        role_prompt="Run numeric analysis.",
                    ),
                ],
            }
        if turn == 1:
            wk_id = json.loads(last_results[0][1])["agent_id"]
            return {
                "content": "Assigning.",
                "tool_calls": [
                    tc("m-2", "assign", agent_id=wk_id, task="Compute summary stats.")
                ],
            }
        if turn == 2:
            handle = json.loads(last_results[0][1])["task_handle"]
            return {
                "content": "Awaiting.",
                "tool_calls": [tc("m-3", "await_results", task_handles=[handle])],
            }
        if turn == 3:
            # Quant reported blocked → escalate (we have no other worker tools either).
            results = json.loads(last_results[0][1])
            blocker = next(iter(results.values()))
            return {
                "content": "My worker is blocked and I have no alternate tools available.",
                "tool_calls": [
                    tc(
                        "m-4",
                        "report_blocker",
                        reason=f"Worker blocker: {blocker.get('reason', '')}",
                        needs=blocker.get("needs", ""),
                        partial_progress=blocker.get("partial_progress", ""),
                    )
                ],
            }
        return {
            "content": "stuck",
            "tool_calls": [tc("mx", "complete", report="stuck")],
        }

    def _worker(self, turn):
        return {
            "content": "I need to run computations.",
            "tool_calls": [
                tc(
                    "w-1",
                    "report_blocker",
                    reason="this scripted scenario forbids using exec_code so I cannot actually compute anything.",
                    needs="permission to run the computation.",
                    partial_progress="Identified the analysis approach (mean, median, p95) but did not execute.",
                )
            ],
        }


class TeamLLM:
    """Each session's CEO hires a worker, assigns it, waits and completes;
    the worker holds until `release` is set, so sessions overlap."""

    def __init__(self) -> None:
        self.release = ThreadEvent()  # set here, awaited on the session's thread
        self.turns: dict[str, int] = {}

    async def model_name(self) -> str:
        return "team"

    async def chat(self, messages, tools=None, **_kwargs):
        system = messages[0]["content"]
        task = next((m["content"] for m in messages if m.get("role") == "user"), "")[
            :40
        ]
        who = ("CEO" if "CEO of TaskGenie" in system else "W") + task
        n = self.turns.get(who, 0)
        self.turns[who] = n + 1
        results = [
            json.loads(m["content"])
            for m in messages
            if m.get("role") == "tool" and m["content"].startswith("{")
        ]
        if not who.startswith("CEO"):
            await self.release.wait()
            calls = [tc("d", "complete", report="done")]
        elif n == 0:
            calls = [
                tc("h", "hire", name="Builder", role_type="manager", role_prompt="b")
            ]
        elif n == 1:
            aid = next(r["agent_id"] for r in results if "agent_id" in r)
            calls = [tc("a", "assign", agent_id=aid, task="build")]
        elif n == 2:
            handle = next(r["task_handle"] for r in results if "task_handle" in r)
            calls = [tc("w", "await_results", task_handles=[handle])]
        else:
            calls = [tc("c", "complete", report="finished")]
        return {"content": "", "tool_calls": calls}


# -- the model client's other end ----------------------------------------------


def chunk(delta: dict[str, Any] | None = None, finish: str | None = None, usage=None):
    """One piece of a streamed reply, as the SDK gives it."""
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


class FakeStream:
    """A streamed reply of these chunks; the connection drops at `fail_after`."""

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


STREAM = [
    chunk({"reasoning": "Two "}),
    chunk({"reasoning": "facets."}),
    chunk({"content": "Hiring "}),
    chunk({"content": "now."}),
    chunk(
        {"tool_calls": [{"index": 0, "id": "call_a", "name": "hire", "arguments": ""}]}
    ),
    chunk({"tool_calls": [{"index": 0, "arguments": '{"name": "E'}]}),
    chunk(
        {
            "tool_calls": [
                {"index": 1, "id": "call_b", "name": "hire", "arguments": '{"name"'}
            ]
        }
    ),
    chunk({"tool_calls": [{"index": 0, "arguments": 'ng"}'}]}),
    chunk({"tool_calls": [{"index": 1, "arguments": ': "Docs"}'}]}),
    chunk(finish="tool_calls"),
    chunk(usage=SimpleNamespace(prompt_tokens=120, completion_tokens=30)),
]


def ok_reply() -> Any:
    """A whole (not streamed) reply that says "ok"."""
    msg = SimpleNamespace(content="ok", tool_calls=None)
    return SimpleNamespace(
        choices=[SimpleNamespace(message=msg, finish_reason="stop")],
        usage=SimpleNamespace(prompt_tokens=1, completion_tokens=1),
    )


def client_with(create) -> LMStudioClient:
    """The real model client, its requests answered by `create`."""
    client = LMStudioClient()
    client._make_client = lambda: SimpleNamespace(  # type: ignore[method-assign]
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))
    )
    client._model = "m"
    return client


def client_with_models(create: Any, models: Any = None) -> LMStudioClient:
    """As `client_with`; `models` answers the list of models (None: the model
    is known already)."""
    client = LMStudioClient()
    client._make_client = lambda: SimpleNamespace(  # type: ignore[method-assign]
        chat=SimpleNamespace(completions=SimpleNamespace(create=create)),
        models=SimpleNamespace(list=models),
    )
    client._model = "m" if models is None else ""
    return client


def api_refusal(status: int, message: str) -> Exception:
    """The SDK's error for a request the server refused."""
    import httpx
    from openai import BadRequestError, InternalServerError

    request = httpx.Request("POST", "http://x/v1/chat/completions")
    response = httpx.Response(status, request=request)
    error = BadRequestError if status == 400 else InternalServerError
    return error(message, response=response, body=None)


# -- model servers -------------------------------------------------------------


Handler = Callable[[web.Request, dict[str, Any]], Awaitable[web.StreamResponse]]


class Server:
    """An OpenAI-compatible server: `chat` answers the completions, `models`
    is what it lists (None: 503)."""

    def __init__(self, chat: Handler) -> None:
        self.chat = chat
        self.models: list[str] | None = ["m"]
        self.requests: list[dict[str, Any]] = []
        self.url = ""

    async def _completions(self, request: web.Request) -> web.StreamResponse:
        body = await request.json()
        self.requests.append(body)
        return await self.chat(request, body)

    async def _list(self, _request: web.Request) -> web.StreamResponse:
        if self.models is None:
            return web.json_response({"error": "loading"}, status=503)
        return web.json_response(
            {"object": "list", "data": [model_entry(m) for m in self.models]}
        )


def model_entry(name: str) -> dict[str, Any]:
    """A model in the server's list."""
    return {"id": name, "object": "model", "created": 1, "owned_by": "x"}


@asynccontextmanager
async def serving(
    chat: Handler, **settings: Any
) -> AsyncIterator[tuple[Server, LMStudioClient]]:
    """A `Server` that's up, and the real client pointed at it (`settings`:
    others to change while it is)."""
    server = Server(chat)
    app = web.Application(client_max_size=1 << 26)
    app.router.add_post("/v1/chat/completions", server._completions)
    app.router.add_get("/v1/models", server._list)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = runner.addresses[0][1]
    server.url = f"http://127.0.0.1:{port}/v1"
    saved = set_config(
        **{
            "base_url": server.url,
            "model": "m",
            "stream": True,
            "llm_retry_seconds": 5,
            **settings,
        }
    )
    client = LMStudioClient()
    try:
        yield server, client
    finally:
        await client.close_loop_client()
        await runner.cleanup()
        restore_config(saved)


def sse_chunk(delta: dict[str, Any], finish: str | None = None) -> bytes:
    """One piece of a streamed reply, as bytes on the wire."""
    choice = {"index": 0, "delta": delta, "finish_reason": finish}
    data = {"id": "x", "object": "chat.completion.chunk", "created": 1, "model": "m"}
    return f"data: {json.dumps({**data, 'choices': [choice]})}\n\n".encode()


async def sse(request: web.Request, *pieces: bytes) -> web.StreamResponse:
    """Answer with a stream of these pieces."""
    response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
    await response.prepare(request)
    for piece in pieces:
        await response.write(piece)
    await response.write_eof()
    return response


async def say(request: web.Request, text: str) -> web.StreamResponse:
    """Answer with a stream that says `text`."""
    return await sse(request, sse_chunk({"content": text}, "stop"), b"data: [DONE]\n\n")


DEMO = Path(__file__).resolve().parent.parent / "scripts" / "demo_llm.py"


def demo_module():
    """`scripts/demo_llm.py`, the scripted model server, as a module."""
    spec = importlib.util.spec_from_file_location("demo_llm", DEMO)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# -- the web UI, and the sessions behind it ------------------------------------


TOKEN = "test-token-123"


class FakeActive:
    """Just enough of ActiveSession for the hub and server."""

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


class FakeManager:
    """Just enough of SessionManager for the hub and server."""

    def __init__(self) -> None:
        self.sessions: dict[str, FakeActive] = {}
        self.max_sessions = 1
        self.listeners: list[Any] = []
        self.started: list[tuple[str, str | None]] = []

    def add_running(self, session_id: str) -> FakeActive:
        self.sessions[session_id] = FakeActive(session_id)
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
    """The web app over this manager, and a browser's side of it."""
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


def origin(client: TestClient) -> str:
    """The page's own origin."""
    return f"http://{client.host}:{client.port}"


async def sign_in(client: TestClient) -> None:
    """Open the link with the token: the cookie is set."""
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
