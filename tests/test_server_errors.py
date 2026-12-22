"""What a model server's errors say, and what TaskGenie makes of them: the
real client and SDK against a small HTTP server that answers as LM Studio,
llama.cpp, vLLM (FastAPI) and others do -- the SDK keeps only some of these
shapes' words in str(exc), so made-up exceptions would test nothing of that.
Which words mean "the context is full" is tested on its own, at the end.

Run: python -m tests.test_server_errors
"""

from __future__ import annotations

import asyncio
import json
import socket
import sys
import threading
import time
from typing import Any, ClassVar

from aiohttp import web

from taskgenie import archivist as archivist_module
from taskgenie import llm as llm_module
from taskgenie.agent import Agent, _is_context_length_error
from taskgenie.llm import LMStudioClient, error_text, is_context_length_error
from taskgenie.prompts import worker_prompt
from tests.fakes import Handler, say, serving, sse, sse_chunk
from tests.helpers import install, make_png, restore_config, set_config

# LM Studio's words for an overflow (sent as `{"error": "<text>"}`).
KEEP_FIRST = (
    "Trying to keep the first 5038 tokens when context the overflows. However, the "
    "model is loaded with context length of only 4096 tokens, which is not enough. "
    "Try to load the model with a larger context length, or provide a shorter input"
)
TO_KEEP = (
    "The number of tokens to keep from the initial prompt is greater than the "
    "context length. Try to load the model with a larger context length, or provide "
    "a shorter input"
)


def _in_stream(error: Any) -> bytes:
    return f"event: error\ndata: {json.dumps({'error': error})}\n\n".encode()


async def _error(
    client: LMStudioClient, content: str = "hi", **kwargs: Any
) -> Exception:
    try:
        await client.chat(
            [{"role": "user", "content": content}],
            on_delta=lambda _d: None,
            lane="worker",
            **kwargs,
        )
    except Exception as e:  # noqa: BLE001 -- returned for the test to look at
        return e
    raise AssertionError("it went through")


def _picture() -> dict[str, Any]:
    import base64

    url = "data:image/png;base64," + base64.b64encode(make_png(64, 64)).decode()
    return {
        "role": "user",
        "content": [
            {"type": "text", "text": "Look."},
            {"type": "image_url", "image_url": {"url": url}},
        ],
    }


# -- what an error says ------------------------------------------------------------


# (status or None for one inside the stream, the body)
OVERFLOWS: tuple[tuple[str, int | None, Any], ...] = (
    ("the usual shape", 400, {"error": {"message": TO_KEEP, "type": "x"}}),
    ("LM Studio: text", 400, {"error": KEEP_FIRST}),
    ("LM Studio: text (2)", 400, {"error": TO_KEEP}),
    ("FastAPI: detail", 400, {"detail": "This model's maximum context length is 4096"}),
    ("plain text", 400, "the request exceeds the available context size"),
    (
        "llama.cpp: only its type says so",
        400,
        {"error": {"code": 400, "message": "no", "type": "exceed_context_size_error"}},
    ),
    (
        "llama.cpp: a full context is a 500",
        500,
        {
            "error": {
                "code": 500,
                "message": "Context size has been exceeded.",
                "type": "server_error",
            }
        },
    ),
    ("in the stream: text", None, KEEP_FIRST),
    ("in the stream: an object", None, {"message": TO_KEEP, "code": 400}),
    (
        "in the stream: a 500",
        None,
        {
            "code": 500,
            "message": "Context size has been exceeded.",
            "type": "server_error",
        },
    ),
)


def _answer(status: int | None, body: Any) -> Handler:
    async def chat(request: web.Request, _body: dict[str, Any]) -> web.StreamResponse:
        if status is None:
            return await sse(request, _in_stream(body))
        if isinstance(body, str):
            return web.Response(status=status, text=body)
        return web.json_response(body, status=status)

    return chat


async def test_an_overflow_is_seen_in_every_shape() -> None:
    """`{"error": "<text>"}`, `{"detail": ...}`, plain text and errors inside a
    stream were "Error code: 400" and no more: not seen as an overflow, never
    compacted, and the agent failed without saying why. A 500 that says it was
    retried as an outage for ten minutes."""
    for name, status, body in OVERFLOWS:
        async with serving(_answer(status, body), ctx_window_tokens=4096) as (
            server,
            client,
        ):
            started = time.monotonic()
            e = await _error(client, "z" * 9000)
            assert is_context_length_error(e), (name, repr(e))
            assert len(server.requests) == 1, (name, "retried", len(server.requests))
            assert time.monotonic() - started < 2, name
            # What's shown is what the server said.
            words = body if isinstance(body, str) else json.dumps(body)
            assert any(w in str(e) for w in ("context", "exceed")), (
                name,
                str(e),
                words,
            )
    print("[an_overflow_is_seen_in_every_shape] OK")


async def test_a_context_full_of_others_requests_passes() -> None:
    """llama.cpp's slots can share one context: when it's full, a small
    request fails with the big ones. It has nothing to compact, and goes
    through when they're done."""
    error = {"code": 500, "message": "Context size has been exceeded."}
    for in_stream in (False, True):
        tries = {"n": 0}

        async def chat(
            request: web.Request,
            _body: dict[str, Any],
            tries: Any = tries,
            in_stream: bool = in_stream,
        ) -> web.StreamResponse:
            tries["n"] += 1
            if tries["n"] > 1:
                return await say(request, "ok")
            if in_stream:
                return await sse(request, _in_stream(error))
            return web.json_response({"error": error}, status=500)

        async with serving(chat, llm_retry_seconds=20) as (_server, client):
            client.endpoint._PROBE_MAX_SECONDS = 0.05
            messages = [{"role": "user", "content": "hi"}]
            result = await client.chat(
                messages, on_delta=lambda _d: None, lane="worker"
            )
            assert result["content"] == "ok" and tries["n"] == 2, (in_stream, tries)
    print("[a_context_full_of_others_requests_passes] OK")


async def test_an_agent_recovers_from_an_overflow_said_as_text() -> None:
    """The whole way: an agent whose server answers as LM Studio does compacts
    and goes on."""

    async def chat(request: web.Request, body: dict[str, Any]) -> web.StreamResponse:
        if "You are an Archivist" in body["messages"][0]["content"]:
            return await say(request, "Parts 0-9 are done.")
        if sum(len(str(m.get("content"))) for m in body["messages"]) > 25_000:
            return web.json_response({"error": KEEP_FIRST}, status=400)
        call = {"name": "complete", "arguments": json.dumps({"report": "all done"})}
        delta = {
            "tool_calls": [
                {"index": 0, "id": "c1", "type": "function", "function": call}
            ]
        }
        return await sse(request, sse_chunk(delta, "tool_calls"), b"data: [DONE]\n\n")

    async with serving(chat) as (_server, client):
        restore = install(client)
        archivist_module.LLM, saved = client, archivist_module.LLM  # type: ignore[assignment]
        try:
            w = Agent(
                name="W",
                role_type="worker",
                system_prompt=worker_prompt("W", "Boss", "Work."),
            )
            w.messages.append({"role": "user", "content": "Work."})
            for i in range(12):
                role = "user" if i % 2 else "assistant"
                w.messages.append({"role": role, "content": f"{i} " + "z" * 3000})
            result = await w.run("Finish up.")
            assert result.kind == "done", (result.kind, result.error)
            assert w.compaction_stats["count"] == 1, w.compaction_stats
        finally:
            archivist_module.LLM = saved
            restore()
    print("[an_agent_recovers_from_an_overflow_said_as_text] OK")


async def test_the_request_echoed_back_isnt_the_reason() -> None:
    """A FastAPI server's 422 carries the refused request in `input`: an agent
    whose history speaks of overflows isn't overflowing. And a page of HTML
    (a proxy's) is cut to a line or two for whoever reads it."""
    echoed = {
        "detail": [
            {
                "type": "missing",
                "loc": ["body", "tools", 0],
                "msg": "Field required",
                "input": {
                    "content": "fix: context_length_exceeded, images are not supported"
                },
            }
        ]
    }
    async with serving(_answer(422, echoed)) as (_server, client):
        e = await _error(client)
        assert not is_context_length_error(e) and "Field required" in str(e), str(e)
        assert "context_length_exceeded" not in error_text(e)
    async with serving(_answer(403, "<html>" + "denied " * 1000)) as (_server, client):
        e = await _error(client)
        assert "denied" in str(e) and len(str(e)) < 700, len(str(e))
    print("[the_request_echoed_back_isnt_the_reason] OK")


async def test_a_picture_refused_in_the_stream_goes_again_without_it() -> None:
    """A refusal of a picture sent inside the stream has no status: it was
    raised to the agent, whose every later request had the picture too."""
    for error in (
        "Model does not support images. Please use a model that does.",
        {
            "code": 500,
            "message": "image input is not supported - no mmproj",
            "type": "server_error",
        },
    ):

        async def chat(
            request: web.Request, body: dict[str, Any], error: Any = error
        ) -> web.StreamResponse:
            if "image_url" in json.dumps(body["messages"]):
                if not body.get("stream"):  # (the check with a tiny picture)
                    return web.json_response({"error": error}, status=400)
                return await sse(request, _in_stream(error))
            return await say(request, "fine")

        async with serving(chat) as (server, client):
            result = await client.chat(
                [_picture()], on_delta=lambda _d: None, lane="worker"
            )
            assert result["content"] == "fine", result
            # Refused, sent again without, and the check: no retries.
            assert len(server.requests) == 3, len(server.requests)
            assert client.no_pictures == {"m"}, (error, client.no_pictures)
    print("[a_picture_refused_in_the_stream_goes_again_without_it] OK")


# -- which model -------------------------------------------------------------------


async def test_a_swapped_model_is_found_again() -> None:
    """Auto-detected once and kept for the process's life: another model
    loaded in the server's place, and every call was a 404 until a restart.
    A model that was named in the settings isn't swapped for another."""
    loaded = {"name": "qwen"}

    async def chat(request: web.Request, body: dict[str, Any]) -> web.StreamResponse:
        if body["model"] != loaded["name"]:
            error = {"message": f"The model `{body['model']}` does not exist."}
            return web.json_response({"error": error}, status=404)
        return await say(request, body["model"])

    async def ask(client: LMStudioClient, **kwargs: Any) -> str:
        messages = [{"role": "user", "content": "hi"}]
        result = await client.chat(
            messages, on_delta=lambda _d: None, lane="worker", **kwargs
        )
        return str(result["content"])

    async with serving(chat, model="") as (server, client):
        server.models = ["text-embedding-x", "qwen"]
        assert await ask(client) == "qwen"
        loaded["name"] = "gemma"
        server.models = ["gemma"]
        server.requests.clear()
        assert await asyncio.gather(*(ask(client) for _ in range(3))) == ["gemma"] * 3
        assert await ask(client) == "gemma"
        # An override is what the settings said: its 404 is the answer.
        assert "does not exist" in str(
            await _error(client, model_override=lambda: "qwen")
        )
        # The server lists what it then refuses: said, not asked forever.
        server.models, loaded["name"] = ["gemma"], "other"
        server.requests.clear()
        assert "does not exist" in str(await _error(client))
        assert len(server.requests) == 1, len(server.requests)
    async with serving(chat, model="named") as (server, client):
        assert "does not exist" in str(await _error(client))
        assert len(server.requests) == 1
    print("[a_swapped_model_is_found_again] OK")


async def test_an_outage_while_listing_models_is_shown() -> None:
    """With no model named, a server that wasn't up yet left the UI silent for
    as long as the listing was retried: agents looked as if they were thinking."""

    async def chat(request: web.Request, _body: dict[str, Any]) -> web.StreamResponse:
        return await say(request, "up")

    async with serving(chat, model="", llm_retry_seconds=30) as (server, client):
        server.models = None
        call = asyncio.create_task(
            client.chat([{"role": "user", "content": "hi"}], lane="worker")
        )
        for _ in range(100):
            if client.scheduler.outage is not None:
                break
            await asyncio.sleep(0.02)
        outage = client.scheduler.outage
        assert outage is not None and "loading" in outage["error"], outage
        server.models = ["m"]
        call.cancel()
        await asyncio.gather(call, return_exceptions=True)
        assert await client.model_name() == "m"
        assert client.scheduler.outage is None
    print("[an_outage_while_listing_models_is_shown] OK")


# -- which errors pass -------------------------------------------------------------


async def test_a_409_or_408_is_tried_again() -> None:
    """The SDK's own retries (off: they would hold the slot) had these; the
    client's didn't, and one of them ended an agent's run."""
    for status in (408, 409):
        tries = {"n": 0}

        async def chat(
            request: web.Request,
            _body: dict[str, Any],
            tries: Any = tries,
            status: int = status,
        ) -> web.StreamResponse:
            tries["n"] += 1
            if tries["n"] == 1:
                return web.json_response({"error": {"message": "busy"}}, status=status)
            return await say(request, "ok")

        async with serving(chat, llm_retry_seconds=20) as (_server, client):
            client.endpoint._PROBE_MAX_SECONDS = 0.05
            result = await client.chat(
                [{"role": "user", "content": "hi"}],
                on_delta=lambda _d: None,
                lane="worker",
            )
            assert result["content"] == "ok" and tries["n"] == 2, (status, tries)
    print("[a_409_or_408_is_tried_again] OK")


async def test_waiting_out_an_outage_isnt_the_models_time() -> None:
    """Stats' "Model time" (and tokens a second) was all of a call but its
    wait for a slot: the wait for a server that was down counted, too."""
    from taskgenie.stats import StatsAccumulator

    tries = {"n": 0}

    async def chat(request: web.Request, _body: dict[str, Any]) -> web.StreamResponse:
        tries["n"] += 1
        if tries["n"] == 1:
            return web.json_response({"error": "loading"}, status=503)
        await asyncio.sleep(0.1)
        return await say(request, "ok")

    async with serving(chat, llm_retry_seconds=20) as (_server, client):
        result = await client.chat(
            [{"role": "user", "content": "hi"}], on_delta=lambda _d: None, lane="worker"
        )
    waited = result["duration_ms"] - result["queued_ms"] - result["answer_ms"]
    assert tries["n"] == 2 and result["answer_ms"] >= 100, result
    assert waited >= 500, result  # (the client's wait before it tries again)

    def model_seconds(**data: Any) -> float:
        stats = StatsAccumulator()
        row = {"kind": "llm_call", "agent_id": "a1", "agent_name": "Dev", "data": data}
        stats.feed({**row, "kind": "spawn", "data": {"role_type": "worker"}})
        stats.feed(row)
        return stats.result().model_seconds_total

    times = {k: result[k] for k in ("duration_ms", "queued_ms", "answer_ms")}
    assert abs(model_seconds(**times) - result["answer_ms"] / 1000) < 0.01
    # A log from before it was measured: as it was.
    assert model_seconds(duration_ms=3000.0, queued_ms=1000.0) == 2.0
    print("[waiting_out_an_outage_isnt_the_models_time] OK")


async def test_a_machine_that_doesnt_answer_isnt_waited_for_as_a_reply() -> None:
    """The request timeout (600 s, for slow replies) was the connection's too:
    a machine that's off held a slot for ten minutes, and no one was told."""
    # A listener whose queue is full: connecting to it hangs, as to a machine
    # that isn't there.
    full = socket.socket()
    full.bind(("127.0.0.1", 0))
    full.listen(0)
    fillers = []
    for _ in range(4):
        s = socket.socket()
        s.setblocking(False)
        s.connect_ex(full.getsockname())
        fillers.append(s)
    saved = set_config(
        base_url=f"http://127.0.0.1:{full.getsockname()[1]}/v1",
        request_timeout_seconds=600,
        llm_retry_seconds=60,
    )
    real, llm_module._CONNECT_TIMEOUT_SECONDS = llm_module._CONNECT_TIMEOUT_SECONDS, 0.5
    client = LMStudioClient()
    client._model = "m"
    try:
        assert real <= 30, real
        call = asyncio.create_task(
            client.chat([{"role": "user", "content": "hi"}], lane="worker")
        )
        for _ in range(250):
            if client.scheduler.outage is not None:
                break
            await asyncio.sleep(0.02)
        assert client.scheduler.outage is not None, "still connecting, and silent"
        assert sum(client.scheduler.snapshot()["running"].values()) == 0
        call.cancel()
        await asyncio.gather(call, return_exceptions=True)
        # A reply still gets the whole of it.
        timeout: Any = (await client._loop_client()).timeout
        assert timeout.read == 600 and timeout.connect == 0.5, timeout
    finally:
        llm_module._CONNECT_TIMEOUT_SECONDS = real
        await client.close_loop_client()
        restore_config(saved)
        for s in [*fillers, full]:
            s.close()
    print("[a_machine_that_doesnt_answer_isnt_waited_for_as_a_reply] OK")


def test_the_outage_shown_is_the_one_there_is() -> None:
    """The banner was set after the endpoint's lock was let go: a thread that
    saw the server answer could take down the banner of the outage another
    had just found (or leave one up)."""
    client = LMStudioClient()
    endpoint, scheduler = client.endpoint, client.scheduler
    endpoint.failed(object(), RuntimeError("down"))
    real, clearing = scheduler.set_outage, threading.Event()

    def slow_to_clear(info: dict[str, Any] | None) -> None:
        if info is None:
            clearing.set()
            time.sleep(0.3)
        real(info)

    scheduler.set_outage = slow_to_clear  # type: ignore[method-assign]
    back = threading.Thread(target=endpoint.succeeded, args=(object(),))
    back.start()
    assert clearing.wait(5)
    endpoint.failed(object(), RuntimeError("down again"))
    back.join()
    assert endpoint.down_since is not None and scheduler.outage is not None, (
        endpoint.down_since,
        scheduler.outage,
    )
    print("[the_outage_shown_is_the_one_there_is] OK")


# -- a stream that just ends -------------------------------------------------------


async def test_half_a_summary_replaces_nothing() -> None:
    """A connection closed cleanly mid-reply (a proxy's, a server going down)
    ends the stream without a finish_reason, and no error: a compaction took
    the first words for the summary and dropped the history for them. From a
    server that never says why it stopped, a summary is still one."""
    says = {"finish": "stop", "text": "All of it."}

    async def chat(request: web.Request, _body: dict[str, Any]) -> web.StreamResponse:
        return await sse(request, sse_chunk({"content": says["text"]}, says["finish"]))

    history = [
        {"role": "system", "content": "s"},
        {"role": "user", "content": "Build it."},
        *({"role": "assistant", "content": f"step {i}"} for i in range(8)),
    ]
    compact, transient = (
        archivist_module.compact_messages,
        archivist_module.CompactionTransientFailure,
    )

    async def compacted(client: LMStudioClient, *, by_itself: bool) -> str:
        async def itself(messages: list[dict[str, Any]]) -> dict[str, Any]:
            return await client.chat(messages, on_delta=lambda _d: None, lane="worker")

        archivist_module.LLM, saved = client, archivist_module.LLM  # type: ignore[assignment]
        try:
            new = await compact(
                "W", history, 3, in_context=itself if by_itself else None
            )
        except transient as e:
            return f"failed: {e}"
        finally:
            archivist_module.LLM = saved
        return str(new[2]["content"])

    for by_itself in (True, False):
        async with serving(chat) as (_server, client):
            says.update(finish=None, text="All of it.")  # type: ignore[arg-type]
            assert "All of it." in await compacted(client, by_itself=by_itself)
            says["finish"] = "stop"
            assert "All of it." in await compacted(client, by_itself=by_itself)
            says.update(finish=None, text="The user wants")  # type: ignore[arg-type]
            out = await compacted(client, by_itself=by_itself)
            assert out.startswith("failed:") and "cut off" in out, (by_itself, out)
            # An ordinary turn keeps what came: the agent is asked to go on.
            turn = await client.chat(history, on_delta=lambda _d: None, lane="worker")
            assert turn["content"] == "The user wants" and turn["cut_short"], turn
    print("[half_a_summary_replaces_nothing] OK")


# -- which words mean the context is full -------------------------------------------


def test_is_context_length_error_pattern_match() -> None:
    assert _is_context_length_error(RuntimeError("context_length_exceeded"))
    assert _is_context_length_error(RuntimeError("maximum context length is 128000"))
    assert _is_context_length_error(RuntimeError("input too many tokens for model"))
    assert _is_context_length_error(RuntimeError("context window exceeded"))
    assert not _is_context_length_error(RuntimeError("connection refused"))
    assert not _is_context_length_error(RuntimeError("rate limit"))
    print("[is_context_length_error_pattern_match] OK")


# Matches real wordings, not innocuous noise.
def test_is_context_length_error_matches_real_wordings() -> None:
    positive = [
        Exception("Error code: 400 - {'error': {'code': 'context_length_exceeded'}}"),
        Exception("This model's maximum context length is 8192 tokens"),
        Exception("Request too large: prompt is too long for the model"),
        Exception("too many input tokens"),
    ]
    for e in positive:
        assert _is_context_length_error(e), f"missed: {e}"
    print("[is_context_length_error_matches_real_wordings] OK")


def test_is_context_length_error_ignores_noise() -> None:
    negative = [
        Exception("context length check passed; ok"),
        Exception("warn: context length cache hit 0%"),
        Exception("connection reset"),
        Exception("rate limit exceeded"),  # different limit
        Exception("invalid api key"),
        Exception(""),
    ]
    for e in negative:
        assert not _is_context_length_error(e), f"false positive on: {e!r}"

    # ALSO matches when the exception has a structured `code` attr
    # (OpenAI client). Synthesise.
    class _Synth(Exception):
        code = "context_length_exceeded"

    assert _is_context_length_error(_Synth("boom"))
    print("[is_context_length_error_ignores_noise] OK")


def test_is_context_length_error_handles_anthropic_body() -> None:
    class _Anthropic(Exception):
        body: ClassVar[dict[str, Any]] = {
            "error": {
                "type": "invalid_request_error",
                "message": "prompt is too long: 200000 tokens, max is 200000",
            }
        }

    assert _is_context_length_error(_Anthropic("boom"))

    # A different invalid_request_error (e.g. bad model) must NOT match.
    class _NotCtx(Exception):
        body: ClassVar[dict[str, Any]] = {
            "error": {
                "type": "invalid_request_error",
                "message": "model 'foo' not found",
            }
        }

    assert not _is_context_length_error(_NotCtx("boom"))
    print("[is_context_length_error_handles_anthropic_body] OK")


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


async def _async_tests() -> None:
    await test_an_overflow_is_seen_in_every_shape()
    await test_a_context_full_of_others_requests_passes()
    await test_an_agent_recovers_from_an_overflow_said_as_text()
    await test_the_request_echoed_back_isnt_the_reason()
    await test_a_picture_refused_in_the_stream_goes_again_without_it()
    await test_a_swapped_model_is_found_again()
    await test_an_outage_while_listing_models_is_shown()
    await test_a_409_or_408_is_tried_again()
    await test_waiting_out_an_outage_isnt_the_models_time()
    await test_a_machine_that_doesnt_answer_isnt_waited_for_as_a_reply()
    await test_half_a_summary_replaces_nothing()


def main() -> int:
    asyncio.run(_async_tests())
    test_the_outage_shown_is_the_one_there_is()
    test_is_context_length_error_pattern_match()
    test_is_context_length_error_matches_real_wordings()
    test_is_context_length_error_ignores_noise()
    test_is_context_length_error_handles_anthropic_body()
    test_overflow_errors_from_every_server_are_recognised()
    print("All server-error tests passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
