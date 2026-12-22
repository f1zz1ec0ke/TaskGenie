"""Trouble with the model server: an outage is waited out with one call
asking at a time, a rate limit holds only the call it was for, and a request
that can never work stops the agent that made it.

What a server's errors say: `tests/test_server_errors.py`.

Standalone: `python -m tests.test_model_retries`. No model is used.
"""

from __future__ import annotations

import asyncio
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from aiohttp import web
from aiohttp.test_utils import TestServer

from taskgenie.config import CONFIG
from taskgenie.llm import LMStudioClient
from tests.fakes import (
    STREAM,
    FakeStream,
    api_refusal,
    client_with,
    client_with_models,
    ok_reply,
)
from tests.helpers import isolated, restore_config, set_config

# -- an outage is waited out --------------------------------------------------------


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

    saved = set_config(llm_retry_seconds=30)
    real_sleep = asyncio.sleep
    asyncio.sleep = lambda *_a, **_k: real_sleep(0)  # type: ignore[assignment]
    try:
        client = client_with_models(lambda **_k: ok_reply(), models)
        assert await client.model_name() == "qwen", "not the embedding model"
        assert calls["n"] == 3
    finally:
        asyncio.sleep = real_sleep  # type: ignore[assignment]
        restore_config(saved)
    print("[the_model_is_found_through_an_outage] OK")


def _status_error(
    status: int, message: str, headers: dict[str, str] | None = None
) -> Exception:
    import httpx
    from openai import InternalServerError, RateLimitError

    request = httpx.Request("POST", "http://x/v1/chat/completions")
    response = httpx.Response(status, request=request, headers=headers or {})
    error = RateLimitError if status == 429 else InternalServerError
    return error(message, response=response, body=None)


async def test_the_server_is_back_at_the_probes_first_words() -> None:
    """After an outage the probe call held every other call back until its
    whole reply was done -- a long one ran out their windows: the server
    was answering all along."""

    class _SlowStream:
        def __aiter__(self) -> Any:
            return self._gen()

        async def _gen(self) -> Any:
            yield STREAM[0]
            await asyncio.sleep(3)  # a long reply
            for c in STREAM[1:]:
                yield c

        async def close(self) -> None:
            pass

    calls = {"n": 0}

    async def create(**kw: Any) -> Any:
        calls["n"] += 1
        if calls["n"] <= 2:
            raise _status_error(503, "restarting")
        if kw["messages"][-1]["content"] == "long":
            return _SlowStream()
        return FakeStream(STREAM)

    saved = set_config(stream=True, llm_retry_seconds=2)
    try:
        client = client_with(create)
        client.endpoint._PROBE_MAX_SECONDS = 0.05
        long = asyncio.ensure_future(
            client.chat(
                [{"role": "user", "content": "long"}],
                on_delta=lambda _d: None,
                lane="worker",
            )
        )
        short = asyncio.ensure_future(
            client.chat(
                [{"role": "user", "content": "short"}],
                on_delta=lambda _d: None,
                lane="worker",
            )
        )
        result = await asyncio.wait_for(short, 10)  # raised ModelServerDown before
        assert result["tool_calls"], result
        await asyncio.wait_for(long, 10)
    finally:
        restore_config(saved)
    print("[the_server_is_back_at_the_probes_first_words] OK")


async def test_trouble_after_a_recovery_is_new_trouble() -> None:
    """The retry window ran from a call's first trouble ever: a call that
    met an outage, then streamed for longer than the window, then lost its
    connection, wasn't retried at all."""
    calls = {"n": 0}

    async def create(**kw: Any) -> Any:
        calls["n"] += 1
        if calls["n"] == 1:
            raise _status_error(503, "loading the model")
        if calls["n"] == 2:
            await asyncio.sleep(1.2)  # streams past the 1 s window, then drops
            return FakeStream(STREAM, fail_after=3)
        return FakeStream(STREAM)

    saved = set_config(stream=True, llm_retry_seconds=1)
    try:
        client = client_with(create)
        client.endpoint._PROBE_MAX_SECONDS = 0.05  # (probes at once, nearly)
        result = await client.chat(
            [{"role": "user", "content": "go"}], on_delta=lambda _d: None, lane="worker"
        )
        assert calls["n"] == 3 and result["tool_calls"], calls
    finally:
        restore_config(saved)
    print("[trouble_after_a_recovery_is_new_trouble] OK")


async def test_a_flapping_server_is_ridden_out() -> None:
    """Pass 2: a lone call whose streams started and then failed gave up
    after 5 tries (~10 s) -- its own first chunk reset the backoff, made
    each failure a new trouble, and counted as "others went through"."""
    started = time.monotonic()
    calls = {"n": 0}

    async def create(**kw: Any) -> Any:
        calls["n"] += 1
        if time.monotonic() - started < 2.0:
            return FakeStream(STREAM, fail_after=2)  # starts, then drops
        return FakeStream(STREAM)

    saved = set_config(stream=True, llm_retry_seconds=4)
    try:
        client = client_with(create)
        client.endpoint._PROBE_MAX_SECONDS = 0.05
        result = await asyncio.wait_for(
            client.chat(
                [{"role": "user", "content": "go"}],
                on_delta=lambda _d: None,
                lane="worker",
            ),
            20,
        )
        assert result["tool_calls"] and calls["n"] > 5, calls
    finally:
        restore_config(saved)
    print("[a_flapping_server_is_ridden_out] OK")


# -- one call's own trouble ---------------------------------------------------------


async def test_rate_limits_wait_without_stopping_others() -> None:
    """A 429 marked the server down for every session, then counted as "this
    request only" and gave up after ~5 tries. It waits as long as the server
    says (Retry-After), and others' calls go on meanwhile."""
    tries = {"x": 0}

    async def create(**kw: Any) -> Any:
        if kw["messages"][-1]["content"] == "x":
            tries["x"] += 1
            if tries["x"] <= 6:
                raise _status_error(429, "Rate limit reached", {"retry-after": "0.05"})
        return ok_reply()

    saved = set_config(stream=False, llm_retry_seconds=30)
    try:
        client = client_with_models(create)
        others = [
            client.chat([{"role": "user", "content": "y"}], lane="worker")
            for _ in range(3)
        ]
        result, *_ = await asyncio.gather(
            client.chat([{"role": "user", "content": "x"}], lane="worker"), *others
        )
        assert result["content"] == "ok" and tries["x"] == 7, tries
        assert client.endpoint.wait_for(object()) == 0, "a 429 marked the server down"
    finally:
        restore_config(saved)
    print("[rate_limits_wait_without_stopping_others] OK")


async def _fails(call: Any, timeout: float = 10) -> BaseException:
    """The exception `call` ends with (TimeoutError: it didn't end)."""
    try:
        await asyncio.wait_for(call, timeout)
    except Exception as e:  # noqa: BLE001 -- returned for the test to look at
        return e
    raise AssertionError("it went through")


async def test_a_request_that_never_works_stops() -> None:
    """Pass 1 let a call's window start over after every recovery: a stream
    that always started, then dropped, was retried forever (27 tries in 8 s
    with a 1 s window) -- and an always-429 request too."""
    from taskgenie import llm as llm_module

    calls = {"n": 0}

    async def dropping(**kw: Any) -> Any:
        calls["n"] += 1
        return FakeStream(STREAM, fail_after=2)

    saved = set_config(stream=True, llm_retry_seconds=1)
    # The backoff's random part (0 to 0.5 s), fixed: how many tries fit in the
    # 1 s window depends on it (5 to 11, and one run in twenty had 7 or more).
    real_random, llm_module.random = (
        llm_module.random,
        SimpleNamespace(uniform=lambda _low, high: high),  # type: ignore[assignment]
    )
    try:
        client = client_with(dropping)
        client.endpoint._PROBE_MAX_SECONDS = 0.05
        error = await _fails(
            client.chat(
                [{"role": "user", "content": "go"}],
                on_delta=lambda _d: None,
                lane="worker",
            )
        )
        assert not isinstance(error, TimeoutError), (
            f"still retrying after 10 s: {calls}"
        )
        assert calls["n"] <= 6, calls
    finally:
        llm_module.random = real_random
        restore_config(saved)

    tries = {"x": 0}

    async def limited(**kw: Any) -> Any:
        if kw["messages"][-1]["content"] == "x":
            tries["x"] += 1
            raise _status_error(429, "Rate limit reached", {"retry-after": "0"})
        return ok_reply()

    saved = set_config(stream=False, llm_retry_seconds=2)
    try:
        client = client_with_models(limited)

        async def others() -> None:
            while True:
                await client.chat([{"role": "user", "content": "y"}], lane="worker")
                await asyncio.sleep(0.05)

        background = asyncio.ensure_future(others())
        started = time.monotonic()
        error = await _fails(
            client.chat([{"role": "user", "content": "x"}], lane="worker")
        )
        assert not isinstance(error, TimeoutError), (
            "an always-429 call retried past its window"
        )
        assert time.monotonic() - started < 5 and tries["x"] <= 4, tries  # (1 s floor)
        background.cancel()
        await asyncio.gather(background, return_exceptions=True)

        too_big = {"n": 0}

        async def huge(**kw: Any) -> Any:
            too_big["n"] += 1
            raise _status_error(
                429,
                "Request too large for gpt-x: tokens per min. Limit 30000, Requested 50000. The input or output tokens must be reduced",
            )

        client = client_with_models(huge)
        await _fails(client.chat([{"role": "user", "content": "z"}], lane="worker"))
        assert too_big["n"] == 1, too_big
    finally:
        restore_config(saved)
    print("[a_request_that_never_works_stops] OK")


async def test_a_request_that_fails_alone_stops() -> None:
    """A 500 for this request only ("failed to parse input") while others
    go through was retried for the whole outage window (10 minutes)."""
    calls = {"bad": 0}

    async def create(**kw: Any) -> Any:
        if kw["messages"][-1]["content"] == "bad":
            calls["bad"] += 1
            raise api_refusal(500, "Failed to parse input")
        return ok_reply()

    saved = set_config(stream=False, llm_retry_seconds=600)
    real_sleep = asyncio.sleep
    asyncio.sleep = lambda *_a, **_k: real_sleep(0.01)  # type: ignore[assignment]
    try:
        client = client_with_models(create)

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
        restore_config(saved)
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


# -- errors inside a stream ---------------------------------------------------------


async def test_a_server_error_inside_the_stream_is_retried() -> None:
    """vLLM, OpenRouter and LiteLLM report trouble mid-stream as an error
    event; the SDK raises a bare APIError for it, and the run ended."""
    import httpx
    from openai import APIError

    class _ErrorStream:
        def __aiter__(self) -> Any:
            return self._gen()

        async def _gen(self) -> Any:
            yield STREAM[0]
            raise APIError(
                "the engine is overloaded",
                httpx.Request("POST", "http://x/v1/chat/completions"),
                body={"code": 503, "message": "overloaded"},
            )

        async def close(self) -> None:
            pass

    calls = {"n": 0}

    async def create(**kw: Any) -> Any:
        calls["n"] += 1
        return _ErrorStream() if calls["n"] == 1 else FakeStream(STREAM)

    saved = set_config(stream=True, llm_retry_seconds=30)
    try:
        client = client_with(create)
        result = await client.chat(
            [{"role": "user", "content": "go"}], on_delta=lambda _d: None, lane="worker"
        )
        assert calls["n"] >= 2 and result["tool_calls"], calls
    finally:
        restore_config(saved)
    print("[a_server_error_inside_the_stream_is_retried] OK")


def test_stream_errors_as_openrouter_sends_them() -> None:
    import httpx
    from openai import APIError

    from taskgenie.llm import _rate_limited_in_stream, _transient_in_stream

    request = httpx.Request("POST", "http://x/v1/chat/completions")
    for body, transient, rate in (
        (
            {"code": "server_error", "message": "Provider disconnected unexpectedly"},
            True,
            False,
        ),
        ({"code": 429, "message": "slow down"}, True, True),
        ({"code": "invalid_request", "message": "bad"}, False, False),
    ):
        e = APIError(body["message"], request, body=body)
        assert _transient_in_stream(e) is transient, body
        assert _rate_limited_in_stream(e) is rate, body
    print("[stream_errors_as_openrouter_sends_them] OK")


async def _async_tests(root: Path) -> None:
    await test_an_outage_is_ridden_out(root / "outage")
    await test_the_model_is_found_through_an_outage()
    await test_the_server_is_back_at_the_probes_first_words()
    await test_trouble_after_a_recovery_is_new_trouble()
    await test_a_flapping_server_is_ridden_out()
    await test_rate_limits_wait_without_stopping_others()
    await test_a_request_that_never_works_stops()
    await test_a_request_that_fails_alone_stops()
    await test_a_server_error_inside_the_stream_is_retried()


def main() -> int:
    root = Path(tempfile.mkdtemp(prefix="tg-model-retries-"))
    (root / "outage").mkdir()
    asyncio.run(_async_tests(root))
    test_giving_up_raises_a_new_error_each_time()
    test_stream_errors_as_openrouter_sends_them()
    print("All model-retry tests passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
