"""What the model client sends and makes of the reply: limits on a reply's
length, settings a model refuses, which conversation a request belongs to,
the key's endpoint, and a stream's tool calls.

Retries: `tests/test_model_retries.py`. Pictures: `tests/test_pictures.py`.

Standalone: `python -m tests.test_model_client`. No model is used.
"""

from __future__ import annotations

import asyncio
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from aiohttp import web
from aiohttp.test_utils import TestServer

from taskgenie.config import CONFIG, _resolve_api_key
from taskgenie.events import SESSION_ID
from taskgenie.llm import LMStudioClient, coalesce_user_turns
from tests.fakes import api_refusal, chunk, client_with_models, ok_reply
from tests.helpers import isolated, restore_config, set_config

# -- how long a reply may be --------------------------------------------------------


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


async def test_the_reply_fits_the_window() -> None:
    """vLLM refuses prompt + max_tokens past the model's length (as a
    context error): with a 32K window and 32K replies, nothing went."""
    sent: list[dict[str, Any]] = []

    async def create(**kw: Any) -> Any:
        sent.append(kw)
        return ok_reply()

    saved = set_config(ctx_window_tokens=32768, max_output_tokens=32768, stream=False)
    try:
        client = client_with_models(create)
        await client.chat(
            [{"role": "user", "content": "x" * 30_000}], lane="worker"
        )  # ~10K tokens
        # (A fair estimate of the prompt -- 30,000 characters, ~7,500 tokens;
        # a server that says the real size gets an exact limit: round 5.)
        assert 1024 <= sent[0]["max_tokens"] <= 32768 - 7_000, sent[0]["max_tokens"]
        await client.chat([{"role": "user", "content": "short"}], lane="worker")
        assert sent[1]["max_tokens"] > 30_000, sent[1]["max_tokens"]
    finally:
        restore_config(saved)
    print("[the_reply_fits_the_window] OK")


async def test_the_reply_limit_the_server_says() -> None:
    """vLLM says the prompt's real size when prompt + max_tokens don't fit:
    the request goes once more with exactly the room there is."""
    sent: list[int] = []

    async def create(**kw: Any) -> Any:
        sent.append(kw["max_tokens"])
        if kw["max_tokens"] + 28000 > 32768:  # (the real prompt: 28,000)
            raise api_refusal(
                400,
                "This model's maximum context length is 32768 tokens. However, you "
                "requested 33768 tokens (28000 in the messages, 5768 in the completion).",
            )
        return ok_reply()

    saved = set_config(ctx_window_tokens=32768, max_output_tokens=32768, stream=False)
    try:
        client = client_with_models(create)
        await client.chat([{"role": "user", "content": "x" * 80_000}], lane="worker")
        assert sent[-1] == 32768 - 28000 - 16 and len(sent) == 2, sent
    finally:
        restore_config(saved)
    print("[the_reply_limit_the_server_says] OK")


def test_the_room_newer_servers_say() -> None:
    import httpx
    from openai import BadRequestError

    from taskgenie.llm import _room_for_reply

    def refusal(text: str) -> Exception:
        request = httpx.Request("POST", "http://x/v1/chat/completions")
        return BadRequestError(
            text, response=httpx.Response(400, request=request), body=None
        )

    for text in (
        (
            "'max_tokens' or 'max_completion_tokens' is too large: 12000. This model's "
            "maximum context length is 32768 tokens and your request has 21000 input "
            "tokens (12000 > 32768 - 21000)."
        ),
        (
            "Requested token count exceeds the model's maximum context length of 32768 "
            "tokens. You requested a total of 33000 tokens: 21000 tokens from the input "
            "messages and 12000 tokens for the completion."
        ),
        (
            "This model's maximum context length is 32768 tokens. However, you requested "
            "33000 tokens (21000 in the messages, 12000 in the completion)."
        ),
    ):
        assert _room_for_reply(refusal(text)) == 32768 - 21000 - 16, text
    print("[the_room_newer_servers_say] OK")


# -- what's sent --------------------------------------------------------------------


def test_coalesce_user_turns() -> None:
    msgs = [
        {"role": "system", "content": "s"},
        {"role": "user", "content": "task"},
        {"role": "user", "content": "[archived summary of 4 earlier messages]: ..."},
        {"role": "assistant", "content": "ok"},
        {"role": "user", "content": "a"},
        {"role": "user", "content": "b", "name": "x"},  # richer shape: untouched
        {"role": "user", "content": [{"type": "text", "text": "parts"}]},
    ]
    out = coalesce_user_turns(msgs)
    assert [m["role"] for m in out] == [
        "system",
        "user",
        "assistant",
        "user",
        "user",
        "user",
    ]
    assert out[1]["content"] == "task\n\n[archived summary of 4 earlier messages]: ..."
    assert msgs[1]["content"] == "task", "input list must not be mutated"
    print("[coalesce_user_turns] OK")


async def test_a_model_without_temperature() -> None:
    sent: list[dict[str, Any]] = []

    async def create(**kw: Any) -> Any:
        sent.append(dict(kw))
        if "temperature" in kw:
            raise api_refusal(
                400,
                "Unsupported value: 'temperature' does not support 0.1 with this "
                "model. Only the default (1) value is supported.",
            )
        return ok_reply()

    saved = set_config(stream=False)
    try:
        client = client_with_models(create)
        assert (await client.chat([{"role": "user", "content": "hi"}], lane="worker"))[
            "content"
        ] == "ok"
        await client.chat([{"role": "user", "content": "again"}], lane="worker")
        assert [("temperature" in k) for k in sent] == [True, False, False], sent
    finally:
        restore_config(saved)
    print("[a_model_without_temperature] OK")


async def test_requests_name_their_conversation() -> None:
    sent: list[dict[str, Any]] = []

    async def create(**kwargs):
        sent.append(kwargs)
        from types import SimpleNamespace

        msg = SimpleNamespace(content="ok", tool_calls=None)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=msg, finish_reason="stop")],
            usage=SimpleNamespace(prompt_tokens=1, completion_tokens=1),
        )

    from types import SimpleNamespace

    client = LMStudioClient()
    client._make_client = lambda: SimpleNamespace(  # type: ignore[method-assign]
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))
    )
    client._model = "m"
    token = SESSION_ID.set("s1")
    try:
        await client.chat(
            [{"role": "user", "content": "hi"}], agent_id="a1", lane="worker"
        )
        await client.chat(
            [{"role": "user", "content": "hi"}],
            agent_id="a1",
            conversation="a1/archivist",
            lane="worker",
        )
    finally:
        SESSION_ID.reset(token)
    assert sent[0]["extra_body"] == {CONFIG.conversation_field: "s1/a1"}, sent[0]
    assert sent[1]["extra_body"] == {CONFIG.conversation_field: "s1/a1/archivist"}
    real = LMStudioClient()._make_client()
    assert real.max_retries == 0, "the SDK must not retry inside a model slot"
    assert real.timeout.read == CONFIG.request_timeout_seconds
    print("[requests_name_their_conversation] OK")


def test_the_openai_key_stays_with_its_endpoint() -> None:
    saved = {
        k: os.environ.get(k)
        for k in (
            "TASKGENIE_API_KEY",
            "OPENAI_API_KEY",
            "TASKGENIE_BASE_URL",
            "OPENAI_BASE_URL",
        )
    }
    try:
        os.environ.pop("TASKGENIE_API_KEY", None)
        os.environ.pop("OPENAI_BASE_URL", None)
        os.environ["OPENAI_API_KEY"] = "sk-secret"
        os.environ["TASKGENIE_BASE_URL"] = "http://192.168.1.5:1234/v1"
        assert _resolve_api_key() == "lm-studio", "sent to a LAN server"
        os.environ["TASKGENIE_BASE_URL"] = "https://api.openai.com/v1"
        assert _resolve_api_key() == "sk-secret"
        os.environ.pop("TASKGENIE_BASE_URL")
        os.environ["OPENAI_BASE_URL"] = "https://my-provider.example/v1"
        assert _resolve_api_key() == "sk-secret", "the pair the user set up"
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    print("[the_openai_key_stays_with_its_endpoint] OK")


# -- what comes back, and the line --------------------------------------------------


def test_streamed_calls_go_by_their_id() -> None:
    from taskgenie.llm import _StreamAccumulator

    acc = _StreamAccumulator(lambda _d: None)
    for delta in (
        {
            "tool_calls": [
                {"index": 0, "id": "call_a", "name": "read", "arguments": '{"path":'}
            ]
        },
        {
            "tool_calls": [
                {"index": 0, "id": "call_b", "name": "read", "arguments": '{"path":'}
            ]
        },
        {"tool_calls": [{"index": 0, "arguments": ' "b"}'}]},
        {"tool_calls": [{"index": None, "id": "call_a", "arguments": ' "a"}'}]},
    ):
        acc.feed(chunk(delta))
    calls = {c["id"]: c["arguments"] for c in acc.result()["tool_calls"]}
    assert calls == {"call_a": '{"path": "a"}', "call_b": '{"path": "b"}'}, calls
    print("[streamed_calls_go_by_their_id] OK")


async def test_system_lane_is_capped_and_separate() -> None:
    """System calls (the Archivist) are capped on their own, and nothing --
    system calls included -- ever exceeds the server's slots."""
    live = {"agent": 0, "system": 0, "total": 0}
    peak = {"agent": 0, "system": 0, "total": 0}

    async def fake_create(**kwargs):
        lane = "system" if kwargs["messages"][0]["content"] == "sys-lane" else "agent"
        live[lane] += 1
        live["total"] += 1
        for key in (lane, "total"):
            peak[key] = max(peak[key], live[key])
        await asyncio.sleep(0.05)
        live[lane] -= 1
        live["total"] -= 1
        msg = SimpleNamespace(content="ok", tool_calls=None)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=msg, finish_reason="stop")],
            usage=SimpleNamespace(prompt_tokens=1, completion_tokens=1),
        )

    client = LMStudioClient()
    client._make_client = lambda: SimpleNamespace(  # type: ignore[method-assign]
        chat=SimpleNamespace(completions=SimpleNamespace(create=fake_create))
    )
    client._model = "m"
    calls = [
        client.chat([{"role": "system", "content": "sys-lane"}], lane="system")
        for _ in range(5)
    ] + [
        client.chat([{"role": "system", "content": "agent-lane"}], lane="worker")
        for _ in range(5)
    ]
    await asyncio.gather(*calls)
    assert peak["system"] == CONFIG.max_concurrent_system_llm, peak
    assert peak["total"] == CONFIG.max_concurrent_llm, peak
    print("[system_lane_is_capped_and_separate] OK")


async def _async_tests(root: Path) -> None:
    await test_replies_have_a_length_limit(root / "limit")
    await test_the_reply_fits_the_window()
    await test_the_reply_limit_the_server_says()
    await test_a_model_without_temperature()
    await test_requests_name_their_conversation()
    await test_system_lane_is_capped_and_separate()


def main() -> int:
    root = Path(tempfile.mkdtemp(prefix="tg-model-client-"))
    (root / "limit").mkdir()
    asyncio.run(_async_tests(root))
    test_the_room_newer_servers_say()
    test_coalesce_user_turns()
    test_the_openai_key_stays_with_its_endpoint()
    test_streamed_calls_go_by_their_id()
    print("All model-client tests passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
