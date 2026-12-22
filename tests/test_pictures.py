"""Pictures in a request: what one costs, and what's done with a server or a
model that takes only so many, or none.

How an agent looks at one: `tests/test_view_image.py`.

Standalone: `python -m tests.test_pictures`. No model is used.
"""

from __future__ import annotations

import asyncio
import json
import struct
import sys
from typing import Any

from taskgenie import images
from tests.fakes import api_refusal, client_with_models, ok_reply
from tests.helpers import make_png, restore_config, set_config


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
    shots = [images.data_url("image/png", make_png(10 + i, 10)) for i in range(3)]
    sent: list[list[str]] = []

    async def create(**kw: Any) -> Any:
        urls = _urls(kw["messages"])
        sent.append(urls)
        if len(urls) > 1:
            raise api_refusal(400, "At most 1 image(s) may be provided in one request.")
        return ok_reply()

    saved = set_config(stream=False)
    try:
        client = client_with_models(create)
        await client.chat(_history(shots[0], shots[1]), lane="worker")
        assert sent[-1] == [shots[1]], "the newest went"
        before = len(sent)
        await client.chat(_history(*shots), lane="worker")
        assert sent[before:] == [[shots[2]]], "learned: only the newest, at once"
        assert not client._bad_pictures and "m" not in client.no_pictures
    finally:
        restore_config(saved)
    print("[a_server_that_takes_one_picture_per_request] OK")


async def test_pictures_by_position_and_only_named_limits() -> None:
    shot = images.data_url("image/png", make_png(20, 20))
    other = images.data_url("image/png", make_png(21, 21))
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
            raise api_refusal(400, "invalid image")
        return ok_reply()

    saved = set_config(stream=False)
    try:
        client = client_with_models(create)
        await client.chat(_history(shot), lane="worker")  # carried fine: good
        await client.chat(_history(shot, other), lane="worker")
        assert "m" not in client._picture_limits, client._picture_limits
        assert images.picture_key(other) in client._bad_pictures
        assert images.picture_key(shot) not in client._bad_pictures, (
            "it went through before"
        )
    finally:
        restore_config(saved)
    print("[pictures_by_position_and_only_named_limits] OK")


async def test_too_many_pictures_unnamed_is_learned() -> None:
    """Refused for the number of pictures without a limit named, with every
    picture fine before: a refused request, a retry and a check at every
    turn. It's learned as one fewer."""
    from taskgenie import images

    a = images.data_url("image/png", make_png(20, 20))
    b = images.data_url("image/png", make_png(21, 21))
    sent: list[int] = []

    async def create(**kw: Any) -> Any:
        sent.append(len(_urls(kw["messages"])))
        if len(_urls(kw["messages"])) > 1:
            raise api_refusal(400, "invalid request")
        return ok_reply()

    saved = set_config(stream=False)
    try:
        client = client_with_models(create)
        await client.chat(_history(a), lane="worker")
        await client.chat(_history(b), lane="worker")  # each fine alone
        await client.chat(_history(a, b), lane="worker")  # refused, retried without
        assert client._picture_limits.get("m") == 1, client._picture_limits
        sent.clear()
        await client.chat(_history(a, b), lane="worker")
        assert sent == [1], sent  # one request, the newest picture
    finally:
        restore_config(saved)
    print("[too_many_pictures_unnamed_is_learned] OK")


async def test_the_picture_check_decides_only_when_told() -> None:
    """Any refusal of the check made the model "no pictures" for the life
    of the process; now only one that says images aren't supported."""
    shot = images.data_url("image/png", make_png(30, 30))

    async def create(**kw: Any) -> Any:
        if _urls(kw["messages"]):
            raise api_refusal(400, "invalid image: could not decode")  # the check too
        return ok_reply()

    saved = set_config(stream=False)
    try:
        client = client_with_models(create)
        await client.chat(_history(shot), lane="worker")
        assert "m" not in client.no_pictures, "a refusal that says nothing"
    finally:
        restore_config(saved)
    import base64

    png = base64.b64decode(images.tiny_png().partition(",")[2])
    assert images.image_info(png).width == 64  # type: ignore[union-attr]
    print("[the_picture_check_decides_only_when_told] OK")


def test_history_pictures_come_on_demand() -> None:
    from taskgenie.images import ImageReply, data_url
    from taskgenie.web.server import _picture_placeholders

    url = data_url("image/png", b"\x89PNG\r\n\x1a\n" + b"\x00" * 3000)
    messages = [
        {"role": "user", "content": "look"},
        {
            "role": "tool",
            "tool_call_id": "v",
            "content": ImageReply("shot.png", url).content(),
        },
    ]
    out = _picture_placeholders(messages)
    assert out[0] is messages[0]
    picture = out[1]["content"][1]
    from taskgenie.web.server import _picture_id

    assert picture == {
        "type": "picture",
        "id": _picture_id(url),
        "n": 0,
        "kind": "png",
        "bytes": len(url.partition(",")[2]) * 3 // 4,
    }
    assert "base64" not in json.dumps(out)
    # The id names the picture, not its place: the same in any history.
    assert _picture_id(url) != _picture_id(url[:-4] + "AAAA")
    print("[history_pictures_come_on_demand] OK")


async def _async_tests() -> None:
    await test_a_server_that_takes_one_picture_per_request()
    await test_pictures_by_position_and_only_named_limits()
    await test_too_many_pictures_unnamed_is_learned()
    await test_the_picture_check_decides_only_when_told()


def main() -> int:
    asyncio.run(_async_tests())
    test_a_gif_is_as_big_as_its_frames()
    test_history_pictures_come_on_demand()
    print("All picture tests passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
