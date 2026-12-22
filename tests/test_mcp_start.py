"""MCP servers at start and when they go: one that never answers, several at
once, and what a result with a picture in it is to an agent.

Run: python -m tests.test_mcp_start
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from taskgenie.images import ImageReply
from taskgenie.llm import LLM
from taskgenie.mcp_client import MCPClient, _Connection
from taskgenie.org import current_org
from taskgenie.tools.registry import REGISTRY
from tests.test_review_full1 import _team
from tests.test_review_round4 import _restore, _setting
from tests.test_review_rt4 import ScriptLLM, _install, reply, tc
from tests.test_view_image import _png, _png_header

GOOD = """\
import sys, time
from mcp.server.fastmcp import FastMCP
time.sleep(float(sys.argv[2]))
app = FastMCP(sys.argv[1])
@app.tool()
def hello() -> str:
    return "from " + sys.argv[1]
app.run()
"""
# Starts, says who it is, and never answers.
SILENT = """\
import os, sys, time
open(sys.argv[1], "w").write(str(os.getpid()))
time.sleep(600)
"""


def _config(folder: Path, servers: dict[str, list[str]]) -> Path:
    path = folder / "mcp.json"
    spec = {n: {"command": sys.executable, "args": a} for n, a in servers.items()}
    path.write_text(json.dumps({"mcpServers": spec}), encoding="utf-8")
    return path


def _gone(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    # (A zombie its supervisor hasn't collected yet is gone too.)
    return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] == "Z"


async def test_a_silent_server_doesnt_hold_up_the_start() -> None:
    """TaskGenie's start waits for its MCP servers before its UI comes up:
    one that never answered `initialize` meant no UI, ever, and no word why.
    It's stopped after TASKGENIE_MCP_CONNECT_TIMEOUT; the others work."""
    folder = Path(tempfile.mkdtemp())
    folder.chmod(0o777)
    (folder / "good.py").write_text(GOOD)
    (folder / "silent.py").write_text(SILENT)
    pid_file = folder / "silent.pid"
    config = _config(
        folder,
        {
            "silent": [str(folder / "silent.py"), str(pid_file)],
            "good": [str(folder / "good.py"), "good", "0"],
        },
    )
    saved = _setting(mcp_connect_timeout_seconds=8)
    try:
        started = time.monotonic()
        client = await asyncio.wait_for(MCPClient.from_config(config), 40)
        took = time.monotonic() - started
        try:
            assert 8 <= took < 25, took
            assert client.registered_tools == ["hello"], client.registered_tools
            assert set(client.connect_errors) == {"silent"}, client.connect_errors
            why = client.connect_errors["silent"]
            assert "didn't answer within 8s" in why and "CONNECT_TIMEOUT" in why, why
            pid = int(pid_file.read_text())
            for _ in range(100):
                if _gone(pid):
                    break
                await asyncio.sleep(0.05)
            assert _gone(pid), "the silent server was left running"
            assert await client._call_tool("good", "hello", {}) == "from good"
        finally:
            await client.close()
    finally:
        _restore(saved)
    print("[a_silent_server_doesnt_hold_up_the_start] OK")


async def test_servers_start_together_and_keep_their_order() -> None:
    """All at once, and still the same names each time: the first of the
    config keeps the plain one, whichever answered first."""
    folder = Path(tempfile.mkdtemp())
    folder.chmod(0o755)
    (folder / "good.py").write_text(GOOD)
    script = str(folder / "good.py")
    delays = {"slow": "2", "quick": "0", "last": "2"}
    config = _config(folder, {n: [script, n, d] for n, d in delays.items()})
    open_at_once = {"now": 0, "most": 0}
    real = _Connection.open

    async def counted(self: _Connection) -> Any:
        open_at_once["now"] += 1
        open_at_once["most"] = max(open_at_once.values())
        try:
            return await real(self)
        finally:
            open_at_once["now"] -= 1

    _Connection.open = counted  # type: ignore[method-assign]
    try:
        client = await asyncio.wait_for(MCPClient.from_config(config), 60)
    finally:
        _Connection.open = real  # type: ignore[method-assign]
    try:
        assert client.connect_errors == {}, client.connect_errors
        assert open_at_once["most"] == 3, open_at_once
        names = ["hello", "quick__hello", "last__hello"]
        assert client.registered_tools == names, client.registered_tools
    finally:
        await client.close()
    print("[servers_start_together_and_keep_their_order] OK")


async def test_calls_dont_queue_up_to_reconnect() -> None:
    """A server that's gone and doesn't come back: ten agents calling it each
    waited for the ones before to try, then tried again themselves."""
    client = MCPClient()
    tries = {"n": 0}

    async def closed(**_kw: Any) -> Any:
        raise type("ClosedResourceError", (Exception,), {})("gone")

    async def close() -> None:
        pass

    broken = SimpleNamespace(session=SimpleNamespace(call_tool=closed), close=close)
    client._connections["s"] = broken  # type: ignore[assignment]
    client._specs["s"] = {}

    async def connect(_name: str, _spec: Any, **_kw: Any) -> Any:
        tries["n"] += 1
        await asyncio.sleep(0.1)
        raise TimeoutError("started, but didn't answer")

    client._connect_server = connect  # type: ignore[method-assign]
    outs = await asyncio.gather(*(client._call_tool("s", "x", {}) for _ in range(10)))
    assert all(str(o).startswith("[MCP_ERROR]") for o in outs), outs
    assert tries["n"] == 1, tries
    await client._call_tool("s", "x", {})  # (a later call tries for itself)
    assert tries["n"] == 2, tries
    print("[calls_dont_queue_up_to_reconnect] OK")


def _item(kind: str, data: bytes) -> SimpleNamespace:
    return SimpleNamespace(type=kind, data=base64.b64encode(data).decode())


async def test_a_picture_in_a_result_is_a_picture() -> None:
    """A screenshot tool's picture came back as its repr: 80,000 characters
    of base64 in the history. It's shown, like view_image's, or named."""
    # (Bytes a PNG reader ignores after its end: a picture of a real size.)
    png = _png(300, 200) + b"\0" * 60_000
    text = SimpleNamespace(type="text", text="Page loaded.")
    blob = SimpleNamespace(
        type="resource",
        resource=SimpleNamespace(blob=base64.b64encode(b"\0" * 9000).decode()),
    )
    content: list[Any] = [text, _item("image", png), _item("audio", b"\0" * 5000), blob]

    class _Session:
        async def call_tool(self, **_kw: Any) -> Any:
            return SimpleNamespace(content=content, isError=False)

    async def close() -> None:
        pass

    client = MCPClient()
    connection = SimpleNamespace(session=_Session(), close=close)
    client._connections["s"] = connection  # type: ignore[assignment]
    client._register_mcp_tool(
        "s", SimpleNamespace(name="shot", description="A shot.", inputSchema=None)
    )
    llm = ScriptLLM(
        {
            "Dev": lambda n, _m: reply(
                tc(f"c{n}", "shot") if n == 0 else tc("end", "complete", report="ok")
            )
        }
    )
    try:
        for vision, refused in ((True, False), (False, False), (True, True)):
            saved = _setting(vision=vision)
            restore = _install(llm)
            llm.turns.clear()
            model, LLM._model = LLM._model, "m"
            if refused:
                LLM.no_pictures.add("m")
            try:
                dev = _team()[2]
                assert (await dev.run("take a shot")).kind == "done"
                got = next(m for m in dev.messages if m.get("tool_call_id") == "c0")
                shown = isinstance(got["content"], list)
                assert shown == (vision and not refused), (vision, refused)
                said = got["content"][0]["text"] if shown else got["content"]
                assert said.startswith("Page loaded.\n[image, 59 KB"), said
                assert "[audio, 4 KB]" in said and "[resource, 8 KB]" in said, said
                assert len(said) < 200, len(said)
                if shown:
                    url = got["content"][1]["image_url"]["url"]
                    assert base64.b64decode(url.partition(",")[2]) == png
            finally:
                LLM.no_pictures.discard("m")
                LLM._model = model
                restore()
                _restore(saved)
        # Too many pixels, or not a picture at all: named.
        for data in (_png_header(20_000, 20_000), b"not a picture"):
            content[:] = [_item("image", data)]
            out = await client._call_tool("s", "shot", {}, pictures=True)
            assert out == "[image, 1 KB]", out
        content[:] = [_item("image", png), _item("image", png)]
        two = await client._call_tool("s", "shot", {}, pictures=True)
        assert isinstance(two, ImageReply), two
        assert two.text == "[image, 59 KB: the picture follows]\n[image, 59 KB]"
    finally:
        await client.close()
        assert REGISTRY.get("shot") is None and current_org() is not None
    print("[a_picture_in_a_result_is_a_picture] OK")


async def _async_tests() -> None:
    await test_a_silent_server_doesnt_hold_up_the_start()
    await test_servers_start_together_and_keep_their_order()
    await test_calls_dont_queue_up_to_reconnect()
    await test_a_picture_in_a_result_is_a_picture()


def main() -> int:
    asyncio.run(_async_tests())
    print("All MCP start tests passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
