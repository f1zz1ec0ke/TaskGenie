"""The MCP client: its config file, the names its tools get, calls that time
out or are lost, and closing.

Starting the servers: `tests/test_mcp_start.py`.

Standalone: `python -m tests.test_mcp_client`. No model is used.
"""

from __future__ import annotations

import asyncio
import contextlib
import io
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

from taskgenie.config import CONFIG
from taskgenie.mcp_client import MCPClient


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


async def test_mcp_config_shapes_and_lost_calls(tmp_path: Path) -> None:
    """A well-formed mcp.json of the wrong shape crashed TaskGenie at start
    (a restart loop); a call whose connection died during it was made again
    (a commit, a message: twice); closing swallowed its caller's cancel."""
    from types import SimpleNamespace

    from taskgenie import mcp_client
    from taskgenie.mcp_client import MCPClient

    tmp_path.mkdir(parents=True, exist_ok=True)
    for raw in ('{"mcpServers": []}', "[]", '"x"', '{"mcpServers": {"a": 5}}'):
        path = tmp_path / "mcp.json"
        path.write_text(raw, encoding="utf-8")
        client = await MCPClient.from_config(path)
        assert client.registered_tools == [], raw

    calls = {"n": 0}

    class _Session:
        async def call_tool(self, **_kw: Any) -> Any:
            calls["n"] += 1
            raise RuntimeError("Connection closed")

    client = MCPClient()
    client._connections["s"] = SimpleNamespace(session=_Session())  # type: ignore[assignment]

    async def reconnect(_name: str, _old: Any) -> bool:
        return True

    client._reconnect = reconnect  # type: ignore[method-assign]
    out = await client._call_tool("s", "commit", {})
    assert calls["n"] == 1 and "may or may not have" in out, (calls, out)

    conn = mcp_client._Connection.__new__(mcp_client._Connection)
    conn._done = asyncio.Event()
    conn._task = asyncio.ensure_future(asyncio.sleep(30))
    closing = asyncio.ensure_future(conn.close())
    await asyncio.sleep(0.05)
    closing.cancel()
    try:
        await closing
        raise AssertionError("close() swallowed its caller's cancellation")
    except asyncio.CancelledError:
        pass
    print("[mcp_config_shapes_and_lost_calls] OK")


def test_mcp_tool_names_any_api_takes() -> None:
    from taskgenie.mcp_client import _tool_name

    assert _tool_name("files.read") == "files_read"
    assert _tool_name("my server__do it") == "my_server__do_it"
    long = _tool_name("x" * 100)
    assert len(long) == 64 and long != _tool_name("x" * 99)
    print("[mcp_tool_names_any_api_takes] OK")


class _HungSession:
    """Mock ClientSession whose call_tool never returns."""

    async def call_tool(self, name: str, arguments: dict) -> None:
        # Sleep way past any reasonable timeout. The test uses a tiny
        # CONFIG.mcp_call_timeout_seconds so wait_for will fire quickly.
        await asyncio.sleep(60.0)
        raise AssertionError("call_tool should not have completed")


async def test_mcp_call_tool_timeout_returns_specific_error() -> None:
    """A hung MCP server must produce the timeout marker, not block."""
    from types import SimpleNamespace

    client = MCPClient()
    client._connections["fake"] = SimpleNamespace(session=_HungSession())  # type: ignore[assignment]
    original_timeout = CONFIG.mcp_call_timeout_seconds
    object.__setattr__(CONFIG, "mcp_call_timeout_seconds", 1)
    try:
        result = await client._call_tool("fake", "do_thing", {"arg": "x"})
    finally:
        object.__setattr__(CONFIG, "mcp_call_timeout_seconds", original_timeout)

    assert "[MCP_ERROR]" in result, result
    assert "timed out" in result, result
    assert "fake.do_thing" in result, result
    print("[mcp_call_tool_timeout_returns_specific_error] OK")


class _ExplodingConnection:
    """A server connection whose close() raises."""

    async def close(self) -> None:
        raise RuntimeError("simulated cleanup failure")


async def test_mcp_close_logs_cleanup_errors_to_stderr() -> None:
    """A cleanup failure during close() used to vanish silently. Now it
    surfaces on stderr so a hung shutdown is debuggable."""
    client = MCPClient()
    client._connections["x"] = _ExplodingConnection()  # type: ignore[assignment]
    buf = io.StringIO()
    with contextlib.redirect_stderr(buf):
        await client.close()
    output = buf.getvalue()
    assert "mcp_client" in output, output
    assert "cleanup error" in output, output
    assert "RuntimeError" in output, output
    assert "simulated cleanup failure" in output, output
    print("[mcp_close_logs_cleanup_errors_to_stderr] OK")


async def test_mcp_close_is_idempotent_after_error() -> None:
    """Second close() after a failed first close() must not double-log
    or re-raise -- _closed guards it."""
    client = MCPClient()
    client._connections["x"] = _ExplodingConnection()  # type: ignore[assignment]
    buf = io.StringIO()
    with contextlib.redirect_stderr(buf):
        await client.close()
        await client.close()
    # Only one "cleanup error" line.
    assert buf.getvalue().count("cleanup error") == 1, buf.getvalue()
    print("[mcp_close_is_idempotent_after_error] OK")


async def _async_tests(root: Path) -> None:
    await test_mcp_json_is_read_as_utf8(root / "mcp")
    await test_mcp_config_shapes_and_lost_calls(root / "mcp-config-shapes")
    await test_mcp_call_tool_timeout_returns_specific_error()
    await test_mcp_close_logs_cleanup_errors_to_stderr()
    await test_mcp_close_is_idempotent_after_error()


def main() -> int:
    root = Path(tempfile.mkdtemp(prefix="tg-mcp-client-"))
    for name in ("mcp", "mcp-config-shapes"):
        (root / name).mkdir()
    asyncio.run(_async_tests(root))
    test_mcp_tool_names_any_api_takes()
    print("All MCP-client tests passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
