"""MCP client: spawns stdio MCP servers and registers their tools as work tools.

Lives for the duration of a TaskGenie run. Owns an AsyncExitStack that holds
each server's stdio + ClientSession contexts; closing the client cleanly
shuts every subprocess down.
"""

from __future__ import annotations

import asyncio
import json
import logging
import sys
from contextlib import AsyncExitStack
from pathlib import Path
from typing import Any

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from taskgenie.config import CONFIG
from taskgenie.tools.registry import REGISTRY

logger = logging.getLogger(__name__)


class MCPClient:
    def __init__(self) -> None:
        self._stack = AsyncExitStack()
        self._sessions: dict[str, ClientSession] = {}
        self._registered_tools: list[str] = []
        self._connect_errors: dict[str, str] = {}
        self._closed = False
        # The loop the servers' connections belong to (the UI's). Agents
        # call from their sessions' threads: their calls run here.
        self._loop: asyncio.AbstractEventLoop | None = None

    @classmethod
    async def from_config(cls, config_path: str | Path) -> MCPClient:
        client = cls()
        path = Path(config_path)
        if not path.exists():
            return client
        try:
            # UTF-8, whatever the system's code page (cp1252 on most Windows
            # machines would garble or refuse non-ASCII paths and values).
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (ValueError, OSError) as e:  # bad JSON, not UTF-8, unreadable
            client._connect_errors["<config>"] = f"can't read {path}: {e}"
            return client
        servers = raw.get("mcpServers", {})
        await client._connect_all(servers)
        return client

    @property
    def registered_tools(self) -> list[str]:
        return list(self._registered_tools)

    @property
    def connect_errors(self) -> dict[str, str]:
        return dict(self._connect_errors)

    async def _connect_all(self, servers: dict[str, Any]) -> None:
        self._loop = asyncio.get_running_loop()
        await self._stack.__aenter__()
        for name, spec in servers.items():
            if name.startswith("_") or not isinstance(spec, dict):
                continue
            try:
                await self._connect_server(name, spec)
                logger.info(f"Connected to MCP server: {name}")
            except Exception as e:  # noqa: BLE001 -- one bad server must not stop the others or the run
                logger.error(f"MCP server {name} failed: {e}")
                self._connect_errors[name] = f"{type(e).__name__}: {e}"

    async def _connect_server(self, name: str, spec: dict[str, Any]) -> None:
        if spec.get("docker"):
            # In a container (taskgenie/sandbox.py): it sees none of this
            # machine's files and only its own `env`.
            from taskgenie.sandbox import SANDBOX

            error = await SANDBOX.ensure_ready(
                snippets=False,
                egress=(spec["docker"] or {}).get("network") == "packages",
            )
            if error:
                raise RuntimeError(error)
            docker_args, client_env = SANDBOX.mcp_argv(spec, spec.get("env"))
            params = StdioServerParameters(
                command=SANDBOX.docker or "docker", args=docker_args, env=client_env
            )
        else:
            params = StdioServerParameters(
                command=spec["command"],
                args=spec.get("args", []),
                env=spec.get("env"),
                cwd=spec.get("cwd"),
            )
        read, write = await self._stack.enter_async_context(stdio_client(params))
        session = await self._stack.enter_async_context(ClientSession(read, write))
        await session.initialize()
        tools_result = await session.list_tools()
        self._sessions[name] = session
        for tool in tools_result.tools:
            self._register_mcp_tool(name, tool)

    def _register_mcp_tool(self, server_name: str, tool: Any) -> None:
        original_name = tool.name
        registered_name = original_name
        if REGISTRY.get(registered_name) is not None:
            # Collision with another tool (built-in or another MCP server) —
            # namespace with the server name.
            registered_name = f"{server_name}__{original_name}"
            if REGISTRY.get(registered_name) is not None:
                # Append to per-server errors rather than clobbering. With
                # multiple collisions per server, the previous code only
                # surfaced the last one to the operator.
                msg = (
                    f"could not register {original_name}: "
                    "name conflict even after prefixing"
                )
                prior = self._connect_errors.get(server_name)
                self._connect_errors[server_name] = f"{prior}; {msg}" if prior else msg
                return

        schema = {
            "type": "function",
            "function": {
                "name": registered_name,
                "description": tool.description or f"(MCP tool from {server_name})",
                "parameters": tool.inputSchema or {"type": "object", "properties": {}},
            },
        }

        async def dispatcher(agent: Any, args: dict[str, Any]) -> str:
            return await self._call_on_own_loop(server_name, original_name, args)

        REGISTRY.register(
            schema,
            kind="work",
            version="mcp",
            source=f"mcp:{server_name}",
            dispatcher=dispatcher,
        )
        self._registered_tools.append(registered_name)

    async def _call_on_own_loop(
        self, server_name: str, original_name: str, args: dict[str, Any]
    ) -> str:
        """`_call_tool` on the loop the server's connection lives on (the
        caller is usually a session's thread). Cancelling the caller
        cancels the call."""
        loop = self._loop
        if loop is None or loop is asyncio.get_running_loop():
            return await self._call_tool(server_name, original_name, args)
        try:
            future = asyncio.run_coroutine_threadsafe(
                self._call_tool(server_name, original_name, args), loop
            )
        except RuntimeError:
            return f"[MCP_ERROR] {server_name} is shut down"
        return await asyncio.wrap_future(future)

    async def _call_tool(
        self, server_name: str, original_name: str, args: dict[str, Any]
    ) -> str:
        session = self._sessions.get(server_name)
        if session is None:
            return f"[MCP_ERROR] no session for server {server_name}"
        try:
            result = await asyncio.wait_for(
                session.call_tool(name=original_name, arguments=args),
                timeout=CONFIG.mcp_call_timeout_seconds,
            )
        except TimeoutError:
            # A hung MCP server would otherwise block this worker forever.
            return (
                f"[MCP_ERROR] {server_name}.{original_name} timed out "
                f"after {CONFIG.mcp_call_timeout_seconds}s"
            )
        except Exception as e:  # noqa: BLE001 -- reported to the agent as [MCP_ERROR]
            return f"[MCP_ERROR] {server_name}.{original_name}: {type(e).__name__}: {e}"
        parts: list[str] = []
        for item in result.content:
            text = getattr(item, "text", None)
            if text:
                parts.append(text)
            else:
                parts.append(repr(item))
        body = "\n".join(parts) if parts else "(no content)"
        if result.isError:
            return f"[MCP_ERROR] {body}"
        return body

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for name in list(self._registered_tools):
            REGISTRY.unregister(name)
        self._registered_tools.clear()
        self._sessions.clear()
        try:
            await self._stack.aclose()
        except Exception as e:  # noqa: BLE001 -- best-effort shutdown; reported on stderr
            # Best-effort shutdown -- child processes may already be dying.
            # But log so a genuinely hung shutdown is visible. Stderr instead
            # of the Rich console so it doesn't get swallowed by an alt-screen
            # UI that's already torn down.
            print(
                f"[mcp_client] cleanup error in close(): {type(e).__name__}: {e}",
                file=sys.stderr,
            )
