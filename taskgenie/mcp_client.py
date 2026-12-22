"""MCP client: starts stdio MCP servers (in compose.yaml's mcp service, through
its runner: taskgenie/execd.py) and registers their tools as work tools.

Lives for the duration of a TaskGenie run. Each server's connection is held
by a task of its own (its stdio and ClientSession contexts are entered and
left there); a connection that closed -- the mcp container restarted, the
server crashed -- is made again on the next call. Closing the client shuts
every server down.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import logging
import re
import sys
from pathlib import Path
from typing import Any

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from taskgenie.config import CONFIG
from taskgenie.images import (
    MAX_IMAGE_BYTES,
    ImageReply,
    data_url,
    image_info,
    too_big,
)
from taskgenie.llm import LLM
from taskgenie.tools.registry import REGISTRY

logger = logging.getLogger(__name__)

# How long TaskGenie waits at start for the MCP servers' runner.
RUNNER_WAIT_SECONDS = 60.0
# What a call raises when the server's connection was already gone (anyio's
# errors on sending: the request never left) -- connected again, and the call
# made once more -- and when it went during the call (it may have run).
_NOT_SENT = ("ClosedResourceError", "BrokenResourceError")
_LOST = ("EndOfStream",)


def _not_sent(exc: BaseException) -> bool:
    return type(exc).__name__ in _NOT_SENT


def _lost_mid_call(exc: BaseException) -> bool:
    return type(exc).__name__ in _LOST or "connection closed" in str(exc).lower()


def _tool_name(name: str) -> str:
    """`name` as a tool name every API takes: letters, digits, _ and -, at
    most 64 (a long one keeps a hash of the rest, so two can't collide)."""
    safe = re.sub(r"[^A-Za-z0-9_-]", "_", name) or "tool"
    if len(safe) > 64:
        digest = hashlib.sha1(name.encode("utf-8"), usedforsecurity=False).hexdigest()[
            :8
        ]
        safe = f"{safe[:55]}_{digest}"
    return safe


def _picture_url(encoded: str) -> str | None:
    """A picture in a result as a data: URL, if it's one view_image would
    show (its kind, its size)."""
    if len(encoded) > MAX_IMAGE_BYTES * 4 // 3 + 4:
        return None
    try:
        data = base64.b64decode(encoded)
    except ValueError:
        return None
    info = image_info(data)
    if info is None or too_big(info):
        return None
    return data_url(info.mime, data)


def _reply(result: Any, pictures: bool) -> str | ImageReply:
    """A call's result, for the agent: its text, and the first picture as a
    picture if its model takes them (`pictures`). Any other data is only
    named: as text, one screenshot's base64 filled a third of a window."""
    parts: list[str] = []
    url: str | None = None
    for item in result.content:
        text = getattr(item, "text", None)
        blob = getattr(item, "data", None) or getattr(
            getattr(item, "resource", None), "blob", None
        )
        if text:
            parts.append(text)
        elif isinstance(blob, str):
            size = f"{item.type}, {max(1, len(blob) * 3 // 4 // 1024)} KB"
            shown = _picture_url(blob) if pictures and url is None else None
            url = url or shown
            parts.append(f"[{size}: the picture follows]" if shown else f"[{size}]")
        else:
            parts.append(repr(item))
    body = "\n".join(parts) if parts else "(no content)"
    if result.isError:
        return f"[MCP_ERROR] {body}"
    return ImageReply(body, url) if url else body


class _Connection:
    """One server's connection, held by a task of its own: its contexts are
    entered and left in that task (anyio's cancel scopes must be)."""

    def __init__(self, params: StdioServerParameters) -> None:
        self.params = params
        self.session: ClientSession | None = None
        self._done = asyncio.Event()
        self._task: asyncio.Task[None] | None = None

    async def open(self) -> Any:
        """Start the server and connect; its tools. One that never answers
        is given up after TASKGENIE_MCP_CONNECT_TIMEOUT, and stopped."""
        ready: asyncio.Future[Any] = asyncio.get_running_loop().create_future()
        self._task = asyncio.create_task(self._hold(ready), name="mcp-connection")
        limit = CONFIG.mcp_connect_timeout_seconds
        try:
            return await asyncio.wait_for(ready, limit)
        except BaseException as e:  # (cancelled too: nothing is left running)
            self._task.cancel()
            await asyncio.wait({self._task}, timeout=10)
            if isinstance(e, TimeoutError) and ready.cancelled():
                raise TimeoutError(
                    f"started, but didn't answer within {limit}s "
                    "(TASKGENIE_MCP_CONNECT_TIMEOUT)"
                ) from None
            raise

    async def _hold(self, ready: asyncio.Future[Any]) -> None:
        try:
            async with stdio_client(self.params) as (read, write):  # noqa: SIM117 -- left in this order
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    tools = await session.list_tools()
                    self.session = session
                    ready.set_result(tools)
                    await self._done.wait()
        except BaseException as e:  # reported to open(), or the connection is just over
            if not ready.done():
                ready.set_exception(
                    e if isinstance(e, Exception) else RuntimeError(str(e))
                )
            if isinstance(e, asyncio.CancelledError):
                raise

    async def close(self) -> None:
        self._done.set()
        if self._task is not None:
            try:
                await asyncio.wait_for(self._task, 10)
            except asyncio.CancelledError:
                self._task.cancel()
                task = asyncio.current_task()
                if task is not None and task.cancelling():
                    raise  # (our own cancellation: never swallowed)
            except BaseException:  # noqa: BLE001 -- the server may be gone already
                self._task.cancel()


class MCPClient:
    def __init__(self) -> None:
        self._connections: dict[str, _Connection] = {}
        self._specs: dict[str, dict[str, Any]] = {}
        self._reconnecting: dict[str, asyncio.Lock] = {}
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
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (ValueError, OSError) as e:  # bad JSON, not UTF-8, unreadable
            client._connect_errors["<config>"] = f"can't read {path}: {e}"
            return client
        servers = raw.get("mcpServers", {}) if isinstance(raw, dict) else None
        if not isinstance(servers, dict):
            # (`{"mcpServers": []}`, a list, a string: an AttributeError out of
            # here crashed TaskGenie at start, and restarted it, forever.)
            client._connect_errors["<config>"] = (
                f'{path}: expected an object with an "mcpServers" object of servers'
            )
            return client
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
        wanted = {
            name: spec
            for name, spec in servers.items()
            if not name.startswith("_") and isinstance(spec, dict)
        }
        if not wanted:
            return
        logger.info(
            "Starting MCP servers: %s (up to %ss)",
            ", ".join(wanted),
            CONFIG.mcp_connect_timeout_seconds,
        )
        await self._wait_for_runner()

        async def connect(name: str, spec: dict[str, Any]) -> list[Any]:
            try:
                tools = await self._connect_server(name, spec)
            except Exception as e:  # noqa: BLE001 -- one bad server must not stop the others or the run
                logger.error(f"MCP server {name} failed: {e}")
                self._connect_errors[name] = f"{type(e).__name__}: {e}"
                return []
            logger.info(f"Connected to MCP server: {name}")
            return tools

        # All at once: TaskGenie's start (its UI) waits for them, so for the
        # slowest, not for each in turn. Their tools in the config's order,
        # whichever answered first: names that collide come out the same
        # every time, and so does the tool list agents send.
        found = await asyncio.gather(*(connect(n, s) for n, s in wanted.items()))
        for name, tools in zip(wanted, found, strict=True):
            for tool in tools:
                self._register_mcp_tool(name, tool)

    async def _wait_for_runner(self) -> None:
        """The mcp container may still be starting (its socket from its last
        run refuses until then): a server connected meanwhile was lost for
        the whole run."""
        from taskgenie import execd

        if not CONFIG.mcp_socket:
            return
        deadline = asyncio.get_running_loop().time() + RUNNER_WAIT_SECONDS
        while await asyncio.to_thread(execd.ping, CONFIG.mcp_socket, 2.0):
            if asyncio.get_running_loop().time() > deadline:
                return  # each server then says what's wrong
            await asyncio.sleep(1.0)

    def _params(self, name: str, spec: dict[str, Any]) -> StdioServerParameters:
        """How to start the server: through its runner, with a home and a
        download cache of its own there, and its `env`."""
        from taskgenie.tools.work import NO_RUNNER, _session_home_env, runner_argv

        if not CONFIG.mcp_socket:
            raise RuntimeError(NO_RUNNER)
        safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in name)[:60]
        home = CONFIG.mcp_home / (safe or "server")
        argv = runner_argv(
            str(spec.get("cwd") or home),
            [str(spec["command"]), *(str(a) for a in spec.get("args", []))],
            home,
            socket=CONFIG.mcp_socket,
        )
        return StdioServerParameters(
            command=argv[0],
            args=argv[1:],
            env={
                **_session_home_env(home, cache=CONFIG.mcp_home / "cache"),
                **(spec.get("env") or {}),
            },
        )

    async def _connect_server(self, name: str, spec: dict[str, Any]) -> list[Any]:
        """Start and connect one server; its tools."""
        connection = _Connection(self._params(name, spec))
        tools_result = await connection.open()
        self._connections[name] = connection
        self._specs[name] = spec
        return list(tools_result.tools)

    async def _reconnect(self, name: str, broken: _Connection) -> bool:
        """Connect `name` again (once, however many calls found it gone)."""
        lock = self._reconnecting.setdefault(name, asyncio.Lock())
        waited = lock.locked()
        async with lock:
            if self._connections.get(name) is not broken:
                return True  # another call did it
            if waited:
                # Another call tried just now, and each try can take a while.
                return False
            await broken.close()
            try:
                await self._connect_server(name, self._specs[name])
            except Exception as e:  # noqa: BLE001 -- reported with the call's error
                logger.warning(f"MCP server {name}: reconnecting failed: {e}")
                return False
            logger.info(f"Reconnected to MCP server: {name}")
            return True

    def _register_mcp_tool(self, server_name: str, tool: Any) -> None:
        original_name = tool.name
        # As strict APIs want a tool's name (^[a-zA-Z0-9_-]{1,64}$): one
        # with a dot or a space, or too long, failed every worker request.
        registered_name = _tool_name(original_name)
        if REGISTRY.get(registered_name) is not None:
            # Collision with another tool (built-in or another MCP server) —
            # namespace with the server name.
            registered_name = _tool_name(f"{server_name}__{original_name}")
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

        async def dispatcher(agent: Any, args: dict[str, Any]) -> str | ImageReply:
            model_of = getattr(agent, "_model_override", None)
            pictures = CONFIG.vision and LLM.takes_pictures(
                model_of() if callable(model_of) else None
            )
            return await self._call_on_own_loop(
                server_name, original_name, args, pictures=pictures
            )

        REGISTRY.register(
            schema,
            kind="work",
            version="mcp",
            source=f"mcp:{server_name}",
            dispatcher=dispatcher,
        )
        self._registered_tools.append(registered_name)

    async def _call_on_own_loop(
        self,
        server_name: str,
        original_name: str,
        args: dict[str, Any],
        *,
        pictures: bool = False,
    ) -> str | ImageReply:
        """`_call_tool` on the loop the server's connection lives on (the
        caller is usually a session's thread). Cancelling the caller
        cancels the call."""
        loop = self._loop
        if loop is None or loop is asyncio.get_running_loop():
            return await self._call_tool(
                server_name, original_name, args, pictures=pictures
            )
        try:
            future = asyncio.run_coroutine_threadsafe(
                self._call_tool(server_name, original_name, args, pictures=pictures),
                loop,
            )
        except RuntimeError:
            return f"[MCP_ERROR] {server_name} is shut down"
        return await asyncio.wrap_future(future)

    async def _call_tool(
        self,
        server_name: str,
        original_name: str,
        args: dict[str, Any],
        *,
        pictures: bool = False,
    ) -> str | ImageReply:
        for attempt in range(2):
            connection = self._connections.get(server_name)
            if connection is None or connection.session is None:
                return f"[MCP_ERROR] no session for server {server_name}"
            try:
                result = await asyncio.wait_for(
                    connection.session.call_tool(name=original_name, arguments=args),
                    timeout=CONFIG.mcp_call_timeout_seconds,
                )
                break
            except TimeoutError:
                # A hung MCP server would otherwise block this worker forever.
                return (
                    f"[MCP_ERROR] {server_name}.{original_name} timed out "
                    f"after {CONFIG.mcp_call_timeout_seconds}s"
                )
            except Exception as e:  # noqa: BLE001 -- reported to the agent as [MCP_ERROR]
                # Its connection gone (the mcp container restarted, the
                # server crashed): connected again. Made again only if the
                # request never left: one lost during the call may have run
                # (a commit, a message sent), and twice is worse than once.
                gone, sent = _not_sent(e), _lost_mid_call(e)
                if (gone or sent) and not self._closed:
                    reconnected = await self._reconnect(server_name, connection)
                    if gone and reconnected and attempt == 0:
                        continue
                    if sent and reconnected:
                        return (
                            f"[MCP_ERROR] {server_name}.{original_name}: the server's "
                            "connection closed during the call -- it may or may not have "
                            "done it. Reconnected: check, and call it again if it didn't."
                        )
                return f"[MCP_ERROR] {server_name}.{original_name}: {type(e).__name__}: {e}"
        # (In a thread: a picture is decoded, and this is the UI's loop.)
        return await asyncio.to_thread(_reply, result, pictures)

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for name in list(self._registered_tools):
            REGISTRY.unregister(name)
        self._registered_tools.clear()
        connections, self._connections = list(self._connections.values()), {}
        for connection in connections:
            try:
                await connection.close()
            except Exception as e:  # noqa: BLE001 -- best-effort shutdown; reported on stderr
                # Stderr instead of the console: the UI may be torn down.
                print(
                    f"[mcp_client] cleanup error in close(): {type(e).__name__}: {e}",
                    file=sys.stderr,
                )
