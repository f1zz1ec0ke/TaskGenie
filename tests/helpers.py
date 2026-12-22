"""What several test files use: agents and orgs made for a test, settings
changed and put back, waiting, a history's unanswered calls, small pictures;
scripted answers for the prompt broker, a bus recorder that projects events
into a ViewModel, and a silent console.

Stand-ins for models, servers and sessions: `tests/fakes.py`.
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import io
import json
import os
import struct
import tempfile
import threading
import time
import zlib
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path
from typing import Any

from rich.console import Console

from taskgenie import agent as agent_module
from taskgenie.agent import Agent
from taskgenie.config import CONFIG, Config
from taskgenie.events import BUS, Event
from taskgenie.interaction import Prompt, PromptBroker
from taskgenie.live import LIVE
from taskgenie.org import current_org
from taskgenie.prompts import CEO_ROLE_PROMPT
from taskgenie.session import PROJECTS_ROOT_ENV
from taskgenie.settings import SETTINGS
from taskgenie.viewmodel import ViewModel


def quiet_console() -> Console:
    return Console(file=io.StringIO(), force_terminal=False, width=120)


def auto_answer(broker: PromptBroker, replies: Iterable[str | None]) -> list[Prompt]:
    """Answer each prompt the broker opens with the next scripted reply.

    None means "abandon" at a question/blocker and "end the session" at a
    follow-up; running out of replies also answers None. Returns the list
    of prompts seen, in order, for assertions.
    """
    it = iter(replies)
    seen: list[Prompt] = []

    def on_prompt(action: str, prompt: Prompt) -> None:
        if action != "open":
            return
        seen.append(prompt)
        reply = next(it, None)
        asyncio.get_running_loop().call_soon(broker.reply, prompt.id, reply)

    broker.add_listener(on_prompt)
    return seen


class ThreadEvent:
    """An event set from one thread and awaited on another's loop: sessions
    run on their own threads, so a test's mock model waits on this, not an
    asyncio.Event (whose set() from another loop is unsafe)."""

    def __init__(self) -> None:
        self._event = threading.Event()

    def set(self) -> None:
        self._event.set()

    def is_set(self) -> bool:
        return self._event.is_set()

    async def wait(self) -> None:
        while not self._event.is_set():
            await asyncio.sleep(0.01)


class BusRecorder:
    """Collects every bus event from creation until close()."""

    def __init__(self) -> None:
        self.queue: asyncio.Queue[Event] = BUS.subscribe()
        self._events: list[Event] = []

    def events(self) -> list[Event]:
        while not self.queue.empty():
            self._events.append(self.queue.get_nowait())
        return list(self._events)

    def projection(self, session_id: str | None = None) -> ViewModel:
        vm = ViewModel(session_id)
        for event in self.events():
            vm.apply(event, force=True)
        return vm

    def close(self) -> None:
        self.events()
        BUS.unsubscribe(self.queue)


def tc(call_id: str, tool: str, /, **args: Any) -> dict[str, Any]:
    """A tool call, as `LLM.chat` returns it."""
    return {"id": call_id, "name": tool, "arguments": json.dumps(args)}


def new_ceo(scratch_root: str | None = None) -> Agent:
    """A fresh CEO, the only agent there is; its folders are new, and outlive
    this call."""
    current_org().agents.clear()
    if scratch_root is None:
        scratch_root = tempfile.mkdtemp(prefix="tg-test-")
    current_org().scratch_root = scratch_root
    current_org().workspace_root = scratch_root
    return Agent(name="CEO", role_type="ceo", system_prompt=CEO_ROLE_PROMPT)


def make_team() -> tuple[Agent, Agent, Agent]:
    """A CEO, its manager Eng and Eng's worker Dev."""
    ceo = Agent(name="CEO", role_type="ceo", system_prompt="CEO of TaskGenie")
    mgr = Agent(
        name="Eng",
        role_type="manager",
        system_prompt="You are Eng, a manager",
        parent=ceo,
        depth=1,
    )
    ceo.children.append(mgr)
    dev = Agent(
        name="Dev",
        role_type="worker",
        system_prompt="You are Dev, a worker",
        parent=mgr,
        depth=2,
    )
    mgr.children.append(dev)
    return ceo, mgr, dev


def make_pair(
    boss_prompt: str = "boss", kid_prompt: str = "kid"
) -> tuple[Agent, Agent]:
    """A manager and its worker."""
    boss = Agent(name="Boss", role_type="manager", system_prompt=boss_prompt)
    kid = Agent(
        name="Kid", role_type="worker", system_prompt=kid_prompt, parent=boss, depth=1
    )
    boss.children.append(kid)
    return boss, kid


def ceo_with_workers(n: int) -> Agent:
    """A CEO with `n` workers of its own."""
    ceo = Agent(name="CEO", role_type="ceo", system_prompt="c")
    ceo.children = [
        Agent(name=f"W{i}", role_type="worker", system_prompt="w", parent=ceo, depth=1)
        for i in range(n)
    ]
    return ceo


def install(llm: Any) -> Callable[[], None]:
    """Fresh registry + scratch/workspace roots + mock LLM. Returns restore."""
    prev_llm = agent_module.LLM
    prev_scratch, prev_ws = current_org().scratch_root, current_org().workspace_root
    current_org().agents.clear()
    current_org().scratch_root = tempfile.mkdtemp()
    current_org().workspace_root = tempfile.mkdtemp()
    agent_module.LLM = llm

    def restore() -> None:
        agent_module.LLM = prev_llm
        current_org().scratch_root, current_org().workspace_root = prev_scratch, prev_ws
        current_org().agents.clear()

    return restore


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


def set_config(**values: Any) -> dict[str, Any]:
    """Change settings; returns what they were, for `restore_config`."""
    saved = {k: getattr(CONFIG, k) for k in values}
    for k, v in values.items():
        object.__setattr__(CONFIG, k, v)
    return saved


def restore_config(saved: dict[str, Any]) -> None:
    """Undo a `set_config`."""
    for k, v in saved.items():
        object.__setattr__(CONFIG, k, v)


@contextlib.contextmanager
def fresh_settings(**config: Any) -> Iterator[Path]:
    """SETTINGS over a data dir with nothing saved, the environment being
    CONFIG as it is now with `config`. All as it was, after."""
    before = {f.name: getattr(CONFIG, f.name) for f in dataclasses.fields(Config)}
    kept = SETTINGS.environment, SETTINGS._raw, SETTINGS.problem
    data = Path(tempfile.mkdtemp())
    set_config(data_dir=str(data), **config)
    SETTINGS.environment, SETTINGS._raw, SETTINGS.problem = (
        dataclasses.replace(CONFIG),
        {},
        "",
    )
    try:
        yield data / "settings.json"
    finally:
        changed = {k for k, v in before.items() if getattr(CONFIG, k) != v}
        set_config(**before)
        SETTINGS.environment, SETTINGS._raw, SETTINGS.problem = kept
        for listener in list(SETTINGS._listeners):
            listener(changed)


async def wait_for(predicate, timeout: float = 8.0) -> None:
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() > deadline:
            raise AssertionError("timed out waiting")
        await asyncio.sleep(0.02)


async def wait_until_settled(cond: Callable[[], bool], timeout: float = 5.0) -> None:
    """As `wait_for`, then a moment more, for whoever waited for the same
    thing to have gone on."""
    deadline = time.monotonic() + timeout
    while not cond():
        if time.monotonic() > deadline:
            raise AssertionError("timed out waiting for condition")
        await asyncio.sleep(0.01)
    await asyncio.sleep(0.05)  # let the awaiting coroutine settle


async def forever(*_a: Any) -> dict[str, Any]:
    """A model call that never comes back."""
    await asyncio.sleep(3600)
    raise AssertionError("unreachable")


def dangling(messages: list[dict[str, Any]]) -> list[str]:
    """Tool calls without a reply before the next assistant turn."""
    out: list[str] = []
    open_ids: list[str] = []
    for m in messages:
        if m.get("role") == "assistant":
            out += open_ids
            open_ids = [c["id"] for c in m.get("tool_calls") or []]
        elif m.get("role") == "tool" and m.get("tool_call_id") in open_ids:
            open_ids.remove(m["tool_call_id"])
    return out + open_ids


def never_answered(messages: list[dict[str, Any]]) -> list[str]:
    """Tool calls with no reply anywhere in the history (`dangling`: none
    before the next assistant turn)."""
    declared = [
        c["id"]
        for m in messages
        if m["role"] == "assistant"
        for c in m.get("tool_calls", []) or []
    ]
    answered = {m["tool_call_id"] for m in messages if m["role"] == "tool"}
    return [c for c in declared if c not in answered]


def make_png(width: int, height: int) -> bytes:
    """A real (tiny, grey) PNG of this size."""

    def chunk(kind: bytes, body: bytes) -> bytes:
        crc = zlib.crc32(kind + body) & 0xFFFFFFFF
        return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", crc)

    rows = b"".join(b"\x00" + b"\x80" * width for _ in range(height))
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(rows))
        + chunk(b"IEND", b"")
    )


def png_header(width: int, height: int) -> bytes:
    """Just a PNG's signature and IHDR: enough to say its size (a picture
    that big needn't be built to test that it's refused)."""
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0)
    crc = zlib.crc32(b"IHDR" + ihdr) & 0xFFFFFFFF
    return (
        b"\x89PNG\r\n\x1a\n"
        + struct.pack(">I", 13)
        + b"IHDR"
        + ihdr
        + struct.pack(">I", crc)
    )


def has_symlink_support() -> bool:
    if not hasattr(os, "symlink"):
        return False
    with tempfile.TemporaryDirectory() as d:
        src = os.path.join(d, "src")
        with open(src, "w") as f:
            f.write("x")
        try:
            os.symlink(src, os.path.join(d, "link"))
            return True
        except (OSError, NotImplementedError):
            return False
