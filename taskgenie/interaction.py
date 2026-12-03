"""Requests for user input, answerable from the browser or the terminal.

The session runner asks for input in three situations -- the CEO has a
question, the CEO is blocked, or a turn finished and it's time for a
follow-up. Each becomes a `Prompt` held by the `PromptBroker`; whichever
side replies first (a web client over the WebSocket, or a line typed in the
terminal) resolves it. Asking is fully async: unlike the old
`console.input` prompts it never blocks the event loop, so the web server
and any subordinates still working keep running while you think.
"""

from __future__ import annotations

import asyncio
import logging
import sys
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal

from taskgenie.events import BUS, Event

logger = logging.getLogger(__name__)

PromptKind = Literal["question", "blocker", "followup"]

# Typed in the terminal at a question / blocker prompt: give up on the task.
ABANDON_WORDS = frozenset({"abandon", "quit", "exit", "stop"})
# Session commands accepted at a follow-up prompt (terminal or web).
FOLLOWUP_COMMANDS = ("/done", "/retry", "/reset", "/export", "/status")


@dataclass
class Prompt:
    kind: PromptKind
    data: dict[str, Any]
    id: str = field(default_factory=lambda: f"p-{uuid.uuid4().hex[:10]}")
    created: float = field(default_factory=time.time)

    def to_json(self) -> dict[str, Any]:
        return {"id": self.id, "kind": self.kind, "created": self.created, **self.data}


class PromptBroker:
    """Holds at most one open prompt and resolves it with the first reply."""

    def __init__(self) -> None:
        self._pending: tuple[Prompt, asyncio.Future[str | None]] | None = None
        self._listeners: list[Callable[[str, Prompt], None]] = []

    @property
    def pending(self) -> Prompt | None:
        return self._pending[0] if self._pending else None

    def add_listener(self, listener: Callable[[str, Prompt], None]) -> None:
        """listener(action, prompt) with action "open" or "close"."""
        self._listeners.append(listener)

    async def ask(self, kind: PromptKind, data: dict[str, Any]) -> str | None:
        """Wait for the user's reply. None means they chose to abandon (at a
        question / blocker) or to end the session (at a follow-up)."""
        if self._pending is not None:
            raise RuntimeError("a prompt is already open")
        prompt = Prompt(kind=kind, data=data)
        future: asyncio.Future[str | None] = asyncio.get_running_loop().create_future()
        self._pending = (prompt, future)
        self._announce("open", prompt)
        try:
            return await future
        finally:
            self._pending = None
            self._announce("close", prompt)

    def reply(self, prompt_id: str | None, text: str | None) -> bool:
        """Resolve the open prompt. `prompt_id` guards against a stale reply
        (e.g. a second browser answering a prompt that already closed);
        None skips the check. Returns False if nothing was resolved."""
        if self._pending is None:
            return False
        prompt, future = self._pending
        if prompt_id is not None and prompt_id != prompt.id:
            return False
        if future.done():
            return False
        future.set_result(text)
        return True

    def _announce(self, action: str, prompt: Prompt) -> None:
        BUS.publish(
            Event(
                "prompt",
                "session",
                "Session",
                data={"action": action, "prompt": prompt.to_json()},
            )
        )
        for listener in list(self._listeners):
            try:
                listener(action, prompt)
            except Exception:
                logger.warning("prompt listener raised", exc_info=True)


def interpret_terminal_line(
    prompt: Prompt, line: str | None
) -> tuple[bool, str | None]:
    """Map a line typed in the terminal to a reply for `prompt`.

    Returns (resolves, reply). `line` None means EOF (Ctrl+D / Ctrl+Z),
    which abandons a question/blocker and ends the session at a follow-up.
    An empty line resolves nothing -- with the web UI as the main surface,
    a stray Enter in the terminal shouldn't end a run.
    """
    if line is None:
        return True, None
    text = line.strip()
    if not text:
        return False, None
    if prompt.kind in ("question", "blocker"):
        if text.lower() in ABANDON_WORDS:
            return True, None
        options = prompt.data.get("options") or []
        if prompt.kind == "question" and options and text.isdigit():
            idx = int(text) - 1
            if 0 <= idx < len(options):
                return True, options[idx]
        return True, text
    return True, text


class TerminalInput:
    """Reads stdin lines on a daemon thread and hands them to the event loop.

    A single reader for the process lifetime, so lines can't be split
    between two blocked `input()` calls. Inactive when stdin isn't an
    interactive terminal (tests, pipes, CI).
    """

    def __init__(self, on_line: Callable[[str | None], None]) -> None:
        self._on_line = on_line
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None

    def start(self) -> bool:
        stdin = sys.stdin
        if stdin is None or not stdin.isatty():
            return False
        self._loop = asyncio.get_running_loop()
        self._thread = threading.Thread(
            target=self._read, name="taskgenie-stdin", daemon=True
        )
        self._thread.start()
        return True

    def _read(self) -> None:
        assert self._loop is not None
        while True:
            try:
                line = sys.stdin.readline()
            except (OSError, ValueError):
                line = ""
            eof = line == ""
            try:
                self._loop.call_soon_threadsafe(
                    self._on_line, None if eof else line.rstrip("\r\n")
                )
            except RuntimeError:
                return  # event loop closed: the process is shutting down
            if eof:
                return
