"""Requests for user input, answerable from the browser or the terminal.

The session runner asks for input in three situations -- the CEO has a
question, the CEO is blocked, or a turn finished and it's time for a
follow-up. Each becomes a `Prompt` held by the `PromptBroker` (one per
session; the server can run several sessions at once); whichever
side replies first (a web client over the WebSocket, or a line typed in the
terminal) resolves it. Asking is fully async: unlike the old
`console.input` prompts it never blocks the event loop, so the web server
and any subordinates still working keep running while you think.

Each session runs on its own thread and event loop; answers come from the
UI's. So the open prompts are under a lock, and an answer resolves the
prompt on the asking session's loop. Listeners are called on the asking
session's thread.
"""

from __future__ import annotations

import asyncio
import logging
import re
import sys
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal

from taskgenie.events import BUS, SESSION_ID, Event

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
    # The session asking (from events.SESSION_ID when the prompt opens).
    session_id: str | None = None

    def to_json(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "kind": self.kind,
            "created": self.created,
            "session_id": self.session_id,
            **self.data,
        }


class PromptBroker:
    """Holds each session's open prompt (at most one per session) and
    resolves it with the first reply."""

    def __init__(self) -> None:
        # prompt id -> (prompt, future), in the order they opened
        self._open: dict[str, tuple[Prompt, asyncio.Future[str | None]]] = {}
        self._listeners: list[Callable[[str, Prompt], None]] = []
        self._lock = threading.RLock()
        # Prompts answered (their reply may still be on its way to the
        # session's loop).
        self._answered: set[str] = set()

    @property
    def pending(self) -> Prompt | None:
        """The most recently opened prompt (what the terminal answers)."""
        with self._lock:
            if not self._open:
                return None
            return next(reversed(self._open.values()))[0]

    def pending_for(self, session_id: str | None) -> Prompt | None:
        with self._lock:
            for prompt, _future in self._open.values():
                if prompt.session_id == session_id:
                    return prompt
            return None

    def prompts(self) -> list[Prompt]:
        with self._lock:
            return [prompt for prompt, _future in self._open.values()]

    def add_listener(self, listener: Callable[[str, Prompt], None]) -> None:
        """listener(action, prompt) with action "open" or "close"."""
        self._listeners.append(listener)

    async def ask(self, kind: PromptKind, data: dict[str, Any]) -> str | None:
        """Wait for the user's reply. None means they chose to abandon (at a
        question / blocker) or to end the session (at a follow-up)."""
        session_id = SESSION_ID.get()
        prompt = Prompt(kind=kind, data=data, session_id=session_id)
        future: asyncio.Future[str | None] = asyncio.get_running_loop().create_future()
        with self._lock:
            if self.pending_for(session_id) is not None:
                raise RuntimeError("a prompt is already open for this session")
            self._open[prompt.id] = (prompt, future)
        self._announce("open", prompt)
        try:
            return await future
        finally:
            with self._lock:
                self._open.pop(prompt.id, None)
                self._answered.discard(prompt.id)
            self._announce("close", prompt)

    def reply(self, prompt_id: str | None, text: str | None) -> bool:
        """Resolve a prompt. `prompt_id` guards against a stale reply (e.g. a
        second browser answering a prompt that already closed); None means
        the most recent one. Returns False if nothing was resolved."""
        with self._lock:
            if prompt_id is None:
                latest = self.pending
                if latest is None:
                    return False
                prompt_id = latest.id
            entry = self._open.get(prompt_id)
            if entry is None or entry[1].done() or prompt_id in self._answered:
                return False
            # Claimed now: a second answer (another browser, the terminal)
            # can't also resolve it while this one is on its way.
            self._answered.add(prompt_id)
        prompt, future = entry
        # The conversation shows what the user said, wherever they typed it.
        BUS.publish(
            Event(
                "chat",
                "user",
                "You",
                data={"role": "user", "text": text, "prompt_kind": prompt.kind},
                session_id=prompt.session_id,
            )
        )
        _resolve(future, text)
        return True

    def _announce(self, action: str, prompt: Prompt) -> None:
        BUS.publish(
            Event(
                "prompt",
                "session",
                "Session",
                data={"action": action, "prompt": prompt.to_json()},
                session_id=prompt.session_id,
            )
        )
        for listener in list(self._listeners):
            try:
                listener(action, prompt)
            except Exception:
                logger.warning("prompt listener raised", exc_info=True)


def _resolve(future: asyncio.Future[str | None], text: str | None) -> None:
    """Set a prompt's answer on the loop that's waiting for it (the asking
    session's -- usually another thread than the one answering)."""

    def resolve() -> None:
        if not future.done():
            future.set_result(text)

    loop = future.get_loop()
    try:
        here = asyncio.get_running_loop()
    except RuntimeError:
        here = None
    if here is loop:
        resolve()
        return
    try:
        loop.call_soon_threadsafe(resolve)
    except RuntimeError:
        pass  # that session's loop has closed: nobody is waiting


def session_tag(session_id: str | None) -> str:
    """Short handle for a session in the terminal: `#` + its id's last 4
    characters (the id's random suffix)."""
    return f"#{(session_id or '')[-4:]}"


def pick_terminal_prompt(
    prompts: list[Prompt], line: str
) -> tuple[Prompt | None, str, str | None]:
    """Which open prompt a typed line answers: (prompt, the line without
    its tag, error). With several open (sessions running side by side) the
    line must start with the session's tag -- `#a3f9 yes` -- since a
    guess would answer the wrong session."""
    text = line.strip()
    tagged = re.match(r"#([0-9a-zA-Z]{4})(?:\s+|$)(.*)", text, re.DOTALL)
    if tagged:
        tag = f"#{tagged.group(1)}"
        for prompt in prompts:
            if session_tag(prompt.session_id) == tag:
                return prompt, tagged.group(2), None
        open_tags = ", ".join(session_tag(p.session_id) for p in prompts)
        return (
            None,
            text,
            f"No session {tag} is waiting for you (waiting: {open_tags}).",
        )
    if len(prompts) > 1:
        open_tags = ", ".join(session_tag(p.session_id) for p in prompts)
        example = f"{session_tag(prompts[0].session_id)} yes"
        error = (
            f"Several sessions are waiting for you ({open_tags}): start your "
            f"answer with the session's tag, e.g. `{example}`, or answer in the web UI."
        )
        return None, text, error
    return (prompts[0] if prompts else None), text, None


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
        options = prompt.data.get("options") or []
        # (Offered as an answer, "Stop" is one: it abandoned the session.)
        for option in options:
            if text.lower() == str(option).strip().lower():
                return True, option
        if text.lower() in ABANDON_WORDS:
            return True, None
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
