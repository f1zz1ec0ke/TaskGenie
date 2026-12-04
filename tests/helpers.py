"""Shared test helpers: scripted answers for the prompt broker, a bus
recorder that projects events into a ViewModel, and a silent console."""

from __future__ import annotations

import asyncio
import io
import threading
from collections.abc import Iterable

from rich.console import Console

from taskgenie.events import BUS, Event
from taskgenie.interaction import Prompt, PromptBroker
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
