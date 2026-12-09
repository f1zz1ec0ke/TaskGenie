from __future__ import annotations

import asyncio
import contextvars
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Literal

EventKind = Literal[
    "spawn",
    "narrate",
    "tool_call",
    "tool_result",
    "hire",
    "assign",
    "review",
    "fire",
    "rehire",
    "complete",
    "error",
    "state",
    "llm_call",
    "blocked",
    "question",
    "follow_up_suggested",
    "compaction_start",
    "compaction_end",
    # User interventions on a single agent: a message queued for / delivered
    # into its history, and pause / resume / fire from the web UI.
    "user_message",
    "control",
    # Agent-to-agent messages (`message`; emitted by the sender, data
    # to_id / to_name / text / reply) and a recipient reading its mail.
    "mail",
    "mail_read",
    # Leads' meetings (meetings.py; emitted by the chair): action
    # requested / started / declined / round / closed, meeting_id, agenda,
    # attendees (names), and the minutes' path once closed.
    "meeting",
    # The conversation with the user: the CEO's `reply_to_user` (role
    # "ceo"), and what the user said (role "user": a new task, an answer,
    # a follow-up).
    "chat",
    # Session lifecycle (published by SessionRunner, agent_id "session"):
    # `session` carries the phase (running / asking / blocked /
    # awaiting_followup / ended ...), `prompt` opens or closes a request
    # for user input, `report` carries a finished turn's report and
    # artifact paths.
    "session",
    "prompt",
    "report",
    # Story Mode narration (agent_id "narrator").
    "story",
    # Which voices narrate (one, or two for a duo): at start and on a change.
    "narrator",
]
# Note: all kinds the agent emits via `_emit` should be in this Literal.
# If you add a new emit call site, add the kind here too -- otherwise
# the type checker requires `# type: ignore[arg-type]` at the call site.

# The session whose code is running. Set at the top of a session's task;
# asyncio copies the context into every task created from it, so each
# agent's events are tagged with their session automatically -- including
# stragglers that finish after the session ended. Consumers (web view
# model, event logger, narrator) use the tag to ignore other sessions'
# events in a long-running server.
SESSION_ID: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "taskgenie_session_id", default=None
)


@dataclass
class Event:
    kind: EventKind
    agent_id: str
    agent_name: str
    ts: float = field(default_factory=time.time)
    data: dict[str, Any] = field(default_factory=dict)
    session_id: str | None = field(default_factory=SESSION_ID.get)


def belongs_to(event: Event, session_id: str | None) -> bool:
    """True if `event` should be shown/recorded for `session_id`. Untagged
    events (emitted outside any session context) are accepted, so code
    paths and tests that never set SESSION_ID keep working."""
    return event.session_id is None or event.session_id == session_id


DEFAULT_QUEUE_MAXSIZE: int = 10_000


class _BoundedSubscription:
    """Internal wrapper pairing a bounded queue with a drop counter, and the
    event loop the queue belongs to (each session runs on its own)."""

    __slots__ = ("dropped", "loop", "queue")

    def __init__(self, maxsize: int, loop: asyncio.AbstractEventLoop | None) -> None:
        self.queue: asyncio.Queue[Event] = asyncio.Queue(maxsize=maxsize)
        self.dropped: int = 0
        self.loop = loop

    def put(self, event: Event) -> None:
        """Queue `event`, dropping the oldest if full. On the queue's loop."""
        try:
            self.queue.put_nowait(event)
        except asyncio.QueueFull:
            # Drop the oldest event to make room -- as taken and done: a
            # queue join() (the event logger's drain) waits for every item
            # put to be marked done, and waited its full timeout ever after.
            try:
                self.queue.get_nowait()
                self.queue.task_done()
            except asyncio.QueueEmpty:
                pass  # theoretically impossible, but be safe
            self.dropped += 1
            try:
                self.queue.put_nowait(event)
            except asyncio.QueueFull:
                self.dropped += 1


def _running_loop() -> asyncio.AbstractEventLoop | None:
    try:
        return asyncio.get_running_loop()
    except RuntimeError:
        return None


class EventBus:
    """Fan-out of events to subscribers, from any thread.

    A subscriber's queue belongs to the event loop it subscribed on; an
    event published from another thread (another session's loop) is handed
    to that loop with `call_soon_threadsafe`, so it arrives in the order
    that publisher sent it."""

    def __init__(self) -> None:
        self._subscribers: list[_BoundedSubscription] = []
        self._lock = threading.Lock()

    # -- public API ----------------------------------------------------------

    def subscribe(self, maxsize: int = DEFAULT_QUEUE_MAXSIZE) -> asyncio.Queue[Event]:
        """Create a bounded subscription and return its queue.

        *maxsize* controls the upper bound on queued events (default
        :data:`DEFAULT_QUEUE_MAXSIZE`).  When a slow consumer lets the
        queue fill up, the oldest event is silently dropped so that
        publishers are never blocked.
        """
        sub = _BoundedSubscription(maxsize, _running_loop())
        with self._lock:
            self._subscribers = [*self._subscribers, sub]
        return sub.queue

    def unsubscribe(self, q: asyncio.Queue[Event]) -> None:
        with self._lock:
            self._subscribers = [s for s in self._subscribers if s.queue is not q]

    def publish(self, event: Event) -> None:
        here = _running_loop()
        for sub in self._subscribers:  # (replaced, never changed in place)
            if sub.loop is None or sub.loop is here:
                sub.put(event)
                continue
            try:
                sub.loop.call_soon_threadsafe(sub.put, event)
            except RuntimeError:
                pass  # its loop has closed: the subscriber is gone

    # -- diagnostics ---------------------------------------------------------

    @property
    def subscriber_count(self) -> int:
        """Number of active subscribers."""
        return len(self._subscribers)

    def dropped_count(self, q: asyncio.Queue[Event]) -> int:
        """Return the number of events dropped for *q* due to overflow.

        Returns ``0`` if *q* is not (or no longer) a subscriber.
        """
        for sub in self._subscribers:
            if sub.queue is q:
                return sub.dropped
        return 0


BUS = EventBus()
