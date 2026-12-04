from __future__ import annotations

import asyncio
import contextvars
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
    """Internal wrapper pairing a bounded queue with a drop counter."""

    __slots__ = ("dropped", "queue")

    def __init__(self, maxsize: int) -> None:
        self.queue: asyncio.Queue[Event] = asyncio.Queue(maxsize=maxsize)
        self.dropped: int = 0


class EventBus:
    def __init__(self) -> None:
        self._subscribers: list[_BoundedSubscription] = []

    # -- public API ----------------------------------------------------------

    def subscribe(self, maxsize: int = DEFAULT_QUEUE_MAXSIZE) -> asyncio.Queue[Event]:
        """Create a bounded subscription and return its queue.

        *maxsize* controls the upper bound on queued events (default
        :data:`DEFAULT_QUEUE_MAXSIZE`).  When a slow consumer lets the
        queue fill up, the oldest event is silently dropped so that
        publishers are never blocked.
        """
        sub = _BoundedSubscription(maxsize)
        self._subscribers.append(sub)
        return sub.queue

    def unsubscribe(self, q: asyncio.Queue[Event]) -> None:
        for i, sub in enumerate(self._subscribers):
            if sub.queue is q:
                del self._subscribers[i]
                return

    def publish(self, event: Event) -> None:
        for sub in self._subscribers:
            try:
                sub.queue.put_nowait(event)
            except asyncio.QueueFull:
                # Drop the oldest event to make room.
                try:
                    sub.queue.get_nowait()
                except asyncio.QueueEmpty:
                    pass  # theoretically impossible, but be safe
                sub.dropped += 1
                try:
                    sub.queue.put_nowait(event)
                except asyncio.QueueFull:
                    # Should not happen after a successful get_nowait,
                    # but guard against unlikely races.
                    sub.dropped += 1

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
