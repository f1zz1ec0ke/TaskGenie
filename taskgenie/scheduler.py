"""Who gets the model next: TaskGenie's own queue in front of the endpoint.

A model server queues whatever it can't run yet, first come first served.
Send it 200 worker requests and a manager's request lands at position 201,
and the 200 workers waiting on that manager wait too. So TaskGenie never
sends more requests than the server has slots (`max_concurrent_llm`) and
keeps everything else in its own queue, where it decides the order:

- **Lanes, in order:** the CEO, then managers and system calls (the
  Archivist compacting someone's history), then workers, then background
  work (the story narrator). Within a lane, first come first served.
- **Reserved slots:** `priority_slots` of the slots are only ever used by
  the CEO / manager / system lanes, so a lead never waits for a worker's
  reply to finish. Priority calls may use every slot.
- **System cap:** at most `max_concurrent_system_llm` system calls run at
  once, so a burst of compactions can't take over the reserved slots.
- **Background** (the narrator) never takes a worker's place: it runs in a
  free worker slot only when nobody else is waiting -- or, while workers
  fill theirs, in an idle reserved slot when no lead is waiting (one at a
  time, so a lead always has the other). Under steady load that's where it
  runs: the reserved slots idle while the leads wait on their teams. With
  no reserved slots, one that has waited BACKGROUND_PATIENCE_SECONDS takes
  its turn in the workers' line instead of starving.

Not on the event bus: acquire/release happens several times a second per
agent. The web hub listens directly (`add_listener`) and sends the queue
to browsers at its own pace.

One queue for the whole process, used from every session's thread (each
session runs on its own event loop): its state is under a lock, and a
waiter is woken on its own loop. Listeners are called from whichever
thread changed the queue.
"""

from __future__ import annotations

import asyncio
import contextlib
import itertools
import logging
import threading
import time
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from typing import Any, Literal

logger = logging.getLogger(__name__)

Lane = Literal["ceo", "manager", "system", "worker", "background"]
LANES: tuple[Lane, ...] = ("ceo", "manager", "system", "worker", "background")
PRIORITY_LANES: frozenset[str] = frozenset({"ceo", "manager", "system"})
# Lower goes first. Managers and system calls share a rank: first come,
# first served between them.
_RANK: dict[str, int] = {
    "ceo": 0,
    "manager": 1,
    "system": 1,
    "worker": 2,
    "background": 3,
}

Listener = Callable[[], None]

# A background call waited this long: it lines up with the workers (only
# matters with no reserved slot to borrow).
BACKGROUND_PATIENCE_SECONDS = 60.0


def lane_for_role(role_type: str) -> Lane:
    if role_type == "ceo":
        return "ceo"
    if role_type == "manager":
        return "manager"
    return "worker"


@dataclass(eq=False)
class Ticket:
    """One request's place in line (and, once granted, its slot)."""

    lane: Lane
    seq: int
    agent_id: str | None = None
    label: str = ""
    enqueued_at: float = field(default_factory=time.perf_counter)
    granted_at: float | None = None
    future: asyncio.Future[None] | None = None
    loop: asyncio.AbstractEventLoop | None = None  # the waiter's
    # A background call running in a reserved slot (not a worker's).
    borrowed: bool = False

    @property
    def priority(self) -> bool:
        return self.lane in PRIORITY_LANES

    def patience_over(self) -> bool:
        return (
            self.lane == "background"
            and self.granted_at is None
            and time.perf_counter() - self.enqueued_at >= BACKGROUND_PATIENCE_SECONDS
        )

    def order(self) -> tuple[int, int]:
        if self.patience_over():
            return (_RANK["worker"], self.seq)  # in line with the workers
        return (_RANK[self.lane], self.seq)


def _wake(ticket: Ticket) -> None:
    """Tell a granted waiter, on its own loop (it may be another thread's).
    If it was cancelled meanwhile, its own cleanup gives the slot back."""
    future, loop = ticket.future, ticket.loop
    assert future is not None and loop is not None

    def resolve() -> None:
        if not future.done():
            future.set_result(None)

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
        pass  # its loop has closed; nobody is waiting any more


class SlotScheduler:
    def __init__(
        self, slots: int, reserved: int = 0, system_cap: int | None = None
    ) -> None:
        if slots < 1:
            raise ValueError(f"slots must be >= 1, got {slots}")
        if not 0 <= reserved < slots:
            raise ValueError(
                f"reserved must be between 0 and {slots - 1}, got {reserved}"
            )
        self.slots = slots
        self.reserved = reserved
        self.system_cap = slots if system_cap is None else max(1, system_cap)
        self._seq = itertools.count()
        self._waiting: list[Ticket] = []
        self._running: set[Ticket] = set()
        self._listeners: list[Listener] = []
        self._lock = threading.RLock()
        # The model server not answering ({since, error, failures}), set by
        # the LLM client; shown with the queue.
        self.outage: dict[str, Any] | None = None

    def resize(self, slots: int, reserved: int, system_cap: int) -> None:
        """Other limits from now on (Settings). With fewer slots, what runs
        goes on, and nothing starts until there's room."""
        with self._lock:
            self.slots, self.reserved, self.system_cap = slots, reserved, system_cap
            self._dispatch()
        self._changed()

    # -- state -------------------------------------------------------------

    @property
    def in_use(self) -> int:
        return len(self._running)

    def _running_in(self, *lanes: str) -> int:
        return sum(1 for t in self._running if t.lane in lanes)

    def _worker_side(self) -> int:
        """Calls in the slots workers may use (all but the reserved ones)."""
        return sum(
            1
            for t in self._running
            if t.lane == "worker" or (t.lane == "background" and not t.borrowed)
        )

    def _can_start(self, ticket: Ticket) -> bool:
        if len(self._running) >= self.slots:
            return False
        if ticket.lane == "system" and self._running_in("system") >= self.system_cap:
            return False
        if ticket.priority:
            return True
        worker_slots_full = self._worker_side() >= self.slots - self.reserved
        if ticket.lane == "background":
            if any(t.priority for t in self._waiting):
                return False  # leads first
            if worker_slots_full:
                # An idle reserved slot, one narration at a time -- and only
                # while another stays free for a lead (with one reserved
                # slot, 4-7 slots, the narration took it).
                reserved_free = self.reserved - (
                    len(self._running) - self._worker_side()
                )
                return reserved_free >= 2 and not any(t.borrowed for t in self._running)
            return ticket.patience_over() or not any(
                t.lane != "background" for t in self._waiting
            )
        return not worker_slots_full

    def snapshot(self, queue_limit: int = 500) -> dict[str, Any]:
        """What's running and who's waiting, for the web UI."""
        with self._lock:
            return self._snapshot(queue_limit)

    def _snapshot(self, queue_limit: int) -> dict[str, Any]:
        waiting = sorted(self._waiting, key=Ticket.order)
        now = time.perf_counter()
        return {
            "outage": self.outage,
            "slots": self.slots,
            "reserved": self.reserved,
            "running": {lane: self._running_in(lane) for lane in LANES},
            "waiting": {
                lane: sum(1 for t in waiting if t.lane == lane) for lane in LANES
            },
            "queue": [
                {
                    "agent_id": t.agent_id,
                    "lane": t.lane,
                    "label": t.label,
                    "waited": round(now - t.enqueued_at, 1),
                }
                for t in waiting[:queue_limit]
            ],
            "running_agents": [
                {"agent_id": t.agent_id, "lane": t.lane, "label": t.label}
                for t in sorted(self._running, key=lambda t: t.granted_at or 0.0)
            ],
        }

    def set_outage(self, info: dict[str, Any] | None) -> None:
        with self._lock:
            self.outage = info
        self._changed()

    def add_listener(self, listener: Listener) -> None:
        self._listeners.append(listener)

    def remove_listener(self, listener: Listener) -> None:
        with contextlib.suppress(ValueError):
            self._listeners.remove(listener)

    def _changed(self) -> None:
        for listener in list(self._listeners):
            try:
                listener()
            except Exception:
                logger.warning("scheduler listener raised", exc_info=True)

    # -- acquiring ---------------------------------------------------------------

    def new_seq(self) -> int:
        return next(self._seq)

    async def acquire(
        self,
        lane: Lane,
        *,
        agent_id: str | None = None,
        label: str = "",
        seq: int | None = None,
    ) -> Ticket:
        """Wait for a slot. `seq` keeps an earlier place in line (a retry
        after a dropped connection shouldn't go to the back)."""
        if lane not in _RANK:
            raise ValueError(f"unknown lane {lane!r}")
        ticket = Ticket(
            lane=lane,
            seq=self.new_seq() if seq is None else seq,
            agent_id=agent_id,
            label=label,
        )
        loop = asyncio.get_running_loop()
        with self._lock:
            if self._can_start(ticket) and not self._anyone_ahead(ticket):
                self._grant(ticket)
                granted = True
            else:
                ticket.loop = loop
                ticket.future = loop.create_future()
                self._waiting.append(ticket)
                granted = False
        self._changed()
        if granted:
            return ticket
        assert ticket.future is not None
        try:
            await ticket.future
        except asyncio.CancelledError:
            with self._lock:
                if ticket in self._running:
                    # Granted, then cancelled before it could run: give it back.
                    self._running.discard(ticket)
                else:
                    with contextlib.suppress(ValueError):
                        self._waiting.remove(ticket)
                self._dispatch()
            self._changed()
            raise
        return ticket

    def _anyone_ahead(self, ticket: Ticket) -> bool:
        """A waiter who goes before `ticket` and could run now: don't let a
        newcomer slip past it."""
        return any(
            t.order() < ticket.order() and self._can_start(t) for t in self._waiting
        )

    def _grant(self, ticket: Ticket) -> None:
        ticket.borrowed = (
            ticket.lane == "background"
            and self._worker_side() >= self.slots - self.reserved
        )
        ticket.granted_at = time.perf_counter()
        self._running.add(ticket)

    def release(self, ticket: Ticket) -> None:
        with self._lock:
            if ticket not in self._running:
                return
            self._running.discard(ticket)
            self._dispatch()
        self._changed()

    def _dispatch(self) -> None:
        """Hand free slots to waiters, best first. A waiter that can't start
        (the system cap, say) doesn't hold up ones behind it that can.
        Called with the lock held."""
        progressed = True
        while progressed and self._waiting:
            progressed = False
            for ticket in sorted(self._waiting, key=Ticket.order):
                if ticket.future is not None and ticket.future.done():
                    # Cancelled while waiting; acquire() cleans it up.
                    continue
                if self._can_start(ticket):
                    self._waiting.remove(ticket)
                    self._grant(ticket)
                    _wake(ticket)
                    progressed = True
                    break

    def busy_snapshot(self) -> tuple[int, int]:
        """(slots in use, requests waiting), consistently."""
        with self._lock:
            return len(self._running), len(self._waiting)

    @contextlib.asynccontextmanager
    async def slot(
        self,
        lane: Lane,
        *,
        agent_id: str | None = None,
        label: str = "",
        seq: int | None = None,
    ) -> AsyncIterator[Ticket]:
        ticket = await self.acquire(lane, agent_id=agent_id, label=label, seq=seq)
        try:
            yield ticket
        finally:
            self.release(ticket)
