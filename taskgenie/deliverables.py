"""What a lead has to deliver, and how far along it is.

Every lead (the CEO, a manager) may keep a list: `Agent.deliverables`. An item
follows the work done for it rather than what someone says about it: `assign`
names the items a task is for, and from then on its state comes from the task
(running, blocked, finished) and from the lead's `review` of the result. Done
means accepted. The lists nest by themselves: what a manager puts on its list
while it works on its own lead's item belongs under that item (`Item.under`),
and only the user sees it all; each lead sees its own.

A plan changes: items can be added, reworded, dropped (with a reason) and
reopened at any time, and new work for a finished one reopens it.

No I/O and no events here: every change returns the items it changed, and
`Agent` tells the world.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from typing import Any

MAX_OPEN = 60  # items of one lead that aren't done or dropped
MAX_TITLE_CHARS = 160
MAX_REASON_CHARS = 300

# How a state reads to an agent. (The page has its own words: deliverables.js.)
LABELS = {
    "todo": "to do",
    "active": "in progress",
    "blocked": "BLOCKED",
    "review": "finished, awaiting your `review`",
    "rework": "sent back",
    "stopped": "its work stopped before it was finished",
    "done": "done",
    "dropped": "dropped",
}
CLOSED = frozenset({"done", "dropped"})


@dataclass
class Item:
    id: str
    title: str
    # Whose item it's part of: [agent id, item id], or None.
    under: list[str] | None = None
    # The tasks assigned for it: handle -> [agent id, how it is]: "running",
    # "finished" (not reviewed), "accepted", "rejected", "blocked", "stopped".
    tasks: dict[str, list[str]] = field(default_factory=dict)
    accepted: bool = False  # its lead said it's done, whatever the tasks say
    dropped: str | None = None  # why
    reopened: bool = False  # it was done before
    later: bool = False  # added once the work had begun

    @property
    def state(self) -> str:
        if self.dropped is not None:
            return "dropped"
        if self.accepted:
            return "done"
        how = {state for _agent, state in self.tasks.values()}
        for task, state in (
            ("running", "active"),
            ("blocked", "blocked"),
            ("finished", "review"),
            ("rejected", "rework"),
            ("stopped", "stopped"),
            ("accepted", "done"),
        ):
            if task in how:
                return state
        return "todo"

    def public(self) -> dict[str, Any]:
        """As the page gets it."""
        out: dict[str, Any] = {"id": self.id, "title": self.title, "state": self.state}
        if self.under:
            out["under"] = list(self.under)
        if agents := list(dict.fromkeys(agent for agent, _ in self.tasks.values())):
            out["agents"] = agents
        if self.dropped:
            out["reason"] = self.dropped
        if self.reopened:
            out["reopened"] = True
        if self.later:
            out["later"] = True
        return out


def _title(text: str) -> str:
    title = " ".join(text.split())
    if not title or title[0] in "{[":
        raise ValueError(f"a title is a few plain words (not {title[:40]!r})")
    if len(title) > MAX_TITLE_CHARS:
        raise ValueError(
            f"titles are at most {MAX_TITLE_CHARS} characters: say what's "
            f"delivered, not how ({title[:40]}...)"
        )
    return title


class Deliverables:
    """One lead's list, in the order it was written."""

    def __init__(self, saved: dict[str, Any] | None = None) -> None:
        self.items: dict[str, Item] = {}
        self._made = 0
        for row in (saved or {}).get("items", []):
            item = Item(**row)
            for task in item.tasks.values():
                if task[1] == "running":  # (its task died with the process)
                    task[1] = "stopped"
            self.items[item.id] = item
        self._made = int((saved or {}).get("made", len(self.items)))

    def to_dict(self) -> dict[str, Any]:
        return {"made": self._made, "items": [asdict(i) for i in self.items.values()]}

    def __bool__(self) -> bool:
        return bool(self.items)

    def counts(self) -> tuple[int, int]:
        """(done, all but the dropped)."""
        states = [i.state for i in self.items.values()]
        return states.count("done"), len(states) - states.count("dropped")

    def find(self, name: str) -> Item | None:
        """By id, or by title."""
        name = name.strip()
        if name.lower() in self.items:
            return self.items[name.lower()]
        same = [i for i in self.items.values() if i.title.lower() == name.lower()]
        return same[-1] if same else None

    # -- the lead's own changes ---------------------------------------------

    def add(self, title: str, under: list[str] | None) -> Item:
        """ValueError says what's wrong."""
        title = _title(title)
        there = self.find(title)
        if there is not None and there.state not in CLOSED:
            raise ValueError(f"{there.id} is that already ({title[:60]})")
        if sum(i.state not in CLOSED for i in self.items.values()) >= MAX_OPEN:
            raise ValueError(
                f"{MAX_OPEN} items are open: put small ones together, or leave the "
                "detail to the managers' own lists"
            )
        begun = any(i.state != "todo" for i in self.items.values())
        self._made += 1
        item = Item(
            f"d{self._made}", title, list(under) if under else None, later=begun
        )
        self.items[item.id] = item
        return item

    def reword(self, item: Item, title: str) -> None:
        item.title = _title(title)

    def accept(self, item: Item) -> None:
        running = [h for h, (_agent, how) in item.tasks.items() if how == "running"]
        if running:
            raise ValueError(
                f"{item.id} is still being worked on ({', '.join(running)}): await "
                "the result, then `review` it"
            )
        item.accepted, item.dropped = True, None

    def drop(self, item: Item, reason: str) -> None:
        reason = " ".join(reason.split())
        if not reason:
            raise ValueError(f"say why {item.id} is dropped (`reason`)")
        item.dropped, item.accepted = reason[:MAX_REASON_CHARS], False

    def reopen(self, item: Item) -> None:
        if item.state == "done":
            item.reopened = True
        item.accepted, item.dropped = False, None
        for handle, (_agent, how) in list(item.tasks.items()):
            if how != "running":
                del item.tasks[handle]

    # -- what happens to the work ---------------------------------------------

    def assigned(self, items: Iterable[Item], handle: str, agent_id: str) -> list[Item]:
        """A task was given out for these: what went wrong before, and what
        the same agent handed in before, is being dealt with."""
        changed = list(items)
        for item in changed:
            if item.state == "done":
                item.reopened = True
            item.accepted, item.dropped = False, None
            for other, (agent, how) in list(item.tasks.items()):
                if how in ("blocked", "rejected", "stopped") or (
                    agent == agent_id and how == "finished"
                ):
                    del item.tasks[other]
            item.tasks[handle] = [agent_id, "running"]
        return changed

    def of_task(self, handle: str) -> list[Item]:
        return [i for i in self.items.values() if handle in i.tasks]

    def ended(self, handle: str, how: str) -> list[Item]:
        """The task ended: "finished", "blocked" or "stopped"."""
        changed = [i for i in self.of_task(handle) if i.tasks[handle][1] == "running"]
        for item in changed:
            item.tasks[handle][1] = how
        return changed

    def resumed(self, handle: str) -> list[Item]:
        """A task that was going when the session was paused goes on."""
        changed = self.of_task(handle)
        for item in changed:
            item.tasks[handle][1] = "running"
        return changed

    def finished_after_all(self, handle: str) -> list[Item]:
        """A task that was cut off, or blocked, is finished now: its lead's to
        review."""
        changed = [i for i in self.of_task(handle) if i.tasks[handle][1] != "accepted"]
        for item in changed:
            item.tasks[handle][1] = "finished"
        return changed

    def reviewed(self, handle: str, accepted: bool) -> list[Item]:
        """The lead's verdict on a task that ended. (One that's running is
        judged once it's done.)"""
        changed = [i for i in self.of_task(handle) if i.tasks[handle][1] != "running"]
        for item in changed:
            if not accepted and item.state == "done":
                item.reopened, item.accepted = True, False
            item.tasks[handle][1] = "accepted" if accepted else "rejected"
        return changed

    def end(self, reason: str) -> list[Item]:
        """Its lead is gone, or has another job: nobody works on what's open."""
        changed = [i for i in self.items.values() if i.state not in CLOSED]
        for item in changed:
            self.drop(item, reason)
        return changed

    # -- for the lead to read -------------------------------------------------

    def brief(self) -> str:
        """On one line, for the fact sheet of a compaction: what's open in
        full, the rest by name."""
        parts = [self.line(i) for i in self.items.values() if i.state not in CLOSED]
        for state in ("done", "dropped"):
            names = [
                f"{i.id} {i.title}" for i in self.items.values() if i.state == state
            ]
            if names:
                more = f" and {len(names) - 20} before" if len(names) > 20 else ""
                parts.append(f"{state}{more}: {', '.join(names[-20:])}")
        return "; ".join(parts)

    def line(self, item: Item) -> str:
        text = f"{item.id} {item.title}: {LABELS[item.state]}"
        if item.state == "dropped":
            return f"{text} ({item.dropped})"
        waiting = {"review": "finished", "active": "running", "blocked": "blocked"}
        how = waiting.get(item.state)
        handles = [h for h, (_agent, state) in item.tasks.items() if state == how]
        return f"{text} ({', '.join(handles)})" if handles else text

    def text(self, items: Iterable[Item] | None = None) -> str:
        """The list, or only `items`, and how many are done."""
        done, total = self.counts()
        rows = self.items.values() if items is None else items
        return "\n".join(
            [f"{done} of {total} done.", *(f"- {self.line(i)}" for i in rows)]
        )
