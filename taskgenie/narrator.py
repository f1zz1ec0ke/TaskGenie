"""Story Mode narrator: sarcastic running commentary on the agent run.

A background asyncio task that periodically feeds recent events to the
LLM and gets back 2-3 sentences of dry, sarcastic narration, published as
`story` events that the web UI shows on its Story Mode panel.
"""

from __future__ import annotations

import asyncio
import dataclasses
import time
from dataclasses import dataclass, field

from taskgenie.events import BUS, Event
from taskgenie.llm import LLM

# The narrator only needs the recent past, in brief.
_QUEUE_EVENTS = 300
_FIELD_CHARS = 400


def _slim(event: Event) -> Event:
    """A copy of `event` with every data field cut short: the narration
    prompt only uses a few hundred characters of anything."""
    data: dict[str, object] = {}
    for key, value in (event.data or {}).items():
        if isinstance(value, str):
            data[key] = value[:_FIELD_CHARS]
        elif isinstance(value, (int, float, bool)) or value is None:
            data[key] = value
        else:
            data[key] = str(value)[:_FIELD_CHARS]
    return dataclasses.replace(event, data=data)


NARRATOR_SYSTEM_PROMPT = (
    "You are a sarcastic narrator watching a team of AI agents attempt to "
    "complete a task. Think Douglas Adams meets a bored IT department "
    "observer who's seen it all.\n\n"
    "Rules:\n"
    "- Exactly 2-3 sentences per update.\n"
    "- Dry, witty. Occasionally throw shade at the bureaucracy.\n"
    "- Never mean-spirited -- amused, not hostile.\n"
    "- Reference specific agents by name and what they're doing.\n"
    "- No emojis. No hashtags. Plain text.\n"
    "- If things go well, grudgingly acknowledge it.\n"
    "- If things go badly, savor it.\n"
    "- You're narrating a nature documentary about middle management, "
    "except everyone is an AI and nobody has a body.\n"
    "Reply with ONLY your narration. No preamble."
)

NARRATE_INTERVAL = 45.0
MIN_NEW_EVENTS = 3
MAX_EVENTS_IN_PROMPT = 100


@dataclass
class NarrationEntry:
    text: str
    ts: float = field(default_factory=time.time)


def _format_events(events: list[Event]) -> str:
    lines: list[str] = []
    for e in events:
        d = e.data
        if e.kind == "spawn":
            detail = f"appeared (role: {d.get('role_type', '?')})"
        elif e.kind == "hire":
            detail = f"hired {d.get('child_name', '?')} as {d.get('role_type', '?')}"
        elif e.kind == "assign":
            task = d.get("task", "")[:100]
            detail = f"assigned: {task}"
        elif e.kind == "narrate":
            text = d.get("text", "")[:100]
            detail = f'thinking: "{text}"'
        elif e.kind == "tool_call":
            detail = f"called {d.get('tool', '?')}"
        elif e.kind == "complete":
            report = d.get("report", "")[:80]
            detail = f"finished: {report}"
        elif e.kind == "blocked":
            detail = f"stuck: {d.get('reason', '?')}"
        elif e.kind == "error":
            detail = f"error: {d.get('message', '?')}"
        elif e.kind == "fire":
            detail = f"fired {d.get('agent_name', '?')}"
        elif e.kind == "review":
            verdict = "approved" if d.get("accepted") else "rejected"
            detail = f"{verdict} work"
        elif e.kind == "rehire":
            detail = "got a second chance"
        else:
            detail = e.kind
        lines.append(f"- {e.agent_name}: {detail}")
    return "\n".join(lines)


class StoryNarrator:
    def __init__(self, session_id: str | None = None) -> None:
        self.session_id = session_id
        self.entries: list[NarrationEntry] = []
        self._buf: list[Event] = []
        self._task: asyncio.Task[None] | None = None
        self._stop = asyncio.Event()

    async def start(self) -> None:
        self._stop.clear()
        self._task = asyncio.create_task(self._loop(), name="story-narrator")

    async def stop(self) -> None:
        self._stop.set()
        if self._task and not self._task.done():
            self._task.cancel()
            try:
                await self._task
            except (asyncio.CancelledError, Exception):  # noqa: BLE001, S110 -- stopping our own background task at session end; its errors don't matter
                pass

    async def _loop(self) -> None:
        # A small queue: while _generate waits for a model slot (the
        # background lane runs only when nobody else is waiting -- that can be
        # a long time) the bus drops the oldest events, instead of this
        # holding thousands of full ones (tool results, file contents).
        queue = BUS.subscribe(maxsize=_QUEUE_EVENTS)
        last_narration = 0.0
        try:
            while not self._stop.is_set():
                try:
                    event = await asyncio.wait_for(queue.get(), timeout=1.0)
                    self._take(event)
                    # Drain anything else already queued in one go. Otherwise
                    # a burst trickles in one-per-second, and events that
                    # arrive during the multi-second _generate() call below
                    # back up; this keeps the narration context fresh.
                    while True:
                        try:
                            self._take(queue.get_nowait())
                        except asyncio.QueueEmpty:
                            break
                    if len(self._buf) > 150:
                        self._buf = self._buf[-150:]
                except TimeoutError:
                    pass

                now = time.time()
                new_count = sum(1 for e in self._buf if e.ts > last_narration)
                if (
                    now - last_narration >= NARRATE_INTERVAL
                    and new_count >= MIN_NEW_EVENTS
                    and len(self._buf) >= 3
                ):
                    try:
                        text = await self._generate(self._buf[-MAX_EVENTS_IN_PROMPT:])
                        if text:
                            self.entries.append(NarrationEntry(text=text))
                            if len(self.entries) > 50:
                                self.entries = self.entries[-50:]
                            # On the bus so the web UI shows it live and the
                            # session log keeps it for replay.
                            BUS.publish(
                                Event(
                                    "story", "narrator", "Narrator", data={"text": text}
                                )
                            )
                    except Exception:  # noqa: BLE001, S110 -- narration is cosmetic; skip this update
                        pass
                    last_narration = time.time()
        except asyncio.CancelledError:
            pass
        finally:
            BUS.unsubscribe(queue)

    def _take(self, event: Event) -> None:
        if event.kind == "story":
            return  # our own output
        if self.session_id is not None and event.session_id != self.session_id:
            return  # another session's (or nobody's) events
        self._buf.append(_slim(event))

    async def _generate(self, events: list[Event]) -> str:
        prev = ""
        if self.entries:
            prev = (
                f'\n\nYour previous narration: "{self.entries[-1].text}"\n'
                "Don't repeat yourself. Build on the story."
            )
        response = await LLM.chat(
            messages=[
                {"role": "system", "content": NARRATOR_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": (
                        f"Here's what the agents have been up to:\n\n"
                        f"{_format_events(events)}{prev}\n\n"
                        f"Narrate this."
                    ),
                },
            ],
            tools=None,
            # Background: only when no agent is waiting for the model.
            lane="background",
            label="Narrator",
            conversation="narrator",
        )
        return (response.get("content") or "").strip()
