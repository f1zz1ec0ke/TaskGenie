"""Live generation buffers: what each agent is producing *right now*.

Streaming tokens deliberately bypass the event bus. The bus is bounded
(drop-oldest) and every bus event is persisted to events.jsonl; a few
hundred agents streaming token by token would evict the events that
matter (spawns, status changes) and bloat the log. Instead:

  - `LLM.chat(on_delta=...)` reports each streamed piece here, keyed by
    agent id.
  - The hub keeps the in-progress reply per agent, so a viewer that opens
    an agent mid-generation sees everything produced so far.
  - Listeners (the web server) are notified of every piece and decide who
    needs it -- in practice only browsers watching that agent.
  - Nothing here is persisted: once the reply is complete it lands in the
    agent's message history and the normal events, as before.

Sessions run on their own threads: the buffers are under a lock, and
listeners are called on the producing session's thread (they hand off to
their own loop).
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)

# Listener(agent_id, delta). Delta types: begin / end plus the
# LLM.chat stream types (reset, content, reasoning, tool_name, tool_args).
LiveListener = Callable[[str, dict[str, Any]], None]


@dataclass
class Generation:
    agent_id: str
    agent_name: str
    started: float = field(default_factory=time.time)
    content: list[str] = field(default_factory=list)
    reasoning: list[str] = field(default_factory=list)
    # index -> {"name": str, "arguments": [str, ...]}
    tool_calls: dict[int, dict[str, Any]] = field(default_factory=dict)
    # How many deltas it has taken: each carries its number, a snapshot the
    # latest, so a browser that got a snapshot skips the deltas already in it
    # (after a resync they came again, and the text doubled).
    seq: int = 0

    def apply(self, delta: dict[str, Any]) -> None:
        kind = delta.get("type")
        if kind == "reset":
            self.content.clear()
            self.reasoning.clear()
            self.tool_calls.clear()
        elif kind == "content":
            self.content.append(delta.get("text", ""))
        elif kind == "reasoning":
            self.reasoning.append(delta.get("text", ""))
        elif kind == "tool_name":
            slot = self._slot(delta.get("index", 0))
            slot["name"] = delta.get("name", "")
        elif kind == "tool_args":
            self._slot(delta.get("index", 0))["arguments"].append(delta.get("text", ""))

    def _slot(self, index: int) -> dict[str, Any]:
        return self.tool_calls.setdefault(index, {"name": "", "arguments": []})

    def snapshot(self) -> dict[str, Any]:
        return {
            "agent_id": self.agent_id,
            "agent_name": self.agent_name,
            "started": self.started,
            "seq": self.seq,
            "content": "".join(self.content),
            "reasoning": "".join(self.reasoning),
            "tool_calls": [
                {
                    "index": i,
                    "name": slot["name"],
                    "arguments": "".join(slot["arguments"]),
                }
                for i, slot in sorted(self.tool_calls.items())
            ],
        }


class LiveHub:
    def __init__(self) -> None:
        self._gens: dict[str, Generation] = {}
        self._listeners: list[LiveListener] = []
        self._lock = threading.Lock()

    # -- producer side (Agent._run_loop) --------------------------------

    def begin(self, agent_id: str, agent_name: str) -> None:
        with self._lock:
            self._gens[agent_id] = Generation(agent_id=agent_id, agent_name=agent_name)
        self._notify(agent_id, {"type": "begin", "agent_name": agent_name})

    def delta(self, agent_id: str, delta: dict[str, Any]) -> None:
        with self._lock:
            gen = self._gens.get(agent_id)
            if gen is None:
                return  # begin() not called (or already ended); drop stragglers
            gen.apply(delta)
            gen.seq += 1
            delta = {**delta, "seq": gen.seq}
        self._notify(agent_id, delta)

    def end(self, agent_id: str) -> None:
        with self._lock:
            ended = self._gens.pop(agent_id, None) is not None
        if ended:
            self._notify(agent_id, {"type": "end"})

    # -- consumer side (web server) -------------------------------------

    def snapshot(self, agent_id: str) -> dict[str, Any] | None:
        with self._lock:
            gen = self._gens.get(agent_id)
            return gen.snapshot() if gen is not None else None

    def active(self) -> list[str]:
        """Ids of agents currently waiting on / receiving an LLM reply."""
        with self._lock:
            return list(self._gens)

    def add_listener(self, listener: LiveListener) -> None:
        with self._lock:
            self._listeners = [*self._listeners, listener]

    def remove_listener(self, listener: LiveListener) -> None:
        with self._lock:
            self._listeners = [x for x in self._listeners if x is not listener]

    def clear(self, agent_ids: Iterable[str] | None = None) -> None:
        """Forget the buffers of `agent_ids` (a session ended), or every
        buffer. Listeners stay."""
        with self._lock:
            ids = list(self._gens if agent_ids is None else agent_ids)
        for agent_id in ids:
            self.end(agent_id)

    def _notify(self, agent_id: str, delta: dict[str, Any]) -> None:
        for listener in self._listeners:  # (replaced, never changed in place)
            try:
                listener(agent_id, delta)
            except Exception:
                logger.warning("live listener raised", exc_info=True)


LIVE = LiveHub()
