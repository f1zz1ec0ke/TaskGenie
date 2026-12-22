"""One session's agents, and where they work.

Each session has its own `Org`: the agents it hired (by id) and its
scratch / workspace roots. Several sessions can run in one process (the
`--serve` server) without seeing each other's agents.

An agent belongs to the org it was created in: its parent's, or, for a
session's CEO, the one the session passes in. Code running inside a
session's task can also find it with `current_org()` (the session sets
`CURRENT_ORG` the way it sets `events.SESSION_ID`). Outside any session --
tests, the CLI's helpers -- `current_org()` is a process-wide default org.
"""

from __future__ import annotations

from collections.abc import Callable
from contextvars import ContextVar
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from taskgenie.agent import Agent


class Org:
    def __init__(
        self,
        session_id: str | None = None,
        *,
        scratch_root: str | None = None,
        workspace_root: str | None = None,
    ) -> None:
        self.session_id = session_id
        self.agents: dict[str, Agent] = {}
        # Tokens spent by agents no longer here (a /reset dropped them).
        self.retired_tokens = 0
        # Per-agent scratch dirs live under here (None: under CONFIG's
        # data dir). Deliverables go to the shared workspace.
        self.scratch_root = scratch_root
        self.workspace_root = workspace_root
        # The session is paused (SessionManager.pause): every agent holds at
        # its next turn boundary, those hired meanwhile included.
        self.holding = False
        # The workspace's history (versions.WorkspaceVersions), or None.
        self.versions: Any = None
        # Takes the name the CEO gives the session, returns what to tell it
        # (SessionRunner). None outside a session.
        self.on_name: Callable[[str], str] | None = None

    def __repr__(self) -> str:
        return f"Org(session_id={self.session_id!r}, agents={len(self.agents)})"


_DEFAULT_ORG = Org()
CURRENT_ORG: ContextVar[Org] = ContextVar("taskgenie_org", default=_DEFAULT_ORG)


def current_org() -> Org:
    return CURRENT_ORG.get()
