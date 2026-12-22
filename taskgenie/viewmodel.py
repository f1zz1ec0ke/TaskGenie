"""Server-side projection of a session, built from bus events.

This is the state the web UI renders: the agent tree, each agent's status
and activity, run counters, the event log, which agent wrote which
workspace file, the session phase and any open prompt for the user. It
replaces the retired TUI's in-memory `AgentView` model and keeps its
semantics (activity log, compaction telemetry, follow-ups, blockers).

One projection, three uses:
  - live: the web hub applies every bus event and pushes `take_changes()`
    to browsers a few times a second;
  - late join / reconnect: `snapshot()` gives a browser the whole picture;
  - replay: `replay(events)` rebuilds the projection of a past session from
    its events.jsonl, optionally only up to a point in time.

Everything here is plain data; agent-produced text is never interpreted as
markup (the browser renders it as text).
"""

from __future__ import annotations

import posixpath
import time
from collections import deque
from typing import Any

from taskgenie.events import Event, belongs_to

# Per agent. Every agent's is in the view's state: with hundreds of agents
# this is most of a checkpoint's size.
ACTIVITY_LOG_CAP = 100
# Gaps between events longer than this don't count as working time (the
# session was waiting on you, or stopped and resumed later).
IDLE_GAP_SECONDS = 300.0
EVENT_LOG_CAP = 1000
FILE_WRITES_CAP = 20
STORY_CAP = 50
# The conversation with the user (chat view): entries kept per session.
CHAT_CAP = 500
_TRIM_CHARS = 200
_SUMMARY_CHARS = 300

# Workspace-writing tools and the argument naming the file they touch.
_WRITE_TOOLS = {
    "write_workspace": "path",
    "edit_workspace": "path",
    "copy_to_workspace": "workspace_path",
    "restore_workspace": "path",
}
# A tool reply starting with one of these means the call failed.
_FAILURE_PREFIXES = (
    "ERROR",
    "[error]",
    "[tool_error]",
    "[tool_pipeline_error]",
    "[tool_args_error]",
    "[unknown_tool]",
    "[MCP_ERROR]",
)


def trunc(text: Any, n: int) -> str:
    text = str(text or "").strip()
    return text if len(text) <= n else text[: n - 1] + "…"


def trim_for_activity(value: Any) -> Any:
    """Recursively clip string leaves so one fat tool_args dict can't hold
    megabytes alive in an agent's activity log. Keeps the structure."""
    if isinstance(value, str):
        if len(value) > _TRIM_CHARS:
            return value[:_TRIM_CHARS] + "…(truncated)"
        return value
    if isinstance(value, dict):
        return {k: trim_for_activity(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [trim_for_activity(v) for v in value]
    return value


def short_args(args: dict[str, Any]) -> str:
    parts = []
    for k, v in (args or {}).items():
        sv = str(v)
        if len(sv) > 40:
            sv = sv[:37] + "…"
        parts.append(f"{k}={sv}")
    return ", ".join(parts)


# Tools an agent waits on others in (`AgentView.awaiting`).
_AWAITING_TOOLS = frozenset({"await_results", "wait_for_messages"})


class AgentView:
    def __init__(
        self,
        agent_id: str,
        name: str,
        role_type: str,
        depth: int,
        parent_id: str | None = None,
        ts: float | None = None,
    ) -> None:
        now = ts if ts is not None else time.time()
        self.id = agent_id
        self.name = name
        self.role_type = role_type
        self.depth = depth
        self.parent_id = parent_id
        self.children_ids: list[str] = []
        self.status = "idle"
        self.task = ""
        self.narration = ""
        self.last_tool = ""
        self.last_tool_args: dict[str, Any] = {}
        self.report = ""
        self.blocker_reason = ""
        self.blocker_needs = ""
        self.partial_progress = ""
        self.question = ""
        self.question_options: list[str] = []
        self.question_context = ""
        self.follow_ups: list[dict[str, str]] = []
        self.last_error = ""
        self.errors = 0
        self.spawn_time = now
        self.last_activity = now
        self.activity_log: list[dict[str, Any]] = []
        self.llm_calls = 0
        self.prompt_tokens = 0
        self.cached_tokens = 0
        self.completion_tokens = 0
        self.tool_calls = 0
        self.paused = False
        self.inbox_pending = 0
        # Agents this one is blocked on in `await_results` (by id).
        self.waiting_on: list[str] = []
        # In `await_results` / `wait_for_messages`: working, but on others
        # (not "active": the chat status counts the working who aren't).
        self.awaiting = False
        self.compaction_count = 0
        self.compaction_skipped = 0
        self.compaction_failed = 0
        self.compaction_tokens_saved = 0
        self.compaction_messages_compacted = 0
        self.compaction_duration_ms = 0.0

    def push_activity(
        self, kind: str, text: str, ts: float | None = None, **extra: Any
    ) -> dict[str, Any]:
        entry: dict[str, Any] = {
            "ts": ts if ts is not None else time.time(),
            "kind": kind,
            "text": text,
        }
        if extra:
            entry.update(extra)
        self.activity_log.append(entry)
        if len(self.activity_log) > ACTIVITY_LOG_CAP:
            self.activity_log = self.activity_log[-ACTIVITY_LOG_CAP:]
        return entry

    def summary(self) -> dict[str, Any]:
        """Compact view for the graph and agent cards."""
        return {
            "id": self.id,
            "name": self.name,
            "role": self.role_type,
            "depth": self.depth,
            "parent_id": self.parent_id,
            "children": list(self.children_ids),
            "status": self.status,
            "task": trunc(self.task, _SUMMARY_CHARS),
            "narration": trunc(self.narration, _SUMMARY_CHARS),
            "last_tool": self.last_tool,
            "last_tool_args": trunc(short_args(self.last_tool_args), 160),
            "report": trunc(self.report, _SUMMARY_CHARS),
            "blocker": (
                {
                    "reason": self.blocker_reason,
                    "needs": self.blocker_needs,
                    "partial": self.partial_progress,
                }
                if self.blocker_reason or self.blocker_needs
                else None
            ),
            "question": (
                {
                    "question": self.question,
                    "options": list(self.question_options),
                    "context": self.question_context,
                }
                if self.question
                else None
            ),
            "follow_ups": len(self.follow_ups),
            "errors": self.errors,
            "last_error": trunc(self.last_error, _SUMMARY_CHARS),
            "llm_calls": self.llm_calls,
            "prompt_tokens": self.prompt_tokens,
            "cached_tokens": self.cached_tokens,
            "completion_tokens": self.completion_tokens,
            "tool_calls": self.tool_calls,
            "paused": self.paused,
            "inbox_pending": self.inbox_pending,
            "waiting_on": list(self.waiting_on),
            "awaiting": self.awaiting,
            "compaction": {
                "count": self.compaction_count,
                "skipped": self.compaction_skipped,
                "failed": self.compaction_failed,
                "tokens_saved": self.compaction_tokens_saved,
                "messages_compacted": self.compaction_messages_compacted,
                "duration_ms": round(self.compaction_duration_ms),
            },
            "spawn_ts": self.spawn_time,
            "last_activity": self.last_activity,
            "activity_count": len(self.activity_log),
        }

    def detail(self) -> dict[str, Any]:
        out = self.summary()
        out.update(
            task=self.task,
            narration=self.narration,
            report=self.report,
            follow_ups=list(self.follow_ups),
            activity=list(self.activity_log),
        )
        return out


class ViewModel:
    def __init__(self, session_id: str | None = None) -> None:
        self.reset(session_id)

    # -- lifecycle --------------------------------------------------------

    def reset(self, session_id: str | None, info: dict[str, Any] | None = None) -> None:
        """Start projecting a (new) session from scratch."""
        self.session_id = session_id
        self.info: dict[str, Any] = dict(info or {})
        self.agents: dict[str, AgentView] = {}
        self.root_id: str | None = None
        self.phase = "idle"
        self.phase_detail: dict[str, Any] = {}
        self.prompt: dict[str, Any] | None = None
        self.report: dict[str, Any] | None = None
        self.llm_calls = 0
        self.prompt_tokens = 0
        self.cached_tokens = 0
        self.completion_tokens = 0
        self.tool_calls_total = 0
        self.start_time: float | None = None
        self.last_event_ts: float | None = None
        # Time the team spent working: the sum of gaps between events,
        # leaving out idle gaps (so a resumed session's clock doesn't count
        # the days in between).
        self.active_seconds = 0.0
        self.log: deque[dict[str, Any]] = deque(maxlen=EVENT_LOG_CAP)
        # path -> list of {agent_id, agent_name, tool, ts, mode}
        self.files: dict[str, list[dict[str, Any]]] = {}
        self.story: list[dict[str, Any]] = []
        # Who narrates (voice ids; two for a duo): from `narrator` events.
        self.narrator_voices: list[str] = []
        self.narrator_on = False
        # The conversation: what the user said, the CEO's replies and
        # questions, its exchanges with the team, reports, session notes.
        self.chat: deque[dict[str, Any]] = deque(maxlen=CHAT_CAP)
        self.chat_seq = 0  # ids for chat entries (the browser keys on them)
        self._new_chat: list[dict[str, Any]] = []
        # Each lead's list of deliverables, in its order: agent id -> item id
        # -> the item (deliverables.Item.public).
        self.deliverables: dict[str, dict[str, dict[str, Any]]] = {}
        self._new_deliverables: dict[str, dict[str, dict[str, Any]]] = {}
        # task handle -> the agent it was assigned to (for `waiting_on`)
        self.handles: dict[str, str] = {}
        # agent_id -> (tool, args) of the call awaiting its result
        self._pending_call: dict[str, tuple[str, dict[str, Any]]] = {}
        self._dirty_agents: set[str] = set()
        self._new_log: list[dict[str, Any]] = []
        self._new_activity: list[tuple[str, dict[str, Any]]] = []
        self._session_dirty = True
        # The report and story can be tens of KB; a patch carries them only
        # when they changed (clients merge a patch's session into theirs).
        self._report_dirty = True
        self._story_dirty = True

    def seed_from_registry(self, registry: dict[str, Any]) -> None:
        """Add agents that exist but whose spawn events this projection never
        saw (created before it subscribed). Two passes so iteration order
        doesn't matter."""
        for aid, agent in registry.items():
            if aid in self.agents:
                continue
            parent = getattr(agent, "parent", None)
            view = AgentView(
                agent_id=aid,
                name=agent.name,
                role_type=agent.role_type,
                depth=agent.depth,
                parent_id=parent.id if parent is not None else None,
            )
            view.status = agent.status
            view.blocker_reason = getattr(agent, "blocker_reason", "")
            view.blocker_needs = getattr(agent, "blocker_needs", "")
            view.follow_ups = list(getattr(agent, "follow_ups", []) or [])
            view.prompt_tokens = int(getattr(agent, "prompt_tokens", 0) or 0)
            view.cached_tokens = int(getattr(agent, "cached_tokens", 0) or 0)
            view.completion_tokens = int(getattr(agent, "completion_tokens", 0) or 0)
            view.paused = bool(getattr(agent, "paused", False))
            view.inbox_pending = len(getattr(agent, "inbox", []) or [])
            stats = getattr(agent, "compaction_stats", {}) or {}
            view.compaction_count = int(stats.get("count", 0))
            view.compaction_skipped = int(stats.get("skipped", 0))
            view.compaction_failed = int(stats.get("failed", 0))
            view.compaction_tokens_saved = int(stats.get("tokens_saved", 0))
            view.compaction_messages_compacted = int(stats.get("messages_compacted", 0))
            view.compaction_duration_ms = float(stats.get("duration_ms", 0.0))
            self.agents[aid] = view
            self._dirty_agents.add(aid)
        for aid, agent in registry.items():
            if aid not in self.agents:
                continue
            parent = getattr(agent, "parent", None)
            if parent is None:
                self.root_id = aid
            elif parent.id in self.agents:
                siblings = self.agents[parent.id].children_ids
                if aid not in siblings:
                    siblings.append(aid)
                    self._dirty_agents.add(parent.id)

    # -- applying events ----------------------------------------------------

    def apply(self, event: Event, *, force: bool = False) -> None:
        if not force and not belongs_to(event, self.session_id):
            return
        if self.start_time is None or event.ts < self.start_time:
            self.start_time = event.ts
        if self.last_event_ts is not None:
            gap = event.ts - self.last_event_ts
            if 0 < gap <= IDLE_GAP_SECONDS:
                self.active_seconds += gap
            elif gap > 0 and self.phase == "running":
                # One long step (a slow model's reply). The browser's clock
                # counted this much of it, and mustn't jump back.
                self.active_seconds += IDLE_GAP_SECONDS
        if self.last_event_ts is None or event.ts > self.last_event_ts:
            self.last_event_ts = event.ts
        handler = getattr(self, f"_on_{event.kind}", None)
        if handler is not None:
            handler(event, event.data or {})

    def apply_dict(self, row: dict[str, Any]) -> None:
        """Apply one events.jsonl row (as written by JSONLEventLogger)."""
        self.apply(
            Event(
                kind=row.get("kind", ""),  # type: ignore[arg-type]
                agent_id=row.get("agent_id", ""),
                agent_name=row.get("agent_name", ""),
                ts=float(row.get("ts") or 0.0),
                data=row.get("data") or {},
                session_id=row.get("session_id"),
            ),
            force=True,
        )

    @classmethod
    def replay(
        cls,
        rows: list[dict[str, Any]],
        session_id: str | None = None,
        until: int | None = None,
        info: dict[str, Any] | None = None,
    ) -> ViewModel:
        vm = cls(session_id)
        vm.info = dict(info or {})
        for row in rows if until is None else rows[:until]:
            vm.apply_dict(row)
        return vm

    # -- checkpoints (see taskgenie/replay.py) --------------------------------

    def to_state(self) -> dict[str, Any]:
        """Everything this projection knows, as JSON-ready data. Pending
        changes are not included: a checkpoint is a starting point, not a
        patch."""
        state = {k: v for k, v in vars(self).items() if not k.startswith("_")}
        state["log"] = list(self.log)
        state["chat"] = list(self.chat)
        state["agents"] = {aid: dict(vars(view)) for aid, view in self.agents.items()}
        state["pending_call"] = {
            aid: [tool, args] for aid, (tool, args) in self._pending_call.items()
        }
        return state

    @classmethod
    def from_state(cls, state: dict[str, Any]) -> ViewModel:
        """Inverse of `to_state`. Fields a newer version added keep their
        defaults (the checkpoint's version check guards real changes)."""
        vm = cls(state.get("session_id"))
        pending = state.get("pending_call") or {}
        for key, value in state.items():
            if key in ("agents", "log", "chat", "pending_call"):
                continue
            setattr(vm, key, value)
        vm.log = deque(state.get("log") or [], maxlen=EVENT_LOG_CAP)
        vm.chat = deque(state.get("chat") or [], maxlen=CHAT_CAP)
        for aid, fields in (state.get("agents") or {}).items():
            view = AgentView(
                aid,
                fields.get("name", aid),
                fields.get("role_type", "worker"),
                fields.get("depth", 0),
                fields.get("parent_id"),
            )
            view.__dict__.update(fields)
            vm.agents[aid] = view
        vm._pending_call = {aid: (tool, args) for aid, (tool, args) in pending.items()}
        vm._dirty_agents = set(vm.agents)
        return vm

    def rename(self, name: str) -> None:
        """Its name changed while it wasn't running (no event says so)."""
        self.info["name"] = name
        self._session_dirty = True

    def restarted(self) -> None:
        """The history just replayed came from an earlier process, which is
        gone: a pause doesn't survive a restart (it isn't saved), so don't
        show one -- the Resume button would have nothing to resume. Nor
        does a wait: task handles die with the process."""
        for view in self.agents.values():
            if view.paused or view.waiting_on or view.awaiting:
                view.paused = False
                view.waiting_on = []
                view.awaiting = False
                self._dirty_agents.add(view.id)

    def _view(self, event: Event) -> AgentView | None:
        return self.agents.get(event.agent_id)

    def _touch(self, view: AgentView, ts: float) -> None:
        view.last_activity = ts
        self._dirty_agents.add(view.id)

    def _activity(
        self, view: AgentView, kind: str, text: str, ts: float, **extra: Any
    ) -> None:
        entry = view.push_activity(kind, text, ts=ts, **extra)
        self._new_activity.append((view.id, entry))
        self._dirty_agents.add(view.id)

    def _log(self, event: Event, kind: str, text: str, level: str = "info") -> None:
        entry = {
            "ts": event.ts,
            "agent_id": event.agent_id,
            "agent_name": event.agent_name,
            "kind": kind,
            "text": text,
            "level": level,
        }
        self.log.append(entry)
        self._new_log.append(entry)

    def _chat(self, event: Event, kind: str, **fields: Any) -> None:
        self.chat_seq += 1
        entry = {"id": f"c{self.chat_seq}", "ts": event.ts, "kind": kind}
        entry.update(fields)
        self.chat.append(entry)
        self._new_chat.append(entry)

    def _is_root(self, view: AgentView | None) -> bool:
        return view is not None and (view.role_type == "ceo" or view.id == self.root_id)

    def _on_spawn(self, event: Event, data: dict[str, Any]) -> None:
        aid = event.agent_id
        if aid in self.agents:
            # Resume re-emits spawns (replay=True) for known agents; one that
            # isn't a replay (a rehire) still goes in the log.
            if not data.get("replay"):
                self._log(
                    event,
                    "spawn",
                    f"{self.agents[aid].name} joined as {data.get('role_type', '?')}",
                )
            return
        parent_id = data.get("parent_id")
        view = AgentView(
            agent_id=aid,
            name=event.agent_name,
            role_type=data.get("role_type", "?"),
            depth=int(data.get("depth", 0) or 0),
            parent_id=parent_id,
            ts=event.ts,
        )
        self.agents[aid] = view
        self._dirty_agents.add(aid)
        if parent_id and parent_id in self.agents:
            siblings = self.agents[parent_id].children_ids
            if aid not in siblings:
                siblings.append(aid)
                self._dirty_agents.add(parent_id)
        elif not parent_id:
            self.root_id = aid
        if not data.get("replay"):
            self._log(event, "spawn", f"{view.name} joined as {view.role_type}")

    def _on_state(self, event: Event, data: dict[str, Any]) -> None:
        view = self._view(event)
        if view is None:
            return
        view.status = data.get("status", view.status)
        if data.get("restored") and view.status == "blocked" and view.question:
            view.status = "asking"  # (it answered a message meanwhile)
        if view.status != "working" and (view.waiting_on or view.awaiting):
            view.waiting_on = []  # stopped (fired, interrupted...) mid-wait
            view.awaiting = False
        if (
            view.status == "working"
            and not data.get("restored")
            and not data.get("reply")
        ):
            # Working again: its blocker or question was answered. (Not a
            # reply run: a blocked agent answering a message stays blocked.)
            view.blocker_reason = view.blocker_needs = view.partial_progress = ""
            view.question = view.question_context = ""
            view.question_options = []
        if "task" in data:
            view.task = data["task"]
            if not data.get("restored"):  # (back to its task after a reply)
                self._activity(view, "task", trunc(data["task"], 200), event.ts)
        if view.status == "error" and data.get("error"):
            view.last_error = str(data["error"])
        self._touch(view, event.ts)

    def _on_narrate(self, event: Event, data: dict[str, Any]) -> None:
        view = self._view(event)
        text = data.get("text", "")
        # Empty narrations would reset last_activity and hide how long the
        # agent has really been quiet.
        if view is None or not text:
            return
        view.narration = text
        self._activity(view, "narrate", text, event.ts)
        self._touch(view, event.ts)

    def _on_tool_call(self, event: Event, data: dict[str, Any]) -> None:
        view = self._view(event)
        if view is None:
            return
        tool = data.get("tool", "")
        args = data.get("args", {}) or {}
        view.last_tool = tool
        view.last_tool_args = trim_for_activity(args)
        view.tool_calls += 1
        self.tool_calls_total += 1
        self._pending_call[view.id] = (tool, args)
        if tool == "check_status" and self._is_root(view):
            self._chat(event, "system", text=f"{view.name} is checking on the team")
        if tool in _AWAITING_TOOLS:
            view.awaiting = True
        if tool == "await_results":
            handles = args.get("task_handles") or []
            view.waiting_on = [
                self.handles[h]
                for h in handles
                if isinstance(h, str) and h in self.handles
            ]
        self._activity(view, "tool", tool, event.ts, tool_args=trim_for_activity(args))
        self._log(event, "tool_call", f"{view.name} → {tool}({short_args(args)})")
        self._touch(view, event.ts)
        self._session_dirty = True

    def _on_tool_result(self, event: Event, data: dict[str, Any]) -> None:
        view = self._view(event)
        if view is None:
            return
        tool = data.get("tool", "")
        result = str(data.get("result", ""))
        failed = result.lstrip().startswith(_FAILURE_PREFIXES)
        if tool == "await_results" and view.waiting_on:
            view.waiting_on = []
            self._dirty_agents.add(view.id)
        if tool in _AWAITING_TOOLS and view.awaiting:
            view.awaiting = False
            self._dirty_agents.add(view.id)
        self._activity(
            view, "result", trunc(result, 300), event.ts, tool=tool, failed=failed
        )
        pending = self._pending_call.pop(view.id, None)
        if pending is not None and pending[0] == tool and not failed:
            arg = _WRITE_TOOLS.get(tool)
            path = (pending[1] or {}).get(arg) if arg else None
            if isinstance(path, str) and path:
                writes = self.files.setdefault(
                    _norm_path(path, str(self.info.get("project_dir") or "")), []
                )
                writes.append(
                    {
                        "agent_id": view.id,
                        "agent_name": view.name,
                        "tool": tool,
                        "mode": (pending[1] or {}).get("mode", ""),
                        "ts": event.ts,
                    }
                )
                # Who wrote it most recently is what's shown; a file edited
                # thousands of times mustn't grow every Files response.
                if len(writes) > FILE_WRITES_CAP:
                    del writes[: len(writes) - FILE_WRITES_CAP]
                self._session_dirty = True

    def _on_llm_call(self, event: Event, data: dict[str, Any]) -> None:
        pt = int(data.get("prompt_tokens", 0) or 0)
        ct = int(data.get("completion_tokens", 0) or 0)
        cached = min(pt, int(data.get("cached_tokens", 0) or 0))
        self.llm_calls += 1
        self.prompt_tokens += pt
        self.cached_tokens += cached
        self.completion_tokens += ct
        self._session_dirty = True
        view = self._view(event)
        if view is None:
            return
        view.llm_calls += 1
        view.prompt_tokens += pt
        view.cached_tokens += cached
        view.completion_tokens += ct
        reasoning = data.get("reasoning") or ""
        if reasoning:
            self._activity(view, "thinking", trunc(reasoning, 400), event.ts)
        self._dirty_agents.add(view.id)

    def _on_hire(self, event: Event, data: dict[str, Any]) -> None:
        view = self._view(event)
        if view is None:
            return
        text = f"hired {data.get('child_name')} as {data.get('role_type')}"
        self._activity(view, "hire", text, event.ts)
        self._log(event, "hire", f"{view.name} {text}", "success")
        if self._is_root(view):
            self._chat(event, "system", text=f"{view.name} {text}")

    def _on_assign(self, event: Event, data: dict[str, Any]) -> None:
        view = self._view(event)
        if view is None:
            return
        task = data.get("task", "")
        if data.get("task_handle") and data.get("agent_id"):
            self.handles[data["task_handle"]] = data["agent_id"]
        self._activity(
            view,
            "assign",
            f"→ {data.get('agent_name')}: {trunc(task, 120)}",
            event.ts,
            target_id=data.get("agent_id"),
        )
        self._log(
            event,
            "assign",
            f"{view.name} assigned {data.get('agent_name')}: {trunc(task, 80)}",
        )

    def _on_review(self, event: Event, data: dict[str, Any]) -> None:
        view = self._view(event)
        if view is None:
            return
        accepted = bool(data.get("accepted"))
        verdict = "ACCEPTED" if accepted else "REJECTED"
        feedback = data.get("feedback", "")
        self._activity(view, "review", f"{verdict}: {trunc(feedback, 140)}", event.ts)
        self._log(
            event,
            "review",
            f"{view.name} review {verdict}: {trunc(feedback, 100)}",
            "success" if accepted else "warn",
        )

    def _on_deliverables(self, event: Event, data: dict[str, Any]) -> None:
        mine = self.deliverables.setdefault(event.agent_id, {})
        new = self._new_deliverables.setdefault(event.agent_id, {})
        for item in data.get("items") or []:
            before = mine.get(item["id"], {}).get("state")
            mine[item["id"]] = new[item["id"]] = item
            if item["state"] == "done" != before and not data.get("replay"):
                self._log(
                    event,
                    "deliverable",
                    f"{event.agent_name} accepted {trunc(item['title'], 100)} "
                    f"({data.get('done')} of {data.get('total')} done)",
                    "success",
                )

    def _on_fire(self, event: Event, data: dict[str, Any]) -> None:
        view = self._view(event)
        if view is None:
            return
        reason = data.get("reason", "")
        text = f"fired {data.get('agent_name')}: {trunc(reason, 120)}"
        self._activity(view, "fire", text, event.ts)
        self._log(event, "fire", f"{view.name} {text}", "error")

    def _on_rehire(self, event: Event, data: dict[str, Any]) -> None:
        view = self._view(event)
        if view is None:
            return
        # (The event is the manager's; who was rehired is in its data.)
        who = self.agents.get(data.get("agent_id") or "")
        name = data.get("agent_name") or (who.name if who else "an agent")
        self._activity(
            view,
            "rehire",
            f"rehired {name} with a new charter",
            event.ts,
            target_id=data.get("agent_id"),
        )
        if who is not None and who is not view:
            text = f"rehired by {view.name} with a new charter"
            self._activity(who, "rehire", text, event.ts)
        self._log(
            event, "rehire", f"{view.name} rehired {name} with a new charter", "warn"
        )

    def _on_complete(self, event: Event, data: dict[str, Any]) -> None:
        view = self._view(event)
        if view is None:
            return
        if data.get("reply"):
            # An answer to a message (a reply run): not its report -- the
            # deliverable's report stays, and so does its status.
            self._activity(
                view, "answered", trunc(data.get("report", ""), 200), event.ts
            )
            self._touch(view, event.ts)
            return
        view.report = data.get("report", "")
        view.status = "done"
        # (Blocked until a message helped it on: it never was "working" since.)
        view.blocker_reason = view.blocker_needs = view.partial_progress = ""
        self._activity(view, "complete", trunc(view.report, 200), event.ts)
        self._log(event, "complete", f"{view.name} completed", "success")
        self._touch(view, event.ts)

    def _on_follow_up_suggested(self, event: Event, data: dict[str, Any]) -> None:
        view = self._view(event)
        if view is None:
            return
        entry = {
            "what": data.get("what", ""),
            "rationale": data.get("rationale", ""),
            "who": data.get("who", ""),
        }
        view.follow_ups.append(entry)
        self._activity(view, "follow_up", f"↑ {trunc(entry['what'], 140)}", event.ts)
        self._log(
            event, "follow_up", f"{view.name} suggested: {trunc(entry['what'], 80)}"
        )
        self._touch(view, event.ts)

    def _on_blocked(self, event: Event, data: dict[str, Any]) -> None:
        view = self._view(event)
        if view is None:
            return
        view.blocker_reason = data.get("reason", "")
        view.blocker_needs = data.get("needs", "")
        view.status = "blocked"
        if data.get("replay"):
            # A resume says again who's blocked: what's known stays (the
            # partial progress the real event had; the activity entry --
            # added again on every resume).
            self._touch(view, event.ts)
            return
        view.partial_progress = data.get("partial_progress", "")
        self._activity(
            view,
            "blocked",
            f"reason: {trunc(view.blocker_reason, 100)} "
            f"(needs: {trunc(view.blocker_needs, 60)})",
            event.ts,
        )
        if not data.get("replay"):
            self._log(
                event,
                "blocked",
                f"{view.name} BLOCKED: {trunc(view.blocker_reason, 70)}",
                "warn",
            )
            if self._is_root(view):
                self._chat(
                    event, "blocker", text=view.blocker_reason, needs=view.blocker_needs
                )
        self._touch(view, event.ts)

    def _on_question(self, event: Event, data: dict[str, Any]) -> None:
        view = self._view(event)
        if view is None:
            return
        view.question = data.get("question", "")
        view.question_options = list(data.get("options", []) or [])
        view.question_context = data.get("context", "")
        view.status = "asking"
        if self._is_root(view):
            self._chat(
                event,
                "question",
                text=view.question,
                options=list(view.question_options),
                context=view.question_context,
            )
        self._activity(view, "question", trunc(view.question, 200), event.ts)
        self._log(
            event, "question", f"{view.name} asks: {trunc(view.question, 90)}", "warn"
        )
        self._touch(view, event.ts)

    def _on_error(self, event: Event, data: dict[str, Any]) -> None:
        view = self._view(event)
        if view is None:
            return
        message = data.get("message", "")
        view.errors += 1
        view.last_error = message
        self._activity(view, "error", trunc(message, 200), event.ts)
        self._log(
            event, "error", f"error in {view.name}: {trunc(message, 100)}", "error"
        )
        self._dirty_agents.add(view.id)

    def _on_compaction_start(self, event: Event, data: dict[str, Any]) -> None:
        view = self._view(event)
        if view is None:
            return
        before = data.get("before_messages", 0)
        tokens = data.get("before_tokens", 0)
        if data.get("mode") == "self":
            when = " before its new task" if data.get("between_tasks") else ""
            doing = f"summarising its own context{when}: {before} messages"
        else:
            doing = f"archivist compacting {before} messages"
        self._activity(view, "compaction", f"{doing} (~{tokens:,} tokens)", event.ts)
        self._log(event, "compaction", f"{view.name}: {doing}")

    def _on_compaction_end(self, event: Event, data: dict[str, Any]) -> None:
        view = self._view(event)
        if view is None:
            return
        duration_ms = float(data.get("duration_ms", 0) or 0)
        view.compaction_duration_ms += duration_ms
        secs = duration_ms / 1000.0
        if data.get("success"):
            before = int(data.get("before_messages", 0) or 0)
            after = int(data.get("after_messages", 0) or 0)
            before_tok = int(data.get("before_tokens", 0) or 0)
            after_tok = int(data.get("after_tokens", 0) or 0)
            view.compaction_count += 1
            view.compaction_messages_compacted += max(0, before - after)
            view.compaction_tokens_saved += max(0, before_tok - after_tok)
            who = {
                "self": "compacted itself",
                # (No summary: after an overflow, big results went to files.)
                "spill": "moved big results out of its context",
            }.get(str(data.get("by")), "archivist compacted")
            text = (
                f"{who}: {before}→{after} messages "
                f"({before_tok:,}→{after_tok:,} tokens, {secs:.1f}s)"
            )
            self._log(event, "compaction", f"{view.name}: {text}", "success")
        else:
            reason = str(data.get("reason") or data.get("error") or "no detail")
            if reason.startswith("transient:"):
                view.compaction_failed += 1
            else:
                view.compaction_skipped += 1
            text = f"compaction skipped ({secs:.1f}s): {trunc(reason, 100)}"
            self._log(event, "compaction", f"{view.name}: {text}", "warn")
        self._activity(view, "compaction", text, event.ts)

    def _on_user_message(self, event: Event, data: dict[str, Any]) -> None:
        view = self._view(event)
        if view is None:
            return
        text = data.get("text", "")
        if data.get("delivered"):
            view.inbox_pending = 0
            self._activity(view, "user_message", f"you: {trunc(text, 300)}", event.ts)
        else:
            view.inbox_pending += 1
            if data.get("notice"):  # the harness, on the user's behalf
                self._chat(
                    event, "system", text=f"Told {view.name}: {trunc(text, 300)}"
                )
            elif self._is_root(view):
                self._chat(event, "user", text=text)
            else:
                self._chat(event, "user", text=text, to_id=view.id, to_name=view.name)
            self._log(
                event,
                "user_message",
                f"you → {view.name}: {trunc(text, 100)}",
                "user",
            )
        self._dirty_agents.add(view.id)

    def _on_control(self, event: Event, data: dict[str, Any]) -> None:
        view = self._view(event)
        if view is None:
            return
        action = data.get("action", "")
        if action == "pause":
            view.paused = True
            self._activity(view, "control", "paused by you", event.ts)
            self._log(event, "control", f"you paused {view.name}", "user")
        elif action == "resume":
            view.paused = False
            self._activity(view, "control", "resumed by you", event.ts)
            self._log(event, "control", f"you resumed {view.name}", "user")
        elif action == "fire":
            reason = data.get("reason", "")
            self._activity(
                view, "control", f"fired by you: {trunc(reason, 120)}", event.ts
            )
            self._log(
                event, "control", f"you fired {view.name}: {trunc(reason, 80)}", "user"
            )
        self._dirty_agents.add(view.id)

    def _on_session(self, event: Event, data: dict[str, Any]) -> None:
        if "notice" in data and "phase" not in data:
            level = "warn" if data.get("level") == "warn" else "session"
            self._log(event, "notice", str(data.get("notice", "")), level)
            self._chat(event, "system", text=str(data.get("notice", "")), level=level)
            return
        if data.get("name") and "phase" not in data:
            self.info["name"] = data["name"]
            who = "you" if data.get("named_by") == "user" else "the CEO"
            text = f"{who} named the session “{data['name']}”"
            self._log(event, "session", text, "session")
            self._session_dirty = True
            return
        phase = data.get("phase")
        if phase:
            self.phase = phase
        self.phase_detail = {k: v for k, v in data.items() if k != "phase"}
        for key in ("session_id", "task", "project_dir", "started_at"):
            if data.get(key):
                self.info[key] = data[key]
        if phase:
            self._log(event, "session", f"session {phase}", "session")
            if phase == "ended":
                outcome = data.get("outcome") or "ended"
                self._chat(event, "system", text=f"Session ended ({outcome}).")
            elif phase == "interrupted":
                self._chat(event, "system", text="Session stopped; resume it any time.")
        self._session_dirty = True

    def _on_prompt(self, event: Event, data: dict[str, Any]) -> None:
        if data.get("action") == "open":
            self.prompt = data.get("prompt")
        elif data.get("action") == "close":
            closing = (data.get("prompt") or {}).get("id")
            if self.prompt is not None and (
                closing is None or closing == self.prompt.get("id")
            ):
                self.prompt = None
        self._session_dirty = True

    def _on_narrator(self, event: Event, data: dict[str, Any]) -> None:
        self.narrator_voices = [str(v) for v in data.get("voices") or []]
        self.narrator_on = bool(data.get("on", True))  # (older logs: only on)
        self._session_dirty = True

    def _on_story(self, event: Event, data: dict[str, Any]) -> None:
        entry: dict[str, Any] = {"ts": event.ts, "text": data.get("text", "")}
        if isinstance(data.get("lines"), list):
            # Who said it, and the cast (narrator, co-host: the browser colors
            # a duo's voices by their role). Older entries have text only.
            entry["lines"] = data["lines"]
            entry["voices"] = list(data.get("voices") or [])
        self.story.append(entry)
        self.story = self.story[-STORY_CAP:]
        self._session_dirty = True
        self._story_dirty = True

    def _on_report(self, event: Event, data: dict[str, Any]) -> None:
        from taskgenie.artifacts import (
            REPORT_HTML_VERSION,
            render_report,
            report_excerpt,
        )
        from taskgenie.event_logger import TRUNCATED_MARK

        text = str(data.get("report") or "")
        # The runner renders it (in a thread: on this loop a long report
        # stalled every session's view). An older log's HTML -- written when
        # agents' code could reach the log -- is made again here instead.
        if data.get("html_v") == REPORT_HTML_VERSION and not any(
            TRUNCATED_MARK in str(data.get(k) or "")
            for k in ("report_html", "excerpt_html")
        ):
            report_html = str(data.get("report_html") or "")
            excerpt_html = str(data.get("excerpt_html") or "")
        else:
            report_html, excerpt_html = render_report(text)
        self.report = {**data, "report_html": report_html}
        self._session_dirty = True
        self._report_dirty = True
        excerpt = report_excerpt(text)
        self._chat(
            event,
            "report",
            text=excerpt,
            html=excerpt_html,
            full=len(excerpt) < len(text),
            release=bool(data.get("release")),
        )

    def _on_chat(self, event: Event, data: dict[str, Any]) -> None:
        text = data.get("text")
        if data.get("role") in ("ceo", "agent"):
            # ("agent": one the user wrote to while it was idle, answering.)
            view = self._view(event)
            who = {} if data["role"] == "ceo" else {"name": event.agent_name}
            self._chat(
                event, "ceo", text=str(text or ""), agent_id=event.agent_id, **who
            )
            if view is not None:
                self._activity(view, "chat", f"to you: {trunc(text, 300)}", event.ts)
                self._log(
                    event, "chat", f"{view.name} → you: {trunc(text, 100)}", "success"
                )
        elif text is None:
            self._chat(event, "system", text="You ended it here.")
        else:
            self._chat(
                event, "user", text=str(text), prompt_kind=data.get("prompt_kind")
            )

    def _on_mail(self, event: Event, data: dict[str, Any]) -> None:
        sender = self._view(event)
        recipient = self.agents.get(data.get("to_id") or "")
        text = str(data.get("text") or "")
        reply = bool(data.get("reply"))
        to_name = data.get("to_name") or (recipient.name if recipient else "?")
        if sender is not None:
            self._activity(
                sender,
                "mail",
                f"→ {to_name}: {trunc(text, 300)}",
                event.ts,
                target_id=data.get("to_id"),
            )
        if recipient is not None:
            recipient.inbox_pending += 1
            self._activity(
                recipient,
                "mail",
                f"← {event.agent_name}: {trunc(text, 300)}",
                event.ts,
                target_id=event.agent_id,
            )
        self._log(event, "mail", f"{event.agent_name} → {to_name}: {trunc(text, 100)}")
        if self._is_root(sender) or self._is_root(recipient):
            self._chat(
                event,
                "mail",
                text=trunc(text, 800),
                from_id=event.agent_id,
                from_name=event.agent_name,
                to_id=data.get("to_id"),
                to_name=to_name,
                reply=reply,
            )

    def _on_mail_read(self, event: Event, data: dict[str, Any]) -> None:
        view = self._view(event)
        if view is not None:
            view.inbox_pending = 0
            self._dirty_agents.add(view.id)

    # -- reading ------------------------------------------------------------

    def counters(self) -> dict[str, Any]:
        statuses: dict[str, int] = {}
        for view in self.agents.values():
            statuses[view.status] = statuses.get(view.status, 0) + 1
        return {
            "agents": len(self.agents),
            "statuses": statuses,
            "llm_calls": self.llm_calls,
            "prompt_tokens": self.prompt_tokens,
            "cached_tokens": self.cached_tokens,
            "completion_tokens": self.completion_tokens,
            "tool_calls": self.tool_calls_total,
            "start_time": self.start_time,
            "last_event_ts": self.last_event_ts,
            "active_seconds": round(self.active_seconds, 1),
        }

    def session_json(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "info": dict(self.info),
            "phase": self.phase,
            "phase_detail": dict(self.phase_detail),
            "root_id": self.root_id,
            "counters": self.counters(),
            "prompt": self.prompt,
            "report": self.report,
            "story": list(self.story),
            "narrator_voices": list(self.narrator_voices),
            "narrator_on": self.narrator_on,
        }

    def snapshot(self, log_tail: int = 300) -> dict[str, Any]:
        out = self.session_json()
        out["agents"] = {aid: v.summary() for aid, v in self.agents.items()}
        out["log"] = list(self.log)[-log_tail:]
        out["chat"] = list(self.chat)
        out["deliverables"] = {
            aid: list(items.values()) for aid, items in self.deliverables.items()
        }
        return out

    def agent_detail(self, agent_id: str) -> dict[str, Any] | None:
        view = self.agents.get(agent_id)
        return view.detail() if view is not None else None

    def file_attribution(self) -> dict[str, list[dict[str, Any]]]:
        return {path: list(entries) for path, entries in self.files.items()}

    def take_changes(self) -> dict[str, Any] | None:
        """Everything that changed since the last call, or None."""
        if not (
            self._dirty_agents
            or self._new_log
            or self._new_activity
            or self._new_chat
            or self._new_deliverables
            or self._session_dirty
        ):
            return None
        out: dict[str, Any] = {
            "agents": [
                self.agents[aid].summary()
                for aid in self._dirty_agents
                if aid in self.agents
            ],
            "log": self._new_log,
            "activity": self._new_activity,
            "chat": self._new_chat,
            "deliverables": {
                aid: list(items.values())
                for aid, items in self._new_deliverables.items()
            },
        }
        if self._session_dirty or self._dirty_agents:
            session = self.session_json()
            if not self._report_dirty:
                del session["report"]
            if not self._story_dirty:
                del session["story"]
            out["session"] = session
            self._report_dirty = self._story_dirty = False
        self._dirty_agents = set()
        self._new_log = []
        self._new_activity = []
        self._new_chat = []
        self._new_deliverables = {}
        self._session_dirty = False
        return out


def _norm_path(path: str, project_dir: str = "") -> str:
    """`./src//game.py`, `src\\game.py` and `<project_dir>/src/game.py` ->
    `src/game.py`: a file's path in the workspace, however an agent wrote it."""
    path = posixpath.normpath(path.replace("\\", "/"))
    root = posixpath.normpath(project_dir.replace("\\", "/")) if project_dir else ""
    return path.removeprefix(f"{root}/") if root else path
