"""Deterministic stats over a session's event log.

Used to render the post-run summary panel — a meta-debugging view that
complements the CEO's qualitative `Process retrospective` section in the
final report.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field, fields
from datetime import datetime
from pathlib import Path
from typing import Any

from taskgenie.event_logger import iter_events
from taskgenie.utils import fmt_count, fmt_duration

# The longest pause between events counted as running (the web UI's
# viewmodel.IDLE_GAP_SECONDS).
_IDLE_GAP_SECONDS = 300.0


@dataclass
class AgentSummary:
    name: str
    role_type: str
    turns: int = 0  # number of assistant messages = narrate events
    llm_calls: int = 0  # actual LLM round-trips this agent made
    prompt_tokens: int = 0
    # Of prompt_tokens, how many the server read from its cache (when it
    # says: OpenAI-style `cached_tokens`, llama.cpp's `cache_n`).
    cached_tokens: int = 0
    completion_tokens: int = 0
    tool_calls: Counter[str] = field(default_factory=Counter)
    status: str = "?"
    blocker: dict[str, str] | None = None
    follow_ups_raised: int = 0
    # Time generating vs. waiting in TaskGenie's model queue.
    model_seconds: float = 0.0
    queued_seconds: float = 0.0


@dataclass
class RunStats:
    agents: dict[str, AgentSummary]
    hires: int
    fires: int
    rehires: int
    blockers_total: int
    blockers_escalated_to_user: int  # CEO blockers
    blockers_resolved_internally: int  # blockers that didn't propagate further
    reviews_accepted: int
    reviews_rejected: int
    tool_call_total: int
    llm_calls_total: int
    prompt_tokens_total: int
    completion_tokens_total: int
    questions_asked: int  # CEO -> user mid-task questions
    follow_ups_total: int
    duration_seconds: float | None
    started_at: str | None
    ended_at: str | None
    estimated_cost: float = 0.0  # Estimated cost in dollars
    model_seconds_total: float = 0.0
    queued_seconds_total: float = 0.0
    cached_tokens_total: int = 0
    # Story Mode's calls (also in the totals above): how the server does
    # with long, cached conversations growing a little each turn.
    narrator_calls: int = 0
    narrator_prompt_tokens: int = 0
    narrator_cached_tokens: int = 0
    narrator_completion_tokens: int = 0
    narrator_model_seconds: float = 0.0
    narrator_deepest_prompt: int = 0
    narrator_condenses: int = 0


def to_dict(stats: RunStats) -> dict[str, Any]:
    """RunStats as a JSON-safe dict.

    Not `dataclasses.asdict`: it rebuilds Counter fields by passing
    (key, value) pairs to Counter(), which *counts the pairs* --
    {"write_workspace": 2} came out as {("write_workspace", 2): 1}, whose
    tuple keys made json.dumps (and `taskgenie --json`) crash.
    """
    out: dict[str, Any] = {f.name: getattr(stats, f.name) for f in fields(stats)}
    out["agents"] = {
        aid: {
            **{f.name: getattr(agent, f.name) for f in fields(agent)},
            "tool_calls": dict(agent.tool_calls),
            "blocker": dict(agent.blocker) if agent.blocker else None,
        }
        for aid, agent in stats.agents.items()
    }
    return out


def _parse_ts(ts: Any) -> datetime | None:
    if isinstance(ts, (int, float)):
        try:
            return datetime.fromtimestamp(ts)
        except (OverflowError, ValueError):
            return None
    if isinstance(ts, str):
        try:
            return datetime.fromisoformat(ts)
        except ValueError:
            return None
    return None


def compute(events_path: Path, ceo_id: str | None = None) -> RunStats:
    # Streamed: a long session's log can be hundreds of MB.
    acc = StatsAccumulator(ceo_id)
    for _end, row in iter_events(events_path):
        acc.feed(row)
    return acc.result()


def _call_seconds(data: dict[str, Any]) -> tuple[float, float]:
    """An `llm_call`'s time in line for a slot, and the server's own time on
    the reply. (Not all the rest: a call that waited out the server's restart
    counted that too, and the model looked slower than it is. Logs from
    before `answer_ms` have no better.)"""
    queued = float(data.get("queued_ms") or 0.0)
    answer = data.get("answer_ms")
    if answer is None:
        answer = max(0.0, float(data.get("duration_ms") or 0.0) - queued)
    return queued / 1000.0, float(answer) / 1000.0


class StatsAccumulator:
    """The stats of an event log, fed one row at a time: a running session's
    stats are kept up to date by feeding only the rows added since
    (`feed_from`), not by reading a log of hundreds of MB again."""

    def __init__(self, ceo_id: str | None = None) -> None:
        self.ceo_id = ceo_id
        self.offset = 0  # how far into the log it has read
        self.agents: dict[str, AgentSummary] = {}
        self.hires = self.fires = self.rehires = 0
        self.blockers_total = self.blockers_escalated_to_user = 0
        self.reviews_accepted = self.reviews_rejected = 0
        self.tool_call_total = 0
        self.llm_calls_total = 0
        self.prompt_tokens_total = 0
        self.cached_tokens_total = 0
        self.completion_tokens_total = 0
        self.questions_asked = 0
        self.follow_ups_total = 0
        self.first_ts: datetime | None = None
        self.last_ts: datetime | None = None
        self.phase = ""
        # Time the session was running: the gaps between its events, but not
        # one longer than an idle stretch (a resume the next day isn't a day
        # of work) -- as the web UI counts it.
        self.active_seconds = 0.0
        self.model_seconds_total = 0.0
        self.queued_seconds_total = 0.0
        self.narrator: dict[str, float] = dict.fromkeys(
            (
                "calls",
                "prompt",
                "cached",
                "completion",
                "seconds",
                "deepest",
                "condenses",
            ),
            0,
        )

    def feed_from(self, events_path: Path) -> StatsAccumulator:
        """Feed the rows added to the log since the last call."""
        for end, row in iter_events(events_path, self.offset):
            self.feed(row)
            self.offset = end
        return self

    def _narrator_call(self, data: dict[str, Any]) -> None:
        """A Story Mode call: in the session's totals, and its own."""
        pt = int(data.get("prompt_tokens", 0) or 0)
        cached = min(pt, int(data.get("cached_tokens", 0) or 0))
        ct = int(data.get("completion_tokens", 0) or 0)
        queued, generating = _call_seconds(data)
        self.llm_calls_total += 1
        self.prompt_tokens_total += pt
        self.cached_tokens_total += cached
        self.completion_tokens_total += ct
        self.model_seconds_total += generating
        self.queued_seconds_total += queued
        n = self.narrator
        n["calls"] += 1
        n["prompt"] += pt
        n["cached"] += cached
        n["completion"] += ct
        n["seconds"] += generating
        n["deepest"] = max(n["deepest"], pt)
        n["condenses"] += 1 if data.get("condensed") else 0

    def feed(self, ev: dict[str, Any]) -> None:
        kind = ev.get("kind")
        aid = ev.get("agent_id")
        data = ev.get("data") or {}
        ts = _parse_ts(ev.get("ts"))
        if ts:
            if self.first_ts is None or ts < self.first_ts:
                self.first_ts = ts
            if self.last_ts is not None and ts > self.last_ts:
                gap = (ts - self.last_ts).total_seconds()
                if gap <= _IDLE_GAP_SECONDS:
                    self.active_seconds += gap
                elif self.phase == "running":  # one long step: so much of it
                    self.active_seconds += _IDLE_GAP_SECONDS
            if self.last_ts is None or ts > self.last_ts:
                self.last_ts = ts
        if kind == "session" and data.get("phase"):
            self.phase = data["phase"]

        # bulk_load re-emits spawn/state/blocked events tagged with
        # `replay=True` on resume so live views can rebuild their tree.
        # Persistent counters must NOT see them as fresh events --
        # otherwise blockers_total/escalated_to_user double-count on
        # every resume, and the per-agent AgentSummary would have been
        # re-initialised (the first-spawn-wins guard below handles spawn
        # specifically but `blocked` had its own counter to mis-bump).
        if data.get("replay"):
            # They rebuild who's there and where they stand (a worker
            # resumed as interrupted; an agent whose only spawn row is a
            # replay); only the counting is skipped.
            if kind == "spawn" and aid and aid not in self.agents:
                self.agents[aid] = AgentSummary(
                    name=ev.get("agent_name") or aid,
                    role_type=data.get("role_type", "?"),
                )
            elif kind == "state" and aid in self.agents and data.get("status"):
                self.agents[aid].status = data["status"]
            return

        if kind == "spawn" and aid:
            # Even with the `replay` filter above catching round-3 sessions,
            # keep this first-spawn-wins guard for older event logs that
            # don't tag replays.
            if aid not in self.agents:
                self.agents[aid] = AgentSummary(
                    name=ev.get("agent_name") or aid,
                    role_type=data.get("role_type", "?"),
                )
            return

        if kind == "llm_call" and aid == "narrator":
            self._narrator_call(data)
            return

        agent = self.agents.get(aid) if aid else None
        if not agent:
            return

        if kind == "state":
            status = data.get("status")
            if status:
                agent.status = status
        elif kind == "narrate":
            agent.turns += 1
        elif kind == "tool_call":
            tool = data.get("tool", "?")
            agent.tool_calls[tool] += 1
            self.tool_call_total += 1
        elif kind == "llm_call":
            agent.llm_calls += 1
            self.llm_calls_total += 1
            pt = int(data.get("prompt_tokens", 0) or 0)
            cached = min(pt, int(data.get("cached_tokens", 0) or 0))
            ct = int(data.get("completion_tokens", 0) or 0)
            agent.prompt_tokens += pt
            agent.cached_tokens += cached
            agent.completion_tokens += ct
            self.prompt_tokens_total += pt
            self.cached_tokens_total += cached
            self.completion_tokens_total += ct
            queued, generating = _call_seconds(data)
            agent.queued_seconds += queued
            agent.model_seconds += generating
            self.queued_seconds_total += queued
            self.model_seconds_total += generating
        elif kind == "follow_up_suggested":
            agent.follow_ups_raised += 1
            self.follow_ups_total += 1
        elif kind == "question":
            # The CEO is the only role with ask_user, but counting per-agent
            # falls out for free in case that ever changes.
            self.questions_asked += 1
        elif kind == "hire":
            self.hires += 1
        elif kind == "fire":
            self.fires += 1
        elif kind == "rehire":
            self.rehires += 1
        elif kind == "review":
            if data.get("accepted"):
                self.reviews_accepted += 1
            else:
                self.reviews_rejected += 1
        elif kind == "blocked":
            self.blockers_total += 1
            agent.blocker = {
                "reason": data.get("reason", ""),
                "needs": data.get("needs", ""),
            }
            if self.ceo_id and aid == self.ceo_id:
                self.blockers_escalated_to_user += 1

    def result(self) -> RunStats:
        """The stats so far (a snapshot: feeding more doesn't change it)."""
        from taskgenie.config import CONFIG

        first, last = self.first_ts, self.last_ts
        duration = self.active_seconds if first and last else None
        # Tokens the server read from its cache aren't spent again.
        billed = (
            self.prompt_tokens_total
            - self.cached_tokens_total
            + self.completion_tokens_total
        )
        estimated_cost = 0.0
        if CONFIG.token_cost_per_million > 0:
            estimated_cost = (billed / 1_000_000) * CONFIG.token_cost_per_million
        agents = {
            aid: AgentSummary(
                **{
                    f.name: getattr(a, f.name)
                    for f in fields(a)
                    if f.name not in ("tool_calls", "blocker")
                },
                tool_calls=Counter(a.tool_calls),
                blocker=dict(a.blocker) if a.blocker else None,
            )
            for aid, a in self.agents.items()
        }
        return RunStats(
            agents=agents,
            hires=self.hires,
            fires=self.fires,
            rehires=self.rehires,
            blockers_total=self.blockers_total,
            blockers_escalated_to_user=self.blockers_escalated_to_user,
            blockers_resolved_internally=max(
                0, self.blockers_total - self.blockers_escalated_to_user
            ),
            reviews_accepted=self.reviews_accepted,
            reviews_rejected=self.reviews_rejected,
            tool_call_total=self.tool_call_total,
            llm_calls_total=self.llm_calls_total,
            prompt_tokens_total=self.prompt_tokens_total,
            completion_tokens_total=self.completion_tokens_total,
            questions_asked=self.questions_asked,
            follow_ups_total=self.follow_ups_total,
            duration_seconds=duration,
            started_at=first.isoformat(timespec="seconds") if first else None,
            ended_at=last.isoformat(timespec="seconds") if last else None,
            estimated_cost=estimated_cost,
            model_seconds_total=self.model_seconds_total,
            queued_seconds_total=self.queued_seconds_total,
            cached_tokens_total=self.cached_tokens_total,
            narrator_calls=int(self.narrator["calls"]),
            narrator_prompt_tokens=int(self.narrator["prompt"]),
            narrator_cached_tokens=int(self.narrator["cached"]),
            narrator_completion_tokens=int(self.narrator["completion"]),
            narrator_model_seconds=float(self.narrator["seconds"]),
            narrator_deepest_prompt=int(self.narrator["deepest"]),
            narrator_condenses=int(self.narrator["condenses"]),
        )


def render_panel(stats: RunStats):
    """Build a Rich renderable summarising the run."""
    from rich.console import Group
    from rich.panel import Panel
    from rich.table import Table
    from rich.text import Text

    from taskgenie.terminal import clean

    role_counts: Counter[str] = Counter(a.role_type for a in stats.agents.values())
    role_summary = ", ".join(f"{n} {r}" for r, n in sorted(role_counts.items()))

    overview = Table.grid(padding=(0, 2))
    overview.add_column(style="dim")
    overview.add_column()
    overview.add_row(
        "Agents", f"{len(stats.agents)} total — {role_summary or '(none)'}"
    )
    overview.add_row(
        "Hires / fires / rehires", f"{stats.hires} / {stats.fires} / {stats.rehires}"
    )
    overview.add_row(
        "Blockers",
        f"{stats.blockers_total} total "
        f"({stats.blockers_resolved_internally} resolved by managers, "
        f"{stats.blockers_escalated_to_user} escalated to user)",
    )
    overview.add_row(
        "Reviews",
        f"{stats.reviews_accepted} accepted, {stats.reviews_rejected} rejected",
    )
    overview.add_row(
        "User questions",
        f"{stats.questions_asked} asked",
    )
    overview.add_row(
        "Follow-ups raised",
        f"{stats.follow_ups_total} total",
    )
    overview.add_row("Tool calls", str(stats.tool_call_total))
    overview.add_row(
        "LLM calls",
        f"{stats.llm_calls_total} calls — "
        f"{fmt_count(stats.prompt_tokens_total)} prompt / "
        f"{fmt_count(stats.completion_tokens_total)} completion tokens",
    )
    if stats.cached_tokens_total and stats.prompt_tokens_total:
        share = stats.cached_tokens_total / stats.prompt_tokens_total
        overview.add_row(
            "Prompt cache",
            f"{share:.0%} of prompt tokens read from the server's cache "
            f"({fmt_count(stats.cached_tokens_total)})",
        )
    if stats.estimated_cost > 0:
        overview.add_row("Estimated cost", f"${stats.estimated_cost:.4f}")
    if stats.duration_seconds is not None:
        overview.add_row("Wall time", fmt_duration(stats.duration_seconds))

    per_agent = Table(show_header=True, header_style="bold", expand=False)
    per_agent.add_column("agent", style="cyan")
    per_agent.add_column("role")
    per_agent.add_column("status")
    per_agent.add_column("turns", justify="right")
    per_agent.add_column("LLM", justify="right")
    per_agent.add_column("tok ↑/↓", justify="right")
    per_agent.add_column("top tools", overflow="fold")
    per_agent.add_column("blocker", overflow="fold")
    status_style = {
        "done": "green",
        "blocked": "yellow",
        "working": "yellow",
        "fired": "red strike",
        "error": "red",
        "exhausted": "magenta",
        "interrupted": "dark_orange",
    }
    for agent in sorted(stats.agents.values(), key=lambda a: (a.role_type, a.name)):
        style = status_style.get(agent.status, "white")
        top_tools = (
            ", ".join(
                f"{tool}×{count}" for tool, count in agent.tool_calls.most_common(4)
            )
            or "—"
        )
        blocker_text = ""
        if agent.blocker:
            blocker_text = f"{agent.blocker.get('needs', '')[:60]}".strip()
        # Names, tool names and blocker text come from the model: plain
        # Text, never parsed as Rich markup ("needs [/data/in.csv]").
        per_agent.add_row(
            Text(clean(agent.name)),
            agent.role_type,
            Text(agent.status, style=style),
            str(agent.turns),
            str(agent.llm_calls),
            f"{fmt_count(agent.prompt_tokens)}/{fmt_count(agent.completion_tokens)}",
            Text(clean(top_tools)),
            Text(clean(blocker_text or "—")),
        )

    return Panel(
        Group(overview, per_agent),
        title="Run summary",
        border_style="cyan",
    )
