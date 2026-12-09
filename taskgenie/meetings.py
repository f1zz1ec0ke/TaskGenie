"""Meetings between leads.

A lead asks for a meeting with other leads on an agenda (`call_meeting`);
the CEO approves or declines every one (`decide_meeting`). An approved
meeting runs in rounds. Each round, every attendee gets the agenda and the
transcript so far and says its piece. A busy attendee gets its turn as mail
(which wakes it out of a long wait) and answers with `speak` before going on
with its work. An idle one is started on a short run whose report is its
statement. Everyone in a round speaks at once: turn by turn, a meeting of
leads each mid-way through long replies took most of an hour. A round where
everyone passes ends it early. Then the chair writes the minutes (decisions
with owners, action items, open questions): saved to the workspace under
`meetings/` and sent to every attendee and to the CEO.

Meetings live in memory (`Org.meetings`). One cut off by a stop isn't
resumed: what was said is in its attendees' histories.
"""

from __future__ import annotations

import asyncio
import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from taskgenie.agent import Agent
    from taskgenie.org import Org

# Attendees, the chair included.
MAX_ATTENDEES = 6
MAX_ROUNDS = 3
# How long an attendee has for its turn (time the session is paused doesn't
# count): a lead mid-way through a long reply reads its mail after it.
TURN_SECONDS = 900.0
# A statement as the transcript keeps it (every attendee is sent it whole).
STATEMENT_CHARS = 2500
_PASS = re.compile(
    r"\W*(pass|nothing (further |more )?to add|no further comments?)\W*", re.IGNORECASE
)


@dataclass(eq=False)
class Meeting:
    id: str
    chair: Agent
    attendees: list[Agent]  # the chair first
    agenda: str
    rounds: int
    # requested -> declined | running -> closed (or cancelled: a stop).
    state: str = "requested"
    # (round, speaker, what they said), in the order they were invited.
    transcript: list[tuple[int, str, str]] = field(default_factory=list)
    # Agent id -> the answer its open turn waits for (`speak`, or its run's
    # report): a statement, or the chair's minutes.
    turns: dict[str, asyncio.Future[str]] = field(default_factory=dict)
    stage: str = ""  # "round 2" / "minutes", while running
    task: asyncio.Task[None] | None = None
    path: str = ""  # the minutes, in the workspace

    def names(self) -> str:
        return ", ".join(a.name for a in self.attendees)


# -- the tools ---------------------------------------------------------------


def directory(agent: Agent, query: str = "") -> str:
    """Every lead (manager) in the company: name, id, what it owns, whom it
    reports to, its status. Optionally only those matching `query`."""
    needle = query.strip().lower()
    rows = []
    for a in list(agent.org.agents.values()):
        if a.role_type != "manager" or a.status == "fired" or a is agent:
            continue
        owns = charter_line(a)
        if needle and needle not in f"{a.name} {owns}".lower():
            continue
        boss = a.parent.name if a.parent is not None else "-"
        rows.append(f"- {a.name} (id {a.id}): {owns} -- reports to {boss}; {a.status}")
    if not rows:
        return "No other leads" + (f" match {query!r}." if needle else " yet.")
    return (
        f"{len(rows)} lead(s). `message` any of them directly; for a decision that "
        "needs several together, `call_meeting`. (The CEO is reached through your "
        "own chain.)\n" + "\n".join(rows)
    )


def call(chair: Agent, attendees: list[str], agenda: str, rounds: int = 2) -> str:
    """`call_meeting`: ask for a meeting (the CEO's own starts at once)."""
    if chair.role_type == "worker":
        return "[error] meetings are between leads: ask your manager"
    agenda = str(agenda or "").strip()
    if not agenda:
        return "[error] give the meeting an agenda: what it must decide"
    others: list[Agent] = []
    for key in attendees or []:
        target = chair._resolve_recipient(str(key))
        if isinstance(target, str):
            return f"[error] {key}: {target}"
        if target.role_type == "worker":
            return (
                f"[error] {target.name} is a worker: meetings are between leads -- "
                "bring your team's input yourself"
            )
        if target not in others:
            others.append(target)
    if not others:
        return "[error] invite at least one other lead (`directory` lists them)"
    if len(others) + 1 > MAX_ATTENDEES:
        return f"[error] at most {MAX_ATTENDEES} attendees, you included: split it up"
    rounds = max(1, min(int(rounds or 2), MAX_ROUNDS))
    org = chair.org
    meeting = Meeting(
        f"meet-{next(org.meeting_seq)}", chair, [chair, *others], agenda, rounds
    )
    org.meetings[meeting.id] = meeting
    _emit(meeting, "requested")
    ceo = _ceo(org)
    if chair.role_type == "ceo" or ceo is None:
        _start(meeting)
        return (
            f"Meeting {meeting.id} starts now ({meeting.names()}; up to {rounds} "
            "round(s)). Your turn comes as mail like everyone's: answer with `speak`. "
            "You'll write the minutes at the end."
        )
    ceo.receive_mail(
        f"MEETING REQUEST {meeting.id} from {chair.name}: {agenda}\n"
        f"Attendees: {meeting.names()}. Up to {rounds} round(s).\n"
        "Approve or decline it with `decide_meeting` (decline what a message "
        "would settle, and say why).",
        chair,
    )
    return (
        f"Requested ({meeting.id}): the CEO approves or declines it, and you'll hear "
        "as a message. Carry on meanwhile: once it starts, your turn comes as mail "
        "(answer with `speak`), and you'll write the minutes at the end."
    )


def decide(ceo: Agent, meeting_id: str, approve: bool, note: str = "") -> str:
    """`decide_meeting`: the CEO's approval."""
    meeting = ceo.org.meetings.get(str(meeting_id).strip())
    if meeting is None:
        return f"[error] no meeting {meeting_id!r}"
    if meeting.state != "requested":
        return f"{meeting.id} is already {meeting.state}."
    note = str(note or "").strip()
    if meeting.chair.status == "fired":
        meeting.state = "cancelled"
        return f"{meeting.id} is off: {meeting.chair.name} was fired."
    said = f" ({note})" if note else ""
    if approve:
        _start(meeting)
        meeting.chair.receive_mail(
            f"The CEO approved meeting {meeting.id}{said}. It starts now: your "
            "turn comes as mail; answer with `speak`.",
            ceo,
            reply=True,
        )
        return f"Approved: {meeting.id} starts now. You'll get the minutes."
    meeting.state = "declined"
    _emit(meeting, "declined", note=note)
    meeting.chair.receive_mail(
        f"The CEO declined meeting {meeting.id}: {note or 'no reason given'}.",
        ceo,
        reply=True,
    )
    return f"Declined; {meeting.chair.name} is told."


def speak(agent: Agent, meeting_id: str, text: str) -> str:
    """`speak`: this agent's statement (or, the chair's, the minutes)."""
    meeting = agent.org.meetings.get(str(meeting_id).strip())
    if meeting is None:
        return f"[error] no meeting {meeting_id!r}"
    turn = meeting.turns.get(agent.id)
    if turn is None or turn.done():
        return (
            f"[error] no turn of yours is open in {meeting.id} ({meeting.state}): "
            "each round's turn arrives as mail"
        )
    turn.set_result(str(text or "").strip() or "pass")
    if meeting.stage == "minutes":
        return "Minutes noted: they're saved and sent to everyone."
    return "Noted. The next round (if any) reaches you as mail. Carry on."


# -- running a meeting --------------------------------------------------------


def _start(meeting: Meeting) -> None:
    meeting.state = "running"
    _emit(meeting, "started")
    meeting.task = asyncio.get_running_loop().create_task(
        _run(meeting), name=f"meeting-{meeting.id}"
    )


def tasks(org: Org) -> list[asyncio.Task[None]]:
    """The meetings still running (cancel_tree_tasks ends them with the rest)."""
    return [
        m.task
        for m in list(org.meetings.values())
        if m.task is not None and not m.task.done()
    ]


async def _run(meeting: Meeting) -> None:
    try:
        for r in range(1, meeting.rounds + 1):
            meeting.stage = f"round {r}"
            _emit(meeting, "round", round=r)

            def turn_prompt(_agent: Agent, busy: bool, r: int = r) -> str:
                return _turn_prompt(meeting, r, busy)

            said = await _ask(
                meeting,
                meeting.attendees,
                turn_prompt,
                "(no statement: {name} didn't get to it in time)",
            )
            for a, text in zip(meeting.attendees, said, strict=True):
                meeting.transcript.append((r, a.name, _clip(text)))
            if all(_PASS.fullmatch(t) for t in said):
                break
        meeting.stage = "minutes"
        meeting.path = f"meetings/{meeting.id}-{_slug(meeting.agenda)}.md"
        [minutes] = await _ask(
            meeting,
            [meeting.chair],
            lambda _a, busy: _minutes_prompt(meeting, busy),
            "(the chair wrote no minutes: see the transcript)",
        )
        saved = await asyncio.to_thread(_save, meeting, minutes)
        meeting.state = "closed"
        _emit(meeting, "closed", path=meeting.path if saved else "")
        _send_minutes(meeting, minutes, saved)
    except asyncio.CancelledError:
        meeting.state = "cancelled"
        for turn in meeting.turns.values():
            turn.cancel()
        raise


async def _ask(
    meeting: Meeting,
    who: list[Agent],
    prompt: Callable[[Agent, bool], str],
    missing: str,
) -> list[str]:
    """Give each of `who` its turn (as mail, or a run if it's idle) and
    wait for the answers -- TURN_SECONDS, not counting a pause."""
    loop = asyncio.get_running_loop()
    futures: dict[str, asyncio.Future[str]] = {}
    for a in who:
        future: asyncio.Future[str] = loop.create_future()
        meeting.turns[a.id] = futures[a.id] = future
        _deliver(meeting, a, prompt, future)
    pending: set[asyncio.Future[str]] = {f for f in futures.values() if not f.done()}
    left = TURN_SECONDS
    try:
        while pending and left > 0:
            step = min(left, 5.0)
            _, pending = await asyncio.wait(pending, timeout=step)
            if not meeting.chair.org.holding:
                left -= step
    finally:
        for aid in futures:
            meeting.turns.pop(aid, None)
    out = []
    for a in who:
        future = futures[a.id]
        if future.done() and not future.cancelled():
            out.append(future.result())
        else:
            future.cancel()
            out.append(missing.format(name=a.name))
    return out


def _deliver(
    meeting: Meeting,
    agent: Agent,
    prompt: Callable[[Agent, bool], str],
    future: asyncio.Future[str],
) -> None:
    from taskgenie.agent import mail_mark

    if agent.status == "fired":
        future.set_result(f"({agent.name} was fired)")
        return
    if agent._busy() or agent.role_type == "ceo":
        # Read at its next step: mail wakes its waits. (The CEO is never
        # started on a run of its own: its runs are its turns with the user.)
        agent.inbox.append(
            {
                "text": prompt(agent, True),
                "ts": time.time(),
                "seq": mail_mark(),
                "from_id": meeting.chair.id,
                "from_name": meeting.chair.name,
                "reply": False,
                "label": f"[Meeting {meeting.id}, chaired by {meeting.chair.name}]",
            }
        )
        agent._wake()
        return

    async def turn() -> None:
        try:
            result = await agent.run(prompt(agent, False), answering=True)
            text = result.report or result.reason or result.error or "pass"
        except asyncio.CancelledError:
            if not future.done():
                future.set_result(f"({agent.name} was stopped)")
            raise
        except Exception as e:  # noqa: BLE001 -- the meeting goes on without it
            text = f"({agent.name} couldn't take part: {type(e).__name__}: {e})"
        if not future.done():
            future.set_result(text)

    task = asyncio.get_running_loop().create_task(turn(), name=f"meeting-{agent.name}")
    # As a reply run: one run per agent, its status put back afterwards, and
    # it may only wake its own team (AGENTS.md: reply runs).
    agent._own_run(task, answering=True)
    agent.side_tasks.add(task)
    task.add_done_callback(agent.side_tasks.discard)

    def stopped(_task: asyncio.Task[None]) -> None:
        # (Cancelled before its first step: turn() never ran.)
        if not future.done():
            future.set_result(f"({agent.name} was stopped)")

    task.add_done_callback(stopped)


def _turn_prompt(meeting: Meeting, r: int, busy: bool) -> str:
    how = (
        f'Call `speak` with meeting_id "{meeting.id}" and your statement, then go '
        "on with your work: the next round reaches you the same way."
        if busy
        else "Do only this (check your files or your team if you must), then call "
        "`complete`: your report is your statement."
    )
    return (
        f"Meeting {meeting.id}, round {r} of {meeting.rounds}, chaired by "
        f"{meeting.chair.name}.\nAgenda: {meeting.agenda}\n"
        f"Attendees: {_attendees(meeting)}\n\nSo far:\n{_transcript(meeting)}\n\n"
        "Your turn. Say your piece: your position, what you need from whom, what "
        "you commit to -- a few short paragraphs, building on what was said. "
        'Nothing to add? Say just "pass". ' + how
    )


def _minutes_prompt(meeting: Meeting, busy: bool) -> str:
    how = (
        f'Call `speak` with meeting_id "{meeting.id}" and the minutes.'
        if busy
        else "Call `complete`: your report is the minutes."
    )
    return (
        f"Meeting {meeting.id} is over; you chaired it. Agenda: {meeting.agenda}\n"
        f"Attendees: {_attendees(meeting)}\n\nWhat was said:\n{_transcript(meeting)}\n\n"
        "Write the minutes: DECISIONS (each with its owner), ACTION ITEMS (owner: "
        "what), OPEN QUESTIONS. Only what was agreed -- no new ideas. They're saved "
        f"to {meeting.path} and sent to every attendee and the CEO. " + how
    )


def _attendees(meeting: Meeting) -> str:
    return "; ".join(f"{a.name} ({charter_line(a, 80)})" for a in meeting.attendees)


def _transcript(meeting: Meeting) -> str:
    if not meeting.transcript:
        return "(nothing yet: this is the first round)"
    lines: list[str] = []
    last = 0
    for r, name, text in meeting.transcript:
        if r != last:
            lines.append(f"-- Round {r} --")
            last = r
        lines.append(f"{name}: {text}")
    return "\n\n".join(lines)


def _save(meeting: Meeting, minutes: str) -> bool:
    """The minutes and the transcript, in the workspace. (In a thread.)"""
    from taskgenie.tools.work import (
        _make_parents,
        _safe_path,
        _workspace_or_error,
        replace_safe,
    )

    base = _workspace_or_error(meeting.chair)
    if isinstance(base, str):
        return False
    text = (
        f"# Meeting {meeting.id}: {meeting.agenda}\n\n"
        f"Chair: {meeting.chair.name}  \nAttendees: {meeting.names()}  \n"
        f"Held: {time.strftime('%Y-%m-%d %H:%M')}\n\n## Minutes\n\n{minutes}\n\n"
        f"## Transcript\n\n{_transcript(meeting)}\n"
    )
    try:
        target = _safe_path(str(base), meeting.path, "workspace")
        _make_parents(target, base)
        replace_safe(target, base, text.encode("utf-8"))
    except (OSError, ValueError):
        return False
    return True


def _send_minutes(meeting: Meeting, minutes: str, saved: bool) -> None:
    from taskgenie.agent import MAX_MESSAGE_CHARS

    where = f", saved at {meeting.path}" if saved else ""
    text = f"Minutes of meeting {meeting.id} ({_clip(meeting.agenda, 120)}){where}:\n\n"
    text += _clip(minutes, MAX_MESSAGE_CHARS - len(text) - 20)
    ceo = _ceo(meeting.chair.org)
    to = [a for a in meeting.attendees if a is not meeting.chair]
    if ceo is not None and ceo not in meeting.attendees:
        to.append(ceo)
    for a in to:
        if a.status != "fired":
            # (As a reply: read when they next run, waking no one idle.)
            a.receive_mail(text, meeting.chair, reply=True)


def _emit(meeting: Meeting, action: str, **extra: Any) -> None:
    meeting.chair._emit(
        "meeting",
        action=action,
        meeting_id=meeting.id,
        agenda=meeting.agenda,
        attendees=[a.name for a in meeting.attendees],
        **extra,
    )


def _ceo(org: Org) -> Agent | None:
    return next((a for a in org.agents.values() if a.role_type == "ceo"), None)


def charter_line(agent: Agent, limit: int = 120) -> str:
    """The first line of an agent's charter (what it owns)."""
    prompt = agent.system_prompt or ""
    start = prompt.find("Charter:\n---\n")
    text = prompt[start + 13 :] if start >= 0 else ""
    line = next((s.strip() for s in text.splitlines() if s.strip()), "")
    return _clip(line, limit) if line else agent.role_type


def _clip(text: str, limit: int = STATEMENT_CHARS) -> str:
    text = str(text).strip()
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def _slug(text: str) -> str:
    return (
        re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:40].strip("-") or "meeting"
    )
