"""Story Mode narrator: running commentary on the agent run.

A background asyncio task that, every NARRATE_INTERVAL seconds, feeds the
events since the last entry to the LLM and gets back a narration in the
session's voice (taskgenie/voices.py) -- published as `story` events that
the web UI shows on its Story panel. A `narrator` event says which voices
are on, and whether the narrator talks at all: it can be switched off and on
while the session runs (`set_on`), and then calls no model.

Each voice keeps a conversation of its own (append-only, so the server's
cache serves it): it remembers what it said. A commentary duo takes turns,
one voice per entry; each turn the speaker also hears its co-host's latest
line, and answers it. When a conversation reaches 80% of the narrator's
budget, all but its last turns are condensed to a transcript of what was
said -- the events and reasoning go, the commentary stays.
"""

from __future__ import annotations

import asyncio
import dataclasses
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from taskgenie import voices as voices_module
from taskgenie.config import CONFIG
from taskgenie.events import BUS, Event
from taskgenie.llm import LLM, is_context_length_error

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


NARRATE_INTERVAL = 30.0
MIN_NEW_EVENTS = 3
MAX_EVENTS_IN_PROMPT = 100
# Session phases that end the CEO's turn (it's done, asks the user, is
# blocked, ...): the story so far is told then, not at the next tick -- that
# may be the last one. (Any phase but "running".)
_TURN_OVER = frozenset(
    {"awaiting_followup", "asking", "blocked", "interrupted", "ended", "error"}
)
# The closing narration when a session stops waits at most this long.
FINAL_SECONDS = 60.0
# A voice's conversation condenses at this share of the narrator's budget
# (TASKGENIE_NARRATOR_CONTEXT) -- or sooner, so the reply still fits: a
# server counts the room a reply may take (TASKGENIE_MAX_OUTPUT_TOKENS)
# against its window. All but its newest turns become the lines said in
# them, in one go: the server's cache restarts once.
CONDENSE_AT = 0.8
# The newest turns kept in full: at most KEEP_TURNS, and at most KEEP_SHARE
# of the budget (a thinking model's turns are big). The transcript keeps at
# most TRANSCRIPT_SHARE (its oldest lines go first): together well under the
# condensing point, so the next turns don't condense again.
KEEP_TURNS = 10
KEEP_SHARE = 0.25
TRANSCRIPT_SHARE = 0.35


@dataclass
class _Conversation:
    """One voice's conversation with the model."""

    # The earlier turns' lines ("You: ...", "<co-host>: ..."), condensed.
    transcript: list[str] = field(default_factory=list)
    # The recent turns in full: {"user", "assistant", "heard", "said"}.
    turns: list[dict[str, Any]] = field(default_factory=list)

    def messages(self, system: str, turn: dict[str, Any]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = [{"role": "system", "content": system}]
        if self.transcript:
            out.append(
                {
                    "role": "user",
                    "content": "The story so far -- your earlier turns, their "
                    "events left out:\n\n" + "\n".join(self.transcript),
                }
            )
        for t in self.turns:
            out += [t["user"], t["assistant"]]
        out.append(turn)
        return out


def _budget() -> int:
    """Tokens a voice's conversation may use (never past the window)."""
    return max(4096, min(CONFIG.ctx_window_tokens, CONFIG.narrator_context_tokens))


def _condense_at() -> int:
    """Tokens at which a voice's conversation condenses (see CONDENSE_AT)."""
    budget = _budget()
    reply_room = min(max(0, CONFIG.max_output_tokens), budget // 4)
    return min(int(CONDENSE_AT * budget), budget - reply_room)


def _turn_tokens(turn: dict[str, Any]) -> int:
    return (
        sum(len(str(v)) for m in (turn["user"], turn["assistant"]) for v in m.values())
        // 4
    )


def _condense(
    conversation: _Conversation,
    partner_name: str | None,
    keep_share: float = KEEP_SHARE,
) -> bool:
    """The older turns become transcript lines (what the co-host said, what
    this voice said); the events and reasoning go. The newest turns that fit
    in `keep_share` of the budget stay whole (at most KEEP_TURNS). Past
    TRANSCRIPT_SHARE of the budget, the transcript's oldest lines go.
    Whether the conversation got any smaller."""
    budget = _budget()
    keep = size = 0
    for t in reversed(conversation.turns):
        size += _turn_tokens(t)
        if keep >= KEEP_TURNS or size > keep_share * budget:
            break
        keep += 1
    shrank = _to_transcript(conversation, keep, partner_name)
    lines = conversation.transcript
    while lines and sum(len(line) for line in lines) // 4 > TRANSCRIPT_SHARE * budget:
        del lines[: max(1, len(lines) // 4)]
        shrank = True
    return shrank


def _to_transcript(
    conversation: _Conversation, keep: int, partner_name: str | None
) -> bool:
    """All but the newest `keep` turns become transcript lines. Whether any did."""
    turns = conversation.turns
    old, conversation.turns = turns[: len(turns) - keep], turns[len(turns) - keep :]
    for t in old:
        if t["heard"] and partner_name:
            conversation.transcript.append(f"{partner_name}: {t['heard']}")
        conversation.transcript.append(f"You: {t['said']}")
    return bool(old)


def _shrink(conversation: _Conversation, partner_name: str | None) -> bool:
    """The server refused the conversation as too long -- its window is
    smaller than TASKGENIE_CTX_WINDOW says, say. Halve what's there (not
    what the budget allows, which may be nothing to drop): the kept turns
    to half their size, the older ones into the transcript, and the
    transcript's older half. Each refusal halves it again. Whether it got
    any smaller."""
    size = sum(_turn_tokens(t) for t in conversation.turns)
    keep = kept = 0
    for t in reversed(conversation.turns):
        kept += _turn_tokens(t)
        if kept > size / 2:
            break
        keep += 1
    shrank = False
    lines = conversation.transcript
    if len(lines) > 1:  # (before the turns join it: those are kept as lines)
        del lines[: len(lines) // 2]
        shrank = True
    return _to_transcript(conversation, keep, partner_name) or shrank


# What a session phase change means, for the narration prompt.
_PHASES = {
    "running": "the team is at work",
    "awaiting_followup": "the job is delivered; the CEO waits for the user's next word",
    "asking": "the CEO asked the user a question and waits for the answer",
    "blocked": "the CEO is blocked and waits for the user",
    "interrupted": "the session was interrupted",
    "ended": "the session is over",
    "error": "the session stopped on an error",
}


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
        elif e.kind == "deliverables":
            done = [i["title"] for i in d.get("items") or [] if i["state"] == "done"]
            if not done or d.get("replay"):
                continue
            detail = f"accepted: {', '.join(done)[:150]} ({d['done']} of {d['total']} deliverables done)"
        elif e.kind == "rehire":
            who = d.get("agent_name") or "someone"
            detail = f"gave {who} a second chance, with a new charter"
        elif e.kind == "chat":
            # The user's messages, and the CEO's (or another agent's) replies.
            detail = f'said: "{str(d.get("text", ""))[:200]}"'
        elif e.kind == "user_message":
            # What the user wrote to an agent mid-run (its second event is
            # the agent reading it: told once). A notice is the harness
            # writing on the user's behalf.
            if d.get("delivered"):
                continue
            who = "A note from TaskGenie" if d.get("notice") else "The user"
            lines.append(f'- {who} to {e.agent_name}: "{str(d.get("text", ""))[:200]}"')
            continue
        elif e.kind == "mail":
            detail = (
                f'messaged {d.get("to_name", "?")}: "{str(d.get("text", ""))[:150]}"'
            )
        elif e.kind == "session" and d.get("phase"):
            detail = _PHASES.get(str(d["phase"]), f"the session is now {d['phase']}")
        else:
            detail = e.kind
        lines.append(f"- {e.agent_name}: {detail}")
    return "\n".join(lines)


class StoryNarrator:
    def __init__(
        self,
        session_id: str | None = None,
        voices: list[str] | None = None,
        on_voices: Callable[[list[str]], None] | None = None,
        on: bool = True,
        on_switch: Callable[[bool], None] | None = None,
    ) -> None:
        self.session_id = session_id
        self.on = on
        # Told when it's switched on or off (the session saves it).
        self.on_switch = on_switch
        # One voice, or two for a commentary duo (taskgenie/voices.py).
        self.voices = voices_module.usable(voices)
        # Told when the voices change (the session saves them).
        self.on_voices = on_voices
        # Each voice's conversation, by (voice, co-host): a new pairing starts
        # a new one.
        self._contexts: dict[tuple[str, str | None], _Conversation] = {}
        self._turn = 0  # whose turn, in a duo
        self._last_line: tuple[str, str] | None = None  # (voice, what it said)
        self._buf: list[Event] = []
        self._task: asyncio.Task[None] | None = None
        self._stop = asyncio.Event()
        self._queue: asyncio.Queue[Event] | None = None
        self._last = 0.0  # when the latest narration was made
        # Events taken since then. Counted, not compared by time: Windows'
        # clock ticks every ~15 ms, and an event in the same tick would pass
        # for told.
        self._new = 0
        self._closing = False  # the turn ended: narrate now
        self._held = False  # its session is paused: no model calls
        self._talking: asyncio.Task[None] | None = None  # the entry being made

    async def start(self) -> None:
        self._stop.clear()
        self._announce()  # (off too: the log may say it was on, before a resume)
        if self.on:
            self._task = asyncio.create_task(self._loop(), name="story-narrator")

    def set_on(self, on: bool) -> bool:
        """Switch the narrator on or off (on the session's loop). Off, it
        stops at once, mid-sentence if need be, and what happens isn't kept:
        on again, it goes on from there."""
        if on != self.on:
            self.on = on
            if self._task is not None:
                self._task.cancel()  # (its loop leaves the bus itself)
                self._task = None
            self._queue = None
            self._buf, self._new, self._closing = [], 0, False
            if on:
                self._last = 0.0
                self._task = asyncio.create_task(self._loop(), name="story-narrator")
            self._announce()
            if self.on_switch is not None:
                self.on_switch(on)
        return self.on

    def hold(self, held: bool) -> None:
        """Its session is paused (or goes on): the model is left alone, an
        entry in progress included -- what it was about is told after."""
        self._held = held
        if held and self._talking is not None:
            self._talking.cancel()

    def set_voices(self, choice: str | list[str]) -> list[str]:
        """Change who narrates, from the next entry on (on the session's
        loop). ValueError if the choice isn't valid."""
        self.voices = voices_module.resolve(choice)
        self._turn = 0  # the narrator opens
        self._announce()
        if self.on_voices is not None:
            self.on_voices(list(self.voices))
        return list(self.voices)

    def _announce(self) -> None:
        BUS.publish(
            Event(
                "narrator",
                "narrator",
                "Narrator",
                data={"voices": list(self.voices), "on": self.on},
            )
        )

    async def stop(self, final: bool = True) -> None:
        """Stop narrating -- with `final`, after one last entry for whatever
        happened since the latest (at most FINAL_SECONDS; not when the
        session is being cancelled: nobody should wait on the model then)."""
        self._stop.set()
        if not self.on:
            return
        if self._task and not self._task.done():
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                # Ours ending is expected; this task being cancelled isn't
                # ours to swallow (the session's cleanup goes on).
                me = asyncio.current_task()
                if me is not None and me.cancelling():
                    raise
            except Exception:  # noqa: BLE001, S110 -- stopping our own background task at session end; its errors don't matter
                pass
        if self._queue is not None:
            # What arrived after the loop's last look.
            while True:
                try:
                    self._take(self._queue.get_nowait())
                except asyncio.QueueEmpty:
                    break
        if final and not self._held and self._untold():
            try:
                await asyncio.wait_for(self._narrate(), FINAL_SECONDS)
            except (TimeoutError, Exception):  # noqa: BLE001, S110 -- narration is cosmetic
                pass

    def _untold(self) -> bool:
        """Something happened since the latest narration (beyond the
        session's own phase changes)."""
        return any(e.kind != "session" for e in self._fresh())

    def _fresh(self) -> list[Event]:
        """The events taken since the latest narration (the buffer keeps the
        newest)."""
        return self._buf[-self._new :] if self._new else []

    async def _narrate(self) -> None:
        voices = list(self.voices)
        speaker = voices[self._turn % len(voices)]
        partner = next((v for v in voices if v != speaker), None)
        new = self._fresh()[-MAX_EVENTS_IN_PROMPT:]
        taken, self._new = self._new, 0
        heard = (
            self._last_line[1]
            if self._last_line is not None and self._last_line[0] == partner
            else None
        )
        try:
            text = await self._generate(speaker, partner, new, heard)
        except BaseException:
            self._new += taken  # untold: the next narration takes them again
            raise
        self._last = time.time()
        if not text:
            return
        self._turn += 1
        self._last_line = (speaker, text)
        # On the bus so the web UI shows it live and the session log keeps
        # it for replay. `voices` is the cast (narrator, co-host), `lines`
        # who said this.
        BUS.publish(
            Event(
                "story",
                "narrator",
                "Narrator",
                data={
                    "text": text,
                    "voices": voices,
                    "lines": [{"voice": speaker, "text": text}],
                },
            )
        )

    async def _loop(self) -> None:
        # A small queue: while _generate waits for a model slot (the
        # background lane waits for a free slot nobody else wants -- that can be
        # a long time) the bus drops the oldest events, instead of this
        # holding thousands of full ones (tool results, file contents).
        queue = self._queue = BUS.subscribe(maxsize=_QUEUE_EVENTS)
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

                if self._held:
                    continue
                now = time.time()
                new_count = self._new
                due = (
                    now - self._last >= NARRATE_INTERVAL
                    and new_count >= MIN_NEW_EVENTS
                    and len(self._buf) >= 3
                )
                closing, self._closing = self._closing, False
                if due or (closing and self._untold()):
                    self._talking = asyncio.ensure_future(self._narrate())
                    try:
                        await self._talking
                    except asyncio.CancelledError:
                        me = asyncio.current_task()
                        if not self._held or (me is not None and me.cancelling()):
                            raise
                        self._closing = closing  # (paused: said when it goes on)
                    except Exception:  # noqa: BLE001 -- narration is cosmetic; skip this update
                        self._last = time.time()
                    finally:
                        self._talking = None
        except asyncio.CancelledError:
            pass
        finally:
            BUS.unsubscribe(queue)

    def _take(self, event: Event) -> None:
        if event.kind in ("story", "narrator") or event.agent_id == "narrator":
            return  # our own output (and our calls' llm_call records)
        if self.session_id is not None and event.session_id != self.session_id:
            return  # another session's (or nobody's) events
        if event.kind == "session" and event.data.get("phase") in _TURN_OVER:
            self._closing = True
        self._buf.append(_slim(event))
        self._new += 1

    async def _generate(
        self,
        speaker: str,
        partner: str | None,
        events: list[Event],
        heard: str | None,
    ) -> str:
        """`speaker`'s next line, in its own conversation: what's happened
        since the last entry, and (in a duo) what its co-host just said."""
        names = voices_module.all_voices()
        conversation = self._contexts.setdefault((speaker, partner), _Conversation())
        parts = [
            "What the agents did since the last update:\n\n"
            + (_format_events(events) or "(nothing new)")
        ]
        if partner is not None and heard:
            parts.append(f'Your co-host, {names[partner].name}, just said: "{heard}"')
        parts.append("Your turn." if partner is not None else "Narrate this.")
        turn = {"role": "user", "content": "\n\n".join(parts)}
        system = voices_module.system_prompt(speaker, partner)
        partner_name = names[partner].name if partner else None
        messages = conversation.messages(system, turn)
        condensed = False
        try:
            response = await _ask(messages, speaker, partner)
        except Exception as e:
            # Too long for the server (it counted sooner than this did: the
            # reply's room, its own tokens, a smaller window): halve it, and
            # ask once more.
            if not is_context_length_error(e) or not _shrink(
                conversation, partner_name
            ):
                raise
            condensed = True
            messages = conversation.messages(system, turn)
            response = await _ask(messages, speaker, partner)
        reply = (response.get("content") or "").strip()
        usage = response.get("usage") or {}
        if not reply:
            _log_call(speaker, response, conversation, condensed=condensed)
            return ""
        line = voices_module.strip_label(reply, speaker)
        said: dict[str, Any] = {"role": "assistant", "content": reply}
        reasoning = response.get("reasoning") or ""
        if reasoning and CONFIG.resend_reasoning:
            # As agents do: the next request then matches what the server
            # cached.
            said[response.get("reasoning_key") or "reasoning_content"] = reasoning
        conversation.turns.append(
            {
                "user": turn,
                "assistant": said,
                "heard": heard if partner else None,
                "said": line,
            }
        )
        # How full it is: the server's count when it gives one.
        used = int(usage.get("prompt_tokens") or 0) + int(
            usage.get("completion_tokens") or 0
        )
        if not used:
            used = sum(len(str(v)) for m in [*messages, said] for v in m.values()) // 4
        if used > _condense_at():
            condensed = _condense(conversation, partner_name) or condensed
        _log_call(speaker, response, conversation, condensed=condensed)
        return line


async def _ask(
    messages: list[dict[str, Any]], speaker: str, partner: str | None
) -> dict[str, Any]:
    return await LLM.chat(
        messages=messages,
        tools=None,
        # Background: never in a worker's place (see scheduler).
        lane="background",
        label=f"Narrator: {voices_module.all_voices()[speaker].name}",
        # Its own conversation: the server caches each voice's.
        conversation=f"narrator-{speaker}-{partner or 'solo'}",
    )


def _log_call(
    speaker: str,
    response: dict[str, Any],
    conversation: _Conversation,
    *,
    condensed: bool,
) -> None:
    """A narrator call, logged like an agent's: Stats counts it, and its
    prompt depth and speed show how the server does deep into a long,
    cached conversation."""
    usage = response.get("usage") or {}
    name = voices_module.all_voices()[speaker].name
    BUS.publish(
        Event(
            "llm_call",
            "narrator",
            f"Narrator: {name}",
            data={
                "voice": speaker,
                "prompt_tokens": int(usage.get("prompt_tokens") or 0),
                "completion_tokens": int(usage.get("completion_tokens") or 0),
                "cached_tokens": int(usage.get("cached_tokens") or 0),
                "duration_ms": response.get("duration_ms", 0.0),
                "queued_ms": response.get("queued_ms", 0.0),
                "answer_ms": response.get("answer_ms"),
                "finish_reason": response.get("finish_reason"),
                "turns_kept": len(conversation.turns),
                "transcript_lines": len(conversation.transcript),
                "condensed": condensed,
            },
        )
    )
