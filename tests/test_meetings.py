"""Leads talk to each other: any lead can message any other lead (the CEO
had become everyone's relay), and leads hold meetings the CEO approves --
rounds where every attendee speaks, then the chair's minutes, saved to the
workspace and sent to everyone.

Standalone: `python -m tests.test_meetings`. No model is used.
"""

from __future__ import annotations

import asyncio
import itertools
import sys
from pathlib import Path
from typing import Any

from taskgenie import meetings
from taskgenie.agent import Agent
from taskgenie.org import current_org
from tests.helpers import BusRecorder
from tests.test_review_rt4 import ScriptLLM, _install, reply, tc
from tests.test_sessions import _wait_for


def _fresh(llm: Any) -> Any:
    """`_install`, and no meetings from an earlier test (ids from meet-1)."""
    restore = _install(llm)
    current_org().meetings.clear()
    current_org().meeting_seq = itertools.count(1)
    return restore


def _company() -> dict[str, Agent]:
    """CEO -> Audio, Eng (managers); Audio -> Music (a manager); Eng -> Dev."""

    def hire(name: str, role: str, parent: Agent, charter: str) -> Agent:
        a = Agent(
            name=name,
            role_type=role,
            system_prompt=f"You are {name}, a {role} hired by {parent.name}.\n\n"
            f"Charter:\n---\n{charter}\n---\n",
            parent=parent,
            depth=parent.depth + 1,
        )
        parent.children.append(a)
        return a

    ceo = Agent(name="CEO", role_type="ceo", system_prompt="CEO of TaskGenie")
    audio = hire("Audio", "manager", ceo, "Owns the game's audio: engine sound, music.")
    eng = hire("Eng", "manager", ceo, "Owns the game engine and the build.")
    music = hire("Music", "manager", audio, "Owns the soundtrack.")
    dev = hire("Dev", "worker", eng, "Writes physics.js.")
    return {a.name: a for a in (ceo, audio, eng, music, dev)}


def test_leads_message_any_lead() -> None:
    restore = _fresh(ScriptLLM({}))
    try:
        c = _company()
        # A lead deep in one department reaches a director in another.
        assert c["Music"]._resolve_recipient(c["Eng"].id) is c["Eng"]
        assert c["Eng"]._resolve_recipient("Music") is c["Music"]  # (by name)
        # Workers keep their own chain; the CEO is reached through it.
        refused = c["Dev"]._resolve_recipient(c["Audio"].id)
        assert isinstance(refused, str) and "ask your manager" in refused, refused
        refused = c["Music"]._resolve_recipient(c["CEO"].id)
        assert isinstance(refused, str) and "own chain" in refused, refused
        assert c["Audio"]._resolve_recipient("manager") is c["CEO"]
        # A lead's worker isn't another lead's to message.
        assert isinstance(c["Audio"]._resolve_recipient(c["Dev"].id), str)
        # Who's who: the other leads, what they own.
        listing = meetings.directory(c["Music"])
        assert "Eng (id" in listing and "engine and the build" in listing, listing
        assert "Audio (id" in listing and "CEO (id" not in listing, listing
        assert "Dev" not in listing and "Music (id" not in listing, listing
        only = meetings.directory(c["Music"], query="build")
        assert "Eng (id" in only and "Audio (id" not in only, only
        # The mail says who it's from.
        label = c["Eng"]._mail_label({"from_id": c["Music"].id, "from_name": "Music"})
        assert "a lead in another team" in label, label
    finally:
        restore()
    print("[leads_message_any_lead] OK")


async def test_a_meeting_the_ceo_approves() -> None:
    """Audio asks for a meeting with Eng; the CEO approves; both are idle,
    so each speaks in a short run; round 2 is all "pass"; Audio writes the
    minutes, saved to the workspace and sent to Eng and the CEO."""

    def lead(name: str) -> Any:
        def respond(_n: int, messages: list) -> dict[str, Any]:
            last = str(messages[-1]["content"])
            if "Write the minutes" in last:
                text = (
                    "DECISIONS: one audio bus (owner Eng). ACTION ITEMS: Eng: wire it."
                )
            elif "round 1 of" in last:
                text = f"{name}: I need the audio bus by Friday."
            else:
                text = "pass"
            return reply(tc("c", "complete", report=text))

        return respond

    llm = ScriptLLM({"Audio": lead("Audio"), "Eng": lead("Eng")})
    restore = _fresh(llm)
    rec = BusRecorder()
    try:
        c = _company()
        out = meetings.call(c["Audio"], [c["Eng"].id], "Agree the audio interface")
        assert "Requested (meet-1)" in out, out
        request = c["CEO"].inbox[-1]["text"]
        assert "MEETING REQUEST meet-1" in request and "decide_meeting" in request
        meeting = current_org().meetings["meet-1"]
        assert meeting.state == "requested"
        assert "approved" in meetings.decide(c["CEO"], "meet-1", True).lower()
        await _wait_for(lambda: meeting.state == "closed", timeout=10)

        assert [(r, who) for r, who, _ in meeting.transcript] == [
            (1, "Audio"),
            (1, "Eng"),
            (2, "Audio"),
            (2, "Eng"),
        ], meeting.transcript
        assert "audio bus by Friday" in meeting.transcript[1][2]
        saved = Path(current_org().workspace_root or "", meeting.path)
        text = saved.read_text(encoding="utf-8")
        assert "DECISIONS: one audio bus" in text and "## Transcript" in text, text
        for name in ("Eng", "CEO"):
            assert any(
                "Minutes of meeting meet-1" in m["text"] for m in c[name].inbox
            ), (name, c[name].inbox)
        # The runs were reply runs: they left the leads as they were.
        assert c["Eng"].status != "working" and not c["Eng"]._busy()
        actions = [e.data.get("action") for e in rec.events() if e.kind == "meeting"]
        assert actions[0] == "requested" and actions[-1] == "closed", actions
        # The web view: in the log, and in the chat.
        vm = rec.projection()
        chat = [e["text"] for e in vm.chat if e["kind"] == "system"]
        assert any("Meeting meet-1 started" in t for t in chat), chat
        assert any(meeting.path in t for t in chat), chat
        assert any(e["kind"] == "meeting" for e in vm.log)
    finally:
        rec.close()
        restore()
    print("[a_meeting_the_ceo_approves] OK")


async def test_busy_leads_speak_between_steps() -> None:
    """The CEO's own meeting starts at once. A busy lead gets its turn as
    mail and answers with `speak`; one that never answers is noted absent
    when its time is up; the chair writes the minutes with `speak`."""
    restore = _fresh(ScriptLLM({}))
    saved_turn = meetings.TURN_SECONDS
    loop = asyncio.get_running_loop()
    busy = {name: loop.create_future() for name in ("Eng", "Audio")}
    try:
        c = _company()
        for name, future in busy.items():
            c[name]._run_task = future  # type: ignore[assignment]
        meetings.TURN_SECONDS = 1.0
        out = meetings.call(
            c["CEO"], [c["Eng"].id, c["Audio"].id], "Release cut", rounds=1
        )
        assert "starts now" in out, out
        meeting = current_org().meetings["meet-1"]
        await _wait_for(lambda: c["Eng"].id in meeting.turns)
        turn = c["Eng"].inbox[-1]
        assert turn["label"].startswith("[Meeting meet-1") and "`speak`" in turn["text"]
        assert "Noted" in meetings.speak(c["Eng"], "meet-1", "Eng: cut at 18:00.")
        assert "no turn" in meetings.speak(c["Eng"], "meet-1", "again")
        assert "Noted" in meetings.speak(c["CEO"], "meet-1", "CEO: agreed.")
        # Audio never answers: after its time, the round goes on without it.
        await _wait_for(lambda: meeting.stage == "minutes", timeout=5)
        assert "didn't get to it" in meeting.transcript[2][2], meeting.transcript
        await _wait_for(lambda: c["CEO"].id in meeting.turns)
        assert "Minutes noted" in meetings.speak(
            c["CEO"], "meet-1", "DECISIONS: 18:00."
        )
        await _wait_for(lambda: meeting.state == "closed")
        assert any("Minutes of meeting" in m["text"] for m in c["Audio"].inbox)
    finally:
        meetings.TURN_SECONDS = saved_turn
        for future in busy.values():
            future.cancel()
        restore()
    print("[busy_leads_speak_between_steps] OK")


async def test_the_ceo_declines_and_workers_cant_call() -> None:
    restore = _fresh(ScriptLLM({}))
    try:
        c = _company()
        assert "[error]" in meetings.call(c["Eng"], [c["Dev"].id], "x")  # a worker
        assert "[error]" in meetings.call(c["Eng"], [], "x")
        assert "[error]" in meetings.call(c["Eng"], [c["Audio"].id], "  ")
        meetings.call(c["Eng"], [c["Audio"].id], "Who owns the mixer?")
        out = meetings.decide(c["CEO"], "meet-1", False, "Message Audio directly.")
        assert "Declined" in out, out
        assert current_org().meetings["meet-1"].state == "declined"
        assert (
            "declined meeting meet-1: Message Audio directly"
            in c["Eng"].inbox[-1]["text"]
        )
        assert "already declined" in meetings.decide(c["CEO"], "meet-1", True)
    finally:
        restore()
    print("[the_ceo_declines_and_workers_cant_call] OK")


async def _async_tests() -> None:
    test_leads_message_any_lead()
    await test_a_meeting_the_ceo_approves()
    await test_busy_leads_speak_between_steps()
    await test_the_ceo_declines_and_workers_cant_call()


def main() -> int:
    asyncio.run(_async_tests())
    print("\nAll meeting tests passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
