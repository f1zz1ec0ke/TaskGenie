"""The narrator: what it keeps of what happened, when it tells the story, and
whose voice it has when the one asked for isn't there.

The voices themselves: `tests/test_narrator_voices.py`.

Standalone: `python -m tests.test_narrator`. No model is used.
"""

from __future__ import annotations

import asyncio
import sys
from typing import Any

from taskgenie import narrator as narrator_module
from taskgenie.events import SESSION_ID, Event


def test_the_narrator_keeps_events_short() -> None:
    event = Event(
        "tool_result", "a", "A", data={"result": "z" * 100_000, "n": 3, "x": {"y": 1}}
    )
    slim = narrator_module._slim(event)
    assert (
        len(slim.data["result"]) <= narrator_module._FIELD_CHARS and slim.data["n"] == 3
    )
    assert isinstance(slim.data["x"], str)
    assert event.data["result"] == "z" * 100_000, "the bus's event is untouched"
    assert narrator_module._QUEUE_EVENTS <= 500
    print("[the_narrator_keeps_events_short] OK")


def test_the_narrator_shrinks_what_it_has() -> None:
    """Refused as too long by a server smaller than the configured window:
    halving relative to the budget found nothing to drop."""
    c = narrator_module._Conversation(transcript=[f"You: {i}" for i in range(40)])
    for i in range(6):
        c.turns.append(
            {
                "user": {"role": "user", "content": "e" * 400},
                "assistant": {"role": "assistant", "content": f"line {i}"},
                "heard": None,
                "said": f"line {i}",
            }
        )
    assert narrator_module._shrink(c, None)
    assert (
        len(c.turns) == 3
        and c.transcript[0] == "You: 20"
        and c.transcript[-1] == "You: line 2"
    )
    print("[the_narrator_shrinks_what_it_has] OK")


async def test_the_story_is_told_when_a_turn_ends() -> None:
    """The narrator ran on a 45 s timer with a 3-event minimum only: a turn's
    ending (the CEO's `complete`, then the phase change -- 2 events) could go
    untold, and a session that stopped was never narrated at all."""
    from taskgenie import narrator as narrator_module
    from taskgenie.events import BUS, Event

    told: list[str] = []

    class _Model:
        async def chat(self, messages: list, **_kwargs: Any) -> dict[str, Any]:
            told.append(messages[-1]["content"])
            return {"content": f"story {len(told)}"}

    saved = narrator_module.LLM, narrator_module.NARRATE_INTERVAL
    narrator_module.LLM = _Model()  # type: ignore[assignment]
    narrator_module.NARRATE_INTERVAL = 3600.0  # the timer never fires here
    token = SESSION_ID.set("s-story")
    try:
        n = narrator_module.StoryNarrator(session_id="s-story")
        await n.start()
        await asyncio.sleep(0.05)
        BUS.publish(Event("complete", "ceo", "CEO", data={"report": "Shipped."}))
        BUS.publish(
            Event("session", "session", "Session", data={"phase": "awaiting_followup"})
        )
        for _ in range(100):
            if told:
                break
            await asyncio.sleep(0.05)
        assert told and "CEO" in told[0], told
        # What happened after the latest entry is told when the session stops...
        BUS.publish(Event("chat", "ceo", "CEO", data={"text": "Goodbye."}))
        await asyncio.sleep(0.05)
        await n.stop()
        assert len(told) == 2 and "Goodbye" in told[1], told
        # ...but not when it's cancelled (Ctrl+C): nobody waits on the model.
        n = narrator_module.StoryNarrator(session_id="s-story")
        await n.start()
        await asyncio.sleep(0.05)
        BUS.publish(Event("chat", "ceo", "CEO", data={"text": "Stopping."}))
        await asyncio.sleep(0.05)
        await n.stop(final=False)
        assert len(told) == 2, told
    finally:
        narrator_module.LLM, narrator_module.NARRATE_INTERVAL = saved
        SESSION_ID.reset(token)
    print("[the_story_is_told_when_a_turn_ends] OK")


def test_odds_and_ends() -> None:
    from taskgenie import voices

    for _ in range(500):
        assert len(voices.resolve("surprise+cynic")) == 2
    print("[odds_and_ends] OK")


async def _async_tests() -> None:
    await test_the_story_is_told_when_a_turn_ends()


def main() -> int:
    asyncio.run(_async_tests())
    test_the_narrator_keeps_events_short()
    test_the_narrator_shrinks_what_it_has()
    test_odds_and_ends()
    print("All narrator tests passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
