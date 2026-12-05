"""Story Mode's voices: ten personalities, a commentary duo, choosing them
per session.

Standalone: `python -m tests.test_narrator_voices`. No real model is used.
"""

from __future__ import annotations

import asyncio
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

from taskgenie import narrator as narrator_module
from taskgenie import voices
from taskgenie.config import CONFIG
from taskgenie.events import BUS, SESSION_ID, Event
from taskgenie.interaction import PromptBroker
from taskgenie.session import Session
from taskgenie.viewmodel import ViewModel
from taskgenie.web.hub import CommandError, Connection, WebHub
from tests.test_web_ui import _FakeManager, isolated

_IDS = (
    "cynic",
    "zoomer",
    "nature",
    "noir",
    "sports",
    "linkedin",
    "bard",
    "mission",
    "haiku",
    "coach",
)


def test_the_ten_voices() -> None:
    have = voices.all_voices()
    assert all(v in have for v in _IDS), sorted(have)
    for v in voices.BUILTIN_VOICES:
        assert v.name and v.blurb and len(v.style) > 80, v
    names = [v.name for v in voices.BUILTIN_VOICES]
    assert len(set(names)) == len(names)
    one = voices.system_prompt(["noir"])
    assert (
        "Detective" in one
        and "noir" in one.lower()
        and "Only what the events show" in one
    )
    duo = voices.system_prompt(["sports", "nature"])
    assert (
        "Commentator" in duo
        and "Naturalist" in duo
        and "two-person commentary team" in duo
    )
    assert '"Commentator: ..."' in duo
    print("[the_ten_voices] OK")


def test_choosing_voices() -> None:
    assert voices.resolve("cynic") == ["cynic"]
    assert voices.resolve("Sports + Nature") == ["sports", "nature"]
    assert voices.resolve(["haiku", "coach"]) == ["haiku", "coach"]
    for _ in range(20):
        picked = voices.resolve("surprise+surprise")
        assert (
            len(picked) == 2
            and picked[0] != picked[1]
            and set(picked) <= set(voices.all_voices())
        )
    for bad in ("pirate", "cynic+cynic", "a+b+c", "", []):
        try:
            voices.resolve(bad)
            raise AssertionError(f"accepted {bad!r}")
        except ValueError:
            pass
    saved = CONFIG.narrator_style
    try:
        object.__setattr__(CONFIG, "narrator_style", "nonsense")
        assert voices.default_voices() == ["cynic"]
        object.__setattr__(CONFIG, "narrator_style", "bard+mission")
        assert voices.default_voices() == ["bard", "mission"]
        assert voices.usable(["gone"]) == ["bard", "mission"]  # a removed voice
        assert voices.usable(["zoomer"]) == ["zoomer"]
    finally:
        object.__setattr__(CONFIG, "narrator_style", saved)
    print("[choosing_voices] OK")


def test_a_duo_is_split_by_speaker() -> None:
    ids = ["sports", "haiku"]
    reply = (
        "Here's the commentary:\n"
        "Commentator: AND EngineWorker LISTS THE WORKSPACE AGAIN!\n"
        "**Haiku Poet:** Empty folder waits\n"
        "a worker checks, then checks once more\n"
        "spring has not yet come\n"
        "commentator: Unbelievable scenes."
    )
    lines = voices.parse_duo(reply, ids)
    assert [line["voice"] for line in lines] == ["sports", "haiku", "sports"], lines
    assert lines[1]["text"].count("\n") == 2  # the haiku keeps its lines
    text = voices.as_text(lines)
    assert text.startswith("Commentator: AND") and "Haiku Poet: Empty folder" in text
    # No labels at all: the whole reply, unattributed.
    plain = voices.parse_duo("They both just stared at the workspace.", ids)
    assert plain == [{"voice": None, "text": "They both just stared at the workspace."}]
    print("[a_duo_is_split_by_speaker] OK")


async def test_the_narrator_speaks_in_its_voices() -> None:
    systems: list[str] = []
    replies = iter(
        [
            "EngineWorker stared into the void.",
            "Detective: The workspace was empty.\nCoach: And THAT'S OKAY!",
        ]
    )

    class _Model:
        async def chat(self, messages: list, **_kwargs: Any) -> dict[str, Any]:
            systems.append(messages[0]["content"])
            return {"content": next(replies)}

    saved = narrator_module.LLM, narrator_module.NARRATE_INTERVAL
    narrator_module.LLM = _Model()  # type: ignore[assignment]
    narrator_module.NARRATE_INTERVAL = 3600.0
    token = SESSION_ID.set("s-voices")
    seen = BUS.subscribe()
    chosen: list[list[str]] = []
    try:
        n = narrator_module.StoryNarrator(
            session_id="s-voices", voices=["noir"], on_voices=chosen.append
        )
        await n.start()
        await asyncio.sleep(0.05)
        BUS.publish(
            Event("tool_call", "e1", "EngineWorker", data={"tool": "list_workspace"})
        )
        BUS.publish(
            Event("session", "session", "Session", data={"phase": "awaiting_followup"})
        )
        for _ in range(100):
            if systems:
                break
            await asyncio.sleep(0.05)
        assert "Detective" in systems[0] and "two-person" not in systems[0]
        assert n.set_voices(["noir", "coach"]) == ["noir", "coach"] and chosen == [
            ["noir", "coach"]
        ]
        BUS.publish(
            Event("tool_call", "e1", "EngineWorker", data={"tool": "write_workspace"})
        )
        await asyncio.sleep(0.05)
        await n.stop()
        assert "two-person commentary team" in systems[1]
        events = []
        while not seen.empty():
            events.append(seen.get_nowait())
        stories = [e for e in events if e.kind == "story"]
        said = [e.data["voices"] for e in events if e.kind == "narrator"]
        assert said == [["noir"], ["noir", "coach"]], said
        assert stories[0].data["lines"] == [
            {"voice": "noir", "text": "EngineWorker stared into the void."}
        ]
        assert [line["voice"] for line in stories[1].data["lines"]] == ["noir", "coach"]
        assert (
            stories[1].data["text"]
            == "Detective: The workspace was empty.\nCoach: And THAT'S OKAY!"
        )
        assert all(e.session_id == "s-voices" for e in stories)
    finally:
        narrator_module.LLM, narrator_module.NARRATE_INTERVAL = saved
        BUS.unsubscribe(seen)
        SESSION_ID.reset(token)
    print("[the_narrator_speaks_in_its_voices] OK")


def test_the_narrator_hears_the_user() -> None:
    """The user messaged the CEO three times in a real run ("How's it
    looking?"); the narrator saw only "CEO: user_message", no text."""
    events = [
        Event(
            "user_message",
            "ceo",
            "CEO",
            data={"text": "How's it looking?", "delivered": False, "notice": False},
        ),
        Event(
            "user_message",
            "ceo",
            "CEO",
            data={"text": "How's it looking?", "delivered": True},
        ),
        Event(
            "user_message",
            "m1",
            "GameLead",
            data={"text": "You fired Dev: stop", "delivered": False, "notice": True},
        ),
        Event(
            "mail",
            "m1",
            "GameLead",
            data={"text": "Status?", "to_id": "w1", "to_name": "EngineWorker"},
        ),
    ]
    text = narrator_module._format_events([narrator_module._slim(e) for e in events])
    lines = text.splitlines()
    assert lines[0] == '- The user to CEO: "How\'s it looking?"', lines
    assert len(lines) == 3, "the read receipt isn't told again"
    assert lines[1].startswith("- A note from TaskGenie to GameLead")
    assert lines[2] == '- GameLead: messaged EngineWorker: "Status?"'
    print("[the_narrator_hears_the_user] OK")


def test_the_view_keeps_voices_and_lines() -> None:
    vm = ViewModel("s1")
    vm.apply(
        Event(
            "narrator", "narrator", "Narrator", data={"voices": ["sports", "nature"]}
        ),
        force=True,
    )
    lines = [
        {"voice": "sports", "text": "GOAL"},
        {"voice": "nature", "text": "Remarkable."},
    ]
    vm.apply(
        Event("story", "narrator", "Narrator", data={"text": "x", "lines": lines}),
        force=True,
    )
    vm.apply(
        Event("story", "narrator", "Narrator", data={"text": "an old entry"}),
        force=True,
    )
    out = vm.session_json()
    assert out["narrator_voices"] == ["sports", "nature"]
    assert out["story"][0]["lines"] == lines and "lines" not in out["story"][1]
    back = ViewModel.from_state(json.loads(json.dumps(vm.to_state(), default=str)))
    assert back.session_json()["narrator_voices"] == ["sports", "nature"]
    print("[the_view_keeps_voices_and_lines] OK")


async def test_the_story_tab_changes_the_voices(tmp_path: Path) -> None:
    class _Narrator:
        def __init__(self) -> None:
            self.voices = ["cynic"]

        def set_voices(self, choice: list[str]) -> list[str]:
            self.voices = voices.resolve(choice)
            return self.voices

    with isolated(tmp_path):
        manager = _FakeManager()
        active = manager.add_running("s1")
        hub = WebHub(manager, PromptBroker(), mode="serve", server_info={})
        conn = Connection(None)  # type: ignore[arg-type]
        conn.session_id = "s1"
        try:
            await hub.handle(conn, {"t": "narrator_voices", "voices": ["zoomer"]})
            raise AssertionError("changed the voices of a session without a narrator")
        except CommandError as e:
            assert "only talks while a session runs" in str(e)
        active.narrator = _Narrator()  # type: ignore[attr-defined]
        out = await hub.handle(
            conn, {"t": "narrator_voices", "voices": ["zoomer", "bard"]}
        )
        assert out == {"voices": ["zoomer", "bard"]}
        for bad, why in (
            ({"voices": "zoomer"}, "Pick one"),
            ({"voices": ["pirate"]}, "no narrator voice"),
        ):
            try:
                await hub.handle(conn, {"t": "narrator_voices", **bad})
                raise AssertionError(f"accepted {bad}")
            except CommandError as e:
                assert why in str(e), e
    print("[the_story_tab_changes_the_voices] OK")


def test_your_own_voices(tmp_path: Path) -> None:
    good = tmp_path / "voices.json"
    good.write_text(
        json.dumps(
            {
                "pirate": {
                    "name": "Pirate",
                    "blurb": "Arr",
                    "style": "A pirate captain narrating the voyage.",
                },
                "BAD ID!": {"name": "x", "style": "y"},
                "nostyle": {"name": "No Style"},
            }
        ),
        encoding="utf-8",
    )
    saved = CONFIG.narrator_voices_file
    try:
        object.__setattr__(CONFIG, "narrator_voices_file", str(good))
        voices.all_voices.cache_clear()
        have = voices.all_voices()
        assert "pirate" in have and "nostyle" not in have and len(have) == 11
        assert voices.resolve("pirate+cynic") == ["pirate", "cynic"]
        assert any(v["id"] == "pirate" for v in voices.catalog())
        broken = tmp_path / "broken.json"
        broken.write_text("{not json", encoding="utf-8")
        object.__setattr__(CONFIG, "narrator_voices_file", str(broken))
        voices.all_voices.cache_clear()
        assert len(voices.all_voices()) == 10  # the built-ins still work
    finally:
        object.__setattr__(CONFIG, "narrator_voices_file", saved)
        voices.all_voices.cache_clear()
    print("[your_own_voices] OK")


def test_the_session_keeps_its_voices(tmp_path: Path) -> None:
    with isolated(tmp_path):
        session = Session.create("voices")
        session.data.narrator_voices = ["mission", "haiku"]
        session.save()
        assert Session.load(session.session_id).data.narrator_voices == [
            "mission",
            "haiku",
        ]
    print("[the_session_keeps_its_voices] OK")


async def _async_tests(root: Path) -> None:
    await test_the_narrator_speaks_in_its_voices()
    (root / "hub").mkdir()
    await test_the_story_tab_changes_the_voices(root / "hub")


def main() -> int:
    root = Path(tempfile.mkdtemp(prefix="tg-voices-"))
    test_the_ten_voices()
    test_choosing_voices()
    test_a_duo_is_split_by_speaker()
    test_the_narrator_hears_the_user()
    test_the_view_keeps_voices_and_lines()
    asyncio.run(_async_tests(root))
    for name, fn in (
        ("own", test_your_own_voices),
        ("session", test_the_session_keeps_its_voices),
    ):
        (root / name).mkdir()
        fn(root / name)
    print("\nAll narrator voice tests passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
