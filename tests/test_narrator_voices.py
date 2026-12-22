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
from tests.fakes import FakeManager
from tests.helpers import isolated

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
    one = voices.system_prompt("noir")
    assert (
        "Detective" in one
        and "noir" in one.lower()
        and "Only what the events show" in one
    )
    duo = voices.system_prompt("sports", "nature")
    assert "You are Commentator" in duo and "Your co-host -- Naturalist" in duo
    assert "never write your co-host's lines" in duo and "hushed" in duo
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


def test_a_name_label_is_stripped() -> None:
    """The UI shows who speaks; a model that starts with its own name anyway
    loses the label (not someone else's name, which is part of the line)."""
    assert voices.strip_label("Commentator: AND IT'S IN!", "sports") == "AND IT'S IN!"
    haiku = "**Haiku Poet:** Empty folder waits\nspring has not yet come"
    assert (
        voices.strip_label(haiku, "haiku")
        == "Empty folder waits\nspring has not yet come"
    )
    assert (
        voices.strip_label("Detective: not my name", "sports")
        == "Detective: not my name"
    )
    assert voices.strip_label("  just the line  ", "sports") == "just the line"
    print("[a_name_label_is_stripped] OK")


async def test_a_duo_takes_turns_in_their_own_conversations() -> None:
    """Two voices, two model conversations: each step one speaks -- about
    what's new, and to what its co-host just said -- from its own context
    (cached by the server as its own conversation)."""
    calls: list[dict[str, Any]] = []
    replies = iter(
        [
            "The workspace was empty. It always is.",
            "Coach: And THAT'S OKAY, team!",
            "Then the files came, like rain on a Tuesday.",
            "Files arrive now / the empty folder fills up / spring, at last, has come",
        ]
    )

    class _Model:
        async def chat(self, messages: list, **kwargs: Any) -> dict[str, Any]:
            calls.append(
                {"messages": messages, "conversation": kwargs.get("conversation")}
            )
            return {"content": next(replies), "reasoning": "thinking it over"}

    saved = narrator_module.LLM
    narrator_module.LLM = _Model()  # type: ignore[assignment]
    token = SESSION_ID.set("s-duo")
    seen = BUS.subscribe()
    chosen: list[list[str]] = []
    try:
        n = narrator_module.StoryNarrator(
            session_id="s-duo", voices=["noir", "coach"], on_voices=chosen.append
        )

        async def step(tool: str) -> None:
            n._take(Event("tool_call", "e1", "EngineWorker", data={"tool": tool}))
            await n._narrate()

        await step("list_workspace")
        await step("write_workspace")
        await step("exec_workspace")
        noir1, coach1, noir2 = calls
        assert "You are Detective" in noir1["messages"][0]["content"]
        assert "You are Coach" in coach1["messages"][0]["content"]
        assert noir1["conversation"] == noir2["conversation"] != coach1["conversation"]
        # What's new (not what the Detective already covered), and its line.
        heard = coach1["messages"][-1]["content"]
        assert "write_workspace" in heard and "list_workspace" not in heard
        assert (
            'Your co-host, Detective, just said: "The workspace was empty. It always is."'
            in heard
        )
        # The Detective's conversation goes on from its first turn -- its
        # reasoning kept, so the server's cache matches.
        assert [m["role"] for m in noir2["messages"]] == [
            "system",
            "user",
            "assistant",
            "user",
        ]
        assert (
            noir2["messages"][2]["content"] == "The workspace was empty. It always is."
        )
        assert noir2["messages"][2]["reasoning_content"] == "thinking it over"
        assert (
            'Coach, just said: "And THAT\'S OKAY, team!"'
            in noir2["messages"][-1]["content"]
        )
        # A new cast: the narrator opens, in a conversation of its own.
        assert n.set_voices(["haiku"]) == ["haiku"] and chosen == [["haiku"]]
        await step("complete")
        solo = calls[-1]
        assert (
            "You narrate, live" in solo["messages"][0]["content"]
            and len(solo["messages"]) == 2
        )
        assert solo["conversation"].startswith("narrator-haiku")
        events = []
        while not seen.empty():
            e = seen.get_nowait()
            if e.session_id == "s-duo":  # not another test's session
                events.append(e)
        stories = [e for e in events if e.kind == "story"]
        assert [e.data["lines"][0]["voice"] for e in stories] == [
            "noir",
            "coach",
            "noir",
            "haiku",
        ]
        assert stories[1].data["text"] == "And THAT'S OKAY, team!"  # its label stripped
        assert all(e.data["voices"] == ["noir", "coach"] for e in stories[:3])
        assert [e.data["voices"] for e in events if e.kind == "narrator"] == [["haiku"]]
        assert all(e.session_id == "s-duo" for e in stories)
    finally:
        narrator_module.LLM = saved
        BUS.unsubscribe(seen)
        SESSION_ID.reset(token)
    print("[a_duo_takes_turns_in_their_own_conversations] OK")


def test_a_long_conversation_keeps_its_story() -> None:
    """Past 80% of its budget, a voice's older turns condense to the lines
    said in them -- its own and its co-host's -- and only the events and
    reasoning go: at turn 100 it still knows what was said at turn 1."""
    c = narrator_module._Conversation()
    for i in range(30):
        c.turns.append(
            {
                "user": {"role": "user", "content": "events " * 500},
                "assistant": {
                    "role": "assistant",
                    "content": f"line {i}",
                    "reasoning_content": "r" * 2000,
                },
                "heard": f"co {i}",
                "said": f"line {i}",
            }
        )
    narrator_module._condense(c, "Coach")
    assert len(c.turns) == 10 and c.turns[0]["said"] == "line 20"
    assert c.transcript[:4] == [
        "Coach: co 0",
        "You: line 0",
        "Coach: co 1",
        "You: line 1",
    ]
    assert c.transcript[-1] == "You: line 19" and len(c.transcript) == 40
    messages = c.messages("SYSTEM", {"role": "user", "content": "now"})
    assert len(messages) == 1 + 1 + 20 + 1
    story = messages[1]["content"]
    assert (
        story.startswith("The story so far")
        and "You: line 0" in story
        and "events events" not in story  # the old event lists are gone
    )
    # A transcript past half the budget loses its oldest lines, not its newest.
    big = narrator_module._Conversation(
        transcript=[f"You: {i} " + "x" * 1000 for i in range(300)]
    )
    narrator_module._condense(big, None)
    assert (
        sum(len(line) for line in big.transcript) // 4 <= narrator_module._budget() // 2
    )
    assert big.transcript[-1].startswith("You: 299")
    print("[a_long_conversation_keeps_its_story] OK")


async def test_the_server_count_triggers_condensing() -> None:
    calls: list[list[dict[str, Any]]] = []

    class _Model:
        async def chat(self, messages: list, **_kwargs: Any) -> dict[str, Any]:
            calls.append(messages)
            n = len(calls)
            # The 12th reply reports the conversation nearly full.
            tokens = int(narrator_module._budget() * 0.9) if n == 12 else 1_000 * n
            return {
                "content": f"line {n}",
                "usage": {"prompt_tokens": tokens, "completion_tokens": 50},
            }

    saved = narrator_module.LLM
    narrator_module.LLM = _Model()  # type: ignore[assignment]
    seen = BUS.subscribe()
    try:
        n = narrator_module.StoryNarrator(session_id=None, voices=["cynic"])
        for i in range(13):
            n._take(Event("tool_call", "e1", "EngineWorker", data={"tool": f"t{i}"}))
            await n._narrate()
        before, after = calls[11], calls[12]
        assert len(before) == 1 + 22 + 1, "12 turns kept in full until then"
        assert after[1]["content"].startswith("The story so far")
        assert (
            "You: line 1" in after[1]["content"]
            and "You: line 2" in after[1]["content"]
        )
        assert len(after) == 1 + 1 + 20 + 1, (
            "the last 10 turns in full, then the new one"
        )
        # Every call is logged like an agent's, for Stats and the server's
        # deep-context numbers.
        logged = []
        while not seen.empty():
            e = seen.get_nowait()
            if e.kind == "llm_call" and e.agent_id == "narrator":
                logged.append(e)
        assert len(logged) == 13 and all(e.agent_id == "narrator" for e in logged)
        assert (
            logged[0].agent_name == "Narrator: Cynic"
            and logged[0].data["voice"] == "cynic"
        )
        assert logged[11].data["condensed"] and not logged[10].data["condensed"]
        assert logged[11].data["prompt_tokens"] == int(narrator_module._budget() * 0.9)
        assert (
            logged[12].data["transcript_lines"] == 2
            and logged[12].data["turns_kept"] == 11
        )
    finally:
        BUS.unsubscribe(seen)
        narrator_module.LLM = saved
    print("[the_server_count_triggers_condensing] OK")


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


def test_the_narrator_ignores_its_own_calls() -> None:
    """Its calls' llm_call records are its own output: taken as news, every
    session's end got a closing narration about "Narrator: Cynic: llm_call"."""
    n = narrator_module.StoryNarrator(session_id=None, voices=["cynic"])
    n._take(Event("llm_call", "narrator", "Narrator: Cynic", data={"voice": "cynic"}))
    n._take(Event("story", "narrator", "Narrator", data={"text": "x"}))
    assert n._new == 0 and not n._untold()
    n._take(Event("tool_call", "w1", "Dev", data={"tool": "write_file"}))
    assert n._new == 1 and n._untold()
    print("[the_narrator_ignores_its_own_calls] OK")


def _context_error() -> Exception:
    import httpx
    from openai import BadRequestError

    request = httpx.Request("POST", "http://x/v1/chat/completions")
    return BadRequestError(
        "the request exceeds the available context size",
        response=httpx.Response(400, request=request),
        body={"error": {"type": "exceed_context_size_error"}},
    )


async def test_a_refused_context_condenses_and_retries() -> None:
    """A server that says the conversation is too long (sooner than the
    narrator counted) gets it condensed and asked again, once -- before,
    that voice was refused every 30 s for the rest of the session. Another
    kind of failure loses nothing: the events go to the next narration."""
    calls: list[list[dict[str, Any]]] = []
    fail: list[str] = ["context"]

    class _Model:
        async def chat(self, messages: list, **_kwargs: Any) -> dict[str, Any]:
            calls.append(list(messages))
            if fail:
                kind = fail.pop()
                raise _context_error() if kind == "context" else RuntimeError("hiccup")
            return {
                "content": "Still here.",
                "usage": {"prompt_tokens": 900, "completion_tokens": 9},
            }

    saved = narrator_module.LLM
    narrator_module.LLM = _Model()  # type: ignore[assignment]
    seen = BUS.subscribe()
    try:
        n = narrator_module.StoryNarrator(session_id=None, voices=["cynic"])
        conv = n._contexts.setdefault(("cynic", None), narrator_module._Conversation())
        for i in range(12):
            conv.turns.append(
                {
                    "user": {"role": "user", "content": "events " * 50},
                    "assistant": {"role": "assistant", "content": f"line {i}"},
                    "heard": None,
                    "said": f"line {i}",
                }
            )
        n._take(Event("tool_call", "e1", "Dev", data={"tool": "write_file"}))
        await n._narrate()
        refused, retried = calls
        assert len(refused) == 1 + 24 + 1
        assert retried[1]["content"].startswith("The story so far")
        assert "You: line 0" in retried[1]["content"] and len(retried) < len(refused)
        assert conv.turns[-1]["said"] == "Still here."
        logged = []
        while not seen.empty():
            e = seen.get_nowait()
            if e.kind == "llm_call" and e.agent_id == "narrator":
                logged.append(e)
        assert len(logged) == 1 and logged[0].data["condensed"] is True

        fail.append("other")
        n._take(Event("tool_call", "e1", "Dev", data={"tool": "exec_code"}))
        try:
            await n._narrate()
        except RuntimeError:
            pass
        else:
            raise AssertionError("the failure was swallowed")
        assert n._new == 1 and n._fresh()[-1].data.get("tool") == "exec_code"
    finally:
        BUS.unsubscribe(seen)
        narrator_module.LLM = saved
    print("[a_refused_context_condenses_and_retries] OK")


def test_the_condensing_point_leaves_room_for_the_reply() -> None:
    """A server counts the room a reply may take against its window: the
    conversation condenses before prompt + reply room passes it."""
    saved = (
        CONFIG.ctx_window_tokens,
        CONFIG.narrator_context_tokens,
        CONFIG.max_output_tokens,
    )
    cases = [
        # window, narrator budget, reply room -> condenses at
        (128000, 262144, 32768, 96000),  # the reply's room decides
        (262144, 262144, 32768, 209715),  # 80% decides
        (8192, 262144, 32768, 6144),  # a small window: a quarter for the reply
        (128000, 262144, 0, 102400),  # no reply limit sent
    ]
    try:
        for window, narrator, reply, expected in cases:
            object.__setattr__(CONFIG, "ctx_window_tokens", window)
            object.__setattr__(CONFIG, "narrator_context_tokens", narrator)
            object.__setattr__(CONFIG, "max_output_tokens", reply)
            got = narrator_module._condense_at()
            assert got == expected, (window, narrator, reply, got)
    finally:
        object.__setattr__(CONFIG, "ctx_window_tokens", saved[0])
        object.__setattr__(CONFIG, "narrator_context_tokens", saved[1])
        object.__setattr__(CONFIG, "max_output_tokens", saved[2])
    print("[the_condensing_point_leaves_room_for_the_reply] OK")


def test_recent_turns_are_kept_by_size() -> None:
    """A thinking model's turns are big: the newest turns kept whole are
    the ones that fit in a quarter of the budget (at most 10), so the
    condensed conversation isn't over the line again at once."""
    c = narrator_module._Conversation()
    for i in range(8):
        c.turns.append(
            {
                "user": {"role": "user", "content": "events"},
                "assistant": {
                    "role": "assistant",
                    "content": f"line {i}",
                    "reasoning_content": "r" * 40_000,  # ~10k tokens
                },
                "heard": None,
                "said": f"line {i}",
            }
        )
    budget = narrator_module._budget()
    assert narrator_module._condense(c, None)
    kept = sum(narrator_module._turn_tokens(t) for t in c.turns)
    assert kept <= narrator_module.KEEP_SHARE * budget, (kept, budget)
    assert c.turns and c.turns[-1]["said"] == "line 7"
    assert c.transcript[0] == "You: line 0"
    print("[recent_turns_are_kept_by_size] OK")


def test_stats_count_the_narrator() -> None:
    from taskgenie.stats import StatsAccumulator, to_dict

    acc = StatsAccumulator()
    rows = [
        {
            "kind": "spawn",
            "agent_id": "w1",
            "agent_name": "Dev",
            "data": {"role_type": "worker"},
        },
        {
            "kind": "llm_call",
            "agent_id": "w1",
            "agent_name": "Dev",
            "data": {
                "prompt_tokens": 1000,
                "completion_tokens": 100,
                "duration_ms": 2000,
                "queued_ms": 0,
            },
        },
        {
            "kind": "llm_call",
            "agent_id": "narrator",
            "agent_name": "Narrator: Cynic",
            "data": {
                "voice": "cynic",
                "prompt_tokens": 180_000,
                "cached_tokens": 179_000,
                "completion_tokens": 200,
                "duration_ms": 4000,
                "queued_ms": 1000,
            },
        },
        {
            "kind": "llm_call",
            "agent_id": "narrator",
            "agent_name": "Narrator: Cynic",
            "data": {
                "voice": "cynic",
                "prompt_tokens": 5_000,
                "completion_tokens": 100,
                "duration_ms": 1000,
                "queued_ms": 0,
                "condensed": True,
            },
        },
    ]
    for row in rows:
        acc.feed(row)
    out = to_dict(acc.result())
    assert out["llm_calls_total"] == 3 and out["prompt_tokens_total"] == 186_000
    assert list(out["agents"]) == ["w1"], "the narrator isn't an agent row"
    assert out["narrator_calls"] == 2 and out["narrator_deepest_prompt"] == 180_000
    assert out["narrator_cached_tokens"] == 179_000 and out["narrator_condenses"] == 1
    assert out["narrator_model_seconds"] == 4.0  # generating, not waiting for a slot
    print("[stats_count_the_narrator] OK")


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
        Event(
            "story",
            "narrator",
            "Narrator",
            data={"text": "x", "lines": lines, "voices": ["sports", "nature"]},
        ),
        force=True,
    )
    vm.apply(
        Event("story", "narrator", "Narrator", data={"text": "an old entry"}),
        force=True,
    )
    out = vm.session_json()
    assert out["narrator_voices"] == ["sports", "nature"]
    assert out["story"][0]["lines"] == lines and "lines" not in out["story"][1]
    assert out["story"][0]["voices"] == ["sports", "nature"]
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
        manager = FakeManager()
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


async def test_switched_off_the_narrator_is_silent() -> None:
    """Off (the Story tab's switch): the call it's making stops, no more are
    made, not even a closing one -- on again, it tells what happens from
    then on, not what it missed."""
    prompts: list[str] = []
    asked, answer = asyncio.Event(), asyncio.Event()

    class _Model:
        async def chat(self, messages: list, **_kwargs: Any) -> dict[str, Any]:
            prompts.append(messages[-1]["content"])
            asked.set()
            await answer.wait()
            return {"content": "It goes on."}

    def happens(*tools: str) -> None:
        for tool in tools:
            BUS.publish(Event("tool_call", "e1", "Engineer", data={"tool": tool}))

    async def until_asked() -> None:
        await asyncio.wait_for(asked.wait(), 10)
        asked.clear()

    saved = narrator_module.LLM
    narrator_module.LLM = _Model()  # type: ignore[assignment]
    token = SESSION_ID.set("s-switch")
    seen = BUS.subscribe()
    kept: list[bool] = []
    n = narrator_module.StoryNarrator(
        session_id="s-switch", voices=["cynic"], on_switch=kept.append
    )
    try:
        await n.start()
        await asyncio.sleep(0)  # (its loop subscribes)
        happens("hire", "assign", "await_results")
        await until_asked()  # it's talking...
        assert n.set_on(False) is False and n.set_on(False) is False
        answer.set()
        happens("read_file", "write_file", "exec_code")
        await asyncio.sleep(1.3)  # (its loop looks once a second)
        assert len(prompts) == 1, "it went on narrating"

        n.set_on(True)
        await asyncio.sleep(0)
        happens("write_workspace", "review", "complete")
        await until_asked()
        assert "write_workspace" in prompts[1] and "exec_code" not in prompts[1]
        n.set_on(False)
        happens("fire", "fire", "fire")
        await n.stop(final=True)
        assert len(prompts) == 2, "a closing entry from a narrator that's off"
        assert kept == [False, True, False]
        said = []
        while not seen.empty():
            e = seen.get_nowait()
            if e.session_id == "s-switch" and e.kind in ("story", "narrator"):
                said.append(e.data.get("on", e.kind))
        assert said in ([True, False, True, "story", False], [True, False, True, False])
    finally:
        n.set_on(False)
        narrator_module.LLM = saved
        BUS.unsubscribe(seen)
        SESSION_ID.reset(token)
    print("[switched_off_the_narrator_is_silent] OK")


async def test_a_paused_session_isnt_narrated() -> None:
    """The narrator went on calling the model while its session was paused
    (to leave the model free, say, to restart its server): the call it's
    making stops, no more are made, and the story goes on after, with what
    happened just before the pause."""
    prompts: list[str] = []
    asked, answer = asyncio.Event(), asyncio.Event()

    class _Model:
        async def chat(self, messages: list, **_kwargs: Any) -> dict[str, Any]:
            prompts.append(messages[-1]["content"])
            asked.set()
            await answer.wait()
            return {"content": "It goes on."}

    def happens(*tools: str) -> None:
        for tool in tools:
            BUS.publish(Event("tool_call", "e1", "Engineer", data={"tool": tool}))

    async def until_asked() -> None:
        await asyncio.wait_for(asked.wait(), 10)
        asked.clear()

    saved = narrator_module.LLM
    narrator_module.LLM = _Model()  # type: ignore[assignment]
    token = SESSION_ID.set("s-hold")
    n = narrator_module.StoryNarrator(session_id="s-hold", voices=["cynic"])
    try:
        await n.start()
        await asyncio.sleep(0)  # (its loop subscribes)
        happens("hire", "assign", "await_results")
        await until_asked()  # it's talking...
        n.hold(True)
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        assert n._talking is None, "its call went on"
        answer.set()
        happens("read_file", "write_file", "exec_code")
        await asyncio.sleep(1.3)  # (its loop looks once a second)
        assert len(prompts) == 1 and n._task is not None and not n._task.done()

        n.hold(False)
        await until_asked()
        assert "await_results" in prompts[1] and "exec_code" in prompts[1]
        n.hold(True)
        happens("fire", "fire", "fire")
        await n.stop(final=True)
        assert len(prompts) == 2, "a closing entry while paused"
    finally:
        n.set_on(False)
        narrator_module.LLM = saved
        SESSION_ID.reset(token)
    print("[a_paused_session_isnt_narrated] OK")


async def test_the_story_tab_switches_the_narrator(tmp_path: Path) -> None:
    """The switch, from the browser's command to the session's file: what was
    chosen holds for the session's next run, whatever TASKGENIE_NARRATOR says."""
    n = narrator_module.StoryNarrator(session_id="s1", voices=["cynic"], on=False)
    await n.start()  # off: it starts nothing
    assert n._task is None
    with isolated(tmp_path):
        manager = FakeManager()
        manager.add_running("s1").narrator = n  # type: ignore[attr-defined]
        hub = WebHub(manager, PromptBroker(), mode="serve", server_info={})
        conn = Connection(None)  # type: ignore[arg-type]
        conn.session_id = "s1"
        try:
            assert await hub.handle(conn, {"t": "narrator_on", "on": True}) == {
                "on": True
            }
            assert n.on and n._task is not None
            assert await hub.handle(conn, {"t": "narrator_on", "on": False}) == {
                "on": False
            }
            assert not n.on and n._task is None
            try:
                await hub.handle(conn, {"t": "narrator_on", "on": "yes"})
                raise AssertionError("took 'yes' for on")
            except CommandError as e:
                assert "on or off" in str(e), e
        finally:
            n.set_on(False)
        session = Session.create("switch")
        assert session.data.narrator_on is None  # never switched: the setting's
        session.data.narrator_on = False
        session.save()
        assert Session.load(session.session_id).data.narrator_on is False

    vm = ViewModel("s1")
    assert vm.session_json()["narrator_on"] is False
    for on in (True, False):
        event = Event("narrator", "narrator", "Narrator")
        event.data = {"voices": ["cynic"], "on": on}
        vm.apply(event, force=True)
        assert vm.session_json()["narrator_on"] is on
    print("[the_story_tab_switches_the_narrator] OK")


async def _async_tests(root: Path) -> None:
    await test_a_duo_takes_turns_in_their_own_conversations()
    await test_the_server_count_triggers_condensing()
    await test_a_refused_context_condenses_and_retries()
    (root / "hub").mkdir()
    await test_the_story_tab_changes_the_voices(root / "hub")
    await test_switched_off_the_narrator_is_silent()
    await test_a_paused_session_isnt_narrated()
    (root / "switch").mkdir()
    await test_the_story_tab_switches_the_narrator(root / "switch")


def main() -> int:
    root = Path(tempfile.mkdtemp(prefix="tg-voices-"))
    test_the_ten_voices()
    test_choosing_voices()
    test_a_name_label_is_stripped()
    test_a_long_conversation_keeps_its_story()
    test_the_narrator_ignores_its_own_calls()
    test_the_condensing_point_leaves_room_for_the_reply()
    test_recent_turns_are_kept_by_size()
    test_the_narrator_hears_the_user()
    test_stats_count_the_narrator()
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
