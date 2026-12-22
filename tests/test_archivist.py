"""The Archivist: what it is sent, what a summary keeps (the task, the user's
and the manager's words, the recent turns), and what it does when the model
fails or the history is too long for it.

When an agent compacts at all: `tests/test_compaction.py`; an agent's own
summary of itself: `tests/test_self_compaction.py`.

Standalone: `python -m tests.test_archivist`. No model is used.
"""

from __future__ import annotations

import asyncio
import re
import sys
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

from taskgenie import archivist as archivist_module
from taskgenie.archivist import (
    STANDING_MARKER,
    CompactionSkipped,
    _latest_instruction,
    _plan,
    _safe_recent_keep,
    _splice,
    _standing_messages,
    compact_messages,
)
from taskgenie.config import CONFIG
from taskgenie.prompts import CUT_OFF_NUDGE, NO_TOOL_CALL_NUDGE
from tests.fakes import FakeStream, chunk, client_with
from tests.helpers import never_answered, restore_config, set_config

# -- the middle becomes a summary ---------------------------------------------------


class _SummaryLLM:
    """Mock LLM that returns a fixed summary paragraph."""

    def __init__(self, summary: str = "the agent did stuff and wrote files") -> None:
        self.summary = summary
        self.last_input: list[dict] | None = None

    async def model_name(self) -> str:
        return "summary-mock"

    async def chat(self, messages, tools=None, **_kwargs):
        self.last_input = messages
        return {"content": self.summary, "tool_calls": [], "usage": {}}


async def test_archivist_compacts_middle_messages() -> None:
    """Archivist preserves system + task + recent N; collapses middle to one
    [archived summary] message."""
    msgs = [
        {"role": "system", "content": "You are W."},
        {"role": "user", "content": "Build the thing."},
    ]
    for i in range(20):
        msgs.append({"role": "assistant", "content": f"step {i}"})
        msgs.append({"role": "tool", "tool_call_id": f"t{i}", "content": f"result {i}"})

    fake = _SummaryLLM(summary="built half the thing; created foo.py, bar.py")
    original_llm = archivist_module.LLM
    archivist_module.LLM = fake
    try:
        new_msgs = await archivist_module.compact_messages(
            "Worker", msgs, keep_recent=6
        )
    finally:
        archivist_module.LLM = original_llm

    # Structure: system, task, summary, then last 6.
    assert new_msgs[0] == msgs[0]
    assert new_msgs[1] == msgs[1]
    assert new_msgs[2]["role"] == "user"
    assert "[archived summary" in new_msgs[2]["content"]
    assert "built half the thing" in new_msgs[2]["content"]
    assert new_msgs[-6:] == msgs[-6:]
    # And the total shrank.
    assert len(new_msgs) < len(msgs)
    print("[archivist_compacts_middle_messages] OK")


class _FailingLLM:
    async def model_name(self) -> str:
        return "fail-mock"

    async def chat(self, messages, tools=None, **_kwargs):
        raise RuntimeError("simulated LLM failure")


async def test_archivist_noop_for_short_history() -> None:
    """If there's nothing meaningful to compact, `compact_messages`
    raises `CompactionSkipped` (round 3 distinguishes this from a
    transient failure so the floor advances appropriately).
    """
    from taskgenie.archivist import CompactionSkipped

    msgs = [
        {"role": "system", "content": "..."},
        {"role": "user", "content": "task"},
        {"role": "assistant", "content": "done"},
    ]
    # LLM should never be called for a no-op compaction.
    original_llm = archivist_module.LLM
    archivist_module.LLM = _FailingLLM()  # would raise if invoked
    raised = False
    try:
        try:
            await archivist_module.compact_messages("W", msgs, keep_recent=6)
        except CompactionSkipped:
            raised = True
    finally:
        archivist_module.LLM = original_llm
    assert raised, "expected CompactionSkipped"
    print("[archivist_noop_for_short_history] OK")


async def test_archivist_falls_back_on_llm_failure() -> None:
    """Round 3 changed the API: instead of silently returning unchanged
    messages on LLM failure, `compact_messages` raises
    `CompactionTransientFailure` so the caller (`_maybe_compact`) can
    distinguish "transient blip, retry next threshold" from a
    structural no-op and avoid advancing the compaction-floor for
    transient failures.
    """
    from taskgenie.archivist import CompactionTransientFailure

    msgs = [
        {"role": "system", "content": "..."},
        {"role": "user", "content": "task"},
        *[{"role": "assistant", "content": f"step {i}"} for i in range(10)],
    ]
    original_llm = archivist_module.LLM
    archivist_module.LLM = _FailingLLM()
    raised = False
    try:
        try:
            await archivist_module.compact_messages("W", msgs, keep_recent=2)
        except CompactionTransientFailure as e:
            raised = True
            assert "simulated LLM failure" in str(e), e
    finally:
        archivist_module.LLM = original_llm
    assert raised, "expected CompactionTransientFailure"
    print("[archivist_falls_back_on_llm_failure] OK")


# Archivist slice boundary -- snap forward so recent band never starts
# with a `tool` whose matching assistant is in the summarised middle.
def test_archivist_snaps_recent_off_tool_boundary() -> None:
    # [s, u, assistant(tc), tool] -- keep_recent=1 would land on tool,
    # snap to 2 to include the assistant.
    messages = [
        {"role": "system", "content": "s"},
        {"role": "user", "content": "u"},
        {
            "role": "assistant",
            "content": "a",
            "tool_calls": [
                {
                    "id": "x",
                    "type": "function",
                    "function": {"name": "f", "arguments": "{}"},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "x", "content": "t"},
    ]
    assert _safe_recent_keep(messages, 1) == 2, "should snap to include assistant"

    # Multiple tool replies after one assistant: snap past all of them.
    messages = [
        {"role": "system", "content": "s"},
        {"role": "user", "content": "u"},
        {
            "role": "assistant",
            "content": "a",
            "tool_calls": [
                {
                    "id": "x",
                    "type": "function",
                    "function": {"name": "f", "arguments": "{}"},
                },
                {
                    "id": "y",
                    "type": "function",
                    "function": {"name": "g", "arguments": "{}"},
                },
                {
                    "id": "z",
                    "type": "function",
                    "function": {"name": "h", "arguments": "{}"},
                },
            ],
        },
        {"role": "tool", "tool_call_id": "x", "content": "1"},
        {"role": "tool", "tool_call_id": "y", "content": "2"},
        {"role": "tool", "tool_call_id": "z", "content": "3"},
    ]
    assert _safe_recent_keep(messages, 2) == 4, "should snap back to assistant"

    # When the recent band already starts with assistant, no change.
    assert _safe_recent_keep(messages, 4) == 4

    print("[archivist_snaps_recent_off_tool_boundary] OK")


class _UnreachableLLM:
    """Mock LLM that fails the test if called. Used in tests where the
    expected path skips the LLM entirely."""

    async def model_name(self) -> str:
        return "unreachable"

    async def chat(self, messages, tools=None, **_kwargs):
        raise AssertionError(
            "archivist LLM should NOT be called when the history can't "
            "be safely compacted; expected an early-return path"
        )


async def test_archivist_raises_skipped_when_safe_recent_eats_middle() -> None:
    """Degenerate alternation: snap pushes recent so far forward that
    `len(messages) <= adjusted_keep + 2` -- raise Skipped without ever
    invoking the LLM."""
    msgs = [
        {"role": "system", "content": "s"},
        {"role": "user", "content": "u"},
        # 2 assistant(tc)/tool pairs -- after snap keep_recent grows to 4
        # which is >= len(msgs) - 2.
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": "t0",
                    "type": "function",
                    "function": {"name": "x", "arguments": "{}"},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "t0", "content": "ok"},
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": "t1",
                    "type": "function",
                    "function": {"name": "x", "arguments": "{}"},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "t1", "content": "ok"},
    ]
    original = archivist_module.LLM
    archivist_module.LLM = _UnreachableLLM()
    try:
        try:
            await compact_messages("W", msgs, keep_recent=3)
        except CompactionSkipped:
            pass
        else:
            raise AssertionError(
                "expected CompactionSkipped for degenerate alternation"
            )
    finally:
        archivist_module.LLM = original
    print("[archivist_raises_skipped_when_safe_recent_eats_middle] OK")


async def test_archivist_raises_skipped_when_original_task_has_tool_calls() -> None:
    msgs = [
        {"role": "system", "content": "s"},
        # First non-system is assistant WITH tool_calls -- compaction
        # would orphan the tool_call_ids.
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": "t0",
                    "type": "function",
                    "function": {"name": "x", "arguments": "{}"},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "t0", "content": "r"},
        *[{"role": "assistant", "content": f"step {i}"} for i in range(10)],
    ]
    original = archivist_module.LLM
    archivist_module.LLM = _UnreachableLLM()
    try:
        try:
            await compact_messages("W", msgs, keep_recent=2)
        except CompactionSkipped as e:
            assert "tool_call" in str(e).lower(), e
        else:
            raise AssertionError(
                "expected CompactionSkipped for assistant-with-tool_calls task"
            )
    finally:
        archivist_module.LLM = original
    print("[archivist_raises_skipped_when_original_task_has_tool_calls] OK")


# -- instructions are kept word for word --------------------------------------------


def _ws_turn(i: int) -> list[dict[str, Any]]:
    return [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": f"a{i}",
                    "type": "function",
                    "function": {"name": "list_workspace", "arguments": "{}"},
                }
            ],
        },
        {"role": "tool", "tool_call_id": f"a{i}", "content": "x"},
    ]


async def _compact_with_fake_archivist(
    messages: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    async def fake_chat(messages, tools=None, **_kwargs):
        return {"content": "Summary: did some work.", "tool_calls": []}

    original = archivist_module.LLM
    archivist_module.LLM = SimpleNamespace(chat=fake_chat)
    try:
        return await archivist_module.compact_messages("CEO", messages, keep_recent=3)
    finally:
        archivist_module.LLM = original


# Compaction could drop the current instruction.
async def test_compaction_pins_latest_instruction() -> None:
    msgs: list[dict[str, Any]] = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "ORIGINAL TASK: build a game"},
    ]
    for i in range(4):
        msgs += _ws_turn(i)
    msgs.append({"role": "user", "content": "USER FOLLOW-UP: double the ball pits"})
    msgs += _ws_turn(4)
    msgs.append(
        {"role": "user", "content": NO_TOOL_CALL_NUDGE}
    )  # filler, not an instruction
    for i in range(5, 8):
        msgs += _ws_turn(i)

    out = await _compact_with_fake_archivist(msgs)
    summary = out[2]["content"]
    assert summary.startswith("[archived summary of"), summary
    assert "USER FOLLOW-UP: double the ball pits" in summary, summary
    assert NO_TOOL_CALL_NUDGE not in summary
    assert out[1]["content"] == "ORIGINAL TASK: build a game"
    assert never_answered(out) == []
    print("[compaction_pins_latest_instruction] OK")


async def test_pinned_instruction_survives_repeated_compaction() -> None:
    msgs: list[dict[str, Any]] = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "ORIGINAL TASK"},
        {"role": "user", "content": "USER FOLLOW-UP: use pygame"},
    ]
    for i in range(6):
        msgs += _ws_turn(i)
    first = await _compact_with_fake_archivist(msgs)
    assert "USER FOLLOW-UP: use pygame" in first[2]["content"]

    # More work, no new instruction: the pin now lives ONLY inside the
    # previous summary, which is part of the next middle band.
    second_in = list(first)
    for i in range(10, 16):
        second_in += _ws_turn(i)
    second = await _compact_with_fake_archivist(second_in)
    assert "USER FOLLOW-UP: use pygame" in second[2]["content"], second[2]["content"]
    assert second[2]["content"].count("most recent instruction") == 1
    print("[pinned_instruction_survives_repeated_compaction] OK")


async def test_compaction_skips_pin_when_instruction_is_recent() -> None:
    msgs: list[dict[str, Any]] = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "ORIGINAL TASK"},
        {"role": "user", "content": "USER FOLLOW-UP: old request"},
    ]
    for i in range(4):
        msgs += _ws_turn(i)
    msgs.append({"role": "user", "content": "USER FOLLOW-UP: newest request"})
    msgs += _ws_turn(9)

    out = await _compact_with_fake_archivist(msgs)
    assert "kept verbatim" not in out[2]["content"]
    assert out[-3]["content"] == "USER FOLLOW-UP: newest request"
    print("[compaction_skips_pin_when_instruction_is_recent] OK")


def test_mid_run_instructions_survive_compaction() -> None:
    user = (
        "[Message from the user, who is supervising this run]: use Postgres after all"
    )
    boss = "[Message from Eng, your manager (id eng-1)]: ship by Friday"
    peer = "[Message from Bob (id bob-2)]: unrelated chatter"
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": "w"},
        {"role": "user", "content": "build it"},
        {"role": "assistant", "content": "on it"},
        {"role": "user", "content": user},
        {"role": "assistant", "content": "ok"},
        {"role": "user", "content": f"{peer}\n\n{boss}"},
    ]
    messages += [{"role": "assistant", "content": f"step {i}"} for i in range(8)]
    plan = _plan(messages, 3)
    assert plan.standing == [user, boss], plan.standing
    spliced = _splice(plan, "summary", by="self", facts="")
    summary = spliced[2]["content"]
    assert STANDING_MARKER in summary and user in summary and boss in summary
    assert peer not in summary
    # A later compaction carries them forward.
    again = [
        spliced[0],
        spliced[1],
        spliced[2],
        *[{"role": "assistant", "content": f"later {i}"} for i in range(8)],
    ]
    assert _standing_messages(_plan(again, 3).middle) == [user, boss]
    print("[mid_run_instructions_survive_compaction] OK")


def test_compaction_doesnt_pin_a_nudge() -> None:
    """The harness's "your reply was cut off" counted as the agent's latest
    instruction: the user's real one was summarised away."""
    task = "USER FOLLOW-UP: switch the database to Postgres"
    band = [
        {"role": "user", "content": task},
        {"role": "assistant", "content": "On it." * 50},
        {"role": "user", "content": CUT_OFF_NUDGE},
        {"role": "user", "content": NO_TOOL_CALL_NUDGE},
    ]
    assert _latest_instruction(band) == task
    print("[compaction_doesnt_pin_a_nudge] OK")


# -- what it's sent, and what comes back --------------------------------------------


async def test_summary_length_is_left_to_the_model() -> None:
    """No fixed word budget in the archivist's instructions; it's told the
    band size and window instead."""
    seen: dict[str, Any] = {}

    async def spy_chat(messages, tools=None, **_kwargs):
        seen["messages"] = messages
        return {"content": "Summary.", "tool_calls": []}

    msgs: list[dict[str, Any]] = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "TASK"},
    ]
    for i in range(6):
        msgs += _ws_turn(i)
    original = archivist_module.LLM
    archivist_module.LLM = SimpleNamespace(chat=spy_chat)
    try:
        await archivist_module.compact_messages("W", msgs, keep_recent=3)
    finally:
        archivist_module.LLM = original
    system, user = seen["messages"][0]["content"], seen["messages"][1]["content"]
    assert not re.search(r"\b\d+\s*words\b", system + user), "fixed word budget is back"
    assert "paragraph" not in (system + user).lower()
    assert f"{CONFIG.ctx_window_tokens:,}" in user
    print("[summary_length_is_left_to_the_model] OK")


def _history_with_long_report() -> list[dict[str, Any]]:
    msgs: list[dict[str, Any]] = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "TASK"},
    ]
    for i in range(3):
        msgs += _ws_turn(i)
    # A long child report, the kind of thing the old 2,000-char cap cut.
    msgs[4] = {"role": "tool", "tool_call_id": "a1", "content": "R" * 6000 + "END"}
    for i in range(3, 6):
        msgs += _ws_turn(i)
    return msgs


async def _compact_with(chat: Callable[..., Any]) -> list[dict[str, Any]]:
    original = archivist_module.LLM
    archivist_module.LLM = SimpleNamespace(chat=chat)
    try:
        return await archivist_module.compact_messages(
            "W", _history_with_long_report(), keep_recent=3
        )
    finally:
        archivist_module.LLM = original


async def test_archivist_sees_full_messages() -> None:
    transcripts: list[str] = []

    async def chat(messages, tools=None, **_kwargs):
        transcripts.append(messages[1]["content"])
        return {"content": "Summary.", "tool_calls": []}

    await _compact_with(chat)
    assert len(transcripts) == 1
    assert "R" * 6000 + "END" in transcripts[0], "long message was truncated"
    print("[archivist_sees_full_messages] OK")


class _CtxOverflow(Exception):
    code = "context_length_exceeded"


async def test_archivist_falls_back_to_excerpts_on_overflow() -> None:
    transcripts: list[str] = []

    async def chat(messages, tools=None, **_kwargs):
        transcripts.append(messages[1]["content"])
        if len(transcripts) == 1:
            raise _CtxOverflow("prompt too long")
        return {"content": "Summary from excerpts.", "tool_calls": []}

    out = await _compact_with(chat)
    assert len(transcripts) == 2, transcripts
    assert "END" not in transcripts[1], "fallback didn't excerpt"
    assert "R" * archivist_module.FALLBACK_EXCERPT_CHARS in transcripts[1]
    assert "didn't fit your context window" in transcripts[1]
    assert "Summary from excerpts." in out[2]["content"]
    print("[archivist_falls_back_to_excerpts_on_overflow] OK")


async def test_archivist_other_errors_do_not_retry() -> None:
    calls: list[int] = []

    async def chat(messages, tools=None, **_kwargs):
        calls.append(1)
        raise RuntimeError("connection refused")

    try:
        await _compact_with(chat)
        raise AssertionError("expected CompactionTransientFailure")
    except archivist_module.CompactionTransientFailure:
        pass
    assert len(calls) == 1, "non-overflow error triggered the excerpt retry"
    print("[archivist_other_errors_do_not_retry] OK")


async def test_archivist_overflow_even_with_excerpts_is_transient() -> None:
    async def chat(messages, tools=None, **_kwargs):
        raise _CtxOverflow("still too long")

    try:
        await _compact_with(chat)
        raise AssertionError("expected CompactionTransientFailure")
    except archivist_module.CompactionTransientFailure as e:
        assert "excerpts" in e.reason, e.reason
    print("[archivist_overflow_even_with_excerpts_is_transient] OK")


async def test_the_archivist_streams() -> None:
    """Its request is a streamed one: the request timeout then applies between
    pieces, not to a whole summary of a huge history read cold."""
    asked: list[dict[str, Any]] = []

    async def create(**request: Any) -> Any:
        asked.append(request)
        return FakeStream(
            [chunk({"content": "SUM"}), chunk({"content": "MARY"}, "stop")]
        )

    saved = set_config(stream=True)
    try:
        result = await _compact_with(client_with(create).chat)
    finally:
        restore_config(saved)
    assert [request.get("stream") for request in asked] == [True], asked
    assert "SUMMARY" in str(result), result
    print("[the_archivist_streams] OK")


async def test_a_cut_off_summary_isnt_taken() -> None:
    from taskgenie import archivist

    async def chat(_messages: list) -> dict[str, Any]:
        return {"content": "The team built the eng", "finish_reason": "length"}

    plan = archivist._plan(
        [{"role": "system", "content": "s"}, {"role": "user", "content": "t"}]
        + [
            {"role": "user" if i % 2 else "assistant", "content": f"m{i}"}
            for i in range(40)
        ],
        4,
    )
    try:
        await archivist._summary_in_context(chat, [], plan)
        raise AssertionError("half a summary was taken")
    except archivist._NoSummary:
        pass
    print("[a_cut_off_summary_isnt_taken] OK")


async def _async_tests() -> None:
    await test_archivist_compacts_middle_messages()
    await test_archivist_noop_for_short_history()
    await test_archivist_falls_back_on_llm_failure()
    await test_archivist_raises_skipped_when_safe_recent_eats_middle()
    await test_archivist_raises_skipped_when_original_task_has_tool_calls()
    await test_compaction_pins_latest_instruction()
    await test_pinned_instruction_survives_repeated_compaction()
    await test_compaction_skips_pin_when_instruction_is_recent()
    await test_summary_length_is_left_to_the_model()
    await test_archivist_sees_full_messages()
    await test_archivist_falls_back_to_excerpts_on_overflow()
    await test_archivist_other_errors_do_not_retry()
    await test_archivist_overflow_even_with_excerpts_is_transient()
    await test_the_archivist_streams()
    await test_a_cut_off_summary_isnt_taken()


def main() -> int:
    asyncio.run(_async_tests())
    test_archivist_snaps_recent_off_tool_boundary()
    test_mid_run_instructions_survive_compaction()
    test_compaction_doesnt_pin_a_nudge()
    print("All archivist tests passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
