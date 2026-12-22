"""When an agent compacts its history: how its tokens are counted, the mark
that starts a compaction, the context error that forces one, and what keeps
it from compacting every turn (the floor, the back-off).

What a summary keeps: `tests/test_archivist.py`.

Standalone: `python -m tests.test_compaction`. No model is used.
"""

from __future__ import annotations

import asyncio
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

from taskgenie import agent as agent_module
from taskgenie import archivist as archivist_module
from taskgenie.agent import Agent
from taskgenie.archivist import (
    SELF_COMPACTION_MARKER,
    CompactionSkipped,
    CompactionTransientFailure,
)
from taskgenie.config import CONFIG
from taskgenie.context import count_tokens, count_tool_tokens, should_compact
from taskgenie.events import BUS, Event
from taskgenie.org import current_org
from taskgenie.result import RunResult
from taskgenie.tools import REGISTRY
from tests.fakes import ScriptLLM, reply
from tests.helpers import install, make_team, new_ceo, tc

# -- counting -----------------------------------------------------------------------


def test_count_tokens_scales_with_content() -> None:
    """More chars = more estimated tokens (monotonic)."""
    short = [{"role": "user", "content": "hi"}]
    long_ = [{"role": "user", "content": "x" * 4000}]
    assert count_tokens(short) < 50  # constants dominate
    assert count_tokens(long_) > 900  # ~4000/4
    assert count_tokens(long_) > count_tokens(short)
    print("[count_tokens_scales_with_content] OK")


def test_count_tokens_includes_tool_call_args() -> None:
    """Tool-call argument JSON must count -- it's a real prompt-token cost."""
    no_tc = [{"role": "assistant", "content": "fine"}]
    with_tc = [
        {
            "role": "assistant",
            "content": "calling tool",
            "tool_calls": [
                {
                    "id": "x",
                    "function": {
                        "name": "write_workspace",
                        "arguments": json.dumps({"content": "y" * 4000}),
                    },
                }
            ],
        }
    ]
    assert count_tokens(with_tc) > count_tokens(no_tc) + 800
    print("[count_tokens_includes_tool_call_args] OK")


def test_should_compact_threshold() -> None:
    """should_compact respects ctx_window * pct."""
    small = [{"role": "user", "content": "x" * 100}]
    big = [{"role": "user", "content": "x" * 100_000}]
    # ctx_window=10k tokens (40k chars), pct=0.5 => trigger at 5k tokens (20k chars)
    assert should_compact(small, 10_000, 0.5) is False
    assert should_compact(big, 10_000, 0.5) is True
    # Degenerate cases
    assert should_compact(big, 0, 0.5) is False
    assert should_compact(big, 10_000, 0.0) is False
    print("[should_compact_threshold] OK")


def test_should_compact_counts_tool_schemas() -> None:
    tools = REGISTRY.work_tools()
    small = [{"role": "system", "content": "s"}, {"role": "user", "content": "t"}]
    tool_tokens = count_tool_tokens(tools)
    assert tool_tokens > 1000, tool_tokens
    window = tool_tokens + 200
    assert should_compact(small, window, 0.5) is False
    assert should_compact(small, window, 0.5, tools=tools) is True
    assert should_compact(small, 10_000, 0.5, known_tokens=6_000) is True
    print("[should_compact_counts_tool_schemas] OK")


async def test_reported_prompt_tokens_drive_compaction() -> None:
    def w(n: int, _m: list) -> dict[str, Any]:
        out = reply(tc(f"w{n}", "complete", report="done"))
        out["usage"] = {"prompt_tokens": 4321, "completion_tokens": 5}
        return out

    restore = install(ScriptLLM({"wkr": w}))
    original = agent_module.compact_messages
    called: list[int] = []

    async def fake_compact(name, messages, keep_recent=None, **_kwargs):
        called.append(len(messages))
        raise CompactionSkipped("test")

    try:
        a = Agent(name="W", role_type="worker", system_prompt="wkr")
        await a.run("task")
        assert a._usage_anchor == (2, 4321), a._usage_anchor

        # A tiny history the heuristic would never compact, but the
        # provider says the prompt is ~95% of the window.
        a.messages += [{"role": "user", "content": "more"}] * 4
        a._usage_anchor = (len(a.messages), int(CONFIG.ctx_window_tokens * 0.95))
        agent_module.compact_messages = fake_compact
        await a._maybe_compact()
        assert called, "reported prompt_tokens over threshold didn't trigger compaction"
    finally:
        agent_module.compact_messages = original
        restore()
    print("[reported_prompt_tokens_drive_compaction] OK")


# -- when it happens ----------------------------------------------------------------


class _CountingLLM:
    """Records every messages list it's called with so we can check whether
    compaction shrank the list before the next call."""

    def __init__(self, summary_provider: bool = False) -> None:
        self._n = 0
        self.message_counts: list[int] = []
        self.summary_provider = summary_provider

    async def model_name(self):
        return "counting"

    async def chat(self, messages, tools=None, **_kwargs):
        self.message_counts.append(len(messages))
        self._n += 1
        # If we're acting as both the agent's LLM and the Archivist's
        # LLM, distinguish by the system prompt of message[0].
        first_sys = (messages[0].get("content") or "")[:30] if messages else ""
        last = str(messages[-1].get("content") or "") if messages else ""
        # The Archivist (its own system prompt), or the agent asked to
        # summarise itself (its own history plus the compaction request).
        if self.summary_provider and (
            "Archivist" in first_sys or SELF_COMPACTION_MARKER in last
        ):
            return {
                "content": "earlier work summarised",
                "tool_calls": [],
                "usage": {},
            }
        # Drive the agent: complete on turn 1 to keep the test short.
        return {
            "content": "done",
            "tool_calls": [tc(f"c{self._n}", "complete", report="ok")],
        }


async def test_pre_call_compaction_triggers_when_over_threshold(tmp_path: Path) -> None:
    """If self.messages already exceeds the threshold, agent.run() should
    compact (the agent summarising itself) BEFORE the LLM call."""
    current_org().agents.clear()
    current_org().scratch_root = str(tmp_path)
    current_org().workspace_root = str(tmp_path)
    worker = Agent(name="W", role_type="worker", system_prompt="ssssss" * 100)

    # Stuff its messages with bloat BEFORE run() starts.
    for i in range(40):
        worker.messages.append({"role": "assistant", "content": "x" * 1000})
        worker.messages.append(
            {"role": "tool", "tool_call_id": f"t{i}", "content": "y" * 1000}
        )

    # Force the threshold low so we definitely trip it.
    original_ctx = CONFIG.ctx_window_tokens
    original_pct = CONFIG.compact_at_pct
    object.__setattr__(CONFIG, "ctx_window_tokens", 4000)
    object.__setattr__(CONFIG, "compact_at_pct", 0.5)

    fake = _CountingLLM(summary_provider=True)
    original_llm = agent_module.LLM
    archivist_original = archivist_module.LLM
    agent_module.LLM = fake
    archivist_module.LLM = fake
    try:
        before_count = len(worker.messages)
        result = await worker.run("go")
        after_count = len(worker.messages)
        assert result.kind == "done", result
        # The agent's history got compacted -- ending up SMALLER than
        # before, despite us appending more turns during run().
        assert after_count < before_count, (
            f"expected compaction to shrink {before_count} messages, got {after_count}"
        )
    finally:
        agent_module.LLM = original_llm
        archivist_module.LLM = archivist_original
        object.__setattr__(CONFIG, "ctx_window_tokens", original_ctx)
        object.__setattr__(CONFIG, "compact_at_pct", original_pct)
    print("[pre_call_compaction_triggers_when_over_threshold] OK")


async def test_context_error_triggers_compact_and_retry(tmp_path: Path) -> None:
    """The first LLM call raises a context-length error; the agent must
    force a compaction and retry once. We track retries via a counter."""
    current_org().agents.clear()
    current_org().scratch_root = str(tmp_path)
    current_org().workspace_root = str(tmp_path)
    worker = Agent(name="W", role_type="worker", system_prompt="...")
    # Pre-load enough messages that the Archivist will have something to
    # compact (compact_messages no-ops when middle < 2).
    for i in range(15):
        worker.messages.append({"role": "assistant", "content": f"msg {i}"})
        worker.messages.append(
            {"role": "tool", "tool_call_id": f"t{i}", "content": f"r {i}"}
        )

    raised: list[bool] = [False]

    class _ContextErrorLLM:
        _n = 0

        async def model_name(self):
            return "ctx-err"

        async def chat(self, messages, tools=None, **_kwargs):
            self._n += 1
            # The Archivist's LLM call has system="You are an Archivist..."
            first_sys = (messages[0].get("content") or "")[:30] if messages else ""
            if "Archivist" in first_sys:
                return {"content": "summary text", "tool_calls": [], "usage": {}}
            # First worker call: raise context-length error.
            if not raised[0]:
                raised[0] = True
                raise RuntimeError("context_length_exceeded: 200000 > 128000")
            # Retry succeeds.
            return {
                "content": "done",
                "tool_calls": [tc(f"c{self._n}", "complete", report="ok")],
            }

    fake = _ContextErrorLLM()
    original_llm = agent_module.LLM
    archivist_original = archivist_module.LLM
    agent_module.LLM = fake
    archivist_module.LLM = fake
    try:
        result = await worker.run("go")
    finally:
        agent_module.LLM = original_llm
        archivist_module.LLM = archivist_original

    assert raised[0] is True, "expected first LLM call to have raised"
    assert result.kind == "done", result
    # Archivist event was emitted (we can't easily intercept BUS here,
    # but a successful retry implies the compact happened).
    print("[context_error_triggers_compact_and_retry] OK")


async def _cut_off_once(prompt_tokens: int) -> tuple[Any, list[int], list[list]]:
    """A worker whose first reply is cut off at the output limit with
    `prompt_tokens` of history: its result, the compactions (history
    lengths), and what each of its calls was sent."""
    compacted: list[int] = []
    sent: list[list] = []

    async def fake_compact(_name: str, messages: list, **_kw: Any) -> list:
        compacted.append(len(messages))
        return [messages[0], {"role": "user", "content": "the summary"}, messages[-1]]

    def dev(n: int, messages: list) -> dict[str, Any]:
        sent.append(list(messages))
        if n == 0:
            return {
                "content": "",
                "tool_calls": [],
                "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": 32768},
                "finish_reason": "length",
                "reasoning": "Actually, wait. Let me reconsider. " * 40,
            }
        return reply(tc("c", "complete", report="spec assembled"))

    restore = install(ScriptLLM({"Dev": dev}))
    saved = agent_module.compact_messages
    agent_module.compact_messages = fake_compact
    try:
        _boss, _mgr, worker = make_team()
        result = await worker.run("assemble the spec")
    finally:
        agent_module.compact_messages = saved
        restore()
    return result, compacted, sent


async def test_a_long_history_cut_off_is_compacted_first() -> None:
    """A live run: a worker cut off at the output limit with its history at
    90K, 101K and 104K tokens (well under the compaction mark) ended its
    task with an error and was fired. Thinking runs in circles more the
    longer the history: a long one is compacted before it tries again."""
    window = CONFIG.ctx_window_tokens
    result, compacted, sent = await _cut_off_once(int(window * 0.5))
    assert result.kind == "done", result
    assert len(compacted) == 1, compacted
    assert len(sent) == 2 and "the summary" in str(sent[1]), sent
    # A short history: not worth a compaction -- just the nudge, as before.
    result, compacted, sent = await _cut_off_once(int(window * 0.1))
    assert result.kind == "done", result
    assert compacted == [], compacted
    assert "the summary" not in str(sent[1])
    print("[a_long_history_cut_off_is_compacted_first] OK")


# -- not again every turn -----------------------------------------------------------


# _maybe_compact doesn't fire every turn near threshold.
async def test_maybe_compact_repeat_guard(tmp_path: Path) -> None:
    """After a compact that returns the same length (no-op), subsequent
    calls within a few messages of the floor should NOT re-trigger the
    archivist."""
    ceo = new_ceo(str(tmp_path))

    call_count = [0]

    async def _noop_compact(name, messages, keep_recent=None, **_kwargs):
        call_count[0] += 1
        return messages  # no shrink

    agent_module.compact_messages = _noop_compact
    try:
        ceo.messages.extend([{"role": "user", "content": "x"} for _ in range(10)])
        # First call (forced) -> invokes compact, no shrink, sets floor.
        await ceo._maybe_compact(force=True)
        first_call = call_count[0]
        assert first_call >= 1

        # Add 2 more messages (below the 4-msg guard threshold).
        ceo.messages.extend([{"role": "user", "content": "y"} for _ in range(2)])

        # Stub `should_compact` to return True so the threshold gate
        # would let it through; the repeat guard should still block it.
        original_should = agent_module.should_compact
        agent_module.should_compact = lambda *a, **kw: True
        try:
            await ceo._maybe_compact()  # not forced
        finally:
            agent_module.should_compact = original_should
        assert call_count[0] == first_call, (
            f"expected no extra compact call (guard should block) "
            f"but got {call_count[0]} (was {first_call})"
        )
        print("[maybe_compact_repeat_guard] OK")
    finally:
        # Restore the real one for other tests.
        from taskgenie.archivist import compact_messages as real

        agent_module.compact_messages = real


def test_compaction_floor_persists_through_rehydrate() -> None:
    """A compaction floor set just before save should survive a save/load
    round-trip so the repeat-compact guard isn't reset on resume."""
    current_org().agents.clear()
    current_org().scratch_root = tempfile.mkdtemp(prefix="tg-test-rt3-")
    current_org().workspace_root = current_org().scratch_root
    agent = Agent(name="CEO", role_type="ceo", system_prompt="...")
    agent.messages.extend([{"role": "user", "content": "x"}] * 20)
    agent._compaction_floor = 17  # arbitrary marker
    d = agent.to_dict()
    assert d["compaction_floor"] == 17, d.get("compaction_floor")

    # Rehydrate via the classmethod.
    current_org().agents.clear()
    Agent.bulk_load({d["id"]: d})
    revived = current_org().agents[d["id"]]
    assert revived._compaction_floor == 17, revived._compaction_floor
    print("[compaction_floor_persists_through_rehydrate] OK")


def test_compaction_floor_old_snapshot_defaults_to_len_messages() -> None:
    """Pre-round-three snapshots have no compaction_floor field. Use
    len(messages) as default so a long-history resume doesn't immediately
    re-compact on the next turn."""
    current_org().agents.clear()
    current_org().scratch_root = tempfile.mkdtemp(prefix="tg-test-rt3-")
    current_org().workspace_root = current_org().scratch_root
    # Hand-construct a dict with no compaction_floor (old format).
    d = {
        "id": "ceo-1",
        "name": "CEO",
        "role_type": "ceo",
        "system_prompt": "...",
        "parent_id": None,
        "child_ids": [],
        "depth": 0,
        "status": "idle",
        "messages": [{"role": "system", "content": "..."}]
        + [{"role": "user", "content": "x"} for _ in range(50)],
        "scratch_dir": current_org().scratch_root,
        "blocker_reason": "",
        "blocker_needs": "",
        "follow_ups": [],
    }
    Agent.bulk_load({"ceo-1": d})
    revived = current_org().agents["ceo-1"]
    # No floor in dict; default to len(messages).
    assert revived._compaction_floor == 51, revived._compaction_floor
    print("[compaction_floor_old_snapshot_defaults_to_len_messages] OK")


async def test_maybe_compact_distinguishes_skip_vs_transient() -> None:
    """Skip advances the floor (don't keep retrying); transient does
    not (retry next threshold)."""
    current_org().agents.clear()
    current_org().scratch_root = tempfile.mkdtemp(prefix="tg-test-rt3-")
    current_org().workspace_root = current_org().scratch_root
    agent = Agent(name="CEO", role_type="ceo", system_prompt="...")
    # Pad messages.
    agent.messages.extend([{"role": "user", "content": "x"}] * 20)

    # Force-compact with a stub that always SKIPS.
    async def _skip(name, messages, keep_recent=None, **_kwargs):
        raise CompactionSkipped("test skip")

    original = agent_module.compact_messages
    agent_module.compact_messages = _skip
    try:
        result = await agent._maybe_compact(force=True)
        assert result is False
        assert agent._compaction_floor == len(agent.messages), (
            "skip should advance floor"
        )
    finally:
        agent_module.compact_messages = original

    # Reset and try with a stub that raises TransientFailure.
    agent._compaction_floor = 0
    pre_floor = agent._compaction_floor

    async def _transient(name, messages, keep_recent=None, **_kwargs):
        raise CompactionTransientFailure("simulated blip")

    agent_module.compact_messages = _transient
    try:
        result = await agent._maybe_compact(force=True)
        assert result is False
        assert agent._compaction_floor == pre_floor, (
            "transient should NOT advance floor"
        )
    finally:
        agent_module.compact_messages = original
    print("[maybe_compact_distinguishes_skip_vs_transient] OK")


async def test_summary_that_does_not_shrink_tokens_is_rejected() -> None:
    restore = install(ScriptLLM({}))
    original = agent_module.compact_messages

    async def bloated(name, messages, keep_recent=None, **_kwargs):
        # Fewer messages, but MORE text than the history it replaces.
        return [
            messages[0],
            messages[1],
            {"role": "user", "content": "[archived summary]: " + "x" * 50_000},
        ]

    try:
        a = Agent(name="W", role_type="worker", system_prompt="wkr")
        a.messages += [{"role": "user", "content": "task"}] + [
            {"role": "assistant", "content": "short"} for _ in range(6)
        ]
        kept = list(a.messages)
        agent_module.compact_messages = bloated
        assert await a._maybe_compact(force=True) is False
        assert a.messages == kept, "bloated summary replaced the history"
        assert a.compaction_stats["skipped"] == 1
    finally:
        agent_module.compact_messages = original
        restore()
    print("[summary_that_does_not_shrink_tokens_is_rejected] OK")


async def test_failed_compactions_back_off() -> None:
    attempts = {"n": 0}

    async def failing(*_a: Any, **_k: Any) -> Any:
        attempts["n"] += 1
        raise CompactionTransientFailure("the model won't summarise")

    restore = install(ScriptLLM({}))
    saved = agent_module.compact_messages, agent_module.should_compact
    agent_module.compact_messages = failing
    agent_module.should_compact = lambda *_a, **_k: True
    try:
        _boss, _mgr, dev = make_team()
        for i in range(60):
            dev.messages.append({"role": "user", "content": f"turn {i}"})
            await dev._maybe_compact()
        assert attempts["n"] <= 5, attempts  # was every 4 messages: 15
        assert dev.compaction_stats["failed"] == attempts["n"]
        await dev._maybe_compact(force=True)  # an overflow still compacts
        assert attempts["n"] >= 2
    finally:
        agent_module.compact_messages, agent_module.should_compact = saved
        restore()
    print("[failed_compactions_back_off] OK")


# -- what's told and counted --------------------------------------------------------


# Compaction emits start/end events on the TARGET agent (not as a
# depth-99 ghost spawn).
async def test_compaction_emits_events_on_target_agent(tmp_path: Path) -> None:
    """Force a compaction and verify the events come through on the
    target agent's id, with no rogue spawn for an Archivist node."""
    ceo = new_ceo(str(tmp_path))

    # Subscribe a probe queue so we can read the bus directly.
    probe = BUS.subscribe()
    try:
        # Stub the archivist's compaction to "succeed" with a smaller
        # message list so _maybe_compact emits a successful end event.
        async def _stub_compact(name, messages, keep_recent=None, **_kwargs):
            # Return [system, user, summary] -- definitely shorter.
            return messages[:2] + [
                {"role": "user", "content": "[archived summary]: ..."}
            ]

        original = agent_module.compact_messages
        agent_module.compact_messages = _stub_compact
        try:
            # Fill agent with enough messages that should_compact triggers.
            # We bypass should_compact by calling _maybe_compact(force=True).
            ceo.messages.extend(
                [{"role": "user", "content": "fill"} for _ in range(10)]
            )
            await ceo._maybe_compact(force=True)
        finally:
            agent_module.compact_messages = original

        events: list[Event] = []
        while not probe.empty():
            events.append(probe.get_nowait())
    finally:
        BUS.unsubscribe(probe)

    # We expect exactly one compaction_start and one compaction_end on
    # CEO's id. NO `spawn` event for an Archivist-* agent.
    starts = [e for e in events if e.kind == "compaction_start"]
    ends = [e for e in events if e.kind == "compaction_end"]
    archivist_spawns = [
        e for e in events if e.kind == "spawn" and "Archivist" in e.agent_name
    ]
    assert len(starts) == 1, starts
    assert len(ends) == 1, ends
    assert starts[0].agent_id == ceo.id
    assert ends[0].agent_id == ceo.id
    assert ends[0].data.get("success") is True, ends[0].data
    assert not archivist_spawns, archivist_spawns
    print("[compaction_emits_events_on_target_agent] OK")


async def test_maybe_compact_always_emits_end_event_even_on_raise() -> None:
    """If compact_messages raises an unexpected exception (not Skipped /
    not Transient), the try/finally must still emit compaction_end."""
    current_org().agents.clear()
    current_org().scratch_root = tempfile.mkdtemp(prefix="tg-test-rt3-")
    current_org().workspace_root = current_org().scratch_root
    agent = Agent(name="CEO", role_type="ceo", system_prompt="...")
    agent.messages.extend([{"role": "user", "content": "x"}] * 20)

    async def _explode(name, messages, keep_recent=None, **_kwargs):
        raise RuntimeError("unexpected boom")

    probe = BUS.subscribe()
    original = agent_module.compact_messages
    agent_module.compact_messages = _explode
    try:
        try:
            await agent._maybe_compact(force=True)
        except RuntimeError:
            pass  # expected to propagate
        events: list[Event] = []
        while not probe.empty():
            events.append(probe.get_nowait())
    finally:
        agent_module.compact_messages = original
        BUS.unsubscribe(probe)

    starts = [e for e in events if e.kind == "compaction_start"]
    ends = [e for e in events if e.kind == "compaction_end"]
    assert len(starts) == 1, f"expected one start, got {len(starts)}"
    assert len(ends) == 1, f"expected one end (even on raise), got {len(ends)}"
    print("[maybe_compact_always_emits_end_event_even_on_raise] OK")


async def test_compaction_counts_are_per_assignment() -> None:
    restore = install(
        ScriptLLM({"Dev": lambda n, m: reply(tc("c", "complete", report="ok"))})
    )
    try:
        _boss, _mgr, dev = make_team()
        dev.compaction_stats["count"] = 5  # earlier assignments
        result = await dev.run("a new task")
        assert result.compaction_stats.get("count") == 0, result.compaction_stats
        assert dev.to_dict()["compaction_stats"]["count"] == 5
        payload = RunResult(
            kind="done", compaction_stats=result.compaction_stats
        ).to_tool_payload()
        assert "compaction" not in payload
    finally:
        restore()
    print("[compaction_counts_are_per_assignment] OK")


async def test_the_archivist_is_counted() -> None:
    from taskgenie import agent as agent_module

    async def fake_compact(name: str, messages: list, **kw: Any) -> list:
        kw["outcome"]["archivist_calls"] = [
            {"usage": {"prompt_tokens": 50_000, "completion_tokens": 900}}
        ]
        kw["outcome"]["by"] = "archivist"
        return messages[:2]

    restore = install(ScriptLLM({}))
    saved = agent_module.compact_messages
    agent_module.compact_messages = fake_compact  # type: ignore[assignment]
    try:
        _ceo, _mgr, dev = make_team()
        dev.messages += [{"role": "user", "content": "x" * 100} for _ in range(20)]
        await dev._maybe_compact(force=True)
        assert dev.prompt_tokens >= 50_000 and dev.completion_tokens >= 900, (
            dev.prompt_tokens,
            dev.completion_tokens,
        )
    finally:
        agent_module.compact_messages = saved  # type: ignore[assignment]
        restore()
    print("[the_archivist_is_counted] OK")


async def _async_tests(root: Path) -> None:
    await test_reported_prompt_tokens_drive_compaction()
    await test_pre_call_compaction_triggers_when_over_threshold(
        root / "pre-call-compaction"
    )
    await test_context_error_triggers_compact_and_retry(root / "context-error-triggers")
    await test_a_long_history_cut_off_is_compacted_first()
    await test_maybe_compact_repeat_guard(root / "maybe-compact-repeat")
    await test_maybe_compact_distinguishes_skip_vs_transient()
    await test_summary_that_does_not_shrink_tokens_is_rejected()
    await test_failed_compactions_back_off()
    await test_compaction_emits_events_on_target_agent(root / "compaction-emits-events")
    await test_maybe_compact_always_emits_end_event_even_on_raise()
    await test_compaction_counts_are_per_assignment()
    await test_the_archivist_is_counted()


def main() -> int:
    root = Path(tempfile.mkdtemp(prefix="tg-compaction-"))
    for name in (
        "pre-call-compaction",
        "context-error-triggers",
        "maybe-compact-repeat",
        "compaction-emits-events",
    ):
        (root / name).mkdir()
    asyncio.run(_async_tests(root))
    test_count_tokens_scales_with_content()
    test_count_tokens_includes_tool_call_args()
    test_should_compact_threshold()
    test_should_compact_counts_tool_schemas()
    test_compaction_floor_persists_through_rehydrate()
    test_compaction_floor_old_snapshot_defaults_to_len_messages()
    print("All compaction tests passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
