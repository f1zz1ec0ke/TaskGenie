"""Tests for the round-four review fixes.

Round four found that cancellation was swallowed by `await_results`
(Ctrl+C kept the CEO running; `fire` couldn't stop a manager), that the
Archivist could summarise away the agent's CURRENT instruction, that the
R46 archivist cap never landed, and that an interrupted session lost its
in-flight subtree on resume. Plus smaller items: rehire mid-run, tool
schemas missing from the token estimate, inherited subprocess stdin,
orphaned subprocesses on cancel, re-delivered follow-ups, /reset leaving
grandchildren running.

Run with: python -m tests.test_review_rt4
"""

from __future__ import annotations

import asyncio
import json
import re
import sys
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


from taskgenie import agent as agent_module
from taskgenie import archivist as archivist_module
from taskgenie.agent import Agent
from taskgenie.archivist import CompactionSkipped
from taskgenie.config import CONFIG
from taskgenie.context import count_tool_tokens, should_compact
from taskgenie.events import BUS
from taskgenie.llm import LMStudioClient, coalesce_user_turns
from taskgenie.org import current_org
from taskgenie.prompts import CEO_ROLE_PROMPT, NO_TOOL_CALL_NUDGE
from taskgenie.result import RunResult
from taskgenie.runner import interrupted_resume_note as _interrupted_resume_note
from taskgenie.runner import reset_team
from taskgenie.tools import REGISTRY
from taskgenie.tools import work as work_module

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_USAGE = {"prompt_tokens": 1, "completion_tokens": 1}


def tc(call_id: str, tool_name: str, **args: Any) -> dict[str, Any]:
    return {"id": call_id, "name": tool_name, "arguments": json.dumps(args)}


def reply(*calls: dict[str, Any], content: str = "") -> dict[str, Any]:
    return {"content": content, "tool_calls": list(calls), "usage": dict(_USAGE)}


def _who(messages: list[dict[str, Any]]) -> str:
    sysprompt = messages[0]["content"]
    if "CEO of TaskGenie" in sysprompt:
        return "CEO"
    m = re.search(r"You are ([A-Za-z0-9_]+), a (manager|worker)", sysprompt)
    return m.group(1) if m else sysprompt


class ScriptLLM:
    """Per-agent scripted LLM. `script[name](turn, messages)` returns a
    reply dict, or a coroutine (e.g. one that sleeps forever)."""

    def __init__(self, script: dict[str, Callable[[int, list], Any]]) -> None:
        self.script = script
        self.turns: dict[str, int] = {}
        self.calls: list[str] = []

    async def model_name(self) -> str:
        return "scripted"

    async def chat(self, messages, tools=None, **_kwargs):
        who = _who(messages)
        n = self.turns.get(who, 0)
        self.turns[who] = n + 1
        self.calls.append(f"{who}#{n}")
        out = self.script[who](n, messages)
        if asyncio.iscoroutine(out):
            out = await out
        return out


async def _forever(*_a: Any) -> dict[str, Any]:
    await asyncio.sleep(3600)
    raise AssertionError("unreachable")


def _install(llm: Any) -> Callable[[], None]:
    """Fresh registry + scratch/workspace roots + mock LLM. Returns restore."""
    prev_llm = agent_module.LLM
    prev_scratch, prev_ws = current_org().scratch_root, current_org().workspace_root
    current_org().agents.clear()
    current_org().scratch_root = tempfile.mkdtemp()
    current_org().workspace_root = tempfile.mkdtemp()
    agent_module.LLM = llm

    def restore() -> None:
        agent_module.LLM = prev_llm
        current_org().scratch_root, current_org().workspace_root = prev_scratch, prev_ws
        current_org().agents.clear()

    return restore


async def _wait_until(cond: Callable[[], bool], timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while not cond():
        if time.monotonic() > deadline:
            raise AssertionError("timed out waiting for condition")
        await asyncio.sleep(0.01)
    await asyncio.sleep(0.05)  # let the awaiting coroutine settle


def _dangling(messages: list[dict[str, Any]]) -> list[str]:
    declared = [
        c["id"]
        for m in messages
        if m["role"] == "assistant"
        for c in m.get("tool_calls", []) or []
    ]
    answered = {m["tool_call_id"] for m in messages if m["role"] == "tool"}
    return [c for c in declared if c not in answered]


def _pair(boss_prompt: str = "boss", kid_prompt: str = "kid") -> tuple[Agent, Agent]:
    boss = Agent(name="Boss", role_type="manager", system_prompt=boss_prompt)
    kid = Agent(
        name="Kid", role_type="worker", system_prompt=kid_prompt, parent=boss, depth=1
    )
    boss.children.append(kid)
    return boss, kid


# ---------------------------------------------------------------------------
# Bug 1: Ctrl+C during await_results was swallowed
# ---------------------------------------------------------------------------


async def test_ctrl_c_during_await_results_propagates() -> None:
    def ceo(n: int, _m: list) -> dict[str, Any]:
        if n == 0:
            return reply(
                tc("c0", "hire", name="Eng", role_type="manager", role_prompt="x")
            )
        if n == 1:
            eng = next(a for a in current_org().agents.values() if a.name == "Eng")
            return reply(tc("c1", "assign", agent_id=eng.id, task="build"))
        if n == 2:
            boss = next(a for a in current_org().agents.values() if a.name == "CEO")
            return reply(
                tc("c2", "await_results", task_handles=list(boss.task_assignments))
            )
        return reply(tc(f"c{n}", "complete", report="kept running after Ctrl+C"))

    llm = ScriptLLM({"CEO": ceo, "Eng": _forever})
    restore = _install(llm)
    try:
        ceo_agent = Agent(name="CEO", role_type="ceo", system_prompt=CEO_ROLE_PROMPT)

        async def session_main() -> RunResult:
            # The session's top-level task awaiting the CEO, as in the runner.
            return await asyncio.create_task(ceo_agent.run("do it"))

        main = asyncio.create_task(session_main())
        await _wait_until(lambda: "CEO#2" in llm.calls and "Eng#0" in llm.calls)
        main.cancel()  # what asyncio.Runner does on SIGINT
        try:
            await main
            raise AssertionError("Ctrl+C was swallowed: main task returned normally")
        except asyncio.CancelledError:
            pass
        assert "CEO#3" not in llm.calls, f"CEO kept calling the LLM: {llm.calls}"
        eng = next(a for a in current_org().agents.values() if a.name == "Eng")
        assert ceo_agent.status == "interrupted", ceo_agent.status
        assert eng.status == "interrupted", eng.status
        assert _dangling(ceo_agent.messages) == []
        assert _dangling(eng.messages) == []
        await_reply = next(
            m for m in ceo_agent.messages if m.get("tool_call_id") == "c2"
        )
        assert "[interrupted" in await_reply["content"]
        assert "assign" in await_reply["content"]
        # The snapshot taken after Ctrl+C must still serialize.
        json.dumps(
            {a.id: a.to_dict() for a in current_org().agents.values()}, default=str
        )
    finally:
        restore()
    print("[ctrl_c_during_await_results_propagates] OK")


async def test_await_results_still_reports_cancelled_child() -> None:
    restore = _install(ScriptLLM({}))
    try:
        boss, kid = _pair()
        t = asyncio.create_task(_forever())
        boss.task_assignments["h"] = t
        boss.task_targets["h"] = kid.id
        await asyncio.sleep(0)
        t.cancel()
        res = await boss._tool_await_results(["h"])
        assert res == {"h": {"status": "cancelled"}}, res
    finally:
        restore()
    print("[await_results_still_reports_cancelled_child] OK")


# ---------------------------------------------------------------------------
# Bug 2: fire couldn't stop a manager; didn't cascade
# ---------------------------------------------------------------------------


async def test_fire_stops_manager_in_await_results_and_cascades() -> None:
    def mgr(n: int, _m: list) -> dict[str, Any]:
        me = next(a for a in current_org().agents.values() if a.name == "Mgr")
        if n == 0:
            return reply(
                tc("m0", "hire", name="Wkr", role_type="worker", role_prompt="w")
            )
        if n == 1:
            wkr = next(a for a in current_org().agents.values() if a.name == "Wkr")
            return reply(tc("m1", "assign", agent_id=wkr.id, task="t"))
        if n == 2:
            return reply(
                tc("m2", "await_results", task_handles=list(me.task_assignments))
            )
        return reply(tc(f"m{n}", "list_workspace"), content="zombie turn")

    llm = ScriptLLM({"mgr": mgr, "Wkr": _forever})
    restore = _install(llm)
    try:
        boss = Agent(name="Boss", role_type="ceo", system_prompt="boss")
        manager = Agent(
            name="Mgr", role_type="manager", system_prompt="mgr", parent=boss, depth=1
        )
        boss.children.append(manager)
        boss.task_assignments["h"] = asyncio.create_task(manager.run("job"))
        boss.task_targets["h"] = manager.id
        await _wait_until(lambda: "mgr#2" in llm.calls and "Wkr#0" in llm.calls)
        calls_at_fire = len(llm.calls)

        msg = boss._tool_fire(manager.id, "no longer needed")
        assert "1 subordinate" in msg, msg
        try:
            await boss.task_assignments["h"]
            raise AssertionError("fired manager's task completed normally")
        except asyncio.CancelledError:
            pass
        await asyncio.sleep(0.05)
        assert len(llm.calls) == calls_at_fire, (
            f"zombie calls: {llm.calls[calls_at_fire:]}"
        )
        worker = next(a for a in current_org().agents.values() if a.name == "Wkr")
        assert manager.status == "fired", manager.status
        assert worker.status == "fired", worker.status
        assert _dangling(manager.messages) == []
    finally:
        restore()
    print("[fire_stops_manager_in_await_results_and_cascades] OK")


async def test_fire_cancels_workers_of_a_paused_manager() -> None:
    """A manager that returned 'blocked' leaves its workers running (pauses
    don't drain). Firing the manager must still stop them."""
    llm = ScriptLLM({"wkr": _forever})
    restore = _install(llm)
    try:
        boss = Agent(name="Boss", role_type="ceo", system_prompt="boss")
        manager = Agent(
            name="Mgr", role_type="manager", system_prompt="mgr", parent=boss, depth=1
        )
        worker = Agent(
            name="Wkr", role_type="worker", system_prompt="wkr", parent=manager, depth=2
        )
        boss.children.append(manager)
        manager.children.append(worker)
        wt = asyncio.create_task(worker.run("t"))
        manager.task_assignments["hw"] = wt
        manager.task_targets["hw"] = worker.id
        manager._set_status("blocked")
        await _wait_until(lambda: "wkr#0" in llm.calls)

        boss._tool_fire(manager.id, "re-org")
        try:
            await wt
        except asyncio.CancelledError:
            pass
        assert wt.cancelled(), "paused manager's worker kept running"
        assert worker.status == "fired", worker.status
    finally:
        restore()
    print("[fire_cancels_workers_of_a_paused_manager] OK")


async def test_drain_reraises_its_own_cancellation() -> None:
    """A Ctrl+C landing while an agent drains its children at a terminal
    exit must propagate (it used to be swallowed, letting the agent and,
    through `await t`, its parent carry on). The shield still lets the
    children finish unwinding."""
    restore = _install(ScriptLLM({}))
    try:
        agent = Agent(name="M", role_type="manager", system_prompt="m")
        unwound = asyncio.Event()

        async def slow_to_unwind() -> None:
            try:
                await asyncio.sleep(3600)
            except asyncio.CancelledError:
                await asyncio.sleep(0.3)
                unwound.set()
                raise

        child = asyncio.create_task(slow_to_unwind())
        await asyncio.sleep(0)
        agent.task_assignments["h"] = child
        drain = asyncio.create_task(agent._drain_pending_assignments())
        await asyncio.sleep(0.05)
        drain.cancel()
        try:
            await drain
            raise AssertionError("drain swallowed its own cancellation")
        except asyncio.CancelledError:
            pass
        await asyncio.wait_for(unwound.wait(), timeout=2)
        await asyncio.gather(child, return_exceptions=True)
    finally:
        restore()
    print("[drain_reraises_its_own_cancellation] OK")


async def test_reset_team_cancels_grandchild_tasks() -> None:
    llm = ScriptLLM({"wkr": _forever})
    restore = _install(llm)
    try:
        ceo = Agent(name="CEO", role_type="ceo", system_prompt="ceo")
        manager = Agent(
            name="Mgr", role_type="manager", system_prompt="mgr", parent=ceo, depth=1
        )
        worker = Agent(
            name="Wkr", role_type="worker", system_prompt="wkr", parent=manager, depth=2
        )
        ceo.children.append(manager)
        manager.children.append(worker)
        wt = asyncio.create_task(worker.run("t"))
        manager.task_assignments["hw"] = wt
        manager.task_targets["hw"] = worker.id
        manager._set_status("blocked")
        await _wait_until(lambda: "wkr#0" in llm.calls)

        session = SimpleNamespace(
            mark_reset=lambda n: None, data=SimpleNamespace(retired_tokens=0)
        )
        fired = await reset_team(session, ceo)  # type: ignore[arg-type]
        assert fired == 2, fired
        assert wt.done(), "/reset left a grandchild running"
    finally:
        restore()
    print("[reset_team_cancels_grandchild_tasks] OK")


# ---------------------------------------------------------------------------
# Bug 3: compaction could drop the current instruction
# ---------------------------------------------------------------------------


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
    assert _dangling(out) == []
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


class _CtxOverflow(Exception):
    code = "context_length_exceeded"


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


async def test_summary_that_does_not_shrink_tokens_is_rejected() -> None:
    restore = _install(ScriptLLM({}))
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


def test_coalesce_user_turns() -> None:
    msgs = [
        {"role": "system", "content": "s"},
        {"role": "user", "content": "task"},
        {"role": "user", "content": "[archived summary of 4 earlier messages]: ..."},
        {"role": "assistant", "content": "ok"},
        {"role": "user", "content": "a"},
        {"role": "user", "content": "b", "name": "x"},  # richer shape: untouched
        {"role": "user", "content": [{"type": "text", "text": "parts"}]},
    ]
    out = coalesce_user_turns(msgs)
    assert [m["role"] for m in out] == [
        "system",
        "user",
        "assistant",
        "user",
        "user",
        "user",
    ]
    assert out[1]["content"] == "task\n\n[archived summary of 4 earlier messages]: ..."
    assert msgs[1]["content"] == "task", "input list must not be mutated"
    print("[coalesce_user_turns] OK")


# ---------------------------------------------------------------------------
# Bug 4: R46 -- archivist/narrator calls were uncapped
# ---------------------------------------------------------------------------


async def test_system_lane_is_capped_and_separate() -> None:
    """System calls (the Archivist) are capped on their own, and nothing --
    system calls included -- ever exceeds the server's slots."""
    live = {"agent": 0, "system": 0, "total": 0}
    peak = {"agent": 0, "system": 0, "total": 0}

    async def fake_create(**kwargs):
        lane = "system" if kwargs["messages"][0]["content"] == "sys-lane" else "agent"
        live[lane] += 1
        live["total"] += 1
        for key in (lane, "total"):
            peak[key] = max(peak[key], live[key])
        await asyncio.sleep(0.05)
        live[lane] -= 1
        live["total"] -= 1
        msg = SimpleNamespace(content="ok", tool_calls=None)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=msg, finish_reason="stop")],
            usage=SimpleNamespace(prompt_tokens=1, completion_tokens=1),
        )

    client = LMStudioClient()
    client._make_client = lambda: SimpleNamespace(  # type: ignore[method-assign]
        chat=SimpleNamespace(completions=SimpleNamespace(create=fake_create))
    )
    client._model = "m"
    calls = [
        client.chat([{"role": "system", "content": "sys-lane"}], lane="system")
        for _ in range(5)
    ] + [
        client.chat([{"role": "system", "content": "agent-lane"}], lane="worker")
        for _ in range(5)
    ]
    await asyncio.gather(*calls)
    assert peak["system"] == CONFIG.max_concurrent_system_llm, peak
    assert peak["total"] == CONFIG.max_concurrent_llm, peak
    print("[system_lane_is_capped_and_separate] OK")


# ---------------------------------------------------------------------------
# Bug 5: honest resume -- interrupted status, persisted results, stale handles
# ---------------------------------------------------------------------------


async def test_unread_results_survive_snapshot_and_stale_handles_explain() -> None:
    restore = _install(ScriptLLM({}))
    try:
        boss, kid = _pair()

        async def finished() -> RunResult:
            return RunResult(kind="done", report="kid report")

        done_t = asyncio.create_task(finished())
        seen_t = asyncio.create_task(finished())
        cut_t = asyncio.create_task(_forever())
        await asyncio.gather(done_t, seen_t)
        cut_t.cancel()
        await asyncio.gather(cut_t, return_exceptions=True)
        for h, t in (("h-done", done_t), ("h-seen", seen_t), ("h-cut", cut_t)):
            boss.task_assignments[h] = t
            boss.task_targets[h] = kid.id
        await boss._tool_await_results(["h-seen"])
        kid._set_status("interrupted")

        snap = {a.id: a.to_dict() for a in current_org().agents.values()}
        snap = json.loads(json.dumps(snap))  # round-trip like state.json
        assert set(snap[boss.id]["pending_results"]) == {"h-done"}, snap[boss.id][
            "pending_results"
        ]

        Agent.bulk_load(snap)
        boss2 = current_org().agents[boss.id]
        res = await boss2._tool_await_results(["h-done", "h-cut", "h-bogus"])
        assert res["h-done"]["report"] == "kid report", res
        assert "no longer live" in res["h-cut"]["error"], res
        assert "Kid" in res["h-cut"]["error"] and "assign" in res["h-cut"]["error"]
        assert "interrupted" in res["h-cut"]["error"]
        assert res["h-bogus"] == {"status": "error", "error": "unknown task_handle"}
        assert boss2.to_dict()["pending_results"] == {}, "delivered result re-persisted"
    finally:
        restore()
    print("[unread_results_survive_snapshot_and_stale_handles_explain] OK")


def test_interrupted_resume_note() -> None:
    restore = _install(ScriptLLM({}))
    try:
        ceo = Agent(name="CEO", role_type="ceo", system_prompt="ceo")
        assert _interrupted_resume_note(ceo) is None
        eng = Agent(
            name="Eng", role_type="manager", system_prompt="e", parent=ceo, depth=1
        )
        ok = Agent(
            name="Docs", role_type="manager", system_prompt="d", parent=ceo, depth=1
        )
        w = Agent(name="W", role_type="worker", system_prompt="w", parent=eng, depth=2)
        ceo.children += [eng, ok]
        eng.children.append(w)
        eng._set_status("interrupted")
        ok._set_status("done")
        w._set_status("interrupted")
        note = _interrupted_resume_note(ceo)
        assert note is not None
        assert "Eng (manager" in note and eng.id in note
        assert "Docs" not in note
        assert "1 agent(s) further down" in note
    finally:
        restore()
    print("[interrupted_resume_note] OK")


# ---------------------------------------------------------------------------
# Smaller items
# ---------------------------------------------------------------------------


async def test_rehire_refuses_running_child_and_resets_state() -> None:
    restore = _install(ScriptLLM({}))
    q = BUS.subscribe()
    try:
        boss, kid = _pair()
        kid._set_status("working")
        assert "still running" in boss._tool_rehire(kid.id, "new")

        # Fired but still unwinding: status isn't 'working', task isn't done.
        kid._set_status("fired")
        t = asyncio.create_task(_forever())
        boss.task_assignments["h"] = t
        boss.task_targets["h"] = kid.id
        assert "still running" in boss._tool_rehire(kid.id, "new")
        t.cancel()
        await asyncio.gather(t, return_exceptions=True)
        # Fired and stopped: not rehired either (hire someone new).
        assert "was fired" in boss._tool_rehire(kid.id, "new")

        kid._set_status("done")
        kid._compaction_floor = 50
        kid.read_workspace_paths = {"game.py"}
        kid._usage_anchor = (10, 999)
        while not q.empty():
            q.get_nowait()
        assert "Rehired" in boss._tool_rehire(kid.id, "new charter")
        assert kid.status == "idle"
        assert kid._compaction_floor == 0
        assert kid.read_workspace_paths == set()
        assert kid._usage_anchor is None
        events = [q.get_nowait() for _ in range(q.qsize())]
        assert any(
            e.kind == "state"
            and e.agent_id == kid.id
            and e.data.get("status") == "idle"
            for e in events
        ), "rehire bypassed _set_status (no state event)"
    finally:
        BUS.unsubscribe(q)
        restore()
    print("[rehire_refuses_running_child_and_resets_state] OK")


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

    restore = _install(ScriptLLM({"wkr": w}))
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


async def test_follow_ups_delivered_once() -> None:
    def w(n: int, _m: list) -> dict[str, Any]:
        if n == 0:
            return reply(
                tc("f0", "suggest_follow_up", what_is_needed="add tests", rationale="r")
            )
        return reply(tc(f"f{n}", "complete", report=f"run {n}"))

    restore = _install(ScriptLLM({"wkr": w}))
    try:
        a = Agent(name="W", role_type="worker", system_prompt="wkr")
        r1 = await a.run("first")
        r2 = await a.run("second")
        assert [f["what"] for f in r1.follow_ups] == ["add tests"], r1.follow_ups
        assert r2.follow_ups == [], f"re-delivered: {r2.follow_ups}"
        assert len(a.follow_ups) == 1, "cumulative list should stay intact"
        Agent.bulk_load({a.id: a.to_dict()})
        assert current_org().agents[a.id]._follow_ups_delivered == 1
    finally:
        restore()
    print("[follow_ups_delivered_once] OK")


async def test_exec_gets_devnull_stdin_and_is_killed_on_cancel() -> None:
    seen: dict[str, Any] = {}
    original = asyncio.create_subprocess_exec

    async def spy(*args, **kwargs):
        seen["kwargs"] = kwargs
        seen["proc"] = await original(*args, **kwargs)
        return seen["proc"]

    asyncio.create_subprocess_exec = spy  # type: ignore[assignment]
    try:
        agent = SimpleNamespace(scratch_dir=tempfile.mkdtemp(), workspace_dir=None)
        task = asyncio.create_task(
            work_module._exec_code(
                agent, {"language": "python", "code": "import time; time.sleep(30)"}
            )
        )
        await _wait_until(lambda: "proc" in seen)
        assert seen["kwargs"].get("stdin") == asyncio.subprocess.DEVNULL, seen["kwargs"]
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        proc = seen["proc"]
        await asyncio.wait_for(proc.wait(), timeout=10)
        assert proc.returncode is not None, (
            "subprocess survived its agent's cancellation"
        )
    finally:
        asyncio.create_subprocess_exec = original  # type: ignore[assignment]
    print("[exec_gets_devnull_stdin_and_is_killed_on_cancel] OK")


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------


async def _async_tests() -> None:
    await test_ctrl_c_during_await_results_propagates()
    await test_await_results_still_reports_cancelled_child()
    await test_fire_stops_manager_in_await_results_and_cascades()
    await test_fire_cancels_workers_of_a_paused_manager()
    await test_drain_reraises_its_own_cancellation()
    await test_reset_team_cancels_grandchild_tasks()
    await test_compaction_pins_latest_instruction()
    await test_pinned_instruction_survives_repeated_compaction()
    await test_summary_length_is_left_to_the_model()
    await test_summary_that_does_not_shrink_tokens_is_rejected()
    await test_archivist_sees_full_messages()
    await test_archivist_falls_back_to_excerpts_on_overflow()
    await test_archivist_other_errors_do_not_retry()
    await test_archivist_overflow_even_with_excerpts_is_transient()
    await test_compaction_skips_pin_when_instruction_is_recent()
    await test_system_lane_is_capped_and_separate()
    await test_unread_results_survive_snapshot_and_stale_handles_explain()
    await test_rehire_refuses_running_child_and_resets_state()
    await test_reported_prompt_tokens_drive_compaction()
    await test_follow_ups_delivered_once()
    await test_exec_gets_devnull_stdin_and_is_killed_on_cancel()


def main() -> int:
    asyncio.run(_async_tests())
    test_coalesce_user_turns()
    test_interrupted_resume_note()
    test_should_compact_counts_tool_schemas()
    print("\nAll round-four regression tests passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
