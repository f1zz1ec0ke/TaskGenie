"""The team: hiring and its limits, one run per agent, rehiring, firing, and
what `check_status` says of a big one.

Standalone: `python -m tests.test_team`. No model is used.
"""

from __future__ import annotations

import asyncio
import json
import sys
import tempfile
import uuid
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from taskgenie import agent as agent_module
from taskgenie.agent import Agent
from taskgenie.config import CONFIG
from taskgenie.events import BUS, Event
from taskgenie.org import current_org
from taskgenie.result import RunResult
from tests.fakes import ScriptLLM, reply
from tests.helpers import (
    BusRecorder,
    dangling,
    forever,
    install,
    make_pair,
    make_team,
    new_ceo,
    restore_config,
    set_config,
    tc,
)

# -- hiring -------------------------------------------------------------------------


def test_hire_at_max_depth_returns_error() -> None:
    """An agent at depth >= max_depth must refuse to hire and return an
    error dict. Pre-fix this was never tested -- off-by-one prone."""
    current_org().agents.clear()
    with tempfile.TemporaryDirectory() as d:
        current_org().scratch_root = d
        current_org().workspace_root = d
        # Build a chain up to exactly max_depth.
        ceo = Agent(name="CEO", role_type="ceo", system_prompt="...")
        current = ceo
        for i in range(CONFIG.max_depth):
            child = Agent(
                name=f"Mgr{i}",
                role_type="manager",
                system_prompt="...",
                parent=current,
                depth=current.depth + 1,
            )
            current.children.append(child)
            current = child
        # `current` is now at depth == CONFIG.max_depth.
        assert current.depth == CONFIG.max_depth
        result = current._tool_hire(
            name="OneTooDeep", role_type="worker", role_prompt="..."
        )
        assert isinstance(result, dict)
        assert "error" in result
        assert "max hierarchy depth" in result["error"]
        # Critical: nothing got added to REGISTRY.
        assert not any(a.name == "OneTooDeep" for a in current_org().agents.values())
    print("[hire_at_max_depth_returns_error] OK")


def test_hire_below_max_depth_succeeds() -> None:
    """Sanity check that hires below the cap still work -- so we know
    the cap isn't off-by-one in the opposite direction."""
    current_org().agents.clear()
    with tempfile.TemporaryDirectory() as d:
        current_org().scratch_root = d
        current_org().workspace_root = d
        ceo = Agent(name="CEO", role_type="ceo", system_prompt="...")
        assert ceo.depth == 0
        result = ceo._tool_hire(name="Mgr", role_type="manager", role_prompt="...")
        # _tool_hire returns a dict with "agent_id" on success.
        assert isinstance(result, dict)
        assert "error" not in result, result
        assert "agent_id" in result
    print("[hire_below_max_depth_succeeds] OK")


def test_hiring_at_the_depth_limit() -> None:
    restore = install(ScriptLLM({}))
    saved = CONFIG.max_depth
    object.__setattr__(CONFIG, "max_depth", 2)
    try:
        # mgr at depth 1: its hires land on the last level
        _ceo, mgr, _dev = make_team()
        assert "agent_id" in mgr._tool_hire(
            name="Tester", role_type="worker", role_prompt="t"
        )
        refused = mgr._tool_hire(name="Lead", role_type="manager", role_prompt="m")
        assert "Hire a worker instead" in refused["error"], refused
    finally:
        object.__setattr__(CONFIG, "max_depth", saved)
        restore()
    print("[hiring_at_the_depth_limit] OK")


def test_the_ceo_hires_managers_only() -> None:
    """Its prompt said so; the tool didn't mind."""
    ceo, mgr, _dev = make_team()
    before = list(ceo.children)
    refused = ceo._tool_hire("W", "worker", "x")
    assert "managers only" in refused["error"] and "`assign`" in refused["error"]
    assert ceo.children == before
    assert "agent_id" in ceo._tool_hire("M", "manager", "x")
    assert "agent_id" in mgr._tool_hire("W", "worker", "x")
    # (With one level below it, workers are all it can hire.)
    saved = set_config(max_depth=1)
    try:
        assert "agent_id" in ceo._tool_hire("W", "worker", "x")
    finally:
        restore_config(saved)
    print("[the_ceo_hires_managers_only] OK")


def test_agent_ids_never_collide() -> None:
    restore = install(ScriptLLM({}))
    real = uuid.uuid4
    fixed = uuid.UUID("12345678123456781234567812345678")
    calls = {"n": 0}

    def fake() -> uuid.UUID:
        calls["n"] += 1
        return fixed if calls["n"] <= 3 else real()

    uuid.uuid4 = fake  # type: ignore[assignment]
    try:
        boss, mgr, _dev = make_team()
        a = agent_module.Agent(
            name="W", role_type="worker", system_prompt="w", parent=mgr, depth=2
        )
        b = agent_module.Agent(
            name="W", role_type="worker", system_prompt="w", parent=mgr, depth=2
        )
        assert (
            a.id != b.id and boss.org.agents[a.id] is a and boss.org.agents[b.id] is b
        )
    finally:
        uuid.uuid4 = real  # type: ignore[assignment]
        restore()
    print("[agent_ids_never_collide] OK")


def test_the_agent_limit() -> None:
    restore = install(ScriptLLM({}))
    saved = CONFIG.max_agents
    try:
        _boss, mgr, _dev = make_team()
        object.__setattr__(CONFIG, "max_agents", 3)
        refused = mgr._tool_hire(name="Extra", role_type="worker", role_prompt="w")
        assert "agent limit" in refused.get("error", ""), refused
        object.__setattr__(CONFIG, "max_agents", 0)
        assert "agent_id" in mgr._tool_hire(
            name="Extra", role_type="worker", role_prompt="w"
        )
    finally:
        object.__setattr__(CONFIG, "max_agents", saved)
        restore()
    print("[the_agent_limit] OK")


# -- one run per agent --------------------------------------------------------------


async def test_one_agent_never_runs_twice() -> None:
    """Two assigns, or an assign and a message, to one agent in a single
    turn: one run; the second assign is refused, the message is mail."""
    seen: dict[str, Any] = {}

    def eng(n: int, messages: list) -> dict[str, Any]:
        dev = next(a for a in current_org().agents.values() if a.name == "Dev")
        if n == 0:
            return reply(
                tc("a1", "assign", agent_id=dev.id, task="Write part A"),
                tc("a2", "assign", agent_id=dev.id, task="Write part B"),
                tc("m1", "message", to=dev.id, text="Also add tests."),
            )
        if n == 1:
            seen["batch"] = [m["content"] for m in messages if m.get("role") == "tool"][
                -3:
            ]
            handle = json.loads(seen["batch"][0])["task_handle"]
            return reply(tc("w", "await_results", task_handles=[handle]))
        return reply(tc("c", "complete", report="ok"))

    def dev_turn(n: int, messages: list) -> dict[str, Any]:
        if n == 0:
            return reply(tc("d0", "list_workspace"))
        return reply(tc("d1", "complete", report="done"))

    restore = install(ScriptLLM({"Eng": eng, "Dev": dev_turn}))
    try:
        _ceo, mgr, dev = make_team()
        result = await asyncio.wait_for(mgr.run("build"), 10)
        assert result.kind == "done", result
        assign2, msg = seen["batch"][1], seen["batch"][2]
        assert "is still working, your task" in assign2, assign2
        assert "at their next step" in msg, msg
        user = [m["content"] for m in dev.messages if m["role"] == "user"]
        assert user[0] == "Write part A" and "Also add tests." in user[1], user
        assert len(user) == 2 and dangling(dev.messages) == [], dev.messages
        assert dev._run_task is None or dev._run_task.done()
    finally:
        restore()
    print("[one_agent_never_runs_twice] OK")


# -- rehiring and firing ------------------------------------------------------------


async def test_rehire_refuses_running_child_and_resets_state() -> None:
    restore = install(ScriptLLM({}))
    q = BUS.subscribe()
    try:
        boss, kid = make_pair()
        kid._set_status("working")
        assert "still running" in boss._tool_rehire(kid.id, "new")

        # Fired but still unwinding: status isn't 'working', task isn't done.
        kid._set_status("fired")
        t = asyncio.create_task(forever())
        boss.task_assignments["h"] = t
        boss.task_targets["h"] = kid.id
        assert "still running" in boss._tool_rehire(kid.id, "new")
        t.cancel()
        await asyncio.gather(t, return_exceptions=True)
        # Fired and stopped: not rehired either (hire someone new).
        assert "was fired" in boss._tool_rehire(kid.id, "new")

        kid._set_status("done")
        kid._compaction_floor = 50
        kid.workspace_stamps = {"game.py": (1, 2)}
        kid._usage_anchor = (10, 999)
        while not q.empty():
            q.get_nowait()
        assert "Rehired" in boss._tool_rehire(kid.id, "new charter")
        assert kid.status == "idle"
        assert kid._compaction_floor == 0
        assert kid.workspace_stamps == {}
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


async def test_a_rehired_lead_has_none_of_its_old_tasks() -> None:
    """Results of work given out under the old charter counted as unread
    under the new one: its fact sheet told it to await them."""
    restore = install(ScriptLLM({}))
    try:
        ceo, mgr, dev = make_team()

        async def finished() -> RunResult:
            return RunResult(kind="done", report="old work")

        for h in ("h-read", "h-unread"):
            mgr.task_assignments[h] = asyncio.create_task(finished())
            mgr.task_targets[h] = dev.id
        mgr._restored_results = {"h-before": {"status": "done", "report": "older"}}
        mgr.task_targets["h-before"] = dev.id
        await mgr._tool_await_results(["h-read"])
        running = asyncio.create_task(forever())
        mgr.task_assignments["h-running"] = running
        mgr.task_targets["h-running"] = dev.id
        await asyncio.sleep(0)
        assert set(mgr._undelivered_results()) == {"h-unread", "h-before"}
        mgr._unanswered = True

        assert "Rehired" in ceo._tool_rehire(mgr.id, "You are Eng, on other work")
        await asyncio.gather(running, return_exceptions=True)
        assert running.cancelled()
        saved = mgr.to_dict()
        assert saved["pending_results"] == {} and saved["read_results"] == {}
        assert saved["unanswered"] is False, "nor a message it never answered"
        # (The one that was still running is known until it has stopped.)
        assert set(saved["task_targets"]) == {"h-running"}, saved["task_targets"]
    finally:
        restore()
    print("[a_rehired_lead_has_none_of_its_old_tasks] OK")


def test_only_a_task_that_was_given_out_is_reviewed() -> None:
    """A handle nobody gave out (a typo, an agent's id) was "ACCEPTED"."""
    from taskgenie.check import classify

    bus = BusRecorder()
    try:
        _ceo, mgr, dev = make_team()
        mgr.task_targets["task-1"] = dev.id
        said = mgr._tool_review("task-nope", True, "good")
        assert said.startswith("[error] Nothing was reviewed"), said
        assert "task-1 (Dev)" in said, said
        assert classify(said) == "review_unknown_task"
        assert not [e for e in bus.events() if e.kind == "review"]
        assert "ACCEPTED" in mgr._tool_review("task-1", True, "good")
        assert len([e for e in bus.events() if e.kind == "review"]) == 1
    finally:
        bus.close()
    print("[only_a_task_that_was_given_out_is_reviewed] OK")


def test_a_fired_agent_isnt_rehired() -> None:
    restore = install(ScriptLLM({}))
    try:
        _ceo, mgr, dev = make_team()
        dev._set_status("fired")
        assert "was fired" in mgr._tool_rehire(dev.id, "new charter")
    finally:
        restore()
    print("[a_fired_agent_isnt_rehired] OK")


async def test_reply_runs_and_rehires_leave_nothing_behind() -> None:
    """A reply run that assigned work completed without it ("I've put W on
    it" -- its outcome never reported); a rehired agent kept its compaction
    back-off; /reset kept the CEO's unread results of the old team."""
    ceo, mgr, dev = make_team()
    loop = asyncio.get_running_loop()
    running: asyncio.Future[Any] = loop.create_future()
    mgr._run_answering = True
    mgr.task_assignments["t-1"] = running  # type: ignore[assignment]
    mgr._reply_assigned.add("t-1")
    refusal = mgr._reply_work_refusal()
    assert refusal is not None and "t-1" in refusal, refusal
    assert mgr._reply_work_refusal() is None, "refused twice"
    running.cancel()
    mgr._run_answering = False

    dev._compaction_failures, dev._compaction_retry_at = 3, 300
    mgr._tool_rehire(dev.id, "You are Dev, again")
    assert (dev._compaction_failures, dev._compaction_retry_at) == (0, 0)

    from taskgenie.runner import reset_team

    ceo._restored_results = {"task-x": {"status": "done"}}
    ceo._read_results = {"task-y": {"status": "done", "report": ""}}
    fake = SimpleNamespace(
        data=SimpleNamespace(retired_tokens=0), mark_reset=lambda _n: None
    )
    await reset_team(fake, ceo)  # type: ignore[arg-type]
    assert ceo._restored_results == {} and ceo._read_results == {}
    print("[reply_runs_and_rehires_leave_nothing_behind] OK")


# _tool_fire emits a `state` event (not just direct mutation).
async def test_tool_fire_emits_state_event(tmp_path: Path) -> None:
    ceo = new_ceo(str(tmp_path))
    # Hire a child first so we have someone to fire.
    res = ceo._tool_hire(name="Hand", role_type="manager", role_prompt="do stuff")
    child_id = res["agent_id"]

    probe = BUS.subscribe()
    try:
        ceo._tool_fire(agent_id=child_id, reason="not needed")
        # Drain
        events: list[Event] = []
        while not probe.empty():
            events.append(probe.get_nowait())
    finally:
        BUS.unsubscribe(probe)

    state_events = [e for e in events if e.kind == "state" and e.agent_id == child_id]
    assert state_events, f"no state event for {child_id}; got {events}"
    fired = [e for e in state_events if e.data.get("status") == "fired"]
    assert fired, f"no fired-state event; events were: {state_events}"
    print("[tool_fire_emits_state_event] OK")


# -- check_status -------------------------------------------------------------------


def test_check_status_stays_small_for_a_big_org() -> None:
    restore = install(ScriptLLM({}))
    try:
        ceo = Agent(name="CEO", role_type="ceo", system_prompt="CEO of TaskGenie")
        for d in range(10):
            mgr = Agent(
                name=f"Dept{d}",
                role_type="manager",
                system_prompt="m",
                parent=ceo,
                depth=1,
            )
            ceo.children.append(mgr)
            for w in range(30):
                dev = Agent(
                    name=f"Dept{d}W{w}",
                    role_type="worker",
                    system_prompt="w",
                    parent=mgr,
                    depth=2,
                )
                dev.current_task = "Write part of the thing " * 4
                dev.last_said = "Working on it, details follow " * 3
                mgr.children.append(dev)
        out = ceo._tool_check_status()
        assert len(out) < 30_000, len(out)
        assert "310 in scope" in out and "Showing 1 level(s) instead of 2" in out, out[
            :300
        ]
        assert "team: 30 idle" in out
        deep = ceo._tool_check_status(agent_ids=[ceo.children[0].id])
        assert "Dept0W29" in deep, "asking for one team shows its members"
    finally:
        restore()
    print("[check_status_stays_small_for_a_big_org] OK")


async def _async_tests(root: Path) -> None:
    await test_one_agent_never_runs_twice()
    await test_rehire_refuses_running_child_and_resets_state()
    await test_a_rehired_lead_has_none_of_its_old_tasks()
    await test_reply_runs_and_rehires_leave_nothing_behind()
    await test_tool_fire_emits_state_event(root / "tool-fire-emits")


def main() -> int:
    root = Path(tempfile.mkdtemp(prefix="tg-team-"))
    (root / "tool-fire-emits").mkdir()
    asyncio.run(_async_tests(root))
    test_hire_at_max_depth_returns_error()
    test_hire_below_max_depth_succeeds()
    test_hiring_at_the_depth_limit()
    test_the_ceo_hires_managers_only()
    test_agent_ids_never_collide()
    test_the_agent_limit()
    test_a_fired_agent_isnt_rehired()
    test_only_a_task_that_was_given_out_is_reviewed()
    test_check_status_stays_small_for_a_big_org()
    print("All team tests passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
