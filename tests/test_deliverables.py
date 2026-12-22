"""Deliverables: a lead's list of what it has to deliver, whose items follow
the work done for them. Done means its lead accepted it.

Standalone: `python -m tests.test_deliverables`. No model is used.
"""

from __future__ import annotations

import asyncio
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

from taskgenie.agent import Agent, _fit_args
from taskgenie.check import classify
from taskgenie.deliverables import MAX_OPEN, Deliverables
from taskgenie.events import Event
from taskgenie.org import current_org
from taskgenie.replay import view_lines
from taskgenie.terminal import format_event
from taskgenie.viewmodel import ViewModel
from tests.fakes import ScriptLLM, reply
from tests.helpers import BusRecorder, install, make_team, tc, wait_for


def _states(agent: Agent) -> dict[str, str]:
    return {i.id: i.state for i in agent.deliverables.items.values()}


def _shown(vm: ViewModel, agent: Agent) -> dict[str, str]:
    """What the page has, from the events."""
    return {i["id"]: i["state"] for i in vm.snapshot()["deliverables"][agent.id]}


async def _call(agent: Agent, tool: str, **args: Any) -> Any:
    """A tool call as the run loop makes it."""
    fitted, problem = _fit_args(tool, args)
    assert problem is None, problem
    return await agent._execute_tool(tool, fitted)


async def test_an_item_follows_its_work() -> None:
    """To do, in progress, awaiting review, sent back, in progress, done: from
    `assign`, the run and `review`, without a word from anyone."""

    async def eng(n: int, messages: list) -> dict[str, Any]:
        return reply(tc(f"c{n}", "complete", report=f"version {n + 1}"))

    restore, bus = install(ScriptLLM({"Eng": eng})), BusRecorder()
    try:
        ceo, mgr, _dev = make_team()
        said = await _call(ceo, "deliverables", add=["Track editor", "Manual"])
        assert said.splitlines()[0] == "0 of 2 done.", said
        assert "- d1 Track editor: to do" in said, said
        out = await _call(
            ceo, "assign", agent_id=mgr.id, task="build it", deliverables=["d1"]
        )
        first = out["task_handle"]
        assert out["deliverables"] == [f"d1 Track editor: in progress ({first})"], out
        got = (await _call(ceo, "await_results", task_handles=[first]))[first]
        assert "awaiting your `review`" in got["deliverables"][0], got
        assert _states(ceo) == {"d1": "review", "d2": "todo"}
        said = await _call(
            ceo, "review", task_handle=first, accepted=False, feedback="no undo"
        )
        assert "d1 Track editor: sent back" in said, said
        # Its second try is what counts from here.
        out = await _call(
            ceo, "assign", agent_id=mgr.id, task="add undo", deliverables=["d1"]
        )
        assert _states(ceo)["d1"] == "active"
        await _call(ceo, "await_results", task_handles=[out["task_handle"]])
        said = await _call(
            ceo,
            "review",
            task_handle=out["task_handle"],
            accepted=True,
            feedback="good",
        )
        assert "- d1 Track editor: done" in said, said
        assert _states(ceo) == {"d1": "done", "d2": "todo"}
        vm = bus.projection()
        assert _shown(vm, ceo) == _states(ceo), "the page shows something else"
        log = [e["text"] for e in vm.log if e["kind"] == "deliverable"]
        assert log == ["CEO accepted Track editor (1 of 2 done)"], log
    finally:
        bus.close()
        restore()
    print("[an_item_follows_its_work] OK")


async def test_an_item_whose_work_got_stuck_or_failed() -> None:
    """Blocked, then a run that failed, then one that made it: the item says
    which, and only what was handed in last has to be reviewed."""

    async def eng(n: int, messages: list) -> dict[str, Any]:
        if n == 0:
            return reply(tc("b", "report_blocker", reason="no key", needs="a key"))
        if n == 1:
            raise RuntimeError("the model is gone")
        return reply(tc(f"c{n}", "complete", report=f"version {n}"))

    restore = install(ScriptLLM({"Eng": eng}))
    try:
        ceo, mgr, _dev = make_team()
        await _call(ceo, "deliverables", add=["Shop"])
        seen, handles = [], []
        for _ in range(4):
            out = await _call(
                ceo, "assign", agent_id=mgr.id, task="sell", deliverables=["d1"]
            )
            handles.append(out["task_handle"])
            got = await _call(ceo, "await_results", task_handles=handles[-1:])
            seen.append((got[handles[-1]]["status"], _states(ceo)["d1"]))
        assert seen == [
            ("blocked", "blocked"),
            ("error", "stopped"),
            ("done", "review"),
            ("done", "review"),
        ], seen
        assert list(ceo.deliverables.items["d1"].tasks) == handles[-1:]
        await _call(
            ceo, "review", task_handle=handles[-1], accepted=True, feedback="good"
        )
        assert _states(ceo)["d1"] == "done"
    finally:
        restore()
    print("[an_item_whose_work_got_stuck_or_failed] OK")


async def test_the_plan_can_change_at_any_time() -> None:
    restore, bus = install(ScriptLLM({})), BusRecorder()
    try:
        ceo, mgr, _dev = make_team()
        mine = ceo.deliverables
        await _call(ceo, "deliverables", add=["Engine", "Sound"])
        said = await _call(ceo, "deliverables", change=[{"id": "d1", "to": "done"}])
        assert "1 of 2 done" in said, said
        # New ones after work began are told apart from the first plan's.
        await _call(ceo, "deliverables", add=["Replays"])
        assert [i.later for i in mine.items.values()] == [False, False, True]
        # Dropped with why, then wanted after all; reworded; one that was done
        # is opened again, by itself ...
        said = await _call(
            ceo,
            "deliverables",
            change=[
                {"id": "d2", "to": "drop", "reason": "The user has their own"},
                {"id": "D3", "title": "Replays and ghosts"},
                {"id": "Engine", "to": "reopen"},
            ],
        )
        assert "d2 Sound: dropped (The user has their own)" in said, said
        assert "d3 Replays and ghosts: to do" in said, said
        assert _states(ceo) == {"d1": "todo", "d2": "dropped", "d3": "todo"}
        assert mine.items["d1"].reopened and mine.counts() == (0, 2)
        # ... or by new work for it, whether done or dropped.
        await _call(ceo, "deliverables", change=[{"id": "d3", "to": "done"}])
        out = await _call(
            ceo, "assign", agent_id=mgr.id, task="more", deliverables=["d2", "d3"]
        )
        assert _states(ceo) == {"d1": "todo", "d2": "active", "d3": "active"}
        assert mine.items["d3"].reopened and not mine.items["d2"].reopened
        ceo.task_assignments[out["task_handle"]].cancel()
        await wait_for(lambda: _states(ceo)["d2"] == "stopped")
        assert _shown(bus.projection(), ceo) == _states(ceo)
        said = await _call(ceo, "deliverables")
        assert said.count("\n") == 3 and "its work stopped" in said, said
    finally:
        bus.close()
        restore()
    print("[the_plan_can_change_at_any_time] OK")


async def test_what_cant_be_done_is_said_and_the_rest_done() -> None:
    restore = install(ScriptLLM({}))
    try:
        ceo, mgr, dev = make_team()
        assert "empty" in await _call(ceo, "deliverables")
        out = await _call(ceo, "assign", agent_id=mgr.id, task="x", deliverables=["d1"])
        assert "nothing was assigned" in out["error"] and "empty" in out["error"], out
        await _call(ceo, "deliverables", add=["Engine"])
        out = await _call(ceo, "assign", agent_id=mgr.id, task="x", deliverables=["d9"])
        assert "It has: d1 Engine" in out["error"] and not ceo.task_assignments, out
        out = await _call(ceo, "assign", agent_id=mgr.id, task="x", deliverables="d1")
        said = await _call(
            ceo,
            "deliverables",
            change=[
                {"id": "d1", "to": "done"},
                {"id": "d7", "to": "done"},
                {"id": "d1", "to": "in progress"},
                {"id": "d1", "to": "drop"},
            ],
            add=["engine", "x" * 200, '{"title": "Sound"}', "Manual"],
        )
        for why in (
            f"d1 is still being worked on ({out['task_handle']})",
            "no item 'd7'",
            "say what changes about d1",
            "say why d1 is dropped",
            "d1 is that already",
            "at most 160 characters",
            "a title is a few plain words",
        ):
            assert why in said, (why, said)
        assert "- d2 Manual: to do" in said and len(ceo.deliverables.items) == 2, said
        said = await _call(ceo, "deliverables", change=[{"id": "d7", "to": "done"}])
        assert classify(said) == "deliverables_refused", said
        # A verdict on work that's still going on waits for the work.
        said = await _call(
            ceo,
            "review",
            task_handle=out["task_handle"],
            accepted=True,
            feedback="fine",
        )
        assert "still running: review it again" in said, said
        assert _states(ceo)["d1"] == "active"
        # Workers have no list.
        said = await _call(dev, "deliverables", add=["mine"])
        assert said.startswith("[unknown_tool]"), said
        full = Deliverables()
        for i in range(MAX_OPEN):
            full.add(f"part {i}", None)
        try:
            full.add("one more", None)
        except ValueError as e:
            assert "are open" in str(e)
        else:
            raise AssertionError("no limit")
        full.accept(full.items["d1"])
        full.add("one more", None)  # (what's done doesn't count)
        ceo.task_assignments[out["task_handle"]].cancel()
        await asyncio.sleep(0)
    finally:
        restore()
    print("[what_cant_be_done_is_said_and_the_rest_done] OK")


def test_arguments_as_models_write_them() -> None:
    """A lone object where a list belongs, or the list as JSON text."""
    one = {"id": "d1", "to": "done"}
    for value in (one, [one], json.dumps(one), json.dumps([one])):
        args, problem = _fit_args("deliverables", {"change": value})
        assert problem is None and args["change"] == [one], (value, args, problem)
    for value in ("d1", ["d1"], '["d1"]'):
        args, problem = _fit_args(
            "assign", {"agent_id": "a", "task": "t", "deliverables": value}
        )
        assert problem is None and args["deliverables"] == ["d1"], (value, args)
    _args, problem = _fit_args("deliverables", {"change": ["d1"]})
    assert problem == "`change` must be a list of objects", problem
    print("[arguments_as_models_write_them] OK")


async def test_several_tasks_for_one_item() -> None:
    """It's done when nobody works on it any more and all that was handed in
    is accepted."""
    mine = Deliverables()
    item = mine.add("Physics", None)
    mine.assigned([item], "t1", "a")
    mine.assigned([item], "t2", "b")
    mine.ended("t1", "finished")
    assert item.state == "active"
    mine.reviewed("t1", True)
    assert item.state == "active", "done with a task still going"
    mine.ended("t2", "blocked")
    assert item.state == "blocked" and "blocked" in mine.line(item).lower()
    # Someone else takes over from the one who's stuck.
    mine.assigned([item], "t3", "c")
    assert item.state == "active" and "t2" not in item.tasks
    mine.ended("t3", "finished")
    assert item.state == "review" and mine.line(item).endswith("(t3)")
    mine.reviewed("t3", True)
    assert item.state == "done"
    # Found wanting later: it's open again.
    mine.reviewed("t1", False)
    assert item.state == "rework" and item.reopened
    print("[several_tasks_for_one_item] OK")


async def test_lists_nest_by_themselves() -> None:
    """What a manager lists while it works on the CEO's item is part of it --
    also below a lead that keeps no list."""
    restore, bus = install(ScriptLLM({})), BusRecorder()
    try:
        ceo, eng, _dev = make_team()
        lead = Agent(
            name="Audio", role_type="manager", system_prompt="m", parent=eng, depth=2
        )
        eng.children.append(lead)
        await _call(ceo, "deliverables", add=["Engine", "Sound"])
        out = await _call(
            ceo, "assign", agent_id=eng.id, task="sound", deliverables=["d2"]
        )
        below = await _call(eng, "assign", agent_id=lead.id, task="mix it")
        await _call(lead, "deliverables", add=["Mixer"])
        assert lead.deliverables.items["d1"].under == [ceo.id, "d2"]
        await _call(eng, "deliverables", add=["Assets"])
        [assets] = bus.projection().snapshot()["deliverables"][eng.id]
        assert assets["under"] == [ceo.id, "d2"], assets
        # The CEO reads how far they are, not what they list.
        said = await _call(ceo, "check_status")
        assert "Your deliverables: 0 of 2 done." in said, said
        assert "its own deliverables: 0 of 1 done" in said and "Mixer" not in said
        for agent, handle in ((eng, below), (ceo, out)):
            agent.task_assignments[handle["task_handle"]].cancel()
        await asyncio.sleep(0.05)
    finally:
        bus.close()
        restore()
    print("[lists_nest_by_themselves] OK")


async def test_a_fired_or_rechartered_leads_list_ends() -> None:
    """Nobody works on what they still had open."""
    restore = install(ScriptLLM({}))
    try:
        ceo, eng, _dev = make_team()
        await _call(eng, "deliverables", add=["Physics", "Tyres"])
        await _call(eng, "deliverables", change=[{"id": "d1", "to": "done"}])
        ceo._tool_rehire(eng.id, "Only tyres now")
        assert _states(eng) == {"d1": "done", "d2": "dropped"}
        assert eng.deliverables.items["d2"].dropped == "Eng got a new charter"
        await _call(eng, "deliverables", add=["Tyres"])
        assert _states(eng)["d3"] == "todo", "an id was used twice"
        ceo._tool_fire(eng.id, "done with it")
        assert eng.deliverables.items["d3"].dropped == "Eng was fired"
    finally:
        restore()
    print("[a_fired_or_rechartered_leads_list_ends] OK")


async def test_the_list_outlives_a_compaction_and_a_restart() -> None:
    hold = asyncio.Event()

    async def eng(n: int, messages: list) -> dict[str, Any]:
        await hold.wait()
        return reply(tc("c", "complete", report="done"))

    restore = install(ScriptLLM({"Eng": eng}))
    try:
        ceo, mgr, _dev = make_team()
        await _call(ceo, "deliverables", add=["Engine", "Sound", "Manual"])
        await _call(ceo, "deliverables", change=[{"id": "d3", "to": "done"}])
        out = await _call(
            ceo, "assign", agent_id=mgr.id, task="build", deliverables=["d1"]
        )
        await _call(mgr, "deliverables", add=["Physics"])
        facts = ceo._compaction_facts()
        assert (
            f"Your `deliverables`, 1 of 3 done: d1 Engine: in progress "
            f"({out['task_handle']}); d2 Sound: to do; done: d3 Manual"
        ) in facts, facts
        saved = json.loads(json.dumps({a.id: a.to_dict() for a in (ceo, mgr)}))
        ceo.task_assignments[out["task_handle"]].cancel()
        await asyncio.sleep(0.05)
        # Loaded by another process: its task is gone, so nobody's on it.
        bus = BusRecorder()
        try:
            Agent.bulk_load(saved)
            again, eng_again = (current_org().agents[a.id] for a in (ceo, mgr))
            assert _states(again) == {"d1": "stopped", "d2": "todo", "d3": "done"}
            vm = bus.projection()
            assert _shown(vm, again) == _states(again)
            assert not [e for e in vm.log if e["kind"] == "deliverable"], "logged again"
        finally:
            bus.close()
        assert eng_again._works_on == [ceo.id, "d1"]
        assert eng_again.deliverables.items["d1"].under == [ceo.id, "d1"]
        # (A session put back where its pause left it: the task goes on.)
        again.deliverables.resumed(out["task_handle"])
        assert _states(again)["d1"] == "active"
        await _call(again, "deliverables", add=["Demo"])
        assert "d4" in _states(again), "an id was used twice"
        # Saved before there were lists.
        old = {k: v for k, v in saved[ceo.id].items() if k != "deliverables"}
        Agent.bulk_load({ceo.id: {**old, "child_ids": []}})
        assert not current_org().agents[ceo.id].deliverables
    finally:
        restore()
    print("[the_list_outlives_a_compaction_and_a_restart] OK")


def test_the_page_gets_what_changed() -> None:
    """A patch carries the items that changed, a snapshot them all; and a
    checkpoint of the view keeps them."""
    vm = ViewModel("s")

    def event(**data: Any) -> Event:
        return Event("deliverables", "ceo", "CEO", data=data, session_id="s")

    a = {"id": "d1", "title": "Engine", "state": "todo"}
    b = {"id": "d2", "title": "Sound", "state": "todo"}
    vm.apply(event(items=[a, b], done=0, total=2))
    vm.take_changes()
    done = {**a, "state": "done"}
    vm.apply(event(items=[done], done=1, total=2))
    changes = vm.take_changes()
    assert changes is not None and changes["deliverables"] == {"ceo": [done]}
    assert vm.take_changes() is None
    assert vm.snapshot()["deliverables"] == {"ceo": [done, b]}
    state = json.loads(json.dumps(vm.to_state()))
    assert ViewModel.from_state(state).snapshot()["deliverables"] == {"ceo": [done, b]}
    assert any('"deliverables"' in line for line in view_lines(vm))
    line = format_event(event(items=[done, b], done=1, total=2))
    assert line and line.endswith("CEO: accepted: Engine (1 of 2 done)"), line
    assert format_event(event(items=[b], done=1, total=2)) is None
    print("[the_page_gets_what_changed] OK")


def main() -> int:
    current_org().scratch_root = str(Path(tempfile.mkdtemp()))
    for test in (
        test_an_item_follows_its_work,
        test_an_item_whose_work_got_stuck_or_failed,
        test_the_plan_can_change_at_any_time,
        test_what_cant_be_done_is_said_and_the_rest_done,
        test_several_tasks_for_one_item,
        test_lists_nest_by_themselves,
        test_a_fired_or_rechartered_leads_list_ends,
        test_the_list_outlives_a_compaction_and_a_restart,
    ):
        asyncio.run(test())
    test_arguments_as_models_write_them()
    test_the_page_gets_what_changed()
    print("\nAll deliverables tests passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
