"""What the web UI shows of a session: its clock, who wrote which file, who
was rehired.

Standalone: `python -m tests.test_view_details`. No model is used.
"""

from __future__ import annotations

import sys
from datetime import UTC, datetime
from typing import Any

from taskgenie.agent import Agent
from taskgenie.events import Event
from taskgenie.org import current_org
from taskgenie.stats import StatsAccumulator
from taskgenie.viewmodel import IDLE_GAP_SECONDS, ViewModel


def _feed(vm: ViewModel, ts: float, kind: str, aid: str, **data: Any) -> None:
    vm.apply(Event(kind, aid, aid.upper(), data=data, ts=ts), force=True)  # type: ignore[arg-type]


def _row(ts: float, kind: str, aid: str, **data: Any) -> dict[str, Any]:
    when = datetime.fromtimestamp(ts, UTC).isoformat()
    return {"ts": when, "kind": kind, "agent_id": aid, "agent_name": aid, "data": data}


def test_a_long_step_counts_a_night_off_does_not() -> None:
    """The clock kept standing still over a step longer than an idle stretch
    (a slow model's reply): it jumped back when the reply came. While the
    session runs that much of it counts; waiting for the user, none."""
    long = IDLE_GAP_SECONDS * 3
    events = [
        (1000.0, "session", "session", {"phase": "running"}),
        (1010.0, "tool_call", "w1", {"tool": "read_file"}),
        (1010.0 + long, "tool_call", "w1", {"tool": "read_file"}),
        (1020.0 + long, "session", "session", {"phase": "awaiting_followup"}),
        (1020.0 + 2 * long, "session", "session", {"phase": "running"}),
        (1025.0 + 2 * long, "tool_call", "w1", {"tool": "read_file"}),
    ]
    vm, stats = ViewModel("s1"), StatsAccumulator()
    for ts, kind, aid, data in events:
        _feed(vm, ts, kind, aid, **data)
        stats.feed(_row(ts, kind, aid, **data))
    expected = 10 + IDLE_GAP_SECONDS + 10 + 5
    assert vm.active_seconds == expected, vm.active_seconds
    assert stats.active_seconds == expected, "Stats and the header disagree"
    print("[a_long_step_counts_a_night_off_does_not] OK")


def test_one_file_however_its_path_is_written() -> None:
    """`src/a.py`, `./src/a.py` and `<project>/src/a.py` are one file in
    Files, with everyone who wrote it -- also who restored a version."""
    vm = ViewModel("s1")
    vm.info["project_dir"] = "/data/projects/game"
    writes = [
        ("write_workspace", {"path": "src/a.py"}),
        ("edit_workspace", {"path": "/data/projects/game/src/a.py"}),
        ("copy_to_workspace", {"path": "a.py", "workspace_path": "./src/a.py"}),
        ("restore_workspace", {"path": "src/a.py", "version": "abc"}),
        ("read_workspace", {"path": "src/other.py"}),
    ]
    for i, (tool, args) in enumerate(writes):
        aid = f"w{i}"
        _feed(vm, 1.0, "spawn", aid, role_type="worker")
        _feed(vm, 2.0, "tool_call", aid, tool=tool, args=args, call_id=f"c{i}")
        _feed(vm, 3.0, "tool_result", aid, tool=tool, call_id=f"c{i}", result="done")
    assert list(vm.files) == ["src/a.py"], list(vm.files)
    assert [w["agent_id"] for w in vm.files["src/a.py"]] == ["w0", "w1", "w2", "w3"]

    # And in the agent's own list of what it wrote (its report's files).
    agent = Agent(name="W", role_type="worker", system_prompt="w")
    agent.workspace_dir = "/data/projects/game"
    try:
        absolute = "/data/projects/game/src/a.py"
        for path in ("src/a.py", absolute):
            agent._note_file_written("write_workspace", {"path": path}, "OK")
        assert agent.files_touched == {"src/a.py": "workspace"}, agent.files_touched
    finally:
        current_org().agents.pop(agent.id, None)
    print("[one_file_however_its_path_is_written] OK")


def test_a_rehire_names_who_was_rehired() -> None:
    """The event is the manager's: its log line said the manager had been
    rehired."""
    vm = ViewModel("s1")
    _feed(vm, 1.0, "spawn", "lead", role_type="manager")
    _feed(vm, 1.0, "spawn", "bob", role_type="worker", parent_id="lead")
    _feed(vm, 2.0, "rehire", "lead", agent_id="bob", agent_name="BOB")
    log = [r["text"] for r in vm.snapshot()["log"] if r["kind"] == "rehire"]
    assert log == ["LEAD rehired BOB with a new charter"], log
    assert (
        vm.agents["bob"].activity_log[-1]["text"]
        == "rehired by LEAD with a new charter"
    )
    print("[a_rehire_names_who_was_rehired] OK")


def main() -> int:
    test_a_long_step_counts_a_night_off_does_not()
    test_one_file_however_its_path_is_written()
    test_a_rehire_names_who_was_rehired()
    print("\nAll view detail tests passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
