"""A guard for `replay.VIEW_STATE_VERSION`: a view checkpoint (view.json) made
before a change to how events update the view would be used as it is -- the
change skipped -- unless the version was bumped with it. So the view a fixed
list of events gives is recorded here, with the version it belongs to.

Standalone: `python -m tests.test_view_state_version`. No model is used.
"""

from __future__ import annotations

import hashlib
import json
import sys
from typing import Any

from taskgenie.artifacts import REPORT_HTML_VERSION
from taskgenie.replay import VIEW_STATE_VERSION
from taskgenie.viewmodel import ViewModel

# (VIEW_STATE_VERSION, digest of the view `_EVENTS` give with it)
RECORDED = (9, "f072d87f4872ed21")

_CEO, _LEAD, _DEV = "ceo-1", "lead-1", "dev-1"


def _events() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    def add(kind: str, agent: str, /, **data: Any) -> None:
        rows.append(
            {
                "kind": kind,
                "agent_id": agent,
                "agent_name": agent.split("-")[0].title(),
                "ts": 1000.0 + len(rows),
                "data": data,
                "session_id": "s",
            }
        )

    def tool(agent: str, name: str, result: str, /, **args: Any) -> None:
        add("tool_call", agent, tool=name, args=args)
        add("tool_result", agent, tool=name, result=result)

    add(
        "session",
        "session",
        phase="running",
        session_id="s",
        task="build a game",
        project_dir="/projects/game",
    )
    add("session", "session", name="Ball pit", named_by="ceo")
    add("chat", "session", role="user", text="build a game", prompt_kind="task")
    add("spawn", _CEO, role_type="ceo", depth=0)
    add("state", _CEO, status="working", task="build a game")
    add("llm_call", _CEO, prompt_tokens=90, cached_tokens=40, completion_tokens=9)
    add("narrate", _CEO, text="Hiring a lead.")
    add("spawn", _LEAD, role_type="manager", depth=1, parent_id=_CEO)
    add("hire", _CEO, child_name="Lead", role_type="manager")
    add("assign", _CEO, task="lead it", task_handle="t1", agent_id=_LEAD)
    add("state", _LEAD, status="working", task="lead it")
    add("tool_call", _CEO, tool="await_results", args={"task_handles": ["t1"]})
    add("spawn", _DEV, role_type="worker", depth=2, parent_id=_LEAD)
    add("hire", _LEAD, child_name="Dev", role_type="worker")
    add("assign", _LEAD, task="write it", task_handle="t2", agent_id=_DEV)
    add("state", _DEV, status="working", task="write it")
    tool(_DEV, "write_workspace", "wrote 3 bytes", path="./src/game.py", content="x=1")
    tool(_DEV, "restore_workspace", "restored", path="/projects/game/src/game.py")
    tool(_DEV, "read_workspace", "ERROR: no such file", path="nope.py")
    add("error", _DEV, message="a tool failed")
    add("compaction_start", _DEV, before_messages=80, before_tokens=9000, mode="self")
    add(
        "compaction_end",
        _DEV,
        success=True,
        by="self",
        before_messages=80,
        after_messages=9,
        before_tokens=9000,
        after_tokens=700,
        duration_ms=1500,
    )
    add(
        "compaction_end",
        _DEV,
        success=True,
        by="spill",
        before_messages=9,
        after_messages=9,
        before_tokens=9000,
        after_tokens=3000,
        duration_ms=200,
    )
    add("compaction_end", _DEV, success=False, reason="transient: busy")
    add("follow_up_suggested", _DEV, what="add sound", rationale="fun", who="user")
    add("mail", _DEV, to_id=_LEAD, to_name="Lead", text="which engine?")
    add("mail_read", _LEAD)
    add("mail", _LEAD, to_id=_CEO, to_name="Ceo", text="which engine?", reply=True)
    add("user_message", _CEO, text="how's it going?", delivered=False)
    add("user_message", _CEO, text="how's it going?", delivered=True)
    add("user_message", _DEV, text="told", delivered=False, notice=True)
    add("control", _DEV, action="pause")
    add("control", _DEV, action="resume")
    add("complete", _DEV, report="an answer", reply=True)
    add("complete", _DEV, report="written")
    add("review", _LEAD, accepted=False, feedback="no tests")
    item = {"id": "d1", "title": "The game", "state": "active", "agents": [_LEAD]}
    add("deliverables", _CEO, items=[item], done=0, total=1)
    add("deliverables", _CEO, items=[{**item, "state": "done"}], done=1, total=1)
    add("deliverables", _CEO, items=[{**item, "state": "done"}], replay=True)
    add("rehire", _LEAD, agent_id=_DEV, agent_name="Dev")
    add("control", _DEV, action="fire", reason="slow")
    add("fire", _LEAD, agent_name="Dev", reason="slow")
    add("state", _DEV, status="fired")
    add("blocked", _LEAD, reason="no key", needs="a key", partial_progress="half")
    add("blocked", _LEAD, reason="no key", needs="a key", replay=True)
    add("tool_result", _CEO, tool="await_results", result="{}")
    tool(_CEO, "check_status", "Lead: blocked")
    add("question", _CEO, question="Which key?", options=["a", "b"], context="c")
    add("state", _CEO, status="working", task="[Message ...", reply=True)
    add("state", _CEO, status="blocked", task="go", restored=True)
    add("session", "session", phase="asking")
    add("prompt", "session", action="open", prompt={"id": "p1", "kind": "question"})
    add("prompt", "session", action="close", prompt={"id": "p1"})
    add("chat", "session", role="user", text="a", prompt_kind="question")
    add("chat", _CEO, role="ceo", text="On it.")
    add("chat", _LEAD, role="agent", text="All good here.")
    add("state", _CEO, status="working", task="USER ANSWER: a")
    add("narrator", "narrator", voices=["noir"])
    add("story", "narrator", text="Night.", voices=["noir"], lines=[{"voice": "noir"}])
    add("narrator", "narrator", voices=["noir"], on=False)
    add("complete", _CEO, report="# Done")
    add(
        "report",
        "session",
        report="# Done",
        report_html="<h1>Done</h1>",
        excerpt_html="<h1>Done</h1>",
        html_v=REPORT_HTML_VERSION,
        release=True,
        artifacts={"md": "final.md"},
    )
    add("session", "session", notice="couldn't save", level="warn")
    add("session", "session", phase="ended", outcome="done")
    return rows


def test_a_change_to_the_view_bumps_its_version() -> None:
    rows = _events()
    handled = {n[len("_on_") :] for n in dir(ViewModel) if n.startswith("_on_")}
    missing = handled - {row["kind"] for row in rows}
    assert not missing, f"add an event of each kind to _events(): {sorted(missing)}"

    state = ViewModel.replay(rows, "s").to_state()
    text = json.dumps(state, sort_keys=True, default=str)
    digest = hashlib.sha256(text.encode()).hexdigest()[:16]
    assert (VIEW_STATE_VERSION, digest) == RECORDED, (
        "Events give another view than recorded: a view.json made before this "
        "change would be used without it. Bump VIEW_STATE_VERSION "
        "(taskgenie/replay.py) -- unless it was bumped for this very change, or "
        "only _events() changed -- then record it here: RECORDED = "
        f'({VIEW_STATE_VERSION}, "{digest}")'
    )
    print("[a_change_to_the_view_bumps_its_version] OK")


def main() -> int:
    test_a_change_to_the_view_bumps_its_version()
    print("\nAll view state version tests passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
