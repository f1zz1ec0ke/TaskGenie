"""Gap-fill tests for the polish pass.

Targets coverage gaps surfaced by previous reviews but never filled:

- Direct tests for `_tool_review` / `_tool_rehire` / `_tool_fire`
  (only happy-path indirect coverage existed).
- `bulk_load` parent-relinking edge cases (missing parent, absent
  child id in child_ids).
- `RunResult.to_tool_payload` per-kind (each `RunKind` was a bright
  spot to preserve but had zero direct coverage).
- MCP `_register_mcp_tool` name-collision auto-namespacing.
- Resume of `status="asking"` (session quit mid-question).
- Dedicated tests for round-two fixes that only have implicit
  coverage today: R12 (Ctrl+C snapshot), R13 (no CEO task left behind),
  R22 (activity-log tool_args truncation). (R24 tested the retired TUI's
  column layout and went with it.)

Run with: python -m tests.test_polish_coverage
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import sys
import tempfile
from pathlib import Path
from typing import Any, ClassVar

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


from taskgenie import agent as agent_module
from taskgenie.agent import Agent
from taskgenie.config import CONFIG
from taskgenie.events import BUS, Event
from taskgenie.interaction import PromptBroker
from taskgenie.org import current_org
from taskgenie.prompts import CEO_ROLE_PROMPT
from taskgenie.result import RunResult
from taskgenie.runner import RunOptions, SessionRunner, plan_resume
from taskgenie.session import PROJECTS_ROOT_ENV, Session
from taskgenie.tools.registry import REGISTRY
from taskgenie.viewmodel import ViewModel
from tests.helpers import auto_answer, quiet_console


def _new_ceo() -> Agent:
    current_org().agents.clear()
    d = tempfile.mkdtemp(prefix="tg-polish-")
    current_org().scratch_root = d
    current_org().workspace_root = d
    return Agent(name="CEO", role_type="ceo", system_prompt=CEO_ROLE_PROMPT)


@contextlib.contextmanager
def _isolated_data_paths(tmp_path: Path):
    """Redirect both internal session storage and user-facing project
    output to subdirs of `tmp_path` for the duration of the test, and
    restore originals on exit.

    CONFIG.data_dir was previously restored to the literal string
    `'.taskgenie'`, which clobbered any TASKGENIE_DATA_DIR env override
    on the test runner; capture the original instead. Likewise, the
    project directory used `Session.create(...)` -> `_unique_project_dir`
    falls back to `./TaskGenie/` in the cwd, leaving real folders
    around after every test run -- pin TASKGENIE_PROJECTS_DIR too.
    """
    orig_data = CONFIG.data_dir
    orig_projects = os.environ.get(PROJECTS_ROOT_ENV)
    object.__setattr__(CONFIG, "data_dir", str(tmp_path / "data"))
    os.environ[PROJECTS_ROOT_ENV] = str(tmp_path / "projects")
    try:
        yield
    finally:
        object.__setattr__(CONFIG, "data_dir", orig_data)
        if orig_projects is None:
            os.environ.pop(PROJECTS_ROOT_ENV, None)
        else:
            os.environ[PROJECTS_ROOT_ENV] = orig_projects


# ---------------------------------------------------------------------------
# RunResult.to_tool_payload per RunKind
# ---------------------------------------------------------------------------


def test_to_tool_payload_done_kind() -> None:
    r = RunResult(kind="done", report="all done")
    p = r.to_tool_payload()
    assert p == {"status": "done", "report": "all done"}
    print("[to_tool_payload_done_kind] OK")


def test_to_tool_payload_blocked_kind() -> None:
    r = RunResult(
        kind="blocked",
        reason="missing widget",
        needs="please provide widget",
        partial_progress="got 3 of 5 sub-tasks",
    )
    p = r.to_tool_payload()
    assert p["status"] == "blocked"
    assert p["reason"] == "missing widget"
    assert p["needs"] == "please provide widget"
    assert p["partial_progress"] == "got 3 of 5 sub-tasks"
    print("[to_tool_payload_blocked_kind] OK")


def test_to_tool_payload_question_kind() -> None:
    r = RunResult(
        kind="question",
        question="X or Y?",
        options=["X", "Y"],
        context="we're deciding between two interpretations",
    )
    p = r.to_tool_payload()
    assert p["status"] == "question"
    assert p["question"] == "X or Y?"
    assert p["options"] == ["X", "Y"]
    assert p["context"] == "we're deciding between two interpretations"
    print("[to_tool_payload_question_kind] OK")


def test_to_tool_payload_exhausted_kind() -> None:
    r = RunResult(kind="exhausted", error="turn limit reached")
    p = r.to_tool_payload()
    assert p == {"status": "exhausted", "error": "turn limit reached"}
    # Default error string fallback when not supplied.
    p2 = RunResult(kind="exhausted").to_tool_payload()
    assert p2 == {"status": "exhausted", "error": "turn limit reached"}
    print("[to_tool_payload_exhausted_kind] OK")


def test_to_tool_payload_error_kind() -> None:
    r = RunResult(kind="error", error="LLM failure")
    p = r.to_tool_payload()
    assert p == {"status": "error", "error": "LLM failure"}
    print("[to_tool_payload_error_kind] OK")


def test_to_tool_payload_includes_follow_ups_when_present() -> None:
    r = RunResult(
        kind="done",
        report="all done",
        follow_ups=[{"what": "do X", "rationale": "y", "who": "manager"}],
    )
    p = r.to_tool_payload()
    assert "follow_ups" in p
    assert p["follow_ups"][0]["what"] == "do X"

    # Empty follow_ups list omitted.
    r2 = RunResult(kind="done", report="done")
    assert "follow_ups" not in r2.to_tool_payload()
    print("[to_tool_payload_includes_follow_ups_when_present] OK")


# ---------------------------------------------------------------------------
# _tool_review
# ---------------------------------------------------------------------------


def test_tool_review_emits_event_and_returns_verdict() -> None:
    ceo = _new_ceo()
    # Stash a fake task_handle->target mapping so _tool_review's
    # event payload can resolve it.
    ceo.task_targets["task-xyz"] = "agent-abc"

    probe = BUS.subscribe()
    try:
        result = ceo._tool_review(
            task_handle="task-xyz",
            accepted=True,
            feedback="looks good",
        )
        events: list[Event] = []
        while not probe.empty():
            events.append(probe.get_nowait())
    finally:
        BUS.unsubscribe(probe)

    assert "ACCEPTED" in result
    review_events = [e for e in events if e.kind == "review"]
    assert len(review_events) == 1
    rev = review_events[0]
    assert rev.data["task_handle"] == "task-xyz"
    assert rev.data["target_id"] == "agent-abc"
    assert rev.data["accepted"] is True
    assert rev.data["feedback"] == "looks good"
    print("[tool_review_emits_event_and_returns_verdict] OK")


def test_tool_review_rejected_branch() -> None:
    ceo = _new_ceo()
    result = ceo._tool_review(
        task_handle="task-1",
        accepted=False,
        feedback="missing sources",
    )
    assert "REJECTED" in result
    print("[tool_review_rejected_branch] OK")


def test_tool_review_unknown_handle_falls_back_to_question_mark() -> None:
    """No mapping for the handle -> target_id resolves to '?'. The call
    still completes (review is purely audit, not a real lookup)."""
    ceo = _new_ceo()
    probe = BUS.subscribe()
    try:
        result = ceo._tool_review("missing-handle", True, "ok")
        events = []
        while not probe.empty():
            events.append(probe.get_nowait())
    finally:
        BUS.unsubscribe(probe)
    assert "ACCEPTED" in result
    rev = next(e for e in events if e.kind == "review")
    assert rev.data["target_id"] == "?"
    print("[tool_review_unknown_handle_falls_back_to_question_mark] OK")


# ---------------------------------------------------------------------------
# _tool_rehire
# ---------------------------------------------------------------------------


def test_tool_rehire_resets_messages_and_status() -> None:
    ceo = _new_ceo()
    hire_result = ceo._tool_hire(
        name="Worker", role_type="worker", role_prompt="initial role"
    )
    child_id = hire_result["agent_id"]
    child = current_org().agents[child_id]
    # Simulate the child having accumulated messages + a blocked status.
    child.messages.append({"role": "user", "content": "go"})
    child.messages.append({"role": "assistant", "content": "stuck"})
    child._set_status("blocked")
    assert len(child.messages) > 1

    probe = BUS.subscribe()
    try:
        result = ceo._tool_rehire(child_id, "new tighter role")
        events = []
        while not probe.empty():
            events.append(probe.get_nowait())
    finally:
        BUS.unsubscribe(probe)

    assert "Rehired" in result
    # Messages collapse to just the new system prompt.
    assert len(child.messages) == 1
    assert child.messages[0]["role"] == "system"
    assert "new tighter role" in child.messages[0]["content"]
    # Status resets to idle (ready to be re-assigned).
    assert child.status == "idle"
    # Bus saw the rehire event.
    rehire = [e for e in events if e.kind == "rehire"]
    assert rehire and rehire[0].data["new_role_prompt"] == "new tighter role"
    print("[tool_rehire_resets_messages_and_status] OK")


def test_tool_rehire_rejects_non_child() -> None:
    """Trying to rehire an agent that ISN'T a direct subordinate must
    fail with a clear error string (not silently mutate someone else's
    subordinate)."""
    ceo = _new_ceo()
    # Create a peer agent (not in ceo.children).
    peer = Agent(name="Peer", role_type="worker", system_prompt="x")
    assert peer not in ceo.children

    result = ceo._tool_rehire(peer.id, "new role")
    assert "[error]" in result
    assert "not your direct subordinate" in result
    print("[tool_rehire_rejects_non_child] OK")


def test_tool_rehire_rejects_unknown_agent_id() -> None:
    ceo = _new_ceo()
    result = ceo._tool_rehire("does-not-exist", "irrelevant")
    assert "[error]" in result
    assert "no agent with id" in result
    print("[tool_rehire_rejects_unknown_agent_id] OK")


# ---------------------------------------------------------------------------
# _tool_fire cancellation semantics
# ---------------------------------------------------------------------------


async def test_tool_fire_cancels_pending_child_task() -> None:
    """When a child has a pending task_handle, _tool_fire must cancel
    the underlying asyncio.Task. Round 3 added state-event emit; this
    test covers the task-cancel side that's load-bearing for resource
    cleanup."""
    ceo = _new_ceo()
    hire_result = ceo._tool_hire(name="Worker", role_type="worker", role_prompt="x")
    child_id = hire_result["agent_id"]
    child = current_org().agents[child_id]

    # Manually plant a long-running task that mimics what _tool_assign
    # would create (without needing a real LLM).
    async def _slow():
        await asyncio.sleep(60)
        return RunResult(kind="done", report="never")

    task = asyncio.create_task(_slow(), name="task-fake")
    ceo.task_assignments["task-fake"] = task
    ceo.task_targets["task-fake"] = child.id
    # Let the task actually start before we cancel it.
    await asyncio.sleep(0.01)
    assert not task.done()

    ceo._tool_fire(child_id, reason="testing")

    # Cancel was issued -- wait for it to land.
    try:
        await task
    except asyncio.CancelledError:
        pass
    assert task.done()
    assert task.cancelled() or task.exception() is not None
    print("[tool_fire_cancels_pending_child_task] OK")


def test_tool_fire_does_not_cancel_already_done_task() -> None:
    """If the task already finished, no cancel-on-done weirdness."""
    ceo = _new_ceo()
    hire_result = ceo._tool_hire("W", "worker", "x")
    child = current_org().agents[hire_result["agent_id"]]

    # Plant a task that's already done.
    async def _finished():
        return RunResult(kind="done", report="ok")

    async def _seed() -> asyncio.Task[Any]:
        t = asyncio.create_task(_finished())
        await t  # ensure it's done
        return t

    task = asyncio.run(_seed())
    ceo.task_assignments["task-done"] = task
    ceo.task_targets["task-done"] = child.id

    # Firing shouldn't blow up on the already-done task.
    result = ceo._tool_fire(hire_result["agent_id"], reason="x")
    assert "Fired" in result
    print("[tool_fire_does_not_cancel_already_done_task] OK")


# ---------------------------------------------------------------------------
# bulk_load parent-relinking edge cases
# ---------------------------------------------------------------------------


def test_bulk_load_with_missing_parent_orphans_gracefully(tmp_path: Path) -> None:
    """A child whose parent_id points at an agent NOT in the dict should
    still load -- its `.parent` ends up None rather than KeyError."""
    current_org().agents.clear()
    current_org().scratch_root = str(tmp_path)
    current_org().workspace_root = str(tmp_path)
    agents = {
        "orphan-1": {
            "id": "orphan-1",
            "name": "Orphan",
            "role_type": "worker",
            "system_prompt": "...",
            "parent_id": "ghost-parent",  # ghost parent doesn't exist
            "child_ids": [],
            "depth": 1,
            "status": "idle",
            "messages": [{"role": "system", "content": "..."}],
            "scratch_dir": str(tmp_path / "orphan"),
            "blocker_reason": "",
            "blocker_needs": "",
            "follow_ups": [],
        },
    }
    Agent.bulk_load(agents)
    orphan = current_org().agents["orphan-1"]
    assert orphan.parent is None
    print("[bulk_load_with_missing_parent_orphans_gracefully] OK")


def test_bulk_load_filters_absent_child_ids(tmp_path: Path) -> None:
    """If parent.child_ids references an id not in the snapshot dict,
    that entry should drop silently rather than crash."""
    current_org().agents.clear()
    current_org().scratch_root = str(tmp_path)
    current_org().workspace_root = str(tmp_path)
    agents = {
        "ceo-1": {
            "id": "ceo-1",
            "name": "CEO",
            "role_type": "ceo",
            "system_prompt": "...",
            "parent_id": None,
            "child_ids": ["real-kid", "missing-kid"],
            "depth": 0,
            "status": "idle",
            "messages": [{"role": "system", "content": "..."}],
            "scratch_dir": str(tmp_path / "ceo"),
            "blocker_reason": "",
            "blocker_needs": "",
            "follow_ups": [],
        },
        "real-kid": {
            "id": "real-kid",
            "name": "Real",
            "role_type": "worker",
            "system_prompt": "...",
            "parent_id": "ceo-1",
            "child_ids": [],
            "depth": 1,
            "status": "idle",
            "messages": [{"role": "system", "content": "..."}],
            "scratch_dir": str(tmp_path / "real"),
            "blocker_reason": "",
            "blocker_needs": "",
            "follow_ups": [],
        },
    }
    Agent.bulk_load(agents)
    ceo = current_org().agents["ceo-1"]
    # Only the real kid links; missing-kid is dropped.
    assert len(ceo.children) == 1
    assert ceo.children[0].id == "real-kid"
    print("[bulk_load_filters_absent_child_ids] OK")


# ---------------------------------------------------------------------------
# MCP _register_mcp_tool name-collision auto-namespacing
# ---------------------------------------------------------------------------


def test_mcp_register_namespaces_on_collision() -> None:
    """If two MCP servers report a tool with the same name, the second
    gets prefixed by `<server>__<tool>` rather than overwriting."""
    from taskgenie.mcp_client import MCPClient

    # Reserve a name as if a built-in already exists. Put the
    # register call INSIDE the try block: prior test pollution could
    # otherwise raise here, and the finally that would unregister
    # `_collision_target` would never run.
    pre_existing_schema = {
        "type": "function",
        "function": {
            "name": "_collision_target",
            "description": "pre-existing",
            "parameters": {"type": "object", "properties": {}},
        },
    }

    class _FakeTool:
        name = "_collision_target"
        description = "from MCP"
        inputSchema: ClassVar[dict[str, Any]] = {"type": "object", "properties": {}}

    client = MCPClient()
    try:
        # Defensive: if a prior test polluted REGISTRY with the same
        # name, unregister it first so this test starts from a known
        # state. (Idempotent if the name isn't there.)
        try:
            REGISTRY.unregister("_collision_target")
        except KeyError:
            pass
        REGISTRY.register(pre_existing_schema, kind="work", version="0.1")
        client._register_mcp_tool("server-x", _FakeTool())
        # Original is intact under its name.
        assert REGISTRY.get("_collision_target") is not None
        # Namespaced form was registered.
        assert REGISTRY.get("server-x___collision_target") is not None
        # The MCP-registered name should be tracked on the client.
        assert "server-x___collision_target" in client.registered_tools
    finally:
        try:
            REGISTRY.unregister("_collision_target")
        except KeyError:
            pass
        try:
            REGISTRY.unregister("server-x___collision_target")
        except KeyError:
            pass
    print("[mcp_register_namespaces_on_collision] OK")


def test_mcp_register_records_error_on_double_collision() -> None:
    """If even the namespaced form collides, the client should record a
    connect_errors entry naming the server."""
    from taskgenie.mcp_client import MCPClient

    REGISTRY.register(
        {
            "type": "function",
            "function": {
                "name": "_dup",
                "description": "x",
                "parameters": {"type": "object", "properties": {}},
            },
        },
        kind="work",
        version="0.1",
    )
    REGISTRY.register(
        {
            "type": "function",
            "function": {
                "name": "srv___dup",
                "description": "x",
                "parameters": {"type": "object", "properties": {}},
            },
        },
        kind="work",
        version="0.1",
    )

    class _Tool:
        name = "_dup"
        description = "d"
        inputSchema: ClassVar[dict[str, Any]] = {"type": "object", "properties": {}}

    client = MCPClient()
    try:
        client._register_mcp_tool("srv", _Tool())
        # No registration happened.
        assert client.registered_tools == []
        # Error recorded.
        err = client.connect_errors.get("srv", "")
        assert "name conflict" in err, err
    finally:
        REGISTRY.unregister("_dup")
        REGISTRY.unregister("srv___dup")
    print("[mcp_register_records_error_on_double_collision] OK")


# ---------------------------------------------------------------------------
# Resume of status="asking"
# ---------------------------------------------------------------------------


def _runner_for(session: Session, ceo: Agent, broker: PromptBroker) -> SessionRunner:
    return SessionRunner(
        session,
        ceo,
        broker=broker,
        console=quiet_console(),
        event_logger=None,
        options=RunOptions(),
    )


def test_resume_of_asking_session_takes_question_branch(tmp_path: Path) -> None:
    """A session quit mid-question has status='asking' + an unresolved
    `question` entry in history. Resume must ask that question again (not
    the blocker or follow-up prompt); cancelling it ends the resume
    cleanly with exit code 0."""
    with _isolated_data_paths(tmp_path):
        current_org().agents.clear()
        current_org().scratch_root = str(tmp_path)
        current_org().workspace_root = str(tmp_path)
        session = Session.create("asking test")
        ceo = Agent(name="CEO", role_type="ceo", system_prompt="...")
        session.set_ceo(ceo.id)
        session.mark_question(
            {"question": "X or Y?", "options": ["X", "Y"], "context": ""}
        )
        session.snapshot_agents(
            {aid: a.to_dict() for aid, a in current_org().agents.items()}
        )
        session.save()
        assert session.data.status == "asking"

        plan = plan_resume(session)
        assert plan.kind == "question", plan
        assert plan.data["question"] == "X or Y?"
        assert plan.data["options"] == ["X", "Y"]

        broker = PromptBroker()
        prompts = auto_answer(broker, [None])  # the user cancels
        rc = asyncio.run(_runner_for(session, ceo, broker).run(plan=plan))

        assert rc == 0
        assert [p.kind for p in prompts] == ["question"]
    print("[resume_of_asking_session_takes_question_branch] OK")


# ---------------------------------------------------------------------------
# R12 + R13: Ctrl+C -> snapshot, exit 130, nothing left running
# ---------------------------------------------------------------------------


class _BlockingLLM:
    """Never answers: the CEO is stuck mid-call when the cancel arrives."""

    async def model_name(self) -> str:
        return "blocking"

    async def chat(self, *a, **kw):
        await asyncio.Event().wait()
        return {"content": "never", "tool_calls": []}


def test_runner_snapshots_and_returns_130_when_cancelled(tmp_path: Path) -> None:
    """Python 3.11+'s asyncio.Runner turns SIGINT into a cancel of the main
    task. The runner must catch it, snapshot (so --resume works), return
    130, and leave no CEO task running."""
    with _isolated_data_paths(tmp_path):
        current_org().agents.clear()
        current_org().scratch_root = str(tmp_path)
        current_org().workspace_root = str(tmp_path)
        session = Session.create("ctrl-c test")
        ceo = Agent(name="CEO", role_type="ceo", system_prompt="...")

        async def scenario() -> tuple[int, list[Any]]:
            baseline = set(asyncio.all_tasks())
            runner = _runner_for(session, ceo, PromptBroker())
            task = asyncio.create_task(runner.run("msg"))
            await asyncio.sleep(0.05)
            task.cancel()
            rc = await task
            leftover = [
                t
                for t in asyncio.all_tasks() - baseline
                if not t.done() and t is not asyncio.current_task()
            ]
            return rc, leftover

        original = agent_module.LLM
        agent_module.LLM = _BlockingLLM()  # type: ignore[assignment]
        try:
            rc, leftover = asyncio.run(scenario())
        finally:
            agent_module.LLM = original

        assert rc == 130, rc
        assert leftover == [], f"dangling tasks: {leftover}"
        loaded = Session.load(session.session_id)
        assert loaded.data.ceo_id == ceo.id
        assert loaded.data.agents[ceo.id]["status"] == "interrupted"
    print("[runner_snapshots_and_returns_130_when_cancelled] OK")


# ---------------------------------------------------------------------------
# R22: activity log trims large tool arguments
# ---------------------------------------------------------------------------


def test_view_model_tool_call_truncates_large_string_arg_values() -> None:
    vm = ViewModel(None)
    vm.apply(Event("spawn", "a1", "Worker", data={"role_type": "worker", "depth": 1}))
    big = "x" * 5000
    vm.apply(
        Event(
            "tool_call",
            "a1",
            "Worker",
            data={
                "tool": "write_workspace",
                "args": {"path": "game.py", "content": big},
            },
        )
    )
    entry = vm.agents["a1"].activity_log[0]
    stored = entry["tool_args"]["content"]
    assert len(stored) < len(big), f"content not truncated; stored {len(stored)} chars"
    assert entry["tool_args"]["path"] == "game.py"
    print("[view_model_tool_call_truncates_large_string_arg_values] OK")


# ---------------------------------------------------------------------------
# R27: resume snapshots after every mark_*
# ---------------------------------------------------------------------------


class _CrashingLLM:
    async def model_name(self) -> str:
        return "crashing"

    async def chat(self, *a, **kw):
        raise RuntimeError("crashed during run")


def test_resume_snapshots_after_mark_answer(tmp_path: Path) -> None:
    """After the user answers a paused question, the session state must be
    flushed to disk before the CEO's next turn -- otherwise a crash during
    that turn would re-ask the same question on the next resume."""
    with _isolated_data_paths(tmp_path):
        current_org().agents.clear()
        current_org().scratch_root = str(tmp_path)
        current_org().workspace_root = str(tmp_path)
        session = Session.create("snapshot-after-mark")
        ceo = Agent(name="CEO", role_type="ceo", system_prompt="...")
        session.set_ceo(ceo.id)
        session.mark_question({"question": "X?", "options": [], "context": ""})
        session.snapshot_agents(
            {aid: a.to_dict() for aid, a in current_org().agents.items()}
        )
        session.save()

        broker = PromptBroker()
        auto_answer(broker, ["the answer", None])
        original = agent_module.LLM
        agent_module.LLM = _CrashingLLM()  # type: ignore[assignment]
        try:
            rc = asyncio.run(
                _runner_for(session, ceo, broker).run(plan=plan_resume(session))
            )
        finally:
            agent_module.LLM = original

        assert rc == 1  # the crashed turn surfaced as an error; the user ended
        reloaded = Session.load(session.session_id)
        kinds = [h["kind"] for h in reloaded.data.history]
        assert "answer" in kinds, f"R27 broken: answer not snapshotted; kinds={kinds}"
        assert kinds.index("answer") < kinds.index("error")
        ans = next(h for h in reloaded.data.history if h["kind"] == "answer")
        assert ans["text"] == "the answer"
    print("[resume_snapshots_after_mark_answer] OK")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


class _NoopMCP:
    """Stand-in MCPClient for tests that don't actually need MCP.

    Instance attributes (not class-level) so each _NoopMCP() owns its
    own empty list/dict -- prevents the classic mutable-default leak
    where one test mutating `mcp.connect_errors['x']='y'` would
    contaminate every subsequent instance.
    """

    def __init__(self) -> None:
        self.registered_tools: list = []
        self.connect_errors: dict = {}

    async def close(self) -> None:
        pass

    @classmethod
    async def from_config(cls, _path: str) -> _NoopMCP:
        return cls()


# ---------------------------------------------------------------------------
# Anchor test: prompt section the terse runtime message depends on
# ---------------------------------------------------------------------------


def test_ceo_prompt_still_carries_followup_anchor() -> None:
    """`_build_followup_message` now sends one terse line on follow-up
    turns and leans on the CEO prompt's FOLLOW-UP TURNS section for
    the team-persistence / list_workspace / re-assign-vs-rehire-vs-fire
    guidance. If a future prompt refactor removes or renames that
    section, follow-ups silently lose the guidance with no test
    failing. Anchor the dependency."""
    from taskgenie.prompts import CEO_ROLE_PROMPT

    assert "FOLLOW-UP" in CEO_ROLE_PROMPT, (
        "CEO_ROLE_PROMPT no longer contains a FOLLOW-UP section "
        "that _build_followup_message offloads guidance onto. Either "
        "restore the section or re-inline the guidance in "
        "_build_followup_message."
    )
    # Spot-check the four key concepts the runtime message used to
    # carry inline.
    section_lower = CEO_ROLE_PROMPT.lower()
    for keyword in ("list_workspace", "re-assign", "rehire", "fire"):
        assert keyword in section_lower, (
            f"CEO prompt is missing follow-up keyword {keyword!r}; "
            "the terse _build_followup_message assumes the prompt covers it"
        )
    print("[ceo_prompt_still_carries_followup_anchor] OK")


# ---------------------------------------------------------------------------
# Copy tools (new in this PR): scratch <-> workspace, bytes off-context
# ---------------------------------------------------------------------------


async def test_copy_to_workspace_create_mode(tmp_path: Path) -> None:
    from taskgenie.tools.work import _copy_to_workspace

    scratch = tmp_path / "scratch"
    ws = tmp_path / "ws"
    scratch.mkdir()
    ws.mkdir()
    (scratch / "out.bin").write_bytes(b"\x00\x01\x02hello\xff")

    class _A:
        scratch_dir = str(scratch)
        workspace_dir = str(ws)
        messages: ClassVar[list] = []
        read_workspace_paths: ClassVar[set] = set()

    result = await _copy_to_workspace(
        _A(), {"scratch_path": "out.bin", "workspace_path": "deliv.bin"}
    )
    assert "copied" in result, result
    assert (ws / "deliv.bin").read_bytes() == b"\x00\x01\x02hello\xff"
    print("[copy_to_workspace_create_mode] OK")


async def test_copy_to_workspace_create_refuses_existing(tmp_path: Path) -> None:
    from taskgenie.tools.work import _copy_to_workspace

    scratch = tmp_path / "scratch"
    ws = tmp_path / "ws"
    scratch.mkdir()
    ws.mkdir()
    (scratch / "src.txt").write_text("new", encoding="utf-8")
    (ws / "dst.txt").write_text("existing", encoding="utf-8")

    class _A:
        scratch_dir = str(scratch)
        workspace_dir = str(ws)
        messages: ClassVar[list] = []
        read_workspace_paths: ClassVar[set] = set()

    result = await _copy_to_workspace(
        _A(),
        {"scratch_path": "src.txt", "workspace_path": "dst.txt", "mode": "create"},
    )
    assert "ERROR" in result and "already exists" in result, result
    # Destination unchanged.
    assert (ws / "dst.txt").read_text(encoding="utf-8") == "existing"
    print("[copy_to_workspace_create_refuses_existing] OK")


async def test_copy_to_workspace_overwrite_warns_after_read(tmp_path: Path) -> None:
    """If the worker previously read_workspace'd the destination path,
    copy_to_workspace(mode='overwrite') follows the same rule as
    write_workspace(mode='overwrite'): only a version the agent has seen
    (otherwise the copy tool becomes a workaround for it)."""
    from taskgenie.tools.work import _copy_to_workspace

    scratch = tmp_path / "scratch"
    ws = tmp_path / "ws"
    scratch.mkdir()
    ws.mkdir()
    (scratch / "src.txt").write_text("v2", encoding="utf-8")
    (ws / "draft.md").write_text("v1", encoding="utf-8")

    class _A:
        scratch_dir = str(scratch)
        workspace_dir = str(ws)
        messages: ClassVar[list] = []
        read_workspace_paths: ClassVar[set] = {"draft.md"}
        workspace_stamps: ClassVar[dict] = {}

    args = {
        "scratch_path": "src.txt",
        "workspace_path": "draft.md",
        "mode": "overwrite",
    }
    # Never seen this version (read long ago, changed since): refused.
    result = await _copy_to_workspace(_A(), args)
    assert "refused" in result, result
    assert (ws / "draft.md").read_text(encoding="utf-8") == "v1"
    # Seen it: copied over.
    from taskgenie.tools.work import _file_info

    await _file_info(_A(), {"paths": ["draft.md"]})
    result = await _copy_to_workspace(_A(), args)
    assert "copied" in result, result
    assert (ws / "draft.md").read_text(encoding="utf-8") == "v2"
    print("[copy_to_workspace_overwrite_warns_after_read] OK")


async def test_copy_to_workspace_missing_source(tmp_path: Path) -> None:
    from taskgenie.tools.work import _copy_to_workspace

    scratch = tmp_path / "scratch"
    ws = tmp_path / "ws"
    scratch.mkdir()
    ws.mkdir()

    class _A:
        scratch_dir = str(scratch)
        workspace_dir = str(ws)
        messages: ClassVar[list] = []
        read_workspace_paths: ClassVar[set] = set()

    result = await _copy_to_workspace(
        _A(), {"scratch_path": "nope.txt", "workspace_path": "out.txt"}
    )
    assert "ERROR" in result and "does not exist" in result, result
    print("[copy_to_workspace_missing_source] OK")


async def test_copy_from_workspace_basic(tmp_path: Path) -> None:
    from taskgenie.tools.work import _copy_from_workspace

    scratch = tmp_path / "scratch"
    ws = tmp_path / "ws"
    scratch.mkdir()
    ws.mkdir()
    (ws / "input.bin").write_bytes(b"\x80\x81binary\x00data")

    class _A:
        scratch_dir = str(scratch)
        workspace_dir = str(ws)
        messages: ClassVar[list] = []
        read_workspace_paths: ClassVar[set] = set()

    a = _A()
    result = await _copy_from_workspace(
        a, {"workspace_path": "input.bin", "scratch_path": "local.bin"}
    )
    assert "copied" in result, result
    assert (scratch / "local.bin").read_bytes() == b"\x80\x81binary\x00data"
    # The copy records the workspace path in read_workspace_paths so a
    # later copy_to_workspace(mode='overwrite') back to it warns.
    assert "input.bin" in a.read_workspace_paths
    print("[copy_from_workspace_basic] OK")


async def test_copy_from_workspace_missing_source(tmp_path: Path) -> None:
    from taskgenie.tools.work import _copy_from_workspace

    scratch = tmp_path / "scratch"
    ws = tmp_path / "ws"
    scratch.mkdir()
    ws.mkdir()

    class _A:
        scratch_dir = str(scratch)
        workspace_dir = str(ws)
        messages: ClassVar[list] = []
        read_workspace_paths: ClassVar[set] = set()

    result = await _copy_from_workspace(
        _A(), {"workspace_path": "missing.md", "scratch_path": "local.md"}
    )
    assert "ERROR" in result and "does not exist" in result, result
    print("[copy_from_workspace_missing_source] OK")


def test_copy_tools_registered_as_worker_only() -> None:
    """Copy tools follow the same kind='work' policy as write_workspace
    / edit_workspace -- workers only, not managers or CEO. If someone
    bumps the kind to 'both' silently, the test should catch it."""
    work_sig = REGISTRY.signature("work")
    mgmt_sig = REGISTRY.signature("management")
    ceo_sig = REGISTRY.signature("ceo")
    for name in ("copy_to_workspace", "copy_from_workspace"):
        assert name in work_sig, f"{name} should be a work-kind tool"
        assert name not in mgmt_sig, f"{name} should NOT be on managers"
        assert name not in ceo_sig, f"{name} should NOT be on CEO"
    print("[copy_tools_registered_as_worker_only] OK")


# ---------------------------------------------------------------------------
# Drain-only-on-terminal: the round-3-fix-fix
# ---------------------------------------------------------------------------


async def test_run_drain_skips_on_question_return(tmp_path: Path) -> None:
    """Q-and-A inter-turn pauses must NOT cancel in-flight children;
    the parent re-invokes run() with the user's answer and expects
    pending assignment handles to still be awaitable. Verifies the
    drain-only-on-terminal fix."""
    import json as _json

    from taskgenie.result import RunResult

    current_org().agents.clear()
    current_org().scratch_root = str(tmp_path / "scratch")
    current_org().workspace_root = str(tmp_path / "ws")
    Path(current_org().scratch_root).mkdir(exist_ok=True)
    Path(current_org().workspace_root).mkdir(exist_ok=True)
    ceo = Agent(name="CEO", role_type="ceo", system_prompt=CEO_ROLE_PROMPT)

    # Plant a fake long-running child task that the drain would
    # otherwise cancel.
    async def _slow() -> RunResult:
        await asyncio.Event().wait()
        return RunResult(kind="done", report="never")

    fake_task = asyncio.create_task(_slow(), name="task-fake")
    ceo.task_assignments["task-fake"] = fake_task
    # Let it actually start.
    await asyncio.sleep(0.01)
    assert not fake_task.done()

    # Scripted LLM: emit ask_user in turn 1.
    class _AskOnce:
        async def model_name(self) -> str:
            return "ask"

        async def chat(self, *a, **kw):
            return {
                "content": "need clarification",
                "tool_calls": [
                    {
                        "id": "call_ask",
                        "name": "ask_user",
                        "arguments": _json.dumps({"question": "X?"}),
                    }
                ],
            }

    original_llm = agent_module.LLM
    agent_module.LLM = _AskOnce()
    try:
        try:
            result = await ceo.run("do the thing")
        finally:
            agent_module.LLM = original_llm

        assert result.kind == "question", result
        # The drain MUST have skipped: the fake task is still alive
        # AT THIS POINT. Check before we clean up below.
        assert not fake_task.done(), (
            "drain incorrectly cancelled in-flight child task on question return; "
            "parent will re-call run() expecting that handle to still be awaitable"
        )
    finally:
        # Always clean up the dangling task we planted, regardless of
        # assertion outcome -- otherwise it leaks into the next test
        # via asyncio.all_tasks().
        if not fake_task.done():
            fake_task.cancel()
            try:
                await fake_task
            except asyncio.CancelledError:
                pass
    print("[run_drain_skips_on_question_return] OK")


async def test_run_drain_fires_on_done_return(tmp_path: Path) -> None:
    """Inverse of the above: on a terminal kind=done return, the drain
    SHOULD reap in-flight children (the agent isn't coming back)."""
    import json as _json

    from taskgenie.result import RunResult

    current_org().agents.clear()
    current_org().scratch_root = str(tmp_path / "scratch2")
    current_org().workspace_root = str(tmp_path / "ws2")
    Path(current_org().scratch_root).mkdir(exist_ok=True)
    Path(current_org().workspace_root).mkdir(exist_ok=True)
    ceo = Agent(name="CEO", role_type="ceo", system_prompt=CEO_ROLE_PROMPT)

    async def _slow() -> RunResult:
        await asyncio.Event().wait()
        return RunResult(kind="done", report="never")

    fake_task = asyncio.create_task(_slow(), name="task-fake")
    ceo.task_assignments["task-fake"] = fake_task
    await asyncio.sleep(0.01)
    assert not fake_task.done()

    class _CompleteOnce:
        async def model_name(self) -> str:
            return "complete"

        async def chat(self, *a, **kw):
            return {
                "content": "done",
                "tool_calls": [
                    {
                        "id": "call_done",
                        "name": "complete",
                        "arguments": _json.dumps({"report": "all done"}),
                    }
                ],
            }

    original_llm = agent_module.LLM
    agent_module.LLM = _CompleteOnce()
    try:
        result = await ceo.run("do it")
    finally:
        agent_module.LLM = original_llm

    assert result.kind == "done", result
    # Drain MUST have reaped the in-flight child.
    assert fake_task.done(), (
        "drain didn't run on kind=done; fake_task should have been cancelled+gathered"
    )
    print("[run_drain_fires_on_done_return] OK")


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------


async def _async_tests(tmp_root: Path) -> None:
    # Create subdirs the async tests need (sync runner creates its own).
    for sub in (
        "r13",
        "copy1",
        "copy2",
        "copy3",
        "copy4",
        "copy5",
        "copy6",
        "drainq",
        "draind",
    ):
        (tmp_root / sub).mkdir(exist_ok=True)
    await test_tool_fire_cancels_pending_child_task()
    # Copy tools
    await test_copy_to_workspace_create_mode(tmp_root / "copy1")
    await test_copy_to_workspace_create_refuses_existing(tmp_root / "copy2")
    await test_copy_to_workspace_overwrite_warns_after_read(tmp_root / "copy3")
    await test_copy_to_workspace_missing_source(tmp_root / "copy4")
    await test_copy_from_workspace_basic(tmp_root / "copy5")
    await test_copy_from_workspace_missing_source(tmp_root / "copy6")
    # Drain-on-terminal
    await test_run_drain_skips_on_question_return(tmp_root / "drainq")
    await test_run_drain_fires_on_done_return(tmp_root / "draind")


def _sync_tests(tmp_root: Path) -> None:
    for sub in (
        "bulk1",
        "bulk2",
        "mcp",
        "asking",
        "ctrlc",
        "r27",
        "r13",
        "copy1",
        "copy2",
        "copy3",
        "copy4",
        "copy5",
        "copy6",
        "drainq",
        "draind",
    ):
        (tmp_root / sub).mkdir(exist_ok=True)
    # to_tool_payload
    test_to_tool_payload_done_kind()
    test_to_tool_payload_blocked_kind()
    test_to_tool_payload_question_kind()
    test_to_tool_payload_exhausted_kind()
    test_to_tool_payload_error_kind()
    test_to_tool_payload_includes_follow_ups_when_present()
    # _tool_review
    test_tool_review_emits_event_and_returns_verdict()
    test_tool_review_rejected_branch()
    test_tool_review_unknown_handle_falls_back_to_question_mark()
    # _tool_rehire
    test_tool_rehire_resets_messages_and_status()
    test_tool_rehire_rejects_non_child()
    test_tool_rehire_rejects_unknown_agent_id()
    # _tool_fire (sync slice)
    test_tool_fire_does_not_cancel_already_done_task()
    # bulk_load
    test_bulk_load_with_missing_parent_orphans_gracefully(tmp_root / "bulk1")
    test_bulk_load_filters_absent_child_ids(tmp_root / "bulk2")
    # MCP
    test_mcp_register_namespaces_on_collision()
    test_mcp_register_records_error_on_double_collision()
    # resume of asking
    test_resume_of_asking_session_takes_question_branch(tmp_root / "asking")
    # R12 + R13
    test_runner_snapshots_and_returns_130_when_cancelled(tmp_root / "ctrlc")
    # R22
    test_view_model_tool_call_truncates_large_string_arg_values()
    # R27
    test_resume_snapshots_after_mark_answer(tmp_root / "r27")
    # Anchor + copy-tools registration
    test_ceo_prompt_still_carries_followup_anchor()
    test_copy_tools_registered_as_worker_only()


def main() -> int:
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        asyncio.run(_async_tests(root))
        _sync_tests(root)
    print("\nAll polish-coverage tests passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
