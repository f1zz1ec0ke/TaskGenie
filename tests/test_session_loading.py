"""Loading a saved session: files that are broken, old or from a newer
version, agents that were working when it was saved, and tools that have
changed since.

Standalone: `python -m tests.test_session_loading`. No model is used.
"""

from __future__ import annotations

import json
import sys
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Any

from taskgenie.agent import Agent, seal_unanswered_tool_calls
from taskgenie.config import CONFIG
from taskgenie.events import BUS, Event
from taskgenie.org import Org, current_org
from taskgenie.runner import snapshot
from taskgenie.session import STATE_FILE, Session, SessionData
from taskgenie.tools.registry import REGISTRY
from tests.helpers import ceo_with_workers, isolated, never_answered

# -- the files ----------------------------------------------------------------------


def _make_session_with_state(tmp_path: Path, state: dict) -> str:
    """Write a state.json directly to disk and return the session_id."""
    object.__setattr__(CONFIG, "data_dir", str(tmp_path / "data"))
    CONFIG.sessions_dir.mkdir(parents=True, exist_ok=True)
    session_id = state["session_id"]
    sub = CONFIG.sessions_dir / session_id
    sub.mkdir(parents=True, exist_ok=True)
    (sub / STATE_FILE).write_text(json.dumps(state), encoding="utf-8")
    return session_id


def _valid_state(session_id: str = "test-sess-1") -> dict:
    """Minimal valid state.json shape."""
    return asdict(
        SessionData(
            session_id=session_id,
            task="test",
            started_at="2026-01-01T00:00:00",
            last_saved_at="2026-01-01T00:00:00",
            status="running",
            ceo_id=None,
        )
    )


def test_load_filters_unknown_future_fields(tmp_path: Path) -> None:
    """A state.json written by a newer version with extra fields should
    still load on an older binary, with the extras tracked for diagnostics."""
    state = _valid_state("load-future-1")
    state["_unrecognised_future_field"] = "from-the-future"
    state["agents_v2"] = {"some": "shape"}
    session_id = _make_session_with_state(tmp_path, state)

    session = Session.load(session_id)
    assert session.data.session_id == session_id
    assert session.data.task == "test"
    # Unknown fields are tracked but didn't crash the load.
    unknown = getattr(session, "_unknown_fields_on_load", [])
    assert "_unrecognised_future_field" in unknown
    assert "agents_v2" in unknown
    print("[load_filters_unknown_future_fields] OK")


def test_load_rejects_corrupt_json(tmp_path: Path) -> None:
    """Half-written / hand-mangled state.json should raise a friendly
    ValueError, not a bare JSONDecodeError that leaks the message."""
    object.__setattr__(CONFIG, "data_dir", str(tmp_path / "data"))
    CONFIG.sessions_dir.mkdir(parents=True, exist_ok=True)
    session_id = "corrupt-sess"
    sub = CONFIG.sessions_dir / session_id
    sub.mkdir(parents=True, exist_ok=True)
    (sub / STATE_FILE).write_text("{ this is not json", encoding="utf-8")

    try:
        Session.load(session_id)
    except ValueError as e:
        assert "corrupt" in str(e).lower()
        assert session_id in str(e)
        print("[load_rejects_corrupt_json] OK")
        return
    raise AssertionError("expected ValueError for corrupt state.json")


def test_load_rejects_missing_required_field(tmp_path: Path) -> None:
    """An incomplete state.json (missing a required dataclass field) must
    raise a friendly ValueError naming what's missing."""
    state = _valid_state("missing-sess")
    del state["task"]  # task is required, no default
    session_id = _make_session_with_state(tmp_path, state)
    try:
        Session.load(session_id)
    except ValueError as e:
        assert "missing" in str(e).lower()
        print("[load_rejects_missing_required_field] OK")
        return
    raise AssertionError("expected ValueError for missing required field")


def test_load_rejects_non_object_root(tmp_path: Path) -> None:
    """state.json must be a JSON object, not a list or scalar."""
    object.__setattr__(CONFIG, "data_dir", str(tmp_path / "data"))
    CONFIG.sessions_dir.mkdir(parents=True, exist_ok=True)
    session_id = "list-sess"
    sub = CONFIG.sessions_dir / session_id
    sub.mkdir(parents=True, exist_ok=True)
    (sub / STATE_FILE).write_text("[1, 2, 3]", encoding="utf-8")
    try:
        Session.load(session_id)
    except ValueError:
        print("[load_rejects_non_object_root] OK")
        return
    raise AssertionError("expected ValueError for non-object root")


def test_loading_refuses_to_lose_agents(tmp_path: Path) -> None:
    """W26: an unreadable agent file was skipped (and then deleted by the
    next save); a session loaded without its agents could be saved empty."""
    with isolated(tmp_path):
        session = Session.create("lose nothing")
        ceo = ceo_with_workers(2)
        snapshot(session, ceo)
        light = Session.load(session.session_id, agents=False)
        try:
            light.save()
            raise AssertionError("saving a session loaded without agents must fail")
        except RuntimeError:
            pass
        entry = next(e for aid, e in light.data.agent_index.items() if aid != ceo.id)
        (session.agents_dir / entry["file"]).unlink()
        try:
            Session.load(session.session_id)
            raise AssertionError("a missing agent file must fail the load")
        except ValueError as e:
            assert "can't be read" in str(e)
    print("[loading_refuses_to_lose_agents] OK")


# -- its agents ---------------------------------------------------------------------


def test_bulk_load_emits_spawns_depth_ordered(tmp_path: Path) -> None:
    """A snapshot dict with a child saved BEFORE its parent (by insertion
    order) must re-emit spawns parent-first so the TUI's root_id ends up
    on the depth-0 CEO, not the depth-1 child."""
    current_org().agents.clear()
    current_org().scratch_root = str(tmp_path)
    current_org().workspace_root = str(tmp_path)

    agents = {
        "child-id": {
            "id": "child-id",
            "name": "Child",
            "role_type": "worker",
            "system_prompt": "...",
            "parent_id": "ceo-id",
            "child_ids": [],
            "depth": 1,
            "status": "idle",
            "messages": [{"role": "system", "content": "..."}],
            "scratch_dir": str(tmp_path / "child"),
            "blocker_reason": "",
            "blocker_needs": "",
            "follow_ups": [],
        },
        "ceo-id": {
            "id": "ceo-id",
            "name": "CEO",
            "role_type": "ceo",
            "system_prompt": "...",
            "parent_id": None,
            "child_ids": ["child-id"],
            "depth": 0,
            "status": "idle",
            "messages": [{"role": "system", "content": "..."}],
            "scratch_dir": str(tmp_path / "ceo"),
            "blocker_reason": "",
            "blocker_needs": "",
            "follow_ups": [],
        },
    }

    probe = BUS.subscribe()
    try:
        Agent.bulk_load(agents)
        events: list[Event] = []
        while not probe.empty():
            events.append(probe.get_nowait())
    finally:
        BUS.unsubscribe(probe)

    spawn_order = [e.agent_id for e in events if e.kind == "spawn"]
    assert spawn_order.index("ceo-id") < spawn_order.index("child-id"), (
        f"depth-0 CEO should spawn before depth-1 child; got {spawn_order}"
    )
    print("[bulk_load_emits_spawns_depth_ordered] OK")


def test_a_saved_working_agent_loads_as_interrupted_and_sealed(tmp_path: Path) -> None:
    """A state.json written mid-turn (the process died) must not resume an
    agent as 'working' or with tool calls that never got a reply."""
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": "s"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "a",
                    "type": "function",
                    "function": {"name": "read_workspace", "arguments": "{}"},
                },
                {
                    "id": "b",
                    "type": "function",
                    "function": {"name": "await_results", "arguments": "{}"},
                },
            ],
        },
        {"role": "tool", "tool_call_id": "a", "content": "ok"},
    ]
    assert seal_unanswered_tool_calls(messages) == 1
    assert [m.get("tool_call_id") for m in messages[2:]] == ["a", "b"]
    assert "no longer live" in messages[3]["content"]
    assert seal_unanswered_tool_calls(messages) == 0, "idempotent"

    with isolated(tmp_path):
        worker = Agent(name="W", role_type="worker", system_prompt="w")
        worker.messages.append(
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "x",
                        "type": "function",
                        "function": {"name": "exec", "arguments": "{}"},
                    }
                ],
            }
        )
        saved = worker.to_dict()
        saved["status"] = "working"
        Agent.bulk_load({saved["id"]: saved})
        loaded = current_org().agents[saved["id"]]
        assert loaded.status == "interrupted"
        assert (
            loaded.messages[-1]
            == {
                "role": "tool",
                "tool_call_id": "x",
                "content": loaded.messages[-1]["content"],
            }
            and "interrupted" in loaded.messages[-1]["content"]
        )
    print("[a_saved_working_agent_loads_as_interrupted_and_sealed] OK")


def test_loading_seals_any_agent_and_saves_it(tmp_path: Path) -> None:
    with isolated(tmp_path):
        session = Session.create("seal on load")
        w = {
            "id": "w",
            "name": "W",
            "role_type": "worker",
            "system_prompt": "w",
            "parent_id": "ceo",
            "child_ids": [],
            "depth": 1,
            "status": "interrupted",
            "scratch_dir": str(session.scratch_root / "w"),
            "messages": [
                {"role": "system", "content": "w"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "c1",
                            "type": "function",
                            "function": {"name": "exec_code", "arguments": "{}"},
                        }
                    ],
                },
            ],
        }
        ceo = {
            "id": "ceo",
            "name": "CEO",
            "role_type": "ceo",
            "system_prompt": "c",
            "parent_id": None,
            "child_ids": ["w"],
            "depth": 0,
            "status": "done",
            "scratch_dir": str(session.scratch_root / "ceo"),
            "messages": [{"role": "system", "content": "c"}],
        }
        session.set_ceo("ceo")
        session.snapshot_agents({"ceo": ceo, "w": w})
        session.save()
        loaded = Session.load(session.session_id)
        org = Org(session.session_id, scratch_root=str(session.scratch_root))
        Agent.bulk_load(loaded.data.agents, org)
        assert (
            never_answered(org.agents["w"].messages) == []
            and org.agents["w"].changed_on_load
        )
        assert not org.agents["ceo"].changed_on_load
        loaded.mark_agents_saved(
            {
                aid: a.save_fingerprint()
                for aid, a in org.agents.items()
                if not a.changed_on_load
            }
        )
        org.agents["ceo"].messages.append({"role": "user", "content": "go on"})
        from taskgenie.runner import _stage

        _stage(loaded, org.agents["ceo"])
        loaded.save()
        disk = Session.load(session.session_id, agents=False).load_agent("w")
        assert disk is not None and never_answered(disk["messages"]) == [], (
            "the repair was saved"
        )
    print("[loading_seals_any_agent_and_saves_it] OK")


# -- its tools ----------------------------------------------------------------------


def test_ceo_tool_change_surfaces_in_diff(tmp_path: Path) -> None:
    """A change to a ceo-only tool (e.g. ask_user) must show up in the
    resume-time tool diff. Pre-fix, the ceo bucket was never persisted."""
    object.__setattr__(CONFIG, "data_dir", str(tmp_path / "data"))
    CONFIG.sessions_dir.mkdir(parents=True, exist_ok=True)
    current_org().agents.clear()
    session = Session.create("ceo-diff-test")
    session.save()

    # Persisted signature must include a "ceo" bucket.
    assert "ceo" in session.data.tool_signature
    saved_ceo_names = set(session.data.tool_signature["ceo"])
    assert "ask_user" in saved_ceo_names

    # Simulate the ceo-only schema changing by registering a NEW ceo-only tool.
    fake_schema = {
        "type": "function",
        "function": {
            "name": "_fake_ceo_tool",
            "description": "test only",
            "parameters": {"type": "object", "properties": {}},
        },
    }
    REGISTRY.register(fake_schema, kind="ceo", version="1.0")
    try:
        # Reload and diff.
        reloaded = Session.load(session.session_id)
        diff = reloaded.diff_tools_against(
            REGISTRY.signature("management"),
            REGISTRY.signature("work"),
            REGISTRY.signature("ceo"),
        )
        assert diff is not None
        assert "_fake_ceo_tool" in diff
        assert "CEO-only tools" in diff
    finally:
        REGISTRY.unregister("_fake_ceo_tool")
    print("[ceo_tool_change_surfaces_in_diff] OK")


# diff_tools_against ignores missing buckets (sessions saved before the CEO
# had one).
def test_diff_tools_against_skips_missing_bucket(tmp_path: Path) -> None:
    object.__setattr__(CONFIG, "data_dir", str(tmp_path / "data"))
    try:
        session = Session.create("pre-r2-sim")
        session.save()
        # Simulate a pre-round-two snapshot by removing the ceo bucket.
        session.data.tool_signature.pop("ceo", None)

        diff = session.diff_tools_against(
            REGISTRY.signature("management"),
            REGISTRY.signature("work"),
            REGISTRY.signature("ceo"),
        )
        # The mgmt + work buckets WERE saved (they always have been) and
        # match current, so no diff. The missing ceo bucket should NOT
        # report all current ceo tools as new.
        assert diff is None or "ask_user" not in diff, (
            f"pre-r2 session resume triggered false-positive ceo diff: {diff!r}"
        )
        print("[diff_tools_against_skips_missing_bucket] OK")
    finally:
        object.__setattr__(CONFIG, "data_dir", ".taskgenie")


def main() -> int:
    root = Path(tempfile.mkdtemp(prefix="tg-session-loading-"))
    for name in (
        "load-filters-unknown",
        "load-rejects-corrupt",
        "load-rejects-missing",
        "load-rejects-non",
        "lose",
        "bulk-load-emits",
        "load",
        "seal",
        "ceo-tool-change",
        "diff-tools-against",
    ):
        (root / name).mkdir()
    test_load_filters_unknown_future_fields(root / "load-filters-unknown")
    test_load_rejects_corrupt_json(root / "load-rejects-corrupt")
    test_load_rejects_missing_required_field(root / "load-rejects-missing")
    test_load_rejects_non_object_root(root / "load-rejects-non")
    test_loading_refuses_to_lose_agents(root / "lose")
    test_bulk_load_emits_spawns_depth_ordered(root / "bulk-load-emits")
    test_a_saved_working_agent_loads_as_interrupted_and_sealed(root / "load")
    test_loading_seals_any_agent_and_saves_it(root / "seal")
    test_ceo_tool_change_surfaces_in_diff(root / "ceo-tool-change")
    test_diff_tools_against_skips_missing_bucket(root / "diff-tools-against")
    print("All session-loading tests passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
