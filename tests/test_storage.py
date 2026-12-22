"""Saving and replaying sessions at scale: per-agent files rewritten only
when they change, streaming event reads, the row index and view
checkpoints (taskgenie/session.py, event_logger.py, replay.py).

Standalone: `python -m tests.test_storage`. No model is used.
"""

from __future__ import annotations

import asyncio
import contextlib
import io
import json
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

from taskgenie import replay as replay_module
from taskgenie import session as session_module
from taskgenie.__main__ import _delete_session
from taskgenie.agent import Agent
from taskgenie.event_logger import iter_events, read_events
from taskgenie.org import current_org
from taskgenie.replay import EventIndex, build_view, index_for, update_checkpoint
from taskgenie.runner import snapshot
from taskgenie.session import Session, agent_file_name
from taskgenie.versions import WorkspaceVersions, git_dir_for
from taskgenie.viewmodel import ViewModel
from tests.test_web_ui import isolated


def _count_writes() -> tuple[list[str], Any]:
    written: list[str] = []
    original = session_module._atomic_write_text

    def counting(path, text):
        written.append(Path(path).name)
        return original(path, text)

    session_module._atomic_write_text = counting
    return written, original


def test_only_changed_agents_are_rewritten(tmp_path: Path) -> None:
    with isolated(tmp_path):
        session = Session.create("storage task")
        ceo = Agent(name="CEO", role_type="ceo", system_prompt="c")
        kids = [
            Agent(
                name=f"W{i}", role_type="worker", system_prompt="w", parent=ceo, depth=1
            )
            for i in range(5)
        ]
        ceo.children = kids
        written, original = _count_writes()
        try:
            snapshot(session, ceo)
            assert len([w for w in written if w != "state.json"]) == 6, written
            written.clear()
            snapshot(session, ceo)
            assert written == ["state.json"], "nothing changed: only the index"
            written.clear()
            journals = {
                aid: (session.agents_dir / e["journal"]).stat().st_size
                for aid, e in session.data.agent_index.items()
            }
            kids[2].messages.append({"role": "user", "content": "more work"})
            kids[4]._set_status("working")
            snapshot(session, ceo)
            # W2's message is appended to its journal; W4's status is in its
            # head, the only head rewritten. Nobody else's files are touched.
            assert sorted(written) == sorted(
                [
                    agent_file_name(kids[4].id, session.data.save_generation),
                    "state.json",
                ]
            ), written
            entry = session.data.agent_index[kids[2].id]
            journal = (session.agents_dir / entry["journal"]).read_bytes()
            assert entry["messages"] == len(kids[2].messages) == journal.count(b"\n")
            assert b"more work" in journal.splitlines()[-1]
            for aid, size in journals.items():
                now = (
                    (session.agents_dir / session.data.agent_index[aid]["journal"])
                    .stat()
                    .st_size
                )
                assert (now > size) == (aid == kids[2].id), aid
        finally:
            session_module._atomic_write_text = original

        state = json.loads(session.state_path.read_text(encoding="utf-8"))
        assert state["state_format"] == 3 and state["agents"] == {}
        assert set(state["agent_index"]) == {ceo.id, *(k.id for k in kids)}

        # A fired-and-forgotten agent's files go once it's left the org --
        # a save later (readers of the previous state.json may need them).
        gone = kids.pop()
        ceo.children = kids
        current_org().agents.pop(gone.id)
        snapshot(session, ceo)
        prefix = agent_file_name(gone.id, 0).rsplit("-g", 1)[0]
        assert any(f.name.startswith(prefix) for f in session.agents_dir.iterdir())
        snapshot(session, ceo)
        assert not any(f.name.startswith(prefix) for f in session.agents_dir.iterdir())

        loaded = Session.load(session.session_id)
        assert set(loaded.data.agents) == {ceo.id, *(k.id for k in kids)}
        assert loaded.data.agents[kids[2].id]["messages"][-1]["content"] == "more work"
        light = Session.load(session.session_id, agents=False)
        assert light.data.agents == {} and light.load_agent(kids[0].id)["name"] == "W0"
        row = next(
            r for r in Session.list_all() if r["session_id"] == session.session_id
        )
        assert row["agent_count"] == 5
    print("[only_changed_agents_are_rewritten] OK")


def test_resumed_agents_are_not_rewritten_until_they_change(tmp_path: Path) -> None:
    with isolated(tmp_path):
        session = Session.create("resume storage")
        ceo = Agent(name="CEO", role_type="ceo", system_prompt="c")
        worker = Agent(
            name="W", role_type="worker", system_prompt="w", parent=ceo, depth=1
        )
        ceo.children = [worker]
        snapshot(session, ceo)

        loaded = Session.load(session.session_id)
        Agent.bulk_load(loaded.data.agents)
        org = current_org()
        loaded.mark_agents_saved(
            {aid: a.save_fingerprint() for aid, a in org.agents.items()}
        )
        written, original = _count_writes()
        try:
            snapshot(loaded, org.agents[ceo.id])
            assert written == ["state.json"], written
        finally:
            session_module._atomic_write_text = original
    print("[resumed_agents_are_not_rewritten_until_they_change] OK")


def test_format_one_sessions_still_load_and_convert(tmp_path: Path) -> None:
    with isolated(tmp_path):
        session = Session.create("old format")
        ceo = Agent(name="CEO", role_type="ceo", system_prompt="c")
        old_state = {
            "session_id": session.session_id,
            "task": "old format",
            "started_at": "2026-01-01T00:00:00",
            "last_saved_at": "2026-01-01T00:00:00",
            "status": "done",
            "ceo_id": ceo.id,
            "project_dir": str(session.project_dir),
            "agents": {ceo.id: ceo.to_dict()},
            "history": [],
            "tool_signature": {},
        }
        session.state_path.write_text(json.dumps(old_state), encoding="utf-8")
        loaded = Session.load(session.session_id)
        assert loaded.data.state_format == 1 and ceo.id in loaded.data.agents
        row = next(
            r for r in Session.list_all() if r["session_id"] == session.session_id
        )
        assert row["agent_count"] == 1
        loaded.save()
        again = Session.load(session.session_id)
        assert (
            again.data.state_format == 3 and again.data.agents[ceo.id]["name"] == "CEO"
        )
    print("[format_one_sessions_still_load_and_convert] OK")


def test_agent_file_names_are_safe() -> None:
    for aid in ("CEO-abc123", "../../etc-1", "a/b\\c:d-2", "x" * 300):
        name = agent_file_name(aid, 12)
        assert (
            "/" not in name
            and "\\" not in name
            and ":" not in name
            and ".." not in name
        )
        assert name.endswith(".json") and len(name) < 90
    assert agent_file_name("a/b-1", 1) != agent_file_name("a_b-1", 1), "no collisions"
    assert agent_file_name("a-1", 1) != agent_file_name("a-1", 2), (
        "a save never overwrites"
    )
    print("[agent_file_names_are_safe] OK")


def _write_rows(path: Path, rows: list[dict[str, Any]], partial: str = "") -> None:
    with path.open("a", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
        f.write(partial)


def _ev(kind: str, aid: str, ts: float, **data: Any) -> dict[str, Any]:
    return {
        "kind": kind,
        "agent_id": aid,
        "agent_name": aid.upper(),
        "ts": ts,
        "data": data,
    }


def test_event_index_and_streaming_reads(tmp_path: Path) -> None:
    log = tmp_path / "events.jsonl"
    _write_rows(
        log, [_ev("spawn", f"a{i}", float(i), role_type="worker") for i in range(10)]
    )
    idx = EventIndex(log).refresh()
    assert (
        len(idx) == 10 and idx.row_at(idx.end) == 10 and idx.row_at(idx.starts[3]) == 3
    )
    assert idx.row_at(idx.starts[3] + 1) is None
    # A row still being written isn't indexed or read until it's complete.
    _write_rows(
        log, [_ev("state", "a1", 10.0, status="working")], partial='{"kind": "sta'
    )
    idx.refresh()
    assert len(idx) == 11
    assert len(list(iter_events(log))) == 11
    with log.open("a", encoding="utf-8", newline="\n") as f:
        f.write('te", "agent_id": "a2", "ts": 12.0, "data": {"status": "done"}}\n')
    idx.refresh()
    assert len(idx) == 12 and read_events(log)[-1]["data"]["status"] == "done"
    rows = list(iter_events(log, idx.offset_of(10), limit=1))
    assert rows[0][1]["kind"] == "state" and rows[0][0] == idx.offset_of(11)
    marks = idx.marks(count=4)
    assert marks[0] == {"i": 0, "ts": 0.0, "kind": "spawn"} and len(marks) >= 4
    print("[event_index_and_streaming_reads] OK")


def test_checkpoints_give_the_same_view_with_less_reading(tmp_path: Path) -> None:
    with isolated(tmp_path):
        session = Session.create("checkpoint task")
        rows = [_ev("spawn", "ceo", 0.0, role_type="ceo", depth=0)]
        for i in range(40):
            rows.append(
                _ev(
                    "spawn",
                    f"w{i}",
                    1.0 + i,
                    role_type="worker",
                    depth=1,
                    parent_id="ceo",
                )
            )
            rows.append(
                _ev(
                    "tool_call",
                    f"w{i}",
                    1.5 + i,
                    tool="read_workspace",
                    args={"path": "x"},
                )
            )
        _write_rows(session.events_path, rows)

        expected = ViewModel.replay(
            read_events(session.events_path), session.session_id
        )
        assert update_checkpoint(session) == len(rows)

        more = [_ev("state", f"w{i}", 100.0 + i, status="done") for i in range(5)]
        _write_rows(session.events_path, more)
        for row in more:
            expected.apply_dict(row)

        applied: list[str] = []
        original = ViewModel.apply_dict

        def counting(self, row):
            applied.append(row["kind"])
            return original(self, row)

        ViewModel.apply_dict = counting  # type: ignore[method-assign]
        try:
            vm, covered = build_view(session)
        finally:
            ViewModel.apply_dict = original  # type: ignore[method-assign]
        assert covered == len(rows) + len(more)
        assert applied == ["state"] * 5, "only the rows after the checkpoint"

        def comparable(v: ViewModel) -> dict[str, Any]:
            snap = v.snapshot()
            snap.pop("info")
            return snap

        assert comparable(vm) == comparable(expected)

        # Scrubbing back before the checkpoint replays from the top -- and
        # doesn't decode it (tens of MB) to find that out.
        decode = replay_module.view_from_lines
        decoded: list[int] = []

        def noted(lines: list[str]) -> ViewModel:
            decoded.append(len(lines))
            return decode(lines)

        replay_module.view_from_lines = noted  # type: ignore[assignment]
        try:
            early, n = build_view(session, until=3)
        finally:
            replay_module.view_from_lines = decode
        assert n == 3 and set(early.agents) == {"ceo", "w0"}
        assert decoded == [], "decoded a checkpoint it can't use"

        # A checkpoint that doesn't line up with the log is ignored.
        # (JSON lines: the header, then the view's state.)
        header, *rest = session.view_path.read_text(encoding="utf-8").split("\n")
        state = json.loads(header)
        state["offset"] += 1
        session.view_path.write_text(
            "\n".join([json.dumps(state), *rest]), encoding="utf-8"
        )
        applied.clear()
        ViewModel.apply_dict = counting  # type: ignore[method-assign]
        try:
            vm2, _ = build_view(session)
        finally:
            ViewModel.apply_dict = original  # type: ignore[method-assign]
        assert len(applied) == len(rows) + len(more) and comparable(vm2) == comparable(
            expected
        )
        assert len(index_for(session)) == len(rows) + len(more)
    print("[checkpoints_give_the_same_view_with_less_reading] OK")


async def test_a_projects_history_goes_with_its_folder(tmp_path: Path) -> None:
    """--delete left the project's history (git, in the data dir) for good;
    and a new project of the same name, its old folder deleted, began with
    the old one's files in its history."""

    async def history(session: Session, name: str) -> str:
        versions = WorkspaceVersions.open(session.project_dir)
        assert versions is not None
        (session.project_dir / name).write_text("x", encoding="utf-8")
        versions.begin()
        await versions.flush()
        return versions.git("log", "--name-only", "--format=")

    def delete(session: Session) -> str:
        with contextlib.redirect_stdout(io.StringIO()) as out:
            assert _delete_session(session.session_id, force=True) == 0
        return out.getvalue()

    with isolated(tmp_path):
        old = Session.create("build a game")
        old.save()
        git_dir = git_dir_for(old.project_dir)
        assert "secret.csv" in await history(old, "secret.csv")
        # Its folder is still there: so are its files, and their history.
        assert "stays, with its history" in delete(old)
        assert git_dir.is_dir() and (old.project_dir / "secret.csv").exists()

        shutil.rmtree(old.project_dir)
        new = Session.create("build a game")
        new.save()
        assert new.project_dir == old.project_dir
        files = await history(new, "game.py")
        assert "game.py" in files and "secret.csv" not in files, files

        shutil.rmtree(new.project_dir)
        assert "history" in delete(new)
        assert list(git_dir.parent.iterdir()) == [], "the history was left behind"
    print("[a_projects_history_goes_with_its_folder] OK")


def main() -> int:
    root = Path(tempfile.mkdtemp(prefix="tg-storage-"))
    for name in ("dirty", "resume", "old", "index", "checkpoint", "history"):
        (root / name).mkdir()
    test_only_changed_agents_are_rewritten(root / "dirty")
    test_resumed_agents_are_not_rewritten_until_they_change(root / "resume")
    test_format_one_sessions_still_load_and_convert(root / "old")
    test_agent_file_names_are_safe()
    test_event_index_and_streaming_reads(root / "index")
    test_checkpoints_give_the_same_view_with_less_reading(root / "checkpoint")
    asyncio.run(test_a_projects_history_goes_with_its_folder(root / "history"))
    print("\nAll storage tests passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
