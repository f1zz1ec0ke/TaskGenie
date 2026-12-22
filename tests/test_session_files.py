"""A session's folders: ids and project names, the lock that keeps a session
to one process, deleting, listing, and moving what an older version left in
the workspace.

Standalone: `python -m tests.test_session_files`. No model is used.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

from taskgenie import session as session_module
from taskgenie.config import CONFIG
from taskgenie.session import Session, _check_project_name
from tests.helpers import isolated

# -- ids, names and the list --------------------------------------------------------


def test_session_ids_never_collide(tmp_path: Path) -> None:
    with isolated(tmp_path):
        original = session_module.make_session_id
        ids = iter(
            ["2026-01-01-dup-0000", "2026-01-01-dup-0000", "2026-01-01-dup-1111"]
        )
        session_module.make_session_id = lambda task: next(ids)
        try:
            a = Session.create("dup")
            b = Session.create("dup")
        finally:
            session_module.make_session_id = original
        assert a.session_id != b.session_id and b.session_id.endswith("1111")
    print("[session_ids_never_collide] OK")


def test_project_names_that_point_elsewhere_are_refused() -> None:
    for bad in ("...", ".", "..", "game.", "con", "nul.txt", "COM1", "a|b", "a/b"):
        try:
            _check_project_name(bad)
            raise AssertionError(f"{bad!r} was accepted")
        except ValueError:
            pass
    for good in ("my-game", "v1.2", "console", "Größe"):
        assert _check_project_name(good) == good
    print("[project_names_that_point_elsewhere_are_refused] OK")


def test_session_folders_and_their_list(tmp_path: Path) -> None:
    """A copied folder saved into the original (its saves went by the id
    inside); one malformed state.json hid every session from --list; a
    delete between a lock check and the rmtree deleted a resuming one."""
    import shutil

    from taskgenie.session import delete_session_folder

    with isolated(tmp_path):
        first = Session.create("copied")
        first.save()
        copy = CONFIG.sessions_dir / f"{first.session_id}-copy"
        shutil.copytree(first.root_dir, copy)
        loaded = Session.load(copy.name)
        assert loaded.session_id == copy.name and loaded.root_dir == copy
        (CONFIG.sessions_dir / "broken").mkdir()
        (CONFIG.sessions_dir / "broken" / "state.json").write_bytes(b"\xff\xfe[")
        (CONFIG.sessions_dir / "listy").mkdir()
        (CONFIG.sessions_dir / "listy" / "state.json").write_text("[1, 2]")
        ids = sorted(r["session_id"] for r in Session.list_all())
        assert ids == sorted([first.session_id, copy.name]), ids
        held = Session.lock_and_load(first.session_id)
        try:
            try:
                delete_session_folder(first.root_dir)
                raise AssertionError("deleted a running session")
            except RuntimeError:
                pass
        finally:
            held.release_run_lock()
        (first.root_dir / ".state-abc.tmp").write_text("left by a kill")
        Session.lock_and_load(first.session_id).release_run_lock()
        assert not (first.root_dir / ".state-abc.tmp").exists(), "temp file kept"
        delete_session_folder(first.root_dir)
        assert not first.root_dir.exists()
    print("[session_folders_and_their_list] OK")


# -- one process at a time ----------------------------------------------------------


def test_a_session_runs_in_one_process_at_a_time(tmp_path: Path) -> None:
    with isolated(tmp_path):
        session = Session.create("locked")
        session.save()
        session.acquire_run_lock()
        probe = (
            "import sys, os\n"
            "sys.path.insert(0, sys.argv[1])\n"
            "os.environ['TASKGENIE_DATA_DIR'] = sys.argv[3]\n"
            "from taskgenie.session import Session\n"
            "try:\n"
            "    Session.load(sys.argv[2]).acquire_run_lock()\n"
            "    print('got it')\n"
            "except RuntimeError:\n"
            "    print('refused')\n"
        )
        repo = str(Path(__file__).resolve().parents[1])

        def other() -> str:
            out = subprocess.run(
                [
                    sys.executable,
                    "-c",
                    probe,
                    repo,
                    session.session_id,
                    str(CONFIG.data_dir),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            return out.stdout.strip() or out.stderr[-300:]

        try:
            assert other() == "refused"
        finally:
            session.release_run_lock()
        assert other() == "got it"
    print("[a_session_runs_in_one_process_at_a_time] OK")


def test_only_a_session_thats_run_is_listed_as_running(tmp_path: Path) -> None:
    """A stopped one (or cut off by a restart) said "Running" for good, in
    the list and in its replay."""

    def shown(session: Session) -> str:
        (row,) = Session.list_all()
        assert row["status"] == session.shown_status
        return str(row["status"])

    with isolated(tmp_path):
        session = Session.create("stopped")
        session.acquire_run_lock()
        session.save()
        assert shown(session) == "running"
        session.release_run_lock()
        assert shown(session) == "interrupted"
        session.data.paused_runs = {"ceo": {}}
        session.save()
        assert shown(session) == "paused"
        session.mark_done("report")
        session.save()
        assert shown(session) == "done"

        # The look takes the lock for an instant: a Resume just then waits.
        fd = session_module._take_run_lock(session.root_dir)
        threading.Timer(0.005, session_module._drop_run_lock, (fd,)).start()
        Session.lock_and_load(session.session_id).release_run_lock()
    print("[only_a_session_thats_run_is_listed_as_running] OK")


def test_a_running_session_isnt_deleted_or_loaded_unlocked(tmp_path: Path) -> None:
    """`--delete` of a running session half-deleted it (Windows) and broke
    its saves; resume loaded it before taking its lock."""
    from taskgenie.__main__ import _delete_session

    with isolated(tmp_path):
        session = Session.create("busy")
        session.save()
        session.acquire_run_lock()  # "another process" runs it
        try:
            assert Session.run_lock_held(session.root_dir)
            assert _delete_session(session.session_id, force=True) == 1
            assert session.root_dir.exists()
            try:
                Session.lock_and_load(session.session_id)
            except RuntimeError:
                pass
            else:
                raise AssertionError("loaded while another process had it")
            # (Neither refusal let go of the other's lock.)
            assert Session.run_lock_held(session.root_dir)
        finally:
            session.release_run_lock()
        assert not Session.run_lock_held(session.root_dir)
        loaded = Session.lock_and_load(session.session_id)  # now it's free
        # Loaded is locked: this process runs it now.
        assert Session.run_lock_held(loaded.root_dir)
        assert _delete_session(session.session_id, force=True) == 1
        assert session.root_dir.exists()
        loaded.release_run_lock()
        assert _delete_session(session.session_id, force=True) == 0
        assert not session.root_dir.exists()
    print("[a_running_session_isnt_deleted_or_loaded_unlocked] OK")


# -- scratch from an older version --------------------------------------------------


def test_old_scratch_moves_past_odd_files(tmp_path: Path) -> None:
    with isolated(tmp_path):
        session = Session.create("odd files")
        session.save()
        old = session.root_dir / "scratch" / "Dev-1"
        old.mkdir(parents=True)
        (old / "notes.txt").write_text("kept")
        os.mkfifo(old / "pipe")
        (old / "tool").write_text("#!/bin/sh\n")
        os.chmod(old / "tool", 0o755)
        session.move_work_dirs()  # no exception for the pipe
        new = session.work_dir / "scratch" / "Dev-1"
        assert (new / "notes.txt").read_text() == "kept"
        assert os.stat(new / "tool").st_mode & 0o111, "modes kept"
        assert not (new / "pipe").exists()
        session.move_work_dirs()  # again: nothing breaks
    print("[old_scratch_moves_past_odd_files] OK")


def test_old_scratch_moves_whole_or_not_at_all(tmp_path: Path) -> None:
    """A copy cut short (a full disk) was taken for a finished one next
    time -- "already there" -- and the original deleted: a 3 MB file ended
    up 1 MB. Links (node_modules/.bin) were dropped, then deleted with it."""
    import os

    from taskgenie import session as session_module

    old = tmp_path / "old"
    (old / "node_modules" / ".bin").mkdir(parents=True)
    big = os.urandom(3 * 1024 * 1024)
    (old / "data.bin").write_bytes(big)
    (old / "node_modules" / "tool.js").write_text("x")
    os.symlink("../tool.js", old / "node_modules" / ".bin" / "tool")
    new = CONFIG.work_dir / f"move-{tmp_path.name}"
    real_fsync = os.fsync
    calls = {"n": 0}

    def full_disk(fd: int) -> None:
        calls["n"] += 1
        if calls["n"] == 1:
            raise OSError(28, "No space left on device")
        real_fsync(fd)

    session_module.os.fsync = full_disk  # type: ignore[attr-defined]
    try:
        session_module._move_tree(old, new)
    finally:
        session_module.os.fsync = real_fsync  # type: ignore[attr-defined]
    assert old.exists(), "the original went after a failed copy"
    assert not [f for f in os.listdir(new) if "moving" in f], os.listdir(new)
    session_module._move_tree(old, new)  # again, with room
    assert not old.exists()
    assert (new / "data.bin").read_bytes() == big, "a partial copy was kept"
    link = new / "node_modules" / ".bin" / "tool"
    assert link.is_symlink() and os.readlink(link) == "../tool.js"
    print("[old_scratch_moves_whole_or_not_at_all] OK")


def test_session_files_kept_and_long_names_moved(tmp_path: Path) -> None:
    import os

    from taskgenie import session as session_module

    with isolated(tmp_path):
        session = Session.create("view temps")
        session.save()
        (session.root_dir / ".view-abc.tmp").write_text("being written by the UI")
        (session.root_dir / ".state-abc.tmp").write_text("left by a kill")
        Session.lock_and_load(session.session_id).release_run_lock()
        assert (session.root_dir / ".view-abc.tmp").exists(), "the UI's checkpoint went"
        assert not (session.root_dir / ".state-abc.tmp").exists()
    old = tmp_path / "old"
    old.mkdir()
    name = "\u6587" * 80 + ".txt"  # 243 bytes
    (old / name).write_text("kept")
    new = CONFIG.work_dir / f"long-{tmp_path.name}"
    session_module._move_tree(old, new)
    assert (new / name).read_text() == "kept" and not old.exists()
    assert len(os.fsencode(name)) < 255
    print("[session_files_kept_and_long_names_moved] OK")


def main() -> int:
    root = Path(tempfile.mkdtemp(prefix="tg-session-files-"))
    for name in ("ids", "folders", "lock", "delete", "odd", "move", "temps"):
        (root / name).mkdir()
    test_session_ids_never_collide(root / "ids")
    test_project_names_that_point_elsewhere_are_refused()
    test_session_folders_and_their_list(root / "folders")
    test_a_session_runs_in_one_process_at_a_time(root / "lock")
    test_only_a_session_thats_run_is_listed_as_running(root / "listed")
    test_a_running_session_isnt_deleted_or_loaded_unlocked(root / "delete")
    test_old_scratch_moves_past_odd_files(root / "odd")
    test_old_scratch_moves_whole_or_not_at_all(root / "move")
    test_session_files_kept_and_long_names_moved(root / "temps")
    print("All session-file tests passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
