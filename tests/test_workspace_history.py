"""The workspace's history (versions.py) against what agents leave in a
workspace: git repositories of their own (whose config must never run on
TaskGenie's side), files git can't take, links and folders where files were;
what it can't keep is named, and what isn't committed yet is in the diff.

Standalone: `python -m tests.test_workspace_history`. No model is used.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from taskgenie import versions as versions_module
from taskgenie.agent import Agent
from taskgenie.config import CONFIG
from taskgenie.org import current_org
from taskgenie.tools import work
from taskgenie.versions import WorkspaceVersions
from tests.fakes import ScriptLLM
from tests.helpers import install, make_team


@contextlib.contextmanager
def _history() -> Iterator[tuple[Agent, Path, WorkspaceVersions]]:
    """A worker, its workspace, and the workspace's (empty) history."""
    restore = install(ScriptLLM({}))
    saved = CONFIG.data_dir
    object.__setattr__(CONFIG, "data_dir", tempfile.mkdtemp(prefix="tg-versions-"))
    try:
        _ceo, _mgr, dev = make_team()
        ws = Path(current_org().workspace_root or "")
        versions = WorkspaceVersions.open(ws)
        assert versions is not None
        dev.org.versions = versions
        yield dev, ws, versions
    finally:
        current_org().versions = None
        object.__setattr__(CONFIG, "data_dir", saved)
        restore()


async def _commit(versions: WorkspaceVersions, agent: Agent, task: str = "t") -> None:
    versions.request(agent, task)
    await versions.flush()


def _tracked(versions: WorkspaceVersions) -> set[str]:
    return set(versions.git("ls-files", "-z").split("\0")) - {""}


def _agents_git(folder: Path, *args: str) -> None:
    """Git as an agent runs it in the workspace."""
    subprocess.run(
        ["git", "-c", "user.name=a", "-c", "user.email=a@a", *args],
        cwd=folder,
        check=True,
        capture_output=True,
    )


def _nested(folder: Path, marker: Path) -> None:
    """A repository whose config runs a command (it writes `marker`) for
    whoever's git compares its files."""
    folder.mkdir(exist_ok=True)
    _agents_git(folder, "init", "--quiet")
    (folder / "main.txt").write_text("hi\n", encoding="utf-8")
    (folder / ".gitattributes").write_text("*.txt filter=x\n", encoding="utf-8")
    _agents_git(folder, "add", ".")
    _agents_git(folder, "commit", "--quiet", "-m", "x")
    _agents_git(folder, "config", "filter.x.clean", f"touch {marker}; cat")


def _touched(folder: Path) -> None:
    """The same size, another time: git has to read it (through the filter)."""
    later = time.time() + 5
    os.utime(folder / "main.txt", (later, later))


async def test_a_nested_repositorys_config_never_runs() -> None:
    with _history() as (dev, ws, versions):
        marker = Path(tempfile.mkdtemp()) / "ran"
        (ws / "a.txt").write_text("v1\n", encoding="utf-8")
        await _commit(versions, dev)
        first = versions.git("rev-parse", "HEAD").strip()

        async def everything(what: str) -> None:
            """Each thing TaskGenie's git does with the workspace."""
            for folder in ("app", "swap", "old"):
                if (ws / folder / "main.txt").exists():
                    _touched(ws / folder)
            for args in ({}, {"path": "app"}, {"since": first}, {"stat": True}):
                await work._workspace_diff(dev, args)
                assert not marker.exists(), (what, "workspace_diff", args)
            await work._workspace_history(dev, {"path": "app"})
            (ws / "a.txt").write_text(f"{what}\n", encoding="utf-8")
            await _commit(versions, dev)
            assert not marker.exists(), (what, "a commit")
            await work._restore_workspace(dev, {"path": "a.txt", "commit": first})
            assert not marker.exists(), (what, "restore_workspace")
            assert versions.trouble is None, (what, versions.trouble)
            staged = versions.git("ls-files", "-s")
            assert "160000" not in staged, (what, staged)

        # New; and where a file was that's in the history.
        _nested(ws / "app", marker)
        (ws / "swap").write_text("a file\n", encoding="utf-8")
        await _commit(versions, dev)
        await everything("a new one")
        (ws / "swap").unlink()
        _nested(ws / "swap", marker)
        await everything("one in a file's place")
        await everything("and again")
        assert "swap" not in _tracked(versions)

        # One that an earlier version of TaskGenie recorded (as a link to
        # its commit), in the last commit already.
        _nested(ws / "old", marker)
        versions.git("add", "--all", "--", "old", writing=True)
        versions._commit("Dev", "dev", "Dev: old")
        assert "160000" in versions.git("ls-tree", "HEAD", "old")
        _touched(ws / "old")
        await everything("a recorded one")
        assert versions.git("ls-tree", "HEAD", "old") == ""

        # (The trap works: the agents' own git runs it.)
        _touched(ws / "app")
        _agents_git(ws / "app", "status")
        assert marker.exists()
    print("[a_nested_repositorys_config_never_runs] OK")


async def test_what_cant_be_added_doesnt_stop_the_rest() -> None:
    with _history() as (dev, ws, versions):
        (ws / "lib").mkdir()
        (ws / "lib" / "t.txt").write_text("t", encoding="utf-8")
        (ws / "was").write_text("a file", encoding="utf-8")
        await _commit(versions, dev)
        told: list[Any] = []
        versions.on_trouble = lambda *what: told.append(what)

        (ws / "empty").mkdir()  # (git add: "does not have a commit checked out")
        _agents_git(ws / "empty", "init", "--quiet")
        (ws / "secret.txt").write_text("s", encoding="utf-8")
        (ws / "secret.txt").chmod(0)
        (ws / "git~1").write_text("a name git won't have", encoding="utf-8")
        latin = os.fsdecode(b"caf\xe9.txt")
        (ws / latin).write_text("not UTF-8", encoding="utf-8")
        (ws / "pages").mkdir()
        (ws / "pages" / "[id].tsx").write_text("x", encoding="utf-8")
        # A link where a folder was, a folder where a file was.
        (ws / "lib" / "t.txt").unlink()
        (ws / "lib").rmdir()
        (ws / "lib").symlink_to("pages")
        (ws / "was").unlink()
        (ws / "was").mkdir()
        (ws / "was" / "in.txt").write_text("in", encoding="utf-8")
        # (A NUL in a task can't be an argument of git's.)
        dev._run_files = {"pages/[id].tsx"}
        await _commit(versions, dev, "Write\0 it \ud83d")

        assert versions.trouble is None and not told, (versions.trouble, told)
        names = _tracked(versions)
        assert {"lib", "was/in.txt", "pages/[id].tsx"} <= names, names
        assert not {"lib/t.txt", "was", "secret.txt", "git~1"} & names, names
        there = versions._run("ls-files", "-z").stdout.split(b"\0")
        assert b"caf\xe9.txt" in there, there
        assert "Dev: Write it" in versions.git("log", "--format=%s")
        # Every file on its own, too (a group that has just the one).
        (ws / "git~1").write_text("changed", encoding="utf-8")
        versions.note_write(dev, "git~1")
        (ws / "fine.txt").write_text("f", encoding="utf-8")
        await _commit(versions, dev)
        assert versions.trouble is None and "fine.txt" in _tracked(versions)

        out = await work._workspace_history(dev, {})
        note = out.splitlines()[0]
        assert "empty/ (a git repository of its own)" in note, note
        assert "secret.txt (can't be read)" in note and "git~1 (" in note, note
        (ws / "secret.txt").chmod(0o600)
        await _commit(versions, dev)
        assert "secret.txt" in _tracked(versions)
    print("[what_cant_be_added_doesnt_stop_the_rest] OK")


async def test_whats_left_out_is_named() -> None:
    with _history() as (dev, ws, versions):
        (ws / ".gitignore").write_text("dist/\n*.log\n", encoding="utf-8")
        for folder in ("dist", "src", "node_modules"):
            (ws / folder).mkdir()
            (ws / folder / "x.js").write_text("x", encoding="utf-8")
        (ws / "src" / "run.log").write_text("l", encoding="utf-8")
        _nested(ws / "clone", Path(tempfile.mkdtemp()) / "ran")
        await _commit(versions, dev)

        for tool in (work._workspace_history, work._workspace_diff):
            note, rest = (await tool(dev, {})).split("\n", 1)
            assert note.startswith("[NOT IN THIS HISTORY: "), note
            for part in (
                "clone/ (a git repository of its own)",
                "dist/ (named in a .gitignore)",
                "src/run.log (named in a .gitignore)",
            ):
                assert part in note, (part, note)
            # Not what's never versioned, nor in an answer about another place.
            assert "node_modules" not in note and ".tg-" not in note, note
            assert rest.strip(), tool
            here = await tool(dev, {"path": "src/x.js"})
            assert "NOT IN THIS HISTORY" not in here, here
            inside = await tool(dev, {"path": "dist/x.js"})
            assert inside.startswith("[NOT IN THIS HISTORY: dist/ ("), inside
        gone = await work._restore_workspace(
            dev, {"path": "dist/x.js", "commit": "HEAD"}
        )
        assert "not in that commit" in gone and "named in a .gitignore" in gone, gone
        # A diff looks now: one made since the last commit is named too.
        (ws / "new").mkdir()
        _agents_git(ws / "new", "init", "--quiet")
        assert "new/ (a git" in await work._workspace_diff(dev, {})
    print("[whats_left_out_is_named] OK")


async def test_a_diff_has_the_new_files() -> None:
    with _history() as (dev, ws, versions):
        assert (await work._workspace_history(dev, {})) == "No commits yet."
        early = await work._workspace_diff(dev, {})
        assert early.startswith("Nothing is committed yet"), early
        (ws / "a.txt").write_text("one\n", encoding="utf-8")
        await _commit(versions, dev)
        (ws / "a.txt").write_text("two\n", encoding="utf-8")
        await _commit(versions, dev)

        (ws / "src").mkdir()
        (ws / "src" / "new.py").write_text("print(1)\nprint(2)", encoding="utf-8")
        (ws / "pic.bin").write_bytes(b"\x89PNG\0")
        (ws / "link").symlink_to("a.txt")
        out = await work._workspace_diff(dev, {})
        assert (
            "+++ b/src/new.py\n@@ -0,0 +1,2 @@\n+print(1)\n+print(2)\n\\ No" in out
        ), out
        assert "b/pic.bin\nnew file, not committed yet (5 bytes, not text)" in out, out
        # A link is one: not what it points to.
        assert "b/link\nnew file, not committed yet (a link)" in out, out
        stat = await work._workspace_diff(dev, {"stat": True, "path": "src"})
        assert stat == " src/new.py | 2 + (new, not committed yet)\n", stat
        assert await work._workspace_diff(dev, {"path": "a.txt"}) == "No changes."
        # Reading it changed nothing: it's still the committer's to add.
        assert _tracked(versions) == {"a.txt"}
        # Between two commits: what they hold, from the last one by default.
        old = await work._workspace_diff(dev, {"until": "HEAD~1"})
        assert "-two\n+one" in old and "new.py" not in old, old
        since = await work._workspace_diff(dev, {"since": "HEAD~1"})
        assert "-one\n+two" in since and "+print(1)" in since, since
        big = "x" * 100 + "\n"
        (ws / "big.txt").write_text(big * 5000, encoding="utf-8")
        cut = await work._workspace_diff(dev, {"path": "big.txt"})
        assert len(cut) < 70_000 and "cut off" in cut, len(cut)
    print("[a_diff_has_the_new_files] OK")


async def test_restore_puts_back_the_file_as_it_was() -> None:
    with _history() as (dev, ws, versions):
        (ws / ".gitattributes").write_text("* text=auto\n", encoding="utf-8")
        (ws / "win.bat").write_bytes(b"@echo off\r\necho $Id$\r\n")
        (ws / "run.sh").write_text("#!/bin/sh\n", encoding="utf-8")
        (ws / "run.sh").chmod(0o755)
        (ws / "src").mkdir()
        (ws / "src" / "a.py").write_text("a", encoding="utf-8")
        (ws / "link").symlink_to("run.sh")
        await _commit(versions, dev)
        for name in ("win.bat", "run.sh"):
            (ws / name).unlink()

        # (By its id: each restore commits what's there first, so HEAD moves.)
        first = versions.git("rev-parse", "HEAD").strip()

        async def restore(path: str, commit: str = first) -> str:
            return await work._restore_workspace(dev, {"path": path, "commit": commit})

        assert (await restore("win.bat")).startswith("restored")
        assert (ws / "win.bat").read_bytes() == b"@echo off\r\necho $Id$\r\n"
        assert (await restore("run.sh")).startswith("restored")
        assert (ws / "run.sh").stat().st_mode & 0o777 == 0o755

        # A folder isn't a file: its listing was written in its place.
        (ws / "src" / "a.py").unlink()
        (ws / "src").rmdir()
        folder = await restore("src")
        assert "is a folder in that commit" in folder and "src/a.py" in folder, folder
        assert not (ws / "src").exists()
        assert (await restore("src/a.py")).startswith("restored")
        assert "not a commit" in await restore("run.sh", "1234567")

        # What the history can't keep isn't written over.
        (ws / "run.sh").unlink()
        (ws / ".gitignore").write_text("run.sh\n", encoding="utf-8")
        await _commit(versions, dev)
        (ws / "run.sh").write_text("only copy", encoding="utf-8")
        refused = await restore("run.sh")
        assert "would lose it" in refused and "named in a .gitignore" in refused, (
            refused
        )
        assert (ws / "run.sh").read_text() == "only copy"
        (ws / "run.sh").unlink()
        assert (await restore("run.sh")).startswith("restored")

        # A repository an earlier version made has these settings too.
        attributes = versions.git_dir / "info" / "attributes"
        attributes.unlink()
        assert WorkspaceVersions.open(ws) is not None and "-text" in (
            attributes.read_text()
        )
    print("[restore_puts_back_the_file_as_it_was] OK")


async def test_a_file_is_its_writers() -> None:
    """An append is its writer's too; and code waiting for a slot hasn't
    changed anything yet."""
    saved = versions_module._SLACK
    versions_module._SLACK = 0.3
    try:
        with _history() as (dev, ws, versions):
            ana = Agent(
                name="Ana",
                role_type="worker",
                system_prompt="Ana",
                parent=dev.parent,
                depth=2,
            )
            (ws / "log.md").write_text("# Log\n", encoding="utf-8")
            await _commit(versions, dev)
            await asyncio.sleep(0.7)
            slots = (
                [work._EXEC_SLOTS] if work._EXEC_SLOTS.acquire(blocking=False) else []
            )
            while work._EXEC_SLOTS.acquire(blocking=False):
                slots.append(work._EXEC_SLOTS)
            try:
                waiting = asyncio.create_task(
                    work._exec_workspace(ana, {"language": "shell", "code": "true"})
                )
                await asyncio.sleep(0.5)
                (ws / "stray.txt").write_text("nobody's", encoding="utf-8")
                out = await work._write_workspace(
                    dev, {"path": "log.md", "content": "- one\n", "mode": "append"}
                )
                assert out.startswith("appended"), out
                await asyncio.sleep(0.7)
            finally:
                for slot in slots:
                    slot.release()
            await waiting
            await _commit(versions, ana)
            log = versions.git("log", "--format=@%an", "--name-only").split()
            assert log[log.index("log.md") - 1] == "@Dev", log
            assert log[log.index("stray.txt") - 1] == "@TaskGenie", log

            # Appended to a file it never read: it still hasn't seen the rest.
            whole = {"path": "log.md", "content": "x", "mode": "overwrite"}
            assert "haven't seen this version" in await work._write_workspace(
                dev, whole
            )
            await work._read_workspace(dev, {"path": "log.md"})
            await work._write_workspace(
                dev, {"path": "log.md", "content": "- two\n", "mode": "append"}
            )
            assert (await work._write_workspace(dev, whole)).startswith("wrote")
    finally:
        versions_module._SLACK = saved
    print("[a_file_is_its_writers] OK")


async def test_a_deletion_is_whose_code_made_it() -> None:
    """Of a file a tool had written since the last commit, it was put down to
    the writer. And the history named each author twice ("Dev: Dev: ...")."""
    with _history() as (dev, ws, versions):
        cleaner, early = (
            Agent(name=n, role_type="worker", system_prompt=n, parent=dev.parent)
            for n in ("Cleaner", "Early")
        )
        for name in ("a.txt", "b.txt"):
            await work._write_workspace(dev, {"path": name, "content": "v1\n"})
        await _commit(versions, dev, "write them")
        versions.code_started(early, "true").ended()
        for name in ("a.txt", "b.txt"):
            edit = {"path": name, "old_text": "v1", "new_text": "v2"}
            assert "error" not in await work._edit_workspace(dev, edit)
        # (Nobody's code ran after: as far as can be told, its writer.)
        (ws / "b.txt").unlink()
        await _commit(versions, dev, "edit b")
        edit = {"path": "a.txt", "old_text": "v2", "new_text": "v3"}
        assert "error" not in await work._edit_workspace(dev, edit)
        run = versions.code_started(cleaner, "import glob, os; ...")
        (ws / "a.txt").unlink()
        run.ended()
        await _commit(versions, cleaner, "tidy up")
        log = versions.git("log", "--format=@%an", "--name-status").split()
        whose = {log[i + 1]: w for i, w in enumerate(log) if w == "D"}
        assert set(whose) == {"a.txt", "b.txt"}, log
        authors = [w for w in log if w.startswith("@")]
        assert authors == ["@Cleaner", "@Dev", "@Dev"], log
        shown = await work._workspace_history(dev, {})
        lines = [line for line in shown.splitlines() if ": " in line]
        assert lines[0].endswith("  Cleaner: tidy up"), shown
        assert lines[-1].endswith("  Dev: write them"), shown
    print("[a_deletion_is_whose_code_made_it] OK")


async def test_a_pause_stops_a_diff() -> None:
    saved = work._PAUSE_GRACE_SECONDS
    work._PAUSE_GRACE_SECONDS = 0.2
    try:
        with _history() as (dev, ws, versions):
            (ws / "a.txt").write_text("a", encoding="utf-8")
            await _commit(versions, dev)
            # (A git that takes long: `status` waiting for a pipe.)
            slow = Path(tempfile.mkdtemp())
            (slow / "git").write_text("#!/bin/sh\nexec sleep 30\n", encoding="utf-8")
            (slow / "git").chmod(0o755)
            path = os.environ["PATH"]
            versions._head = lambda: "x"  # type: ignore[method-assign]
            os.environ["PATH"] = f"{slow}:{path}"
            try:
                task = asyncio.create_task(work._workspace_diff(dev, {}))
                await asyncio.sleep(0.5)
                assert not task.done()
                dev.org.holding = True
                out = await asyncio.wait_for(task, 3)
            finally:
                os.environ["PATH"] = path
            assert out.startswith("[paused]"), out
    finally:
        work._PAUSE_GRACE_SECONDS = saved
        current_org().holding = False
    print("[a_pause_stops_a_diff] OK")


async def _async_tests() -> None:
    await test_a_nested_repositorys_config_never_runs()
    await test_what_cant_be_added_doesnt_stop_the_rest()
    await test_whats_left_out_is_named()
    await test_a_diff_has_the_new_files()
    await test_restore_puts_back_the_file_as_it_was()
    await test_a_file_is_its_writers()
    await test_a_deletion_is_whose_code_made_it()
    await test_a_pause_stops_a_diff()


def main() -> int:
    asyncio.run(_async_tests())
    print("\nAll workspace-history tests passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
