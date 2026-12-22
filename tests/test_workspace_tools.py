"""The workspace's file tools: a path means one file however it's written, a
copy taken out can go back, a write that can't be made leaves nothing, edits
land whole and don't undo each other, only a version the agent has seen is
overwritten, lists leave out what's no work, and `file_info` reads files of
any size. (Links and paths out of the folder: `tests/test_file_safety.py`.)

Standalone: `python -m tests.test_workspace_tools`. No model is used.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import io
import os
import sys
import tempfile
import time
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar

from taskgenie.agent import Agent
from taskgenie.config import CONFIG
from taskgenie.org import current_org
from taskgenie.tools import work
from taskgenie.tools.work import (
    _list_workspace,
    _normalize_workspace_path,
    _read_workspace,
    _write_workspace,
)
from tests.fakes import ScriptLLM
from tests.helpers import has_symlink_support, install, make_team


@contextlib.contextmanager
def _worker() -> Iterator[tuple[Agent, Path]]:
    restore = install(ScriptLLM({}))
    try:
        _ceo, _mgr, dev = make_team()
        yield dev, Path(current_org().workspace_root or "")
    finally:
        current_org().holding = False
        restore()


async def test_an_absolute_path_is_the_file_it_names() -> None:
    """A snippet prints absolute paths, and so does `list_workspace` for its
    root. Read by one, a file couldn't be overwritten by the other ("you
    haven't seen this version"), and five tools said it wasn't there."""
    with _worker() as (dev, ws):
        (ws / "src").mkdir()
        (ws / "src" / "a.txt").write_text("one\n", encoding="utf-8")
        full = str(ws / "src" / "a.txt")
        assert "one" in await work._read_workspace(dev, {"path": full})
        out = await work._write_workspace(
            dev, {"path": "src/a.txt", "content": "two\n", "mode": "overwrite"}
        )
        assert out.startswith("wrote"), out
        out = await work._write_workspace(
            dev, {"path": full, "content": "three\n", "mode": "overwrite"}
        )
        assert out.startswith("wrote"), out
        out = await work._edit_workspace(
            dev, {"path": full, "old_text": "three", "new_text": "four"}
        )
        assert out.startswith("edited"), out
        assert set(dev.workspace_stamps) == {"src/a.txt"}, dev.workspace_stamps
        for path in (full, str(ws / "src"), str(ws)):
            out = await work._search_workspace(dev, {"pattern": "four", "path": path})
            assert "src/a.txt:1: four" in out, (path, out)
        out = await work._list_workspace(dev, {"path": str(ws / "src")})
        assert "a.txt" in out and "ERROR" not in out, out
        out = await work._file_info(dev, {"paths": [full, "src/a.txt"]})
        assert out.count("src/a.txt: 5 bytes") == 2, out
        (Path(dev.scratch_dir) / "b.txt").write_text("b", encoding="utf-8")
        out = await work._copy_to_workspace(
            dev, {"scratch_path": "b.txt", "workspace_path": str(ws / "new" / "b.txt")}
        )
        assert (ws / "new" / "b.txt").read_text() == "b", out
        # Somewhere else, it's still refused.
        for path in ("/etc/hostname", str(ws) + "-other/x", str(ws / ".." / "x")):
            with contextlib.suppress(ValueError):
                out = await work._read_workspace(dev, {"path": path})
                assert "ERROR" in out, (path, out)
    print("[an_absolute_path_is_the_file_it_names] OK")


async def test_a_copy_can_go_back() -> None:
    with _worker() as (dev, ws):
        (ws / "data.bin").write_bytes(b"\x00one")
        there = {"workspace_path": "data.bin", "scratch_path": "data.bin"}
        out = await work._copy_from_workspace(dev, there)
        assert out.startswith("copied 4 bytes"), out
        (Path(dev.scratch_dir) / "data.bin").write_bytes(b"\x00two!")
        out = await work._copy_to_workspace(dev, {**there, "mode": "overwrite"})
        assert out.startswith("copied 5 bytes"), out
        assert (ws / "data.bin").read_bytes() == b"\x00two!"
        # Not over what someone changed since.
        await work._copy_from_workspace(dev, there)
        (ws / "data.bin").write_bytes(b"\x00someone else's")
        out = await work._copy_to_workspace(dev, {**there, "mode": "overwrite"})
        assert "haven't seen this version" in out, out
        assert (ws / "data.bin").read_bytes() == b"\x00someone else's"
    print("[a_copy_can_go_back] OK")


async def test_a_write_that_cant_be_made_leaves_no_file() -> None:
    with _worker() as (dev, ws):
        # (Half an emoji: a model's JSON can have one.)
        with contextlib.suppress(UnicodeEncodeError):
            await work._write_workspace(dev, {"path": "a.md", "content": "hi \ud83d"})
        assert not (ws / "a.md").exists()
        out = await work._write_workspace(dev, {"path": "a.md", "content": "hi"})
        assert out.startswith("wrote (created)"), out
    print("[a_write_that_cant_be_made_leaves_no_file] OK")


async def test_new_lines_end_as_the_files_do() -> None:
    with _worker() as (dev, ws):

        async def edit(data: bytes, old: str, new: str) -> bytes:
            (ws / "f.txt").write_bytes(data)
            out = await work._edit_workspace(
                dev, {"path": "f.txt", "old_text": old, "new_text": new}
            )
            assert out.startswith("edited"), out
            return (ws / "f.txt").read_bytes()

        # `old_text` of one line: found as it is, so `new_text` was put in as it
        # was, and the file had both kinds of line end.
        assert await edit(b"a\r\nb\r\n", "b", "b1\nb2") == b"a\r\nb1\r\nb2\r\n"
        assert await edit(b"a\r\nb\r\n", "a\nb", "x\ny") == b"x\r\ny\r\n"
        # A file that has both, or none, is left to the agent.
        assert await edit(b"a\r\nb\nc\n", "c", "c1\nc2") == b"a\r\nb\nc1\nc2\n"
        assert await edit(b"a\nb\n", "b", "b1\nb2") == b"a\nb1\nb2\n"
    print("[new_lines_end_as_the_files_do] OK")


async def test_file_info_reads_any_size_and_says_what_it_left_out() -> None:
    saved = work.RANGE_MAX_BYTES, work._PAUSE_GRACE_SECONDS, work._safe_open
    work.RANGE_MAX_BYTES = 1_500_000
    work._PAUSE_GRACE_SECONDS = 0.2
    try:
        with _worker() as (dev, ws):
            data = os.urandom(3_000_000)
            (ws / "out").mkdir()
            (ws / "out" / "video.mp4").write_bytes(data)
            (ws / "out" / "one.txt").write_text("1", encoding="utf-8")
            out = await work._file_info(dev, {"paths": ["out/video.mp4"]})
            assert f"sha256 {hashlib.sha256(data).hexdigest()}" in out, out
            assert f"md5 {hashlib.md5(data).hexdigest()}" in out, out
            # Seen, so it can be replaced (which was a dead end past 64 MB).
            (Path(dev.scratch_dir) / "v").write_bytes(b"new")
            put = {"scratch_path": "v", "workspace_path": "out/video.mp4"}
            done = await work._copy_to_workspace(dev, {**put, "mode": "overwrite"})
            assert done.startswith("copied"), done

            # A folder's digest covers big files, and names what it doesn't.
            async def digest() -> str:
                out = await work._file_info(dev, {"paths": ["out"]})
                return out.split("tree sha256 ")[1].split()[0]

            (ws / "out" / "video.mp4").write_bytes(data)
            before = await digest()
            (ws / "out" / "video.mp4").write_bytes(data[::-1])
            assert await digest() != before
            os.link(ws / "out" / "one.txt", ws / "out" / "two.txt")
            (ws / "out" / "shut.txt").write_text("s", encoding="utf-8")
            (ws / "out" / "shut.txt").chmod(0)
            out = await work._file_info(dev, {"paths": ["out"]})
            assert "NOT READ, so not in that digest: " in out, out
            assert "one.txt (a hard link)" in out, out
            assert "shut.txt (Permission denied)" in out, out

            # A pause doesn't wait for a folder's every byte.
            def slow(*args: Any, **how: Any) -> Any:
                time.sleep(0.05)
                return saved[2](*args, **how)

            (ws / "many").mkdir()
            for n in range(200):
                (ws / "many" / f"{n}.txt").write_text("x", encoding="utf-8")
            work._safe_open = slow  # type: ignore[assignment]
            task = asyncio.create_task(work._file_info(dev, {"paths": ["many"]}))
            await asyncio.sleep(0.5)
            dev.org.holding = True
            out = await asyncio.wait_for(task, 2)
            assert out.startswith("[paused]"), out
    finally:
        work.RANGE_MAX_BYTES, work._PAUSE_GRACE_SECONDS, work._safe_open = saved
    print("[file_info_reads_any_size_and_says_what_it_left_out] OK")


# -- edits --------------------------------------------------------------------------


async def test_edit_workspace_writes_in_place(tmp_path: Path) -> None:
    """An edit replaces the file whole (a reader or a crash never sees half
    of it), renamed relative to its folder's handle -- never by path: a
    folder swapped for a link in between sent a path rename's file outside
    the workspace. Nothing is left behind; the file's mode stays."""
    workspace = tmp_path / "ws"
    workspace.mkdir()
    target = workspace / "file.txt"
    target.write_text("hello world", encoding="utf-8")
    target.chmod(0o755)

    class _Agent:
        workspace_dir = str(workspace)
        messages: ClassVar[list] = []

    original_replace = work.os.replace

    def by_handle(src, dst, *, src_dir_fd=None, dst_dir_fd=None):
        if src_dir_fd is None or dst_dir_fd is None:
            raise AssertionError("an edit renamed a file by path")
        original_replace(src, dst, src_dir_fd=src_dir_fd, dst_dir_fd=dst_dir_fd)

    work.os.replace = by_handle
    try:
        result = await work._edit_workspace(
            _Agent(),
            {"path": "file.txt", "old_text": "hello", "new_text": "HELLO"},
        )
    finally:
        work.os.replace = original_replace
    assert result.startswith("edited"), result
    assert target.read_text(encoding="utf-8") == "HELLO world"
    assert sorted(p.name for p in workspace.iterdir()) == ["file.txt"]
    assert target.stat().st_mode & 0o777 == 0o755
    print("[edit_workspace_writes_in_place] OK")


async def test_edit_workspace_happy_path_still_works(tmp_path: Path) -> None:
    """Sanity: the cleanup wrapping didn't break the normal path."""
    workspace = tmp_path / "ws"
    workspace.mkdir()
    target = workspace / "file.txt"
    target.write_text("hello world", encoding="utf-8")

    class _Agent:
        workspace_dir = str(workspace)
        messages: ClassVar[list] = []

    result = await work._edit_workspace(
        _Agent(),
        {"path": "file.txt", "old_text": "hello", "new_text": "HELLO"},
    )
    assert "edited" in result, result
    assert target.read_text(encoding="utf-8") == "HELLO world"
    # No stale temps after a successful edit either.
    assert list(workspace.glob("*.tg-edit-tmp")) == []
    print("[edit_workspace_happy_path_still_works] OK")


async def test_concurrent_edits_both_land() -> None:
    restore = install(ScriptLLM({}))
    real_read = work._read_text_safe

    def slow_read(p: Any, base: Any, limit: Any = None) -> str:
        text = real_read(p, base, limit)
        time.sleep(0.2)  # both edits would read the same version
        return text

    work._read_text_safe = slow_read
    try:
        _ceo, mgr, dev = make_team()
        Path(dev.workspace_dir, "app.py").write_text("A = 1\nB = 2\n", encoding="utf-8")
        first, second = await asyncio.gather(
            work._edit_workspace(
                dev, {"path": "app.py", "old_text": "A = 1", "new_text": "A = 10"}
            ),
            work._edit_workspace(
                mgr, {"path": "app.py", "old_text": "B = 2", "new_text": "B = 20"}
            ),
        )
        text = Path(dev.workspace_dir, "app.py").read_text(encoding="utf-8")
        assert text == "A = 10\nB = 20\n", (text, first, second)
    finally:
        work._read_text_safe = real_read
        restore()
    print("[concurrent_edits_both_land] OK")


def test_edits_capped_crlf_and_one_lock_per_file() -> None:
    base = Path(tempfile.mkdtemp())
    (base / "win.txt").write_bytes(b"line one\r\nline two\r\nline three\r\n")
    msg = work._edit_once(
        base,
        {
            "path": "win.txt",
            "old_text": "line one\nline two",
            "new_text": "first\nsecond",
        },
        area="workspace",
        shown="win.txt",
        missing="",
        stale="",
    )
    assert msg.startswith("edited"), msg
    assert (base / "win.txt").read_bytes() == b"first\r\nsecond\r\nline three\r\n"
    (base / "big.txt").write_bytes(b"x" * (work.READ_MAX_BYTES + 1))
    msg = work._edit_once(
        base,
        {"path": "big.txt", "old_text": "x", "new_text": "y"},
        area="workspace",
        shown="big.txt",
        missing="",
        stale="",
    )
    assert "too large" in msg, msg
    keys = []
    saved = work._FILE_LOCKS

    class Spy:
        def __init__(self, i: int) -> None:
            self.i = i

        def __enter__(self) -> None:
            keys.append(self.i)

        def __exit__(self, *_a: object) -> None:
            return None

    work._FILE_LOCKS = [Spy(i) for i in range(len(saved))]  # type: ignore[assignment]
    try:
        agent = SimpleNamespace(workspace_dir=str(base))
        for name in ("App.py", "app.py"):
            work._under_file_lock(lambda _a, _b: "", agent, {}, name)
    finally:
        work._FILE_LOCKS = saved
    assert keys[0] == keys[1], "App.py and app.py: one file on a Windows disk"
    print("[edits_capped_crlf_and_one_lock_per_file] OK")


# append-mode atomicity for ≤PIPE_BUF payloads -- two concurrent
# small appends should produce a file whose two payloads are contiguous
# (no interleaving).
async def test_append_mode_atomic_for_small_payloads(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()

    class _FakeAgent:
        workspace_dir = str(ws)
        scratch_dir = str(ws)
        messages: ClassVar[list] = []
        read_workspace_paths: ClassVar[set] = set()

    payload_a = "A" * 1024 + "\n"
    payload_b = "B" * 1024 + "\n"

    # Run both appends concurrently.
    a = _FakeAgent()
    b = _FakeAgent()
    await asyncio.gather(
        _write_workspace(
            a, {"path": "log.txt", "content": payload_a, "mode": "append"}
        ),
        _write_workspace(
            b, {"path": "log.txt", "content": payload_b, "mode": "append"}
        ),
    )

    content = (ws / "log.txt").read_text(encoding="utf-8")
    # Both payloads must be present in full, in some order, without
    # interleaving (a runs of all-A then all-B, or all-B then all-A).
    assert content in (payload_a + payload_b, payload_b + payload_a), (
        f"payloads interleaved; got: {content!r}"
    )
    print("[append_mode_atomic_for_small_payloads] OK")


async def test_scratch_files_can_be_edited() -> None:
    """Workers had no way to edit a scratch file (a test harness): they
    rewrote it whole, string-replaced it through exec_code, or tried
    edit_workspace with ../scratch paths and got `Path escapes scratch dir`
    -- for a workspace tool."""
    restore = install(ScriptLLM({}))
    try:
        _boss, _mgr, dev = make_team()
        Path(dev.scratch_dir, "harness.js").write_text(
            "run(1);\nrun(2);\n", encoding="utf-8"
        )
        out = await work._edit_file(
            dev, {"path": "harness.js", "old_text": "run(2);", "new_text": "run(3);"}
        )
        assert out.startswith("edited harness.js"), out
        assert (
            Path(dev.scratch_dir, "harness.js").read_text(encoding="utf-8")
            == "run(1);\nrun(3);\n"
        )
        for args, expect in (
            ({"path": "nope.js", "old_text": "a", "new_text": "b"}, "Use `write_file`"),
            (
                {"path": "harness.js", "old_text": "run(9);", "new_text": "x"},
                "`read_file`",
            ),
            ({"path": "harness.js", "old_text": "run(", "new_text": "x"}, "2 times"),
        ):
            reply_ = await work._edit_file(dev, args)
            assert reply_.startswith("ERROR") and expect in reply_, reply_
        assert "edit_file" in [t["function"]["name"] for t in dev.tools]
        # A workspace tool pointed at scratch says where things are.
        try:
            await work._edit_workspace(
                dev, {"path": "../scratch/harness.js", "old_text": "a", "new_text": "b"}
            )
            raise AssertionError("a path outside the workspace was accepted")
        except ValueError as e:
            assert "outside the workspace" in str(e) and "edit_file" in str(e), e
    finally:
        restore()
    print("[scratch_files_can_be_edited] OK")


# -- only a version it has seen is overwritten --------------------------------------


async def test_read_workspace_records_path_in_persistent_set(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "doc.md").write_text("v1", encoding="utf-8")

    class _FakeAgent:
        workspace_dir = str(ws)
        scratch_dir = str(ws)
        messages: ClassVar[list] = []
        read_workspace_paths: ClassVar[set] = set()

    a = _FakeAgent()
    await _read_workspace(a, {"path": "doc.md"})
    assert "doc.md" in a.read_workspace_paths, a.read_workspace_paths
    print("[read_workspace_records_path_in_persistent_set] OK")


# What an agent has read is kept apart from its messages, so the check
# survives a compaction that wipes the original read_workspace tool_call.
async def test_lost_update_warning_survives_compaction(tmp_path: Path) -> None:
    """An agent READ a workspace path, then its messages were cleared
    (simulating compaction). What it saw survives outside the history: an
    overwrite of that version goes through, one of a version changed since
    is refused."""
    from taskgenie.tools.work import _read_workspace

    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "doc.md").write_text("v1", encoding="utf-8")

    class _FakeAgent:
        workspace_dir = str(ws)
        scratch_dir = str(ws)
        messages: ClassVar[list] = []
        read_workspace_paths: ClassVar[set] = set()
        workspace_stamps: ClassVar[dict] = {}

    agent = _FakeAgent()
    await _read_workspace(agent, {"path": "doc.md"})
    agent.messages.clear()  # the original read_workspace call is GONE
    result = await _write_workspace(
        agent, {"path": "doc.md", "content": "v2", "mode": "overwrite"}
    )
    assert result.startswith("wrote"), result
    (ws / "doc.md").write_text("someone else's, longer", encoding="utf-8")
    result = await _write_workspace(
        agent, {"path": "doc.md", "content": "v3", "mode": "overwrite"}
    )
    assert "refused" in result, result
    print("[lost_update_warning_survives_compaction] OK")


async def test_lost_update_warning_survives_path_form_drift(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "game.py").write_text("v1", encoding="utf-8")

    from taskgenie.tools.work import _read_workspace

    class _FakeAgent:
        workspace_dir = str(ws)
        scratch_dir = str(ws)
        messages: ClassVar[list] = []
        read_workspace_paths: ClassVar[set] = set()
        workspace_stamps: ClassVar[dict] = {}

    # Read under one form, overwrite under another: the same file, seen.
    agent = _FakeAgent()
    await _read_workspace(agent, {"path": "game.py"})
    result = await _write_workspace(
        agent, {"path": "./game.py", "content": "v2", "mode": "overwrite"}
    )
    assert result.startswith("wrote"), f"normalisation broken: {result!r}"
    print("[lost_update_warning_survives_path_form_drift] OK")


# Path normalisation makes ./foo == foo for the lost-update set.
def test_normalize_workspace_path_collapses_dot_segments() -> None:
    assert _normalize_workspace_path("./game.py") == "game.py"
    assert _normalize_workspace_path("dir/../game.py") == "game.py"
    assert _normalize_workspace_path("game.py") == "game.py"
    print("[normalize_workspace_path_collapses_dot_segments] OK")


async def test_a_failed_read_isnt_seeing_the_file(tmp_path: Path) -> None:
    """A read that failed shows the agent nothing: what's there now -- a file
    someone else made since, one too large to read whole -- isn't its to
    replace. A file that still doesn't exist needs no reading."""
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "large.md").write_text("someone's " * 10, encoding="utf-8")

    class _FakeAgent:
        workspace_dir = str(ws)
        scratch_dir = str(ws)
        messages: ClassVar[list] = []
        read_workspace_paths: ClassVar[set] = set()
        workspace_stamps: ClassVar[dict] = {}

    agent = _FakeAgent()

    async def read_then_overwrite(name: str, made_since: str | None) -> str:
        out = await work._read_workspace(agent, {"path": name})
        assert out.startswith("ERROR"), out
        if made_since is not None:
            (ws / name).write_text(made_since, encoding="utf-8")
        return await _write_workspace(
            agent, {"path": name, "content": "mine", "mode": "overwrite"}
        )

    saved = work.READ_MAX_BYTES
    work.READ_MAX_BYTES = 20
    try:
        assert "refused" in await read_then_overwrite("large.md", None)
    finally:
        work.READ_MAX_BYTES = saved
    assert "refused" in await read_then_overwrite("theirs.md", "their work")
    assert (ws / "theirs.md").read_text(encoding="utf-8") == "their work"
    assert (await read_then_overwrite("fresh.md", None)).startswith("wrote")
    assert (ws / "fresh.md").read_text(encoding="utf-8") == "mine"
    print("[a_failed_read_isnt_seeing_the_file] OK")


async def test_copy_from_workspace_records_on_the_loop() -> None:
    restore = install(ScriptLLM({}))
    try:
        _boss, _mgr, dev = make_team()
        Path(dev.workspace_dir, "data.csv").write_text("a,b\n", encoding="utf-8")
        out = await work._copy_from_workspace(
            dev, {"workspace_path": "data.csv", "scratch_path": "d.csv"}
        )
        assert out.startswith("copied") and "data.csv" in dev.read_workspace_paths
    finally:
        restore()
    print("[copy_from_workspace_records_on_the_loop] OK")


async def test_a_resumed_agent_keeps_track_of_its_files() -> None:
    """A resumed agent had no workspace_stamps (set in __init__ only): its
    own rewrites were objected to at every version, for good. It knows its
    own versions, and still someone else's from them."""
    from taskgenie.agent import Agent
    from taskgenie.org import current_org
    from taskgenie.tools import work

    _ceo, _mgr, dev = make_team()
    ws = Path(tempfile.mkdtemp())
    current_org().workspace_root = str(ws)
    data = dev.to_dict()
    for a in list(current_org().agents.values()):
        current_org().agents.pop(a.id, None)
    Agent.bulk_load(
        {d["id"]: d for d in [_ceo.to_dict(), _mgr.to_dict(), data]}, current_org()
    )
    resumed = current_org().agents[dev.id]
    resumed.workspace_dir = str(ws)
    (ws / "own.md").write_text("v1", encoding="utf-8")
    await work._read_workspace(resumed, {"path": "own.md"})

    async def overwrite(content: str) -> str:
        return await work._write_workspace(
            resumed, {"path": "own.md", "content": content, "mode": "overwrite"}
        )

    for version in ("v2", "v3"):
        out = await overwrite(version)
        assert out.startswith("wrote"), out
        assert (ws / "own.md").read_text(encoding="utf-8") == version
    (ws / "own.md").write_text("someone else's", encoding="utf-8")
    assert "refused" in await overwrite("v4")
    assert (ws / "own.md").read_text(encoding="utf-8") == "someone else's"
    print("[a_resumed_agent_keeps_track_of_its_files] OK")


# -- lists, and odd files -----------------------------------------------------------


# list_workspace filters tg-edit-tmp and surfaces symlinks.
async def test_list_workspace_filters_tempfiles_and_surfaces_symlinks(
    tmp_path: Path,
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "real.py").write_text("x", encoding="utf-8")
    (ws / ".real.py.abc.tg-edit-tmp").write_text("y", encoding="utf-8")

    if has_symlink_support():
        outside = tmp_path / "outside.txt"
        outside.write_text("z", encoding="utf-8")
        os.symlink(str(outside), str(ws / "link.md"))

    class _FakeAgent:
        workspace_dir = str(ws)
        scratch_dir = str(ws)

    result = await _list_workspace(_FakeAgent(), {})
    assert "real.py" in result
    assert ".tg-edit-tmp" not in result, (
        f"tempfile leaked into list_workspace output: {result!r}"
    )
    if has_symlink_support():
        assert "link.md" in result
        assert "symlinks" in result.lower() or "→" in result, (
            f"symlink not surfaced distinctly: {result!r}"
        )
    print("[list_workspace_filters_tempfiles_and_surfaces_symlinks] OK")


async def test_listing_skips_dependencies_and_is_capped() -> None:
    restore = install(ScriptLLM({}))
    try:
        _ceo, _mgr, dev = make_team()
        base = Path(dev.workspace_dir)
        for d in ("node_modules/pkg", ".git/objects", "src"):
            (base / d).mkdir(parents=True, exist_ok=True)
        (base / "node_modules/pkg/index.js").write_text("x", encoding="utf-8")
        (base / ".git/objects/ab").write_text("x", encoding="utf-8")
        (base / "src/app.py").write_text("print(1)", encoding="utf-8")
        many = base / "many"
        many.mkdir()
        for i in range(work._LIST_MAX_FILES + 50):
            (many / f"f{i:05d}.txt").write_text("", encoding="utf-8")
        out = await work._list_workspace(dev, {})
        assert "src" in out and "app.py" in out
        assert "index.js" not in out and "node_modules/" in out.replace("\\", "/")
        more = len(os.listdir(many)) - work._LIST_DIR_FILES
        assert f"and {more:,} more files here" in out, out[-400:]
    finally:
        restore()
    print("[listing_skips_dependencies_and_is_capped] OK")


async def test_files_snippets_and_lists() -> None:
    from taskgenie.context import dump_large_tool_result
    from taskgenie.runner import _read_plain_file
    from taskgenie.terminal import print_workspace

    base = Path(tempfile.mkdtemp())
    # A long non-ASCII snippet: by bytes, it goes by file (E2BIG before).
    agent = SimpleNamespace(
        name="Dev",
        scratch_dir=work.scratch_for("Dev-r5", str(CONFIG.work_dir / "r5" / "scratch")),
        workspace_dir=str(base),
    )
    code = "x = '" + "字" * 50_000 + "'\nprint(len(x))"
    out = await work._exec_code(agent, {"language": "python", "code": code})
    assert "exit_code=0" in out and "50000" in out, out[:300]
    # A long CJK file name: its temp name fits.
    name = "文" * 80 + ".txt"
    (base / name).write_text("a", encoding="utf-8")
    work.replace_safe(base / name, base, b"b")
    assert (base / name).read_text() == "b"
    # A small spill threshold doesn't make 1-byte parts.
    _, parts = dump_large_tool_result(
        "x" * 20_000, str(base / "spill"), 1, "c1", "t", 100
    )
    assert parts is not None and len(parts) <= 20, len(parts or [])
    # A huge README.md isn't read whole.
    (base / "README.md").write_bytes(b"x" * 2048)
    try:
        _read_plain_file(base / "README.md", base, limit=1024)
        raise AssertionError("read past the limit")
    except OSError:
        pass
    # The terminal's list skips node_modules.
    (base / "node_modules" / "x").mkdir(parents=True)
    (base / "node_modules" / "x" / "i.js").write_text("1")
    from rich.console import Console

    console = Console(record=True, width=200, file=io.StringIO())
    print_workspace(console, base)
    listed = console.export_text()
    assert "README.md" in listed and "node_modules" not in listed, listed
    print("[files_snippets_and_lists] OK")


async def test_files_snippets_and_names_pass3(tmp_path: Path) -> None:
    """Overwrites truncated in place (a reader saw half; a failed write lost
    the old file); a Python snippet over 64 KB couldn't import from its
    folder; a huge expression broke the language guess; names that aren't
    UTF-8 broke a resume (old scratch) and an export (its skipped list)."""
    import io
    import os

    from taskgenie import session as session_module
    from taskgenie.tools import work

    ws = Path(tempfile.mkdtemp())
    agent = SimpleNamespace(
        name="Dev",
        scratch_dir=work.scratch_for("Dev-p3", str(CONFIG.work_dir / "p3" / "scratch")),
        workspace_dir=str(ws),
        read_workspace_paths=set(),
        workspace_stamps={},
    )
    (ws / "doc.md").write_text("v1", encoding="utf-8")
    os.chmod(ws / "doc.md", 0o640)
    before = os.stat(ws / "doc.md").st_ino
    await work._file_info(agent, {"paths": ["doc.md"]})  # (seen: may replace it)
    await work._write_workspace(
        agent, {"path": "doc.md", "content": "v2", "mode": "overwrite"}
    )
    st = os.stat(ws / "doc.md")
    assert st.st_ino != before and (ws / "doc.md").read_text() == "v2", (
        "written in place"
    )
    assert st.st_mode & 0o777 == 0o640, oct(st.st_mode)
    (Path(agent.scratch_dir) / "new.md").write_text("v3", encoding="utf-8")
    before = st.st_ino
    out = await work._copy_to_workspace(
        agent,
        {"scratch_path": "new.md", "workspace_path": "doc.md", "mode": "overwrite"},
    )
    assert "copied" in out and os.stat(ws / "doc.md").st_ino != before, out

    (ws / "game.py").write_text("VALUE = 42\n", encoding="utf-8")
    code = "import game\nprint(game.VALUE)\n" + "# padding\n" * 8000
    out = await work._exec_workspace(agent, {"language": "python", "code": code})
    assert "42" in out, out[:400]

    assert work._guess_language("1+" * 30000 + "1") in ("python", "shell")

    old = tmp_path / "old"
    old.mkdir(parents=True)
    bad = os.fsencode(old) + b"/caf\xe9.txt"
    Path(os.fsdecode(bad)).write_bytes(b"kept")
    new = CONFIG.work_dir / f"p3-{tmp_path.name}"
    session_module._move_tree(old, new)  # no UnicodeEncodeError
    assert Path(os.fsdecode(os.fsencode(new) + b"/caf\xe9.txt")).read_bytes() == b"kept"

    proj = tmp_path / "proj"
    (proj / "d\udce9" / "node_modules").mkdir(parents=True)
    os.symlink("/etc/hostname", os.fsencode(proj) + b"/lnk\xe9")
    (proj / "ok.txt").write_text("x")
    work.zip_workspace(proj, 10_000_000, io.BytesIO())  # no UnicodeEncodeError
    print("[files_snippets_and_names_pass3] OK")


async def _async_tests(root: Path) -> None:
    await test_an_absolute_path_is_the_file_it_names()
    await test_a_copy_can_go_back()
    await test_a_write_that_cant_be_made_leaves_no_file()
    await test_new_lines_end_as_the_files_do()
    await test_file_info_reads_any_size_and_says_what_it_left_out()
    await test_edit_workspace_writes_in_place(root / "edit-workspace-writes")
    await test_edit_workspace_happy_path_still_works(root / "edit-workspace-happy")
    await test_concurrent_edits_both_land()
    await test_append_mode_atomic_for_small_payloads(root / "append-mode-atomic")
    await test_scratch_files_can_be_edited()
    await test_read_workspace_records_path_in_persistent_set(
        root / "read-workspace-records"
    )
    await test_lost_update_warning_survives_compaction(root / "lost-update-warning")
    await test_lost_update_warning_survives_path_form_drift(
        root / "lost-update-warning-survives"
    )
    await test_a_failed_read_isnt_seeing_the_file(root / "failed-read-does")
    await test_copy_from_workspace_records_on_the_loop()
    await test_a_resumed_agent_keeps_track_of_its_files()
    await test_list_workspace_filters_tempfiles_and_surfaces_symlinks(
        root / "list-workspace-filters"
    )
    await test_listing_skips_dependencies_and_is_capped()
    await test_files_snippets_and_lists()
    await test_files_snippets_and_names_pass3(root / "p3files")


def main() -> int:
    root = Path(tempfile.mkdtemp(prefix="tg-workspace-tools-"))
    for name in (
        "edit-workspace-writes",
        "edit-workspace-happy",
        "append-mode-atomic",
        "read-workspace-records",
        "lost-update-warning",
        "lost-update-warning-survives",
        "failed-read-does",
        "list-workspace-filters",
        "p3files",
    ):
        (root / name).mkdir()
    asyncio.run(_async_tests(root))
    test_edits_capped_crlf_and_one_lock_per_file()
    test_normalize_workspace_path_collapses_dot_segments()
    print("\nAll workspace-tools tests passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
