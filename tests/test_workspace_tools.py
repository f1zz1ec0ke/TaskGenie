"""The workspace's file tools: a path means one file however it's written, a
copy taken out can go back, a write that can't be made leaves nothing, and
`file_info` reads files of any size.

Standalone: `python -m tests.test_workspace_tools`. No model is used.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import os
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from taskgenie.agent import Agent
from taskgenie.org import current_org
from taskgenie.tools import work
from tests.test_review_full1 import _team
from tests.test_review_rt4 import ScriptLLM, _install


@contextlib.contextmanager
def _worker() -> Iterator[tuple[Agent, Path]]:
    restore = _install(ScriptLLM({}))
    try:
        _ceo, _mgr, dev = _team()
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


async def _async_tests() -> None:
    await test_an_absolute_path_is_the_file_it_names()
    await test_a_copy_can_go_back()
    await test_a_write_that_cant_be_made_leaves_no_file()
    await test_new_lines_end_as_the_files_do()
    await test_file_info_reads_any_size_and_says_what_it_left_out()


def main() -> int:
    asyncio.run(_async_tests())
    print("\nAll workspace-tools tests passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
