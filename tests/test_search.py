"""What `search_workspace` matches, and what that may cost: a regex works in
a process of its own (matcher.py), so one that takes forever stops nobody
else, and ends; and a search says what it didn't look into.

Standalone: `python -m tests.test_search`. No model is used.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import re
import signal
import sys
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from taskgenie.agent import Agent
from taskgenie.org import current_org
from taskgenie.tools import matcher, work, wsindex
from tests.fakes import ScriptLLM
from tests.helpers import install, make_team

# Python's `re` never comes back from this one.
_ENDLESS = r"(a+)+$"
_TRAP = "a" * 60 + "b"


@contextlib.contextmanager
def _worker() -> Iterator[tuple[Agent, Path]]:
    restore = install(ScriptLLM({}))
    try:
        _ceo, _mgr, dev = make_team()
        yield dev, Path(current_org().workspace_root or "")
    finally:
        current_org().holding = False
        restore()


@contextlib.contextmanager
def _longest_stall() -> Iterator[list[float]]:
    """How long the other threads of this process stood still at most."""
    gaps = [0.0]
    over = threading.Event()

    def beat() -> None:
        last = time.monotonic()
        while not over.wait(0.01):
            now = time.monotonic()
            gaps[0] = max(gaps[0], now - last)
            last = now

    thread = threading.Thread(target=beat)
    thread.start()
    try:
        yield gaps
    finally:
        over.set()
        thread.join()


def _matchers() -> list[int]:
    """The matching processes this one has started, still running."""
    found = []
    for proc in Path("/proc").glob("[0-9]*"):
        with contextlib.suppress(OSError):
            parent = re.search(r"PPid:\s*(\d+)", (proc / "status").read_text())
            ours = parent is not None and int(parent[1]) == os.getpid()
            if ours and b"matcher.py" in (proc / "cmdline").read_bytes():
                found.append(int(proc.name))
    return found


async def _search(agent: Agent, pattern: str, **args: Any) -> str:
    return await work._search_workspace(agent, {"pattern": pattern, **args})


async def test_a_regex_that_takes_forever_ends_and_stops_nobody() -> None:
    saved = matcher.CPU_SECONDS
    try:
        with _worker() as (dev, ws):
            for n in range(20):
                (ws / f"f{n}.txt").write_text("aab\nnothing\n", encoding="utf-8")
            (ws / "trap.txt").write_text(f"fine\n{_TRAP}\n", encoding="utf-8")
            # A line of minified code: quadratic, so it ends by itself.
            code = "document.addEventListener('x',function(e){e=1});" * 150
            (ws / "app.min.js").write_text(code, encoding="utf-8")
            with _longest_stall() as stall:
                slow = await _search(
                    dev,
                    r".*addEventListener.*setTimeout",
                    regex=True,
                    path="app.min.js",
                )
                matcher.CPU_SECONDS = 1
                endless = await _search(dev, _ENDLESS, regex=True)
            assert slow.startswith("No matches"), slow
            assert endless.startswith("ERROR: the search took too long"), endless
            # What to change, and where it got stuck.
            for part in (
                "over 1 s",
                ", in trap.txt:",
                "(a+)+",
                "regex: false",
                "`path`",
            ):
                assert part in endless, (part, endless)
            assert stall[0] < 0.5, stall
            assert not _matchers()
            # The next search is fine.
            assert "trap.txt:1: fine" in await _search(dev, "^fi+ne$", regex=True)
    finally:
        matcher.CPU_SECONDS = saved
    print("[a_regex_that_takes_forever_ends_and_stops_nobody] OK")


async def test_reading_a_regex_stops_nobody_either() -> None:
    """A regex takes time before it's matched with anything: 5,000 characters
    of these took 6 s to compile, in TaskGenie's own process. It's compiled
    where it's matched, with the same limit; what's wrong with one, and what
    it needs a line to have, comes from there."""
    saved = matcher.CPU_SECONDS
    costly = "[\u0100-\U0010ffff]" * 3000
    try:
        with _worker() as (dev, ws):
            (ws / "a.txt").write_text("Fine line\nother\n", encoding="utf-8")
            matcher.CPU_SECONDS = 1
            with _longest_stall() as stall:
                out = await _search(dev, costly, regex=True, ignore_case=True)
            assert out.startswith("ERROR: just reading this regex took too long"), out
            assert "regex: false" in out and stall[0] < 0.5, (out, stall)
            assert not _matchers()
            for bad, why in (
                ("(a", "missing )"),
                ("a{99999999999}", "too large"),
                ("(" * 5000 + ")" * 5000, "nested"),
            ):
                out = await _search(dev, bad, regex=True)
                assert out.startswith("ERROR: bad regex (") and why in out, (bad, out)
            for text in ("Fine\nline", "(Fine)\\n(line)"):
                out = await _search(dev, text, regex="(" in text)
                assert "has a line break" in out, out
            # Its own (?i) counts, and plain text is as it's written.
            assert "a.txt:1: Fine" in await _search(dev, "(?i)fINE", regex=True)
            assert "No matches for 'fINE'" in await _search(dev, "fINE", regex=True)
            assert "a.txt:1: Fine" in await _search(dev, "fINE", ignore_case=True)
            assert "No matches for 'F.ne'." in await _search(dev, "F.ne")
    finally:
        matcher.CPU_SECONDS = saved
    print("[reading_a_regex_stops_nobody_either] OK")


async def test_a_pause_ends_a_regex_and_it_has_nothing_of_ours() -> None:
    saved = work._PAUSE_GRACE_SECONDS
    work._PAUSE_GRACE_SECONDS = 0.2
    os.environ["TG_TEST_SECRET"] = "ours"
    try:
        with _worker() as (dev, ws):
            (ws / "trap.txt").write_text(_TRAP, encoding="utf-8")
            task = asyncio.create_task(_search(dev, _ENDLESS, regex=True))
            await asyncio.sleep(1)
            (pid,) = _matchers()
            # Neither TaskGenie's environment, nor a folder agents write.
            assert Path(f"/proc/{pid}/environ").read_bytes() == b""
            assert os.readlink(f"/proc/{pid}/cwd") == "/"
            # (Out of memory, the kernel ends this one, not TaskGenie.)
            assert Path(f"/proc/{pid}/oom_score_adj").read_text().strip() == "1000"
            assert not task.done()
            dev.org.holding = True
            out = await asyncio.wait_for(task, 2)
            assert out.startswith("[paused]"), out
            assert not _matchers()
            dev.org.holding = False
            task = asyncio.create_task(_search(dev, _ENDLESS, regex=True))
            await asyncio.sleep(1)
            os.kill(_matchers()[0], signal.SIGKILL)
            out = await asyncio.wait_for(task, 2)
            assert "took too much memory and was stopped, in trap.txt" in out, out
            # And so does the end of its agent's run.
            dev.org.holding = False
            task = asyncio.create_task(_search(dev, _ENDLESS, regex=True))
            await asyncio.sleep(1)
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            await asyncio.sleep(0.5)
            assert not _matchers()
    finally:
        work._PAUSE_GRACE_SECONDS = saved
        del os.environ["TG_TEST_SECRET"]
    print("[a_pause_ends_a_regex_and_it_has_nothing_of_ours] OK")


async def test_slow_searches_hold_up_nothing_else() -> None:
    """They ran on the threads that file tools and saves use: 40 long ones
    were all of them, and a one-line write waited 20 s."""
    go = threading.Event()
    begun: list[int] = []
    real = work._search_io

    def slow(*args: Any) -> str:
        begun.append(1)
        assert go.wait(20)
        return "found"

    work._search_io = slow  # type: ignore[assignment]
    try:
        with _worker() as (dev, _ws):
            searches = [asyncio.create_task(_search(dev, "x")) for _ in range(60)]
            while len(begun) < 8:  # (the loop's own threads: at least 5)
                await asyncio.sleep(0.01)
            await asyncio.sleep(0.2)
            write = {"path": "a.txt", "content": "hi"}
            try:
                out = await asyncio.wait_for(work._write_workspace(dev, write), 5)
            finally:
                go.set()
            assert out.startswith("wrote"), out
            assert set(await asyncio.gather(*searches)) == {"found"}
    finally:
        go.set()
        work._search_io = real
    print("[slow_searches_hold_up_nothing_else] OK")


async def test_it_says_what_it_didnt_look_into() -> None:
    saved = work._SEARCH_MAX_FILE, work.RANGE_MAX_BYTES
    work._SEARCH_MAX_FILE = 100_000
    work.RANGE_MAX_BYTES = 1_000_000
    wsindex.CONTENTS.clear()
    try:
        with _worker() as (dev, ws):
            (ws / "a.txt").write_text("needle\n", encoding="utf-8")
            (ws / "big.log").write_text(
                "line\n" * 30_000 + "needle\n", encoding="utf-8"
            )
            (ws / "huge.log").write_text("line\n" * 300_000, encoding="utf-8")
            (ws / "big.bin").write_bytes(bytes(200_000))
            (ws / "one.txt").write_text("needle\n", encoding="utf-8")
            os.link(ws / "one.txt", ws / "two.txt")
            (ws / "shut.txt").write_text("needle\n", encoding="utf-8")
            (ws / "shut.txt").chmod(0)
            for regex in (False, True):
                out = await _search(dev, "needle", regex=regex)
                assert out.splitlines()[:2] == [
                    "1 matching line(s) in 1 file(s):",
                    "a.txt:1: needle",
                ], out
                left = out.splitlines()[-1]
                assert left.startswith("Not searched: big.log (0 MB), huge.log ("), left
                for part in ("one.txt (a hard link)", "shut.txt (can't be read)"):
                    assert part in left, (part, left)
                # A binary file is never searched (the description says so).
                assert "big.bin" not in left, left
                none = await _search(dev, "nowhere", regex=regex)
                assert none.startswith("No matches for 'nowhere'.\nNot searched: "), (
                    none
                )
                # Named, a big one is searched.
                one = await _search(dev, "needle", regex=regex, path="big.log")
                assert one.endswith("\nbig.log:30001: needle"), one
            for path, why in (
                ("huge.log", "too large to search here"),
                ("big.bin", "isn't text"),
                ("one.txt", "hard"),
            ):
                out = await _search(dev, "needle", path=path)
                assert out.startswith("ERROR") and why in out, out
    finally:
        work._SEARCH_MAX_FILE, work.RANGE_MAX_BYTES = saved
        wsindex.CONTENTS.clear()
    print("[it_says_what_it_didnt_look_into] OK")


async def test_a_big_file_in_pieces() -> None:
    saved = work._SEARCH_PIECE
    work._SEARCH_PIECE = 1000
    try:
        with _worker() as (dev, ws):
            lines = [
                f"{n} {'match' if n % 7 == 0 else 'x' * (n % 50)}" for n in range(999)
            ]
            (ws / "log.txt").write_text("\n".join(lines), encoding="utf-8")
            want = [
                f"log.txt:{n}: {line}"
                for n, line in enumerate(lines, 1)
                if "match" in line
            ]
            for regex in (False, True):
                out = await _search(dev, "match", regex=regex, max_matches=100)
                assert out.splitlines()[1:] == want[:100], out
                assert f"{len(want)} matching line(s) in 1 file(s) (the first" in out
    finally:
        work._SEARCH_PIECE = saved
    print("[a_big_file_in_pieces] OK")


async def test_a_line_break_cant_be_found() -> None:
    with _worker() as (dev, ws):
        (ws / "a.py").write_text("def f():\n    return 1\n", encoding="utf-8")
        for pattern, regex in (
            ("def f():\n    return 1", False),
            (r"def f\(\):\n\s+return", True),
            (r"(?:f\(\):\n)+", True),
        ):
            out = await _search(dev, pattern, regex=regex)
            assert out.startswith("ERROR: the pattern has a line break"), out
            assert "`read_workspace`" in out, out
        # One that only may have it is fine.
        for pattern in (r"def [^\n]+", r"return 1(\n|$)", r"def f\(\):\n?"):
            out = await _search(dev, pattern, regex=True)
            assert out.startswith("1 matching line(s)"), (pattern, out)
        # (Two characters, as they are in the file.)
        assert "No matches" in await _search(dev, r"\n", regex=False)
    print("[a_line_break_cant_be_found] OK")


async def _async_tests() -> None:
    await test_a_regex_that_takes_forever_ends_and_stops_nobody()
    await test_reading_a_regex_stops_nobody_either()
    await test_a_pause_ends_a_regex_and_it_has_nothing_of_ours()
    await test_slow_searches_hold_up_nothing_else()
    await test_it_says_what_it_didnt_look_into()
    await test_a_big_file_in_pieces()
    await test_a_line_break_cant_be_found()


def main() -> int:
    asyncio.run(_async_tests())
    print("\nAll search tests passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
