"""Searching and listing a big workspace (a 30,000-file project: 10 minutes a
search, and a pause that waited for eight of them), and a history that goes
on after a git was killed (nine days without a commit, on a left
`index.lock`).

Standalone: `python -m tests.test_workspace_index`. No model is used.
"""

from __future__ import annotations

import asyncio
import os
import re
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

from taskgenie.agent import Agent
from taskgenie.config import CONFIG
from taskgenie.org import current_org
from taskgenie.tools import work, wsindex
from taskgenie.versions import WorkspaceVersions
from tests.test_review_full1 import _team
from tests.test_review_rt4 import ScriptLLM, _install


def _never() -> bool:
    return False


def _find(base: Path, pattern: str, where: str = "", flags: int = 0) -> str:
    return work._search_io(base, where, re.compile(pattern, flags), 50, _never)


def test_a_search_reads_only_what_changed() -> None:
    base = Path(tempfile.mkdtemp(prefix="tg-index-"))
    saved = wsindex._SETTLED_SECONDS
    wsindex._SETTLED_SECONDS = -1.0  # (what changed just now is kept too)
    wsindex.CONTENTS.clear()
    try:
        for n in range(300):  # (more than one piece of a folder)
            (base / f"f{n:03}.txt").write_text(f"line\nvalue {n}\n", encoding="utf-8")
        (base / "b" / "deep").mkdir(parents=True)
        (base / "a").mkdir()
        (base / "a" / "x.js").write_text("massKg = 1\nMASSKG\n", encoding="utf-8")
        (base / "b" / "deep" / "y.js").write_text("massKg = 2\n", encoding="utf-8")
        (base / "z.js").write_text("massKg = 3\n", encoding="utf-8")
        (base / "shot.png").write_bytes(b"\x89PNG\0massKg" + bytes(3 << 20))
        (base / "node_modules").mkdir()
        (base / "node_modules" / "m.js").write_text("massKg", encoding="utf-8")
        out = _find(base, "massKg")
        # A folder's files, then its folders, by name: as they were listed.
        assert out.splitlines() == [
            "3 matching line(s) in 3 file(s):",
            "z.js:1: massKg = 3",
            "a/x.js:1: massKg = 1",
            "b/deep/y.js:1: massKg = 2",
        ], out
        reads = wsindex.CONTENTS.reads
        assert reads == 304, reads
        assert _find(base, "masskg", flags=re.IGNORECASE).startswith(
            "4 matching line(s) in 3"
        )
        assert "a/x.js:1" in _find(base, "massKg", "a")
        assert "b/deep" not in _find(base, "massKg", "a")
        assert wsindex.CONTENTS.reads == reads, "read again, unchanged"
        # Changed (the same size), new, gone.
        (base / "z.js").write_text("massKg = 9\n", encoding="utf-8")
        (base / "new.txt").write_text("massKg\n", encoding="utf-8")
        (base / "a" / "x.js").unlink()
        out = _find(base, "massKg")
        assert "z.js:1: massKg = 9" in out and "new.txt:1" in out, out
        assert "a/x.js" not in out and wsindex.CONTENTS.reads == reads + 2, out
        assert len(wsindex.CONTENTS._kept) == 304  # (the one gone isn't kept)
        # A cache with no room: the same answers, read each time.
        mb = CONFIG.search_cache_mb
        object.__setattr__(CONFIG, "search_cache_mb", 0)
        wsindex.CONTENTS.clear()
        try:
            assert _find(base, "massKg") == out
            assert wsindex.CONTENTS.bytes == 0
        finally:
            object.__setattr__(CONFIG, "search_cache_mb", mb)
    finally:
        wsindex._SETTLED_SECONDS = saved
        wsindex.CONTENTS.clear()
    print("[a_search_reads_only_what_changed] OK")


def test_a_write_in_the_same_tick_is_seen() -> None:
    """A file just written may be written again with the same times and size:
    it isn't kept until that can't be."""
    base = Path(tempfile.mkdtemp(prefix="tg-index-"))
    wsindex.CONTENTS.clear()
    f = base / "a.txt"
    f.write_text("one", encoding="utf-8")
    assert "a.txt:1: one" in _find(base, "one")
    assert not wsindex.CONTENTS._kept
    f.write_text("two", encoding="utf-8")
    assert "a.txt:1: two" in _find(base, "two")
    print("[a_write_in_the_same_tick_is_seen] OK")


def test_links_arent_followed_by_the_index() -> None:
    base = Path(tempfile.mkdtemp(prefix="tg-index-"))
    outside = Path(tempfile.mkdtemp(prefix="tg-outside-"))
    (outside / "secret.txt").write_text("secret", encoding="utf-8")
    (base / "real").mkdir()
    (base / "real" / "a.txt").write_text("mine", encoding="utf-8")
    (base / "dir").symlink_to(outside, target_is_directory=True)
    (base / "file.txt").symlink_to(outside / "secret.txt")
    os.link(outside / "secret.txt", base / "hard.txt")
    assert _find(base, "secret").startswith("No matches")
    listing = work._workspace_listing(base)
    assert "dir  (linked directory, not followed)" in listing, listing
    assert f"file.txt  → {outside / 'secret.txt'}" in listing, listing
    # Swapped for a link after the scan: refused when it's opened.
    snap = wsindex.snapshot(base, (), _never)
    (base / "real" / "a.txt").unlink()
    (base / "real").rmdir()
    (outside / "a.txt").write_text("secret", encoding="utf-8")
    (base / "real").symlink_to(outside, target_is_directory=True)
    seen: list[bytes] = []
    wsindex.search(base, snap, lambda _rel, data: seen.append(data), _never)
    assert seen == [], seen
    print("[links_arent_followed_by_the_index] OK")


def test_searches_find_what_line_by_line_matching_does() -> None:
    """Ruling files out by the texts a pattern needs never loses a match."""
    lines = [
        "foo bar", "Foo(12)", "price: $5", "STRASSE straße", "\u212aelvin kelvin",
        "a+b", "", "fob", "tab\there", "60,449", "x" * 400 + "needle" + "y" * 400,
    ]  # fmt: skip
    base = Path(tempfile.mkdtemp(prefix="tg-index-"))
    for n, line in enumerate(lines):
        (base / f"{n:02}.txt").write_bytes(line.encode("utf-8"))
    (base / "bad.txt").write_bytes(b"caf\xe9 foo")
    texts = {
        p.name: p.read_bytes().decode("utf-8", errors="replace")
        for p in sorted(base.iterdir())
    }
    patterns = [
        "foo", "fo[ob]", "foo|60,449", "(foo|fob)", "^foo", "bar$", r"\$\d", "kelvin",
        "stra", "a\\+b", "(?:Foo)\\(", "(?i:FOO)", "x*needle", "(needle)?foo", "caf\ufffd",
        "[^z]+lvin", r"\bfob\b", "(?<=f)oo", "(60|61),449", "", "f(o)\\1",
    ]  # fmt: skip
    for pattern in patterns:
        for flags in (0, re.IGNORECASE):
            rx = re.compile(pattern, flags)
            want = {
                name
                for name, text in texts.items()
                if any(rx.search(line) for line in text.splitlines())
            }
            out = work._search_io(base, "", rx, 300, _never)
            got = {line.split(":")[0] for line in out.splitlines()[1:]}
            assert got == want, (pattern, flags, got ^ want)
    print("[searches_find_what_line_by_line_matching_does] OK")


def test_calls_share_a_scan_that_started_after_them() -> None:
    base = Path(tempfile.mkdtemp(prefix="tg-index-"))
    (base / "first.txt").write_text("1", encoding="utf-8")
    real, started, go, scans = wsindex.scan, threading.Event(), threading.Event(), []

    def slow(b: Path, start: Any, stopped: Any) -> Any:
        scans.append(start)
        snap = real(b, start, stopped)
        started.set()
        go.wait(10)
        return snap

    wsindex.scan = slow  # type: ignore[assignment]
    got: list[set[str]] = []
    try:

        def ask() -> None:
            got.append(set(wsindex.snapshot(base, (), _never).folders[()].files))

        one = threading.Thread(target=ask)
        one.start()
        assert started.wait(10)
        # Written after that scan looked, before these calls: they see it.
        (base / "second.txt").write_text("2", encoding="utf-8")
        others = [threading.Thread(target=ask) for _ in range(7)]
        for t in others:
            t.start()
        while wsindex._next.get((str(base), ())) is None or (
            wsindex._next[(str(base), ())].waiting < 7
        ):
            time.sleep(0.01)
        go.set()
        for t in (one, *others):
            t.join(10)
    finally:
        wsindex.scan = real
    assert sorted(map(len, got)) == [1] + [2] * 7, got
    assert len(scans) == 2, scans
    assert not wsindex._running and not wsindex._next
    print("[calls_share_a_scan_that_started_after_them] OK")


async def test_a_pause_stops_a_search() -> None:
    restore = _install(ScriptLLM({}))
    saved = work._PAUSE_GRACE_SECONDS, wsindex._read
    work._PAUSE_GRACE_SECONDS = 0.2
    wsindex.CONTENTS.clear()
    reads: list[str] = []

    def slow(base: Path, rel: str, st: Any) -> Any:
        reads.append(rel)
        time.sleep(0.05)
        return b"text", False

    try:
        _ceo, _mgr, dev = _team()
        ws = Path(current_org().workspace_root or "")
        for n in range(1500):
            (ws / f"f{n}.txt").write_text("text", encoding="utf-8")
        wsindex._read = slow  # type: ignore[assignment]
        task = asyncio.create_task(work._search_workspace(dev, {"pattern": "text"}))
        await asyncio.sleep(0.5)
        assert not task.done()
        dev.org.holding = True  # (the session's pause)
        out = await asyncio.wait_for(task, 2)
        assert out.startswith("[paused]") and "same call again" in out, out
        # Both tools, and at once while it's still paused -- once the grace
        # is over: a quick one still answers.
        assert "f1.txt" in await work._list_workspace(dev, {})
        dev.org.holding = False
        # The end of the agent's run (a Stop) ends its search too.
        task = asyncio.create_task(work._search_workspace(dev, {"pattern": "text"}))
        await asyncio.sleep(0.4)
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        await asyncio.sleep(0.3)
        before = len(reads)
        await asyncio.sleep(0.3)
        assert len(reads) == before < 1500, (before, len(reads))
    finally:
        work._PAUSE_GRACE_SECONDS, wsindex._read = saved
        current_org().holding = False
        restore()
    print("[a_pause_stops_a_search] OK")


async def test_the_history_goes_on_after_a_killed_git() -> None:
    restore = _install(ScriptLLM({}))
    saved = CONFIG.data_dir
    object.__setattr__(CONFIG, "data_dir", tempfile.mkdtemp(prefix="tg-versions-"))
    try:
        _ceo, mgr, dev = _team()
        ana = Agent(
            name="Ana", role_type="worker", system_prompt="Ana", parent=mgr, depth=2
        )
        ws = Path(current_org().workspace_root or "")
        (ws / "a.txt").write_text("v1\n", encoding="utf-8")
        (ws / "b.txt").write_text("v1\n", encoding="utf-8")
        versions = WorkspaceVersions.open(ws)
        assert versions is not None
        dev.org.versions = versions
        versions.begin()
        await versions.flush()

        # Killed between an author's `add` and the commit, its locks left.
        (ws / "a.txt").write_text("v2\n", encoding="utf-8")
        versions.note_write(dev, "a.txt")
        versions.git("add", "a.txt", writing=True)
        (ws / "b.txt").write_text("v2\n", encoding="utf-8")
        versions.note_write(ana, "b.txt")
        branch = versions.git("symbolic-ref", "HEAD").strip()
        for lock in ("index.lock", "HEAD.lock", f"{branch}.lock"):
            (versions.git_dir / lock).write_bytes(b"")
        versions.request(ana, "Change b")
        await versions.flush()
        log = versions.git("log", "--format=@%an", "--name-only").split()
        assert versions.trouble is None, versions.trouble
        assert log[log.index("@Ana") + 1] == "b.txt", log
        assert log[log.index("@Dev") + 1] == "a.txt", log
        assert versions.git("status", "--porcelain") == ""
        assert not list(versions.git_dir.rglob("*.lock"))

        # Failing: said once, in the answers too, until it works again.
        told: list[tuple[str, bool]] = []
        versions.on_trouble = lambda text, failing: told.append((text, failing))
        real = versions._add

        def broken(_paths: list[str]) -> None:
            raise RuntimeError("git add failed (128): no space left on device")

        versions._add = broken  # type: ignore[method-assign]
        for text in ("v3\n", "v4\n"):
            (ws / "a.txt").write_text(text, encoding="utf-8")
            versions.request(dev, "Change a")
            await versions.flush()
        assert len(told) == 1 and told[0][1] and "no space left" in told[0][0], told
        out = await work._workspace_history(dev, {})
        assert out.startswith("[WARNING: commits have failed since"), out
        versions._add = real  # type: ignore[method-assign]
        versions.request(dev, "Change a")
        await versions.flush()
        assert len(told) == 2 and not told[1][1], told
        assert not (await work._workspace_history(dev, {})).startswith("[WARNING")
        assert versions.show("HEAD", "a.txt") == (b"v4\n", False)

        # A file deleted between the look and the `add` doesn't stop the rest.
        (ws / "c.txt").write_text("c", encoding="utf-8")
        versions._add(["gone.txt", "c.txt"])
        assert "c.txt" in versions.git("ls-files")
    finally:
        object.__setattr__(CONFIG, "data_dir", saved)
        restore()
    print("[the_history_goes_on_after_a_killed_git] OK")


async def _async_tests() -> None:
    await test_a_pause_stops_a_search()
    await test_the_history_goes_on_after_a_killed_git()


def main() -> int:
    test_a_search_reads_only_what_changed()
    test_a_write_in_the_same_tick_is_seen()
    test_links_arent_followed_by_the_index()
    test_searches_find_what_line_by_line_matching_does()
    test_calls_share_a_scan_that_started_after_them()
    asyncio.run(_async_tests())
    print("\nAll workspace-index tests passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
