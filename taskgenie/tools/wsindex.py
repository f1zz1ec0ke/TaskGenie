"""What's in a workspace, fast: the scan and the contents `search_workspace`
and `list_workspace` share.

A project of 30,000 files on Docker Desktop's shared folder took a search
10 minutes (40 at worst): every file opened in turn, at 14 ms each -- 12,000
of them screenshots, read whole to find out they're binary -- by each agent
on its own, eight at a time. And a paused session waited for them all. So:

- **The scan** (names, sizes, times) goes over the folders in parallel.
  One runs at a time per folder asked for; calls that arrive while it does
  share the next one, which starts after they asked: each sees everything
  written before its call.
- **Contents** are kept, compressed, by the file's times, size and inode
  (TASKGENIE_SEARCH_CACHE_MB): a file is read again only once it changed.
  Of a binary file, only the first 8 KB are ever read.
- **Stoppable**: every wait looks at the caller's `stopped()`, so a pause (or
  the agent's end) doesn't wait for a search.

The workspace changes under it (AGENTS.md): folders are opened through
`work._open_dir`, files through `work._safe_open` -- never a link followed.
"""

from __future__ import annotations

import errno
import os
import stat
import threading
import time
import zlib
from collections import deque
from collections.abc import Callable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from queue import Empty, SimpleQueue
from typing import Any, NamedTuple

from taskgenie.config import CONFIG
from taskgenie.settings import SETTINGS
from taskgenie.tools import work

# The shared folder is slow to answer, not slow to read: many at once.
_IO_THREADS = 16
_IO = ThreadPoolExecutor(_IO_THREADS, thread_name_prefix="workspace-io")
# One caller's pieces of work queued at once: a small search gets its turn
# beside a big one.
_AHEAD = 2 * _IO_THREADS
# Files per piece of work (and bytes, for contents).
_STAT_CHUNK = 64
_READ_CHUNK = 16
_READ_CHUNK_BYTES = 4 * 1024 * 1024
# So many files, or bytes, `then` (see `search`) is given at a time.
_THEN_CHUNK = 256
_THEN_CHUNK_BYTES = 8 * 1024 * 1024
_POLL_SECONDS = 0.1
# A file changed this recently isn't kept: another write in the same tick of
# the folder's clock (which may be off from ours) would look the same.
_SETTLED_SECONDS = 10.0
_BINARY_PEEK = 8192
# What an entry costs beside its contents.
_ENTRY_BYTES = 300

Parts = tuple[str, ...]
Stopped = Callable[[], bool]


class StoppedError(Exception):
    """The caller stopped waiting (a pause, the end of its run)."""


class FileStat(NamedTuple):
    size: int
    mtime_ns: int
    ctime_ns: int
    inode: int
    links: int


@dataclass
class Folder:
    """One folder's entries, as scanned."""

    files: dict[str, FileStat] = field(default_factory=dict)
    links: dict[str, tuple[bool, str]] = field(default_factory=dict)
    """A link's name -> (to a folder?, its target)."""
    dirs: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)


class Snapshot:
    """The folders under `start` (parts below the workspace root)."""

    def __init__(self, start: Parts, folders: dict[Parts, Folder]) -> None:
        self.start = start
        self.folders = folders

    def walk(self) -> Iterator[tuple[Parts, Folder]]:
        """Each folder before those in it, by name (as `walk_files`)."""
        todo = [self.start]
        while todo:
            here = todo.pop()
            folder = self.folders.get(here)
            if folder is None:
                continue  # gone, or swapped for a link, as it was scanned
            yield here, folder
            todo.extend((*here, d) for d in sorted(folder.dirs, reverse=True))


# -- running pieces of work ----------------------------------------------------


def _run_all(pieces: deque[Callable[[], Any]], stopped: Stopped) -> Iterator[Any]:
    """Run `pieces` (which may grow meanwhile) in the pool, a few at a time;
    their results as they come. Raises `StoppedError`."""
    results: SimpleQueue[Future[Any]] = SimpleQueue()
    running: set[Future[Any]] = set()
    try:
        while pieces or running:
            while pieces and len(running) < _AHEAD:
                future = _IO.submit(pieces.popleft())
                running.add(future)
                future.add_done_callback(results.put)
            if stopped():
                raise StoppedError
            try:
                done = results.get(timeout=_POLL_SECONDS)
            except Empty:
                continue
            running.discard(done)
            yield done.result()
    finally:
        for future in running:
            future.cancel()


# -- the scan ------------------------------------------------------------------


def _open_folder(base: Path, parts: Parts) -> int:
    root = Path(os.path.abspath(base))
    anchor = work._anchor_of(root)
    return work._open_dir(anchor, (*root.relative_to(anchor).parts, *parts))


def _file_stat(name: str, fd: int) -> FileStat | None:
    try:
        st = os.stat(name, dir_fd=fd, follow_symlinks=False)
    except OSError:
        return None
    if not stat.S_ISREG(st.st_mode):
        return None
    return FileStat(st.st_size, st.st_mtime_ns, st.st_ctime_ns, st.st_ino, st.st_nlink)


def _scan_folder(base: Path, parts: Parts) -> tuple[Parts, Folder, list[str]] | None:
    """A folder's entries: its first files with their stats, and the names
    of the rest (a big folder's are shared out)."""
    folder = Folder()
    names: list[str] = []
    try:
        fd = _open_folder(base, parts)
    except OSError:
        if not parts:
            raise
        return None
    try:
        with os.scandir(fd) as entries:
            for e in entries:
                if e.is_symlink():
                    try:
                        target = os.readlink(e.name, dir_fd=fd)
                    except OSError:
                        target = "?"
                    folder.links[e.name] = (e.is_dir(), target)
                elif e.is_dir(follow_symlinks=False):
                    skip = e.name in work._UNLISTED_DIRS
                    (folder.skipped if skip else folder.dirs).append(e.name)
                elif not e.name.endswith(work._TEMP_SUFFIXES):
                    names.append(e.name)
        names.sort()
        for name in names[:_STAT_CHUNK]:
            if (st := _file_stat(name, fd)) is not None:
                folder.files[name] = st
    finally:
        os.close(fd)
    return parts, folder, names[_STAT_CHUNK:]


def _stat_names(
    base: Path, parts: Parts, names: list[str]
) -> tuple[Parts, dict[str, FileStat]]:
    try:
        fd = _open_folder(base, parts)
    except OSError:
        return parts, {}
    try:
        found = {n: st for n in names if (st := _file_stat(n, fd)) is not None}
    finally:
        os.close(fd)
    return parts, found


def scan(base: Path, start: Parts, stopped: Stopped) -> Snapshot:
    """Scan `start` in the workspace `base` now (see `snapshot`)."""
    folders: dict[Parts, Folder] = {}
    pieces: deque[Callable[[], Any]] = deque()

    def add_folder(parts: Parts) -> None:
        pieces.append(lambda: _scan_folder(base, parts))

    def add_names(parts: Parts, names: list[str]) -> None:
        pieces.append(lambda: _stat_names(base, parts, names))

    add_folder(start)
    for result in _run_all(pieces, stopped):
        if result is None:
            continue
        if len(result) == 2:
            parts, found = result
            folders[parts].files.update(found)
            continue
        parts, folder, rest = result
        folders[parts] = folder
        for d in folder.dirs:
            add_folder((*parts, d))
        for i in range(0, len(rest), _STAT_CHUNK):
            add_names(parts, rest[i : i + _STAT_CHUNK])
    return Snapshot(start, folders)


class _Scan:
    """A scan several callers wait for. It stops when none does."""

    def __init__(self) -> None:
        self.waiting = 0
        self.done = threading.Event()
        self.snapshot: Snapshot | None = None
        self.error: BaseException | None = None

    def unwanted(self) -> bool:
        return self.waiting <= 0


_SCANS_LOCK = threading.Lock()
_Key = tuple[str, Parts]
_running: dict[_Key, _Scan] = {}
_next: dict[_Key, _Scan] = {}


def _scan_thread(base: Path, key: _Key, this: _Scan) -> None:
    current: _Scan | None = this
    while current is not None:
        mine = current
        try:
            mine.snapshot = scan(base, key[1], mine.unwanted)
        except BaseException as e:  # noqa: BLE001 -- raised to those waiting
            mine.error = e
        with _SCANS_LOCK:
            following = _next.pop(key, None)
            if following is not None and following.waiting > 0:
                _running[key] = current = following
            else:
                _running.pop(key, None)
                current = None
        mine.done.set()


def snapshot(base: Path, start: Parts, stopped: Stopped) -> Snapshot:
    """`start` in the workspace `base` as it is now: scanned after this call
    began, with whoever else asked by then. Raises `StoppedError`."""
    key = (str(base), start)
    with _SCANS_LOCK:
        if key in _running:  # began before this call: the next one
            mine = _next.setdefault(key, _Scan())
            mine.waiting += 1
        else:
            mine = _running[key] = _Scan()
            mine.waiting += 1
            threading.Thread(
                target=_scan_thread,
                args=(base, key, mine),
                name="workspace-scan",
                daemon=True,
            ).start()
    try:
        while not mine.done.wait(_POLL_SECONDS):
            if stopped():
                raise StoppedError
    finally:
        with _SCANS_LOCK:
            mine.waiting -= 1
    if mine.error is not None:
        raise mine.error
    assert mine.snapshot is not None
    return mine.snapshot


# -- contents ------------------------------------------------------------------


class _Contents:
    """Text files' bytes by path, for as long as the file's stat is the same
    (None: binary). Full, it keeps what it has and reads the rest anew."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._kept: dict[tuple[str, str], tuple[FileStat, bytes | None]] = {}
        self._reading: dict[tuple[str, str, FileStat], Future[bytes | None]] = {}
        self.bytes = 0
        self.reads = 0

    def get(self, base: Path, rel: str, st: FileStat) -> bytes | None:
        """The file's bytes, or None if it's binary. Raises OSError."""
        where = (str(base), rel)
        theirs: Future[bytes | None] | None = None
        reading: Future[bytes | None] = Future()
        with self._lock:
            kept = self._kept.get(where)
            if kept is None or kept[0] != st:
                theirs = self._reading.get((*where, st))
                if theirs is None:
                    self._reading[(*where, st)] = reading
        if kept is not None and kept[0] == st:
            return None if kept[1] is None else zlib.decompress(kept[1])
        if theirs is not None:  # (another search's thread has it in hand)
            return theirs.result()
        try:
            data, same = _read(base, rel, st)
            if same:
                self._keep(where, st, data)
            reading.set_result(data)
            return data
        except BaseException as e:
            reading.set_exception(e)
            raise
        finally:
            with self._lock:
                self._reading.pop((*where, st), None)

    def _keep(self, where: tuple[str, str], st: FileStat, data: bytes | None) -> None:
        blob = None if data is None else zlib.compress(data, 1)
        cost = _ENTRY_BYTES + len(blob or b"")
        with self._lock:
            self.reads += 1
            old = self._kept.pop(where, None)
            if old is not None:
                self.bytes -= _ENTRY_BYTES + len(old[1] or b"")
            if self.bytes + cost <= CONFIG.search_cache_mb * 1024 * 1024:
                self._kept[where] = (st, blob)
                self.bytes += cost

    def forget_missing(self, base: Path, snap: Snapshot) -> None:
        """Drop what the scan of the whole workspace no longer found."""
        root = str(base)
        there = {
            "/".join((*parts, name))
            for parts, folder in snap.walk()
            for name in folder.files
        }
        with self._lock:
            for where in [w for w in self._kept if w[0] == root and w[1] not in there]:
                self.bytes -= _ENTRY_BYTES + len(self._kept.pop(where)[1] or b"")

    def fit(self) -> None:
        """TASKGENIE_SEARCH_CACHE_MB was lowered (Settings): drop what's over
        it, the oldest first."""
        with self._lock:
            while self._kept and self.bytes > CONFIG.search_cache_mb * 1024 * 1024:
                _, blob = self._kept.pop(next(iter(self._kept)))
                self.bytes -= _ENTRY_BYTES + len(blob or b"")

    def clear(self) -> None:
        with self._lock:
            self._kept.clear()
            self.bytes = self.reads = 0


CONTENTS = _Contents()
SETTINGS.on_change(lambda _changed: CONTENTS.fit())


def _stat_of(st: os.stat_result) -> FileStat:
    return FileStat(st.st_size, st.st_mtime_ns, st.st_ctime_ns, st.st_ino, st.st_nlink)


def _read(base: Path, rel: str, st: FileStat) -> tuple[bytes | None, bool]:
    """A file's bytes (None: binary), and whether they're those of the
    version `st` is of, for good (see _SETTLED_SECONDS)."""
    limit = work._SEARCH_MAX_FILE
    fd = work._safe_open(
        work._safe_path(str(base), rel, "workspace"), base, os.O_RDONLY
    )
    try:
        data: bytes | None = os.read(fd, _BINARY_PEEK)
        if data is not None and b"\0" in data:
            data = None
        elif os.fstat(fd).st_size > limit:  # (text: one a search leaves out)
            raise OSError(errno.EFBIG, "too big to search")
        elif data:
            pieces, total = [data], len(data)
            while chunk := os.read(fd, 1 << 20):
                total += len(chunk)
                if total > limit:  # (still growing)
                    raise OSError(errno.EFBIG, "too big to search")
                pieces.append(chunk)
            data = b"".join(pieces)
        after = _stat_of(os.fstat(fd))
    finally:
        os.close(fd)
    changed = max(st.mtime_ns, st.ctime_ns) / 1e9
    return data, after == st and time.time() - changed > _SETTLED_SECONDS


def search(
    base: Path,
    snap: Snapshot,
    look: Callable[[str, bytes], Any],
    stopped: Stopped,
    then: Callable[[list[Any]], list[Any]] = lambda found: found,
    skipped: list[tuple[str, str]] | None = None,
) -> list[Any]:
    """`look(path, bytes)` of every text file in `snap` (in the pool's
    threads), without the Nones; then -- in this thread, some files' at a
    time -- what `then` makes of each; in the files' order, without the Nones.
    Files that couldn't be looked at go into `skipped`: (path, why). Raises
    `StoppedError`."""
    left: list[tuple[str, str]] = [] if skipped is None else skipped
    files: list[tuple[str, FileStat]] = []
    for parts, folder in snap.walk():
        for name, st in sorted(folder.files.items()):
            rel = "/".join((*parts, name))
            if st.links == 1:
                files.append((rel, st))
            else:
                left.append((rel, "a hard link"))
    if not snap.start:
        CONTENTS.forget_missing(base, snap)

    def piece(first: int, some: list[tuple[str, FileStat]]) -> Callable[[], Any]:
        def run() -> list[tuple[int, Any]]:
            out = []
            for n, (rel, st) in enumerate(some, first):
                if stopped():
                    raise StoppedError  # (never part of an answer as if all)
                try:
                    data = CONTENTS.get(base, rel, st)
                except (OSError, ValueError) as e:
                    if isinstance(e, OSError) and e.errno == errno.EFBIG:
                        left.append((rel, f"{st.size / (1024 * 1024):,.0f} MB"))
                    elif isinstance(e, PermissionError):
                        left.append((rel, "can't be read"))
                    continue  # (or swapped for a link, or gone meanwhile)
                if data is not None and (found := look(rel, data)) is not None:
                    out.append((n, found))
            return out

        return run

    pieces: deque[Callable[[], Any]] = deque()
    first = 0
    while first < len(files):
        last, size = first, 0
        while last < len(files) and last - first < _READ_CHUNK:
            size += files[last][1].size
            last += 1
            if size >= _READ_CHUNK_BYTES:
                break
        pieces.append(piece(first, files[first:last]))
        first = last
    found: list[tuple[int, Any]] = []
    waiting: list[tuple[int, Any]] = []
    size = 0

    def go_on() -> None:
        made = then([x for _n, x in waiting])
        found.extend((n, x) for (n, _), x in zip(waiting, made) if x is not None)
        waiting.clear()

    for some in _run_all(pieces, stopped):
        waiting += some
        size += sum(files[n][1].size for n, _x in some)
        if len(waiting) >= _THEN_CHUNK or size >= _THEN_CHUNK_BYTES:
            go_on()
            size = 0
    go_on()
    found.sort(key=lambda x: x[0])
    left.sort()
    return [f for _n, f in found]
