"""The lines a pattern matches, for `search_workspace` -- a regular
expression's in a process of its own.

Python's `re` holds the interpreter's lock for as long as a match takes, and
nothing can interrupt it: an agent's `.*addEventListener.*setTimeout` on one
80 KB line of minified JavaScript stopped every session and the UI for 6 s
(four times that for twice the line), and `(a+)+$` never ends. So a regex is
compiled (one of 5,000 characters took 6 s) and matched by a child process
(`Apart`: `python -I` on this file, standard library only), which can be killed -- the search was paused, or its agent
stopped -- and which the kernel ends once it has worked too long
(CPU_SECONDS). It gets files' contents over a pipe, runs in / with an empty
environment, and opens no file. Plain text is matched in TaskGenie's own
process (`find`): that takes time in proportion to the text, whatever it is.
"""

from __future__ import annotations

import contextlib
import fcntl
import json
import os
import re
import resource
import select
import signal
import struct
import subprocess
import sys
from collections.abc import Callable, Iterator
from typing import Any, Self

# A matching line longer than this is cut down to the match.
LINE_CHARS = 240
# What a search's matching may take: this much of a processor's time, and a
# second more for each BYTES_PER_SECOND it's given (an ordinary regex does
# many times that, so a big workspace is searched to its end); and memory (a
# repeated group on one 8 MB line took 640 MB).
CPU_SECONDS = 30
BYTES_PER_SECOND = 4 * 1024 * 1024
MEMORY_BYTES = 1024 * 1024 * 1024
_POLL_MS = 100
_PIPE_BYTES = 1024 * 1024
# Before some texts: how many there are, then the size of each.
_NUMBER = struct.Struct("!Q")

# (How many lines match, the first of them as (number, text), lines in all.)
Found = tuple[int, list[tuple[int, str]], int]


class TooCostlyError(Exception):
    """The search "took too long", or too much memory."""


class BadPatternError(Exception):
    """Not a regex: what's wrong with it."""


def find(rx: re.Pattern[str], limit: int, data: bytes) -> Found:
    """The lines of `data` that `rx` matches."""
    total = 0
    shown: list[tuple[int, str]] = []
    lines = data.decode("utf-8", errors="replace").splitlines()
    for n, line in enumerate(lines, 1):
        m = rx.search(line)
        if m is None:
            continue
        total += 1
        if len(shown) < limit:
            shown.append((n, _clip(line, m)))
    return total, shown, len(lines)


def _clip(line: str, m: re.Match[str]) -> str:
    """A matching line, cut down around the match if it's long."""
    line = line.rstrip("\r")
    if len(line) <= LINE_CHARS:
        return line
    room = max(20, (LINE_CHARS - (m.end() - m.start())) // 2)
    lo, hi = max(0, m.start() - room), min(len(line), m.end() + room)
    head = f"[+{lo:,} chars]..." if lo else ""
    tail = f"...[+{len(line) - hi:,} chars]" if hi < len(line) else ""
    return head + line[lo:hi] + tail


class Apart:
    """A regex, and `find` with it, in a process of its own. `check` is called
    while it works, and may raise to give up."""

    def __init__(
        self, pattern: str, flags: int, limit: int, check: Callable[[], None]
    ) -> None:
        self._ask = {
            "pattern": pattern,
            "flags": flags,
            "limit": limit,
            "seconds": CPU_SECONDS,
        }
        self._check = check
        self._proc: subprocess.Popen[bytes] | None = None
        self._got = b""  # what it said, not taken yet

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc: object) -> None:
        proc = self._proc
        if proc is None:
            return
        proc.kill()
        for pipe in (proc.stdin, proc.stdout):
            with contextlib.suppress(OSError):  # (what it hadn't read yet)
                if pipe is not None:
                    pipe.close()
        proc.wait()

    def start(self) -> tuple[list[list[str]], bool]:
        """Start it and have it compile the regex. Returns what every line it
        matches has in it (`needed`), and whether it ignores case."""
        self._proc = subprocess.Popen(
            [sys.executable, "-I", os.path.abspath(__file__)],
            cwd="/",
            env={},
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
        assert self._proc.stdin is not None
        with contextlib.suppress(OSError):  # (fewer turns with it)
            fcntl.fcntl(self._proc.stdin, fcntl.F_SETPIPE_SZ, _PIPE_BYTES)
        with contextlib.suppress(BrokenPipeError):
            self._proc.stdin.write(json.dumps(self._ask).encode() + b"\n")
            self._proc.stdin.flush()
        said = self._reply()
        if "bad" in said:
            raise BadPatternError(said["bad"])
        return said["needed"], said["ignore_case"]

    def find(self, texts: list[bytes]) -> Iterator[Found]:
        """Each text's, as it's found (the one it's stuck in: the next)."""
        proc = self._proc
        assert proc is not None and proc.stdin is not None
        # (It reads them all before it matches, so this doesn't wait for a
        # match. If it has ended, its last words say why.)
        with contextlib.suppress(BrokenPipeError):
            sizes = (len(texts), *map(len, texts))
            proc.stdin.write(b"".join(map(_NUMBER.pack, sizes)))
            for data in texts:
                proc.stdin.write(data)
            proc.stdin.flush()
        for _ in texts:
            total, shown, lines = self._reply()
            yield total, [(n, text) for n, text in shown], lines

    def _reply(self) -> Any:
        """What it says next; TooCostlyError if it had to give up."""
        proc = self._proc
        assert proc is not None and proc.stdout is not None
        line = self._line(proc.stdout.fileno())
        if not line:
            code = proc.wait()
            if code == -signal.SIGXCPU:
                raise TooCostlyError(f"took too long (over {self._ask['seconds']} s)")
            if code == -signal.SIGKILL:
                raise TooCostlyError("took too much memory")
            raise RuntimeError(f"the search's process ended early ({code})")
        said = json.loads(line)
        if said is None:
            raise TooCostlyError(
                f"took too much memory (over {MEMORY_BYTES // 1024**2:,} MB)"
            )
        return said

    def _line(self, fd: int) -> bytes:
        """Its next line (b"" if it ended instead)."""
        poll = select.poll()
        poll.register(fd, select.POLLIN)
        while b"\n" not in self._got:
            self._check()
            if poll.poll(_POLL_MS):
                more = os.read(fd, 1 << 16)
                if not more:
                    return b""
                self._got += more
        line, self._got = self._got.split(b"\n", 1)
        return line


def needed(pattern: str, flags: int) -> list[list[str]]:
    """What every line `pattern` (a regex) matches has in it: one text of
    each of these lists ([]: there's no telling)."""
    # (Their names are made as they're imported, and pylint can't see them.)
    # pylint: disable=no-member
    from re import _constants as ops  # type: ignore[attr-defined]
    from re import _parser  # type: ignore[attr-defined]

    def in_all(items: Any) -> list[list[str]]:
        options: list[list[str]] = []
        run = ""
        for op, value in items:
            if op is ops.LITERAL:
                run += chr(value)
                continue
            if run:
                options.append([run])
                run = ""
            if op is ops.SUBPATTERN and not value[1] and not value[2]:
                options += in_all(value[3])
            elif op is ops.BRANCH:
                each = [rarest(in_all(branch)) for branch in value[1]]
                if all(each):
                    options.append([text for one in each for text in one or []])
            elif op in (ops.MAX_REPEAT, ops.MIN_REPEAT) and value[0] >= 1:
                options += in_all(value[2])
        if run:
            options.append([run])
        return options

    try:
        return in_all(_parser.parse(pattern, flags))
    except (re.error, RecursionError):
        return []


def rarest(options: list[list[str]]) -> list[str] | None:
    """Of `needed`'s lists, the one likely to rule out most: the longest."""
    return max(options, key=lambda o: min(map(len, o)), default=None)


def _serve() -> None:
    """The child: the regex in, what it needs out; then some texts in, a line
    of JSON out for each."""
    stdin = sys.stdin.buffer
    ask: dict[str, Any] = json.loads(stdin.readline())
    seconds = float(ask["seconds"])
    most = resource.getrlimit(resource.RLIMIT_CPU)[1]
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_AS, (MEMORY_BYTES, MEMORY_BYTES))
    os.nice(10)  # the sessions' loops first
    # (And if the container is out of memory, this goes, not TaskGenie.)
    with contextlib.suppress(OSError), open("/proc/self/oom_score_adj", "w") as f:
        f.write("1000")
    # (The kernel ends it, whether or not TaskGenie is still there.)
    resource.setrlimit(resource.RLIMIT_CPU, (int(seconds), most))
    try:
        rx = re.compile(ask["pattern"], ask["flags"])
        fold = rx.flags & re.IGNORECASE
        said = {"needed": needed(rx.pattern, fold), "ignore_case": bool(fold)}
    except (re.error, OverflowError) as e:
        said = {"bad": str(e)}
    except RecursionError:
        said = {"bad": "it's nested too deeply"}
    except MemoryError:
        said = None
    print(json.dumps(said), flush=True)
    while head := stdin.read(_NUMBER.size):
        count = _NUMBER.unpack(head)[0]
        sizes = [_NUMBER.unpack(stdin.read(_NUMBER.size))[0] for _ in range(count)]
        seconds += sum(sizes) / BYTES_PER_SECOND
        resource.setrlimit(resource.RLIMIT_CPU, (int(seconds), most))
        try:
            for data in [stdin.read(size) for size in sizes]:
                print(json.dumps(find(rx, ask["limit"], data)), flush=True)
        except MemoryError:
            print("null", flush=True)
            return


if __name__ == "__main__":
    _serve()
