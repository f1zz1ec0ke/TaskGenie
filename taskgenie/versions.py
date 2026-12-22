"""The workspace's history: a git repository the harness commits to.

Three departments of a 380-agent run ranked it their top ask: with no prior
bytes, a revert was "archaeology" (and one only worked because a scratch
copy happened to survive a reboot), and "tests unmodified" couldn't be
checked. So every time a worker's run ends, the harness commits the
workspace -- author the agent, message its task -- and agents read the
history (`workspace_history`, `workspace_diff`) and put a file back as it
was (`restore_workspace`).

The repository is TaskGenie's, not the agents': its git dir is in
TaskGenie's data dir, which agents' code never sees, and the workspace is
only its work tree. A `.git` in the workspace (which agents' code could
write) is never read for config or hooks: git runs with no system or user
config, hooks pointed nowhere and no fsmonitor. Git doesn't follow links in
a work tree (it stores them as links).

Commits are slow on a big shared folder (git stats every file: seconds for
thousands on Docker Desktop's mount), so one committer per repository runs
them in the background, one at a time, when a worker's run ends.

Each changed file is committed under the agent that changed it, whoever's
run ended: a commit is one author's files. A tool's write is recorded with
its path and time (`note_write`); code an agent runs (a snippet, a
background job) as a time span (`code_started`), and a file whose time
falls in one agent's span is that agent's. Spans of several agents' code
overlapping: the one whose code names the file, or a commit of TaskGenie's
naming them all. What nothing accounts for (changes while TaskGenie was
down) is TaskGenie's.

Whoever commits holds the repository's writer lock, which the kernel lets go
of when its process dies. A git killed half-way (TaskGenie restarted) leaves
its own lock files, and refuses to work while they're there -- one project's
history stood still for nine days on an empty `index.lock`. With the writer
lock held nobody else's git is writing, so such a file is a dead one's: it's
removed. Commits that fail are said so: to the user (`on_trouble`) and in
what the agents' history tools answer.

A git repository in the workspace (an agent's `git init` or `git clone` in a
subfolder) is left out. Git would record it as a link to its commit, and from
then on run git *in* it to see whether it changed -- with its config, which
agents' code writes: a filter in there ran in TaskGenie's container. So one
never reaches `git add`, and one an earlier version recorded is taken out
before anything else looks. What the history leaves out (`left_out`: those,
what a `.gitignore` names, files that can't be read) is named in what the
history tools answer; the rest is committed.

(A music run rendered every stem with snippets: the
first worker to finish was committed as the author of 152 files others
wrote.)
"""

from __future__ import annotations

import asyncio
import contextlib
import errno
import fcntl
import hashlib
import logging
import os
import posixpath
import re
import shutil
import stat
import subprocess
import threading
import time
import uuid
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from taskgenie.config import CONFIG

if TYPE_CHECKING:
    from taskgenie.agent import Agent

logger = logging.getLogger(__name__)

# Not versioned: dependencies, caches, other repositories, TaskGenie's temps.
_EXCLUDE = """\
node_modules/
.git/
.hg/
.svn/
.venv/
venv/
__pycache__/
.mypy_cache/
.pytest_cache/
.ruff_cache/
.tox/
.next/
.gradle/
*.tg-tmp
*.tg-edit-tmp
"""
# (As a path's last part has them, folders without the slash.)
_EXCLUDED = re.compile(
    "|".join(re.escape(x.rstrip("/")).replace(r"\*", ".*") for x in _EXCLUDE.split())
)
# Over any `.gitattributes` in the workspace: files are kept byte for byte (a
# `text=auto` stored a CRLF file with LF, and that's what a restore put back)
# and shown as they are.
_ATTRIBUTES = "* -text -ident -filter -working-tree-encoding !diff\n"
# The longest one git command may take (the first commit of a big project
# hashes all of it).
_GIT_TIMEOUT = 900
# Most output a history or diff hands back (the framework spills more to a
# file, but a diff of a big generated file helps nobody).
_MAX_OUTPUT = 60_000
# A file's time against a run's span: this much either way (timestamps on a
# shared folder are coarse; the folder's clock is measured, see _clock_skew).
_SLACK = 2.0
# What one `git add` takes on: so many files and bytes, well inside
# _GIT_TIMEOUT (a first commit can be tens of GB of traces).
_ADD_FILES = 200
_ADD_BYTES = 1024 * 1024 * 1024
# New files a diff shows at most (each is read), and left-out ones it names.
_NEW_SHOWN = 200
_LEFT_OUT_SHOWN = 12
_REPOSITORY = "a git repository of its own"
_UNREADABLE = "can't be read"
# How often a running git's caller is asked whether it still waits.
_POLL_SECONDS = 0.1
# Spans of code kept while nothing can be committed.
_RUNS_KEPT = 5000
# Of a run's code, what's kept to tell which run wrote a file.
_CODE_KEPT = 200_000
# One commit at a time per repository, across sessions (two can share a
# project) and threads.
_LOCKS: dict[str, threading.Lock] = {}
_LOCKS_GUARD = threading.Lock()


@dataclass
class CodeRun:
    """An agent's code running (a snippet, a background job): what changes
    in the workspace meanwhile is its, unless another agent's ran too."""

    name: str
    agent_id: str
    task: str
    code: str
    start: float
    end: float | None = None

    def ended(self) -> None:
        if self.end is None:
            self.end = time.time()


def _first_line(text: Any) -> str:
    if not isinstance(text, str):
        return "work"
    return next((s.strip() for s in text.splitlines() if s.strip()), "work")[:200]


def git_dir_for(project_dir: Path) -> Path:
    """Where a project's history lives: TaskGenie's data dir."""
    tag = hashlib.sha256(str(project_dir).encode()).hexdigest()[:10]
    name = re.sub(r"[^A-Za-z0-9_-]+", "_", project_dir.name)[:40] or "project"
    return Path(CONFIG.data_dir) / "versions" / f"{name}-{tag}.git"


class WorkspaceVersions:
    """One project's history (see the module docstring)."""

    def __init__(self, work_tree: Path, git_dir: Path) -> None:
        self.work_tree = work_tree
        self.git_dir = git_dir
        with _LOCKS_GUARD:
            self._lock = _LOCKS.setdefault(str(git_dir), threading.Lock())
        # Runs whose end hasn't been committed yet: (author name, id, task,
        # the workspace files its tools wrote).
        self._pending: list[tuple[str, str, str, frozenset[str]]] = []
        self._pending_guard = threading.Lock()
        self._task: asyncio.Task[None] | None = None
        # Who changed what (see the module docstring): a tool's writes by
        # path -> (name, id, task, time); agents' code as spans.
        self._writes: dict[str, tuple[str, str, str, float]] = {}
        self._runs: list[CodeRun] = []
        self._who = threading.Lock()
        # When the last commit looked (a deletion has no time of its own).
        self._looked = time.time()
        # Commits failing: (since when, why), and who's told when that starts
        # and ends (on the session's loop).
        self.trouble: tuple[float, str] | None = None
        self.on_trouble: Callable[[str, bool], None] = lambda _text, _failing: None
        # What the last commit left out: path (a folder's ends in /) -> why.
        self.left_out: dict[str, str] = {}

    @classmethod
    def open(cls, work_tree: Path) -> WorkspaceVersions | None:
        """The history of `work_tree`, made if new (with a first commit of
        what's there); None without git or when it can't be made."""
        if not CONFIG.workspace_versions or shutil.which("git") is None:
            return None
        versions = cls(work_tree, git_dir_for(work_tree))
        try:
            versions._init()
        except (OSError, subprocess.SubprocessError, RuntimeError) as e:
            logger.warning("workspace history off for %s: %s", work_tree, e)
            return None
        return versions

    # -- git ---------------------------------------------------------------

    def git(self, *args: str, check: bool = True, **how: Any) -> str:
        """`_run`'s output as text; raises RuntimeError if git failed."""
        done = self._run(*args, **how)
        if check and done.returncode != 0:
            err = done.stderr.decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"git {args[0]} failed ({done.returncode}): {err[:500]}")
        return done.stdout.decode("utf-8", errors="replace")

    def _run(
        self,
        *args: str,
        timeout: float = _GIT_TIMEOUT,
        writing: bool = False,
        stopped: Callable[[], bool] = lambda: False,
    ) -> subprocess.CompletedProcess[bytes]:
        """Run git on this repository (in a thread: it blocks). Unless
        `writing` (with the writer lock), it takes no lock of its own: a
        `git diff` would write the index it refreshed. Raises `StoppedError`
        once `stopped()` (its caller's session paused: only for reads)."""
        from taskgenie.tools.wsindex import StoppedError

        home = self.git_dir / "home"
        home.mkdir(parents=True, exist_ok=True)
        env = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "HOME": str(home),
            "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_CONFIG_GLOBAL": os.devnull,
            "GIT_TERMINAL_PROMPT": "0",
            "GIT_OPTIONAL_LOCKS": "1" if writing else "0",
            # A path is that path: `pages/[id].tsx` isn't a pattern.
            "GIT_LITERAL_PATHSPECS": "1",
            "LC_ALL": "C",
        }
        cmd = [
            "git",
            f"--git-dir={self.git_dir}",
            f"--work-tree={self.work_tree}",
            # Nothing from the workspace runs: no hooks, no fsmonitor, no
            # pager or editor; and files as they are (no line-ending games).
            "-c", "core.hooksPath=/dev/null",
            "-c", "core.fsmonitor=false",
            "-c", "core.autocrlf=false",
            "-c", "core.pager=cat",
            "-c", "core.editor=true",
            "-c", "gc.auto=0",
            "-c", "user.name=TaskGenie",
            "-c", "user.email=taskgenie@localhost",
            *args,
        ]  # fmt: skip
        deadline = time.monotonic() + timeout
        with subprocess.Popen(
            cmd,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        ) as proc:
            while True:
                try:
                    out, err = proc.communicate(timeout=_POLL_SECONDS)
                    break
                except subprocess.TimeoutExpired:
                    late = time.monotonic() > deadline
                    if late or stopped():
                        proc.kill()
                        proc.communicate()
                        if late:
                            raise subprocess.TimeoutExpired(cmd, timeout) from None
                        raise StoppedError from None
        return subprocess.CompletedProcess(cmd, proc.returncode, out, err)

    def _head(self) -> str:
        """The last commit's id ("" before the first)."""
        return self.git("rev-parse", "--verify", "--quiet", "HEAD", check=False).strip()

    def _init(self) -> None:
        """Make the repository if it's new. (Its first commit is the
        committer's: hashing a big project takes a while.)"""
        if not (self.git_dir / "HEAD").exists():
            self.git_dir.parent.mkdir(parents=True, exist_ok=True)
            self.git("init", "--quiet")
        info = self.git_dir / "info"
        info.mkdir(exist_ok=True)
        # (An older version's repository gets them too.)
        for name, text in (("exclude", _EXCLUDE), ("attributes", _ATTRIBUTES)):
            file = info / name
            if not file.exists() or file.read_text(encoding="utf-8") != text:
                file.write_text(text, encoding="utf-8")

    def begin(self) -> None:
        """On the session's loop: commit the workspace as it is now (in the
        background), so the first run's changes show against it."""
        with self._pending_guard:
            self._pending.append(
                (
                    "TaskGenie",
                    "taskgenie",
                    "The workspace as the session (re)started",
                    frozenset(),
                )
            )
        self._kick()

    def commit_changes(self) -> None:
        """Commit what changed now, each file under who changed it (a
        restore keeps the file as it is first). (In a thread.)"""
        self._commit_batch([])

    @contextlib.contextmanager
    def _writer(self) -> Iterator[None]:
        """Be the one process writing to the repository (see the module
        docstring), with what a killed git left cleared away."""
        fd = os.open(
            self.git_dir / "taskgenie-writer",
            os.O_RDWR | os.O_CREAT | os.O_CLOEXEC,
            0o600,
        )
        try:
            deadline = time.monotonic() + _GIT_TIMEOUT
            while True:
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except OSError as e:
                    if e.errno not in (errno.EAGAIN, errno.EACCES):
                        raise
                    if time.monotonic() > deadline:
                        raise RuntimeError(
                            "another TaskGenie is writing to this history"
                        ) from None
                    time.sleep(0.2)
            for left in (
                *self.git_dir.glob("*.lock"),
                *(self.git_dir / "refs").rglob("*.lock"),
            ):
                with contextlib.suppress(FileNotFoundError):
                    age = time.time() - left.stat().st_mtime
                    left.unlink()
                    logger.warning(
                        "workspace history: removed %s, left %.0f s ago by a git "
                        "that was killed",
                        left,
                        age,
                    )
            yield
        finally:
            os.close(fd)  # (lets go of the lock)

    def _look(
        self, path: str = "", **how: Any
    ) -> tuple[list[tuple[str, str]], dict[str, str]]:
        """What differs from HEAD, as (git's two letters, path), and what's
        left out of the history: path -> why. (`--ignore-submodules`: never
        a git of its own started in a repository in the workspace.)"""
        done = self._run(
            "status", "--porcelain=v1", "-z", "--untracked-files=all",
            "--ignored=matching", "--ignore-submodules=all",
            *(("--", path) if path else ()), **how,
        )  # fmt: skip
        err = done.stderr.decode("utf-8", errors="replace").strip()
        if done.returncode != 0:
            raise RuntimeError(f"git status failed ({done.returncode}): {err[:500]}")
        # (The file system's own names: one that isn't UTF-8 was never found.)
        parts = os.fsdecode(done.stdout).split("\0")
        changed: list[tuple[str, str]] = []
        left: dict[str, str] = {
            folder: _UNREADABLE
            for folder in re.findall(r"could not open directory '(.+)':", err)
        }
        i = 0
        while i < len(parts):
            entry = parts[i]
            i += 1
            if len(entry) < 4:
                continue
            code, name = entry[:2], entry[3:]
            if code[0] in "RC":
                i += 1
            if code == "!!":
                if not _EXCLUDED.fullmatch(name.rstrip("/").rsplit("/", 1)[-1]):
                    left[name] = "named in a .gitignore"
            elif name.endswith("/"):
                left[name] = _REPOSITORY  # (all else is listed file by file)
            elif "D" not in code and not self._readable(name):
                left[name] = _UNREADABLE
            else:
                changed.append((code, name))
        return changed, left

    def _readable(self, path: str) -> bool:
        try:
            return os.access(self.work_tree / path, os.R_OK, follow_symlinks=False)
        except ValueError:
            return False

    def _status(self) -> list[tuple[str, bool]]:
        """Paths that differ from HEAD, each with whether it's gone."""
        self._unstage()
        # (First: with one of these in the index, the look itself would run
        # git in it.)
        links = [
            entry.split("\t", 1)[1]
            for entry in os.fsdecode(self._run("ls-files", "-s", "-z").stdout).split(
                "\0"
            )
            if entry.startswith("160000 ")
        ]
        if links:
            self._forget(links)
            self._commit(
                "TaskGenie",
                "taskgenie",
                "TaskGenie: git repositories in the workspace aren't part of its history",
            )
        changed, self.left_out = self._look(writing=True)
        return [(name, "D" in code) for code, name in changed]

    def _unstage(self) -> None:
        """Nothing staged: a commit cut off after its `add` left files there,
        and the next author's commit would take them along."""
        if self._head():
            if self._staged():
                self.git("reset", "--quiet", writing=True)
        elif self.git("ls-files", "-z"):
            self.git("read-tree", "--empty", writing=True)

    def _forget(self, paths: list[str]) -> None:
        """Take `paths` out of the index (no look at what's there now)."""
        for i in range(0, len(paths), _ADD_FILES):
            some = paths[i : i + _ADD_FILES]
            self.git("update-index", "--force-remove", "--", *some, writing=True)

    def not_kept(self, path: str = "", left_out: dict[str, str] | None = None) -> str:
        """What an answer about `path` ("": everything) has to say first of
        what the history leaves out there (as the last commit found it, or a
        look just now): "" if nothing."""
        from taskgenie.tools.work import _shown_name

        here = path + "/" if path else ""
        left = {
            name: why
            for name, why in sorted(
                (self.left_out if left_out is None else left_out).copy().items()
            )
            if name.startswith(here) or name == path or here.startswith(name)
        }
        if not left:
            return ""
        shown = [
            f"{_shown_name(name)} ({why})"
            for name, why in list(left.items())[:_LEFT_OUT_SHOWN]
        ]
        if len(left) > len(shown):
            shown.append(f"{len(left) - len(shown):,} more")
        return (
            f"[NOT IN THIS HISTORY: {', '.join(shown)}. Changes there aren't shown, "
            "and can't be restored.]\n"
        )

    def keeps(self, path: str) -> bool:
        """Whether the file at `path` got into the last commit."""
        return path not in self.left_out and bool(self.git("ls-files", "--", path))

    def _clock_skew(self) -> float:
        """The shared folder's clock less TaskGenie's: a file written there
        now, its time. (Docker Desktop's VM clock drifts from Windows' after
        a sleep.) 0 if it can't be measured."""
        from taskgenie.tools.work import _remove_safe, _safe_open

        probe = self.work_tree / f".tg-clock-{uuid.uuid4().hex[:8]}.tg-tmp"
        try:
            before = time.time()
            fd = _safe_open(
                probe, self.work_tree, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600
            )
            try:
                os.write(fd, b"t")
                stamp = os.fstat(fd).st_mtime
            finally:
                os.close(fd)
            after = time.time()
            _remove_safe(probe, self.work_tree)
        except OSError:
            return 0.0
        return stamp - (before + after) / 2

    def _author_of(
        self,
        path: str,
        gone: bool,
        writes: dict[str, tuple[str, str, str, float]],
        runs: list[CodeRun],
        claims: dict[str, tuple[str, str, str]],
        skew: float,
        now: float,
    ) -> tuple[str, ...]:
        """("agent", name, id, task), ("several", "A", "B" ...) or ("none",)."""
        when: float | None = None
        if not gone:
            try:
                st = os.lstat(self.work_tree / path)
                # (A move keeps the time it was written; its ctime is now.)
                when = max(st.st_mtime, st.st_ctime) - skew
            except OSError:
                gone = True
        wrote = writes.get(path)
        if when is None and wrote is not None:
            # Gone since a tool wrote it. No tool deletes: code that ran after
            # did (it was put down to the writer).
            runs = [r for r in runs if r.end is None or r.end > wrote[3]]
        elif wrote is not None and abs(wrote[3] - when) <= _SLACK:
            return ("agent", wrote[0], wrote[1], wrote[2])
        if when is None:  # gone: whoever's code ran since the last look
            lo, hi = self._looked - _SLACK, now
        else:
            lo = hi = when
        running = [
            r
            for r in runs
            if r.start - _SLACK <= hi
            and lo <= (r.end if r.end is not None else now) + _SLACK
        ]
        who = {r.agent_id: r for r in running}
        if len(who) > 1:
            name = path.rsplit("/", 1)[-1]
            naming = {r.agent_id: r for r in running if path in r.code}
            if not naming:
                naming = {r.agent_id: r for r in running if name in r.code}
            if len(naming) == 1:
                who = naming
        if len(who) == 1:
            r = next(iter(who.values()))
            return ("agent", r.name, r.agent_id, r.task)
        if len(who) > 1:
            return ("several", *sorted({r.name for r in who.values()}))
        if wrote is not None:  # a tool's copy that kept an old time
            return ("agent", wrote[0], wrote[1], wrote[2])
        claim = claims.get(path)
        if claim is not None:
            return ("agent", *claim)
        return ("none",)

    def _commit_batch(self, batch: list[tuple[str, str, str, frozenset[str]]]) -> None:
        """Commit what changed, each file under the agent that changed it
        (see the module docstring), one commit per author. (In a thread.)"""
        with self._lock, self._writer():
            now = time.time()
            changed = self._status()
            if not changed:
                self._looked = now
                return
            skew = self._clock_skew()
            with self._who:
                writes = dict(self._writes)
                runs = list(self._runs)
            # What a run that ended says its tools wrote (when nothing else
            # tells): the run's own task names its commit.
            claims: dict[str, tuple[str, str, str]] = {}
            tasks: dict[str, str] = {}
            for name, aid, first, files in batch:
                tasks[aid] = first
                for f in files:
                    claims.setdefault(f.rstrip("/"), (name, aid, first))
            groups: dict[tuple[str, ...], list[str]] = {}
            for path, gone in changed:
                key = self._author_of(path, gone, writes, runs, claims, skew, now)
                groups.setdefault(key, []).append(path)
            started = any(b[1] == "taskgenie" for b in batch)
            failed: RuntimeError | None = None
            gone_paths = {path for path, gone in changed if gone}
            for key in sorted(groups, key=lambda k: (k[0] != "agent", k)):
                paths = groups[key]
                if key[0] == "agent":
                    _, name, aid, task = key
                    author, email = name, aid
                    message = f"{name}: {tasks.get(aid, task)}"
                elif key[0] == "several":
                    names = key[1:]
                    author, email = "TaskGenie", "taskgenie"
                    message = (
                        f"TaskGenie: changed by code {', '.join(names)[:200]} ran at "
                        f"the same time ({len(paths)} files)\n\n"
                        + "\n".join(
                            f"Co-authored-by: {n} <agent@taskgenie>" for n in names
                        )
                    )
                else:
                    author, email = "TaskGenie", "taskgenie"
                    message = (
                        "TaskGenie: The workspace as the session (re)started"
                        if started
                        else "TaskGenie: changes no agent's run accounts for"
                    )
                try:
                    self._commit_paths(author, email, message, paths, gone_paths)
                except RuntimeError as e:  # (the others' files still get in)
                    failed = failed or e
                    self._unstage()
            if failed is not None:
                raise failed
            self._looked = now
            # What this commit accounted for isn't needed again.
            with self._who:
                for path, (_n, _i, _t, t) in list(self._writes.items()):
                    if t < now - 2 * _SLACK:
                        del self._writes[path]
                self._runs = [
                    r for r in self._runs if r.end is None or r.end >= now - 2 * _SLACK
                ]

    def _commit_paths(
        self, name: str, email: str, message: str, paths: list[str], gone: set[str]
    ) -> None:
        # (Not with `add`, which looks at what's in its place: a folder now, a
        # git repository included, or a link in the path, which it refuses.)
        dropped: list[str] = []
        chunk: list[str] = []
        size = 0
        for path in paths:
            try:
                st = None if path in gone else os.lstat(self.work_tree / path)
            except OSError:
                st = None
            if st is None or stat.S_ISDIR(st.st_mode):
                dropped.append(path)
                continue
            size += st.st_size
            chunk.append(path)
            if len(chunk) >= _ADD_FILES or size >= _ADD_BYTES:
                self._add(chunk)
                chunk, size = [], 0
        if chunk:
            self._add(chunk)
        self._forget(dropped)
        if self._staged():
            self._commit(name, email, message)

    def _commit(self, name: str, email: str, message: str) -> None:
        """Commit the index: what `git commit` does, without its look at every
        file of the work tree first (minutes per author on a big shared
        folder)."""
        # (A NUL in a task can't be an argument: every later commit failed.)
        name, message = (
            s.replace("\0", "").encode("utf-8", "replace").decode()
            for s in (name, message)
        )
        head = self._head()
        tree = self.git("write-tree", writing=True).strip()
        commit = self.git(
            "-c", f"user.name={name}",
            "-c", f"user.email={email}@taskgenie",
            "commit-tree", tree, *(("-p", head) if head else ()), "-m", message,
            writing=True,
        ).strip()  # fmt: skip
        self.git("update-ref", "HEAD", commit, writing=True)

    def _staged(self) -> bool:
        """Whether the index differs from HEAD (no look at the work tree)."""
        if not self._head():
            return bool(self.git("ls-files", "-z"))
        return bool(self.git("diff", "--cached", "--name-only", "-z", "--no-renames"))

    def _add(self, paths: list[str]) -> None:
        add = ("add", "--all", "--")
        try:
            self.git(*add, *paths, writing=True)
        except RuntimeError:
            # One of them can't be added (deleted since the look, or a name
            # git won't have, like `git~1`): the others can.
            failed: dict[str, RuntimeError] = {}
            for path in paths:
                try:
                    self.git(*add, path, writing=True)
                except RuntimeError as e:
                    if "did not match any files" not in str(e):
                        failed[path] = e
            if len(failed) == len(paths):
                self._try_writing()  # (none can: is it the disk?)
            for path, why in failed.items():
                self.left_out[path] = str(why).splitlines()[0][:160]

    def _try_writing(self) -> None:
        """Raise what git says if the repository takes nothing at all."""
        probe = self.git_dir / "taskgenie-probe"
        probe.write_bytes(os.urandom(16))
        self.git("hash-object", "-w", "--no-filters", "--", str(probe), writing=True)
        probe.unlink()

    # -- who changed what -------------------------------------------------------

    def note_write(self, agent: Any, path: str) -> None:
        """A tool of `agent`'s wrote `path` (workspace-relative) just now."""
        rel = posixpath.normpath(path.replace("\\", "/")).lstrip("/") if path else ""
        if not rel or rel == "." or rel.startswith(".."):
            return
        with self._who:
            self._writes[rel] = (
                agent.name,
                agent.id,
                _first_line(getattr(agent, "current_task", "")),
                time.time(),
            )

    def code_started(self, agent: Any, code: str) -> CodeRun:
        """`agent`'s code starts running (a snippet, a job): call `.ended()`
        on what this returns when it stops."""
        run = CodeRun(
            agent.name,
            agent.id,
            _first_line(getattr(agent, "current_task", "")),
            code[:_CODE_KEPT],
            time.time(),
        )
        with self._who:
            self._runs.append(run)
            del self._runs[:-_RUNS_KEPT]
        return run

    # -- the committer ---------------------------------------------------------

    def request(self, agent: Agent, task: str) -> None:
        """A run ended (on the session's loop): commit what it changed, soon."""
        with self._pending_guard:
            files = frozenset(
                f
                for f in getattr(agent, "_run_files", ())
                if f and f != "." and not f.startswith("..")
            )
            self._pending.append((agent.name, agent.id, _first_line(task), files))
        self._kick()

    def _kick(self) -> None:
        if self._task is None or self._task.done():
            self._task = asyncio.get_running_loop().create_task(
                self._drain(), name="workspace-history"
            )

    async def _drain(self) -> None:
        while True:
            with self._pending_guard:
                batch, self._pending = self._pending, []
            if not batch:
                return
            try:
                await asyncio.to_thread(self._commit_batch, batch)
            except Exception as e:  # noqa: BLE001 -- whatever it is, it's told
                logger.warning("workspace commit failed: %s", e)
                new = self.trouble is None
                self.trouble = (self.trouble or (time.time(), ""))[0], str(e)[:300]
                if new:
                    self.on_trouble(
                        "The workspace's history isn't being recorded: a commit "
                        f"failed ({str(e)[:300]}). It's tried again each time a "
                        "worker finishes.",
                        True,
                    )
            else:
                if self.trouble is not None:
                    self.on_trouble("The workspace's history is recorded again.", False)
                self.trouble = None

    def warning(self) -> str:
        """What an answer about the history has to say first: "" if nothing."""
        if self.trouble is None:
            return ""
        since = time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime(self.trouble[0]))
        return (
            f"[WARNING: commits have failed since {since}: changes after that are not "
            "in this history. The user has been told.]\n"
        )

    async def flush(self) -> None:
        """Wait for the commits asked for so far (a session ending)."""
        if self._task is not None and not self._task.done():
            await asyncio.shield(self._task)

    # -- what the tools read --------------------------------------------------

    def history(self, path: str = "", limit: int = 20, **how: Any) -> str:
        """The commits ("" if there's none), newest first."""
        if not self._head():
            return ""
        limit = max(1, min(int(limit or 20), 200))
        args = [
            "log", f"-n{limit}", "--date=format:%Y-%m-%d %H:%M",
            "--format=%h  %ad  %s", "--shortstat",
        ]  # fmt: skip
        if path:
            args += ["--follow", "--", path]
        out = self.git(*args, **how)
        lines = [line for line in out.splitlines() if line.strip()]
        return "\n".join(lines)[:_MAX_OUTPUT]

    def diff(
        self,
        path: str = "",
        since: str = "",
        until: str = "",
        stat: bool = False,
        **how: Any,
    ) -> str:
        refs = [_ref(ref) for ref in (since or "HEAD", until) if ref]
        if not self._head():
            return "Nothing is committed yet: everything in the workspace is new."
        note, new = "", []
        if not until:
            changed, left = self._look(path, **how)
            note = self.not_kept(path, left)
            new = [name for code, name in changed if code == "??"]
        try:
            out = self.git(
                "diff", "--no-color", "--no-ext-diff", "--no-textconv",
                "--ignore-submodules=all", *(("--stat",) if stat else ()),
                *refs, "--", *((path,) if path else ()), **how,
            )  # fmt: skip
        except RuntimeError as e:  # (a file it can't read, say: named in the note)
            raise RuntimeError(f"{e}\n{note}".rstrip()) from None
        out += self._new_files(new, stat, _MAX_OUTPUT - len(out), **how)
        if len(out) > _MAX_OUTPUT:
            out = (
                out[:_MAX_OUTPUT]
                + "\n[... cut off: narrow it with `path`, or `stat: true`]"
            )
        return note + (out or "No changes.")

    def _new_files(
        self,
        paths: Iterable[str],
        stat: bool,
        room: int,
        stopped: Callable[[], bool] = lambda: False,
    ) -> str:
        """Files not committed yet, as a diff has them once they are (git's
        shows only files it knows: a worker's new file was "No changes")."""
        from taskgenie.tools import work
        from taskgenie.tools.wsindex import StoppedError

        paths = list(paths)
        out: list[str] = []
        for n, path in enumerate(paths):
            if n >= _NEW_SHOWN or room <= 0:
                out.append(f"... and {len(paths) - n:,} more new files\n")
                break
            if stopped():
                raise StoppedError
            name = work._shown_name(path)
            lines: list[str] | None = None
            try:
                data, _st = work._read_bytes_safe(
                    self.work_tree / path, self.work_tree, work.READ_MAX_BYTES
                )
                what = f"{len(data):,} bytes, not text"
                if b"\0" not in data[:8192]:
                    lines = data.decode("utf-8").split("\n")
            except work._TooLargeError as e:
                what = f"too big to show: {e.strerror}"
            except OSError as e:
                what = work._not_read(e)
            except UnicodeDecodeError:
                pass
            ended = lines is None or lines[-1] == ""
            if lines is not None and ended:
                lines.pop()
            if stat:
                size = what if lines is None else f"{len(lines)} +"
                piece = f" {name} | {size} (new, not committed yet)\n"
            else:
                piece = f"diff --git a/{name} b/{name}\nnew file, not committed yet"
                if lines is None:
                    piece += f" ({what})\n"
                else:
                    piece += (
                        f"\n--- /dev/null\n+++ b/{name}\n@@ -0,0 +1,{len(lines)} @@\n"
                        + "".join(f"+{line}\n" for line in lines)
                        + ("" if ended else "\\ No newline at end of file\n")
                    )
            out.append(piece)
            room -= len(piece)
        return "".join(out)

    def show(self, commit: str, path: str) -> tuple[bytes, bool]:
        """A file as it was at `commit`, and whether it was executable.
        Raises ValueError, saying why, if there's no such file there."""
        commit = _ref(commit)
        at = self._run("ls-tree", "-z", commit, "--", path)
        if at.returncode != 0:
            raise ValueError(f"not a commit: {commit!r}")
        if not at.stdout:
            raise ValueError(f"{path} is not in that commit")
        mode, kind, blob = at.stdout.split(b"\t", 1)[0].decode().split()
        if kind == "tree":
            inside = self._run("ls-tree", "-r", "-z", "--name-only", commit, "--", path)
            names = inside.stdout.decode("utf-8", "replace").split("\0")[:-1]
            some = ", ".join(names[:20]) + (", ..." if len(names) > 20 else "")
            raise ValueError(
                f"{path} is a folder in that commit: restore its {len(names):,} "
                f"file(s) one at a time: {some}"
            )
        if kind != "blob" or mode == "120000":
            what = _REPOSITORY if kind == "commit" else "a link"
            raise ValueError(f"{path} was {what} in that commit, not a file")
        done = self._run("cat-file", "blob", blob, timeout=120)
        if done.returncode != 0:
            err = done.stderr.decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"git cat-file failed: {err[:300]}")
        return done.stdout, mode == "100755"


def _ref(ref: str) -> str:
    """A commit as an agent may name it (an id, HEAD~2): never an option."""
    ref = str(ref).strip()
    if not re.fullmatch(r"[A-Za-z0-9_.~^/-]{1,80}", ref) or ref.startswith("-"):
        raise ValueError(f"not a commit: {ref!r}")
    return ref
