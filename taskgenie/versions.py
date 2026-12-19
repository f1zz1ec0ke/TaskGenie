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
import subprocess
import threading
import time
import uuid
from collections.abc import Callable, Iterator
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
        self.on_trouble: Callable[[str, bool], None] | None = None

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

    def git(
        self,
        *args: str,
        check: bool = True,
        timeout: float = _GIT_TIMEOUT,
        writing: bool = False,
    ) -> str:
        """Run git on this repository (in a thread: it blocks). Unless
        `writing` (with the writer lock), it takes no lock of its own: a
        `git diff` would write the index it refreshed."""
        home = self.git_dir / "home"
        home.mkdir(parents=True, exist_ok=True)
        env = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "HOME": str(home),
            "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_CONFIG_GLOBAL": os.devnull,
            "GIT_TERMINAL_PROMPT": "0",
            "GIT_OPTIONAL_LOCKS": "1" if writing else "0",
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
        done = subprocess.run(
            cmd, env=env, capture_output=True, timeout=timeout, check=False
        )
        out = done.stdout.decode("utf-8", errors="replace")
        if check and done.returncode != 0:
            err = done.stderr.decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"git {args[0]} failed ({done.returncode}): {err[:500]}")
        return out

    def _init(self) -> None:
        """Make the repository if it's new. (Its first commit is the
        committer's: hashing a big project takes a while.)"""
        if (self.git_dir / "HEAD").exists():
            return
        self.git_dir.parent.mkdir(parents=True, exist_ok=True)
        self.git("init", "--quiet")
        (self.git_dir / "info").mkdir(exist_ok=True)
        (self.git_dir / "info" / "exclude").write_text(_EXCLUDE, encoding="utf-8")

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

    def _status(self) -> list[tuple[str, bool]]:
        """Paths that differ from HEAD, each with whether it's gone."""
        # (A commit cut off after its `add` left files staged: the next
        # author's commit would take them along.)
        if self.git("rev-parse", "--verify", "--quiet", "HEAD", check=False).strip():
            if self._staged():
                self.git("reset", "--quiet", writing=True)
        elif self.git("ls-files", "-z"):
            self.git("read-tree", "--empty", writing=True)
        out = self.git(
            "status", "--porcelain=v1", "-z", "--untracked-files=all", writing=True
        )
        parts = out.split("\0")
        changed: list[tuple[str, bool]] = []
        i = 0
        while i < len(parts):
            entry = parts[i]
            i += 1
            if len(entry) < 4:
                continue
            changed.append((entry[3:], "D" in entry[:2]))
            if entry[0] in "RC":
                i += 1
        return changed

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
        if wrote is not None and (when is None or abs(wrote[3] - when) <= _SLACK):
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
                self._commit_paths(author, email, message, paths)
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
        self, name: str, email: str, message: str, paths: list[str]
    ) -> None:
        chunk: list[str] = []
        size = 0
        for path in paths:
            chunk.append(path)
            with contextlib.suppress(OSError):
                size += os.lstat(self.work_tree / path).st_size
            if len(chunk) >= _ADD_FILES or size >= _ADD_BYTES:
                self._add(chunk)
                chunk, size = [], 0
        if chunk:
            self._add(chunk)
        if not self._staged():
            return
        # What `git commit` does, without its look at every file of the work
        # tree first (minutes per author on a big shared folder).
        head = self.git("rev-parse", "--verify", "--quiet", "HEAD", check=False).strip()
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
        if not self.git(
            "rev-parse", "--verify", "--quiet", "HEAD", check=False
        ).strip():
            return bool(self.git("ls-files", "-z"))
        return bool(self.git("diff", "--cached", "--name-only", "-z", "--no-renames"))

    def _add(self, paths: list[str]) -> None:
        add = ("--literal-pathspecs", "add", "--all", "--")
        try:
            self.git(*add, *paths, writing=True)
        except RuntimeError as e:
            if "did not match any files" not in str(e):
                raise
            for path in paths:  # (one was deleted since the look: not the rest)
                self.git(*add, path, check=False, writing=True)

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
        first = next((s.strip() for s in task.splitlines() if s.strip()), "work")
        with self._pending_guard:
            files = frozenset(
                f
                for f in getattr(agent, "_run_files", ())
                if f and f != "." and not f.startswith("..")
            )
            self._pending.append((agent.name, agent.id, first[:200], files))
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
            except (OSError, subprocess.SubprocessError, RuntimeError) as e:
                logger.warning("workspace commit failed: %s", e)
                new = self.trouble is None
                self.trouble = (self.trouble or (time.time(), ""))[0], str(e)[:300]
                if new and self.on_trouble is not None:
                    self.on_trouble(
                        "The workspace's history isn't being recorded: a commit "
                        f"failed ({str(e)[:300]}). It's tried again each time a "
                        "worker finishes.",
                        True,
                    )
            else:
                if self.trouble is not None and self.on_trouble is not None:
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

    def history(self, path: str = "", limit: int = 20) -> str:
        limit = max(1, min(int(limit or 20), 200))
        args = [
            "log", f"-n{limit}", "--date=format:%Y-%m-%d %H:%M",
            "--format=%h  %ad  %an: %s", "--shortstat",
        ]  # fmt: skip
        if path:
            args += ["--follow", "--", path]
        out = self.git(*args)
        lines = [line for line in out.splitlines() if line.strip()]
        return "\n".join(lines)[:_MAX_OUTPUT]

    def diff(
        self, path: str = "", since: str = "", until: str = "", stat: bool = False
    ) -> str:
        args = ["diff", "--no-color", "--no-ext-diff", "--no-textconv"]
        if stat:
            args.append("--stat")
        for ref in (since, until):
            if ref:
                args.append(_ref(ref))
        if not since:
            args.append("HEAD")
        if path:
            args += ["--", path]
        out = self.git(*args)
        if len(out) > _MAX_OUTPUT:
            out = (
                out[:_MAX_OUTPUT]
                + "\n[... cut off: narrow it with `path`, or `stat: true`]"
            )
        return out

    def show(self, commit: str, path: str) -> bytes:
        """A file as it was at `commit` (raises RuntimeError if it wasn't there)."""
        with self._lock:
            done = subprocess.run(
                ["git", f"--git-dir={self.git_dir}", "show", f"{_ref(commit)}:{path}"],
                env={"PATH": os.environ.get("PATH", ""), "GIT_CONFIG_NOSYSTEM": "1",
                     "GIT_CONFIG_GLOBAL": os.devnull, "HOME": str(self.git_dir / "home")},
                capture_output=True, timeout=120, check=False,
            )  # fmt: skip
        if done.returncode != 0:
            raise RuntimeError(
                done.stderr.decode("utf-8", errors="replace").strip()[:300]
            )
        return done.stdout


def _ref(ref: str) -> str:
    """A commit as an agent may name it (an id, HEAD~2): never an option."""
    ref = str(ref).strip()
    if not re.fullmatch(r"[A-Za-z0-9_.~^/-]{1,80}", ref) or ref.startswith("-"):
        raise ValueError(f"not a commit: {ref!r}")
    return ref
