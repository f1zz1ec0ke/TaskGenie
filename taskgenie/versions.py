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
them in the background, one at a time. Runs that end while one is going are
handled together, but each worker's own files (the workspace files its tools
wrote) are committed under its name; what no one claims (a snippet's output)
is one more commit.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import os
import re
import shutil
import subprocess
import threading
from pathlib import Path
from typing import TYPE_CHECKING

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
# One commit at a time per repository, across sessions (two can share a
# project) and threads.
_LOCKS: dict[str, threading.Lock] = {}
_LOCKS_GUARD = threading.Lock()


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

    def git(self, *args: str, check: bool = True, timeout: float = _GIT_TIMEOUT) -> str:
        """Run git on this repository (in a thread: it blocks)."""
        home = self.git_dir / "home"
        home.mkdir(parents=True, exist_ok=True)
        env = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "HOME": str(home),
            "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_CONFIG_GLOBAL": os.devnull,
            "GIT_TERMINAL_PROMPT": "0",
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

    def _commit_now(
        self,
        name: str,
        email: str,
        message: str,
        files: frozenset[str] | None = None,
    ) -> str | None:
        """Commit what changed (only under `files`, if given); the new
        commit's id, or None if nothing did. (In a thread.)"""
        with self._lock:
            return self._commit_locked(name, email, message, files)

    def _changed(self) -> list[str]:
        """Paths that differ from HEAD (untracked ones too)."""
        out = self.git("status", "--porcelain=v1", "-z", "--untracked-files=all")
        parts = out.split("\0")
        paths: list[str] = []
        i = 0
        while i < len(parts):
            entry = parts[i]
            i += 1
            if len(entry) < 4:
                continue
            paths.append(entry[3:])
            if entry[0] in "RC":  # (a staged rename: the old name follows)
                i += 1
        return paths

    def _commit_locked(
        self,
        name: str,
        email: str,
        message: str,
        files: frozenset[str] | None,
    ) -> str | None:
        if files is None:
            self.git("add", "--all", "--", ".")
        else:
            wanted = [
                c
                for c in self._changed()
                if any(c == f or c.startswith(f.rstrip("/") + "/") for f in files)
            ]
            if not wanted:
                return None
            for i in range(0, len(wanted), 200):
                self.git(
                    "--literal-pathspecs", "add", "--all", "--", *wanted[i : i + 200]
                )
        if not self.git("status", "--porcelain", "--untracked-files=no").strip():
            return None
        self.git(
            "-c", f"user.name={name}",
            "-c", f"user.email={email}@taskgenie",
            "commit", "--quiet", "--no-verify", "-m", message,
        )  # fmt: skip
        return self.git("rev-parse", "--short=10", "HEAD").strip()

    def _commit_batch(self, batch: list[tuple[str, str, str, frozenset[str]]]) -> None:
        """Runs that ended together: each one's files under its name, then
        whatever is left (changes no one's tools wrote) in one more commit.
        (In a thread.)"""
        with self._lock:
            for name, aid, first, files in batch:
                if files:
                    self._commit_locked(name, aid, f"{name}: {first}", files)
            if len(batch) == 1:
                name, aid, first, _ = batch[0]
                message = f"{name}: {first}"
                author, email = name, aid
            else:
                names = sorted({b[0] for b in batch})
                author, email = "TaskGenie", "taskgenie"
                message = (
                    f"{len(batch)} runs ended: {', '.join(names)[:200]}\n\n"
                    + "\n".join(f"- {b[0]}: {b[2]}" for b in batch)
                )
            self._commit_locked(author, email, message, None)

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
