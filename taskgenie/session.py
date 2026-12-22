"""Persistence: snapshot a TaskGenie run to disk and resume it later.

Saved when a CEO turn starts and ends, and every TASKGENIE_AUTOSAVE_SECONDS in
between: agents mid-turn load back as 'interrupted', their open tool calls
sealed. State is JSON for readability.

Each agent is saved under `agents/` as two files: a small head (everything
but its history) and a journal of its messages (`.jsonl`, one per line). A
save touches only agents that changed since the last one (`snapshot_agents`
takes their fingerprints), and for those it appends the messages added
since -- so a save costs what changed, not the size of the histories (with
hundreds of agents and 1M-token windows, rewriting whole histories would be
hundreds of MB per save). A history that was replaced (a compaction) or
edited (replies sealed in on resume) starts a new journal.

`state.json` is the commit point: it holds the session record and an index
of the agents with, for each journal, how many messages and bytes of it are
committed. A crash mid-save leaves at most an uncommitted tail on a journal,
which loading ignores and the next save cuts off. Older sessions -- format 1
(agents inside state.json) and format 2 (each agent one whole file) -- still
load, and convert as their agents next change.

Two on-disk locations per session:
  - `.taskgenie/sessions/<id>/`  — internal: state.json, agents/, events.jsonl,
                                    view.json, scratch
  - `./TaskGenie/<project>/`     — USER-FACING: the workspace deliverables
                                    (game.py, README.md, etc.) plus a copy of
                                    the CEO's report. This is what the user
                                    opens after the run.
"""

from __future__ import annotations

import asyncio
import datetime as _dt
import fcntl
import functools
import hashlib
import json
import logging
import os
import re
import secrets
import shutil
import stat
import tempfile
import threading
import time
import unicodedata
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

from taskgenie.config import CONFIG
from taskgenie.context import whole_values
from taskgenie.tools.registry import REGISTRY
from taskgenie.versions import git_dir_for

logger = logging.getLogger(__name__)

STATE_FILE = "state.json"
EVENTS_FILE = "events.jsonl"
AGENTS_DIR = "agents"
VIEW_FILE = "view.json"
LOCK_FILE = "session.lock"
STATE_FORMAT = 3
JOURNAL_SUFFIX = ".jsonl"
PROJECTS_ROOT_ENV = "TASKGENIE_PROJECTS_DIR"
DEFAULT_PROJECTS_ROOT = "TaskGenie"


def make_session_id(task: str) -> str:
    """`<date>-<a few words of the task>-<random>`, ASCII only (accents
    dropped: "Größe" -> "groe"): it ends up in URLs, paths and terminals."""
    date = _dt.date.today().isoformat()
    ascii_task = (
        unicodedata.normalize("NFKD", task).encode("ascii", "ignore").decode("ascii")
    )
    words = re.findall(r"[a-z0-9]+", ascii_task.lower())[:6]
    slug = "-".join(words)[:40] or "session"
    suffix = secrets.token_hex(4)
    return f"{date}-{slug}-{suffix}"


# A session's name: long enough to say what it's about, one line in a header.
NAME_CHARS = 80


def clean_name(text: str) -> str:
    """A session's name as it's kept: one line, without control characters
    or the quotes and `#` a model puts around a title, at most NAME_CHARS.
    ValueError if nothing is left."""
    text = _printable(text).strip(' "`*\u201c\u201d').lstrip("# ")
    if not text:
        raise ValueError("a session's name can't be empty")
    return _clip_words(text, NAME_CHARS)


def _name_from_task(task: str) -> str:
    """What a session is called until someone names it: how its task starts."""
    lines = map(_printable, task.splitlines())
    first = next((line for line in lines if line.strip("#*-=_` ")), "")
    return _clip_words(first.lstrip("# "), 60)


def _printable(line: str) -> str:
    return " ".join("".join(c if c.isprintable() else " " for c in line).split())


def _clip_words(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    cut = text[: limit - 1]
    head, space, _ = cut.rpartition(" ")
    return (head if space and len(head) > limit // 2 else cut).rstrip(
        " ,.;:-"
    ) + "\u2026"


def _project_slug(task: str) -> str:
    """A short, friendly directory name derived from the task."""
    words = re.findall(r"\w+", task.lower())[:4]
    slug = "-".join(words)[:30]
    return slug or "project"


def _check_project_name(name: str) -> str:
    """A project is one folder under the projects root. The name can come
    from a browser, so refuse anything that would point somewhere else
    (separators, '..', a drive, control characters)."""
    name = name.strip()
    if (
        not name
        # Only dots ("...") or a trailing dot or space: Windows strips those,
        # so "..." would be the projects folder itself.
        or not name.strip(".")
        or name.endswith((".", " "))
        or any(c in name for c in ("/", "\\", ":", "<", ">", '"', "|", "?", "*"))
        or any(ord(c) < 32 for c in name)
        or _is_windows_device(name)
    ):
        raise ValueError(
            "The project must be a plain folder name (no slashes, drive, "
            f"'..' or a name Windows reserves): {name!r}"
        )
    return name


def _is_windows_device(name: str) -> bool:
    """CON, NUL, COM1... (with or without an extension) are devices on
    Windows, not folders."""
    stem = name.split(".", 1)[0].rstrip(" ").lower()
    return stem in {"con", "prn", "aux", "nul"} or bool(
        re.fullmatch(r"(com|lpt)[0-9¹²³]", stem)
    )


def _projects_root() -> Path:
    root = Path(os.environ.get(PROJECTS_ROOT_ENV, DEFAULT_PROJECTS_ROOT)).resolve()
    # On case-insensitive filesystems (Windows, macOS) running from the repo
    # root makes ./TaskGenie *the package directory* (./taskgenie), and
    # deliverables would land among the source files. Use a sibling instead.
    package_dir = Path(__file__).resolve().parent
    try:
        collides = root.exists() and os.path.samefile(root, package_dir)
    except OSError:
        collides = False
    if collides:
        root = root.parent / f"{DEFAULT_PROJECTS_ROOT}-projects"
    return root


def _unique_project_dir(name: str) -> Path:
    """Pick a project dir under the projects root, suffixing on collision."""
    root = _projects_root()
    base = root / name
    if not base.exists():
        return base
    for i in range(2, 1000):
        candidate = root / f"{name}-{i}"
        if not candidate.exists():
            return candidate
    raise RuntimeError(f"Too many existing {name}* projects in {root}")


@dataclass
class _Journal:
    """An agent's history as committed by the last save."""

    name: str  # file under agents/
    count: int  # messages committed
    nbytes: int  # bytes committed (the file may be longer: a failed save's tail)
    history: list[Any] | None  # the in-memory list those messages are in
    last: Any  # its last committed message (the object), to spot an insert


@dataclass
class _JournalOp:
    """Messages to add to an agent's journal, serialized at prepare time."""

    aid: str
    name: str
    new_file: bool
    base_count: int  # messages the file already has (0 for a new file)
    base_bytes: int
    lines: list[bytes]  # one per message, from base_count on
    history: list[Any]
    last: Any


@dataclass
class _PreparedSave:
    """A save serialized at one moment, ready to be written anywhere."""

    generation: int
    heads: list[tuple[str, str, str]]  # (agents/ file name, json, agent id)
    head_digests: dict[str, str]  # agent id -> digest of its head json
    journals: list[_JournalOp]
    index: dict[
        str, dict[str, Any]
    ]  # the agent index (journal sizes filled in on write)
    fingerprints: dict[str, Any]  # agent id -> fingerprint, for agents written
    state: str  # state.json without its agent index


@dataclass
class HistoryEntry:
    kind: str  # "task" | "blocker" | "unblock" | "done" | "standby" | "abandoned" ...
    ts: str = field(
        default_factory=lambda: _dt.datetime.now().isoformat(timespec="seconds")
    )
    text: str = ""
    payload: dict[str, Any] = field(default_factory=dict)


@dataclass
class SessionData:
    session_id: str
    task: str
    started_at: str
    last_saved_at: str
    status: str  # "running" | "blocked" | "asking" | "done" | "abandoned" | "error"
    ceo_id: str | None
    project_dir: str = ""  # absolute path to ./TaskGenie/<project>/
    # In memory: every agent's saved state. On disk (format 2) these live in
    # agents/<file>, and state.json carries `agent_index` instead.
    agents: dict[str, dict[str, Any]] = field(default_factory=dict)
    history: list[dict[str, Any]] = field(default_factory=list)
    tool_signature: dict[str, dict[str, str]] = field(default_factory=dict)
    # agent id -> {file, name, role_type, status, parent_id, tokens}
    agent_index: dict[str, dict[str, Any]] = field(default_factory=dict)
    state_format: int = 1
    # Bumped by every save; names the agent files that save wrote.
    save_generation: int = 0
    # The CEO's message for the turn in progress (None between turns):
    # saved before the turn starts, so a crash during it can't lose what
    # the user asked for (see runner.plan_resume).
    pending_turn: str | None = None
    # The CEO's message count when the pending turn began (its message
    # is appended there).
    pending_turn_at: int | None = None
    # The CEO's compaction count when it began: a compaction during the
    # turn moves its message.
    pending_turn_compactions: int = 0
    # While the session is paused: where each running agent was (by id:
    # "active" between turns or "waiting" in a wait, its task, its history's
    # length, the handle it runs under, results it hasn't read). A resume
    # puts them back there (runner.reattach_paused_runs); None otherwise.
    paused_runs: dict[str, dict[str, Any]] | None = None
    # sha256 of the README.md TaskGenie last wrote into the project: the
    # next report replaces it only while it's unchanged (a README a worker
    # wrote is a deliverable).
    readme_digest: str | None = None
    # Who narrates this session's story (voice ids; two for a duo).
    narrator_voices: list[str] | None = None
    # Whether the narrator talks in this session (the Story tab's switch);
    # None: never switched, TASKGENIE_NARRATOR says.
    narrator_on: bool | None = None
    # Tokens spent by agents /reset dropped from the org: still the
    # session's, for TASKGENIE_MAX_SESSION_TOKENS.
    retired_tokens: int = 0
    # The session's name and who gave it ("ceo" on its first run, "user": a
    # name of the user's is never changed by the CEO). Empty: not named yet
    # (Session.name says how its task starts).
    name: str = ""
    named_by: str = ""

    def add_history(self, entry: HistoryEntry) -> None:
        self.history.append(asdict(entry))


_LOAD_ATTEMPTS = 4


class _AgentUnreadable(ValueError):
    """An agent named by state.json couldn't be read (load retries)."""


class Session:
    """One TaskGenie session on disk. Owns the state.json + scratch dirs + event log."""

    def __init__(self, data: SessionData) -> None:
        self.data = data
        # Populated by load() when state.json carries fields this version
        # doesn't know about; surfaced for diagnostics.
        self._unknown_fields_on_load: list[str] = []
        # Fingerprints of the agents as last written to agents/, and of the
        # pending snapshot (None: rewrite every agent on the next save).
        self._saved_fingerprints: dict[str, Any] = {}
        self._fingerprints: dict[str, Any] | None = None
        self._save_lock = asyncio.Lock()
        self._write_lock = threading.Lock()
        self._written_generation = 0
        # False for a session loaded without its agent files: saving it
        # would write an empty agent index.
        self._agents_loaded = True
        self._lock_fd: int | None = None
        # Per agent: its journal as committed, and the digest of its head
        # as last written (a head is rewritten only when it changed).
        self._journals: dict[str, _Journal] = {}
        self._head_digests: dict[str, str] = {}

    @property
    def name(self) -> str:
        """What the session is called: the name it was given, or how its
        task starts."""
        return self.data.name or _name_from_task(self.data.task)

    @property
    def session_id(self) -> str:
        return self.data.session_id

    @property
    def root_dir(self) -> Path:
        return CONFIG.sessions_dir / self.session_id

    @property
    def state_path(self) -> Path:
        return self.root_dir / STATE_FILE

    @property
    def events_path(self) -> Path:
        return self.root_dir / EVENTS_FILE

    @property
    def agents_dir(self) -> Path:
        return self.root_dir / AGENTS_DIR

    @property
    def view_path(self) -> Path:
        return self.root_dir / VIEW_FILE

    @property
    def work_dir(self) -> Path:
        """What the session's agents' code shares with it (the runner mounts
        the work folder): their scratch folders and the session's home."""
        return CONFIG.work_dir / self.session_id

    @property
    def scratch_root(self) -> Path:
        return self.work_dir / "scratch"

    def move_work_dirs(self) -> None:
        """An older session kept its scratch folders and home among its own
        files, where the runner can't reach them: move them to the work
        folder. Blocking (in a thread when a session is running)."""
        for name in ("scratch", "home"):
            old = self.root_dir / name
            if old.is_dir() and not old.is_symlink():
                _move_tree(old, self.work_dir / name)

    @property
    def project_dir(self) -> Path:
        """The user-facing project directory under ./TaskGenie/<project>/.
        Workers write deliverable artifacts here; the CEO's report is
        copied alongside as README.md so the user can `cd` here and see
        everything together."""
        if self.data.project_dir:
            return Path(self.data.project_dir)
        # Backward-compat for sessions saved before project_dir existed:
        # fall back to the old session/workspace/ location.
        return self.root_dir / "workspace"

    # Alias retained so older callers (and tools that referenced
    # session.workspace_dir) still resolve to the right path.
    @property
    def workspace_dir(self) -> Path:
        return self.project_dir

    @classmethod
    def create(cls, task: str, project: str | None = None) -> Session:
        """Create a new session with a unique ID derived from the task text."""
        session_id = make_session_id(task)
        now = _dt.datetime.now().isoformat(timespec="seconds")
        slug = _check_project_name(project) if project else _project_slug(task)
        project_path = _unique_project_dir(slug)
        data = SessionData(
            session_id=session_id,
            task=task,
            started_at=now,
            last_saved_at=now,
            status="running",
            ceo_id=None,
            project_dir=str(project_path),
        )
        data.add_history(HistoryEntry(kind="task", text=task))
        session = cls(data)
        CONFIG.sessions_dir.mkdir(parents=True, exist_ok=True)
        # A new directory, never an existing one: two sessions with one id
        # would share state.json and events.jsonl.
        for _ in range(20):
            try:
                session.root_dir.mkdir()
                break
            except FileExistsError:
                data.session_id = make_session_id(task)
        else:
            raise RuntimeError("couldn't pick an unused session id")
        session.scratch_root.mkdir(parents=True, exist_ok=True)
        # (An earlier project of this name, its folder deleted since: its
        # files aren't this one's past.)
        drop_history(project_path)
        project_path.mkdir(parents=True, exist_ok=True)
        return session

    @classmethod
    def load(cls, session_id: str, *, agents: bool = True) -> Session:
        """Load a session from disk. Raises FileNotFoundError or ValueError on
        bad state. `agents=False` skips reading the agent files (listing,
        the web UI's file / stats views): `data.agents` stays empty, and
        `load_agent` reads one when needed.

        Another process (or this one's save thread) may be saving it: an
        agent file that vanished between reading state.json and opening it
        means a newer save landed, so state.json is read again."""
        for attempt in range(_LOAD_ATTEMPTS):
            try:
                return cls._load_once(session_id, agents=agents)
            except _AgentUnreadable:
                if attempt == _LOAD_ATTEMPTS - 1:
                    raise
                time.sleep(0.05 * (attempt + 1))
        raise AssertionError("unreachable")

    @classmethod
    def _load_once(cls, session_id: str, *, agents: bool) -> Session:
        path = CONFIG.sessions_dir / session_id / STATE_FILE
        if not path.exists():
            raise FileNotFoundError(f"no session: {session_id}")
        try:
            raw = json.loads(_read_text(path))
        except json.JSONDecodeError as e:
            raise ValueError(
                f"Session {session_id} has a corrupt state.json: {e}"
            ) from e
        if not isinstance(raw, dict):
            raise ValueError(f"Session {session_id} state.json is not a JSON object")  # noqa: TRY004 -- callers catch ValueError for every corrupt-state case
        # Filter to fields the dataclass actually knows about so a state.json
        # written by a newer version (with extra fields) still loads on an
        # older binary. Missing fields fall back to dataclass defaults.
        known_fields = {f.name for f in fields(SessionData)}
        unknown = sorted(set(raw) - known_fields)
        filtered = {k: v for k, v in raw.items() if k in known_fields}
        try:
            data = SessionData(**filtered)
        except TypeError as e:
            raise ValueError(
                f"Session {session_id} state.json is missing required fields: {e}"
            ) from e
        if data.session_id != session_id:
            # The folder is the session (a copy, a rename): its saves go
            # there -- under the id inside, they went to the original's
            # folder, past the copy's lock, and two processes wrote it.
            logger.warning(
                f"session folder {session_id} says it's {data.session_id!r}: "
                "it's taken as the folder's"
            )
            data.session_id = session_id
        session = cls(data)
        if unknown:
            session._unknown_fields_on_load = unknown
        session._written_generation = data.save_generation
        if data.state_format >= 2:
            data.agents = {}
            session._agents_loaded = agents
            if agents:
                for aid, entry in data.agent_index.items():
                    loaded = session.load_agent(aid)
                    if loaded is None:
                        # Resuming without it would drop it for good (the
                        # next save forgets it): refuse instead.
                        raise _AgentUnreadable(
                            f"Session {session_id}: agent {aid} can't be read "
                            f"from {AGENTS_DIR}/"
                        )
                    data.agents[aid] = loaded
                    if entry.get("journal"):
                        history = loaded.get("messages") or []
                        session._journals[aid] = _Journal(
                            name=entry["journal"],
                            count=len(history),
                            nbytes=int(entry.get("journal_bytes", 0)),
                            history=history,
                            last=history[-1] if history else None,
                        )
        logger.info(
            f"Session {session.session_id} loaded ({len(data.agent_index or data.agents)} agents)"
        )
        return session

    def load_agent(
        self, agent_id: str, *, history: bool = True
    ) -> dict[str, Any] | None:
        """One agent's saved state, or None if there's no such agent (or its
        file is unreadable -- logged). `history=False` skips reading its
        messages (format 3 keeps them apart: a journal of up to MBs)."""
        if self.data.state_format < 2 or agent_id in self.data.agents:
            return self.data.agents.get(agent_id)
        entry = self.data.agent_index.get(agent_id)
        if entry is None:
            return None
        try:
            return self._read_agent(entry, history=history)
        except (OSError, ValueError):
            logger.warning(
                f"Session {self.session_id}: can't read agent {agent_id}", exc_info=True
            )
            return None

    def _read_agent(
        self, entry: dict[str, Any], *, history: bool = True
    ) -> dict[str, Any]:
        """An agent's saved state from its index entry: the head, plus the
        committed part of its journal (format 3), or one whole file
        (format 2). Raises OSError / ValueError if it can't be read."""
        loaded = json.loads(_read_text(self.agents_dir / entry.get("file", "")))
        if not isinstance(loaded, dict):
            raise ValueError(f"{entry.get('file')} is not a JSON object")  # noqa: TRY004 -- one error type for every unreadable agent
        journal = entry.get("journal")
        if journal and history:
            loaded["messages"] = read_journal(
                self.agents_dir / journal,
                int(entry.get("messages", 0)),
                int(entry.get("journal_bytes", 0)),
            )
        return loaded

    @classmethod
    def list_all(cls) -> list[dict[str, Any]]:
        root = CONFIG.sessions_dir
        if not root.exists():
            return []
        rows: list[dict[str, Any]] = []
        for sub in root.iterdir():
            state = sub / STATE_FILE
            if not state.exists():
                continue
            try:
                d = json.loads(_read_text(state))
            except (ValueError, OSError):  # (not JSON, not UTF-8, unreadable)
                continue
            if not isinstance(d, dict):
                continue  # one malformed state.json hid every session
            # Format 2 keeps a summary per agent in the index; format 1 has
            # the agents themselves.
            agents_dict = d.get("agent_index") or d.get("agents") or {}
            if not isinstance(agents_dict, dict):
                agents_dict = {}
            total_prompt_tokens = 0
            total_completion_tokens = 0
            for agent_data in agents_dict.values():
                if isinstance(agent_data, dict):
                    total_prompt_tokens += _count(agent_data.get("prompt_tokens"))
                    total_completion_tokens += _count(
                        agent_data.get("completion_tokens")
                    )
            rows.append(
                {
                    "session_id": sub.name,  # (the folder: see _load_once)
                    "name": str(d.get("name") or "")
                    or _name_from_task(str(d.get("task") or "")),
                    "task": d.get("task", ""),
                    "started_at": d.get("started_at", ""),
                    "last_saved_at": d.get("last_saved_at", ""),
                    "status": _shown_status(
                        sub, d.get("status", "?"), bool(d.get("paused_runs"))
                    ),
                    "agent_count": len(agents_dict),
                    "prompt_tokens": total_prompt_tokens,
                    "completion_tokens": total_completion_tokens,
                    "total_tokens": total_prompt_tokens + total_completion_tokens,
                }
            )
        rows.sort(key=lambda r: r["last_saved_at"], reverse=True)
        return rows

    @staticmethod
    def rename_saved(session_id: str, name: str) -> str:
        """Give a session that isn't running the user's name for it; returns
        the name as kept. RuntimeError if a process is running it (that one
        has its state), FileNotFoundError / ValueError if it can't be read."""
        name = clean_name(name)
        root = CONFIG.sessions_dir / session_id
        path = root / STATE_FILE
        if root.resolve().parent != CONFIG.sessions_dir.resolve() or not path.is_file():
            raise FileNotFoundError(f"no session {session_id!r}")
        fd = _take_run_lock(root, make=False)
        try:
            state = json.loads(_read_text(path))
            if not isinstance(state, dict):
                bad = f"Session {session_id} state.json is not a JSON object"
                raise ValueError(bad)  # noqa: TRY004 -- callers catch ValueError for every corrupt-state case
            state.update(name=name, named_by="user")
            _atomic_write_text(path, json.dumps(state, indent=2, default=str))
        finally:
            _drop_run_lock(fd)
        return name

    def save(self) -> None:
        """Write the agents that changed since the last save, then state.json
        (with the agent index). Changed agents go to new files (named after
        this save's generation), so state.json -- replaced last -- is the
        commit point: a crash mid-save leaves the previous save whole.
        Files no longer referenced are removed afterwards."""
        self._write(self._prepare())

    async def save_async(self, stage: Callable[[], None] | None = None) -> None:
        """`save`, with the disk writes (one fsync per changed agent: with
        hundreds of agents, seconds) in a thread. What's written is
        serialized here first, so it's this moment's state even if agents
        keep working while it's written. Cancelling waits for the write in
        flight to finish before re-raising: a half-cancelled save must not
        overlap the next one."""
        async with self._save_lock:
            # `stage` (copying the agents' state in) runs here too, not before
            # the lock: staged while an earlier save was still writing, a
            # worker's completion could land in its journal with its head
            # and its parent's pending results from before it.
            if stage is not None:
                stage()
            # Prepared once the previous save is written: what's appended to
            # a journal follows on from what that one committed.
            prepared = self._prepare()
            write = asyncio.ensure_future(asyncio.to_thread(self._write, prepared))
            cancelled = False
            while not write.done():
                try:
                    await asyncio.shield(write)
                except asyncio.CancelledError:
                    cancelled = True
                except Exception:  # noqa: BLE001 -- surfaced by write.result() below
                    break
            if cancelled:
                if not write.cancelled() and write.exception() is not None:
                    logger.warning(
                        "save of %s failed", self.session_id, exc_info=write.exception()
                    )
                raise asyncio.CancelledError
            write.result()

    def _prepare(self) -> _PreparedSave:
        if not self._agents_loaded:
            raise RuntimeError(
                f"session {self.session_id} was loaded without its agents; "
                "saving it would drop them"
            )
        logger.debug(f"Saving session {self.session_id}")
        self.data.save_generation += 1
        generation = self.data.save_generation
        self.data.last_saved_at = _dt.datetime.now().isoformat(timespec="seconds")
        self.data.tool_signature = {
            "management": REGISTRY.signature("management"),
            "work": REGISTRY.signature("work"),
            # ceo-only tools (currently just ask_user) live in their own
            # bucket -- without persisting them, schema changes to
            # ceo-only tools would silently slip past the resume diff.
            "ceo": REGISTRY.signature("ceo"),
        }
        fingerprints = self._fingerprints or {}
        index: dict[str, dict[str, Any]] = {}
        heads: list[tuple[str, str, str]] = []
        digests: dict[str, str] = {}
        journals: list[_JournalOp] = []
        written: dict[str, Any] = {}
        for aid, agent in self.data.agents.items():
            prev = self.data.agent_index.get(aid) or {}
            entry: dict[str, Any] = {
                "file": prev.get("file"),
                "name": agent.get("name", aid),
                "role_type": agent.get("role_type", "?"),
                "status": agent.get("status", "?"),
                "parent_id": agent.get("parent_id"),
                "prompt_tokens": agent.get("prompt_tokens", 0),
                "completion_tokens": agent.get("completion_tokens", 0),
            }
            index[aid] = entry
            fp = fingerprints.get(aid)
            if (
                fp is not None
                and prev.get("file")
                and self._saved_fingerprints.get(aid) == fp
            ):
                # Unchanged: its files stay as they are.
                for key in ("journal", "messages", "journal_bytes"):
                    if key in prev:
                        entry[key] = prev[key]
                continue
            written[aid] = fp
            head = {k: v for k, v in agent.items() if k != "messages"}
            head_text = json.dumps(head, default=str)
            digest = hashlib.sha256(head_text.encode("utf-8")).hexdigest()
            digests[aid] = digest
            if not (
                prev.get("file")
                and prev.get("journal")
                and self._head_digests.get(aid) == digest
            ):
                entry["file"] = agent_file_name(aid, generation)
                heads.append((entry["file"], head_text, aid))
            op = self._journal_op(aid, agent.get("messages") or [], generation)
            entry["journal"] = op.name
            journals.append(op)
        self.data.state_format = STATE_FORMAT
        state = {
            f.name: getattr(self.data, f.name)
            for f in fields(SessionData)
            if f.name not in ("agents", "agent_index")
        }
        return _PreparedSave(
            generation=generation,
            heads=heads,
            head_digests=digests,
            journals=journals,
            index=index,
            fingerprints=written,
            state=json.dumps(state, default=str),
        )

    def _journal_op(self, aid: str, history: list[Any], generation: int) -> _JournalOp:
        """What to write of `history`: the messages after the committed ones,
        if the history only grew since; all of it into a new journal if it
        was replaced or edited."""
        cur = self._journals.get(aid)
        grew = (
            cur is not None
            and cur.history is history
            and cur.count <= len(history)
            and (cur.count == 0 or history[cur.count - 1] is cur.last)
        )
        if grew:
            assert cur is not None
            name, start, base_bytes, new_file = cur.name, cur.count, cur.nbytes, False
        else:
            name, start, base_bytes, new_file = (
                journal_file_name(aid, generation),
                0,
                0,
                True,
            )
        lines = [
            (json.dumps(m, default=str) + "\n").encode("utf-8") for m in history[start:]
        ]
        return _JournalOp(
            aid=aid,
            name=name,
            new_file=new_file,
            base_count=start,
            base_bytes=base_bytes,
            lines=lines,
            history=history,
            last=history[-1] if history else None,
        )

    def _write(self, prepared: _PreparedSave) -> None:
        # One write at a time, and never an older save after a newer one
        # (a sync save() and a save_async thread, or a cancelled one).
        with self._write_lock:
            if prepared.generation <= self._written_generation:
                return
            self.root_dir.mkdir(parents=True, exist_ok=True)
            self.agents_dir.mkdir(parents=True, exist_ok=True)
            index = prepared.index
            committed: dict[str, _Journal] = {}

            def write_head(item: tuple[str, str, str]) -> None:
                _atomic_write_text(self.agents_dir / item[0], item[1])

            def write_journal(op: _JournalOp) -> None:
                j = self._apply_journal_op(op)
                if j is not None:
                    committed[op.aid] = j

            # In parallel: each write waits on its own fsync. Heads only
            # ever get new names, journals only grow past what's committed,
            # so nothing a reader has open changes under it.
            jobs: list[Callable[[], None]] = [
                *(functools.partial(write_head, h) for h in prepared.heads),
                *(functools.partial(write_journal, op) for op in prepared.journals),
            ]
            if len(jobs) > 1:
                with ThreadPoolExecutor(
                    max_workers=8, thread_name_prefix="save"
                ) as pool:
                    for future in [pool.submit(job) for job in jobs]:
                        future.result()
            elif jobs:
                jobs[0]()
            for op in prepared.journals:
                j = committed.get(op.aid) or self._journals.get(op.aid)
                if j is None:
                    raise OSError(f"no journal for agent {op.aid}")
                index[op.aid].update(
                    journal=j.name, messages=j.count, journal_bytes=j.nbytes
                )
            _fsync_dir(self.agents_dir)
            state = json.loads(prepared.state)
            state["agent_index"] = index
            state["agents"] = {}
            # The commit point: until this lands, the previous state.json
            # and the files it names are untouched.
            _atomic_write_text(
                self.state_path, json.dumps(state, indent=2, default=str)
            )
            _fsync_dir(self.root_dir)
            self._written_generation = prepared.generation
            previous = self.data.agent_index
            self.data.agent_index = index
            self._journals = {
                aid: j
                for aid, j in {**self._journals, **committed}.items()
                if aid in index
            }
            self._head_digests = {
                aid: d
                for aid, d in {**self._head_digests, **prepared.head_digests}.items()
                if aid in index
            }
            # The previous save's files stay until the next one: a reader
            # that read the previous state.json a moment ago is opening them.
            referenced = {
                e.get(key)
                for entries in (index, previous)
                for e in entries.values()
                for key in ("file", "journal")
            }
            for stale in self.agents_dir.iterdir():
                if (
                    stale.suffix in (".json", JOURNAL_SUFFIX)
                    and stale.name not in referenced
                ):
                    try:
                        stale.unlink()
                    except OSError:
                        # The next save tries again.
                        logger.debug(f"could not remove {stale}", exc_info=True)
            saved = dict(self._saved_fingerprints)
            for aid, fp in prepared.fingerprints.items():
                # (Not an agent whose journal this save had to leave as it was.)
                if fp is not None and aid in committed:
                    saved[aid] = fp
            self._saved_fingerprints = {
                aid: fp for aid, fp in saved.items() if aid in index
            }

    def _apply_journal_op(self, op: _JournalOp) -> _Journal | None:
        """Write one agent's new messages; returns its journal as it will
        be once this save commits, or None to keep the committed one (the op
        was prepared against a journal another save has since moved past)."""
        lines, base_count, base_bytes = op.lines, op.base_count, op.base_bytes
        path = self.agents_dir / op.name
        if op.new_file:
            payload = b"".join(lines)
            with open(path, "wb") as f:
                f.write(payload)
                f.flush()
                os.fsync(f.fileno())
            return _Journal(op.name, len(lines), len(payload), op.history, op.last)
        cur = self._journals.get(op.aid)
        if cur is None or cur.name != op.name:
            return None
        if cur.count > base_count:
            # (A blocking save() overlapping an async one.) Some of these
            # are written already -- the same messages, in the same bytes.
            if cur.count >= base_count + len(lines):
                return None
            lines = lines[cur.count - base_count :]
            base_count, base_bytes = cur.count, cur.nbytes
        payload = b"".join(lines)

        def append() -> None:
            try:
                f = open(path, "r+b")  # noqa: SIM115 -- closed by the with below
            except FileNotFoundError:
                # Deleted under us (a --delete, a cleanup): the next save
                # starts a new journal, as for one shorter than committed.
                self._journals.pop(op.aid, None)
                raise OSError(f"{path} is gone") from None
            with f:
                size = f.seek(0, os.SEEK_END)
                if size < base_bytes:
                    # Shorter than committed: not ours to extend. The next
                    # save starts a new journal.
                    self._journals.pop(op.aid, None)
                    raise OSError(f"{path} is shorter than its committed size")
                f.truncate(base_bytes)  # a failed save's uncommitted tail
                f.seek(base_bytes)
                f.write(payload)
                f.flush()
                os.fsync(f.fileno())

        append()
        return _Journal(
            op.name,
            base_count + len(lines),
            base_bytes + len(payload),
            op.history,
            op.last,
        )

    def release_memory(self) -> None:
        """The session has ended: its agents' state staged for saving, and
        the histories its journals point at, are let go (they're on disk) --
        a finished session held them all, and a Resume of it loaded a second
        copy beside them. It can't be saved after this (as one loaded
        without its agents)."""
        self.data.agents = {}
        self._journals = {}
        self._fingerprints = None
        self._agents_loaded = False

    def snapshot_agents(
        self,
        agents: dict[str, dict[str, Any]],
        fingerprints: dict[str, Any] | None = None,
    ) -> None:
        """Stage every agent's state for the next save. `fingerprints`
        (Agent.save_fingerprint) let the save skip agents unchanged since
        the last one; without them every agent is rewritten."""
        self.data.agents = agents
        self._fingerprints = fingerprints

    @property
    def shown_status(self) -> str:
        """Its status as `list_all` gives it."""
        paused = bool(self.data.paused_runs)
        return _shown_status(self.root_dir, self.data.status, paused)

    @staticmethod
    def run_lock_held(root_dir: Path) -> bool:
        """Whether a process holds `root_dir`'s run lock (it's running that
        session). Takes the lock to see, and lets go at once."""
        try:
            fd = _take_run_lock(root_dir, make=False)
        except RuntimeError:
            return True
        _drop_run_lock(fd)
        return False

    @staticmethod
    def lock_and_load(session_id: str) -> Session:
        """`load`, with the run lock taken first (RuntimeError if another
        process runs it). Locked after loading, another process could save
        the session in between: the stale load would later write over what
        it saved."""
        root = CONFIG.sessions_dir / session_id
        # A session that exists: an unknown id (a typo, a deleted session)
        # left a folder with only a lock file behind, and "../x" made one
        # outside the sessions folder.
        if (
            root.resolve().parent != CONFIG.sessions_dir.resolve()
            or not (root / STATE_FILE).is_file()
        ):
            raise FileNotFoundError(f"no session {session_id!r}")
        fd = _take_run_lock(root, make=False)
        try:
            _sweep_temps(root)
            session = Session.load(session_id)
            session.move_work_dirs()
        except BaseException:
            _drop_run_lock(fd)
            raise
        session._lock_fd = fd
        return session

    def acquire_run_lock(self) -> None:
        """Hold an OS lock on this session's lock file while this process
        runs it: two processes running one session (`--resume` while
        `--serve` has it) would overwrite each other's saves. The OS lets
        go of it if the process dies, so a crash leaves no stale lock.
        Raises RuntimeError if another process holds it."""
        if self._lock_fd is not None:
            return
        self._lock_fd = _take_run_lock(self.root_dir)

    def release_run_lock(self) -> None:
        fd, self._lock_fd = self._lock_fd, None
        if fd is not None:
            _drop_run_lock(fd)

    def has_unsaved_agents(self, agents: dict[str, Any]) -> bool:
        """True if an agent (live `Agent` objects, by id) changed since the
        last save, or joined or left."""
        if set(agents) != set(self._saved_fingerprints):
            return True
        return any(
            self._saved_fingerprints.get(aid) != a.save_fingerprint()
            for aid, a in agents.items()
        )

    def mark_agents_saved(self, fingerprints: dict[str, Any]) -> None:
        """The agents just loaded from disk are what's saved: don't rewrite
        them until they change."""
        self._saved_fingerprints = dict(fingerprints)

    def set_ceo(self, ceo_id: str) -> None:
        self.data.ceo_id = ceo_id

    def mark_blocked(self, blocker_payload: dict[str, Any]) -> None:
        self.data.status = "blocked"
        self.data.add_history(HistoryEntry(kind="blocker", payload=blocker_payload))

    def mark_unblock(self, user_response: str) -> None:
        self.data.status = "running"
        self.data.add_history(HistoryEntry(kind="unblock", text=user_response))

    def mark_question(self, question_payload: dict[str, Any]) -> None:
        self.data.status = "asking"
        self.data.add_history(HistoryEntry(kind="question", payload=question_payload))

    def mark_answer(self, user_answer: str) -> None:
        self.data.status = "running"
        self.data.add_history(HistoryEntry(kind="answer", text=user_answer))

    def mark_done(self, report: str) -> None:
        self.data.status = "done"
        self.data.add_history(HistoryEntry(kind="done", text=report))

    def mark_standby(self, note: str) -> None:
        """The CEO answered a follow-up without new work (`stand_by`): the
        session is at rest again, with the report it already had."""
        self.data.status = "done"
        self.data.add_history(HistoryEntry(kind="standby", text=note))

    def mark_followup(self, user_text: str) -> None:
        """A user follow-up after the CEO already completed once. Session
        moves back to 'running' so resume picks up correctly."""
        self.data.status = "running"
        self.data.add_history(HistoryEntry(kind="followup", text=user_text))

    def mark_reset(self, fired_count: int) -> None:
        """The user issued /reset; the team was disbanded but the
        workspace and CEO persist. Recorded for forensic history."""
        self.data.add_history(
            HistoryEntry(kind="reset", payload={"fired_count": fired_count})
        )

    def mark_abandoned(self) -> None:
        self.data.status = "abandoned"
        self.data.add_history(HistoryEntry(kind="abandoned"))

    def mark_error(self, error: str) -> None:
        self.data.status = "error"
        self.data.add_history(HistoryEntry(kind="error", text=error))

    def diff_tools_against(
        self,
        current_mgmt: dict[str, str],
        current_work: dict[str, str],
        current_ceo: dict[str, str],
    ) -> str | None:
        """Compare a current tool signature against the one stored at save time.
        Returns a short human-readable summary, or None if nothing changed.

        A bucket key that was NEVER recorded in tool_signature (None, not {})
        is treated as "no signature available; skip" -- otherwise older
        sessions (which had no `ceo` bucket) would spuriously report every
        current CEO tool as new on resume.
        """
        saved_mgmt = self.data.tool_signature.get("management")
        saved_work = self.data.tool_signature.get("work")
        saved_ceo = self.data.tool_signature.get("ceo")

        def diff(saved: dict[str, str] | None, current: dict[str, str]) -> list[str]:
            if saved is None:
                return []  # bucket wasn't recorded; can't diff meaningfully
            lines: list[str] = []
            saved_keys = set(saved)
            current_keys = set(current)
            for name in sorted(current_keys - saved_keys):
                lines.append(f"  + {name} (new since last run)")
            for name in sorted(saved_keys - current_keys):
                lines.append(f"  - {name} (removed since last run)")
            for name in sorted(saved_keys & current_keys):
                if saved[name] != current[name]:
                    lines.append(f"  ~ {name} (updated since last run)")
            return lines

        mgmt_diff = diff(saved_mgmt, current_mgmt)
        work_diff = diff(saved_work, current_work)
        ceo_diff = diff(saved_ceo, current_ceo)
        if not mgmt_diff and not work_diff and not ceo_diff:
            return None

        out = ["Tool changes since this session was paused:"]
        if mgmt_diff:
            out.append("Management tools:")
            out.extend(mgmt_diff)
        if work_diff:
            out.append("Worker tools:")
            out.extend(work_diff)
        if ceo_diff:
            out.append("CEO-only tools:")
            out.extend(ceo_diff)
        return "\n".join(out)


def journal_file_name(agent_id: str, generation: int) -> str:
    """An agent's history journal, started by save `generation`."""
    return agent_file_name(agent_id, generation)[: -len(".json")] + JOURNAL_SUFFIX


def read_journal(path: Path, count: int, nbytes: int) -> list[Any]:
    """The committed messages of a journal: its first `nbytes` bytes, which
    must hold `count` messages (anything after is a failed save's tail)."""
    data = path.read_bytes()
    if len(data) < nbytes:
        raise ValueError(f"{path.name} is shorter than its committed size")
    lines = data[:nbytes].splitlines()
    messages = [json.loads(line) for line in lines if line.strip()]
    if rb"\ud" in data:
        # (Half a character, from before they were kept out of a history: its
        # agent couldn't make a request any more.)
        messages = whole_values(messages)
    if len(messages) != count:
        raise ValueError(
            f"{path.name}: {len(messages)} messages committed, expected {count}"
        )
    return messages


def agent_file_name(agent_id: str, generation: int) -> str:
    """The file an agent's state is written to by save `generation`. Agent
    ids carry a name the model chose (`hire`), so keep only safe characters
    and add a hash of the id so two names that sanitize alike can't
    collide."""
    safe = re.sub(r"[^A-Za-z0-9_.-]", "_", agent_id)[:60].strip("._") or "agent"
    digest = hashlib.sha256(agent_id.encode("utf-8")).hexdigest()[:8]
    return f"{safe}-{digest}-g{generation}.json"


def read_text_shared(path: Path) -> str:
    """Read a file that a save may replace at any moment (on Linux a reader
    never stands in a replace's way)."""
    return path.read_text(encoding="utf-8")


_read_text = read_text_shared


def encode_text(text: str) -> bytes:
    """Text a model wrote, as UTF-8. Half of a surrogate pair (a model cut
    off an emoji's escape) has no encoding: it's written as "?", not raised
    -- one in the final report ended the session as a crash."""
    return text.encode("utf-8", "replace")


def _atomic_write_text(path: Path, text: str) -> None:
    """Write `text` to `path` atomically (temp file + fsync + os.replace)."""
    _atomic_write_bytes(path, encode_text(text))


def _shown_status(root: Path, status: str, paused: bool) -> str:
    """What a saved status is to the user: one saved "running" that no process
    runs any more was stopped or cut off (or paused, and goes on from there).
    It said "Running" for good."""
    if status != "running" or Session.run_lock_held(root):
        return status
    return "paused" if paused else "interrupted"


def _take_run_lock(root: Path, make: bool = True) -> int:
    """The OS lock on a session folder's lock file, as an open fd (see
    `Session.acquire_run_lock`). RuntimeError if another process has it.
    `make`: make the folder if it isn't there (a new session's)."""
    if make:
        root.mkdir(parents=True, exist_ok=True)
    fd = os.open(root / LOCK_FILE, os.O_RDWR | os.O_CREAT, 0o644)
    # (Twice: a look at whether it's held, `run_lock_held`, holds it itself
    # for an instant, and a Resume just then was refused.)
    for again in (True, False):
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            break
        except OSError as e:
            if again:
                time.sleep(0.02)
                continue
            os.close(fd)
            raise RuntimeError(
                "that session is running in another TaskGenie process"
            ) from e
    return fd


# The view checkpoint's temp files: the web UI writes those without the run
# lock (when a session ends), so a sweep leaves them alone.
_VIEW_TEMP = f".{Path(VIEW_FILE).stem}-"


def _sweep_temps(root: Path) -> None:
    """Remove the temp files of writes a kill cut short (a save's, a
    report's: final.json can be MBs) -- only with the session's run lock
    held: no one else is writing them. (Not a view checkpoint's: the web UI
    writes those without the lock -- a Resume right after deleted one being
    written.)"""
    for folder in (root, root / AGENTS_DIR):
        try:
            leftovers = [
                f for f in folder.glob(".*.tmp") if not f.name.startswith(_VIEW_TEMP)
            ]
        except OSError:
            continue
        for f in leftovers:
            try:
                f.unlink()
            except OSError:
                pass


def drop_history(project_dir: Path) -> bool:
    """Delete the history kept of a project folder that isn't there any more
    (versions.py); never one whose folder is. Whether there was one."""
    git_dir = git_dir_for(project_dir)
    if os.path.lexists(project_dir) or not git_dir.is_dir():
        return False
    # Moved aside first: a half-deleted repository would be opened as the
    # next project's.
    gone = git_dir.with_name(f"{git_dir.name}.gone-{secrets.token_hex(4)}")
    git_dir.rename(gone)
    shutil.rmtree(gone, ignore_errors=True)
    return True


def delete_session_folder(root: Path) -> None:
    """Delete a session's folder, holding its run lock throughout
    (RuntimeError if it's running): a resume starting between a check and
    the delete had its files deleted under it."""
    fd = _take_run_lock(root, make=False)
    try:
        shutil.rmtree(root)
    finally:
        _drop_run_lock(fd)


def _count(value: Any) -> int:
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0


def _drop_run_lock(fd: int) -> None:
    try:
        fcntl.flock(fd, fcntl.LOCK_UN)
    except OSError:
        pass  # closing the file releases it anyway
    finally:
        os.close(fd)


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    """Write `data` to `path` atomically (temp file + fsync + os.replace)."""
    # Capture tmp_path the moment the temp file opens, so the cleanup below
    # also runs when the write itself fails.
    tmp_path: str | None = None
    consumed = False
    try:
        with tempfile.NamedTemporaryFile(
            "wb",
            dir=path.parent,
            prefix=f".{path.stem}-",
            suffix=".tmp",
            delete=False,
        ) as tmp:
            tmp_path = tmp.name
            tmp.write(data)
            tmp.flush()
            os.fsync(tmp.fileno())
        os.replace(tmp_path, path)
        consumed = True
    finally:
        if tmp_path and not consumed:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


def _fsync_dir(directory: Path) -> None:
    """Make renames in `directory` durable across power loss."""
    try:
        dir_fd = os.open(directory, os.O_RDONLY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)
    except OSError:
        pass


def _move_tree(old: Path, new: Path) -> None:
    """Copy `old` (TaskGenie's own data) into `new` (the work folder, which
    agents' code can change meanwhile: written only through the work tools'
    link-proof helpers) file by file, then remove it. Not a rename: they're
    two volumes. Each file is copied under a temporary name and renamed into
    place once whole -- a copy cut short (a full disk, a stop) was taken for
    a finished one next time, and `old` deleted. A file already there is
    kept (a move that stopped half-way is finished next time); a link is
    made again as a link (node_modules/.bin); what's neither is left out,
    said in the log; what can't be copied keeps `old` for another try, and
    never stops the resume."""
    failed = 0
    for root, dirs, files, root_fd in os.fwalk(old, follow_symlinks=False):
        rel = Path(root).relative_to(old)
        try:
            _make_work_dirs(new / rel)
        except OSError as e:
            logger.warning(f"moving {old}: can't make {new / rel}: {e}")
            failed += 1
            dirs[:] = []
            continue
        links = [d for d in dirs if stat.S_ISLNK(os.lstat(d, dir_fd=root_fd).st_mode)]
        dirs[:] = [d for d in dirs if d not in links]
        for name in [*files, *links]:
            try:
                _move_entry(Path(root) / name, new / rel / name, new)
            except (OSError, ValueError) as e:  # (never stops the resume)
                logger.warning(f"moving {old}: can't copy {Path(root) / name!r}: {e}")
                failed += 1
    if not failed:
        shutil.rmtree(old, ignore_errors=True)


def _make_work_dirs(folder: Path) -> None:
    from taskgenie.tools.work import _make_dirs

    _make_dirs(folder)


def _move_entry(src: Path, dst: Path, base: Path) -> None:
    """Copy one file or link of `_move_tree` into place."""
    from taskgenie.tools.work import _open_dir, _remove_safe, _route, _safe_open

    st = os.lstat(src)
    anchor, parts = _route(dst, base)
    folder = _open_dir(anchor, parts[:-1])
    try:
        try:
            os.lstat(parts[-1], dir_fd=folder)
            return  # there already (and whole: only ever renamed in whole)
        except FileNotFoundError:
            pass
        if stat.S_ISLNK(st.st_mode):
            os.symlink(os.readlink(src), parts[-1], dir_fd=folder)
            return
        if not stat.S_ISREG(st.st_mode):
            logger.info(f"moving: left out {src} (not a regular file or a link)")
            return
        # (Cut by bytes: 80 CJK characters made a name over 255 bytes.)
        # (Its bytes as the file system has them: a name that isn't UTF-8
        # -- an unzipped latin-1 archive -- raised here, and no resume of
        # the session could get past it.)
        stem = os.fsdecode(os.fsencode(parts[-1])[:180])
        temp = f".{stem}.taskgenie-moving"
        _remove_safe(dst.with_name(temp), base)  # (a copy cut short before)
        out = _safe_open(
            dst.with_name(temp), base, os.O_WRONLY | os.O_CREAT | os.O_EXCL
        )
        try:
            with open(src, "rb") as f:
                while chunk := f.read(1 << 20):
                    view = memoryview(chunk)
                    while view:
                        view = view[os.write(out, view) :]
            os.fchmod(out, stat.S_IMODE(st.st_mode))
            os.fsync(out)
        except BaseException:
            os.close(out)
            _remove_safe(dst.with_name(temp), base)
            raise
        os.close(out)
        os.rename(temp, parts[-1], src_dir_fd=folder, dst_dir_fd=folder)
    finally:
        os.close(folder)
