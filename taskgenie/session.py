"""Persistence: snapshot a TaskGenie run to disk and resume it later.

Conservative checkpointing: only saves at clean quiescent points (after the
CEO's run loop returns). State is JSON for readability; the per-agent scratch
directories live alongside.

Each agent is saved to its own file under `agents/`, and a save rewrites
only the agents that changed since the last one (`snapshot_agents` takes
their fingerprints): with hundreds of agents and long histories, rewriting
everything at every save would cost seconds. `state.json` holds the session
record plus a small index of the agents (enough to list sessions without
opening every agent file). Sessions saved before this (format 1) kept every
agent inside `state.json`; they still load, and convert on their next save.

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
import hashlib
import json
import logging
import os
import re
import secrets
import sys
import tempfile
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, TypeVar

from taskgenie.config import CONFIG
from taskgenie.tools.registry import REGISTRY

logger = logging.getLogger(__name__)

STATE_FILE = "state.json"
EVENTS_FILE = "events.jsonl"
AGENTS_DIR = "agents"
VIEW_FILE = "view.json"
STATE_FORMAT = 2
PROJECTS_ROOT_ENV = "TASKGENIE_PROJECTS_DIR"
DEFAULT_PROJECTS_ROOT = "TaskGenie"

_T = TypeVar("_T")


def make_session_id(task: str) -> str:
    date = _dt.date.today().isoformat()
    words = re.findall(r"\w+", task.lower())[:6]
    slug = "-".join(words)[:40] or "session"
    suffix = secrets.token_hex(2)
    return f"{date}-{slug}-{suffix}"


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
        or name in (".", "..")
        or any(c in name for c in ("/", "\\", ":"))
        or any(ord(c) < 32 for c in name)
    ):
        raise ValueError(
            f"The project must be a plain folder name (no slashes, drive or '..'): {name!r}"
        )
    return name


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
class _PreparedSave:
    """A save serialized at one moment, ready to be written anywhere."""

    generation: int
    files: list[tuple[str, str, Any]]  # (agents/ file name, json, fingerprint)
    ids: dict[str, str]  # agents/ file name -> agent id, for every agent
    state: str  # state.json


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

    def add_history(self, entry: HistoryEntry) -> None:
        self.history.append(asdict(entry))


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
    def scratch_root(self) -> Path:
        return self.root_dir / "scratch"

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
        session.root_dir.mkdir(parents=True, exist_ok=True)
        session.scratch_root.mkdir(parents=True, exist_ok=True)
        project_path.mkdir(parents=True, exist_ok=True)
        return session

    @classmethod
    def load(cls, session_id: str, *, agents: bool = True) -> Session:
        """Load a session from disk. Raises FileNotFoundError or ValueError on
        bad state. `agents=False` skips reading the agent files (listing,
        the web UI's file / stats views): `data.agents` stays empty, and
        `load_agent` reads one when needed."""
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
        session = cls(data)
        if unknown:
            session._unknown_fields_on_load = unknown
        session._written_generation = data.save_generation
        if data.state_format >= 2:
            data.agents = {}
            session._agents_loaded = agents
            if agents:
                for aid in data.agent_index:
                    loaded = session.load_agent(aid)
                    if loaded is None:
                        # Resuming without it would drop it for good (the
                        # next save forgets it): refuse instead.
                        raise ValueError(
                            f"Session {session_id}: agent {aid} can't be read "
                            f"from {AGENTS_DIR}/"
                        )
                    data.agents[aid] = loaded
        logger.info(
            f"Session {session.session_id} loaded ({len(data.agent_index or data.agents)} agents)"
        )
        return session

    def load_agent(self, agent_id: str) -> dict[str, Any] | None:
        """One agent's saved state, or None if there's no such agent (or its
        file is unreadable -- logged)."""
        if self.data.state_format < 2 or agent_id in self.data.agents:
            return self.data.agents.get(agent_id)
        entry = self.data.agent_index.get(agent_id)
        if entry is None:
            return None
        path = self.agents_dir / entry.get("file", "")
        try:
            loaded = json.loads(_read_text(path))
        except (OSError, json.JSONDecodeError):
            logger.warning(
                f"Session {self.session_id}: can't read {path}", exc_info=True
            )
            return None
        return loaded if isinstance(loaded, dict) else None

    @classmethod
    def load_latest(cls) -> Session | None:
        sessions = cls.list_all()
        if not sessions:
            return None
        return cls.load(sessions[0]["session_id"])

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
            except (json.JSONDecodeError, OSError):
                continue
            # Format 2 keeps a summary per agent in the index; format 1 has
            # the agents themselves.
            agents_dict = d.get("agent_index") or d.get("agents", {})
            total_prompt_tokens = 0
            total_completion_tokens = 0
            for agent_data in agents_dict.values():
                if isinstance(agent_data, dict):
                    total_prompt_tokens += agent_data.get("prompt_tokens", 0)
                    total_completion_tokens += agent_data.get("completion_tokens", 0)
            rows.append(
                {
                    "session_id": d.get("session_id", sub.name),
                    "task": d.get("task", ""),
                    "started_at": d.get("started_at", ""),
                    "last_saved_at": d.get("last_saved_at", ""),
                    "status": d.get("status", "?"),
                    "agent_count": len(agents_dict),
                    "prompt_tokens": total_prompt_tokens,
                    "completion_tokens": total_completion_tokens,
                    "total_tokens": total_prompt_tokens + total_completion_tokens,
                }
            )
        rows.sort(key=lambda r: r["last_saved_at"], reverse=True)
        return rows

    def save(self) -> None:
        """Write the agents that changed since the last save, then state.json
        (with the agent index). Changed agents go to new files (named after
        this save's generation), so state.json -- replaced last -- is the
        commit point: a crash mid-save leaves the previous save whole.
        Files no longer referenced are removed afterwards."""
        self._write(self._prepare())

    async def save_async(self) -> None:
        """`save`, with the disk writes (one fsync per changed agent: with
        hundreds of agents, seconds) in a thread. What's written is
        serialized here first, so it's this moment's state even if agents
        keep working while it's written. Cancelling waits for the write in
        flight to finish before re-raising: a half-cancelled save must not
        overlap the next one."""
        prepared = self._prepare()
        async with self._save_lock:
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
        files: list[tuple[str, str, Any]] = []  # (file name, json, fingerprint)
        for aid, agent in self.data.agents.items():
            entry = {
                "file": self.data.agent_index.get(aid, {}).get("file"),
                "name": agent.get("name", aid),
                "role_type": agent.get("role_type", "?"),
                "status": agent.get("status", "?"),
                "parent_id": agent.get("parent_id"),
                "prompt_tokens": agent.get("prompt_tokens", 0),
                "completion_tokens": agent.get("completion_tokens", 0),
            }
            fp = fingerprints.get(aid)
            unchanged = fp is not None and self._saved_fingerprints.get(aid) == fp
            if not (
                unchanged
                and entry["file"]
                and (self.agents_dir / entry["file"]).exists()
            ):
                entry["file"] = agent_file_name(aid, generation)
                files.append((entry["file"], json.dumps(agent, default=str), fp))
            index[aid] = entry
        self.data.agent_index = index
        self.data.state_format = STATE_FORMAT
        state = {
            f.name: getattr(self.data, f.name)
            for f in fields(SessionData)
            if f.name != "agents"
        }
        state["agents"] = {}
        return _PreparedSave(
            generation=generation,
            files=files,
            ids={entry["file"]: aid for aid, entry in index.items()},
            state=json.dumps(state, indent=2, default=str),
        )

    def _write(self, prepared: _PreparedSave) -> None:
        # One write at a time, and never an older save after a newer one
        # (a sync save() and a save_async thread, or a cancelled one).
        with self._write_lock:
            if prepared.generation <= self._written_generation:
                return
            self.root_dir.mkdir(parents=True, exist_ok=True)
            self.agents_dir.mkdir(parents=True, exist_ok=True)

            def write_one(item: tuple[str, str, Any]) -> None:
                _atomic_write_text(self.agents_dir / item[0], item[1])

            # In parallel: each write waits on its own fsync. New names
            # only, so nothing a reader has open is replaced.
            if len(prepared.files) > 1:
                with ThreadPoolExecutor(
                    max_workers=8, thread_name_prefix="save"
                ) as pool:
                    list(pool.map(write_one, prepared.files))
            elif prepared.files:
                write_one(prepared.files[0])
            _fsync_dir(self.agents_dir)
            # The commit point: until this lands, the previous state.json
            # and the files it names are untouched.
            _atomic_write_text(self.state_path, prepared.state)
            _fsync_dir(self.root_dir)
            self._written_generation = prepared.generation
            for stale in self.agents_dir.glob("*.json"):
                if stale.name not in prepared.ids:
                    try:
                        stale.unlink()
                    except OSError:
                        # (Windows: a reader has it open.) The next save
                        # tries again.
                        logger.debug(f"could not remove {stale}", exc_info=True)
            saved = dict(self._saved_fingerprints)
            for name, _text, fp in prepared.files:
                aid = prepared.ids.get(name)
                if aid is not None and fp is not None:
                    saved[aid] = fp
            self._saved_fingerprints = {
                aid: fp for aid, fp in saved.items() if aid in prepared.ids.values()
            }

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
        is treated as "no signature available; skip" -- otherwise pre-round-2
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


def agent_file_name(agent_id: str, generation: int) -> str:
    """The file an agent's state is written to by save `generation`. Agent
    ids carry a name the model chose (`hire`), so keep only safe characters
    and add a hash of the id so two names that sanitize alike can't
    collide."""
    safe = re.sub(r"[^A-Za-z0-9_.-]", "_", agent_id)[:60].strip("._") or "agent"
    digest = hashlib.sha256(agent_id.encode("utf-8")).hexdigest()[:8]
    return f"{safe}-{digest}-g{generation}.json"


# Windows refuses to replace (or briefly to open) a file another handle has
# open -- a web request reading state.json while a save replaces it. Such a
# clash lasts milliseconds; retry through it.
_WINDOWS_RETRIES = 12
_RETRY_ACCESS_DENIED = os.name == "nt"


def _retry_on_windows(op: Callable[[], _T]) -> _T:
    for attempt in range(_WINDOWS_RETRIES):
        try:
            return op()
        except PermissionError:
            if not _RETRY_ACCESS_DENIED or attempt == _WINDOWS_RETRIES - 1:
                raise
            time.sleep(0.005 * (attempt + 1))
    raise AssertionError("unreachable")


def read_text_shared(path: Path) -> str:
    """Read a file that a save may replace at any moment. On Windows it's
    opened with FILE_SHARE_DELETE, so it doesn't stop the replace (Python's
    open() doesn't share delete: a reader would make os.replace fail)."""
    return _retry_on_windows(lambda: _read_shared(path)).decode("utf-8")


def _read_shared(path: Path) -> bytes:
    if sys.platform != "win32":
        return path.read_bytes()
    import ctypes
    import msvcrt
    from ctypes import wintypes

    create_file = ctypes.windll.kernel32.CreateFileW
    create_file.argtypes = [
        wintypes.LPCWSTR,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.LPVOID,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.HANDLE,
    ]
    create_file.restype = wintypes.HANDLE
    generic_read = 0x80000000
    share_all = 0x1 | 0x2 | 0x4  # read | write | delete
    open_existing = 3
    handle = create_file(
        str(path), generic_read, share_all, None, open_existing, 0x80, None
    )
    if handle is None or handle == wintypes.HANDLE(-1).value:
        code = ctypes.get_last_error() or ctypes.GetLastError()
        if code in (2, 3):  # not found
            raise FileNotFoundError(2, "No such file or directory", str(path))
        if code == 5:
            raise PermissionError(13, "Access is denied", str(path))
        raise OSError(code, f"can't open {path}")
    fd = msvcrt.open_osfhandle(handle, os.O_RDONLY)
    with os.fdopen(fd, "rb") as f:
        return f.read()


_read_text = read_text_shared


def _atomic_write_json(path: Path, obj: Any, *, indent: int | None) -> None:
    """Write JSON to `path` atomically. `default=str` keeps a stray
    non-JSON value (a Path, a set) from raising."""
    _atomic_write_text(path, json.dumps(obj, indent=indent, default=str))


def _atomic_write_text(path: Path, text: str) -> None:
    """Write `text` to `path` atomically (temp file + fsync + os.replace)."""
    # Capture tmp_path the moment the temp file opens, so the cleanup below
    # also runs when the write itself fails.
    tmp_path: str | None = None
    consumed = False
    try:
        with tempfile.NamedTemporaryFile(
            "w",
            dir=path.parent,
            prefix=f".{path.stem}-",
            suffix=".json.tmp",
            delete=False,
            encoding="utf-8",
        ) as tmp:
            tmp_path = tmp.name
            tmp.write(text)
            tmp.flush()
            os.fsync(tmp.fileno())
        _retry_on_windows(lambda: os.replace(tmp_path, path))
        consumed = True
    finally:
        if tmp_path and not consumed:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


def _fsync_dir(directory: Path) -> None:
    """Make renames in `directory` durable across power loss (POSIX; Windows
    doesn't expose this)."""
    if os.name == "nt":
        return
    try:
        dir_fd = os.open(directory, os.O_RDONLY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)
    except OSError:
        pass
