"""The settings that can be changed in the browser, and what's saved of them.

They're the ones from the environment / `.env` (config.py), saved by the same
names in `<data dir>/settings.json`. A saved one wins over the environment: in
Docker there's no `.env` to write, and compose.yaml sets some itself. Taking it
back leaves the environment's.

Everything reads `CONFIG`, so a change is set on that one object. Who took a
value from it earlier (the model queue's slots, the HTTP clients) is told
(`on_change`). What can only be taken at the start (`RESTART`: what tools'
descriptions say, which stay as they are while agents work) is saved, and set
by the next start.

Not here (`ELSEWHERE`): what could lock you out of this page, who may open it,
and what belongs to how TaskGenie is installed.
"""

from __future__ import annotations

import copy
import json
import math
import os
import re
import threading
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlparse

from taskgenie.config import CONFIG, api_key_for, same_server

FILE = "settings.json"
# In the file, beside a saved API key: the address it was entered for. It's
# never sent to another server.
KEY_SERVER = "api_key_for"
_MAX_TEXT = 2000

Kind = Literal[
    "text", "url", "urls", "int", "float", "bool", "choice", "secret", "voices"
]
Applies = Literal["now", "session", "restart"]


@dataclass(frozen=True)
class Setting:
    field: str  # Config's
    env: str
    group: str
    label: str
    help: str
    kind: Kind
    applies: Applies = "now"  # "session": to sessions started or resumed after
    least: float | None = None
    most: float | None = None
    choices: tuple[str, ...] = ()
    unit: str = ""

    def parse(self, raw: Any) -> Any:
        """`raw`, from the browser or the file, as Config has it. ValueError if
        it isn't one."""
        if self.kind == "bool":
            if not isinstance(raw, bool):
                raise ValueError(f"{self.label}: on or off.")
            return raw
        if self.kind in ("int", "float"):
            return self._number(raw)
        if not isinstance(raw, str):
            raise ValueError(f"{self.label}: that isn't text.")  # noqa: TRY004 -- the user's mistake, said like the others
        text = raw.strip()
        if len(text) > _MAX_TEXT or not text.isprintable():
            raise ValueError(f"{self.label}: too long, or not on one line.")
        if self.kind == "choice" and text not in self.choices:
            raise ValueError(f"{self.label}: one of {', '.join(self.choices)}.")
        if self.kind == "secret" and (not text.isascii() or " " in text):
            raise ValueError(f"{self.label}: that isn't one (letters, digits, signs).")
        if self.kind == "url" and not text:
            raise ValueError(f"{self.label}: an address is needed.")
        if self.kind in ("url", "urls"):
            for url in (u.strip() for u in text.split(",") if u.strip()):
                _check_url(self.label, url)
        return text

    def _number(self, raw: Any) -> int | float:
        whole = self.kind == "int"
        try:
            number = math.nan if isinstance(raw, bool) else float(raw)
        except (TypeError, ValueError, OverflowError):
            number = math.nan
        if not math.isfinite(number) or (whole and number != int(number)):
            what = "a whole number" if whole else "a number"
            raise ValueError(f"{self.label}: that isn't {what}.")
        if self.least is not None and number < self.least:
            raise ValueError(f"{self.label}: at least {self.least:g}.")
        if self.most is not None and number > self.most:
            raise ValueError(f"{self.label}: at most {self.most:g}.")
        return int(number) if whole else number


def _check_url(label: str, url: str) -> None:
    try:
        parts = urlparse(url)
        ok = parts.scheme in ("http", "https") and bool(parts.hostname)
        _ = parts.port  # (raises if it isn't one)
    except ValueError:
        ok = False
    if not ok or " " in url:
        raise ValueError(f"{label}: an address starts with http:// or https://.")


GROUPS = (
    "Model",
    "At once",
    "Agents",
    "Context",
    "Code and tools",
    "Story",
    "TaskGenie",
)

ALL_SETTINGS = (
    # -- Model
    Setting(
        "base_url",
        "TASKGENIE_BASE_URL",
        "Model",
        "Server address",
        "Any OpenAI-compatible server. In Docker, your own machine is "
        "host.docker.internal, not localhost.",
        "url",
    ),
    Setting(
        "api_key",
        "TASKGENIE_API_KEY",
        "Model",
        "API key",
        "Only ever sent to the address it was entered for. Most local servers "
        "need none.",
        "secret",
    ),
    Setting(
        "model",
        "TASKGENIE_MODEL",
        "Model",
        "Model",
        "Empty: the first one the server lists.",
        "text",
    ),
    Setting(
        "ceo_model",
        "TASKGENIE_CEO_MODEL",
        "Model",
        "CEO's model",
        "Empty: the model above. The same for the next two.",
        "text",
    ),
    Setting(
        "manager_model",
        "TASKGENIE_MANAGER_MODEL",
        "Model",
        "Managers' model",
        "",
        "text",
    ),
    Setting(
        "worker_model",
        "TASKGENIE_WORKER_MODEL",
        "Model",
        "Workers' model",
        "",
        "text",
    ),
    Setting(
        "vision",
        "TASKGENIE_VISION",
        "Model",
        "The model takes pictures",
        "Agents get a tool to look at screenshots and charts. Off for a "
        "text-only model.",
        "bool",
        "restart",
    ),
    Setting(
        "temperature",
        "TASKGENIE_TEMPERATURE",
        "Model",
        "Temperature",
        "What the model's makers recommend.",
        "float",
        least=0,
        most=2,
    ),
    Setting(
        "max_output_tokens",
        "TASKGENIE_MAX_OUTPUT_TOKENS",
        "Model",
        "Longest reply",
        "Thinking included: a model stuck in a loop stops there. 0: no limit.",
        "int",
        least=0,
        unit="tokens",
    ),
    Setting(
        "stream",
        "TASKGENIE_STREAM",
        "Model",
        "Stream replies",
        "What the live view shows. Off only if your server's streaming is broken.",
        "bool",
    ),
    Setting(
        "resend_reasoning",
        "TASKGENIE_RESEND_REASONING",
        "Model",
        "Send the model's reasoning back",
        "With each turn, so a request matches what the server has cached. Off "
        "for an API that rejects it.",
        "bool",
    ),
    Setting(
        "conversation_field",
        "TASKGENIE_CONVERSATION_FIELD",
        "Model",
        "Conversation field",
        "The request field naming each agent's conversation, for engines that "
        "keep a cache per conversation. Empty: not sent.",
        "text",
    ),
    Setting(
        "request_timeout_seconds",
        "TASKGENIE_REQUEST_TIMEOUT",
        "Model",
        "Wait for a reply",
        "To its first piece, and between pieces. A cold prompt of a million "
        "tokens takes minutes to read.",
        "float",
        least=1,
        unit="seconds",
    ),
    Setting(
        "llm_retry_seconds",
        "TASKGENIE_LLM_RETRY_SECONDS",
        "Model",
        "Wait for a server that's down",
        "How long an agent keeps trying before its run fails.",
        "float",
        least=0,
        unit="seconds",
    ),
    # -- At once
    Setting(
        "max_concurrent_llm",
        "TASKGENIE_MAX_CONCURRENT_LLM",
        "At once",
        "Requests to the model",
        "As many as your server has parallel slots. The rest wait in "
        "TaskGenie's own queue, leads first. Lowered, replies being written "
        "are finished first.",
        "int",
        least=1,
    ),
    Setting(
        "priority_slots",
        "TASKGENIE_PRIORITY_SLOTS",
        "At once",
        "Of those, only for leads",
        "So a lead never waits for a worker's reply to finish. -1: a quarter "
        "of them. Fewer than all.",
        "int",
        least=-1,
    ),
    Setting(
        "max_concurrent_system_llm",
        "TASKGENIE_MAX_CONCURRENT_SYSTEM_LLM",
        "At once",
        "Archivist compactions",
        "So a burst of them can't take the leads' slots.",
        "int",
        least=1,
    ),
    Setting(
        "max_sessions",
        "TASKGENIE_MAX_SESSIONS",
        "At once",
        "Sessions",
        "They share the requests above.",
        "int",
        least=1,
    ),
    Setting(
        "exec_concurrency",
        "TASKGENIE_EXEC_CONCURRENCY",
        "At once",
        "Code snippets",
        "Of all agents, in all sessions.",
        "int",
        least=1,
    ),
    # -- Agents
    Setting(
        "max_agents",
        "TASKGENIE_MAX_AGENTS",
        "Agents",
        "Agents in a session",
        "Fired ones aside. 0: no limit.",
        "int",
        least=0,
    ),
    Setting(
        "max_depth",
        "TASKGENIE_MAX_DEPTH",
        "Agents",
        "Levels below the CEO",
        "The lowest has only workers.",
        "int",
        least=1,
    ),
    Setting(
        "max_turns_per_agent",
        "TASKGENIE_MAX_TURNS",
        "Agents",
        "Turns in one run",
        "Of one agent. Turns that only waited for its team don't count.",
        "int",
        least=1,
    ),
    Setting(
        "max_session_tokens",
        "TASKGENIE_MAX_SESSION_TOKENS",
        "Agents",
        "Tokens in a session",
        "Of all its agents. 0: no limit.",
        "int",
        least=0,
        unit="tokens",
    ),
    Setting(
        "token_cost_per_million",
        "TASKGENIE_TOKEN_COST_PER_MILLION",
        "Agents",
        "Price of a million tokens",
        "For the cost shown with a session. 0: none shown.",
        "float",
        least=0,
        unit="USD",
    ),
    # -- Context
    Setting(
        "ctx_window_tokens",
        "TASKGENIE_CTX_WINDOW",
        "Context",
        "The model's context window",
        "",
        "int",
        least=1000,
        unit="tokens",
    ),
    Setting(
        "compact_at_pct",
        "TASKGENIE_COMPACT_AT_PCT",
        "Context",
        "Compact at",
        "The share of the window at which an agent sums up its history. 0.8: at 80%.",
        "float",
        least=0,
        most=1,
    ),
    Setting(
        "compact_between_tasks_tokens",
        "TASKGENIE_COMPACT_BETWEEN_TASKS_TOKENS",
        "Context",
        "Compact before a new task",
        "When the history from earlier ones is this long (or a quarter of the "
        "window). 0: don't.",
        "int",
        least=0,
        unit="tokens",
    ),
    Setting(
        "compact_keep_recent",
        "TASKGENIE_COMPACT_KEEP_RECENT",
        "Context",
        "Messages kept as they are",
        "The latest ones, when compacting.",
        "int",
        least=1,
    ),
    Setting(
        "dump_tool_output_above_bytes",
        "TASKGENIE_DUMP_OVER_BYTES",
        "Context",
        "Longest tool result",
        "A longer one goes to a file the agent can read. 0: only the window limits it.",
        "int",
        least=0,
        unit="bytes",
    ),
    # -- Code and tools
    Setting(
        "exec_timeout_seconds",
        "TASKGENIE_EXEC_TIMEOUT",
        "Code and tools",
        "Longest a snippet may run",
        "Raise it for a long test run.",
        "int",
        "restart",
        least=1,
        unit="seconds",
    ),
    Setting(
        "job_max_seconds",
        "TASKGENIE_JOB_MAX_SECONDS",
        "Code and tools",
        "Longest a background job may run",
        "A server or a database an agent keeps running.",
        "int",
        "restart",
        least=1,
        unit="seconds",
    ),
    Setting(
        "jobs_per_agent",
        "TASKGENIE_JOBS_PER_AGENT",
        "Code and tools",
        "Background jobs, per agent",
        "0: none.",
        "int",
        "restart",
        least=0,
    ),
    Setting(
        "jobs_total",
        "TASKGENIE_JOBS_TOTAL",
        "Code and tools",
        "Background jobs, in all",
        "",
        "int",
        "restart",
        least=0,
    ),
    Setting(
        "mcp_call_timeout_seconds",
        "TASKGENIE_MCP_CALL_TIMEOUT",
        "Code and tools",
        "Wait for an MCP tool",
        "",
        "int",
        least=1,
        unit="seconds",
    ),
    Setting(
        "mcp_connect_timeout_seconds",
        "TASKGENIE_MCP_CONNECT_TIMEOUT",
        "Code and tools",
        "Wait for an MCP server to start",
        "TaskGenie's own start waits for them. A first start may download one.",
        "int",
        "restart",
        least=1,
        unit="seconds",
    ),
    # -- Story
    Setting(
        "narrator",
        "TASKGENIE_NARRATOR",
        "Story",
        "Narrator",
        "One more call to the model every half minute or so. The Story tab "
        "switches it for one session.",
        "bool",
        "session",
    ),
    Setting(
        "narrator_style",
        "TASKGENIE_NARRATOR_STYLE",
        "Story",
        "Who narrates",
        "One voice, or two for a duo.",
        "voices",
        "session",
    ),
    Setting(
        "narrator_context_tokens",
        "TASKGENIE_NARRATOR_CONTEXT",
        "Story",
        "A narrator's memory",
        "At 80% of it, older lines are condensed.",
        "int",
        least=4096,
        unit="tokens",
    ),
    # -- TaskGenie
    Setting(
        "autosave_seconds",
        "TASKGENIE_AUTOSAVE_SECONDS",
        "TaskGenie",
        "Save sessions every",
        "While they run. 0: only between the CEO's turns.",
        "float",
        least=0,
        unit="seconds",
    ),
    Setting(
        "workspace_versions",
        "TASKGENIE_WORKSPACE_VERSIONS",
        "TaskGenie",
        "Keep the workspace's history",
        "A commit each time a worker finishes. Agents read it, and restore "
        "files from it.",
        "bool",
        "session",
    ),
    Setting(
        "search_cache_mb",
        "TASKGENIE_SEARCH_CACHE_MB",
        "TaskGenie",
        "Memory for searches",
        "A search of a big project then only reads what changed. 0: none.",
        "int",
        least=0,
        unit="MB",
    ),
    Setting(
        "public_url",
        "TASKGENIE_PUBLIC_URL",
        "TaskGenie",
        "Address for your phone",
        "Where it reaches this TaskGenie, for the QR code. In Docker it can't "
        "be found out from inside. Several: separated by commas.",
        "urls",
    ),
    Setting(
        "log_level",
        "TASKGENIE_LOG_LEVEL",
        "TaskGenie",
        "Log",
        "How much is written to the terminal.",
        "choice",
        choices=("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"),
    ),
)
BY_ENV = {s.env: s for s in ALL_SETTINGS}

# Config's other fields, and why the browser doesn't change them.
_ACCESS = "who can open this page, and where"
_INSTALL = "how TaskGenie is installed"
ELSEWHERE = {
    "web_host": _ACCESS,
    "web_port": _ACCESS,
    "web_token": _ACCESS,
    "web_allowed_networks": _ACCESS,
    "web_cert": _ACCESS,
    "web_key": _ACCESS,
    "web_open_browser": _INSTALL,
    "headless": _INSTALL,
    "data_dir": _INSTALL,  # (where these are saved)
    "work_dir_setting": _INSTALL,
    "exec_socket": _INSTALL,
    "mcp_socket_setting": _INSTALL,
    "mcp_home_setting": _INSTALL,
    "mcp_config_path": _INSTALL,
    "narrator_voices_file": _INSTALL,
    "exec_browser": _INSTALL,  # (whether the image has one)
}

Listener = Callable[[set[str]], None]


class Settings:
    """What's saved, and putting it in force. Used from any thread."""

    def __init__(self) -> None:
        # Held while CONFIG changes: for whoever must read two settings that
        # belong together (an address and its key).
        self.lock = threading.RLock()
        self._listeners: list[Listener] = []
        self._raw: dict[str, Any] = {}  # the file: by name in the environment
        self.environment = copy.copy(CONFIG)  # without what's saved
        # Why what's saved isn't used, for the page and the terminal.
        self.problem = ""

    @property
    def path(self) -> Path:
        return Path(CONFIG.data_dir) / FILE

    def on_change(self, listener: Listener) -> None:
        """`listener` gets the fields that changed, once CONFIG has them, on
        the thread that changed them."""
        self._listeners.append(listener)

    # -- the file ----------------------------------------------------------

    def load(self) -> None:
        """Put what's saved in force: at the start, before anything takes a
        value from CONFIG. A file that can't be used doesn't keep TaskGenie
        from starting (this page is where it's put right): the environment's
        settings are used, and `problem` says why."""
        try:
            self._raw = self._read()
            self._put(self._wanted(self._raw), {s.field for s in ALL_SETTINGS})
        except ValueError as e:
            self.problem = f"The settings saved in the browser aren't used: {e}"

    def _read(self) -> dict[str, Any]:
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return {}
        except (OSError, ValueError) as e:
            raise ValueError(
                f"{self.path} can't be read ({e}). Correct it, or delete it."
            ) from e
        if not isinstance(raw, dict):
            raise ValueError(f"{self.path} isn't settings by name.")  # noqa: TRY004 -- (the file's)
        return raw

    def _wanted(self, raw: dict[str, Any]) -> dict[str, Any]:
        """Every setting's value with `raw` saved: Config's fields. ValueError
        if they can't be."""
        wanted = {s.field: getattr(self.environment, s.field) for s in ALL_SETTINGS}
        for name, value in raw.items():
            if name in BY_ENV:
                wanted[BY_ENV[name].field] = BY_ENV[name].parse(value)
        if not self._key_fits(raw, wanted["base_url"]):
            wanted["api_key"] = api_key_for(wanted["base_url"])
        try:
            replace(self.environment, **wanted)  # (checks them together)
        except ValueError as e:
            raise ValueError(_in_words(str(e))) from None
        return wanted

    @staticmethod
    def _key_fits(raw: dict[str, Any], base_url: str) -> bool:
        """Whether the saved key is this address's."""
        server = raw.get(KEY_SERVER)
        return (
            bool(raw.get("TASKGENIE_API_KEY"))
            and isinstance(server, str)
            and same_server(server, base_url)
        )

    def save(self, changes: dict[str, Any]) -> None:
        """Save `changes` (by name in the environment; None takes a saved one
        back) and put them in force. ValueError, and nothing is changed, if
        they can't be."""
        # (Both import config, which imports this.)
        from taskgenie.session import _atomic_write_text
        from taskgenie.voices import resolve

        with self.lock:
            # As the file is now: another TaskGenie with this data dir may
            # have saved something.
            raw = self._read()
            for name, value in changes.items():
                if name not in BY_ENV:
                    raise ValueError(f"{name} can't be set here.")
                setting = BY_ENV[name]
                kept = None if value is None else setting.parse(value)
                if setting.kind == "voices" and kept is not None:
                    resolve(kept)
                if kept is None or (setting.kind == "secret" and not kept):
                    raw.pop(name, None)
                else:
                    raw[name] = kept
            wanted = self._wanted(raw)
            if "TASKGENIE_API_KEY" in changes:
                raw.pop(KEY_SERVER, None)
                if "TASKGENIE_API_KEY" in raw:
                    raw[KEY_SERVER] = wanted["base_url"]
                wanted = self._wanted(raw)
            self.path.parent.mkdir(parents=True, exist_ok=True)
            # (Its temporary file is its owner's only, and so is the file.)
            _atomic_write_text(self.path, json.dumps(raw, indent=2) + "\n")
            self._raw, self.problem = raw, ""
            changed = self._put(
                wanted, {s.field for s in ALL_SETTINGS if s.applies != "restart"}
            )
        if changed:
            for listener in list(self._listeners):
                listener(changed)

    def _put(self, wanted: dict[str, Any], fields: set[str]) -> set[str]:
        changed = {f for f in fields if getattr(CONFIG, f) != wanted[f]}
        with self.lock:
            for name in changed:
                object.__setattr__(CONFIG, name, wanted[name])  # (it's frozen)
        return changed

    # -- for the page --------------------------------------------------------

    def saved(self) -> list[str]:
        """The names of what's saved (and used)."""
        return [] if self.problem else sorted(n for n in self._raw if n in BY_ENV)

    def state(self) -> dict[str, Any]:
        """Every setting for the page. A key's value never leaves: only
        whether there is one."""
        with self.lock:
            rows = [self._row(s) for s in ALL_SETTINGS]
            return {
                "groups": list(GROUPS),
                "settings": rows,
                "problem": self.problem,
                "elsewhere": [
                    {"env": env_name(field), "why": why}
                    for field, why in ELSEWHERE.items()
                ],
            }

    def _row(self, s: Setting) -> dict[str, Any]:
        saved = s.env in self._raw
        environment = getattr(self.environment, s.field)
        value = self._raw[s.env] if saved else environment
        if saved and not self.problem:
            value = s.parse(value)  # (written by hand: "5")
        row = {
            "env": s.env,
            "group": s.group,
            "label": s.label,
            "help": s.help,
            "kind": s.kind,
            "applies": s.applies,
            "least": s.least,
            "most": s.most,
            "choices": list(s.choices),
            "unit": s.unit,
            "saved": saved,
            "from_environment": bool(os.environ.get(s.env)),
        }
        if s.kind == "secret":
            # Which key is sent, and to whom it isn't.
            fits = self._key_fits(self._raw, CONFIG.base_url)
            return row | {
                "in_use": CONFIG.api_key not in ("", "lm-studio"),
                "saved_for": self._raw.get(KEY_SERVER) if saved and not fits else None,
            }
        return row | {
            "value": value,
            "environment": environment,
            # Saved, and not in force before the next start.
            "waiting": not self.problem and getattr(CONFIG, s.field) != value,
        }


def env_name(field: str) -> str:
    """A field's name in the environment, for the ones not in the list."""
    names = {
        "work_dir_setting": "WORK_DIR",
        "mcp_socket_setting": "MCP_SOCKET",
        "mcp_home_setting": "MCP_HOME",
        "mcp_config_path": "MCP_CONFIG",
        "narrator_voices_file": "NARRATOR_VOICES",
    }
    return f"TASKGENIE_{names.get(field, field.upper())}"


def _in_words(errors: str) -> str:
    """Config's errors, with the names the page has for its fields."""
    lines = [line.strip(" -") for line in errors.splitlines()]
    text = ". ".join(line for line in lines if line and line != "Invalid Config:")
    for s in ALL_SETTINGS:
        text = re.sub(rf"\b{re.escape(s.field)}\b", f'"{s.label}"', text)
    return text + "."


SETTINGS = Settings()
SETTINGS.load()
