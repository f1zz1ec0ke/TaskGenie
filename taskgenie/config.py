from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

from dotenv import load_dotenv

# Load .env from cwd at import time so all downstream reads see it
# (TASKGENIE_ENV_FILE: another file; empty: none -- the tests, so a
# developer's .env doesn't change what they test). Set variables win.
_ENV_FILE = os.environ.get("TASKGENIE_ENV_FILE", ".env")
if _ENV_FILE:
    load_dotenv(Path.cwd() / _ENV_FILE, override=False)


def _env(key: str, default: str) -> str:
    return os.environ.get(key, default)


def _env_int(key: str, default: int) -> int:
    raw = os.environ.get(key)
    return int(raw) if raw else default


def _env_float(key: str, default: float) -> float:
    raw = os.environ.get(key)
    return float(raw) if raw else default


_TRUE = frozenset({"1", "true", "yes", "y", "on", "enabled"})
_FALSE = frozenset({"0", "false", "no", "n", "off", "disabled", ""})


def _env_bool(key: str, default: bool) -> bool:
    raw = os.environ.get(key)
    if raw is None:
        return default
    value = raw.strip().lower()
    if value in _TRUE:
        return True
    if value in _FALSE:
        return False
    # ("on" read as false turned vision off, silently.)
    raise ValueError(f"{key}={raw!r}: expected true or false")


def same_server(a: str, b: str) -> bool:
    """Whether two addresses are one server's: scheme, host and port."""

    def server(url: str) -> tuple[str, str | None, int | None]:
        parts = urlparse(url)
        port = parts.port or {"http": 80, "https": 443}.get(parts.scheme)
        return parts.scheme, parts.hostname, port

    try:
        return server(a) == server(b)
    except ValueError:  # (a port that isn't one)
        return False


def api_key_for(base: str) -> str:
    """The environment's API key for the endpoint `base`.

    Priority: TASKGENIE_API_KEY (if set to a real value), for the
    environment's own endpoint (another one, set in the browser, isn't sent
    it) -> OPENAI_API_KEY, only for the endpoint it goes with: OpenAI's own
    API over HTTPS, or the one OPENAI_BASE_URL names (it's a secret: never
    sent to whatever local or LAN server TaskGenie points at, maybe over
    plain HTTP) -> fallback default "lm-studio".
    """
    tg = os.environ.get("TASKGENIE_API_KEY", "").strip()
    if not same_server(base, _resolve_base_url()):
        tg = ""
    if tg and tg != "lm-studio":
        return tg
    openai = os.environ.get("OPENAI_API_KEY", "").strip()
    endpoint = urlparse(base)
    paired = base == os.environ.get("OPENAI_BASE_URL", "").strip()
    official = endpoint.scheme == "https" and endpoint.hostname == "api.openai.com"
    if openai and (paired or official):
        return openai
    # Nothing useful found; keep the original TASKGENIE value or default.
    return tg if tg else "lm-studio"


def _resolve_api_key() -> str:
    return api_key_for(_resolve_base_url())


_DEFAULT_BASE_URL = "http://localhost:1234/v1"


def _resolve_base_url() -> str:
    """Return the best available base URL.

    Priority: TASKGENIE_BASE_URL (if not the default localhost) ->
    OPENAI_BASE_URL -> fallback default.
    """
    tg = os.environ.get("TASKGENIE_BASE_URL", "").strip()
    if tg and tg != _DEFAULT_BASE_URL:
        return tg
    openai = os.environ.get("OPENAI_BASE_URL", "").strip()
    if openai:
        return openai
    return tg if tg else _DEFAULT_BASE_URL


@dataclass(frozen=True)
class Config:
    base_url: str = _resolve_base_url()
    api_key: str = _resolve_api_key()
    model: str = _env("TASKGENIE_MODEL", "")
    ceo_model: str = _env("TASKGENIE_CEO_MODEL", "")
    manager_model: str = _env("TASKGENIE_MANAGER_MODEL", "")
    worker_model: str = _env("TASKGENIE_WORKER_MODEL", "")
    temperature: float = _env_float("TASKGENIE_TEMPERATURE", 0.1)
    # Most tokens one reply may have, thinking included (0 = no limit). A
    # model stuck in a reasoning loop otherwise runs until the context is
    # full: a real run lost 12 minutes of a slot to 177k tokens of it.
    max_output_tokens: int = _env_int("TASKGENIE_MAX_OUTPUT_TOKENS", 32768)
    max_depth: int = _env_int("TASKGENIE_MAX_DEPTH", 8)
    max_turns_per_agent: int = _env_int("TASKGENIE_MAX_TURNS", 1000)
    # Most agents (not counting fired ones) a session may have: a runaway
    # hiring loop's limit. 0 = no limit (hundreds of agents is the point).
    max_agents: int = _env_int("TASKGENIE_MAX_AGENTS", 0)
    # Requests in flight at the model server at once: set it to the
    # server's parallel slots. Everything beyond waits in TaskGenie's own
    # queue, which puts the CEO, managers and system calls first (see
    # taskgenie/scheduler.py) -- the server's own queue would serve them
    # behind every worker that asked earlier.
    max_concurrent_llm: int = _env_int("TASKGENIE_MAX_CONCURRENT_LLM", 2)
    # Slots only the CEO / managers / system calls may use, so a lead never
    # waits for a worker's reply to finish. -1 = a quarter of the slots
    # (8 slots -> 2). Must be fewer than max_concurrent_llm.
    priority_slots: int = _env_int("TASKGENIE_PRIORITY_SLOTS", -1)
    # Sessions `taskgenie --serve` runs at once (they share the model queue).
    max_sessions: int = _env_int("TASKGENIE_MAX_SESSIONS", 3)
    # Most system calls (Archivist compactions) running at once, so a burst
    # of compactions can't take over the priority slots.
    max_concurrent_system_llm: int = _env_int("TASKGENIE_MAX_CONCURRENT_SYSTEM_LLM", 1)
    exec_timeout_seconds: int = _env_int("TASKGENIE_EXEC_TIMEOUT", 600)
    # How many snippets run at once, across every session. (What they may
    # use together -- memory, processes -- is the runner container's limit:
    # TASKGENIE_RUNNER_MEMORY / TASKGENIE_RUNNER_PIDS in compose.yaml.)
    exec_concurrency: int = _env_int(
        "TASKGENIE_EXEC_CONCURRENCY", max(2, min(8, os.cpu_count() or 4))
    )
    # Background jobs (start_job): a worker's server / database / long test
    # run that keeps going between snippets. Every job ends when its
    # agent's run does, on a pause, at shutdown, and at this lifetime. They
    # hold no TASKGENIE_EXEC_CONCURRENCY slot; these caps are their own.
    job_max_seconds: int = _env_int("TASKGENIE_JOB_MAX_SECONDS", 4 * 3600)
    jobs_per_agent: int = _env_int("TASKGENIE_JOBS_PER_AGENT", 3)
    jobs_total: int = _env_int("TASKGENIE_JOBS_TOTAL", 16)
    # The runner's socket (taskgenie/execd.py): agents' code and MCP servers
    # run only there, in a container of their own. compose.yaml sets it;
    # without it nothing an agent wrote runs.
    exec_socket: str = _env("TASKGENIE_EXEC_SOCKET", "")
    # MCP servers' runner (compose.yaml's mcp service: apart from agents'
    # code), and the folder their homes are in, there. Default: the
    # agents' runner, and the work folder.
    mcp_socket_setting: str = _env("TASKGENIE_MCP_SOCKET", "")
    mcp_home_setting: str = _env("TASKGENIE_MCP_HOME", "")
    # Snippets can run a real headless browser (Python Playwright with
    # Chromium): workers are told to test web pages in it. The container
    # image built with WITH_BROWSER=true sets it.
    exec_browser: bool = _env_bool("TASKGENIE_EXEC_BROWSER", False)
    # The model takes pictures: agents get `view_image` (screenshots, charts
    # and art come back as the tool's result). Turn it off for a text-only
    # model, which refuses a request with a picture in it.
    vision: bool = _env_bool("TASKGENIE_VISION", True)
    # Who narrates new sessions (taskgenie/voices.py): a voice ("cynic"),
    # "surprise" (one at random), or two for a duo ("sports+nature").
    narrator_style: str = _env("TASKGENIE_NARRATOR_STYLE", "cynic")
    # A JSON file of more voices: {"id": {"name", "blurb", "style"}}.
    narrator_voices_file: str = _env("TASKGENIE_NARRATOR_VOICES", "")
    # Tokens a narrator voice's conversation may use: at 80% its older turns
    # condense to the lines said in them (it keeps the whole story, not the
    # details). Never more than TASKGENIE_CTX_WINDOW.
    narrator_context_tokens: int = _env_int("TASKGENIE_NARRATOR_CONTEXT", 262144)
    mcp_call_timeout_seconds: int = _env_int("TASKGENIE_MCP_CALL_TIMEOUT", 60)
    # How long an MCP server may take to start and answer: a first start may
    # download it (npx, uvx), and TaskGenie's own start waits for it.
    mcp_connect_timeout_seconds: int = _env_int("TASKGENIE_MCP_CONNECT_TIMEOUT", 120)
    # Context-window management knobs (see taskgenie/context.py + archivist.py).
    # Default ctx_window matches Claude 3.5+ / many local models; smaller
    # models should override via TASKGENIE_CTX_WINDOW.
    ctx_window_tokens: int = _env_int("TASKGENIE_CTX_WINDOW", 128000)
    compact_at_pct: float = _env_float("TASKGENIE_COMPACT_AT_PCT", 0.8)
    compact_keep_recent: int = _env_int("TASKGENIE_COMPACT_KEEP_RECENT", 3)
    # An agent given a new task with this many tokens of history from its
    # earlier ones (or a quarter of the window, if that's less) compacts it
    # before it starts, instead of carrying it until the window fills up in
    # the middle of the new task. 0: only at compact_at_pct.
    compact_between_tasks_tokens: int = _env_int(
        "TASKGENIE_COMPACT_BETWEEN_TASKS_TOKENS", 40000
    )
    # Send the model's reasoning back with each assistant turn (under the
    # field the server sent it in). Templates that keep earlier turns'
    # thinking need it; turn off for an API that rejects the field.
    resend_reasoning: bool = _env_bool("TASKGENIE_RESEND_REASONING", True)
    # Save the session this often while a CEO turn runs (0 = only between
    # turns). At scale one turn is the whole job: without these saves a
    # crash mid-turn loses all of it. Only agents that changed are written.
    autosave_seconds: float = _env_float("TASKGENIE_AUTOSAVE_SECONDS", 30.0)
    # The workspace's history: the harness commits it (git, in the data dir)
    # each time a worker's run ends; agents read and restore from it.
    workspace_versions: bool = _env_bool("TASKGENIE_WORKSPACE_VERSIONS", True)
    # Memory for the files search_workspace has read (compressed, all
    # sessions together): a file is read again only once it changed.
    search_cache_mb: int = _env_int("TASKGENIE_SEARCH_CACHE_MB", 512)
    # The request field that names an agent's conversation (session/agent),
    # for engines that keep a cache per conversation by id ("" = don't send
    # one). Engines that match prompt prefixes (llama.cpp, vLLM) ignore it.
    conversation_field: str = _env("TASKGENIE_CONVERSATION_FIELD", "user")
    # Seconds to wait for one model request (to the first streamed piece,
    # and between pieces). A 1M-token prompt read cold takes minutes.
    request_timeout_seconds: float = _env_float("TASKGENIE_REQUEST_TIMEOUT", 600.0)
    # How long a model call keeps retrying while the server is down
    # (restarting, reloading a model, out of memory) before its agent's run
    # fails. Meanwhile one call at a time probes the server.
    llm_retry_seconds: float = _env_float("TASKGENIE_LLM_RETRY_SECONDS", 600.0)
    dump_tool_output_above_bytes: int = _env_int("TASKGENIE_DUMP_OVER_BYTES", 131072)
    data_dir: str = _env("TASKGENIE_DATA_DIR", ".taskgenie")
    # What agents' code shares with TaskGenie besides the projects: their
    # scratch folders, the sessions' homes, download caches. The runner
    # mounts it; TaskGenie's own data (data_dir) it never sees. Default: in
    # the data folder.
    work_dir_setting: str = _env("TASKGENIE_WORK_DIR", "")
    mcp_config_path: str = _env("TASKGENIE_MCP_CONFIG", "./mcp.json")
    # Token budget tracking.
    max_session_tokens: int = _env_int("TASKGENIE_MAX_SESSION_TOKENS", 0)
    token_cost_per_million: float = _env_float("TASKGENIE_TOKEN_COST_PER_MILLION", 0.0)
    # Logging.
    log_level: str = _env("TASKGENIE_LOG_LEVEL", "WARNING")
    # Headless (no web UI, no interactive prompts -- CI / scripting).
    headless: bool = _env_bool("TASKGENIE_HEADLESS", False)
    # Stream agent LLM replies so the web UI can show them as they're
    # generated. Turn off for servers whose streaming is broken.
    stream: bool = _env_bool("TASKGENIE_STREAM", True)
    # Story Mode: periodic narration of the run (an extra LLM call roughly
    # every 30s, never in a worker's place -- see scheduler).
    narrator: bool = _env_bool("TASKGENIE_NARRATOR", True)
    # Web UI. 127.0.0.1 = this machine only; 0.0.0.0 = reachable from your
    # LAN / VPN (still token-protected and limited to web_allowed_networks).
    web_host: str = _env("TASKGENIE_WEB_HOST", "127.0.0.1")
    web_port: int = _env_int("TASKGENIE_WEB_PORT", 8765)
    # Access token. Empty = generate one on first run and keep it in
    # <data_dir>/web_token so bookmarks (e.g. on a phone) keep working.
    web_token: str = _env("TASKGENIE_WEB_TOKEN", "")
    web_open_browser: bool = _env_bool("TASKGENIE_WEB_OPEN_BROWSER", True)
    # Comma-separated CIDRs allowed to connect. "private" = loopback,
    # RFC 1918, CGNAT/Tailscale (100.64.0.0/10), link-local, IPv6 ULA.
    web_allowed_networks: str = _env("TASKGENIE_WEB_ALLOWED_NETWORKS", "private")
    # Optional TLS (e.g. certificates from mkcert). Browsers only allow
    # notifications on HTTPS pages or localhost.
    # Where your phone reaches this TaskGenie (comma-separated): in Docker
    # the server only sees the container's own addresses, so pairing a
    # phone needs the address you published the port on (README: On your
    # phone), e.g. http://100.64.1.2:8765.
    public_url: str = _env("TASKGENIE_PUBLIC_URL", "")
    web_cert: str = _env("TASKGENIE_WEB_CERT", "")
    web_key: str = _env("TASKGENIE_WEB_KEY", "")

    def __post_init__(self) -> None:
        errors: list[str] = []
        if not (0.0 <= self.compact_at_pct <= 1.0):
            errors.append(
                f"compact_at_pct must be between 0.0 and 1.0, got {self.compact_at_pct}"
            )
        if self.max_depth < 1:
            errors.append(f"max_depth must be >= 1, got {self.max_depth}")
        if self.request_timeout_seconds <= 0:
            errors.append(
                f"request_timeout_seconds must be > 0, got {self.request_timeout_seconds}"
            )
        if self.max_turns_per_agent < 1:
            errors.append(
                f"max_turns_per_agent must be >= 1, got {self.max_turns_per_agent}"
            )
        if self.search_cache_mb < 0:
            raise ValueError(
                f"search_cache_mb must be >= 0, got {self.search_cache_mb}"
            )
        if self.max_concurrent_llm < 1:
            errors.append(
                f"max_concurrent_llm must be >= 1, got {self.max_concurrent_llm}"
            )
        if not (-1 <= self.priority_slots < self.max_concurrent_llm):
            errors.append(
                f"priority_slots must be -1 (auto) or between 0 and "
                f"max_concurrent_llm - 1 ({self.max_concurrent_llm - 1}), "
                f"got {self.priority_slots}"
            )
        if self.max_sessions < 1:
            errors.append(f"max_sessions must be >= 1, got {self.max_sessions}")
        if self.max_concurrent_system_llm < 1:
            errors.append(
                f"max_concurrent_system_llm must be >= 1, got {self.max_concurrent_system_llm}"
            )
        if self.exec_timeout_seconds < 1:
            errors.append(
                f"exec_timeout_seconds must be >= 1, got {self.exec_timeout_seconds}"
            )
        if self.job_max_seconds < 1:
            errors.append(f"job_max_seconds must be >= 1, got {self.job_max_seconds}")
        if self.jobs_per_agent < 0 or self.jobs_total < 0:
            errors.append("jobs_per_agent and jobs_total must be >= 0 (0 = no jobs)")
        if self.ctx_window_tokens < 1000:
            errors.append(
                f"ctx_window_tokens must be >= 1000, got {self.ctx_window_tokens}"
            )
        if self.autosave_seconds < 0:
            errors.append(
                f"autosave_seconds must be >= 0 (0 = off), got {self.autosave_seconds}"
            )
        if self.mcp_connect_timeout_seconds < 1:
            errors.append(
                "mcp_connect_timeout_seconds must be >= 1, "
                f"got {self.mcp_connect_timeout_seconds}"
            )
        if self.dump_tool_output_above_bytes < 0:
            errors.append(
                f"dump_tool_output_above_bytes must be >= 0, got {self.dump_tool_output_above_bytes}"
            )
        if not (0.0 <= self.temperature <= 2.0):
            errors.append(
                f"temperature must be between 0.0 and 2.0, got {self.temperature}"
            )
        if not (0 < self.web_port < 65536):
            errors.append(f"web_port must be between 1 and 65535, got {self.web_port}")
        if bool(self.web_cert) != bool(self.web_key):
            errors.append("web_cert and web_key must be set together")
        if self.compact_between_tasks_tokens < 0:
            errors.append(
                "compact_between_tasks_tokens must be >= 0, got "
                f"{self.compact_between_tasks_tokens}"
            )
        if self.compact_keep_recent < 1:
            errors.append(
                f"compact_keep_recent must be >= 1, got {self.compact_keep_recent}"
            )
        if errors:
            raise ValueError(
                "Invalid Config:\n" + "\n".join(f"  - {e}" for e in errors)
            )

    @property
    def reserved_priority_slots(self) -> int:
        if self.priority_slots >= 0:
            return self.priority_slots
        return min(self.max_concurrent_llm // 4, self.max_concurrent_llm - 1)

    @property
    def sessions_dir(self) -> Path:
        return Path(self.data_dir) / "sessions"

    @property
    def scratch_dir(self) -> Path:
        # (Where an agent outside any session has its scratch: work.scratch_for.)
        return self.work_dir / "scratch"

    @property
    def work_dir(self) -> Path:
        return Path(self.work_dir_setting or Path(self.data_dir) / "work")

    @property
    def mcp_socket(self) -> str:
        return self.mcp_socket_setting or self.exec_socket

    @property
    def mcp_home(self) -> Path:
        return Path(self.mcp_home_setting or self.work_dir / "mcp")

    @property
    def cache_dir(self) -> Path:
        """Download caches every session's snippets share (pip, npm, uv)."""
        return self.work_dir / "cache"


CONFIG = Config()


def setup_logging(level: str = "WARNING") -> None:
    """Configure logging for TaskGenie. Called once at startup."""
    logging.basicConfig(
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    set_log_level(level)
    # Quiet down noisy libraries
    logging.getLogger("openai").setLevel(logging.WARNING)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpx2").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)


def set_log_level(level: str) -> None:
    logging.getLogger().setLevel(getattr(logging, level.upper(), logging.WARNING))


# What was saved in the browser goes on top of the environment, now: other
# modules take values from CONFIG as they're imported. (It imports this one,
# so it comes last.)
import taskgenie.settings  # noqa: F401
