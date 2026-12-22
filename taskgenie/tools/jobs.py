"""Background jobs: `start_job`, `job_status`, `stop_job`.

A snippet stops everything it started when it returns. A job is for what
must keep running between an agent's calls: a dev server it then tests
against, a database, a simulator, a test run longer than a snippet may be.

A job is the runner's client (`work.runner_argv`: the same `python -I`
client, scrubbed environment, uid and supervisor as a snippet) that
TaskGenie keeps running, in a process group of its own, its output going
straight into a log file in the agent's scratch. Killing that client closes
its connection, and the runner's supervisor then kills everything the job
started -- so every way a job ends is "kill the client":

- its agent's run ends, however (`Agent.run`: done, fired, cancelled);
- its session pauses (`Agent._checkpoint`), stops or ends (runs end), and
  TaskGenie shuts down (`stop_all`, and at exit);
- it reaches TASKGENIE_JOB_MAX_SECONDS, or its log passes 64 MB (the reaper
  thread: it doesn't depend on any session's loop);
- the agent stops it, or it exits by itself.

Jobs hold no exec slot (TASKGENIE_EXEC_CONCURRENCY is for snippets that wait
their turn: a server holding one for hours would starve them); the number of
jobs is capped on its own, per agent and overall.

Everything is thread-safe: jobs belong to many sessions, each on its own
loop. Nothing here is awaited on a session's loop except `asyncio.sleep` and
`to_thread`.
"""

from __future__ import annotations

import asyncio
import atexit
import logging
import os
import subprocess
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from taskgenie.config import CONFIG
from taskgenie.tools import work
from taskgenie.tools.registry import REGISTRY

logger = logging.getLogger(__name__)

# A job's log is capped: past this the job is stopped (a server printing in
# a loop would fill the disk the sessions share).
LOG_KILL_BYTES = 64 * 1024 * 1024
# What job_status reads at most from the end of the log, and shows.
_TAIL_READ_BYTES = 256 * 1024
_TAIL_SHOW_CHARS = 24_000
_DEFAULT_LINES = 30
_MAX_LINES = 300
# Ended jobs an agent keeps listed (their last output stays readable).
_KEEP_ENDED = 8

PAUSE_REASON = (
    "stopped by a pause of the session (jobs don't survive a pause: start it again)"
)
RUN_END_REASON = "stopped when your run ended (a job lives only as long as your run)"
SHUTDOWN_REASON = "stopped when TaskGenie shut down"


@dataclass
class Job:
    id: str
    agent_id: str
    name: str
    command: str
    log_rel: str
    log_path: Path
    base: Path
    started: float
    deadline: float
    proc: subprocess.Popen[bytes] | None = None
    log_fd: int = -1
    ended: float | None = None
    exit_code: int | None = None
    stopped_by: str | None = None
    lock: threading.Lock = field(default_factory=threading.Lock)
    # Its span in the workspace's history (versions.CodeRun): what changes
    # while it runs is its agent's.
    code_run: Any = None

    def running(self) -> bool:
        return self.ended is None and self.stopped_by is None


_LOCK = threading.RLock()
_JOBS: dict[str, Job] = {}
_reaper: threading.Thread | None = None


def _reap(job: Job) -> bool:
    """Note that the job's client has exited (call with `_LOCK` held).
    True if it has."""
    if job.ended is not None:
        return True
    proc = job.proc
    if proc is None:
        return False
    code = proc.poll()
    if code is None:
        return False
    job.ended = time.monotonic()
    job.exit_code = code
    if job.code_run is not None:
        job.code_run.ended()
    if job.log_fd >= 0:
        try:
            os.close(job.log_fd)
        except OSError:
            pass
        job.log_fd = -1
    return True


def _kill(job: Job, reason: str) -> None:
    """Kill the job's client (its process group): the runner ends the run
    and everything it started. The first reason stays. Call with `_LOCK`."""
    if _reap(job):
        return
    if job.stopped_by is None:
        job.stopped_by = reason
    proc = job.proc
    if proc is None:  # being started: `_start_job` checks `stopped_by` after
        return
    # (poll() was None just now and nobody else reaps: the pid isn't reused.)
    try:
        os.killpg(proc.pid, 9)
    except OSError:
        try:
            proc.kill()
        except ProcessLookupError:
            pass


def _running(agent_id: str | None = None) -> list[Job]:
    with _LOCK:
        return [
            j
            for j in _JOBS.values()
            if not _reap(j)
            and j.stopped_by is None
            and (agent_id is None or j.agent_id == agent_id)
        ]


def stop_agent(agent_id: str, reason: str = RUN_END_REASON) -> int:
    """Stop every job of an agent (its run ended, it's fired, the session
    paused). Returns how many were running. Thread-safe; doesn't wait."""
    with _LOCK:
        jobs = _running(agent_id)
        for j in jobs:
            _kill(j, reason)
        return len(jobs)


def stop_all(reason: str = SHUTDOWN_REASON, wait: float = 5.0) -> int:
    """Stop every job of every session, and wait (a little) for the
    clients to exit."""
    with _LOCK:
        jobs = _running()
        for j in jobs:
            _kill(j, reason)
    end = time.monotonic() + wait
    for j in jobs:
        proc = j.proc
        if proc is None:
            continue
        try:
            proc.wait(timeout=max(0.0, end - time.monotonic()))
        except subprocess.TimeoutExpired:
            pass
    with _LOCK:
        for j in jobs:
            _reap(j)
    return len(jobs)


atexit.register(lambda: stop_all("stopped when TaskGenie exited", wait=2.0))


def _reaper_loop() -> None:
    while True:
        time.sleep(1.0)
        try:
            now = time.monotonic()
            with _LOCK:
                for j in list(_JOBS.values()):
                    if _reap(j):
                        continue
                    if now >= j.deadline:
                        _kill(
                            j,
                            "stopped at its maximum lifetime of "
                            f"{work._duration(CONFIG.job_max_seconds)} "
                            "(TASKGENIE_JOB_MAX_SECONDS): start it again if needed",
                        )
                    elif j.log_fd >= 0 and os.fstat(j.log_fd).st_size > LOG_KILL_BYTES:
                        _kill(
                            j,
                            f"stopped: its log passed {LOG_KILL_BYTES // (1024 * 1024)} MB "
                            "(print less, or send the noise to /dev/null)",
                        )
        except Exception:  # the thread must not die: jobs would outlive their limits
            logger.exception("job reaper")


def _ensure_reaper() -> None:
    global _reaper
    with _LOCK:
        if _reaper is None or not _reaper.is_alive():
            _reaper = threading.Thread(
                target=_reaper_loop, name="taskgenie-job-reaper", daemon=True
            )
            _reaper.start()


def _agent_key(agent: Any) -> str:
    return str(getattr(agent, "id", None) or getattr(agent, "name", "agent"))


def _runtime(job: Job) -> str:
    end = job.ended if job.ended is not None else time.monotonic()
    secs = max(0, int(end - job.started))
    return work._duration(secs) if secs >= 60 else f"{secs} s"


def _state(job: Job) -> str:
    with _LOCK:
        _reap(job)
        if job.ended is None and job.stopped_by is None:
            left = max(0, int(job.deadline - time.monotonic()))
            return (
                f"RUNNING for {_runtime(job)} (stopped automatically in "
                f"{work._duration(left) if left >= 60 else f'{left} s'} at the latest)"
            )
        if job.stopped_by:
            return f"STOPPED after {_runtime(job)}: {job.stopped_by}"
        return f"EXITED with code {job.exit_code} after {_runtime(job)}"


def _tail(job: Job, lines: int) -> tuple[str, int]:
    """The last `lines` lines of the job's log, and the log's size."""
    try:
        fd = work._safe_open(job.log_path, job.base, os.O_RDONLY)
    except OSError as e:
        return f"(the log can't be read: {e})", 0
    try:
        size = os.fstat(fd).st_size
        start = max(0, size - _TAIL_READ_BYTES)
        data = os.pread(fd, size - start, start)
    finally:
        os.close(fd)
    text = data.decode("utf-8", errors="replace")
    rows = text.splitlines()
    if start > 0:
        rows = rows[1:]  # (the first is probably cut)
    shown = "\n".join(rows[-lines:]) if lines > 0 else ""
    if len(shown) > _TAIL_SHOW_CHARS:
        shown = "[...]" + shown[-_TAIL_SHOW_CHARS:]
    return shown, size


def _describe(job: Job, lines: int) -> str:
    tail, size = _tail(job, lines)
    head = f'job {job.id} "{job.name}": {_state(job)}\ncommand: {job.command}\n'
    head += f"log: {job.log_rel} in your scratch ({size:,} bytes; read_file it, or tail/grep it in exec_code)\n"
    if lines <= 0:
        return head.rstrip()
    return head + f"--- last {lines} lines of output ---\n{tail or '(no output yet)'}"


def _mine(agent: Any, job_id: Any) -> Job | str:
    with _LOCK:
        job = _JOBS.get(str(job_id))
    if job is None or job.agent_id != _agent_key(agent):
        return (
            f"[error] you have no job {job_id!r} (job_status with no job_id lists "
            "yours). Jobs don't survive the end of your run, a pause or a restart "
            "of TaskGenie: start it again with start_job."
        )
    return job


def _prune(agent_id: str) -> None:
    with _LOCK:
        ended = [j for j in _JOBS.values() if j.agent_id == agent_id and _reap(j)]
        ended.sort(key=lambda j: j.ended or 0.0)
        for j in ended[: max(0, len(ended) - _KEEP_ENDED)]:
            del _JOBS[j.id]


def _int_lines(args: dict[str, Any], default: int) -> int:
    try:
        n = int(args.get("lines", default))
    except (TypeError, ValueError):
        return default
    return max(0, min(n, _MAX_LINES))


_START_JOB_SCHEMA = {
    "type": "function",
    "function": {
        "name": "start_job",
        "description": (
            "Start a Python or shell command as a BACKGROUND JOB: it keeps running "
            "after this call returns, between your other tool calls. Returns a "
            "job_id at once. Use it for what exec_code / exec_workspace can't do "
            "because they stop everything they started when they return: a dev "
            "server or database you then test against from the next snippet "
            "(curl / requests to localhost), a simulator, a watcher, or a test "
            "run longer than a snippet may take. For anything that finishes "
            "within a snippet's limit, use exec_code / exec_workspace instead: "
            "you get its output directly.\n\n"
            "The job runs like a snippet (same container, user, scrubbed "
            "environment; $TASKGENIE_WORKSPACE / $TASKGENIE_SCRATCH are set) "
            "with its output (stdout and stderr together) in a log file in your "
            "scratch. Check on it with job_status (running or exit code, run "
            "time, the end of its output); end it with stop_job.\n\n"
            "Limits and failure modes:\n"
            "1. A job lives only as long as YOUR RUN: when you finish "
            "(complete / report a blocker), are fired, or the session is paused "
            "or stopped, it is stopped. Run your tests while you still hold the "
            "job, and stop it yourself when done. After a pause, job_status says "
            "it was stopped: start it again.\n"
            f"2. At most {CONFIG.jobs_per_agent} jobs at once per agent "
            f"({CONFIG.jobs_total} across all agents), and each is stopped after "
            f"{work._duration(CONFIG.job_max_seconds)}. If the cap refuses you, "
            "stop one you don't need (job_status lists yours), or wait.\n"
            "2b. A job's output is capped at 64 MB (it is stopped past that): "
            "don't print in a tight loop.\n"
            "3. A server needs a moment to start: poll with a short snippet "
            "(retry curl in a loop for a few seconds) instead of testing at "
            "once; if it never answers, read the log with job_status. A job "
            "that fails to start at all shows up as EXITED with its error.\n"
            "4. No stdin (a command that waits for input gets end-of-file). "
            "Bind servers to 127.0.0.1 / localhost and use the port the job "
            "prints: another agent's job may already have a port."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "language": {
                    "type": "string",
                    "enum": ["python", "shell"],
                    "description": "Optional: guessed from the code when left out.",
                },
                "code": {
                    "type": "string",
                    "description": "The program or shell command to run, e.g. "
                    "'python app.py' or 'npm run dev -- --port 5173'.",
                },
                "where": {
                    "type": "string",
                    "enum": ["workspace", "scratch"],
                    "description": "The folder it runs in (default workspace, "
                    "as exec_workspace; scratch as exec_code).",
                },
                "name": {
                    "type": "string",
                    "description": "Optional short label, shown by job_status.",
                },
            },
            "required": ["code"],
        },
    },
}

_JOB_STATUS_SCHEMA = {
    "type": "function",
    "function": {
        "name": "job_status",
        "description": (
            "Check on a background job (see start_job): whether it is RUNNING, "
            "EXITED (with its exit code) or STOPPED (by you, by a pause, by its "
            "maximum lifetime, ...), how long it ran, and the last lines of its "
            "output. With no job_id it lists all your jobs, one line each.\n\n"
            "`lines` (default 30, up to 300) is how much of the end of the output "
            "to show. For more, the log is a file in your scratch (its path is "
            "in the result): read_file it (up to 4 MB), or use exec_code with "
            "grep / head / tail on it. If the job is not found, it ended with "
            "your run, a pause or a restart: start it again with start_job."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "job_id": {"type": "string", "description": "From start_job."},
                "lines": {
                    "type": "integer",
                    "description": "Lines of output to show from the end "
                    f"(default {_DEFAULT_LINES}, max {_MAX_LINES}; 0 = none).",
                },
            },
        },
    },
}

_STOP_JOB_SCHEMA = {
    "type": "function",
    "function": {
        "name": "stop_job",
        "description": (
            "Stop a background job (see start_job) and everything it started, "
            "and get its final output. Do this when you no longer need it: "
            "running jobs count against your limit. Stopping a job that "
            "already ended just reports how it ended."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "job_id": {"type": "string", "description": "From start_job."},
            },
            "required": ["job_id"],
        },
    },
}


async def _start_job(agent: Any, args: dict[str, Any]) -> str:
    label = "start_job"
    if not CONFIG.exec_socket:
        return f"[{label} error] {work.NO_RUNNER}"
    if CONFIG.jobs_per_agent < 1 or CONFIG.jobs_total < 1:
        return f"[{label} error] background jobs are turned off here"
    code = args.get("code")
    if not isinstance(code, str) or not code.strip():
        return f"[{label} error] `code` is the command or program to run"
    where = args.get("where") or "workspace"
    if where == "workspace":
        cwd: Path | str = work._workspace_or_error(agent)
        if isinstance(cwd, str):
            return cwd
        cwd = str(cwd)
    elif where == "scratch":
        cwd = str(agent.scratch_dir)
    else:
        return f"[{label} error] where is 'workspace' or 'scratch', not {where!r}"
    language = args.get("language") or work._guess_language(code)
    argv = work._resolve_argv(language, code)
    if argv is None:
        return f"[{label} error] no interpreter found for language={language!r}"

    me = _agent_key(agent)
    _prune(me)
    job_id = f"j{uuid.uuid4().hex[:6]}"
    base = Path(agent.scratch_dir)
    log_rel = f".jobs/{job_id}.log"
    name = (
        " ".join(str(args.get("name") or "").split())[:60]
        or code.strip().splitlines()[0][:60]
    )
    now = time.monotonic()
    job = Job(
        id=job_id,
        agent_id=me,
        name=name,
        command=code.strip().replace("\n", " ; ")[:200],
        log_rel=log_rel,
        log_path=work._safe_path(str(base), log_rel),
        base=base,
        started=now,
        deadline=now + CONFIG.job_max_seconds,
    )
    # Reserve the place first (the caps are checked and the job registered
    # under one lock), so two starts at once can't both pass.
    with _LOCK:
        mine = _running(me)
        if len(mine) >= CONFIG.jobs_per_agent:
            ids = ", ".join(j.id for j in mine)
            return (
                f"[{label} refused] you already have {len(mine)} jobs running "
                f"({ids}); the limit is {CONFIG.jobs_per_agent} per agent. "
                "stop_job one you don't need, then start this one."
            )
        if len(_running()) >= CONFIG.jobs_total:
            return (
                f"[{label} refused] {CONFIG.jobs_total} jobs are running across "
                "all agents (the limit). Wait a while and try again, or work "
                "with exec_code / exec_workspace."
            )
        _JOBS[job_id] = job
    try:
        # Long code goes by file, like a long snippet (kept for the job).
        if len(code.encode("utf-8")) > work._ARGV_CODE_LIMIT:
            ext = ".py" if language == "python" else ".sh"
            script = work._safe_path(str(base), f".jobs/{job_id}{ext}")
            await asyncio.to_thread(work._make_parents, script, base)
            await asyncio.to_thread(work._write_text_safe, script, base, code, "create")
            argv = work._resolve_file_argv(language, str(script)) or argv
        await asyncio.to_thread(work._make_parents, job.log_path, base)
        job.log_fd = await asyncio.to_thread(
            work._safe_open,
            job.log_path,
            base,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_APPEND,
            0o644,
        )
        home = work.session_home(agent) if getattr(agent, "scratch_dir", None) else None
        env = work._scrubbed_env(agent)
        full = work.runner_argv(cwd, argv, home)
        versions = getattr(getattr(agent, "org", None), "versions", None)
        if versions is not None:
            job.code_run = versions.code_started(agent, code)
        # (The runner's client, as a snippet's. Not in a thread: cancelled while
        # it started there, nobody would hold the process, to stop it.)
        job.proc = subprocess.Popen(  # noqa: ASYNC220
            full,
            cwd="/",
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=job.log_fd,
            stderr=job.log_fd,
            start_new_session=True,
        )
    except BaseException as e:
        with _LOCK:
            if job.proc is None:
                if job.code_run is not None:
                    job.code_run.ended()
                if job.log_fd >= 0:
                    os.close(job.log_fd)
                    job.log_fd = -1
                _JOBS.pop(job_id, None)
        if isinstance(e, asyncio.CancelledError):
            raise
        return f"[{label} error] {type(e).__name__}: {e}"
    _ensure_reaper()
    with _LOCK:
        if job.stopped_by is not None:  # stopped while it was being started
            _kill(job, job.stopped_by)
    # Gone at once (the runner is down, a typo)? Say so now.
    for _ in range(5):
        await asyncio.sleep(0.1)
        with _LOCK:
            if _reap(job):
                break
    text = _describe(job, 20)
    if job.running():
        return f"started.\n{text}"
    return f"[{label}] the job already ended:\n{text}"


async def _job_status(agent: Any, args: dict[str, Any]) -> str:
    job_id = args.get("job_id")
    lines = _int_lines(args, _DEFAULT_LINES)
    if not job_id:
        me = _agent_key(agent)
        with _LOCK:
            mine = [j for j in _JOBS.values() if j.agent_id == me]
        if not mine:
            return "You have no jobs (start_job starts one)."
        return "\n".join(
            f'{j.id} "{j.name}": {_state(j)}'
            for j in sorted(mine, key=lambda j: j.started)
        )
    job = _mine(agent, job_id)
    if isinstance(job, str):
        return job
    return await asyncio.to_thread(_describe, job, lines)


async def _stop_job(agent: Any, args: dict[str, Any]) -> str:
    job = _mine(agent, args.get("job_id"))
    if isinstance(job, str):
        return job
    with _LOCK:
        _kill(job, "stopped by you (stop_job)")
        proc = job.proc
    if proc is not None:
        try:
            await asyncio.wait_for(asyncio.to_thread(proc.wait), 10)
        except TimeoutError:
            logger.warning("job %s client still alive after the kill", job.id)
    with _LOCK:
        _reap(job)
    return await asyncio.to_thread(_describe, job, 20)


def register_job_tools() -> None:
    REGISTRY.register(
        _START_JOB_SCHEMA, kind="work", version="1.0", dispatcher=_start_job
    )
    REGISTRY.register(
        _JOB_STATUS_SCHEMA, kind="work", version="1.0", dispatcher=_job_status
    )
    REGISTRY.register(
        _STOP_JOB_SCHEMA, kind="work", version="1.0", dispatcher=_stop_job
    )


register_job_tools()
