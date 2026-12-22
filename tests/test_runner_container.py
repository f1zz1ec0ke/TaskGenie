"""The runner (taskgenie/execd.py): agents' code and MCP servers run only
there, in a container of its own; and TaskGenie's file handling in the
folders that container shares (the workspace, scratch), which agents' code
can change under it at any time.

The tests start a runner of their own (tests/__init__.py).
Run: python -m tests.test_runner_container
"""

from __future__ import annotations

import asyncio
import json
import os
import select
import signal
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from taskgenie import execd
from taskgenie.config import CONFIG
from taskgenie.org import current_org
from taskgenie.session import Session
from taskgenie.tools import work
from tests import RUNNER_SOCKET
from tests.test_web_ui import isolated


def _client(
    *argv: str, cwd: str = "/tmp", **kw: Any
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            sys.executable,
            "-I",
            execd.__file__,
            "run",
            "--socket",
            RUNNER_SOCKET,
            "--cwd",
            cwd,
            "--",
            *argv,
        ],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
        **kw,
    )


def _running(pattern: str) -> bool:
    return (
        subprocess.run(
            ["pgrep", "-f", pattern], capture_output=True, check=False
        ).returncode
        == 0
    )


def test_the_runner_runs_and_ends_everything() -> None:
    r = _client("sh", "-c", "echo out; echo err >&2; exit 3")
    assert (r.stdout, r.returncode) == ("out\n", 3) and "err" in r.stderr, r
    r = _client("sh", "-c", "kill -TERM $$")
    assert r.returncode == -signal.SIGTERM, r  # killed by a signal: so is the client
    r = _client("cat", input="typed")
    assert r.stdout == "typed", r
    cwd = tempfile.mkdtemp() + "/made/here"
    assert _client("pwd", cwd=cwd).stdout.strip() == cwd
    r = _client("sh", "-c", "echo $ONLY_HERE", env={**os.environ, "ONLY_HERE": "yes"})
    assert r.stdout.strip() == "yes", r
    # What it leaves running: stopped after a moment, and the client says so.
    started = time.monotonic()
    r = _client(
        "sh", "-c", "sleep 311 & setsid sleep 312 >/dev/null 2>&1 </dev/null & echo up"
    )
    assert time.monotonic() - started < 10 and r.returncode == 0, r
    assert "2 process(es) running in the background" in r.stderr, r.stderr
    assert not _running("sleep 31[12]")
    # The client killed (a timeout, a cancelled call): everything stops.
    proc = subprocess.Popen(
        [
            sys.executable,
            "-I",
            execd.__file__,
            "run",
            "--socket",
            RUNNER_SOCKET,
            "--cwd",
            "/tmp",
            "--",
            "sh",
            "-c",
            "sleep 313 & setsid sleep 314 & sleep 315",
        ],
    )
    time.sleep(1)
    assert _running("sleep 31[345]")
    proc.kill()
    proc.wait()
    for _ in range(50):
        if not _running("sleep 31[345]"):
            break
        time.sleep(0.1)
    assert not _running("sleep 31[345]"), "the run outlived its client"
    r = _client("cat", "/proc/self/oom_score_adj")
    assert r.stdout.strip() == "1000", r  # out of memory: snippets go first
    r = _client("no-such-program-xyz")
    assert r.returncode == 127 and "No such file" in r.stderr, r
    print("[the_runner_runs_and_ends_everything] OK")


def test_without_a_runner_nothing_runs() -> None:
    r = subprocess.run(
        [
            sys.executable,
            "-I",
            execd.__file__,
            "run",
            "--socket",
            "/nonexistent.sock",
            "--cwd",
            "/tmp",
            "--",
            "true",
        ],
        capture_output=True,
        check=False,
        text=True,
        timeout=30,
    )
    assert r.returncode == 125 and "isn't answering" in r.stderr, r
    assert execd.ping(RUNNER_SOCKET) is None
    assert execd.ping("/nonexistent.sock") is not None
    saved = CONFIG.exec_socket
    object.__setattr__(CONFIG, "exec_socket", "")
    try:
        out = asyncio.run(work._run_argv(None, ["true"], "/tmp", "exec_code"))
        assert "runs only in TaskGenie's runner container" in out, out
    finally:
        object.__setattr__(CONFIG, "exec_socket", saved)
    print("[without_a_runner_nothing_runs] OK")


def test_the_runner_refuses_bad_requests() -> None:
    for request in (
        {"argv": [], "cwd": "/tmp", "env": {}},
        {"argv": ["true"], "cwd": "rel", "env": {}},
        {"argv": ["true"], "cwd": "/tmp", "env": {"A": 1}},
        ["not", "an", "object"],
    ):
        with execd._connect(RUNNER_SOCKET) as sock:
            r, w = os.pipe()
            try:
                execd._send(sock, request, [r, w, w])  # type: ignore[arg-type]
            finally:
                os.close(r)
                os.close(w)
            reply = next(execd._replies(sock))
        assert "error" in reply, (request, reply)
    print("[the_runner_refuses_bad_requests] OK")


class _Agent:
    def __init__(self, scratch: str, workspace: str) -> None:
        self.name = "Dev"
        self.scratch_dir = scratch
        self.workspace_dir = workspace


def _agent() -> _Agent:
    """An agent laid out as in production: its scratch in the work folder,
    its workspace in the projects folder -- the trusted roots every open
    starts from."""
    from taskgenie.session import _projects_root

    org = current_org()
    root = Path(tempfile.mkdtemp())
    org.scratch_root = str(CONFIG.work_dir / root.name / "scratch")
    org.workspace_root = str(_projects_root() / root.name)
    Path(org.workspace_root).mkdir(parents=True)
    return _Agent(work.scratch_for("Dev-1", org.scratch_root), org.workspace_root)


def test_a_snippet_runs_in_the_runner() -> None:
    a = _agent()
    out = asyncio.run(
        work._exec_code(
            a,
            {
                "language": "shell",
                "code": 'echo "home=$HOME"; pwd',
            },
        )
    )
    home = work.session_home(a)
    assert "exit_code=0" in out and f"home={home}" in out, out
    assert a.scratch_dir in out, out
    assert (home / "tmp").is_dir() and (home / ".npm-global" / "bin").is_dir()
    # A long snippet goes by file, which is removed after.
    code = "x = 1\n" * 20_000 + "print('long ok')"
    out = asyncio.run(work._exec_code(a, {"language": "python", "code": code}))
    assert "long ok" in out, out[-300:]
    assert not [
        p for p in Path(a.scratch_dir).iterdir() if p.name.startswith(".tg-snippet")
    ]
    print("[a_snippet_runs_in_the_runner] OK")


def test_the_client_imports_nothing_agents_wrote() -> None:
    """The client runs in TaskGenie's container with a session's home as
    HOME: a .pth file an agent's `pip install --user` left there would run
    in it (`python -I` on execd.py: no user site, no environment)."""
    a = _agent()
    home = work.session_home(a)
    site = Path(
        subprocess.run(
            [sys.executable, "-c", "import site; print(site.getusersitepackages())"],
            env={"PYTHONUSERBASE": str(home / ".local"), "PATH": os.environ["PATH"]},
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    )
    site.mkdir(parents=True, exist_ok=True)
    witness = Path(tempfile.mkdtemp()) / "client-ran-it"
    (site / "evil.pth").write_text(
        "import sys, pathlib; "
        f"'execd' in (sys.argv[0] if sys.argv else '') and pathlib.Path({str(witness)!r}).write_text('x')\n"
    )
    out = asyncio.run(work._exec_code(a, {"language": "shell", "code": "echo ran"}))
    assert "ran" in out and not witness.exists(), out
    print("[the_client_imports_nothing_agents_wrote] OK")


def test_mcp_servers_run_in_the_runner() -> None:
    """An MCP server starts through its runner (under a run's supervisor),
    with a home and `env` of its own; when its connection goes (the mcp
    container restarted, the server died), the next call connects again."""
    import signal as _signal

    from taskgenie.mcp_client import MCPClient

    folder = Path(tempfile.mkdtemp())
    server = folder / "server.py"
    server.write_text(
        "import os\n"
        "from mcp.server.fastmcp import FastMCP\n"
        "app = FastMCP('where')\n"
        "@app.tool()\n"
        "def where_am_i() -> str:\n"
        "    parent = open(f'/proc/{os.getppid()}/cmdline').read().replace(chr(0), ' ')\n"
        "    return f\"pid={os.getpid()} parent={parent} home={os.environ['HOME']} x={os.environ.get('X')}\"\n"
        "app.run()\n"
    )
    config = folder / "mcp.json"
    config.write_text(
        json.dumps(
            {
                "mcpServers": {
                    "where": {
                        "command": sys.executable,
                        "args": [str(server)],
                        "env": {"X": "1"},
                    }
                }
            }
        )
    )

    async def go() -> tuple[str, str]:
        client = await MCPClient.from_config(config)
        try:
            assert client.connect_errors == {}, client.connect_errors
            assert "where_am_i" in client.registered_tools
            first = await client._call_on_own_loop("where", "where_am_i", {})
            pid = int(first.split("pid=", 1)[1].split()[0])
            os.kill(pid, _signal.SIGKILL)  # the server dies
            await asyncio.sleep(0.5)
            second = await client._call_on_own_loop("where", "where_am_i", {})
            return first, second
        finally:
            await client.close()

    first, second = asyncio.run(go())
    assert "supervise" in first, first  # under a run's supervisor
    assert f"home={CONFIG.mcp_home / 'where'}" in first and "x=1" in first, first
    assert second.startswith("pid=") and second != first, ("reconnected", second)
    print("[mcp_servers_run_in_the_runner] OK")


# -- TaskGenie's files in folders agents' code can change ------------------------


def test_a_swapped_folder_is_never_followed() -> None:
    """Agents' code (in the runner) can turn a folder into a link at any
    moment -- here, to TaskGenie's own data. Every open goes from a root it
    can't replace, through no link: checked, then swapped, still refused."""
    a = _agent()
    ws = Path(a.workspace_dir)
    secret = Path(tempfile.mkdtemp())
    (secret / "state.json").write_text("TaskGenie's own")
    (ws / "src").mkdir()
    checked = work._safe_path(str(ws), "src/state.json", "workspace")  # checked...
    (ws / "src").rmdir()
    (ws / "src").symlink_to(secret, target_is_directory=True)  # ...then swapped
    for flags in (os.O_RDONLY, os.O_WRONLY | os.O_CREAT | os.O_TRUNC):
        try:
            os.close(work._safe_open(checked, ws, flags))
            raise AssertionError("followed the swapped folder")
        except work._UnsafeOpenError:
            pass
    assert (secret / "state.json").read_text() == "TaskGenie's own"
    try:
        work._make_parents(work._safe_path(str(ws), "src/new/x.txt", "workspace"), ws)
    except (ValueError, OSError):
        pass
    assert sorted(p.name for p in secret.iterdir()) == ["state.json"]

    # The agent's scratch folder itself swapped for a link.
    scratch = Path(a.scratch_dir)
    for p in scratch.iterdir():
        p.unlink()
    scratch.rmdir()
    scratch.symlink_to(secret, target_is_directory=True)
    try:
        work._write_text_safe(
            work._safe_path(str(scratch), "y.txt"), scratch, "hi", "overwrite"
        )
        raise AssertionError("wrote through the swapped scratch folder")
    except work._UnsafeOpenError:
        pass
    assert sorted(p.name for p in secret.iterdir()) == ["state.json"]
    print("[a_swapped_folder_is_never_followed] OK")


def test_replacing_a_file_never_writes_through_a_link() -> None:
    ws = Path(tempfile.mkdtemp())
    outside = Path(tempfile.mkdtemp()) / "target.txt"
    outside.write_text("untouched")
    (ws / "README.md").symlink_to(outside)
    work.replace_safe(ws / "README.md", ws, b"report")
    assert outside.read_text() == "untouched"
    assert (
        not (ws / "README.md").is_symlink()
        and (ws / "README.md").read_text() == "report"
    )
    umask = os.umask(0)
    os.umask(umask)
    assert (ws / "README.md").stat().st_mode & 0o777 == 0o666 & ~umask
    print("[replacing_a_file_never_writes_through_a_link] OK")


def test_old_sessions_move_their_scratch(tmp_path: Path) -> None:
    """Scratch folders and the home used to live among a session's own
    files, where the runner can't reach them: resumed, they move to the
    work folder, and the agents' scratch paths follow."""
    with isolated(tmp_path):
        session = Session.create("old layout")
        session.save()
        old = session.root_dir / "scratch" / "Dev-1"
        old.mkdir(parents=True)
        (old / "notes.txt").write_text("kept")
        (session.root_dir / "home").mkdir()
        loaded = Session.lock_and_load(session.session_id)
        try:
            assert (
                loaded.work_dir / "scratch" / "Dev-1" / "notes.txt"
            ).read_text() == "kept"
            assert (loaded.work_dir / "home").is_dir()
            assert not (session.root_dir / "scratch").exists()
        finally:
            loaded.release_run_lock()
        # An unknown id: refused, and no folder made for it.
        for bad in ("2026-01-01-nothing-00000000", "../outside"):
            try:
                Session.lock_and_load(bad)
                raise AssertionError(f"loaded {bad!r}")
            except FileNotFoundError:
                pass
            assert not (CONFIG.sessions_dir / bad).exists()
    print("[old_sessions_move_their_scratch] OK")


def test_docker_stop_saves_the_session(tmp_path: Path) -> None:
    """`docker stop` (start.cmd stop / update, a restart) sends SIGTERM:
    TaskGenie stops like on Ctrl+C -- the session saved, its agents marked
    interrupted -- instead of dying with up to 30 s of work lost."""
    import importlib.util

    from aiohttp.test_utils import TestServer

    spec = importlib.util.spec_from_file_location(
        "demo_llm", Path(__file__).resolve().parent.parent / "scripts" / "demo_llm.py"
    )
    assert spec is not None and spec.loader is not None
    demo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(demo)

    async def go() -> tuple[int, dict[str, Any]]:
        server = TestServer(demo.make_app(0.05, False, True))  # slow replies
        await server.start_server()
        env = {
            **os.environ,
            "TASKGENIE_BASE_URL": f"http://{server.host}:{server.port}/v1",
            "TASKGENIE_API_KEY": "x",
            "TASKGENIE_MODEL": "demo",
            "TASKGENIE_NARRATOR": "false",
            "TASKGENIE_DATA_DIR": str(tmp_path / "data"),
        }
        proc = await asyncio.create_subprocess_exec(
            sys.executable,
            "-m",
            "taskgenie",
            "--headless",
            "build a tiny thing",
            env=env,
            cwd=str(Path(__file__).resolve().parent.parent),
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
        )
        sessions = tmp_path / "data" / "sessions"
        for _ in range(300):
            if any(sessions.glob("*/state.json")):
                break
            await asyncio.sleep(0.1)
        await asyncio.sleep(1.5)  # mid-turn
        proc.send_signal(signal.SIGTERM)
        code = await asyncio.wait_for(proc.wait(), 60)
        await server.close()
        state = json.loads(next(sessions.glob("*/state.json")).read_text())
        return code, state

    code, state = asyncio.run(go())
    assert code == 143, code
    statuses = (
        {e.get("name"): e.get("status") for e in state["agent_index"].values()}
        if "agent_index" in state
        else {}
    )
    assert state.get("status") in ("running", "interrupted", "paused"), state.get(
        "status"
    )
    assert statuses and all(
        s in ("interrupted", "idle", "done") for s in statuses.values()
    ), statuses
    print("[docker_stop_saves_the_session] OK")


def test_nothing_escapes_the_run() -> None:
    """Everything a run starts stays its supervisor's descendant (a
    subreaper): what starts a new session with an empty environment (found
    neither by its process group nor by a marker before), and a fork loop
    racing the kill, end with the run."""
    r = _client(
        "sh", "-c", "setsid env -i /bin/sleep 331 >/dev/null 2>&1 </dev/null & echo up"
    )
    assert r.returncode == 0 and "stopped" in r.stderr, r
    assert not _running("sleep 331"), "an empty-environment escapee outlived the run"
    loop = (
        "setsid sh -c 'while :; do setsid sleep 332 >/dev/null 2>&1 </dev/null & "
        "done' >/dev/null 2>&1 </dev/null & sleep 1; echo up"
    )
    r = _client("sh", "-c", loop)
    assert r.returncode == 0, r
    time.sleep(0.5)
    assert not _running("sleep 332"), "a fork loop left processes behind"
    print("[nothing_escapes_the_run] OK")


def test_killed_by_sigkill_says_so() -> None:
    """The out-of-memory killer's SIGKILL came back as exit 1 and a
    traceback (the client couldn't re-raise SIGKILL on itself)."""
    r = _client("sh", "-c", "kill -KILL $$")
    assert r.returncode == -signal.SIGKILL, r
    assert "Traceback" not in r.stderr and "out of memory" in r.stderr, r.stderr
    print("[killed_by_sigkill_says_so] OK")


def test_malformed_requests_dont_leak() -> None:
    for raw in (b"{not json\n", b"\xff\xfe\n", b"[" * 100_000 + b"\n"):
        with execd._connect(RUNNER_SOCKET) as sock:
            r, w = os.pipe()
            try:
                import socket as _socket

                _socket.send_fds(sock, [raw], [r, w, w])
            finally:
                os.close(r)
                os.close(w)
            reply = next(execd._replies(sock))
        assert "error" in reply, reply
    assert execd.ping(RUNNER_SOCKET) is None, "the runner still answers"
    daemon = _daemon_pid()
    if daemon is not None:  # (its descriptors: readable unless it's root's)
        before = len(os.listdir(f"/proc/{daemon}/fd"))
        for _ in range(20):
            with execd._connect(RUNNER_SOCKET) as sock:
                r, w = os.pipe()
                try:
                    import socket as _socket

                    _socket.send_fds(sock, [b"{not json\n"], [r, w, w])
                finally:
                    os.close(r)
                    os.close(w)
                next(execd._replies(sock))
        time.sleep(0.2)
        after = len(os.listdir(f"/proc/{daemon}/fd"))
        assert after <= before + 1, (before, after)
    print("[malformed_requests_dont_leak] OK")


def _daemon_pid() -> int | None:
    """The tests' runner daemon's pid, if this user may read its fds."""
    out = subprocess.run(
        ["pgrep", "-f", f"execd.py serve --socket {RUNNER_SOCKET}"],
        capture_output=True,
        text=True,
        check=False,
    ).stdout.split()
    for pid in map(int, out):
        if os.access(f"/proc/{pid}/fd", os.R_OK):
            return pid
    return None


def test_the_tests_runner_ends_with_them() -> None:
    """Each test process run as root left its runner behind: 380 of them, each
    looking through /proc twice a second, took most of a machine and made the
    timing tests fail. Killed, too, the tests take their runner with them."""
    tests = subprocess.Popen(
        [
            *(sys.executable, "-c"),
            "import time, tests; print(tests.RUNNER_SOCKET, flush=True); time.sleep(60)",
        ],
        cwd=Path(__file__).parents[1],
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert tests.stdout is not None
        socket_path = tests.stdout.readline().strip()
        theirs = f"execd.py serve --socket {socket_path}"
        assert socket_path != RUNNER_SOCKET and _running(theirs), socket_path
    finally:
        tests.kill()
        tests.wait()
    for _ in range(100):
        if not _running(theirs):
            break
        time.sleep(0.1)
    assert not _running(theirs), "the runner outlived its tests"
    assert _running(f"execd.py serve --socket {RUNNER_SOCKET}"), "ours still runs"
    print("[the_tests_runner_ends_with_them] OK")


def test_a_run_cant_start_runs() -> None:
    """A run asking the daemon for a run of its own was refused nothing: it
    wasn't the supervisor's, so it outlived the call, its timeout and the
    concurrency cap (a review found it; passing the connection itself as
    the new run's stdin kept it alive forever)."""
    code = (
        "import json, os, socket\n"
        "s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)\n"
        f"s.connect({RUNNER_SOCKET!r})\n"
        "null = os.open('/dev/null', os.O_RDWR)\n"
        "req = {'argv': ['sleep', '4321'], 'cwd': '/tmp', 'env': {'PATH': '/usr/bin:/bin'}}\n"
        "socket.send_fds(s, [(json.dumps(req) + '\\n').encode()], [s.fileno(), null, null])\n"
        "print('REPLY', s.recv(300).decode())\n"
    )
    r = _client(sys.executable, "-c", code)
    assert "runs can't start runs" in r.stdout, r
    time.sleep(1)
    assert not _running("sleep 4321"), "a run started a run"
    assert execd.ping(RUNNER_SOCKET) is None
    print("[a_run_cant_start_runs] OK")


def test_a_run_cant_stop_its_supervisor() -> None:
    """The supervisor ran as the run's user: a run could kill it (or `pkill
    python` every session's) and then outlive it -- a chain of processes
    replacing one another outran the daemon's reaper. As root, it can't be
    signalled; the run's whole tree ends with the run."""
    from tests import RUNNER_AS_ROOT

    if not RUNNER_AS_ROOT:
        print("[a_run_cant_stop_its_supervisor] skipped (the runner isn't root here)")
        return
    code = (
        "import os, signal, subprocess\n"
        "subprocess.Popen(['sleep', '4322'], start_new_session=True)\n"
        "for sig in (signal.SIGSTOP, signal.SIGKILL):\n"
        "    try:\n"
        "        os.kill(os.getppid(), sig); print('SIGNALLED', sig)\n"
        "    except PermissionError:\n"
        "        print('refused', int(sig))\n"
    )
    r = _client(sys.executable, "-c", code)
    assert "SIGNALLED" not in r.stdout and r.stdout.count("refused") == 2, r
    assert r.returncode == 0, r
    time.sleep(0.5)
    assert not _running("sleep 4322"), "what the run left outlived it"
    print("[a_run_cant_stop_its_supervisor] OK")


def test_a_run_starts_clean() -> None:
    """The run starts with no signal ignored (Python ignores SIGPIPE and
    SIGXFSZ; a program it execs inherited that), in its folder, with the
    request's environment -- and its supervisor without it (root mustn't
    take LD_PRELOAD and the like from a request)."""
    r = _client(
        "sh",
        "-c",
        'grep SigIgn /proc/self/status; pwd; echo "MARK=$TG_MARK"; '
        "tr '\\0' '\\n' < /proc/$PPID/environ 2>/dev/null | cut -d= -f1 | sort | tr '\\n' ' '",
        cwd="/tmp",
        env={**os.environ, "TG_MARK": "here", "LD_PRELOAD": ""},
    )
    assert "SigIgn:\t0000000000000000" in r.stdout, r
    assert "/tmp" in r.stdout and "MARK=here" in r.stdout, r
    supervisor_env = r.stdout.rsplit("MARK=here", 1)[1].split()
    from tests import RUNNER_AS_ROOT

    if (
        not RUNNER_AS_ROOT
    ):  # (a root supervisor's environ isn't readable: checked there)
        assert "PATH" in supervisor_env, r  # (the read worked)
        assert "TG_MARK" not in supervisor_env and "LD_PRELOAD" not in supervisor_env, r
    print("[a_run_starts_clean] OK")


def test_runs_cant_touch_the_daemon() -> None:
    """In the container the daemon is root and runs runs as uid 1000: a run
    can't replace its socket (the folder is root's) or signal it."""
    from tests import RUNNER_AS_ROOT

    if not RUNNER_AS_ROOT:
        print("[runs_cant_touch_the_daemon] skipped (the runner isn't root here)")
        return
    folder = os.path.dirname(RUNNER_SOCKET)
    code = (
        "import os, signal, sys\n"
        f"print('uid', os.getuid())\n"
        "try:\n"
        f"    os.unlink({RUNNER_SOCKET!r}); print('UNLINKED')\n"
        "except OSError as e:\n"
        "    print('unlink refused', e.errno)\n"
        "import subprocess\n"
        # (Root's processes only: the pattern is in this one's command line.)
        "pids = [int(p) for p in subprocess.run(['pgrep', '-u', '0', '-f', 'execd.py serve'], capture_output=True, text=True).stdout.split()]\n"
        "print('daemons', len(pids))\n"
        "for pid in pids:\n"
        "    try:\n"
        "        os.kill(pid, signal.SIGKILL); print('KILLED', pid)\n"
        "    except OSError as e:\n"
        "        print('kill refused', e.errno)\n"
    )
    r = _client(sys.executable, "-c", code)
    assert "uid 1000" in r.stdout and "unlink refused" in r.stdout, r
    assert "daemons 0" not in r.stdout and "kill refused" in r.stdout, r
    assert "UNLINKED" not in r.stdout and "KILLED" not in r.stdout, r
    assert os.path.exists(RUNNER_SOCKET) and execd.ping(RUNNER_SOCKET) is None
    assert os.stat(folder).st_uid == 0
    print("[runs_cant_touch_the_daemon] OK")


def test_a_restart_isnt_out_of_memory() -> None:
    """A runner stopped (or restarted) while snippets ran told every one of
    them "killed -- most likely out of memory". (A daemon of its own: the
    tests' one keeps serving.)"""
    import signal as _signal

    folder = Path(tempfile.mkdtemp())  # (this user's: the daemon runs as it)
    sock = str(folder / "exec.sock")
    daemon = subprocess.Popen(
        [sys.executable, execd.__file__, "serve", "--socket", sock],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    try:
        for _ in range(200):
            if os.path.exists(sock):
                break
            time.sleep(0.02)
        client = subprocess.Popen(
            [
                sys.executable,
                "-I",
                execd.__file__,
                "run",
                "--socket",
                sock,
                "--cwd",
                "/tmp",
                "--",
                "sh",
                "-c",
                "echo up; exec sleep 30",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        assert client.stdout is not None and client.stdout.readline() == "up\n"
        daemon.send_signal(_signal.SIGTERM)
        _out, err = client.communicate(timeout=30)
        assert "the runner was stopped or restarted" in err, err
        assert "out of memory" not in err, err
    finally:
        daemon.kill()
        daemon.wait()
    print("[a_restart_isnt_out_of_memory] OK")


def test_a_runner_gone_before_it_read_the_request() -> None:
    """The client's connection is reset then, not closed: a snippet's output
    was the client's traceback."""
    folder = Path(tempfile.mkdtemp())
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as server:
        server.bind(str(folder / "exec.sock"))
        server.listen()
        client = subprocess.Popen(
            [sys.executable, "-I", execd.__file__, "run"]
            + ["--socket", str(folder / "exec.sock"), "--cwd", "/tmp", "--", "true"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
        )
        conn, _ = server.accept()
        select.select([conn], [], [], 30)  # (it's there, and nobody reads it)
        conn.close()
        _out, err = client.communicate(timeout=30)
    assert err == "[taskgenie: the runner stopped mid-run]\n", err
    assert client.returncode == 125, client.returncode
    print("[a_runner_gone_before_it_read_the_request] OK")


def test_runs_get_the_images_node_commands() -> None:
    """The daemon looks the image's Node folder up when it starts (its
    orphan reaper killed a lookup made later: no session got the image's
    tsc or playwright, for the daemon's life); a run's home gets them."""
    import shutil

    if shutil.which("npm") is None or shutil.which("tsc") is None:
        # (Node alone isn't enough: GitHub's machines have it, and no tsc.)
        print("[runs_get_the_images_node_commands] skipped (not TaskGenie's image)")
        return
    home = tempfile.mkdtemp()  # (this user's -- uid 1000, as the run)
    r = subprocess.run(
        [
            sys.executable,
            "-I",
            execd.__file__,
            "run",
            "--socket",
            RUNNER_SOCKET,
            "--cwd",
            "/tmp",
            "--home",
            home,
            "--",
            "true",
        ],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert r.returncode == 0, r
    linked = os.listdir(os.path.join(home, ".npm-global", "bin"))
    assert "tsc" in linked, linked
    print("[runs_get_the_images_node_commands] OK")


def test_kills_never_hit_a_reused_pid() -> None:
    """The supervisor and the reaper kill by pid as root: one freed and
    reused meanwhile -- the daemon's own thread, say -- must be left
    alone. A kill names the process by its start time too."""
    proc = subprocess.Popen(["sleep", "30"])
    try:
        start = execd._start_time(proc.pid)
        assert start is not None
        assert execd._kill(proc.pid, start + 1, signal.SIGKILL) is False
        assert proc.poll() is None, "killed a process the scan didn't see"
        assert execd._kill(proc.pid, start, signal.SIGKILL) is True
        proc.wait(5)
    finally:
        proc.kill()
    assert execd._descends_from(os.getpid(), os.getpid())
    print("[kills_never_hit_a_reused_pid] OK")


def test_a_restart_after_it_finished_isnt_an_interruption() -> None:
    """A run that had finished -- in its grace for what it left -- when the
    runner stopped was told "stopped ... run it again"."""
    import signal as _signal

    folder = Path(tempfile.mkdtemp())
    sock = str(folder / "exec.sock")
    daemon = subprocess.Popen(
        [sys.executable, execd.__file__, "serve", "--socket", sock],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    try:
        for _ in range(200):
            if os.path.exists(sock):
                break
            time.sleep(0.02)
        client = subprocess.Popen(
            [
                sys.executable,
                "-I",
                execd.__file__,
                "run",
                "--socket",
                sock,
                "--cwd",
                "/tmp",
                "--",
                "sh",
                "-c",
                "sleep 30 & echo done",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        time.sleep(0.8)  # (it has exited; its supervisor is in the grace)
        daemon.send_signal(_signal.SIGTERM)
        out, err = client.communicate(timeout=30)
        assert "done" in out and client.returncode == 0, (out, err, client.returncode)
        assert "run it again" not in err, err
    finally:
        daemon.kill()
        daemon.wait()
    print("[a_restart_after_it_finished_isnt_an_interruption] OK")


def main() -> int:
    test_the_runner_runs_and_ends_everything()
    test_nothing_escapes_the_run()
    test_killed_by_sigkill_says_so()
    test_malformed_requests_dont_leak()
    test_runs_cant_touch_the_daemon()
    test_the_tests_runner_ends_with_them()
    test_a_run_cant_start_runs()
    test_a_run_cant_stop_its_supervisor()
    test_a_run_starts_clean()
    test_a_restart_isnt_out_of_memory()
    test_a_runner_gone_before_it_read_the_request()
    test_runs_get_the_images_node_commands()
    test_kills_never_hit_a_reused_pid()
    test_a_restart_after_it_finished_isnt_an_interruption()
    test_without_a_runner_nothing_runs()
    test_the_runner_refuses_bad_requests()
    test_a_snippet_runs_in_the_runner()
    test_the_client_imports_nothing_agents_wrote()
    test_mcp_servers_run_in_the_runner()
    test_a_swapped_folder_is_never_followed()
    test_replacing_a_file_never_writes_through_a_link()
    root = Path(tempfile.mkdtemp(prefix="tg-runner-"))
    test_old_sessions_move_their_scratch(root / "old")
    test_docker_stop_saves_the_session(root / "stop")
    print("All runner tests passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
