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
import signal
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
    assert r.returncode == 127 and "not found" in r.stderr, r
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
    org = current_org()
    root = Path(tempfile.mkdtemp())
    org.scratch_root = str(CONFIG.work_dir / root.name / "scratch")
    org.workspace_root = str(root / "ws")
    Path(org.workspace_root).mkdir()
    return _Agent(work.scratch_for("Dev-1", org.scratch_root), org.workspace_root)


def test_a_snippet_runs_in_the_runner() -> None:
    a = _agent()
    out = asyncio.run(
        work._exec_code(
            a,
            {
                "language": "shell",
                "code": 'echo "mark=${TASKGENIE_SNIPPET:+set} home=$HOME"; pwd',
            },
        )
    )
    home = work.session_home(a)
    assert "exit_code=0" in out and "mark=set" in out and f"home={home}" in out, out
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
    from taskgenie.mcp_client import MCPClient

    folder = Path(tempfile.mkdtemp())
    server = folder / "server.py"
    server.write_text(
        "import os\n"
        "from mcp.server.fastmcp import FastMCP\n"
        "app = FastMCP('where')\n"
        "@app.tool()\n"
        "def where_am_i() -> str:\n"
        "    return f\"mark={bool(os.environ.get('TASKGENIE_SNIPPET'))} home={os.environ['HOME']} x={os.environ.get('X')}\"\n"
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

    async def go() -> str:
        client = await MCPClient.from_config(config)
        try:
            assert client.connect_errors == {}, client.connect_errors
            assert "where_am_i" in client.registered_tools
            return await client._call_on_own_loop("where", "where_am_i", {})
        finally:
            await client.close()

    out = asyncio.run(go())
    assert "mark=True" in out and f"home={CONFIG.work_dir / 'mcp' / 'where'}" in out, (
        out
    )
    assert "x=1" in out, out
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


def main() -> int:
    test_the_runner_runs_and_ends_everything()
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
