"""Confining agents' code: the job object / process group, the session's own
home, the snippet cap, the Docker sandbox and its egress proxy.

Standalone: `python -m tests.test_sandbox`. No real model is used. The tests
that run containers need a running Docker with the sandbox image already
pulled (they never pull it); otherwise they're skipped.
"""

from __future__ import annotations

import asyncio
import dataclasses
import itertools
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

from taskgenie import sandbox as sandbox_module
from taskgenie.config import CONFIG, Config
from taskgenie.sandbox import SANDBOX, pid_alive
from taskgenie.sandbox_proxy import Proxy, address_allowed, host_allowed
from taskgenie.tools import work
from tests.test_review_full1 import _team
from tests.test_review_rt4 import ScriptLLM, _install


def _out(result: str) -> str:
    """A snippet result's stdout."""
    return result.split("--- stdout ---", 1)[-1].split("--- stderr ---", 1)[0].strip()


class _config:
    """Set CONFIG fields for a block, restored afterwards."""

    def __init__(self, **values: Any) -> None:
        self.values = values
        self.saved: dict[str, Any] = {}

    def __enter__(self) -> None:
        for k, v in self.values.items():
            self.saved[k] = getattr(CONFIG, k)
            object.__setattr__(CONFIG, k, v)

    def __exit__(self, *_exc: object) -> None:
        for k, v in self.saved.items():
            object.__setattr__(CONFIG, k, v)


# -- on this machine: nothing outlives the snippet, limits, a home of its own --------


async def test_nothing_a_snippet_starts_outlives_it() -> None:
    restore = _install(ScriptLLM({}))
    try:
        _boss, _mgr, dev = _team()
        # Detached on Windows (outside the console, no pipes), in the
        # background on POSIX: both used to survive the call.
        code = (
            "import subprocess, sys\n"
            "kw = {'creationflags': 0x00000008} if sys.platform == 'win32' else {}\n"
            "p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'],"
            " stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,"
            " stderr=subprocess.DEVNULL, **kw)\n"
            "open('child.pid', 'w').write(str(p.pid))\n"
        )
        out = await work._exec_code(dev, {"language": "python", "code": code})
        assert out.startswith("exit_code=0"), out
        pid = int(Path(dev.scratch_dir, "child.pid").read_text())
        for _ in range(40):
            if not pid_alive(pid):
                break
            await asyncio.sleep(0.05)
        assert not pid_alive(pid), f"the snippet's child {pid} outlived it"
    finally:
        restore()
    print("[nothing_a_snippet_starts_outlives_it] OK")


async def test_job_limits() -> None:
    if sys.platform != "win32":
        print("[job_limits] skipped (Windows job objects)")
        return
    restore = _install(ScriptLLM({}))
    try:
        _boss, _mgr, dev = _team()
        with _config(exec_max_processes=8, exec_memory_mb=512):
            spawn = (
                "import subprocess, sys\nps = []\ntry:\n"
                "    for i in range(30):\n"
                "        ps.append(subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(5)']))\n"
                "except OSError:\n    pass\nprint(len(ps))\n"
            )
            out = await work._exec_code(dev, {"language": "python", "code": spawn})
            assert int(_out(out)) < 8, out
            hog = "try:\n    x = bytearray(1024 ** 3)\nexcept MemoryError:\n    print('capped')\n"
            out = await work._exec_code(dev, {"language": "python", "code": hog})
            assert _out(out) == "capped", out
            # A crash returns at once (no error-report dialog waits for a click).
            started = time.monotonic()
            out = await work._exec_code(
                dev,
                {"language": "python", "code": "import ctypes; ctypes.string_at(0)"},
            )
            assert not out.startswith("exit_code=0") and time.monotonic() - started < 15
    finally:
        restore()
    print("[job_limits] OK")


async def test_snippets_get_a_home_of_the_sessions_own() -> None:
    restore = _install(ScriptLLM({}))
    try:
        _boss, _mgr, dev = _team()
        code = (
            "import os, site, tempfile\n"
            "for k in ('HOME', 'USERPROFILE', 'APPDATA', 'TEMP', 'PYTHONUSERBASE'):\n"
            "    print(os.environ.get(k, ''))\n"
            "print(site.getusersitepackages())\nprint(tempfile.gettempdir())\n"
        )
        out = await work._exec_code(dev, {"language": "python", "code": code})
        session_dir = Path(dev.scratch_dir).parent.parent.resolve()
        home = session_dir / "home"
        lines = [line for line in _out(out).splitlines() if line]
        for line in lines:
            assert Path(line).resolve().is_relative_to(home), (line, home)
        assert home != Path(os.path.expanduser("~")).resolve()
    finally:
        restore()
    print("[snippets_get_a_home_of_the_sessions_own] OK")


async def test_snippets_run_a_few_at_a_time() -> None:
    restore = _install(ScriptLLM({}))
    saved = work._EXEC_SLOTS
    work._EXEC_SLOTS = threading.BoundedSemaphore(1)
    try:
        _boss, _mgr, dev = _team()
        code = (
            "import time, pathlib\n"
            "start = time.time(); time.sleep(0.4)\n"
            "print(start, time.time())\n"
        )
        outs = await asyncio.gather(
            *(
                work._exec_code(dev, {"language": "python", "code": code})
                for _ in range(3)
            )
        )
        spans = sorted(tuple(map(float, _out(o).split())) for o in outs)
        for (_s1, e1), (s2, _e2) in itertools.pairwise(spans):
            assert s2 >= e1 - 0.01, f"two snippets ran at once: {spans}"
    finally:
        work._EXEC_SLOTS = saved
        restore()
    print("[snippets_run_a_few_at_a_time] OK")


# -- the Docker sandbox, without Docker --------------------------------------------------------


def test_the_container_command() -> None:
    os.environ["TASKGENIE_TEST_SECRET"] = "s3cret-value"
    try:
        with _config(
            exec_network="none",
            exec_memory_mb=2048,
            exec_max_processes=100,
            exec_cpus=1.5,
        ):
            argv, client_env = SANDBOX.snippet_argv(
                name="taskgenie-snip-x",
                workdir="/scratch",
                mounts=[("C:/s/scratch/a", "/scratch")],
                env={"HOME": "/home/sandbox", "TOKEN": "inline-value"},
                command=["python", "/scratch/x.py"],
                session="s1",
            )
        joined = " ".join(argv)
        for flag in (
            "--rm",
            "--read-only",
            "--cap-drop ALL",
            "--security-opt no-new-privileges",
            "--network none",
            "--memory 2048m",
            "--pids-limit 100",
            "--cpus 1.5",
            "--user",
            "type=bind,source=C:/s/scratch/a,target=/scratch",
        ):
            assert flag in joined, (flag, joined)
        assert "taskgenie.owner=" in joined
        # Values travel in the client's environment, never on the command line;
        # and only the listed variables go in.
        assert "inline-value" not in joined and client_env["TOKEN"] == "inline-value"
        # The docker client keeps its own HOME (its config and contexts live
        # there); the container gets its own, inline (not a secret).
        assert "-e HOME=/home/sandbox" in joined
        assert client_env.get("HOME") == os.environ.get("HOME")
        assert "-e TOKEN" in joined and "TASKGENIE_TEST_SECRET" not in joined
        with _config(exec_network="packages"):
            argv, client_env = SANDBOX.snippet_argv(
                name="n",
                workdir="/w",
                mounts=[],
                env={},
                command=["true"],
                session=None,
            )
        assert "--network taskgenie-egress" in " ".join(argv)
        assert "-e HTTPS_PROXY=http://taskgenie-egress-proxy:3128" in " ".join(argv)
        assert client_env.get("HTTPS_PROXY") == os.environ.get("HTTPS_PROXY")
    finally:
        del os.environ["TASKGENIE_TEST_SECRET"]
    print("[the_container_command] OK")


def test_mcp_servers_in_containers() -> None:
    argv, env = SANDBOX.mcp_argv(
        {"docker": {"image": "mcp/fetch", "network": "none"}, "env": {"KEY": "v"}},
        {"KEY": "v"},
    )
    assert argv[:2] == ["run", "-i"] and "--network" in argv and argv[-1] == "mcp/fetch"
    assert "v" not in argv and env["KEY"] == "v"
    argv, _env = SANDBOX.mcp_argv(
        {
            "docker": {"image": "python:3.12-slim"},
            "command": "python",
            "args": ["-m", "srv"],
        },
        None,
    )
    assert argv[-4:] == ["python:3.12-slim", "python", "-m", "srv"]
    for bad in ({"docker": {}}, {"docker": {"image": "x", "network": "lan"}}):
        try:
            SANDBOX.mcp_argv(bad, None)
            raise AssertionError(f"accepted {bad}")
        except ValueError:
            pass
    print("[mcp_servers_in_containers] OK")


async def test_no_docker_means_no_run() -> None:
    restore = _install(ScriptLLM({}))
    saved = SANDBOX.ensure_ready

    async def unavailable(**_kw: Any) -> str:
        return "Docker isn't running: start Docker Desktop"

    SANDBOX.ensure_ready = unavailable  # type: ignore[method-assign]
    try:
        _boss, _mgr, dev = _team()
        with _config(exec_sandbox="docker"):
            out = await work._exec_code(
                dev, {"language": "python", "code": "open('ran.txt', 'w').write('x')"}
            )
        assert "didn't run" in out and "Docker isn't running" in out, out
        assert not Path(dev.scratch_dir, "ran.txt").exists(), (
            "it ran on the host instead"
        )
    finally:
        SANDBOX.ensure_ready = saved  # type: ignore[method-assign]
        restore()
    print("[no_docker_means_no_run] OK")


def test_leftovers_of_live_runs_stay() -> None:
    host = sandbox_module._HOST
    dead = 999_999
    while pid_alive(dead):
        dead += 1
    listing = "\n".join(
        [
            f"aaa {host}:{dead}",  # its TaskGenie is gone: removed
            f"bbb {host}:{os.getpid()}",  # this one's: running, kept
            f"ccc other-machine:{dead}",  # can't tell: kept
            "ddd ",  # no owner label: kept
        ]
    )
    calls: list[list[str]] = []
    saved = sandbox_module._run, SANDBOX.__class__.docker

    def fake_run(argv: list[str], timeout: float) -> tuple[bool, str]:
        calls.append(argv)
        return True, listing if argv[1] == "ps" else ""

    sandbox_module._run = fake_run
    SANDBOX.__class__.docker = property(lambda self: "docker")  # type: ignore[assignment,method-assign]
    try:
        SANDBOX.remove_leftovers()
    finally:
        sandbox_module._run, SANDBOX.__class__.docker = saved  # type: ignore[method-assign]
    removed = [c for c in calls if c[1] == "rm"]
    assert removed == [["docker", "rm", "-f", "aaa"]], removed
    assert pid_alive(os.getpid())
    print("[leftovers_of_live_runs_stay] OK")


def test_settings_are_checked() -> None:
    for field, value in (("exec_sandbox", "podman"), ("exec_network", "lan")):
        try:
            dataclasses.replace(CONFIG, **{field: value})
            raise AssertionError(f"{field}={value!r} accepted")
        except ValueError as e:
            assert field in str(e)
    assert isinstance(dataclasses.replace(CONFIG, exec_sandbox="docker"), Config)
    print("[settings_are_checked] OK")


# -- the egress proxy ------------------------------------------------------------------------------


def test_the_proxy_rules() -> None:
    allow = ["pypi.org", "github.com"]
    assert host_allowed("pypi.org", allow) and host_allowed("files.PYPI.org.", allow)
    assert not host_allowed("evilpypi.org", allow) and not host_allowed(
        "pypi.org.evil.com", allow
    )
    for private in (
        "127.0.0.1",
        "10.1.2.3",
        "172.17.0.1",
        "192.168.1.10",
        "100.64.0.5",
        "169.254.1.1",
        "0.0.0.0",
        "::1",
        "fd00::1",
        "fe80::1",
        "::ffff:192.168.1.1",
        "224.0.0.1",
        "not-an-ip",
    ):
        assert not address_allowed(private), private
    for public in ("151.101.0.223", "140.82.112.3", "2a04:4e42::223"):
        assert address_allowed(public), public
    print("[the_proxy_rules] OK")


async def test_the_proxy_refuses() -> None:
    proxy = Proxy(["pypi.org", "localhost"])
    server = await asyncio.start_server(proxy.handle, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]

    async def ask(request: bytes) -> str:
        reader, writer = await asyncio.open_connection("127.0.0.1", port)
        writer.write(request)
        await writer.drain()
        answer = await asyncio.wait_for(reader.read(4096), 10)
        writer.close()
        return answer.decode()

    try:
        assert " 405 " in await ask(
            b"GET http://pypi.org/ HTTP/1.1\r\nHost: pypi.org\r\n\r\n"
        )
        assert " 403 " in await ask(b"CONNECT pypi.org:80 HTTP/1.1\r\n\r\n")
        assert " 403 " in await ask(b"CONNECT example.com:443 HTTP/1.1\r\n\r\n")
        # On the list, but it's this machine: refused by address.
        answer = await ask(b"CONNECT localhost:443 HTTP/1.1\r\n\r\n")
        assert " 403 " in answer and "public address" in answer, answer
    finally:
        server.close()
        await server.wait_closed()
    print("[the_proxy_refuses] OK")


# -- with Docker -------------------------------------------------------------------------------------


def _docker_ready() -> str | None:
    """None if containers can be tested here, else why not."""
    if SANDBOX.docker is None:
        return "no docker command"
    try:
        ok = (
            subprocess.run(
                [SANDBOX.docker, "image", "inspect", CONFIG.exec_image],
                capture_output=True,
                timeout=20,
                check=False,
            ).returncode
            == 0
        )
    except (OSError, subprocess.TimeoutExpired):
        return "docker doesn't answer"
    return None if ok else f"Docker isn't running or {CONFIG.exec_image} isn't pulled"


async def test_snippets_in_containers() -> None:
    why = _docker_ready()
    if why:
        print(f"[snippets_in_containers] skipped ({why})")
        return
    restore = _install(ScriptLLM({}))
    os.environ["TASKGENIE_TEST_SECRET"] = "s3cret-value"
    try:
        _boss, _mgr, dev = _team()
        Path(dev.workspace_dir).mkdir(parents=True, exist_ok=True)
        Path(dev.workspace_dir, "app.py").write_text(
            "print('app runs')\n", encoding="utf-8"
        )
        with _config(
            exec_sandbox="docker", exec_network="none", exec_timeout_seconds=15
        ):
            code = (
                "import os, socket, sys\n"
                "print(sys.platform)\n"
                f"print(os.path.exists({os.path.expanduser('~')!r}))\n"
                "print(os.environ.get('TASKGENIE_TEST_SECRET', 'unset'))\n"
                "try:\n    socket.create_connection(('1.1.1.1', 443), timeout=3); print('online')\n"
                "except OSError:\n    print('offline')\n"
                "open('/scratch/made.txt', 'w').write('x')\n"
            )
            out = await work._exec_code(dev, {"language": "python", "code": code})
            assert _out(out).split() == ["linux", "False", "unset", "offline"], out
            assert Path(dev.scratch_dir, "made.txt").exists()
            out = await work._exec_workspace(
                dev, {"language": "shell", "code": "python app.py"}
            )
            assert _out(out) == "app runs", out
            started = time.monotonic()
            out = await work._exec_code(
                dev, {"language": "python", "code": "import time; time.sleep(300)"}
            )
            assert "TIMEOUT" in out and time.monotonic() - started < 60, out
            left = (
                await asyncio.to_thread(
                    subprocess.run,
                    [
                        SANDBOX.docker or "docker",
                        "ps",
                        "-q",
                        "--filter",
                        "name=taskgenie-snip-",
                        "--filter",
                        f"label=taskgenie.owner={sandbox_module._OWNER}",
                    ],
                    capture_output=True,
                    text=True,
                    check=False,
                )
            ).stdout.split()
            assert not left, f"containers left running: {left}"
    finally:
        del os.environ["TASKGENIE_TEST_SECRET"]
        restore()
    print("[snippets_in_containers] OK")


async def _async_tests() -> None:
    await test_nothing_a_snippet_starts_outlives_it()
    await test_job_limits()
    await test_snippets_get_a_home_of_the_sessions_own()
    await test_snippets_run_a_few_at_a_time()
    await test_no_docker_means_no_run()
    await test_the_proxy_refuses()
    await test_snippets_in_containers()


def main() -> int:
    asyncio.run(_async_tests())
    test_the_container_command()
    test_mcp_servers_in_containers()
    test_leftovers_of_live_runs_stay()
    test_settings_are_checked()
    test_the_proxy_rules()
    print("\nAll sandbox tests passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
