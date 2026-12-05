"""Running agent code in Docker containers (TASKGENIE_EXEC_SANDBOX=docker).

Without it, `exec_code` / `exec_workspace` snippets run on this machine as
the user who started TaskGenie: they can read and change anything that user
can. With it, each snippet runs in a fresh container that sees only:

- the session's workspace (`/workspace`) and the agent's scratch dir
  (`/scratch`), read-write;
- a home of the session's own (`/home/sandbox`): what `pip install --user`
  adds stays for the session's later snippets;
- nothing else of the host -- not your files, not TaskGenie's own data
  (its web token, other sessions), not its environment (`-e` passes only
  the variables listed here and in TASKGENIE_EXEC_ENV_PASSTHROUGH).

Each container runs as an unprivileged user with every capability dropped,
no privilege escalation, a read-only root filesystem (a tmpfs /tmp), and
caps on memory, processes and CPU (TASKGENIE_EXEC_MEMORY_MB /
_MAX_PROCESSES / _CPUS). The network is TASKGENIE_EXEC_NETWORK:

- `none` (default): no network at all;
- `packages`: only through an egress proxy (`sandbox_proxy.py`, in its own
  container) that tunnels HTTPS to an allowlist of package hosts
  (TASKGENIE_EXEC_ALLOWED_HOSTS) and refuses private addresses -- the
  snippets sit on an internal network whose only other member is it;
- `full`: Docker's default network (the internet, and your LAN).

A timeout, a cancel or too much output removes the container (`docker rm
-f`): killing the `docker` client alone would leave it running. If Docker
isn't available the snippet doesn't run -- never on the host instead.

MCP servers can run the same way (`"docker": {...}` in mcp.json, see
`mcp_argv`).
"""

from __future__ import annotations

import asyncio
import csv
import hashlib
import io
import logging
import os
import shutil
import socket
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

from taskgenie.config import CONFIG

logger = logging.getLogger(__name__)

PROXY_NAME = "taskgenie-egress-proxy"
NETWORK_NAME = "taskgenie-egress"
PROXY_PORT = 3128
LABEL = "taskgenie.sandbox"
# Where things are inside a snippet's container.
WORKSPACE = "/workspace"
SCRATCH = "/scratch"
HOME = "/home/sandbox"


def _container_user() -> str:
    if sys.platform != "win32" and hasattr(os, "getuid"):
        return f"{os.getuid()}:{os.getgid()}"  # pylint: disable=no-member -- POSIX-only
    return "1000:1000"  # (Docker Desktop's bind mounts don't map users)


def _mount(source: str, target: str, *, readonly: bool = False) -> str:
    """A `--mount` value. Docker reads it as CSV: a comma in a path (a
    project named "proj,v2") ended the field -- breaking every snippet, or
    adding an option of its own ("x,readonly"). Quoted where needed."""
    fields = ["type=bind", f"source={source}", f"target={target}"]
    if readonly:
        fields.append("readonly")
    out = io.StringIO()
    csv.writer(out, lineterminator="").writerow(fields)
    return out.getvalue()


class DockerSandbox:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        # Setups done in this process: ("image", image) and
        # ("egress", image, allowlist).
        self._done: set[tuple[str, ...]] = set()

    @property
    def docker(self) -> str | None:
        return shutil.which("docker")

    def _needed(self, snippets: bool, egress: bool) -> list[tuple[str, ...]]:
        image = CONFIG.exec_image
        egress = egress or (snippets and CONFIG.exec_network == "packages")
        needed: list[tuple[str, ...]] = [("docker",)]
        if snippets or egress:  # (the proxy runs from the snippet image)
            needed.append(("image", image))
        if egress:
            needed.append(("egress", image, CONFIG.exec_allowed_hosts))
        return needed

    async def ensure_ready(
        self, *, snippets: bool = True, egress: bool = False
    ) -> str | None:
        """Make sure Docker answers -- and, for `snippets`, that their image
        is there; for the `packages` network (snippets', or `egress` for an
        MCP server), that the egress network and proxy run. None when ready,
        else what's wrong. Each step once per process (again after a
        failure), in a thread: a first `docker pull` takes minutes."""
        if all(step in self._done for step in self._needed(snippets, egress)):
            return None
        return await asyncio.to_thread(self._setup, snippets, egress)

    def _setup(self, snippets: bool, egress: bool) -> str | None:
        with self._lock:
            docker = self.docker
            if docker is None:
                return "the docker command isn't installed (or not on PATH)"
            for step in self._needed(snippets, egress):
                if step in self._done:
                    continue
                if step[0] == "docker":
                    ok, out = _run(
                        [docker, "version", "--format", "{{.Server.Version}}"], 30
                    )
                    error = (
                        None
                        if ok
                        else f"Docker isn't running: start Docker Desktop ({out.strip()[:200]})"
                    )
                elif step[0] == "image":
                    error = self._setup_image(docker, step[1])
                else:
                    error = self._setup_egress(docker, step[1])
                if error:
                    return error
                self._done.add(step)
            return None

    def _setup_image(self, docker: str, image: str) -> str | None:
        if not _run([docker, "image", "inspect", image], 30)[0]:
            logger.warning("pulling the sandbox image %s (once)", image)
            ok, out = _run([docker, "pull", image], 900)
            if not ok:
                return f"can't pull the sandbox image {image}: {out.strip()[-300:]}"
        return None

    def _setup_egress(self, docker: str, image: str) -> str | None:
        """The internal network snippets sit on, and the proxy that's their
        only way out (recreated when the allowlist changes)."""
        exists, internal = _run(
            [docker, "network", "inspect", "-f", "{{.Internal}}", NETWORK_NAME], 30
        )
        if not exists:
            ok, out = _run(
                [docker, "network", "create", "--internal", NETWORK_NAME], 60
            )
            if not ok:
                return f"can't create the sandbox network: {out.strip()[:300]}"
        elif internal.strip() != "true":
            # One of that name, made by someone else: snippets on it would
            # reach anywhere, not only through the proxy.
            return (
                f"a Docker network named {NETWORK_NAME} exists and isn't internal: "
                f"remove it (docker network rm {NETWORK_NAME}) and TaskGenie makes its own"
            )
        allow = CONFIG.exec_allowed_hosts
        digest = hashlib.sha256(f"{image}|{allow}".encode()).hexdigest()[:16]
        ok, out = _run(
            [
                docker,
                "inspect",
                "-f",
                '{{.State.Running}} {{index .Config.Labels "taskgenie.allow"}}',
                PROXY_NAME,
            ],
            30,
        )
        if ok and out.split() == ["true", digest]:
            return None
        _run([docker, "rm", "-f", PROXY_NAME], 60)
        script = Path(__file__).with_name("sandbox_proxy.py")
        ok, out = _run(
            [
                docker,
                "run",
                "-d",
                "--name",
                PROXY_NAME,
                "--label",
                LABEL,
                "--label",
                f"taskgenie.allow={digest}",
                "--restart",
                "unless-stopped",
                "--read-only",
                "--cap-drop",
                "ALL",
                "--security-opt",
                "no-new-privileges",
                "--memory",
                "256m",
                "--pids-limit",
                "64",
                "--user",
                "65534:65534",
                "--mount",
                _mount(str(script), "/proxy.py", readonly=True),
                image,
                "python",
                "/proxy.py",
                "--allow",
                allow,
                "--port",
                str(PROXY_PORT),
            ],
            120,
        )
        if not ok:
            return f"can't start the egress proxy: {out.strip()[:300]}"
        ok, out = _run([docker, "network", "connect", NETWORK_NAME, PROXY_NAME], 60)
        if not ok:
            return f"can't connect the egress proxy: {out.strip()[:300]}"
        return None

    def network_args(self, network: str) -> tuple[list[str], dict[str, str]]:
        """docker run arguments and environment for a container on
        `network` (none / packages / full)."""
        if network == "none":
            return ["--network", "none"], {}
        if network == "packages":
            proxy = f"http://{PROXY_NAME}:{PROXY_PORT}"
            env = {
                k: proxy
                for k in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy")
            }
            env["NO_PROXY"] = env["no_proxy"] = ""
            return ["--network", NETWORK_NAME], env
        return [], {}  # full: Docker's default network

    def snippet_argv(
        self,
        *,
        name: str,
        workdir: str,
        mounts: list[tuple[str, str]],
        env: dict[str, str],
        command: list[str],
        session: str | None,
    ) -> tuple[list[str], dict[str, str]]:
        """`docker run` for one snippet: (argv, environment for the docker
        client). See `_env_args` for how `env` gets in."""
        docker = self.docker or "docker"
        net_args, net_env = self.network_args(CONFIG.exec_network)
        env = {**env, **net_env}
        argv = [
            docker,
            "run",
            "--rm",
            "--init",
            "--name",
            name,
            "--label",
            LABEL,
            "--label",
            f"taskgenie.session={session or ''}",
            "--label",
            f"taskgenie.owner={_OWNER}",
            "--user",
            _container_user(),
            "--cap-drop",
            "ALL",
            "--security-opt",
            "no-new-privileges",
            "--read-only",
            "--tmpfs",
            "/tmp:rw,exec,size=1g",
            *_limit_args(),
            *net_args,
            "-w",
            workdir,
        ]
        for source, target in mounts:
            argv += ["--mount", _mount(source, target)]
        env_args, client_env = _env_args(env)
        argv += [*env_args, CONFIG.exec_image, *command]
        return argv, client_env

    def mcp_argv(
        self, spec: dict[str, Any], env: dict[str, str] | None
    ) -> tuple[list[str], dict[str, str]]:
        """`docker run -i` for an MCP server configured with `"docker":
        {"image": ..., "network": "full" | "packages" | "none"}` in mcp.json:
        its `command` / `args` run in that image (an image like mcp/fetch is
        the server itself: leave `command` out). The server sees no files of
        the host and only its `env`."""
        box = spec.get("docker") or {}
        image = str(box.get("image") or "")
        if not image:
            raise ValueError('a "docker" MCP server needs an "image"')
        network = str(box.get("network", "full"))
        if network not in ("none", "packages", "full"):
            raise ValueError(
                f'"network" must be none, packages or full, not {network!r}'
            )
        net_args, net_env = self.network_args(network)
        env = {**(env or {}), **net_env}
        argv = [
            "run",
            "-i",
            "--rm",
            "--init",
            "--label",
            LABEL,
            "--cap-drop",
            "ALL",
            "--security-opt",
            "no-new-privileges",
            *_limit_args(),
            *net_args,
        ]
        env_args, client_env = _env_args(env)
        argv += [*env_args, image]
        if spec.get("command"):
            argv.append(str(spec["command"]))
        argv += [str(a) for a in spec.get("args", []) or []]
        return argv, client_env

    async def remove(self, name: str) -> None:
        """Remove a snippet's container (stopping it): best-effort."""
        docker = self.docker
        if docker is None:
            return
        try:
            proc = await asyncio.create_subprocess_exec(
                docker,
                "rm",
                "-f",
                name,
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL,
            )
            await asyncio.wait_for(proc.wait(), 60)
        except (OSError, TimeoutError):
            logger.warning("couldn't remove sandbox container %s", name, exc_info=True)

    def remove_leftovers(self) -> None:
        """Snippet containers whose TaskGenie is gone -- killed before it
        could remove them (blocking). Another TaskGenie's are left alone."""
        docker = self.docker
        if docker is None:
            return
        ok, out = _run(
            [
                docker,
                "ps",
                "-a",
                "--filter",
                f"label={LABEL}",
                "--filter",
                "name=taskgenie-snip-",
                "--format",
                '{{.ID}} {{.Label "taskgenie.owner"}}',
            ],
            30,
        )
        orphans = []
        for line in out.splitlines() if ok else []:
            cid, _, owner = line.partition(" ")
            host, _, pid = owner.rpartition(":")
            mine = host == _HOST and pid.isdigit()
            if mine and not pid_alive(int(pid)):
                orphans.append(cid)
        if orphans:
            logger.warning(
                "removing %d sandbox containers left by a killed run", len(orphans)
            )
            _run([docker, "rm", "-f", *orphans], 120)


def pid_alive(pid: int) -> bool:
    """Whether a process with this id runs (on this machine)."""
    if sys.platform == "win32":
        # pylint: disable=no-member -- Windows-only ctypes names
        import ctypes
        from ctypes import wintypes

        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.OpenProcess.restype = wintypes.HANDLE
        k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        k32.GetExitCodeProcess.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(wintypes.DWORD),
        ]
        k32.CloseHandle.argtypes = [wintypes.HANDLE]
        handle = k32.OpenProcess(0x1000, False, pid)  # QUERY_LIMITED_INFORMATION
        if not handle:
            return ctypes.get_last_error() == 5  # access denied: it exists
        try:
            code = wintypes.DWORD()
            return (
                bool(k32.GetExitCodeProcess(handle, ctypes.byref(code)))
                and code.value == 259
            )
        finally:
            k32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


# Variables the docker client (or a credential helper it runs) reads
# itself: a container's value for one of these goes on the command line, so
# the client keeps its own (its config and context live under HOME).
_CLIENT_NAMES = frozenset(
    {
        "PATH",
        "HOME",
        "USERPROFILE",
        "APPDATA",
        "LOCALAPPDATA",
        "PROGRAMDATA",
        "SYSTEMROOT",
        "WINDIR",
        "TEMP",
        "TMP",
        "TMPDIR",
        "SSL_CERT_FILE",
        "SSL_CERT_DIR",
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "NO_PROXY",
        "ALL_PROXY",
    }
)


def _env_args(env: dict[str, str]) -> tuple[list[str], dict[str, str]]:
    """`-e` arguments putting `env` in a container, and the docker client's
    environment. A value that may be secret never goes on the command line
    (any local process can read that): it's `-e NAME`, the value taken from
    the client's environment. A name the client uses itself goes inline
    instead (those are TaskGenie's own values, not secrets)."""
    args: list[str] = []
    client_env = dict(os.environ)
    for key, value in env.items():
        upper = key.upper()
        if upper in _CLIENT_NAMES or upper.startswith(("DOCKER_", "XDG_")):
            args += ["-e", f"{key}={value}"]
        else:
            args += ["-e", key]
            client_env[key] = value
    return args, client_env


def _limit_args() -> list[str]:
    args = ["--pids-limit", str(max(16, CONFIG.exec_max_processes))]
    if CONFIG.exec_memory_mb > 0:
        args += [
            "--memory",
            f"{CONFIG.exec_memory_mb}m",
            "--memory-swap",
            f"{CONFIG.exec_memory_mb}m",
        ]
    if CONFIG.exec_cpus > 0:
        args += ["--cpus", str(CONFIG.exec_cpus)]
    return args


def _run(argv: list[str], timeout: float) -> tuple[bool, str]:
    """Run a docker command (blocking); (succeeded, its output)."""
    try:
        done = subprocess.run(
            argv,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            check=False,
            stdin=subprocess.DEVNULL,
        )
    except (OSError, subprocess.TimeoutExpired) as e:
        return False, str(e)
    return done.returncode == 0, (done.stdout or "") + (done.stderr or "")


_HOST = socket.gethostname()
# Which TaskGenie started a container (see remove_leftovers).
_OWNER = f"{_HOST}:{os.getpid()}"
SANDBOX = DockerSandbox()
