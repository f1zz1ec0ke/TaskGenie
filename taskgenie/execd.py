"""The runner: where agents' code runs.

TaskGenie never runs code its agents wrote, or commands they chose, itself:
the runner does, in a container of its own (compose.yaml's `runner`
service). It shares only the projects folder (deliverables) and the work
folder (agents' scratch, sessions' homes, download caches) with TaskGenie's
container -- not TaskGenie's data (sessions, the web token), its environment
(the model server's key) or its processes. A snippet can't read, change or
signal any of those, whatever it does.

Two halves, both in this module (standard library only):

- `serve` -- the daemon, in the runner's container. It listens on a Unix
  socket in a volume both containers mount. A connection is one process: a
  JSON line (`argv`, `cwd`, `env`, optionally a `home` to prepare) sent with
  three file descriptors -- the process's stdin, stdout and stderr -- passed
  over the socket (SCM_RIGHTS). The daemon starts the process in a process
  group of its own, answers `{"pid": n}`, and when it exits,
  `{"exit": code, "stopped": k}`. Whatever the process started is gone by
  then (`stopped` of them were still running): its group, and anything that
  left the group, found by a marker in its environment. If the connection
  closes first -- the client was killed: a timeout, a cancelled call -- the
  daemon kills all of it at once.

- `run` -- the client, a stand-in for the process in TaskGenie's container:
  `python -I .../taskgenie/execd.py run --socket S --cwd DIR -- argv...` passes
  on its own stdin, stdout, stderr and environment, waits, and exits as the
  process did (killed by a signal: by the same signal). So TaskGenie starts
  it like any program, reads its output from its own pipes, and killing it
  stops the process in the runner. (`-I`, on this file: the client must
  never import from a folder agents can write to -- their `pip install
  --user` lands in the sessions' homes -- so it's this file alone, standard
  library only.)
"""

from __future__ import annotations

import argparse
import functools
import json
import os
import selectors
import signal
import socket
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any

# The variable everything a process started carries (see `_kill`).
SNIPPET_MARK = "TASKGENIE_SNIPPET"
# How long what a process left running may keep going after it exits (a
# moment to finish its output), before it's stopped.
GRACE_SECONDS = 2.0
# The most a request may be (its argv carries a snippet's code).
MAX_REQUEST_BYTES = 8 * 1024 * 1024
# What a session's home needs (`_prepare_home`), relative to it.
HOME_DIRS = ("tmp", ".config", ".cache", ".local/share", ".npm-global/bin")
# Global Node packages not linked into a session's npm folder: npm itself,
# which a session upgrading would break, and corepack.
_NOT_LINKED = frozenset({"npm", "corepack"})
# The process starts with the kernel's out-of-memory killer preferring it
# (and what it starts) to the daemon: a snippet using all the memory is
# stopped, not the runner.
_OOM_FIRST = 'echo 1000 > /proc/self/oom_score_adj 2>/dev/null; exec "$@"'


class RequestError(ValueError):
    """A request the daemon won't run: malformed, or not runnable."""


# -- the daemon --------------------------------------------------------------


def _read_request(conn: socket.socket) -> tuple[dict[str, Any], list[int]]:
    data, fds, _flags, _addr = socket.recv_fds(conn, 1 << 16, 3)
    buf = bytearray(data)
    try:
        while b"\n" not in buf:
            if len(buf) > MAX_REQUEST_BYTES:
                raise RequestError("the request is too large")
            more = conn.recv(1 << 16)
            if not more:
                raise RequestError("the connection closed mid-request")
            buf += more
        request = json.loads(bytes(buf).split(b"\n", 1)[0])
    except (RequestError, ValueError):
        for fd in fds:
            os.close(fd)
        raise
    if not isinstance(request, dict):
        for fd in fds:
            os.close(fd)
        raise RequestError("the request isn't a JSON object")
    return request, fds


def _check(request: dict[str, Any], fds: list[int]) -> None:
    argv, cwd, env = request.get("argv"), request.get("cwd"), request.get("env")
    home = request.get("home")
    if not (isinstance(argv, list) and argv and all(isinstance(a, str) for a in argv)):
        raise RequestError("argv must be a non-empty list of strings")
    if not (isinstance(cwd, str) and cwd.startswith("/")):
        raise RequestError("cwd must be an absolute path")
    if not (
        isinstance(env, dict)
        and all(isinstance(k, str) and isinstance(v, str) for k, v in env.items())
    ):
        raise RequestError("env must map strings to strings")
    if home is not None and not (isinstance(home, str) and home.startswith("/")):
        raise RequestError("home must be an absolute path")
    if len(fds) != 3:
        raise RequestError(f"expected 3 file descriptors (got {len(fds)})")


def _package_of(target: str) -> str | None:
    """The package a global command's link points into: "typescript" for
    ../lib/node_modules/typescript/bin/tsc, "@scope/name" for a scoped one."""
    parts = Path(target).parts
    if parts[:3] != ("..", "lib", "node_modules") or len(parts) < 5:
        return None
    return "/".join(parts[3:5]) if parts[3].startswith("@") else parts[3]


@functools.cache
def _global_node_packages() -> tuple[Path, tuple[tuple[str, str, str], ...]]:
    """The global Node packages' folder (`npm root -g`), and their commands:
    (name, link target relative to the bin folder, package) -- looked up
    once."""
    try:
        root = Path(
            subprocess.run(
                ["npm", "root", "-g"],
                capture_output=True,
                text=True,
                timeout=60,
                check=True,
            ).stdout.strip()
        )
    except (OSError, subprocess.SubprocessError):
        return Path(), ()
    bin_dir = root.parent.parent / "bin"
    commands = []
    if bin_dir.is_dir():
        for entry in sorted(bin_dir.iterdir()):
            try:
                target = os.readlink(entry)
            except OSError:
                continue  # not a link: not a package's command
            package = _package_of(target)
            if package is not None and package not in _NOT_LINKED:
                commands.append((entry.name, target, package))
    return root, tuple(commands)


def _link_node_globals(prefix: Path) -> None:
    """Make the image's global Node packages a session's own global ones, as
    links: its npm folder (`npm_config_prefix`: what `npm -g` installs into)
    gets lib/node_modules/<package> -> the image's package, and bin/<command>
    -> ../lib/node_modules/<package>/... like an install of its own. npx
    finds the commands (it looks in the project and the global folder, never
    PATH: without these, `npx tsc` runs whatever registry package is called
    "tsc"), and `npm -g` can replace them -- a command linked from outside
    a package (a link straight to the image's) made npm refuse (EEXIST)."""
    root, commands = _global_node_packages()
    if not commands:
        return
    modules = prefix / "lib" / "node_modules"
    for name, target, package in commands:
        source = root / package
        link = modules / package
        try:
            link.parent.mkdir(parents=True, exist_ok=True)
            if not os.path.lexists(link):
                link.symlink_to(source, target_is_directory=True)
            command = prefix / "bin" / name
            if not os.path.lexists(command):
                command.symlink_to(target)
        except OSError:
            continue


def _prepare_home(home: str) -> None:
    for sub in HOME_DIRS:
        Path(home, sub).mkdir(parents=True, exist_ok=True)
    _link_node_globals(Path(home, ".npm-global"))


def _scan(pgid: int, marker: str) -> list[int]:
    """The live processes in process group `pgid`, or carrying `marker` in
    their environment (what left the group: `setsid`, a daemonized server)."""
    needle = f"{SNIPPET_MARK}={marker}".encode()
    me = os.getpid()
    found = []
    for entry in os.scandir("/proc"):
        if not entry.name.isdigit() or int(entry.name) == me:
            continue
        try:
            with open(f"/proc/{entry.name}/stat", "rb") as f:
                fields = f.read().rsplit(b")", 1)[1].split()
            if fields[0] == b"Z":
                continue  # exited, not yet reaped
            if int(fields[2]) == pgid:
                found.append(int(entry.name))
                continue
            with open(f"/proc/{entry.name}/environ", "rb") as f:
                if needle in f.read().split(b"\0"):
                    found.append(int(entry.name))
        except (OSError, IndexError, ValueError):
            continue  # gone meanwhile, or not ours to read
    return found


def _kill(pgid: int, marker: str) -> int:
    """Kill everything `_scan` finds; how many there were. (Found first:
    killed, the group's processes no longer count.)"""
    pids = _scan(pgid, marker)
    try:
        os.killpg(pgid, signal.SIGKILL)
    except OSError:
        pass
    for pid in pids:
        try:
            os.kill(pid, signal.SIGKILL)
        except OSError:
            pass
    return len(pids)


class _Daemon:
    def __init__(self, path: str) -> None:
        self.path = path
        self._lock = threading.Lock()
        self._running: dict[int, str] = {}  # pgid -> marker

    def serve(self) -> None:
        if os.path.lexists(self.path):
            os.unlink(self.path)  # a previous run's
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        old = os.umask(0o177)  # the socket: for this user only, from the start
        try:
            server.bind(self.path)
        finally:
            os.umask(old)
        server.listen(64)
        signal.signal(signal.SIGTERM, self._stop)
        signal.signal(signal.SIGINT, self._stop)
        print(f"taskgenie runner: listening on {self.path}", flush=True)
        while True:
            conn, _ = server.accept()
            threading.Thread(target=self._handle, args=(conn,), daemon=True).start()

    def _stop(self, signum: int, _frame: Any) -> None:
        with self._lock:
            running = list(self._running.items())
        for pgid, marker in running:
            _kill(pgid, marker)
        sys.exit(128 + signum)

    def _handle(self, conn: socket.socket) -> None:
        with conn:
            try:
                request, fds = _read_request(conn)
            except (RequestError, OSError) as e:
                _reply(conn, {"error": str(e)})
                return
            if request.get("ping"):
                for fd in fds:
                    os.close(fd)
                _reply(conn, {"pong": 1})
                return
            try:
                _check(request, fds)
                proc, marker = self._start(request, fds)
            except (RequestError, OSError, ValueError, subprocess.SubprocessError) as e:
                _reply(conn, {"error": f"{type(e).__name__}: {e}"})
                return
            finally:
                for fd in fds:
                    os.close(fd)
            try:
                self._watch(conn, proc, marker)
            finally:
                with self._lock:
                    self._running.pop(proc.pid, None)

    def _start(
        self, request: dict[str, Any], fds: list[int]
    ) -> tuple[subprocess.Popen[bytes], str]:
        if request.get("home"):
            _prepare_home(request["home"])
        os.makedirs(request["cwd"], exist_ok=True)
        marker = uuid.uuid4().hex
        env = {**request["env"], SNIPPET_MARK: marker}
        proc = subprocess.Popen(  # running agents' code is this module's job
            ["/bin/sh", "-c", _OOM_FIRST, "taskgenie-runner", *request["argv"]],
            cwd=request["cwd"],
            env=env,
            stdin=fds[0],
            stdout=fds[1],
            stderr=fds[2],
            start_new_session=True,
            close_fds=True,
        )
        with self._lock:
            self._running[proc.pid] = marker
        return proc, marker

    def _watch(
        self, conn: socket.socket, proc: subprocess.Popen[bytes], marker: str
    ) -> None:
        _reply(conn, {"pid": proc.pid})
        pidfd = os.pidfd_open(proc.pid)
        try:
            with selectors.DefaultSelector() as sel:
                sel.register(conn, selectors.EVENT_READ, "client")
                sel.register(pidfd, selectors.EVENT_READ, "exit")
                while True:
                    events = {key.data for key, _ in sel.select()}
                    if "client" in events and _gone(conn):
                        _kill(proc.pid, marker)
                        proc.wait()
                        return
                    if "exit" in events:
                        break
                code = proc.wait()
                # What it left running: a moment to finish, then stopped.
                deadline = time.monotonic() + GRACE_SECONDS
                sel.unregister(pidfd)
                while _scan(proc.pid, marker) and time.monotonic() < deadline:
                    if sel.select(timeout=0.1) and _gone(conn):
                        _kill(proc.pid, marker)
                        return
                stopped = _kill(proc.pid, marker)
                _reply(conn, {"exit": code, "stopped": stopped})
        finally:
            os.close(pidfd)


def _gone(conn: socket.socket) -> bool:
    """Called when the client's end is readable: it hung up (a client sends
    nothing after its request -- anything else counts as gone too)."""
    try:
        conn.recv(1)
    except OSError:
        pass
    return True


def _reply(conn: socket.socket, message: dict[str, Any]) -> None:
    try:
        conn.sendall((json.dumps(message) + "\n").encode())
    except OSError:
        pass  # the client is gone


# -- the client ----------------------------------------------------------------


def _connect(path: str) -> socket.socket:
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        sock.connect(path)
    except OSError:
        sock.close()
        raise
    return sock


def _send(sock: socket.socket, request: dict[str, Any], fds: list[int]) -> None:
    data = (json.dumps(request) + "\n").encode()
    sent = socket.send_fds(sock, [data], fds)
    if sent < len(data):
        sock.sendall(data[sent:])


def _replies(sock: socket.socket) -> Any:
    buf = b""
    while True:
        while b"\n" in buf:
            line, buf = buf.split(b"\n", 1)
            yield json.loads(line)
        more = sock.recv(1 << 16)
        if not more:
            return
        buf += more


def ping(path: str, timeout: float = 5.0) -> str | None:
    """None if the runner at `path` answers, else what's wrong."""
    try:
        with _connect(path) as sock:
            sock.settimeout(timeout)
            _send(sock, {"ping": True}, [])
            for reply in _replies(sock):
                return None if reply.get("pong") else str(reply.get("error"))
            return "it closed the connection"
    except OSError as e:
        return f"{type(e).__name__}: {e}"


_STOPPED_NOTE = (
    "[taskgenie: it exited, leaving {n} process(es) running in the background; "
    "they were stopped -- whatever a snippet starts ends with it (a server for a "
    "test goes in the same snippet as the test)]\n"
)


def run(path: str, cwd: str, argv: list[str], home: str | None = None) -> int:
    """The client: run `argv` in the runner with this process's stdin,
    stdout, stderr and environment; its exit code."""
    request: dict[str, Any] = {"argv": argv, "cwd": cwd, "env": dict(os.environ)}
    if home:
        request["home"] = home
    try:
        sock = _connect(path)
    except OSError as e:
        print(
            f"[taskgenie: the runner isn't answering ({e}): agents' code runs only "
            "there -- is its container running? (start.cmd / ./start.sh, or "
            "docker compose up)]",
            file=sys.stderr,
        )
        return 125
    with sock:
        _send(sock, request, [0, 1, 2])
        for reply in _replies(sock):
            if "error" in reply:
                print(f"[taskgenie runner: {reply['error']}]", file=sys.stderr)
                return 126
            if "exit" in reply:
                if reply.get("stopped"):
                    print(_STOPPED_NOTE.format(n=reply["stopped"]), file=sys.stderr)
                code = int(reply["exit"])
                if code < 0:  # killed by a signal: so is this
                    sys.stderr.flush()
                    signal.signal(-code, signal.SIG_DFL)
                    os.kill(os.getpid(), -code)
                return code
    print("[taskgenie: the runner stopped mid-run]", file=sys.stderr)
    return 125


def main(args: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m taskgenie.execd")
    sub = parser.add_subparsers(dest="mode", required=True)
    serve = sub.add_parser("serve", help="run the daemon (the runner's container)")
    serve.add_argument("--socket", required=True)
    client = sub.add_parser("run", help="run a command in the runner")
    client.add_argument("--socket", required=True)
    client.add_argument("--cwd", required=True)
    client.add_argument("--home")
    client.add_argument("argv", nargs=argparse.REMAINDER)
    ns = parser.parse_args(args)
    if ns.mode == "serve":
        _Daemon(ns.socket).serve()
        return 0
    argv = ns.argv[1:] if ns.argv[:1] == ["--"] else ns.argv
    if not argv:
        parser.error("run: nothing to run (python -m taskgenie.execd run ... -- argv)")
    return run(ns.socket, ns.cwd, argv, ns.home)


if __name__ == "__main__":
    sys.exit(main())
