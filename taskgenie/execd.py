"""The runner: where agents' code (and, in a container of their own, MCP
servers) runs.

TaskGenie never runs code its agents wrote, or commands they chose, itself:
the runner does, in a container of its own (compose.yaml's `runner`
service). It shares only the projects folder (deliverables) and the work
folder (agents' scratch, sessions' homes, download caches) with TaskGenie's
container -- not TaskGenie's data (sessions, the web token), its environment
(the model server's key) or its processes. MCP servers run in another
container (the `mcp` service) by the same means: agents' code can't reach
their processes, environment or files either.

Three parts, all in this file (standard library only: TaskGenie's side runs
it with `python -I` on the file itself):

- `serve` -- the daemon. It listens on a Unix socket in a volume TaskGenie's
  container mounts too. A connection is one run: a JSON line (`argv`, `cwd`,
  `env`, optionally a `home` to prepare) sent with three file descriptors --
  the run's stdin, stdout and stderr -- passed over the socket (SCM_RIGHTS).
  It answers `{"pid": n}` and, when the run has ended, `{"exit": code,
  "stopped": k}`; if the connection closes first (the client was killed: a
  timeout, a cancelled call), it ends the run at once.

  In the container the daemon is root, with only the capabilities to switch
  users and to kill (compose.yaml), and runs every run as the unprivileged
  user (uid 1000, TaskGenie's own: files keep one owner). Agents' code then
  can't touch the daemon -- not signal it, not trace it -- and can't replace
  its socket, whose folder is root's. Run as anyone else (tests, a checkout),
  it runs runs as itself.

- `supervise` -- one per run, started by the daemon as the daemon's own user
  (root in the container: a run can't signal, stop or trace it). It starts
  the run's process -- `start`, as the run's user, which prepares the home
  and then becomes the run -- and is its "subreaper"
  (PR_SET_CHILD_SUBREAPER), so everything the process starts stays its
  descendant -- even what daemonizes, starts a new session or clears its
  environment. When the process exits (after a moment for what it left
  running to finish), or when told to stop, it kills every descendant until
  there are none, and reports the exit code and how many it stopped. The
  daemon is a subreaper too: whatever a supervisor that died leaves behind
  comes to it, and is killed, all of it.

Only TaskGenie may ask for a run: a connection from a process descended
from the daemon -- a run, or anything one started -- is refused. (A run
starting runs would be one the supervisor doesn't hold: it outlived the call,
its timeout and the concurrency cap.)

- `run` -- the client, a stand-in for the process in TaskGenie's container:
  `python -I .../taskgenie/execd.py run --socket S --cwd DIR -- argv...`
  passes on its own stdin, stdout, stderr and environment, waits, and exits
  as the process did (killed by a signal: by the same signal). So TaskGenie
  starts it like any program, reads its output from its own pipes, and
  killing it stops the run. (`-I`, on this file: the client must never
  import from a folder agents can write to -- their `pip install --user`
  lands in the sessions' homes.)
"""

from __future__ import annotations

import argparse
import contextlib
import ctypes
import errno
import json
import os
import selectors
import signal
import socket
import stat
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

# How long what a process left running may keep going after it exits (a
# moment to finish its output), before it's stopped.
GRACE_SECONDS = 2.0
# The most a request may be (its argv carries a snippet's code), and how long
# reading it may take.
MAX_REQUEST_BYTES = 8 * 1024 * 1024
REQUEST_SECONDS = 30.0
# What a session's home needs (`_prepare_home`), relative to it.
HOME_DIRS = ("tmp", ".config", ".cache", ".local/share", ".npm-global/bin")
# Global Node packages not linked into a session's npm folder: npm itself,
# which a session upgrading would break, and corepack.
_NOT_LINKED = frozenset({"npm", "corepack"})
# The user runs run as when the daemon is root (the image's `taskgenie`).
RUN_AS_UID = int(os.environ.get("TASKGENIE_RUNNER_UID", "1000"))
RUN_AS_GID = int(os.environ.get("TASKGENIE_RUNNER_GID", "1000"))
_PR_SET_CHILD_SUBREAPER = 36
# A supervisor's environment: the daemon's path and the user runs run as.
_SUPERVISOR_ENV = {
    k: v
    for k, v in os.environ.items()
    if k in ("PATH", "TASKGENIE_RUNNER_UID", "TASKGENIE_RUNNER_GID")
}


class RequestError(ValueError):
    """A request the daemon won't run: malformed, or not runnable."""


def _become_subreaper() -> None:
    """Orphaned descendants are reparented to this process, not to init."""
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(_PR_SET_CHILD_SUBREAPER, 1, 0, 0, 0) != 0:
        err = ctypes.get_errno()
        raise OSError(err, f"prctl(PR_SET_CHILD_SUBREAPER): {os.strerror(err)}")


def _processes() -> dict[int, tuple[int, str, int]]:
    """Every process: pid -> (parent pid, state, start time)."""
    out = {}
    for entry in os.scandir("/proc"):
        if not entry.name.isdigit():
            continue
        try:
            with open(f"/proc/{entry.name}/stat", "rb") as f:
                fields = f.read().rsplit(b")", 1)[1].split()
            out[int(entry.name)] = (int(fields[1]), fields[0].decode(), int(fields[19]))
        except (OSError, IndexError, ValueError):
            continue  # gone meanwhile
    return out


def _start_time(pid: int) -> int | None:
    try:
        with open(f"/proc/{pid}/stat", "rb") as f:
            return int(f.read().rsplit(b")", 1)[1].split()[19])
    except (OSError, IndexError, ValueError):
        return None


def _kill(pid: int, start: int | None, sig: int) -> bool:
    """Signal `pid` if it's still the process a scan saw (same start time):
    a pid freed and reused meanwhile -- by anything here, the daemon's own
    threads included: this runs as root -- is left alone. (Through a pidfd:
    checked, then signalled, it can't change in between.)"""
    try:
        fd = os.pidfd_open(pid)
    except OSError as e:
        # No pidfds (an old kernel, a seccomp profile): checked, then killed
        # by pid -- a narrow window, rather than killing nothing.
        if e.errno in (errno.ENOSYS, errno.EPERM) and (
            start is None or _start_time(pid) == start
        ):
            try:
                os.kill(pid, sig)
                return True
            except OSError:
                return False
        return False  # gone (or a thread, not a process)
    try:
        if start is not None and _start_time(pid) != start:
            return False
        signal.pidfd_send_signal(fd, sig)
        return True
    except OSError:
        return False
    finally:
        os.close(fd)


def _descendants(
    root: int, table: dict[int, tuple[int, str, int]] | None = None
) -> set[int]:
    """The live (not yet exited) processes descended from `root`."""
    table = _processes() if table is None else table
    children: dict[int, list[int]] = {}
    for pid, (ppid, _state, _start) in table.items():
        children.setdefault(ppid, []).append(pid)
    found: set[int] = set()
    todo = list(children.get(root, []))
    while todo:
        pid = todo.pop()
        if pid in found:
            continue
        found.add(pid)
        todo.extend(children.get(pid, []))
    return {p for p in found if table.get(p, (0, "Z", 0))[1] != "Z"}


def _parent(pid: int) -> int | None:
    try:
        with open(f"/proc/{pid}/stat", "rb") as f:
            return int(f.read().rsplit(b")", 1)[1].split()[1])
    except (OSError, IndexError, ValueError):
        return None


def _descends_from(pid: int, ancestor: int) -> bool:
    """Whether `pid` is `ancestor` or below it. A pid that's gone counts as
    below (a caller that vanished: refused rather than trusted)."""
    seen = 0
    while pid > 1:
        if pid == ancestor:
            return True
        parent = _parent(pid)
        if parent is None or seen > 65536:
            return True  # (gone; or deeper than any real chain: refused)
        pid, seen = parent, seen + 1
    return pid == ancestor


def _kill_trees(roots: list[int], table: dict[int, tuple[int, str, int]]) -> None:
    """SIGKILL every process in the trees under `roots`, stopped first so
    none of them can start another meanwhile."""
    tree: set[int] = set()
    for root in roots:
        tree |= {root} | _descendants(root, table)
    for sig in (signal.SIGSTOP, signal.SIGKILL):
        for pid in tree:
            _kill(pid, table.get(pid, (0, "", None))[2], sig)


def _reap() -> list[tuple[int, int]]:
    """Collect every exited child (an adopted orphan, or the run's own
    process): (pid, exit code; negative for a signal)."""
    done: list[tuple[int, int]] = []
    while True:
        try:
            pid, status = os.waitpid(-1, os.WNOHANG)
        except ChildProcessError:
            return done
        if pid == 0:
            return done
        done.append((pid, os.waitstatus_to_exitcode(status)))


# -- a session's home --------------------------------------------------------------


def _package_of(target: str) -> str | None:
    """The package a global command's link points into: "typescript" for
    ../lib/node_modules/typescript/bin/tsc, "@scope/name" for a scoped one."""
    parts = Path(target).parts
    if parts[:3] != ("..", "lib", "node_modules") or len(parts) < 5:
        return None
    return "/".join(parts[3:5]) if parts[3].startswith("@") else parts[3]


def _node_root() -> str | None:
    """The image's global Node packages' folder (`npm root -g`), looked up by
    the daemon when it starts -- before its orphan reaper runs: npm is its
    child, and the reaper killed it (every session then went without the
    image's commands, for the daemon's life) -- and handed to each run's
    `start` (a Node start-up per run otherwise: ~120 ms). None without
    npm."""
    # The image's global folder -- not a session's: a run's environment points
    # npm's prefix at the session.
    env = {
        k: v for k, v in os.environ.items() if not k.lower().startswith("npm_config_")
    }
    try:
        root = subprocess.run(
            ["npm", "root", "-g"],
            capture_output=True,
            text=True,
            timeout=60,
            check=True,
            env=env,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None
    return root or None


def _global_node_packages(
    node_root: str | None,
) -> tuple[Path, tuple[tuple[str, str, str], ...]]:
    """The global Node packages' folder and their commands: (name, link
    target relative to the bin folder, package)."""
    if not node_root:
        return Path(), ()
    root = Path(node_root)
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


def _link_node_globals(prefix: Path, node_root: str | None) -> None:
    """Make the image's global Node packages a session's own global ones, as
    links: its npm folder (`npm_config_prefix`: what `npm -g` installs into)
    gets lib/node_modules/<package> -> the image's package, and bin/<command>
    -> ../lib/node_modules/<package>/... like an install of its own. npx
    finds the commands (it looks in the project and the global folder, never
    PATH: without these, `npx tsc` runs whatever registry package is called
    "tsc"), and `npm -g` can replace them -- a command linked from outside
    a package (a link straight to the image's) made npm refuse (EEXIST)."""
    root, commands = _global_node_packages(node_root)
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


def _prepare_home(home: str, node_root: str | None) -> None:
    for sub in HOME_DIRS:
        Path(home, sub).mkdir(parents=True, exist_ok=True)
    _link_node_globals(Path(home, ".npm-global"), node_root)


# -- the run's first step (as the run's user) ----------------------------------------


def start(
    cwd: str, home: str | None, argv: list[str], node_root: str | None = None
) -> int:
    """Prepare the home, go to `cwd` and become `argv` -- as the run's user
    (the supervisor, root, never touches a folder agents' code can change)."""
    try:
        # The kernel's out-of-memory killer takes runs first: a snippet using
        # all the memory is stopped, not the runner.
        with open("/proc/self/oom_score_adj", "w") as f:
            f.write("1000")
    except OSError:
        pass
    try:
        if home:
            _prepare_home(home, node_root)
        os.makedirs(cwd, exist_ok=True)
        os.chdir(cwd)
        # Python ignores these; a program it execs would inherit that (`yes |
        # head` would end in an error instead of quietly).
        for sig in (signal.SIGPIPE, signal.SIGXFSZ):
            signal.signal(sig, signal.SIG_DFL)
        sys.stdout.flush()
        os.execvp(argv[0], argv)  # running agents' code is this module's job
    except OSError as e:
        print(f"[taskgenie runner: couldn't start {argv[0]}: {e}]", file=sys.stderr)
        return 127 if isinstance(e, FileNotFoundError) else 126
    return 126  # (execvp doesn't return)


# -- the supervisor (one per run, as the daemon's user) -----------------------------


def _read_env(env_fd: int) -> dict[str, str]:
    """The run's environment, from the daemon's pipe (never the supervisor's
    own: as root, it mustn't take LD_PRELOAD and the like from a request)."""
    chunks = []
    while chunk := os.read(env_fd, 1 << 16):
        chunks.append(chunk)
    os.close(env_fd)
    env = json.loads(b"".join(chunks))
    return {str(k): str(v) for k, v in env.items()}


def supervise(
    status_fd: int,
    env_fd: int,
    cwd: str,
    home: str | None,
    argv: list[str],
    node_root: str | None = None,
) -> int:
    """Run `argv` and end everything it starts; report on `status_fd`."""
    _become_subreaper()
    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_a: stop.set())
    code: int | None = None
    proc: subprocess.Popen[bytes] | None = None
    stage = [sys.executable, "-I", os.path.abspath(__file__), "start", "--cwd", cwd]
    if home:
        stage += ["--home", home]
        if node_root:
            stage += ["--node-root", node_root]
    user: dict[str, Any] = (
        {"user": RUN_AS_UID, "group": RUN_AS_GID, "extra_groups": []}
        if os.geteuid() == 0
        else {}
    )
    try:
        proc = subprocess.Popen(
            [*stage, "--", *argv],
            env=_read_env(env_fd),
            start_new_session=True,
            close_fds=True,
            **user,
        )
    except (OSError, ValueError) as e:
        print(f"[taskgenie runner: couldn't start {argv[0]}: {e}]", file=sys.stderr)
        code = 126
    me = os.getpid()
    # Until the process exits (or the daemon says stop): collect what exits.
    while proc is not None and code is None and not stop.is_set():
        for pid, status in _reap():
            if pid == proc.pid:
                code = status
        if code is None:
            time.sleep(0.05)
    # Ended by the runner (stopped or restarted, or the call went) -- not by
    # the kernel, and not after it had finished: then it's no "out of memory",
    # and no "run it again" either.
    interrupted = proc is not None and code is None
    # What it left running: a moment to finish, then stopped -- all of it,
    # however it left the process's group or session (it's still ours).
    deadline = time.monotonic() + GRACE_SECONDS
    while not stop.is_set() and time.monotonic() < deadline and _descendants(me):
        _reap()
        time.sleep(0.05)
    stopped: set[int] = set()
    for _ in range(200):  # until a pass finds nothing (a fork loop races us)
        table = _processes()
        live = _descendants(me, table)
        if not live:
            break
        for pid in live:
            if _kill(pid, table[pid][2], signal.SIGKILL):
                stopped.add(pid)
        time.sleep(0.01)
        _reap()
    if proc is not None and code is None:
        for pid, status in _reap():
            if pid == proc.pid:
                code = status
    if proc is not None:
        stopped.discard(proc.pid)
    report = {
        "exit": code if code is not None else -signal.SIGKILL,
        "stopped": len(stopped),
        "interrupted": interrupted,
    }
    try:
        os.write(status_fd, (json.dumps(report) + "\n").encode())
    except OSError:
        pass
    return 0


# -- the daemon --------------------------------------------------------------------


def _read_request(conn: socket.socket) -> tuple[dict[str, Any], list[int]]:
    conn.settimeout(REQUEST_SECONDS)  # (a peer that connects and says nothing)
    data, fds, _flags, _addr = socket.recv_fds(conn, 1 << 16, 3)
    try:
        buf = bytearray(data)
        while b"\n" not in buf:
            if len(buf) > MAX_REQUEST_BYTES:
                raise RequestError("the request is too large")
            more = conn.recv(1 << 16)
            if not more:
                raise RequestError("the connection closed mid-request")
            buf += more
        request = json.loads(bytes(buf).split(b"\n", 1)[0])
        if not isinstance(request, dict):
            raise RequestError("the request isn't a JSON object")
        conn.settimeout(None)
    except Exception as e:  # malformed: JSON, UTF-8, nesting -- never leak the fds
        for fd in fds:
            os.close(fd)
        if isinstance(e, RequestError):
            raise
        raise RequestError(f"a malformed request ({type(e).__name__})") from None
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


class _Daemon:
    def __init__(self, path: str) -> None:
        self.path = path
        self.root = os.geteuid() == 0
        self._lock = threading.Lock()
        self._supervisors: dict[int, subprocess.Popen[bytes]] = {}
        self.node_root: str | None = None

    def serve(self) -> None:
        _become_subreaper()
        folder = Path(self.path).parent
        folder.mkdir(parents=True, exist_ok=True)
        if self.root:
            st = os.stat(folder)
            if st.st_uid != 0 or st.st_mode & (stat.S_IWGRP | stat.S_IWOTH):
                # Agents' code could replace the socket there (and take every
                # run): the image makes it root's (a volume takes its owner
                # from the image's folder).
                sys.exit(
                    f"taskgenie runner: {folder} must be root's and not writable by "
                    f"others (it's uid {st.st_uid}, mode {oct(st.st_mode & 0o777)})"
                )
        if os.path.lexists(self.path):
            os.unlink(self.path)  # a previous run's
        server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        # Root's socket: anyone may connect (TaskGenie runs as another user;
        # a run connecting can only start runs as itself). Otherwise: this
        # user only, from the start.
        old = os.umask(0o111 if self.root else 0o177)
        try:
            server.bind(self.path)
        finally:
            os.umask(old)
        server.listen(64)
        signal.signal(signal.SIGTERM, self._stop)
        signal.signal(signal.SIGINT, self._stop)
        self.node_root = _node_root()  # (before the reaper: see _node_root)
        threading.Thread(target=self._reap_orphans, daemon=True).start()
        print(f"taskgenie runner: listening on {self.path}", flush=True)
        while True:
            # A full process table (a fork bomb at the pids limit) or file
            # table fails this connection -- never the daemon, which every
            # session's runs need.
            try:
                conn, _ = server.accept()
            except OSError:
                time.sleep(0.1)
                continue
            try:
                threading.Thread(target=self._handle, args=(conn,), daemon=True).start()
            except (RuntimeError, OSError):
                conn.close()
                time.sleep(0.1)

    def _stop(self, signum: int, _frame: Any) -> None:
        with self._lock:
            running = list(self._supervisors.values())
        for proc in running:
            proc.terminate()  # the supervisor ends its run
        deadline = time.monotonic() + 3
        for proc in running:
            try:
                proc.wait(max(0.0, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                proc.kill()
        sys.exit(128 + signum)

    def _reap_orphans(self) -> None:
        """Whatever comes to the daemon that isn't a run's supervisor -- left
        by a supervisor that died -- is killed, with everything under it (one
        process a pass let a chain that replaces itself live on), and
        collected."""
        me = os.getpid()
        while True:
            time.sleep(0.5)
            try:
                with self._lock:
                    mine = set(self._supervisors)
                    table = _processes()
                    strays = [
                        pid
                        for pid, (ppid, _state, _start) in table.items()
                        if ppid == me and pid not in mine
                    ]
                    _kill_trees(strays, table)
                    for pid in strays:
                        try:
                            os.waitpid(pid, os.WNOHANG)
                        except ChildProcessError:
                            pass
            except Exception as e:  # noqa: BLE001 -- (out of fds, say) the next pass
                print(f"taskgenie runner: reaping: {e}", file=sys.stderr)

    def _from_a_run(self, conn: socket.socket) -> bool:
        """Whether the peer is the daemon's descendant: a run, or anything
        one started. TaskGenie's client is in another container (its pid
        isn't visible here: 0), the healthcheck isn't below the daemon."""
        try:
            pid, _uid, _gid = struct.unpack(
                "3i",
                conn.getsockopt(
                    socket.SOL_SOCKET, socket.SO_PEERCRED, struct.calcsize("3i")
                ),
            )
        except OSError:
            return True
        return pid != 0 and _descends_from(pid, os.getpid())

    def _handle(self, conn: socket.socket) -> None:
        with conn:
            if self._from_a_run(conn):
                _reply(
                    conn,
                    {
                        "error": "runs can't start runs (this socket is TaskGenie's): "
                        "start what you need from your own code"
                    },
                )
                return
            try:
                request, fds = _read_request(conn)
            except (RequestError, OSError) as e:
                _reply(conn, {"error": str(e)})
                return
            try:
                if request.get("ping"):
                    _reply(conn, {"pong": 1})
                    return
                _check(request, fds)
                proc, status = self._start(request, fds)
            except Exception as e:  # noqa: BLE001 -- reported to the client
                _reply(conn, {"error": f"{type(e).__name__}: {e}"})
                return
            finally:
                for fd in fds:
                    os.close(fd)
            try:
                self._watch(conn, proc, status)
            finally:
                os.close(status)
                with self._lock:
                    self._supervisors.pop(proc.pid, None)

    def _start(
        self, request: dict[str, Any], fds: list[int]
    ) -> tuple[subprocess.Popen[bytes], int]:
        status_r, status_w = os.pipe()
        env_r, env_w = os.pipe()
        argv = [
            sys.executable,
            "-I",
            os.path.abspath(__file__),
            "supervise",
            "--status-fd",
            str(status_w),
            "--env-fd",
            str(env_r),
            "--cwd",
            request["cwd"],
        ]
        if request.get("home"):
            argv += ["--home", request["home"]]
            if self.node_root:
                argv += ["--node-root", self.node_root]
        argv += ["--", *request["argv"]]
        try:
            try:
                with self._lock:  # (registered before the orphan reaper looks)
                    # As the daemon's user (root in the container): the run
                    # can't kill its supervisor and so outlive it. Its own
                    # environment, not the request's (see _read_env).
                    proc = subprocess.Popen(
                        argv,
                        env=_SUPERVISOR_ENV,
                        stdin=fds[0],
                        stdout=fds[1],
                        stderr=fds[2],
                        pass_fds=(status_w, env_r),
                        start_new_session=True,
                        close_fds=True,
                    )
                    self._supervisors[proc.pid] = proc
            finally:
                os.close(status_w)
                os.close(env_r)
            data = memoryview(json.dumps(request["env"]).encode())
            try:
                while data:
                    data = data[os.write(env_w, data) :]
            except OSError:
                pass  # the supervisor died: it reports nothing, and the run ends
        except BaseException:
            os.close(status_r)
            raise
        finally:
            os.close(env_w)
        return proc, status_r

    def _watch(
        self, conn: socket.socket, proc: subprocess.Popen[bytes], status: int
    ) -> None:
        _reply(conn, {"pid": proc.pid})
        report = b""
        with selectors.DefaultSelector() as sel:
            sel.register(conn, selectors.EVENT_READ, "client")
            sel.register(status, selectors.EVENT_READ, "status")
            while True:
                events = {key.data for key, _ in sel.select()}
                if "client" in events:
                    # The client went (killed: a timeout, a cancelled call):
                    # the supervisor ends the run -- or, if it doesn't, is
                    # killed, and the orphan reaper ends what it leaves.
                    _gone(conn)
                    proc.terminate()
                    try:
                        proc.wait(5)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()
                    return
                if "status" in events:
                    chunk = os.read(status, 4096)
                    report += chunk
                    if not chunk or b"\n" in report:
                        break
        proc.wait()
        try:
            result = json.loads(report.split(b"\n", 1)[0])
        except ValueError:
            # The supervisor was killed (by the run itself, say).
            result = {"exit": -signal.SIGKILL, "stopped": 0}
        _reply(
            conn,
            {
                "exit": int(result.get("exit", -signal.SIGKILL)),
                "stopped": int(result.get("stopped", 0)),
                "interrupted": bool(result.get("interrupted", False)),
            },
        )


def _gone(conn: socket.socket) -> None:
    """Called when the client's end is readable: it hung up (a client sends
    nothing after its request -- anything else counts as gone too)."""
    try:
        conn.recv(1)
    except OSError:
        pass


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
        try:
            more = sock.recv(1 << 16)
        except ConnectionResetError:  # (it went before it read the request)
            return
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
    except (OSError, ValueError) as e:
        return f"{type(e).__name__}: {e}"


_STOPPED_NOTE = (
    "[taskgenie: it exited, leaving {n} process(es) running in the background; "
    "they were stopped -- whatever a snippet starts ends with it (a server for a "
    "test goes in the same snippet as the test)]\n"
)
_INTERRUPTED_NOTE = (
    "[taskgenie: stopped -- the runner was stopped or restarted while it ran; run "
    "it again]\n"
)
_KILLED_NOTE = (
    "[taskgenie: killed (SIGKILL) -- most likely out of memory: all agents' code "
    "together has the runner's memory limit. Use less at once (smaller batches, "
    "fewer browsers), or say so in your report]\n"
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
        with contextlib.suppress(ConnectionError):  # (gone already: no reply)
            _send(sock, request, [0, 1, 2])
        for reply in _replies(sock):
            if "error" in reply:
                print(f"[taskgenie runner: {reply['error']}]", file=sys.stderr)
                return 126
            if "exit" in reply:
                if reply.get("stopped"):
                    print(_STOPPED_NOTE.format(n=reply["stopped"]), file=sys.stderr)
                code = int(reply["exit"])
                if reply.get("interrupted"):
                    print(_INTERRUPTED_NOTE, file=sys.stderr)
                elif code == -signal.SIGKILL:
                    print(_KILLED_NOTE, file=sys.stderr)
                if code < 0:  # killed by a signal: so is this
                    sys.stderr.flush()
                    sig = -code
                    if sig not in (signal.SIGKILL, signal.SIGSTOP):
                        try:
                            signal.signal(sig, signal.SIG_DFL)
                        except (OSError, ValueError):
                            return 128 + sig
                    os.kill(os.getpid(), sig)
                    return 128 + sig
                return code
    print("[taskgenie: the runner stopped mid-run]", file=sys.stderr)
    return 125


def main(args: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="taskgenie/execd.py")
    sub = parser.add_subparsers(dest="mode", required=True)
    serve = sub.add_parser("serve", help="run the daemon (in the runner's container)")
    serve.add_argument("--socket", required=True)
    check = sub.add_parser("ping", help="exit 0 if the daemon answers (a healthcheck)")
    check.add_argument("--socket", required=True)
    sup = sub.add_parser("supervise", help="(the daemon's: one run)")
    sup.add_argument("--status-fd", type=int, required=True)
    sup.add_argument("--env-fd", type=int, required=True)
    sup.add_argument("--cwd", required=True)
    sup.add_argument("--home")
    sup.add_argument("--node-root")
    sup.add_argument("argv", nargs=argparse.REMAINDER)
    first = sub.add_parser("start", help="(the supervisor's: become the run)")
    first.add_argument("--cwd", required=True)
    first.add_argument("--home")
    first.add_argument("--node-root")
    first.add_argument("argv", nargs=argparse.REMAINDER)
    client = sub.add_parser("run", help="run a command in the runner")
    client.add_argument("--socket", required=True)
    client.add_argument("--cwd", required=True)
    client.add_argument("--home")
    client.add_argument("argv", nargs=argparse.REMAINDER)
    ns = parser.parse_args(args)
    if ns.mode == "serve":
        _Daemon(ns.socket).serve()
        return 0
    if ns.mode == "ping":
        problem = ping(ns.socket)
        if problem:
            print(problem, file=sys.stderr)
        return 1 if problem else 0
    argv = ns.argv[1:] if ns.argv[:1] == ["--"] else ns.argv
    if not argv:
        parser.error(f"{ns.mode}: nothing to run (... -- argv)")
    if ns.mode == "supervise":
        return supervise(ns.status_fd, ns.env_fd, ns.cwd, ns.home, argv, ns.node_root)
    if ns.mode == "start":
        return start(ns.cwd, ns.home, argv, ns.node_root)
    return run(ns.socket, ns.cwd, argv, ns.home)


if __name__ == "__main__":
    sys.exit(main())
