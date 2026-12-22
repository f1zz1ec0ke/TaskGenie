"""TaskGenie's tests (a package, so `tests.helpers` resolves even when another
`tests` package is installed).

They run on Linux, as TaskGenie does: in its image (README: Development) or
in CI. Set up before taskgenie.config is imported:

- No TASKGENIE_* setting from outside: a .env isn't read (TASKGENIE_ENV_FILE
  is empty), and the environment's are dropped -- docker compose puts .env
  in a container's environment. A developer's settings (their server's
  slots, timeouts, model) must not change what the tests test.
- The default model endpoint is a closed port. Tests never talk to a real
  model -- they mock it, or run scripts/demo_llm.py and point the client at
  it -- and one that slips through must fail at once, not reach a model
  server (and make it load a model).
- The data, work and projects folders are a fresh temp directory, so a
  test that doesn't isolate itself can't write into the checkout (where
  `.taskgenie/` may be someone's live sessions). Temp dirs the tests make
  go under it too, and it's removed when the run exits.
- A runner (taskgenie/execd.py) of the tests' own, which agents' code in the
  tests runs in: started from this checkout's execd.py, stopped when the
  tests' process ends (however it ends). Run as root (with the runner's
  capabilities), it's started as root, as in compose.yaml, and the tests go
  on as the image's user (uid 1000).
"""

import atexit
import os
import shutil
import subprocess
import sys
import tempfile
import time

_EXECD = os.path.join(
    os.path.dirname(os.path.dirname(__file__)), "taskgenie", "execd.py"
)


# Starts the runner and stops it when the tests' process is gone, however it
# ended: its end of the pipe closes. (Not the tests' own job: run as root,
# they're uid 1000 by then and can't signal it. Each run left one behind,
# looking through /proc twice a second.)
_UNTIL_WE_END = (
    "import os, shutil, subprocess, sys\n"
    "execd, path = sys.argv[1:]\n"
    "argv = [sys.executable, execd, 'serve', '--socket', path]\n"
    "runner = subprocess.Popen(argv, stdin=subprocess.DEVNULL)\n"
    "sys.stdin.read()\n"
    "runner.terminate()\n"
    "runner.wait()\n"
    "shutil.rmtree(os.path.dirname(path), ignore_errors=True)\n"
)


def _start_runner(socket_path: str) -> subprocess.Popen[bytes]:
    runner = subprocess.Popen(  # this checkout's own runner
        [sys.executable, "-c", _UNTIL_WE_END, _EXECD, socket_path],
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    for _ in range(200):
        if os.path.exists(socket_path):
            break
        time.sleep(0.02)
    return runner


# Run as root (in the image, with the runner's capabilities: README,
# Development): the runner starts as root, as compose.yaml has it -- its
# socket in a folder of root's -- and the tests go on as the image's user.
RUNNER_AS_ROOT = sys.platform == "linux" and os.geteuid() == 0
if RUNNER_AS_ROOT:
    _socket_dir = tempfile.mkdtemp(prefix="taskgenie-tests-runner-")
    os.chmod(_socket_dir, 0o755)
    RUNNER_SOCKET = os.path.join(_socket_dir, "exec.sock")
    _runner = _start_runner(RUNNER_SOCKET)
    os.setgroups([])
    os.setgid(1000)
    os.setuid(1000)
    os.environ["HOME"] = "/home/taskgenie"

for _key in [k for k in os.environ if k.startswith("TASKGENIE_")]:
    del os.environ[_key]
os.environ["TASKGENIE_BASE_URL"] = "http://127.0.0.1:9/v1"
os.environ["TASKGENIE_ENV_FILE"] = ""
_scratch = tempfile.mkdtemp(prefix="taskgenie-tests-")
os.environ["TASKGENIE_DATA_DIR"] = os.path.join(_scratch, "data")
os.environ["TASKGENIE_WORK_DIR"] = os.path.join(_scratch, "work")
os.environ["TASKGENIE_PROJECTS_DIR"] = os.path.join(_scratch, "projects")
# Every temp dir a test makes (tempfile.mkdtemp & co.) lands in here, and
# goes when the run ends: a full run used to leave ~200 behind.
os.makedirs(os.path.join(_scratch, "tmp"), exist_ok=True)
tempfile.tempdir = os.path.join(_scratch, "tmp")
atexit.register(shutil.rmtree, _scratch, ignore_errors=True)

if sys.platform == "linux":
    if not RUNNER_AS_ROOT:
        RUNNER_SOCKET = os.path.join(_scratch, "runner", "exec.sock")
        _runner = _start_runner(RUNNER_SOCKET)
    os.environ["TASKGENIE_EXEC_SOCKET"] = RUNNER_SOCKET
