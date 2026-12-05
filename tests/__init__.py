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
  tests runs in: started from this checkout's execd.py, stopped at exit.
"""

import atexit
import os
import shutil
import subprocess
import sys
import tempfile
import time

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

RUNNER_SOCKET = os.path.join(_scratch, "runner", "exec.sock")
_EXECD = os.path.join(
    os.path.dirname(os.path.dirname(__file__)), "taskgenie", "execd.py"
)
if sys.platform == "linux":
    _runner = subprocess.Popen(  # this checkout's own runner
        [sys.executable, _EXECD, "serve", "--socket", RUNNER_SOCKET],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    atexit.register(_runner.kill)
    for _ in range(200):
        if os.path.exists(RUNNER_SOCKET):
            break
        time.sleep(0.02)
    os.environ["TASKGENIE_EXEC_SOCKET"] = RUNNER_SOCKET
