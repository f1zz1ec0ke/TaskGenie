"""TaskGenie's tests (a package, so `tests.helpers` resolves even when another
`tests` package is installed).

Set before taskgenie.config is imported (a .env file doesn't override them,
and the tests don't read one: TASKGENIE_ENV_FILE is empty):

- The default model endpoint is a closed port. Tests never talk to a real
  model -- they mock it, or run scripts/demo_llm.py and point the client at
  it -- and one that slips through must fail at once, not reach a model
  server (and make it load a model).
- The default data and projects directories are a fresh temp directory, so
  a test that doesn't isolate itself can't write into the checkout (where
  `.taskgenie/` may be someone's live sessions). Temp dirs the tests make
  go under it too, and it's removed when the run exits.
"""

import atexit
import os
import shutil
import tempfile

os.environ["TASKGENIE_BASE_URL"] = "http://127.0.0.1:9/v1"
# No .env: a developer's settings (their server's slots, timeouts, model)
# must not change what the tests test.
os.environ["TASKGENIE_ENV_FILE"] = ""
_scratch = tempfile.mkdtemp(prefix="taskgenie-tests-")
os.environ["TASKGENIE_DATA_DIR"] = os.path.join(_scratch, "data")
os.environ["TASKGENIE_PROJECTS_DIR"] = os.path.join(_scratch, "projects")
# Every temp dir a test makes (tempfile.mkdtemp & co.) lands in here, and
# goes when the run ends: a full run used to leave ~200 behind.
os.makedirs(os.path.join(_scratch, "tmp"), exist_ok=True)
tempfile.tempdir = os.path.join(_scratch, "tmp")
atexit.register(shutil.rmtree, _scratch, ignore_errors=True)
