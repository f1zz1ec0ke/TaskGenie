"""TaskGenie's tests (a package, so `tests.helpers` resolves even when another
`tests` package is installed).

Set before taskgenie.config is imported (a .env file doesn't override them):

- The default model endpoint is a closed port. Tests never talk to a real
  model -- they mock it, or run scripts/demo_llm.py and point the client at
  it -- and one that slips through must fail at once, not reach a model
  server (and make it load a model).
- The default data and projects directories are a fresh temp directory, so
  a test that doesn't isolate itself can't write into the checkout (where
  `.taskgenie/` may be someone's live sessions).
"""

import os
import tempfile

os.environ["TASKGENIE_BASE_URL"] = "http://127.0.0.1:9/v1"
_scratch = tempfile.mkdtemp(prefix="taskgenie-tests-")
os.environ["TASKGENIE_DATA_DIR"] = os.path.join(_scratch, "data")
os.environ["TASKGENIE_PROJECTS_DIR"] = os.path.join(_scratch, "projects")
