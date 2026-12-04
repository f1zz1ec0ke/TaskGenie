"""TaskGenie's tests (a package, so `tests.helpers` resolves even when another
`tests` package is installed).

Tests never talk to a real model: they mock it, or run scripts/demo_llm.py
and point the client at it. In case one slips through anyway, the default
endpoint is a closed port, so the call fails at once instead of reaching a
model server (and making it load a model). Set before taskgenie.config is
imported; a .env file doesn't override it.
"""

import os

os.environ["TASKGENIE_BASE_URL"] = "http://127.0.0.1:9/v1"
