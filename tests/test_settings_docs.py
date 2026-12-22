"""The settings as documented (.env.example, README) against what the code and
compose.yaml do with them.

Run: python -m tests.test_settings_docs
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ENV_EXAMPLE = (ROOT / ".env.example").read_text(encoding="utf-8")
README = (ROOT / "README.md").read_text(encoding="utf-8")


def test_the_example_says_the_defaults() -> None:
    """Every install starts as a copy of .env.example, so a value there is the
    default: TASKGENIE_EXEC_TIMEOUT was 600 in the code, the README and the
    comment above it, and 1800 on the line itself."""
    config = (ROOT / "taskgenie" / "config.py").read_text(encoding="utf-8")
    defaults = {
        name: value.strip().strip('"')
        for name, value in re.findall(
            r'_env_(?:int|float)\(\s*"(TASKGENIE_\w+)",\s*([^)]+?)\s*\)', config
        )
    }
    assert defaults["TASKGENIE_EXEC_TIMEOUT"] == "600", defaults
    active = re.findall(r"^(TASKGENIE_\w+)=(.+)$", ENV_EXAMPLE, re.MULTILINE)
    checked = 0
    for name, value in active:
        if name in defaults:
            checked += 1
            assert float(value) == float(defaults[name]), (name, value, defaults[name])
            in_table = re.search(rf"^\| `{name}` \| `([^`]+)` \|", README, re.MULTILINE)
            if in_table:
                assert float(in_table[1]) == float(value), (name, value, in_table[1])
    assert checked > 15, checked
    # Each setting once: a second place says something else sooner or later.
    named = re.findall(r"^#? ?(TASKGENIE_\w+)=", ENV_EXAMPLE, re.MULTILINE)
    twice = {n for n in named if named.count(n) > 1}
    assert not twice, twice
    print("[the_example_says_the_defaults] OK")


def test_what_compose_overrides_is_said() -> None:
    """compose.yaml sets some settings for the container itself: what .env
    said for them (another model server, another port) did nothing, and
    nothing said so."""
    compose = (ROOT / "compose.yaml").read_text(encoding="utf-8")
    service = compose.split("\n  taskgenie:\n", 1)[1]
    block = service.split("    environment:\n", 1)[1].split("    volumes:\n", 1)[0]
    overridden = re.findall(r"^      (TASKGENIE_\w+):", block, re.MULTILINE)
    assert "TASKGENIE_BASE_URL" in overridden and len(overridden) > 5, overridden
    said = README.split("In Docker, `compose.yaml` sets", 1)[1].split("Key vars:")[0]
    for name in overridden:
        assert f"`{name}`" in said, name
    # And what to set instead, for the two that have it.
    for name in set(re.findall(r"\$\{(TASKGENIE_\w+)", service)):
        assert f"`{name}`" in README, name
    print("[what_compose_overrides_is_said] OK")


def main() -> int:
    test_the_example_says_the_defaults()
    test_what_compose_overrides_is_said()
    print("All settings-documentation tests passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
