"""What the prompts say, and that they follow the settings; and how settings
are read from the environment.

Standalone: `python -m tests.test_prompts`. No model is used.
"""

from __future__ import annotations

import os
import sys

from taskgenie.config import CONFIG


def test_agents_say_what_tools_are_missing() -> None:
    from taskgenie.prompts import CEO_ROLE_PROMPT, manager_prompt, worker_prompt

    assert "TOOL REQUEST:" in worker_prompt("W", "Lead", "x")
    assert "pass it up unchanged" in manager_prompt("Lead", "CEO", "x")
    assert "## Tool requests" in CEO_ROLE_PROMPT
    print("[agents_say_what_tools_are_missing] OK")


def test_the_browser_note_follows_the_setting() -> None:
    from taskgenie.prompts import manager_prompt, worker_prompt

    saved = CONFIG.exec_browser
    try:
        object.__setattr__(CONFIG, "exec_browser", False)
        assert "REAL BROWSER" not in worker_prompt("W", "L", "x")
        assert "REAL BROWSER" not in manager_prompt("L", "C", "x")
        object.__setattr__(CONFIG, "exec_browser", True)
        assert "sync_playwright" in worker_prompt("W", "L", "x")
        assert "REAL BROWSER" in manager_prompt("L", "C", "x")
    finally:
        object.__setattr__(CONFIG, "exec_browser", saved)
    print("[the_browser_note_follows_the_setting] OK")


def test_tests_go_where_others_can_rerun_them() -> None:
    from taskgenie.prompts import manager_prompt, worker_prompt

    assert "`tests/`" in worker_prompt(
        "W", "Lead", "x"
    ) and "edit_file" in worker_prompt("W", "Lead", "x")
    assert "`tests/`" in manager_prompt("Lead", "CEO", "x")
    print("[tests_go_where_others_can_rerun_them] OK")


def test_settings_say_what_they_mean() -> None:
    from taskgenie.config import _env_bool

    for raw, want in (("on", True), ("Enabled", True), ("off", False), ("", False)):
        os.environ["TG_TEST_FLAG"] = raw
        assert _env_bool("TG_TEST_FLAG", not want) is want, raw
    os.environ["TG_TEST_FLAG"] = "maybe"
    try:
        _env_bool("TG_TEST_FLAG", True)
        raise AssertionError("'maybe' was taken")
    except ValueError:
        pass
    finally:
        del os.environ["TG_TEST_FLAG"]
    print("[settings_say_what_they_mean] OK")


def main() -> int:
    test_agents_say_what_tools_are_missing()
    test_the_browser_note_follows_the_setting()
    test_tests_go_where_others_can_rerun_them()
    test_settings_say_what_they_mean()
    print("All prompt tests passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
