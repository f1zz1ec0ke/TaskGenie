"""The report: rendered to HTML that loads nothing and goes nowhere, written
next to the work without touching the team's own README, and in the view.

Standalone: `python -m tests.test_reports`. No model is used.
"""

from __future__ import annotations

import asyncio
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

from taskgenie import agent as agent_module
from taskgenie.artifacts import render_markdown
from taskgenie.events import Event
from taskgenie.runner import (
    REPORT_FILE,
    RunOptions,
    SessionManager,
    write_project_readme,
)
from taskgenie.session import Session
from tests.fakes import reply
from tests.helpers import isolated, quiet_console, tc

# -- the page -----------------------------------------------------------------------


def test_the_report_page_loads_nothing_remote() -> None:
    from taskgenie.artifacts import _wrap_html

    page = _wrap_html("t", "<p><img src='https://evil.example/x.png'></p>", {})
    assert (
        "Content-Security-Policy" in page
        and "default-src 'none'" in page
        and "img-src data:" in page
    )
    print("[the_report_page_loads_nothing_remote] OK")


def test_reports_dont_load_images_or_navigate_away() -> None:
    html = render_markdown("![zip](/api/export) [docs](https://example.com)")
    assert "<img" not in html and "/api/export" not in html and "[zip]" in html
    assert 'target="_blank"' in html and "noopener" in html
    print("[reports_dont_load_images_or_navigate_away] OK")


def test_reports_are_rendered_once() -> None:
    from taskgenie.artifacts import REPORT_HTML_VERSION, render_report
    from taskgenie.viewmodel import ViewModel

    html, excerpt = render_report("**done**")
    vm = ViewModel("s")
    vm.apply(
        Event(
            "report",
            "ceo",
            "CEO",
            session_id="s",
            data={
                "report": "**done**",
                "report_html": html,
                "excerpt_html": excerpt,
                "html_v": REPORT_HTML_VERSION,
            },
        )
    )
    assert vm.report["report_html"] == html
    old = ViewModel("s")
    old.apply(
        Event(
            "report",
            "ceo",
            "CEO",
            session_id="s",
            data={"report": "**done**", "report_html": "<img src=x onerror=alert(1)>"},
        )
    )
    assert "onerror" not in old.report["report_html"], "an old log's HTML isn't trusted"
    print("[reports_are_rendered_once] OK")


# -- the README ---------------------------------------------------------------------


def test_the_report_keeps_off_the_teams_readme(tmp_path: Path) -> None:
    with isolated(tmp_path):
        session = Session.create("readme")
        readme = session.project_dir / "README.md"
        path, digest = write_project_readme(session, "first report")
        assert path == readme and digest
        session.data.readme_digest = digest
        # Ours and unchanged: the next report replaces it.
        path, digest = write_project_readme(session, "second report")
        assert path == readme and "second report" in readme.read_text(encoding="utf-8")
        session.data.readme_digest = digest
        # A worker rewrote it: theirs stays, the report goes beside it.
        readme.write_text("# mytool\n\npip install mytool\n", encoding="utf-8")
        path, digest = write_project_readme(session, "third report")
        assert path.name == REPORT_FILE and digest is None
        assert readme.read_text(encoding="utf-8").startswith("# mytool")
        assert "third report" in path.read_text(encoding="utf-8")
    print("[the_report_keeps_off_the_teams_readme] OK")


class _DoneLLM:
    async def model_name(self) -> str:
        return "done"

    async def chat(self, messages, tools=None, **_kwargs):
        return reply(tc("c", "complete", report="all done"))


async def test_a_locked_readme_doesnt_crash_the_session(tmp_path: Path) -> None:
    with isolated(tmp_path):
        agent_module.LLM = _DoneLLM()
        from taskgenie import runner as runner_module

        real = runner_module.write_project_readme

        def locked(*_a: Any, **_k: Any) -> Any:
            raise PermissionError(13, "Access is denied", "README.md")

        runner_module.write_project_readme = locked
        manager = SessionManager(
            broker=None, console=quiet_console(), options=RunOptions(headless=True)
        )
        try:
            active = manager.start_new("finish anyway")
            assert await asyncio.wait_for(active.wait(), 10) == 0
        finally:
            runner_module.write_project_readme = real
            await manager.shutdown()
        assert Session.load(active.session_id).data.status == "done"
    print("[a_locked_readme_doesnt_crash_the_session] OK")


def test_the_readme_isnt_waited_on(tmp_path: Path) -> None:
    """A pipe named README.md: the end of the CEO's turn waited on it forever."""
    if not hasattr(os, "mkfifo"):
        print("[the_readme_isnt_waited_on] skipped (no named pipes here)")
        return
    from concurrent.futures import ThreadPoolExecutor

    with isolated(tmp_path):
        session = Session.create("pipe")
        session.project_dir.mkdir(parents=True, exist_ok=True)
        os.mkfifo(session.project_dir / "README.md")
        with ThreadPoolExecutor(1) as pool:
            written = pool.submit(write_project_readme, session, "the report").result(
                timeout=10
            )
        assert written is not None and written[0].name == "TASKGENIE_REPORT.md", written
    print("[the_readme_isnt_waited_on] OK")


# -- in the view --------------------------------------------------------------------


def test_the_view_makes_its_own_report_html() -> None:
    from taskgenie.events import Event
    from taskgenie.viewmodel import ViewModel

    vm = ViewModel("s")
    vm.apply(
        Event(
            "report",
            "ceo",
            "CEO",
            data={"report": "**done**", "report_html": "<img src=x onerror=alert(1)>"},
            session_id="s",
        )
    )
    assert (
        "onerror" not in vm.report["report_html"]
        and "<strong>done</strong>" in vm.report["report_html"]
    )
    print("[the_view_makes_its_own_report_html] OK")


def test_the_last_report_is_the_last_one() -> None:
    import json

    from taskgenie.artifacts import _last_report

    def complete(args: dict[str, Any], content: str = "") -> dict[str, Any]:
        return {
            "role": "assistant",
            "content": content,
            "tool_calls": [
                {"function": {"name": "complete", "arguments": json.dumps(args)}}
            ],
        }

    messages = [
        complete({"report": "the first assignment's"}),
        complete({}, "the latest, as text"),
    ]
    assert _last_report(messages) == "the latest, as text"
    print("[the_last_report_is_the_last_one] OK")


async def _async_tests(root: Path) -> None:
    await test_a_locked_readme_doesnt_crash_the_session(root / "a-locked-readme")


def main() -> int:
    root = Path(tempfile.mkdtemp(prefix="tg-reports-"))
    for name in ("readme", "a-locked-readme", "the-readme-isnt"):
        (root / name).mkdir()
    asyncio.run(_async_tests(root))
    test_the_report_page_loads_nothing_remote()
    test_reports_dont_load_images_or_navigate_away()
    test_reports_are_rendered_once()
    test_the_report_keeps_off_the_teams_readme(root / "readme")
    test_the_readme_isnt_waited_on(root / "the-readme-isnt")
    test_the_view_makes_its_own_report_html()
    test_the_last_report_is_the_last_one()
    print("All report tests passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
