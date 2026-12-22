"""`taskgenie --check <session-id>`: a saved session's harness refusals,
found in the agents' histories, sorted by kind, and re-run against the
current code. Standalone: `python -m tests.test_session_check`. No model.
"""

from __future__ import annotations

import asyncio
import io
import json
import os
import shutil
import sys
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager, redirect_stdout
from pathlib import Path
from typing import Any

from rich.console import Console

from taskgenie import check
from taskgenie.__main__ import _check_session
from taskgenie.agent import Agent
from taskgenie.config import CONFIG
from taskgenie.session import Session


def _call(cid: str, name: str, **args: Any) -> dict[str, Any]:
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "id": cid,
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(args)},
            }
        ],
    }


def _reply(cid: str, content: str) -> dict[str, Any]:
    return {"role": "tool", "tool_call_id": cid, "content": content}


_MISSING = (
    "[error] Your report names workspace files that aren't there: {}. Check with "
    "`list_workspace` / `file_info`: if a deliverable is missing, finish it."
)


@contextmanager
def _saved_session() -> Iterator[tuple[Session, Path]]:
    """A session on disk (own data dir and projects dir) with a manager whose
    history holds refusals, and a worker with a path error and a result."""
    tmp = tempfile.mkdtemp(prefix="tg-check-")
    saved_projects = os.environ.get("TASKGENIE_PROJECTS_DIR")
    saved_dir = CONFIG.data_dir
    os.environ["TASKGENIE_PROJECTS_DIR"] = tmp + "/projects"
    object.__setattr__(CONFIG, "data_dir", tmp)
    try:
        session = Session.create("Check refusals")
        ws = session.project_dir
        (ws / "src").mkdir(parents=True, exist_ok=True)
        (ws / "src" / "game.js").write_text("x", encoding="utf-8")
        scratch = Path(tmp) / "scratch-mgr"
        scratch.mkdir()
        mgr_messages = [
            {"role": "user", "content": "task"},
            # Refused for a file that IS there (the live false positive).
            _call("c1", "complete", report="Delivered src/game.js and src/game.js."),
            _reply("c1", _MISSING.format("src/game.js")),
            # Refused for a file that still isn't there.
            _call("c2", "complete", report="Delivered src/missing.js and done."),
            _reply("c2", _MISSING.format("src/missing.js")),
            # Placeholder report: refused still; a real report: passes now.
            _call("c3", "complete", report="TODO"),
            _reply("c3", "[error] Your report is 'TODO': it's all your manager gets."),
            _call("c4", "complete", report="Everything is written and checked."),
            _reply("c4", "[error] Your report is 'x': it's all your manager gets."),
            # State-dependent ones: counted, not re-run.
            _call("c5", "complete", report="done, fine."),
            _reply(
                "c5", "[error] New messages arrived while you worked (from the user)"
            ),
            _call("c6", "write_workspace", path="a.txt", content="x"),
            _reply(
                "c6",
                "ERROR: refused -- workspace/a.txt exists and you haven't seen "
                "this version of it",
            ),
            # A lead calling a worker's tool; a bad call missing `path`.
            _call("c7", "exec_code", code="1"),
            _reply("c7", "[unknown_tool] exec_code is not one of your tools."),
            _call("c8", "read_workspace"),
            _reply(
                "c8", "[tool_args_error] read_workspace: missing `path`. Call again."
            ),
            _call("c9", "read_workspace", path="src/game.js"),
            _reply("c9", "[workspace/src/game.js: 1 bytes, 1 lines, sha256 ab]\nx"),
        ]
        worker_messages = [
            _call("w1", "read_workspace", path="nope.txt"),
            _reply("w1", "ERROR: file does not exist: nope.txt"),
            _call("w2", "exec_code", code="1"),
            _reply("w2", "1"),
        ]
        heads = {
            "mgr": {
                "id": "mgr",
                "name": "[red]Mgr[/red]\x1b]0;x\x07",
                "role_type": "manager",
                "scratch_dir": str(scratch),
                "messages": mgr_messages,
            },
            "wrk": {
                "id": "wrk",
                "name": "Worker",
                "role_type": "worker",
                "scratch_dir": str(scratch),
                "messages": worker_messages,
            },
        }
        session.snapshot_agents(heads)
        session.save()
        yield session, ws
    finally:
        object.__setattr__(CONFIG, "data_dir", saved_dir)
        shutil.rmtree(tmp, ignore_errors=True)
        if saved_projects is None:
            os.environ.pop("TASKGENIE_PROJECTS_DIR", None)
        else:
            os.environ["TASKGENIE_PROJECTS_DIR"] = saved_projects


def _tree(root: Path) -> dict[str, tuple[int, int]]:
    out = {}
    for p in sorted(root.rglob("*")):
        if p.is_file():
            st = p.stat()
            out[str(p.relative_to(root))] = (st.st_size, st.st_mtime_ns)
    return out


def test_classify() -> None:
    cases = {
        "[error] Your report names workspace files that aren't there: x": "complete_missing_files",
        "[error] Your report is 'x': it's all": "complete_placeholder",
        "[error] New messages arrived while you worked (from a)": "unread_mail",
        "[error] A is still working on an answer to your message. Ending": "unanswered",
        "[error] You assigned h1 while answering, and it's still running": "reply_work",
        "[error] 2 task(s) still running (a, b): `await_results`": "ceo_tasks_running",
        "[error] the message is empty": "other_error",
        "[tool_args_error] Invalid arguments for x: boom. You sent: {": "bad_args_json",
        "[tool_args_error] x: missing `y`. Call it again": "bad_args_schema",
        "[unknown_tool] x is not one of your tools.": "unknown_tool",
        "[paused] The session was paused during this search, so": "paused",
        "[tool_error] OSError: boom": "tool_exception",
        "ERROR: refused -- workspace/a exists and you haven't seen this version": "overwrite_unseen",
        "ERROR: refused to follow symlink at 'a'": "path_unsafe",
        "ERROR: file does not exist: a": "path_missing",
        "ERROR: old_text not found in a": "edit_failed",
        "ERROR: workspace/a already exists. Use": "already_exists",
        "ERROR: the search took too long (over 30 s of matching) and was "
        "stopped, in a.js: this regex tries too many combinations.": "search_refused",
        "ERROR: the pattern has a line break, and lines": "search_refused",
        "ERROR: workspace/a is too large to search here (": "search_refused",
        "ERROR: workspace/a isn't text: not searched.": "search_refused",
        "ERROR: src is a folder in that commit: restore": "restore_refused",
        "ERROR: refused -- workspace/a as it is now can't be committed, and "
        "restoring over it would lose it.": "restore_refused",
        "ERROR: something else": "other_error",
        "[workspace/a: 3 bytes]\nERROR inside the file": None,
        "all good": None,
    }
    for text, kind in cases.items():
        assert check.classify(text) == kind, (text, check.classify(text), kind)
    print("[classify] OK")


def test_rerun_verdicts() -> None:
    with _saved_session() as (session, ws):
        report = check.check_session(session.session_id)
        by_call = {(f.agent_id, f.index): f for f in report.findings}
        assert report.agents == 2, report.agents
        # Manager history: replies at 2, 4, 6, 8, 10, 12, 14, 16.
        assert by_call[("mgr", 2)].rerun == check.NOW_PASSES, by_call[("mgr", 2)]
        still = by_call[("mgr", 4)]
        assert (
            still.rerun == check.STILL_REFUSED and "src/missing.js" in still.detail
        ), still
        assert by_call[("mgr", 6)].rerun == check.STILL_REFUSED
        assert by_call[("mgr", 8)].rerun == check.NOW_PASSES
        for idx, kind in ((10, "unread_mail"), (12, "overwrite_unseen")):
            f = by_call[("mgr", idx)]
            assert f.kind == kind and f.rerun is None, f
        # A manager has no exec_code: still unknown. Missing `path`: still bad.
        assert by_call[("mgr", 14)].rerun == check.STILL_REFUSED
        assert by_call[("mgr", 16)].rerun == check.STILL_REFUSED
        # The ordinary read (index 18) and the worker's exec result aren't findings.
        assert ("mgr", 18) not in by_call and ("wrk", 3) not in by_call
        w = by_call[("wrk", 1)]
        assert w.kind == "path_missing" and w.rerun is None and w.turn == 1, w
        rows = {r["kind"]: r for r in report.summary()}
        assert rows["complete_missing_files"] == {
            "kind": "complete_missing_files",
            "count": 2,
            "rerun": 2,
            "refused": 1,
            "passes": 1,
        }, rows
        assert rows["complete_placeholder"]["passes"] == 1
        assert rows["unread_mail"]["rerun"] == 0
        # Written later, the missing file makes the refusal pass.
        (ws / "src" / "missing.js").write_text("y", encoding="utf-8")
        again = check.check_session(session.session_id)
        verdict = {(f.agent_id, f.index): f for f in again.findings}[("mgr", 4)]
        assert verdict.rerun == check.NOW_PASSES, verdict
    print("[rerun_verdicts] OK")


def test_a_call_is_judged_as_the_agent_made_it() -> None:
    """A report written as the message's text (no `report` argument) was
    re-run as empty: a missing file "now passes", a good report is a
    placeholder. And an MCP server's tool, not registered here, "passes"."""
    base = Path(tempfile.mkdtemp(prefix="tg-check-"))
    (base / "made.js").write_text("x", encoding="utf-8")

    def verdict(said: str, name: str, refusal: str) -> tuple[str, str | None]:
        call = _call("1", name)
        call["content"] = said
        head = {"id": "c", "name": "CEO", "role_type": "ceo"}
        found = check.check_agent(head, [call, _reply("1", refusal)], base)
        assert len(found) == 1, found
        return found[0].kind, found[0].rerun

    missing = _MISSING.format("src/game.js")
    assert verdict("Wrote src/game.js", "complete", missing) == (
        "complete_missing_files",
        check.STILL_REFUSED,
    )
    assert verdict("Wrote made.js", "complete", missing)[1] == check.NOW_PASSES
    placeholder = "[error] Your report is a placeholder ..."
    assert verdict("Built the game; it runs.", "complete", placeholder) == (
        "complete_placeholder",
        check.NOW_PASSES,
    )
    assert verdict("", "complete", placeholder)[1] == check.STILL_REFUSED
    bad_args = "[tool_args_error] docs__search: missing `query`. Call it again."
    assert verdict("", "docs__search", bad_args) == ("bad_args_schema", None)
    print("[a_call_is_judged_as_the_agent_made_it] OK")


def test_the_release_refusal_has_its_kind() -> None:
    """The refusal as the agent words it (it was an "other_error")."""
    base = Path(tempfile.mkdtemp(prefix="tg-check-"))
    (base / "game.js").write_text("x", encoding="utf-8")
    ceo = Agent.__new__(Agent)
    ceo.workspace_dir = str(base)
    ceo.role_type, ceo._run_answering = "ceo", False
    ceo._release_refused_in = None
    refusal = asyncio.run(ceo._release_refusal())
    assert refusal is not None
    assert check.classify(refusal) == "complete_no_release", refusal
    print("[the_release_refusal_has_its_kind] OK")


def test_read_only_and_safe_on_a_running_session() -> None:
    with _saved_session() as (session, ws):
        session.acquire_run_lock()  # as a running TaskGenie holds it
        try:
            before = (_tree(session.root_dir), _tree(ws))
            check.check_session(session.session_id)
            out = io.StringIO()
            with redirect_stdout(out):
                assert _check_session(session.session_id, as_json=True) == 0
            assert (_tree(session.root_dir), _tree(ws)) == before
        finally:
            session.release_run_lock()
        data = json.loads(out.getvalue())
        assert data["session_id"] == session.session_id
        assert len(data["findings"]) == 9, len(data["findings"])
        assert data["summary"][0]["count"] >= data["summary"][-1]["count"]
        assert _check_session("no-such-session", as_json=False) == 1
    print("[read_only_and_safe_on_a_running_session] OK")


def test_render_prints_agent_text_as_text() -> None:
    with _saved_session() as (session, _ws):
        console = Console(file=io.StringIO(), width=200, force_terminal=False)
        check.render(check.check_session(session.session_id), console)
        text = console.file.getvalue()  # type: ignore[attr-defined]
        assert "[red]Mgr[/red]" in text, text  # markup printed, not applied
        assert "\x1b" not in text and "\x07" not in text, repr(text)
        assert "complete_missing_files" in text and "STILL REFUSED" in text
        assert "NOW PASSES" in text and "not re-run" in text
    print("[render_prints_agent_text_as_text] OK")


def main() -> int:
    test_classify()
    test_rerun_verdicts()
    test_a_call_is_judged_as_the_agent_made_it()
    test_the_release_refusal_has_its_kind()
    test_read_only_and_safe_on_a_running_session()
    test_render_prints_agent_text_as_text()
    print("\nAll session check tests passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
