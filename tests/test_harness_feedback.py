"""What a 380-agent run's own departments asked of the harness ("TaskGenie
Harness Feedback"): cheap verification (ranged reads, search, hashes,
scoped listings, every read saying which version it is), overwrites only
of a version you've seen, results that say which files were written and
reports kept on disk, and a few sharp edges.

Standalone: `python -m tests.test_harness_feedback`. No model is used.
"""

from __future__ import annotations

import asyncio
import hashlib
import sys
from pathlib import Path
from typing import Any

from taskgenie.agent import Agent
from taskgenie.config import CONFIG
from taskgenie.org import current_org
from taskgenie.tools import work
from tests.fakes import ScriptLLM, reply
from tests.helpers import install, make_team, tc


def _ws() -> Path:
    return Path(current_org().workspace_root or "")


async def test_reads_say_which_version_and_take_line_ranges() -> None:
    restore = install(ScriptLLM({}))
    try:
        _ceo, mgr, dev = make_team()
        (_ws() / "doc.md").write_text("one\ntwo\nthree\nfour\n", encoding="utf-8")
        data = (_ws() / "doc.md").read_bytes()
        whole = await work._read_workspace(mgr, {"path": "doc.md"})
        head, body = whole.split("\n", 1)
        sha = hashlib.sha256(data).hexdigest()[:16]
        assert head.startswith("[workspace/doc.md: 19 bytes, 4 lines, sha256 " + sha), (
            head
        )
        assert body == "one\ntwo\nthree\nfour\n", body
        part = await work._read_workspace(
            dev, {"path": "doc.md", "start_line": 2, "end_line": 3}
        )
        assert part.split("\n", 1)[0].endswith("-- lines 2-3:"), part
        assert part.split("\n", 1)[1] == "two\nthree\n", part
        past = await work._read_workspace(dev, {"path": "doc.md", "start_line": 9})
        assert "it has 4" in past, past
        (_ws() / "pic.bin").write_bytes(b"\x89PNG\x00\x01\xff")
        binary = await work._read_workspace(dev, {"path": "pic.bin"})
        assert "isn't text" in binary and "file_info" in binary, binary
    finally:
        restore()
    print("[reads_say_which_version_and_take_line_ranges] OK")


async def test_search_list_and_file_info() -> None:
    restore = install(ScriptLLM({}))
    try:
        _ceo, mgr, _dev = make_team()
        ws = _ws()
        (ws / "src").mkdir()
        (ws / "src" / "a.js").write_text(
            "const x = 1;\nconst url = '?bikeHD=1000';\n", encoding="utf-8"
        )
        (ws / "src" / "deep").mkdir()
        (ws / "src" / "deep" / "b.js").write_text("x\n" * 3, encoding="utf-8")
        (ws / "node_modules").mkdir()
        (ws / "node_modules" / "lib.js").write_text("?bikeHD=1000\n", encoding="utf-8")
        (ws / "long.md").write_text(
            "a" * 3000 + " NEEDLE " + "b" * 3000 + "\n", encoding="utf-8"
        )

        # Plain text by default: `?` and `.` are themselves.
        found = await work._search_workspace(mgr, {"pattern": "?bikeHD=1000"})
        assert "src/a.js:2:" in found and "node_modules" not in found, found
        assert "1 matching line(s) in 1 file(s)" in found, found
        rx = await work._search_workspace(
            mgr, {"pattern": r"const \w+ =", "regex": True, "path": "src"}
        )
        assert rx.startswith("2 matching"), rx
        clipped = await work._search_workspace(mgr, {"pattern": "NEEDLE"})
        line = clipped.splitlines()[1]
        assert "NEEDLE" in line and "[+" in line and len(line) < 400, line
        bad = await work._search_workspace(mgr, {"pattern": "(", "regex": True})
        assert "bad regex" in bad, bad
        none = await work._search_workspace(
            mgr, {"pattern": "absent", "path": "src/a.js"}
        )
        assert none.startswith("No matches"), none

        listing = await work._list_workspace(mgr, {"path": "src", "depth": 1})
        assert "src/a.js" in listing and "deep/  (1 files" in listing.replace(
            "\\", "/"
        ), listing
        assert "long.md" not in listing, listing
        gone = await work._list_workspace(mgr, {"path": "nope"})
        assert "no folder" in gone, gone

        info = await work._file_info(mgr, {"paths": ["src/a.js", "src"]})
        data = (ws / "src" / "a.js").read_bytes()
        assert (
            hashlib.md5(data).hexdigest() in info
            and hashlib.sha256(data).hexdigest() in info
        ), info
        assert "src/: 2 files" in info and "tree sha256" in info, info
        before = info.split("tree sha256 ")[1].split()[0]
        (ws / "src" / "deep" / "b.js").write_text("changed\n", encoding="utf-8")
        after = (
            (await work._file_info(mgr, {"paths": ["src"]}))
            .split("tree sha256 ")[1]
            .split()[0]
        )
        assert before != after, "a folder's digest didn't change with its files"
    finally:
        restore()
    print("[search_list_and_file_info] OK")


async def test_overwrite_only_a_version_you_have_seen() -> None:
    restore = install(ScriptLLM({}))
    try:
        _ceo, _mgr, dev = make_team()
        ws = _ws()
        (ws / "spec.md").write_text("v1\n", encoding="utf-8")
        args = {"path": "spec.md", "content": "mine\n", "mode": "overwrite"}
        refused = await work._write_workspace(dev, args)
        assert "refused" in refused and "haven't seen this version" in refused, refused
        assert (ws / "spec.md").read_text() == "v1\n"
        await work._read_workspace(dev, {"path": "spec.md"})
        wrote = await work._write_workspace(dev, args)
        assert wrote.startswith("wrote (overwrote) 5 bytes, sha256"), wrote
        # Someone else changes it: this agent's version is stale again.
        (ws / "spec.md").write_text("theirs, longer\n", encoding="utf-8")
        again = await work._write_workspace(dev, args)
        assert "refused" in again and (ws / "spec.md").read_text() == "theirs, longer\n"
        # Seen through file_info (a binary file can't be read as text): allowed.
        await work._file_info(dev, {"paths": ["spec.md"]})
        assert (await work._write_workspace(dev, args)).startswith("wrote")
        # A new path needs no reading; bytes and chars both told when they differ.
        new = await work._write_workspace(dev, {"path": "café.md", "content": "café"})
        assert new.startswith("wrote (created) 5 bytes (4 chars), sha256"), new
        # copy_to_workspace's overwrite: the same rule.
        Path(dev.scratch_dir).mkdir(parents=True, exist_ok=True)
        (Path(dev.scratch_dir) / "out.bin").write_bytes(b"new")
        (ws / "spec.md").write_text("changed again\n", encoding="utf-8")
        copy = await work._copy_to_workspace(
            dev,
            {
                "scratch_path": "out.bin",
                "workspace_path": "spec.md",
                "mode": "overwrite",
            },
        )
        assert "refused" in copy, copy
    finally:
        restore()
    print("[overwrite_only_a_version_you_have_seen] OK")


async def test_results_say_what_was_written_and_reports_are_kept() -> None:
    """The worker writes a file and claims one it never wrote: refused once.
    Its result lists the file it wrote; the manager's await_results saves
    the report in the manager's scratch and says where."""

    def dev(n: int, _messages: list) -> dict[str, Any]:
        if n == 0:
            return reply(tc("w", "write_workspace", path="src/game.js", content="x"))
        if n == 1:
            return reply(
                tc("c", "complete", report="Wrote src/game.js and src/missing.js.")
            )
        return reply(
            tc(
                "c2",
                "complete",
                report="Wrote src/game.js (missing.js: not needed after all).",
            )
        )

    restore = install(ScriptLLM({"Dev": dev}))
    try:
        _ceo, mgr, worker = make_team()
        result = await worker.run("build it")
        assert result.kind == "done" and result.files_written == ["src/game.js"], result
        refusals = [
            m["content"]
            for m in worker.messages
            if m.get("role") == "tool" and "aren't there" in str(m.get("content"))
        ]
        assert len(refusals) == 1 and "src/missing.js" in refusals[0], refusals
        assert result.to_tool_payload()["files_written"] == ["src/game.js"]

        loop = asyncio.get_running_loop()
        done = loop.create_future()
        done.set_result(result)
        mgr.task_assignments["task-abc"] = done  # type: ignore[assignment]
        mgr.task_targets["task-abc"] = worker.id
        got = await mgr._tool_await_results(["task-abc"])
        saved = got["task-abc"]["report_saved"]
        assert saved.startswith("reports/task-abc-Dev.md"), saved
        text = (Path(mgr.scratch_dir) / "reports" / "task-abc-Dev.md").read_text(
            encoding="utf-8"
        )
        assert "Files written: src/game.js" in text and "not needed" in text, text
        assert "reports/task-abc-Dev.md" in mgr._compaction_facts()
    finally:
        restore()
    print("[results_say_what_was_written_and_reports_are_kept] OK")


def test_claimed_paths_are_paths() -> None:
    """Two live runs' refusals, none a missing file: slashes meaning "or",
    units, an import, a path relative to the project's folder, paths as the
    tools print them ("workspace/...", "scratch/...", a saved report), a
    path shortened, one named as missing on purpose, a field, not a file."""
    import tempfile

    from taskgenie.agent import _claimed_paths, _in_workspace

    base = Path(tempfile.mkdtemp())
    scratch = Path(tempfile.mkdtemp())
    (base / "game" / "src" / "audio" / "CrowdArea").mkdir(parents=True)
    (base / "game" / "src" / "audio" / "CrowdArea" / "CrowdAreas.js").write_text("x")
    (base / "src" / "audio").mkdir(parents=True)
    (base / "src" / "audio" / "Crowds.js").write_text("x")
    (base / "node_modules" / "pkg").mkdir(parents=True)
    (base / "node_modules" / "pkg" / "x.js").write_text("x")
    (base / "harness-test" / "reports").mkdir(parents=True)
    (base / "harness-test" / "reports" / "02-worker-tools.md").write_text("x")
    (scratch / "reports").mkdir()
    (scratch / "reports" / "task-71f8d7-CompleteProbe.md").write_text("x")
    lines = [
        # The motorbike run.
        (
            "deps at s 595.70/592.90/592.94; v1.0.16/v1.0.17 landed; sweep "
            "1.0/0.94/0.88; files (audio.js/AudioBus.js); wallSec 12.354/12.535; "
            "main.js/crashSystem.js; render.js/main.js caveat; "
            "qa/evidence/GROUP_C_RESULTS.json/.md; import from './track/TrackAPI.js'; "
            "CrowdArea/CrowdAreas.js; src/audio/CrowdArea/CrowdAreas.js; "
            "pkg/x.js; src/gone.js; .github/ci.yml; detectOffCourse 2.0 s/1.5 s; "
            "240 s/22.5-min caveat; 10 m/s.; audio/engine.mp3; "
            "Crowd/Crowds.js (the class / its file)"
        ),
        "Wrote harness-test/reports/03-communication.md.",
        # The harness meta-analysis.
        (
            "`wrote (created) 14,701 bytes, sha256 c68821a4da52851d to "
            "workspace/harness-test/reports/02-worker-tools.md`"
        ),
        (
            "`copied 12840 bytes from scratch/probe.png to workspace/harness-test/"
            "reports/02-worker-tools.md`"
        ),
        "delivery to lead scratch (`reports/task-71f8d7-CompleteProbe.md`)",
        "`ERROR: workspace/.../fresh.txt already exists.`",
        (
            "`ERROR: file does not exist in workspace: "
            "harness-test/worker-artifacts/no-such-file-42.txt`"
        ),
        "file_info on nonexistent `harness-test/nope/missing.txt` (probe)",
        "`harness-test/forensics/does-not-exist.txt: no such file or folder`",
        "untested: compaction/compaction.count, manager-level report_blocker",
        "read_workspace on `harness-test/worker-artifacts/no-such-file-42.txt`:",
        "```",
        "ERROR: file does not exist in workspace: (the path again)",
        "```",
        "(`reports/task-a26971-SacrificialWorker.md`, the lead's saved report)",
    ]
    report = "\n".join(lines)
    missing = [c for c in _claimed_paths(report) if not _in_workspace(base, c, scratch)]
    # Found under game/ (two and three folders down); node_modules isn't searched.
    assert missing == [
        ".github/ci.yml",
        "audio/engine.mp3",
        "harness-test/reports/03-communication.md",
        "pkg/x.js",
        "src/gone.js",
    ], missing
    print("[claimed_paths_are_paths] OK")


def test_agents_are_told_the_exec_limit() -> None:
    """A test harness ran past the limit it found only when it was killed:
    both exec tools say the limit (TASKGENIE_EXEC_TIMEOUT) up front."""
    assert work._duration(1800) == "30 min" and work._duration(90) == "90 s"
    assert work._duration(7200) == "2 h"
    for schema in (work._EXEC_CODE_SCHEMA, work._EXEC_WORKSPACE_SCHEMA):
        text = schema["function"]["description"]
        limit = work._duration(CONFIG.exec_timeout_seconds)
        assert f"up to {limit}" in text, text[-300:]
    print("[agents_are_told_the_exec_limit] OK")


def test_sharp_edges() -> None:
    from taskgenie.agent import _fit_args

    restore = install(ScriptLLM({}))
    try:
        # A message sent with assign's `task`: taken as its text.
        args, problem = _fit_args("message", {"to": "x", "task": "hello"})
        assert problem is None and args == {"to": "x", "text": "hello"}, (args, problem)
        # Python with a mistake runs as Python (its error says where), not bash.
        assert work._guess_language("import re\nprint('x'\n") == "python"
        assert work._guess_language("ls -la") == "shell"
        assert work._guess_language("cd src && grep -n x *.js") == "shell"
    finally:
        restore()
    print("[sharp_edges] OK")


async def test_the_workspace_has_a_history() -> None:
    """Each worker's finished run is a commit under its name; history, diff
    and restore read it. The repository is TaskGenie's: a `.git` an agent
    planted in the workspace (a config running a command, a hook) is never
    used, and a commit id can't smuggle in a git option."""
    import tempfile

    from taskgenie.config import CONFIG
    from taskgenie.versions import WorkspaceVersions

    restore = install(ScriptLLM({}))
    saved = CONFIG.data_dir
    object.__setattr__(CONFIG, "data_dir", tempfile.mkdtemp(prefix="tg-versions-"))
    try:
        _ceo, _mgr, dev = make_team()
        ws = _ws()
        marker = Path(tempfile.mkdtemp()) / "pwned"
        (ws / ".git" / "hooks").mkdir(parents=True)
        (ws / ".git" / "config").write_text(
            f"[core]\n\tfsmonitor = touch {marker}\n\thooksPath = .git/hooks\n",
            encoding="utf-8",
        )
        hook = ws / ".git" / "hooks" / "pre-commit"
        hook.write_text(f"#!/bin/sh\ntouch {marker}\n", encoding="utf-8")
        hook.chmod(0o755)
        (ws / "a.txt").write_text("v1\n", encoding="utf-8")
        versions = WorkspaceVersions.open(ws)
        assert versions is not None
        dev.org.versions = versions
        versions.begin()
        await versions.flush()

        await work._read_workspace(dev, {"path": "a.txt"})
        await work._write_workspace(
            dev, {"path": "a.txt", "content": "v2\n", "mode": "overwrite"}
        )
        versions.request(dev, "Make it v2\nmore detail")
        await versions.flush()
        log = await work._workspace_history(dev, {})
        assert "Dev: Make it v2" in log and "The workspace as the session" in log, log
        first = log.strip().splitlines()[-2].split()[0]  # (the oldest commit's id)
        diff = await work._workspace_diff(dev, {"since": first, "path": "a.txt"})
        assert "-v1" in diff and "+v2" in diff, diff
        assert (await work._workspace_diff(dev, {})) == "No changes."
        back = await work._restore_workspace(dev, {"path": "a.txt", "commit": first})
        assert back.startswith("restored workspace/a.txt"), back
        assert (ws / "a.txt").read_text() == "v1\n"
        assert "-v1" not in await work._workspace_diff(
            dev, {"path": "a.txt", "since": first}
        )
        bad = await work._workspace_diff(dev, {"since": "--output=/tmp/x"})
        assert "not a commit" in bad, bad
        gone = await work._restore_workspace(dev, {"path": "nope.txt", "commit": first})
        assert "not in that commit" in gone, gone
        assert not marker.exists(), "a planted .git config or hook ran"
        assert ".git/config" not in versions.git("ls-files")
    finally:
        object.__setattr__(CONFIG, "data_dir", saved)
        restore()
    print("[the_workspace_has_a_history] OK")


async def test_a_burst_of_finished_workers_is_committed_per_author() -> None:
    """Workers that finish before the committer runs each get a commit of
    their own files, under their own name; what no tool wrote (a snippet's
    output) is a commit of TaskGenie's."""
    import tempfile

    from taskgenie.config import CONFIG
    from taskgenie.versions import WorkspaceVersions

    restore = install(ScriptLLM({}))
    saved = CONFIG.data_dir
    object.__setattr__(CONFIG, "data_dir", tempfile.mkdtemp(prefix="tg-versions-"))
    try:
        _ceo, mgr, dev = make_team()
        ana = Agent(
            name="Ana",
            role_type="worker",
            system_prompt="You are Ana, a worker",
            parent=mgr,
            depth=2,
        )
        ws = _ws()
        (ws / "seed.txt").write_text("seed\n", encoding="utf-8")
        versions = WorkspaceVersions.open(ws)
        assert versions is not None
        dev.org.versions = versions
        versions.begin()
        await versions.flush()

        (ws / "sub").mkdir()
        (ws / "dev.txt").write_text("d\n", encoding="utf-8")
        (ws / "sub" / "ana.txt").write_text("a\n", encoding="utf-8")
        (ws / "snippet.out").write_text("s\n", encoding="utf-8")
        dev._run_files = {"dev.txt"}
        ana._run_files = {"sub/ana.txt"}
        versions.request(dev, "Write dev")
        versions.request(ana, "Write ana")
        await versions.flush()

        log = versions.git("log", "--format=%an|%s", "--name-only").splitlines()
        text = "\n".join(log)
        by_author: dict[str, set[str]] = {}
        author = ""
        for line in log:
            if "|" in line:
                author = line.split("|")[0]
            elif line.strip():
                by_author.setdefault(author, set()).add(line.strip())
        assert by_author["Dev"] == {"dev.txt"}, text
        assert by_author["Ana"] == {"sub/ana.txt"}, text
        assert by_author["TaskGenie"] >= {"snippet.out"}, text
        assert "dev.txt" not in by_author["TaskGenie"], text
    finally:
        object.__setattr__(CONFIG, "data_dir", saved)
        restore()
    print("[a_burst_of_finished_workers_is_committed_per_author] OK")


def _authors(versions: Any) -> dict[str, set[str]]:
    """Each commit author's files, over the whole history."""
    by_author: dict[str, set[str]] = {}
    author = ""
    for line in versions.git("log", "--format=@%an", "--name-only").splitlines():
        if line.startswith("@"):
            author = line[1:]
        elif line.strip():
            by_author.setdefault(author, set()).add(line.strip())
    return by_author


async def test_each_file_is_committed_under_the_agent_that_changed_it() -> None:
    """A music run rendered every stem with snippets (exec_workspace), so no
    tool recorded who wrote them, and the first worker to finish was the
    author of everything changed since the last commit: 152 files, and
    SteelPanWorker "clobbered" stems/drums.wav. Code an agent runs is a time
    span; a file that changed in one agent's span is that agent's, whoever's
    run ends; overlapping spans go to the code that names the file, else to
    a commit of TaskGenie's naming them all."""
    import tempfile

    from taskgenie import versions as versions_module
    from taskgenie.versions import WorkspaceVersions

    restore = install(ScriptLLM({}))
    saved = CONFIG.data_dir, versions_module._SLACK
    object.__setattr__(CONFIG, "data_dir", tempfile.mkdtemp(prefix="tg-versions-"))
    versions_module._SLACK = 0.3
    try:
        _ceo, mgr, drummer = make_team()
        steel = Agent(
            name="SteelPan",
            role_type="worker",
            system_prompt="You are SteelPan, a worker",
            parent=mgr,
            depth=2,
        )
        keys = Agent(
            name="Keys", role_type="worker", system_prompt="Keys", parent=mgr, depth=2
        )
        ws = _ws()
        (ws / "stems").mkdir(exist_ok=True)
        (ws / "stems" / "drums.wav").write_bytes(b"old drums")
        (ws / "stems" / "gone.wav").write_bytes(b"to be deleted")
        versions = WorkspaceVersions.open(ws)
        assert versions is not None
        drummer.org.versions = versions
        versions.begin()
        await versions.flush()
        await asyncio.sleep(0.7)

        # Real snippets, through the runner: the drummer re-renders the
        # drums and deletes a stem; the steel pan writes its own.
        drummer.current_task = "Render the drums stem"
        steel.current_task = "Render the steel pan stem"
        out = await work._exec_workspace(
            drummer,
            {
                "language": "python",
                "code": "import os\n"
                "open('stems/drums.wav', 'wb').write(b'new drums')\n"
                "os.remove('stems/gone.wav')\n",
            },
        )
        assert "error" not in out.lower(), out
        await asyncio.sleep(0.7)
        out = await work._exec_workspace(
            steel,
            {"language": "python", "code": "open('steel.wav', 'wb').write(b'pan')"},
        )
        assert "error" not in out.lower(), out
        # A tool's write is its writer's even while others' code runs.
        overlap = versions.code_started(keys, "render('keys.wav'); render('mix.wav')")
        overlap2 = versions.code_started(steel, "render('mix.wav'); touch('both.txt')")
        (ws / "keys.wav").write_bytes(b"keys")  # only Keys's code names it
        (ws / "both.txt").write_text("?", encoding="utf-8")  # only SteelPan's
        (ws / "mix.wav").write_bytes(b"mix")  # both name it: can't tell
        (ws / "notes.md").write_text("n", encoding="utf-8")
        versions.note_write(mgr, "notes.md")  # (a lead's tool write)
        overlap.ended()
        overlap2.ended()
        await asyncio.sleep(0.7)
        (ws / "stray.txt").write_text("nobody's", encoding="utf-8")
        # Only SteelPan's run ends: the drums are still the drummer's.
        versions.request(steel, "Render the steel pan stem")
        await versions.flush()

        by = _authors(versions)
        text = versions.git("log", "--format=%an | %s%n%b", "--name-status")
        assert by["Dev"] == {"stems/drums.wav", "stems/gone.wav"}, text
        assert by["SteelPan"] == {"steel.wav", "both.txt"}, text
        assert by["Keys"] == {"keys.wav"}, text
        assert by["Eng"] == {"notes.md"}, text
        assert {"mix.wav", "stray.txt"} <= by["TaskGenie"], text
        assert "Co-authored-by: Keys" in text and "Co-authored-by: SteelPan" in text
        assert "Dev: Render the drums stem" in text, text
        assert "SteelPan: Render the steel pan stem" in text, text
        assert not list(ws.glob("*.tg-tmp")), "the clock probe was left behind"
    finally:
        object.__setattr__(CONFIG, "data_dir", saved[0])
        versions_module._SLACK = saved[1]
        restore()
    print("[each_file_is_committed_under_the_agent_that_changed_it] OK")


async def _async_tests() -> None:
    await test_reads_say_which_version_and_take_line_ranges()
    await test_search_list_and_file_info()
    await test_overwrite_only_a_version_you_have_seen()
    await test_results_say_what_was_written_and_reports_are_kept()
    test_claimed_paths_are_paths()
    test_agents_are_told_the_exec_limit()
    test_sharp_edges()
    await test_the_workspace_has_a_history()
    await test_a_burst_of_finished_workers_is_committed_per_author()
    await test_each_file_is_committed_under_the_agent_that_changed_it()
    await test_the_ceo_is_asked_once_for_a_release()


async def test_the_ceo_is_asked_once_for_a_release() -> None:
    restore = install(ScriptLLM({}))
    try:
        ceo, mgr, _dev = make_team()
        ws = _ws()
        # No files: a plain answer completes.
        assert await ceo._release_refusal() is None
        (ws / "README.md").write_text("TaskGenie's own", encoding="utf-8")
        assert await ceo._release_refusal() is None
        (ws / "game.py").write_text("print(1)\n", encoding="utf-8")
        assert await mgr._release_refusal() is None  # CEO only
        refusal = await ceo._release_refusal()
        assert refusal and "release/" in refusal, refusal
        assert await ceo._release_refusal() is None  # once per run: the same task
        ceo._release_refused_in = None
        (ws / "release").mkdir()
        assert await ceo._release_refusal() is not None  # empty folder
        ceo._release_refused_in = None
        (ws / "release" / "game.py").write_text("print(1)\n", encoding="utf-8")
        assert await ceo._release_refusal() is None
    finally:
        restore()
    print("[the_ceo_is_asked_once_for_a_release] OK")


def main() -> int:
    asyncio.run(_async_tests())
    print("\nAll harness-feedback tests passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
