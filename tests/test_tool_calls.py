"""Tool calls: every call in an assistant message gets its reply, whatever
ends the turn; arguments are made to fit the tool's schema, or refused in
words the model can act on; an agent runs only the tools it was given.

Standalone: `python -m tests.test_tool_calls`. No model is used.
"""

from __future__ import annotations

import asyncio
import errno
import json
import sys
import tempfile
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from taskgenie import agent as agent_module
from taskgenie import images
from taskgenie.agent import Agent, _fit_args
from taskgenie.check import classify
from taskgenie.config import CONFIG
from taskgenie.tools import work
from tests.fakes import ScriptLLM, reply
from tests.helpers import (
    install,
    make_png,
    make_team,
    never_answered,
    new_ceo,
    restore_config,
    set_config,
    tc,
)

# -- every call gets its reply ------------------------------------------------------


def _assert_no_dangling_tool_calls(messages: list[dict]) -> None:
    """Walk the message log and verify every assistant.tool_call[].id has a
    following tool message with matching tool_call_id. This is exactly the
    invariant the OpenAI/Anthropic chat-completions API enforces."""
    for i, msg in enumerate(messages):
        if msg.get("role") != "assistant":
            continue
        for call in msg.get("tool_calls", []) or []:
            tc_id = call["id"]
            # Find a matching tool message AFTER this assistant message.
            ok = False
            for later in messages[i + 1 :]:
                if later.get("role") == "tool" and later.get("tool_call_id") == tc_id:
                    ok = True
                    break
            assert ok, (
                f"dangling tool_call_id {tc_id!r} at message #{i}: "
                f"no following tool reply"
            )


class _CompleteOnTurnZero:
    """Scripted LLM that calls complete on its first turn, no other tools."""

    async def model_name(self) -> str:
        return "scripted"

    async def chat(self, messages, tools=None, **_kwargs):
        return {
            "content": "Done.",
            "tool_calls": [tc("call_complete_1", "complete", report="hello")],
        }


async def test_complete_seals_its_own_tool_call() -> None:
    """Pre-fix: complete returned without appending a tool message for its
    own tool_call_id, leaving a dangling ID. Now it must seal."""
    ceo = new_ceo()
    agent_module.LLM = _CompleteOnTurnZero()
    result = await ceo.run("do the thing")
    assert result.kind == "done", result
    _assert_no_dangling_tool_calls(ceo.messages)
    # Specifically: the LAST message must be a tool reply for the complete.
    last = ceo.messages[-1]
    assert last["role"] == "tool"
    assert last["tool_call_id"] == "call_complete_1"
    print("[complete_seals_its_own_tool_call] OK")


class _BlockerOnTurnZero:
    async def model_name(self) -> str:
        return "scripted"

    async def chat(self, messages, tools=None, **_kwargs):
        return {
            "content": "stuck",
            "tool_calls": [
                tc(
                    "call_block_1",
                    "report_blocker",
                    reason="no widget",
                    needs="give me a widget",
                )
            ],
        }


async def test_blocker_seals_its_own_tool_call() -> None:
    ceo = new_ceo()
    agent_module.LLM = _BlockerOnTurnZero()
    result = await ceo.run("try the thing")
    assert result.kind == "blocked", result
    _assert_no_dangling_tool_calls(ceo.messages)
    last = ceo.messages[-1]
    assert last["role"] == "tool"
    assert last["tool_call_id"] == "call_block_1"
    print("[blocker_seals_its_own_tool_call] OK")


class _AskUserOnTurnZero:
    async def model_name(self) -> str:
        return "scripted"

    async def chat(self, messages, tools=None, **_kwargs):
        return {
            "content": "need input",
            "tool_calls": [
                tc("call_ask_1", "ask_user", question="A or B?", options=["A", "B"])
            ],
        }


async def test_ask_user_seals_its_own_tool_call() -> None:
    ceo = new_ceo()
    agent_module.LLM = _AskUserOnTurnZero()
    result = await ceo.run("decide for me")
    assert result.kind == "question", result
    _assert_no_dangling_tool_calls(ceo.messages)
    last = ceo.messages[-1]
    assert last["role"] == "tool"
    assert last["tool_call_id"] == "call_ask_1"
    print("[ask_user_seals_its_own_tool_call] OK")


class _CompleteAfterSiblingTool:
    """Two calls in one turn: suggest_follow_up, then complete."""

    async def model_name(self) -> str:
        return "scripted"

    async def chat(self, messages, tools=None, **_kwargs):
        return {
            "content": "both at once",
            "tool_calls": [
                tc(
                    "call_fu_1",
                    "suggest_follow_up",
                    what_is_needed="a thing",
                    rationale="reason",
                    who_should_do_it="someone",
                ),
                tc("call_complete_2", "complete", report="finished after followup"),
            ],
        }


async def test_complete_after_another_call_answers_both() -> None:
    """Two calls in one turn, `complete` the last: each has one reply, in
    their order, and the first was carried out, not skipped. (A call after
    `complete`: the next test.)"""
    ceo = new_ceo()
    agent_module.LLM = _CompleteAfterSiblingTool()
    result = await ceo.run("do both")
    assert result.kind == "done", result
    assert [f["what"] for f in result.follow_ups] == ["a thing"], result
    _assert_no_dangling_tool_calls(ceo.messages)
    replies = [
        (m["tool_call_id"], m["content"])
        for m in ceo.messages
        if m.get("role") == "tool"
    ]
    assert [call_id for call_id, _ in replies] == ["call_fu_1", "call_complete_2"]
    assert not any("skipped" in text.lower() for _, text in replies), replies
    print("[complete_after_another_call_answers_both] OK")


class _CompleteFirstThenTrailing:
    async def model_name(self) -> str:
        return "scripted"

    async def chat(self, messages, tools=None, **_kwargs):
        return {
            "content": "early complete",
            "tool_calls": [
                tc("call_complete_first", "complete", report="done early"),
                tc(
                    "call_trailing_fu",
                    "suggest_follow_up",
                    what_is_needed="x",
                    rationale="y",
                    who_should_do_it="z",
                ),
            ],
        }


async def test_complete_first_seals_trailing_call() -> None:
    """The real trailing-seal test: complete is FIRST in the batch with
    another tool_call after. The trailing call must get a [skipped:]
    sentinel reply so the conversation isn't dangling."""
    ceo = new_ceo()
    agent_module.LLM = _CompleteFirstThenTrailing()
    result = await ceo.run("do this")
    assert result.kind == "done"

    replies = {
        m["tool_call_id"]: m["content"] for m in ceo.messages if m.get("role") == "tool"
    }
    assert "call_complete_first" in replies, replies
    assert "call_trailing_fu" in replies, (
        "trailing tool_call wasn't sealed; this is the bug the existing "
        "test missed by putting complete LAST in the batch"
    )
    assert "skipped" in replies["call_trailing_fu"].lower(), (
        f"trailing reply isn't the sealed sentinel: {replies['call_trailing_fu']!r}"
    )
    print("[complete_first_seals_trailing_call] OK")


class _LLMOneListWorkspaceCall:
    """Calls list_workspace once. After that the agent runs to exhaustion
    (no further tool_calls). Used to test that a downstream dump failure
    still seals the tool_call_id."""

    def __init__(self) -> None:
        self.turn = 0

    async def model_name(self) -> str:
        return "scripted"

    async def chat(self, messages, tools=None, **_kwargs):
        self.turn += 1
        if self.turn == 1:
            return {
                "content": "listing",
                "tool_calls": [tc("call_lsws_1", "list_workspace")],
            }
        return {"content": "", "tool_calls": []}


async def test_tool_pipeline_guard_seals_on_dump_failure() -> None:
    """If dump_large_tool_result raises (e.g. disk full mid-write), the
    agent must still emit a `tool` reply for the tool_call_id and return
    an error RunResult rather than leaving the conversation dangling."""
    ceo = new_ceo()
    agent_module.LLM = _LLMOneListWorkspaceCall()

    # Monkeypatch dump_large_tool_result to raise. Reference both modules
    # because agent.py does `from taskgenie.context import dump_large_tool_result`
    # so the name in agent_module's namespace must be replaced too.
    def _boom(*args, **kwargs):
        raise OSError(errno.ENOSPC, "disk full (synthetic)")

    original = agent_module.dump_large_tool_result
    agent_module.dump_large_tool_result = _boom
    try:
        result = await ceo.run("trip the dump")
    finally:
        agent_module.dump_large_tool_result = original

    assert result.kind == "error", result
    # Verify NO dangling tool_call_ids.
    for i, msg in enumerate(ceo.messages):
        if msg.get("role") != "assistant":
            continue
        for call in msg.get("tool_calls") or []:
            ok = any(
                later.get("role") == "tool" and later.get("tool_call_id") == call["id"]
                for later in ceo.messages[i + 1 :]
            )
            assert ok, f"dangling tool_call_id {call['id']!r} after pipeline error"
    # Specifically: the call_lsws_1 reply should be [tool_pipeline_error].
    pipeline_replies = [
        m
        for m in ceo.messages
        if m.get("role") == "tool" and m.get("tool_call_id") == "call_lsws_1"
    ]
    assert pipeline_replies, "no reply for call_lsws_1"
    assert "[tool_pipeline_error]" in pipeline_replies[0]["content"]
    print("[tool_pipeline_guard_seals_on_dump_failure] OK")


def test_seal_tool_batch_rejects_out_of_range_index() -> None:
    agent = new_ceo()
    try:
        agent._seal_tool_batch(
            [{"id": "x", "name": "y"}], finishing_index=5, finishing_content="c"
        )
    except ValueError as e:
        assert "out of range" in str(e), e
    else:
        raise AssertionError("expected ValueError for invalid index")
    print("[seal_tool_batch_rejects_out_of_range_index] OK")


async def test_a_cancel_during_a_dump_seals_the_call() -> None:
    entered, release = threading.Event(), threading.Event()
    real_dump = agent_module.dump_large_tool_result

    def slow_dump(*args: Any, **kwargs: Any) -> Any:
        entered.set()
        release.wait(5)
        return real_dump(*args, **kwargs)

    calls = {"n": 0}

    async def big_read(n: int, messages: list) -> dict[str, Any]:
        calls["n"] += 1
        if n == 0:
            return reply(tc("call_big", "read_file", path="big.txt"))
        await asyncio.sleep(3600)
        raise AssertionError("unreachable")

    restore = install(ScriptLLM({"Dev": big_read}))
    agent_module.dump_large_tool_result = slow_dump
    try:
        _ceo, _mgr, dev = make_team()
        Path(dev.scratch_dir, "big.txt").write_text("x" * 400_000, encoding="utf-8")
        task = asyncio.create_task(dev.run("read big.txt"))
        while not entered.is_set():
            await asyncio.sleep(0.01)
        task.cancel()
        release.set()
        try:
            await task
        except asyncio.CancelledError:
            pass
        assert dev.status == "interrupted" and never_answered(dev.messages) == [], (
            dev.messages[-2:]
        )
    finally:
        agent_module.dump_large_tool_result = real_dump
        release.set()
        restore()
    print("[a_cancel_during_a_dump_seals_the_call] OK")


# -- arguments ----------------------------------------------------------------------


class _MalformedToolArgsLLM:
    """Returns one bad-JSON tool call, then on retry returns complete.
    Verifies the agent's loop recovers from the JSON error."""

    def __init__(self) -> None:
        self._turn = 0

    async def model_name(self) -> str:
        return "bad-json"

    async def chat(self, messages, tools=None, **_kwargs):
        turn = self._turn
        self._turn += 1
        if turn == 0:
            # Hand-craft an arguments string that isn't valid JSON.
            return {
                "content": "trying tool",
                "tool_calls": [
                    {"id": "bad_1", "name": "hire", "arguments": "{not: json}"}
                ],
            }
        return {
            "content": "done",
            "tool_calls": [tc("good_1", "complete", report="ok")],
        }


async def test_malformed_tool_args_does_not_crash() -> None:
    """The agent must recover from a tool_call whose arguments aren't valid
    JSON, log a [tool_args_error] tool message, and continue the loop."""
    ceo = new_ceo()
    agent_module.LLM = _MalformedToolArgsLLM()
    result = await ceo.run("try a thing")
    assert result.kind == "done", result
    # Find the [tool_args_error] message in history.
    err_msgs = [
        m
        for m in ceo.messages
        if m.get("role") == "tool" and "[tool_args_error]" in m.get("content", "")
    ]
    assert len(err_msgs) == 1, f"expected one tool_args_error, got {err_msgs}"
    print("[malformed_tool_args_does_not_crash] OK")


async def test_broken_arguments_are_not_kept_in_the_history() -> None:
    """Servers parse each stored call's arguments into a dict for the chat
    template on every request: a broken string would fail them all."""

    def dev_turn(n: int, messages: list) -> dict[str, Any]:
        if n == 0:
            return reply(
                {"id": "b1", "name": "list_workspace", "arguments": '{"path": '},
                {"id": "b2", "name": "list_workspace", "arguments": "[1, 2]"},
            )
        return reply(tc("c", "complete", report="ok"))

    restore = install(ScriptLLM({"Dev": dev_turn}))
    try:
        _ceo, _mgr, dev = make_team()
        await dev.run("go")
        first = next(m for m in dev.messages if m["role"] == "assistant")
        assert [c["function"]["arguments"] for c in first["tool_calls"]] == ["{}", "{}"]
        errors = [m["content"] for m in dev.messages if m["role"] == "tool"][:2]
        assert 'You sent: {"path":' in errors[0] and "JSON object" in errors[0], errors[
            0
        ]
        assert "not list" in errors[1], errors[1]
        for m in dev.messages:  # every stored call parses to a dict
            for c in m.get("tool_calls") or []:
                assert isinstance(json.loads(c["function"]["arguments"] or "{}"), dict)
    finally:
        restore()
    print("[broken_arguments_are_not_kept_in_the_history] OK")


async def test_a_call_cut_off_at_the_limit_is_said_to_be() -> None:
    """A file too long for one reply arrives as half a call. "Unterminated
    string ... call it again" had an agent write the same file again."""

    def dev_turn(n: int, messages: list) -> dict[str, Any]:
        half = '{"path": "a.txt", "content": "' + "x" * 50
        if n == 0:
            cut = reply(
                {"id": "b1", "name": "write_workspace", "arguments": "{oops"},
                {"id": "b2", "name": "write_workspace", "arguments": half},
            )
            return {**cut, "finish_reason": "length"}
        if n == 1:
            cut = reply({"id": "b3", "name": "exec_code", "arguments": half})
            return {**cut, "finish_reason": "length"}
        return reply(tc("c", "complete", report="ok"))

    restore, saved = (
        install(ScriptLLM({"Dev": dev_turn})),
        set_config(max_output_tokens=4096),
    )
    try:
        _ceo, _mgr, dev = make_team()
        await dev.run("go")
        broken, file, code = [
            m["content"] for m in dev.messages if m["role"] == "tool"
        ][:3]
        # (Only the last call of a reply can be the one that was cut.)
        assert classify(broken) == "bad_args_json", broken
        for said in (file, code):
            assert classify(said) == "call_cut_off", said
            assert "4,096 tokens" in said and "nothing was done" in said, said
        assert "mode 'append'" in file and "append" not in code, (file, code)
    finally:
        restore_config(saved)
        restore()
    print("[a_call_cut_off_at_the_limit_is_said_to_be] OK")


def test_every_stored_call_has_object_arguments() -> None:
    w = Agent.__new__(Agent)
    calls = [
        {"id": "a", "name": "x", "arguments": '{"path": "a"}'},
        {"id": "b", "name": "x", "arguments": '{"path": '},
        {"id": "c", "name": "x", "arguments": "[1]"},
        {"id": "d", "name": "x", "arguments": ""},
    ]
    msg = Agent._build_assistant_message(w, "", calls)
    assert [c["function"]["arguments"] for c in msg["tool_calls"]] == [
        '{"path": "a"}',
        "{}",
        "{}",
        "{}",
    ]
    print("[every_stored_call_has_object_arguments] OK")


def test_models_get_clean_tool_schemas() -> None:
    restore = install(ScriptLLM({}))
    try:
        ceo, _mgr, dev = make_team()
        for agent in (ceo, dev):
            for t in agent.tools:
                assert set(t["function"]) <= {"name", "description", "parameters"}, t[
                    "function"
                ].keys()
    finally:
        restore()
    print("[models_get_clean_tool_schemas] OK")


async def test_arguments_are_fitted_to_the_schemas() -> None:
    assert _fit_args("assign", {"agent_id": "x", "task": {"goal": "a"}})[0][
        "task"
    ].startswith("{")
    assert _fit_args("await_results", {"task_handles": "t1"})[0]["task_handles"] == [
        "t1"
    ]
    assert _fit_args("check_status", {"depth": "2"})[0]["depth"] == 2
    assert _fit_args("check_status", {"depth": "deep"})[1] is not None

    def dev(n: int, messages: list) -> dict[str, Any]:
        return reply(tc("c", "complete", report="ok"))

    restore = install(ScriptLLM({"Dev": dev}))
    try:
        _ceo, mgr, child = make_team()
        out = mgr._tool_assign(agent_id=child.id, task={"goal": "write app.py"})
        assert "task_handle" in out, out
        await asyncio.gather(*mgr.task_assignments.values())
        assert all(isinstance(m.get("content"), str) for m in child.messages)
    finally:
        restore()
    print("[arguments_are_fitted_to_the_schemas] OK")


async def test_a_call_without_its_arguments_is_explained() -> None:
    """A long write_file call arrived empty from a real server: the agent got
    `KeyError: 'path'` instead of being told what went missing."""

    def dev(n: int, messages: list) -> dict[str, Any]:
        if n == 0:
            return reply(tc("w0", "write_file"))  # no arguments at all
        if n == 1:
            return reply(tc("w1", "write_file", path="a.txt"))  # no content
        return reply(tc("c", "complete", report="ok"))

    restore = install(ScriptLLM({"Dev": dev}))
    try:
        _boss, _mgr, worker = make_team()
        result = await worker.run("write a file")
        assert result.kind == "done", result
        replies = [
            str(m["content"]) for m in worker.messages if m.get("role") == "tool"
        ]
        assert "arrived with no arguments" in replies[0] and "`path`" in replies[0], (
            replies[0]
        )
        assert "smaller parts" in replies[0]
        assert "missing `content`" in replies[1] and "KeyError" not in replies[1], (
            replies[1]
        )
    finally:
        restore()
    print("[a_call_without_its_arguments_is_explained] OK")


def test_small_things_from_the_second_run() -> None:
    """The 4D run: 8 of its 11 errors were exec calls without `language`
    (the refusal didn't say what it takes), and a tests/__pycache__ folder
    shipped with the deliverables."""
    from taskgenie.agent import _fit_args

    # Now not even an error: `language` left out is guessed from the code
    # (round 5: shell, for this one).
    _args, problem = _fit_args("exec_workspace", {"code": "node tests/run.js"})
    assert problem is None, problem
    assert work._guess_language("node tests/run.js") == "shell"
    assert work._scrubbed_env()["PYTHONDONTWRITEBYTECODE"] == "1"
    print("[small_things_from_the_second_run] OK")


async def test_the_live_runs_tool_slips() -> None:
    """A live run's mistakes, each now caught or explained:
    - exec_* without `language` (2): guessed from the code;
    - Python sent as shell (1): run, and told it's Python;
    - a screenshot's absolute scratch path to view_image (2): found there;
    - overwrite warnings for an integrator that owns its file (7): only if
      someone else changed it since this agent read or wrote it;
    - a missing argument (4): the message names what did arrive."""
    from taskgenie.agent import _fit_args

    assert work._guess_language("import os\nprint(os.getcwd())") == "python"
    assert work._guess_language("ls -la && npm test") == "shell"
    assert work._guess_language("ls -la") == "shell"  # (parses as `ls - la`)
    assert work._guess_language("x = 1\nprint(x)") == "python"
    assert work._guess_language("#!/bin/bash\necho hi") == "shell"

    agent = SimpleNamespace(
        name="Dev",
        scratch_dir=work.scratch_for("Dev-r6", str(CONFIG.work_dir / "r6" / "scratch")),
        workspace_dir=tempfile.mkdtemp(),
        workspace_stamps={},
    )
    out = await work._exec_code(agent, {"code": "print(6 * 7)"})
    assert "42" in out, out
    out = await work._exec_code(
        agent, {"language": "shell", "code": "t = open('x.md').read()\nprint(t)"}
    )
    assert "run it with language='python'" in out, out

    shot = Path(agent.scratch_dir) / "shots" / "menu.png"
    shot.parent.mkdir(parents=True)
    shot.write_bytes(make_png(32, 24))
    reply = work._view_image_io(agent, {"path": str(shot)})  # area left out
    assert isinstance(reply, images.ImageReply), reply
    assert "ERROR" in str(work._view_image_io(agent, {"path": "/etc/passwd"}))

    ws = Path(agent.workspace_dir)
    (ws / "CONTRACT.md").write_text("v1", encoding="utf-8")
    await work._read_workspace(agent, {"path": "CONTRACT.md"})
    for version in ("v2", "v3"):
        out = await work._write_workspace(
            agent, {"path": "CONTRACT.md", "content": version, "mode": "overwrite"}
        )
        assert out.startswith("wrote"), out  # its own file, changed by nobody else
    await asyncio.sleep(0.01)
    (ws / "CONTRACT.md").write_text("someone else's change", encoding="utf-8")
    out = await work._write_workspace(
        agent, {"path": "CONTRACT.md", "content": "v4", "mode": "overwrite"}
    )
    assert "refused" in out, out  # changed by someone else since

    # A workspace file edited with the scratch's edit_file: told where it is.
    (ws / "tests").mkdir()
    (ws / "tests" / "run.py").write_text("x = 1\n", encoding="utf-8")
    out = await work._edit_file(
        agent, {"path": "tests/run.py", "old_text": "x = 1", "new_text": "x = 2"}
    )
    assert "IS in the shared workspace" in out and "edit_workspace" in out, out
    out = await work._read_workspace(agent, {"path": "shots/menu.png"})
    assert "IS in your scratch" in out, out
    out = await work._read_file(agent, {"path": "nowhere.txt"})
    assert "does not exist" in out and "IS in" not in out, out

    _args, problem = _fit_args(
        "edit_file", {"file": "a.py", "old_text": "x", "new_text": "y"}
    )
    assert problem is not None and "`file`" in problem and "`path`" in problem, problem
    print("[the_live_runs_tool_slips] OK")


async def test_an_extra_argument_doesnt_stop_a_message() -> None:
    """A live run: a lead's `message` also carried `task_handles: []` -- a
    TypeError (the management tools take their arguments as keywords), and
    the message never went. It's ignored, as the other tools ignore one."""
    _ceo, mgr, dev = make_team()
    busy = asyncio.get_running_loop().create_future()
    dev._run_task = busy  # type: ignore[assignment]
    try:
        out = await mgr._execute_tool(
            "message", {"to": dev.id, "text": "heads-up", "task_handles": []}
        )
        assert "Sent to" in out, out
        assert [m["text"] for m in dev.inbox] == ["heads-up"], dev.inbox
        out = await mgr._execute_tool("check_status", {"verbose": True})
        assert "TypeError" not in str(out), out
    finally:
        busy.cancel()
    print("[an_extra_argument_doesnt_stop_a_message] OK")


async def test_tool_results_keep_non_ascii_text() -> None:
    def ceo(n: int, messages: list) -> dict[str, Any]:
        if n == 0:
            return reply(
                tc(
                    "h",
                    "hire",
                    name="Größe",
                    role_type="manager",
                    role_prompt="Daten 日本",
                )
            )
        return reply(tc("c", "complete", report="ok"))

    restore = install(ScriptLLM({"CEO": ceo}))
    try:
        boss, _mgr, _dev = make_team()
        await boss.run("hire")
        result = next(
            m
            for m in boss.messages
            if m.get("role") == "tool" and "agent_id" in str(m["content"])
        )
        assert "Größe" in result["content"] and "\\u" not in result["content"], result[
            "content"
        ]
    finally:
        restore()
    print("[tool_results_keep_non_ascii_text] OK")


# -- whose tool it is ---------------------------------------------------------------


async def test_agents_only_run_their_own_tools() -> None:
    def ceo_turn(n: int, messages: list) -> dict[str, Any]:
        if n == 0:
            return reply(tc("x", "exec_code", language="python", code="print(1)"))
        return reply(tc("c", "complete", report="ok"))

    def dev_turn(n: int, messages: list) -> dict[str, Any]:
        if n == 0:
            return reply(
                tc("q", "ask_user", question="Red or blue?"),
                tc("h", "hire", name="X", role_type="worker", role_prompt="x"),
            )
        return reply(tc("c", "complete", report="ok"))

    restore = install(ScriptLLM({"CEO": ceo_turn, "Dev": dev_turn}))
    try:
        ceo, _mgr, dev = make_team()
        assert (await ceo.run("go")).kind == "done"
        assert "[unknown_tool] exec_code is not one of your tools" in ceo.messages[-2][
            "content"
        ] or any(
            "[unknown_tool] exec_code" in str(m.get("content")) for m in ceo.messages
        )
        result = await dev.run("go")
        assert result.kind == "done", "a worker's ask_user must not pause the run"
        replies = [str(m["content"]) for m in dev.messages if m["role"] == "tool"]
        assert any("[unknown_tool] ask_user" in r for r in replies), replies
        assert any("[unknown_tool] hire" in r for r in replies), replies
    finally:
        restore()
    print("[agents_only_run_their_own_tools] OK")


async def test_a_lead_calling_a_workers_tool_is_told_so() -> None:
    """Live run: a manager called write_workspace (a worker's tool) with
    the wrong arguments and was told "missing `content`, call it again"
    -- which it never could -- then completed with a "placeholder" report
    and was fired. It's told the tool isn't its own, and to delegate."""
    seen: list[str] = []

    def eng(turn: int, messages: list) -> Any:
        if turn == 0:
            return reply(
                tc("w", "write_workspace", path="design/DOC.md", report="placeholder")
            )
        seen.append(str(messages[-1].get("content")))
        return reply(tc("c", "complete", report="delegated"))

    restore = install(ScriptLLM({"Eng": eng}))
    try:
        _ceo, mgr, _dev = make_team()
        await mgr.run("merge the drafts")
    finally:
        restore()
    assert (
        seen and "[unknown_tool] write_workspace is not one of your tools" in seen[0]
    ), seen
    assert "worker" in seen[0] and "tool_args_error" not in seen[0], seen
    print("[a_lead_calling_a_workers_tool_is_told_so] OK")


async def test_the_right_hint_for_a_tool_not_its_own() -> None:
    _ceo, mgr, _dev = make_team()
    out = await mgr._execute_tool("reply_to_user", {"text": "hi"})
    assert "[unknown_tool]" in out and "worker's tool" not in out, out
    out = await mgr._execute_tool("write_workspace", {"path": "a", "content": "b"})
    assert "worker's tool" in out, out
    print("[the_right_hint_for_a_tool_not_its_own] OK")


async def _async_tests() -> None:
    await test_complete_seals_its_own_tool_call()
    await test_blocker_seals_its_own_tool_call()
    await test_ask_user_seals_its_own_tool_call()
    await test_complete_after_another_call_answers_both()
    await test_complete_first_seals_trailing_call()
    await test_tool_pipeline_guard_seals_on_dump_failure()
    await test_a_cancel_during_a_dump_seals_the_call()
    await test_malformed_tool_args_does_not_crash()
    await test_broken_arguments_are_not_kept_in_the_history()
    await test_a_call_cut_off_at_the_limit_is_said_to_be()
    await test_arguments_are_fitted_to_the_schemas()
    await test_a_call_without_its_arguments_is_explained()
    await test_the_live_runs_tool_slips()
    await test_an_extra_argument_doesnt_stop_a_message()
    await test_tool_results_keep_non_ascii_text()
    await test_agents_only_run_their_own_tools()
    await test_a_lead_calling_a_workers_tool_is_told_so()
    await test_the_right_hint_for_a_tool_not_its_own()


def main() -> int:
    asyncio.run(_async_tests())
    test_seal_tool_batch_rejects_out_of_range_index()
    test_every_stored_call_has_object_arguments()
    test_models_get_clean_tool_schemas()
    test_small_things_from_the_second_run()
    print("All tool-call tests passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
