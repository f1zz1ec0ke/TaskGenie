"""How an agent's task ends, and what a call's arguments may look like:
`complete` (or an ending in prose) over work still going on or unread mail,
`rehire` starting really afresh, a blocker told once, and the slips models
make in JSON (null, 30.0, half an emoji, NaN); a task that ends without a
result (the model's server gone, the turn limit, nothing said), and a report
that's no report.

Standalone: `python -m tests.test_task_endings`. No real model is used.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

from taskgenie import agent as agent_module
from taskgenie.agent import Agent, _fit_args, _load_arguments, _object_arguments
from taskgenie.archivist import is_instruction
from taskgenie.check import classify
from taskgenie.config import CONFIG
from taskgenie.events import BUS
from taskgenie.org import Org, current_org
from taskgenie.prompts import CUT_OFF_NUDGE, SILENT_PREFIX
from tests.fakes import ScriptLLM, reply
from tests.helpers import (
    BusRecorder,
    install,
    make_team,
    new_ceo,
    restore_config,
    set_config,
    tc,
    wait_until_settled,
)


async def test_complete_over_running_work_is_refused_once() -> None:
    """Completing ends what a team is still doing: said once, naming it; then
    the results come in, or the second `complete` means it."""

    async def dev(n: int, m: list) -> dict[str, Any]:
        await asyncio.sleep(0.05)
        return reply(tc("d", "complete", report="written"))

    async def one(insists: bool) -> None:
        said: list[str] = []

        def eng(n: int, messages: list) -> dict[str, Any]:
            if n == 0:
                return reply(tc("a", "assign", agent_id=wkr.id, task="write it"))
            if n == 1:
                return reply(tc("b", "complete", report="all good"))
            if n == 2:
                said.append(messages[-1]["content"])
                if insists:
                    return reply(tc("c", "complete", report="never mind Dev"))
                handles = list(mgr.task_assignments)
                return reply(tc("c", "await_results", task_handles=handles))
            return reply(tc("e", "complete", report="Dev: written"))

        restore = install(ScriptLLM({"Eng": eng, "Dev": dev}))
        try:
            _ceo, mgr, wkr = make_team()
            result = await mgr.run("Get it written")
            handle = next(iter(mgr.task_assignments))
            assert handle in said[0] and "Dev" in said[0], said
            assert "await_results" in said[0]
            assert classify(said[0]) == "complete_tasks_running"
            task = mgr.task_assignments[handle]
            if insists:
                assert result.report == "never mind Dev" and task.cancelled()
            else:
                assert result.report == "Dev: written" and not task.cancelled()
        finally:
            restore()

    await one(insists=False)
    await one(insists=True)
    print("[complete_over_running_work_is_refused_once] OK")


async def test_ending_in_prose_reads_the_mail_first() -> None:
    """Text without a tool call, twice, is taken as the report -- but not over
    mail the sender was told would be read, or work still going on."""

    def eng(n: int, messages: list) -> dict[str, Any]:
        if n == 0:
            return reply(content="Everything is in place.")
        if n == 1:
            mgr.receive_mail("Also rename the folder", ceo)
            return reply(content="Everything is in place.")
        if n == 2:
            told, mail = messages[-2]["content"], messages[-1]["content"]
            assert "New messages arrived" in told and "CEO" in told, told
            # (Not the task a compaction keeps word for word.)
            assert not is_instruction(messages[-2])
            assert "Also rename the folder" in mail
            return reply(tc("c", "complete", report="Renamed too."))
        raise AssertionError("one turn too many")

    restore = install(ScriptLLM({"Eng": eng}))
    try:
        ceo, mgr, _wkr = make_team()
        result = await mgr.run("Put it in place")
        assert result.report == "Renamed too." and not mgr.inbox
    finally:
        restore()

    def ends_in_prose(n: int, messages: list) -> dict[str, Any]:
        if n == 4:
            assert "still going on" in messages[-1]["content"]
        return (
            reply(tc("a", "assign", agent_id=wkr.id, task="t"), content=f"Done {n}.")
            if n == 1
            else reply(content=f"Done {n}.")
        )

    async def dev(n: int, m: list) -> dict[str, Any]:
        await asyncio.sleep(3600)
        raise AssertionError("unreachable")

    restore = install(ScriptLLM({"Eng": ends_in_prose, "Dev": dev}))
    try:
        _ceo, mgr, wkr = make_team()
        result = await mgr.run("Go")
        # Turn 0 nudged, 1 assigns, 2 nudged, 3 refused, 4 nudged, 5 taken.
        assert result.report == "Done 5.", result.report
    finally:
        restore()
    print("[ending_in_prose_reads_the_mail_first] OK")


async def test_rehire_starts_afresh() -> None:
    """A new charter knows nothing of the old one's files, and a blocked
    manager's team doesn't work on for a boss who's forgotten it."""

    async def dev(n: int, m: list) -> dict[str, Any]:
        await asyncio.sleep(3600)
        raise AssertionError("unreachable")

    def eng(n: int, messages: list) -> dict[str, Any]:
        if n == 0:
            return reply(tc("a", "assign", agent_id=wkr.id, task="write it"))
        return reply(tc("b", "report_blocker", reason="no key", needs="a key"))

    restore = install(ScriptLLM({"Eng": eng, "Dev": dev}))
    try:
        ceo, mgr, wkr = make_team()
        assert (await mgr.run("Go")).kind == "blocked"
        await wait_until_settled(lambda: wkr.status == "working")
        mgr.workspace_stamps["a.txt"] = (1, 2)
        mgr.files_touched["a.txt"] = "workspace"
        events = BUS.subscribe()
        out = ceo._tool_rehire(mgr.id, "Owns the docs now.")
        rehired = [e for e in _drained(events) if e.kind == "rehire"]
        assert out.startswith("Rehired Eng") and "1 task(s)" in out, out
        assert rehired[0].data["agent_name"] == "Eng"
        assert not (mgr.workspace_stamps or mgr.files_touched or mgr.blocker_reason)
        assert len(mgr.messages) == 1 and "docs" in mgr.messages[0]["content"]
        await wait_until_settled(lambda: wkr.status == "interrupted")
    finally:
        restore()
    print("[rehire_starts_afresh] OK")


def _drained(queue: Any) -> list[Any]:
    out = []
    BUS.unsubscribe(queue)
    while not queue.empty():
        out.append(queue.get_nowait())
    return out


async def test_a_blocker_in_an_answer_is_told_once() -> None:
    """Asked how it's going, an agent that answers with a blocker told its
    manager twice: the blocker's mail, and the reply without its needs."""

    def eng(n: int, messages: list) -> dict[str, Any]:
        return reply(
            tc(
                "b",
                "report_blocker",
                reason="no key",
                needs="a key",
                partial_progress="",
            )
        )

    restore = install(ScriptLLM({"Eng": eng}))
    try:
        ceo, mgr, _wkr = make_team()
        mgr.status = "done"
        await ceo._tool_message(mgr.id, "How is it going?")
        await wait_until_settled(lambda: not mgr.side_tasks)
        assert len(ceo.inbox) == 1, ceo.inbox
        assert ceo.inbox[0]["reply"]
        assert "no key" in ceo.inbox[0]["text"] and "a key" in ceo.inbox[0]["text"]
        assert mgr._answering_to is None
    finally:
        restore()
    print("[a_blocker_in_an_answer_is_told_once] OK")


async def test_an_old_blocker_does_not_come_back() -> None:
    """Resolved, a blocker stayed on the agent: a session resumed at the CEO's
    question showed the blocker before it instead."""

    def ceo_script(n: int, messages: list) -> dict[str, Any]:
        if n == 0:
            return reply(tc("a", "report_blocker", reason="no key", needs="a key"))
        return reply(tc("b", "ask_user", question="Dark or light?"))

    restore = install(ScriptLLM({"CEO": ceo_script}))
    try:
        ceo, _mgr, _wkr = make_team()
        assert (await ceo.run("Go")).kind == "blocked"
        assert ceo.to_dict()["blocker_reason"] == "no key"
        assert (await ceo.run("UNBLOCK: here it is")).kind == "question"
        saved = {a.id: a.to_dict() for a in current_org().agents.values()}
        assert saved[ceo.id]["blocker_reason"] == ""
        events = BUS.subscribe()
        Agent.bulk_load(json.loads(json.dumps(saved)), Org("resumed"))
        kinds = [e.kind for e in _drained(events)]
        assert "spawn" in kinds and "blocked" not in kinds
    finally:
        restore()
    print("[an_old_blocker_does_not_come_back] OK")


def test_nulls_and_whole_floats_fit() -> None:
    """Arguments many models send for "not given", or for any number."""
    args, problem = _fit_args("check_status", {"agent_ids": None, "depth": 2.0})
    assert problem is None and args == {"depth": 2}
    args, problem = _fit_args("wait_for_messages", {"seconds": "30.0"})
    assert problem is None and args == {"seconds": 30}
    args, problem = _fit_args("wait_for_messages", {"seconds": None})
    assert problem is None and args == {}
    # A null required one is missing, and half a number is still no integer.
    _args, problem = _fit_args("hire", {"name": None, "role_type": "worker"})
    assert problem is not None and "`name`" in problem
    for bad in (2.5, "soon", True, float("inf")):
        _args, problem = _fit_args("wait_for_messages", {"seconds": bad})
        assert problem == "`seconds` must be an integer", (bad, problem)
    # An integer past a float's precision stays what it was.
    big = 2**60 + 1
    assert _fit_args("wait_for_messages", {"seconds": str(big)})[0] == {"seconds": big}
    print("[nulls_and_whole_floats_fit] OK")


async def test_half_an_emoji_and_nan() -> None:
    """Neither can go in a file or a request; a NaN also broke the browser's."""
    half, whole = '{"report": "ok \\ud83d"}', '{"report": "ok \\ud83d\\ude00"}'
    assert _load_arguments(half) == {"report": "ok \ufffd"}
    assert json.loads(_object_arguments(half)) == {"report": "ok \ufffd"}
    # An escaped pair is fine as the model wrote it (the server's cache
    # matches the history by it).
    assert _load_arguments(whole) == {"report": "ok \U0001f600"}
    assert _object_arguments(whole) == whole
    # In two pieces of a stream, one character.
    assert _load_arguments('{"report": "\ud83d\ude00"}') == {"report": "\U0001f600"}
    assert _object_arguments('{"score": NaN}') == "{}"

    def eng(n: int, messages: list) -> dict[str, Any]:
        if n == 0:
            return reply(
                tc("a", "wait_for_messages") | {"arguments": '{"seconds": NaN}'}
            )
        assert "[tool_args_error]" in messages[-1]["content"]
        assert "NaN isn't JSON" in messages[-1]["content"]
        return reply(
            tc("b", "complete") | {"arguments": half}, content="half \ud83d of it"
        )

    restore = install(ScriptLLM({"Eng": eng}))
    try:
        _ceo, mgr, _wkr = make_team()
        result = await mgr.run("Go")
        assert result.report == "ok \ufffd"
        json.dumps(mgr.messages, ensure_ascii=False).encode("utf-8")
    finally:
        restore()
    print("[half_an_emoji_and_nan] OK")


async def test_a_file_name_that_isnt_utf8_breaks_no_agent() -> None:
    """One such file in a listing (an unzipped old archive), and no request of
    that agent's could be sent again, in this session or after a restart. Nor
    may what the user or a manager sends it have half a character."""

    def dev(n: int, m: list) -> dict[str, Any]:
        json.dumps(m, ensure_ascii=False).encode("utf-8")  # (as a request is)
        if n == 0:
            wkr.post_user_message("look \ud83d too")
            return reply(tc("l", "list_workspace"))
        return reply(tc("d", "complete", report="listed"))

    restore = install(ScriptLLM({"Dev": dev}))
    try:
        _ceo, _mgr, wkr = make_team()
        ws = Path(current_org().workspace_root or "")
        (ws / os.fsdecode(b"caf\xe9.txt")).write_text("x", encoding="utf-8")
        result = await wkr.run("list \ud83d it")
        assert (result.kind, result.report) == ("done", "listed"), result
        said = [str(m.get("content")) for m in wkr.messages]
        assert any("caf\ufffd.txt" in s for s in said), said
        assert "list \ufffd it" in said and any("look \ufffd too" in s for s in said)
    finally:
        restore()
    print("[a_file_name_that_isnt_utf8_breaks_no_agent] OK")


# -- turns that end without a result ------------------------------------------------


class _RaisingLLM:
    """Always raises -- simulates a transport error."""

    async def model_name(self) -> str:
        return "raises"

    async def chat(self, messages, tools=None, **_kwargs):
        raise ConnectionError("boom: cannot reach LLM")


async def test_llm_transport_failure_returns_error_result() -> None:
    ceo = new_ceo()
    agent_module.LLM = _RaisingLLM()
    result = await ceo.run("do the thing")
    assert result.kind == "error", result
    assert "LLM failure" in (result.error or "")
    # Agent status is set to error.
    assert ceo.status == "error"
    print("[llm_transport_failure_returns_error_result] OK")


class _LoopingNoOpLLM:
    """Returns a tool call that does NOT terminate the agent loop, every
    turn. Specifically `suggest_follow_up` -- it appends a tool message
    and continues; it never sets done/blocked/exhausted on its own. So
    the outer for-_turn loop hits max_turns_per_agent and falls through
    to the "exhausted" path. Using `complete` or empty turns instead
    would short-circuit before exhaustion."""

    def __init__(self) -> None:
        self._n = 0

    async def model_name(self) -> str:
        return "loop"

    async def chat(self, messages, tools=None, **_kwargs):
        self._n += 1
        return {
            "content": "still going",
            "tool_calls": [
                tc(
                    f"fu_{self._n}",
                    "suggest_follow_up",
                    what_is_needed=f"thing #{self._n}",
                    rationale="reason",
                    who_should_do_it="someone",
                )
            ],
        }


async def test_turn_limit_exhaustion_returns_exhausted() -> None:
    """If the LLM keeps responding with no tool calls forever, the agent
    eventually returns kind="exhausted". Monkeypatch the cap to keep this
    test fast."""
    original_max = CONFIG.max_turns_per_agent
    object.__setattr__(CONFIG, "max_turns_per_agent", 3)
    try:
        ceo = new_ceo()
        agent_module.LLM = _LoopingNoOpLLM()
        result = await ceo.run("loop forever")
        assert result.kind == "exhausted", result
        assert ceo.status == "exhausted"
    finally:
        object.__setattr__(CONFIG, "max_turns_per_agent", original_max)
    print("[turn_limit_exhaustion_returns_exhausted] OK")


async def test_waiting_for_nothing_counts_as_a_turn() -> None:
    def dev(turn: int, messages: list) -> Any:
        return reply(tc(f"w{turn}", "wait_for_messages", seconds=1))

    saved = set_config(max_turns_per_agent=3)
    restore = install(ScriptLLM({"Dev": dev}))
    try:
        _ceo, _mgr, worker = make_team()
        started = time.monotonic()
        result = await asyncio.wait_for(worker.run("poll"), 30)
        assert result.kind == "exhausted" and "turn limit" in result.error, result
        assert time.monotonic() - started < 15
    finally:
        restore()
        restore_config(saved)
    print("[waiting_for_nothing_counts_as_a_turn] OK")


async def test_waiting_turns_dont_use_up_the_limit() -> None:
    """Waits that bring something (here: mail, after a while) don't count
    toward the turn limit. (One that brings nothing does: see
    test_waiting_for_nothing_counts_as_a_turn.)"""
    team: dict[str, Any] = {}

    def dev(n: int, messages: list) -> dict[str, Any]:
        if n < 4:
            asyncio.get_running_loop().call_later(
                1.2, lambda: team["dev"].receive_mail(f"update {n}", team["mgr"])
            )
            return reply(tc(f"w{n}", "wait_for_messages", seconds=5))
        return reply(tc("c", "complete", report="done"))

    restore = install(ScriptLLM({"Dev": dev}))
    saved = CONFIG.max_turns_per_agent
    object.__setattr__(CONFIG, "max_turns_per_agent", 2)
    try:
        _boss, mgr, worker = make_team()
        team.update(dev=worker, mgr=mgr)
        result = await worker.run("wait a while, then finish")
        assert result.kind == "done", result
    finally:
        object.__setattr__(CONFIG, "max_turns_per_agent", saved)
        restore()
    print("[waiting_turns_dont_use_up_the_limit] OK")


class _SilentLLM:
    def __init__(self, finish_reason: str) -> None:
        self.finish_reason = finish_reason
        self.seen: list[list[dict[str, Any]]] = []

    async def model_name(self) -> str:
        return "silent"

    async def chat(self, messages, tools=None, **_kwargs):
        self.seen.append(list(messages))
        return {
            "content": "",
            "tool_calls": [],
            "finish_reason": self.finish_reason,
            "usage": {},
        }


async def test_an_agent_that_says_nothing_hasnt_succeeded() -> None:
    for finish in ("stop", "length"):
        llm = _SilentLLM(finish)
        restore = install(llm)
        try:
            _ceo, _mgr, dev = make_team()
            result = await dev.run("write it")
            assert result.kind == "error" and "no answer" in (result.error or ""), (
                result
            )
            if finish == "length":
                assert llm.seen[1][-1]["content"] == CUT_OFF_NUDGE
        finally:
            restore()
    print("[an_agent_that_says_nothing_hasnt_succeeded] OK")


async def test_saying_nothing_doesnt_stop_a_team_at_work() -> None:
    """A lead that said it was waiting, then only thought so, "produced no
    answer": its team was stopped mid-task -- the CEO's, everyone. It's told
    what's still going on instead; for a while, not for good."""
    from taskgenie.agent import _MAX_SILENT

    written = asyncio.Event()

    def silent() -> dict[str, Any]:
        return {"content": "", "tool_calls": [], "reasoning": "I wait for Dev."}

    async def dev(n: int, m: list) -> dict[str, Any]:
        await written.wait()
        return reply(tc("d", "complete", report="written"))

    def eng(n: int, messages: list) -> dict[str, Any]:
        if n == 0:
            return reply(tc("a", "assign", agent_id=wkr.id, task="write it"))
        if n == 1:
            return reply(content="Dev is on it; I'm waiting for the result.")
        if n < 5:
            return silent()
        if n > 5:
            return reply(tc("c", "complete", report="Dev: written"))
        note = messages[-1]
        assert note["content"].startswith(SILENT_PREFIX), note
        assert "still going on" in note["content"] and "(Dev)" in note["content"]
        assert not is_instruction(note)
        written.set()
        return reply(tc("w", "await_results", task_handles=list(mgr.task_assignments)))

    restore = install(ScriptLLM({"Eng": eng, "Dev": dev}))
    try:
        _ceo, mgr, wkr = make_team()
        result = await mgr.run("Get it written")
        assert (result.kind, result.report) == ("done", "Dev: written"), result
        assert wkr.status == "done", wkr.status
    finally:
        restore()

    written.clear()
    llm = ScriptLLM(
        {
            "Dev": dev,
            "Eng": lambda n, m: (
                reply(tc("a", "assign", agent_id=wkr.id, task="write it"))
                if n == 0
                else silent()
            ),
        }
    )
    restore = install(llm)
    try:
        _ceo, mgr, wkr = make_team()
        result = await mgr.run("Get it written")
        assert result.kind == "error" and wkr.status == "interrupted", result
        assert llm.turns["Eng"] == 1 + 2 * (_MAX_SILENT + 1), llm.turns
    finally:
        restore()
    print("[saying_nothing_doesnt_stop_a_team_at_work] OK")


async def test_running_out_of_tokens_is_an_error_event() -> None:
    """The session's token budget ended an agent without an `error` event:
    the log had no word of it."""
    llm = ScriptLLM(
        {
            "Dev": lambda n, m: {
                **reply(tc("l", "list_workspace")),
                "usage": {"prompt_tokens": 900, "completion_tokens": 200},
            }
        }
    )
    restore, saved = install(llm), set_config(max_session_tokens=1000)
    bus = BusRecorder()
    try:
        _ceo, _mgr, dev = make_team()
        result = await dev.run("write it")
        assert result.kind == "error" and "budget of 1000 tokens" in result.error
        said = [e.data["message"] for e in bus.events() if e.kind == "error"]
        assert said == [result.error], said
    finally:
        bus.close()
        restore_config(saved)
        restore()
    print("[running_out_of_tokens_is_an_error_event] OK")


async def test_a_runaway_reasoning_is_clipped() -> None:
    from taskgenie.prompts import CUT_OFF_NUDGE

    loop = "But wait -- is that the right conversion? " * 15000  # ~630k chars

    def dev(n: int, messages: list) -> dict[str, Any]:
        if n == 0:
            return {
                "content": "",
                "tool_calls": [],
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 177687,
                    "total_tokens": 177697,
                },
                "finish_reason": "length",
                "reasoning": "Level 1 camera faces +z. "
                + loop
                + "B) Fix the level data.",
            }
        return reply(tc("c", "complete", report="decided: fix the level data"))

    restore = install(ScriptLLM({"Dev": dev}))
    try:
        _boss, _mgr, worker = make_team()
        result = await worker.run("check the camera directions")
        assert result.kind == "done", result
        stored = next(m for m in worker.messages if m.get("role") == "assistant")
        thought = str(stored.get("reasoning_content") or "")
        assert (
            len(thought) < 10_000 and "characters of this reasoning dropped" in thought
        ), len(thought)
        assert thought.startswith("Level 1 camera") and thought.endswith(
            "B) Fix the level data."
        )
        assert any(m.get("content") == CUT_OFF_NUDGE for m in worker.messages)
        assert "thought for too long" in CUT_OFF_NUDGE
    finally:
        restore()
    print("[a_runaway_reasoning_is_clipped] OK")


# -- the report ---------------------------------------------------------------------


async def test_a_report_that_isnt_a_string_is_kept_as_text() -> None:
    restore = install(
        ScriptLLM(
            {
                "CEO": lambda n, m: reply(
                    tc("c", "complete", report={"summary": "ok", "files": ["a.py"]})
                )
            }
        )
    )
    try:
        ceo, _mgr, _dev = make_team()
        result = await ceo.run("go")
        assert isinstance(result.report, str) and '"summary": "ok"' in result.report
    finally:
        restore()
    print("[a_report_that_isnt_a_string_is_kept_as_text] OK")


async def test_a_placeholder_report_is_refused_once() -> None:
    """Live run: two leads completed with "placeholder" (their deliverable
    unwritten) and were fired with their teams. The first such `complete`
    in a run is refused; a second goes through; a real report never is."""
    seen: list[str] = []

    def eng(turn: int, messages: list) -> Any:
        if turn > 0:
            seen.append(str(messages[-1].get("content")))
        if turn == 0:
            return reply(tc("c0", "complete", report="placeholder"))
        return reply(tc(f"c{turn}", "complete", report="placeholder2"))

    restore = install(ScriptLLM({"Eng": eng}))
    try:
        _ceo, mgr, _dev = make_team()
        result = await mgr.run("write qa/BUGS.md")
    finally:
        restore()
    assert len(seen) == 1 and "it's all your manager gets" in seen[0], seen
    assert result.report == "placeholder2", result  # (the second goes through)
    assert (
        mgr._placeholder_refusal(
            {"report": "Wrote qa/BUGS.md (13 bugs); checked by QAReviewer."}
        )
        is None
    )
    print("[a_placeholder_report_is_refused_once] OK")


async def main() -> int:
    await test_complete_over_running_work_is_refused_once()
    await test_ending_in_prose_reads_the_mail_first()
    await test_rehire_starts_afresh()
    await test_a_blocker_in_an_answer_is_told_once()
    await test_an_old_blocker_does_not_come_back()
    test_nulls_and_whole_floats_fit()
    await test_half_an_emoji_and_nan()
    await test_a_file_name_that_isnt_utf8_breaks_no_agent()
    await test_llm_transport_failure_returns_error_result()
    await test_turn_limit_exhaustion_returns_exhausted()
    await test_waiting_for_nothing_counts_as_a_turn()
    await test_waiting_turns_dont_use_up_the_limit()
    await test_an_agent_that_says_nothing_hasnt_succeeded()
    await test_saying_nothing_doesnt_stop_a_team_at_work()
    await test_running_out_of_tokens_is_an_error_event()
    await test_a_runaway_reasoning_is_clipped()
    await test_a_report_that_isnt_a_string_is_kept_as_text()
    await test_a_placeholder_report_is_refused_once()
    print("\n== all task ending tests passed ==")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
