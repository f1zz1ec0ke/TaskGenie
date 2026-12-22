"""How an agent's task ends, and what a call's arguments may look like:
`complete` (or an ending in prose) over work still going on or unread mail,
`rehire` starting really afresh, a blocker told once, and the slips models
make in JSON (null, 30.0, half an emoji, NaN).

Standalone: `python -m tests.test_task_endings`. No real model is used.
"""

from __future__ import annotations

import asyncio
import json
import sys
from typing import Any

from taskgenie.agent import Agent, _fit_args, _load_arguments, _object_arguments
from taskgenie.archivist import _is_instruction
from taskgenie.check import classify
from taskgenie.events import BUS
from taskgenie.org import Org, current_org
from tests.test_messaging import _team
from tests.test_review_rt4 import ScriptLLM, _install, _wait_until, reply, tc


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

        restore = _install(ScriptLLM({"Eng": eng, "Dev": dev}))
        try:
            _ceo, mgr, wkr = _team()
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
            assert not _is_instruction(messages[-2])
            assert "Also rename the folder" in mail
            return reply(tc("c", "complete", report="Renamed too."))
        raise AssertionError("one turn too many")

    restore = _install(ScriptLLM({"Eng": eng}))
    try:
        ceo, mgr, _wkr = _team()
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

    restore = _install(ScriptLLM({"Eng": ends_in_prose, "Dev": dev}))
    try:
        _ceo, mgr, wkr = _team()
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

    restore = _install(ScriptLLM({"Eng": eng, "Dev": dev}))
    try:
        ceo, mgr, wkr = _team()
        assert (await mgr.run("Go")).kind == "blocked"
        await _wait_until(lambda: wkr.status == "working")
        mgr.workspace_stamps["a.txt"] = (1, 2)
        mgr.files_touched["a.txt"] = "workspace"
        mgr.read_workspace_paths.add("a.txt")
        events = BUS.subscribe()
        out = ceo._tool_rehire(mgr.id, "Owns the docs now.")
        rehired = [e for e in _drained(events) if e.kind == "rehire"]
        assert out.startswith("Rehired Eng") and "1 task(s)" in out, out
        assert rehired[0].data["agent_name"] == "Eng"
        assert not (mgr.workspace_stamps or mgr.files_touched)
        assert not (mgr.read_workspace_paths or mgr.blocker_reason)
        assert len(mgr.messages) == 1 and "docs" in mgr.messages[0]["content"]
        await _wait_until(lambda: wkr.status == "interrupted")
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

    restore = _install(ScriptLLM({"Eng": eng}))
    try:
        ceo, mgr, _wkr = _team()
        mgr.status = "done"
        await ceo._tool_message(mgr.id, "How is it going?")
        await _wait_until(lambda: not mgr.side_tasks)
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

    restore = _install(ScriptLLM({"CEO": ceo_script}))
    try:
        ceo, _mgr, _wkr = _team()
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

    restore = _install(ScriptLLM({"Eng": eng}))
    try:
        _ceo, mgr, _wkr = _team()
        result = await mgr.run("Go")
        assert result.report == "ok \ufffd"
        json.dumps(mgr.messages, ensure_ascii=False).encode("utf-8")
    finally:
        restore()
    print("[half_an_emoji_and_nan] OK")


async def main() -> int:
    await test_complete_over_running_work_is_refused_once()
    await test_ending_in_prose_reads_the_mail_first()
    await test_rehire_starts_afresh()
    await test_a_blocker_in_an_answer_is_told_once()
    await test_an_old_blocker_does_not_come_back()
    test_nulls_and_whole_floats_fit()
    await test_half_an_emoji_and_nan()
    print("\n== all task ending tests passed ==")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
