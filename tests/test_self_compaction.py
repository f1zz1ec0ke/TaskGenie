"""Agents compact themselves, in their own conversation: the request is
the agent's history plus one instruction, with its own tools, model and
lane, so a server that caches conversations reads only the instruction.
The Archivist only steps in when the agent's context overflowed. Also:
the harness's fact sheet, and the model's reasoning going back with each
turn.

Standalone: `python -m tests.test_self_compaction`. No real model is used.
"""

from __future__ import annotations

import asyncio
import copy
import json
import sys
from types import SimpleNamespace
from typing import Any

from taskgenie import archivist as archivist_module
from taskgenie.agent import Agent
from taskgenie.archivist import (
    ARCHIVIST_SYSTEM_PROMPT,
    FACTS_MARKER,
    PINNED_INSTRUCTION_MARKER,
    SELF_COMPACTION_MARKER,
    _latest_instruction,
)
from taskgenie.config import CONFIG
from taskgenie.context import count_tokens
from taskgenie.events import BUS
from taskgenie.llm import _StreamAccumulator
from taskgenie.org import current_org
from taskgenie.prompts import RESUMED_NOTE, worker_prompt
from taskgenie.result import RunResult
from tests.test_review_rt4 import _install


class RecordingLLM:
    """Replies from a list, in order; records every call."""

    def __init__(self, *replies: Any) -> None:
        self.replies = list(replies)
        self.calls: list[dict[str, Any]] = []

    async def model_name(self) -> str:
        return "recording"

    async def chat(self, messages, tools=None, **kwargs):
        self.calls.append(
            {"messages": copy.deepcopy(messages), "tools": tools, **kwargs}
        )
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return {"usage": {"prompt_tokens": 50, "completion_tokens": 7}, **reply}


class ContextOverflow(Exception):
    def __str__(self) -> str:
        return "This model's maximum context length is 4096 tokens (context_length_exceeded)"


def _worker(turns: int = 12) -> Agent:
    w = Agent(
        name="W",
        role_type="worker",
        system_prompt=worker_prompt("W", "Boss", "Write the notes."),
    )
    w.messages.append({"role": "user", "content": "Write the notes."})
    for i in range(turns):
        w.messages.append(
            {
                "role": "assistant",
                "content": f"Reading part {i}.",
                "reasoning_content": f"Part {i} next.",
                "tool_calls": [
                    {
                        "id": f"r{i}",
                        "type": "function",
                        "function": {
                            "name": "read_file",
                            "arguments": json.dumps({"path": f"n{i}.md"}),
                        },
                    }
                ],
            }
        )
        w.messages.append(
            {"role": "tool", "tool_call_id": f"r{i}", "content": "z" * 400}
        )
    return w


class _SmallWindow:
    """A context window small enough that the history is over the line."""

    def __enter__(self) -> None:
        self.saved = (CONFIG.ctx_window_tokens, CONFIG.compact_at_pct)
        object.__setattr__(CONFIG, "ctx_window_tokens", 4000)
        object.__setattr__(CONFIG, "compact_at_pct", 0.5)

    def __exit__(self, *_exc: object) -> None:
        object.__setattr__(CONFIG, "ctx_window_tokens", self.saved[0])
        object.__setattr__(CONFIG, "compact_at_pct", self.saved[1])


async def test_the_request_is_the_history_plus_one_message() -> None:
    llm = RecordingLLM(
        {"content": "I read parts 0-11 of the notes; nothing written yet."}
    )
    restore = _install(llm)
    try:
        w = _worker()
        history = copy.deepcopy(w.messages)
        with _SmallWindow():
            assert await w._maybe_compact()
        (call,) = llm.calls
        # Cache-friendly: exactly the agent's own request, plus one message.
        assert call["messages"][:-1] == history
        assert call["tools"] == w.tools  # same JSON, same rendered prompt
        assert call["lane"] == "worker" and call["agent_id"] == w.id
        assert call["model_override"] == w._model_override()
        assert call["label"] == "W (compacting)"
        last = call["messages"][-1]
        assert last["role"] == "user" and last["content"].startswith(
            SELF_COMPACTION_MARKER
        )
        assert "Do not call any tools" in last["content"]
        # The new history: system, task, the summary, the recent band.
        assert w.messages[:2] == history[:2]
        summary = w.messages[2]["content"]
        assert (
            summary.startswith("[archived summary of ")
            and ", written by you]: I read" in summary
        )
        assert w.messages[3:] == history[-len(w.messages) + 3 :]
        assert not any(
            str(m.get("content")).startswith(SELF_COMPACTION_MARKER) for m in w.messages
        ), "the request itself is never stored"
        assert w.compaction_stats["count"] == 1
    finally:
        restore()
    print("[the_request_is_the_history_plus_one_message] OK")


async def test_the_call_is_counted_and_announced() -> None:
    llm = RecordingLLM({"content": "Summary.", "reasoning": "What matters?"})
    restore = _install(llm)
    queue = BUS.subscribe()
    try:
        w = _worker()
        with _SmallWindow():
            await w._maybe_compact()
        events = []
        while not queue.empty():
            ev = queue.get_nowait()
            if ev.agent_id == w.id and ev.kind != "spawn":
                events.append((ev.kind, ev.data))
        kinds = [k for k, _ in events]
        assert kinds == ["compaction_start", "llm_call", "compaction_end"], kinds
        assert events[0][1]["mode"] == "self"
        assert (
            events[1][1]["purpose"] == "compaction"
            and events[1][1]["prompt_tokens"] == 50
        )
        assert events[2][1]["by"] == "self" and events[2][1]["success"] is True
        assert (w.prompt_tokens, w.completion_tokens) == (50, 7)
    finally:
        BUS.unsubscribe(queue)
        restore()
    print("[the_call_is_counted_and_announced] OK")


async def test_a_tool_call_instead_of_a_summary_is_asked_again() -> None:
    tool_call = {
        "tool_calls": [{"id": "x", "name": "read_file", "arguments": "{}"}],
        "content": "",
    }
    llm = RecordingLLM(tool_call, {"content": "The summary."})
    restore = _install(llm)
    saved_archivist = archivist_module.LLM
    archivist_module.LLM = RecordingLLM()  # the first part must not reach it
    try:
        w = _worker()
        history = copy.deepcopy(w.messages)
        with _SmallWindow():
            assert await w._maybe_compact()
        _first, second = llm.calls
        assert second["messages"][:-1] == history, (
            "the retry keeps the cached prefix too"
        )
        assert "called a tool or was empty" in second["messages"][-1]["content"]
        assert "The summary." in w.messages[2]["content"]
        # Twice no summary: the Archivist writes it, rather than the agent
        # being asked again (twice) on every later turn.
        llm.replies = [tool_call, {"content": ""}]
        archivist_llm = RecordingLLM({"content": "The Archivist's summary."})
        archivist_module.LLM = archivist_llm
        w2 = _worker()
        with _SmallWindow():
            assert await w2._maybe_compact()
        assert len(archivist_llm.calls) == 1
        assert (
            "written by the Archivist]: The Archivist's summary."
            in w2.messages[2]["content"]
        )
        assert w2.compaction_stats["count"] == 1 and w2.compaction_stats["failed"] == 0
    finally:
        archivist_module.LLM = saved_archivist
        restore()
    print("[a_tool_call_instead_of_a_summary_is_asked_again] OK")


async def test_an_overflow_falls_back_to_the_archivist() -> None:
    agent_llm = RecordingLLM(ContextOverflow())
    archivist_llm = RecordingLLM({"content": "The Archivist's summary."})
    restore = _install(agent_llm)
    saved = archivist_module.LLM
    archivist_module.LLM = archivist_llm
    queue = BUS.subscribe()
    try:
        w = _worker()
        with _SmallWindow():
            assert await w._maybe_compact()
        assert len(agent_llm.calls) == 1 and len(archivist_llm.calls) == 1
        call = archivist_llm.calls[0]
        assert call["messages"][0]["content"] == ARCHIVIST_SYSTEM_PROMPT
        assert call["lane"] == "system" and call["tools"] is None
        assert (
            "written by the Archivist]: The Archivist's summary."
            in w.messages[2]["content"]
        )
        ends = [e.data for e in _drain(queue) if e.kind == "compaction_end"]
        assert ends[-1]["by"] == "archivist" and ends[-1]["success"]
    finally:
        BUS.unsubscribe(queue)
        archivist_module.LLM = saved
        restore()
    print("[an_overflow_falls_back_to_the_archivist] OK")


async def test_forced_compaction_uses_the_archivist() -> None:
    """After the server said the context is too big, the agent's own
    request can't fit: the Archivist summarises."""
    agent_llm = RecordingLLM()
    archivist_llm = RecordingLLM({"content": "Earlier work."})
    restore = _install(agent_llm)
    saved = archivist_module.LLM
    archivist_module.LLM = archivist_llm
    try:
        w = _worker()
        assert await w._maybe_compact(force=True)
        assert agent_llm.calls == [] and len(archivist_llm.calls) == 1
    finally:
        archivist_module.LLM = saved
        restore()
    print("[forced_compaction_uses_the_archivist] OK")


async def test_the_fact_sheet() -> None:
    llm = RecordingLLM({"content": "My summary."})
    restore = _install(llm)
    try:
        w = _worker()
        boss = Agent(
            name="Boss", role_type="manager", system_prompt="You are Boss, a manager"
        )
        kid = Agent(
            name="Kid", role_type="worker", system_prompt="k", parent=boss, depth=1
        )
        done_kid = Agent(
            name="Done", role_type="worker", system_prompt="d", parent=boss, depth=1
        )
        boss.children += [kid, done_kid]
        kid.status, done_kid.status = "working", "done"
        boss.messages = copy.deepcopy(w.messages)
        boss.task_assignments["task-run"] = asyncio.ensure_future(asyncio.sleep(3600))
        boss.task_targets["task-run"] = kid.id
        finished: asyncio.Future[RunResult] = asyncio.get_running_loop().create_future()
        finished.set_result(RunResult(kind="done", report="ok"))
        boss.task_assignments["task-fin"] = finished  # type: ignore[assignment]
        boss.task_targets["task-fin"] = done_kid.id
        boss.files_touched = {"docs/a.md": "workspace", "draft.txt": "scratch"}
        # A later instruction that falls in the summarised band is pinned.
        boss.messages.insert(5, {"role": "user", "content": "Use tabs."})
        with _SmallWindow():
            assert await boss._maybe_compact()
        text = boss.messages[2]["content"]
        summary, rest = text.split(FACTS_MARKER, 1)
        facts, pinned = rest.split(PINNED_INSTRUCTION_MARKER, 1)
        assert "My summary." in summary and pinned == "Use tabs."
        assert f"task-run -> Kid (id {kid.id})" in facts
        assert (
            f"Finished, results not read yet -- `await_results` them: task-fin -> Done (id {done_kid.id})"
            in facts
        )
        assert f"Kid (worker, id {kid.id}): working" in facts
        assert "Files you wrote (workspace): docs/a.md" in facts
        assert "Files you wrote (scratch): draft.txt" in facts
        # The next compaction still finds the pinned instruction.
        assert _latest_instruction([boss.messages[2]]) == "Use tabs."
        boss.task_assignments["task-run"].cancel()
    finally:
        restore()
    print("[the_fact_sheet] OK")


async def test_files_written_are_recorded() -> None:
    restore = _install(RecordingLLM())
    try:
        w = _worker(0)
        w._note_file_written(
            "write_workspace", {"path": "./src//game.py"}, "wrote (created) 9 chars"
        )
        w._note_file_written(
            "edit_workspace", {"path": "README.md"}, "ERROR: old_text not found"
        )
        w._note_file_written(
            "copy_to_workspace", {"workspace_path": "img.png"}, "copied 3 bytes"
        )
        w._note_file_written("write_file", {"path": "scratch.txt"}, "[tool_error] boom")
        w._note_file_written("read_workspace", {"path": "x.md"}, "content")
        assert w.files_touched == {"src/game.py": "workspace", "img.png": "workspace"}
        saved = json.loads(json.dumps({w.id: w.to_dict()}))
        Agent.bulk_load(saved)
        assert current_org().agents[w.id].files_touched == w.files_touched
    finally:
        restore()
    print("[files_written_are_recorded] OK")


def test_reasoning_goes_back_with_the_turn() -> None:
    w = Agent.__new__(Agent)
    msg = Agent._build_assistant_message(
        w, "Done.", [], reasoning="Think.", reasoning_key="reasoning"
    )
    assert msg == {"role": "assistant", "content": "Done.", "reasoning": "Think."}
    msg = Agent._build_assistant_message(w, "Done.", [], reasoning="Think.")
    assert msg["reasoning_content"] == "Think."
    saved = CONFIG.resend_reasoning
    object.__setattr__(CONFIG, "resend_reasoning", False)
    try:
        assert "reasoning_content" not in Agent._build_assistant_message(
            w, "Done.", [], reasoning="Think."
        )
    finally:
        object.__setattr__(CONFIG, "resend_reasoning", saved)
    # Counted towards the context.
    plain = count_tokens([{"role": "assistant", "content": "Done."}])
    assert (
        count_tokens(
            [{"role": "assistant", "content": "Done.", "reasoning_content": "x" * 300}]
        )
        > plain + 50
    )
    # The client says which field the server used.
    acc = _StreamAccumulator(lambda _d: None)
    for piece in ("Hm", "m."):
        delta = SimpleNamespace(content=None, reasoning=piece, tool_calls=None)
        acc.feed(
            SimpleNamespace(
                usage=None,
                choices=[SimpleNamespace(index=0, delta=delta, finish_reason=None)],
            )
        )
    result = acc.result()
    assert result["reasoning"] == "Hmm." and result["reasoning_key"] == "reasoning"
    print("[reasoning_goes_back_with_the_turn] OK")


async def test_a_run_keeps_its_reasoning() -> None:
    llm = RecordingLLM(
        {
            "content": "Done.",
            "reasoning": "Nothing left to do.",
            "reasoning_key": "reasoning_content",
            "tool_calls": [
                {"id": "c", "name": "complete", "arguments": '{"report": "ok"}'}
            ],
        }
    )
    restore = _install(llm)
    try:
        w = _worker(0)
        await w.run("Finish up.")
        assistant = next(m for m in w.messages if m["role"] == "assistant")
        assert assistant["reasoning_content"] == "Nothing left to do."
    finally:
        restore()
    print("[a_run_keeps_its_reasoning] OK")


async def test_the_note_after_a_pause_isnt_the_instruction() -> None:
    """An agent resumed after a pause and a restart is told "Continue": the
    next compaction kept that word for word as its latest instruction, and
    dropped the follow-up it was working on -- one an earlier compaction had
    kept too."""
    follow_up = "USER FOLLOW-UP: port it to Rust, and keep the Python tests."
    tool_diff = "Your tools changed since: + workspace_diff"

    async def itself(_messages: list[dict[str, Any]]) -> dict[str, Any]:
        return {"content": "(summary)", "tool_calls": []}

    async def compacted(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return await archivist_module.compact_messages(
            "W", messages, 3, in_context=itself
        )

    for note in (RESUMED_NOTE, f"{RESUMED_NOTE}\n\n{tool_diff}"):
        resumed = {"role": "user", "content": note}
        steps = _worker(6).messages
        asked = [*steps, {"role": "user", "content": follow_up}, *steps[2:]]
        once = await compacted([*asked, resumed, *steps[2:]])
        assert once[2]["content"].endswith(PINNED_INSTRUCTION_MARKER + follow_up), once[
            2
        ]
        again = await compacted([*once, resumed, *steps[2:]])
        assert again[2]["content"].endswith(PINNED_INSTRUCTION_MARKER + follow_up)
    print("[the_note_after_a_pause_isnt_the_instruction] OK")


def _drain(queue: asyncio.Queue) -> list[Any]:
    out = []
    while not queue.empty():
        out.append(queue.get_nowait())
    return out


async def _async_tests() -> None:
    await test_the_request_is_the_history_plus_one_message()
    await test_the_call_is_counted_and_announced()
    await test_a_tool_call_instead_of_a_summary_is_asked_again()
    await test_an_overflow_falls_back_to_the_archivist()
    await test_forced_compaction_uses_the_archivist()
    await test_the_fact_sheet()
    await test_files_written_are_recorded()
    await test_a_run_keeps_its_reasoning()
    await test_the_note_after_a_pause_isnt_the_instruction()


def main() -> int:
    asyncio.run(_async_tests())
    test_reasoning_goes_back_with_the_turn()
    print("\nAll self-compaction tests passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
