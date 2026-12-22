"""An agent given a new task on top of a long history compacts that first,
not in the middle of the new task; what a compaction replaces stays in files
the agent can read; and agents know what day it is and which tools they have.

Standalone: `python -m tests.test_between_tasks`. No real model is used.
"""

from __future__ import annotations

import asyncio
import copy
import json
import re
import sys
from pathlib import Path
from typing import Any

from taskgenie import agent as agent_module
from taskgenie import archivist
from taskgenie.agent import Agent
from taskgenie.archivist import (
    ARCHIVED_SUMMARY_PREFIX,
    PINNED_INSTRUCTION_MARKER,
    SELF_COMPACTION_MARKER,
    compact_messages,
)
from taskgenie.config import CONFIG
from taskgenie.prompts import (
    DATE_NOTE_PREFIX,
    TOOLS_NOTE_PREFIX,
    today,
    worker_prompt,
)
from taskgenie.tools import REGISTRY, work
from tests.helpers import install


class _setting:
    def __init__(self, **values: Any) -> None:
        self.values = values

    def __enter__(self) -> None:
        self.saved = {k: getattr(CONFIG, k) for k in self.values}
        for k, v in self.values.items():
            object.__setattr__(CONFIG, k, v)

    def __exit__(self, *_exc: object) -> None:
        for k, v in self.saved.items():
            object.__setattr__(CONFIG, k, v)


def _call(call_id: str, name: str, **args: Any) -> dict[str, Any]:
    return {"id": call_id, "name": name, "arguments": json.dumps(args)}


class _Reader:
    """Reads `reads` files of its scratch, one a turn, then completes. Asked
    for a summary, it writes one."""

    def __init__(self) -> None:
        self.reads = 0
        self.left = 0
        self.summary = "Read the parts; all fine."
        self.calls: list[list[dict[str, Any]]] = []

    def asked(self) -> list[list[dict[str, Any]]]:
        """The compaction requests."""
        return [c for c in self.calls if self._summary(c)]

    @staticmethod
    def _summary(messages: list[dict[str, Any]]) -> bool:
        return str(messages[-1].get("content")).startswith(SELF_COMPACTION_MARKER)

    async def model_name(self) -> str:
        return "reader"

    async def chat(self, messages: Any, tools: Any = None, **_kwargs: Any) -> Any:
        self.calls.append(copy.deepcopy(messages))
        usage = {"prompt_tokens": 10, "completion_tokens": 5}
        n = len(self.calls)
        if self._summary(messages):
            return {"content": self.summary, "usage": usage}
        if self.left:
            self.left -= 1
            call = _call(f"r{n}", "read_file", path=f"part-{self.left}.txt")
        else:
            self.left = self.reads
            call = _call(f"c{n}", "complete", report=f"report {n}: looked at them all")
        return {"content": "", "tool_calls": [call], "usage": usage}


def _worker(reads: int) -> tuple[Agent, _Reader]:
    w = Agent(
        name="W", role_type="worker", system_prompt=worker_prompt("W", "Lead", "Read.")
    )
    for i in range(reads):
        text = f"part {i} " + f"line of part {i}. " * 250
        (Path(w.scratch_dir) / f"part-{i}.txt").write_text(text)
    llm = _Reader()
    llm.reads = llm.left = reads
    return w, llm


async def test_a_new_task_compacts_the_ones_before_it() -> None:
    """A worker carried everything it had read for its finished tasks into the
    next, until the window filled up in the middle of it."""
    w, llm = _worker(6)
    restore = install(llm)
    try:
        # (Six reads of ~4,000 characters are ~8,000 tokens as counted.)
        with _setting(compact_between_tasks_tokens=5000):
            await w.run("Task one: read the parts.")
            assert not llm.asked(), "compacted with nothing finished before it"
            first = len(llm.calls)
            assert (await w.run("Task two: read them again.")).kind == "done"

            assert len(llm.asked()) == 1
            request = llm.calls[first]
            assert llm._summary(request), "its first call wasn't the summary"
            # The same conversation, the new task in it, plus the request.
            assert request[-2]["content"] == "Task two: read them again."
            ask = request[-1]["content"]
            assert "You have a new task (above)" in ask and "nearly full" not in ask

            begun = llm.calls[first + 1]
            assert [m["role"] for m in begun] == [
                *("system", "user", "user", "assistant", "tool", "user")
            ]
            assert begun[2]["content"].startswith(ARCHIVED_SUMMARY_PREFIX)
            assert PINNED_INSTRUCTION_MARKER not in begun[2]["content"]
            # Its last report and the new task, word for word.
            assert "looked at them all" in str(begun[3]["tool_calls"])
            assert begun[-1]["content"] == "Task two: read them again."
            assert w.compaction_stats["count"] == 1

            # A short one after it: what's before is short, or compacted.
            await w.run("Task three.")
            llm.reads = llm.left = 0
            asked = len(llm.asked())
            await w.run("Task four.")
            assert (asked, len(llm.asked())) == (2, 3)
            await w.run("Task five.")
            assert len(llm.asked()) == 3, "compacted again with nothing new"
    finally:
        restore()
    print("[a_new_task_compacts_the_ones_before_it] OK")


async def test_only_a_new_task_does() -> None:
    """Not the answer an agent was waiting for (it goes on with the same
    work), nor a message to answer; and 0 turns it off."""
    for limit, status, answering in (
        (5000, "blocked", False),
        (5000, "done", True),
        (0, "done", False),
    ):
        w, llm = _worker(6)
        restore = install(llm)
        try:
            with _setting(compact_between_tasks_tokens=limit):
                await w.run("Task one: read the parts.")
                w._set_status(status)
                await w.run("Use the second one.", answering=answering)
            assert not llm.asked(), (limit, status, answering)
        finally:
            restore()
    # Nor what a compaction left, however long: every task compacted it again.
    w, llm = _worker(6)
    llm.summary = "All fine. " * 1800
    restore = install(llm)
    try:
        with _setting(compact_between_tasks_tokens=5000):
            await w.run("Task one: read the parts.")
            llm.reads = 0
            await w.run("Task two: read them again.")
            assert len(llm.asked()) == 1
            llm.left = 0
            for task in ("Task three.", "Task four.", "Task five.", "Task six."):
                await w.run(task)
        assert len(llm.asked()) == 2, "(task two's reading; not the summary)"
    finally:
        restore()
    # A small window: a quarter of it is long.
    w, llm = _worker(6)
    restore = install(llm)
    try:
        with _setting(ctx_window_tokens=30_000):
            await w.run("Task one: read the parts.")
            assert not llm.asked()
            await w.run("Task two.")
        assert len(llm.asked()) == 1
    finally:
        restore()
    print("[only_a_new_task_does] OK")


async def test_whats_replaced_can_be_read_back() -> None:
    """The messages a compaction replaced were gone: an exact value the
    summary left out had to be worked out again."""
    w, llm = _worker(6)
    restore = install(llm)
    try:
        with _setting(compact_between_tasks_tokens=5000, ctx_window_tokens=30_000):
            await w.run("Task one: read the parts.")
            before = [str(m.get("content")) for m in w.messages[2:-2]]
            llm.reads = llm.left = 6
            await w.run("Task two: read them again.")
            sheet = str(w.messages[2]["content"])
            names = re.findall(
                r"^  - (history-01-\d+\.log): (.*)$", sheet, re.MULTILINE
            )
            assert len(names) >= 2, sheet
            assert "read_file part-5.txt" in names[0][1], names
            texts = [await work._read_file(w, {"path": name}) for name, _ in names]
            assert not any(t.startswith("ERROR") for t in texts), texts
            whole = "".join(texts)
            for text in before:
                assert text in whole, text[:80]
            assert '-> read_file {"path": "part-0.txt"}' in whole

            # The next one's are files of their own; the first's are named.
            await w.run("Task three.")
            sheet = str(w.messages[2]["content"])
            assert "history-02-1.log" in sheet and "history-01-..." in sheet, sheet
            assert (Path(w.scratch_dir) / names[0][0]).read_text() == texts[0]
    finally:
        restore()
    print("[whats_replaced_can_be_read_back] OK")


async def test_a_long_message_and_a_full_disk() -> None:
    """A message longer than a file goes on in the next; and a history that
    can't be saved doesn't stop the compaction."""

    async def itself(_messages: list[dict[str, Any]]) -> dict[str, Any]:
        return {"content": "(summary)", "tool_calls": []}

    long = "".join(f"[{i}]" for i in range(60_000))
    history = [
        {"role": "system", "content": "You."},
        {"role": "user", "content": "Task."},
        {"role": "assistant", "content": long},
        {"role": "assistant", "content": "short"},
        *({"role": "assistant", "content": str(i)} for i in range(3)),
    ]
    w, _llm = _worker(0)
    folder = Path(w.scratch_dir)
    with _setting(ctx_window_tokens=30_000):
        out = await compact_messages(
            "W", history, 3, in_context=itself, history_dir=str(folder), number=1
        )
        files = sorted(folder.glob("history-01-*.log"))
        assert len(files) > 12 and long in "".join(f.read_text() for f in files)
        sheet = str(out[2]["content"])
        assert files[0].name in sheet and f"through {files[-1].name}" in sheet
        # (The index stays short however long the history.)
        assert len(sheet) < 1500, len(sheet)

        def full(*_args: Any) -> str:
            raise OSError(28, "No space left on device")

        real, archivist._save_history = archivist._save_history, full
        try:
            out = await compact_messages(
                "W", history, 3, in_context=itself, facts="- F", history_dir="x"
            )
        finally:
            archivist._save_history = real
        assert "(summary)" in out[2]["content"] and "- F" in out[2]["content"]
    print("[a_long_message_and_a_full_disk] OK")


async def test_agents_know_the_day() -> None:
    """No agent knew the date: a model takes the year it was trained in for
    this one. It's in the system prompt, and said again when it changes."""
    w, llm = _worker(0)
    assert f"TODAY is {today()}." in w.system_prompt
    restore = install(llm)
    saved = agent_module.today
    try:
        await w.run("Task one.")
        assert DATE_NOTE_PREFIX not in str(w.messages)
        agent_module.today = lambda: "Friday, 1 January 2027"
        await w.run("Task two.")
        note = {"role": "user", "content": "[Today is Friday, 1 January 2027.]"}
        # After the task, whose own message stays as it was sent.
        i = w.messages.index(note)
        assert w.messages[i - 1] == {"role": "user", "content": "Task two."}
        await w.run("Task three.")
        assert w.messages.count(note) == 1, "told again the same day"
        # Not what it was asked to do, to a compaction.
        assert not archivist.is_instruction(note)
        # Saved with it; a session from before is told once.
        saved_as = w.to_dict()
        assert saved_as["told_date"] == "Friday, 1 January 2027"
    finally:
        agent_module.today = saved
        restore()
    print("[agents_know_the_day] OK")


async def test_agents_know_their_tools() -> None:
    """An idle agent whose tools changed is told at its next task: its own,
    once. A lead whose prompt is from before `deliverables` learns how to use
    it. One saved before agents kept this goes by the session's own record."""
    w, llm = _worker(0)
    restore = install(llm)
    try:
        await w.run("Task one.")
        assert TOOLS_NOTE_PREFIX not in str(w.messages)
        now = dict(w._told_tools or {})
        w._told_tools = {**now, "message": "as it was", "old_tool": "x"}
        del w._told_tools["exec_code"]
        await w.run("Task two.")
        notes = [
            (i, str(m["content"]))
            for i, m in enumerate(w.messages)
            if str(m.get("content")).startswith(TOOLS_NOTE_PREFIX)
        ]
        ((i, note),) = notes
        assert w.messages[i - 1] == {"role": "user", "content": "Task two."}
        assert (
            "New: `exec_code`." in note
            and "Gone (don't call them): `old_tool`." in (note)
        ), note
        assert "again): `message`." in note, note
        assert w.to_dict()["told_tools"] == now
        await w.run("Task three.")
        assert str(w.messages).count(TOOLS_NOTE_PREFIX) == 1, "told again"
    finally:
        restore()

    lead = Agent(name="Lead", role_type="manager", system_prompt="(an old one)")
    kinds: tuple[Any, ...] = ("management", "work", "ceo")
    saved = {kind: dict(REGISTRY.signature(kind)) for kind in kinds}
    lead._told_tools = None
    lead.knew_tools(saved)
    assert not lead.changed_on_load
    del saved["management"]["deliverables"], saved["work"]["exec_code"]
    lead._told_tools = None
    lead.knew_tools(saved)
    assert lead.changed_on_load, "not saved: it would never be told"
    lead._tell_tools()
    note = str(lead.messages[-1]["content"])
    assert "New: `deliverables`." in note and "in every `assign` from now on" in note
    assert "exec_code" not in note, "a worker's tool"
    print("[agents_know_their_tools] OK")


async def _async_tests() -> None:
    await test_a_new_task_compacts_the_ones_before_it()
    await test_only_a_new_task_does()
    await test_whats_replaced_can_be_read_back()
    await test_a_long_message_and_a_full_disk()
    await test_agents_know_the_day()
    await test_agents_know_their_tools()


def main() -> int:
    asyncio.run(_async_tests())
    print("\nAll between-tasks tests passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
