"""Tool results and the context window: what a turn's results may add to the
history, reading a dumped one back, and an agent whose latest results alone
don't fit any more.

Run: python -m tests.test_context_budget
"""

from __future__ import annotations

import asyncio
import json
import re
import sys
import tempfile
from pathlib import Path
from typing import Any

from taskgenie import agent as agent_module
from taskgenie import archivist as archivist_module
from taskgenie.agent import Agent
from taskgenie.config import CONFIG
from taskgenie.context import (
    INLINE_BYTES,
    count_tokens,
    count_tool_tokens,
    dump_large_tool_result,
    dumped_part_bytes,
    tool_output_limit_bytes,
)
from taskgenie.org import current_org
from taskgenie.prompts import worker_prompt
from tests.fakes import ScriptLLM
from tests.helpers import dangling, install, make_team, restore_config, set_config, tc

WINDOW = 32768
PART = re.compile(r"'(tool-[^']+\.log)'")


class WindowLLM:
    """A model whose server refuses what doesn't fit its window (counted at
    four characters a token: kinder than TaskGenie's own estimate). Each turn
    calls what `play(turn, messages)` says."""

    def __init__(self, play: Any, window: int = WINDOW) -> None:
        self.play, self.window = play, window
        self.turn = 0
        self.refused = 0
        self.archivist = 0

    async def model_name(self) -> str:
        return "m"

    async def chat(self, messages: Any, tools: Any = None, **kwargs: Any) -> Any:
        used = (count_tokens(messages) + count_tool_tokens(tools)) * 3 // 4
        if used > self.window:
            self.refused += 1
            raise RuntimeError(
                f"the request exceeds the available context size ({used} > {self.window})"
            )
        usage = {"prompt_tokens": used, "completion_tokens": 5}
        label = str(kwargs.get("label"))
        if label.startswith("Archivist") or label.endswith("(compacting)"):
            self.archivist += label.startswith("Archivist")
            return {"content": "Read some files.", "tool_calls": [], "usage": usage}
        calls = self.play(self.turn, messages)
        self.turn += 1
        return {"content": "", "tool_calls": calls, "usage": usage}


def _worker() -> Agent:
    prompt = worker_prompt("W", "Boss", "Review.")
    return Agent(name="W", role_type="worker", system_prompt=prompt)


def _text(name: str, size: int) -> str:
    """`size` characters, every line its own, so that no part is another's."""
    lines = (f"{name} line {i:06d}\n" for i in range(size // 8))
    return "".join(lines)[:size]


def _call(call_id: str, path: str) -> dict[str, Any]:
    function = {"name": "read_file", "arguments": json.dumps({"path": path})}
    return {"id": call_id, "type": "function", "function": function}


async def test_a_batch_of_reads_fits_the_window() -> None:
    """Six files, each under the limit for one result, read in one turn were
    half as much again as the window: refused, nothing to compact (they were
    all in the recent messages, kept whole), and the agent was stuck for good.
    What doesn't fit goes to scratch, and all of it can be read back."""
    files = {f"f{i}.txt": _text(f"f{i}", 23_000) for i in range(6)}
    seen: dict[str, str] = {}
    todo: list[str] = []

    def play(turn: int, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if turn == 0:
            return [tc(f"r{i}", "read_file", path=p) for i, p in enumerate(files)]
        # What the last turn's calls came back with: text, or where it is now.
        for m in messages:
            call_id = str(m.get("tool_call_id") or "")
            if m.get("role") != "tool" or call_id in seen:
                continue
            seen[call_id] = m["content"]
            if m["content"].startswith("[tool output dumped"):
                assert call_id.startswith("r"), ("dumped again", m["content"][:200])
                todo.extend(PART.findall(m["content"]))
        if todo:
            return [tc(f"p-{todo[0]}", "read_file", path=todo.pop(0))]
        return [tc("end", "complete", report="read them all")]

    saved = set_config(ctx_window_tokens=WINDOW)
    llm = WindowLLM(play)
    restore = install(llm)
    archivist_module.LLM, saved_llm = llm, archivist_module.LLM  # type: ignore[assignment]
    try:
        w = _worker()
        for path, text in files.items():
            Path(w.scratch_dir, path).write_text(text, encoding="utf-8")
        result = await w.run("Review f0 to f5.")
        assert result.kind == "done", (result.kind, result.error)
        assert llm.refused == 0, llm.refused
        assert not dangling(w.messages)
        inline = [k for k, v in seen.items() if k[0] == "r" and " line " in v]
        assert 1 <= len(inline) < 6, inline
        read_back = "".join(seen.values())
        for text in files.values():
            lines = set(text.splitlines()[:-1])
            missing = lines - set(read_back.splitlines())
            # (A line a part ends in the middle of is in two pieces.)
            assert len(missing) <= 4, (len(missing), sorted(missing)[:5])
    finally:
        archivist_module.LLM = saved_llm
        restore()
        restore_config(saved)
    print("[a_batch_of_reads_fits_the_window] OK")


def test_a_part_always_fits_when_its_read_back() -> None:
    """Below the mark an agent compacts at, there's room for one part, however
    small the window: else reading it dumped it again, forever."""
    for window in (8000, 16_384, WINDOW, 128_000, 1_000_000):
        saved = set_config(ctx_window_tokens=window)
        try:
            part = dumped_part_bytes()
            assert part <= tool_output_limit_bytes(), window
            at_mark = int(window * CONFIG.compact_at_pct)
            assert at_mark + part // 3 <= window * 0.96, (window, part)
        finally:
            restore_config(saved)
    print("[a_part_always_fits_when_its_read_back] OK")


async def test_a_part_fits_just_under_the_compaction_mark() -> None:
    """A big result dumped while the window was nearly empty, and read back
    when the history is nearly at the mark: its parts were too big by then,
    so each was dumped again, until enough turns of that had passed the mark."""
    saved = set_config(ctx_window_tokens=WINDOW)
    restore = install(WindowLLM(lambda *_a: []))
    try:
        w = _worker()
        mark = int(WINDOW * CONFIG.compact_at_pct)
        w.messages.append({"role": "user", "content": "Go."})
        w.messages.append({"role": "assistant", "content": ""})
        await w._store_tool_result("a", "read_file", {}, _text("a", 100_000), 1)
        parts = PART.findall(w.messages[-1]["content"])
        assert len(parts) > 1, w.messages[-1]["content"][:200]
        left = mark - count_tokens(w.messages) - count_tool_tokens(w.tools)
        w.messages.append({"role": "assistant", "content": "z" * (left - 100) * 3})
        part = Path(w.scratch_dir, parts[0]).read_text(encoding="utf-8")
        await w._store_tool_result("b", "read_file", {}, part, 2)
        assert w.messages[-1]["content"] == part, w.messages[-1]["content"][:200]
    finally:
        restore()
        restore_config(saved)
    print("[a_part_fits_just_under_the_compaction_mark] OK")


def test_a_small_or_zero_dump_limit_doesnt_loop() -> None:
    """At 0, "ok" went to a file, and so did every part of it read back; at
    600 so did the parts (1,024 characters) of anything over it."""
    import tempfile

    for value, expected in ((0, 24_576), (600, INLINE_BYTES), (10_000, 10_000)):
        saved = set_config(ctx_window_tokens=WINDOW, dump_tool_output_above_bytes=value)
        try:
            limit = tool_output_limit_bytes()
            assert limit == expected, (value, limit)
            scratch = tempfile.mkdtemp()
            assert dump_large_tool_result("ok", scratch, 1, "c", "t", limit)[1] is None
            _, paths = dump_large_tool_result(
                "x" * 60_000,
                scratch,
                1,
                "c",
                "t",
                limit,
                part_bytes=dumped_part_bytes(),
            )
            assert paths and all(Path(p).stat().st_size <= limit for p in paths)
        finally:
            restore_config(saved)
    print("[a_small_or_zero_dump_limit_doesnt_loop] OK")


def _stuck(turns: int) -> Agent:
    """An agent whose last turn read six files, as before results had a
    budget: they alone are over the window. `turns` quiet ones before it."""
    w = _worker()
    w.messages.append({"role": "user", "content": "Review f0 to f5."})
    for i in range(turns):
        call = _call(f"q{i}", "x")
        w.messages.append({"role": "assistant", "content": "", "tool_calls": [call]})
        w.messages.append({"role": "tool", "tool_call_id": f"q{i}", "content": "ok"})
    calls = [_call(f"r{i}", f"f{i}.txt") for i in range(6)]
    w.messages.append({"role": "assistant", "content": "", "tool_calls": calls})
    for i in range(6):
        text = _text(f"f{i}", 24_000)
        w.messages.append({"role": "tool", "tool_call_id": f"r{i}", "content": text})
    return w


async def test_an_agent_already_stuck_recovers() -> None:
    """A history saved like that recovers when its agent runs again: the
    biggest results go to scratch, in its first turn too (nothing to
    summarise, as many messages as before), and also when no summary is to be
    had."""
    for turns, archivist_down in ((0, False), (6, False), (6, True)):

        def play(_turn: int, _messages: Any) -> list[dict[str, Any]]:
            return [tc("end", "complete", report="done")]

        saved = set_config(ctx_window_tokens=WINDOW)
        llm = WindowLLM(play)
        restore = install(llm)
        saved_llm = archivist_module.LLM
        archivist_module.LLM = llm  # type: ignore[assignment]
        if archivist_down:

            class _Down:
                async def chat(self, **_kwargs: Any) -> Any:
                    raise RuntimeError("the model server didn't answer")

            archivist_module.LLM = _Down()  # type: ignore[assignment]
        try:
            w = _stuck(turns)
            before = list(w.messages)
            texts = {str(m["content"]) for m in before if m["role"] == "tool"}
            result = await w.run("Never mind the files: say hi.")
            case = (turns, archivist_down)
            assert result.kind == "done", (case, result.kind, result.error)
            assert w.compaction_stats["count"] >= 1, (case, w.compaction_stats)
            assert not dangling(w.messages), case
            assert bool(llm.archivist) == (turns > 0 and not archivist_down), case
            # Only what had to: the rest of the last turn is as it was, what
            # went is in files, and no message was changed in place.
            replies = [m for m in w.messages if str(m.get("tool_call_id"))[0] == "r"]
            spilled = [m for m in replies if "tool output dumped" in m["content"]]
            assert len(replies) == 6 and 1 <= len(spilled) < 6, (case, len(spilled))
            assert all(m["content"] in texts for m in replies if m not in spilled)
            for m in spilled:
                parts = PART.findall(m["content"])
                whole = "".join(
                    Path(w.scratch_dir, p).read_text(encoding="utf-8") for p in parts
                )
                assert whole in texts, (case, parts)
            assert {str(m["content"]) for m in before if m["role"] == "tool"} == texts
        finally:
            archivist_module.LLM = saved_llm
            restore()
            restore_config(saved)
    print("[an_agent_already_stuck_recovers] OK")


async def test_a_compaction_that_frees_nothing_isnt_repeated() -> None:
    """Forced or not, a compaction whose result isn't smaller is skipped, and
    the floor moves up: the next turns don't ask for it again."""
    from taskgenie import agent as agent_module

    async def same(_name: str, messages: list[dict[str, Any]], **_kw: Any) -> Any:
        return [*messages[:-1], {**messages[-1]}]

    restore = install(WindowLLM(lambda *_a: []))
    real, agent_module.compact_messages = agent_module.compact_messages, same  # type: ignore[assignment]
    try:
        for force in (True, False):
            w = _stuck(6)
            saved = set_config(ctx_window_tokens=WINDOW)
            try:
                before = w.messages
                assert not await w._maybe_compact(force=force)
                assert w.messages is before
                assert w._compaction_floor == len(before), (force, w._compaction_floor)
                assert w.compaction_stats["skipped"] == 1, w.compaction_stats
            finally:
                restore_config(saved)
    finally:
        agent_module.compact_messages = real
        restore()
    print("[a_compaction_that_frees_nothing_isnt_repeated] OK")


# -- a tool's output that's too big goes to a file ----------------------------------


def test_dump_below_threshold_is_noop(tmp_path: Path) -> None:
    """Small result: returned unchanged, no file written."""
    content, path = dump_large_tool_result(
        "small output",
        scratch_dir=str(tmp_path),
        turn_idx=0,
        call_id="abc",
        tool_name="exec_code",
        threshold_bytes=4096,
    )
    assert content == "small output"
    assert path is None
    assert list(tmp_path.iterdir()) == []
    print("[dump_below_threshold_is_noop] OK")


def test_dump_above_threshold_writes_file(tmp_path: Path) -> None:
    """Large result: dumped to scratch (in one or more chunks), in-memory
    content becomes a pointer."""
    big = "X" * 8000
    # chunk_margin=0 so chunk_size == threshold (4096); avoids the degenerate
    # 1-byte-per-chunk case that the default 4096 margin produces when the
    # threshold is itself <= the margin.
    content, paths = dump_large_tool_result(
        big,
        scratch_dir=str(tmp_path),
        turn_idx=14,
        call_id="call_xyz",
        tool_name="exec_code",
        threshold_bytes=4096,
        chunk_margin=0,
    )
    assert paths is not None
    # The pointer mentions the tool and tells the agent to read_file.
    assert "tool output dumped" in content
    assert "exec_code" in content
    assert "read_file" in content
    # The on-disk chunks concatenate back to the full content verbatim.
    reconstructed = "".join(Path(p).read_text(encoding="utf-8") for p in paths)
    assert reconstructed == big
    # Each chunk filename is named in the pointer so the agent can fetch them.
    for p in paths:
        assert Path(p).name in content
    print("[dump_above_threshold_writes_file] OK")


def test_dump_sanitises_filename(tmp_path: Path) -> None:
    """call_id with weird chars must not poison the filename."""
    big = "Y" * 8000
    _, paths = dump_large_tool_result(
        big,
        scratch_dir=str(tmp_path),
        turn_idx=0,
        call_id="../escape; rm -rf /",
        tool_name="evil/tool/name",
        threshold_bytes=4096,
        chunk_margin=0,
    )
    assert paths is not None
    for path in paths:
        assert ".." not in Path(path).name
        assert "/" not in Path(path).name
        assert ";" not in Path(path).name
        # Every chunk still landed inside the scratch dir.
        assert tmp_path in Path(path).parents
    print("[dump_sanitises_filename] OK")


async def test_large_tool_result_dumped_to_scratch(tmp_path: Path) -> None:
    """End-to-end: a tool that returns a huge string lands in messages as a
    pointer, the full text is on disk in scratch, and no over-threshold
    blob remains inline."""
    current_org().agents.clear()
    current_org().scratch_root = str(tmp_path / "scratch")
    current_org().workspace_root = str(tmp_path / "workspace")
    worker = Agent(
        name="HeavyWorker",
        role_type="worker",
        system_prompt="...",
    )

    # Inject a fake tool that returns 8KB. Register it as a work-kind tool.
    from taskgenie.tools.registry import REGISTRY

    big_schema = {
        "type": "function",
        "function": {
            "name": "_fake_huge_tool",
            "description": "test only",
            "parameters": {"type": "object", "properties": {}},
        },
    }

    async def dispatcher(agent, args):
        return "Z" * 40000

    REGISTRY.register(big_schema, kind="work", version="1.0", dispatcher=dispatcher)
    # Drive the threshold below the 40KB fake output so this test stays
    # independent of CONFIG.dump_tool_output_above_bytes's default. Keep it
    # above the agent's default 4096 chunk_margin so chunks are a sane size
    # (threshold - margin) rather than collapsing to one byte each.
    original_dump_threshold = CONFIG.dump_tool_output_above_bytes
    object.__setattr__(CONFIG, "dump_tool_output_above_bytes", 8192)
    try:

        class _LLM:
            _n = 0

            async def model_name(self):
                return "mock"

            async def chat(self, messages, tools=None, **_kwargs):
                self._n += 1
                if self._n == 1:
                    return {
                        "content": "calling big tool",
                        "tool_calls": [tc("c1", "_fake_huge_tool")],
                    }
                return {
                    "content": "done",
                    "tool_calls": [tc("c2", "complete", report="ok")],
                }

        original_llm = agent_module.LLM
        agent_module.LLM = _LLM()
        try:
            result = await worker.run("do it")
        finally:
            agent_module.LLM = original_llm

        assert result.kind == "done", result
        # Find the tool message for c1.
        tool_msgs = [
            m
            for m in worker.messages
            if m.get("role") == "tool" and m.get("tool_call_id") == "c1"
        ]
        assert len(tool_msgs) == 1
        content = tool_msgs[0]["content"]
        # Must be the pointer, not the 8KB blob.
        assert len(content) < 1000, (
            f"in-memory tool content not dumped: {len(content)} bytes"
        )
        assert "tool output dumped" in content
        assert "read_file" in content
        # And the 40KB really is on disk in scratch, split across chunks
        # that concatenate (in filename order) back to the original.
        scratch_files = sorted(Path(worker.scratch_dir).glob("tool-*.log"))
        assert scratch_files, "no dumped log file in scratch"
        reconstructed = "".join(f.read_text(encoding="utf-8") for f in scratch_files)
        assert reconstructed == "Z" * 40000
    finally:
        REGISTRY.unregister("_fake_huge_tool")
        object.__setattr__(
            CONFIG, "dump_tool_output_above_bytes", original_dump_threshold
        )
    print("[large_tool_result_dumped_to_scratch] OK")


def test_dump_filename_unique_per_call_id(tmp_path: Path) -> None:
    """Two long call_ids that differ only beyond char 24 must produce
    distinct dump filenames (previously they'd collide and the second
    write would overwrite the first)."""
    long_a = "call_" + "x" * 30 + "_a"
    long_b = "call_" + "x" * 30 + "_b"
    content = "y" * 1024  # any string > threshold

    _, paths_a = dump_large_tool_result(
        content,
        str(tmp_path),
        turn_idx=0,
        call_id=long_a,
        tool_name="exec_code",
        threshold_bytes=100,
        chunk_margin=0,
    )
    _, paths_b = dump_large_tool_result(
        content,
        str(tmp_path),
        turn_idx=0,
        call_id=long_b,
        tool_name="exec_code",
        threshold_bytes=100,
        chunk_margin=0,
    )
    assert paths_a is not None and paths_b is not None
    # The two call_ids must produce DISJOINT filename sets -- if the call-id
    # hash collided, the second call would overwrite the first's chunks.
    names_a = {Path(p).name for p in paths_a}
    names_b = {Path(p).name for p in paths_b}
    assert names_a.isdisjoint(names_b), (names_a, names_b)
    # Every chunk from both calls coexists on disk (nothing clobbered).
    files = {p.name for p in tmp_path.iterdir()}
    assert files == names_a | names_b
    print("[dump_filename_unique_per_call_id] OK")


async def test_leads_can_read_their_saved_output() -> None:
    restore = install(ScriptLLM({}))
    try:
        ceo, mgr, _dev = make_team()
        for lead in (ceo, mgr):
            assert "read_file" in {t["function"]["name"] for t in lead.tools}
            Path(lead.scratch_dir, "tool-t1-await_results-x-1.log").write_text(
                "part one", encoding="utf-8"
            )
            out = await lead._execute_tool(
                "read_file", {"path": "tool-t1-await_results-x-1.log"}
            )
            assert out == "part one", out
    finally:
        restore()
    print("[leads_can_read_their_saved_output] OK")


def test_tool_output_limit_follows_the_window() -> None:
    saved = CONFIG.ctx_window_tokens
    try:
        for window, expected in (
            (8000, 8192),
            (64_000, 48_000),
            (1_000_000, CONFIG.dump_tool_output_above_bytes),
        ):
            object.__setattr__(CONFIG, "ctx_window_tokens", window)
            assert tool_output_limit_bytes() == min(
                expected, CONFIG.dump_tool_output_above_bytes
            ), window
    finally:
        object.__setattr__(CONFIG, "ctx_window_tokens", saved)
    print("[tool_output_limit_follows_the_window] OK")


async def _async_tests(root: Path) -> None:
    await test_a_batch_of_reads_fits_the_window()
    await test_a_part_fits_just_under_the_compaction_mark()
    await test_an_agent_already_stuck_recovers()
    await test_a_compaction_that_frees_nothing_isnt_repeated()
    await test_large_tool_result_dumped_to_scratch(root / "large-tool-result")
    await test_leads_can_read_their_saved_output()


def main() -> int:
    root = Path(tempfile.mkdtemp(prefix="tg-context-budget-"))
    for name in (
        "dump-below-threshold",
        "dump-above-threshold",
        "dump-sanitises-filename",
        "large-tool-result",
        "dump-filename-unique",
    ):
        (root / name).mkdir()
    asyncio.run(_async_tests(root))
    test_a_part_always_fits_when_its_read_back()
    test_a_small_or_zero_dump_limit_doesnt_loop()
    test_dump_below_threshold_is_noop(root / "dump-below-threshold")
    test_dump_above_threshold_writes_file(root / "dump-above-threshold")
    test_dump_sanitises_filename(root / "dump-sanitises-filename")
    test_dump_filename_unique_per_call_id(root / "dump-filename-unique")
    test_tool_output_limit_follows_the_window()
    print("All context-budget tests passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
