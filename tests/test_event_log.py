"""The event log: what of an event is written to `events.jsonl` (bulky fields
cut, chat and reports whole), and a log that fails, falls behind or was cut
off.

Standalone: `python -m tests.test_event_log`. No model is used.
"""

from __future__ import annotations

import asyncio
import json
import sys
import tempfile
from pathlib import Path

from taskgenie.event_logger import (
    _FIELD_LIMITS,
    JSONLEventLogger,
    _truncate_for_log,
    read_events,
)
from taskgenie.events import BUS, Event

# -- what's written -----------------------------------------------------------------


def test_event_logger_truncates_large_string_fields() -> None:
    big = "x" * (20 * 1024)
    row = _truncate_for_log({"args": big, "tool": "write_workspace"})
    assert len(row["args"]) < len(big), "no truncation happened"
    assert "truncated" in row["args"]
    # Small fields untouched.
    assert row["tool"] == "write_workspace"
    print("[event_logger_truncates_large_string_fields] OK")


def test_truncate_for_log_recurses_into_nested_dicts() -> None:
    big = "x" * (32 * 1024)
    row = _truncate_for_log(
        {
            "tool": "write_workspace",
            "args": {"path": "game.py", "content": big},  # nested
        }
    )
    assert isinstance(row["args"], dict)
    assert len(row["args"]["content"]) < len(big), (
        "truncator didn't recurse into the args dict"
    )
    assert "truncated" in row["args"]["content"]
    # Untouched fields should pass through.
    assert row["args"]["path"] == "game.py"
    assert row["tool"] == "write_workspace"

    # Also recurse into lists.
    row = _truncate_for_log({"items": ["short", big, {"nested": big}]})
    assert len(row["items"][1]) < len(big)
    assert len(row["items"][2]["nested"]) < len(big)
    print("[truncate_for_log_recurses_into_nested_dicts] OK")


def test_the_log_keeps_only_the_start_of_bulky_fields() -> None:
    big = "x" * 50_000
    for kind in ("llm_call", "tool_call", "tool_result"):
        out = _truncate_for_log(
            {"text": big, "args": {"content": big}}, _FIELD_LIMITS[kind]
        )
        assert len(out["text"]) < 2200 and len(out["args"]["content"]) < 2200
    assert _FIELD_LIMITS["report"] >= 1024 * 1024
    print("[the_log_keeps_only_the_start_of_bulky_fields] OK")


def test_chat_is_kept_whole_in_the_log() -> None:
    from taskgenie.event_logger import _FIELD_LIMITS

    assert _FIELD_LIMITS["chat"] >= 20_000 and _FIELD_LIMITS["user_message"] >= 20_000
    print("[chat_is_kept_whole_in_the_log] OK")


async def test_reports_are_logged_whole(tmp_path: Path) -> None:
    """Finding 6: the 16 KB per-field cap cut long reports in the log that
    replays and resumed sessions show them from."""
    logger = JSONLEventLogger(tmp_path / "events.jsonl", session_id=None)
    logger.start()
    report = "r" * 40_000
    BUS.publish(Event("report", "session", "Session", data={"report": report}))
    BUS.publish(
        Event(
            "tool_call",
            "w",
            "W",
            data={"tool": "write_workspace", "args": {"content": "c" * 40_000}},
        )
    )
    await logger.drain()
    await logger.stop()
    rows = read_events(tmp_path / "events.jsonl")
    by_kind = {r["kind"]: r for r in rows}
    assert by_kind["report"]["data"]["report"] == report
    assert "truncated for log" in by_kind["tool_call"]["data"]["args"]["content"]
    print("[reports_are_logged_whole] OK")


# -- when something goes wrong ------------------------------------------------------


async def test_a_log_that_fails_isnt_the_end(tmp_path: Path) -> None:
    """The event log dying (it couldn't open, a full disk) took the
    session's cleanup with it: stop() raised, its subscription stayed."""
    before = len(BUS._subscribers)
    folder = tmp_path / "events.jsonl"
    folder.mkdir()  # can't be opened as a file
    logger_ = JSONLEventLogger(folder, session_id="s")
    logger_.start()
    await asyncio.sleep(0.1)
    await logger_.stop()  # doesn't raise
    assert len(BUS._subscribers) == before, "the subscription went"
    print("[a_log_that_fails_isnt_the_end] OK")


async def test_a_cut_off_log_row_doesnt_swallow_the_next(tmp_path: Path) -> None:
    from taskgenie.events import SESSION_ID, Event

    path = tmp_path / "events.jsonl"
    path.write_text(
        '{"kind": "spawn", "agent_id": "a"}\n{"kind": "llm_ca', encoding="utf-8"
    )
    logger_ = JSONLEventLogger(path, session_id="s")
    logger_.start()
    token = SESSION_ID.set("s")
    try:
        BUS.publish(Event("narrate", "a", "A", data={"text": "first of this run"}))
    finally:
        SESSION_ID.reset(token)
    await logger_.drain()
    await logger_.stop()
    rows = path.read_text(encoding="utf-8").splitlines()
    assert rows[1] == '{"kind": "llm_ca', rows
    assert json.loads(rows[2])["data"]["text"] == "first of this run"
    print("[a_cut_off_log_row_doesnt_swallow_the_next] OK")


async def test_a_dropped_event_doesnt_stall_the_log() -> None:
    from taskgenie.events import _BoundedSubscription

    sub = _BoundedSubscription(2, asyncio.get_running_loop())
    for i in range(5):
        sub.put(Event("narrate", "a", "A", data={"i": i}))
    while not sub.queue.empty():
        sub.queue.get_nowait()
        sub.queue.task_done()
    await asyncio.wait_for(sub.queue.join(), 1)  # waited its full timeout before
    print("[a_dropped_event_doesnt_stall_the_log] OK")


async def _async_tests(root: Path) -> None:
    await test_reports_are_logged_whole(root / "log")
    await test_a_log_that_fails_isnt_the_end(root / "a-log-that")
    await test_a_cut_off_log_row_doesnt_swallow_the_next(root / "cutrow")
    await test_a_dropped_event_doesnt_stall_the_log()


def main() -> int:
    root = Path(tempfile.mkdtemp(prefix="tg-event-log-"))
    for name in ("log", "a-log-that", "cutrow"):
        (root / name).mkdir()
    asyncio.run(_async_tests(root))
    test_event_logger_truncates_large_string_fields()
    test_truncate_for_log_recurses_into_nested_dicts()
    test_the_log_keeps_only_the_start_of_bulky_fields()
    test_chat_is_kept_whole_in_the_log()
    print("All event-log tests passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
