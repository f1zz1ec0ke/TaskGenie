"""Append every bus event to a session's events.jsonl as an audit log.

Runs as a background asyncio task; one JSON object per line. Used both for
post-hoc debugging and as the source for the deterministic stats panel
shown after a run completes.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
from collections.abc import Iterator
from dataclasses import asdict
from pathlib import Path
from typing import Any

from taskgenie.events import BUS, Event

logger = logging.getLogger(__name__)

# Cap any individual string field in an event's `data` payload to keep the
# log line size bounded. Large tool outputs are already dump-routed to
# scratch by `dump_large_tool_result`, but `tool_call.args` (the original
# arguments -- a DICT) and very long narrations would otherwise blow the
# file size up to MBs per session, especially now that max_turns_per_agent
# defaults to 1000. Round-three confirmed the previous shallow truncator
# missed the largest realistic offender (write_workspace's content arg
# nested inside the args dict).
_MAX_EVENT_FIELD_CHARS = 16 * 1024
# The CEO's report is the deliverable, and replays (and a resumed session's
# web view) show it from this log: keep it whole, within reason. One per
# turn, so it can't blow the file up the way tool arguments can.
_MAX_REPORT_FIELD_CHARS = 1024 * 1024
# The bulk of a long run's log: reasoning, tool arguments (a file's whole
# content) and tool results, logged for every call of hundreds of agents.
# What reads the log needs only the start of them (the view shows a few
# hundred characters; the full text is in the agent's history), so they're
# cut short -- a long run's log is GBs otherwise.
_BULK_FIELD_CHARS = 2000
# What a cut field ends with (a replay can tell it was cut).
TRUNCATED_MARK = "…[truncated for log;"
_FIELD_LIMITS = {
    "report": _MAX_REPORT_FIELD_CHARS,
    # What the CEO and the user say in the chat: a resumed session's chat
    # is rebuilt from here (an 18,000-character answer came back cut).
    "chat": _MAX_REPORT_FIELD_CHARS,
    "user_message": _MAX_REPORT_FIELD_CHARS,
    "llm_call": _BULK_FIELD_CHARS,
    "tool_call": _BULK_FIELD_CHARS,
    "tool_result": _BULK_FIELD_CHARS,
}


def _truncate_for_log(
    data: dict[str, Any], limit: int = _MAX_EVENT_FIELD_CHARS
) -> dict[str, Any]:
    """Recursively cap every string leaf in `data`. Walks dicts and lists
    so nested content (notably `tool_call.args.content`) is truncated."""

    def trunc(v: Any) -> Any:
        if isinstance(v, str):
            if len(v) > limit:
                return v[:limit] + f"{TRUNCATED_MARK} original {len(v)} chars]"
            return v
        if isinstance(v, dict):
            return {k: trunc(x) for k, x in v.items()}
        if isinstance(v, (list, tuple)):
            return [trunc(x) for x in v]
        if isinstance(v, (bytes, bytearray)):
            if len(v) > limit:
                return (
                    repr(bytes(v[:limit]))
                    + f"…[truncated for log; original {len(v)} bytes]"
                )
            return repr(bytes(v))
        return v

    return {k: trunc(v) for k, v in data.items()}


def _ends_mid_row(path: Path) -> bool:
    """Whether the log ends partway through a row (no final newline)."""
    try:
        with path.open("rb") as f:
            if f.seek(0, os.SEEK_END) == 0:
                return False
            f.seek(-1, os.SEEK_END)
            return f.read(1) != b"\n"
    except OSError:
        return False


class JSONLEventLogger:
    def __init__(self, path: Path, session_id: str | None = None) -> None:
        self.path = path
        # Only this session's events are written (others -- e.g. stragglers
        # from a previous session in a long-running server -- are skipped).
        self.session_id = session_id
        self._task: asyncio.Task[None] | None = None
        self._queue: asyncio.Queue[Event] | None = None
        self._stop: asyncio.Event = asyncio.Event()

    def start(self) -> None:
        if self._task is not None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._queue = BUS.subscribe()
        self._task = asyncio.create_task(self._run(), name="event-logger")

    async def drain(self, timeout: float = 1.0) -> None:
        """Wait for any queued events to be flushed to disk.

        Uses `Queue.join()` (paired with `task_done()` in the writer) so we
        actually block until every published-but-not-yet-flushed event has
        been processed. The old poll-loop on `queue.empty()` was racy:
        the writer could be mid-`f.write`/`f.flush` when we sampled empty
        and decided we were done.
        """
        if self._queue is None:
            return
        try:
            await asyncio.wait_for(self._queue.join(), timeout=timeout)
        except TimeoutError:
            pass

    async def stop(self) -> None:
        if self._task is None:
            return
        self._stop.set()
        try:
            await asyncio.wait_for(self._task, timeout=2.0)
        except TimeoutError:
            self._task.cancel()
        except Exception:  # the log died (couldn't open it): the session's end goes on
            logger.warning("the event log of %s failed", self.path, exc_info=True)
        finally:
            # Always: a subscription left behind fills up and drops events.
            if self._queue is not None:
                BUS.unsubscribe(self._queue)
            self._task = None
            self._queue = None

    async def _run(self) -> None:
        assert self._queue is not None
        # Open in append mode so resumes extend rather than replace.
        ends_mid_row = _ends_mid_row(self.path)
        with self.path.open("a", encoding="utf-8", newline="\n") as f:
            if ends_mid_row:
                # A row a crash cut off: the next one starts on its own line
                # (glued on, the first event of this run was lost with it).
                f.write("\n")
            while not (self._stop.is_set() and self._queue.empty()):
                try:
                    first = await asyncio.wait_for(self._queue.get(), timeout=0.25)
                except TimeoutError:
                    continue
                # Everything queued meanwhile goes in the same write: with
                # hundreds of agents, one write and flush per event adds up.
                batch = [first]
                while len(batch) < _BATCH_EVENTS:
                    try:
                        batch.append(self._queue.get_nowait())
                    except asyncio.QueueEmpty:
                        break
                try:
                    text = "".join(self._row(event) for event in batch)
                    if text:
                        f.write(text)
                        f.flush()
                except OSError:
                    # A full disk, say: these rows are lost, the log goes on
                    # (dying here, it took the session's cleanup with it).
                    logger.warning("could not write to %s", self.path, exc_info=True)
                finally:
                    # Always mark done so `drain()` via Queue.join() can
                    # progress even if a write failed. Otherwise one bad
                    # event would deadlock drain for the rest of the session.
                    for _ in batch:
                        self._queue.task_done()

    def _row(self, event: Event) -> str:
        """One event's log line ("" if it isn't this session's, or can't be
        written)."""
        # Only this session's events. An untagged one (emitted outside any
        # session's task) belongs to no session: with several running it
        # would land in every log.
        if self.session_id is not None and event.session_id != self.session_id:
            return ""
        try:
            row = asdict(event)
            if isinstance(row.get("data"), dict):
                row["data"] = _truncate_for_log(
                    row["data"],
                    _FIELD_LIMITS.get(event.kind, _MAX_EVENT_FIELD_CHARS),
                )
            return json.dumps(row, default=str) + "\n"
        except Exception:
            logger.warning("couldn't log a %s event", event.kind, exc_info=True)
            return ""


# Most events written in one go.
_BATCH_EVENTS = 1000


def read_events(path: Path) -> list[dict]:
    """Read every event from a session log. Tolerates partial last lines.

    Holds them all in memory: for anything that can grow (a long session's
    log runs to hundreds of MB) use `iter_events` instead.
    """
    return [row for _end, row in iter_events(path)]


def parse_row(raw_line: bytes) -> dict | None:
    """One log line as an event, or None (blank, cut off, or not an event).
    A row cut off mid-write can never parse: rows are JSON objects."""
    line = raw_line.strip()
    if not line:
        return None
    try:
        row = json.loads(line)
    except (json.JSONDecodeError, UnicodeDecodeError):
        return None
    return row if isinstance(row, dict) else None


def iter_events(
    path: Path, start: int = 0, limit: int | None = None
) -> Iterator[tuple[int, dict]]:
    """Stream (end offset, event) pairs from byte offset `start`, at most
    `limit` of them. Only complete rows are read: a last line the logger is
    still writing (no newline, not a whole JSON object yet) ends the
    stream, and the offsets returned never point into it -- resuming from
    the last one picks it up once it's complete. Other undecodable lines
    are skipped."""
    if not path.exists():
        return
    count = 0
    with path.open("rb") as f:
        f.seek(start)
        offset = start
        for raw_line in f:
            row = parse_row(raw_line)
            if not raw_line.endswith(b"\n") and row is None:
                return  # still being written
            offset += len(raw_line)
            if row is None:
                continue
            yield offset, row
            count += 1
            if limit is not None and count >= limit:
                return
