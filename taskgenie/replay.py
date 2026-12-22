"""Rebuilding a session's view from its event log, without reading it all.

`events.jsonl` grows for as long as a session runs (hundreds of MB for a
big, long one). Three things keep the web UI fast anyway:

  - `EventIndex`: the byte offset of every row, built once per log and then
    extended as the log grows (it's append-only). The replay scrubber needs
    the row count and a timestamp every so often; neither needs the rows.
  - View checkpoints (`view.json` next to the log): the `ViewModel` as of
    some row, plus that row's offset. Rebuilding the view -- to resume a
    session, or to replay it to its end -- loads the checkpoint and applies
    only the rows after it.
  - `update_checkpoint` brings the checkpoint up to the end of the log;
    the web hub calls it (in a thread) when a session ends and every so
    often while one runs.
  - Midpoints: views part way through a log, kept in memory (compressed,
    within a byte budget) as scans pass them (every 1/32 of the log).
    Scrubbing a replay starts from the nearest one before the position
    instead of row 0.

Views are stored as JSON lines (`view_lines`): never one huge json call,
which would hold the GIL -- every session's loop -- for hundreds of ms.

A checkpoint is only used when it matches the log (its offset falls on a
row boundary the index knows) and was written by this version of the view
model (`VIEW_STATE_VERSION`); otherwise the view is rebuilt from the start.
"""

from __future__ import annotations

import json
import logging
import secrets
import threading
import zlib
from array import array
from pathlib import Path
from typing import Any

from taskgenie.event_logger import iter_events, parse_row
from taskgenie.session import Session, _atomic_write_text, read_text_shared
from taskgenie.viewmodel import ViewModel

logger = logging.getLogger(__name__)

# Bump when the ViewModel's state or how events update it changes, so old
# checkpoints are ignored rather than misread
# (tests/test_view_state_version.py notices when it was forgotten).
VIEW_STATE_VERSION = 7


class EventIndex:
    """Row boundaries of one append-only event log."""

    def __init__(self, path: Path) -> None:
        self.path = path
        # starts[i] = byte offset where row i begins; `end` is where the
        # last complete row ends (and the next one will begin).
        self.starts = array("q")
        self.end = 0
        self._lock = threading.Lock()
        # Changes when the index starts over (the file was replaced):
        # midpoints of the old file mustn't be used for the new one.
        self.token = secrets.token_hex(6)

    def refresh(self) -> EventIndex:
        """Index rows appended since the last call (or start over if the
        file shrank: it was replaced)."""
        with self._lock:
            try:
                size = self.path.stat().st_size
            except FileNotFoundError:
                self.starts = array("q")
                self.end = 0
                self.token = secrets.token_hex(6)
                return self
            if size < self.end:
                self.starts = array("q")
                self.end = 0
                self.token = secrets.token_hex(6)
            if size == self.end:
                return self
            with self.path.open("rb") as f:
                f.seek(self.end)
                offset = self.end
                for raw_line in f:
                    # Rows exactly as iter_events yields them, so row
                    # numbers agree.
                    row = parse_row(raw_line)
                    if not raw_line.endswith(b"\n") and row is None:
                        break  # still being written
                    if row is not None:
                        self.starts.append(offset)
                    offset += len(raw_line)
                self.end = offset
            return self

    def __len__(self) -> int:
        return len(self.starts)

    def offset_of(self, row: int) -> int:
        """Byte offset where row `row` begins (`end` for one past the last)."""
        return self.starts[row] if row < len(self.starts) else self.end

    def rows_before(self, offset: int) -> int:
        """How many rows start before byte `offset`."""
        lo, hi = 0, len(self.starts)
        while lo < hi:
            mid = (lo + hi) // 2
            if self.starts[mid] < offset:
                lo = mid + 1
            else:
                hi = mid
        return lo

    def row_at(self, offset: int) -> int | None:
        """The row that begins at `offset` (len for `end`), or None if the
        offset isn't a row boundary."""
        if offset == self.end:
            return len(self.starts)
        lo, hi = 0, len(self.starts)
        while lo < hi:
            mid = (lo + hi) // 2
            if self.starts[mid] < offset:
                lo = mid + 1
            else:
                hi = mid
        if lo < len(self.starts) and self.starts[lo] == offset:
            return lo
        return None

    def marks(self, count: int = 400) -> list[dict[str, Any]]:
        """About `count` evenly spaced rows' index, timestamp and kind, for
        the replay scrubber. Reads only those rows."""
        total = len(self.starts)
        if not total:
            return []
        step = max(1, total // count)
        out: list[dict[str, Any]] = []
        with self.path.open("rb") as f:
            for i in range(0, total, step):
                f.seek(self.starts[i])
                try:
                    row = json.loads(f.readline())
                except (json.JSONDecodeError, UnicodeDecodeError):
                    continue
                out.append({"i": i, "ts": row.get("ts"), "kind": row.get("kind")})
        return out


_INDEXES: dict[str, EventIndex] = {}
_INDEXES_LOCK = threading.Lock()


def index_for(session: Session) -> EventIndex:
    """The (refreshed) index of a session's log, shared process-wide."""
    key = str(session.events_path)
    with _INDEXES_LOCK:
        idx = _INDEXES.get(key)
        if idx is None:
            idx = _INDEXES[key] = EventIndex(session.events_path)
            while len(_INDEXES) > 32:
                _INDEXES.pop(next(iter(_INDEXES)))
    return idx.refresh()


def _info(session: Session) -> dict[str, Any]:
    return {
        "session_id": session.session_id,
        "name": session.name,
        "task": session.data.task,
        "project_dir": str(session.project_dir),
        "started_at": session.data.started_at,
    }


def _load_checkpoint(
    session: Session, idx: EventIndex, stop: int
) -> tuple[ViewModel, int] | None:
    """(view, row it covers up to) from view.json, if usable for the view as
    of row `stop`."""
    try:
        first, _, rest = read_text_shared(session.view_path).partition("\n")
        header = json.loads(first)
    except FileNotFoundError:
        return None
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        logger.warning("unreadable view checkpoint %s", session.view_path)
        return None
    if not isinstance(header, dict) or header.get("version") != VIEW_STATE_VERSION:
        return None
    row = idx.row_at(int(header.get("offset", -1)))
    if row is None or row != header.get("rows"):
        return None  # doesn't line up with this log
    if row > stop:
        return None  # past it (decoding tens of MB only to say so was slow)
    try:
        vm = view_from_lines(rest.split("\n"))
    except Exception:
        logger.warning("bad view checkpoint %s", session.view_path, exc_info=True)
        return None
    return vm, row


# A view's state is stored as JSON lines: the session-wide fields, then one
# line per agent. A big view (hundreds of agents, their activity) is tens of
# MB; encoding or decoding it in one call holds the GIL -- and so every
# session's loop and the UI's -- for a few hundred ms. Line by line, other
# threads get their turn between lines.


def view_lines(vm: ViewModel) -> list[str]:
    state = vm.to_state()
    agents = state.pop("agents", {})
    lines = [json.dumps(state, default=str)]
    for aid, fields in agents.items():
        lines.append(json.dumps({"id": aid, "view": fields}, default=str))
    return lines


def view_from_lines(lines: list[str]) -> ViewModel:
    state: dict[str, Any] = {}
    agents: dict[str, Any] = {}
    for i, line in enumerate(lines):
        if not line.strip():
            continue
        item = json.loads(line)
        if i == 0:
            state = item
        else:
            agents[item["id"]] = item["view"]
    state["agents"] = agents
    return ViewModel.from_state(state)


def build_view(
    session: Session, until: int | None = None, *, end_offset: int | None = None
) -> tuple[ViewModel, int]:
    """The session's view as of row `until` -- or of the rows before byte
    `end_offset` -- by default the end of the log, and the row count it
    covers. Uses the checkpoint when it can."""
    idx = index_for(session)
    total = len(idx)
    if end_offset is not None:
        total = idx.rows_before(end_offset)
    stop = total if until is None else max(0, min(until, total))
    vm: ViewModel | None = None
    row = 0
    checkpoint = _load_checkpoint(session, idx, stop)
    if checkpoint is not None:
        vm, row = checkpoint
    key = (str(session.events_path), idx.token)
    nearest = _nearest_midpoint(key, stop)
    if nearest is not None and nearest[0] > row:
        text = zlib.decompress(nearest[1]).decode("utf-8")
        row, vm = nearest[0], view_from_lines(text.split("\n"))
    if vm is None:
        vm = ViewModel(session.session_id)
        row = 0
    vm.session_id = session.session_id
    vm.info = {**vm.info, **_info(session)}
    if stop > row:
        spacing = max(_MIDPOINT_MIN_SPACING, len(idx) // 32)
        for _end, event in iter_events(
            session.events_path, idx.offset_of(row), stop - row
        ):
            vm.apply_dict(event)
            row += 1
            if row % spacing == 0 and row < stop:
                _remember_midpoint(key, row, vm)
    vm.info["name"] = session.name  # (as it is now, not as the log had it)
    return vm, stop


# Midpoints: (log path, index token) -> {row: the view's state as of that row,
# compressed JSON lines}. Serialized, so each use gets its own copy to apply
# rows to; compressed (activity text shrinks ~5-10x) and kept under a byte
# budget for the whole process: a big session's view is tens of MB.
_MIDPOINTS: dict[tuple[str, str], dict[int, bytes]] = {}
_MIDPOINTS_LOCK = threading.Lock()
_MIDPOINT_MIN_SPACING = 2000
_MIDPOINTS_PER_LOG = 40
_MIDPOINT_LOGS = 4
_MIDPOINT_BUDGET_BYTES = 96 * 1024 * 1024


def _nearest_midpoint(key: tuple[str, str], stop: int) -> tuple[int, bytes] | None:
    with _MIDPOINTS_LOCK:
        points = _MIDPOINTS.get(key)
        if not points:
            return None
        best = max((r for r in points if r <= stop), default=None)
        return None if best is None else (best, points[best])


def _midpoint_bytes() -> int:
    return sum(len(b) for points in _MIDPOINTS.values() for b in points.values())


def _remember_midpoint(key: tuple[str, str], row: int, vm: ViewModel) -> None:
    with _MIDPOINTS_LOCK:
        if row in _MIDPOINTS.get(key, {}):
            return
    # (zlib lets go of the GIL while it compresses.)
    blob = zlib.compress("\n".join(view_lines(vm)).encode("utf-8"), 1)
    if len(blob) > _MIDPOINT_BUDGET_BYTES // 4:
        return  # one view this big would crowd out every other
    with _MIDPOINTS_LOCK:
        points = _MIDPOINTS.pop(key, {})
        _MIDPOINTS[key] = points  # most recently used last
        points[row] = blob
        while len(points) > _MIDPOINTS_PER_LOG:
            _drop_closest(points)
        while len(_MIDPOINTS) > _MIDPOINT_LOGS:
            _MIDPOINTS.pop(next(iter(_MIDPOINTS)))
        while _midpoint_bytes() > _MIDPOINT_BUDGET_BYTES:
            # Thin out the log holding the most; a log down to one
            # midpoint goes, least recently used first.
            heaviest = max(
                _MIDPOINTS, key=lambda k: sum(map(len, _MIDPOINTS[k].values()))
            )
            if len(_MIDPOINTS[heaviest]) > 1:
                _drop_closest(_MIDPOINTS[heaviest])
            else:
                _MIDPOINTS.pop(next(iter(_MIDPOINTS)))


def _drop_closest(points: dict[int, bytes]) -> None:
    """Keep midpoints spread out: drop one of the closest pair."""
    rows = sorted(points)
    if len(rows) < 2:
        points.clear()
        return
    _gap, drop = min((rows[i + 1] - rows[i], rows[i + 1]) for i in range(len(rows) - 1))
    del points[drop]


def update_checkpoint(session: Session) -> int:
    """Bring view.json up to the end of the log. Returns the rows covered.
    Safe to run in a thread while the session keeps logging."""
    idx = index_for(session)
    vm, rows = build_view(session)
    header = json.dumps(
        {"version": VIEW_STATE_VERSION, "rows": rows, "offset": idx.offset_of(rows)}
    )
    _atomic_write_text(session.view_path, "\n".join([header, *view_lines(vm)]))
    return rows
