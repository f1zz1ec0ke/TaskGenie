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
  - Midpoints: views part way through a log, kept in memory as scans pass
    them (every 1/32 of the log). Scrubbing a replay starts from the nearest
    one before the position instead of row 0.

A checkpoint is only used when it matches the log (its offset falls on a
row boundary the index knows) and was written by this version of the view
model (`VIEW_STATE_VERSION`); otherwise the view is rebuilt from the start.
"""

from __future__ import annotations

import json
import logging
import secrets
import threading
from array import array
from pathlib import Path
from typing import Any

from taskgenie.event_logger import iter_events, parse_row
from taskgenie.session import Session, _atomic_write_json, read_text_shared
from taskgenie.viewmodel import ViewModel

logger = logging.getLogger(__name__)

# Bump when the ViewModel's state or how events update it changes, so old
# checkpoints are ignored rather than misread.
VIEW_STATE_VERSION = 4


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
        "task": session.data.task,
        "project_dir": str(session.project_dir),
        "started_at": session.data.started_at,
    }


def _load_checkpoint(session: Session, idx: EventIndex) -> tuple[ViewModel, int] | None:
    """(view, row it covers up to) from view.json, if usable."""
    try:
        raw = json.loads(read_text_shared(session.view_path))
    except FileNotFoundError:
        return None
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        logger.warning("unreadable view checkpoint %s", session.view_path)
        return None
    if not isinstance(raw, dict) or raw.get("version") != VIEW_STATE_VERSION:
        return None
    row = idx.row_at(int(raw.get("offset", -1)))
    if row is None or row != raw.get("rows"):
        return None  # doesn't line up with this log
    try:
        vm = ViewModel.from_state(raw["state"])
    except Exception:
        logger.warning("bad view checkpoint %s", session.view_path, exc_info=True)
        return None
    return vm, row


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
    checkpoint = _load_checkpoint(session, idx)
    if checkpoint is not None and checkpoint[1] <= stop:
        vm, row = checkpoint
    key = (str(session.events_path), idx.token)
    nearest = _nearest_midpoint(key, stop)
    if nearest is not None and nearest[0] > row:
        row, vm = nearest[0], ViewModel.from_state(json.loads(nearest[1]))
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
    return vm, stop


# Midpoints: (log path, index token) -> {row: the view's state as of that row,
# as JSON}. JSON, so each use gets its own copy to apply rows to.
_MIDPOINTS: dict[tuple[str, str], dict[int, str]] = {}
_MIDPOINTS_LOCK = threading.Lock()
_MIDPOINT_MIN_SPACING = 2000
_MIDPOINTS_PER_LOG = 40
_MIDPOINT_LOGS = 4


def _nearest_midpoint(key: tuple[str, str], stop: int) -> tuple[int, str] | None:
    with _MIDPOINTS_LOCK:
        points = _MIDPOINTS.get(key)
        if not points:
            return None
        best = max((r for r in points if r <= stop), default=None)
        return None if best is None else (best, points[best])


def _remember_midpoint(key: tuple[str, str], row: int, vm: ViewModel) -> None:
    with _MIDPOINTS_LOCK:
        if row in _MIDPOINTS.get(key, {}):
            return
    state = json.dumps(vm.to_state(), default=str)
    with _MIDPOINTS_LOCK:
        points = _MIDPOINTS.pop(key, {})
        _MIDPOINTS[key] = points  # most recently used last
        points[row] = state
        while len(points) > _MIDPOINTS_PER_LOG:
            # Keep them spread out: drop one of the closest pair.
            rows = sorted(points)
            _gap, drop = min(
                (rows[i + 1] - rows[i], rows[i + 1]) for i in range(len(rows) - 1)
            )
            del points[drop]
        while len(_MIDPOINTS) > _MIDPOINT_LOGS:
            _MIDPOINTS.pop(next(iter(_MIDPOINTS)))


def update_checkpoint(session: Session) -> int:
    """Bring view.json up to the end of the log. Returns the rows covered.
    Safe to run in a thread while the session keeps logging."""
    idx = index_for(session)
    vm, rows = build_view(session)
    _atomic_write_json(
        session.view_path,
        {
            "version": VIEW_STATE_VERSION,
            "rows": rows,
            "offset": idx.offset_of(rows),
            "state": vm.to_state(),
        },
        indent=None,
    )
    return rows
