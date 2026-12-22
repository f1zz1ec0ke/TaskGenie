"""A session's numbers, counted from its event log: tokens, time and agents,
with nothing counted twice after a resume.

Standalone: `python -m tests.test_stats`. No model is used.
"""

from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from taskgenie.llm import _cached_tokens
from taskgenie.stats import StatsAccumulator, compute
from tests.fakes import ScriptLLM
from tests.helpers import install, make_team


def test_stats_preserves_counts_across_spawn_replay(tmp_path: Path) -> None:
    """Emulate a session that spawned, ran a few LLM calls, was saved,
    then resumed (which re-publishes a spawn event for the same id).
    Without the fix, stats.compute would reset per-agent counts on the
    replay and the panel would lie."""
    log = tmp_path / "events.jsonl"
    rows = [
        {
            "kind": "spawn",
            "agent_id": "a1",
            "agent_name": "CEO",
            "ts": time.time(),
            "data": {"role_type": "ceo"},
        },
        {
            "kind": "llm_call",
            "agent_id": "a1",
            "agent_name": "CEO",
            "ts": time.time(),
            "data": {"prompt_tokens": 100, "completion_tokens": 50},
        },
        {
            "kind": "tool_call",
            "agent_id": "a1",
            "agent_name": "CEO",
            "ts": time.time(),
            "data": {"tool": "hire"},
        },
        # Replay (resume) — same id.
        {
            "kind": "spawn",
            "agent_id": "a1",
            "agent_name": "CEO",
            "ts": time.time(),
            "data": {"role_type": "ceo"},
        },
        {
            "kind": "llm_call",
            "agent_id": "a1",
            "agent_name": "CEO",
            "ts": time.time(),
            "data": {"prompt_tokens": 30, "completion_tokens": 20},
        },
    ]
    with log.open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

    s = compute(log, ceo_id="a1")
    assert "a1" in s.agents
    a = s.agents["a1"]
    # Before the fix, replay would wipe llm_calls back to 0 and we'd
    # only count the second call (1). With the fix, both count.
    assert a.llm_calls == 2, f"expected 2 LLM calls preserved, got {a.llm_calls}"
    assert a.prompt_tokens == 130
    assert a.completion_tokens == 70
    assert a.tool_calls.get("hire") == 1
    # Aggregated total also.
    assert s.llm_calls_total == 2
    print("[stats_preserves_counts_across_spawn_replay] OK")


def test_stats_skips_replay_events(tmp_path: Path) -> None:
    """A blocked event with replay=True must NOT bump blockers_total."""
    log = tmp_path / "events.jsonl"
    rows = [
        {
            "kind": "spawn",
            "agent_id": "a1",
            "agent_name": "CEO",
            "ts": time.time(),
            "data": {"role_type": "ceo"},
        },
        # Original blocker -- counts.
        {
            "kind": "blocked",
            "agent_id": "a1",
            "agent_name": "CEO",
            "ts": time.time(),
            "data": {"reason": "stuck", "needs": "help"},
        },
        # Replay from bulk_load -- must NOT count.
        {
            "kind": "blocked",
            "agent_id": "a1",
            "agent_name": "CEO",
            "ts": time.time(),
            "data": {"reason": "stuck", "needs": "help", "replay": True},
        },
    ]
    with log.open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    s = compute(log, ceo_id="a1")
    assert s.blockers_total == 1, (
        f"expected 1 blocker (replay should be ignored), got {s.blockers_total}"
    )
    assert s.blockers_escalated_to_user == 1
    print("[stats_skips_replay_events] OK")


def test_stats_take_who_replays_bring_back() -> None:
    """Replayed spawns and states (a resume) were skipped whole: a worker
    resumed as interrupted stayed "working", and an agent whose only spawn
    row was a replay dropped out with its tokens."""
    from taskgenie.stats import StatsAccumulator

    acc = StatsAccumulator()
    for row in (
        {
            "kind": "spawn",
            "agent_id": "w",
            "agent_name": "W",
            "data": {"role_type": "worker", "replay": True},
        },
        {
            "kind": "state",
            "agent_id": "w",
            "data": {"status": "interrupted", "replay": True},
        },
        {"kind": "blocked", "agent_id": "w", "data": {"replay": True}},
        {
            "kind": "llm_call",
            "agent_id": "w",
            "data": {"prompt_tokens": 100, "completion_tokens": 5},
        },
    ):
        acc.feed(row)
    stats = acc.result()
    assert (
        stats.agents["w"].status == "interrupted" and stats.agents["w"].llm_calls == 1
    )
    assert stats.blockers_total == 0, "replays aren't counted"
    print("[stats_take_who_replays_bring_back] OK")


def _event(kind: str, aid: str, **data: Any) -> dict[str, Any]:
    return {
        "kind": kind,
        "agent_id": aid,
        "agent_name": aid,
        "ts": time.time(),
        "data": data,
    }


def test_stats_are_fed_only_new_rows(tmp_path: Path) -> None:
    log = tmp_path / "events.jsonl"
    rows = [_event("spawn", "a", role_type="worker")] + [
        _event(
            "llm_call", "a", prompt_tokens=1000, cached_tokens=900, completion_tokens=10
        )
        for _ in range(5)
    ]
    log.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    acc = StatsAccumulator()
    first = acc.feed_from(log).result()
    assert first.llm_calls_total == 5 and first.cached_tokens_total == 4500
    offset = acc.offset
    with log.open("a", encoding="utf-8") as f:
        f.write(
            json.dumps(
                _event("llm_call", "a", prompt_tokens=1000, completion_tokens=10)
            )
            + "\n"
        )
    again = acc.feed_from(log).result()
    assert again.llm_calls_total == 6 and acc.offset > offset
    whole = compute(log)
    assert (whole.llm_calls_total, whole.cached_tokens_total) == (6, 4500)
    print("[stats_are_fed_only_new_rows] OK")


def test_cached_tokens_are_read_and_not_spent() -> None:
    openai_style = SimpleNamespace(
        usage=SimpleNamespace(prompt_tokens_details=SimpleNamespace(cached_tokens=700))
    )
    llama_style = SimpleNamespace(usage=None, model_extra={"timings": {"cache_n": 650}})
    assert _cached_tokens(openai_style) == 700 and _cached_tokens(llama_style) == 650
    assert _cached_tokens(SimpleNamespace(usage=None)) == 0
    restore = install(ScriptLLM({}))
    try:
        _ceo, _mgr, dev = make_team()
        dev._count_usage(
            {"prompt_tokens": 1000, "completion_tokens": 50, "cached_tokens": 900}
        )
        assert dev.spent_tokens() == 150 and dev.to_dict()["cached_tokens"] == 900
    finally:
        restore()
    print("[cached_tokens_are_read_and_not_spent] OK")


def test_wall_time_is_time_running() -> None:
    from taskgenie.stats import StatsAccumulator

    acc = StatsAccumulator()
    for ts in (0, 60, 120, 86_400 + 120, 86_400 + 180):
        acc.feed(
            {"kind": "narrate", "agent_id": "a", "ts": 1_700_000_000 + ts, "data": {}}
        )
    assert acc.result().duration_seconds == 180, acc.result().duration_seconds
    print("[wall_time_is_time_running] OK")


def main() -> int:
    root = Path(tempfile.mkdtemp(prefix="tg-stats-"))
    for name in ("stats-preserves-counts", "stats-skips-replay", "stats"):
        (root / name).mkdir()
    test_stats_preserves_counts_across_spawn_replay(root / "stats-preserves-counts")
    test_stats_skips_replay_events(root / "stats-skips-replay")
    test_stats_take_who_replays_bring_back()
    test_stats_are_fed_only_new_rows(root / "stats")
    test_cached_tokens_are_read_and_not_spent()
    test_wall_time_is_time_running()
    print("All stats tests passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
