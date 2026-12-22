"""TaskGenie's model queue (taskgenie/scheduler.py).

Standalone: `python -m tests.test_scheduler`. No model is used.
"""

from __future__ import annotations

import asyncio
import sys
from types import SimpleNamespace

from taskgenie.llm import LMStudioClient
from taskgenie.scheduler import SlotScheduler, lane_for_role


async def _settle() -> None:
    for _ in range(5):
        await asyncio.sleep(0)


class _Holder:
    """Acquires a slot and holds it until told to let go."""

    def __init__(
        self, sched: SlotScheduler, lane: str, name: str, log: list[str]
    ) -> None:
        self.release = asyncio.Event()
        self.started = asyncio.Event()

        async def run() -> None:
            async with sched.slot(lane, label=name):  # type: ignore[arg-type]
                log.append(name)
                self.started.set()
                await self.release.wait()

        self.task = asyncio.create_task(run())


async def test_workers_leave_the_reserved_slots_to_leads() -> None:
    sched = SlotScheduler(8, reserved=2)
    log: list[str] = []
    workers = [_Holder(sched, "worker", f"w{i}", log) for i in range(20)]
    await _settle()
    assert sched.in_use == 6 and len(log) == 6, "workers stop at slots - reserved"
    manager = _Holder(sched, "manager", "m", log)
    await _settle()
    assert manager.started.is_set(), "a manager doesn't queue behind 14 workers"
    ceo = _Holder(sched, "ceo", "ceo", log)
    await _settle()
    assert ceo.started.is_set() and sched.in_use == 8
    for h in [*workers, manager, ceo]:
        h.release.set()
    await asyncio.gather(*(h.task for h in [*workers, manager, ceo]))
    assert sched.in_use == 0 and not sched.snapshot()["queue"]
    print("[workers_leave_the_reserved_slots_to_leads] OK")


async def test_a_freed_slot_goes_to_the_best_waiter() -> None:
    sched = SlotScheduler(2, reserved=0)
    log: list[str] = []
    first = [_Holder(sched, "worker", f"busy{i}", log) for i in range(2)]
    await _settle()
    waiting = [_Holder(sched, "worker", f"w{i}", log) for i in range(3)]
    await _settle()
    manager = _Holder(sched, "manager", "m", log)
    ceo = _Holder(sched, "ceo", "ceo", log)
    await _settle()
    snap = sched.snapshot()
    assert [q["label"] for q in snap["queue"]] == ["ceo", "m", "w0", "w1", "w2"], snap
    first[0].release.set()
    await _settle()
    assert log[-1] == "ceo", log
    first[1].release.set()
    await _settle()
    assert log[-1] == "m", log
    for h in [ceo, manager, *waiting]:
        h.release.set()
        await _settle()
    assert log[-3:] == ["w0", "w1", "w2"], "first come, first served within a lane"
    await asyncio.gather(*(h.task for h in [*first, *waiting, manager, ceo]))
    print("[a_freed_slot_goes_to_the_best_waiter] OK")


async def test_system_cap_and_background_only_when_idle() -> None:
    sched = SlotScheduler(4, reserved=1, system_cap=1)
    log: list[str] = []
    systems = [_Holder(sched, "system", f"s{i}", log) for i in range(3)]
    await _settle()
    assert log == ["s0"], "one system call at a time"
    manager = _Holder(sched, "manager", "m", log)
    await _settle()
    assert manager.started.is_set(), "a capped system call doesn't block managers"
    background = _Holder(sched, "background", "narrator", log)
    worker = _Holder(sched, "worker", "w", log)
    await _settle()
    assert worker.started.is_set() and not background.started.is_set()
    for h in systems:
        h.release.set()
    manager.release.set()
    worker.release.set()
    await asyncio.gather(*(h.task for h in [*systems, manager, worker]))
    await _settle()
    assert background.started.is_set(), "background runs once nobody is waiting"
    background.release.set()
    await background.task

    print("[system_cap_and_background_only_when_idle] OK")


async def test_narration_borrows_an_idle_reserved_slot() -> None:
    """Under steady load (workers always queued) the narrator never got a
    slot: a real run went 10 minutes without a story entry, while the
    reserved slots sat idle -- the leads were waiting on their teams."""
    sched = SlotScheduler(8, reserved=2)
    log: list[str] = []
    workers = [_Holder(sched, "worker", f"w{i}", log) for i in range(10)]
    await _settle()
    assert sched.in_use == 6
    narrator = _Holder(sched, "background", "narrator", log)
    await _settle()
    assert narrator.started.is_set(), "an idle reserved slot carries the narration"
    second = _Holder(sched, "background", "narrator2", log)
    await _settle()
    assert not second.started.is_set(), "one at a time: a lead keeps the other"
    manager = _Holder(sched, "manager", "m", log)
    await _settle()
    assert manager.started.is_set() and sched.in_use == 8
    # Workers lose nothing: a worker leaving frees a slot for the next worker.
    workers[0].release.set()
    await _settle()
    assert log[-1] == "w6", log
    # A lead waiting when the slot frees goes before the next narration.
    lead = _Holder(sched, "manager", "m2", log)
    await _settle()
    assert not lead.started.is_set(), "every slot is busy"
    narrator.release.set()
    await _settle()
    assert lead.started.is_set() and not second.started.is_set()
    for h in [*workers, manager, lead, second]:
        h.release.set()
    await asyncio.gather(*(h.task for h in [*workers, narrator, manager, lead, second]))
    assert sched.in_use == 0
    print("[narration_borrows_an_idle_reserved_slot] OK")


async def test_narration_doesnt_starve_without_reserved_slots() -> None:
    from taskgenie import scheduler as scheduler_module

    saved = scheduler_module.BACKGROUND_PATIENCE_SECONDS
    scheduler_module.BACKGROUND_PATIENCE_SECONDS = 0.2
    try:
        sched = SlotScheduler(2, reserved=0)
        log: list[str] = []
        busy = [_Holder(sched, "worker", f"busy{i}", log) for i in range(2)]
        await _settle()
        narrator = _Holder(sched, "background", "narrator", log)
        await _settle()
        late = [_Holder(sched, "worker", f"late{i}", log) for i in range(3)]
        await _settle()
        busy[0].release.set()
        await _settle()
        assert log[-1] == "late0", "before its patience runs out, workers go first"
        await asyncio.sleep(0.25)
        busy[1].release.set()
        await _settle()
        assert log[-1] == "narrator", "then it takes its turn in the workers' line"
        for h in [narrator, *late]:
            h.release.set()
        await asyncio.gather(*(h.task for h in [*busy, narrator, *late]))
    finally:
        scheduler_module.BACKGROUND_PATIENCE_SECONDS = saved
    print("[narration_doesnt_starve_without_reserved_slots] OK")


async def test_cancelling_a_waiter_or_a_fresh_grant_frees_its_place() -> None:
    sched = SlotScheduler(1)
    log: list[str] = []
    busy = _Holder(sched, "worker", "busy", log)
    await _settle()
    waiter = _Holder(sched, "worker", "waiter", log)
    nxt = _Holder(sched, "worker", "next", log)
    await _settle()
    waiter.task.cancel()
    await asyncio.gather(waiter.task, return_exceptions=True)
    assert [q["label"] for q in sched.snapshot()["queue"]] == ["next"]
    busy.release.set()
    await _settle()
    assert nxt.started.is_set()
    nxt.release.set()
    await asyncio.gather(busy.task, nxt.task)

    # Granted and cancelled in the same tick: the slot comes back.
    sched = SlotScheduler(1)
    hold = await sched.acquire("worker")
    acquiring = asyncio.create_task(sched.acquire("worker"))
    await _settle()
    sched.release(hold)  # grants the waiter...
    acquiring.cancel()  # ...which is cancelled before it runs
    await asyncio.gather(acquiring, return_exceptions=True)
    assert sched.in_use == 0, "a grant that never ran must not leak its slot"
    print("[cancelling_a_waiter_or_a_fresh_grant_frees_its_place] OK")


async def test_a_retry_keeps_its_place_in_line() -> None:
    sched = SlotScheduler(1)
    hold = await sched.acquire("worker")
    early = sched.new_seq()
    late = asyncio.create_task(sched.acquire("worker", label="late"))
    await _settle()
    retry = asyncio.create_task(sched.acquire("worker", label="retry", seq=early))
    await _settle()
    assert [q["label"] for q in sched.snapshot()["queue"]] == ["retry", "late"]
    sched.release(hold)
    await _settle()
    assert retry.done() and not late.done()
    sched.release(retry.result())
    sched.release(await late)
    print("[a_retry_keeps_its_place_in_line] OK")


async def test_llm_chat_serves_a_late_manager_first() -> None:
    """Through LMStudioClient: never more than `slots` in flight, and a
    manager asking after 12 workers is answered before most of them."""
    order: list[str] = []
    live = {"n": 0, "peak": 0}

    async def fake_create(**kwargs):
        live["n"] += 1
        live["peak"] = max(live["peak"], live["n"])
        await asyncio.sleep(0.02)
        live["n"] -= 1
        order.append(kwargs["messages"][0]["content"])
        msg = SimpleNamespace(content="ok", tool_calls=None)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=msg, finish_reason="stop")],
            usage=SimpleNamespace(prompt_tokens=1, completion_tokens=1),
        )

    client = LMStudioClient()
    client.scheduler = SlotScheduler(3, reserved=1)
    client._make_client = lambda: SimpleNamespace(  # type: ignore[method-assign]
        chat=SimpleNamespace(completions=SimpleNamespace(create=fake_create))
    )
    client._model = "m"
    calls = [
        asyncio.create_task(
            client.chat([{"role": "system", "content": f"w{i}"}], lane="worker")
        )
        for i in range(12)
    ]
    await _settle()
    manager = asyncio.create_task(
        client.chat([{"role": "system", "content": "manager"}], lane="manager")
    )
    results = await asyncio.gather(*calls, manager)
    assert live["peak"] == 3, live
    # 12 workers on 2 slots take ~6 rounds; the manager finishes in the
    # first one or two (timer granularity on Windows blurs which).
    assert order.index("manager") <= 5, order
    assert results[-1]["queued_ms"] < 5, "the reserved slot was free"
    assert max(r["queued_ms"] for r in results[:-1]) > 50, "workers did queue"
    print("[llm_chat_serves_a_late_manager_first] OK")


def test_lanes_and_validation() -> None:
    assert [lane_for_role(r) for r in ("ceo", "manager", "worker", "x")] == [
        "ceo",
        "manager",
        "worker",
        "worker",
    ]
    for bad in ((0, 0), (2, 2), (2, -1)):
        try:
            SlotScheduler(*bad)
        except ValueError:
            continue
        raise AssertionError(f"SlotScheduler{bad} should be refused")
    print("[lanes_and_validation] OK")


async def test_a_narration_leaves_the_only_reserved_slot() -> None:
    from taskgenie.scheduler import SlotScheduler

    sched = SlotScheduler(4, reserved=1)
    log: list[str] = []
    workers = [_Holder(sched, "worker", f"w{i}", log) for i in range(5)]
    await _settle()
    narrator = _Holder(sched, "background", "narrator", log)
    await _settle()
    assert not narrator.started.is_set(), "it took the only slot a lead has"
    for h in [*workers, narrator]:
        h.release.set()
    for h in workers:
        await h.task
    await narrator.task
    print("[a_narration_leaves_the_only_reserved_slot] OK")


async def _async_tests() -> None:
    await test_workers_leave_the_reserved_slots_to_leads()
    await test_a_freed_slot_goes_to_the_best_waiter()
    await test_system_cap_and_background_only_when_idle()
    await test_narration_borrows_an_idle_reserved_slot()
    await test_narration_doesnt_starve_without_reserved_slots()
    await test_cancelling_a_waiter_or_a_fresh_grant_frees_its_place()
    await test_a_retry_keeps_its_place_in_line()
    await test_llm_chat_serves_a_late_manager_first()
    await test_a_narration_leaves_the_only_reserved_slot()


def main() -> int:
    asyncio.run(_async_tests())
    test_lanes_and_validation()
    print("\nAll scheduler tests passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
