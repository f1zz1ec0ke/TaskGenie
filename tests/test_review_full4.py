"""Regression tests for the fourth full-codebase review (at 990d13f).

Standalone: `python -m tests.test_review_full4`. No real model is used.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import tempfile
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from aiohttp.test_utils import TestClient, TestServer

from taskgenie import agent as agent_module
from taskgenie.agent import Agent
from taskgenie.archivist import STANDING_MARKER, _plan, _splice, _standing_messages
from taskgenie.artifacts import render_markdown
from taskgenie.config import _resolve_api_key
from taskgenie.event_logger import _FIELD_LIMITS, _truncate_for_log
from taskgenie.interaction import PromptBroker
from taskgenie.llm import _cached_tokens
from taskgenie.org import Org
from taskgenie.replay import _MIDPOINT_BUDGET_BYTES, view_from_lines, view_lines
from taskgenie.runner import RunOptions, SessionManager, SessionRunner, snapshot
from taskgenie.session import Session, _check_project_name, make_session_id
from taskgenie.stats import StatsAccumulator, compute
from taskgenie.tools import work
from taskgenie.viewmodel import FILE_WRITES_CAP, ViewModel
from taskgenie.web.hub import WebHub
from taskgenie.web.security import parse_networks, valid_session_id
from taskgenie.web.server import WebApp
from tests.helpers import quiet_console
from tests.test_review_full1 import _team
from tests.test_review_rt4 import ScriptLLM, _install, reply, tc
from tests.test_web_ui import TOKEN, _FakeManager, _sign_in, isolated

# -- a cancel while a big result is written leaves no unanswered call -------------------


def _dangling(messages: list[dict[str, Any]]) -> list[str]:
    answered = {m.get("tool_call_id") for m in messages if m.get("role") == "tool"}
    return [
        tc["id"]
        for m in messages
        if m.get("tool_calls")
        for tc in m["tool_calls"]
        if tc["id"] not in answered
    ]


async def test_a_cancel_during_a_dump_seals_the_call() -> None:
    entered, release = threading.Event(), threading.Event()
    real_dump = agent_module.dump_large_tool_result

    def slow_dump(*args: Any, **kwargs: Any) -> Any:
        entered.set()
        release.wait(5)
        return real_dump(*args, **kwargs)

    calls = {"n": 0}

    async def big_read(n: int, messages: list) -> dict[str, Any]:
        calls["n"] += 1
        if n == 0:
            return reply(tc("call_big", "read_file", path="big.txt"))
        await asyncio.sleep(3600)
        raise AssertionError("unreachable")

    restore = _install(ScriptLLM({"Dev": big_read}))
    agent_module.dump_large_tool_result = slow_dump
    try:
        _ceo, _mgr, dev = _team()
        Path(dev.scratch_dir, "big.txt").write_text("x" * 400_000, encoding="utf-8")
        task = asyncio.create_task(dev.run("read big.txt"))
        while not entered.is_set():
            await asyncio.sleep(0.01)
        task.cancel()
        release.set()
        try:
            await task
        except asyncio.CancelledError:
            pass
        assert dev.status == "interrupted" and _dangling(dev.messages) == [], (
            dev.messages[-2:]
        )
    finally:
        agent_module.dump_large_tool_result = real_dump
        release.set()
        restore()
    print("[a_cancel_during_a_dump_seals_the_call] OK")


def test_loading_seals_any_agent_and_saves_it(tmp_path: Path) -> None:
    with isolated(tmp_path):
        session = Session.create("seal on load")
        w = {
            "id": "w",
            "name": "W",
            "role_type": "worker",
            "system_prompt": "w",
            "parent_id": "ceo",
            "child_ids": [],
            "depth": 1,
            "status": "interrupted",
            "scratch_dir": str(session.scratch_root / "w"),
            "messages": [
                {"role": "system", "content": "w"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "c1",
                            "type": "function",
                            "function": {"name": "exec_code", "arguments": "{}"},
                        }
                    ],
                },
            ],
        }
        ceo = {
            "id": "ceo",
            "name": "CEO",
            "role_type": "ceo",
            "system_prompt": "c",
            "parent_id": None,
            "child_ids": ["w"],
            "depth": 0,
            "status": "done",
            "scratch_dir": str(session.scratch_root / "ceo"),
            "messages": [{"role": "system", "content": "c"}],
        }
        session.set_ceo("ceo")
        session.snapshot_agents({"ceo": ceo, "w": w})
        session.save()
        loaded = Session.load(session.session_id)
        org = Org(session.session_id, scratch_root=str(session.scratch_root))
        Agent.bulk_load(loaded.data.agents, org)
        assert (
            _dangling(org.agents["w"].messages) == []
            and org.agents["w"].changed_on_load
        )
        assert not org.agents["ceo"].changed_on_load
        loaded.mark_agents_saved(
            {
                aid: a.save_fingerprint()
                for aid, a in org.agents.items()
                if not a.changed_on_load
            }
        )
        org.agents["ceo"].messages.append({"role": "user", "content": "go on"})
        from taskgenie.runner import _stage

        _stage(loaded, org.agents["ceo"])
        loaded.save()
        disk = Session.load(session.session_id, agents=False).load_agent("w")
        assert disk is not None and _dangling(disk["messages"]) == [], (
            "the repair was saved"
        )
    print("[loading_seals_any_agent_and_saves_it] OK")


# -- workspace writes to one file happen one at a time ----------------------------------


async def test_concurrent_edits_both_land() -> None:
    restore = _install(ScriptLLM({}))
    real_read = work._read_text_safe

    def slow_read(p: Any, base: Any, limit: Any = None) -> str:
        text = real_read(p, base, limit)
        time.sleep(0.2)  # both edits would read the same version
        return text

    work._read_text_safe = slow_read
    try:
        _ceo, mgr, dev = _team()
        Path(dev.workspace_dir, "app.py").write_text("A = 1\nB = 2\n", encoding="utf-8")
        first, second = await asyncio.gather(
            work._edit_workspace(
                dev, {"path": "app.py", "old_text": "A = 1", "new_text": "A = 10"}
            ),
            work._edit_workspace(
                mgr, {"path": "app.py", "old_text": "B = 2", "new_text": "B = 20"}
            ),
        )
        text = Path(dev.workspace_dir, "app.py").read_text(encoding="utf-8")
        assert text == "A = 10\nB = 20\n", (text, first, second)
    finally:
        work._read_text_safe = real_read
        restore()
    print("[concurrent_edits_both_land] OK")


# -- session ids and project names ------------------------------------------------------------


async def test_non_ascii_sessions_work_on_the_web(tmp_path: Path) -> None:
    sid = make_session_id("Größe der Datei berechnen")
    assert sid.isascii() and "gr" in sid, sid
    for old in ("2026-12-04-größe-der-ec29314e", "2026-12-04-日本語-ab12cd34"):
        assert valid_session_id(old), old
    for bad in ("../x", "a/b", "a\\b", ".x", "x..y", "x.", "_x", "a b", "a\x00b"):
        assert not valid_session_id(bad), bad
    with isolated(tmp_path):
        session = Session.create("Größe der Datei")
        session.save()
        hub = WebHub(_FakeManager(), PromptBroker(), mode="serve", server_info={})
        app = WebApp(hub, token=TOKEN, networks=parse_networks("private"), tls=False)
        client = TestClient(TestServer(app.app))
        await client.start_server()
        try:
            await _sign_in(client)
            r = await client.get(f"/api/sessions/{session.session_id}/view")
            assert r.status == 200, (r.status, await r.text())
            r = await client.get(f"/api/stats?session={session.session_id}")
            assert r.status == 200
        finally:
            await client.close()
    print("[non_ascii_sessions_work_on_the_web] OK")


def test_project_names_that_point_elsewhere_are_refused() -> None:
    for bad in ("...", ".", "..", "game.", "con", "nul.txt", "COM1", "a|b", "a/b"):
        try:
            _check_project_name(bad)
            raise AssertionError(f"{bad!r} was accepted")
        except ValueError:
            pass
    for good in ("my-game", "v1.2", "console", "Größe"):
        assert _check_project_name(good) == good
    print("[project_names_that_point_elsewhere_are_refused] OK")


# -- a finished turn survives a README that can't be written -----------------------------------


class _DoneLLM:
    async def model_name(self) -> str:
        return "done"

    async def chat(self, messages, tools=None, **_kwargs):
        return reply(tc("c", "complete", report="all done"))


async def test_a_locked_readme_doesnt_crash_the_session(tmp_path: Path) -> None:
    with isolated(tmp_path):
        agent_module.LLM = _DoneLLM()
        from taskgenie import runner as runner_module

        real = runner_module.write_project_readme

        def locked(*_a: Any, **_k: Any) -> Any:
            raise PermissionError(13, "Access is denied", "README.md")

        runner_module.write_project_readme = locked
        manager = SessionManager(
            broker=None, console=quiet_console(), options=RunOptions(headless=True)
        )
        try:
            active = manager.start_new("finish anyway")
            assert await asyncio.wait_for(active.wait(), 10) == 0
        finally:
            runner_module.write_project_readme = real
            await manager.shutdown()
        assert Session.load(active.session_id).data.status == "done"
    print("[a_locked_readme_doesnt_crash_the_session] OK")


# -- stats: incremental, and cached tokens aren't spent ----------------------------------------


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
    restore = _install(ScriptLLM({}))
    try:
        _ceo, _mgr, dev = _team()
        dev._count_usage(
            {"prompt_tokens": 1000, "completion_tokens": 50, "cached_tokens": 900}
        )
        assert dev.spent_tokens() == 150 and dev.to_dict()["cached_tokens"] == 900
    finally:
        restore()
    print("[cached_tokens_are_read_and_not_spent] OK")


# -- reading while saving ------------------------------------------------------------------------


def test_reads_survive_concurrent_saves(tmp_path: Path) -> None:
    restore = _install(ScriptLLM({}))
    try:
        with isolated(tmp_path):
            session = Session.create("read while saving")
            ceo, _mgr, dev = _team()
            snapshot(session, ceo)
            stop = threading.Event()
            errors: list[BaseException] = []

            def reader() -> None:
                while not stop.is_set():
                    try:
                        Session.load(session.session_id)
                    except BaseException as e:  # noqa: BLE001 -- collected for the assertion
                        errors.append(e)

            threads = [threading.Thread(target=reader) for _ in range(2)]
            for t in threads:
                t.start()
            try:
                for i in range(40):
                    # Replaced histories (new journals) and changed heads.
                    dev.messages = [*dev.messages, {"role": "user", "content": str(i)}]
                    dev._set_status("working" if i % 2 else "idle")
                    snapshot(session, ceo)
            finally:
                stop.set()
                for t in threads:
                    t.join()
            assert not errors, errors[:2]
    finally:
        restore()
    print("[reads_survive_concurrent_saves] OK")


# -- views: line by line, midpoints within a budget, capped writes -------------------------------


def test_views_round_trip_line_by_line() -> None:
    vm = ViewModel("s")
    from taskgenie.events import Event

    vm.apply(
        Event(
            "spawn", "a", "A", data={"role_type": "worker", "depth": 1}, session_id="s"
        )
    )
    for i in range(FILE_WRITES_CAP + 15):
        vm.apply(
            Event(
                "tool_call",
                "a",
                "A",
                data={"tool": "write_workspace", "args": {"path": "x.py"}},
                session_id="s",
            )
        )
        vm.apply(
            Event(
                "tool_result",
                "a",
                "A",
                data={"tool": "write_workspace", "result": "ok"},
                session_id="s",
            )
        )
    assert len(vm.files["x.py"]) == FILE_WRITES_CAP
    back = view_from_lines(view_lines(vm))

    def dump(v: ViewModel) -> str:
        return json.dumps(v.to_state(), sort_keys=True, default=str)

    assert dump(back) == dump(vm)
    assert _MIDPOINT_BUDGET_BYTES <= 128 * 1024 * 1024
    print("[views_round_trip_line_by_line] OK")


def test_the_log_keeps_only_the_start_of_bulky_fields() -> None:
    big = "x" * 50_000
    for kind in ("llm_call", "tool_call", "tool_result"):
        out = _truncate_for_log(
            {"text": big, "args": {"content": big}}, _FIELD_LIMITS[kind]
        )
        assert len(out["text"]) < 2200 and len(out["args"]["content"]) < 2200
    assert _FIELD_LIMITS["report"] >= 1024 * 1024
    print("[the_log_keeps_only_the_start_of_bulky_fields] OK")


# -- compaction keeps the user's and manager's mail word for word -------------------------------


def test_mid_run_instructions_survive_compaction() -> None:
    user = (
        "[Message from the user, who is supervising this run]: use Postgres after all"
    )
    boss = "[Message from Eng, your manager (id eng-1)]: ship by Friday"
    peer = "[Message from Bob (id bob-2)]: unrelated chatter"
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": "w"},
        {"role": "user", "content": "build it"},
        {"role": "assistant", "content": "on it"},
        {"role": "user", "content": user},
        {"role": "assistant", "content": "ok"},
        {"role": "user", "content": f"{peer}\n\n{boss}"},
    ]
    messages += [{"role": "assistant", "content": f"step {i}"} for i in range(8)]
    plan = _plan(messages, 3)
    assert plan.standing == [user, boss], plan.standing
    spliced = _splice(plan, "summary", by="self", facts="")
    summary = spliced[2]["content"]
    assert STANDING_MARKER in summary and user in summary and boss in summary
    assert peer not in summary
    # A later compaction carries them forward.
    again = [
        spliced[0],
        spliced[1],
        spliced[2],
        *[{"role": "assistant", "content": f"later {i}"} for i in range(8)],
    ]
    assert _standing_messages(_plan(again, 3).middle) == [user, boss]
    print("[mid_run_instructions_survive_compaction] OK")


# -- small ones ------------------------------------------------------------------------------------


def test_reports_dont_load_images_or_navigate_away() -> None:
    html = render_markdown("![zip](/api/export) [docs](https://example.com)")
    assert "<img" not in html and "/api/export" not in html and "[zip]" in html
    assert 'target="_blank"' in html and "noopener" in html
    print("[reports_dont_load_images_or_navigate_away] OK")


async def test_long_snippets_run_from_a_file() -> None:
    restore = _install(ScriptLLM({}))
    try:
        _ceo, _mgr, dev = _team()
        code = "x = 0\n" + "x += 1\n" * 6000 + "print('total', x)\n"
        out = await work._exec_code(dev, {"language": "python", "code": code})
        assert "exit_code=0" in out and "total 6000" in out, out[:300]
        assert not any(
            p.name.startswith(".tg-snippet-") for p in Path(dev.scratch_dir).iterdir()
        )
    finally:
        restore()
    print("[long_snippets_run_from_a_file] OK")


def test_export_skips_hardlinks(tmp_path: Path) -> None:
    base = tmp_path / "ws"
    base.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text("secret", encoding="utf-8")
    (base / "app.py").write_text("print(1)", encoding="utf-8")
    try:
        os.link(outside, base / "notes.txt")
    except OSError:
        print("[export_skips_hardlinks] skipped (no hardlinks here)")
        return
    import io
    import zipfile

    out = io.BytesIO()
    work.zip_workspace(base, 10_000_000, out)
    names = zipfile.ZipFile(io.BytesIO(out.getvalue())).namelist()
    # (What was left out is listed in the zip.)
    assert names == ["ws/app.py", "ws/TASKGENIE_SKIPPED.txt"], names
    print("[export_skips_hardlinks] OK")


def test_the_openai_key_stays_with_its_endpoint() -> None:
    saved = {
        k: os.environ.get(k)
        for k in (
            "TASKGENIE_API_KEY",
            "OPENAI_API_KEY",
            "TASKGENIE_BASE_URL",
            "OPENAI_BASE_URL",
        )
    }
    try:
        os.environ.pop("TASKGENIE_API_KEY", None)
        os.environ.pop("OPENAI_BASE_URL", None)
        os.environ["OPENAI_API_KEY"] = "sk-secret"
        os.environ["TASKGENIE_BASE_URL"] = "http://192.168.1.5:1234/v1"
        assert _resolve_api_key() == "lm-studio", "sent to a LAN server"
        os.environ["TASKGENIE_BASE_URL"] = "https://api.openai.com/v1"
        assert _resolve_api_key() == "sk-secret"
        os.environ.pop("TASKGENIE_BASE_URL")
        os.environ["OPENAI_BASE_URL"] = "https://my-provider.example/v1"
        assert _resolve_api_key() == "sk-secret", "the pair the user set up"
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    print("[the_openai_key_stays_with_its_endpoint] OK")


def test_terminal_prints_are_cleaned() -> None:
    runner = SessionRunner.__new__(SessionRunner)
    import contextlib
    import io

    err = io.StringIO()
    with contextlib.redirect_stderr(err):
        runner._err("CEO asked: \x1b]52;c;ZXZpbA==\x07 hi")
    assert "\x1b" not in err.getvalue() and "hi" in err.getvalue()
    print("[terminal_prints_are_cleaned] OK")


async def _async_tests(root: Path) -> None:
    await test_a_cancel_during_a_dump_seals_the_call()
    await test_concurrent_edits_both_land()
    for name in ("web", "readme"):
        (root / name).mkdir()
    await test_non_ascii_sessions_work_on_the_web(root / "web")
    await test_a_locked_readme_doesnt_crash_the_session(root / "readme")
    await test_long_snippets_run_from_a_file()


def main() -> int:
    root = Path(tempfile.mkdtemp(prefix="tg-full4-"))
    asyncio.run(_async_tests(root))
    for name, fn in (
        ("seal", test_loading_seals_any_agent_and_saves_it),
        ("stats", test_stats_are_fed_only_new_rows),
        ("reads", test_reads_survive_concurrent_saves),
        ("hardlink", test_export_skips_hardlinks),
    ):
        (root / name).mkdir()
        fn(root / name)
    test_project_names_that_point_elsewhere_are_refused()
    test_cached_tokens_are_read_and_not_spent()
    test_views_round_trip_line_by_line()
    test_the_log_keeps_only_the_start_of_bulky_fields()
    test_mid_run_instructions_survive_compaction()
    test_reports_dont_load_images_or_navigate_away()
    test_the_openai_key_stays_with_its_endpoint()
    test_terminal_prints_are_cleaned()
    print("\nAll fourth-review regression tests passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
