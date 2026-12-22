"""Snippets (`exec_code`, `exec_workspace`): where they run and what they can
see, how much of their output comes back, and that they end -- with what they
started -- at the timeout, at a cancel and with the call.

The runner itself: `tests/test_runner_container.py`.

Standalone: `python -m tests.test_snippets`. No model is used.
"""

from __future__ import annotations

import asyncio
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

from taskgenie.config import CONFIG
from taskgenie.tools import work
from taskgenie.tools.registry import REGISTRY
from taskgenie.tools.work import _exec_code, _exec_workspace, _scrubbed_env
from tests.fakes import ScriptLLM
from tests.helpers import install, make_team, wait_until_settled

# -- where they run -----------------------------------------------------------------


# exec_code exposes TASKGENIE_WORKSPACE so workers can run their own
# deliverables.
def test_scrubbed_env_exposes_workspace_and_scratch(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    sc = tmp_path / "sc"
    ws.mkdir()
    sc.mkdir()

    class _FakeAgent:
        workspace_dir = str(ws)
        scratch_dir = str(sc)

    env = _scrubbed_env(_FakeAgent())
    assert env.get("TASKGENIE_WORKSPACE") == str(ws), env
    assert env.get("TASKGENIE_SCRATCH") == str(sc), env
    # Sanity: a secret env var that isn't in passthrough must NOT leak.
    assert "TASKGENIE_PROBABLY_NOT_PRESENT" not in env
    print("[scrubbed_env_exposes_workspace_and_scratch] OK")


async def test_exec_code_can_read_workspace_via_env_var(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    sc = tmp_path / "sc"
    ws.mkdir()
    sc.mkdir()
    (ws / "marker.txt").write_text("HELLO-FROM-WORKSPACE", encoding="utf-8")

    class _FakeAgent:
        workspace_dir = str(ws)
        scratch_dir = str(sc)

    result = await _exec_code(
        _FakeAgent(),
        {
            "language": "shell",
            "code": 'cat "$TASKGENIE_WORKSPACE/marker.txt"',
        },
    )
    assert "HELLO-FROM-WORKSPACE" in result, result
    assert "exit_code=0" in result, result
    print("[exec_code_can_read_workspace_via_env_var] OK")


async def test_exec_workspace_runs_with_workspace_cwd(tmp_path: Path) -> None:
    """exec_workspace's CWD is the workspace, so a snippet can reference
    a file by its relative name without constructing an absolute path."""
    ws = tmp_path / "ws"
    sc = tmp_path / "sc"
    ws.mkdir()
    sc.mkdir()
    (ws / "game.py").write_text("print('LAUNCHED:', 42)\n", encoding="utf-8")

    class _FakeAgent:
        workspace_dir = str(ws)
        scratch_dir = str(sc)

    result = await _exec_workspace(
        _FakeAgent(),
        {"language": "shell", "code": "python game.py"},
    )
    assert "exit_code=0" in result, result
    assert "LAUNCHED: 42" in result, result

    # And scratch is reachable from the workspace cwd via the escape-hatch env var.
    result = await _exec_workspace(
        _FakeAgent(),
        {"language": "shell", "code": 'echo "$TASKGENIE_SCRATCH"'},
    )
    assert str(sc) in result, result
    print("[exec_workspace_runs_with_workspace_cwd] OK")


async def test_exec_workspace_errors_when_no_workspace(tmp_path: Path) -> None:
    """If workspace_dir isn't configured, exec_workspace returns the
    standard 'workspace not configured' error rather than running with
    an empty/wrong cwd."""

    class _NoWsAgent:
        workspace_dir = None
        scratch_dir = str(tmp_path / "sc")

    Path(_NoWsAgent.scratch_dir).mkdir(exist_ok=True)
    result = await _exec_workspace(
        _NoWsAgent(),
        {"language": "shell", "code": "echo hi"},
    )
    assert "ERROR" in result and "workspace" in result.lower(), result
    print("[exec_workspace_errors_when_no_workspace] OK")


def test_exec_workspace_is_worker_only() -> None:
    """If someone changes exec_workspace's `kind` from "work" to "both",
    the CEO/managers would gain exec ability silently -- catch that
    regression by asserting the current bucketing."""
    work_sig = REGISTRY.signature("work")
    mgmt_sig = REGISTRY.signature("management")
    ceo_sig = REGISTRY.signature("ceo")
    assert "exec_workspace" in work_sig
    assert "exec_workspace" not in mgmt_sig
    assert "exec_workspace" not in ceo_sig
    # Same for exec_code.
    assert "exec_code" in work_sig
    assert "exec_code" not in mgmt_sig
    print("[exec_workspace_is_worker_only] OK")


async def test_long_snippets_run_from_a_file() -> None:
    restore = install(ScriptLLM({}))
    try:
        _ceo, _mgr, dev = make_team()
        code = "x = 0\n" + "x += 1\n" * 6000 + "print('total', x)\n"
        out = await work._exec_code(dev, {"language": "python", "code": code})
        assert "exit_code=0" in out and "total 6000" in out, out[:300]
        assert not any(
            p.name.startswith(".tg-snippet-") for p in Path(dev.scratch_dir).iterdir()
        )
    finally:
        restore()
    print("[long_snippets_run_from_a_file] OK")


# -- what comes back ----------------------------------------------------------------


async def test_exec_output_is_capped() -> None:
    restore = install(ScriptLLM({}))
    try:
        _ceo, _mgr, dev = make_team()
        flood = "import sys\nchunk = 'x' * (1 << 20)\nfor _ in range(100):\n    sys.stdout.write(chunk)\n"
        out = await work._exec_code(dev, {"language": "python", "code": flood})
        assert "more than 64 MB of output" in out and len(out) < 400_000, out[:200]
        big = "print('HEAD'); print('y' * 600_000); print('TAIL')"
        out = await work._exec_code(dev, {"language": "python", "code": big})
        assert "exit_code=0" in out and "HEAD" in out and "TAIL" in out, out[:200]
        assert "bytes of output not kept" in out and len(out) < 400_000
    finally:
        restore()
    print("[exec_output_is_capped] OK")


async def test_python_snippets_print_unicode() -> None:
    restore = install(ScriptLLM({}))
    try:
        _ceo, _mgr, dev = make_team()
        out = await work._exec_code(
            dev, {"language": "python", "code": "print('all passed ✓ → 日本')"}
        )
        assert "exit_code=0" in out and "✓" in out, out
    finally:
        restore()
    print("[python_snippets_print_unicode] OK")


# -- how they end -------------------------------------------------------------------


async def test_exec_code_uses_start_new_session_on_posix(tmp_path: Path) -> None:
    """exec_code must pass start_new_session=True to create_subprocess_exec
    so the child becomes its own process group leader. Without that, killpg
    on timeout has nothing to target."""

    captured_kwargs: dict = {}
    original = asyncio.create_subprocess_exec

    async def spy(*args, **kwargs):
        captured_kwargs.update(kwargs)
        return await original(*args, **kwargs)

    class _DummyAgent:
        scratch_dir = str(tmp_path)

    with patch.object(asyncio, "create_subprocess_exec", spy):
        await work._exec_code(
            _DummyAgent(),
            {"language": "python", "code": "print('hi')"},
        )
    assert captured_kwargs.get("start_new_session") is True, captured_kwargs
    print("[exec_code_uses_start_new_session_on_posix] OK")


async def test_exec_code_timeout_kills_cleanly(tmp_path: Path) -> None:
    """End-to-end: a snippet that sleeps longer than the timeout returns
    the TIMEOUT marker and doesn't hang. (Doesn't directly verify killpg's
    effect on orphans -- that's hard to test portably -- but does verify
    the timeout path runs without raising.)"""

    class _DummyAgent:
        scratch_dir = str(tmp_path)

    original_timeout = CONFIG.exec_timeout_seconds
    object.__setattr__(CONFIG, "exec_timeout_seconds", 1)
    try:
        result = await work._exec_code(
            _DummyAgent(),
            {"language": "python", "code": "import time; time.sleep(10)"},
        )
    finally:
        object.__setattr__(CONFIG, "exec_timeout_seconds", original_timeout)

    assert "TIMEOUT" in result, result
    assert "killed after 1 s" in result, result
    assert "start_job" in result, result
    print("[exec_code_timeout_kills_cleanly] OK")


def test_kill_proc_tree_handles_dead_pid() -> None:
    """_kill_proc_tree must not raise if the pid is already gone."""

    class _DeadProc:
        pid = 999999  # extremely unlikely to be a live process

        def kill(self) -> None:
            raise ProcessLookupError

    work._kill_proc_tree(_DeadProc())  # should not raise
    print("[kill_proc_tree_handles_dead_pid] OK")


async def test_exec_gets_devnull_stdin_and_is_killed_on_cancel() -> None:
    seen: dict[str, Any] = {}
    original = asyncio.create_subprocess_exec

    async def spy(*args, **kwargs):
        seen["kwargs"] = kwargs
        seen["proc"] = await original(*args, **kwargs)
        return seen["proc"]

    asyncio.create_subprocess_exec = spy  # type: ignore[assignment]
    try:
        agent = SimpleNamespace(scratch_dir=tempfile.mkdtemp(), workspace_dir=None)
        task = asyncio.create_task(
            work._exec_code(
                agent, {"language": "python", "code": "import time; time.sleep(30)"}
            )
        )
        await wait_until_settled(lambda: "proc" in seen)
        assert seen["kwargs"].get("stdin") == asyncio.subprocess.DEVNULL, seen["kwargs"]
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        proc = seen["proc"]
        await asyncio.wait_for(proc.wait(), timeout=10)
        assert proc.returncode is not None, (
            "subprocess survived its agent's cancellation"
        )
    finally:
        asyncio.create_subprocess_exec = original  # type: ignore[assignment]
    print("[exec_gets_devnull_stdin_and_is_killed_on_cancel] OK")


def _agent(root: Path) -> Any:
    ws, scratch = root / "ws", root / "sess" / "agents" / "a1"
    ws.mkdir(parents=True)
    scratch.mkdir(parents=True)
    return SimpleNamespace(name="Dev", workspace_dir=str(ws), scratch_dir=str(scratch))


async def test_a_background_server_doesnt_hold_the_call(tmp_path: Path) -> None:
    """`npm run dev & curl ...`: the snippet exits, the server it left holds
    its output open -- the call waited to the timeout and said TIMEOUT. Now
    it's stopped after a moment, and the real exit code comes back."""
    saved = CONFIG.exec_timeout_seconds
    object.__setattr__(CONFIG, "exec_timeout_seconds", 40)
    try:
        code = (
            "import subprocess, sys\n"
            "subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
            "print('server started')\n"
        )
        start = time.monotonic()
        out = await work._exec_code(
            _agent(tmp_path), {"language": "python", "code": code}
        )
        took = time.monotonic() - start
    finally:
        object.__setattr__(CONFIG, "exec_timeout_seconds", saved)
    assert took < 20, (took, out)
    assert "exit_code=0" in out and "server started" in out, out
    assert "running in the background" in out and "TIMEOUT" not in out, out
    print("[a_background_server_doesnt_hold_the_call] OK")


async def test_escaped_processes_end_with_the_call(tmp_path: Path) -> None:
    """`setsid` left the process group, and outlived the call."""
    if not sys.platform.startswith("linux"):
        print("[escaped_processes_end_with_the_call] skipped (Linux: /proc)")
        return
    pid_file = tmp_path / "pid"
    code = (
        "import subprocess, sys\n"
        "p = subprocess.Popen(['sleep', '60'], start_new_session=True,\n"
        "                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)\n"
        f"open({str(pid_file)!r}, 'w').write(str(p.pid))\n"
    )
    out = await work._exec_code(_agent(tmp_path), {"language": "python", "code": code})
    assert "exit_code=0" in out, out
    pid = int(pid_file.read_text())
    for _ in range(50):
        try:
            state = Path(f"/proc/{pid}/stat").read_text().split()[2]
        except OSError:
            break  # gone
        if state == "Z":
            break  # killed (a zombie until its new parent reaps it)
        await asyncio.sleep(0.1)
    else:
        raise AssertionError(f"pid {pid} outlived the call")
    print("[escaped_processes_end_with_the_call] OK")


async def _async_tests(root: Path) -> None:
    await test_exec_code_can_read_workspace_via_env_var(root / "exec-code-can")
    await test_exec_workspace_runs_with_workspace_cwd(root / "exec-workspace-runs")
    await test_exec_workspace_errors_when_no_workspace(root / "exec-workspace-errors")
    await test_long_snippets_run_from_a_file()
    await test_exec_output_is_capped()
    await test_python_snippets_print_unicode()
    await test_exec_code_uses_start_new_session_on_posix(root / "exec-code-uses")
    await test_exec_code_timeout_kills_cleanly(root / "exec-code-timeout")
    await test_exec_gets_devnull_stdin_and_is_killed_on_cancel()
    await test_a_background_server_doesnt_hold_the_call(root / "bg")
    await test_escaped_processes_end_with_the_call(root / "escaped")


def main() -> int:
    root = Path(tempfile.mkdtemp(prefix="tg-snippets-"))
    for name in (
        "scrubbed-env-exposes",
        "exec-code-can",
        "exec-workspace-runs",
        "exec-workspace-errors",
        "exec-code-uses",
        "exec-code-timeout",
        "bg",
        "escaped",
    ):
        (root / name).mkdir()
    asyncio.run(_async_tests(root))
    test_scrubbed_env_exposes_workspace_and_scratch(root / "scrubbed-env-exposes")
    test_exec_workspace_is_worker_only()
    test_kill_proc_tree_handles_dead_pid()
    print("All snippet tests passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
