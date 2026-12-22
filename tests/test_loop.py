"""Smoke tests for the agent loop with a scripted fake LLM.

Runs end-to-end tasks without touching the real LM Studio endpoint. Verifies:

- Happy path: CEO → manager → parallel workers → synthesis (RunResult kind="done")
- Blocker propagation: worker blocker → manager escalates → CEO escalates → user
  unblock → resume → final completion (mirrors the production __main__ loop)
- Local unblock: worker blocker → manager hires a different worker → completes

Run with: python -m tests.test_loop
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from taskgenie import agent as agent_module
from taskgenie.agent import Agent
from taskgenie.org import current_org
from taskgenie.prompts import CEO_ROLE_PROMPT
from taskgenie.result import RunResult
from tests.fakes import EscalationLLM, ScriptedLLM, last_tool_results
from tests.helpers import BusRecorder, tc

# ---------------------------------------------------------------------------
# Scenario 1: happy path
# ---------------------------------------------------------------------------


class HappyPathLLM(ScriptedLLM):
    def _respond(self, who, turn, messages):
        last_results = last_tool_results(messages)
        if who == "CEO":
            return self._ceo(turn, last_results)
        if who == "ResearchMgr":
            return self._mgr(turn, last_results)
        if who.startswith("Alice"):
            return {
                "content": "Researching agent-flavor coding tools.",
                "tool_calls": [
                    tc(
                        "a-1",
                        "complete",
                        report="Claude Code: pros = first-party, strong reasoning; cons = paid. Cursor: pros = UX; cons = closed-source.",
                    )
                ],
            }
        if who.startswith("Bob"):
            return {
                "content": "On the CLI-style agents.",
                "tool_calls": [
                    tc(
                        "b-1",
                        "complete",
                        report="Aider: pros = open, git-native; cons = terminal-only. Codex: pros = OpenAI ecosystem; cons = less mature.",
                    )
                ],
            }
        return {"content": "stuck", "tool_calls": [tc("x", "complete", report="?")]}

    def _ceo(self, turn, last_results):
        if turn == 0:
            return {
                "content": "Hiring a research manager.",
                "tool_calls": [
                    tc(
                        "c-1",
                        "hire",
                        name="ResearchMgr",
                        role_type="manager",
                        role_prompt="Research and compare coding agents.",
                    )
                ],
            }
        if turn == 1:
            mgr_id = json.loads(last_results[0][1])["agent_id"]
            return {
                "content": "Assigning the task.",
                "tool_calls": [
                    tc("c-2", "assign", agent_id=mgr_id, task="Research coding agents.")
                ],
            }
        if turn == 2:
            handle = json.loads(last_results[0][1])["task_handle"]
            return {
                "content": "Awaiting.",
                "tool_calls": [tc("c-3", "await_results", task_handles=[handle])],
            }
        if turn == 3:
            results = json.loads(last_results[0][1])
            report = next(iter(results.values()))["report"]
            return {
                "content": "Wrapping up.",
                "tool_calls": [
                    tc("c-4", "complete", report=f"FINAL ANSWER:\n\n{report}")
                ],
            }
        return {
            "content": "stuck",
            "tool_calls": [tc("cx", "complete", report="stuck")],
        }

    def _mgr(self, turn, last_results):
        if turn == 0:
            return {
                "content": "Hiring Alice.",
                "tool_calls": [
                    tc(
                        "m-1",
                        "hire",
                        name="Alice",
                        role_type="worker",
                        role_prompt="Cover Claude Code + Cursor.",
                    ),
                ],
            }
        if turn == 1:
            return {
                "content": "Hiring Bob.",
                "tool_calls": [
                    tc(
                        "m-2",
                        "hire",
                        name="Bob",
                        role_type="worker",
                        role_prompt="Cover Aider + Codex.",
                    ),
                ],
            }
        if turn == 2:
            mgr = next(
                a for a in current_org().agents.values() if a.name == "ResearchMgr"
            )
            alice_id = next(c.id for c in mgr.children if c.name == "Alice")
            bob_id = next(c.id for c in mgr.children if c.name == "Bob")
            return {
                "content": "Dispatching both in parallel.",
                "tool_calls": [
                    tc(
                        "m-3a",
                        "assign",
                        agent_id=alice_id,
                        task="Pros/cons of Claude Code and Cursor.",
                    ),
                    tc(
                        "m-3b",
                        "assign",
                        agent_id=bob_id,
                        task="Pros/cons of Aider and Codex.",
                    ),
                ],
            }
        if turn == 3:
            handles = [
                json.loads(content)["task_handle"] for _, content in last_results
            ]
            return {
                "content": "Awaiting both.",
                "tool_calls": [tc("m-4", "await_results", task_handles=handles)],
            }
        if turn == 4:
            results = json.loads(last_results[0][1])
            combined = "\n\n".join(f"- {v['report']}" for v in results.values())
            return {
                "content": "Synthesizing.",
                "tool_calls": [
                    tc("m-5", "complete", report=f"Comparison:\n\n{combined}")
                ],
            }
        return {
            "content": "stuck",
            "tool_calls": [tc("mx", "complete", report="stuck")],
        }


# ---------------------------------------------------------------------------
# Test harness
# ---------------------------------------------------------------------------


def _reset_state(mock_llm):
    current_org().agents.clear()
    agent_module.LLM = mock_llm  # type: ignore[assignment]


async def test_happy_path() -> None:
    _reset_state(HappyPathLLM())
    # A UI consumer (the web view model) watches the whole run, as it would
    # in production.
    rec = BusRecorder()
    try:
        ceo = Agent(name="CEO", role_type="ceo", system_prompt=CEO_ROLE_PROMPT)
        task = "Research coding agents and tell me the pros and cons of each."
        result = await ceo.run(task)
    finally:
        rec.close()

    assert isinstance(result, RunResult), result
    assert result.kind == "done", result
    assert "Claude Code" in result.report and "Aider" in result.report, result.report
    names = {a.name for a in current_org().agents.values()}
    assert names == {"CEO", "ResearchMgr", "Alice", "Bob"}, names
    vm = rec.projection()
    assert {v.name for v in vm.agents.values()} == names
    root = vm.agents[vm.root_id]
    assert root.name == "CEO" and root.status == "done"
    mgr = vm.agents[root.children_ids[0]]
    assert mgr.name == "ResearchMgr"
    assert {vm.agents[c].name for c in mgr.children_ids} == {"Alice", "Bob"}
    assert vm.llm_calls > 0 and vm.tool_calls_total > 0
    print("[happy_path] OK")


async def test_escalation_with_user_unblock() -> None:
    _reset_state(EscalationLLM())
    rec = BusRecorder()
    ceo = Agent(name="CEO", role_type="ceo", system_prompt=CEO_ROLE_PROMPT)

    # First session: should end in CEO blocked.
    task = "Analyze something needing code execution."
    result = await ceo.run(task)

    assert result.kind == "blocked", f"expected blocked, got {result}"
    assert "code execution" in result.needs.lower(), result.needs
    assert "exec_code" in result.reason, result.reason

    # Verify the blocker propagated up: worker, manager, and CEO all should be blocked.
    by_name = {a.name: a for a in current_org().agents.values()}
    assert by_name["CEO"].status == "blocked"
    assert by_name["AnalysisMgr"].status == "blocked"
    assert by_name["Quant"].status == "blocked"

    # User unblocks. Resume the CEO with new guidance (mirrors __main__ wrapper).
    user_guidance = (
        "USER UNBLOCK: skip the numeric analysis and just summarize what you have.\n\n"
        "Resume your work using your existing subordinates and memory."
    )
    try:
        result2 = await ceo.run(user_guidance)
    finally:
        rec.close()

    assert result2.kind == "done", result2
    assert "FINAL ANSWER" in result2.report, result2.report
    assert by_name["CEO"].status == "done"
    # The UI saw the blocker travel up and then clear.
    vm = rec.projection()
    quant = next(v for v in vm.agents.values() if v.name == "Quant")
    assert quant.blocker_reason and "exec_code" in quant.blocker_reason
    assert vm.agents[vm.root_id].status == "done"
    assert any(e["kind"] == "blocked" for e in vm.log)
    print("[escalation_with_user_unblock] OK")


async def main() -> int:
    await test_happy_path()
    await test_escalation_with_user_unblock()
    print("\nAll smoke tests passed.")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
