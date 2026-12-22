"""Replaying a saved session's harness refusals against the current code.

Tests use a scripted model, so a harness check that refuses what a real model
says correctly goes unnoticed until someone reads a live session's log (the
`complete` validator refused 29 correct reports in two live runs). `check_session`
walks every agent's saved history, finds the tool replies the harness itself
wrote (a refusal, a bad-arguments error, an unknown tool, a refused path ...),
sorts them into kinds, and for the kinds whose verdict depends only on the
call's own input re-runs the current check on that input:

  - `complete_missing_files`: the report's claimed files against the project
    folder and the agent's scratch as they are now (a file written after the
    refusal also makes it pass: the folder is not rewound);
  - `complete_placeholder`: the report text against the placeholder pattern;
  - `bad_args_schema`: the arguments fitted to the tool's schema again;
  - `unknown_tool`: whether the role has the tool now.

The rest (unread mail, someone still answering, nothing in `release/`, an
overwrite of a file not read, a path that isn't there ...) depends on state the history doesn't hold:
they're counted and listed, not re-run. (Unparseable argument text isn't
kept either: a failed call is stored as `{}`, the refusal quotes 300 characters.)

Read-only: it reads `state.json`, the agents' heads and journals as `--stats`
and `--tree` do, takes no lock (a save only ever adds files and moves
`state.json`; a journal is read up to its committed size), and writes nothing.
It calls no model.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.table import Table
from rich.text import Text

from taskgenie import terminal
from taskgenie.agent import (
    _PLACEHOLDER_REPORT,
    _as_text,
    _claimed_paths,
    _fit_args,
    _in_workspace,
)
from taskgenie.session import Session
from taskgenie.tools.registry import REGISTRY

# Kinds the current code can judge again from the call alone.
RERUN_KINDS = (
    "complete_missing_files",
    "complete_placeholder",
    "bad_args_schema",
    "unknown_tool",
)

STILL_REFUSED = "refused"
NOW_PASSES = "passes"

_EXCERPT = 160


@dataclass
class Finding:
    """One harness reply in one agent's history."""

    agent_id: str
    agent: str
    role: str
    index: int  # the reply's position in the agent's history
    turn: int  # assistant turns up to it (1-based)
    tool: str
    kind: str
    excerpt: str
    # None: not re-run; else STILL_REFUSED / NOW_PASSES.
    rerun: str | None = None
    detail: str = ""


@dataclass
class CheckReport:
    session_id: str
    workspace: str
    agents: int = 0
    messages: int = 0
    findings: list[Finding] = field(default_factory=list)

    def summary(self) -> list[dict[str, Any]]:
        rows: dict[str, dict[str, Any]] = {}
        for f in self.findings:
            row = rows.setdefault(
                f.kind,
                {"kind": f.kind, "count": 0, "rerun": 0, "refused": 0, "passes": 0},
            )
            row["count"] += 1
            if f.rerun is not None:
                row["rerun"] += 1
                row[f.rerun] += 1
        return sorted(rows.values(), key=lambda r: (-r["count"], r["kind"]))

    def to_json(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "workspace": self.workspace,
            "agents": self.agents,
            "messages": self.messages,
            "summary": self.summary(),
            "findings": [asdict(f) for f in self.findings],
        }


def classify(content: str) -> str | None:
    """The kind of harness reply `content` is, or None if it's an ordinary
    tool result."""
    text = content.lstrip()
    if text.startswith("[error] "):
        body = text[len("[error] ") :]
        if body.startswith("Your report names workspace files"):
            return "complete_missing_files"
        if body.startswith("Your report is "):
            return "complete_placeholder"
        if body.startswith("The workspace has files but `release/` has none"):
            return "complete_no_release"
        if body.startswith("New messages arrived while you worked"):
            return "unread_mail"
        if "still working on an answer to your message" in body:
            return "unanswered"
        if body.startswith("Work you assigned is still going on"):
            return "complete_tasks_running"
        if body.startswith("You assigned ") and "while answering" in body:
            return "reply_work"
        if body.startswith("Not sent: your last "):
            return "only_talk"
        if body.startswith("Nothing was reviewed"):
            return "review_unknown_task"
        if body.startswith("Your list is as it was"):
            return "deliverables_refused"
        if "task(s) still running" in body:
            return "ceo_tasks_running"
        return "other_error"
    if text.startswith("[tool_args_error]"):
        if text.startswith("[tool_args_error] Invalid arguments for"):
            return "bad_args_json"
        if "call was cut off at the output limit" in text:
            return "call_cut_off"
        return "bad_args_schema"
    if text.startswith("[paused] "):
        return "paused"
    if text.startswith("[unknown_tool]"):
        return "unknown_tool"
    if text.startswith(("[tool_error]", "[tool_pipeline_error]")):
        return "tool_exception"
    if text.startswith("ERROR"):
        if "haven't seen this version" in text:
            return "overwrite_unseen"
        if any(
            s in text
            for s in (
                "this regex tries too many combinations",
                "the pattern has a line break",
                "too large to search here",
                "isn't text: not searched",
            )
        ):
            return "search_refused"
        if "is a folder in that commit" in text or "restoring over it would" in text:
            return "restore_refused"
        if any(
            s in text
            for s in (
                "refused unsafe path",
                "refused to follow symlink",
                "goes through a link",
                "not a regular file",
            )
        ):
            return "path_unsafe"
        if any(
            s in text
            for s in ("does not exist", "no such file", "no folder ", "not in that")
        ):
            return "path_missing"
        if "old_text" in text:
            return "edit_failed"
        if "already exists" in text:
            return "already_exists"
        return "other_error"
    return None


def _loads(raw: Any) -> Any:
    if isinstance(raw, dict):
        return raw
    try:
        return json.loads(raw) if raw else {}
    except (TypeError, ValueError):
        return None


def _rerun(
    kind: str,
    call: dict[str, Any],
    role: str,
    base: Path,
    scratch: Path | None,
    said: str = "",
) -> tuple[str | None, str]:
    """The current verdict on a call for a re-runnable `kind`:
    (STILL_REFUSED / NOW_PASSES, detail), or (None, "") if it can't be told.
    `said`: the text of the message that made the call."""
    fn = call.get("function") or {}
    name = str(fn.get("name") or "")
    raw = fn.get("arguments")
    args = _loads(raw)
    if not isinstance(args, dict):
        return None, ""
    if name == "complete" and args.get("report") is None and said:
        args = {**args, "report": said}  # (as the agent's run loop does)
    if kind == "complete_missing_files":
        claimed = _claimed_paths(_as_text(args.get("report") or ""))
        missing = [c for c in claimed[:40] if not _in_workspace(base, c, scratch)]
        if missing:
            return STILL_REFUSED, "missing: " + ", ".join(missing[:8])
        return NOW_PASSES, f"{len(claimed)} claimed path(s), all found"
    if kind == "complete_placeholder":
        report = args.get("report")
        text = _as_text(report).strip() if report is not None else ""
        if not text or _PLACEHOLDER_REPORT.fullmatch(text):
            return STILL_REFUSED, f"report is {text!r}"
        return NOW_PASSES, ""
    if kind == "bad_args_schema":
        if REGISTRY.get(name) is None:
            return None, ""  # (an MCP server's: no server runs here)
        _fitted, problem = _fit_args(name, args)
        if problem is not None:
            return STILL_REFUSED, problem
        return NOW_PASSES, ""
    if kind == "unknown_tool":
        own = (
            REGISTRY.work_tools()
            if role == "worker"
            else REGISTRY.management_tools()
            + (REGISTRY.ceo_only_tools() if role == "ceo" else [])
        )
        if name in {t["function"]["name"] for t in own}:
            return NOW_PASSES, f"{name} is one of a {role}'s tools"
        return STILL_REFUSED, f"{name} is not a {role}'s tool"
    return None, ""


def check_agent(head: dict[str, Any], messages: list[Any], base: Path) -> list[Finding]:
    """Every harness reply in one agent's history, re-run where possible."""
    role = str(head.get("role_type") or "worker")
    scratch = Path(head["scratch_dir"]) if head.get("scratch_dir") else None
    calls: dict[str, dict[str, Any]] = {}
    said: dict[str, str] = {}  # call id -> the text it came with
    found: list[Finding] = []
    turn = 0
    for i, m in enumerate(messages):
        if not isinstance(m, dict):
            continue
        if m.get("role") == "assistant":
            turn += 1
            for tc in m.get("tool_calls") or []:
                if isinstance(tc, dict) and tc.get("id"):
                    calls[str(tc["id"])] = tc
                    said[str(tc["id"])] = _as_text(m.get("content") or "")
            continue
        content = m.get("content")
        if m.get("role") != "tool" or not isinstance(content, str):
            continue
        kind = classify(content)
        if kind is None:
            continue
        call_id = str(m.get("tool_call_id"))
        call = calls.get(call_id, {})
        tool = str((call.get("function") or {}).get("name") or "?")
        verdict, detail = _rerun(kind, call, role, base, scratch, said.get(call_id, ""))
        found.append(
            Finding(
                agent_id=str(head.get("id") or ""),
                agent=str(head.get("name") or head.get("id") or "?"),
                role=role,
                index=i,
                turn=turn,
                tool=tool,
                kind=kind,
                excerpt=" ".join(content.split())[:_EXCERPT],
                rerun=verdict,
                detail=detail,
            )
        )
    return found


def check_session(session_id: str) -> CheckReport:
    """Replay the refusals of a saved session. Raises FileNotFoundError /
    ValueError like `Session.load` for a missing or corrupt session."""
    session = Session.load(session_id, agents=False)
    base = session.project_dir
    report = CheckReport(session_id=session.session_id, workspace=str(base))
    for aid in list(session.data.agent_index) or list(session.data.agents):
        # One agent's history at a time: all of them can be hundreds of MB.
        head = session.load_agent(aid)
        if head is None:
            continue
        messages = head.get("messages") or []
        report.agents += 1
        report.messages += len(messages)
        report.findings.extend(check_agent(head, messages, base))
    return report


def render(report: CheckReport, console: Console) -> None:
    """The summary table, then a line per refusal. Agent text is printed as
    plain `Text` through `terminal.clean`, never as markup."""
    console.print(
        Text(
            f"Session {terminal.clean(report.session_id)}: {report.agents} agents, "
            f"{report.messages:,} messages, workspace {terminal.clean(report.workspace)}"
        )
    )
    if not report.findings:
        console.print(Text("No harness refusals or errors found."))
        return
    table = Table(title="Harness refusals by kind")
    table.add_column("kind")
    for col in ("count", "re-run", "still refused", "now pass"):
        table.add_column(col, justify="right")
    for row in report.summary():
        table.add_row(
            row["kind"],
            str(row["count"]),
            str(row["rerun"]) if row["kind"] in RERUN_KINDS else "-",
            str(row["refused"]) if row["kind"] in RERUN_KINDS else "-",
            str(row["passes"]) if row["kind"] in RERUN_KINDS else "-",
        )
    console.print(table)
    for f in report.findings:
        verdict = {STILL_REFUSED: "STILL REFUSED", NOW_PASSES: "NOW PASSES"}.get(
            f.rerun or "", "not re-run"
        )
        style = {"STILL REFUSED": "red", "NOW PASSES": "green"}.get(verdict, "dim")
        line = Text.assemble(
            (terminal.clean(f.agent), "bold"),
            f" ({f.role}) turn {f.turn} msg {f.index} {f.tool} ",
            (f.kind, "cyan"),
            " ",
            (verdict, style),
            "\n    ",
            (terminal.clean(f.detail or f.excerpt), "dim"),
        )
        console.print(line)
