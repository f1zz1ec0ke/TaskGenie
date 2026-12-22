"""Running a session: the CEO's turn loop, user prompts, artifacts, resume.

`SessionRunner` drives one session (what `__main__._drive_session` used to
do): run a CEO turn, react to the result (done / question / blocked /
error), ask the user through the `PromptBroker` when input is needed, and
snapshot state at every quiescent point.

`SessionManager` owns the session lifecycle for both the one-shot CLI
(`taskgenie "task"`) and the persistent server (`taskgenie --serve`). Each
session runs on its own thread and event loop with its own `Org` (agents,
scratch and workspace roots) and SESSION_ID set, so every event it produces
is tagged with its id; the server can run several at once.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextlib
import contextvars
import hashlib
import json
import logging
import os
import re
import sys
import tempfile
import threading
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TypeVar

from rich.console import Console
from rich.text import Text

from taskgenie import stats as stats_module
from taskgenie import terminal
from taskgenie.agent import Agent, cancel_and_wait, mail_mark
from taskgenie.archivist import ARCHIVED_SUMMARY_PREFIX, PINNED_INSTRUCTION_MARKER
from taskgenie.artifacts import (
    REPORT_HTML_VERSION,
    final_snapshot,
    render_report,
    report_documents,
    write_final,
    write_output,
)
from taskgenie.config import CONFIG
from taskgenie.event_logger import JSONLEventLogger, iter_events
from taskgenie.events import BUS, SESSION_ID, Event
from taskgenie.interaction import FOLLOWUP_COMMANDS, PromptBroker
from taskgenie.live import LIVE
from taskgenie.llm import LLM
from taskgenie.narrator import StoryNarrator
from taskgenie.org import CURRENT_ORG, Org
from taskgenie.prompts import RESUMED_NOTE, ceo_prompt
from taskgenie.result import RunResult
from taskgenie.session import Session, clean_name, encode_text
from taskgenie.tools import jobs
from taskgenie.tools.registry import REGISTRY
from taskgenie.tools.work import (
    _safe_open,
    is_link,
    release_files,
    replace_safe,
    walk_files,
    zip_workspace,
)
from taskgenie.versions import WorkspaceVersions
from taskgenie.voices import usable as usable_voices

logger = logging.getLogger(__name__)


# -- messages the CEO receives ------------------------------------------------


def build_followup_message(user_text: str) -> str:
    # Kept terse on purpose: the CEO prompt's FOLLOW-UPS section already
    # explains team persistence and workspace reuse.
    return (
        f"USER FOLLOW-UP: {user_text}\n\n"
        "If this asks for new work, do it and `complete` with an updated report. If "
        "it's only a question or conversation, answer with `reply_to_user`, then "
        "`stand_by` (that keeps the report the user already has)."
    )


def build_unblock_message(user_response: str) -> str:
    return (
        f"USER UNBLOCK: {user_response}\n\n"
        "Resume your work using your existing subordinates and memory. "
        "You may hire new agents, rehire existing ones, or re-assign with "
        "the new context. Call `complete` when you have the final answer."
    )


def build_answer_message(user_answer: str) -> str:
    return (
        f"USER ANSWER: {user_answer}\n\n"
        "Apply this guidance and continue your work. Do not re-ask the same "
        "question. Call `complete` when you have the final answer."
    )


def interrupted_resume_note(ceo: Agent) -> str | None:
    """Tell a resumed CEO which subordinates were stopped mid-task.

    Running tasks don't survive a restart, so anything that was 'working'
    when the session stopped is now 'interrupted' and its task handle is
    dead. The CEO only acts on its direct reports; deeper interrupted
    agents are counted so it knows re-assigned managers have teams to
    restart.
    """
    direct = [c for c in ceo.children if c.status == "interrupted"]
    deeper = sum(
        1
        for a in ceo.org.agents.values()
        if a.status == "interrupted" and a is not ceo and a.parent is not ceo
    )
    if not direct and not deeper:
        return None
    lines = ["NOTE: the previous run was interrupted before it finished."]
    if direct:
        names = ", ".join(f"{c.name} ({c.role_type}, id {c.id})" for c in direct)
        lines.append(
            f"These direct subordinates were stopped mid-task and are now "
            f"'interrupted': {names}. Their history is intact; `assign` them "
            "again to continue. Task handles from before the interruption "
            "are no longer live."
        )
    if deeper:
        lines.append(
            f"{deeper} agent(s) further down the hierarchy were interrupted "
            "too; their managers will see this when re-assigned."
        )
    return " ".join(lines)


# -- session helpers ------------------------------------------------------------


def _stage(session: Session, ceo: Agent) -> None:
    agents = ceo.org.agents
    session.set_ceo(ceo.id)
    session.snapshot_agents(
        {aid: a.to_dict() for aid, a in agents.items()},
        {aid: a.save_fingerprint() for aid, a in agents.items()},
    )


def snapshot(session: Session, ceo: Agent) -> None:
    """Save the session now (blocking). Inside a running session use
    `save_snapshot`, which writes in a thread."""
    _stage(session, ceo)
    session.save()


async def save_snapshot(session: Session, ceo: Agent) -> None:
    await session.save_async(stage=lambda: _stage(session, ceo))


def workspace_file_list(session: Session) -> list[str]:
    base = session.project_dir
    if not base.exists():
        return []
    from taskgenie.tools.work import _UNLISTED_DIRS

    return [
        str(p.relative_to(base))
        for p in walk_files(base, skip_dirs=_UNLISTED_DIRS)
        if not is_link(p) and p.is_file()
    ]


def emit_json_result(
    status: str,
    session: Session | None = None,
    report: str = "",
    stats_dict: dict[str, Any] | None = None,
    error: str = "",
) -> None:
    """Print the --json result object to stdout."""
    if status == "done":
        obj: dict[str, Any] = {
            "status": "done",
            "report": report,
            "session_id": session.session_id if session else "",
            "project_dir": str(session.project_dir) if session else "",
            "stats": stats_dict or {},
            "workspace_files": workspace_file_list(session) if session else [],
        }
    else:
        obj = {"status": "error", "error": error}
    print(json.dumps(obj, indent=2, default=str), file=sys.stdout)


# Where the CEO's report goes when README.md is the team's own.
REPORT_FILE = "TASKGENIE_REPORT.md"


# The largest README.md that can be TaskGenie's (a report): a bigger one
# is the team's -- not read whole (a snippet's `truncate -s 8G README.md`
# would have had TaskGenie's memory).
README_MAX_BYTES = 8 * 1024 * 1024


def _read_plain_file(path: Path, base: Path, limit: int = README_MAX_BYTES) -> bytes:
    """A regular file's bytes, opened like an agent's read (no link, hardlink
    or pipe -- refused at once, never waited on). OSError past `limit`."""
    fd = _safe_open(path, base, os.O_RDONLY)
    try:
        chunks, total = [], 0
        while chunk := os.read(fd, 1 << 16):
            total += len(chunk)
            if total > limit:
                raise OSError(f"{path.name} is over {limit} bytes")
            chunks.append(chunk)
        return b"".join(chunks)
    finally:
        os.close(fd)


def write_project_readme(
    session: Session, report: str
) -> tuple[Path, str | None] | None:
    """Copy the CEO's report into the project dir so the user sees the
    narrative right next to the deliverables: as README.md if there's none,
    or it's the one TaskGenie wrote last (unchanged since); otherwise -- a
    worker wrote a README as a deliverable -- as TASKGENIE_REPORT.md.

    Returns (the file written, the digest of README.md if that's the one,
    for `session.data.readme_digest`), or None. Blocking: call it in a
    thread."""
    if not report:
        return None
    base = session.project_dir
    if not base.exists():
        return None
    text = (
        f"# {session.data.task}\n\n"
        f"_Generated by TaskGenie session `{session.session_id}` on "
        f"{session.data.last_saved_at}_\n\n---\n\n{report}\n"
    )
    readme = base / "README.md"
    target = readme
    # (is_link counts what it can't inspect -- a missing file too -- as a link.)
    if os.path.lexists(readme) and is_link(readme):
        target = base / REPORT_FILE
    else:
        try:
            current = _read_plain_file(readme, base)
        except FileNotFoundError:
            current = None
        except OSError:
            # A pipe (read_bytes waited on it forever, holding the turn's
            # end), a hardlink: not the README TaskGenie wrote.
            current = b"not ours"
        if current is not None and (
            hashlib.sha256(current).hexdigest() != session.data.readme_digest
        ):
            target = base / REPORT_FILE
    # Replaced whole, never through a link (agents' code can change the
    # project folder while this writes): see replace_safe.
    content = encode_text(text)
    replace_safe(target, base, content)
    digest = hashlib.sha256(content).hexdigest() if target == readme else None
    return target, digest


def export_project(session: Session) -> Path:
    """Zip the project directory next to it; returns the archive path. The
    same as the web UI's export: links aren't followed out of the workspace.
    Blocking: call it in a thread."""
    project_dir = session.project_dir
    if not project_dir.exists() or not any(project_dir.iterdir()):
        raise FileNotFoundError("the project directory is empty, nothing to export")
    archive = project_dir.with_name(f"{project_dir.name}.zip")
    # A temp file of its own (two sessions exporting one project don't share
    # one), beside the project, in the projects folder itself.
    fd, name = tempfile.mkstemp(
        dir=archive.parent, prefix=f".{archive.name}.", suffix=".tmp"
    )
    tmp = Path(name)
    # Through handles, not paths: agents' code can swap the temp file for a
    # link while the zip is written (a chmod by path followed it).
    folder = os.open(archive.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
    try:
        with os.fdopen(fd, "wb") as out:
            zip_workspace(project_dir, None, out)  # (no cap, as the web UI's)
            out.flush()
            os.fchmod(out.fileno(), 0o644)
            os.fsync(out.fileno())
        os.replace(tmp.name, archive.name, src_dir_fd=folder, dst_dir_fd=folder)
    finally:
        try:
            os.unlink(tmp.name, dir_fd=folder)
        except OSError:
            pass
        os.close(folder)
    return archive


async def cancel_tree_tasks(org: Org, timeout: float = 2.0) -> None:
    """Cancel and await every in-flight task in a session's agent tree. A
    session can end at a question/blocker pause while subordinates are
    still running (pauses don't drain); they must not outlive it."""
    for _ in range(3):  # (one that had just ended may have woken for its mail)
        pending = [
            t
            for a in list(org.agents.values())
            for t in [*a.task_assignments.values(), *a.side_tasks]
            if not t.done()
        ]
        if not pending:
            return
        if not await cancel_and_wait(pending, timeout):
            return  # best-effort; a stuck child must not hang shutdown


async def reset_team(session: Session, ceo: Agent) -> int:
    """Fire every subordinate (recursively) but keep the CEO and the
    workspace. Returns how many agents were fired.

    Cancels and awaits every in-flight task in the tree first -- a manager
    paused on blocked/question leaves its own workers running.
    """
    fired_count = 0
    all_agents = list(ceo.org.agents.values())
    for agent in all_agents:
        if agent.id == ceo.id:
            continue
        if agent.status != "fired":
            agent._set_status("fired", reason="user /reset")
            fired_count += 1
    await cancel_tree_tasks(ceo.org)
    # Drop them from the org so successive resets don't grow state.json;
    # the web view keeps showing them as fired.
    for agent in all_agents:
        if agent.id != ceo.id:
            # (What they spent stays the session's: the token budget.)
            ceo.org.retired_tokens += agent.spent_tokens()
            ceo.org.agents.pop(agent.id, None)
    session.data.retired_tokens = ceo.org.retired_tokens
    ceo.children = []
    ceo.task_assignments = {}
    ceo.task_targets = {}
    # (Its unread results from a resumed team too: kept, the CEO's fact
    # sheet listed the disbanded team's tasks as unread, for good.)
    ceo._restored_results = {}
    ceo._read_results = {}
    ceo.messages.append(
        {
            "role": "user",
            "content": (
                "USER COMMAND: /reset. Your previous team has been disbanded. "
                "The workspace files persist (call `list_workspace` to see). "
                "Treat the next task as a fresh start, but the workspace is "
                "available as context."
            ),
        }
    )
    session.mark_reset(fired_count)
    return fired_count


def _run_session_thread(
    active: ActiveSession, main: Callable[[], Awaitable[int]]
) -> None:
    """A session's thread: its own event loop, running `main` to the end."""
    code: int | None = None

    async def guarded() -> int | None:
        current = asyncio.current_task()
        assert current is not None
        active._claim_task(current)
        try:
            return await main()
        finally:
            await LLM.close_loop_client()

    try:
        with asyncio.Runner() as runner:
            active.loop = runner.get_loop()
            code = runner.run(guarded())
    except asyncio.CancelledError:
        code = None  # stopped before it could save (cancelled at once)
    except BaseException:
        logger.exception("session %s's thread failed", active.session_id)
        code = None
    finally:
        if not active.finished.done():
            active.finished.set_result(code)


def activate(session: Session) -> Org:
    """Make a fresh org for `session` the current one, and tag every event
    produced from here on (in this task and the tasks it creates) with the
    session's id. Context variables: other sessions' tasks are unaffected."""
    org = Org(
        session.session_id,
        scratch_root=str(session.scratch_root),
        workspace_root=str(session.project_dir),
    )
    org.retired_tokens = session.data.retired_tokens
    # Tagged first: if what follows fails (the project folder can't be
    # made), the crash it reports reaches the UI -- untagged, the hub
    # dropped it, and the tab showed nothing.
    CURRENT_ORG.set(org)
    SESSION_ID.set(session.session_id)
    session.project_dir.mkdir(parents=True, exist_ok=True)
    org.versions = WorkspaceVersions.open(session.project_dir)
    if org.versions is not None:
        with contextlib.suppress(RuntimeError):  # (no loop: a CLI helper)
            org.versions.begin()
    return org


def current_tool_diff(session: Session) -> str | None:
    return session.diff_tools_against(
        REGISTRY.signature("management"),
        REGISTRY.signature("work"),
        REGISTRY.signature("ceo"),
    )


# -- resume planning ----------------------------------------------------------------


@dataclass
class ResumePlan:
    """What a resumed session is waiting on.

    kind:
      question -- paused on a CEO question; ask it again.
      replay   -- stopped during a turn the CEO's saved history doesn't
                  have yet; send that turn's message again.
      blocker  -- paused on a blocker, or interrupted mid-run; ask for
                  guidance to continue.
      followup -- finished, abandoned or errored; offer a follow-up.
    """

    kind: str
    data: dict[str, Any] = field(default_factory=dict)
    tool_diff: str | None = None


def _has_turn(message: dict[str, Any], pending: str) -> bool:
    """Whether a saved message is the turn's: the message as sent, or a
    compaction's summary pinning it verbatim. (Any message containing it
    counted: a turn "yes" was found in the first message with a yes.)"""
    if message.get("role") != "user":
        return False
    content = str(message.get("content", ""))
    if content == pending:
        return True
    if (
        content.startswith(ARCHIVED_SUMMARY_PREFIX)
        and PINNED_INSTRUCTION_MARKER in content
    ):
        return content.split(PINNED_INSTRUCTION_MARKER, 1)[1].strip() == pending.strip()
    return False


def plan_resume(session: Session) -> ResumePlan:
    history = session.data.history
    # Pauses before the most recent resolution (answer, unblock, done, ...)
    # were already handled; only a pause after it is current.
    resolved_idx = -1
    for i, h in enumerate(history):
        if h["kind"] in (
            "answer",
            "unblock",
            "done",
            "standby",
            "followup",
            "abandoned",
            "error",
        ):
            resolved_idx = i
    last_pause = next(
        (
            h
            for h in reversed(history[resolved_idx + 1 :])
            if h["kind"] in ("blocker", "question")
        ),
        None,
    )
    tool_diff = current_tool_diff(session)
    if last_pause and last_pause["kind"] == "question":
        payload = last_pause.get("payload", {}) or {}
        return ResumePlan(
            "question",
            {
                "question": payload.get("question", ""),
                "options": payload.get("options", []) or [],
                "context": payload.get("context", ""),
                "resumed": True,
            },
            tool_diff,
        )
    status = session.data.status
    if status == "done":
        last_done = next((h for h in reversed(history) if h["kind"] == "done"), None)
        return ResumePlan(
            "followup",
            {
                "title": "Session was completed",
                "notice": "This session finished. Give a follow-up task to extend "
                "or refine the work, or end it.",
                "report": (last_done or {}).get("text", ""),
                "resumed": True,
            },
            tool_diff,
        )
    if status in ("abandoned", "error"):
        last_terminal = next(
            (h for h in reversed(history) if h["kind"] in ("error", "abandoned")), None
        )
        detail = (last_terminal or {}).get("text", "")
        return ResumePlan(
            "followup",
            {
                "title": (
                    "Session previously errored"
                    if status == "error"
                    else "Session was abandoned"
                ),
                "notice": "Give a follow-up task to pick the work back up, or end it.",
                "error": detail if status == "error" else "",
                "resumed": True,
            },
            tool_diff,
        )
    pending = session.data.pending_turn
    if status == "running" and pending:
        # The session stopped during a turn. If the CEO's saved history
        # doesn't have that turn's message yet (it stopped before the next
        # save), send it again rather than asking the user to "continue".
        ceo = session.data.agents.get(session.data.ceo_id or "") or {}
        messages = ceo.get("messages", [])
        at = session.data.pending_turn_at
        compactions = int((ceo.get("compaction_stats") or {}).get("count", 0) or 0)
        compacted = compactions != session.data.pending_turn_compactions
        # From where it was to go -- or, compacted during the turn,
        # anywhere: the summary (at index 2) pins it, or it's among the
        # recent messages kept, wherever they are now.
        since = (
            messages[at:]
            if at is not None and at <= len(messages) and not compacted
            else messages
        )
        if not any(_has_turn(m, pending) for m in since):
            return ResumePlan(
                "replay", {"message": pending, "resumed": True}, tool_diff
            )
    payload = (last_pause or {}).get("payload", {}) or {}
    return ResumePlan(
        "blocker",
        {
            "reason": payload.get("reason")
            or "The session stopped before it finished (it was interrupted).",
            "needs": payload.get("needs")
            or "Guidance to resume (or just say continue).",
            "partial_progress": payload.get("partial_progress", ""),
            "resumed": True,
        },
        tool_diff,
    )


# -- pausing in place -------------------------------------------------------------------


def paused_runs(org: Org, ceo: Agent) -> dict[str, dict[str, Any]] | None:
    """Where each running agent of a paused session is (see
    `SessionData.paused_runs`), or None if one isn't settled yet. An agent
    answering a message (a reply run) isn't kept: its run ends with the
    process, as before."""
    runs: dict[str, dict[str, Any]] = {}
    for a in list(org.agents.values()):
        if not a._busy() or a._run_answering:
            continue
        if a.waiting_on:
            mode = "waiting"
        elif a._held:
            mode = "active"
        else:
            return None
        if a is ceo:
            handle = "ceo"
        else:
            parent = a.parent
            handle = next(
                (
                    h
                    for h, t in (parent.task_assignments.items() if parent else ())
                    if not t.done() and parent and parent.task_targets.get(h) == a.id
                ),
                "",
            )
            if not handle:
                continue
        entry: dict[str, Any] = {
            "mode": mode,
            "task": a.current_task,
            "at": len(a.messages),
            "handle": handle,
        }
        results = a._undelivered_results()
        if results:
            entry["results"] = results
        runs[a.id] = entry
    return runs


def reattach_paused_runs(session: Session, ceo: Agent) -> dict[str, Any] | None:
    """A paused session resumed after a restart: every agent that was
    running at the pause runs again where it was, under its manager's same
    task handle -- one that was waiting waits again, one between turns is
    told to continue. Returns the CEO's (its turn is the runner's), or None
    if it wasn't running. An agent whose history doesn't match, or whose
    manager was running and didn't come back, stays interrupted (resumed the
    usual way). (A manager that wasn't running -- blocked, its workers still
    at it -- has its workers back as it had them.)"""
    runs = session.data.paused_runs or {}
    session.data.paused_runs = None
    org = ceo.org
    back: set[str] = set()
    ceo_entry: dict[str, Any] | None = None
    loop = asyncio.get_running_loop()
    for aid, entry in sorted(
        runs.items(), key=lambda kv: getattr(org.agents.get(kv[0]), "depth", 0)
    ):
        agent = org.agents.get(aid)
        if agent is None or agent.status == "fired" or not isinstance(entry, dict):
            continue
        handle = str(entry.get("handle") or "")
        parent = agent.parent
        if agent is not ceo and (
            parent is None
            or (parent is not ceo and parent.id in runs and parent.id not in back)
            or parent.task_targets.get(handle) != agent.id
        ):
            continue
        waits = agent.restore_paused_history(entry.get("at"))
        if waits is None:
            continue
        for h, payload in (entry.get("results") or {}).items():
            agent._restored_results.setdefault(h, payload)
        task = str(entry.get("task") or "")
        if agent is ceo:
            ceo_entry = {
                "task": task,
                "waits": waits,
                "note": None if waits else RESUMED_NOTE,
            }
            continue
        assert parent is not None
        run = loop.create_task(
            agent.resume_paused(task, waits, None if waits else RESUMED_NOTE),
            name=handle,
        )
        agent._own_run(run)
        run.add_done_callback(parent._child_finished)
        parent.task_assignments[handle] = run
        parent._items_changed(parent.deliverables.resumed(handle))
        back.add(aid)
    return ceo_entry


# -- the runner ------------------------------------------------------------------------


@dataclass
class RunOptions:
    headless: bool = False
    json_output: bool = False
    extra_output: Path | None = None


# How long the CEO's next turn waits for the answer it's giving a manager.
_CEO_ANSWER_SECONDS = 30.0
# The autosave looks at least this often whether it's been changed.
_AUTOSAVE_STEP_SECONDS = 5.0


class SessionRunner:
    def __init__(
        self,
        session: Session,
        ceo: Agent,
        *,
        broker: PromptBroker | None,
        console: Console,
        event_logger: JSONLEventLogger | None,
        options: RunOptions,
        on_closing: Callable[[], None] | None = None,
    ) -> None:
        self.session = session
        self.ceo = ceo
        self.broker = broker
        self.console = console
        self.event_logger = event_logger
        # The session's stats, fed the log's new rows each turn (_stats).
        self._stats_acc: stats_module.StatsAccumulator | None = None
        self.options = options
        # Where its log was when this run began (_ceo_replies).
        self._log_start = 0
        # Ending (see _close). What its cancelling leaves isn't where a
        # paused session's agents were (`paused_runs`), so it isn't saved as
        # that.
        self._stopping = False
        self._on_closing = on_closing
        if ceo.org.versions is not None:
            ceo.org.versions.on_trouble = self._history_trouble
        ceo.org.on_name = self._name_from_ceo
        self._saves: set[asyncio.Task[bool]] = set()  # (kept from the collector)

    def _name_from_ceo(self, name: str) -> str:
        """The CEO names the session (`name_session`): what it's told."""
        data = self.session.data
        if data.named_by == "user":
            return f'The user named this session "{data.name}": it keeps that name.'
        try:
            return f'This session is now named "{self._name(name, "ceo")}".'
        except ValueError as e:
            return f"ERROR: {e}. Call it again with a short title."

    def rename(self, name: str) -> str:
        """The user's name for the session (on its loop); returns it as
        kept. ValueError if it's empty."""
        name = self._name(name, "user")
        # Now: an autosave waits for an agent to change.
        save = asyncio.get_running_loop().create_task(self._save(), name="save-name")
        self._saves.add(save)
        save.add_done_callback(self._saves.discard)
        return name

    def _name(self, name: str, by: str) -> str:
        data = self.session.data
        data.name, data.named_by = clean_name(name), by
        self._publish("session", name=data.name, named_by=by)
        return data.name

    def _history_trouble(self, text: str, failing: bool) -> None:
        self.notice(text, "warn" if failing else "info")

    # -- publishing ----------------------------------------------------------

    def _publish(self, kind: str, **data: Any) -> None:
        BUS.publish(Event(kind, "session", "Session", data=data))  # type: ignore[arg-type]

    def phase(self, phase: str, **detail: Any) -> None:
        self._publish(
            "session",
            phase=phase,
            session_id=self.session.session_id,
            task=self.session.data.task,
            project_dir=str(self.session.project_dir),
            started_at=self.session.data.started_at,
            **detail,
        )

    def _close(self) -> None:
        """The session is over: nobody reads what's sent to it from here on.
        Said before the last save is staged, so a message is either in that
        save or refused (`ActiveSession.call`) -- never dropped."""
        if self._stopping:
            return
        self._stopping = True
        if self._on_closing is not None:
            self._on_closing()

    async def _save(self) -> bool:
        """Save the session. A failure (a full disk, a file held open) is
        reported, not fatal: nothing is marked saved, so the next save
        writes it all again. Returns whether it was saved."""
        org = self.ceo.org
        data = self.session.data
        before = data.paused_runs
        if not org.holding:
            data.paused_runs = None
        elif not self._stopping:
            runs = paused_runs(org, self.ceo)
            if runs is not None:
                data.paused_runs = runs
        try:
            await save_snapshot(self.session, self.ceo)
        except OSError as e:
            data.paused_runs = before  # (what _watch_hold compares with)
            logger.warning("saving %s failed", self.session.session_id, exc_info=True)
            self.notice(
                f"Couldn't save the session ({e}); will retry at the next save.", "warn"
            )
            return False
        return True

    def notice(self, text: str, level: str = "info") -> None:
        self._publish("session", notice=text, level=level)
        if not self.options.headless:
            # (Can carry agent text, or the user's: a /retry's follow-up.)
            self.console.print(
                Text(terminal.clean(text), style="yellow" if level == "warn" else "dim")
            )

    def _err(self, text: str) -> None:
        # Often carries agent text (a question, a blocker's reason).
        print(terminal.clean(text), file=sys.stderr)

    # -- main loop -------------------------------------------------------------

    async def run(
        self, message: str | None = None, plan: ResumePlan | None = None
    ) -> int:
        """Drive the session until it ends. Returns the CLI exit code:
        0 done / ended, 1 error, 2 abandoned / needs input in headless mode,
        130 interrupted."""
        with contextlib.suppress(FileNotFoundError):
            self._log_start = self.session.events_path.stat().st_size
        autosave = asyncio.create_task(self._autosave(), name="autosave")
        try:
            return await self._run(message, plan)
        except (KeyboardInterrupt, asyncio.CancelledError):
            self._close()
            # On Python 3.11+ asyncio.Runner turns SIGINT into a cancel of
            # the main task; either way, snapshot so --resume works.
            if self.options.headless:
                self._err("interrupted")
            else:
                self.console.print("[yellow]interrupted[/]")
            await self._save()
            self.phase("interrupted")
            if self.options.json_output:
                emit_json_result("error", error="interrupted")
            return 130
        finally:
            self._close()
            try:
                autosave.cancel()
                await asyncio.gather(autosave, return_exceptions=True)
                await cancel_tree_tasks(self.ceo.org)
                await asyncio.gather(*self._saves, return_exceptions=True)
            finally:
                # Save once more now that nothing is running: subordinates that
                # were still working under a question/blocker pause are only
                # 'interrupted' (with their tool batches sealed) after the
                # cancel above, and anything done at the last prompt (a fire, a
                # message) happened after the turn's own save. (In a `finally`:
                # a Stop landing on the waits above mustn't skip it.)
                try:
                    await self._save()
                except Exception:
                    logger.warning("final session save failed", exc_info=True)

    async def _run(self, message: str | None, plan: ResumePlan | None) -> int:
        in_place: dict[str, Any] | None = None
        if plan is not None and plan.tool_diff:
            # (For the user: each agent is told of its own, Agent._tell_tools.)
            self.notice(plan.tool_diff)
        if plan is not None and self.session.data.paused_runs:
            # Paused, then stopped (an update): everyone where they were.
            in_place = reattach_paused_runs(self.session, self.ceo)
            self.notice(
                "Resumed where the pause left it: agents that were working go on, "
                "those that were waiting wait again."
            )
            await self._save()
        if in_place is not None:
            pass
        elif plan is not None:
            resolved = await self._resolve_resume(plan)
            if resolved is None:
                self.phase("ended", outcome="resume cancelled")
                return 0
            message = resolved
        else:
            # A new session: its task opens the conversation.
            self._publish("chat", role="user", text=message, prompt_kind="task")

        while True:
            if in_place is not None:
                result = await self._run_ceo_in_place(in_place)
                in_place = None
            else:
                assert message is not None
                result = await self._run_ceo(message)
            # The question / blocker (if that's how the turn ended) is in the
            # chat from here on: an answer is sent after this.
            turn_ended_at = mail_mark()
            if result.kind in ("done", "standby", "error", "exhausted"):
                # The turn's work is over: nothing in the team may keep
                # running (a blocked manager's workers, say, after the CEO
                # routed around it) -- using model slots and writing to the
                # workspace after the report. Pauses (question / blocker)
                # keep the team going: the CEO picks up where it was.
                await cancel_tree_tasks(self.ceo.org)

            if result.kind == "done":
                code = await self._finish_done_turn(result)
                if code is not None:
                    return code
                nxt = await self._followup_loop(
                    {"report": result.report or "", "title": "Done: your turn"}
                )
                if nxt is None:
                    self.phase("ended", outcome="done")
                    self._resume_hint()
                    return 0
                self.session.mark_followup(nxt)
                message = build_followup_message(nxt)
                self._stage_turn(message)
                await self._save()
                continue

            if result.kind == "standby":
                # A conversational turn: no new report, no artifacts.
                self.session.mark_standby(result.report)
                await self._save()
                if self.options.headless:
                    return await self._finish_headless_standby(result)
                nxt = await self._followup_loop({"title": "Your turn"})
                if nxt is None:
                    self.phase("ended", outcome="done")
                    self._resume_hint()
                    return 0
                self.session.mark_followup(nxt)
                message = build_followup_message(nxt)
                self._stage_turn(message)
                await self._save()
                continue

            if result.kind == "question":
                self.session.mark_question(
                    {
                        "question": result.question,
                        "options": result.options,
                        "context": result.context,
                    }
                )
                await self._save()
                if self.options.headless:
                    return self._headless_needs_input(
                        f"CEO asked a question (not supported in headless mode): "
                        f"{result.question}"
                    )
                self.phase("asking")
                # Its team goes on, and may need it before the user answers.
                self.ceo.wake_for_mail()
                # Typed in the chat after the question showed up but before
                # this prompt opened (it waits for the save): the answer.
                answer = self._take_parked_messages(since=turn_ended_at)
                if answer is None:
                    answer = await self._ask(
                        "question",
                        {
                            "question": result.question,
                            "options": list(result.options),
                            "context": result.context,
                        },
                    )
                if answer is None:
                    return await self._abandon(result.partial_progress)
                self.session.mark_answer(answer)
                message = build_answer_message(answer)
                self._stage_turn(message)
                await self._save()
                continue

            if result.kind == "blocked":
                self.session.mark_blocked(
                    {
                        "reason": result.reason,
                        "needs": result.needs,
                        "partial_progress": result.partial_progress,
                    }
                )
                await self._save()
                if self.options.headless:
                    return self._headless_needs_input(
                        f"CEO is blocked: {result.reason or '(no reason)'} "
                        f"| needs: {result.needs or '(none)'}"
                    )
                self.phase("blocked")
                self.ceo.wake_for_mail()
                guidance = self._take_parked_messages(since=turn_ended_at)
                if guidance is None:
                    guidance = await self._ask(
                        "blocker",
                        {
                            "reason": result.reason,
                            "needs": result.needs,
                            "partial_progress": result.partial_progress,
                        },
                    )
                if guidance is None:
                    return await self._abandon(result.partial_progress)
                self.session.mark_unblock(guidance)
                message = build_unblock_message(guidance)
                self._stage_turn(message)
                await self._save()
                continue

            # exhausted / error
            error = result.error or result.kind or "(unknown)"
            self.session.mark_error(error)
            await self._save()
            if self.options.json_output:
                emit_json_result("error", error=error)
            if self.options.headless:
                self._err(f"error: {result.kind}: {error}")
                return 1
            self.console.print(
                Text(terminal.clean(f"{result.kind.upper()}: {error}"), style="red"),
            )
            nxt = await self._followup_loop(
                {"error": error, "title": f"Run ended: {result.kind}"},
                phase="error",
            )
            if nxt is None:
                self.phase("ended", outcome="error")
                self._resume_hint()
                return 1
            self.session.mark_followup(nxt)
            message = build_followup_message(nxt)
            self._stage_turn(message)
            await self._save()

    def _stage_turn(self, message: str) -> None:
        """Record the CEO's next turn -- its message, where in the CEO's
        history it will be (a resume looks there, not anywhere: a second
        "yes" was found in the first), and the compactions so far -- for the
        next save: a crash or a Stop before the turn's end then resumes with
        it, instead of losing what the user said."""
        self.session.data.pending_turn = message
        self.session.data.pending_turn_at = len(self.ceo.messages)
        self.session.data.pending_turn_compactions = int(
            self.ceo.compaction_stats["count"]
        )

    async def _run_ceo(self, message: str) -> RunResult:
        self.phase("running")
        # Saved before the turn starts (the first save of a new session) --
        # unless it was, with the input it answers (_stage_turn's callers).
        data = self.session.data
        while True:
            # (It may be answering a manager: then its turn starts after.)
            await self.ceo.finish_answering(_CEO_ANSWER_SECONDS)
            if data.pending_turn == message and data.pending_turn_at == len(
                self.ceo.messages
            ):
                break
            self._stage_turn(message)
            await self._save()
        ceo_task = asyncio.create_task(self.ceo.run(message), name="ceo")
        self.ceo._own_run(ceo_task)
        try:
            result = await ceo_task
            self.session.data.pending_turn = None  # its outcome is saved next
            return result
        finally:
            if not ceo_task.done():
                ceo_task.cancel()
                await asyncio.gather(ceo_task, return_exceptions=True)

    async def _run_ceo_in_place(self, entry: dict[str, Any]) -> RunResult:
        """The CEO's turn, resumed where the session's pause left it (its
        message is the turn's, staged and saved before)."""
        self.phase("running")
        ceo_task = asyncio.create_task(
            self.ceo.resume_paused(entry["task"], entry["waits"], entry["note"]),
            name="ceo",
        )
        self.ceo._own_run(ceo_task)
        try:
            result = await ceo_task
            self.session.data.pending_turn = None  # its outcome is saved next
            return result
        finally:
            if not ceo_task.done():
                ceo_task.cancel()
                await asyncio.gather(ceo_task, return_exceptions=True)

    async def _autosave(self) -> None:
        """Save every TASKGENIE_AUTOSAVE_SECONDS for the session's whole
        life when an agent changed: during a CEO turn, and while the CEO
        waits on a question or blocker (its team keeps working then).
        Agents mid-turn load back as 'interrupted' with their open tool
        calls sealed (Agent.bulk_load), the same as after Ctrl+C."""
        since = time.monotonic()
        while True:
            # (In steps: it may be changed, or switched off (0), meanwhile.)
            step = CONFIG.autosave_seconds or _AUTOSAVE_STEP_SECONDS
            await asyncio.sleep(min(step, _AUTOSAVE_STEP_SECONDS))
            every = CONFIG.autosave_seconds
            if every > 0 and time.monotonic() - since >= every:
                if self.session.has_unsaved_agents(self.ceo.org.agents):
                    await self._save()
                since = time.monotonic()

    async def _ask(self, kind: str, data: dict[str, Any]) -> str | None:
        assert self.broker is not None, "interactive prompt without a broker"
        return await self.broker.ask(kind, data)  # type: ignore[arg-type]

    async def _finish_done_turn(self, result: RunResult) -> int | None:
        """Record a finished turn. Returns an exit code when the run should
        end here (headless / --json), else None to continue to follow-ups."""
        report = result.report or ""
        self.session.mark_done(report)
        readme: Path | None = None
        try:
            written = await asyncio.to_thread(
                write_project_readme, self.session, report
            )
            if written is not None:
                readme, digest = written
                if digest is not None:
                    self.session.data.readme_digest = digest
        except OSError as e:
            # (Windows: something has README.md open -- a download, a
            # virus scan.) The turn still finished: say so, carry on.
            self.notice(f"Couldn't write the project's README.md ({e}).", "warn")
        # With the README's digest: saved before it, a crash in between lost
        # it, and the next turn took TaskGenie's own README for the team's.
        await self._save()
        stats = await self._stats()  # once per turn, for the artifacts and the panel
        stats_dict = stats_module.to_dict(stats) if stats is not None else None
        paths = await self._write_artifacts(report, stats_dict)
        # Rendered here, in a thread, once: the web UI's loop (every
        # session's view) stalled seconds on a long report.
        report_html, excerpt_html = await asyncio.to_thread(render_report, report)
        has_release = await asyncio.to_thread(release_files, self.session.project_dir)
        self._publish(
            "report",
            release=has_release,
            report=report,
            report_html=report_html,
            excerpt_html=excerpt_html,
            html_v=REPORT_HTML_VERSION,
            artifacts={k: str(v) for k, v in paths.items()},
            readme=str(readme) if readme else None,
            ts=time.time(),
        )

        if self.options.headless:
            return self._print_headless(report, stats_dict)

        terminal.print_report(self.console, report)
        if stats is not None:
            self.console.print(stats_module.render_panel(stats))
        await asyncio.to_thread(
            terminal.print_workspace, self.console, self.session.project_dir
        )
        if has_release:
            terminal.print_release(self.console, self.session.project_dir)
        if paths:
            terminal.print_artifacts(self.console, paths, readme)
        self.console.print(
            Text(f"Session saved as {self.session.session_id}", style="dim")
        )
        return None

    async def _write_artifacts(
        self, report: str, stats_dict: dict[str, Any] | None, final: bool = True
    ) -> dict[str, Path]:
        """final.{md,html,json} (`final`) and the copy --output asked for;
        what was written, by format. A failure is reported, no more: it must
        not fail a finished run."""
        paths: dict[str, Path] = {}
        output = self.options.extra_output
        try:
            # In threads: rendering and writing a long report would hold up
            # the session's agents.
            docs = await asyncio.to_thread(
                report_documents,
                self.session,
                final_snapshot(self.ceo),  # read here, on the agents' loop
                report,
                stats_dict,
            )
            if final:
                paths.update(await asyncio.to_thread(write_final, self.session, docs))
            if output is not None:
                paths["extra"] = await asyncio.to_thread(write_output, output, docs)
        except Exception as e:  # noqa: BLE001 -- reported, see above
            if self.options.headless:
                self._err(f"warning: failed to write artifacts: {e}")
            else:
                self.console.print(
                    Text(terminal.clean(f"Failed to write artifacts: {e}"), style="red")
                )
        return paths

    def _print_headless(self, report: str, stats_dict: dict[str, Any] | None) -> int:
        """A finished headless run's result, on stdout. Returns its exit code."""
        if self.options.json_output:
            emit_json_result(
                "done", session=self.session, report=report, stats_dict=stats_dict
            )
            return 0
        self._err(f"done: session {self.session.session_id}")
        # (Agent text: no control characters reach the terminal.)
        print(terminal.clean(report) or "(no answer)", file=sys.stdout)
        return 0

    async def _finish_headless_standby(self, result: RunResult) -> int:
        """A headless run whose CEO only talked (`reply_to_user`, then
        `stand_by`): what it told the user is the result. The session keeps
        the report it had, if any (no final.*)."""
        said: list[str] = []
        if self.event_logger is not None:
            # From the log, not its history: a compaction may have taken it.
            await self.event_logger.drain(timeout=10)
            said = await asyncio.to_thread(self._ceo_replies)
        text = "\n\n".join(said) or result.report
        stats = await self._stats()
        stats_dict = stats_module.to_dict(stats) if stats is not None else None
        if self.options.extra_output is not None:
            await self._write_artifacts(text, stats_dict, final=False)
        return self._print_headless(text, stats_dict)

    def _ceo_replies(self) -> list[str]:
        """What the CEO told the user in this run, in order. Reads the log:
        call it in a thread."""
        return [
            str((row.get("data") or {}).get("text") or "")
            for _end, row in iter_events(self.session.events_path, self._log_start)
            if row.get("kind") == "chat" and row.get("agent_id") == self.ceo.id
        ]

    async def _followup_loop(
        self,
        data: dict[str, Any],
        phase: str = "awaiting_followup",
    ) -> str | None:
        """Ask for the next follow-up, handling session commands in place.
        Returns the follow-up text, or None to end the session."""
        notice = data.get("notice", "")
        while True:
            self.phase(phase)
            reply = self._take_parked_messages()
            if reply is None:
                reply = await self._ask(
                    "followup",
                    {**data, "notice": notice, "commands": list(FOLLOWUP_COMMANDS)},
                )
            notice = ""
            if reply is None:
                return None
            text = reply.strip()
            if text == "/done":
                return None
            if text == "/retry":
                # From the session's record: also one given before a resume.
                last = next(
                    (
                        str(h.get("text") or "")
                        for h in reversed(self.session.data.history)
                        if h["kind"] == "followup"
                    ),
                    None,
                )
                if last is None:
                    notice = "No previous follow-up to retry."
                    self.notice(notice, "warn")
                    continue
                self.notice(f"/retry -- replaying: {last}")
                return last
            if text == "/reset":
                fired = await reset_team(self.session, self.ceo)
                await self._save()
                notice = (
                    f"/reset: fired {fired} subordinate agents. Workspace preserved."
                )
                self.notice(notice)
                continue
            if text == "/export":
                try:
                    archive = await asyncio.to_thread(export_project, self.session)
                    notice = f"/export: created {archive}"
                    self.notice(notice)
                except Exception as e:  # noqa: BLE001 -- an export failing must not end the session
                    notice = f"/export failed: {e}"
                    self.notice(notice, "warn")
                continue
            if text == "/status":
                terminal.print_status_tree(self.console, self.ceo)
                await self._print_stats()
                continue
            # (One word: "/workspace/app.py crashes, fix it" is a follow-up.)
            if re.fullmatch(r"/[A-Za-z]+", text):
                notice = f"Unknown command {text}. Try {', '.join(FOLLOWUP_COMMANDS)}."
                self.notice(notice, "warn")
                continue
            return text

    def _take_parked_messages(self, since: int | None = None) -> str | None:
        """What the user sent the CEO between its turn ending and this
        prompt opening (it went to the CEO's inbox, the CEO wasn't
        running): that's the follow-up they meant, not mail for later.

        `since` (a `mail_mark()`): only messages sent after it count. For a
        question or a blocker that's when it was asked: something typed while
        the CEO was still working ("how's it going?") isn't the answer -- it
        stays mail, and the CEO reads it with the answer."""

        def typed(m: dict[str, Any]) -> bool:
            if m.get("from_id") or m.get("notice"):
                return False
            return since is None or int(m.get("seq", 0)) > since

        mine = [m for m in self.ceo.inbox if typed(m)]
        if not mine:
            return None
        self.ceo.inbox = [m for m in self.ceo.inbox if not typed(m)]
        text = "\n\n".join(str(m.get("text", "")) for m in mine)
        self.ceo._emit("user_message", text=text, delivered=True)
        return text

    async def _resolve_resume(self, plan: ResumePlan) -> str | None:
        """Ask the question / guidance / follow-up a resumed session is waiting
        on and build the CEO's next message. None = nothing to do."""
        if plan.kind == "replay":
            # Nothing to ask: the interrupted turn's message is sent again
            # (with, like every resume, who in the team was interrupted).
            self.notice("Resuming the turn that was interrupted, from its message.")
            replayed = str(plan.data["message"])
            note = interrupted_resume_note(self.ceo)
            return f"{replayed}\n\n{note}" if note else replayed
        if self.options.headless:
            status = self.session.data.status
            if plan.kind == "question":
                error = "Session paused on a question; cannot resume in headless mode without user input."
            elif status == "done":
                self._err("Session already completed; nothing to resume.")
                if self.options.json_output:
                    emit_json_result("error", error="Session already completed.")
                raise _ExitCode(1)
            elif plan.kind == "followup":
                error = f"Session status is '{status}'; cannot resume in headless mode without user input."
            else:
                error = "Session is blocked; cannot resume in headless mode without user input."
            self._err(error)
            if self.options.json_output:
                emit_json_result("error", error=error)
            raise _ExitCode(2)

        message: str | None
        if plan.kind == "question":
            self.phase("asking")
            answer = await self._ask("question", plan.data)
            if answer is None:
                self.console.print("[yellow]Resume cancelled.[/]")
                return None
            self.session.mark_answer(answer)
            message = build_answer_message(answer)
        elif plan.kind == "followup":
            followup = await self._followup_loop(
                plan.data,
                phase="error" if plan.data.get("error") else "awaiting_followup",
            )
            if followup is None:
                self.console.print("[dim]Nothing changed.[/]")
                return None
            self.session.mark_followup(followup)
            message = build_followup_message(followup)
        else:
            self.phase("blocked")
            guidance = await self._ask("blocker", plan.data)
            if guidance is None:
                self.console.print("[yellow]Resume cancelled.[/]")
                return None
            self.session.mark_unblock(guidance)
            message = build_unblock_message(guidance)

        note = interrupted_resume_note(self.ceo)
        if note:
            message = f"{message}\n\n{note}"
        # Saved with the turn it leads to: a Stop or a kill during this save
        # resumed with neither the answer nor its turn -- just "interrupted".
        self._stage_turn(message)
        await self._save()
        return message

    # -- endings -------------------------------------------------------------

    async def _abandon(self, partial_progress: str) -> int:
        self.session.mark_abandoned()
        await self._save()
        self.phase("ended", outcome="abandoned")
        self.console.print("[yellow]Task abandoned (state saved).[/]")
        if partial_progress:
            self.console.print(
                Text(f"Partial progress: {terminal.clean(partial_progress)}")
            )
        self._resume_hint()
        return 2

    def _headless_needs_input(self, error: str) -> int:
        # (Saved as asking / blocked: a resume with someone there asks it.)
        self._err(error)
        if self.options.json_output:
            emit_json_result("error", error=error)
        return 2

    def _resume_hint(self) -> None:
        self.console.print(
            Text(
                f"Resume any time with: taskgenie --resume {self.session.session_id}",
                style="dim",
            )
        )

    # -- stats -----------------------------------------------------------------

    async def _stats(self) -> stats_module.RunStats | None:
        if self.event_logger is not None:
            await self.event_logger.drain()
        try:
            # In a thread, and only the rows logged since the last turn: a
            # big session's log takes seconds to go through.
            acc = self._stats_acc
            if acc is None:
                acc = self._stats_acc = stats_module.StatsAccumulator(self.ceo.id)
            path = self.session.events_path
            return await asyncio.to_thread(lambda: acc.feed_from(path).result())
        except Exception:
            logger.warning("stats computation failed", exc_info=True)
            return None

    async def _print_stats(self) -> None:
        stats = await self._stats()
        if stats is not None:
            self.console.print(stats_module.render_panel(stats))


class _ExitCode(Exception):
    def __init__(self, code: int) -> None:
        super().__init__(code)
        self.code = code


# -- the manager -----------------------------------------------------------------------


_T = TypeVar("_T")

# How long a pause waits to save again after a save failed (a full disk).
HOLD_SAVE_RETRY_SECONDS = 10.0

# What someone who sends an ended session something is told.
_ENDED = "This session has ended. Resume it to go on."


def _jobs(n: int) -> str:
    return "1 job" if n == 1 else f"{n} jobs"


def _let_go(active: ActiveSession, session: Session) -> None:
    """A session's thread is done: drop what holds its agents (nothing reads
    a finished session's org -- the UI checks it's running first)."""
    active.org = None
    active.ceo = None
    session.release_memory()


@dataclass(eq=False)
class ActiveSession:
    """A session this process is running (or just ran).

    Each session runs on its own thread with its own event loop (`loop`):
    a stall in one -- a big save, a slow tool -- doesn't hold up the others
    or the web UI. Its agents live on that loop: code on another thread
    reaches them through `call`, and learns it ended from `finished`."""

    session: Session
    task: asyncio.Task[int | None] | None = None  # on the session's loop
    org: Org | None = None  # set once the session's task has started
    ceo: Agent | None = None
    # Story Mode's narrator, while the session runs (it may be switched off)
    # and writes its closing entry.
    narrator: StoryNarrator | None = None
    loop: asyncio.AbstractEventLoop | None = None
    # The session's context (its id, its org), for calls made into it.
    context: contextvars.Context | None = None
    # Its exit code (None: stopped, or crashed) once it has ended.
    finished: concurrent.futures.Future[int | None] = field(
        default_factory=concurrent.futures.Future
    )
    # Over: nobody reads what's sent to it any more, and it isn't running as
    # far as the user is concerned. What's left is its own -- the last save,
    # Story Mode's closing entry (up to a minute), its log, its history's
    # commits -- and it keeps its files' lock until `finished`. Set on its
    # own loop (SessionRunner._close), read anywhere.
    closing: bool = False
    # The size of its log before this run wrote to it (the web view
    # rebuilds from up to here, and takes the rest live).
    log_offset: int = 0
    runner: SessionRunner | None = None  # once it has started
    # Paused (SessionManager.pause): None; "pausing" (`finishing` agents have
    # a model call to finish); "jobs" (none has, and none makes another: the
    # model is free; `jobs` of them still run a tool, code for the most part);
    # or "paused" (all holding, saved). Set on the session's thread, read
    # anywhere.
    hold: str | None = None
    finishing: int = 0
    jobs: int = 0
    _hold_task: asyncio.Task[None] | None = None
    _cancel_requested: bool = False
    _lock: threading.Lock = field(default_factory=threading.Lock)

    @property
    def session_id(self) -> str:
        return self.session.session_id

    @property
    def running(self) -> bool:
        """Whether it can still be talked to (not once it's `closing`; its
        thread and its lock are gone only when it has `finished`)."""
        return not self.closing and not self.finished.done()

    async def wait(self) -> int | None:
        """Wait (on any loop) for the session to end; its exit code."""
        # Shielded: cancelling this wait mustn't cancel `finished`.
        return await asyncio.shield(asyncio.wrap_future(self.finished))

    def cancel(self) -> None:
        """Ask the session to stop (it saves itself), from any thread."""
        with self._lock:
            if self._cancel_requested:
                return  # once: a second Stop would cut the session's cleanup short
            self._cancel_requested = True
            task, loop = self.task, self.loop
        if task is not None and loop is not None:
            try:
                loop.call_soon_threadsafe(task.cancel)
            except RuntimeError:
                pass  # its loop has closed: it's over already

    def _claim_task(self, task: asyncio.Task[Any]) -> None:
        with self._lock:
            self.task = task
            cancel = self._cancel_requested
        if cancel:
            task.cancel()

    async def call(self, fn: Callable[[], _T]) -> _T:
        """Run `fn` on the session's loop, inside the session's context (its
        events tagged, its org current), and return its result here. Raises
        RuntimeError if the session isn't running."""
        loop = self.loop
        if self.closing or self.finished.done():
            raise RuntimeError(_ENDED)
        if loop is None or self.context is None:
            raise RuntimeError("This session isn't running.")
        if loop is asyncio.get_running_loop():
            return self.context.copy().run(fn)
        result: concurrent.futures.Future[_T] = concurrent.futures.Future()

        def run() -> None:
            if not result.set_running_or_notify_cancel():
                return
            try:
                # (Again, here on its loop: it may have ended on the way.)
                if self.closing:
                    raise RuntimeError(_ENDED)
                result.set_result(fn())
            except BaseException as e:  # noqa: BLE001 -- handed to the caller
                result.set_exception(e)

        try:
            loop.call_soon_threadsafe(run, context=self.context.copy())
        except RuntimeError as e:
            raise RuntimeError(_ENDED) from e
        answer = asyncio.wrap_future(result)
        ended = asyncio.ensure_future(self.wait())
        waiters: set[asyncio.Future[Any]] = {answer, ended}
        try:
            done, _ = await asyncio.wait(waiters, return_when=asyncio.FIRST_COMPLETED)
        finally:
            ended.cancel()
        if answer in done:
            return answer.result()
        answer.cancel()
        raise RuntimeError(_ENDED)


# (event, active): "starting", "closing" (over: see ActiveSession.closing),
# "ended", or "hold" (its pause changed)
SessionListener = Callable[[str, ActiveSession], None]


class SessionManager:
    """Starts, resumes and tracks sessions. Each runs on its own thread and
    loop (`ActiveSession`) with its own `Org` (agents, scratch, workspace)
    and its events tagged with its id, so several can run side by side
    (`max_sessions`). They share the model through one queue
    (`LLM.scheduler`)."""

    def __init__(
        self,
        *,
        broker: PromptBroker | None,
        console: Console,
        options: RunOptions | None = None,
        max_sessions: int = 1,
    ) -> None:
        self.broker = broker
        self.console = console
        self.options = options or RunOptions()
        self.max_sessions = max(1, max_sessions)
        # Running sessions, and finished ones until they're replaced.
        self.sessions: dict[str, ActiveSession] = {}
        self.latest: ActiveSession | None = None
        self._listeners: list[SessionListener] = []
        # Sessions whose files are being read for a resume (resume_async).
        self._resuming: set[str] = set()
        # The loop the manager is used on (the UI's): listeners run there,
        # whichever session's thread reports.
        self._loop: asyncio.AbstractEventLoop | None = None

    # -- looking up --------------------------------------------------------------

    def get(self, session_id: str | None) -> ActiveSession | None:
        return self.sessions.get(session_id) if session_id else None

    def running(self) -> list[ActiveSession]:
        # (A copy first: listeners call this from sessions' threads.)
        return [a for a in list(self.sessions.values()) if a.running]

    def is_running(self, session_id: str | None) -> bool:
        active = self.get(session_id)
        return active is not None and active.running

    @property
    def busy(self) -> bool:
        """Whether any session is running."""
        return any(a.running for a in list(self.sessions.values()))

    def add_listener(self, listener: SessionListener) -> None:
        self._listeners.append(listener)

    def _notify(self, event: str, active: ActiveSession) -> None:
        loop = self._loop
        try:
            here: asyncio.AbstractEventLoop | None = asyncio.get_running_loop()
        except RuntimeError:
            here = None
        if loop is None or loop is here:
            self._notify_now(event, active)
            return
        try:
            loop.call_soon_threadsafe(self._notify_now, event, active)
        except RuntimeError:
            pass  # the UI's loop has closed: the process is exiting

    def _notify_now(self, event: str, active: ActiveSession) -> None:
        for listener in list(self._listeners):
            try:
                listener(event, active)
            except Exception:
                logger.warning("session listener raised", exc_info=True)

    # -- starting ----------------------------------------------------------------

    def _check_capacity(self, session_id: str | None = None) -> None:
        old = self.get(session_id)
        if old is not None and not old.finished.done():
            raise RuntimeError(
                "that session is already running"
                if old.running
                else "that session is still finishing: try again in a moment"
            )
        if session_id is not None and session_id in self._resuming:
            raise RuntimeError("that session is already being resumed")
        running = len(self.running())
        if running >= self.max_sessions:
            raise RuntimeError(
                (
                    "a session is already running"
                    if running == 1
                    else f"{running} sessions are already running"
                )
                + f", and the limit is {self.max_sessions} (TASKGENIE_MAX_SESSIONS): "
                "stop one first. It's saved, and can be resumed."
            )

    def start_new(self, task: str, project: str | None = None) -> ActiveSession:
        self._check_capacity()
        task = task.strip()
        if not task:
            raise ValueError("the task is empty")
        session = Session.create(task, project=project)

        async def open_session(org: Org) -> tuple[Agent, str | None, ResumePlan | None]:
            ceo = Agent(
                name="CEO", role_type="ceo", system_prompt=ceo_prompt(), org=org
            )
            return ceo, task, None

        return self._launch(session, open_session)

    def resume(self, session_id: str | None) -> ActiveSession:
        """Resume `session_id` (latest when None). Raises FileNotFoundError /
        ValueError if it can't be loaded, RuntimeError if it's running."""
        if not session_id:
            # Its id only (loading it whole, to be loaded again below, read
            # every history twice).
            rows = Session.list_all()
            if not rows:
                raise FileNotFoundError("no sessions to resume")
            session_id = rows[0]["session_id"]
        # Before loading: a running session's files are being written.
        self._check_capacity(session_id)
        # Locked first, then loaded (see Session.lock_and_load).
        return self._resume_loaded(Session.lock_and_load(session_id))

    async def resume_async(self, session_id: str) -> ActiveSession:
        """`resume` for code on the event loop (the web UI): the session's
        files are read in a thread -- with hundreds of agents and long
        histories that takes seconds, which would freeze every session,
        stream and browser in the meantime."""
        old = self.sessions.get(session_id)
        if old is not None and old.closing:
            # Over, but not done with its files: Story Mode's closing entry
            # (it can take a minute) is cut short, the rest waited for.
            if old.narrator is not None:
                old.cancel()
            await old.wait()
        self._check_capacity(session_id)
        old = self.sessions.get(session_id)
        if old is not None and old.finished.done():
            del self.sessions[session_id]  # (its last run: no second copy kept)
        self._resuming.add(session_id)
        load = asyncio.ensure_future(
            asyncio.to_thread(Session.lock_and_load, session_id)
        )
        try:
            session = await asyncio.shield(load)
        except asyncio.CancelledError:
            # (Shutting down.) The thread goes on and takes the session's
            # lock: it gives it back when it's done, or no resume could take
            # it until a restart.
            def unlock(done: asyncio.Future[Session]) -> None:
                self._resuming.discard(session_id)
                if not done.cancelled() and done.exception() is None:
                    done.result().release_run_lock()

            load.add_done_callback(unlock)
            raise
        except BaseException:
            # (Locked by another process, a corrupt file...) Not being
            # resumed any more: left in, every later resume of it said
            # "already being resumed" until a restart.
            self._resuming.discard(session_id)
            raise
        self._resuming.discard(session_id)
        return self._resume_loaded(session)

    def _resume_loaded(self, session: Session) -> ActiveSession:
        try:
            self._check_capacity(session.session_id)
            if (
                session.data.ceo_id is None
                or session.data.ceo_id not in session.data.agents
            ):
                raise ValueError("session has no CEO recorded; cannot resume")
        except BaseException:
            session.release_run_lock()  # (taken before loading)
            raise

        async def open_session(org: Org) -> tuple[Agent, str | None, ResumePlan | None]:
            Agent.bulk_load(session.data.agents, org)
            for a in org.agents.values():
                a.knew_tools(session.data.tool_signature)
            # What's on disk -- except agents loading changed (marked
            # interrupted, replies sealed in): those are written next save.
            session.mark_agents_saved(
                {
                    aid: a.save_fingerprint()
                    for aid, a in org.agents.items()
                    if not a.changed_on_load
                }
            )
            ceo = org.agents[session.data.ceo_id]  # type: ignore[index]
            return ceo, None, plan_resume(session)

        return self._launch(session, open_session)

    def _launch(
        self,
        session: Session,
        open_session: Callable[
            [Org], Awaitable[tuple[Agent, str | None, ResumePlan | None]]
        ],
    ) -> ActiveSession:
        # One process per session at a time (raises if another one has it).
        session.acquire_run_lock()
        active = ActiveSession(session)
        try:
            self._loop = asyncio.get_running_loop()
        except RuntimeError:
            pass

        async def main() -> int:
            # Fresh org, and every event from this task (and the tasks it
            # creates) tagged with this session's id.
            announced = False
            try:
                org = active.org = activate(session)
                active.context = contextvars.copy_context()
                # Measured here, before "starting" and before the logger: on
                # the web UI's loop, later, it took in rows this run had
                # written -- applied again as they arrived live.
                try:
                    active.log_offset = session.events_path.stat().st_size
                except FileNotFoundError:
                    active.log_offset = 0
                self._notify("starting", active)
                announced = True
                event_logger = JSONLEventLogger(
                    session.events_path, session_id=session.session_id
                )
                event_logger.start()
            except Exception as exc:  # noqa: BLE001 -- reported; the session ends
                # (Its project folder can't be made, say.) Not started: the
                # lock goes now, or every later resume finds it "running in
                # another process" until a restart.
                session.release_run_lock()
                if not announced:
                    # The UI opens a session's view when it starts: without
                    # this, the crash below was shown nowhere.
                    self._notify("starting", active)
                self._crashed(session, exc)
                self._notify("ended", active)
                return 1
            narrator: StoryNarrator | None = None
            try:
                ceo, message, plan = await open_session(org)
                active.ceo = ceo
                if not self.options.headless:
                    voices = usable_voices(session.data.narrator_voices)
                    session.data.narrator_voices = voices

                    def keep(chosen: list[str]) -> None:
                        session.data.narrator_voices = chosen  # saved with the session

                    def switched(on: bool) -> None:
                        session.data.narrator_on = on

                    on = session.data.narrator_on
                    narrator = StoryNarrator(
                        session_id=session.session_id,
                        voices=voices,
                        on_voices=keep,
                        on=CONFIG.narrator if on is None else on,
                        on_switch=switched,
                    )
                    active.narrator = narrator
                    await narrator.start()

                def closing() -> None:
                    active.closing = True
                    self._notify("closing", active)

                runner = SessionRunner(
                    session,
                    ceo,
                    broker=self.broker,
                    console=self.console,
                    event_logger=event_logger,
                    options=self.options,
                    on_closing=closing,
                )
                active.runner = runner
                try:
                    return await runner.run(message, plan)
                except _ExitCode as e:
                    return e.code
            except Exception as exc:  # noqa: BLE001 -- a crash must end the session visibly, not kill the task silently
                self._crashed(session, exc)
                return 1
            finally:
                # Each step runs even if one before it fails or is cancelled
                # (a Stop during the closing narration): the run lock always
                # goes, and the listeners always hear "ended". (Last in,
                # first out.)
                async with contextlib.AsyncExitStack() as cleanup:
                    # (Last of all: the histories it held go -- they're on
                    # disk; a finished session kept them in memory.)
                    cleanup.callback(_let_go, active, session)
                    cleanup.callback(self._notify, "ended", active)
                    cleanup.callback(session.release_run_lock)
                    cleanup.callback(LIVE.clear, org.agents)
                    if org.versions is not None:
                        # (The last runs' commits land before the lock goes.)
                        cleanup.push_async_callback(org.versions.flush)
                    cleanup.push_async_callback(event_logger.stop)
                    if narrator is not None:
                        # A closing entry -- unless the session is being
                        # cancelled (Ctrl+C, a stop): nobody waits on the
                        # model then.
                        me = asyncio.current_task()
                        final = not (me and me.cancelling())
                        cleanup.callback(setattr, active, "narrator", None)
                        cleanup.push_async_callback(narrator.stop, final)

        # Forget finished sessions the moment a new one starts: their state
        # is on disk, and the web UI keeps its own view of them.
        for sid, old in list(self.sessions.items()):
            if old.finished.done():
                del self.sessions[sid]
        self.sessions[session.session_id] = active
        self.latest = active
        threading.Thread(
            target=_run_session_thread,
            args=(active, main),
            name=f"session-{session.session_id[-8:]}",
            daemon=True,
        ).start()
        return active

    def _crashed(self, session: Session, exc: Exception) -> None:
        """An internal error escaped the session: say so everywhere instead
        of leaving the web UI on 'running' with nobody at the wheel."""
        logger.error("session %s crashed", session.session_id, exc_info=exc)
        text = (
            f"The session stopped on an internal error ({type(exc).__name__}: {exc}). "
            f"Resume it to continue from its last save: taskgenie --resume {session.session_id}"
        )

        def publish(**data: Any) -> None:
            # (Its id said outright: this may run outside the session's
            # context -- a session that failed as it started.)
            BUS.publish(
                Event(
                    "session",
                    "session",
                    "Session",
                    data=data,
                    session_id=session.session_id,
                )  # type: ignore[arg-type]
            )

        publish(
            phase="ended",
            outcome="crashed",
            session_id=session.session_id,
            task=session.data.task,
            project_dir=str(session.project_dir),
            started_at=session.data.started_at,
        )
        publish(notice=text, level="warn")
        if self.options.headless:
            print(terminal.clean(text), file=sys.stderr)
        else:
            self.console.print(Text(terminal.clean(text), style="red"))
        if self.options.json_output:
            emit_json_result("error", error=text)

    # -- pausing -----------------------------------------------------------------

    async def rename(self, session_id: str, name: str) -> str:
        """Give a session, running or saved, the user's name for it; returns
        it as kept. RuntimeError / ValueError / FileNotFoundError if it can't
        be."""
        active = self.get(session_id)
        if active is None or active.finished.done():
            return await asyncio.to_thread(Session.rename_saved, session_id, name)
        runner = active.runner
        if active.closing or runner is None:
            doing = "finishing" if active.closing else "starting"
            raise RuntimeError(f"That session is still {doing}: try again in a moment.")
        return await active.call(lambda: runner.rename(name))

    async def pause(self, session_id: str) -> None:
        """Pause a session safely. Every agent finishes the turn it's in --
        the reply it's writing, the tool calls it made -- and holds at its
        next turn boundary; one whose model call is still waiting (in line,
        for a server that's down) holds at once, and gets in line again when
        the pause ends; agents hired meanwhile start held. The model is
        free once the last reply is in ("jobs": code may still run; its result
        goes into the agent's history, with no model call). When nobody
        is mid-turn the session is saved and "paused": `unpause` goes on
        from there, and a Stop loses nothing in progress (a Stop mid-turn
        cuts replies and runs off)."""
        active = self._live_session(session_id)
        await active.call(lambda: self._hold(active))

    async def unpause(self, session_id: str) -> None:
        """End a session's pause: every agent goes on from its turn boundary
        (except one paused on its own, from its own controls)."""
        active = self._live_session(session_id)
        await active.call(lambda: self._release(active))

    def _live_session(self, session_id: str) -> ActiveSession:
        active = self.get(session_id)
        if active is None or not active.running:
            raise RuntimeError("That session isn't running.")
        return active

    def _hold(self, active: ActiveSession) -> None:
        # (On the session's loop.)
        org, runner = active.org, active.runner
        if org is None or runner is None:
            raise RuntimeError("The session is still starting: try again in a moment.")
        if org.holding:
            return
        org.holding = True
        runner.session.data.paused_runs = None  # (recorded once it's paused)
        active.hold, active.finishing, active.jobs = "pausing", 0, 0
        if active.narrator is not None:
            active.narrator.hold(True)
        runner.notice(
            "Pausing: every agent finishes the reply it's writing, then holds; those "
            "waiting for the model hold now, and get in line again after. Resume to "
            "go on; once it's paused, stopping loses nothing in progress."
        )
        for agent in list(org.agents.values()):
            agent.hold_now()
        self._notify("hold", active)
        active._hold_task = asyncio.get_running_loop().create_task(
            self._watch_hold(active, org, runner), name="hold"
        )

    def _release(self, active: ActiveSession) -> None:
        # (On the session's loop.)
        org, runner = active.org, active.runner
        if org is None or runner is None or not org.holding:
            return
        org.holding = False
        runner.session.data.paused_runs = None
        for agent in list(org.agents.values()):
            agent.release_hold()
        active.hold, active.finishing, active.jobs = None, 0, 0
        if active.narrator is not None:
            active.narrator.hold(False)
        if active._hold_task is not None:
            active._hold_task.cancel()
            active._hold_task = None
        runner.notice("Resumed: the team goes on.")
        self._notify("hold", active)

    async def _watch_hold(
        self, active: ActiveSession, org: Org, runner: SessionRunner
    ) -> None:
        """While the session is paused: how many agents still have a reply
        to finish, and how many a tool running, told to the UI (at most every
        2 s, at once when the last reply is in); when none, a save, and
        "paused" once it's on disk. Watches on: one can start again (an
        answer to a question starts the CEO's turn, which holds at once),
        and where it holds is saved too."""
        told_at = 0.0
        data = runner.session.data

        def over() -> bool:
            # (A Stop ends the watch: what it cancels isn't "settled".)
            return not org.holding or active._cancel_requested or active.closing

        # (Those that just left the model's line hold in a moment: counted
        # before, hundreds were "finishing a reply", and for 2 s.)
        await asyncio.sleep(0.05)
        while not over():
            busy = [a for a in list(org.agents.values()) if not a.settled()]
            finishing = sum(1 for a in busy if a.at_model)
            running = len(busy) - finishing
            if not busy and (
                active.hold != "paused"
                or paused_runs(org, runner.ceo) != data.paused_runs
            ):
                # Saved before it says so: a Stop or a restart from here on
                # has every agent's history up to its last turn.
                saved = await runner._save()
                if over():
                    return
                if not saved:
                    # (_save said why.) Not "paused": a Stop now could lose
                    # what isn't on disk.
                    if active.hold != "pausing" or active.finishing or active.jobs:
                        active.hold, active.finishing, active.jobs = "pausing", 0, 0
                        self._notify("hold", active)
                    await asyncio.sleep(HOLD_SAVE_RETRY_SECONDS)
                    continue
                if active.hold != "paused":
                    if runner.session.has_unsaved_agents(org.agents):
                        # One moved on while the save ran (a wait that had just
                        # got its result, a message): not on disk yet.
                        await asyncio.sleep(0.05)
                        continue
                    active.hold, active.finishing, active.jobs = "paused", 0, 0
                    runner.notice(
                        "Paused: every agent has finished its turn and is holding. "
                        "Resume to go on, or stop the session: nothing is lost."
                    )
                    self._notify("hold", active)
            elif busy:
                hold = "pausing" if finishing else "jobs"
                changed = (finishing, running) != (active.finishing, active.jobs)
                if hold != active.hold or (changed and time.monotonic() - told_at >= 2):
                    if hold == "jobs" and active.hold == "pausing":
                        runner.notice(
                            f"Agents paused, {_jobs(running)} still running. The model "
                            "is free: nothing calls it until you resume. What a job "
                            "returns is saved with the agent that ran it."
                        )
                    active.hold, active.finishing, active.jobs = (
                        hold,
                        finishing,
                        running,
                    )
                    told_at = time.monotonic()
                    self._notify("hold", active)
            await asyncio.sleep(0.5)

    # -- stopping ----------------------------------------------------------------

    async def stop(self, session_id: str) -> int | None:
        """Stop one session (it saves itself). Returns its exit code."""
        active = self.get(session_id)
        if active is None:
            return None
        active.cancel()  # (no more than a wait for one that's over)
        return await active.wait()

    async def shutdown(self) -> int | None:
        """Stop every session. Returns the exit code of the latest one."""
        # Every session told first, then waited for together: one at a
        # time, the last ones began saving only after the others had (and
        # docker stop's grace ran out on them).
        ids = list(self.sessions)
        for sid in ids:
            active = self.get(sid)
            if active is not None:
                active.cancel()  # (also one that's `closing`)
        results = await asyncio.gather(*(self.stop(sid) for sid in ids))
        # Background jobs end with their agents' runs; anything left is
        # ended here (and at exit).
        await asyncio.to_thread(jobs.stop_all)
        codes = dict(zip(ids, results, strict=True))
        return codes.get(self.latest.session_id) if self.latest is not None else None
