"""Terminal output, now that the web UI is the main surface.

The terminal shows a compact line per significant event, the prompts that
need an answer (which can be typed here or answered in the browser), and
the end-of-turn panels -- final answer, stats, deliverables, artifacts.
Headless mode (CI) uses the same event lines on stderr.

Agent-produced text is always printed as plain `Text`, never as Rich
markup, so an agent can't restyle (or garble) the terminal.
"""

from __future__ import annotations

import asyncio
import logging
import re
import stat
import sys
from collections.abc import Callable, Collection
from datetime import datetime
from pathlib import Path
from typing import Any, TextIO

from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.rule import Rule
from rich.text import Text
from rich.tree import Tree

from taskgenie.config import CONFIG
from taskgenie.events import BUS, Event
from taskgenie.interaction import Prompt

logger = logging.getLogger(__name__)

_EVENT_KINDS = frozenset(
    {
        "spawn",
        "hire",
        "assign",
        "deliverables",
        "complete",
        "blocked",
        "error",
        "question",
        "fire",
        "user_message",
        "control",
        "chat",
        "mail",
    }
)


def _clip(text: Any, n: int = 80) -> str:
    text = str(text or "").replace("\n", " ").strip()
    return text if len(text) <= n else text[: n - 3] + "..."


def format_event(event: Event) -> str | None:
    """One line for `event`, or None if it isn't worth printing."""
    if event.kind not in _EVENT_KINDS:
        return None
    data = event.data or {}
    if data.get("replay"):
        return None
    kind = event.kind
    if kind == "spawn":
        detail = f"joined as {data.get('role_type', '?')}"
    elif kind == "hire":
        detail = f"hired {data.get('child_name', '?')} ({data.get('role_type', '?')})"
    elif kind == "assign":
        detail = f"-> {data.get('agent_name', '?')}: {_clip(data.get('task'))}"
    elif kind == "deliverables":
        done = [i.get("title") for i in data.get("items") or [] if i["state"] == "done"]
        if not done:
            return None
        detail = (
            f"accepted: {_clip(', '.join(map(str, done)), 200)} "
            f"({data.get('done')} of {data.get('total')} done)"
        )
    elif kind == "complete":
        detail = f"done: {_clip(data.get('report'))}"
    elif kind == "blocked":
        detail = f"BLOCKED: {_clip(data.get('reason'))}"
    elif kind == "error":
        detail = f"error: {_clip(data.get('message'), 120)}"
    elif kind == "question":
        detail = f"asks: {_clip(data.get('question'), 120)}"
    elif kind == "fire":
        detail = f"fired {data.get('agent_name', '?')}: {_clip(data.get('reason'))}"
    elif kind == "user_message":
        if data.get("delivered"):
            return None
        detail = f"message from you queued: {_clip(data.get('text'))}"
    elif kind == "chat":
        if data.get("role") not in ("ceo", "agent"):
            return None  # what the user said: they know
        detail = f"(to you) {_clip(data.get('text'), 400)}"
    elif kind == "mail":
        verb = "replied to" if data.get("reply") else "->"
        detail = f"{verb} {data.get('to_name', '?')}: {_clip(data.get('text'), 120)}"
    else:  # control
        detail = f"{data.get('action', '?')} by you"
    ts = datetime.fromtimestamp(event.ts).strftime("%H:%M:%S")
    return f"[{ts}] {event.agent_name}: {detail}"


class EventPrinter:
    """Prints `format_event` lines for the sessions `session_ids` returns
    (running, or just finished). With more than one, each line says whose
    it is."""

    def __init__(
        self,
        session_ids: Callable[[], Collection[str]],
        *,
        console: Console | None = None,
        stream: TextIO | None = None,
    ) -> None:
        self._session_ids = session_ids
        self._console = console
        self._stream = stream or sys.stderr
        self._queue: asyncio.Queue[Event] | None = None
        self._task: asyncio.Task[None] | None = None

    def start(self) -> None:
        if self._task is not None:
            return
        self._queue = BUS.subscribe()
        self._task = asyncio.create_task(self._run(), name="terminal-events")

    async def stop(self) -> None:
        if self._task is None:
            return
        self._task.cancel()
        await asyncio.gather(self._task, return_exceptions=True)
        if self._queue is not None:
            BUS.unsubscribe(self._queue)
        self._task = None
        self._queue = None

    async def _run(self) -> None:
        assert self._queue is not None
        while True:
            event = await self._queue.get()
            try:
                self.print_event(event)
            except Exception:
                # That event's line, not every later one.
                logger.warning("couldn't print a %s event", event.kind, exc_info=True)

    def print_event(self, event: Event) -> None:
        """Print one event's line, if it gets one."""
        known = self._session_ids()
        if event.session_id is not None and event.session_id not in known:
            return
        line = format_event(event)
        if line is None:
            return
        if len(known) > 1 and event.session_id:
            line = f"[{event.session_id[-4:]}] {line}"
        if self._console is not None:
            style = {
                "error": "red",
                "blocked": "yellow",
                "question": "cyan",
                "complete": "green",
                "deliverables": "green",
                "fire": "red",
                "user_message": "magenta",
                "control": "magenta",
                "chat": "bold cyan",
                "mail": "dim",
            }.get(event.kind, "dim")
            self._console.print(Text(clean(line), style=style))
        else:
            print(clean(line), file=self._stream, flush=True)


# Control characters other than newline and tab. Rich's Text stops markup
# but passes these through, so agent text could otherwise write the
# clipboard (OSC 52), retitle the window, or redraw the prompt being
# answered. And lone surrogates (half an emoji, a file name that isn't
# UTF-8): they can't be encoded, so printing one raised.
_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f\ud800-\udfff]")


def clean(text: Any) -> str:
    """Text from an agent (or a file name it chose), safe to print."""
    return _CONTROL_CHARS.sub("", str(text))


# -- panels -------------------------------------------------------------------


def print_banner(
    console: Console,
    *,
    title: str,
    urls: list[str],
    mcp_tools: list[str],
    mcp_errors: dict[str, str],
    session_id: str | None = None,
    project_dir: str | None = None,
) -> None:
    body = Text()
    if project_dir:
        body.append("Project:  ", style="bold")
        body.append(f"{project_dir}\n", style="green")
    if session_id:
        body.append("Session:  ", style="bold")
        body.append(f"{session_id}\n", style="dim")
    body.append("Endpoint: ", style="bold")
    body.append(f"{CONFIG.base_url}\n")
    body.append("Model:    ", style="bold")
    body.append(f"{CONFIG.model or '(auto-detect)'}\n")
    body.append("MCP:      ", style="bold")
    body.append(
        ", ".join(mcp_tools) if mcp_tools else "no servers connected",
        style="" if mcp_tools else "dim",
    )
    for server, err in mcp_errors.items():
        body.append(f"\nMCP error {server}: ", style="bold red")
        body.append(err)
    if urls:
        body.append("\n\nWeb UI:   ", style="bold")
        for i, url in enumerate(urls):
            if i:
                body.append("\n          ")
            body.append(url, style="bold cyan")
        body.append(
            "\n          (links include your access token; use Pair phone in the UI for a QR code)",
            style="dim",
        )
    console.print(Panel(body, title=title, border_style="cyan", expand=False))


def print_prompt(
    console: Console, prompt: Prompt, url: str | None, session_label: str | None = None
) -> None:
    """Show an open prompt and how to answer it. `session_label` (several
    sessions running) names the session the prompt belongs to."""
    data = prompt.data
    body = Text()
    if prompt.kind == "question":
        title, style = "CEO has a question for you", "cyan"
        body.append("Question: ", style="bold")
        body.append(clean(data.get("question") or "(none)"))
        if data.get("context"):
            body.append("\n\nContext: ", style="bold")
            body.append(clean(data["context"]))
        options = data.get("options") or []
        if options:
            body.append("\n\nSuggested answers:", style="bold")
            for i, option in enumerate(options, 1):
                body.append(f"\n  {i}. {clean(option)}")
        hint = "Type an answer (or an option number), or 'abandon' to stop."
    elif prompt.kind == "blocker":
        title, style = "CEO is blocked and needs your input", "yellow"
        body.append("Reason: ", style="bold")
        body.append(clean(data.get("reason") or "(none)"))
        body.append("\n\nNeeds from you: ", style="bold")
        body.append(clean(data.get("needs") or "(none)"))
        if data.get("partial_progress"):
            body.append("\n\nPartial progress: ", style="bold")
            body.append(clean(data["partial_progress"]))
        hint = "Type guidance to resume, or 'abandon' to stop."
    else:
        title, style = data.get("title") or "Your turn", "green"
        if data.get("error"):
            body.append("The run ended with an error: ", style="bold red")
            body.append(clean(data["error"]))
            body.append("\n\n")
        if data.get("notice"):
            body.append(clean(data["notice"]))
            body.append("\n\n")
        body.append("Type a follow-up task, or one of: ", style="dim")
        body.append(" ".join(c for c in data.get("commands", []) or []), style="cyan")
        hint = ""
    if session_label:
        title = f"{title} · {clean(session_label)}"
        hint = (
            f"{hint} Several sessions are running: start your answer with "
            f"{session_label.split()[0]}."
        ).strip()
    console.print(Rule(style=style))
    # (Text: the CEO names sessions, so the title isn't markup either.)
    console.print(Panel(body, title=Text(title), border_style=style))
    tail = f"Answer here or in the browser{f' ({url})' if url else ''}."
    console.print(Text(f"{hint} {tail}".strip(), style="dim"))


def print_report(console: Console, report: str) -> None:
    console.print(Rule(style="green"))
    console.print(
        Panel(
            Markdown(clean(report or "(no answer)")),
            title="Final answer",
            border_style="green",
        )
    )


_TERMINAL_FILES = 200


def print_workspace(console: Console, project_dir: Path) -> None:
    if not project_dir.exists():
        return
    from taskgenie.tools.work import _UNLISTED_DIRS, is_link, walk_files

    # Not node_modules & co. (in Docker this is the container's log: tens of
    # thousands of lines after every turn), and at most a screenful or two.
    files: list[tuple[Path, int]] = []
    more = 0
    for p in walk_files(project_dir, skip_dirs=_UNLISTED_DIRS):
        if len(files) >= _TERMINAL_FILES:
            more += 1
            continue
        try:
            st = p.lstat()  # (gone meanwhile -- a snippet's temp file: skipped)
        except OSError:
            continue
        if stat.S_ISREG(st.st_mode) and not is_link(p):
            files.append((p, st.st_size))
    if not files:
        return
    body = Text()
    body.append("Project: ", style="bold")
    body.append(f"{project_dir}\n", style="green")
    for p, size in files:
        body.append(f"\n  {clean(p.relative_to(project_dir))}", style="cyan")
        body.append(f"  ({size} bytes)", style="dim")
    if more:
        body.append(f"\n  ... and {more:,} more", style="dim")
    console.print(
        Panel(body, title=f"Deliverables ({len(files)} files)", border_style="green")
    )


def print_release(console: Console, project_dir: Path) -> None:
    """Where the delivery is: the release/ folder."""
    body = Text()
    body.append("Release: ", style="bold")
    body.append(f"{clean(project_dir / 'release')}", style="green")
    console.print(Text.assemble(body))


def print_artifacts(
    console: Console, paths: dict[str, Any], readme: Path | None
) -> None:
    body = Text()
    for label, key in (("markdown", "md"), ("html", "html"), ("json", "json")):
        if key in paths:
            body.append(f"  {label:<9}", style="cyan")
            body.append(f"{paths[key]}\n")
    if readme is not None:
        body.append("  README   ", style="bold green")
        body.append(f"{readme}\n")
    if "extra" in paths:
        body.append("  --output ", style="bold green")
        body.append(f"{paths['extra']}\n")
    console.print(Panel(body, title="Artifacts", border_style="cyan"))


def print_status_tree(console: Console, ceo: Any) -> None:
    console.print(status_tree(ceo))


def status_tree(ceo: Any) -> Panel:
    """The team as a tree (built where the agents live: their session's
    loop)."""

    def label(agent: Any) -> Text:
        text = Text(clean(agent.name), style="bold")
        text.append(f"  {agent.role_type}/{agent.status}", style="dim")
        return text

    tree = Tree(label(ceo))

    def walk(node: Tree, agent: Any) -> None:
        for child in agent.children:
            walk(node.add(label(child)), child)

    walk(tree, ceo)
    return Panel(tree, title="Current hierarchy", border_style="cyan")
