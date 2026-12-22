from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import os
import shutil
import signal
import sys
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from taskgenie import stats as stats_module
from taskgenie import terminal
from taskgenie.config import CONFIG, set_log_level, setup_logging
from taskgenie.interaction import (
    PromptBroker,
    TerminalInput,
    interpret_terminal_line,
    pick_terminal_prompt,
    session_tag,
)
from taskgenie.mcp_client import MCPClient
from taskgenie.runner import RunOptions, SessionManager
from taskgenie.session import Session
from taskgenie.settings import SETTINGS
from taskgenie.utils import fmt_duration
from taskgenie.versions import git_dir_for
from taskgenie.voices import catalog as voice_catalog


async def _main(
    *,
    task: str | None,
    resume: str | None,
    serve: bool,
    project: str | None,
    extra_output: Path | None,
    headless: bool,
    json_output: bool,
    open_browser: bool,
    host: str,
    port: int,
) -> int:
    """Run TaskGenie: one session (`task` or `resume`), or the persistent
    server (`serve`). Returns the process exit code."""
    console = Console(stderr=True) if headless else Console()
    # `docker stop` (and start.cmd stop / update, a restart) sends SIGTERM:
    # stop like Ctrl+C -- running sessions are saved -- not at once.
    main_task = asyncio.current_task()
    assert main_task is not None
    asyncio.get_running_loop().add_signal_handler(signal.SIGTERM, _terminate, main_task)
    await _announce_exec_mode(console)
    _announce_settings(console)
    mcp = await MCPClient.from_config(CONFIG.mcp_config_path)
    broker = None if headless else PromptBroker()
    manager = SessionManager(
        broker=broker,
        console=console,
        options=RunOptions(
            headless=headless, json_output=json_output, extra_output=extra_output
        ),
        max_sessions=CONFIG.max_sessions if serve else 1,
    )
    printer = terminal.EventPrinter(
        lambda: list(manager.sessions),
        console=None if headless else console,
    )
    hub = server = None
    try:
        printer.start()
        urls: list[str] = []
        if not headless:
            assert broker is not None
            hub, server, urls = await _start_web(
                manager, broker, mcp, serve, host, port
            )
            _wire_terminal(console, manager, broker, urls)
        if serve:
            if resume is not None:
                try:
                    manager.resume(resume or None)
                except (FileNotFoundError, ValueError, RuntimeError) as e:
                    console.print(Text(f"Not resumed: {e}", style="red"))
            terminal.print_banner(
                console,
                title="TaskGenie server",
                urls=urls,
                mcp_tools=mcp.registered_tools,
                mcp_errors=mcp.connect_errors,
            )
            console.print(
                Text(
                    "Start, resume and watch sessions from the browser. "
                    "Ctrl+C stops the server (running sessions are saved).",
                    style="dim",
                )
            )
            if open_browser and urls:
                from taskgenie.web.server import open_browser as _open

                await _open(urls[0])
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                console.print("[yellow]stopping[/]")
                code = await manager.shutdown()
                # (143: stopped by `docker stop`, as in run mode.)
                return (143 if _TERMINATED else 130) if code is None else code
            return 0  # unreachable

        try:
            if resume is not None:
                active = manager.resume(resume or None)
                if not resume:
                    console.print(
                        Text(
                            f"Resuming latest session: {active.session_id}",
                            style="dim",
                        )
                    )
            else:
                assert task is not None
                active = manager.start_new(task, project=project)
        except (FileNotFoundError, ValueError, RuntimeError) as e:
            # (RuntimeError: the session runs in another process, or here.)
            console.print(Text(str(e), style="red"))
            if json_output:
                from taskgenie.runner import emit_json_result

                emit_json_result("error", error=str(e))
            return 1
        session = active.session
        if headless:
            print(
                f"session: {session.session_id} | project: {session.project_dir}",
                file=sys.stderr,
            )
        else:
            terminal.print_banner(
                console,
                title="TaskGenie",
                urls=urls,
                mcp_tools=mcp.registered_tools,
                mcp_errors=mcp.connect_errors,
                session_id=session.session_id,
                project_dir=str(session.project_dir),
            )
            if open_browser and urls:
                from taskgenie.web.server import open_browser as _open

                await _open(urls[0])
        code = await active.wait()
        return 1 if code is None else code
    finally:
        await manager.shutdown()
        await printer.stop()
        if hub is not None:
            await hub.stop()
        if server is not None:
            await server.stop()
        await mcp.close()


async def _start_web(
    manager: SessionManager,
    broker: PromptBroker,
    mcp: MCPClient,
    serve: bool,
    host: str,
    port: int,
) -> tuple[Any, Any, list[str]]:
    from taskgenie.web.hub import WebHub
    from taskgenie.web.security import load_or_create_token, parse_networks
    from taskgenie.web.server import WebApp, WebServer

    hub = WebHub(
        manager,
        broker,
        mode="serve" if serve else "run",
        server_info={
            "version": _version(),
            # Story Mode's voices, for the Story tab's picker.
            "narrator_voices": voice_catalog(),
            "mcp_tools": mcp.registered_tools,
            "mcp_errors": mcp.connect_errors,
        },
    )
    await hub.start()
    token = load_or_create_token()
    web_app = WebApp(
        hub,
        token=token,
        networks=parse_networks(CONFIG.web_allowed_networks),
        tls=bool(CONFIG.web_cert),
    )
    server = WebServer(web_app, host, port)
    try:
        urls = await server.start()
    except OSError:
        await hub.stop()
        raise
    # The printed links carry the token so the first click signs you in.
    return hub, server, [f"{u}?token={token}" for u in urls]


def _wire_terminal(
    console: Console,
    manager: SessionManager,
    broker: PromptBroker,
    urls: list[str],
    *,
    read_stdin: bool = True,
) -> Callable[[str | None], None]:
    """Show prompts in the terminal and accept answers typed there. Returns
    the line handler (tests feed it lines; `read_stdin=False` skips the
    stdin thread)."""
    url = urls[0].split("?", 1)[0] if urls else None

    def label(prompt: Any) -> str | None:
        """With several sessions running, say whose prompt this is."""
        if len(manager.running()) <= 1:
            return None
        active = manager.get(prompt.session_id)
        name = active.session.name if active is not None else ""
        return f"{session_tag(prompt.session_id)} {name}".strip()

    def on_prompt(action: str, prompt: Any) -> None:
        if action == "open":
            terminal.print_prompt(console, prompt, url, session_label=label(prompt))

    status_tasks: set[asyncio.Task[None]] = set()

    def on_line(line: str | None) -> None:
        prompts = broker.prompts()
        if not prompts:
            if line is None or not line.strip():
                return
            latest = manager.latest
            if line.strip() == "/status" and latest is not None and latest.ceo:
                # Drawn on the session's loop (agents are reached with
                # active.call), printed here.
                ceo, session = latest.ceo, latest

                async def show() -> None:
                    try:
                        tree = await session.call(lambda: terminal.status_tree(ceo))
                    except RuntimeError:  # (it ended meanwhile)
                        console.print(
                            Text("That session isn't running.", style="yellow")
                        )
                        return
                    console.print(tree)

                task = asyncio.ensure_future(show())  # (this runs on the UI's loop)
                status_tasks.add(task)
                task.add_done_callback(status_tasks.discard)
                return
            console.print(
                Text(
                    "Nothing is waiting for an answer right now"
                    + (f" -- message agents from the web UI ({url})." if url else "."),
                    style="dim",
                )
            )
            return
        if line is None:
            # stdin closed: with one prompt that's "abandon / end"; with
            # several there's no telling which was meant.
            if len(prompts) == 1:
                broker.reply(prompts[0].id, None)
            return
        target, text, error = pick_terminal_prompt(prompts, line)
        if target is None:
            console.print(Text(error or "", style="yellow"))
            return
        resolves, reply = interpret_terminal_line(target, text)
        if not resolves:
            console.print(Text("(type an answer, or use the web UI)", style="dim"))
            return
        broker.reply(target.id, reply)

    broker.add_listener(on_prompt)
    if read_stdin:
        TerminalInput(on_line).start()
    return on_line


_TERMINATED = False


def _terminate(main_task: asyncio.Task[Any]) -> None:
    global _TERMINATED
    _TERMINATED = True
    main_task.cancel()


async def _announce_exec_mode(console: Console) -> None:
    """Say whether agents' code can run: only in the runner (taskgenie/execd.py)."""
    from taskgenie import execd
    from taskgenie.tools.work import NO_RUNNER

    if not CONFIG.exec_socket:
        console.print(Text(f"Agents' code can't run: {NO_RUNNER}.", style="yellow"))
        return
    problem = await asyncio.to_thread(execd.ping, CONFIG.exec_socket)
    if problem is None:
        console.print(Text("Agents' code runs in the runner container.", style="dim"))
    else:
        console.print(
            Text(
                f"The runner isn't answering yet ({problem}): agents' code runs once it "
                "does (docker compose ps: is the runner service up?).",
                style="yellow",
            )
        )


def _announce_settings(console: Console) -> None:
    """What was saved in the browser wins over the environment: say so, or a
    variable set for this run does nothing and nobody knows why."""
    if SETTINGS.problem:
        console.print(Text(SETTINGS.problem, style="yellow"))
    elif saved := SETTINGS.saved():
        console.print(
            Text(
                "Set in the browser (Settings), over the environment: "
                f"{', '.join(saved)}.",
                style="dim",
            )
        )


def _version() -> str:
    try:
        from importlib.metadata import version

        return version("taskgenie")
    except Exception:  # noqa: BLE001 -- not installed as a package (e.g. running from source)
        return "dev"


def _compute_duration(started_at: str, last_saved_at: str) -> str:
    """Return a human-readable duration string, or '-' if unparseable."""
    try:
        start = datetime.fromisoformat(started_at)
        end = datetime.fromisoformat(last_saved_at)
        total_secs = (end - start).total_seconds()
        if total_secs < 0:
            return "-"
        return fmt_duration(total_secs)
    except (TypeError, ValueError):
        return "-"


def _list_sessions(filter_text: str | None = None) -> int:
    console = Console()
    rows = Session.list_all()
    if filter_text:
        needle = filter_text.lower()
        rows = [r for r in rows if needle in f"{r['name']}\n{r['task']}".lower()]
    if not rows:
        if filter_text:
            console.print(f"[dim]No sessions matching '{escape(str(filter_text))}'.[/]")
        else:
            console.print("[dim]No sessions yet.[/]")
        return 0
    table = Table(title="TaskGenie sessions", show_lines=False, expand=False)
    table.add_column("session id", style="cyan", no_wrap=True)
    table.add_column("started", style="dim", no_wrap=True)
    table.add_column("duration", style="dim", no_wrap=True)
    table.add_column("status")
    table.add_column("agents", justify="right")
    table.add_column("tokens", justify="right", style="dim")
    table.add_column("name", overflow="fold")
    status_styles = {
        "done": "green",
        "blocked": "yellow",
        "running": "blue",
        "paused": "yellow",
        "interrupted": "yellow",
        "abandoned": "red",
        "error": "red",
    }
    for r in rows:
        status = r["status"]
        style = status_styles.get(status, "white")
        duration = _compute_duration(r["started_at"], r["last_saved_at"])
        agent_count = r.get("agent_count", 0)
        total_tokens = r.get("total_tokens", r.get("prompt_tokens", 0))
        token_str = f"{total_tokens:,}" if total_tokens else "-"
        table.add_row(
            r["session_id"],
            r["started_at"],
            duration,
            Text(status, style=style),
            str(agent_count) if agent_count else "-",
            token_str,
            Text(terminal.clean(r["name"])),  # not markup or escapes
        )
    console.print(table)
    return 0


def _delete_session(session_id: str, force: bool = False) -> int:
    """Delete a session directory and all its data."""
    console = Console()
    sessions_root = CONFIG.sessions_dir.resolve()
    session_dir = (sessions_root / session_id).resolve()
    # Containment guard: a session_id like '../../etc' would otherwise
    # resolve outside the sessions tree and rmtree an unrelated directory.
    if session_dir.parent != sessions_root:
        console.print(f"[red]Invalid session id:[/] {escape(str(session_id))}")
        return 1
    if not session_dir.exists():
        console.print(f"[red]Session not found:[/] {escape(str(session_id))}")
        return 1
    if not force:
        try:
            answer = (
                console.input(
                    f"Delete session [cyan]{escape(str(session_id))}[/] and all its data? [y/N] "
                )
                .strip()
                .lower()
            )
        except (EOFError, KeyboardInterrupt):
            console.print("\n[yellow]Cancelled.[/]")
            return 1
        if answer not in ("y", "yes"):
            console.print("[yellow]Cancelled.[/]")
            return 1
    from taskgenie.session import delete_session_folder, drop_history

    project_dir: Path | None = None
    with contextlib.suppress(FileNotFoundError, ValueError):  # (no readable state)
        project_dir = Session.load(session_dir.name, agents=False).project_dir
    try:
        # (Deleted under it, a running session's saves fail from then on.)
        delete_session_folder(session_dir)
    except RuntimeError:
        console.print(
            f"[red]Session {escape(str(session_id))} is running[/] (here or in another TaskGenie "
            "process): stop it first."
        )
        return 1
    # Its agents' scratch folders and home (the work folder).
    shutil.rmtree(CONFIG.work_dir / session_dir.name, ignore_errors=True)
    console.print(f"[green]Deleted session:[/] {escape(str(session_id))}")
    if project_dir is not None:
        # The workspace's history goes with its folder, not before it.
        if os.path.lexists(project_dir):
            kept = ", with its history" if git_dir_for(project_dir).is_dir() else ""
            console.print(
                Text(f"Its project folder stays{kept}: {project_dir}", style="dim"),
                soft_wrap=True,
            )
        elif drop_history(project_dir):
            console.print(
                Text(
                    "Its project's folder is gone: so is its history now.", style="dim"
                )
            )
    return 0


def _show_stats(session_id: str) -> int:
    """Show the run stats panel for a past session without resuming it."""
    console = Console()
    try:
        # Only its log: not every agent's history (hundreds of MB).
        session = Session.load(session_id, agents=False)
    except (FileNotFoundError, ValueError) as e:
        console.print(f"[red]{escape(str(e))}[/]")
        return 1
    if not session.events_path.exists():
        console.print(
            f"[red]No events log found for session:[/] {escape(str(session_id))}"
        )
        return 1
    try:
        stats = stats_module.compute(session.events_path, ceo_id=session.data.ceo_id)
    except Exception as e:  # noqa: BLE001 -- CLI command: report any failure and exit 1
        console.print(f"[red]Failed to compute stats:[/] {escape(str(e))}")
        return 1
    console.print(stats_module.render_panel(stats))
    return 0


def _check_session(session_id: str, *, as_json: bool) -> int:
    """Replay a past session's harness refusals against the current code
    (read-only; no model, no lock: safe on a running session)."""
    from taskgenie import check

    console = Console()
    try:
        report = check.check_session(session_id)
    except (FileNotFoundError, ValueError) as e:
        console.print(f"[red]{escape(str(e))}[/]")
        return 1
    if as_json:
        print(json.dumps(report.to_json(), indent=2, default=str))
    else:
        check.render(report, console)
    return 0


def _show_tree(session_id: str) -> int:
    """Print the agent hierarchy for a past session and exit."""
    from rich.tree import Tree as RTree

    console = Console()
    try:
        # The agents' heads only, without their histories.
        session = Session.load(session_id, agents=False)
    except (FileNotFoundError, ValueError) as e:
        console.print(f"[red]{escape(str(e))}[/]")
        return 1
    agents = {
        aid: a
        for aid in (list(session.data.agent_index) or list(session.data.agents))
        if (a := session.load_agent(aid, history=False)) is not None
    }
    if not agents:
        console.print(
            f"[dim]No agents recorded in session:[/] {escape(str(session_id))}"
        )
        return 0
    ceo_id = session.data.ceo_id
    root_data: dict[str, Any] | None
    if ceo_id and ceo_id in agents:
        root_data = agents[ceo_id]
    else:
        # Fall back to first agent without a parent.
        root_data = next(
            (a for a in agents.values() if not a.get("parent_id")),
            None,
        )
    if root_data is None:
        console.print("[red]Cannot determine root agent.[/]")
        return 1

    def _label(a: dict) -> Text:
        # Agent names come from the model: plain Text, not Rich markup.
        return Text.assemble(
            (terminal.clean(a.get("name", "?")), "bold"),
            "  ",
            (f"{a.get('role_type', '?')}/{a.get('status', '?')}", "dim"),
        )

    rtree = RTree(_label(root_data))

    def _walk(parent_node, agent_data: dict) -> None:
        for child_id in agent_data.get("child_ids", []):
            child_data = agents.get(child_id)
            if child_data is None:
                continue
            node = parent_node.add(_label(child_data))
            _walk(node, child_data)

    _walk(rtree, root_data)
    console.print(Panel(rtree, title="Agent hierarchy", border_style="cyan"))
    return 0


def cli() -> None:
    setup_logging(CONFIG.log_level)
    SETTINGS.on_change(lambda _changed: set_log_level(CONFIG.log_level))

    epilog = """examples:
  taskgenie "Build a physics game"          # new task (opens the web UI)
  taskgenie --serve                         # persistent web server: start,
                                            #   resume and replay from any device
  taskgenie --resume                        # resume latest session
  taskgenie --list                          # list all sessions
  taskgenie --list --filter "game"          # search sessions
  taskgenie --stats <session-id>            # view past run stats
  taskgenie --tree <session-id>             # view agent hierarchy
  taskgenie --check <session-id> [--json]   # replay its harness refusals
                                            #   against the current code
  taskgenie --delete <session-id>           # delete a session
  taskgenie --delete <session-id> --force   # delete without confirmation
  taskgenie --headless "Summarize X"        # no web UI, no prompts (CI)
"""
    parser = argparse.ArgumentParser(
        prog="taskgenie",
        description="A hierarchical multi-agent system where managers hire workers by writing role prompts.",
        epilog=epilog,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "task",
        nargs="*",
        help="The task to give the CEO (omit with --serve, --resume or --list).",
    )
    parser.add_argument(
        "--serve",
        action="store_true",
        help=(
            "Run the web server persistently. Start, resume, watch and replay "
            "sessions from the browser (up to TASKGENIE_MAX_SESSIONS run at once)."
        ),
    )
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Don't open the web UI in a browser automatically.",
    )
    parser.add_argument(
        "--host",
        default=None,
        metavar="HOST",
        help=(
            "Web UI bind address (default TASKGENIE_WEB_HOST or 127.0.0.1). "
            "Use 0.0.0.0 to reach it from your LAN or VPN."
        ),
    )
    parser.add_argument(
        "--port",
        type=int,
        default=None,
        metavar="PORT",
        help="Web UI port (default TASKGENIE_WEB_PORT or 8765; the next free one is used).",
    )
    parser.add_argument(
        "--resume",
        nargs="?",
        const="",
        metavar="SESSION_ID",
        help="Resume a session. Pass an id to target one, or no value to resume the latest.",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List all sessions and exit.",
    )
    parser.add_argument(
        "--filter",
        type=str,
        default=None,
        metavar="TEXT",
        help="Filter sessions by name or task text (case-insensitive substring match). Use with --list.",
    )
    parser.add_argument(
        "--delete",
        type=str,
        default=None,
        metavar="SESSION_ID",
        help=(
            "Delete a session and all its data. The project folder stays, with "
            "the history TaskGenie keeps of it; once the folder is gone, that "
            "history is deleted too."
        ),
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Skip confirmation prompt when deleting a session.",
    )
    parser.add_argument(
        "--stats",
        type=str,
        default=None,
        metavar="SESSION_ID",
        help="Show the run stats panel for a past session without resuming it.",
    )
    parser.add_argument(
        "--tree",
        type=str,
        default=None,
        metavar="SESSION_ID",
        help="Print the agent hierarchy for a past session and exit.",
    )
    parser.add_argument(
        "--check",
        type=str,
        default=None,
        metavar="SESSION_ID",
        help=(
            "Find the harness's refusals and errors in a past session's agents' "
            "histories and re-run the current checks on the deterministic ones "
            "(read-only; safe on a running session). --json for machine output."
        ),
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        metavar="PATH",
        help=(
            "Also write a copy of the CEO's report to PATH (its folder must "
            "exist). Format is inferred from the extension: .md, .html, or "
            ".json. The deliverable FILES "
            "the team produces always land in ./TaskGenie/<project>/."
        ),
    )
    parser.add_argument(
        "-p",
        "--project",
        type=str,
        default=None,
        metavar="NAME",
        help=(
            "Project directory name to use under TaskGenie/. Defaults to a "
            "slug derived from the task; e.g. 'build a physics game' becomes "
            "'build-a-physics-game'. A numeric suffix is appended if the name "
            "is already taken."
        ),
    )
    parser.add_argument(
        "--headless",
        "--no-tui",
        action="store_true",
        dest="headless",
        default=False,
        help=(
            "Run without the web UI or any prompts. Status updates go to stderr "
            "and the final result to stdout. Useful for CI/scripting. "
            "(--no-tui is the old name.)"
        ),
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="json_output",
        default=False,
        help=(
            "Output the final result as JSON to stdout (implies --headless). "
            "On success: {status, report, session_id, project_dir, stats, "
            "workspace_files}. On error: {status, error}."
        ),
    )
    args = parser.parse_args()
    if sys.platform != "linux":
        # Agents' code runs in the runner container, beside TaskGenie's own:
        # TaskGenie runs in its container, on any machine with Docker.
        print(
            "TaskGenie runs in Docker: start it with start.cmd (Windows) or "
            "./start.sh (macOS, Linux), or `docker compose up -d` (README: Quick "
            "start).",
            file=sys.stderr,
        )
        sys.exit(2)

    # --json implies --headless.
    headless: bool = args.headless or args.json_output or CONFIG.headless
    json_output: bool = args.json_output

    # --delete: early return
    if args.delete is not None:
        sys.exit(_delete_session(args.delete, force=args.force))

    # --stats: early return
    if args.stats is not None:
        sys.exit(_show_stats(args.stats))

    # --check: early return
    if args.check is not None:
        sys.exit(_check_session(args.check, as_json=args.json_output))

    # --tree: early return
    if args.tree is not None:
        sys.exit(_show_tree(args.tree))

    if args.list:
        sys.exit(_list_sessions(filter_text=args.filter))

    if args.serve and headless:
        parser.error(
            "--serve runs the web UI; it can't be combined with --headless/--json"
        )
    if args.serve and args.task:
        parser.error("--serve doesn't take a task; start sessions from the browser")
    if not args.serve and args.resume is None and not args.task:
        parser.error(
            "provide a task, --serve, --resume, --list, --stats, --tree, --check, or --delete"
        )
    if args.port is not None and not (0 < args.port < 65536):
        parser.error("--port must be between 1 and 65535")
    if args.output is not None:
        # Now, not after the whole run.
        output = args.output.expanduser()
        if output.is_dir():
            parser.error(f"--output {output} is a folder: name a file in it")
        if not output.parent.is_dir():
            parser.error(f"--output: there's no folder {output.parent}")

    try:
        code = asyncio.run(
            _main(
                task=" ".join(args.task) if args.task else None,
                resume=args.resume,
                serve=args.serve,
                project=args.project,
                extra_output=args.output,
                headless=headless,
                json_output=json_output,
                open_browser=CONFIG.web_open_browser and not args.no_browser,
                host=args.host or CONFIG.web_host,
                port=args.port or CONFIG.web_port,
            )
        )
    except (KeyboardInterrupt, asyncio.CancelledError):
        code = 143 if _TERMINATED else 130  # (saved: see _main's finally)
    sys.exit(code)


if __name__ == "__main__":
    cli()
